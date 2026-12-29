//! Silero's minimum silence as a helper setting, with no edit to the user's Silero directory.
//!
//! mynah reads every endpointing number from the VAD directory's `mynah.json` (`vad.min_silence_ms`, which
//! `convert_silero.py` writes as 100) and has no call to change it. 100 ms cut some
//! utterances in two in our tests, and 400 ms rarely did. So the helper reads the user's directory and, when its
//! value is not the one asked for, writes a sibling directory under the helper's scratch folder: the same `mynah.json`
//! with that one number changed, and a copy of `model.safetensors` (2.3 MB). The user's files are never written.

use std::{
    fs::{self, File, OpenOptions},
    io::{self, Read as _, Write as _},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

use serde_json::Value;

/// The helper's default minimum silence, in ms.
pub const DEFAULT_MIN_SILENCE_MS: u32 = 400;
const MAX_VAD_JSON_BYTES: u64 = 1024 * 1024;
static STAGE_SEQ: AtomicU64 = AtomicU64::new(0);

fn read_bounded_json(path: &Path) -> io::Result<String> {
    let file = File::open(path)?;
    if !file.metadata()?.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "mynah.json is not a regular file",
        ));
    }
    let mut buf = Vec::new();
    file.take(MAX_VAD_JSON_BYTES + 1).read_to_end(&mut buf)?;
    if buf.len() as u64 > MAX_VAD_JSON_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "mynah.json exceeds size limit",
        ));
    }
    String::from_utf8(buf).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}

fn create_private_staged(dir: &Path, stem: &str) -> io::Result<(PathBuf, File)> {
    let seq = STAGE_SEQ.fetch_add(1, Ordering::Relaxed);
    let path = dir.join(format!(".{stem}.{}.{seq}.part", std::process::id()));
    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        opts.mode(0o600);
    }
    let file = opts.open(&path)?;
    Ok((path, file))
}

/// The scratch folder for the overlay, `vulpine-mynah-stt-helper` in the user's cache folder: `$XDG_CACHE_HOME`, else
/// `~/.cache`. An account with neither gets the system temp folder, where [`with_min_silence`]'s checks still hold.
#[must_use]
pub fn default_scratch() -> PathBuf {
    let folder = |name: &str| {
        std::env::var_os(name)
            .map(PathBuf::from)
            .filter(|path| path.is_absolute())
    };
    scratch_in(folder("XDG_CACHE_HOME"), folder("HOME"))
}

fn scratch_in(cache: Option<PathBuf>, home: Option<PathBuf>) -> PathBuf {
    cache
        .or_else(|| home.map(|home| home.join(".cache")))
        .unwrap_or_else(std::env::temp_dir)
        .join("vulpine-mynah-stt-helper")
}

fn refuse(path: &Path, why: &str) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidInput,
        format!("refusing the overlay folder: {} {why}", path.display()),
    )
}

/// Makes `dir` as a folder only this user can write, or refuses it.
///
/// The C loader opens the overlay by its path after this returns, so nobody else may be able to replace any part of
/// that path. What the helper creates is mode 0700; what was there already is checked, component by component.
fn ensure_private_dir(dir: &Path) -> io::Result<()> {
    let dir = std::path::absolute(dir)?;
    let mut missing = Vec::new();
    let mut present = dir.as_path();
    while let Err(error) = fs::symlink_metadata(present) {
        if error.kind() != io::ErrorKind::NotFound {
            return Err(error);
        }
        missing.push(present);
        present = present.parent().ok_or(error)?;
    }
    check_present(present, missing.is_empty())?;
    for folder in missing.into_iter().rev() {
        let mut builder = fs::DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt as _;
            builder.mode(0o700);
        }
        // Not recursive: a folder that appeared since the check is an error, not one to use.
        builder.create(folder)?;
    }
    Ok(())
}

/// Checks the part of the overlay's path that exists; `is_overlay` when that is all of it.
fn check_present(present: &Path, is_overlay: bool) -> io::Result<()> {
    let meta = fs::symlink_metadata(present)?;
    if is_overlay && (meta.file_type().is_symlink() || !meta.is_dir()) {
        return Err(refuse(present, "is a symlink or not a folder"));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt as _;
        // SAFETY: geteuid takes nothing, touches no memory and cannot fail.
        let me = unsafe { libc::geteuid() };
        if is_overlay && meta.uid() != me {
            return Err(refuse(present, "belongs to another user"));
        }
        // The path as written, whose symlinks someone may own, then the folders it really goes through.
        for path in [present.to_path_buf(), fs::canonicalize(present)?] {
            for part in path.ancestors() {
                let meta = fs::symlink_metadata(part)?;
                if let Some(why) = replaceable(meta.uid(), meta.mode(), me) {
                    return Err(refuse(part, why));
                }
            }
        }
    }
    Ok(())
}

/// Why a user other than `me` and root could replace what is at or under a path with this owner and mode, if one
/// could. A sticky folder such as the system's temp folder lets nobody replace what is not theirs.
#[cfg(unix)]
fn replaceable(owner: u32, mode: u32, me: u32) -> Option<&'static str> {
    const KIND: u32 = 0o170_000;
    const SYMLINK: u32 = 0o120_000;
    const STICKY: u32 = 0o1000;
    const OTHERS_WRITE: u32 = 0o022;
    if owner != me && owner != 0 {
        return Some("belongs to another user");
    }
    // A symlink's own mode means nothing; its owner and its folder decide who may replace it.
    let open = mode & KIND != SYMLINK && mode & OTHERS_WRITE != 0 && mode & STICKY == 0;
    open.then_some(
        "can be written by group or others (chmod go-w it, or name another folder with --scratch)",
    )
}

/// The Silero directory to hand mynah for `min_silence_ms`: `silero_dir` itself when it already says so, else an
/// overlay under `scratch` (created as needed, rewritten each start).
///
/// # Errors
/// The directory's `mynah.json` is unreadable or has no `vad` section, another user could replace the overlay (a
/// folder on its path that they own, or that group or others may write), or it could not be written.
pub fn with_min_silence(
    silero_dir: &Path,
    min_silence_ms: u32,
    scratch: &Path,
) -> io::Result<PathBuf> {
    let text = read_bounded_json(&silero_dir.join("mynah.json"))?;
    let mut config: Value = serde_json::from_str(&text).map_err(io::Error::other)?;
    let vad = config
        .get_mut("vad")
        .and_then(Value::as_object_mut)
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "{} has no \"vad\" section",
                    silero_dir.join("mynah.json").display()
                ),
            )
        })?;
    if vad.get("min_silence_ms").and_then(Value::as_u64) == Some(u64::from(min_silence_ms)) {
        return Ok(silero_dir.to_path_buf());
    }
    vad.insert("min_silence_ms".to_string(), Value::from(min_silence_ms));
    let overlay = scratch.join(format!("silero-min-silence-{min_silence_ms}ms"));
    ensure_private_dir(&overlay)?;
    let weights = overlay.join("model.safetensors");
    let (staged_w, mut w_file) = create_private_staged(&overlay, "model.safetensors")?;
    let copy_res = (|| -> io::Result<()> {
        let mut src = File::open(silero_dir.join("model.safetensors"))?;
        if !src.metadata()?.is_file() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "model.safetensors is not a regular file",
            ));
        }
        io::copy(&mut src, &mut w_file)?;
        w_file.sync_all()?;
        fs::rename(&staged_w, &weights)
    })();
    if let Err(err) = copy_res {
        drop(fs::remove_file(&staged_w));
        return Err(err);
    }
    let json = overlay.join("mynah.json");
    let (staged_j, mut j_file) = create_private_staged(&overlay, "mynah.json")?;
    let json_res = (|| -> io::Result<()> {
        let payload = serde_json::to_string_pretty(&config).map_err(io::Error::other)?;
        j_file.write_all(payload.as_bytes())?;
        j_file.sync_all()?;
        fs::rename(&staged_j, &json)
    })();
    if let Err(err) = json_res {
        drop(fs::remove_file(&staged_j));
        return Err(err);
    }
    Ok(overlay)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A folder of this test's own in the system temp folder: a checkout can sit on a volume that others may write.
    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("mynah-vad-{name}-{}", std::process::id()));
        if dir.exists() {
            fs::remove_dir_all(&dir).unwrap();
        }
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn silero(dir: &Path, min_silence_ms: u32) {
        fs::create_dir_all(dir).unwrap();
        fs::write(
            dir.join("mynah.json"),
            format!(r#"{{"vad": {{"frame_samples": 512, "min_silence_ms": {min_silence_ms}, "threshold": 0.5}}}}"#),
        )
        .unwrap();
        fs::write(dir.join("model.safetensors"), b"weights").unwrap();
    }

    #[test]
    fn a_directory_that_already_says_so_is_used_as_is() {
        let root = scratch("as-is");
        silero(&root.join("silero"), 400);
        let dir = with_min_silence(&root.join("silero"), 400, &root.join("scratch")).unwrap();
        assert_eq!(dir, root.join("silero"));
        assert!(!root.join("scratch").exists());
    }

    #[test]
    fn another_value_gets_an_overlay_and_the_users_files_stay() {
        let root = scratch("overlay");
        silero(&root.join("silero"), 100);
        let before = fs::read_to_string(root.join("silero/mynah.json")).unwrap();
        let dir = with_min_silence(&root.join("silero"), 400, &root.join("scratch")).unwrap();
        assert_eq!(dir, root.join("scratch/silero-min-silence-400ms"));
        let config: Value =
            serde_json::from_str(&fs::read_to_string(dir.join("mynah.json")).unwrap()).unwrap();
        assert_eq!(config["vad"]["min_silence_ms"], 400);
        assert_eq!(
            config["vad"]["threshold"], 0.5,
            "every other number is kept"
        );
        assert_eq!(fs::read(dir.join("model.safetensors")).unwrap(), b"weights");
        assert_eq!(
            fs::read_to_string(root.join("silero/mynah.json")).unwrap(),
            before
        );
    }

    #[test]
    fn a_directory_without_a_vad_section_is_refused() {
        let root = scratch("refused");
        fs::create_dir_all(root.join("silero")).unwrap();
        fs::write(root.join("silero/mynah.json"), r#"{"model": {}}"#).unwrap();
        let error = with_min_silence(&root.join("silero"), 400, &root.join("scratch")).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidData, "{error}");
    }

    #[test]
    fn the_scratch_folder_is_the_users_own() {
        let path = |text: &str| Some(PathBuf::from(text));
        let name = "vulpine-mynah-stt-helper";
        assert_eq!(
            scratch_in(path("/c"), path("/h")),
            Path::new("/c").join(name)
        );
        assert_eq!(
            scratch_in(None, path("/h")),
            Path::new("/h/.cache").join(name)
        );
        assert_eq!(scratch_in(None, None), std::env::temp_dir().join(name));
    }

    #[cfg(unix)]
    #[test]
    fn who_could_replace_a_folder() {
        const ME: u32 = 501;
        const OTHER: u32 = 502;
        for (owner, mode, trusted) in [
            (ME, 0o040_700, true),
            (ME, 0o040_755, true),
            (0, 0o040_755, true),
            // The system's temp folder, and a symlink of ours in it.
            (0, 0o041_777, true),
            (ME, 0o120_777, true),
            (ME, 0o040_775, false),
            (ME, 0o040_757, false),
            (0, 0o040_775, false),
            // Another user got there first, however private the folder looks.
            (OTHER, 0o040_700, false),
            (OTHER, 0o041_777, false),
            (OTHER, 0o120_777, false),
        ] {
            assert_eq!(
                replaceable(owner, mode, ME).is_none(),
                trusted,
                "owner {owner}, mode {mode:o}"
            );
        }
    }

    /// Group or others may write the scratch folder, or the overlay itself: whoever that is could swap the weights.
    #[cfg(unix)]
    #[test]
    fn an_overlay_others_could_replace_is_refused() {
        use std::os::unix::fs::PermissionsExt as _;
        let root = scratch("shared");
        silero(&root.join("silero"), 100);
        for (at, mode) in [
            ("scratch", 0o770),
            ("scratch", 0o707),
            ("scratch/silero-min-silence-400ms", 0o770),
        ] {
            let shared = root.join(at);
            fs::create_dir_all(&shared).unwrap();
            fs::set_permissions(&shared, fs::Permissions::from_mode(mode)).unwrap();
            let error =
                with_min_silence(&root.join("silero"), 400, &root.join("scratch")).unwrap_err();
            assert_eq!(error.kind(), io::ErrorKind::InvalidInput, "{error}");
            assert!(error.to_string().contains("group or others"), "{error}");
            assert!(!root
                .join("scratch/silero-min-silence-400ms/model.safetensors")
                .exists());
            fs::set_permissions(&shared, fs::Permissions::from_mode(0o700)).unwrap();
        }
        with_min_silence(&root.join("silero"), 400, &root.join("scratch")).unwrap();
        fs::remove_dir_all(&root).unwrap();
    }
}
