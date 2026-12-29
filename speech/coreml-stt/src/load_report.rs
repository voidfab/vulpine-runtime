// Copyright (c) The Vulpine authors. Licensed under MIT OR Apache-2.0 (see the
// workspace `license` field).

//! What each CoreML model's load cost and whether CoreML's compiled-model cache served it.
//!
//! The recogniser's load can take about 10 s, and CoreML does not say which of its four models takes it or
//! whether the compile cache was hit. `Recognizer::load` times each `Model::load` and brackets it with a snapshot of
//! the cache folder (`~/Library/Caches/<executable name>/com.apple.e5rt.e5bundlecache`): a load that leaves the folder as it was found it was served
//! from the cache (`hit`); a load that added entries compiled (`miss`). CoreML offers no API that says so, so this is
//! a read of the folder, not of CoreML: another load in the same process writing to
//! the same folder at the same moment reads as a `miss`.

use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

/// Entries walked at most; the cache of one executable holds tens, never thousands.
const WALK_LIMIT: usize = 20_000;
/// Directory levels below the cache root that are looked at (build folder, bundle hash, files inside it).
const WALK_DEPTH: usize = 6;

/// Whether CoreML's compiled-model cache served a load.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheUse {
    /// The cache folder was left as it was found: the load reused a compiled model.
    Hit,
    /// The load added entries to the cache folder: it compiled.
    Miss,
    /// There is no cache folder to read (not before, not after), so nothing can be said.
    Unknown,
}

impl CacheUse {
    /// The word a log line carries (`cache=hit|miss|unknown`).
    pub fn as_str(self) -> &'static str {
        match self {
            CacheUse::Hit => "hit",
            CacheUse::Miss => "miss",
            CacheUse::Unknown => "unknown",
        }
    }
}

/// The cache folder as one read saw it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheSnapshot {
    /// Entries (files and folders) under the root, up to [`WALK_LIMIT`].
    pub entries: u64,
    /// The newest modification time among them, in ms since the epoch.
    pub newest_ms: u64,
}

/// One model's load: its name, the wall ms and what the cache did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelLoad {
    /// `preprocessor`, `encoder`, `decoder` or `joint`.
    pub model: &'static str,
    pub load_ms: u64,
    pub cache: CacheUse,
}

/// The folder CoreML keeps this executable's compiled models in, when a home and an executable name are known.
pub fn cache_root() -> Option<PathBuf> {
    let home = std::env::var_os("HOME")?;
    let exe = std::env::current_exe().ok()?;
    let name = exe.file_name()?;
    Some(
        Path::new(&home)
            .join("Library/Caches")
            .join(name)
            .join("com.apple.e5rt.e5bundlecache"),
    )
}

/// Read the cache folder: `None` when it does not exist (a first-ever load has none yet).
pub fn snapshot_cache(root: &Path) -> Option<CacheSnapshot> {
    let root_meta = std::fs::symlink_metadata(root).ok()?;
    if !root_meta.file_type().is_dir() {
        return None;
    }
    let mut seen = CacheSnapshot {
        entries: 0,
        newest_ms: 0,
    };
    let mut pending = vec![(root.to_path_buf(), 0usize)];
    while let Some((dir, depth)) = pending.pop() {
        let Ok(read) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in read.flatten() {
            if seen.entries >= WALK_LIMIT as u64 {
                return Some(seen);
            }
            let Ok(ft) = entry.file_type() else {
                continue;
            };
            if ft.is_symlink() {
                continue;
            }
            seen.entries = seen.entries.saturating_add(1);
            let entry_path = entry.path();
            let Ok(meta) = std::fs::symlink_metadata(&entry_path) else {
                continue;
            };
            if meta.file_type().is_symlink() {
                continue;
            }
            if let Ok(modified) = meta.modified() {
                if let Ok(since) = modified.duration_since(UNIX_EPOCH) {
                    seen.newest_ms = seen
                        .newest_ms
                        .max(u64::try_from(since.as_millis()).unwrap_or(u64::MAX));
                }
            }
            if meta.file_type().is_dir() && depth < WALK_DEPTH {
                pending.push((entry_path, depth + 1));
            }
        }
    }
    Some(seen)
}

/// What the cache did between two snapshots taken around one load.
pub fn judge(before: Option<CacheSnapshot>, after: Option<CacheSnapshot>) -> CacheUse {
    match (before, after) {
        (None, None) => CacheUse::Unknown,
        // The folder appeared during the load: the first compile on this machine.
        (None, Some(_)) => CacheUse::Miss,
        // The folder vanished (cleaned while loading): nothing can be said.
        (Some(_), None) => CacheUse::Unknown,
        (Some(before), Some(after)) => {
            if after.entries > before.entries || after.newest_ms > before.newest_ms {
                CacheUse::Miss
            } else {
                CacheUse::Hit
            }
        }
    }
}

/// Time one model's load, bracketed by cache snapshots. `load` is the `Model::load` call.
pub fn timed<T>(
    model: &'static str,
    root: Option<&Path>,
    load: impl FnOnce() -> T,
) -> (T, ModelLoad) {
    let before = root.and_then(snapshot_cache);
    let started = std::time::Instant::now();
    let loaded = load();
    let load_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
    let after = root.and_then(snapshot_cache);
    (
        loaded,
        ModelLoad {
            model,
            load_ms,
            cache: judge(before, after),
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn snap(entries: u64, newest_ms: u64) -> Option<CacheSnapshot> {
        Some(CacheSnapshot { entries, newest_ms })
    }

    #[test]
    fn a_folder_left_as_it_was_found_is_a_hit_and_growth_is_a_miss() {
        assert_eq!(judge(snap(12, 500), snap(12, 500)), CacheUse::Hit);
        assert_eq!(judge(snap(12, 500), snap(15, 900)), CacheUse::Miss);
        // A rewritten entry with the same count is a compile too.
        assert_eq!(judge(snap(12, 500), snap(12, 900)), CacheUse::Miss);
        assert_eq!(judge(None, snap(3, 900)), CacheUse::Miss);
        assert_eq!(judge(None, None), CacheUse::Unknown);
        assert_eq!(judge(snap(3, 900), None), CacheUse::Unknown);
        assert_eq!(CacheUse::Hit.as_str(), "hit");
        assert_eq!(CacheUse::Miss.as_str(), "miss");
        assert_eq!(CacheUse::Unknown.as_str(), "unknown");
    }

    #[test]
    fn a_load_that_writes_into_the_cache_folder_reads_as_a_miss_and_one_that_does_not_as_a_hit() {
        let root = std::env::temp_dir().join(format!("coreml-stt-cache-{}", std::process::id()));
        let build = root.join("26A434");
        std::fs::create_dir_all(&build).unwrap();
        std::fs::write(build.join("one.bundle"), b"compiled").unwrap();

        let (value, hit) = timed("encoder", Some(&root), || 7);
        assert_eq!(value, 7);
        assert_eq!(hit.model, "encoder");
        assert_eq!(hit.cache, CacheUse::Hit);

        let (_, miss) = timed("decoder", Some(&root), || {
            std::fs::write(build.join("two.bundle"), b"compiled").unwrap();
        });
        assert_eq!(miss.cache, CacheUse::Miss);

        let (_, unknown) = timed("joint", Some(&root.join("absent")), || ());
        assert_eq!(unknown.cache, CacheUse::Unknown);
        let (_, no_root) = timed("joint", None, || ());
        assert_eq!(no_root.cache, CacheUse::Unknown);
        let _gone = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn the_load_time_is_the_wall_ms_of_the_load() {
        let (_, load) = timed("preprocessor", None, || {
            std::thread::sleep(std::time::Duration::from_millis(30));
        });
        assert!(
            load.load_ms >= 30 && load.load_ms < 2_000,
            "{}",
            load.load_ms
        );
    }
}
