//! Builds mynah-asr's C library from the vendored sources, the way its Makefile builds `libmynah_asr`.
//!
//! Pinned and offline: every file under `vendor/mynah-asr` is hashed against `vendor/mynah-asr/PIN.toml` before
//! anything compiles, and a byte that differs stops the build. Nothing is fetched.
//!
//! - The library: `src/*.c` and `vendor/cJSON.c` with the Makefile's flags (`-std=c11 -O3 -ffast-math
//!   -D_DEFAULT_SOURCE`, `-march=native` unless `MYNAH_MARCH` says otherwise). The f32 GEMM is mynah's own sgemm
//!   (`BLAS=none`, the Linux default) everywhere but macOS, where Accelerate computes it as the Makefile's macOS
//!   default does. No Metal and no CUDA: the helper is for machines without an Apple Neural Engine.
//! - ingot (the safetensors reader mynah links) with its own Makefile's flags (`-std=c11 -O2`), folded into the same
//!   archive so the link order cannot matter.
//!
//! `MYNAH_MARCH`: unset is `native` when the machine that builds is the target (build it on the machine that
//! runs it); any other value is passed as `-march=<value>` (`x86-64-v3`), and `none` passes no `-march`.

use std::{
    collections::BTreeMap,
    env, fs,
    path::{Path, PathBuf},
};

use sha2::{Digest, Sha256};

/// The version string mynah stamps into its logs (its Makefile injects `git describe`).
const BUILD_STAMP: &str = "\"vendored-0.9.1-13e6884f\"";

fn main() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let vendor = manifest_dir.join("vendor").join("mynah-asr");
    println!("cargo:rerun-if-changed=vendor/mynah-asr");
    println!("cargo:rerun-if-env-changed=MYNAH_MARCH");

    let files = verify_pin(&vendor);
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let march = march();

    let ingot = vendor.join("third_party").join("ingot");
    let mut ingot_build = cc::Build::new();
    ingot_build
        .std("c11")
        .opt_level(2)
        .debug(false)
        .warnings(false)
        .pic(true)
        .include(ingot.join("include"));
    for name in sources(&files, "third_party/ingot/src/") {
        ingot_build.file(vendor.join(name));
    }
    let ingot_objects = ingot_build.compile_intermediates();

    let mut build = cc::Build::new();
    build
        .std("c11")
        .opt_level(3)
        .debug(false)
        .warnings(false)
        .pic(true)
        .flag("-ffast-math")
        .define("_DEFAULT_SOURCE", None)
        .define("MYNAH_ASR_BUILD", BUILD_STAMP)
        // -iquote, as the Makefile: src/features.h would shadow glibc's <features.h> under -I.
        .flag("-iquote")
        .flag(vendor.join("src").display().to_string())
        .include(ingot.join("include"))
        .objects(ingot_objects);
    if let Some(march) = &march {
        build.flag(format!("-march={march}"));
    }
    if target_os == "macos" {
        build
            .define("MYNAH_ASR_ACCELERATE", None)
            .define("ACCELERATE_NEW_LAPACK", None)
            .define("MYNAH_ASR_BLAS_ACCELERATE", None);
    }
    for name in sources(&files, "src/").chain(sources(&files, "vendor/")) {
        build.file(vendor.join(name));
    }
    build.compile("mynah_asr");

    if target_os == "macos" {
        println!("cargo:rustc-link-lib=framework=Accelerate");
    } else {
        println!("cargo:rustc-link-lib=m");
        println!("cargo:rustc-link-lib=pthread");
    }
}

/// The `-march` value, or `None` for no flag.
fn march() -> Option<String> {
    match env::var("MYNAH_MARCH") {
        Ok(value) if value == "none" => None,
        Ok(value) if !value.is_empty() => Some(value),
        _ => (env::var("HOST").ok() == env::var("TARGET").ok()).then(|| "native".to_string()),
    }
}

/// The C files under `prefix` (one directory level), in PIN.toml's order.
fn sources<'pin>(
    files: &'pin BTreeMap<String, String>,
    prefix: &'pin str,
) -> impl Iterator<Item = &'pin str> + 'pin {
    files.keys().map(String::as_str).filter(move |path| {
        path.strip_prefix(prefix).is_some_and(|rest| {
            !rest.contains('/') && Path::new(rest).extension().is_some_and(|ext| ext == "c")
        })
    })
}

/// Reads PIN.toml's `[[file]]` rows (path, sha256), hashes every pinned file and refuses any that differs, and any
/// file in the folder the pin does not list. Returns path -> sha256.
fn verify_pin(vendor: &Path) -> BTreeMap<String, String> {
    let pin =
        fs::read_to_string(vendor.join("PIN.toml")).expect("vendor/mynah-asr/PIN.toml is readable");
    let mut files = BTreeMap::new();
    let mut path: Option<String> = None;
    for line in pin.lines() {
        if let Some(value) = quoted(line, "path") {
            path = Some(value);
        } else if let Some(value) = quoted(line, "sha256") {
            let path = path
                .take()
                .expect("PIN.toml: every sha256 follows its path");
            files.insert(path, value);
        }
    }
    assert!(!files.is_empty(), "PIN.toml lists no file");
    for (path, want) in &files {
        let bytes =
            fs::read(vendor.join(path)).unwrap_or_else(|error| panic!("vendored {path}: {error}"));
        let got = hex(&Sha256::digest(&bytes));
        assert!(
            &got == want,
            "vendored {path} has sha256 {got}, PIN.toml pins {want}: the vendored library changes only by a new pin"
        );
    }
    let mut stack = vec![vendor.to_path_buf()];
    while let Some(dir) = stack.pop() {
        for entry in fs::read_dir(&dir).expect("the vendor folder is readable") {
            let entry = entry.expect("a vendor folder entry");
            let entry_path = entry.path();
            if entry_path.is_dir() {
                stack.push(entry_path);
                continue;
            }
            let rel = entry_path
                .strip_prefix(vendor)
                .expect("under the vendor folder")
                .to_string_lossy()
                .replace('\\', "/");
            assert!(
                rel == "PIN.toml" || files.contains_key(&rel),
                "vendor/mynah-asr/{rel} is not in PIN.toml: the vendored library changes only by a new pin"
            );
        }
    }
    files
}

/// `key = "value"` on one line, as PIN.toml writes it.
fn quoted(line: &str, key: &str) -> Option<String> {
    let rest = line
        .trim()
        .strip_prefix(key)?
        .trim_start()
        .strip_prefix('=')?
        .trim();
    Some(rest.strip_prefix('"')?.strip_suffix('"')?.to_string())
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}
