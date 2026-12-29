//! The FFI against a real pack: ignored unless one is named.
//!
//! ```text
//! MYNAH_STT_HELPER_PACK=<converted int8 pack> [MYNAH_STT_HELPER_VAD=<converted Silero dir>] \
//!   cargo test -p vulpine-mynah-stt-helper --test ffi_smoke -- --ignored
//! ```

use std::path::PathBuf;

use mynah_stt_helper::{
    engine::{Event, Stream as _},
    ffi::{version, Model, Quant},
};

fn pack() -> Option<PathBuf> {
    std::env::var_os("MYNAH_STT_HELPER_PACK").map(PathBuf::from)
}

#[test]
fn the_vendored_library_reports_its_pinned_version() {
    assert_eq!(version(), "0.9.1");
}

#[test]
fn a_missing_pack_is_an_error_not_a_crash() {
    let error = Model::load(
        &PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("no-such-pack"),
        Quant::Int8,
    )
    .unwrap_err();
    assert!(error.to_string().contains("no-such-pack"), "{error}");
}

#[test]
#[ignore = "needs a converted pack: MYNAH_STT_HELPER_PACK=<dir>"]
fn two_seconds_of_silence_stream_to_no_text() {
    let pack = pack().expect("MYNAH_STT_HELPER_PACK names a converted pack");
    let mut model = Model::load(&pack, Quant::Int8).unwrap();
    if let Some(vad) = std::env::var_os("MYNAH_STT_HELPER_VAD") {
        model.enable_vad(&PathBuf::from(vad)).unwrap();
    }
    model.check_streaming().unwrap();
    model.check_language("en-US").unwrap();
    assert_eq!(model.sample_rate(), 16_000);
    model.reserve_batch(2).unwrap();
    let mut stream = model.open_stream("en-US", None).unwrap();
    let mut events = Vec::new();
    for _ in 0..25 {
        stream.feed(&[0.0f32; 1280], &mut events).unwrap();
    }
    stream.finish(&mut events).unwrap();
    stream.reset().unwrap();
    let text: String = events
        .iter()
        .filter_map(|event| match event {
            Event::Delta { text, .. } => Some(text.as_str()),
            Event::Eou { .. } => None,
        })
        .collect();
    assert_eq!(text.trim(), "", "silence decodes to no text: {events:?}");
}
