//! mynah-asr's C API (`vendor/mynah-asr/src/mynah_asr.h`, version 0.9.1), the part the helper calls, behind a safe
//! [`Model`] and [`MynahStream`].
//!
//! The rules the header sets, and how the types keep them:
//!
//! - one thread at a time per model: [`Model`] holds a raw pointer, so it is neither `Send` nor `Sync`, and the engine
//!   thread that loads it is the only one that ever touches it or its streams;
//! - `mynah_asr_enable_vad` mutates the model and must come before any stream opens: it takes `&mut Model`, and every
//!   open stream borrows the model;
//! - a stream must not outlive its model: [`MynahStream`] carries the model's lifetime, and closes in `Drop`;
//! - a result's text is valid only during the callback: the trampoline copies it into an owned [`Event`] at once, and no
//!   panic crosses back into C.

use std::{
    error::Error,
    ffi::{c_char, c_int, c_void, CStr, CString},
    fmt,
    marker::PhantomData,
    panic::{self, AssertUnwindSafe},
    path::Path,
    ptr::{self, NonNull},
};

use crate::engine::{EngineError, Event, Stream};

/// `mynah_asr_result` (mynah_asr.h): one callback's result. C's `bool` is Rust's `bool`. A streamed delta is always
/// final and the language is the stream's own, so the helper reads neither.
#[repr(C)]
struct RawResult {
    text: *const c_char,
    t0: f64,
    t1: f64,
    _is_final: bool,
    _lang: *const c_char,
    is_eou: bool,
}

/// The opaque `mynah_asr_model`.
#[repr(C)]
struct RawModel {
    _opaque: [u8; 0],
}

/// The opaque `mynah_asr_stream`.
#[repr(C)]
struct RawStream {
    _opaque: [u8; 0],
}

type ResultCallback = extern "C" fn(*const RawResult, *mut c_void);

extern "C" {
    fn mynah_asr_version() -> *const c_char;
    fn mynah_asr_load_quant(model_dir: *const c_char, quant: c_int) -> *mut RawModel;
    fn mynah_asr_free(model: *mut RawModel);
    fn mynah_asr_enable_vad(model: *mut RawModel, vad_dir: *const c_char) -> c_int;
    fn mynah_asr_has_vad(model: *const RawModel) -> c_int;
    fn mynah_asr_sample_rate(model: *const RawModel) -> c_int;
    fn mynah_asr_lang_id(model: *const RawModel, lang: *const c_char) -> c_int;
    fn mynah_asr_stream_unsupported(model: *const RawModel) -> *const c_char;
    fn mynah_asr_stream_open(
        model: *mut RawModel,
        lang: *const c_char,
        lookahead: c_int,
    ) -> *mut RawStream;
    fn mynah_asr_stream_step_batch(
        streams: *const *mut RawStream,
        batch: c_int,
        samples: *const *const f32,
        n_samples: *const usize,
        callback: Option<ResultCallback>,
        userdata: *const *mut c_void,
    ) -> c_int;
    fn mynah_asr_stream_batch_reserve(model: *mut RawModel, max_batch: c_int) -> c_int;
    fn mynah_asr_stream_finish(
        stream: *mut RawStream,
        callback: Option<ResultCallback>,
        userdata: *mut c_void,
    ) -> c_int;
    fn mynah_asr_stream_reset(stream: *mut RawStream, lang: *const c_char) -> c_int;
    fn mynah_asr_stream_close(stream: *mut RawStream);
}

/// The vendored library's version string (`0.9.1`).
#[must_use]
pub fn version() -> String {
    // SAFETY: mynah_asr_version returns a pointer to a static NUL-terminated string (MYNAH_ASR_VERSION).
    let raw = unsafe { mynah_asr_version() };
    if raw.is_null() {
        return String::new();
    }
    // SAFETY: non-null, static and NUL-terminated, as above.
    unsafe { CStr::from_ptr(raw) }
        .to_string_lossy()
        .into_owned()
}

/// How the model's large linears are held in memory (`MYNAH_ASR_QUANT_*`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Quant {
    /// f32 weights, about 2.5 GB for Nemotron 3.5.
    F32,
    /// Per-row int8, about 0.79 GB.
    #[default]
    Int8,
    /// Per-row int4.
    Int4,
}

impl Quant {
    fn raw(self) -> c_int {
        match self {
            Self::F32 => 0,
            Self::Int8 => 1,
            Self::Int4 => 2,
        }
    }
}

/// Why the model or a stream could not be set up.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum FfiError {
    /// A path or a language tag holds a NUL byte, or a path is not UTF-8.
    Argument { what: &'static str },
    /// `mynah_asr_load_quant` returned NULL (mynah printed why on stderr).
    Load { dir: String },
    /// `mynah_asr_enable_vad` could not load the Silero directory.
    Vad { dir: String },
    /// The model cannot stream (mynah's own words).
    NotStreaming { reason: String },
    /// The model does not know the language tag.
    Language { tag: String },
    /// `mynah_asr_stream_open` returned NULL.
    Open,
    /// `mynah_asr_stream_batch_reserve` failed (not a streaming pack, or out of memory).
    Reserve,
}

impl fmt::Display for FfiError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Argument { what } => {
                write!(f, "the {what} is not a C string (a NUL byte, or not UTF-8)")
            }
            Self::Load { dir } => write!(f, "mynah-asr could not load the model at {dir}"),
            Self::Vad { dir } => write!(f, "mynah-asr could not load the Silero VAD at {dir}"),
            Self::NotStreaming { reason } => write!(f, "the model cannot stream: {reason}"),
            Self::Language { tag } => write!(f, "the model does not know the language {tag:?}"),
            Self::Open => write!(f, "mynah-asr could not open a stream"),
            Self::Reserve => write!(f, "mynah-asr could not reserve the batched step's scratch"),
        }
    }
}

impl Error for FfiError {}

fn c_path(path: &Path, what: &'static str) -> Result<CString, FfiError> {
    let text = path.to_str().ok_or(FfiError::Argument { what })?;
    CString::new(text).map_err(|_nul| FfiError::Argument { what })
}

/// A loaded mynah model. Neither `Send` nor `Sync`: it lives and dies on the thread that loaded it.
#[derive(Debug)]
pub struct Model {
    raw: NonNull<RawModel>,
    /// The raw pointer already makes the type `!Send + !Sync`; this says so out loud.
    _single_thread: PhantomData<*mut RawModel>,
}

impl Model {
    /// Loads a converted pack (a directory with `mynah.json`, the weights, `tokens.json` and the mel filters).
    ///
    /// # Errors
    /// The path is not a C string, or mynah could not load the pack.
    pub fn load(dir: &Path, quant: Quant) -> Result<Self, FfiError> {
        let c_dir = c_path(dir, "model directory")?;
        // SAFETY: c_dir is a valid NUL-terminated string for the duration of the call; mynah copies what it keeps.
        let raw = unsafe { mynah_asr_load_quant(c_dir.as_ptr(), quant.raw()) };
        NonNull::new(raw)
            .map(|raw| Self {
                raw,
                _single_thread: PhantomData,
            })
            .ok_or_else(|| FfiError::Load {
                dir: dir.display().to_string(),
            })
    }

    /// Attaches a Silero VAD (a directory from mynah's `convert_silero.py`): every stream opened after it reports
    /// each end of utterance as an [`Event::Eou`]. Endpointing does not touch decoding.
    ///
    /// # Errors
    /// The path is not a C string, or mynah could not load the directory.
    pub fn enable_vad(&mut self, dir: &Path) -> Result<(), FfiError> {
        let c_dir = c_path(dir, "VAD directory")?;
        // SAFETY: self.raw is a live model owned by self, no stream is open (they borrow self, and this takes &mut
        // self), and c_dir outlives the call (mynah copies the path).
        let rc = unsafe { mynah_asr_enable_vad(self.raw.as_ptr(), c_dir.as_ptr()) };
        // SAFETY: as above; a read-only query.
        let attached = unsafe { mynah_asr_has_vad(self.raw.as_ptr()) } == 1;
        if rc == 0 && attached {
            Ok(())
        } else {
            Err(FfiError::Vad {
                dir: dir.display().to_string(),
            })
        }
    }

    /// The sample rate the pack's features were built for (16 kHz for every NeMo pack so far).
    #[must_use]
    pub fn sample_rate(&self) -> u32 {
        // SAFETY: self.raw is a live model; a read-only query.
        let rate = unsafe { mynah_asr_sample_rate(self.raw.as_ptr()) };
        u32::try_from(rate).unwrap_or(0)
    }

    /// Carves the batched step's scratch once, for up to `max_streams` streams, so a step allocates nothing after
    /// (`mynah_asr_stream_batch_reserve`). Without it the first step reserves lazily.
    ///
    /// # Errors
    /// The pack does not stream, or the scratch could not be allocated.
    pub fn reserve_batch(&mut self, max_streams: usize) -> Result<(), FfiError> {
        let max = c_int::try_from(max_streams.clamp(1, 256)).unwrap_or(1);
        // SAFETY: self.raw is a live model on this thread and no stream is stepping (this takes &mut self).
        let rc = unsafe { mynah_asr_stream_batch_reserve(self.raw.as_ptr(), max) };
        if rc == 0 {
            Ok(())
        } else {
            Err(FfiError::Reserve)
        }
    }

    /// Refuses a pack the cache-aware streaming path cannot serve, with mynah's reason.
    ///
    /// # Errors
    /// The pack cannot stream.
    pub fn check_streaming(&self) -> Result<(), FfiError> {
        // SAFETY: self.raw is a live model; the returned string is static (mynah_asr.h) or NULL.
        let reason = unsafe { mynah_asr_stream_unsupported(self.raw.as_ptr()) };
        if reason.is_null() {
            return Ok(());
        }
        // SAFETY: non-null, static and NUL-terminated, as the header documents.
        let reason = unsafe { CStr::from_ptr(reason) }
            .to_string_lossy()
            .into_owned();
        Err(FfiError::NotStreaming { reason })
    }

    /// Refuses a language tag the model does not know (`auto` asks Nemotron to detect).
    ///
    /// # Errors
    /// The tag is not a C string, or the model does not know it.
    pub fn check_language(&self, tag: &str) -> Result<(), FfiError> {
        let c_tag = CString::new(tag).map_err(|_nul| FfiError::Argument { what: "language" })?;
        // SAFETY: self.raw is a live model; c_tag outlives the call.
        let id = unsafe { mynah_asr_lang_id(self.raw.as_ptr(), c_tag.as_ptr()) };
        if id >= 0 {
            Ok(())
        } else {
            Err(FfiError::Language {
                tag: tag.to_string(),
            })
        }
    }

    /// Opens a stream in `tag`'s language at the model's default lookahead (`None`) or a given one.
    ///
    /// # Errors
    /// The tag is not a C string, or mynah could not open the stream.
    pub fn open_stream(
        &self,
        tag: &str,
        lookahead: Option<i32>,
    ) -> Result<MynahStream<'_>, FfiError> {
        let c_tag = CString::new(tag).map_err(|_nul| FfiError::Argument { what: "language" })?;
        // SAFETY: self.raw is a live model used only on this thread (Model is !Send + !Sync); the C side takes a
        // non-const pointer for its own bookkeeping, and no Rust reference to the model's memory exists. c_tag
        // outlives the call. -1 asks for the model's default lookahead.
        let raw = unsafe {
            mynah_asr_stream_open(self.raw.as_ptr(), c_tag.as_ptr(), lookahead.unwrap_or(-1))
        };
        NonNull::new(raw)
            .map(|raw| MynahStream {
                raw,
                _model: PhantomData,
            })
            .ok_or(FfiError::Open)
    }
}

impl Drop for Model {
    fn drop(&mut self) {
        // SAFETY: self.raw came from mynah_asr_load_quant and is freed once; every stream borrowed self and is gone.
        unsafe { mynah_asr_free(self.raw.as_ptr()) };
    }
}

/// One open mynah stream, borrowing its model.
#[derive(Debug)]
pub struct MynahStream<'model> {
    raw: NonNull<RawStream>,
    _model: PhantomData<&'model Model>,
}

impl Stream for MynahStream<'_> {
    /// Feeds through the batched step with a batch of one, as mynah's server does: that takes the stacked encoder
    /// path (a chunk as one GEMM, not a GEMV per frame; mynah measured 86.7 -> 16.8 ms per step), where
    /// `mynah_asr_stream_feed` takes the single path. The text is byte-identical by mynah's own rule (its
    /// IDENTITY gate); the VAD scan and the endpoint callback are the same.
    fn feed(&mut self, samples: &[f32], events: &mut Vec<Event>) -> Result<(), EngineError> {
        let streams = [self.raw.as_ptr()];
        let buffers = [samples.as_ptr()];
        let counts = [samples.len()];
        let userdata: [*mut c_void; 1] = [ptr::from_mut(events).cast()];
        // SAFETY: each array holds exactly one element, matching the batch of 1; self.raw is a live stream on its
        // model's thread; samples is valid for samples.len() reads during the call; the userdata is `events`,
        // borrowed mutably for exactly this call, and on_result is the only code that reads it.
        let rc = unsafe {
            mynah_asr_stream_step_batch(
                streams.as_ptr(),
                1,
                buffers.as_ptr(),
                counts.as_ptr(),
                Some(on_result),
                userdata.as_ptr(),
            )
        };
        if rc == 0 {
            Ok(())
        } else {
            Err(EngineError { call: "feed" })
        }
    }

    fn finish(&mut self, events: &mut Vec<Event>) -> Result<(), EngineError> {
        // SAFETY: as in feed.
        let rc = unsafe {
            mynah_asr_stream_finish(
                self.raw.as_ptr(),
                Some(on_result),
                ptr::from_mut(events).cast(),
            )
        };
        if rc == 0 {
            Ok(())
        } else {
            Err(EngineError { call: "finish" })
        }
    }

    fn reset(&mut self) -> Result<(), EngineError> {
        // SAFETY: self.raw is a live stream; NULL keeps the stream's language.
        let rc = unsafe { mynah_asr_stream_reset(self.raw.as_ptr(), ptr::null()) };
        if rc == 0 {
            Ok(())
        } else {
            Err(EngineError { call: "reset" })
        }
    }
}

impl Drop for MynahStream<'_> {
    fn drop(&mut self) {
        // SAFETY: self.raw came from mynah_asr_stream_open and is closed once, before its model (the borrow).
        unsafe { mynah_asr_stream_close(self.raw.as_ptr()) };
    }
}

/// The result callback: copies the result into an owned [`Event`] on the `Vec<Event>` the call passed as userdata.
extern "C" fn on_result(result: *const RawResult, userdata: *mut c_void) {
    let copied = panic::catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: mynah passes a pointer to a result that is valid for the duration of the callback, or NULL.
        let Some(result) = (unsafe { result.as_ref() }) else {
            return;
        };
        // SAFETY: userdata is the `&mut Vec<Event>` feed or finish passed for this very call, or NULL.
        let Some(events) = (unsafe { userdata.cast::<Vec<Event>>().as_mut() }) else {
            return;
        };
        if result.is_eou {
            events.push(Event::Eou { t: result.t1 });
            return;
        }
        let text = if result.text.is_null() {
            String::new()
        } else {
            // SAFETY: non-null and NUL-terminated, valid until the callback returns; copied here.
            unsafe { CStr::from_ptr(result.text) }
                .to_string_lossy()
                .into_owned()
        };
        events.push(Event::Delta {
            text,
            t0: result.t0,
            t1: result.t1,
        });
    }));
    if copied.is_err() {
        // A panic never unwinds into C; the result is lost and the stream goes on.
        eprintln!("vulpine-mynah-stt-helper: a result callback panicked; its result was dropped");
    }
}
