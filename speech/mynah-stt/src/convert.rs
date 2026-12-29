// `quantize_int8` and `quantize_int4` are ports of mynah-asr 0.9.1's `mynah_asr_quantize_int8` and
// `mynah_asr_quantize_int4` (src/qmat.c; https://github.com/mynah-org/mynah-asr), MIT License, Copyright (c) 2026
// Gabriele Mastrapasqua; the license is in vendor/mynah-asr/LICENSE. The rest of the file is ours.
//
//! Converts a Hugging Face Nemotron folder into the pack mynah-asr loads, with no Python.
//!
//! The pack is mynah's format: its `mynah.json`, `tokens.json` and `mel_filters.safetensors`, and the tensor names,
//! shapes and types its loader reads (`<name>.q8` or `<name>.q4`, with `<name>.scales`). The two quantizers are ported
//! from its C so that a pack made here holds the numbers mynah would have written (tests/convert.rs compares them).
//! The rest was written for that format: which linears are quantized, the Slaney mel filters, the token list and the
//! safetensors reader and writer in [`io`].

mod io;

use std::{
    f64::consts::PI,
    fs,
    path::{Path, PathBuf},
};

use anyhow::{anyhow, bail, ensure, Context as _, Result};
use serde_json::{Map, Value};

use crate::ffi::Quant;

pub use self::io::{f32_to_le_bytes, DType, SafetensorsWriter};

pub const NEMOTRON_0_6B_INT8_SHA256: &str =
    "2f5e1434382382e8e3fb7f43f0149799d4b38aa80a96f59e9dee6c3d7a03ef54";
pub const DEFAULT_LOG_ZERO_GUARD: f64 = 1.0 / 16_777_216.0;

const Q4_GROUP: usize = 32;
const MAX_CONFIG_JSON_BYTES: u64 = 4 * 1024 * 1024;
const MAX_PROCESSOR_JSON_BYTES: u64 = 1024 * 1024;
const MAX_TOKENIZER_JSON_BYTES: u64 = 64 * 1024 * 1024;
const MAX_VOCAB_SIZE: usize = 262_144;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConvertOptions {
    pub input_dir: PathBuf,
    pub output_dir: PathBuf,
    pub quant: Quant,
    pub delete_f32: bool,
    pub verify_sha256: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConvertReport {
    pub output_dir: PathBuf,
    pub weights_path: PathBuf,
    pub weights_bytes: u64,
    pub weights_sha256: String,
    pub quantized_tensors: usize,
    pub passthrough_tensors: usize,
}

#[derive(Debug, Clone)]
struct FeatureSpec {
    sample_rate: u32,
    n_mels: usize,
    n_fft: usize,
    win_length: usize,
    hop_length: usize,
    preemphasis: f64,
    log_zero_guard: f64,
    normalize: String,
}

pub fn convert_pack(opts: &ConvertOptions) -> Result<ConvertReport> {
    io::validate_safe_path(&opts.input_dir, "input directory")?;
    io::validate_safe_path(&opts.output_dir, "output directory")?;
    if let Some(expected) = &opts.verify_sha256 {
        ensure!(
            expected.len() == 64 && expected.bytes().all(|b| b.is_ascii_hexdigit()),
            "--verify-sha256 must be a 64-character hex digest"
        );
    }

    io::validate_input_dir(&opts.input_dir)?;
    io::ensure_private_dir(&opts.output_dir)?;

    let cfg_bytes = io::read_bounded_file(
        &opts.input_dir.join("config.json"),
        MAX_CONFIG_JSON_BYTES,
        "config.json",
    )?;
    let config: Value = serde_json::from_slice(&cfg_bytes).context("parse config.json")?;
    ensure!(config.is_object(), "config.json root must be a JSON object");

    let proc_path = opts.input_dir.join("processor_config.json");
    let processor: Option<Value> = if fs::symlink_metadata(&proc_path).is_ok() {
        let bytes = io::read_bounded_file(
            &proc_path,
            MAX_PROCESSOR_JSON_BYTES,
            "processor_config.json",
        )?;
        let val: Value = serde_json::from_slice(&bytes).context("parse processor_config.json")?;
        ensure!(
            val.is_object(),
            "processor_config.json root must be a JSON object"
        );
        Some(val)
    } else {
        None
    };

    let pieces = load_or_extract_tokens(&opts.input_dir)?;
    let feat = extract_feature_spec(&config, processor.as_ref())?;

    let in_weights = opts.input_dir.join("model.safetensors");
    let (mut wfile, file_len) = io::open_regular_nofollow(&in_weights, "model.safetensors")?;
    let (data_start, tensors) = io::parse_safetensors_header(&mut wfile, file_len)?;
    ensure!(!tensors.is_empty(), "model.safetensors contains no tensors");

    let has_prompt = tensors.contains_key("prompt_projector.linear_1.weight");
    let mynah_json = build_mynah_json(&config, &feat, pieces.len(), has_prompt)?;

    let (mel_fb, window) = build_mel_filters(&feat)?;
    let mut mel_out = SafetensorsWriter::new();
    mel_out.push(
        "mel_fb".to_string(),
        DType::F32,
        vec![(feat.n_fft / 2 + 1) as u64, feat.n_mels as u64],
        f32_to_le_bytes(&mel_fb),
    )?;
    mel_out.push(
        "window".to_string(),
        DType::F32,
        vec![feat.win_length as u64],
        f32_to_le_bytes(&window),
    )?;

    let mut out_w = SafetensorsWriter::new();
    let mut quantized_tensors = 0usize;
    let mut passthrough_tensors = 0usize;
    for (name, meta) in &tensors {
        let raw = io::read_tensor_bytes(&mut wfile, data_start, meta)?;
        let quantize = opts.quant != Quant::F32 && is_quantizable_linear(name);
        if quantize && meta.dtype.is_float32_convertible() && meta.shape.len() >= 2 {
            let rows = usize::try_from(meta.shape[0]).context("row count overflow")?;
            ensure!(
                rows > 0 && meta.n_elems > 0 && meta.n_elems.is_multiple_of(rows),
                "invalid 2D shape"
            );
            let cols = meta.n_elems / rows;
            let vals = io::decode_f32(&raw, meta.dtype, name)?;
            match opts.quant {
                Quant::Int8 => {
                    let (q8, scales) = quantize_int8(&vals, rows, cols)?;
                    #[expect(
                        clippy::cast_sign_loss,
                        reason = "the bytes of an i8, kept as they are"
                    )]
                    let q_bytes = q8.into_iter().map(|b| b as u8).collect();
                    out_w.push(
                        format!("{name}.q8"),
                        DType::I8,
                        vec![rows as u64, cols as u64],
                        q_bytes,
                    )?;
                    out_w.push(
                        format!("{name}.scales"),
                        DType::F32,
                        vec![rows as u64],
                        f32_to_le_bytes(&scales),
                    )?;
                    quantized_tensors += 1;
                }
                Quant::Int4 if cols.is_multiple_of(Q4_GROUP) => {
                    let (q4, scales) = quantize_int4(&vals, rows, cols)?;
                    out_w.push(
                        format!("{name}.q4"),
                        DType::U8,
                        vec![rows as u64, (cols / 2) as u64],
                        q4,
                    )?;
                    out_w.push(
                        format!("{name}.scales"),
                        DType::F32,
                        vec![rows as u64, (cols / Q4_GROUP) as u64],
                        f32_to_le_bytes(&scales),
                    )?;
                    quantized_tensors += 1;
                }
                Quant::Int4 | Quant::F32 => {
                    out_w.push(
                        name.clone(),
                        DType::F32,
                        meta.shape.clone(),
                        f32_to_le_bytes(&vals),
                    )?;
                    passthrough_tensors += 1;
                }
            }
        } else if meta.dtype.is_float32_convertible() {
            let vals = io::decode_f32(&raw, meta.dtype, name)?;
            out_w.push(
                name.clone(),
                DType::F32,
                meta.shape.clone(),
                f32_to_le_bytes(&vals),
            )?;
            passthrough_tensors += 1;
        } else {
            out_w.push(name.clone(), meta.dtype, meta.shape.clone(), raw)?;
            passthrough_tensors += 1;
        }
    }

    let wname = match opts.quant {
        Quant::F32 => "model.safetensors",
        Quant::Int8 => "model.int8.safetensors",
        Quant::Int4 => "model.int4.safetensors",
    };
    let (weights_path, weights_bytes, weights_sha256) =
        out_w.write_atomic(&opts.output_dir, wname)?;
    if let Some(expected) = &opts.verify_sha256 {
        if !weights_sha256.eq_ignore_ascii_case(expected) {
            drop(fs::remove_file(&weights_path));
            bail!(
                "{} sha256 {weights_sha256} does not match expected {expected}",
                weights_path.display()
            );
        }
    }

    let _ = mel_out.write_atomic(&opts.output_dir, "mel_filters.safetensors")?;
    let tokens_json = serde_json::to_string(&pieces).context("serialize tokens.json")?;
    io::atomic_write_bytes(&opts.output_dir, "tokens.json", tokens_json.as_bytes())?;
    let mynah_text = serde_json::to_string_pretty(&mynah_json).context("serialize mynah.json")?;
    io::atomic_write_bytes(
        &opts.output_dir,
        "mynah.json",
        format!("{mynah_text}\n").as_bytes(),
    )?;

    if opts.delete_f32 && opts.quant != Quant::F32 && opts.input_dir == opts.output_dir {
        fs::remove_file(&in_weights).with_context(|| format!("remove {}", in_weights.display()))?;
    }

    Ok(ConvertReport {
        output_dir: opts.output_dir.clone(),
        weights_path,
        weights_bytes,
        weights_sha256,
        quantized_tensors,
        passthrough_tensors,
    })
}

#[must_use]
pub fn is_quantizable_linear(name: &str) -> bool {
    if matches!(
        name,
        "joint.head.weight" | "aed.head.weight" | "enc_dec_proj.weight"
    ) {
        return true;
    }
    if let Some(rest) = name.strip_prefix("encoder.layers.") {
        if let Some((idx, suffix)) = rest.split_once('.') {
            if !idx.is_empty() && idx.bytes().all(|b| b.is_ascii_digit()) {
                return matches!(
                    suffix,
                    "feed_forward1.linear1.weight"
                        | "feed_forward1.linear2.weight"
                        | "feed_forward2.linear1.weight"
                        | "feed_forward2.linear2.weight"
                        | "self_attn.q_proj.weight"
                        | "self_attn.k_proj.weight"
                        | "self_attn.v_proj.weight"
                        | "self_attn.o_proj.weight"
                        | "conv.pointwise_conv1.weight"
                        | "conv.pointwise_conv2.weight"
                );
            }
        }
    }
    if let Some(rest) = name.strip_prefix("aed.layers.") {
        if let Some((idx, suffix)) = rest.split_once('.') {
            if !idx.is_empty() && idx.bytes().all(|b| b.is_ascii_digit()) {
                return matches!(
                    suffix,
                    "self_attn.q_proj.weight"
                        | "self_attn.k_proj.weight"
                        | "self_attn.v_proj.weight"
                        | "self_attn.o_proj.weight"
                        | "cross_attn.q_proj.weight"
                        | "cross_attn.k_proj.weight"
                        | "cross_attn.v_proj.weight"
                        | "cross_attn.o_proj.weight"
                        | "ffn.linear1.weight"
                        | "ffn.linear2.weight"
                );
            }
        }
    }
    false
}

/// One scale per row, each weight rounded to the nearest of 255 steps (a port of `mynah_asr_quantize_int8`).
///
/// # Errors
/// `weights` is not `rows` by `cols`, or one is not finite.
pub fn quantize_int8(weights: &[f32], rows: usize, cols: usize) -> Result<(Vec<i8>, Vec<f32>)> {
    let expected = rows
        .checked_mul(cols)
        .ok_or_else(|| anyhow!("int8 shape overflow"))?;
    ensure!(weights.len() == expected, "int8 input length mismatch");
    let mut out_q = vec![0i8; expected];
    let mut out_s = vec![0.0f32; rows];
    for i in 0..rows {
        let row = &weights[i * cols..(i + 1) * cols];
        let mut amax = 0.0f32;
        for &v in row {
            ensure!(v.is_finite(), "non-finite weight at row {i}");
            amax = amax.max(v.abs());
        }
        let scale = if amax > 0.0 { amax / 127.0 } else { 1.0 };
        out_s[i] = scale;
        let inv = 1.0f32 / scale;
        for (dst, &v) in out_q[i * cols..(i + 1) * cols].iter_mut().zip(row) {
            let scaled = v * inv;
            let r = if scaled >= 0.0 {
                scaled + 0.5
            } else {
                scaled - 0.5
            };
            *dst = (r as i32).clamp(-127, 127) as i8;
        }
    }
    Ok((out_q, out_s))
}

/// One scale per 32 weights of a row, two weights to a byte, the first in the low half (a port of
/// `mynah_asr_quantize_int4`).
///
/// # Errors
/// `weights` is not `rows` by `cols`, `cols` is not a multiple of 32, or a weight is not finite.
pub fn quantize_int4(weights: &[f32], rows: usize, cols: usize) -> Result<(Vec<u8>, Vec<f32>)> {
    ensure!(
        cols.is_multiple_of(Q4_GROUP),
        "int4 cols must be a multiple of {Q4_GROUP}"
    );
    let expected = rows
        .checked_mul(cols)
        .ok_or_else(|| anyhow!("int4 shape overflow"))?;
    ensure!(weights.len() == expected, "int4 input length mismatch");
    let groups = cols / Q4_GROUP;
    let mut out_q = vec![0u8; rows * (cols / 2)];
    let mut out_s = vec![0.0f32; rows * groups];
    for i in 0..rows {
        let row = &weights[i * cols..(i + 1) * cols];
        let qrow = &mut out_q[i * (cols / 2)..(i + 1) * (cols / 2)];
        let srow = &mut out_s[i * groups..(i + 1) * groups];
        for g in 0..groups {
            let grp = &row[g * Q4_GROUP..(g + 1) * Q4_GROUP];
            let mut amax = 0.0f32;
            for &v in grp {
                ensure!(v.is_finite(), "non-finite weight at row {i} group {g}");
                amax = amax.max(v.abs());
            }
            let scale = if amax > 0.0 { amax / 7.0 } else { 1.0 };
            srow[g] = scale;
            let inv = 1.0f32 / scale;
            for j in (0..Q4_GROUP).step_by(2) {
                let v0 = grp[j] * inv;
                let v1 = grp[j + 1] * inv;
                let q0 = ((if v0 >= 0.0 { v0 + 0.5 } else { v0 - 0.5 }) as i32).clamp(-8, 7);
                let q1 = ((if v1 >= 0.0 { v1 + 0.5 } else { v1 - 0.5 }) as i32).clamp(-8, 7);
                #[expect(
                    clippy::cast_sign_loss,
                    reason = "q is clamped to -8 or more, so q + 8 is 0 to 15"
                )]
                let packed = ((q0 + 8) as u8) | (((q1 + 8) as u8) << 4);
                qrow[(g * Q4_GROUP + j) / 2] = packed;
            }
        }
    }
    Ok((out_q, out_s))
}

fn build_mel_filters(spec: &FeatureSpec) -> Result<(Vec<f32>, Vec<f32>)> {
    let n_bins = spec.n_fft / 2 + 1;
    let sr = f64::from(spec.sample_rate);
    let min_mel = hz_to_mel_slaney(0.0);
    let max_mel = hz_to_mel_slaney(sr / 2.0);
    let n_pts = spec.n_mels + 2;
    let mel_f: Vec<f64> = (0..n_pts)
        .map(|i| mel_to_hz_slaney(min_mel + (i as f64 / (n_pts - 1) as f64) * (max_mel - min_mel)))
        .collect();
    let fftfreqs: Vec<f64> = (0..n_bins)
        .map(|b| b as f64 * sr / spec.n_fft as f64)
        .collect();

    let mut mel_fb = vec![0.0f32; n_bins * spec.n_mels];
    for m in 0..spec.n_mels {
        let (fl, fc, fr) = (mel_f[m], mel_f[m + 1], mel_f[m + 2]);
        ensure!(fc > fl && fr > fc && fr > fl, "degenerate mel band {m}");
        let enorm = 2.0 / (fr - fl);
        for (b, &freq) in fftfreqs.iter().enumerate() {
            let val = ((freq - fl) / (fc - fl))
                .min((fr - freq) / (fr - fc))
                .max(0.0)
                * enorm;
            mel_fb[b * spec.n_mels + m] = val as f32;
        }
    }

    let window: Vec<f32> = if spec.win_length == 1 {
        vec![1.0]
    } else {
        let denom = (spec.win_length - 1) as f64;
        (0..spec.win_length)
            .map(|i| (0.5 - 0.5 * (2.0 * PI * i as f64 / denom).cos()) as f32)
            .collect()
    };
    Ok((mel_fb, window))
}

fn hz_to_mel_slaney(freq: f64) -> f64 {
    const F_SP: f64 = 200.0 / 3.0;
    const MIN_LOG_HZ: f64 = 1000.0;
    const MIN_LOG_MEL: f64 = MIN_LOG_HZ / F_SP;
    let logstep = 6.4f64.ln() / 27.0;
    if freq >= MIN_LOG_HZ {
        MIN_LOG_MEL + (freq / MIN_LOG_HZ).ln() / logstep
    } else {
        freq / F_SP
    }
}

fn mel_to_hz_slaney(mel: f64) -> f64 {
    const F_SP: f64 = 200.0 / 3.0;
    const MIN_LOG_HZ: f64 = 1000.0;
    const MIN_LOG_MEL: f64 = MIN_LOG_HZ / F_SP;
    let logstep = 6.4f64.ln() / 27.0;
    if mel >= MIN_LOG_MEL {
        MIN_LOG_HZ * (logstep * (mel - MIN_LOG_MEL)).exp()
    } else {
        mel * F_SP
    }
}

fn load_or_extract_tokens(input_dir: &Path) -> Result<Vec<String>> {
    let tok_path = input_dir.join("tokenizer.json");
    if fs::symlink_metadata(&tok_path).is_ok() {
        let bytes = io::read_bounded_file(&tok_path, MAX_TOKENIZER_JSON_BYTES, "tokenizer.json")?;
        let val: Value = serde_json::from_slice(&bytes).context("parse tokenizer.json")?;
        return extract_tokens_from_hf(&val);
    }
    let bytes = io::read_bounded_file(
        &input_dir.join("tokens.json"),
        MAX_TOKENIZER_JSON_BYTES,
        "tokens.json",
    )?;
    let arr: Vec<String> = serde_json::from_slice(&bytes).context("parse tokens.json")?;
    ensure!(
        !arr.is_empty() && arr.len() <= MAX_VOCAB_SIZE,
        "invalid tokens.json length"
    );
    Ok(arr)
}

fn extract_tokens_from_hf(val: &Value) -> Result<Vec<String>> {
    let vocab = val
        .get("model")
        .and_then(|m| m.get("vocab"))
        .ok_or_else(|| anyhow!("tokenizer.json missing model.vocab"))?;

    let mut pieces = match vocab {
        Value::Array(items) => {
            ensure!(
                !items.is_empty() && items.len() <= MAX_VOCAB_SIZE,
                "vocab size out of bounds"
            );
            let mut out = Vec::with_capacity(items.len());
            for (idx, item) in items.iter().enumerate() {
                let piece = item
                    .as_array()
                    .and_then(|p| p.first())
                    .and_then(Value::as_str)
                    .ok_or_else(|| anyhow!("tokenizer.json vocab[{idx}] invalid"))?;
                out.push(piece.to_string());
            }
            out
        }
        Value::Object(map) => {
            ensure!(
                !map.is_empty() && map.len() <= MAX_VOCAB_SIZE,
                "vocab size out of bounds"
            );
            let mut max_id = 0usize;
            for (piece, id_val) in map {
                let id = id_val
                    .as_u64()
                    .and_then(|v| usize::try_from(v).ok())
                    .ok_or_else(|| anyhow!("tokenizer.json piece {piece:?} invalid id"))?;
                ensure!(id < MAX_VOCAB_SIZE, "token id {id} exceeds cap");
                max_id = max_id.max(id);
            }
            let mut out = vec![String::new(); max_id + 1];
            for (piece, id_val) in map {
                out[id_val.as_u64().unwrap_or(0) as usize] = piece.clone();
            }
            out
        }
        _ => bail!("tokenizer.json model.vocab must be array or object"),
    };

    if let Some(added) = val.get("added_tokens").and_then(Value::as_array) {
        for entry in added {
            let Some(id) = entry
                .get("id")
                .and_then(Value::as_u64)
                .and_then(|v| usize::try_from(v).ok())
            else {
                continue;
            };
            let Some(content) = entry.get("content").and_then(Value::as_str) else {
                continue;
            };
            ensure!(id < MAX_VOCAB_SIZE, "added_tokens id {id} exceeds cap");
            if id >= pieces.len() {
                pieces.resize(id + 1, String::new());
            }
            pieces[id] = content.to_string();
        }
    }
    ensure!(!pieces.is_empty(), "extracted empty vocabulary");
    Ok(pieces)
}

fn extract_feature_spec(config: &Value, processor: Option<&Value>) -> Result<FeatureSpec> {
    let fe = processor
        .and_then(|p| p.get("feature_extractor").or(Some(p)))
        .or_else(|| config.get("features"))
        .or_else(|| config.get("preprocessor"));

    let sample_rate = u32::try_from(
        fe.and_then(|o| o.get("sampling_rate").or_else(|| o.get("sample_rate")))
            .and_then(Value::as_u64)
            .unwrap_or(16_000),
    )
    .context("sample_rate out of range")?;
    ensure!(
        (1..=192_000).contains(&sample_rate),
        "sample_rate out of range"
    );

    let n_mels = fe
        .and_then(|o| {
            o.get("feature_size")
                .or_else(|| o.get("n_mels"))
                .or_else(|| o.get("features"))
        })
        .and_then(Value::as_u64)
        .unwrap_or(128) as usize;
    ensure!((1..=1024).contains(&n_mels), "n_mels out of range");

    let n_fft = fe
        .and_then(|o| o.get("n_fft"))
        .and_then(Value::as_u64)
        .unwrap_or(512) as usize;
    ensure!(
        (16..=16_384).contains(&n_fft) && n_fft.is_power_of_two(),
        "invalid n_fft"
    );

    #[expect(
        clippy::cast_sign_loss,
        reason = "a negative size saturates to 0, which the range check refuses"
    )]
    let win_length = fe
        .and_then(|o| o.get("win_length").and_then(Value::as_u64))
        .or_else(|| {
            fe.and_then(|o| o.get("window_size").and_then(Value::as_f64))
                .map(|s| (s * f64::from(sample_rate)).round() as u64)
        })
        .unwrap_or(400) as usize;
    ensure!((1..=n_fft).contains(&win_length), "win_length out of range");

    #[expect(
        clippy::cast_sign_loss,
        reason = "a negative size saturates to 0, which the range check refuses"
    )]
    let hop_length = fe
        .and_then(|o| o.get("hop_length").and_then(Value::as_u64))
        .or_else(|| {
            fe.and_then(|o| o.get("window_stride").and_then(Value::as_f64))
                .map(|s| (s * f64::from(sample_rate)).round() as u64)
        })
        .unwrap_or(160) as usize;
    ensure!((1..=n_fft).contains(&hop_length), "hop_length out of range");

    let preemphasis = fe
        .and_then(|o| o.get("preemphasis").and_then(Value::as_f64))
        .unwrap_or(0.97);
    ensure!(
        preemphasis.is_finite() && (0.0..1.0).contains(&preemphasis),
        "invalid preemphasis"
    );

    let log_zero_guard = fe
        .and_then(|o| {
            o.get("log_zero_guard_value")
                .or_else(|| o.get("log_zero_guard"))
                .and_then(Value::as_f64)
        })
        .unwrap_or(DEFAULT_LOG_ZERO_GUARD);
    ensure!(
        log_zero_guard.is_finite() && log_zero_guard > 0.0,
        "invalid log_zero_guard"
    );

    let normalize = fe
        .and_then(|o| o.get("normalize"))
        .and_then(Value::as_str)
        .unwrap_or("none")
        .to_string();

    Ok(FeatureSpec {
        sample_rate,
        n_mels,
        n_fft,
        win_length,
        hop_length,
        preemphasis,
        log_zero_guard,
        normalize,
    })
}

fn build_mynah_json(
    config: &Value,
    feat: &FeatureSpec,
    vocab_len: usize,
    has_prompt: bool,
) -> Result<Value> {
    let enc = config
        .get("encoder_config")
        .or_else(|| config.get("encoder"));
    let dec = config
        .get("decoder_config")
        .or_else(|| config.get("decoder"));

    let subsampling = enc
        .and_then(|e| e.get("subsampling"))
        .and_then(Value::as_str)
        .unwrap_or("dw_striding_causal");
    let sub_factor = enc
        .and_then(|e| e.get("subsampling_factor"))
        .and_then(Value::as_u64)
        .unwrap_or(8);
    ensure!(
        sub_factor == 8,
        "encoder.subsampling_factor {sub_factor} unsupported"
    );
    let xscaling = enc
        .and_then(|e| e.get("xscaling"))
        .and_then(Value::as_bool)
        .unwrap_or(false);

    let dec_type = dec
        .and_then(|d| d.get("type"))
        .and_then(Value::as_str)
        .unwrap_or("rnnt");
    let blank_id = config
        .get("blank_id")
        .or_else(|| dec.and_then(|d| d.get("blank_id")))
        .and_then(Value::as_u64)
        .unwrap_or(vocab_len as u64);
    let max_symbols = config
        .get("max_symbols_per_step")
        .or_else(|| dec.and_then(|d| d.get("max_symbols_per_step")))
        .or_else(|| {
            config
                .get("decoding_config")
                .and_then(|d| d.get("max_symbols"))
        })
        .and_then(Value::as_u64)
        .unwrap_or(10);
    ensure!(
        (1..=1024).contains(&max_symbols),
        "max_symbols_per_step out of range"
    );

    let durations: Vec<i64> = config
        .get("durations")
        .or_else(|| dec.and_then(|d| d.get("durations")))
        .or_else(|| config.get("tdt_durations"))
        .and_then(Value::as_array)
        .map(|a| a.iter().filter_map(Value::as_i64).collect())
        .unwrap_or_default();

    let presets = parse_att_context_presets(config, enc)?;
    let def_idx = config
        .get("streaming")
        .and_then(|s| s.get("default_preset_index"))
        .and_then(Value::as_u64)
        .unwrap_or(0) as usize;
    ensure!(
        def_idx < presets.len(),
        "default_preset_index out of bounds"
    );

    let mut root = Map::new();
    root.insert(
        "weights".to_string(),
        Value::String("model.safetensors".to_string()),
    );
    root.insert(
        "encoder".to_string(),
        serde_json::json!({
            "subsampling": subsampling,
            "subsampling_factor": sub_factor,
            "xscaling": xscaling,
        }),
    );
    root.insert(
        "decoder".to_string(),
        serde_json::json!({
            "type": dec_type,
            "blank_id": blank_id,
            "max_symbols_per_step": max_symbols,
            "durations": durations,
        }),
    );
    root.insert(
        "features".to_string(),
        serde_json::json!({
            "sample_rate": feat.sample_rate,
            "n_mels": feat.n_mels,
            "n_fft": feat.n_fft,
            "win_length": feat.win_length,
            "hop_length": feat.hop_length,
            "preemphasis": feat.preemphasis,
            "log_zero_guard": feat.log_zero_guard,
            "normalize": feat.normalize,
        }),
    );
    root.insert(
        "streaming".to_string(),
        serde_json::json!({
            "att_context_presets": presets,
            "default_preset_index": def_idx,
        }),
    );
    if let Some(prompt) = extract_prompt_section(config, has_prompt) {
        root.insert("prompt".to_string(), prompt);
    }
    Ok(Value::Object(root))
}

fn parse_att_context_presets(config: &Value, enc: Option<&Value>) -> Result<Vec<[i64; 2]>> {
    let raw = config
        .get("streaming")
        .and_then(|s| s.get("att_context_presets"))
        .or_else(|| enc.and_then(|e| e.get("att_context_size")))
        .or_else(|| config.get("att_context_size"));
    let Some(val) = raw else {
        return Ok(vec![[70, 3], [70, 0], [70, 6], [70, 13]]);
    };
    let arr = val
        .as_array()
        .ok_or_else(|| anyhow!("att_context_presets must be array"))?;
    ensure!(
        !arr.is_empty() && arr.len() <= 8,
        "att_context_presets length must be 1..=8"
    );
    if let [left, right] = arr.as_slice() {
        if let (Some(l), Some(r)) = (left.as_i64(), right.as_i64()) {
            ensure!(l >= 0 && r >= 0, "att_context_presets must be non-negative");
            return Ok(vec![[l, r]]);
        }
    }
    let mut presets = Vec::with_capacity(arr.len());
    for item in arr {
        let pair = item
            .as_array()
            .ok_or_else(|| anyhow!("malformed att_context_presets entry"))?;
        ensure!(
            pair.len() == 2,
            "att_context_presets pair must have 2 elements"
        );
        let l = pair[0]
            .as_i64()
            .ok_or_else(|| anyhow!("preset left must be integer"))?;
        let r = pair[1]
            .as_i64()
            .ok_or_else(|| anyhow!("preset right must be integer"))?;
        ensure!(l >= 0 && r >= 0, "att_context_presets must be non-negative");
        presets.push([l, r]);
    }
    Ok(presets)
}

fn extract_prompt_section(config: &Value, has_prompt: bool) -> Option<Value> {
    if let Some(prompt) = config.get("prompt").and_then(Value::as_object) {
        let dict = prompt.get("dictionary")?.as_object()?;
        let default_id = prompt
            .get("default_id")
            .and_then(Value::as_i64)
            .unwrap_or(0);
        return Some(serde_json::json!({
            "default_id": default_id,
            "dictionary": dict,
        }));
    }
    if let Some(dict) = config
        .get("prompt_dictionary")
        .or_else(|| config.get("lang_to_id"))
        .and_then(Value::as_object)
    {
        return Some(serde_json::json!({
            "default_id": 0,
            "dictionary": dict,
        }));
    }
    has_prompt.then(|| {
        serde_json::json!({
            "default_id": 0,
            "dictionary": { "auto": 0, "en-US": 1 },
        })
    })
}
