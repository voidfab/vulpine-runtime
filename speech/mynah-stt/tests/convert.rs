use std::{
    ffi::c_int,
    fs,
    path::{Path, PathBuf},
};

use mynah_stt_helper::{
    convert::{
        convert_pack, f32_to_le_bytes, quantize_int4, quantize_int8, ConvertOptions, DType,
        SafetensorsWriter, DEFAULT_LOG_ZERO_GUARD,
    },
    engine::Stream as _,
    ffi::{Model, Quant},
};

const SYNTHETIC_INT8_GOLDEN_SHA256: &str =
    "996956a29d52b876ca4b78a544a62eacb32377b85775bdff571d3988a2245e69";

extern "C" {
    fn mynah_asr_quantize_int8(
        w: *const f32,
        n: c_int,
        k: c_int,
        out_q: *mut i8,
        out_scales: *mut f32,
    );
    fn mynah_asr_quantize_int4(
        w: *const f32,
        n: c_int,
        k: c_int,
        out_q: *mut u8,
        out_scales: *mut f32,
    );
}

fn scratch(name: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("target/mynah-stt-convert-tests")
        .join(name);
    if dir.exists() {
        fs::remove_dir_all(&dir).unwrap();
    }
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn det_vals(len: usize, seed: u32) -> Vec<f32> {
    let mut x = seed ^ 0x9e37_79b9;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        let unit = ((x as f64) / (u32::MAX as f64)) * 2.0 - 1.0;
        out.push((unit * 0.25) as f32);
    }
    out
}

fn f32_to_bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&((v.to_bits() >> 16) as u16).to_le_bytes());
    }
    out
}

fn add_f32(st: &mut SafetensorsWriter, name: &str, shape: &[u64], seed: u32) {
    let n: usize = shape.iter().map(|&d| d as usize).product();
    st.push(
        name.to_string(),
        DType::F32,
        shape.to_vec(),
        f32_to_le_bytes(&det_vals(n, seed)),
    )
    .unwrap();
}

fn add_bf16(st: &mut SafetensorsWriter, name: &str, shape: &[u64], seed: u32) {
    let n: usize = shape.iter().map(|&d| d as usize).product();
    st.push(
        name.to_string(),
        DType::BF16,
        shape.to_vec(),
        f32_to_bf16_bytes(&det_vals(n, seed)),
    )
    .unwrap();
}

fn write_synthetic_hf_nemotron(dir: &Path) {
    fs::create_dir_all(dir).unwrap();
    let (n_mels, ss_ch, d_model, ffn_dim) = (16u64, 4u64, 8u64, 16u64);
    let (n_heads, d_head, conv_k, hidden, vocab) = (2u64, 4u64, 3u64, 8u64, 4u64);
    let (num_prompts, prompt_inter, ss_flat) = (2u64, 4u64, ss_ch * 3);

    fs::write(
        dir.join("config.json"),
        serde_json::to_vec_pretty(&serde_json::json!({
            "encoder_config": {
                "subsampling": "dw_striding_causal",
                "subsampling_factor": 8,
                "xscaling": false,
                "att_context_size": [[70, 3], [70, 0]]
            },
            "decoder_config": {
                "type": "rnnt",
                "blank_id": 3,
                "max_symbols_per_step": 4,
                "durations": []
            },
            "prompt": {
                "default_id": 0,
                "dictionary": { "auto": 0, "en-US": 1 }
            }
        }))
        .unwrap(),
    )
    .unwrap();

    fs::write(
        dir.join("processor_config.json"),
        serde_json::to_vec_pretty(&serde_json::json!({
            "sampling_rate": 16000,
            "feature_size": n_mels,
            "n_fft": 512,
            "win_length": 400,
            "hop_length": 160,
            "preemphasis": 0.97,
            "log_zero_guard_value": DEFAULT_LOG_ZERO_GUARD,
            "normalize": "none"
        }))
        .unwrap(),
    )
    .unwrap();

    fs::write(
        dir.join("tokenizer.json"),
        serde_json::to_vec_pretty(&serde_json::json!({
            "model": {
                "vocab": [
                    ["<unk>", 0.0],
                    ["\u{2581}hi", -1.0],
                    ["\u{2581}fox", -1.5],
                    ["<blank>", 0.0]
                ]
            }
        }))
        .unwrap(),
    )
    .unwrap();

    let mut st = SafetensorsWriter::new();
    add_f32(
        &mut st,
        "encoder.subsampling.conv_in.weight",
        &[ss_ch, 1, 3, 3],
        1,
    );
    add_f32(&mut st, "encoder.subsampling.conv_in.bias", &[ss_ch], 2);
    for i in 0..2u32 {
        add_f32(
            &mut st,
            &format!("encoder.subsampling.layers.{i}.depthwise_conv.weight"),
            &[ss_ch, 1, 3, 3],
            10 + i,
        );
        add_f32(
            &mut st,
            &format!("encoder.subsampling.layers.{i}.depthwise_conv.bias"),
            &[ss_ch],
            20 + i,
        );
        add_f32(
            &mut st,
            &format!("encoder.subsampling.layers.{i}.pointwise_conv.weight"),
            &[ss_ch, ss_ch, 1, 1],
            30 + i,
        );
        add_f32(
            &mut st,
            &format!("encoder.subsampling.layers.{i}.pointwise_conv.bias"),
            &[ss_ch],
            40 + i,
        );
    }
    add_f32(
        &mut st,
        "encoder.subsampling.linear.weight",
        &[d_model, ss_flat],
        50,
    );
    add_f32(&mut st, "encoder.subsampling.linear.bias", &[d_model], 51);

    let p = "encoder.layers.0";
    for (i, norm) in [
        "norm_feed_forward1",
        "norm_self_att",
        "norm_conv",
        "conv.norm",
        "norm_feed_forward2",
        "norm_out",
    ]
    .iter()
    .enumerate()
    {
        add_f32(
            &mut st,
            &format!("{p}.{norm}.weight"),
            &[d_model],
            60 + i as u32,
        );
        add_f32(
            &mut st,
            &format!("{p}.{norm}.bias"),
            &[d_model],
            70 + i as u32,
        );
    }
    add_f32(
        &mut st,
        &format!("{p}.self_attn.relative_k_proj.weight"),
        &[d_model, d_model],
        80,
    );
    add_f32(
        &mut st,
        &format!("{p}.self_attn.bias_u"),
        &[n_heads, d_head],
        81,
    );
    add_f32(
        &mut st,
        &format!("{p}.self_attn.bias_v"),
        &[n_heads, d_head],
        82,
    );
    add_f32(
        &mut st,
        &format!("{p}.conv.depthwise_conv.weight"),
        &[d_model, 1, conv_k],
        83,
    );

    add_bf16(
        &mut st,
        &format!("{p}.feed_forward1.linear1.weight"),
        &[ffn_dim, d_model],
        100,
    );
    add_f32(
        &mut st,
        &format!("{p}.feed_forward1.linear2.weight"),
        &[d_model, ffn_dim],
        101,
    );
    add_f32(
        &mut st,
        &format!("{p}.feed_forward2.linear1.weight"),
        &[ffn_dim, d_model],
        102,
    );
    add_f32(
        &mut st,
        &format!("{p}.feed_forward2.linear2.weight"),
        &[d_model, ffn_dim],
        103,
    );
    add_f32(
        &mut st,
        &format!("{p}.self_attn.q_proj.weight"),
        &[d_model, d_model],
        104,
    );
    add_f32(
        &mut st,
        &format!("{p}.self_attn.k_proj.weight"),
        &[d_model, d_model],
        105,
    );
    add_f32(
        &mut st,
        &format!("{p}.self_attn.v_proj.weight"),
        &[d_model, d_model],
        106,
    );
    add_f32(
        &mut st,
        &format!("{p}.self_attn.o_proj.weight"),
        &[d_model, d_model],
        107,
    );
    add_f32(
        &mut st,
        &format!("{p}.conv.pointwise_conv1.weight"),
        &[2 * d_model, d_model, 1],
        108,
    );
    add_f32(
        &mut st,
        &format!("{p}.conv.pointwise_conv2.weight"),
        &[d_model, d_model, 1],
        109,
    );

    add_f32(
        &mut st,
        "prompt_projector.linear_1.weight",
        &[prompt_inter, d_model + num_prompts],
        120,
    );
    add_f32(
        &mut st,
        "prompt_projector.linear_1.bias",
        &[prompt_inter],
        121,
    );
    add_f32(
        &mut st,
        "prompt_projector.linear_2.weight",
        &[d_model, prompt_inter],
        122,
    );
    add_f32(&mut st, "prompt_projector.linear_2.bias", &[d_model], 123);
    add_f32(&mut st, "encoder_projector.weight", &[hidden, d_model], 124);
    add_f32(&mut st, "encoder_projector.bias", &[hidden], 125);

    add_f32(&mut st, "decoder.embedding.weight", &[vocab, hidden], 130);
    add_f32(
        &mut st,
        "decoder.decoder_projector.weight",
        &[hidden, hidden],
        131,
    );
    add_f32(&mut st, "decoder.decoder_projector.bias", &[hidden], 132);
    add_f32(
        &mut st,
        "decoder.lstm.weight_ih_l0",
        &[4 * hidden, hidden],
        133,
    );
    add_f32(
        &mut st,
        "decoder.lstm.weight_hh_l0",
        &[4 * hidden, hidden],
        134,
    );
    add_f32(&mut st, "decoder.lstm.bias_ih_l0", &[4 * hidden], 135);
    add_f32(&mut st, "decoder.lstm.bias_hh_l0", &[4 * hidden], 136);
    add_f32(&mut st, "joint.head.weight", &[vocab, hidden], 137);
    st.push(
        "joint.head.bias".to_string(),
        DType::F32,
        vec![vocab],
        f32_to_le_bytes(&[0.0, 0.0, 0.0, 10.0]),
    )
    .unwrap();
    st.write_atomic(dir, "model.safetensors").unwrap();
}

#[test]
fn quantizers_match_vendored_c_bit_for_bit() {
    let (rows, cols) = (4usize, 64usize);
    let mut weights = det_vals(rows * cols, 42);
    weights[0..cols].fill(0.0);
    weights[cols] = 1.0;
    weights[cols + 1] = -1.0;
    weights[cols + 2] = 0.5 / 127.0;

    let (rust_q8, rust_s8) = quantize_int8(&weights, rows, cols).unwrap();
    let mut c_q8 = vec![0i8; rows * cols];
    let mut c_s8 = vec![0.0f32; rows];
    // SAFETY: buffers match rows*cols and rows for valid C quantizer call.
    unsafe {
        mynah_asr_quantize_int8(
            weights.as_ptr(),
            rows as c_int,
            cols as c_int,
            c_q8.as_mut_ptr(),
            c_s8.as_mut_ptr(),
        );
    }
    assert_eq!(rust_q8, c_q8);
    for (a, b) in rust_s8.iter().zip(&c_s8) {
        assert!(
            a.to_bits().abs_diff(b.to_bits()) <= 1,
            "int8 scale diff: {a} vs {b}"
        );
    }

    let (rust_q4, rust_s4) = quantize_int4(&weights, rows, cols).unwrap();
    let mut c_q4 = vec![0u8; rows * (cols / 2)];
    let mut c_s4 = vec![0.0f32; rows * (cols / 32)];
    // SAFETY: buffers match rows*(cols/2) and rows*(cols/32) for valid C quantizer call.
    unsafe {
        mynah_asr_quantize_int4(
            weights.as_ptr(),
            rows as c_int,
            cols as c_int,
            c_q4.as_mut_ptr(),
            c_s4.as_mut_ptr(),
        );
    }
    assert_eq!(rust_q4, c_q4);
    for (a, b) in rust_s4.iter().zip(&c_s4) {
        assert!(
            a.to_bits().abs_diff(b.to_bits()) <= 1,
            "int4 scale diff: {a} vs {b}"
        );
    }
}

#[test]
fn convert_synthetic_nemotron_golden_sha256_and_loads_in_mynah() {
    let root = scratch("golden");
    let input = root.join("hf-in");
    let out_a = root.join("pack-a");
    let out_b = root.join("pack-b");
    write_synthetic_hf_nemotron(&input);

    let rep_a = convert_pack(&ConvertOptions {
        input_dir: input.clone(),
        output_dir: out_a.clone(),
        quant: Quant::Int8,
        delete_f32: false,
        verify_sha256: None,
    })
    .unwrap();
    let rep_b = convert_pack(&ConvertOptions {
        input_dir: input.clone(),
        output_dir: out_b,
        quant: Quant::Int8,
        delete_f32: false,
        verify_sha256: Some(rep_a.weights_sha256.clone()),
    })
    .unwrap();

    assert_eq!(rep_a.quantized_tensors, 11);
    assert_eq!(rep_a.weights_sha256, rep_b.weights_sha256);
    assert_eq!(
        fs::read(&rep_a.weights_path).unwrap(),
        fs::read(&rep_b.weights_path).unwrap()
    );

    let mismatch = convert_pack(&ConvertOptions {
        input_dir: input,
        output_dir: root.join("pack-bad-hash"),
        quant: Quant::Int8,
        delete_f32: false,
        verify_sha256: Some("f".repeat(64)),
    })
    .unwrap_err();
    assert!(
        mismatch.to_string().contains("does not match"),
        "{mismatch}"
    );

    let mut model = Model::load(&out_a, Quant::Int8).unwrap();
    model.check_streaming().unwrap();
    model.check_language("en-US").unwrap();
    assert_eq!(model.sample_rate(), 16_000);
    model.reserve_batch(1).unwrap();
    let mut stream = model.open_stream("en-US", None).unwrap();
    let mut events = Vec::new();
    stream.feed(&[0.0f32; 6400], &mut events).unwrap();
    stream.finish(&mut events).unwrap();

    assert_eq!(rep_a.weights_sha256, SYNTHETIC_INT8_GOLDEN_SHA256);
}

#[test]
fn convert_refuses_traversal_symlinks_and_malformed_headers() {
    let root = scratch("guards");
    let input = root.join("hf-in");
    write_synthetic_hf_nemotron(&input);

    for (in_d, out_d) in [
        (input.join("..").join("hf-in"), root.join("out-1")),
        (input.clone(), root.join("sub").join("..").join("out-2")),
    ] {
        let err = convert_pack(&ConvertOptions {
            input_dir: in_d,
            output_dir: out_d,
            quant: Quant::Int8,
            delete_f32: false,
            verify_sha256: None,
        })
        .unwrap_err();
        assert!(err.to_string().contains("traversal"), "{err}");
    }

    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;
        let sym_in = root.join("sym-in");
        symlink(&input, &sym_in).unwrap();
        let err = convert_pack(&ConvertOptions {
            input_dir: sym_in,
            output_dir: root.join("out-sym"),
            quant: Quant::Int8,
            delete_f32: false,
            verify_sha256: None,
        })
        .unwrap_err();
        assert!(err.to_string().contains("symlink"), "{err}");

        let sym_out = root.join("sym-out");
        let real_out = root.join("real-out");
        fs::create_dir_all(&real_out).unwrap();
        symlink(&real_out, &sym_out).unwrap();
        let err = convert_pack(&ConvertOptions {
            input_dir: input.clone(),
            output_dir: sym_out,
            quant: Quant::Int8,
            delete_f32: false,
            verify_sha256: None,
        })
        .unwrap_err();
        assert!(err.to_string().contains("symlink"), "{err}");

        let sym_weights_dir = root.join("sym-weights-in");
        write_synthetic_hf_nemotron(&sym_weights_dir);
        fs::remove_file(sym_weights_dir.join("model.safetensors")).unwrap();
        symlink(
            input.join("model.safetensors"),
            sym_weights_dir.join("model.safetensors"),
        )
        .unwrap();
        let err = convert_pack(&ConvertOptions {
            input_dir: sym_weights_dir,
            output_dir: root.join("out-sym-weights"),
            quant: Quant::Int8,
            delete_f32: false,
            verify_sha256: None,
        })
        .unwrap_err();
        assert!(err.to_string().contains("symlink"), "{err}");
    }

    let bad_cases: [(&str, Vec<u8>); 5] = [
        ("short", vec![1, 2, 3]),
        ("zero-hdr", 0u64.to_le_bytes().to_vec()),
        ("overflow-hdr", u64::MAX.to_le_bytes().to_vec()),
        ("oob-offsets", {
            let hdr = br#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#;
            let mut v = (hdr.len() as u64).to_le_bytes().to_vec();
            v.extend_from_slice(hdr);
            v.extend_from_slice(&[0u8; 4]);
            v
        }),
        ("nan-weight", {
            let hdr =
                br#"{"joint.head.weight":{"dtype":"F32","shape":[1,1],"data_offsets":[0,4]}}"#;
            let mut v = (hdr.len() as u64).to_le_bytes().to_vec();
            v.extend_from_slice(hdr);
            v.extend_from_slice(&f32::NAN.to_le_bytes());
            v
        }),
    ];
    for (tag, payload) in bad_cases {
        let bad_dir = root.join(format!("bad-{tag}"));
        write_synthetic_hf_nemotron(&bad_dir);
        fs::write(bad_dir.join("model.safetensors"), payload).unwrap();
        let err = convert_pack(&ConvertOptions {
            input_dir: bad_dir,
            output_dir: root.join(format!("out-{tag}")),
            quant: Quant::Int8,
            delete_f32: false,
            verify_sha256: None,
        })
        .unwrap_err();
        assert!(!err.to_string().is_empty(), "case {tag} must fail");
    }
}
