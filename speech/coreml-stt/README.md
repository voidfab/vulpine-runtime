# coreml-stt

A Rust runner for Parakeet TDT 0.6B v3 through Apple CoreML. By default the encoder is asked to run on the Neural Engine
and the decode loop runs on the CPU, so speech recognition leaves the GPU free. macOS only.

```rust
use coreml_stt::{ComputeUnits, Recognizer};

let mut rec = Recognizer::load(bundle_dir, ComputeUnits::CpuAndNeuralEngine)?;
let out = rec.transcribe(&pcm_16k_mono_f32)?;
println!("{}", out.text);
```

```sh
vulpine-coreml-stt --bundle <dir> transcribe <wav...> [--json]
vulpine-coreml-stt --bundle <dir> serve
vulpine-coreml-stt --bundle <dir> partials <wav...> [--interval-ms 500]
vulpine-coreml-stt --bundle <dir> placement
vulpine-coreml-stt --bundle <dir> bench --clip <wav> --warm 5
```

- `transcribe` reads 16 kHz mono WAV files.
- `serve` loads the models once, then answers JSON lines on stdin with the text and word times. `src/serve.rs`
  documents the protocol.
- `partials` replays a clip as if it were still being spoken, and shows which words are stable.
- `placement` reports which operations run on the Neural Engine, the GPU and the CPU.

## The model

The weights are not included. They come from
[`FluidInference/parakeet-tdt-0.6b-v3-coreml`](https://huggingface.co/FluidInference/parakeet-tdt-0.6b-v3-coreml),
converted from [`nvidia/parakeet-tdt-0.6b-v3`](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3). Both are under
CC-BY-4.0, so credit NVIDIA wherever you ship or serve them.

`--bundle` names a folder that holds these files, directly or in a `parakeet-v3/` folder:

| file | input | output |
|---|---|---|
| `preprocessor.mlmodelc` | `audio_signal [1,240000]`, `audio_length [1]` | `mel [1,128,1501]`, `mel_length [1]` |
| `encoder.mlmodelc` | `mel`, `mel_length` | `encoder [1,1024,188]`, `encoder_length [1]` |
| `decoder.mlmodelc` | `targets [1,1]`, `target_length [1]`, `h_in` and `c_in [2,1,640]` | `decoder [1,640,1]`, `h_out`, `c_out` |
| `joint-decision.mlmodelc` | `encoder_step [1,1024,1]`, `decoder_step [1,640,1]` | `token_id`, `token_prob`, `duration` |
| `parakeet_vocab.json` | | 8192 entries, id to piece |

Rename the downloaded files if their names differ. Copy them out of a Hugging Face cache folder: its entries are
symlinks, and those are refused. `VULPINE_COREML_STT_ENCODER` picks another encoder file in the same
folder.

## Good to know

- The first load on a machine compiles the encoder for the Neural Engine, which takes tens of seconds. CoreML keeps the
  result per executable name, so a renamed program or a macOS update compiles it again.
- The encoder's window is 15 seconds. Longer audio is cut into windows that overlap by one second, and they are joined
  on the words both windows agree on. A gap of more than 1.5 seconds between tokens is decoded again.
- Two switches are for checking the runner itself: `VULPINE_COREML_STT_SOS` sets the token the decoder starts from, and
  `VULPINE_COREML_STT_FRESH_INPUT=1` allocates a new input array for each window instead of reusing one.
- The vocabulary has 8192 entries and no blank token: blank is index 8192.
- On other systems the library builds without the CoreML part, and the program exits with an error.
