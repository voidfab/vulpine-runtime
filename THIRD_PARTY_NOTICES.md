# Third-party notices

Code by others that is in this repository. Every file under `speech/mynah-stt/vendor/mynah-asr` is an unchanged copy, pinned
by its sha256 in `speech/mynah-stt/vendor/mynah-asr/PIN.toml`; the first four rows are paths in that folder. The last two
rows are files of ours that adapt someone else's code.

| code | where | license |
|---|---|---|
| [mynah-asr](https://github.com/mynah-org/mynah-asr) 0.9.1, Copyright (c) 2026 Gabriele Mastrapasqua | `src/` | MIT, [text](speech/mynah-stt/vendor/mynah-asr/LICENSE) |
| [ingot](https://github.com/mynah-org/ingot), Copyright (c) 2026 Gabriele Mastrapasqua | `third_party/ingot/` | MIT, [text](speech/mynah-stt/vendor/mynah-asr/third_party/ingot/LICENSE) |
| Quantization tables that ingot generated from [llama.cpp](https://github.com/ggml-org/llama.cpp)'s `gguf` package, Copyright (c) 2023-2026 The ggml authors | `third_party/ingot/src/iq_tables.inc` | MIT, text below |
| [cJSON](https://github.com/DaveGamble/cJSON), Copyright (c) 2009-2017 Dave Gamble and cJSON contributors | `vendor/cJSON.c`, `vendor/cJSON.h` | MIT, text at the head of both files |
| mynah-asr 0.9.1's `src/qmat.c`, Copyright (c) 2026 Gabriele Mastrapasqua | `speech/mynah-stt/src/convert.rs`: the int8 and int4 quantizers, ported to Rust | MIT, [text](speech/mynah-stt/vendor/mynah-asr/LICENSE) |
| [asr-api](https://github.com/wavey-ai/asr-api)'s `src/chunking.rs` (67e93a66b321), Copyright (c) 2026 Wavey AI | `speech/coreml-stt/src/commit.rs`: the word types and the rule that commits a word | MIT, text below |

## llama.cpp's license

```text
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## asr-api's license

```text
MIT License

Copyright (c) 2026 Wavey AI

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Models

No model is in this repository. The ones these programs load are under licenses of their own: Parakeet TDT 0.6B v3
(NVIDIA) and its CoreML conversion (Fluid Inference) are under CC-BY-4.0, and Silero VAD is under MIT. Read the
Nemotron license on its model page.
