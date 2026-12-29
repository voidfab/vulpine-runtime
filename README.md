# vulpine-runtime

The server side of Vulpine, a voice assistant you host yourself. Today it holds the speech part only: small local
servers and adapters for speech to text and text to speech. Vulpine's voice gateway is planned for this repository and
is not here yet.

It is for people who run their own speech models and want them behind a common protocol, and for anyone who needs
Parakeet on Apple's Neural Engine from Rust.

## What is inside

| Folder | Program | What it does |
| --- | --- | --- |
| `speech/wyoming-openai` | `vulpine-openai-speech` | Text to speech over Wyoming, from any server with OpenAI's speech route |
| `speech/realtime-stt` | `vulpine-realtime-stt` | Speech to text in front of a server that speaks OpenAI's Realtime transcription |
| `speech/mynah-shim` | `vulpine-mynah-stt` | Speech to text in front of a mynah-asr server |
| `speech/mynah-stt` | `vulpine-mynah-stt-helper` | Speech to text on the CPU, with mynah-asr's C library built in |
| `speech/coreml-stt` | `vulpine-coreml-stt` | Parakeet TDT 0.6B v3 through CoreML: a Rust library and a command; macOS only |
| `speech/apple-speech` | `vulpine-speech` | Apple's on-device SpeechAnalyzer at the command line; macOS 26 or later |

[`speech/README.md`](speech/README.md) shows how to run them and describes the protocol they share. `mynah-stt`,
`coreml-stt` and `apple-speech` have a README each.

## Build and test

You need Rust 1.91 (`rust-toolchain.toml` pins it) and a C11 compiler for `mynah-stt`.

```sh
cargo build --release --locked
cargo test --locked --workspace
```

The programs land in `target/release/`. The tests load no model and play no audio: they use made-up frames and small
fake servers on loopback. One test needs a real model and is marked `#[ignore]`.

`mynah-stt` compiles its C code for the CPU of the machine that builds it. Set `MYNAH_MARCH=x86-64-v3` (or
`MYNAH_MARCH=none`) to build a binary for other machines. GCC 12 on 64-bit ARM Linux does not
compile it with `-march=native`; use `MYNAH_MARCH=none` there. `apple-speech` is one Swift file with its own build line.

The Rust crates take the shared protocol types from
[vulpine-protocol](https://github.com/voidfab/vulpine-protocol) as git dependencies, so the first build needs the
network.

## State of things

- Version 0.1.0, from source only. Nothing is on crates.io, and interfaces can change.
- These programs run in one assistant, on macOS and on one Linux machine. Other servers that speak the same protocols
  should work, and most have not been tried.
- Every listener and every upstream address must be loopback. The programs carry room audio with no password and no
  encryption, so reach another machine through a tunnel such as `ssh -L`.

## Not included

- The voice gateway, Vulpine's own text to speech server and its voices.
- Any model. Each program connects to a server you run or loads a model you download, under that model's own license.
- Echo cancellation and wake-word detection.

## Contributing

This repository is exported from the maintainers' own tree. Issues are welcome. A pull request is read there, and a
change that lands arrives here with the next export rather than as the commit you sent. Report a security problem on
the Security tab ("Report a vulnerability"), not in an issue.

## License

MIT ([LICENSE-MIT](LICENSE-MIT)) or Apache-2.0 ([LICENSE-APACHE](LICENSE-APACHE)), at your option.
`speech/mynah-stt/vendor` holds third-party C code under the MIT license; see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
