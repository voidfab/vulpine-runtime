# Speech servers

Small local speech servers and adapters. They were written for Vulpine, a home voice assistant, and most of them work
without it. No model is included: each program connects to a speech server you already run, or loads a model you
download.

| folder | program | what it does |
|---|---|---|
| `wyoming-openai` | `vulpine-openai-speech` | Serves text to speech over the [Wyoming](https://github.com/OHF-Voice/wyoming) protocol. The audio comes from a server with OpenAI's `POST /v1/audio/speech`. |
| `realtime-stt` | `vulpine-realtime-stt` | Serves the Vulpine speech-to-text wire in front of a server that speaks the OpenAI Realtime transcription session ([speech.cpp](https://github.com/nyosegawa/speech.cpp), [LocalAI](https://github.com/mudler/LocalAI), [paddock](https://github.com/truespar/paddock), [mlx-audio](https://github.com/Neywa-Labs/mlx-audio)). |
| `mynah-shim` | `vulpine-mynah-stt` | Serves the same wire in front of a running [mynah-asr](https://github.com/mynah-org/mynah-asr) server. |
| `mynah-stt` | `vulpine-mynah-stt-helper` | Serves the same wire with mynah-asr's C library linked in: one process, on the CPU, on Linux or macOS. |
| `coreml-stt` | `vulpine-coreml-stt` | A Rust library and command line for Parakeet TDT 0.6B v3 through CoreML, on Apple's Neural Engine. macOS only. |
| `apple-speech` | `vulpine-speech` | A one-file Swift command line for Apple's on-device SpeechAnalyzer. macOS 26 or later. |

The repository's root ([README](../README.md)) says how to build and test them. The commands below run from there.

## Try the Wyoming server

Start a server that answers `POST /v1/audio/speech` with 16-bit mono PCM, for example on port 8080. We have used
[preowned](https://github.com/mattt/preowned) (macOS's own voices) and
[qwentts.cpp](https://github.com/ServeurpersoCom/qwentts.cpp). Then run:

```sh
cargo run --release -p vulpine-openai-speech-shim -- --upstream http://127.0.0.1:8080 --voice alloy
```

It listens on `127.0.0.1:10240`. Point a Wyoming client on the same machine at `tcp://127.0.0.1:10240`.

- `--rate` is the sample rate of the server's raw PCM (24000 by default).
- `--upstream-path` and `--accept-media` are for servers with another route or content type. Both can also come from an
  `[openai_speech]` table in a TOML file named with `--hardpoint`.
- A body sent in chunks is forwarded chunk by chunk, so playback can start while the server is still rendering.
- Text with several sentences is split, and the next sentence is requested while the current one is being sent.

## The speech-to-text wire

`realtime-stt`, `mynah-shim` and `mynah-stt` serve one WebSocket protocol, the one Vulpine's voice gateway dials. The
client sends 32-bit float mono PCM at 24 kHz as binary frames, and the text controls `setlanguage`, `getstatus`, `stop`
and `flush`. The server answers with `status`, `interim`, `final`, `flushed` and `error`. The frame types and a replay
client are the `vulpine-stt-shim-wire` crate in [vulpine-protocol](https://github.com/voidfab/vulpine-protocol), which
this workspace takes as a git dependency.

In the comments, "the gateway" is whatever client connects, and a "hardpoint" is the gateway's setting that names a
speech server.

```sh
cargo run --release -p vulpine-realtime-stt-shim -- --upstream ws://127.0.0.1:8080/v1/realtime
```

## Loopback only

Every listener refuses an address that is not loopback, and so does every upstream URL. The programs carry room audio
and reply text with no authentication and no encryption. To reach a server on another machine, use a tunnel such as
`ssh -L`.

Loopback does not keep out a web page open in a browser on the same machine. A browser sends the page's `Origin` when it
opens a WebSocket, so the speech-to-text servers refuse any connection that has one. Other programs on the machine can
connect. A connection may stay quiet as long as its client answers WebSocket pings; one that has answered nothing for
two minutes is closed.
