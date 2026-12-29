# apple-speech

`vulpine-speech` transcribes audio with Apple's on-device SpeechAnalyzer. It is one Swift file with no packages, and it
prints JSON lines. It never opens the microphone: give it a WAV file or raw PCM. It needs macOS 26 or later.

## Build

```sh
swiftc -O -parse-as-library -target arm64-apple-macos26.0 -o vulpine-speech speechctl.swift
```

## Use

```sh
./vulpine-speech status --locale en-US
./vulpine-speech transcribe --in clip.wav --install
./vulpine-speech serve --socket ~/.vulpine-speech/agent.sock
./vulpine-speech ask --socket ~/.vulpine-speech/agent.sock --in clip.wav
```

- `--install` downloads Apple's speech model for the locale. Without it, a missing model is an error
  (`asset_not_installed`).
- `--module transcriber` is the default. `--module dictation` uses Apple's dictation module.
- `--context "a,b,c"` gives the recognizer words to expect.
- `--stdin --pcm-f32le --rate 16000` reads raw 32-bit float mono PCM.
- `serve` keeps the model loaded and answers one request per connection on a Unix socket that only you can open (mode
  0600). If the socket's folder does not exist it is made private to you (0700); a folder that exists keeps its mode.

Each result is a line with `"kind":"result"`. The last line is `"kind":"receipt"`. Its `ok` field says whether the
request worked, and the exit code agrees with it.
