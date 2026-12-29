# mynah-stt

`vulpine-mynah-stt-helper` is a speech-to-text server for a machine without an Apple Neural Engine. It transcribes with
NVIDIA's Nemotron 3.5 streaming model through [mynah-asr](https://github.com/mynah-org/mynah-asr)'s C library, which is
compiled in. It serves the speech-to-text wire described in the repository's README, on loopback. Silero's voice
activity detector can run in the same process and end each utterance.

## The models

No model is included.

- **Nemotron.** Download `config.json`, `tokenizer.json` and `model.safetensors` of
  `nvidia/nemotron-3.5-asr-streaming-0.6b` from Hugging Face, read the model's license, and convert it:

  ```sh
  vulpine-mynah-stt-helper convert <downloaded folder> --output <pack folder>
  ```

  The int8 pack is about 0.8 GB.
- **Silero VAD v5**, optional. mynah-asr's `make fetch-vad` and `convert_silero.py` write the folder this program reads.

## Run

```sh
vulpine-mynah-stt-helper --model <pack folder> --vad <silero folder>
```

It listens on `127.0.0.1:10231`. A connection from a web page is refused: a browser sends the page's `Origin` when it
opens a WebSocket, and this program takes no request that has one.

- `--vad-min-silence-ms` (400) is how long a pause lasts before the utterance ends. A value other than the one in your
  Silero folder is written to a copy in `$XDG_CACHE_HOME` or `~/.cache`; your folder is not changed. `--scratch` names
  another place for the copy. A place that another user could write is refused.
- Without `--vad`, an utterance ends after `--text-gap-ms` (800) of audio with no new text.
- `--max-utterance-ms` (60000) ends an utterance that has gone on that long, so sound that never pauses still gets its
  text. The next utterance starts at once, and no audio is dropped. 0 turns it off.
- `--max-streams` (2) caps the connections. One over the cap is refused at the handshake.
- `--numbers spoken` leaves numbers as the model writes them. By default "seven forty four PM" becomes `7:44 pm`. This
  pass is for English.
- `MYNAH_ASR_THREADS` sets the number of compute threads.

`vulpine-mynah-stt-helper itn` applies the numbers pass to lines on stdin.

## Build notes

`build.rs` checks every vendored C file against `vendor/mynah-asr/PIN.toml` before it compiles anything, and it
downloads nothing. The default is `-march=native`; set `MYNAH_MARCH` to choose another target. On macOS the matrix
multiplication uses Accelerate.

To test against a real pack:

```sh
MYNAH_STT_HELPER_PACK=<pack> MYNAH_STT_HELPER_VAD=<silero> \
  cargo test -p vulpine-mynah-stt-helper --test ffi_smoke -- --ignored
```
