// vulpine-speech — Apple's on-device SpeechAnalyzer at the command line.
// One `swiftc` file, no packages: a WAV in, JSON lines out, exit code says whether it worked.
// It never opens the microphone and never speaks.
//
//   vulpine-speech status     [--locale en-US] [--module transcriber|dictation]
//   vulpine-speech transcribe --in <path.wav> [--locale en-US] [--module transcriber|dictation]
//                             [--context "Vulpine,Nemotron,Parakeet"] [--context-when before|after|init]
//                             [--volatile] [--no-punctuation] [--install]
//                             [--pcm-f32le --rate 16000 [--offset-bytes N] [--length-bytes N]]
//   vulpine-speech transcribe --stdin --pcm-f32le [--rate 16000]        raw PCM on stdin, nothing on disk
//   vulpine-speech serve      --socket <path> [--locale …] [--module …]   one process, many requests
//   vulpine-speech ask        --socket <path> --in <path> [the transcribe flags]
//
// Build: swiftc -O -parse-as-library -target arm64-apple-macos26.0 -o vulpine-speech speechctl.swift
// File transcription needs no privacy grant.
//
// `--pcm-f32le` reads raw 16 kHz mono f32le from a file (with
// `--offset-bytes` / `--length-bytes` for a part of it) or, with `--stdin`,
// from a pipe. Raw PCM is analysed from memory, never staged as a file.
// `serve` keeps the
// model resident (`modelRetention: .processLifetime`) and answers one JSON
// request per connection on an owner-only unix socket;
// `ask` is its client and prints the same JSON lines `transcribe` would.
//
// Every result is one JSON line on stdout: `{"kind":"result","t_ms":…,"text":…,
// "is_final":…,"start_s":…,"end_s":…,"confidence":…}`; the last line is the
// receipt (`"kind":"receipt"`). `--install` is the ONLY thing that mutates the
// system (it downloads Apple's speech asset for the locale); without it a
// missing asset is a refusal with `reason: "asset_not_installed"`.
//
// Facts this encodes: DictationTranscriber
// carries a `.punctuation` option, SpeechTranscriber does not; the analyzer
// wants its own format (`bestAvailableAudioFormat`), so the file is read in
// the analyzer's format, never assumed; a locale must be an installed asset
// or the results stream is silently empty.
import AVFoundation
import Darwin
import Foundation
import Speech

struct Line: Encodable, Error {
    var kind: String
    var t_ms: Int?
    var text: String?
    var is_final: Bool?
    var start_s: Double?
    var end_s: Double?
    var confidence: Double?
    // receipt fields
    var ok: Bool?
    var module: String?
    var locale: String?
    var status: String?
    var installed_locales: [String]?
    var audio_s: Double?
    var finals: Int?
    var volatiles: Int?
    var first_result_ms: Int?
    var final_ms: Int?
    var elapsed_ms: Int?
    var confidence_mean: Double?
    var error: String?
    var reason: String?
}

let started = Date()
func elapsedMs() -> Int { Int(Date().timeIntervalSince(started) * 1000) }

let encoder: JSONEncoder = {
    let e = JSONEncoder()
    e.outputFormatting = [.sortedKeys]
    return e
}()

let decoder = JSONDecoder()

func emit(_ line: Line) {
    autoreleasepool {
        var data = (try? encoder.encode(line)) ?? Data("{\"kind\":\"error\"}".utf8)
        data.append(UInt8(ascii: "\n"))
        FileHandle.standardOutput.write(data)
    }
}

func finish(_ receipt: Line) -> Never {
    var r = receipt
    r.kind = "receipt"
    r.elapsed_ms = elapsedMs()
    emit(r)
    exit(r.ok == true ? 0 : 1)
}

func option(_ name: String, _ fallback: String? = nil) -> String? {
    let args = CommandLine.arguments
    guard let index = args.firstIndex(of: name), index + 1 < args.count else { return fallback }
    return args[index + 1]
}

func usage() -> Never {
    FileHandle.standardError.write(Data("""
usage:
  vulpine-speech status     [--locale en-US] [--module dictation|transcriber]
  vulpine-speech transcribe --in <path.wav> [--locale en-US] [--module dictation|transcriber]
                            [--context "a,b,c"] [--context-when before|after|init]
                            [--volatile] [--no-punctuation] [--install]
                            [--pcm-f32le --rate 16000 [--offset-bytes N] [--length-bytes N]]
  vulpine-speech transcribe --stdin --pcm-f32le [--rate 16000]
  vulpine-speech serve      --socket <path> [--locale en-US] [--module dictation|transcriber]
  vulpine-speech ask        --socket <path> --in <path> [transcribe flags]

""".utf8))
    exit(2)
}

enum Module: String { case dictation, transcriber }
enum ContextWhen: String { case before, after, `init` }

/// One transcription request — the CLI flags and the `serve` JSON line are
/// the same shape, so a resident agent answers exactly what the one-shot
/// process would.
struct Request: Codable {
    /// A path, or "-" for raw PCM on stdin (one-shot only).
    var `in`: String
    var pcm_f32le: Bool?
    var rate: Double?
    var offset_bytes: Int?
    var length_bytes: Int?
    var context: [String]?
    var context_when: String?
    var volatile: Bool?
}

let maxRawPcmBytes = 64 * 1024 * 1024
let maxAskReplyBytes = 16 * 1024 * 1024

func readBounded(_ handle: FileHandle, limit: Int) -> Data? {
    var out = Data()
    while out.count <= limit {
        let want = min(65_536, limit + 1 - out.count)
        let got: Data? = autoreleasepool {
            guard let chunk = try? handle.read(upToCount: want), !chunk.isEmpty else { return nil }
            return chunk
        }
        guard let chunk = got else { break }
        out.append(chunk)
    }
    return out.count > limit ? nil : out
}

func readUpToBounded(_ handle: FileHandle, count: Int) -> Data {
    var out = Data()
    out.reserveCapacity(min(count, 262_144))
    while out.count < count {
        let want = min(65_536, count - out.count)
        let got: Data? = autoreleasepool {
            guard let chunk = try? handle.read(upToCount: want), !chunk.isEmpty else { return nil }
            return chunk
        }
        guard let chunk = got else { break }
        out.append(chunk)
    }
    return out
}

func finiteOrNil(_ value: Double?) -> Double? {
    guard let v = value, v.isFinite else { return nil }
    return v
}

/// Mean of the per-run transcription confidence, when the module attached one.
func meanConfidence(_ text: AttributedString) -> Double? {
    var sum = 0.0
    var n = 0
    for run in text.runs {
        if let c = run.transcriptionConfidence, c.isFinite {
            sum += c
            n += 1
        }
    }
    return n == 0 ? nil : sum / Double(n)
}

func statusName(_ s: AssetInventory.Status) -> String {
    switch s {
    case .unsupported: return "unsupported"
    case .supported: return "supported"
    case .downloading: return "downloading"
    case .installed: return "installed"
    @unknown default: return "unknown"
    }
}

/// The engine settings that do not change per request: locale, module, punctuation.
struct Engine {
    let module: Module
    let locale: Locale
    let punctuation: Bool

    func makeModules(volatile: Bool) -> (DictationTranscriber?, SpeechTranscriber?, [any SpeechModule]) {
        let dictation: DictationTranscriber? = module == .dictation
            ? DictationTranscriber(
                locale: locale,
                contentHints: [],
                transcriptionOptions: punctuation ? [.punctuation] : [],
                reportingOptions: volatile ? [.volatileResults] : [],
                attributeOptions: [.audioTimeRange, .transcriptionConfidence]
            )
            : nil
        let transcriber: SpeechTranscriber? = module == .transcriber
            ? SpeechTranscriber(
                locale: locale,
                transcriptionOptions: [],
                reportingOptions: volatile ? [.volatileResults] : [],
                attributeOptions: [.audioTimeRange, .transcriptionConfidence]
            )
            : nil
        let modules: [any SpeechModule] = [dictation as (any SpeechModule)?, transcriber].compactMap { $0 }
        return (dictation, transcriber, modules)
    }

    func fail(_ reason: String, _ error: String? = nil, audio_s: Double? = nil) -> Line {
        Line(kind: "receipt", ok: false, module: module.rawValue, locale: locale.identifier,
             audio_s: audio_s, error: error, reason: reason)
    }

    /// Reads a raw f32le window (a file slice, or all of stdin for "-") into
    /// an in-memory buffer. Nothing is written anywhere.
    func loadRawPcm(_ request: Request, allowDevZero: Bool = false) -> Result<AVAudioPCMBuffer, Line> {
        autoreleasepool {
            let rate = request.rate ?? 16_000
            guard rate.isFinite, rate >= 1_000, rate <= 384_000 else {
                return .failure(fail("invalid_rate", "rate must be finite in 1000..384000"))
            }
            if let offset = request.offset_bytes, offset < 0 {
                return .failure(fail("audio_open_failed", "offset_bytes must be >= 0"))
            }
            if let length = request.length_bytes, length <= 0 || length > maxRawPcmBytes {
                return .failure(fail("audio_open_failed", "length_bytes out of range"))
            }
            let data: Data
            if request.in == "-" {
                guard let bounded = readBounded(FileHandle.standardInput, limit: maxRawPcmBytes) else {
                    return .failure(fail("audio_too_large", "stdin exceeds \(maxRawPcmBytes) bytes"))
                }
                data = bounded
            } else {
                guard !request.in.isEmpty, !request.in.utf8.contains(0) else {
                    return .failure(fail("audio_open_failed", "cannot open \(request.in)"))
                }
                let fd = Darwin.open(request.in, O_RDONLY | O_NOFOLLOW | O_NONBLOCK)
                guard fd >= 0 else {
                    return .failure(fail("audio_open_failed", "cannot open \(request.in)"))
                }
                var st = Darwin.stat()
                let isRegular = Darwin.fstat(fd, &st) == 0 && (st.st_mode & S_IFMT) == S_IFREG
                let isWarmDevZero = allowDevZero && request.in == "/dev/zero" && request.length_bytes != nil
                guard isRegular || isWarmDevZero else {
                    Darwin.close(fd)
                    return .failure(fail("audio_open_failed", "not a regular file: \(request.in)"))
                }
                let handle = FileHandle(fileDescriptor: fd, closeOnDealloc: true)
                defer { try? handle.close() }
                let offset = UInt64(request.offset_bytes ?? 0)
                if offset > 0 {
                    do { try handle.seek(toOffset: offset) } catch {
                        return .failure(fail("audio_open_failed", "seek: \(error)"))
                    }
                }
                if let length = request.length_bytes {
                    data = readUpToBounded(handle, count: length)
                } else {
                    guard let bounded = readBounded(handle, limit: maxRawPcmBytes) else {
                        return .failure(fail("audio_too_large", "audio exceeds \(maxRawPcmBytes) bytes"))
                    }
                    data = bounded
                }
            }
            let frames = data.count / 4
            guard frames > 0 else { return .failure(fail("audio_empty")) }
            guard let format = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: rate,
                                             channels: 1, interleaved: false),
                  let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(frames)),
                  let channel = buffer.floatChannelData?[0] else {
                return .failure(fail("audio_open_failed", "pcm buffer"))
            }
            buffer.frameLength = AVAudioFrameCount(frames)
            data.withUnsafeBytes { raw in
                guard let base = raw.baseAddress else { return }
                for i in 0..<frames {
                    let sample = Float(bitPattern: base.loadUnaligned(fromByteOffset: i * 4, as: UInt32.self).littleEndian)
                    channel[i] = sample.isFinite ? sample : 0
                }
            }
            return .success(buffer)
        }
    }

    /// The analyzer's own format for a buffer, converting if it differs.
    func convert(_ buffer: AVAudioPCMBuffer, to format: AVAudioFormat) -> AVAudioPCMBuffer? {
        if buffer.format == format { return buffer }
        return autoreleasepool {
            guard buffer.format.sampleRate.isFinite, buffer.format.sampleRate > 0,
                  format.sampleRate.isFinite, format.sampleRate > 0 else { return nil }
            guard let converter = AVAudioConverter(from: buffer.format, to: format) else { return nil }
            let ratio = format.sampleRate / buffer.format.sampleRate
            let scaled = Double(buffer.frameLength) * ratio
            guard scaled.isFinite, scaled >= 0, scaled < Double(UInt32.max - 1_024) else { return nil }
            let capacity = AVAudioFrameCount(scaled) + 1_024
            guard let out = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: capacity) else { return nil }
            var consumed = false
            var error: NSError?
            let status = converter.convert(to: out, error: &error) { _, outStatus in
                if consumed {
                    outStatus.pointee = .endOfStream
                    return nil
                }
                consumed = true
                outStatus.pointee = .haveData
                return buffer
            }
            return status == .error ? nil : out
        }
    }

    /// Runs one request. Every result goes through `emit`; the returned line is
    /// the receipt (kind set, elapsed_ms unset — the caller stamps it).
    func transcribe(_ request: Request, allowDevZero: Bool = false, emit: @escaping (Line) -> Void) async -> Line {
        let t0 = Date()
        func ms() -> Int { Int(Date().timeIntervalSince(t0) * 1000) }
        let context = Array((request.context ?? []).prefix(256))
        let requestedWhen = ContextWhen(rawValue: request.context_when ?? "before") ?? .before
        // Two inputs: a WAV the analyzer reads itself, or raw PCM already in
        // memory (never staged as a file).
        var file: AVAudioFile?
        var raw: AVAudioPCMBuffer?
        if request.pcm_f32le == true {
            switch loadRawPcm(request, allowDevZero: allowDevZero) {
            case .success(let buffer): raw = buffer
            case .failure(let line): return line
            }
        } else {
            guard !request.in.isEmpty, !request.in.utf8.contains(0) else {
                return fail("audio_open_failed", "invalid audio path")
            }
            let probeFd = Darwin.open(request.in, O_RDONLY | O_NOFOLLOW | O_NONBLOCK)
            guard probeFd >= 0 else {
                return fail("audio_open_failed", "cannot open \(request.in)")
            }
            var st = Darwin.stat()
            let isRegular = Darwin.fstat(probeFd, &st) == 0 && (st.st_mode & S_IFMT) == S_IFREG
            Darwin.close(probeFd)
            guard isRegular else {
                return fail("audio_open_failed", "not a regular file: \(request.in)")
            }
            do {
                file = try autoreleasepool { try AVAudioFile(forReading: URL(fileURLWithPath: request.in)) }
            } catch {
                return fail("audio_open_failed", "\(error)")
            }
        }
        guard let sourceFormat = file?.processingFormat ?? raw?.format else {
            return fail("audio_open_failed", "missing audio format")
        }
        let rawAudioSeconds: Double
        if let f = file {
            rawAudioSeconds = f.processingFormat.sampleRate > 0 ? Double(f.length) / f.processingFormat.sampleRate : 0
        } else if let r = raw {
            rawAudioSeconds = r.format.sampleRate > 0 ? Double(r.frameLength) / r.format.sampleRate : 0
        } else {
            rawAudioSeconds = 0
        }
        let audioSeconds = rawAudioSeconds.isFinite ? rawAudioSeconds : 0
        // The convenience initialiser needs a file; raw input uses `before`.
        let when: ContextWhen = (requestedWhen == .`init` && file == nil) ? .before : requestedWhen

        let (dictation, transcriber, modules) = makeModules(volatile: request.volatile == true)
        let options = SpeechAnalyzer.Options(priority: .userInitiated, modelRetention: .processLifetime)
        let ctx = AnalysisContext()
        if !context.isEmpty { ctx.contextualStrings[.general] = context }

        let analyzer: SpeechAnalyzer
        if when == .`init`, let inputFile = file {
            // The convenience initialiser takes the context at construction
            // and starts reading the file itself.
            do {
                analyzer = try await SpeechAnalyzer(
                    inputAudioFile: inputFile, modules: modules, options: options,
                    analysisContext: ctx, finishAfterFile: false)
            } catch {
                return fail("prepare_failed", "\(error)", audio_s: audioSeconds)
            }
        } else {
            analyzer = SpeechAnalyzer(modules: modules, options: options)
            if when == .before, !context.isEmpty {
                do { try await analyzer.setContext(ctx) } catch {
                    return fail("context_rejected", "\(error)", audio_s: audioSeconds)
                }
            }
            guard let format = await SpeechAnalyzer.bestAvailableAudioFormat(
                compatibleWith: modules, considering: sourceFormat
            ) else {
                return fail("no_compatible_audio_format", audio_s: audioSeconds)
            }
            do { try await analyzer.prepareToAnalyze(in: format) } catch {
                return fail("prepare_failed", "\(error)", audio_s: audioSeconds)
            }
            if let buffer = raw {
                guard let converted = convert(buffer, to: format) else {
                    return fail("no_compatible_audio_format", "convert", audio_s: audioSeconds)
                }
                raw = converted
            }
            if when == .after, !context.isEmpty {
                do { try await analyzer.setContext(ctx) } catch {
                    return fail("context_rejected", "\(error)", audio_s: audioSeconds)
                }
            }
        }

        // Results are consumed on their own task; the stream ends when the
        // analyzer finishes through end of input.
        final class Tally: @unchecked Sendable {
            var finals: [String] = []
            var volatiles = 0
            var firstMs: Int?
            var finalMs: Int?
            var confidences: [Double] = []
        }
        let tally = Tally()
        func consume(_ text: AttributedString, isFinal: Bool, range: CMTimeRange?) {
            let plain = String(text.characters)
            let confidence = meanConfidence(text)
            let now = ms()
            if tally.firstMs == nil { tally.firstMs = now }
            if isFinal {
                tally.finals.append(plain)
                tally.finalMs = now
                if let c = confidence { tally.confidences.append(c) }
            } else {
                tally.volatiles += 1
            }
            emit(Line(kind: "result", t_ms: now, text: plain, is_final: isFinal,
                      start_s: finiteOrNil(range.map { $0.start.seconds }),
                      end_s: finiteOrNil(range.map { $0.end.seconds }),
                      confidence: finiteOrNil(confidence)))
        }
        let results = Task {
            do {
                if let dictation {
                    for try await r in dictation.results {
                        consume(r.text, isFinal: r.isFinal, range: r.range)
                    }
                } else if let transcriber {
                    for try await r in transcriber.results {
                        consume(r.text, isFinal: r.isFinal, range: r.range)
                    }
                }
            } catch {
                if !Task.isCancelled {
                    emit(Line(kind: "error", t_ms: ms(), error: "\(error)"))
                }
            }
        }

        do {
            if let buffer = raw {
                let input = AsyncStream<AnalyzerInput> { continuation in
                    continuation.yield(AnalyzerInput(buffer: buffer))
                    continuation.finish()
                }
                _ = try await analyzer.analyzeSequence(input)
            } else if when != ContextWhen.`init`, let file {
                _ = try await analyzer.analyzeSequence(from: file)
            }
            try await analyzer.finalizeAndFinishThroughEndOfInput()
        } catch {
            results.cancel()
            await results.value
            return fail("analyze_failed", "\(error)", audio_s: audioSeconds)
        }
        await results.value

        let mean = tally.confidences.isEmpty ? nil
            : tally.confidences.reduce(0, +) / Double(tally.confidences.count)
        return Line(kind: "receipt", text: tally.finals.joined(separator: " "), ok: true,
                    module: module.rawValue, locale: locale.identifier, status: "installed",
                    audio_s: audioSeconds, finals: tally.finals.count, volatiles: tally.volatiles,
                    first_result_ms: tally.firstMs, final_ms: tally.finalMs, confidence_mean: mean)
    }
}

// ------------------------------------------------------------ unix sockets
// 0700 directory when we make it, 0600 socket, one request per connection.

func prepareSocketDirectory(_ path: String) -> Bool {
    guard !path.isEmpty, !path.utf8.contains(0) else { return false }
    let url = URL(fileURLWithPath: path)
    let parent = url.deletingLastPathComponent()
    var parentStat = Darwin.stat()
    if Darwin.lstat(parent.path, &parentStat) == 0 {
        // A folder that is there already keeps its mode: it may be the user's home. The socket's own 0600 keeps
        // other users out.
        guard (parentStat.st_mode & S_IFMT) == S_IFDIR else { return false }
    } else {
        do {
            try FileManager.default.createDirectory(
                at: parent, withIntermediateDirectories: true,
                attributes: [.posixPermissions: 0o700])
        } catch {
            return false
        }
    }
    var st = Darwin.stat()
    if Darwin.lstat(path, &st) == 0 {
        guard (st.st_mode & S_IFMT) == S_IFSOCK else { return false }
        guard Darwin.unlink(path) == 0 else { return false }
    }
    return true
}

func sockaddrFor(_ path: String) -> sockaddr_un? {
    var address = sockaddr_un()
    address.sun_family = sa_family_t(AF_UNIX)
    let bytes = Array(path.utf8)
    guard bytes.count < MemoryLayout.size(ofValue: address.sun_path) else { return nil }
    withUnsafeMutablePointer(to: &address.sun_path) { pointer in
        pointer.withMemoryRebound(to: CChar.self, capacity: bytes.count + 1) { chars in
            for (index, byte) in bytes.enumerated() { chars[index] = CChar(bitPattern: byte) }
            chars[bytes.count] = 0
        }
    }
    return address
}

func writeAll(_ fd: Int32, _ data: Data) {
    data.withUnsafeBytes { raw in
        guard let base = raw.baseAddress else { return }
        var offset = 0
        while offset < raw.count {
            let written = write(fd, base.advanced(by: offset), raw.count - offset)
            if written < 0 {
                if errno == EINTR { continue }
                // A client that stopped reading has had its one send timeout: the lines after this fail at once.
                _ = Darwin.shutdown(fd, SHUT_RDWR)
                return
            }
            if written == 0 { return }
            offset += written
        }
    }
}

let maxServeRequestLineBytes = 65_536

/// Reads until the first newline (the request line) or EOF, rejecting lines over 64 KiB.
func readLine(_ fd: Int32) -> Data? {
    var out = Data()
    var buf = [UInt8](repeating: 0, count: 4_096)
    while true {
        let remaining = maxServeRequestLineBytes + 1 - out.count
        let want = min(buf.count, remaining)
        if want <= 0 { return nil }
        let got = read(fd, &buf, want)
        if got < 0 {
            if errno == EINTR { continue }
            return nil
        }
        if got == 0 { break }
        if let nl = buf[0..<got].firstIndex(of: UInt8(ascii: "\n")) {
            out.append(contentsOf: buf[0..<nl])
            break
        }
        out.append(contentsOf: buf[0..<got])
        if out.count > maxServeRequestLineBytes { return nil }
    }
    return out
}

func requestFromArguments() -> Request? {
    let args = CommandLine.arguments
    guard let inPath = args.contains("--stdin") ? "-" : option("--in"),
          !inPath.isEmpty, !inPath.utf8.contains(0) else { return nil }
    var rate: Double? = nil
    if args.contains("--rate") {
        guard let rawRate = option("--rate"), let parsed = Double(rawRate),
              parsed.isFinite, parsed >= 1_000, parsed <= 384_000 else { return nil }
        rate = parsed
    }
    var offsetBytes: Int? = nil
    if args.contains("--offset-bytes") {
        guard let rawOffset = option("--offset-bytes"), let parsed = Int(rawOffset), parsed >= 0 else { return nil }
        offsetBytes = parsed
    }
    var lengthBytes: Int? = nil
    if args.contains("--length-bytes") {
        guard let rawLength = option("--length-bytes"), let parsed = Int(rawLength),
              parsed > 0, parsed <= maxRawPcmBytes else { return nil }
        lengthBytes = parsed
    }
    let context = (option("--context") ?? "")
        .split(separator: ",")
        .map { $0.trimmingCharacters(in: .whitespaces) }
        .filter { !$0.isEmpty }
    return Request(
        in: inPath,
        pcm_f32le: args.contains("--pcm-f32le") ? true : nil,
        rate: rate,
        offset_bytes: offsetBytes,
        length_bytes: lengthBytes,
        context: context.isEmpty ? nil : context,
        context_when: option("--context-when"),
        volatile: args.contains("--volatile") ? true : nil
    )
}

@main
struct SpeechCtl {
    static func main() async {
        signal(SIGPIPE, SIG_IGN)
        // Top-level `let`s are lazy under -parse-as-library: touch the clock
        // first or every `t_ms` counts from the first result instead of launch.
        _ = elapsedMs()
        let args = CommandLine.arguments
        let mode = args.count > 1 ? args[1] : ""
        guard ["status", "transcribe", "serve", "ask"].contains(mode) else { usage() }

        if mode == "ask" {
            // No Speech framework touched here: the resident agent does the
            // work, this process only carries the request and the reply.
            guard let socketPath = option("--socket"), !socketPath.isEmpty, !socketPath.utf8.contains(0),
                  var address = sockaddrFor(socketPath),
                  let request = requestFromArguments() else { usage() }
            let client = socket(AF_UNIX, SOCK_STREAM, 0)
            guard client >= 0 else {
                finish(Line(kind: "receipt", ok: false, reason: "agent_unreachable"))
            }
            var noSigPipe: Int32 = 1
            _ = setsockopt(client, SOL_SOCKET, SO_NOSIGPIPE, &noSigPipe, socklen_t(MemoryLayout<Int32>.size))
            var sndTimeout = timeval(tv_sec: 10, tv_usec: 0)
            _ = setsockopt(client, SOL_SOCKET, SO_SNDTIMEO, &sndTimeout, socklen_t(MemoryLayout<timeval>.size))
            var rcvTimeout = timeval(tv_sec: 60, tv_usec: 0)
            _ = setsockopt(client, SOL_SOCKET, SO_RCVTIMEO, &rcvTimeout, socklen_t(MemoryLayout<timeval>.size))
            let connected = withUnsafePointer(to: &address) { pointer in
                pointer.withMemoryRebound(to: sockaddr.self, capacity: 1) { sa in
                    connect(client, sa, socklen_t(MemoryLayout<sockaddr_un>.size))
                }
            }
            guard connected == 0 else {
                close(client)
                finish(Line(kind: "receipt", ok: false, reason: "agent_unreachable"))
            }
            var line = (try? encoder.encode(request)) ?? Data("{}".utf8)
            line.append(UInt8(ascii: "\n"))
            writeAll(client, line)
            var reply = Data()
            var buffer = [UInt8](repeating: 0, count: 65_536)
            while reply.count < maxAskReplyBytes {
                let got = read(client, &buffer, min(buffer.count, maxAskReplyBytes - reply.count))
                if got < 0 {
                    if errno == EINTR { continue }
                    break
                }
                if got == 0 { break }
                reply.append(contentsOf: buffer[0..<got])
            }
            close(client)
            guard !reply.isEmpty else {
                finish(Line(kind: "receipt", ok: false, reason: "agent_unreachable"))
            }
            FileHandle.standardOutput.write(reply)
            // The last line is the agent's receipt; mirror its verdict.
            let last = reply.split(separator: UInt8(ascii: "\n")).last.map { Data($0) } ?? Data()
            let ok = (try? JSONSerialization.jsonObject(with: last) as? [String: Any])??["ok"] as? Bool
            exit(ok == true ? 0 : 1)
        }

        let localeId = option("--locale") ?? "en-US"
        // The default: in our tests it agreed with a second recognizer more often than the dictation module did, and it
        // writes numbers as digits.
        let module = Module(rawValue: option("--module") ?? "transcriber") ?? .transcriber
        let punctuation = !args.contains("--no-punctuation")
        let install = args.contains("--install")

        let requested = Locale(identifier: localeId)
        // The module's own idea of the locale (en-US vs en_US vs en) — an
        // equivalent that is not the installed one yields an empty stream.
        let locale: Locale
        switch module {
        case .dictation:
            locale = await DictationTranscriber.supportedLocale(equivalentTo: requested) ?? requested
        case .transcriber:
            locale = await SpeechTranscriber.supportedLocale(equivalentTo: requested) ?? requested
        }
        let engine = Engine(module: module, locale: locale, punctuation: punctuation)
        let (_, _, probeModules) = engine.makeModules(volatile: false)

        var status = await AssetInventory.status(forModules: probeModules)
        // A trap: an asset the SYSTEM has installed
        // still reports `.supported` to a process that has not RESERVED the
        // locale. Reserving is not a download; it is the per-app claim on an
        // installed asset (bounded by `maximumReservedLocales`). Do it before
        // deciding anything, and release nothing — the claim is what makes the
        // next run fast.
        if status != .installed {
            _ = try? await AssetInventory.reserve(locale: locale)
            status = await AssetInventory.status(forModules: probeModules)
        }
        let installed: [String]
        switch module {
        case .dictation: installed = await DictationTranscriber.installedLocales.map(\.identifier)
        case .transcriber: installed = await SpeechTranscriber.installedLocales.map(\.identifier)
        }

        if mode == "status" {
            finish(Line(kind: "receipt", ok: status == .installed, module: module.rawValue,
                        locale: locale.identifier, status: statusName(status), installed_locales: installed))
        }

        if status != .installed {
            if install, mode == "transcribe", status == .supported || status == .downloading {
                do {
                    if let request = try await AssetInventory.assetInstallationRequest(supporting: probeModules) {
                        try await request.downloadAndInstall()
                    }
                    _ = try? await AssetInventory.reserve(locale: locale)
                    status = await AssetInventory.status(forModules: probeModules)
                } catch {
                    finish(Line(kind: "receipt", ok: false, module: module.rawValue, locale: locale.identifier,
                                status: statusName(status), error: "\(error)", reason: "asset_install_failed"))
                }
            }
            if status != .installed {
                finish(Line(kind: "receipt", ok: false, module: module.rawValue, locale: locale.identifier,
                            status: statusName(status), installed_locales: installed,
                            reason: "asset_not_installed"))
            }
        }

        if mode == "serve" {
            guard let socketPath = option("--socket"), !socketPath.isEmpty, !socketPath.utf8.contains(0),
                  prepareSocketDirectory(socketPath),
                  var address = sockaddrFor(socketPath) else {
                FileHandle.standardError.write(Data("serve: --socket <path> is required and must be short\n".utf8))
                exit(2)
            }
            let listener = socket(AF_UNIX, SOCK_STREAM, 0)
            guard listener >= 0 else {
                FileHandle.standardError.write(Data("serve: bind/listen failed on \(socketPath)\n".utf8))
                exit(1)
            }
            let oldMask = umask(0o177)
            let bound = withUnsafePointer(to: &address) { pointer in
                pointer.withMemoryRebound(to: sockaddr.self, capacity: 1) { sa in
                    bind(listener, sa, socklen_t(MemoryLayout<sockaddr_un>.size))
                }
            }
            _ = umask(oldMask)
            guard bound == 0 else {
                close(listener)
                FileHandle.standardError.write(Data("serve: bind/listen failed on \(socketPath)\n".utf8))
                exit(1)
            }
            _ = Darwin.chmod(socketPath, 0o600)
            guard listen(listener, 4) == 0 else {
                close(listener)
                _ = Darwin.unlink(socketPath)
                FileHandle.standardError.write(Data("serve: bind/listen failed on \(socketPath)\n".utf8))
                exit(1)
            }
            signal(SIGINT, SIG_IGN)
            signal(SIGTERM, SIG_IGN)
            let shutdownQueue = DispatchQueue(label: "vulpine.speech.shutdown")
            let shutdown: () -> Void = {
                close(listener)
                _ = Darwin.unlink(socketPath)
                exit(0)
            }
            let sigInt = DispatchSource.makeSignalSource(signal: SIGINT, queue: shutdownQueue)
            sigInt.setEventHandler(handler: shutdown)
            sigInt.resume()
            let sigTerm = DispatchSource.makeSignalSource(signal: SIGTERM, queue: shutdownQueue)
            sigTerm.setEventHandler(handler: shutdown)
            sigTerm.resume()
            let _keepSignals = [sigInt, sigTerm]
            _ = _keepSignals
            // Warm the model once so the first caller does not pay for it:
            // half a second of silence through the real path, from memory.
            let warm = await engine.transcribe(Request(in: "/dev/zero", pcm_f32le: true, rate: 16_000,
                                                       length_bytes: 8_000 * 4), allowDevZero: true) { _ in }
            FileHandle.standardError.write(Data(
                "vulpine-speech serving \(socketPath) module=\(module.rawValue) locale=\(locale.identifier) warm=\(warm.reason ?? "ok") after \(elapsedMs()) ms\n".utf8))
            var served = 0
            while true {
                let connection = accept(listener, nil, nil)
                if connection < 0 {
                    if errno == EINTR || errno == EAGAIN || errno == ECONNABORTED { continue }
                    let why = String(cString: strerror(errno))
                    FileHandle.standardError.write(Data("serve: accept failed on \(socketPath): \(why)\n".utf8))
                    // On the queue the signal handlers use, so a shutdown under way still exits 0.
                    shutdownQueue.sync {
                        close(listener)
                        _ = Darwin.unlink(socketPath)
                        exit(1)
                    }
                }
                var noSigPipe: Int32 = 1
                _ = setsockopt(connection, SOL_SOCKET, SO_NOSIGPIPE, &noSigPipe, socklen_t(MemoryLayout<Int32>.size))
                var rcvTimeout = timeval(tv_sec: 10, tv_usec: 0)
                _ = setsockopt(connection, SOL_SOCKET, SO_RCVTIMEO, &rcvTimeout, socklen_t(MemoryLayout<timeval>.size))
                // One connection at a time: a client that stops reading its results must not hold the others.
                var sndTimeout = timeval(tv_sec: 10, tv_usec: 0)
                _ = setsockopt(connection, SOL_SOCKET, SO_SNDTIMEO, &sndTimeout, socklen_t(MemoryLayout<timeval>.size))
                let decoded: Request? = autoreleasepool {
                    guard let requestData = readLine(connection) else { return nil }
                    return try? decoder.decode(Request.self, from: requestData)
                }
                let t0 = Date()
                var receipt: Line
                if let request = decoded, !request.in.isEmpty, request.in != "-", !request.in.utf8.contains(0) {
                    receipt = await engine.transcribe(request) { line in
                        autoreleasepool {
                            var data = (try? encoder.encode(line)) ?? Data()
                            data.append(UInt8(ascii: "\n"))
                            writeAll(connection, data)
                        }
                    }
                } else {
                    receipt = engine.fail("bad_request", "expected one JSON line with `in`")
                }
                receipt.kind = "receipt"
                receipt.elapsed_ms = Int(Date().timeIntervalSince(t0) * 1000)
                autoreleasepool {
                    var data = (try? encoder.encode(receipt)) ?? Data("{\"kind\":\"receipt\",\"ok\":false}".utf8)
                    data.append(UInt8(ascii: "\n"))
                    writeAll(connection, data)
                }
                close(connection)
                served += 1
            }
        }

        guard let request = requestFromArguments() else { usage() }
        let receipt = await engine.transcribe(request) { emit($0) }
        finish(receipt)
    }
}
