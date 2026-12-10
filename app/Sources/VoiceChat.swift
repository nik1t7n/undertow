import AVFoundation
import Foundation
import SwiftUI

// Voice mode (D19): speak to Qwen3-Omni on a remote Mac (undertowd /v1/voice/chat) and hear the answer while it is
// still being generated. The question is recorded as 16 kHz mono AAC (about 5x smaller than WAV: over a 150-200 ms
// Tailscale link the WAV upload alone cost several round trips), sent on one kept-alive connection; the answer arrives
// as 24 kHz int16 PCM chunks over SSE and is scheduled on an AVAudioPlayerNode as each chunk lands.

struct VoiceTurn: Identifiable, Equatable {
    let id = UUID()
    var questionSec: Double
    var text: String = ""
    var audioSec: Double = 0
    var firstAudioMs: Int = 0
    var wallMs: Int = 0
    var realtimeX: Double = 0
    var decodeTokS: Double = 0
    var done = false
}

enum VoicePhase: Equatable {
    case idle, listening, loading, thinking, speaking
    case error(String)
}

@MainActor
final class VoiceChatViewModel: ObservableObject {
    @Published var phase: VoicePhase = .idle
    @Published var turns: [VoiceTurn] = []
    @Published var level: Float = 0
    @Published var node: RemoteComputeNode? = nil
    @Published var checkingNodes = false
    var muted = false
    var onFinished: (() -> Void)? = nil

    private var recorder: AVAudioRecorder?
    private var recordURL: URL?
    private var meterTask: Task<Void, Never>?
    private var streamTask: Task<Void, Never>?
    private let engine = AVAudioEngine()
    private let player = AVAudioPlayerNode()
    private let format = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 24000, channels: 1, interleaved: false)!
    private var engineReady = false
    private let session: URLSession = {
        let cfg = URLSessionConfiguration.default
        cfg.timeoutIntervalForRequest = 900
        cfg.timeoutIntervalForResource = 900
        cfg.urlCache = nil
        return URLSession(configuration: cfg)
    }()
    private var queued = 0
    private var streamOpen = false
    private var generation = 0

    // MARK: Node

    /// Picks the first remote node whose daemon reports the voice capability (keeps the current one if it still does).
    func refreshNodes(_ nodes: [RemoteComputeNode]) async {
        checkingNodes = true
        defer { checkingNodes = false }
        var ordered = nodes
        if let cur = node, let i = ordered.firstIndex(where: { $0.id == cur.id }) {
            ordered.swapAt(0, i)
        }
        for n in ordered where await hasVoice(n) {
            node = n
            return
        }
        node = nil
    }

    private func hasVoice(_ n: RemoteComputeNode) async -> Bool {
        guard let url = URL(string: "\(n.normalizedURL)/v1/health") else { return false }
        var req = URLRequest(url: url, timeoutInterval: 4)
        if !n.token.isEmpty { req.setValue("Bearer \(n.token)", forHTTPHeaderField: "Authorization") }
        guard let (data, resp) = try? await session.data(for: req),
              (resp as? HTTPURLResponse)?.statusCode == 200,
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let caps = obj["capabilities"] as? [String: Any]
        else { return false }
        return (caps["voice"] as? Bool) ?? false
    }

    // MARK: Microphone

    func toggleMic() {
        switch phase {
        case .listening: stopAndSend()
        case .idle, .error: startListening()
        default: interrupt()
        }
    }

    func startListening() {
        interrupt()
        Task {
            guard await AVCaptureDevice.requestAccess(for: .audio) else {
                phase = .error("Microphone access is off")
                return
            }
            beginRecording()
        }
    }

    private func beginRecording() {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("undertow-voice-\(UUID().uuidString).m4a")
        let settings: [String: Any] = [
            AVFormatIDKey: kAudioFormatMPEG4AAC,
            AVSampleRateKey: 16000,
            AVNumberOfChannelsKey: 1,
            AVEncoderBitRateKey: 32000,
        ]
        do {
            let r = try AVAudioRecorder(url: url, settings: settings)
            r.isMeteringEnabled = true
            guard r.record() else { phase = .error("Microphone did not start"); return }
            recorder = r
            recordURL = url
            phase = .listening
            meterTask = Task { [weak self] in
                while !Task.isCancelled {
                    guard let self, let r = self.recorder else { return }
                    r.updateMeters()
                    let db = r.averagePower(forChannel: 0)
                    self.level = max(0, min(1, (db + 50) / 50))
                    try? await Task.sleep(nanoseconds: 50_000_000)
                }
            }
        } catch {
            phase = .error(error.localizedDescription)
        }
    }

    private func stopAndSend() {
        meterTask?.cancel()
        level = 0
        guard let r = recorder, let url = recordURL else { phase = .idle; return }
        let sec = r.currentTime
        r.stop()
        recorder = nil
        defer { try? FileManager.default.removeItem(at: url) }
        guard sec > 0.3, let data = try? Data(contentsOf: url) else { phase = .idle; return }
        send(wavData: data, questionSec: sec)
    }

    // MARK: Sending and streaming

    func send(fileURL: URL) {
        guard let data = try? Data(contentsOf: fileURL) else { phase = .error("Cannot read \(fileURL.lastPathComponent)"); return }
        let sec = (try? AVAudioFile(forReading: fileURL)).map { Double($0.length) / $0.processingFormat.sampleRate } ?? 0
        send(wavData: data, questionSec: sec)
    }

    func send(wavData: Data, questionSec: Double) {
        guard let node else { phase = .error("No Mac with voice is connected"); return }
        interrupt()
        generation += 1
        let gen = generation
        turns.append(VoiceTurn(questionSec: questionSec))
        phase = .thinking
        streamOpen = true
        streamTask = Task { [weak self] in
            await self?.stream(node: node, wav: wavData, gen: gen)
        }
    }

    /// Stops listening, the request and the playback.
    func interrupt() {
        meterTask?.cancel()
        recorder?.stop()
        recorder = nil
        level = 0
        streamTask?.cancel()
        streamTask = nil
        streamOpen = false
        generation += 1
        if engineReady { player.stop(); player.play() }
        queued = 0
        if phase != .idle { phase = .idle }
    }

    private func stream(node: RemoteComputeNode, wav: Data, gen: Int) async {
        guard let url = URL(string: "\(node.normalizedURL)/v1/voice/chat") else { return }
        var req = URLRequest(url: url, timeoutInterval: 900)
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.setValue("text/event-stream", forHTTPHeaderField: "Accept")
        if !node.token.isEmpty { req.setValue("Bearer \(node.token)", forHTTPHeaderField: "Authorization") }
        req.httpBody = try? JSONSerialization.data(withJSONObject: ["wav_b64": wav.base64EncodedString(), "max_tokens": 400, "max_frames": 1500])
        do {
            let (bytes, resp) = try await session.bytes(for: req)
            guard (resp as? HTTPURLResponse)?.statusCode == 200 else {
                fail("Voice node answered HTTP \((resp as? HTTPURLResponse)?.statusCode ?? 0)", gen)
                return
            }
            var event = ""
            for try await line in bytes.lines {
                if Task.isCancelled || gen != generation { return }
                if line.hasPrefix("event:") {
                    event = line.dropFirst(6).trimmingCharacters(in: .whitespaces)
                    continue
                }
                guard line.hasPrefix("data:"),
                      let jd = line.dropFirst(5).trimmingCharacters(in: .whitespaces).data(using: .utf8),
                      let obj = try? JSONSerialization.jsonObject(with: jd) as? [String: Any]
                else { continue }
                handle(event: event, obj)
            }
        } catch {
            if !Task.isCancelled { fail(error.localizedDescription, gen) }
            return
        }
        guard gen == generation else { return }
        streamOpen = false
        if queued == 0, case .error = phase {} else if queued == 0 { finishTurn() }
    }

    private func handle(event: String, _ obj: [String: Any]) {
        guard let i = turns.indices.last else { return }
        switch event {
        case "status":
            if (obj["phase"] as? String) == "loading" { phase = .loading }
        case "text":
            turns[i].text = (obj["text"] as? String) ?? ""
        case "audio":
            guard let b64 = obj["pcm_b64"] as? String, let pcm = Data(base64Encoded: b64) else { return }
            play(pcm)
            turns[i].audioSec += Double(pcm.count / 2) / 24000.0
            if turns[i].firstAudioMs == 0 { turns[i].firstAudioMs = (obj["at_ms"] as? NSNumber)?.intValue ?? 0 }
            if phase != .speaking { phase = .speaking }
        case "done":
            if let t = obj["text"] as? String, !t.isEmpty { turns[i].text = t }
            turns[i].wallMs = (obj["wall_ms"] as? NSNumber)?.intValue ?? 0
            turns[i].firstAudioMs = (obj["first_audio_ms"] as? NSNumber)?.intValue ?? turns[i].firstAudioMs
            turns[i].realtimeX = (obj["realtime_x"] as? NSNumber)?.doubleValue ?? 0
            turns[i].decodeTokS = (obj["decode_tok_s"] as? NSNumber)?.doubleValue ?? 0
            turns[i].done = true
        case "error":
            phase = .error((obj["message"] as? String) ?? "Voice engine error")
        default:
            break
        }
    }

    private func fail(_ msg: String, _ gen: Int) {
        guard gen == generation else { return }
        streamOpen = false
        phase = .error(msg)
    }

    // MARK: Playback

    private func ensureEngine() -> Bool {
        if engineReady { return true }
        engine.attach(player)
        engine.connect(player, to: engine.mainMixerNode, format: format)
        engine.mainMixerNode.outputVolume = muted ? 0 : 1
        do { try engine.start() } catch { phase = .error("Audio output: \(error.localizedDescription)"); return false }
        player.play()
        engineReady = true
        return true
    }

    private func play(_ pcm: Data) {
        guard ensureEngine() else { return }
        let n = pcm.count / 2
        guard n > 0, let buf = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(n)) else { return }
        buf.frameLength = AVAudioFrameCount(n)
        let dst = buf.floatChannelData![0]
        pcm.withUnsafeBytes { raw in
            let src = raw.bindMemory(to: Int16.self)
            for k in 0..<n { dst[k] = Float(Int16(littleEndian: src[k])) / 32768.0 }
        }
        queued += 1
        let gen = generation
        player.scheduleBuffer(buf, completionCallbackType: .dataPlayedBack) { [weak self] _ in
            Task { @MainActor in self?.played(gen) }
        }
    }

    private func played(_ gen: Int) {
        guard gen == generation else { return }
        queued = max(0, queued - 1)
        if queued == 0 && !streamOpen { finishTurn() }
    }

    private func finishTurn() {
        if case .error = phase { return }
        phase = .idle
        onFinished?()
    }
}

// MARK: - View

struct VoiceStudioView: View {
    @ObservedObject var voiceVM: VoiceChatViewModel
    @ObservedObject var imgVM: ImageStudioViewModel
    @Environment(\.colorScheme) private var colorScheme
    @State private var dropHover = false

    private var pal: AppPalette { AppPalette(isDark: colorScheme == .dark) }

    var body: some View {
        VStack(spacing: 0) {
            ScrollViewReader { proxy in
                ScrollView {
                    LazyVStack(alignment: .leading, spacing: 14) {
                        ForEach(voiceVM.turns) { turn in
                            turnCard(turn).id(turn.id)
                        }
                    }
                    .frame(maxWidth: 680)
                    .frame(maxWidth: .infinity)
                    .padding(.top, 76)
                    .padding(.horizontal, 24)
                    .padding(.bottom, 24)
                }
                .onChange(of: voiceVM.turns.last?.text) { _, _ in
                    if let id = voiceVM.turns.last?.id { withAnimation { proxy.scrollTo(id, anchor: .bottom) } }
                }
            }
            micDock
        }
        .background(pal.canvas)
        .onDrop(of: [.fileURL], isTargeted: $dropHover) { providers in
            guard let p = providers.first else { return false }
            _ = p.loadObject(ofClass: URL.self) { url, _ in
                guard let url else { return }
                Task { @MainActor in voiceVM.send(fileURL: url) }
            }
            return true
        }
        .overlay {
            if dropHover {
                RoundedRectangle(cornerRadius: 16).stroke(pal.accent, style: StrokeStyle(lineWidth: 2, dash: [6]))
                    .padding(12)
            }
        }
        .task { await voiceVM.refreshNodes(imgVM.settings.remoteNodes) }
    }

    private func turnCard(_ t: VoiceTurn) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 6) {
                Image(systemName: "waveform").foregroundStyle(pal.accent)
                Text(String(format: "%.1f s", t.questionSec))
                    .foregroundStyle(pal.textSecondary)
                Spacer()
                if t.done {
                    Text(String(format: "%.2f s", Double(t.firstAudioMs) / 1000.0))
                    Text("·").foregroundStyle(pal.textTertiary)
                    Text(String(format: "%.1f×", t.realtimeX))
                } else if t.audioSec > 0 {
                    Text(String(format: "%.1f s", t.audioSec))
                }
            }
            .font(.system(size: 11.5, weight: .medium).monospacedDigit())
            .foregroundStyle(pal.textSecondary)

            if t.text.isEmpty {
                ProgressView().controlSize(.small)
            } else {
                Text(t.text)
                    .font(.system(size: 14.5))
                    .foregroundStyle(pal.textPrimary)
                    .textSelection(.enabled)
            }
        }
        .padding(14)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(RoundedRectangle(cornerRadius: 14).fill(pal.elevated))
        .overlay(RoundedRectangle(cornerRadius: 14).stroke(pal.hairline, lineWidth: 0.6))
    }

    private var micColor: Color {
        switch voiceVM.phase {
        case .listening: return .red
        case .speaking: return pal.green
        case .error: return pal.amber
        default: return pal.accent
        }
    }

    private var micDock: some View {
        VStack(spacing: 10) {
            Button { voiceVM.toggleMic() } label: {
                ZStack {
                    Circle()
                        .fill(micColor.opacity(0.18))
                        .frame(width: 92, height: 92)
                        .scaleEffect(1 + CGFloat(voiceVM.level) * 0.35)
                        .animation(.easeOut(duration: 0.08), value: voiceVM.level)
                    Circle().fill(micColor).frame(width: 64, height: 64)
                        .shadow(color: micColor.opacity(0.4), radius: 8, y: 2)
                    Group {
                        switch voiceVM.phase {
                        case .listening: Image(systemName: "stop.fill")
                        case .loading, .thinking: ProgressView().controlSize(.small).tint(.white)
                        case .speaking: Image(systemName: "speaker.wave.2.fill")
                        default: Image(systemName: "mic.fill")
                        }
                    }
                    .font(.system(size: 24, weight: .semibold))
                    .foregroundStyle(.white)
                }
            }
            .buttonStyle(.plain)
            .keyboardShortcut(.space, modifiers: [])
            .disabled(voiceVM.node == nil && voiceVM.phase != .listening)
            .opacity(voiceVM.node == nil ? 0.45 : 1)

            Group {
                if case .error(let msg) = voiceVM.phase {
                    Text(msg).foregroundStyle(pal.amber)
                } else if voiceVM.node == nil {
                    Text(voiceVM.checkingNodes ? "…" : "No Mac with voice")
                        .foregroundStyle(pal.textTertiary)
                } else if voiceVM.phase == .loading {
                    Text("Loading Qwen3-Omni").foregroundStyle(pal.textSecondary)
                } else {
                    Text(voiceVM.node?.name ?? "").foregroundStyle(pal.textTertiary)
                }
            }
            .font(.system(size: 11.5, weight: .medium))
        }
        .padding(.vertical, 18)
        .frame(maxWidth: .infinity)
    }
}
