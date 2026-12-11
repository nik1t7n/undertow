import AVFoundation
import Foundation
import SwiftUI

// Voice mode (D19, D23): speak to Qwen3-Omni on a remote Mac (undertowd /v1/voice/chat) and hear the answer while it is
// still being generated. The question is recorded as 16 kHz mono AAC (about 5x smaller than WAV: over a 150-200 ms
// Tailscale link the WAV upload alone cost several round trips), sent on one kept-alive connection; the answer arrives
// as 24 kHz int16 PCM chunks over SSE and is scheduled on an AVAudioPlayerNode as each chunk lands.
// One conversation per session id: the node keeps the dialogue in its KV cache, New Chat starts another id.
// The mic stops by itself after a pause in speech; pressing it (or Space) while the answer plays cuts the answer and
// listens at once; Esc stops everything. Pressing the mic also asks the node to warm its GPU while the user talks.

struct VoiceTurn: Identifiable, Equatable {
    let id = UUID()
    var questionSec: Double
    var text: String = ""
    var audioSec: Double = 0
    var firstAudioMs: Int = 0
    var wallMs: Int = 0
    var realtimeX: Double = 0
    var decodeTokS: Double = 0
    var memoryTurns: Int = 0
    var reusedTokens: Int = 0
    var promptTokens: Int = 0
    var cancelled = false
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
    @Published var level: Float = 0  // mic level while listening, answer loudness while speaking (0...1)
    @Published var node: RemoteComputeNode? = nil
    @Published var checkingNodes = false
    var muted = false
    var onFinished: (() -> Void)? = nil

    private var sessionID = UUID().uuidString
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

    /// Fire-and-forget POST to the node (warm-up, cancel): the answer does not matter, older nodes return 404.
    private func ping(_ path: String) {
        guard let node, let url = URL(string: "\(node.normalizedURL)\(path)") else { return }
        var req = URLRequest(url: url, timeoutInterval: 10)
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        if !node.token.isEmpty { req.setValue("Bearer \(node.token)", forHTTPHeaderField: "Authorization") }
        req.httpBody = Data("{}".utf8)
        session.dataTask(with: req).resume()
    }

    // MARK: Conversation

    /// New Chat: forget the dialogue (a new session id, so the node starts a fresh one).
    func newConversation() {
        interrupt()
        turns.removeAll()
        sessionID = UUID().uuidString
        if case .error = phase { phase = .idle }
    }

    var lastTurn: VoiceTurn? { turns.last(where: { $0.done }) }

    // MARK: Microphone

    func toggleMic() {
        switch phase {
        case .listening: stopAndSend()
        default: startListening()  // idle, error, or barge-in over an answer being spoken
        }
    }

    func startListening() {
        interrupt()
        guard node != nil else { return }
        ping("/v1/voice/warm")  // the GPU warms up while the user is still talking (D19: +0.35-0.45 s after quiet)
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
            meterTask = Task { [weak self] in await self?.listenLoop() }
        } catch {
            phase = .error(error.localizedDescription)
        }
    }

    /// Mic level for the orb, and the end of the question: the noise floor is learned in the first 0.3 s and then
    /// follows the room; speech is >= 10 dB above it. Recording stops 0.9 s after the speech ends, gives up after
    /// 12 s without any speech, and is cut at 60 s.
    private func listenLoop() async {
        let tick = 0.04
        var elapsed = 0.0, voicedSec = 0.0, sinceVoice = 0.0
        var floorDB: Float = 0
        var started = false
        while !Task.isCancelled {
            guard let r = recorder else { return }
            r.updateMeters()
            let db = r.averagePower(forChannel: 0)
            if elapsed < 0.3 { floorDB = elapsed == 0 ? db : min(floorDB, db) }
            let voiced = elapsed >= 0.3 && db > max(floorDB + 10, -55)
            if !voiced && elapsed >= 0.3 { floorDB += (db < floorDB ? 0.3 : 0.02) * (db - floorDB) }
            if voiced { voicedSec += tick; sinceVoice = 0 } else { sinceVoice += tick }
            if voicedSec >= 0.2 { started = true }
            let target = max(0, min(1, (db - floorDB) / 30))
            level += (target - level) * (target > level ? 0.6 : 0.18)
            if (started && sinceVoice >= 0.9) || elapsed >= 60 { stopAndSend(); return }
            if !started && elapsed >= 12 { interrupt(); return }
            elapsed += tick
            try? await Task.sleep(nanoseconds: UInt64(tick * 1e9))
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

    /// Stops listening, the answer on the node (barge-in: what was said stays in the dialogue) and the playback.
    func interrupt() {
        meterTask?.cancel()
        recorder?.stop()
        recorder = nil
        level = 0
        if streamOpen || queued > 0 {
            ping("/v1/voice/cancel")
            if let i = turns.indices.last, !turns[i].done { turns[i].cancelled = true }
        }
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
        req.httpBody = try? JSONSerialization.data(withJSONObject: [
            "wav_b64": wav.base64EncodedString(), "session_id": sessionID, "max_tokens": 400, "max_frames": 1500,
        ])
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
        func num(_ k: String) -> NSNumber? { obj[k] as? NSNumber }
        switch event {
        case "status":
            if (obj["phase"] as? String) == "loading" { phase = .loading }
        case "text":
            turns[i].text = (obj["text"] as? String) ?? ""
        case "audio":
            guard let b64 = obj["pcm_b64"] as? String, let pcm = Data(base64Encoded: b64) else { return }
            play(pcm)
            turns[i].audioSec += Double(pcm.count / 2) / 24000.0
            if turns[i].firstAudioMs == 0 { turns[i].firstAudioMs = num("at_ms")?.intValue ?? 0 }
            if phase != .speaking { phase = .speaking }
        case "done":
            if let t = obj["text"] as? String, !t.isEmpty { turns[i].text = t }
            turns[i].wallMs = num("wall_ms")?.intValue ?? 0
            turns[i].firstAudioMs = num("first_audio_ms")?.intValue ?? turns[i].firstAudioMs
            turns[i].realtimeX = num("realtime_x")?.doubleValue ?? 0
            turns[i].decodeTokS = num("decode_tok_s")?.doubleValue ?? 0
            turns[i].memoryTurns = num("turns")?.intValue ?? 0
            turns[i].reusedTokens = num("prefix_reused")?.intValue ?? 0
            turns[i].promptTokens = num("prompt_tokens")?.intValue ?? 0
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
        // loudness of what is actually playing drives the orb while the answer speaks
        engine.mainMixerNode.installTap(onBus: 0, bufferSize: 1024, format: nil, block: Self.levelTap(WeakRef(self)))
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
        player.scheduleBuffer(buf, completionCallbackType: .dataPlayedBack,
                              completionHandler: Self.playedHandler(WeakRef(self), gen))
    }

    // AVAudioEngine calls taps and completion handlers on its own audio threads. A closure written inside this
    // @MainActor class inherits main-actor isolation and the Swift 6 runtime traps when such a thread calls it
    // (_dispatch_assert_queue_fail, the Voice crash of 2026-12-11), so these blocks are made in nonisolated helpers
    // and only hop back to the main actor with their result.
    private nonisolated static func levelTap(_ vm: WeakRef<VoiceChatViewModel>) -> @Sendable (AVAudioPCMBuffer, AVAudioTime) -> Void {
        return { buf, _ in
            guard let ch = buf.floatChannelData?[0], buf.frameLength > 0 else { return }
            var sum: Float = 0
            for k in 0..<Int(buf.frameLength) { sum += ch[k] * ch[k] }
            let db = 10 * log10(max(sum / Float(buf.frameLength), 1e-9))
            let target = max(0, min(1, (db + 50) / 38))
            Task { @MainActor in vm.ref?.outputLevel(target) }
        }
    }

    private nonisolated static func playedHandler(_ vm: WeakRef<VoiceChatViewModel>, _ gen: Int) -> @Sendable (AVAudioPlayerNodeCompletionCallbackType) -> Void {
        return { _ in Task { @MainActor in vm.ref?.played(gen) } }
    }

    private func outputLevel(_ target: Float) {
        guard phase == .speaking else { return }
        level += (target - level) * (target > level ? 0.55 : 0.2)
    }

    private func played(_ gen: Int) {
        guard gen == generation else { return }
        queued = max(0, queued - 1)
        if queued == 0 && !streamOpen { finishTurn() }
    }

    private func finishTurn() {
        if case .error = phase { return }
        phase = .idle
        level = 0
        onFinished?()
    }
}

/// A weak reference that may travel to an audio or I/O thread; the object is touched only back on the main actor.
final class WeakRef<T: AnyObject>: @unchecked Sendable {
    weak var ref: T?
    init(_ r: T) { ref = r }
}

// MARK: - Orb

/// A living sphere: it breathes at rest, follows the voice while listening and the answer while speaking, and turns
/// slowly while the model thinks. The state reads from motion and colour alone.
struct VoiceOrb: View {
    let phase: VoicePhase
    let level: Float
    let pal: AppPalette

    private struct Look { var a: Color; var b: Color; var amp: Double; var speed: Double; var gain: Double }

    private var look: Look {
        switch phase {
        case .idle: return Look(a: pal.accent, b: pal.purple, amp: 0.025, speed: 0.5, gain: 0)
        case .listening: return Look(a: pal.accent, b: Color(hex: 0x5AC8FA), amp: 0.03, speed: 1.3, gain: 1)
        case .loading, .thinking: return Look(a: pal.purple, b: pal.accent, amp: 0.045, speed: 2.4, gain: 0)
        case .speaking: return Look(a: pal.accent, b: pal.green, amp: 0.03, speed: 1.7, gain: 1.2)
        case .error: return Look(a: pal.amber, b: pal.amber.opacity(0.7), amp: 0.02, speed: 0.4, gain: 0)
        }
    }

    var body: some View {
        TimelineView(.animation) { tl in
            Canvas { ctx, size in
                let t = tl.date.timeIntervalSinceReferenceDate
                let lk = look
                let lv = Double(level) * lk.gain
                let thinking = phase == .thinking || phase == .loading
                let pulse = thinking ? 0.03 * sin(t * 3) : 0
                let c = CGPoint(x: size.width / 2, y: size.height / 2)
                let R = min(size.width, size.height) / 2 * 0.70 * (1 + lv * 0.16 + pulse)
                let amp = lk.amp + lv * 0.06
                var path = Path()
                let n = 144
                for i in 0...n {
                    let th = Double(i) / Double(n) * 2 * .pi
                    let w = sin(3 * th + t * lk.speed) * 0.6 + sin(5 * th - t * lk.speed * 1.3) * 0.3
                        + sin(2 * th + t * lk.speed * 0.7) * 0.4
                    let r = R * (1 + amp * w)
                    let p = CGPoint(x: c.x + r * cos(th), y: c.y + r * sin(th))
                    if i == 0 { path.move(to: p) } else { path.addLine(to: p) }
                }
                path.closeSubpath()
                let ang = t * (thinking ? 1.6 : 0.35)
                let s = CGPoint(x: c.x + R * cos(ang), y: c.y + R * sin(ang))
                let e = CGPoint(x: c.x - R * cos(ang), y: c.y - R * sin(ang))
                ctx.drawLayer { g in  // glow
                    g.addFilter(.blur(radius: R * 0.28))
                    g.opacity = 0.45 + lv * 0.3
                    g.fill(path, with: .linearGradient(Gradient(colors: [lk.a, lk.b]), startPoint: s, endPoint: e))
                }
                ctx.fill(path, with: .linearGradient(Gradient(colors: [lk.a, lk.b]), startPoint: s, endPoint: e))
                ctx.fill(path, with: .radialGradient(Gradient(colors: [Color.white.opacity(0.35), .clear]),
                                                     center: CGPoint(x: c.x - R * 0.35, y: c.y - R * 0.4),
                                                     startRadius: 0, endRadius: R * 1.1))
            }
        }
        .accessibilityLabel(Text("Voice"))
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
                    LazyVStack(alignment: .leading, spacing: 18) {
                        ForEach(voiceVM.turns) { turn in
                            if !turn.text.isEmpty {
                                Text(turn.text)
                                    .font(.system(size: 15))
                                    .lineSpacing(3)
                                    .foregroundStyle(turn.id == voiceVM.turns.last?.id ? pal.textPrimary : pal.textTertiary)
                                    .textSelection(.enabled)
                                    .frame(maxWidth: .infinity, alignment: .leading)
                                    .id(turn.id)
                            }
                        }
                    }
                    .frame(maxWidth: 620)
                    .frame(maxWidth: .infinity)
                    .padding(.top, 76)
                    .padding(.horizontal, 28)
                    .padding(.bottom, 12)
                }
                .scrollIndicators(.hidden)
                .mask(LinearGradient(stops: [.init(color: .clear, location: 0), .init(color: .black, location: 0.18),
                                             .init(color: .black, location: 1)], startPoint: .top, endPoint: .bottom))
                .onChange(of: voiceVM.turns.last?.text) { _, _ in
                    if let id = voiceVM.turns.last?.id { withAnimation { proxy.scrollTo(id, anchor: .bottom) } }
                }
            }
            orbDock
        }
        .background(pal.canvas)
        .onDrop(of: [.fileURL], isTargeted: $dropHover) { providers in
            guard let p = providers.first else { return false }
            _ = p.loadObject(ofClass: URL.self, completionHandler: Self.dropHandler(WeakRef(voiceVM)))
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

    // called on an I/O thread: built outside the view's main-actor isolation (see VoiceChatViewModel.levelTap)
    private nonisolated static func dropHandler(_ vm: WeakRef<VoiceChatViewModel>) -> @Sendable (URL?, (any Error)?) -> Void {
        return { url, _ in
            guard let url else { return }
            Task { @MainActor in vm.ref?.send(fileURL: url) }
        }
    }

    private var orbDock: some View {
        VStack(spacing: 8) {
            Button { voiceVM.toggleMic() } label: {
                VoiceOrb(phase: voiceVM.phase, level: voiceVM.level, pal: pal)
                    .frame(width: 230, height: 230)
                    .contentShape(Circle().inset(by: 40))
            }
            .buttonStyle(.plain)
            .keyboardShortcut(.space, modifiers: [])
            .disabled(voiceVM.node == nil && voiceVM.phase != .listening)
            .opacity(voiceVM.node == nil ? 0.35 : 1)
            .animation(.easeInOut(duration: 0.35), value: voiceVM.phase)

            Group {
                if case .error(let msg) = voiceVM.phase {
                    Text(msg).foregroundStyle(pal.amber)
                } else if voiceVM.node == nil && !voiceVM.checkingNodes {
                    Text("No Mac with voice").foregroundStyle(pal.textTertiary)
                } else {
                    Text(" ")
                }
            }
            .font(.system(size: 11.5, weight: .medium))
            .lineLimit(2)
            .multilineTextAlignment(.center)
        }
        .padding(.bottom, 26)
        .frame(maxWidth: .infinity)
    }
}

/// Top-bar pill with the last answer's speed; the details open on click (progressive disclosure, like Chat and Image).
struct VoiceTelemetryPill: View {
    @ObservedObject var voiceVM: VoiceChatViewModel
    @Environment(\.colorScheme) private var colorScheme
    @State private var open = false

    private var pal: AppPalette { AppPalette(isDark: colorScheme == .dark) }

    var body: some View {
        MacPillButton(active: open, height: 28, horizontalPadding: 10) { open.toggle() } label: {
            HStack(spacing: 6) {
                if voiceVM.phase == .loading {
                    ProgressView().controlSize(.mini)
                    Text("Loading")
                } else if let t = voiceVM.lastTurn {
                    Text(String(format: "%.2f s", Double(t.firstAudioMs) / 1000.0))
                    Text("·").foregroundStyle(pal.textTertiary)
                    Text(String(format: "%.1f×", t.realtimeX))
                } else {
                    Text(voiceVM.node?.name ?? "Voice")
                }
            }
            .font(.system(size: 12, weight: .medium).monospacedDigit())
            .foregroundStyle(open ? pal.accent : pal.textSecondary)
        }
        .popover(isPresented: $open, arrowEdge: .bottom) {
            VStack(alignment: .leading, spacing: 7) {
                row("Node", voiceVM.node?.name ?? "-")
                if let t = voiceVM.lastTurn {
                    row("First audio", String(format: "%.2f s", Double(t.firstAudioMs) / 1000.0))
                    row("Answer", String(format: "%.1f s audio in %.1f s", t.audioSec, Double(t.wallMs) / 1000.0))
                    row("Realtime", String(format: "%.1f×", t.realtimeX))
                    row("Thinker", String(format: "%.0f tok/s", t.decodeTokS))
                    row("Question", String(format: "%.1f s", t.questionSec))
                    row("Memory", "\(t.memoryTurns) turns · \(t.reusedTokens)/\(t.promptTokens) tokens cached")
                }
            }
            .font(.system(size: 12).monospacedDigit())
            .padding(14)
            .frame(width: 290)
        }
    }

    private func row(_ k: String, _ v: String) -> some View {
        HStack {
            Text(k).foregroundStyle(pal.textSecondary)
            Spacer()
            Text(v).foregroundStyle(pal.textPrimary)
        }
    }
}
