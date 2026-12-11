import AppKit
import Foundation
import SwiftUI

final class EngineBox: @unchecked Sendable {
    let ptr: OpaquePointer
    init() { self.ptr = utow_create() }
    deinit { utow_destroy(ptr) }
}

final class TokenizerBox: @unchecked Sendable {
    let ptr: OpaquePointer
    init() { self.ptr = utow_tok_create() }
    deinit { utow_tok_destroy(ptr) }
}

// Undertow-Loop engine: runs the whole decode loop itself and keeps the chat's KV cache between turns.
final class LoopBox: @unchecked Sendable {
    let ptr: OpaquePointer
    // One generation at a time: after Stop the old call returns at its next token, a new send waits for it.
    let busy = NSLock()
    init() { self.ptr = utow_loop_create() }
    deinit { utow_loop_destroy(ptr) }
}

// One loop generation: the engine calls back on its own thread for every token; the UI gets throttled snapshots.
final class LoopRun: @unchecked Sendable {
    private let lock = NSLock()
    private var stopped = false
    var bytes: [UInt8] = []          // touched only on the generating thread
    var tokens = 0
    var firstTokenAt: CFAbsoluteTime = 0
    var lastUI: CFAbsoluteTime = 0
    let onProgress: @Sendable ([UInt8], Int, Double) -> Void

    init(onProgress: @escaping @Sendable ([UInt8], Int, Double) -> Void) { self.onProgress = onProgress }

    var isStopped: Bool { lock.lock(); defer { lock.unlock() }; return stopped }
    func stop() { lock.lock(); stopped = true; lock.unlock() }

    func received(_ piece: UnsafePointer<CChar>?, _ len: Int32) {
        let now = CFAbsoluteTimeGetCurrent()
        if tokens == 0 { firstTokenAt = now }
        if let piece, len > 0 {
            piece.withMemoryRebound(to: UInt8.self, capacity: Int(len)) {
                bytes.append(contentsOf: UnsafeBufferPointer(start: $0, count: Int(len)))
            }
        }
        tokens += 1
        if tokens <= 4 || now - lastUI >= 0.045 {
            lastUI = now
            let tps = tokens > 1 ? Double(tokens - 1) / max(0.001, now - firstTokenAt) : 0
            onProgress(bytes, tokens, tps)
        }
    }

    // Splits raw model output into (answer, thinking). Reasoning sits before "</think>"; a model may open it itself.
    static func split(_ raw: String, thinkingPrompted: Bool) -> (String, String) {
        if let end = raw.range(of: "</think>") {
            let th = String(raw[..<end.lowerBound]).replacingOccurrences(of: "<think>", with: "")
            return (String(raw[end.upperBound...]).trimmingCharacters(in: .whitespacesAndNewlines),
                    th.trimmingCharacters(in: .whitespacesAndNewlines))
        }
        if thinkingPrompted || raw.trimmingCharacters(in: .whitespacesAndNewlines).hasPrefix("<think>") {
            return ("", raw.replacingOccurrences(of: "<think>", with: "").trimmingCharacters(in: .whitespacesAndNewlines))
        }
        return (raw.trimmingCharacters(in: .whitespacesAndNewlines), "")
    }
}

private let loopTokenCallback: UtowLoopTokenFn = { ctx, piece, len, _ in
    guard let ctx else { return 0 }
    let run = Unmanaged<LoopRun>.fromOpaque(ctx).takeUnretainedValue()
    run.received(piece, len)
    return run.isStopped ? 0 : 1
}

struct LoadedConfigSignature: Equatable {
    var modelPath: String
    var mtpEnabled: Bool
    var governorEnabled: Bool
    var cacheCapSlots: Int
    var maxSeq: Int
    var kvQ8: Bool
    var loraPath: String
}

@MainActor
final class UndertowViewModel: ObservableObject {
    // Persistent app state
    @Published var settings: EngineSettings
    @Published var models: [LocalModel] = []
    @Published var extraModelPaths: [String] = []
    @Published var threads: [ChatThread] = []
    @Published var activeThreadId: UUID
    @Published var memories: [MemoryFact] = []

    // UI state
    @Published var sidebarOpen: Bool = true
    @Published var inspectorOpen: Bool = false
    @Published var inspectorTab: InspectorTab = .live
    @Published var searchQuery: String = ""
    @Published var composerText: String = ""
    @Published var attachedSnippet: String? = nil
    @Published var attachedFileName: String? = nil
    @Published var showAddModelSheet: Bool = false
    @Published var toastText: String? = nil

    // Engine runtime state
    @Published var isLoadingModel: Bool = false
    @Published var isGenerating: Bool = false
    @Published var engineLoaded: Bool = false
    @Published var loadError: String? = nil
    @Published var loadedSig: LoadedConfigSignature? = nil
    @Published var loadedKind: String = "moe"
    @Published var prefillTokS: Double = 0.0
    @Published var reusedTokens: Int = 0

    // Live telemetry
    @Published var decodeTokS: Double = 0.0
    @Published var tokPerStep: Double = 0.0
    @Published var ioMsPerTok: Double = 0.0
    @Published var gpuMsPerTok: Double = 0.0
    @Published var mtpMsPerTok: Double = 0.0
    @Published var cacheHitPct: Double = 0.0
    @Published var mtpAcceptPct: Double = 0.0
    @Published var sparkline: [Double] = []

    @Published var residentGiB: Double = 0.0
    @Published var footprintGiB: Double = 0.0
    @Published var kvResGiB: Double = 0.0
    @Published var poolResGiB: Double = 0.0
    @Published var activeSlots: Int = 0
    @Published var capSlots: Int = 2048
    @Published var dualArena: Bool = false
    @Published var hotSlots: Int = 0
    @Published var coldSlots: Int = 0
    @Published var kvQ8Active: Bool = true
    @Published var draftVocabSize: Int = 0
    @Published var prefixCacheHits: Int = 0
    @Published var prefixCacheSaved: Int = 0
    @Published var loraMergedCount: Int = 0
    @Published var govShrinks: Int = 0
    @Published var govGrows: Int = 0
    @Published var cacheIsLRU: Bool = false
    @Published var workingSet: Double = 0.0
    @Published var prefetchKNow: Int = 0
    @Published var mtpDraftsNow: Int = 0
    @Published var tunerMoves: Int = 0
    @Published var contextUsed: Int = 0
    @Published var contextLimit: Int = 4096
    @Published var thermalState: Int = 0
    @Published var lastGovShrinkCount: Int = 0

    private var engineBox: EngineBox? = nil
    private var tokBox: TokenizerBox? = nil
    private var loopBox: LoopBox? = nil
    private var loopRun: LoopRun? = nil

    var isLoopLoaded: Bool { engineLoaded && loopBox != nil }
    private var runTask: Task<Void, Never>? = nil
    private var pollTask: Task<Void, Never>? = nil
    private var activeEngineThreadId: UUID? = nil
    private var pendingFollowupTok: Int32 = 248046
    private var lastToastTask: Task<Void, Never>? = nil

    var activeModel: LocalModel? {
        models.first(where: { $0.path == settings.selectedModelPath }) ?? models.first
    }

    var activeThreadIndex: Int? {
        threads.firstIndex(where: { $0.id == activeThreadId })
    }

    var activeThread: ChatThread? {
        guard let idx = activeThreadIndex else { return nil }
        return threads[idx]
    }

    var needsReload: Bool {
        guard engineLoaded, let sig = loadedSig, let cur = activeModel else { return false }
        if cur.isLoop || loopBox != nil { return sig.modelPath != cur.path || sig.maxSeq != settings.maxSeq }
        return sig != LoadedConfigSignature(
            modelPath: cur.path,
            mtpEnabled: settings.mtpEnabled,
            governorEnabled: settings.governorEnabled,
            cacheCapSlots: settings.cacheCapSlots,
            maxSeq: settings.maxSeq,
            kvQ8: settings.kvQ8,
            loraPath: settings.loraPath
        )
    }

    var thermalLabel: String {
        switch thermalState {
        case 0: return "Nominal"
        case 1: return "Fair"
        case 2: return "Serious"
        default: return "Critical"
        }
    }

    init() {
        let savedSettings = PersistenceStore.load("settings.json", fallback: EngineSettings())
        let savedExtra = PersistenceStore.load("extra_models.json", fallback: [String]())
        let savedMemories = PersistenceStore.load("memories.json", fallback: [MemoryFact]())
        var savedThreads = PersistenceStore.load("threads.json", fallback: [ChatThread]())

        let discovered = PersistenceStore.discoverModels(extraPaths: savedExtra)
        var s = savedSettings
        if s.selectedModelPath.isEmpty || !discovered.contains(where: { $0.path == s.selectedModelPath }) {
            s.selectedModelPath = discovered.first?.path ?? ""
        }

        if savedThreads.isEmpty {
            let first = ChatThread(title: "New chat", modelId: s.selectedModelPath)
            savedThreads = [first]
        }

        self.settings = s
        self.extraModelPaths = savedExtra
        self.models = discovered
        self.memories = savedMemories
        self.threads = savedThreads
        self.activeThreadId = savedThreads[0].id
        self.contextLimit = s.maxSeq
        self.capSlots = s.cacheCapSlots

        startStatePolling()
        if activeModel != nil {
            loadActiveModel()
        }
    }

    deinit {
        pollTask?.cancel()
    }

    func saveSettings() {
        PersistenceStore.save(settings, to: "settings.json")
        applyLiveTuningKnobs()
    }

    func saveThreads() {
        PersistenceStore.save(threads, to: "threads.json")
    }

    func saveMemories() {
        PersistenceStore.save(memories, to: "memories.json")
    }

    func showToast(_ text: String) {
        lastToastTask?.cancel()
        withAnimation(.spring(response: 0.28, dampingFraction: 0.90)) {
            toastText = text
        }
        lastToastTask = Task {
            try? await Task.sleep(nanoseconds: 1_900_000_000)
            guard !Task.isCancelled else { return }
            withAnimation(.easeOut(duration: 0.20)) {
                toastText = nil
            }
        }
    }

    private func startStatePolling() {
        pollTask?.cancel()
        pollTask = Task { [weak self] in
            while !Task.isCancelled {
                try? await Task.sleep(nanoseconds: 650_000_000)
                guard !Task.isCancelled else { break }
                self?.refreshEngineState()
            }
        }
    }

    func refreshEngineState() {
        thermalState = Int(utow_thermal_state())
        if let lb = loopBox {
            if !isGenerating { contextUsed = Int(utow_loop_context_tokens(lb.ptr)) }
            return
        }
        guard let eb = engineBox, !isGenerating else { return }
        var st = UtowEngineState()
        utow_get_state(eb.ptr, &st)
        applyEngineState(st)
    }

    private func applyEngineState(_ st: UtowEngineState) {
        residentGiB = st.resident_gib
        footprintGiB = st.footprint_gib
        kvResGiB = st.kv_res_gib
        poolResGiB = st.pool_res_gib
        workingSet = st.working_set
        activeSlots = Int(st.active_slots)
        capSlots = Int(st.cap_slots)
        dualArena = st.dual_arena != 0
        hotSlots = Int(st.hot_slots)
        coldSlots = Int(st.cold_slots)
        kvQ8Active = st.kv_q8 != 0
        draftVocabSize = Int(st.draft_vocab_size)
        prefixCacheHits = Int(st.prefix_cache_hits)
        prefixCacheSaved = Int(st.prefix_cache_saved)
        govShrinks = Int(st.gov_shrinks)
        govGrows = Int(st.gov_grows)
        cacheIsLRU = st.cache_lru != 0
        prefetchKNow = Int(st.prefetch_k_now)
        mtpDraftsNow = Int(st.mtp_drafts_now)
        tunerMoves = Int(st.tuner_moves)
        contextUsed = Int(st.pos)
        contextLimit = Int(st.max_seq)
        thermalState = Int(st.thermal_state)
    }

    func pickLoraAdapter() {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = true
        panel.allowsMultipleSelection = false
        panel.message = "Select an MLX or HuggingFace PEFT LoRA folder (or .safetensors file)"
        if panel.runModal() == .OK, let url = panel.url {
            settings.loraPath = url.standardizedFileURL.path
            saveSettings()
        }
    }

    func clearLoraAdapter() {
        settings.loraPath = ""
        loraMergedCount = 0
        saveSettings()
    }

    func applyLiveTuningKnobs() {
        guard let eb = engineBox, loopBox == nil else { return }
        let prefK: Int32 = settings.autoTune ? -1 : Int32(settings.manualPrefetchK)
        let tailSkipRank: Int32 = settings.turboTailSkip ? 6 : 8
        utow_set_prefetch_k(eb.ptr, prefK)
        utow_set_tail_skip_rank(eb.ptr, tailSkipRank)
    }

    private func metalShaderPath() -> String? {
        if let p = Bundle.main.path(forResource: "q4mob_kernels", ofType: "metal") {
            return p
        }
        let repoFallback = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Projects/undertow/engine/q4mob_kernels.metal").path
        if FileManager.default.fileExists(atPath: repoFallback) {
            return repoFallback
        }
        return nil
    }

    func loadActiveModel() {
        guard let model = activeModel else {
            loadError = "No local model bundle found in ~/undertow-data"
            return
        }
        guard !isLoadingModel else { return }
        stopGeneration()
        if model.isLoop {
            loadLoopModel(model)
            return
        }

        guard let metalPath = metalShaderPath() else {
            loadError = "Metal shader q4mob_kernels.metal not found"
            return
        }

        let targetSig = LoadedConfigSignature(
            modelPath: model.path,
            mtpEnabled: settings.mtpEnabled && model.hasMtp,
            governorEnabled: settings.governorEnabled,
            cacheCapSlots: settings.cacheCapSlots,
            maxSeq: settings.maxSeq,
            kvQ8: settings.kvQ8,
            loraPath: settings.loraPath
        )
        let prefK: Int32 = settings.autoTune ? -1 : Int32(settings.manualPrefetchK)
        let tailSkipRank: Int32 = settings.turboTailSkip ? 6 : 8

        isLoadingModel = true
        loadError = nil
        loraMergedCount = 0
        // Release previous engine FIRST so RAM never doubles
        engineBox = nil
        tokBox = nil
        loopBox = nil
        engineLoaded = false
        activeEngineThreadId = nil

        Task.detached(priority: .userInitiated) {
            let t0 = CFAbsoluteTimeGetCurrent()
            let eb = EngineBox()
            let tb = TokenizerBox()
            var errBuf = [CChar](repeating: 0, count: 512)

            let tokPath = URL(fileURLWithPath: targetSig.modelPath).appendingPathComponent("tiktoken.model").path
            let tokOk = utow_tok_load(tb.ptr, tokPath, &errBuf, Int32(errBuf.count))
            if tokOk == 0 {
                let utf8 = errBuf.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }
                let msg = String(decoding: utf8, as: UTF8.self)
                await MainActor.run {
                    self.isLoadingModel = false
                    self.loadError = "Tokenizer error: \(msg)"
                }
                return
            }

            utow_set_kv_q8(eb.ptr, targetSig.kvQ8 ? 1 : 0)
            let ok = utow_load(
                eb.ptr,
                targetSig.modelPath,
                metalPath,
                Int32(targetSig.maxSeq),
                Int32(targetSig.cacheCapSlots),
                targetSig.mtpEnabled ? 1 : 0,
                targetSig.governorEnabled ? 1 : 0,
                &errBuf,
                Int32(errBuf.count)
            )
            if ok == 0 {
                let utf8 = errBuf.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }
                let msg = String(decoding: utf8, as: UTF8.self)
                await MainActor.run {
                    self.isLoadingModel = false
                    self.loadError = "Engine load error: \(msg)"
                }
                return
            }

            var mergedLora: Int32 = 0
            if !targetSig.loraPath.isEmpty {
                var lerr = [CChar](repeating: 0, count: 512)
                mergedLora = utow_load_lora(eb.ptr, targetSig.loraPath, 0.0, &lerr, Int32(lerr.count))
                if mergedLora < 0 {
                    let utf8 = lerr.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }
                    let msg = String(decoding: utf8, as: UTF8.self)
                    await MainActor.run {
                        self.isLoadingModel = false
                        self.loadError = "LoRA merge error: \(msg)"
                    }
                    return
                }
            }

            utow_set_prefetch_k(eb.ptr, prefK)
            utow_set_tail_skip_rank(eb.ptr, tailSkipRank)
            var st = UtowEngineState()
            utow_get_state(eb.ptr, &st)
            let dt = CFAbsoluteTimeGetCurrent() - t0
            let mergedLoraFinal = Int(mergedLora)

            await MainActor.run {
                self.engineBox = eb
                self.tokBox = tb
                self.loadedKind = "moe"
                self.loadedSig = targetSig
                self.loraMergedCount = mergedLoraFinal
                self.engineLoaded = true
                self.isLoadingModel = false
                self.applyEngineState(st)
                self.showToast(String(format: "Loaded %@ in %.1fs", model.name, dt))
            }
        }
    }

    private func loopShaderPath() -> String? {
        if let p = Bundle.main.path(forResource: "uloop_kernels", ofType: "metal") { return p }
        let repoFallback = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Projects/undertow/engine/uloop_kernels.metal").path
        return FileManager.default.fileExists(atPath: repoFallback) ? repoFallback : nil
    }

    private func loadLoopModel(_ model: LocalModel) {
        guard let shader = loopShaderPath() else {
            loadError = "Metal shader uloop_kernels.metal not found"
            return
        }
        let sig = LoadedConfigSignature(modelPath: model.path, mtpEnabled: false,
                                        governorEnabled: settings.governorEnabled,
                                        cacheCapSlots: settings.cacheCapSlots, maxSeq: settings.maxSeq,
                                        kvQ8: true, loraPath: "")
        isLoadingModel = true
        loadError = nil
        engineBox = nil
        tokBox = nil
        loopBox = nil
        engineLoaded = false
        activeEngineThreadId = nil

        Task.detached(priority: .userInitiated) {
            let t0 = CFAbsoluteTimeGetCurrent()
            let lb = LoopBox()
            var errBuf = [CChar](repeating: 0, count: 512)
            let ok = utow_loop_load(lb.ptr, sig.modelPath, shader, Int32(sig.maxSeq), &errBuf, Int32(errBuf.count))
            let msg = String(decoding: errBuf.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }, as: UTF8.self)
            let maxSeq = Int(utow_loop_max_seq(lb.ptr))
            let dt = CFAbsoluteTimeGetCurrent() - t0
            await MainActor.run {
                self.isLoadingModel = false
                guard ok != 0 else {
                    self.loadError = "Engine load error: \(msg)"
                    return
                }
                self.loopBox = lb
                self.loadedKind = "loop"
                self.loadedSig = sig
                self.engineLoaded = true
                self.residentGiB = model.residentGiB
                self.footprintGiB = model.residentGiB
                self.contextUsed = 0
                self.contextLimit = maxSeq
                self.showToast(String(format: "Loaded %@ in %.1fs", model.name, dt))
            }
        }
    }

    func unloadModel() {
        stopGeneration()
        engineBox = nil
        tokBox = nil
        loopBox = nil
        engineLoaded = false
        loadedSig = nil
        activeEngineThreadId = nil
        residentGiB = 0
        footprintGiB = 0
        activeSlots = 0
        contextUsed = 0
        showToast("Weights unloaded")
    }

    func selectModel(_ model: LocalModel) {
        guard settings.selectedModelPath != model.path || !engineLoaded else { return }
        settings.selectedModelPath = model.path
        saveSettings()
        loadActiveModel()
    }

    func addModelFolder(_ url: URL) {
        guard let model = PersistenceStore.inspectBundle(at: url) else {
            showToast("Folder must contain manifest.json and a tokenizer")
            return
        }
        if !extraModelPaths.contains(model.path) {
            extraModelPaths.append(model.path)
            PersistenceStore.save(extraModelPaths, to: "extra_models.json")
        }
        models = PersistenceStore.discoverModels(extraPaths: extraModelPaths)
        if !models.contains(where: { $0.path == model.path }) {
            models.append(model)
        }
        selectModel(model)
        showAddModelSheet = false
    }

    // MARK: - Threads & Memory

    func newChat() {
        if isGenerating { stopGeneration() }
        if let first = threads.first, first.messages.isEmpty {
            activeThreadId = first.id
            return
        }
        let thread = ChatThread(title: "New chat", modelId: settings.selectedModelPath)
        threads.insert(thread, at: 0)
        activeThreadId = thread.id
        activeEngineThreadId = nil
        if let eb = engineBox {
            utow_reset(eb.ptr)
            refreshEngineState()
        }
        saveThreads()
    }

    func selectThread(_ id: UUID) {
        guard id != activeThreadId else { return }
        if isGenerating { stopGeneration() }
        activeThreadId = id
    }

    func deleteThread(_ id: UUID) {
        if id == activeThreadId && isGenerating { stopGeneration() }
        threads.removeAll(where: { $0.id == id })
        if threads.isEmpty {
            let fresh = ChatThread(title: "New chat", modelId: settings.selectedModelPath)
            threads = [fresh]
            activeThreadId = fresh.id
        } else if activeThreadId == id {
            activeThreadId = threads[0].id
        }
        if activeEngineThreadId == id {
            activeEngineThreadId = nil
        }
        saveThreads()
    }

    func addMemory(_ raw: String) {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        memories.insert(MemoryFact(text: trimmed), at: 0)
        saveMemories()
        activeEngineThreadId = nil // refresh system context on next turn if new thread
        showToast("Memory saved")
    }

    func toggleMemory(_ id: UUID) {
        guard let idx = memories.firstIndex(where: { $0.id == id }) else { return }
        memories[idx].enabled.toggle()
        saveMemories()
    }

    func deleteMemory(_ id: UUID) {
        memories.removeAll(where: { $0.id == id })
        saveMemories()
    }

    func attachFile() {
        let panel = NSOpenPanel()
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = false
        if panel.runModal() == .OK, let url = panel.url {
            if let content = try? String(contentsOf: url, encoding: .utf8) {
                attachedFileName = url.lastPathComponent
                attachedSnippet = String(content.prefix(12000))
                showToast("Attached \(url.lastPathComponent)")
            } else {
                showToast("Could not read file as UTF-8")
            }
        }
    }

    func clearAttachment() {
        attachedFileName = nil
        attachedSnippet = nil
    }

    func copyTelemetryReport() {
        let mName = activeModel?.name ?? "None"
        let mode = settings.autoTune ? "Auto (T=\(mtpDraftsNow + 1), K=\(prefetchKNow))" : "Manual (T=\(settings.manualDrafts + 1), K=\(settings.manualPrefetchK))"
        let policy = cacheIsLRU ? "LRU" : "LFU"
        let slotDesc = dualArena ? "\(activeSlots) (\(hotSlots)H+\(coldSlots)C)/\(capSlots)" : "\(activeSlots)/\(capSlots)"
        let kvDesc = "\(kvQ8Active ? "Q8" : "BF16") \(String(format: "%.0f MiB", kvResGiB * 1024.0))"
        let fhDesc = draftVocabSize > 0 ? "\(draftVocabSize)" : "full"
        let text = """
        Undertow macOS (\(mName))
        Prefill: \(String(format: "%.1f", prefillTokS)) tok/s | Decode: \(String(format: "%.2f", decodeTokS)) tok/s | \(String(format: "%.2f", tokPerStep)) tok/step | accept=\(String(format: "%.1f%%", mtpAcceptPct)) | cache=\(String(format: "%.1f%%", cacheHitPct)) (\(policy))
        Per-tok ms: io=\(String(format: "%.1f", ioMsPerTok)) | gpu=\(String(format: "%.1f", gpuMsPerTok)) | mtp=\(String(format: "%.1f", mtpMsPerTok))
        RAM: resident=\(String(format: "%.2f", residentGiB)) GiB | footprint=\(String(format: "%.2f", footprintGiB)) GiB | kv=\(kvDesc) | slots=\(slotDesc) (gov shrinks=\(govShrinks) grows=\(govGrows))
        Tuning: \(mode) | FlashHead=\(fhDesc) | PrefixHits=\(prefixCacheHits) | Context: \(contextUsed)/\(contextLimit) | Thermal: \(thermalLabel)
        """
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(text, forType: .string)
        showToast("Stats copied")
    }

    // MARK: - Generation

    func stopGeneration() {
        loopRun?.stop()
        loopRun = nil
        runTask?.cancel()
        runTask = nil
        isGenerating = false
    }

    func regenerateLast() {
        guard !isGenerating, let tIdx = activeThreadIndex else { return }
        guard threads[tIdx].messages.count >= 2,
              threads[tIdx].messages.last?.role == "assistant"
        else { return }
        // Remove last assistant message and re-send the preceding user message cleanly
        threads[tIdx].messages.removeLast()
        guard let lastUser = threads[tIdx].messages.popLast(), lastUser.role == "user" else { return }
        activeEngineThreadId = nil
        composerText = lastUser.text
        sendMessage()
    }

    private func buildSystemContext() -> String {
        var parts: [String] = []
        let custom = settings.systemPrompt.trimmingCharacters(in: .whitespacesAndNewlines)
        if !custom.isEmpty { parts.append(custom) }
        if settings.memoryEnabled {
            let activeMems = memories.filter(\.enabled).map(\.text)
            if !activeMems.isEmpty {
                let joined = activeMems.map { "- \($0)" }.joined(separator: "\n")
                parts.append("Persistent user memory:\n\(joined)")
            }
        }
        return parts.joined(separator: "\n\n")
    }

    func sendMessage() {
        let raw = composerText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !raw.isEmpty || attachedSnippet != nil else { return }
        guard !isGenerating else { return }
        if engineLoaded, let lb = loopBox {
            sendLoopMessage(lb, raw: raw)
            return
        }
        guard engineLoaded, let eb = engineBox, let tb = tokBox else {
            showToast("Load a model first")
            return
        }

        var fullUserText = raw
        if let fname = attachedFileName, let snip = attachedSnippet {
            let fileBlock = "Attached file (\(fname)):\n```\n\(snip)\n```"
            fullUserText = raw.isEmpty ? fileBlock : "\(raw)\n\n\(fileBlock)"
        }
        composerText = ""
        clearAttachment()

        guard let tIdx = activeThreadIndex else { return }
        if threads[tIdx].messages.isEmpty {
            let titleBase = raw.isEmpty ? (attachedFileName ?? "New chat") : raw
            threads[tIdx].title = String(titleBase.prefix(42))
        }

        let userMsg = ChatMessage(role: "user", text: fullUserText)
        let assistantId = UUID()
        let assistantMsg = ChatMessage(id: assistantId, role: "assistant", text: "")
        let priorMessages = threads[tIdx].messages
        threads[tIdx].messages.append(userMsg)
        threads[tIdx].messages.append(assistantMsg)
        threads[tIdx].updatedAt = Date()
        saveThreads()

        let threadId = threads[tIdx].id
        let isSameActiveThread = (activeEngineThreadId == threadId) && !priorMessages.isEmpty
        let pendingTok = pendingFollowupTok
        let systemCtx = buildSystemContext()
        let useThinking = settings.reasoningEnabled
        let useMtp = settings.mtpEnabled && (loadedSig?.mtpEnabled ?? false)
        let maxDrafts: Int32 = settings.autoTune ? 0 : Int32(settings.manualDrafts)
        let prefK: Int32 = settings.autoTune ? -1 : Int32(settings.manualPrefetchK)
        let tailSkipRank: Int32 = settings.turboTailSkip ? 6 : 8
        let maxNew = settings.maxNewTokens

        isGenerating = true
        sparkline = []

        runTask = Task.detached(priority: .userInitiated) {
            utow_set_prefetch_k(eb.ptr, prefK)
            utow_set_tail_skip_rank(eb.ptr, tailSkipRank)

            // Build prompt token IDs
            var promptIds: [Int32] = []
            var idBuf = [Int32](repeating: 0, count: 16384)

            if isSameActiveThread {
                let n = utow_tok_encode_followup(tb.ptr, fullUserText, pendingTok, useThinking ? 1 : 0, &idBuf, Int32(idBuf.count))
                promptIds = Array(idBuf.prefix(Int(n)))
            } else {
                utow_reset(eb.ptr)
                if priorMessages.isEmpty {
                    let n = utow_tok_encode_first_turn(tb.ptr, systemCtx, fullUserText, useThinking ? 1 : 0, &idBuf, Int32(idBuf.count))
                    promptIds = Array(idBuf.prefix(Int(n)))
                } else {
                    // Rebuild multi-turn history cleanly
                    var firstUserDone = false
                    for m in priorMessages {
                        if m.role == "user" {
                            if !firstUserDone {
                                let n = utow_tok_encode_first_turn(tb.ptr, systemCtx, m.text, 0, &idBuf, Int32(idBuf.count))
                                promptIds.append(contentsOf: idBuf.prefix(Int(n)))
                                firstUserDone = true
                            } else {
                                let n = utow_tok_encode_followup(tb.ptr, m.text, 248046, 0, &idBuf, Int32(idBuf.count))
                                promptIds.append(contentsOf: idBuf.prefix(Int(n)))
                            }
                        } else if m.role == "assistant" && firstUserDone {
                            let n = utow_tok_encode_assistant_turn(tb.ptr, m.text, &idBuf, Int32(idBuf.count))
                            promptIds.append(contentsOf: idBuf.prefix(Int(n)))
                        }
                    }
                    let n = utow_tok_encode_followup(tb.ptr, fullUserText, 248046, useThinking ? 1 : 0, &idBuf, Int32(idBuf.count))
                    promptIds.append(contentsOf: idBuf.prefix(Int(n)))
                }
            }

            if promptIds.isEmpty {
                await MainActor.run { self.isGenerating = false }
                return
            }

            var stInit = UtowEngineState()
            utow_get_state(eb.ptr, &stInit)
            let eosId = stInit.eos_id
            let isStop: (Int32) -> Bool = { t in t < 0 || t == 248046 || t == eosId }

            var genIds: [Int32] = []
            var decBuf = [CChar](repeating: 0, count: 131072)
            let decodeAll: ([Int32]) -> (String, String) = { ids in
                guard !ids.isEmpty else { return ("", "") }
                let nb = ids.withUnsafeBufferPointer { ptr in
                    utow_tok_decode(tb.ptr, ptr.baseAddress, Int32(ptr.count), &decBuf, Int32(decBuf.count))
                }
                let rawStr: String = {
                    if nb <= 0 { return "" }
                    let u8 = decBuf.prefix(Int(nb)).map { UInt8(bitPattern: $0) }
                    return String(decoding: u8, as: UTF8.self)
                }()
                if !useThinking {
                    return (rawStr, "")
                }
                if let endRange = rawStr.range(of: "</think>") {
                    let th = String(rawStr[..<endRange.lowerBound]).replacingOccurrences(of: "<think>", with: "").trimmingCharacters(in: .whitespacesAndNewlines)
                    let ans = String(rawStr[endRange.upperBound...]).trimmingCharacters(in: .whitespacesAndNewlines)
                    return (ans, th)
                } else {
                    let th = rawStr.replacingOccurrences(of: "<think>", with: "").trimmingCharacters(in: .whitespacesAndNewlines)
                    return ("", th)
                }
            }

            // 1. Wide Batched Prefill (T<=128 + Prefix State Cache, works with MTP ON or OFF!)
            var drafts: [Int32] = [-1, -1, -1]
            var numDrafts: Int32 = 0
            var prefStats = UtowStepStats()
            let prefStart = CFAbsoluteTimeGetCurrent()
            let prefDrafts: Int32 = useMtp ? maxDrafts : 0
            var curTok: Int32 = promptIds.withUnsafeBufferPointer { ptr in
                utow_prefill_and_draft_n(eb.ptr, ptr.baseAddress, Int32(ptr.count), prefDrafts, &drafts, &numDrafts, &prefStats)
            }
            let prefElapsed = max(0.001, CFAbsoluteTimeGetCurrent() - prefStart)
            let measuredPrefTokS = Double(promptIds.count) / prefElapsed

            if Task.isCancelled || isStop(curTok) {
                await MainActor.run {
                    self.prefillTokS = measuredPrefTokS
                    self.isGenerating = false
                    self.activeEngineThreadId = threadId
                    self.pendingFollowupTok = isStop(curTok) ? 248046 : curTok
                    self.refreshEngineState()
                }
                return
            }

            genIds.append(curTok)
            let (firstAns, firstTh) = decodeAll(genIds)
            var stAfterPref = UtowEngineState()
            utow_get_state(eb.ptr, &stAfterPref)
            await MainActor.run {
                self.prefillTokS = measuredPrefTokS
                self.applyEngineState(stAfterPref)
                self.updateAssistantMessage(threadId: threadId, msgId: assistantId, text: firstAns, thinking: firstTh, stats: nil)
            }

            // 2. Decode loop
            let decodeStart = CFAbsoluteTimeGetCurrent()
            var steps = 0
            var totalDrafted = 0
            var totalAccepted = 0
            var sumIo = 0.0
            var sumGpu = 0.0
            var sumMtp = 0.0
            var sumHits = 0
            var sumTot = 0
            var lastUIUpdate = CFAbsoluteTimeGetCurrent()
            var localSpark: [Double] = []

            while genIds.count < maxNew && !Task.isCancelled {
                var stepStats = UtowStepStats()
                var hitStop = false

                if useMtp && numDrafts > 0 {
                    var outToks: [Int32] = [-1, -1, -1, -1]
                    var nextD: [Int32] = [-1, -1, -1]
                    var nextNd: Int32 = 0
                    var acc: Int32 = 0
                    totalDrafted += Int(numDrafts)
                    let emitted = drafts.withUnsafeBufferPointer { dptr in
                        utow_step_mtp_n(eb.ptr, curTok, dptr.baseAddress, numDrafts, maxDrafts, &outToks, &nextD, &nextNd, &acc, &stepStats)
                    }
                    steps += 1
                    totalAccepted += Int(acc)
                    for k in 0..<Int(emitted) {
                        let tok = outToks[k]
                        if isStop(tok) { hitStop = true; curTok = tok; break }
                        genIds.append(tok)
                        curTok = tok
                        if genIds.count >= maxNew { break }
                    }
                    drafts = nextD
                    numDrafts = nextNd
                } else {
                    let nxt = utow_step(eb.ptr, curTok, 1, &stepStats)
                    steps += 1
                    if isStop(nxt) { hitStop = true; curTok = nxt }
                    else { genIds.append(nxt); curTok = nxt }
                }

                sumIo += stepStats.expert_io_ms
                sumGpu += stepStats.gpu_ms
                sumMtp += stepStats.mtp_ms
                sumHits += Int(stepStats.cache_hits)
                sumTot += Int(stepStats.cache_total)

                let now = CFAbsoluteTimeGetCurrent()
                if hitStop || (now - lastUIUpdate) >= 0.045 || genIds.count <= 4 {
                    lastUIUpdate = now
                    let elapsed = max(0.001, now - decodeStart)
                    let decN = max(1, genIds.count - 1)
                    let tps = Double(decN) / elapsed
                    let tpsStep = steps > 0 ? Double(decN) / Double(steps) : 1.0
                    let accPct = totalDrafted > 0 ? (100.0 * Double(totalAccepted) / Double(totalDrafted)) : 0.0
                    let hitPct = sumTot > 0 ? (100.0 * Double(sumHits) / Double(sumTot)) : 0.0
                    let ioP = sumIo / Double(decN)
                    let gpuP = sumGpu / Double(decN)
                    let mtpP = sumMtp / Double(decN)
                    localSpark.append(tps)
                    if localSpark.count > 28 { localSpark.removeFirst() }

                    var engSt = UtowEngineState()
                    utow_get_state(eb.ptr, &engSt)
                    let (ans, th) = decodeAll(genIds)
                    let sparkSnap = localSpark

                    await MainActor.run {
                        self.decodeTokS = tps
                        self.tokPerStep = tpsStep
                        self.mtpAcceptPct = accPct
                        self.cacheHitPct = hitPct
                        self.ioMsPerTok = ioP
                        self.gpuMsPerTok = gpuP
                        self.mtpMsPerTok = mtpP
                        self.sparkline = sparkSnap
                        self.applyEngineState(engSt)
                        self.updateAssistantMessage(threadId: threadId, msgId: assistantId, text: ans, thinking: th, stats: nil)
                    }
                }

                if hitStop { break }
            }

            let elapsed = max(0.001, CFAbsoluteTimeGetCurrent() - decodeStart)
            let decN = max(1, genIds.count - 1)
            let finalStats = MessageStats(
                tokPerSec: Double(decN) / elapsed,
                tokPerStep: steps > 0 ? Double(decN) / Double(steps) : 1.0,
                elapsedSec: elapsed,
                tokens: genIds.count,
                ioMs: sumIo / Double(decN),
                gpuMs: sumGpu / Double(decN),
                mtpMs: sumMtp / Double(decN)
            )
            let (finalAns, finalTh) = decodeAll(genIds)
            var finalEngSt = UtowEngineState()
            utow_get_state(eb.ptr, &finalEngSt)
            let savedPending: Int32 = isStop(curTok) ? 248046 : curTok

            utow_save_expert_profile(eb.ptr)
            await MainActor.run {
                self.applyEngineState(finalEngSt)
                self.updateAssistantMessage(threadId: threadId, msgId: assistantId, text: finalAns, thinking: finalTh, stats: finalStats)
                if let idx = self.threads.firstIndex(where: { $0.id == threadId }) {
                    self.threads[idx].lastTokS = finalStats.tokPerSec
                    self.threads[idx].updatedAt = Date()
                }
                self.activeEngineThreadId = threadId
                self.pendingFollowupTok = savedPending
                self.isGenerating = false
                self.saveThreads()
            }
        }
    }

    // Loop models: the engine renders the chat template from the turns and reuses the KV of the earlier turns.
    private func sendLoopMessage(_ lb: LoopBox, raw: String) {
        var fullUserText = raw
        if let fname = attachedFileName, let snip = attachedSnippet {
            let fileBlock = "Attached file (\(fname)):\n```\n\(snip)\n```"
            fullUserText = raw.isEmpty ? fileBlock : "\(raw)\n\n\(fileBlock)"
        }
        composerText = ""
        clearAttachment()

        guard let tIdx = activeThreadIndex else { return }
        if threads[tIdx].messages.isEmpty {
            let titleBase = raw.isEmpty ? (attachedFileName ?? "New chat") : raw
            threads[tIdx].title = String(titleBase.prefix(42))
        }
        let prior = threads[tIdx].messages.filter { $0.role == "user" || $0.role == "assistant" }
        let assistantId = UUID()
        threads[tIdx].messages.append(ChatMessage(role: "user", text: fullUserText))
        threads[tIdx].messages.append(ChatMessage(id: assistantId, role: "assistant", text: ""))
        threads[tIdx].updatedAt = Date()
        saveThreads()

        let threadId = threads[tIdx].id
        let systemCtx = buildSystemContext()
        let useThinking = settings.reasoningEnabled
        let maxNew = settings.maxNewTokens
        isGenerating = true
        sparkline = []

        let run = LoopRun { [weak self] bytes, tokens, tps in
            let (ans, th) = LoopRun.split(String(decoding: bytes, as: UTF8.self), thinkingPrompted: useThinking)
            Task { @MainActor in
                guard let self else { return }
                if tps > 0 {
                    self.decodeTokS = tps
                    self.sparkline.append(tps)
                    if self.sparkline.count > 28 { self.sparkline.removeFirst() }
                }
                self.updateAssistantMessage(threadId: threadId, msgId: assistantId, text: ans, thinking: th, stats: nil)
            }
        }
        loopRun = run

        runTask = Task.detached(priority: .userInitiated) {
            func dup(_ s: String) -> UnsafePointer<CChar>? { UnsafePointer(strdup(s)) }
            let roles = prior.map { dup($0.role) }
            let contents = prior.map { dup($0.text) }
            defer { (roles + contents).forEach { free(UnsafeMutablePointer(mutating: $0)) } }
            var st = UtowLoopStats()
            var errBuf = [CChar](repeating: 0, count: 512)
            var t0 = CFAbsoluteTimeGetCurrent()
            let ok = lb.busy.withLock {
                t0 = CFAbsoluteTimeGetCurrent()
                return roles.withUnsafeBufferPointer { rp in
                    contents.withUnsafeBufferPointer { cp in
                        utow_loop_generate(lb.ptr, systemCtx, rp.baseAddress, cp.baseAddress, Int32(prior.count),
                                           fullUserText, useThinking ? 1 : 0, Int32(maxNew), loopTokenCallback,
                                           Unmanaged.passUnretained(run).toOpaque(), &st, &errBuf, Int32(errBuf.count))
                    }
                }
            }
            let elapsed = CFAbsoluteTimeGetCurrent() - t0
            let err = String(decoding: errBuf.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }, as: UTF8.self)
            let (ans, th) = LoopRun.split(String(decoding: run.bytes, as: UTF8.self), thinkingPrompted: useThinking)
            let stats = MessageStats(tokPerSec: st.decode_tok_s, tokPerStep: max(1.0, st.tok_per_step),
                                     elapsedSec: elapsed, tokens: Int(st.generated_tokens), ioMs: 0, gpuMs: 0, mtpMs: 0)
            await MainActor.run {
                if ok == 0 {
                    self.updateAssistantMessage(threadId: threadId, msgId: assistantId, text: err, thinking: "", stats: nil)
                    self.showToast("Generation failed")
                } else {
                    self.updateAssistantMessage(threadId: threadId, msgId: assistantId, text: ans, thinking: th, stats: stats)
                    self.decodeTokS = st.decode_tok_s
                    self.tokPerStep = st.tok_per_step
                    self.mtpAcceptPct = st.accept_rate * 100
                    self.prefillTokS = st.prefill_tok_s
                    self.reusedTokens = Int(st.reused_tokens)
                    self.contextUsed = Int(st.context_tokens)
                    self.contextLimit = Int(st.max_seq)
                    self.footprintGiB = st.peak_footprint_gib
                    if let idx = self.threads.firstIndex(where: { $0.id == threadId }) {
                        self.threads[idx].lastTokS = st.decode_tok_s
                        self.threads[idx].updatedAt = Date()
                    }
                }
                // A stopped run finishing late must not end the run that replaced it.
                if self.loopRun === run || self.loopRun == nil {
                    self.loopRun = nil
                    self.isGenerating = false
                }
                self.saveThreads()
            }
        }
    }

    private func updateAssistantMessage(threadId: UUID, msgId: UUID, text: String, thinking: String, stats: MessageStats?) {
        guard let tIdx = threads.firstIndex(where: { $0.id == threadId }),
              let mIdx = threads[tIdx].messages.firstIndex(where: { $0.id == msgId })
        else { return }
        threads[tIdx].messages[mIdx].text = text
        threads[tIdx].messages[mIdx].thinking = thinking
        if let s = stats {
            threads[tIdx].messages[mIdx].stats = s
        }
    }
}
