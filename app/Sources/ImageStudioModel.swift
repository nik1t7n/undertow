import AppKit
import Foundation
import SwiftUI

enum AppWorkspaceMode: String, Codable, CaseIterable {
    case chat = "Chat"
    case image = "Image"
    case voice = "Voice"

    var symbol: String {
        switch self {
        case .chat: return "bubble.left.and.bubble.right"
        case .image: return "wand.and.stars"
        case .voice: return "waveform"
        }
    }
}

struct RemoteComputeNode: Identifiable, Codable, Equatable {
    var id: String = UUID().uuidString
    var name: String
    var baseURL: String // e.g. "http://100.x.y.z:7842" or "http://mac-studio.local:7842"
    var token: String = ""

    var normalizedURL: String {
        var u = baseURL.trimmingCharacters(in: .whitespacesAndNewlines)
        while u.hasSuffix("/") { u.removeLast() }
        if !u.hasPrefix("http://") && !u.hasPrefix("https://") {
            u = "http://" + u
        }
        return u
    }
}

struct NodeHealthStatus: Equatable {
    var online: Bool = false
    var nodeName: String = ""
    var chip: String = ""
    var ramGiB: Double = 0
    var latencyMs: Int = 0
    var activeJobs: Int = 0
    var error: String? = nil
}

struct ImageBundle: Identifiable, Codable, Equatable {
    var id: String { isRemote ? "remote:\(path)" : path }
    var name: String
    var path: String // local canonical path OR remote model_id
    var diskGiB: Double
    var ditLayers: Int
    var textLayers: Int
    var isRemote: Bool = false

    var specLine: String {
        String(format: "%.1f GB NVMe · %dL DiT", diskGiB, ditLayers)
    }
}

struct ImageGenTelemetry: Codable, Equatable {
    var totalSec: Double = 0
    var textSec: Double = 0
    var refSec: Double = 0
    var ditSec: Double = 0
    var vaeSec: Double = 0
    var msPerLayer: Double = 0
    var peakFootprintGiB: Double = 0
    var swapouts: Int = 0
    var thermal: String = "nominal"
    var nodeLabel: String = "Local"
}

struct ImageGenerationRecord: Identifiable, Codable, Equatable {
    var id: UUID = UUID()
    var threadId: UUID? = nil // Groups original + edits into one sidebar thread
    var prompt: String
    var imagePath: String
    var refImagePath: String? = nil
    var width: Int
    var height: Int
    var steps: Int
    var seed: UInt64
    var freezeCondPeriod: Int
    var bundleName: String
    var stats: ImageGenTelemetry
    var createdAt: Date = Date()

    var effectiveThreadId: UUID { threadId ?? id }
    var isEdit: Bool { refImagePath != nil }
}

struct ImageProjectThread: Identifiable, Equatable {
    var id: UUID
    var versions: [ImageGenerationRecord] // oldest -> newest (V1, V2, V3...)
    var latest: ImageGenerationRecord { versions.last! }
    var title: String { versions.first?.prompt ?? latest.prompt }
    var updatedAt: Date { latest.createdAt }
}

struct ImageStudioSettings: Codable, Equatable {
    var selectedNodeId: String = "" // "" = Local Apple Silicon, otherwise RemoteComputeNode.id
    var remoteNodes: [RemoteComputeNode] = []
    var selectedBundlePath: String = ""
    var extraBundlePaths: [String] = []
    var width: Int = 512
    var height: Int = 512
    var steps: Int = 8
    var randomSeed: Bool = true
    var seed: UInt64 = 42
    var freezeCondPeriod: Int = 4
    var livePreviewEnabled: Bool = true

    init() {}

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        selectedNodeId = try c.decodeIfPresent(String.self, forKey: .selectedNodeId) ?? ""
        remoteNodes = try c.decodeIfPresent([RemoteComputeNode].self, forKey: .remoteNodes) ?? []
        selectedBundlePath = try c.decodeIfPresent(String.self, forKey: .selectedBundlePath) ?? ""
        extraBundlePaths = try c.decodeIfPresent([String].self, forKey: .extraBundlePaths) ?? []
        width = try c.decodeIfPresent(Int.self, forKey: .width) ?? 512
        height = try c.decodeIfPresent(Int.self, forKey: .height) ?? 512
        steps = try c.decodeIfPresent(Int.self, forKey: .steps) ?? 8
        randomSeed = try c.decodeIfPresent(Bool.self, forKey: .randomSeed) ?? true
        seed = try c.decodeIfPresent(UInt64.self, forKey: .seed) ?? 42
        freezeCondPeriod = try c.decodeIfPresent(Int.self, forKey: .freezeCondPeriod) ?? 4
        livePreviewEnabled = try c.decodeIfPresent(Bool.self, forKey: .livePreviewEnabled) ?? true
    }
}

struct ImageSizePreset: Identifiable, Equatable {
    let id: String
    let label: String
    let width: Int
    let height: Int
    let badge: String

    static let all: [ImageSizePreset] = [
        ImageSizePreset(id: "512", label: "512 × 512", width: 512, height: 512, badge: "1:1"),
        ImageSizePreset(id: "768", label: "768 × 768", width: 768, height: 768, badge: "1:1"),
        ImageSizePreset(id: "1024", label: "1024 × 1024", width: 1024, height: 1024, badge: "1K"),
        ImageSizePreset(id: "1024x768", label: "1024 × 768", width: 1024, height: 768, badge: "4:3"),
        ImageSizePreset(id: "768x1024", label: "768 × 1024", width: 768, height: 1024, badge: "3:4"),
    ]
}

@MainActor
final class ImageStudioViewModel: ObservableObject {
    @Published var settings: ImageStudioSettings
    @Published var bundles: [ImageBundle] = []
    @Published var nodeHealth: [String: NodeHealthStatus] = [:]
    @Published var history: [ImageGenerationRecord] = []
    @Published var selectedRecordId: UUID? = nil
    @Published var imageRefreshToken: UUID = UUID() // bumped when lossless PNG replaces fast JPEG

    @Published var promptText: String = ""
    @Published var refImagePath: String? = nil
    @Published var searchQuery: String = ""
    @Published var showAddNodeSheet: Bool = false

    // Interactive Region Selection & Apple Vision Masking
    @Published var isBrushMode: Bool = false
    @Published var isEraser: Bool = false
    @Published var brushRadius: CGFloat = 0.055
    @Published var maskStrokes: [MaskStroke] = []
    @Published var maskBaseCG: CGImage? = nil
    @Published var maskBasePreview: NSImage? = nil
    @Published var invertBaseMask: Bool = false
    @Published var isSegmenting: Bool = false
    @Published var maskKindLabel: String = "" // "", "Background", "Subject", "Selected area"

    var hasMask: Bool {
        maskBaseCG != nil || !maskStrokes.isEmpty
    }

    /// The image currently on stage for viewing or editing
    var activeCanvasImagePath: String? {
        if let ref = refImagePath, FileManager.default.fileExists(atPath: ref) {
            return ref
        }
        if let rec = selectedRecord, FileManager.default.fileExists(atPath: rec.imagePath) {
            return rec.imagePath
        }
        return nil
    }

    // Live generation state
    @Published var isGenerating: Bool = false
    @Published var currentPhase: String = "idle" // idle, text, ref, dit, vae
    @Published var currentStep: Int = 0
    @Published var totalSteps: Int = 8
    @Published var liveMsPerLayer: Double = 0
    @Published var liveFootprintGiB: Double = 0
    @Published var liveThermal: String = "nominal"
    @Published var liveCondCached: Bool = false
    @Published var livePreviewImage: NSImage? = nil
    @Published var errorMessage: String? = nil
    @Published var statusToast: String? = nil

    private var activeProcess: Process? = nil
    private var activeRemoteTask: Task<Void, Never>? = nil
    private var activeRemoteJobId: String? = nil
    private var activeRemoteNode: RemoteComputeNode? = nil
    private var toastTask: Task<Void, Never>? = nil

    var activeNode: RemoteComputeNode? {
        guard !settings.selectedNodeId.isEmpty else { return nil }
        return settings.remoteNodes.first(where: { $0.id == settings.selectedNodeId })
    }

    var activeNodeHealth: NodeHealthStatus? {
        guard let n = activeNode else { return nil }
        return nodeHealth[n.id]
    }

    var activeNodeDisplayName: String {
        if let n = activeNode {
            let h = nodeHealth[n.id]
            return n.name.isEmpty ? (h?.nodeName.isEmpty == false ? h!.nodeName : n.baseURL) : n.name
        }
        return "Local"
    }

    var activeBundle: ImageBundle? {
        bundles.first(where: { $0.path == settings.selectedBundlePath }) ?? bundles.first
    }

    var selectedRecord: ImageGenerationRecord? {
        guard let id = selectedRecordId else { return nil }
        return history.first(where: { $0.id == id })
    }

    /// Groups records into project threads (V1, V2, V3...), sorted newest activity first
    var projectThreads: [ImageProjectThread] {
        var map: [UUID: [ImageGenerationRecord]] = [:]
        for rec in history {
            map[rec.effectiveThreadId, default: []].append(rec)
        }
        return map.map { tid, recs in
            let ordered = recs.sorted { $0.createdAt < $1.createdAt }
            return ImageProjectThread(id: tid, versions: ordered)
        }.sorted { $0.updatedAt > $1.updatedAt }
    }

    var activeThread: ImageProjectThread? {
        guard let sel = selectedRecord else { return nil }
        return projectThreads.first(where: { $0.id == sel.effectiveThreadId })
    }

    func deleteThread(_ threadId: UUID) {
        let toDelete = history.filter { $0.effectiveThreadId == threadId }
        for r in toDelete {
            try? FileManager.default.removeItem(atPath: r.imagePath)
        }
        history.removeAll { $0.effectiveThreadId == threadId }
        if let sel = selectedRecordId, toDelete.contains(where: { $0.id == sel }) {
            selectedRecordId = nil
            refImagePath = nil
            clearMask()
        }
        saveHistory()
    }

    static var rendersDir: URL {
        let dir = PersistenceStore.baseDir.appendingPathComponent("ImageStudio", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    init() {
        let saved = PersistenceStore.load("image_studio_settings.json", fallback: ImageStudioSettings())
        let savedHist = PersistenceStore.load("image_studio_history.json", fallback: [ImageGenerationRecord]())
        let localFound = Self.discoverLocalBundles(extraPaths: saved.extraBundlePaths)

        var s = saved
        if s.selectedNodeId.isEmpty {
            if s.selectedBundlePath.isEmpty || !localFound.contains(where: { $0.path == s.selectedBundlePath }) {
                s.selectedBundlePath = localFound.first?.path ?? ""
            }
        }

        self.settings = s
        self.bundles = s.selectedNodeId.isEmpty ? localFound : []
        self.history = savedHist.filter { FileManager.default.fileExists(atPath: $0.imagePath) }
        self.selectedRecordId = self.history.first?.id

        // Probe remote nodes asynchronously on startup
        if !s.remoteNodes.isEmpty {
            Task { [weak self] in
                await self?.refreshAllNodesHealth()
                await self?.refreshBundlesAsync()
            }
        }
    }

    func saveSettings() {
        PersistenceStore.save(settings, to: "image_studio_settings.json")
    }

    func saveHistory() {
        PersistenceStore.save(history, to: "image_studio_history.json")
    }

    func showToast(_ text: String) {
        toastTask?.cancel()
        withAnimation(.spring(response: 0.28, dampingFraction: 0.88)) {
            statusToast = text
        }
        toastTask = Task {
            try? await Task.sleep(nanoseconds: 2_200_000_000)
            if !Task.isCancelled {
                withAnimation(.easeOut(duration: 0.2)) { statusToast = nil }
            }
        }
    }

    // MARK: - Compute Node Management

    func selectLocalNode() {
        settings.selectedNodeId = ""
        errorMessage = nil
        saveSettings()
        refreshBundles()
        showToast("Switched to Local Apple Silicon")
    }

    func selectRemoteNode(_ node: RemoteComputeNode) {
        settings.selectedNodeId = node.id
        errorMessage = nil
        saveSettings()
        Task {
            await probeNodeHealth(node)
            await refreshBundlesAsync()
        }
        showToast("Connected to \(node.name.isEmpty ? node.baseURL : node.name)")
    }

    func addRemoteNode(name: String, baseURL: String, token: String) {
        let trimmedURL = baseURL.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmedURL.isEmpty else { return }
        let cleanName = name.trimmingCharacters(in: .whitespacesAndNewlines)
        let node = RemoteComputeNode(
            name: cleanName.isEmpty ? trimmedURL : cleanName,
            baseURL: trimmedURL,
            token: token.trimmingCharacters(in: .whitespacesAndNewlines)
        )
        settings.remoteNodes.append(node)
        settings.selectedNodeId = node.id
        saveSettings()
        Task {
            await probeNodeHealth(node)
            await refreshBundlesAsync()
        }
        showToast("Added node \(node.name)")
    }

    func removeRemoteNode(_ node: RemoteComputeNode) {
        settings.remoteNodes.removeAll { $0.id == node.id }
        nodeHealth.removeValue(forKey: node.id)
        if settings.selectedNodeId == node.id {
            settings.selectedNodeId = ""
            refreshBundles()
        }
        saveSettings()
    }

    func refreshBundles() {
        if activeNode != nil {
            Task {
                await refreshAllNodesHealth()
                await refreshBundlesAsync()
            }
            return
        }
        bundles = Self.discoverLocalBundles(extraPaths: settings.extraBundlePaths)
        if settings.selectedBundlePath.isEmpty || !bundles.contains(where: { $0.path == settings.selectedBundlePath }) {
            settings.selectedBundlePath = bundles.first?.path ?? ""
            saveSettings()
        }
    }

    func refreshAllNodesHealth() async {
        for n in settings.remoteNodes {
            await probeNodeHealth(n)
        }
    }

    func probeNodeHealth(_ node: RemoteComputeNode) async {
        let result = await Self.fetchHealth(baseURL: node.normalizedURL, token: node.token)
        nodeHealth[node.id] = result
        // Adopt server's friendly name if user left default URL as name
        if result.online, !result.nodeName.isEmpty,
           let idx = settings.remoteNodes.firstIndex(where: { $0.id == node.id }),
           settings.remoteNodes[idx].name == settings.remoteNodes[idx].baseURL {
            settings.remoteNodes[idx].name = result.nodeName
            saveSettings()
        }
    }

    func refreshBundlesAsync() async {
        guard let node = activeNode else {
            refreshBundles()
            return
        }
        let (remoteBundles, err) = await Self.fetchRemoteModels(baseURL: node.normalizedURL, token: node.token)
        bundles = remoteBundles
        if let err, remoteBundles.isEmpty {
            errorMessage = "Could not load models from \(activeNodeDisplayName): \(err)"
        } else {
            errorMessage = nil
        }
        if settings.selectedBundlePath.isEmpty || !bundles.contains(where: { $0.path == settings.selectedBundlePath }) {
            settings.selectedBundlePath = bundles.first?.path ?? ""
            saveSettings()
        }
    }

    static func testNodeConnection(baseURL: String, token: String) async -> NodeHealthStatus {
        let tmp = RemoteComputeNode(name: "", baseURL: baseURL, token: token)
        return await fetchHealth(baseURL: tmp.normalizedURL, token: tmp.token)
    }

    private static func makeRequest(url: URL, method: String = "GET", token: String, timeout: TimeInterval = 5) -> URLRequest {
        var req = URLRequest(url: url, timeoutInterval: timeout)
        req.httpMethod = method
        if !token.isEmpty {
            req.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
        }
        return req
    }

    private static func fetchHealth(baseURL: String, token: String) async -> NodeHealthStatus {
        guard let url = URL(string: "\(baseURL)/v1/health") else {
            return NodeHealthStatus(online: false, error: "Invalid URL")
        }
        let t0 = CFAbsoluteTimeGetCurrent()
        let req = makeRequest(url: url, token: token, timeout: 4.0)
        do {
            let (data, resp) = try await URLSession.shared.data(for: req)
            let ms = Int(((CFAbsoluteTimeGetCurrent() - t0) * 1000.0).rounded())
            guard let http = resp as? HTTPURLResponse, http.statusCode == 200 else {
                let code = (resp as? HTTPURLResponse)?.statusCode ?? 0
                return NodeHealthStatus(online: false, error: "HTTP \(code)")
            }
            if let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
                return NodeHealthStatus(
                    online: true,
                    nodeName: (obj["node_name"] as? String) ?? "",
                    chip: (obj["chip"] as? String) ?? "Apple Silicon",
                    ramGiB: (obj["ram_gib"] as? NSNumber)?.doubleValue ?? 0,
                    latencyMs: ms,
                    activeJobs: (obj["active_jobs"] as? NSNumber)?.intValue ?? 0,
                    error: nil
                )
            }
            return NodeHealthStatus(online: true, latencyMs: ms)
        } catch {
            return NodeHealthStatus(online: false, error: error.localizedDescription)
        }
    }

    private static func fetchRemoteModels(baseURL: String, token: String) async -> ([ImageBundle], String?) {
        guard let url = URL(string: "\(baseURL)/v1/models") else { return ([], "Invalid URL") }
        let req = makeRequest(url: url, token: token, timeout: 6.0)
        do {
            let (data, resp) = try await URLSession.shared.data(for: req)
            guard let http = resp as? HTTPURLResponse else { return ([], "Invalid response") }
            guard http.statusCode == 200 else { return ([], "HTTP \(http.statusCode)") }
            guard let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                  let arr = obj["models"] as? [[String: Any]]
            else { return ([], "Bad JSON") }
            let list = arr.compactMap { m -> ImageBundle? in
                guard let id = m["id"] as? String, let name = m["name"] as? String else { return nil }
                return ImageBundle(
                    name: name,
                    path: id,
                    diskGiB: (m["disk_gib"] as? NSNumber)?.doubleValue ?? 0,
                    ditLayers: (m["dit_layers"] as? NSNumber)?.intValue ?? 34,
                    textLayers: (m["text_layers"] as? NSNumber)?.intValue ?? 36,
                    isRemote: true
                )
            }
            return (list, nil)
        } catch {
            return ([], error.localizedDescription)
        }
    }

    // MARK: - Local Bundle & File Actions

    func addBundleViaPanel() {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.allowsMultipleSelection = false
        panel.prompt = "Add .udit Bundle"
        panel.message = "Select a folder containing an Undertow-DiT bundle (manifest.json + dit_layers.bin)."
        if panel.runModal() == .OK, let url = panel.url {
            let p = url.standardizedFileURL.path
            if Self.inspectLocalBundle(at: url) == nil {
                errorMessage = "Folder does not look like a complete .udit bundle (needs manifest.json, dit_layers.bin, text_layers.bin, vae.bin)."
                return
            }
            errorMessage = nil
            if !settings.extraBundlePaths.contains(p) {
                settings.extraBundlePaths.append(p)
            }
            settings.selectedNodeId = ""
            settings.selectedBundlePath = p
            refreshBundles()
            saveSettings()
            showToast("Added \(url.lastPathComponent)")
        }
    }

    func pickReferenceImage() {
        let panel = NSOpenPanel()
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = false
        panel.allowedContentTypes = [.png, .jpeg, .tiff, .heic, .webP]
        panel.prompt = "Open Photo to Edit"
        if panel.runModal() == .OK, let url = panel.url {
            loadPhotoForEditing(url.path)
        }
    }

    func loadPhotoForEditing(_ path: String) {
        refImagePath = path
        selectedRecordId = nil
        clearMask()
        showToast("Photo ready to edit")
    }

    func useRecordAsReference(_ rec: ImageGenerationRecord) {
        refImagePath = rec.imagePath
        clearMask()
        showToast("Ready to edit")
    }

    func clearReference() {
        refImagePath = nil
        clearMask()
    }

    func clearMask() {
        maskStrokes = []
        maskBaseCG = nil
        maskBasePreview = nil
        invertBaseMask = false
        maskKindLabel = ""
        isBrushMode = false
        isEraser = false
    }

    func undoMaskStroke() {
        if !maskStrokes.isEmpty {
            maskStrokes.removeLast()
            if !hasMask { maskKindLabel = "" }
        } else if maskBaseCG != nil {
            maskBaseCG = nil
            maskBasePreview = nil
            maskKindLabel = ""
        }
    }

    func invertMaskSelection() {
        guard let base = maskBaseCG else { return }
        invertBaseMask.toggle()
        maskBasePreview = VisionMaskEngine.makeTintedMaskPreview(baseMask: base, invertBase: invertBaseMask)
        maskKindLabel = invertBaseMask ? "Background" : "Subject"
    }

    @discardableResult
    func ensureEditSourceFromStage() -> String? {
        if let ref = refImagePath, FileManager.default.fileExists(atPath: ref) { return ref }
        if let rec = selectedRecord, FileManager.default.fileExists(atPath: rec.imagePath) {
            refImagePath = rec.imagePath
            return rec.imagePath
        }
        return nil
    }

    func runAutoMask(selectBackground: Bool) {
        guard let src = ensureEditSourceFromStage() else {
            showToast("Generate or drop a photo first")
            return
        }
        isSegmenting = true
        let finish: @Sendable (CGImage?, NSImage?) -> Void = { [weak self] cg, preview in
            Task { @MainActor [weak self] in
                guard let self else { return }
                self.isSegmenting = false
                if let cg {
                    self.maskBaseCG = cg
                    self.invertBaseMask = selectBackground
                    self.maskBasePreview = preview
                    self.maskStrokes = []
                    self.maskKindLabel = selectBackground ? "Background" : "Subject"
                    self.isBrushMode = true
                    self.showToast(selectBackground ? "Background selected - describe the new background" : "Subject selected - describe what to change")
                } else {
                    self.showToast("Could not detect subject - use Brush to highlight")
                    self.isBrushMode = true
                }
            }
        }
        Task.detached(priority: .userInitiated) {
            let cg = VisionMaskEngine.generateForegroundMask(imagePath: src)
            let preview = cg.flatMap { VisionMaskEngine.makeTintedMaskPreview(baseMask: $0, invertBase: selectBackground) }
            finish(cg, preview)
        }
    }

    func removeBackgroundCutout() {
        guard let src = ensureEditSourceFromStage() else {
            showToast("Generate or drop a photo first")
            return
        }
        isSegmenting = true
        let recId = UUID()
        let parentThreadId = selectedRecord?.effectiveThreadId ?? recId
        let outPath = Self.rendersDir.appendingPathComponent("\(recId.uuidString).png").path
        let basePrompt = selectedRecord?.prompt ?? URL(fileURLWithPath: src).deletingPathExtension().lastPathComponent
        let w = settings.width
        let h = settings.height
        let finish: @Sendable (Bool, Double) -> Void = { [weak self] ok, dt in
            Task { @MainActor [weak self] in
                guard let self else { return }
                self.isSegmenting = false
                if ok {
                    let rec = ImageGenerationRecord(
                        id: recId,
                        threadId: parentThreadId,
                        prompt: "Transparent cutout - \(basePrompt)",
                        imagePath: outPath,
                        refImagePath: src,
                        width: w,
                        height: h,
                        steps: 1,
                        seed: 0,
                        freezeCondPeriod: 0,
                        bundleName: "Apple Vision ANE",
                        stats: ImageGenTelemetry(totalSec: dt, nodeLabel: "This Mac (ANE)")
                    )
                    self.history.insert(rec, at: 0)
                    self.selectedRecordId = rec.id
                    self.refImagePath = nil
                    self.clearMask()
                    self.saveHistory()
                    self.showToast(String(format: "Transparent PNG ready (%.2fs)", dt))
                } else {
                    self.showToast("Could not separate subject from background")
                }
            }
        }
        Task.detached(priority: .userInitiated) {
            let t0 = CFAbsoluteTimeGetCurrent()
            let ok = VisionMaskEngine.removeBackgroundToTransparentPNG(imagePath: src, outPath: outPath)
            finish(ok, CFAbsoluteTimeGetCurrent() - t0)
        }
    }

    func deleteRecord(_ id: UUID) {
        if let idx = history.firstIndex(where: { $0.id == id }) {
            let path = history[idx].imagePath
            history.remove(at: idx)
            try? FileManager.default.removeItem(atPath: path)
            if selectedRecordId == id {
                selectedRecordId = history.first?.id
            }
            saveHistory()
        }
    }

    func copyImage(_ rec: ImageGenerationRecord) {
        guard let img = NSImage(contentsOfFile: rec.imagePath) else { return }
        let pb = NSPasteboard.general
        pb.clearContents()
        pb.writeObjects([img])
        showToast("Copied PNG to clipboard")
    }

    func exportImage(_ rec: ImageGenerationRecord, format: ImageExportFormat = .png) {
        let panel = NSSavePanel()
        panel.allowedContentTypes = [format.utType]
        panel.nameFieldStringValue = "undertow-\(rec.width)x\(rec.height)-\(rec.seed).\(format.fileExtension)"
        if panel.runModal() == .OK, let dst = panel.url {
            if VisionMaskEngine.exportImageFile(from: rec.imagePath, to: dst, format: format) {
                showToast("Saved \(dst.lastPathComponent)")
            } else {
                errorMessage = "Could not export image as \(format.rawValue)."
            }
        }
    }

    func revealInFinder(_ rec: ImageGenerationRecord) {
        NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: rec.imagePath)])
    }

    func newCanvas() {
        selectedRecordId = nil
        refImagePath = nil
        clearMask()
        promptText = ""
        livePreviewImage = nil
        errorMessage = nil
    }

    func stopGeneration() {
        activeProcess?.terminate()
        activeProcess = nil
        activeRemoteTask?.cancel()
        activeRemoteTask = nil

        if let jid = activeRemoteJobId, let node = activeRemoteNode {
            let base = node.normalizedURL
            let tok = node.token
            Task.detached {
                if let url = URL(string: "\(base)/v1/jobs/\(jid)/cancel") {
                    var req = URLRequest(url: url, timeoutInterval: 3.0)
                    req.httpMethod = "POST"
                    if !tok.isEmpty { req.setValue("Bearer \(tok)", forHTTPHeaderField: "Authorization") }
                    _ = try? await URLSession.shared.data(for: req)
                }
            }
        }
        activeRemoteJobId = nil
        activeRemoteNode = nil
        isGenerating = false
        currentPhase = "idle"
        showToast("Stopped")
    }

    // MARK: - Unified Generate Entry Point (Local or Remote)

    func generate() {
        let prompt = promptText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !prompt.isEmpty, !isGenerating else { return }
        if let node = activeNode {
            generateRemote(node: node, prompt: prompt)
        } else {
            generateLocal(prompt: prompt)
        }
    }

    // MARK: - Remote HTTP/SSE Streaming Generation

    nonisolated private static func prepareCompressedRefBase64(path: String, maxDim: Int) -> String? {
        guard let img = NSImage(contentsOfFile: path),
              let cg = img.cgImage(forProposedRect: nil, context: nil, hints: nil)
        else { return nil }
        let srcW = cg.width, srcH = cg.height
        let scale = min(1.0, Double(maxDim) / Double(max(1, max(srcW, srcH))))
        let dstW = max(32, Int((Double(srcW) * scale).rounded()))
        let dstH = max(32, Int((Double(srcH) * scale).rounded()))
        guard let rep = NSBitmapImageRep(
            bitmapDataPlanes: nil, pixelsWide: dstW, pixelsHigh: dstH,
            bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false,
            colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0
        ) else { return nil }
        NSGraphicsContext.saveGraphicsState()
        NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: rep)
        NSGraphicsContext.current?.imageInterpolation = .high
        NSImage(cgImage: cg, size: NSSize(width: dstW, height: dstH))
            .draw(in: NSRect(x: 0, y: 0, width: dstW, height: dstH))
        NSGraphicsContext.restoreGraphicsState()
        guard let jpg = rep.representation(using: .jpeg, properties: [.compressionFactor: 0.92]) else { return nil }
        return jpg.base64EncodedString()
    }

    private func generateRemote(node: RemoteComputeNode, prompt: String) {
        guard let bundle = activeBundle else {
            errorMessage = "No .udit bundle found on \(activeNodeDisplayName). Click Refresh to rescan."
            return
        }

        let useSeed: UInt64 = settings.randomSeed ? UInt64.random(in: 1...999_999) : settings.seed
        if settings.randomSeed {
            settings.seed = useSeed
            saveSettings()
        }

        let recId = UUID()
        let inheritedThreadId: UUID = (refImagePath != nil) ? (selectedRecord?.effectiveThreadId ?? recId) : recId
        let outPath = Self.rendersDir.appendingPathComponent("\(recId.uuidString).png").path
        let capturedRef = refImagePath
        let width = settings.width
        let height = settings.height
        let steps = settings.steps
        let freezePeriod = (capturedRef != nil) ? settings.freezeCondPeriod : 0
        let livePrev = settings.livePreviewEnabled
        let baseURL = node.normalizedURL
        let token = node.token
        let nodeLabel = activeNodeDisplayName
        let bundleId = bundle.path
        let bundleName = bundle.name
        let maskPngData: Data? = (capturedRef != nil && hasMask)
            ? VisionMaskEngine.renderCompositeMaskPNG(
                baseMask: maskBaseCG, invertBase: invertBaseMask,
                strokes: maskStrokes, width: width, height: height
            )
            : nil

        errorMessage = nil
        isGenerating = true
        currentPhase = "text"
        currentStep = 0
        totalSteps = steps
        liveMsPerLayer = 0
        liveFootprintGiB = 0
        liveCondCached = false
        livePreviewImage = nil
        selectedRecordId = nil
        activeRemoteNode = node
        activeRemoteJobId = nil

        let onJobId: @Sendable (String) -> Void = { [weak self] jid in
            Task { @MainActor [weak self] in self?.activeRemoteJobId = jid }
        }
        let onProgress: @Sendable (String, Int, Int, Double, Double, String, Bool, Data?) -> Void = {
            [weak self] phase, step, tot, msL, fp, therm, cached, prevData in
            Task { @MainActor [weak self] in
                guard let self else { return }
                self.currentPhase = phase
                if phase == "dit" {
                    self.currentStep = step
                    self.totalSteps = tot
                    self.liveMsPerLayer = msL
                    self.liveFootprintGiB = fp
                    self.liveThermal = therm
                    self.liveCondCached = cached
                    if let d = prevData, let img = NSImage(data: d) {
                        self.livePreviewImage = img
                    }
                } else if phase == "vae", fp > 0 {
                    self.liveFootprintGiB = fp
                }
            }
        }
        let onDone: @Sendable (ImageGenTelemetry, Data?, String?) -> Void = { [weak self] stats, fastImgData, pngURLPath in
            Task { @MainActor [weak self] in
                guard let self else { return }
                self.activeRemoteTask = nil
                self.activeRemoteJobId = nil
                self.activeRemoteNode = nil
                self.isGenerating = false
                self.currentPhase = "idle"

                if let d = fastImgData {
                    try? d.write(to: URL(fileURLWithPath: outPath), options: .atomic)
                }
                let rec = ImageGenerationRecord(
                    id: recId,
                    threadId: inheritedThreadId,
                    prompt: prompt,
                    imagePath: outPath,
                    refImagePath: capturedRef,
                    width: width,
                    height: height,
                    steps: steps,
                    seed: useSeed,
                    freezeCondPeriod: freezePeriod,
                    bundleName: bundleName,
                    stats: stats
                )
                self.history.insert(rec, at: 0)
                self.selectedRecordId = rec.id
                self.refImagePath = nil
                self.clearMask()
                self.livePreviewImage = nil
                self.imageRefreshToken = UUID()
                self.saveHistory()

                // Adaptive Stage 2: silently upgrade saved file to full lossless PNG in background
                if let pPath = pngURLPath, let fullURL = URL(string: "\(baseURL)\(pPath)") {
                    let req = Self.makeRequest(url: fullURL, token: token, timeout: 60.0)
                    let bump: @Sendable () -> Void = { [weak self] in
                        Task { @MainActor [weak self] in self?.imageRefreshToken = UUID() }
                    }
                    Task.detached {
                        if let (pngData, resp) = try? await URLSession.shared.data(for: req),
                           let http = resp as? HTTPURLResponse, http.statusCode == 200, !pngData.isEmpty {
                            try? pngData.write(to: URL(fileURLWithPath: outPath), options: .atomic)
                            bump()
                        }
                    }
                }
            }
        }
        let onError: @Sendable (String) -> Void = { [weak self] msg in
            Task { @MainActor [weak self] in
                guard let self else { return }
                self.activeRemoteTask = nil
                self.activeRemoteJobId = nil
                self.activeRemoteNode = nil
                self.isGenerating = false
                self.currentPhase = "idle"
                if !msg.isEmpty { self.errorMessage = msg }
            }
        }

        let task = Task.detached(priority: .userInitiated) {
            guard let url = URL(string: "\(baseURL)/v1/image/generate") else {
                onError("Invalid node URL")
                return
            }
            var body: [String: Any] = [
                "model_id": bundleId,
                "prompt": prompt,
                "width": width,
                "height": height,
                "steps": steps,
                "seed": useSeed,
                "freeze_cond": freezePeriod,
                "live_preview": livePrev,
            ]
            if let ref = capturedRef, !ref.isEmpty {
                if let b64 = Self.prepareCompressedRefBase64(path: ref, maxDim: max(width, height)) {
                    body["ref_image_b64"] = b64
                }
            }
            if let md = maskPngData {
                body["mask_image_b64"] = md.base64EncodedString()
            }
            guard let jsonData = try? JSONSerialization.data(withJSONObject: body) else {
                onError("Failed to encode request")
                return
            }

            var req = URLRequest(url: url, timeoutInterval: 600.0)
            req.httpMethod = "POST"
            req.setValue("application/json", forHTTPHeaderField: "Content-Type")
            req.setValue("text/event-stream", forHTTPHeaderField: "Accept")
            if !token.isEmpty {
                req.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
            }
            req.httpBody = jsonData

            let cfg = URLSessionConfiguration.ephemeral
            cfg.timeoutIntervalForRequest = 600
            cfg.timeoutIntervalForResource = 600
            let session = URLSession(configuration: cfg)
            defer { session.finishTasksAndInvalidate() }

            do {
                let (bytes, resp) = try await session.bytes(for: req)
                guard let http = resp as? HTTPURLResponse else {
                    onError("Invalid server response")
                    return
                }
                if http.statusCode != 200 {
                    var errBody = ""
                    for try await line in bytes.lines { errBody += line }
                    onError("Remote HTTP \(http.statusCode): \(errBody)")
                    return
                }

                var currentEvent = ""
                var receivedDone = false
                for try await rawLine in bytes.lines {
                    if Task.isCancelled { return }
                    if rawLine.hasPrefix("event:") {
                        currentEvent = rawLine.dropFirst(6).trimmingCharacters(in: .whitespaces)
                    } else if rawLine.hasPrefix("data:") {
                        let jsonStr = rawLine.dropFirst(5).trimmingCharacters(in: .whitespaces)
                        guard let jd = jsonStr.data(using: .utf8),
                              let obj = try? JSONSerialization.jsonObject(with: jd) as? [String: Any]
                        else { continue }

                        switch currentEvent {
                        case "job":
                            if let jid = obj["job_id"] as? String { onJobId(jid) }
                        case "phase":
                            let ph = (obj["phase"] as? String) ?? "text"
                            let fp = (obj["fp_gib"] as? NSNumber)?.doubleValue ?? 0
                            onProgress(ph, 0, steps, 0, fp, "nominal", false, nil)
                        case "step":
                            let step = (obj["step"] as? NSNumber)?.intValue ?? 0
                            let tot = (obj["total_steps"] as? NSNumber)?.intValue ?? steps
                            let msL = (obj["ms_per_layer"] as? NSNumber)?.doubleValue ?? 0
                            let fp = (obj["fp_gib"] as? NSNumber)?.doubleValue ?? 0
                            let therm = (obj["thermal"] as? String) ?? "nominal"
                            let cached = (obj["cond_cached"] as? Bool) ?? false
                            let prevData = (obj["preview_b64"] as? String).flatMap { Data(base64Encoded: $0) }
                            onProgress("dit", step, tot, msL, fp, therm, cached, prevData)
                        case "done":
                            receivedDone = true
                            let stats = ImageGenTelemetry(
                                totalSec: (obj["total_sec"] as? NSNumber)?.doubleValue ?? 0,
                                textSec: (obj["text_sec"] as? NSNumber)?.doubleValue ?? 0,
                                refSec: (obj["ref_sec"] as? NSNumber)?.doubleValue ?? 0,
                                ditSec: (obj["dit_sec"] as? NSNumber)?.doubleValue ?? 0,
                                vaeSec: (obj["vae_sec"] as? NSNumber)?.doubleValue ?? 0,
                                msPerLayer: (obj["ms_per_layer"] as? NSNumber)?.doubleValue ?? 0,
                                peakFootprintGiB: (obj["peak_fp_gib"] as? NSNumber)?.doubleValue ?? 0,
                                swapouts: (obj["swapouts"] as? NSNumber)?.intValue ?? 0,
                                thermal: (obj["thermal"] as? String) ?? "nominal",
                                nodeLabel: nodeLabel
                            )
                            let fastData = (obj["fast_jpeg_b64"] as? String).flatMap { Data(base64Encoded: $0) }
                            let pngUrl = obj["png_url"] as? String
                            onDone(stats, fastData, pngUrl)
                        case "error":
                            let msg = (obj["message"] as? String) ?? "Remote generation error"
                            onError(msg)
                            return
                        default:
                            break
                        }
                    }
                }
                if !receivedDone && !Task.isCancelled {
                    onError("Connection to \(nodeLabel) closed before completion.")
                }
            } catch {
                if !Task.isCancelled {
                    onError("Remote error: \(error.localizedDescription)")
                }
            }
        }
        self.activeRemoteTask = task
    }

    // MARK: - Local Bare-Metal Generation

    private func generateLocal(prompt: String) {
        guard let bundle = activeBundle else {
            errorMessage = "No complete local .udit bundle found yet. Switch to a Remote Node (e.g. Mac Studio) or add a local .udit folder."
            return
        }
        guard let binURL = Self.resolveDitBinary(), let shaderURL = Self.resolveDitShader() else {
            errorMessage = "undertow_dit binary or udit_kernels.metal not found in app bundle."
            return
        }

        let useSeed: UInt64 = settings.randomSeed ? UInt64.random(in: 1...999_999) : settings.seed
        if settings.randomSeed {
            settings.seed = useSeed
            saveSettings()
        }

        let recId = UUID()
        let inheritedThreadId: UUID = (refImagePath != nil) ? (selectedRecord?.effectiveThreadId ?? recId) : recId
        let outPath = Self.rendersDir.appendingPathComponent("\(recId.uuidString).png").path
        let prevPath = Self.rendersDir.appendingPathComponent("live-preview.png").path
        let capturedRef = refImagePath
        let width = settings.width
        let height = settings.height
        let steps = settings.steps
        let freezePeriod = (capturedRef != nil) ? settings.freezeCondPeriod : 0
        let livePrev = settings.livePreviewEnabled
        var maskLocalPath: String? = nil
        if capturedRef != nil && hasMask,
           let md = VisionMaskEngine.renderCompositeMaskPNG(
               baseMask: maskBaseCG, invertBase: invertBaseMask,
               strokes: maskStrokes, width: width, height: height
           ) {
            let mp = Self.rendersDir.appendingPathComponent("active-mask.png").path
            try? md.write(to: URL(fileURLWithPath: mp), options: .atomic)
            maskLocalPath = mp
        }

        errorMessage = nil
        isGenerating = true
        currentPhase = "text"
        currentStep = 0
        totalSteps = steps
        liveMsPerLayer = 0
        liveFootprintGiB = 0
        liveCondCached = false
        livePreviewImage = nil
        selectedRecordId = nil

        var args: [String] = [
            bundle.path,
            "--prompt", prompt,
            "--width", "\(width)",
            "--height", "\(height)",
            "--steps", "\(steps)",
            "--seed", "\(useSeed)",
            "--shader", shaderURL.path,
            "--out", outPath,
            "--json-events"
        ]
        if let ref = capturedRef, !ref.isEmpty { args.append(contentsOf: ["--ref", ref]) }
        if let mp = maskLocalPath { args.append(contentsOf: ["--mask", mp]) }
        if freezePeriod > 0 { args.append(contentsOf: ["--freeze-cond", "\(freezePeriod)"]) }
        if livePrev { args.append(contentsOf: ["--live-preview", prevPath]) }

        let proc = Process()
        proc.executableURL = binURL
        proc.arguments = args
        let outPipe = Pipe()
        let errPipe = Pipe()
        proc.standardOutput = outPipe
        proc.standardError = errPipe
        self.activeProcess = proc

        let bundleName = bundle.name
        let updateStep: @Sendable (String, Int, Int, Double, Double, String, Bool, Data?) -> Void = { [weak self] phase, step, tot, msL, fp, therm, cached, prevData in
            Task { @MainActor [weak self] in
                guard let self else { return }
                self.currentPhase = phase
                if phase == "dit" {
                    self.currentStep = step
                    self.totalSteps = tot
                    self.liveMsPerLayer = msL
                    self.liveFootprintGiB = fp
                    self.liveThermal = therm
                    self.liveCondCached = cached
                    if let d = prevData, let img = NSImage(data: d) {
                        self.livePreviewImage = img
                    }
                } else if phase == "vae", fp > 0 {
                    self.liveFootprintGiB = fp
                }
            }
        }
        let finishGen: @Sendable (Int32, ImageGenTelemetry, String) -> Void = { [weak self] exitCode, statsCopy, errCopy in
            Task { @MainActor [weak self] in
                guard let self else { return }
                self.activeProcess = nil
                self.isGenerating = false
                self.currentPhase = "idle"
                if exitCode == 0 && FileManager.default.fileExists(atPath: outPath) {
                    let rec = ImageGenerationRecord(
                        id: recId,
                        threadId: inheritedThreadId,
                        prompt: prompt,
                        imagePath: outPath,
                        refImagePath: capturedRef,
                        width: width,
                        height: height,
                        steps: steps,
                        seed: useSeed,
                        freezeCondPeriod: freezePeriod,
                        bundleName: bundleName,
                        stats: statsCopy
                    )
                    self.history.insert(rec, at: 0)
                    self.selectedRecordId = rec.id
                    self.refImagePath = nil
                    self.clearMask()
                    self.livePreviewImage = nil
                    self.imageRefreshToken = UUID()
                    self.saveHistory()
                } else if exitCode != 15 && exitCode != 2 {
                    let trimmed = errCopy.trimmingCharacters(in: .whitespacesAndNewlines)
                    self.errorMessage = trimmed.isEmpty ? "Engine exited with status \(exitCode)." : trimmed
                }
            }
        }

        Task.detached(priority: .userInitiated) {
            var finalStats = ImageGenTelemetry()
            let errTask = Task.detached { () -> String in
                let d = errPipe.fileHandleForReading.readDataToEndOfFile()
                return String(data: d, encoding: .utf8) ?? ""
            }
            do {
                try proc.run()
            } catch {
                finishGen(-1, finalStats, "Failed to launch engine: \(error.localizedDescription)")
                return
            }

            let fh = outPipe.fileHandleForReading
            var lineBuf = Data()
            while true {
                let chunk = fh.availableData
                if chunk.isEmpty { break }
                lineBuf.append(chunk)
                while let nl = lineBuf.firstIndex(of: 0x0A) {
                    let lineData = lineBuf.subdata(in: 0..<nl)
                    lineBuf.removeSubrange(0...nl)
                    guard let line = String(data: lineData, encoding: .utf8) else { continue }
                    if line.hasPrefix("@@UDIT_EVENT ") {
                        let jsonStr = String(line.dropFirst("@@UDIT_EVENT ".count))
                        if let jd = jsonStr.data(using: .utf8),
                           let obj = try? JSONSerialization.jsonObject(with: jd) as? [String: Any],
                           let phase = obj["phase"] as? String {
                            let step = (obj["step"] as? NSNumber)?.intValue ?? 0
                            let tot = (obj["total_steps"] as? NSNumber)?.intValue ?? steps
                            let msL = (obj["ms_per_layer"] as? NSNumber)?.doubleValue ?? 0
                            let fp = (obj["fp_gib"] as? NSNumber)?.doubleValue ?? 0
                            let therm = (obj["thermal"] as? String) ?? "nominal"
                            let cached = (obj["cond_cached"] as? Bool) ?? false

                            if phase == "done" {
                                finalStats = ImageGenTelemetry(
                                    totalSec: (obj["total_sec"] as? NSNumber)?.doubleValue ?? 0,
                                    textSec: (obj["text_sec"] as? NSNumber)?.doubleValue ?? 0,
                                    refSec: (obj["ref_sec"] as? NSNumber)?.doubleValue ?? 0,
                                    ditSec: (obj["dit_sec"] as? NSNumber)?.doubleValue ?? 0,
                                    vaeSec: (obj["vae_sec"] as? NSNumber)?.doubleValue ?? 0,
                                    msPerLayer: msL,
                                    peakFootprintGiB: (obj["peak_fp_gib"] as? NSNumber)?.doubleValue ?? fp,
                                    swapouts: (obj["swapouts"] as? NSNumber)?.intValue ?? 0,
                                    thermal: therm,
                                    nodeLabel: "Local"
                                )
                            }

                            var prevData: Data? = nil
                            if phase == "dit" && livePrev {
                                prevData = try? Data(contentsOf: URL(fileURLWithPath: prevPath))
                            }
                            updateStep(phase, step, tot, msL, fp, therm, cached, prevData)
                        }
                    }
                }
            }
            proc.waitUntilExit()
            let stderrText = await errTask.value
            finishGen(proc.terminationStatus, finalStats, stderrText)
        }
    }

    // MARK: - Local Discovery Helpers

    static func resolveDitBinary() -> URL? {
        if let res = Bundle.main.resourceURL?.appendingPathComponent("undertow_dit"),
           FileManager.default.isExecutableFile(atPath: res.path) {
            return res
        }
        let dev = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Projects/undertow/out/undertow_dit")
        if FileManager.default.isExecutableFile(atPath: dev.path) { return dev }
        return nil
    }

    static func resolveDitShader() -> URL? {
        if let res = Bundle.main.resourceURL?.appendingPathComponent("udit_kernels.metal"),
           FileManager.default.fileExists(atPath: res.path) {
            return res
        }
        let dev = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Projects/undertow/engine/udit_kernels.metal")
        if FileManager.default.fileExists(atPath: dev.path) { return dev }
        return nil
    }

    static func inspectLocalBundle(at url: URL) -> ImageBundle? {
        let fm = FileManager.default
        let manifest = url.appendingPathComponent("manifest.json")
        let ditBin = url.appendingPathComponent("dit_layers.bin")
        let txtBin = url.appendingPathComponent("text_layers.bin")
        let vaeBin = url.appendingPathComponent("vae.bin")
        guard fm.fileExists(atPath: manifest.path),
              fm.fileExists(atPath: ditBin.path),
              fm.fileExists(atPath: txtBin.path),
              fm.fileExists(atPath: vaeBin.path),
              let data = try? Data(contentsOf: manifest),
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let dit = json["dit"] as? [String: Any]
        else { return nil }

        var totalBytes: UInt64 = 0
        if let items = try? fm.contentsOfDirectory(at: url, includingPropertiesForKeys: [.fileSizeKey]) {
            for item in items {
                if let sz = (try? item.resourceValues(forKeys: [.fileSizeKey]))?.fileSize {
                    totalBytes += UInt64(sz)
                }
            }
        }
        let dcfg = dit["config"] as? [String: Any]
        let ditL = (dcfg?["num_layers"] as? NSNumber)?.intValue ?? 34
        let tcfg = (json["text_encoder"] as? [String: Any])?["config"] as? [String: Any]
        let txtL = (tcfg?["num_hidden_layers"] as? NSNumber)?.intValue ?? 36

        var name = url.lastPathComponent
        if name.hasSuffix(".udit") { name = String(name.dropLast(5)) }
        if name.lowercased().hasPrefix("ideogram-4.6") { name = "Ideogram 4.6 Dev" }

        return ImageBundle(
            name: name,
            path: url.standardizedFileURL.path,
            diskGiB: Double(totalBytes) / 1_073_741_824.0,
            ditLayers: ditL,
            textLayers: txtL,
            isRemote: false
        )
    }

    static func discoverLocalBundles(extraPaths: [String]) -> [ImageBundle] {
        let fm = FileManager.default
        var candidates: [URL] = []
        let root = fm.homeDirectoryForCurrentUser.appendingPathComponent("undertow-data", isDirectory: true)
        if let items = try? fm.contentsOfDirectory(at: root, includingPropertiesForKeys: [.isDirectoryKey]) {
            candidates.append(contentsOf: items)
        }
        for p in extraPaths { candidates.append(URL(fileURLWithPath: p)) }
        var seen = Set<String>()
        var out: [ImageBundle] = []
        for c in candidates {
            let k = c.standardizedFileURL.path
            if seen.contains(k) { continue }
            seen.insert(k)
            if let b = inspectLocalBundle(at: c) { out.append(b) }
        }
        return out
    }
}
