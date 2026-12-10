import AppKit
import Foundation
import SwiftUI

enum AppWorkspaceMode: String, Codable, CaseIterable {
    case chat = "Chat"
    case image = "Image"
}

struct ImageBundle: Identifiable, Codable, Equatable {
    var id: String { path }
    var name: String
    var path: String
    var diskGiB: Double
    var ditLayers: Int
    var textLayers: Int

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
}

struct ImageGenerationRecord: Identifiable, Codable, Equatable {
    var id: UUID = UUID()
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

    var isEdit: Bool { refImagePath != nil }
}

struct ImageStudioSettings: Codable, Equatable {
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
    @Published var history: [ImageGenerationRecord] = []
    @Published var selectedRecordId: UUID? = nil

    @Published var promptText: String = ""
    @Published var refImagePath: String? = nil
    @Published var searchQuery: String = ""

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
    private var toastTask: Task<Void, Never>? = nil

    var activeBundle: ImageBundle? {
        bundles.first(where: { $0.path == settings.selectedBundlePath }) ?? bundles.first
    }

    var selectedRecord: ImageGenerationRecord? {
        if let id = selectedRecordId {
            return history.first(where: { $0.id == id })
        }
        return history.first
    }

    static var rendersDir: URL {
        let dir = PersistenceStore.baseDir.appendingPathComponent("ImageStudio", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    init() {
        let saved = PersistenceStore.load("image_studio_settings.json", fallback: ImageStudioSettings())
        let savedHist = PersistenceStore.load("image_studio_history.json", fallback: [ImageGenerationRecord]())
        let found = Self.discoverBundles(extraPaths: saved.extraBundlePaths)

        var s = saved
        if s.selectedBundlePath.isEmpty || !found.contains(where: { $0.path == s.selectedBundlePath }) {
            s.selectedBundlePath = found.first?.path ?? ""
        }

        self.settings = s
        self.bundles = found
        self.history = savedHist.filter { FileManager.default.fileExists(atPath: $0.imagePath) }
        self.selectedRecordId = self.history.first?.id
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

    func refreshBundles() {
        bundles = Self.discoverBundles(extraPaths: settings.extraBundlePaths)
        if settings.selectedBundlePath.isEmpty || !bundles.contains(where: { $0.path == settings.selectedBundlePath }) {
            settings.selectedBundlePath = bundles.first?.path ?? ""
            saveSettings()
        }
    }

    func addBundleViaPanel() {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.allowsMultipleSelection = false
        panel.prompt = "Add .udit Bundle"
        panel.message = "Select a folder containing an Undertow-DiT bundle (manifest.json + dit_layers.bin)."
        if panel.runModal() == .OK, let url = panel.url {
            let p = url.standardizedFileURL.path
            if Self.inspectBundle(at: url) == nil {
                errorMessage = "Folder does not look like a complete .udit bundle (needs manifest.json, dit_layers.bin, text_layers.bin, vae.bin)."
                return
            }
            errorMessage = nil
            if !settings.extraBundlePaths.contains(p) {
                settings.extraBundlePaths.append(p)
            }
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
        panel.prompt = "Use as Reference"
        if panel.runModal() == .OK, let url = panel.url {
            refImagePath = url.path
            showToast("Reference attached")
        }
    }

    func useRecordAsReference(_ rec: ImageGenerationRecord) {
        refImagePath = rec.imagePath
        showToast("Loaded image as edit reference")
    }

    func clearReference() {
        refImagePath = nil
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

    func exportImage(_ rec: ImageGenerationRecord) {
        let panel = NSSavePanel()
        panel.allowedContentTypes = [.png]
        panel.nameFieldStringValue = "undertow-\(rec.width)x\(rec.height)-\(rec.seed).png"
        if panel.runModal() == .OK, let dst = panel.url {
            do {
                if FileManager.default.fileExists(atPath: dst.path) {
                    try FileManager.default.removeItem(at: dst)
                }
                try FileManager.default.copyItem(at: URL(fileURLWithPath: rec.imagePath), to: dst)
                showToast("Saved \(dst.lastPathComponent)")
            } catch {
                errorMessage = "Save failed: \(error.localizedDescription)"
            }
        }
    }

    func revealInFinder(_ rec: ImageGenerationRecord) {
        NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: rec.imagePath)])
    }

    func newCanvas() {
        selectedRecordId = nil
        livePreviewImage = nil
        errorMessage = nil
    }

    func stopGeneration() {
        activeProcess?.terminate()
        activeProcess = nil
        isGenerating = false
        currentPhase = "idle"
        showToast("Stopped")
    }

    func generate() {
        let prompt = promptText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !prompt.isEmpty else { return }
        guard !isGenerating else { return }
        guard let bundle = activeBundle else {
            errorMessage = "No complete .udit bundle found yet. Add a .udit folder or wait for download to finish."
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
        let outPath = Self.rendersDir.appendingPathComponent("\(recId.uuidString).png").path
        let prevPath = Self.rendersDir.appendingPathComponent("live-preview.png").path
        let capturedRef = refImagePath
        let width = settings.width
        let height = settings.height
        let steps = settings.steps
        let freezePeriod = (capturedRef != nil) ? settings.freezeCondPeriod : 0
        let livePrev = settings.livePreviewEnabled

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
        if let ref = capturedRef, !ref.isEmpty {
            args.append(contentsOf: ["--ref", ref])
        }
        if freezePeriod > 0 {
            args.append(contentsOf: ["--freeze-cond", "\(freezePeriod)"])
        }
        if livePrev {
            args.append(contentsOf: ["--live-preview", prevPath])
        }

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
                    self.livePreviewImage = nil
                    self.saveHistory()
                } else if exitCode != 15 && exitCode != 2 {
                    let trimmed = errCopy.trimmingCharacters(in: .whitespacesAndNewlines)
                    self.errorMessage = trimmed.isEmpty ? "Engine exited with status \(exitCode)." : trimmed
                }
            }
        }

        Task.detached(priority: .userInitiated) {
            var finalStats = ImageGenTelemetry()
            var stderrText = ""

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
                                    thermal: therm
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
            stderrText = await errTask.value
            finishGen(proc.terminationStatus, finalStats, stderrText)
        }
    }

    // MARK: - Bundle & Binary Discovery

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

    static func inspectBundle(at url: URL) -> ImageBundle? {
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
            textLayers: txtL
        )
    }

    static func discoverBundles(extraPaths: [String]) -> [ImageBundle] {
        let fm = FileManager.default
        var candidates: [URL] = []
        let root = fm.homeDirectoryForCurrentUser.appendingPathComponent("undertow-data", isDirectory: true)
        if let items = try? fm.contentsOfDirectory(at: root, includingPropertiesForKeys: [.isDirectoryKey]) {
            candidates.append(contentsOf: items)
        }
        for p in extraPaths {
            candidates.append(URL(fileURLWithPath: p))
        }
        var seen = Set<String>()
        var out: [ImageBundle] = []
        for c in candidates {
            let k = c.standardizedFileURL.path
            if seen.contains(k) { continue }
            seen.insert(k)
            if let b = inspectBundle(at: c) { out.append(b) }
        }
        return out
    }
}
