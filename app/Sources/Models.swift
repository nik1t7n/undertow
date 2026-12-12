import Foundation
import SwiftUI

enum AppTheme: String, Codable, CaseIterable {
    case system
    case light
    case dark

    var colorScheme: ColorScheme? {
        switch self {
        case .system: return nil
        case .light: return .light
        case .dark: return .dark
        }
    }

    var next: AppTheme {
        switch self {
        case .system: return .dark
        case .dark: return .light
        case .light: return .system
        }
    }

    var icon: String {
        switch self {
        case .system: return "circle.lefthalf.filled"
        case .light: return "sun.max"
        case .dark: return "moon"
        }
    }
}

struct MessageStats: Codable, Equatable {
    var tokPerSec: Double
    var tokPerStep: Double
    var elapsedSec: Double
    var tokens: Int
    var ioMs: Double
    var gpuMs: Double
    var mtpMs: Double
}

struct ChatMessage: Identifiable, Codable, Equatable {
    var id: UUID = UUID()
    var role: String // "user" or "assistant"
    var text: String
    var thinking: String = ""
    var stats: MessageStats? = nil
    var createdAt: Date = Date()
}

struct ChatThread: Identifiable, Codable, Equatable {
    var id: UUID = UUID()
    var title: String
    var modelId: String
    var messages: [ChatMessage] = []
    var updatedAt: Date = Date()
    var lastTokS: Double? = nil
}

struct MemoryFact: Identifiable, Codable, Equatable {
    var id: UUID = UUID()
    var text: String
    var enabled: Bool = true
    var createdAt: Date = Date()
}

struct LocalModel: Identifiable, Codable, Equatable {
    var id: String // canonical path
    var name: String
    var path: String
    var diskGiB: Double
    var residentGiB: Double
    var numLayers: Int
    var numExperts: Int
    var hasMtp: Bool
    var isDemo: Bool = false
    var kind: String = "moe"        // "moe" (q4mob, streamed experts) or "loop" (uloop, looped transformer)
    var numLoops: Int = 0

    var isLoop: Bool { kind == "loop" }

    var detailLine: String {
        if isLoop { return "\(specLine) · \(numLayers)L × \(numLoops) loops" }
        return "\(specLine) · \(numLayers)L · \(numExperts)E\(hasMtp ? " · MTP" : "")"
    }

    var specLine: String {
        let disk = String(format: "%.1f GB NVMe", diskGiB)
        let res = String(format: "%.2f GiB res", residentGiB)
        return "\(disk) · \(res)"
    }
}

struct EngineSettings: Codable, Equatable {
    var autoTune: Bool = true          // OnlineTuner 2*SE (max_drafts=0, prefetch_k=-1)
    var mtpEnabled: Bool = true
    var turboTailSkip: Bool = false    // Opt-in Turbo: skip missed rank >= 6 tail experts on decode (renorm=0)
    var manualDrafts: Int = 1          // 1..3 when autoTune == false
    var manualPrefetchK: Int = 8       // 0..12 when autoTune == false
    var governorEnabled: Bool = true   // UNDERTOW_RAM_GOVERNOR=1
    var cacheCapSlots: Int = 768       // ~2.8 GiB total on Lite/Turbo resident bundle
    var maxSeq: Int = 4096             // KV context limit
    var kvQ8: Bool = true              // Q8 per-(pos,head) KV + 8-SG Split-KV FlashAttention
    var loraPath: String = ""          // Optional MLX/PEFT LoRA adapter dir or .safetensors
    var maxNewTokens: Int = 1024
    var memoryEnabled: Bool = true
    var reasoningEnabled: Bool = false
    var systemPrompt: String = ""
    var theme: AppTheme = .system
    var selectedModelPath: String = ""

    init() {}

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        autoTune = try c.decodeIfPresent(Bool.self, forKey: .autoTune) ?? true
        mtpEnabled = try c.decodeIfPresent(Bool.self, forKey: .mtpEnabled) ?? true
        turboTailSkip = try c.decodeIfPresent(Bool.self, forKey: .turboTailSkip) ?? false
        manualDrafts = try c.decodeIfPresent(Int.self, forKey: .manualDrafts) ?? 1
        manualPrefetchK = try c.decodeIfPresent(Int.self, forKey: .manualPrefetchK) ?? 8
        governorEnabled = try c.decodeIfPresent(Bool.self, forKey: .governorEnabled) ?? true
        cacheCapSlots = try c.decodeIfPresent(Int.self, forKey: .cacheCapSlots) ?? 768
        maxSeq = try c.decodeIfPresent(Int.self, forKey: .maxSeq) ?? 4096
        kvQ8 = try c.decodeIfPresent(Bool.self, forKey: .kvQ8) ?? true
        loraPath = try c.decodeIfPresent(String.self, forKey: .loraPath) ?? ""
        maxNewTokens = try c.decodeIfPresent(Int.self, forKey: .maxNewTokens) ?? 1024
        memoryEnabled = try c.decodeIfPresent(Bool.self, forKey: .memoryEnabled) ?? true
        reasoningEnabled = try c.decodeIfPresent(Bool.self, forKey: .reasoningEnabled) ?? false
        systemPrompt = try c.decodeIfPresent(String.self, forKey: .systemPrompt) ?? ""
        theme = try c.decodeIfPresent(AppTheme.self, forKey: .theme) ?? .system
        selectedModelPath = try c.decodeIfPresent(String.self, forKey: .selectedModelPath) ?? ""
    }
}

enum InspectorTab: String, CaseIterable {
    case live = "Live"
    case tune = "Tune"
    case memory = "Memory"
}

enum PersistenceStore {
    static var baseDir: URL {
        let appSup = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first!
        let dir = appSup.appendingPathComponent("Undertow", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    static func load<T: Decodable>(_ filename: String, fallback: T) -> T {
        let url = baseDir.appendingPathComponent(filename)
        guard let data = try? Data(contentsOf: url) else { return fallback }
        return (try? JSONDecoder().decode(T.self, from: data)) ?? fallback
    }

    static func save<T: Encodable>(_ value: T, to filename: String) {
        let url = baseDir.appendingPathComponent(filename)
        let enc = JSONEncoder()
        enc.outputFormatting = [.prettyPrinted]
        if let data = try? enc.encode(value) {
            try? data.write(to: url, options: .atomic)
        }
    }

    static func bundleDiskGiB(_ url: URL) -> Double {
        var totalBytes: UInt64 = 0
        if let items = try? FileManager.default.contentsOfDirectory(at: url, includingPropertiesForKeys: [.fileSizeKey]) {
            for item in items {
                if let vals = try? item.resourceValues(forKeys: [.fileSizeKey]), let sz = vals.fileSize {
                    totalBytes += UInt64(sz)
                }
            }
        }
        return Double(totalBytes) / 1_073_741_824.0
    }

    // "ouro-1.4b.uloop" -> "Ouro 1.4B", "nanbeige-4.3-3b.uloop" -> "Nanbeige 4.3 3B"
    static func prettyLoopName(_ folder: String) -> String {
        let base = folder.hasSuffix(".uloop") ? String(folder.dropLast(6)) : folder
        return base.split(separator: "-").enumerated().map { i, part -> String in
            let p = String(part)
            if let last = p.last, "bmBM".contains(last), Double(p.dropLast()) != nil { return p.uppercased() }
            return i == 0 ? p.prefix(1).uppercased() + p.dropFirst() : p
        }.joined(separator: " ")
    }

    static func inspectLoopBundle(at url: URL, manifest json: [String: Any]) -> LocalModel? {
        let fm = FileManager.default
        guard fm.fileExists(atPath: url.appendingPathComponent("tokenizer.json").path) else { return nil }
        let weights = (json["weights_bytes"] as? NSNumber)?.doubleValue ?? 0
        return LocalModel(
            id: url.standardizedFileURL.path,
            name: prettyLoopName(url.lastPathComponent),
            path: url.standardizedFileURL.path,
            diskGiB: bundleDiskGiB(url),
            residentGiB: weights / 1_073_741_824.0,
            numLayers: (json["num_layers"] as? NSNumber)?.intValue ?? 0,
            numExperts: 0,
            hasMtp: false,
            kind: "loop",
            numLoops: (json["num_loops"] as? NSNumber)?.intValue ?? 1
        )
    }

    static func inspectBundle(at url: URL) -> LocalModel? {
        let fm = FileManager.default
        let manifestURL = url.appendingPathComponent("manifest.json")
        if let data = try? Data(contentsOf: manifestURL),
           let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
           (json["format"] as? String)?.hasPrefix("uloop") == true {
            return inspectLoopBundle(at: url, manifest: json)
        }
        let tokURL = url.appendingPathComponent("tiktoken.model")
        let hfTokURL = url.appendingPathComponent("tokenizer.json")  // D32: HF / MLX-packed bundles
        guard fm.fileExists(atPath: manifestURL.path),
              fm.fileExists(atPath: tokURL.path) || fm.fileExists(atPath: hfTokURL.path),
              let data = try? Data(contentsOf: manifestURL),
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
        else { return nil }

        let folderName = url.lastPathComponent
        let isDemo = folderName.lowercased().contains("fake") || folderName.lowercased().contains("dry")

        // Compute total bundle disk size
        var totalBytes: UInt64 = 0
        if let items = try? fm.contentsOfDirectory(at: url, includingPropertiesForKeys: [.fileSizeKey]) {
            for item in items {
                if let vals = try? item.resourceValues(forKeys: [.fileSizeKey]), let sz = vals.fileSize {
                    totalBytes += UInt64(sz)
                }
            }
        }
        let diskGiB = Double(totalBytes) / 1_073_741_824.0

        let resMeta = json["resident"] as? [String: Any]
        let resBytes = (resMeta?["total_bytes"] as? NSNumber)?.uint64Value ?? 0
        let resGiB = Double(resBytes) / 1_073_741_824.0

        let tcfg = json["text_config"] as? [String: Any]
        let layerTypes = tcfg?["layer_types"] as? [Any]
        let numLayers = layerTypes?.count ?? 40

        let expMeta = json["experts"] as? [String: Any]
        let numExperts = (expMeta?["num_experts"] as? NSNumber)?.intValue ?? 256

        let tensors = resMeta?["tensors"] as? [String: Any]
        let hasMtp = tensors?.keys.contains(where: { $0.hasPrefix("mtp.") }) ?? false

        let hasCompression = (json["resident_compression"] as? [String: Any]) != nil
        let hasColdExperts = (expMeta?["index_file"] as? String) != nil

        // Friendly model display name from folder
        let prettyName: String = {
            var base = folderName
            for ext in [".q4mob", ".utow"] {
                if base.hasSuffix(ext) { base = String(base.dropLast(ext.count)) }
            }
            let lower = base.lowercased()
            if lower == "qwen4-35b-a3b" { return "Qwen4 35B-A3B" }
            if lower == "qwen4-35b-a3b-lite" { return "Qwen4 35B-A3B Lite" }
            if lower == "qwen4-35b-a3b-turbo" { return "Qwen4 35B-A3B Turbo" }
            if hasColdExperts && !lower.contains("turbo") { return "\(base) Turbo" }
            return hasCompression && !lower.contains("lite") ? "\(base) Lite" : base
        }()

        return LocalModel(
            id: url.standardizedFileURL.path,
            name: prettyName,
            path: url.standardizedFileURL.path,
            diskGiB: diskGiB,
            residentGiB: resGiB,
            numLayers: numLayers,
            numExperts: numExperts,
            hasMtp: hasMtp,
            isDemo: isDemo
        )
    }

    static func discoverModels(extraPaths: [String]) -> [LocalModel] {
        let fm = FileManager.default
        var candidates: [URL] = []

        let defaultRoot = fm.homeDirectoryForCurrentUser.appendingPathComponent("undertow-data", isDirectory: true)
        if let items = try? fm.contentsOfDirectory(at: defaultRoot, includingPropertiesForKeys: [.isDirectoryKey]) {
            candidates.append(contentsOf: items)
        }
        for p in extraPaths {
            candidates.append(URL(fileURLWithPath: p))
        }

        var seen = Set<String>()
        var found: [LocalModel] = []
        for c in candidates {
            let key = c.standardizedFileURL.path
            if seen.contains(key) { continue }
            seen.insert(key)
            if let m = inspectBundle(at: c), !m.isDemo {
                found.append(m)
            }
        }
        found.sort {
            if abs($0.residentGiB - $1.residentGiB) > 0.1 {
                return $0.residentGiB < $1.residentGiB
            }
            return $0.diskGiB < $1.diskGiB
        }
        return found
    }
}
