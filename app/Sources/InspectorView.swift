import SwiftUI

struct InspectorView: View {
    @ObservedObject var vm: UndertowViewModel
    @Environment(\.colorScheme) private var colorScheme
    @EnvironmentObject private var tooltips: TooltipController
    @State private var newMemoryText = ""
    @State private var hoveredMemId: UUID? = nil

    private var pal: AppPalette { AppPalette(isDark: colorScheme == .dark) }

    var body: some View {
        VStack(spacing: 0) {
            // Inspector Header (52pt height, aligned with main topbar and sidebar)
            HStack(spacing: 8) {
                Picker("", selection: $vm.inspectorTab) {
                    ForEach(InspectorTab.allCases, id: \.self) { tab in
                        Text(tab.rawValue).tag(tab)
                    }
                }
                .pickerStyle(.segmented)
                .labelsHidden()
                .onChange(of: vm.inspectorTab) { _, _ in
                    tooltips.dismissAll()
                }

                MacIconButton(systemName: "xmark", size: 26, iconSize: 11, tooltip: "Close Inspector (⌘I)") {
                    tooltips.dismissAll()
                    withAnimation(.spring(response: 0.30, dampingFraction: 0.90)) {
                        vm.inspectorOpen = false
                    }
                }
            }
            .padding(.horizontal, 14)
            .frame(height: 52)

            Rectangle().fill(pal.hairline).frame(height: 0.5)

            ScrollView {
                VStack(spacing: 12) {
                    switch vm.inspectorTab {
                    case .live:
                        liveTab
                    case .tune:
                        tuneTab
                    case .memory:
                        memoryTab
                    }
                }
                .padding(14)
            }
        }
        .frame(width: 324)
        .background {
            ZStack {
                VisualEffectView(material: .popover, blendingMode: .withinWindow, isDark: pal.isDark)
                pal.inspectorBg
            }
        }
        .overlay(alignment: .leading) {
            Rectangle().fill(pal.hairline).frame(width: 0.5)
        }
    }

    // MARK: - LIVE TAB

    private var liveTab: some View {
        VStack(spacing: 12) {
            // Decode Speed Card
            inspectorCard {
                HStack {
                    HStack(spacing: 5) {
                        Text("Decode")
                            .font(.system(size: 11.5, weight: .semibold))
                            .foregroundStyle(pal.textSecondary)
                        InfoTip(
                            title: "Decode Speed (tok/s)",
                            explanation: "End-to-end generation speed in tokens per second (roughly 0.75 words). Includes GPU compute, SSD expert streaming, and speculative draft checks."
                        )
                    }
                    Spacer()
                    if vm.tokPerStep > 0 {
                        Text(String(format: "%.2f tok/step", vm.tokPerStep))
                            .font(.system(size: 11.5, weight: .semibold).monospacedDigit())
                            .foregroundStyle(pal.green)
                    }
                }

                HStack(alignment: .bottom) {
                    HStack(alignment: .firstTextBaseline, spacing: 4) {
                        Text(vm.decodeTokS > 0 ? String(format: "%.1f", vm.decodeTokS) : "-")
                            .font(.system(size: 27, weight: .semibold).monospacedDigit())
                            .tracking(-0.6)
                            .foregroundStyle(pal.textPrimary)
                        Text("tok/s")
                            .font(.system(size: 12, weight: .medium))
                            .foregroundStyle(pal.textTertiary)
                    }
                    Spacer()
                    SparklineView(values: vm.sparkline)
                        .frame(width: 116, height: 32)
                }
            }

            if vm.isLoopLoaded {
                LazyVGrid(columns: [GridItem(.flexible(), spacing: 8), GridItem(.flexible(), spacing: 8)], spacing: 8) {
                    miniStatCard(
                        label: "Tokens / Pass",
                        value: vm.tokPerStep > 0 ? String(format: "%.2f", vm.tokPerStep) : "-",
                        valueColor: pal.textPrimary,
                        tipTitle: "Tokens per Weight Pass",
                        tipBody: "The first loop drafts the next tokens and the remaining loops check them all in one pass, so one read of the weights can emit several tokens. The output is the same as plain decoding."
                    )
                    miniStatCard(
                        label: "Draft Accept",
                        value: vm.mtpAcceptPct > 0 ? String(format: "%.1f%%", vm.mtpAcceptPct) : "-",
                        valueColor: pal.textPrimary,
                        tipTitle: "Draft Acceptance",
                        tipBody: "Share of drafted tokens the full model agreed with. The draft width is chosen from live measurements on this Mac."
                    )
                    miniStatCard(
                        label: "Prefill",
                        value: vm.prefillTokS > 0 ? String(format: "%.0f tok/s", vm.prefillTokS) : "-",
                        valueColor: pal.textPrimary,
                        tipTitle: "Prompt Reading Speed",
                        tipBody: "Speed of reading the new part of the prompt. Earlier turns of the chat stay in the KV cache and are not read again."
                    )
                    miniStatCard(
                        label: "Reused · Thermal",
                        value: "\(vm.reusedTokens) · \(vm.thermalLabel)",
                        valueColor: vm.thermalState == 0 ? pal.green : pal.amber,
                        tipTitle: "Reused Context and Thermal State",
                        tipBody: "Prompt tokens of the last turn taken from the cached conversation instead of being read again, and the macOS thermal state."
                    )
                }
            } else {
            // Memory Governor Card
            inspectorCard {
                HStack {
                    HStack(spacing: 5) {
                        Text("Memory Governor")
                            .font(.system(size: 11.5, weight: .semibold))
                            .foregroundStyle(pal.textSecondary)
                        InfoTip(
                            title: "Memory Governor",
                            explanation: "Automatically grows the expert cache into spare RAM for speed, and immediately yields pages back to macOS via MADV_FREE_REUSABLE when other apps start getting compressed or swapped."
                        )
                    }
                    Spacer()
                    let isGov = vm.settings.governorEnabled
                    let label = isGov ? (vm.activeSlots < vm.capSlots ? "Adaptive" : "Calm") : "Fixed"
                    Text(label)
                        .font(.system(size: 10.5, weight: .semibold))
                        .foregroundStyle(isGov ? pal.green : pal.textSecondary)
                        .padding(.horizontal, 7)
                        .padding(.vertical, 2)
                        .background(Capsule().fill(isGov ? pal.greenSoft : pal.subtle))
                }

                GovernorBarView(
                    residentGiB: vm.residentGiB,
                    activeSlots: vm.activeSlots,
                    capSlots: vm.capSlots,
                    isShrinking: vm.govShrinks > vm.lastGovShrinkCount
                )

                HStack {
                    HStack(spacing: 5) {
                        Circle().fill(pal.accent).frame(width: 6.5, height: 6.5)
                        Text(String(format: "Res %.2f GiB", vm.residentGiB))
                    }
                    Spacer()
                    HStack(spacing: 5) {
                        Circle().fill(pal.green).frame(width: 6.5, height: 6.5)
                        if vm.dualArena {
                            Text("\(vm.activeSlots) (\(vm.hotSlots)H+\(vm.coldSlots)C)")
                        } else {
                            Text("\(vm.activeSlots) / \(vm.capSlots) slots")
                        }
                    }
                }
                .font(.system(size: 11.5).monospacedDigit())
                .foregroundStyle(pal.textSecondary)

                HStack {
                    Text(String(format: "Footprint %.2f GiB · KV %.0f MiB", vm.footprintGiB, vm.kvResGiB * 1024.0))
                    Spacer()
                    Text("↑\(vm.govGrows)  ↓\(vm.govShrinks)")
                }
                .font(.system(size: 11).monospacedDigit())
                .foregroundStyle(pal.textTertiary)
            }

            // Per-Token Latency Split Card
            inspectorCard {
                let totalMs = vm.ioMsPerTok + vm.gpuMsPerTok + vm.mtpMsPerTok
                HStack {
                    HStack(spacing: 5) {
                        Text("Per-Token Split")
                            .font(.system(size: 11.5, weight: .semibold))
                            .foregroundStyle(pal.textSecondary)
                        InfoTip(
                            title: "Per-Token Latency Split",
                            explanation: "Where each token's milliseconds go: IO is streaming uncached experts from NVMe SSD, GPU is matrix math on Apple Silicon, and MTP is drafting the next token."
                        )
                    }
                    Spacer()
                    Text(totalMs > 0 ? String(format: "%.1f ms", totalMs) : "-")
                        .font(.system(size: 11.5).monospacedDigit())
                        .foregroundStyle(pal.textSecondary)
                }

                LatencySplitBarView(ioMs: vm.ioMsPerTok, gpuMs: vm.gpuMsPerTok, mtpMs: vm.mtpMsPerTok)

                HStack {
                    HStack(spacing: 4) {
                        Circle().fill(pal.amber).frame(width: 6.5, height: 6.5)
                        Text("IO ").foregroundStyle(pal.textSecondary) + Text(String(format: "%.1f", vm.ioMsPerTok)).fontWeight(.semibold).foregroundStyle(pal.textPrimary)
                    }
                    Spacer()
                    HStack(spacing: 4) {
                        Circle().fill(pal.accent).frame(width: 6.5, height: 6.5)
                        Text("GPU ").foregroundStyle(pal.textSecondary) + Text(String(format: "%.1f", vm.gpuMsPerTok)).fontWeight(.semibold).foregroundStyle(pal.textPrimary)
                    }
                    Spacer()
                    HStack(spacing: 4) {
                        Circle().fill(pal.purple).frame(width: 6.5, height: 6.5)
                        Text("MTP ").foregroundStyle(pal.textSecondary) + Text(String(format: "%.1f", vm.mtpMsPerTok)).fontWeight(.semibold).foregroundStyle(pal.textPrimary)
                    }
                }
                .font(.system(size: 11.5).monospacedDigit())
            }

            // 2x2 Compact Metrics Grid
            LazyVGrid(columns: [GridItem(.flexible(), spacing: 8), GridItem(.flexible(), spacing: 8)], spacing: 8) {
                miniStatCard(
                    label: "Cache Hit",
                    value: vm.cacheHitPct > 0 ? String(format: "%.1f%%", vm.cacheHitPct) : "-",
                    valueColor: pal.textPrimary,
                    tipTitle: "Expert Cache Hit Rate",
                    tipBody: "Share of needed MoE experts already resident in fast RAM, skipping NVMe SSD reads. Larger cache slots increase this rate."
                )
                miniStatCard(
                    label: "MTP Accept",
                    value: vm.mtpAcceptPct > 0 ? String(format: "%.1f%%", vm.mtpAcceptPct) : "-",
                    valueColor: pal.textPrimary,
                    tipTitle: "Draft Acceptance Rate",
                    tipBody: "How often the main model agreed with the fast MTP draft head. Higher acceptance emits more exact tokens per GPU pass."
                )
                miniStatCard(
                    label: "Autotuner",
                    value: "T=\(vm.mtpDraftsNow + 1) · K=\(vm.prefetchKNow)",
                    valueColor: pal.textPrimary,
                    tipTitle: "Online Autotuner (T and K)",
                    tipBody: "Active batch size T (tokens checked per step) and lookahead prefetch depth K (next-layer experts preloaded from SSD). Updates only when a gain beats 2 standard errors."
                )
                miniStatCard(
                    label: "Policy · Thermal",
                    value: "\(vm.cacheIsLRU ? "LRU" : "LFU") · \(vm.thermalLabel)",
                    valueColor: vm.thermalState == 0 ? pal.green : pal.amber,
                    tipTitle: "Cache Policy and Thermal State",
                    tipBody: "LFU keeps the most frequent experts when RAM is tighter than one step's working set; LRU keeps the most recent when the cache is large. Thermal shows macOS sensor state."
                )
                miniStatCard(
                    label: "Prefill · Prefix",
                    value: vm.prefillTokS > 0 ? String(format: "%.0f/s · %d", vm.prefillTokS, vm.prefixCacheHits) : "-",
                    valueColor: pal.textPrimary,
                    tipTitle: "Wide Batched Prefill and Prefix Cache",
                    tipBody: "Prompt reading speed using 32x32 MMA GEMM and expert-grouped MoE (up to 128 tokens per pass), plus count of instant prefix state cache hits."
                )
                miniStatCard(
                    label: "FlashHead · KV",
                    value: "\(vm.draftVocabSize > 0 ? "\(vm.draftVocabSize / 1000)K" : "Full") · \(vm.kvQ8Active ? "Q8" : "BF16")",
                    valueColor: pal.textPrimary,
                    tipTitle: "Dynamic FlashHead and KV Precision",
                    tipBody: "Active script-aware vocabulary rows scanned by the MTP draft head (0 extra RAM, lossless verification on full vocab), and attention KV cache precision (Q8 halves KV RAM)."
                )
            }

            }

            // Context Footer + 1-click Copy Telemetry
            HStack(spacing: 6) {
                HStack(spacing: 5) {
                    Text("Context")
                        .font(.system(size: 11.5, weight: .semibold))
                        .foregroundStyle(pal.textSecondary)
                    InfoTip(
                        title: "Active KV Context",
                        explanation: "Tokens currently held in attention KV cache and recurrent GDN state for this conversation. Follow-up messages continue immediately without re-processing earlier turns."
                    )
                }
                Spacer()
                Text("\(vm.contextUsed) / \(vm.contextLimit) tok")
                    .font(.system(size: 11.5).monospacedDigit())
                    .foregroundStyle(pal.textSecondary)
                MacIconButton(systemName: "doc.on.doc", size: 24, iconSize: 11, tooltip: "Copy telemetry report") {
                    vm.copyTelemetryReport()
                }
            }
            .padding(.horizontal, 4)
        }
    }

    // MARK: - TUNE TAB

    private var tuneTab: some View {
        VStack(spacing: 12) {
            if vm.needsReload {
                HStack(spacing: 8) {
                    Text("Engine reload needed")
                        .font(.system(size: 12, weight: .medium))
                        .foregroundStyle(pal.amber)
                    Spacer()
                    Button("Apply") {
                        vm.loadActiveModel()
                    }
                    .buttonStyle(.borderedProminent)
                    .controlSize(.small)
                }
                .padding(10)
                .background(RoundedRectangle(cornerRadius: 10, style: .continuous).fill(pal.amberSoft))
            }

            // Autotuner & Speculative Decoding
            inspectorCard {
                HStack {
                    HStack(spacing: 5) {
                        Text("Autotuner (2·SE)")
                            .font(.system(size: 13, weight: .medium))
                            .foregroundStyle(pal.textPrimary)
                        InfoTip(
                            title: "Online Autotuner (2·SE)",
                            explanation: "Continuously measures live ms/token and picks the fastest draft count (T) and SSD prefetch depth (K) for your current text and hardware. Turn off to tune manually."
                        )
                    }
                    Spacer()
                    Toggle("", isOn: Binding(
                        get: { vm.settings.autoTune },
                        set: { newVal in
                            withAnimation(.spring(response: 0.28, dampingFraction: 0.90)) {
                                vm.settings.autoTune = newVal
                            }
                            vm.saveSettings()
                        }
                    ))
                    .toggleStyle(.switch)
                    .labelsHidden()
                    .controlSize(.small)
                }

                if !vm.settings.autoTune {
                    VStack(spacing: 10) {
                    Rectangle().fill(pal.hairline).frame(height: 0.5)

                    HStack {
                        HStack(spacing: 5) {
                            Text("Drafts")
                                .font(.system(size: 12, weight: .medium))
                                .foregroundStyle(pal.textSecondary)
                            InfoTip(
                                title: "Manual MTP Drafts",
                                explanation: "How many speculative tokens to verify per pass (1 to 3). 1 draft (T=2) minimizes SSD reads; 2 or 3 can speed up predictable code when RAM cache is large."
                            )
                        }
                        Spacer()
                        Picker("", selection: Binding(
                            get: { vm.settings.manualDrafts },
                            set: { vm.settings.manualDrafts = $0; vm.saveSettings() }
                        )) {
                            Text("1").tag(1)
                            Text("2").tag(2)
                            Text("3").tag(3)
                        }
                        .pickerStyle(.segmented)
                        .labelsHidden()
                        .frame(width: 112)
                    }

                    VStack(alignment: .leading, spacing: 5) {
                        HStack {
                            HStack(spacing: 5) {
                                Text("Prefetch K")
                                    .font(.system(size: 12, weight: .medium))
                                    .foregroundStyle(pal.textSecondary)
                                InfoTip(
                                    title: "Cross-Layer Prefetch K",
                                    explanation: "How many predicted experts for layer L+1 to preload from NVMe while GPU computes layer L. 0 disables lookahead; 6 to 9 is typical on Apple Silicon."
                                )
                            }
                            Spacer()
                            Text("\(vm.settings.manualPrefetchK)")
                                .font(.system(size: 11.5, weight: .semibold).monospacedDigit())
                                .foregroundStyle(pal.textSecondary)
                                .padding(.horizontal, 7)
                                .padding(.vertical, 1.5)
                                .background(Capsule().fill(pal.subtle))
                        }
                        Slider(
                            value: Binding(
                                get: { Double(vm.settings.manualPrefetchK) },
                                set: { vm.settings.manualPrefetchK = Int($0); vm.saveSettings() }
                            ),
                            in: 0...12,
                            step: 1
                        )
                    }
                    }
                    .transition(.opacity.combined(with: .move(edge: .top)))
                }

                Rectangle().fill(pal.hairline).frame(height: 0.5)

                HStack {
                    HStack(spacing: 5) {
                        Text("MTP Speculative")
                            .font(.system(size: 13, weight: .medium))
                            .foregroundStyle(pal.textPrimary)
                        InfoTip(
                            title: "Multi-Token Prediction (MTP)",
                            explanation: "Uses the model's built-in fast draft head to verify multiple tokens in one forward pass, speeding up decode with identical greedy output."
                        )
                    }
                    Spacer()
                    Toggle("", isOn: Binding(
                        get: { vm.settings.mtpEnabled },
                        set: { vm.settings.mtpEnabled = $0; vm.saveSettings() }
                    ))
                    .toggleStyle(.switch)
                    .labelsHidden()
                    .controlSize(.small)
                }

                Rectangle().fill(pal.hairline).frame(height: 0.5)

                HStack {
                    HStack(spacing: 5) {
                        Text("Turbo Tail Skip")
                            .font(.system(size: 13, weight: .medium))
                            .foregroundStyle(pal.textPrimary)
                        InfoTip(
                            title: "Turbo Tail Skip (Decode-Only)",
                            explanation: "Skips SSD reads for missed low-rank tail experts (ranks 7 and 8) during decode without renormalizing weights. Boosts speed ~20-25% with minimal KL impact; turn off for 100% exact routing."
                        )
                    }
                    Spacer()
                    Toggle("", isOn: Binding(
                        get: { vm.settings.turboTailSkip },
                        set: { vm.settings.turboTailSkip = $0; vm.saveSettings() }
                    ))
                    .toggleStyle(.switch)
                    .labelsHidden()
                    .controlSize(.small)
                }
            }

            // Memory Governor Card
            inspectorCard {
                HStack {
                    HStack(spacing: 5) {
                        Text("Memory Governor")
                            .font(.system(size: 13, weight: .medium))
                            .foregroundStyle(pal.textPrimary)
                        InfoTip(
                            title: "Live Memory Governor",
                            explanation: "Dynamically adjusts expert cache slots to fit spare RAM without pushing other apps into swap. Turn off to hold a fixed number of slots."
                        )
                    }
                    Spacer()
                    Toggle("", isOn: Binding(
                        get: { vm.settings.governorEnabled },
                        set: { vm.settings.governorEnabled = $0; vm.saveSettings() }
                    ))
                    .toggleStyle(.switch)
                    .labelsHidden()
                    .controlSize(.small)
                }

                Rectangle().fill(pal.hairline).frame(height: 0.5)

                VStack(alignment: .leading, spacing: 7) {
                    let resBase = (vm.activeModel?.residentGiB ?? vm.residentGiB) + 0.12
                    let estPeak = resBase + Double(vm.settings.cacheCapSlots) * 0.0016875
                    HStack {
                        HStack(spacing: 5) {
                            Text(vm.settings.governorEnabled ? "RAM Ceiling" : "Fixed Cache")
                                .font(.system(size: 12, weight: .medium))
                                .foregroundStyle(pal.textSecondary)
                            InfoTip(
                                title: "RAM Ceiling and Cache Slots",
                                explanation: "Maximum expert cache capacity in RAM (~1.7 MB per slot). Pick a RAM target preset or drag the slider to keep total footprint inside 2-3 GiB with zero swap."
                            )
                        }
                        Spacer()
                        Text(String(format: "%d · ~%.1f GiB", vm.settings.cacheCapSlots, estPeak))
                            .font(.system(size: 11.5, weight: .semibold).monospacedDigit())
                            .foregroundStyle(pal.textSecondary)
                            .padding(.horizontal, 7)
                            .padding(.vertical, 1.5)
                            .background(Capsule().fill(pal.subtle))
                    }
                    HStack(spacing: 5) {
                        let presets: [(String, Double)] = [("2.5G", 2.5), ("3.0G", 3.0), ("4.0G", 4.0), ("Max", 6.0)]
                        ForEach(presets, id: \.0) { label, targetGiB in
                            let rawSlots = Int(((targetGiB - resBase) / 0.0016875).rounded(.down))
                            let snapped = max(128, min(2048, (rawSlots / 128) * 128))
                            let isActive = vm.settings.cacheCapSlots == snapped
                            Button(label) {
                                vm.settings.cacheCapSlots = snapped
                                vm.saveSettings()
                            }
                            .buttonStyle(.plain)
                            .font(.system(size: 11, weight: isActive ? .semibold : .medium).monospacedDigit())
                            .foregroundStyle(isActive ? pal.accent : pal.textSecondary)
                            .frame(maxWidth: .infinity)
                            .padding(.vertical, 4)
                            .background(
                                RoundedRectangle(cornerRadius: 7, style: .continuous)
                                    .fill(isActive ? pal.accentSoft : pal.subtle)
                            )
                        }
                    }
                    Slider(
                        value: Binding(
                            get: { Double(vm.settings.cacheCapSlots) },
                            set: { vm.settings.cacheCapSlots = Int($0); vm.saveSettings() }
                        ),
                        in: 128...2048,
                        step: 128
                    )
                }
            }

            // Context & System Prompt
            inspectorCard {
                HStack {
                    HStack(spacing: 5) {
                        Text("Context Limit")
                            .font(.system(size: 12.5, weight: .medium))
                            .foregroundStyle(pal.textPrimary)
                        InfoTip(
                            title: "Context Window Limit",
                            explanation: "Maximum conversation length in tokens allocated for the attention KV cache. Larger limits allow longer chats at a modest RAM cost."
                        )
                    }
                    Spacer()
                    Picker("", selection: Binding(
                        get: { vm.settings.maxSeq },
                        set: { vm.settings.maxSeq = $0; vm.saveSettings() }
                    )) {
                        Text("2K").tag(2048)
                        Text("4K").tag(4096)
                        Text("8K").tag(8192)
                    }
                    .pickerStyle(.segmented)
                    .labelsHidden()
                    .frame(width: 126)
                }

                Rectangle().fill(pal.hairline).frame(height: 0.5)

                HStack {
                    HStack(spacing: 5) {
                        Text("KV Cache")
                            .font(.system(size: 12.5, weight: .medium))
                            .foregroundStyle(pal.textPrimary)
                        InfoTip(
                            title: "Attention KV Cache Precision",
                            explanation: "Q8 stores attention K/V in per-position INT8 using zero-barrier 8-simdgroup Split-KV FlashAttention, halving KV RAM and accelerating long contexts. Switch to BF16 for exact 16-bit KV."
                        )
                    }
                    Spacer()
                    Picker("", selection: Binding(
                        get: { vm.settings.kvQ8 },
                        set: { vm.settings.kvQ8 = $0; vm.saveSettings() }
                    )) {
                        Text("Q8").tag(true)
                        Text("BF16").tag(false)
                    }
                    .pickerStyle(.segmented)
                    .labelsHidden()
                    .frame(width: 112)
                }

                Rectangle().fill(pal.hairline).frame(height: 0.5)

                HStack {
                    HStack(spacing: 5) {
                        Text("LoRA Adapter")
                            .font(.system(size: 12.5, weight: .medium))
                            .foregroundStyle(pal.textPrimary)
                        InfoTip(
                            title: "Load-Time LoRA Merge",
                            explanation: "Merges any MLX or HuggingFace PEFT LoRA adapter directly into quantized resident weights at model load time with zero extra RAM and zero runtime slowdown."
                        )
                    }
                    Spacer()
                    if vm.settings.loraPath.isEmpty {
                        Button("Select...") {
                            vm.pickLoraAdapter()
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                    } else {
                        HStack(spacing: 4) {
                            Text(URL(fileURLWithPath: vm.settings.loraPath).lastPathComponent)
                                .font(.system(size: 11, weight: .medium))
                                .foregroundStyle(pal.accent)
                                .lineLimit(1)
                                .truncationMode(.middle)
                                .frame(maxWidth: 110, alignment: .trailing)
                            MacIconButton(systemName: "xmark", size: 20, iconSize: 9, tooltip: "Remove LoRA adapter") {
                                vm.clearLoraAdapter()
                            }
                        }
                    }
                }

                Rectangle().fill(pal.hairline).frame(height: 0.5)

                VStack(alignment: .leading, spacing: 6) {
                    HStack(spacing: 5) {
                        Text("System Prompt")
                            .font(.system(size: 12, weight: .medium))
                            .foregroundStyle(pal.textSecondary)
                        InfoTip(
                            title: "System Prompt",
                            explanation: "Standing instructions for tone, language, or role injected at the start of every new conversation alongside active Memory facts."
                        )
                    }
                    TextEditor(text: Binding(
                        get: { vm.settings.systemPrompt },
                        set: { vm.settings.systemPrompt = $0; vm.saveSettings() }
                    ))
                    .font(.system(size: 12))
                    .foregroundStyle(pal.textPrimary)
                    .frame(height: 64)
                    .scrollContentBackground(.hidden)
                    .padding(6)
                    .background(RoundedRectangle(cornerRadius: 8, style: .continuous).fill(pal.subtle))
                    .overlay(RoundedRectangle(cornerRadius: 8, style: .continuous).stroke(pal.hairline, lineWidth: 0.6))
                }
            }

            // Actions
            HStack(spacing: 8) {
                MacActionButton(title: "Copy Stats") {
                    vm.copyTelemetryReport()
                }
                MacActionButton(title: vm.engineLoaded ? "Unload" : "Load", prominent: !vm.engineLoaded) {
                    if vm.engineLoaded { vm.unloadModel() } else { vm.loadActiveModel() }
                }
            }
        }
    }

    // MARK: - MEMORY TAB

    private var memoryTab: some View {
        VStack(spacing: 12) {
            inspectorCard {
                HStack {
                    HStack(spacing: 5) {
                        Text("Persistent Memory")
                            .font(.system(size: 13, weight: .medium))
                            .foregroundStyle(pal.textPrimary)
                        InfoTip(
                            title: "Persistent Memory",
                            explanation: "Short facts about you and your preferences stored locally. Enabled facts are automatically included in new chats so you do not have to repeat context."
                        )
                    }
                    Spacer()
                    Toggle("", isOn: Binding(
                        get: { vm.settings.memoryEnabled },
                        set: { vm.settings.memoryEnabled = $0; vm.saveSettings() }
                    ))
                    .toggleStyle(.switch)
                    .labelsHidden()
                    .controlSize(.small)
                }
            }

            HStack(spacing: 6) {
                TextField("Add memory fact...", text: $newMemoryText)
                    .textFieldStyle(.plain)
                    .font(.system(size: 12.5))
                    .foregroundStyle(pal.textPrimary)
                    .padding(.horizontal, 10)
                    .frame(height: 30)
                    .background(RoundedRectangle(cornerRadius: 8, style: .continuous).fill(pal.elevated))
                    .overlay(RoundedRectangle(cornerRadius: 8, style: .continuous).stroke(pal.hairline, lineWidth: 0.7))
                    .onSubmit {
                        vm.addMemory(newMemoryText)
                        newMemoryText = ""
                    }

                MacActionButton(
                    title: "Add",
                    prominent: true,
                    disabled: newMemoryText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                ) {
                    vm.addMemory(newMemoryText)
                    newMemoryText = ""
                }
                .frame(width: 56)
            }

            if vm.memories.isEmpty {
                Text("No saved facts yet")
                    .font(.system(size: 12))
                    .foregroundStyle(pal.textTertiary)
                    .padding(.top, 18)
            } else {
                VStack(spacing: 7) {
                    ForEach(vm.memories) { fact in
                        let isHov = hoveredMemId == fact.id
                        HStack(alignment: .top, spacing: 8) {
                            Button {
                                vm.toggleMemory(fact.id)
                            } label: {
                                Image(systemName: fact.enabled ? "checkmark.circle.fill" : "circle")
                                    .font(.system(size: 13))
                                    .foregroundStyle(fact.enabled ? pal.accent : pal.textTertiary)
                            }
                            .buttonStyle(.plain)
                            .padding(.top, 1)

                            Text(fact.text)
                                .font(.system(size: 12.5))
                                .foregroundStyle(fact.enabled ? pal.textPrimary : pal.textTertiary)
                                .lineSpacing(2)
                                .frame(maxWidth: .infinity, alignment: .leading)

                            Button {
                                vm.deleteMemory(fact.id)
                            } label: {
                                Image(systemName: "xmark")
                                    .font(.system(size: 10, weight: .semibold))
                                    .foregroundStyle(isHov ? pal.textSecondary : pal.textTertiary)
                            }
                            .buttonStyle(.plain)
                            .opacity(isHov ? 1.0 : 0.45)
                            .padding(.top, 2)
                        }
                        .padding(9)
                        .background(RoundedRectangle(cornerRadius: 9, style: .continuous).fill(isHov ? pal.subtleHover : pal.subtle))
                        .onHover { hoveredMemId = $0 ? fact.id : (hoveredMemId == fact.id ? nil : hoveredMemId) }
                        .animation(.easeOut(duration: 0.11), value: isHov)
                    }
                }
            }
        }
    }

    // MARK: - Helpers

    private func inspectorCard<Content: View>(@ViewBuilder content: () -> Content) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            content()
        }
        .padding(12)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(RoundedRectangle(cornerRadius: 12, style: .continuous).fill(pal.elevated))
        .overlay(RoundedRectangle(cornerRadius: 12, style: .continuous).stroke(pal.hairline, lineWidth: 0.6))
        .shadow(color: pal.cardShadow, radius: 6, y: 2)
    }

    private func miniStatCard(label: String, value: String, valueColor: Color, tipTitle: String, tipBody: String) -> some View {
        VStack(alignment: .leading, spacing: 5) {
            HStack(spacing: 4) {
                Text(label)
                    .font(.system(size: 11, weight: .semibold))
                    .foregroundStyle(pal.textSecondary)
                    .lineLimit(1)
                InfoTip(title: tipTitle, explanation: tipBody)
            }
            Text(value)
                .font(.system(size: 14.5, weight: .semibold).monospacedDigit())
                .foregroundStyle(valueColor)
                .lineLimit(1)
                .minimumScaleFactor(0.82)
        }
        .padding(10)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(RoundedRectangle(cornerRadius: 10, style: .continuous).fill(pal.elevated))
        .overlay(RoundedRectangle(cornerRadius: 10, style: .continuous).stroke(pal.hairline, lineWidth: 0.6))
        .shadow(color: pal.cardShadow, radius: 4, y: 1)
    }
}
