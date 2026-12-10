import SwiftUI

struct InspectorView: View {
    @ObservedObject var vm: UndertowViewModel
    @State private var newMemoryText = ""

    var body: some View {
        VStack(spacing: 0) {
            // Inspector Header with Segmented Tabs
            HStack(spacing: 8) {
                Picker("", selection: $vm.inspectorTab) {
                    ForEach(InspectorTab.allCases, id: \.self) { tab in
                        Text(tab.rawValue).tag(tab)
                    }
                }
                .pickerStyle(.segmented)
                .labelsHidden()

                Button {
                    withAnimation(.spring(response: 0.30, dampingFraction: 0.90)) {
                        vm.inspectorOpen = false
                    }
                } label: {
                    Image(systemName: "xmark")
                        .font(.system(size: 11, weight: .semibold))
                        .foregroundStyle(.secondary)
                        .frame(width: 24, height: 24)
                        .background(Circle().fill(Color.primary.opacity(0.06)))
                }
                .buttonStyle(PressScaleButtonStyle())
            }
            .padding(.horizontal, 14)
            .frame(height: 52)

            Divider().opacity(0.45)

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
        .background(VisualEffectView(material: .sidebar, blendingMode: .withinWindow))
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
                            .foregroundStyle(.secondary)
                        InfoTip(
                            title: "Decode (tok/s)",
                            explanation: "Скорость генерации ответа в токенах в секунду (примерно 0.75 слова). Учитывает и GPU, и подгрузку экспертов с SSD, и проверку черновиков MTP."
                        )
                    }
                    Spacer()
                    if vm.tokPerStep > 0 {
                        Text(String(format: "%.2f tok/step", vm.tokPerStep))
                            .font(.system(size: 11.5, weight: .semibold).monospacedDigit())
                            .foregroundStyle(.green)
                    }
                }

                HStack(alignment: .bottom) {
                    HStack(alignment: .firstTextBaseline, spacing: 4) {
                        Text(vm.decodeTokS > 0 ? String(format: "%.1f", vm.decodeTokS) : "-")
                            .font(.system(size: 28, weight: .semibold).monospacedDigit())
                        Text("tok/s")
                            .font(.system(size: 12, weight: .medium))
                            .foregroundStyle(.secondary)
                    }
                    Spacer()
                    SparklineView(values: vm.sparkline)
                        .frame(width: 112, height: 30)
                }
            }

            // Memory Governor Card
            inspectorCard {
                HStack {
                    HStack(spacing: 5) {
                        Text("Memory Governor")
                            .font(.system(size: 11.5, weight: .semibold))
                            .foregroundStyle(.secondary)
                        InfoTip(
                            title: "Memory Governor",
                            explanation: "Живой менеджер памяти: сам расширяет кэш экспертов в свободной RAM для скорости и мгновенно возвращает память macOS через MADV_FREE_REUSABLE, если другие приложения начинают вытесняться в сжатие или своп."
                        )
                    }
                    Spacer()
                    let statusText = vm.settings.governorEnabled ? (vm.activeSlots < vm.capSlots ? "Adaptive" : "Full") : "Fixed"
                    Text(statusText)
                        .font(.system(size: 10.5, weight: .semibold))
                        .foregroundStyle(vm.settings.governorEnabled ? Color.green : Color.secondary)
                        .padding(.horizontal, 7)
                        .padding(.vertical, 2)
                        .background(Capsule().fill((vm.settings.governorEnabled ? Color.green : Color.primary).opacity(0.12)))
                }

                GovernorBarView(
                    residentGiB: vm.residentGiB,
                    activeSlots: vm.activeSlots,
                    capSlots: vm.capSlots,
                    isShrinking: vm.govShrinks > vm.lastGovShrinkCount
                )

                HStack {
                    HStack(spacing: 4) {
                        Circle().fill(Color.accentColor).frame(width: 6, height: 6)
                        Text(String(format: "Res %.2f GiB", vm.residentGiB))
                    }
                    Spacer()
                    HStack(spacing: 4) {
                        Circle().fill(Color.green).frame(width: 6, height: 6)
                        Text("\(vm.activeSlots)/\(vm.capSlots) slots")
                    }
                }
                .font(.system(size: 11).monospacedDigit())
                .foregroundStyle(.secondary)

                HStack {
                    Text(String(format: "Footprint %.2f GiB", vm.footprintGiB))
                    Spacer()
                    Text("↑\(vm.govGrows)  ↓\(vm.govShrinks)")
                }
                .font(.system(size: 11).monospacedDigit())
                .foregroundStyle(.tertiary)
            }

            // Per-Token Latency Split Card
            inspectorCard {
                let totalMs = vm.ioMsPerTok + vm.gpuMsPerTok + vm.mtpMsPerTok
                HStack {
                    HStack(spacing: 5) {
                        Text("Per-Token Split")
                            .font(.system(size: 11.5, weight: .semibold))
                            .foregroundStyle(.secondary)
                        InfoTip(
                            title: "Раскладка времени на токен",
                            explanation: "Показывает, куда уходит время каждого токена: IO это чтение редких экспертов с SSD, GPU это матричные вычисления на чипе, MTP это быстрая голова спекулятивного предсказания."
                        )
                    }
                    Spacer()
                    Text(totalMs > 0 ? String(format: "%.1f ms", totalMs) : "-")
                        .font(.system(size: 11.5).monospacedDigit())
                        .foregroundStyle(.secondary)
                }

                LatencySplitBarView(ioMs: vm.ioMsPerTok, gpuMs: vm.gpuMsPerTok, mtpMs: vm.mtpMsPerTok)

                HStack {
                    HStack(spacing: 4) {
                        Circle().fill(Color.orange).frame(width: 6, height: 6)
                        Text(String(format: "IO %.1f", vm.ioMsPerTok))
                    }
                    Spacer()
                    HStack(spacing: 4) {
                        Circle().fill(Color.accentColor).frame(width: 6, height: 6)
                        Text(String(format: "GPU %.1f", vm.gpuMsPerTok))
                    }
                    Spacer()
                    HStack(spacing: 4) {
                        Circle().fill(Color.purple).frame(width: 6, height: 6)
                        Text(String(format: "MTP %.1f", vm.mtpMsPerTok))
                    }
                }
                .font(.system(size: 11).monospacedDigit())
                .foregroundStyle(.secondary)
            }

            // 2x2 Compact Metrics Grid
            LazyVGrid(columns: [GridItem(.flexible(), spacing: 8), GridItem(.flexible(), spacing: 8)], spacing: 8) {
                miniStatCard(
                    label: "Cache Hit",
                    value: vm.cacheHitPct > 0 ? String(format: "%.1f%%", vm.cacheHitPct) : "-",
                    tipTitle: "Cache Hit (Попадания в RAM)",
                    tipBody: "Доля экспертов MoE, которые уже лежали в быстрой RAM и не потребовали чтения с SSD. Чем больше слотов кэша, тем выше этот процент."
                )
                miniStatCard(
                    label: "MTP Accept",
                    value: vm.mtpAcceptPct > 0 ? String(format: "%.1f%%", vm.mtpAcceptPct) : "-",
                    tipTitle: "MTP Accept (Принятие черновиков)",
                    tipBody: "Как часто основная модель соглашалась с предсказанием головы MTP. Высокий процент означает больше токенов за один проход GPU без потери качества."
                )
                miniStatCard(
                    label: "Autotuner",
                    value: "T=\(vm.mtpDraftsNow + 1) · K=\(vm.prefetchKNow)",
                    tipTitle: "Autotuner (T и K)",
                    tipBody: "Текущие рабочие параметры: T это сколько токенов проверяется за шаг, K это сколько экспертов следующего слоя подгружается с диска заранее. Автотюнер меняет их сам только при доказанном выигрыше >2 SE."
                )
                miniStatCard(
                    label: "Policy · Thermal",
                    value: "\(vm.cacheIsLRU ? "LRU" : "LFU") · \(vm.thermalLabel)",
                    tipTitle: "Политика кэша и нагрев",
                    tipBody: "LFU хранит самых частых экспертов (лучше при тесной памяти), LRU хранит самых свежих (быстрее при большом кэше). Движок переключает их сам по размеру рабочего набора. Справа тепловой статус Mac."
                )
            }

            HStack {
                HStack(spacing: 5) {
                    Text("Context")
                        .font(.system(size: 11.5, weight: .semibold))
                        .foregroundStyle(.secondary)
                    InfoTip(
                        title: "Контекст диалога",
                        explanation: "Сколько токенов текущего чата сейчас лежит в KV-кэше и рекуррентном состоянии GDN. Повторные вопросы в том же чате продолжаются мгновенно без пересчёта истории."
                    )
                }
                Spacer()
                Text("\(vm.contextUsed) / \(vm.contextLimit) tok")
                    .font(.system(size: 11.5).monospacedDigit())
                    .foregroundStyle(.secondary)
            }
            .padding(.horizontal, 4)
        }
    }

    // MARK: - TUNE TAB

    private var tuneTab: some View {
        VStack(spacing: 12) {
            if vm.needsReload {
                HStack(spacing: 8) {
                    Text("Reload required")
                        .font(.system(size: 12, weight: .medium))
                        .foregroundStyle(.orange)
                    Spacer()
                    Button("Apply") {
                        vm.loadActiveModel()
                    }
                    .buttonStyle(.borderedProminent)
                    .controlSize(.small)
                }
                .padding(10)
                .background(RoundedRectangle(cornerRadius: 10).fill(Color.orange.opacity(0.12)))
            }

            // Autotuner & Speculative Decoding
            inspectorCard {
                HStack {
                    HStack(spacing: 5) {
                        Text("Autotuner (2·SE)")
                            .font(.system(size: 13, weight: .medium))
                        InfoTip(
                            title: "Онлайн-автотюнер (2·SE)",
                            explanation: "Сам подбирает оптимальные длину черновика (T) и глубину упреждения (K) по живой скорости на твоём тексте и железе. Выключи, чтобы крутить параметры вручную."
                        )
                    }
                    Spacer()
                    Toggle("", isOn: Binding(
                        get: { vm.settings.autoTune },
                        set: { vm.settings.autoTune = $0; vm.saveSettings() }
                    ))
                    .toggleStyle(.switch)
                    .labelsHidden()
                    .controlSize(.small)
                }

                if !vm.settings.autoTune {
                    Divider().opacity(0.4)

                    HStack {
                        HStack(spacing: 5) {
                            Text("Drafts")
                                .font(.system(size: 12, weight: .medium))
                                .foregroundStyle(.secondary)
                            InfoTip(
                                title: "Глубина черновика MTP",
                                explanation: "Сколько черновых токенов проверять за один проход (1..3). 1 черновик (T=2) экономит чтения с SSD, 2-3 могут ускорить предсказуемый код."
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
                        .frame(width: 110)
                    }

                    VStack(alignment: .leading, spacing: 4) {
                        HStack {
                            HStack(spacing: 5) {
                                Text("Prefetch K")
                                    .font(.system(size: 12, weight: .medium))
                                    .foregroundStyle(.secondary)
                                InfoTip(
                                    title: "Глубина упреждения (Prefetch K)",
                                    explanation: "Сколько вероятных экспертов следующего слоя подгружать с SSD заранее, пока GPU считает текущий слой. 0 отключает упреждение, обычно оптимум 6-9."
                                )
                            }
                            Spacer()
                            Text("\(vm.settings.manualPrefetchK)")
                                .font(.system(size: 11.5, weight: .semibold).monospacedDigit())
                                .foregroundStyle(.secondary)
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

                Divider().opacity(0.4)

                HStack {
                    HStack(spacing: 5) {
                        Text("MTP Speculative")
                            .font(.system(size: 13, weight: .medium))
                        InfoTip(
                            title: "Спекулятивная голова MTP",
                            explanation: "Встроенная быстрая голова предсказания следующего токена. Позволяет проверять сразу несколько токенов за одно чтение весов без потери точности ответа."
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
            }

            // Memory Governor Card
            inspectorCard {
                HStack {
                    HStack(spacing: 5) {
                        Text("Memory Governor")
                            .font(.system(size: 13, weight: .medium))
                        InfoTip(
                            title: "Губернатор памяти",
                            explanation: "Автоматически подстраивает размер кэша экспертов под свободную RAM MacBook и не даёт другим приложениям тормозить из-за свопа. Выключи, чтобы зафиксировать слоты вручную."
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

                Divider().opacity(0.4)

                VStack(alignment: .leading, spacing: 4) {
                    HStack {
                        HStack(spacing: 5) {
                            Text(vm.settings.governorEnabled ? "Cache Ceiling" : "Fixed Slots")
                                .font(.system(size: 12, weight: .medium))
                                .foregroundStyle(.secondary)
                            InfoTip(
                                title: "Потолок слотов кэша",
                                explanation: "Максимум слотов экспертов в RAM (1 слот ~1.7 МБ). 1024 слота ~1.7 ГБ кэша, 2048 слотов ~3.4 ГБ кэша. Больше слотов = меньше обращений к SSD."
                            )
                        }
                        Spacer()
                        Text("\(vm.settings.cacheCapSlots)")
                            .font(.system(size: 11.5, weight: .semibold).monospacedDigit())
                            .foregroundStyle(.secondary)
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
                        InfoTip(
                            title: "Лимит контекста (токены)",
                            explanation: "Максимальная длина одного диалога в памяти KV-кэша. Чем выше лимит, тем длиннее разговор без сброса, ценой небольшого роста RAM."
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

                Divider().opacity(0.4)

                VStack(alignment: .leading, spacing: 6) {
                    HStack(spacing: 5) {
                        Text("System Prompt")
                            .font(.system(size: 12, weight: .medium))
                            .foregroundStyle(.secondary)
                        InfoTip(
                            title: "Системная инструкция",
                            explanation: "Постоянное правило для модели (стиль ответа, язык, роль), которое добавляется в начало каждого нового чата вместе с включённой памятью."
                        )
                    }
                    TextEditor(text: Binding(
                        get: { vm.settings.systemPrompt },
                        set: { vm.settings.systemPrompt = $0; vm.saveSettings() }
                    ))
                    .font(.system(size: 12))
                    .frame(height: 64)
                    .scrollContentBackground(.hidden)
                    .padding(6)
                    .background(RoundedRectangle(cornerRadius: 8).fill(Color.primary.opacity(0.04)))
                    .overlay(RoundedRectangle(cornerRadius: 8).stroke(Color.primary.opacity(0.08), lineWidth: 0.6))
                }
            }

            // Actions
            HStack(spacing: 8) {
                Button {
                    vm.copyTelemetryReport()
                } label: {
                    Text("Copy Stats")
                        .font(.system(size: 12, weight: .medium))
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 7)
                        .background(RoundedRectangle(cornerRadius: 8).fill(Color.primary.opacity(0.06)))
                }
                .buttonStyle(PressScaleButtonStyle())

                Button {
                    if vm.engineLoaded { vm.unloadModel() } else { vm.loadActiveModel() }
                } label: {
                    Text(vm.engineLoaded ? "Unload" : "Load")
                        .font(.system(size: 12, weight: .medium))
                        .foregroundStyle(vm.engineLoaded ? Color.primary : Color.accentColor)
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 7)
                        .background(RoundedRectangle(cornerRadius: 8).fill(Color.primary.opacity(0.06)))
                }
                .buttonStyle(PressScaleButtonStyle())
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
                        InfoTip(
                            title: "Базовая память",
                            explanation: "Короткие факты о тебе и твоих предпочтениях. Все активные факты автоматически подмешиваются в системный контекст новых чатов, чтобы не повторять одно и то же."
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
                    .padding(.horizontal, 10)
                    .padding(.vertical, 7)
                    .background(RoundedRectangle(cornerRadius: 8).fill(Color.primary.opacity(0.05)))
                    .overlay(RoundedRectangle(cornerRadius: 8).stroke(Color.primary.opacity(0.09), lineWidth: 0.6))
                    .onSubmit {
                        vm.addMemory(newMemoryText)
                        newMemoryText = ""
                    }

                Button("Add") {
                    vm.addMemory(newMemoryText)
                    newMemoryText = ""
                }
                .buttonStyle(.borderedProminent)
                .controlSize(.small)
                .disabled(newMemoryText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
            }

            if vm.memories.isEmpty {
                Text("No saved facts yet")
                    .font(.system(size: 12))
                    .foregroundStyle(.tertiary)
                    .padding(.top, 18)
            } else {
                VStack(spacing: 7) {
                    ForEach(vm.memories) { fact in
                        HStack(alignment: .top, spacing: 8) {
                            Button {
                                vm.toggleMemory(fact.id)
                            } label: {
                                Image(systemName: fact.enabled ? "checkmark.circle.fill" : "circle")
                                    .font(.system(size: 13))
                                    .foregroundStyle(fact.enabled ? Color.accentColor : Color.secondary)
                            }
                            .buttonStyle(.plain)
                            .padding(.top, 1)

                            Text(fact.text)
                                .font(.system(size: 12.5))
                                .foregroundStyle(fact.enabled ? .primary : .tertiary)
                                .frame(maxWidth: .infinity, alignment: .leading)

                            Button {
                                vm.deleteMemory(fact.id)
                            } label: {
                                Image(systemName: "xmark")
                                    .font(.system(size: 10, weight: .semibold))
                                    .foregroundStyle(.tertiary)
                            }
                            .buttonStyle(.plain)
                            .padding(.top, 2)
                        }
                        .padding(9)
                        .background(RoundedRectangle(cornerRadius: 9).fill(Color.primary.opacity(0.045)))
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
        .background(RoundedRectangle(cornerRadius: 12).fill(Color(nsColor: .controlBackgroundColor).opacity(0.75)))
        .overlay(RoundedRectangle(cornerRadius: 12).stroke(Color.primary.opacity(0.08), lineWidth: 0.6))
    }

    private func miniStatCard(label: String, value: String, tipTitle: String, tipBody: String) -> some View {
        VStack(alignment: .leading, spacing: 5) {
            HStack(spacing: 4) {
                Text(label)
                    .font(.system(size: 11, weight: .semibold))
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
                InfoTip(title: tipTitle, explanation: tipBody)
            }
            Text(value)
                .font(.system(size: 14.5, weight: .semibold).monospacedDigit())
                .lineLimit(1)
                .minimumScaleFactor(0.85)
        }
        .padding(10)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(RoundedRectangle(cornerRadius: 10).fill(Color(nsColor: .controlBackgroundColor).opacity(0.75)))
        .overlay(RoundedRectangle(cornerRadius: 10).stroke(Color.primary.opacity(0.08), lineWidth: 0.6))
    }
}
