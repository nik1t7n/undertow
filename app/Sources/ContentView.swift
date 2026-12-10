import AppKit
import SwiftUI

struct ContentView: View {
    @ObservedObject var vm: UndertowViewModel
    @FocusState private var searchFocused: Bool
    @FocusState private var composerFocused: Bool
    @State private var showModelPopover = false
    @State private var hoveredThreadId: UUID? = nil
    @State private var hoveredMsgId: UUID? = nil

    var body: some View {
        HStack(spacing: 0) {
            if vm.sidebarOpen {
                sidebarView
                    .transition(.move(edge: .leading).combined(with: .opacity))
            }

            mainCanvas

            if vm.inspectorOpen {
                Divider().opacity(0.4)
                InspectorView(vm: vm)
                    .transition(.move(edge: .trailing).combined(with: .opacity))
            }
        }
        .frame(minWidth: 860, minHeight: 580)
        .preferredColorScheme(vm.settings.theme.colorScheme)
        .sheet(isPresented: $vm.showAddModelSheet) {
            addModelSheet
        }
        .onReceive(NotificationCenter.default.publisher(for: .utowFocusSearch)) { _ in
            if !vm.sidebarOpen {
                withAnimation(.spring(response: 0.30, dampingFraction: 0.90)) { vm.sidebarOpen = true }
            }
            searchFocused = true
        }
    }

    // MARK: - Left Translucent Sidebar

    private var sidebarView: some View {
        VStack(spacing: 0) {
            // Top bar aligned with native macOS traffic lights
            HStack(spacing: 4) {
                Spacer()
                Button {
                    withAnimation(.spring(response: 0.30, dampingFraction: 0.90)) {
                        vm.sidebarOpen = false
                    }
                } label: {
                    Image(systemName: "sidebar.left")
                        .font(.system(size: 13.5, weight: .medium))
                        .foregroundStyle(.secondary)
                        .frame(width: 28, height: 28)
                        .contentShape(Rectangle())
                }
                .buttonStyle(PressScaleButtonStyle())
                .help("Hide Sidebar (⌘S)")

                Button {
                    vm.newChat()
                    composerFocused = true
                } label: {
                    Image(systemName: "square.and.pencil")
                        .font(.system(size: 13.5, weight: .medium))
                        .foregroundStyle(.secondary)
                        .frame(width: 28, height: 28)
                        .contentShape(Rectangle())
                }
                .buttonStyle(PressScaleButtonStyle())
                .help("New Chat (⌘N)")
            }
            .padding(.horizontal, 12)
            .frame(height: 46)

            // Search box
            HStack(spacing: 6) {
                Image(systemName: "magnifyingglass")
                    .font(.system(size: 11.5, weight: .medium))
                    .foregroundStyle(.tertiary)
                TextField("Search chats", text: $vm.searchQuery)
                    .textFieldStyle(.plain)
                    .font(.system(size: 12.5))
                    .focused($searchFocused)
                if !vm.searchQuery.isEmpty {
                    Button { vm.searchQuery = "" } label: {
                        Image(systemName: "xmark.circle.fill")
                            .font(.system(size: 11))
                            .foregroundStyle(.tertiary)
                    }
                    .buttonStyle(.plain)
                } else {
                    Text("⌘K")
                        .font(.system(size: 10, design: .monospaced))
                        .foregroundStyle(.tertiary)
                        .padding(.horizontal, 4)
                        .padding(.vertical, 1)
                        .background(RoundedRectangle(cornerRadius: 4).fill(Color.primary.opacity(0.06)))
                }
            }
            .padding(.horizontal, 9)
            .frame(height: 29)
            .background(RoundedRectangle(cornerRadius: 8).fill(Color.primary.opacity(0.055)))
            .overlay(RoundedRectangle(cornerRadius: 8).stroke(Color.primary.opacity(0.08), lineWidth: 0.5))
            .padding(.horizontal, 12)
            .padding(.bottom, 8)

            // Grouped threads
            ScrollView {
                LazyVStack(alignment: .leading, spacing: 2) {
                    ForEach(groupedThreads, id: \.0) { groupTitle, items in
                        Text(groupTitle)
                            .font(.system(size: 11, weight: .semibold))
                            .foregroundStyle(.tertiary)
                            .padding(.horizontal, 10)
                            .padding(.top, 10)
                            .padding(.bottom, 3)

                        ForEach(items) { thread in
                            threadRow(thread)
                        }
                    }
                }
                .padding(.horizontal, 8)
                .padding(.bottom, 12)
            }

            Divider().opacity(0.45)

            // Footer: Memory & Models
            VStack(spacing: 2) {
                Button {
                    withAnimation(.spring(response: 0.30, dampingFraction: 0.90)) {
                        vm.inspectorTab = .memory
                        vm.inspectorOpen = true
                    }
                } label: {
                    HStack {
                        Label("Memory", systemImage: "brain")
                            .font(.system(size: 12.5, weight: .medium))
                            .foregroundStyle(.secondary)
                        Spacer()
                        let enabledCount = vm.memories.filter(\.enabled).count
                        Text(vm.settings.memoryEnabled ? "\(enabledCount)" : "Off")
                            .font(.system(size: 10.5, weight: .semibold).monospacedDigit())
                            .foregroundStyle(vm.settings.memoryEnabled ? Color.green : Color.secondary)
                            .padding(.horizontal, 7)
                            .padding(.vertical, 1.5)
                            .background(Capsule().fill((vm.settings.memoryEnabled ? Color.green : Color.primary).opacity(0.12)))
                    }
                    .padding(.horizontal, 9)
                    .padding(.vertical, 7)
                    .contentShape(Rectangle())
                }
                .buttonStyle(PressScaleButtonStyle(scale: 0.98))

                Button {
                    vm.showAddModelSheet = true
                } label: {
                    HStack {
                        Label("Models", systemImage: "cpu")
                            .font(.system(size: 12.5, weight: .medium))
                            .foregroundStyle(.secondary)
                        Spacer()
                        Text("\(vm.models.count)")
                            .font(.system(size: 10.5, weight: .semibold).monospacedDigit())
                            .foregroundStyle(.secondary)
                            .padding(.horizontal, 7)
                            .padding(.vertical, 1.5)
                            .background(Capsule().fill(Color.primary.opacity(0.07)))
                    }
                    .padding(.horizontal, 9)
                    .padding(.vertical, 7)
                    .contentShape(Rectangle())
                }
                .buttonStyle(PressScaleButtonStyle(scale: 0.98))
            }
            .padding(8)
        }
        .frame(width: 248)
        .background(VisualEffectView(material: .sidebar, blendingMode: .behindWindow))
        .overlay(alignment: .trailing) {
            Rectangle().fill(Color.primary.opacity(0.08)).frame(width: 0.5)
        }
    }

    private func threadRow(_ thread: ChatThread) -> some View {
        let isActive = thread.id == vm.activeThreadId
        let isHover = hoveredThreadId == thread.id
        return HStack(spacing: 6) {
            Text(thread.title)
                .font(.system(size: 13, weight: isActive ? .medium : .regular))
                .foregroundStyle(.primary)
                .lineLimit(1)
                .truncationMode(.tail)

            Spacer(minLength: 4)

            if isHover {
                Button {
                    vm.deleteThread(thread.id)
                } label: {
                    Image(systemName: "trash")
                        .font(.system(size: 11))
                        .foregroundStyle(.secondary)
                }
                .buttonStyle(.plain)
            } else if let t = thread.lastTokS {
                Text(String(format: "%.1f", t))
                    .font(.system(size: 10.5).monospacedDigit())
                    .foregroundStyle(.tertiary)
            }
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 7)
        .background(
            RoundedRectangle(cornerRadius: 8)
                .fill(isActive ? Color.primary.opacity(0.09) : (isHover ? Color.primary.opacity(0.045) : Color.clear))
        )
        .contentShape(Rectangle())
        .onHover { hovering in
            hoveredThreadId = hovering ? thread.id : (hoveredThreadId == thread.id ? nil : hoveredThreadId)
        }
        .onTapGesture {
            vm.selectThread(thread.id)
        }
    }

    private var groupedThreads: [(String, [ChatThread])] {
        let q = vm.searchQuery.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let filtered = vm.threads.filter { t in
            q.isEmpty || t.title.lowercased().contains(q) || t.messages.contains(where: { $0.text.lowercased().contains(q) })
        }
        let cal = Calendar.current
        var today: [ChatThread] = []
        var yesterday: [ChatThread] = []
        var earlier: [ChatThread] = []
        for t in filtered {
            if cal.isDateInToday(t.updatedAt) { today.append(t) }
            else if cal.isDateInYesterday(t.updatedAt) { yesterday.append(t) }
            else { earlier.append(t) }
        }
        var out: [(String, [ChatThread])] = []
        if !today.isEmpty { out.append(("Today", today)) }
        if !yesterday.isEmpty { out.append(("Yesterday", yesterday)) }
        if !earlier.isEmpty { out.append(("Earlier", earlier)) }
        return out
    }

    // MARK: - Center Zen Canvas

    private var mainCanvas: some View {
        ZStack(alignment: .top) {
            Color(nsColor: .textBackgroundColor)
                .ignoresSafeArea()

            // Chat Scroll Stream
            chatStreamView

            // Floating Translucent Top Bar
            topBarView

            // Floating Toast
            if let toast = vm.toastText {
                Text(toast)
                    .font(.system(size: 12, weight: .medium))
                    .foregroundStyle(Color(nsColor: .windowBackgroundColor))
                    .padding(.horizontal, 14)
                    .padding(.vertical, 7)
                    .background(Capsule().fill(Color.primary.opacity(0.88)))
                    .shadow(color: .black.opacity(0.16), radius: 12, y: 4)
                    .padding(.top, 58)
                    .transition(.move(edge: .top).combined(with: .opacity))
                    .zIndex(30)
            }

            // Floating Glass Composer Dock at Bottom
            VStack {
                Spacer()
                composerDock
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    private var topBarView: some View {
        HStack(spacing: 8) {
            if !vm.sidebarOpen {
                // Leave room for native macOS traffic lights
                Spacer().frame(width: 68)
                Button {
                    withAnimation(.spring(response: 0.30, dampingFraction: 0.90)) {
                        vm.sidebarOpen = true
                    }
                } label: {
                    Image(systemName: "sidebar.left")
                        .font(.system(size: 13.5, weight: .medium))
                        .foregroundStyle(.secondary)
                        .frame(width: 28, height: 28)
                }
                .buttonStyle(PressScaleButtonStyle())
            }

            // Anchored Model Switcher Pill
            Button {
                showModelPopover.toggle()
            } label: {
                HStack(spacing: 7) {
                    Circle()
                        .fill(statusDotColor)
                        .frame(width: 7, height: 7)
                    Text(vm.activeModel?.name ?? "No Model")
                        .font(.system(size: 13, weight: .semibold))
                        .foregroundStyle(.primary)
                    Image(systemName: "chevron.down")
                        .font(.system(size: 9.5, weight: .bold))
                        .foregroundStyle(.tertiary)
                }
                .padding(.horizontal, 11)
                .frame(height: 30)
                .background(Capsule().fill(Color.primary.opacity(0.055)))
                .overlay(Capsule().stroke(Color.primary.opacity(0.08), lineWidth: 0.5))
            }
            .buttonStyle(PressScaleButtonStyle())
            .popover(isPresented: $showModelPopover, arrowEdge: .bottom) {
                modelPopoverView
            }

            Spacer()

            // Compact Live Speed + RAM Chip (click -> Progressive Disclosure Inspector)
            Button {
                withAnimation(.spring(response: 0.30, dampingFraction: 0.90)) {
                    if vm.inspectorOpen && vm.inspectorTab == .live {
                        vm.inspectorOpen = false
                    } else {
                        vm.inspectorTab = .live
                        vm.inspectorOpen = true
                    }
                }
            } label: {
                HStack(spacing: 6) {
                    if vm.isLoadingModel {
                        ProgressView().controlSize(.mini)
                        Text("Loading...")
                    } else {
                        Text(vm.decodeTokS > 0 ? String(format: "%.1f t/s", vm.decodeTokS) : (vm.engineLoaded ? "Ready" : "Idle"))
                        if vm.footprintGiB > 0 {
                            Text("·").foregroundStyle(.tertiary)
                            Text(String(format: "%.1f GiB", vm.footprintGiB))
                        }
                    }
                }
                .font(.system(size: 12, weight: .medium).monospacedDigit())
                .foregroundStyle((vm.inspectorOpen && vm.inspectorTab == .live) ? Color.accentColor : Color.secondary)
                .padding(.horizontal, 10)
                .frame(height: 28)
                .background(
                    Capsule().fill((vm.inspectorOpen && vm.inspectorTab == .live) ? Color.accentColor.opacity(0.13) : Color.primary.opacity(0.045))
                )
                .overlay(Capsule().stroke(Color.primary.opacity(0.07), lineWidth: 0.5))
            }
            .buttonStyle(PressScaleButtonStyle())
            .help("Engine Telemetry (⌘I)")

            Button {
                vm.settings.theme = vm.settings.theme.next
                vm.saveSettings()
            } label: {
                Image(systemName: vm.settings.theme.icon)
                    .font(.system(size: 13.5, weight: .medium))
                    .foregroundStyle(.secondary)
                    .frame(width: 28, height: 28)
            }
            .buttonStyle(PressScaleButtonStyle())
            .help("Theme: \(vm.settings.theme.rawValue.capitalized) (⌘⇧L)")

            Button {
                withAnimation(.spring(response: 0.30, dampingFraction: 0.90)) {
                    vm.inspectorOpen.toggle()
                }
            } label: {
                Image(systemName: "sidebar.right")
                    .font(.system(size: 13.5, weight: .medium))
                    .foregroundStyle(vm.inspectorOpen ? Color.accentColor : Color.secondary)
                    .frame(width: 28, height: 28)
                    .background(
                        RoundedRectangle(cornerRadius: 7)
                            .fill(vm.inspectorOpen ? Color.accentColor.opacity(0.13) : Color.clear)
                    )
            }
            .buttonStyle(PressScaleButtonStyle())
            .help("Inspector (⌘I)")
        }
        .padding(.horizontal, 14)
        .frame(height: 52)
        .background(VisualEffectView(material: .headerView, blendingMode: .withinWindow))
        .overlay(alignment: .bottom) {
            Rectangle().fill(Color.primary.opacity(0.07)).frame(height: 0.5)
        }
        .zIndex(15)
    }

    private var statusDotColor: Color {
        if vm.isGenerating { return .blue }
        if vm.isLoadingModel { return .orange }
        if vm.engineLoaded { return .green }
        return .secondary
    }

    private var modelPopoverView: some View {
        VStack(alignment: .leading, spacing: 4) {
            ForEach(vm.models) { model in
                let isSelected = model.path == vm.activeModel?.path
                Button {
                    showModelPopover = false
                    vm.selectModel(model)
                } label: {
                    HStack {
                        VStack(alignment: .leading, spacing: 2) {
                            Text(model.name)
                                .font(.system(size: 13, weight: .semibold))
                                .foregroundStyle(.primary)
                            Text(model.specLine)
                                .font(.system(size: 11).monospacedDigit())
                                .foregroundStyle(.secondary)
                        }
                        Spacer()
                        if isSelected {
                            Image(systemName: "checkmark")
                                .font(.system(size: 11, weight: .bold))
                                .foregroundStyle(Color.accentColor)
                        }
                    }
                    .padding(.horizontal, 10)
                    .padding(.vertical, 8)
                    .background(RoundedRectangle(cornerRadius: 8).fill(isSelected ? Color.accentColor.opacity(0.12) : Color.clear))
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
            }

            Divider().padding(.vertical, 4)

            Button {
                showModelPopover = false
                vm.showAddModelSheet = true
            } label: {
                HStack {
                    Image(systemName: "plus.circle")
                    Text("Add Local Model Bundle...")
                }
                .font(.system(size: 12.5, weight: .medium))
                .foregroundStyle(Color.accentColor)
                .padding(.horizontal, 10)
                .padding(.vertical, 6)
                .frame(maxWidth: .infinity, alignment: .leading)
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
        }
        .padding(8)
        .frame(width: 296)
    }

    // MARK: - Chat Stream

    private var chatStreamView: some View {
        ScrollViewReader { proxy in
            ScrollView {
                let messages = vm.activeThread?.messages ?? []
                if messages.isEmpty {
                    emptyStateView
                } else {
                    LazyVStack(alignment: .leading, spacing: 22) {
                        ForEach(messages) { msg in
                            messageRow(msg, isLast: msg.id == messages.last?.id)
                                .id(msg.id)
                        }
                        Color.clear.frame(height: 128).id("bottomAnchor")
                    }
                    .frame(maxWidth: 720)
                    .padding(.top, 68)
                    .padding(.horizontal, 28)
                    .frame(maxWidth: .infinity)
                }
            }
            .onChange(of: vm.activeThread?.messages.last?.text) { _, _ in
                proxy.scrollTo("bottomAnchor", anchor: .bottom)
            }
            .onChange(of: vm.activeThread?.messages.count) { _, _ in
                withAnimation(.easeOut(duration: 0.18)) {
                    proxy.scrollTo("bottomAnchor", anchor: .bottom)
                }
            }
        }
    }

    private var emptyStateView: some View {
        VStack(spacing: 14) {
            Spacer().frame(height: 150)

            ZStack {
                RoundedRectangle(cornerRadius: 16)
                    .fill(Color.primary.opacity(0.055))
                    .frame(width: 52, height: 52)
                    .overlay(RoundedRectangle(cornerRadius: 16).stroke(Color.primary.opacity(0.08), lineWidth: 0.6))
                Image(systemName: "sparkles")
                    .font(.system(size: 22, weight: .medium))
                    .foregroundStyle(.primary)
            }

            Text(vm.activeModel?.name ?? "Undertow")
                .font(.system(size: 21, weight: .semibold))
                .tracking(-0.3)

            if vm.isLoadingModel {
                HStack(spacing: 8) {
                    ProgressView().controlSize(.small)
                    Text("Loading Metal engine...")
                        .font(.system(size: 12.5, weight: .medium))
                        .foregroundStyle(.secondary)
                }
                .padding(.horizontal, 12)
                .padding(.vertical, 6)
                .background(Capsule().fill(Color.primary.opacity(0.05)))
            } else if let err = vm.loadError {
                Text(err)
                    .font(.system(size: 12.5))
                    .foregroundStyle(.red)
                    .multilineTextAlignment(.center)
                    .frame(maxWidth: 420)
            } else if vm.models.isEmpty {
                Button("Add Local Model Bundle") {
                    vm.showAddModelSheet = true
                }
                .buttonStyle(.borderedProminent)
            }
        }
        .frame(maxWidth: .infinity)
    }

    private func messageRow(_ msg: ChatMessage, isLast: Bool) -> some View {
        Group {
            if msg.role == "user" {
                HStack {
                    Spacer(minLength: 96)
                    Text(msg.text)
                        .font(.system(size: 14.5))
                        .lineSpacing(3.5)
                        .textSelection(.enabled)
                        .padding(.horizontal, 15)
                        .padding(.vertical, 10)
                        .background(
                            RoundedRectangle(cornerRadius: 18, style: .continuous)
                                .fill(Color.accentColor.opacity(0.14))
                        )
                }
            } else {
                VStack(alignment: .leading, spacing: 8) {
                    AssistantContentView(
                        text: msg.text,
                        thinking: msg.thinking,
                        isStreaming: isLast && vm.isGenerating,
                        onCopy: { str in
                            NSPasteboard.general.clearContents()
                            NSPasteboard.general.setString(str, forType: .string)
                            vm.showToast("Copied")
                        }
                    )

                    if let st = msg.stats {
                        HStack(spacing: 10) {
                            Button {
                                withAnimation(.spring(response: 0.30, dampingFraction: 0.90)) {
                                    vm.inspectorTab = .live
                                    vm.inspectorOpen = true
                                }
                            } label: {
                                Text(String(format: "%.1f t/s · %.2f t/step · %.1fs", st.tokPerSec, st.tokPerStep, st.elapsedSec))
                                    .font(.system(size: 11.5).monospacedDigit())
                                    .foregroundStyle(.secondary)
                            }
                            .buttonStyle(.plain)

                            Button {
                                NSPasteboard.general.clearContents()
                                NSPasteboard.general.setString(msg.text, forType: .string)
                                vm.showToast("Copied")
                            } label: {
                                Text("Copy")
                                    .font(.system(size: 11.5))
                                    .foregroundStyle(.secondary)
                            }
                            .buttonStyle(.plain)
                        }
                        .opacity(hoveredMsgId == msg.id ? 1.0 : 0.45)
                        .animation(.easeOut(duration: 0.14), value: hoveredMsgId == msg.id)
                    }
                }
                .onHover { h in
                    hoveredMsgId = h ? msg.id : (hoveredMsgId == msg.id ? nil : hoveredMsgId)
                }
            }
        }
    }

    // MARK: - Floating Glass Composer

    private var composerDock: some View {
        VStack(spacing: 0) {
            VStack(alignment: .leading, spacing: 8) {
                if let fname = vm.attachedFileName {
                    HStack(spacing: 6) {
                        Image(systemName: "doc.text")
                            .font(.system(size: 11))
                        Text(fname)
                            .font(.system(size: 11.5, weight: .medium))
                            .lineLimit(1)
                        Button { vm.clearAttachment() } label: {
                            Image(systemName: "xmark")
                                .font(.system(size: 9.5, weight: .bold))
                        }
                        .buttonStyle(.plain)
                    }
                    .foregroundStyle(.secondary)
                    .padding(.horizontal, 9)
                    .padding(.vertical, 4)
                    .background(Capsule().fill(Color.primary.opacity(0.07)))
                }

                TextField("Message \(vm.activeModel?.name ?? "model")...", text: $vm.composerText, axis: .vertical)
                    .textFieldStyle(.plain)
                    .font(.system(size: 14.5))
                    .lineLimit(1...6)
                    .focused($composerFocused)
                    .onSubmit {
                        vm.sendMessage()
                    }

                HStack(spacing: 6) {
                    Button {
                        vm.attachFile()
                    } label: {
                        Image(systemName: "plus")
                            .font(.system(size: 13, weight: .semibold))
                            .foregroundStyle(.secondary)
                            .frame(width: 26, height: 26)
                            .background(Circle().fill(Color.primary.opacity(0.055)))
                    }
                    .buttonStyle(PressScaleButtonStyle())
                    .help("Attach UTF-8 file context")

                    Button {
                        vm.settings.memoryEnabled.toggle()
                        vm.saveSettings()
                    } label: {
                        HStack(spacing: 4) {
                            Image(systemName: "brain")
                                .font(.system(size: 10.5, weight: .medium))
                            Text("Memory")
                                .font(.system(size: 11.5, weight: .medium))
                        }
                        .foregroundStyle(vm.settings.memoryEnabled ? Color.accentColor : Color.secondary)
                        .padding(.horizontal, 9)
                        .frame(height: 25)
                        .background(
                            Capsule().fill(vm.settings.memoryEnabled ? Color.accentColor.opacity(0.14) : Color.primary.opacity(0.05))
                        )
                    }
                    .buttonStyle(PressScaleButtonStyle())

                    Button {
                        vm.settings.reasoningEnabled.toggle()
                        vm.saveSettings()
                    } label: {
                        HStack(spacing: 4) {
                            Image(systemName: "sparkles")
                                .font(.system(size: 10.5, weight: .medium))
                            Text("Reasoning")
                                .font(.system(size: 11.5, weight: .medium))
                        }
                        .foregroundStyle(vm.settings.reasoningEnabled ? Color.accentColor : Color.secondary)
                        .padding(.horizontal, 9)
                        .frame(height: 25)
                        .background(
                            Capsule().fill(vm.settings.reasoningEnabled ? Color.accentColor.opacity(0.14) : Color.primary.opacity(0.05))
                        )
                    }
                    .buttonStyle(PressScaleButtonStyle())

                    Spacer()

                    if vm.isGenerating {
                        Button {
                            vm.stopGeneration()
                        } label: {
                            Image(systemName: "stop.fill")
                                .font(.system(size: 11, weight: .bold))
                                .foregroundStyle(.white)
                                .frame(width: 30, height: 30)
                                .background(Circle().fill(Color.red.opacity(0.9)))
                        }
                        .buttonStyle(PressScaleButtonStyle(scale: 0.92))
                    } else {
                        let canSend = vm.engineLoaded && (!vm.composerText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || vm.attachedSnippet != nil)
                        Button {
                            vm.sendMessage()
                        } label: {
                            Image(systemName: "arrow.up")
                                .font(.system(size: 13, weight: .bold))
                                .foregroundStyle(.white)
                                .frame(width: 30, height: 30)
                                .background(Circle().fill(canSend ? Color.accentColor : Color.primary.opacity(0.16)))
                        }
                        .buttonStyle(PressScaleButtonStyle(scale: 0.92))
                        .disabled(!canSend)
                    }
                }
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 11)
            .background(
                RoundedRectangle(cornerRadius: 18, style: .continuous)
                    .fill(Color(nsColor: .controlBackgroundColor).opacity(0.94))
            )
            .overlay(
                RoundedRectangle(cornerRadius: 18, style: .continuous)
                    .stroke(Color.primary.opacity(0.11), lineWidth: 0.7)
            )
            .shadow(color: .black.opacity(0.09), radius: 20, y: 6)
            .frame(maxWidth: 720)
            .padding(.horizontal, 24)
            .padding(.bottom, 16)
            .padding(.top, 10)
        }
        .background(
            LinearGradient(
                colors: [Color(nsColor: .textBackgroundColor).opacity(0), Color(nsColor: .textBackgroundColor).opacity(0.95)],
                startPoint: .top,
                endPoint: .bottom
            )
            .allowsHitTesting(false)
        )
    }

    // MARK: - Add Local Model Sheet

    private var addModelSheet: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack {
                Text("Local Models")
                    .font(.system(size: 16, weight: .semibold))
                Spacer()
                Button { vm.showAddModelSheet = false } label: {
                    Image(systemName: "xmark")
                        .font(.system(size: 11, weight: .semibold))
                        .foregroundStyle(.secondary)
                        .frame(width: 24, height: 24)
                        .background(Circle().fill(Color.primary.opacity(0.06)))
                }
                .buttonStyle(.plain)
            }

            if vm.models.isEmpty {
                Text("No bundles found in ~/undertow-data yet.")
                    .font(.system(size: 12.5))
                    .foregroundStyle(.secondary)
            } else {
                VStack(spacing: 6) {
                    ForEach(vm.models) { m in
                        HStack {
                            VStack(alignment: .leading, spacing: 2) {
                                Text(m.name).font(.system(size: 13, weight: .semibold))
                                Text("\(m.specLine) · \(m.numLayers)L · \(m.numExperts)E\(m.hasMtp ? " · MTP" : "")")
                                    .font(.system(size: 11).monospacedDigit())
                                    .foregroundStyle(.secondary)
                            }
                            Spacer()
                            Button(m.path == vm.activeModel?.path && vm.engineLoaded ? "Active" : "Load") {
                                vm.selectModel(m)
                                vm.showAddModelSheet = false
                            }
                            .buttonStyle(.bordered)
                            .controlSize(.small)
                            .disabled(m.path == vm.activeModel?.path && vm.engineLoaded)
                        }
                        .padding(10)
                        .background(RoundedRectangle(cornerRadius: 10).fill(Color.primary.opacity(0.045)))
                    }
                }
            }

            HStack(spacing: 8) {
                Button("Add Bundle Folder...") {
                    let panel = NSOpenPanel()
                    panel.canChooseFiles = false
                    panel.canChooseDirectories = true
                    panel.allowsMultipleSelection = false
                    if panel.runModal() == .OK, let url = panel.url {
                        vm.addModelFolder(url)
                    }
                }
                .buttonStyle(.borderedProminent)

                Button("Rescan ~/undertow-data") {
                    vm.models = PersistenceStore.discoverModels(extraPaths: vm.extraModelPaths)
                    vm.showToast("Found \(vm.models.count) model(s)")
                }
                .buttonStyle(.bordered)

                Spacer()
            }
        }
        .padding(20)
        .frame(width: 450)
    }
}

extension Notification.Name {
    static let utowFocusSearch = Notification.Name("utowFocusSearch")
}
