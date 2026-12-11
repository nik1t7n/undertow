import AppKit
import SwiftUI

struct ContentView: View {
    @ObservedObject var vm: UndertowViewModel
    @StateObject private var imgVM = ImageStudioViewModel()
    @StateObject private var voiceVM = VoiceChatViewModel()
    @Environment(\.colorScheme) private var colorScheme
    @StateObject private var tooltips = TooltipController()

    @State private var workspaceMode: AppWorkspaceMode = .chat
    @FocusState private var searchFocused: Bool
    @FocusState private var composerFocused: Bool
    @State private var showModelPopover = false
    @State private var showDitModelPopover = false
    @State private var hoveredThreadId: UUID? = nil
    @State private var hoveredTrashThreadId: UUID? = nil
    @State private var hoveredMsgId: UUID? = nil
    @State private var hoveredFootMem = false
    @State private var hoveredFootModels = false
    @State private var hoveredPopoverModelId: String? = nil
    @State private var hoveredAddModelRow = false
    @State private var hoveredStatMsgId: UUID? = nil
    @State private var hoveredCopyMsgId: UUID? = nil
    @State private var hoveredRegenMsgId: UUID? = nil
    @State private var copiedMsgId: UUID? = nil

    private var pal: AppPalette { AppPalette(isDark: colorScheme == .dark) }

    var body: some View {
        ZStack {
            HStack(spacing: 0) {
                if vm.sidebarOpen {
                    if workspaceMode == .chat {
                        sidebarView
                            .transition(.move(edge: .leading).combined(with: .opacity))
                    } else if workspaceMode == .image {
                        ImageStudioSidebarView(imgVM: imgVM, sidebarOpen: $vm.sidebarOpen)
                            .transition(.move(edge: .leading).combined(with: .opacity))
                    }
                }

                switch workspaceMode {
                case .chat: mainCanvas
                case .image: imageMainCanvas
                case .voice: voiceMainCanvas
                }

                if vm.inspectorOpen && workspaceMode != .voice {
                    if workspaceMode == .chat {
                        InspectorView(vm: vm)
                            .transition(.move(edge: .trailing).combined(with: .opacity))
                    } else {
                        ImageStudioInspectorView(imgVM: imgVM, inspectorOpen: $vm.inspectorOpen)
                            .transition(.move(edge: .trailing).combined(with: .opacity))
                    }
                }
            }
            .ignoresSafeArea(.container, edges: .top)

            // Window-level non-activating glass tooltip overlay (never clipped, never steals focus)
            WindowTooltipOverlay()
                .zIndex(90)
        }
        .coordinateSpace(name: "windowSpace")
        .environmentObject(tooltips)
        .onKeyPress(.escape) {
            if workspaceMode == .voice && voiceVM.phase != .idle {
                voiceVM.interrupt()
                return .handled
            }
            if workspaceMode == .image && imgVM.isGenerating {
                imgVM.stopGeneration()
                return .handled
            }
            if workspaceMode == .image && imgVM.isBrushMode {
                withAnimation(.spring(response: 0.24, dampingFraction: 0.88)) {
                    imgVM.isBrushMode = false
                }
                return .handled
            }
            if vm.isGenerating {
                vm.stopGeneration()
                return .handled
            }
            if tooltips.current != nil {
                tooltips.dismissAll()
                return .handled
            }
            if vm.inspectorOpen {
                withAnimation(.spring(response: 0.30, dampingFraction: 0.90)) {
                    vm.inspectorOpen = false
                }
                return .handled
            }
            return .ignored
        }
        .frame(minWidth: 880, minHeight: 590)
        .preferredColorScheme(vm.settings.theme.colorScheme)
        .sheet(isPresented: $vm.showAddModelSheet) {
            addModelSheet
        }
        .sheet(isPresented: $imgVM.showAddNodeSheet) {
            AddRemoteNodeSheet(imgVM: imgVM)
        }
        .onReceive(NotificationCenter.default.publisher(for: .utowNewItem)) { _ in
            if workspaceMode == .image {
                imgVM.newCanvas()
            } else if workspaceMode == .voice {
                voiceVM.newConversation()
            } else {
                vm.newChat()
                composerFocused = true
            }
        }
        .onReceive(NotificationCenter.default.publisher(for: .utowFocusSearch)) { _ in
            if !vm.sidebarOpen {
                withAnimation(.spring(response: 0.30, dampingFraction: 0.90)) { vm.sidebarOpen = true }
            }
            searchFocused = true
        }
        .onAppear {
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.15) {
                composerFocused = true
            }
        }
    }

    // MARK: - Left Translucent Sidebar

    private var sidebarView: some View {
        VStack(spacing: 0) {
            // Top bar (52pt height, laser-aligned with main topbar and traffic lights)
            HStack(spacing: 4) {
                Spacer()
                MacIconButton(systemName: "sidebar.left", tooltip: "Hide Sidebar (⌘S)") {
                    withAnimation(.spring(response: 0.30, dampingFraction: 0.90)) {
                        vm.sidebarOpen = false
                    }
                }
                MacIconButton(systemName: "square.and.pencil", tooltip: "New Chat (⌘N)") {
                    vm.newChat()
                    composerFocused = true
                }
            }
            .padding(.horizontal, 12)
            .frame(height: 52)

            // Search box
            HStack(spacing: 6) {
                Image(systemName: "magnifyingglass")
                    .font(.system(size: 11.5, weight: .medium))
                    .foregroundStyle(pal.textTertiary)
                TextField("Search chats", text: $vm.searchQuery)
                    .textFieldStyle(.plain)
                    .font(.system(size: 12.5))
                    .foregroundStyle(pal.textPrimary)
                    .focused($searchFocused)
                if !vm.searchQuery.isEmpty {
                    Button { vm.searchQuery = "" } label: {
                        Image(systemName: "xmark.circle.fill")
                            .font(.system(size: 11))
                            .foregroundStyle(pal.textTertiary)
                    }
                    .buttonStyle(.plain)
                } else {
                    Text("⌘K")
                        .font(.system(size: 10, design: .monospaced))
                        .foregroundStyle(pal.textTertiary)
                        .padding(.horizontal, 4.5)
                        .padding(.vertical, 1.5)
                        .background(RoundedRectangle(cornerRadius: 4).fill(pal.subtle))
                }
            }
            .padding(.horizontal, 9)
            .frame(height: 30)
            .background(RoundedRectangle(cornerRadius: 8, style: .continuous).fill(pal.subtle))
            .overlay(
                RoundedRectangle(cornerRadius: 8, style: .continuous)
                    .stroke(searchFocused ? pal.accent.opacity(0.65) : pal.hairline, lineWidth: searchFocused ? 1.1 : 0.6)
            )
            .padding(.horizontal, 12)
            .padding(.bottom, 8)

            // Grouped threads
            ScrollView {
                LazyVStack(alignment: .leading, spacing: 2) {
                    ForEach(groupedThreads, id: \.0) { groupTitle, items in
                        Text(groupTitle)
                            .font(.system(size: 11, weight: .semibold))
                            .tracking(0.2)
                            .foregroundStyle(pal.textTertiary)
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

            Rectangle().fill(pal.hairline).frame(height: 0.5)

            // Footer: Memory & Models
            VStack(spacing: 2) {
                Button {
                    withAnimation(.spring(response: 0.30, dampingFraction: 0.90)) {
                        vm.inspectorTab = .memory
                        vm.inspectorOpen = true
                    }
                } label: {
                    HStack {
                        HStack(spacing: 8) {
                            Image(systemName: "brain")
                                .font(.system(size: 12.5, weight: .medium))
                            Text("Memory")
                                .font(.system(size: 12.5, weight: .medium))
                        }
                        .foregroundStyle(hoveredFootMem ? pal.textPrimary : pal.textSecondary)
                        Spacer()
                        let enabledCount = vm.memories.filter(\.enabled).count
                        Text(vm.settings.memoryEnabled ? "\(enabledCount)" : "Off")
                            .font(.system(size: 10.5, weight: .semibold).monospacedDigit())
                            .foregroundStyle(vm.settings.memoryEnabled ? pal.green : pal.textSecondary)
                            .padding(.horizontal, 7)
                            .padding(.vertical, 1.5)
                            .background(Capsule().fill(vm.settings.memoryEnabled ? pal.greenSoft : pal.subtle))
                    }
                    .padding(.horizontal, 9)
                    .padding(.vertical, 7)
                    .background(RoundedRectangle(cornerRadius: 8, style: .continuous).fill(hoveredFootMem ? pal.subtle : Color.clear))
                    .contentShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
                }
                .buttonStyle(PressScaleButtonStyle(scale: 0.985))
                .onHover { hoveredFootMem = $0 }
                .animation(.easeOut(duration: 0.11), value: hoveredFootMem)

                Button {
                    vm.showAddModelSheet = true
                } label: {
                    HStack {
                        HStack(spacing: 8) {
                            Image(systemName: "cpu")
                                .font(.system(size: 12.5, weight: .medium))
                            Text("Models")
                                .font(.system(size: 12.5, weight: .medium))
                        }
                        .foregroundStyle(hoveredFootModels ? pal.textPrimary : pal.textSecondary)
                        Spacer()
                        Text("\(vm.models.count)")
                            .font(.system(size: 10.5, weight: .semibold).monospacedDigit())
                            .foregroundStyle(pal.textSecondary)
                            .padding(.horizontal, 7)
                            .padding(.vertical, 1.5)
                            .background(Capsule().fill(pal.subtle))
                    }
                    .padding(.horizontal, 9)
                    .padding(.vertical, 7)
                    .background(RoundedRectangle(cornerRadius: 8, style: .continuous).fill(hoveredFootModels ? pal.subtle : Color.clear))
                    .contentShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
                }
                .buttonStyle(PressScaleButtonStyle(scale: 0.985))
                .onHover { hoveredFootModels = $0 }
                .animation(.easeOut(duration: 0.11), value: hoveredFootModels)
            }
            .padding(8)
        }
        .frame(width: 248)
        .background {
            ZStack {
                VisualEffectView(material: .popover, blendingMode: .withinWindow, isDark: pal.isDark)
                pal.sidebarBg
            }
        }
        .overlay(alignment: .trailing) {
            Rectangle().fill(pal.hairline).frame(width: 0.5)
        }
    }

    private func threadRow(_ thread: ChatThread) -> some View {
        let isActive = thread.id == vm.activeThreadId
        let isHover = hoveredThreadId == thread.id
        return HStack(spacing: 6) {
            Text(thread.title)
                .font(.system(size: 13, weight: isActive ? .medium : .regular))
                .foregroundStyle(pal.textPrimary)
                .lineLimit(1)
                .truncationMode(.tail)

            Spacer(minLength: 4)

            if isHover {
                let trashHov = hoveredTrashThreadId == thread.id
                Button {
                    withAnimation(.spring(response: 0.26, dampingFraction: 0.90)) {
                        vm.deleteThread(thread.id)
                    }
                } label: {
                    Image(systemName: "trash")
                        .font(.system(size: 11, weight: .medium))
                        .foregroundStyle(trashHov ? Color.red : pal.textSecondary)
                        .frame(width: 22, height: 22)
                        .background(RoundedRectangle(cornerRadius: 5).fill(trashHov ? Color.red.opacity(0.12) : Color.clear))
                }
                .buttonStyle(PressScaleButtonStyle(scale: 0.92))
                .onHover { hoveredTrashThreadId = $0 ? thread.id : (hoveredTrashThreadId == thread.id ? nil : hoveredTrashThreadId) }
                .help("Delete chat")
            } else if let t = thread.lastTokS {
                Text(String(format: "%.1f", t))
                    .font(.system(size: 10.5).monospacedDigit())
                    .foregroundStyle(pal.textTertiary)
            }
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 7)
        .background(
            RoundedRectangle(cornerRadius: 8, style: .continuous)
                .fill(isActive ? pal.subtleHover : (isHover ? pal.subtle : Color.clear))
        )
        .contentShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
        .onHover { hovering in
            hoveredThreadId = hovering ? thread.id : (hoveredThreadId == thread.id ? nil : hoveredThreadId)
        }
        .animation(.easeOut(duration: 0.11), value: isHover)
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
            pal.canvas

            chatStreamView

            topBarView

            // Floating Toast
            if let toast = vm.toastText {
                Text(toast)
                    .font(.system(size: 12, weight: .medium))
                    .foregroundStyle(pal.canvas)
                    .padding(.horizontal, 14)
                    .padding(.vertical, 6.5)
                    .background(Capsule().fill(pal.textPrimary.opacity(0.92)))
                    .shadow(color: .black.opacity(0.18), radius: 14, y: 5)
                    .padding(.top, 60)
                    .transition(.move(edge: .top).combined(with: .opacity))
                    .zIndex(30)
            }

            VStack(spacing: 0) {
                Spacer()
                composerDock
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    private var workspaceModeSwitcher: some View {
        HStack(spacing: 2) {
            ForEach(AppWorkspaceMode.allCases, id: \.self) { mode in
                let active = workspaceMode == mode
                Button {
                    withAnimation(.spring(response: 0.26, dampingFraction: 0.88)) {
                        workspaceMode = mode
                    }
                    if mode == .image { imgVM.refreshBundles() }
                    if mode != .voice { voiceVM.interrupt() }
                } label: {
                    HStack(spacing: 5) {
                        Image(systemName: mode.symbol)
                            .font(.system(size: 10.5, weight: .semibold))
                        Text(mode.rawValue)
                            .font(.system(size: 11.5, weight: active ? .semibold : .medium))
                    }
                    .foregroundStyle(active ? pal.textPrimary : pal.textSecondary)
                    .padding(.horizontal, 10)
                    .padding(.vertical, 5)
                    .background(
                        Capsule()
                            .fill(active ? pal.elevated : Color.clear)
                            .shadow(color: active ? pal.cardShadow : .clear, radius: 3, y: 1)
                    )
                }
                .buttonStyle(.plain)
            }
        }
        .padding(2.5)
        .background(Capsule().fill(pal.subtle))
        .overlay(Capsule().stroke(pal.hairline, lineWidth: 0.6))
    }

    private var voiceMainCanvas: some View {
        ZStack(alignment: .top) {
            VoiceStudioView(voiceVM: voiceVM, imgVM: imgVM)

            HStack(spacing: 8) {
                Spacer().frame(width: 70)  // Voice has no sidebar: always clear the window buttons
                MacIconButton(systemName: "square.and.pencil", tooltip: "New Chat (⌘N)") {
                    voiceVM.newConversation()
                }
                workspaceModeSwitcher
                Spacer()
                VoiceTelemetryPill(voiceVM: voiceVM)
                MacIconButton(systemName: vm.settings.theme.icon, tooltip: "Theme: \(vm.settings.theme.rawValue.capitalized) (⌘⇧L)") {
                    vm.settings.theme = vm.settings.theme.next
                    vm.saveSettings()
                }
            }
            .padding(.horizontal, 14)
            .frame(height: 52)
            .background {
                ZStack {
                    VisualEffectView(material: .headerView, blendingMode: .withinWindow, isDark: pal.isDark)
                    pal.headerBg
                }
            }
            .overlay(alignment: .bottom) {
                Rectangle().fill(pal.hairline).frame(height: 0.5)
            }
            .zIndex(15)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    private var imageMainCanvas: some View {
        ZStack(alignment: .top) {
            ImageStudioCanvasView(imgVM: imgVM, inspectorOpen: $vm.inspectorOpen)

            // Image Studio Top Bar (laser-aligned 52pt height, matches Chat topbar)
            HStack(spacing: 8) {
                if !vm.sidebarOpen {
                    Spacer().frame(width: 70)
                    MacIconButton(systemName: "sidebar.left", tooltip: "Show Sidebar (⌘S)") {
                        withAnimation(.spring(response: 0.30, dampingFraction: 0.90)) {
                            vm.sidebarOpen = true
                        }
                    }
                }

                workspaceModeSwitcher

                // ONE Unified Model & Engine Picker Pill (Jakob's Law: one calm control, zero jargon)
                MacPillButton(height: 31, horizontalPadding: 11, filledIdle: true) {
                    showDitModelPopover.toggle()
                    if showDitModelPopover { imgVM.refreshBundles() }
                } label: {
                    HStack(spacing: 7) {
                        Circle()
                            .fill(imgVM.isGenerating ? pal.accent : (imgVM.activeBundle != nil ? pal.green : pal.amber))
                            .frame(width: 7, height: 7)
                            .shadow(color: (imgVM.activeBundle != nil ? pal.green : pal.amber).opacity(0.45), radius: 3)
                        Text(imgVM.activeBundle?.name ?? "Choose Model")
                            .font(.system(size: 13, weight: .semibold))
                            .tracking(-0.15)
                            .foregroundStyle(pal.textPrimary)
                        Text(imgVM.activeNodeDisplayName)
                            .font(.system(size: 10.5, weight: .medium))
                            .foregroundStyle(pal.textSecondary)
                            .padding(.horizontal, 6.5)
                            .padding(.vertical, 2)
                            .background(Capsule().fill(pal.subtleHover))
                        Image(systemName: "chevron.down")
                            .font(.system(size: 9, weight: .bold))
                            .foregroundStyle(pal.textTertiary)
                    }
                }
                .popover(isPresented: $showDitModelPopover, arrowEdge: .bottom) {
                    VStack(alignment: .leading, spacing: 10) {
                        // Section 1: Where to run (This Mac vs Remote Macs)
                        VStack(alignment: .leading, spacing: 4) {
                            HStack {
                                Text("RUN ON")
                                    .font(.system(size: 10, weight: .semibold))
                                    .tracking(0.5)
                                    .foregroundStyle(pal.textTertiary)
                                Spacer()
                                Button("+ Connect Mac") {
                                    showDitModelPopover = false
                                    imgVM.showAddNodeSheet = true
                                }
                                .font(.system(size: 11, weight: .semibold))
                                .foregroundStyle(pal.accent)
                                .buttonStyle(.plain)
                            }
                            .padding(.horizontal, 6)

                            // Local Mac
                            let isLocal = imgVM.activeNode == nil
                            Button {
                                imgVM.selectLocalNode()
                            } label: {
                                HStack(spacing: 8) {
                                    Image(systemName: "laptopcomputer")
                                        .font(.system(size: 12))
                                        .foregroundStyle(isLocal ? pal.accent : pal.textSecondary)
                                        .frame(width: 18)
                                    VStack(alignment: .leading, spacing: 1) {
                                        Text("This Mac")
                                            .font(.system(size: 12.5, weight: .semibold))
                                            .foregroundStyle(pal.textPrimary)
                                        Text("Local Apple Silicon")
                                            .font(.system(size: 10.5))
                                            .foregroundStyle(pal.textSecondary)
                                    }
                                    Spacer()
                                    if isLocal {
                                        Image(systemName: "checkmark").font(.system(size: 11, weight: .bold)).foregroundStyle(pal.accent)
                                    }
                                }
                                .padding(.horizontal, 9)
                                .padding(.vertical, 6.5)
                                .background(RoundedRectangle(cornerRadius: 8, style: .continuous).fill(isLocal ? pal.accentSoft : Color.clear))
                            }
                            .buttonStyle(.plain)

                            // Remote Nodes
                            ForEach(imgVM.settings.remoteNodes) { node in
                                let sel = imgVM.activeNode?.id == node.id
                                let h = imgVM.nodeHealth[node.id]
                                Button {
                                    imgVM.selectRemoteNode(node)
                                } label: {
                                    HStack(spacing: 8) {
                                        Circle()
                                            .fill(h?.online == true ? pal.green : pal.amber)
                                            .frame(width: 7, height: 7)
                                            .frame(width: 18)
                                        VStack(alignment: .leading, spacing: 1) {
                                            Text(node.name)
                                                .font(.system(size: 12.5, weight: .semibold))
                                                .foregroundStyle(pal.textPrimary)
                                            Text(h?.online == true ? "\(h!.chip) · \(h!.latencyMs) ms" : "Connecting...")
                                                .font(.system(size: 10.5).monospacedDigit())
                                                .foregroundStyle(pal.textSecondary)
                                        }
                                        Spacer()
                                        if sel {
                                            Image(systemName: "checkmark").font(.system(size: 11, weight: .bold)).foregroundStyle(pal.accent)
                                        }
                                    }
                                    .padding(.horizontal, 9)
                                    .padding(.vertical, 6.5)
                                    .background(RoundedRectangle(cornerRadius: 8, style: .continuous).fill(sel ? pal.accentSoft : Color.clear))
                                }
                                .buttonStyle(.plain)
                            }
                        }

                        Divider().overlay(pal.hairline)

                        // Section 2: Available Models on selected Mac
                        VStack(alignment: .leading, spacing: 4) {
                            HStack {
                                Text("MODEL")
                                    .font(.system(size: 10, weight: .semibold))
                                    .tracking(0.5)
                                    .foregroundStyle(pal.textTertiary)
                                Spacer()
                                if imgVM.activeNode == nil {
                                    Button("+ Add Folder") {
                                        showDitModelPopover = false
                                        imgVM.addBundleViaPanel()
                                    }
                                    .font(.system(size: 11, weight: .semibold))
                                    .foregroundStyle(pal.accent)
                                    .buttonStyle(.plain)
                                }
                            }
                            .padding(.horizontal, 6)

                            if imgVM.bundles.isEmpty {
                                Text(imgVM.activeNode == nil
                                     ? "No model on This Mac yet - select a remote Mac above or add a local folder."
                                     : "No models found on \(imgVM.activeNodeDisplayName).")
                                    .font(.system(size: 11.5))
                                    .foregroundStyle(pal.textSecondary)
                                    .padding(.horizontal, 8)
                                    .padding(.vertical, 6)
                            } else {
                                ForEach(imgVM.bundles) { b in
                                    let sel = imgVM.activeBundle?.id == b.id
                                    Button {
                                        showDitModelPopover = false
                                        imgVM.settings.selectedBundlePath = b.path
                                        imgVM.saveSettings()
                                    } label: {
                                        HStack {
                                            VStack(alignment: .leading, spacing: 2) {
                                                Text(b.name)
                                                    .font(.system(size: 12.5, weight: .semibold))
                                                    .foregroundStyle(pal.textPrimary)
                                                Text(String(format: "%.1f GB · Sharp text & photo editing", b.diskGiB))
                                                    .font(.system(size: 10.5).monospacedDigit())
                                                    .foregroundStyle(pal.textSecondary)
                                            }
                                            Spacer()
                                            if sel {
                                                Image(systemName: "checkmark").font(.system(size: 11, weight: .bold)).foregroundStyle(pal.accent)
                                            }
                                        }
                                        .padding(.horizontal, 9)
                                        .padding(.vertical, 6.5)
                                        .background(RoundedRectangle(cornerRadius: 8, style: .continuous).fill(sel ? pal.accentSoft : Color.clear))
                                    }
                                    .buttonStyle(.plain)
                                }
                            }
                        }
                    }
                    .padding(10)
                    .frame(width: 288)
                    .background(pal.elevated)
                }

                Spacer()

                // Live Telemetry Pill (opens DiT Inspector)
                MacPillButton(active: vm.inspectorOpen, height: 28, horizontalPadding: 10) {
                    withAnimation(.spring(response: 0.30, dampingFraction: 0.90)) {
                        vm.inspectorOpen.toggle()
                    }
                } label: {
                    HStack(spacing: 6) {
                        if imgVM.isGenerating {
                            ProgressView().controlSize(.mini)
                            Text("Step \(imgVM.currentStep)/\(imgVM.totalSteps)")
                        } else if let st = imgVM.selectedRecord?.stats, st.totalSec > 0 {
                            Text(String(format: "%.1fs", st.totalSec))
                            Text("·").foregroundStyle(pal.textTertiary)
                            Text(String(format: "%.2f GiB", st.peakFootprintGiB))
                        } else {
                            Text("DiT Ready")
                        }
                    }
                    .font(.system(size: 12, weight: .medium).monospacedDigit())
                    .foregroundStyle(vm.inspectorOpen ? pal.accent : pal.textSecondary)
                }

                MacIconButton(systemName: vm.settings.theme.icon, tooltip: "Theme: \(vm.settings.theme.rawValue.capitalized) (⌘⇧L)") {
                    vm.settings.theme = vm.settings.theme.next
                    vm.saveSettings()
                }

                MacIconButton(systemName: "sidebar.right", active: vm.inspectorOpen, tooltip: "DiT Inspector (⌘I)") {
                    if vm.inspectorOpen { tooltips.dismissAll() }
                    withAnimation(.spring(response: 0.30, dampingFraction: 0.90)) {
                        vm.inspectorOpen.toggle()
                    }
                }
            }
            .padding(.horizontal, 14)
            .frame(height: 52)
            .background {
                ZStack {
                    VisualEffectView(material: .headerView, blendingMode: .withinWindow, isDark: pal.isDark)
                    pal.headerBg
                }
            }
            .overlay(alignment: .bottom) {
                Rectangle().fill(pal.hairline).frame(height: 0.5)
            }
            .zIndex(15)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    private var topBarView: some View {
        HStack(spacing: 8) {
            if !vm.sidebarOpen {
                // Native macOS traffic light clearance
                Spacer().frame(width: 70)
                MacIconButton(systemName: "sidebar.left", tooltip: "Show Sidebar (⌘S)") {
                    withAnimation(.spring(response: 0.30, dampingFraction: 0.90)) {
                        vm.sidebarOpen = true
                    }
                }
            }

            workspaceModeSwitcher

            // Anchored Model Switcher Pill
            MacPillButton(height: 31, horizontalPadding: 11, filledIdle: true) {
                showModelPopover.toggle()
            } label: {
                HStack(spacing: 7) {
                    Circle()
                        .fill(statusDotColor)
                        .frame(width: 7, height: 7)
                        .shadow(color: statusDotColor.opacity(0.45), radius: 3)
                    Text(vm.activeModel?.name ?? "No Model")
                        .font(.system(size: 13, weight: .semibold))
                        .tracking(-0.15)
                        .foregroundStyle(pal.textPrimary)
                    Image(systemName: "chevron.down")
                        .font(.system(size: 9.5, weight: .bold))
                        .foregroundStyle(pal.textTertiary)
                }
            }
            .popover(isPresented: $showModelPopover, arrowEdge: .bottom) {
                modelPopoverView
            }

            Spacer()

            // Live Speed + RAM Chip (opens Progressive Disclosure Inspector)
            MacPillButton(active: vm.inspectorOpen && vm.inspectorTab == .live, height: 28, horizontalPadding: 10) {
                withAnimation(.spring(response: 0.30, dampingFraction: 0.90)) {
                    if vm.inspectorOpen && vm.inspectorTab == .live {
                        vm.inspectorOpen = false
                        tooltips.dismissAll()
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
                            Text("·").foregroundStyle(pal.textTertiary)
                            Text(String(format: "%.1f GiB", vm.footprintGiB))
                        }
                    }
                }
                .font(.system(size: 12, weight: .medium).monospacedDigit())
                .foregroundStyle((vm.inspectorOpen && vm.inspectorTab == .live) ? pal.accent : pal.textSecondary)
            }
            .help("Engine Telemetry (⌘I)")

            MacIconButton(systemName: vm.settings.theme.icon, tooltip: "Theme: \(vm.settings.theme.rawValue.capitalized) (⌘⇧L)") {
                vm.settings.theme = vm.settings.theme.next
                vm.saveSettings()
            }

            MacIconButton(systemName: "sidebar.right", active: vm.inspectorOpen, tooltip: "Inspector (⌘I)") {
                if vm.inspectorOpen { tooltips.dismissAll() }
                withAnimation(.spring(response: 0.30, dampingFraction: 0.90)) {
                    vm.inspectorOpen.toggle()
                }
            }
        }
        .padding(.horizontal, 14)
        .frame(height: 52)
        .background {
            ZStack {
                VisualEffectView(material: .headerView, blendingMode: .withinWindow, isDark: pal.isDark)
                pal.headerBg
            }
        }
        .overlay(alignment: .bottom) {
            Rectangle().fill(pal.hairline).frame(height: 0.5)
        }
        .zIndex(15)
    }

    private var statusDotColor: Color {
        if vm.isGenerating { return pal.accent }
        if vm.isLoadingModel { return pal.amber }
        if vm.engineLoaded { return pal.green }
        return pal.textTertiary
    }

    private var modelPopoverView: some View {
        VStack(alignment: .leading, spacing: 3) {
            ForEach(vm.models) { model in
                let isSelected = model.path == vm.activeModel?.path
                let isHov = hoveredPopoverModelId == model.id
                Button {
                    showModelPopover = false
                    vm.selectModel(model)
                } label: {
                    HStack {
                        VStack(alignment: .leading, spacing: 2) {
                            Text(model.name)
                                .font(.system(size: 13, weight: .semibold))
                                .foregroundStyle(pal.textPrimary)
                            Text(model.specLine)
                                .font(.system(size: 11).monospacedDigit())
                                .foregroundStyle(pal.textSecondary)
                        }
                        Spacer()
                        if isSelected {
                            Image(systemName: "checkmark")
                                .font(.system(size: 11, weight: .bold))
                                .foregroundStyle(pal.accent)
                        }
                    }
                    .padding(.horizontal, 10)
                    .padding(.vertical, 8)
                    .background(
                        RoundedRectangle(cornerRadius: 8, style: .continuous)
                            .fill(isSelected ? pal.accentSoft : (isHov ? pal.subtle : Color.clear))
                    )
                    .contentShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
                }
                .buttonStyle(.plain)
                .onHover { hoveredPopoverModelId = $0 ? model.id : (hoveredPopoverModelId == model.id ? nil : hoveredPopoverModelId) }
            }

            Rectangle().fill(pal.hairline).frame(height: 0.5).padding(.vertical, 4).padding(.horizontal, 6)

            Button {
                showModelPopover = false
                vm.showAddModelSheet = true
            } label: {
                HStack(spacing: 6) {
                    Image(systemName: "plus.circle")
                    Text("Add Local Model Bundle...")
                }
                .font(.system(size: 12.5, weight: .medium))
                .foregroundStyle(pal.accent)
                .padding(.horizontal, 10)
                .padding(.vertical, 7)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(RoundedRectangle(cornerRadius: 8, style: .continuous).fill(hoveredAddModelRow ? pal.subtle : Color.clear))
                .contentShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
            }
            .buttonStyle(.plain)
            .onHover { hoveredAddModelRow = $0 }
        }
        .padding(7)
        .frame(width: 304)
    }

    // MARK: - Chat Stream

    private var chatStreamView: some View {
        ScrollViewReader { proxy in
            GeometryReader { geo in
                ScrollView {
                    let messages = vm.activeThread?.messages ?? []
                    if messages.isEmpty {
                        emptyStateView
                            .frame(minHeight: max(360, geo.size.height - 120))
                    } else {
                        LazyVStack(alignment: .leading, spacing: 22) {
                            ForEach(messages) { msg in
                                messageRow(msg, isLast: msg.id == messages.last?.id)
                                    .id(msg.id)
                            }
                            Color.clear.frame(height: 146).id("bottomAnchor")
                        }
                        .frame(maxWidth: 720)
                        .padding(.top, 70)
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
    }

    private var emptyStateView: some View {
        VStack(spacing: 14) {
            Spacer()

            ZStack {
                RoundedRectangle(cornerRadius: 15, style: .continuous)
                    .fill(pal.subtle)
                    .frame(width: 50, height: 50)
                    .overlay(RoundedRectangle(cornerRadius: 15, style: .continuous).stroke(pal.hairline, lineWidth: 0.6))
                Circle()
                    .fill(statusDotColor)
                    .frame(width: 9, height: 9)
                    .shadow(color: statusDotColor.opacity(0.55), radius: 5)
            }

            Text(vm.activeModel?.name ?? "Undertow")
                .font(.system(size: 21, weight: .semibold))
                .tracking(-0.35)
                .foregroundStyle(pal.textPrimary)

            if vm.isLoadingModel {
                HStack(spacing: 8) {
                    ProgressView().controlSize(.small)
                    Text("Loading Metal engine...")
                        .font(.system(size: 12.5, weight: .medium))
                        .foregroundStyle(pal.textSecondary)
                }
                .padding(.horizontal, 12)
                .padding(.vertical, 6)
                .background(Capsule().fill(pal.subtle))
            } else if let err = vm.loadError {
                Text(err)
                    .font(.system(size: 12.5))
                    .foregroundStyle(.red)
                    .multilineTextAlignment(.center)
                    .frame(maxWidth: 420)
            } else if vm.models.isEmpty {
                MacActionButton(title: "Add Local Model Bundle", prominent: true) {
                    vm.showAddModelSheet = true
                }
                .frame(width: 210)
            }

            Spacer()
        }
        .frame(maxWidth: .infinity)
    }

    private func messageRow(_ msg: ChatMessage, isLast: Bool) -> some View {
        let hovRow = hoveredMsgId == msg.id
        let hovCopy = hoveredCopyMsgId == msg.id
        let isCopied = copiedMsgId == msg.id

        return Group {
            if msg.role == "user" {
                HStack(alignment: .bottom, spacing: 6) {
                    Spacer(minLength: 72)
                    Button {
                        NSPasteboard.general.clearContents()
                        NSPasteboard.general.setString(msg.text, forType: .string)
                        withAnimation(.spring(response: 0.24, dampingFraction: 0.85)) { copiedMsgId = msg.id }
                        vm.showToast("Copied")
                        DispatchQueue.main.asyncAfter(deadline: .now() + 1.2) {
                            if copiedMsgId == msg.id { copiedMsgId = nil }
                        }
                    } label: {
                        Image(systemName: isCopied ? "checkmark" : "doc.on.doc")
                            .font(.system(size: 11, weight: .medium))
                            .contentTransition(.symbolEffect(.replace))
                            .foregroundStyle(isCopied ? pal.green : (hovCopy ? pal.textPrimary : pal.textTertiary))
                            .frame(width: 24, height: 24)
                            .background(RoundedRectangle(cornerRadius: 6).fill(hovCopy ? pal.subtleHover : Color.clear))
                    }
                    .buttonStyle(PressScaleButtonStyle(scale: 0.92))
                    .opacity(hovRow || isCopied ? 1.0 : 0.0)
                    .onHover { hoveredCopyMsgId = $0 ? msg.id : (hoveredCopyMsgId == msg.id ? nil : hoveredCopyMsgId) }
                    .help("Copy message")

                    Text(msg.text)
                        .font(.system(size: 14.5))
                        .foregroundStyle(pal.textPrimary)
                        .lineSpacing(3.5)
                        .textSelection(.enabled)
                        .padding(.horizontal, 15)
                        .padding(.vertical, 10)
                        .background(
                            UnevenRoundedRectangle(
                                topLeadingRadius: 18,
                                bottomLeadingRadius: 18,
                                bottomTrailingRadius: 5,
                                topTrailingRadius: 18,
                                style: .continuous
                            )
                            .fill(pal.userBubble)
                        )
                }
                .onHover { h in
                    hoveredMsgId = h ? msg.id : (hoveredMsgId == msg.id ? nil : hoveredMsgId)
                }
                .animation(.easeOut(duration: 0.13), value: hovRow)
            } else {
                VStack(alignment: .leading, spacing: 8) {
                    AssistantContentView(
                        text: msg.text,
                        thinking: msg.thinking,
                        isStreaming: isLast && vm.isGenerating,
                        onCopy: { str in
                            NSPasteboard.general.clearContents()
                            NSPasteboard.general.setString(str, forType: .string)
                            vm.showToast("Code copied")
                        }
                    )

                    if let st = msg.stats {
                        let hovStat = hoveredStatMsgId == msg.id
                        let hovRegen = hoveredRegenMsgId == msg.id

                        HStack(spacing: 3) {
                            Button {
                                NSPasteboard.general.clearContents()
                                NSPasteboard.general.setString(msg.text, forType: .string)
                                withAnimation(.spring(response: 0.24, dampingFraction: 0.85)) { copiedMsgId = msg.id }
                                vm.showToast("Copied")
                                DispatchQueue.main.asyncAfter(deadline: .now() + 1.2) {
                                    if copiedMsgId == msg.id { copiedMsgId = nil }
                                }
                            } label: {
                                HStack(spacing: 4) {
                                    Image(systemName: isCopied ? "checkmark" : "doc.on.doc")
                                        .font(.system(size: 10.5, weight: .medium))
                                        .contentTransition(.symbolEffect(.replace))
                                    Text(isCopied ? "Copied" : "Copy")
                                        .font(.system(size: 11.5, weight: isCopied ? .medium : .regular))
                                }
                                .foregroundStyle(isCopied ? pal.green : (hovCopy ? pal.textPrimary : pal.textTertiary))
                                .padding(.horizontal, 7)
                                .padding(.vertical, 3.5)
                                .background(RoundedRectangle(cornerRadius: 6).fill(hovCopy ? pal.subtleHover : Color.clear))
                            }
                            .buttonStyle(PressScaleButtonStyle(scale: 0.95))
                            .padding(.leading, -7)
                            .onHover { hoveredCopyMsgId = $0 ? msg.id : (hoveredCopyMsgId == msg.id ? nil : hoveredCopyMsgId) }

                            if isLast && !vm.isGenerating {
                                Button {
                                    vm.regenerateLast()
                                } label: {
                                    Image(systemName: "arrow.clockwise")
                                        .font(.system(size: 11, weight: .medium))
                                        .foregroundStyle(hovRegen ? pal.textPrimary : pal.textTertiary)
                                        .frame(width: 24, height: 24)
                                        .background(RoundedRectangle(cornerRadius: 6).fill(hovRegen ? pal.subtleHover : Color.clear))
                                }
                                .buttonStyle(PressScaleButtonStyle(scale: 0.93))
                                .onHover { hoveredRegenMsgId = $0 ? msg.id : (hoveredRegenMsgId == msg.id ? nil : hoveredRegenMsgId) }
                                .help("Regenerate response")
                            }

                            Button {
                                withAnimation(.spring(response: 0.30, dampingFraction: 0.90)) {
                                    vm.inspectorTab = .live
                                    vm.inspectorOpen = true
                                }
                            } label: {
                                HStack(spacing: 4) {
                                    Image(systemName: "gauge.with.dots.needle.67percent")
                                        .font(.system(size: 10.5, weight: .medium))
                                    Text(String(format: "%.1f t/s · %.2f t/step · %.1fs", st.tokPerSec, st.tokPerStep, st.elapsedSec))
                                        .font(.system(size: 11.5).monospacedDigit())
                                }
                                .foregroundStyle(hovStat ? pal.textPrimary : pal.textTertiary)
                                .padding(.horizontal, 7)
                                .padding(.vertical, 3.5)
                                .background(RoundedRectangle(cornerRadius: 6).fill(hovStat ? pal.subtleHover : Color.clear))
                            }
                            .buttonStyle(PressScaleButtonStyle(scale: 0.97))
                            .onHover { hoveredStatMsgId = $0 ? msg.id : (hoveredStatMsgId == msg.id ? nil : hoveredStatMsgId) }
                            .help("Open Live Telemetry (⌘I)")
                        }
                        .opacity(hovRow || isCopied ? 1.0 : (isLast ? 0.58 : 0.0))
                        .animation(.easeOut(duration: 0.14), value: hovRow)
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
                    .foregroundStyle(pal.textSecondary)
                    .padding(.horizontal, 9)
                    .padding(.vertical, 4)
                    .background(Capsule().fill(pal.subtle))
                }

                TextField("Message \(vm.activeModel?.name ?? "model")...", text: $vm.composerText, axis: .vertical)
                    .textFieldStyle(.plain)
                    .font(.system(size: 14.5))
                    .foregroundStyle(pal.textPrimary)
                    .lineLimit(1...6)
                    .focused($composerFocused)
                    .padding(.horizontal, 2)
                    .onSubmit {
                        vm.sendMessage()
                    }

                HStack(spacing: 5) {
                    MacIconButton(systemName: "plus", size: 26, iconSize: 12.5, tooltip: "Attach UTF-8 file context") {
                        vm.attachFile()
                    }

                    MacPillButton(active: vm.settings.memoryEnabled, height: 26, horizontalPadding: 9) {
                        vm.settings.memoryEnabled.toggle()
                        vm.saveSettings()
                    } label: {
                        HStack(spacing: 4.5) {
                            Image(systemName: "brain")
                                .font(.system(size: 10.5, weight: .medium))
                            Text("Memory")
                                .font(.system(size: 11.5, weight: .medium))
                        }
                        .foregroundStyle(vm.settings.memoryEnabled ? pal.accent : pal.textSecondary)
                    }

                    MacPillButton(active: vm.settings.reasoningEnabled, height: 26, horizontalPadding: 9) {
                        vm.settings.reasoningEnabled.toggle()
                        vm.saveSettings()
                    } label: {
                        HStack(spacing: 4.5) {
                            Image(systemName: "sparkles")
                                .font(.system(size: 10.5, weight: .medium))
                            Text("Reasoning")
                                .font(.system(size: 11.5, weight: .medium))
                        }
                        .foregroundStyle(vm.settings.reasoningEnabled ? pal.accent : pal.textSecondary)
                    }

                    Spacer()

                    if vm.isGenerating {
                        Button {
                            vm.stopGeneration()
                        } label: {
                            Image(systemName: "stop.fill")
                                .font(.system(size: 10.5, weight: .bold))
                                .foregroundStyle(.white)
                                .frame(width: 30, height: 30)
                                .background(Circle().fill(Color.red.opacity(0.9)))
                        }
                        .buttonStyle(PressScaleButtonStyle(scale: 0.92))
                        .help("Stop generating")
                    } else {
                        let canSend = vm.engineLoaded && (!vm.composerText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || vm.attachedSnippet != nil)
                        Button {
                            vm.sendMessage()
                        } label: {
                            Image(systemName: "arrow.up")
                                .font(.system(size: 13, weight: .bold))
                                .foregroundStyle(.white)
                                .frame(width: 30, height: 30)
                                .background(Circle().fill(canSend ? pal.accent : pal.subtleHover))
                        }
                        .buttonStyle(PressScaleButtonStyle(scale: 0.92))
                        .disabled(!canSend)
                        .help("Send (Return)")
                    }
                }
            }
            .padding(.horizontal, 13)
            .padding(.vertical, 10)
            .background(RoundedRectangle(cornerRadius: 18, style: .continuous).fill(pal.composerBg))
            .overlay(
                RoundedRectangle(cornerRadius: 18, style: .continuous)
                    .stroke(composerFocused ? pal.accent.opacity(0.82) : pal.hairline, lineWidth: composerFocused ? 1.4 : 0.7)
            )
            .shadow(
                color: composerFocused ? pal.accent.opacity(pal.isDark ? 0.22 : 0.12) : Color.black.opacity(pal.isDark ? 0.34 : 0.08),
                radius: composerFocused ? 22 : 18,
                y: 6
            )
            .animation(.easeOut(duration: 0.16), value: composerFocused)
            .contentShape(RoundedRectangle(cornerRadius: 18, style: .continuous))
            .onTapGesture {
                composerFocused = true
            }
            .frame(maxWidth: 720)
            .padding(.horizontal, 24)
            .padding(.bottom, 16)
            .padding(.top, 10)
        }
        .background(
            LinearGradient(
                colors: [pal.canvas.opacity(0), pal.canvas.opacity(0.92), pal.canvas],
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
                    .foregroundStyle(pal.textPrimary)
                Spacer()
                MacIconButton(systemName: "xmark", size: 26, iconSize: 11) {
                    vm.showAddModelSheet = false
                }
            }

            if vm.models.isEmpty {
                Text("No model bundles found in ~/undertow-data.")
                    .font(.system(size: 12.5))
                    .foregroundStyle(pal.textSecondary)
            } else {
                VStack(spacing: 6) {
                    ForEach(vm.models) { m in
                        let isCur = m.path == vm.activeModel?.path && vm.engineLoaded
                        HStack {
                            VStack(alignment: .leading, spacing: 2) {
                                Text(m.name)
                                    .font(.system(size: 13, weight: .semibold))
                                    .foregroundStyle(pal.textPrimary)
                                Text(m.detailLine)
                                    .font(.system(size: 11).monospacedDigit())
                                    .foregroundStyle(pal.textSecondary)
                            }
                            Spacer()
                            MacActionButton(title: isCur ? "Active" : "Load", prominent: !isCur, disabled: isCur) {
                                vm.selectModel(m)
                                vm.showAddModelSheet = false
                            }
                            .frame(width: 68)
                        }
                        .padding(10)
                        .background(RoundedRectangle(cornerRadius: 10, style: .continuous).fill(pal.subtle))
                    }
                }
            }

            HStack(spacing: 8) {
                MacActionButton(title: "Add Bundle Folder...", prominent: true) {
                    let panel = NSOpenPanel()
                    panel.canChooseFiles = false
                    panel.canChooseDirectories = true
                    panel.allowsMultipleSelection = false
                    if panel.runModal() == .OK, let url = panel.url {
                        vm.addModelFolder(url)
                    }
                }
                .frame(width: 158)

                MacActionButton(title: "Rescan ~/undertow-data") {
                    vm.models = PersistenceStore.discoverModels(extraPaths: vm.extraModelPaths)
                    vm.showToast("Found \(vm.models.count) model(s)")
                }
                .frame(width: 164)

                Spacer()
            }
        }
        .padding(20)
        .frame(width: 460)
        .background(pal.elevated)
    }
}

extension Notification.Name {
    static let utowFocusSearch = Notification.Name("utowFocusSearch")
    static let utowNewItem = Notification.Name("utowNewItem")
}
