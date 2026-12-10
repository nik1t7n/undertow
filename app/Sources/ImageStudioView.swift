import AppKit
import SwiftUI
import UniformTypeIdentifiers

// MARK: - Image Studio Left Sidebar (History + .udit Bundles)

struct ImageStudioSidebarView: View {
    @ObservedObject var imgVM: ImageStudioViewModel
    @Binding var sidebarOpen: Bool
    @Environment(\.colorScheme) private var colorScheme
    @State private var hoveredId: UUID? = nil
    @State private var hoveredTrashId: UUID? = nil

    private var pal: AppPalette { AppPalette(isDark: colorScheme == .dark) }

    private var filteredHistory: [ImageGenerationRecord] {
        let q = imgVM.searchQuery.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if q.isEmpty { return imgVM.history }
        return imgVM.history.filter { $0.prompt.lowercased().contains(q) }
    }

    var body: some View {
        VStack(spacing: 0) {
            HStack(spacing: 4) {
                Spacer()
                MacIconButton(systemName: "sidebar.left", tooltip: "Hide Sidebar (⌘S)") {
                    withAnimation(.spring(response: 0.30, dampingFraction: 0.90)) {
                        sidebarOpen = false
                    }
                }
                MacIconButton(systemName: "plus.square.on.square", tooltip: "New Canvas") {
                    imgVM.newCanvas()
                }
            }
            .padding(.horizontal, 12)
            .frame(height: 52)

            // Search box
            HStack(spacing: 6) {
                Image(systemName: "magnifyingglass")
                    .font(.system(size: 11.5, weight: .medium))
                    .foregroundStyle(pal.textTertiary)
                TextField("Search renders", text: $imgVM.searchQuery)
                    .textFieldStyle(.plain)
                    .font(.system(size: 12.5))
                    .foregroundStyle(pal.textPrimary)
                if !imgVM.searchQuery.isEmpty {
                    Button { imgVM.searchQuery = "" } label: {
                        Image(systemName: "xmark.circle.fill")
                            .font(.system(size: 11))
                            .foregroundStyle(pal.textTertiary)
                    }
                    .buttonStyle(.plain)
                }
            }
            .padding(.horizontal, 9)
            .frame(height: 30)
            .background(RoundedRectangle(cornerRadius: 8, style: .continuous).fill(pal.subtle))
            .overlay(RoundedRectangle(cornerRadius: 8, style: .continuous).stroke(pal.hairline, lineWidth: 0.6))
            .padding(.horizontal, 12)
            .padding(.bottom, 8)

            // Render history
            ScrollView {
                if filteredHistory.isEmpty {
                    VStack(spacing: 8) {
                        Image(systemName: "photo.stack")
                            .font(.system(size: 22, weight: .light))
                            .foregroundStyle(pal.textTertiary)
                        Text(imgVM.history.isEmpty ? "No renders yet" : "No matching renders")
                            .font(.system(size: 12))
                            .foregroundStyle(pal.textTertiary)
                    }
                    .frame(maxWidth: .infinity)
                    .padding(.top, 48)
                } else {
                    LazyVStack(spacing: 4) {
                        ForEach(filteredHistory) { rec in
                            historyRow(rec)
                        }
                    }
                    .padding(.horizontal, 8)
                    .padding(.bottom, 12)
                }
            }

            Divider().overlay(pal.hairline)

            // Footer: Add .udit bundle or Remote Node
            HStack(spacing: 6) {
                Button {
                    imgVM.addBundleViaPanel()
                } label: {
                    HStack(spacing: 6) {
                        Image(systemName: "folder.badge.plus")
                            .font(.system(size: 11.5, weight: .medium))
                            .foregroundStyle(pal.textSecondary)
                        Text("Local .udit")
                            .font(.system(size: 12, weight: .medium))
                            .foregroundStyle(pal.textPrimary)
                    }
                    .frame(maxWidth: .infinity)
                    .padding(.vertical, 7)
                    .background(RoundedRectangle(cornerRadius: 8, style: .continuous).fill(pal.subtle))
                }
                .buttonStyle(.plain)

                Button {
                    imgVM.showAddNodeSheet = true
                } label: {
                    HStack(spacing: 5) {
                        Image(systemName: "server.rack")
                            .font(.system(size: 11.5, weight: .medium))
                            .foregroundStyle(pal.accent)
                        Text("Remote")
                            .font(.system(size: 12, weight: .medium))
                            .foregroundStyle(pal.textPrimary)
                    }
                    .frame(maxWidth: .infinity)
                    .padding(.vertical, 7)
                    .background(RoundedRectangle(cornerRadius: 8, style: .continuous).fill(pal.subtle))
                }
                .buttonStyle(.plain)
            }
            .padding(10)
        }
        .frame(width: 248)
        .background(
            ZStack {
                VisualEffectView(material: .sidebar, isDark: colorScheme == .dark)
                pal.sidebarBg
            }
        )
        .overlay(alignment: .trailing) {
            Rectangle().fill(pal.hairline).frame(width: 1)
        }
    }

    private func historyRow(_ rec: ImageGenerationRecord) -> some View {
        let isActive = imgVM.selectedRecord?.id == rec.id && !imgVM.isGenerating
        let isHover = hoveredId == rec.id
        return HStack(spacing: 9) {
            if let img = NSImage(contentsOfFile: rec.imagePath) {
                Image(nsImage: img)
                    .resizable()
                    .scaledToFill()
                    .frame(width: 38, height: 38)
                    .clipShape(RoundedRectangle(cornerRadius: 7, style: .continuous))
                    .overlay(RoundedRectangle(cornerRadius: 7, style: .continuous).stroke(pal.hairline, lineWidth: 0.6))
            } else {
                RoundedRectangle(cornerRadius: 7, style: .continuous)
                    .fill(pal.subtle)
                    .frame(width: 38, height: 38)
            }

            VStack(alignment: .leading, spacing: 2) {
                Text(rec.prompt)
                    .font(.system(size: 12.5, weight: isActive ? .medium : .regular))
                    .foregroundStyle(pal.textPrimary)
                    .lineLimit(1)
                    .truncationMode(.tail)
                HStack(spacing: 5) {
                    Text(rec.isEdit ? "Edit" : "T2I")
                        .font(.system(size: 10, weight: .semibold))
                        .foregroundStyle(rec.isEdit ? pal.purple : pal.accent)
                    Text("\(rec.width)px")
                        .font(.system(size: 10.5).monospacedDigit())
                        .foregroundStyle(pal.textTertiary)
                    if rec.stats.totalSec > 0 {
                        Text(String(format: "%.1fs", rec.stats.totalSec))
                            .font(.system(size: 10.5).monospacedDigit())
                            .foregroundStyle(pal.textTertiary)
                    }
                }
            }

            Spacer(minLength: 2)

            if isHover {
                let th = hoveredTrashId == rec.id
                Button {
                    withAnimation(.spring(response: 0.25, dampingFraction: 0.90)) {
                        imgVM.deleteRecord(rec.id)
                    }
                } label: {
                    Image(systemName: "trash")
                        .font(.system(size: 11, weight: .medium))
                        .foregroundStyle(th ? Color.red : pal.textSecondary)
                        .frame(width: 22, height: 22)
                        .background(RoundedRectangle(cornerRadius: 5).fill(th ? Color.red.opacity(0.12) : Color.clear))
                }
                .buttonStyle(PressScaleButtonStyle(scale: 0.92))
                .onHover { hoveredTrashId = $0 ? rec.id : (hoveredTrashId == rec.id ? nil : hoveredTrashId) }
            }
        }
        .padding(.horizontal, 8)
        .padding(.vertical, 6)
        .background(
            RoundedRectangle(cornerRadius: 9, style: .continuous)
                .fill(isActive ? pal.subtleHover : (isHover ? pal.subtle : Color.clear))
        )
        .contentShape(RoundedRectangle(cornerRadius: 9, style: .continuous))
        .onHover { hoveredId = $0 ? rec.id : (hoveredId == rec.id ? nil : hoveredId) }
        .onTapGesture {
            imgVM.selectedRecordId = rec.id
            imgVM.promptText = rec.prompt
        }
    }
}

// MARK: - Before / After Draggable Split View for Img2Img Edits

struct BeforeAfterImageView: View {
    let beforeImage: NSImage
    let afterImage: NSImage
    @State private var splitRatio: CGFloat = 0.5
    @State private var isDragging: Bool = false

    var body: some View {
        GeometryReader { geo in
            let w = geo.size.width
            let h = geo.size.height
            let splitX = max(16, min(w - 16, w * splitRatio))

            ZStack(alignment: .leading) {
                Image(nsImage: afterImage)
                    .resizable()
                    .scaledToFit()
                    .frame(width: w, height: h)

                Image(nsImage: beforeImage)
                    .resizable()
                    .scaledToFit()
                    .frame(width: w, height: h)
                    .mask(
                        HStack(spacing: 0) {
                            Rectangle().frame(width: splitX)
                            Spacer(minLength: 0)
                        }
                    )

                // Crisp divider line + Apple-native drag handle
                ZStack {
                    Rectangle()
                        .fill(Color.white.opacity(0.92))
                        .frame(width: 1.5, height: h)
                        .shadow(color: .black.opacity(0.35), radius: 3)

                    Circle()
                        .fill(Color.white)
                        .frame(width: isDragging ? 30 : 26, height: isDragging ? 30 : 26)
                        .shadow(color: .black.opacity(0.28), radius: 8, y: 2)
                        .overlay(
                            Image(systemName: "arrow.left.and.right")
                                .font(.system(size: 10.5, weight: .bold))
                                .foregroundStyle(Color.black.opacity(0.75))
                        )
                        .animation(.spring(response: 0.22, dampingFraction: 0.8), value: isDragging)
                }
                .position(x: splitX, y: h * 0.5)
                .gesture(
                    DragGesture(minimumDistance: 0)
                        .onChanged { val in
                            isDragging = true
                            splitRatio = max(0.04, min(0.96, val.location.x / max(1, w)))
                        }
                        .onEnded { _ in isDragging = false }
                )

                // Corner pills
                VStack {
                    HStack {
                        Text("Original")
                            .font(.system(size: 11, weight: .semibold))
                            .foregroundStyle(.white)
                            .padding(.horizontal, 8)
                            .padding(.vertical, 3.5)
                            .background(Capsule().fill(Color.black.opacity(0.55)))
                        Spacer()
                        Text("Edited")
                            .font(.system(size: 11, weight: .semibold))
                            .foregroundStyle(.white)
                            .padding(.horizontal, 8)
                            .padding(.vertical, 3.5)
                            .background(Capsule().fill(Color.black.opacity(0.55)))
                    }
                    .padding(12)
                    Spacer()
                }
            }
        }
    }
}

// MARK: - Main Image Studio Center Canvas

struct ImageStudioCanvasView: View {
    @ObservedObject var imgVM: ImageStudioViewModel
    @Binding var inspectorOpen: Bool
    @Environment(\.colorScheme) private var colorScheme

    @State private var isDropTargeted: Bool = false
    @State private var compareMode: Bool = true
    @State private var hoverCanvas: Bool = false
    @FocusState private var promptFocused: Bool

    private var pal: AppPalette { AppPalette(isDark: colorScheme == .dark) }

    private let starterPrompts: [(String, String)] = [
        ("Product + Text", "A minimalist studio product photograph of a matte white ceramic coffee cup with bold navy blue text reading UNDERTOW resting on a dark wet basalt rock beside turquoise ocean waves, crisp morning sunlight, sharp typography"),
        ("Swiss Poster", "A dramatic architectural poster of a retro-futuristic brutalist lighthouse perched on jagged black ocean cliffs under a deep indigo twilight sky, bold clean Swiss sans-serif title at the top reading UNDERTOW, glowing amber beacon light"),
        ("Macro Hardware", "Macro product photography of a brushed anodized titanium silicon wafer glowing with subtle sapphire edge lighting on dark slate, shallow depth of field, studio rim light"),
    ]

    var body: some View {
        ZStack(alignment: .bottom) {
            pal.canvas

            // Main Stage Area (leaves room for 52pt topbar and floating composer dock)
            VStack(spacing: 0) {
                Spacer(minLength: 60)

                stageContent
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                    .padding(.horizontal, 28)

                Spacer(minLength: 148)
            }

            // Drag & Drop Highlight Overlay
            if isDropTargeted {
                RoundedRectangle(cornerRadius: 18, style: .continuous)
                    .strokeBorder(pal.accent, style: StrokeStyle(lineWidth: 2, dash: [8, 6]))
                    .background(RoundedRectangle(cornerRadius: 18, style: .continuous).fill(pal.accent.opacity(0.08)))
                    .overlay(
                        VStack(spacing: 8) {
                            Image(systemName: "photo.badge.plus")
                                .font(.system(size: 32, weight: .medium))
                                .foregroundStyle(pal.accent)
                            Text("Drop image to edit with Undertow-DiT")
                                .font(.system(size: 14, weight: .semibold))
                                .foregroundStyle(pal.textPrimary)
                        }
                    )
                    .padding(24)
                    .padding(.top, 56)
                    .allowsHitTesting(false)
            }

            // Toast
            if let toast = imgVM.statusToast {
                VStack {
                    Text(toast)
                        .font(.system(size: 12, weight: .medium))
                        .foregroundStyle(pal.canvas)
                        .padding(.horizontal, 14)
                        .padding(.vertical, 6.5)
                        .background(Capsule().fill(pal.textPrimary.opacity(0.92)))
                        .shadow(color: .black.opacity(0.18), radius: 14, y: 5)
                        .padding(.top, 60)
                    Spacer()
                }
                .transition(.move(edge: .top).combined(with: .opacity))
                .zIndex(30)
            }

            // Floating Composer Dock
            composerDock
                .padding(.horizontal, 24)
                .padding(.bottom, 18)
        }
        .onDrop(of: [.fileURL, .image], isTargeted: $isDropTargeted) { providers in
            handleDrop(providers)
        }
    }

    @ViewBuilder
    private var stageContent: some View {
        let _ = imgVM.imageRefreshToken
        if imgVM.isGenerating {
            generatingStage
        } else if let rec = imgVM.selectedRecord, let img = NSImage(contentsOfFile: rec.imagePath) {
            completedImageStage(rec: rec, image: img)
        } else {
            emptyStage
        }
    }

    private var emptyStage: some View {
        VStack(spacing: 18) {
            ZStack {
                Circle()
                    .fill(pal.accentSoft)
                    .frame(width: 58, height: 58)
                Image(systemName: "wand.and.stars")
                    .font(.system(size: 24, weight: .medium))
                    .foregroundStyle(pal.accent)
            }

            VStack(spacing: 6) {
                Text("Undertow Image Studio")
                    .font(.system(size: 20, weight: .semibold))
                    .tracking(-0.3)
                    .foregroundStyle(pal.textPrimary)
                Text(imgVM.activeBundle != nil
                     ? "Stream frontier DiT weights directly off NVMe inside 3 GiB RAM. Drop any photo here to edit."
                     : "Add a packed .udit bundle (or finish downloading Ideogram 4.6) to start generating.")
                    .font(.system(size: 13))
                    .foregroundStyle(pal.textSecondary)
                    .multilineTextAlignment(.center)
                    .frame(maxWidth: 440)
            }

            if imgVM.activeBundle == nil {
                HStack(spacing: 10) {
                    Button {
                        imgVM.showAddNodeSheet = true
                    } label: {
                        HStack(spacing: 6) {
                            Image(systemName: "server.rack")
                            Text("Connect Remote Node...")
                        }
                        .font(.system(size: 13, weight: .semibold))
                        .foregroundStyle(.white)
                        .padding(.horizontal, 16)
                        .padding(.vertical, 8)
                        .background(Capsule().fill(pal.accent))
                    }
                    .buttonStyle(PressScaleButtonStyle())

                    Button {
                        imgVM.addBundleViaPanel()
                    } label: {
                        HStack(spacing: 6) {
                            Image(systemName: "folder.badge.plus")
                            Text("Select Local .udit...")
                        }
                        .font(.system(size: 13, weight: .medium))
                        .foregroundStyle(pal.textPrimary)
                        .padding(.horizontal, 14)
                        .padding(.vertical, 8)
                        .background(Capsule().fill(pal.subtle))
                        .overlay(Capsule().stroke(pal.hairline, lineWidth: 0.7))
                    }
                    .buttonStyle(PressScaleButtonStyle())
                }
            } else {
                HStack(spacing: 8) {
                    ForEach(starterPrompts, id: \.0) { label, fullPrompt in
                        Button {
                            imgVM.promptText = fullPrompt
                            promptFocused = true
                        } label: {
                            Text(label)
                                .font(.system(size: 12, weight: .medium))
                                .foregroundStyle(pal.textSecondary)
                                .padding(.horizontal, 11)
                                .padding(.vertical, 6)
                                .background(Capsule().fill(pal.subtle))
                                .overlay(Capsule().stroke(pal.hairline, lineWidth: 0.7))
                        }
                        .buttonStyle(PressScaleButtonStyle())
                    }
                }
            }

            if let err = imgVM.errorMessage {
                Text(err)
                    .font(.system(size: 12))
                    .foregroundStyle(Color.red)
                    .padding(.horizontal, 14)
                    .padding(.vertical, 8)
                    .background(RoundedRectangle(cornerRadius: 10).fill(Color.red.opacity(0.10)))
                    .frame(maxWidth: 500)
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    private var generatingStage: some View {
        VStack(spacing: 16) {
            ZStack {
                RoundedRectangle(cornerRadius: 16, style: .continuous)
                    .fill(pal.subtle)
                    .overlay(RoundedRectangle(cornerRadius: 16, style: .continuous).stroke(pal.hairline, lineWidth: 0.8))

                if let prev = imgVM.livePreviewImage {
                    Image(nsImage: prev)
                        .resizable()
                        .interpolation(.high)
                        .scaledToFit()
                        .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
                        .blur(radius: imgVM.currentStep < imgVM.totalSteps ? 1.5 : 0.3)
                        .animation(.easeOut(duration: 0.25), value: imgVM.currentStep)
                } else {
                    VStack(spacing: 10) {
                        ProgressView()
                            .controlSize(.regular)
                        Text(phaseLabel)
                            .font(.system(size: 13, weight: .medium))
                            .foregroundStyle(pal.textSecondary)
                    }
                }
            }
            .aspectRatio(CGFloat(imgVM.settings.width) / CGFloat(max(1, imgVM.settings.height)), contentMode: .fit)
            .frame(maxWidth: 540, maxHeight: 460)
            .shadow(color: pal.cardShadow, radius: 18, y: 8)

            // Crisp live step progress bar
            VStack(spacing: 7) {
                ProgressView(value: progressFraction)
                    .tint(pal.accent)
                    .frame(maxWidth: 380)

                HStack(spacing: 10) {
                    Text(phaseLabel)
                        .font(.system(size: 12, weight: .semibold))
                        .foregroundStyle(pal.textPrimary)
                    if imgVM.liveMsPerLayer > 0 {
                        Text(String(format: "%.1f ms/L", imgVM.liveMsPerLayer))
                            .font(.system(size: 11.5).monospacedDigit())
                            .foregroundStyle(pal.textSecondary)
                    }
                    if imgVM.liveFootprintGiB > 0 {
                        Text(String(format: "%.2f GiB", imgVM.liveFootprintGiB))
                            .font(.system(size: 11.5).monospacedDigit())
                            .foregroundStyle(pal.green)
                    }
                    if imgVM.liveCondCached {
                        Text("Cond-KV")
                            .font(.system(size: 10.5, weight: .semibold))
                            .foregroundStyle(pal.purple)
                            .padding(.horizontal, 6)
                            .padding(.vertical, 2)
                            .background(Capsule().fill(pal.purple.opacity(0.14)))
                    }
                }
            }
        }
    }

    private func completedImageStage(rec: ImageGenerationRecord, image: NSImage) -> some View {
        let refImg: NSImage? = rec.refImagePath.flatMap { NSImage(contentsOfFile: $0) }
        let ratio = CGFloat(rec.width) / CGFloat(max(1, rec.height))

        return VStack(spacing: 12) {
            ZStack(alignment: .bottom) {
                Group {
                    if let ref = refImg, compareMode {
                        BeforeAfterImageView(beforeImage: ref, afterImage: image)
                    } else {
                        Image(nsImage: image)
                            .resizable()
                            .scaledToFit()
                    }
                }
                .aspectRatio(ratio, contentMode: .fit)
                .frame(maxWidth: 620, maxHeight: 500)
                .clipShape(RoundedRectangle(cornerRadius: 16, style: .continuous))
                .overlay(RoundedRectangle(cornerRadius: 16, style: .continuous).stroke(pal.hairline, lineWidth: 0.8))
                .shadow(color: pal.cardShadow, radius: 20, y: 10)

                // Floating action bar on hover
                if hoverCanvas {
                    HStack(spacing: 6) {
                        if refImg != nil {
                            Button {
                                withAnimation(.easeOut(duration: 0.16)) { compareMode.toggle() }
                            } label: {
                                Label(compareMode ? "Result Only" : "Compare", systemImage: "slider.horizontal.below.rectangle")
                                    .font(.system(size: 11.5, weight: .semibold))
                            }
                            .buttonStyle(CanvasActionPillStyle())
                        }
                        Button { imgVM.useRecordAsReference(rec) } label: {
                            Label("Edit This", systemImage: "wand.and.rays")
                                .font(.system(size: 11.5, weight: .semibold))
                        }
                        .buttonStyle(CanvasActionPillStyle())

                        Button { imgVM.copyImage(rec) } label: {
                            Label("Copy", systemImage: "doc.on.doc")
                                .font(.system(size: 11.5, weight: .semibold))
                        }
                        .buttonStyle(CanvasActionPillStyle())

                        Button { imgVM.exportImage(rec) } label: {
                            Label("Save PNG", systemImage: "square.and.arrow.down")
                                .font(.system(size: 11.5, weight: .semibold))
                        }
                        .buttonStyle(CanvasActionPillStyle())
                    }
                    .padding(.bottom, 12)
                    .transition(.opacity.combined(with: .move(edge: .bottom)))
                }
            }
            .onHover { h in
                withAnimation(.easeOut(duration: 0.14)) { hoverCanvas = h }
            }

            // Minimal quiet stats strip (click opens Inspector)
            Button {
                withAnimation(.spring(response: 0.30, dampingFraction: 0.90)) {
                    inspectorOpen = true
                }
            } label: {
                HStack(spacing: 8) {
                    Text("\(rec.width)×\(rec.height)")
                    Text("·").foregroundStyle(pal.textTertiary)
                    Text("\(rec.steps) steps")
                    if rec.stats.totalSec > 0 {
                        Text("·").foregroundStyle(pal.textTertiary)
                        Text(String(format: "%.1fs", rec.stats.totalSec))
                    }
                    if rec.stats.peakFootprintGiB > 0 {
                        Text("·").foregroundStyle(pal.textTertiary)
                        Text(String(format: "%.2f GiB peak", rec.stats.peakFootprintGiB))
                            .foregroundStyle(pal.green)
                    }
                    if rec.freezeCondPeriod > 0 {
                        Text("·").foregroundStyle(pal.textTertiary)
                        Text("Cond-KV")
                            .foregroundStyle(pal.purple)
                    }
                    if !rec.stats.nodeLabel.isEmpty && rec.stats.nodeLabel != "Local" {
                        Text("·").foregroundStyle(pal.textTertiary)
                        Text(rec.stats.nodeLabel)
                            .foregroundStyle(pal.accent)
                    }
                }
                .font(.system(size: 11.5, weight: .medium).monospacedDigit())
                .foregroundStyle(pal.textSecondary)
                .padding(.horizontal, 12)
                .padding(.vertical, 5)
                .background(Capsule().fill(pal.subtle))
            }
            .buttonStyle(.plain)
        }
    }

    private var composerDock: some View {
        VStack(alignment: .leading, spacing: 8) {
            // Optional attached reference image chip for Img2Img Edit
            if let refPath = imgVM.refImagePath {
                HStack(spacing: 8) {
                    if let thumb = NSImage(contentsOfFile: refPath) {
                        Image(nsImage: thumb)
                            .resizable()
                            .scaledToFill()
                            .frame(width: 28, height: 28)
                            .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
                    }
                    VStack(alignment: .leading, spacing: 1) {
                        Text("Editing reference image")
                            .font(.system(size: 11, weight: .semibold))
                            .foregroundStyle(pal.purple)
                        Text(URL(fileURLWithPath: refPath).lastPathComponent)
                            .font(.system(size: 11))
                            .foregroundStyle(pal.textSecondary)
                            .lineLimit(1)
                    }
                    Spacer()
                    Button {
                        withAnimation(.easeOut(duration: 0.14)) { imgVM.clearReference() }
                    } label: {
                        Image(systemName: "xmark.circle.fill")
                            .font(.system(size: 13))
                            .foregroundStyle(pal.textTertiary)
                    }
                    .buttonStyle(.plain)
                }
                .padding(.horizontal, 10)
                .padding(.vertical, 6)
                .background(RoundedRectangle(cornerRadius: 10, style: .continuous).fill(pal.purple.opacity(0.10)))
            }

            // Prompt input
            TextField(imgVM.refImagePath == nil ? "Describe an image to generate..." : "Describe what to change in this image...",
                      text: $imgVM.promptText, axis: .vertical)
                .textFieldStyle(.plain)
                .font(.system(size: 14))
                .foregroundStyle(pal.textPrimary)
                .lineLimit(1...5)
                .focused($promptFocused)
                .onSubmit {
                    if !NSEvent.modifierFlags.contains(.shift) {
                        imgVM.generate()
                    }
                }
                .padding(.horizontal, 4)
                .padding(.top, 2)

            // Compact bottom controls bar
            HStack(spacing: 8) {
                // Attach Reference Image
                Button {
                    imgVM.pickReferenceImage()
                } label: {
                    HStack(spacing: 5) {
                        Image(systemName: "photo.badge.plus")
                            .font(.system(size: 11.5, weight: .medium))
                        Text(imgVM.refImagePath == nil ? "Attach Ref" : "Change Ref")
                            .font(.system(size: 11.5, weight: .medium))
                    }
                    .foregroundStyle(imgVM.refImagePath != nil ? pal.purple : pal.textSecondary)
                    .padding(.horizontal, 9)
                    .padding(.vertical, 5)
                    .background(Capsule().fill(pal.subtle))
                }
                .buttonStyle(PressScaleButtonStyle())

                // Quick Resolution Menu
                Menu {
                    ForEach(ImageSizePreset.all) { preset in
                        Button("\(preset.label)  (\(preset.badge))") {
                            imgVM.settings.width = preset.width
                            imgVM.settings.height = preset.height
                            imgVM.saveSettings()
                        }
                    }
                } label: {
                    HStack(spacing: 4) {
                        Image(systemName: "aspectratio")
                            .font(.system(size: 11))
                        Text("\(imgVM.settings.width)×\(imgVM.settings.height)")
                            .font(.system(size: 11.5, weight: .medium).monospacedDigit())
                    }
                    .foregroundStyle(pal.textSecondary)
                    .padding(.horizontal, 9)
                    .padding(.vertical, 5)
                    .background(Capsule().fill(pal.subtle))
                }
                .menuStyle(.borderlessButton)
                .fixedSize()

                // Quick Steps Toggle (8 Fast vs 12 Exact)
                Button {
                    imgVM.settings.steps = (imgVM.settings.steps <= 8) ? 12 : 8
                    imgVM.saveSettings()
                } label: {
                    HStack(spacing: 4) {
                        Image(systemName: imgVM.settings.steps <= 8 ? "bolt.fill" : "sparkles")
                            .font(.system(size: 10.5))
                        Text(imgVM.settings.steps <= 8 ? "Fast · \(imgVM.settings.steps)" : "Exact · \(imgVM.settings.steps)")
                            .font(.system(size: 11.5, weight: .medium).monospacedDigit())
                    }
                    .foregroundStyle(imgVM.settings.steps <= 8 ? pal.amber : pal.accent)
                    .padding(.horizontal, 9)
                    .padding(.vertical, 5)
                    .background(Capsule().fill(imgVM.settings.steps <= 8 ? pal.amberSoft : pal.accentSoft))
                }
                .buttonStyle(PressScaleButtonStyle())

                Spacer()

                if imgVM.isGenerating {
                    Button {
                        imgVM.stopGeneration()
                    } label: {
                        HStack(spacing: 5) {
                            Image(systemName: "stop.fill").font(.system(size: 10))
                            Text("Stop").font(.system(size: 12.5, weight: .semibold))
                        }
                        .foregroundStyle(.white)
                        .padding(.horizontal, 13)
                        .padding(.vertical, 6.5)
                        .background(Capsule().fill(Color.red))
                    }
                    .buttonStyle(PressScaleButtonStyle())
                } else {
                    let canRun = !imgVM.promptText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty && imgVM.activeBundle != nil
                    Button {
                        imgVM.generate()
                    } label: {
                        HStack(spacing: 5) {
                            Image(systemName: imgVM.refImagePath == nil ? "arrow.up" : "wand.and.stars")
                                .font(.system(size: 11.5, weight: .bold))
                            Text(imgVM.refImagePath == nil ? "Generate" : "Edit")
                                .font(.system(size: 12.5, weight: .semibold))
                        }
                        .foregroundStyle(.white)
                        .padding(.horizontal, 14)
                        .padding(.vertical, 6.5)
                        .background(Capsule().fill(canRun ? pal.accent : pal.textTertiary.opacity(0.35)))
                    }
                    .disabled(!canRun)
                    .buttonStyle(PressScaleButtonStyle())
                }
            }
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 12)
        .frame(maxWidth: 740)
        .background(
            RoundedRectangle(cornerRadius: 18, style: .continuous)
                .fill(pal.composerBg)
                .shadow(color: pal.cardShadow, radius: 18, y: 6)
        )
        .overlay(
            RoundedRectangle(cornerRadius: 18, style: .continuous)
                .stroke(promptFocused ? pal.accent.opacity(0.55) : pal.strongBorder, lineWidth: promptFocused ? 1.1 : 0.8)
        )
    }

    private var phaseLabel: String {
        switch imgVM.currentPhase {
        case "text": return "Phase 1 · Qwen3-VL Text Encoder"
        case "ref":  return "Phase 1.5 · Flux2 Ref Encoder"
        case "dit":  return "Phase 2 · Step \(imgVM.currentStep)/\(imgVM.totalSteps)"
        case "vae":  return "Phase 3 · Flux2 Tiled VAE Decode"
        default:     return "Starting..."
        }
    }

    private var progressFraction: Double {
        switch imgVM.currentPhase {
        case "text": return 0.06
        case "ref":  return 0.12
        case "dit":
            let frac = Double(imgVM.currentStep) / Double(max(1, imgVM.totalSteps))
            return 0.12 + 0.80 * frac
        case "vae":  return 0.96
        default:     return 0.02
        }
    }

    private func handleDrop(_ providers: [NSItemProvider]) -> Bool {
        for p in providers {
            if p.hasItemConformingToTypeIdentifier(UTType.fileURL.identifier) {
                p.loadItem(forTypeIdentifier: UTType.fileURL.identifier, options: nil) { item, _ in
                    guard let data = item as? Data,
                          let url = URL(dataRepresentation: data, relativeTo: nil)
                    else { return }
                    let ext = url.pathExtension.lowercased()
                    if ["png", "jpg", "jpeg", "webp", "heic", "tiff"].contains(ext) {
                        Task { @MainActor in
                            imgVM.refImagePath = url.path
                            imgVM.showToast("Reference attached: \(url.lastPathComponent)")
                        }
                    }
                }
                return true
            }
        }
        return false
    }
}

private struct CanvasActionPillStyle: ButtonStyle {
    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .foregroundStyle(.white)
            .padding(.horizontal, 11)
            .padding(.vertical, 6)
            .background(Capsule().fill(Color.black.opacity(configuration.isPressed ? 0.85 : 0.68)))
            .scaleEffect(configuration.isPressed ? 0.96 : 1.0)
    }
}

// MARK: - Progressive Disclosure Inspector for Image Studio (with ? InfoTips)

struct ImageStudioInspectorView: View {
    @ObservedObject var imgVM: ImageStudioViewModel
    @Binding var inspectorOpen: Bool
    @Environment(\.colorScheme) private var colorScheme

    private var pal: AppPalette { AppPalette(isDark: colorScheme == .dark) }

    var body: some View {
        VStack(spacing: 0) {
            HStack {
                Text("DiT Inspector")
                    .font(.system(size: 13, weight: .semibold))
                    .foregroundStyle(pal.textPrimary)
                Spacer()
                MacIconButton(systemName: "xmark", tooltip: "Close Inspector (⌘I)") {
                    withAnimation(.spring(response: 0.30, dampingFraction: 0.90)) {
                        inspectorOpen = false
                    }
                }
            }
            .padding(.horizontal, 14)
            .frame(height: 52)

            Divider().overlay(pal.hairline)

            ScrollView {
                VStack(alignment: .leading, spacing: 18) {
                    computeNodeSection
                    telemetrySection
                    tuningSection
                    bundleSection
                }
                .padding(14)
            }
        }
        .frame(width: 288)
        .background(
            ZStack {
                VisualEffectView(material: .sidebar, isDark: colorScheme == .dark)
                pal.inspectorBg
            }
        )
        .overlay(alignment: .leading) {
            Rectangle().fill(pal.hairline).frame(width: 1)
        }
    }

    private var computeNodeSection: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 6) {
                Text("COMPUTE NODE")
                    .font(.system(size: 10.5, weight: .semibold))
                    .tracking(0.5)
                    .foregroundStyle(pal.textTertiary)
                InfoTip(
                    title: "Local or Remote Apple Silicon",
                    explanation: "Run locally on this Mac or stream live steps and lossless renders from any Mac running undertowd over LAN or Tailscale."
                )
                Spacer()
                Button("+ Add") { imgVM.showAddNodeSheet = true }
                    .font(.system(size: 11, weight: .semibold))
                    .foregroundStyle(pal.accent)
                    .buttonStyle(.plain)
            }

            // Local row
            let isLocal = imgVM.activeNode == nil
            Button { imgVM.selectLocalNode() } label: {
                HStack(spacing: 8) {
                    Image(systemName: "laptopcomputer")
                        .font(.system(size: 12))
                        .foregroundStyle(isLocal ? pal.accent : pal.textSecondary)
                    VStack(alignment: .leading, spacing: 1) {
                        Text("This Mac (Local)")
                            .font(.system(size: 12.5, weight: .semibold))
                            .foregroundStyle(pal.textPrimary)
                        Text("Direct Metal 3 + NVMe")
                            .font(.system(size: 10.5))
                            .foregroundStyle(pal.textTertiary)
                    }
                    Spacer()
                    if isLocal {
                        Image(systemName: "checkmark.circle.fill").foregroundStyle(pal.accent)
                    }
                }
                .padding(9)
                .background(RoundedRectangle(cornerRadius: 9, style: .continuous).fill(isLocal ? pal.accentSoft : pal.subtle))
            }
            .buttonStyle(.plain)

            // Remote nodes
            ForEach(imgVM.settings.remoteNodes) { node in
                let active = imgVM.activeNode?.id == node.id
                let health = imgVM.nodeHealth[node.id]
                HStack(spacing: 6) {
                    Button { imgVM.selectRemoteNode(node) } label: {
                        HStack(spacing: 8) {
                            Circle()
                                .fill(health?.online == true ? pal.green : pal.amber)
                                .frame(width: 7, height: 7)
                            VStack(alignment: .leading, spacing: 1) {
                                Text(node.name)
                                    .font(.system(size: 12.5, weight: .semibold))
                                    .foregroundStyle(pal.textPrimary)
                                if let h = health, h.online {
                                    Text("\(h.chip) · \(h.latencyMs) ms")
                                        .font(.system(size: 10.5).monospacedDigit())
                                        .foregroundStyle(pal.textTertiary)
                                } else {
                                    Text(node.baseURL)
                                        .font(.system(size: 10.5))
                                        .foregroundStyle(pal.textTertiary)
                                        .lineLimit(1)
                                }
                            }
                            Spacer()
                            if active {
                                Image(systemName: "checkmark.circle.fill").foregroundStyle(pal.accent)
                            }
                        }
                        .padding(9)
                        .background(RoundedRectangle(cornerRadius: 9, style: .continuous).fill(active ? pal.accentSoft : pal.subtle))
                    }
                    .buttonStyle(.plain)

                    Button {
                        imgVM.removeRemoteNode(node)
                    } label: {
                        Image(systemName: "trash")
                            .font(.system(size: 10.5))
                            .foregroundStyle(pal.textTertiary)
                            .frame(width: 22, height: 22)
                    }
                    .buttonStyle(.plain)
                    .help("Remove remote node")
                }
            }
        }
    }

    private var telemetrySection: some View {
        let stats = imgVM.selectedRecord?.stats
        let peak = imgVM.isGenerating ? imgVM.liveFootprintGiB : (stats?.peakFootprintGiB ?? 0)
        let msL = imgVM.isGenerating ? imgVM.liveMsPerLayer : (stats?.msPerLayer ?? 0)

        return VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 6) {
                Text("LIVE TELEMETRY")
                    .font(.system(size: 10.5, weight: .semibold))
                    .tracking(0.5)
                    .foregroundStyle(pal.textTertiary)
                InfoTip(
                    title: "Phase-Aliased Streaming",
                    explanation: "Text Encoder, 34-layer FP8 DiT, and Flux2 VAE never live in RAM at the same time. Each phase frees its arena before the next starts."
                )
            }

            LazyVGrid(columns: [GridItem(.flexible()), GridItem(.flexible())], spacing: 8) {
                metricBox(
                    title: "Peak RAM",
                    value: peak > 0 ? String(format: "%.2f GiB", peak) : "-",
                    accent: pal.green,
                    tip: "Real macOS physical footprint (phys_footprint) across all 3 phases. Tiled VAE keeps 1024px under 3.5 GiB."
                )
                metricBox(
                    title: "Layer Time",
                    value: msL > 0 ? String(format: "%.1f ms", msL) : "-",
                    accent: pal.accent,
                    tip: "Wall time per DiT layer including overlapped NVMe streaming of the next layer via MTLIOCommandQueue."
                )
                metricBox(
                    title: "Swapouts",
                    value: stats != nil ? "\(stats!.swapouts)" : "0",
                    accent: (stats?.swapouts ?? 0) == 0 ? pal.green : pal.amber,
                    tip: "macOS VM swapouts during generation. F_GLOBAL_NOCACHE keeps OS file cache at zero so your Mac never freezes."
                )
                metricBox(
                    title: "Thermal",
                    value: (imgVM.isGenerating ? imgVM.liveThermal : (stats?.thermal ?? "nominal")).capitalized,
                    accent: pal.textPrimary,
                    tip: "Apple Silicon thermal state at completion."
                )
            }

            if let st = stats, st.totalSec > 0 {
                VStack(alignment: .leading, spacing: 5) {
                    Text(String(format: "Phase split · %.1fs total", st.totalSec))
                        .font(.system(size: 11, weight: .medium).monospacedDigit())
                        .foregroundStyle(pal.textSecondary)
                    HStack(spacing: 6) {
                        Text(String(format: "Text %.2fs", st.textSec))
                        if st.refSec > 0 { Text(String(format: "Ref %.2fs", st.refSec)) }
                        Text(String(format: "DiT %.1fs", st.ditSec))
                        Text(String(format: "VAE %.2fs", st.vaeSec))
                    }
                    .font(.system(size: 10.5).monospacedDigit())
                    .foregroundStyle(pal.textTertiary)
                }
                .padding(10)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(RoundedRectangle(cornerRadius: 10, style: .continuous).fill(pal.subtle))
            }
        }
    }

    private var tuningSection: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("GENERATION & ENGINE")
                .font(.system(size: 10.5, weight: .semibold))
                .tracking(0.5)
                .foregroundStyle(pal.textTertiary)

            // Steps slider
            VStack(alignment: .leading, spacing: 4) {
                HStack {
                    Text("Euler Steps")
                        .font(.system(size: 12.5, weight: .medium))
                    InfoTip(
                        title: "LogitNormal Flow Steps",
                        explanation: "8 native steps give ~1.4x speedup with sharp typography. 12 steps match Ideogram 4.6's exact default schedule."
                    )
                    Spacer()
                    Text("\(imgVM.settings.steps)")
                        .font(.system(size: 12, weight: .semibold).monospacedDigit())
                        .foregroundStyle(pal.accent)
                }
                Slider(
                    value: Binding(
                        get: { Double(imgVM.settings.steps) },
                        set: { imgVM.settings.steps = Int($0.rounded()); imgVM.saveSettings() }
                    ),
                    in: 4...20, step: 1
                )
                .controlSize(.small)
            }

            // Cond-KV Freeze selector
            VStack(alignment: .leading, spacing: 5) {
                HStack {
                    Text("Cond-KV Freeze (Edit)")
                        .font(.system(size: 12.5, weight: .medium))
                    InfoTip(
                        title: "Static Conditioning KV Cache",
                        explanation: "Caches the Reference Image + Prompt Keys/Values across DiT layers and skips recomputing them on intermediate steps. Cuts Edit FLOPs by ~20-25% with near-zero drift."
                    )
                    Spacer()
                }
                Picker("", selection: Binding(
                    get: { imgVM.settings.freezeCondPeriod },
                    set: { imgVM.settings.freezeCondPeriod = $0; imgVM.saveSettings() }
                )) {
                    Text("Off").tag(0)
                    Text("Every 4").tag(4)
                    Text("Every 6").tag(6)
                }
                .pickerStyle(.segmented)
                .controlSize(.small)
            }

            // Live 0-RAM Preview toggle
            HStack {
                Text("Live Step Preview")
                    .font(.system(size: 12.5, weight: .medium))
                InfoTip(
                    title: "Zero-RAM Linear Preview",
                    explanation: "Projects clean latent estimates directly to RGB after every DiT step in 0.4 ms using 0 MiB extra RAM - no mid-loop VAE spike."
                )
                Spacer()
                Toggle("", isOn: Binding(
                    get: { imgVM.settings.livePreviewEnabled },
                    set: { imgVM.settings.livePreviewEnabled = $0; imgVM.saveSettings() }
                ))
                .toggleStyle(.switch)
                .controlSize(.mini)
            }

            // Seed
            VStack(alignment: .leading, spacing: 6) {
                HStack {
                    Text("Random Seed")
                        .font(.system(size: 12.5, weight: .medium))
                    Spacer()
                    Toggle("", isOn: Binding(
                        get: { imgVM.settings.randomSeed },
                        set: { imgVM.settings.randomSeed = $0; imgVM.saveSettings() }
                    ))
                    .toggleStyle(.switch)
                    .controlSize(.mini)
                }
                if !imgVM.settings.randomSeed {
                    HStack {
                        Text("Seed")
                            .font(.system(size: 11.5))
                            .foregroundStyle(pal.textSecondary)
                        TextField("42", value: Binding(
                            get: { imgVM.settings.seed },
                            set: { imgVM.settings.seed = $0; imgVM.saveSettings() }
                        ), format: .number)
                        .textFieldStyle(.roundedBorder)
                        .controlSize(.small)
                        .font(.system(size: 12).monospacedDigit())
                    }
                }
            }
        }
        .padding(12)
        .background(RoundedRectangle(cornerRadius: 12, style: .continuous).fill(pal.subtle))
    }

    private var bundleSection: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text(".UDIT BUNDLES")
                    .font(.system(size: 10.5, weight: .semibold))
                    .tracking(0.5)
                    .foregroundStyle(pal.textTertiary)
                Spacer()
                Button("Refresh") { imgVM.refreshBundles() }
                    .font(.system(size: 11, weight: .medium))
                    .foregroundStyle(pal.accent)
                    .buttonStyle(.plain)
            }

            if imgVM.bundles.isEmpty {
                Text("No .udit bundles found in ~/undertow-data")
                    .font(.system(size: 11.5))
                    .foregroundStyle(pal.textTertiary)
            } else {
                ForEach(imgVM.bundles) { b in
                    let active = imgVM.activeBundle?.id == b.id
                    Button {
                        imgVM.settings.selectedBundlePath = b.path
                        imgVM.saveSettings()
                    } label: {
                        HStack {
                            VStack(alignment: .leading, spacing: 2) {
                                Text(b.name)
                                    .font(.system(size: 12.5, weight: .semibold))
                                    .foregroundStyle(pal.textPrimary)
                                Text(b.specLine)
                                    .font(.system(size: 10.5).monospacedDigit())
                                    .foregroundStyle(pal.textTertiary)
                            }
                            Spacer()
                            if active {
                                Image(systemName: "checkmark.circle.fill")
                                    .foregroundStyle(pal.accent)
                            }
                        }
                        .padding(9)
                        .background(RoundedRectangle(cornerRadius: 9, style: .continuous).fill(active ? pal.accentSoft : pal.subtle))
                    }
                    .buttonStyle(.plain)
                }
            }
        }
    }

    private func metricBox(title: String, value: String, accent: Color, tip: String) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack(spacing: 4) {
                Text(title)
                    .font(.system(size: 10.5, weight: .medium))
                    .foregroundStyle(pal.textTertiary)
                InfoTip(title: title, explanation: tip)
            }
            Text(value)
                .font(.system(size: 15, weight: .bold).monospacedDigit())
                .foregroundStyle(accent)
        }
        .padding(10)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(RoundedRectangle(cornerRadius: 10, style: .continuous).fill(pal.subtle))
    }
}

// MARK: - Add Remote Compute Node Sheet

struct AddRemoteNodeSheet: View {
    @ObservedObject var imgVM: ImageStudioViewModel
    @Environment(\.dismiss) private var dismiss
    @Environment(\.colorScheme) private var colorScheme

    @State private var name: String = ""
    @State private var urlStr: String = ""
    @State private var token: String = ""
    @State private var testing: Bool = false
    @State private var testStatus: NodeHealthStatus? = nil

    private var pal: AppPalette { AppPalette(isDark: colorScheme == .dark) }

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack {
                VStack(alignment: .leading, spacing: 2) {
                    Text("Connect Remote Undertow Node")
                        .font(.system(size: 15, weight: .semibold))
                        .foregroundStyle(pal.textPrimary)
                    Text("Stream live DiT steps and renders from any Mac running undertowd over LAN or Tailscale.")
                        .font(.system(size: 12))
                        .foregroundStyle(pal.textSecondary)
                }
                Spacer()
                Button { dismiss() } label: {
                    Image(systemName: "xmark.circle.fill")
                        .font(.system(size: 16))
                        .foregroundStyle(pal.textTertiary)
                }
                .buttonStyle(.plain)
            }

            VStack(alignment: .leading, spacing: 10) {
                VStack(alignment: .leading, spacing: 4) {
                    Text("Node URL (Tailscale / LAN)")
                        .font(.system(size: 11.5, weight: .medium))
                        .foregroundStyle(pal.textSecondary)
                    TextField("http://100.x.y.z:7842 or http://mac-studio.local:7842", text: $urlStr)
                        .textFieldStyle(.roundedBorder)
                        .font(.system(size: 12.5))
                }

                HStack(spacing: 10) {
                    VStack(alignment: .leading, spacing: 4) {
                        Text("Label (optional)")
                            .font(.system(size: 11.5, weight: .medium))
                            .foregroundStyle(pal.textSecondary)
                        TextField("Mac Studio", text: $name)
                            .textFieldStyle(.roundedBorder)
                            .font(.system(size: 12.5))
                    }
                    VStack(alignment: .leading, spacing: 4) {
                        Text("Bearer Token (optional)")
                            .font(.system(size: 11.5, weight: .medium))
                            .foregroundStyle(pal.textSecondary)
                        SecureField("Optional", text: $token)
                            .textFieldStyle(.roundedBorder)
                            .font(.system(size: 12.5))
                    }
                }
            }

            if let st = testStatus {
                HStack(spacing: 8) {
                    Image(systemName: st.online ? "checkmark.circle.fill" : "exclamationmark.triangle.fill")
                        .foregroundStyle(st.online ? pal.green : Color.red)
                    if st.online {
                        Text("Connected: \(st.nodeName) · \(st.chip) · \(Int(st.ramGiB)) GiB · \(st.latencyMs) ms")
                            .font(.system(size: 12, weight: .medium))
                            .foregroundStyle(pal.textPrimary)
                    } else {
                        Text("Failed: \(st.error ?? "Unreachable")")
                            .font(.system(size: 12))
                            .foregroundStyle(Color.red)
                    }
                }
                .padding(10)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(RoundedRectangle(cornerRadius: 9).fill(st.online ? pal.greenSoft : Color.red.opacity(0.10)))
            }

            VStack(alignment: .leading, spacing: 4) {
                Text("Start daemon on your server Mac:")
                    .font(.system(size: 11, weight: .medium))
                    .foregroundStyle(pal.textTertiary)
                Text("python3 tools/undertowd.py --port 7842 --models-dir ~/undertow-data")
                    .font(.system(size: 11, design: .monospaced))
                    .foregroundStyle(pal.textSecondary)
                    .textSelection(.enabled)
                    .padding(8)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(RoundedRectangle(cornerRadius: 7).fill(pal.codeBg))
            }

            HStack(spacing: 8) {
                Button {
                    guard !urlStr.trimmingCharacters(in: .whitespaces).isEmpty else { return }
                    testing = true
                    let u = urlStr, t = token
                    Task {
                        let res = await ImageStudioViewModel.testNodeConnection(baseURL: u, token: t)
                        await MainActor.run {
                            testing = false
                            testStatus = res
                            if res.online && name.isEmpty && !res.nodeName.isEmpty {
                                name = res.nodeName
                            }
                        }
                    }
                } label: {
                    HStack(spacing: 5) {
                        if testing { ProgressView().controlSize(.mini) }
                        Text("Test Connection")
                            .font(.system(size: 12.5, weight: .medium))
                    }
                    .padding(.horizontal, 12)
                    .padding(.vertical, 6.5)
                    .background(RoundedRectangle(cornerRadius: 8).fill(pal.subtle))
                }
                .buttonStyle(.plain)
                .disabled(testing || urlStr.trimmingCharacters(in: .whitespaces).isEmpty)

                Spacer()

                Button("Cancel") { dismiss() }
                    .buttonStyle(.plain)
                    .foregroundStyle(pal.textSecondary)
                    .padding(.horizontal, 10)

                Button {
                    imgVM.addRemoteNode(name: name, baseURL: urlStr, token: token)
                    dismiss()
                } label: {
                    Text("Connect & Save")
                        .font(.system(size: 12.5, weight: .semibold))
                        .foregroundStyle(.white)
                        .padding(.horizontal, 14)
                        .padding(.vertical, 6.5)
                        .background(RoundedRectangle(cornerRadius: 8).fill(pal.accent))
                }
                .buttonStyle(.plain)
                .disabled(urlStr.trimmingCharacters(in: .whitespaces).isEmpty)
            }
        }
        .padding(20)
        .frame(width: 490)
        .background(pal.elevated)
    }
}
