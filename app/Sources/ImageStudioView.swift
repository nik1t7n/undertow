import AppKit
import ImageIO
import SwiftUI
import UniformTypeIdentifiers

// MARK: - Lightweight Downsampled Thumbnail Cache (keeps GUI RAM tiny even with 100+ 1K renders)

@MainActor
final class ImageThumbnailCache {
    static let shared = ImageThumbnailCache()
    private let cache: NSCache<NSString, NSImage> = {
        let c = NSCache<NSString, NSImage>()
        c.countLimit = 128
        return c
    }()

    func thumbnail(for path: String, maxPixel: Int = 112) -> NSImage? {
        let key = "\(path)#\(maxPixel)" as NSString
        if let hit = cache.object(forKey: key) { return hit }
        let url = URL(fileURLWithPath: path)
        guard let src = CGImageSourceCreateWithURL(url as CFURL, nil) else { return nil }
        let opts: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceThumbnailMaxPixelSize: maxPixel,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceShouldCacheImmediately: true
        ]
        guard let cg = CGImageSourceCreateThumbnailAtIndex(src, 0, opts as CFDictionary) else { return nil }
        let img = NSImage(cgImage: cg, size: NSSize(width: cg.width, height: cg.height))
        cache.setObject(img, forKey: key)
        return img
    }
}

// MARK: - Left Sidebar: Variant C Collapsible Project Threads (Matches Chat Mental Model)

struct ImageStudioSidebarView: View {
    @ObservedObject var imgVM: ImageStudioViewModel
    @Binding var sidebarOpen: Bool
    @Environment(\.colorScheme) private var colorScheme
    @State private var hoveredThreadId: UUID? = nil
    @State private var hoveredTrashId: UUID? = nil
    @State private var collapsedGroups: Set<String> = []

    private var pal: AppPalette { AppPalette(isDark: colorScheme == .dark) }

    private var groupedThreads: [(String, [ImageProjectThread])] {
        let q = imgVM.searchQuery.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let filtered = imgVM.projectThreads.filter { th in
            q.isEmpty || th.versions.contains(where: { $0.prompt.lowercased().contains(q) })
        }
        let cal = Calendar.current
        var today: [ImageProjectThread] = []
        var yesterday: [ImageProjectThread] = []
        var earlier: [ImageProjectThread] = []
        for th in filtered {
            if cal.isDateInToday(th.updatedAt) { today.append(th) }
            else if cal.isDateInYesterday(th.updatedAt) { yesterday.append(th) }
            else { earlier.append(th) }
        }
        var out: [(String, [ImageProjectThread])] = []
        if !today.isEmpty { out.append(("Today", today)) }
        if !yesterday.isEmpty { out.append(("Yesterday", yesterday)) }
        if !earlier.isEmpty { out.append(("Earlier", earlier)) }
        return out
    }

    var body: some View {
        VStack(spacing: 0) {
            // Top bar (52pt height, aligned with traffic lights and main topbar)
            HStack(spacing: 4) {
                Spacer()
                MacIconButton(systemName: "sidebar.left", tooltip: "Hide Sidebar (⌘S)") {
                    withAnimation(.spring(response: 0.30, dampingFraction: 0.90)) {
                        sidebarOpen = false
                    }
                }
                MacIconButton(systemName: "square.and.pencil", tooltip: "New Image (⌘N)") {
                    imgVM.newCanvas()
                }
            }
            .padding(.horizontal, 12)
            .frame(height: 52)

            // Prominent "+ New Image" button
            Button {
                imgVM.newCanvas()
            } label: {
                HStack(spacing: 6) {
                    Image(systemName: "plus")
                        .font(.system(size: 12, weight: .semibold))
                    Text("New Image")
                        .font(.system(size: 12.5, weight: .semibold))
                    Spacer()
                    Text("⌘N")
                        .font(.system(size: 10, design: .monospaced))
                        .foregroundStyle(pal.textTertiary)
                }
                .foregroundStyle(pal.textPrimary)
                .padding(.horizontal, 11)
                .frame(height: 33)
                .background(RoundedRectangle(cornerRadius: 9, style: .continuous).fill(pal.subtleHover))
                .overlay(RoundedRectangle(cornerRadius: 9, style: .continuous).stroke(pal.hairline, lineWidth: 0.7))
            }
            .buttonStyle(PressScaleButtonStyle(scale: 0.98))
            .padding(.horizontal, 12)
            .padding(.bottom, 8)

            // Quiet search field
            HStack(spacing: 6) {
                Image(systemName: "magnifyingglass")
                    .font(.system(size: 11, weight: .medium))
                    .foregroundStyle(pal.textTertiary)
                TextField("Search projects", text: $imgVM.searchQuery)
                    .textFieldStyle(.plain)
                    .font(.system(size: 12))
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
            .frame(height: 28)
            .background(RoundedRectangle(cornerRadius: 8, style: .continuous).fill(pal.subtle))
            .overlay(RoundedRectangle(cornerRadius: 8, style: .continuous).stroke(pal.hairline, lineWidth: 0.6))
            .padding(.horizontal, 12)
            .padding(.bottom, 8)

            // Collapsible Date-Grouped Project Threads (Variant C)
            ScrollView {
                if groupedThreads.isEmpty {
                    VStack(spacing: 8) {
                        Image(systemName: "photo.on.rectangle.angled")
                            .font(.system(size: 24, weight: .light))
                            .foregroundStyle(pal.textTertiary)
                        Text(imgVM.history.isEmpty ? "Your image projects appear here" : "No matching projects")
                            .font(.system(size: 12))
                            .foregroundStyle(pal.textTertiary)
                            .multilineTextAlignment(.center)
                    }
                    .frame(maxWidth: .infinity)
                    .padding(.top, 56)
                    .padding(.horizontal, 16)
                } else {
                    LazyVStack(alignment: .leading, spacing: 2) {
                        ForEach(groupedThreads, id: \.0) { groupTitle, threads in
                            let isCollapsed = collapsedGroups.contains(groupTitle)
                            Button {
                                withAnimation(.spring(response: 0.24, dampingFraction: 0.90)) {
                                    if isCollapsed { collapsedGroups.remove(groupTitle) }
                                    else { collapsedGroups.insert(groupTitle) }
                                }
                            } label: {
                                HStack {
                                    Text("\(groupTitle) (\(threads.count))")
                                        .font(.system(size: 11, weight: .semibold))
                                        .tracking(0.2)
                                        .foregroundStyle(pal.textTertiary)
                                    Spacer()
                                    Image(systemName: isCollapsed ? "chevron.right" : "chevron.down")
                                        .font(.system(size: 9.5, weight: .bold))
                                        .foregroundStyle(pal.textTertiary)
                                }
                                .padding(.horizontal, 10)
                                .padding(.top, 10)
                                .padding(.bottom, 4)
                                .contentShape(Rectangle())
                            }
                            .buttonStyle(.plain)

                            if !isCollapsed {
                                ForEach(threads) { th in
                                    threadRow(th)
                                }
                            }
                        }
                    }
                    .padding(.horizontal, 8)
                    .padding(.bottom, 16)
                }
            }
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

    private func threadRow(_ th: ImageProjectThread) -> some View {
        let isActive = imgVM.activeThread?.id == th.id && !imgVM.isGenerating
        let isHover = hoveredThreadId == th.id
        let cover = th.latest

        return HStack(spacing: 9) {
            if let img = ImageThumbnailCache.shared.thumbnail(for: cover.imagePath, maxPixel: 96) {
                Image(nsImage: img)
                    .resizable()
                    .scaledToFill()
                    .frame(width: 36, height: 36)
                    .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
                    .overlay(RoundedRectangle(cornerRadius: 8, style: .continuous).stroke(pal.hairline, lineWidth: 0.6))
            } else {
                RoundedRectangle(cornerRadius: 8, style: .continuous)
                    .fill(pal.subtle)
                    .frame(width: 36, height: 36)
            }

            VStack(alignment: .leading, spacing: 2) {
                Text(th.title)
                    .font(.system(size: 12.5, weight: isActive ? .semibold : .regular))
                    .foregroundStyle(pal.textPrimary)
                    .lineLimit(1)
                    .truncationMode(.tail)
                HStack(spacing: 4) {
                    if th.versions.count > 1 {
                        Text("\(th.versions.count) versions")
                            .foregroundStyle(pal.accent)
                        Text("·").foregroundStyle(pal.textTertiary)
                    }
                    Text("\(cover.width)px")
                        .foregroundStyle(pal.textTertiary)
                    if cover.stats.totalSec > 0 {
                        Text("·").foregroundStyle(pal.textTertiary)
                        Text(String(format: "%.1fs", cover.stats.totalSec))
                            .foregroundStyle(pal.textTertiary)
                    }
                }
                .font(.system(size: 10.5).monospacedDigit())
            }

            Spacer(minLength: 2)

            if isHover {
                let trashHov = hoveredTrashId == th.id
                Button {
                    withAnimation(.spring(response: 0.24, dampingFraction: 0.90)) {
                        imgVM.deleteThread(th.id)
                    }
                } label: {
                    Image(systemName: "trash")
                        .font(.system(size: 11, weight: .medium))
                        .foregroundStyle(trashHov ? Color.red : pal.textSecondary)
                        .frame(width: 22, height: 22)
                        .background(RoundedRectangle(cornerRadius: 5).fill(trashHov ? Color.red.opacity(0.12) : Color.clear))
                }
                .buttonStyle(PressScaleButtonStyle(scale: 0.92))
                .onHover { hoveredTrashId = $0 ? th.id : (hoveredTrashId == th.id ? nil : hoveredTrashId) }
                .help("Delete project")
            }
        }
        .padding(.horizontal, 8)
        .padding(.vertical, 6)
        .background(
            RoundedRectangle(cornerRadius: 9, style: .continuous)
                .fill(isActive ? pal.subtleHover : (isHover ? pal.subtle : Color.clear))
        )
        .contentShape(RoundedRectangle(cornerRadius: 9, style: .continuous))
        .onHover { hoveredThreadId = $0 ? th.id : (hoveredThreadId == th.id ? nil : hoveredThreadId) }
        .onTapGesture {
            imgVM.refImagePath = nil
            imgVM.clearMask()
            imgVM.selectedRecordId = th.latest.id
            imgVM.promptText = th.latest.prompt
        }
    }
}

// MARK: - Interactive On-Canvas Brush & Vision Mask Painting Overlay

struct MaskPaintingOverlay: View {
    @ObservedObject var imgVM: ImageStudioViewModel
    @State private var currentStroke: MaskStroke? = nil
    @State private var hoverPoint: CGPoint? = nil

    var body: some View {
        GeometryReader { geo in
            let W = max(1, geo.size.width)
            let H = max(1, geo.size.height)
            let minDim = min(W, H)

            ZStack {
                // 1. Vision auto-generated mask tint (Background or Subject)
                if let preview = imgVM.maskBasePreview {
                    Image(nsImage: preview)
                        .resizable()
                        .scaledToFill()
                        .frame(width: W, height: H)
                        .allowsHitTesting(false)
                }

                // 2. User freehand brush + eraser strokes
                Canvas { context, size in
                    let md = min(size.width, size.height)
                    let allStrokes = imgVM.maskStrokes + (currentStroke.map { [$0] } ?? [])
                    for stroke in allStrokes {
                        guard !stroke.points.isEmpty else { continue }
                        let lw = max(4.0, stroke.radiusRatio * md * 2.0)
                        var path = Path()
                        if stroke.points.count == 1 {
                            let p = CGPoint(x: stroke.points[0].x * size.width, y: stroke.points[0].y * size.height)
                            path.addEllipse(in: CGRect(x: p.x - lw * 0.5, y: p.y - lw * 0.5, width: lw, height: lw))
                            context.fill(
                                path,
                                with: .color(stroke.isEraser ? Color.black.opacity(0.01) : Color(hex: 0x5B7AFF).opacity(0.50))
                            )
                        } else {
                            path.move(to: CGPoint(x: stroke.points[0].x * size.width, y: stroke.points[0].y * size.height))
                            for pt in stroke.points.dropFirst() {
                                path.addLine(to: CGPoint(x: pt.x * size.width, y: pt.y * size.height))
                            }
                            if stroke.isEraser {
                                context.blendMode = .destinationOut
                                context.stroke(path, with: .color(.white), style: StrokeStyle(lineWidth: lw, lineCap: .round, lineJoin: .round))
                                context.blendMode = .normal
                            } else {
                                context.stroke(path, with: .color(Color(hex: 0x5B7AFF).opacity(0.50)), style: StrokeStyle(lineWidth: lw, lineCap: .round, lineJoin: .round))
                            }
                        }
                    }
                }
                .allowsHitTesting(false)

                // 3. Live brush cursor ring while painting
                if imgVM.isBrushMode, let pt = hoverPoint {
                    let diam = max(8.0, imgVM.brushRadius * minDim * 2.0)
                    Circle()
                        .strokeBorder(imgVM.isEraser ? Color.white : Color(hex: 0x5B7AFF), lineWidth: 1.6)
                        .background(Circle().fill((imgVM.isEraser ? Color.white : Color(hex: 0x5B7AFF)).opacity(0.14)))
                        .frame(width: diam, height: diam)
                        .position(pt)
                        .allowsHitTesting(false)
                }
            }
            .contentShape(Rectangle())
            .onContinuousHover { phase in
                switch phase {
                case .active(let loc): hoverPoint = loc
                case .ended: hoverPoint = nil
                }
            }
            .gesture(
                DragGesture(minimumDistance: 0)
                    .onChanged { val in
                        guard imgVM.isBrushMode else { return }
                        let nx = max(0, min(1, val.location.x / W))
                        let ny = max(0, min(1, val.location.y / H))
                        hoverPoint = val.location
                        if currentStroke == nil {
                            imgVM.ensureEditSourceFromStage()
                            currentStroke = MaskStroke(
                                points: [CGPoint(x: nx, y: ny)],
                                radiusRatio: imgVM.brushRadius,
                                isEraser: imgVM.isEraser
                            )
                        } else {
                            currentStroke?.points.append(CGPoint(x: nx, y: ny))
                        }
                    }
                    .onEnded { _ in
                        guard imgVM.isBrushMode, let finished = currentStroke else { return }
                        imgVM.maskStrokes.append(finished)
                        if imgVM.maskKindLabel.isEmpty {
                            imgVM.maskKindLabel = "Selected area"
                        }
                        currentStroke = nil
                    }
            )
            .allowsHitTesting(imgVM.isBrushMode)
        }
    }
}

// MARK: - Before / After Draggable Split Comparison View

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

                VStack {
                    HStack {
                        Text("Before")
                            .font(.system(size: 11, weight: .semibold))
                            .foregroundStyle(.white)
                            .padding(.horizontal, 8)
                            .padding(.vertical, 3.5)
                            .background(Capsule().fill(Color.black.opacity(0.55)))
                        Spacer()
                        Text("After")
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

// MARK: - Main Image Studio Center Canvas (Generate + Interactive Brush/Vision Edit)

struct ImageStudioCanvasView: View {
    @ObservedObject var imgVM: ImageStudioViewModel
    @Binding var inspectorOpen: Bool
    @Environment(\.colorScheme) private var colorScheme

    @State private var isDropTargeted: Bool = false
    @State private var compareMode: Bool = false
    @FocusState private var promptFocused: Bool

    private var pal: AppPalette { AppPalette(isDark: colorScheme == .dark) }

    private let starterPrompts: [(String, String, String)] = [
        ("Product + Text", "cup.and.saucer", "A minimalist studio product photograph of a matte white ceramic coffee cup with bold navy blue text reading UNDERTOW resting on a dark wet basalt rock beside turquoise ocean waves, crisp morning sunlight, sharp typography"),
        ("Swiss Poster", "sparkles.rectangle.stack", "A dramatic architectural poster of a retro-futuristic brutalist lighthouse perched on jagged black ocean cliffs under a deep indigo twilight sky, bold clean Swiss sans-serif title at the top reading UNDERTOW, glowing amber beacon light"),
        ("Studio Object", "cube.transparent", "Macro product photography of a brushed anodized titanium silicon wafer glowing with subtle sapphire edge lighting on dark slate, shallow depth of field, clean studio rim light"),
    ]

    var body: some View {
        ZStack(alignment: .bottom) {
            pal.canvas

            VStack(spacing: 0) {
                Spacer(minLength: 58)

                stageContent
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                    .padding(.horizontal, 28)

                Spacer(minLength: 146)
            }

            if isDropTargeted {
                RoundedRectangle(cornerRadius: 18, style: .continuous)
                    .strokeBorder(pal.accent, style: StrokeStyle(lineWidth: 2, dash: [8, 6]))
                    .background(RoundedRectangle(cornerRadius: 18, style: .continuous).fill(pal.accent.opacity(0.08)))
                    .overlay(
                        VStack(spacing: 8) {
                            Image(systemName: "photo.badge.plus")
                                .font(.system(size: 32, weight: .medium))
                                .foregroundStyle(pal.accent)
                            Text("Drop any photo to edit or replace its background")
                                .font(.system(size: 14, weight: .semibold))
                                .foregroundStyle(pal.textPrimary)
                        }
                    )
                    .padding(24)
                    .padding(.top, 56)
                    .allowsHitTesting(false)
            }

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
        } else if let ref = imgVM.refImagePath, let img = NSImage(contentsOfFile: ref) {
            interactiveStage(image: img, record: imgVM.selectedRecord, isEditingImport: true)
        } else if let rec = imgVM.selectedRecord, let img = NSImage(contentsOfFile: rec.imagePath) {
            interactiveStage(image: img, record: rec, isEditingImport: false)
        } else {
            emptyStage
        }
    }

    // MARK: - Calm, Helpful Empty State

    private var emptyStage: some View {
        VStack(spacing: 20) {
            ZStack {
                Circle()
                    .fill(pal.accentSoft)
                    .frame(width: 56, height: 56)
                Image(systemName: "wand.and.stars")
                    .font(.system(size: 24, weight: .medium))
                    .foregroundStyle(pal.accent)
            }

            VStack(spacing: 6) {
                Text("Create or Edit Images")
                    .font(.system(size: 21, weight: .semibold))
                    .tracking(-0.3)
                    .foregroundStyle(pal.textPrimary)
                Text("Describe anything below, or open a photo to replace its background, cut it out, or brush an exact area to change.")
                    .font(.system(size: 13))
                    .foregroundStyle(pal.textSecondary)
                    .multilineTextAlignment(.center)
                    .frame(maxWidth: 460)
            }

            // Quick action chips (Jakob's Law: clear obvious starting actions)
            HStack(spacing: 8) {
                Button {
                    imgVM.pickReferenceImage()
                } label: {
                    HStack(spacing: 6) {
                        Image(systemName: "photo.badge.plus").font(.system(size: 12, weight: .semibold))
                        Text("Open Photo to Edit").font(.system(size: 12.5, weight: .semibold))
                    }
                    .foregroundStyle(pal.accent)
                    .padding(.horizontal, 13)
                    .padding(.vertical, 7)
                    .background(Capsule().fill(pal.accentSoft))
                }
                .buttonStyle(PressScaleButtonStyle())

                ForEach(starterPrompts, id: \.0) { label, icon, fullPrompt in
                    Button {
                        imgVM.promptText = fullPrompt
                        promptFocused = true
                    } label: {
                        HStack(spacing: 5) {
                            Image(systemName: icon).font(.system(size: 11))
                            Text(label).font(.system(size: 12, weight: .medium))
                        }
                        .foregroundStyle(pal.textSecondary)
                        .padding(.horizontal, 11)
                        .padding(.vertical, 7)
                        .background(Capsule().fill(pal.subtle))
                        .overlay(Capsule().stroke(pal.hairline, lineWidth: 0.7))
                    }
                    .buttonStyle(PressScaleButtonStyle())
                }
            }

            if imgVM.activeBundle == nil {
                HStack(spacing: 8) {
                    Image(systemName: "info.circle").foregroundStyle(pal.amber)
                    Text("No model ready on \(imgVM.activeNodeDisplayName). Click the top-left model pill to switch Macs or connect a remote node.")
                        .font(.system(size: 12))
                        .foregroundStyle(pal.textSecondary)
                }
                .padding(.horizontal, 14)
                .padding(.vertical, 9)
                .background(RoundedRectangle(cornerRadius: 10).fill(pal.amberSoft))
            }

            if let err = imgVM.errorMessage {
                Text(err)
                    .font(.system(size: 12))
                    .foregroundStyle(Color.red)
                    .padding(.horizontal, 14)
                    .padding(.vertical, 8)
                    .background(RoundedRectangle(cornerRadius: 10).fill(Color.red.opacity(0.10)))
                    .frame(maxWidth: 520)
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    // MARK: - Live Step-by-Step Generating Stage

    private var generatingStage: some View {
        VStack(spacing: 14) {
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
                        .blur(radius: imgVM.currentStep < imgVM.totalSteps ? 1.2 : 0.2)
                        .animation(.easeOut(duration: 0.22), value: imgVM.currentStep)
                } else {
                    VStack(spacing: 10) {
                        ProgressView().controlSize(.regular)
                        Text(friendlyPhaseLabel)
                            .font(.system(size: 13, weight: .medium))
                            .foregroundStyle(pal.textSecondary)
                    }
                }
            }
            .aspectRatio(CGFloat(imgVM.settings.width) / CGFloat(max(1, imgVM.settings.height)), contentMode: .fit)
            .frame(maxWidth: 540, maxHeight: 450)
            .shadow(color: pal.cardShadow, radius: 18, y: 8)

            VStack(spacing: 6) {
                ProgressView(value: progressFraction)
                    .tint(pal.accent)
                    .frame(maxWidth: 340)

                HStack(spacing: 8) {
                    Text(friendlyPhaseLabel)
                        .font(.system(size: 12, weight: .semibold))
                        .foregroundStyle(pal.textPrimary)
                    if imgVM.liveFootprintGiB > 0 {
                        Text("·").foregroundStyle(pal.textTertiary)
                        Text(String(format: "%.2f GiB", imgVM.liveFootprintGiB))
                            .font(.system(size: 11.5).monospacedDigit())
                            .foregroundStyle(pal.textSecondary)
                    }
                }
            }
        }
    }

    // MARK: - Variant A Focused Apple Studio Stage (One Morphing Bar + Tight Image Frame + Version Strip)

    private func interactiveStage(image: NSImage, record: ImageGenerationRecord?, isEditingImport: Bool) -> some View {
        let beforeRef: NSImage? = (!isEditingImport && !imgVM.isBrushMode)
            ? record?.refImagePath.flatMap { NSImage(contentsOfFile: $0) }
            : nil
        let threadVersions = imgVM.activeThread?.versions ?? []

        return VStack(spacing: 10) {
            // 1. ONE Morphing Apple-Style Bar: Calm View Bar <-> Focused Selection Bar with unmistakable "✓ Done"!
            if imgVM.isBrushMode {
                HStack(spacing: 6) {
                    // Paint / Erase toggle
                    HStack(spacing: 2) {
                        Button { imgVM.isEraser = false } label: {
                            HStack(spacing: 4) {
                                Image(systemName: "paintbrush.pointed").font(.system(size: 10.5, weight: .semibold))
                                Text("Brush").font(.system(size: 11.5, weight: .semibold))
                            }
                            .foregroundStyle(!imgVM.isEraser ? .white : pal.textSecondary)
                            .padding(.horizontal, 9)
                            .frame(height: 25)
                            .background(Capsule().fill(!imgVM.isEraser ? pal.accent : Color.clear))
                        }
                        .buttonStyle(.plain)

                        Button { imgVM.isEraser = true } label: {
                            HStack(spacing: 4) {
                                Image(systemName: "eraser").font(.system(size: 10.5, weight: .semibold))
                                Text("Erase").font(.system(size: 11.5, weight: .semibold))
                            }
                            .foregroundStyle(imgVM.isEraser ? .white : pal.textSecondary)
                            .padding(.horizontal, 9)
                            .frame(height: 25)
                            .background(Capsule().fill(imgVM.isEraser ? pal.accent : Color.clear))
                        }
                        .buttonStyle(.plain)
                    }
                    .padding(2)
                    .background(Capsule().fill(pal.subtle))

                    // Brush size slider
                    HStack(spacing: 4) {
                        Image(systemName: "circle.fill").font(.system(size: 5.5)).foregroundStyle(pal.textTertiary)
                        Slider(value: $imgVM.brushRadius, in: 0.02...0.14)
                            .controlSize(.mini)
                            .frame(width: 68)
                        Image(systemName: "circle.fill").font(.system(size: 9.5)).foregroundStyle(pal.textTertiary)
                    }
                    .padding(.horizontal, 2)

                    Divider().frame(height: 16).overlay(pal.hairline)

                    // 1-Click Auto Masks inside Selection Mode
                    toolPill(
                        icon: "photo.artframe",
                        label: "Auto BG",
                        active: imgVM.maskKindLabel == "Background",
                        tint: pal.purple,
                        loading: imgVM.isSegmenting
                    ) { imgVM.runAutoMask(selectBackground: true) }

                    toolPill(
                        icon: "person.crop.rectangle",
                        label: "Subject",
                        active: imgVM.maskKindLabel == "Subject",
                        tint: pal.purple,
                        loading: imgVM.isSegmenting
                    ) { imgVM.runAutoMask(selectBackground: false) }

                    if imgVM.maskBaseCG != nil {
                        Button("Invert") { imgVM.invertMaskSelection() }
                            .font(.system(size: 11, weight: .semibold))
                            .foregroundStyle(pal.textPrimary)
                            .padding(.horizontal, 8)
                            .frame(height: 26)
                            .background(Capsule().fill(pal.subtle))
                            .buttonStyle(.plain)
                    }

                    Divider().frame(height: 16).overlay(pal.hairline)

                    Button { imgVM.undoMaskStroke() } label: {
                        Image(systemName: "arrow.uturn.backward")
                            .font(.system(size: 11, weight: .semibold))
                            .foregroundStyle(imgVM.hasMask ? pal.textPrimary : pal.textTertiary)
                            .frame(width: 26, height: 26)
                            .background(Circle().fill(pal.subtle))
                    }
                    .disabled(!imgVM.hasMask)
                    .buttonStyle(.plain)
                    .help("Undo stroke")

                    Button("Clear") {
                        imgVM.maskStrokes = []
                        imgVM.maskBaseCG = nil
                        imgVM.maskBasePreview = nil
                        imgVM.maskKindLabel = ""
                    }
                    .font(.system(size: 11, weight: .semibold))
                    .foregroundStyle(imgVM.hasMask ? Color.red.opacity(0.85) : pal.textTertiary)
                    .disabled(!imgVM.hasMask)
                    .buttonStyle(.plain)

                    // Prominent Blue "✓ Done" button (unmistakable brush exit!)
                    Button {
                        withAnimation(.spring(response: 0.24, dampingFraction: 0.88)) {
                            imgVM.isBrushMode = false
                        }
                    } label: {
                        HStack(spacing: 4) {
                            Image(systemName: "checkmark").font(.system(size: 10.5, weight: .bold))
                            Text("Done").font(.system(size: 11.5, weight: .semibold))
                        }
                        .foregroundStyle(.white)
                        .padding(.horizontal, 12)
                        .frame(height: 27)
                        .background(Capsule().fill(pal.accent))
                    }
                    .buttonStyle(PressScaleButtonStyle(scale: 0.96))
                    .help("Exit brush mode (Esc)")
                }
                .padding(.horizontal, 8)
                .padding(.vertical, 5)
                .background(Capsule().fill(pal.elevated).shadow(color: pal.accent.opacity(0.18), radius: 12, y: 3))
                .overlay(Capsule().stroke(pal.accent.opacity(0.55), lineWidth: 1.1))
            } else {
                HStack(spacing: 6) {
                    toolPill(
                        icon: "paintbrush.pointed",
                        label: imgVM.hasMask ? "Edit Selection" : "Select Area",
                        active: imgVM.hasMask,
                        tint: pal.purple
                    ) {
                        withAnimation(.spring(response: 0.24, dampingFraction: 0.88)) {
                            imgVM.ensureEditSourceFromStage()
                            compareMode = false
                            imgVM.isBrushMode = true
                        }
                    }
                    .help("Brush or auto-select the exact area you want to edit")

                    toolPill(
                        icon: "photo.artframe",
                        label: "Replace BG",
                        active: false,
                        tint: pal.purple,
                        loading: imgVM.isSegmenting
                    ) {
                        compareMode = false
                        imgVM.runAutoMask(selectBackground: true)
                        promptFocused = true
                    }
                    .help("Auto-select background with Apple Vision so you can replace it while locking the subject")

                    toolPill(
                        icon: "scissors",
                        label: "Remove BG",
                        active: false,
                        tint: pal.green,
                        loading: imgVM.isSegmenting
                    ) {
                        imgVM.removeBackgroundCutout()
                    }
                    .help("Cut out the subject as a transparent PNG on Apple Neural Engine")

                    if beforeRef != nil {
                        Divider().frame(height: 16).overlay(pal.hairline).padding(.horizontal, 2)
                        toolPill(
                            icon: "slider.horizontal.below.rectangle",
                            label: "Compare",
                            active: compareMode,
                            tint: pal.accent
                        ) {
                            withAnimation(.easeOut(duration: 0.16)) { compareMode.toggle() }
                        }
                    }

                    if let rec = record, !isEditingImport {
                        Divider().frame(height: 16).overlay(pal.hairline).padding(.horizontal, 2)
                        Menu {
                            ForEach(ImageExportFormat.allCases, id: \.self) { fmt in
                                Button("Save as \(fmt.rawValue)...") {
                                    imgVM.exportImage(rec, format: fmt)
                                }
                            }
                            Divider()
                            Button("Copy Image") { imgVM.copyImage(rec) }
                            Button("Reveal in Finder") { imgVM.revealInFinder(rec) }
                        } label: {
                            HStack(spacing: 4) {
                                Image(systemName: "square.and.arrow.up").font(.system(size: 11, weight: .semibold))
                                Text("Export").font(.system(size: 11.5, weight: .semibold))
                            }
                            .foregroundStyle(pal.textPrimary)
                            .padding(.horizontal, 10)
                            .frame(height: 27)
                            .background(Capsule().fill(pal.subtle))
                            .overlay(Capsule().stroke(pal.hairline, lineWidth: 0.6))
                        }
                        .menuStyle(.borderlessButton)
                        .menuIndicator(.hidden)
                        .fixedSize()
                    }
                }
                .padding(.horizontal, 8)
                .padding(.vertical, 5)
                .background(Capsule().fill(pal.elevated).shadow(color: pal.cardShadow, radius: 10, y: 3))
                .overlay(Capsule().stroke(pal.hairline, lineWidth: 0.7))
            }

            // 2. Tight Image Frame (zero white sidebars - border hugs the exact photo dimensions!)
            Group {
                if let before = beforeRef, compareMode {
                    BeforeAfterImageView(beforeImage: before, afterImage: image)
                        .aspectRatio(image.size.width / max(1, image.size.height), contentMode: .fit)
                } else {
                    Image(nsImage: image)
                        .resizable()
                        .aspectRatio(contentMode: .fit)
                        .overlay {
                            if imgVM.isBrushMode || imgVM.hasMask {
                                MaskPaintingOverlay(imgVM: imgVM)
                            }
                        }
                }
            }
            .frame(maxWidth: 640, maxHeight: 465)
            .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 14, style: .continuous)
                    .stroke(imgVM.isBrushMode ? pal.accent.opacity(0.75) : pal.hairline, lineWidth: imgVM.isBrushMode ? 1.8 : 0.8)
            )
            .shadow(color: pal.cardShadow, radius: 18, y: 8)

            // 3. Quiet Context Footer: Brush Exit Hint OR Version Strip (V1 | V2 | V3) + Stats
            if imgVM.isBrushMode {
                Text("Paint directly on the image. Click Done or press Esc to exit brush.")
                    .font(.system(size: 11.5))
                    .foregroundStyle(pal.textSecondary)
            } else {
                HStack(spacing: 10) {
                    if threadVersions.count > 1 && !isEditingImport {
                        HStack(spacing: 3) {
                            ForEach(Array(threadVersions.enumerated()), id: \.element.id) { idx, ver in
                                let sel = ver.id == record?.id
                                Button {
                                    imgVM.selectedRecordId = ver.id
                                    imgVM.refImagePath = nil
                                    imgVM.clearMask()
                                } label: {
                                    Text("V\(idx + 1)")
                                        .font(.system(size: 11, weight: sel ? .semibold : .medium).monospacedDigit())
                                        .foregroundStyle(sel ? pal.textPrimary : pal.textSecondary)
                                        .padding(.horizontal, 8)
                                        .padding(.vertical, 3.5)
                                        .background(RoundedRectangle(cornerRadius: 6, style: .continuous).fill(sel ? pal.elevated : Color.clear))
                                }
                                .buttonStyle(.plain)
                            }
                        }
                        .padding(3)
                        .background(RoundedRectangle(cornerRadius: 8, style: .continuous).fill(pal.subtle))
                    }

                    if let rec = record, !isEditingImport {
                        Button {
                            withAnimation(.spring(response: 0.30, dampingFraction: 0.90)) { inspectorOpen = true }
                        } label: {
                            HStack(spacing: 7) {
                                Text("\(rec.width)×\(rec.height)")
                                if rec.stats.totalSec > 0 {
                                    Text("·").foregroundStyle(pal.textTertiary)
                                    Text(String(format: "%.1fs", rec.stats.totalSec))
                                }
                                if rec.stats.peakFootprintGiB > 0 {
                                    Text("·").foregroundStyle(pal.textTertiary)
                                    Text(String(format: "%.2f GiB", rec.stats.peakFootprintGiB))
                                }
                                if !rec.stats.nodeLabel.isEmpty && rec.stats.nodeLabel != "Local" {
                                    Text("·").foregroundStyle(pal.textTertiary)
                                    Text(rec.stats.nodeLabel).foregroundStyle(pal.accent)
                                }
                            }
                            .font(.system(size: 11.5, weight: .medium).monospacedDigit())
                            .foregroundStyle(pal.textSecondary)
                            .padding(.horizontal, 11)
                            .padding(.vertical, 4.5)
                            .background(Capsule().fill(pal.subtle))
                        }
                        .buttonStyle(.plain)
                        .help("Click for full engine telemetry (⌘I)")
                    }
                }
            }
        }
    }

    private func toolPill(
        icon: String,
        label: String,
        active: Bool,
        tint: Color,
        loading: Bool = false,
        action: @escaping () -> Void
    ) -> some View {
        Button(action: action) {
            HStack(spacing: 5) {
                if loading {
                    ProgressView().controlSize(.mini)
                } else {
                    Image(systemName: icon).font(.system(size: 11, weight: .semibold))
                }
                Text(label).font(.system(size: 11.5, weight: .semibold))
            }
            .foregroundStyle(active ? .white : pal.textPrimary)
            .padding(.horizontal, 10)
            .frame(height: 28)
            .background(Capsule().fill(active ? tint : pal.subtle))
        }
        .disabled(loading)
        .buttonStyle(PressScaleButtonStyle(scale: 0.96))
    }

    // MARK: - Bottom Floating Composer Dock

    private var composerDock: some View {
        let isEditing = imgVM.refImagePath != nil
        let placeholder: String = {
            if imgVM.maskKindLabel == "Background" {
                return "Describe the new background (e.g. warm golden sunset beach, clean studio)..."
            }
            if imgVM.hasMask {
                return "Describe what to change in the highlighted area..."
            }
            if isEditing {
                return "Describe how to edit this photo..."
            }
            return "Describe an image to create..."
        }()

        return VStack(alignment: .leading, spacing: 8) {
            // Contextual Edit Mode Banner
            if isEditing, let refPath = imgVM.refImagePath {
                HStack(spacing: 8) {
                    if let thumb = ImageThumbnailCache.shared.thumbnail(for: refPath, maxPixel: 72) {
                        Image(nsImage: thumb)
                            .resizable()
                            .scaledToFill()
                            .frame(width: 24, height: 24)
                            .clipShape(RoundedRectangle(cornerRadius: 5, style: .continuous))
                    }
                    Text(imgVM.hasMask
                         ? "Editing \(imgVM.maskKindLabel.isEmpty ? "selected area" : imgVM.maskKindLabel.lowercased()) · Rest locked"
                         : "Editing full image (use Brush or Background above to edit a specific part)")
                        .font(.system(size: 11.5, weight: .medium))
                        .foregroundStyle(imgVM.hasMask ? pal.purple : pal.textSecondary)
                        .lineLimit(1)
                    Spacer()
                    Button {
                        withAnimation(.easeOut(duration: 0.14)) { imgVM.clearReference() }
                    } label: {
                        Text("Exit Edit")
                            .font(.system(size: 11, weight: .semibold))
                            .foregroundStyle(pal.textSecondary)
                            .padding(.horizontal, 8)
                            .padding(.vertical, 3)
                            .background(Capsule().fill(pal.subtleHover))
                    }
                    .buttonStyle(.plain)
                }
                .padding(.horizontal, 10)
                .padding(.vertical, 5.5)
                .background(RoundedRectangle(cornerRadius: 10, style: .continuous).fill(imgVM.hasMask ? pal.purple.opacity(0.11) : pal.subtle))
            }

            TextField(placeholder, text: $imgVM.promptText, axis: .vertical)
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

            HStack(spacing: 8) {
                // Open / Drop Photo
                Button { imgVM.pickReferenceImage() } label: {
                    HStack(spacing: 5) {
                        Image(systemName: "photo").font(.system(size: 11.5, weight: .medium))
                        Text(isEditing ? "Change Photo" : "Photo").font(.system(size: 11.5, weight: .medium))
                    }
                    .foregroundStyle(isEditing ? pal.accent : pal.textSecondary)
                    .padding(.horizontal, 9)
                    .padding(.vertical, 5)
                    .background(Capsule().fill(pal.subtle))
                }
                .buttonStyle(PressScaleButtonStyle())

                // Resolution Preset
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
                        Image(systemName: "aspectratio").font(.system(size: 11))
                        Text("\(imgVM.settings.width)×\(imgVM.settings.height)")
                            .font(.system(size: 11.5, weight: .medium).monospacedDigit())
                    }
                    .foregroundStyle(pal.textSecondary)
                    .padding(.horizontal, 9)
                    .padding(.vertical, 5)
                    .background(Capsule().fill(pal.subtle))
                }
                .menuStyle(.borderlessButton)
                .menuIndicator(.hidden)
                .fixedSize()

                // Plain-English Quality Toggle (Fast vs Best)
                Button {
                    imgVM.settings.steps = (imgVM.settings.steps <= 8) ? 12 : 8
                    imgVM.saveSettings()
                } label: {
                    HStack(spacing: 4) {
                        Image(systemName: imgVM.settings.steps <= 8 ? "bolt.fill" : "sparkles")
                            .font(.system(size: 10.5))
                        Text(imgVM.settings.steps <= 8 ? "Fast" : "Best")
                            .font(.system(size: 11.5, weight: .semibold))
                    }
                    .foregroundStyle(imgVM.settings.steps <= 8 ? pal.amber : pal.accent)
                    .padding(.horizontal, 9)
                    .padding(.vertical, 5)
                    .background(Capsule().fill(imgVM.settings.steps <= 8 ? pal.amberSoft : pal.accentSoft))
                }
                .buttonStyle(PressScaleButtonStyle())
                .help(imgVM.settings.steps <= 8 ? "Fast mode (8 steps) - click for Best (12 steps)" : "Best quality (12 steps) - click for Fast (8 steps)")

                Spacer()

                if imgVM.isGenerating {
                    Button { imgVM.stopGeneration() } label: {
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
                    Button { imgVM.generate() } label: {
                        HStack(spacing: 5) {
                            Image(systemName: isEditing ? "wand.and.stars" : "arrow.up")
                                .font(.system(size: 11.5, weight: .bold))
                            Text(isEditing ? "Apply Edit" : "Generate")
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

    private var friendlyPhaseLabel: String {
        switch imgVM.currentPhase {
        case "text": return "Reading prompt..."
        case "ref":  return "Analyzing photo..."
        case "dit":  return "Generating · Step \(imgVM.currentStep) of \(imgVM.totalSteps)"
        case "vae":  return "Refining details..."
        default:     return "Starting..."
        }
    }

    private var progressFraction: Double {
        switch imgVM.currentPhase {
        case "text": return 0.06
        case "ref":  return 0.12
        case "dit":  return 0.12 + 0.80 * (Double(imgVM.currentStep) / Double(max(1, imgVM.totalSteps)))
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
                            imgVM.loadPhotoForEditing(url.path)
                        }
                    }
                }
                return true
            }
        }
        return false
    }
}

// MARK: - Progressive Disclosure Inspector (Closed by Default, ? InfoTips on Technical Knobs)

struct ImageStudioInspectorView: View {
    @ObservedObject var imgVM: ImageStudioViewModel
    @Binding var inspectorOpen: Bool
    @Environment(\.colorScheme) private var colorScheme

    private var pal: AppPalette { AppPalette(isDark: colorScheme == .dark) }

    var body: some View {
        VStack(spacing: 0) {
            HStack {
                Text("Inspector")
                    .font(.system(size: 13, weight: .semibold))
                    .foregroundStyle(pal.textPrimary)
                Spacer()
                MacIconButton(systemName: "xmark", tooltip: "Close Inspector (⌘I)") {
                    withAnimation(.spring(response: 0.30, dampingFraction: 0.90)) { inspectorOpen = false }
                }
            }
            .padding(.horizontal, 14)
            .frame(height: 52)

            Divider().overlay(pal.hairline)

            ScrollView {
                VStack(alignment: .leading, spacing: 18) {
                    telemetrySection
                    tuningSection
                    computeNodeSection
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
                    tip: "Real macOS physical memory footprint across all phases. Post-mid tiled VAE keeps 1024px under 3.5 GiB."
                )
                metricBox(
                    title: "Layer Time",
                    value: msL > 0 ? String(format: "%.1f ms", msL) : "-",
                    accent: pal.accent,
                    tip: "Wall time per DiT layer including overlapped NVMe streaming of the next layer."
                )
                metricBox(
                    title: "Swapouts",
                    value: stats != nil ? "\(stats!.swapouts)" : "0",
                    accent: (stats?.swapouts ?? 0) == 0 ? pal.green : pal.amber,
                    tip: "macOS VM swapouts during generation. F_GLOBAL_NOCACHE keeps OS file cache at zero."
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
            Text("ADVANCED CONTROLS")
                .font(.system(size: 10.5, weight: .semibold))
                .tracking(0.5)
                .foregroundStyle(pal.textTertiary)

            VStack(alignment: .leading, spacing: 4) {
                HStack {
                    Text("Denoising Steps").font(.system(size: 12.5, weight: .medium))
                    InfoTip(
                        title: "LogitNormal Flow Steps",
                        explanation: "8 steps (Fast) give sharp typography at ~1.4x speed. 12 steps (Best) match Ideogram 4.6's exact default."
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

            VStack(alignment: .leading, spacing: 5) {
                HStack {
                    Text("Cond-KV Freeze (Edit)").font(.system(size: 12.5, weight: .medium))
                    InfoTip(
                        title: "Static Conditioning KV Cache",
                        explanation: "Caches Prompt + Reference Keys/Values across DiT layers and reuses them on intermediate steps. Cuts 1K Edit compute by ~21% at 36.4 dB PSNR."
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

            HStack {
                Text("Live Step Preview").font(.system(size: 12.5, weight: .medium))
                InfoTip(
                    title: "Zero-RAM Linear Preview",
                    explanation: "Projects clean latent estimates to RGB after every DiT step in 0.4 ms using 0 MiB extra RAM."
                )
                Spacer()
                Toggle("", isOn: Binding(
                    get: { imgVM.settings.livePreviewEnabled },
                    set: { imgVM.settings.livePreviewEnabled = $0; imgVM.saveSettings() }
                ))
                .toggleStyle(.switch)
                .controlSize(.mini)
            }

            VStack(alignment: .leading, spacing: 6) {
                HStack {
                    Text("Random Seed").font(.system(size: 12.5, weight: .medium))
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
                        Text("Seed").font(.system(size: 11.5)).foregroundStyle(pal.textSecondary)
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

    private var computeNodeSection: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 6) {
                Text("COMPUTE NODES")
                    .font(.system(size: 10.5, weight: .semibold))
                    .tracking(0.5)
                    .foregroundStyle(pal.textTertiary)
                InfoTip(
                    title: "Local or Remote Macs",
                    explanation: "Switch seamlessly between this Mac and any remote Apple Silicon Mac running undertowd over LAN or Tailscale."
                )
                Spacer()
                Button("+ Add") { imgVM.showAddNodeSheet = true }
                    .font(.system(size: 11, weight: .semibold))
                    .foregroundStyle(pal.accent)
                    .buttonStyle(.plain)
            }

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
                                Text(node.name).font(.system(size: 12.5, weight: .semibold)).foregroundStyle(pal.textPrimary)
                                Text(health?.online == true ? "\(health!.chip) · \(health!.latencyMs) ms" : node.baseURL)
                                    .font(.system(size: 10.5).monospacedDigit())
                                    .foregroundStyle(pal.textTertiary)
                                    .lineLimit(1)
                            }
                            Spacer()
                            if active { Image(systemName: "checkmark.circle.fill").foregroundStyle(pal.accent) }
                        }
                        .padding(9)
                        .background(RoundedRectangle(cornerRadius: 9, style: .continuous).fill(active ? pal.accentSoft : pal.subtle))
                    }
                    .buttonStyle(.plain)

                    Button { imgVM.removeRemoteNode(node) } label: {
                        Image(systemName: "trash").font(.system(size: 10.5)).foregroundStyle(pal.textTertiary).frame(width: 22, height: 22)
                    }
                    .buttonStyle(.plain)
                }
            }

            Button {
                imgVM.addBundleViaPanel()
            } label: {
                HStack(spacing: 6) {
                    Image(systemName: "folder.badge.plus").font(.system(size: 11))
                    Text("Add Local Model Folder...").font(.system(size: 11.5, weight: .medium))
                }
                .foregroundStyle(pal.textSecondary)
                .padding(.top, 2)
            }
            .buttonStyle(.plain)
        }
    }

    private func metricBox(title: String, value: String, accent: Color, tip: String) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack(spacing: 4) {
                Text(title).font(.system(size: 10.5, weight: .medium)).foregroundStyle(pal.textTertiary)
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
                    Text("Connect Another Mac")
                        .font(.system(size: 15, weight: .semibold))
                        .foregroundStyle(pal.textPrimary)
                    Text("Run heavy image models on another Apple Silicon Mac over LAN or Tailscale.")
                        .font(.system(size: 12))
                        .foregroundStyle(pal.textSecondary)
                }
                Spacer()
                Button { dismiss() } label: {
                    Image(systemName: "xmark.circle.fill").font(.system(size: 16)).foregroundStyle(pal.textTertiary)
                }
                .buttonStyle(.plain)
            }

            VStack(alignment: .leading, spacing: 10) {
                VStack(alignment: .leading, spacing: 4) {
                    Text("Address (LAN or Tailscale)").font(.system(size: 11.5, weight: .medium)).foregroundStyle(pal.textSecondary)
                    TextField("http://100.x.y.z:7842 or http://mac-studio.local:7842", text: $urlStr)
                        .textFieldStyle(.roundedBorder)
                        .font(.system(size: 12.5))
                }

                HStack(spacing: 10) {
                    VStack(alignment: .leading, spacing: 4) {
                        Text("Name").font(.system(size: 11.5, weight: .medium)).foregroundStyle(pal.textSecondary)
                        TextField("Mac Studio", text: $name)
                            .textFieldStyle(.roundedBorder)
                            .font(.system(size: 12.5))
                    }
                    VStack(alignment: .leading, spacing: 4) {
                        Text("Access Token (optional)").font(.system(size: 11.5, weight: .medium)).foregroundStyle(pal.textSecondary)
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
                    Text(st.online
                         ? "Connected: \(st.nodeName) · \(st.chip) · \(Int(st.ramGiB)) GiB · \(st.latencyMs) ms"
                         : "Could not connect: \(st.error ?? "Unreachable")")
                        .font(.system(size: 12, weight: .medium))
                        .foregroundStyle(st.online ? pal.textPrimary : Color.red)
                }
                .padding(10)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(RoundedRectangle(cornerRadius: 9).fill(st.online ? pal.greenSoft : Color.red.opacity(0.10)))
            }

            VStack(alignment: .leading, spacing: 4) {
                Text("Run on your server Mac:").font(.system(size: 11, weight: .medium)).foregroundStyle(pal.textTertiary)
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
                            if res.online && name.isEmpty && !res.nodeName.isEmpty { name = res.nodeName }
                        }
                    }
                } label: {
                    HStack(spacing: 5) {
                        if testing { ProgressView().controlSize(.mini) }
                        Text("Test Connection").font(.system(size: 12.5, weight: .medium))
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
                    Text("Connect")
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
