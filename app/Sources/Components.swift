import AppKit
import SwiftUI

// MARK: - Calibrated Light & Dark Palette (Matches Approved Mockup)

struct AppPalette {
    let isDark: Bool

    var canvas: Color { isDark ? Color(hex: 0x16181E) : Color(hex: 0xFFFFFF) }
    var sidebarBg: Color { isDark ? Color(hex: 0x1E222B).opacity(0.92) : Color(hex: 0xF4F6FA).opacity(0.88) }
    var inspectorBg: Color { isDark ? Color(hex: 0x1C2029).opacity(0.94) : Color(hex: 0xF7F8FB).opacity(0.92) }
    var headerBg: Color { isDark ? Color(hex: 0x1A1D25).opacity(0.84) : Color(hex: 0xFFFFFF).opacity(0.84) }
    var elevated: Color { isDark ? Color(hex: 0x252A35) : Color(hex: 0xFFFFFF) }
    var composerBg: Color { isDark ? Color(hex: 0x20242E) : Color(hex: 0xFFFFFF) }
    var codeBg: Color { isDark ? Color(hex: 0x111319) : Color(hex: 0xF5F7FA) }
    var userBubble: Color { isDark ? Color(hex: 0x0A84FF).opacity(0.20) : Color(hex: 0xEEF2FF) }
    var subtle: Color { isDark ? Color.white.opacity(0.065) : Color(hex: 0x0F172A).opacity(0.045) }
    var subtleHover: Color { isDark ? Color.white.opacity(0.115) : Color(hex: 0x0F172A).opacity(0.085) }
    var hairline: Color { isDark ? Color.white.opacity(0.095) : Color(hex: 0x0F172A).opacity(0.085) }
    var strongBorder: Color { isDark ? Color.white.opacity(0.16) : Color(hex: 0x0F172A).opacity(0.14) }
    var textPrimary: Color { isDark ? Color(hex: 0xF1F5F9) : Color(hex: 0x0F172A) }
    var textSecondary: Color { isDark ? Color(hex: 0xA4B0C2) : Color(hex: 0x526075) }
    var textTertiary: Color { isDark ? Color(hex: 0x738096) : Color(hex: 0x8492A6) }
    var accent: Color { isDark ? Color(hex: 0x0A84FF) : Color(hex: 0x007AFF) }
    var accentSoft: Color { isDark ? Color(hex: 0x0A84FF).opacity(0.20) : Color(hex: 0x007AFF).opacity(0.12) }
    var green: Color { isDark ? Color(hex: 0x30D158) : Color(hex: 0x28A745) }
    var greenSoft: Color { isDark ? Color(hex: 0x30D158).opacity(0.18) : Color(hex: 0x28A745).opacity(0.13) }
    var amber: Color { isDark ? Color(hex: 0xFF9F0A) : Color(hex: 0xD97706) }
    var amberSoft: Color { isDark ? Color(hex: 0xFF9F0A).opacity(0.18) : Color(hex: 0xD97706).opacity(0.13) }
    var purple: Color { isDark ? Color(hex: 0xBF5AF2) : Color(hex: 0x7C3AED) }
    var cardShadow: Color { isDark ? Color.black.opacity(0.22) : Color(hex: 0x0F172A).opacity(0.04) }
}

extension Color {
    init(hex: UInt32) {
        let r = Double((hex >> 16) & 0xFF) / 255.0
        let g = Double((hex >> 8) & 0xFF) / 255.0
        let b = Double(hex & 0xFF) / 255.0
        self.init(red: r, green: g, blue: b)
    }
}

// MARK: - Authentic macOS Translucent Vibrancy Material

struct VisualEffectView: NSViewRepresentable {
    var material: NSVisualEffectView.Material
    var blendingMode: NSVisualEffectView.BlendingMode = .withinWindow
    var state: NSVisualEffectView.State = .active
    var isDark: Bool = false

    func makeNSView(context: Context) -> NSVisualEffectView {
        let v = NSVisualEffectView()
        v.material = material
        v.blendingMode = blendingMode
        v.state = state
        v.appearance = NSAppearance(named: isDark ? .darkAqua : .aqua)
        return v
    }

    func updateNSView(_ nsView: NSVisualEffectView, context: Context) {
        nsView.material = material
        nsView.blendingMode = blendingMode
        nsView.state = state
        nsView.appearance = NSAppearance(named: isDark ? .darkAqua : .aqua)
    }
}

// MARK: - Window-Level Zero-Focus-Stealing Hover Tooltip Engine

struct ActiveTooltip: Equatable {
    let id: String
    let title: String
    let explanation: String
    let anchor: CGRect
}

@MainActor
final class TooltipController: ObservableObject {
    @Published var current: ActiveTooltip? = nil
    private var showWork: DispatchWorkItem? = nil
    private var hideWork: DispatchWorkItem? = nil

    func show(id: String, title: String, explanation: String, anchor: CGRect) {
        hideWork?.cancel()
        showWork?.cancel()
        let work = DispatchWorkItem { [weak self] in
            withAnimation(.spring(response: 0.22, dampingFraction: 0.90)) {
                self?.current = ActiveTooltip(id: id, title: title, explanation: explanation, anchor: anchor)
            }
        }
        showWork = work
        // Instant if switching between tips, subtle 90ms debounce on fresh entry
        let delay: Double = (current != nil) ? 0.0 : 0.09
        DispatchQueue.main.asyncAfter(deadline: .now() + delay, execute: work)
    }

    func hide(id: String) {
        showWork?.cancel()
        hideWork?.cancel()
        let work = DispatchWorkItem { [weak self] in
            guard self?.current?.id == id else { return }
            withAnimation(.easeOut(duration: 0.14)) {
                self?.current = nil
            }
        }
        hideWork = work
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.08, execute: work)
    }

    func dismissAll() {
        showWork?.cancel()
        hideWork?.cancel()
        current = nil
    }
}

struct InfoTip: View {
    let title: String
    let explanation: String

    @Environment(\.colorScheme) private var colorScheme
    @EnvironmentObject private var tooltips: TooltipController
    @State private var isHovered = false
    @State private var anchorRect: CGRect = .zero

    private var pal: AppPalette { AppPalette(isDark: colorScheme == .dark) }
    private var tipId: String { title }

    var body: some View {
        let active = isHovered || tooltips.current?.id == tipId
        Text("?")
            .font(.system(size: 9.5, weight: .bold, design: .rounded))
            .foregroundStyle(active ? pal.accent : pal.textTertiary)
            .frame(width: 15, height: 15)
            .background(Circle().fill(active ? pal.accentSoft : pal.subtle))
            .overlay(Circle().stroke(active ? pal.accent.opacity(0.45) : pal.strongBorder, lineWidth: 0.6))
            .scaleEffect(active ? 1.06 : 1.0)
            .animation(.easeOut(duration: 0.12), value: active)
            .background(
                GeometryReader { geo in
                    Color.clear
                        .onAppear { anchorRect = geo.frame(in: .named("windowSpace")) }
                        .onChange(of: geo.frame(in: .named("windowSpace"))) { _, newFrame in
                            anchorRect = newFrame
                        }
                }
            )
            .contentShape(Circle().inset(by: -4))
            .onHover { hovering in
                isHovered = hovering
                if hovering {
                    tooltips.show(id: tipId, title: title, explanation: explanation, anchor: anchorRect)
                } else {
                    tooltips.hide(id: tipId)
                }
            }
            .onTapGesture {
                if tooltips.current?.id == tipId {
                    tooltips.dismissAll()
                } else {
                    tooltips.show(id: tipId, title: title, explanation: explanation, anchor: anchorRect)
                }
            }
    }
}

struct WindowTooltipOverlay: View {
    @Environment(\.colorScheme) private var colorScheme
    @EnvironmentObject private var tooltips: TooltipController

    private var pal: AppPalette { AppPalette(isDark: colorScheme == .dark) }

    var body: some View {
        GeometryReader { geo in
            if let tip = tooltips.current {
                let cardW: CGFloat = 256
                let estH: CGFloat = 92
                let pad: CGFloat = 14
                // Place to the left of the "?" inside the right Inspector, clamped cleanly to window bounds
                let preferredX = tip.anchor.minX - cardW - 10
                let x = preferredX >= pad ? preferredX : min(geo.size.width - cardW - pad, tip.anchor.maxX + 10)
                let rawY = tip.anchor.midY - estH * 0.42
                let y = max(58, min(geo.size.height - estH - pad, rawY))

                VStack(alignment: .leading, spacing: 5) {
                    Text(tip.title)
                        .font(.system(size: 12, weight: .semibold))
                        .foregroundStyle(pal.textPrimary)
                    Text(tip.explanation)
                        .font(.system(size: 11.8, weight: .regular))
                        .foregroundStyle(pal.textSecondary)
                        .lineSpacing(2.5)
                        .fixedSize(horizontal: false, vertical: true)
                }
                .padding(.horizontal, 12)
                .padding(.vertical, 10)
                .frame(width: cardW, alignment: .leading)
                .background(
                    RoundedRectangle(cornerRadius: 11, style: .continuous)
                        .fill(pal.elevated.opacity(pal.isDark ? 0.96 : 0.98))
                )
                .overlay(
                    RoundedRectangle(cornerRadius: 11, style: .continuous)
                        .stroke(pal.strongBorder, lineWidth: 0.7)
                )
                .shadow(color: Color.black.opacity(pal.isDark ? 0.52 : 0.16), radius: 22, y: 8)
                .position(x: x + cardW / 2, y: y + estH / 2)
                .transition(.opacity.combined(with: .scale(scale: 0.95, anchor: .trailing)))
            }
        }
        .allowsHitTesting(false)
    }
}

// MARK: - Tactile Hover & Press-Scale Interactive Controls

struct PressScaleButtonStyle: ButtonStyle {
    var scale: CGFloat = 0.96
    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .scaleEffect(configuration.isPressed ? scale : 1.0)
            .animation(.easeOut(duration: 0.09), value: configuration.isPressed)
    }
}

struct MacIconButton: View {
    let systemName: String
    var active: Bool = false
    var size: CGFloat = 30
    var iconSize: CGFloat = 13.5
    var tooltip: String? = nil
    let action: () -> Void

    @Environment(\.colorScheme) private var colorScheme
    @State private var hovered = false

    private var pal: AppPalette { AppPalette(isDark: colorScheme == .dark) }

    var body: some View {
        Button(action: action) {
            Image(systemName: systemName)
                .font(.system(size: iconSize, weight: .medium))
                .foregroundStyle(active ? pal.accent : (hovered ? pal.textPrimary : pal.textSecondary))
                .frame(width: size, height: size)
                .background(
                    RoundedRectangle(cornerRadius: 8, style: .continuous)
                        .fill(active ? pal.accentSoft : (hovered ? pal.subtleHover : Color.clear))
                )
                .contentShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
        }
        .buttonStyle(PressScaleButtonStyle(scale: 0.93))
        .onHover { hovered = $0 }
        .animation(.easeOut(duration: 0.11), value: hovered)
        .help(tooltip ?? "")
    }
}

struct MacPillButton<Label: View>: View {
    var active: Bool = false
    var height: CGFloat = 28
    var horizontalPadding: CGFloat = 10
    var filledIdle: Bool = false
    let action: () -> Void
    @ViewBuilder let label: () -> Label

    @Environment(\.colorScheme) private var colorScheme
    @State private var hovered = false

    private var pal: AppPalette { AppPalette(isDark: colorScheme == .dark) }

    var body: some View {
        Button(action: action) {
            label()
                .padding(.horizontal, horizontalPadding)
                .frame(height: height)
                .background(
                    Capsule().fill(
                        active ? pal.accentSoft :
                        (hovered ? pal.subtleHover : (filledIdle ? pal.subtle : Color.clear))
                    )
                )
                .overlay(
                    Capsule().stroke(
                        active ? Color.clear : (hovered ? pal.strongBorder : pal.hairline),
                        lineWidth: 0.6
                    )
                )
                .contentShape(Capsule())
        }
        .buttonStyle(PressScaleButtonStyle(scale: 0.96))
        .onHover { hovered = $0 }
        .animation(.easeOut(duration: 0.11), value: hovered)
    }
}

struct MacActionButton: View {
    let title: String
    var prominent: Bool = false
    var disabled: Bool = false
    let action: () -> Void

    @Environment(\.colorScheme) private var colorScheme
    @State private var hovered = false

    private var pal: AppPalette { AppPalette(isDark: colorScheme == .dark) }

    var body: some View {
        Button(action: action) {
            Text(title)
                .font(.system(size: 12, weight: .medium))
                .foregroundStyle(prominent ? Color.white : pal.textPrimary)
                .frame(maxWidth: .infinity)
                .frame(height: 30)
                .background(
                    RoundedRectangle(cornerRadius: 8, style: .continuous)
                        .fill(prominent ? pal.accent.opacity(hovered ? 0.90 : 1.0) : (hovered ? pal.subtleHover : pal.subtle))
                )
                .overlay(
                    RoundedRectangle(cornerRadius: 8, style: .continuous)
                        .stroke(prominent ? Color.clear : pal.hairline, lineWidth: 0.6)
                )
                .opacity(disabled ? 0.45 : 1.0)
                .contentShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
        }
        .buttonStyle(PressScaleButtonStyle(scale: 0.97))
        .disabled(disabled)
        .onHover { hovered = $0 }
        .animation(.easeOut(duration: 0.11), value: hovered)
    }
}

// MARK: - Sparkline Visual with Subtle Gradient Fill

struct SparklineView: View {
    let values: [Double]
    @Environment(\.colorScheme) private var colorScheme

    private var pal: AppPalette { AppPalette(isDark: colorScheme == .dark) }

    var body: some View {
        GeometryReader { geo in
            let pts = values.isEmpty ? [0.0, 0.0] : (values.count == 1 ? [values[0], values[0]] : values)
            let minV = max(0, (pts.min() ?? 0) * 0.80)
            let maxV = max(minV + 1.0, (pts.max() ?? 1) * 1.08)
            let w = geo.size.width
            let h = geo.size.height

            let coords: [CGPoint] = pts.enumerated().map { (i, v) in
                let x = w * CGFloat(i) / CGFloat(max(1, pts.count - 1))
                let norm = (v - minV) / (maxV - minV)
                let y = h - CGFloat(norm) * (h - 6) - 3
                return CGPoint(x: x, y: y)
            }

            ZStack {
                if !values.isEmpty {
                    Path { path in
                        guard let first = coords.first, let last = coords.last else { return }
                        path.move(to: CGPoint(x: first.x, y: h))
                        for p in coords { path.addLine(to: p) }
                        path.addLine(to: CGPoint(x: last.x, y: h))
                        path.closeSubpath()
                    }
                    .fill(
                        LinearGradient(
                            colors: [pal.accent.opacity(0.22), pal.accent.opacity(0.0)],
                            startPoint: .top,
                            endPoint: .bottom
                        )
                    )
                }

                Path { path in
                    for (i, p) in coords.enumerated() {
                        if i == 0 { path.move(to: p) } else { path.addLine(to: p) }
                    }
                }
                .stroke(
                    values.isEmpty ? pal.hairline : pal.accent,
                    style: StrokeStyle(lineWidth: 2, lineCap: .round, lineJoin: .round)
                )
            }
        }
    }
}

// MARK: - Memory Governor Stacked Bar

struct GovernorBarView: View {
    let residentGiB: Double
    let activeSlots: Int
    let capSlots: Int
    let isShrinking: Bool

    @Environment(\.colorScheme) private var colorScheme
    private var pal: AppPalette { AppPalette(isDark: colorScheme == .dark) }

    var body: some View {
        let slotGiB = 1_769_472.0 / 1_073_741_824.0
        let cacheGiB = Double(activeSlots) * slotGiB
        let maxGiB = max(residentGiB + Double(max(capSlots, 128)) * slotGiB, 3.0)
        let resFrac = residentGiB > 0 ? min(1.0, max(0.06, residentGiB / maxGiB)) : 0.0
        let cacheFrac = activeSlots > 0 ? min(1.0 - resFrac, max(0.03, cacheGiB / maxGiB)) : 0.0

        GeometryReader { geo in
            HStack(spacing: 2) {
                if resFrac > 0 {
                    Capsule()
                        .fill(pal.accent)
                        .frame(width: max(6, geo.size.width * resFrac))
                }
                if cacheFrac > 0 {
                    Capsule()
                        .fill(isShrinking ? pal.amber : pal.green)
                        .frame(width: max(4, geo.size.width * cacheFrac))
                }
                Spacer(minLength: 0)
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .background(Capsule().fill(pal.subtle))
            .clipShape(Capsule())
            .animation(.spring(response: 0.42, dampingFraction: 0.88), value: activeSlots)
        }
        .frame(height: 8)
    }
}

// MARK: - Per-Token Latency Split Bar

struct LatencySplitBarView: View {
    let ioMs: Double
    let gpuMs: Double
    let mtpMs: Double

    @Environment(\.colorScheme) private var colorScheme
    private var pal: AppPalette { AppPalette(isDark: colorScheme == .dark) }

    var body: some View {
        let sum = ioMs + gpuMs + mtpMs
        GeometryReader { geo in
            let usable = max(1, geo.size.width - 4)
            HStack(spacing: 2) {
                if sum > 0.05 {
                    if ioMs > 0.05 {
                        Capsule().fill(pal.amber).frame(width: max(4, usable * (ioMs / sum)))
                    }
                    if gpuMs > 0.05 {
                        Capsule().fill(pal.accent).frame(width: max(4, usable * (gpuMs / sum)))
                    }
                    if mtpMs > 0.05 {
                        Capsule().fill(pal.purple).frame(width: max(4, usable * (mtpMs / sum)))
                    }
                }
                Spacer(minLength: 0)
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .leading)
            .background(Capsule().fill(pal.subtle))
            .clipShape(Capsule())
            .animation(.spring(response: 0.35, dampingFraction: 0.92), value: ioMs)
        }
        .frame(height: 8)
    }
}

// MARK: - Clean Assistant Markdown + Code Block + Collapsible Reasoning

struct MessageSegment: Identifiable {
    let id = UUID()
    let isCode: Bool
    let lang: String
    let content: String
}

func splitMarkdownSegments(_ text: String) -> [MessageSegment] {
    var result: [MessageSegment] = []
    let lines = text.components(separatedBy: "\n")
    var inCode = false
    var lang = ""
    var buf: [String] = []

    for line in lines {
        if line.hasPrefix("```") {
            if inCode {
                result.append(MessageSegment(isCode: true, lang: lang.isEmpty ? "code" : lang, content: buf.joined(separator: "\n")))
                buf = []
                inCode = false
                lang = ""
            } else {
                let prose = buf.joined(separator: "\n").trimmingCharacters(in: .newlines)
                if !prose.isEmpty {
                    result.append(MessageSegment(isCode: false, lang: "", content: prose))
                }
                buf = []
                inCode = true
                lang = String(line.dropFirst(3)).trimmingCharacters(in: .whitespaces)
            }
        } else {
            buf.append(line)
        }
    }
    let tail = buf.joined(separator: "\n")
    if !tail.isEmpty {
        result.append(MessageSegment(isCode: inCode, lang: lang.isEmpty ? "code" : lang, content: tail))
    }
    return result
}

struct CodeBlockCard: View {
    let lang: String
    let code: String
    var onCopy: (String) -> Void

    @Environment(\.colorScheme) private var colorScheme
    @State private var copied = false
    @State private var hoverCopy = false
    @State private var hoverCollapse = false
    @State private var collapsed = false

    private var pal: AppPalette { AppPalette(isDark: colorScheme == .dark) }
    private var lineCount: Int { code.components(separatedBy: "\n").count }

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack(spacing: 8) {
                if lineCount > 14 {
                    Button {
                        withAnimation(.spring(response: 0.28, dampingFraction: 0.90)) {
                            collapsed.toggle()
                        }
                    } label: {
                        HStack(spacing: 5) {
                            Image(systemName: "chevron.right")
                                .font(.system(size: 9, weight: .bold))
                                .rotationEffect(.degrees(collapsed ? 0 : 90))
                            Text(lang)
                                .font(.system(size: 11.5, weight: .medium, design: .monospaced))
                            if collapsed {
                                Text("(\(lineCount) lines)")
                                    .font(.system(size: 10.5, design: .monospaced))
                                    .foregroundStyle(pal.textTertiary)
                            }
                        }
                        .foregroundStyle(hoverCollapse ? pal.textPrimary : pal.textTertiary)
                        .padding(.horizontal, 5)
                        .padding(.vertical, 2)
                        .background(RoundedRectangle(cornerRadius: 5).fill(hoverCollapse ? pal.subtleHover : Color.clear))
                    }
                    .buttonStyle(.plain)
                    .padding(.leading, -5)
                    .onHover { hoverCollapse = $0 }
                } else {
                    Text(lang)
                        .font(.system(size: 11.5, weight: .medium, design: .monospaced))
                        .foregroundStyle(pal.textTertiary)
                }

                Spacer()

                Button {
                    onCopy(code)
                    withAnimation(.spring(response: 0.24, dampingFraction: 0.85)) { copied = true }
                    DispatchQueue.main.asyncAfter(deadline: .now() + 1.3) {
                        withAnimation(.easeOut(duration: 0.16)) { copied = false }
                    }
                } label: {
                    HStack(spacing: 4) {
                        Image(systemName: copied ? "checkmark" : "doc.on.doc")
                            .font(.system(size: 10.5, weight: .medium))
                            .contentTransition(.symbolEffect(.replace))
                        Text(copied ? "Copied" : "Copy")
                            .font(.system(size: 11, weight: .medium))
                    }
                    .foregroundStyle(copied ? pal.green : (hoverCopy ? pal.textPrimary : pal.textSecondary))
                    .padding(.horizontal, 7)
                    .padding(.vertical, 3)
                    .background(RoundedRectangle(cornerRadius: 6).fill(hoverCopy ? pal.subtleHover : Color.clear))
                }
                .buttonStyle(PressScaleButtonStyle(scale: 0.94))
                .onHover { hoverCopy = $0 }
                .animation(.easeOut(duration: 0.11), value: hoverCopy)
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 6)

            if !collapsed {
                Rectangle().fill(pal.hairline).frame(height: 0.5)

                ScrollView(.horizontal, showsIndicators: false) {
                    Text(code)
                        .font(.system(size: 12.5, design: .monospaced))
                        .foregroundStyle(pal.textPrimary)
                        .lineSpacing(3)
                        .textSelection(.enabled)
                        .padding(.horizontal, 14)
                        .padding(.vertical, 12)
                }
                .transition(.opacity.combined(with: .move(edge: .top)))
            }
        }
        .background(RoundedRectangle(cornerRadius: 11, style: .continuous).fill(pal.codeBg))
        .overlay(RoundedRectangle(cornerRadius: 11, style: .continuous).stroke(pal.hairline, lineWidth: 0.6))
        .clipped()
    }
}

struct AssistantContentView: View {
    let text: String
    let thinking: String
    let isStreaming: Bool
    var onCopy: (String) -> Void

    @Environment(\.colorScheme) private var colorScheme
    @State private var showThought = false
    @State private var hoverThought = false

    private var pal: AppPalette { AppPalette(isDark: colorScheme == .dark) }

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            if !thinking.isEmpty {
                VStack(alignment: .leading, spacing: 7) {
                    Button {
                        withAnimation(.spring(response: 0.28, dampingFraction: 0.88)) {
                            showThought.toggle()
                        }
                    } label: {
                        HStack(spacing: 6) {
                            Image(systemName: "chevron.right")
                                .font(.system(size: 9.5, weight: .bold))
                                .rotationEffect(.degrees(showThought ? 90 : 0))
                            if isStreaming && text.isEmpty {
                                ProgressView().controlSize(.mini)
                                Text("Thinking...")
                                    .font(.system(size: 12, weight: .medium))
                            } else {
                                Text("Thought")
                                    .font(.system(size: 12, weight: .medium))
                            }
                        }
                        .foregroundStyle(hoverThought ? pal.textPrimary : pal.textSecondary)
                        .padding(.horizontal, 10)
                        .padding(.vertical, 5)
                        .background(Capsule().fill(hoverThought ? pal.subtleHover : pal.subtle))
                        .overlay(Capsule().stroke(hoverThought ? pal.strongBorder : pal.hairline, lineWidth: 0.5))
                    }
                    .buttonStyle(PressScaleButtonStyle(scale: 0.96))
                    .onHover { hoverThought = $0 }
                    .animation(.easeOut(duration: 0.11), value: hoverThought)

                    if showThought {
                        HStack(alignment: .top, spacing: 10) {
                            RoundedRectangle(cornerRadius: 2)
                                .fill(pal.strongBorder)
                                .frame(width: 2)
                            Text(thinking)
                                .font(.system(size: 12.5))
                                .foregroundStyle(pal.textSecondary)
                                .lineSpacing(3.5)
                                .textSelection(.enabled)
                                .frame(maxWidth: .infinity, alignment: .leading)
                        }
                        .padding(.leading, 6)
                        .padding(.vertical, 2)
                        .transition(.opacity.combined(with: .move(edge: .top)))
                    }
                }
            }

            let segments = splitMarkdownSegments(text)
            if segments.isEmpty && isStreaming && thinking.isEmpty {
                HStack(spacing: 7) {
                    ProgressView().controlSize(.small)
                    Text("Generating...")
                        .font(.system(size: 12.5))
                        .foregroundStyle(pal.textSecondary)
                }
            } else {
                ForEach(segments) { seg in
                    if seg.isCode {
                        CodeBlockCard(lang: seg.lang, code: seg.content, onCopy: onCopy)
                    } else {
                        Text(markdownAttributed(seg.content))
                            .font(.system(size: 14.5))
                            .foregroundStyle(pal.textPrimary)
                            .lineSpacing(4.5)
                            .textSelection(.enabled)
                            .frame(maxWidth: .infinity, alignment: .leading)
                    }
                }
            }
        }
    }

    private func markdownAttributed(_ raw: String) -> AttributedString {
        if let attr = try? AttributedString(markdown: raw, options: .init(interpretedSyntax: .inlineOnlyPreservingWhitespace)) {
            return attr
        }
        return AttributedString(raw)
    }
}
