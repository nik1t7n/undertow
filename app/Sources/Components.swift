import AppKit
import SwiftUI

// MARK: - Authentic macOS Translucent Vibrancy Material

struct VisualEffectView: NSViewRepresentable {
    var material: NSVisualEffectView.Material
    var blendingMode: NSVisualEffectView.BlendingMode = .behindWindow
    var state: NSVisualEffectView.State = .active

    func makeNSView(context: Context) -> NSVisualEffectView {
        let v = NSVisualEffectView()
        v.material = material
        v.blendingMode = blendingMode
        v.state = state
        return v
    }

    func updateNSView(_ nsView: NSVisualEffectView, context: Context) {
        nsView.material = material
        nsView.blendingMode = blendingMode
        nsView.state = state
    }
}

// MARK: - Instant Pointer-Down Feedback (Apple Fluid Interfaces)

struct PressScaleButtonStyle: ButtonStyle {
    var scale: CGFloat = 0.96
    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .scaleEffect(configuration.isPressed ? scale : 1.0)
            .animation(.easeOut(duration: 0.10), value: configuration.isPressed)
    }
}

// MARK: - Interactive "?" Hover Tooltip (Plain Russian Explanation on Hover or Click)

struct InfoTip: View {
    let title: String
    let explanation: String

    @State private var isHovered = false
    @State private var isPinned = false
    @State private var dismissWork: DispatchWorkItem?

    private var isPresented: Binding<Bool> {
        Binding(
            get: { isHovered || isPinned },
            set: { newVal in
                if !newVal {
                    isHovered = false
                    isPinned = false
                }
            }
        )
    }

    var body: some View {
        Button {
            isPinned.toggle()
        } label: {
            Text("?")
                .font(.system(size: 9.5, weight: .bold, design: .rounded))
                .foregroundStyle((isHovered || isPinned) ? Color.accentColor : Color.secondary)
                .frame(width: 15, height: 15)
                .background(
                    Circle()
                        .fill((isHovered || isPinned) ? Color.accentColor.opacity(0.14) : Color.primary.opacity(0.06))
                )
                .overlay(
                    Circle()
                        .stroke((isHovered || isPinned) ? Color.accentColor.opacity(0.45) : Color.primary.opacity(0.14), lineWidth: 0.6)
                )
        }
        .buttonStyle(.plain)
        .onHover { hovering in
            dismissWork?.cancel()
            if hovering {
                isHovered = true
            } else {
                let work = DispatchWorkItem { isHovered = false }
                dismissWork = work
                DispatchQueue.main.asyncAfter(deadline: .now() + 0.12, execute: work)
            }
        }
        .popover(isPresented: isPresented, attachmentAnchor: .rect(.bounds), arrowEdge: .leading) {
            VStack(alignment: .leading, spacing: 5) {
                Text(title)
                    .font(.system(size: 12, weight: .semibold))
                    .foregroundStyle(.primary)
                Text(explanation)
                    .font(.system(size: 12, weight: .regular))
                    .foregroundStyle(.secondary)
                    .lineSpacing(2.5)
                    .fixedSize(horizontal: false, vertical: true)
            }
            .padding(12)
            .frame(width: 248, alignment: .leading)
        }
    }
}

// MARK: - Sparkline Visual

struct SparklineView: View {
    let values: [Double]

    var body: some View {
        GeometryReader { geo in
            let pts = values.isEmpty ? [0.0, 0.0] : (values.count == 1 ? [values[0], values[0]] : values)
            let minV = max(0, (pts.min() ?? 0) * 0.82)
            let maxV = max(minV + 1.0, (pts.max() ?? 1) * 1.08)
            let w = geo.size.width
            let h = geo.size.height

            Path { path in
                for (i, v) in pts.enumerated() {
                    let x = w * CGFloat(i) / CGFloat(max(1, pts.count - 1))
                    let norm = (v - minV) / (maxV - minV)
                    let y = h - CGFloat(norm) * (h - 4) - 2
                    if i == 0 { path.move(to: CGPoint(x: x, y: y)) }
                    else { path.addLine(to: CGPoint(x: x, y: y)) }
                }
            }
            .stroke(Color.accentColor, style: StrokeStyle(lineWidth: 2, lineCap: .round, lineJoin: .round))
        }
    }
}

// MARK: - Memory Governor Stacked Bar

struct GovernorBarView: View {
    let residentGiB: Double
    let activeSlots: Int
    let capSlots: Int
    let isShrinking: Bool

    var body: some View {
        let slotGiB = 1_769_472.0 / 1_073_741_824.0
        let cacheGiB = Double(activeSlots) * slotGiB
        let maxGiB = max(residentGiB + Double(max(capSlots, 128)) * slotGiB, 3.0)
        let resFrac = min(1.0, max(0.05, residentGiB / maxGiB))
        let cacheFrac = min(1.0 - resFrac, max(0.02, cacheGiB / maxGiB))

        GeometryReader { geo in
            HStack(spacing: 2) {
                Capsule()
                    .fill(Color.accentColor)
                    .frame(width: max(8, geo.size.width * resFrac))
                Capsule()
                    .fill(isShrinking ? Color.orange : Color.green)
                    .frame(width: max(4, geo.size.width * cacheFrac))
                Spacer(minLength: 0)
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .background(Capsule().fill(Color.primary.opacity(0.07)))
            .clipShape(Capsule())
            .animation(.spring(response: 0.40, dampingFraction: 0.90), value: activeSlots)
        }
        .frame(height: 8)
    }
}

// MARK: - Per-Token Latency Split Bar

struct LatencySplitBarView: View {
    let ioMs: Double
    let gpuMs: Double
    let mtpMs: Double

    var body: some View {
        let sum = max(0.1, ioMs + gpuMs + mtpMs)
        let fIo = ioMs / sum
        let fGpu = gpuMs / sum
        let fMtp = mtpMs / sum

        GeometryReader { geo in
            let usable = max(1, geo.size.width - 4)
            HStack(spacing: 2) {
                if ioMs > 0.05 {
                    Capsule()
                        .fill(Color.orange)
                        .frame(width: max(4, usable * fIo))
                }
                if gpuMs > 0.05 {
                    Capsule()
                        .fill(Color.accentColor)
                        .frame(width: max(4, usable * fGpu))
                }
                if mtpMs > 0.05 {
                    Capsule()
                        .fill(Color.purple)
                        .frame(width: max(4, usable * fMtp))
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .leading)
            .background(Capsule().fill(Color.primary.opacity(0.07)))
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

struct AssistantContentView: View {
    let text: String
    let thinking: String
    let isStreaming: Bool
    var onCopy: (String) -> Void

    @State private var showThought = false

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            if !thinking.isEmpty {
                VStack(alignment: .leading, spacing: 6) {
                    Button {
                        withAnimation(.spring(response: 0.28, dampingFraction: 0.90)) {
                            showThought.toggle()
                        }
                    } label: {
                        HStack(spacing: 6) {
                            Image(systemName: "brain")
                                .font(.system(size: 11, weight: .medium))
                            Text(isStreaming && text.isEmpty ? "Thinking..." : "Thought")
                                .font(.system(size: 12, weight: .medium))
                            Image(systemName: showThought ? "chevron.up" : "chevron.down")
                                .font(.system(size: 9, weight: .bold))
                        }
                        .foregroundStyle(.secondary)
                        .padding(.horizontal, 10)
                        .padding(.vertical, 5)
                        .background(Capsule().fill(Color.primary.opacity(0.055)))
                    }
                    .buttonStyle(.plain)

                    if showThought {
                        Text(thinking)
                            .font(.system(size: 12.5))
                            .foregroundStyle(.secondary)
                            .lineSpacing(3)
                            .textSelection(.enabled)
                            .padding(10)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .background(RoundedRectangle(cornerRadius: 10).fill(Color.primary.opacity(0.035)))
                            .transition(.opacity.combined(with: .move(edge: .top)))
                    }
                }
            }

            let segments = splitMarkdownSegments(text)
            if segments.isEmpty && isStreaming && thinking.isEmpty {
                HStack(spacing: 6) {
                    ProgressView().controlSize(.small)
                    Text("Streaming...")
                        .font(.system(size: 12.5))
                        .foregroundStyle(.secondary)
                }
            } else {
                ForEach(segments) { seg in
                    if seg.isCode {
                        VStack(alignment: .leading, spacing: 0) {
                            HStack {
                                Text(seg.lang)
                                    .font(.system(size: 11, weight: .medium, design: .monospaced))
                                    .foregroundStyle(.secondary)
                                Spacer()
                                Button {
                                    onCopy(seg.content)
                                } label: {
                                    Text("Copy")
                                        .font(.system(size: 11, weight: .medium))
                                        .foregroundStyle(.secondary)
                                }
                                .buttonStyle(.plain)
                            }
                            .padding(.horizontal, 12)
                            .padding(.vertical, 6)
                            .background(Color.primary.opacity(0.04))

                            Divider().opacity(0.4)

                            ScrollView(.horizontal, showsIndicators: false) {
                                Text(seg.content)
                                    .font(.system(size: 12.5, design: .monospaced))
                                    .textSelection(.enabled)
                                    .padding(12)
                            }
                        }
                        .background(RoundedRectangle(cornerRadius: 10).fill(Color.primary.opacity(0.035)))
                        .overlay(RoundedRectangle(cornerRadius: 10).stroke(Color.primary.opacity(0.09), lineWidth: 0.6))
                    } else {
                        Text(markdownAttributed(seg.content))
                            .font(.system(size: 14.5))
                            .lineSpacing(4)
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
