import AppKit
import CoreImage
import Foundation
import UniformTypeIdentifiers
import Vision

struct MaskStroke: Identifiable, Equatable {
    let id = UUID()
    var points: [CGPoint] // Normalized 0..1 coordinates inside image bounds
    var radiusRatio: CGFloat // Brush radius as fraction of min(width, height)
    var isEraser: Bool
}

enum ImageExportFormat: String, CaseIterable {
    case png = "PNG (Lossless)"
    case jpeg = "JPEG (Compact)"
    case heic = "HEIC (Apple)"

    var utType: UTType {
        switch self {
        case .png:  return .png
        case .jpeg: return .jpeg
        case .heic: return .heic
        }
    }

    var fileExtension: String {
        switch self {
        case .png:  return "png"
        case .jpeg: return "jpg"
        case .heic: return "heic"
        }
    }
}

enum VisionMaskEngine {
    /// Uses macOS 14+ Apple Neural Engine subject segmentation to produce a grayscale [0..1] foreground mask
    /// where white = subject and black = background.
    static func generateForegroundMask(imagePath: String) -> CGImage? {
        let url = URL(fileURLWithPath: imagePath)
        guard let ciInput = CIImage(contentsOf: url) else { return nil }
        let req = VNGenerateForegroundInstanceMaskRequest()
        let handler = VNImageRequestHandler(ciImage: ciInput, options: [:])
        do {
            try handler.perform([req])
            guard let obs = req.results?.first else { return nil }
            let buf = try obs.generateScaledMaskForImage(forInstances: obs.allInstances, from: handler)
            let maskCI = CIImage(cvPixelBuffer: buf)
            let ctx = CIContext(options: nil)
            return ctx.createCGImage(maskCI, from: maskCI.extent)
        } catch {
            return nil
        }
    }

    /// 1-click transparent background removal on Apple Neural Engine -> saves crisp RGBA PNG.
    static func removeBackgroundToTransparentPNG(imagePath: String, outPath: String) -> Bool {
        let url = URL(fileURLWithPath: imagePath)
        guard let ciInput = CIImage(contentsOf: url) else { return false }
        let req = VNGenerateForegroundInstanceMaskRequest()
        let handler = VNImageRequestHandler(ciImage: ciInput, options: [:])
        do {
            try handler.perform([req])
            guard let obs = req.results?.first else { return false }
            let buf = try obs.generateMaskedImage(
                ofInstances: obs.allInstances,
                from: handler,
                croppedToInstancesExtent: false
            )
            let outCI = CIImage(cvPixelBuffer: buf)
            let ctx = CIContext(options: nil)
            guard let cg = ctx.createCGImage(outCI, from: outCI.extent) else { return false }
            return writeCGImage(cg, to: URL(fileURLWithPath: outPath), format: .png)
        } catch {
            return false
        }
    }

    /// Renders the user's combined Vision base mask + freehand brush/eraser strokes into a soft-feathered
    /// grayscale PNG (white = edit, black = keep original locked) for Undertow-DiT `--mask`.
    static func renderCompositeMaskPNG(
        baseMask: CGImage?,
        invertBase: Bool,
        strokes: [MaskStroke],
        width: Int,
        height: Int
    ) -> Data? {
        let W = max(64, width)
        let H = max(64, height)
        let cs = CGColorSpaceCreateDeviceGray()
        guard let ctx = CGContext(
            data: nil, width: W, height: H,
            bitsPerComponent: 8, bytesPerRow: W,
            space: cs, bitmapInfo: CGImageAlphaInfo.none.rawValue
        ) else { return nil }

        // Start black (locked)
        ctx.setFillColor(gray: 0.0, alpha: 1.0)
        ctx.fill(CGRect(x: 0, y: 0, width: W, height: H))

        if let base = baseMask {
            if invertBase {
                // Draw inverted mask: white where background, black where subject
                let ciMask = CIImage(cgImage: base)
                let inv = ciMask.applyingFilter("CIColorInvert")
                let ciCtx = CIContext(options: nil)
                if let invCG = ciCtx.createCGImage(inv, from: inv.extent) {
                    ctx.draw(invCG, in: CGRect(x: 0, y: 0, width: W, height: H))
                }
            } else {
                ctx.draw(base, in: CGRect(x: 0, y: 0, width: W, height: H))
            }
        }

        // Flip to top-left origin to match SwiftUI Canvas normalized coordinates
        ctx.saveGState()
        ctx.translateBy(x: 0, y: CGFloat(H))
        ctx.scaleBy(x: 1, y: -1)
        ctx.setLineCap(.round)
        ctx.setLineJoin(.round)

        let minDim = CGFloat(min(W, H))
        for s in strokes {
            guard !s.points.isEmpty else { continue }
            let lineW = max(4.0, s.radiusRatio * minDim * 2.0)
            ctx.setLineWidth(lineW)
            ctx.setStrokeColor(gray: s.isEraser ? 0.0 : 1.0, alpha: 1.0)
            ctx.setFillColor(gray: s.isEraser ? 0.0 : 1.0, alpha: 1.0)

            if s.points.count == 1 {
                let p = CGPoint(x: s.points[0].x * CGFloat(W), y: s.points[0].y * CGFloat(H))
                let r = lineW * 0.5
                ctx.fillEllipse(in: CGRect(x: p.x - r, y: p.y - r, width: lineW, height: lineW))
            } else {
                ctx.beginPath()
                ctx.move(to: CGPoint(x: s.points[0].x * CGFloat(W), y: s.points[0].y * CGFloat(H)))
                for pt in s.points.dropFirst() {
                    ctx.addLine(to: CGPoint(x: pt.x * CGFloat(W), y: pt.y * CGFloat(H)))
                }
                ctx.strokePath()
            }
        }
        ctx.restoreGState()

        guard let rawCG = ctx.makeImage() else { return nil }
        // Subtle 5px feather so flow-matching boundary lighting harmonizes naturally
        let ciRaw = CIImage(cgImage: rawCG)
        let blurred = ciRaw.clampedToExtent()
            .applyingFilter("CIGaussianBlur", parameters: [kCIInputRadiusKey: 5.0])
            .cropped(to: ciRaw.extent)
        let ciCtx = CIContext(options: nil)
        guard let finalCG = ciCtx.createCGImage(blurred, from: ciRaw.extent) else { return nil }
        let rep = NSBitmapImageRep(cgImage: finalCG)
        return rep.representation(using: .png, properties: [:])
    }

    /// Creates a tinted translucent SwiftUI preview image of the Vision base mask for on-canvas feedback.
    static func makeTintedMaskPreview(baseMask: CGImage, invertBase: Bool) -> NSImage? {
        var ci = CIImage(cgImage: baseMask)
        if invertBase {
            ci = ci.applyingFilter("CIColorInvert")
        }
        // Turn grayscale luminance into alpha on a crisp indigo/violet highlight tint
        let maskToAlpha = ci.applyingFilter("CIMaskToAlpha")
        let tint = CIImage(color: CIColor(red: 0.36, green: 0.48, blue: 1.0, alpha: 0.52)).cropped(to: ci.extent)
        let blended = tint.applyingFilter("CISourceInCompositing", parameters: [kCIInputBackgroundImageKey: maskToAlpha])
        let ctx = CIContext(options: nil)
        guard let cg = ctx.createCGImage(blended, from: ci.extent) else { return nil }
        return NSImage(cgImage: cg, size: NSSize(width: cg.width, height: cg.height))
    }

    static func writeCGImage(_ cg: CGImage, to url: URL, format: ImageExportFormat) -> Bool {
        guard let dst = CGImageDestinationCreateWithURL(url as CFURL, format.utType.identifier as CFString, 1, nil) else {
            return false
        }
        var props: [CFString: Any] = [:]
        if format == .jpeg || format == .heic {
            props[kCGImageDestinationLossyCompressionQuality] = 0.92
        }
        CGImageDestinationAddImage(dst, cg, props as CFDictionary)
        return CGImageDestinationFinalize(dst)
    }

    static func exportImageFile(from srcPath: String, to dstURL: URL, format: ImageExportFormat) -> Bool {
        if format == .png {
            do {
                if FileManager.default.fileExists(atPath: dstURL.path) {
                    try FileManager.default.removeItem(at: dstURL)
                }
                try FileManager.default.copyItem(at: URL(fileURLWithPath: srcPath), to: dstURL)
                return true
            } catch {
                return false
            }
        }
        guard let img = NSImage(contentsOfFile: srcPath),
              let cg = img.cgImage(forProposedRect: nil, context: nil, hints: nil)
        else { return false }
        return writeCGImage(cg, to: dstURL, format: format)
    }
}
