import AppKit
import CoreGraphics
import Foundation

enum CaptureArea: String, CaseIterable, Identifiable, Codable {
    case display = "Entire display"
    case center = "Center of display"
    case window = "Selected window"
    var id: String { rawValue }
}

enum OutputSize: String, CaseIterable, Identifiable, Codable {
    case original = "Original resolution"
    case half = "Half resolution"
    case quarter = "Quarter resolution"
    case custom = "Custom dimensions"
    var id: String { rawValue }
}

enum ImageEncoding: String, CaseIterable, Identifiable, Codable {
    case jpeg = "JPEG"
    case png = "PNG"
    var id: String { rawValue }
    var fileExtension: String { self == .jpeg ? "jpg" : "png" }
}

struct RecorderConfiguration: Codable {
    static let frameRateOptions: [Double] = [0.1, 0.5, 1, 2, 3, 4, 5, 10, 15, 24, 30, 60, 120]

    var area: CaptureArea = .display
    var centerFraction: Double = 0.5
    var outputSize: OutputSize = .half
    var customWidth: Int = 960
    var customHeight: Int = 540
    var framesPerSecond: Double = 5
    var imageEncoding: ImageEncoding = .jpeg
    var jpegQuality: Double = 0.85
    var captureKeyboard: Bool = true
    var captureMouseMovement: Bool = true
    var captureMouseButtons: Bool = true
    var captureScroll: Bool = true

    func outputDimensions(for source: CGSize) -> CGSize {
        switch outputSize {
        case .original: return source
        case .half: return CGSize(width: max(1, floor(source.width / 2)), height: max(1, floor(source.height / 2)))
        case .quarter: return CGSize(width: max(1, floor(source.width / 4)), height: max(1, floor(source.height / 4)))
        case .custom: return CGSize(width: max(1, customWidth), height: max(1, customHeight))
        }
    }
}

struct CaptureTarget: Identifiable, Hashable {
    enum Kind: Hashable {
        case display(CGDirectDisplayID)
        case window(CGWindowID)
    }
    let kind: Kind
    let name: String
    var id: String {
        switch kind {
        case .display(let value): return "display:\(value)"
        case .window(let value): return "window:\(value)"
        }
    }
}
