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
    case custom = "Preset resolution"
    var id: String { rawValue }
}

enum ImageEncoding: String, CaseIterable, Identifiable, Codable {
    case jpeg = "JPEG"
    case png = "PNG"
    var id: String { rawValue }
    var fileExtension: String { self == .jpeg ? "jpg" : "png" }
}

enum ResolutionPreset: String, CaseIterable, Identifiable, Codable {
    case ai128 = "128×128"
    case ai224 = "224×224"
    case ai256 = "256×256"
    case ai384 = "384×384"
    case ai512 = "512×512"
    case ai640 = "640×640"
    case game640 = "640×360"
    case game854 = "854×480"
    case game960 = "960×540"
    case game1280 = "1280×720"
    case game1600 = "1600×900"
    case game1920 = "1920×1080"
    case game2560 = "2560×1440"
    case game3840 = "3840×2160"

    var id: String { rawValue }
    static let ai: [Self] = [.ai128, .ai224, .ai256, .ai384, .ai512, .ai640]
    static let games: [Self] = [.game640, .game854, .game960, .game1280, .game1600, .game1920, .game2560, .game3840]

    var dimensions: CGSize {
        let parts = rawValue.split(separator: "×")
        return CGSize(width: Int(parts[0]) ?? 960, height: Int(parts[1]) ?? 540)
    }
}

struct RecorderConfiguration: Codable {
    static let frameRateOptions: [Double] = [0.1, 0.5, 1, 2, 3, 4, 5, 10, 15, 24, 30, 60, 120]

    var area: CaptureArea = .display
    var centerFraction: Double = 0.5
    var outputSize: OutputSize = .half
    var resolutionPreset: ResolutionPreset = .game960
    var framesPerSecond: Double = 5
    var imageEncoding: ImageEncoding = .jpeg
    var jpegQuality: Double = 0.85
    var captureKeyboard: Bool = true
    var captureMouseMovement: Bool = true
    var captureMouseButtons: Bool = true
    var captureScroll: Bool = true
    var captureGameAudio: Bool = true

    func outputDimensions(for source: CGSize) -> CGSize {
        switch outputSize {
        case .original: return source
        case .half: return CGSize(width: max(1, floor(source.width / 2)), height: max(1, floor(source.height / 2)))
        case .quarter: return CGSize(width: max(1, floor(source.width / 4)), height: max(1, floor(source.height / 4)))
        case .custom: return resolutionPreset.dimensions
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
