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

enum CenterAspectRatio: String, CaseIterable, Identifiable, Codable {
    case widescreen = "16:9"
    case sixteenTen = "16:10"
    case fourThree = "4:3"
    case fiveFour = "5:4"
    case threeTwo = "3:2"
    case square = "1:1"
    case custom = "Custom"
    var id: String { rawValue }
    var value: Double {
        switch self {
        case .widescreen: return 16.0 / 9
        case .sixteenTen: return 16.0 / 10
        case .fourThree: return 4.0 / 3
        case .fiveFour: return 5.0 / 4
        case .threeTwo: return 3.0 / 2
        case .square: return 1
        case .custom: return 16.0 / 9
        }
    }
}

struct RecorderConfiguration: Codable, Equatable {
    static let frameRateOptions: [Double] = [0.1, 0.5, 1, 2, 3, 4, 5, 10, 15, 24, 30, 60, 120]

    var area: CaptureArea = .display
    var centerFraction: Double = 0.5
    // Optional fields preserve decoding of existing saved projects.
    var centerAspectRatio: CenterAspectRatio? = .widescreen
    var centerCustomWidth: Double? = 16
    var centerCustomHeight: Double? = 9

    var centerRatio: Double {
        let preset = centerAspectRatio ?? .widescreen
        guard preset == .custom else { return preset.value }
        let width = centerCustomWidth ?? 16
        let height = centerCustomHeight ?? 9
        guard width.isFinite, height.isFinite, width > 0, height > 0 else { return 16.0 / 9 }
        return min(100, max(0.01, width / height))
    }

    func centerCrop(for display: CGSize) -> CGRect {
        guard display.width > 0, display.height > 0 else { return .zero }
        let ratio = centerRatio
        let fraction = min(1, max(0.1, centerFraction.isFinite ? centerFraction : 1))
        let maxWidth = min(display.width, display.height * ratio)
        let maxHeight = maxWidth / ratio
        let width = max(1, floor(maxWidth * fraction))
        let height = max(1, floor(maxHeight * fraction))
        return CGRect(x: floor((display.width - width) / 2),
                      y: floor((display.height - height) / 2),
                      width: width, height: height)
    }
    var outputSize: OutputSize = .half
    var resolutionPreset: ResolutionPreset = .game960
    var framesPerSecond: Double = 5
    var parallelRecordingStreams: Int? = 1
    var imageEncoding: ImageEncoding = .jpeg
    var jpegQuality: Double = 0.85
    // Optional for compatibility with existing desktop project manifests.
    var mobileCameraIDs: [String]? = nil
    var mobileSensors: MobileSensorConfiguration? = nil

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

struct MobileSensorConfiguration: Codable, Equatable {
    var accelerometer = true
    var gyroscope = true
    var deviceMotion = true
    var location = false
    var speed = false
    var compass = false
    var barometer = false
    var sampleRateHz: Double = 20
}

struct CaptureTarget: Identifiable, Hashable {
    enum Kind: Hashable {
        case display(UInt32)
        case window(UInt32)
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
