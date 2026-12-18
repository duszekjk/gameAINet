// swift-tools-version: 6.2
import PackageDescription

let package = Package(
    name: "GameAINet",
    platforms: [.macOS(.v26)],
    products: [.executable(name: "GameAINet", targets: ["GameAINet"])],
    targets: [
        .executableTarget(
            name: "GameAINet",
            path: "Sources/GameAINet",
            resources: [.process("default-gameplay.jpg")]
        )
    ],
    swiftLanguageModes: [.v5]
)
