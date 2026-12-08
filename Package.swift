// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "GameAINet",
    platforms: [.macOS(.v13)],
    products: [.executable(name: "GameAINet", targets: ["GameAINet"])],
    targets: [
        .executableTarget(
            name: "GameAINet",
            path: "Sources/GameAINet"
        )
    ]
)
