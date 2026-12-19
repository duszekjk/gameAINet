// swift-tools-version: 6.2
import PackageDescription

let package = Package(
    name: "GameAINet",
    platforms: [.macOS(.v26)],
    products: [.executable(name: "GameAINet", targets: ["GameAINet"])],
    dependencies: [.package(url: "https://github.com/ml-explore/mlx-swift.git", exact: "0.31.3")],
    targets: [
        .executableTarget(
            name: "GameAINet",
            dependencies: [
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXOptimizers", package: "mlx-swift")
            ],
            path: "Sources/GameAINet",
            resources: [.process("default-gameplay.jpg")]
        )
    ],
    swiftLanguageModes: [.v5]
)
