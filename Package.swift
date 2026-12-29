// swift-tools-version: 6.0
import Foundation
import PackageDescription

let useLocalBinary = ProcessInfo.processInfo.environment["ZENZINFER_LOCAL"] != nil

let cTarget: Target = useLocalBinary
    ? .binaryTarget(
        name: "CZenzInfer",
        path: "zig-out/ZenzInfer.xcframework"
    )
    : .binaryTarget(
        name: "CZenzInfer",
        url: "https://github.com/nuskey8/ZenzInfer/releases/download/v0.2.0/ZenzInfer.xcframework.zip",
        checksum: "d2fd5a98350986e0d951410da6f106bcaa94f90d5c71c9c6dcc4348cdeaa15a0"
    )

let package = Package(
    name: "ZenzInfer",
    platforms: [
        .macOS(.v13),
        .iOS(.v16),
    ],
    products: [
        .library(name: "ZenzInfer", targets: ["ZenzInfer"]),
    ],
    targets: [
        cTarget,
        .target(
            name: "ZenzInfer",
            dependencies: ["CZenzInfer"],
            path: "bindings/swift/Sources/ZenzInfer"
        ),
        .testTarget(
            name: "ZenzInferTests",
            dependencies: ["ZenzInfer"],
            path: "bindings/swift/Tests/ZenzInferTests"
        ),
    ]
)
