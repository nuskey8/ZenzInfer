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
        checksum: "3078c9df9b14f25427555fff02ddbb54ed5c26114a2767b0b26fa3bf14a82d3a"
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
