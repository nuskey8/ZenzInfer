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
        url: "https://github.com/nuskey8/ZenzInfer/releases/download/v0.1.0/ZenzInfer.xcframework.zip",
        checksum: "3818df9efa5964934238f82a98548ef471288cc269a838e18da88953757782c0"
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
