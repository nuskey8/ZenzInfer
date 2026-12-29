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
        checksum: "245ab0e3f7bcc46239d07e3eaddc3fc0b2dd1542a83d5a3aba820f72addf22ef"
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
