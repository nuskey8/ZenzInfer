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
        checksum: "44018af4c6d68863c514ee125fadcd434db93a7305f7ff2387b6201f8d7bcbe2"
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
