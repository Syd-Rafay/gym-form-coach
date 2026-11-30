// swift-tools-version: 5.7
import PackageDescription

let package = Package(
    name: "CurlCore",
    platforms: [.iOS(.v15), .macOS(.v13)],
    products: [
        .library(name: "CurlCore", targets: ["CurlCore"]),
        .executable(name: "curlcore-geometry-check", targets: ["CurlCoreGeometryCheck"]),
    ],
    targets: [
        .target(name: "CurlCore"),
        .executableTarget(
            name: "CurlCoreGeometryCheck",
            dependencies: ["CurlCore"]
        ),
    ]
)
