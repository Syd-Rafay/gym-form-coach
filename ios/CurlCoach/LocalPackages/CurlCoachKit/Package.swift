// swift-tools-version: 5.7
import PackageDescription

let package = Package(
    name: "CurlCoachKit",
    platforms: [.iOS(.v15), .macOS(.v13)],
    products: [
        .library(name: "CurlCoachKit", targets: ["CurlCoachKit"]),
    ],
    dependencies: [
        .package(path: "../../../CurlCore"),
    ],
    targets: [
        .target(
            name: "CurlCoachKit",
            dependencies: [
                .product(name: "CurlCore", package: "CurlCore"),
            ]
        ),
        .testTarget(
            name: "CurlCoachKitTests",
            dependencies: [
                "CurlCoachKit",
                .product(name: "CurlCore", package: "CurlCore"),
            ],
            resources: [
                .copy("Fixtures"),
            ]
        ),
    ]
)
