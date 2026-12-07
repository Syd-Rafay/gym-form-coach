import CoreGraphics
import CurlCore
import Foundation

public struct PreviewLandmarkPoint: Equatable, Sendable {
    public let id: Int
    public let x: Double
    public let y: Double
    public let visibility: Double

    public init(id: Int, x: Double, y: Double, visibility: Double) {
        self.id = id
        self.x = x
        self.y = y
        self.visibility = visibility
    }
}

public struct SkeletonPreviewSegment: Equatable, Sendable {
    public let start: PreviewLandmarkPoint
    public let end: PreviewLandmarkPoint

    public init(start: PreviewLandmarkPoint, end: PreviewLandmarkPoint) {
        self.start = start
        self.end = end
    }
}

public enum SkeletonPreviewBuilder {
    /// Matches `CurlCore/Geometry.swift:71` (`minVisibility = 0.7`) and MediaPipe confidence 0.7.
    public static let defaultVisibilityThreshold: Double = 0.7
    public static let maxPreviewWidth: CGFloat = 480
    public static let throttleIntervalSeconds: TimeInterval = 0.20

    /// Standard MediaPipe 33-landmark pose connections (only rendered when both endpoints pass visibility).
    public static let poseConnections: [(Int, Int)] = [
        // Torso
        (11, 12), (11, 23), (12, 24), (23, 24),
        // Left arm
        (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
        // Right arm
        (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
        // Lower body (only drawn if those landmarks are actually detected with sufficient visibility)
        (23, 25), (25, 27), (27, 29), (27, 31), (29, 31),
        (24, 26), (26, 28), (28, 30), (28, 32), (30, 32),
    ]

    public static func previewSize(for sourceSize: CGSize, maxWidth: CGFloat = maxPreviewWidth) -> CGSize {
        let w = sourceSize.width
        let h = sourceSize.height
        guard w > 0, h > 0, maxWidth > 0 else { return .zero }
        if w <= maxWidth {
            return CGSize(width: w.rounded(), height: h.rounded())
        }
        let scale = maxWidth / w
        return CGSize(
            width: max(1, (w * scale).rounded()),
            height: max(1, (h * scale).rounded())
        )
    }

    public static func filterDetectedLandmarks(
        _ landmarks: [CurlCore.Landmark],
        visibilityThreshold: Double = defaultVisibilityThreshold
    ) -> [PreviewLandmarkPoint] {
        landmarks.compactMap { lm in
            guard lm.visibility.isFinite,
                  lm.visibility >= visibilityThreshold,
                  lm.x.isFinite,
                  lm.y.isFinite,
                  lm.x >= 0, lm.x <= 1,
                  lm.y >= 0, lm.y <= 1 else {
                return nil
            }
            return PreviewLandmarkPoint(id: lm.id, x: lm.x, y: lm.y, visibility: lm.visibility)
        }
    }

    public static func visibleSegments(from detectedLandmarks: [PreviewLandmarkPoint]) -> [SkeletonPreviewSegment] {
        var byID: [Int: PreviewLandmarkPoint] = [:]
        byID.reserveCapacity(detectedLandmarks.count)
        for point in detectedLandmarks {
            byID[point.id] = point
        }
        return poseConnections.compactMap { startID, endID in
            guard let p0 = byID[startID], let p1 = byID[endID] else { return nil }
            return SkeletonPreviewSegment(start: p0, end: p1)
        }
    }
}

public struct SkeletonPreviewThrottle: Sendable {
    public let minInterval: TimeInterval
    private var lastUpdateTime: TimeInterval?

    public init(minInterval: TimeInterval = SkeletonPreviewBuilder.throttleIntervalSeconds) {
        self.minInterval = minInterval
    }

    public mutating func shouldEmit(at timestamp: TimeInterval) -> Bool {
        if let last = lastUpdateTime, (timestamp - last) < minInterval {
            return false
        }
        lastUpdateTime = timestamp
        return true
    }

    public mutating func reset() {
        lastUpdateTime = nil
    }
}
