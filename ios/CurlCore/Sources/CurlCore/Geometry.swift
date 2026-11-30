import Foundation

public struct Landmark: Codable, Sendable {
    public let id: Int
    public let name: String
    public let x: Double
    public let y: Double
    public let z: Double
    public let visibility: Double

    public init(
        id: Int,
        name: String,
        x: Double,
        y: Double,
        z: Double = 0,
        visibility: Double = 1
    ) {
        self.id = id
        self.name = name
        self.x = x
        self.y = y
        self.z = z
        self.visibility = visibility
    }
}

public struct Pose: Codable, Sendable {
    public let frameIndex: Int
    public let timestampSec: Double
    public let hasPose: Bool
    public let imageLandmarks: [Landmark]
    public let worldLandmarks: [Landmark]

    enum CodingKeys: String, CodingKey {
        case frameIndex = "frame_index"
        case timestampSec = "timestamp_sec"
        case hasPose = "has_pose"
        case imageLandmarks = "image_landmarks"
        case worldLandmarks = "world_landmarks"
    }

    public init(
        frameIndex: Int,
        timestampSec: Double,
        hasPose: Bool,
        imageLandmarks: [Landmark],
        worldLandmarks: [Landmark]
    ) {
        self.frameIndex = frameIndex
        self.timestampSec = timestampSec
        self.hasPose = hasPose
        self.imageLandmarks = imageLandmarks
        self.worldLandmarks = worldLandmarks
    }

    public func landmark(_ name: String, world: Bool = false) -> Landmark? {
        let target = name.uppercased()
        return (world ? worldLandmarks : imageLandmarks)
            .first { $0.name.uppercased() == target }
    }
}

public struct ObservationMetrics: Sendable {
    public let values: [String: Any]

    public subscript(_ name: String) -> Any? { values[name] }
}

public enum Geometry {
    private static let minVisibility = 0.7
    private static let epsilon = 1e-7

    public static func extract(_ pose: Pose) -> ObservationMetrics {
        guard pose.hasPose else {
            return ObservationMetrics(values: emptyMetrics())
        }

        let leftKnee = joint(pose, "LEFT_HIP", "LEFT_KNEE", "LEFT_ANKLE")
        let rightKnee = joint(pose, "RIGHT_HIP", "RIGHT_KNEE", "RIGHT_ANKLE")
        let leftHip = joint(pose, "LEFT_SHOULDER", "LEFT_HIP", "LEFT_KNEE")
        let rightHip = joint(pose, "RIGHT_SHOULDER", "RIGHT_HIP", "RIGHT_KNEE")
        let leftTorso = torso(pose, side: "LEFT")
        let rightTorso = torso(pose, side: "RIGHT")
        let leftElbow = elbow(pose, side: "LEFT")
        let rightElbow = elbow(pose, side: "RIGHT")
        let leftUpperArm = upperArm(pose, side: "LEFT")
        let rightUpperArm = upperArm(pose, side: "RIGHT")
        let leftWrist = point(pose.landmark("LEFT_WRIST"))
        let rightWrist = point(pose.landmark("RIGHT_WRIST"))
        let leftShoulder = point(pose.landmark("LEFT_SHOULDER"))
        let rightShoulder = point(pose.landmark("RIGHT_SHOULDER"))
        let leftElbowPosition = point(pose.landmark("LEFT_ELBOW"))
        let rightElbowPosition = point(pose.landmark("RIGHT_ELBOW"))

        let leftWrist3D = worldPoint(pose, "LEFT_WRIST")
        let rightWrist3D = worldPoint(pose, "RIGHT_WRIST")
        let leftShoulder3DX = worldPoint(pose, "LEFT_SHOULDER")?.x
        let rightShoulder3DX = worldPoint(pose, "RIGHT_SHOULDER")?.x
        let leftElbow3D = worldPoint(pose, "LEFT_ELBOW")
        let rightElbow3D = worldPoint(pose, "RIGHT_ELBOW")

        let primaryTorso: Double?
        if let leftTorso, let rightTorso {
            primaryTorso = (leftTorso + rightTorso) / 2
        } else {
            primaryTorso = leftTorso ?? rightTorso
        }

        var shoulderTilt: Double?
        var shoulderHeightDiff: Double?
        if let leftShoulder, let rightShoulder {
            let dy = abs(leftShoulder.y - rightShoulder.y)
            let dx = max(0.05, abs(leftShoulder.x - rightShoulder.x))
            shoulderTilt = atan2(dy, dx) * 180 / .pi
            shoulderHeightDiff = dy
        }

        let bodyScale: Double?
        if let left = visible(pose.landmark("LEFT_SHOULDER")),
           let right = visible(pose.landmark("RIGHT_SHOULDER")) {
            let width = hypot(left.x - right.x, left.y - right.y)
            bodyScale = width <= 0.85 ? min(2.5, max(0.4, width / 0.24)) : nil
        } else {
            bodyScale = nil
        }

        return ObservationMetrics(values: [
            "left_knee": leftKnee as Any? ?? NSNull(),
            "right_knee": rightKnee as Any? ?? NSNull(),
            "left_hip": leftHip as Any? ?? NSNull(),
            "right_hip": rightHip as Any? ?? NSNull(),
            "torso": primaryTorso as Any? ?? NSNull(),
            "left_torso": leftTorso as Any? ?? NSNull(),
            "right_torso": rightTorso as Any? ?? NSNull(),
            "left_elbow": leftElbow as Any? ?? NSNull(),
            "right_elbow": rightElbow as Any? ?? NSNull(),
            "left_upper_arm": leftUpperArm as Any? ?? NSNull(),
            "right_upper_arm": rightUpperArm as Any? ?? NSNull(),
            "left_wrist_pos": leftWrist.map { [$0.x, $0.y] } as Any? ?? NSNull(),
            "right_wrist_pos": rightWrist.map { [$0.x, $0.y] } as Any? ?? NSNull(),
            "left_wrist_3d": leftWrist3D.map { [$0.x, $0.y, $0.z] } as Any? ?? NSNull(),
            "right_wrist_3d": rightWrist3D.map { [$0.x, $0.y, $0.z] } as Any? ?? NSNull(),
            "left_shoulder_pos": leftShoulder.map { [$0.x, $0.y] } as Any? ?? NSNull(),
            "right_shoulder_pos": rightShoulder.map { [$0.x, $0.y] } as Any? ?? NSNull(),
            "left_shoulder_3d_x": leftShoulder3DX as Any? ?? NSNull(),
            "right_shoulder_3d_x": rightShoulder3DX as Any? ?? NSNull(),
            "left_elbow_pos": leftElbowPosition.map { [$0.x, $0.y] } as Any? ?? NSNull(),
            "right_elbow_pos": rightElbowPosition.map { [$0.x, $0.y] } as Any? ?? NSNull(),
            "left_elbow_3d": leftElbow3D.map { [$0.x, $0.y, $0.z] } as Any? ?? NSNull(),
            "right_elbow_3d": rightElbow3D.map { [$0.x, $0.y, $0.z] } as Any? ?? NSNull(),
            "body_scale": bodyScale as Any? ?? NSNull(),
            "left_upper_arm_dev": leftUpperArm.map(abs) as Any? ?? NSNull(),
            "right_upper_arm_dev": rightUpperArm.map(abs) as Any? ?? NSNull(),
            "left_wrist_lateral_dev": lateralDifference(leftWrist, leftShoulder) as Any? ?? NSNull(),
            "right_wrist_lateral_dev": lateralDifference(rightWrist, rightShoulder) as Any? ?? NSNull(),
            "torso_dev": primaryTorso.map(abs) as Any? ?? NSNull(),
            "shoulder_tilt": shoulderTilt as Any? ?? NSNull(),
            "shoulder_height_diff": shoulderHeightDiff as Any? ?? NSNull(),
        ])
    }

    private static func emptyMetrics() -> [String: Any] {
        let keys = [
            "left_knee", "right_knee", "left_hip", "right_hip", "torso",
            "left_torso", "right_torso", "left_elbow", "right_elbow",
            "left_upper_arm", "right_upper_arm", "left_wrist_pos", "right_wrist_pos",
            "left_wrist_3d", "right_wrist_3d", "left_shoulder_pos", "right_shoulder_pos",
            "left_shoulder_3d_x", "right_shoulder_3d_x", "left_elbow_pos", "right_elbow_pos",
            "left_elbow_3d", "right_elbow_3d", "body_scale", "left_upper_arm_dev",
            "right_upper_arm_dev", "left_wrist_lateral_dev", "right_wrist_lateral_dev",
            "torso_dev", "shoulder_tilt", "shoulder_height_diff",
        ]
        return Dictionary(uniqueKeysWithValues: keys.map { ($0, NSNull() as Any) })
    }

    private static func visible(_ landmark: Landmark?) -> Landmark? {
        guard let landmark, landmark.visibility >= minVisibility else { return nil }
        return landmark
    }

    private static func point(_ landmark: Landmark?) -> Landmark? {
        visible(landmark)
    }

    private static func worldPoint(_ pose: Pose, _ name: String) -> Landmark? {
        visible(pose.landmark(name, world: true))
    }

    private static func joint(_ pose: Pose, _ a: String, _ b: String, _ c: String) -> Double? {
        guard let pa = point(pose.landmark(a)),
              let pb = point(pose.landmark(b)),
              let pc = point(pose.landmark(c)) else { return nil }
        return angle2D(pa, pb, pc)
    }

    private static func elbow(_ pose: Pose, side: String) -> Double? {
        let shoulder = "\(side)_SHOULDER"
        let elbow = "\(side)_ELBOW"
        let wrist = "\(side)_WRIST"
        guard let imageA = point(pose.landmark(shoulder)),
              let imageB = point(pose.landmark(elbow)),
              let imageC = point(pose.landmark(wrist)) else { return nil }
        if let worldA = worldPoint(pose, shoulder),
           let worldB = worldPoint(pose, elbow),
           let worldC = worldPoint(pose, wrist),
           let result = angle3D(worldA, worldB, worldC) {
            return result
        }
        return angle2D(imageA, imageB, imageC)
    }

    private static func torso(_ pose: Pose, side: String) -> Double? {
        guard let hip = point(pose.landmark("\(side)_HIP")),
              let shoulder = point(pose.landmark("\(side)_SHOULDER")) else { return nil }
        return angleToVertical(hip, shoulder, verticalY: -1)
    }

    private static func upperArm(_ pose: Pose, side: String) -> Double? {
        guard let shoulder = point(pose.landmark("\(side)_SHOULDER")),
              let elbow = point(pose.landmark("\(side)_ELBOW")) else { return nil }
        return angleToVertical(shoulder, elbow, verticalY: 1)
    }

    private static func lateralDifference(_ a: Landmark?, _ b: Landmark?) -> Double? {
        guard let a, let b else { return nil }
        return abs(a.x - b.x)
    }

    private static func angle2D(_ a: Landmark, _ b: Landmark, _ c: Landmark) -> Double? {
        let ux = a.x - b.x
        let uy = a.y - b.y
        let vx = c.x - b.x
        let vy = c.y - b.y
        let normU = hypot(ux, uy)
        let normV = hypot(vx, vy)
        guard normU >= epsilon, normV >= epsilon else { return nil }
        let cosine = min(1, max(-1, (ux * vx + uy * vy) / (normU * normV)))
        return acos(cosine) * 180 / .pi
    }

    private static func angle3D(_ a: Landmark, _ b: Landmark, _ c: Landmark) -> Double? {
        let ux = a.x - b.x
        let uy = a.y - b.y
        let uz = a.z - b.z
        let vx = c.x - b.x
        let vy = c.y - b.y
        let vz = c.z - b.z
        let normU = sqrt(ux * ux + uy * uy + uz * uz)
        let normV = sqrt(vx * vx + vy * vy + vz * vz)
        guard normU >= epsilon, normV >= epsilon else { return nil }
        let cosine = min(1, max(-1, (ux * vx + uy * vy + uz * vz) / (normU * normV)))
        return acos(cosine) * 180 / .pi
    }

    private static func angleToVertical(_ origin: Landmark, _ target: Landmark, verticalY: Double) -> Double? {
        let x = target.x - origin.x
        let y = target.y - origin.y
        let norm = hypot(x, y)
        guard norm >= epsilon else { return nil }
        let cosine = min(1, max(-1, y * verticalY / norm))
        return acos(cosine) * 180 / .pi
    }
}
