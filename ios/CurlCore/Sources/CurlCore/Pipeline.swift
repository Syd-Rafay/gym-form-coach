import Foundation

public indirect enum CurlGeometryValue: Codable, Sendable {
    case number(Double)
    case array([CurlGeometryValue])
    case null

    public init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        if container.decodeNil() {
            self = .null
        } else if let value = try? container.decode(Double.self) {
            self = .number(value)
        } else if let values = try? container.decode([CurlGeometryValue].self) {
            self = .array(values)
        } else {
            throw DecodingError.typeMismatch(
                CurlGeometryValue.self,
                DecodingError.Context(codingPath: decoder.codingPath, debugDescription: "Unsupported geometry value")
            )
        }
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.singleValueContainer()
        switch self {
        case .number(let value): try container.encode(value)
        case .array(let values): try container.encode(values)
        case .null: try container.encodeNil()
        }
    }
}

public struct CurlPipelineInput: Codable, Sendable {
    public let poses: [Pose]
    public let frameMetadata: [String: String]
    public let sourceVideo: String

    enum CodingKeys: String, CodingKey {
        case poses
        case frameMetadata = "frame_metadata"
        case sourceVideo = "source_video"
    }

    public init(poses: [Pose], frameMetadata: [String: String], sourceVideo: String) {
        self.poses = poses
        self.frameMetadata = frameMetadata
        self.sourceVideo = sourceVideo
    }
}

public struct CurlPipelineResult: Codable, Sendable {
    public let geometryMetrics: [[String: CurlGeometryValue]]
    public let rawRows: [[String: String]]
    public let boundaries: [[String: String]]
    public let filteredRows: [[String: String]]
    public let features: [CurlFeatureRecord]
    public let predictions: [CurlPrediction]

    enum CodingKeys: String, CodingKey {
        case rawRows = "raw_rows"
        case geometryMetrics = "geometry_metrics"
        case boundaries
        case filteredRows = "filtered_rows"
        case features
        case predictions
    }
}

public enum CurlPipeline {
    public static let frameHeaders = [
        "timestamp_sec", "frame_index", "left_knee", "right_knee", "left_hip", "right_hip",
        "torso", "left_elbow", "right_elbow", "left_upper_arm", "right_upper_arm",
        "left_upper_arm_dev", "right_upper_arm_dev", "left_wrist_lateral_dev",
        "right_wrist_lateral_dev", "torso_dev", "shoulder_tilt", "left_shoulder_x",
        "left_shoulder_y", "right_shoulder_x", "right_shoulder_y", "exercise",
        "session_id", "arm_variation", "rep_number",
    ]

    public static func run(
        _ input: CurlPipelineInput,
        model: CurlLogisticRegression
    ) throws -> CurlPipelineResult {
        let tracker = RepTracker()
        var boundaries: [RepBoundary] = []
        var geometryMetrics: [[String: CurlGeometryValue]] = []
        var rawRows: [[String: String]] = []
        rawRows.reserveCapacity(input.poses.count)
        geometryMetrics.reserveCapacity(input.poses.count)

        for pose in input.poses {
            boundaries.append(contentsOf: tracker.update(pose))
            let metrics = Geometry.extract(pose).values
            geometryMetrics.append(
                metrics.mapValues { value in
                    if value is NSNull { return .null }
                    if let values = value as? [Double] {
                        return .array(values.map(CurlGeometryValue.number))
                    }
                    if let number = value as? Double { return .number(number) }
                    return .null
                }
            )
            var row: [String: String] = [
                "timestamp_sec": fixed(pose.timestampSec, digits: 3),
                "frame_index": String(pose.frameIndex),
                "exercise": input.frameMetadata["exercise"].flatMap { $0.isEmpty ? nil : $0 } ?? "bicep_curl",
                "session_id": input.frameMetadata["session_id"] ?? "",
                "arm_variation": input.frameMetadata["arm_variation"].flatMap { $0.isEmpty ? nil : $0 } ?? "supinated",
                "rep_number": tracker.currentRepNumber.map(String.init) ?? "",
            ]
            for name in [
                "left_knee", "right_knee", "left_hip", "right_hip", "torso",
                "left_elbow", "right_elbow", "left_upper_arm", "right_upper_arm",
                "left_upper_arm_dev", "right_upper_arm_dev", "left_wrist_lateral_dev",
                "right_wrist_lateral_dev", "torso_dev", "shoulder_tilt",
            ] {
                row[name] = fixed(number(metrics[name]), digits: 2)
            }
            let leftShoulder = point(metrics["left_shoulder_pos"])
            let rightShoulder = point(metrics["right_shoulder_pos"])
            row["left_shoulder_x"] = fixed(leftShoulder?.first, digits: 2)
            row["left_shoulder_y"] = fixed(leftShoulder?.last, digits: 2)
            row["right_shoulder_x"] = fixed(rightShoulder?.first, digits: 2)
            row["right_shoulder_y"] = fixed(rightShoulder?.last, digits: 2)
            rawRows.append(row)
        }

        let filtered = try AngleFilter.filterDataset(headers: frameHeaders, rows: rawRows)
        let boundaryRows = boundaries.map { boundary -> [String: String] in
            [
                "rep_number": String(boundary.repNumber),
                "arm": boundary.arm,
                "start_frame": String(boundary.startFrame),
                "end_frame": String(boundary.endFrame),
                "start_time_sec": fixed(boundary.startTimeSec, digits: 3),
                "end_time_sec": fixed(boundary.endTimeSec, digits: 3),
                "duration_sec": fixed(boundary.durationSec, digits: 3),
                "quality": boundary.quality,
                "quality_status": boundary.qualityStatus,
                "quality_faults": boundary.qualityFaults,
                "discard_reason": boundary.discardReason,
            ]
        }
        let featureRecords = CurlFeatureAggregator.aggregate(
            CurlFeatureDataset(
                frames: filtered.rows,
                boundaries: boundaryRows,
                sourceVideo: input.sourceVideo
            )
        )
        let kept = zip(featureRecords, boundaryRows).filter {
            ($0.1["discard_reason"] ?? "").uppercased() != "ABORTED_RETURNED_TO_REST"
        }
        let predictions = try kept.map { record, _ in
            try model.predict(record.formattedRow)
        }
        return CurlPipelineResult(
            geometryMetrics: geometryMetrics,
            rawRows: rawRows,
            boundaries: boundaryRows,
            filteredRows: filtered.rows,
            features: featureRecords,
            predictions: predictions
        )
    }

    private static func number(_ value: Any?) -> Double? {
        guard let value, !(value is NSNull) else { return nil }
        return value as? Double
    }

    private static func point(_ value: Any?) -> [Double]? {
        guard let value else { return nil }
        return value as? [Double]
    }

    private static func fixed(_ value: Double?, digits: Int) -> String {
        guard let value else { return "" }
        return String(format: "%.*f", locale: Locale(identifier: "en_US_POSIX"), digits, value)
    }

    private static func fixed(_ value: Double, digits: Int) -> String {
        fixed(Optional(value), digits: digits)
    }
}
