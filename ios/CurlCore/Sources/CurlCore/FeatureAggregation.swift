import Foundation

public struct CurlFeatureDataset: Codable, Sendable {
    public let frames: [[String: String]]
    public let boundaries: [[String: String]]
    public let sourceVideo: String

    enum CodingKeys: String, CodingKey {
        case frames
        case boundaries
        case sourceVideo = "source_video"
    }

    public init(frames: [[String: String]], boundaries: [[String: String]], sourceVideo: String) {
        self.frames = frames
        self.boundaries = boundaries
        self.sourceVideo = sourceVideo
    }
}

public struct CurlFeatureRecord: Codable, Sendable {
    public let fullPrecisionFeatures: [String: Double?]
    public let formattedRow: [String: String]

    enum CodingKeys: String, CodingKey {
        case fullPrecisionFeatures = "full_precision_features"
        case formattedRow = "formatted_row"
    }
}

public enum CurlFeatureAggregator {
    private struct ParsedFrame {
        let index: Int
        let timestamp: Double
        let row: [String: String]
    }

    public static func aggregate(_ dataset: CurlFeatureDataset) -> [CurlFeatureRecord] {
        let frameRows = dataset.frames
        let parsedFrames = frameRows.compactMap { row -> ParsedFrame? in
            guard let index = Int(row["frame_index"] ?? ""),
                  let timestamp = Double(row["timestamp_sec"] ?? "") else { return nil }
            return ParsedFrame(index: index, timestamp: timestamp, row: row)
        }

        return dataset.boundaries.compactMap { boundary in
            guard let repNumber = Int(boundary["rep_number"] ?? ""),
                  let startFrame = Int(boundary["start_frame"] ?? ""),
                  let endFrame = Int(boundary["end_frame"] ?? ""),
                  let startTime = Double(boundary["start_time_sec"] ?? ""),
                  let endTime = Double(boundary["end_time_sec"] ?? "") else { return nil }
            let arm = (boundary["arm"] ?? "unknown").lowercased()
            let duration = Double(boundary["duration_sec"] ?? "") ?? max(0, endTime - startTime)

            var selected: [[String: String]] = []
            if startFrame > 0 && endFrame >= startFrame {
                selected = parsedFrames
                    .filter { startFrame <= $0.index && $0.index <= endFrame }
                    .map(\.row)
            }
            if selected.isEmpty && endTime > startTime {
                selected = parsedFrames
                    .filter { startTime <= $0.timestamp && $0.timestamp <= endTime }
                    .map(\.row)
            }
            if selected.isEmpty {
                selected = parsedFrames
                    .filter { $0.row["rep_number"] == String(repNumber) }
                    .map(\.row)
            }

            let activeElbow = arm == "left" ? "left_elbow" : "right_elbow"
            let activeUpper = arm == "left" ? "left_upper_arm_dev" : "right_upper_arm_dev"
            let activeWrist = arm == "left" ? "left_wrist_lateral_dev" : "right_wrist_lateral_dev"
            let contraElbow = arm == "left" ? "right_elbow" : "left_elbow"
            let contraUpper = arm == "left" ? "right_upper_arm_dev" : "left_upper_arm_dev"

            func values(_ column: String) -> [Double] {
                selected.compactMap { row in
                    guard let text = row[column], let value = Double(text),
                          value.isFinite else { return nil }
                    return value
                }
            }
            func minimum(_ values: [Double]) -> Double? { values.min() }
            func maximum(_ values: [Double]) -> Double? { values.max() }
            func mean(_ values: [Double]) -> Double? {
                guard !values.isEmpty else { return nil }
                return values.reduce(0, +) / Double(values.count)
            }
            func std(_ values: [Double]) -> Double? {
                guard let average = mean(values) else { return nil }
                return sqrt(values.reduce(0) { $0 + ($1 - average) * ($1 - average) } / Double(values.count))
            }

            let elbow = values(activeElbow)
            let upper = values(activeUpper)
            let wrist = values(activeWrist)
            let torso = values("torso_dev")
            let shoulder = values("shoulder_tilt")
            let contraElbowValues = values(contraElbow)
            let contraUpperValues = values(contraUpper)

            let minElbow = minimum(elbow)
            let maxElbow = maximum(elbow)
            let minContra = minimum(contraElbowValues)
            let maxContra = maximum(contraElbowValues)
            let features: [String: Double?] = [
                "min_elbow_angle": minElbow,
                "max_elbow_angle": maxElbow,
                "rom_elbow_angle": minElbow.flatMap { low in maxElbow.map { $0 - low } },
                "mean_elbow_angle": mean(elbow),
                "std_elbow_angle": std(elbow),
                "max_upper_arm_dev": maximum(upper),
                "mean_upper_arm_dev": mean(upper),
                "std_upper_arm_dev": std(upper),
                "max_wrist_lateral_dev": maximum(wrist),
                "mean_wrist_lateral_dev": mean(wrist),
                "max_torso_dev": maximum(torso),
                "mean_torso_dev": mean(torso),
                "std_torso_dev": std(torso),
                "max_shoulder_tilt": maximum(shoulder),
                "mean_shoulder_tilt": mean(shoulder),
                "min_contra_elbow_angle": minContra,
                "max_contra_elbow_angle": maxContra,
                "mean_contra_elbow_angle": mean(contraElbowValues),
                "max_contra_upper_arm_dev": maximum(contraUpperValues),
            ]

            func format(_ value: Double?, digits: Int) -> String {
                guard let value else { return "" }
                return String(format: "%.*f", digits, value)
            }
            var output: [String: String] = [:]
            for (name, value) in features { output[name] = format(value ?? nil, digits: 2) }
            output["start_time_sec"] = format(startTime, digits: 3)
            output["end_time_sec"] = format(endTime, digits: 3)
            output["duration_sec"] = format(duration, digits: 3)
            output["rep_number"] = String(repNumber)
            output["arm"] = arm
            output["start_frame"] = String(startFrame)
            output["end_frame"] = String(endFrame)
            output["quality"] = boundary["quality"] ?? "UNKNOWN"
            output["quality_status"] = boundary["quality_status"] ?? "UNKNOWN"
            output["quality_faults"] = boundary["quality_faults"] ?? ""
            output["discard_reason"] = boundary["discard_reason"] ?? ""
            output["rep_frames_count"] = String(selected.count)
            let first = selected.first ?? frameRows.first ?? [:]
            output["source_video"] = URL(fileURLWithPath: dataset.sourceVideo).lastPathComponent
            output["video_label"] = "unlabeled"
            output["exercise"] = (first["exercise"].flatMap { $0.isEmpty ? nil : $0 }) ?? "bicep_curl"
            output["arm_variation"] = (first["arm_variation"].flatMap { $0.isEmpty ? nil : $0 }) ?? "supinated"
            output["session_id"] = first["session_id"] ?? ""

            return CurlFeatureRecord(fullPrecisionFeatures: features, formattedRow: output)
        }
    }
}
