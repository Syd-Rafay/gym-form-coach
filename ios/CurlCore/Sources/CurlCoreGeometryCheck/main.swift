import Foundation

let decoder = JSONDecoder()
let tracker = RepTracker()
while let line = readLine() {
    guard let data = line.data(using: .utf8) else {
        fputs("invalid UTF-8 input line\n", stderr)
        exit(2)
    }
    do {
        let pose = try decoder.decode(Pose.self, from: data)
        let boundaries = tracker.update(pose)
        let result: [String: Any] = [
            "frame_index": pose.frameIndex,
            "timestamp_sec": pose.timestampSec,
            "metrics": Geometry.extract(pose).values,
            "detector_angles": [
                "left": tracker.leftDetectorAngle as Any? ?? NSNull(),
                "right": tracker.rightDetectorAngle as Any? ?? NSNull(),
            ],
            "rep_boundaries": boundaries.map {
                [
                    "rep_number": $0.repNumber,
                    "arm": $0.arm,
                    "start_frame": $0.startFrame,
                    "end_frame": $0.endFrame,
                    "start_time_sec": $0.startTimeSec,
                    "end_time_sec": $0.endTimeSec,
                    "duration_sec": $0.durationSec,
                    "quality": $0.quality,
                    "quality_status": $0.qualityStatus,
                    "quality_faults": $0.qualityFaults,
                    "discard_reason": $0.discardReason,
                ] as [String: Any]
            },
        ]
        let encoded = try JSONSerialization.data(withJSONObject: result, options: [.sortedKeys, .fragmentsAllowed])
        guard let output = String(data: encoded, encoding: .utf8) else {
            fputs("failed to encode output\n", stderr)
            exit(2)
        }
        print(output)
    } catch {
        fputs("failed to decode frame: \(error)\n", stderr)
        exit(2)
    }
}
