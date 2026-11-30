import Foundation

let decoder = JSONDecoder()
while let line = readLine() {
    guard let data = line.data(using: .utf8) else {
        fputs("invalid UTF-8 input line\n", stderr)
        exit(2)
    }
    do {
        let pose = try decoder.decode(Pose.self, from: data)
        let result: [String: Any] = [
            "frame_index": pose.frameIndex,
            "timestamp_sec": pose.timestampSec,
            "metrics": Geometry.extract(pose).values,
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
