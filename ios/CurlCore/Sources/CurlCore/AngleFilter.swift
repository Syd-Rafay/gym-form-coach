import Foundation

public enum AngleFilter {
    private struct Section {
        let b0: Double
        let b1: Double
        let b2: Double
        let a1: Double
        let a2: Double
    }

    private static let angleColumns = [
        "left_knee",
        "right_knee",
        "left_hip",
        "right_hip",
        "torso",
        "left_elbow",
        "right_elbow",
        "left_upper_arm",
        "right_upper_arm",
        "left_upper_arm_dev",
        "right_upper_arm_dev",
        "left_wrist_lateral_dev",
        "right_wrist_lateral_dev",
        "torso_dev",
        "shoulder_tilt",
        "left_shoulder_x",
        "left_shoulder_y",
        "right_shoulder_x",
        "right_shoulder_y",
    ]

    public static func filterDataset(
        headers: [String],
        rows: [[String: String]],
        defaultSampleRateHz: Double = 60,
        cutoffHz: Double = 6
    ) throws -> FilterDatasetResult {
        let sampleRate = inferredSampleRate(
            headers: headers,
            rows: rows,
            defaultSampleRateHz: defaultSampleRateHz
        )
        let nyquist = sampleRate / 2
        let effectiveCutoff = cutoffHz >= nyquist ? max(0.1, nyquist * 0.8) : cutoffHz
        let activeColumns = angleColumns.filter(headers.contains)
        var filtered: [String: [Double?]] = [:]

        for column in activeColumns {
            let values = rows.map { row -> Double? in
                let raw = (row[column] ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
                guard !raw.isEmpty, raw.lowercased() != "none", let value = Double(raw) else {
                    return nil
                }
                return value.isNaN ? nil : value
            }
            filtered[column] = try filterSeries(
                values,
                cutoffHz: effectiveCutoff,
                sampleRateHz: sampleRate
            )
        }

        var outputRows: [[String: String]] = []
        var fullPrecisionRows: [[String: Double?]] = []
        outputRows.reserveCapacity(rows.count)
        fullPrecisionRows.reserveCapacity(rows.count)

        for index in rows.indices {
            var output = rows[index]
            var precision: [String: Double?] = [:]
            for column in activeColumns {
                let value = filtered[column]![index]
                precision[column] = value
                output[column] = value.map { String(format: "%.4f", locale: Locale(identifier: "en_US_POSIX"), $0) } ?? ""
            }
            outputRows.append(output)
            fullPrecisionRows.append(precision)
        }

        return FilterDatasetResult(
            sampleRateHz: sampleRate,
            cutoffHz: effectiveCutoff,
            angleColumns: activeColumns,
            rows: outputRows,
            fullPrecision: fullPrecisionRows
        )
    }

    public static func filterSeries(
        _ values: [Double?],
        cutoffHz: Double = 6,
        sampleRateHz: Double = 60
    ) throws -> [Double?] {
        let validCount = values.reduce(into: 0) { count, value in
            if value != nil { count += 1 }
        }
        guard validCount >= 30 else { return values }
        guard sampleRateHz > 0, cutoffHz > 0, cutoffHz < sampleRateHz / 2 else {
            throw FilterError.invalidFrequency(cutoffHz: cutoffHz, sampleRateHz: sampleRateHz)
        }

        let interpolated = interpolate(values)
        let sections = try makeSections(cutoffHz: cutoffHz, sampleRateHz: sampleRateHz)
        let padLength = 15
        guard interpolated.count > padLength else {
            throw FilterError.signalTooShort(length: interpolated.count, padLength: padLength)
        }

        let left = (1...padLength).reversed().map { 2 * interpolated[0] - interpolated[$0] }
        let right = (interpolated.count - padLength - 1..<interpolated.count - 1)
            .reversed()
            .map { 2 * interpolated[interpolated.count - 1] - interpolated[$0] }
        let extended = left + interpolated + right
        let forward = applySections(sections, to: extended, initialValue: extended[0])
        let reversed = Array(forward.reversed())
        let backward = applySections(sections, to: reversed, initialValue: reversed[0])
        let unpadded = Array(backward.reversed())
        let output = Array(unpadded[padLength..<(padLength + values.count)])
        return zip(values, output).map { original, filtered in
            original == nil ? nil : filtered
        }
    }

    private static func inferredSampleRate(
        headers: [String],
        rows: [[String: String]],
        defaultSampleRateHz: Double
    ) -> Double {
        guard headers.contains("timestamp_sec"), rows.count >= 10 else {
            return defaultSampleRateHz
        }
        let timestamps = rows.compactMap { row -> Double? in
            let value = (row["timestamp_sec"] ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            guard !value.isEmpty else { return nil }
            return Double(value)
        }
        guard timestamps.count >= 10 else { return defaultSampleRateHz }

        let positiveDifferences = zip(timestamps, timestamps.dropFirst())
            .map { $1 - $0 }
            .filter { $0 > 0.001 }
        guard positiveDifferences.count >= 8 else { return defaultSampleRateHz }
        let sorted = positiveDifferences.sorted()
        let middle = sorted.count / 2
        let median = sorted.count.isMultiple(of: 2)
            ? (sorted[middle - 1] + sorted[middle]) / 2
            : sorted[middle]
        guard median > 0.002 else { return defaultSampleRateHz }
        let inferred = ((1 / median) * 10).rounded(.toNearestOrEven) / 10
        return inferred > 0 ? inferred : defaultSampleRateHz
    }

    private static func interpolate(_ values: [Double?]) -> [Double] {
        let valid = values.enumerated().compactMap { index, value -> (Int, Double)? in
            guard let value else { return nil }
            return (index, value)
        }
        var result = Array(repeating: 0.0, count: values.count)
        guard let first = valid.first, let last = valid.last else { return result }

        for index in 0..<first.0 { result[index] = first.1 }
        for pairIndex in 0..<(valid.count - 1) {
            let (leftIndex, leftValue) = valid[pairIndex]
            let (rightIndex, rightValue) = valid[pairIndex + 1]
            let span = Double(rightIndex - leftIndex)
            for index in leftIndex...rightIndex {
                let fraction = Double(index - leftIndex) / span
                result[index] = leftValue + fraction * (rightValue - leftValue)
            }
        }
        for index in last.0..<values.count { result[index] = last.1 }
        return result
    }

    private static func makeSections(cutoffHz: Double, sampleRateHz: Double) throws -> [Section] {
        guard sampleRateHz > 0, cutoffHz > 0, cutoffHz < sampleRateHz / 2 else {
            throw FilterError.invalidFrequency(cutoffHz: cutoffHz, sampleRateHz: sampleRateHz)
        }
        let warped = tan(.pi * cutoffHz / sampleRateHz)
        let qValues = [
            1 / (2 * sin(.pi / 8)),
            1 / (2 * sin(3 * Double.pi / 8)),
        ]
        return qValues.map { q in
            let denominator = 1 + warped / q + warped * warped
            let b0 = warped * warped / denominator
            return Section(
                b0: b0,
                b1: 2 * b0,
                b2: b0,
                a1: 2 * (warped * warped - 1) / denominator,
                a2: (1 - warped / q + warped * warped) / denominator
            )
        }
    }

    private static func applySections(
        _ sections: [Section],
        to input: [Double],
        initialValue: Double
    ) -> [Double] {
        var signal = input
        var cumulativeGain = 1.0
        for section in sections {
            let gain = (section.b0 + section.b1 + section.b2) / (1 + section.a1 + section.a2)
            var state0 = (gain - section.b0) * cumulativeGain * initialValue
            var state1 = (section.b2 - section.a2 * gain) * cumulativeGain * initialValue
            var output = Array(repeating: 0.0, count: signal.count)
            for index in signal.indices {
                let sample = signal[index]
                let value = section.b0 * sample + state0
                state0 = section.b1 * sample - section.a1 * value + state1
                state1 = section.b2 * sample - section.a2 * value
                output[index] = value
            }
            signal = output
            cumulativeGain *= gain
        }
        return signal
    }
}

public struct FilterDatasetResult: Sendable {
    public let sampleRateHz: Double
    public let cutoffHz: Double
    public let angleColumns: [String]
    public let rows: [[String: String]]
    public let fullPrecision: [[String: Double?]]
}

public enum FilterError: Error, CustomStringConvertible {
    case invalidFrequency(cutoffHz: Double, sampleRateHz: Double)
    case signalTooShort(length: Int, padLength: Int)

    public var description: String {
        switch self {
        case let .invalidFrequency(cutoffHz, sampleRateHz):
            return "invalid filter frequencies cutoff=\(cutoffHz), sample_rate=\(sampleRateHz)"
        case let .signalTooShort(length, padLength):
            return "signal length \(length) must exceed pad length \(padLength)"
        }
    }
}
