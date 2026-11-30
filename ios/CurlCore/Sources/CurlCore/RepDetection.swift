import Foundation

private final class AngleSmoother {
    private let alpha = 0.65
    private let peakAlpha = 0.90
    private let medianWindow = 3
    private var window: [Double] = []
    private var uiValue: Double?
    private var detectorValue: Double?
    private var missingCount = 0

    func update(_ raw: Double?) -> (Double?, Double?) {
        guard let raw else {
            missingCount += 1
            if missingCount >= 180 {
                uiValue = nil
                detectorValue = nil
                window.removeAll()
            }
            return (uiValue, detectorValue)
        }
        missingCount = 0
        window.append(raw)
        if window.count > medianWindow { window.removeFirst() }
        let uiInput: Double
        if window.count < medianWindow {
            uiInput = raw
        } else {
            uiInput = window.sorted()[window.count / 2]
        }
        uiValue = uiValue.map { alpha * uiInput + (1 - alpha) * $0 } ?? uiInput
        let detectorAlpha = detectorValue.map { raw < $0 ? max(alpha, peakAlpha) : alpha } ?? alpha
        detectorValue = detectorValue.map { detectorAlpha * raw + (1 - detectorAlpha) * $0 } ?? raw
        return (uiValue, detectorValue)
    }
}

private final class WaveDetector {
    private enum Phase { case resting, curling, returning }
    private let minDrop = 30.0
    private let peakAngle = 100.0
    private let minProminence = 60.0
    private let restAngle = 135.0
    private let minDuration = 1.0
    private var phase = Phase.resting
    private var localHigh = 180.0
    private var localHighTime = 0.0
    private var localMin = 180.0
    private var minTime = 0.0
    private var curlStartTime = 0.0
    private var holdStartTime = 0.0
    private var holdEndTime = 0.0
    private var repStartAngle = 180.0
    private var peakConfirmed = false
    private var waitingForRest = false
    private var previousAngle: Double?
    private var previousTime: Double?
    private var velocityEMA = 0.0
    private var turnaroundTime: Double?
    private var repCount = 0

    struct Event {
        let repNumber: Int
        let startTime: Double
        let endTime: Double
        let duration: Double
        let concentricDuration: Double
        let peakDuration: Double
        let eccentricDuration: Double
    }

    func update(_ angle: Double?, time: Double) -> Event? {
        guard let angle else { return nil }
        if let previousAngle, let previousTime, time > previousTime {
            let velocity = (angle - previousAngle) / (time - previousTime)
            velocityEMA = 0.5 * velocity + 0.5 * velocityEMA
        } else {
            velocityEMA = 0
        }

        var event: Event?
        switch phase {
        case .resting:
            if angle >= restAngle {
                if waitingForRest || localHigh == 180 {
                    localHigh = angle
                    localHighTime = time
                    waitingForRest = false
                } else if angle >= localHigh {
                    localHigh = angle
                    localHighTime = time
                } else if localHigh - angle <= 3 {
                    localHighTime = time
                }
            }
            let excursion = localHigh - angle
            if !waitingForRest, excursion >= minDrop, velocityEMA <= -15 {
                phase = .curling
                localMin = angle
                minTime = time
                curlStartTime = localHighTime > 0 ? localHighTime : time
                repStartAngle = localHigh
                holdStartTime = time
                holdEndTime = 0
                peakConfirmed = false
                turnaroundTime = nil
            }
        case .curling:
            if angle <= localMin {
                localMin = angle
                minTime = time
                peakConfirmed = angle <= peakAngle || localHigh - localMin >= minProminence
            }
            if velocityEMA >= 0, peakConfirmed, turnaroundTime == nil {
                turnaroundTime = time
                holdEndTime = time
                phase = .returning
            }
            if angle >= restAngle, !peakConfirmed {
                phase = .resting
                localHigh = angle
                localHighTime = time
            }
        case .returning:
            if angle >= restAngle {
                let elapsed = time - curlStartTime
                if peakConfirmed, turnaroundTime != nil, elapsed >= minDuration {
                    repCount += 1
                    event = Event(
                        repNumber: repCount,
                        startTime: curlStartTime,
                        endTime: time,
                        duration: elapsed,
                        concentricDuration: max(0.2, minTime - curlStartTime),
                        peakDuration: max(0.1, max(0, holdEndTime - holdStartTime)),
                        eccentricDuration: max(0.2, time - holdEndTime)
                    )
                }
                phase = .resting
                localHigh = angle
                localHighTime = time
                waitingForRest = false
                turnaroundTime = nil
            } else if angle < localMin {
                localMin = angle
                minTime = time
                peakConfirmed = angle <= peakAngle || localHigh - localMin >= minProminence
            }
        }
        previousAngle = angle
        previousTime = time
        return event
    }
}

private struct CurlProgressTracker {
    private enum State {
        case extended
        case curling
        case contracted
        case uncurling
    }

    private var state = State.extended
    private var hasConfirmedExtension = false
    private var previousAngle: Double?
    private var previousTime: Double?
    private var lastValidTime: Double?
    private var velocityEMA = 0.0
    private var negativeVelocityFrames = 0
    private var positiveVelocityFrames = 0
    private var missingFrames = 0
    private var contractionFrames = 0
    private var framesInRep = 0
    private var repStartTime = 0.0
    private var minimumAngle = 180.0

    var isInProgress: Bool { state != .extended }

    mutating func waveRepCompleted() {
        state = .extended
        framesInRep = 0
        minimumAngle = 180
        repStartTime = 0
    }

    mutating func update(_ angle: Double?, time: Double) {
        guard let angle else {
            missingFrames += 1
            let elapsedMissing = lastValidTime.map { max(0, time - $0) } ?? 0
            if missingFrames >= 180 || (lastValidTime != nil && elapsedMissing >= 3.0) {
                state = .extended
                hasConfirmedExtension = false
                missingFrames = 0
                previousAngle = nil
                previousTime = nil
                velocityEMA = 0
                negativeVelocityFrames = 0
                positiveVelocityFrames = 0
            }
            return
        }

        missingFrames = 0
        lastValidTime = time
        let adjustedTime: Double
        if let previousTime, time <= previousTime {
            adjustedTime = previousTime + 1.0 / 30.0
        } else {
            adjustedTime = time
        }
        let dt: Double
        if let previousTime {
            dt = adjustedTime > previousTime ? adjustedTime - previousTime : 1.0 / 30.0
        } else {
            dt = 0
        }
        let velocity = dt > 0 ? (angle - (previousAngle ?? angle)) / dt : 0
        velocityEMA = dt > 0 ? 0.6 * velocity + 0.4 * velocityEMA : 0

        if abs(velocityEMA) <= 15 {
            negativeVelocityFrames = 0
            positiveVelocityFrames = 0
        } else if velocityEMA < -15 {
            negativeVelocityFrames += 1
            positiveVelocityFrames = 0
        } else if velocityEMA > 15 {
            positiveVelocityFrames += 1
            negativeVelocityFrames = 0
        }

        if state == .extended && angle >= 140 {
            negativeVelocityFrames = 0
            positiveVelocityFrames = 0
        }

        if !hasConfirmedExtension {
            guard angle >= 135 else {
                previousAngle = angle
                previousTime = adjustedTime
                return
            }
            hasConfirmedExtension = true
            state = .extended
        }

        switch state {
        case .extended:
            if angle < 125 && negativeVelocityFrames >= 1 {
                state = .curling
                framesInRep = 1
                minimumAngle = angle
                repStartTime = adjustedTime
            }
        case .curling:
            framesInRep += 1
            minimumAngle = min(minimumAngle, angle)
            if angle <= 100 {
                contractionFrames += 1
                if contractionFrames >= 2 {
                    state = .contracted
                    positiveVelocityFrames = 0
                    negativeVelocityFrames = 0
                }
            } else if angle >= 140 {
                resetRep()
            } else {
                contractionFrames = 0
            }
        case .contracted:
            framesInRep += 1
            minimumAngle = min(minimumAngle, angle)
            let releaseRise = angle - minimumAngle
            let releaseReady =
                ((angle >= 110 &&
                    (positiveVelocityFrames >= 1 || velocityEMA > 25) &&
                    releaseRise >= 6) ||
                    angle >= 140)
            if releaseReady {
                state = .uncurling
                if angle >= 140 {
                    finishRep(at: adjustedTime)
                }
            }
        case .uncurling:
            framesInRep += 1
            minimumAngle = min(minimumAngle, angle)
            if angle >= 140 && positiveVelocityFrames >= 1 {
                let duration = adjustedTime - repStartTime
                if minimumAngle <= 100 && (duration >= 1 || framesInRep >= 4) {
                    finishRep(at: adjustedTime)
                }
            }
        }

        previousAngle = angle
        previousTime = adjustedTime
    }

    private mutating func finishRep(at time: Double) {
        state = .extended
        repStartTime = time
        framesInRep = 0
        contractionFrames = 0
        minimumAngle = 180
        velocityEMA = 0
        negativeVelocityFrames = 0
        positiveVelocityFrames = 0
    }

    private mutating func resetRep() {
        state = .extended
        framesInRep = 0
        contractionFrames = 0
        minimumAngle = 180
        repStartTime = 0
    }
}

public struct RepBoundary: Codable, Sendable {
    public let repNumber: Int
    public let arm: String
    public let startFrame: Int
    public let endFrame: Int
    public let startTimeSec: Double
    public let endTimeSec: Double
    public let durationSec: Double
    public let quality: String
    public let qualityStatus: String
    public let qualityFaults: String
    public let discardReason: String

    enum CodingKeys: String, CodingKey {
        case repNumber = "rep_number"
        case arm
        case startFrame = "start_frame"
        case endFrame = "end_frame"
        case startTimeSec = "start_time_sec"
        case endTimeSec = "end_time_sec"
        case durationSec = "duration_sec"
        case quality
        case qualityStatus = "quality_status"
        case qualityFaults = "quality_faults"
        case discardReason = "discard_reason"
    }
}

public final class RepTracker {
    private let leftSmoother = AngleSmoother()
    private let rightSmoother = AngleSmoother()
    private let leftDetector = WaveDetector()
    private let rightDetector = WaveDetector()
    private var leftProgress = CurlProgressTracker()
    private var rightProgress = CurlProgressTracker()
    private var leftHasConfirmedExtension = false
    private var rightHasConfirmedExtension = false
    private var leftMissingFrames = 0
    private var rightMissingFrames = 0
    private var leftCountedReps = 0
    private var rightCountedReps = 0
    private var frameTimes: [(Int, Double)] = []
    private var samples: [(frame: Int, metrics: [String: Any])] = []
    public private(set) var leftDetectorAngle: Double?
    public private(set) var rightDetectorAngle: Double?
    public private(set) var currentRepNumber: Int?

    public init() {}

    public func update(_ pose: Pose) -> [RepBoundary] {
        frameTimes.append((pose.frameIndex, pose.timestampSec))
        let metrics = Geometry.extract(pose).values
        samples.append((pose.frameIndex, metrics))
        let leftRaw = Self.number(metrics["left_elbow"])
        let rightRaw = Self.number(metrics["right_elbow"])
        let leftDetectorValue = leftSmoother.update(leftRaw).1
        let rightDetectorValue = rightSmoother.update(rightRaw).1
        leftDetectorAngle = leftDetectorValue
        rightDetectorAngle = rightDetectorValue
        let leftInput = detectorInput(
            raw: leftRaw,
            smoothed: leftDetectorValue,
            hasConfirmedExtension: &leftHasConfirmedExtension,
            missingFrames: &leftMissingFrames
        )
        let rightInput = detectorInput(
            raw: rightRaw,
            smoothed: rightDetectorValue,
            hasConfirmedExtension: &rightHasConfirmedExtension,
            missingFrames: &rightMissingFrames
        )
        var records: [RepBoundary] = []

        if let event = leftDetector.update(leftInput, time: pose.timestampSec) {
            let record = boundary(event, arm: "left", endFrame: pose.frameIndex)
            records.append(record)
            if record.qualityStatus == "VALID" { leftCountedReps += 1 }
            leftProgress.waveRepCompleted()
        }
        if let event = rightDetector.update(rightInput, time: pose.timestampSec) {
            let record = boundary(event, arm: "right", endFrame: pose.frameIndex)
            records.append(record)
            if record.qualityStatus == "VALID" { rightCountedReps += 1 }
            rightProgress.waveRepCompleted()
        }
        leftProgress.update(leftInput, time: pose.timestampSec)
        rightProgress.update(rightInput, time: pose.timestampSec)
        currentRepNumber = leftProgress.isInProgress || rightProgress.isInProgress
            ? min(leftCountedReps, rightCountedReps) + 1 : nil
        return records
    }

    private func detectorInput(
        raw: Double?,
        smoothed: Double?,
        hasConfirmedExtension: inout Bool,
        missingFrames: inout Int
    ) -> Double? {
        guard raw != nil else {
            missingFrames += 1
            if missingFrames >= 180 {
                hasConfirmedExtension = false
            }
            return nil
        }
        missingFrames = 0
        guard let smoothed else { return nil }
        if !hasConfirmedExtension {
            guard smoothed >= 135 else { return nil }
            hasConfirmedExtension = true
        }
        return smoothed
    }

    private func boundary(_ event: WaveDetector.Event, arm: String, endFrame: Int) -> RepBoundary {
        let startFrame = frameTimes.min {
            abs($0.1 - event.startTime) < abs($1.1 - event.startTime)
        }?.0 ?? endFrame
        let window = samples.filter { $0.frame >= startFrame && $0.frame <= endFrame }
        let wristField = "\(arm)_wrist_pos"
        let shoulderField = "\(arm)_shoulder_pos"
        let distances = window.compactMap { sample -> Double? in
            guard let wrist = Self.point(sample.metrics[wristField]),
                  let shoulder = Self.point(sample.metrics[shoulderField]) else { return nil }
            return hypot(wrist[0] - shoulder[0], wrist[1] - shoulder[1])
        }
        let bodyScale = window.last.flatMap {
            Self.number($0.metrics["body_scale"])
        }.map { $0 > 0 ? $0 : 1 } ?? 1
        var faults: [String] = []
        let minShoulderDistance = distances.min()
        let minShoulderThreshold = 0.07 * bodyScale
        if let minShoulderDistance, minShoulderDistance < minShoulderThreshold {
            faults.append(
                "WRIST_TOO_CLOSE_TO_SHOULDER (\(Self.fixed(minShoulderDistance)) < \(Self.fixed(minShoulderThreshold)))"
            )
        }
        if event.duration < 1.64 {
            faults.append(
                "REP_TOO_FAST (total \(Self.fixed(event.duration))s < 1.64s minimum)"
            )
        }
        return RepBoundary(
            repNumber: event.repNumber,
            arm: arm,
            startFrame: startFrame,
            endFrame: endFrame,
            startTimeSec: event.startTime,
            endTimeSec: event.endTime,
            durationSec: event.duration,
            quality: faults.isEmpty ? "GOOD" : "BAD",
            qualityStatus: minShoulderDistance != nil && minShoulderDistance! < minShoulderThreshold
                ? "HEURISTIC_REJECT"
                : "VALID",
            qualityFaults: faults.joined(separator: ";"),
            discardReason: ""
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

    private static func fixed(_ value: Double) -> String {
        String(format: "%.2f", value)
    }
}
