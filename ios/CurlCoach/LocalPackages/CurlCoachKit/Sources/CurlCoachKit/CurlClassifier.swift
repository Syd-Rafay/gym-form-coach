import Foundation

public struct CurlClassifierPrediction: Codable, Equatable, Sendable {
    public let predictedClass: String
    public let probabilities: [Double]

    public init(predictedClass: String, probabilities: [Double]) {
        self.predictedClass = predictedClass
        self.probabilities = probabilities
    }
}

public struct CurlExplanationItem: Identifiable, Codable, Equatable, Sendable {
    public var id: String { feature }
    public let feature: String
    public let label: String
    public let contribution: Double

    public init(feature: String, label: String, contribution: Double) {
        self.feature = feature
        self.label = label
        self.contribution = contribution
    }
}

public struct CurlDetailedPrediction: Sendable {
    public let prediction: CurlClassifierPrediction
    public let runnerUpClass: String
    public let topReasons: [CurlExplanationItem]
    public let topProbability: Double
    public let isUnsure: Bool
    public let maxProbDiff: Double
    public let marginDiff: Double
}

public struct ExportedLRParameters: Sendable {
    public static let unsureProbabilityThreshold: Double = 0.60

    public static let original22FeatureNames: [String] = [
        "arm",
        "min_elbow_angle",
        "max_elbow_angle",
        "rom_elbow_angle",
        "mean_elbow_angle",
        "std_elbow_angle",
        "max_upper_arm_dev",
        "mean_upper_arm_dev",
        "std_upper_arm_dev",
        "max_wrist_lateral_dev",
        "mean_wrist_lateral_dev",
        "max_torso_dev",
        "mean_torso_dev",
        "std_torso_dev",
        "max_shoulder_tilt",
        "mean_shoulder_tilt",
        "min_contra_elbow_angle",
        "max_contra_elbow_angle",
        "mean_contra_elbow_angle",
        "max_contra_upper_arm_dev",
        "duration_sec",
        "rep_frames_count",
    ]

    public static let plainFeatureLabels: [String: String] = [
        "arm": "active arm",
        "min_elbow_angle": "minimum elbow angle (deg)",
        "max_elbow_angle": "maximum elbow angle (deg)",
        "rom_elbow_angle": "elbow range of motion (deg)",
        "mean_elbow_angle": "mean elbow angle (deg)",
        "std_elbow_angle": "elbow angle variability (deg)",
        "max_upper_arm_dev": "upper-arm lateral deviation (deg)",
        "mean_upper_arm_dev": "mean upper-arm deviation (deg)",
        "std_upper_arm_dev": "upper-arm deviation variability (deg)",
        "max_wrist_lateral_dev": "wrist lateral deviation (m)",
        "mean_wrist_lateral_dev": "mean wrist lateral deviation (m)",
        "max_torso_dev": "torso lean (deg)",
        "mean_torso_dev": "mean torso lean (deg)",
        "std_torso_dev": "torso lean variability (deg)",
        "max_shoulder_tilt": "shoulder tilt (deg)",
        "mean_shoulder_tilt": "mean shoulder tilt (deg)",
        "min_contra_elbow_angle": "contralateral minimum elbow angle (deg)",
        "max_contra_elbow_angle": "contralateral maximum elbow angle (deg)",
        "mean_contra_elbow_angle": "contralateral mean elbow angle (deg)",
        "max_contra_upper_arm_dev": "contralateral upper-arm deviation (deg)",
        "duration_sec": "rep duration (s)",
        "rep_frames_count": "rep frame count",
    ]

    public let modelID: String
    public let displayName: String
    public let featureNames: [String]
    public let classes: [String]
    public let medians: [Double]
    public let means: [Double]
    public let scales: [Double]
    public let coefficients: [[Double]]
    public let intercepts: [Double]

    public enum LoadError: Error, Equatable {
        case invalidExport
        case invalidDimensions
        case invalidArm(String)
    }

    public init(modelJSON: Data, fallbackModelID: String = "", fallbackDisplayName: String = "") throws {
        guard let root = try JSONSerialization.jsonObject(with: modelJSON) as? [String: Any],
              let names = root["feature_names"] as? [String],
              let preprocessing = root["preprocessing"] as? [String: Any],
              let medians = preprocessing["imputer_statistics"] as? [Double],
              let scaler = preprocessing["standard_scaler"] as? [String: Any],
              let means = scaler["mean"] as? [Double],
              let scales = scaler["scale"] as? [Double],
              let classifier = root["classifier"] as? [String: Any],
              let classes = classifier["classes"] as? [String],
              let coefficients = classifier["coefficients"] as? [[Double]],
              let intercepts = classifier["intercepts"] as? [Double] else {
            throw LoadError.invalidExport
        }
        guard !names.isEmpty,
              !classes.isEmpty,
              medians.count == names.count,
              means.count == names.count,
              scales.count == names.count,
              coefficients.count == classes.count,
              intercepts.count == classes.count,
              coefficients.allSatisfy({ $0.count == names.count }),
              scales.allSatisfy({ $0.isFinite && $0 != 0 }),
              medians.allSatisfy(\.isFinite),
              means.allSatisfy(\.isFinite),
              intercepts.allSatisfy(\.isFinite),
              coefficients.allSatisfy({ $0.allSatisfy(\.isFinite) }) else {
            throw LoadError.invalidDimensions
        }

        self.modelID = (root["model_id"] as? String).flatMap { $0.isEmpty ? nil : $0 } ?? fallbackModelID
        self.displayName = (root["display_name"] as? String).flatMap { $0.isEmpty ? nil : $0 } ?? fallbackDisplayName
        self.featureNames = names
        self.classes = classes
        self.medians = medians
        self.means = means
        self.scales = scales
        self.coefficients = coefficients
        self.intercepts = intercepts
    }

    public static func plainFeatureLabel(for feature: String) -> String {
        plainFeatureLabels[feature] ?? feature.replacingOccurrences(of: "_", with: " ")
    }

    public func standardize(_ row: [String: String]) throws -> [Double] {
        var standardized: [Double] = []
        standardized.reserveCapacity(featureNames.count)
        for (index, name) in featureNames.enumerated() {
            let raw = (row[name] ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            let value: Double
            if name == "arm" {
                switch raw.lowercased() {
                case "left", "0": value = 0
                case "right", "1": value = 1
                default: throw LoadError.invalidArm(raw)
                }
            } else if let parsed = Double(raw), parsed.isFinite {
                value = parsed
            } else {
                value = medians[index]
            }
            standardized.append((value - means[index]) / scales[index])
        }
        return standardized
    }

    public func predict(_ row: [String: String]) throws -> CurlClassifierPrediction {
        let detailed = try predictDetailed(row)
        return detailed.prediction
    }

    public func predictDetailed(
        _ row: [String: String],
        referenceProbabilities: [Double]? = nil,
        unsureThreshold: Double = ExportedLRParameters.unsureProbabilityThreshold
    ) throws -> CurlDetailedPrediction {
        let standardized = try standardize(row)
        let logits = coefficients.enumerated().map { classIndex, weights in
            weights.enumerated().reduce(intercepts[classIndex]) { partial, item in
                partial + item.element * standardized[item.offset]
            }
        }
        guard let peak = logits.max() else {
            throw LoadError.invalidDimensions
        }
        let exps = logits.map { exp($0 - peak) }
        let denom = exps.reduce(0, +)
        guard denom > 0, denom.isFinite else {
            throw LoadError.invalidDimensions
        }
        let probabilities = exps.map { $0 / denom }
        let winningIndex = probabilities.indices.max { probabilities[$0] < probabilities[$1] } ?? 0
        let predictedClass = classes[winningIndex]
        let topProbability = probabilities[winningIndex]
        let prediction = CurlClassifierPrediction(predictedClass: predictedClass, probabilities: probabilities)

        let compareProbs = referenceProbabilities ?? probabilities
        let maxDiff = zip(probabilities, compareProbs).map { abs($0 - $1) }.max() ?? 0

        let runnerUpIdx = classes.indices
            .filter { $0 != winningIndex }
            .max { logits[$0] < logits[$1] }

        let runnerUpClass: String
        let topReasons: [CurlExplanationItem]
        let marginDiff: Double
        if let runnerUpIdx {
            runnerUpClass = classes[runnerUpIdx]
            let targetWeights = coefficients[winningIndex]
            let runnerWeights = coefficients[runnerUpIdx]
            let allContributions: [CurlExplanationItem] = featureNames.enumerated().map { index, name in
                let contrib = (targetWeights[index] - runnerWeights[index]) * standardized[index]
                return CurlExplanationItem(
                    feature: name,
                    label: Self.plainFeatureLabel(for: name),
                    contribution: contrib
                )
            }
            let logitMargin = logits[winningIndex] - logits[runnerUpIdx]
            let reconstructed = allContributions.reduce(intercepts[winningIndex] - intercepts[runnerUpIdx]) {
                $0 + $1.contribution
            }
            marginDiff = abs(reconstructed - logitMargin)
            topReasons = Array(
                allContributions
                    .sorted { abs($0.contribution) > abs($1.contribution) }
                    .prefix(3)
            )
        } else {
            runnerUpClass = ""
            topReasons = []
            marginDiff = 0
        }

        return CurlDetailedPrediction(
            prediction: prediction,
            runnerUpClass: runnerUpClass,
            topReasons: topReasons,
            topProbability: topProbability,
            isUnsure: topProbability < unsureThreshold,
            maxProbDiff: maxDiff,
            marginDiff: marginDiff
        )
    }
}
