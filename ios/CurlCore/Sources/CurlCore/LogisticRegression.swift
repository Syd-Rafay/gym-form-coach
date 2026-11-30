import Foundation

public struct CurlPrediction: Codable, Sendable {
    public let predictedClass: String
    public let probabilities: [Double]

    enum CodingKeys: String, CodingKey {
        case predictedClass = "predicted_class"
        case probabilities
    }
}

public struct CurlLogisticRegression: Sendable {
    private let featureNames: [String]
    private let classes: [String]
    private let medians: [Double]
    private let means: [Double]
    private let scales: [Double]
    private let coefficients: [[Double]]
    private let intercepts: [Double]

    public init(modelJSON: Data) throws {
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
            throw ModelError.invalidExport
        }
        guard names.count == 22,
              medians.count == names.count,
              means.count == names.count,
              scales.count == names.count,
              coefficients.count == classes.count,
              intercepts.count == classes.count,
              coefficients.allSatisfy({ $0.count == names.count }),
              scales.allSatisfy({ $0.isFinite && $0 != 0 }) else {
            throw ModelError.invalidDimensions
        }
        self.featureNames = names
        self.classes = classes
        self.medians = medians
        self.means = means
        self.scales = scales
        self.coefficients = coefficients
        self.intercepts = intercepts
    }

    public func predict(_ row: [String: String]) throws -> CurlPrediction {
        var vector: [Double] = []
        vector.reserveCapacity(featureNames.count)
        for (index, name) in featureNames.enumerated() {
            let raw = row[name] ?? ""
            let value: Double
            if name == "arm" {
                switch raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
                case "left", "0": value = 0
                case "right", "1": value = 1
                default: throw ModelError.invalidArm(raw)
                }
            } else if let parsed = Double(raw.trimmingCharacters(in: .whitespacesAndNewlines)),
                      parsed.isFinite {
                value = parsed
            } else {
                value = medians[index]
            }
            vector.append((value - means[index]) / scales[index])
        }

        let logits = coefficients.enumerated().map { classIndex, weights in
            weights.enumerated().reduce(intercepts[classIndex]) { partial, item in
                partial + item.element * vector[item.offset]
            }
        }
        guard let peak = logits.max() else { throw ModelError.invalidDimensions }
        let exponentials = logits.map { exp($0 - peak) }
        let denominator = exponentials.reduce(0, +)
        let probabilities = exponentials.map { $0 / denominator }
        let winningIndex = probabilities.indices.max { probabilities[$0] < probabilities[$1] } ?? 0
        return CurlPrediction(predictedClass: classes[winningIndex], probabilities: probabilities)
    }

    public var classOrder: [String] { classes }

    public enum ModelError: Error {
        case invalidExport
        case invalidDimensions
        case invalidArm(String)
    }
}
