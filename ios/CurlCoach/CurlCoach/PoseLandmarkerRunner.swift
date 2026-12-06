import CurlCore
import Foundation
import MediaPipeTasksVision

struct ExportedLRParameters {
    let featureNames: [String]
    let classes: [String]
    let medians: [Double]
    let means: [Double]
    let scales: [Double]
    let coefficients: [[Double]]
    let intercepts: [Double]
}

enum PoseLandmarkerRunnerError: LocalizedError {
    case missingPoseModel
    case missingClassifierModel

    var errorDescription: String? {
        switch self {
        case .missingPoseModel:
            return "Missing pose_landmarker_heavy.task. Add it under Resources."
        case .missingClassifierModel:
            return "Missing lr_model_export.json in the app bundle."
        }
    }
}

enum PoseLandmarkerFactory {
    private static let landmarkNames = [
        "NOSE", "LEFT_EYE_INNER", "LEFT_EYE", "LEFT_EYE_OUTER", "RIGHT_EYE_INNER",
        "RIGHT_EYE", "RIGHT_EYE_OUTER", "LEFT_EAR", "RIGHT_EAR", "MOUTH_LEFT",
        "MOUTH_RIGHT", "LEFT_SHOULDER", "RIGHT_SHOULDER", "LEFT_ELBOW", "RIGHT_ELBOW",
        "LEFT_WRIST", "RIGHT_WRIST", "LEFT_PINKY", "RIGHT_PINKY", "LEFT_INDEX",
        "RIGHT_INDEX", "LEFT_THUMB", "RIGHT_THUMB", "LEFT_HIP", "RIGHT_HIP",
        "LEFT_KNEE", "RIGHT_KNEE", "LEFT_ANKLE", "RIGHT_ANKLE", "LEFT_HEEL",
        "RIGHT_HEEL", "LEFT_FOOT_INDEX", "RIGHT_FOOT_INDEX",
    ]

    static func makeLandmarker() throws -> PoseLandmarker {
        guard let modelURL = Bundle.main.url(forResource: "pose_landmarker_heavy", withExtension: "task") else {
            throw PoseLandmarkerRunnerError.missingPoseModel
        }
        let options = PoseLandmarkerOptions()
        let baseOptions = BaseOptions()
        baseOptions.modelAssetPath = modelURL.path
        options.baseOptions = baseOptions
        options.runningMode = .video
        options.numPoses = 1
        options.minPoseDetectionConfidence = 0.7
        options.minPosePresenceConfidence = 0.7
        options.minTrackingConfidence = 0.7
        options.outputSegmentationMasks = false
        return try PoseLandmarker(options: options)
    }

    static func loadClassifierModel() throws -> CurlLogisticRegression {
        guard let exportURL = Bundle.main.url(forResource: "lr_model_export", withExtension: "json") else {
            throw PoseLandmarkerRunnerError.missingClassifierModel
        }
        return try CurlLogisticRegression(modelJSON: Data(contentsOf: exportURL))
    }

    static func loadScalerMetadata() throws -> [(name: String, mean: Double, scale: Double)] {
        let params = try loadExportedLRParameters()
        return zip(params.featureNames, zip(params.means, params.scales)).map { ($0.0, $0.1.0, $0.1.1) }
    }

    static func loadExportedLRParameters() throws -> ExportedLRParameters {
        guard let exportURL = Bundle.main.url(forResource: "lr_model_export", withExtension: "json") else {
            throw PoseLandmarkerRunnerError.missingClassifierModel
        }
        let data = try Data(contentsOf: exportURL)
        guard let root = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              let names = root["feature_names"] as? [String],
              let preprocessing = root["preprocessing"] as? [String: Any],
              let medians = preprocessing["imputer_statistics"] as? [Double],
              let scaler = preprocessing["standard_scaler"] as? [String: Any],
              let means = scaler["mean"] as? [Double],
              let scales = scaler["scale"] as? [Double],
              let classifier = root["classifier"] as? [String: Any],
              let classes = classifier["classes"] as? [String],
              let coefficients = classifier["coefficients"] as? [[Double]],
              let intercepts = classifier["intercepts"] as? [Double],
              names.count == 22,
              medians.count == names.count,
              means.count == names.count,
              scales.count == names.count,
              coefficients.count == classes.count,
              intercepts.count == classes.count,
              coefficients.allSatisfy({ $0.count == names.count }),
              scales.allSatisfy({ $0.isFinite && $0 != 0 }) else {
            throw PoseLandmarkerRunnerError.missingClassifierModel
        }
        return ExportedLRParameters(
            featureNames: names,
            classes: classes,
            medians: medians,
            means: means,
            scales: scales,
            coefficients: coefficients,
            intercepts: intercepts
        )
    }

    static func makePose(_ result: PoseLandmarkerResult, frameIndex: Int, timestamp: Double) -> Pose {
        let imagePoints = result.landmarks.first ?? []
        let worldPoints = result.worldLandmarks.first ?? []
        let image = imagePoints.enumerated().map { index, point in
            CurlCore.Landmark(
                id: index,
                name: index < landmarkNames.count ? landmarkNames[index] : "LANDMARK_\(index)",
                x: Double(point.x),
                y: Double(point.y),
                z: Double(point.z),
                visibility: point.visibility?.doubleValue ?? 1
            )
        }
        let world = worldPoints.enumerated().map { index, point in
            CurlCore.Landmark(
                id: index,
                name: index < landmarkNames.count ? landmarkNames[index] : "LANDMARK_\(index)",
                x: Double(point.x),
                y: Double(point.y),
                z: Double(point.z),
                visibility: point.visibility?.doubleValue ?? 1
            )
        }
        return Pose(
            frameIndex: frameIndex,
            timestampSec: timestamp,
            hasPose: !image.isEmpty,
            imageLandmarks: image,
            worldLandmarks: world
        )
    }
}
