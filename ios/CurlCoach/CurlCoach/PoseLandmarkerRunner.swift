import CurlCoachKit
import CurlCore
import Foundation
import MediaPipeTasksVision

enum PoseLandmarkerRunnerError: LocalizedError {
    case missingPoseModel
    case missingClassifierModel(String)

    var errorDescription: String? {
        switch self {
        case .missingPoseModel:
            return "Missing pose_landmarker_heavy.task. Add it under Resources."
        case .missingClassifierModel(let name):
            return "Missing \(name).json in the app bundle."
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
        let resourceName = CurlModelChoice.original.resourceName
        guard let exportURL = Bundle.main.url(forResource: resourceName, withExtension: "json") else {
            throw PoseLandmarkerRunnerError.missingClassifierModel(resourceName)
        }
        return try CurlLogisticRegression(modelJSON: Data(contentsOf: exportURL))
    }

    static func loadScalerMetadata(for choice: CurlModelChoice = .original) throws -> [(name: String, mean: Double, scale: Double)] {
        let params = try loadExportedLRParameters(for: choice)
        return zip(params.featureNames, zip(params.means, params.scales)).map { ($0.0, $0.1.0, $0.1.1) }
    }

    static func loadExportedLRParameters(for choice: CurlModelChoice = .original) throws -> ExportedLRParameters {
        let resourceName = choice.resourceName
        guard let exportURL = Bundle.main.url(forResource: resourceName, withExtension: "json") else {
            throw PoseLandmarkerRunnerError.missingClassifierModel(resourceName)
        }
        let data = try Data(contentsOf: exportURL)
        do {
            return try ExportedLRParameters(
                modelJSON: data,
                fallbackModelID: choice.modelID,
                fallbackDisplayName: choice.displayName
            )
        } catch {
            throw PoseLandmarkerRunnerError.missingClassifierModel(resourceName)
        }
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
