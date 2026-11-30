import AVFoundation
import CurlCore
import Foundation
import MediaPipeTasksVision
import SwiftUI

private let landmarkNames = [
    "NOSE", "LEFT_EYE_INNER", "LEFT_EYE", "LEFT_EYE_OUTER", "RIGHT_EYE_INNER",
    "RIGHT_EYE", "RIGHT_EYE_OUTER", "LEFT_EAR", "RIGHT_EAR", "MOUTH_LEFT",
    "MOUTH_RIGHT", "LEFT_SHOULDER", "RIGHT_SHOULDER", "LEFT_ELBOW", "RIGHT_ELBOW",
    "LEFT_WRIST", "RIGHT_WRIST", "LEFT_PINKY", "RIGHT_PINKY", "LEFT_INDEX",
    "RIGHT_INDEX", "LEFT_THUMB", "RIGHT_THUMB", "LEFT_HIP", "RIGHT_HIP",
    "LEFT_KNEE", "RIGHT_KNEE", "LEFT_ANKLE", "RIGHT_ANKLE", "LEFT_HEEL",
    "RIGHT_HEEL", "LEFT_FOOT_INDEX", "RIGHT_FOOT_INDEX",
]

final class WorkoutCapture: NSObject, ObservableObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    @Published private(set) var status = "Preparing camera…"
    @Published private(set) var summary = ""
    @Published private(set) var repCount = 0
    @Published private(set) var isRunning = false
    @Published private(set) var isPreparing = true

    let session = AVCaptureSession()

    private let sessionQueue = DispatchQueue(label: "curlcoach.camera.session")
    private let frameQueue = DispatchQueue(label: "curlcoach.camera.frames")
    private let processingQueue = DispatchQueue(label: "curlcoach.pipeline")
    private var videoOutput = AVCaptureVideoDataOutput()
    private var landmarker: PoseLandmarker?
    private var pipelineModel: CurlLogisticRegression?
    private var poses: [Pose] = []
    private var tracker = RepTracker()
    private var frameIndex = 0
    private var firstTimestamp: CMTime?
    private var lastTimestampMilliseconds = -1

    func prepare() {
        sessionQueue.async { [weak self] in
            guard let self else { return }
            do {
                try self.configureLandmarker()
                try self.configureCamera()
                DispatchQueue.main.async {
                    self.isPreparing = false
                    self.status = "Ready"
                }
            } catch {
                DispatchQueue.main.async {
                    self.isPreparing = false
                    self.status = error.localizedDescription
                }
            }
        }
    }

    func start() {
        sessionQueue.async { [weak self] in
            guard let self else { return }
            guard self.landmarker != nil, self.pipelineModel != nil else {
                DispatchQueue.main.async { self.status = "Model or camera is unavailable." }
                return
            }
            guard AVCaptureDevice.authorizationStatus(for: .video) == .authorized else {
                AVCaptureDevice.requestAccess(for: .video) { granted in
                    DispatchQueue.main.async {
                        self.status = granted ? "Camera permission granted; tap Start again." : "Camera permission denied."
                    }
                }
                return
            }
            self.poses.removeAll(keepingCapacity: true)
            self.tracker = RepTracker()
            self.frameIndex = 0
            self.firstTimestamp = nil
            self.lastTimestampMilliseconds = -1
            self.session.startRunning()
            DispatchQueue.main.async {
                self.repCount = 0
                self.summary = ""
                self.isRunning = true
                self.status = "Capturing on device"
            }
        }
    }

    func stop() {
        sessionQueue.async { [weak self] in
            guard let self else { return }
            self.session.stopRunning()
            let capturedPoses = self.frameQueue.sync { self.poses }
            guard let model = self.pipelineModel else {
                DispatchQueue.main.async { self.status = "Classifier model is not loaded." }
                return
            }
            DispatchQueue.main.async {
                self.isRunning = false
                self.status = "Analyzing \(capturedPoses.count) captured frames…"
            }
            self.processingQueue.async {
                do {
                    let result = try CurlPipeline.run(
                        CurlPipelineInput(
                            poses: capturedPoses,
                            frameMetadata: [
                                "exercise": "bicep_curl",
                                "session_id": UUID().uuidString,
                                "arm_variation": "supinated",
                            ],
                            sourceVideo: "live_capture.mov"
                        ),
                        model: model
                    )
                    let predictionFeatures = result.features.filter {
                        ($0.formattedRow["discard_reason"] ?? "").uppercased() != "ABORTED_RETURNED_TO_REST"
                    }
                    let lines = zip(predictionFeatures, result.predictions).map { feature, prediction in
                        return "Rep \(feature.formattedRow["rep_number"] ?? "?") (\(feature.formattedRow["arm"] ?? "?")): \(prediction.predictedClass)"
                    }
                    DispatchQueue.main.async {
                        self.summary = lines.isEmpty ? "No complete repetitions detected." : lines.joined(separator: "\n")
                        self.repCount = result.boundaries.count
                        self.status = "Done — \(result.boundaries.count) rep rows"
                    }
                } catch {
                    DispatchQueue.main.async { self.status = "Analysis failed: \(error.localizedDescription)" }
                }
            }
        }
    }

    private func configureLandmarker() throws {
        guard let modelURL = Bundle.main.url(forResource: "pose_landmarker_heavy", withExtension: "task") else {
            throw CaptureError.missingPoseModel
        }
        let exportURL = Bundle.main.url(forResource: "lr_model_export", withExtension: "json")
        guard let exportURL else { throw CaptureError.missingClassifierModel }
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
        landmarker = try PoseLandmarker(options: options)
        pipelineModel = try CurlLogisticRegression(modelJSON: Data(contentsOf: exportURL))
    }

    private func configureCamera() throws {
        session.beginConfiguration()
        defer { session.commitConfiguration() }
        session.sessionPreset = .hd1280x720

        guard let camera = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back) else {
            throw CaptureError.cameraUnavailable
        }
        let input = try AVCaptureDeviceInput(device: camera)
        guard session.canAddInput(input) else { throw CaptureError.cannotAddCamera }
        session.addInput(input)

        videoOutput.videoSettings = [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
        ]
        videoOutput.alwaysDiscardsLateVideoFrames = true
        videoOutput.setSampleBufferDelegate(self, queue: frameQueue)
        guard session.canAddOutput(videoOutput) else { throw CaptureError.cannotAddCameraOutput }
        session.addOutput(videoOutput)
    }

    func captureOutput(
        _ output: AVCaptureOutput,
        didOutput sampleBuffer: CMSampleBuffer,
        from connection: AVCaptureConnection
    ) {
        guard let landmarker, let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        let sourceTime = CMSampleBufferGetPresentationTimeStamp(sampleBuffer)
        if firstTimestamp == nil { firstTimestamp = sourceTime }
        let elapsed = CMTimeSubtract(sourceTime, firstTimestamp ?? sourceTime)
        let seconds = CMTimeGetSeconds(elapsed)
        guard seconds.isFinite, seconds >= 0 else { return }
        let milliseconds = max(lastTimestampMilliseconds + 1, Int(seconds * 1000))
        lastTimestampMilliseconds = milliseconds
        frameIndex += 1

        do {
            let image = try MPImage(pixelBuffer: pixelBuffer, orientation: .right)
            guard let result = try landmarker.detect(videoFrame: image, timestampInMilliseconds: milliseconds) else {
                return
            }
            let pose = makePose(result, frameIndex: frameIndex, timestamp: Double(milliseconds) / 1000)
            poses.append(pose)
            let events = tracker.update(pose)
            if !events.isEmpty {
                DispatchQueue.main.async { self.repCount += events.count }
            }
        } catch {
            DispatchQueue.main.async { self.status = "Pose inference failed: \(error.localizedDescription)" }
        }
    }

    private func makePose(_ result: PoseLandmarkerResult, frameIndex: Int, timestamp: Double) -> Pose {
        let imagePoints = result.landmarks.first ?? []
        let worldPoints = result.worldLandmarks.first ?? []
        let image = imagePoints.enumerated().map { index, point in
            Landmark(
                id: index,
                name: index < landmarkNames.count ? landmarkNames[index] : "LANDMARK_\(index)",
                x: Double(point.x),
                y: Double(point.y),
                z: Double(point.z),
                visibility: point.visibility?.doubleValue ?? 1
            )
        }
        let world = worldPoints.enumerated().map { index, point in
            Landmark(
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

    enum CaptureError: LocalizedError {
        case missingPoseModel
        case missingClassifierModel
        case cameraUnavailable
        case cannotAddCamera
        case cannotAddCameraOutput

        var errorDescription: String? {
            switch self {
            case .missingPoseModel: return "Missing pose_landmarker_heavy.task. Add it under Resources."
            case .missingClassifierModel: return "Missing lr_model_export.json in the app bundle."
            case .cameraUnavailable: return "No rear camera is available."
            case .cannotAddCamera: return "Could not configure camera input."
            case .cannotAddCameraOutput: return "Could not configure camera frame output."
            }
        }
    }
}
