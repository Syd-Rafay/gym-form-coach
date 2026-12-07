import AVFoundation
import CurlCoachKit
import CurlCore
import Foundation
import MediaPipeTasksVision
import SwiftUI

final class WorkoutCapture: NSObject, ObservableObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    @Published private(set) var status = "Preparing camera…"
    @Published private(set) var summary = ""
    @Published private(set) var repCount = 0
    @Published private(set) var isRunning = false
    @Published private(set) var isPreparing = true
    @Published private(set) var activeModelChoice: CurlModelChoice = CurlCoachSettingsStore.currentSelectedModel()

    let session = AVCaptureSession()

    private let sessionQueue = DispatchQueue(label: "curlcoach.camera.session")
    private let frameQueue = DispatchQueue(label: "curlcoach.camera.frames")
    private let processingQueue = DispatchQueue(label: "curlcoach.pipeline")
    private var videoOutput = AVCaptureVideoDataOutput()
    private var landmarker: PoseLandmarker?
    private var pipelineModel: CurlLogisticRegression?
    private var activeModelParams: ExportedLRParameters?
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
            let selectedChoice = CurlCoachSettingsStore.currentSelectedModel()
            let reloadedParams = try? PoseLandmarkerFactory.loadExportedLRParameters(for: selectedChoice)
            self.activeModelParams = reloadedParams
            self.session.startRunning()
            DispatchQueue.main.async {
                self.activeModelChoice = selectedChoice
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
            guard let model = self.pipelineModel,
                  let params = self.activeModelParams ?? (try? PoseLandmarkerFactory.loadExportedLRParameters(for: CurlCoachSettingsStore.currentSelectedModel())) else {
                DispatchQueue.main.async { self.status = "Classifier model is not loaded." }
                return
            }
            let choice = self.activeModelChoice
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
                    let lines = try predictionFeatures.map { feature in
                        let pred = try params.predict(feature.formattedRow)
                        let topProb = pred.probabilities.max() ?? 0
                        let unsureTag = topProb < ExportedLRParameters.unsureProbabilityThreshold ? " [Unsure]" : ""
                        return "Rep \(feature.formattedRow["rep_number"] ?? "?") (\(feature.formattedRow["arm"] ?? "?")): \(pred.predictedClass)\(unsureTag)"
                    }
                    let header = "Model: \(choice.displayName)"
                    DispatchQueue.main.async {
                        self.summary = lines.isEmpty
                            ? "\(header)\nNo complete repetitions detected."
                            : "\(header)\n" + lines.joined(separator: "\n")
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
        landmarker = try PoseLandmarkerFactory.makeLandmarker()
        pipelineModel = try PoseLandmarkerFactory.loadClassifierModel()
        let selectedChoice = CurlCoachSettingsStore.currentSelectedModel()
        activeModelParams = try PoseLandmarkerFactory.loadExportedLRParameters(for: selectedChoice)
    }

    func refreshModelSelection(_ choice: CurlModelChoice) {
        sessionQueue.async { [weak self] in
            guard let self else { return }
            let loaded = try? PoseLandmarkerFactory.loadExportedLRParameters(for: choice)
            DispatchQueue.main.async {
                self.activeModelChoice = choice
                if let loaded {
                    self.activeModelParams = loaded
                }
            }
        }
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
            let result = try landmarker.detect(videoFrame: image, timestampInMilliseconds: milliseconds)
            let pose = PoseLandmarkerFactory.makePose(result, frameIndex: frameIndex, timestamp: Double(milliseconds) / 1000)
            poses.append(pose)
            let events = tracker.update(pose)
            if !events.isEmpty {
                DispatchQueue.main.async { self.repCount += events.count }
            }
        } catch {
            DispatchQueue.main.async { self.status = "Pose inference failed: \(error.localizedDescription)" }
        }
    }

    enum CaptureError: LocalizedError {
        case cameraUnavailable
        case cannotAddCamera
        case cannotAddCameraOutput

        var errorDescription: String? {
            switch self {
            case .cameraUnavailable: return "No rear camera is available."
            case .cannotAddCamera: return "Could not configure camera input."
            case .cannotAddCameraOutput: return "Could not configure camera frame output."
            }
        }
    }
}
