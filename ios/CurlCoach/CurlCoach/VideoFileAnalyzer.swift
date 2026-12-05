import AVFoundation
import CoreImage
import CoreMedia
import CoreVideo
import CurlCore
import Foundation
import MediaPipeTasksVision
import UIKit

struct DiagnosticLandmarkPoint: Identifiable, Codable {
    let id: Int
    let label: String
    let x: Double
    let y: Double
    let visibility: Double
}

struct DiagnosticFeatureValue: Identifiable, Codable {
    var id: String { name }
    let name: String
    let value: String
    let trainingMean: Double
    let trainingScale: Double
}

struct VideoRepItem: Identifiable, Codable {
    let id: String
    let repNumber: String
    let arm: String
    let predictedClass: String
    let confidencePercent: Int
    let startTimeSec: String
    let endTimeSec: String
    let features: [DiagnosticFeatureValue]
}

struct VideoRejectedRepItem: Identifiable, Codable {
    let id: String
    let repNumber: String
    let arm: String
    let discardReason: String
    let startTimeSec: String
    let endTimeSec: String
}

struct VideoClassCount: Identifiable, Codable {
    let id: String
    let label: String
    let count: Int
}

struct VideoAnalysisReport {
    let fileName: String
    let measuredFps: Double
    let pixelSize: CGSize
    let frameCount: Int
    let analysisSeconds: Double
    let reps: [VideoRepItem]
    let rejectedReps: [VideoRejectedRepItem]
    let classCounts: [VideoClassCount]
    let lowFpsWarning: String?
    let firstFrameAnnotated: UIImage?
    let firstFrameLandmarks: [DiagnosticLandmarkPoint]
    let orientationLabel: String
}

final class VideoFileAnalyzer: ObservableObject {
    @Published private(set) var isAnalyzing = false
    @Published private(set) var progress: Double = 0
    @Published private(set) var status = "Choose a video from Photos or Files."
    @Published private(set) var report: VideoAnalysisReport?

    private let processingQueue = DispatchQueue(label: "curlcoach.videofile")
    private let stateLock = NSLock()
    private var cancelled = false
    private weak var currentReader: AVAssetReader?

    func analyze(temporaryFileURL: URL, displayName: String) {
        stateLock.lock()
        cancelled = false
        stateLock.unlock()

        DispatchQueue.main.async {
            self.isAnalyzing = true
            self.progress = 0
            self.report = nil
            self.status = "Loading video \(displayName)…"
        }

        processingQueue.async { [weak self] in
            guard let self else {
                try? FileManager.default.removeItem(at: temporaryFileURL)
                return
            }
            defer {
                try? FileManager.default.removeItem(at: temporaryFileURL)
                self.setReader(nil)
            }

            let wallStart = CFAbsoluteTimeGetCurrent()
            do {
                let landmarker = try PoseLandmarkerFactory.makeLandmarker()
                let model = try PoseLandmarkerFactory.loadClassifierModel()
                let scalerMetadata = try PoseLandmarkerFactory.loadScalerMetadata()
                let asset = AVURLAsset(url: temporaryFileURL)
                let videoTrack = try self.loadFirstVideoTrack(from: asset)
                let durationSeconds = max(0, CMTimeGetSeconds(asset.duration))
                let transform = videoTrack.preferredTransform
                let orientation = Self.imageOrientation(for: transform)
                let transformed = videoTrack.naturalSize.applying(transform)
                let rotatedSize = CGSize(
                    width: abs(transformed.width).rounded(),
                    height: abs(transformed.height).rounded()
                )

                let reader = try AVAssetReader(asset: asset)
                let outputSettings: [String: Any] = [
                    kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
                ]
                let output = AVAssetReaderTrackOutput(track: videoTrack, outputSettings: outputSettings)
                output.alwaysCopiesSampleData = false
                guard reader.canAdd(output) else { throw VideoError.cannotConfigureReader }
                reader.add(output)
                self.setReader(reader)

                guard reader.startReading() else {
                    throw reader.error ?? VideoError.readFailed
                }

                var poses: [Pose] = []
                var timestampsSec: [Double] = []
                var firstTimestamp: CMTime?
                var lastTimestampMilliseconds = -1
                var frameIndex = 0
                var loopError: Error?
                var firstFrameAnnotated: UIImage?
                var firstFrameLandmarks: [DiagnosticLandmarkPoint] = []
                let ciContext = CIContext()

                DispatchQueue.main.async {
                    self.status = "Processing frames…"
                }

                while !self.isCancelled() {
                    var reachedEnd = false
                    autoreleasepool {
                        guard let sampleBuffer = output.copyNextSampleBuffer() else {
                            reachedEnd = true
                            return
                        }
                        guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
                        let pts = CMSampleBufferGetPresentationTimeStamp(sampleBuffer)
                        if firstTimestamp == nil { firstTimestamp = pts }
                        let elapsed = CMTimeSubtract(pts, firstTimestamp ?? pts)
                        let seconds = CMTimeGetSeconds(elapsed)
                        guard seconds.isFinite, seconds >= 0 else { return }

                        let milliseconds = max(lastTimestampMilliseconds + 1, Int(seconds * 1000))
                        lastTimestampMilliseconds = milliseconds
                        frameIndex += 1
                        timestampsSec.append(seconds)

                        do {
                            let image = try MPImage(pixelBuffer: pixelBuffer, orientation: orientation)
                            let result = try landmarker.detect(
                                videoFrame: image,
                                timestampInMilliseconds: milliseconds
                            )
                            let pose = PoseLandmarkerFactory.makePose(
                                result,
                                frameIndex: frameIndex,
                                timestamp: Double(milliseconds) / 1000
                            )
                            poses.append(pose)
                            if frameIndex == 1 {
                                let (annotated, points) = Self.renderFirstFrameDiagnostics(
                                    pixelBuffer: pixelBuffer,
                                    orientation: orientation,
                                    result: result,
                                    ciContext: ciContext
                                )
                                firstFrameAnnotated = annotated
                                firstFrameLandmarks = points
                            }
                        } catch {
                            loopError = error
                            reachedEnd = true
                        }

                        if frameIndex % 10 == 0 {
                            let fraction = durationSeconds > 0 ? min(0.95, seconds / durationSeconds) : 0
                            let currentFrame = frameIndex
                            DispatchQueue.main.async {
                                self.progress = fraction
                                self.status = "Processed \(currentFrame) frames…"
                            }
                        }
                    }
                    if reachedEnd { break }
                }

                if let loopError { throw loopError }
                if self.isCancelled() || reader.status == .cancelled {
                    DispatchQueue.main.async {
                        self.isAnalyzing = false
                        self.status = "Cancelled"
                    }
                    return
                }
                if reader.status == .failed {
                    throw reader.error ?? VideoError.readFailed
                }

                DispatchQueue.main.async {
                    self.progress = 0.97
                    self.status = "Running CurlCore analysis on \(frameIndex) frames…"
                }

                let result = try CurlPipeline.run(
                    CurlPipelineInput(
                        poses: poses,
                        frameMetadata: [
                            "exercise": "bicep_curl",
                            "session_id": UUID().uuidString,
                            "arm_variation": "supinated",
                        ],
                        sourceVideo: displayName
                    ),
                    model: model
                )

                let measuredFps = Self.measureFPS(from: timestampsSec)
                let analysisSeconds = CFAbsoluteTimeGetCurrent() - wallStart
                let builtReport = Self.buildReport(
                    fileName: displayName,
                    measuredFps: measuredFps,
                    pixelSize: rotatedSize,
                    frameCount: frameIndex,
                    analysisSeconds: analysisSeconds,
                    result: result,
                    scalerMetadata: scalerMetadata,
                    firstFrameAnnotated: firstFrameAnnotated,
                    firstFrameLandmarks: firstFrameLandmarks,
                    orientationLabel: Self.orientationName(orientation)
                )

                DispatchQueue.main.async {
                    self.progress = 1.0
                    self.isAnalyzing = false
                    self.report = builtReport
                    self.status = "Done — \(builtReport.reps.count) scored rep(s)"
                }
            } catch {
                DispatchQueue.main.async {
                    self.isAnalyzing = false
                    self.status = "Analysis failed: \(error.localizedDescription)"
                }
            }
        }
    }

    func cancel() {
        stateLock.lock()
        cancelled = true
        let reader = currentReader
        stateLock.unlock()
        reader?.cancelReading()
    }

    func reportError(_ message: String) {
        DispatchQueue.main.async {
            self.isAnalyzing = false
            self.status = message
        }
    }

    private func isCancelled() -> Bool {
        stateLock.lock()
        defer { stateLock.unlock() }
        return cancelled
    }

    private func setReader(_ reader: AVAssetReader?) {
        stateLock.lock()
        currentReader = reader
        stateLock.unlock()
    }

    private func loadFirstVideoTrack(from asset: AVURLAsset) throws -> AVAssetTrack {
        let semaphore = DispatchSemaphore(value: 0)
        var loadedTrack: AVAssetTrack?
        var loadError: Error?
        asset.loadTracks(withMediaType: .video) { tracks, error in
            loadedTrack = tracks?.first
            loadError = error
            semaphore.signal()
        }
        semaphore.wait()
        if let loadError { throw loadError }
        guard let loadedTrack else { throw VideoError.noVideoTrack }
        return loadedTrack
    }

    static func imageOrientation(for transform: CGAffineTransform) -> UIImage.Orientation {
        let angle = atan2(transform.b, transform.a)
        let isMirrored = (transform.a * transform.d - transform.b * transform.c) < 0
        if abs(angle) < .pi / 4 {
            return isMirrored ? .upMirrored : .up
        } else if angle >= .pi / 4 && angle <= 3 * .pi / 4 {
            return isMirrored ? .rightMirrored : .right
        } else if angle <= -.pi / 4 && angle >= -3 * .pi / 4 {
            return isMirrored ? .leftMirrored : .left
        } else {
            return isMirrored ? .downMirrored : .down
        }
    }

    static func measureFPS(from timestamps: [Double]) -> Double {
        let deltas = zip(timestamps, timestamps.dropFirst())
            .map { $1 - $0 }
            .filter { $0 > 0.001 }
        guard !deltas.isEmpty else { return 0 }
        let sorted = deltas.sorted()
        let mid = sorted.count / 2
        let median = sorted.count.isMultiple(of: 2)
            ? (sorted[mid - 1] + sorted[mid]) / 2
            : sorted[mid]
        guard median > 0 else { return 0 }
        return 1.0 / median
    }

    private static func buildReport(
        fileName: String,
        measuredFps: Double,
        pixelSize: CGSize,
        frameCount: Int,
        analysisSeconds: Double,
        result: CurlPipelineResult,
        scalerMetadata: [(name: String, mean: Double, scale: Double)],
        firstFrameAnnotated: UIImage?,
        firstFrameLandmarks: [DiagnosticLandmarkPoint],
        orientationLabel: String
    ) -> VideoAnalysisReport {
        let keptFeatures = result.features.filter {
            ($0.formattedRow["discard_reason"] ?? "").uppercased() != "ABORTED_RETURNED_TO_REST"
        }
        let reps: [VideoRepItem] = zip(keptFeatures, result.predictions).enumerated().map { index, pair in
            let (feature, prediction) = pair
            let repNumber = feature.formattedRow["rep_number"] ?? String(index + 1)
            let arm = feature.formattedRow["arm"] ?? "?"
            let confidence = Int(((prediction.probabilities.max() ?? 0) * 100).rounded())
            let featureItems = scalerMetadata.map { item in
                let formattedVal: String
                if item.name == "arm" {
                    formattedVal = feature.formattedRow["arm"] ?? "?"
                } else if let fp = feature.fullPrecisionFeatures[item.name] ?? nil {
                    formattedVal = String(format: "%.4f", locale: Locale(identifier: "en_US_POSIX"), fp)
                } else {
                    formattedVal = feature.formattedRow[item.name] ?? ""
                }
                return DiagnosticFeatureValue(
                    name: item.name,
                    value: formattedVal,
                    trainingMean: item.mean,
                    trainingScale: item.scale
                )
            }
            return VideoRepItem(
                id: "\(index)-\(repNumber)-\(arm)",
                repNumber: repNumber,
                arm: arm,
                predictedClass: prediction.predictedClass,
                confidencePercent: confidence,
                startTimeSec: feature.formattedRow["start_time_sec"] ?? "?",
                endTimeSec: feature.formattedRow["end_time_sec"] ?? "?",
                features: featureItems
            )
        }

        let rejectedReps: [VideoRejectedRepItem] = result.boundaries.enumerated().compactMap { index, row in
            let reason = (row["discard_reason"] ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            guard !reason.isEmpty else { return nil }
            return VideoRejectedRepItem(
                id: "rej-\(index)-\(row["rep_number"] ?? "")-\(row["arm"] ?? "")",
                repNumber: row["rep_number"] ?? "?",
                arm: row["arm"] ?? "?",
                discardReason: reason,
                startTimeSec: row["start_time_sec"] ?? "?",
                endTimeSec: row["end_time_sec"] ?? "?"
            )
        }

        var counts: [String: Int] = [:]
        for prediction in result.predictions {
            counts[prediction.predictedClass, default: 0] += 1
        }
        let orderedLabels = ["good", "elbow", "hip_swing", "spine_shoulder"]
        let extraLabels = counts.keys.filter { !orderedLabels.contains($0) }.sorted()
        let classCounts = (orderedLabels + extraLabels).map { label in
            VideoClassCount(id: label, label: label, count: counts[label, default: 0])
        }

        let warning: String?
        if measuredFps > 0 && measuredFps < 50 {
            let roundedFps = Int(measuredFps.rounded())
            warning = "This clip is about \(roundedFps) fps. The model was trained on about 59 fps clips, so results may be unreliable."
        } else {
            warning = nil
        }

        return VideoAnalysisReport(
            fileName: fileName,
            measuredFps: measuredFps,
            pixelSize: pixelSize,
            frameCount: frameCount,
            analysisSeconds: analysisSeconds,
            reps: reps,
            rejectedReps: rejectedReps,
            classCounts: classCounts,
            lowFpsWarning: warning,
            firstFrameAnnotated: firstFrameAnnotated,
            firstFrameLandmarks: firstFrameLandmarks,
            orientationLabel: orientationLabel
        )
    }

    private static func orientationName(_ orientation: UIImage.Orientation) -> String {
        switch orientation {
        case .up: return "up"
        case .down: return "down"
        case .left: return "left"
        case .right: return "right"
        case .upMirrored: return "upMirrored"
        case .downMirrored: return "downMirrored"
        case .leftMirrored: return "leftMirrored"
        case .rightMirrored: return "rightMirrored"
        @unknown default: return "unknown"
        }
    }

    private static func renderFirstFrameDiagnostics(
        pixelBuffer: CVPixelBuffer,
        orientation: UIImage.Orientation,
        result: PoseLandmarkerResult,
        ciContext: CIContext
    ) -> (UIImage?, [DiagnosticLandmarkPoint]) {
        let targets: [(id: Int, label: String, isLeft: Bool)] = [
            (11, "L Sh", true),
            (12, "R Sh", false),
            (13, "L Elb", true),
            (14, "R Elb", false),
            (15, "L Wr", true),
            (16, "R Wr", false),
            (23, "L Hip", true),
            (24, "R Hip", false),
        ]
        let landmarks = result.landmarks.first ?? []
        let points: [DiagnosticLandmarkPoint] = targets.compactMap { target in
            guard target.id < landmarks.count else { return nil }
            let lm = landmarks[target.id]
            return DiagnosticLandmarkPoint(
                id: target.id,
                label: target.label,
                x: Double(lm.x),
                y: Double(lm.y),
                visibility: lm.visibility?.doubleValue ?? 1.0
            )
        }

        let ciImage = CIImage(cvPixelBuffer: pixelBuffer)
        guard let cgImage = ciContext.createCGImage(ciImage, from: ciImage.extent) else {
            return (nil, points)
        }
        let upright = UIImage(cgImage: cgImage, scale: 1.0, orientation: orientation)
        let size = upright.size
        guard size.width > 0, size.height > 0 else { return (upright, points) }

        let format = UIGraphicsImageRendererFormat.default()
        format.scale = 1.0
        let renderer = UIGraphicsImageRenderer(size: size, format: format)
        let annotated = renderer.image { context in
            upright.draw(in: CGRect(origin: .zero, size: size))
            let cg = context.cgContext
            let radius = max(6.0, min(size.width, size.height) * 0.012)
            let fontSize = max(16.0, min(size.width, size.height) * 0.025)
            let attrs: [NSAttributedString.Key: Any] = [
                .font: UIFont.boldSystemFont(ofSize: fontSize),
                .foregroundColor: UIColor.white,
                .backgroundColor: UIColor.black.withAlphaComponent(0.75),
            ]
            for target in targets {
                guard target.id < landmarks.count else { continue }
                let lm = landmarks[target.id]
                let px = CGFloat(lm.x) * size.width
                let py = CGFloat(lm.y) * size.height
                let color = target.isLeft ? UIColor.systemCyan : UIColor.systemOrange
                cg.setFillColor(color.cgColor)
                cg.fillEllipse(in: CGRect(x: px - radius, y: py - radius, width: radius * 2, height: radius * 2))
                (target.label as NSString).draw(
                    at: CGPoint(x: px + radius + 4, y: py - fontSize * 0.6),
                    withAttributes: attrs
                )
            }
        }
        return (annotated, points)
    }

    static func exportDiagnosticsFile(for report: VideoAnalysisReport) throws -> URL {
        struct ExportPayload: Codable {
            let fileName: String
            let orientation: String
            let measuredFps: Double
            let width: Int
            let height: Int
            let frameCount: Int
            let analysisSeconds: Double
            let classCounts: [VideoClassCount]
            let firstFrameLandmarks: [DiagnosticLandmarkPoint]
            let reps: [VideoRepItem]
            let rejectedReps: [VideoRejectedRepItem]
        }
        let payload = ExportPayload(
            fileName: report.fileName,
            orientation: report.orientationLabel,
            measuredFps: report.measuredFps,
            width: Int(report.pixelSize.width),
            height: Int(report.pixelSize.height),
            frameCount: report.frameCount,
            analysisSeconds: report.analysisSeconds,
            classCounts: report.classCounts,
            firstFrameLandmarks: report.firstFrameLandmarks,
            reps: report.reps,
            rejectedReps: report.rejectedReps
        )
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let data = try encoder.encode(payload)
        let fileURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("curlcoach_diagnostics_\(Int(Date().timeIntervalSince1970)).json")
        try data.write(to: fileURL, options: .atomic)
        return fileURL
    }

    enum VideoError: LocalizedError {
        case noVideoTrack
        case cannotConfigureReader
        case readFailed

        var errorDescription: String? {
            switch self {
            case .noVideoTrack: return "Selected file has no video track."
            case .cannotConfigureReader: return "Could not configure video reader output."
            case .readFailed: return "Failed while decoding video frames."
            }
        }
    }
}
