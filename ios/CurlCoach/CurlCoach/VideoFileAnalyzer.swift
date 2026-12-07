import AVFoundation
import CoreImage
import CoreMedia
import CoreVideo
import CurlCoachKit
import CurlCore
import Foundation
import ImageIO
import MediaPipeTasksVision
import UIKit

struct DiagnosticLandmarkPoint: Identifiable, Codable {
    let id: Int
    let label: String
    let x: Double
    let y: Double
    let z: Double
    let visibility: Double
}

struct ExtractionPreviewSnapshot {
    let frameIndex: Int
    let image: UIImage
    let landmarks: [PreviewLandmarkPoint]
    let imageSize: CGSize
}

struct DiagnosticFrameSnapshot: Identifiable {
    var id: Int { frameIndex }
    let frameIndex: Int
    let timestampSec: Double
    let pixelSize: CGSize
    let annotatedImage: UIImage?
    let imageLandmarks: [DiagnosticLandmarkPoint]
    let worldLandmarks: [DiagnosticLandmarkPoint]
    let torsoDevDeg: Double?
    let shoulderTiltDeg: Double?
}

struct DiagnosticFeatureValue: Identifiable, Codable {
    var id: String { name }
    let name: String
    let value: String
    let trainingMean: Double
    let trainingScale: Double
}

struct VideoClassProbability: Identifiable, Codable {
    var id: String { rawClass }
    let rawClass: String
    let label: String
    let probability: Double
    let percent: Int
}

typealias FeatureContributionItem = CurlExplanationItem

struct VideoRepItem: Identifiable, Codable {
    let id: String
    let repNumber: String
    let arm: String
    let predictedClass: String
    let displayClassLabel: String
    let runnerUpClass: String
    let displayRunnerUpLabel: String
    let confidencePercent: Int
    let topProbability: Double
    let isUnsure: Bool
    let classProbabilities: [VideoClassProbability]
    let topReasons: [FeatureContributionItem]
    let probabilityVerificationDiff: Double
    let marginVerificationDiff: Double
    let qualityFlagLabel: String
    let qualityStatus: String
    let qualityFaults: String
    let discardReason: String
    let plainDiscardReason: String
    let isRejected: Bool
    let startTimeSec: String
    let endTimeSec: String
    let features: [DiagnosticFeatureValue]
}

struct VideoRejectedRepItem: Identifiable, Codable {
    let id: String
    let repNumber: String
    let arm: String
    let qualityStatus: String
    let qualityFaults: String
    let discardReason: String
    let plainReason: String
    let startTimeSec: String
    let endTimeSec: String
}

struct VideoClassCount: Identifiable, Codable {
    let id: String
    let label: String
    let count: Int
    let fraction: Double
}

struct AnalysisStageTiming: Codable {
    let decodeSeconds: Double
    let poseSeconds: Double
    let featuresSeconds: Double
    let classifySeconds: Double
    let totalSeconds: Double
    let buildConfiguration: String
}

struct SetDeviationItem: Identifiable, Codable {
    var id: String { feature }
    let feature: String
    let label: String
    let setValue: Double
    let trainingGoodValue: Double
    let direction: String
    let zScore: Double
}

struct BorderlineRepItem: Identifiable, Codable {
    var id: String { "\(rep)-\(arm)" }
    let rep: String
    let arm: String
    let predictedClass: String
    let displayClassLabel: String
    let confidencePercent: Int
}

struct SetFeedbackItem: Codable {
    let verdict: String
    let topDeviations: [SetDeviationItem]
    let borderlineReps: [BorderlineRepItem]
    let rejectedReps: [VideoRejectedRepItem]
    let sessionCaveat: String
    let caveat: String
}

struct VideoAnalysisReport: Identifiable {
    static let csvImportSource = "import"
    static let videoSource = "video"
    static let csvImportBannerText = "Imported from CSV. Not analysed from video."

    let id: UUID
    let analyzedAt: Date
    let fileName: String
    let modelId: String
    let modelName: String
    let source: String
    let csvImportSummary: CSVImportSummary?
    let scopeNote: String
    let measuredFps: Double
    let pixelSize: CGSize
    let sourceSize: CGSize
    let frameCount: Int
    let analysisSeconds: Double
    let timing: AnalysisStageTiming
    let feedback: SetFeedbackItem
    let reps: [VideoRepItem]
    let rejectedReps: [VideoRejectedRepItem]
    let classCounts: [VideoClassCount]
    let lowFpsWarning: String?
    let resolutionWarning: String?
    let warnings: [String]
    let sourceOrientationLabel: String
    let mathVerificationMaxDiff: Double
    let frameDiagnostics: [DiagnosticFrameSnapshot]
}

struct SavedVideoAnalysisRun: Identifiable, Codable {
    let id: UUID
    let analyzedAt: Date
    let fileName: String
    let modelId: String
    let modelName: String
    let source: String
    let csvImportSummary: CSVImportSummary?
    let scopeNote: String
    let measuredFps: Double
    let pixelWidth: Double
    let pixelHeight: Double
    let sourceWidth: Double
    let sourceHeight: Double
    let frameCount: Int
    let analysisSeconds: Double
    let timing: AnalysisStageTiming
    let feedback: SetFeedbackItem
    let reps: [VideoRepItem]
    let rejectedReps: [VideoRejectedRepItem]
    let classCounts: [VideoClassCount]
    let lowFpsWarning: String?
    let resolutionWarning: String?
    let warnings: [String]
    let sourceOrientationLabel: String
    let mathVerificationMaxDiff: Double

    enum CodingKeys: String, CodingKey {
        case id, analyzedAt, fileName, modelId, modelName, source, csvImportSummary, scopeNote, measuredFps
        case pixelWidth, pixelHeight, sourceWidth, sourceHeight, frameCount, analysisSeconds
        case timing, feedback, reps, rejectedReps, classCounts
        case lowFpsWarning, resolutionWarning, warnings, sourceOrientationLabel, mathVerificationMaxDiff
    }

    init(
        id: UUID,
        analyzedAt: Date,
        fileName: String,
        modelId: String,
        modelName: String,
        source: String,
        csvImportSummary: CSVImportSummary?,
        scopeNote: String,
        measuredFps: Double,
        pixelWidth: Double,
        pixelHeight: Double,
        sourceWidth: Double,
        sourceHeight: Double,
        frameCount: Int,
        analysisSeconds: Double,
        timing: AnalysisStageTiming,
        feedback: SetFeedbackItem,
        reps: [VideoRepItem],
        rejectedReps: [VideoRejectedRepItem],
        classCounts: [VideoClassCount],
        lowFpsWarning: String?,
        resolutionWarning: String?,
        warnings: [String],
        sourceOrientationLabel: String,
        mathVerificationMaxDiff: Double
    ) {
        self.id = id
        self.analyzedAt = analyzedAt
        self.fileName = fileName
        self.modelId = modelId
        self.modelName = modelName
        self.source = source
        self.csvImportSummary = csvImportSummary
        self.scopeNote = scopeNote
        self.measuredFps = measuredFps
        self.pixelWidth = pixelWidth
        self.pixelHeight = pixelHeight
        self.sourceWidth = sourceWidth
        self.sourceHeight = sourceHeight
        self.frameCount = frameCount
        self.analysisSeconds = analysisSeconds
        self.timing = timing
        self.feedback = feedback
        self.reps = reps
        self.rejectedReps = rejectedReps
        self.classCounts = classCounts
        self.lowFpsWarning = lowFpsWarning
        self.resolutionWarning = resolutionWarning
        self.warnings = warnings
        self.sourceOrientationLabel = sourceOrientationLabel
        self.mathVerificationMaxDiff = mathVerificationMaxDiff
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        id = try c.decode(UUID.self, forKey: .id)
        analyzedAt = try c.decode(Date.self, forKey: .analyzedAt)
        fileName = try c.decode(String.self, forKey: .fileName)
        modelId = try c.decodeIfPresent(String.self, forKey: .modelId) ?? CurlModelChoice.original.modelID
        modelName = try c.decodeIfPresent(String.self, forKey: .modelName) ?? CurlModelChoice.original.displayName
        source = try c.decodeIfPresent(String.self, forKey: .source) ?? VideoAnalysisReport.videoSource
        csvImportSummary = try c.decodeIfPresent(CSVImportSummary.self, forKey: .csvImportSummary)
        scopeNote = try c.decode(String.self, forKey: .scopeNote)
        measuredFps = try c.decode(Double.self, forKey: .measuredFps)
        pixelWidth = try c.decode(Double.self, forKey: .pixelWidth)
        pixelHeight = try c.decode(Double.self, forKey: .pixelHeight)
        sourceWidth = try c.decode(Double.self, forKey: .sourceWidth)
        sourceHeight = try c.decode(Double.self, forKey: .sourceHeight)
        frameCount = try c.decode(Int.self, forKey: .frameCount)
        analysisSeconds = try c.decode(Double.self, forKey: .analysisSeconds)
        timing = try c.decode(AnalysisStageTiming.self, forKey: .timing)
        feedback = try c.decode(SetFeedbackItem.self, forKey: .feedback)
        reps = try c.decode([VideoRepItem].self, forKey: .reps)
        rejectedReps = try c.decode([VideoRejectedRepItem].self, forKey: .rejectedReps)
        classCounts = try c.decode([VideoClassCount].self, forKey: .classCounts)
        lowFpsWarning = try c.decodeIfPresent(String.self, forKey: .lowFpsWarning)
        resolutionWarning = try c.decodeIfPresent(String.self, forKey: .resolutionWarning)
        warnings = try c.decode([String].self, forKey: .warnings)
        sourceOrientationLabel = try c.decode(String.self, forKey: .sourceOrientationLabel)
        mathVerificationMaxDiff = try c.decode(Double.self, forKey: .mathVerificationMaxDiff)
    }

    func toReport() -> VideoAnalysisReport {
        VideoAnalysisReport(
            id: id,
            analyzedAt: analyzedAt,
            fileName: fileName,
            modelId: modelId,
            modelName: modelName,
            source: source,
            csvImportSummary: csvImportSummary,
            scopeNote: scopeNote,
            measuredFps: measuredFps,
            pixelSize: CGSize(width: pixelWidth, height: pixelHeight),
            sourceSize: CGSize(width: sourceWidth, height: sourceHeight),
            frameCount: frameCount,
            analysisSeconds: analysisSeconds,
            timing: timing,
            feedback: feedback,
            reps: reps,
            rejectedReps: rejectedReps,
            classCounts: classCounts,
            lowFpsWarning: lowFpsWarning,
            resolutionWarning: resolutionWarning,
            warnings: warnings,
            sourceOrientationLabel: sourceOrientationLabel,
            mathVerificationMaxDiff: mathVerificationMaxDiff,
            frameDiagnostics: []
        )
    }
}

extension VideoAnalysisReport {
    func toSavedRun() -> SavedVideoAnalysisRun {
        SavedVideoAnalysisRun(
            id: id,
            analyzedAt: analyzedAt,
            fileName: fileName,
            modelId: modelId,
            modelName: modelName,
            source: source,
            csvImportSummary: csvImportSummary,
            scopeNote: scopeNote,
            measuredFps: measuredFps,
            pixelWidth: Double(pixelSize.width),
            pixelHeight: Double(pixelSize.height),
            sourceWidth: Double(sourceSize.width),
            sourceHeight: Double(sourceSize.height),
            frameCount: frameCount,
            analysisSeconds: analysisSeconds,
            timing: timing,
            feedback: feedback,
            reps: reps,
            rejectedReps: rejectedReps,
            classCounts: classCounts,
            lowFpsWarning: lowFpsWarning,
            resolutionWarning: resolutionWarning,
            warnings: warnings,
            sourceOrientationLabel: sourceOrientationLabel,
            mathVerificationMaxDiff: mathVerificationMaxDiff
        )
    }
}

final class VideoHistoryStore: ObservableObject {
    @Published private(set) var runs: [SavedVideoAnalysisRun] = []
    @Published private(set) var storageError: String?

    private let fileURL: URL

    init() {
        let appSupport = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
            ?? FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first
            ?? FileManager.default.temporaryDirectory
        let dir = appSupport.appendingPathComponent("CurlCoach", isDirectory: true)
        self.fileURL = dir.appendingPathComponent("history_runs.json")
        load()
    }

    func load() {
        do {
            guard FileManager.default.fileExists(atPath: fileURL.path) else {
                runs = []
                return
            }
            let data = try Data(contentsOf: fileURL)
            let decoder = JSONDecoder()
            decoder.dateDecodingStrategy = .iso8601
            runs = try decoder.decode([SavedVideoAnalysisRun].self, from: data)
                .sorted { $0.analyzedAt > $1.analyzedAt }
            storageError = nil
        } catch {
            storageError = "Could not load local history: \(error.localizedDescription)"
        }
    }

    func save(report: VideoAnalysisReport) {
        let entry = report.toSavedRun()
        runs.removeAll { $0.id == entry.id }
        runs.insert(entry, at: 0)
        persist()
    }

    func delete(id: UUID) {
        runs.removeAll { $0.id == id }
        persist()
    }

    func clearAll() {
        runs.removeAll()
        persist()
    }

    private func persist() {
        do {
            let dir = fileURL.deletingLastPathComponent()
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            let encoder = JSONEncoder()
            encoder.dateEncodingStrategy = .iso8601
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            let data = try encoder.encode(runs)
            try data.write(to: fileURL, options: .atomic)
            storageError = nil
        } catch {
            storageError = "Could not save local history: \(error.localizedDescription)"
        }
    }
}

final class VideoFileAnalyzer: ObservableObject {
    /// Named threshold matching laptop `src/inference/feedback.py:178` (< 0.60 borderline cutoff).
    /// Not tuned on any video; no calibration or accuracy claim implied.
    static let unsureProbabilityThreshold: Double = ExportedLRParameters.unsureProbabilityThreshold

    #if DEBUG
    static let buildConfigurationName = "Debug"
    #else
    static let buildConfigurationName = "Release"
    #endif

    static let evaluationScopeNote = "unweighted, supinated grip, face-on camera, review mode"
    static let feedbackSessionCaveat = "Training good reps come from one recording session, so differences can reflect that session as well as form."
    static let feedbackCaveat = "This shows how this set differs from the training data. It does not prove what caused it. Built for unweighted, face-on curls."

    /// Reference stats from read-only `models/curl_good_reference.json` (200 training good reps).
    private static let goodReferenceStats: [(feature: String, mean: Double, std: Double)] = [
        ("min_elbow_angle", 73.09135, 8.702019),
        ("max_elbow_angle", 150.56275, 10.318545),
        ("rom_elbow_angle", 77.47085, 5.751413),
        ("mean_elbow_angle", 95.7031, 10.654852),
        ("std_elbow_angle", 24.30155, 2.326188),
        ("max_upper_arm_dev", 19.19235, 1.943243),
        ("mean_upper_arm_dev", 14.0081, 2.306862),
        ("std_upper_arm_dev", 2.54105, 0.936289),
        ("max_wrist_lateral_dev", 0.04775, 0.012895),
        ("mean_wrist_lateral_dev", 0.02265, 0.011582),
        ("max_torso_dev", 14.28215, 0.248408),
        ("mean_torso_dev", 13.60215, 0.299722),
        ("std_torso_dev", 0.4127, 0.24149),
        ("max_shoulder_tilt", 1.53085, 0.344631),
        ("mean_shoulder_tilt", 0.67205, 0.208296),
        ("min_contra_elbow_angle", 73.09135, 8.702019),
        ("max_contra_elbow_angle", 152.6536, 17.807872),
        ("mean_contra_elbow_angle", 97.14405, 4.534471),
        ("max_contra_upper_arm_dev", 19.1771, 1.933985),
        ("duration_sec", 2.108985, 0.280806),
        ("rep_frames_count", 127.29, 16.815759),
    ]

    @Published private(set) var isAnalyzing = false
    @Published private(set) var progress: Double = 0
    @Published private(set) var elapsedSeconds: Double = 0
    @Published private(set) var extractionPreview: ExtractionPreviewSnapshot?
    @Published private(set) var status = "Choose a video from Photos or Files."
    @Published private(set) var report: VideoAnalysisReport?

    private let processingQueue = DispatchQueue(label: "curlcoach.videofile")
    private let stateLock = NSLock()
    private var cancelled = false
    private weak var currentReader: AVAssetReader?

    func importCSV(
        temporaryFileURL: URL,
        displayName: String,
        modelChoice: CurlModelChoice = CurlCoachSettingsStore.currentSelectedModel(),
        onComplete: ((VideoAnalysisReport) -> Void)? = nil
    ) {
        stateLock.lock()
        cancelled = false
        stateLock.unlock()

        DispatchQueue.main.async {
            self.isAnalyzing = true
            self.progress = 0
            self.elapsedSeconds = 0
            self.extractionPreview = nil
            self.report = nil
            self.status = "Importing CSV \(displayName)…"
        }

        processingQueue.async { [weak self] in
            guard let self else {
                try? FileManager.default.removeItem(at: temporaryFileURL)
                return
            }
            defer {
                try? FileManager.default.removeItem(at: temporaryFileURL)
            }

            let wallStart = CFAbsoluteTimeGetCurrent()
            do {
                let csvData = try Data(contentsOf: temporaryFileURL)
                guard let csvText = String(data: csvData, encoding: .utf8)
                    ?? String(data: csvData, encoding: .ascii) else {
                    throw CSVImportError.emptyFile
                }

                let parseResult = try ImportedCSVParser.parse(csvText: csvText)
                let lrParams = try PoseLandmarkerFactory.loadExportedLRParameters(for: modelChoice)
                let originalParams = modelChoice == .original
                    ? lrParams
                    : (try? PoseLandmarkerFactory.loadExportedLRParameters(for: .original))
                let scalerMetadata = Self.buildScalerMetadata(activeParams: lrParams, originalParams: originalParams)

                let classifyStart = CFAbsoluteTimeGetCurrent()
                let totalParsedAccepted = parseResult.accepted.count
                let keptRows = parseResult.accepted.filter {
                    $0.discardReason.uppercased() != "ABORTED_RETURNED_TO_REST"
                }
                let repInputs = keptRows.map { row in
                    RepScoringInput(
                        formattedRow: row.featureRow,
                        fullPrecisionFeatures: row.fullPrecisionFeatures,
                        qualityStatus: "",
                        qualityFaults: "",
                        referenceProbabilities: nil
                    )
                }
                let abortedCount = totalParsedAccepted - keptRows.count

                let totalSeconds = CFAbsoluteTimeGetCurrent() - wallStart
                let stageTiming = AnalysisStageTiming(
                    decodeSeconds: 0,
                    poseSeconds: 0,
                    featuresSeconds: 0,
                    classifySeconds: CFAbsoluteTimeGetCurrent() - classifyStart,
                    totalSeconds: totalSeconds,
                    buildConfiguration: Self.buildConfigurationName
                )

                let builtReport = try Self.buildReportFromInputs(
                    fileName: displayName,
                    modelChoice: modelChoice,
                    source: VideoAnalysisReport.csvImportSource,
                    csvImportSummary: parseResult.summary,
                    measuredFps: 0,
                    pixelSize: .zero,
                    sourceSize: .zero,
                    frameCount: 0,
                    abortedCount: abortedCount,
                    analysisSeconds: totalSeconds,
                    timing: stageTiming,
                    inputs: repInputs,
                    lrParams: lrParams,
                    scalerMetadata: scalerMetadata,
                    sourceOrientationLabel: "n/a (CSV import)",
                    frameDiagnostics: []
                )

                DispatchQueue.main.async {
                    let scoredCount = builtReport.reps.filter { !$0.isRejected }.count
                    self.progress = 1.0
                    self.isAnalyzing = false
                    self.report = builtReport
                    self.status = "Imported CSV — \(parseResult.accepted.count) accepted, \(parseResult.rejected.count) rejected (\(scoredCount) scored)"
                    onComplete?(builtReport)
                }
            } catch {
                DispatchQueue.main.async {
                    self.isAnalyzing = false
                    self.status = "CSV import failed: \(error.localizedDescription)"
                }
            }
        }
    }

    func analyze(
        temporaryFileURL: URL,
        displayName: String,
        modelChoice: CurlModelChoice = CurlCoachSettingsStore.currentSelectedModel(),
        showSkeletonPreview: Bool = CurlCoachSettingsStore.currentShowSkeletonPreview(),
        onComplete: ((VideoAnalysisReport) -> Void)? = nil
    ) {
        stateLock.lock()
        cancelled = false
        stateLock.unlock()

        DispatchQueue.main.async {
            self.isAnalyzing = true
            self.progress = 0
            self.elapsedSeconds = 0
            self.extractionPreview = nil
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
                let coreModel = try PoseLandmarkerFactory.loadClassifierModel()
                let lrParams = try PoseLandmarkerFactory.loadExportedLRParameters(for: modelChoice)
                let originalParams = modelChoice == .original
                    ? lrParams
                    : (try? PoseLandmarkerFactory.loadExportedLRParameters(for: .original))
                let scalerMetadata = Self.buildScalerMetadata(activeParams: lrParams, originalParams: originalParams)
                let asset = AVURLAsset(url: temporaryFileURL)
                let videoTrack = try self.loadFirstVideoTrack(from: asset)
                let durationSeconds = max(0, CMTimeGetSeconds(asset.duration))
                let transform = videoTrack.preferredTransform
                let cgOrientation = Self.cgImageOrientation(for: transform)
                let naturalSize = videoTrack.naturalSize
                let uprightSize = Self.orientedSize(for: naturalSize, orientation: cgOrientation)
                let processedSize = Self.pythonScaledSize(for: uprightSize)
                let pixelBufferPool = try Self.makePixelBufferPool(
                    width: Int(processedSize.width),
                    height: Int(processedSize.height)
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
                var frameDiagnostics: [DiagnosticFrameSnapshot] = []
                let ciContext = CIContext(options: [.useSoftwareRenderer: false])
                let renderColorSpace = CGColorSpaceCreateDeviceRGB()
                var decodeSeconds: Double = 0
                var poseSeconds: Double = 0
                var previewThrottle = SkeletonPreviewThrottle()
                let previewTargetSize = SkeletonPreviewBuilder.previewSize(for: processedSize)

                DispatchQueue.main.async {
                    self.status = "Processing frames…"
                }

                while !self.isCancelled() {
                    var reachedEnd = false
                    autoreleasepool {
                        let decodeIterStart = CFAbsoluteTimeGetCurrent()
                        guard let sampleBuffer = output.copyNextSampleBuffer() else {
                            decodeSeconds += CFAbsoluteTimeGetCurrent() - decodeIterStart
                            reachedEnd = true
                            return
                        }
                        guard let rawPixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else {
                            decodeSeconds += CFAbsoluteTimeGetCurrent() - decodeIterStart
                            return
                        }
                        let pts = CMSampleBufferGetPresentationTimeStamp(sampleBuffer)
                        if firstTimestamp == nil { firstTimestamp = pts }
                        let elapsed = CMTimeSubtract(pts, firstTimestamp ?? pts)
                        let seconds = CMTimeGetSeconds(elapsed)
                        guard seconds.isFinite, seconds >= 0 else {
                            decodeSeconds += CFAbsoluteTimeGetCurrent() - decodeIterStart
                            return
                        }

                        let milliseconds = max(lastTimestampMilliseconds + 1, Int(seconds * 1000))
                        lastTimestampMilliseconds = milliseconds
                        frameIndex += 1
                        timestampsSec.append(seconds)

                        do {
                            let processedBuffer = try Self.makeProcessedPixelBuffer(
                                from: rawPixelBuffer,
                                cgOrientation: cgOrientation,
                                targetSize: processedSize,
                                pool: pixelBufferPool,
                                ciContext: ciContext,
                                fallbackColorSpace: renderColorSpace
                            )
                            decodeSeconds += CFAbsoluteTimeGetCurrent() - decodeIterStart

                            let poseIterStart = CFAbsoluteTimeGetCurrent()
                            let image = try MPImage(pixelBuffer: processedBuffer, orientation: .up)
                            let result = try landmarker.detect(
                                videoFrame: image,
                                timestampInMilliseconds: milliseconds
                            )
                            let pose = PoseLandmarkerFactory.makePose(
                                result,
                                frameIndex: frameIndex,
                                timestamp: Double(milliseconds) / 1000
                            )
                            poseSeconds += CFAbsoluteTimeGetCurrent() - poseIterStart
                            poses.append(pose)
                            if frameIndex == 1 || frameIndex == 300 {
                                let snapshot = Self.captureFrameDiagnostics(
                                    frameIndex: frameIndex,
                                    timestampSec: pose.timestampSec,
                                    pixelBuffer: processedBuffer,
                                    result: result,
                                    pose: pose,
                                    ciContext: ciContext
                                )
                                frameDiagnostics.append(snapshot)
                            }

                            // Display-only preview: read-only from already computed pose & processedBuffer,
                            // throttled to <= 1 update / 200ms, never retains CVPixelBuffer outside autoreleasepool.
                            let nowWall = CFAbsoluteTimeGetCurrent()
                            if showSkeletonPreview,
                               previewTargetSize.width > 0,
                               previewTargetSize.height > 0,
                               previewThrottle.shouldEmit(at: nowWall),
                               let previewCGImage = Self.makePreviewCGImage(
                                   from: processedBuffer,
                                   targetSize: previewTargetSize,
                                   ciContext: ciContext,
                                   fallbackColorSpace: renderColorSpace
                               ) {
                                let copiedLandmarks = SkeletonPreviewBuilder.filterDetectedLandmarks(pose.imageLandmarks)
                                let previewImage = UIImage(cgImage: previewCGImage, scale: 1.0, orientation: .up)
                                let previewSnapshot = ExtractionPreviewSnapshot(
                                    frameIndex: frameIndex,
                                    image: previewImage,
                                    landmarks: copiedLandmarks,
                                    imageSize: previewTargetSize
                                )
                                let fraction = durationSeconds > 0 ? min(0.95, seconds / durationSeconds) : 0
                                let currentElapsed = max(0, nowWall - wallStart)
                                let currentFrame = frameIndex
                                DispatchQueue.main.async {
                                    self.extractionPreview = previewSnapshot
                                    self.progress = fraction
                                    self.elapsedSeconds = currentElapsed
                                    self.status = "Processed \(currentFrame) frames…"
                                }
                            } else if frameIndex % 10 == 0 {
                                let fraction = durationSeconds > 0 ? min(0.95, seconds / durationSeconds) : 0
                                let currentElapsed = max(0, nowWall - wallStart)
                                let currentFrame = frameIndex
                                DispatchQueue.main.async {
                                    self.progress = fraction
                                    self.elapsedSeconds = currentElapsed
                                    self.status = "Processed \(currentFrame) frames…"
                                }
                            }
                        } catch {
                            loopError = error
                            reachedEnd = true
                        }
                    }
                    if reachedEnd { break }
                }

                if let loopError { throw loopError }
                if self.isCancelled() || reader.status == .cancelled {
                    DispatchQueue.main.async {
                        self.isAnalyzing = false
                        self.extractionPreview = nil
                        self.elapsedSeconds = max(0, CFAbsoluteTimeGetCurrent() - wallStart)
                        self.status = "Cancelled"
                    }
                    return
                }
                if reader.status == .failed {
                    throw reader.error ?? VideoError.readFailed
                }

                let prePipelineElapsed = max(0, CFAbsoluteTimeGetCurrent() - wallStart)
                DispatchQueue.main.async {
                    self.progress = 0.97
                    self.elapsedSeconds = prePipelineElapsed
                    self.status = "Running CurlCore analysis on \(frameIndex) frames…"
                }

                let pipelineStart = CFAbsoluteTimeGetCurrent()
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
                    model: coreModel
                )
                let pipelineSeconds = CFAbsoluteTimeGetCurrent() - pipelineStart

                let classifyStart = CFAbsoluteTimeGetCurrent()
                let keptForTiming = result.features.filter {
                    ($0.formattedRow["discard_reason"] ?? "").uppercased() != "ABORTED_RETURNED_TO_REST"
                }
                for feature in keptForTiming {
                    _ = try lrParams.predict(feature.formattedRow)
                }
                let classifyOnlySeconds = CFAbsoluteTimeGetCurrent() - classifyStart
                let featuresSeconds = max(0, pipelineSeconds - classifyOnlySeconds)

                let measuredFps = Self.measureFPS(from: timestampsSec)
                let totalSeconds = CFAbsoluteTimeGetCurrent() - wallStart
                let stageTiming = AnalysisStageTiming(
                    decodeSeconds: decodeSeconds,
                    poseSeconds: poseSeconds,
                    featuresSeconds: featuresSeconds,
                    classifySeconds: classifyOnlySeconds,
                    totalSeconds: totalSeconds,
                    buildConfiguration: Self.buildConfigurationName
                )
                let builtReport = try Self.buildReport(
                    fileName: displayName,
                    modelChoice: modelChoice,
                    measuredFps: measuredFps,
                    pixelSize: processedSize,
                    sourceSize: uprightSize,
                    frameCount: frameIndex,
                    analysisSeconds: totalSeconds,
                    timing: stageTiming,
                    result: result,
                    lrParams: lrParams,
                    scalerMetadata: scalerMetadata,
                    sourceOrientationLabel: Self.orientationName(cgOrientation),
                    frameDiagnostics: frameDiagnostics
                )

                DispatchQueue.main.async {
                    let scoredCount = builtReport.reps.filter { !$0.isRejected }.count
                    self.progress = 1.0
                    self.elapsedSeconds = totalSeconds
                    self.extractionPreview = nil
                    self.isAnalyzing = false
                    self.report = builtReport
                    self.status = "Done — \(scoredCount) scored rep(s)"
                    onComplete?(builtReport)
                }
            } catch {
                DispatchQueue.main.async {
                    self.isAnalyzing = false
                    self.extractionPreview = nil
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
            self.extractionPreview = nil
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

    /// Maps `AVAssetTrack.preferredTransform` (Y-down display coordinates) to `CGImagePropertyOrientation`.
    static func cgImageOrientation(for transform: CGAffineTransform) -> CGImagePropertyOrientation {
        if abs(transform.a) >= abs(transform.b) {
            if transform.a >= 0 {
                return transform.d >= 0 ? .up : .downMirrored
            } else {
                return transform.d >= 0 ? .upMirrored : .down
            }
        } else {
            if transform.c < 0 {
                return transform.b >= 0 ? .right : .rightMirrored
            } else {
                return transform.b < 0 ? .left : .leftMirrored
            }
        }
    }

    static func orientedSize(for naturalSize: CGSize, orientation: CGImagePropertyOrientation) -> CGSize {
        let w = abs(naturalSize.width)
        let h = abs(naturalSize.height)
        switch orientation {
        case .left, .leftMirrored, .right, .rightMirrored:
            return CGSize(width: h, height: w)
        default:
            return CGSize(width: w, height: h)
        }
    }

    /// Matches Python `Camera._normalize_frame` (`width=1280, height=720`, aspect-preserving downscale).
    static func pythonScaledSize(for size: CGSize) -> CGSize {
        let targetWidth = 1280.0
        let targetHeight = 720.0
        let w = Double(size.width)
        let h = Double(size.height)
        guard w > 0, h > 0 else { return size }
        if w > targetWidth || h > targetHeight {
            let scale = min(targetWidth / w, targetHeight / h)
            let newW = max(1, Int(w * scale))
            let newH = max(1, Int(h * scale))
            return CGSize(width: newW, height: newH)
        }
        return CGSize(width: max(1, Int(w.rounded())), height: max(1, Int(h.rounded())))
    }

    private static func makePixelBufferPool(width: Int, height: Int) throws -> CVPixelBufferPool {
        let attributes: [String: Any] = [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
            kCVPixelBufferWidthKey as String: width,
            kCVPixelBufferHeightKey as String: height,
            kCVPixelBufferCGImageCompatibilityKey as String: true,
            kCVPixelBufferCGBitmapContextCompatibilityKey as String: true,
            kCVPixelBufferIOSurfacePropertiesKey as String: [:] as [String: Any],
        ]
        var pool: CVPixelBufferPool?
        let status = CVPixelBufferPoolCreate(kCFAllocatorDefault, nil, attributes as CFDictionary, &pool)
        guard status == kCVReturnSuccess, let pool else {
            throw VideoError.cannotCreatePixelBufferPool
        }
        return pool
    }

    private static func makeProcessedPixelBuffer(
        from sourceBuffer: CVPixelBuffer,
        cgOrientation: CGImagePropertyOrientation,
        targetSize: CGSize,
        pool: CVPixelBufferPool,
        ciContext: CIContext,
        fallbackColorSpace: CGColorSpace
    ) throws -> CVPixelBuffer {
        let srcW = CVPixelBufferGetWidth(sourceBuffer)
        let srcH = CVPixelBufferGetHeight(sourceBuffer)
        let dstW = Int(targetSize.width)
        let dstH = Int(targetSize.height)
        if cgOrientation == .up && srcW == dstW && srcH == dstH {
            return sourceBuffer
        }

        var outputBuffer: CVPixelBuffer?
        let status = CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault, pool, &outputBuffer)
        guard status == kCVReturnSuccess, let outputBuffer else {
            throw VideoError.cannotAllocatePixelBuffer
        }

        var image = CIImage(cvPixelBuffer: sourceBuffer)
        let colorSpace = image.colorSpace ?? fallbackColorSpace
        if cgOrientation != .up {
            image = image.oriented(cgOrientation)
        }
        let orientedExtent = image.extent
        if orientedExtent.origin != .zero {
            image = image.transformed(
                by: CGAffineTransform(translationX: -orientedExtent.origin.x, y: -orientedExtent.origin.y)
            )
        }

        let currentW = image.extent.width
        let currentH = image.extent.height
        if abs(currentW - targetSize.width) > 0.5 || abs(currentH - targetSize.height) > 0.5,
           currentW > 0, currentH > 0 {
            let scaleY = targetSize.height / currentH
            let scaleX = targetSize.width / currentW
            let clamped = image.clampedToExtent()
            if let lanczos = CIFilter(name: "CILanczosScaleTransform") {
                lanczos.setValue(clamped, forKey: kCIInputImageKey)
                lanczos.setValue(scaleY, forKey: kCIInputScaleKey)
                lanczos.setValue(scaleX / scaleY, forKey: kCIInputAspectRatioKey)
                if let scaled = lanczos.outputImage {
                    image = scaled
                } else {
                    image = clamped.transformed(by: CGAffineTransform(scaleX: scaleX, y: scaleY))
                }
            } else {
                image = clamped.transformed(by: CGAffineTransform(scaleX: scaleX, y: scaleY))
            }
        }

        let bounds = CGRect(origin: .zero, size: targetSize)
        ciContext.render(image.cropped(to: bounds), to: outputBuffer, bounds: bounds, colorSpace: colorSpace)
        return outputBuffer
    }

    /// Creates a downscaled (<= 480 px wide) immutable `CGImage` from the already-rotated `processedBuffer`
    /// without retaining the pooled `CVPixelBuffer` beyond the caller's `autoreleasepool`.
    private static func makePreviewCGImage(
        from processedBuffer: CVPixelBuffer,
        targetSize: CGSize,
        ciContext: CIContext,
        fallbackColorSpace: CGColorSpace
    ) -> CGImage? {
        let srcW = CGFloat(CVPixelBufferGetWidth(processedBuffer))
        let srcH = CGFloat(CVPixelBufferGetHeight(processedBuffer))
        guard srcW > 0, srcH > 0, targetSize.width > 0, targetSize.height > 0 else { return nil }

        var ciImage = CIImage(cvPixelBuffer: processedBuffer)
        let colorSpace = ciImage.colorSpace ?? fallbackColorSpace
        if abs(srcW - targetSize.width) > 0.5 || abs(srcH - targetSize.height) > 0.5 {
            let scaleX = targetSize.width / srcW
            let scaleY = targetSize.height / srcH
            ciImage = ciImage.transformed(by: CGAffineTransform(scaleX: scaleX, y: scaleY))
        }
        let bounds = CGRect(origin: .zero, size: targetSize)
        return ciContext.createCGImage(ciImage.cropped(to: bounds), from: bounds, format: .BGRA8, colorSpace: colorSpace)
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

    static func displayClassLabel(for rawClass: String) -> String {
        switch rawClass {
        case "good": return "Good Form"
        case "elbow": return "Elbow Flare"
        case "hip_swing": return "Hip Swing / Momentum"
        case "spine_shoulder": return "Spine / Shoulder Tilt"
        default: return rawClass.replacingOccurrences(of: "_", with: " ")
        }
    }

    static func plainDiscardReason(for raw: String) -> String {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return "" }
        let readable: [String: String] = [
            "ABORTED_RETURNED_TO_REST": "movement aborted – returned to rest too early",
            "REP_TOO_FAST": "rep too fast",
            "WRIST_TOO_CLOSE_TO_SHOULDER": "wrist too close to shoulder",
            "HEURISTIC_REJECT": "failed quality check",
        ]
        let parts = trimmed
            .replacingOccurrences(of: ",", with: ";")
            .split(separator: ";")
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
        let translated = parts.map { part -> String in
            let base = part.split(separator: "(", maxSplits: 1).first.map {
                String($0).trimmingCharacters(in: .whitespacesAndNewlines)
            } ?? part
            return readable[base] ?? readable[part] ?? part.lowercased()
        }
        return translated.joined(separator: "; ")
    }

    static func buildScalerMetadata(
        activeParams: ExportedLRParameters,
        originalParams: ExportedLRParameters?
    ) -> [(name: String, mean: Double, scale: Double)] {
        let activeMap = Dictionary(
            uniqueKeysWithValues: zip(activeParams.featureNames, zip(activeParams.means, activeParams.scales))
        )
        let originalMap = originalParams.map {
            Dictionary(uniqueKeysWithValues: zip($0.featureNames, zip($0.means, $0.scales)))
        } ?? [:]
        return ExportedLRParameters.original22FeatureNames.map { name in
            let pair = activeMap[name] ?? originalMap[name] ?? (0.0, 1.0)
            return (name, pair.0, pair.1)
        }
    }

    static func plainFeatureLabel(for feature: String) -> String {
        ExportedLRParameters.plainFeatureLabel(for: feature)
    }

    private struct RepScoringInput {
        let formattedRow: [String: String]
        let fullPrecisionFeatures: [String: Double?]
        let qualityStatus: String
        let qualityFaults: String
        let referenceProbabilities: [Double]?
    }

    private static func buildReport(
        fileName: String,
        modelChoice: CurlModelChoice,
        measuredFps: Double,
        pixelSize: CGSize,
        sourceSize: CGSize,
        frameCount: Int,
        analysisSeconds: Double,
        timing: AnalysisStageTiming,
        result: CurlPipelineResult,
        lrParams: ExportedLRParameters,
        scalerMetadata: [(name: String, mean: Double, scale: Double)],
        sourceOrientationLabel: String,
        frameDiagnostics: [DiagnosticFrameSnapshot]
    ) throws -> VideoAnalysisReport {
        let keptBoundaries = result.boundaries.filter {
            ($0["discard_reason"] ?? "").uppercased() != "ABORTED_RETURNED_TO_REST"
        }
        let keptFeatures = result.features.filter {
            ($0.formattedRow["discard_reason"] ?? "").uppercased() != "ABORTED_RETURNED_TO_REST"
        }
        let inputs: [RepScoringInput] = keptFeatures.enumerated().map { index, feature in
            let boundary = index < keptBoundaries.count ? keptBoundaries[index] : [:]
            let refProbs: [Double]? = (modelChoice == .original && index < result.predictions.count)
                ? result.predictions[index].probabilities
                : nil
            return RepScoringInput(
                formattedRow: feature.formattedRow,
                fullPrecisionFeatures: feature.fullPrecisionFeatures,
                qualityStatus: (boundary["quality_status"] ?? "").trimmingCharacters(in: .whitespacesAndNewlines),
                qualityFaults: (boundary["quality_faults"] ?? "").trimmingCharacters(in: .whitespacesAndNewlines),
                referenceProbabilities: refProbs
            )
        }
        return try buildReportFromInputs(
            fileName: fileName,
            modelChoice: modelChoice,
            source: VideoAnalysisReport.videoSource,
            csvImportSummary: nil,
            measuredFps: measuredFps,
            pixelSize: pixelSize,
            sourceSize: sourceSize,
            frameCount: frameCount,
            abortedCount: result.features.count - keptFeatures.count,
            analysisSeconds: analysisSeconds,
            timing: timing,
            inputs: inputs,
            lrParams: lrParams,
            scalerMetadata: scalerMetadata,
            sourceOrientationLabel: sourceOrientationLabel,
            frameDiagnostics: frameDiagnostics
        )
    }

    private static func buildReportFromInputs(
        fileName: String,
        modelChoice: CurlModelChoice,
        source: String,
        csvImportSummary: CSVImportSummary?,
        measuredFps: Double,
        pixelSize: CGSize,
        sourceSize: CGSize,
        frameCount: Int,
        abortedCount: Int,
        analysisSeconds: Double,
        timing: AnalysisStageTiming,
        inputs: [RepScoringInput],
        lrParams: ExportedLRParameters,
        scalerMetadata: [(name: String, mean: Double, scale: Double)],
        sourceOrientationLabel: String,
        frameDiagnostics: [DiagnosticFrameSnapshot]
    ) throws -> VideoAnalysisReport {
        let classOrder = lrParams.classes
        let displayOrder = ["good", "elbow", "hip_swing", "spine_shoulder"]
        let reps: [VideoRepItem] = try inputs.enumerated().map { index, item in
            let formattedRow = item.formattedRow
            let repNumber = formattedRow["rep_number"] ?? String(index + 1)
            let arm = formattedRow["arm"] ?? "?"
            let rawReason = (formattedRow["discard_reason"] ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            let isRejected = !rawReason.isEmpty

            let detailed = try lrParams.predictDetailed(
                formattedRow,
                referenceProbabilities: item.referenceProbabilities,
                unsureThreshold: Self.unsureProbabilityThreshold
            )
            let prediction = detailed.prediction

            let probByClass = Dictionary(uniqueKeysWithValues: zip(classOrder, prediction.probabilities))
            let topProbability = detailed.topProbability
            let confidence = Int((topProbability * 100).rounded())
            let isUnsure = !isRejected && detailed.isUnsure
            let extraClasses = classOrder.filter { !displayOrder.contains($0) }.sorted()
            let classProbabilities = (displayOrder + extraClasses).compactMap { cls -> VideoClassProbability? in
                guard let prob = probByClass[cls] else { return nil }
                return VideoClassProbability(
                    rawClass: cls,
                    label: Self.displayClassLabel(for: cls),
                    probability: prob,
                    percent: Int((prob * 100).rounded())
                )
            }
            let featureItems = scalerMetadata.map { metaItem in
                let formattedVal: String
                if metaItem.name == "arm" {
                    formattedVal = formattedRow["arm"] ?? "?"
                } else if let fp = item.fullPrecisionFeatures[metaItem.name] ?? nil {
                    formattedVal = String(format: "%.4f", locale: Locale(identifier: "en_US_POSIX"), fp)
                } else {
                    formattedVal = formattedRow[metaItem.name] ?? ""
                }
                return DiagnosticFeatureValue(
                    name: metaItem.name,
                    value: formattedVal,
                    trainingMean: metaItem.mean,
                    trainingScale: metaItem.scale
                )
            }
            return VideoRepItem(
                id: "\(index)-\(repNumber)-\(arm)",
                repNumber: repNumber,
                arm: arm,
                predictedClass: prediction.predictedClass,
                displayClassLabel: Self.displayClassLabel(for: prediction.predictedClass),
                runnerUpClass: detailed.runnerUpClass,
                displayRunnerUpLabel: Self.displayClassLabel(for: detailed.runnerUpClass),
                confidencePercent: confidence,
                topProbability: topProbability,
                isUnsure: isUnsure,
                classProbabilities: classProbabilities,
                topReasons: detailed.topReasons,
                probabilityVerificationDiff: detailed.maxProbDiff,
                marginVerificationDiff: detailed.marginDiff,
                qualityFlagLabel: "quality flag (not used for scoring)",
                qualityStatus: item.qualityStatus,
                qualityFaults: item.qualityFaults,
                discardReason: rawReason,
                plainDiscardReason: Self.plainDiscardReason(for: rawReason),
                isRejected: isRejected,
                startTimeSec: formattedRow["start_time_sec"] ?? "?",
                endTimeSec: formattedRow["end_time_sec"] ?? "?",
                features: featureItems
            )
        }

        // Laptop rule (src/inference/feedback.py:114-129, SetSummaryScreen.tsx:282):
        // A rep is "Not scored" / rejected if and only if discard_reason is non-empty.
        // quality_status == "HEURISTIC_REJECT" alone (with empty discard_reason) is NOT rejected.
        let rejectedReps: [VideoRejectedRepItem] = reps.enumerated().compactMap { index, rep in
            guard rep.isRejected else { return nil }
            return VideoRejectedRepItem(
                id: "rej-\(index)-\(rep.repNumber)-\(rep.arm)",
                repNumber: rep.repNumber,
                arm: rep.arm,
                qualityStatus: rep.qualityStatus,
                qualityFaults: rep.qualityFaults,
                discardReason: rep.discardReason,
                plainReason: rep.plainDiscardReason,
                startTimeSec: rep.startTimeSec,
                endTimeSec: rep.endTimeSec
            )
        }

        let scoredReps = reps.filter { !$0.isRejected }
        var counts: [String: Int] = [:]
        for rep in scoredReps {
            counts[rep.predictedClass, default: 0] += 1
        }
        let orderedLabels = ["good", "elbow", "hip_swing", "spine_shoulder"]
        let extraLabels = counts.keys.filter { !orderedLabels.contains($0) }.sorted()
        let totalScored = scoredReps.count
        let classCounts = (orderedLabels + extraLabels).map { rawLabel in
            let c = counts[rawLabel, default: 0]
            let frac = totalScored > 0 ? Double(c) / Double(totalScored) : 0
            return VideoClassCount(
                id: rawLabel,
                label: Self.displayClassLabel(for: rawLabel),
                count: c,
                fraction: frac
            )
        }

        let srcW = Int(sourceSize.width.rounded())
        let srcH = Int(sourceSize.height.rounded())
        let roundedFps = Int(measuredFps.rounded())
        let fpsText = measuredFps > 0
            ? String(format: "%.1f fps", measuredFps)
            : "unknown fps"

        let lowFpsWarning: String?
        if measuredFps > 0 && measuredFps < 50 {
            lowFpsWarning = "Video is about \(roundedFps) fps (\(srcW)×\(srcH)). Settled setting is 1080p HD, 60 fps, so results may be unreliable."
        } else {
            lowFpsWarning = nil
        }

        let resolutionWarning: String?
        if srcW > 0 && srcH > 0 && !(min(srcW, srcH) == 1080 && max(srcW, srcH) == 1920) {
            resolutionWarning = "Video size is \(srcW)×\(srcH) (\(fpsText)), not 1080p HD. Settled setting is 1080p HD, 60 fps."
        } else {
            resolutionWarning = nil
        }

        var warnings: [String] = []
        if let lowFpsWarning { warnings.append(lowFpsWarning) }
        if let resolutionWarning { warnings.append(resolutionWarning) }
        let abortedWarningCount = abortedCount
        if abortedWarningCount > 0 {
            warnings.append("Discarded \(abortedWarningCount) row(s) with discard_reason ABORTED_RETURNED_TO_REST.")
        }
        for armName in ["left", "right"] {
            let armCount = reps.filter { $0.arm.lowercased() == armName }.count
            if armCount < 3 {
                warnings.append("Fewer than 3 kept reps for \(armName) arm: \(armCount).")
            }
        }
        let recoveredCount = reps.filter { $0.discardReason.lowercased() == "recovered_occlusion" }.count
        if recoveredCount > 0 {
            warnings.append("Included \(recoveredCount) occlusion-recovered row(s).")
        }

        let mathVerificationMaxDiff = reps.map { max($0.probabilityVerificationDiff, $0.marginVerificationDiff) }.max() ?? 0
        if mathVerificationMaxDiff > 1e-6 {
            warnings.append(
                String(format: "Probability check mismatch (max diff %.6f).", mathVerificationMaxDiff)
            )
        }

        let feedback = Self.buildFeedback(
            reps: reps,
            rejectedReps: rejectedReps,
            formattedRows: inputs.map(\.formattedRow)
        )

        return VideoAnalysisReport(
            id: UUID(),
            analyzedAt: Date(),
            fileName: fileName,
            modelId: modelChoice.modelID,
            modelName: modelChoice.displayName,
            source: source,
            csvImportSummary: csvImportSummary,
            scopeNote: Self.evaluationScopeNote,
            measuredFps: measuredFps,
            pixelSize: pixelSize,
            sourceSize: sourceSize,
            frameCount: frameCount,
            analysisSeconds: analysisSeconds,
            timing: timing,
            feedback: feedback,
            reps: reps,
            rejectedReps: rejectedReps,
            classCounts: classCounts,
            lowFpsWarning: lowFpsWarning,
            resolutionWarning: resolutionWarning,
            warnings: warnings,
            sourceOrientationLabel: sourceOrientationLabel,
            mathVerificationMaxDiff: mathVerificationMaxDiff,
            frameDiagnostics: frameDiagnostics
        )
    }

    private static func faultLabel(for rawClass: String) -> String {
        switch rawClass {
        case "hip_swing": return "hip swing"
        case "elbow": return "elbow flare"
        case "spine_shoulder": return "spine/shoulder tilt"
        default: return rawClass.replacingOccurrences(of: "_", with: " ")
        }
    }

    private static func joinEnglish(_ parts: [String]) -> String {
        switch parts.count {
        case 0: return ""
        case 1: return parts[0]
        case 2: return "\(parts[0]) and \(parts[1])"
        default: return parts.dropLast().joined(separator: ", ") + ", and \(parts.last ?? "")"
        }
    }

    private static func median(of values: [Double]) -> Double? {
        guard !values.isEmpty else { return nil }
        let sorted = values.sorted()
        let mid = sorted.count / 2
        if sorted.count.isMultiple(of: 2) {
            return (sorted[mid - 1] + sorted[mid]) / 2.0
        }
        return sorted[mid]
    }

    private static func roundValue(_ value: Double, decimals: Int) -> Double {
        let factor = pow(10.0, Double(decimals))
        return (value * factor).rounded() / factor
    }

    private static func buildFeedback(
        reps: [VideoRepItem],
        rejectedReps: [VideoRejectedRepItem],
        formattedRows: [[String: String]]
    ) -> SetFeedbackItem {
        let scoredRows = reps.filter { !$0.isRejected }
        let totalScored = scoredRows.count
        var scoredCounts: [String: Int] = [:]
        for rep in scoredRows {
            scoredCounts[rep.predictedClass, default: 0] += 1
        }
        let goodCount = scoredCounts["good", default: 0]
        let faultClasses = scoredCounts.filter { $0.key != "good" && $0.value > 0 }
        let sortedFaultParts = faultClasses
            .sorted { lhs, rhs in
                if lhs.value != rhs.value { return lhs.value > rhs.value }
                return lhs.key < rhs.key
            }
            .map { "\($0.value) \(faultLabel(for: $0.key))" }

        var verdict: String
        if totalScored == 0 {
            if !rejectedReps.isEmpty {
                let s = rejectedReps.count == 1 ? "" : "s"
                verdict = "No reps were scored; \(rejectedReps.count) rep\(s) not scored."
            } else {
                verdict = "No reps were scored."
            }
        } else if faultClasses.isEmpty {
            let s = totalScored == 1 ? "" : "s"
            verdict = "All \(totalScored) rep\(s) looked like good form."
            if !rejectedReps.isEmpty {
                let rs = rejectedReps.count == 1 ? "" : "s"
                verdict += " (\(rejectedReps.count) rep\(rs) not scored)"
            }
        } else if goodCount == 0 {
            verdict = "0 of \(totalScored) reps looked like good form; \(joinEnglish(sortedFaultParts))."
            if !rejectedReps.isEmpty {
                let rs = rejectedReps.count == 1 ? "" : "s"
                verdict += " (\(rejectedReps.count) rep\(rs) not scored)"
            }
        } else {
            let s = totalScored == 1 ? "" : "s"
            verdict = "\(goodCount) of \(totalScored) rep\(s) looked like good form; \(joinEnglish(sortedFaultParts))."
            if !rejectedReps.isEmpty {
                let rs = rejectedReps.count == 1 ? "" : "s"
                verdict += " (\(rejectedReps.count) rep\(rs) not scored)"
            }
        }

        // Top 3 deviations vs training good form (matching src/inference/feedback.py:219-268).
        var scoredDeviations: [SetDeviationItem] = []
        for stat in goodReferenceStats {
            guard stat.std > 0 else { continue }
            let vals = formattedRows.compactMap { row -> Double? in
                guard let raw = row[stat.feature],
                      let parsed = Double(raw.trimmingCharacters(in: .whitespacesAndNewlines)),
                      parsed.isFinite else { return nil }
                return parsed
            }
            guard let setMedian = median(of: vals) else { continue }
            let z = (setMedian - stat.mean) / stat.std
            scoredDeviations.append(
                SetDeviationItem(
                    feature: stat.feature,
                    label: plainFeatureLabel(for: stat.feature),
                    setValue: roundValue(setMedian, decimals: 4),
                    trainingGoodValue: roundValue(stat.mean, decimals: 4),
                    direction: z > 0 ? "higher" : "lower",
                    zScore: roundValue(abs(z), decimals: 3)
                )
            )
        }
        scoredDeviations.sort { $0.zScore > $1.zScore }
        var topDeviations = Array(scoredDeviations.prefix(3))
        let top3Features = Set(topDeviations.map(\.feature))
        let top5Features = Set(scoredDeviations.prefix(5).map(\.feature))
        if !top3Features.contains("duration_sec"),
           top5Features.contains("duration_sec"),
           topDeviations.count == 3,
           let durationEntry = scoredDeviations.first(where: { $0.feature == "duration_sec" }) {
            topDeviations[2] = durationEntry
        }

        let borderlineReps: [BorderlineRepItem] = scoredRows.compactMap { rep in
            guard rep.topProbability < Self.unsureProbabilityThreshold else { return nil }
            return BorderlineRepItem(
                rep: rep.repNumber,
                arm: rep.arm,
                predictedClass: rep.predictedClass,
                displayClassLabel: rep.displayClassLabel,
                confidencePercent: rep.confidencePercent
            )
        }

        return SetFeedbackItem(
            verdict: verdict,
            topDeviations: topDeviations,
            borderlineReps: borderlineReps,
            rejectedReps: rejectedReps,
            sessionCaveat: Self.feedbackSessionCaveat,
            caveat: Self.feedbackCaveat
        )
    }

    static func exportResultsFiles(for report: VideoAnalysisReport) throws -> [URL] {
        let stamp = Int(Date().timeIntervalSince1970)

        let encoder = JSONEncoder()
        encoder.dateEncodingStrategy = .iso8601
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let jsonData = try encoder.encode(report.toSavedRun())
        let jsonURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("curlcoach_results_\(stamp).json")
        try jsonData.write(to: jsonURL, options: .atomic)

        let featureNames = report.reps.first?.features.map(\.name) ?? ExportedLRParameters.original22FeatureNames
        var headers = [
            "rep_number",
            "arm",
            "predicted_class",
            "display_class",
            "unsure",
            "top_probability",
            "prob_good",
            "prob_elbow",
            "prob_hip_swing",
            "prob_spine_shoulder",
            "discard_reason",
            "start_time_sec",
            "end_time_sec",
            "top_reason_1",
            "top_reason_2",
            "top_reason_3",
        ]
        headers.append(contentsOf: featureNames)
        headers.append("model_name")
        headers.append("source")

        func csvEscape(_ value: String) -> String {
            if value.contains(",") || value.contains("\"") || value.contains("\n") {
                return "\"" + value.replacingOccurrences(of: "\"", with: "\"\"") + "\""
            }
            return value
        }

        var csvLines: [String] = [headers.map(csvEscape).joined(separator: ",")]
        for rep in report.reps {
            let probMap = Dictionary(uniqueKeysWithValues: rep.classProbabilities.map { ($0.rawClass, $0.probability) })
            let reasons = rep.topReasons.map { r in
                String(format: "%@ (%+.3f)", locale: Locale(identifier: "en_US_POSIX"), r.label, r.contribution)
            }
            let r1 = reasons.indices.contains(0) ? reasons[0] : ""
            let r2 = reasons.indices.contains(1) ? reasons[1] : ""
            let r3 = reasons.indices.contains(2) ? reasons[2] : ""

            var rowValues: [String] = [
                rep.repNumber,
                rep.arm,
                rep.predictedClass,
                rep.displayClassLabel,
                rep.isUnsure ? "true" : "false",
                String(format: "%.6f", locale: Locale(identifier: "en_US_POSIX"), rep.topProbability),
                String(format: "%.6f", locale: Locale(identifier: "en_US_POSIX"), probMap["good"] ?? 0),
                String(format: "%.6f", locale: Locale(identifier: "en_US_POSIX"), probMap["elbow"] ?? 0),
                String(format: "%.6f", locale: Locale(identifier: "en_US_POSIX"), probMap["hip_swing"] ?? 0),
                String(format: "%.6f", locale: Locale(identifier: "en_US_POSIX"), probMap["spine_shoulder"] ?? 0),
                rep.discardReason,
                rep.startTimeSec,
                rep.endTimeSec,
                r1,
                r2,
                r3,
            ]
            let featMap = Dictionary(uniqueKeysWithValues: rep.features.map { ($0.name, $0.value) })
            for fname in featureNames {
                rowValues.append(featMap[fname] ?? "")
            }
            rowValues.append(report.modelName)
            rowValues.append(report.source)
            csvLines.append(rowValues.map(csvEscape).joined(separator: ","))
        }

        let csvURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("curlcoach_results_\(stamp).csv")
        try csvLines.joined(separator: "\n").write(to: csvURL, atomically: true, encoding: .utf8)

        return [jsonURL, csvURL]
    }

    private static func orientationName(_ orientation: CGImagePropertyOrientation) -> String {
        switch orientation {
        case .up: return "up (1)"
        case .upMirrored: return "upMirrored (2)"
        case .down: return "down (3)"
        case .downMirrored: return "downMirrored (4)"
        case .leftMirrored: return "leftMirrored (5)"
        case .right: return "right (6)"
        case .rightMirrored: return "rightMirrored (7)"
        case .left: return "left (8)"
        }
    }

    private static func captureFrameDiagnostics(
        frameIndex: Int,
        timestampSec: Double,
        pixelBuffer: CVPixelBuffer,
        result: PoseLandmarkerResult,
        pose: Pose,
        ciContext: CIContext
    ) -> DiagnosticFrameSnapshot {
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
        let rawImageLandmarks = result.landmarks.first ?? []
        let rawWorldLandmarks = result.worldLandmarks.first ?? []

        let imagePoints: [DiagnosticLandmarkPoint] = targets.compactMap { target in
            guard target.id < rawImageLandmarks.count else { return nil }
            let lm = rawImageLandmarks[target.id]
            return DiagnosticLandmarkPoint(
                id: target.id,
                label: target.label,
                x: Double(lm.x),
                y: Double(lm.y),
                z: Double(lm.z),
                visibility: lm.visibility?.doubleValue ?? 1.0
            )
        }
        let worldPoints: [DiagnosticLandmarkPoint] = targets.compactMap { target in
            guard target.id < rawWorldLandmarks.count else { return nil }
            let lm = rawWorldLandmarks[target.id]
            return DiagnosticLandmarkPoint(
                id: target.id,
                label: target.label,
                x: Double(lm.x),
                y: Double(lm.y),
                z: Double(lm.z),
                visibility: lm.visibility?.doubleValue ?? 1.0
            )
        }

        let geometry = Geometry.extract(pose).values
        let torsoDev = geometry["torso_dev"] as? Double
        let shoulderTilt = geometry["shoulder_tilt"] as? Double

        let bufW = CVPixelBufferGetWidth(pixelBuffer)
        let bufH = CVPixelBufferGetHeight(pixelBuffer)
        let frameSize = CGSize(width: bufW, height: bufH)

        let ciImage = CIImage(cvPixelBuffer: pixelBuffer)
        let annotatedImage: UIImage?
        if let cgImage = ciContext.createCGImage(ciImage, from: ciImage.extent) {
            let upright = UIImage(cgImage: cgImage, scale: 1.0, orientation: .up)
            let size = upright.size
            if size.width > 0, size.height > 0 {
                let format = UIGraphicsImageRendererFormat.default()
                format.scale = 1.0
                let renderer = UIGraphicsImageRenderer(size: size, format: format)
                annotatedImage = renderer.image { context in
                    upright.draw(in: CGRect(origin: .zero, size: size))
                    let cg = context.cgContext
                    let radius = max(3.5, min(size.width, size.height) * 0.012)
                    let fontSize = max(10.0, min(size.width, size.height) * 0.028)
                    let attrs: [NSAttributedString.Key: Any] = [
                        .font: UIFont.boldSystemFont(ofSize: fontSize),
                        .foregroundColor: UIColor.white,
                        .backgroundColor: UIColor.black.withAlphaComponent(0.75),
                    ]
                    for target in targets {
                        guard target.id < rawImageLandmarks.count else { continue }
                        let lm = rawImageLandmarks[target.id]
                        let px = CGFloat(lm.x) * size.width
                        let py = CGFloat(lm.y) * size.height
                        let color = target.isLeft ? UIColor.systemCyan : UIColor.systemOrange
                        cg.setFillColor(color.cgColor)
                        cg.fillEllipse(in: CGRect(x: px - radius, y: py - radius, width: radius * 2, height: radius * 2))
                        (target.label as NSString).draw(
                            at: CGPoint(x: px + radius + 3, y: py - fontSize * 0.6),
                            withAttributes: attrs
                        )
                    }
                }
            } else {
                annotatedImage = upright
            }
        } else {
            annotatedImage = nil
        }

        return DiagnosticFrameSnapshot(
            frameIndex: frameIndex,
            timestampSec: timestampSec,
            pixelSize: frameSize,
            annotatedImage: annotatedImage,
            imageLandmarks: imagePoints,
            worldLandmarks: worldPoints,
            torsoDevDeg: torsoDev,
            shoulderTiltDeg: shoulderTilt
        )
    }

    static func exportDiagnosticsFiles(for report: VideoAnalysisReport) throws -> [URL] {
        struct ExportFrameSnapshot: Codable {
            let frameIndex: Int
            let timestampSec: Double
            let pixelWidth: Int
            let pixelHeight: Int
            let mpImageOrientation: String
            let annotatedImageFile: String?
            let torsoDevDeg: Double?
            let shoulderTiltDeg: Double?
            let imageLandmarks: [DiagnosticLandmarkPoint]
            let worldLandmarks: [DiagnosticLandmarkPoint]
        }
        struct ExportPayload: Codable {
            let fileName: String
            let modelId: String
            let modelName: String
            let source: String
            let sourceOrientation: String
            let sourceWidth: Int
            let sourceHeight: Int
            let mpImageOrientation: String
            let processedWidth: Int
            let processedHeight: Int
            let measuredFps: Double
            let frameCount: Int
            let analysisSeconds: Double
            let timing: AnalysisStageTiming
            let classCounts: [VideoClassCount]
            let frameDiagnostics: [ExportFrameSnapshot]
            let reps: [VideoRepItem]
            let rejectedReps: [VideoRejectedRepItem]
        }

        let stamp = Int(Date().timeIntervalSince1970)
        var imageURLs: [URL] = []
        var exportedFrames: [ExportFrameSnapshot] = []
        for snap in report.frameDiagnostics {
            var fileName: String?
            if let img = snap.annotatedImage, let pngData = img.pngData() {
                let name = "curlcoach_frame_\(snap.frameIndex)_\(stamp).png"
                let imgURL = FileManager.default.temporaryDirectory.appendingPathComponent(name)
                try pngData.write(to: imgURL, options: .atomic)
                imageURLs.append(imgURL)
                fileName = name
            }
            exportedFrames.append(
                ExportFrameSnapshot(
                    frameIndex: snap.frameIndex,
                    timestampSec: snap.timestampSec,
                    pixelWidth: Int(snap.pixelSize.width),
                    pixelHeight: Int(snap.pixelSize.height),
                    mpImageOrientation: "up",
                    annotatedImageFile: fileName,
                    torsoDevDeg: snap.torsoDevDeg,
                    shoulderTiltDeg: snap.shoulderTiltDeg,
                    imageLandmarks: snap.imageLandmarks,
                    worldLandmarks: snap.worldLandmarks
                )
            )
        }

        let payload = ExportPayload(
            fileName: report.fileName,
            modelId: report.modelId,
            modelName: report.modelName,
            source: report.source,
            sourceOrientation: report.sourceOrientationLabel,
            sourceWidth: Int(report.sourceSize.width),
            sourceHeight: Int(report.sourceSize.height),
            mpImageOrientation: "up",
            processedWidth: Int(report.pixelSize.width),
            processedHeight: Int(report.pixelSize.height),
            measuredFps: report.measuredFps,
            frameCount: report.frameCount,
            analysisSeconds: report.analysisSeconds,
            timing: report.timing,
            classCounts: report.classCounts,
            frameDiagnostics: exportedFrames,
            reps: report.reps,
            rejectedReps: report.rejectedReps
        )
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let data = try encoder.encode(payload)
        let jsonURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("curlcoach_diagnostics_\(stamp).json")
        try data.write(to: jsonURL, options: .atomic)
        return [jsonURL] + imageURLs
    }

    enum VideoError: LocalizedError {
        case noVideoTrack
        case cannotConfigureReader
        case cannotCreatePixelBufferPool
        case cannotAllocatePixelBuffer
        case readFailed

        var errorDescription: String? {
            switch self {
            case .noVideoTrack: return "Selected file has no video track."
            case .cannotConfigureReader: return "Could not configure video reader output."
            case .cannotCreatePixelBufferPool: return "Could not create pixel buffer pool."
            case .cannotAllocatePixelBuffer: return "Could not allocate processed pixel buffer."
            case .readFailed: return "Failed while decoding video frames."
            }
        }
    }
}
