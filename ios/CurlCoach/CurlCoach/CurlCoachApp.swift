import AVFoundation
import SwiftUI
import UIKit
import UniformTypeIdentifiers

@main
struct CurlCoachApp: App {
    @StateObject private var capture = WorkoutCapture()
    @StateObject private var videoAnalyzer = VideoFileAnalyzer()

    var body: some Scene {
        WindowGroup {
            ContentView(capture: capture, videoAnalyzer: videoAnalyzer)
                .preferredColorScheme(.light)
        }
    }
}

private enum AppMode: String, CaseIterable, Identifiable {
    case live = "Live Camera"
    case video = "Analyze Video"

    var id: String { rawValue }
}

private struct ContentView: View {
    @ObservedObject var capture: WorkoutCapture
    @ObservedObject var videoAnalyzer: VideoFileAnalyzer
    @State private var mode: AppMode = .live

    var body: some View {
        VStack(spacing: 12) {
            Text("CurlCoach")
                .font(.largeTitle.bold())

            Picker("Mode", selection: $mode) {
                ForEach(AppMode.allCases) { item in
                    Text(item.rawValue).tag(item)
                }
            }
            .pickerStyle(.segmented)

            switch mode {
            case .live:
                LiveCameraView(capture: capture)
            case .video:
                VideoAnalysisView(analyzer: videoAnalyzer)
            }
        }
        .padding()
    }
}

private struct LiveCameraView: View {
    @ObservedObject var capture: WorkoutCapture

    var body: some View {
        VStack(spacing: 16) {
            CameraPreview(session: capture.session)
                .frame(maxWidth: .infinity)
                .aspectRatio(3 / 4, contentMode: .fit)
                .clipShape(RoundedRectangle(cornerRadius: 16))
                .overlay(alignment: .bottomLeading) {
                    Text(capture.status)
                        .font(.caption.weight(.semibold))
                        .padding(8)
                        .background(.black.opacity(0.65), in: Capsule())
                        .foregroundStyle(.white)
                        .padding(12)
                }

            Text("Detected reps: \(capture.repCount)")
                .font(.title2.monospacedDigit())

            Button(capture.isRunning ? "Stop and Analyze" : "Start") {
                if capture.isRunning {
                    capture.stop()
                } else {
                    capture.start()
                }
            }
            .buttonStyle(.borderedProminent)
            .controlSize(.large)
            .disabled(capture.isPreparing)

            ScrollView {
                Text(capture.summary.isEmpty ? "Predictions will appear here after you stop." : capture.summary)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .font(.body.monospaced())
                    .textSelection(.enabled)
            }
            .frame(maxHeight: 160)

            Spacer(minLength: 0)
        }
        .task { capture.prepare() }
    }
}

private struct VideoAnalysisView: View {
    @ObservedObject var analyzer: VideoFileAnalyzer
    @State private var showingPhotoPicker = false
    @State private var showingFileImporter = false

    var body: some View {
        VStack(spacing: 14) {
            HStack(spacing: 12) {
                Button("Choose from Photos") {
                    showingPhotoPicker = true
                }
                .buttonStyle(.borderedProminent)
                .disabled(analyzer.isAnalyzing)

                Button("Choose from Files") {
                    showingFileImporter = true
                }
                .buttonStyle(.bordered)
                .disabled(analyzer.isAnalyzing)
            }

            if analyzer.isAnalyzing {
                VStack(spacing: 8) {
                    ProgressView(value: analyzer.progress)
                    Text(analyzer.status)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    Button("Cancel", role: .destructive) {
                        analyzer.cancel()
                    }
                    .buttonStyle(.bordered)
                }
                .padding(.vertical, 4)
            } else {
                Text(analyzer.status)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }

            if let report = analyzer.report {
                VideoReportView(report: report)
            } else {
                Spacer(minLength: 0)
            }
        }
        .sheet(isPresented: $showingPhotoPicker) {
            PhotoVideoPicker(
                onPick: { tempURL, displayName in
                    analyzer.analyze(temporaryFileURL: tempURL, displayName: displayName)
                },
                onError: { message in
                    analyzer.reportError(message)
                }
            )
        }
        .fileImporter(
            isPresented: $showingFileImporter,
            allowedContentTypes: [.movie, .mpeg4Movie, .quickTimeMovie]
        ) { result in
            switch result {
            case .success(let url):
                let accessed = url.startAccessingSecurityScopedResource()
                defer {
                    if accessed { url.stopAccessingSecurityScopedResource() }
                }
                let displayName = url.lastPathComponent
                let tempURL = FileManager.default.temporaryDirectory
                    .appendingPathComponent("\(UUID().uuidString)_\(displayName)")
                do {
                    try FileManager.default.copyItem(at: url, to: tempURL)
                    analyzer.analyze(temporaryFileURL: tempURL, displayName: displayName)
                } catch {
                    analyzer.reportError("Could not copy selected file: \(error.localizedDescription)")
                }
            case .failure(let error):
                analyzer.reportError("File selection failed: \(error.localizedDescription)")
            }
        }
    }
}

private struct VideoReportView: View {
    let report: VideoAnalysisReport
    @State private var shareItem: ShareFileItem?
    @State private var exportError: String?

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 14) {
                VStack(alignment: .leading, spacing: 4) {
                    Text(report.fileName)
                        .font(.headline)
                    Text(
                        String(
                            format: "Measured FPS: %.1f  •  Processed: %d×%d (Source: %d×%d)",
                            report.measuredFps,
                            Int(report.pixelSize.width),
                            Int(report.pixelSize.height),
                            Int(report.sourceSize.width),
                            Int(report.sourceSize.height)
                        )
                    )
                    .font(.caption.monospacedDigit())
                    Text(
                        String(
                            format: "Frames: %d  •  Total: %.2f s  •  Build: %@",
                            report.frameCount,
                            report.timing.totalSeconds,
                            report.timing.buildConfiguration
                        )
                    )
                    .font(.caption.monospacedDigit())
                    .foregroundStyle(.secondary)
                    Text(
                        String(
                            format: "Timing — Decode: %.2fs · Pose: %.2fs · Features: %.3fs · Classify: %.4fs · Total: %.2fs",
                            report.timing.decodeSeconds,
                            report.timing.poseSeconds,
                            report.timing.featuresSeconds,
                            report.timing.classifySeconds,
                            report.timing.totalSeconds
                        )
                    )
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(.secondary)
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(12)
                .background(Color(.secondarySystemBackground), in: RoundedRectangle(cornerRadius: 12))

                if !report.warnings.isEmpty {
                    VStack(alignment: .leading, spacing: 6) {
                        Label("Quality Warnings", systemImage: "exclamationmark.triangle.fill")
                            .font(.caption.bold())
                            .foregroundStyle(.orange)
                        ForEach(Array(report.warnings.enumerated()), id: \.offset) { _, warning in
                            Text("• \(warning)")
                                .font(.caption)
                        }
                    }
                    .padding(10)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(Color.orange.opacity(0.18), in: RoundedRectangle(cornerRadius: 10))
                }

                VStack(alignment: .leading, spacing: 6) {
                    Text("Form Classification Breakdown")
                        .font(.subheadline.bold())
                    LazyVGrid(columns: [GridItem(.flexible()), GridItem(.flexible())], spacing: 8) {
                        ForEach(report.classCounts) { item in
                            HStack {
                                Text(item.label)
                                    .font(.caption)
                                Spacer()
                                Text("\(item.count) (\(Int((item.fraction * 100).rounded()))%)")
                                    .font(.caption.bold().monospacedDigit())
                            }
                            .padding(8)
                            .background(Color(.secondarySystemBackground), in: RoundedRectangle(cornerRadius: 8))
                        }
                    }
                }

                VStack(alignment: .leading, spacing: 6) {
                    Text("Per-Rep Analysis (\(report.reps.count) Reps)")
                        .font(.subheadline.bold())
                    if report.reps.isEmpty {
                        Text("No complete repetitions detected.")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    } else {
                        ForEach(report.reps) { rep in
                            VStack(alignment: .leading, spacing: 6) {
                                HStack {
                                    VStack(alignment: .leading, spacing: 2) {
                                        Text("Rep #\(rep.repNumber) (\(rep.arm))")
                                            .font(.caption.bold())
                                        Text("\(rep.startTimeSec)s – \(rep.endTimeSec)s")
                                            .font(.caption2.monospacedDigit())
                                            .foregroundStyle(.secondary)
                                    }
                                    Spacer()
                                    if rep.isRejected {
                                        VStack(alignment: .trailing, spacing: 2) {
                                            Text("Not scored")
                                                .font(.caption.bold())
                                                .foregroundStyle(.secondary)
                                            Text(rep.plainDiscardReason.isEmpty ? rep.discardReason : rep.plainDiscardReason)
                                                .font(.caption2)
                                                .foregroundStyle(.secondary)
                                        }
                                    } else {
                                        VStack(alignment: .trailing, spacing: 2) {
                                            if rep.isUnsure {
                                                Text("Unsure (\(rep.displayClassLabel))")
                                                    .font(.caption.bold())
                                                    .foregroundStyle(.orange)
                                                Text("Top probability: \(rep.confidencePercent)% (< \(Int((VideoFileAnalyzer.unsureProbabilityThreshold * 100).rounded()))%)")
                                                    .font(.caption2.monospacedDigit())
                                                    .foregroundStyle(.orange)
                                            } else {
                                                Text(rep.displayClassLabel)
                                                    .font(.caption.bold())
                                                Text("Top probability: \(rep.confidencePercent)%")
                                                    .font(.caption2.monospacedDigit())
                                                    .foregroundStyle(.secondary)
                                            }
                                        }
                                    }
                                }

                                if !rep.isRejected && !rep.classProbabilities.isEmpty {
                                    VStack(alignment: .leading, spacing: 3) {
                                        Text("Model probabilities")
                                            .font(.caption2.bold())
                                            .foregroundStyle(.secondary)
                                        LazyVGrid(columns: [GridItem(.flexible()), GridItem(.flexible())], spacing: 4) {
                                            ForEach(rep.classProbabilities) { item in
                                                HStack {
                                                    Text(item.label)
                                                        .font(.caption2)
                                                        .foregroundStyle(.secondary)
                                                    Spacer()
                                                    Text("\(item.percent)%")
                                                        .font(.caption2.bold().monospacedDigit())
                                                }
                                            }
                                        }
                                    }
                                }

                                if !rep.isRejected && !rep.topReasons.isEmpty {
                                    VStack(alignment: .leading, spacing: 3) {
                                        Text("Why this label (top 3)")
                                            .font(.caption2.bold())
                                            .foregroundStyle(.secondary)
                                        ForEach(rep.topReasons) { reason in
                                            HStack {
                                                Text(reason.label)
                                                    .font(.caption2)
                                                    .foregroundStyle(.secondary)
                                                Spacer()
                                                Text(String(format: "%+.2f", reason.contribution))
                                                    .font(.caption2.bold().monospacedDigit())
                                            }
                                        }
                                    }
                                }
                            }
                            .padding(8)
                            .background(Color(.secondarySystemBackground), in: RoundedRectangle(cornerRadius: 8))
                        }
                    }
                }

                VStack(alignment: .leading, spacing: 6) {
                    Text("Rejected Reps (Not Scored)")
                        .font(.subheadline.bold())
                    if report.rejectedReps.isEmpty {
                        Text("None skipped. Every rep was scored by the model.")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    } else {
                        ForEach(report.rejectedReps) { rep in
                            Text("Rep #\(rep.repNumber) (\(rep.arm)): \(rep.plainReason)")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                                .frame(maxWidth: .infinity, alignment: .leading)
                                .padding(8)
                                .background(Color(.secondarySystemBackground), in: RoundedRectangle(cornerRadius: 8))
                        }
                    }
                }

                VStack(alignment: .leading, spacing: 10) {
                    HStack {
                        Text("Diagnostics")
                            .font(.subheadline.bold())
                        Spacer()
                        Button("Share JSON + Images") {
                            do {
                                let urls = try VideoFileAnalyzer.exportDiagnosticsFiles(for: report)
                                shareItem = ShareFileItem(urls: urls)
                                exportError = nil
                            } catch {
                                exportError = error.localizedDescription
                            }
                        }
                        .buttonStyle(.bordered)
                    }

                    if let exportError {
                        Text(exportError)
                            .font(.caption2)
                            .foregroundStyle(.red)
                    }

                    Text("Source orientation: \(report.sourceOrientationLabel)  •  MPImage: up")
                        .font(.caption2.monospaced())
                        .foregroundStyle(.secondary)
                    Text(String(format: "LR probability verification max diff: %.3e", report.mathVerificationMaxDiff))
                        .font(.caption2.monospacedDigit())
                        .foregroundStyle(report.mathVerificationMaxDiff > 1e-6 ? .red : .secondary)

                    ForEach(report.frameDiagnostics) { snap in
                        VStack(alignment: .leading, spacing: 6) {
                            Text(
                                String(
                                    format: "Frame #%d (%.3fs)  •  %d×%d px",
                                    snap.frameIndex,
                                    snap.timestampSec,
                                    Int(snap.pixelSize.width),
                                    Int(snap.pixelSize.height)
                                )
                            )
                            .font(.caption.bold().monospacedDigit())

                            Text(
                                "torso_dev: \(snap.torsoDevDeg.map { String(format: "%.2f°", $0) } ?? "nil")  •  shoulder_tilt: \(snap.shoulderTiltDeg.map { String(format: "%.2f°", $0) } ?? "nil")"
                            )
                            .font(.caption2.monospacedDigit())
                            .foregroundStyle(.secondary)

                            if let image = snap.annotatedImage {
                                Image(uiImage: image)
                                    .resizable()
                                    .scaledToFit()
                                    .frame(maxHeight: 260)
                                    .clipShape(RoundedRectangle(cornerRadius: 10))
                            }

                            if !snap.imageLandmarks.isEmpty {
                                VStack(alignment: .leading, spacing: 2) {
                                    Text("Image Landmarks (normalized x, y, z, vis)")
                                        .font(.caption2.bold())
                                    ForEach(snap.imageLandmarks) { lm in
                                        Text(
                                            String(
                                                format: "%@ (%d): x=%.4f y=%.4f z=%.4f vis=%.3f",
                                                lm.label, lm.id, lm.x, lm.y, lm.z, lm.visibility
                                            )
                                        )
                                        .font(.caption2.monospacedDigit())
                                    }
                                }
                            }

                            if !snap.worldLandmarks.isEmpty {
                                VStack(alignment: .leading, spacing: 2) {
                                    Text("World Landmarks (meters x, y, z, vis)")
                                        .font(.caption2.bold())
                                    ForEach(snap.worldLandmarks) { lm in
                                        Text(
                                            String(
                                                format: "%@ (%d): x=%.4f y=%.4f z=%.4f vis=%.3f",
                                                lm.label, lm.id, lm.x, lm.y, lm.z, lm.visibility
                                            )
                                        )
                                        .font(.caption2.monospacedDigit())
                                    }
                                }
                            }
                        }
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .padding(8)
                        .background(Color(.secondarySystemBackground), in: RoundedRectangle(cornerRadius: 8))
                    }

                    ForEach(report.reps) { rep in
                        DisclosureGroup("Rep #\(rep.repNumber) (\(rep.arm)) • \(rep.isRejected ? "Not scored" : "\(rep.displayClassLabel) (\(rep.confidencePercent)%)")") {
                            VStack(alignment: .leading, spacing: 3) {
                                ForEach(rep.features) { feat in
                                    Text(
                                        String(
                                            format: "%@: %@ (mean %.3f, scale %.3f)",
                                            feat.name,
                                            feat.value,
                                            feat.trainingMean,
                                            feat.trainingScale
                                        )
                                    )
                                    .font(.caption2.monospacedDigit())
                                }
                            }
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .padding(.top, 4)
                        }
                        .font(.caption)
                        .padding(8)
                        .background(Color(.secondarySystemBackground), in: RoundedRectangle(cornerRadius: 8))
                    }
                }
            }
        }
        .sheet(item: $shareItem) { item in
            ShareSheet(activityItems: item.urls)
        }
    }
}

private struct ShareFileItem: Identifiable {
    let id = UUID()
    let urls: [URL]
}

private struct ShareSheet: UIViewControllerRepresentable {
    let activityItems: [Any]

    func makeUIViewController(context: Context) -> UIActivityViewController {
        UIActivityViewController(activityItems: activityItems, applicationActivities: nil)
    }

    func updateUIViewController(_ uiViewController: UIActivityViewController, context: Context) {}
}

private struct CameraPreview: UIViewRepresentable {
    let session: AVCaptureSession

    func makeUIView(context: Context) -> PreviewView {
        let view = PreviewView()
        view.previewLayer.session = session
        view.previewLayer.videoGravity = .resizeAspectFill
        return view
    }

    func updateUIView(_ uiView: PreviewView, context: Context) {
        uiView.previewLayer.session = session
        uiView.previewLayer.connection?.videoOrientation = .portrait
    }
}

private final class PreviewView: UIView {
    override class var layerClass: AnyClass { AVCaptureVideoPreviewLayer.self }
    var previewLayer: AVCaptureVideoPreviewLayer { layer as! AVCaptureVideoPreviewLayer }
}
