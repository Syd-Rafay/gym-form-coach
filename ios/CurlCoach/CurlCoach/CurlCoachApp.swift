import AVFoundation
import CurlCoachKit
import SwiftUI
import UIKit
import UniformTypeIdentifiers

@main
struct CurlCoachApp: App {
    @StateObject private var capture = WorkoutCapture()
    @StateObject private var videoAnalyzer = VideoFileAnalyzer()
    @StateObject private var historyStore = VideoHistoryStore()
    @StateObject private var settings = CurlCoachSettingsStore()

    var body: some Scene {
        WindowGroup {
            ContentView(
                capture: capture,
                videoAnalyzer: videoAnalyzer,
                historyStore: historyStore,
                settings: settings
            )
            .preferredColorScheme(.light)
        }
    }
}

private enum AppMode: String, CaseIterable, Identifiable {
    case live = "Live Camera"
    case video = "Analyze Video"
    case history = "History"

    var id: String { rawValue }
}

private struct ContentView: View {
    @ObservedObject var capture: WorkoutCapture
    @ObservedObject var videoAnalyzer: VideoFileAnalyzer
    @ObservedObject var historyStore: VideoHistoryStore
    @ObservedObject var settings: CurlCoachSettingsStore
    @State private var mode: AppMode = .live
    @State private var showingSettings = false
    @State private var showingCSVImporter = false

    var body: some View {
        VStack(spacing: 12) {
            HStack(spacing: 8) {
                VStack(alignment: .leading, spacing: 2) {
                    Text("CurlCoach")
                        .font(.largeTitle.bold())
                    Text("Model: \(settings.selectedModel.displayName)")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                Spacer()
                Button {
                    showingCSVImporter = true
                } label: {
                    Label("Import CSV", systemImage: "doc.badge.plus")
                        .font(.caption.weight(.semibold))
                }
                .buttonStyle(.bordered)
                .disabled(videoAnalyzer.isAnalyzing)

                Button {
                    showingSettings = true
                } label: {
                    Image(systemName: "gearshape")
                        .font(.subheadline)
                }
                .buttonStyle(.bordered)
                .accessibilityLabel("Settings")
            }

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
                VideoAnalysisView(analyzer: videoAnalyzer, historyStore: historyStore, settings: settings)
            case .history:
                HistoryView(historyStore: historyStore)
            }
        }
        .padding()
        .onChange(of: settings.selectedModel) { newValue in
            capture.refreshModelSelection(newValue)
        }
        .sheet(isPresented: $showingSettings) {
            SettingsView(settings: settings)
        }
        .fileImporter(
            isPresented: $showingCSVImporter,
            allowedContentTypes: [.commaSeparatedText]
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
                    mode = .video
                    videoAnalyzer.importCSV(
                        temporaryFileURL: tempURL,
                        displayName: displayName,
                        modelChoice: settings.selectedModel
                    ) { saved in
                        historyStore.save(report: saved)
                    }
                } catch {
                    mode = .video
                    videoAnalyzer.reportError("Could not copy selected CSV: \(error.localizedDescription)")
                }
            case .failure(let error):
                mode = .video
                videoAnalyzer.reportError("CSV selection failed: \(error.localizedDescription)")
            }
        }
    }
}

private struct SettingsView: View {
    @ObservedObject var settings: CurlCoachSettingsStore
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationView {
            Form {
                Section("Model") {
                    Picker("Model", selection: $settings.selectedModel) {
                        ForEach(CurlModelChoice.allCases) { choice in
                            Text(choice.displayName).tag(choice)
                        }
                    }
                    Text("Original uses the 22-feature baseline export. Retrained (experimental) uses the 15-feature candidate_d15_elbow025 export.")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }

                Section("Extraction Preview") {
                    Toggle("Show skeleton preview", isOn: $settings.showSkeletonPreview)
                    Text("Displays the current downscaled frame (<= 480 px wide) and detected landmarks while extracting frames; display-only.")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }
            .navigationTitle("Settings")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button("Done") {
                        dismiss()
                    }
                }
            }
        }
    }
}

private struct SkeletonPreviewCard: View {
    let snapshot: ExtractionPreviewSnapshot

    var body: some View {
        let segments = SkeletonPreviewBuilder.visibleSegments(from: snapshot.landmarks)
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text("Frame \(snapshot.frameIndex)")
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(.secondary)
                Spacer()
                Text("\(snapshot.landmarks.count) landmarks")
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(.secondary)
            }
            Image(uiImage: snapshot.image)
                .resizable()
                .scaledToFit()
                .overlay {
                    Canvas { context, size in
                        guard size.width > 0, size.height > 0 else { return }
                        for segment in segments {
                            var path = Path()
                            path.move(to: CGPoint(
                                x: segment.start.x * size.width,
                                y: segment.start.y * size.height
                            ))
                            path.addLine(to: CGPoint(
                                x: segment.end.x * size.width,
                                y: segment.end.y * size.height
                            ))
                            context.stroke(path, with: .color(.green), lineWidth: 2)
                        }
                        for point in snapshot.landmarks {
                            let center = CGPoint(x: point.x * size.width, y: point.y * size.height)
                            let dotRect = CGRect(x: center.x - 3, y: center.y - 3, width: 6, height: 6)
                            context.fill(Path(ellipseIn: dotRect), with: .color(.yellow))
                        }
                    }
                }
                .clipShape(RoundedRectangle(cornerRadius: 8))
                .frame(maxWidth: .infinity, maxHeight: 220)
        }
        .padding(8)
        .frame(maxWidth: .infinity)
        .frame(maxHeight: 260)
        .background(Color(.secondarySystemBackground))
        .cornerRadius(10)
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
    @ObservedObject var historyStore: VideoHistoryStore
    @ObservedObject var settings: CurlCoachSettingsStore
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
                    HStack {
                        Text(analyzer.status)
                        Spacer()
                        Text(String(format: "%.1fs elapsed", analyzer.elapsedSeconds))
                            .monospacedDigit()
                    }
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    if settings.showSkeletonPreview, let preview = analyzer.extractionPreview {
                        SkeletonPreviewCard(snapshot: preview)
                    }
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
                    analyzer.analyze(
                        temporaryFileURL: tempURL,
                        displayName: displayName,
                        modelChoice: settings.selectedModel,
                        showSkeletonPreview: settings.showSkeletonPreview
                    ) { saved in
                        historyStore.save(report: saved)
                    }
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
                    analyzer.analyze(
                        temporaryFileURL: tempURL,
                        displayName: displayName,
                        modelChoice: settings.selectedModel,
                        showSkeletonPreview: settings.showSkeletonPreview
                    ) { saved in
                        historyStore.save(report: saved)
                    }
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
                if report.source == VideoAnalysisReport.csvImportSource {
                    VStack(alignment: .leading, spacing: 6) {
                        HStack(spacing: 8) {
                            Image(systemName: "doc.text.fill")
                                .foregroundStyle(.orange)
                            Text(VideoAnalysisReport.csvImportBannerText)
                                .font(.caption.bold())
                        }
                        if let csvSummary = report.csvImportSummary {
                            Text("Accepted: \(csvSummary.acceptedCount) row(s)  •  Rejected: \(csvSummary.rejectedCount) row(s)")
                                .font(.caption2.monospacedDigit())
                                .foregroundStyle(.secondary)
                            if !csvSummary.rejectedRows.isEmpty {
                                VStack(alignment: .leading, spacing: 2) {
                                    Text("Rejected rows:")
                                        .font(.caption2.bold())
                                        .foregroundStyle(.orange)
                                    ForEach(csvSummary.rejectedRows) { rej in
                                        Text("• \(rej.reason)")
                                            .font(.caption2)
                                            .foregroundStyle(.secondary)
                                    }
                                }
                            }
                        }
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(10)
                    .background(Color.orange.opacity(0.16), in: RoundedRectangle(cornerRadius: 10))
                }

                VStack(alignment: .leading, spacing: 4) {
                    Text("Review Complete")
                        .font(.title3.bold())
                    Text("\(report.fileName) • \(report.reps.count) reps detected")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    Text("Model: \(report.modelName)  •  Source: \(report.source)")
                        .font(.caption.weight(.semibold))
                        .foregroundStyle(.secondary)
                    if report.source == VideoAnalysisReport.csvImportSource {
                        Text(
                            String(
                                format: "Timing — Classify: %.4fs · Total: %.3fs  •  Build: %@",
                                report.timing.classifySeconds,
                                report.timing.totalSeconds,
                                report.timing.buildConfiguration
                            )
                        )
                        .font(.caption2.monospacedDigit())
                        .foregroundStyle(.secondary)
                    } else {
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
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(12)
                .background(Color(.secondarySystemBackground), in: RoundedRectangle(cornerRadius: 12))

                Text("Evaluation Scope: \(report.scopeNote)")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(10)
                    .background(Color(.secondarySystemBackground), in: RoundedRectangle(cornerRadius: 10))

                VStack(alignment: .leading, spacing: 10) {
                    Text("Set Feedback")
                        .font(.subheadline.bold())

                    VStack(alignment: .leading, spacing: 4) {
                        Text("Set Verdict")
                            .font(.caption2.bold())
                            .foregroundStyle(.secondary)
                        Text(report.feedback.verdict)
                            .font(.caption.weight(.medium))
                    }

                    if !report.feedback.topDeviations.isEmpty {
                        VStack(alignment: .leading, spacing: 6) {
                            Text("Key Differences vs. Training Good Form")
                                .font(.caption2.bold())
                                .foregroundStyle(.secondary)
                            ForEach(report.feedback.topDeviations) { dev in
                                VStack(alignment: .leading, spacing: 2) {
                                    HStack {
                                        Text(dev.label)
                                            .font(.caption.weight(.medium))
                                        Spacer()
                                        Text(dev.direction.uppercased())
                                            .font(.caption2.bold())
                                            .foregroundStyle(.secondary)
                                    }
                                    Text(
                                        String(
                                            format: "this set: %.4g, training good reps: %.4g",
                                            dev.setValue,
                                            dev.trainingGoodValue
                                        )
                                    )
                                    .font(.caption2.monospacedDigit())
                                    .foregroundStyle(.secondary)
                                }
                                .padding(8)
                                .background(Color(.tertiarySystemBackground), in: RoundedRectangle(cornerRadius: 8))
                            }
                            Text(report.feedback.sessionCaveat)
                                .font(.caption2)
                                .foregroundStyle(.secondary)
                        }
                    }

                    VStack(alignment: .leading, spacing: 4) {
                        Text("Borderline Reps (< 60% confidence)")
                            .font(.caption2.bold())
                            .foregroundStyle(.secondary)
                        if report.feedback.borderlineReps.isEmpty {
                            Text("None detected (all reps had ≥ 60% confidence)")
                                .font(.caption2)
                                .foregroundStyle(.secondary)
                        } else {
                            ForEach(report.feedback.borderlineReps) { item in
                                Text("Rep #\(item.rep) (\(item.arm)): \(item.predictedClass) (\(item.confidencePercent)%)")
                                    .font(.caption2)
                                    .foregroundStyle(.orange)
                            }
                        }
                    }

                    VStack(alignment: .leading, spacing: 4) {
                        Text("Rejected Reps (Not Scored)")
                            .font(.caption2.bold())
                            .foregroundStyle(.secondary)
                        if report.feedback.rejectedReps.isEmpty {
                            Text("None skipped. Every rep was scored by the model.")
                                .font(.caption2)
                                .foregroundStyle(.secondary)
                        } else {
                            ForEach(report.feedback.rejectedReps) { rep in
                                Text("Rep #\(rep.repNumber) (\(rep.arm)): \(rep.plainReason)")
                                    .font(.caption2)
                                    .foregroundStyle(.secondary)
                            }
                        }
                    }

                    Text(report.feedback.caveat)
                        .font(.caption2)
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
                                        Text("Why this label, not \(rep.displayRunnerUpLabel)")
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

                HStack(spacing: 10) {
                    Button("Export Results (JSON + CSV)") {
                        do {
                            let urls = try VideoFileAnalyzer.exportResultsFiles(for: report)
                            shareItem = ShareFileItem(urls: urls)
                            exportError = nil
                        } catch {
                            exportError = error.localizedDescription
                        }
                    }
                    .buttonStyle(.borderedProminent)
                }

                if let exportError {
                    Text(exportError)
                        .font(.caption2)
                        .foregroundStyle(.red)
                }

                DisclosureGroup("Diagnostics") {
                    VStack(alignment: .leading, spacing: 10) {
                        HStack {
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
                                Text("\(rep.qualityFlagLabel): \(rep.qualityStatus.isEmpty ? "NONE" : rep.qualityStatus)\(rep.qualityFaults.isEmpty ? "" : " — \(rep.qualityFaults)")")
                                    .font(.caption2.monospaced())
                                    .foregroundStyle(.secondary)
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
                .font(.subheadline.bold())
                .padding(12)
                .background(Color(.secondarySystemBackground), in: RoundedRectangle(cornerRadius: 12))
            }
        }
        .sheet(item: $shareItem) { item in
            ShareSheet(activityItems: item.urls)
        }
    }
}

private struct HistoryView: View {
    @ObservedObject var historyStore: VideoHistoryStore
    @State private var selectedRun: SavedVideoAnalysisRun?

    private var totalReps: Int {
        historyStore.runs.reduce(0) { $0 + $1.reps.count }
    }

    private var totalScoredReps: Int {
        historyStore.runs.reduce(0) { acc, run in
            acc + run.reps.filter { !$0.isRejected }.count
        }
    }

    private var totalGoodReps: Int {
        historyStore.runs.reduce(0) { acc, run in
            acc + (run.classCounts.first(where: { $0.id == "good" })?.count ?? 0)
        }
    }

    private var goodSharePercent: Int {
        guard totalScoredReps > 0 else { return 0 }
        return Int((Double(totalGoodReps) / Double(totalScoredReps) * 100).rounded())
    }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 14) {
                VStack(alignment: .leading, spacing: 2) {
                    Text("Workout History & Saved Runs")
                        .font(.headline)
                    Text("Saved locally on this phone (no network). Tap a run to open Set Summary.")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }

                if let error = historyStore.storageError {
                    Text(error)
                        .font(.caption)
                        .foregroundStyle(.red)
                }

                HStack(spacing: 8) {
                    VStack(alignment: .leading, spacing: 2) {
                        Text("TOTAL REPS")
                            .font(.caption2)
                            .foregroundStyle(.secondary)
                        Text("\(totalReps)")
                            .font(.title3.bold().monospacedDigit())
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(10)
                    .background(Color(.secondarySystemBackground), in: RoundedRectangle(cornerRadius: 10))

                    VStack(alignment: .leading, spacing: 2) {
                        Text("GOOD FORM")
                            .font(.caption2)
                            .foregroundStyle(.secondary)
                        Text("\(goodSharePercent)%")
                            .font(.title3.bold().monospacedDigit())
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(10)
                    .background(Color(.secondarySystemBackground), in: RoundedRectangle(cornerRadius: 10))

                    VStack(alignment: .leading, spacing: 2) {
                        Text("SAVED RUNS")
                            .font(.caption2)
                            .foregroundStyle(.secondary)
                        Text("\(historyStore.runs.count)")
                            .font(.title3.bold().monospacedDigit())
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(10)
                    .background(Color(.secondarySystemBackground), in: RoundedRectangle(cornerRadius: 10))
                }

                if historyStore.runs.isEmpty {
                    Text("No workout runs recorded yet. Analyze a video to save runs here.")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .padding(12)
                        .background(Color(.secondarySystemBackground), in: RoundedRectangle(cornerRadius: 12))
                } else {
                    HStack {
                        Text("Saved Evaluation Runs")
                            .font(.subheadline.bold())
                        Spacer()
                        Button("Clear All", role: .destructive) {
                            historyStore.clearAll()
                        }
                        .font(.caption)
                    }

                    ForEach(historyStore.runs) { run in
                        let good = run.classCounts.first(where: { $0.id == "good" })?.count ?? 0
                        let scored = run.reps.filter { !$0.isRejected }.count
                        HStack {
                            Button {
                                selectedRun = run
                            } label: {
                                VStack(alignment: .leading, spacing: 3) {
                                    Text(run.fileName)
                                        .font(.caption.bold())
                                        .foregroundStyle(.primary)
                                    Text("Model: \(run.modelName)  •  Source: \(run.source)")
                                        .font(.caption2)
                                        .foregroundStyle(.secondary)
                                    Text(run.analyzedAt.formatted(date: .abbreviated, time: .shortened))
                                        .font(.caption2)
                                        .foregroundStyle(.secondary)
                                    Text(
                                        run.rejectedReps.isEmpty
                                            ? "\(good) / \(scored) good form reps"
                                            : "\(run.rejectedReps.count) reps not scored"
                                    )
                                    .font(.caption2)
                                    .foregroundStyle(.secondary)
                                }
                                .frame(maxWidth: .infinity, alignment: .leading)
                            }
                            .buttonStyle(.plain)

                            Button(role: .destructive) {
                                historyStore.delete(id: run.id)
                            } label: {
                                Image(systemName: "trash")
                                    .font(.caption)
                            }
                            .buttonStyle(.borderless)
                        }
                        .padding(10)
                        .background(Color(.secondarySystemBackground), in: RoundedRectangle(cornerRadius: 10))
                    }
                }
            }
        }
        .sheet(item: $selectedRun) { run in
            NavigationView {
                VideoReportView(report: run.toReport())
                    .padding()
                    .navigationTitle("Set Summary")
                    .navigationBarTitleDisplayMode(.inline)
                    .toolbar {
                        ToolbarItem(placement: .cancellationAction) {
                            Button("Close") {
                                selectedRun = nil
                            }
                        }
                    }
            }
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
