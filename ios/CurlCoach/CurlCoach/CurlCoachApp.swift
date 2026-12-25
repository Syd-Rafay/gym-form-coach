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
            .preferredColorScheme(.dark)
        }
    }
}

private enum AppMode: String, CaseIterable, Identifiable {
    case video = "Analyze Video"
    case live = "Live Camera"
    case history = "History"

    var id: String { rawValue }
}

private enum CoachTheme {
    // Matches gym-form-coach/frontend/src/index.css coach tokens
    static let background = Color(red: 15 / 255, green: 17 / 255, blue: 23 / 255)
    static let surface = Color(red: 26 / 255, green: 29 / 255, blue: 39 / 255)
    static let surfaceElevated = Color(red: 34 / 255, green: 37 / 255, blue: 54 / 255)
    static let border = Color.white.opacity(0.10)

    static let green = Color(red: 0 / 255, green: 230 / 255, blue: 118 / 255)
    static let amber = Color(red: 255 / 255, green: 179 / 255, blue: 0 / 255)
    static let red = Color(red: 255 / 255, green: 82 / 255, blue: 82 / 255)
    static let purple = Color(red: 186 / 255, green: 104 / 255, blue: 200 / 255)

    static let textPrimary = Color.white.opacity(0.94)
    static let textSecondary = Color.white.opacity(0.62)
    static let textMuted = Color.white.opacity(0.42)

    static func accent(for rawClass: String, isUnsure: Bool = false) -> Color {
        if isUnsure { return amber }
        switch rawClass.lowercased() {
        case "good":
            return green
        case "elbow":
            return amber
        case "hip_swing":
            return red
        case "spine_shoulder":
            return purple
        default:
            return .gray
        }
    }
}

private struct ContentView: View {
    @ObservedObject var capture: WorkoutCapture
    @ObservedObject var videoAnalyzer: VideoFileAnalyzer
    @ObservedObject var historyStore: VideoHistoryStore
    @ObservedObject var settings: CurlCoachSettingsStore
    @State private var mode: AppMode = .video
    @State private var showingSettings = false
    @State private var showingCSVImporter = false
    @State private var showingVideoFileImporter = false

    var body: some View {
        GeometryReader { proxy in
            let compact = proxy.size.width <= 380 || proxy.size.height <= 680
            let horizontalPad: CGFloat = compact ? 14 : 18

            ZStack {
                CoachTheme.background
                    .ignoresSafeArea()

                VStack(spacing: compact ? 10 : 14) {
                    headerBar(compact: compact)

                    Picker("Mode", selection: $mode) {
                        ForEach(AppMode.allCases) { item in
                            Text(item.rawValue).tag(item)
                        }
                    }
                    .pickerStyle(.segmented)

                    Group {
                        switch mode {
                        case .video:
                            VideoAnalysisView(
                                analyzer: videoAnalyzer,
                                historyStore: historyStore,
                                settings: settings,
                                compact: compact,
                                availableHeight: proxy.size.height,
                                onChooseVideoFile: { showingVideoFileImporter = true },
                                onImportCSV: { showingCSVImporter = true }
                            )
                        case .live:
                            LiveCameraView(
                                capture: capture,
                                compact: compact,
                                availableHeight: proxy.size.height
                            )
                        case .history:
                            HistoryView(
                                historyStore: historyStore,
                                compact: compact
                            )
                        }
                    }
                    .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .top)
                }
                .padding(.horizontal, horizontalPad)
                .padding(.top, compact ? 8 : 12)
                .padding(.bottom, compact ? 8 : 12)
            }
        }
        .tint(CoachTheme.green)
        .onChange(of: settings.selectedModel) { newValue in
            capture.refreshModelSelection(newValue)
        }
        .sheet(isPresented: $showingSettings) {
            SettingsView(settings: settings)
                .preferredColorScheme(.dark)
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
        .background {
            HStack(spacing: 0) {
                Color.clear
                    .frame(width: 0, height: 0)
                    .fileImporter(
                        isPresented: $showingCSVImporter,
                        allowedContentTypes: [.commaSeparatedText, .plainText]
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
                } catch {
                    mode = .video
                    videoAnalyzer.reportError("Could not copy selected CSV: \(error.localizedDescription)")
                }
            case .failure(let error):
                mode = .video
                videoAnalyzer.reportError("CSV selection failed: \(error.localizedDescription)")

                Color.clear
                    .frame(width: 0, height: 0)
                    .fileImporter(
                        isPresented: $showingVideoFileImporter,
                        allowedContentTypes: [.movie, .mpeg4Movie, .quickTimeMovie, .video]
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
                                videoAnalyzer.analyze(
                                    temporaryFileURL: tempURL,
                                    displayName: displayName,
                                    modelChoice: settings.selectedModel,
                                    showSkeletonPreview: settings.showSkeletonPreview
                                ) { saved in
                                    historyStore.save(report: saved)
                                }
                            } catch {
                                mode = .video
                                videoAnalyzer.reportError("Could not copy selected file: \(error.localizedDescription)")
                            }
                        case .failure(let error):
                            mode = .video
                            videoAnalyzer.reportError("File selection failed: \(error.localizedDescription)")
                        }
                    }
            }
        }
    }

    @ViewBuilder
    private func headerBar(compact: Bool) -> some View {
        HStack(spacing: 8) {
            VStack(alignment: .leading, spacing: 3) {
                Text("CurlCoach")
                    .font(compact ? .title2.bold() : .title.bold())
                    .foregroundStyle(CoachTheme.textPrimary)
                    .lineLimit(1)

                HStack(spacing: 5) {
                    Circle()
                        .fill(settings.selectedModel == .retrained ? CoachTheme.amber : CoachTheme.green)
                        .frame(width: 6, height: 6)
                    Text(settings.selectedModel.displayName)
                        .font(.caption2.weight(.semibold))
                        .foregroundStyle(CoachTheme.textSecondary)
                        .lineLimit(1)
                        .minimumScaleFactor(0.75)
                }
            }

            Spacer(minLength: 4)

            Button {
                showingCSVImporter = true
            } label: {
                Label("Import CSV", systemImage: "doc.badge.plus")
                    .font(.caption.weight(.semibold))
                    .lineLimit(1)
            }
            .buttonStyle(.bordered)
            .tint(CoachTheme.textPrimary)
            .fixedSize(horizontal: true, vertical: false)
            .disabled(videoAnalyzer.isAnalyzing)

            Button {
                showingSettings = true
            } label: {
                Image(systemName: "gearshape.fill")
                    .font(.subheadline)
            }
            .buttonStyle(.bordered)
            .tint(CoachTheme.textPrimary)
            .accessibilityLabel("Settings")
        }
    }
}

private struct SettingsView: View {
    @ObservedObject var settings: CurlCoachSettingsStore
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationView {
            Form {
                Section("Form Classifier") {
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
    let compact: Bool

    var body: some View {
        let segments = SkeletonPreviewBuilder.visibleSegments(from: snapshot.landmarks)
        let maxImageHeight: CGFloat = compact ? 165 : 220
        let maxCardHeight: CGFloat = compact ? 205 : 260

        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text("Frame \(snapshot.frameIndex)")
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(CoachTheme.textSecondary)
                Spacer()
                Text("\(snapshot.landmarks.count) landmarks")
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(CoachTheme.textSecondary)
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
                            context.stroke(path, with: .color(CoachTheme.green), lineWidth: 2)
                        }
                        for point in snapshot.landmarks {
                            let center = CGPoint(x: point.x * size.width, y: point.y * size.height)
                            let dotRect = CGRect(x: center.x - 3, y: center.y - 3, width: 6, height: 6)
                            context.fill(Path(ellipseIn: dotRect), with: .color(CoachTheme.amber))
                        }
                    }
                }
                .clipShape(RoundedRectangle(cornerRadius: 8))
                .frame(maxWidth: .infinity, maxHeight: maxImageHeight)
        }
        .padding(8)
        .frame(maxWidth: .infinity)
        .frame(maxHeight: maxCardHeight)
        .background(CoachTheme.surface, in: RoundedRectangle(cornerRadius: 12))
        .overlay(
            RoundedRectangle(cornerRadius: 12)
                .stroke(CoachTheme.border, lineWidth: 1)
        )
    }
}

private struct LiveCameraView: View {
    @ObservedObject var capture: WorkoutCapture
    let compact: Bool
    let availableHeight: CGFloat

    var body: some View {
        let previewHeight = max(210, min(400, availableHeight * (compact ? 0.42 : 0.48)))

        ScrollView(showsIndicators: false) {
            VStack(spacing: compact ? 10 : 14) {
                CameraPreview(session: capture.session)
                    .frame(maxWidth: .infinity)
                    .frame(height: previewHeight)
                    .clipShape(RoundedRectangle(cornerRadius: 16))
                    .overlay(
                        RoundedRectangle(cornerRadius: 16)
                            .stroke(CoachTheme.border, lineWidth: 1)
                    )
                    .overlay(alignment: .bottomLeading) {
                        Text(capture.status)
                            .font(.caption.weight(.semibold))
                            .padding(.horizontal, 10)
                            .padding(.vertical, 6)
                            .background(.black.opacity(0.70), in: Capsule())
                            .foregroundStyle(.white)
                            .padding(10)
                    }

                HStack {
                    VStack(alignment: .leading, spacing: 2) {
                        Text("DETECTED REPS")
                            .font(.caption2.bold())
                            .foregroundStyle(CoachTheme.textSecondary)
                        Text("\(capture.repCount)")
                            .font(.system(size: compact ? 28 : 34, weight: .bold, design: .rounded).monospacedDigit())
                            .foregroundStyle(CoachTheme.textPrimary)
                    }

                    Spacer()

                    Button {
                        if capture.isRunning {
                            capture.stop()
                        } else {
                            capture.start()
                        }
                    } label: {
                        Label(
                            capture.isRunning ? "Stop & Analyze" : "Start Session",
                            systemImage: capture.isRunning ? "stop.fill" : "play.fill"
                        )
                        .font(.subheadline.bold())
                        .padding(.horizontal, 16)
                        .padding(.vertical, 10)
                    }
                    .buttonStyle(.borderedProminent)
                    .tint(capture.isRunning ? CoachTheme.red : CoachTheme.green)
                    .foregroundStyle(capture.isRunning ? Color.white : Color.black)
                    .disabled(capture.isPreparing)
                }
                .padding(12)
                .background(CoachTheme.surface, in: RoundedRectangle(cornerRadius: 14))
                .overlay(
                    RoundedRectangle(cornerRadius: 14)
                        .stroke(CoachTheme.border, lineWidth: 1)
                )

                VStack(alignment: .leading, spacing: 6) {
                    Text("Live Session Notes")
                        .font(.caption.bold())
                        .foregroundStyle(CoachTheme.textSecondary)
                    Text(capture.summary.isEmpty ? "Stand face-on with your upper body in frame, then tap Start Session." : capture.summary)
                        .font(.callout)
                        .foregroundStyle(CoachTheme.textPrimary)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
                .padding(12)
                .background(CoachTheme.surface, in: RoundedRectangle(cornerRadius: 14))
                .overlay(
                    RoundedRectangle(cornerRadius: 14)
                        .stroke(CoachTheme.border, lineWidth: 1)
                )
            }
            .padding(.bottom, 8)
        }
    }
}

private struct VideoAnalysisView: View {
    @ObservedObject var analyzer: VideoFileAnalyzer
    @ObservedObject var historyStore: VideoHistoryStore
    @ObservedObject var settings: CurlCoachSettingsStore
    let compact: Bool
    let availableHeight: CGFloat
    let onChooseVideoFile: () -> Void
    let onImportCSV: () -> Void
    @State private var showingPhotoPicker = false
    @State private var showingFileImporter = false

    var body: some View {
        VStack(spacing: compact ? 10 : 12) {
            if analyzer.isAnalyzing {
                analyzingCard
            } else if let report = analyzer.report {
                HStack(spacing: 8) {
                    Button {
                        showingPhotoPicker = true
                    } label: {
                        Label("Photos", systemImage: "photo.on.rectangle")
                            .font(.caption.weight(.semibold))
                            .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.borderedProminent)
                    .tint(CoachTheme.green)
                    .foregroundStyle(Color.black)

                    Button {
                        showingFileImporter = true
                        onChooseVideoFile()
                    } label: {
                        Label("Files", systemImage: "folder")
                            .font(.caption.weight(.semibold))
                            .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.bordered)
                    .tint(CoachTheme.textPrimary)
                }

                VideoReportView(report: report, compact: compact)
            } else {
                emptyOnboardingView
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

    @ViewBuilder
    private var analyzingCard: some View {
        ScrollView(showsIndicators: false) {
            VStack(spacing: 12) {
                VStack(alignment: .leading, spacing: 8) {
                    HStack {
                        Label("Analyzing Set", systemImage: "waveform.path.ecg")
                            .font(.subheadline.bold())
                            .foregroundStyle(CoachTheme.green)
                        Spacer()
                        Text(String(format: "%.1fs elapsed", analyzer.elapsedSeconds))
                            .font(.caption.monospacedDigit())
                            .foregroundStyle(CoachTheme.textSecondary)
                    }

                    ProgressView(value: analyzer.progress)
                        .tint(CoachTheme.green)

                    Text(analyzer.status)
                        .font(.caption)
                        .foregroundStyle(CoachTheme.textSecondary)
                }
                .padding(14)
                .background(CoachTheme.surface, in: RoundedRectangle(cornerRadius: 14))
                .overlay(
                    RoundedRectangle(cornerRadius: 14)
                        .stroke(CoachTheme.border, lineWidth: 1)
                )

                if settings.showSkeletonPreview, let preview = analyzer.extractionPreview {
                    SkeletonPreviewCard(snapshot: preview, compact: compact)
                }

                Button(role: .destructive) {
                    analyzer.cancel()
                } label: {
                    Text("Cancel")
                        .font(.subheadline.weight(.semibold))
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 6)
                }
                .buttonStyle(.bordered)
                .tint(CoachTheme.red)
            }
            .frame(maxHeight: availableHeight)
        }
    }

    @ViewBuilder
    private var emptyOnboardingView: some View {
        ScrollView(showsIndicators: false) {
            VStack(alignment: .leading, spacing: compact ? 10 : 14) {
                VStack(alignment: .leading, spacing: 4) {
                    Text("Analyze a Bicep Curl Set")
                        .font(compact ? .headline : .title3.bold())
                        .foregroundStyle(CoachTheme.textPrimary)
                    Text("Everything runs offline on your iPhone. Pick a curl clip or import a CSV export.")
                        .font(.caption)
                        .foregroundStyle(CoachTheme.textSecondary)
                }

                if analyzer.status != "Pick a curl video to analyze" {
                    Text(analyzer.status)
                        .font(.caption)
                        .foregroundStyle(analyzer.status.localizedCaseInsensitiveContains("fail") || analyzer.status.localizedCaseInsensitiveContains("error") ? CoachTheme.red : CoachTheme.amber)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .padding(10)
                        .background(CoachTheme.surface, in: RoundedRectangle(cornerRadius: 10))
                }

                Button {
                    showingPhotoPicker = true
                } label: {
                    HStack(spacing: 12) {
                        Image(systemName: "photo.on.rectangle.angled")
                            .font(.title3)
                            .foregroundStyle(.black)
                            .frame(width: 40, height: 40)
                            .background(CoachTheme.green, in: RoundedRectangle(cornerRadius: 10))
                        VStack(alignment: .leading, spacing: 2) {
                            Text("Choose from Photos")
                                .font(.subheadline.bold())
                                .foregroundStyle(CoachTheme.textPrimary)
                            Text("Select a workout video from your library")
                                .font(.caption)
                                .foregroundStyle(CoachTheme.textSecondary)
                        }
                        Spacer()
                        Image(systemName: "chevron.right")
                            .font(.caption.bold())
                            .foregroundStyle(CoachTheme.textMuted)
                    }
                    .padding(12)
                    .background(CoachTheme.surface, in: RoundedRectangle(cornerRadius: 14))
                    .overlay(
                        RoundedRectangle(cornerRadius: 14)
                            .stroke(CoachTheme.green.opacity(0.45), lineWidth: 1.2)
                    )
                }
                .buttonStyle(.plain)

                Button {
                    showingFileImporter = true
                    onChooseVideoFile()
                } label: {
                    actionRow(
                        icon: "folder.fill",
                        iconColor: .white,
                        iconBg: CoachTheme.surfaceElevated,
                        title: "Choose from Files",
                        subtitle: "Open an .mp4 or .mov clip from Files"
                    )
                }
                .buttonStyle(.plain)

                Button {
                    onImportCSV()
                } label: {
                    actionRow(
                        icon: "doc.badge.plus",
                        iconColor: CoachTheme.amber,
                        iconBg: CoachTheme.amber.opacity(0.16),
                        title: "Import CSV",
                        subtitle: "Score an exported rep-feature CSV file"
                    )
                }
                .buttonStyle(.plain)

                VStack(alignment: .leading, spacing: 6) {
                    Label("Recording Tips", systemImage: "lightbulb.fill")
                        .font(.caption.bold())
                        .foregroundStyle(CoachTheme.amber)
                    Text("Face the camera straight-on with both shoulders, elbows, and hips clearly visible.")
                        .font(.caption)
                        .foregroundStyle(CoachTheme.textSecondary)
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(12)
                .background(CoachTheme.surface, in: RoundedRectangle(cornerRadius: 14))
                .overlay(
                    RoundedRectangle(cornerRadius: 14)
                        .stroke(CoachTheme.border, lineWidth: 1)
                )
            }
            .padding(.bottom, 12)
        }
    }

    private func actionRow(
        icon: String,
        iconColor: Color,
        iconBg: Color,
        title: String,
        subtitle: String
    ) -> some View {
        HStack(spacing: 12) {
            Image(systemName: icon)
                .font(.headline)
                .foregroundStyle(iconColor)
                .frame(width: 40, height: 40)
                .background(iconBg, in: RoundedRectangle(cornerRadius: 10))
            VStack(alignment: .leading, spacing: 2) {
                Text(title)
                    .font(.subheadline.bold())
                    .foregroundStyle(CoachTheme.textPrimary)
                Text(subtitle)
                    .font(.caption)
                    .foregroundStyle(CoachTheme.textSecondary)
            }
            Spacer()
            Image(systemName: "chevron.right")
                .font(.caption.bold())
                .foregroundStyle(CoachTheme.textMuted)
        }
        .padding(12)
        .background(CoachTheme.surface, in: RoundedRectangle(cornerRadius: 14))
        .overlay(
            RoundedRectangle(cornerRadius: 14)
                .stroke(CoachTheme.border, lineWidth: 1)
        )
    }
}

private struct VideoReportView: View {
    let report: VideoAnalysisReport
    let compact: Bool
    @State private var shareItem: ShareFileItem?
    @State private var exportError: String?

    var body: some View {
        ScrollView(showsIndicators: false) {
            VStack(alignment: .leading, spacing: compact ? 10 : 14) {
                if report.source == VideoAnalysisReport.csvImportSource {
                    csvImportBanner
                }

                heroSummaryCard

                setFeedbackCard

                if !report.warnings.isEmpty {
                    warningsCard
                }

                breakdownCard

                perRepSection

                Button {
                    do {
                        let urls = try VideoFileAnalyzer.exportResultsFiles(for: report)
                        shareItem = ShareFileItem(urls: urls)
                        exportError = nil
                    } catch {
                        exportError = error.localizedDescription
                    }
                } label: {
                    Label("Export Results (JSON + CSV)", systemImage: "square.and.arrow.up")
                        .font(.subheadline.bold())
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 6)
                }
                .buttonStyle(.borderedProminent)
                .tint(CoachTheme.green)
                .foregroundStyle(Color.black)

                if let exportError {
                    Text(exportError)
                        .font(.caption2)
                        .foregroundStyle(CoachTheme.red)
                }

                Text("Evaluation Scope: \(report.scopeNote)")
                    .font(.caption2)
                    .foregroundStyle(CoachTheme.textSecondary)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(10)
                    .background(CoachTheme.surface, in: RoundedRectangle(cornerRadius: 10))

                diagnosticsDisclosure
            }
            .padding(.bottom, 12)
        }
        .sheet(item: $shareItem) { item in
            ShareSheet(activityItems: item.urls)
        }
    }

    @ViewBuilder
    private var csvImportBanner: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 8) {
                Image(systemName: "doc.text.fill")
                    .foregroundStyle(CoachTheme.amber)
                Text(VideoAnalysisReport.csvImportBannerText)
                    .font(.caption.bold())
                    .foregroundStyle(CoachTheme.textPrimary)
            }
            if let csvSummary = report.csvImportSummary {
                Text("Accepted: \(csvSummary.acceptedCount) row(s)  •  Rejected: \(csvSummary.rejectedCount) row(s)")
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(CoachTheme.textSecondary)
                if !csvSummary.rejectedRows.isEmpty {
                    VStack(alignment: .leading, spacing: 2) {
                        Text("Rejected rows:")
                            .font(.caption2.bold())
                            .foregroundStyle(CoachTheme.amber)
                        ForEach(csvSummary.rejectedRows) { rej in
                            Text("• \(rej.reason)")
                                .font(.caption2)
                                .foregroundStyle(CoachTheme.textSecondary)
                        }
                    }
                }
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(12)
        .background(CoachTheme.amber.opacity(0.14), in: RoundedRectangle(cornerRadius: 12))
        .overlay(
            RoundedRectangle(cornerRadius: 12)
                .stroke(CoachTheme.amber.opacity(0.45), lineWidth: 1)
        )
    }

    @ViewBuilder
    private var heroSummaryCard: some View {
        VStack(spacing: 8) {
            Image(systemName: "checkmark.circle.fill")
                .font(.system(size: compact ? 30 : 36))
                .foregroundStyle(CoachTheme.green)

            Text("Review Complete")
                .font(compact ? .headline : .title3.bold())
                .foregroundStyle(CoachTheme.textPrimary)

            Text("\(report.fileName) • \(report.reps.count) reps")
                .font(.caption)
                .foregroundStyle(CoachTheme.textSecondary)
                .multilineTextAlignment(.center)

            HStack(spacing: 6) {
                Text("Model: \(report.modelName)")
                    .font(.caption2.weight(.semibold))
                    .foregroundStyle(CoachTheme.textPrimary)
                    .padding(.horizontal, 8)
                    .padding(.vertical, 4)
                    .background(CoachTheme.surfaceElevated, in: Capsule())

                Text("Source: \(report.source)")
                    .font(.caption2.weight(.semibold))
                    .foregroundStyle(CoachTheme.textSecondary)
                    .padding(.horizontal, 8)
                    .padding(.vertical, 4)
                    .background(CoachTheme.surfaceElevated, in: Capsule())
            }
        }
        .frame(maxWidth: .infinity)
        .padding(compact ? 12 : 16)
        .background(CoachTheme.surface, in: RoundedRectangle(cornerRadius: 16))
        .overlay(
            RoundedRectangle(cornerRadius: 16)
                .stroke(CoachTheme.border, lineWidth: 1)
        )
    }

    @ViewBuilder
    private var setFeedbackCard: some View {
        VStack(alignment: .leading, spacing: 10) {
            Label("Coach Summary", systemImage: "sparkles")
                .font(.subheadline.bold())
                .foregroundStyle(CoachTheme.green)

            Text(report.feedback.verdict)
                .font(.callout.weight(.semibold))
                .foregroundStyle(CoachTheme.textPrimary)

            if !report.feedback.topDeviations.isEmpty {
                VStack(alignment: .leading, spacing: 6) {
                    Text("Key Differences vs. Training Good Form")
                        .font(.caption2.bold())
                        .foregroundStyle(CoachTheme.textSecondary)
                    ForEach(report.feedback.topDeviations) { dev in
                        VStack(alignment: .leading, spacing: 3) {
                            HStack {
                                Text(dev.label)
                                    .font(.caption.weight(.semibold))
                                    .foregroundStyle(CoachTheme.textPrimary)
                                Spacer()
                                Text(dev.direction.uppercased())
                                    .font(.caption2.bold())
                                    .foregroundStyle(CoachTheme.amber)
                                    .padding(.horizontal, 6)
                                    .padding(.vertical, 2)
                                    .background(CoachTheme.amber.opacity(0.16), in: Capsule())
                            }
                            Text(
                                String(
                                    format: "This set: %.4g  •  Good-form ref: %.4g",
                                    dev.setValue,
                                    dev.trainingGoodValue
                                )
                            )
                            .font(.caption2.monospacedDigit())
                            .foregroundStyle(CoachTheme.textSecondary)
                        }
                        .padding(9)
                        .background(CoachTheme.surfaceElevated, in: RoundedRectangle(cornerRadius: 10))
                    }
                    Text(report.feedback.sessionCaveat)
                        .font(.caption2)
                        .foregroundStyle(CoachTheme.textSecondary)
                }
            }

            if !report.feedback.borderlineReps.isEmpty {
                VStack(alignment: .leading, spacing: 4) {
                    Text("Unsure / Borderline (< 60% confidence)")
                        .font(.caption2.bold())
                        .foregroundStyle(CoachTheme.amber)
                    ForEach(report.feedback.borderlineReps) { item in
                        Text("• Rep #\(item.rep) (\(item.arm)): \(item.displayClassLabel) (\(item.confidencePercent)%)")
                            .font(.caption2)
                            .foregroundStyle(CoachTheme.amber)
                    }
                }
            }

            if !report.feedback.rejectedReps.isEmpty {
                VStack(alignment: .leading, spacing: 4) {
                    Text("Skipped Reps (Not Scored)")
                        .font(.caption2.bold())
                        .foregroundStyle(CoachTheme.textSecondary)
                    ForEach(report.feedback.rejectedReps) { rep in
                        Text("• Rep #\(rep.repNumber) (\(rep.arm)): \(rep.plainReason)")
                            .font(.caption2)
                            .foregroundStyle(CoachTheme.textSecondary)
                    }
                }
            }

            Text(report.feedback.caveat)
                .font(.caption2)
                .foregroundStyle(CoachTheme.textMuted)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(14)
        .background(CoachTheme.surface, in: RoundedRectangle(cornerRadius: 14))
        .overlay(
            RoundedRectangle(cornerRadius: 14)
                .stroke(CoachTheme.border, lineWidth: 1)
        )
    }

    @ViewBuilder
    private var warningsCard: some View {
        VStack(alignment: .leading, spacing: 6) {
            Label("Quality Warnings", systemImage: "exclamationmark.triangle.fill")
                .font(.caption.bold())
                .foregroundStyle(CoachTheme.amber)
            ForEach(Array(report.warnings.enumerated()), id: \.offset) { _, warning in
                Text("• \(warning)")
                    .font(.caption)
                    .foregroundStyle(CoachTheme.textPrimary)
            }
        }
        .padding(12)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(CoachTheme.amber.opacity(0.14), in: RoundedRectangle(cornerRadius: 12))
        .overlay(
            RoundedRectangle(cornerRadius: 12)
                .stroke(CoachTheme.amber.opacity(0.45), lineWidth: 1)
        )
    }

    @ViewBuilder
    private var breakdownCard: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Form Breakdown")
                .font(.subheadline.bold())
                .foregroundStyle(CoachTheme.textPrimary)

            LazyVGrid(columns: [GridItem(.flexible()), GridItem(.flexible())], spacing: 8) {
                ForEach(report.classCounts) { item in
                    let color = CoachTheme.accent(for: item.id)
                    HStack(spacing: 6) {
                        Circle()
                            .fill(color)
                            .frame(width: 8, height: 8)
                        Text(item.label)
                            .font(.caption)
                            .foregroundStyle(CoachTheme.textPrimary)
                            .lineLimit(1)
                            .minimumScaleFactor(0.75)
                        Spacer(minLength: 2)
                        Text("\(item.count) (\(Int((item.fraction * 100).rounded()))%)")
                            .font(.caption.bold().monospacedDigit())
                            .foregroundStyle(color)
                            .lineLimit(1)
                            .minimumScaleFactor(0.8)
                    }
                    .padding(10)
                    .background(CoachTheme.surface, in: RoundedRectangle(cornerRadius: 10))
                    .overlay(
                        RoundedRectangle(cornerRadius: 10)
                            .stroke(CoachTheme.border, lineWidth: 1)
                    )
                }
            }
        }
    }

    @ViewBuilder
    private var perRepSection: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Rep-by-Rep Breakdown (\(report.reps.count))")
                .font(.subheadline.bold())
                .foregroundStyle(CoachTheme.textPrimary)

            if report.reps.isEmpty {
                Text("No complete repetitions detected.")
                    .font(.caption)
                    .foregroundStyle(CoachTheme.textSecondary)
                    .padding(12)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(CoachTheme.surface, in: RoundedRectangle(cornerRadius: 12))
            } else {
                ForEach(report.reps) { rep in
                    let accent = rep.isRejected
                        ? Color.gray
                        : CoachTheme.accent(for: rep.predictedClass, isUnsure: rep.isUnsure)

                    VStack(alignment: .leading, spacing: 8) {
                        HStack(alignment: .center) {
                            VStack(alignment: .leading, spacing: 2) {
                                Text("Rep #\(rep.repNumber) • \(rep.arm.capitalized)")
                                    .font(.caption.bold())
                                    .foregroundStyle(CoachTheme.textPrimary)
                                if !rep.startTimeSec.isEmpty || !rep.endTimeSec.isEmpty {
                                    Text("\(rep.startTimeSec)s – \(rep.endTimeSec)s")
                                        .font(.caption2.monospacedDigit())
                                        .foregroundStyle(CoachTheme.textSecondary)
                                }
                            }
                            Spacer()
                            if rep.isRejected {
                                VStack(alignment: .trailing, spacing: 2) {
                                    Text("Not scored")
                                        .font(.caption.bold())
                                        .foregroundStyle(CoachTheme.textSecondary)
                                    Text(rep.plainDiscardReason.isEmpty ? rep.discardReason : rep.plainDiscardReason)
                                        .font(.caption2)
                                        .foregroundStyle(CoachTheme.textMuted)
                                }
                            } else {
                                VStack(alignment: .trailing, spacing: 2) {
                                    Text(rep.isUnsure ? "Unsure (\(rep.displayClassLabel))" : rep.displayClassLabel)
                                        .font(.caption.bold())
                                        .foregroundStyle(accent)
                                        .padding(.horizontal, 8)
                                        .padding(.vertical, 3)
                                        .background(accent.opacity(0.15), in: Capsule())
                                    Text(
                                        rep.isUnsure
                                            ? "Top probability: \(rep.confidencePercent)% (< \(Int((VideoFileAnalyzer.unsureProbabilityThreshold * 100).rounded()))%)"
                                            : "Top probability: \(rep.confidencePercent)%"
                                    )
                                    .font(.caption2.monospacedDigit())
                                    .foregroundStyle(rep.isUnsure ? CoachTheme.amber : CoachTheme.textSecondary)
                                }
                            }
                        }

                        if !rep.isRejected && !rep.classProbabilities.isEmpty {
                            VStack(alignment: .leading, spacing: 4) {
                                Text("Model probabilities")
                                    .font(.caption2.bold())
                                    .foregroundStyle(CoachTheme.textSecondary)
                                LazyVGrid(columns: [GridItem(.flexible()), GridItem(.flexible())], spacing: 4) {
                                    ForEach(rep.classProbabilities) { item in
                                        HStack {
                                            Text(item.label)
                                                .font(.caption2)
                                                .foregroundStyle(CoachTheme.textSecondary)
                                                .lineLimit(1)
                                                .minimumScaleFactor(0.75)
                                            Spacer()
                                            Text("\(item.percent)%")
                                                .font(.caption2.bold().monospacedDigit())
                                                .foregroundStyle(CoachTheme.textPrimary)
                                        }
                                    }
                                }
                            }
                        }

                        if !rep.isRejected && !rep.topReasons.isEmpty {
                            VStack(alignment: .leading, spacing: 3) {
                                Text("Why this label, not \(rep.displayRunnerUpLabel)")
                                    .font(.caption2.bold())
                                    .foregroundStyle(CoachTheme.textSecondary)
                                ForEach(rep.topReasons) { reason in
                                    HStack {
                                        Text(reason.label)
                                            .font(.caption2)
                                            .foregroundStyle(CoachTheme.textSecondary)
                                        Spacer()
                                        Text(String(format: "%+.2f", reason.contribution))
                                            .font(.caption2.bold().monospacedDigit())
                                            .foregroundStyle(CoachTheme.textPrimary)
                                    }
                                }
                            }
                        }
                    }
                    .padding(11)
                    .background(CoachTheme.surface, in: RoundedRectangle(cornerRadius: 12))
                    .overlay(
                        RoundedRectangle(cornerRadius: 12)
                            .stroke(CoachTheme.border, lineWidth: 1)
                    )
                }
            }
        }
    }

    @ViewBuilder
    private var diagnosticsDisclosure: some View {
        DisclosureGroup("Technical Diagnostics") {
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
                    .tint(CoachTheme.textPrimary)
                }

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
                    .foregroundStyle(CoachTheme.textSecondary)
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
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(CoachTheme.textSecondary)

                    Text(
                        String(
                            format: "Frames: %d  •  Timing — Decode: %.2fs · Pose: %.2fs · Features: %.3fs · Classify: %.4fs · Total: %.2fs (%@)",
                            report.frameCount,
                            report.timing.decodeSeconds,
                            report.timing.poseSeconds,
                            report.timing.featuresSeconds,
                            report.timing.classifySeconds,
                            report.timing.totalSeconds,
                            report.timing.buildConfiguration
                        )
                    )
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(CoachTheme.textSecondary)
                }

                Text("Source orientation: \(report.sourceOrientationLabel)  •  MPImage: up")
                    .font(.caption2.monospaced())
                    .foregroundStyle(CoachTheme.textSecondary)
                Text(String(format: "LR probability verification max diff: %.3e", report.mathVerificationMaxDiff))
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(report.mathVerificationMaxDiff > 1e-6 ? CoachTheme.red : CoachTheme.textSecondary)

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
                        .foregroundStyle(CoachTheme.textPrimary)

                        Text(
                            "torso_dev: \(snap.torsoDevDeg.map { String(format: "%.2f°", $0) } ?? "nil")  •  shoulder_tilt: \(snap.shoulderTiltDeg.map { String(format: "%.2f°", $0) } ?? "nil")"
                        )
                        .font(.caption2.monospacedDigit())
                        .foregroundStyle(CoachTheme.textSecondary)

                        if let image = snap.annotatedImage {
                            Image(uiImage: image)
                                .resizable()
                                .scaledToFit()
                                .frame(maxHeight: compact ? 200 : 260)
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
                    .background(CoachTheme.surfaceElevated, in: RoundedRectangle(cornerRadius: 8))
                }

                ForEach(report.reps) { rep in
                    DisclosureGroup("Rep #\(rep.repNumber) (\(rep.arm)) • \(rep.isRejected ? "Not scored" : "\(rep.displayClassLabel) (\(rep.confidencePercent)%)")") {
                        VStack(alignment: .leading, spacing: 3) {
                            Text("\(rep.qualityFlagLabel): \(rep.qualityStatus.isEmpty ? "NONE" : rep.qualityStatus)\(rep.qualityFaults.isEmpty ? "" : " — \(rep.qualityFaults)")")
                                .font(.caption2.monospaced())
                                .foregroundStyle(CoachTheme.textSecondary)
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
                    .background(CoachTheme.surfaceElevated, in: RoundedRectangle(cornerRadius: 8))
                }
            }
            .padding(.top, 6)
        }
        .font(.subheadline.bold())
        .foregroundStyle(CoachTheme.textPrimary)
        .padding(12)
        .background(CoachTheme.surface, in: RoundedRectangle(cornerRadius: 12))
        .overlay(
            RoundedRectangle(cornerRadius: 12)
                .stroke(CoachTheme.border, lineWidth: 1)
        )
    }
}

private struct HistoryView: View {
    @ObservedObject var historyStore: VideoHistoryStore
    let compact: Bool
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
        ScrollView(showsIndicators: false) {
            VStack(alignment: .leading, spacing: 12) {
                VStack(alignment: .leading, spacing: 2) {
                    Text("Workout History")
                        .font(.headline)
                        .foregroundStyle(CoachTheme.textPrimary)
                    Text("Saved locally on this phone. Tap a session to open its summary.")
                        .font(.caption)
                        .foregroundStyle(CoachTheme.textSecondary)
                }

                if let error = historyStore.storageError {
                    Text(error)
                        .font(.caption)
                        .foregroundStyle(CoachTheme.red)
                }

                HStack(spacing: 8) {
                    statBox(title: "TOTAL REPS", value: "\(totalReps)", accent: CoachTheme.textPrimary)
                    statBox(title: "GOOD FORM", value: "\(goodSharePercent)%", accent: CoachTheme.green)
                    statBox(title: "SAVED RUNS", value: "\(historyStore.runs.count)", accent: CoachTheme.textPrimary)
                }

                if historyStore.runs.isEmpty {
                    Text("No sessions saved yet. Analyze a video or import a CSV to see your sets here.")
                        .font(.caption)
                        .foregroundStyle(CoachTheme.textSecondary)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .padding(14)
                        .background(CoachTheme.surface, in: RoundedRectangle(cornerRadius: 12))
                        .overlay(
                            RoundedRectangle(cornerRadius: 12)
                                .stroke(CoachTheme.border, lineWidth: 1)
                        )
                } else {
                    HStack {
                        Text("Saved Runs")
                            .font(.subheadline.bold())
                            .foregroundStyle(CoachTheme.textPrimary)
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
                                VStack(alignment: .leading, spacing: 4) {
                                    Text(run.fileName)
                                        .font(.caption.bold())
                                        .foregroundStyle(CoachTheme.textPrimary)
                                        .lineLimit(1)
                                    Text("Model: \(run.modelName)  •  Source: \(run.source)")
                                        .font(.caption2)
                                        .foregroundStyle(CoachTheme.textSecondary)
                                        .lineLimit(1)
                                        .minimumScaleFactor(0.8)
                                    Text(run.analyzedAt.formatted(date: .abbreviated, time: .shortened))
                                        .font(.caption2)
                                        .foregroundStyle(CoachTheme.textMuted)
                                    Text(
                                        run.rejectedReps.isEmpty
                                            ? "\(good) / \(scored) good form reps"
                                            : "\(run.rejectedReps.count) reps not scored"
                                    )
                                    .font(.caption2.weight(.semibold))
                                    .foregroundStyle(CoachTheme.green)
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
                            .tint(CoachTheme.red)
                        }
                        .padding(11)
                        .background(CoachTheme.surface, in: RoundedRectangle(cornerRadius: 12))
                        .overlay(
                            RoundedRectangle(cornerRadius: 12)
                                .stroke(CoachTheme.border, lineWidth: 1)
                        )
                    }
                }
            }
            .padding(.bottom, 12)
        }
        .sheet(item: $selectedRun) { run in
            NavigationView {
                ZStack {
                    CoachTheme.background.ignoresSafeArea()
                    VideoReportView(report: run.toReport(), compact: compact)
                        .padding()
                }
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
            .preferredColorScheme(.dark)
        }
    }

    private func statBox(title: String, value: String, accent: Color) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            Text(title)
                .font(.caption2)
                .foregroundStyle(CoachTheme.textSecondary)
                .lineLimit(1)
                .minimumScaleFactor(0.70)
            Text(value)
                .font(.title3.bold().monospacedDigit())
                .foregroundStyle(accent)
                .lineLimit(1)
                .minimumScaleFactor(0.8)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(compact ? 8 : 10)
        .background(CoachTheme.surface, in: RoundedRectangle(cornerRadius: 12))
        .overlay(
            RoundedRectangle(cornerRadius: 12)
                .stroke(CoachTheme.border, lineWidth: 1)
        )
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
