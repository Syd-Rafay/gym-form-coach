import AVFoundation
import SwiftUI
import UIKit

@main
struct CurlCoachApp: App {
    @StateObject private var capture = WorkoutCapture()

    var body: some Scene {
        WindowGroup {
            ContentView(capture: capture)
                .preferredColorScheme(.light)
        }
    }
}

private struct ContentView: View {
    @ObservedObject var capture: WorkoutCapture

    var body: some View {
        VStack(spacing: 16) {
            Text("CurlCoach")
                .font(.largeTitle.bold())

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
        .padding()
        .task { capture.prepare() }
    }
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
