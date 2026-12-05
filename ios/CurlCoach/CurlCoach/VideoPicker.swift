import PhotosUI
import SwiftUI
import UniformTypeIdentifiers

struct PhotoVideoPicker: UIViewControllerRepresentable {
    let onPick: (URL, String) -> Void
    let onError: (String) -> Void

    func makeCoordinator() -> Coordinator {
        Coordinator(onPick: onPick, onError: onError)
    }

    func makeUIViewController(context: Context) -> PHPickerViewController {
        var configuration = PHPickerConfiguration(photoLibrary: .shared())
        configuration.filter = .videos
        configuration.selectionLimit = 1
        configuration.preferredAssetRepresentationMode = .current
        let controller = PHPickerViewController(configuration: configuration)
        controller.delegate = context.coordinator
        return controller
    }

    func updateUIViewController(_ uiViewController: PHPickerViewController, context: Context) {}

    final class Coordinator: NSObject, PHPickerViewControllerDelegate {
        let onPick: (URL, String) -> Void
        let onError: (String) -> Void

        init(onPick: @escaping (URL, String) -> Void, onError: @escaping (String) -> Void) {
            self.onPick = onPick
            self.onError = onError
        }

        func picker(_ picker: PHPickerViewController, didFinishPicking results: [PHPickerResult]) {
            picker.dismiss(animated: true)
            guard let provider = results.first?.itemProvider else { return }
            let typeIdentifier = provider.registeredTypeIdentifiers.first(where: {
                UTType($0)?.conforms(to: .movie) == true
            }) ?? UTType.movie.identifier

            provider.loadFileRepresentation(forTypeIdentifier: typeIdentifier) { url, error in
                if let error {
                    DispatchQueue.main.async { self.onError("Could not load video: \(error.localizedDescription)") }
                    return
                }
                guard let url else {
                    DispatchQueue.main.async { self.onError("No video file was returned.") }
                    return
                }
                let displayName = url.lastPathComponent
                let tempURL = FileManager.default.temporaryDirectory
                    .appendingPathComponent("\(UUID().uuidString)_\(displayName)")
                do {
                    try FileManager.default.copyItem(at: url, to: tempURL)
                    DispatchQueue.main.async {
                        self.onPick(tempURL, displayName)
                    }
                } catch {
                    DispatchQueue.main.async {
                        self.onError("Could not copy selected video: \(error.localizedDescription)")
                    }
                }
            }
        }
    }
}
