import Combine
import Foundation

public final class CurlCoachSettingsStore: ObservableObject {
    public static let selectedModelDefaultsKey = "curlcoach.selected_model"
    public static let showSkeletonPreviewDefaultsKey = "curlcoach.show_skeleton_preview"

    private let defaults: UserDefaults

    @Published public var selectedModel: CurlModelChoice {
        didSet {
            defaults.set(selectedModel.rawValue, forKey: Self.selectedModelDefaultsKey)
        }
    }

    @Published public var showSkeletonPreview: Bool {
        didSet {
            defaults.set(showSkeletonPreview, forKey: Self.showSkeletonPreviewDefaultsKey)
        }
    }

    public init(defaults: UserDefaults = .standard) {
        self.defaults = defaults
        if let raw = defaults.string(forKey: Self.selectedModelDefaultsKey),
           let parsed = CurlModelChoice(rawValue: raw) {
            self.selectedModel = parsed
        } else {
            self.selectedModel = CurlModelChoice.defaultChoice
        }
        if defaults.object(forKey: Self.showSkeletonPreviewDefaultsKey) != nil {
            self.showSkeletonPreview = defaults.bool(forKey: Self.showSkeletonPreviewDefaultsKey)
        } else {
            self.showSkeletonPreview = true
        }
    }

    public static func currentSelectedModel(defaults: UserDefaults = .standard) -> CurlModelChoice {
        guard let raw = defaults.string(forKey: selectedModelDefaultsKey),
              let parsed = CurlModelChoice(rawValue: raw) else {
            return .defaultChoice
        }
        return parsed
    }

    public static func currentShowSkeletonPreview(defaults: UserDefaults = .standard) -> Bool {
        if defaults.object(forKey: showSkeletonPreviewDefaultsKey) != nil {
            return defaults.bool(forKey: showSkeletonPreviewDefaultsKey)
        }
        return true
    }
}
