import Foundation

public enum CurlModelChoice: String, CaseIterable, Identifiable, Codable, Sendable {
    case original = "original"
    case retrained = "retrained"

    public static let defaultChoice: CurlModelChoice = .retrained

    public var id: String { rawValue }

    public var displayName: String {
        switch self {
        case .original: return "Original"
        case .retrained: return "Retrained (experimental)"
        }
    }

    public var resourceName: String {
        switch self {
        case .original: return "lr_model_export"
        case .retrained: return "candidate_d15_elbow025_export"
        }
    }

    public var modelID: String {
        switch self {
        case .original: return "original"
        case .retrained: return "candidate_d15_elbow025"
        }
    }
}
