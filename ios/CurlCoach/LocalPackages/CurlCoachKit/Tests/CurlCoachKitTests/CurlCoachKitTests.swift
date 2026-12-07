import CurlCore
import Foundation
import XCTest
@testable import CurlCoachKit

private struct Stage2ParityFixture: Decodable {
    let source_csv: String
    let model_id: String
    let class_order: [String]
    let rows: [FixtureRow]

    struct FixtureRow: Decodable {
        let combined_index: Int
        let session_id: String
        let rep_number: Int
        let arm_str: String
        let row: [String: String]
        let sklearn_predicted_class: String
        let sklearn_probabilities: [Double]
    }
}

final class CurlCoachKitStage2Tests: XCTestCase {
    private func repoRootURL() -> URL {
        // File lives at ios/CurlCoach/LocalPackages/CurlCoachKit/Tests/CurlCoachKitTests/CurlCoachKitTests.swift
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent() // CurlCoachKitTests
            .deletingLastPathComponent() // Tests
            .deletingLastPathComponent() // CurlCoachKit
            .deletingLastPathComponent() // LocalPackages
            .deletingLastPathComponent() // CurlCoach
            .deletingLastPathComponent() // ios
            .deletingLastPathComponent() // repo root
    }

    func testRetrainedModelParity20RowsFromCombined5Sessions() throws {
        let root = repoRootURL()
        let modelURL = root.appendingPathComponent("ios/CurlCoach/CurlCoach/Resources/candidate_d15_elbow025_export.json")
        let modelData = try Data(contentsOf: modelURL)
        let params = try ExportedLRParameters(modelJSON: modelData)

        XCTAssertEqual(params.featureNames.count, 15)
        XCTAssertEqual(params.classes, ["elbow", "good", "hip_swing", "spine_shoulder"])
        XCTAssertEqual(params.modelID, "candidate_d15_elbow025")
        XCTAssertEqual(params.displayName, "Retrained (experimental)")

        guard let fixtureURL = Bundle.module.url(forResource: "stage2_parity_20rows", withExtension: "json", subdirectory: "Fixtures") else {
            XCTFail("Missing stage2_parity_20rows.json fixture")
            return
        }
        let fixture = try JSONDecoder().decode(Stage2ParityFixture.self, from: Data(contentsOf: fixtureURL))
        XCTAssertEqual(fixture.rows.count, 20)
        XCTAssertEqual(fixture.class_order, params.classes)

        var maxProbDiff = 0.0
        for item in fixture.rows {
            let detailed = try params.predictDetailed(item.row)
            XCTAssertEqual(
                detailed.prediction.predictedClass,
                item.sklearn_predicted_class,
                "Label mismatch at combined_index \(item.combined_index) (\(item.session_id) rep \(item.rep_number) \(item.arm_str))"
            )
            XCTAssertEqual(detailed.prediction.probabilities.count, item.sklearn_probabilities.count)
            for idx in detailed.prediction.probabilities.indices {
                let diff = abs(detailed.prediction.probabilities[idx] - item.sklearn_probabilities[idx])
                maxProbDiff = max(maxProbDiff, diff)
                XCTAssertLessThan(
                    diff,
                    1e-6,
                    "Prob diff \(diff) exceeds 1e-6 at combined_index \(item.combined_index), class \(params.classes[idx])"
                )
            }
            XCTAssertEqual(detailed.isUnsure, detailed.topProbability < 0.60)
        }
        XCTAssertLessThan(maxProbDiff, 1e-6)
    }

    func testOriginalModelMatchesCurlCoreAndThreshold() throws {
        let root = repoRootURL()
        let origURL = root.appendingPathComponent("docs/evidence/ios_probe/lr_model_export.json")
        let origData = try Data(contentsOf: origURL)

        let coreModel = try CurlLogisticRegression(modelJSON: origData)
        let appParams = try ExportedLRParameters(
            modelJSON: origData,
            fallbackModelID: CurlModelChoice.original.modelID,
            fallbackDisplayName: CurlModelChoice.original.displayName
        )

        XCTAssertEqual(appParams.featureNames.count, 22)
        XCTAssertEqual(CurlModelChoice.defaultChoice, .retrained)
        XCTAssertEqual(ExportedLRParameters.unsureProbabilityThreshold, 0.60, accuracy: 1e-12)

        let sampleRow: [String: String] = [
            "arm": "left",
            "min_elbow_angle": "59.06",
            "max_elbow_angle": "142.83",
            "rom_elbow_angle": "83.77",
            "mean_elbow_angle": "80.95",
            "std_elbow_angle": "26.32",
            "max_upper_arm_dev": "14.02",
            "mean_upper_arm_dev": "5.92",
            "std_upper_arm_dev": "3.60",
            "max_wrist_lateral_dev": "0.06",
            "mean_wrist_lateral_dev": "0.02",
            "max_torso_dev": "14.43",
            "mean_torso_dev": "13.45",
            "std_torso_dev": "0.62",
            "max_shoulder_tilt": "1.36",
            "mean_shoulder_tilt": "0.38",
            "min_contra_elbow_angle": "82.02",
            "max_contra_elbow_angle": "128.98",
            "mean_contra_elbow_angle": "99.71",
            "max_contra_upper_arm_dev": "15.12",
            "duration_sec": "1.804",
            "rep_frames_count": "109",
        ]

        let corePred = try coreModel.predict(sampleRow)
        let appPred = try appParams.predictDetailed(sampleRow, referenceProbabilities: corePred.probabilities)
        XCTAssertEqual(appPred.prediction.predictedClass, corePred.predictedClass)
        XCTAssertLessThan(appPred.maxProbDiff, 1e-12)
        XCTAssertLessThan(appPred.marginDiff, 1e-12)
    }

    func testSettingsDefaultIsRetrainedAndPersistsSelection() throws {
        let suiteName = "CurlCoachKitTests.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suiteName)!
        defer { defaults.removePersistentDomain(forName: suiteName) }

        let store = CurlCoachSettingsStore(defaults: defaults)
        XCTAssertEqual(store.selectedModel, .retrained)
        XCTAssertEqual(store.selectedModel.displayName, "Retrained (experimental)")

        store.selectedModel = .original
        let reloaded = CurlCoachSettingsStore(defaults: defaults)
        XCTAssertEqual(reloaded.selectedModel, .original)
        XCTAssertEqual(CurlCoachSettingsStore.currentSelectedModel(defaults: defaults), .original)
    }
}
