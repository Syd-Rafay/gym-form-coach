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

    func testStage3CSVImport4RowFixtureParsesAndScoresIdentically() throws {
        guard let csvURL = Bundle.module.url(forResource: "stage3_phone_export_4rows", withExtension: "csv", subdirectory: "Fixtures") else {
            XCTFail("Missing stage3_phone_export_4rows.csv fixture")
            return
        }
        let csvText = try String(contentsOf: csvURL, encoding: .utf8)
        let parsed = try ImportedCSVParser.parse(csvText: csvText)

        XCTAssertEqual(parsed.headerColumns.count, 38)
        XCTAssertEqual(parsed.duplicateColumnNames, ["arm"])
        XCTAssertEqual(parsed.accepted.count, 4)
        XCTAssertEqual(parsed.rejected.count, 0)

        let root = repoRootURL()
        let retrainedParams = try ExportedLRParameters(
            modelJSON: Data(contentsOf: root.appendingPathComponent("ios/CurlCoach/CurlCoach/Resources/candidate_d15_elbow025_export.json"))
        )
        let originalData = try Data(contentsOf: root.appendingPathComponent("docs/evidence/ios_probe/lr_model_export.json"))
        let originalCore = try CurlLogisticRegression(modelJSON: originalData)
        let originalApp = try ExportedLRParameters(
            modelJSON: originalData,
            fallbackModelID: CurlModelChoice.original.modelID,
            fallbackDisplayName: CurlModelChoice.original.displayName
        )

        // Expected direct feature dicts matching the 4 rows from data/proper_curls_output & data/elbow_faulty_output
        let expectedDirectRows: [[String: String]] = [
            [
                "arm": "left", "min_elbow_angle": "59.06", "max_elbow_angle": "142.83", "rom_elbow_angle": "83.77",
                "mean_elbow_angle": "80.95", "std_elbow_angle": "26.32", "max_upper_arm_dev": "14.02",
                "mean_upper_arm_dev": "5.92", "std_upper_arm_dev": "3.60", "max_wrist_lateral_dev": "0.06",
                "mean_wrist_lateral_dev": "0.02", "max_torso_dev": "14.43", "mean_torso_dev": "13.45",
                "std_torso_dev": "0.62", "max_shoulder_tilt": "1.36", "mean_shoulder_tilt": "0.38",
                "min_contra_elbow_angle": "82.02", "max_contra_elbow_angle": "128.98", "mean_contra_elbow_angle": "99.71",
                "max_contra_upper_arm_dev": "15.12", "duration_sec": "1.804", "rep_frames_count": "109",
            ],
            [
                "arm": "right", "min_elbow_angle": "82.02", "max_elbow_angle": "161.06", "rom_elbow_angle": "79.03",
                "mean_elbow_angle": "108.90", "std_elbow_angle": "22.61", "max_upper_arm_dev": "15.60",
                "mean_upper_arm_dev": "9.65", "std_upper_arm_dev": "4.29", "max_wrist_lateral_dev": "0.06",
                "mean_wrist_lateral_dev": "0.02", "max_torso_dev": "14.43", "mean_torso_dev": "13.55",
                "std_torso_dev": "0.61", "max_shoulder_tilt": "1.36", "mean_shoulder_tilt": "0.45",
                "min_contra_elbow_angle": "59.06", "max_contra_elbow_angle": "176.05", "mean_contra_elbow_angle": "94.88",
                "max_contra_upper_arm_dev": "14.02", "duration_sec": "2.188", "rep_frames_count": "132",
            ],
            [
                "arm": "left", "min_elbow_angle": "62.69", "max_elbow_angle": "138.99", "rom_elbow_angle": "76.29",
                "mean_elbow_angle": "86.94", "std_elbow_angle": "24.18", "max_upper_arm_dev": "36.45",
                "mean_upper_arm_dev": "33.80", "std_upper_arm_dev": "3.13", "max_wrist_lateral_dev": "0.09",
                "mean_wrist_lateral_dev": "0.05", "max_torso_dev": "13.93", "mean_torso_dev": "12.93",
                "std_torso_dev": "0.49", "max_shoulder_tilt": "1.23", "mean_shoulder_tilt": "0.62",
                "min_contra_elbow_angle": "73.10", "max_contra_elbow_angle": "128.42", "mean_contra_elbow_angle": "90.79",
                "max_contra_upper_arm_dev": "45.70", "duration_sec": "1.085", "rep_frames_count": "66",
            ],
            [
                "arm": "right", "min_elbow_angle": "73.10", "max_elbow_angle": "137.36", "rom_elbow_angle": "64.26",
                "mean_elbow_angle": "94.41", "std_elbow_angle": "19.48", "max_upper_arm_dev": "45.70",
                "mean_upper_arm_dev": "40.77", "std_upper_arm_dev": "4.24", "max_wrist_lateral_dev": "0.12",
                "mean_wrist_lateral_dev": "0.06", "max_torso_dev": "13.98", "mean_torso_dev": "13.00",
                "std_torso_dev": "0.53", "max_shoulder_tilt": "1.23", "mean_shoulder_tilt": "0.64",
                "min_contra_elbow_angle": "62.69", "max_contra_elbow_angle": "150.64", "mean_contra_elbow_angle": "91.83",
                "max_contra_upper_arm_dev": "36.45", "duration_sec": "1.185", "rep_frames_count": "72",
            ],
        ]

        for (parsedRow, directRow) in zip(parsed.accepted, expectedDirectRows) {
            // 1. Retrained parity
            let fromCSVRetrained = try retrainedParams.predictDetailed(parsedRow.featureRow)
            let fromDirectRetrained = try retrainedParams.predictDetailed(directRow)
            XCTAssertEqual(fromCSVRetrained.prediction.predictedClass, fromDirectRetrained.prediction.predictedClass)
            for idx in fromCSVRetrained.prediction.probabilities.indices {
                XCTAssertLessThan(
                    abs(fromCSVRetrained.prediction.probabilities[idx] - fromDirectRetrained.prediction.probabilities[idx]),
                    1e-12
                )
            }

            // 2. Original parity vs CurlCore
            let fromCore = try originalCore.predict(directRow)
            let fromCSVOrig = try originalApp.predictDetailed(parsedRow.featureRow, referenceProbabilities: fromCore.probabilities)
            XCTAssertEqual(fromCSVOrig.prediction.predictedClass, fromCore.predictedClass)
            XCTAssertLessThan(fromCSVOrig.maxProbDiff, 1e-12)
        }
    }

    func testStage3CSVImportRejectsNaNAndMissingColumnsAndIgnoresGroundTruth() throws {
        guard let csvURL = Bundle.module.url(forResource: "stage3_phone_export_4rows", withExtension: "csv", subdirectory: "Fixtures") else {
            XCTFail("Missing stage3_phone_export_4rows.csv fixture")
            return
        }
        let lines = try String(contentsOf: csvURL, encoding: .utf8)
            .split(whereSeparator: \.isNewline)
            .map(String.init)
        XCTAssertGreaterThanOrEqual(lines.count, 3)

        // Add a ground_truth column (must be ignored), inject NaN on row 2 and conflicting duplicate arm on row 3, keep row 4 valid
        let headerWithTruth = lines[0] + ",true_class"
        let row2NaN = lines[1].replacingOccurrences(of: ",13.45,", with: ",NaN,") + ",good"
        let row3Conflict = lines[2].replacingOccurrences(of: "1,right,", with: "1,left,") + ",good"
        let row4Valid = lines[3] + ",elbow"
        let malformedCSV = [headerWithTruth, row2NaN, row3Conflict, row4Valid].joined(separator: "\n")

        let parsed = try ImportedCSVParser.parse(csvText: malformedCSV)
        XCTAssertEqual(parsed.accepted.count, 1)
        XCTAssertEqual(parsed.rejected.count, 2)
        XCTAssertTrue(parsed.rejected[0].invalidColumns.contains("mean_torso_dev"))
        XCTAssertTrue(parsed.rejected[1].invalidColumns.contains("arm"))
        XCTAssertNil(parsed.accepted[0].featureRow["true_class"])

        // Missing required column -> throws CSVImportError.missingRequiredColumns
        let brokenHeader = lines[0].replacingOccurrences(of: ",duration_sec,", with: ",")
        XCTAssertThrowsError(try ImportedCSVParser.parse(csvText: [brokenHeader, lines[1]].joined(separator: "\n"))) { error in
            XCTAssertEqual(error as? CSVImportError, .missingRequiredColumns(["duration_sec"]))
        }
    }

    func testStage4SkeletonPreviewBuilderSizeVisibilitySegmentsAndThrottle() {
        // Preview image dimensions never exceed 480px width and preserve aspect ratio
        let portrait = SkeletonPreviewBuilder.previewSize(for: CGSize(width: 1080, height: 1920))
        XCTAssertEqual(portrait.width, 480)
        XCTAssertEqual(portrait.height, 853)
        let small = SkeletonPreviewBuilder.previewSize(for: CGSize(width: 360, height: 640))
        XCTAssertEqual(small, CGSize(width: 360, height: 640))
        let landscape = SkeletonPreviewBuilder.previewSize(for: CGSize(width: 1920, height: 1080))
        XCTAssertEqual(landscape, CGSize(width: 480, height: 270))

        // Only detected landmarks with visibility >= 0.7 and finite in-bounds coords pass; no extrapolation
        let landmarks: [CurlCore.Landmark] = [
            Landmark(id: 11, name: "left_shoulder", x: 0.4, y: 0.2, visibility: 0.95),
            Landmark(id: 13, name: "left_elbow", x: 0.42, y: 0.4, visibility: 0.70), // boundary >= 0.7 kept
            Landmark(id: 15, name: "left_wrist", x: 0.48, y: 0.25, visibility: 0.85),
            Landmark(id: 12, name: "right_shoulder", x: 0.6, y: 0.2, visibility: 0.69), // below 0.7 excluded
            Landmark(id: 14, name: "right_elbow", x: 0.62, y: 0.4, visibility: 0.90),
            Landmark(id: 23, name: "left_hip", x: 0.41, y: 0.6, visibility: 0.92),
            Landmark(id: 25, name: "left_knee", x: 0.41, y: 0.8, visibility: 0.10), // lower body absent/low vis excluded
            Landmark(id: 27, name: "left_ankle", x: Double.nan, y: 0.95, visibility: 0.99), // NaN excluded
            Landmark(id: 24, name: "right_hip", x: 1.05, y: 0.6, visibility: 0.99), // out of [0,1] excluded
        ]
        let filtered = SkeletonPreviewBuilder.filterDetectedLandmarks(landmarks)
        XCTAssertEqual(filtered.map(\.id), [11, 13, 15, 14, 23])

        // Segments only connect pairs where both endpoints are detected
        let segments = SkeletonPreviewBuilder.visibleSegments(from: filtered)
        let segmentPairs = Set(segments.map { "\($0.start.id)-\($0.end.id)" })
        XCTAssertEqual(segmentPairs, Set(["11-23", "11-13", "13-15"]))
        XCTAssertFalse(segmentPairs.contains("12-14"))
        XCTAssertFalse(segmentPairs.contains("23-25"))

        // Throttle caps updates to <= 1 per 0.20s
        var throttle = SkeletonPreviewThrottle(minInterval: 0.20)
        XCTAssertTrue(throttle.shouldEmit(at: 0.00))
        XCTAssertFalse(throttle.shouldEmit(at: 0.15))
        XCTAssertFalse(throttle.shouldEmit(at: 0.199))
        XCTAssertTrue(throttle.shouldEmit(at: 0.20))
        XCTAssertFalse(throttle.shouldEmit(at: 0.35))
        XCTAssertTrue(throttle.shouldEmit(at: 0.40))
        XCTAssertFalse(throttle.shouldEmit(at: 0.59))
        XCTAssertTrue(throttle.shouldEmit(at: 0.61))
    }

    func testStage4SettingsShowSkeletonPreviewDefaultsTrueAndPersists() {
        let suiteName = "CurlCoachStage4Tests-\(UUID().uuidString)"
        guard let defaults = UserDefaults(suiteName: suiteName) else {
            XCTFail("Could not create ephemeral UserDefaults suite")
            return
        }
        defer { defaults.removePersistentDomain(forName: suiteName) }

        XCTAssertTrue(CurlCoachSettingsStore.currentShowSkeletonPreview(defaults: defaults))
        let store = CurlCoachSettingsStore(defaults: defaults)
        XCTAssertTrue(store.showSkeletonPreview)

        store.showSkeletonPreview = false
        XCTAssertFalse(CurlCoachSettingsStore.currentShowSkeletonPreview(defaults: defaults))
        let reloaded = CurlCoachSettingsStore(defaults: defaults)
        XCTAssertFalse(reloaded.showSkeletonPreview)
    }

    func testStage3CSVImportSupportsCRLFLineEndings() throws {
        guard let csvURL = Bundle.module.url(forResource: "stage3_phone_export_4rows", withExtension: "csv", subdirectory: "Fixtures") else {
            XCTFail("Missing stage3_phone_export_4rows.csv fixture")
            return
        }
        let raw = try String(contentsOf: csvURL, encoding: .utf8)
        let crlf = raw.replacingOccurrences(of: "\r\n", with: "\n").replacingOccurrences(of: "\n", with: "\r\n")
        let parsed = try ImportedCSVParser.parse(csvText: crlf)
        XCTAssertEqual(parsed.accepted.count, 4)
        XCTAssertEqual(parsed.rejected.count, 0)
        XCTAssertEqual(parsed.headerColumns.last, "rep_frames_count")
    }
}
