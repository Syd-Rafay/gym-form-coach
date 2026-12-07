import Foundation

public struct ParsedCSVRepRow: Equatable, Sendable {
    public let csvLineNumber: Int
    public let repNumber: String
    public let arm: String
    public let startTimeSec: String
    public let endTimeSec: String
    public let discardReason: String
    public let featureRow: [String: String]
    public let fullPrecisionFeatures: [String: Double?]

    public init(
        csvLineNumber: Int,
        repNumber: String,
        arm: String,
        startTimeSec: String,
        endTimeSec: String,
        discardReason: String,
        featureRow: [String: String],
        fullPrecisionFeatures: [String: Double?]
    ) {
        self.csvLineNumber = csvLineNumber
        self.repNumber = repNumber
        self.arm = arm
        self.startTimeSec = startTimeSec
        self.endTimeSec = endTimeSec
        self.discardReason = discardReason
        self.featureRow = featureRow
        self.fullPrecisionFeatures = fullPrecisionFeatures
    }
}

public struct RejectedCSVRepRow: Identifiable, Codable, Equatable, Sendable {
    public var id: Int { csvLineNumber }
    public let csvLineNumber: Int
    public let repNumber: String
    public let arm: String
    public let invalidColumns: [String]
    public let reason: String

    public init(
        csvLineNumber: Int,
        repNumber: String,
        arm: String,
        invalidColumns: [String],
        reason: String
    ) {
        self.csvLineNumber = csvLineNumber
        self.repNumber = repNumber
        self.arm = arm
        self.invalidColumns = invalidColumns
        self.reason = reason
    }
}

public struct CSVImportSummary: Codable, Equatable, Sendable {
    public let acceptedCount: Int
    public let rejectedCount: Int
    public let rejectedRows: [RejectedCSVRepRow]

    public init(acceptedCount: Int, rejectedCount: Int, rejectedRows: [RejectedCSVRepRow]) {
        self.acceptedCount = acceptedCount
        self.rejectedCount = rejectedCount
        self.rejectedRows = rejectedRows
    }
}

public struct CSVImportParseResult: Equatable, Sendable {
    public let headerColumns: [String]
    public let duplicateColumnNames: [String]
    public let accepted: [ParsedCSVRepRow]
    public let rejected: [RejectedCSVRepRow]

    public var summary: CSVImportSummary {
        CSVImportSummary(
            acceptedCount: accepted.count,
            rejectedCount: rejected.count,
            rejectedRows: rejected
        )
    }
}

public enum CSVImportError: Error, LocalizedError, Equatable {
    case emptyFile
    case missingRequiredColumns([String])

    public var errorDescription: String? {
        switch self {
        case .emptyFile:
            return "The selected CSV file is empty."
        case .missingRequiredColumns(let missing):
            return "CSV is missing required feature column(s): \(missing.joined(separator: ", "))."
        }
    }
}

public enum ImportedCSVParser {
    private static let disallowedGroundTruthColumns: Set<String> = [
        "label",
        "true_class",
        "video_label",
        "ground_truth",
    ]

    public static func parse(csvText: String) throws -> CSVImportParseResult {
        var cleanedText = csvText
        if cleanedText.hasPrefix("\u{FEFF}") {
            cleanedText.removeFirst()
        }
        let records = parseRFC4180Records(cleanedText)
            .filter { row in !(row.count == 1 && row[0].trimmingCharacters(in: .whitespacesAndNewlines).isEmpty) }

        guard let rawHeader = records.first else {
            throw CSVImportError.emptyFile
        }
        let headerColumns = rawHeader.map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
        guard !headerColumns.isEmpty, headerColumns.contains(where: { !$0.isEmpty }) else {
            throw CSVImportError.emptyFile
        }

        // Map column name -> all indices so duplicate columns like `arm` never crash.
        var nameToIndices: [String: [Int]] = [:]
        for (idx, name) in headerColumns.enumerated() {
            guard !disallowedGroundTruthColumns.contains(name.lowercased()) else { continue }
            nameToIndices[name, default: []].append(idx)
        }
        let duplicateColumnNames = nameToIndices
            .filter { $0.value.count > 1 }
            .map(\.key)
            .sorted()

        let missingRequired = ExportedLRParameters.original22FeatureNames.filter {
            nameToIndices[$0] == nil
        }
        if !missingRequired.isEmpty {
            throw CSVImportError.missingRequiredColumns(missingRequired)
        }

        var accepted: [ParsedCSVRepRow] = []
        var rejected: [RejectedCSVRepRow] = []

        for (offset, fields) in records.dropFirst().enumerated() {
            let csvLineNumber = offset + 2
            if fields.count != headerColumns.count {
                rejected.append(
                    RejectedCSVRepRow(
                        csvLineNumber: csvLineNumber,
                        repNumber: "?",
                        arm: "?",
                        invalidColumns: ["column_count"],
                        reason: "Row \(csvLineNumber): expected \(headerColumns.count) column(s), found \(fields.count)."
                    )
                )
                continue
            }

            func firstValue(_ column: String) -> String? {
                guard let indices = nameToIndices[column] else { return nil }
                for idx in indices {
                    let v = fields[idx].trimmingCharacters(in: .whitespacesAndNewlines)
                    if !v.isEmpty { return v }
                }
                return ""
            }

            let rawRep = firstValue("rep_number") ?? ""
            let repLabel = rawRep.isEmpty ? String(accepted.count + 1) : rawRep

            // Resolve duplicate `arm` columns safely and consistently.
            let armIndices = nameToIndices["arm"] ?? []
            var normalizedArms: [String] = []
            var rawArmValues: [String] = []
            for idx in armIndices {
                let rawArm = fields[idx].trimmingCharacters(in: .whitespacesAndNewlines)
                if rawArm.isEmpty { continue }
                rawArmValues.append(rawArm)
                switch rawArm.lowercased() {
                case "left", "0": normalizedArms.append("left")
                case "right", "1": normalizedArms.append("right")
                default: normalizedArms.append("INVALID:\(rawArm)")
                }
            }

            var invalidColumns: [String] = []
            var invalidDetailParts: [String] = []
            let resolvedArm: String
            let uniqueArms = Set(normalizedArms)
            if uniqueArms.isEmpty {
                invalidColumns.append("arm")
                invalidDetailParts.append("missing arm")
                resolvedArm = "?"
            } else if uniqueArms.count > 1 {
                invalidColumns.append("arm")
                invalidDetailParts.append("conflicting duplicate arm (\(rawArmValues.joined(separator: " vs ")))")
                resolvedArm = rawArmValues.first ?? "?"
            } else if let only = uniqueArms.first, only.hasPrefix("INVALID:") {
                invalidColumns.append("arm")
                let bad = String(only.dropFirst("INVALID:".count))
                invalidDetailParts.append("invalid arm '\(bad)'")
                resolvedArm = bad
            } else {
                resolvedArm = uniqueArms.first ?? "?"
            }

            var featureRow: [String: String] = ["arm": resolvedArm]
            var fullPrecisionFeatures: [String: Double?] = [:]

            for featureName in ExportedLRParameters.original22FeatureNames where featureName != "arm" {
                let indices = nameToIndices[featureName] ?? []
                let values = indices.map { fields[$0].trimmingCharacters(in: .whitespacesAndNewlines) }
                let rawValue = values.first(where: { !$0.isEmpty }) ?? ""
                if let parsed = parseFiniteDouble(rawValue) {
                    featureRow[featureName] = rawValue
                    fullPrecisionFeatures[featureName] = parsed
                } else {
                    invalidColumns.append(featureName)
                    invalidDetailParts.append(rawValue.isEmpty ? "\(featureName) (missing)" : "\(featureName) (\(rawValue))")
                }
            }

            if !invalidColumns.isEmpty {
                rejected.append(
                    RejectedCSVRepRow(
                        csvLineNumber: csvLineNumber,
                        repNumber: repLabel,
                        arm: resolvedArm,
                        invalidColumns: invalidColumns,
                        reason: "Row \(csvLineNumber) (rep \(repLabel), \(resolvedArm)): missing/NaN in \(invalidDetailParts.joined(separator: ", "))."
                    )
                )
                continue
            }

            let startTime = {
                let raw = firstValue("start_time_sec") ?? ""
                return raw.isEmpty ? "0.000" : raw
            }()
            let endTime = {
                let raw = firstValue("end_time_sec") ?? ""
                return raw.isEmpty ? "0.000" : raw
            }()
            let discardReason = firstValue("discard_reason") ?? ""

            featureRow["rep_number"] = repLabel
            featureRow["start_time_sec"] = startTime
            featureRow["end_time_sec"] = endTime
            featureRow["discard_reason"] = discardReason

            accepted.append(
                ParsedCSVRepRow(
                    csvLineNumber: csvLineNumber,
                    repNumber: repLabel,
                    arm: resolvedArm,
                    startTimeSec: startTime,
                    endTimeSec: endTime,
                    discardReason: discardReason,
                    featureRow: featureRow,
                    fullPrecisionFeatures: fullPrecisionFeatures
                )
            )
        }

        return CSVImportParseResult(
            headerColumns: headerColumns,
            duplicateColumnNames: duplicateColumnNames,
            accepted: accepted,
            rejected: rejected
        )
    }

    private static func parseFiniteDouble(_ text: String) -> Double? {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return nil }
        let lower = trimmed.lowercased()
        if lower == "nan" || lower == "none" || lower == "null" || lower == "inf" || lower == "-inf" || lower == "infinity" || lower == "-infinity" {
            return nil
        }
        guard let value = Double(trimmed), value.isFinite else { return nil }
        return value
    }

    private static func parseRFC4180Records(_ text: String) -> [[String]] {
        var rows: [[String]] = []
        var currentRow: [String] = []
        var currentField = ""
        var inQuotes = false

        var idx = text.startIndex
        while idx < text.endIndex {
            let ch = text[idx]
            let nextIdx = text.index(after: idx)
            if inQuotes {
                if ch == "\"" {
                    if nextIdx < text.endIndex && text[nextIdx] == "\"" {
                        currentField.append("\"")
                        idx = text.index(after: nextIdx)
                        continue
                    } else {
                        inQuotes = false
                    }
                } else {
                    currentField.append(ch)
                }
            } else {
                if ch == "\"" && currentField.isEmpty {
                    inQuotes = true
                } else if ch == "," {
                    currentRow.append(currentField)
                    currentField = ""
                } else if ch == "\r" {
                    currentRow.append(currentField)
                    rows.append(currentRow)
                    currentRow = []
                    currentField = ""
                    if nextIdx < text.endIndex && text[nextIdx] == "\n" {
                        idx = text.index(after: nextIdx)
                        continue
                    }
                } else if ch == "\n" {
                    currentRow.append(currentField)
                    rows.append(currentRow)
                    currentRow = []
                    currentField = ""
                } else {
                    currentField.append(ch)
                }
            }
            idx = nextIdx
        }

        if !currentField.isEmpty || !currentRow.isEmpty {
            currentRow.append(currentField)
            rows.append(currentRow)
        }
        return rows
    }
}
