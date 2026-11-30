import Foundation

private struct Input: Decodable {
    let headers: [String]
    let rows: [[String: String]]
}

private struct Output: Encodable {
    let sampleRateHz: Double
    let cutoffHz: Double
    let angleColumns: [String]
    let rows: [[String: String]]
    let fullPrecision: [[String: Double?]]

    enum CodingKeys: String, CodingKey {
        case sampleRateHz = "sample_rate_hz"
        case cutoffHz = "cutoff_hz"
        case angleColumns = "angle_columns"
        case rows
        case fullPrecision = "full_precision"
    }
}

do {
    let inputData = FileHandle.standardInput.readDataToEndOfFile()
    let input = try JSONDecoder().decode(Input.self, from: inputData)
    let result = try AngleFilter.filterDataset(headers: input.headers, rows: input.rows)
    let output = Output(
        sampleRateHz: result.sampleRateHz,
        cutoffHz: result.cutoffHz,
        angleColumns: result.angleColumns,
        rows: result.rows,
        fullPrecision: result.fullPrecision
    )
    let encoded = try JSONEncoder().encode(output)
    FileHandle.standardOutput.write(encoded)
    FileHandle.standardOutput.write(Data([0x0a]))
} catch {
    fputs("CurlCore filter checker failed: \(error)\n", stderr)
    exit(2)
}
