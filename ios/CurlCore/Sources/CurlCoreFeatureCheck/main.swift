import Foundation

let input = FileHandle.standardInput.readDataToEndOfFile()
let dataset = try JSONDecoder().decode(CurlFeatureDataset.self, from: input)
let records = CurlFeatureAggregator.aggregate(dataset)
let output = try JSONEncoder().encode(records)
FileHandle.standardOutput.write(output)
