import Foundation

let arguments = CommandLine.arguments
guard arguments.count == 2 else {
    fputs("usage: curlcore-lr-check MODEL_JSON\n", stderr)
    exit(2)
}
let modelData = try Data(contentsOf: URL(fileURLWithPath: arguments[1]))
let model = try CurlLogisticRegression(modelJSON: modelData)
let input = FileHandle.standardInput.readDataToEndOfFile()
let rows = try JSONDecoder().decode([[String: String]].self, from: input)
let predictions = try rows.map { try model.predict($0) }
FileHandle.standardOutput.write(try JSONEncoder().encode(predictions))
