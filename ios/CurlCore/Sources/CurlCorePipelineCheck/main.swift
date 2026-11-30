import Foundation

let arguments = CommandLine.arguments
guard arguments.count == 2 else {
    fputs("usage: curlcore-pipeline-check MODEL_JSON\n", stderr)
    exit(2)
}
let modelData = try Data(contentsOf: URL(fileURLWithPath: arguments[1]))
let model = try CurlLogisticRegression(modelJSON: modelData)
let inputData = FileHandle.standardInput.readDataToEndOfFile()
let input = try JSONDecoder().decode(CurlPipelineInput.self, from: inputData)
let result = try CurlPipeline.run(input, model: model)
FileHandle.standardOutput.write(try JSONEncoder().encode(result))
