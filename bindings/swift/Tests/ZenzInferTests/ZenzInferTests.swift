import Foundation
import Testing
import ZenzInfer

@Suite("ZenzInfer Swift Binding")
struct ZenzInferTests {
    private static let modelPath = "models/zenz.gguf"

    @Test("Convert, reset and score candidates", .enabled(if: FileManager.default.fileExists(atPath: modelPath)))
    func convertAndScore() throws {
        let engine = try ZenzEngine(modelPath: Self.modelPath, threads: 4, context: 256)
        #expect(try engine.convert(reading: "きょうはいいてんきです") == "今日はいい天気です")

        engine.reset()

        let scores = try engine.score(
            reading: "はし",
            candidates: ["端", "箸", "橋"],
            before: "川に架かる"
        )
        #expect(scores.count == 3)
        #expect(scores[2].logProbability > scores[0].logProbability)
        #expect(scores[2].logProbability > scores[1].logProbability)
        #expect(scores[2].matchedTokens == 1)
        #expect(scores[2].nextToken == 3)
    }

    @Test("Invalid thread count throws ZenzError")
    func invalidArgumentsThrow() {
        #expect(throws: ZenzError.engine("InvalidThreadCount")) {
            _ = try ZenzEngine(modelPath: Self.modelPath, threads: 0, context: 256)
        }
    }
}
