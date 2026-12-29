import Foundation
import Testing
import ZenzInfer

@Suite("ZenzInfer Swift Binding")
struct ZenzInferTests {
    private static let modelPath = "models/zenz.gguf"

    @Test("Convert, context, reset and score candidates", .enabled(if: FileManager.default.fileExists(atPath: modelPath)))
    func convertAndScore() throws {
        let engine = try ZenzEngine(modelPath: Self.modelPath, threads: 4, context: 256)
        #expect(try engine.convert(reading: "きょうはいいてんきです") == "今日はいい天気です")

        engine.reset()

        let ctx = ZenzContext(before: "川に架かる")
        let scores = try engine.score(
            reading: "はし",
            candidates: ["端", "箸", "橋"],
            context: ctx
        )
        #expect(scores.count == 3)
        #expect(scores[2].logProbability > scores[0].logProbability)
        #expect(scores[2].logProbability > scores[1].logProbability)
        #expect(scores[2].matchedTokens == 1)
        #expect(scores[2].nextToken == 3)

        let fullCtx = ZenzContext(before: "川に", after: "を渡る", profile: "開発者", topic: "技術", style: "です・ます", preference: "簡潔")
        _ = try engine.convert(reading: "はし", context: fullCtx, maxTokens: 32)
    }

    @Test("Invalid thread count throws ZenzError")
    func invalidArgumentsThrow() {
        #expect(throws: ZenzError.engine("InvalidThreadCount")) {
            _ = try ZenzEngine(modelPath: Self.modelPath, threads: 0, context: 256)
        }
    }
}
