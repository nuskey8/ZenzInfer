namespace ZenzInfer.Tests;

public class ZenzEngineTests
{
    private static string? FindModelPath()
    {
        var dir = new DirectoryInfo(Environment.CurrentDirectory);
        while (dir is not null)
        {
            string candidate = Path.Combine(dir.FullName, "models", "zenz.gguf");
            if (File.Exists(candidate)) return candidate;
            dir = dir.Parent;
        }
        return null;
    }

    [Test]
    public async Task ConvertAndScore()
    {
        string? modelPath = FindModelPath();
        Skip.Unless(modelPath is not null, "models/zenz.gguf not found");

        using var engine = new ZenzEngine(modelPath!, threads: 4, context: 256);

        string converted = engine.Convert("きょうはいいてんきです");
        await Assert.That(converted).IsEqualTo("今日はいい天気です");

        engine.Reset();

        var ctx = new ZenzContext(Before: "川に架かる");
        ZenzScore[] scores = engine.Score("はし", ["端", "箸", "橋"], context: ctx);
        await Assert.That(scores.Length).IsEqualTo(3);
        await Assert.That(scores[2].LogProbability).IsGreaterThan(scores[0].LogProbability);
        await Assert.That(scores[2].LogProbability).IsGreaterThan(scores[1].LogProbability);
        await Assert.That(scores[2].MatchedTokens).IsEqualTo(1);
        await Assert.That(scores[2].NextToken).IsEqualTo(3);

        ZenzConversionResult scored = engine.ConvertWithScore("はし", context: ctx);
        await Assert.That(scored.Text).IsEqualTo("橋");
        await Assert.That(MathF.Abs(scored.LogProbability - scores[2].LogProbability)).IsLessThan(0.02f);

        var fullCtx = new ZenzContext(Before: "川に", After: "を渡る", Profile: "開発者", Topic: "技術", Style: "です・ます", Preference: "簡潔");
        _ = engine.Convert("はし", context: fullCtx, maxTokens: 32);

        await Assert.That(engine.VocabSize).IsEqualTo(6000);
        await Assert.That(engine.ContextSize).IsEqualTo(256);
        ushort[] tokens = engine.Tokenize("\uee00ハシ\uee01");
        await Assert.That(tokens.Length).IsGreaterThan(0);
        byte[] eosBytes = engine.Piece((ushort)scores[2].NextToken);
        await Assert.That(System.Text.Encoding.UTF8.GetString(eosBytes)).IsEqualTo("</s>");
        float[] logits = engine.Evaluate(tokens);
        await Assert.That(logits.Length).IsEqualTo(6000);

        engine.SetAbortCallback(() => true);
        var cancelEx = await Assert.That(() => engine.Convert("きょうはいいてんきです"))
            .Throws<ZenzException>();
        await Assert.That(cancelEx!.ErrorName).IsEqualTo("Cancelled");

        engine.SetAbortCallback(null);
        await Assert.That(engine.Convert("きょう")).IsEqualTo("今日");
    }

    [Test]
    public async Task InvalidThreadCountThrowsZenzException()
    {
        var ex = await Assert.That(() => new ZenzEngine("models/zenz.gguf", threads: 0, context: 256))
            .Throws<ZenzException>();

        await Assert.That(ex!.ErrorName).IsEqualTo("InvalidThreadCount");
    }
}
