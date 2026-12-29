# ZenzInfer

A fast inference engine specialized for zenz-v3.2/3.5 (a neural language model for Japanese IMEs)

## 概要

ZenzInferは日本語IME向けモデル、zenzに特化した推論エンジンです。zenz-v3.2/3.5系のモデルと日本語IME向けのユースケースに最適化されており、llama.cppに比べて1.7〜3.0倍ほど高速に動作します。また、メモリ消費も少なくなるように設計されています。

推論エンジン本体はゼロ依存のZigで実装されているほか、C APIやSwift/C#向けのバインディングを提供しています。

## 対応モデル

ZenzInferはzenzの以下のGGUFモデルに対応しています。

- [Miwa-Keita/zenz-v3.5-xsmall-gguf](https://huggingface.co/Miwa-Keita/zenz-v3.5-xsmall-gguf) (`Q8_0`)
- [Miwa-Keita/zenz-v3.2-small-gguf](https://huggingface.co/Miwa-Keita/zenz-v3.2-small-gguf) (`Q5_K_M`)
- [Miwa-Keita/zenz-v3.2-xsmall-gguf](https://huggingface.co/Miwa-Keita/zenz-v3.2-xsmall-gguf) (`Q5_K_M`)
- [Miwa-Keita/zenz-v3.1-small-gguf](https://huggingface.co/Miwa-Keita/zenz-v3.1-small-gguf) (`Q5_K_M`)
- [Miwa-Keita/zenz-v3.1-xsmall-gguf](https://huggingface.co/Miwa-Keita/zenz-v3.1-xsmall-gguf) (`Q5_K_M`)

## Zig

### インストール

```sh
zig fetch --save git+https://github.com/nuskey8/ZenzInfer.git
```

`build.zig`に以下を追加します。

```zig
const zenzinfer = b.dependency("zenzinfer", .{
    .target = target,
    .optimize = optimize,
});

exe.root_module.addImport("zenzinfer", zenzinfer.module("zenzinfer"));
```

### サンプルコード

```zig
const std = @import("std");
const zenz = @import("zenzinfer");

pub fn main(init: std.process.Init) !void {
    const e = try zenz.Engine.create(init.gpa, init.io, "models/zenz.gguf", 4, 256);
    defer e.destroy();

    _ = try e.convert("きょうはいいてんきで", "", 96);
    const text = try e.convert("きょうはいいてんきです", "", 96);
    std.debug.print("{s}\n", .{text});
    e.reset();

    var scores: [3]zenz.Score = undefined;
    try e.score("はし", &.{ "端", "箸", "橋" }, "川に架かる", &scores);
    std.debug.print("橋 {d}\n", .{scores[2].log_probability});
}
```

## C API

### ビルド

```sh
zig build -Doptimize=ReleaseFast
```

### サンプルコード

```c
#include <stdio.h>
#include <zenzinfer.h>

int main(void) {
    zenz_engine *e = NULL;
    const char *text = NULL;
    const char *err = zenz_open("models/zenz.gguf", 4, 256, &e);
    if (!err) err = zenz_convert(e, "きょう", NULL, 96, &text);
    if (!err) {
        puts(text);
        zenz_reset(e);
        const char *words[] = {"端", "箸", "橋"};
        zenz_score_t scores[3];
        err = zenz_score(e, "はし", "川に架かる", words, 3, scores);
        if (!err) printf("橋 %f\n", scores[2].log_probability);
    }
    if (err) fprintf(stderr, "%s\n", err);
    zenz_close(e);
    return err != NULL;
}
```

## Swift

### インストール

`Package.swift`に以下を追加します。

```swift
dependencies: [
    .package(url: "https://github.com/nuskey8/ZenzInfer.git", from: "0.1.0"),
],
targets: [
    .target(
        name: "MyApp",
        dependencies: [
            .product(name: "ZenzInfer", package: "ZenzInfer"),
        ]
    ),
]
```

### サンプルコード

```swift
import ZenzInfer

let engine = try ZenzEngine(modelPath: "models/zenz.gguf", threads: 4, context: 256)
let text = try engine.convert(reading: "きょうはいいてんきです")
print(text) // 今日はいい天気です
```

## C#

### インストール

```sh
dotnet package add ZenzInfer
```

### サンプルコード

```csharp
using ZenzInfer;

using var engine = new ZenzEngine("models/zenz.gguf", threads: 4, context: 256);

string text = engine.Convert("きょうはいいてんきです");
Console.WriteLine(text); // 今日はいい天気です

engine.Reset();

ZenzScore[] scores = engine.Score("はし", ["端", "箸", "橋"], before: "川に架かる");
Console.WriteLine(scores[2].LogProbability);
```

## ベンチマーク

> ベンチマークはApple M2 (arm64, macOS 26.4.1, 4 threads) で実行した結果です。

以下のコマンドでベンチマークを実行できます。

```sh
just bench
```

| ケース          | 内容                                            |
| --------------- | ----------------------------------------------- |
| `ConvertCold`   | キャッシュなしでの短文変換                      |
| `Keystroke`     | 1文字ずつ入力・削除する逐次変換                 |
| `Mixed`         | 複数の短文を順番に逐次変換                      |
| `Verify9`       | 入力済みの読みに対する長文候補1件のスコアリング |
| `ConvertLong`   | 長い前文脈付きでのキャッシュなし長文変換        |
| `KeystrokeLong` | 長い前文脈付きでの逐次変換                      |
| `Rank4`         | 前文脈付きでの4候補スコアリング                 |

### zenz-v3.5-xsmall (`Q8_0`)

| ケース          | ZenzInfer | llama.cpp | 高速化倍率 |
| --------------- | --------: | --------: | ---------: |
| `ConvertCold`   |   1.26 ms |   3.94 ms |      3.12x |
| `Keystroke`     |   0.33 ms |   2.21 ms |      6.63x |
| `Mixed`         |   0.36 ms |   1.59 ms |      4.41x |
| `Verify9`       |   0.58 ms |   1.52 ms |      2.61x |
| `ConvertLong`   |   3.95 ms |  12.92 ms |      3.27x |
| `KeystrokeLong` |   0.54 ms |   3.60 ms |      6.70x |
| `Rank4`         |   0.42 ms |   1.77 ms |      4.18x |

### zenz-v3.2-xsmall (`Q5_K_M`)

| ケース          | ZenzInfer | llama.cpp | 高速化倍率 |
| --------------- | --------: | --------: | ---------: |
| `ConvertCold`   |   4.05 ms |   8.42 ms |      2.08x |
| `Keystroke`     |   1.14 ms |   4.06 ms |      3.56x |
| `Mixed`         |   1.46 ms |   3.49 ms |      2.39x |
| `Verify9`       |   2.05 ms |   4.22 ms |      2.06x |
| `ConvertLong`   |  19.87 ms |  32.37 ms |      1.63x |
| `KeystrokeLong` |   2.38 ms |   6.39 ms |      2.69x |
| `Rank4`         |   1.10 ms |   4.81 ms |      4.35x |

### zenz-v3.2-small (`Q5_K_M`)

| ケース          | ZenzInfer | llama.cpp | 高速化倍率 |
| --------------- | --------: | --------: | ---------: |
| `ConvertCold`   |  20.97 ms |  30.17 ms |      1.44x |
| `Keystroke`     |   4.50 ms |  13.20 ms |      2.93x |
| `Mixed`         |   5.62 ms |  11.55 ms |      2.06x |
| `Verify9`       |   6.20 ms |  14.18 ms |      2.29x |
| `ConvertLong`   |  63.70 ms | 122.17 ms |      1.92x |
| `KeystrokeLong` |   6.98 ms |  24.90 ms |      3.57x |
| `Rank4`         |   3.88 ms |  13.73 ms |      3.54x |

## ライセンス

このライブラリは[MIT License](LICENSE)の下で公開されています。
