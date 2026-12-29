# ZenzInfer

A fast inference engine specialized for zenz-v3.2/3.5 (a neural language model for Japanese IMEs)

## 概要

ZenzInferは日本語IME向けモデル、zenzに特化した推論エンジンです。zenz-v3.2/3.5系のモデルと日本語IME向けのユースケースに最適化されており、llama.cppに比べて1.7〜7.0倍ほど高速に動作します。また、メモリ消費も少なくなるように設計されています。

推論エンジン本体はゼロ依存のZigで実装されているほか、C APIやSwift/C#/Rust向けのバインディングを提供しています。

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

    _ = try e.convert("きょうはいいてんきで", .{}, 96);
    const text = try e.convert("きょうはいいてんきです", .{}, 96);
    std.debug.print("{s}\n", .{text});
    e.reset();

    var scores: [3]zenz.Score = undefined;
    try e.score("はし", &.{ "端", "箸", "橋" }, .{ .before = "川に架かる" }, &scores);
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
        zenz_context_t score_ctx = { .before = "川に架かる" };
        err = zenz_score(e, "はし", &score_ctx, words, 3, scores);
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
    .package(url: "https://github.com/nuskey8/ZenzInfer.git", from: "0.2.0"),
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

let ctx = ZenzContext(before: "川に", after: "を渡る")
let withContext = try engine.convert(reading: "はし", context: ctx)
print(withContext) // 橋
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

var ctx = new ZenzContext(Before: "川に架かる");
ZenzScore[] scores = engine.Score("はし", ["端", "箸", "橋"], context: ctx);
Console.WriteLine(scores[2].LogProbability);
```

## Rust

### インストール

ネイティブライブラリのビルドに Zig が必要です。

```sh
cargo add zenzinfer
```

### サンプルコード

```rust
use zenzinfer::{Context, Engine, Error};

fn main() -> Result<(), Error> {
    let mut engine = Engine::open("models/zenz.gguf", 4, 256)?;

    let text = engine.convert("きょうはいいてんきです", None, 96)?;
    println!("{text}"); // 今日はいい天気です

    engine.reset();

    let ctx = Context::before("川に架かる");
    let scores = engine.score("はし", &["端", "箸", "橋"], Some(&ctx))?;
    println!("橋 {}", scores[2].log_probability);
    Ok(())
}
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
| `ConvertCold`   |   1.06 ms |   3.50 ms |      3.31x |
| `Keystroke`     |   0.27 ms |   1.91 ms |      7.07x |
| `Mixed`         |   0.35 ms |   1.67 ms |      4.83x |
| `Verify9`       |   0.55 ms |   1.57 ms |      2.87x |
| `ConvertLong`   |   3.86 ms |  12.84 ms |      3.32x |
| `KeystrokeLong` |   0.53 ms |   3.35 ms |      6.30x |
| `Rank4`         |   0.39 ms |   1.73 ms |      4.41x |

### zenz-v3.2-xsmall (`Q5_K_M`)

| ケース          | ZenzInfer | llama.cpp | 高速化倍率 |
| --------------- | --------: | --------: | ---------: |
| `ConvertCold`   |   4.03 ms |   7.63 ms |      1.90x |
| `Keystroke`     |   1.14 ms |   3.56 ms |      3.12x |
| `Mixed`         |   1.21 ms |   3.00 ms |      2.48x |
| `Verify9`       |   1.47 ms |   3.81 ms |      2.59x |
| `ConvertLong`   |  15.25 ms |  29.37 ms |      1.93x |
| `KeystrokeLong` |   1.98 ms |   5.62 ms |      2.84x |
| `Rank4`         |   1.04 ms |   3.21 ms |      3.10x |

### zenz-v3.2-small (`Q5_K_M`)

| ケース          | ZenzInfer | llama.cpp | 高速化倍率 |
| --------------- | --------: | --------: | ---------: |
| `ConvertCold`   |  18.19 ms |  31.60 ms |      1.74x |
| `Keystroke`     |   3.61 ms |  13.16 ms |      3.64x |
| `Mixed`         |   4.23 ms |  11.28 ms |      2.66x |
| `Verify9`       |   4.89 ms |  14.57 ms |      2.98x |
| `ConvertLong`   |  60.26 ms | 121.47 ms |      2.02x |
| `KeystrokeLong` |   6.56 ms |  21.60 ms |      3.29x |
| `Rank4`         |   3.71 ms |  12.77 ms |      3.44x |

## ライセンス

このライブラリは[MIT License](LICENSE)の下で公開されています。
