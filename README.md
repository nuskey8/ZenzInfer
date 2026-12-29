# ZenzInfer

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

## ライセンス

このライブラリは[MIT License](LICENSE)の下で公開されています。
