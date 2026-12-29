set positional-arguments

threads := "4"
gbench_dir := "zig-out/gbench"
gbench_bin := gbench_dir / "zenz-gbench"

# Show available recipes
default:
    @just --list

# Build C library (ReleaseFast)
build:
    zig build -Doptimize=ReleaseFast

# Run all Zig tests (ReleaseSafe)
test:
    zig build test -Doptimize=ReleaseSafe --summary all

# Run Zig coverage-guided fuzz tests (pass e.g. --fuzz=30s)
fuzz *args:
    zig build test --fuzz -Doptimize=ReleaseSafe "$@"

# Build XCFramework (and release zip + checksum) for SwiftPM
xcframework:
    #!/bin/bash
    set -euo pipefail
    libs=()
    for target in aarch64-macos.13.0 aarch64-ios.16.0 aarch64-ios.16.0-simulator; do
        zig build static -Doptimize=ReleaseFast -Dtarget="$target" -p "zig-out/$target"
        libs+=(-library "$target/lib/libzenzinfer.a" -headers ../include)
    done
    cd zig-out
    name=ZenzInfer.xcframework
    rm -rf "$name" "$name.zip"
    xcodebuild -create-xcframework "${libs[@]}" -output "$name"
    # Xcode can list the slices in any order. Keep the SwiftPM checksum stable.
    python3 - <<'PY'
    import plistlib
    from pathlib import Path
    path = Path("ZenzInfer.xcframework/Info.plist")
    info = plistlib.loads(path.read_bytes())
    info["AvailableLibraries"].sort(key=lambda lib: lib["LibraryIdentifier"])
    path.write_bytes(plistlib.dumps(info))
    PY
    export TZ=UTC LC_ALL=C
    find "$name" -type f -exec touch -t 200001010000 {} +
    find "$name" -type f | sort | zip -q -X -0 "$name.zip" -@
    swift package compute-checksum "$name.zip" | tee "$name.zip.sha256"

# Run Swift binding tests (Swift Testing)
test-swift: xcframework
    ZENZINFER_LOCAL=1 swift test

# Run Rust binding tests
test-rust:
    cargo test --workspace

# Run C# binding tests
test-csharp: build
    DYLD_LIBRARY_PATH="$PWD/zig-out/lib" LD_LIBRARY_PATH="$PWD/zig-out/lib" dotnet run -c Release --project bindings/csharp/ZenzInfer.Tests

# Pack C# NuGet package
pack-csharp: build
    dotnet pack -c Release bindings/csharp/ZenzInfer/ZenzInfer.csproj

# Format Zig source files
fmt:
    zig fmt build.zig src tests

# Check Zig formatting
fmt-check:
    zig fmt --check build.zig src tests

# Download official Zenz v3.2 and v3.5 models into models/
models:
    mkdir -p models
    test -f models/zenz.gguf || curl -fL https://huggingface.co/Miwa-Keita/zenz-v3.2-small-gguf/resolve/main/ggml-model-Q5_K_M.gguf -o models/zenz.gguf
    test -f models/zenz-xsmall.gguf || curl -fL https://huggingface.co/Miwa-Keita/zenz-v3.2-xsmall-gguf/resolve/main/ggml-model-Q5_K_M.gguf -o models/zenz-xsmall.gguf
    test -f models/zenz-v3.5-xsmall.gguf || curl -fL https://huggingface.co/Miwa-Keita/zenz-v3.5-xsmall-gguf/resolve/main/ggml-model-Q8_0.gguf -o models/zenz-v3.5-xsmall.gguf

# Build Google Benchmark harness (ZenzInfer + azooKey/llama.cpp C++)
bench-build:
    cmake -S bench -B {{gbench_dir}} -G Ninja -DCMAKE_BUILD_TYPE=Release
    cmake --build {{gbench_dir}}

# Run Google Benchmark across official v3.2 and v3.5 models
bench *args: bench-build
    {{gbench_bin}} \
        --model v3.2-xsmall=models/zenz-xsmall.gguf \
        --model v3.2-small=models/zenz.gguf \
        --model v3.5-xsmall=models/zenz-v3.5-xsmall.gguf \
        --threads {{threads}} \
        --benchmark_repetitions=5 \
        --benchmark_report_aggregates_only=true \
        "$@"

# Verify ZenzInfer and azooKey/llama.cpp outputs match across models
bench-verify *args: bench-build
    {{gbench_bin}} \
        --model v3.2-xsmall=models/zenz-xsmall.gguf \
        --model v3.2-small=models/zenz.gguf \
        --model v3.5-xsmall=models/zenz-v3.5-xsmall.gguf \
        --threads {{threads}} \
        --verify \
        "$@"

# Run C API Google Benchmark with 20ms inter-keystroke pause
bench-idle *args:
    just bench --pause-ms 20 "$@"

# Remove build caches and outputs
clean:
    rm -rf .zig-cache zig-out
