const std = @import("std");

fn addTests(b: *std.Build, check: *std.Build.Step, module: *std.Build.Module) void {
    const run = b.addRunArtifact(b.addTest(.{
        .root_module = module,
        .use_llvm = true,
    }));
    // The optional GGUF can appear or change between runs without a source change.
    run.has_side_effects = true;
    check.dependOn(&run.step);
}

fn createDependentModule(
    b: *std.Build,
    path: []const u8,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    engine: *std.Build.Module,
) *std.Build.Module {
    return b.createModule(.{
        .root_source_file = b.path(path),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "zenzinfer", .module = engine }},
    });
}

const IsaTierSpec = struct {
    name: []const u8,
    target: std.Build.ResolvedTarget,
    export_multiply: bool = false,
    multiply_symbol: []const u8 = "",
    export_multiply_q8: bool = false,
    multiply_q8_symbol: []const u8 = "",
    export_pack: bool = false,
    pack_symbol: []const u8 = "",
};

fn addIsaObject(
    b: *std.Build,
    optimize: std.builtin.OptimizeMode,
    no_dispatch: *std.Build.Step.Options,
    spec: IsaTierSpec,
) *std.Build.Step.Compile {
    const isa_opts = b.addOptions();
    isa_opts.addOption(bool, "export_multiply", spec.export_multiply);
    isa_opts.addOption([]const u8, "multiply_symbol", spec.multiply_symbol);
    isa_opts.addOption(bool, "export_multiply_q8", spec.export_multiply_q8);
    isa_opts.addOption([]const u8, "multiply_q8_symbol", spec.multiply_q8_symbol);
    isa_opts.addOption(bool, "export_pack", spec.export_pack);
    isa_opts.addOption([]const u8, "pack_symbol", spec.pack_symbol);

    const mod = b.createModule(.{
        .root_source_file = b.path("src/kernels_isa.zig"),
        .target = spec.target,
        .optimize = optimize,
        .link_libc = true,
    });
    mod.addOptions("dispatch_options", no_dispatch);
    mod.addOptions("isa_options", isa_opts);

    return b.addObject(.{
        .name = spec.name,
        .root_module = mod,
        .use_llvm = true,
    });
}

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    var kernel_target = target;
    if (target.result.os.tag.isDarwin() and target.result.cpu.has(.aarch64, .dotprod)) {
        // Apple CPU tuning inserts many prefetches and spills in unrolled SDOT loops.
        var query = target.query;
        query.cpu_model = .{ .explicit = &std.Target.aarch64.cpu.generic };
        query.cpu_features_add = std.Target.aarch64.featureSet(&.{ .dotprod, .fullfp16, .lse });
        kernel_target = b.resolveTargetQuery(query);
    }

    const want_x86_avx2 = kernel_target.result.cpu.arch == .x86_64 and !kernel_target.result.cpu.has(.x86, .avx2);
    const want_x86_avxvnni = kernel_target.result.cpu.arch == .x86_64 and !kernel_target.result.cpu.has(.x86, .avxvnni);
    const want_arm_dotprod = kernel_target.result.cpu.arch == .aarch64 and !kernel_target.result.cpu.has(.aarch64, .dotprod);
    const want_arm_i8mm = kernel_target.result.cpu.arch == .aarch64 and !kernel_target.result.cpu.has(.aarch64, .i8mm);

    const dispatch_opts = b.addOptions();
    dispatch_opts.addOption(bool, "x86_avx2", want_x86_avx2);
    dispatch_opts.addOption(bool, "x86_avxvnni", want_x86_avxvnni);
    dispatch_opts.addOption(bool, "arm_dotprod", want_arm_dotprod);
    dispatch_opts.addOption(bool, "arm_i8mm", want_arm_i8mm);

    const no_dispatch = b.addOptions();
    no_dispatch.addOption(bool, "x86_avx2", false);
    no_dispatch.addOption(bool, "x86_avxvnni", false);
    no_dispatch.addOption(bool, "arm_dotprod", false);
    no_dispatch.addOption(bool, "arm_i8mm", false);

    const engine = b.addModule("zenzinfer", .{
        .root_source_file = b.path("src/root.zig"),
        .target = kernel_target,
        .optimize = optimize,
        .link_libc = true,
    });
    engine.addOptions("dispatch_options", dispatch_opts);

    if (want_x86_avx2) {
        var q = kernel_target.query;
        q.cpu_features_add.addFeatureSet(std.Target.x86.featureSet(&.{ .avx2, .fma, .f16c }));
        engine.addObject(addIsaObject(b, optimize, no_dispatch, .{
            .name = "zenzinfer_avx2",
            .target = b.resolveTargetQuery(q),
            .export_multiply = true,
            .multiply_symbol = "zenz_k_multiply_avx2",
            .export_multiply_q8 = true,
            .multiply_q8_symbol = "zenz_k_multiply_q8_avx2",
        }));
    }
    if (want_x86_avxvnni) {
        var q = kernel_target.query;
        q.cpu_features_add.addFeatureSet(std.Target.x86.featureSet(&.{ .avx2, .fma, .f16c, .avxvnni }));
        engine.addObject(addIsaObject(b, optimize, no_dispatch, .{
            .name = "zenzinfer_avxvnni",
            .target = b.resolveTargetQuery(q),
            .export_multiply_q8 = true,
            .multiply_q8_symbol = "zenz_k_multiply_q8_avxvnni",
        }));
    }
    if (want_arm_dotprod) {
        var q = kernel_target.query;
        q.cpu_model = .{ .explicit = &std.Target.aarch64.cpu.generic };
        q.cpu_features_add = std.Target.aarch64.featureSet(&.{.dotprod});
        engine.addObject(addIsaObject(b, optimize, no_dispatch, .{
            .name = "zenzinfer_dotprod",
            .target = b.resolveTargetQuery(q),
            .export_pack = true,
            .pack_symbol = "zenz_k_pack_dotprod",
            .export_multiply = true,
            .multiply_symbol = "zenz_k_multiply_dotprod",
            .export_multiply_q8 = true,
            .multiply_q8_symbol = "zenz_k_multiply_q8_dotprod",
        }));
    }
    if (want_arm_i8mm) {
        var q = kernel_target.query;
        q.cpu_model = .{ .explicit = &std.Target.aarch64.cpu.generic };
        q.cpu_features_add = std.Target.aarch64.featureSet(&.{ .dotprod, .i8mm });
        engine.addObject(addIsaObject(b, optimize, no_dispatch, .{
            .name = "zenzinfer_i8mm",
            .target = b.resolveTargetQuery(q),
            .export_multiply_q8 = true,
            .multiply_q8_symbol = "zenz_k_multiply_q8_i8mm",
        }));
    }

    const c_lib = b.addLibrary(.{
        .name = "zenzinfer",
        .linkage = .static,
        .root_module = createDependentModule(b, "src/c.zig", target, optimize, engine),
        .use_llvm = true,
    });
    if (target.result.os.tag.isDarwin() and optimize == .fast) c_lib.root_module.strip = true;
    c_lib.installHeader(b.path("include/zenzinfer.h"), "zenzinfer.h");
    const install_static = b.addInstallArtifact(c_lib, .{});
    b.getInstallStep().dependOn(&install_static.step);
    b.step("static", "Build the static C library").dependOn(&install_static.step);

    const c_shared = b.addLibrary(.{
        // Avoid colliding with the managed ZenzInfer.dll assembly on case-insensitive Windows.
        .name = if (target.result.os.tag == .windows) "libzenzinfer" else "zenzinfer",
        .linkage = .dynamic,
        .root_module = createDependentModule(b, "src/c.zig", target, optimize, engine),
        .use_llvm = true,
    });
    b.getInstallStep().dependOn(&b.addInstallArtifact(c_shared, .{
        .implib_dir = if (target.result.os.tag == .windows) .{ .override = .bin } else .default,
    }).step);

    const check = b.step("test", "Run unit, IME and C ABI tests");

    const header = b.addTranslateC(.{
        .root_source_file = b.path("include/zenzinfer.h"),
        .target = target,
        .optimize = optimize,
    });
    const c_api_test = b.createModule(.{
        .root_source_file = b.path("tests/c_api.zig"),
        .target = target,
        .optimize = optimize,
    });
    c_api_test.addImport("zenzinfer.h", header.createModule());
    c_api_test.linkLibrary(c_lib);

    const ime_test = b.createModule(.{
        .root_source_file = b.path("tests/ime.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "zenzinfer", .module = engine }},
    });

    addTests(b, check, c_api_test);
    addTests(b, check, ime_test);
    addTests(b, check, engine);
}
