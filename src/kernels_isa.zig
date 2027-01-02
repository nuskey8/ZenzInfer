const builtin = @import("builtin");
const gguf = @import("gguf.zig");
const kernels = @import("kernels.zig");
const isa_options = @import("isa_options");

const Matrix = gguf.Matrix;
const Linear = gguf.Linear;
const Q8 = gguf.Q8;
const Activation = kernels.Activation;
const Pack = kernels.Pack;
const Q8Row = kernels.Q8Row;

fn multiplyImpl(
    data: [*]const u8,
    five: bool,
    cols: usize,
    rows: usize,
    bias: ?[*]const f32,
    x: *const anyopaque,
    tiles: ?*const anyopaque,
    out: [*]f32,
    tokens: usize,
    begin: usize,
    end: usize,
) callconv(.c) void {
    const layer: Linear = .{
        .weight = .{ .data = data, .five = five, .cols = cols, .rows = rows },
        .bias = bias,
    };
    const act: [*]const Activation = @ptrCast(@alignCast(x));
    const pack_ptr: [*]const Pack = if (Pack == void) undefined else @ptrCast(@alignCast(tiles.?));
    kernels.multiplyLocal(layer, act, pack_ptr, out, tokens, begin, end);
}

fn multiplyQ8Impl(
    weights: [*]const Q8,
    inputs: *const anyopaque,
    blocks: usize,
    out: [*]f32,
    out_stride: usize,
    tokens: usize,
    begin: usize,
    end: usize,
) callconv(.c) void {
    const rows_ptr: [*]const Q8Row = @ptrCast(@alignCast(inputs));
    kernels.multiplyQ8BatchLocal(weights, rows_ptr, blocks, out, out_stride, tokens, begin, end);
}

fn packImpl(
    x: *const anyopaque,
    dst: *anyopaque,
    tokens: usize,
    stride: usize,
) callconv(.c) void {
    const act: [*]const Activation = @ptrCast(@alignCast(x));
    const pack_ptr: [*]Pack = @ptrCast(@alignCast(dst));
    kernels.packLocal(act, pack_ptr, tokens, stride);
}

comptime {
    const vis: @import("std").builtin.SymbolVisibility = if (builtin.os.tag == .windows) .default else .hidden;
    if (isa_options.export_multiply) {
        @export(&multiplyImpl, .{ .name = isa_options.multiply_symbol, .visibility = vis });
    }
    if (isa_options.export_multiply_q8) {
        @export(&multiplyQ8Impl, .{ .name = isa_options.multiply_q8_symbol, .visibility = vis });
    }
    if (isa_options.export_pack) {
        @export(&packImpl, .{ .name = isa_options.pack_symbol, .visibility = vis });
    }
}
