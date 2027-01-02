const std = @import("std");
const gguf = @import("gguf.zig");
const kernels = @import("kernels.zig");
const runtime = @import("runtime.zig");

const Allocator = std.mem.Allocator;
const Io = std.Io;
const Token = gguf.Token;
const Matrix = gguf.Matrix;
const Linear = gguf.Linear;
const KV = runtime.KV;
const Pool = runtime.Pool(Task);

const block_elements = gguf.block_elements;
const head_dim = 64;

pub const Norm = struct {
    weight: [*]const f32,
    bias: [*]const f32,
};

pub const Layer = struct {
    attn_norm: Norm,
    ffn_norm: Norm,
    qkv: Linear,
    proj: Linear,
    up: Linear,
    down: Linear,
};

const LayerReader = struct {
    tensors: gguf.TensorTable,
    prefix: []const u8,

    fn norm(self: LayerReader, comptime name: []const u8, width: usize) !Norm {
        var buf: [64]u8 = undefined;
        const weight_name = try std.fmt.bufPrint(&buf, "{s}" ++ name ++ ".weight", .{self.prefix});
        const weight = try self.tensors.readFloats(weight_name, width, 1);

        const bias_name = try std.fmt.bufPrint(&buf, "{s}" ++ name ++ ".bias", .{self.prefix});
        const bias = try self.tensors.readFloats(bias_name, width, 1);

        return .{ .weight = weight, .bias = bias };
    }

    fn linear(self: LayerReader, comptime name: []const u8, cols: usize, rows: usize) !Linear {
        var buf: [64]u8 = undefined;
        const weight_name = try std.fmt.bufPrint(&buf, "{s}" ++ name ++ ".weight", .{self.prefix});
        const weight = try self.tensors.readMatrix(weight_name, cols, rows);

        const bias_name = try std.fmt.bufPrint(&buf, "{s}" ++ name ++ ".bias", .{self.prefix});
        const bias = try self.tensors.readFloats(bias_name, rows, 1);

        return .{ .weight = weight, .bias = bias };
    }
};

pub const Weights = struct {
    width: usize,
    epsilon: f32 = 1e-5,
    embedding: Matrix,
    positions: [*]const f32,
    output: Matrix,
    final_norm: Norm,
    layers: []Layer,

    pub fn load(allocator: Allocator, tensors: gguf.TensorTable, meta: gguf.Meta, vocab: usize, context_len: usize) !Weights {
        const layer_count = meta.getU32("gpt2.block_count") orelse 0;
        const width: usize = meta.getU32("gpt2.embedding_length") orelse 0;
        const ffn_len = meta.getU32("gpt2.feed_forward_length") orelse 0;
        const head_count = meta.getU32("gpt2.attention.head_count") orelse 0;
        const epsilon = meta.getF32("gpt2.attention.layer_norm_epsilon") orelse 1e-5;

        const valid_dims = layer_count > 0 and layer_count <= 48 and
            width >= block_elements and width <= 2048 and width % block_elements == 0 and
            ffn_len == 4 * width and head_count == width / head_dim and
            (epsilon > 0 and epsilon < 1);
        if (!valid_dims) return error.UnsupportedDimensions;

        const root: LayerReader = .{ .tensors = tensors, .prefix = "" };
        const weights: Weights = .{
            .width = width,
            .epsilon = epsilon,
            .embedding = try tensors.readMatrix("token_embd.weight", width, vocab),
            .positions = try tensors.readFloats("position_embd.weight", width, context_len),
            .output = try tensors.readMatrix("output.weight", width, vocab),
            .final_norm = try root.norm("output_norm", width),
            .layers = try allocator.alloc(Layer, layer_count),
        };

        for (weights.layers, 0..) |*layer, i| {
            var buf: [16]u8 = undefined;
            const prefix = try std.fmt.bufPrint(&buf, "blk.{d}.", .{i});
            const reader: LayerReader = .{ .tensors = tensors, .prefix = prefix };
            layer.* = .{
                .attn_norm = try reader.norm("attn_norm", width),
                .ffn_norm = try reader.norm("ffn_norm", width),
                .qkv = try reader.linear("attn_qkv", width, 3 * width),
                .proj = try reader.linear("attn_output", width, width),
                .up = try reader.linear("ffn_up", width, 4 * width),
                .down = try reader.linear("ffn_down", 4 * width, width),
            };
        }

        return weights;
    }
};

fn normalize(norm: Norm, x: [*]f32, add: ?[*]const f32, out: [*]f32, width: usize, eps: f32) void {
    const Vec4f = @Vector(4, f32);
    var s0: Vec4f = @splat(0);
    var s1: Vec4f = @splat(0);
    var s2: Vec4f = @splat(0);
    var s3: Vec4f = @splat(0);
    var i: usize = 0;
    if (add) |delta| {
        while (i < width) : (i += 16) {
            const v0 = @as(Vec4f, x[i..][0..4].*) + @as(Vec4f, delta[i..][0..4].*);
            const v1 = @as(Vec4f, x[i + 4 ..][0..4].*) + @as(Vec4f, delta[i + 4 ..][0..4].*);
            const v2 = @as(Vec4f, x[i + 8 ..][0..4].*) + @as(Vec4f, delta[i + 8 ..][0..4].*);
            const v3 = @as(Vec4f, x[i + 12 ..][0..4].*) + @as(Vec4f, delta[i + 12 ..][0..4].*);
            x[i..][0..4].* = v0;
            x[i + 4 ..][0..4].* = v1;
            x[i + 8 ..][0..4].* = v2;
            x[i + 12 ..][0..4].* = v3;
            s0 += v0;
            s1 += v1;
            s2 += v2;
            s3 += v3;
        }
    } else {
        while (i < width) : (i += 16) {
            s0 += x[i..][0..4].*;
            s1 += x[i + 4 ..][0..4].*;
            s2 += x[i + 8 ..][0..4].*;
            s3 += x[i + 12 ..][0..4].*;
        }
    }
    const inv_width: f32 = @floatFromInt(width);
    const mean_val = @reduce(.Add, (s0 + s1) + (s2 + s3)) / inv_width;
    const mean_v: Vec4f = @splat(mean_val);

    var q0: Vec4f = @splat(0);
    var q1: Vec4f = @splat(0);
    var q2: Vec4f = @splat(0);
    var q3: Vec4f = @splat(0);
    i = 0;
    while (i < width) : (i += 16) {
        const d0 = x[i..][0..4].* - mean_v;
        const d1 = x[i + 4 ..][0..4].* - mean_v;
        const d2 = x[i + 8 ..][0..4].* - mean_v;
        const d3 = x[i + 12 ..][0..4].* - mean_v;
        q0 = @mulAdd(Vec4f, d0, d0, q0);
        q1 = @mulAdd(Vec4f, d1, d1, q1);
        q2 = @mulAdd(Vec4f, d2, d2, q2);
        q3 = @mulAdd(Vec4f, d3, d3, q3);
    }

    const scale_v: Vec4f = @splat(1 / @sqrt(@reduce(.Add, (q0 + q1) + (q2 + q3)) / inv_width + eps));
    i = 0;
    while (i < width) : (i += 4) {
        const v: Vec4f = x[i..][0..4].*;
        const w: Vec4f = norm.weight[i..][0..4].*;
        const b: Vec4f = norm.bias[i..][0..4].*;
        out[i..][0..4].* = @mulAdd(Vec4f, (v - mean_v) * scale_v, w, b);
    }
}

const Task = union(enum) {
    norm: struct { state: *State, norm: Norm, hidden: [*]f32, add: ?[*]const f32 },
    attn: struct { state: *State, mem: [*]const KV, pos: usize, skip: usize, parents: ?[*]const usize },
    project: struct { state: *State, layer: Linear, act: [*]const kernels.Activation, dst: [*]f32, tokens: usize, row_offset: usize },
    up_gelu: struct { state: *State, layer: Linear, tokens: usize },

    pub fn execute(self: *const Task, begin: usize, end: usize) void {
        switch (self.*) {
            .norm => |t| {
                const state = t.state;
                const width = state.weights.width;
                const blocks = width / block_elements;

                for (begin..end) |i| {
                    const dst = state.tmp + i * width;
                    const delta = if (t.add) |a| a + i * width else null;
                    normalize(t.norm, t.hidden + i * width, delta, dst, width, state.weights.epsilon);
                    kernels.quantize(dst, state.act[i * blocks ..][0..blocks]);
                }
            },
            .attn => |t| {
                const state = t.state;
                const width = state.weights.width;
                const heads = width / head_dim;

                for (begin..end) |head| {
                    const row = head / heads;
                    const off = head % heads * head_dim;
                    runtime.attention(
                        head_dim,
                        state.ff + (row + t.skip) * 3 * width + off,
                        t.mem + off,
                        state.tmp + head * head_dim,
                        t.pos + row,
                        width,
                        t.parents,
                    );
                }
                kernels.quantize(state.tmp + begin * head_dim, state.act[begin / 4 .. end / 4]);
            },
            .project => |t| kernels.multiply(
                t.layer,
                t.act,
                t.state.tiles,
                t.dst,
                t.tokens,
                t.row_offset + begin,
                t.row_offset + end,
            ),
            .up_gelu => |t| {
                const state = t.state;
                const ffn_width = 4 * state.weights.width;
                const ffn_blocks = ffn_width / block_elements;
                kernels.multiply(t.layer, state.act.ptr, state.tiles, state.ff, t.tokens, begin, end);
                const b0 = begin / block_elements;
                const b1 = end / block_elements;
                for (0..t.tokens) |tok| {
                    kernels.geluQuantize(
                        state.ff + tok * ffn_width + begin,
                        state.act_ff[tok * ffn_blocks + b0 .. tok * ffn_blocks + b1],
                    );
                }
            },
        }
    }
};

pub const State = struct {
    weights: *const Weights,
    pool: Pool,
    limit: usize,
    kv: [*]KV,
    state: [*]f32,
    tmp: [*]f32,
    ff: [*]f32,
    act: []kernels.Activation,
    act_ff: []kernels.Activation,
    tiles: [*]kernels.Pack,
    logits: [*]f32,

    pub fn init(allocator: Allocator, weights: *const Weights, io: Io, logits: [*]f32, rows: usize, limit: usize) !State {
        const width = weights.width;
        return .{
            .weights = weights,
            .pool = .{ .io = io, .threads = &.{} },
            .logits = logits,
            .limit = limit,
            .kv = (try allocator.alloc(KV, weights.layers.len * 2 * limit * width)).ptr,
            .state = (try allocator.alloc(f32, rows * width)).ptr,
            .tmp = (try allocator.alloc(f32, rows * width)).ptr,
            // QKV is dead by the time the feed-forward layer writes this buffer.
            .ff = (try allocator.alloc(f32, rows * 4 * width)).ptr,
            .act = try allocator.alloc(kernels.Activation, rows * width / block_elements),
            .act_ff = try allocator.alloc(kernels.Activation, rows * 4 * width / block_elements),
            .tiles = (try allocator.alloc(kernels.Pack, (rows + 3) / 4 * 4 * width / block_elements)).ptr,
        };
    }

    fn prepare(self: *State, norm: Norm, hidden: [*]f32, add: ?[*]const f32, tokens: usize) void {
        self.pool.run(tokens, 1, .{
            .norm = .{ .state = self, .norm = norm, .hidden = hidden, .add = add },
        });
    }

    fn projectRange(
        self: *State,
        layer: Linear,
        act: [*]const kernels.Activation,
        dst: [*]f32,
        tokens: usize,
        row_begin: usize,
        row_end: usize,
    ) void {
        kernels.pack(act, self.tiles, tokens, layer.weight.cols / block_elements);
        const step: usize = if (tokens > 4) 16 else 32;
        self.pool.runSplit(row_end - row_begin, step, .{
            .project = .{
                .state = self,
                .layer = layer,
                .act = act,
                .dst = dst,
                .tokens = tokens,
                .row_offset = row_begin,
            },
        });
    }

    fn project(self: *State, layer: Linear, dst: [*]f32, tokens: usize) void {
        self.projectRange(layer, self.act.ptr, dst, tokens, 0, layer.weight.rows);
    }

    fn projectUpGelu(self: *State, layer: Linear, tokens: usize) void {
        kernels.pack(self.act.ptr, self.tiles, tokens, layer.weight.cols / block_elements);
        self.pool.runSplit(layer.weight.rows, block_elements, .{
            .up_gelu = .{ .state = self, .layer = layer, .tokens = tokens },
        });
    }

    pub fn forward(
        self: *State,
        ids: []const Token,
        start: usize,
        first: usize,
        parents: ?[*]const usize,
        abort_cb: ?*const fn (?*anyopaque) callconv(.c) bool,
        abort_data: ?*anyopaque,
    ) error{Cancelled}!void {
        const width = self.weights.width;
        const blocks = width / block_elements;
        var pos = start;
        var count = ids.len - start;
        var hidden = self.state;

        for (ids[start..], 0..) |id, i| {
            const position = runtime.depth(pos + i, parents);
            kernels.embed(self.weights.embedding, id, self.weights.positions + position * width, hidden + i * width);
        }

        var mem = self.kv;
        var pending_add = false;
        for (self.weights.layers, 0..) |layer, layer_idx| {
            if (layer_idx != 0) {
                if (abort_cb) |cb| if (cb(abort_data)) return error.Cancelled;
            }
            const is_last = layer_idx + 1 == self.weights.layers.len;
            const skip = if (is_last) first -| pos else 0;

            self.prepare(layer.attn_norm, hidden, if (pending_add) self.tmp else null, count);
            pending_add = false;

            if (skip == 0) {
                self.project(layer.qkv, self.ff, count);
            } else {
                // Positions < first in the final layer only need K and V (rows width..3*width).
                self.projectRange(layer.qkv, self.act.ptr, self.ff, count, width, 3 * width);
                if (skip < count) {
                    self.projectRange(
                        layer.qkv,
                        self.act.ptr + skip * blocks,
                        self.ff + skip * 3 * width,
                        count - skip,
                        0,
                        width,
                    );
                }
            }

            for (0..count) |t| {
                const kv = mem + 2 * (pos + t) * width;
                const src = self.ff + (3 * t + 1) * width;
                var j: usize = 0;
                while (j < 2 * width) : (j += 8) {
                    const v: @Vector(8, KV) = @floatCast(@as(@Vector(8, f32), src[j..][0..8].*));
                    kv[j..][0..8].* = v;
                }
            }

            if (skip >= count) return;

            hidden += skip * width;
            pos += skip;
            count -= skip;

            const attn_task: Task = .{
                .attn = .{ .state = self, .mem = mem, .pos = pos, .skip = skip, .parents = parents },
            };
            const head_count = width / head_dim;
            if (count == 1 and pos < 64) {
                attn_task.execute(0, head_count);
            } else {
                self.pool.run(count * head_count, 4, attn_task);
            }
            mem += 2 * self.limit * width;

            self.project(layer.proj, self.tmp, count);
            self.prepare(layer.ffn_norm, hidden, self.tmp, count);

            self.projectUpGelu(layer.up, count);
            self.projectRange(layer.down, self.act_ff.ptr, self.tmp, count, 0, layer.down.weight.rows);
            pending_add = true;
        }

        self.prepare(self.weights.final_norm, hidden, if (pending_add) self.tmp else null, count);
        self.project(.{ .weight = self.weights.output }, self.logits, count);
    }
};
