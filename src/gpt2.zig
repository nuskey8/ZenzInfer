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

fn normalize(norm: Norm, x: [*]const f32, out: [*]f32, width: usize, eps: f32) void {
    var sum: f32 = 0;
    for (x[0..width]) |v| sum += v;

    const inv_width: f32 = @floatFromInt(width);
    const mean = sum / inv_width;

    var sq: f32 = 0;
    for (x[0..width]) |v| sq = @mulAdd(f32, v - mean, v - mean, sq);

    const scale = 1 / @sqrt(sq / inv_width + eps);
    for (0..width) |i| {
        out[i] = @mulAdd(f32, (x[i] - mean) * scale, norm.weight[i], norm.bias[i]);
    }
}

const Task = union(enum) {
    norm: struct { state: *State, norm: Norm, hidden: [*]const f32 },
    attn: struct { state: *State, mem: [*]const KV, pos: usize, skip: usize, parents: ?[*]const usize },
    project: struct { state: *State, layer: Linear, dst: [*]f32, tokens: usize },
    gelu: *State,

    pub fn execute(self: *const Task, begin: usize, end: usize) void {
        switch (self.*) {
            .norm => |t| {
                const state = t.state;
                const width = state.weights.width;
                const blocks = width / block_elements;

                for (begin..end) |i| {
                    const dst = state.tmp + i * width;
                    normalize(t.norm, t.hidden + i * width, dst, width, state.weights.epsilon);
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
            .project => |t| kernels.multiply(t.layer, t.state.act.ptr, t.state.tiles, t.dst, t.tokens, begin, end),
            .gelu => |state| kernels.geluQuantize(state.ff + begin, state.act[begin / block_elements .. end / block_elements]),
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
            .act = try allocator.alloc(kernels.Activation, rows * 4 * width / block_elements),
            .tiles = (try allocator.alloc(kernels.Pack, (rows + 3) / 4 * 4 * width / block_elements)).ptr,
        };
    }

    fn prepare(self: *State, norm: Norm, hidden: [*]f32, tokens: usize) void {
        self.pool.run(tokens, 1, .{
            .norm = .{ .state = self, .norm = norm, .hidden = hidden },
        });
    }

    fn project(self: *State, layer: Linear, dst: [*]f32, tokens: usize) void {
        kernels.pack(self.act.ptr, self.tiles, tokens, layer.weight.cols / block_elements);
        const step: usize = if (tokens > 4) 16 else 32;
        self.pool.runSplit(layer.weight.rows, step, .{
            .project = .{ .state = self, .layer = layer, .dst = dst, .tokens = tokens },
        });
    }

    pub fn forward(self: *State, ids: []const Token, start: usize, first: usize, parents: ?[*]const usize) void {
        const width = self.weights.width;
        var pos = start;
        var count = ids.len - start;
        var hidden = self.state;

        for (ids[start..], 0..) |id, i| {
            const position = runtime.depth(pos + i, parents);
            kernels.embed(self.weights.embedding, id, self.weights.positions + position * width, hidden + i * width);
        }

        var mem = self.kv;
        for (self.weights.layers, 0..) |layer, layer_idx| {
            self.prepare(layer.attn_norm, hidden, count);
            self.project(layer.qkv, self.ff, count);

            for (0..count) |t| {
                const kv = mem + 2 * (pos + t) * width;
                const src = self.ff + (3 * t + 1) * width;
                for (0..2 * width) |j| kv[j] = @floatCast(src[j]);
            }

            // At the final layer only positions with requested logits need attention.
            const skip = if (layer_idx + 1 == self.weights.layers.len) first -| pos else 0;
            if (skip >= count) return;

            hidden += skip * width;
            pos += skip;
            count -= skip;

            self.pool.run(count * (width / head_dim), 4, .{
                .attn = .{ .state = self, .mem = mem, .pos = pos, .skip = skip, .parents = parents },
            });
            mem += 2 * self.limit * width;

            self.project(layer.proj, self.tmp, count);
            for (0..count * width) |i| hidden[i] += self.tmp[i];

            self.prepare(layer.ffn_norm, hidden, count);
            self.project(layer.up, self.ff, count);
            self.pool.run(count * 4 * width, 512, .{ .gelu = self });

            self.project(layer.down, self.tmp, count);
            for (0..count * width) |i| hidden[i] += self.tmp[i];
        }

        self.prepare(self.weights.final_norm, hidden, count);
        self.project(.{ .weight = self.weights.output }, self.logits, count);
    }
};
