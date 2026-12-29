const std = @import("std");
const Io = std.Io;
const model = @import("model.zig");
const gpt2 = @import("gpt2.zig");
const hc4 = @import("hc4.zig");
const runtime = @import("runtime.zig");

const Token = model.Token;

pub const Core = struct {
    model: model.Model,
    backend: union(enum) { gpt2: gpt2.State, hc4: hc4.State },
    limit: usize,
    logits: [*]f32,
    cached: []Token,
    valid: usize = 0,

    pub fn init(self: *Core, allocator: std.mem.Allocator, io: Io, path: []const u8, threads: usize, limit: usize) !void {
        if (threads < 1 or threads > 64) return error.InvalidThreadCount;

        var loaded = try model.Model.load(allocator, io, path);
        errdefer loaded.map.destroy(io);

        if (limit == 0 or limit > loaded.context) return error.InvalidContext;

        const rows = @min(limit, runtime.max_batch);
        self.* = .{
            .model = loaded,
            .backend = undefined,
            .limit = limit,
            .logits = (try allocator.alloc(f32, rows * loaded.pieces.len)).ptr,
            .cached = try allocator.alloc(Token, limit),
        };
        self.backend = switch (self.model.weights) {
            .gpt2 => |*weights| .{ .gpt2 = try gpt2.State.init(allocator, weights, io, self.logits, rows, limit) },
            .hc4 => |*weights| .{ .hc4 = try hc4.State.init(allocator, weights, io, self.logits, rows, limit) },
        };
        const workers = try allocator.alloc(std.Thread, threads - 1);
        switch (self.backend) {
            inline else => |*backend| try backend.pool.start(workers),
        }
    }

    pub fn deinit(self: *Core) void {
        switch (self.backend) {
            inline else => |*backend| {
                backend.pool.stop();
                self.model.map.destroy(backend.pool.io);
            },
        }
    }

    pub fn run(self: *Core, ids: []const Token, first: usize, parents: ?[*]const usize, consumer: anytype) !void {
        std.debug.assert(first < ids.len and ids.len <= self.limit);

        var pos: usize = 0;
        while (pos < @min(first, self.valid) and ids[pos] == self.cached[pos]) {
            pos += 1;
        }
        self.valid = pos;

        const vocab = self.model.pieces.len;
        while (pos < ids.len) {
            const end = @min(pos + runtime.max_batch, ids.len);
            switch (self.backend) {
                inline else => |*backend| backend.forward(ids[0..end], pos, first, parents),
            }

            if (@TypeOf(consumer) != @TypeOf(null)) {
                var i = @max(first, pos);
                var logits_ptr = self.logits;
                while (i < end) : (i += 1) {
                    try consumer.consume(i, logits_ptr[0..vocab]);
                    logits_ptr += vocab;
                }
            }
            pos = end;
        }

        // Candidate branches have different paths. Only retain their shared prefix.
        self.valid = if (parents == null) ids.len else first;
        @memcpy(self.cached[0..self.valid], ids[0..self.valid]);
    }
};
