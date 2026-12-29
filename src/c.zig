const std = @import("std");
const zenz = @import("zenzinfer");

const Engine = zenz.Engine;
const CString = ?[*:0]const u8;
const allocator = std.heap.c_allocator;

export fn zenz_open(path: CString, threads: usize, context: usize, out: ?*?*Engine) CString {
    const handle = out orelse return "InvalidArgument";
    handle.* = null;

    const file_path = path orelse return "InvalidArgument";
    const io = std.Io.Threaded.global_single_threaded.io();
    handle.* = Engine.create(allocator, io, std.mem.span(file_path), threads, context) catch |err| {
        return @errorName(err);
    };
    return null;
}

export fn zenz_close(engine: ?*Engine) void {
    if (engine) |e| e.destroy();
}

export fn zenz_reset(engine: ?*Engine) void {
    if (engine) |e| e.reset();
}

export fn zenz_convert(
    engine: ?*Engine,
    reading: CString,
    before: CString,
    max_tokens: usize,
    out: ?*CString,
) CString {
    const result = out orelse return "InvalidArgument";
    result.* = null;

    const e = engine orelse return "InvalidArgument";
    const input = reading orelse return "InvalidArgument";

    const text = e.convert(std.mem.span(input), std.mem.span(before orelse ""), max_tokens) catch |err| {
        return @errorName(err);
    };
    if (std.mem.findScalar(u8, text, 0) != null) return "EmbeddedNul";

    result.* = text.ptr;
    return null;
}

export fn zenz_score(
    engine: ?*Engine,
    reading: CString,
    before: CString,
    candidates: ?[*]const CString,
    count: usize,
    out: ?[*]zenz.Score,
) CString {
    const e = engine orelse return "InvalidArgument";
    const input = reading orelse return "InvalidArgument";
    if (count == 0) return null;

    const raw_candidates = candidates orelse return "InvalidArgument";
    const scores = out orelse return "InvalidArgument";

    var stack_buf: [64][]const u8 = undefined;
    const list = if (count <= stack_buf.len)
        stack_buf[0..count]
    else
        allocator.alloc([]const u8, count) catch |err| return @errorName(err);
    defer if (count > stack_buf.len) allocator.free(list);

    for (list, 0..) |*slot, i| {
        slot.* = std.mem.span(raw_candidates[i] orelse return "InvalidArgument");
    }

    e.score(std.mem.span(input), list, std.mem.span(before orelse ""), scores[0..count]) catch |err| {
        return @errorName(err);
    };
    return null;
}
