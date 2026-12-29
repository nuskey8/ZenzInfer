const std = @import("std");
const zenz = @import("zenzinfer");

const Engine = zenz.Engine;
const CString = ?[*:0]const u8;
const allocator = std.heap.c_allocator;

pub const CContext = extern struct {
    before: CString = null,
    after: CString = null,
    profile: CString = null,
    topic: CString = null,
    style: CString = null,
    preference: CString = null,
};

fn toContext(raw: ?*const CContext) zenz.Context {
    const c = raw orelse return .{};
    return .{
        .before = if (c.before) |s| std.mem.span(s) else "",
        .after = if (c.after) |s| std.mem.span(s) else "",
        .profile = if (c.profile) |s| std.mem.span(s) else "",
        .topic = if (c.topic) |s| std.mem.span(s) else "",
        .style = if (c.style) |s| std.mem.span(s) else "",
        .preference = if (c.preference) |s| std.mem.span(s) else "",
    };
}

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
    ctx: ?*const CContext,
    max_tokens: usize,
    out: ?*CString,
) CString {
    const result = out orelse return "InvalidArgument";
    result.* = null;

    const e = engine orelse return "InvalidArgument";
    const input = reading orelse return "InvalidArgument";

    const text = e.convert(std.mem.span(input), toContext(ctx), max_tokens) catch |err| {
        return @errorName(err);
    };
    if (std.mem.findScalar(u8, text, 0) != null) return "EmbeddedNul";

    result.* = text.ptr;
    return null;
}

export fn zenz_score(
    engine: ?*Engine,
    reading: CString,
    ctx: ?*const CContext,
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

    e.score(std.mem.span(input), list, toContext(ctx), scores[0..count]) catch |err| {
        return @errorName(err);
    };
    return null;
}
