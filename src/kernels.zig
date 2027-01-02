const std = @import("std");
const builtin = @import("builtin");
const cpu = builtin.cpu;
const gguf = @import("gguf.zig");
const dispatch_options = @import("dispatch_options");

const Matrix = gguf.Matrix;
const Q8 = gguf.Q8;
const Linear = gguf.Linear;

const block_elements = gguf.block_elements;
const q5_k_block_bytes = gguf.q5_k_block_bytes;
const q6_k_block_bytes = gguf.q6_k_block_bytes;
const tile_tokens = 16;

const dotprod = cpu.has(.aarch64, .dotprod);
const i8mm = cpu.has(.aarch64, .i8mm);
const avx2 = cpu.has(.x86, .avx2);
const avx_vnni = cpu.has(.x86, .avxvnni);

const Vec4f = @Vector(4, f32);
const Vec4i = @Vector(4, i32);
const Vec8i = @Vector(8, i32);
const Vec16i8 = @Vector(16, i8);
const Vec16u8 = @Vector(16, u8);
const Vec16i16 = @Vector(16, i16);
const Vec32i8 = @Vector(32, i8);
const Vec32u8 = @Vector(32, u8);
const Vec4i16 = @Vector(4, i16);

pub const Activation = struct {
    q: [16]Vec16i8,
    sums: [16]i16,
    pair_sums: [8]i16,
    scale: f32,
};

pub const Pack = if (cpu.arch == .aarch64) struct {
    q: [64]Vec16i8,
    sums: [8]Vec4i16,
    scale: Vec4f,
} else void;

comptime {
    std.debug.assert(@offsetOf(Activation, "q") == 0);
    std.debug.assert(@sizeOf(Activation) == 320);
    if (cpu.arch == .aarch64) {
        std.debug.assert(@offsetOf(Pack, "q") == 0);
        std.debug.assert(@sizeOf(Pack) == 1104);
    }
    std.debug.assert(@offsetOf(Q8Row, "q") == 0);
    std.debug.assert(@sizeOf(Q8Row) == 576);
}

const X86Tier = enum(u8) { uninit = 0, base = 1, avx2 = 2, avxvnni = 3 };
var cached_x86_tier: std.atomic.Value(u8) = .init(0);

fn cpuid(leaf: u32, subleaf: u32) [4]u32 {
    var eax: u32 = undefined;
    var ebx: u32 = undefined;
    var ecx: u32 = undefined;
    var edx: u32 = undefined;
    asm volatile ("cpuid"
        : [eax] "={eax}" (eax),
          [ebx] "={ebx}" (ebx),
          [ecx] "={ecx}" (ecx),
          [edx] "={edx}" (edx),
        : [leaf] "{eax}" (leaf),
          [subleaf] "{ecx}" (subleaf),
    );
    return .{ eax, ebx, ecx, edx };
}

fn xgetbv(xcr: u32) u64 {
    var lo: u32 = undefined;
    var hi: u32 = undefined;
    asm volatile ("xgetbv"
        : [lo] "={eax}" (lo),
          [hi] "={edx}" (hi),
        : [xcr] "{ecx}" (xcr),
    );
    return (@as(u64, hi) << 32) | lo;
}

fn detectX86Tier() X86Tier {
    if (comptime cpu.arch != .x86_64) return .base;
    const val = cached_x86_tier.load(.monotonic);
    if (val != 0) return @fromBackingInt(@intCast(val));

    var tier: X86Tier = .base;
    const leaf0 = cpuid(0, 0);
    if (leaf0[0] >= 7) {
        const leaf1 = cpuid(1, 0);
        const need_ecx1: u32 = (1 << 12) | (1 << 27) | (1 << 28) | (1 << 29); // FMA, OSXSAVE, AVX, F16C
        if ((leaf1[2] & need_ecx1) == need_ecx1 and (xgetbv(0) & 0x6) == 0x6) {
            const leaf7 = cpuid(7, 0);
            if ((leaf7[1] & (1 << 5)) != 0) { // AVX2
                tier = .avx2;
                if (leaf7[0] >= 1) {
                    const leaf7_1 = cpuid(7, 1);
                    if ((leaf7_1[0] & (1 << 4)) != 0) { // AVX-VNNI
                        tier = .avxvnni;
                    }
                }
            }
        }
    }
    cached_x86_tier.store(@backingInt(tier), .monotonic);
    return tier;
}

const ArmTier = enum(u8) { uninit = 0, base = 1, dotprod = 2, i8mm = 3 };
var cached_arm_tier: std.atomic.Value(u8) = .init(0);

fn detectArmTier() ArmTier {
    if (comptime cpu.arch != .aarch64) return .base;
    if (i8mm) return .i8mm;
    const val = cached_arm_tier.load(.monotonic);
    if (val != 0) return @fromBackingInt(@intCast(val));

    var has_dp = dotprod;
    var has_i8mm = false;
    switch (builtin.os.tag) {
        .linux => {
            const getauxval = struct {
                extern "c" fn getauxval(kind: c_ulong) c_ulong;
            }.getauxval;
            const at_hwcap: c_ulong = 16; // AT_HWCAP
            const at_hwcap2: c_ulong = 26; // AT_HWCAP2
            if (!has_dp) has_dp = (getauxval(at_hwcap) & (1 << 20)) != 0; // HWCAP_ASIMDDP
            has_i8mm = (getauxval(at_hwcap2) & (1 << 13)) != 0; // HWCAP2_I8MM
        },
        .windows => {
            const IsProcessorFeaturePresent = struct {
                extern "kernel32" fn IsProcessorFeaturePresent(feature: u32) callconv(.winapi) i32;
            }.IsProcessorFeaturePresent;
            if (!has_dp) has_dp = IsProcessorFeaturePresent(43) != 0; // PF_ARM_V82_DP_INSTRUCTIONS_AVAILABLE
            has_i8mm = IsProcessorFeaturePresent(66) != 0; // PF_ARM_V82_I8MM_INSTRUCTIONS_AVAILABLE
        },
        .macos, .ios => {
            var flag: c_int = 0;
            var len: usize = @sizeOf(c_int);
            if (!has_dp and std.c.sysctlbyname("hw.optional.arm.FEAT_DotProd", &flag, &len, null, 0) == 0) {
                has_dp = flag != 0;
            }
            flag = 0;
            len = @sizeOf(c_int);
            if (std.c.sysctlbyname("hw.optional.arm.FEAT_I8MM", &flag, &len, null, 0) == 0) {
                has_i8mm = flag != 0;
            }
        },
        else => {},
    }
    const tier: ArmTier = if (has_dp and has_i8mm) .i8mm else if (has_dp) .dotprod else .base;
    cached_arm_tier.store(@backingInt(tier), .monotonic);
    return tier;
}

const DispatchExterns = struct {
    extern fn zenz_k_multiply_avx2(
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
    ) callconv(.c) void;

    extern fn zenz_k_multiply_q8_avx2(
        weights: [*]const Q8,
        inputs: *const anyopaque,
        blocks: usize,
        out: [*]f32,
        out_stride: usize,
        tokens: usize,
        begin: usize,
        end: usize,
    ) callconv(.c) void;

    extern fn zenz_k_multiply_q8_avxvnni(
        weights: [*]const Q8,
        inputs: *const anyopaque,
        blocks: usize,
        out: [*]f32,
        out_stride: usize,
        tokens: usize,
        begin: usize,
        end: usize,
    ) callconv(.c) void;

    extern fn zenz_k_pack_dotprod(
        x: *const anyopaque,
        dst: *anyopaque,
        tokens: usize,
        stride: usize,
    ) callconv(.c) void;

    extern fn zenz_k_multiply_dotprod(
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
    ) callconv(.c) void;

    extern fn zenz_k_multiply_q8_dotprod(
        weights: [*]const Q8,
        inputs: *const anyopaque,
        blocks: usize,
        out: [*]f32,
        out_stride: usize,
        tokens: usize,
        begin: usize,
        end: usize,
    ) callconv(.c) void;

    extern fn zenz_k_multiply_q8_i8mm(
        weights: [*]const Q8,
        inputs: *const anyopaque,
        blocks: usize,
        out: [*]f32,
        out_stride: usize,
        tokens: usize,
        begin: usize,
        end: usize,
    ) callconv(.c) void;
};

const Scales5 = struct {
    s: [8]i16,
    m: [8]i16,
};

inline fn loadUnaligned(comptime T: type, ptr: anytype) T {
    return @as(*align(1) const T, @ptrCast(ptr)).*;
}

inline fn loadHalf(ptr: [*]const u8) f32 {
    return @floatCast(loadUnaligned(f16, ptr));
}

inline fn splat4(x: f32) Vec4f {
    return @splat(x);
}

inline fn scales5(w: [*]const u8) Scales5 {
    var scales: Scales5 = undefined;
    inline for (0..4) |i| {
        scales.s[i] = w[4 + i] & 63;
        scales.m[i] = w[8 + i] & 63;
        scales.s[i + 4] = (w[12 + i] & 15) | ((w[4 + i] >> 6) << 4);
        scales.m[i + 4] = (w[12 + i] >> 4) | ((w[8 + i] >> 6) << 4);
    }
    return scales;
}

inline fn scale6(w: [*]const u8, index: usize) i16 {
    return @as(i8, @bitCast(w[192 + index]));
}

pub fn embed(w: Matrix, id: gguf.Token, pos: [*]const f32, out: [*]f32) void {
    var block_ptr = w.data + @as(usize, id) * w.stride();
    const Vec16f = @Vector(16, f32);

    for (0..w.cols / block_elements) |block| {
        const dst = out + block_elements * block;
        const base = pos + block_elements * block;

        if (w.five) {
            const sc = scales5(block_ptr);
            const d = loadHalf(block_ptr);
            const min_scale = loadHalf(block_ptr + 2);

            inline for (0..16) |k| {
                const g = k / 2;
                const q: Vec16f = @floatFromInt(unpack(true, k, block_ptr));
                const scale: Vec16f = @splat(d * @as(f32, @floatFromInt(sc.s[g])));
                const min_v: Vec16f = @splat(-min_scale * @as(f32, @floatFromInt(sc.m[g])));
                const b: Vec16f = loadUnaligned(Vec16f, base + k * 16);
                dst[k * 16 ..][0..16].* = b + @mulAdd(Vec16f, scale, q, min_v);
            }
            block_ptr += q5_k_block_bytes;
        } else {
            const d = loadHalf(block_ptr + 208);

            inline for (0..16) |k| {
                const q: Vec16f = @floatFromInt(unpack(false, k, block_ptr));
                const scale: Vec16f = @splat(d * @as(f32, @floatFromInt(scale6(block_ptr, k))));
                const b: Vec16f = loadUnaligned(Vec16f, base + k * 16);
                dst[k * 16 ..][0..16].* = @mulAdd(Vec16f, scale, q, b);
            }
            block_ptr += q6_k_block_bytes;
        }
    }
}

pub fn quantize(x: [*]const f32, out: []Activation) void {
    for (out, 0..) |*act, block_idx| {
        const block = x + block_idx * block_elements;
        var high: Vec4f = @splat(0);
        for (0..64) |i| {
            high = @max(high, @abs(loadUnaligned(Vec4f, block + 4 * i)));
        }

        const peak = @reduce(.Max, high);
        const inv_scale: f32 = if (peak > 1e-30) 127.0 / peak else 0;
        act.scale = peak / 127.0;

        for (&act.q, 0..) |*q, i| {
            const Vec16f = @Vector(16, f32);
            const values = loadUnaligned(Vec16f, block + 16 * i) * @as(Vec16f, @splat(inv_scale));
            // Adding the float with ULP 1 rounds to nearest even, matching FCVTNS.
            const magic: Vec16f = @splat(0x1.8p23);
            const rounded: @Vector(16, i32) =
                @as(@Vector(16, i32), @bitCast(values + magic)) -% @as(@Vector(16, i32), @bitCast(magic));
            q.* = @truncate(rounded);
            act.sums[i] = @reduce(.Add, @as(@Vector(16, i16), q.*));
        }
        inline for (0..8) |k| {
            act.pair_sums[k] = act.sums[2 * k] + act.sums[2 * k + 1];
        }
    }
}

fn geluScalar(x: f32) f32 {
    return 0.5 * x * (1 + std.math.tanh(0.79788456 * x * @mulAdd(f32, 0.044715 * x, x, 1)));
}

// GELU(x) = x / (1 + exp(-2t)). Range reduction leaves |r| <= ln(2)/2.
inline fn gelu4(x: Vec4f) Vec4f {
    const t = splat4(-1.59576912) * x * @mulAdd(Vec4f, splat4(0.044715) * x, x, splat4(1));
    const z = @min(splat4(24), @max(splat4(-24), t));
    const m = @mulAdd(Vec4f, z, splat4(std.math.log2e), splat4(0x1.8p23));
    const r = @mulAdd(Vec4f, m - splat4(0x1.8p23), splat4(-std.math.ln2), z);

    var poly = splat4(1.0 / 720.0);
    inline for (.{ 1.0 / 120.0, 1.0 / 24.0, 1.0 / 6.0, 0.5, 1.0, 1.0 }) |coeff| {
        poly = @mulAdd(Vec4f, poly, r, splat4(coeff));
    }

    const powers: @Vector(4, u32) =
        (@as(@Vector(4, u32), @bitCast(m)) +% @as(@Vector(4, u32), @splat(127))) << @splat(23);
    const y = x / @mulAdd(Vec4f, poly, @bitCast(powers), splat4(1));
    return @select(f32, t > splat4(20), splat4(0), y);
}

pub fn geluQuantize(input: [*]const f32, out: []Activation) void {
    for (out, 0..) |*act, block_idx| {
        const x = input + block_idx * block_elements;
        var high: Vec4f = @splat(0);
        for (0..64) |j| {
            high = @max(high, loadUnaligned(Vec4f, x + j * 4));
        }
        const peak = @reduce(.Max, high);

        // Positive GELU is increasing and |GELU(x<0)| < 0.18.
        if (peak < 0.5) {
            var buf: [block_elements]f32 = undefined;
            for (&buf, 0..) |*v, i| v.* = geluScalar(x[i]);
            quantize(&buf, act[0..1]);
            continue;
        }

        const max_value = geluScalar(peak);
        act.scale = max_value / 127;
        const mul = splat4(127 / max_value);

        for (&act.q, 0..) |*q, i| {
            var rounded: [4]Vec4i = undefined;
            inline for (0..4) |j| {
                const row = x + 16 * i + 4 * j;
                const scaled = gelu4(loadUnaligned(Vec4f, row)) * mul;
                const magic = splat4(0x1.8p23);
                const nearest = scaled + magic;
                var v = @as(Vec4i, @bitCast(nearest)) -% @as(Vec4i, @bitCast(magic));

                // Recheck only values close enough to a Q8 boundary to change rounding.
                const edge = @abs(scaled - (nearest - magic)) > splat4(0.4995);
                if (@reduce(.Or, edge)) {
                    inline for (0..4) |lane| {
                        if (edge[lane]) {
                            const exact = geluScalar(row[lane]) * mul[0] + magic[0];
                            v[lane] = @as(i32, @bitCast(exact)) -% @as(i32, @bitCast(magic[0]));
                        }
                    }
                }
                rounded[j] = v;
            }
            q.* = @truncate(@as(@Vector(16, i32), @bitCast(rounded)));
            act.sums[i] = @reduce(.Add, @as(@Vector(16, i16), q.*));
        }
        inline for (0..8) |k| {
            act.pair_sums[k] = act.sums[2 * k] + act.sums[2 * k + 1];
        }
    }
}

inline fn unpack(comptime five: bool, comptime index: usize, w: [*]const u8) Vec16i8 {
    const g = index / 2;
    const lane = index % 2 * 16;
    const a = loadUnaligned(Vec16u8, w + (if (five) 48 + g / 2 * 32 else g / 4 * 64 + g % 2 * 32) + lane);
    const b = loadUnaligned(Vec16u8, w + (if (five) 16 else 128 + g / 4 * 32) + lane);
    const lo = if ((if (five) g else g / 2) % 2 == 1) a >> @splat(4) else a & @as(Vec16u8, @splat(15));

    if (five) {
        const hi = @select(
            u8,
            (b & @as(Vec16u8, @splat(1 << g))) != @as(Vec16u8, @splat(0)),
            @as(Vec16u8, @splat(16)),
            @as(Vec16u8, @splat(0)),
        );
        return @bitCast(lo | hi);
    }

    const hi = if (g % 4 == 3) b >> @splat(2) else b << @splat(4 - 2 * (g % 4));
    return @bitCast((lo | (hi & @as(Vec16u8, @splat(48)))) -% @as(Vec16u8, @splat(32)));
}

inline fn sdot(acc: Vec4i, a: Vec16i8, b: Vec16i8) Vec4i {
    return asm ("sdot %[r].4s, %[a].16b, %[b].16b"
        : [r] "=w" (-> Vec4i),
        : [sum] "0" (acc),
          [a] "w" (a),
          [b] "w" (b),
    );
}

inline fn smmla(acc: Vec4i, a: Vec16i8, b: Vec16i8) Vec4i {
    return asm ("smmla %[r].4s, %[a].16b, %[b].16b"
        : [r] "=w" (-> Vec4i),
        : [sum] "0" (acc),
          [a] "w" (a),
          [b] "w" (b),
    );
}

inline fn zipLo8(a: Vec16i8, b: Vec16i8) Vec16i8 {
    const a2: @Vector(2, u64) = @bitCast(a);
    const b2: @Vector(2, u64) = @bitCast(b);
    return @bitCast(@shuffle(u64, a2, b2, @Vector(2, i32){ 0, ~@as(i32, 0) }));
}

inline fn zipHi8(a: Vec16i8, b: Vec16i8) Vec16i8 {
    const a2: @Vector(2, u64) = @bitCast(a);
    const b2: @Vector(2, u64) = @bitCast(b);
    return @bitCast(@shuffle(u64, a2, b2, @Vector(2, i32){ 1, ~@as(i32, 1) }));
}

inline fn pairwiseAdd(a: Vec4i, b: Vec4i) Vec4i {
    if (cpu.arch == .aarch64) {
        return asm ("addp %[r].4s, %[a].4s, %[b].4s"
            : [r] "=w" (-> Vec4i),
            : [a] "w" (a),
              [b] "w" (b),
        );
    }
    return @shuffle(i32, a, b, @Vector(4, i32){ 0, 2, -1, -3 }) +
        @shuffle(i32, a, b, @Vector(4, i32){ 1, 3, -2, -4 });
}

inline fn dotGroup(comptime five: bool, comptime start: usize, w: [*]const u8, x: *const Activation) Vec4i {
    var v: [4]Vec4i = undefined;
    inline for (0..4) |j| {
        const k = start + j * (if (five) 2 else 1);
        v[j] = sdot(@splat(0), unpack(five, k, w), x.q[k]);
        if (five) {
            v[j] = sdot(v[j], unpack(true, k + 1, w), x.q[k + 1]);
        }
    }
    return pairwiseAdd(pairwiseAdd(v[0], v[1]), pairwiseAdd(v[2], v[3]));
}

inline fn dotTile(comptime index: usize, comptime split: bool, x: *const Pack, w: Vec16i8, init: Vec4i) Vec4i {
    if (split) {
        var acc0 = init;
        var acc1: Vec4i = @splat(0);
        acc0 = asm ("sdot %[r].4s, %[x].16b, %[w].4b[0]"
            : [r] "=w" (-> Vec4i),
            : [sum] "0" (acc0),
              [x] "w" (x.q[index * 4 + 0]),
              [w] "w" (w),
        );
        acc1 = asm ("sdot %[r].4s, %[x].16b, %[w].4b[1]"
            : [r] "=w" (-> Vec4i),
            : [sum] "0" (acc1),
              [x] "w" (x.q[index * 4 + 1]),
              [w] "w" (w),
        );
        acc0 = asm ("sdot %[r].4s, %[x].16b, %[w].4b[2]"
            : [r] "=w" (-> Vec4i),
            : [sum] "0" (acc0),
              [x] "w" (x.q[index * 4 + 2]),
              [w] "w" (w),
        );
        acc1 = asm ("sdot %[r].4s, %[x].16b, %[w].4b[3]"
            : [r] "=w" (-> Vec4i),
            : [sum] "0" (acc1),
              [x] "w" (x.q[index * 4 + 3]),
              [w] "w" (w),
        );
        return acc0 + acc1;
    }
    var acc = init;
    inline for (0..4) |lane| {
        acc = asm ("sdot %[r].4s, %[x].16b, %[w].4b[" ++ "0123"[lane .. lane + 1] ++ "]"
            : [r] "=w" (-> Vec4i),
            : [sum] "0" (acc),
              [x] "w" (x.q[index * 4 + lane]),
              [w] "w" (w),
        );
    }
    return acc;
}

pub fn packLocal(x: [*]const Activation, dst: [*]Pack, tokens: usize, stride: usize) void {
    if (!dotprod) return;

    // Up to four four-token tiles share each decoded weight block.
    var start: usize = 0;
    while (start + 1 < tokens) : (start += tile_tokens) {
        const tiles: usize = (@min(tokens - start, tile_tokens) + 3) / 4;
        for (0..tiles) |tile| {
            for (0..stride) |b| {
                const packed_tile = &dst[start / 4 * stride + b * tiles + tile];
                var inputs: [4]*const Activation = undefined;

                inline for (0..4) |j| {
                    const src = &x[@min(start + tile * 4 + j, tokens - 1) * stride + b];
                    inputs[j] = src;
                    packed_tile.scale[j] = src.scale;
                    inline for (0..8) |k| {
                        packed_tile.sums[k][j] = src.pair_sums[k];
                    }
                }

                for (0..16) |k| {
                    const r0: Vec4i = @bitCast(inputs[0].q[k]);
                    const r1: Vec4i = @bitCast(inputs[1].q[k]);
                    const r2: Vec4i = @bitCast(inputs[2].q[k]);
                    const r3: Vec4i = @bitCast(inputs[3].q[k]);
                    const t0 = @shuffle(i32, r0, r1, @Vector(4, i32){ 0, ~@as(i32, 0), 2, ~@as(i32, 2) });
                    const t1 = @shuffle(i32, r0, r1, @Vector(4, i32){ 1, ~@as(i32, 1), 3, ~@as(i32, 3) });
                    const t2 = @shuffle(i32, r2, r3, @Vector(4, i32){ 0, ~@as(i32, 0), 2, ~@as(i32, 2) });
                    const t3 = @shuffle(i32, r2, r3, @Vector(4, i32){ 1, ~@as(i32, 1), 3, ~@as(i32, 3) });
                    packed_tile.q[4 * k + 0] = @bitCast(@shuffle(i32, t0, t2, @Vector(4, i32){ 0, 1, ~@as(i32, 0), ~@as(i32, 1) }));
                    packed_tile.q[4 * k + 1] = @bitCast(@shuffle(i32, t1, t3, @Vector(4, i32){ 0, 1, ~@as(i32, 0), ~@as(i32, 1) }));
                    packed_tile.q[4 * k + 2] = @bitCast(@shuffle(i32, t0, t2, @Vector(4, i32){ 2, 3, ~@as(i32, 2), ~@as(i32, 3) }));
                    packed_tile.q[4 * k + 3] = @bitCast(@shuffle(i32, t1, t3, @Vector(4, i32){ 2, 3, ~@as(i32, 2), ~@as(i32, 3) }));
                }
            }
        }
    }
}

pub fn pack(x: [*]const Activation, dst: [*]Pack, tokens: usize, stride: usize) void {
    if (comptime dispatch_options.arm_dotprod) {
        if (detectArmTier() != .base) {
            if (tokens > 1) DispatchExterns.zenz_k_pack_dotprod(x, dst, tokens, stride);
            return;
        }
    }
    packLocal(x, dst, tokens, stride);
}

// Separate specializations keep the register saves for larger tiles out of short decodes.
noinline fn prefill(
    comptime five: bool,
    comptime tile_count: usize,
    layer: Linear,
    x: [*]const Pack,
    out: [*]f32,
    begin: usize,
    end: usize,
    token_count: usize,
) void {
    @setEvalBranchQuota(4000);
    const w = layer.weight;
    const stride = w.cols / block_elements;
    const block_bytes = if (five) q5_k_block_bytes else q6_k_block_bytes;

    for (begin..end) |row| {
        var sums: [tile_count]Vec4f = @splat(@splat(0));

        for (0..stride) |b| {
            const block_ptr = w.data + (row * stride + b) * block_bytes;

            // Keep a base register. LLVM otherwise emits a SUB for almost every Q5 load.
            const base = asm (""
                : [r] "=r" (-> [*]const Pack),
                : [src] "0" (x + b * tile_count),
            );

            var acc: [tile_count]Vec4i = @splat(@splat(0));

            if (five) {
                inline for (0..8) |g| {
                    const lo = unpack(true, 2 * g, block_ptr);
                    const hi = unpack(true, 2 * g + 1, block_ptr);
                    const s_g: i32 = if (g < 4)
                        block_ptr[4 + g] & 63
                    else
                        (block_ptr[8 + g] & 15) | ((block_ptr[g] >> 6) << 4);
                    const s_v: Vec4i = @splat(s_g);

                    inline for (0..tile_count) |i| {
                        const tile = &base[i];
                        const split = tile_count <= 2;
                        const a = dotTile(2 * g, split, tile, lo, @splat(0));
                        const total = if (split)
                            a + dotTile(2 * g + 1, true, tile, hi, @splat(0))
                        else
                            dotTile(2 * g + 1, false, tile, hi, a);
                        acc[i] += total * s_v;
                    }
                }
            } else {
                inline for (0..16) |k| {
                    const wk = unpack(false, k, block_ptr);
                    const s_v: Vec4i = @splat(@as(i32, scale6(block_ptr, k)));
                    const split = tile_count <= 2;
                    inline for (0..tile_count) |i| {
                        acc[i] += dotTile(k, split, &base[i], wk, @splat(0)) * s_v;
                    }
                }
            }

            const d: Vec4f = @splat(loadHalf(block_ptr + (if (five) 0 else 208)));
            if (five) {
                const sc = scales5(block_ptr);
                const neg_dmin: Vec4f = @splat(-loadHalf(block_ptr + 2));
                inline for (0..tile_count) |i| {
                    var sub: Vec4i = @splat(0);
                    inline for (0..8) |g| {
                        sub += @as(Vec4i, base[i].sums[g]) * @as(Vec4i, @splat(@as(i32, sc.m[g])));
                    }
                    const v = @mulAdd(Vec4f, neg_dmin, @floatFromInt(sub), d * @as(Vec4f, @floatFromInt(acc[i])));
                    sums[i] = @mulAdd(Vec4f, v, base[i].scale, sums[i]);
                }
            } else {
                inline for (0..tile_count) |i| {
                    const v = d * @as(Vec4f, @floatFromInt(acc[i]));
                    sums[i] = @mulAdd(Vec4f, v, base[i].scale, sums[i]);
                }
            }
        }

        const bias = if (layer.bias) |b| b[row] else 0;
        inline for (0..tile_count) |i| {
            const v = sums[i] + @as(Vec4f, @splat(bias));
            inline for (0..4) |j| {
                if (4 * i + j < token_count) {
                    out[(4 * i + j) * w.rows + row] = v[j];
                }
            }
        }
    }
}

inline fn dotBlockVec(comptime five: bool, block_ptr: [*]const u8, x: *const Activation, sc: Scales5) Vec4i {
    var acc: Vec4i = @splat(0);
    inline for (0..if (five) 2 else 4) |i| {
        const scales: Vec4i = if (five)
            loadUnaligned(Vec4i16, sc.s[i * 4 ..].ptr)
        else
            loadUnaligned(@Vector(4, i8), block_ptr + 192 + i * 4);
        acc += dotGroup(five, i * (if (five) 8 else 4), block_ptr, x) * scales;
    }
    return acc;
}

inline fn avx2AbsI8(w: Vec32i8) Vec32u8 {
    return @bitCast(asm ("vpsignb %[w], %[w], %[r]"
        : [r] "=x" (-> Vec32i8),
        : [w] "x" (w),
    ));
}

inline fn avx2SignI8(x: Vec32i8, w: Vec32i8) Vec32i8 {
    return asm ("vpsignb %[w], %[x], %[r]"
        : [r] "=x" (-> Vec32i8),
        : [w] "x" (w),
          [x] "x" (x),
    );
}

inline fn avx2DotQ8(aw: Vec32u8, w: Vec32i8, x: Vec32i8) Vec8i {
    const sx = avx2SignI8(x, w);
    if (avx_vnni) {
        const zero: Vec8i = @splat(0);
        return asm ("{vex} vpdpbusd %[sx], %[aw], %[acc]"
            : [acc] "=x" (-> Vec8i),
            : [init] "0" (zero),
              [sx] "x" (sx),
              [aw] "x" (aw),
        );
    }
    const pairs = asm ("vpmaddubsw %[sx], %[aw], %[r]"
        : [r] "=x" (-> Vec16i16),
        : [sx] "x" (sx),
          [aw] "x" (aw),
    );
    const ones: Vec16i16 = @splat(1);
    return asm ("vpmaddwd %[ones], %[p], %[r]"
        : [r] "=x" (-> Vec8i),
        : [ones] "x" (ones),
          [p] "x" (pairs),
    );
}

inline fn avx2Hadd8(a: Vec8i, b: Vec8i) Vec8i {
    return asm ("vphaddd %[b], %[a], %[r]"
        : [r] "=x" (-> Vec8i),
        : [a] "x" (a),
          [b] "x" (b),
    );
}

inline fn avx2Reduce4x8(d0: Vec8i, d1: Vec8i, d2: Vec8i, d3: Vec8i) Vec4i {
    const p = avx2Hadd8(avx2Hadd8(d0, d1), avx2Hadd8(d2, d3));
    const lo = @shuffle(i32, p, undefined, @Vector(4, i32){ 0, 1, 2, 3 });
    const hi = @shuffle(i32, p, undefined, @Vector(4, i32){ 4, 5, 6, 7 });
    return lo + hi;
}

inline fn avx2Unpack32(comptime five: bool, comptime g: usize, block_ptr: [*]const u8) Vec32u8 {
    const a = loadUnaligned(Vec32u8, block_ptr + (if (five) 48 + g / 2 * 32 else g / 4 * 64 + g % 2 * 32));
    const b = loadUnaligned(Vec32u8, block_ptr + (if (five) 16 else 128 + g / 4 * 32));
    const lo = (a >> @splat(4 * ((if (five) g else g / 2) % 2))) & @as(Vec32u8, @splat(15));
    const hi = (b >> @splat(if (five) g else 2 * (g % 4))) & @as(Vec32u8, @splat(if (five) 1 else 3));
    return lo | (hi << @splat(4));
}

inline fn avx2DotScaleAcc(acc: Vec8i, q: Vec32u8, values: Vec32u8, scale: Vec16i16) Vec8i {
    const pairs = asm ("vpmaddubsw %[x], %[q], %[r]"
        : [r] "=x" (-> Vec16i16),
        : [x] "x" (values),
          [q] "x" (q),
    );
    return acc + asm ("vpmaddwd %[s], %[p], %[r]"
        : [r] "=x" (-> Vec8i),
        : [s] "x" (scale),
          [p] "x" (pairs),
    );
}

inline fn dotBlock(comptime five: bool, block_ptr: [*]const u8, x: *const Activation, sc: Scales5) i32 {
    if (dotprod) {
        return @reduce(.Add, dotBlockVec(five, block_ptr, x, sc));
    }

    if (avx2) {
        var acc: Vec8i = @splat(0);
        var correction: i32 = 0;

        inline for (0..8) |g| {
            const q = avx2Unpack32(five, g, block_ptr);
            const values = loadUnaligned(Vec32u8, &x.q[2 * g]);
            const lo_scale = if (five) sc.s[g] else scale6(block_ptr, 2 * g);
            const hi_scale = if (five) lo_scale else scale6(block_ptr, 2 * g + 1);
            const scale: Vec16i16 = @bitCast([2]@Vector(8, i16){ @splat(lo_scale), @splat(hi_scale) });

            acc = avx2DotScaleAcc(acc, q, values, scale);

            if (!five) {
                correction += 32 * (@as(i32, lo_scale) * x.sums[2 * g] + @as(i32, hi_scale) * x.sums[2 * g + 1]);
            }
        }
        return @reduce(.Add, acc) - correction;
    }

    var sum: i32 = 0;
    inline for (0..16) |i| {
        const prod = @as(Vec16i16, unpack(five, i, block_ptr)) * @as(Vec16i16, x.q[i]);
        sum += @reduce(.Add, @as(@Vector(16, i32), prod)) * (if (five) sc.s[i / 2] else scale6(block_ptr, i));
    }
    return sum;
}

// Unpacks each Q5_K/Q6_K weight block once and reuses it across `token_count` tokens on AVX2.
noinline fn rowsAvx2(
    comptime five: bool,
    comptime token_count: usize,
    layer: Linear,
    x: [*]const Activation,
    out: [*]f32,
    begin: usize,
    end: usize,
) void {
    const w = layer.weight;
    const stride = w.cols / block_elements;
    const block_bytes = if (five) q5_k_block_bytes else q6_k_block_bytes;

    for (begin..end) |row| {
        var sums: [token_count]f32 = @splat(0);

        for (0..stride) |b| {
            const block_ptr = w.data + (row * stride + b) * block_bytes;
            const sc = if (five) scales5(block_ptr) else undefined;
            const d = loadHalf(block_ptr + (if (five) 0 else 208));

            var acc: [token_count]Vec8i = @splat(@splat(0));
            var corr: [token_count]i32 = @splat(0);

            inline for (0..8) |g| {
                const q = avx2Unpack32(five, g, block_ptr);
                const lo_scale = if (five) sc.s[g] else scale6(block_ptr, 2 * g);
                const hi_scale = if (five) lo_scale else scale6(block_ptr, 2 * g + 1);
                const scale: Vec16i16 = @bitCast([2]@Vector(8, i16){ @splat(lo_scale), @splat(hi_scale) });

                inline for (0..token_count) |t| {
                    const act = &x[t * stride + b];
                    const values = loadUnaligned(Vec32u8, &act.q[2 * g]);
                    acc[t] = avx2DotScaleAcc(acc[t], q, values, scale);
                    if (!five) {
                        corr[t] += 32 * (@as(i32, lo_scale) * act.sums[2 * g] + @as(i32, hi_scale) * act.sums[2 * g + 1]);
                    }
                }
            }

            const neg_dmin = if (five) -loadHalf(block_ptr + 2) else 0;
            const m_vec: @Vector(8, i32) = if (five) @as(@Vector(8, i16), sc.m) else undefined;
            inline for (0..token_count) |t| {
                const act = &x[t * stride + b];
                const total = @reduce(.Add, acc[t]) - (if (five) @as(i32, 0) else corr[t]);
                var v = d * @as(f32, @floatFromInt(total));
                if (five) {
                    const p_vec: @Vector(8, i32) = @as(@Vector(8, i16), act.pair_sums);
                    const sub = @reduce(.Add, m_vec * p_vec);
                    v = @mulAdd(f32, neg_dmin, @floatFromInt(sub), v);
                }
                sums[t] = @mulAdd(f32, v, act.scale, sums[t]);
            }
        }

        const bias = if (layer.bias) |b| b[row] else 0;
        inline for (0..token_count) |t| {
            out[t * w.rows + row] = bias + sums[t];
        }
    }
}

// Four output rows share each 256-bit activation load on AVX2 for 1-token decode.
noinline fn rows1x4Avx2(
    comptime five: bool,
    layer: Linear,
    x: [*]const Activation,
    out: [*]f32,
    begin: usize,
    end: usize,
) void {
    const w = layer.weight;
    const stride = w.cols / block_elements;
    const block_bytes = if (five) q5_k_block_bytes else q6_k_block_bytes;
    const row_bytes = stride * block_bytes;

    var row = begin;
    while (row + 4 <= end) : (row += 4) {
        var acc_f: Vec4f = @splat(0);
        var w_ptrs: [4][*]const u8 = undefined;
        inline for (0..4) |j| {
            w_ptrs[j] = w.data + (row + j) * row_bytes;
        }

        for (0..stride) |b| {
            const act = &x[b];
            var dot_vecs: [4]Vec8i = @splat(@splat(0));
            var corr: Vec4i = @splat(0);

            if (five) {
                const m_lo: Vec32u8 = @splat(15);
                const m_hi: Vec32u8 = @splat(16);
                // Process 2 groups per iteration so LLVM keeps live YMM vectors within 16 regs.
                for (0..4) |pair| {
                    const g0 = 2 * pair;
                    const g1 = 2 * pair + 1;
                    const v0 = loadUnaligned(Vec32u8, &act.q[2 * g0]);
                    const v1 = loadUnaligned(Vec32u8, &act.q[2 * g1]);
                    const shift0: @Vector(32, u3) = @splat(@intCast(g0));
                    const shift1: @Vector(32, u3) = @splat(@intCast(g1));

                    inline for (0..4) |j| {
                        const bp = w_ptrs[j];
                        const ql = loadUnaligned(Vec32u8, bp + 48 + pair * 32);
                        const qh = loadUnaligned(Vec32u8, bp + 16);

                        const q0 = (ql & m_lo) | (((qh >> shift0) << @splat(4)) & m_hi);
                        const s0: i16 = if (pair < 2)
                            bp[4 + g0] & 63
                        else
                            (bp[8 + g0] & 15) | ((bp[g0] >> 6) << 4);
                        dot_vecs[j] = avx2DotScaleAcc(dot_vecs[j], q0, v0, @splat(s0));

                        const q1 = (ql >> @splat(4)) | (((qh >> shift1) << @splat(4)) & m_hi);
                        const s1: i16 = if (pair < 2)
                            bp[4 + g1] & 63
                        else
                            (bp[8 + g1] & 15) | ((bp[g1] >> 6) << 4);
                        dot_vecs[j] = avx2DotScaleAcc(dot_vecs[j], q1, v1, @splat(s1));
                    }
                }
            } else {
                const m_lo: Vec32u8 = @splat(15);
                const m_hi: Vec32u8 = @splat(48);
                // Process each 128-element half sequentially; each half reads disjoint ql0/ql1/qh.
                for (0..2) |half| {
                    const g_base = half * 4;
                    const v0 = loadUnaligned(Vec32u8, &act.q[2 * (g_base + 0)]);
                    const v1 = loadUnaligned(Vec32u8, &act.q[2 * (g_base + 1)]);
                    const v2 = loadUnaligned(Vec32u8, &act.q[2 * (g_base + 2)]);
                    const v3 = loadUnaligned(Vec32u8, &act.q[2 * (g_base + 3)]);

                    inline for (0..4) |j| {
                        const bp = w_ptrs[j];
                        const ql0 = loadUnaligned(Vec32u8, bp + half * 64);
                        const ql1 = loadUnaligned(Vec32u8, bp + half * 64 + 32);
                        const qh = loadUnaligned(Vec32u8, bp + 128 + half * 32);

                        const q0 = (ql0 & m_lo) | ((qh << @splat(4)) & m_hi);
                        const q1 = (ql1 & m_lo) | ((qh << @splat(2)) & m_hi);
                        const q2 = (ql0 >> @splat(4)) | (qh & m_hi);
                        const q3 = (ql1 >> @splat(4)) | ((qh >> @splat(2)) & m_hi);

                        const qs = [4]Vec32u8{ q0, q1, q2, q3 };
                        const vs = [4]Vec32u8{ v0, v1, v2, v3 };
                        inline for (0..4) |sub| {
                            const g = g_base + sub;
                            const lo_scale = scale6(bp, 2 * g);
                            const hi_scale = scale6(bp, 2 * g + 1);
                            const scale: Vec16i16 = @bitCast([2]@Vector(8, i16){ @splat(lo_scale), @splat(hi_scale) });
                            dot_vecs[j] = avx2DotScaleAcc(dot_vecs[j], qs[sub], vs[sub], scale);
                            corr[j] += 32 * (@as(i32, lo_scale) * act.sums[2 * g] + @as(i32, hi_scale) * act.sums[2 * g + 1]);
                        }
                    }
                }
            }

            var ds: Vec4f = undefined;
            var dmins: Vec4f = undefined;
            var subs: Vec4i = undefined;
            const p_vec: @Vector(8, i32) = if (five) @as(@Vector(8, i16), act.pair_sums) else undefined;

            inline for (0..4) |j| {
                const bp = w_ptrs[j];
                w_ptrs[j] = bp + block_bytes;
                ds[j] = loadHalf(bp + (if (five) 0 else 208));
                if (five) {
                    const sc = scales5(bp);
                    dmins[j] = -loadHalf(bp + 2);
                    const m_vec: @Vector(8, i32) = @as(@Vector(8, i16), sc.m);
                    subs[j] = @reduce(.Add, m_vec * p_vec);
                }
            }

            const dots = avx2Reduce4x8(dot_vecs[0], dot_vecs[1], dot_vecs[2], dot_vecs[3]) - (if (five) @as(Vec4i, @splat(0)) else corr);
            var v = ds * @as(Vec4f, @floatFromInt(dots));
            if (five) {
                v = @mulAdd(Vec4f, dmins, @floatFromInt(subs), v);
            }
            acc_f = @mulAdd(Vec4f, v, splat4(act.scale), acc_f);
        }

        if (layer.bias) |bias| {
            acc_f += loadUnaligned(Vec4f, bias + row);
        }
        out[row..][0..4].* = acc_f;
    }

    if (row < end) {
        rows(five, 1, layer, x, out, row, end);
    }
}

noinline fn rows(
    comptime five: bool,
    comptime token_count: usize,
    layer: Linear,
    x: [*]const Activation,
    out: [*]f32,
    begin: usize,
    end: usize,
) void {
    const w = layer.weight;
    const stride = w.cols / block_elements;
    const block_bytes = if (five) q5_k_block_bytes else q6_k_block_bytes;

    for (begin..end) |row| {
        var sums: [token_count]f32 = @splat(0);

        for (0..stride) |b| {
            const block_ptr = w.data + (row * stride + b) * block_bytes;
            const sc = if (five) scales5(block_ptr) else undefined;
            const d = loadHalf(block_ptr + (if (five) 0 else 208));

            inline for (0..token_count) |j| {
                const act = &x[j * stride + b];
                const sum = dotBlock(five, block_ptr, act, sc);
                var v = d * @as(f32, @floatFromInt(sum));
                if (five) {
                    const m_vec: @Vector(8, i16) = sc.m;
                    const p_vec: @Vector(8, i16) = act.pair_sums;
                    const sub = @reduce(.Add, @as(@Vector(8, i32), m_vec) * @as(@Vector(8, i32), p_vec));
                    v = @mulAdd(f32, -loadHalf(block_ptr + 2), @floatFromInt(sub), v);
                }
                sums[j] = @mulAdd(f32, v, act.scale, sums[j]);
            }
        }

        const bias = if (layer.bias) |b| b[row] else 0;
        inline for (0..token_count) |j| {
            out[j * w.rows + row] = bias + sums[j];
        }
    }
}

// Four output rows share each input load using byte-disjoint weight subsets so zero registers spill.
noinline fn rows1x4(
    comptime five: bool,
    layer: Linear,
    x: [*]const Activation,
    out: [*]f32,
    begin: usize,
    end: usize,
) void {
    const w = layer.weight;
    const stride = w.cols / block_elements;
    const block_bytes = if (five) q5_k_block_bytes else q6_k_block_bytes;
    const row_bytes = stride * block_bytes;

    var row = begin;
    while (row + 4 <= end) : (row += 4) {
        var acc_f: Vec4f = @splat(0);
        var w_ptrs: [4][*]const u8 = undefined;
        inline for (0..4) |j| {
            w_ptrs[j] = w.data + (row + j) * row_bytes;
        }

        for (0..stride) |b| {
            const act = &x[b];
            var dot_vecs: [4]Vec4i = @splat(@splat(0));

            if (five) {
                const m_lo: Vec16u8 = @splat(15);
                const m_hi: Vec16u8 = @splat(16);
                // Process 2 groups (64 elements) per iteration so activation vectors stay in 4 regs.
                for (0..4) |pair| {
                    const g0 = 2 * pair;
                    const g1 = 2 * pair + 1;
                    const x00 = act.q[2 * g0];
                    const x01 = act.q[2 * g0 + 1];
                    const x10 = act.q[2 * g1];
                    const x11 = act.q[2 * g1 + 1];
                    const shift0: @Vector(16, u3) = @splat(@intCast(g0));
                    const shift1: @Vector(16, u3) = @splat(@intCast(g1));

                    inline for (0..4) |j| {
                        const bp = w_ptrs[j];
                        const ql0 = loadUnaligned(Vec16u8, bp + 48 + pair * 32);
                        const ql1 = loadUnaligned(Vec16u8, bp + 48 + pair * 32 + 16);
                        const qh0 = loadUnaligned(Vec16u8, bp + 16);
                        const qh1 = loadUnaligned(Vec16u8, bp + 32);

                        const w00: Vec16i8 = @bitCast((ql0 & m_lo) | (((qh0 >> shift0) << @splat(4)) & m_hi));
                        const w01: Vec16i8 = @bitCast((ql1 & m_lo) | (((qh1 >> shift0) << @splat(4)) & m_hi));
                        var d0 = sdot(@splat(0), w00, x00);
                        d0 = sdot(d0, w01, x01);
                        const s0: i32 = if (pair < 2)
                            bp[4 + g0] & 63
                        else
                            (bp[8 + g0] & 15) | ((bp[g0] >> 6) << 4);
                        dot_vecs[j] += d0 * @as(Vec4i, @splat(s0));

                        const w10: Vec16i8 = @bitCast((ql0 >> @splat(4)) | (((qh0 >> shift1) << @splat(4)) & m_hi));
                        const w11: Vec16i8 = @bitCast((ql1 >> @splat(4)) | (((qh1 >> shift1) << @splat(4)) & m_hi));
                        var d1 = sdot(@splat(0), w10, x10);
                        d1 = sdot(d1, w11, x11);
                        const s1: i32 = if (pair < 2)
                            bp[4 + g1] & 63
                        else
                            (bp[8 + g1] & 15) | ((bp[g1] >> 6) << 4);
                        dot_vecs[j] += d1 * @as(Vec4i, @splat(s1));
                    }
                }
            } else {
                const m_lo: Vec16u8 = @splat(15);
                const m_hi: Vec16u8 = @splat(48);
                const bias: Vec16u8 = @splat(32);
                // Each (half, lane) quad reads 3 disjoint 16-byte vectors (ql0, ql1, qh) per row.
                for (0..2) |half| {
                    for (0..2) |lane| {
                        const base_k = half * 8 + lane;
                        const x0 = act.q[base_k + 0];
                        const x1 = act.q[base_k + 2];
                        const x2 = act.q[base_k + 4];
                        const x3 = act.q[base_k + 6];

                        inline for (0..4) |j| {
                            const bp = w_ptrs[j];
                            const ql0 = loadUnaligned(Vec16u8, bp + half * 64 + lane * 16);
                            const ql1 = loadUnaligned(Vec16u8, bp + half * 64 + 32 + lane * 16);
                            const qh = loadUnaligned(Vec16u8, bp + 128 + half * 32 + lane * 16);

                            const w0: Vec16i8 = @bitCast(((ql0 & m_lo) | ((qh << @splat(4)) & m_hi)) -% bias);
                            const w1: Vec16i8 = @bitCast(((ql1 & m_lo) | ((qh << @splat(2)) & m_hi)) -% bias);
                            const w2: Vec16i8 = @bitCast(((ql0 >> @splat(4)) | (qh & m_hi)) -% bias);
                            const w3: Vec16i8 = @bitCast(((ql1 >> @splat(4)) | ((qh >> @splat(2)) & m_hi)) -% bias);

                            dot_vecs[j] += sdot(@splat(0), w0, x0) * @as(Vec4i, @splat(@as(i32, scale6(bp, base_k + 0))));
                            dot_vecs[j] += sdot(@splat(0), w1, x1) * @as(Vec4i, @splat(@as(i32, scale6(bp, base_k + 2))));
                            dot_vecs[j] += sdot(@splat(0), w2, x2) * @as(Vec4i, @splat(@as(i32, scale6(bp, base_k + 4))));
                            dot_vecs[j] += sdot(@splat(0), w3, x3) * @as(Vec4i, @splat(@as(i32, scale6(bp, base_k + 6))));
                        }
                    }
                }
            }

            var ds: @Vector(4, f16) = undefined;
            var dmins: @Vector(4, f16) = undefined;
            var sub_vecs: [4]Vec4i = undefined;
            const pair_lo: Vec4i = if (five) @as(Vec4i16, act.pair_sums[0..4].*) else undefined;
            const pair_hi: Vec4i = if (five) @as(Vec4i16, act.pair_sums[4..8].*) else undefined;

            inline for (0..4) |j| {
                const bp = w_ptrs[j];
                w_ptrs[j] = bp + block_bytes;
                ds[j] = loadUnaligned(f16, bp + (if (five) 0 else 208));
                if (five) {
                    const sc = scales5(bp);
                    dmins[j] = loadUnaligned(f16, bp + 2);
                    const m_lo: Vec4i = @as(Vec4i16, sc.m[0..4].*);
                    const m_hi: Vec4i = @as(Vec4i16, sc.m[4..8].*);
                    sub_vecs[j] = m_lo * pair_lo + m_hi * pair_hi;
                }
            }

            const dots = pairwiseAdd(pairwiseAdd(dot_vecs[0], dot_vecs[1]), pairwiseAdd(dot_vecs[2], dot_vecs[3]));
            var v = @as(Vec4f, @floatCast(ds)) * @as(Vec4f, @floatFromInt(dots));
            if (five) {
                const subs = pairwiseAdd(pairwiseAdd(sub_vecs[0], sub_vecs[1]), pairwiseAdd(sub_vecs[2], sub_vecs[3]));
                v = @mulAdd(Vec4f, -@as(Vec4f, @floatCast(dmins)), @floatFromInt(subs), v);
            }
            acc_f = @mulAdd(Vec4f, v, splat4(act.scale), acc_f);
        }

        if (layer.bias) |bias| {
            acc_f += loadUnaligned(Vec4f, bias + row);
        }
        out[row..][0..4].* = acc_f;
    }

    if (row < end) {
        rows(five, 1, layer, x, out, row, end);
    }
}

pub fn multiplyLocal(
    layer: Linear,
    x: [*]const Activation,
    tiles: [*]const Pack,
    out: [*]f32,
    tokens: usize,
    begin: usize,
    end: usize,
) void {
    const w = layer.weight;
    var offset: usize = 0;

    while (offset < tokens) {
        const n = if (dotprod)
            @min(tile_tokens, tokens - offset)
        else if (avx2)
            @min(@as(usize, 4), tokens - offset)
        else if (tokens - offset >= 4)
            @as(usize, 4)
        else
            1;

        const dst = out + offset * w.rows;
        const act = x + offset * (w.cols / block_elements);

        inline for (.{ true, false }) |five| {
            if (w.five == five) {
                if (dotprod and n > 1) {
                    const tile_ptr = tiles + offset / 4 * (w.cols / block_elements);
                    switch (n) {
                        2...4 => prefill(five, 1, layer, tile_ptr, dst, begin, end, n),
                        5...8 => prefill(five, 2, layer, tile_ptr, dst, begin, end, n),
                        9...12 => prefill(five, 3, layer, tile_ptr, dst, begin, end, n),
                        else => prefill(five, 4, layer, tile_ptr, dst, begin, end, n),
                    }
                } else if (dotprod) {
                    rows1x4(five, layer, act, dst, begin, end);
                } else if (avx2) {
                    switch (n) {
                        1 => rows1x4Avx2(five, layer, act, dst, begin, end),
                        2 => rowsAvx2(five, 2, layer, act, dst, begin, end),
                        3 => rowsAvx2(five, 3, layer, act, dst, begin, end),
                        else => rowsAvx2(five, 4, layer, act, dst, begin, end),
                    }
                } else if (n == 4) {
                    rows(five, 4, layer, act, dst, begin, end);
                } else {
                    rows(five, 1, layer, act, dst, begin, end);
                }
            }
        }
        offset += n;
    }
}

pub fn multiply(
    layer: Linear,
    x: [*]const Activation,
    tiles: [*]const Pack,
    out: [*]f32,
    tokens: usize,
    begin: usize,
    end: usize,
) void {
    if (comptime dispatch_options.x86_avx2) {
        if (detectX86Tier() != .base) {
            const w = layer.weight;
            DispatchExterns.zenz_k_multiply_avx2(w.data, w.five, w.cols, w.rows, layer.bias, x, null, out, tokens, begin, end);
            return;
        }
    }
    if (comptime dispatch_options.arm_dotprod) {
        if (detectArmTier() != .base) {
            const w = layer.weight;
            DispatchExterns.zenz_k_multiply_dotprod(w.data, w.five, w.cols, w.rows, layer.bias, x, tiles, out, tokens, begin, end);
            return;
        }
    }
    multiplyLocal(layer, x, tiles, out, tokens, begin, end);
}

pub inline fn exp4(x: Vec4f) Vec4f {
    const z = @min(splat4(87.0), @max(splat4(-87.0), x));
    const m = @mulAdd(Vec4f, z, splat4(std.math.log2e), splat4(0x1.8p23));
    const r = @mulAdd(Vec4f, m - splat4(0x1.8p23), splat4(-std.math.ln2), z);

    var poly = splat4(1.0 / 720.0);
    inline for (.{ 1.0 / 120.0, 1.0 / 24.0, 1.0 / 6.0, 0.5, 1.0, 1.0 }) |coeff| {
        poly = @mulAdd(Vec4f, poly, r, splat4(coeff));
    }

    const powers: @Vector(4, u32) =
        (@as(@Vector(4, u32), @bitCast(m)) +% @as(@Vector(4, u32), @splat(127))) << @splat(23);
    return poly * @as(Vec4f, @bitCast(powers));
}

pub fn argmax(logits: []const f32) !gguf.Token {
    const Vec4u = @Vector(4, u32);
    var max_v: [4]Vec4f = @splat(@splat(logits[0]));
    var max_i: [4]Vec4u = @splat(@splat(0));

    var i: usize = 0;
    const base_lanes: Vec4u = .{ 0, 1, 2, 3 };
    while (i + 16 <= logits.len) : (i += 16) {
        inline for (0..4) |k| {
            const v = loadUnaligned(Vec4f, logits.ptr + i + k * 4);
            const idx = base_lanes +% @as(Vec4u, @splat(@intCast(i + k * 4)));
            const better = v > max_v[k];
            max_v[k] = @select(f32, better, v, max_v[k]);
            max_i[k] = @select(u32, better, idx, max_i[k]);
        }
    }

    var best_val = logits[0];
    var best_idx: u32 = 0;
    inline for (0..4) |k| {
        const vals: [4]f32 = max_v[k];
        const idxs: [4]u32 = max_i[k];
        inline for (0..4) |lane| {
            if (vals[lane] > best_val or (vals[lane] == best_val and idxs[lane] < best_idx)) {
                best_val = vals[lane];
                best_idx = idxs[lane];
            }
        }
    }
    while (i < logits.len) : (i += 1) {
        if (logits[i] > best_val) {
            best_val = logits[i];
            best_idx = @intCast(i);
        }
    }
    if (!std.math.isFinite(best_val)) return error.InvalidLogits;
    return @intCast(best_idx);
}

pub fn logSumExp(logits: []const f32, peak: f32) f32 {
    const peak_v = splat4(peak);
    var acc: [4]Vec4f = @splat(@splat(0));
    var i: usize = 0;
    while (i + 16 <= logits.len) : (i += 16) {
        inline for (0..4) |k| {
            const v = loadUnaligned(Vec4f, logits.ptr + i + k * 4);
            acc[k] += exp4(v - peak_v);
        }
    }
    const merged: [4]f32 = (acc[0] + acc[1]) + (acc[2] + acc[3]);
    var sum: f64 = @as(f64, merged[0]) + @as(f64, merged[1]) + @as(f64, merged[2]) + @as(f64, merged[3]);
    while (i < logits.len) : (i += 1) {
        sum += @exp(@as(f64, logits[i] - peak));
    }
    return @floatCast(@log(sum));
}

pub const max_q8_blocks = 16;

pub const Q8Row = struct {
    q: [max_q8_blocks][2]Vec16i8,
    scale: [max_q8_blocks]f32,
};

pub fn quantizeQ8(input: []const f32, dst: *Q8Row) void {
    const V = @Vector(16, f32);
    const I = @Vector(16, i32);
    const magic: V = @splat(0x1.8p23);
    const blocks = input.len / 32;
    std.debug.assert(blocks <= max_q8_blocks and input.len % 32 == 0);
    for (0..blocks) |i| {
        const lo = loadUnaligned(V, input.ptr + i * 32);
        const hi = loadUnaligned(V, input.ptr + i * 32 + 16);
        const d = @reduce(.Max, @max(@abs(lo), @abs(hi))) / 127;
        const inv: V = @splat(if (d > 1e-30) 1 / d else 0);
        dst.scale[i] = @floatCast(@as(f16, @floatCast(d)));
        inline for (.{ lo, hi }, 0..) |v, j| {
            dst.q[i][j] = @truncate(@as(I, @bitCast(v * inv + magic)) -% @as(I, @bitCast(magic)));
        }
    }
}

pub fn swigluQuantizeQ8(gate: [*]const f32, up: [*]const f32, blocks: usize, dst: *Q8Row) void {
    std.debug.assert(blocks <= max_q8_blocks);
    const I = @Vector(16, i32);
    const magic4 = splat4(0x1.8p23);
    const one4 = splat4(1.0);
    const neg20 = splat4(-20.0);

    for (0..blocks) |b| {
        var y: [32]f32 align(16) = undefined;
        var high: Vec4f = @splat(0);
        var k: usize = 0;
        while (k < 32) : (k += 4) {
            const off = b * 32 + k;
            const g = loadUnaligned(Vec4f, gate + off);
            const u = loadUnaligned(Vec4f, up + off);
            const s = @select(f32, g < neg20, @as(Vec4f, @splat(0)), g / (one4 + exp4(-g)));
            const v = u * s;
            y[k..][0..4].* = v;
            high = @max(high, @abs(v));
        }

        const d = @reduce(.Max, high) / 127;
        const inv = splat4(if (d > 1e-30) 1 / d else 0);
        dst.scale[b] = @floatCast(@as(f16, @floatCast(d)));

        inline for (0..2) |half| {
            var rounded: [4]Vec4i = undefined;
            inline for (0..4) |j| {
                const v: Vec4f = y[half * 16 + j * 4 ..][0..4].*;
                const nearest = v * inv + magic4;
                rounded[j] = @as(Vec4i, @bitCast(nearest)) -% @as(Vec4i, @bitCast(magic4));
            }
            dst.q[b][half] = @truncate(@as(I, @bitCast(rounded)));
        }
    }
}

inline fn loadQ8Row(comptime lane: usize, ptr: *[*]const u8, scales: *@Vector(4, f16)) [2]Vec16i8 {
    if (dotprod) {
        var p = ptr.*;
        var q0: Vec16i8 = undefined;
        var q1: Vec16i8 = undefined;
        if (lane == 0) {
            var s: @Vector(4, f16) = undefined;
            asm (
                \\ldr %[s:h], [%[p]], #2
                \\ldp %[q0:q], %[q1:q], [%[p]], #32
                : [p] "+r" (p),
                  [s] "=w" (s),
                  [q0] "=w" (q0),
                  [q1] "=w" (q1),
            );
            scales.* = s;
        } else {
            var s = scales.*;
            asm ("ld1 { %[s].h }[" ++ "0123"[lane .. lane + 1] ++ "], [%[p]], #2\n" ++
                    "ldp %[q0:q], %[q1:q], [%[p]], #32"
                : [p] "+r" (p),
                  [s] "+w" (s),
                  [q0] "=w" (q0),
                  [q1] "=w" (q1),
            );
            scales.* = s;
        }
        ptr.* = p;
        return .{ q0, q1 };
    }

    const wp = ptr.*;
    scales.*[lane] = loadUnaligned(f16, wp);
    const q0 = loadUnaligned(Vec16i8, wp + 2);
    const q1 = loadUnaligned(Vec16i8, wp + 18);
    ptr.* = wp + @sizeOf(Q8);
    return .{ q0, q1 };
}

// Eight output rows share each input block load for single-token decode.
noinline fn multiplyQ8Tile1x8(
    comptime fixed_blocks: ?usize,
    weights: [*]const Q8,
    input: *const Q8Row,
    runtime_blocks: usize,
    out: [*]f32,
    begin: usize,
    end: usize,
) void {
    const blocks = fixed_blocks orelse runtime_blocks;
    var row = begin;
    while (row + 8 <= end) : (row += 8) {
        var sum0: Vec4f = @splat(0);
        var sum1: Vec4f = @splat(0);
        var w_ptrs: [8][*]const u8 = undefined;
        inline for (0..8) |j| {
            w_ptrs[j] = @ptrCast(weights + (row + j) * blocks);
        }

        for (0..blocks) |b| {
            const x_scale = splat4(input.scale[b]);

            if (avx2) {
                const x_q = loadUnaligned(Vec32i8, &input.q[b]);
                inline for (0..2) |grp| {
                    var w_scales: @Vector(4, f16) = undefined;
                    var dots: [4]Vec8i = undefined;
                    inline for (0..4) |j| {
                        const wp = w_ptrs[grp * 4 + j];
                        w_ptrs[grp * 4 + j] = wp + @sizeOf(Q8);
                        w_scales[j] = loadUnaligned(f16, wp);
                        const wq = loadUnaligned(Vec32i8, wp + 2);
                        dots[j] = avx2DotQ8(avx2AbsI8(wq), wq, x_q);
                    }
                    const dot = avx2Reduce4x8(dots[0], dots[1], dots[2], dots[3]);
                    const ws: Vec4f = @floatCast(w_scales);
                    if (grp == 0) {
                        sum0 = @mulAdd(Vec4f, @floatFromInt(dot), ws * x_scale, sum0);
                    } else {
                        sum1 = @mulAdd(Vec4f, @floatFromInt(dot), ws * x_scale, sum1);
                    }
                }
            } else {
                const x_q0 = input.q[b][0];
                const x_q1 = input.q[b][1];

                inline for (0..2) |grp| {
                    var w_scales: @Vector(4, f16) = undefined;
                    var dots: [4]Vec4i = undefined;
                    inline for (0..4) |j| {
                        const wq = loadQ8Row(j, &w_ptrs[grp * 4 + j], &w_scales);
                        if (dotprod) {
                            dots[j] = sdot(sdot(@splat(0), wq[0], x_q0), wq[1], x_q1);
                        } else {
                            const I16 = @Vector(16, i16);
                            const p0 = @as(I16, wq[0]) * @as(I16, x_q0);
                            const p1 = @as(I16, wq[1]) * @as(I16, x_q1);
                            dots[j] = .{
                                @reduce(.Add, @as(@Vector(16, i32), p0)),
                                @reduce(.Add, @as(@Vector(16, i32), p1)),
                                0,
                                0,
                            };
                        }
                    }
                    const dot = pairwiseAdd(pairwiseAdd(dots[0], dots[1]), pairwiseAdd(dots[2], dots[3]));
                    const ws: Vec4f = @floatCast(w_scales);
                    if (grp == 0) {
                        sum0 = @mulAdd(Vec4f, @floatFromInt(dot), ws * x_scale, sum0);
                    } else {
                        sum1 = @mulAdd(Vec4f, @floatFromInt(dot), ws * x_scale, sum1);
                    }
                }
            }
        }

        out[row..][0..4].* = sum0;
        out[row + 4 ..][0..4].* = sum1;
    }
    if (row < end) {
        multiplyQ8Tile(1, fixed_blocks, weights, input[0..1].ptr, blocks, out, 0, row, end);
    }
}

const Q8PackedPair = struct {
    q: [max_q8_blocks][4]Vec16i8,
    scale0: [max_q8_blocks]f32,
    scale1: [max_q8_blocks]f32,
};

fn packQ8Pair(in0: *const Q8Row, in1: *const Q8Row, blocks: usize, dst: *Q8PackedPair) void {
    for (0..blocks) |b| {
        dst.scale0[b] = in0.scale[b];
        dst.scale1[b] = in1.scale[b];
        dst.q[b][0] = zipLo8(in0.q[b][0], in1.q[b][0]);
        dst.q[b][1] = zipHi8(in0.q[b][0], in1.q[b][0]);
        dst.q[b][2] = zipLo8(in0.q[b][1], in1.q[b][1]);
        dst.q[b][3] = zipHi8(in0.q[b][1], in1.q[b][1]);
    }
}

// Four output rows share each weight load across `T` pre-packed tokens using ARMv8.6 SMMLA.
noinline fn multiplyQ8TileI8mm(
    comptime T: usize,
    comptime fixed_blocks: ?usize,
    weights: [*]const Q8,
    x_pairs: [*]const Q8PackedPair,
    runtime_blocks: usize,
    out: [*]f32,
    out_stride: usize,
    begin: usize,
    end: usize,
) void {
    const blocks = fixed_blocks orelse runtime_blocks;
    const pairs = (T + 1) / 2;

    var row = begin;
    while (row < end) : (row += 4) {
        var sums: [T]Vec4f = @splat(@splat(0));
        var w_ptrs: [4][*]const u8 = undefined;
        inline for (0..4) |j| {
            w_ptrs[j] = @ptrCast(weights + (row + j) * blocks);
        }

        for (0..blocks) |b| {
            var w_scales: @Vector(4, f16) = undefined;
            const w0 = loadQ8Row(0, &w_ptrs[0], &w_scales);
            const w1 = loadQ8Row(1, &w_ptrs[1], &w_scales);
            const w01_0 = zipLo8(w0[0], w1[0]);
            const w01_1 = zipHi8(w0[0], w1[0]);
            const w01_2 = zipLo8(w0[1], w1[1]);
            const w01_3 = zipHi8(w0[1], w1[1]);

            var a01: [pairs]Vec4i = undefined;
            inline for (0..pairs) |p| {
                const xp = &x_pairs[p].q[b];
                var acc = smmla(@splat(0), w01_0, xp[0]);
                acc = smmla(acc, w01_1, xp[1]);
                acc = smmla(acc, w01_2, xp[2]);
                acc = smmla(acc, w01_3, xp[3]);
                a01[p] = acc;
            }

            const w2 = loadQ8Row(2, &w_ptrs[2], &w_scales);
            const w3 = loadQ8Row(3, &w_ptrs[3], &w_scales);
            const w23_0 = zipLo8(w2[0], w3[0]);
            const w23_1 = zipHi8(w2[0], w3[0]);
            const w23_2 = zipLo8(w2[1], w3[1]);
            const w23_3 = zipHi8(w2[1], w3[1]);

            const ws: Vec4f = @floatCast(w_scales);
            inline for (0..pairs) |p| {
                const xp = &x_pairs[p].q[b];
                var a23 = smmla(@splat(0), w23_0, xp[0]);
                a23 = smmla(a23, w23_1, xp[1]);
                a23 = smmla(a23, w23_2, xp[2]);
                a23 = smmla(a23, w23_3, xp[3]);

                const t0 = 2 * p;
                const dot0 = @shuffle(i32, a01[p], a23, @Vector(4, i32){ 0, 2, ~@as(i32, 0), ~@as(i32, 2) });
                sums[t0] = @mulAdd(Vec4f, @floatFromInt(dot0), ws * splat4(x_pairs[p].scale0[b]), sums[t0]);
                if (t0 + 1 < T) {
                    const dot1 = @shuffle(i32, a01[p], a23, @Vector(4, i32){ 1, 3, ~@as(i32, 1), ~@as(i32, 3) });
                    sums[t0 + 1] = @mulAdd(Vec4f, @floatFromInt(dot1), ws * splat4(x_pairs[p].scale1[b]), sums[t0 + 1]);
                }
            }
        }

        inline for (0..T) |t| {
            out[t * out_stride + row ..][0..4].* = sums[t];
        }
    }
}

// Four output rows share each weight load across `T` tokens in registers.
noinline fn multiplyQ8Tile(
    comptime T: usize,
    comptime fixed_blocks: ?usize,
    weights: [*]const Q8,
    inputs: [*]const Q8Row,
    runtime_blocks: usize,
    out: [*]f32,
    out_stride: usize,
    begin: usize,
    end: usize,
) void {
    const blocks = fixed_blocks orelse runtime_blocks;
    var row = begin;
    while (row < end) : (row += 4) {
        var sums: [T]Vec4f = @splat(@splat(0));
        var w_ptrs: [4][*]const u8 = undefined;
        inline for (0..4) |j| {
            w_ptrs[j] = @ptrCast(weights + (row + j) * blocks);
        }
        // Keep a second input base for tokens 2..3 so offsets stay within ARM64 ldp range.
        const in_hi: [*]const Q8Row = if (T > 2) asm (""
            : [r] "=r" (-> [*]const Q8Row),
            : [src] "0" (inputs + 2),
        ) else undefined;

        for (0..blocks) |b| {
            if (avx2) {
                var w_scales: @Vector(4, f16) = undefined;
                var d0: [T]Vec8i = undefined;
                var d2: [T]Vec8i = undefined;

                // Reuse each loaded weight and |w| across all T tokens while staying within 16 YMM regs.
                inline for (0..4) |j| {
                    const wp = w_ptrs[j];
                    w_ptrs[j] = wp + @sizeOf(Q8);
                    w_scales[j] = loadUnaligned(f16, wp);
                    const wq = loadUnaligned(Vec32i8, wp + 2);
                    const aw = avx2AbsI8(wq);

                    if (j == 0) {
                        inline for (0..T) |t| {
                            d0[t] = avx2DotQ8(aw, wq, loadUnaligned(Vec32i8, &inputs[t].q[b]));
                        }
                    } else if (j == 1) {
                        inline for (0..T) |t| {
                            d0[t] = avx2Hadd8(d0[t], avx2DotQ8(aw, wq, loadUnaligned(Vec32i8, &inputs[t].q[b])));
                        }
                    } else if (j == 2) {
                        inline for (0..T) |t| {
                            d2[t] = avx2DotQ8(aw, wq, loadUnaligned(Vec32i8, &inputs[t].q[b]));
                        }
                    } else {
                        const ws: Vec4f = @floatCast(w_scales);
                        inline for (0..T) |t| {
                            const d3 = avx2DotQ8(aw, wq, loadUnaligned(Vec32i8, &inputs[t].q[b]));
                            const p = avx2Hadd8(d0[t], avx2Hadd8(d2[t], d3));
                            const lo = @shuffle(i32, p, undefined, @Vector(4, i32){ 0, 1, 2, 3 });
                            const hi = @shuffle(i32, p, undefined, @Vector(4, i32){ 4, 5, 6, 7 });
                            sums[t] = @mulAdd(Vec4f, @floatFromInt(lo + hi), ws * splat4(inputs[t].scale[b]), sums[t]);
                        }
                    }
                }
            } else {
                var x_q0: [T]Vec16i8 = undefined;
                var x_q1: [T]Vec16i8 = undefined;
                inline for (0..T) |t| {
                    const src = if (t < 2) &inputs[t] else &in_hi[t - 2];
                    x_q0[t] = src.q[b][0];
                    x_q1[t] = src.q[b][1];
                }

                var w_scales: @Vector(4, f16) = undefined;
                var p01: [T]Vec4i = undefined;
                var d0: [T]Vec4i = undefined;
                var d1: [T]Vec4i = undefined;

                inline for (0..2) |pair| {
                    inline for (0..2) |lane| {
                        const j = pair * 2 + lane;
                        const wq = loadQ8Row(j, &w_ptrs[j], &w_scales);
                        const dst_dots = if (lane == 0) &d0 else &d1;
                        inline for (0..T) |t| {
                            if (dotprod) {
                                dst_dots[t] = sdot(sdot(@splat(0), wq[0], x_q0[t]), wq[1], x_q1[t]);
                            } else {
                                const I16 = @Vector(16, i16);
                                const prod0 = @as(I16, wq[0]) * @as(I16, x_q0[t]);
                                const prod1 = @as(I16, wq[1]) * @as(I16, x_q1[t]);
                                dst_dots[t] = .{
                                    @reduce(.Add, @as(@Vector(16, i32), prod0)),
                                    @reduce(.Add, @as(@Vector(16, i32), prod1)),
                                    0,
                                    0,
                                };
                            }
                        }
                    }
                    if (pair == 0) {
                        inline for (0..T) |t| {
                            p01[t] = pairwiseAdd(d0[t], d1[t]);
                        }
                    }
                }

                const ws: Vec4f = @floatCast(w_scales);
                inline for (0..T) |t| {
                    const src = if (t < 2) &inputs[t] else &in_hi[t - 2];
                    const dot = pairwiseAdd(p01[t], pairwiseAdd(d0[t], d1[t]));
                    sums[t] = @mulAdd(Vec4f, @floatFromInt(dot), ws * splat4(src.scale[b]), sums[t]);
                }
            }
        }

        inline for (0..T) |t| {
            out[t * out_stride + row ..][0..4].* = sums[t];
        }
    }
}

pub fn multiplyQ8BatchLocal(
    weights: [*]const Q8,
    inputs: [*]const Q8Row,
    blocks: usize,
    out: [*]f32,
    out_stride: usize,
    tokens: usize,
    begin: usize,
    end: usize,
) void {
    std.debug.assert(begin % 4 == 0 and end % 4 == 0);
    // Strip-mine rows into L1-resident strips so weights are streamed once across all tokens.
    const row_strip: usize = 32;

    if (i8mm and tokens > 1) {
        // Pre-pack up to 16 tokens (8 SMMLA pairs) once per macro-chunk so packing is not repeated per strip.
        const max_chunk: usize = 16;
        var packed_pairs: [max_chunk / 2]Q8PackedPair = undefined;
        var chunk_off: usize = 0;
        while (chunk_off < tokens) : (chunk_off += max_chunk) {
            const chunk_n = @min(max_chunk, tokens - chunk_off);
            if (chunk_n > 1) {
                const pair_count = (chunk_n + 1) / 2;
                for (0..pair_count) |p| {
                    const t0 = chunk_off + 2 * p;
                    const t1 = @min(t0 + 1, tokens - 1);
                    packQ8Pair(&inputs[t0], &inputs[t1], blocks, &packed_pairs[p]);
                }
            }

            var strip = begin;
            while (strip < end) : (strip += row_strip) {
                const strip_end = @min(strip + row_strip, end);
                var local_off: usize = 0;
                while (local_off < chunk_n) {
                    const rem = chunk_n - local_off;
                    const n: usize = if (rem >= 8) 8 else if (rem >= 6) 6 else @min(@as(usize, 4), rem);
                    const in_ptr = inputs + chunk_off + local_off;
                    const pair_ptr: [*]const Q8PackedPair = packed_pairs[local_off / 2 ..].ptr;
                    const out_ptr = out + (chunk_off + local_off) * out_stride;
                    switch (blocks) {
                        8 => switch (n) {
                            1 => multiplyQ8Tile1x8(8, weights, &in_ptr[0], 8, out_ptr, strip, strip_end),
                            2 => multiplyQ8TileI8mm(2, 8, weights, pair_ptr, 8, out_ptr, out_stride, strip, strip_end),
                            3 => multiplyQ8TileI8mm(3, 8, weights, pair_ptr, 8, out_ptr, out_stride, strip, strip_end),
                            4 => multiplyQ8TileI8mm(4, 8, weights, pair_ptr, 8, out_ptr, out_stride, strip, strip_end),
                            6 => multiplyQ8TileI8mm(6, 8, weights, pair_ptr, 8, out_ptr, out_stride, strip, strip_end),
                            else => multiplyQ8TileI8mm(8, 8, weights, pair_ptr, 8, out_ptr, out_stride, strip, strip_end),
                        },
                        16 => switch (n) {
                            1 => multiplyQ8Tile1x8(16, weights, &in_ptr[0], 16, out_ptr, strip, strip_end),
                            2 => multiplyQ8TileI8mm(2, 16, weights, pair_ptr, 16, out_ptr, out_stride, strip, strip_end),
                            3 => multiplyQ8TileI8mm(3, 16, weights, pair_ptr, 16, out_ptr, out_stride, strip, strip_end),
                            4 => multiplyQ8TileI8mm(4, 16, weights, pair_ptr, 16, out_ptr, out_stride, strip, strip_end),
                            6 => multiplyQ8TileI8mm(6, 16, weights, pair_ptr, 16, out_ptr, out_stride, strip, strip_end),
                            else => multiplyQ8TileI8mm(8, 16, weights, pair_ptr, 16, out_ptr, out_stride, strip, strip_end),
                        },
                        else => switch (n) {
                            1 => multiplyQ8Tile1x8(null, weights, &in_ptr[0], blocks, out_ptr, strip, strip_end),
                            2 => multiplyQ8TileI8mm(2, null, weights, pair_ptr, blocks, out_ptr, out_stride, strip, strip_end),
                            3 => multiplyQ8TileI8mm(3, null, weights, pair_ptr, blocks, out_ptr, out_stride, strip, strip_end),
                            4 => multiplyQ8TileI8mm(4, null, weights, pair_ptr, blocks, out_ptr, out_stride, strip, strip_end),
                            6 => multiplyQ8TileI8mm(6, null, weights, pair_ptr, blocks, out_ptr, out_stride, strip, strip_end),
                            else => multiplyQ8TileI8mm(8, null, weights, pair_ptr, blocks, out_ptr, out_stride, strip, strip_end),
                        },
                    }
                    local_off += n;
                }
            }
        }
        return;
    }

    var strip = begin;
    while (strip < end) : (strip += row_strip) {
        const strip_end = @min(strip + row_strip, end);
        var offset: usize = 0;
        while (offset < tokens) {
            const n = @min(@as(usize, 4), tokens - offset);
            const in_ptr = inputs + offset;
            const out_ptr = out + offset * out_stride;
            switch (blocks) {
                8 => switch (n) {
                    1 => multiplyQ8Tile1x8(8, weights, &in_ptr[0], 8, out_ptr, strip, strip_end),
                    2 => multiplyQ8Tile(2, 8, weights, in_ptr, 8, out_ptr, out_stride, strip, strip_end),
                    3 => multiplyQ8Tile(3, 8, weights, in_ptr, 8, out_ptr, out_stride, strip, strip_end),
                    else => multiplyQ8Tile(4, 8, weights, in_ptr, 8, out_ptr, out_stride, strip, strip_end),
                },
                16 => switch (n) {
                    1 => multiplyQ8Tile1x8(16, weights, &in_ptr[0], 16, out_ptr, strip, strip_end),
                    2 => multiplyQ8Tile(2, 16, weights, in_ptr, 16, out_ptr, out_stride, strip, strip_end),
                    3 => multiplyQ8Tile(3, 16, weights, in_ptr, 16, out_ptr, out_stride, strip, strip_end),
                    else => multiplyQ8Tile(4, 16, weights, in_ptr, 16, out_ptr, out_stride, strip, strip_end),
                },
                else => switch (n) {
                    1 => multiplyQ8Tile1x8(null, weights, &in_ptr[0], blocks, out_ptr, strip, strip_end),
                    2 => multiplyQ8Tile(2, null, weights, in_ptr, blocks, out_ptr, out_stride, strip, strip_end),
                    3 => multiplyQ8Tile(3, null, weights, in_ptr, blocks, out_ptr, out_stride, strip, strip_end),
                    else => multiplyQ8Tile(4, null, weights, in_ptr, blocks, out_ptr, out_stride, strip, strip_end),
                },
            }
            offset += n;
        }
    }
}

pub fn multiplyQ8Batch(
    weights: [*]const Q8,
    inputs: [*]const Q8Row,
    blocks: usize,
    out: [*]f32,
    out_stride: usize,
    tokens: usize,
    begin: usize,
    end: usize,
) void {
    if (comptime dispatch_options.x86_avxvnni or dispatch_options.x86_avx2) {
        const tier = detectX86Tier();
        if (comptime dispatch_options.x86_avxvnni) {
            if (tier == .avxvnni) {
                DispatchExterns.zenz_k_multiply_q8_avxvnni(weights, inputs, blocks, out, out_stride, tokens, begin, end);
                return;
            }
        }
        if (comptime dispatch_options.x86_avx2) {
            if (tier != .base) {
                DispatchExterns.zenz_k_multiply_q8_avx2(weights, inputs, blocks, out, out_stride, tokens, begin, end);
                return;
            }
        }
    }
    if (comptime dispatch_options.arm_i8mm and !dispatch_options.arm_dotprod) {
        if (tokens > 1 and detectArmTier() == .i8mm) {
            DispatchExterns.zenz_k_multiply_q8_i8mm(weights, inputs, blocks, out, out_stride, tokens, begin, end);
            return;
        }
    } else if (comptime dispatch_options.arm_i8mm or dispatch_options.arm_dotprod) {
        const tier = detectArmTier();
        if (comptime dispatch_options.arm_i8mm) {
            if (tokens > 1 and tier == .i8mm) {
                DispatchExterns.zenz_k_multiply_q8_i8mm(weights, inputs, blocks, out, out_stride, tokens, begin, end);
                return;
            }
        }
        if (comptime dispatch_options.arm_dotprod) {
            if (tier != .base) {
                DispatchExterns.zenz_k_multiply_q8_dotprod(weights, inputs, blocks, out, out_stride, tokens, begin, end);
                return;
            }
        }
    }
    multiplyQ8BatchLocal(weights, inputs, blocks, out, out_stride, tokens, begin, end);
}

test "SIMD GELU matches scalar Q8 scales, rounding and edge cases" {
    var rng = std.Random.DefaultPrng.init(8);
    var x: [block_elements]f32 = undefined;
    var ref: [block_elements]f32 = undefined;
    var expected: [1]Activation = undefined;
    var actual: [1]Activation = undefined;

    for (0..1000) |round| {
        for (&x, &ref) |*v, *y| {
            v.* = (rng.random().float(f32) * 2 - 1) * @as(f32, @floatFromInt(round % 32)) / 2;
            y.* = geluScalar(v.*);
        }
        quantize(&ref, &expected);
        geluQuantize(&x, &actual);
        try std.testing.expectEqual(expected, actual);
    }

    // Saturation, negative-only inputs, and the fast-path boundary at 0.5.
    var edge_data: [4 * block_elements]f32 = undefined;
    var edge_scalar: [4 * block_elements]f32 = undefined;
    for (&edge_data, 0..) |*v, i| v.* = -@as(f32, @floatFromInt(i % block_elements)) / 16;
    edge_data[256] = 0.49999997;
    edge_data[512] = 0.5;
    edge_data[768] = 100;
    edge_data[769] = -100;
    for (edge_data, &edge_scalar) |v, *y| y.* = geluScalar(v);

    var edge_expected: [4]Activation = undefined;
    var edge_actual: [4]Activation = undefined;
    quantize(&edge_scalar, &edge_expected);
    geluQuantize(&edge_data, &edge_actual);
    try std.testing.expectEqual(edge_expected, edge_actual);
}

test "Q5_K and Q6_K match dequantized rows for every tile tail" {
    const cols = 768;
    const row_count = 7;
    const token_count = 32;

    var rng = std.Random.DefaultPrng.init(42);
    var input: [token_count * cols]f32 = undefined;
    for (&input) |*v| v.* = @as(f32, @floatFromInt(rng.random().int(i8))) / 128;
    @memset(input[0..cols], 0);

    var act: [token_count * cols / block_elements]Activation = undefined;
    var tiles: [token_count * cols / 1024]Pack = undefined;
    quantize(&input, &act);

    for ([_]bool{ true, false }) |five| {
        var data: [row_count * 3 * q6_k_block_bytes]u8 = undefined;
        rng.random().bytes(&data);
        const w: Matrix = .{ .data = &data, .cols = cols, .rows = row_count, .five = five };

        for (0..row_count * 3) |i| {
            const off = i * w.stride() / 3 + (if (five) @as(usize, 0) else 208);
            data[off..][0..2].* = .{ 0, 0x18 };
            if (five) data[off + 2 ..][0..2].* = .{ 0, 0x20 };
        }

        var ref: [token_count * row_count]f32 = undefined;
        for (0..row_count) |row| {
            var dequant: [cols]f32 = undefined;
            const zero: [cols]f32 = @splat(0);
            embed(w, @intCast(row), &zero, &dequant);

            for (0..token_count) |t| {
                var sum: f64 = 0;
                for (dequant, 0..) |v, i| {
                    const block = &act[(t * cols + i) / block_elements];
                    const q_val = @as([16]i8, block.q[i / 16 % 16])[i % 16];
                    sum += @as(f64, v) * block.scale * @as(f64, @floatFromInt(q_val));
                }
                ref[t * row_count + row] = @floatCast(sum);
            }
        }

        for (1..token_count + 1) |n| {
            var out: [token_count * row_count + 1]f32 = @splat(-9999);
            pack(&act, &tiles, n, cols / block_elements);
            multiply(.{ .weight = w }, &act, &tiles, &out, n, 0, row_count);

            for (0..n * row_count) |i| {
                try std.testing.expectApproxEqAbs(ref[i], out[i], 0.0001);
            }
            try std.testing.expectEqual(@as(f32, -9999), out[n * row_count]);

            const bias = [_]f32{ -1, 1, 2, -3, 4, 5, -6 };
            @memset(&out, -9999);
            multiply(.{ .weight = w, .bias = &bias }, &act, &tiles, &out, n, 1, row_count - 1);

            for (0..n * row_count) |i| {
                const row = i % row_count;
                const want = if (row == 0 or row == row_count - 1) -9999 else ref[i] + bias[row];
                try std.testing.expectApproxEqAbs(want, out[i], 0.0001);
            }
        }
    }
}

test "Q8 ties round to even and each block has its own scale and sums" {
    var data: [3 * block_elements]f32 = @splat(0);
    data[0..7].* = .{ 127, -127, 0.5, 1.5, 2.5, -1.5, -2.5 };
    data[256] = 254;
    data[511] = -128;

    var act: [3]Activation = undefined;
    quantize(&data, &act);

    try std.testing.expectEqual(@as(f32, 1), act[0].scale);
    try std.testing.expectEqual(@as(f32, 2), act[1].scale);
    try std.testing.expectEqual(@as(f32, 0), act[2].scale);

    const first: [16]i8 = act[0].q[0];
    try std.testing.expectEqualSlices(i8, &.{ 127, -127, 0, 2, 2, -2, -2 }, first[0..7]);
    try std.testing.expectEqual(@as(i8, -64), act[1].q[15][15]);

    for (act) |block| {
        for (block.q, block.sums) |values, sum| {
            var expected: i16 = 0;
            for (@as([16]i8, values)) |v| expected += v;
            try std.testing.expectEqual(expected, sum);
        }
    }
}

test "Q8_0 batched projection agrees with scalar products across all tile sizes" {
    const testing = std.testing;
    try testing.expectEqual(34, @sizeOf(Q8));
    var rng = std.Random.DefaultPrng.init(45);

    const blocks = 8;
    const cols = blocks * 32;
    const row_count = 12;
    const max_tokens = 17;

    var weights: [row_count * blocks]Q8 = undefined;
    for (&weights, 0..) |*w, i| {
        w.d = @floatFromInt((i % 7) + 1);
        rng.random().bytes(std.mem.asBytes(&w.q));
    }

    var raw: [max_tokens][cols]f32 = undefined;
    var inputs: [max_tokens]Q8Row = undefined;
    for (0..max_tokens) |t| {
        for (&raw[t]) |*v| v.* = @as(f32, @floatFromInt(rng.random().int(i8))) / 16.0;
        quantizeQ8(&raw[t], &inputs[t]);
    }

    for (1..max_tokens + 1) |tokens| {
        var out: [max_tokens * row_count]f32 = @splat(-9999);
        multiplyQ8Batch(&weights, &inputs, blocks, &out, row_count, tokens, 0, row_count);
        for (0..tokens) |t| {
            for (0..row_count) |r| {
                var expected: f32 = 0;
                for (0..blocks) |b| {
                    const w = &weights[r * blocks + b];
                    var acc: i32 = 0;
                    for (0..2) |half| {
                        const xq: [16]i8 = inputs[t].q[b][half];
                        for (0..16) |k| acc += @as(i32, w.q[half * 16 + k]) * @as(i32, xq[k]);
                    }
                    expected += @as(f32, @floatFromInt(acc)) * @as(f32, w.d) * inputs[t].scale[b];
                }
                try testing.expectApproxEqAbs(expected, out[t * row_count + r], 1e-2);
            }
        }
    }
}

test "SIMD swigluQuantizeQ8 matches scalar SiLU + quantizeQ8" {
    const testing = std.testing;
    var rng = std.Random.DefaultPrng.init(99);
    var gate: [512]f32 = undefined;
    var up: [512]f32 = undefined;
    var ref: [512]f32 = undefined;

    for (&gate, &up, &ref) |*g, *u, *y| {
        g.* = (rng.random().float(f32) * 2 - 1) * 10.0;
        u.* = (rng.random().float(f32) * 2 - 1) * 4.0;
        y.* = u.* * (g.* / (1.0 + @exp(-g.*)));
    }
    gate[0] = -30.0;
    ref[0] = 0.0;

    var expected: Q8Row = undefined;
    var actual: Q8Row = undefined;
    quantizeQ8(&ref, &expected);
    swigluQuantizeQ8(&gate, &up, 16, &actual);

    for (0..16) |b| {
        try testing.expectApproxEqAbs(expected.scale[b], actual.scale[b], 1e-5);
        for (0..2) |half| {
            const e: [16]i8 = expected.q[b][half];
            const a: [16]i8 = actual.q[b][half];
            for (e, a) |ev, av| {
                try testing.expect(@abs(@as(i32, ev) - @as(i32, av)) <= 1);
            }
        }
    }
}

test "SIMD argmax and logSumExp match scalar reference" {
    const testing = std.testing;
    var rng = std.Random.DefaultPrng.init(123);

    var logits: [6005]f32 = undefined;
    for (&logits) |*v| v.* = (rng.random().float(f32) * 2 - 1) * 15.0;

    // Tie-breaking: smallest index must win across SIMD lanes and tail.
    logits[17] = 20.0;
    logits[33] = 20.0;
    logits[6004] = 20.0;
    try testing.expectEqual(@as(gguf.Token, 17), try argmax(&logits));

    // Tail winner.
    logits[6004] = 25.0;
    try testing.expectEqual(@as(gguf.Token, 6004), try argmax(&logits));

    // logSumExp matches f64 scalar reference within 1e-4.
    const peak = logits[6004];
    var ref_sum: f64 = 0;
    for (logits) |v| ref_sum += @exp(@as(f64, v - peak));
    const ref_lse: f32 = @floatCast(@log(ref_sum));
    try testing.expectApproxEqAbs(ref_lse, logSumExp(&logits, peak), 1e-4);

    // Non-finite logits error.
    var bad = [_]f32{ std.math.nan(f32), 1.0, 2.0 };
    try testing.expectError(error.InvalidLogits, argmax(&bad));
    var infs = [_]f32{ 0.0, std.math.inf(f32) };
    try testing.expectError(error.InvalidLogits, argmax(&infs));
}

test "runtime SIMD feature detection caches a valid tier" {
    const testing = std.testing;
    if (cpu.arch == .x86_64) {
        const first = detectX86Tier();
        try testing.expect(first != .uninit);
        try testing.expectEqual(first, detectX86Tier());
    } else if (cpu.arch == .aarch64) {
        const first = detectArmTier();
        try testing.expect(first != .uninit);
        try testing.expectEqual(first, detectArmTier());
        if (builtin.os.tag.isDarwin()) try testing.expect(first != .base);
    }
}
