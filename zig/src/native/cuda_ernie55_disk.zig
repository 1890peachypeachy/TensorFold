//! ERNIE 5.5 Flash Preview CUDA kept states on disk (--learn-conversations): replicated across TP ranks.
const std = @import("std");
const cuda = @import("cuda");
const api = @import("engine_api");
const lanes = @import("lanes");
const ernie = @import("ernie55_cuda");
const cuda_disk = @import("cuda_disk.zig");
const cuda_kept = @import("cuda_kept.zig");
const persistence_policy = @import("persistence_policy.zig");
const rows = api.prompt_cache.rows;
const engine = ernie.cuda_engine;
const dspark = ernie.cuda_dspark;
const follow = ernie.cuda_follow;
const Engine = engine.Engine;
const Kept = engine.Kept;
const Allocator = std.mem.Allocator;

pub const image: rows.Image = .{ .parts = parts, .gather = gather, .blank = blank, .scatter = scatter, .whole = whole };

pub const Words = extern struct {
    format: u64 = 1,
    at: u64,
    flags: u64,

    pub const bytes: u64 = @sizeOf(Words);
};

fn engineOf(ptr: *anyopaque) *Engine {
    return ernie.native.engineOf(ptr);
}

fn leaderOf(ptr: *anyopaque) *follow.Leader {
    return ernie.native.leaderOf(ptr);
}

pub fn appendParts(e: *const Engine, at: u32, out: *std.ArrayList(rows.image.Part), a: Allocator) !void {
    try out.append(a, .{ .bytes = Words.bytes });
    const c = &e.w.config;
    for (0..e.w.loaded_layers) |li| {
        if (c.isDsa(@intCast(li))) {
            try out.append(a, .{ .bytes = @as(u64, at) * 576 * 2, .row = 576 * 2, .per = 1 });
            try out.append(a, .{ .bytes = @as(u64, at) * 128, .row = 128, .per = 1 });
            try out.append(a, .{ .bytes = @as(u64, at) * 4, .row = 4, .per = 1 });
        } else {
            try out.append(a, .{ .bytes = @as(u64, @min(at, engine.snap_ring)) * 512 * 2 });
            try out.append(a, .{ .bytes = @as(u64, at / c.compress_ratio) * 512 * 2, .row = 512 * 2, .per = c.compress_ratio });
        }
    }
    if (e.drafter != null) {
        try out.append(a, .{ .bytes = dspark.num_layers * dspark.ring_cap * 512 * 2 });
    }
}

fn parts(ptr: *anyopaque, at: u32, out: *std.ArrayList(rows.image.Part), a: Allocator) anyerror!void {
    try appendParts(engineOf(ptr), at, out, a);
}

const Rest = struct {
    l: *follow.Leader,
    asleep: bool,

    fn of(l: *follow.Leader) Rest {
        return .{ .l = l, .asleep = l.asleep() };
    }

    fn done(r: Rest) void {
        if (r.asleep) r.l.idle() catch |err| std.log.warn("ernie55: ranks did not sleep after a disk step ({s})", .{@errorName(err)});
    }
};

fn gather(ptr: *anyopaque, saved: api.prompt_cache.Saved, ranges: []const rows.image.Range, out: []u8) anyerror!void {
    const e = engineOf(ptr);
    const k: *Kept = @ptrCast(@alignCast(saved));
    const w: Words = .{ .at = k.at, .flags = @intFromBool(e.drafter != null) };
    const wbytes = std.mem.asBytes(&w);
    const total_state = e.stateBytes(k.at);
    var o: usize = 0;
    for (ranges) |g| {
        var off = g.off;
        var len = g.len;
        if (off + len > Words.bytes + total_state) return error.BadKeptRange;
        if (off < Words.bytes) {
            const n: usize = @intCast(@min(len, Words.bytes - off));
            @memcpy(out[o..][0..n], wbytes[@intCast(off)..][0..n]);
            o += n;
            off += n;
            len -= n;
        }
        if (len > 0) {
            const n: usize = @intCast(len);
            try e.copySnapHost(k.id, off - Words.bytes, out[o..][0..n], true, false);
            o += n;
        }
    }
    try e.syncStream();
}

fn blank(ptr: *anyopaque, at: u32) anyerror!api.prompt_cache.Saved {
    const e = engineOf(ptr);
    const leader = leaderOf(ptr);
    const rest = Rest.of(leader);
    defer rest.done();
    const k = try e.gpa.create(Kept);
    errdefer e.gpa.destroy(k);
    k.* = try leader.diskBlank(at);
    return @ptrCast(k);
}

fn scatter(ptr: *anyopaque, saved: api.prompt_cache.Saved, ranges: []const rows.image.Range, in: []const u8) anyerror!void {
    const e = engineOf(ptr);
    const leader = leaderOf(ptr);
    const k: *Kept = @ptrCast(@alignCast(saved));
    const rest = Rest.of(leader);
    defer rest.done();
    const expected: Words = .{ .at = k.at, .flags = @intFromBool(e.drafter != null) };
    const wbytes = std.mem.asBytes(&expected);
    const total_state = e.stateBytes(k.at);

    var bcast: std.ArrayList(u32) = .empty;
    defer bcast.deinit(e.gpa);

    var o: usize = 0;
    for (ranges) |g| {
        var off = g.off;
        var len = g.len;
        if (off + len > Words.bytes + total_state) return error.BadKeptRange;
        if (off < Words.bytes) {
            const n: usize = @intCast(@min(len, Words.bytes - off));
            if (!std.mem.eql(u8, in[o..][0..n], wbytes[@intCast(off)..][0..n])) return error.DiskWords;
            o += n;
            off += n;
            len -= n;
        }
        if (len > 0) {
            const n: usize = @intCast(len);
            const buf_off = off - Words.bytes;
            try e.copySnapHost(k.id, buf_off, @constCast(in[o..][0..n]), false, false);
            try bcast.appendSlice(e.gpa, &.{
                @truncate(buf_off),
                @truncate(buf_off >> 32),
                @truncate(len),
                @truncate(len >> 32),
            });
            o += n;
        }
    }
    try e.syncStream();
    try leader.diskBcast(k.id, bcast.items);
}

fn whole(ptr: *anyopaque, saved: api.prompt_cache.Saved) bool {
    const k: *Kept = @ptrCast(@alignCast(saved));
    return engineOf(ptr).holds(k.id);
}

fn probe(a: Allocator, io: std.Io, backend: lanes.backend.Backend, target: *anyopaque) !struct { hash: u64, rate: f64 } {
    const e = engineOf(target);
    const leader = leaderOf(target);
    const mark: u32 = @intCast(@min(engine.prompt_rows, ((e.capacity -| 64) / engine.snap_grid) * engine.snap_grid));
    if (mark == 0 or mark + 40 >= e.capacity) return error.CapacityTooSmall;
    var toks: [engine.prompt_rows + 40]u32 = undefined;
    const count: usize = mark + 40;
    for (toks[0..count], 0..) |*x, i| x.* = @intCast(1000 + i * 7919 % 50000);
    const Hook = struct {
        target: *anyopaque,
        saved: ?*anyopaque = null,
        failed: ?anyerror = null,
        fn at(p: *anyopaque, _: *lanes.Stream, m: u32) void {
            const h: *@This() = @ptrCast(@alignCast(p));
            h.saved = ernie.native.snap_save(h.target, null, m) catch |err| {
                h.failed = err;
                return;
            };
        }
    };
    var hook: Hook = .{ .target = target };
    const marks = [_]u32{mark};
    var s = try lanes.Stream.init(a, .{
        .id = "probe",
        .prompt = toks[0..count],
        .max_new = 1,
        .drafts = e.drafter != null,
        .reuse = .{ .marks = &marks, .hook = .{ .ptr = &hook, .at = Hook.at } },
    });
    defer s.deinit(a);
    const t0 = std.Io.Clock.awake.now(io).toNanoseconds();
    backend.vtable.prefill(backend.ptr, &s) catch |err| {
        backend.vtable.release(backend.ptr, &s);
        return err;
    };
    const ns = std.Io.Clock.awake.now(io).toNanoseconds() - t0;
    backend.vtable.release(backend.ptr, &s);
    const saved = hook.saved orelse return hook.failed orelse error.ProbeUnmarked;
    defer {
        ernie.native.snap_drop(target, saved);
        leader.idle() catch {};
    }
    const total = Words.bytes + e.stateBytes(mark);
    const bytes = try a.alloc(u8, @intCast(total));
    defer a.free(bytes);
    try gather(target, saved, &.{.{ .off = 0, .len = total }}, bytes);
    return .{
        .hash = std.hash.Wyhash.hash(0x6535, bytes),
        .rate = @as(f64, @floatFromInt(count)) / (@as(f64, @floatFromInt(@max(ns, 1))) / 1e9),
    };
}

/// --learn-conversations: rank 0 probes the engine, computes the cache identity, and opens the disk store.
pub fn attach(a: Allocator, io: std.Io, ctx: *const cuda.Context, o: api.Open, root: []const u8, kernels: ?[]const u8, loaded: anytype, store: *api.prompt_cache.Store) !void {
    if (o.rank != 0) return;
    const e = engineOf(loaded.target);
    const world = ernie.native.worldOf(loaded.target);
    const p = try probe(a, io, loaded.backend, loaded.target);
    const facts = [_]u64{
        world,
        e.w.loaded_layers,
        e.capacity,
        @intFromBool(e.drafter != null),
        engine.snap_grid,
        engine.snap_ring,
        e.w.config.compress_ratio,
    };
    // mxfp4_situ.cu sums top-10 experts via FP32 atomicAdd across SM thread blocks, which is hardware-order
    // non-associative across boots; hash a fixed constant here while still running probe() for smoke test + rate.
    const base_id = try cuda_disk.identityOf(a, io, ctx, o.dir, kernels, &facts, 0, .{ .family = o.model_type, .backend = "cuda" });
    const ph = [_]u64{try cuda_kept.promptHash(a, io, o.dir, o.drafter)};
    const id = persistence_policy.extend(base_id, "ernie55-prompt-v1", &ph);
    const r = try open(store, o, root, id, @intCast(e.capacity - 128));
    r.prefill_rate = p.rate;
    std.log.info("ernie55: conversation states on disk in {s} ({d} states, {d} MiB of {d} MiB; staging {d} MiB)", .{
        r.dir, r.states.items.len, r.held() >> 20, r.cap >> 20, r.staging_bytes >> 20,
    });
}

fn open(store: *api.prompt_cache.Store, o: api.Open, root: []const u8, id: u64, longest: u32) !*rows.Rows {
    const gibs = struct {
        fn bytes(g: f64) u64 {
            return @intFromFloat(g * (1 << 30));
        }
    }.bytes;
    return rows.attach(store.gpa, store, .{
        .root = root,
        .identity = id,
        .cap = gibs(o.learn_gib),
        .floor = gibs(o.learn_min_free_gib),
        .daily = gibs(o.learn_daily_gib),
        .lookahead = store.rules.lookahead,
        .planned = store.rules.planned,
        .grid = store.rules.grid,
        .longest = longest,
    });
}

test "ERNIE-5.5 disk parts sum matches stateBytes and passes rows.image.valid" {
    const gpa = std.testing.allocator;
    var cfg = ernie.config.Config{};
    cfg.layers = 43;
    for (0..43) |i| cfg.compress_ratios[i] = if ((i + 1) % 7 == 0) -2 else 128;
    cfg.compress_ratio = 128;
    var eng: Engine = undefined;
    eng.w = undefined;
    eng.w.config = cfg;
    eng.w.loaded_layers = 43;
    eng.drafter = null;
    eng.capacity = 262_272;
    for ([_]u32{ 1024, 4096, 65536, 262144 }) |at| {
        var list: std.ArrayList(rows.image.Part) = .empty;
        defer list.deinit(gpa);
        try appendParts(&eng, at, &list, gpa);
        try std.testing.expect(rows.image.valid(list.items, at, rows.block_tokens));
        try std.testing.expectEqual(Words.bytes + eng.stateBytes(at), rows.image.imageBytes(list.items));
    }
}
