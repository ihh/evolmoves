// SMIDE linear-space FORWARD strip (#172): the cut-row of the Forward DP over a
// subrectangle [i0,i1]×[j0,j1], seeded so the path is in state s0 at (i0,j0)
// (s0 ∈ {S,M,D}; S only at the global origin).  Rolls TWO rows in workgroup
// memory (O(SMIDE·Ly) GPU memory, not the full matrix) — the GPU analogue of
// ts/smide.ts `smideForwardStripLastRow`, the inner primitive of the
// linear-space stochastic traceback.
//
// Single workgroup, 256 threads (one per column j ∈ [0,LY]); LY ≤ 255 (the
// within-row I-recurrence is a single-chunk Hillis-Steele affine scan — the
// Ly>255 multi-chunk carry of smide_forward_rowscan.wgsl is a follow-on).
// Iterates rows i0..i1 with workgroup barriers, ping-ponging prev/cur, and
// writes row i1 to `out_row`.  Odds-ratio emission convention: M uses
// log_match[i-1,j-1]; I/D have no per-cell emission.
//
// Full envelope only for this first cut (banded/local strips: a follow-on,
// mirroring the #158 mask).

override LY: u32;       // ≤ 255
override LMATCH_LY: u32; // stride of log_match rows (= original Ly)

const NEG_INF: f32 = -3.402823466e+38f;
// SMIDE state codes for s0: S=0, M=1, I=2, D=3.

struct StripParams {
    i0: u32,
    i1: u32,   // = iCut (last row to compute / emit)
    j0: u32,
    j1: u32,
    s0: u32,
}

@group(0) @binding(0) var<uniform>             params:    StripParams;
@group(0) @binding(1) var<storage, read>       log_trans: array<f32>;  // 5*5
@group(0) @binding(2) var<storage, read>       log_match: array<f32>;  // Lx*LMATCH_LY
@group(0) @binding(3) var<storage, read_write> out_row:   array<f32>;  // (LY+1)*3

fn logaddexp(a: f32, b: f32) -> f32 {
    if (a <= NEG_INF) { return b; }
    if (b <= NEG_INF) { return a; }
    let m = max(a, b);
    return m + log(exp(a - m) + exp(b - m));
}
fn logaddexp4(a: f32, b: f32, c: f32, d: f32) -> f32 {
    return logaddexp(logaddexp(a, b), logaddexp(c, d));
}

// prev/cur rows: [j][state-1] flattened as j*3 + s (s: 0=M,1=I,2=D).
var<workgroup> prev: array<f32, 768>; // 256 cols × 3
var<workgroup> cur:  array<f32, 768>;
var<workgroup> u_a:  array<f32, 256>;
var<workgroup> v_a:  array<f32, 256>;
var<workgroup> u_b:  array<f32, 256>;
var<workgroup> v_b:  array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3u) {
    let jl = lid.x;             // global column (single chunk: jl == j)
    let i0 = params.i0;
    let i1 = params.i1;
    let j0 = params.j0;
    let j1 = params.j1;
    let s0 = params.s0;
    let v_const = log_trans[2u * 5u + 2u]; // I → I

    // Initialise prev (the "row i0-1" boundary) to NEG_INF.
    prev[jl * 3u + 0u] = NEG_INF;
    prev[jl * 3u + 1u] = NEG_INF;
    prev[jl * 3u + 2u] = NEG_INF;
    workgroupBarrier();

    var i: u32 = i0;
    loop {
        if (i > i1) { break; }

        // clear cur
        cur[jl * 3u + 0u] = NEG_INF;
        cur[jl * 3u + 1u] = NEG_INF;
        cur[jl * 3u + 2u] = NEG_INF;
        workgroupBarrier();

        let in_range = (jl >= j0) && (jl <= j1);

        // ---- Phase 1: M, D (read prev) ----
        if (in_range && i > i0 && jl > j0) {
            var ps: f32 = NEG_INF;
            if (s0 == 0u && i == i0 + 1u && jl == j0 + 1u) { ps = log_trans[0u * 5u + 1u]; } // S→M
            let lm = log_match[(i - 1u) * LMATCH_LY + (jl - 1u)];
            cur[jl * 3u + 0u] = logaddexp4(
                ps,
                prev[(jl - 1u) * 3u + 0u] + log_trans[1u * 5u + 1u],
                prev[(jl - 1u) * 3u + 1u] + log_trans[2u * 5u + 1u],
                prev[(jl - 1u) * 3u + 2u] + log_trans[3u * 5u + 1u]) + lm;
        }
        if (in_range && i > i0) {
            var ps: f32 = NEG_INF;
            if (s0 == 0u && i == i0 + 1u && jl == j0) { ps = log_trans[0u * 5u + 3u]; } // S→D
            cur[jl * 3u + 2u] = logaddexp4(
                ps,
                prev[jl * 3u + 0u] + log_trans[1u * 5u + 3u],
                prev[jl * 3u + 1u] + log_trans[2u * 5u + 3u],
                prev[jl * 3u + 2u] + log_trans[3u * 5u + 3u]);
        }
        workgroupBarrier();

        // ---- Seed mass: inject s0 ∈ {M,D} at (i0,j0) BEFORE the I-scan, so the
        // row-i0 I-recurrence sees the seeded M/D (the TS strip seeds inside the
        // j-loop at j0, i.e. before j0+1's I reads cur[j0]). ----
        if (i == i0 && jl == j0 && s0 != 0u) {
            let si = s0 - 1u;
            cur[jl * 3u + si] = logaddexp(cur[jl * 3u + si], 0.0);
        }
        workgroupBarrier();

        // ---- Phase 2: u_jl (non-I contributions to cur[jl][I]) ----
        var elem_u: f32 = NEG_INF;
        var elem_v: f32 = 0.0;
        if (in_range && jl > j0) {
            var ps: f32 = NEG_INF;
            if (s0 == 0u && i == i0 && jl == j0 + 1u) { ps = log_trans[0u * 5u + 2u]; } // S→I
            elem_u = logaddexp(ps, logaddexp(
                cur[(jl - 1u) * 3u + 0u] + log_trans[1u * 5u + 2u],   // M→I
                cur[(jl - 1u) * 3u + 2u] + log_trans[3u * 5u + 2u])); // D→I
            elem_v = v_const;
        }
        u_a[jl] = elem_u;
        v_a[jl] = elem_v;
        workgroupBarrier();

        // ---- Phase 3: Hillis-Steele inclusive affine scan over the row ----
        var stride: u32 = 1u;
        var src_a: bool = true;
        loop {
            if (stride >= 256u) { break; }
            if (src_a) {
                if (jl >= stride) {
                    u_b[jl] = logaddexp(u_a[jl], v_a[jl] + u_a[jl - stride]);
                    v_b[jl] = v_a[jl] + v_a[jl - stride];
                } else { u_b[jl] = u_a[jl]; v_b[jl] = v_a[jl]; }
            } else {
                if (jl >= stride) {
                    u_a[jl] = logaddexp(u_b[jl], v_b[jl] + u_b[jl - stride]);
                    v_a[jl] = v_b[jl] + v_b[jl - stride];
                } else { u_a[jl] = u_b[jl]; v_a[jl] = v_b[jl]; }
            }
            workgroupBarrier();
            src_a = !src_a;
            stride = stride * 2u;
        }
        let scanned_u = select(u_b[jl], u_a[jl], src_a);
        // The j0 boundary already carries the correct value (no I-carry from
        // before the strip), so the inclusive scan over [0..jl] with identity
        // (NEG_INF,0) at jl<j0 yields cur[jl][I] = scanned_u directly.
        if (in_range && jl > j0) { cur[jl * 3u + 1u] = scanned_u; }
        workgroupBarrier();

        // roll: prev ← cur
        prev[jl * 3u + 0u] = cur[jl * 3u + 0u];
        prev[jl * 3u + 1u] = cur[jl * 3u + 1u];
        prev[jl * 3u + 2u] = cur[jl * 3u + 2u];
        workgroupBarrier();

        i = i + 1u;
    }

    // prev now holds row i1.
    out_row[jl * 3u + 0u] = prev[jl * 3u + 0u];
    out_row[jl * 3u + 1u] = prev[jl * 3u + 1u];
    out_row[jl * 3u + 2u] = prev[jl * 3u + 2u];
}
