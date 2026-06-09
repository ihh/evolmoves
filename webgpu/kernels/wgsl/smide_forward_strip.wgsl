// SMIDE linear-space FORWARD strip (#172): the cut-row of the Forward DP over a
// subrectangle [i0,i1]×[j0,j1], seeded so the path is in state s0 at (i0,j0)
// (s0 ∈ {S,M,D}; S only at the global origin).  GPU analogue of ts/smide.ts
// `smideForwardStripLastRow`, the inner primitive of the linear-space
// stochastic traceback and its reverse-cut-replay density (LaTeX §linspace).
//
// TRUE linear space, UNBOUNDED Ly:
//   - Rolls only TWO rows, in a STORAGE buffer `rows` (2 slots, slot = i&1),
//     O(SMIDE·Ly) global memory — never the full matrix, and not workgroup
//     memory (a 30k-wide row does not fit there).
//   - A single 256-thread workgroup loops rows i0..i1 internally and sweeps
//     each row in 256-column CHUNKS, threading the within-row I-recurrence
//     carry across chunks in shared memory (the rowscan technique, #161) — so
//     Ly is unbounded, not the former Ly ≤ 255.
//   - Emissions are computed ON THE FLY: lm(i,j) = logSumExp_k(xOdds[i][k] +
//     yProf[j][k]), so no O(Lx·Ly) log_match table is uploaded (genome-scale).
//     The host folds the −logExD[i]/−logEyI[j] single-sequence backgrounds into
//     xOdds/yProf (each constant across k ⇒ passes through the lse), so this is
//     the profile-level odds[E] emission matching ts/smide.ts — no kernel term.
//
// Odds-ratio convention: M at (i,j) uses lm(i-1,j-1); I/D have no per-cell
// emission.  Full envelope only (banded/local strips: a #158-style mask is a
// follow-on).  storageBarrier() orders the rolling-row writes; workgroupBarrier()
// orders the scan/carry shared state.

override LY: u32;   // descendant length (columns 0..LY)
override A:  u32;   // alphabet size

const NEG_INF: f32 = -3.402823466e+38f;
const CHUNK: u32 = 256u;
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
@group(0) @binding(2) var<storage, read>       x_odds:    array<f32>;  // Lx*A  [i*A+k]
@group(0) @binding(3) var<storage, read>       y_prof:    array<f32>;  // Ly*A  [j*A+k]
@group(0) @binding(4) var<storage, read_write> rows:      array<f32>;  // 2*(LY+1)*3 rolling
@group(0) @binding(5) var<storage, read_write> out_row:   array<f32>;  // (LY+1)*3 (cut row)

fn logaddexp(a: f32, b: f32) -> f32 {
    if (a <= NEG_INF) { return b; }
    if (b <= NEG_INF) { return a; }
    let m = max(a, b);
    return m + log(exp(a - m) + exp(b - m));
}
fn logaddexp3(a: f32, b: f32, c: f32) -> f32 { return logaddexp(logaddexp(a, b), c); }
fn logaddexp4(a: f32, b: f32, c: f32, d: f32) -> f32 { return logaddexp(logaddexp(a, b), logaddexp(c, d)); }

// Two-slot rolling-row base offset (slot = i parity), flattened j*3 + (s-1).
fn slot(i: u32) -> u32 { return (i & 1u) * (LY + 1u) * 3u; }

// log_trans[fr*5 + t]; S=0,M=1,I=2,D=3,E=4.
fn lt(fr: u32, t: u32) -> f32 { return log_trans[fr * 5u + t]; }

// Odds-ratio M emission of the M-step (i,j)→(i+1,j+1): logSumExp_k(xOdds[i][k] + yProf[j][k]).
fn emit(i: u32, j: u32) -> f32 {
    let xb = i * A;
    let yb = j * A;
    var m: f32 = NEG_INF;
    for (var k: u32 = 0u; k < A; k = k + 1u) { let t = x_odds[xb + k] + y_prof[yb + k]; if (t > m) { m = t; } }
    if (m <= NEG_INF) { return NEG_INF; }
    var s: f32 = 0.0;
    for (var k: u32 = 0u; k < A; k = k + 1u) { s = s + exp((x_odds[xb + k] + y_prof[yb + k]) - m); }
    return m + log(s);
}

var<workgroup> u_a: array<f32, 256>;
var<workgroup> v_a: array<f32, 256>;
var<workgroup> u_b: array<f32, 256>;
var<workgroup> v_b: array<f32, 256>;
var<workgroup> carry_f: f32;   // F[i, c*256-1, I] threaded across chunks

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3u) {
    let jl = lid.x;
    let i0 = params.i0;
    let i1 = params.i1;
    let j0 = params.j0;
    let j1 = params.j1;
    let s0 = params.s0;
    let vII = lt(2u, 2u);
    let nchunk = (LY + 1u + CHUNK - 1u) / CHUNK;

    // ---- main row loop ----
    var i: u32 = i0;
    loop {
        if (i > i1) { break; }
        let cur = slot(i);
        let prev = slot(i - 1u);   // row i0 never reads prev (M/D gated by i>i0)

        // clear cur row
        var cc: u32 = 0u;
        loop {
            if (cc >= nchunk) { break; }
            let jg = cc * CHUNK + jl;
            if (jg <= LY) { rows[cur + jg * 3u + 0u] = NEG_INF; rows[cur + jg * 3u + 1u] = NEG_INF; rows[cur + jg * 3u + 2u] = NEG_INF; }
            cc = cc + 1u;
        }
        storageBarrier(); workgroupBarrier();

        if (jl == 0u) { carry_f = NEG_INF; }
        workgroupBarrier();

        var c: u32 = 0u;
        loop {
            if (c >= nchunk) { break; }
            let jg = c * CHUNK + jl;
            let in_range = (jg >= j0) && (jg <= j1);

            // ---- Phase 1: M, D (read prev row) ----
            if (in_range && i > i0 && jg > j0) {
                var ps: f32 = NEG_INF;
                if (s0 == 0u && i == i0 + 1u && jg == j0 + 1u) { ps = lt(0u, 1u); } // S→M
                let lm = emit(i - 1u, jg - 1u);
                rows[cur + jg * 3u + 0u] = logaddexp4(ps,
                    rows[prev + (jg - 1u) * 3u + 0u] + lt(1u, 1u),
                    rows[prev + (jg - 1u) * 3u + 1u] + lt(2u, 1u),
                    rows[prev + (jg - 1u) * 3u + 2u] + lt(3u, 1u)) + lm;
            }
            if (in_range && i > i0) {
                var ps: f32 = NEG_INF;
                if (s0 == 0u && i == i0 + 1u && jg == j0) { ps = lt(0u, 3u); } // S→D
                rows[cur + jg * 3u + 2u] = logaddexp4(ps,
                    rows[prev + jg * 3u + 0u] + lt(1u, 3u),
                    rows[prev + jg * 3u + 1u] + lt(2u, 3u),
                    rows[prev + jg * 3u + 2u] + lt(3u, 3u));
            }
            storageBarrier(); workgroupBarrier();

            // ---- Seed s0 ∈ {M,D} at (i0,j0), before the I-scan reads cur[j0] ----
            if (i == i0 && jg == j0 && s0 != 0u) {
                let si = s0 - 1u;
                rows[cur + j0 * 3u + si] = logaddexp(rows[cur + j0 * 3u + si], 0.0);
            }
            storageBarrier(); workgroupBarrier();

            // ---- Phase 2: affine element for cur[jg][I] (reads cur M/D at jg-1) ----
            var elem_u: f32 = NEG_INF;
            var elem_v: f32 = 0.0;   // (NEG_INF, 0) identity passes the carry through
            if (in_range && jg > j0) {
                var ps: f32 = NEG_INF;
                if (s0 == 0u && i == i0 && jg == j0 + 1u) { ps = lt(0u, 2u); } // S→I
                elem_u = logaddexp3(ps,
                    rows[cur + (jg - 1u) * 3u + 0u] + lt(1u, 2u),   // M→I
                    rows[cur + (jg - 1u) * 3u + 2u] + lt(3u, 2u));  // D→I
                elem_v = vII;
            }
            u_a[jl] = elem_u; v_a[jl] = elem_v;
            workgroupBarrier();

            // ---- Phase 3: Hillis-Steele inclusive affine scan over the chunk ----
            var stride: u32 = 1u;
            var src_a: bool = true;
            loop {
                if (stride >= CHUNK) { break; }
                if (src_a) {
                    if (jl >= stride) { u_b[jl] = logaddexp(u_a[jl], v_a[jl] + u_a[jl - stride]); v_b[jl] = v_a[jl] + v_a[jl - stride]; }
                    else { u_b[jl] = u_a[jl]; v_b[jl] = v_a[jl]; }
                } else {
                    if (jl >= stride) { u_a[jl] = logaddexp(u_b[jl], v_b[jl] + u_b[jl - stride]); v_a[jl] = v_b[jl] + v_b[jl - stride]; }
                    else { u_a[jl] = u_b[jl]; v_a[jl] = v_b[jl]; }
                }
                workgroupBarrier();
                src_a = !src_a;
                stride = stride * 2u;
            }
            let local_u = select(u_b[jl], u_a[jl], src_a);
            let local_v = select(v_b[jl], v_a[jl], src_a);

            // ---- Phase 4: apply cross-chunk carry; write cur[jg][I] ----
            let cf = carry_f;
            let f_ij = logaddexp(local_u, local_v + cf);
            if (in_range && jg > j0) { rows[cur + jg * 3u + 1u] = f_ij; }
            storageBarrier(); workgroupBarrier();
            if (jl == CHUNK - 1u) { carry_f = logaddexp(local_u, local_v + cf); }
            workgroupBarrier();
            c = c + 1u;
        }
        storageBarrier(); workgroupBarrier();   // row i complete
        i = i + 1u;
    }

    // ---- copy the cut row (slot i1) to out_row ----
    let src = slot(i1);
    var co: u32 = 0u;
    loop {
        if (co >= nchunk) { break; }
        let jg = co * CHUNK + jl;
        if (jg <= LY) { out_row[jg * 3u + 0u] = rows[src + jg * 3u + 0u]; out_row[jg * 3u + 1u] = rows[src + jg * 3u + 1u]; out_row[jg * 3u + 2u] = rows[src + jg * 3u + 2u]; }
        co = co + 1u;
    }
}
