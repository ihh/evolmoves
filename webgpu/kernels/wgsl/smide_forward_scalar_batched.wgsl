// BMTR batched SCALAR linear-space FORWARD (\secref{batchforward}): computes N
// candidates' full Forward log-likelihoods in ONE dispatch, each in O(SMIDE·Ly)
// rolling-row memory (NO full matrix, NO traceback — BMTR selection needs only the
// scalar realign-marginal Forward).  One workgroup (256 threads) per candidate, indexed
// by @builtin(workgroup_id).y; the inner recurrence is smide_forward_strip.wgsl's proven
// full-envelope rolling-strip (rowscan + Hillis-Steele affine I-scan, #161/#172), run
// end-to-end from S at (0,0) to (Lx_b, Ly_b) and read at the absorbing state E.
//
// Per-candidate buffers are strided by the batch index b (padded to the geometric BIN
// dims LX/LY so one compiled pipeline covers the bin group; padding cells are never read
// because the row loop bound is the candidate's true Lx_b and the absorbing state is read
// at (Lx_b, Ly_b)).  f32 + log-rescale (the ledger gpu-f32 statistical tier); the host
// folds the −logExD/−logEyI single-sequence backgrounds into x_odds/y_prof (constant
// across k ⇒ pass through the lse), matching ts/smide.ts forwardLikelihoodLinearSpace's
// odds[E] convention, and adds logDelTotal+logInsTotal on the host for the FULL forward.

override LX: u32;   // bin ancestor length (rows 0..LX; per-candidate Lx_b ≤ LX)
override LY: u32;   // bin descendant length (cols 0..LY; per-candidate Ly_b ≤ LY)
override A:  u32;   // alphabet size
override SHARED_Y: u32 = 0u;  // 1 ⇒ all candidates read ONE shared y_prof (yBase=0), for the BMTR
                              // deferred move whose pruned-subtree descendant is shared (Stage 1
                              // ctxBuild-on-GPU); 0 (default) ⇒ per-candidate y (existing callers).

const NEG_INF: f32 = -3.402823466e+38f;
const CHUNK: u32 = 256u;

@group(0) @binding(0) var<storage, read>       log_trans: array<f32>;  // N*25  [b*25 + fr*5 + t]
@group(0) @binding(1) var<storage, read>       x_odds:    array<f32>;  // N*LX*A [b*LX*A + i*A + k]
@group(0) @binding(2) var<storage, read>       y_prof:    array<f32>;  // N*LY*A [b*LY*A + j*A + k]
@group(0) @binding(3) var<storage, read>       dims:      array<u32>;  // N*2   [2*b]=Lx_b, [2*b+1]=Ly_b
@group(0) @binding(4) var<storage, read_write> rows:      array<f32>;  // N*2*(LY+1)*3 rolling
@group(0) @binding(5) var<storage, read_write> out_scalar: array<f32>; // N   internal log forward

fn logaddexp(a: f32, b: f32) -> f32 {
    if (a <= NEG_INF) { return b; }
    if (b <= NEG_INF) { return a; }
    let m = max(a, b);
    return m + log(exp(a - m) + exp(b - m));
}
fn logaddexp3(a: f32, b: f32, c: f32) -> f32 { return logaddexp(logaddexp(a, b), c); }
fn logaddexp4(a: f32, b: f32, c: f32, d: f32) -> f32 { return logaddexp(logaddexp(a, b), logaddexp(c, d)); }

var<workgroup> u_a: array<f32, 256>;
var<workgroup> v_a: array<f32, 256>;
var<workgroup> u_b: array<f32, 256>;
var<workgroup> v_b: array<f32, 256>;
var<workgroup> carry_f: f32;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3u, @builtin(workgroup_id) wid: vec3u) {
    let jl = lid.x;
    let b = wid.y;                       // candidate index
    let Lx = dims[2u * b + 0u];
    let Ly = dims[2u * b + 1u];

    // Per-candidate strides.
    let ltBase   = b * 25u;
    let xBase    = b * LX * A;
    let yBase    = select(b * LY * A, 0u, SHARED_Y == 1u);
    let rowsBase = b * 2u * (LY + 1u) * 3u;

    let nchunk = (LY + 1u + CHUNK - 1u) / CHUNK;
    let vII = log_trans[ltBase + 2u * 5u + 2u];  // lt(I,I)

    // slot(i): two-row rolling base within this candidate's rows region.
    // rows index = rowsBase + (i&1)*(LY+1)*3 + j*3 + (s-1)   (s: M=1,I=2,D=3)

    var i: u32 = 0u;
    loop {
        if (i > Lx) { break; }
        let cur  = rowsBase + (i & 1u) * (LY + 1u) * 3u;
        let prev = rowsBase + ((i - 1u) & 1u) * (LY + 1u) * 3u;  // row 0 never reads prev (M/D gated i>0)

        // clear cur row
        var cc: u32 = 0u;
        loop {
            if (cc >= nchunk) { break; }
            let jg = cc * CHUNK + jl;
            if (jg <= Ly) { rows[cur + jg * 3u + 0u] = NEG_INF; rows[cur + jg * 3u + 1u] = NEG_INF; rows[cur + jg * 3u + 2u] = NEG_INF; }
            cc = cc + 1u;
        }
        storageBarrier(); workgroupBarrier();

        if (jl == 0u) { carry_f = NEG_INF; }
        workgroupBarrier();

        var c: u32 = 0u;
        loop {
            if (c >= nchunk) { break; }
            let jg = c * CHUNK + jl;
            let in_range = (jg <= Ly);

            // ---- Phase 1: M, D (read prev row) ----
            if (in_range && i > 0u && jg > 0u) {
                var ps: f32 = NEG_INF;
                if (i == 1u && jg == 1u) { ps = log_trans[ltBase + 0u * 5u + 1u]; }  // S→M
                // emit(i-1,jg-1) = lse_k(x_odds[i-1][k] + y_prof[jg-1][k])
                let xb = xBase + (i - 1u) * A;
                let yb = yBase + (jg - 1u) * A;
                var mm: f32 = NEG_INF;
                for (var k: u32 = 0u; k < A; k = k + 1u) { let t = x_odds[xb + k] + y_prof[yb + k]; if (t > mm) { mm = t; } }
                var lm: f32 = NEG_INF;
                if (mm > NEG_INF) { var s: f32 = 0.0; for (var k: u32 = 0u; k < A; k = k + 1u) { s = s + exp((x_odds[xb + k] + y_prof[yb + k]) - mm); } lm = mm + log(s); }
                rows[cur + jg * 3u + 0u] = logaddexp4(ps,
                    rows[prev + (jg - 1u) * 3u + 0u] + log_trans[ltBase + 1u * 5u + 1u],
                    rows[prev + (jg - 1u) * 3u + 1u] + log_trans[ltBase + 2u * 5u + 1u],
                    rows[prev + (jg - 1u) * 3u + 2u] + log_trans[ltBase + 3u * 5u + 1u]) + lm;
            }
            if (in_range && i > 0u) {
                var ps: f32 = NEG_INF;
                if (i == 1u && jg == 0u) { ps = log_trans[ltBase + 0u * 5u + 3u]; }  // S→D
                rows[cur + jg * 3u + 2u] = logaddexp4(ps,
                    rows[prev + jg * 3u + 0u] + log_trans[ltBase + 1u * 5u + 3u],
                    rows[prev + jg * 3u + 1u] + log_trans[ltBase + 2u * 5u + 3u],
                    rows[prev + jg * 3u + 2u] + log_trans[ltBase + 3u * 5u + 3u]);
            }
            storageBarrier(); workgroupBarrier();

            // ---- Phase 2: affine element for cur[jg][I] (reads cur M/D at jg-1) ----
            var elem_u: f32 = NEG_INF;
            var elem_v: f32 = 0.0;
            if (in_range && jg > 0u) {
                var ps: f32 = NEG_INF;
                if (i == 0u && jg == 1u) { ps = log_trans[ltBase + 0u * 5u + 2u]; }  // S→I
                elem_u = logaddexp3(ps,
                    rows[cur + (jg - 1u) * 3u + 0u] + log_trans[ltBase + 1u * 5u + 2u],   // M→I
                    rows[cur + (jg - 1u) * 3u + 2u] + log_trans[ltBase + 3u * 5u + 2u]);  // D→I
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
            if (in_range && jg > 0u) { rows[cur + jg * 3u + 1u] = f_ij; }
            storageBarrier(); workgroupBarrier();
            if (jl == CHUNK - 1u) { carry_f = logaddexp(local_u, local_v + cf); }
            workgroupBarrier();
            c = c + 1u;
        }
        storageBarrier(); workgroupBarrier();
        i = i + 1u;
    }

    // ---- Absorbing state: internal log forward = lse over {M,I,D}@(Lx,Ly) + lt(·,E). ----
    if (jl == 0u) {
        let fin = rowsBase + (Lx & 1u) * (LY + 1u) * 3u + Ly * 3u;
        var acc: f32 = logaddexp3(
            rows[fin + 0u] + log_trans[ltBase + 1u * 5u + 4u],   // M→E
            rows[fin + 1u] + log_trans[ltBase + 2u * 5u + 4u],   // I→E
            rows[fin + 2u] + log_trans[ltBase + 3u * 5u + 4u]);  // D→E
        if (Lx == 0u && Ly == 0u) { acc = logaddexp(acc, log_trans[ltBase + 0u * 5u + 4u]); }  // S→E
        out_scalar[b] = acc;
    }
}
