// SMIDE Forward DP, ANTI-DIAGONAL wavefront (full envelope).
//
// Cell (i,j) depends only on EARLIER anti-diagonals d=i+j:
//   M(i,j) ← (i-1,j-1) [d-2];  I(i,j) ← (i,j-1) [d-1];  D(i,j) ← (i-1,j) [d-1].
// So all cells on a diagonal are INDEPENDENT — no within-row I-recurrence /
// affine scan at all.  Each diagonal is one compute pass (dispatched across
// many workgroups → many SMs); diagonals are sequential (the compute-pass
// boundary in a single command encoder provides the inter-diagonal barrier).
// Per-pass `d` / `i_lo` / `count` come from a dynamic-offset uniform so the
// whole sweep is ONE submit and ONE pipeline.
//
// Storage: full dp[(i*(LY+1)+j)*3 + s] (init NEG_INF on host; S→{M,I,D}
// boundary terms added inline, matching smide_forward_rowscan).  Emission:
// odds-ratio; log_match precomputed; host adds logDelTotal + logInsTotal.
//
// This is the multi-SM path: unlike the single-workgroup row-scan, the
// anti-diagonal spreads each diagonal's cells across the whole GPU.

override LX: u32;
override LY: u32;
override WG: u32 = 256u; // workgroup size (sweep 64 vs 256 to engage more SMs)

const NEG_INF: f32 = -3.402823466e+38f;

fn lae(a: f32, b: f32) -> f32 {
    if (a <= NEG_INF) { return b; }
    if (b <= NEG_INF) { return a; }
    let m = max(a, b);
    return m + log(exp(a - m) + exp(b - m));
}
fn lae4(a: f32, b: f32, c: f32, d: f32) -> f32 { return lae(lae(a, b), lae(c, d)); }

struct DiagParams {
    d: u32,      // the anti-diagonal index = i + j
    i_lo: u32,   // first i on this diagonal = max(0, d - LY)
    count: u32,  // number of cells on this diagonal
    _pad: u32,
}

@group(0) @binding(0) var<uniform> P: DiagParams; // dynamic offset per pass
@group(0) @binding(1) var<storage, read>       log_trans: array<f32>; // 5*5
@group(0) @binding(2) var<storage, read>       log_match: array<f32>; // LX*LY
@group(0) @binding(3) var<storage, read_write> dp: array<f32>;        // (LX+1)*(LY+1)*3

fn t_(a: u32, b: u32) -> f32 { return log_trans[a * 5u + b]; }
fn dp_idx(i: u32, j: u32, s: u32) -> u32 { return (i * (LY + 1u) + j) * 3u + s; }

@compute @workgroup_size(WG)
fn main(@builtin(global_invocation_id) gid: vec3u) {
    let idx = gid.x;
    if (idx >= P.count) { return; }
    let i = P.i_lo + idx;
    let j = P.d - i; // i + j = d

    // M(i,j) ← (i-1, j-1) [diagonal d-2]
    if (i > 0u && j > 0u) {
        var sterm: f32 = NEG_INF;
        if (i == 1u && j == 1u) { sterm = t_(0u, 1u); } // S→M
        let pm = dp[dp_idx(i - 1u, j - 1u, 0u)];
        let pi = dp[dp_idx(i - 1u, j - 1u, 1u)];
        let pd = dp[dp_idx(i - 1u, j - 1u, 2u)];
        dp[dp_idx(i, j, 0u)] =
            lae4(sterm, pm + t_(1u, 1u), pi + t_(2u, 1u), pd + t_(3u, 1u))
            + log_match[(i - 1u) * LY + (j - 1u)];
    }
    // I(i,j) ← (i, j-1) [diagonal d-1]
    if (j > 0u) {
        var sterm: f32 = NEG_INF;
        if (i == 0u && j == 1u) { sterm = t_(0u, 2u); } // S→I
        let pm = dp[dp_idx(i, j - 1u, 0u)];
        let pi = dp[dp_idx(i, j - 1u, 1u)];
        let pd = dp[dp_idx(i, j - 1u, 2u)];
        dp[dp_idx(i, j, 1u)] =
            lae4(sterm, pm + t_(1u, 2u), pi + t_(2u, 2u), pd + t_(3u, 2u));
    }
    // D(i,j) ← (i-1, j) [diagonal d-1]
    if (i > 0u) {
        var sterm: f32 = NEG_INF;
        if (i == 1u && j == 0u) { sterm = t_(0u, 3u); } // S→D
        let pm = dp[dp_idx(i - 1u, j, 0u)];
        let pi = dp[dp_idx(i - 1u, j, 1u)];
        let pd = dp[dp_idx(i - 1u, j, 2u)];
        dp[dp_idx(i, j, 2u)] =
            lae4(sterm, pm + t_(1u, 3u), pi + t_(2u, 3u), pd + t_(3u, 3u));
    }
}
