// Band-limited log_match precompute (for idea-3: GPU computes the match
// emissions, CPU does the DP).  Computes, for each band M cell (i, j) with
// i = xbegin[j] + t, the emission log_match[i-1, j-1] = lse_k(x_odds[i-1,k] +
// y[j-1,k]), stored band-compact at logmatch_band[j*W + t].  Only the band's M
// cells are computed/transferred (≈ K·Ly), not the full Lx·Ly matrix.
//
// Consumed by SmideForwardBandCompact when given a precomputedLogMatchBand:
// it reads logmatch_band[j*W + (i - xbegin[j])] instead of computing the
// O(A) lse inline per M cell.

override LX: u32;
override LY: u32;
override A: u32;
override W: u32; // band-compact padded band width (line stride)

const NEG_INF: f32 = -3.402823466e+38f;

@group(0) @binding(0) var<storage, read>       x_odds: array<f32>;       // LX*A
@group(0) @binding(1) var<storage, read>       y_prof: array<f32>;       // LY*A
@group(0) @binding(2) var<storage, read>       xbegin: array<u32>;       // LY+1
@group(0) @binding(3) var<storage, read_write> logmatch_band: array<f32>; // W*(LY+1)

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3u) {
    let idx = gid.x;
    let total = W * (LY + 1u);
    if (idx >= total) { return; }
    let j = idx / W;
    let t = idx % W;
    let i = xbegin[j] + t; // ancestor coord of the M cell at band position t

    // M cell (i,j) reads log_match[i-1, j-1]; needs i>=1 and j>=1, both in range.
    if (j < 1u || i < 1u) { logmatch_band[idx] = NEG_INF; return; }
    let a = i - 1u;
    let b = j - 1u;
    if (a >= LX || b >= LY) { logmatch_band[idx] = NEG_INF; return; }

    var mx: f32 = NEG_INF;
    for (var k: u32 = 0u; k < A; k = k + 1u) {
        let v = x_odds[a * A + k] + y_prof[b * A + k];
        if (v > mx) { mx = v; }
    }
    if (mx <= NEG_INF) { logmatch_band[idx] = NEG_INF; return; }
    var s: f32 = 0.0;
    for (var k: u32 = 0u; k < A; k = k + 1u) {
        s = s + exp((x_odds[a * A + k] + y_prof[b * A + k]) - mx);
    }
    logmatch_band[idx] = mx + log(s);
}
