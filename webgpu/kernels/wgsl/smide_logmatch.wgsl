// SMIDE log-match emission precompute, on-GPU.
//
// Computes  log_match[a*LY + b] = log Σ_k exp(x_odds[a*A + k] + y_prof[b*A + k])
// for every ancestor position a ∈ [0, LX) and descendant position b ∈ [0, LY).
//
// PROFILE-LEVEL ODDS.  x_odds carries −logExD[a] and y_prof carries −logEyI[b]
// (folded host-side; see smide_xodds.wgsl), so this lse yields the profile-level
// odds[E] = E_M/(E_D·E_I) emission that ts/smide.ts SmideForwardMatrix uses — NOT
// the per-residue E[odds] (the bug that froze protein alignment mixing).  The
// folded backgrounds are each constant across k, so they pass straight through
// the log-sum-exp; this kernel is unchanged.
//
// WHY THIS EXISTS.  The SMIDE row-scan Forward reads a precomputed
// `log_match[(i-1)*LY + (j-1)]` at each M cell.  That matrix was previously
// filled HOST-SIDE in JS — an O(LX·LY·A) log-sum-exp over the alphabet.
// Profiling (bench-smide.ts)
// showed that interpreted-JS loop was 100–800% of the entire WGSL Forward
// wall-clock at protein scale (A = 20), while the GPU row-scan itself was
// ~0.2 ms: the host log-sum-exp, not the kernel, was the bottleneck.  This
// kernel moves it onto the idle GPU.  The host now only computes `x_odds`
// (O(LX·A²), cheap, kept in f64 for the alphabet reduction's precision) and
// uploads `x_odds` (LX·A) + `y_prof` (LY·A) — far smaller than the LX·LY
// `log_match` upload it replaces.
//
// Precision.  The reduction is f32 here vs f64 on the host previously.  The
// row-scan DP it feeds is already all-f32, so this adds at most a few ULP of
// f32 rounding per emission — well inside the established atol=1e-3 forward
// tolerance (verified by run-smide-scalar-parity / run-smide-protein-parity).
//
// The GPU Forward is full-envelope only, so every cell in [0,LX)×[0,LY) is
// read by the row-scan; this pass fills all of them.

override LX: u32;
override LY: u32;
override A: u32; // alphabet size

const NEG_INF: f32 = -3.402823466e+38f;

@group(0) @binding(0) var<storage, read>       x_odds: array<f32>;    // LX * A
@group(0) @binding(1) var<storage, read>       y_prof: array<f32>;    // LY * A
@group(0) @binding(2) var<storage, read_write> log_match: array<f32>; // LX * LY

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3u) {
    let idx = gid.x;
    let total = LX * LY;
    if (idx >= total) { return; }
    let a = idx / LY; // ancestor position
    let b = idx % LY; // descendant position
    let xb = a * A;
    let yb = b * A;

    // log Σ_k exp(x_odds[a,k] + y_prof[b,k]), stable via the max-shift trick.
    var mx: f32 = NEG_INF;
    for (var k: u32 = 0u; k < A; k = k + 1u) {
        let t = x_odds[xb + k] + y_prof[yb + k];
        if (t > mx) { mx = t; }
    }
    if (mx <= NEG_INF) { log_match[idx] = NEG_INF; return; }
    var s: f32 = 0.0;
    for (var k: u32 = 0u; k < A; k = k + 1u) {
        s = s + exp((x_odds[xb + k] + y_prof[yb + k]) - mx);
    }
    log_match[idx] = mx + log(s);
}
