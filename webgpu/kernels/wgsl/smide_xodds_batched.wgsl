// BMTR ctxBuild-on-GPU (Stage 1): the per-candidate substitution premultiply that WAS the
// CPU ctxBuild wall (makeSmideLinSpaceCtx, O(N·Lx·A²), ~94% of the GPU-path time at L=1455).
//
// Computes, for each candidate b and ancestor row i, the FOLDED match-odds strip that
// smide_forward_scalar_batched.wgsl reads at binding 1:
//     x_odds[b][i][k] = logSumExp_κ( x_raw[b][i][κ] + log_em[b][κ][k] )  −  logExD[b][i]
//     logExD[b][i]    = logSumExp_κ( x_raw[b][i][κ] + log_del[κ] )
// and the per-candidate deletion background bg_del[b] = Σ_i logExD[b][i] (the host adds the
// shared logInsTotal, computed once from the shared descendant, to form logDelTotal+logInsTotal).
//
// The descendant y-fold (−logEyI) and logInsTotal are SHARED across the batch (one pruned
// subtree x), so they are done once on the host — only the ANCESTOR premultiply is per-candidate
// and belongs here.  log_em is per-candidate because the pendant length ℓ_mx varies per trial
// (the eigendecomp reconstruction exp(Q·ℓ_mx) stays on the host for now — O(A³), ~1% of ctxBuild).
//
// One workgroup (256 threads) per candidate, indexed by @builtin(workgroup_id).y — the SAME
// batch layout as the Forward kernel, so the two dispatches chain buffer-to-buffer with no host
// round-trip between them.  f32 (the gpu-f32 statistical tier); parity oracle = makeSmideLinSpaceCtx.

override LX: u32;   // bin ancestor length (rows 0..LX-1; per-candidate Lx_b ≤ LX)
override A:  u32;   // alphabet size

const NEG_INF: f32 = -3.402823466e+38f;
const CHUNK: u32 = 256u;
const MAXLX: u32 = 4096u;   // workgroup logExD cache bound (LX must be ≤ MAXLX)

@group(0) @binding(0) var<storage, read>       x_raw:   array<f32>;  // N*LX*A [b*LX*A + i*A + κ]
@group(0) @binding(1) var<storage, read>       log_em:  array<f32>;  // N*A*A  [b*A*A + κ*A + k]
@group(0) @binding(2) var<storage, read>       log_del: array<f32>;  // A      (shared D-emission)
@group(0) @binding(3) var<storage, read>       dims:    array<u32>;  // N*2   [2*b]=Lx_b, [2*b+1]=Ly_b
@group(0) @binding(4) var<storage, read_write> x_odds:  array<f32>;  // N*LX*A  folded output
@group(0) @binding(5) var<storage, read_write> bg_del:  array<f32>;  // N       Σ_i logExD[i]

var<workgroup> logExD_wg: array<f32, 4096>;   // per-row deletion background (i in 0..Lx-1)

fn lse2(a: f32, b: f32) -> f32 {
    if (a <= NEG_INF) { return b; }
    if (b <= NEG_INF) { return a; }
    let m = max(a, b);
    return m + log(exp(a - m) + exp(b - m));
}

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3u, @builtin(workgroup_id) wid: vec3u) {
    let t = lid.x;
    let b = wid.y;
    let Lx = dims[2u * b + 0u];
    let xBase = b * LX * A;
    let emBase = b * A * A;

    // Phase A: logExD[i] = lse_κ( x_raw[b][i][κ] + log_del[κ] ), rows strided by 256.
    var i: u32 = t;
    loop {
        if (i >= Lx) { break; }
        let xb = xBase + i * A;
        var mx: f32 = NEG_INF;
        for (var k: u32 = 0u; k < A; k = k + 1u) { let v = x_raw[xb + k] + log_del[k]; if (v > mx) { mx = v; } }
        var acc: f32 = NEG_INF;
        if (mx > NEG_INF) { var s: f32 = 0.0; for (var k: u32 = 0u; k < A; k = k + 1u) { s = s + exp((x_raw[xb + k] + log_del[k]) - mx); } acc = mx + log(s); }
        logExD_wg[i] = acc;
        i = i + CHUNK;
    }
    workgroupBarrier();

    // Phase B: x_odds[i][k] = lse_κ( x_raw[b][i][κ] + log_em[b][κ][k] ) − logExD[i], over (i,k) strided by 256.
    let npairs = Lx * A;
    var p: u32 = t;
    loop {
        if (p >= npairs) { break; }
        let ii = p / A;
        let kk = p % A;
        let xb = xBase + ii * A;
        var mx: f32 = NEG_INF;
        for (var kap: u32 = 0u; kap < A; kap = kap + 1u) { let v = x_raw[xb + kap] + log_em[emBase + kap * A + kk]; if (v > mx) { mx = v; } }
        var odd: f32 = NEG_INF;
        if (mx > NEG_INF) { var s: f32 = 0.0; for (var kap: u32 = 0u; kap < A; kap = kap + 1u) { s = s + exp((x_raw[xb + kap] + log_em[emBase + kap * A + kk]) - mx); } odd = mx + log(s); }
        let ex = logExD_wg[ii];
        x_odds[xBase + ii * A + kk] = select(odd - ex, NEG_INF, odd <= NEG_INF);
        p = p + CHUNK;
    }

    // Phase C: bg_del[b] = Σ_{i<Lx} logExD[i]  (thread 0; Lx ≤ a few thousand ⇒ serial is fine).
    if (t == 0u) {
        var s: f32 = 0.0;
        var ii: u32 = 0u;
        loop { if (ii >= Lx) { break; } s = s + logExD_wg[ii]; ii = ii + 1u; }
        bg_del[b] = s;
    }
}
