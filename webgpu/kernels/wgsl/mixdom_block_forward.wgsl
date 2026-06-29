// MixDom block-likelihood sweep G[k][l][d] — the heavy O(L^2) part of the MixDom partition Forward
// (`\secref{mixdom}`; #239 WGSL tier).  One thread per (domain d, block-start k) pair runs the
// sequential block scan over columns l = k..L-1 with last-touched-carry TKF state + the fragment
// Markov chain, writing G[(k*L+l)*NDOM+d].  The cheap inter-block Forward runs on the host afterwards
// (mirrors the SMIDE GPU split: GPU does the DP, host finalizes).
//
// f32 throughout (the audit chain's f32 tier); the per-thread last-touched branch state lives in a
// storage workspace `last_real_ws[tid*NB + r]` because NB (branch count) is not a compile-time bound.
// Fragtype count F is bounded by MAX_F (d3f1 has F=1; the host asserts F<=MAX_F).  Op order mirrors
// the TS/Rust reference modulo the logSumExp reduction (sequential logaddexp fold here vs max-factor
// there) — for F=1 there is a single term so the fold is exact; the parity tolerance is 1e-3.
//
// Bindings (all flat row-major; see rust/src/mixdom.rs for layouts):
//   0 log_u (L*NDOM)        1 log_breal (NB*NDOM*25)   2 log_broot (NDOM*25)
//   3 log_ext (NDOM*F*F)    4 log_notext (NDOM*F)      5 log_frag (NDOM*F)
//   6 type_real (NB*L,i32)  7 type_root (L,i32)        8 profile_id (L,i32)
//   9 last_real_ws (NDOM*L*NB, i32, scratch)          10 g_out (L*L*NDOM, f32, out)

override L: u32;
override NDOM: u32;
override NB: u32;
override F: u32;

const MAX_F: u32 = 8u;
const NEG_INF: f32 = -3.4028235e38;   // matches the Rust/TS NEG_INF sentinel
const ST_S: u32 = 0u;
const ST_E: u32 = 4u;

@group(0) @binding(0) var<storage, read>        log_u: array<f32>;
@group(0) @binding(1) var<storage, read>        log_breal: array<f32>;
@group(0) @binding(2) var<storage, read>        log_broot: array<f32>;
@group(0) @binding(3) var<storage, read>        log_ext: array<f32>;
@group(0) @binding(4) var<storage, read>        log_notext: array<f32>;
@group(0) @binding(5) var<storage, read>        log_frag: array<f32>;
@group(0) @binding(6) var<storage, read>        type_real: array<i32>;
@group(0) @binding(7) var<storage, read>        type_root: array<i32>;
@group(0) @binding(8) var<storage, read>        profile_id: array<i32>;
@group(0) @binding(9) var<storage, read_write>  last_real_ws: array<i32>;
@group(0) @binding(10) var<storage, read_write> g_out: array<f32>;

fn logaddexp(a: f32, b: f32) -> f32 {
    if (a <= NEG_INF) { return b; }
    if (b <= NEG_INF) { return a; }
    let m = max(a, b);
    return m + log(exp(a - m) + exp(b - m));
}

fn breal(r: u32, d: u32, s_from: u32, s_to: u32) -> f32 {
    return log_breal[((r * NDOM + d) * 5u + s_from) * 5u + s_to];
}
fn broot(d: u32, s_from: u32, s_to: u32) -> f32 {
    return log_broot[(d * 5u + s_from) * 5u + s_to];
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tid = gid.x;
    if (tid >= NDOM * L) { return; }
    let d = tid / L;
    let k = tid % L;
    let wb = tid * NB;   // per-thread last_real workspace base

    for (var r = 0u; r < NB; r = r + 1u) { last_real_ws[wb + r] = i32(ST_S); }
    var last_root: u32 = ST_S;
    var fintra: array<f32, MAX_F>;
    for (var g = 0u; g < F; g = g + 1u) { fintra[g] = NEG_INF; }
    var prev_profile: i32 = -1;

    for (var l = k; l < L; l = l + 1u) {
        // Per-column TKF increment over TOUCHED branches (carry last state across untouched).
        var log_branch_inc: f32 = 0.0;
        for (var r = 0u; r < NB; r = r + 1u) {
            let t = type_real[r * L + l];
            if (t != -1) {
                let st = u32(last_real_ws[wb + r]);
                log_branch_inc = log_branch_inc + breal(r, d, st, u32(t));
                last_real_ws[wb + r] = t;
            }
        }
        let tr = type_root[l];
        if (tr != -1) {
            log_branch_inc = log_branch_inc + broot(d, last_root, u32(tr));
            last_root = u32(tr);
        }

        let log_e = log_u[l * NDOM + d];   // single-class emission E(d,l,f)=U(l,d) ∀f
        if (l == k) {
            for (var g = 0u; g < F; g = g + 1u) {
                fintra[g] = log_branch_inc + log_frag[d * F + g] + log_e;
            }
        } else {
            let same = profile_id[l] == prev_profile;
            var nf: array<f32, MAX_F>;
            for (var g = 0u; g < F; g = g + 1u) {
                var acc: f32 = NEG_INF;
                for (var f = 0u; f < F; f = f + 1u) {
                    let t_not = log_notext[d * F + f] + log_branch_inc + log_frag[d * F + g];
                    var tcol: f32;
                    if (same) { tcol = logaddexp(log_ext[(d * F + f) * F + g], t_not); }
                    else { tcol = t_not; }
                    acc = logaddexp(acc, fintra[f] + tcol);
                }
                nf[g] = acc + log_e;
            }
            for (var g = 0u; g < F; g = g + 1u) { fintra[g] = nf[g]; }
        }
        prev_profile = profile_id[l];

        // Block close: every branch (incl root edge) closes from its last-touched state to End.
        var log_tend: f32 = 0.0;
        for (var r = 0u; r < NB; r = r + 1u) {
            log_tend = log_tend + breal(r, d, u32(last_real_ws[wb + r]), ST_E);
        }
        log_tend = log_tend + broot(d, last_root, ST_E);
        var acc2: f32 = NEG_INF;
        for (var f = 0u; f < F; f = f + 1u) { acc2 = logaddexp(acc2, fintra[f] + log_notext[d * F + f]); }
        g_out[(k * L + l) * NDOM + d] = acc2 + log_tend;
    }
}
