// Per-position 13×13 log TKF92 triad transition matrices (#162).
//
// WGSL f32 port of rust/src/tkf92.rs `tkf92_triad_log_transition` (itself a
// mirror of ts/tkf.ts's TriadHMM constructor): for each position p with branch
// lengths (ellY_p, ellZ_p) and shared TKF92 params (λ, μ, r, T_indel), build
// the 13-state log transition matrix — TKF91 triad (joint@ellY × cond@ellZ via
// 4 rules over TriadStateToYZ) + boundary-preserving r-correction + temperature.
//
// Output `out_mats[p*169 .. p*169+169]` is row-major [from][to], directly the
// `input_mats` expected by triad_prefix_scan.wgsl (override S = 13).  One
// invocation per position.
//
// Precision: f32 acceleration tier, validated to atol 1e-3 vs the TS/Rust f64
// reference on probabilistically-appreciable entries (log ≥ −15) at realistic
// branch lengths — actual residual ~3e-5.  The key is computing the real-space
// β and (1−α) via expm1 (β = λ·e1/denom_mix, 1−α = −expm1(−μt)): the naive
// exp(−λt)−exp(−μt) and 1−exp(−μt) forms cancel to ~0 significant digits at
// small t in f32 (that was an ~8e-2 error in the γ closed form); log1p/expm1
// use a small-|x| Taylor series so those cancellations stay accurate.

override NPOS: u32;        // number of positions (for bounds)

const NEG_INF: f32 = -3.402823466e+38f;
const N: u32 = 13u;       // triad states
const NN: u32 = 169u;     // 13*13

// SMIDE indices: S=0, M=1, I=2, D=3, E=4.
// TriadStateToYZ, indexed by TriadStateIndex (SS sI MM mI MD IM iI ID Ds Dm Di Dd EE).
const YZ_Y = array<u32, 13>(0u, 0u, 1u, 1u, 1u, 2u, 2u, 2u, 3u, 3u, 3u, 3u, 4u);
const YZ_Z = array<u32, 13>(0u, 2u, 1u, 2u, 3u, 1u, 2u, 3u, 0u, 1u, 2u, 3u, 4u);

struct BuildParams {
    lambda: f32,
    mu: f32,
    r: f32,
    temp_indel: f32,
}

@group(0) @binding(0) var<storage, read>       ell:      array<f32>;  // [2p]=ellY, [2p+1]=ellZ
@group(0) @binding(1) var<storage, read_write> out_mats: array<f32>;  // [p][13][13]
@group(0) @binding(2) var<uniform>             params:   BuildParams;

fn expm1_f(x: f32) -> f32 {
    if (abs(x) < 0.35) {
        // x + x²/2 + x³/6 + x⁴/24 + x⁵/120
        return x * (1.0 + x * (0.5 + x * (0.16666667 + x * (0.041666668 + x * 0.008333334))));
    }
    return exp(x) - 1.0;
}

fn log1p_f(x: f32) -> f32 {
    if (abs(x) < 0.35) {
        // x − x²/2 + x³/3 − x⁴/4 + x⁵/5
        return x * (1.0 - x * (0.5 - x * (0.33333334 - x * (0.25 - x * 0.2))));
    }
    return log(1.0 + x);
}

// log(1 − exp(−x)) for x > 0 (Mächler two-branch).
fn log1mexp_f(x: f32) -> f32 {
    if (x <= 0.0) { return NEG_INF; }
    if (x < 0.6931472) {     // ln 2
        return log(-expm1_f(-x));   // −expm1(−x) = 1 − exp(−x), accurate for small x
    }
    return log1p_f(-exp(-x));
}

// Indel-side TKF log-probs at branch length t → out[0..6] =
// kappa, logAlpha, log1mAlpha, logBeta, log1mBeta, logGamma, log1mGamma.
fn tkf_logs(t: f32) -> array<f32, 7> {
    let lambda = params.lambda;
    let mu = params.mu;
    let kappa = lambda / mu;
    // Stable real β and (1−α): the f32 cancellations in exp(−λt)−exp(−μt) and
    // 1−exp(−μt) at small t are removed via expm1.  exp(−λt) factors out of the
    // β numerator and denominator, leaving β = λ·e1/denom_mix; and 1−α = −expm1(−μt).
    // (The naive forms lose ~all significant digits at small t in f32 — this was
    // the dominant ~8e-2 error in the γ closed form.)
    let mu_minus_lam = mu - lambda;
    let e1 = -expm1_f(-mu_minus_lam * t);   // 1 − exp(−(μ−λ)t)
    let denom_mix = mu_minus_lam + lambda * e1;
    let one_minus_alpha = -expm1_f(-mu * t); // 1 − exp(−μt)
    var beta: f32;
    if (denom_mix == 0.0) { beta = 0.0; } else { beta = clamp(lambda * e1 / denom_mix, 0.0, 1.0); }
    var gamma: f32;
    if (mu_minus_lam * t < 1e-6) {
        gamma = clamp((lambda * t / 2.0) * (1.0 - (5.0 * mu + 2.0 * lambda) * t / 6.0), 0.0, 1.0);
    } else if (one_minus_alpha == 0.0) {
        gamma = 0.0;
    } else {
        gamma = clamp(1.0 - (mu * beta) / (lambda * one_minus_alpha), 0.0, 1.0);
    }

    let log_alpha = -mu * t;
    var log_1m_alpha: f32;
    if (mu * t == 0.0) { log_1m_alpha = NEG_INF; } else { log_1m_alpha = log1mexp_f(mu * t); }
    var log_e1: f32;
    if (e1 == 0.0) { log_e1 = NEG_INF; } else { log_e1 = log(e1); }
    let log_denom_mix = log(denom_mix);
    let log_beta = log(lambda) + log_e1 - log_denom_mix;
    let log_1m_beta = log(mu_minus_lam) - log_denom_mix;

    var log_gamma: f32;
    var log_1m_gamma: f32;
    if (mu_minus_lam * t < 1e-6) {
        let correction = (5.0 * mu + 2.0 * lambda) * t / 6.0;
        if (t == 0.0) {
            log_gamma = NEG_INF;
        } else {
            log_gamma = log(lambda) + log(t) - 0.6931472 + log1p_f(-correction);
        }
        if (log_gamma == NEG_INF) { log_1m_gamma = 0.0; } else { log_1m_gamma = log1mexp_f(-log_gamma); }
    } else {
        if (gamma == 0.0) { log_gamma = NEG_INF; } else { log_gamma = log(gamma); }
        log_1m_gamma = log1p_f(-gamma);
    }

    return array<f32, 7>(kappa, log_alpha, log_1m_alpha, log_beta, log_1m_beta, log_gamma, log_1m_gamma);
}

// log(exp(a)+exp(b)) with NEG_INF guard (for the r-correction self-loop).
fn logaddexp(a: f32, b: f32) -> f32 {
    if (a <= NEG_INF) { return b; }
    if (b <= NEG_INF) { return a; }
    let m = max(a, b);
    return m + log(exp(a - m) + exp(b - m));
}

// Fill a 5×5 log matrix `out` (row-major) from indel logs.  `joint` adds the
// κ factor (and (1−κ) on →E); `cond` (joint=false) drops it.
fn fill_5x5(p: array<f32, 7>, joint: bool, out: ptr<function, array<f32, 25>>) {
    let log_alpha = p[1]; let log_1m_alpha = p[2];
    let log_beta = p[3]; let log_1m_beta = p[4];
    let log_gamma = p[5]; let log_1m_gamma = p[6];
    var log_kappa: f32 = 0.0;
    var log_1m_kappa: f32 = 0.0;
    if (joint) { log_kappa = log(p[0]); log_1m_kappa = log1p_f(-p[0]); }
    let mrow_m = log_1m_beta + log_kappa + log_alpha;
    let mrow_i = log_beta;
    let mrow_d = log_1m_beta + log_kappa + log_1m_alpha;
    let mrow_e = log_1m_beta + log_1m_kappa;
    let drow_m = log_1m_gamma + log_kappa + log_alpha;
    let drow_i = log_gamma;
    let drow_d = log_1m_gamma + log_kappa + log_1m_alpha;
    let drow_e = log_1m_gamma + log_1m_kappa;
    // rows S(0),M(1),I(2) identical; D(3); E(4) absorbing.
    for (var r: u32 = 0u; r < 3u; r = r + 1u) {
        (*out)[r * 5u + 0u] = NEG_INF;
        (*out)[r * 5u + 1u] = mrow_m;
        (*out)[r * 5u + 2u] = mrow_i;
        (*out)[r * 5u + 3u] = mrow_d;
        (*out)[r * 5u + 4u] = mrow_e;
    }
    (*out)[15u] = NEG_INF; (*out)[16u] = drow_m; (*out)[17u] = drow_i; (*out)[18u] = drow_d; (*out)[19u] = drow_e;
    for (var c: u32 = 0u; c < 5u; c = c + 1u) { (*out)[20u + c] = NEG_INF; }
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
    let p = gid.x;
    if (p >= NPOS) { return; }

    let py = tkf_logs(ell[2u * p]);
    let pz = tkf_logs(ell[2u * p + 1u]);
    var joint: array<f32, 25>;
    var cond: array<f32, 25>;
    fill_5x5(py, true, &joint);
    fill_5x5(pz, false, &cond);

    let log_r = select(log(params.r), NEG_INF, params.r == 0.0);
    let log_1mr = log1p_f(-params.r);
    let inv_t = 1.0 / params.temp_indel;
    let base = p * NN;

    for (var i: u32 = 0u; i < N; i = i + 1u) {
        let i1 = YZ_Y[i]; let i2 = YZ_Z[i];
        for (var j: u32 = 0u; j < N; j = j + 1u) {
            let j1 = YZ_Y[j]; let j2 = YZ_Z[j];
            // --- TKF91 triad (4 rules); SS column / EE row are NEG_INF. ---
            var tri: f32 = NEG_INF;
            if (j == 0u || i == 12u) {
                tri = NEG_INF;
            } else if (i1 != 3u && j1 == i1 && j2 == 2u) {
                tri = cond[i2 * 5u + j2];                       // Rule 2 (Z-only insert)
            } else if (j == 12u || ((j1 == 1u || j1 == 2u) && (j2 == 1u || j2 == 3u))) {
                let a = joint[i1 * 5u + j1];                    // Rule 3 (combined Y+Z)
                let b = cond[i2 * 5u + j2];
                if (a <= NEG_INF || b <= NEG_INF) { tri = NEG_INF; } else { tri = a + b; }
            } else if (j1 == 3u && j2 == i2) {
                tri = joint[i1 * 5u + j1];                      // Rule 4 (Y-only D)
            }
            // --- r-correction ---
            var v: f32;
            let is_terminal = (i == 0u) || (i == 12u);
            if (i == j && !is_terminal) {
                v = logaddexp(log_r, log_1mr + tri);
            } else {
                v = log_1mr + tri;
            }
            // --- indel temperature ---
            if (params.temp_indel != 1.0 && v > NEG_INF) { v = v * inv_t; }
            out_mats[base + i * N + j] = v;
        }
    }
}
