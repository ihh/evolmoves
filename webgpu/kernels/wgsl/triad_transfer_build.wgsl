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
// reference on probabilistically-appreciable entries (log ≥ −15) — actual
// residual ~3e-5.  The TKF quantities are all computed in cancellation-free
// form: e1 = −expm1(−(μ−λ)t) and 1−α = −expm1(−μt) (the naive
// exp(−λt)−exp(−μt) and 1−exp(−μt) lose ~all significant digits at small t in
// f32), and γ follows the identity of doc/tex §"Calculations in log space"
// (\secref{logspace}) — see `tkf_logs` below.  log1p/expm1 use a small-|x|
// series so those cancellations stay accurate.
//
// ⚠ This tier is NARROWER than f64 by a factor of ~8 in the exponent: f32
// overflows at e^x for x > 88.72 where f64 reaches 709.78, so the long-branch
// arm of the γ identity matters MORE here, not less.  It is implemented, and
// the f32 range is covered end to end — see `LN_F32_MAX` below.

override NPOS: u32;        // number of positions (for bounds)

const NEG_INF: f32 = -3.402823466e+38f;
const N: u32 = 13u;       // triad states
const NN: u32 = 169u;     // 13*13
const LN_2: f32 = 0.6931472;
// ln(f32::MAX) = ln(3.4028235e38).  The representability boundary of THIS
// format — a property of f32, not a fitted tolerance and not inherited from
// f64's 709.78.
const LN_F32_MAX: f32 = 88.722839;

// SMIDE indices: S=0, M=1, I=2, D=3, E=4.
// TriadStateToYZ, indexed by TriadStateIndex (SS sI MM mI MD IM iI ID Ds Dm Di Dd EE).
const YZ_Y = array<u32, 13>(0u, 0u, 1u, 1u, 1u, 2u, 2u, 2u, 3u, 3u, 3u, 3u, 4u);
const YZ_Z = array<u32, 13>(0u, 2u, 1u, 2u, 3u, 1u, 2u, 3u, 0u, 1u, 2u, 3u, 4u);

// ⚠ `d` is REDUNDANT with (lambda, mu) analytically and is supplied anyway,
// because it is NOT redundant numerically.  λ and μ each arrive already rounded
// to f32, and near κ = λ/μ → 1 the information needed to form their difference
// to f32 RELATIVE precision is gone before the shader starts: at λ = 0.2,
// μ = 0.2000002 the f32 subtraction yields 1.93715e-7 against a true 2e-7 —
// 3.1% out, because one ulp at 0.2 is 1.49e-8.  d enters the answer through
// log(μ−λ) in log(1−β), log(1−κ) and both γ arms, so that 3.1% is a 3.19e-2
// absolute error in those logs (32× this tier's 1e-3 bar).  No expression
// inside the kernel can recover it — the host computes d in f64 and rounds
// ONCE, which costs nothing and keeps d's own relative error at 1 f32 ulp.
// Struct size is 20 B, which the uniform address space rounds up to 32 B, so
// both producers write 8 floats (3 trailing pad words).
struct BuildParams {
    lambda: f32,
    mu: f32,
    r: f32,
    temp_indel: f32,
    d: f32,          // μ − λ, computed host-side in f64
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
    if (x < LN_2) {
        return log(-expm1_f(-x));   // −expm1(−x) = 1 − exp(−x), accurate for small x
    }
    return log1p_f(-exp(-x));
}

// φ(x) = eˣ − 1 − x, accurate to a few f32 ulp for EVERY x.  f32 port of
// ts/mathutil.ts `expm1MinusX` / rust/src/numerics/math.rs `exp_m1_minus_x`.
//
// Needed because the TKF91 γ numerator is a sum of two φ's whose LINEAR terms
// cancel symbolically (\secref{logspace}); evaluating it as `expm1(x) − x`
// would re-introduce exactly the cancellation the identity removes, since
// expm1(x) → x as x → 0.
//
// TWO REPRESENTATIONS OF ONE ANALYTIC FUNCTION — not a clamp, not a truncation:
//   * |x| ≥ 1: the direct difference.  |expm1(x)|/|φ(x)| ≤ 2.4 there, so the
//     subtraction costs at most ~2 ulp.
//   * |x| < 1: the Maclaurin series Σ_{n≥2} xⁿ/n!, summed until the running
//     term falls below the partial sum's own ulp.  No fixed term count and no
//     fitted constant: the series IS the function.
// The arms agree throughout the overlap, so the crossover introduces no step —
// unlike a Taylor *cliff*, which switches to an expression only O(x²)-accurate
// and so changes the ANSWER discontinuously.  (1e-8 is below one f32 ulp,
// mirroring the f64 tiers' 1e-17; 24 terms is past x²⁴/24! for every |x| < 1.)
//
// ⚠ HONEST MARGIN, measured: forcing the naive `expm1(x) − x` everywhere still
// PASSES the whole parity harness — worst cell 1.70e-6 → 3.86e-5, a 20× loss
// but far inside the 1e-3 bar.  It cannot be forced into failure within this
// tier either: breaching 1e-3 needs a ~1e4 cancellation magnification, i.e.
// λt ≲ 2e-4, and there γ is already below the −15 log floor at which an entry
// stops being a probability worth resolving.  So the series arm is here for
// STRUCTURAL parity with ts/tkf.ts and rust/src/kernels/tkf92.rs (tier
// divergence in exactly this function is what #193/#196 were) plus that 20×
// of headroom — NOT because any current cell requires it.  Do not delete it on
// the strength of a green harness; do not claim a cell proves it, either.
fn expm1mx_f(x: f32) -> f32 {
    if (abs(x) >= 1.0) { return expm1_f(x) - x; }
    var term: f32 = x * x / 2.0;
    var sum: f32 = term;
    var n: f32 = 3.0;
    for (var i: i32 = 0; i < 24; i++) {
        term = term * (x / n);
        if (term == 0.0 || abs(term) < abs(sum) * 1e-8) { break; }
        sum = sum + term;
        n = n + 1.0;
    }
    return sum;
}

// Indel-side TKF log-probs at branch length t → out[0..7] =
// kappa, logAlpha, log1mAlpha, logBeta, log1mBeta, logGamma, log1mGamma, log1mKappa.
fn tkf_logs(t: f32) -> array<f32, 8> {
    let lambda = params.lambda;
    let mu = params.mu;
    let kappa = lambda / mu;
    // Stable e1 = 1 − exp(−(μ−λ)t) and 1−α = −expm1(−μt): the f32 cancellations
    // in exp(−λt)−exp(−μt) and 1−exp(−μt) at small t are removed via expm1.
    // exp(−λt) factors out of β's numerator and denominator, leaving
    // β = λ·e1/denom_mix.  (The naive forms lose ~all significant digits at
    // small t in f32.)
    let mu_minus_lam = params.d;            // μ−λ from the host; see BuildParams
    let e1 = -expm1_f(-mu_minus_lam * t);   // 1 − exp(−(μ−λ)t)
    let denom_mix = mu_minus_lam + lambda * e1;

    let log_alpha = -mu * t;
    var log_1m_alpha: f32;
    if (mu * t == 0.0) { log_1m_alpha = NEG_INF; } else { log_1m_alpha = log1mexp_f(mu * t); }
    var log_e1: f32;
    if (e1 == 0.0) { log_e1 = NEG_INF; } else { log_e1 = log(e1); }
    let log_denom_mix = log(denom_mix);
    let log_d = log(mu_minus_lam);           // log(μ−λ); reused by the γ arms below
    let log_mu = log(mu);
    let log_beta = log(lambda) + log_e1 - log_denom_mix;
    let log_1m_beta = log_d - log_denom_mix;

    // log(1−κ), κ = λ/μ.  Written as log(μ−λ) − log μ, which is EXACTLY what
    // 1 − λ/μ is, with no subtraction of nearly-equal numbers.  ⚠ This is a
    // SECOND cancelling closed form, independent of γ and found by the κ → 1
    // parity cell: `log1p(−κ)` (what both f64 tiers compute, and what this
    // kernel computed) resolves 1−κ only to one ulp of 1, which in f32 is
    // 1.19e-7 — so at κ = 1−1e-6 it returned log(9.5367e-7) instead of
    // log(9.99999e-7), an absolute error of 4.7e-2 in log(1−κ) that lands
    // directly on the →E column of every joint row (SS→EE measured at
    // cpu −14.6040 vs gpu −14.6514).  In f64 the same expression has ~2.2e-16
    // to work with, so it is accurate at this κ and the f64 tiers are NOT
    // re-baselined by this; computing it exactly here moves f32 TOWARD them.
    // The κ ≥ 1 guard mirrors ts/tkf.ts's `kappa < 1 ? log1p(-kappa) : NINF`.
    var log_1m_kappa: f32;
    if (mu_minus_lam <= 0.0) { log_1m_kappa = NEG_INF; } else { log_1m_kappa = log_d - log_mu; }

    // γ, CANCELLATION-FREE — no branch on (μ−λ)t, no Taylor constant, no clamp.
    // The definitive statement is doc/tex §"Calculations in log space"
    // (\secref{logspace}); this is its f32 realisation, mirroring
    // ts/tkf.ts `computeTKFProbs` / rust/src/kernels/tkf92.rs
    // `compute_tkf_indel_logs` term for term.
    //
    //   γ = α·S / (denom_mix·(1−α)),   S = d·φ(λt) + λ·φ(−dt),   φ(x) = eˣ−1−x
    //
    // with d = μ−λ.  The two O(t) terms dλt and −λdt cancel SYMBOLICALLY, so
    // nothing cancels in floating point: φ ≥ 0 for every real argument and
    // d, λ > 0 here, making S a sum of two NON-NEGATIVE terms.  The retired form
    // evaluated 1 − μβ/(λ(1−α)) — a difference of two nearly-equal numbers — and
    // papered over it with a `(μ−λ)t < 1e-6` switch to a two-term Taylor series
    // accurate only to O(t²), which moved the ANSWER discontinuously across the
    // threshold.  Both halves of that are measured on this kernel: at κ → 1 with
    // λt appreciable the Taylor branch was 5.0e-2 off in log γ (50× the f32
    // tier's 1e-3), and at λt = 120 the closed form cancelled to EXACTLY 0, i.e.
    // log γ = −∞ where the truth is −25.8.  Both are cells of
    // ts/webgpu/scripts/run-triad-transfer-parity.ts.
    //
    // The `== 0.0` tests are EXACT-zero tests on computed quantities (the house
    // `if (e1 == 0.0) { NEG_INF }` idiom), not epsilon guards:
    //   * S == 0 ⟺ γ underflows to 0 ⟺ log γ = −∞.  It subsumes the retired
    //     explicit t == 0 case and is what keeps (−μt)+(−∞)−…−(−∞) from being
    //     NaN: S > 0 implies μt > 0 (S ≈ λdμt²/2 underflows well before μt
    //     does), so log_1m_alpha is finite whenever that branch is taken.
    //   * e1 == 0 ⟺ 1−γ rounds to exactly 1 ⟺ log(1−γ) = 0.
    //
    // ★ The SEPARATED `log α + log S` form is used rather than log(α·S): log α =
    // −μt is exact and unbounded below, so α never has to be REPRESENTED.  That
    // alone covers f32's α-underflow (μt > 87.3), which is why this tier does
    // NOT need f64's bounded `α·S` rewrite — in f32 the product α·S is subnormal
    // over most of the long-branch range, so forming it at all would lose the
    // answer that the separated form delivers exactly.
    //
    // ★ What DOES need an arm is `log S`: S contains e^{λt}, which overflows in
    // f32 at λt > 88.72 (f64 reaches 709.78).  Past that boundary S is
    // asymptotically d·e^{λt} to far better than f32 can resolve — the dropped
    // terms are (1+λt)·e^{−λt} ≤ 89·e^{−88.7} < 3e-37 relative, and
    // λ·φ(−dt)/(d·e^{λt}) smaller still — so `log S = log d + λt`, taken
    // DIRECTLY, with no exponential formed.  The two expressions agree to ~1e-37
    // relative throughout the overlap, so the crossover introduces no step (the
    // property that distinguishes a change of representation from a Taylor
    // cliff), and the arms together cover the whole f32 range with no documented
    // limitation.
    //
    // The predicate is a PROVEN sufficient condition for representability, not a
    // fitted constant: for λt ≥ 1, S ≤ d·e^{λt} + λ·d·t ≤ 2·d·e^{λt}, hence
    // log S ≤ log d + λt + ln 2.  It is also deliberately CONSERVATIVE — the
    // asymptotic arm is exact for every t at which it can be selected, so an
    // over-eager switch costs nothing while an under-eager one is the bug.  It
    // reads the INPUTS, so it never relies on an IEEE infinity surviving (WGSL
    // leaves an overflowed f32 an *indeterminate value*, so testing the OUTPUT
    // for inf — as the f64 tiers legitimately do — would not be portable here).
    let s_gamma = mu_minus_lam * expm1mx_f(lambda * t) + lambda * expm1mx_f(-mu_minus_lam * t);
    var log_gamma: f32;
    if (s_gamma == 0.0) {
        log_gamma = NEG_INF;
    } else if (log_d + lambda * t + LN_2 < LN_F32_MAX) {
        log_gamma = log_alpha + log(s_gamma) - log_denom_mix - log_1m_alpha;
    } else {
        log_gamma = log_alpha + (log_d + lambda * t) - log_denom_mix - log_1m_alpha;
    }
    // log(1−γ) = log μ + log e1 − log denom_mix − log(1−α) needs no φ and
    // contains no e^{λt}: every factor is bounded and well-conditioned, so it is
    // unaffected by the overflow boundary above.  It replaces the retired
    // `log1mexp(−log γ)`, which inherited γ's cancellation error.
    var log_1m_gamma: f32;
    if (log_e1 == NEG_INF) { log_1m_gamma = 0.0; } else { log_1m_gamma = log_mu + log_e1 - log_denom_mix - log_1m_alpha; }

    return array<f32, 8>(kappa, log_alpha, log_1m_alpha, log_beta, log_1m_beta, log_gamma, log_1m_gamma, log_1m_kappa);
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
fn fill_5x5(p: array<f32, 8>, joint: bool, out: ptr<function, array<f32, 25>>) {
    let log_alpha = p[1]; let log_1m_alpha = p[2];
    let log_beta = p[3]; let log_1m_beta = p[4];
    let log_gamma = p[5]; let log_1m_gamma = p[6];
    var log_kappa: f32 = 0.0;
    var log_1m_kappa: f32 = 0.0;
    if (joint) { log_kappa = log(p[0]); log_1m_kappa = p[7]; }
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
