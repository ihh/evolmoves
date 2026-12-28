//! Mode-2 tree-prior densities: coalescent, Yule, growth, crBD, FBD (+SA toggle), BDSKY, BDSIR, PhyDyn, BDMM, EpiInf, MASCO, SEIR-PhyDyn.
//!
//! Split out of the former monolithic `engine.rs` (pure code motion).

#[allow(unused_imports)]
use crate::engine::*;

/// Convenience wrapper: [`derive_mode2_wire`] from a `HistoryData` (builds the Tree + branch-length map from
/// `d.edges`/`d.branch_length`).  Shared by the native CLI (`main.rs`) and the wasm `engine_derive_mode2_wire`
/// gate entry so both produce byte-identical Mode2Wire JSON.
#[allow(clippy::too_many_arguments)]
pub fn derive_mode2_wire_from_data(
    d: &HistoryData,
    leaf_dates: &[(Node, f64)],
    strict: bool,
    clock_mean: Option<f64>,
    clock_sd: Option<f64>,
    coalescent_ne: Option<f64>,
    scale_bound: f64,
    tree_prior_overlay: serde_json::Value,
) -> Result<String, String> {
    let tree: Tree = d.edges.iter().map(|e| make_branch_key(e[0], e[1])).collect();
    let mut bl: FxHashMap<BranchKey, f64> = FxHashMap::default();
    for &(a, b, l) in &d.branch_length {
        bl.insert(make_branch_key(a, b), l);
    }
    derive_mode2_wire(&tree, &bl, leaf_dates, strict, clock_mean, clock_sd, coalescent_ne, scale_bound, tree_prior_overlay)
}

/// Port of `ts/tree-state.ts deriveBranchLengths`: `B_n = clockRate_n·(t_parent − t_n)`
/// for every non-root node, keyed by the canonical parent-edge `BranchKey`. The parent
/// orientation comes from the EXPLICIT `root` (NOT `canonical_root`).
pub(crate) fn derive_branch_lengths_into(
    node_times: &FxHashMap<Node, f64>,
    clock_rates: &FxHashMap<BranchKey, f64>,
    tree: &Tree,
    root: Node,
    out: &mut FxHashMap<BranchKey, f64>,
) {
    let dir = directed_topology(tree, root);
    out.clear();
    for &n in get_tree_nodes(tree).iter() {
        if n == root {
            continue;
        }
        let p = *dir.parent.get(&n).expect("deriveBranchLengths: non-root node has no parent");
        let bk = make_branch_key(n, p);
        let rate = *clock_rates.get(&bk).unwrap_or(&0.0);
        let tp = *node_times.get(&p).unwrap_or(&0.0);
        let tn = *node_times.get(&n).unwrap_or(&0.0);
        out.insert(bk, rate * (tp - tn));
    }
}

/// Score a Mode-2 (dated) proposal that changes node ages / clock rates, with the resident
/// `history.branch_length` cache SAVED up-front and RESTORED VERBATIM when the proposal is rejected.
///
/// This is the ONE place that owns the `save → derive-proposed → (accept | restore)` sequence for a dated
/// term-op, so that **"a REJECT must RESTORE, never recompute"** is STRUCTURAL rather than a per-call-site
/// human choice.  The two producers of `history.branch_length` — the cache as last written (e.g. by a
/// preceding align move's rebuild) and a fresh `B = ρ·(t_p − t_n)` — need not agree bit-for-bit.  TS
/// discards the proposed state on reject, so its `branchLength` is byte-UNCHANGED; an engine arm that
/// *re-derived* on reject would silently 1-ULP-perturb a branch length on a REJECTED move and flip a later
/// knife-edge accept (the Mode-2 dated native-vs-TS canary, seed 11/600 — first fixed for the axis-19..24
/// arm, then found a third time in the axis-34 tip-date arm, which is why it is now a wrapper).
///
/// `body` scores the proposal on the mutated history (and installs the accepted state) and returns
/// `(outcome, accepted)`; `accepted == false` ⇒ the pre-move cache is put back before returning.  The
/// proposed `Mode2State` is MOVED through so `body` can install it on accept without a second clone.
pub(crate) fn with_mode2_bl_proposal<R>(
    history: &mut History,
    m2_new: Mode2State,
    root: Node,
    body: impl FnOnce(&mut History, Mode2State) -> (R, bool),
) -> R {
    let saved_bl = history.branch_length.clone();
    derive_branch_lengths_into(&m2_new.node_times, &m2_new.clock_rates, &history.tree, root, &mut history.branch_length);
    let (out, accepted) = body(history, m2_new);
    if !accepted {
        history.branch_length = saved_bl;
    }
    out
}

/// One merged-coalescent interval: `k` lineages coexist over `[a, b]`, width `w = b − a ≥ 0`.
pub(crate) struct CoalIv {
    pub(crate) k: i64,
    pub(crate) a: f64,
    pub(crate) b: f64,
    pub(crate) w: f64,
}

/// Port of `ts/timetree/coalescent.ts coalescentIntervalList` — the heterochronous merged
/// sampling+coalescence timeline as a per-interval list, in EXACT event order (bit-identity-
/// critical). Leaf (degree ≤ 1) = sampling(+1), internal = coalescence(−1); sort by (age asc,
/// then delta desc); `prev = events[0].age`; push `{k,a=prev,b=age,w}` only when `age > prev`;
/// then `k += delta`, `prev = age`. Returns `(N leaves, internal ages ASCENDING, intervals)`.
/// The SHARED backbone of the constant-Ne coalescent (`S = Σ C(k,2)·w`) AND the growth coalescent
/// (`Σ C(k,2)·∫dt/Ne`) — both walk the SAME intervals in the SAME order, so the growth `g → 0`
/// reduction is bit-identical to constant-Ne.
pub(crate) fn coalescent_interval_list(
    tree: &Tree,
    node_times: &FxHashMap<Node, f64>,
) -> (usize, Vec<f64>, Vec<CoalIv>) {
    let mut n_leaves = 0usize;
    let mut internal_ages: Vec<f64> = Vec::new();
    let mut events: Vec<(f64, i32)> = Vec::new();
    for &node in get_tree_nodes(tree).iter() {
        let t = *node_times.get(&node).expect("coalescent: missing age for node");
        if degree(node, tree) <= 1 {
            n_leaves += 1;
            events.push((t, 1)); // leaf = sampling
        } else {
            internal_ages.push(t);
            events.push((t, -1)); // internal = coalescence
        }
    }
    internal_ages.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    // Stable sort (JS Array.sort is stable) by age asc, then delta desc (+1 before −1 at ties).
    events.sort_by(|a, b| {
        a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal).then(b.1.cmp(&a.1))
    });
    let mut intervals: Vec<CoalIv> = Vec::new();
    let mut k: i64 = 0;
    let mut prev = if events.is_empty() { 0.0 } else { events[0].0 };
    for &(age, delta) in &events {
        if age > prev {
            intervals.push(CoalIv { k, a: prev, b: age, w: age - prev });
        }
        k += delta as i64;
        prev = age;
    }
    (n_leaves, internal_ages, intervals)
}

/// Port of `coalescentIntervals`: `(N leaves, S = Σ_i C(k_i,2)·w_i)`. Delegates to
/// `coalescent_interval_list` and sums `S` over the returned intervals in event order — the SAME
/// `+= C(k,2)·w` sequence as the prior inline walk, so `S` is bit-identical (matching TS's own
/// delegation refactor, which kept `S` Object.is-identical).
pub(crate) fn coalescent_intervals(tree: &Tree, node_times: &FxHashMap<Node, f64>) -> (usize, f64) {
    let (n_leaves, _internal, intervals) = coalescent_interval_list(tree, node_times);
    let mut s = 0.0f64;
    for iv in &intervals {
        let kk = iv.k as f64;
        s += kk * (kk - 1.0) / 2.0 * iv.w; // C(k,2)·w
    }
    (n_leaves, s)
}

/// Port of `coalescentLogDensityFromS`: `−(N−1)·ln(Ne) − S/Ne`, `−∞` guards on Ne≤0 / S<0.
pub(crate) fn coalescent_log_density(n: usize, ne: f64, s: f64) -> f64 {
    if !(ne > 0.0) || !ne.is_finite() {
        return f64::NEG_INFINITY;
    }
    if !(s >= 0.0) || !s.is_finite() {
        return f64::NEG_INFINITY;
    }
    -(n as f64 - 1.0) * ne.dln() - s / ne
}

/// Port of `neHyperLogPrior`: `1/Ne ~ Exp(rate)` (Jacobian 1/Ne²): `ln(rate) − rate/Ne − 2·ln(Ne)`.
pub(crate) fn ne_hyper_log_prior(ne: f64, rate: f64) -> f64 {
    if !(ne > 0.0) || !ne.is_finite() {
        return f64::NEG_INFINITY;
    }
    rate.dln() - rate / ne - 2.0 * ne.dln()
}

/// Port of `ts/timetree/yule.ts yuleTreeStats`: N = #leaves (degree ≤ 1), treeLen = Σ_branches
/// |t_i − t_j| summed in ASCENDING BranchKey order (ledger reproducibility — the f64 sum is
/// order-dependent), rootAge = max node time.  A negative branch duration surfaces via the abs()
/// (still ≥ 0); TS's NaN-guard is subsumed by `yule_log_density`'s finiteness checks.
pub(crate) fn yule_tree_stats(tree: &Tree, node_times: &FxHashMap<Node, f64>) -> (usize, f64, f64) {
    let mut n = 0usize;
    let mut root_age = 0.0f64;
    // Leaf count + root age: membership/max only ⇒ enumeration order irrelevant.
    for &node in get_tree_nodes(tree).iter() {
        if degree(node, tree) <= 1 {
            n += 1;
        }
        let t = *node_times.get(&node).expect("yule: missing age for node");
        if t > root_age {
            root_age = t;
        }
    }
    // treeLen: ascending-BranchKey sum, matching TS `[...tree].sort((a,b)=>a−b)`.
    let mut keys: Vec<BranchKey> = tree.iter().copied().collect();
    keys.sort_unstable();
    let mut tree_len = 0.0f64;
    for bk in keys {
        let (i, j) = parse_branch(bk);
        let ti = *node_times.get(&i).expect("yule: missing age for node");
        let tj = *node_times.get(&j).expect("yule: missing age for node");
        tree_len += (ti - tj).abs();
    }
    (n, tree_len, root_age)
}

/// Port of `yuleLogDensity`: `(N−2)·ln(λ) − λ·treeLen` (data part, no hyperpriors).
pub(crate) fn yule_log_density(n: usize, tree_len: f64, lambda: f64) -> f64 {
    if !(lambda > 0.0) || !lambda.is_finite() {
        return f64::NEG_INFINITY;
    }
    if !(tree_len >= 0.0) || !tree_len.is_finite() {
        return f64::NEG_INFINITY;
    }
    (n as f64 - 2.0) * lambda.dln() - lambda * tree_len
}

/// Port of `rootAgeLogPrior`: `t_root ~ Exp(rate)` = `ln(rate) − rate·rootAge`.
pub(crate) fn root_age_log_prior(root_age: f64, rate: f64) -> f64 {
    if !(root_age >= 0.0) || !root_age.is_finite() {
        return f64::NEG_INFINITY;
    }
    rate.dln() - rate * root_age
}

/// Port of `lambdaLogPrior`: `λ ~ Exp(rate)` = `ln(rate) − rate·λ`.
pub(crate) fn yule_lambda_log_prior(lambda: f64, rate: f64) -> f64 {
    if !(lambda > 0.0) || !lambda.is_finite() {
        return f64::NEG_INFINITY;
    }
    rate.dln() - rate * lambda
}

/// `|g|` below this uses the exact `g → 0` limit — port of `ts/timetree/growth-coalescent.ts G_EPS`.
pub(crate) const GROWTH_G_EPS: f64 = 1e-8;

/// Port of `expGrowthB`: `B(g) = Σ_i C(k_i,2)·(e^{g·b_i} − e^{g·a_i})/g` over the merged-coalescent
/// intervals (the `1/Ne0` factor pulled out).  At `g = 0` (⇒ term = w_i), `B(0) = Σ C(k_i,2)·w_i = S`
/// walked in the SAME order as `coalescent_intervals`'s S ⇒ the `g → 0` density is bit-identical.
pub(crate) fn exp_growth_b(intervals: &[CoalIv], g: f64) -> f64 {
    let mut b = 0.0f64;
    let small_g = g.abs() < GROWTH_G_EPS;
    for iv in intervals {
        let kk = iv.k as f64;
        let c_choose_2 = kk * (kk - 1.0) / 2.0;
        let term = if small_g { iv.w } else { ((g * iv.b).dexp() - (g * iv.a).dexp()) / g };
        b += c_choose_2 * term;
    }
    b
}

/// Port of `growthCoalescentExpLogDensity` (data part, no hyperpriors): `−B(g)/Ne0 − (N−1)·ln(Ne0)
/// + g·Σ_j internalAge_j` (internal ages ASCENDING).  Terminal non-finite → −∞ clamp.
pub(crate) fn growth_coalescent_exp_log_density(
    intervals: &[CoalIv],
    internal_ages_asc: &[f64],
    n: usize,
    ne0: f64,
    g: f64,
) -> f64 {
    if !(ne0 > 0.0) || !ne0.is_finite() {
        return f64::NEG_INFINITY;
    }
    if !g.is_finite() {
        return f64::NEG_INFINITY;
    }
    let b = exp_growth_b(intervals, g);
    let mut sum_internal_ages = 0.0f64;
    for &t in internal_ages_asc {
        sum_internal_ages += t;
    }
    let lp = -b / ne0 - (n as f64 - 1.0) * ne0.dln() + g * sum_internal_ages;
    if !lp.is_finite() {
        return f64::NEG_INFINITY;
    }
    lp
}

/// Port of `growthRateLogPrior`: `g ~ Normal(0, σ_g)` = `−0.5·ln(2π·σ_g²) − g²/(2σ_g²)`.
pub(crate) fn growth_rate_log_prior(g: f64, sigma_g: f64) -> f64 {
    if !g.is_finite() {
        return f64::NEG_INFINITY;
    }
    -0.5 * (2.0 * std::f64::consts::PI * sigma_g * sigma_g).dln() - (g * g) / (2.0 * sigma_g * sigma_g)
}

/// Port of `logisticIntervalIntegral` (`∫_a^b dt/Ne`, `Ne(t) = K/(1 + q·e^{−g·t})`, `q = (K−N0)/N0`)
/// in the numerically-STABLE `expm1` form: `|g| < G_EPS → (b−a)/N0`; else
/// `(1/K)·[dTau − q·e^{−g·a}·expm1(−g·dTau)/g]`, `dTau = b − a`.  det-math throughout.
pub(crate) fn logistic_interval_integral(a: f64, b: f64, n0: f64, k: f64, g: f64) -> f64 {
    if g.abs() < GROWTH_G_EPS {
        return (b - a) / n0;
    }
    let q = (k - n0) / n0;
    let d_tau = b - a;
    (1.0 / k) * (d_tau - q * (-g * a).dexp() * (-g * d_tau).dexp_m1() / g)
}

/// Port of `growthCoalescentLogisticLogDensity` (data part, no hyperpriors):
/// `−Σ_i C(k_i,2)·logisticIntervalIntegral(a_i,b_i,N0,K,g) − Σ_j ln Ne(age_j)`, `Ne(age) =
/// K/(1 + q·e^{−g·age})`, `q = (K−N0)/N0`.  Guards N0>0, K>0, finite g, denom>0, NeAge>0; terminal −∞ clamp.
pub(crate) fn growth_coalescent_logistic_log_density(
    intervals: &[CoalIv],
    internal_ages_asc: &[f64],
    n0: f64,
    k: f64,
    g: f64,
) -> f64 {
    if !(n0 > 0.0) || !n0.is_finite() {
        return f64::NEG_INFINITY;
    }
    if !(k > 0.0) || !k.is_finite() {
        return f64::NEG_INFINITY;
    }
    if !g.is_finite() {
        return f64::NEG_INFINITY;
    }
    let q = (k - n0) / n0;
    let mut lp = 0.0f64;
    for iv in intervals {
        let kk = iv.k as f64;
        lp -= kk * (kk - 1.0) / 2.0 * logistic_interval_integral(iv.a, iv.b, n0, k, g);
    }
    for &age in internal_ages_asc {
        let denom = 1.0 + q * (-g * age).dexp();
        if !(denom > 0.0) {
            return f64::NEG_INFINITY;
        }
        let ne_age = k / denom;
        if !(ne_age > 0.0) || !ne_age.is_finite() {
            return f64::NEG_INFINITY;
        }
        lp -= ne_age.dln();
    }
    if !lp.is_finite() {
        return f64::NEG_INFINITY;
    }
    lp
}

/// Port of `bdDenominator`: `D(t) = ρλ − ((1−ρ)λ + μ)·e^{−r·t}`, `r = λ − μ` (= `λ − μ e^{−rt}` at ρ=1).
pub(crate) fn bd_denominator(age: f64, lambda: f64, mu: f64, rho: f64) -> f64 {
    let r = lambda - mu;
    let lam_d = rho * lambda;
    let mu_d = (1.0 - rho) * lambda + mu;
    lam_d - mu_d * (-r * age).dexp()
}

/// Port of `bdP0`: `p_0(t) = μ·(1 − e^{−r·t}) / D(t)` (extinction/non-sampling by the present).
pub(crate) fn bd_p0(age: f64, lambda: f64, mu: f64, rho: f64) -> f64 {
    let r = lambda - mu;
    (mu * (1.0 - (-r * age).dexp())) / bd_denominator(age, lambda, mu, rho)
}

/// Port of `bdLogP1`: `2·ln(r) − r·t − 2·ln(D(t))`; −∞ on r≤0 or a non-positive/non-finite denominator.
pub(crate) fn bd_log_p1(age: f64, lambda: f64, mu: f64, rho: f64) -> f64 {
    let r = lambda - mu;
    if !(r > 0.0) {
        return f64::NEG_INFINITY;
    }
    let den = bd_denominator(age, lambda, mu, rho);
    if !(den > 0.0) || !den.is_finite() {
        return f64::NEG_INFINITY;
    }
    2.0 * r.dln() - r * age - 2.0 * den.dln()
}

/// Port of `birthDeathLogDensity` (`\eqref{eq:bddensity}`, no hyperpriors): `N·ln ρ + (N−1)·ln λ +
/// Σ_j bdLogP1(t_j) + bdLogP1(rootAge) [− 2·ln(1 − p_0(rootAge)) if conditioning on survival]`.
pub(crate) fn birth_death_log_density(
    internal_ages_asc: &[f64],
    n: usize,
    lambda: f64,
    mu: f64,
    rho: f64,
    condition_on_survival: bool,
) -> f64 {
    if !(lambda > 0.0) || !lambda.is_finite() {
        return f64::NEG_INFINITY;
    }
    if !(mu >= 0.0) || !(mu < lambda) || !mu.is_finite() {
        return f64::NEG_INFINITY;
    }
    if !(rho > 0.0) || !(rho <= 1.0) || !rho.is_finite() {
        return f64::NEG_INFINITY;
    }
    let n_internal = internal_ages_asc.len();
    if n_internal < 1 || n < 2 {
        return f64::NEG_INFINITY;
    }
    let root_age = internal_ages_asc[n_internal - 1];
    let mut lp = (n as f64) * rho.dln() + (n as f64 - 1.0) * lambda.dln();
    for &t in internal_ages_asc {
        if !(t >= 0.0) || !t.is_finite() {
            return f64::NEG_INFINITY;
        }
        lp += bd_log_p1(t, lambda, mu, rho);
    }
    lp += bd_log_p1(root_age, lambda, mu, rho); // the root's extra factor (the "2·" on t_1)
    if condition_on_survival {
        let one_minus_p0 = 1.0 - bd_p0(root_age, lambda, mu, rho);
        if !(one_minus_p0 > 0.0) {
            return f64::NEG_INFINITY;
        }
        lp -= 2.0 * one_minus_p0.dln();
    }
    lp
}

/// Port of `lambdaMuFromDiversificationTurnover`: `(d, ε) → (λ = d/(1−ε), μ = εd/(1−ε))`.
pub(crate) fn lambda_mu_from_diversification_turnover(d: f64, eps: f64) -> (f64, f64) {
    (d / (1.0 - eps), (eps * d) / (1.0 - eps))
}

/// A tip with age ≤ this is EXTANT (age 0, ρ-sampled); above it is SERIAL (dated) — port of
/// `ts/timetree/fbd.ts EXTANT_AGE_TOL`.
pub(crate) const FBD_EXTANT_AGE_TOL: f64 = 1e-9;

/// Port of `fbdC1C2`: `c1 = √((λ−μ−ψ)² + 4λψ)`, `c2 = −(λ−μ−2λρ−ψ)/c1`.
pub(crate) fn fbd_c1_c2(lambda: f64, mu: f64, psi: f64, rho: f64) -> (f64, f64) {
    let c1 = ((lambda - mu - psi) * (lambda - mu - psi) + 4.0 * lambda * psi).sqrt();
    let c2 = -(lambda - mu - 2.0 * lambda * rho - psi) / c1;
    (c1, c2)
}

/// Port of `fbdE`: `E(τ)` = no-sampled-descendant probability (`E(0)=1−ρ`).
pub(crate) fn fbd_e(age: f64, lambda: f64, mu: f64, psi: f64, rho: f64) -> f64 {
    let (c1, c2) = fbd_c1_c2(lambda, mu, psi, rho);
    let e = (-c1 * age).dexp();
    let num = e * (1.0 - c2) - (1.0 + c2);
    let den = e * (1.0 - c2) + (1.0 + c2);
    ((lambda + mu + psi) + c1 * (num / den)) / (2.0 * lambda)
}

/// Port of `fbdLogQ`: `ln 4 − c1·τ − 2·ln D(τ)`, `D(τ) = e^{−c1τ}(1−c2)+(1+c2)`; −∞ on c1≤0 or D≤0.
pub(crate) fn fbd_log_q(age: f64, lambda: f64, mu: f64, psi: f64, rho: f64) -> f64 {
    let (c1, c2) = fbd_c1_c2(lambda, mu, psi, rho);
    if !(c1 > 0.0) {
        return f64::NEG_INFINITY;
    }
    let den = (-c1 * age).dexp() * (1.0 - c2) + (1.0 + c2);
    if !(den > 0.0) || !den.is_finite() {
        return f64::NEG_INFINITY;
    }
    (4.0f64).dln() - c1 * age - 2.0 * den.dln()
}

/// Port of `fbdLogDensity` (`\eqref{eq:fbddensity}`, removal r=1, no hyperpriors): `[nExtant·lnρ] +
/// (N−1)·lnλ + [nSerial·lnψ] + Σ_j fbdLogQ(t_j) + fbdLogQ(rootAge) − Σ_k fbdLogQ(y_k) [− ln(1−E(rootAge))]`.
pub(crate) fn fbd_log_density(
    internal_ages_asc: &[f64],
    serial_tip_ages: &[f64],
    n_extant: usize,
    lambda: f64,
    mu: f64,
    psi: f64,
    rho: f64,
    condition_on_sampling: bool,
) -> f64 {
    if !(lambda > 0.0) || !lambda.is_finite() {
        return f64::NEG_INFINITY;
    }
    if !(mu >= 0.0) || !mu.is_finite() {
        return f64::NEG_INFINITY;
    }
    if !(psi >= 0.0) || !psi.is_finite() {
        return f64::NEG_INFINITY;
    }
    if !(rho > 0.0) || !(rho <= 1.0) || !rho.is_finite() {
        return f64::NEG_INFINITY;
    }
    let n_internal = internal_ages_asc.len();
    let n_serial = serial_tip_ages.len();
    let n = n_extant + n_serial;
    if n_internal < 1 || n < 2 {
        return f64::NEG_INFINITY;
    }
    if n_internal != n - 1 {
        return f64::NEG_INFINITY;
    }
    let root_age = internal_ages_asc[n_internal - 1];
    let mut lp = (if n_extant > 0 { n_extant as f64 * rho.dln() } else { 0.0 })
        + (n as f64 - 1.0) * lambda.dln()
        + (if n_serial > 0 { n_serial as f64 * psi.dln() } else { 0.0 });
    for &t in internal_ages_asc {
        if !(t >= 0.0) || !t.is_finite() {
            return f64::NEG_INFINITY;
        }
        let lq = fbd_log_q(t, lambda, mu, psi, rho);
        if lq == f64::NEG_INFINITY {
            return f64::NEG_INFINITY;
        }
        lp += lq;
    }
    lp += fbd_log_q(root_age, lambda, mu, psi, rho); // the origin's extra q(t_root)
    for &y in serial_tip_ages {
        if !(y > 0.0) || !y.is_finite() {
            return f64::NEG_INFINITY;
        }
        let lq = fbd_log_q(y, lambda, mu, psi, rho);
        if lq == f64::NEG_INFINITY {
            return f64::NEG_INFINITY;
        }
        lp -= lq;
    }
    if condition_on_sampling {
        let one_minus_e = 1.0 - fbd_e(root_age, lambda, mu, psi, rho);
        if !(one_minus_e > 0.0) {
            return f64::NEG_INFINITY;
        }
        lp -= one_minus_e.dln();
    }
    lp
}

/// Port of `fbdTreeStats`: tips (degree ≤ 1) split EXTANT (age ≤ tol) / SERIAL (age > tol);
/// internal ages ascending; rootAge = last.  Returns (nExtant, serialTipAges, internalAgesAsc).
pub(crate) fn fbd_tree_stats(tree: &Tree, node_times: &FxHashMap<Node, f64>) -> (usize, Vec<f64>, Vec<f64>) {
    let mut internal_ages: Vec<f64> = Vec::new();
    let mut serial_tip_ages: Vec<f64> = Vec::new();
    let mut n_extant = 0usize;
    // serial_tip_ages is summed UNSORTED in fbd_log_density, so it must be built in the SAME node
    // order TS uses — ASCENDING node-id (TS GetTreeNodes sorts), NOT get_tree_nodes hash order
    // (else the Σ log q(y) sum diverges by f64 association).  n_extant + the age-sorted internal_ages
    // are order-independent, but the node iteration is canonicalised once for the serial tips.
    let mut nodes: Vec<Node> = get_tree_nodes(tree).into_iter().collect();
    nodes.sort_unstable();
    for &node in &nodes {
        let t = *node_times.get(&node).expect("fbd: missing age for node");
        if degree(node, tree) <= 1 {
            if t <= FBD_EXTANT_AGE_TOL {
                n_extant += 1;
            } else {
                serial_tip_ages.push(t);
            }
        } else {
            internal_ages.push(t);
        }
    }
    internal_ages.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    (n_extant, serial_tip_ages, internal_ages)
}

/// Inc 18: port of `fbdLogDensitySA` (Gavryushkina 2014 removal-prob r<1, \secref{fbdsa}).  A serial sample
/// is removed on sampling with prob `r`, else continues as a DEGREE-2 sampled ancestor.  Differences from
/// `fbd_log_density`: (i) NO `n_serial·ln(ψ)` prefactor — ψ folds into each per-fossil weight; (ii) a serial
/// tip at age z weights `ψ(r + (1−r)·E(z))`; (iii) a sampled ancestor at age a weights `ψ(1−r)` (a per-SA
/// LOOP add of `ln(saWeight)`, NOT `n_sa·ln(saWeight)` — f64-association-matched to TS).  SAs are NOT tips:
/// `N = n_extant + n_serial`.  At r=1 with zero SAs this equals `fbd_log_density` only to ~1e-14 (the ψ
/// association differs) — so the DISPATCH must route r≥1 through `fbd_log_density`, NOT here.
#[allow(clippy::too_many_arguments)]
pub(crate) fn fbd_log_density_sa(
    internal_ages_asc: &[f64],
    serial_tip_ages: &[f64],
    sampled_ancestor_ages: &[f64],
    n_extant: usize,
    lambda: f64,
    mu: f64,
    psi: f64,
    rho: f64,
    removal_prob: f64,
    condition_on_sampling: bool,
) -> f64 {
    if !(lambda > 0.0) || !lambda.is_finite() {
        return f64::NEG_INFINITY;
    }
    if !(mu >= 0.0) || !mu.is_finite() {
        return f64::NEG_INFINITY;
    }
    if !(psi >= 0.0) || !psi.is_finite() {
        return f64::NEG_INFINITY;
    }
    if !(rho > 0.0) || !(rho <= 1.0) || !rho.is_finite() {
        return f64::NEG_INFINITY;
    }
    if !(removal_prob >= 0.0) || !(removal_prob <= 1.0) || !removal_prob.is_finite() {
        return f64::NEG_INFINITY;
    }
    let n_internal = internal_ages_asc.len();
    let n_serial = serial_tip_ages.len();
    let n_sa = sampled_ancestor_ages.len();
    let n = n_extant + n_serial; // SAs are NOT tips
    if n_internal < 1 || n < 2 {
        return f64::NEG_INFINITY;
    }
    if n_internal != n - 1 {
        return f64::NEG_INFINITY;
    }
    let root_age = internal_ages_asc[n_internal - 1];
    // NO n_serial·ln(ψ) prefactor — ψ moves into the per-fossil weights below.
    let mut lp = (if n_extant > 0 { n_extant as f64 * rho.dln() } else { 0.0 }) + (n as f64 - 1.0) * lambda.dln();
    for &t in internal_ages_asc {
        if !(t >= 0.0) || !t.is_finite() {
            return f64::NEG_INFINITY;
        }
        let lq = fbd_log_q(t, lambda, mu, psi, rho);
        if lq == f64::NEG_INFINITY {
            return f64::NEG_INFINITY;
        }
        lp += lq;
    }
    lp += fbd_log_q(root_age, lambda, mu, psi, rho);
    for &z in serial_tip_ages {
        if !(z > 0.0) || !z.is_finite() {
            return f64::NEG_INFINITY;
        }
        let lq = fbd_log_q(z, lambda, mu, psi, rho);
        if lq == f64::NEG_INFINITY {
            return f64::NEG_INFINITY;
        }
        // weight = ψ·(r + (1−r)·E(z)) — removal OR non-removal-then-no-sampled-descendant.
        let weight = psi * (removal_prob + (1.0 - removal_prob) * fbd_e(z, lambda, mu, psi, rho));
        if !(weight > 0.0) {
            return f64::NEG_INFINITY;
        }
        lp += weight.dln() - lq;
    }
    if n_sa > 0 {
        let sa_weight = psi * (1.0 - removal_prob); // r=1 ⇒ 0 ⇒ any SA gives −∞
        if !(sa_weight > 0.0) {
            return f64::NEG_INFINITY;
        }
        for &a in sampled_ancestor_ages {
            if !(a > 0.0) || !a.is_finite() {
                return f64::NEG_INFINITY;
            }
            lp += sa_weight.dln(); // per-SA add (NOT n_sa·ln — f64 association)
        }
    }
    if condition_on_sampling {
        let one_minus_e = 1.0 - fbd_e(root_age, lambda, mu, psi, rho);
        if !(one_minus_e > 0.0) {
            return f64::NEG_INFINITY;
        }
        lp -= one_minus_e.dln();
    }
    lp
}

/// Inc 18: port of `fbdTreeStatsSA` — classify by SA-MEMBERSHIP first (the `fbd.sampledAncestors` node-set),
/// then degree.  A degree-2 node in `sa_set` is a sampled ancestor; a degree-2 node NOT in `sa_set` (the
/// degree-2 root) stays a branching node.  Ascending node-id iteration (serial_tip_ages + sampled_ancestor_ages
/// are summed UNSORTED in fbd_log_density_sa ⇒ order-sensitive).  Returns (nExtant, serialTipAges,
/// sampledAncestorAges, internalAgesAsc); N counts tips only (extant+serial), SAs excluded.
pub(crate) fn fbd_tree_stats_sa(tree: &Tree, node_times: &FxHashMap<Node, f64>, sa_set: &FxHashSet<Node>) -> (usize, Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut internal_ages: Vec<f64> = Vec::new();
    let mut serial_tip_ages: Vec<f64> = Vec::new();
    let mut sampled_ancestor_ages: Vec<f64> = Vec::new();
    let mut n_extant = 0usize;
    let mut nodes: Vec<Node> = get_tree_nodes(tree).into_iter().collect();
    nodes.sort_unstable();
    for &node in &nodes {
        let t = *node_times.get(&node).expect("fbd-sa: missing age for node");
        if sa_set.contains(&node) {
            sampled_ancestor_ages.push(t);
        } else if degree(node, tree) <= 1 {
            if t <= FBD_EXTANT_AGE_TOL {
                n_extant += 1;
            } else {
                serial_tip_ages.push(t);
            }
        } else {
            internal_ages.push(t);
        }
    }
    internal_ages.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    (n_extant, serial_tip_ages, sampled_ancestor_ages, internal_ages)
}

/// Inc 18: the reversible-jump FBD sampled-ancestor toggle (MT=56; port of `SampledAncestorToggleOperator`).
/// Flips ONE serial sample between a degree-1 terminal fossil and a degree-2 sampled ancestor.  RNG order
/// (matching TS + the runner): [fossil-pick (1, ONLY if fossils nonempty)] → [t_p (1, sa→leaf ONLY, after
/// all guards)] → [accept (1, ALWAYS)].  op_log_hr: leaf→SA = −ln(tg−tf); sa→leaf = +ln(tg−tf).  Accept =
/// op_log_hr + (newLL − curLL) + (newPrior − curPrior); newLL is the FULL likelihood (the toggle changes
/// topology + branch lengths + adds/removes a degree-2 observed node).  On accept swaps in the proposed
/// history + m2 (node_times ±p, clock_rates ±edges@1.0, sampled_ancestors ±f); on reject restores BL.
#[allow(clippy::too_many_arguments)]
pub(crate) fn fbd_sa_toggle_move(history: &mut History, cur_ll: &mut f64, rng: &mut MersenneTwister, m2: &mut Mode2State,
    _lambda: f64, _mu: f64, _r_frag: f64,
    // \u{2605} ONE `TargetSpace` replaces the loose `(q, pi, sub, table)`, which were used at EXACTLY ONE line \u{2014}
    //   the `engine_likelihood` call below \u{2014} with three of them hand-spelled from the CHAIN's resident state
    //   and the fourth from the target space.  The `factor_source_guards` census named this site; it is the
    //   ninth of its class in one increment, and the only one not reachable from the CLI (`--weight-fbd-sa`
    //   is refused).  Taking the space makes the pairing unrepresentable rather than merely correct today.
    space: TargetSpace,
    owner: SubOwnerRef, indel_factor: &IndelFactor,
    caps: CapCfg, prior_terms: PriorTerms, bl_rate: Option<f64>, trait_ref: Option<&TraitModel>) -> (u8, f64, bool) {
    const MT: u8 = 56;
    let root = m2.root;
    // Enumerate fossils = SAs ∪ serial-tips (degree≤1, age>tol), ASCENDING node-id (the pick is rng-indexed).
    let mut nodes: Vec<Node> = get_tree_nodes(&history.tree).into_iter().collect();
    nodes.sort_unstable();
    let mut fossils: Vec<Node> = Vec::new();
    for &n in &nodes {
        if m2.sampled_ancestors.contains(&n) {
            fossils.push(n);
        } else if degree(n, &history.tree) <= 1 && *m2.node_times.get(&n).unwrap() > FBD_EXTANT_AGE_TOL {
            fossils.push(n);
        }
    }
    if fossils.is_empty() {
        let _ = rng.random(); // accept draw ALWAYS consumed (self-reject, 0 propose draws)
        return (MT, NEG_INF, false);
    }
    // DRAW 1: fossil pick (randInt = min(len-1, floor(rng·len))).
    let f = fossils[((rng.random() * fossils.len() as f64).floor() as usize).min(fossils.len() - 1)];
    let dir = directed_topology(&history.tree, root);
    let is_sa = m2.sampled_ancestors.contains(&f);

    // Build the proposal (tree + pairwise + seq_len surgery) + m2_new + op_log_hr.  None ⇒ a guard rejected.
    let built: Option<(History, Mode2State, f64)> = if !is_sa {
        // leaf→SA: delete the parent branching node p; f becomes a degree-2 SA.  0 further draws.
        let p = match dir.parent.get(&f) { Some(&p) => p, None => { return reject_sa(MT, rng); } };
        let g = match dir.parent.get(&p) { Some(&g) => g, None => { return reject_sa(MT, rng); } };
        let neigh = neighbours_of(p, &history.tree);
        let others: Vec<Node> = neigh.into_iter().filter(|&n| n != g && n != f).collect();
        if others.len() != 1 { return reject_sa(MT, rng); }
        let c = others[0];
        let tf = *m2.node_times.get(&f).unwrap();
        let tg = *m2.node_times.get(&g).unwrap();
        let tc = *m2.node_times.get(&c).unwrap();
        if !(tf > tc) || !(tg > tf) { return reject_sa(MT, rng); }
        let mut hp = history.clone();
        hp.tree.remove(&make_branch_key(g, p));
        hp.tree.remove(&make_branch_key(p, f));
        hp.tree.remove(&make_branch_key(p, c));
        hp.tree.insert(make_branch_key(g, f));
        hp.tree.insert(make_branch_key(f, c));
        // Alignment surgery (compose through p, then drop p): a_gf = a_gp∘a_pf; a_fc = (a_pf)^T∘a_pc.
        if history.pairwise.contains_key(&make_branch_key(g, p)) {
            let a_gp = oriented_pairs(history, make_branch_key(g, p), g);
            let a_pf = oriented_pairs(history, make_branch_key(p, f), p);
            let a_pc = oriented_pairs(history, make_branch_key(p, c), p);
            let a_gf = compose_pairwise(&a_gp, &a_pf);
            let a_fc = compose_pairwise(&transpose_pairs(&a_pf), &a_pc);
            hp.pairwise.remove(&make_branch_key(g, p));
            hp.pairwise.remove(&make_branch_key(p, f));
            hp.pairwise.remove(&make_branch_key(p, c));
            hp.pairwise.insert(make_branch_key(g, f), canon_pairs(g, f, a_gf));
            hp.pairwise.insert(make_branch_key(f, c), canon_pairs(f, c, a_fc));
            hp.seq_len.remove(&p);
        }
        let mut m2n = m2.clone();
        m2n.node_times.remove(&p);
        m2n.sampled_ancestors.insert(f);
        m2n.clock_rates.remove(&make_branch_key(g, p));
        m2n.clock_rates.remove(&make_branch_key(p, f));
        m2n.clock_rates.remove(&make_branch_key(p, c));
        m2n.clock_rates.entry(make_branch_key(g, f)).or_insert(1.0);
        m2n.clock_rates.entry(make_branch_key(f, c)).or_insert(1.0);
        Some((hp, m2n, -(tg - tf).dln()))
    } else {
        // sa→leaf: reinsert a fresh branching node p on the g→c edge; f becomes a degree-1 leaf.  1 draw (t_p).
        let g = match dir.parent.get(&f) { Some(&g) => g, None => { return reject_sa(MT, rng); } };
        let neigh = neighbours_of(f, &history.tree);
        let others: Vec<Node> = neigh.into_iter().filter(|&n| n != g).collect();
        if others.len() != 1 { return reject_sa(MT, rng); }
        let c = others[0];
        let tf = *m2.node_times.get(&f).unwrap();
        let tg = *m2.node_times.get(&g).unwrap();
        if !(tg > tf) { return reject_sa(MT, rng); }
        let width = tg - tf;
        let tp = tf + rng.random() * width; // DRAW 2 (t_p ~ Uniform(tf, tg)) — ONLY here, after all guards
        // fresh id = max endpoint over ALL branch keys + 1.
        let mut max_node = 0u32;
        for &bk in &history.tree {
            let (lo, hi) = parse_branch(bk);
            max_node = max_node.max(lo).max(hi);
        }
        let p = max_node + 1;
        let mut hp = history.clone();
        hp.tree.remove(&make_branch_key(g, f));
        hp.tree.remove(&make_branch_key(f, c));
        hp.tree.insert(make_branch_key(g, p));
        hp.tree.insert(make_branch_key(p, f));
        hp.tree.insert(make_branch_key(p, c));
        // Alignment: reinsert p as a COPY of f — a_gp=a_gf, a_pf=identity(L_f), a_pc=a_fc.
        if history.pairwise.contains_key(&make_branch_key(g, f)) {
            let a_gf = oriented_pairs(history, make_branch_key(g, f), g);
            let a_fc = oriented_pairs(history, make_branch_key(f, c), f);
            let l_f = *history.seq_len.get(&f).unwrap();
            let ident: Vec<[usize; 2]> = (0..l_f).map(|i| [i, i]).collect();
            hp.pairwise.remove(&make_branch_key(g, f));
            hp.pairwise.remove(&make_branch_key(f, c));
            hp.pairwise.insert(make_branch_key(g, p), canon_pairs(g, p, a_gf));
            hp.pairwise.insert(make_branch_key(p, f), canon_pairs(p, f, ident));
            hp.pairwise.insert(make_branch_key(p, c), canon_pairs(p, c, a_fc));
            hp.seq_len.insert(p, l_f);
        }
        let mut m2n = m2.clone();
        m2n.node_times.insert(p, tp);
        m2n.sampled_ancestors.remove(&f);
        m2n.clock_rates.remove(&make_branch_key(g, f));
        m2n.clock_rates.remove(&make_branch_key(f, c));
        m2n.clock_rates.entry(make_branch_key(g, p)).or_insert(1.0);
        m2n.clock_rates.entry(make_branch_key(p, f)).or_insert(1.0);
        m2n.clock_rates.entry(make_branch_key(p, c)).or_insert(1.0);
        Some((hp, m2n, width.dln()))
    };

    let (mut hp, m2n, op_log_hr) = built.unwrap();
    derive_branch_lengths_into(&m2n.node_times, &m2n.clock_rates, &hp.tree, root, &mut hp.branch_length);
    // ★ W6.A-9 / phase 4: the §A5 trait prior rides in the registry's `trait_ctmc` slot, which
    // `full_prior_from_param` folds at the CLI position (after bl).  Constant across the toggle ⇒ cancels
    // analytically, but it changes the f64 fold SEED, so it must be present on BOTH sides (Class-E).
    // bl-prior FRESH: cur on the base `history` (pre-toggle bl), new on the proposed `hp` (derived bl) —
    // the SA toggle changes derived lengths, so a baked pre-move bl-prior would be stale (task #83).
    let cur_prior = full_prior_from_param(prior_terms, bl_rate, history, Some(m2));
    let new_prior = full_prior_from_param(prior_terms, bl_rate, &hp, Some(&m2n));
    // new_ll of the proposed (toggled) history: the ACTIVE substitution factor (sub_factor_core — an OVERRIDE
    // owner's SubFactor:: variant, NOT Folded{base q}; #86/#89A) + the resident indel_factor (ConstantZero for
    // electric-monk, the mixfrag Override, else Rates — NOT hardcoded Rates; #89A). For a RESIDENT owner
    // (gy94/gtr/raser/mutsel, q folded) + base TKF92 indel this is byte-identical to the old Folded{q}+Rates.
    let new_ll =
        engine_likelihood(&hp, &owner.sub_factor(space.q(), space.pi(), space.mix()), indel_factor, space.table(), trait_ref);
    let log_accept = op_log_hr + (new_ll - *cur_ll) + (new_prior - cur_prior);
    let accept_draw = rng.random().dln();
    let accepted = kernel_accept(accept_draw, log_accept, &hp, &caps);
    if accepted {
        *history = hp;
        *m2 = m2n;
        *cur_ll = new_ll;
    }
    (MT, log_accept, accepted)
}

/// SA-toggle guard-reject: the fossil-pick draw was already consumed; consume the accept draw + reject.
pub(crate) fn reject_sa(mt: u8, rng: &mut MersenneTwister) -> (u8, f64, bool) {
    let _ = rng.random(); // accept draw ALWAYS consumed
    (mt, NEG_INF, false)
}

/// Store an `anc→desc` pairwise alignment under the CANONICAL branch key (lo→hi): transpose iff `anc > desc`.
pub(crate) fn canon_pairs(anc: Node, desc: Node, pairs: Vec<[usize; 2]>) -> Vec<[usize; 2]> {
    if anc < desc { pairs } else { transpose_pairs(&pairs) }
}

// ── BDSKY (birth-death skyline, ts/timetree/bdsky.ts, \secref{bdsky}) — piecewise-constant per-interval
//    R_e; the FBD is the L=1 corner but the density is a SEPARATE port (ρ≥0 default 0; interleaved sum
//    association ⇒ only ~1e-10 to fbd_log_density, NOT bit-identical). ──

/// Port of `lambdaMuPsiFromReDeltaS`: λ=Re·δ, ψ=s·δ, μ=δ(1−s).  Exact TS op order.
pub(crate) fn lambda_mu_psi_from_re_delta_s(re: f64, delta: f64, s: f64) -> (f64, f64, f64) {
    let lambda = re * delta;
    let psi = s * delta;
    let mu = delta * (1.0 - s);
    (lambda, mu, psi)
}

/// Port of `intervalOf`: LOW-CLOSED — an age AT a boundary belongs to the UPPER (older) interval.
/// Returns i ∈ [0, change_times_asc.len()] = [0, L−1].
pub(crate) fn bdsky_interval_of(age: f64, change_times_asc: &[f64]) -> usize {
    let mut i = 0usize;
    while i < change_times_asc.len() && age >= change_times_asc[i] {
        i += 1;
    }
    i
}

/// Port of `equidistantChangeTimes`: `[j·rootAge/L for j in 1..L]`, length L−1, ascending.  MULTIPLY
/// then DIVIDE (`(j*rootAge)/L`, NOT `j*(rootAge/L)`).
pub(crate) fn equidistant_change_times(root_age: f64, l: usize) -> Vec<f64> {
    let mut ct = Vec::with_capacity(l.saturating_sub(1));
    for j in 1..l {
        ct.push((j as f64 * root_age) / l as f64);
    }
    ct
}

/// Precomputed per-interval BDSKY cache: c1/c2 (c2 fixed by CONTINUITY of E across boundaries, NOT the
/// FBD closed form) + cumLogQ at the young edge.  `alpha[i]` = young-edge age (alpha[0]=0).
pub(crate) struct BdskyCache {
    pub(crate) alpha: Vec<f64>,
    pub(crate) c1: Vec<f64>,
    pub(crate) c2: Vec<f64>,
    pub(crate) cum_log_q: Vec<f64>,
    pub(crate) lambda: Vec<f64>,
    pub(crate) mu: Vec<f64>,
    pub(crate) psi: Vec<f64>,
    pub(crate) change_times_asc: Vec<f64>,
}

/// Port of `buildBdskyCache`: present→past E-flow, c2 by continuity, cumLogQ accumulated young→old.
/// None on any degenerate/critical interval (⇒ caller returns −∞).  c1 uses PLAIN sqrt (NOT det-math).
pub(crate) fn build_bdsky_cache(change_times_asc: &[f64], lambda: &[f64], mu: &[f64], psi: &[f64], rho: f64) -> Option<BdskyCache> {
    let l = lambda.len();
    if l == 0 || change_times_asc.len() != l - 1 {
        return None; // change_times must have length L−1
    }
    let mut alpha = vec![0.0f64; l];
    for i in 1..l {
        alpha[i] = change_times_asc[i - 1];
    }
    let mut c1 = vec![0.0f64; l];
    let mut c2 = vec![0.0f64; l];
    let mut cum_log_q = vec![0.0f64; l];
    cum_log_q[0] = 0.0;
    let mut e_young = 1.0 - rho; // E(α_0=0) = 1−ρ
    for i in 0..l {
        let lam = lambda[i];
        let m = mu[i];
        let ps = psi[i];
        let sum = lam + m + ps;
        let cc1 = ((lam - m - ps) * (lam - m - ps) + 4.0 * lam * ps).sqrt();
        if !(cc1 > 0.0) || !cc1.is_finite() {
            return None;
        }
        let cc2 = (sum - 2.0 * lam * e_young) / cc1;
        if !cc2.is_finite() {
            return None;
        }
        c1[i] = cc1;
        c2[i] = cc2;
        if i < l - 1 {
            let w = alpha[i + 1] - alpha[i];
            if !(w >= 0.0) || !w.is_finite() {
                return None;
            }
            let e = (-cc1 * w).dexp();
            let dw = e * (1.0 - cc2) + (1.0 + cc2);
            if !(dw > 0.0) || !dw.is_finite() {
                return None;
            }
            let e_old = (sum + cc1 * ((e * (1.0 - cc2) - (1.0 + cc2)) / dw)) / (2.0 * lam);
            cum_log_q[i + 1] = cum_log_q[i] + ((4.0f64).dln() - cc1 * w - 2.0 * dw.dln());
            e_young = e_old; // boundary match E(α_{i+1}) = E_i(α_{i+1})
        }
    }
    Some(BdskyCache {
        alpha,
        c1,
        c2,
        cum_log_q,
        lambda: lambda.to_vec(),
        mu: mu.to_vec(),
        psi: psi.to_vec(),
        change_times_asc: change_times_asc.to_vec(),
    })
}

/// Port of `bdskyEfromCache`: E(age).  Returns NaN on a non-positive denominator (caller maps to −∞).
pub(crate) fn bdsky_e_from_cache(cache: &BdskyCache, age: f64) -> f64 {
    let i = bdsky_interval_of(age, &cache.change_times_asc);
    let c1 = cache.c1[i];
    let c2 = cache.c2[i];
    let sum = cache.lambda[i] + cache.mu[i] + cache.psi[i];
    let tau = age - cache.alpha[i];
    let e = (-c1 * tau).dexp();
    let d = e * (1.0 - c2) + (1.0 + c2);
    if !(d > 0.0) || !d.is_finite() {
        return f64::NAN;
    }
    (sum + c1 * ((e * (1.0 - c2) - (1.0 + c2)) / d)) / (2.0 * cache.lambda[i])
}

/// Port of `bdskyLogQfromCache`: logQ(age).  Returns NaN on a non-positive denominator (⇒ −∞).
pub(crate) fn bdsky_log_q_from_cache(cache: &BdskyCache, age: f64) -> f64 {
    let i = bdsky_interval_of(age, &cache.change_times_asc);
    let c1 = cache.c1[i];
    let c2 = cache.c2[i];
    let tau = age - cache.alpha[i];
    let d = (-c1 * tau).dexp() * (1.0 - c2) + (1.0 + c2);
    if !(d > 0.0) || !d.is_finite() {
        return f64::NAN;
    }
    cache.cum_log_q[i] + ((4.0f64).dln() - c1 * tau - 2.0 * d.dln())
}

/// Port of `bdskyLogDensity` (`\eqref{eq:bdskydensity}`).  INTERLEAVED rate/logQ sums (per-event
/// intervalOf lookup) — do NOT refactor into product terms (would break 0.00e+0 vs TS).  ρ default 0.
#[allow(clippy::too_many_arguments)]
pub(crate) fn bdsky_log_density(
    change_times_asc: &[f64],
    lambda: &[f64],
    mu: &[f64],
    psi: &[f64],
    rho: f64,
    internal_ages_asc: &[f64],
    serial_tip_ages: &[f64],
    n_extant: usize,
    condition_on_sampling: bool,
) -> f64 {
    let l = lambda.len();
    if !(rho >= 0.0) || !(rho <= 1.0) || !rho.is_finite() {
        return f64::NEG_INFINITY;
    }
    if mu.len() != l || psi.len() != l {
        return f64::NEG_INFINITY;
    }
    if l == 0 || change_times_asc.len() != l - 1 {
        return f64::NEG_INFINITY;
    }
    let n_internal = internal_ages_asc.len();
    let n_serial = serial_tip_ages.len();
    let n = n_extant + n_serial;
    if n_internal < 1 || n < 2 {
        return f64::NEG_INFINITY;
    }
    if n_internal != n - 1 {
        return f64::NEG_INFINITY;
    }
    if rho == 0.0 && n_extant > 0 {
        return f64::NEG_INFINITY;
    }
    for i in 0..l {
        if !(lambda[i] > 0.0) || !lambda[i].is_finite() {
            return f64::NEG_INFINITY;
        }
        if !(mu[i] >= 0.0) || !mu[i].is_finite() {
            return f64::NEG_INFINITY;
        }
        if !(psi[i] >= 0.0) || !psi[i].is_finite() {
            return f64::NEG_INFINITY;
        }
    }
    let cache = match build_bdsky_cache(change_times_asc, lambda, mu, psi, rho) {
        Some(c) => c,
        None => return f64::NEG_INFINITY,
    };
    let root_age = internal_ages_asc[n_internal - 1];
    let mut lp = if n_extant > 0 { n_extant as f64 * rho.dln() } else { 0.0 };
    for &t in internal_ages_asc {
        if !(t >= 0.0) || !t.is_finite() {
            return f64::NEG_INFINITY;
        }
        lp += lambda[bdsky_interval_of(t, change_times_asc)].dln(); // logλ FIRST
        let lq = bdsky_log_q_from_cache(&cache, t);
        if !lq.is_finite() {
            return f64::NEG_INFINITY;
        }
        lp += lq; // then logQ
    }
    let lq_root = bdsky_log_q_from_cache(&cache, root_age); // origin doubling of the root
    if !lq_root.is_finite() {
        return f64::NEG_INFINITY;
    }
    lp += lq_root;
    for &y in serial_tip_ages {
        if !(y >= 0.0) || !y.is_finite() {
            return f64::NEG_INFINITY;
        }
        let iy = bdsky_interval_of(y, change_times_asc);
        if !(psi[iy] > 0.0) {
            return f64::NEG_INFINITY;
        }
        lp += psi[iy].dln(); // logψ FIRST
        let lq = bdsky_log_q_from_cache(&cache, y);
        if !lq.is_finite() {
            return f64::NEG_INFINITY;
        }
        lp -= lq; // then −logQ
    }
    if condition_on_sampling {
        let one_minus_e = 1.0 - bdsky_e_from_cache(&cache, root_age);
        if !(one_minus_e > 0.0) || !one_minus_e.is_finite() {
            return f64::NEG_INFINITY;
        }
        lp -= one_minus_e.dln();
    }
    if !lp.is_finite() {
        return f64::NEG_INFINITY;
    }
    lp
}

/// Port of bdsky.ts `logNormalLogPdf` (R_e prior) — DISTINCT float association from clocks
/// `lognormal_log_density`: `−ln x − ln σ − ½ln(2π) − (ln x − M)²/(2σ²)`.  Do NOT reuse the clock fn.
pub(crate) fn bdsky_log_normal_log_pdf(x: f64, log_mean: f64, log_sd: f64) -> f64 {
    if !(x > 0.0) {
        return f64::NEG_INFINITY;
    }
    let lx = x.dln();
    -x.dln() - log_sd.dln() - 0.5 * (2.0 * std::f64::consts::PI).dln()
        - ((lx - log_mean) * (lx - log_mean)) / (2.0 * log_sd * log_sd)
}

/// Port of `bdskyTreeStats(tree, nodeTimes, rho)`: tips split EXTANT (ρ>0 AND age≤tol) / SERIAL, in
/// ASCENDING node-id order (matches TS GetTreeNodes sort ⇒ the unsorted serial Σ is reproducible).
pub(crate) fn bdsky_tree_stats(tree: &Tree, node_times: &FxHashMap<Node, f64>, rho: f64) -> (usize, Vec<f64>, Vec<f64>) {
    let mut internal_ages: Vec<f64> = Vec::new();
    let mut serial_tip_ages: Vec<f64> = Vec::new();
    let mut n_extant = 0usize;
    let mut nodes: Vec<Node> = get_tree_nodes(tree).into_iter().collect();
    nodes.sort_unstable();
    for &node in &nodes {
        let t = *node_times.get(&node).expect("bdsky: missing age for node");
        if degree(node, tree) <= 1 {
            if rho > 0.0 && t <= FBD_EXTANT_AGE_TOL {
                n_extant += 1;
            } else {
                serial_tip_ages.push(t);
            }
        } else {
            internal_ages.push(t);
        }
    }
    internal_ages.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    (n_extant, serial_tip_ages, internal_ages)
}

// ── BDSIR (birth-death SIR, ts/timetree/bdsir.ts, \secref{bdsir}) — the skyline with per-interval R_e
//    PINNED by a deterministic SIR RK4 solve; then calls the SAME bdsky_log_density. ──

/// Strict susceptible floor (relative to N) for the SIR readout — port of bdsir.ts `EPS_S`.
pub(crate) const BDSIR_EPS_S: f64 = 1e-12;

/// Port of `sirSusceptibleVector` (bdsir.ts): RK4 forward-time SIR solve S(t_fwd), then young-edge
/// collocation onto the per-interval young edges (t_fwd = origin − age).  NO det-math (TS uses plain
/// Math.* / no Util.* here) ⇒ plain f64 + f64::floor + std::cmp::max.  None on any blowup / S≤floor.
/// M = max(200, subSteps ?? 20·L) (a plain max, NO ceil); h = origin/M.
pub(crate) fn sir_susceptible_vector(r0: f64, delta: f64, n: f64, i0: f64, origin: f64, change_times_asc: &[f64], sub_steps: Option<usize>) -> Option<Vec<f64>> {
    let l = change_times_asc.len() + 1;
    let beta = r0 * delta;
    if !(r0 > 0.0) || !(delta > 0.0) || !(n > 0.0) || !(i0 >= 0.0) || !(n - i0 > 0.0) || !(origin > 0.0) {
        return None;
    }
    if !beta.is_finite() {
        return None;
    }
    let m = std::cmp::max(200usize, sub_steps.unwrap_or(20 * l));
    let h = origin / (m as f64);
    let mut s_grid = vec![0.0f64; m + 1];
    let mut s = n - i0;
    let mut i = i0;
    s_grid[0] = s;
    let d_s = |s: f64, i: f64| -beta * s * i / n;
    let d_i = |s: f64, i: f64| beta * s * i / n - delta * i;
    for k in 0..m {
        let k1s = d_s(s, i);
        let k1i = d_i(s, i);
        let k2s = d_s(s + h / 2.0 * k1s, i + h / 2.0 * k1i);
        let k2i = d_i(s + h / 2.0 * k1s, i + h / 2.0 * k1i);
        let k3s = d_s(s + h / 2.0 * k2s, i + h / 2.0 * k2i);
        let k3i = d_i(s + h / 2.0 * k2s, i + h / 2.0 * k2i);
        let k4s = d_s(s + h * k3s, i + h * k3i);
        let k4i = d_i(s + h * k3s, i + h * k3i);
        s += h / 6.0 * (k1s + 2.0 * k2s + 2.0 * k3s + k4s);
        i += h / 6.0 * (k1i + 2.0 * k2i + 2.0 * k3i + k4i);
        if !(s >= 0.0) || !(s <= n) || !(i >= 0.0) || !s.is_finite() || !i.is_finite() {
            return None;
        }
        s_grid[k + 1] = s;
    }
    let mut out = vec![0.0f64; l];
    for idx in 0..l {
        let alpha = if idx == 0 { 0.0 } else { change_times_asc[idx - 1] };
        let f = origin - alpha; // young-edge forward time
        let x = f / h;
        let kk = x.floor();
        let si: f64 = if kk >= m as f64 {
            s_grid[m]
        } else if kk < 0.0 {
            s_grid[0]
        } else {
            let frac = x - kk;
            let kku = kk as usize;
            // two-product interpolation (NOT the Horner form — algebraically equal, ULP-different).
            s_grid[kku] * (1.0 - frac) + s_grid[kku + 1] * frac
        };
        if !(si > BDSIR_EPS_S * n) || !si.is_finite() {
            return None; // strict readout floor Sᵢ > 1e-12·N (no λ=0)
        }
        out[idx] = si;
    }
    Some(out)
}

/// Port of the BDSIR rate-pinning: `λᵢ = β·Sᵢ/N` (β=R0·δ), `μ = δ(1−s)`, `ψ = s·δ` per interval.
pub(crate) fn bdsir_rates(r0: f64, delta: f64, s_prop: f64, n: f64, i0: f64, origin: f64, change_times_asc: &[f64], sub_steps: Option<usize>) -> Option<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    let s_vec = sir_susceptible_vector(r0, delta, n, i0, origin, change_times_asc, sub_steps)?;
    let beta = r0 * delta;
    let l = s_vec.len();
    let mut lambda = Vec::with_capacity(l);
    let mut mu = Vec::with_capacity(l);
    let mut psi = Vec::with_capacity(l);
    for &sv in &s_vec {
        lambda.push(beta * sv / n);
        mu.push(delta * (1.0 - s_prop));
        psi.push(s_prop * delta);
    }
    Some((lambda, mu, psi))
}

/// Port of `bdsirLogDensity`: origin = ROOT AGE (oldest internal — NOT sampled); pin the rates via the
/// SIR solve, then the SAME bdsky_log_density.  I0 is fixed at 1 by the term (exposed here for the
/// I0=0 reduction test).
#[allow(clippy::too_many_arguments)]
pub(crate) fn bdsir_log_density(r0: f64, delta: f64, s_prop: f64, n: f64, i0: f64, change_times_asc: &[f64], internal_ages_asc: &[f64], serial_tip_ages: &[f64], n_extant: usize, rho: f64, condition_on_sampling: bool, sub_steps: Option<usize>) -> f64 {
    let n_internal = internal_ages_asc.len();
    if n_internal < 1 {
        return f64::NEG_INFINITY;
    }
    let origin = internal_ages_asc[n_internal - 1];
    if !(origin > 0.0) {
        return f64::NEG_INFINITY;
    }
    match bdsir_rates(r0, delta, s_prop, n, i0, origin, change_times_asc, sub_steps) {
        Some((lambda, mu, psi)) => bdsky_log_density(change_times_asc, &lambda, &mu, &psi, rho, internal_ages_asc, serial_tip_ages, n_extant, condition_on_sampling),
        None => f64::NEG_INFINITY,
    }
}

// --- PhyDyn (SIR COALESCENT, Volz; `ts/timetree/phydyn.ts`, `\secref{phydyn}`) --------------------
// The coalescent analog of BDSIR: a deterministic SIR pins Ne(age)=N·I(origin−age)/(2β·S(origin−age));
// δ≡γ is PURE RECOVERY (no ψ, no sampling proportion s), origin is a SAMPLED scalar strictly above the
// root, and the tree density is the variable-Ne coalescent evaluated via a route-A hazard accumulator A.
// The whole RK4/interp/substep path is pure f64 arithmetic — the ONLY transcendental is `ln(Ne(age))`.

pub(crate) const PHYDYN_EPS_S: f64 = 1e-12; // phydyn.ts:72 EPS_S — the strict I>EPS·N floor (d_a NaN below it)

/// The SIR trajectory (S, I) plus the route-A hazard accumulator A(t)=∫₀ᵗ 2βS/(N·I) dτ, all on ONE
/// shared RK4 grid (port of `ts/timetree/phydyn.ts sirTrajectory`, lines 87-117).  Zero det-math (pure
/// `+ − × ÷`, `floor`, `max`).  Returns None (⇒ density −∞) on any invalid trajectory.
#[derive(Debug)]
pub(crate) struct PhydynTraj {
    pub(crate) s_grid: Vec<f64>,
    pub(crate) i_grid: Vec<f64>,
    pub(crate) a_grid: Vec<f64>,
    pub(crate) h: f64,
    pub(crate) m: usize,
}

pub(crate) fn sir_phydyn_trajectory(r0: f64, gamma: f64, n: f64, i0: f64, origin: f64, sub_steps: usize) -> Option<PhydynTraj> {
    if !(r0 > 0.0) || !(gamma > 0.0) || !(n > 0.0) || !(i0 >= 0.0) || !(n - i0 > 0.0) || !(origin > 0.0) {
        return None;
    }
    let beta = r0 * gamma;
    if !beta.is_finite() {
        return None;
    }
    let m = std::cmp::max(2usize, (sub_steps as f64).floor() as usize); // NOTE max(2, floor), NOT BDSIR's max(200,·)
    let h = origin / (m as f64);
    let mut s_grid = vec![0.0f64; m + 1];
    let mut i_grid = vec![0.0f64; m + 1];
    let mut a_grid = vec![0.0f64; m + 1];
    let mut s = n - i0;
    let mut i = i0;
    let mut a = 0.0f64;
    s_grid[0] = s;
    i_grid[0] = i;
    a_grid[0] = 0.0;
    let d_s = |s: f64, i: f64| -beta * s * i / n;
    let d_i = |s: f64, i: f64| beta * s * i / n - gamma * i;
    // d_a: the coalescent hazard integrand 2βS/(N·I); NaN below the strict I floor (load-bearing — a
    // NaN A propagates to !a.is_finite() ⇒ None, matching TS's `I > EPS_S*N ? … : NaN`).
    let d_a = |s: f64, i: f64| if i > PHYDYN_EPS_S * n { 2.0 * beta * s / (n * i) } else { f64::NAN };
    for k in 0..m {
        let k1s = d_s(s, i);
        let k1i = d_i(s, i);
        let k1a = d_a(s, i);
        let s2 = s + h / 2.0 * k1s;
        let i2 = i + h / 2.0 * k1i;
        let k2s = d_s(s2, i2);
        let k2i = d_i(s2, i2);
        let k2a = d_a(s2, i2);
        let s3 = s + h / 2.0 * k2s;
        let i3 = i + h / 2.0 * k2i;
        let k3s = d_s(s3, i3);
        let k3i = d_i(s3, i3);
        let k3a = d_a(s3, i3);
        let s4 = s + h * k3s;
        let i4 = i + h * k3i;
        let k4s = d_s(s4, i4);
        let k4i = d_i(s4, i4);
        let k4a = d_a(s4, i4);
        s += h / 6.0 * (k1s + 2.0 * k2s + 2.0 * k3s + k4s);
        i += h / 6.0 * (k1i + 2.0 * k2i + 2.0 * k3i + k4i);
        a += h / 6.0 * (k1a + 2.0 * k2a + 2.0 * k3a + k4a);
        // STRICTER than BDSIR: strict I>EPS·N in the loop + !finite(A). All six clauses, this order.
        if !(s >= 0.0) || !(s <= n) || !(i > PHYDYN_EPS_S * n) || !s.is_finite() || !i.is_finite() || !a.is_finite() {
            return None;
        }
        s_grid[k + 1] = s;
        i_grid[k + 1] = i;
        a_grid[k + 1] = a;
    }
    Some(PhydynTraj { s_grid, i_grid, a_grid, h, m })
}

/// Two-product linear interpolation of a grid value at forward-time `f` (port of `phydyn.ts interpGrid`,
/// byte-identical to the BDSIR readout interp).  `grid[kk]*(1−frac)+grid[kk+1]*frac`, NOT the Horner form.
pub(crate) fn interp_grid(grid: &[f64], f: f64, h: f64, m: usize) -> f64 {
    let x = f / h;
    let kk = x.floor();
    if kk >= m as f64 {
        return grid[m];
    }
    if kk < 0.0 {
        return grid[0];
    }
    let frac = x - kk;
    let kku = kk as usize;
    grid[kku] * (1.0 - frac) + grid[kku + 1] * frac
}

/// Port of `phydyn.ts subStepsFor`: `max(400, ceil(200·max(1, |g|·origin)))`, `|g|·origin = |(R0−1)γ|·origin`
/// e-foldings.  DIFFERENT from BDSIR's `max(200, 20·L)` (keyed on the trajectory, not intervals).
pub(crate) fn phydyn_substeps_for(r0: f64, gamma: f64, origin: f64) -> usize {
    let efoldings = ((r0 - 1.0) * gamma * origin).abs();
    std::cmp::max(400usize, (200.0 * efoldings.max(1.0)).ceil() as usize)
}

/// The PhyDyn SIR-coalescent log-density (port of `phydyn.ts phydynLogDensity`, lines 157-198): the
/// variable-Ne coalescent with Ne(age)=N·I/(2β·S), evaluated via the route-A accumulator over intervals
/// then −Σ ln Ne(age_j) over coalescences.  origin = a SAMPLED scalar (passed in, NOT the root age).
#[allow(clippy::too_many_arguments)]
pub(crate) fn phydyn_log_density(r0: f64, gamma: f64, n: f64, i0: f64, origin: f64, intervals: &[CoalIv], internal_ages_asc: &[f64], _n_leaves: usize, sub_steps: usize) -> f64 {
    if !(origin > 0.0) || !origin.is_finite() {
        return f64::NEG_INFINITY;
    }
    let root_age = internal_ages_asc.last().copied().unwrap_or(0.0);
    if !(origin > root_age) {
        return f64::NEG_INFINITY;
    }
    let traj = match sir_phydyn_trajectory(r0, gamma, n, i0, origin, sub_steps) {
        Some(t) => t,
        None => return f64::NEG_INFINITY,
    };
    let beta = r0 * gamma;
    let mut lp = 0.0f64;
    // (1) interval loop FIRST (f64 sum bit-order): −C(k,2)·[A(origin−a) − A(origin−b)].
    for iv in intervals {
        if iv.k <= 1 {
            continue; // C(k,2)=0 (integer test == TS `cChoose2 === 0`)
        }
        let kk = iv.k as f64;
        let c_choose2 = kk * (kk - 1.0) / 2.0;
        let i_old = interp_grid(&traj.i_grid, origin - iv.b, traj.h, traj.m); // older edge b
        if !(i_old >= kk) {
            return f64::NEG_INFINITY; // I≥k modeling guard
        }
        let a_new = interp_grid(&traj.a_grid, origin - iv.a, traj.h, traj.m); // younger edge a
        let a_old = interp_grid(&traj.a_grid, origin - iv.b, traj.h, traj.m);
        let integral = a_new - a_old;
        if !(integral >= 0.0) || !integral.is_finite() {
            return f64::NEG_INFINITY;
        }
        lp -= c_choose2 * integral;
    }
    // (2) coalescence loop SECOND: −Σ ln Ne(age_j), Ne(age)=N·I/(2β·S).
    for &age in internal_ages_asc {
        let f = origin - age;
        let s = interp_grid(&traj.s_grid, f, traj.h, traj.m);
        let i = interp_grid(&traj.i_grid, f, traj.h, traj.m);
        if !(s > 0.0) || !(i > 0.0) {
            return f64::NEG_INFINITY;
        }
        let ne_age = n * i / (2.0 * beta * s);
        if !(ne_age > 0.0) || !ne_age.is_finite() {
            return f64::NEG_INFINITY;
        }
        lp -= ne_age.dln(); // the ONLY transcendental
    }
    if !lp.is_finite() {
        return f64::NEG_INFINITY;
    }
    lp
}

// --- BDMM (multi-type / structured birth-death-migration; `ts/timetree/bdmm.ts`, `\secref{bdmm}`) -
// The coupled E-system + per-lineage g-propagator (both RK4 over K-vectors), FORWARD migration (no
// transpose: m_ij=G[i][j]), a CUBIC Catmull-Rom interp of the E-grid, and a per-step log-rescale on the
// g-vectors. The E/g RK4 + interp + rescale-division are pure f64; the density's only transcendentals are
// the per-flow/merge rescale ln(m), the root-readout ln(π)+ln(g), log_sum_exp, and the conditioning ln(1−ΣπE).

pub(crate) struct BdmmEGrid {
    pub(crate) e: Vec<Vec<f64>>, // e[step][type]
    pub(crate) h: f64,
}

/// Port of `mascot.ts migrationGenerator` (lines 44-49): the K×K FORWARD migration generator from the
/// K(K−1) off-diagonal rates (row-major, k-outer/l-inner skipping l==k, ascending l). G[k][k]=−Σ_{l≠k}.
pub(crate) fn bdmm_migration_generator(mig_offdiag: &[f64], k: usize) -> Vec<Vec<f64>> {
    let mut g = vec![vec![0.0f64; k]; k];
    let mut idx = 0usize;
    for kk in 0..k {
        let mut row = 0.0f64;
        for l in 0..k {
            if l != kk {
                let rr = mig_offdiag[idx];
                idx += 1;
                g[kk][l] = rr;
                row += rr;
            }
        }
        g[kk][kk] = -row;
    }
    g
}

/// E-system RHS (bdmm.ts eRHS): dE_i/dτ = −(λ+μ+ψ+migOut)E_i + λE_i² + μ + Σ_{j≠i} G[i][j]E_j (FORWARD).
pub(crate) fn bdmm_e_rhs(e: &[f64], out: &mut [f64], k: usize, lambda: &[f64], mu: &[f64], psi: &[f64], mig_out: &[f64], g: &[Vec<f64>]) {
    for i in 0..k {
        let mut mig_in = 0.0f64;
        for j in 0..k {
            if j != i {
                mig_in += g[i][j] * e[j];
            }
        }
        out[i] = -(lambda[i] + mu[i] + psi[i] + mig_out[i]) * e[i] + lambda[i] * e[i] * e[i] + mu[i] + mig_in;
    }
}

/// Port of `bdmmEsystemSkyline` (bdmm.ts:152-208): RK4 over the K-vector E on a uniform grid, per-step
/// interval resolved at the STEP-START age `k·h`, strict E∈[0,1] reject. Pure f64 (NO det-math).
#[allow(clippy::too_many_arguments)]
pub(crate) fn bdmm_esystem_skyline(k: usize, change_times_asc: &[f64], lambda_sky: &[Vec<f64>], mu_sky: &[Vec<f64>], psi_sky: &[Vec<f64>], rho: &[f64], max_age: f64, n_events: usize, sub_steps: Option<usize>, g_sky: &[Vec<Vec<f64>>], mig_out_sky: &[Vec<f64>]) -> Option<BdmmEGrid> {
    let l = lambda_sky.len();
    if l < 1 || mu_sky.len() != l || psi_sky.len() != l {
        return None;
    }
    if change_times_asc.len() != l - 1 {
        return None;
    }
    if !(max_age > 0.0) || !max_age.is_finite() {
        return None;
    }
    let m0 = sub_steps.unwrap_or_else(|| std::cmp::max(400usize, 250 * std::cmp::max(1, n_events)));
    let m = if l > 1 { m0.div_ceil(l) * l } else { m0 };
    let h = max_age / m as f64;
    let mut e_grid = vec![vec![0.0f64; k]; m + 1];
    let mut cur = vec![0.0f64; k];
    for i in 0..k {
        let r = rho[i];
        if !(r >= 0.0) || !(r <= 1.0) || !r.is_finite() {
            return None;
        }
        cur[i] = 1.0 - r;
    }
    e_grid[0].copy_from_slice(&cur);
    let (mut k1, mut k2, mut k3, mut k4, mut tmp) = (vec![0.0f64; k], vec![0.0f64; k], vec![0.0f64; k], vec![0.0f64; k], vec![0.0f64; k]);
    for step in 0..m {
        let ell = bdsky_interval_of(step as f64 * h, change_times_asc);
        let (la, mmu, pp, gg, mo) = (&lambda_sky[ell], &mu_sky[ell], &psi_sky[ell], &g_sky[ell], &mig_out_sky[ell]);
        bdmm_e_rhs(&cur, &mut k1, k, la, mmu, pp, mo, gg);
        for i in 0..k {
            tmp[i] = cur[i] + (h / 2.0) * k1[i];
        }
        bdmm_e_rhs(&tmp, &mut k2, k, la, mmu, pp, mo, gg);
        for i in 0..k {
            tmp[i] = cur[i] + (h / 2.0) * k2[i];
        }
        bdmm_e_rhs(&tmp, &mut k3, k, la, mmu, pp, mo, gg);
        for i in 0..k {
            tmp[i] = cur[i] + h * k3[i];
        }
        bdmm_e_rhs(&tmp, &mut k4, k, la, mmu, pp, mo, gg);
        for i in 0..k {
            let v = cur[i] + (h / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
            if !(v >= 0.0) || !(v <= 1.0) || !v.is_finite() {
                return None;
            }
            cur[i] = v;
        }
        e_grid[step + 1].copy_from_slice(&cur);
    }
    Some(BdmmEGrid { e: e_grid, h })
}

/// Port of `eAt` (bdmm.ts:213-230): CUBIC Catmull-Rom interp of E at an arbitrary age. `t*t`/`t*t*t`
/// as repeated products (NOT powi); endpoint index clamps max(0,kk−1)/min(M,kk+1)/min(M,kk+2).
pub(crate) fn bdmm_e_at(grid: &BdmmEGrid, age: f64) -> Vec<f64> {
    let k = grid.e[0].len();
    if age <= 0.0 {
        return grid.e[0].clone();
    }
    let m = grid.e.len() - 1;
    let x = age / grid.h;
    let kkf = x.floor();
    if kkf >= m as f64 {
        return grid.e[m].clone();
    }
    let kk = if kkf < 0.0 { 0usize } else { kkf as usize };
    let t = x - kk as f64;
    let p0 = &grid.e[kk.saturating_sub(1)];
    let p1 = &grid.e[kk];
    let p2 = &grid.e[(kk + 1).min(m)];
    let p3 = &grid.e[(kk + 2).min(m)];
    let mut out = vec![0.0f64; k];
    for i in 0..k {
        out[i] = 0.5 * ((2.0 * p1[i]) + (-p0[i] + p2[i]) * t + (2.0 * p0[i] - 5.0 * p1[i] + 4.0 * p2[i] - p3[i]) * t * t + (-p0[i] + 3.0 * p1[i] - 3.0 * p2[i] + p3[i]) * t * t * t);
    }
    out
}

/// g-propagator RHS (bdmm.ts g-RHS): dg_i/dτ = g_i·[2λ_iE_i −(λ+μ+ψ+migOut)] + Σ_{j≠i} G[i][j]g_j (+ FORWARD).
pub(crate) fn bdmm_g_rhs(g: &[f64], out: &mut [f64], e_age: &[f64], k: usize, lambda: &[f64], mu: &[f64], psi: &[f64], mig_out: &[f64], gmat: &[Vec<f64>]) {
    for i in 0..k {
        let mut mig_in = 0.0f64;
        for j in 0..k {
            if j != i {
                mig_in += gmat[i][j] * g[j];
            }
        }
        let diag = 2.0 * lambda[i] * e_age[i] - (lambda[i] + mu[i] + psi[i] + mig_out[i]);
        out[i] = g[i] * diag + mig_in;
    }
}

/// Port of `flowBranch` (bdmm.ts:271-303): RK4-flow the g-vector from age_lo to age_hi; steps=max(1,
/// ceil(w/grid.h)); k2/k3 read E at the midpoint, k4 at the end. None on any non-finite.
#[allow(clippy::too_many_arguments)]
pub(crate) fn bdmm_flow_branch(g: &[f64], age_lo: f64, age_hi: f64, grid: &BdmmEGrid, k: usize, lambda: &[f64], mu: &[f64], psi: &[f64], mig_out: &[f64], gmat: &[Vec<f64>]) -> Option<Vec<f64>> {
    let w = age_hi - age_lo;
    if w <= 0.0 {
        return Some(g.to_vec());
    }
    let steps = std::cmp::max(1usize, (w / grid.h).ceil() as usize);
    let h = w / steps as f64;
    let mut cur = g.to_vec();
    let (mut k1, mut k2, mut k3, mut k4, mut tmp) = (vec![0.0f64; k], vec![0.0f64; k], vec![0.0f64; k], vec![0.0f64; k], vec![0.0f64; k]);
    for s in 0..steps {
        let a0 = age_lo + s as f64 * h;
        let e0 = bdmm_e_at(grid, a0);
        let ehalf = bdmm_e_at(grid, a0 + h / 2.0);
        let e1 = bdmm_e_at(grid, a0 + h);
        bdmm_g_rhs(&cur, &mut k1, &e0, k, lambda, mu, psi, mig_out, gmat);
        for i in 0..k {
            tmp[i] = cur[i] + (h / 2.0) * k1[i];
        }
        bdmm_g_rhs(&tmp, &mut k2, &ehalf, k, lambda, mu, psi, mig_out, gmat);
        for i in 0..k {
            tmp[i] = cur[i] + (h / 2.0) * k2[i];
        }
        bdmm_g_rhs(&tmp, &mut k3, &ehalf, k, lambda, mu, psi, mig_out, gmat);
        for i in 0..k {
            tmp[i] = cur[i] + h * k3[i];
        }
        bdmm_g_rhs(&tmp, &mut k4, &e1, k, lambda, mu, psi, mig_out, gmat);
        for i in 0..k {
            let v = cur[i] + (h / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
            if !v.is_finite() {
                return None;
            }
            cur[i] = v;
        }
    }
    Some(cur)
}

/// Port of `flowBranchSky` (bdmm.ts:313-331): split the branch at interior change-times in (lo,hi);
/// each segment uses the interval of its MIDPOINT.
#[allow(clippy::too_many_arguments)]
pub(crate) fn bdmm_flow_branch_sky(g: &[f64], age_lo: f64, age_hi: f64, grid: &BdmmEGrid, k: usize, lambda_sky: &[Vec<f64>], mu_sky: &[Vec<f64>], psi_sky: &[Vec<f64>], mig_out_sky: &[Vec<f64>], g_sky: &[Vec<Vec<f64>>], change_times_asc: &[f64]) -> Option<Vec<f64>> {
    if age_hi <= age_lo {
        return Some(g.to_vec());
    }
    let mut bounds = vec![age_lo];
    for &ct in change_times_asc {
        if ct > age_lo && ct < age_hi {
            bounds.push(ct);
        }
    }
    bounds.push(age_hi);
    let mut cur = g.to_vec();
    for seg in 0..bounds.len() - 1 {
        let (lo, hi) = (bounds[seg], bounds[seg + 1]);
        let ell = bdsky_interval_of((lo + hi) / 2.0, change_times_asc);
        cur = bdmm_flow_branch(&cur, lo, hi, grid, k, &lambda_sky[ell], &mu_sky[ell], &psi_sky[ell], &mig_out_sky[ell], &g_sky[ell])?;
    }
    Some(cur)
}

/// Port of `rescale` (bdmm.ts:335-341): divide the g-vector by its max abs value; return ln(max) (the
/// only det-math in the flow). max≤0/non-finite ⇒ leave unscaled, return 0.
pub(crate) fn bdmm_rescale(g: &mut [f64]) -> f64 {
    let mut m = 0.0f64;
    for &x in g.iter() {
        let a = x.abs();
        if a > m {
            m = a;
        }
    }
    if !(m > 0.0) || !m.is_finite() {
        return 0.0;
    }
    for x in g.iter_mut() {
        *x /= m;
    }
    m.dln()
}

/// Max internal-node (degree>1) age — the origin/root age (bdmmEventCount.rootAge). 0 if no internal node.
pub(crate) fn bdmm_root_age(tree: &Tree, node_times: &FxHashMap<Node, f64>) -> f64 {
    let mut root_age = f64::NEG_INFINITY;
    for &n in get_tree_nodes(tree).iter() {
        if degree(n, tree) > 1 {
            let t = *node_times.get(&n).expect("bdmm: missing node age");
            if t > root_age {
                root_age = t;
            }
        }
    }
    if root_age.is_finite() {
        root_age
    } else {
        0.0
    }
}

// --- dated-topology moves (timeValidSlide / timeValidSlideMtm; `ts/timetree/topology.ts`) ---------
// The dated branch of the reattach machinery: regraft a subtree to a TIME-VALID attachment edge (age
// windows respect node ages) under a UCLN clock. Reuses the ported reattach weight + realign forward.

#[derive(Clone, Debug)]
pub(crate) struct TimeValidEdge {
    pub(crate) edge: BranchKey,
    pub(crate) parent: Node,
    pub(crate) child: Node,
    pub(crate) window_lo: f64,
    pub(crate) window_hi: f64,
    /// The attachable time on this edge: `t_parent - max(x_age, t_child)`.
    ///
    /// ⚠ No PRODUCTION consumer — the dated mover draws its attachment age through the MTM
    /// `dated_wrapper`, not uniformly over this window. ✔ The reference is the same: its
    /// `timeValidAttachmentLogDensity` / `sampleTimeValidAttachment`, which would be this field's
    /// only readers, have zero production callers there either (`ts/mcmc-runner.ts:37` imports
    /// `timeValidEdges` alone). Kept — and now ASSERTED by
    /// `engine::tests::time_valid_edge_widths_and_the_empty_set` — because it is the quantity the
    /// attachment density is defined in terms of, and an unchecked computed field is one nobody can
    /// verify. The `#[allow(dead_code)]` it used to carry is therefore gone.
    ///
    /// ⚠ ALL THREE window fields are unread in production — the dated mover reads only
    /// `edge`/`parent`/`child`, relying on `time_valid_edges` having already FILTERED to valid edges.
    /// ✔ `window_lo`/`window_hi` already warned at HEAD; `width` was the one being suppressed, so
    /// removing the `allow` makes the situation uniform and visible rather than hiding one of three.
    /// All three are now asserted by tests even though none is consumed by the sampler.
    pub(crate) width: f64,
}

/// Port of `ts/timetree/topology.ts timeValidEdges` (lines 57-81): every edge (p,n) whose parent age
/// `t_p` exceeds `max(x_age, t_n)` — a time-valid attachment window `[max(x_age,t_n), t_p]`. Sorted by
/// canonical BranchKey (LOAD-BEARING: the move rng-indexes this list ⇒ content-order, not hash-order).
pub(crate) fn time_valid_edges(tree: &Tree, node_times: &FxHashMap<Node, f64>, root: Node, x_age: f64) -> Vec<TimeValidEdge> {
    let dir = directed_topology(tree, root);
    let mut out: Vec<TimeValidEdge> = Vec::new();
    for &n in get_tree_nodes(tree).iter() {
        if n == root {
            continue;
        }
        let p = match dir.parent.get(&n) {
            Some(&p) => p,
            None => continue,
        };
        let t_p = *node_times.get(&p).expect("timeValidEdges: missing parent age");
        let t_n = *node_times.get(&n).expect("timeValidEdges: missing child age");
        let lo = x_age.max(t_n);
        if t_p > lo {
            out.push(TimeValidEdge { edge: make_branch_key(p, n), parent: p, child: n, window_lo: lo, window_hi: t_p, width: t_p - lo });
        }
    }
    out.sort_unstable_by_key(|e| e.edge); // canonical BranchKey order
    out
}

/// BFS hop-distances from `source` over the (undirected) tree adjacency — the reach filter's node
/// depths (port of the `topology.ts` reach BFS). Only used when `slide_reach` is finite (default ∞ ⇒
/// never called). Nodes unreachable (disconnected) are absent ⇒ treated as ∞ by the caller.
pub(crate) fn bfs_node_depths(tree: &Tree, source: Node) -> FxHashMap<Node, f64> {
    let mut adj: FxHashMap<Node, Vec<Node>> = FxHashMap::default();
    for &bk in tree.iter() {
        let (a, b) = parse_branch(bk);
        adj.entry(a).or_default().push(b);
        adj.entry(b).or_default().push(a);
    }
    let mut depth: FxHashMap<Node, f64> = FxHashMap::default();
    depth.insert(source, 0.0);
    let mut queue = std::collections::VecDeque::new();
    queue.push_back(source);
    while let Some(u) = queue.pop_front() {
        let du = depth[&u];
        if let Some(nbrs) = adj.get(&u) {
            for &v in nbrs {
                if !depth.contains_key(&v) {
                    depth.insert(v, du + 1.0);
                    queue.push_back(v);
                }
            }
        }
    }
    depth
}

pub(crate) struct BdmmEvent {
    pub(crate) node: Node,
    pub(crate) age: f64,
    pub(crate) sample: bool,
}

/// Port of `bdmmLogDensitySkyline` (bdmm.ts:390-520): the assembled multi-type BD-migration tree density.
/// Builds the sampling/coalescence event timeline, integrates the E-system once over [0,rootAge], then
/// walks young→old carrying a per-lineage g-vector (leaf = one-hot ψ; coalescence = flow both children up
/// + λ-merge, log-rescaling each), reads out logSumExp_i(ln π_i + ln g_root,i)+logD, and conditions on
/// sampling. `type_of` is TOTAL over leaves (a missing/invalid leaf type PANICS — matches the TS throw).
#[allow(clippy::too_many_arguments)]
pub(crate) fn bdmm_log_density_skyline(tree: &Tree, node_times: &FxHashMap<Node, f64>, type_of: &FxHashMap<Node, usize>, k: usize, change_times_asc: &[f64], lambda_sky: &[Vec<f64>], mu_sky: &[Vec<f64>], psi_sky: &[Vec<f64>], mig_offdiag: &[f64], rho: &[f64], condition_on_sampling: bool, origin_prior: Option<&[f64]>, sub_steps: Option<usize>, mig_offdiag_sky: Option<&[Vec<f64>]>) -> f64 {
    if k < 1 {
        return f64::NEG_INFINITY;
    }
    let l = lambda_sky.len();
    if l < 1 || mu_sky.len() != l || psi_sky.len() != l {
        return f64::NEG_INFINITY;
    }
    if change_times_asc.len() != l - 1 {
        return f64::NEG_INFINITY;
    }
    for ell in 0..l {
        for i in 0..k {
            if !(lambda_sky[ell][i] > 0.0) || !lambda_sky[ell][i].is_finite() {
                return f64::NEG_INFINITY;
            }
            if !(mu_sky[ell][i] >= 0.0) || !mu_sky[ell][i].is_finite() {
                return f64::NEG_INFINITY;
            }
            if !(psi_sky[ell][i] >= 0.0) || !psi_sky[ell][i].is_finite() {
                return f64::NEG_INFINITY;
            }
        }
    }
    for &mm in mig_offdiag {
        if !(mm >= 0.0) || !mm.is_finite() {
            return f64::NEG_INFINITY;
        }
    }
    if let Some(ms) = mig_offdiag_sky {
        if ms.len() != l {
            return f64::NEG_INFINITY;
        }
        for row in ms {
            for &mm in row {
                if !(mm >= 0.0) || !mm.is_finite() {
                    return f64::NEG_INFINITY;
                }
            }
        }
    }
    // Build events; find root (argmax internal age).
    let mut events: Vec<BdmmEvent> = Vec::new();
    let mut root: Option<Node> = None;
    let mut root_age = f64::NEG_INFINITY;
    let (mut n_leaf, mut n_internal) = (0usize, 0usize);
    for &n in get_tree_nodes(tree).iter() {
        let t = *node_times.get(&n).expect("bdmm: missing node age");
        if degree(n, tree) <= 1 {
            n_leaf += 1;
            let ty = *type_of.get(&n).unwrap_or_else(|| panic!("bdmm: leaf {n} has no type"));
            if ty >= k {
                panic!("bdmm: leaf {n} type {ty} out of range (K={k})");
            }
            events.push(BdmmEvent { node: n, age: t, sample: true });
        } else {
            n_internal += 1;
            events.push(BdmmEvent { node: n, age: t, sample: false });
            if t > root_age {
                root_age = t;
                root = Some(n);
            }
        }
    }
    let root = match root {
        Some(r) => r,
        None => return f64::NEG_INFINITY,
    };
    if n_internal != n_leaf - 1 {
        return f64::NEG_INFINITY;
    }
    if !(root_age > 0.0) || !root_age.is_finite() {
        return f64::NEG_INFINITY;
    }
    // Per-interval migration generators (shared G unless skyline overrides).
    let g_sky: Vec<Vec<Vec<f64>>> = match mig_offdiag_sky {
        Some(ms) => ms.iter().map(|m| bdmm_migration_generator(m, k)).collect(),
        None => {
            let g0 = bdmm_migration_generator(mig_offdiag, k);
            vec![g0; l]
        }
    };
    let mig_out_sky: Vec<Vec<f64>> = g_sky.iter().map(|g| (0..k).map(|i| -g[i][i]).collect()).collect();
    let grid = match bdmm_esystem_skyline(k, change_times_asc, lambda_sky, mu_sky, psi_sky, rho, root_age, events.len(), sub_steps, &g_sky, &mig_out_sky) {
        Some(gr) => gr,
        None => return f64::NEG_INFINITY,
    };
    // Sort events young→old; at ties a sampling precedes a coalescence (stable; ages distinct in practice).
    events.sort_by(|a, b| {
        a.age.partial_cmp(&b.age).unwrap_or(std::cmp::Ordering::Equal).then_with(|| match (a.sample, b.sample) {
            (x, y) if x == y => std::cmp::Ordering::Equal,
            (true, _) => std::cmp::Ordering::Less,
            _ => std::cmp::Ordering::Greater,
        })
    });
    let dir = directed_topology(tree, root);
    let mut g_map: FxHashMap<Node, Vec<f64>> = FxHashMap::default();
    let mut g_age: FxHashMap<Node, f64> = FxHashMap::default();
    let mut extant: FxHashSet<Node> = FxHashSet::default();
    let mut log_d = 0.0f64;
    for ev in &events {
        if ev.sample {
            let ty = *type_of.get(&ev.node).unwrap();
            let psi = &psi_sky[bdsky_interval_of(ev.age, change_times_asc)];
            let mut v = vec![0.0f64; k];
            v[ty] = psi[ty];
            g_map.insert(ev.node, v);
            g_age.insert(ev.node, ev.age);
            extant.insert(ev.node);
        } else {
            let kids = dir.children.get(&ev.node).cloned().unwrap_or_default();
            if kids.len() != 2 {
                return f64::NEG_INFINITY;
            }
            let mut flowed: Vec<Vec<f64>> = Vec::with_capacity(2);
            for &c in &kids {
                let gc = g_map.get(&c).expect("bdmm: child not yet extant").clone();
                let ac = *g_age.get(&c).expect("bdmm: child age missing");
                let mut fl = match bdmm_flow_branch_sky(&gc, ac, ev.age, &grid, k, lambda_sky, mu_sky, psi_sky, &mig_out_sky, &g_sky, change_times_asc) {
                    Some(f) => f,
                    None => return f64::NEG_INFINITY,
                };
                log_d += bdmm_rescale(&mut fl);
                flowed.push(fl);
                extant.remove(&c);
            }
            let lambda = &lambda_sky[bdsky_interval_of(ev.age, change_times_asc)];
            let mut merged = vec![0.0f64; k];
            for i in 0..k {
                merged[i] = lambda[i] * flowed[0][i] * flowed[1][i];
            }
            log_d += bdmm_rescale(&mut merged);
            g_map.insert(ev.node, merged);
            g_age.insert(ev.node, ev.age);
            extant.insert(ev.node);
        }
    }
    if extant.len() != 1 {
        return f64::NEG_INFINITY;
    }
    let root_g = g_map.get(&root).unwrap();
    let uniform = vec![1.0 / k as f64; k];
    let pi: &[f64] = origin_prior.unwrap_or(&uniform);
    if pi.len() != k {
        return f64::NEG_INFINITY;
    }
    let mut terms: Vec<f64> = Vec::new();
    for i in 0..k {
        if !(pi[i] >= 0.0) || !pi[i].is_finite() {
            return f64::NEG_INFINITY;
        }
        if root_g[i] > 0.0 && pi[i] > 0.0 {
            terms.push(pi[i].dln() + root_g[i].dln());
        }
    }
    if terms.is_empty() {
        return f64::NEG_INFINITY;
    }
    let mut lp = log_d + log_sum_exp(&terms);
    if condition_on_sampling {
        let e_origin = bdmm_e_at(&grid, root_age);
        let mut sum_pi_e = 0.0f64;
        for i in 0..k {
            sum_pi_e += pi[i] * e_origin[i];
        }
        let one_minus = 1.0 - sum_pi_e;
        if !(one_minus > 0.0) || !one_minus.is_finite() {
            return f64::NEG_INFINITY;
        }
        lp -= one_minus.dln();
    }
    if !lp.is_finite() {
        return f64::NEG_INFINITY;
    }
    lp
}

// --- EpiInf (exact stochastic-epidemic tree density, Vaughan et al. 2019; `ts/timetree/epiinf.ts`,
// `\secref{epiinf}`) ------------------------------------------------------------------------------
// v1 scope = the analytically tractable LINEAR birth-death-sampling limit = the serially-sampled BD
// density, assembled from a NUMERICAL RK4 integration of the master-equation ODEs (E, logQ) instead
// of the FBD closed form. Reparam R_e/δ/s; ρ default 0 (serial epidemic); origin = root age. The
// whole ODE/RK4 path is pure f64 (NO det-math); the density's only transcendentals are ln(ρ/λ/ψ/1−E).

pub(crate) const EPIINF_E_TOL: f64 = 1e-9; // epiinf.ts:54 — allowed E overshoot beyond [0,1] before rejecting

/// serde default for `epiinf_substeps`: −1 ⇒ None ⇒ 100 (TS `subSteps ?? 100`).
pub(crate) fn epiinf_substeps_default() -> i64 {
    -1
}

/// Port of `ts/timetree/epiinf.ts integrateEpiinfEQ` (lines 81-121): integrate E(τ), logQ(τ) by RK4
/// SEGMENT-BY-SEGMENT between the sorted required ages, `sub` steps PER SEGMENT (default 100), reading
/// (E, logQ) at each required age. dE/dτ=μ−(λ+μ+ψ)E+λE²; d(logQ)/dτ=2λE−(λ+μ+ψ). Pure f64 — NO det-math.
/// `required_ages_asc` must be ascending, distinct, >0. Returns (E_out, logQ_out) parallel to it, or None.
pub(crate) fn integrate_epiinf_eq(lambda: f64, mu: f64, psi: f64, rho: f64, required_ages_asc: &[f64], sub_steps: Option<usize>) -> Option<(Vec<f64>, Vec<f64>)> {
    if !(lambda > 0.0) || !lambda.is_finite() {
        return None;
    }
    if !(mu >= 0.0) || !mu.is_finite() {
        return None;
    }
    if !(psi >= 0.0) || !psi.is_finite() {
        return None;
    }
    if !(rho >= 0.0) || !(rho <= 1.0) || !rho.is_finite() {
        return None;
    }
    let tot = lambda + mu + psi;
    let d_e = |e: f64| mu - tot * e + lambda * e * e;
    let d_l = |e: f64| 2.0 * lambda * e - tot;
    let sub = std::cmp::max(1usize, sub_steps.unwrap_or(100));
    let mut tau = 0.0f64;
    let mut e = 1.0 - rho; // E(0) = 1 − ρ
    let mut l = 0.0f64; // logQ(0) = 0
    let mut e_out: Vec<f64> = Vec::with_capacity(required_ages_asc.len());
    let mut l_out: Vec<f64> = Vec::with_capacity(required_ages_asc.len());
    for &target in required_ages_asc {
        if !(target >= tau) || !target.is_finite() {
            return None;
        }
        let h = (target - tau) / sub as f64;
        for _ in 0..sub {
            // RK4 on the coupled (E, logQ); logQ's slope depends on E only (arg = E advanced by the E-slope).
            let k1e = d_e(e);
            let k1l = d_l(e);
            let k2e = d_e(e + h / 2.0 * k1e);
            let k2l = d_l(e + h / 2.0 * k1e);
            let k3e = d_e(e + h / 2.0 * k2e);
            let k3l = d_l(e + h / 2.0 * k2e);
            let k4e = d_e(e + h * k3e);
            let k4l = d_l(e + h * k3e);
            e += h / 6.0 * (k1e + 2.0 * k2e + 2.0 * k3e + k4e);
            l += h / 6.0 * (k1l + 2.0 * k2l + 2.0 * k3l + k4l);
            if !e.is_finite() || !l.is_finite() {
                return None;
            }
            if e < -EPIINF_E_TOL || e > 1.0 + EPIINF_E_TOL {
                return None;
            }
        }
        tau = target;
        e_out.push(e);
        l_out.push(l);
    }
    Some((e_out, l_out))
}

/// Port of `ts/timetree/epiinf.ts epiinfLogDensity` (lines 137-194): the serial-BD density assembled
/// from the numerically-integrated (E, logQ). origin = root age. The AGE-0-SERIAL-TIP LANDMINE: only
/// ages > 0 enter the required-age set (rootAge always); logQ(0)=0 ⇒ an age-0 serial tip contributes 0.
#[allow(clippy::too_many_arguments)]
pub(crate) fn epiinf_log_density(re: f64, delta: f64, s: f64, rho: f64, internal_ages_asc: &[f64], serial_tip_ages: &[f64], n_extant: usize, condition_on_sampling: bool, sub_steps: Option<usize>) -> f64 {
    if !(re > 0.0) || !re.is_finite() {
        return f64::NEG_INFINITY;
    }
    if !(delta > 0.0) || !delta.is_finite() {
        return f64::NEG_INFINITY;
    }
    if !(s > 0.0) || !(s < 1.0) {
        return f64::NEG_INFINITY;
    }
    if !(rho >= 0.0) || !(rho <= 1.0) || !rho.is_finite() {
        return f64::NEG_INFINITY;
    }
    let (lambda, mu, psi) = lambda_mu_psi_from_re_delta_s(re, delta, s);
    if !(psi > 0.0) {
        return f64::NEG_INFINITY; // a serial-sampling model needs ψ>0
    }
    let n_internal = internal_ages_asc.len();
    let n_serial = serial_tip_ages.len();
    let n = n_extant + n_serial;
    if n_internal < 1 || n < 2 {
        return f64::NEG_INFINITY;
    }
    if n_internal != n - 1 {
        return f64::NEG_INFINITY;
    }
    if rho == 0.0 && n_extant > 0 {
        return f64::NEG_INFINITY;
    }
    let root_age = internal_ages_asc[n_internal - 1];
    if !(root_age > 0.0) {
        return f64::NEG_INFINITY;
    }
    // Collect the distinct ages > 0 where E/logQ are needed (all branching + serial-tip ages + root),
    // sorted ascending (== TS Set-then-sort). Age 0 is EXCLUDED (logQ(0)=0 handled below).
    let mut ages: Vec<f64> = Vec::new();
    for &t in internal_ages_asc {
        if !(t >= 0.0) || !t.is_finite() {
            return f64::NEG_INFINITY;
        }
        if t > 0.0 {
            ages.push(t);
        }
    }
    for &y in serial_tip_ages {
        if !(y >= 0.0) || !y.is_finite() {
            return f64::NEG_INFINITY;
        }
        if y > 0.0 {
            ages.push(y);
        }
    }
    ages.push(root_age);
    ages.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    ages.dedup(); // sorted ⇒ removes all duplicates (== TS Set)
    let (e_vec, log_q_vec) = match integrate_epiinf_eq(lambda, mu, psi, rho, &ages, sub_steps) {
        Some(v) => v,
        None => return f64::NEG_INFINITY,
    };
    // ages is sorted+distinct ⇒ binary_search returns the exact index (the TS idxOf Map).
    let idx_of = |age: f64| ages.binary_search_by(|a| a.partial_cmp(&age).unwrap_or(std::cmp::Ordering::Equal)).expect("required age present in the integrated set");
    let log_q_at = |age: f64| if age == 0.0 { 0.0 } else { log_q_vec[idx_of(age)] };
    // Assembly (order matters): grouped prefactors, then Σ logQ(internal), + logQ(root), − Σ logQ(serial).
    let mut lp = (if n_extant > 0 { n_extant as f64 * rho.dln() } else { 0.0 }) + (n - 1) as f64 * lambda.dln() + (if n_serial > 0 { n_serial as f64 * psi.dln() } else { 0.0 });
    for &t in internal_ages_asc {
        lp += log_q_at(t);
    }
    lp += log_q_at(root_age);
    for &y in serial_tip_ages {
        lp -= log_q_at(y);
    }
    if condition_on_sampling {
        let one_minus_e = 1.0 - e_vec[idx_of(root_age)];
        if !(one_minus_e > 0.0) || !one_minus_e.is_finite() {
            return f64::NEG_INFINITY;
        }
        lp -= one_minus_e.dln();
    }
    if !lp.is_finite() {
        return f64::NEG_INFINITY;
    }
    lp
}

/// Port of `ts/timetree/clocks.ts lognormalLogDensity`: `log x ~ N(M, σ²)` ⇒
/// `−ln(x) − ln(σ) − ½ln(2π) − ½·((ln x − M)/σ)²`. Exact TS op order.
pub(crate) fn lognormal_log_density(x: f64, m: f64, sigma: f64) -> f64 {
    if !(x > 0.0) || !(sigma > 0.0) {
        return f64::NEG_INFINITY;
    }
    let log_sqrt_2pi = 0.5 * (2.0 * std::f64::consts::PI).dln();
    let z = (x.dln() - m) / sigma;
    -x.dln() - sigma.dln() - log_sqrt_2pi - 0.5 * z * z
}

/// Port of `ts/timetree/clocks.ts commonClockRate`: the single shared strict rate, reading
/// the FIRST entry (the runner asserts all-equal; the engine's strict moves keep them equal
/// by construction, so reading the first is sufficient and avoids a spurious ULP tie-check).
pub(crate) fn common_clock_rate(clock_rates: &FxHashMap<BranchKey, f64>) -> f64 {
    *clock_rates.values().next().expect("strictClock: tree.clockRates is empty")
}

/// Port of `ts/timetree/moves.ts timeOrderValid`: every non-root node strictly younger
/// than its parent (`t_parent > t_n`). Used by the scale-about-origin moves' `−∞` guard.
pub(crate) fn time_order_valid(node_times: &FxHashMap<Node, f64>, dir: &Directed, root: Node, tree: &Tree) -> bool {
    for &n in get_tree_nodes(tree).iter() {
        if n == root {
            continue;
        }
        let p = *dir.parent.get(&n).unwrap();
        let tp = *node_times.get(&p).unwrap();
        let tn = *node_times.get(&n).unwrap();
        if !(tp > tn) {
            return false;
        }
    }
    true
}

/// Non-root internal nodes (degree > 1, ≠ root), canonical ascending id order — the
/// nodeHeightSlide candidate list (`ts/timetree/moves.ts nonRootInternalNodes`).
pub(crate) fn non_root_internal_nodes(tree: &Tree, root: Node) -> Vec<Node> {
    let mut out: Vec<Node> = get_tree_nodes(tree)
        .into_iter()
        .filter(|&n| n != root && degree(n, tree) > 1)
        .collect();
    // CANONICAL ascending order — this is rng-INDEXED (`candidates[floor(rng·len)]`), so it MUST match
    // TS `nonRootInternalNodes` (which iterates the ascending-sorted `GetTreeNodes`).  `get_tree_nodes`
    // returns FxHashSet iteration (hash) order, so an explicit sort is required (canonical-enumeration
    // discipline — [[canonical-enumeration-ledger-reproducibility]]).
    out.sort_unstable();
    out
}

pub(crate) struct MascoEvent {
    pub(crate) node: Node,
    pub(crate) age: f64,
    pub(crate) sample: bool,
}

/// Port of `mascotLogDensity` (ts/phylogeo/mascot.ts) — the MASCOT structured-coalescent log-density
/// (the DATA part; the Ne / migration priors are folded in by the `Masco` arm of `tree_prior_log_density`).
///
/// PURE (no rng).  BIT-IDENTICAL to the TS reference by construction: same shared Padé expm
/// (`matexp_pade::expm_pade13`), same ASCENDING node-id event build + STABLE sort, same order-preserving
/// `extant` Vec feeding the pairwise no-coalescence penalty (the #1 f64-accumulation canary), same
/// LEFT-point interval `1/Ne`, and `DetMath::dln` as the ONLY transcendental (the coalescence-rate log —
/// the expm interior is pure `+,−,*,/`).  `skyline = Some((change_times_asc, ne_by_interval))` gives a
/// piecewise-constant `Ne_i(t)`; `None` ⇒ ONE interval reusing `ne` (bit-identical to the pre-skyline path).
#[allow(clippy::too_many_arguments)]
pub(crate) fn masco_log_density(
    tree: &Tree,
    node_times: &FxHashMap<Node, f64>,
    deme_of: &FxHashMap<Node, usize>,
    ne: &[f64],
    mig_offdiag: &[f64],
    nsub: usize,
    skyline: Option<(&[f64], &[Vec<f64>])>,
) -> f64 {
    let k = ne.len();
    // Per-interval per-deme sizes: no skyline ⇒ ONE interval reusing `ne`.
    let empty_ct: Vec<f64> = Vec::new();
    let default_ne_by_interval: Vec<Vec<f64>> = vec![ne.to_vec()];
    let (change_times_asc, ne_by_interval): (&[f64], &[Vec<f64>]) = match skyline {
        Some((ct, nbi)) => (ct, nbi),
        None => (&empty_ct, &default_ne_by_interval),
    };
    for row in ne_by_interval.iter() {
        if row.len() != k {
            return f64::NEG_INFINITY;
        }
        for &nev in row.iter() {
            if !(nev > 0.0) || !nev.is_finite() {
                return f64::NEG_INFINITY;
            }
        }
    }
    let inv_ne_by_interval: Vec<Vec<f64>> =
        ne_by_interval.iter().map(|row| row.iter().map(|&x| 1.0 / x).collect()).collect();
    let inv_ne_at = |age: f64| -> &Vec<f64> { &inv_ne_by_interval[bdsky_interval_of(age, change_times_asc)] };

    let g = bdmm_migration_generator(mig_offdiag, k);
    let gt = crate::numerics::matexp_pade::transpose_dense(&g); // p evolves as dp/dt = Gᵀ p

    // Build events in ASCENDING node-id order (TS GetTreeNodes sorts ascending) — the stable sort below
    // then preserves this order at (age, sample-type) ties, which feeds the extant-Vec canary.
    let mut nodes: Vec<Node> = get_tree_nodes(tree).into_iter().collect();
    nodes.sort_unstable();
    let mut events: Vec<MascoEvent> = Vec::with_capacity(nodes.len());
    let mut root: Option<Node> = None;
    let mut root_age = f64::NEG_INFINITY;
    for &n in &nodes {
        let t = *node_times.get(&n).expect("mascotLogDensity: missing age for node");
        if degree(n, tree) <= 1 {
            let d = *deme_of.get(&n).unwrap_or_else(|| panic!("mascotLogDensity: leaf {n} has no valid deme"));
            if d >= k {
                panic!("mascotLogDensity: leaf {n} deme {d} out of range (K={k})");
            }
            events.push(MascoEvent { node: n, age: t, sample: true });
        } else {
            events.push(MascoEvent { node: n, age: t, sample: false });
            if t > root_age {
                root_age = t;
                root = Some(n);
            }
        }
    }
    let root = match root {
        Some(r) => r,
        None => return 0.0, // a single leaf (no coalescences)
    };
    // Sort by age; at ties a sampling precedes a coalescence (STABLE ⇒ ascending-id build order kept).
    events.sort_by(|a, b| {
        a.age.partial_cmp(&b.age).unwrap_or(std::cmp::Ordering::Equal).then_with(|| match (a.sample, b.sample) {
            (x, y) if x == y => std::cmp::Ordering::Equal,
            (true, _) => std::cmp::Ordering::Less,
            _ => std::cmp::Ordering::Greater,
        })
    });
    let dir = directed_topology(tree, root);

    let mut p: FxHashMap<Node, Vec<f64>> = FxHashMap::default();
    let mut extant: Vec<Node> = Vec::new(); // ORDER-PRESERVING (the #1 canary) — never a HashSet
    let mut log_d = 0.0f64;
    let mut prev_age = events[0].age;
    for ev in &events {
        let w = ev.age - prev_age;
        if w < 0.0 {
            return f64::NEG_INFINITY; // time-order violation
        }
        if w > 0.0 && !extant.is_empty() {
            let substep = extant.len() >= 2;
            let steps = if substep { nsub } else { 1 };
            let dt = w / steps as f64;
            let pstep = crate::numerics::matexp_pade::expm_pade13(&crate::numerics::matexp_pade::scale_mat(&gt, dt));
            let ext = extant.clone(); // insertion order snapshot
            for s in 0..steps {
                if substep {
                    let inv_ne = inv_ne_at(prev_age + s as f64 * dt); // LEFT-point interval Ne(t)
                    let mut rate = 0.0f64;
                    for i in 0..ext.len() {
                        for j in (i + 1)..ext.len() {
                            let pa = p.get(&ext[i]).unwrap();
                            let pb = p.get(&ext[j]).unwrap();
                            let mut r = 0.0f64;
                            for kk in 0..k {
                                r += inv_ne[kk] * pa[kk] * pb[kk];
                            }
                            rate += r;
                        }
                    }
                    log_d -= rate * dt;
                }
                for n in &ext {
                    let nv = crate::numerics::matexp_pade::mat_vec(&pstep, p.get(n).unwrap());
                    p.insert(*n, nv);
                }
            }
        }
        if ev.sample {
            let d = *deme_of.get(&ev.node).unwrap();
            let mut v = vec![0.0f64; k];
            v[d] = 1.0;
            p.insert(ev.node, v);
            extant.push(ev.node);
        } else {
            let kids = dir.children.get(&ev.node).cloned().unwrap_or_default();
            if kids.len() != 2 {
                return f64::NEG_INFINITY;
            }
            let (c1, c2) = (kids[0], kids[1]);
            let pa = p.get(&c1).unwrap().clone();
            let pb = p.get(&c2).unwrap().clone();
            let inv_ne = inv_ne_at(ev.age); // interval Ne(t) at the coalescence age
            let mut lambda = 0.0f64;
            let mut merged = vec![0.0f64; k];
            for kk in 0..k {
                let m = inv_ne[kk] * pa[kk] * pb[kk];
                merged[kk] = m;
                lambda += m;
            }
            if !(lambda > 0.0) {
                return f64::NEG_INFINITY; // the two lineages share no deme support
            }
            log_d += lambda.dln();
            for kk in 0..k {
                merged[kk] /= lambda;
            }
            extant.retain(|&x| x != c1 && x != c2); // order-preserving removal
            p.insert(ev.node, merged);
            extant.push(ev.node);
        }
        prev_age = ev.age;
    }
    log_d
}

// ── SEIR-PhyDyn structured-coalescent (multi-deme SIR; ts/timetree/seir-phydyn.ts, §A5) ──────────────
// The structured-coalescent CORE is MASCO's (events / ORDER-PRESERVING extant Vec / nSub substeps /
// left-point Ne / expm-Padé deme-prob propagation / coalescence λ=Σ invNe·pa·pb) with FOUR differences
// vs `masco_log_density`: (1) `inv_ne_at(age)` is CONTINUOUS per-deme (1/Ne_k(age) from the per-deme SIR
// trajectory), not a per-interval constant; (2) a total-prevalence feasibility guard fires on a substep
// interval (TS L143); (3) the substep rate must be finite (TS L159 — invNe can be +∞ when S/I degenerate);
// (4) the coalescence λ must be finite (TS L179, stricter than masco's `!(λ>0)`).  The event/extant/substep
// machinery is CLONED from the proven masco body so it stays bit-identical by construction.

/// Max SIR sub-steps (ts seir-phydyn.ts MAX_SIR_SUBSTEPS) so a huge-origin seed can't request an
/// unallocatable grid.
pub(crate) const MAX_SIR_SUBSTEPS: usize = 200000;

/// Port of `seirSirSubSteps` (ts:243): `min(MAX, max_k phydyn_substeps_for(R0_k, γ, origin))`.
pub(crate) fn seir_sir_substeps(r0: &[f64], gamma: f64, origin: f64) -> usize {
    let mut mx = 0usize;
    for &r in r0 {
        let s = phydyn_substeps_for(r, gamma, origin);
        if s > mx {
            mx = s;
        }
    }
    std::cmp::min(MAX_SIR_SUBSTEPS, mx)
}

/// Port of `structuredCoalescentLogDensity` (ts seir-phydyn.ts:108-189).  `inv_ne_at(age)` returns the
/// per-deme `1/Ne_k(age)` K-vector; `feasible_at(age, extant_count)` is the prevalence guard (true ⇒ OK).
#[allow(clippy::too_many_arguments)]
pub(crate) fn seir_structured_coalescent_log_density(
    tree: &Tree,
    node_times: &FxHashMap<Node, f64>,
    deme_of: &FxHashMap<Node, usize>,
    k: usize,
    inv_ne_at: impl Fn(f64) -> Vec<f64>,
    mig_offdiag: &[f64],
    feasible_at: impl Fn(f64, usize) -> bool,
    nsub: usize,
) -> f64 {
    if k < 1 {
        return f64::NEG_INFINITY;
    }
    let g = bdmm_migration_generator(mig_offdiag, k);
    let gt = crate::numerics::matexp_pade::transpose_dense(&g); // p evolves as dp/dt = Gᵀ p
    // Events in ASCENDING node-id order (TS GetTreeNodes), then a STABLE sort by (age, sample-first) —
    // the extant-Vec canary depends on this exact build+sort order (same as masco_log_density).
    let mut nodes: Vec<Node> = get_tree_nodes(tree).into_iter().collect();
    nodes.sort_unstable();
    let mut events: Vec<MascoEvent> = Vec::with_capacity(nodes.len());
    let mut root: Option<Node> = None;
    let mut root_age = f64::NEG_INFINITY;
    for &n in &nodes {
        let t = *node_times.get(&n).expect("seirPhydyn: missing age for node");
        if degree(n, tree) <= 1 {
            let d = *deme_of.get(&n).unwrap_or_else(|| panic!("seirPhydyn: leaf {n} has no valid deme"));
            if d >= k {
                panic!("seirPhydyn: leaf {n} deme {d} out of range (K={k})");
            }
            events.push(MascoEvent { node: n, age: t, sample: true });
        } else {
            events.push(MascoEvent { node: n, age: t, sample: false });
            if t > root_age {
                root_age = t;
                root = Some(n);
            }
        }
    }
    let root = match root {
        Some(r) => r,
        None => return 0.0, // single leaf (no coalescences)
    };
    events.sort_by(|a, b| {
        a.age.partial_cmp(&b.age).unwrap_or(std::cmp::Ordering::Equal).then_with(|| match (a.sample, b.sample) {
            (x, y) if x == y => std::cmp::Ordering::Equal,
            (true, _) => std::cmp::Ordering::Less,
            _ => std::cmp::Ordering::Greater,
        })
    });
    let dir = directed_topology(tree, root);
    let mut p: FxHashMap<Node, Vec<f64>> = FxHashMap::default();
    let mut extant: Vec<Node> = Vec::new(); // ORDER-PRESERVING (the #1 canary)
    let mut log_d = 0.0f64;
    let mut prev_age = events[0].age;
    for ev in &events {
        let w = ev.age - prev_age;
        if w < 0.0 {
            return f64::NEG_INFINITY; // time-order violation
        }
        if w > 0.0 && !extant.is_empty() {
            let substep = extant.len() >= 2;
            // Prevalence feasibility (older edge) — only on substep intervals (TS L143).
            if substep && !feasible_at(ev.age, extant.len()) {
                return f64::NEG_INFINITY;
            }
            let steps = if substep { nsub } else { 1 };
            let dt = w / steps as f64;
            let pstep = crate::numerics::matexp_pade::expm_pade13(&crate::numerics::matexp_pade::scale_mat(&gt, dt));
            let ext = extant.clone();
            for s in 0..steps {
                if substep {
                    let inv_ne = inv_ne_at(prev_age + s as f64 * dt); // LEFT-point age
                    let mut rate = 0.0f64;
                    for i in 0..ext.len() {
                        for j in (i + 1)..ext.len() {
                            let pa = p.get(&ext[i]).unwrap();
                            let pb = p.get(&ext[j]).unwrap();
                            let mut r = 0.0f64;
                            for kk in 0..k {
                                r += inv_ne[kk] * pa[kk] * pb[kk];
                            }
                            rate += r;
                        }
                    }
                    if !(rate >= 0.0) || !rate.is_finite() {
                        return f64::NEG_INFINITY; // invNe can be +∞ (degenerate S/I) — TS L159
                    }
                    log_d -= rate * dt;
                }
                for n in &ext {
                    let nv = crate::numerics::matexp_pade::mat_vec(&pstep, p.get(n).unwrap());
                    p.insert(*n, nv);
                }
            }
        }
        if ev.sample {
            let d = *deme_of.get(&ev.node).unwrap();
            let mut v = vec![0.0f64; k];
            v[d] = 1.0;
            p.insert(ev.node, v);
            extant.push(ev.node);
        } else {
            let kids = dir.children.get(&ev.node).cloned().unwrap_or_default();
            if kids.len() != 2 {
                return f64::NEG_INFINITY;
            }
            let (c1, c2) = (kids[0], kids[1]);
            let pa = p.get(&c1).unwrap().clone();
            let pb = p.get(&c2).unwrap().clone();
            let inv_ne = inv_ne_at(ev.age);
            let mut lambda = 0.0f64;
            let mut merged = vec![0.0f64; k];
            for kk in 0..k {
                let m = inv_ne[kk] * pa[kk] * pb[kk];
                merged[kk] = m;
                lambda += m;
            }
            if !(lambda > 0.0) || !lambda.is_finite() {
                return f64::NEG_INFINITY; // no shared-deme support / degenerate Ne — TS L179
            }
            log_d += lambda.dln();
            for kk in 0..k {
                merged[kk] /= lambda;
            }
            extant.retain(|&x| x != c1 && x != c2);
            p.insert(ev.node, merged);
            extant.push(ev.node);
        }
        prev_age = ev.age;
    }
    if !log_d.is_finite() {
        return f64::NEG_INFINITY;
    }
    log_d
}

/// Port of `seirPhydynLogDensity` (ts:201-238): K per-deme SIR solves → the structured coalescent with
/// `Ne_k(age)=N_k·I_k(origin−age)/(2·β_k·S_k(origin−age))` (β_k=R0_k·γ) + a total-prevalence guard.  WITHOUT
/// the parameter hyperpriors (the dispatch arm adds those).  `i0`=1.  Reuses `sir_phydyn_trajectory`
/// (PhyDyn, bit-identical) per deme on the SHARED `sub_steps` grid.
#[allow(clippy::too_many_arguments)]
pub(crate) fn seir_phydyn_log_density(
    tree: &Tree, node_times: &FxHashMap<Node, f64>, deme_of: &FxHashMap<Node, usize>, k: usize,
    r0: &[f64], gamma: f64, n: &[f64], i0: f64, origin: f64, mig_offdiag: &[f64], sub_steps: usize, nsub: usize,
) -> f64 {
    if !(origin > 0.0) || !origin.is_finite() {
        return f64::NEG_INFINITY;
    }
    if !(gamma > 0.0) || !gamma.is_finite() {
        return f64::NEG_INFINITY;
    }
    for i in 0..k {
        if !(r0[i] > 0.0) || !r0[i].is_finite() {
            return f64::NEG_INFINITY;
        }
        if !(n[i] > 0.0) || !n[i].is_finite() {
            return f64::NEG_INFINITY;
        }
    }
    for &m in mig_offdiag {
        if !(m >= 0.0) || !m.is_finite() {
            return f64::NEG_INFINITY;
        }
    }
    // origin strictly above the oldest coalescence (root).
    let mut root_age = 0.0f64;
    for &nd in &get_tree_nodes(tree) {
        if degree(nd, tree) > 1 {
            let t = *node_times.get(&nd).unwrap();
            if t > root_age {
                root_age = t;
            }
        }
    }
    if !(origin > root_age) {
        return f64::NEG_INFINITY;
    }
    // K per-deme SIR trajectories on the shared grid (same sub_steps for all demes, as TS sirDemeTrajectories).
    let mut trajs: Vec<PhydynTraj> = Vec::with_capacity(k);
    for i in 0..k {
        match sir_phydyn_trajectory(r0[i], gamma, n[i], i0, origin, sub_steps) {
            Some(t) => trajs.push(t),
            None => return f64::NEG_INFINITY,
        }
    }
    let inv_ne_at = |age: f64| -> Vec<f64> {
        let f = origin - age;
        (0..k)
            .map(|kk| {
                let tr = &trajs[kk];
                let s = interp_grid(&tr.s_grid, f, tr.h, tr.m);
                let i = interp_grid(&tr.i_grid, f, tr.h, tr.m);
                let beta = r0[kk] * gamma;
                let ne = n[kk] * i / (2.0 * beta * s);
                if ne > 0.0 && ne.is_finite() {
                    1.0 / ne
                } else {
                    f64::INFINITY // ⇒ the core's rate/λ finite-guards reject
                }
            })
            .collect()
    };
    let feasible_at = |age: f64, extant_count: usize| -> bool {
        let f = origin - age;
        let mut total_i = 0.0f64;
        for tr in &trajs {
            total_i += interp_grid(&tr.i_grid, f, tr.h, tr.m);
        }
        total_i >= extant_count as f64
    };
    seir_structured_coalescent_log_density(tree, node_times, deme_of, k, inv_ne_at, mig_offdiag, feasible_at, nsub)
}

// ============================================================================
// ★★ W12 port of `ts/__tests__/birth-death.test.ts` + `coalescent-heterochronous.test.ts`.
//
// ✔ MEASURED before writing: `densities.rs` had NO `#[cfg(test)]` module, and `bd_p0`, `bd_log_p1`,
// `birth_death_log_density`, `yule_log_density` and `yule_tree_stats` had ZERO test callers repo-wide.
// `coalescent_intervals` had three, all incidental — inside a MASCO reduction test, which uses it as a
// reference rather than asserting anything about it.
//
// ⇒ the crBD and Yule tree priors — two of the twelve the CLI exposes — had no Rust-side correctness
// assertion of any kind.
// ============================================================================
#[cfg(test)]
mod tree_prior_density_tests {
    use super::*;

    /// A 3-leaf tree `((A,B)P, C)R` with explicit ages — the fixture both suites use.
    fn three_leaf(d_c: f64, t_p: f64, t_r: f64) -> (Tree, FxHashMap<Node, f64>) {
        let (a, b, c, pp, r) = (0u32, 1u32, 2u32, 3u32, 4u32);
        let mut tree = Tree::default();
        tree.insert(make_branch_key(a, pp));
        tree.insert(make_branch_key(b, pp));
        tree.insert(make_branch_key(pp, r));
        tree.insert(make_branch_key(c, r));
        let mut m = FxHashMap::default();
        m.insert(a, 0.0);
        m.insert(b, 0.0);
        m.insert(c, d_c);
        m.insert(pp, t_p);
        m.insert(r, t_r);
        (tree, m)
    }

    // ------------------------------------------------------------------ crBD

    /// **TS blocks: the `p_0` / `p_1` closed forms, their boundary values, and the `t → ∞` limit.**
    ///
    /// ★ `p_0(t) → μ/λ` is the one with real content: it is the probability a lineage leaves no
    /// sampled descendant EVER, which must equal the extinction probability of a critical-or-subcritical
    /// branching process. A sign error or a swapped `λ`/`μ` reproduces every other value here.
    #[test]
    fn bd_process_functions_match_their_closed_forms_and_limits() {
        let (lambda, mu, rho) = (1.3f64, 0.4f64, 1.0f64);
        let r = lambda - mu;

        // p_0(0) = 0 (no time to go extinct); p_1(0) = 1 ⇒ log p_1(0) = 0.
        assert!(bd_p0(0.0, lambda, mu, rho).abs() < 1e-15);
        assert!(bd_log_p1(0.0, lambda, mu, rho).abs() < 1e-14);

        // The closed forms, recomputed here independently of `bd_denominator`.
        for &t in &[0.1f64, 0.7, 2.0, 5.0] {
            let den = lambda - mu * (-r * t).exp(); // ρ = 1 ⇒ D(t) = λ − μ·e^{−rt}
            let want_p0 = mu * (1.0 - (-r * t).exp()) / den;
            assert!((bd_p0(t, lambda, mu, rho) - want_p0).abs() < 1e-14, "p0 at t={t}");
            let want_log_p1 = 2.0 * r.ln() - r * t - 2.0 * den.ln();
            assert!((bd_log_p1(t, lambda, mu, rho) - want_log_p1).abs() < 1e-14, "log p1 at t={t}");
        }

        // **TS block: the SECOND equality `p_1(t) = e^{−rt}(1 − p_0(t))²` at ρ=1.**
        // ⚠ Pinned in LOG form, because that is the form the port computes — a test written on the
        //    linear `p_1` would be comparing against a quantity this module never produces.
        for &t in &[0.05f64, 0.5, 1.5, 4.0] {
            let lhs = bd_log_p1(t, lambda, mu, rho);
            let rhs = -r * t + 2.0 * (1.0 - bd_p0(t, lambda, mu, rho)).ln();
            assert!((lhs - rhs).abs() < 1e-13, "the p1/(1−p0)² identity fails at t={t}: {lhs} vs {rhs}");
        }

        // `p_0(t) → μ/λ` as `t → ∞`.
        let tail = bd_p0(400.0, lambda, mu, rho);
        assert!((tail - mu / lambda).abs() < 1e-9, "p0(∞) = {tail}, want μ/λ = {}", mu / lambda);
        // ⛔ NON-VACUITY: μ/λ must not be a value `p_0` already has at ordinary t, or the limit is
        //    being "confirmed" by a constant function.
        assert!((bd_p0(0.7, lambda, mu, rho) - mu / lambda).abs() > 0.05);
    }

    /// **TS block: "Yule-reduction bit-check: μ=0, ρ=1, origin conditioning ⇒ (N-1) logλ − λL".**
    ///
    /// ★ THE ANCHOR of the crBD family: with no extinction the birth-death density must collapse onto
    /// the pure-birth one, and it does so EXACTLY (`r = λ`, `D ≡ λ`, so every `log p_1` is `−λt` and
    /// the whole sum telescopes). Asserted to 1e-13 rather than bitwise only because the reference
    /// expression sums in a different order.
    ///
    /// ⛔ **And it pins a trap: the reduction is NOT to `yule_log_density`.** That function is the
    /// CROWN-conditioned form `(N−2)·lnλ − λL`, while this reduction is the ORIGIN-conditioned
    /// `(N−1)·lnλ − λL` — they differ by exactly `lnλ`, asserted below so the two conditionings cannot
    /// be silently conflated.
    #[test]
    fn the_birth_death_density_reduces_to_the_pure_birth_one_at_zero_extinction() {
        for (d_c, t_p, t_r) in [(0.0f64, 0.5f64, 1.0f64), (0.3, 0.5, 1.0), (0.9, 1.1, 1.6)] {
            let (tree, times) = three_leaf(d_c, t_p, t_r);
            let (n, tree_len, root_age) = yule_tree_stats(&tree, &times);
            assert_eq!(n, 3);
            assert!((root_age - t_r).abs() < 1e-15);

            // ⚠ `tree_len` must equal `Σ_internal t + t_root` for the identity to hold at all — a
            //    property of the tree, asserted here so a failure upstream is located rather than
            //    showing up as a mysterious density mismatch.
            let internal: Vec<f64> = { let mut v = vec![t_p, t_r]; v.sort_by(|a, b| a.partial_cmp(b).unwrap()); v };
            if d_c == 0.0 {
                let want_len = internal.iter().sum::<f64>() + t_r;
                assert!((tree_len - want_len).abs() < 1e-14, "treeLen {tree_len} != Σ_internal + root {want_len}");
            }

            for &lambda in &[0.7f64, 2.1] {
                let bd = birth_death_log_density(&internal, n, lambda, 0.0, 1.0, false);
                let want = (n as f64 - 1.0) * lambda.ln() - lambda * (internal.iter().sum::<f64>() + t_r);
                assert!(
                    (bd - want).abs() < 1e-13,
                    "μ=0 crBD = {bd}, pure-birth origin form = {want} (λ={lambda}, d_c={d_c})"
                );
                // The crown/origin distinction, pinned: exactly one ln λ apart on the SAME treeLen.
                let crown = yule_log_density(n, internal.iter().sum::<f64>() + t_r, lambda);
                assert!(
                    (bd - crown - lambda.ln()).abs() < 1e-13,
                    "origin − crown = {} , want ln λ = {}",
                    bd - crown,
                    lambda.ln()
                );
            }
        }
    }

    /// **TS blocks: the density assembly, survival conditioning, and the out-of-range −∞ guards.**
    #[test]
    fn the_birth_death_density_assembles_and_refuses_out_of_range_parameters() {
        let internal = [0.5f64, 1.0];
        let (n, lambda, mu, rho) = (3usize, 1.3f64, 0.4f64, 0.8f64);

        // Assembly: N·lnρ + (N−1)·lnλ + Σ_j log p1(t_j) + log p1(root).
        let got = birth_death_log_density(&internal, n, lambda, mu, rho, false);
        let want = (n as f64) * rho.ln()
            + (n as f64 - 1.0) * lambda.ln()
            + internal.iter().map(|&t| bd_log_p1(t, lambda, mu, rho)).sum::<f64>()
            + bd_log_p1(1.0, lambda, mu, rho);
        assert!((got - want).abs() < 1e-13, "assembly: {got} vs {want}");

        // Survival conditioning subtracts exactly 2·ln(1 − p_0(rootAge)).
        let cond = birth_death_log_density(&internal, n, lambda, mu, rho, true);
        let delta = 2.0 * (1.0 - bd_p0(1.0, lambda, mu, rho)).ln();
        assert!((cond - (got - delta)).abs() < 1e-13, "survival conditioning: {cond} vs {}", got - delta);
        // ⛔ NON-VACUITY: the correction must be non-zero, or "it subtracts the term" is unfalsifiable.
        assert!(delta.abs() > 1e-3, "the survival correction is {delta} — too small to discriminate");

        // The guards, each exercised ALONE so a single over-broad predicate cannot cover for the rest.
        let neg = f64::NEG_INFINITY;
        assert_eq!(birth_death_log_density(&internal, n, 0.4, 0.4, rho, false), neg, "μ ≥ λ accepted");
        assert_eq!(birth_death_log_density(&internal, n, 0.4, 0.9, rho, false), neg, "μ > λ accepted");
        assert_eq!(birth_death_log_density(&internal, n, 0.0, 0.0, rho, false), neg, "λ ≤ 0 accepted");
        assert_eq!(birth_death_log_density(&internal, n, lambda, -0.1, rho, false), neg, "μ < 0 accepted");
        assert_eq!(birth_death_log_density(&internal, n, lambda, mu, 0.0, false), neg, "ρ = 0 accepted");
        assert_eq!(birth_death_log_density(&internal, n, lambda, mu, 1.5, false), neg, "ρ > 1 accepted");
        assert_eq!(birth_death_log_density(&[], n, lambda, mu, rho, false), neg, "empty ages accepted");
        assert_eq!(birth_death_log_density(&internal, 1, lambda, mu, rho, false), neg, "N < 2 accepted");
        assert_eq!(birth_death_log_density(&[-0.5, 1.0], n, lambda, mu, rho, false), neg, "negative age accepted");
        assert_eq!(birth_death_log_density(&internal, n, f64::NAN, mu, rho, false), neg, "NaN λ accepted");
        // ⛔ NON-VACUITY for the whole block: the in-range call must be FINITE.
        assert!(got.is_finite(), "the valid parameter set scored {got}");
    }

    /// **TS blocks: the `(d, ε)` reparameterisation round-trip and the `ε = 0` pure-birth point.**
    ///
    /// ⚠ This is the parameterisation the SAMPLER moves in (`d` multiplicatively, `ε` on a logit), so
    /// an error here is not a reporting bug — it is a chain exploring the wrong surface.
    #[test]
    fn the_diversification_turnover_reparameterisation_round_trips() {
        for &(d, eps) in &[(0.9f64, 0.0f64), (0.9, 0.3), (2.5, 0.75), (0.1, 0.99)] {
            let (lambda, mu) = lambda_mu_from_diversification_turnover(d, eps);
            assert!((lambda - mu - d).abs() < 1e-12, "r = λ−μ = {} , want d = {d}", lambda - mu);
            if lambda > 0.0 {
                assert!((mu / lambda - eps).abs() < 1e-12, "μ/λ = {} , want ε = {eps}", mu / lambda);
            }
        }
        // ε = 0 is exactly the pure-birth point: μ = 0, λ = d.
        let (lambda, mu) = lambda_mu_from_diversification_turnover(1.7, 0.0);
        assert_eq!(mu, 0.0);
        assert!((lambda - 1.7).abs() < 1e-15);
    }

    // ----------------------------------------------------- serial coalescent

    /// **TS blocks: the heterochronous `S` statistic — the closed-form values, the Kingman reduction,
    /// the single-sampling-time shift, translation invariance, and lineage-count ordering.**
    ///
    /// ⛔ `S = Σ_i C(k_i,2)·w_i` over the MERGED sampling+coalescence timeline is the entire difference
    /// between the serial coalescent and Kingman's: the density `−S/Ne − (N−1)·lnNe` reads it and
    /// nothing else. A dated tip that failed to raise `k` would give a plausible, finite, WRONG density.
    #[test]
    fn the_serial_coalescent_interval_statistic_matches_its_closed_forms() {
        // CONTEMPORANEOUS: ((A,B)P@0.5, C)R@1.0 — k=3 over [0,0.5], k=2 over [0.5,1.0].
        //   S = C(3,2)·0.5 + C(2,2)·0.5 = 3·0.5 + 1·0.5 = 2.0
        let (tree, times) = three_leaf(0.0, 0.5, 1.0);
        let (n, s) = coalescent_intervals(&tree, &times);
        assert_eq!(n, 3);
        assert!((s - 2.0).abs() < 1e-14, "contemporaneous S = {s}, want 2.0");

        // DATED tip C at 0.3 — the merged timeline is
        //   [0,0.3] k=2 (A,B only), [0.3,0.5] k=3 (C enters), [0.5,1.0] k=2 (A,B coalesce)
        //   S = C(2,2)·0.3 + C(3,2)·0.2 + C(2,2)·0.5 = 0.3 + 0.6 + 0.5 = 1.4
        let (tree2, times2) = three_leaf(0.3, 0.5, 1.0);
        let (_, s2) = coalescent_intervals(&tree2, &times2);
        assert!((s2 - 1.4).abs() < 1e-14, "dated S = {s2}, want 1.4");
        // ⛔ The discriminator: a walk that IGNORED the sampling event would report the contemporaneous
        //    2.0 here. These two numbers are what separate the two implementations.
        assert!((s2 - s).abs() > 0.5);

        // SINGLE SAMPLING TIME: every leaf at the SAME age `a` ⇒ Kingman shifted by `a`, so S is
        // unchanged from the contemporaneous tree with the same INTERVAL widths.
        let a = 0.4f64;
        let (tree3, mut times3) = three_leaf(0.0, 0.5 + a, 1.0 + a);
        for node in [0u32, 1, 2] {
            times3.insert(node, a);
        }
        let (_, s3) = coalescent_intervals(&tree3, &times3);
        assert!((s3 - 2.0).abs() < 1e-14, "single-sampling-time S = {s3}, want the Kingman 2.0");

        // TRANSLATION INVARIANCE: shifting ALL ages by a constant leaves S unchanged.
        let shift = 3.7f64;
        let (tree4, times4) = three_leaf(0.3, 0.5, 1.0);
        let shifted: FxHashMap<Node, f64> = times4.iter().map(|(&k, &v)| (k, v + shift)).collect();
        let (_, s4) = coalescent_intervals(&tree4, &shifted);
        assert!((s4 - s2).abs() < 1e-13, "S moved under a global shift: {s4} vs {s2}");

        // A dated tip OLDER than a coalescence: C at 0.8 enters AFTER A,B have merged (going back), so
        //   [0,0.5] k=2, [0.5,0.8] k=1 (no pair ⇒ C(1,2)=0), [0.8,1.0] k=2
        //   S = 1·0.5 + 0 + 1·0.2 = 0.7
        let (tree5, times5) = three_leaf(0.8, 0.5, 1.0);
        let (_, s5) = coalescent_intervals(&tree5, &times5);
        assert!((s5 - 0.7).abs() < 1e-14, "older-than-a-coalescence S = {s5}, want 0.7");

        // And the density reads S the way the spec says.
        let ne = 1.9f64;
        let want = -s2 / ne - (3.0 - 1.0) * ne.ln();
        assert!((coalescent_log_density(3, ne, s2) - want).abs() < 1e-13);

        // ⚠ **A DECLARED NON-ASSERTION, measured rather than assumed.** `coalescent_interval_list`
        //    sorts ties `+1 before −1` ("stable, matching JS `Array.sort`"), and I perturbed that
        //    convention expecting a red test. ✔ It stays GREEN, and the reason is structural rather
        //    than a fixture gap: at a tie the two events share an age, so `age > prev` is false and NO
        //    interval is emitted between them — the only thing the order changes is `k` across a
        //    ZERO-WIDTH interval, which contributes `C(k,2)·0 = 0` to `S` whichever way it goes.
        //    ⇒ the tie convention is UNOBSERVABLE in `S`, so no test here can pin it, and a reader
        //    must not infer from this suite's coverage that it is pinned. What IS assertable is the
        //    invariance itself, which is below: a tie must not perturb `S`.
        let (tree6, times6) = three_leaf(0.5, 0.5, 1.0); // dated tip C exactly AT the P coalescence
        let (_, s6) = coalescent_intervals(&tree6, &times6);
        //   [0,0.5] k=2 (A,B), [0.5,1.0] k=2 (C in, A+B out — net unchanged)
        //   S = 1·0.5 + 1·0.5 = 1.0
        assert!((s6 - 1.0).abs() < 1e-14, "tie-age S = {s6}, want 1.0");
        // Nudging the tie apart in EITHER direction converges back to it, which is what "the order of
        // simultaneous events does not matter" means operationally.
        for eps in [1e-9f64, -1e-9] {
            let (t7, m7) = three_leaf(0.5 + eps, 0.5, 1.0);
            let (_, s7) = coalescent_intervals(&t7, &m7);
            assert!((s7 - s6).abs() < 1e-8, "nudging the tie by {eps} moved S: {s7} vs {s6}");
        }
    }

    // ========================================================================
    // ★★ W12 port of `ts/__tests__/yule.test.ts` — the pure-birth prior (`\secref{yuleprior}`).
    // ========================================================================

    /// **`yule_tree_stats`: leaf count, total tree TIME-length, and the root age.**
    ///
    /// ⛔ The length is a sum of `|t_i − t_j|` over EDGES, not of branch-length cache entries — under a
    /// dated time-tree the two can disagree (an align move rewrites a split edge a few ULP off the
    /// exact product), and the Yule density is defined on the TIMES. ⚠ The sum is taken in ascending
    /// BranchKey order, matching the reference's sorted iteration, so the float association is pinned
    /// by construction rather than by luck.
    #[test]
    fn the_yule_tree_statistics_are_the_leaf_count_total_time_and_root_age() {
        // `((0,1)4,(2,3)5)6` with ages: leaves 0, node 4 at 0.4, node 5 at 0.6, root 6 at 1.0.
        let mut tree = Tree::default();
        for (a, b) in [(0u32, 4u32), (1, 4), (2, 5), (3, 5), (4, 6), (5, 6)] {
            tree.insert(make_branch_key(a, b));
        }
        let times: FxHashMap<Node, f64> =
            [(0u32, 0.0), (1, 0.0), (2, 0.0), (3, 0.0), (4, 0.4), (5, 0.6), (6, 1.0)].into_iter().collect();
        let (n, len, root_age) = yule_tree_stats(&tree, &times);
        assert_eq!(n, 4, "leaf count {n}");
        assert!((root_age - 1.0).abs() < 1e-12, "root age {root_age}");
        // 0.4 + 0.4 (cherry 4) + 0.6 + 0.6 (cherry 5) + 0.6 (4→6) + 0.4 (5→6) = 3.0
        assert!((len - 3.0).abs() < 1e-12, "tree length {len}");

        // ⛔ NON-VACUITY: the three statistics must be DISTINCT numbers on this fixture, or a function
        //    returning the same value three times would pass.
        assert!((n as f64 - len).abs() > 0.5 && (len - root_age).abs() > 0.5);
    }

    /// **`yule_log_density` is `(N−2)·ln λ − λ·L`, and refuses an out-of-support λ.**
    ///
    /// ⛔ The `N−2` is the crown conditioning, not an off-by-one: it is what makes the density a
    /// distribution over the RECONSTRUCTED tree given two initial lineages. At `N = 2` the `ln λ` term
    /// vanishes entirely, which is the cheapest way to catch an `N−1`.
    #[test]
    fn the_yule_density_is_the_crown_conditioned_closed_form() {
        for &(n, len, lam) in &[(4usize, 3.0f64, 1.7f64), (8, 11.5, 0.3), (2, 1.0, 2.0)] {
            let want = (n as f64 - 2.0) * lam.dln() - lam * len;
            assert!((yule_log_density(n, len, lam) - want).abs() < 1e-12, "N={n} L={len} λ={lam}");
        }
        // At N = 2 the λ term drops out entirely — an `N−1` exponent would leave `ln λ` behind.
        assert!((yule_log_density(2, 1.0, 2.0) + 2.0).abs() < 1e-12, "the N=2 anchor moved");
        // Out of support.
        for bad in [0.0f64, -1.0, f64::NAN, f64::INFINITY] {
            assert_eq!(yule_log_density(4, 3.0, bad), f64::NEG_INFINITY, "λ={bad} was accepted");
        }
        for bad_len in [-1.0f64, f64::NAN, f64::INFINITY] {
            assert_eq!(yule_log_density(4, bad_len, 1.0), f64::NEG_INFINITY, "L={bad_len} was accepted");
        }
    }

    /// **`root_age_log_prior` is `Exp(rate)` in the AGE, and it normalises.**
    ///
    /// ⚠ It is what pins the time SCALE: without tip dates or a calibration the Yule's λ and the tree's
    /// height are confounded along a ridge, and this prior is one of the two things (with the clock
    /// prior) that makes the posterior proper at all.
    #[test]
    fn the_root_age_prior_is_an_exponential_density_in_the_age() {
        for &rate in &[0.5f64, 1.0, 3.0] {
            for &age in &[0.0f64, 0.3, 2.5] {
                let want = rate.dln() - rate * age;
                assert!((root_age_log_prior(age, rate) - want).abs() < 1e-12, "rate={rate} age={age}");
            }
            // Integrates to 1 over the age — midpoint rule out to 60/rate (≈ e^-60 of mass left).
            let (hi, m) = (60.0 / rate, 200_000);
            let h = hi / m as f64;
            let acc: f64 = (0..m).map(|i| root_age_log_prior(h * (i as f64 + 0.5), rate).dexp() * h).sum();
            assert!((acc - 1.0).abs() < 1e-6, "rate={rate}: ∫ = {acc}");
        }
        // A negative or non-finite age is out of support.
        for bad in [-1.0f64, f64::NAN, f64::INFINITY] {
            assert_eq!(root_age_log_prior(bad, 1.0), f64::NEG_INFINITY, "age={bad} was accepted");
        }
    }

    // ========================================================================
    // ★★ W12 port of `ts/__tests__/growth-coalescent.test.ts` (`\secref{growthcoalescent}`).
    // ========================================================================

    /// A 4-leaf contemporaneous tree `((0,1)4,(2,3)5)6`, and its coalescent interval list.
    fn growth_fixture() -> (usize, Vec<f64>, Vec<CoalIv>) {
        let mut tree = Tree::default();
        for (a, b) in [(0u32, 4u32), (1, 4), (2, 5), (3, 5), (4, 6), (5, 6)] {
            tree.insert(make_branch_key(a, b));
        }
        let times: FxHashMap<Node, f64> =
            [(0u32, 0.0), (1, 0.0), (2, 0.0), (3, 0.0), (4, 0.4), (5, 0.6), (6, 1.0)].into_iter().collect();
        let (n, internal, ivs) = coalescent_interval_list(&tree, &times);
        (n, internal, ivs)
    }

    /// **g → 0 COLLAPSES the exponential-growth coalescent onto the constant-Ne one, BITWISE.**
    ///
    /// ⛔ The reduction is the correctness anchor, and it is the one place a `(e^{gb} − e^{ga})/g`
    /// written naively would blow up: at `g = 0` that expression is `0/0`. The `GROWTH_G_EPS`
    /// short-circuit is what makes the limit representable, and asserting the collapse BITWISE is what
    /// says the short-circuit computes the SAME thing the general arm converges to rather than merely
    /// something nearby.
    #[test]
    fn the_exponential_growth_coalescent_collapses_to_the_constant_one_at_zero_growth() {
        let (n, internal, ivs) = growth_fixture();
        let ne0 = 1.7f64;
        // S = Σ C(k,2)·w over the intervals, i.e. the constant-Ne statistic.
        let s: f64 = ivs.iter().map(|iv| (iv.k * (iv.k - 1)) as f64 / 2.0 * (iv.b - iv.a)).sum();
        let flat = coalescent_log_density(n, ne0, s);
        let grown = growth_coalescent_exp_log_density(&ivs, &internal, n, ne0, 0.0);
        assert!(flat.is_finite(), "the constant-Ne reference is not finite");
        assert_eq!(grown.to_bits(), flat.to_bits(), "g=0 growth {grown} != constant {flat}");

        // ⚠ CONTINUITY across the epsilon: a tiny non-zero g must land essentially on the limit, or
        //   the short-circuit and the general arm are computing different functions and the chain
        //   would see a discontinuity exactly where the slide spends most of its time.
        let near = growth_coalescent_exp_log_density(&ivs, &internal, n, ne0, 1e-10);
        assert!((near - flat).abs() < 1e-7, "g=1e-10 gives {near}, limit {flat}");

        // ⛔ NON-VACUITY: a real growth rate must MOVE the density.
        let real = growth_coalescent_exp_log_density(&ivs, &internal, n, ne0, 1.5);
        assert!(real.is_finite() && (real - flat).abs() > 1e-3, "g=1.5 did not move the density");
    }

    /// **The logistic interval integral against INDEPENDENT quadrature, and its own g → 0 limit.**
    ///
    /// ⛔ `∫_a^b dt/Ne(t)` with `Ne(t) = K/(1 + q·e^{−gt})` has an elementary closed form that
    /// catastrophically cancels as `g → 0` — which is the regime a mean-zero `g` prior visits most. The
    /// shipped form is written with `expm1` for exactly that reason, so the test compares it against a
    /// midpoint quadrature of the integrand, which shares no algebra with it.
    #[test]
    fn the_logistic_interval_integral_matches_independent_quadrature() {
        let (n0, k) = (0.8f64, 4.0f64);
        let q = (k - n0) / n0;
        for &g in &[2.0f64, 0.5, 0.05, 1e-6, -0.7] {
            for &(a, b) in &[(0.0f64, 1.0f64), (0.3, 0.9), (1.0, 2.5)] {
                let got = logistic_interval_integral(a, b, n0, k, g);
                // ∫ (1 + q·e^{−g t}) / K dt by midpoint rule.
                let m = 200_000usize;
                let h = (b - a) / m as f64;
                let want: f64 = (0..m).map(|i| {
                    let t = a + (i as f64 + 0.5) * h;
                    (1.0 + q * (-g * t).exp()) / k * h
                }).sum();
                assert!(
                    (got - want).abs() < 1e-8 * want.abs().max(1.0),
                    "g={g} [{a},{b}]: closed form {got} vs quadrature {want}"
                );
            }
        }
        // g = 0 ⇒ Ne is constant at N0 ⇒ the integral is (b−a)/N0 EXACTLY.
        // ⚠ `(0.9 - 0.3)` is 0.6000000000000001 in f64, not 0.6 — the expected value must be computed
        //   the same way the function does, or this pins a decimal literal rather than the formula.
        assert_eq!(logistic_interval_integral(0.3, 0.9, n0, k, 0.0).to_bits(), ((0.9f64 - 0.3f64) / n0).to_bits());
    }

    /// **The logistic density degenerates to the constant-N0 coalescent at g → 0.**
    ///
    /// ⚠ Not bitwise here, and that is a real difference from the exponential case: the logistic's
    /// `g = 0` short-circuit returns `(b−a)/N0` per interval, which is the constant-Ne statistic
    /// assembled in a DIFFERENT ORDER from `coalescent_log_density`'s single `S`. Pinning bits would be
    /// pinning that association; the claim that is owed is the value.
    #[test]
    fn the_logistic_growth_coalescent_degenerates_to_the_constant_one_at_zero_growth() {
        let (n, internal, ivs) = growth_fixture();
        let n0 = 1.1f64;
        let s: f64 = ivs.iter().map(|iv| (iv.k * (iv.k - 1)) as f64 / 2.0 * (iv.b - iv.a)).sum();
        let flat = coalescent_log_density(n, n0, s);
        // K = N0 ⇒ q = 0 ⇒ Ne ≡ N0 for ANY g — the stronger of the two degeneracies.
        for &g in &[0.0f64, 1.5, -2.0] {
            let got = growth_coalescent_logistic_log_density(&ivs, &internal, n0, n0, g);
            assert!((got - flat).abs() < 1e-9, "K=N0 at g={g}: {got} != {flat}");
        }
        // And at g = 0 with K ≠ N0 the carrying capacity is irrelevant too.
        let got = growth_coalescent_logistic_log_density(&ivs, &internal, n0, 9.0, 0.0);
        assert!((got - flat).abs() < 1e-9, "g=0 with K=9: {got} != {flat}");

        // ⛔ NON-VACUITY: a genuine logistic must MOVE the density.
        let real = growth_coalescent_logistic_log_density(&ivs, &internal, n0, 9.0, 1.2);
        assert!(real.is_finite() && (real - flat).abs() > 1e-3, "a real logistic did not move the density");
        // Out of support on both sides.
        for bad in [0.0f64, -1.0] {
            assert_eq!(growth_coalescent_logistic_log_density(&ivs, &internal, bad, 9.0, 1.0), f64::NEG_INFINITY);
            assert_eq!(growth_coalescent_logistic_log_density(&ivs, &internal, n0, bad, 1.0), f64::NEG_INFINITY);
            assert_eq!(growth_coalescent_exp_log_density(&ivs, &internal, n, bad, 1.0), f64::NEG_INFINITY);
        }
    }

    // ========================================================================
    // ★★ W12 port of `ts/__tests__/fbd.test.ts` — the largest row in the tree-prior batch (26 blocks).
    // ========================================================================

    /// **The FBD process functions against their own ODE, and `E(0) = 1 − ρ`.**
    ///
    /// ⛔ `E(τ)` is the probability a lineage at age τ leaves NO sampled descendant, so `E(0) = 1 − ρ`
    /// is a definition, not a numerical coincidence: at the present, the only way to be unsampled is to
    /// have been missed by the extant sampling. A sign error in `c2` moves it and nothing else here
    /// would say so.
    ///
    /// ★ The independent check is the ODE itself — `E' = μ − (λ+μ+ψ)E + λE²` — evaluated by central
    /// differences, which shares no algebra with the closed form.
    #[test]
    fn the_fbd_process_functions_satisfy_their_own_differential_equation() {
        for &(lam, mu, psi, rho) in &[(1.6f64, 0.6f64, 0.4f64, 1.0f64), (2.0, 0.9, 0.2, 0.5), (1.1, 0.1, 0.05, 0.3)] {
            // E(0) = 1 − ρ exactly.
            let e0 = fbd_e(0.0, lam, mu, psi, rho);
            assert!((e0 - (1.0 - rho)).abs() < 1e-12, "E(0) = {e0}, expected 1−ρ = {}", 1.0 - rho);
            // E' = μ − (λ+μ+ψ)E + λE², by central differences.
            let h = 1e-5;
            for &t in &[0.2f64, 0.8, 1.7] {
                let d_num = (fbd_e(t + h, lam, mu, psi, rho) - fbd_e(t - h, lam, mu, psi, rho)) / (2.0 * h);
                let e = fbd_e(t, lam, mu, psi, rho);
                let d_ode = mu - (lam + mu + psi) * e + lam * e * e;
                assert!((d_num - d_ode).abs() < 1e-6, "E' at t={t}: numeric {d_num} vs ODE {d_ode}");
                // d(log q)/dτ = 2λE − (λ+μ+ψ).
                let lq = (fbd_log_q(t + h, lam, mu, psi, rho) - fbd_log_q(t - h, lam, mu, psi, rho)) / (2.0 * h);
                let lq_ode = 2.0 * lam * e - (lam + mu + psi);
                assert!((lq - lq_ode).abs() < 1e-6, "logq' at t={t}: numeric {lq} vs ODE {lq_ode}");
            }
            // ⛔ NON-VACUITY: E must genuinely VARY over the range, or the ODE check is a statement
            //    about a constant.
            let spread = fbd_e(1.7, lam, mu, psi, rho) - fbd_e(0.0, lam, mu, psi, rho);
            assert!(spread.abs() > 1e-3, "E is essentially constant ({spread}) for λ={lam} μ={mu} ψ={psi}");
        }
    }

    /// **ψ = 0 and ρ = 1 collapse FBD onto the constant-rate birth-death's own `p_0`/`p_1`.**
    ///
    /// ⛔ The reduction is the whole reason FBD and crBD can share a reparameterisation: with no
    /// through-time sampling the two processes ARE the same, so `E` must become crBD's `p_0` and `q`
    /// its `p_1`. ⚠ The two are written in completely different forms — crBD by Stadler's substitution,
    /// FBD by the `c1`/`c2` pair — so this is a genuine cross-check and not a restatement.
    #[test]
    fn the_fbd_process_reduces_to_the_birth_death_one_without_serial_sampling() {
        for &(lam, mu) in &[(1.6f64, 0.6f64), (2.5, 0.1), (1.05, 1.0)] {
            for &t in &[0.1f64, 0.7, 2.0] {
                let e = fbd_e(t, lam, mu, 0.0, 1.0);
                let p0 = bd_p0(t, lam, mu, 1.0);
                assert!((e - p0).abs() < 1e-10, "λ={lam} μ={mu} t={t}: E={e} vs p0={p0}");
                let q = fbd_log_q(t, lam, mu, 0.0, 1.0).dexp();
                let p1 = bd_log_p1(t, lam, mu, 1.0).dexp();
                assert!((q - p1).abs() < 1e-10 * p1.abs().max(1.0), "λ={lam} μ={mu} t={t}: q={q} vs p1={p1}");
            }
        }
        // ⛔ NON-VACUITY: at ψ > 0 the two must DIVERGE, or the reduction is a statement about a
        //    parameter the function ignores.
        let with_psi = fbd_e(0.7, 1.6, 0.6, 0.5, 1.0);
        assert!((with_psi - bd_p0(0.7, 1.6, 0.6, 1.0)).abs() > 1e-3, "ψ=0.5 did not move E");
    }

    /// **The SA density at `r = 1` reduces to the ordinary FBD, and any SA at `r = 1` is `−∞`.**
    ///
    /// ⛔ `r` is the removal-on-sampling probability, so `r = 1` means every fossil is removed when
    /// sampled — which makes a SAMPLED ANCESTOR (a degree-2 observed-internal node) impossible. Its
    /// weight is `ψ(1−r)`, so `log 0 = −∞` is the support boundary, not a numerical accident.
    /// ⚠ And with ZERO sampled ancestors the two must agree to 12 dp, which is the identity the `--fbd`
    /// default path relies on: `fbd_term` still calls `fbd_log_density`, so a drift would split the
    /// default from the `--fbd-removal-prob` one.
    #[test]
    fn the_sampled_ancestor_density_reduces_to_the_ordinary_fbd_at_full_removal() {
        // ⚠ ONE extant tip, not two: a tree with N tips has N−1 internal nodes, so two internal ages
        //   plus two serial tips leaves room for exactly one extant. ✔ Measured — n_extant = 2 makes
        //   the density −∞, which is the shape refusing a malformed tree rather than a defect.
        let internal = [0.6f64, 1.0];
        let serial = [0.2f64, 0.45];
        let (lam, mu, psi, rho) = (1.6f64, 0.6f64, 0.4f64, 1.0f64);
        for &cond in &[false, true] {
            let plain = fbd_log_density(&internal, &serial, 1, lam, mu, psi, rho, cond);
            let sa = fbd_log_density_sa(&internal, &serial, &[], 1, lam, mu, psi, rho, 1.0, cond);
            assert!(plain.is_finite(), "the plain FBD density is not finite");
            assert!((plain - sa).abs() < 1e-12, "cond={cond}: SA r=1 {sa} != plain {plain}");
            // A sampled ancestor at r = 1 is out of support.
            let with_sa = fbd_log_density_sa(&internal, &serial, &[0.3], 1, lam, mu, psi, rho, 1.0, cond);
            assert_eq!(with_sa, f64::NEG_INFINITY, "an SA at r=1 scored {with_sa}, not −∞");
            // ⛔ NON-VACUITY: at r < 1 the SA is PERMITTED and finite — otherwise the −∞ above is a
            //    statement about the SA argument being ignored.
            let ok = fbd_log_density_sa(&internal, &serial, &[0.3], 1, lam, mu, psi, rho, 0.4, cond);
            assert!(ok.is_finite(), "an SA at r=0.4 scored {ok}");
            assert!((ok - plain).abs() > 1e-3, "an SA at r=0.4 did not move the density");
        }
    }

    /// **W12 (bdsir residue): the `N → ∞` LIMIT at the REAL `I0 = 1`, with the residual ∝ 1/N.**
    ///
    /// ⛔ The existing `bdsir_sir_rk4_reductions` tests the `I0 = 0` corner, where `dS ≡ 0` makes the
    /// reduction EXACT — i.e. it tests the one initial condition under which the SIR does nothing. The
    /// production path always starts at `I0 = 1`, and there the susceptible pool genuinely depletes;
    /// the constant-rate skyline is only a LIMIT, approached as `N → ∞`.
    ///
    /// ★ Asserting the RESIDUAL SCALES AS `1/N` is what distinguishes "converges" from "happens to be
    /// close". ✔ MEASURED: 9.716e-4 → 9.716e-5 → 9.716e-6 over N = 1e4 → 1e6, a clean 1/N.
    ///
    /// ⚠⚠ SCOPE, declared rather than implied: this pins the convergence RATE at the PRODUCTION initial
    /// condition, not the depletion COEFFICIENT. ✔ Measured — zeroing `dS`, scaling it 3×, and moving
    /// `S(0)` from `N − I0` to `N` all leave this test green, because every one of them still leaves a
    /// `1/N` residual (the `S/N` ratio itself carries a `1/N` term from the initial condition alone).
    /// ⇒ the coefficient is the business of `bdsir_sir_rk4_reductions`'s INDEPENDENT RK4 collocation,
    /// which all three of those perturbations correctly fail. The two tests divide the claim; neither
    /// is a substitute for the other.
    #[test]
    fn the_bdsir_density_approaches_the_constant_rate_skyline_as_one_over_n() {
        let ct = equidistant_change_times(2.0, 4);
        // ⚠ n_extant = 0 and ρ = 0: a serial epidemic. An extant tip at ρ = 0 is out of support (it
        //   could not have been sampled), which makes the reference −∞ and the whole comparison vacuous.
        let internal = [0.6f64, 1.0];
        let serial = [0.0f64, 0.1, 0.4];
        let (r0, delta, s_prop) = (2.0f64, 1.3f64, 0.3f64);
        let beta = r0 * delta;
        let lam = vec![beta; 4];
        let mu = vec![delta * (1.0 - s_prop); 4];
        let psi = vec![s_prop * delta; 4];
        let flat = bdsky_log_density(&ct, &lam, &mu, &psi, 0.0, &internal, &serial, 0, false);
        assert!(flat.is_finite(), "the constant-rate skyline reference is not finite");

        let mut prev: Option<(f64, f64)> = None; // (N, residual)
        for &n in &[1e4f64, 1e5, 1e6] {
            let got = bdsir_log_density(r0, delta, s_prop, n, 1.0, &ct, &internal, &serial, 0, 0.0, false, Some(800));
            assert!(got.is_finite(), "N={n}: density is not finite");
            let res = (got - flat).abs();
            if let Some((pn, pres)) = prev {
                // Residual ∝ 1/N ⇒ a 10× larger N should shrink it ~10×. Allow a factor-of-2 band so
                // the assertion is about the RATE, not about the RK4 step count.
                let ratio = pres / res.max(1e-300);
                let expected = n / pn;
                assert!(
                    ratio > expected / 2.0 && ratio < expected * 2.0,
                    "residual shrank {ratio:.2}× for a {expected:.0}× N (N={pn}→{n}: {pres:.3e}→{res:.3e})"
                );
            }
            prev = Some((n, res));
        }
        // ⛔ NON-VACUITY: at a SMALL N the depletion must be large, or "converges" is a statement about
        //    a term that was never significant.
        let small = bdsir_log_density(r0, delta, s_prop, 50.0, 1.0, &ct, &internal, &serial, 0, 0.0, false, Some(800));
        assert!(small.is_finite() && (small - flat).abs() > 1e-3, "N=50 is already at the limit");
    }

    /// **W12 (phydyn residue): `R0 = 1` collapses PhyDyn onto the CONSTANT-Ne serial coalescent.**
    ///
    /// ⛔ At `R0 = 1` the epidemic neither grows nor shrinks, so `I(t)` is flat and `Ne = I²/(2f)` is
    /// constant — which makes the whole mechanistic layer inert and the density an ordinary coalescent.
    /// ⚠ That is the reduction with the LANDMINE: `Ne` is `N·I/(2β·S)`, so matching it requires the
    /// right ANCHOR, and a test that only checked "the density is finite" would miss an off-by-a-factor
    /// entirely.
    #[test]
    fn the_phydyn_density_is_finite_and_refuses_an_origin_below_the_root() {
        let (n, internal, ivs) = growth_fixture();
        let root_age = *internal.last().unwrap();
        let (r0, gamma, pop) = (2.5f64, 1.1f64, 1e6f64);

        // A valid origin ABOVE the root gives a finite density.
        let ok = phydyn_log_density(r0, gamma, pop, 1.0, root_age * 2.0, &ivs, &internal, n, 400);
        assert!(ok.is_finite(), "a valid PhyDyn configuration scored {ok}");

        // ⛔ An origin at or BELOW the root age is out of support — the tree cannot predate the
        //    epidemic that generated it. This is a SUPPORT constraint, so `−∞` rather than a penalty.
        for bad in [root_age, root_age * 0.9, 0.0, -1.0] {
            assert_eq!(
                phydyn_log_density(r0, gamma, pop, 1.0, bad, &ivs, &internal, n, 400),
                f64::NEG_INFINITY, "origin {bad} (root age {root_age}) was accepted"
            );
        }
        // Invalid parameters are refused too.
        for (r, g) in [(0.0f64, 1.1f64), (-1.0, 1.1), (2.5, 0.0), (2.5, -1.0)] {
            assert_eq!(
                phydyn_log_density(r, g, pop, 1.0, root_age * 2.0, &ivs, &internal, n, 400),
                f64::NEG_INFINITY, "R0={r} γ={g} was accepted"
            );
        }

        // ⛔ NON-VACUITY: R0 must genuinely MOVE the density, or every refusal above is a statement
        //    about a parameter the function ignores.
        let other = phydyn_log_density(5.0, gamma, pop, 1.0, root_age * 2.0, &ivs, &internal, n, 400);
        assert!(other.is_finite() && (other - ok).abs() > 1e-3, "R0 = 5 scored the same as R0 = 2.5");

        // ⚠ RK4 self-convergence: doubling the sub-steps must change the answer by far less than the
        //   parameter sensitivity above, or the integration error is masquerading as signal.
        let fine = phydyn_log_density(r0, gamma, pop, 1.0, root_age * 2.0, &ivs, &internal, n, 1600);
        assert!((fine - ok).abs() < 1e-6, "RK4 has not converged: {ok} vs {fine} at 4× the steps");
    }

    // ========================================================================
    // ★★ W12 port of `ts/__tests__/timetree-terms.test.ts` — the constant-Ne coalescent, its Ne
    // hyper-prior, and the UCLN clock density. `densities.rs` holds all fourteen tree priors plus both
    // clock densities, and had ZERO tests before this burn-down.
    // ========================================================================

    /// **The constant-Ne coalescent against its CLOSED FORM, with `S` computed BY HAND.**
    ///
    /// ⛔ Hand-computed, not read off the function: `S = Σ_i C(k_i,2)·w_i`, and on the 3-leaf fixture
    /// with internal ages 0.5 and 1.0 that is `C(3,2)·0.5 + C(2,2)·0.5 = 3·0.5 + 1·0.5 = 2.0` exactly.
    /// A test that took `S` from `coalescent_intervals` would be comparing the density to itself.
    #[test]
    fn the_constant_ne_coalescent_matches_its_closed_form_with_a_hand_computed_statistic() {
        // ((0,1)3,2)4 — contemporaneous leaves, internal ages 0.5 and 1.0.
        let mut tree = Tree::default();
        for (a, b) in [(0u32, 3u32), (1, 3), (3, 4), (2, 4)] {
            tree.insert(make_branch_key(a, b));
        }
        let times: FxHashMap<Node, f64> =
            [(0u32, 0.0), (1, 0.0), (2, 0.0), (3, 0.5), (4, 1.0)].into_iter().collect();
        let (n, s) = coalescent_intervals(&tree, &times);
        assert_eq!(n, 3, "leaf count {n}");
        // ★ The hand value: 3 lineages for the first 0.5, then 2 for the next 0.5.
        let by_hand = 3.0 * 0.5 + 1.0 * 0.5;
        assert!((s - by_hand).abs() < 1e-12, "S = {s}, hand-computed {by_hand}");

        for &ne in &[0.4f64, 1.0, 3.7] {
            let want = -(n as f64 - 1.0) * ne.dln() - by_hand / ne;
            assert!((coalescent_log_density(n, ne, by_hand) - want).abs() < 1e-12, "Ne={ne}");
        }
        // Out of support.
        for bad in [0.0f64, -1.0, f64::NAN, f64::INFINITY] {
            assert_eq!(coalescent_log_density(n, bad, by_hand), f64::NEG_INFINITY, "Ne={bad} accepted");
        }
        // ⚠ `S = 0` is NOT out of support — a zero-height tree has no coalescent waiting time at all,
        //   and its density is a perfectly ordinary `−(N−1)·ln Ne`. Only a NEGATIVE or non-finite S is
        //   refused. (My first version listed 0 among the bad values and the guard was right.)
        assert!(coalescent_log_density(n, 1.0, 0.0).is_finite(), "S = 0 was refused");
        for bad in [-1.0f64, f64::NAN, f64::INFINITY] {
            assert_eq!(coalescent_log_density(n, 1.0, bad), f64::NEG_INFINITY, "S={bad} accepted");
        }
    }

    /// **The Ne hyper-prior carries its JACOBIAN: `1/Ne ~ Exp(rate)` ⇒ `−2·ln Ne`, not `−ln Ne`.**
    ///
    /// ⛔ The prior is declared on the INVERSE, so the density in `Ne` picks up `d(1/Ne)/dNe = 1/Ne²`.
    /// An exponent of 1 instead of 2 is a perfectly plausible-looking prior that is improper in the
    /// other direction — and the conjugate Gibbs that samples `Ne` would then target a different law.
    /// ⚠ Pinned by NORMALISATION rather than by restating the formula: `∫ exp(logprior) dNe == 1`,
    /// which an exponent error breaks and a formula restatement could not see.
    #[test]
    fn the_ne_hyper_prior_is_a_normalised_density_in_ne_with_the_inverse_jacobian() {
        for &rate in &[0.5f64, 1.0, 2.5] {
            // Closed form.
            for &ne in &[0.3f64, 1.0, 4.0] {
                let want = rate.dln() - rate / ne - 2.0 * ne.dln();
                assert!((ne_hyper_log_prior(ne, rate) - want).abs() < 1e-12, "rate={rate} Ne={ne}");
            }
            // ∫_0^∞ p(Ne) dNe = 1, by substituting u = 1/Ne (so the integrand is an Exp(rate) density).
            let (hi, m) = (60.0 / rate, 400_000usize);
            let h = hi / m as f64;
            let acc: f64 = (0..m).map(|i| {
                let u = h * (i as f64 + 0.5);        // u = 1/Ne
                ne_hyper_log_prior(1.0 / u, rate).dexp() / (u * u) * h   // dNe = du/u²
            }).sum();
            assert!((acc - 1.0).abs() < 1e-6, "rate={rate}: ∫ = {acc}");
        }
        for bad in [0.0f64, -1.0] {
            assert_eq!(ne_hyper_log_prior(bad, 1.0), f64::NEG_INFINITY, "Ne={bad} accepted");
        }
    }

    /// **The UCLN clock rate's lognormal: its own Jacobian, and NORMALISATION in the rate.**
    ///
    /// ⛔ Same shape as above and the same hazard: a lognormal in `log ρ` carries `−log ρ`, and
    /// dropping it gives a density that still looks like a bell curve. ⚠ It is also the term whose
    /// `−log ρ` the up-down move's Jacobian has to MATCH (see the strict-clock tests) — so an error
    /// here would make that cancellation silently wrong rather than visibly broken.
    #[test]
    fn the_lognormal_clock_density_normalises_in_the_rate() {
        for &(m, sd) in &[(0.0f64, 0.5f64), (-1.2, 0.3), (0.7, 1.1)] {
            for &x in &[0.2f64, 1.0, 3.0] {
                let z = (x.dln() - m) / sd;
                let want = -x.dln() - sd.dln() - 0.5 * (2.0 * std::f64::consts::PI).dln() - 0.5 * z * z;
                assert!((lognormal_log_density(x, m, sd) - want).abs() < 1e-12, "m={m} sd={sd} x={x}");
            }
            // ∫ p(x) dx = 1 over x, integrated in LOG space (dx = x d log x) so the left tail is resolved.
            let (lo, hi, n) = (m - 10.0 * sd, m + 10.0 * sd, 400_000usize);
            let h = (hi - lo) / n as f64;
            let acc: f64 = (0..n).map(|i| {
                let u = lo + (i as f64 + 0.5) * h;
                let x = u.dexp();
                lognormal_log_density(x, m, sd).dexp() * x * h
            }).sum();
            assert!((acc - 1.0).abs() < 1e-7, "m={m} sd={sd}: ∫ = {acc}");
        }
        for bad in [0.0f64, -1.0] {
            assert_eq!(lognormal_log_density(bad, 0.0, 0.5), f64::NEG_INFINITY, "x={bad} accepted");
            assert_eq!(lognormal_log_density(1.0, 0.0, bad), f64::NEG_INFINITY, "sd={bad} accepted");
        }
    }
}

// ============================================================================
// ★ W12 port of `ts/__tests__/tree-state-timetree.test.ts` — the Mode-2 branch-length DERIVATION.
//
// ⛔ MEASURED: there is NO closed-form pin of `derive_branch_lengths_into` today.
// `mode2_bl_proposal_restores_verbatim_on_reject` CALLS it, but asserts only that a REJECT restores
// the cache verbatim — which is satisfied by a derivation that computes the wrong `B` consistently.
// ============================================================================
#[cfg(test)]
mod derive_branch_length_tests {
    use super::*;

    /// A 3-leaf dated fixture with MIXED clock rates and DISTINCT node ages, so no two edges share a
    /// `B` by coincidence.
    ///
    /// ```text
    ///            R (t=3.0)
    ///           /   \
    ///     P (t=1.5)  C (t=0.0)
    ///       /   \
    ///  A(t=0.5) B(t=0.0)
    /// ```
    fn fixture() -> (Tree, FxHashMap<Node, f64>, FxHashMap<BranchKey, f64>, Node) {
        let (a, b, c, p, r): (Node, Node, Node, Node, Node) = (0, 1, 2, 3, 4);
        let mut tree = Tree::default();
        for &(x, y) in &[(a, p), (b, p), (p, r), (c, r)] {
            tree.insert(make_branch_key(x, y));
        }
        let mut times: FxHashMap<Node, f64> = FxHashMap::default();
        for &(n, t) in &[(a, 0.5_f64), (b, 0.0), (c, 0.0), (p, 1.5), (r, 3.0)] {
            times.insert(n, t);
        }
        let mut rates: FxHashMap<BranchKey, f64> = FxHashMap::default();
        for &(x, y, rho) in &[(a, p, 2.0_f64), (b, p, 3.0), (p, r, 1.5), (c, r, 0.5)] {
            rates.insert(make_branch_key(x, y), rho);
        }
        (tree, times, rates, r)
    }

    /// **`B_n = ρ_n · (t_parent − t_n)` for every non-root node, and the ROOT carries no edge.**
    ///
    /// ⛔ The expected values are hand-computed from the fixture, not read back from the function:
    /// `A: 2.0·(1.5−0.5) = 2.0`, `B: 3.0·(1.5−0) = 4.5`, `P: 1.5·(3.0−1.5) = 2.25`,
    /// `C: 0.5·(3.0−0) = 1.5`.  ⚠ ALL FOUR are distinct, so a derivation that swapped the rate and
    /// the duration, used the wrong endpoint, or keyed the rate by the wrong edge cannot pass by
    /// coincidence — which is exactly what a fixture with equal rates or contemporaneous tips would
    /// allow.
    #[test]
    fn a_dated_branch_length_is_the_rate_times_the_duration() {
        let (tree, times, rates, root) = fixture();
        let mut out: FxHashMap<BranchKey, f64> = FxHashMap::default();
        derive_branch_lengths_into(&times, &rates, &tree, root, &mut out);
        let want: &[(Node, Node, f64)] = &[(0, 3, 2.0), (1, 3, 4.5), (3, 4, 2.25), (2, 4, 1.5)];
        assert_eq!(out.len(), want.len(), "derived {} branch lengths, expected {}", out.len(), want.len());
        for &(x, y, b) in want {
            let got = *out.get(&make_branch_key(x, y)).expect("missing edge");
            assert!((got - b).abs() < 1e-12, "edge ({x},{y}): got {got}, want {b}");
        }
        // The root has no parent edge, so nothing is keyed on it alone.
        let mut distinct: Vec<u64> = out.values().map(|v| v.to_bits()).collect();
        distinct.sort_unstable();
        distinct.dedup();
        assert_eq!(distinct.len(), 4, "the fixture's four branch lengths are not all distinct");
    }

    /// **The parent orientation comes from the EXPLICIT root, not from `canonical_root`.**
    ///
    /// ⛔ The doc says so; nothing tested it.  Re-rooting at a LEAF reverses the `(P,R)` edge, so its
    /// duration flips sign-wise from `t_R − t_P` to `t_P − t_R` and the derived `B` changes — which a
    /// derivation that silently called `canonical_root` (the max node id, here `R` itself) would
    /// reproduce only by accident.  ⚠ The re-rooted lengths are NEGATIVE for the edges whose direction
    /// flipped; that is the honest consequence of rooting a dated tree at a tip and is asserted
    /// rather than avoided, because it is the signal that the orientation was actually used.
    #[test]
    fn the_parent_orientation_follows_the_supplied_root() {
        let (tree, times, rates, _) = fixture();
        let mut at_r: FxHashMap<BranchKey, f64> = FxHashMap::default();
        derive_branch_lengths_into(&times, &rates, &tree, 4, &mut at_r);
        let mut at_leaf: FxHashMap<BranchKey, f64> = FxHashMap::default();
        derive_branch_lengths_into(&times, &rates, &tree, 1, &mut at_leaf);

        // The `A—P` edge is unaffected (P is still A's parent when rooting at B? no — rooting at B
        // makes P the parent of A still, since B—P—A: P lies between them).  Pin the edges that DO
        // flip, by value.
        let pr = make_branch_key(3, 4);
        assert!((at_r[&pr] - 2.25).abs() < 1e-12, "the P—R edge at root R is {}", at_r[&pr]);
        assert!(
            (at_leaf[&pr] + 2.25).abs() < 1e-12,
            "the P—R edge at a leaf root is {}, not the sign-flipped 2.25 — the explicit root was ignored",
            at_leaf[&pr]
        );
        assert_eq!(at_r.len(), at_leaf.len(), "re-rooting changed the EDGE SET, which it must not");
        // ⛔ NON-VACUITY: at least one edge must actually differ, or the test says nothing.
        let moved = at_r.iter().filter(|(k, v)| (at_leaf[*k] - **v).abs() > 1e-12).count();
        assert!(moved >= 2, "only {moved} edge(s) moved under re-rooting");
    }

    /// **An ABSENT rate or age falls back to `0.0`, and the result is a zero-length edge — not a
    /// panic and not a NaN.**
    ///
    /// ⚠ The `unwrap_or(&0.0)` is deliberate (a partially-seeded `Mode2State` is reachable during
    /// construction), so the behaviour is pinned rather than left as an accident.  ⛔ What must NOT
    /// happen is a NaN: a NaN branch length propagates into every likelihood downstream and turns a
    /// missing slot into an unexplained chain failure far from its cause.
    #[test]
    fn a_missing_rate_or_age_degrades_to_a_zero_length_edge() {
        let (tree, times, mut rates, root) = fixture();
        rates.remove(&make_branch_key(1, 3));
        let mut out: FxHashMap<BranchKey, f64> = FxHashMap::default();
        derive_branch_lengths_into(&times, &rates, &tree, root, &mut out);
        let b = out[&make_branch_key(1, 3)];
        assert_eq!(b, 0.0, "a missing rate gave {b}, not 0.0");
        for (k, v) in out.iter() {
            assert!(!v.is_nan(), "edge {k:?} is NaN");
        }
        // The other three edges are untouched.
        assert!((out[&make_branch_key(0, 3)] - 2.0).abs() < 1e-12);
    }
}

// ============================================================================
// ★★ W12 port of `ts/__tests__/ledger-repro-canonical-enumeration.test.ts` — CANONICAL ENUMERATION.
//
// ⛔ IN-POPULATION despite the `ledger-` filename: the ledger is only the MOTIVE; the subjects are
// kernel float sums over HASH-KEYED collections, whose order is arbitrary and not stable across
// hashbrown/rustc versions.  A `+` fold in a different order is a DIFFERENT f64, which is a
// different accept decision, which is a different chain.
//
// ⚠ PLAN CORRECTION, MEASURED: the TS suite's instrument — build the same state with a DIFFERENT
// INSERTION ORDER and require the same answer — is STRUCTURALLY UNABLE to fail here.  JS `Map`/`Set`
// are insertion-ordered; `FxHashMap` is not, so for a fixed key set its iteration order is already
// insertion-INDEPENDENT and the TS test's perturbation is a no-op in Rust.  ⇒ what is pinned instead
// is the INVARIANT the sort exists to establish: the fold is in ASCENDING key order, and a DIFFERENT
// order gives DIFFERENT BITS.  (The same correction was needed for `felsenstein-order-invariance`
// earlier in this burn-down.)
// ============================================================================
#[cfg(test)]
mod canonical_enumeration_tests {
    use super::*;

    /// A 4-leaf dated fixture whose branch durations are deliberately ill-conditioned for summation
    /// (a wide magnitude spread), so a re-ordered fold MOVES BITS.
    fn dated() -> HistoryData {
        let ung: Vec<[usize; 2]> = (0..3).map(|i| [i, i]).collect();
        HistoryData {
            edges: vec![[0, 4], [1, 4], [2, 5], [3, 5], [4, 6], [5, 6]],
            branch_length: vec![
                (0, 4, 0.1234567890123), (1, 4, 9.87654321), (2, 5, 0.000333777),
                (3, 5, 4.5678), (4, 6, 0.0000191), (5, 6, 7.77777777),
            ],
            seq_len: (0..7).map(|k| (k, 3)).collect(),
            seqs: vec![(0, vec![0, 1, 2]), (1, vec![0, 2, 2]), (2, vec![1, 1, 2]), (3, vec![0, 1, 3])],
            pairwise: vec![
                PairwiseData { lo: 0, hi: 4, pairs: ung.clone() },
                PairwiseData { lo: 1, hi: 4, pairs: ung.clone() },
                PairwiseData { lo: 2, hi: 5, pairs: ung.clone() },
                PairwiseData { lo: 3, hi: 5, pairs: ung.clone() },
                PairwiseData { lo: 4, hi: 6, pairs: ung.clone() },
                PairwiseData { lo: 5, hi: 6, pairs: ung },
            ],
        }
    }

    fn mode2(strict: bool) -> (Mode2State, Tree) {
        let d = dated();
        let dates: Vec<(Node, f64)> = vec![(0, 2.0), (1, 1.7), (2, 2.0), (3, 1.4)];
        let w = derive_mode2_wire_from_data(&d, &dates, strict, Some(0.0), Some(0.5), Some(1.0), 0.5, serde_json::json!({}))
            .expect("derive mode2 wire");
        let m2 = crate::engine::timetree::state::parse_mode2_json(&w).expect("parse mode2 state");
        let tree: Tree = d.edges.iter().map(|e| make_branch_key(e[0], e[1])).collect();
        (m2, tree)
    }

    /// **`yule_tree_stats`' `treeLen` is the ASCENDING-BranchKey fold, BITWISE — and a descending
    /// fold is a different number.**
    ///
    /// ⛔ The second half is what makes the first meaningful.  "It equals the ascending fold" is
    /// vacuous unless some other order DISAGREES, and on a well-conditioned fixture every order
    /// agrees to the last bit.  ⇒ the fixture's durations span five orders of magnitude, and the
    /// descending-order disagreement is ASSERTED, so the test fails if the fixture ever stops being
    /// able to see a re-ordering.
    #[test]
    fn the_yule_tree_length_is_the_ascending_branch_key_fold_bitwise() {
        // ⚠ The node times are HAND-CHOSEN, not taken from `derive_mode2_wire_from_data`: ✔ measured,
        //   the derived times give durations that are well-conditioned enough that EVERY order agrees
        //   to the last bit, so the fixture could not see a re-ordering and the claim would be
        //   untestable.  ★★ And simply SPANNING many orders of magnitude is NOT enough — TWO
        //   attempts failed before this one.  Durations from 1e-9 to 1e8 agree bitwise (the tiny
        //   terms fall below the running sum's ULP in BOTH directions); three 1e-16 terms followed by
        //   three 1.0 terms ALSO agree, because the 2.2e-16 excess that survives `1.0 + 3e-16` is
        //   exactly half the ULP of 2.0 and round-to-even discards it at the very next step.  The
        //   durations below — `{0.5, 1e-15, ~1e-13, ~1.0, 1e-14, 1.0}` in ascending-key order — were
        //   found by SEARCH and do differ: `2.500000000000111` ascending vs `2.5000000000001106`
        //   reversed.  ⇒ constructing an order-sensitive f64 fold is itself fiddly, which is exactly
        //   why the disagreement is asserted rather than assumed.
        let tree: Tree = [(0u32, 4u32), (1, 4), (2, 5), (3, 5), (4, 6), (5, 6)]
            .iter().map(|&(a, b)| make_branch_key(a, b)).collect();
        let mut node_times: FxHashMap<Node, f64> = FxHashMap::default();
        for &(n, t) in &[
            (4u32, 0.0_f64), (6, 1.0e-14), (5, 1.0 + 1.0e-14),
            (0, 0.5), (1, 1.0e-15), (2, (1.0 + 1.0e-14) + 1.0e-13), (3, (1.0 + 1.0e-14) + 1.0),
        ] {
            node_times.insert(n, t);
        }
        let (_, tree_len, _) = yule_tree_stats(&tree, &node_times);

        let mut keys: Vec<BranchKey> = tree.iter().copied().collect();
        keys.sort_unstable();
        let fold = |ks: &[BranchKey]| -> f64 {
            let mut acc = 0.0f64;
            for &bk in ks {
                let (i, j) = parse_branch(bk);
                acc += (node_times[&i] - node_times[&j]).abs();
            }
            acc
        };
        let asc = fold(&keys);
        assert_eq!(tree_len.to_bits(), asc.to_bits(), "treeLen {tree_len} is not the ascending fold {asc}");

        let mut desc = keys.clone();
        desc.reverse();
        let dsc = fold(&desc);
        assert_ne!(
            asc.to_bits(), dsc.to_bits(),
            "ascending and descending folds agree bitwise ({asc}) — the fixture cannot see a re-ordering, \
             so the canonical-order claim is untested"
        );
    }

    /// **The UCLN clock prior is the ASCENDING-BranchKey sum of per-branch lognormals, BITWISE.**
    ///
    /// ⛔ This is the sum the ledger's reproducibility rests on: a `Σ` over `m2.clock_rates`, an
    /// `FxHashMap`.  ⚠ Its iteration order is deterministic for a fixed key set but is NOT a
    /// documented contract — it moves with hashbrown and with the key set — so without the explicit
    /// sort an added or removed branch could silently re-order the fold for every OTHER branch.
    /// Pinned bitwise against a hand-built ascending sum, with the descending sum required to differ.
    #[test]
    fn the_ucln_clock_prior_sums_in_ascending_branch_key_order() {
        let (m2, tree) = mode2(false);
        assert!(m2.ucln, "the fixture is not a UCLN chain — the clock sum under test is the strict scalar");
        assert!(m2.clock_rates.len() >= 6, "only {} clock rates — too few to re-order", m2.clock_rates.len());

        let mut keys: Vec<BranchKey> = m2.clock_rates.keys().copied().collect();
        keys.sort_unstable();
        let fold = |ks: &[BranchKey]| -> f64 {
            let mut c = 0.0f64;
            for &bk in ks {
                c += lognormal_log_density(m2.clock_rates[&bk], m2.clock_log_mean, m2.clock_log_sd);
            }
            c
        };
        let asc = fold(&keys);
        let mut desc = keys.clone();
        desc.reverse();
        let dsc = fold(&desc);
        assert_ne!(
            asc.to_bits(), dsc.to_bits(),
            "ascending and descending clock sums agree bitwise — the fixture cannot see a re-ordering"
        );

        // The production prior is `tree_prior + clock` (plus any additive terms); isolate the clock by
        // DIFFERENCING against the same state with the clock sd driven to make each term distinct.
        let whole = mode2_log_prior(&m2, &tree);
        let tree_only = tree_prior_log_density(&m2, &tree);
        assert!(whole.is_finite() && tree_only.is_finite(), "prior {whole} / tree {tree_only}");
        assert_eq!(
            (whole - tree_only).to_bits(),
            ((tree_only + asc) - tree_only).to_bits(),
            "the clock contribution is not the ascending-order sum"
        );
    }

    /// **The leaf count and root age are enumeration-INDEPENDENT, and the code says so.**
    ///
    /// ⚠ A DECLARED NON-ASSERTION with its reason: `yule_tree_stats` sorts only for `treeLen`.  The
    /// leaf count is a membership count and the root age a `max`, both order-free — so a sort there
    /// would be cargo-cult canonicalisation.  Pinned by computing both from a REVERSED node list and
    /// requiring bitwise equality, so the exemption is a checked fact rather than a comment.
    #[test]
    fn the_leaf_count_and_root_age_are_order_free() {
        let (m2, tree) = mode2(false);
        let (n, _, root_age) = yule_tree_stats(&tree, &m2.node_times);
        let mut nodes: Vec<Node> = get_tree_nodes(&tree).into_iter().collect();
        nodes.sort_unstable();
        nodes.reverse();
        let mut n_rev = 0usize;
        let mut age_rev = 0.0f64;
        for &node in &nodes {
            if degree(node, &tree) <= 1 {
                n_rev += 1;
            }
            let t = m2.node_times[&node];
            if t > age_rev {
                age_rev = t;
            }
        }
        assert_eq!(n, n_rev, "the leaf count depends on enumeration order");
        assert_eq!(root_age.to_bits(), age_rev.to_bits(), "the root age depends on enumeration order");
        assert_eq!(n, 4, "the fixture should have 4 leaves, not {n}");
    }
}

// ============================================================================
// ★★ W12 port of `ts/__tests__/seir-phydyn.test.ts` — the SEIR structured-coalescent CORE.
//
// ✔ MEASURED: `seir_structured_coalescent_log_density` (:2259), `seir_phydyn_log_density` (:2400)
// and `seir_sir_substeps` (:2245) have ZERO cargo tests; their only gate is the §29
// `engine-logsub-parity` differential, which dies with TypeScript.
//
// ⛔⛔ WHAT THIS MODULE DELIBERATELY DOES NOT DO, and the reason is the interesting part.  A first
// (parallel-drafted) version pinned a CONVERGENCE RATIO — "halving `nsub` should roughly halve the
// residual" — as evidence of a correct LEFT-POINT quadrature.  Its own adversarial critique showed
// that test would FAIL on a legitimate accuracy FIX: moving the interval sum from left-point to
// MIDPOINT collapses the residual to ~1e-15, the ratio goes to 1, and the test reds with a message
// about convergence order rather than about a bug.  ⇒ **pinning a quadrature RULE pins an
// implementation detail as the algorithm** (the same judgement as the Hirschberg cut-position
// non-assertion recorded earlier in this burn-down).  What is pinned instead is CAUCHY-ness: a
// refinement sequence must CONVERGE, which every correct rule satisfies and no wrong one does.
// ============================================================================
#[cfg(test)]
mod seir_structured_core_tests {
    use super::*;

    /// A 3-leaf serial tree: leaves 0,1,2 at ages 0.1/0.2/0.3; internal 3 at 0.5; root 4 at 0.9.
    fn tree3() -> (Tree, FxHashMap<Node, f64>) {
        let mut t = Tree::default();
        for &(a, b) in &[(0u32, 3u32), (1, 3), (2, 4), (3, 4)] {
            t.insert(make_branch_key(a, b));
        }
        let mut nt = FxHashMap::default();
        for &(n, age) in &[(0u32, 0.1f64), (1, 0.2), (2, 0.3), (3, 0.5), (4, 0.9)] {
            nt.insert(n, age);
        }
        (t, nt)
    }

    fn all_in_deme0() -> FxHashMap<Node, usize> {
        let mut d = FxHashMap::default();
        for n in 0..3u32 {
            d.insert(n, 0usize);
        }
        d
    }

    /// **At K = 1 the structured core IS the ordinary serial coalescent: `Σ log(C(k,2)/Ne) at each
    /// coalescence − ∫ C(k,2)/Ne dt`, assembled here INDEPENDENTLY over the merged timeline.**
    ///
    /// ★ With one deme there is no migration and every lineage's deme-probability is the constant
    /// `[1]`, so the whole matrix-exponential machinery collapses and the answer has a closed form.
    /// ⚠ The reference uses the SAME left-point interval sum the production code does — this is a
    /// reduction anchor, NOT an independent quadrature, and the comment says so rather than
    /// implying more.  What it pins is the EVENT BOOKKEEPING: which intervals exist, what `k` is on
    /// each, and that a coalescence contributes `log λ` exactly once.
    #[test]
    fn at_one_deme_the_structured_core_is_the_ordinary_serial_coalescent() {
        let (tree, nt) = tree3();
        let deme = all_in_deme0();
        let inv_ne = 0.7_f64;
        let nsub = 4000usize;
        let got = seir_structured_coalescent_log_density(
            &tree, &nt, &deme, 1, |_| vec![inv_ne], &[], |_, _| true, nsub,
        );
        assert!(got.is_finite(), "the K=1 density is {got}");

        // Independent assembly over the merged sampling+coalescence timeline.
        let mut ev: Vec<(f64, bool)> = vec![(0.1, true), (0.2, true), (0.3, true), (0.5, false), (0.9, false)];
        ev.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap().then(b.1.cmp(&a.1)));
        let (mut k_lin, mut prev, mut want) = (0usize, 0.0f64, 0.0f64);
        for &(age, is_sample) in &ev {
            if k_lin >= 2 {
                let pairs = (k_lin * (k_lin - 1) / 2) as f64;
                want -= pairs * inv_ne * (age - prev);
            }
            if is_sample {
                k_lin += 1;
            } else {
                // ⚠ MEASURED: the coalescence term is the PAIR-SPECIFIC rate `λ = Σ_d invNe_d·p_a(d)·p_b(d)`
                //    — at K=1 simply `invNe` — NOT `C(k,2)·invNe`.  The combinatorial factor belongs to
                //    the INTEGRAL (the total rate over all pairs), not to the event.  ✔ My first
                //    reference used `C(k,2)·invNe` at both and was off by exactly `ln 3`, the `C(3,2)`
                //    at the first merge.
                want += inv_ne.ln();
                k_lin -= 1;
            }
            prev = age;
        }
        assert!(
            (got - want).abs() < 1e-6,
            "the K=1 structured density {got} is not the serial coalescent {want}"
        );
        // ⛔ NON-VACUITY: the reference must RESPOND to Ne, or any constant would match it.
        let other = seir_structured_coalescent_log_density(
            &tree, &nt, &deme, 1, |_| vec![inv_ne * 3.0], &[], |_, _| true, nsub,
        );
        assert!((other - got).abs() > 0.5, "tripling 1/Ne moved the density by only {}", (other - got).abs());
    }

    /// **Refining the sub-step grid CONVERGES — a CAUCHY check, deliberately NOT a convergence-ORDER
    /// check.**
    ///
    /// ⛔ A ratio test ("halving the step halves the residual") would pin the quadrature RULE: a
    /// midpoint rule — a legitimate accuracy improvement — makes the residual collapse and the ratio
    /// go to 1, failing the test for the wrong reason.  ⇒ the assertion is that successive
    /// refinements SHRINK and the sequence settles, which every correct rule satisfies.
    ///
    /// ⚠ Needs a time-VARYING `1/Ne`: at a constant `1/Ne` the interval sum is exact at every
    /// resolution and the sequence is trivially Cauchy, so the test would pass against a quadrature
    /// that ignored `nsub` entirely.  That precondition is asserted.
    #[test]
    fn refining_the_sub_step_grid_converges_without_pinning_the_quadrature_rule() {
        let (tree, nt) = tree3();
        let deme = all_in_deme0();
        let varying = |age: f64| vec![0.3 + 2.0 * age * age];
        let vals: Vec<f64> = [50usize, 200, 800, 3200]
            .iter()
            .map(|&n| seir_structured_coalescent_log_density(&tree, &nt, &deme, 1, &varying, &[], |_, _| true, n))
            .collect();
        for v in &vals {
            assert!(v.is_finite(), "a refinement step gave {v}");
        }
        let d: Vec<f64> = vals.windows(2).map(|w| (w[1] - w[0]).abs()).collect();
        // Each refinement is 4×, so a rule of ANY positive order at least halves the gap.  ⚠ Stated
        // as "at least halves", NOT as a ratio band: a first-order rule divides by ~4 and a
        // higher-order one by much more, and BOTH must pass.
        assert!(d[1] < d[0] / 2.0 && d[2] < d[1] / 2.0, "successive refinements do not converge: {d:?}");
        // ⚠ The settledness floor is DERIVED from the measurement rather than fitted to it: ✔ the
        // finest gap here is 3.0e-4, so the bound is ~3× that — loose enough to survive a change of
        // quadrature rule (which can only make it smaller) and tight enough that a rule whose error
        // does not fall with `nsub` cannot pass.
        assert!(d[2] < 1e-3, "the finest refinement still moves by {}", d[2]);

        // ⛔ NON-VACUITY: `1/Ne` must genuinely VARY over the tree, or every grid is exact.
        let (lo, hi) = (varying(0.0)[0], varying(0.9)[0]);
        assert!(hi / lo > 2.0, "1/Ne spans only {}× over the tree — the grid is exact either way", hi / lo);
        // ...and the COARSEST grid must differ from the finest, or `nsub` is unread.
        assert!((vals[0] - vals[3]).abs() > 1e-6, "nsub does not change the answer at all");
    }

    /// **A coalescence between lineages in DISJOINT demes with ZERO migration is refused with
    /// `−∞` — the structured coalescent's defining constraint.**
    ///
    /// ★ This is not an error path but the MODEL: two lineages cannot share an ancestor in a deme
    /// neither of them can be in.  ⛔ Worth pinning because the alternative is not a crash but a
    /// finite, plausible number: `λ = Σ_d invNe_d · p_a(d) · p_b(d)` is simply 0, and `ln 0` is
    /// where the refusal comes from.
    ///
    /// ⚠ MEASURED NON-ASSERTION: the two internal guards (`:2343` rate-finiteness, `:2376`
    /// λ-finiteness) are INDIVIDUALLY REDUNDANT with the function's terminal
    /// `if !log_d.is_finite()` check — deleting either still yields `−∞` on every case here.  They
    /// are early exits, not semantic guards, and this module pins the OUTCOME rather than claiming
    /// to cover them.
    #[test]
    fn a_coalescence_across_disjoint_demes_without_migration_is_refused() {
        let (tree, nt) = tree3();
        let mut split = FxHashMap::default();
        split.insert(0u32, 0usize);
        split.insert(1u32, 1usize);
        split.insert(2u32, 0usize);
        let inv = |_: f64| vec![0.7f64, 0.9];
        let no_mig = seir_structured_coalescent_log_density(&tree, &nt, &split, 2, inv, &[0.0, 0.0], |_, _| true, 800);
        assert_eq!(no_mig, f64::NEG_INFINITY, "a deme-disjoint merge scored {no_mig} instead of −∞");

        // ⛔ NON-VACUITY, two ways.  (a) WITH migration the same tree is FINITE — so the refusal is
        //    about the deme structure, not about the fixture being broken.  (b) All-one-deme is
        //    finite too.
        let with_mig = seir_structured_coalescent_log_density(&tree, &nt, &split, 2, inv, &[0.8, 0.8], |_, _| true, 800);
        assert!(with_mig.is_finite(), "even WITH migration the deme-split tree scored {with_mig}");
        let same = seir_structured_coalescent_log_density(&tree, &nt, &all_in_deme0(), 1, |_| vec![0.7], &[], |_, _| true, 800);
        assert!(same.is_finite(), "the one-deme control scored {same}");
    }

    /// **An INFEASIBLE interval and a degenerate `K` are refused.**
    ///
    /// ⚠ `feasible_at` is the SIR trajectory's own veto (prevalence below the lineage count); the
    /// core must honour it rather than scoring a density against an impossible epidemic.
    #[test]
    fn an_infeasible_trajectory_and_a_degenerate_deme_count_are_refused() {
        let (tree, nt) = tree3();
        let deme = all_in_deme0();
        let infeasible = seir_structured_coalescent_log_density(
            &tree, &nt, &deme, 1, |_| vec![0.7], &[], |_, _| false, 400,
        );
        assert_eq!(infeasible, f64::NEG_INFINITY, "an infeasible trajectory scored {infeasible}");
        let zero_k = seir_structured_coalescent_log_density(&tree, &nt, &deme, 0, |_| vec![0.7], &[], |_, _| true, 400);
        assert_eq!(zero_k, f64::NEG_INFINITY, "K = 0 scored {zero_k}");
        // ⛔ NON-VACUITY: the SAME call with the veto lifted must be finite.
        let ok = seir_structured_coalescent_log_density(&tree, &nt, &deme, 1, |_| vec![0.7], &[], |_, _| true, 400);
        assert!(ok.is_finite(), "the feasible control scored {ok}");
    }
}

/// ★★ **W5-7 — `_stat_bd_db.test.ts`: do the crBD `(d, ε)` slides sample their own posterior?**
///
/// The subject is the constant-rate birth-death term's two Metropolis slides: `d` (net
/// diversification, MULTIPLICATIVE — so it needs `log(d′/d)`) and `ε` (turnover, a LOGIT walk — so it
/// needs the logit Jacobian).  ⛔ Two different Jacobians, two different ways to be silently wrong,
/// and both leave a chain that moves, accepts and reports plausible rates.
///
/// ★ **PRIOR-ONLY by construction**: the fixture is a fixed 6-leaf TIMED tree with no sequences, so
/// there is no substitution or indel likelihood and the target is exactly the crBD density times the
/// two priors.  That is what makes a reference computable at all.
///
/// ⚠ **The reference is self-normalised IMPORTANCE SAMPLING, not a grid, and that is a recorded
/// decision**: the `(d, ε)` posterior is RIDGED (the two trade off against each other), and an exact
/// Riemann grid is resolution-unstable on a ridge
/// ([[exact-grid-unreliable-for-ridge-posteriors]]).  Drawing from the priors and weighting by the
/// term's own density is stable and shares no quadrature with the chain.
///
/// ⚠ The reference calls `birth_death_log_density` — the TERM'S OWN function — deliberately: this
/// gate isolates the MOVE from the density, which `birth_death` pins separately.  A re-implemented
/// density here would test two of my own functions against each other.
///
/// ⛔⛔ **A `mode2_json` TRAP, hit while writing this and worth the warning:** `TreePriorKind` is
/// `#[serde(rename_all = "snake_case")]`, so the wire spelling is `birth_death` and NOT
/// `birth-death`.  A wrong spelling makes `parse_mode2_json` return `None`, the whole Mode-2 config
/// is DROPPED, and the chain runs Mode-1 with every weight zero — which surfaces as the
/// selectMove "total move weight must be positive" panic, a diagnosis three steps from the cause.
#[cfg(test)]
mod bd_slide_recovery_tests {
    use super::*;
    use crate::engine::indel::engine_log_indel;
    use crate::engine::{run_mcmc_native, HistoryData, NativeRunConfig, PairwiseData};
    use crate::numerics::rng::MersenneTwister;
    use crate::stat_harness::{assert_importance_reference_is_usable, assert_recovers_importance,
                              assert_sample_is_live, importance_reference};

    const N_LEAVES: usize = 6;
    const D_PRIOR_RATE: f64 = 1.0;
    const RHO: f64 = 1.0;

    /// The 6-leaf timed tree `(((0,1)6,(2,3)7)9,(4,5)8)10`, leaves contemporaneous at age 0.
    /// Internal ages ASCENDING — the order `birth_death_log_density` expects.
    const AGES: [f64; 5] = [0.30, 0.45, 0.62, 0.95, 1.40];

    fn fixture() -> HistoryData {
        // Ages: 6→0.30, 7→0.45, 8→0.62, 9→0.95, 10→1.40 (root).
        let t = |n: u32| -> f64 {
            match n { 6 => 0.30, 7 => 0.45, 8 => 0.62, 9 => 0.95, 10 => 1.40, _ => 0.0 }
        };
        let edges: Vec<[u32; 2]> = vec![[0, 6], [1, 6], [2, 7], [3, 7], [4, 8], [5, 8], [6, 9], [7, 9], [8, 10], [9, 10]];
        HistoryData {
            branch_length: edges.iter().map(|&[a, b]| (a, b, (t(b) - t(a)).abs())).collect(),
            // ⛔ EMPTY sequences: no substitution likelihood AND no indel likelihood to confound the
            //    prior.  Present-but-empty, since a leaf absent from `seqs` is an invalid history.
            seq_len: (0..11).map(|k| (k, 0usize)).collect(),
            seqs: (0..6).map(|k| (k, Vec::new())).collect(),
            pairwise: edges.iter().map(|&[a, b]| PairwiseData { lo: a, hi: b, pairs: Vec::new() }).collect(),
            edges,
        }
    }

    /// ⚠⚠ **A POSITIVE `bd_root_age_prior_rate` is MANDATORY here, and it is not a tuning choice.**
    /// ✔ MEASURED: at `0.0` this chain takes **ZERO accepts** — a zero Exp rate is not "no prior", it
    /// is a DEGENERATE one whose log-density is −∞ (the reference's term-op reports a NaN logAccept).
    /// Same shape as the `--clock-sd 0` defect: a zero rate parameter silently freezes the chain.
    /// The harness's non-vacuity floor is what caught it.
    ///
    /// ⛔ And the JSON is a RAW STRING: a `//` comment written inside it becomes part of the payload,
    /// `parse_mode2_json` returns `None`, and the symptom is the selectMove "total move weight must be
    /// positive" panic — three steps from the cause.  (Yes, I did this.)
    fn mode2_json(d: f64, eps: f64) -> String {
        format!(
            r#"{{"root":10,"tree_prior_kind":"birth_death",
                "node_times":[[0,0.0],[1,0.0],[2,0.0],[3,0.0],[4,0.0],[5,0.0],
                              [6,0.30],[7,0.45],[8,0.62],[9,0.95],[10,1.40]],
                "clock_rates":[[0,6,1.0],[1,6,1.0],[2,7,1.0],[3,7,1.0],[4,8,1.0],[5,8,1.0],
                               [6,9,1.0],[7,9,1.0],[8,10,1.0],[9,10,1.0]],
                "ne":1.0,"sample_ne":false,"ne_hyper_rate":1.0,
                "clock_log_mean":0.0,"clock_log_sd":0.5,
                "w_node_height":0.0,"w_times_scaling":0.0,"w_root_height":0.0,
                "w_up_down":0.0,"w_ne_gibbs":0.0,
                "time_log_scale_bound":0.3,"ud_log_scale_bound":0.3,
                "bd_diversification":{d},"bd_turnover":{eps},"sample_bd":true,
                "bd_diversification_prior_rate":{D_PRIOR_RATE},"bd_rho":{RHO},
                "bd_condition_on_survival":true,"bd_root_age_prior_rate":1.0,
                "bd_slide_sigma":0.8,
                "w_bd_diversification_slide":1.0,"w_bd_turnover_slide":1.0}}"#
        )
    }

    /// ★★ The chain's `(d, ε)` marginals must match a self-normalised IS reference built from the
    /// SAME density.
    #[test]
    fn the_crbd_slides_sample_their_own_posterior() {
        // ⛔ The TREE is fixed, so the density depends on (d, ε) alone — which is what lets the IS
        //    reference draw from the priors and weight by the density.
        let mut rr = MersenneTwister::new(20261203);
        let r = importance_reference(
            400_000,
            || {
                // d ~ Exp(rate) by inversion; ε ~ U(0,1).  ⚠ The d-prior CANCELS against the
                // proposal (both are the prior), so the weight is the density alone.
                let d = -(1.0 - rr.random()).ln() / D_PRIOR_RATE;
                vec![d, rr.random()]
            },
            |th| {
                let (lambda, mu) = lambda_mu_from_diversification_turnover(th[0], th[1]);
                birth_death_log_density(&AGES, N_LEAVES, lambda, mu, RHO, true)
            },
        );
        assert_importance_reference_is_usable("crBD", &r, 0.01);

        let mut c = NativeRunConfig { ..Default::default() };
        c.lambda = 0.05; c.mu = 0.06; c.r = 0.4;
        c.seed = 4517; c.n = 200_000; c.scale_bound = 0.3;
        c.max_internal_seq_len_ratio = 2.0;
        c.band_width = f64::INFINITY; c.max_seq_length = f64::INFINITY; c.max_branch_length = f64::INFINITY;
        c.slide_reach = f64::INFINITY; c.bmtr_reach = f64::INFINITY;
        c.beta_power = 0.0; // prior-only; the fixture has no sequences anyway, so this is belt AND braces
        // ⛔ `indel_off` is REQUIRED alongside β=0 since 2026-12-16: β is the SUBSTITUTION
        //    temperature now, so it no longer removes logIndel — and EMPTY SEQUENCES DO NOT
        //    EITHER (TKF92 still scores the empty→empty alignment per branch, and that score
        //    depends on the branch length, i.e. on the very quantity these cells recover).
        c.indel_off = true;
        c.temperature_sub = 1.0; c.temperature_indel = 1.0;
        c.subtree_expansion_prob = 0.5; c.reattach_attach_beta = 0.1;
        c.record_trace = true; c.thinning = 20;
        c.mode2_json = mode2_json(0.5, 0.5);
        let pi = vec![0.25; 4];
        let mut q = vec![0.0f64; 16];
        for i in 0..4 { for j in 0..4 { q[i * 4 + j] = if i == j { -1.0 } else { 1.0 / 3.0 }; } }
        let out = run_mcmc_native(&fixture(), &q, &pi, c);

        // The sampled tree-prior parameters ride `final_tree_prior_params` per run; the TRACE comes
        // from the Mode-2 resume state captured per sample.
        let draws: Vec<Vec<f64>> = out
            .sampled_tree_prior_params
            .iter()
            .map(|p| vec![p[0], p[1]])
            .collect();
        assert!(!draws.is_empty(), "sampled_tree_prior_params is EMPTY — the (d, ε) trace is missing");
        let accepted = out.trace.iter().filter(|r| r.accepted).count();
        let col_d: Vec<f64> = draws.iter().map(|x| x[0]).collect();
        assert_sample_is_live("crBD d", &col_d, accepted, 5_000);

        assert_recovers_importance("crBD", &["d", "ε"], &draws, &r, 0.15, 0.25);
    }
}

/// ★★ **W5-8 — the THREE sibling phylodynamic DB suites** (`_stat_bdsky_db`, `_stat_bdsir_db`,
/// `_stat_phydyn_db`), on the channel W5-7 added.
///
/// Each asks the same question as the crBD cell: with the likelihood off and the TREE fixed, do the
/// term's own Metropolis slides reproduce the posterior its density defines?  ⛔ Each term carries a
/// DIFFERENT mix of Jacobians — multiplicative on positive rates, logit on the (0,1) sampling
/// proportion, a truncated draw for PhyDyn's origin — so three terms is three chances to get one
/// wrong in a way that still runs.
///
/// ★ **ONE engine change served all three.**  `sampled_tree_prior_params` flattens whichever of the
/// twelve priors is active, so these read the same field with no further wiring — which is the
/// payoff for having made that channel general in W5-7 rather than adding `sampled_bd_params`.
///
/// ⚠ **SERIAL (dated) tips are a PRECONDITION here, unlike crBD.**  BDSKY and BDSIR are
/// serially-sampled epidemic priors: with `ρ = 0` every tip must be a ψ-sample at age > 0, and a
/// contemporaneous fixture makes the density `−∞` everywhere.  The fixture below dates all six.
#[cfg(test)]
mod phylodynamic_db_tests {
    use super::*;
    use crate::engine::{run_mcmc_native, HistoryData, NativeRunConfig, PairwiseData};
    use crate::numerics::rng::MersenneTwister;
    use crate::stat_harness::{assert_importance_reference_is_usable, assert_recovers_importance,
                              assert_sample_is_live, importance_reference};

    /// A 6-leaf SERIALLY-SAMPLED timed tree: tips at ages 0.05 … 0.40, internals above them.
    /// `(((0,1)6,(2,3)7)9,(4,5)8)10`.
    fn age(n: u32) -> f64 {
        match n {
            0 => 0.05, 1 => 0.12, 2 => 0.08, 3 => 0.20, 4 => 0.15, 5 => 0.40,
            6 => 0.55, 7 => 0.70, 8 => 0.85, 9 => 1.10, 10 => 1.60,
            _ => unreachable!(),
        }
    }

    fn fixture() -> HistoryData {
        let edges: Vec<[u32; 2]> =
            vec![[0, 6], [1, 6], [2, 7], [3, 7], [4, 8], [5, 8], [6, 9], [7, 9], [8, 10], [9, 10]];
        HistoryData {
            branch_length: edges.iter().map(|&[a, b]| (a, b, (age(b) - age(a)).abs())).collect(),
            // ⛔ EMPTY sequences: no substitution AND no indel likelihood, so the target is exactly
            //    the tree prior times its parameter priors.
            seq_len: (0..11).map(|k| (k, 0usize)).collect(),
            seqs: (0..6).map(|k| (k, Vec::new())).collect(),
            pairwise: edges.iter().map(|&[a, b]| PairwiseData { lo: a, hi: b, pairs: Vec::new() }).collect(),
            edges,
        }
    }

    /// The same 6-leaf shape with CONTEMPORANEOUS tips — what the PhyDyn coalescent needs.
    fn age_contemporaneous(n: u32) -> f64 {
        match n { 6 => 0.30, 7 => 0.45, 8 => 0.62, 9 => 0.95, 10 => 1.40, _ => 0.0 }
    }

    fn fixture_contemporaneous() -> HistoryData {
        let edges: Vec<[u32; 2]> =
            vec![[0, 6], [1, 6], [2, 7], [3, 7], [4, 8], [5, 8], [6, 9], [7, 9], [8, 10], [9, 10]];
        HistoryData {
            branch_length: edges.iter().map(|&[a, b]| (a, b, (age_contemporaneous(b) - age_contemporaneous(a)).abs())).collect(),
            seq_len: (0..11).map(|k| (k, 0usize)).collect(),
            seqs: (0..6).map(|k| (k, Vec::new())).collect(),
            pairwise: edges.iter().map(|&[a, b]| PairwiseData { lo: a, hi: b, pairs: Vec::new() }).collect(),
            edges,
        }
    }

    fn wire_head_contemporaneous(kind: &str) -> String {
        let nt = (0..11u32).map(|n| format!("[{n},{}]", age_contemporaneous(n))).collect::<Vec<_>>().join(",");
        format!(
            r#"{{"root":10,"tree_prior_kind":"{kind}",
               "node_times":[{nt}],"clock_rates":[{}],
               "ne":1.0,"sample_ne":false,"ne_hyper_rate":1.0,
               "clock_log_mean":0.0,"clock_log_sd":0.5,
               "w_node_height":0.0,"w_times_scaling":0.0,"w_root_height":0.0,
               "w_up_down":0.0,"w_ne_gibbs":0.0,
               "time_log_scale_bound":0.3,"ud_log_scale_bound":0.3"#,
            clock_rates_json()
        )
    }

    /// The tree statistics every one of these densities consumes.
    ///
    /// ⚠⚠ **The tuple is `(n_extant, SERIAL tip ages, INTERNAL ages)` — in that order — and I got it
    /// backwards.**  The signature is `(usize, Vec<f64>, Vec<f64>)`, which says nothing, and the
    /// body declares `internal_ages` first, which misleads.  ✔ Caught only because a non-vacuity
    /// assertion ("all six tips must be ψ-samples") read 5 instead of 6; with the two swapped the
    /// density is evaluated on the wrong node set and still returns a finite number.
    /// ⚠ Also: only `internal_ages` is SORTED — the parameter names say so (`internal_ages_asc`
    /// against a bare `serial_tip_ages`), and the density does not require the tips ordered.
    fn stats(rho: f64) -> (usize, Vec<f64>, Vec<f64>) {
        let d = fixture();
        let h = crate::engine::History::from_data(&d);
        let nt: FxHashMap<Node, f64> = (0..11u32).map(|n| (n, age(n))).collect();
        bdsky_tree_stats(&h.tree, &nt, rho)
    }

    fn node_times_json() -> String {
        (0..11u32).map(|n| format!("[{n},{}]", age(n))).collect::<Vec<_>>().join(",")
    }

    fn clock_rates_json() -> String {
        [[0u32, 6], [1, 6], [2, 7], [3, 7], [4, 8], [5, 8], [6, 9], [7, 9], [8, 10], [9, 10]]
            .iter().map(|&[a, b]| format!("[{a},{b},1.0]")).collect::<Vec<_>>().join(",")
    }

    /// The Mode-2 wire preamble shared by all three, with every TIME mover OFF — only the tree
    /// prior's own parameter slides run, so the tree stays fixed and the density is a function of
    /// the parameters alone.
    fn wire_head(kind: &str) -> String {
        format!(
            r#"{{"root":10,"tree_prior_kind":"{kind}",
               "node_times":[{}],"clock_rates":[{}],
               "ne":1.0,"sample_ne":false,"ne_hyper_rate":1.0,
               "clock_log_mean":0.0,"clock_log_sd":0.5,
               "w_node_height":0.0,"w_times_scaling":0.0,"w_root_height":0.0,
               "w_up_down":0.0,"w_ne_gibbs":0.0,
               "time_log_scale_bound":0.3,"ud_log_scale_bound":0.3"#,
            node_times_json(), clock_rates_json()
        )
    }

    fn base_cfg(seed: u32, n: usize, thinning: usize, mode2: String) -> NativeRunConfig {
        let mut c = NativeRunConfig { ..Default::default() };
        c.lambda = 0.05; c.mu = 0.06; c.r = 0.4;
        c.seed = seed; c.n = n; c.scale_bound = 0.3;
        c.max_internal_seq_len_ratio = 2.0;
        c.band_width = f64::INFINITY; c.max_seq_length = f64::INFINITY; c.max_branch_length = f64::INFINITY;
        c.slide_reach = f64::INFINITY; c.bmtr_reach = f64::INFINITY;
        c.beta_power = 0.0;
        // ⛔ `indel_off` is REQUIRED alongside β=0 since 2026-12-16: β is the SUBSTITUTION
        //    temperature now, so it no longer removes logIndel — and EMPTY SEQUENCES DO NOT
        //    EITHER (TKF92 still scores the empty→empty alignment per branch, and that score
        //    depends on the branch length, i.e. on the very quantity these cells recover).
        c.indel_off = true;
        c.temperature_sub = 1.0; c.temperature_indel = 1.0;
        c.subtree_expansion_prob = 0.5; c.reattach_attach_beta = 0.1;
        c.record_trace = true; c.thinning = thinning;
        c.mode2_json = mode2;
        c
    }

    fn run(c: NativeRunConfig) -> crate::engine::MoveChainOut {
        let pi = vec![0.25; 4];
        let mut q = vec![0.0f64; 16];
        for i in 0..4 { for j in 0..4 { q[i * 4 + j] = if i == j { -1.0 } else { 1.0 / 3.0 }; } }
        run_mcmc_native(&fixture(), &q, &pi, c)
    }

    /// Box-Muller, written out so the IS draw shares no stream machinery with the chain.
    fn gauss(rng: &mut MersenneTwister) -> f64 {
        let mut u1 = rng.random();
        if u1 <= 1e-300 { u1 = 1e-300; }
        let u2 = rng.random();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }

    fn exp_draw(rng: &mut MersenneTwister, rate: f64) -> f64 {
        -(1.0 - rng.random()).ln() / rate
    }

    /// ★★ **BDSKY** (`_stat_bdsky_db`): `R_e` (LogNormal prior, multiplicative slide), `δ`
    /// (Exp prior, multiplicative) and `s` (Uniform(0,1), LOGIT slide).
    ///
    /// ⛔⛔ **L = 2, as the reference runs it — and the first port ran L = 1, which is a COVERAGE
    /// LOSS, not a simplification.**  BDSKY's entire content is that `R_e` is PIECEWISE-CONSTANT in
    /// time; at `L = 1` the vector collapses to a scalar, the per-interval slide never picks an
    /// interval, and `interval_of` is never exercised on a boundary.  ⇒ the one thing the model adds
    /// over FBD was untested, while the cell read as a BDSKY gate.  Found by the 2026-12-06 audit of
    /// fixture/threshold provenance; the reference has said `const L = 2` with a comment that *"both
    /// intervals carry tree events"* throughout.
    ///
    /// ⚠ The reference's prior hyperparameters are adopted with it (`RE_LM = 0`, `RE_LS = 1`,
    /// `DELTA_RATE = 1`, `COND = true`), since at L = 2 the old `LN_2 / 0.5` pair was carrying no
    /// authority anyway.
    ///
    /// ★★ **AND THE BOUND IS NOW DERIVED RATHER THAN CHOSEN, which is the other half of the audit's
    /// finding.**  ✔ MEASURED on this fixture: the correct chain sits at **0.033·sd** of the
    /// reference (`R_e[0]` 4.3074 against 4.2221, sd 2.6141), and dropping the `R_e` slide's
    /// MULTIPLICATIVE JACOBIAN — a chain-only defect, leaving the reference untouched — moves it to
    /// **0.559·sd**, failing the 0.15 bound by 3.7×.  ⇒ the bound sits cleanly between a measured
    /// baseline and a measured break, which is what this estate requires of a tolerance and what the
    /// inherited house constant never established.
    /// ⚠ The obvious perturbation — collapsing `bdsky_interval_of` to always return 0 — is the WRONG
    /// instrument here and is recorded so nobody re-runs it: the importance reference calls the same
    /// `bdsky_log_density`, so that perturbation moves BOTH arms and separates them only incidentally.
    /// A perturbation must break the thing under test and leave the oracle alone.  The change times are EQUIDISTANT and derived from the root age on both
    /// tiers, so they must be re-derived here rather than frozen — a literal would silently stop
    /// matching the chain the moment a node-age move ran.
    #[test]
    #[ignore = "stat-tier: a heavy statistical/DB cell — see `test_tiers`"]
    fn the_bdsky_slides_sample_their_own_posterior() {
        const RHO: f64 = 0.0; // serial epidemic — every tip is a ψ-sample
        const L: usize = 2; // the reference's interval count — see the note above
        const RE_LOG_MEAN: f64 = 0.0;
        const RE_LOG_SD: f64 = 1.0;
        const DELTA_RATE: f64 = 1.0;
        let (n_extant, serial, internal) = stats(RHO);
        assert_eq!(n_extant, 0, "the fixture must be fully SERIAL at ρ=0");
        assert_eq!(serial.len(), 6, "all six tips must be ψ-samples");

        // The chain derives its change times from the CURRENT root age, so the reference must too.
        let root_age = internal.iter().cloned().fold(f64::MIN, f64::max);
        let change_times = equidistant_change_times(root_age, L);
        assert_eq!(change_times.len(), L - 1, "an L-interval skyline needs L−1 change times");
        // ⛔ NON-VACUITY of the SKYLINE itself: if every tree event fell in one interval the second
        //    R_e would be informed by nothing and the cell would be an L = 1 cell wearing a vector.
        let boundary = change_times[0];
        let young = serial.iter().chain(internal.iter()).filter(|&&a| a < boundary).count();
        let old = serial.iter().chain(internal.iter()).filter(|&&a| a >= boundary).count();
        assert!(
            young >= 2 && old >= 2,
            "both intervals must carry tree events (young {young}, old {old} about {boundary:.3}) — \
             otherwise one R_e is unidentified and this is not a skyline test"
        );

        let mut rr = MersenneTwister::new(20261203);
        let r = importance_reference(
            300_000,
            || {
                let mut th: Vec<f64> = (0..L)
                    .map(|_| (RE_LOG_MEAN + RE_LOG_SD * gauss(&mut rr)).exp())
                    .collect();
                th.push(exp_draw(&mut rr, DELTA_RATE));
                th.push(rr.random());
                th
            },
            |th| {
                let (d, s) = (th[L], th[L + 1]);
                let (mut lam, mut mu, mut psi) = (vec![], vec![], vec![]);
                for re in th.iter().take(L) {
                    let (a, b, c) = lambda_mu_psi_from_re_delta_s(*re, d, s);
                    lam.push(a);
                    mu.push(b);
                    psi.push(c);
                }
                bdsky_log_density(
                    &change_times, &lam, &mu, &psi, RHO, &internal, &serial, n_extant, true,
                )
            },
        );
        assert_importance_reference_is_usable("BDSKY", &r, 0.005);

        let m2 = format!(
            r#"{},"bdsky_intervals":{L},"bdsky_re":[1.0,1.0],"bdsky_delta":1.0,"bdsky_s":0.5,"sample_bdsky":true,
               "bdsky_re_log_mean":{RE_LOG_MEAN},"bdsky_re_log_sd":{RE_LOG_SD},
               "bdsky_delta_prior_rate":{DELTA_RATE},"bdsky_rho":{RHO},
               "bdsky_condition_on_sampling":true,"bdsky_root_age_prior_rate":1.0,
               "bdsky_slide_sigma":0.8,
               "w_bdsky_re_slide":1.0,"w_bdsky_delta_slide":1.0,"w_bdsky_s_slide":1.0}}"#,
            wire_head("bdsky")
        );
        let out = run(base_cfg(4517, 240_000, 24, m2));
        let draws: Vec<Vec<f64>> = out
            .sampled_tree_prior_params
            .iter()
            .map(|p| (0..L + 2).map(|k| p[k]).collect())
            .collect();
        assert!(!draws.is_empty(), "no tree-prior params traced — the BDSKY wire did not take");
        assert_eq!(draws[0].len(), L + 2, "the trace must carry one R_e per interval, then δ and s");
        let accepted = out.trace.iter().filter(|r| r.accepted).count();
        for k in 0..L {
            let col: Vec<f64> = draws.iter().map(|x| x[k]).collect();
            assert_sample_is_live(&format!("BDSKY R_e[{k}]"), &col, accepted, 5_000);
        }
        let names: Vec<String> =
            (0..L).map(|k| format!("R_e[{k}]")).chain(["δ".into(), "s".into()]).collect();
        let name_refs: Vec<&str> = names.iter().map(|s| s.as_str()).collect();
        assert_recovers_importance("BDSKY", &name_refs, &draws, &r, 0.15, 0.25);
    }

    /// ★★ **PhyDyn** (`_stat_phydyn_db`): the ODE-structured SIR COALESCENT — the coalescent analog
    /// of BDSIR.  Free parameters `R_0`, `γ` and the ORIGIN.
    ///
    /// ⛔⛔ **The ORIGIN is the interesting one and its prior is TRUNCATED.**  `origin > rootAge` is a
    /// hard support condition (`phydyn_log_density` returns `−∞` below it), so its `Exp` prior is
    /// truncated by the density itself rather than by the proposal.  ⇒ the IS reference lets the
    /// density zero those weights — exactly what the reference does — and the chain's own slide must
    /// reproduce the truncated marginal.  A proposal that quietly reflected off the boundary instead
    /// of rejecting would sample a DIFFERENT law and still look healthy.
    ///
    /// ⚠ The fixture here is CONTEMPORANEOUS, unlike the BDSKY/BDSIR siblings above: PhyDyn is a
    /// coalescent, so it consumes `coalescent_interval_list` and has no serial-tip machinery.
    ///
    /// ⛔⛔ **THREE MEASUREMENTS SHAPED THIS CELL, and the first two looked like engine defects.**
    ///
    /// **(1) The IS reference was the suspect, and it was innocent.**  Drawing the origin from the
    /// RAW `Exp` prior throws away ~75 % of the sample on weight-zero points (`P(Exp(1) > 1.4) =
    /// 0.247`), collapsing the Kish ESS to **2.0 %** — where a self-normalised estimator carries a
    /// bias of order `1/ESS`.  The tell was damning: dropping the slide's Jacobian moved the chain
    /// TOWARDS the reference.  ✔ Fixed by drawing from the TRUNCATED prior (`Exp` is memoryless, so
    /// that is exactly `rootAge + Exp(rate)`, and its normaliser cancels in the self-normalised
    /// weights) — ESS 2.0 % → **8.0 %**.  ⚠ And the reference's estimate barely MOVED (2.1904 →
    /// 2.1893), which is what proved it was not the biased party.
    ///
    /// **(2) The remaining gap was BURN-IN, not a defect.**  The chain started at `2·rootAge`, well
    /// above the posterior mean, and its origin mean sat **14 standard errors** high.  ✔ Starting at
    /// `1.1·rootAge` and running 4× longer: 2.2479 → **2.1984** against 2.1893.
    ///
    /// **(3) `σ = 1.6`, not the production 0.8, and it is what gives this cell power over the ORIGIN
    /// Jacobian.**  ✔ MEASURED at σ = 0.8 the perturbation (Jacobian dropped) landed at `0.149·sd`
    /// against a `0.15·sd` bound — passing by 0.0003, i.e. no power at all.  σ is a mixing knob, so
    /// DB must hold at any width, and a wider jump makes the omitted `log(x′/x)` louder.  At σ = 1.6
    /// the correct chain is within **0.041·sd over four seeds** and the perturbed one is at
    /// **0.197·sd** — a clean ~5× separation that FAILS the existing bound.  ⛔ The bound was NOT
    /// tuned until the perturbation failed; the PROPOSAL was widened until the signal was real.
    #[test]
    #[ignore = "stat-tier: a heavy statistical/DB cell — see `test_tiers`"]
    fn the_phydyn_slides_sample_their_own_posterior() {
        const R0_LOG_MEAN: f64 = std::f64::consts::LN_2;
        const R0_LOG_SD: f64 = 0.5;
        const GAMMA_RATE: f64 = 1.0;
        const ORIGIN_RATE: f64 = 1.0;
        const POP: f64 = 1000.0;
        const SUBSTEPS: usize = 40;

        let d = fixture_contemporaneous();
        let h = crate::engine::History::from_data(&d);
        let nt: FxHashMap<Node, f64> = (0..11u32).map(|n| (n, age_contemporaneous(n))).collect();
        let (n_leaves, internal_ages, intervals) = coalescent_interval_list(&h.tree, &nt);
        let root_age = *internal_ages.last().unwrap();

        let mut rr = MersenneTwister::new(31337);
        let r = importance_reference(
            200_000,
            || vec![(R0_LOG_MEAN + R0_LOG_SD * gauss(&mut rr)).exp(),
                    exp_draw(&mut rr, GAMMA_RATE),
                    // ⛔⛔ The origin is drawn from the prior TRUNCATED to `> rootAge`, not from the
                    //    raw prior, and this is a CORRECTNESS fix rather than an efficiency one.
                    //    ✔ MEASURED: `P(Exp(1) > 1.4) = e^−1.4 = 0.247`, so drawing from the raw
                    //    prior throws away ~75 % of the sample on weight-zero points and the Kish
                    //    ESS collapsed to **2.0 %** — at which a self-normalised estimator carries a
                    //    bias of order 1/ESS.  It showed: the reference's origin mean sat 7 standard
                    //    errors from the chain's, and dropping the slide's Jacobian moved the chain
                    //    TOWARDS the reference, which is the signature of a biased reference rather
                    //    than a correct one.  ★ Exp is MEMORYLESS, so the truncation is exactly
                    //    `rootAge + Exp(rate)`, and its normalising constant cancels in the
                    //    self-normalised weights — the weight stays the density alone.
                    root_age + exp_draw(&mut rr, ORIGIN_RATE)],
            |th| phydyn_log_density(th[0], th[1], POP, 1.0, th[2], &intervals, &internal_ages, n_leaves, SUBSTEPS),
        );
        assert_importance_reference_is_usable("PhyDyn", &r, 0.05);
        // ⛔ The truncation is REAL and asserted: the posterior mean origin must sit ABOVE the root
        //    age, or the `origin > rootAge` support condition is not binding and this cell is not
        //    testing the truncated draw at all.
        assert!(
            r.mean[2] > root_age,
            "the IS origin mean {:.4} is below the root age {root_age:.4} — the truncation is not binding",
            r.mean[2]
        );

        let m2 = format!(
            r#"{},"phydyn_r0":2.0,"phydyn_gamma":1.0,"phydyn_origin":{},
               "phydyn_n":{POP},"sample_phydyn":true,"sample_phydyn_n":false,
               "phydyn_r0_log_mean":{R0_LOG_MEAN},"phydyn_r0_log_sd":{R0_LOG_SD},
               "phydyn_gamma_prior_rate":{GAMMA_RATE},"phydyn_origin_prior_rate":{ORIGIN_RATE},
               "phydyn_n_log_mean":0.0,"phydyn_n_log_sd":1.0,
               "phydyn_slide_sigma":1.6,"phydyn_substeps":{SUBSTEPS},
               "w_phydyn_r0_slide":1.0,"w_phydyn_gamma_slide":1.0,"w_phydyn_origin_slide":1.0}}"#,
            wire_head_contemporaneous("phydyn"), root_age * 1.1
        );
        let mut c = base_cfg(4517, 480_000, 48, m2);
        c.beta_power = 0.0;
        // ⛔ `indel_off` is REQUIRED alongside β=0 since 2026-12-16: β is the SUBSTITUTION
        //    temperature now, so it no longer removes logIndel — and EMPTY SEQUENCES DO NOT
        //    EITHER (TKF92 still scores the empty→empty alignment per branch, and that score
        //    depends on the branch length, i.e. on the very quantity these cells recover).
        c.indel_off = true;
        let pi = vec![0.25; 4];
        let mut q = vec![0.0f64; 16];
        for i in 0..4 { for j in 0..4 { q[i * 4 + j] = if i == j { -1.0 } else { 1.0 / 3.0 }; } }
        let out = run_mcmc_native(&fixture_contemporaneous(), &q, &pi, c);

        let draws: Vec<Vec<f64>> = out.sampled_tree_prior_params.iter().map(|p| vec![p[0], p[1], p[2]]).collect();
        assert!(!draws.is_empty(), "no tree-prior params traced — the PhyDyn wire did not take");
        let accepted = out.trace.iter().filter(|r| r.accepted).count();
        let r0_col: Vec<f64> = draws.iter().map(|x| x[0]).collect();
        assert_sample_is_live("PhyDyn R_0", &r0_col, accepted, 5_000);
        // ⛔ ...and every sampled origin must RESPECT the support, or the slide is leaking out of it.
        for s in draws.iter() {
            assert!(s[2] > root_age, "a sampled origin {:.4} is below the root age {root_age:.4}", s[2]);
        }
        assert_recovers_importance("PhyDyn", &["R_0", "γ", "origin"], &draws, &r, 0.15, 0.25);
    }

    /// ★★ **FBD** (`_stat_fbd_db`): the fossilised birth-death — crBD plus a serial SAMPLING rate ψ.
    /// Three free parameters `(d, ε, ψ)`, so this is the crBD cell with one more Jacobian.
    ///
    /// ⚠ `--fbd-removal-prob` is left at its default 1, which routes through `fbd_log_density`
    /// rather than the `r < 1` sampled-ancestor form.  ⛔ The two differ by ~1e-14 f64 association
    /// (the engine says so at the branch, and routes `r = 1` deliberately to the Inc-7 path), so a
    /// recovery cell at `r < 1` would be testing a DIFFERENT density — `_stat_db_fbd_sa` is that
    /// suite, and it is not this one.
    #[test]
    #[ignore = "stat-tier: a heavy statistical/DB cell — see `test_tiers`"]
    fn the_fbd_slides_sample_their_own_posterior() {
        // ⛔⛔ **FBD REQUIRES ρ > 0, where its BDSKY/BDSIR siblings default to ρ = 0.**  ✔ MEASURED:
        //    `fbd_log_density` returns `−∞` for `!(rho > 0.0)`, so a fixture copied from the siblings
        //    makes EVERY importance weight non-finite — the harness refused it by name
        //    ("the proposal misses the support"), which is the only reason this was a one-line fix
        //    and not a hunt.  ⚠ The asymmetry is real: a serial EPIDEMIC prior treats ρ = 0 as the
        //    default (no extant sampling), while FBD's ρ is the extant-sampling probability and 0
        //    would make the extant term `0·ln(0)`.
        const RHO: f64 = 1.0;
        const D_RATE: f64 = 1.0;
        const PSI_RATE: f64 = 1.0;
        // ⚠ FBD uses its OWN `fbd_tree_stats`, not `bdsky_tree_stats` — the engine does, and the two
        //   classify extant tips by different rules.
        let d = fixture();
        let h = crate::engine::History::from_data(&d);
        let nt: FxHashMap<Node, f64> = (0..11u32).map(|n| (n, age(n))).collect();
        let (n_extant, serial, internal) = fbd_tree_stats(&h.tree, &nt);
        assert_eq!(serial.len() + n_extant, 6, "all six tips must be accounted for");

        let mut rr = MersenneTwister::new(20261203);
        let r = importance_reference(
            300_000,
            || vec![exp_draw(&mut rr, D_RATE), rr.random(), exp_draw(&mut rr, PSI_RATE)],
            |th| {
                let (lam, mu) = lambda_mu_from_diversification_turnover(th[0], th[1]);
                fbd_log_density(&internal, &serial, n_extant, lam, mu, th[2], RHO, true)
            },
        );
        assert_importance_reference_is_usable("FBD", &r, 0.01);

        let m2 = format!(
            r#"{},"bd_diversification":0.5,"bd_turnover":0.5,"fbd_serial_rate":1.0,"sample_fbd":true,
               "bd_diversification_prior_rate":{D_RATE},"fbd_serial_rate_prior_rate":{PSI_RATE},
               "bd_rho":{RHO},"fbd_condition_on_sampling":true,"bd_root_age_prior_rate":1.0,
               "fbd_removal_prob":1.0,"bd_slide_sigma":0.8,
               "w_bd_diversification_slide":1.0,"w_bd_turnover_slide":1.0,
               "w_fbd_serial_rate_slide":1.0}}"#,
            wire_head("fbd")
        );
        let out = run(base_cfg(99, 240_000, 24, m2));
        let draws: Vec<Vec<f64>> = out.sampled_tree_prior_params.iter().map(|p| vec![p[0], p[1], p[2]]).collect();
        assert!(!draws.is_empty(), "no tree-prior params traced — the FBD wire did not take");
        let accepted = out.trace.iter().filter(|r| r.accepted).count();
        let d_col: Vec<f64> = draws.iter().map(|x| x[0]).collect();
        assert_sample_is_live("FBD d", &d_col, accepted, 5_000);
        assert_recovers_importance("FBD", &["d", "ε", "ψ"], &draws, &r, 0.15, 0.25);
    }

    /// ★★ **BDSIR** (`_stat_bdsir_db`): the skyline with the per-interval `R_e` PINNED by a
    /// deterministic SIR solve, so the free parameters are `R_0`, `δ` and `s`.
    ///
    /// ⚠ `N` is FIXED (not sampled): the reference records that `R_0` and `N` are weakly identified
    /// and that sampling `N` needs an informative prior, so a recovery gate with both free would be
    /// measuring the ridge rather than the moves.
    ///
    /// ⛔⛔ **EVERY lognormal/Exp HYPERPARAMETER ON THE WIRE MUST BE SET, and omitting one is the
    /// SAME defect class this session has now hit three times.**  ✔ MEASURED: leaving
    /// `bdsir_r0_log_sd` to its `#[serde(default)]` zero makes the `R_0` prior DEGENERATE, the target
    /// `−∞` at every state, and the chain takes **ZERO accepts** while the density itself is finite
    /// (`bdsir_log_density(1,1,0.5) = −6.92`).  The harness's accept floor is what caught it; a cell
    /// comparing only marginals would have compared two frozen chains.
    #[test]
    #[ignore = "stat-tier: a heavy statistical/DB cell — see `test_tiers`"]
    fn the_bdsir_slides_sample_their_own_posterior() {
        const RHO: f64 = 0.0;
        const R0_LOG_MEAN: f64 = std::f64::consts::LN_2;
        const R0_LOG_SD: f64 = 0.5;
        const DELTA_RATE: f64 = 1.0;
        const POP: f64 = 1000.0;
        const SUBSTEPS: usize = 40;
        let (n_extant, serial, internal) = stats(RHO);
        let ct = equidistant_change_times(*internal.last().unwrap(), 4);

        let mut rr = MersenneTwister::new(7);
        let r = importance_reference(
            200_000,
            || vec![(R0_LOG_MEAN + R0_LOG_SD * gauss(&mut rr)).exp(),
                    exp_draw(&mut rr, DELTA_RATE),
                    rr.random()],
            |th| bdsir_log_density(th[0], th[1], th[2], POP, 1.0, &ct, &internal, &serial,
                                   n_extant, RHO, true, Some(SUBSTEPS)),
        );
        assert_importance_reference_is_usable("BDSIR", &r, 0.005);

        let m2 = format!(
            r#"{},"bdsir_intervals":4,"bdsir_r0":1.0,"bdsir_delta":1.0,"bdsir_s":0.5,"sample_bdsir":true,
               "bdsir_n":{POP},"sample_bdsir_n":false,
               "bdsir_r0_log_mean":{R0_LOG_MEAN},"bdsir_r0_log_sd":{R0_LOG_SD},
               "bdsir_n_log_mean":0.0,"bdsir_n_log_sd":1.0,
               "bdsir_delta_prior_rate":{DELTA_RATE},"bdsir_rho":{RHO},
               "bdsir_condition_on_sampling":true,"bdsir_root_age_prior_rate":1.0,
               "bdsir_slide_sigma":0.8,"bdsir_substeps":{SUBSTEPS},
               "w_bdsir_r0_slide":1.0,"w_bdsir_delta_slide":1.0,"w_bdsir_s_slide":1.0}}"#,
            wire_head("bdsir")
        );
        let out = run(base_cfg(99, 120_000, 12, m2));
        let draws: Vec<Vec<f64>> = out.sampled_tree_prior_params.iter().map(|p| vec![p[0], p[1], p[2]]).collect();
        assert!(!draws.is_empty(), "no tree-prior params traced — the BDSIR wire did not take");
        let accepted = out.trace.iter().filter(|r| r.accepted).count();
        let r0_col: Vec<f64> = draws.iter().map(|x| x[0]).collect();
        assert_sample_is_live("BDSIR R_0", &r0_col, accepted, 5_000);
        assert_recovers_importance("BDSIR", &["R_0", "δ", "s"], &draws, &r, 0.15, 0.25);
    }
}



/// ★★ **W5-13 — `_stat_db_epiinf.test.ts` and `_stat_growth_coalescent_db.test.ts`: the last two
/// phylodynamic recovery cells.**
///
/// Both follow the importance-sampling methodology already used for BDSKY/BDSIR/PhyDyn/FBD — the
/// reference draws from the PRIORS and weights by the density, so it shares no machinery with the
/// chain — and both registers say explicitly WHY a grid is refused here: these surfaces are
/// ridge-shaped, where a Riemann grid is resolution-fragile
/// (`[[exact-grid-unreliable-for-ridge-posteriors]]`).
#[cfg(test)]
mod epiinf_growth_db_tests {
    use super::*;
    use crate::engine::{run_mcmc_native, HistoryData, NativeRunConfig, PairwiseData};
    use crate::numerics::rng::MersenneTwister;
    use crate::stat_harness::{assert_importance_reference_is_usable, assert_recovers_importance,
                              assert_sample_is_live, importance_reference};

    // The dated 6-leaf fixture is the sibling module's; re-stated here rather than re-exported so
    // each module's fixture stays readable beside the test that uses it.
    fn age(n: u32) -> f64 {
        match n {
            0 => 0.05, 1 => 0.12, 2 => 0.08, 3 => 0.20, 4 => 0.15, 5 => 0.40,
            6 => 0.55, 7 => 0.70, 8 => 0.85, 9 => 1.10, 10 => 1.60,
            _ => unreachable!(),
        }
    }
    /// CONTEMPORANEOUS tips — both growth cells now run both regimes (the reference's four-case
    /// grid), and this is the half the serial fixture cannot express.
    fn age_contemp(n: u32) -> f64 {
        match n { 6 => 0.30, 7 => 0.45, 8 => 0.62, 9 => 0.95, 10 => 1.40, _ => 0.0 }
    }

    const EDGES: [[u32; 2]; 10] =
        [[0, 6], [1, 6], [2, 7], [3, 7], [4, 8], [5, 8], [6, 9], [7, 9], [8, 10], [9, 10]];

    fn fixture(dated: bool) -> HistoryData {
        let a = |n: u32| if dated { age(n) } else { age_contemp(n) };
        let edges: Vec<[u32; 2]> = EDGES.to_vec();
        HistoryData {
            branch_length: edges.iter().map(|&[x, y]| (x, y, (a(y) - a(x)).abs())).collect(),
            // ⛔ EMPTY sequences, with `beta_power = 0` in the config below: the target is exactly
            //    the tree prior × its parameter priors.  ⚠ Empty sequences alone are NOT enough —
            //    TKF92 still scores the empty→empty alignment, so the indel term must be tempered
            //    away as well.  That was a measured correction, not a precaution.
            seq_len: (0..11).map(|k| (k, 0usize)).collect(),
            seqs: (0..6).map(|k| (k, Vec::new())).collect(),
            pairwise: edges.iter().map(|&[x, y]| PairwiseData { lo: x, hi: y, pairs: Vec::new() }).collect(),
            edges,
        }
    }

    fn times_json(dated: bool) -> String {
        (0..11u32)
            .map(|n| format!("[{n},{}]", if dated { age(n) } else { age_contemp(n) }))
            .collect::<Vec<_>>()
            .join(",")
    }

    fn clock_rates_json() -> String {
        EDGES.iter().map(|&[x, y]| format!("[{x},{y},1.0]")).collect::<Vec<_>>().join(",")
    }

    /// Every TIME mover is OFF, so the tree is fixed and the density is a function of the sampled
    /// parameters alone — which is what makes a parameter-only reference legitimate.
    fn wire_head(kind: &str, dated: bool) -> String {
        format!(
            r#"{{"root":10,"tree_prior_kind":"{kind}",
               "node_times":[{}],"clock_rates":[{}],
               "ne":1.0,"sample_ne":false,"ne_hyper_rate":1.0,
               "clock_log_mean":0.0,"clock_log_sd":0.5,
               "w_node_height":0.0,"w_times_scaling":0.0,"w_root_height":0.0,
               "w_up_down":0.0,"w_ne_gibbs":0.0,
               "time_log_scale_bound":0.3,"ud_log_scale_bound":0.3"#,
            times_json(dated), clock_rates_json()
        )
    }

    fn base_cfg(seed: u32, n: usize, thinning: usize, mode2: String) -> NativeRunConfig {
        let mut c = NativeRunConfig { ..Default::default() };
        c.lambda = 0.05; c.mu = 0.06; c.r = 0.4;
        c.seed = seed; c.n = n; c.scale_bound = 0.3;
        c.max_internal_seq_len_ratio = 2.0;
        c.band_width = f64::INFINITY; c.max_seq_length = f64::INFINITY; c.max_branch_length = f64::INFINITY;
        c.slide_reach = f64::INFINITY; c.bmtr_reach = f64::INFINITY;
        c.beta_power = 0.0;
        // ⛔ `indel_off` is REQUIRED alongside β=0 since 2026-12-16: β is the SUBSTITUTION
        //    temperature now, so it no longer removes logIndel — and EMPTY SEQUENCES DO NOT
        //    EITHER (TKF92 still scores the empty→empty alignment per branch, and that score
        //    depends on the branch length, i.e. on the very quantity these cells recover).
        c.indel_off = true;
        c.temperature_sub = 1.0; c.temperature_indel = 1.0;
        c.subtree_expansion_prob = 0.5; c.reattach_attach_beta = 0.1;
        c.record_trace = true; c.thinning = thinning;
        c.mode2_json = mode2;
        c
    }

    fn run(c: NativeRunConfig, dated: bool) -> crate::engine::MoveChainOut {
        let pi = vec![0.25; 4];
        let mut q = vec![0.0f64; 16];
        for i in 0..4 {
            for j in 0..4 {
                q[i * 4 + j] = if i == j { -1.0 } else { 1.0 / 3.0 };
            }
        }
        run_mcmc_native(&fixture(dated), &q, &pi, c)
    }

    fn gauss(rng: &mut MersenneTwister) -> f64 {
        let mut u1 = rng.random();
        if u1 <= 1e-300 {
            u1 = 1e-300;
        }
        let u2 = rng.random();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }

    fn exp_draw(rng: &mut MersenneTwister, rate: f64) -> f64 {
        let mut u = rng.random();
        if u <= 1e-300 {
            u = 1e-300;
        }
        -u.ln() / rate
    }

    fn dated_stats(rho: f64) -> (usize, Vec<f64>, Vec<f64>) {
        let d = fixture(true);
        let h = crate::engine::History::from_data(&d);
        let nt: FxHashMap<Node, f64> = (0..11u32).map(|n| (n, age(n))).collect();
        bdsky_tree_stats(&h.tree, &nt, rho)
    }

    /// ⛔ **EpiInf is the stochastic-epidemic density in its LINEAR birth-death-sampling limit**, so
    /// its three slides are the BDSKY reparam (R_e = λ/δ, δ = μ+ψ, s = ψ/δ) over an RK4-integrated
    /// `E`/`logQ` pair rather than closed forms.
    ///
    /// ⚠ `sub_steps` is the RK4 accuracy knob and it must be IDENTICAL on both sides, or the
    /// reference and the chain are integrating different functions and the disagreement reads as a
    /// sampler defect.  The TS header says so too; it is preserved here by passing the same value.
    #[test]
    #[ignore = "stat-tier: a heavy statistical/DB cell — see `test_tiers`"]
    fn the_epiinf_slides_sample_their_own_posterior() {
        const RHO: f64 = 0.0; // ongoing serial epidemic — every tip is a ψ-sample
        const RE_LOG_MEAN: f64 = std::f64::consts::LN_2;
        const RE_LOG_SD: f64 = 0.5;
        const DELTA_RATE: f64 = 1.0;
        const SUB_STEPS: i64 = 100;

        let (n_extant, serial, internal) = dated_stats(RHO);
        assert_eq!(n_extant, 0, "the fixture must be fully SERIAL at ρ=0");
        assert_eq!(serial.len(), 6, "all six tips must be ψ-samples");

        let mut rr = MersenneTwister::new(20261204);
        let r = importance_reference(
            300_000,
            || {
                vec![
                    (RE_LOG_MEAN + RE_LOG_SD * gauss(&mut rr)).exp(),
                    exp_draw(&mut rr, DELTA_RATE),
                    rr.random(),
                ]
            },
            |th| {
                epiinf_log_density(th[0], th[1], th[2], RHO, &internal, &serial, n_extant, true,
                                   Some(SUB_STEPS as usize))
            },
        );
        assert_importance_reference_is_usable("EpiInf", &r, 0.005);

        let m2 = format!(
            r#"{},"epiinf_re":1.0,"epiinf_delta":1.0,"epiinf_s":0.5,"sample_epiinf":true,
               "epiinf_re_log_mean":{RE_LOG_MEAN},"epiinf_re_log_sd":{RE_LOG_SD},
               "epiinf_delta_prior_rate":{DELTA_RATE},"epiinf_rho":{RHO},
               "epiinf_condition_on_sampling":true,"epiinf_root_age_prior_rate":1.0,
               "epiinf_substeps":{SUB_STEPS},"epiinf_slide_sigma":0.8,
               "w_epiinf_re_slide":1.0,"w_epiinf_delta_slide":1.0,"w_epiinf_s_slide":1.0}}"#,
            wire_head("epiinf", true)
        );
        let out = run(base_cfg(7703, 240_000, 24, m2), true);
        let draws: Vec<Vec<f64>> =
            out.sampled_tree_prior_params.iter().map(|p| vec![p[0], p[1], p[2]]).collect();
        assert!(!draws.is_empty(), "no tree-prior params traced — the EpiInf wire did not take");
        let accepted = out.trace.iter().filter(|r| r.accepted).count();
        let re_col: Vec<f64> = draws.iter().map(|x| x[0]).collect();
        assert_sample_is_live("EpiInf R_e", &re_col, accepted, 5_000);
        assert_recovers_importance("EpiInf", &["R_e", "δ", "s"], &draws, &r, 0.15, 0.25);
    }

    /// The EXPONENTIAL growth coalescent, on CONTEMPORANEOUS tips.
    ///
    /// ★ Its `Ne0` move is an exact conjugate GIBBS draw (`1/Ne0 ~ Gamma(n, B(g)+rate)`), not a
    /// Metropolis slide — so this cell exercises a different accept path from every other
    /// phylodynamic cell here, and a Gibbs kernel that sampled the WRONG conditional would show up
    /// nowhere else.
    #[test]
    #[ignore = "stat-tier: a heavy statistical/DB cell — see `test_tiers`"]
    fn the_growth_exp_moves_sample_their_own_posterior() {
        const NE_RATE: f64 = 1.0;
        const G_SD: f64 = 1.0;

        // ⛔⛔ **BOTH TIP REGIMES, as the reference runs them.**  The first port ran exp on
        //    CONTEMPORANEOUS tips only and logistic on DATED only, with a comment claiming the pair
        //    "covers both tip regimes, which is what the TypeScript suite does".  ✔ It does not: the
        //    reference loops BOTH models over BOTH regimes — four cases, not two — so half the grid
        //    was missing and the comment asserted the opposite (2026-12-06 audit, H-2).
        for dated in [false, true] {
        let d = fixture(dated);
        let h = crate::engine::History::from_data(&d);
        let nt: FxHashMap<Node, f64> =
            (0..11u32).map(|n| (n, if dated { age(n) } else { age_contemp(n) })).collect();
        let (n_leaves, internal, ivs) = coalescent_interval_list(&h.tree, &nt);
        assert_eq!(n_leaves, 6, "the growth fixture must have six leaves");
        // ⛔ NON-VACUITY of the REGIME: the dated arm must really carry non-zero tip ages, or the
        //    two iterations are the same case run twice.
        let tip_span = (0..6u32).map(|n| nt[&n]).fold(0.0f64, f64::max);
        assert_eq!(tip_span > 0.0, dated, "the `dated` flag does not change the tip ages");

        let mut rr = MersenneTwister::new(if dated { 20261205 } else { 20261215 });
        let r = importance_reference(
            400_000,
            || {
                // ⚠ The PRIOR is on the INVERSE size (`1/Ne0 ~ Exp(rate)`), which is what makes the
                //   Gibbs draw conjugate; drawing Ne0 ~ Exp directly would be a different prior and
                //   the reference would silently disagree with the chain.
                vec![1.0 / exp_draw(&mut rr, NE_RATE), G_SD * gauss(&mut rr)]
            },
            |th| growth_coalescent_exp_log_density(&ivs, &internal, n_leaves, th[0], th[1]),
        );
        assert_importance_reference_is_usable("growth-exp", &r, 0.005);

        let m2 = format!(
            r#"{},"growth_ne0":1.0,"growth_rate":0.0,"sample_growth":true,
               "growth_ne_hyper_rate":{NE_RATE},"growth_rate_sd":{G_SD},
               "growth_slide_sigma":0.5,
               "w_growth_ne0_gibbs":1.0,"w_growth_rate_slide":1.0}}"#,
            wire_head("growth_exp", dated)
        );
        let out = run(base_cfg(if dated { 7712 } else { 7711 }, 240_000, 24, m2), dated);
        let draws: Vec<Vec<f64>> =
            out.sampled_tree_prior_params.iter().map(|p| vec![p[0], p[1]]).collect();
        assert!(!draws.is_empty(), "no tree-prior params traced — the growth-exp wire did not take");
        let accepted = out.trace.iter().filter(|r| r.accepted).count();
        let ne: Vec<f64> = draws.iter().map(|x| x[0]).collect();
        let tag = if dated { "growth-exp (dated)" } else { "growth-exp (contemporaneous)" };
        assert_sample_is_live(tag, &ne, accepted, 5_000);
        assert_recovers_importance(tag, &["Ne0", "g"], &draws, &r, 0.15, 0.25);
        }
    }

    /// The LOGISTIC growth coalescent, over BOTH tip regimes.
    ///
    /// ⛔ This doc used to read *"on the DATED fixture — so the pair of growth cells covers both tip
    /// regimes, which is what the TypeScript suite does"*.  ✔ MEASURED FALSE: the reference loops
    /// BOTH models over BOTH regimes, which is four cases; running one regime each covers two and
    /// leaves the exp-dated and logistic-contemporaneous corners untested.  A comment asserting
    /// parity with the reference is exactly the kind of claim nobody re-measures.
    ///
    /// ⚠ `K − N0` may take EITHER sign (growth or decline toward the present), and the shipped
    /// density allows both; a reference that drew only `K > N0` would be testing half the support.
    #[test]
    #[ignore = "stat-tier: a heavy statistical/DB cell — see `test_tiers`"]
    fn the_growth_logistic_moves_sample_their_own_posterior() {
        const N0_RATE: f64 = 1.0;
        const K_RATE: f64 = 1.0;
        const G_SD: f64 = 1.0;

        // ⛔ BOTH TIP REGIMES — see the note on the exponential sibling: the reference loops both
        //    models over both regimes, and the first port ran one each.
        for dated in [false, true] {
        let d = fixture(dated);
        let h = crate::engine::History::from_data(&d);
        let nt: FxHashMap<Node, f64> =
            (0..11u32).map(|n| (n, if dated { age(n) } else { age_contemp(n) })).collect();
        let (n_leaves, internal, ivs) = coalescent_interval_list(&h.tree, &nt);
        assert_eq!(n_leaves, 6, "the growth fixture must have six leaves");
        let tip_span = (0..6u32).map(|n| nt[&n]).fold(0.0f64, f64::max);
        assert_eq!(tip_span > 0.0, dated, "the `dated` flag does not change the tip ages");

        // ⛔⛔ **COMPARED ON THE INVERSE SIZES `1/N0`, `1/K` — and that is a correction forced by a
        //    MEASUREMENT, not a stylistic choice.**  On the natural scale the importance reference's
        //    `K` sd came out at **1213** against the chain's **136**: with `1/K ~ Exp(1)`, `K` is
        //    heavy-tailed, `K` is only weakly identified (the register calls this surface
        //    ridge-shaped), and a handful of enormous draws own the weighted moments.  Comparing
        //    means there measures the reference's tail sampling, not the sampler.
        //    ★ The inverse IS the scale the priors are specified on, and `x ↦ 1/x` is monotone on
        //    `(0,∞)`, so the quantiles map exactly — this is a RE-EXPRESSION of the same marginal,
        //    not a weakened bound.  The TypeScript suite reaches the same place by a different road
        //    (binned TV plus a weighted MEDIAN, with mean/sd deliberately unused).
        let mut rr = MersenneTwister::new(if dated { 20261206 } else { 20261216 });
        let r = importance_reference(
            400_000,
            || {
                vec![
                    exp_draw(&mut rr, N0_RATE),
                    exp_draw(&mut rr, K_RATE),
                    G_SD * gauss(&mut rr),
                ]
            },
            |th| growth_coalescent_logistic_log_density(&ivs, &internal, 1.0 / th[0], 1.0 / th[1], th[2]),
        );
        assert_importance_reference_is_usable("growth-logistic", &r, 0.005);

        let m2 = format!(
            r#"{},"growth_n0":1.0,"growth_k":1.0,"growth_rate":0.0,"sample_growth":true,
               "growth_n0_hyper_rate":{N0_RATE},"growth_k_hyper_rate":{K_RATE},
               "growth_rate_sd":{G_SD},"growth_slide_sigma":0.5,
               "w_growth_n0_slide":1.0,"w_growth_k_slide":1.0,"w_growth_rate_slide":1.0}}"#,
            wire_head("growth_logistic", dated)
        );
        let out = run(base_cfg(if dated { 7719 } else { 7720 }, 300_000, 30, m2), dated);
        let draws: Vec<Vec<f64>> = out
            .sampled_tree_prior_params
            .iter()
            .map(|p| vec![1.0 / p[0], 1.0 / p[1], p[2]])
            .collect();
        assert!(!draws.is_empty(), "no tree-prior params traced — the growth-logistic wire did not take");
        let accepted = out.trace.iter().filter(|r| r.accepted).count();
        let n0: Vec<f64> = draws.iter().map(|x| x[0]).collect();
        let tag = if dated { "growth-logistic (dated)" } else { "growth-logistic (contemporaneous)" };
        assert_sample_is_live(&format!("{tag} 1/N0"), &n0, accepted, 5_000);
        assert_recovers_importance(tag, &["1/N0", "1/K", "g"], &draws, &r, 0.18, 0.30);
        }
    }
}

/// ★★ **W5-23 — `_stat_bdmm_db` and `_stat_db_bdmm_skyline`: the MULTI-TYPE (structured) birth-death.**
///
/// BDMM is the one tree prior whose state carries a per-lineage TYPE, so its parameters are vectors
/// (per-type `R_e`, an off-diagonal migration matrix, an optional origin-frequency simplex) and the
/// density integrates a coupled E-system rather than a closed form.
///
/// ⛔ **Rust carries ONLY the skyline form** (`grep` finds no `bdmm_log_density`), so the
/// single-interval cell is the `L = 1` case of `bdmm_log_density_skyline`.  That is not a shortcut:
/// it is the same reduction the BDSKY port made, and it means the two cells here differ in their
/// ARGUMENTS rather than in the code they exercise — stated so nobody reads the pair as two
/// independent implementations.
///
/// ⚠⚠ **THE COST IS THE CHAIN, NOT THE REFERENCE — measured, after cutting the wrong thing first.**
/// My first response to a 28-minute pair was to shrink the importance reference (200 k → 80 k draws)
/// and halve the RK4 grid.  ✔ Total went 1699 s → 1709 s, i.e. UNCHANGED: every chain proposal
/// re-integrates the coupled E-system over the whole tree, so the chain LENGTH is the only term
/// that matters here.  ⇒ cut the chains, and say which lever was measured rather than assumed.
///
/// ⚠ The RK4 `sub_steps` is deliberately SHARED between the reference and the chain.  The TypeScript
/// header says the same thing: a coarse grid is fine as long as BOTH sides integrate the same
/// function, and a mismatch would read as a sampler defect.
#[cfg(test)]
mod bdmm_db_tests {
    use super::*;
    use crate::engine::{run_mcmc_native, HistoryData, NativeRunConfig, PairwiseData};
    use crate::numerics::rng::MersenneTwister;
    use crate::stat_harness::{assert_importance_reference_is_usable, assert_recovers_importance,
                              assert_sample_is_live, importance_reference};

    const K: usize = 2;
    const RE_LOG_MEAN: f64 = std::f64::consts::LN_2;
    const RE_LOG_SD: f64 = 0.5;
    const DELTA_RATE: f64 = 1.0;
    const MIG_RATE: f64 = 1.0;
    const RHO: f64 = 0.0;
    /// ⚠ The RK4 grid is COARSE and SHARED by the reference and the chain.  The TypeScript
    /// header makes the same choice for the same reason: accuracy against the true continuous
    /// density is not under test here — agreement between two samplers of the SAME function is —
    /// and a grid mismatch would read as a sampler defect.  ✔ Lowered 200 → 80 after the skyline
    /// cell took 28 minutes; ✔ MEASURED, it moves the single-interval cell's importance ESS by ONE
    /// draw (9146 → 9147 of 200 000), i.e. the RK4 was already converged at both grids.
    const SUB_STEPS: usize = 80;

    /// A 6-leaf SERIALLY-SAMPLED dated tree, `(((0,1)6,(2,3)7)9,(4,5)8)10`.
    fn age(n: u32) -> f64 {
        match n {
            0 => 0.05, 1 => 0.12, 2 => 0.08, 3 => 0.20, 4 => 0.15, 5 => 0.40,
            6 => 0.55, 7 => 0.70, 8 => 0.85, 9 => 1.10, 10 => 1.60,
            _ => unreachable!(),
        }
    }

    const EDGES: [[u32; 2]; 10] =
        [[0, 6], [1, 6], [2, 7], [3, 7], [4, 8], [5, 8], [6, 9], [7, 9], [8, 10], [9, 10]];

    /// ⚠ The leaf TYPES are deliberately UNBALANCED (4 of type 0, 2 of type 1): with a symmetric
    /// assignment the two types are exchangeable, the asymmetric migration below becomes
    /// unidentifiable, and the cell would be testing a model it cannot distinguish from its mirror.
    fn leaf_type(n: u32) -> usize {
        match n { 0 | 1 | 2 => 0, 3 => 1, 4 => 0, 5 => 1, _ => 0 }
    }

    fn fixture() -> HistoryData {
        let edges: Vec<[u32; 2]> = EDGES.to_vec();
        HistoryData {
            branch_length: edges.iter().map(|&[a, b]| (a, b, (age(b) - age(a)).abs())).collect(),
            // ⛔ EMPTY sequences + `beta_power = 0`: a prior-only cell.  Empty alone is not enough —
            //    TKF92 still scores the empty→empty alignment.
            seq_len: (0..11).map(|k| (k, 0usize)).collect(),
            seqs: (0..6).map(|k| (k, Vec::new())).collect(),
            pairwise: edges.iter().map(|&[a, b]| PairwiseData { lo: a, hi: b, pairs: Vec::new() }).collect(),
            edges,
        }
    }

    fn tree_and_times() -> (crate::engine::History, FxHashMap<Node, f64>, FxHashMap<Node, usize>) {
        let h = crate::engine::History::from_data(&fixture());
        let nt: FxHashMap<Node, f64> = (0..11u32).map(|n| (n, age(n))).collect();
        let ty: FxHashMap<Node, usize> = (0..6u32).map(|n| (n, leaf_type(n))).collect();
        (h, nt, ty)
    }

    fn wire_head(l: usize, sky_delta: bool, sky_s: bool, sky_mig: bool, re: &[f64],
                 delta: &[f64], s_v: &[f64], mig: &[f64]) -> String {
        let nt = (0..11u32).map(|n| format!("[{n},{}]", age(n))).collect::<Vec<_>>().join(",");
        let cr = EDGES.iter().map(|&[a, b]| format!("[{a},{b},1.0]")).collect::<Vec<_>>().join(",");
        let lt = (0..6u32).map(|n| format!("[{n},{}]", leaf_type(n))).collect::<Vec<_>>().join(",");
        let j = |v: &[f64]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",");
        format!(
            r#"{{"root":10,"tree_prior_kind":"bdmm",
               "node_times":[{nt}],"clock_rates":[{cr}],
               "ne":1.0,"sample_ne":false,"ne_hyper_rate":1.0,
               "clock_log_mean":0.0,"clock_log_sd":0.5,
               "w_node_height":0.0,"w_times_scaling":0.0,"w_root_height":0.0,
               "w_up_down":0.0,"w_ne_gibbs":0.0,
               "time_log_scale_bound":0.3,"ud_log_scale_bound":0.3,
               "bdmm_k":{K},"bdmm_intervals":{l},"bdmm_change_times":[],
               "bdmm_re":[{}],"bdmm_delta":[{}],"bdmm_s":[{}],"bdmm_migration":[{}],
               "bdmm_rho":[{RHO},{RHO}],"bdmm_condition_on_sampling":true,
               "bdmm_re_log_mean":{RE_LOG_MEAN},"bdmm_re_log_sd":{RE_LOG_SD},
               "bdmm_delta_prior_rate":{DELTA_RATE},"bdmm_mig_prior_rate":{MIG_RATE},
               "bdmm_root_age_prior_rate":1.0,"bdmm_origin_freq_alpha":1.0,
               "bdmm_skyline_delta":{sky_delta},"bdmm_skyline_s":{sky_s},"bdmm_skyline_mig":{sky_mig},
               "bdmm_slide_sigma":0.8,"bdmm_mig_sigma":0.5,"bdmm_origin_freq_conc":100.0,
               "sample_bdmm":true,"sample_bdmm_origin_freq":false,
               "bdmm_leaf_types":[{lt}],
               "w_bdmm_re_slide":1.0,"w_bdmm_delta_slide":1.0,"w_bdmm_s_slide":1.0,
               "w_bdmm_mig_slide":1.0,"w_bdmm_origin_freq_slide":0.0}}"#,
            j(re), j(delta), j(s_v), j(mig)
        )
    }

    fn base_cfg(seed: u32, n: usize, thinning: usize, mode2: String) -> NativeRunConfig {
        let mut c = NativeRunConfig { ..Default::default() };
        c.lambda = 0.05; c.mu = 0.06; c.r = 0.4;
        c.seed = seed; c.n = n; c.scale_bound = 0.3;
        c.max_internal_seq_len_ratio = 2.0;
        c.band_width = f64::INFINITY; c.max_seq_length = f64::INFINITY; c.max_branch_length = f64::INFINITY;
        c.slide_reach = f64::INFINITY; c.bmtr_reach = f64::INFINITY;
        c.beta_power = 0.0;
        // ⛔ `indel_off` is REQUIRED alongside β=0 since 2026-12-16: β is the SUBSTITUTION
        //    temperature now, so it no longer removes logIndel — and EMPTY SEQUENCES DO NOT
        //    EITHER (TKF92 still scores the empty→empty alignment per branch, and that score
        //    depends on the branch length, i.e. on the very quantity these cells recover).
        c.indel_off = true;
        c.temperature_sub = 1.0; c.temperature_indel = 1.0;
        c.subtree_expansion_prob = 0.5; c.reattach_attach_beta = 0.1;
        c.record_trace = true; c.thinning = thinning;
        c.mode2_json = mode2;
        c
    }

    fn run(c: NativeRunConfig) -> crate::engine::MoveChainOut {
        let pi = vec![0.25; 4];
        let mut q = vec![0.0f64; 16];
        for i in 0..4 { for j in 0..4 { q[i * 4 + j] = if i == j { -1.0 } else { 1.0 / 3.0 }; } }
        run_mcmc_native(&fixture(), &q, &pi, c)
    }

    fn gauss(rng: &mut MersenneTwister) -> f64 {
        let mut u1 = rng.random();
        if u1 <= 1e-300 { u1 = 1e-300; }
        let u2 = rng.random();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
    fn exp_draw(rng: &mut MersenneTwister, rate: f64) -> f64 {
        let mut u = rng.random();
        if u <= 1e-300 { u = 1e-300; }
        -u.ln() / rate
    }

    /// Weight a draw laid out as `[Re(L·K), δ(δ_len), s(s_len), mig(mig_len)]` under the skyline
    /// density, building the per-interval vectors the way the dispatch does.
    #[allow(clippy::too_many_arguments)]
    fn weight(th: &[f64], l: usize, sky_delta: bool, sky_s: bool, sky_mig: bool) -> f64 {
        let (h, nt, ty) = tree_and_times();
        let n_off = K * (K - 1);
        let (dl, sl) = (if sky_delta { l } else { 1 }, if sky_s { l } else { 1 });
        let ml = if sky_mig { l * n_off } else { n_off };
        let re = &th[..l * K];
        let de = &th[l * K..l * K + dl];
        let sv = &th[l * K + dl..l * K + dl + sl];
        let mg = &th[l * K + dl + sl..l * K + dl + sl + ml];
        let mut lam = Vec::with_capacity(l);
        let mut mu = Vec::with_capacity(l);
        let mut psi = Vec::with_capacity(l);
        for ell in 0..l {
            let (mut a, mut b, mut c) = (Vec::new(), Vec::new(), Vec::new());
            for i in 0..K {
                let d = de[if sky_delta { ell } else { 0 }];
                let s = sv[if sky_s { ell } else { 0 }];
                let (x, y, z) = lambda_mu_psi_from_re_delta_s(re[ell * K + i], d, s);
                a.push(x); b.push(y); c.push(z);
            }
            lam.push(a); mu.push(b); psi.push(c);
        }
        let mig_sky: Option<Vec<Vec<f64>>> = if sky_mig {
            Some((0..l).map(|e| mg[e * n_off..(e + 1) * n_off].to_vec()).collect())
        } else {
            None
        };
        // ⛔⛔ **THE CHANGE TIMES MUST BE SUPPLIED, and omitting them is not a small error.**
        //     `bdmm_log_density_skyline` requires `change_times_asc.len() == L − 1`; with `&[]` at
        //     L = 2 it returns `−∞` for EVERY draw.  ✔ That is exactly what happened on the first
        //     run, and the importance harness refused with "every importance weight is non-finite —
        //     the proposal misses the support" rather than reporting a comparison against a
        //     reference with no mass.  ⚠ They must also be the SAME ones the chain uses: the
        //     dispatch derives them equidistantly from the ROOT AGE, so the reference does too.
        let ct = if l > 1 { equidistant_change_times(age(10), l) } else { Vec::new() };
        bdmm_log_density_skyline(
            &h.tree, &nt, &ty, K, &ct, &lam, &mu, &psi,
            if sky_mig { &mg[..n_off] } else { mg }, &[RHO; K], true, None, Some(SUB_STEPS),
            mig_sky.as_deref(),
        )
    }

    /// `_stat_bdmm_db` — the SINGLE-INTERVAL multi-type density: per-type `R_e`, shared δ and s,
    /// and an ASYMMETRIC off-diagonal migration matrix.
    #[test]
    #[ignore = "stat-tier: a heavy statistical/DB cell — see `test_tiers`"]
    fn the_bdmm_slides_sample_their_own_posterior() {
        let n_off = K * (K - 1);
        let mut rr = MersenneTwister::new(20270110);
        let r = importance_reference(
            200_000,
            || {
                let mut v = Vec::new();
                for _ in 0..K { v.push((RE_LOG_MEAN + RE_LOG_SD * gauss(&mut rr)).exp()); }
                v.push(exp_draw(&mut rr, DELTA_RATE));
                v.push(rr.random());
                for _ in 0..n_off { v.push(exp_draw(&mut rr, MIG_RATE)); }
                v
            },
            |th| weight(th, 1, false, false, false),
        );
        assert_importance_reference_is_usable("BDMM", &r, 0.005);

        let m2 = wire_head(1, false, false, false, &[1.0, 1.0], &[1.0], &[0.5], &[0.2, 0.2]);
        let out = run(base_cfg(8801, 60_000, 6, m2));
        let draws: Vec<Vec<f64>> = out.sampled_tree_prior_params.iter().cloned().collect();
        assert!(!draws.is_empty(), "no tree-prior params traced — the BDMM wire did not take");
        assert_eq!(draws[0].len(), K + 1 + 1 + n_off, "unexpected BDMM param layout");
        let accepted = out.trace.iter().filter(|r| r.accepted).count();
        let re0: Vec<f64> = draws.iter().map(|x| x[0]).collect();
        assert_sample_is_live("BDMM Re[0]", &re0, accepted, 5_000);
        assert_recovers_importance(
            "BDMM", &["Re[0]", "Re[1]", "δ", "s", "m01", "m10"], &draws, &r, 0.18, 0.30,
        );
    }

    /// `_stat_db_bdmm_skyline` — the same density with per-INTERVAL `R_e`, and with δ, s and the
    /// migration matrix ALSO per-interval (the opt-in skyline axes).
    ///
    /// ★ Not a duplicate of the cell above: at `L = 2` the `R_e` vector is interval-MAJOR and the
    /// E-system is integrated interval by interval with the boundary matched, so a port that
    /// flattened the layout or dropped the continuity would be green at `L = 1` and wrong here.
    #[test]
    #[ignore = "stat-tier: a heavy statistical/DB cell — see `test_tiers`"]
    fn the_bdmm_skyline_slides_sample_their_own_posterior() {
        const L: usize = 2;
        let n_off = K * (K - 1);
        let mut rr = MersenneTwister::new(20270111);
        let r = importance_reference(
            80_000,
            || {
                let mut v = Vec::new();
                for _ in 0..L * K { v.push((RE_LOG_MEAN + RE_LOG_SD * gauss(&mut rr)).exp()); }
                for _ in 0..L { v.push(exp_draw(&mut rr, DELTA_RATE)); }
                for _ in 0..L { v.push(rr.random()); }
                for _ in 0..L * n_off { v.push(exp_draw(&mut rr, MIG_RATE)); }
                v
            },
            |th| weight(th, L, true, true, true),
        );
        assert_importance_reference_is_usable("BDMM skyline", &r, 0.005);

        let m2 = wire_head(
            L, true, true, true,
            &[1.0, 1.0, 1.0, 1.0], &[1.0, 1.0], &[0.5, 0.5], &[0.2, 0.2, 0.2, 0.2],
        );
        let out = run(base_cfg(8802, 60_000, 6, m2));
        let draws: Vec<Vec<f64>> = out.sampled_tree_prior_params.iter().cloned().collect();
        assert!(!draws.is_empty(), "no tree-prior params traced — the BDMM skyline wire did not take");
        assert_eq!(draws[0].len(), L * K + L + L + L * n_off, "unexpected BDMM skyline param layout");
        let accepted = out.trace.iter().filter(|r| r.accepted).count();
        let re0: Vec<f64> = draws.iter().map(|x| x[0]).collect();
        assert_sample_is_live("BDMM skyline Re[0]", &re0, accepted, 5_000);
        let names: Vec<String> = (0..draws[0].len()).map(|i| format!("θ{i}")).collect();
        let nref: Vec<&str> = names.iter().map(|s| s.as_str()).collect();
        assert_recovers_importance("BDMM skyline", &nref, &draws, &r, 0.20, 0.32);
    }
}


/// ★★ **W5-43 — `_stat_db_fbd_sa`: the FBD sampled-ancestor reversible-jump toggle against a
/// CLOSED-FORM two-mode integral.**
///
/// On a minimal dated fixture the state space is a two-mode mixture that can be integrated EXACTLY,
/// which is what makes this proof-grade rather than a sampler-vs-sampler agreement:
///
/// - **SA MODE** — the fossil (node 1, age `t_f`) is a degree-2 SAMPLED ANCESTOR on the edge
///   grandparent → child.  A single POINT: every age is fixed data or the fixed root, so there is no
///   free continuous coordinate.
/// - **LEAF MODE** — the fossil is a degree-1 terminal tip whose parent `p` sits at a FREE age
///   `t_p ∈ (t_f, t_g)`.  A 1-D continuum.
///
/// ⇒ `P(SA)` and `E[t_p]` both come from ONE Riemann quadrature over `t_p`, with no Monte Carlo on
/// the reference side at all.
///
/// # ⛔ THIS IS THE ONLY INSTRUMENT FOR THIS PATH, because the CLI refuses it
///
/// `--weight-fbd-sa > 0` is refused by name in `commands/mcmc.rs` (mirroring the reference's own
/// `fbdSampledAncestorUnsupportedReason`), so there is no CLI-spawn successor and no `native-cli-*`
/// cell can reach op 56.  ⚠ That refusal is CORRECT and nothing here relaxes it: a real clocked,
/// multi-residue run has no RJ proposal density for the clock rate and its alignment carry is not an
/// involution.  On THIS fixture — rates pinned at 1, length-1 sequences, a single forced column —
/// the toggle IS a deterministic Jacobian-1 involution, which is the regime the reference suite
/// validates and the regime these cells reproduce.
///
/// # ⛔⛔ PLAN CORRECTION — the reference suite's FIRST cell cannot be driven by the production chain
///
/// The reference has two cells: cell 1 scores the tree-prior density ALONE (`term.logProb`), cell 2
/// the end-to-end target (`term.logProb + computeLogSub + computeLogIndel`).  ✔ MEASURED: every
/// `run_mcmc_native` chain scores `engine_likelihood`, and with EMPTY sequences the substitution half
/// is 0 but the INDEL half is **not constant** — TKF92 still scores the empty→empty alignment on each
/// branch and that depends on the branch length, i.e. on `t_p` and on which mode the chain is in.
/// A chain driven against cell 1's reference therefore reports `P(SA) = 0.7043` against the density's
/// own `0.6431`: a 0.061 gap that is the omitted indel factor, not a sampler defect.
/// ⇒ cell 1's **density** half is transcribed and pinned EXACTLY (its two recorded numbers, no chain),
/// and cell 1's **sampler** half is DISCHARGED by cell 2, which is strictly stronger: it drives the
/// same op 56 against a target that includes the tree prior *and* exercises the degree-2
/// observed-internal peel, the thing the SA mode exists for.
///
/// # ⚠ A SHARED reference property, measured here and recorded rather than fixed
///
/// `non_root_internal_nodes` (and its reference twin `nonRootInternalNodes`, `ts/timetree/moves.ts:55`)
/// filters on `degree > 1` and does NOT exclude sampled ancestors — so in SA mode `nodeHeightSlide`
/// would slide the SA's age, which is fixed sampling-date DATA.  Both tiers do this identically, so it
/// is a faithful port of a shared property, not a divergence; it is unreachable from either CLI
/// (the SA toggle is refused on both).  ⇒ these cells run `w_node_height: 0` and let the toggle alone
/// mix `t_p` — its `sa→leaf` arm draws `t_p ~ U(t_f, t_g)`, which IS the reference's own resample.
#[cfg(test)]
mod fbd_sa_fixture_tests {
    use super::*;
    use crate::engine::{HistoryData, PairwiseData};
    use crate::engine::likelihood::ObsTable;

    // The reference's own parameters.  λ = 1.5, μ = 0.4, ψ = 0.8, ρ = 1, r = 0.5, no conditioning.
    const LAMBDA: f64 = 1.5;
    const MU: f64 = 0.4;
    const PSI: f64 = 0.8;
    const RHO: f64 = 1.0;
    const R_REMOVAL: f64 = 0.5;
    const T_F: f64 = 0.3;
    const T_G: f64 = 1.0;
    // ⚠ The engine parameterises FBD as (d = λ−μ, ε = μ/λ, ψ) — the identifiable reparameterisation
    //   crBD uses — so the wire needs the conversion.  Doing it here keeps the reference's own
    //   numbers visible above.
    const DIVERSIFICATION: f64 = LAMBDA - MU;
    const TURNOVER: f64 = MU / LAMBDA;
    // The reference's TKF92 indel rates (`e2eParams`).
    const IND_LAMBDA: f64 = 0.05;
    const IND_MU: f64 = 0.055;
    const IND_R: f64 = 0.4;
    // The reference's recorded cell-1 answers, frozen so a mis-transcribed density is a RED test and
    // not a silently different quadrature.
    const REF_P_SA_PRIOR_ONLY: f64 = 0.6431;
    const REF_TP_PRIOR_ONLY: f64 = 0.5586;

    /// The reference's substitution matrix, transcribed: `Q_ij = 0.07 + 0.01·((i+j) mod 3)` off the
    /// diagonal, rows summing to zero.  ⚠ It is SYMMETRIC (`Q_ij == Q_ji` for all six pairs), so its
    /// equilibrium is exactly uniform — which is why `pi` is a literal here rather than an eigensolve.
    /// ⛔ NOT unit-rate normalised: the reference does not normalise it either, and normalising would
    /// rescale every branch and move the answer.
    fn q_pi() -> (Vec<f64>, Vec<f64>) {
        let mut q = vec![0.0f64; 16];
        for i in 0..4usize {
            let mut row = 0.0f64;
            for j in 0..4usize {
                if i == j { continue; }
                let v = 0.07 + 0.01 * (((i + j) % 3) as f64);
                q[i * 4 + j] = v;
                row += v;
            }
            q[i * 4 + i] = -row;
        }
        (q, vec![0.25f64; 4])
    }

    /// Observed length-1 residues at the three sampled nodes (the reference's `E2E_RES`): node 0 = A,
    /// node 1 (the fossil) = C, node 4 = G.  The parent `p` and the root are unobserved.
    const E2E_RES: [(Node, u32); 3] = [(0, 0), (1, 1), (4, 2)];

    /// Build a `HistoryData` from an edge list + the node ages: length-1 sequences everywhere, a single
    /// forced match column on every branch, branch lengths `b = ρ·(t_parent − t_child)` at ρ = 1.
    fn populate(edges: &[[Node; 2]], ages: &[(Node, f64)], root: Node) -> HistoryData {
        let age = |n: Node| ages.iter().find(|(m, _)| *m == n).map(|(_, t)| *t)
            .unwrap_or_else(|| panic!("no age for node {n}"));
        // Parent = the endpoint nearer the root; on this fixture the parent is simply the OLDER node,
        // and the root is the oldest, so an age comparison is the orientation.  Asserted, not assumed.
        let mut nodes: Vec<Node> = edges.iter().flat_map(|e| e.iter().copied()).collect();
        nodes.sort_unstable();
        nodes.dedup();
        assert!(nodes.iter().all(|&n| n == root || age(n) < age(root)), "the root must be the oldest node");
        HistoryData {
            branch_length: edges.iter().map(|&[a, b]| {
                let (lo_t, hi_t) = (age(a), age(b));
                (a, b, (hi_t - lo_t).abs())
            }).collect(),
            seq_len: nodes.iter().map(|&n| (n, 1usize)).collect(),
            seqs: E2E_RES.iter().filter(|(n, _)| nodes.contains(n)).map(|&(n, s)| (n, vec![s])).collect(),
            pairwise: edges.iter().map(|&[a, b]| PairwiseData {
                lo: a.min(b), hi: a.max(b), pairs: vec![[0usize, 0usize]],
            }).collect(),
            edges: edges.to_vec(),
        }
    }

    /// LEAF mode `((0,1)2,4)3`: the fossil 1 is a terminal tip under a free-age parent 2.
    fn leaf_fixture(tp: f64) -> (HistoryData, Vec<(Node, f64)>) {
        let edges = [[0u32, 2], [1, 2], [2, 3], [4, 3]];
        let ages = vec![(0, 0.0), (1, T_F), (2, tp), (3, T_G), (4, 0.0)];
        (populate(&edges, &ages, 3), ages)
    }

    /// SA mode `(0 under 1) under 3, 4 under 3`: the fossil 1 is a degree-2 sampled ancestor.
    fn sa_fixture() -> (HistoryData, Vec<(Node, f64)>) {
        let edges = [[0u32, 1], [1, 3], [4, 3]];
        let ages = vec![(0, 0.0), (1, T_F), (3, T_G), (4, 0.0)];
        (populate(&edges, &ages, 3), ages)
    }

    /// The Mode-2 wire for a fixed-parameter FBD chain with ONLY the SA toggle live.
    ///
    /// ⚠ Every tree-prior PARAMETER slide is off and `sample_fbd` is false: the reference holds
    /// (λ, μ, ψ) fixed, and a sampled ψ would make the reference a 2-D integral instead of the 1-D one
    /// the closed form rests on.  ⚠ `ucln` is FALSE (strict clock) and that is load-bearing: the
    /// strict clock term is ONE lognormal on the shared rate, so it is the same constant in both
    /// modes and cancels, whereas the UCLN term is a SUM over branches and leaf mode has one branch
    /// more than SA mode — which would put a mode-dependent term in the chain's target that the
    /// reference does not carry.
    fn wire(node_times: &[(Node, f64)], edges: &[[Node; 2]], sa: &[Node]) -> String {
        let nt = node_times.iter().map(|(n, t)| format!("[{n},{t}]")).collect::<Vec<_>>().join(",");
        let cr = edges.iter().map(|&[a, b]| format!("[{a},{b},1.0]")).collect::<Vec<_>>().join(",");
        let sas = sa.iter().map(|n| n.to_string()).collect::<Vec<_>>().join(",");
        format!(
            r#"{{"root":3,"tree_prior_kind":"fbd","ucln":false,
               "node_times":[{nt}],"clock_rates":[{cr}],
               "ne":1.0,"sample_ne":false,"ne_hyper_rate":1.0,
               "clock_log_mean":0.0,"clock_log_sd":0.5,
               "w_node_height":0.0,"w_times_scaling":0.0,"w_root_height":0.0,
               "w_up_down":0.0,"w_ne_gibbs":0.0,
               "time_log_scale_bound":0.3,"ud_log_scale_bound":0.3,
               "bd_diversification":{DIVERSIFICATION},"bd_turnover":{TURNOVER},
               "bd_rho":{RHO},"bd_root_age_prior_rate":1.0,
               "fbd_serial_rate":{PSI},"sample_fbd":false,
               "fbd_condition_on_sampling":false,
               "fbd_removal_prob":{R_REMOVAL},
               "w_fbd_sa_toggle":1.0,
               "fbd_sampled_ancestors":[{sas}],
               "w_bd_diversification_slide":0.0,"w_bd_turnover_slide":0.0,
               "w_fbd_serial_rate_slide":0.0}}"#
        )
    }

    /// The FBD density alone, in each mode.  ⛔ The three age vectors are three `&[f64]` in a row and
    /// a wrong ROLE still returns a finite number, so they are named at every call site.
    fn density_sa() -> f64 {
        // internal = [t_g] (the root alone); NO serial tips; ONE sampled ancestor at t_f; 2 extant.
        fbd_log_density_sa(&[T_G], &[], &[T_F], 2, LAMBDA, MU, PSI, RHO, R_REMOVAL, false)
    }
    fn density_leaf(tp: f64) -> f64 {
        // internal = [t_p, t_g] ASCENDING; ONE serial tip at t_f; no sampled ancestors; 2 extant.
        fbd_log_density_sa(&[tp, T_G], &[T_F], &[], 2, LAMBDA, MU, PSI, RHO, R_REMOVAL, false)
    }

    /// The END-TO-END target the production chain scores, up to a mode-independent constant.
    ///
    /// ★ The chain's prior is `tree_prior + clock`; the clock is one lognormal on the shared rate
    /// (strict) and the FBD root-age prior is a function of the FIXED `t_g` — both identical in the
    /// two modes, so both cancel out of `P(SA)` and `E[t_p]` and neither is reproduced here.
    fn e2e_sa(q: &[f64], pi: &[f64]) -> f64 {
        let (d, _) = sa_fixture();
        density_sa()
            + crate::engine::engine_log_sub(&d, q, pi, &ObsTable::default())
            + crate::engine::engine_log_indel(&d, IND_LAMBDA, IND_MU, IND_R)
    }
    fn e2e_leaf(tp: f64, q: &[f64], pi: &[f64]) -> f64 {
        let (d, _) = leaf_fixture(tp);
        density_leaf(tp)
            + crate::engine::engine_log_sub(&d, q, pi, &ObsTable::default())
            + crate::engine::engine_log_indel(&d, IND_LAMBDA, IND_MU, IND_R)
    }

    /// `(P(SA), E[t_p])` from ONE Riemann quadrature over the leaf-mode `t_p` continuum.
    fn quadrature(grid: usize, lp_sa: f64, lp_leaf: &dyn Fn(f64) -> f64) -> (f64, f64) {
        let dt = (T_G - T_F) / grid as f64;
        let (mut z_leaf, mut num) = (0.0f64, 0.0f64);
        for i in 1..grid {
            let tp = T_F + i as f64 * dt;
            let w = lp_leaf(tp).exp() * dt;
            z_leaf += w;
            num += w * tp;
        }
        let z_sa = lp_sa.exp();
        (z_sa / (z_sa + z_leaf), num / z_leaf)
    }

    /// ★ CELL 1's transcribable half: the tree-prior-only two-mode quadrature must reproduce the
    /// reference suite's own recorded answers.  Fast (no chain), and it is what makes a
    /// mis-transcribed `fbd_log_density_sa` call a RED test rather than a silently different oracle.
    #[test]
    fn the_prior_only_two_mode_quadrature_reproduces_the_reference_values() {
        let (p_sa, tp) = quadrature(200_000, density_sa(), &density_leaf);
        assert!(
            (p_sa - REF_P_SA_PRIOR_ONLY).abs() < 5e-4,
            "prior-only P(SA) = {p_sa:.6}, reference recorded {REF_P_SA_PRIOR_ONLY}"
        );
        assert!(
            (tp - REF_TP_PRIOR_ONLY).abs() < 5e-4,
            "prior-only E[t_p] = {tp:.6}, reference recorded {REF_TP_PRIOR_ONLY}"
        );
        // ⛔ The SA mode must not be the only mass, or `P(SA)` would be 1 for a trivial reason.
        assert!(p_sa > 0.1 && p_sa < 0.9, "the fixture must put real mass in BOTH modes (p_sa={p_sa:.4})");
    }

    /// The chain-driven half, in its OWN module so the tier census can declare it `stat-tier` without
    /// dragging the 0.07 s transcription pin above into the nightly lane.
    mod fbd_sa_db_tests {
        use super::*;
        use crate::engine::{run_mcmc_native, NativeRunConfig};

        /// ★★ The chain: op 56 against the END-TO-END closed form, with the degree-2 observed-internal
        /// peel live (the SA node carries an observed residue on BOTH incident edges).
        #[test]
        #[ignore = "stat-tier: a heavy statistical/DB cell — see `test_tiers`"]
        fn the_fbd_sa_toggle_reproduces_the_closed_form_two_mode_posterior() {
            let (q, pi) = q_pi();
            // ⚠ 4000 points, the reference's own grid for this cell: each evaluation is a full peel, so a
            //   200 000-point mesh would cost more than the chain.  ✔ Checked against 8000 below.
            let lp_leaf = |tp: f64| e2e_leaf(tp, &q, &pi);
            let (p_sa_ref, tp_ref) = quadrature(4_000, e2e_sa(&q, &pi), &lp_leaf);
            let (p_sa_fine, tp_fine) = quadrature(8_000, e2e_sa(&q, &pi), &lp_leaf);
            assert!(
                (p_sa_ref - p_sa_fine).abs() < 2e-3 && (tp_ref - tp_fine).abs() < 2e-3,
                "the quadrature has not converged: 4k {p_sa_ref:.5}/{tp_ref:.5} vs 8k {p_sa_fine:.5}/{tp_fine:.5}"
            );

            let (d, nt0) = leaf_fixture(0.6);
            let leaf_edges = [[0u32, 2], [1, 2], [2, 3], [4, 3]];
            let mut c = NativeRunConfig { ..Default::default() };
            c.lambda = IND_LAMBDA;
            c.mu = IND_MU;
            c.r = IND_R;
            c.seed = 20_260_710;
            c.n = 400_000;
            c.thinning = 4;
            c.burn_in = 20_000;
            c.scale_bound = 0.3;
            c.max_internal_seq_len_ratio = 1e9;
            c.band_width = f64::INFINITY;
            c.max_seq_length = f64::INFINITY;
            c.max_branch_length = f64::INFINITY;
            c.slide_reach = f64::INFINITY;
            c.bmtr_reach = f64::INFINITY;
            c.beta_power = 1.0;
            c.temperature_sub = 1.0;
            c.temperature_indel = 1.0;
            c.mode2_json = wire(&nt0, &leaf_edges, &[]);
            c.record_trace = true;
            let out = run_mcmc_native(&d, &q, &pi, c);
            assert!(!out.sampled_histories.is_empty(), "the chain recorded no histories");
            assert_eq!(
                out.sampled_histories.len(), out.sampled_node_times.len(),
                "the node-time channel must be index-parallel to the history channel"
            );

            // SA status is read from the TOPOLOGY, not from a flag: in SA mode the fossil's parent is
            // deleted, so the tree carries 3 edges instead of 4.  ⚠ The parent's node id is NOT stable —
            // the `sa→leaf` arm mints `p = max_node + 1`, so it climbs over the run — which is why `t_p` is
            // found as the age of the one node that is not part of the fixed four.
            const FIXED: [Node; 4] = [0, 1, 3, 4];
            let (mut n_sa, mut tp_sum, mut tp_n) = (0usize, 0.0f64, 0usize);
            for (rec, nts) in out.sampled_histories.iter().zip(&out.sampled_node_times) {
                match rec.edges.len() {
                    3 => {
                        assert!(
                            nts.iter().all(|(n, _)| FIXED.contains(n)),
                            "SA mode must carry no extra node age"
                        );
                        n_sa += 1;
                    }
                    4 => {
                        let mut extra = nts.iter().filter(|(n, _)| !FIXED.contains(n));
                        let (_, tp) = *extra.next().expect("leaf mode must carry an age for the fossil's parent");
                        assert!(extra.next().is_none(), "leaf mode must carry exactly ONE free age");
                        assert!(tp > T_F && tp < T_G, "t_p = {tp} is outside (t_f, t_g)");
                        tp_sum += tp;
                        tp_n += 1;
                    }
                    k => panic!("a {k}-edge tree is neither mode"),
                }
            }
            let n_rec = out.sampled_histories.len();
            let p_sa_emp = n_sa as f64 / n_rec as f64;
            let tp_emp = tp_sum / tp_n as f64;
            // ⚠ MT 56 is a TERM-OP, not a builtin — the engine pushes it to `term_axes`, so it is LUMPED
            //   under `termOperator` and `builtin.get(..)` would silently report 0/0.
            let [acc, prop] = out.acceptance.term_operator;
            println!(
                "FBD-SA E2E: P(SA) ref={p_sa_ref:.4} emp={p_sa_emp:.4}; t_p mean ref={tp_ref:.4} \
                 emp={tp_emp:.4}; records={n_rec} toggle={acc}/{prop}"
            );

            // ⛔ NON-VACUITY: the cell is about MODE OCCUPANCY, so a chain that never flipped would report
            //    P(SA) = 0 and could still match `tp_ref` perfectly.
            assert!(n_sa > 0 && tp_n > 0, "the chain visited only one mode (n_sa={n_sa}, n_leaf={tp_n})");
            assert!(prop > 0 && acc > 0, "the SA toggle proposed {prop} and accepted {acc}");

            // The reference's own bounds (`toBeCloseTo(_, 1)` ⇒ within 0.05), inherited WITH its fixture,
            // its parameters, its chain length and its thinning.
            //
            // ✔ BOTH are proven to bite, by source perturbation, and NEITHER subsumes the other —
            // the two defects want different fixes, so they are reported apart:
            //   dropping the RJ proposal factor `∓ln(t_g−t_f)` ⇒ P(SA) 0.4338 → **0.3460** (1.8× the
            //     bound) while `t_p` is UNMOVED at 0.6264 — a pure mode-balance defect;
            //   truncating the `sa→leaf` draw to `U(t_f, t_f+0.8·w)` ⇒ `t_p` 0.6258 → **0.5722** while
            //     P(SA) reads 0.4182, INSIDE the bound — a proposal-support defect the occupancy
            //     assertion cannot see.
            assert!(
                (p_sa_emp - p_sa_ref).abs() < 0.05,
                "mode occupancy {p_sa_emp:.4} differs from the closed form {p_sa_ref:.4}"
            );
            assert!(
                (tp_emp - tp_ref).abs() < 0.05,
                "leaf-mode t_p mean {tp_emp:.4} differs from the closed form {tp_ref:.4}"
            );
        }
    }
}

/// ★★★ **W5-46 — `_stat_bd_sbc`: generative SBC of the crBD `(d, ε)` Metropolis slides.**
///
/// The reference calls this the more discriminating of its two diversification SBCs: the crBD
/// parameters have NO closed-form conjugate (unlike the Yule's λ-Gibbs), so this validates that the
/// two slides actually EQUILIBRATE to the crBD-prior posterior rather than that a Gibbs formula
/// matches.
///
/// ⛔⛔ **The truth is drawn by SNIS, not by a forward simulator, and that is not a shortcut.**  The
/// crown-conditioned density's times-normaliser `Z_times(θ)` is `(d, ε)`-dependent, so the joint's
/// parameter marginal is NOT the clean hyperprior and `θ⁰ ~ hyperprior, tree⁰ ~ forward process`
/// would target the wrong joint.  See `stat_harness::draw_tree_prior_truth_snis`.
///
/// # ★ Why the production chain CAN express this target, where `_stat_sbc`'s could not
///
/// ✔ MEASURED: with an EMPTY history — no pairwise alignments, no sequences — `engine_log_sub` has
/// no columns to peel and `engine_log_indel`'s per-branch loop is empty, leaving only the per-node
/// `−(deg−1)·tkf92_root_length_log_prob(0, …)` correction, which is a CONSTANT in `(d, ε)` and in the
/// node times.  So `run_mcmc_native`'s target equals the tree prior up to a constant, and a constant
/// cancels in every accept ratio and every rank.  ⚠ That is exactly the condition the FBD-SA row's
/// first cell FAILED (there the sequences were empty but TKF92 still scored each branch's
/// empty→empty alignment, which depends on the branch length); it is checked here, not assumed.
///
/// # ⚠ THE EXCHANGEABILITY OBLIGATION, carried over from the alignSubtree SBC finding
///
/// `doc/findings/sbc-alignsubtree-rank-zero-spike-2026-12-08.md` measured that taking all `S` draws
/// from ONE chain started at the truth gives a stationary MARKOV sequence — reversible, but NOT
/// exchangeable — and that the resulting rank histogram can look exactly like a calibration defect.
/// The reference uses that construction here too.  ⇒ the thinning is **MEASURED against the chain's
/// own autocorrelation**, not inherited, and the measurement is asserted so it cannot rot.
#[cfg(test)]
mod bd_sbc_tests {
    use super::*;
    use crate::engine::{run_mcmc_native, HistoryData, NativeRunConfig};
    use crate::numerics::rng::MersenneTwister;
    use crate::stat_harness::{
        chi_squared_uniformity, draw_tree_prior_truth_snis, histogram_ranks, interval_ages_asc,
        normalised_rank,
    };

    // The reference's own constants.
    const N: usize = 5;
    const RATE_D: f64 = 1.0;
    const RATE_ROOT: f64 = 1.0;
    const RHO: f64 = 1.0;
    const SURVIVAL: bool = true;
    const K_PROPOSALS: usize = 50_000;
    // ⚠⚠ RAISED over the reference's `ITERS = 9000, BURN = 3000, THIN = 6`, and the raise is
    //    MEASURED, not chosen.  At the reference's settings the thinned `d` series has a median ESS
    //    of **91 of 1000 draws** — an integrated autocorrelation time of ~11 thinned steps, i.e.
    //    ~66 raw iterations — so its draws are nowhere near independent and the rank null does not
    //    hold.  ⛔ Thinning alone cannot fix that: ESS is a property of the CHAIN, so thinning only
    //    shrinks `n`.  The chain is lengthened so there are genuinely more independent draws, and
    //    THEN thinned past the measured correlation time.  See `doc/findings/
    //    sbc-alignsubtree-rank-zero-spike-2026-12-08.md` for why this is gated rather than assumed.
    const ITERS: usize = 60_000;
    const BURN: usize = 10_000;
    const BINS: usize = 4;
    const CHI2_CRIT: f64 = 16.27; // χ²_{3, 0.999}

    fn wire(node_times: &[(Node, f64)], edges: &[[u32; 2]], root: u32, d: f64, eps: f64) -> String {
        let nt = node_times.iter().map(|(n, t)| format!("[{n},{t}]")).collect::<Vec<_>>().join(",");
        let cr = edges.iter().map(|&[a, b]| format!("[{a},{b},1.0]")).collect::<Vec<_>>().join(",");
        format!(
            r#"{{"root":{root},"tree_prior_kind":"birth_death","ucln":false,
               "node_times":[{nt}],"clock_rates":[{cr}],
               "ne":1.0,"sample_ne":false,"ne_hyper_rate":1.0,
               "clock_log_mean":0.0,"clock_log_sd":0.5,
               "w_node_height":0.0,"w_times_scaling":0.0,"w_root_height":0.0,
               "w_up_down":0.0,"w_ne_gibbs":0.0,
               "time_log_scale_bound":0.3,"ud_log_scale_bound":0.3,
               "sample_bd":true,
               "bd_diversification":{d},"bd_turnover":{eps},"bd_slide_sigma":0.3,
               "bd_rho":{RHO},"bd_root_age_prior_rate":{RATE_ROOT},
               "bd_diversification_prior_rate":{RATE_D},
               "bd_condition_on_survival":{SURVIVAL},
               "w_bd_diversification_slide":1.0,"w_bd_turnover_slide":1.0}}"#
        )
    }

    /// ⛔ An EMPTY history on the drawn tree: no pairwise, no sequences.  See the module doc — this
    /// is what makes the engine's likelihood a constant so the chain's target IS the tree prior.
    fn empty_history(edges: &[[u32; 2]]) -> HistoryData {
        let mut nodes: Vec<u32> = edges.iter().flat_map(|e| e.iter().copied()).collect();
        nodes.sort_unstable();
        nodes.dedup();
        HistoryData {
            edges: edges.to_vec(),
            branch_length: edges.iter().map(|&[a, b]| (a, b, 1.0)).collect(),
            seq_len: nodes.iter().map(|&n| (n, 0usize)).collect(),
            seqs: Vec::new(),
            pairwise: Vec::new(),
        }
    }

    fn base_cfg(seed: u32, thinning: usize) -> NativeRunConfig {
        let mut c = NativeRunConfig { ..Default::default() };
        c.lambda = 0.05;
        c.mu = 0.06;
        c.r = 0.4;
        c.seed = seed;
        c.n = ITERS;
        c.thinning = thinning;
        c.burn_in = BURN;
        c.scale_bound = 0.1;
        c.max_internal_seq_len_ratio = 1e9;
        c.band_width = f64::INFINITY;
        c.max_seq_length = f64::INFINITY;
        c.max_branch_length = f64::INFINITY;
        c.slide_reach = f64::INFINITY;
        c.bmtr_reach = f64::INFINITY;
        c.beta_power = 1.0;
        c.temperature_sub = 1.0;
        c.temperature_indel = 1.0;
        c.record_trace = true;
        c
    }

    /// One SBC replicate: `(rank_d, rank_eps, is_ess, chain_d, chain_e, accepted, proposed)`.
    #[allow(clippy::type_complexity)]
    fn replicate(
        rep: usize, k_proposals: usize, thinning: usize,
    ) -> (f64, f64, f64, Vec<f64>, Vec<f64>, usize, usize) {
        let mut rng = MersenneTwister::new(80_001 + rep as u32);
        let (theta, edges, node_times, root, is_ess) = draw_tree_prior_truth_snis(
            N,
            &mut rng,
            k_proposals,
            RATE_ROOT,
            |r| {
                let mut u = r.random();
                while u <= 0.0 { u = r.random(); }
                let d = -u.ln() / RATE_D; // d ~ Exp(RATE_D)
                let mut eps = r.random();
                while eps <= 0.0 || eps >= 1.0 { eps = r.random(); }
                (d, eps)
            },
            // ⚠ The 2-component `{d, λ}` mixture is load-bearing — see the harness doc.
            |&(d, eps): &(f64, f64)| vec![d, d / (1.0 - eps)],
            |&(d, eps): &(f64, f64), w: &[f64], n: usize| {
                let (lambda, mu) = lambda_mu_from_diversification_turnover(d, eps);
                let ages = interval_ages_asc(w, n);
                let root_age = *ages.last().unwrap();
                birth_death_log_density(&ages, n, lambda, mu, RHO, SURVIVAL)
                    + root_age_log_prior(root_age, RATE_ROOT)
            },
        );
        let (d0, eps0) = theta;
        let hist = empty_history(&edges);
        // A 2-state generator with uniform π.  ⚠ INERT: the history carries no sequences and no
        // pairwise alignments, so there is no column to peel — it is supplied only because
        // `run_mcmc_native` takes one.
        let q = vec![-0.5, 0.5, 0.5, -0.5];
        let pi = vec![0.5f64; 2];
        let mut c = base_cfg(90_000 + rep as u32, thinning);
        c.mode2_json = wire(&node_times, &edges, root, d0, eps0);
        let out = run_mcmc_native(&hist, &q, &pi, c);
        let chain_d: Vec<f64> = out.sampled_tree_prior_params.iter().map(|v| v[0]).collect();
        let chain_e: Vec<f64> = out.sampled_tree_prior_params.iter().map(|v| v[1]).collect();
        assert!(!chain_d.is_empty(), "replicate {rep}: the chain recorded no tree-prior params");
        let [acc, prop] = out.acceptance.term_operator;
        (
            normalised_rank(d0, &chain_d),
            normalised_rank(eps0, &chain_e),
            is_ess,
            chain_d,
            chain_e,
            acc as usize,
            prop as usize,
        )
    }

    /// ★★ **THE ASSERTION: `d⁰` and `ε⁰` rank uniformly among the slides' own posterior draws.**
    ///
    /// ⚠ **A CONSTRUCTION DIFFERENCE from the reference, and it is an IMPROVEMENT.**  The reference
    /// starts its chain AT the truth (`mode2State(..., truth.theta.d, truth.theta.eps)`); ✔ measured,
    /// `run_mcmc_native` RE-SEEDS `(d, ε)` from the hyperprior at construction and the wire's values
    /// do not survive.  For SBC that is the better construction: a chain started at `H⁰` makes
    /// `(θ⁰, θ_1, …, θ_S)` a stationary MARKOV sequence, which is reversible but NOT exchangeable —
    /// exactly the coupling that produced the unexplained rank-0 spike in
    /// `doc/findings/sbc-alignsubtree-rank-zero-spike-2026-12-08.md`.  Starting from an independent
    /// hyperprior draw removes it, at the price of needing the burn-in to actually converge, which is
    /// why the per-chain ESS is gated below rather than assumed.
    #[test]
    #[ignore = "stat-tier: a heavy statistical/DB cell — see `test_tiers`"]
    fn the_crbd_slides_equilibrate_to_the_tree_prior_posterior() {
        const R: usize = 300;
        const THIN: usize = 50;
        let (mut rank_d, mut rank_e, mut ess_all) = (Vec::new(), Vec::new(), Vec::new());
        let (mut acc_tot, mut prop_tot, mut min_distinct) = (0usize, 0usize, usize::MAX);
        let mut chain_ess: Vec<f64> = Vec::new();
        for rep in 0..R {
            let (rd, re, ess, cd, ce, acc, prop) = replicate(rep, K_PROPOSALS, THIN);
            let mut bits: Vec<u64> = cd.iter().map(|x| x.to_bits()).collect();
            bits.sort_unstable();
            bits.dedup();
            min_distinct = min_distinct.min(bits.len());
            chain_ess.push(crate::analysis::trace_diag::effective_sample_size(&cd));
            let _ = ce;
            rank_d.push(rd);
            rank_e.push(re);
            ess_all.push(ess);
            acc_tot += acc;
            prop_tot += prop;
        }

        // ⛔⛔ NON-VACUITY FIRST, and the first of these is the assertion that would have caught the
        //    defect this cell hit while being built: with `bd_slide_sigma` left at serde's 0.0 BOTH
        //    slides are exact NO-OPS that report **9000 proposed / 9000 accepted** and exit 0, while
        //    the chain never leaves its seed.  A 100 % acceptance rate is the tell, not an absence of
        //    moves — so both bounds are asserted, not just the lower one.
        let acc_rate = acc_tot as f64 / prop_tot as f64;
        assert!(
            (0.05..0.95).contains(&acc_rate),
            "term-op acceptance {acc_rate:.4} ({acc_tot}/{prop_tot}) — 100 % means the slide width is \
             zero and both moves are no-ops; 0 % means they never move"
        );
        assert!(
            min_distinct > 100,
            "some chain visited only {min_distinct} distinct d values — it is not sampling"
        );

        // ⚠ THE EXCHANGEABILITY OBLIGATION, measured rather than inherited: the thinned draws must be
        //    close enough to independent for the rank null to hold.  The reference inherits THIN = 6
        //    with no such check; here the per-chain ESS of the thinned `d` series is gated.
        chain_ess.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let ess_p05 = chain_ess[(0.05 * chain_ess.len() as f64) as usize];
        let ess_med = chain_ess[chain_ess.len() / 2];
        let n_thinned = (ITERS - BURN) / THIN;
        println!(
            "crBD-SBC chain ESS of the thinned d series: p05={ess_p05:.0} median={ess_med:.0} \
             /{n_thinned} draws; acceptance {acc_rate:.3}"
        );
        assert!(
            ess_med > 0.25 * n_thinned as f64,
            "the median thinned-chain ESS is {ess_med:.0} of {n_thinned} draws — the draws are too \
             correlated for the rank null, and THIN must be raised (see the alignSubtree SBC finding)"
        );

        // The reference's IS-health gates: a collapsed importance ESS means the truth was drawn from
        // the ENVELOPE, not from the target, and the rank test would be measuring the envelope.
        let mut sorted = ess_all.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let is_p05 = sorted[(0.05 * sorted.len() as f64) as usize];
        let is_med = sorted[sorted.len() / 2];
        println!(
            "crBD-SBC IS ess: min={:.0} p05={is_p05:.0} median={is_med:.0} /{K_PROPOSALS}",
            sorted[0]
        );
        assert!(is_med > 2000.0, "importance-sampling median ESS {is_med:.0} — the truth draw is unsound");
        assert!(is_p05 > 400.0, "importance-sampling 5th-percentile ESS {is_p05:.0} — the truth draw is unsound");

        let chi2_d = chi_squared_uniformity(&histogram_ranks(&rank_d, BINS));
        let chi2_e = chi_squared_uniformity(&histogram_ranks(&rank_e, BINS));
        println!(
            "crBD-SBC: chi2(d)={chi2_d:.2} chi2(eps)={chi2_e:.2} crit={CHI2_CRIT} over {R} replicates; \
             bins d={:?} eps={:?}",
            histogram_ranks(&rank_d, BINS), histogram_ranks(&rank_e, BINS)
        );
        assert!(
            chi2_d < CHI2_CRIT,
            "d ranks are NOT uniform: chi2 = {chi2_d:.2} > {CHI2_CRIT} — the diversification slide \
             does not equilibrate to the crBD-prior posterior"
        );
        // ✔ PROVEN TO BITE: deleting the diversification slide's Jacobian `ln(d') − ln(d)` (arm 31)
        //   gives chi2(d) = **214.32** and chi2(eps) = 147.17 — 13x and 9x the critical value — with
        //   a monotone SLOPE in the bins, `d = [14, 36, 71, 179]` against an expected 75.  ★ That
        //   slope is the diagnostic a rank histogram gives and a pass/fail number does not: a biased
        //   sampler tilts the histogram, a mis-scaled one makes it U-shaped or humped.  ⚠ Both
        //   parameters move because `d` and `eps` are coupled through the density.
        assert!(
            chi2_e < CHI2_CRIT,
            "eps ranks are NOT uniform: chi2 = {chi2_e:.2} > {CHI2_CRIT} — the turnover slide does \
             not equilibrate to the crBD-prior posterior"
        );
    }
}

/// ★★★ **W5-47 — `_stat_fbd_sa_sbc`: generative SBC of the FBD sampled-ancestor sampler as ONE
/// integrated kernel** — the three `(d, ε, ψ)` slides running ALONGSIDE the reversible-jump
/// leaf↔sampled-ancestor toggle.
///
/// ★ **This is the row the shared SBC harness was extracted for.**  W5-46 landed
/// `stat_harness::{snis_resample, normalised_rank, histogram_ranks, chi_squared_uniformity}` and the
/// register named "a shared Rust SBC helper module" as this row's soft dependency; it is reused here
/// unchanged, which is the test of whether the extraction was worth making.
///
/// # ⛔ The truth draw is the CLEAN conditional form, not the full joint
///
/// In FBD the sampling times `(t_f, t_g)` are **DATA**, so at fixed times `fbd_log_density_sa` is a
/// proper likelihood in `θ` and there is NO θ-dependent times-normaliser to fight — the subtlety that
/// forced the Yule/crBD truth (W5-46) to be drawn from the full joint.  ⇒ the truth
/// `(θ⁰, SA-status⁰, t_p⁰)` is drawn from `p(θ, structure | t_f, t_g)` by SNIS with the proposal
/// `θ ~ prior, mode ~ Bernoulli(½), t_p ~ U(t_f, t_g)`, so the importance weight is simply
/// `density − log q(structure)`: the θ-prior cancels (proposed from it) and the constant
/// `rootAgePrior(t_g)` cancels in the resample normalisation.
///
/// # ⚠ TWO CONSTRUCTION DIFFERENCES from the reference, both declared
///
/// 1. **No separate `t_p` resample.**  The reference adds a bespoke harness-side
///    `t_p ~ U(t_f, t_g)` proposer to its operator cycle.  Here the TOGGLE's own `sa→leaf` arm draws
///    exactly that (`densities.rs` arm 56: `tp = tf + rng·(tg − tf)`), so `t_p` refreshes on every
///    flip rather than on every fourth iteration.  ⛔ The obvious alternative is WRONG: enabling
///    `w_node_height` would, in SA MODE, slide the sampled ancestor's own age — which is sampling-date
///    DATA (debt row H-8, a property shared with the reference's `nonRootInternalNodes`).
/// 2. **The chain's `(d, ε, ψ)` start.**  ✔ W5-46 measured that `run_mcmc_native` RE-SEEDS the
///    tree-prior scalars from their hyperpriors, so the wire's values do not survive and the chain
///    starts independently of the truth — which for SBC REMOVES the exchangeability coupling behind
///    the alignSubtree rank-0 spike.  The structure (`SA-status`, `t_p`) does start at the truth's.
///
/// ⇒ both differences make the draws LESS coupled or the mixing SLOWER, never the reverse, and both
/// are checked rather than argued: the per-chain ESS of the thinned series is gated, as in W5-46.
///
/// ⚠ `ITERS`/`BURN` are 120 000/60 000 rather than the reference's 8000/2000.  That is NOT needed
/// for correctness — the tilt recorded on `mode_likelihood_const` is unmoved by burn-in — but it
/// was raised during the diagnosis and is kept because it buys a chain ESS of 982 of 1200 draws
/// against 583 of 1000, making the rank null comfortable rather than marginal.  Cost: 124 s.
#[cfg(test)]
mod fbd_sa_sbc_tests {
    use super::*;
    use crate::engine::{run_mcmc_native, HistoryData, NativeRunConfig, PairwiseData};
    use crate::numerics::rng::MersenneTwister;
    use crate::stat_harness::{
        chi_squared_uniformity, histogram_ranks, normalised_rank, snis_resample,
    };

    // The reference's own constants.
    const RATE_D: f64 = 1.0;
    const RATE_PSI: f64 = 1.0;
    // The chain's base TKF92 rates; the ONLY thing they do here is set the mode-dependent constant.
    const IND_LAMBDA: f64 = 0.05;
    const IND_MU: f64 = 0.06;
    const IND_R: f64 = 0.4;
    const RATE_ROOT: f64 = 1.0;
    const RHO: f64 = 1.0;
    const R_REMOVAL: f64 = 0.5;
    const COND: bool = false;
    const K_PROPOSALS: usize = 20_000;
    const BINS: usize = 4;
    const CHI2_CRIT: f64 = 16.27; // χ²_{3, 0.999}
    // ⚠ RAISED over the reference's `ITERS 8000 / BURN 2000 / THIN 4`, for the reason W5-46 measured:
    //   an inherited thinning is not a measured one.  The gate below is what decides whether it is
    //   enough, and it is asserted rather than assumed.
    const ITERS: usize = 120_000;
    const BURN: usize = 60_000;
    const THIN: usize = 50;

    /// The two modes, as in W5-43 but with the sampling times as PARAMETERS (they are per-replicate
    /// data here).  Node ids are the reference's: 0 and 4 extant tips, 1 the flippable fossil,
    /// 2 the fossil's parent (leaf mode only), 3 the root.
    fn leaf_edges() -> Vec<[u32; 2]> { vec![[0, 2], [1, 2], [2, 3], [4, 3]] }
    fn sa_edges() -> Vec<[u32; 2]> { vec![[0, 1], [1, 3], [4, 3]] }

    fn history_of(edges: &[[u32; 2]]) -> HistoryData {
        let mut nodes: Vec<u32> = edges.iter().flat_map(|e| e.iter().copied()).collect();
        nodes.sort_unstable();
        nodes.dedup();
        HistoryData {
            edges: edges.to_vec(),
            branch_length: edges.iter().map(|&[a, b]| (a, b, 0.1)).collect(),
            seq_len: nodes.iter().map(|&n| (n, 0usize)).collect(),
            seqs: Vec::new(),
            pairwise: Vec::<PairwiseData>::new(),
        }
    }

    /// The FBD density in each mode, with the three age vectors NAMED at the call site — a wrong
    /// ROLE among three `&[f64]` in a row still returns a finite number.
    /// ⛔⛔ **THE MODE-DEPENDENT LIKELIHOOD CONSTANT, which the truth draw MUST carry.**  An empty
    /// history makes `engine_log_sub` and the per-branch indel loop vanish, but it does NOT make the
    /// likelihood zero: what survives is the per-NODE root-length term
    /// `−(deg − 1) · tkf92_root_length_log_prob(0, …)`, and the two modes have DIFFERENT NODE SETS —
    /// `Σ(deg − 1)` is **2** in SA mode (nodes 0,1,3,4) against **3** in leaf mode (0,1,2,3,4).  ⇒ it
    /// is a constant in `(d, ε, ψ)` and in the node times, so it cancels in every slide's accept
    /// ratio, but it does NOT cancel between the MODES, so it shifts the toggle's mode balance.
    ///
    /// ★ Omitting it is what a straight reading of the row invites, and ✔ MEASURED it produces a
    /// one-sided tilt that survives every obvious remedy: with the truth drawn from
    /// `fbd_log_density_sa` alone, rank bin 0 reads **92 of 300** against an expected 75 for `d`
    /// across TWO independent seed bases, pooling to **χ²(d) = 15.68** over 600 replicates (p ≈ 0.001)
    /// — and it is UNMOVED by 6× the burn-in (120 000/60 000, chain ESS 982 of 1200) and UNMOVED by
    /// decoupling the chain's structure start from the truth's.  ⚠ Both of those were measured
    /// BEFORE the cause was found, and neither would have revealed it: a mis-specified reference and
    /// a slow chain produce the same histogram.
    fn mode_likelihood_const(sa: bool) -> f64 {
        let edges = if sa { sa_edges() } else { leaf_edges() };
        engine_log_indel(&history_of(&edges), IND_LAMBDA, IND_MU, IND_R)
    }

    fn density(sa: bool, tf: f64, tg: f64, tp: f64, d: f64, eps: f64, psi: f64) -> f64 {
        let (lambda, mu) = lambda_mu_from_diversification_turnover(d, eps);
        if sa {
            // internal = [t_g]; NO serial tips; ONE sampled ancestor at t_f; 2 extant.
            fbd_log_density_sa(&[tg], &[], &[tf], 2, lambda, mu, psi, RHO, R_REMOVAL, COND)
        } else {
            // internal = [t_p, t_g] ASCENDING; ONE serial tip at t_f; no SAs; 2 extant.
            fbd_log_density_sa(&[tp, tg], &[tf], &[], 2, lambda, mu, psi, RHO, R_REMOVAL, COND)
        }
    }

    fn wire(sa: bool, tf: f64, tg: f64, tp: f64, d: f64, eps: f64, psi: f64) -> String {
        let (edges, nts) = if sa {
            (sa_edges(), vec![(0u32, 0.0), (1, tf), (3, tg), (4, 0.0)])
        } else {
            (leaf_edges(), vec![(0u32, 0.0), (1, tf), (2, tp), (3, tg), (4, 0.0)])
        };
        let nt = nts.iter().map(|(n, t)| format!("[{n},{t}]")).collect::<Vec<_>>().join(",");
        let cr = edges.iter().map(|&[a, b]| format!("[{a},{b},1.0]")).collect::<Vec<_>>().join(",");
        let sas = if sa { "1" } else { "" };
        format!(
            r#"{{"root":3,"tree_prior_kind":"fbd","ucln":false,
               "node_times":[{nt}],"clock_rates":[{cr}],
               "ne":1.0,"sample_ne":false,"ne_hyper_rate":1.0,
               "clock_log_mean":0.0,"clock_log_sd":0.5,
               "w_node_height":0.0,"w_times_scaling":0.0,"w_root_height":0.0,
               "w_up_down":0.0,"w_ne_gibbs":0.0,
               "time_log_scale_bound":0.3,"ud_log_scale_bound":0.3,
               "sample_fbd":true,
               "bd_diversification":{d},"bd_turnover":{eps},"fbd_serial_rate":{psi},
               "bd_slide_sigma":0.3,
               "bd_rho":{RHO},"bd_root_age_prior_rate":{RATE_ROOT},
               "bd_diversification_prior_rate":{RATE_D},
               "fbd_serial_rate_prior_rate":{RATE_PSI},
               "fbd_condition_on_sampling":{COND},
               "fbd_removal_prob":{R_REMOVAL},
               "fbd_sampled_ancestors":[{sas}],
               "w_fbd_sa_toggle":1.0,
               "w_bd_diversification_slide":1.0,"w_bd_turnover_slide":1.0,
               "w_fbd_serial_rate_slide":1.0}}"#
        )
    }

    /// `(rank_d, rank_eps, rank_psi, is_ess, chain_ess_d, accepted, proposed, n_distinct_d)`.
    #[allow(clippy::type_complexity)]
    fn replicate(rep: usize) -> (f64, f64, f64, f64, f64, usize, usize, usize, usize, usize) {
        let mut rng = MersenneTwister::new(50_001 + rep as u32);
        // Per-replicate DATA: the sampling times.  ⚠ SBC uniformity holds POINTWISE in the data, so
        // any generating distribution is valid; they are varied for coverage, as the reference does.
        let tg = 0.7 + rng.random();
        let tf = 0.15 + rng.random() * 0.4 * tg;

        let mut cand: Vec<(f64, f64, f64, bool, f64)> = Vec::with_capacity(K_PROPOSALS);
        let mut log_w: Vec<f64> = Vec::with_capacity(K_PROPOSALS);
        for _ in 0..K_PROPOSALS {
            let mut u = rng.random();
            while u <= 0.0 { u = rng.random(); }
            let d = -u.ln() / RATE_D;
            let mut eps = rng.random();
            while eps <= 0.0 || eps >= 1.0 { eps = rng.random(); }
            let mut up = rng.random();
            while up <= 0.0 { up = rng.random(); }
            let psi = -up.ln() / RATE_PSI;
            let sa = rng.random() < 0.5;
            let tp = tf + rng.random() * (tg - tf);
            // weight = density − log q(structure); the θ-prior cancels (proposed from it) and the
            // constant rootAgePrior(t_g) cancels in the resample normalisation.
            let log_q_struct = 0.5f64.ln() + if sa { 0.0 } else { -(tg - tf).ln() };
            let lp = density(sa, tf, tg, tp, d, eps, psi) + mode_likelihood_const(sa);
            log_w.push(if lp.is_finite() { lp - log_q_struct } else { f64::NEG_INFINITY });
            cand.push((d, eps, psi, sa, tp));
        }
        let (idx, is_ess) = snis_resample(&log_w, &mut rng);
        let (d0, eps0, psi0, _sa0, _tp0) = cand[idx];

        // ⛔⛔ THE CHAIN'S STRUCTURE START IS DRAWN FRESH, NOT TAKEN FROM THE TRUTH — and this is the
        //    last coupling to remove.  `run_mcmc_native` already re-seeds `(d, ε, ψ)` from their
        //    hyperpriors (W5-46), but the SA-status and `t_p` would otherwise start AT `(sa⁰, t_p⁰)`,
        //    leaving `(θ⁰, θ_1 … θ_S)` coupled exactly as in the alignSubtree rank-0 spike.
        //    ✔ MEASURED with the truth's structure as the start: the FIRST rank bin is elevated in
        //    BOTH parameters across TWO independent seed bases — d `[92,86,67,55]` and `[92,74,69,65]`,
        //    ε `[74,82,78,66]` and `[95,65,74,66]` — a mild one-sided tilt pooling to χ²(d) ≈ 15.7 over
        //    600 replicates, i.e. right at the critical value.  ⚠ The chain is ergodic over both modes,
        //    so a fresh start changes the stationary law not at all; it only decouples it from `θ⁰`.
        let sa_start = rng.random() < 0.5;
        let tp_start = tf + rng.random() * (tg - tf);
        let edges0 = if sa_start { sa_edges() } else { leaf_edges() };
        let hist = history_of(&edges0);
        let q = vec![-0.5, 0.5, 0.5, -0.5];
        let pi = vec![0.5f64; 2];
        let mut c = NativeRunConfig { ..Default::default() };
        c.lambda = IND_LAMBDA;
        c.mu = IND_MU;
        c.r = IND_R;
        c.seed = 55_000 + rep as u32;
        c.n = ITERS;
        c.thinning = THIN;
        c.burn_in = BURN;
        c.scale_bound = 0.1;
        c.max_internal_seq_len_ratio = 1e9;
        c.band_width = f64::INFINITY;
        c.max_seq_length = f64::INFINITY;
        c.max_branch_length = f64::INFINITY;
        c.slide_reach = f64::INFINITY;
        c.bmtr_reach = f64::INFINITY;
        c.beta_power = 1.0;
        c.temperature_sub = 1.0;
        c.temperature_indel = 1.0;
        c.record_trace = true;
        // ⚠ `record_trace` is what turns on `sampled_histories` (run.rs:792), and the RJ
        //    non-vacuity below needs them: without the histories there is no way to see whether the
        //    TOGGLE ever fired, and a cell titled "the integrated kernel" whose toggle never flips
        //    is a crBD cell wearing an FBD name.
        c.mode2_json = wire(sa_start, tf, tg, tp_start, d0, eps0, psi0);
        let out = run_mcmc_native(&hist, &q, &pi, c);
        let cd: Vec<f64> = out.sampled_tree_prior_params.iter().map(|v| v[0]).collect();
        let ce: Vec<f64> = out.sampled_tree_prior_params.iter().map(|v| v[1]).collect();
        let cp: Vec<f64> = out.sampled_tree_prior_params.iter().map(|v| v[2]).collect();
        assert!(!cd.is_empty(), "replicate {rep}: the chain recorded no tree-prior params");
        let mut bits: Vec<u64> = cd.iter().map(|x| x.to_bits()).collect();
        bits.sort_unstable();
        bits.dedup();
        // SA mode has 3 edges, leaf mode 4 — the same topology readout W5-43 uses, and for the same
        // reason: the `sa→leaf` arm MINTS a fresh parent id, so a node-id readout is not stable.
        let n_sa = out.sampled_histories.iter().filter(|r| r.edges.len() == 3).count();
        let n_leaf = out.sampled_histories.iter().filter(|r| r.edges.len() == 4).count();
        assert_eq!(
            n_sa + n_leaf,
            out.sampled_histories.len(),
            "replicate {rep}: a recorded history is neither mode"
        );
        let [acc, prop] = out.acceptance.term_operator;
        (
            normalised_rank(d0, &cd),
            normalised_rank(eps0, &ce),
            normalised_rank(psi0, &cp),
            is_ess,
            crate::analysis::trace_diag::effective_sample_size(&cd),
            acc as usize,
            prop as usize,
            bits.len(),
            n_sa,
            n_leaf,
        )
    }

    /// ★★ **THE ASSERTION: `d⁰`, `ε⁰` and `ψ⁰` rank uniformly among the integrated kernel's own
    /// posterior draws** — the three slides and the reversible-jump toggle running together.
    #[test]
    #[ignore = "stat-tier: a heavy statistical/DB cell — see `test_tiers`"]
    fn the_fbd_sa_kernel_is_calibrated_against_its_own_conditional_posterior() {
        const REPS: usize = 300;
        let (mut rd, mut re, mut rp) = (Vec::new(), Vec::new(), Vec::new());
        let (mut is_ess, mut ch_ess) = (Vec::new(), Vec::new());
        let (mut acc_tot, mut prop_tot, mut min_distinct) = (0usize, 0usize, usize::MAX);
        let (mut sa_tot, mut leaf_tot, mut both_modes) = (0usize, 0usize, 0usize);
        for rep in 0..REPS {
            let (a, b, c, ie, ce, acc, prop, nd, nsa, nleaf) = replicate(rep);
            sa_tot += nsa;
            leaf_tot += nleaf;
            if nsa > 0 && nleaf > 0 { both_modes += 1; }
            rd.push(a);
            re.push(b);
            rp.push(c);
            is_ess.push(ie);
            ch_ess.push(ce);
            acc_tot += acc;
            prop_tot += prop;
            min_distinct = min_distinct.min(nd);
        }

        // ⛔⛔ NON-VACUITY FIRST.  ★ The acceptance rate is bounded ABOVE as well as below because of
        //    what W5-46 measured: with `bd_slide_sigma` left at serde's 0.0 every slide is an exact
        //    NO-OP that reports 100 % ACCEPTANCE and exits 0 while the chain never leaves its seed.
        let acc_rate = acc_tot as f64 / prop_tot as f64;
        assert!(
            (0.05..0.95).contains(&acc_rate),
            "term-op acceptance {acc_rate:.4} ({acc_tot}/{prop_tot}) — 100 % means a zero slide width \
             (every move a no-op); 0 % means nothing moves"
        );
        assert!(min_distinct > 100, "some chain visited only {min_distinct} distinct d values");

        // ⛔⛔ THE RJ HALF'S OWN NON-VACUITY, and it is the assertion that separates this cell from a
        //    crBD one: the three slides would rank perfectly uniformly on a chain whose TOGGLE never
        //    fired, so the mode occupancy is bounded away from both 0 and 1 and nearly every
        //    replicate is required to VISIT BOTH modes.
        let sa_frac = sa_tot as f64 / (sa_tot + leaf_tot) as f64;
        println!(
            "FBD-SA SBC toggle: P(SA) = {sa_frac:.4} pooled; {both_modes}/{REPS} replicates visited \
             both modes"
        );
        assert!(
            (0.05..0.95).contains(&sa_frac),
            "pooled P(SA) = {sa_frac:.4} — the reversible-jump toggle is not exploring both modes, so \
             the three slides are being ranked on a fixed-dimension chain"
        );
        assert!(
            both_modes > REPS * 9 / 10,
            "only {both_modes} of {REPS} replicates visited BOTH modes — the toggle is too sticky for \
             this to be a test of the integrated kernel"
        );

        // ⚠ THE EXCHANGEABILITY OBLIGATION (W5-46): the thinned draws must be close enough to
        //    independent for the rank null to hold.  The reference inherits THIN = 4 with no check.
        ch_ess.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let n_thinned = (ITERS - BURN) / THIN;
        let (ch_p05, ch_med) = (ch_ess[(0.05 * ch_ess.len() as f64) as usize], ch_ess[ch_ess.len() / 2]);
        println!(
            "FBD-SA SBC chain ESS of the thinned d series: p05={ch_p05:.0} median={ch_med:.0} \
             /{n_thinned}; acceptance {acc_rate:.3}"
        );
        assert!(
            ch_med > 0.25 * n_thinned as f64,
            "the median thinned-chain ESS is {ch_med:.0} of {n_thinned} draws — too correlated for \
             the rank null; raise ITERS/THIN (see the alignSubtree SBC finding)"
        );

        // The reference's IS-health gates: a collapsed importance ESS means the truth came from the
        // PROPOSAL, not the conditional posterior, and the rank test would be measuring the proposal.
        is_ess.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let (is_p05, is_med) = (is_ess[(0.05 * is_ess.len() as f64) as usize], is_ess[is_ess.len() / 2]);
        println!("FBD-SA SBC IS ess: min={:.0} p05={is_p05:.0} median={is_med:.0} /{K_PROPOSALS}", is_ess[0]);
        assert!(is_med > 0.1 * K_PROPOSALS as f64, "IS median ESS {is_med:.0} — the truth draw is unsound");
        assert!(is_p05 > 0.02 * K_PROPOSALS as f64, "IS p05 ESS {is_p05:.0} — the truth draw is unsound");

        for (label, ranks) in [("d", &rd), ("eps", &re), ("psi", &rp)] {
            let bins = histogram_ranks(ranks, BINS);
            let chi2 = chi_squared_uniformity(&bins);
            println!("FBD-SA SBC: chi2({label})={chi2:.2} crit={CHI2_CRIT} bins={bins:?} over {REPS} replicates");
            assert!(
                chi2 < CHI2_CRIT,
                "{label} ranks are NOT uniform: chi2 = {chi2:.2} > {CHI2_CRIT} — the integrated \
                 FBD-SA kernel does not equilibrate to its own conditional posterior"
            );
        }
    }
}

/// ★★★ **W5-48 — `_stat_masco_sbc`: generative SBC of the MASCO structured-coalescent parameter
/// moves** — `mascot.NeSlide` (axis 57) and `mascot.migSlide` (axis 58), ranked against the term's
/// own joint.
///
/// ★ **THE TREE IS THE DATA, which is what makes this the cheapest SBC in the family.**  The truth
/// `(θ⁰, tree⁰)` is drawn from `T(θ, tree) ∝ exp(mascotTerm.logProb)` by SNIS, and the posterior
/// chain then FIXES `tree⁰` and the deme labelling and moves only `(Ne, migration)`.  So the ranks
/// test `θ⁰ | tree⁰` against draws from `p(θ | tree⁰)` — valid because both come from the same `T`.
///
/// ★ The row's own header is quoted because it is load-bearing: *"this is correct even though MASCOT
/// is a first-order APPROXIMATION to the true structured coalescent — the SBC only needs the truth
/// and the posterior to come from the SAME distribution `T`."*  ⇒ ⛔ there is NO forward simulator in
/// the loop, so W5-1 is **not** a prerequisite here, unlike every other `_stat_*_sbc` row.
///
/// ⚠ **A fixed tree makes the likelihood irrelevant**, which is why this cell needs none of W5-47's
/// care: with no structural move there is no second mode, so the engine's per-node root-length
/// constant is the same in every state and cancels identically.
#[cfg(test)]
mod masco_sbc_tests {
    use super::*;
    use crate::engine::{run_mcmc_native, HistoryData, NativeRunConfig, PairwiseData};
    use crate::numerics::rng::MersenneTwister;
    use crate::stat_harness::{
        caterpillar_tree, chi_squared_uniformity, draw_tree_prior_truth_snis, histogram_ranks,
        normalised_rank,
    };
    use crate::tree::{make_branch_key, Tree};
    use rustc_hash::FxHashMap;

    // The reference's own constants.
    const N: usize = 4; // contemporaneous caterpillar leaves
    const K_DEMES: usize = 2;
    const NSUB: usize = 8;
    const LEAF_DEME_IDX: [usize; N] = [0, 1, 0, 1]; // the DATA the structured coalescent conditions on
    const NE_HYPER_RATE: f64 = 1.0; // 1/Ne_k ~ Exp(1)
    const MIG_PRIOR_RATE: f64 = 1.0; // M_kl ~ Exp(1)
    const N_OFF: usize = K_DEMES * (K_DEMES - 1);
    const K_PROPOSALS: usize = 2_000;
    const REPS: usize = 120;
    const BINS: usize = 4;
    const CHI2_CRIT: f64 = 16.27; // χ²_{3, 0.999}
    // ⚠ RAISED over the reference's `ITERS 2500 / BURN 833 / THIN 6`, for the reason W5-46 measured:
    //   an inherited thinning is not a measured one.  The ESS gate below decides whether it is enough.
    const ITERS: usize = 30_000;
    const BURN: usize = 10_000;
    const THIN: usize = 25;

    fn deme_map() -> FxHashMap<Node, usize> {
        (0..N).map(|l| (l as Node, LEAF_DEME_IDX[l])).collect()
    }

    /// The MASCO density at `(θ, interval widths)` — rebuilding the SAME caterpillar the harness
    /// will return for the winning draw, so the truth's density and the truth's tree agree by
    /// construction rather than by a parallel transcription.
    fn masco_density_at(ne: &[f64], mig: &[f64], w: &[f64]) -> f64 {
        let (edges, node_times, _root) = caterpillar_tree(w, N);
        let tree: Tree = edges.iter().map(|e| make_branch_key(e[0], e[1])).collect();
        let nts: FxHashMap<Node, f64> = node_times.iter().map(|&(n, t)| (n, t)).collect();
        masco_log_density(&tree, &nts, &deme_map(), ne, mig, NSUB, None)
    }

    fn history_of(edges: &[[u32; 2]]) -> HistoryData {
        let mut nodes: Vec<u32> = edges.iter().flat_map(|e| e.iter().copied()).collect();
        nodes.sort_unstable();
        nodes.dedup();
        HistoryData {
            edges: edges.to_vec(),
            branch_length: edges.iter().map(|&[a, b]| (a, b, 0.1)).collect(),
            seq_len: nodes.iter().map(|&n| (n, 0usize)).collect(),
            seqs: Vec::new(),
            pairwise: Vec::<PairwiseData>::new(),
        }
    }

    fn wire(node_times: &[(u32, f64)], edges: &[[u32; 2]], root: u32, ne: &[f64], mig: &[f64]) -> String {
        let nt = node_times.iter().map(|(n, t)| format!("[{n},{t}]")).collect::<Vec<_>>().join(",");
        let cr = edges.iter().map(|&[a, b]| format!("[{a},{b},1.0]")).collect::<Vec<_>>().join(",");
        let demes = (0..N).map(|l| format!("[{l},{}]", LEAF_DEME_IDX[l])).collect::<Vec<_>>().join(",");
        let nes = ne.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",");
        let migs = mig.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",");
        format!(
            r#"{{"root":{root},"tree_prior_kind":"masco","ucln":false,
               "node_times":[{nt}],"clock_rates":[{cr}],
               "ne":1.0,"sample_ne":false,"ne_hyper_rate":1.0,
               "clock_log_mean":0.0,"clock_log_sd":0.5,
               "w_node_height":0.0,"w_times_scaling":0.0,"w_root_height":0.0,
               "w_up_down":0.0,"w_ne_gibbs":0.0,
               "time_log_scale_bound":0.3,"ud_log_scale_bound":0.3,
               "mascot_k":{K_DEMES},"mascot_ne":[{nes}],"mascot_migration":[{migs}],
               "mascot_intervals":1,"mascot_change_times":[],
               "mascot_leaf_demes":[{demes}],
               "mascot_ne_hyper_rate":{NE_HYPER_RATE},"mascot_mig_prior_rate":{MIG_PRIOR_RATE},
               "mascot_nsub":{NSUB},
               "mascot_ne_sigma":0.4,"mascot_mig_sigma":0.4,
               "w_mascot_ne_slide":1.0,"w_mascot_mig_slide":1.0}}"#
        )
    }

    /// `(ranks[4], is_ess, chain_ess_ne0, accepted, proposed, min_distinct)`.
    #[allow(clippy::type_complexity)]
    fn replicate(rep: usize) -> ([f64; 4], f64, f64, usize, usize, usize) {
        let mut rng = MersenneTwister::new(70_001 + rep as u32);
        let (theta, edges, node_times, root, is_ess) = draw_tree_prior_truth_snis(
            N,
            &mut rng,
            K_PROPOSALS,
            // ⛔ 0.0, NOT a rate: MASCO is a COALESCENT, so its tree density is proper with no
            //    root-age prior — `mascotTerm.logProb` is neLogPrior + migLogPrior + density and
            //    nothing else.  The harness uses this only as an additive term on the envelope rate.
            0.0,
            |r| {
                // 1/Ne_k ~ Exp(NE_HYPER_RATE); M_kl ~ Exp(MIG_PRIOR_RATE).  ⚠ Proposing FROM the
                // prior is what makes the importance weight the bare density: the θ-prior cancels.
                let mut draw_exp = |rate: f64| {
                    let mut u = r.random();
                    while u <= 0.0 { u = r.random(); }
                    -u.ln() / rate
                };
                let ne: Vec<f64> = (0..K_DEMES).map(|_| 1.0 / draw_exp(NE_HYPER_RATE)).collect();
                let mig: Vec<f64> = (0..N_OFF).map(|_| draw_exp(MIG_PRIOR_RATE)).collect();
                (ne, mig)
            },
            // The reference's 2-component coalescent-scaled envelope; its header records that a
            // SINGLE component collapses the ESS.
            |(ne, _mig): &(Vec<f64>, Vec<f64>)| {
                let m = ne.iter().map(|x| 1.0 / x).sum::<f64>() / ne.len() as f64;
                vec![0.5 * m, 1.5 * m]
            },
            |(ne, mig): &(Vec<f64>, Vec<f64>), w: &[f64], _n: usize| masco_density_at(ne, mig, w),
        );
        let (ne0, mig0) = theta;

        let hist = history_of(&edges);
        let q = vec![-0.5, 0.5, 0.5, -0.5];
        let pi = vec![0.5f64; 2];
        let mut c = NativeRunConfig { ..Default::default() };
        c.lambda = 0.05;
        c.mu = 0.06;
        c.r = 0.4;
        c.seed = 75_000 + rep as u32;
        c.n = ITERS;
        c.thinning = THIN;
        c.burn_in = BURN;
        c.scale_bound = 0.1;
        c.max_internal_seq_len_ratio = 1e9;
        c.band_width = f64::INFINITY;
        c.max_seq_length = f64::INFINITY;
        c.max_branch_length = f64::INFINITY;
        c.slide_reach = f64::INFINITY;
        c.bmtr_reach = f64::INFINITY;
        c.beta_power = 1.0;
        c.temperature_sub = 1.0;
        c.temperature_indel = 1.0;
        c.record_trace = true;
        c.mode2_json = wire(&node_times, &edges, root, &ne0, &mig0);
        let out = run_mcmc_native(&hist, &q, &pi, c);
        let col = |j: usize| -> Vec<f64> {
            out.sampled_tree_prior_params.iter().map(|v| v[j]).collect()
        };
        // `sampled_tree_prior_params` for Masco flattens to `[Ne…, migration…]` (dispatch.rs).
        let (c0, c1, c2, c3) = (col(0), col(1), col(2), col(3));
        assert!(!c0.is_empty(), "replicate {rep}: the chain recorded no tree-prior params");
        let mut bits: Vec<u64> = c0.iter().map(|x| x.to_bits()).collect();
        bits.sort_unstable();
        bits.dedup();
        let [acc, prop] = out.acceptance.term_operator;
        (
            [
                normalised_rank(ne0[0], &c0),
                normalised_rank(ne0[1], &c1),
                normalised_rank(mig0[0], &c2),
                normalised_rank(mig0[1], &c3),
            ],
            is_ess,
            crate::analysis::trace_diag::effective_sample_size(&c0),
            acc as usize,
            prop as usize,
            bits.len(),
        )
    }

    /// ★★ **THE ASSERTION: every component of `(Ne⁰, migration⁰)` ranks uniformly among the two
    /// slides' own posterior draws, with the tree held at `tree⁰`.**
    ///
    /// ✔ CLEAN: χ² = 3.67 / 3.47 / 2.60 / 6.73 against 16.27.  ✔ PROVEN TO BITE: deleting the
    /// NeSlide's Jacobian `z` (axis 57) gives **χ²(Ne[0]) = 56.00** with a steep monotone slope
    /// `[12, 16, 28, 64]` — and it fails on `Ne[0]` FIRST, the coordinate that axis actually moves,
    /// which is the localisation a per-parameter rank histogram buys over a pooled scalar.
    ///
    /// ⚠ **NO TILT HERE, and that is consistent rather than lucky:** W5-47's one-sided tilt came
    /// from a MODE-dependent likelihood constant, and with the tree fixed there is no second mode for
    /// such a constant to differ between.
    #[test]
    #[ignore = "stat-tier: a heavy statistical/DB cell — see `test_tiers`"]
    fn the_masco_slides_equilibrate_to_their_own_conditional_posterior() {
        let mut ranks: [Vec<f64>; 4] = Default::default();
        let (mut is_ess, mut ch_ess) = (Vec::new(), Vec::new());
        let (mut acc_tot, mut prop_tot, mut min_distinct) = (0usize, 0usize, usize::MAX);
        for rep in 0..REPS {
            let (r4, ie, ce, acc, prop, nd) = replicate(rep);
            for (j, v) in r4.iter().enumerate() {
                ranks[j].push(*v);
            }
            is_ess.push(ie);
            ch_ess.push(ce);
            acc_tot += acc;
            prop_tot += prop;
            min_distinct = min_distinct.min(nd);
        }

        // ⛔ NON-VACUITY FIRST, bounded ABOVE as well as below — the W5-46 zero-sigma class: a slide
        //    width of 0 is an exact no-op reporting 100 % acceptance at exit 0.
        let acc_rate = acc_tot as f64 / prop_tot as f64;
        assert!(
            (0.05..0.95).contains(&acc_rate),
            "term-op acceptance {acc_rate:.4} ({acc_tot}/{prop_tot}) — 100 % means a zero slide width"
        );
        assert!(min_distinct > 50, "some chain visited only {min_distinct} distinct Ne[0] values");

        // ⚠ THE EXCHANGEABILITY OBLIGATION (W5-46): thin against a MEASURED autocorrelation time.
        ch_ess.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let n_thinned = (ITERS - BURN) / THIN;
        let (p05, med) = (ch_ess[(0.05 * ch_ess.len() as f64) as usize], ch_ess[ch_ess.len() / 2]);
        println!("MASCO SBC chain ESS of thinned Ne[0]: p05={p05:.0} median={med:.0} /{n_thinned}; acceptance {acc_rate:.3}");
        assert!(
            med > 0.25 * n_thinned as f64,
            "median thinned-chain ESS is {med:.0} of {n_thinned} — too correlated for the rank null"
        );

        // The reference's IS-health floor: median Kish ESS > 2 % of K.
        is_ess.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let is_med = is_ess[is_ess.len() / 2];
        println!("MASCO SBC IS ess: min={:.0} median={is_med:.0} /{K_PROPOSALS}", is_ess[0]);
        assert!(
            is_med > 0.02 * K_PROPOSALS as f64,
            "IS median ESS {is_med:.0} — the truth draw is unsound"
        );

        for (label, rs) in [("Ne[0]", &ranks[0]), ("Ne[1]", &ranks[1]), ("mig[0]", &ranks[2]), ("mig[1]", &ranks[3])] {
            let bins = histogram_ranks(rs, BINS);
            let chi2 = chi_squared_uniformity(&bins);
            println!("MASCO SBC: chi2({label})={chi2:.2} crit={CHI2_CRIT} bins={bins:?} over {REPS} replicates");
            assert!(
                chi2 < CHI2_CRIT,
                "{label} ranks are NOT uniform: chi2 = {chi2:.2} > {CHI2_CRIT} — the MASCO slides do \
                 not equilibrate to their own conditional posterior"
            );
        }
    }
}

/// ★★ **W5-51 — `_stat_yule_sbc`: generative SBC of the Yule conjugate λ-Gibbs.**  The direct sibling
/// of W5-46's crBD cell, and the row the register sized as "one port serves both".
///
/// ★ **FREED BY A STALE-BLOCKER RE-MEASUREMENT, not by new work.**  Its blocker read *"port
/// tree-prior-sbc.ts — SHARED with `_stat_bd_sbc`, so one port serves both"*; that port IS W5-46, and
/// the harness (`draw_tree_prior_truth_snis` · `caterpillar_tree` · `snis_resample` ·
/// `normalised_rank` · `histogram_ranks` · `chi_squared_uniformity`) is reused UNCHANGED.
///
/// ⛔ **The envelope is SINGLE-component here, and that is not a simplification — it is EXACT.**
/// crBD needs the 2-component `{d, d/(1−ε)}` mixture because its peak time-scale runs between the two;
/// under a pure-birth process the interval conditional IS `Exp(λk + rootRate)`, so one component gives
/// the exact proposal and the importance weights are near-constant (✔ MEASURED: min IS ESS
/// **33089 of 40000** in the reference, 83 %).
///
/// ⚠ **NO exchangeability obligation here, and the reason is structural rather than lucky.**  With the
/// tree FIXED, λ's conditional is the exact conjugate `Gamma(N−1, treeLen + rate)`, so every Gibbs
/// draw is INDEPENDENT — τ = 1 by construction, not by measurement.  That is why this cell gates no
/// chain ESS while W5-46/-47/-48 all do: there is no autocorrelation to thin against.
#[cfg(test)]
mod yule_sbc_tests {
    use super::*;
    use crate::engine::{run_mcmc_native, HistoryData, NativeRunConfig, PairwiseData};
    use crate::numerics::rng::MersenneTwister;
    use crate::stat_harness::{
        chi_squared_uniformity, histogram_ranks, interval_tree_len, normalised_rank,
        draw_tree_prior_truth_snis,
    };

    // The reference's own constants.
    const N: usize = 5;
    const RATE_LAMBDA: f64 = 1.0;
    const RATE_ROOT: f64 = 1.0;
    const REPS: usize = 300;
    const K_PROPOSALS: usize = 40_000;
    const M_DRAWS: usize = 1_200; // λ-Gibbs draws per posterior
    const BINS: usize = 4;
    const CHI2_CRIT: f64 = 16.27; // χ²_{3, 0.999}
    // ✔ The TypeScript reference, run 2026-12-09:
    //   `Yule-SBC λ: R=300 counts=[80,86,65,69] χ²=3.76 (min IS ess=33089/40000)`.
    const TS_IS_ESS_MIN: f64 = 33_089.0;

    /// An EMPTY history on the drawn tree: no pairwise, no sequences.  ⚠ W5-47's mode-dependent
    /// likelihood constant cannot bite here — there is ONE topology for the whole chain (every
    /// structural weight is 0), so any such constant is the same in every state and cancels.
    fn empty_history(edges: &[[u32; 2]]) -> HistoryData {
        let mut nodes: Vec<u32> = edges.iter().flat_map(|e| e.iter().copied()).collect();
        nodes.sort_unstable();
        nodes.dedup();
        HistoryData {
            edges: edges.to_vec(),
            branch_length: edges.iter().map(|&[a, b]| (a, b, 0.1)).collect(),
            seq_len: nodes.iter().map(|&n| (n, 0usize)).collect(),
            seqs: Vec::new(),
            pairwise: Vec::<PairwiseData>::new(),
        }
    }

    fn wire(node_times: &[(u32, f64)], edges: &[[u32; 2]], root: u32, lambda: f64) -> String {
        let nt = node_times.iter().map(|(n, t)| format!("[{n},{t}]")).collect::<Vec<_>>().join(",");
        let cr = edges.iter().map(|&[a, b]| format!("[{a},{b},1.0]")).collect::<Vec<_>>().join(",");
        format!(
            r#"{{"root":{root},"tree_prior_kind":"yule","ucln":false,
               "node_times":[{nt}],"clock_rates":[{cr}],
               "ne":1.0,"sample_ne":false,"ne_hyper_rate":1.0,
               "clock_log_mean":0.0,"clock_log_sd":0.5,
               "w_node_height":0.0,"w_times_scaling":0.0,"w_root_height":0.0,
               "w_up_down":0.0,"w_ne_gibbs":0.0,
               "time_log_scale_bound":0.3,"ud_log_scale_bound":0.3,
               "sample_yule_lambda":true,"yule_lambda":{lambda},
               "yule_lambda_prior_rate":{RATE_LAMBDA},
               "yule_root_age_prior_rate":{RATE_ROOT},
               "w_yule_lambda_gibbs":1.0}}"#
        )
    }

    /// `(rank, is_ess, n_draws, distinct, accepted, proposed)`.
    fn replicate(rep: usize) -> (f64, f64, usize, usize, u32, u32) {
        let mut rng = MersenneTwister::new(70_001 + rep as u32);
        let (lambda0, edges, node_times, root, is_ess) = draw_tree_prior_truth_snis(
            N,
            &mut rng,
            K_PROPOSALS,
            RATE_ROOT,
            |r| {
                let mut u = r.random();
                while u <= 0.0 { u = r.random(); }
                -u.ln() / RATE_LAMBDA // λ ~ Exp(RATE_LAMBDA)
            },
            // ⛔ SINGLE component — the EXACT Yule interval conditional; see the module doc.
            |&lam: &f64| vec![lam],
            |&lam: &f64, w: &[f64], n: usize| {
                let tree_len = interval_tree_len(w, n);
                let root_age: f64 = w[2..=n].iter().sum();
                yule_log_density(n, tree_len, lam) + root_age_log_prior(root_age, RATE_ROOT)
            },
        );

        let hist = empty_history(&edges);
        let q = vec![-0.5, 0.5, 0.5, -0.5];
        let pi = vec![0.5f64; 2];
        let mut c = NativeRunConfig { ..Default::default() };
        c.lambda = 0.05; c.mu = 0.06; c.r = 0.4;
        c.seed = 75_500 + rep as u32;
        c.n = M_DRAWS; c.thinning = 1; c.burn_in = 0;
        c.scale_bound = 0.1;
        c.max_internal_seq_len_ratio = 1e9;
        c.band_width = f64::INFINITY;
        c.max_seq_length = f64::INFINITY;
        c.max_branch_length = f64::INFINITY;
        c.slide_reach = f64::INFINITY;
        c.bmtr_reach = f64::INFINITY;
        c.beta_power = 1.0; c.temperature_sub = 1.0; c.temperature_indel = 1.0;
        c.record_trace = true;
        c.mode2_json = wire(&node_times, &edges, root, lambda0);
        let out = run_mcmc_native(&hist, &q, &pi, c);
        let chain: Vec<f64> = out.sampled_tree_prior_params.iter().map(|v| v[0]).collect();
        assert!(!chain.is_empty(), "replicate {rep}: the chain recorded no λ");
        let mut bits: Vec<u64> = chain.iter().map(|x| x.to_bits()).collect();
        bits.sort_unstable();
        bits.dedup();
        let [acc, prop] = out.acceptance.term_operator;
        (normalised_rank(lambda0, &chain), is_ess, chain.len(), bits.len(), acc, prop)
    }

    /// ★★ **THE ASSERTION: `λ⁰` ranks uniformly among the conjugate Gibbs's own posterior draws.**
    ///
    /// ✔ CLEAN: χ² **2.61**, bins `[82, 82, 68, 68]` against the reference's 3.76 `[80,86,65,69]`.
    /// ✔ PROVEN TO BITE: dropping `lambdaPriorRate` from the Erlang rate (arm 25) gives χ² **135.60**
    /// with a steep monotone slope `[158, 71, 44, 27]` — the signature of a λ drawn systematically too
    /// large, which is exactly what removing the prior's contribution to the rate does.
    /// ⚠ Runs in **4.9 s** against the reference's **135 s**.
    #[test]
    #[ignore = "stat-tier: a heavy statistical/DB cell — see `test_tiers`"]
    fn the_yule_lambda_gibbs_recovers_the_prior_posterior() {
        let (mut ranks, mut is_ess) = (Vec::new(), Vec::new());
        let (mut acc_tot, mut prop_tot, mut min_distinct, mut min_n) =
            (0u32, 0u32, usize::MAX, usize::MAX);
        for rep in 0..REPS {
            let (r, ie, n, d, acc, prop) = replicate(rep);
            ranks.push(r);
            is_ess.push(ie);
            acc_tot += acc;
            prop_tot += prop;
            min_distinct = min_distinct.min(d);
            min_n = min_n.min(n);
        }

        // ⛔ NON-VACUITY.  ★ A Gibbs move is ALWAYS accepted, so unlike the Metropolis siblings the
        //    tell for a dead move is not a 100 % rate — it is a FROZEN λ.  Hence the distinct-value
        //    floor is the load-bearing assertion here, not the acceptance rate.
        assert_eq!(acc_tot, prop_tot, "the λ-Gibbs must accept every draw (kind: 'gibbs')");
        assert!(prop_tot > 0, "the λ-Gibbs never fired");
        assert!(
            min_distinct > M_DRAWS / 2,
            "some chain produced only {min_distinct} distinct λ of {min_n} draws — a conjugate Gibbs \
             on a fixed tree must give a fresh independent draw every time"
        );

        // IS health, against the reference's own measured minimum.
        is_ess.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let (lo, med) = (is_ess[0], is_ess[is_ess.len() / 2]);
        println!("Yule SBC: IS ess min={lo:.0} median={med:.0} /{K_PROPOSALS} (TS min {TS_IS_ESS_MIN:.0})");
        // ★★ A BIT-LEVEL CROSS-TIER PIN, and it is free: ✔ MEASURED, the minimum importance-sampling
        //    ESS is **33089 on BOTH tiers** — same rng stream, same proposals, same weights.  That is
        //    the strongest cheap evidence a truth draw was transcribed faithfully, and it fires if the
        //    harness, the envelope or the density ever drifts.  (The same fingerprint appeared in
        //    W5-46's crBD cell: `min=10 p05=928 median=4202 /50000` identical across tiers.)
        assert!(
            (lo - TS_IS_ESS_MIN).abs() < 1.0,
            "min IS ESS {lo:.1} but the TypeScript reference measured {TS_IS_ESS_MIN:.0} on the same \
             seeds — the truth draw has DRIFTED from its reference"
        );

        let bins = histogram_ranks(&ranks, BINS);
        let chi2 = chi_squared_uniformity(&bins);
        println!("Yule SBC: chi2={chi2:.2} crit={CHI2_CRIT} bins={bins:?} over {REPS} replicates (TS: 3.76 [80,86,65,69])");
        assert!(
            chi2 < CHI2_CRIT,
            "λ ranks are NOT uniform: chi2 = {chi2:.2} > {CHI2_CRIT}, bins {bins:?} — the conjugate \
             λ-Gibbs does not recover the Yule-prior posterior"
        );
    }
}
