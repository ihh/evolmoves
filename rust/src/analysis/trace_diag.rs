//! §X4b trace-diagnostics for the `adaptMoveWeights` MIXED objective — ports of the pure parts of
//! `ts/diagnostics.ts` (`distanceTraceESS`, the set distances, `windowedStructureESS`) + the
//! `ts/mcmc-runner.ts` `mixedAdaptScores` combiner.  EVERYTHING here is pure f64/integer arithmetic +
//! `floor`/`min`/`max` + IEEE `Inf` semantics (`1/Inf = 0`) — there are NO transcendentals, so JS and Rust
//! agree bit-for-bit with no `DetMath` seam.  The ONLY bit-identity obligations are the ACCUMULATION ORDERS
//! (ascending-index / ascending-lag / the Geyer k-pair loop) — flagged inline.  The engine (engine/)
//! supplies the per-history signatures (`HistSig`), computed from `build_msa` + leaf-id bipartitions; the
//! downstream only reads set membership / cardinalities, so the integer/string key format is
//! equivalence-invariant to the TS name-keyed sets.

use rustc_hash::FxHashSet;

/// A per-history structure signature (the `buildStructureSignatures` output, one per window entry):
/// `topo` = the bipartition-split key set (`historySplits`); `aln` = the per-leaf-pair aligned-pair key set.
#[derive(Clone)]
pub struct HistSig {
    pub topo: FxHashSet<String>,
    pub aln: FxHashSet<String>,
}

/// `inter(a,b)` (ts/diagnostics.ts:868-871): |a ∩ b|, iterating the SMALLER set.  Order-independent (a count).
fn inter_count(a: &FxHashSet<String>, b: &FxHashSet<String>) -> usize {
    let (small, big) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    small.iter().filter(|x| big.contains(*x)).count()
}

/// `alnDist` (ts/diagnostics.ts:873-876) — Jaccard distance over aligned-pair sets: `uni = |a|+|b|−it`,
/// `uni==0 ? 0 : (uni−it)/uni` (f64; `(uni−it)` is the symmetric difference).
pub fn aln_dist(a: &FxHashSet<String>, b: &FxHashSet<String>) -> f64 {
    let it = inter_count(a, b);
    let uni = a.len() + b.len() - it;
    if uni == 0 {
        0.0
    } else {
        (uni - it) as f64 / uni as f64
    }
}

/// `topoDist` (ts/diagnostics.ts:877) — split-set symmetric-difference COUNT `|a|+|b|−2·|a∩b|` (integer as f64).
pub fn topo_dist(a: &FxHashSet<String>, b: &FxHashSet<String>) -> f64 {
    (a.len() + b.len() - 2 * inter_count(a, b)) as f64
}

/// `distinct(sigs)` (ts/diagnostics.ts:863-867) — count of DISTINCT sets by the canonical sorted-join key
/// `Array.from(s).sort().join(';')`.  ASCII keys ⇒ Rust byte-lex sort == TS UTF-16 sort for equality (the
/// count only needs equality, not order).
fn distinct_count<'a>(sigs: impl Iterator<Item = &'a FxHashSet<String>>) -> usize {
    let mut seen: FxHashSet<String> = FxHashSet::default();
    for s in sigs {
        let mut v: Vec<&str> = s.iter().map(|x| x.as_str()).collect();
        v.sort_unstable();
        seen.insert(v.join(";"));
    }
    seen.len()
}

/// `distanceTraceESS` (ts/diagnostics.ts:713-746) — Geyer initial-positive-sequence autocorrelation ESS over
/// a distance series.  `max_lag_opt` is TS `opts.maxLag` (the mixed caller passes 60).  BIT-IDENTITY CANARIES:
/// (1) `d̄(t)` numerator `s` summed in ASCENDING `i` (stride steps), one divide by the integer count; (2) `dInf`
/// summed in ASCENDING `t` over the tail window, one divide; (3) `sumRho` by the k-pair Geyer loop (k=1,3,…)
/// with the `≤0` break; (4) the final `clamp(N/(1+2·sumRho), 1, N)` in that op order.  No transcendentals.
pub fn distance_trace_ess<T>(samples: &[T], dist: impl Fn(&T, &T) -> f64, max_lag_opt: usize) -> f64 {
    let n = samples.len();
    if n < 8 {
        return n as f64;
    }
    // maxLag = max(2, min(opts.maxLag, floor(N/2)))  (ts:720; the mixed caller's opts.maxLag = 60).
    let max_lag = 2usize.max(max_lag_opt.min(n / 2));
    let cap = 1000usize;
    let mut dt = vec![0.0f64; max_lag + 1]; // index 0 unused (stays 0)
    for t in 1..=max_lag {
        let stride = 1usize.max((n - t) / cap);
        let mut s = 0.0f64;
        let mut c = 0usize;
        let mut i = 0usize;
        while i + t < n {
            s += dist(&samples[i], &samples[i + t]);
            c += 1;
            i += stride;
        }
        dt[t] = if c > 0 { s / c as f64 } else { 0.0 };
    }
    let tail_start = 1usize.max((max_lag as f64 * 0.5).floor() as usize);
    let mut d_inf = 0.0f64;
    let mut d_inf_n = 0usize;
    for t in tail_start..=max_lag {
        d_inf += dt[t];
        d_inf_n += 1;
    }
    d_inf = if d_inf_n > 0 { d_inf / d_inf_n as f64 } else { dt[max_lag] };
    if d_inf <= 0.0 {
        return n as f64;
    }
    let mut sum_rho = 0.0f64;
    let mut k = 1usize;
    while k + 1 <= max_lag {
        let pair = (1.0 - dt[k] / d_inf) + (1.0 - dt[k + 1] / d_inf);
        if pair <= 0.0 {
            break;
        }
        sum_rho += pair;
        k += 2;
    }
    let ess = n as f64 / (1.0 + 2.0 * sum_rho);
    ess.min(n as f64).max(1.0)
}

/// `windowedStructureESS` (ts/diagnostics.ts:857-882): `win.len() < 8 ⇒ (+∞, +∞)`; else per-quantity
/// `distinct ≤ 1 ? +∞ : distanceTraceESS(sigs, dist, maxLag=60)` with the Jaccard aln-distance and the
/// integer topo symmetric-difference.  Returns `(alignESS, topoESS)`.
pub fn windowed_structure_ess(win: &[HistSig]) -> (f64, f64) {
    if win.len() < 8 {
        return (f64::INFINITY, f64::INFINITY);
    }
    let distinct_aln = distinct_count(win.iter().map(|s| &s.aln));
    let distinct_topo = distinct_count(win.iter().map(|s| &s.topo));
    let align_ess = if distinct_aln <= 1 {
        f64::INFINITY
    } else {
        distance_trace_ess(win, |a, b| aln_dist(&a.aln, &b.aln), 60)
    };
    let topo_ess = if distinct_topo <= 1 {
        f64::INFINITY
    } else {
        distance_trace_ess(win, |a, b| topo_dist(&a.topo, &b.topo), 60)
    };
    (align_ess, topo_ess)
}

// ============================================================================
// §I1-runner R5 — the SCALAR logL trace estimators (ports of ts/diagnostics.ts).  Pure f64 + integer
// arithmetic + `sqrt` (IEEE-754 CORRECTLY-ROUNDED — NOT a transcendental, so JS `Math.sqrt` == Rust
// `f64::sqrt` bit-for-bit, no DetMath seam) + the `f += step` float loop (same IEEE accumulation as JS).
// BIT-IDENTITY CANARIES (flagged inline): the LEFT-FOLD accumulation orders — grand-sum (chain-major then
// ascending index), the batch inner sum, the within-variance two-pass fold, the geweke window means — must
// match ts/diagnostics.ts exactly.  Chains are `&[&[f64]]` (TS `number[][]`).
// ============================================================================

/// `pooledWithinVariance` (ts/diagnostics.ts:599-608): average over chains of the within-chain sample
/// variance s² = Σ(x−μ)²/(n−1), μ = Σx/n; each a LEFT-fold over the first `n` elements; `W/m` at the end.
fn pooled_within_variance(chains: &[&[f64]], n: usize) -> f64 {
    let m = chains.len();
    let mut w = 0.0f64;
    for c in chains {
        let cc = &c[0..n];
        let mu = cc.iter().fold(0.0f64, |s, &x| s + x) / n as f64;
        w += cc.iter().fold(0.0f64, |s, &x| s + (x - mu) * (x - mu)) / (n - 1) as f64;
    }
    w / m as f64
}

/// `lugsailBatchMeansVariance` (ts/diagnostics.ts:560-596): τ̂²_L = 2·τ̂²(b₁) − τ̂²(b₂), b₁=⌊√n⌋, b₂=⌊b₁/3⌋.
/// `grand` summed chain-major ascending; `muHat = grand/(m·n)`; per batch `bs` summed ascending, `ybar=bs/b`,
/// `ss += (ybar−muHat)²`; `τ̂²(b) = (b/(a·m−1))·ss`.  `lug>0 && finite ? lug : τ̂²(b₁)`.
fn lugsail_batch_means_variance(chains: &[&[f64]], batch_size: Option<usize>) -> f64 {
    let m = chains.len();
    if m == 0 {
        return f64::NAN;
    }
    let n = chains.iter().map(|c| c.len()).min().unwrap();
    if n < 4 {
        return f64::NAN;
    }
    let trunc: Vec<&[f64]> = chains.iter().map(|c| &c[0..n]).collect();
    let mut grand = 0.0f64;
    for c in &trunc {
        for &x in *c {
            grand += x; // chain-major, ascending index (ts: nested for..for)
        }
    }
    let mu_hat = grand / (m * n) as f64;
    let tau_b = |b: usize| -> f64 {
        if b < 1 {
            return f64::NAN;
        }
        let a = n / b; // ⌊n/b⌋ batches per chain
        if a < 1 {
            return f64::NAN;
        }
        let mut ss = 0.0f64;
        for c in &trunc {
            for k in 0..a {
                let mut bs = 0.0f64;
                for t in 0..b {
                    bs += c[k * b + t]; // ascending within batch
                }
                let ybar = bs / b as f64;
                ss += (ybar - mu_hat) * (ybar - mu_hat);
            }
        }
        let am = a * m;
        if am <= 1 {
            return f64::NAN; // denom = a·m − 1 ≤ 0 ⇒ NaN (ts)
        }
        (b as f64 / (am - 1) as f64) * ss
    };
    let b1 = batch_size.unwrap_or((n as f64).sqrt().floor() as usize).max(1);
    let b2 = (b1 / 3).max(1);
    let t1 = tau_b(b1);
    let t2 = tau_b(b2);
    let lug = 2.0 * t1 - t2;
    if lug.is_finite() && lug > 0.0 {
        lug
    } else {
        t1
    }
}

/// `vatsKnudsonRHat` (ts/diagnostics.ts:620-631): √max((n−1)/n + τ̂²_L/(n·s²), 0); `s²==0 ⇒ 1`.
pub fn vats_knudson_r_hat(chains: &[&[f64]], batch_size: Option<usize>) -> f64 {
    let m = chains.len();
    if m < 1 {
        return f64::NAN;
    }
    let n = chains.iter().map(|c| c.len()).min().unwrap();
    if n < 4 {
        return f64::NAN;
    }
    let trunc: Vec<&[f64]> = chains.iter().map(|c| &c[0..n]).collect();
    let s2 = pooled_within_variance(&trunc, n);
    if s2 == 0.0 {
        return 1.0;
    }
    let tau_l = lugsail_batch_means_variance(&trunc, batch_size);
    if !tau_l.is_finite() {
        return f64::NAN;
    }
    ((n - 1) as f64 / n as f64 + tau_l / (n as f64 * s2)).max(0.0).sqrt()
}

/// `lugsailESS` (ts/diagnostics.ts:638-649): max(1, (m·n·s²)/τ̂²_L); degenerate fallbacks → m·n (or n·m if n<4).
pub fn lugsail_ess(chains: &[&[f64]], batch_size: Option<usize>) -> f64 {
    let m = chains.len();
    if m < 1 {
        return f64::NAN;
    }
    let n = chains.iter().map(|c| c.len()).min().unwrap();
    if n < 4 {
        return (n * m) as f64;
    }
    let trunc: Vec<&[f64]> = chains.iter().map(|c| &c[0..n]).collect();
    let s2 = pooled_within_variance(&trunc, n);
    if s2 == 0.0 {
        return (m * n) as f64;
    }
    let tau_l = lugsail_batch_means_variance(&trunc, batch_size);
    if !tau_l.is_finite() || tau_l <= 0.0 {
        return (m * n) as f64;
    }
    (1.0f64).max((m * n) as f64 * s2 / tau_l)
}

/// `geweke` (ts/diagnostics.ts:660-677): z = (x̄_A − x̄_B)/√(τ̂²_A/n_A + τ̂²_B/n_B), windows first 10% vs last
/// 50%; returns `(z, stationary=|z|<2)`.  `n<8 || n_A+n_B>n ⇒ (NaN, true)`; `se==0 ⇒ (0, true)`.
fn geweke(samples: &[f64]) -> (f64, bool) {
    let n = samples.len();
    let n_a = ((n as f64 * 0.1).floor() as usize).max(2);
    let n_b = ((n as f64 * 0.5).floor() as usize).max(2);
    if n < 8 || n_a + n_b > n {
        return (f64::NAN, true);
    }
    let a = &samples[0..n_a];
    let b = &samples[n - n_b..];
    let mean_a = a.iter().fold(0.0f64, |s, &x| s + x) / n_a as f64;
    let mean_b = b.iter().fold(0.0f64, |s, &x| s + x) / n_b as f64;
    let s_a = lugsail_batch_means_variance(&[a], None);
    let s_b = lugsail_batch_means_variance(&[b], None);
    let var_a = if s_a.is_finite() { s_a } else { 0.0 };
    let var_b = if s_b.is_finite() { s_b } else { 0.0 };
    let se = (var_a / n_a as f64 + var_b / n_b as f64).sqrt();
    if se == 0.0 {
        return (0.0, true);
    }
    let z = (mean_a - mean_b) / se;
    (z, z.abs() < 2.0)
}

/// `autoBurnIn` (ts/diagnostics.ts:686-696): smallest prefix cut (fractions 0,0.05,…,0.5) whose suffix is
/// Geweke-stationary; else the "drop first 10%" fallback.  The `f += 0.05` float loop matches JS accumulation.
pub fn auto_burn_in(samples: &[f64]) -> usize {
    let n = samples.len();
    let mut f = 0.0f64;
    while f <= 0.5 + 1e-9 {
        let cut = (n as f64 * f).floor() as usize;
        if geweke(&samples[cut..]).1 {
            return cut;
        }
        f += 0.05;
    }
    (n as f64 * 0.1).floor() as usize
}

// ============================================================================
// §I1-runner R5b — the STRUCTURE-trace ESS metrics (ports of ts/diagnostics.ts alignmentTraceESS /
// topologyTraceESS / distinctTopologyCount / distinctAlignmentCount / mixedTraceESS), over per-history
// HistSigs (precomputed — VALUE-IDENTICAL to the raw-history alignmentDistance/rfDistance path, the §X4
// windowed_structure_ess guarantee).  `aln_dist` matches `alignmentDistance` (Jaccard), `topo_dist` matches
// `rfDistance` (split symmetric-difference count).
// ============================================================================

/// `alignmentTraceESS` (ts/diagnostics.ts:749) — distanceTraceESS over the Jaccard aligned-pair distance.
pub fn alignment_trace_ess(sigs: &[HistSig], max_lag: usize) -> f64 {
    distance_trace_ess(sigs, |a, b| aln_dist(&a.aln, &b.aln), max_lag)
}
/// `topologyTraceESS` (ts/diagnostics.ts:763) — distanceTraceESS over the RF split-symdiff distance.
pub fn topology_trace_ess(sigs: &[HistSig], max_lag: usize) -> f64 {
    distance_trace_ess(sigs, |a, b| topo_dist(&a.topo, &b.topo), max_lag)
}
/// `distinctTopologyCount` (ts/diagnostics.ts:769) — distinct split-sets.
pub fn distinct_topology_count_sigs(sigs: &[HistSig]) -> usize {
    distinct_count(sigs.iter().map(|s| &s.topo))
}
/// `distinctAlignmentCount` (ts/diagnostics.ts:803) — distinct aligned-pair-sets.
pub fn distinct_alignment_count_sigs(sigs: &[HistSig]) -> usize {
    distinct_count(sigs.iter().map(|s| &s.aln))
}
/// `mixedTraceESS` (ts/diagnostics.ts:893): `<8 ⇒ len`; else `min` over the present-AND-varying parts
/// (alignment iff distinctAln>1, topology iff distinctTopo>1); empty ⇒ NaN.  `Math.min` order-independent
/// for the finite distanceTraceESS parts ⇒ the fold is value-identical.
pub fn mixed_trace_ess(sigs: &[HistSig], max_lag: usize) -> f64 {
    if sigs.len() < 8 {
        return sigs.len() as f64;
    }
    let mut parts: Vec<f64> = Vec::new();
    if distinct_alignment_count_sigs(sigs) > 1 {
        parts.push(alignment_trace_ess(sigs, max_lag));
    }
    if distinct_topology_count_sigs(sigs) > 1 {
        parts.push(topology_trace_ess(sigs, max_lag));
    }
    if parts.is_empty() {
        f64::NAN
    } else {
        parts.iter().copied().fold(f64::INFINITY, f64::min)
    }
}

/// `traceStopESS` (ts/diagnostics.ts:938-968) — the FULL path.  `logl` = the thinned logL series; `sigs` =
/// the parallel per-thinned-sample HistSigs (EMPTY when records aren't kept, mirroring TS `recordSampled ?
/// sampledHistories : undefined` ⇒ histPost = []).  `metric` ∈ {logL, alignment, topology, mixed};
/// `also_compute_alignment` = TS `!!config.onDiagnostic` (forces essAlignment for the display snapshot even
/// when the stop tracks logL/topology).  Returns `(essLL, rHatLL, essAlignment, essTopology, essTarget,
/// burnIn, postBurnIn)`.  cut = min(autoBurnIn(logL), max(0, len−8)); the structure metrics are over
/// `sigs[cut..]` iff `sigs` is parallel to `logl` (records kept) AND postBurnIn ≥ 8.
pub fn trace_stop_ess(logl: &[f64], sigs: &[HistSig], metric: &str, also_compute_alignment: bool, max_lag: usize)
    -> (f64, f64, f64, f64, f64, usize, usize) {
    let burn = auto_burn_in(logl);
    let cut = burn.min(logl.len().saturating_sub(8));
    let post = &logl[cut..];
    let ess_ll = if post.len() >= 8 { lugsail_ess(&[post], None) } else { 0.0 };
    let r_hat_ll = if post.len() >= 8 { vats_knudson_r_hat(&[post], None) } else { f64::NAN };
    // histPost = sigs[cut..] iff sigs parallel to logl (records kept); else [] (TS `undefined` path).
    let hist_post: &[HistSig] = if sigs.len() == logl.len() { &sigs[cut..] } else { &[] };
    let enough = hist_post.len() >= 8;
    let need_aln = metric == "alignment" || metric == "mixed" || also_compute_alignment;
    let need_topo = metric == "topology" || metric == "mixed";
    let ess_alignment = if need_aln && enough { alignment_trace_ess(hist_post, max_lag) } else { f64::NAN };
    let ess_topology = if need_topo && enough { topology_trace_ess(hist_post, max_lag) } else { f64::NAN };
    let ess_target = match metric {
        "alignment" => ess_alignment,
        "topology" => {
            if enough && distinct_topology_count_sigs(hist_post) <= 1 {
                f64::NAN // frozen single-topology ⇒ the artifact N must NOT satisfy the target
            } else {
                ess_topology
            }
        }
        "mixed" => {
            if enough {
                mixed_trace_ess(hist_post, max_lag)
            } else {
                f64::NAN
            }
        }
        _ => ess_ll, // 'logL'
    };
    (ess_ll, r_hat_ll, ess_alignment, ess_topology, ess_target, cut, post.len())
}

/// The logL-metric `traceStopESS` convenience (R5a-1 value export): essTarget = essLL.  Delegates to
/// `trace_stop_ess` with no sigs ⇒ the structure metrics are NaN.  Returns `(essLL, rHatLL, burnIn, postBurnIn)`.
pub fn trace_stop_ess_logl(logl: &[f64]) -> (f64, f64, usize, usize) {
    let (ess_ll, r_hat_ll, _, _, _, burn_in, post_burn_in) = trace_stop_ess(logl, &[], "logL", false, 200);
    (ess_ll, r_hat_ll, burn_in, post_burn_in)
}

/// `mixedAdaptScores` (ts/mcmc-runner.ts:1074-1092): `sumA/sumT` summed in `active` (= index) order;
/// `invA = 1/max(alignESS,1)`, `invT = 1/max(topoESS,1)` (`alignESS=+∞ ⇒ invA = 1/∞ = 0`); per-move
/// `out = (aShare·invA + tShare·invT)·prop`, `aShare = sumA>0 ? align[i]/sumA : 0`.  `align_esjd`/`topo_esjd`/
/// `prop` are parallel to the engine's `active` vector (the mwActive order), so index order == TS active order.
pub fn mixed_adapt_scores(align_esjd: &[f64], topo_esjd: &[f64], prop: &[f64], align_ess: f64, topo_ess: f64) -> Vec<f64> {
    let n = align_esjd.len();
    let mut sum_a = 0.0f64;
    let mut sum_t = 0.0f64;
    for i in 0..n {
        sum_a += align_esjd[i];
        sum_t += topo_esjd[i];
    }
    let inv_a = 1.0 / align_ess.max(1.0);
    let inv_t = 1.0 / topo_ess.max(1.0);
    (0..n)
        .map(|i| {
            let a_share = if sum_a > 0.0 { align_esjd[i] / sum_a } else { 0.0 };
            let t_share = if sum_t > 0.0 { topo_esjd[i] / sum_t } else { 0.0 };
            (a_share * inv_a + t_share * inv_t) * prop[i]
        })
        .collect()
}
