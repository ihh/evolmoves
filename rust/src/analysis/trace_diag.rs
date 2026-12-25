//! §X4b trace-diagnostics for the `adaptMoveWeights` MIXED objective — ports of the pure parts of
//! `ts/diagnostics.ts` (`distanceTraceESS`, the set distances, `windowedStructureESS`) + the
//! `ts/mcmc-runner.ts` `mixedAdaptScores` combiner.  EVERYTHING here is pure f64/integer arithmetic +
//! `floor`/`min`/`max` + IEEE `Inf` semantics (`1/Inf = 0`) — there are NO transcendentals, so JS and Rust
//! agree bit-for-bit with no `DetMath` seam.  The ONLY bit-identity obligations are the ACCUMULATION ORDERS
//! (ascending-index / ascending-lag / the Geyer k-pair loop) — flagged inline.  The engine (engine/)
//! supplies the per-history signatures (`HistSig`), computed from `build_msa` + leaf-id bipartitions; the
//! downstream only reads set membership / cardinalities, so the integer/string key format is
//! equivalence-invariant to the TS name-keyed sets.

use crate::numerics::detm::DetMath;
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
pub(crate) fn lugsail_batch_means_variance(chains: &[&[f64]], batch_size: Option<usize>) -> f64 {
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
pub(crate) fn geweke(samples: &[f64]) -> (f64, bool) {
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

/// The `HistSig` of a THINNED RECORD, for a consumer that holds `HistoryRecord`s rather than a live
/// `History` — the `--replica` cold-rung ESS stop, whose trace is assembled from per-block
/// `MoveChainOut.sampled_histories` (`run_mcmc_native` builds its own sigs inline from `s.history`,
/// which a block-structured driver has no access to after the block returns).
///
/// ⛔ It exists so there is ONE derivation of a record's signature.  This was a `#[cfg(test)]` helper
/// (`hist_sig_of`) until the replica ESS stop needed it from the `[[bin]]` crate, where `pub(crate)
/// history_signature` is unreachable; the test helper now delegates here rather than keeping a second
/// copy, because a signature computed two ways is exactly the drift this estate keeps paying for.
pub fn history_record_signature(r: &crate::engine::HistoryRecord) -> HistSig {
    crate::engine::history_signature(&crate::engine::History::from_data(&r.to_history_data()))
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

/// One state's log visit-ratio against the reference state, with its own simultaneous interval.
#[derive(Debug, Clone)]
pub(crate) struct VisitRatioRow {
    pub(crate) key: String,
    pub(crate) visits: usize,
    pub(crate) log_err: f64,
    pub(crate) se: f64,
    pub(crate) ci_lo: f64,
    pub(crate) ci_hi: f64,
}

/// ★★ **The stationary VISIT-RATIO check** — port of `ts/__tests__/__test_helpers__/visit-ratio.ts
/// `visitRatioIntervals`.
///
/// A complement to pairwise flux balance, not a duplicate of it: flux balance asks whether
/// `N(i→j) ≈ N(j→i)` for ADJACENT states, this asks whether the stationary OCCUPANCY ratio
/// `n_s/n_ref` matches the target ratio `π_s/π_ref` for states that need not be adjacent at all.
/// A sampler can be locally balanced on every edge it takes and still occupy the space wrongly if
/// it cannot reach part of it; this is the statistic that notices.
///
/// ⛔ **Pilot-select, then estimate on HELD-OUT data.** The 20 states are chosen from the first
/// tenth of the trajectory and scored on the remaining nine tenths, so the selection cannot bias
/// the comparison — picking the most-visited states and then testing their visit counts on the
/// SAME data is a selection effect, not a measurement.
///
/// ⚠ **Each ratio carries its OWN autocorrelation.** The interval's SE is the lugsail batch-means
/// variance of that ratio's delta-method influence function `I_s/p_s − I_ref/p_ref` (which
/// includes the covariance with the shared reference), NOT one chain-wide autocorrelation time
/// reused across unrelated ratios.  `z = 3.0233…` is `Φ⁻¹(1 − 0.05/(2·20))`: a Bonferroni
/// simultaneous level over the 20 pre-declared comparisons, which does not require the ratios to
/// be independent.
///
/// ⚠ These are asymptotic Monte-Carlo uncertainty intervals, as the reference's own header says —
/// evidence about detailed balance, never a proof of it.
pub(crate) fn visit_ratio_intervals(
    trajectory: &[String],
    log_pi: &std::collections::HashMap<String, f64>,
) -> Result<Vec<VisitRatioRow>, String> {
    use std::collections::HashMap;
    let pilot_n = trajectory.len() / 10;
    fn count(keys: &[String]) -> HashMap<&str, usize> {
        let mut out: HashMap<&str, usize> = HashMap::new();
        for k in keys {
            *out.entry(k.as_str()).or_insert(0) += 1;
        }
        out
    }

    // ⛔ DETERMINISTIC ORDER, and it is a faithfulness point rather than tidiness: the reference
    //    sorts by count alone and lets the JS Map's insertion order break ties, which Rust's
    //    `HashMap` cannot reproduce and must not pretend to.  Ties are broken by the KEY, so the
    //    selected set is a function of the trajectory and nothing else.
    //    ([[canonical-enumeration-ledger-reproducibility]].)
    let pilot = count(&trajectory[..pilot_n]);
    let mut selected: Vec<(&str, usize)> = pilot.into_iter().filter(|&(_, n)| n >= 30).collect();
    selected.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(b.0)));
    selected.truncate(20);

    let ref_key = match selected.first() {
        Some(&(k, _)) => k.to_string(),
        None => return Err("no pilot state reached 30 visits — the chain is too dispersed or too short".into()),
    };
    let held_out = &trajectory[pilot_n..];
    let visits = count(held_out);
    let n_total = held_out.len() as f64;
    let ref_n = *visits.get(ref_key.as_str()).unwrap_or(&0);
    if ref_n < 30 {
        return Err(format!("the reference state has only {ref_n} held-out visits"));
    }

    const Z: f64 = 3.023341439739154;
    let p_ref = ref_n as f64 / n_total;
    let mut rows = Vec::new();
    for &(key, _) in selected.iter().skip(1) {
        let n = *visits.get(key).unwrap_or(&0);
        if n < 30 {
            return Err(format!("pilot-selected state has only {n} held-out visits"));
        }
        let p = n as f64 / n_total;
        let influence: Vec<f64> = held_out
            .iter()
            .map(|k| {
                (if k == key { 1.0 / p } else { 0.0 }) - (if k.as_str() == ref_key { 1.0 / p_ref } else { 0.0 })
            })
            .collect();
        let se = (lugsail_batch_means_variance(&[&influence], None) / n_total).sqrt();
        let (lp, lp_ref) = match (log_pi.get(key), log_pi.get(ref_key.as_str())) {
            (Some(a), Some(b)) => (*a, *b),
            _ => return Err(format!("no recorded log-target for state {key}")),
        };
        // ⚠ `dln`, not a bare `f64::ln` — this module's header notes that its other arithmetic is
        //   `+`/`*`/`sqrt` and so needs no seam, but a LOG does: the det-math gate exists so a
        //   native and a wasm run cannot disagree here, and it caught this on the first clippy run.
        let log_err = (n as f64 / ref_n as f64).dln() - (lp - lp_ref);
        if !se.is_finite() || se <= 0.0 || !log_err.is_finite() {
            return Err("invalid visit-ratio uncertainty estimate".into());
        }
        rows.push(VisitRatioRow {
            key: key.to_string(),
            visits: n,
            log_err,
            se,
            ci_lo: log_err - Z * se,
            ci_hi: log_err + Z * se,
        });
    }
    if rows.len() < 2 {
        return Err(format!("only {} non-reference states — the gate cannot test a ratio", rows.len()));
    }
    Ok(rows)
}

/// ★★ **W5-33 — `_stat_alignsubtree_db_visit_ratio`: AlignSubtree's stationary OCCUPANCY under a
/// finite envelope, by simultaneous log-ratio intervals.**
///
/// The reference suite names this the guard for the fix that made AlignSubtree's split-align pass
/// the peel-time `φ_ln`.  ⛔ It is NOT a pairwise flux cell and must not be filed as one — see
/// [`visit_ratio_intervals`] for the difference, and note the fixture is deliberately BIMODAL so
/// the chain has two basins to apportion mass between.
///
/// # ★★ MEASURED: the ENTIRE flux-balance family is BLIND to a mis-specified target
///
/// This is the demonstration that the cell is not a duplicate of the 16 flux cells.  Tempering the
/// `alignSubtree` accept to `π^1.08` leaves the chain **perfectly reversible** — it still satisfies
/// detailed balance exactly, just with respect to the WRONG distribution — so every pairwise
/// `N(i→j) ≈ N(j→i)` check still holds.  ✔ MEASURED under exactly that perturbation:
///
/// ```text
///   flux_balance_tests  — 16 passed, 0 failed        (225 s)
///   this cell           — 2 violations, worst |logErr| 0.527 against a baseline of 0.229
/// ```
///
/// ⇒ a target that is wrong by a POWER is invisible to local balance and visible only to an
/// occupancy-vs-`π` comparison.  Keep both.
///
/// ⚠ **The state key here is FINE, not W5-2's lumping.** `state_key` drops size-1 columns, so two
/// histories that differ by a singleton insertion lump together while carrying DIFFERENT target
/// densities — and this gate compares occupancy to `π`, so that lumping would be comparing a
/// pooled count against one member's density. The key is the full per-branch pair list plus every
/// node's sequence length, which determines the history exactly.
#[cfg(test)]
mod visit_ratio_tests {
    use super::*;
    use crate::engine::{run_mcmc_native, HistoryData, NativeRunConfig, PairwiseData};
    use std::collections::HashMap;

    pub(crate) const A: usize = 2;

    /// The reference's `historyKey` — sorted branch pair-lists + per-node sequence lengths.
    fn history_key(h: &crate::engine::HistoryRecord) -> String {
        let mut pw: Vec<String> = h
            .pairwise
            .iter()
            .map(|(lo, hi, pairs)| {
                let ps: Vec<String> = pairs.iter().map(|q| format!("{}-{}", q[0], q[1])).collect();
                format!("{lo}_{hi}:{}", ps.join(";"))
            })
            .collect();
        pw.sort();
        let mut lens: Vec<(u32, usize)> = h.seq_len.clone();
        lens.sort();
        let lens: Vec<String> = lens.iter().map(|(n, l)| format!("{n}={l}")).collect();
        format!("PW={}||LENS={}", pw.join("|"), lens.join(","))
    }

    /// `((A,B)P,C)R` on a binary alphabet, started at the canonical (highest-π) alignment.
    pub(crate) fn data() -> HistoryData {
        // A = 0101, B = 01--, C = 01--  ⇒ B and C carry 2 residues, A carries 4.
        let full: Vec<[usize; 2]> = vec![[0, 0], [1, 1]];
        HistoryData {
            edges: vec![[0, 3], [1, 3], [2, 4], [3, 4]],
            branch_length: vec![(0, 3, 0.25), (1, 3, 0.55), (2, 4, 0.80), (3, 4, 0.12)],
            seq_len: vec![(0, 4), (1, 2), (2, 2), (3, 4), (4, 4)],
            seqs: vec![(0, vec![0, 1, 0, 1]), (1, vec![0, 1]), (2, vec![0, 1])],
            pairwise: vec![
                PairwiseData { lo: 0, hi: 3, pairs: (0..4).map(|i| [i, i]).collect() },
                PairwiseData { lo: 1, hi: 3, pairs: full.clone() },
                PairwiseData { lo: 2, hi: 4, pairs: full },
                PairwiseData { lo: 3, hi: 4, pairs: (0..4).map(|i| [i, i]).collect() },
            ],
        }
    }

    #[test]
    #[ignore = "stat-tier: a heavy statistical/DB cell — see `test_tiers`"]
    fn align_subtree_occupancy_matches_the_target_ratios() {
        // ⚠ The reference's OWN parameters, read off the committed oracle fixture
        //   `experiments/oracle/fixtures/cases/marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_0101v01v01.json`
        //   — λ 0.08, μ 0.11, r 0.37, and the tree `((A:0.25,B:0.55)P:0.12,C:0.8)R`.  ⛔ Inventing
        //   my own first made the chain MUCH more dispersed (172 distinct states, only 13 states
        //   clearing the pilot threshold), because a flatter posterior spreads the occupancy: the
        //   gate then measures the fixture rather than the sampler.
        let (lambda, mu, r_frag) = (0.08f64, 0.11f64, 0.37f64);
        let mut q = vec![0.0f64; A * A];
        for i in 0..A {
            for j in 0..A {
                // ⛔ Off-diagonal `1/k`, matching the reference's `Q.setRate(i, j, 1/k)` +
                //   `setNegativeDiagonal()`.  My first version used 1.0, a clock TWICE as fast,
                //   which is most of why that chain was dispersed.
                q[i * A + j] = if i == j { -(1.0 / A as f64) } else { 1.0 / A as f64 };
            }
        }
        let pi = vec![0.5f64; A];

        let mut c = NativeRunConfig { ..Default::default() };
        c.lambda = lambda;
        c.mu = mu;
        c.r = r_frag;
        c.seed = 20_270_601;
        c.n = 200_000;
        c.thinning = 1;
        c.burn_in = 2_000;
        c.scale_bound = 0.1;
        c.max_internal_seq_len_ratio = 2.0;
        // ⚠ A FINITE envelope (50) on purpose — the reference runs this gate banded, so the cell is
        //   also asking whether the band restricts the support SYMMETRICALLY.
        c.band_width = 50.0;
        c.max_seq_length = f64::INFINITY;
        c.max_branch_length = f64::INFINITY;
        c.slide_reach = f64::INFINITY;
        c.bmtr_reach = f64::INFINITY;
        c.beta_power = 1.0;
        c.temperature_sub = 1.0;
        c.temperature_indel = 1.0;
        c.subtree_expansion_prob = 0.5;
        c.reattach_attach_beta = 0.1;
        c.w_align_subtree = 1.0;
        c.record_trace = true;

        let out = run_mcmc_native(&data(), &q, &pi, c);
        assert!(!out.sampled_histories.is_empty(), "the chain recorded no histories");

        // The trajectory of FINE keys, with each distinct state's target density memoised.
        let table = crate::engine::ObsTable::default();
        let mut log_pi: HashMap<String, f64> = HashMap::new();
        let mut traj: Vec<String> = Vec::with_capacity(out.sampled_histories.len());
        for rec in &out.sampled_histories {
            let k = history_key(rec);
            if !log_pi.contains_key(&k) {
                let h = crate::engine::History::from_data(&rec_to_data(rec));
                let v = crate::engine::engine_likelihood(
                    &h,
                    &crate::engine::SubFactor::Folded {
                        q: &q,
                        pi: &pi,
                        mix: crate::engine::MixtureCfg::trivial(),
                    },
                    &crate::engine::IndelFactor::Rates { lambda, mu, r: r_frag, temp_indel: 1.0 },
                    &table,
                    None,
                );
                log_pi.insert(k.clone(), v);
            }
            traj.push(k);
        }

        let distinct = log_pi.len();
        // ⛔ NON-VACUITY: the gate needs MORE than the 20 states it selects, or "the top 20 match"
        //    is a statement about essentially the whole visited space and the bimodality the
        //    fixture exists for was never explored.
        assert!(
            distinct > 20,
            "the chain visited only {distinct} distinct states — it did not explore the fixture"
        );

        let rows = visit_ratio_intervals(&traj, &log_pi).expect("visit-ratio gate could not run");
        let violations: Vec<&VisitRatioRow> =
            rows.iter().filter(|r| r.ci_lo > 0.0 || r.ci_hi < 0.0).collect();
        let worst = rows.iter().map(|r| r.log_err.abs()).fold(0.0f64, f64::max);
        println!(
            "visit-ratio: {} rows over {distinct} distinct states, worst |logErr| = {worst:.4}, {} violation(s)",
            rows.len(), violations.len()
        );
        for v in &violations {
            println!(
                "  VIOLATION visits={} logErr={:.4} CI=[{:.4}, {:.4}] key={}",
                v.visits, v.log_err, v.ci_lo, v.ci_hi, &v.key[..v.key.len().min(70)]
            );
        }
        assert_eq!(rows.len(), 19, "the gate must score 19 non-reference states");
        assert!(
            violations.is_empty(),
            "{} state(s) have a visit ratio whose simultaneous CI excludes 0 — the sampled \
             occupancy does not match the target",
            violations.len()
        );
    }

    /// `HistoryRecord` → `HistoryData`.  ⚠ They are the same content in two shapes — the record
    /// carries `pairwise` as a tuple, `HistoryData` as a named struct — so the conversion is
    /// written out rather than assumed.
    /// ★★ **W5-40 — `_stat_alignsubtree_bias_quick_chain`: does AlignSubtree ESCAPE a low-density
    /// basin and apportion mass correctly between a NAMED bimodal pair?**
    ///
    /// ⚠ **This is NOT a duplicate of its neighbour above, and the difference is the whole cell.**
    /// Both run `alignSubtree` on the SAME oracle fixture, but:
    ///
    /// |                | `align_subtree_occupancy_matches_the_target_ratios` | this cell |
    /// |---|---|---|
    /// | states scored  | 20, chosen by a PILOT from what the chain happened to visit | 2, chosen BY HAND and named in advance |
    /// | start          | the canonical (highest-π) alignment | **S1, the LOW-π member** |
    /// | envelope       | banded (50) | **FULL** — the reference passes `Infinity` |
    ///
    /// ⇒ the neighbour cannot make this cell's claim: a pilot selects states the chain already
    /// visits often, so a basin the sampler under-reaches is exactly the thing it would omit.
    /// Starting INSIDE that basin and naming its two members in advance is what turns "the states
    /// I saw are apportioned right" into "this particular hard pair is apportioned right".
    ///
    /// # ⛔ THE REFERENCE SUITE ASSERTS NOTHING — every number goes to `process.stderr`
    ///
    /// So this is a `WROTE_THE_MISSING_ASSERTION` port: there is no threshold to inherit and the
    /// bound below is DERIVED here, from a measured baseline and a measured perturbation.
    ///
    /// # ⛔ `beta_power` IS NOT A PERTURBATION KNOB FOR THIS MOVE — measured
    ///
    /// The obvious way to mis-specify the target from the CONFIG is `NativeRunConfig::beta_power`,
    /// and it does nothing here: ✔ `align_subtree_move` never destructures it (`state.rs` says so in
    /// as many words — β scales `cur_ll` only on the term-op / `treeScale` / `branchSlide` path), so
    /// a `beta_power = 1.08` run is **BIT-IDENTICAL** to the baseline, seed for seed.  A perturbation
    /// of this cell has to be a SOURCE edit at the accept — `accept_draw < log_hr * τ` — which is how
    /// the design below was falsified.  Recorded because "I set a tempering field and the cell stayed
    /// green" is indistinguishable from "the cell is blind".
    ///
    /// # ⛔⛔ THE BOUND IS MEASURED PER RUN, NOT CHOSEN — and a one-seed cell could not work
    ///
    /// The reference asserts nothing, so there is no threshold to inherit and one had to be decided.
    /// ✔ MEASURED first, which is what ruled the simple designs out.  `log π(S3) − log π(S1) = 7.3585`
    /// ⇒ **π(S3)/π(S1) ≈ 1569**, so a correct chain spends ~1 visit in 1570 at S1 and `n₁` stays small
    /// however long the run.  At 2 M iterations:
    ///
    /// ```text
    ///   baseline, 5 seeds   err = −0.0145  0.2998  0.1826  −0.1947  0.0356     (sd 0.196)
    ///   accept × 1.08       err =  0.2607  0.7391  0.7873                      (mean 0.596)
    /// ```
    ///
    /// ⛔ Those two sets **OVERLAP** (baseline max 0.2998 vs perturbed min 0.2607), so NO single-seed
    /// threshold separates them — precisely the condition W5-27 records for this estate ("a single
    /// chain's error is the same order as the tolerance ⇒ pool seeds, and say so").  ⇒ three chains,
    /// POOLED counts, and the interval is the **lugsail batch-means SE of the statistic's own
    /// delta-method influence function**, estimated from the chains rather than hard-coded.
    ///
    /// ✔ That estimator is CALIBRATED, not assumed: it returns `se = 0.1152` against the 0.196/√3 =
    /// 0.113 implied by the five-seed spread measured independently — two routes to the same number.
    /// ⚠ It also shows the chain is ~6× less informative than its visit count suggests (the IID sd at
    /// `n₁ ≈ 150` is 0.082), which is exactly the inflation a hard-coded bound would have had to
    /// guess at.
    ///
    /// # ⚠ WHAT THIS CELL CAN AND CANNOT RESOLVE, stated so a green run is not misread
    ///
    /// Its purpose is the reference's named defect: a **5× over-visit** of the low-π member, i.e.
    /// `|err| = ln 5 = 1.609`, which sits ~8 pooled σ away and is caught with enormous margin.
    ///
    /// ✔ The 1.08 tempering is far subtler, and the cell was RUN under it to see:
    ///
    /// ```text
    ///   clean        n1 = 440   err = 0.1470   se = 0.1152   z*se = 0.3457   → PASS
    ///   accept×1.08  n1 = 291   err = 0.5656   se = 0.1391   z*se = 0.4172   → FAIL
    /// ```
    ///
    /// ⚠ Caught, with a margin of **1.36×** — comfortably, but not with room to spare.  ★ Note the SE
    /// rose on its own (0.1152 → 0.1391) because the perturbation starves `n₁`: a FIXED bound would
    /// have been tuned on the clean run and would not have widened here, which is the second reason
    /// the interval is measured per run rather than written down.  Anything much gentler than 1.08 is
    /// below this fixture's noise floor and this cell will NOT see it; closing that needs more chains,
    /// not a smaller number.
    /// The `z*se < ln(5)/2` assertion is what makes the first claim hold rather than be hoped for: a
    /// run too short to resolve the named defect FAILS instead of passing for an unrelated reason.
    #[test]
    #[ignore = "stat-tier: a heavy statistical/DB cell — see `test_tiers`"]
    fn align_subtree_apportions_mass_between_a_named_bimodal_pair() {
        let (lambda, mu, r_frag) = (0.08f64, 0.11f64, 0.37f64);
        let mut q = vec![0.0f64; A * A];
        for i in 0..A {
            for j in 0..A {
                q[i * A + j] = if i == j { -(1.0 / A as f64) } else { 1.0 / A as f64 };
            }
        }
        let pi = vec![0.5f64; A];

        let table = crate::engine::ObsTable::default();
        let log_pi_of = |d: &HistoryData| -> f64 {
            let h = crate::engine::History::from_data(d);
            crate::engine::engine_likelihood(
                &h,
                &crate::engine::SubFactor::Folded {
                    q: &q,
                    pi: &pi,
                    mix: crate::engine::MixtureCfg::trivial(),
                },
                &crate::engine::IndelFactor::Rates { lambda, mu, r: r_frag, temp_indel: 1.0 },
                &table,
                None,
            )
        };

        let (s1, s3) = (bimodal_s1(), bimodal_s3());
        let (lp1, lp3) = (log_pi_of(&s1), log_pi_of(&s3));
        let log_ratio = lp3 - lp1;

        // ★ THE TRANSCRIPTION PROOF, frozen while the reference still exists.  ✔ MEASURED against
        //   `makeTKFLogLikelihood` on the reference's own `parseTreeAndMSA` of the two MSAs:
        //   logπ(S3) = −15.604154376543747, logπ(S1) = −22.9626530634625.  Freezing the DIFFERENCE
        //   rather than the two absolutes is deliberate — the difference is what the gate uses, and
        //   it is the quantity a mis-transcribed pair list would move.
        assert!(
            (log_ratio - 7.358_498_686_918_754).abs() < 1e-9,
            "the hand-built S1/S3 pair does not reproduce the reference's target ratio: got \
             {log_ratio}, expected 7.358498686918754 — the pairwise transcription is wrong"
        );

        let key1 = history_key_of_data(&s1);
        let key3 = history_key_of_data(&s3);
        assert_ne!(key1, key3, "S1 and S3 must be distinct states");

        // ★ THREE INDEPENDENT SEEDS, POOLED — and the reason is MEASURED, not inherited.
        //   ✔ Single-chain baseline over five seeds: err = −0.0145 / 0.2998 / 0.1826 / −0.1947 /
        //   0.0356 (sd 0.196).  ✔ The same chains with the accept TEMPERED at the source
        //   (`accept_draw < log_hr * 1.08`): 0.2607 / 0.7391 / 0.7873.  Those two sets OVERLAP, so
        //   no single-seed threshold separates them — exactly the condition W5-27 records
        //   ("a single chain's error is the same order as the tolerance ⇒ pool").  Pooling three
        //   chains divides the spread by √3 and separates them cleanly.
        const SEEDS: [u32; 3] = [20_260_929, 7, 11]; // the reference's own seed, then two more
        const N: usize = 2_000_000;
        const BURN_IN: usize = 50_000;

        let mut influences: Vec<Vec<f64>> = Vec::new();
        let (mut tot1, mut tot3, mut tot_other, mut tot_acc, mut tot_prop) = (0usize, 0usize, 0usize, 0u32, 0u32);
        for seed in SEEDS {
            let mut c = NativeRunConfig { ..Default::default() };
            c.lambda = lambda;
            c.mu = mu;
            c.r = r_frag;
            c.seed = seed;
            c.n = N;
            c.thinning = 1;
            // ⚠ A BURN-IN, which the reference does NOT have — and here it is not a nicety.  The run
            //   starts AT S1, so without one the opening visits are counted into `n₁`; against a true
            //   `n₁` of ~170 that is a large relative contribution, and it biases the ratio toward
            //   "the chain over-visits S1", which is precisely the defect under test.
            c.burn_in = BURN_IN;
            c.scale_bound = 0.1;
            c.max_internal_seq_len_ratio = 2.0;
            // ⛔ FULL envelope: the reference passes `Infinity` to `AlignSubtree`.  (The neighbouring
            //   cell runs banded on purpose; the two differ in this as well.)
            c.band_width = f64::INFINITY;
            c.max_seq_length = f64::INFINITY;
            c.max_branch_length = f64::INFINITY;
            c.slide_reach = f64::INFINITY;
            c.bmtr_reach = f64::INFINITY;
            c.beta_power = 1.0;
            c.temperature_sub = 1.0;
            c.temperature_indel = 1.0;
            c.subtree_expansion_prob = 0.5;
            c.reattach_attach_beta = 0.1;
            c.w_align_subtree = 1.0;
            c.record_trace = true;

            let out = run_mcmc_native(&s1, &q, &pi, c);
            assert!(!out.sampled_histories.is_empty(), "seed {seed}: the chain recorded no histories");

            let (mut n1, mut n3, mut other) = (0usize, 0usize, 0usize);
            let mut indic: Vec<f64> = Vec::with_capacity(out.sampled_histories.len());
            for rec in &out.sampled_histories {
                let k = history_key(rec);
                if k == key1 {
                    n1 += 1;
                    indic.push(-1.0);
                } else if k == key3 {
                    n3 += 1;
                    indic.push(1.0);
                } else {
                    other += 1;
                    indic.push(0.0);
                }
            }
            // ⚠ `per_iter_accepted` is populated only under `record_per_iter`, so reading it here
            //   would have made the accept floor silently VACUOUS-AND-FAILING (✔ it reported 0 on a
            //   chain that plainly moved through 1.68 M other states).  The SUMMARY is always built.
            let [a, p] = out.acceptance.builtin.get("alignSubtree").copied().unwrap_or([0, 0]);
            println!(
                "  seed {seed}: n1={n1} n3={n3} other={other} alignSubtree={a}/{p} err={:.4}",
                (n3 as f64 / n1.max(1) as f64).ln() - log_ratio
            );
            // The delta-method influence function for log(n₃/n₁), the same construction the
            // neighbouring `visit_ratio_intervals` uses: `1[s=3]/p₃ − 1[s=1]/p₁`, which carries the
            // covariance between the two counts rather than treating them as independent.
            let (p1, p3) = (n1 as f64 / indic.len() as f64, n3 as f64 / indic.len() as f64);
            assert!(p1 > 0.0 && p3 > 0.0, "seed {seed}: one member of the pair was never visited");
            influences.push(
                indic.iter().map(|&v| if v > 0.0 { 1.0 / p3 } else if v < 0.0 { -1.0 / p1 } else { 0.0 }).collect(),
            );
            tot1 += n1;
            tot3 += n3;
            tot_other += other;
            tot_acc += a;
            tot_prop += p;
        }

        let n_per = influences[0].len() as f64;
        let refs: Vec<&[f64]> = influences.iter().map(|v| v.as_slice()).collect();
        // ⛔ THE BOUND IS MEASURED, NOT CHOSEN.  The lugsail batch-means variance over the three
        //    chains estimates this statistic's OWN autocorrelation from the data, so the cell adapts
        //    to whatever mixing the run has instead of inheriting the 2.4× inflation factor I
        //    happened to measure (✔ the IID sd at n₁≈150 is 0.082; the observed single-chain sd is
        //    0.196, i.e. the chain is ~6× less informative than its visit count suggests).
        let se = (lugsail_batch_means_variance(&refs, None) / (n_per * SEEDS.len() as f64)).sqrt();
        let emp = (tot3 as f64 / tot1.max(1) as f64).ln();
        let err = emp - log_ratio;
        // A ~0.25 % two-sided level, this estate's convention for a gate that runs unattended: a 5 %
        // false-alarm rate makes a statistical cell flaky, and the first response to a flaky gate is
        // to weaken it.
        const Z: f64 = 3.0;
        println!(
            "bimodal pair POOLED: n1={tot1} n3={tot3} other={tot_other} alignSubtree={tot_acc}/{tot_prop} \
             log(emp)={emp:.4} log(target)={log_ratio:.4} err={err:.4} se={se:.4} z*se={:.4}",
            Z * se
        );

        // ⛔ NON-VACUITY, three ways, each excluding a different way to be green and wrong.
        assert!(
            tot_acc > 0 && tot_prop > 0,
            "alignSubtree proposed {tot_prop} and accepted {tot_acc} — there is no sampler here to test"
        );
        assert!(
            tot_other > 0,
            "the chain never left the named pair; this cell claims the ratio holds WITHIN a larger \
             visited space, which is a different (and weaker) claim if the space is two states"
        );
        assert!(
            tot1 >= 150 && tot3 >= 150,
            "visits are too few to carry a ratio (n1={tot1}, n3={tot3}); with a target ratio of ~1569 \
             the binding count is n1, so lengthen the run rather than loosening the bound"
        );

        // ★★ THE POWER REQUIREMENT, DERIVED FROM THE DEFECT THIS CELL GUARDS rather than chosen.
        //    The reference suite exists for a measured **5× over-visit** of the low-π member, i.e.
        //    |err| = ln 5 = 1.609.  A run whose own uncertainty is a sizeable fraction of that
        //    cannot resolve it, and would pass for a reason that has nothing to do with the sampler.
        //    ⇒ demand at least a factor-of-two margin, and FAIL (not skip) when the run is too short.
        let defect = 5.0f64.ln();
        assert!(
            Z * se < defect / 2.0,
            "this run cannot resolve the defect the cell guards: z*se = {:.4} is not comfortably \
             below ln(5) = {defect:.4}. Lengthen the chains or add a seed — do NOT raise the bound, \
             which is measured from the data and is the thing reporting the problem.",
            Z * se
        );

        assert!(
            err.abs() < Z * se,
            "the sampled occupancy of the bimodal pair does not match the target: \
             |log(n3/n1) − log(pi3/pi1)| = {:.4} exceeds its own measured {Z}-sigma interval {:.4} \
             (n1={tot1}, n3={tot3}); a POSITIVE err over-visits S3, a NEGATIVE err over-visits S1 — \
             the historical defect this cell guards was the latter",
            err.abs(),
            Z * se
        );
    }

    /// `historyKey` over a `HistoryData` (the records carry the same content in a different shape).
    fn history_key_of_data(d: &HistoryData) -> String {
        let mut pw: Vec<String> = d
            .pairwise
            .iter()
            .map(|p| {
                let ps: Vec<String> = p.pairs.iter().map(|q| format!("{}-{}", q[0], q[1])).collect();
                format!("{}_{}:{}", p.lo, p.hi, ps.join(";"))
            })
            .collect();
        pw.sort();
        let mut lens: Vec<(u32, usize)> = d.seq_len.clone();
        lens.sort();
        let lens: Vec<String> = lens.iter().map(|(n, l)| format!("{n}={l}")).collect();
        format!("PW={}||LENS={}", pw.join("|"), lens.join(","))
    }

    // ── The two hand-written states, transcribed from the reference's MSAs.  Node ids follow the
    //    reference's own Newick TOKEN STREAM for `((A,B)P,C)R` — A=0, B=1, P=2, C=3, R=4 — NOT
    //    letter order, because the ids drive the canonical enumeration every rng-indexed branch
    //    pick reads.  ⚠ Note this differs from the neighbouring cell's hand-built `data()`, which
    //    numbers C=2/P=3; each is internally consistent, and mixing them silently re-roots.
    //
    //    S3 (the HIGH-π member):      A 0101   B --01   C 01--   P ****   R ****
    //    S1 (the LOW-π member):       A 01--01 B ----01 C --01-- P ----** R --****
    fn bimodal_frame(
        len_p: usize,
        a_p: Vec<[usize; 2]>,
        b_p: Vec<[usize; 2]>,
        c_r: Vec<[usize; 2]>,
        p_r: Vec<[usize; 2]>,
    ) -> HistoryData {
        HistoryData {
            edges: vec![[0, 2], [1, 2], [3, 4], [2, 4]],
            branch_length: vec![(0, 2, 0.25), (1, 2, 0.55), (3, 4, 0.80), (2, 4, 0.12)],
            seq_len: vec![(0, 4), (1, 2), (2, len_p), (3, 2), (4, 4)],
            seqs: vec![(0, vec![0, 1, 0, 1]), (1, vec![0, 1]), (3, vec![0, 1])],
            pairwise: vec![
                PairwiseData { lo: 0, hi: 2, pairs: a_p },
                PairwiseData { lo: 1, hi: 2, pairs: b_p },
                PairwiseData { lo: 3, hi: 4, pairs: c_r },
                PairwiseData { lo: 2, hi: 4, pairs: p_r },
            ],
        }
    }

    fn bimodal_s3() -> HistoryData {
        bimodal_frame(
            4,
            vec![[0, 0], [1, 1], [2, 2], [3, 3]],
            vec![[0, 2], [1, 3]],
            vec![[0, 0], [1, 1]],
            vec![[0, 0], [1, 1], [2, 2], [3, 3]],
        )
    }

    fn bimodal_s1() -> HistoryData {
        bimodal_frame(
            2,
            vec![[2, 0], [3, 1]],
            vec![[0, 0], [1, 1]],
            vec![[0, 0], [1, 1]],
            vec![[0, 2], [1, 3]],
        )
    }

    fn rec_to_data(r: &crate::engine::HistoryRecord) -> HistoryData {
        HistoryData {
            edges: r.edges.clone(),
            branch_length: r.branch_length.clone(),
            seq_len: r.seq_len.clone(),
            seqs: r.seqs.clone(),
            pairwise: r
                .pairwise
                .iter()
                .map(|(lo, hi, pairs)| PairwiseData { lo: *lo, hi: *hi, pairs: pairs.clone() })
                .collect(),
        }
    }
}

/// The CLASSICAL Gelman-Rubin `R̂` — `√( ((n−1)/n)·W + B/n ) / √W )` over `m` chains of length `n`.
///
/// ⚠ **This module had NO classical `R̂` until W5-39**, only the Vats-Knudson lugsail form
/// [`vats_knudson_r_hat`].  The two are not interchangeable and the reference suite asserts BOTH:
/// the lugsail version replaces the between/within ratio with a batch-means estimate of the
/// asymptotic variance, so it sees serial correlation a classical `R̂` is blind to — and
/// conversely a classical `R̂` reacts to BETWEEN-chain separation that a single long chain's batch
/// means cannot express.  A gate that checked only one would be satisfied by the other's blind
/// spot.
pub(crate) fn r_hat(chains: &[&[f64]]) -> f64 {
    let m = chains.len();
    if m < 2 {
        return f64::NAN;
    }
    let n = chains.iter().map(|c| c.len()).min().unwrap();
    if n < 4 {
        return f64::NAN;
    }
    let means: Vec<f64> = chains.iter().map(|c| c[..n].iter().sum::<f64>() / n as f64).collect();
    let grand = means.iter().sum::<f64>() / m as f64;
    // B/n — the between-chain variance of the means (the usual `B` is n× this).
    let b_over_n = means.iter().map(|x| (x - grand) * (x - grand)).sum::<f64>() / (m as f64 - 1.0);
    let w = chains
        .iter()
        .zip(&means)
        .map(|(c, mu)| c[..n].iter().map(|x| (x - mu) * (x - mu)).sum::<f64>() / (n as f64 - 1.0))
        .sum::<f64>()
        / m as f64;
    if !(w > 0.0) {
        // Every chain is constant: identical constants ⇒ converged, different ⇒ maximally not.
        return if b_over_n > 0.0 { f64::INFINITY } else { 1.0 };
    }
    let v = (n as f64 - 1.0) / n as f64 * w + b_over_n;
    (v / w).max(0.0).sqrt()
}

/// A SCALAR effective sample size by Geyer's initial-positive-sequence rule — the `essGeyer` the
/// reference's `convergenceReport` sums.
///
/// ⚠ Also absent from this module until W5-39; [`distance_trace_ess`] carried the only Geyer loop
/// and it is distance-based, so it cannot be pointed at a scalar series like `logL`.
pub(crate) fn effective_sample_size(samples: &[f64]) -> f64 {
    let n = samples.len();
    if n < 8 {
        return n as f64;
    }
    let mean = samples.iter().sum::<f64>() / n as f64;
    let var = samples.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / n as f64;
    if !(var > 0.0) {
        return 1.0; // a constant series carries one sample's worth of information
    }
    let max_lag = (n / 2).min(1000);
    let mut sum_rho = 0.0f64;
    let mut t = 1usize;
    while t < max_lag {
        // Geyer pairs successive lags and stops at the first NON-POSITIVE pair sum — the
        // initial-positive-sequence rule, which is what makes the estimate conservative rather
        // than letting noisy high-lag terms accumulate.
        let rho = |k: usize| -> f64 {
            if k >= n {
                return 0.0;
            }
            (0..n - k).map(|i| (samples[i] - mean) * (samples[i + k] - mean)).sum::<f64>()
                / (n as f64 * var)
        };
        let pair = rho(t) + rho(t + 1);
        if pair <= 0.0 {
            break;
        }
        sum_rho += pair;
        t += 2;
    }
    (n as f64 / (1.0 + 2.0 * sum_rho)).clamp(1.0, n as f64)
}

/// ★★ **W5-39 — `_stat_m1_fixture_validation`: the convergence ESTIMATORS on REAL runner traces.**
///
/// ⛔ There is NO external oracle here and there cannot be one: the subject is a set of
/// DIAGNOSTICS, so the reference is a CONSTRUCTED CONTRAST and the cell's power is the
/// DISCRIMINATION, never the absolute numbers.  Three chains from one start must look converged;
/// three chains pinned at deliberately separated branch-length scales must not.
///
/// ⚠ **The scales must be WIDE, and the reference's header explains why in a way worth keeping:**
/// `logL` is NON-MONOTONE in divergence, so scales clustered near 1-5× would put the chains at the
/// SAME `logL` and a correct diagnostic would report convergence.  0.05× / 0.2× / 8× straddles the
/// optimum on both sides.
///
/// ⛔⛔ **THE FIRST VERSION OF THIS CELL INVENTED ITS OWN FIXTURE, AND THAT WAS THE DEFECT.**  It
/// ran movers the reference never uses (`alignBranch` + a K=4 `reattachMtm`), different indel
/// rates, a different `thinning` and a different `scale_bound`.  On THAT fixture the reference's
/// `0.05 / 0.2 / 8×` scales gave `rHatVK = 1.304` against its `> 1.5`, so I widened the scales to
/// `0.02 / 0.2 / 20×` and reported it as *"the fixture was re-tuned, the threshold was not"*.
/// ⇒ **the honest name for that is tuning the fixture until an inherited threshold passes**, and
/// an inherited threshold was never entitled to transfer to a fixture its author never ran
/// ([[inherited-tolerance-cannot-fail]], applied in the direction I had missed).
///
/// ★★ **PORTED FAITHFULLY, THE REFERENCE'S OWN THRESHOLDS PASS UNCHANGED** — ✔ MEASURED:
/// converged `rHatVK 1.077` (bound `< 1.3`), separated `rHatVK 1.785` (bound `> 1.5`), classical
/// R̂ `1.063 → 4.387`, lugsail ESS `17.7 → 1.4`, mean-`logL` spread `9.48` nats against the
/// reference's reported ~11; transient `|z| 33.50 → 1.11` after a 40-of-100 burn-in.  **No
/// tuning of any kind was needed.**
///
/// ★★ **AND THE PORT IS A COMPOSED-CHAIN BIT-IDENTITY PROBE, which is why it was worth doing.**
/// Every mover here (`alignSubtree`, `pruneGraftAlign`, `pruneGraft`, `treeScale`, `branchSlide`)
/// is inside the engine's bit-identical surface, so the two tiers should run the SAME chain.
/// ✔ MEASURED, dumping both tiers' 100 thinned `logL` records per chain: **6 of the 7 chains agree
/// to `≤ 5.1e-13` at EVERY record** — i.e. the same trajectory, with a few-ULP residual in the
/// trace readout.  ⚠ The 7th (the ×10 over-diverged transient start) agrees to `4.7e-13` for five
/// records and then separates by 4.47 nats at record 5, an accept flip.
/// ⛔ **The obvious culprit was REFUTED by measurement, not reasoned away:** the internal-sequence
/// length cap does not bind — a Rust run with `max_internal_seq_len_ratio = 1e9` is BITWISE
/// identical to one at `2.0` on all seven chains — so this is not
/// [[ts-length-cap-carried-likelihood-defect]].  The residual is recorded as a port-debt row
/// rather than chased here; it is a `logL` READOUT difference, and the `engine-logsub-parity`
/// backstop pins `logHR` for these same movers at exactly `0.00e+0`.
///
/// ⚠ Three transcription traps, each of which silently produced a DIFFERENT chain and each found
/// only by the element-wise dump:
///   1. **Node ids follow the Newick token stream**, so `((a,b)e,(c,d)f)g` is
///      `a=0 b=1 e=2 c=3 d=4 f=5 g=6` — not letter order.  Ids drive the canonical enumeration
///      every rng-indexed branch pick reads.
///   2. **`runMCMC`'s config default for `reattachAttach` is `'uniform'`**, not the CLI's
///      `'likelihood'`; `β ≤ 0` is how the engine spells uniform.
///   3. **`realignOnlyWhenNecessary` is default-ON at the TS `moveDescriptors` boundary** while
///      `NativeRunConfig`'s derive-Default is `false` (its `serde` default fires only on a
///      DESERIALISE), so it must be set explicitly.
#[cfg(test)]
mod estimator_contrast_tests {
    use super::*;
    use crate::engine::{run_mcmc_native, HistoryData, NativeRunConfig, PairwiseData};

    const A: usize = 4;

    /// ★★ **The REFERENCE SUITE'S OWN fixture and config, TRANSCRIBED** — `_stat_m1_fixture_
    /// validation`'s `makeH0()` / `dnaParamsK098()` / `baseConfig()`:
    /// `((a:0.1,b:0.1)e:0.1,(c:0.1,d:0.1)f:0.1)g` over 12 gapped DNA columns
    ///
    /// ```text
    ///   a ACGTACG-TACG      c A-GTACGT-ACG
    ///   b ACGTAC-TTACG      d ACGT-CGTTACG      e/f/g ************
    /// ```
    ///
    /// ⛔⛔ **My FIRST version of this cell INVENTED a fixture, and that was a real methodological
    /// error — recorded here rather than quietly corrected.**  It ran different movers
    /// (`alignBranch` + a K=4 `reattachMtm`, neither of which the reference uses), different indel
    /// rates, a different `thinning` and a different `scale_bound`; then, when the reference's
    /// `0.05 / 0.2 / 8×` scales did not clear the reference's `> 1.5` threshold on THAT fixture, I
    /// widened the scales to `0.02 / 0.2 / 20×` and reported it as *"the fixture was re-tuned, the
    /// threshold was not"*.  ⇒ **The honest description of that is fixture-tuning-to-pass**, and
    /// the inherited number was never entitled to transfer to a fixture the reference never ran.
    ///
    /// ★ The port removes the question.  Every mover this suite uses — `alignSubtree`,
    /// `pruneGraftAlign`, `pruneGraft`, `treeScale`, `branchSlide` — lies inside the engine's
    /// BIT-IDENTICAL surface (`engine-logsub-parity` §I1 runs exactly this family at `0.00e+0`
    /// with zero selection/accept mismatches), so with the reference's fixture, config and SEEDS
    /// the Rust chain is the same chain, and its hand-picked thresholds apply as written.
    /// ⇒ this cell is therefore also a composed-chain bit-identity probe, not only a
    /// diagnostic-contrast one.
    fn data(scale: f64) -> HistoryData {
        // ⛔ NODE IDS follow `parse_newick`'s FIRST-APPEARANCE order — a leaf at its name token, an
        //    internal at its CLOSING paren — so `((a,b)e,(c,d)f)g` numbers
        //    **a=0, b=1, e=2, c=3, d=4, f=5, g=6**, NOT a,b,c,d,e,f,g in letter order.  My first
        //    transcription assumed the letter order and the chains diverged from the first thinned
        //    record, because node ids drive the CANONICAL enumeration every rng-indexed branch pick
        //    reads ([[canonical-enumeration-ledger-reproducibility]]).
        let seqs: [(u32, Vec<u32>); 4] = [
            (0, vec![0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2]), // a
            (1, vec![0, 1, 2, 3, 0, 1, 3, 3, 0, 1, 2]), // b
            (3, vec![0, 2, 3, 0, 1, 2, 3, 0, 1, 2]),    // c
            (4, vec![0, 1, 2, 3, 1, 2, 3, 3, 0, 1, 2]), // d
        ];
        let leaf_pairs: [Vec<[usize; 2]>; 4] = [
            vec![[0, 0], [1, 1], [2, 2], [3, 3], [4, 4], [5, 5], [6, 6], [7, 8], [8, 9], [9, 10], [10, 11]],
            vec![[0, 0], [1, 1], [2, 2], [3, 3], [4, 4], [5, 5], [6, 7], [7, 8], [8, 9], [9, 10], [10, 11]],
            vec![[0, 0], [1, 2], [2, 3], [3, 4], [4, 5], [5, 6], [6, 7], [7, 9], [8, 10], [9, 11]],
            vec![[0, 0], [1, 1], [2, 2], [3, 3], [4, 5], [5, 6], [6, 7], [7, 8], [8, 9], [9, 10], [10, 11]],
        ];
        let ident: Vec<[usize; 2]> = (0..12).map(|i| [i, i]).collect();
        // (leaf, parent): a,b → e(2);  c,d → f(5).
        let kids: [(u32, u32); 4] = [(0, 2), (1, 2), (3, 5), (4, 5)];
        HistoryData {
            edges: vec![[0, 2], [1, 2], [3, 5], [4, 5], [2, 6], [5, 6]],
            // Every branch is 0.1 in the reference; `scale` is the divergence lever this cell adds.
            branch_length: [(0u32, 2u32), (1, 2), (3, 5), (4, 5), (2, 6), (5, 6)]
                .iter()
                .map(|(a, b)| (*a, *b, 0.1 * scale))
                .collect(),
            seq_len: seqs
                .iter()
                .map(|(n, s)| (*n, s.len()))
                .chain([(2u32, 12), (5, 12), (6, 12)])
                .collect(),
            seqs: seqs.to_vec(),
            pairwise: (0..4)
                .map(|i| PairwiseData { lo: kids[i].0, hi: kids[i].1, pairs: leaf_pairs[i].clone() })
                .chain([
                    PairwiseData { lo: 2, hi: 6, pairs: ident.clone() },
                    PairwiseData { lo: 5, hi: 6, pairs: ident },
                ])
                .collect(),
        }
    }

    /// One chain's thinned `logL` trace under the reference's `baseConfig`.
    ///
    /// `free_bl = false` is the reference's FROZEN arm — `alignSubtree` only, every
    /// branch-length-moving weight zeroed, which is what pins a chain at its starting scale.
    fn chain(scale: f64, seed: u32, n: usize, free_bl: bool) -> (Vec<f64>, Vec<HistSig>) {
        // `dnaParamsK098`: a flat 0.1 off-diagonal with the negative diagonal, uniform π.
        let mut q = vec![0.0f64; A * A];
        for i in 0..A {
            for j in 0..A {
                q[i * A + j] = if i == j { -0.3 } else { 0.1 };
            }
        }
        let mut c = NativeRunConfig { ..Default::default() };
        c.lambda = 0.0098;
        c.mu = 0.01;
        c.r = 0.5;
        c.seed = seed;
        c.n = n;
        c.thinning = 4;
        c.scale_bound = 0.1;
        c.max_internal_seq_len_ratio = 2.0;
        c.band_width = f64::INFINITY;
        c.max_seq_length = f64::INFINITY;
        c.max_branch_length = f64::INFINITY;
        c.slide_reach = f64::INFINITY;
        c.bmtr_reach = f64::INFINITY;
        c.beta_power = 1.0;
        c.temperature_sub = 1.0;
        c.temperature_indel = 1.0;
        c.subtree_expansion_prob = 0.5;
        // ⛔ `runMCMC`'s CONFIG default for `reattachAttach` is **'uniform'**, NOT the CLI's
        //    'likelihood' — `mcmc-runner.ts` only builds a likelihood policy when the caller
        //    says `reattachAttach: 'likelihood'`.  `β ≤ 0` is how the engine spells uniform.
        c.reattach_attach_beta = 0.0;
        // `realignOnlyWhenNecessary` is default-ON at the TS `moveDescriptors` boundary, while
        // `NativeRunConfig`'s derive-Default is `false` (the serde default only fires on a
        // DESERIALISE), so it has to be set here or SPRA takes a different branch.
        c.realign_only_when_necessary = true;
        // `moveWeights: { alignSubtree: 4, pruneGraftAlign: 1, pruneGraft: 1,
        //                 treeScale: 2, branchSlide: 2 }` — the reference's, verbatim.
        c.w_align_subtree = 4.0;
        if free_bl {
            c.w_prune_graft_align = 1.0;
            c.w_prune_graft = 1.0;
            c.w_tree_scale = 2.0;
            c.w_branch_slide = 2.0;
        }
        c.record_trace = true;
        let out = run_mcmc_native(&data(scale), &q, &vec![0.25; A], c);
        (out.log_likelihood_thinned.clone(), out.sampled_histories.iter().map(hist_sig_of).collect())
    }

    /// Delegates to the production `history_record_signature` — ONE derivation (see its doc).
    fn hist_sig_of(r: &crate::engine::HistoryRecord) -> HistSig {
        super::history_record_signature(r)
    }

    /// `numIterations: 400`; with `thinning: 4` that is the reference's 100 thinned records.
    const N: usize = 400;

    /// ⚠ NOT `#[ignore]`d — ✔ both cells together run in **0.51 s**, below the tier census's 3 s
    /// fast-lane budget, so they run per-PR.  These are 400-iteration chains on a 12-column
    /// fixture; the expensive thing in this estate is a long chain, not a diagnostic.
    #[test]
    fn the_diagnostics_separate_converged_chains_from_pinned_divergent_ones() {
        // ── CONVERGED: three chains from ONE start, every mover live. ──
        let cvg: Vec<Vec<f64>> = [1u32, 2, 3].iter().map(|&s| chain(1.0, s, N, true).0).collect();
        let cvg_refs: Vec<&[f64]> = cvg.iter().map(|v| v.as_slice()).collect();
        let r_vk_cvg = vats_knudson_r_hat(&cvg_refs, None);
        let r_cl_cvg = r_hat(&cvg_refs);
        let ess_cvg = lugsail_ess(&cvg_refs, None);

        // ── SEPARATED: branch lengths FROZEN at three widely different scales. ──
        let sep: Vec<Vec<f64>> = [(0.05f64, 11u32), (0.2, 12), (8.0, 13)]
            .iter()
            .map(|&(sc, s)| chain(sc, s, N, false).0)
            .collect();
        let sep_refs: Vec<&[f64]> = sep.iter().map(|v| v.as_slice()).collect();
        let r_vk_sep = vats_knudson_r_hat(&sep_refs, None);
        let r_cl_sep = r_hat(&sep_refs);
        let ess_sep = lugsail_ess(&sep_refs, None);

        let means: Vec<f64> = sep.iter().map(|c| c.iter().sum::<f64>() / c.len() as f64).collect();
        let spread = means.iter().cloned().fold(f64::MIN, f64::max)
            - means.iter().cloned().fold(f64::MAX, f64::min);
        println!(
            "m1: converged rHatVK {r_vk_cvg:.3} rHat {r_cl_cvg:.3} essLugsail {ess_cvg:.1} | \
             separated rHatVK {r_vk_sep:.3} rHat {r_cl_sep:.3} essLugsail {ess_sep:.1} | \
             logL spread {spread:.2} nats"
        );

        // ⛔ NON-VACUITY of the CONTRAST: the separated chains must really be at different logL.
        //    If the scales landed them at the SAME likelihood — which `logL`'s non-monotonicity
        //    makes easy — a correct diagnostic would call them converged and the cell would be
        //    testing nothing.
        assert!(
            spread > 3.0,
            "the pinned chains' mean logL spans only {spread:.2} nats — the scales do not separate \
             them, so 'the diagnostics notice' is not a question this fixture asks"
        );

        // ⛔ EVERY bound below is the REFERENCE SUITE'S, verbatim and unmoved.  That is only
        //    legitimate because the fixture, the config and the SEEDS are the reference's too —
        //    an inherited bound on an invented fixture is not an inherited bound, it is a new one
        //    chosen to pass ([[inherited-tolerance-cannot-fail]]).
        assert!(r_vk_cvg < 1.3, "converged chains report rHatVK {r_vk_cvg:.3}");
        assert!(r_vk_sep > 1.5, "separated chains report rHatVK {r_vk_sep:.3}");
        assert!(
            r_vk_sep > r_vk_cvg + 0.3,
            "rHatVK separated {r_vk_sep:.3} is not clearly above converged {r_vk_cvg:.3}"
        );
        // ⚠ The CLASSICAL R̂ is asserted alongside, not instead: see the note on `r_hat` for why
        //   one of the two alone would be satisfied by the other's blind spot.
        assert!(r_cl_sep > r_cl_cvg + 0.3, "classical R̂ did not separate ({r_cl_cvg:.3} → {r_cl_sep:.3})");
        assert!(ess_sep < ess_cvg, "lugsail ESS did not collapse ({ess_cvg:.1} → {ess_sep:.1})");
    }

    #[test]
    fn a_relaxing_chain_shows_a_geweke_transient_that_auto_burn_in_removes() {
        // The reference's own `(scale, seed) = (×10, 22)` with branch-length moves ON, so the
        // chain relaxes.  ⚠ The reference's header records that this pair is HAND-PICKED and was
        // re-tuned once when its RNG order shifted — so it is the one input here that could
        // legitimately have needed re-picking.  ✔ It did NOT: `|z| 33.50` against its `> 2`.
        let (trace, sigs) = chain(10.0, 22, N, true);
        let (z0, _) = geweke(&trace);
        let cut = auto_burn_in(&trace);
        let (z1, _) = geweke(&trace[cut..]);
        println!(
            "m1 transient: geweke |z| {:.2} → {:.2} after an auto burn-in of {cut} of {} samples",
            z0.abs(),
            z1.abs(),
            trace.len()
        );
        assert!(z0.abs() > 2.0, "no detectable transient (|z| {:.2}) — RE-TUNE the (scale, seed), do NOT relax this", z0.abs());
        assert!(cut > 0 && cut < trace.len() / 2, "auto_burn_in cut {cut} of {}", trace.len());
        assert!(
            z1.abs() < z0.abs(),
            "removing the burn-in did not reduce the Geweke statistic ({:.2} → {:.2})",
            z0.abs(),
            z1.abs()
        );

        // Structure ESS must be finite and in [1, N] — the reference's third check.
        let (a_ess, t_ess) = (alignment_trace_ess(&sigs, 60), topology_trace_ess(&sigs, 60));
        let n = sigs.len() as f64;
        println!("m1 structure: alignment ESS {a_ess:.1}, topology ESS {t_ess:.1} of {n} samples");
        for (name, v) in [("alignment", a_ess), ("topology", t_ess)] {
            assert!(v.is_finite() && v >= 1.0 && v <= n, "{name} trace ESS {v} is outside [1, {n}]");
        }
        // ⛔ A scalar ESS on the SAME trace must also be sane — the estimator W5-39 added, which
        //    had no caller and therefore no gate before this cell.
        let s_ess = effective_sample_size(&trace);
        assert!(
            s_ess.is_finite() && s_ess >= 1.0 && s_ess <= trace.len() as f64,
            "scalar ESS {s_ess} is outside [1, {}]",
            trace.len()
        );
    }
}

/// ★★★ **W5-57 — `_stat_db_report`: the Detailed Balance Report, and the measured fact that its own
/// z-score is the wrong statistic.**
#[cfg(test)]
mod db_report_tests {
    use crate::engine::{run_mcmc_native, HistoryData, NativeRunConfig, PairwiseData};
    use rustc_hash::FxHashMap;

    pub(crate) const A: usize = 2;
    const SEED: u32 = 20_260_524;
    const N_CHAIN: usize = 200_000;
    const BIAS_Z: f64 = 3.0;
    const MIN_VISITS: usize = 3;

    /// The reference's own fixture, read off `marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_0101v01v01.json`
    /// — `((A:0.25,B:0.55)P:0.12,C:0.8)R`, A=`0101`, B=`01`, C=`01` on a binary alphabet.
    pub(crate) fn data() -> HistoryData {
        let full: Vec<[usize; 2]> = vec![[0, 0], [1, 1]];
        HistoryData {
            edges: vec![[0, 2], [1, 2], [3, 4], [2, 4]],
            branch_length: vec![(0, 2, 0.25), (1, 2, 0.55), (3, 4, 0.80), (2, 4, 0.12)],
            seq_len: vec![(0, 4), (1, 2), (3, 2), (2, 4), (4, 4)],
            seqs: vec![(0, vec![0, 1, 0, 1]), (1, vec![0, 1]), (3, vec![0, 1])],
            pairwise: vec![
                PairwiseData { lo: 0, hi: 2, pairs: (0..4).map(|i| [i, i]).collect() },
                PairwiseData { lo: 1, hi: 2, pairs: full.clone() },
                PairwiseData { lo: 3, hi: 4, pairs: full },
                PairwiseData { lo: 2, hi: 4, pairs: (0..4).map(|i| [i, i]).collect() },
            ],
        }
    }

    pub(crate) struct Rows {
        pub key: String,
        pub visits: usize,
        pub lp: f64,
        pub z_naive: f64,
        pub z_batch: f64,
        pub bias: f64,
        pub expected: f64,
    }

    /// Run the reference's chain and return `(rows, pair-counts, n_states, ref_ratio, tau_median)`.
    #[allow(clippy::type_complexity)]
    pub(crate) fn run_report_chain(
        n: usize,
    ) -> (Vec<Rows>, FxHashMap<(String, String), (usize, usize)>, f64, f64) {
        let q = vec![-0.5f64, 0.5, 0.5, -0.5];
        let pi = vec![0.5f64; A];
        let mut c = NativeRunConfig { ..Default::default() };
        c.lambda = 0.08;
        c.mu = 0.11;
        c.r = 0.37;
        c.seed = SEED;
        c.n = n;
        c.thinning = 1;
        c.burn_in = 0;
        c.scale_bound = 0.5;
        // ⛔ The reference's own settings: alignSubtree ONLY, expansion 0.6, FULL envelope.
        c.w_align_subtree = 1.0;
        c.subtree_expansion_prob = 0.6;
        c.band_width = f64::INFINITY;
        c.max_seq_length = f64::INFINITY;
        c.max_branch_length = f64::INFINITY;
        c.max_internal_seq_len_ratio = 1e9;
        c.slide_reach = f64::INFINITY;
        c.bmtr_reach = f64::INFINITY;
        c.beta_power = 1.0;
        c.temperature_sub = 1.0;
        c.temperature_indel = 1.0;
        c.record_proposals = true; // ★ W5-57 — the channel this cell exists on top of
        let out = run_mcmc_native(&data(), &q, &pi, c);

        // The reference's own accumulation, per PROPOSAL (not per thinned sample).
        let mut visits: FxHashMap<String, usize> = FxHashMap::default();
        let mut log_pi: FxHashMap<String, f64> = FxHashMap::default();
        let mut pairs: FxHashMap<(String, String), (usize, usize)> = FxHashMap::default();
        // Per-state visit indicator, batched, for the autocorrelation-aware variance.
        let nb = 200usize;
        let bsz = out.proposal_rows.len().div_ceil(nb).max(1);
        let mut batched: FxHashMap<String, Vec<f64>> = FxHashMap::default();
        for (i, (src, tgt, src_ll, tgt_ll, accepted, _mt)) in out.proposal_rows.iter().enumerate() {
            *visits.entry(src.clone()).or_insert(0) += 1;
            log_pi.entry(src.clone()).or_insert(*src_ll);
            log_pi.entry(tgt.clone()).or_insert(*tgt_ll);
            let e = pairs.entry((src.clone(), tgt.clone())).or_insert((0, 0));
            e.0 += 1;
            if *accepted {
                e.1 += 1;
            }
            let b = batched.entry(src.clone()).or_insert_with(|| vec![0.0; nb]);
            b[(i / bsz).min(nb - 1)] += 1.0;
        }

        // refRatio = MEDIAN of the top-10-by-visits states' `visits / exp(logπ)`.
        let mut by_visits: Vec<(&String, &usize)> = visits.iter().collect();
        by_visits.sort_by(|a, b| b.1.cmp(a.1).then(a.0.cmp(b.0)));
        let mut top: Vec<f64> = by_visits
            .iter()
            .take(10)
            .map(|(k, v)| **v as f64 / log_pi[*k].exp())
            .collect();
        top.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let ref_ratio = if top.is_empty() { 1.0 } else { top[top.len() / 2] };

        let mut rows: Vec<Rows> = Vec::new();
        let mut taus: Vec<f64> = Vec::new();
        for (k, v) in &visits {
            let lp = log_pi[k];
            let expected = lp.exp() * ref_ratio;
            let sigma_naive = expected.sqrt();
            let z_naive = if sigma_naive > 0.0 { (*v as f64 - expected) / sigma_naive } else { 0.0 };
            // ★ The autocorrelation-aware σ: batch means.  `Var(total) ≈ nb · Var(batch count)`.
            let b = &batched[k];
            let m: f64 = b.iter().sum::<f64>() / nb as f64;
            let var_b: f64 = b.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / (nb as f64 - 1.0);
            let sigma_batch = (nb as f64 * var_b).sqrt();
            if sigma_naive > 0.0 && sigma_batch > 0.0 && *v >= MIN_VISITS {
                taus.push((sigma_batch / sigma_naive).powi(2));
            }
            let z_batch = if sigma_batch > 0.0 { (*v as f64 - expected) / sigma_batch } else { 0.0 };
            rows.push(Rows {
                key: k.clone(),
                visits: *v,
                lp,
                z_naive,
                z_batch,
                bias: (*v as f64 / lp.exp()) / ref_ratio,
                expected,
            });
        }
        rows.sort_by(|a, b| b.z_naive.abs().partial_cmp(&a.z_naive.abs()).unwrap().then(a.key.cmp(&b.key)));
        taus.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let tau_med = if taus.is_empty() { 1.0 } else { taus[taus.len() / 2] };
        (rows, pairs, ref_ratio, tau_med)
    }

    /// ★ The reference's OWN published catalog — its 17 flagged states, transcribed from the
    /// `db-report.md` this suite produced on 2026-12-10 (`visits`, `logπ`, `z`), in its own |z| order.
    ///
    /// ⛔ TRUSTED-ORACLE provenance, and it has to be: these are Monte-Carlo outputs of a specific
    /// seeded chain, so no principle derives them — the only honest source is the reference itself,
    /// run live.  ★ What makes freezing them worth more than a summary: all three columns agreeing
    /// row for row is the evidence that the Rust chain IS the reference's chain, which no aggregate
    /// can show.
    const TS_FLAGGED: &[(usize, f64, f64)] = &[
        (6, -31.029, 110.09),
        (3, -29.156, 21.45),
        (3, -28.799, 17.89),
        (6, -27.389, 17.51),
        (3, -28.446, 14.94),
        (3, -27.855, 11.00),
        (4, -27.251, 10.74),
        (3, -27.361, 8.46),
        (3, -27.343, 8.37),
        (5, -26.348, 8.27),
        (3, -27.238, 7.91),
        (3, -26.792, 6.17),
        (4, -25.597, 4.03),
        (4, -25.597, 4.03),
        (4, -25.473, 3.69),
        (141, -20.525, 3.15),
        (74, -21.261, 3.08),
    ];
    /// ✔ The reference's own header figures, same run: `Distinct states visited: 355`,
    /// `ref ratio: 8.874e+10`.
    const TS_STATES: usize = 355;
    const TS_REF_RATIO: f64 = 8.874e10;

    /// Render the report, in the reference's section order.
    fn render_report(
        rows: &[Rows],
        pairs: &FxHashMap<(String, String), (usize, usize)>,
        snaps: &FxHashMap<String, crate::engine::History>,
        ref_ratio: f64,
        n_states: usize,
    ) -> String {
        let flagged: Vec<&Rows> =
            rows.iter().filter(|r| r.z_naive.abs() > BIAS_Z && r.visits >= MIN_VISITS).collect();
        let mut md = String::new();
        md.push_str("# Detailed Balance Report\n\n");
        md.push_str(&format!(
            "Fixture: marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_0101v01v01\n\
             Chain seed: {SEED}, iterations: {N_CHAIN}, ref ratio: {ref_ratio:.3e}\n\
             Distinct states visited: {n_states}\n\
             Biased states (|z|>{BIAS_Z}, visits >= {MIN_VISITS}): **{}**\n\n",
            flagged.len()
        ));
        md.push_str("## State catalog\n\n");
        md.push_str("| ID | visits | logpi | expected | z (naive Poisson) | z (batch means) | bias |\n");
        md.push_str("|---|---|---|---|---|---|---|\n");
        for (i, r) in flagged.iter().enumerate() {
            md.push_str(&format!(
                "| {} | {} | {:.3} | {:.3} | {:.2} | {:.2} | {:.2}x |\n",
                i + 1,
                r.visits,
                r.lp,
                r.expected,
                r.z_naive,
                r.z_batch,
                r.bias
            ));
        }
        md.push_str("\n### State MSAs\n\n");
        for (i, r) in flagged.iter().enumerate() {
            md.push_str(&format!("**State {}** (visits {})\n\n```\n", i + 1, r.visits));
            match snaps.get(&r.key) {
                Some(h) => md.push_str(&render_msa(h)),
                None => md.push_str("(no snapshot)\n"),
            }
            md.push_str("```\n\n");
        }
        md.push_str("## Detailed Balance pair-counts\n\n");
        md.push_str(
            "Stationary DB requires nAcc(A->B) ~ nAcc(B->A).  `alpha_emp` is the per-direction \
             acceptance rate, which only the proposal-level channel can supply.\n\n",
        );
        md.push_str("| nProp(A->B) | nAcc(A->B) | nProp(B->A) | nAcc(B->A) | nAcc_diff | A->B alpha | B->A alpha |\n");
        md.push_str("|---|---|---|---|---|---|---|\n");
        let mut listed: Vec<(&(String, String), &(usize, usize))> =
            pairs.iter().filter(|((a, b), _)| a != b).collect();
        listed.sort_by(|x, y| (y.1 .0).cmp(&x.1 .0).then(x.0.cmp(y.0)));
        for ((a, b), (np, na)) in listed.iter().take(40) {
            let (rp, ra) = pairs.get(&(b.clone(), a.clone())).copied().unwrap_or((0, 0));
            md.push_str(&format!(
                "| {np} | {na} | {rp} | {ra} | {} | {:.3} | {:.3} |\n",
                *na as i64 - ra as i64,
                if *np > 0 { *na as f64 / *np as f64 } else { 0.0 },
                if rp > 0 { ra as f64 / rp as f64 } else { 0.0 },
            ));
        }
        md
    }

    /// The leaf rows of a history's MSA, as the reference renders them.
    fn render_msa(h: &crate::engine::History) -> String {
        use crate::engine::build_msa;
        use crate::tree::{canonical_root, degree, directed_topology, postorder_from_dir};
        let root = canonical_root(&h.tree);
        let dir = directed_topology(&h.tree, root);
        let post = postorder_from_dir(&dir, root);
        let msa = build_msa(h, root, &dir, &post);
        let mut leaves: Vec<crate::tree::Node> = h
            .seq_len
            .keys()
            .copied()
            .filter(|n| degree(*n, &h.tree) == 1)
            .collect();
        leaves.sort_unstable();
        let mut out = String::new();
        for n in leaves {
            let mut row = String::new();
            for col in &msa {
                // `build_msa` yields each column as `(node, position-in-that-node's-sequence)`.
                match col.iter().find(|(nd, _)| *nd == n) {
                    Some((_, pos)) => {
                        let sym = h.seqs.get(&n).and_then(|q| q.get(*pos)).copied().unwrap_or(0);
                        row.push(if sym == 0 { '0' } else { '1' });
                    }
                    None => row.push('-'),
                }
            }
            out.push_str(&format!("{n}  {row}\n"));
        }
        out
    }

    /// ★★★ **The gate.**  The reference ASSERTS only that the file exists and carries three headings;
    /// this asserts those AND the three things that actually make the report trustworthy.
    #[test]
    #[ignore = "stat-tier: a heavy statistical/DB cell — see `test_tiers`"]
    fn the_report_reproduces_the_reference_and_its_z_score_is_the_wrong_statistic() {
        let (rows, pairs, ref_ratio, tau_med) = run_report_chain(N_CHAIN);
        let snaps = crate::engine::proposal_rec_take_snapshots();
        let flagged: Vec<&Rows> =
            rows.iter().filter(|r| r.z_naive.abs() > BIAS_Z && r.visits >= MIN_VISITS).collect();

        // ---- 1. The chain IS the reference's chain -------------------------------------------
        assert_eq!(rows.len(), TS_STATES, "distinct states visited");
        assert!(
            ((ref_ratio / TS_REF_RATIO).ln()).abs() < 1e-3,
            "ref ratio {ref_ratio:.4e} vs reference {TS_REF_RATIO:.4e}"
        );
        assert_eq!(flagged.len(), TS_FLAGGED.len(), "flagged-state count");
        for (i, (r, (v, lp, z))) in flagged.iter().zip(TS_FLAGGED.iter()).enumerate() {
            assert_eq!(r.visits, *v, "row {i}: visits");
            assert!((r.lp - lp).abs() < 1e-3, "row {i}: logpi {:.4} vs {lp}", r.lp);
            assert!((r.z_naive - z).abs() < 5e-3, "row {i}: z {:.4} vs {z}", r.z_naive);
        }

        // ---- 2. The report's z-score is the WRONG statistic, and the mechanism is MEASURED ----
        // ⛔ NOT (mainly) autocorrelation, though the generator's own comment names only that: the
        //    dominant term is that a z-score is a NORMAL approximation to a Poisson count, and most
        //    of the flagged states have an expected count BELOW ONE, where it does not hold.
        let tiny = flagged.iter().filter(|r| r.expected < 1.0).count();
        let well = rows.iter().filter(|r| r.expected >= 10.0).count();
        let well_flagged =
            rows.iter().filter(|r| r.expected >= 10.0 && r.z_naive.abs() > BIAS_Z).count();
        let flagged_batch =
            rows.iter().filter(|r| r.z_batch.abs() > BIAS_Z && r.visits >= MIN_VISITS).count();
        eprintln!(
            "db-report: states={} pairs={} flagged_naive={} (expected<1: {tiny}) \
             flagged_batch={flagged_batch} | states with expected>=10: {well}, flagged: {well_flagged} \
             | median tau={tau_med:.2} (sigma inflation {:.2}x)",
            rows.len(),
            pairs.len(),
            flagged.len(),
            tau_med.sqrt()
        );
        assert!(
            tiny >= TINY_FLOOR,
            "only {tiny} of {} flagged states have an expected count below 1 — the claim that the \
             naive z-score is dominated by the invalid-normal-approximation regime no longer holds, \
             so re-derive the decomposition before trusting either number",
            flagged.len()
        );
        assert!(
            well >= WELL_FLOOR && well_flagged <= WELL_FLAGGED_CEIL,
            "{well_flagged} of {well} states with expected>=10 are flagged (ceiling \
             {WELL_FLAGGED_CEIL}); in the regime where a normal approximation IS valid the report \
             should flag almost nothing"
        );
        // ⛔ Non-vacuity for the comparison itself: an autocorrelation-aware sigma must actually
        //    differ from the Poisson one, or `flagged_batch` is the same statistic under a new name.
        assert!(tau_med > 1.2, "median tau {tau_med:.2} — the two sigmas are indistinguishable here");
        assert!(
            flagged_batch < flagged.len() / 4,
            "batch-means sigma still flags {flagged_batch} of {}",
            flagged.len()
        );

        // ---- 3. The reference's OWN three structural assertions, on the rendered report -------
        let md = render_report(&rows, &pairs, &snaps, ref_ratio, rows.len());
        assert!(md.starts_with("# Detailed Balance Report"), "missing the report heading");
        assert!(md.contains("State catalog"), "missing the State catalog section");
        assert!(md.contains("Detailed Balance pair-counts"), "missing the pair-counts section");
        // ⛔ The reference asserts only the HEADINGS, so a report whose sections were EMPTY would
        //    satisfy it.  These are what make them non-vacuous.
        assert!(md.len() > 4_000, "report is only {} bytes", md.len());
        assert!(
            md.matches("\n| ").count() >= 40,
            "the two tables carry only {} rows between them",
            md.matches("\n| ").count()
        );
        assert!(md.contains("\n0  "), "no MSA was rendered for any flagged state");
        if let Ok(path) = std::env::var("STAT_REPORT_PATH") {
            std::fs::write(&path, &md).unwrap_or_else(|e| panic!("write {path}: {e}"));
            eprintln!("db-report: wrote {} bytes to {path}", md.len());
        }
    }

    /// ✔ Measured floors, each one under the value this fixture produces (17 flagged, 15 of them
    /// below an expected count of 1; 75 states at expected>=10, of which 2 are flagged).  They are
    /// floors rather than equalities because the DECOMPOSITION is the claim, not the exact split.
    const TINY_FLOOR: usize = 14;
    const WELL_FLOOR: usize = 60;
    const WELL_FLAGGED_CEIL: usize = 3;

}

/// ★ W5-57 — the proposal recorder's FAST-LANE guards, in their own module.
///
/// ⛔ Separate from `db_report_tests` deliberately: that module is stat-tier (`#[ignore]`d, 10 s), and
/// `no_stat_tier_module_is_only_half_ignored` refuses a declared stat module holding a test that is
/// NOT ignored — correctly, since a cell added to such a module later would silently land in the fast
/// lane.  Splitting is the W5-36 precedent; loosening the guard to fit is not.
#[cfg(test)]
mod db_report_census_tests {
    use super::db_report_tests::{data, A};
    use crate::engine::{run_mcmc_native, NativeRunConfig};

    /// ⛔ The ATTACH-SELECTION recorder's DECLARED arm census (`--nn-log-trajectories`; see
    /// `engine::topology::attach::attach_rows_move_types`).  Same contract as its sibling below: an
    /// empty row set must mean "no reattach move selected under the likelihood policy", never
    /// "the recorder is not wired".
    ///
    /// ⚠ It also pins the row's INTERNAL consistency (index-aligned `candBranches`/`logWs`, an
    /// in-range `chosenIdx`, an `iter` inside the chain).  The two things the cross-tier comparison
    /// caught — the 0-BASED iteration index and the stamp sentinel — are tested where they live
    /// (`engine::topology::attach::attach_rec_tests`), because whether iteration 0 records a row at
    /// all is a property of the fixture rather than of the stamp.
    #[test]
    fn the_attach_recorder_census_is_declared() {
        let q = vec![-0.5f64, 0.5, 0.5, -0.5];
        let pi = vec![0.5f64; A];
        let mut c = NativeRunConfig { ..Default::default() };
        c.lambda = 0.08;
        c.mu = 0.11;
        c.r = 0.37;
        c.seed = 20_261_225;
        c.n = 400;
        c.thinning = 1;
        c.burn_in = 0;
        c.scale_bound = 0.5;
        c.w_reattach_mtm = 1.0;
        c.pendant_tries = 4;
        c.reattach_attach_beta = 0.1; // the LIKELIHOOD policy — the only one that records
        c.pendant_sigma = 1.0;
        c.band_width = f64::INFINITY;
        c.max_seq_length = f64::INFINITY;
        c.max_branch_length = f64::INFINITY;
        c.max_internal_seq_len_ratio = 1e9;
        c.slide_reach = f64::INFINITY;
        c.bmtr_reach = f64::INFINITY;
        c.beta_power = 1.0;
        c.temperature_sub = 1.0;
        c.temperature_indel = 1.0;

        // OFF (the default) ⇒ nothing recorded ⇒ an ordinary run pays nothing.
        let off = run_mcmc_native(&data(), &q, &pi, c.clone());
        assert!(off.attach_selections.is_empty(), "recorder is armed without being asked");

        c.record_attach_selections = true;
        let on = run_mcmc_native(&data(), &q, &pi, c);
        assert!(!on.attach_selections.is_empty(), "no selection recorded — the fixture cannot see a defect");
        let declared = crate::engine::attach_rows_move_types();
        for (iter, mt, _, _, _, _, cands, log_ws, chosen) in &on.attach_selections {
            assert!(declared.contains(mt), "move code {mt} recorded but NOT in the declared census {declared:?}");
            assert!(*iter < 400, "iter {iter} out of range — the stamp sentinel leaked into a row");
            assert_eq!(cands.len(), log_ws.len(), "candBranches / logWs are not index-aligned");
            assert!(*chosen < cands.len(), "chosenIdx {chosen} out of range for {} candidates", cands.len());
        }
        // ⚠ NO `iter == 0` ASSERTION HERE, and the reason is worth keeping: whether iteration 0
        //    records a row is a property of the FIXTURE (the reference's own first row reads
        //    `"iter":1`, because its first SELECTION happens at index 1), not of the stamp.  I wrote
        //    one anyway and it failed for exactly that reason.  The sentinel is tested directly
        //    where it lives — `engine::topology::attach::attach_rec_tests`.
    }

    /// ⛔ The proposal recorder's DECLARED arm census (see `engine::align::moves`).  An empty pair
    /// table must mean "this arm proposed nothing", never "this arm is not wired".
    #[test]
    fn the_proposal_recorder_census_is_declared() {
        let q = vec![-0.5f64, 0.5, 0.5, -0.5];
        let pi = vec![0.5f64; A];
        let mut c = NativeRunConfig { ..Default::default() };
        c.lambda = 0.08;
        c.mu = 0.11;
        c.r = 0.37;
        c.seed = 20_260_524;
        c.n = 400;
        c.thinning = 1;
        c.burn_in = 0;
        c.scale_bound = 0.5;
        c.w_align_subtree = 1.0;
        c.subtree_expansion_prob = 0.6;
        c.band_width = f64::INFINITY;
        c.max_seq_length = f64::INFINITY;
        c.max_branch_length = f64::INFINITY;
        c.max_internal_seq_len_ratio = 1e9;
        c.slide_reach = f64::INFINITY;
        c.bmtr_reach = f64::INFINITY;
        c.beta_power = 1.0;
        c.temperature_sub = 1.0;
        c.temperature_indel = 1.0;

        // OFF (the default) ⇒ nothing recorded ⇒ an ordinary run pays nothing.
        let off = run_mcmc_native(&data(), &q, &pi, c.clone());
        assert!(off.proposal_rows.is_empty(), "recorder is armed without being asked");

        c.record_proposals = true;
        let on = run_mcmc_native(&data(), &q, &pi, c);
        // ⛔ FEWER rows than iterations, and that is FAITHFUL, not a gap: `align_subtree_move` has
        //    three STRUCTURAL rejects that return before a proposal is ever formed (an empty or
        //    too-small sampled subtree), so there is no proposed state to record.  ✔ The reference
        //    skips exactly these — its hook opens `if (breakdown === undefined) return` — which is
        //    why the ported chain reproduces its visit counts row for row.
        let n_rows = on.proposal_rows.len();
        assert!(
            n_rows > 100 && n_rows < 400,
            "{n_rows} rows from 400 iterations: expected a majority-but-not-all, since the \
             structural rejects form no proposal"
        );
        let census = crate::engine::proposal_rows_move_types();
        for (i, (src, tgt, src_ll, tgt_ll, _acc, mt)) in on.proposal_rows.iter().enumerate() {
            assert!(
                census.contains(mt),
                "row {i} carries move_type {mt}, which is NOT in the declared census {census:?} — \
                 either a new arm was wired without declaring it, or the move-type numbering moved"
            );
            assert!(!src.is_empty() && !tgt.is_empty(), "row {i}: empty key");
            assert!(src_ll.is_finite(), "row {i}: non-finite source log-target");
            let _ = tgt_ll; // may legitimately be -inf for a structurally impossible proposal
        }
        // ⛔ Non-vacuity: a recorder whose src and tgt always agreed would make every pair a
        //    self-loop and the whole pair table empty.
        let moved = on.proposal_rows.iter().filter(|(s, t, ..)| s != t).count();
        assert!(moved > 50, "only {moved} of 400 proposals changed the state key");
        let accepted = on.proposal_rows.iter().filter(|(.., a, _)| *a).count();
        assert!(accepted > 0 && accepted < 400, "{accepted} of 400 accepted");
    }
}
