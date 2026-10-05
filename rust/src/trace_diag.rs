//! §X4b trace-diagnostics for the `adaptMoveWeights` MIXED objective — ports of the pure parts of
//! `ts/diagnostics.ts` (`distanceTraceESS`, the set distances, `windowedStructureESS`) + the
//! `ts/mcmc-runner.ts` `mixedAdaptScores` combiner.  EVERYTHING here is pure f64/integer arithmetic +
//! `floor`/`min`/`max` + IEEE `Inf` semantics (`1/Inf = 0`) — there are NO transcendentals, so JS and Rust
//! agree bit-for-bit with no `DetMath` seam.  The ONLY bit-identity obligations are the ACCUMULATION ORDERS
//! (ascending-index / ascending-lag / the Geyer k-pair loop) — flagged inline.  The engine (engine.rs)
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
