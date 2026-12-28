//! Target assembly: priors, `SubFactor`/`IndelFactor`, `engine_likelihood`/`engine_prior`, normal draws, score-accept helpers.
//!
//! Split out of the former monolithic `engine.rs` (pure code motion).

#[allow(unused_imports)]
use crate::engine::*;

/// Port of `ts/priors.ts exponentialBranchLengthPrior`: the iid `Exp(rate)` per-branch
/// length prior `Σ_b [ln(rate) − rate·ℓ_b]` (−∞ if any branch length is non-positive or
/// non-finite).  `rate = None` ⇒ the prior is absent (contributes 0), so a run without
/// `--bl-prior-rate` is byte-identical to the no-prior chain.
pub(crate) fn log_bl_prior(h: &(impl HistoryRead + ?Sized), rate: Option<f64>) -> f64 {
    let rate = match rate {
        Some(x) => x,
        None => return 0.0,
    };
    let log_rate = rate.dln();
    let mut s = 0.0;
    // Sum in CANONICAL sorted-BranchKey order (NOT FxHashMap iteration order) so the sum is
    // content-determined + bit-identical to the TS `exponentialBranchLengthPrior` (canonicalized to
    // match) — the same non-canonical-order fix as `log_indel_history` (a840f559).  Rust `BranchKey`
    // (min<<32|max) and TS (min·2²⁶+max) both sort min-major/max-minor, so the ordering agrees.
    let mut keys: Vec<BranchKey> = h.branch_length_keys();
    keys.sort_unstable();
    for bk in keys {
        let ell = h.branch_length(bk);
        if !(ell > 0.0) || !ell.is_finite() {
            return f64::NEG_INFINITY;
        }
        s += log_rate - rate * ell;
    }
    s
}

/// Port of `ts/substmodels/indel-rates.ts indelRatesPrior` log-density in stored (λ,μ,r)
/// coords: `ln(h) − h·λ + ln(λ) − 2·ln(μ) − logKNorm` (the λ/μ² Jacobian from (λ,λ/μ,r)→(λ,μ,r)),
/// `−∞` out of support (λ>0, μ>0, 0<κ=λ/μ<kappaMax, 0<r<1).  The `indel` tuple is `(h, kappaMax)`:
/// `kappaMax` is the `--indel-kappa-max` upper bound of the `U(0,kappaMax)` prior on κ (the TS
/// `kappaRange=[0,kappaMax]`, `kLo=0` always); `logKNorm = ln(kappaMax)` (= TS `Util.log(kHi−kLo)`).
/// At the DEFAULT `kappaMax = 1.0`: support `κ<1`, `logKNorm = ln(1) = 0` ⇒ BYTE-IDENTICAL to the
/// pre-flag path.  `indel = None` ⇒ the term is absent (contributes 0).
pub fn log_indel_rates_prior(lam: f64, mu: f64, r: f64, indel: Option<(f64, f64)>) -> f64 {
    let (h, kappa_max) = match indel {
        Some(x) => x,
        None => return 0.0,
    };
    let kappa = if mu > 0.0 { lam / mu } else { -1.0 };
    if !(lam > 0.0 && mu > 0.0 && kappa > 0.0 && kappa < kappa_max && r > 0.0 && r < 1.0) {
        return f64::NEG_INFINITY;
    }
    h.dln() - h * lam + lam.dln() - 2.0 * mu.dln() - kappa_max.dln()
}


/// ★★ The POOLED Holmes-Rubin expected-count statistics over a COLLECTION of families — the
/// elementwise sum of each family's own E-step.
///
/// Port of the reference's `pooledHolmesRubinStats` (`ts/substmodels/gtr-pooled.ts:31`).
///
/// ⛔ **Why a SUM is the right pooling, and not an approximation.**  `nij` (expected transition
/// counts), `ti` (expected dwell times), `root_occ` (root occupancy) and `log_l` are all
/// ADDITIVE over INDEPENDENT data: the families share the generator but have their own trees and
/// alignments, so the corpus conditional's sufficient statistics are the corpus-wide totals.  The
/// shared-frequency conditional the block-Gibbs then builds from them is therefore the EXACT
/// conditional for the collection, not a per-family average.
///
/// ★ **A one-element collection is BITWISE the single-family answer**, which is what makes the
/// coupled path a strict generalisation rather than a re-baseline.  Pinned by
/// `pooled_stats_tests::one_family_is_bitwise_the_single_family_estep`.
///
/// ⚠ **A MEASURED NON-ASSERTION, because the obvious reason for seeding with the FIRST family is
/// not the real one.**  Seeding instead with a ZERO accumulator and folding every family in is
/// BITWISE IDENTICAL here — ✔ measured by doing it: both tests stay green.  The tempting argument
/// (that `0.0 + x` is not the identity for `x = -0.0`) does not reach this function, because every
/// statistic it sums is non-negative by construction (`ti` dwell times, `root_occ` occupancies and
/// `nij` expected counts are all ≥ 0) and `log_l` is the first addend either way.  ⇒ the
/// first-family seeding is written for CLARITY, not for bit-exactness, and a future reader who
/// rewrites it as a zero-seeded fold has not broken anything.
///
/// ⚠ The accumulation ORDER is the collection order, and it is load-bearing for cross-tier
/// byte-identity: f64 `+` is not associative, so summing the families in a different order is a
/// different number.  The reference folds in its own family order and so does this.
pub(crate) fn pooled_holmes_rubin_stats(
    histories: &[&History],
    q: &[f64],
    pi: &[f64],
    mix: &MixtureCfg,
) -> crate::kernels::holmes_rubin::HrResult {
    let a = pi.len();
    let mut it = histories.iter();
    let first = it.next().expect("pooled_holmes_rubin_stats: no histories");
    let mut acc = crate::engine::hr_estep_gated(first, q, pi, mix);
    for h in it {
        let s = crate::engine::hr_estep_gated(h, q, pi, mix);
        acc.log_l += s.log_l;
        for i in 0..a {
            acc.ti[i] += s.ti[i];
            acc.root_occ[i] += s.root_occ[i];
            for j in 0..a {
                acc.nij[i * a + j] += s.nij[i * a + j];
            }
        }
    }
    acc
}

/// The POOLED MixDom E-step: the corpus-wide sufficient statistics a COUPLED `--families` run needs.
///
/// ★ The MixDom sibling of `pooled_holmes_rubin_stats`, and additive for the same reason: each of the
/// four outputs is a CORPUS TOTAL over independent families — per-domain `(nij, ti, root_occ, log_l)`,
/// the domain mass, the expected per-domain counts `e_d` and the expected number of domains `en_dom`
/// are all sums over data, so pooling is an ELEMENTWISE SUM and nothing else.
///
/// ⛔ Counting them any other way is not a slower chain: the four data-informed MixDom movers
/// (`mixdomFreqGibbs`, `mixdomExchGibbs`, `mixdomNuGibbs`, `mixdomKappaMainGibbs`) each propose FROM
/// these statistics, so a per-family statistic would make every family's shared parameter chase its
/// OWN data — `mixdomPrior^F` instead of `mixdomPrior`, a different stationary law.
///
/// ⚠ ψ is PER-FAMILY state (each family keeps its own within-gap ordering), so it is passed per
/// family and NOT pooled; the PARAMETERS are shared and are passed once.
///
/// ★ A ONE-family collection is BITWISE the single-family E-step — asserted, because that identity is
/// what makes the coupled path a generalisation of the single-family one rather than a second
/// implementation of it.
#[allow(clippy::type_complexity)]
pub fn pooled_mixdom_estep(
    histories: &[&crate::engine::HistoryData],
    p: &crate::engine::MixDomParamsR,
    psis: &[Vec<(crate::tree::Node, crate::tree::Node, Vec<u8>)>],
    names: &[Vec<(crate::tree::Node, String)>],
) -> (Vec<crate::kernels::holmes_rubin::HrResult>, Vec<f64>, f64, Vec<f64>) {
    assert_eq!(histories.len(), psis.len(), "pooled_mixdom_estep: one psi per family");
    assert_eq!(histories.len(), names.len(), "pooled_mixdom_estep: one name map per family");
    assert!(!histories.is_empty(), "pooled_mixdom_estep: no histories");
    use rustc_hash::FxHashMap;
    let hs: Vec<crate::engine::History> = histories.iter().map(|d| crate::engine::History::from_data(d)).collect();
    let pm: Vec<FxHashMap<crate::tree::BranchKey, Vec<u8>>> = psis.iter()
        .map(|rows| rows.iter().map(|(lo, hi, v)| (crate::tree::make_branch_key(*lo, *hi), v.clone())).collect())
        .collect();
    let nm: Vec<FxHashMap<crate::tree::Node, String>> = names.iter()
        .map(|rows| rows.iter().cloned().collect()).collect();
    let hr: Vec<&crate::engine::History> = hs.iter().collect();
    let pr: Vec<&FxHashMap<crate::tree::BranchKey, Vec<u8>>> = pm.iter().collect();
    let nr: Vec<&FxHashMap<crate::tree::Node, String>> = nm.iter().collect();
    pooled_mixdom_estep_h(&hr, p, &pr, &nr, &crate::engine::ObsTable::default())
}

/// The `History`-level pooled MixDom E-step — what the ENGINE ARMS call, so the single-family arm and
/// the coupled sweep share ONE implementation and cannot drift.
///
/// ★ The shape is `freq_block_gibbs_step`'s: the pooling IS the slice length, so a single-family
/// caller passes one history and gets the single-family answer BITWISE (the accumulator is seeded
/// with family 0, so there is no addition to round).  That identity is what makes converting the
/// engine arms to this function byte-neutral by construction rather than by measurement — though it
/// is measured anyway.
#[allow(clippy::type_complexity)]
pub(crate) fn pooled_mixdom_estep_h(
    histories: &[&crate::engine::History],
    p: &crate::engine::MixDomParamsR,
    psis: &[&rustc_hash::FxHashMap<crate::tree::BranchKey, Vec<u8>>],
    names: &[&rustc_hash::FxHashMap<crate::tree::Node, String>],
    table: &crate::engine::ObsTable,
) -> (Vec<crate::kernels::holmes_rubin::HrResult>, Vec<f64>, f64, Vec<f64>) {
    assert_eq!(histories.len(), psis.len(), "pooled_mixdom_estep_h: one psi per family");
    assert_eq!(histories.len(), names.len(), "pooled_mixdom_estep_h: one name map per family");
    assert!(!histories.is_empty(), "pooled_mixdom_estep_h: no histories");
    let one = |f: usize| crate::engine::mixdom_estep_core(histories[f], p, psis[f], names[f], table);
    let (mut per, mut mass, mut e_d, mut en_dom) = one(0);
    for f in 1..histories.len() {
        let (pf, mf, ef, nf) = one(f);
        for (acc, s) in per.iter_mut().zip(pf.iter()) {
            acc.log_l += s.log_l;
            for i in 0..acc.ti.len() {
                acc.ti[i] += s.ti[i];
                acc.root_occ[i] += s.root_occ[i];
            }
            for i in 0..acc.nij.len() {
                acc.nij[i] += s.nij[i];
            }
        }
        for (a, b) in mass.iter_mut().zip(mf.iter()) { *a += b; }
        e_d += ef;
        for (a, b) in en_dom.iter_mut().zip(nf.iter()) { *a += b; }
    }
    (per, mass, e_d, en_dom)
}

/// The `mixdomFreqGibbs` PROPOSE seam (engine op 89), lifted out of the arm so the single-family
/// chain and the COUPLED `--families` sweep share ONE implementation.
///
/// ★ The `freq_block_gibbs_step` shape: the POOLING IS THE SLICE LENGTH.  A single-family caller
/// passes one history and gets the single-family proposal BITWISE; the coupled sweep passes N and
/// gets one informed by the whole corpus.  ⛔ Transcribing this arm into the driver instead would be
/// a second implementation of a data-informed MH with a reverse-E-step firewall — the place a silent
/// wrong answer hides, since a wrong occupancy statistic is invisible to every value-level check.
///
/// ⚠ The REVERSE E-step is recomputed at the PROPOSED parameters, which is what makes the move
/// DB-exact for ANY occupancy statistic: the statistic's quality affects mixing, never the stationary
/// law.  That firewall is the whole reason the pooled form is admissible at all.
///
/// Returns `(domain, pi_new, op_log_hr)`.  ⚠ The caller owns the PRIOR bookkeeping (the arm folds it
/// through `full_prior_from_param`, which a seam cannot reach) — and that is rng-free, so lifting the
/// proposal out does not move a draw.
#[allow(clippy::too_many_arguments)]
pub(crate) fn mixdom_freq_step(
    histories: &[&crate::engine::History],
    params: &crate::engine::MixDomParamsR,
    psis: &[&rustc_hash::FxHashMap<crate::tree::BranchKey, Vec<u8>>],
    names: &[&rustc_hash::FxHashMap<crate::tree::Node, String>],
    table: &crate::engine::ObsTable,
    a_pi: f64,
    freq_k: usize,
    freq_s: f64,
    rng: &mut crate::numerics::rng::MersenneTwister,
) -> (usize, Vec<f64>, f64) {
    use crate::kernels::block_gibbs as bg;
    let a = params.a;
    let ndom = params.domains.len();
    let (per_cur, _m, _ed, _en) = pooled_mixdom_estep_h(histories, params, psis, names, table);
    // ⛔ RNG ORDER IS THE REFERENCE'S: eStep (rng-free) → domain pick (1) → pickBlock (K) → propose.
    let d = ((rng.random() * ndom as f64).floor() as usize).min(ndom - 1);
    let pi_cur = params.domains[d].freq.clone();
    let q_cur = bg::build_gtr_q(&params.domains[d].exch, &pi_cur, false);
    let b = bg::pick_block(a, freq_k, rng);
    let alpha_fwd = bg::uniformization_alpha(a, a_pi, &per_cur[d].ti, &per_cur[d].root_occ, &per_cur[d].nij, &q_cur, &pi_cur);
    let (pi_new, q_cur_p, q_new_p) = bg::propose_freq_sub_simplex(&pi_cur, &b, freq_s, &alpha_fwd, rng);

    let mut proposed: crate::engine::MixDomParamsR = (*params).clone();
    proposed.domains[d].freq = pi_new.clone();
    let (per_new, _m2, _ed2, _en2) = pooled_mixdom_estep_h(histories, &proposed, psis, names, table);
    let q_new = bg::build_gtr_q(&proposed.domains[d].exch, &pi_new, false);
    let alpha_rev = bg::uniformization_alpha(a, a_pi, &per_new[d].ti, &per_new[d].root_occ, &per_new[d].nij, &q_new, &pi_new);
    let op_raw = bg::freq_sub_simplex_log_q(&q_cur_p, &b, freq_s, &alpha_rev)
        - bg::freq_sub_simplex_log_q(&q_new_p, &b, freq_s, &alpha_fwd);
    (d, pi_new, if op_raw.is_finite() { op_raw } else { f64::NEG_INFINITY })
}

/// The `mixdomExchGibbs` PROPOSE seam (engine op 90).  Returns `(domain, exch_for_EVERY_domain,
/// op_log_hr)`.
///
/// ⚠ EVERY domain's exchangeabilities come back, not just the moved one: the reference's proposed
/// slot is `extractExchFlat` over ALL domains (a 1-ULP `Q[i][j]/pi[j]` ROUND-TRIP through the built
/// `Q = S*pi`) with domain `d`'s block resampled on top.  Returning only `d` would silently drop the
/// round-trip on the others — a 1-ULP divergence on every other domain, which is exactly the class
/// `doc/findings/rust-port-mixdom-exch-roundtrip-1ulp-2026-10-01.md` records.
#[allow(clippy::too_many_arguments)]
pub(crate) fn mixdom_exch_step(
    histories: &[&crate::engine::History],
    params: &crate::engine::MixDomParamsR,
    psis: &[&rustc_hash::FxHashMap<crate::tree::BranchKey, Vec<u8>>],
    names: &[&rustc_hash::FxHashMap<crate::tree::Node, String>],
    table: &crate::engine::ObsTable,
    a_s: f64,
    b_s: f64,
    exch_k: usize,
    rng: &mut crate::numerics::rng::MersenneTwister,
) -> (usize, Vec<Vec<f64>>, f64) {
    use crate::kernels::block_gibbs as bg;
    let a = params.a;
    let ndom = params.domains.len();
    let (per_cur, _m, _e, _n) = pooled_mixdom_estep_h(histories, params, psis, names, table);
    let d = ((rng.random() * ndom as f64).floor() as usize).min(ndom - 1);
    let pi_cur = params.domains[d].freq.clone();
    let pairs = bg::exch_pairs(a);
    let blk = bg::pick_block(pairs.len(), exch_k, rng);
    let rt_all: Vec<Vec<f64>> = (0..ndom)
        .map(|dd| {
            let fr = &params.domains[dd].freq;
            let q = bg::build_gtr_q(&params.domains[dd].exch, fr, false);
            pairs.iter().map(|&(i, j)| q[i * a + j] / fr[j]).collect::<Vec<f64>>()
        })
        .collect();
    let dom_exch_cur = rt_all[d].clone();
    let mut dom_exch_new = dom_exch_cur.clone();
    let cond_fwd = |e: usize| -> (f64, f64) {
        let (i, j) = pairs[e];
        (a_s + per_cur[d].nij[i * a + j] + per_cur[d].nij[j * a + i],
         b_s + per_cur[d].ti[i] * pi_cur[j] + per_cur[d].ti[j] * pi_cur[i])
    };
    bg::sample_gamma_block_into(&mut dom_exch_new, &blk, &cond_fwd, rng);

    let mut proposed: crate::engine::MixDomParamsR = (*params).clone();
    for dd in 0..ndom {
        proposed.domains[dd].exch = if dd == d { dom_exch_new.clone() } else { rt_all[dd].clone() };
    }
    let (per_new, _m2, _e2, _n2) = pooled_mixdom_estep_h(histories, &proposed, psis, names, table);
    let pi_new = proposed.domains[d].freq.clone(); // freq unchanged ⇒ = pi_cur
    let cond_rev = |e: usize| -> (f64, f64) {
        let (i, j) = pairs[e];
        (a_s + per_new[d].nij[i * a + j] + per_new[d].nij[j * a + i],
         b_s + per_new[d].ti[i] * pi_new[j] + per_new[d].ti[j] * pi_new[i])
    };
    let op_raw = bg::gamma_block_log_q(&blk, &dom_exch_cur, &cond_rev)
        - bg::gamma_block_log_q(&blk, &dom_exch_new, &cond_fwd);
    let all_new: Vec<Vec<f64>> = proposed.domains.iter().map(|dm| dm.exch.clone()).collect();
    (d, all_new, if op_raw.is_finite() { op_raw } else { f64::NEG_INFINITY })
}

/// The `mixdomNuGibbs` PROPOSE seam (engine op 93): the domain distribution
/// `nu ~ Dirichlet(alpha_nu + E[n_dom])`, with the reverse E-step firewall.
pub(crate) fn mixdom_nu_step(
    histories: &[&crate::engine::History],
    params: &crate::engine::MixDomParamsR,
    psis: &[&rustc_hash::FxHashMap<crate::tree::BranchKey, Vec<u8>>],
    names: &[&rustc_hash::FxHashMap<crate::tree::Node, String>],
    table: &crate::engine::ObsTable,
    alpha_nu: f64,
    rng: &mut crate::numerics::rng::MersenneTwister,
) -> (Vec<f64>, f64) {
    use crate::kernels::block_gibbs as bg;
    let (_p, _m, _e, en_cur) = pooled_mixdom_estep_h(histories, params, psis, names, table);
    let a_f: Vec<f64> = en_cur.iter().map(|&n| alpha_nu + n).collect();
    let nu_new = bg::sample_dirichlet(&a_f, rng);
    let nu_cur = params.dom_dist.clone();
    let mut proposed: crate::engine::MixDomParamsR = (*params).clone();
    proposed.dom_dist = nu_new.clone();
    let (_p2, _m2, _e2, en_new) = pooled_mixdom_estep_h(histories, &proposed, psis, names, table);
    let a_r: Vec<f64> = en_new.iter().map(|&n| alpha_nu + n).collect();
    let op_raw = bg::log_dirichlet_density(&nu_cur, &a_r) - bg::log_dirichlet_density(&nu_new, &a_f);
    (nu_new, if op_raw.is_finite() { op_raw } else { f64::NEG_INFINITY })
}

/// The `mixdomKappaMainGibbs` PROPOSE seam (engine op 94):
/// `kappa_main ~ Beta(a_kap + E[D], b_kap + 1)`, with the reverse E-step firewall.
#[allow(clippy::too_many_arguments)]
pub(crate) fn mixdom_kappa_main_step(
    histories: &[&crate::engine::History],
    params: &crate::engine::MixDomParamsR,
    psis: &[&rustc_hash::FxHashMap<crate::tree::BranchKey, Vec<u8>>],
    names: &[&rustc_hash::FxHashMap<crate::tree::Node, String>],
    table: &crate::engine::ObsTable,
    a_kap: f64,
    b_kap: f64,
    rng: &mut crate::numerics::rng::MersenneTwister,
) -> (f64, f64) {
    use crate::kernels::block_gibbs as bg;
    let (_p, _m, ed_cur, _n) = pooled_mixdom_estep_h(histories, params, psis, names, table);
    let a_f = a_kap + ed_cur;
    let b_f = b_kap + 1.0;
    let kap_new = bg::sample_beta(a_f, b_f, rng);
    let kap_cur = params.kappa_main;
    let mut proposed: crate::engine::MixDomParamsR = (*params).clone();
    proposed.kappa_main = kap_new;
    let (_p2, _m2, ed_new, _n2) = pooled_mixdom_estep_h(histories, &proposed, psis, names, table);
    let a_r = a_kap + ed_new;
    let op_raw = bg::log_beta_pdf(kap_cur, a_r, b_f) - bg::log_beta_pdf(kap_new, a_f, b_f);
    (kap_new, if op_raw.is_finite() { op_raw } else { f64::NEG_INFINITY })
}

/// `HistoryData` wrappers for the four MixDom seams — the `[[bin]]` crate cannot name `History`
/// (it is `pub(crate)`), which is the same reason `freq_block_gibbs_step_data` exists.
///
/// ⚠ ONE conversion point, so the coupled driver cannot accidentally build its psi/name maps a
/// second way: the maps are derived HERE from the row form both `MoveChainOut::final_psi` and
/// `MixDomResumeState::psi` already use.
mod mixdom_data_seams {
    use super::*;
    use rustc_hash::FxHashMap;
    type PsiRows = [(crate::tree::Node, crate::tree::Node, Vec<u8>)];
    type NameRows = [(crate::tree::Node, String)];

    #[allow(clippy::type_complexity)]
    fn prep(
        hs: &[&crate::engine::HistoryData],
        psis: &[&PsiRows],
        names: &[&NameRows],
    ) -> (Vec<crate::engine::History>,
          Vec<FxHashMap<crate::tree::BranchKey, Vec<u8>>>,
          Vec<FxHashMap<crate::tree::Node, String>>) {
        let h: Vec<crate::engine::History> = hs.iter().map(|d| crate::engine::History::from_data(d)).collect();
        let p: Vec<FxHashMap<crate::tree::BranchKey, Vec<u8>>> = psis.iter()
            .map(|rows| rows.iter().map(|(lo, hi, v)| (crate::tree::make_branch_key(*lo, *hi), v.clone())).collect())
            .collect();
        let n: Vec<FxHashMap<crate::tree::Node, String>> =
            names.iter().map(|rows| rows.iter().cloned().collect()).collect();
        (h, p, n)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mixdom_freq_step_data(
        hs: &[&crate::engine::HistoryData], params: &crate::engine::MixDomParamsR,
        psis: &[&PsiRows], names: &[&NameRows],
        a_pi: f64, freq_k: usize, freq_s: f64,
        rng: &mut crate::numerics::rng::MersenneTwister,
    ) -> (usize, Vec<f64>, f64) {
        let (h, p, n) = prep(hs, psis, names);
        let (hr, pr, nr): (Vec<_>, Vec<_>, Vec<_>) = (h.iter().collect(), p.iter().collect(), n.iter().collect());
        super::mixdom_freq_step(&hr, params, &pr, &nr, &crate::engine::ObsTable::default(), a_pi, freq_k, freq_s, rng)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mixdom_exch_step_data(
        hs: &[&crate::engine::HistoryData], params: &crate::engine::MixDomParamsR,
        psis: &[&PsiRows], names: &[&NameRows],
        a_s: f64, b_s: f64, exch_k: usize,
        rng: &mut crate::numerics::rng::MersenneTwister,
    ) -> (usize, Vec<Vec<f64>>, f64) {
        let (h, p, n) = prep(hs, psis, names);
        let (hr, pr, nr): (Vec<_>, Vec<_>, Vec<_>) = (h.iter().collect(), p.iter().collect(), n.iter().collect());
        super::mixdom_exch_step(&hr, params, &pr, &nr, &crate::engine::ObsTable::default(), a_s, b_s, exch_k, rng)
    }

    pub fn mixdom_nu_step_data(
        hs: &[&crate::engine::HistoryData], params: &crate::engine::MixDomParamsR,
        psis: &[&PsiRows], names: &[&NameRows], alpha_nu: f64,
        rng: &mut crate::numerics::rng::MersenneTwister,
    ) -> (Vec<f64>, f64) {
        let (h, p, n) = prep(hs, psis, names);
        let (hr, pr, nr): (Vec<_>, Vec<_>, Vec<_>) = (h.iter().collect(), p.iter().collect(), n.iter().collect());
        super::mixdom_nu_step(&hr, params, &pr, &nr, &crate::engine::ObsTable::default(), alpha_nu, rng)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mixdom_kappa_main_step_data(
        hs: &[&crate::engine::HistoryData], params: &crate::engine::MixDomParamsR,
        psis: &[&PsiRows], names: &[&NameRows], a_kap: f64, b_kap: f64,
        rng: &mut crate::numerics::rng::MersenneTwister,
    ) -> (f64, f64) {
        let (h, p, n) = prep(hs, psis, names);
        let (hr, pr, nr): (Vec<_>, Vec<_>, Vec<_>) = (h.iter().collect(), p.iter().collect(), n.iter().collect());
        super::mixdom_kappa_main_step(&hr, params, &pr, &nr, &crate::engine::ObsTable::default(), a_kap, b_kap, rng)
    }
}
pub use mixdom_data_seams::*;

/// The `freqBlockGibbs` PROPOSE seam (port of `gtr-blockgibbs.ts FreqBlockOperator.propose`), lifted
/// out of the `run_move` arm so a caller OUTSIDE the chain can drive it — the "operator-level propose
/// seam" the `--families` coupled sweep needs and that five W5 rows cite as their blocker.
///
/// Resamples a K-block of equilibrium frequencies on their SUB-SIMPLEX from the
/// uniformization-Dirichlet conditional `Dirichlet(S·α̂_B)`.
///
/// ## ⛔ The REVERSE-E-STEP FIREWALL is what makes this DB-exact
///
/// The forward statistics come from the CURRENT `(q, pi)`; the reverse are RECOMPUTED at the proposed
/// `(q', pi')`.  Because `α̂(·)` is DETERMINISTIC, the Hastings ratio recomputes the SAME E-step at the
/// proposed point, so detailed balance holds for ANY occupancy statistic — its quality affects mixing
/// only, never the stationary law.  That is also why POOLING the statistic over families is legitimate
/// rather than an approximation.
///
/// ## ★ One function serves BOTH movers, and the single case is BITWISE unchanged
///
/// `histories` is the family set the statistic is summed over: a ONE-element slice is the ordinary
/// single-family move, and summing one term is bit-exact (`0.0 + x == x` for every finite `x` here —
/// dwell times, root occupancies and transition counts are non-negative, and `logL` is finite).
/// Several elements give the POOLED corpus conditional (`gtr-pooled.ts pooledHolmesRubinStats`), whose
/// statistics are additive over independent data.
///
/// Returns `(pi_new, q_prime, op_log_hr)`; a non-finite ratio is reported as `−∞` (a clean reject),
/// exactly as the arm did.
#[allow(clippy::too_many_arguments)]
pub fn freq_block_gibbs_step(
    histories: &[&History],
    q: &[f64],
    pi: &[f64],
    exch: &[f64],
    normalize: bool,
    a_pi: f64,
    freq_k: usize,
    freq_s: f64,
    mix: &MixtureCfg,
    rng: &mut crate::numerics::rng::MersenneTwister,
) -> (Vec<f64>, Vec<f64>, f64) {
    use crate::kernels::block_gibbs as bg;
    let a = pi.len();
    let pooled = |qq: &[f64], pp: &[f64]| pooled_holmes_rubin_stats(histories, qq, pp, mix);
    let st = pooled(q, pi);
    let blk = bg::pick_block(a, freq_k, rng);
    let alpha_fwd = bg::uniformization_alpha(a, a_pi, &st.ti, &st.root_occ, &st.nij, q, pi);
    let (pi_new, q_cur_prop, q_new_prop) = bg::propose_freq_sub_simplex(pi, &blk, freq_s, &alpha_fwd, rng);
    let q_prime = bg::build_gtr_q(exch, &pi_new, normalize);
    let st_new = pooled(&q_prime, &pi_new);
    let alpha_rev = bg::uniformization_alpha(a, a_pi, &st_new.ti, &st_new.root_occ, &st_new.nij, &q_prime, &pi_new);
    let raw = bg::freq_sub_simplex_log_q(&q_cur_prop, &blk, freq_s, &alpha_rev)
        - bg::freq_sub_simplex_log_q(&q_new_prop, &blk, freq_s, &alpha_fwd);
    (pi_new, q_prime, if raw.is_finite() { raw } else { f64::NEG_INFINITY })
}

/// [`freq_block_gibbs_step`] for a caller OUTSIDE the crate, which cannot name `History` (it is
/// `pub(crate)`, and widening a core type for one caller's convenience is the wrong trade).  Converts
/// and delegates, so there is still ONE implementation of the propose.
#[allow(clippy::too_many_arguments)]
pub fn freq_block_gibbs_step_data(
    histories: &[&crate::engine::HistoryData],
    q: &[f64],
    pi: &[f64],
    exch: &[f64],
    normalize: bool,
    a_pi: f64,
    freq_k: usize,
    freq_s: f64,
    mix: &MixtureCfg,
    rng: &mut crate::numerics::rng::MersenneTwister,
) -> (Vec<f64>, Vec<f64>, f64) {
    let owned: Vec<History> = histories.iter().map(|d| History::from_data(d)).collect();
    let refs: Vec<&History> = owned.iter().collect();
    freq_block_gibbs_step(&refs, q, pi, exch, normalize, a_pi, freq_k, freq_s, mix, rng)
}

/// §A0 Seam 1 — the SUBSTITUTION half of the likelihood target.  `Folded` is the ordinary mixture
/// generator (`q/π/mix`), scored by `log_sub_history_mix` (bit-identical to the pre-seam call).  A
/// substitution-override plugin (CAT, RASER, codon-site-ω, branch-ω, MutSel — the TS
/// `factorOverride('substitution-felsenstein')`) adds an `Override(&dyn SubOverride)` arm here; the
/// moves keep their raw `q/π` for the PROPOSAL HMM / carried-CLV scorer (the base/scorer generator,
/// [[align-proposal-base-vs-current-sub]]) while THIS factor scores the TARGET re-score.  Borrows the
/// caller's slices — no clone, no per-eval alloc.
pub(crate) enum SubFactor<'a> {
    Folded { q: &'a [f64], pi: &'a [f64], mix: MixtureCfg },
    /// codon-site-ω (`--sample-site-omega`): the per-COLUMN ω-mixture override — `Σ_col ColumnLogProb(col |
    /// Q^(z_col))` reading the resident's coord-key→cell z-map (the TS `codonSiteOmegaPrior` subOverride).
    /// Distinct from Folded (no single q; per-column grid dispatch); the `table` arg is unused (codon default).
    SiteOmega(&'a SiteOmegaResident, f64),
    /// branch-ω (`--branch-omega`): the per-BRANCH ω-model override — the masked Felsenstein peel where each
    /// branch uses its class's GY94 generator (the TS `branchOmegaPrior` subOverride / `computeLogSubBranchwise`).
    BranchOmega(&'a BranchOmegaResident, f64),
    /// branch-site-ω (`--branch-site-omega`): the per-COLUMN 4-class × per-BRANCH masked override — the assigned
    /// site-class's masked Felsenstein peel per column (the TS `branchSiteOmegaPrior` subOverride).
    BranchSiteOmega(&'a BranchSiteOmegaResident, f64),
    /// MutSel-sites (`--sample-mutsel-sites`): the per-COLUMN K-class profile mixture — `Σ_col ColumnLogProb(col |
    /// Q(F^{(z_col)}))` over the K SAMPLED AA fitness profiles (the TS `mutSelSitesPrior` subOverride).
    MutSelSites(&'a MutSelSitesResident, f64),
    /// CAT (`--sample-cat`): the per-COLUMN growable-K DP profile mixture — `Σ_col ColumnLogProb(col |
    /// Q^(z_col))` over the occupied class profiles (the TS `catPoissonPrior` subOverride).
    Cat(&'a CatResident, f64),
    /// Partitions (`--partition`): the GIVEN-label per-column category selector — each column peeled under its
    /// category's generator (base Q [linked] or Q_k [unlinked]) with r_k-scaled branch lengths (TS `partitionRatePrior`).
    Partition(&'a PartitionResident, f64),
    /// C-mixture (`--sample-cmixture`): the immutable site-class PROFILE mixture (LG+C) — the C-block
    /// augmented peel `Σ_col log Σ_c w_c·f_c` over per-class Q_c=ρ·π^c (the TS folded BlockyRateMatrix).
    CMixture(&'a CMixtureResident, f64),
    /// TKF-DP cap-2 (`--sample-tkfdp`): the Potts column-clustering cluster-aware sub likelihood — per cluster
    /// `fSub` (profile-mixture singleton peel) + `fCoupExcess` (pair pPmarg − Σ singletons) under the FIXED
    /// partition (the TS `clusterAwareSubstitutionLogL`; §A1 Inc 2).
    TkfDp(&'a TkfDpResident, f64),
    /// RASER per-site ν (`--sample-raser-persite`): the per-COLUMN ν-mixture override — `Σ_col ColumnLogProb(col |
    /// Q^(z_col))` over the FIXED ν-grid of m·A COMPOUND generators, reading the resident's coord-key→cell z-map
    /// (the TS `raserPerSitePrior` subOverride).  Twin of SiteOmega; `table` is the m·A leaf-broadcast CSR.
    SiteNu(&'a SiteNuResident, f64),
}
impl SubFactor<'_> {
    #[inline]
    pub(crate) fn log_sub(&self, h: &History, table: &ObsTable) -> f64 {
        match self {
            // C2a: RESULT-LEVEL substitution tempering `logSub·(1/T_sub)` (`ts/mcmc.ts` `invT_sub·felsenstein`,
            // line 1147) for the common replica substitution models (base / +Γ / +I / GTR — all Folded).
            // `mix.t_sub == 1` ⇒ byte-identical.
            //
            // ⛔⛔ THE NINE OWNER ARMS BELOW DO **NOT** TEMPER, and the reference DOES
            // (`ts/mcmc.ts` wraps the subOverride in `temperSubLogL(invT_sub, …)`).  So an owner
            // that reached a non-1 `T_sub` would make the native silently ignore the tempering
            // while the reference applied it — a cross-tier disagreement with no error anywhere.
            //
            // ⚠ This comment used to call that "an exotic combination", which UNDERSTATES it and
            // invites someone to lift a refusal without noticing.  It is not exotic: it is
            // UNREACHABLE, by two independent refusals, and that is now a CHECKED fact —
            // `move_classes.rs::sub_tempering_reachability`.  There are exactly two routes to a
            // non-1 `T_sub`: `--replica` (per-rung `temperature_sub`) and `betaPower` (which has
            // written this same axis since 2026-12-16).  Replica refuses all nine via
            // `carried_across_replica_blocks: false`; `marginal-likelihood` accepts none of them.
            // ⇒ the three owners replica DOES carry (`--sample-raser`, `--sample-mutsel`,
            // `--sample-gy-omega`) are exactly the three that own the generator by MUTATING `q`/
            // `pi`, so they take THIS arm and are tempered correctly.
            //
            // ★★ CORRECTED 2026-12-25: ALL TEN arms now apply `temper_logsub`, so the obligation this
            // comment used to carry ("if you lift either refusal … you must temper its arm in the same
            // change") is DISCHARGED — the nine owner arms carry `mix.t_sub` from `sub_factor` and
            // temper their result exactly as `Folded` does.  ✔ That is the REFERENCE'S own shape:
            // `ts/mcmc.ts:1148` applies `temperSubLogL(invT_sub, subOverride(…))` to an OVERRIDE's
            // result identically to Felsenstein's, at ONE uniform site — tempering only the folded arm
            // was the deviation.  ⚠ BYTE-NEUTRAL for every currently-reachable config BY CONSTRUCTION,
            // not by measurement: `temper_logsub` early-returns at `t_sub == 1.0` with no float
            // operation, and the reachability guard proves no owner can reach a non-1 `T_sub` today.
            // ⇒ what this UNBLOCKS is lifting those refusals; it does not change any chain that runs.
            SubFactor::Folded { q, pi, mix } => temper_logsub(log_sub_history_mix(h, q, pi, *mix, table), mix.t_sub),
            SubFactor::SiteOmega(rs, t) => temper_logsub(rs.log_sub(h, table), *t),
            SubFactor::BranchOmega(rs, t) => temper_logsub(rs.log_sub(h, table), *t),
            SubFactor::BranchSiteOmega(rs, t) => temper_logsub(rs.log_sub(h, table), *t),
            SubFactor::MutSelSites(rs, t) => temper_logsub(rs.log_sub(h, table), *t),
            SubFactor::Cat(rs, t) => temper_logsub(rs.log_sub(h, table), *t),
            SubFactor::Partition(rs, t) => temper_logsub(rs.log_sub(h, table), *t),
            SubFactor::CMixture(rs, t) => temper_logsub(rs.log_sub(h, table), *t),
            SubFactor::TkfDp(rs, t) => temper_logsub(rs.log_sub(h), *t), // cap-2 cluster-aware sub (table unused — profile mixture, canonical residues)
            SubFactor::SiteNu(rs, t) => temper_logsub(rs.log_sub(h, table), *t),
        }
    }
}

/// Cluster A — the resident per-column / per-branch / cluster substitution OWNERS, as ONE all-`Copy`
/// pure-data descriptor (nine shared refs).  Replaces nine positional `Option<&…>` arguments at every
/// factor-dispatch and owner-prior site, so the dispatch is written ONCE
/// ([`SubOwnerRef::sub_factor`]) and the owner prior ONCE ([`owner_log_prior`]) instead of being
/// re-spelled at ~16 call sites and in two "KEEP IN SYNC" thirteen-arm if/else chains.
///
/// These nine are the owners that install a `'substitution-felsenstein'` factor OVERRIDE and are
/// therefore [`SubFactor`] TAGS.  `gtr` / `gy94` / `raser` / `mutsel` are deliberately absent: they own
/// the generator by MUTATING the resident `q`/`pi`, so `SubFactor::Folded { q, pi }` already IS their
/// correct factor.  (They do contribute an owner PRIOR — hence [`owner_log_prior`]'s extra arguments.)
#[derive(Clone, Copy, Default)]
pub(crate) struct SubOwnerRef<'a> {
    pub(crate) site_omega: Option<&'a SiteOmegaResident>,
    pub(crate) branch_omega: Option<&'a BranchOmegaResident>,
    pub(crate) branch_site_omega: Option<&'a BranchSiteOmegaResident>,
    pub(crate) mutsel_sites: Option<&'a MutSelSitesResident>,
    pub(crate) cat: Option<&'a CatResident>,
    pub(crate) partition: Option<&'a PartitionResident>,
    pub(crate) cmixture: Option<&'a CMixtureResident>,
    pub(crate) tkfdp: Option<&'a TkfDpResident>,
    pub(crate) site_nu: Option<&'a SiteNuResident>,
}

impl<'a> SubOwnerRef<'a> {
    /// Build the core-move substitution factor: one of the per-column/per-branch ω overrides when its
    /// resident is active (mutually exclusive — all own the substitution factor), else the ordinary
    /// `Folded` generator.  Used at the treeScale/branchSlide (+ param) cur_ll sites so those moves
    /// re-score through the override.  `SubOwnerRef::default()` (all `None`) returns EXACTLY
    /// `Folded { q, pi, mix }` — the identity relied on wherever a folded chain is guaranteed.
    #[inline]
    pub(crate) fn sub_factor(&self, q: &'a [f64], pi: &'a [f64], mix: MixtureCfg) -> SubFactor<'a> {
        match (
            self.site_omega,
            self.branch_omega,
            self.branch_site_omega,
            self.mutsel_sites,
            self.cat,
            self.partition,
            self.cmixture,
            self.tkfdp,
            self.site_nu,
        ) {
            (Some(rs), _, _, _, _, _, _, _, _) => SubFactor::SiteOmega(rs, mix.t_sub),
            (_, Some(rs), _, _, _, _, _, _, _) => SubFactor::BranchOmega(rs, mix.t_sub),
            (_, _, Some(rs), _, _, _, _, _, _) => SubFactor::BranchSiteOmega(rs, mix.t_sub),
            (_, _, _, Some(rs), _, _, _, _, _) => SubFactor::MutSelSites(rs, mix.t_sub),
            (_, _, _, _, Some(rs), _, _, _, _) => SubFactor::Cat(rs, mix.t_sub),
            (_, _, _, _, _, Some(rs), _, _, _) => SubFactor::Partition(rs, mix.t_sub),
            (_, _, _, _, _, _, Some(rs), _, _) => SubFactor::CMixture(rs, mix.t_sub),
            (_, _, _, _, _, _, _, Some(rs), _) => SubFactor::TkfDp(rs, mix.t_sub),
            (_, _, _, _, _, _, _, _, Some(rs)) => SubFactor::SiteNu(rs, mix.t_sub),
            (None, None, None, None, None, None, None, None, None) => SubFactor::Folded { q, pi, mix },
        }
    }

    /// Is ANY of the nine resident — i.e. does this chain install a TS `'substitution-felsenstein'`
    /// factor OVERRIDE through one of the per-column / per-branch owners?
    ///
    /// Exists so that "does the TS reference have a non-empty `factorOverrides`?" — the gate on the
    /// reattach-weight carried-CLV fast path (TS `useFastLogSub`) and on several other
    /// override-sensitive seams — is asked ONCE against this struct instead of re-spelled as a
    /// per-call-site `a.is_none() && b.is_none() && …` hand-list.  Adding an owner FIELD above is then
    /// enough; no call site needs editing.
    #[inline]
    pub(crate) fn is_factor_override(&self) -> bool {
        self.site_omega.is_some()
            || self.branch_omega.is_some()
            || self.branch_site_omega.is_some()
            || self.mutsel_sites.is_some()
            || self.cat.is_some()
            || self.partition.is_some()
            || self.cmixture.is_some()
            || self.tkfdp.is_some()
            || self.site_nu.is_some()
    }
}

/// Cluster A — the ONE active substitution-OWNER prior term, as a pure tag dispatch.
///
/// This replaces the two verbatim thirteen-arm if/else chains (`EngineState::log_prior_full`'s
/// `owner_prior` and `run_move`'s `owner_prior`, the second of which literally carried a "KEEP IN SYNC"
/// comment).  The owners are MUTUALLY EXCLUSIVE (asserted in `EngineState::new`), so the chain returns a
/// single scalar; the arm ORDER is preserved exactly.
///
/// `mutsel` / `raser` are passed separately because they own the generator by mutating `q` rather than
/// by being a [`SubFactor`] tag (see [`SubOwnerRef`]); GY94 + GTR priors ride inside `engine_prior`.
///
/// ⚠ This returns the owner term ALONE.  It must NOT be folded into the surrounding prior sum in any
/// new order: the flat left-fold `(((engine_prior + owner) + mixdom) + bl) + dated` is what makes a
/// combined chain bit-identical to TS `sumPrior` (f64 addition is non-associative — task #83).
pub(crate) fn owner_log_prior(
    o: &SubOwnerRef,
    mutsel: Option<&MutSelModel>,
    raser: Option<&RaserModel>,
    h: &History,
) -> f64 {
    if let Some(rs) = o.site_omega {
        site_omega_log_prior(rs, h)
    } else if let Some(rs) = o.branch_omega {
        branch_omega_log_prior(rs)
    } else if let Some(rs) = o.branch_site_omega {
        branch_site_omega_log_prior(rs, h)
    } else if let Some(rs) = o.mutsel_sites {
        mutsel_sites_log_prior(rs, h)
    } else if let Some(rs) = o.cat {
        cat_log_prior(rs, h)
    } else if let Some(rs) = o.partition {
        partition_log_prior(rs)
    } else if let Some(rs) = o.cmixture {
        cmixture_log_prior(rs)
    } else if let Some(rs) = o.tkfdp {
        rs.owner_log_prior(h) // cap-2 crp + Potts + α_z prior (the substitution-owner prior)
    } else if let Some(rs) = o.site_nu {
        site_nu_log_prior(rs, h) // raserPerSite Dir(δ) weights + Σ n_g·ln w_g
    } else if let Some(ms) = mutsel {
        mutsel_scalar_prior(&ms.sampled.fitness, &ms.cfg.free_indices, ms.prior.fitness_prior_sd, ms.sampled.kappa, ms.prior.kappa_shape, ms.prior.kappa_rate, ms.cfg.sample_kappa)
    } else if let Some(rs) = raser {
        raser_scalar_prior(rs.sampled.nu, rs.sampled.alpha, rs.prior.nu_shape, rs.prior.nu_rate, rs.prior.alpha_shape, rs.prior.alpha_rate, rs.cfg.sample_alpha)
    } else {
        0.0
    }
}

/// §A0 Seam 1 — the INDEL half of the likelihood target.  `Rates` is the ordinary TKF92 per-branch
/// indel score (bit-identical to the pre-seam call).  An indel-override plugin (Electric Monk ⇒ a
/// `ConstantZero` arm, MixFrag ⇒ a per-branch pair-HMM — the TS `factorOverride('indel-pairhmm')`)
/// adds its arm here.
pub(crate) enum IndelFactor<'a> {
    /// `temp_indel` = C2a MC³ indel-axis temperature `T_indel` (1.0 ⇒ untempered); PER-TRANSITION scaling
    /// of the base-TKF92 pair-HMM (woven into `log_indel_history`).
    Rates { lambda: f64, mu: f64, r: f64, temp_indel: f64 },
    /// Electric Monk (`--electric-monk`): the indel model is OFF ⇒ `logIndel ≡ 0` everywhere (the TS
    /// `factorOverride('indel-pairhmm')` returning a constant 0).  Carries no state — a proper variant,
    /// not a flag.  The TKF92 joint pair-HMM + the `(deg−1)` root-length correction never even build.
    ConstantZero,
    /// MixFrag (`--mixfrag`): a finite fragment-type mixture replaces TKF92's single fragment-extension
    /// `r` (the TS `factorOverride('indel-pairhmm')` = `mixfragIndelScore`).  λ/μ are the CURRENT chain
    /// rates; the mixture is resident (borrowed from `EngineState`).  Scored by [`mixfrag_indel_score`].
    /// `temp_indel`: as `Rates`, but a factorOverride (MixFrag) is tempered RESULT-LEVEL (`ts/mcmc.ts`
    /// line 1060 `invT_indel·indelOverride`), NOT per-transition — the EvolMoves override convention.
    Override { lambda: f64, mu: f64, mixture: &'a crate::models::mixfrag::MixFragMixture, temp_indel: f64 },
}
impl<'a> IndelFactor<'a> {
    /// The SAME factor with its indel-axis temperature pinned to 1 — the port of
    /// `makeTKFLogLikelihoodComponents`, which builds its `untempered` params by forcing every
    /// temperature to 1.  ⛔ Used ONLY where the reference asks for an untempered COMPONENT beside a
    /// tempered target in the same expression (`withIndelOrdering`'s `baseOwnedLL`); it is NOT a
    /// general "drop the tempering" helper.
    #[inline]
    pub(crate) fn untempered(&self) -> IndelFactor<'a> {
        match *self {
            IndelFactor::Rates { lambda, mu, r, .. } => IndelFactor::Rates { lambda, mu, r, temp_indel: 1.0 },
            IndelFactor::ConstantZero => IndelFactor::ConstantZero,
            IndelFactor::Override { lambda, mu, mixture, .. } =>
                IndelFactor::Override { lambda, mu, mixture, temp_indel: 1.0 },
        }
    }
}

impl IndelFactor<'_> {
    #[inline]
    pub(crate) fn log_indel(&self, h: &(impl HistoryRead + ?Sized)) -> f64 {
        match self {
            IndelFactor::Rates { lambda, mu, r, temp_indel } => log_indel_history(h, *lambda, *mu, *r, *temp_indel),
            IndelFactor::ConstantZero => 0.0,
            IndelFactor::Override { lambda, mu, mixture, temp_indel } => {
                let v = mixfrag_indel_score(h, *lambda, *mu, mixture);
                if *temp_indel == 1.0 { v } else { v / *temp_indel }
            }
        }
    }
    /// True iff this is the ordinary base-TKF92 indel (no `indel-pairhmm` factorOverride).  An override
    /// (Electric Monk / MixFrag) makes TS's `factorOverrides.size > 0`, which DISABLES the reattach-weight
    /// carried-CLV fast path (`useFastLogSub`, mcmc-runner.ts:3141) — so the engine must gate on this too,
    /// else it scores the reattach weight's logSub via the fast peel where TS uses the exact peel (a ~1e-14
    /// fast-vs-exact divergence surfaced by the MixFrag chain).
    #[inline]
    pub(crate) fn is_rates(&self) -> bool {
        matches!(self, IndelFactor::Rates { .. })
    }
}

/// The LIKELIHOOD only (`logSub + logIndel`) — the quantity the runner CARRIES as `currentLL`
/// (`ts/mcmc-runner.ts:3967` `evalLL`), SEPARATE from the prior.  This separation is load-bearing
/// for bit-identity: the runner computes `logHR = op + (newLL − currentLL) + (newPrior − currentPrior)`
/// so the prior terms cancel to EXACTLY 0 when unchanged (align/topology) and the sampled prior enters
/// as its own clean delta (param moves).  Folding the prior into the likelihood target — as the old
/// `engine_full_target` did — loses ~1e-14 in the `(L+P)−(L+P)` catastrophic cancellation.
///
// ── §A5 Lemey discrete-trait phylogeography CTMC (ts/phylogeo/trait-ctmc.ts) — NUMERIC CORE ──────────
// An ADDITIVE third likelihood factor: a reversible D-state trait CTMC Felsenstein on ONE trait "column"
// (leaf traits from leafAnnotations; internals marginalised), unit-rate-normalised with the absolute scale
// in `trait.rate` × branch lengths.  The term's logProb carries the PARAM PRIORS (Dir exch + Dir freq +
// Gamma rate + BSSVS); the trait DATA likelihood is a `likelihoodFactorOverride` the runner ADDS to the
// (tempered) target.  This block is the self-contained, cargo-verifiable core + term-op math (bit-faithful
// to the TS by construction, reusing the engine's reversible-Felsenstein primitives); it is
// `#[allow(dead_code)]` until the parent threads it (the invasive part — `engine_likelihood`'s 41 call
// sites gain a trait factor, + the 4 term-op dispatch arms — lands via the build→gate loop, spec in the
// fork report).


/// §A5 diagnostic VALUE export: the trait-CTMC Felsenstein log-likelihood of a history under a trait
/// config — for the direct parity gate vs TS `traitLogLikelihood` on EVOLVED (spliced-topology) histories
/// (the term-op/§A5 gates only exercise the h0 topology). `NaN` on an empty/invalid trait config.
pub fn engine_trait_loglik_impl(d: &HistoryData, trait_json: &str) -> f64 {
    match parse_trait(trait_json) {
        Some(tm) => trait_log_likelihood(&History::from_data(d), &tm),
        None => f64::NAN,
    }
}

/// §A2 INC-3 diagnostic VALUE export: run the branch-site-ω born-only column repair (the
/// `onHistoryProposed` hook) on a GIVEN (old,new) history pair + branch-site wire + base generator q/pi
/// + seed, returning a JSON `{"log_hr": <f64>, "z_patch": [[coordKey, "class"], ...]}` where `log_hr` is
/// the FULL repair Hastings correction INCLUDING the `ℓ_base` subtraction (= TS
/// `branchSiteColumnChangingRepair.logHR`) and `z_patch` is the serialized repaired class map (coord-key →
/// class, sorted by key).  The direct value gate vs TS — the non-vacuous proof of record, independent of
/// the crashing gapped-codon realign kernel (the §A5c-style bisection).  `base_q`/`base_pi` = GY94(ω=1).
pub fn engine_branch_site_repair_probe_impl(
    old: &HistoryData, newd: &HistoryData, bs_wire_json: &str, base_q: &[f64], base_pi: &[f64], seed: u32,
) -> String {
    let rs = match parse_branch_site_omega_json(bs_wire_json) {
        Some(r) => r,
        None => return "{\"err\":\"bad bs wire\"}".to_string(),
    };
    let h = History::from_data(old);
    let h_prime = History::from_data(newd);
    let table = ObsTable::default();
    let mut child = MersenneTwister::new(seed);
    let rep = branch_site_column_changing_repair(&h, &rs, &h_prime, &mut child, &table);
    let l_base_new = log_sub_history(&h_prime, base_q, base_pi, &table);
    let l_base_old = log_sub_history(&h, base_q, base_pi, &table);
    let hook = (rep.l_bs_new - l_base_new) - (rep.l_bs_old - l_base_old) + (rep.rev_seat - rep.fwd_seat);
    let mut pairs: Vec<(&String, usize)> = rep.new_z_map.iter().map(|(k, v)| (k, *v)).collect();
    pairs.sort_by(|a, b| a.0.cmp(b.0)); // deterministic (sorted by coord key)
    let mut z_items = String::new();
    for (i, (k, v)) in pairs.iter().enumerate() {
        if i > 0 {
            z_items.push(',');
        }
        // serde_json::to_string(k) quotes the key (handles escaping); the class as a JSON string.
        z_items.push_str(&format!("[{},\"{}\"]", serde_json::to_string(k).unwrap(), v));
    }
    let hr_json = if hook.is_finite() { format!("{}", hook) } else { "null".to_string() };
    format!("{{\"log_hr\":{},\"z_patch\":[{}]}}", hr_json, z_items)
}

/// §A0 Seam 1: dispatches through [`SubFactor`]/[`IndelFactor`] so a plugin can override either half.
/// The `sub + indel` association (sub first) is the bit-identity contract; preserve it.
pub(crate) fn engine_likelihood(h: &History, sub: &SubFactor, indel: &IndelFactor, table: &ObsTable, trait_model: Option<&TraitModel>) -> f64 {
    // The trait-CTMC DATA likelihood (ts traitCTMCTerm's `'trait-ctmc'` LikelihoodFactorOverride) is an
    // ADDITIVE third factor on the tempered chain target — it enters `cur_ll`/`new_ll` at EVERY call site
    // (all 40 are chain-target computations), so a tree/bl/align move's accept tracks its tree/bl
    // dependence.  `None` (no trait model) ⇒ +0 exactly ⇒ byte-identical to the pre-trait engine.
    sub.log_sub(h, table) + indel.log_indel(h) + trait_model.map_or(0.0, |tm| trait_log_likelihood(h, tm))
}

/// \u{2605}\u{2605} **THE CHAIN'S TARGET** \u{2014} the ONE quantity `cur_ll` carries, dispatched on the RESIDENT
/// OWNER.  A term-op arm that mutates a factor OUTSIDE the owner's two (today: the \u{a7}A5 trait model) must
/// re-score through this, never through [`engine_likelihood`].
///
/// \u{26d4}\u{26d4} **[`engine_likelihood`] IS NOT THIS FUNCTION, and conflating them is a measured defect.**  For a
/// BOTH-FACTOR owner (MixDom / summed-out) the owner REPLACES the substitution and indel factors, so the
/// additive `logSub + logIndel + logTrait` sum is a DIFFERENT QUANTITY from the carried target \u{2014} and
/// writing it into `cur_ll` CLOBBERS the owner target with the base one at the first accepted trait move.
/// That is port-debt **I-21**, measured before this function existed: two unrelated owner targets sat
/// `-2.77996264317232` and `-2.77996264317233` from their references, the same constant to 1e-14.
///
/// \u{26a0} [`EngineState::recompute_cur_ll`] cannot serve either \u{2014} it is ALSO `engine_likelihood`, which is
/// exactly why `run.rs` carries explicit per-owner re-scores after a `--resume` / `RungCarry` restore.
///
/// \u{2714} **Byte-neutral for every pre-I-21 run by construction**: with no owner resident it IS the
/// `engine_likelihood` call it replaces, argument for argument.
#[allow(clippy::too_many_arguments)]
pub(crate) fn chain_target(
    h: &History,
    summed_out: Option<&SummedOutResident>,
    mixdom: Option<&MixDomResident>,
    sub_owner: SubOwnerRef<'_>,
    q: &[f64],
    pi: &[f64],
    mix: MixtureCfg,
    indel_factor: &IndelFactor,
    table: &ObsTable,
    lambda: f64,
    mu: f64,
    r: f64,
    trait_ref: Option<&TraitModel>,
) -> f64 {
    // The two BOTH-FACTOR owners first: each REPLACES the sub+indel pair, so neither reaches
    // `engine_likelihood` at all.  (They are mutually exclusive \u{2014} `check_owner_caps` refuses both at
    // once \u{2014} so the order of these two tests is not load-bearing.)
    if let Some(so) = summed_out {
        return crate::engine::summed_out::summed_out_target(
            h, so, &so.sampled.anc, q, pi, lambda, mu, r, mix.t_sub, trait_ref,
        );
    }
    if let Some(md) = mixdom {
        return crate::engine::mixdom::mixdom_target(
            h, &md.sampled.params, &md.sampled.psi, &md.cfg.leaf_names, table, mix.t_sub, trait_ref,
        );
    }
    engine_likelihood(h, &sub_owner.sub_factor(q, pi, mix), indel_factor, table, trait_ref)
}

/// GTR prior arguments `(exch, freq, a_rho, b_rho, a_pi)` for [`engine_prior`]; `None` ⇒ no GTR term
/// (contributes +0 exactly).  A borrowed view so a GTR arm can pass the PROPOSED exch/freq for `newPrior`
/// and the resident ones for `curPrior` without a clone of the model.
pub(crate) type GtrPriorArgs<'a> = Option<(&'a [f64], &'a [f64], f64, f64, f64)>;

/// ⛔⛔ **NOT THE ACCEPT PATH'S FOLD ANY MORE — see [`PriorTerms`].**  Phase 4 replaced every accept-path
/// use of this function with the term REGISTRY, because the subtotal it returns forces each caller to
/// re-spell the rest of the fold (`engine_prior(…) + owner + …`), which is how the order came to be written
/// in eight places with five of them disagreeing.  Two surviving callers, both DECLARED in
/// `prior_fold_guards::the_prior_fold_is_written_in_exactly_two_declared_places`:
///
/// 1. **`EngineState::current_log_target`** — a documented SUBSET readout that deliberately omits the
///    owner/Mode-2 families; it is not a `sumPrior` and does not claim to be.
/// 2. **`slice_branch_move`'s `gtilde` slice density** (`topology/moves.rs`) — likewise a SUBSET, and the
///    reference's counterpart is not the full prior either.
///
/// ⛔⛔ **THIS LIST USED TO NAME A THIRD, AND IT WAS STALE — corrected 2026-12-21 (port-debt B-1).**  It
/// read: *"1. The reattach-family WEIGHT prior (`topology/moves.rs`, 16 sites) — the SECOND fold, whose
/// shape is `E(bl folded IN) + (T + O)` … DEFERRED-BY-NAME as plan row W6.A-9b / §A5g."*  **I8b moved all
/// fifteen of those sites onto `full_prior_from_param` and §A5g is CLOSED** — `timetree/dispatch.rs`
/// says so in as many words — but this doc was not moved with the code.  Pattern 8, and the two comments
/// contradicted each other for three days.  ✔ VERIFIED by measurement rather than by reading: of the
/// eight `engine_prior` mentions left in `topology/moves.rs`, SEVEN are comments and the ONE live call is
/// `slice_branch_move`'s `gtilde` — i.e. exactly the declared subset above, not a sixteenth weight site.
///
/// What it computes: the substitution/indel/branch-length subtotal in the CLI `priorTerms` order
/// gtr → gamma(α) → invariable(β) → indel-rates → gy94 → branch-length.  f64 addition is non-associative,
/// so a 3+-substitution-family model (notably GTR+I+G) needs THIS grouping — `(gtr+α)+β`, NOT the earlier
/// `(β+α)+gtr` (task #83).  ⚠ Its `gy94` position is the PRE-phase-4 one: the reference registers
/// `goldmanYangKaKs` at :784, i.e. AFTER `mixfragSampling` (:739), which this subtotal does not carry.  Each
/// absent term is +0 (exact).  Does NOT depend on the generator q/π — only on the history (bl) + the params.
pub(crate) fn engine_prior(
    h: &(impl HistoryRead + ?Sized), lambda: f64, mu: f64, r: f64,
    bl_prior_rate: Option<f64>, indel_prior_h: Option<(f64, f64)>, sub: SubModel, gtr: GtrPriorArgs, gy94: Gy94PriorArgs,
) -> f64 {
    let gtr_prior = match gtr {
        None => 0.0,
        Some((e, f, ar, br, ap)) => gtr_full_prior(e, f, ar, br, ap),
    };
    // The +Γ (gamma shape α) and +I (invariable p_inv β) priors, kept SEPARATE so the full sum below
    // folds them in the exact CLI `priorTerms` registration order.  run-analysis.ts registers the
    // substitution priors as: gtr → gamma(α) → invariable(β) → indel → [one substitution-owner / gy94]
    // → bl.  f64 addition is non-associative, so a model with 3+ simultaneously-active substitution
    // families — notably GTR+I+G, the commonest empirical nucleotide model — needs THIS grouping to be
    // bit-identical to runMCMC's `sumPrior` left-fold.  (An earlier (β+α)+gtr grouping diverged ~1e-15
    // from the CLI's (gtr+α)+β; see task #83.)  Two-family reorderings stay bit-identical by IEEE
    // addition commutativity, so this is byte-neutral for every ≤2-substitution-family config.
    let (alpha_prior, beta_prior) = match sub.moves {
        Some(sm) => (
            if sm.has_gamma { log_alpha_prior_exp(sub.mix.gamma_alpha, sm.alpha_prior_rate) } else { 0.0 },
            if sm.has_invariable { log_beta_density(sub.mix.p_inv, sm.beta_a, sm.beta_b) } else { 0.0 },
        ),
        None => (0.0, 0.0),
    };
    // GY94 sits in the substitution-owner slot (registered AFTER indel in the CLI order); mutually
    // exclusive with GTR (both own the substitution generator) ⇒ at most one of gtr_prior/gy94_prior
    // is non-zero, so GTR's leading position and GY94's post-indel position never both bind at once.
    let gy94_prior = match gy94 {
        None => 0.0,
        Some((om, ka, osh, ort, ksh, krt, sk)) => gy94_full_prior(om, ka, osh, ort, ksh, krt, sk),
    };
    gtr_prior + alpha_prior + beta_prior + log_indel_rates_prior(lambda, mu, r, indel_prior_h) + gy94_prior + log_bl_prior(h, bl_prior_rate)
}


// ─────────────────────────────────────────────────────────────────────────────────────────────────
// ★★ PHASE 4 (option (a)) — THE PRIOR-TERM REGISTRY, AND THE ONE FOLD OVER IT
// ─────────────────────────────────────────────────────────────────────────────────────────────────

/// One f64 slot per prior term the reference registers, **in `ts/run-analysis.ts`'s `pushTerm`
/// REGISTRATION ORDER**, folded in exactly ONE place: [`PriorTerms::fold_to_bl`] (and its
/// history-aware wrapper `full_prior_from_param`, which appends the branch-length, trait and
/// Mode-2 slots).
///
/// ⛔ **THE ORDER IS A TRANSCRIPTION OF THE REFERENCE, NOT A CHOICE.**  TS `sumPrior` is a flat
/// left-associative reduce over `priorTerms`, and f64 `+` is not associative, so the engine's prior
/// agrees bit-for-bit only if it accumulates the SAME terms in the SAME order.  The slot order below
/// is the `pushTerm` call order (line numbers are `ts/run-analysis.ts` at the time of writing — the
/// ORDER is what matters, not the lines):
/// ```text
///   gtrBlockGibbs            650  gtr
///   gammaIidRateMixture      656  gamma_alpha
///   invariableSites          661  invariable
///   indelRates               685  indel_rates
///   electricMonk             696  (indel factor ≡ 0; registers NO param prior ⇒ no slot)
///   mixfrag                  714  (FIXED mixture; registers NO param prior ⇒ no slot)
///   mixfragSampling          739  mixfrag
///   cMixtureBlockGibbs       767 ├─ sub_owner   The substitution OWNERS.  They are MUTUALLY EXCLUSIVE
///   goldmanYangKaKs          784 │  gy94        (the substitution-owner census refuses two), so at
///   codonSiteOmega           802 │              most one of this block is non-zero and their order
///   mutSel                   840 │              AMONG THEMSELVES is unobservable ⇒ they share one
///   mutSelSites              877 │              slot, placed at the block's first registration.
///   partitionRate            902 │              ⚠ GY94 IS ONE OF THEM, registered HERE — AFTER
///   raser                    930 │              mixfrag.  The engine used to fold it inside
///   raserPerSite             945 │              `engine_prior`, i.e. BEFORE mixfrag; it keeps its own
///   branchOmega              970 │              adjacent slot only because its builder takes a
///   branchSiteOmega          995 ┘              different argument tuple.
///   mixdom / mixdomTrain    1036  mixdom
///   columnCRPCap2           1088  (an owner ⇒ `sub_owner`)
///   columnDynfield          1174  (omitted from the port by standing owner directive)
///   catPoisson              1195  (an owner ⇒ `sub_owner`)
///   exponentialBranchLength 1220  ← a function of the HISTORY, so it is NOT a field: the fold takes
///                                   the history and computes `log_bl_prior` AT THIS SLOT.
///   tabulatedLikelihood     1233  (registers no param prior)
///   traitCTMC               1246  trait_ctmc
///   [tree prior / clock / calibration / tip-date]  1398+  ← `mode2_log_prior_onto`, folded on last
/// ```
///
/// ★ **WHY A STRUCT OF SLOTS RATHER THAN A PRE-FOLDED SCALAR.**  A param move changes exactly ONE
/// term and needs the whole prior re-folded with that term swapped.  With a scalar subtotal each arm
/// had to RE-SPELL the fold (`engine_prior(…proposed…) + owner_prior`), which is how the order came
/// to be written at 184 call sites in **eight different spellings** — five of which disagreed:
/// `log_prior_full` folded mixfrag AFTER mixdom, the accept arms folded it INTO the owner term,
/// `apply_score_accept` omitted mixfrag and mixdom entirely, `apply_score_accept_mixdom` omitted
/// trait, and `realign_prior_delta` omitted owner/mixfrag/mixdom.  ✔ The arm-vs-readout pair was
/// MEASURED divergent: 9 of 200 iterations, worst 1.776e-15, on
/// `--sample-mixfrag --sample-raser --sample-indel`.  An arm now writes
/// `let mut t = prior_terms; t.gtr = <proposed>;` and re-folds — it cannot re-order anything,
/// because there is nothing to re-order.
///
/// ⚠ The slots a term does not occupy are literal `0.0`, so an absent family is an exact `+0.0` at
/// its own position and the fold is unchanged for every configuration that does not activate it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct PriorTerms {
    /// `gtrBlockGibbs` — the GTR exchangeability/frequency Dirichlet+Gamma prior.
    pub(crate) gtr: f64,
    /// `gammaIidRateMixture` — the +Γ shape α Exp prior.
    pub(crate) gamma_alpha: f64,
    /// `invariableSites` — the +I p_inv Beta prior.
    pub(crate) invariable: f64,
    /// `indelRates` — the TKF92 (λ,μ,r) prior.
    pub(crate) indel_rates: f64,
    /// `mixfragSampling` — the sampled MixFrag mixture's Dirichlet prior.  ⚠ Registered BEFORE every
    /// substitution owner; the engine folded it after (or into) the owner until phase 4.
    pub(crate) mixfrag: f64,
    /// The resident substitution owner's prior (cmixture / codon-site-ω / mutsel / mutsel-sites /
    /// partition / raser / raser-per-site / branch-ω / branch-site-ω / tkfdp / cat) — mutually
    /// exclusive by the substitution-owner census, so one slot.  Sits at `cMixtureBlockGibbs`'s
    /// position (:767), the block's first registration.
    pub(crate) sub_owner: f64,
    /// `goldmanYangKaKs` (:784) — the GY94 ω/κ prior.  Also a substitution owner, so it is mutually
    /// exclusive with `sub_owner` and their relative order is unobservable; it keeps its own slot only
    /// because its builder takes a different argument tuple.
    pub(crate) gy94: f64,
    /// `mixdom` / `mixdomTrain` — the MixDom param prior.
    pub(crate) mixdom: f64,
    /// `traitCTMC` — the §A5 phylogeography param prior.  Folded AFTER the branch-length slot.
    pub(crate) trait_ctmc: f64,
}

impl PriorTerms {
    /// The registry fold UP TO (not including) the branch-length slot — one flat left-associative
    /// accumulation in registration order.  ⛔ This expression, and `full_prior_from_param`'s
    /// continuation of it, are the ONLY places the prior's fold order is written.
    #[inline]
    pub(crate) fn fold_to_bl(&self) -> f64 {
        self.gtr + self.gamma_alpha + self.invariable + self.indel_rates + self.mixfrag + self.sub_owner + self.gy94 + self.mixdom
    }

    // ── The one-slot SWAPS a param arm uses ────────────────────────────────────────────────────────
    // A param move changes exactly ONE term, so its `newPrior` is the resident registry with that
    // slot replaced.  `PriorTerms` is `Copy`, so each of these is a value update, not a rebuild — and
    // crucially the arm never touches the fold, so it cannot get the order wrong.
    #[inline] pub(crate) fn with_gtr(mut self, v: f64) -> Self { self.gtr = v; self }
    #[inline] pub(crate) fn with_indel_rates(mut self, v: f64) -> Self { self.indel_rates = v; self }
    #[inline] pub(crate) fn with_mixfrag(mut self, v: f64) -> Self { self.mixfrag = v; self }
    #[inline] pub(crate) fn with_sub_owner(mut self, v: f64) -> Self { self.sub_owner = v; self }
    #[inline] pub(crate) fn with_gy94(mut self, v: f64) -> Self { self.gy94 = v; self }
    #[inline] pub(crate) fn with_mixdom(mut self, v: f64) -> Self { self.mixdom = v; self }
    #[inline] pub(crate) fn with_trait(mut self, v: f64) -> Self { self.trait_ctmc = v; self }
    /// Re-derive BOTH rate-mixture slots (`gammaIidRateMixture` α and `invariableSites` p_inv) from a
    /// proposed [`SubModel`] — the +Γ α-slide and +I p_inv-slide arms' swap.  Both are recomputed because
    /// the two densities read the same `SubModel`, and recomputing the unchanged one reproduces its
    /// resident value exactly (the same expression, the same inputs).
    #[inline]
    pub(crate) fn with_sub_mix(mut self, sub: SubModel) -> Self {
        let (a, b) = sub_mix_prior_slots(sub);
        self.gamma_alpha = a;
        self.invariable = b;
        self
    }
}

/// The (`gammaIidRateMixture`, `invariableSites`) slot pair for a given [`SubModel`] — `(0.0, 0.0)`
/// when the chain declares no rate-mixture moves, so an absent family is a literal `+0.0` at its slot.
#[inline]
pub(crate) fn sub_mix_prior_slots(sub: SubModel) -> (f64, f64) {
    match sub.moves {
        Some(sm) => (
            if sm.has_gamma { log_alpha_prior_exp(sub.mix.gamma_alpha, sm.alpha_prior_rate) } else { 0.0 },
            if sm.has_invariable { log_beta_density(sub.mix.p_inv, sm.beta_a, sm.beta_b) } else { 0.0 },
        ),
        None => (0.0, 0.0),
    }
}

/// Build the registry from the resident (or proposed) parameters: the per-term values, each at its
/// own slot, with no folding.  The four engine-family slots reuse the same density functions
/// [`engine_prior`] calls, so a term's VALUE is unchanged by phase 4 — only its POSITION in the fold.
#[allow(clippy::too_many_arguments)]
pub(crate) fn prior_terms_from_params(
    lambda: f64, mu: f64, r: f64, indel_prior_h: Option<(f64, f64)>, sub: SubModel,
    gtr: GtrPriorArgs, gy94: Gy94PriorArgs, mixfrag: f64, sub_owner: f64, mixdom: f64, trait_ctmc: f64,
) -> PriorTerms {
    let (gamma_alpha, invariable) = sub_mix_prior_slots(sub);
    PriorTerms {
        gtr: gtr_prior_slot(gtr),
        gamma_alpha,
        invariable,
        indel_rates: log_indel_rates_prior(lambda, mu, r, indel_prior_h),
        mixfrag,
        sub_owner,
        gy94: gy94_prior_slot(gy94),
        mixdom,
        trait_ctmc,
    }
}

/// The `gtrBlockGibbs` slot's value for a given set of GTR prior args — `None` ⇒ the term is absent
/// ⇒ a literal `0.0` at its own position in the fold.  Extracted so a GTR arm can build the PROPOSED
/// slot value with the same expression the resident registry uses.
#[inline]
pub fn gtr_prior_slot(gtr: GtrPriorArgs) -> f64 {
    match gtr {
        None => 0.0,
        Some((e, f, ar, br, ap)) => gtr_full_prior(e, f, ar, br, ap),
    }
}

/// The `goldmanYangKaKs` slot's value — the GY94 sibling of [`gtr_prior_slot`].
#[inline]
pub(crate) fn gy94_prior_slot(gy94: Gy94PriorArgs) -> f64 {
    match gy94 {
        None => 0.0,
        Some((om, ka, osh, ort, ksh, krt, sk)) => gy94_full_prior(om, ka, osh, ort, ksh, krt, sk),
    }
}

/// Standard-normal variate by Box-Muller, byte-identical to `ts/substmodels/indel-rates.ts
/// sampleNormal`: `u1 = max(1e-300, rng())`, `u2 = rng()`, `√(−2 ln u1)·cos(2π u2)` (the
/// `ln`/`cos` are the same wasm `libm` `detmath` binds to ⇒ bit-identical under WASM).
pub fn sample_normal(rng: &mut MersenneTwister) -> f64 {
    let u1 = rng.random().max(1e-300);
    let u2 = rng.random();
    (-2.0 * u1.dln()).sqrt() * (2.0 * std::f64::consts::PI * u2).dcos()
}

/// Standard-normal by Box-Muller, byte-identical to `ts/mcmc-runner.ts standardNormal` — the
/// reattachMTM/pendant generator, DISTINCT from `sample_normal` (indel): it RESAMPLES `u` until
/// `u > 0` (a `while` loop consuming extra rng draws on the u=0 case MT19937 can produce, ~1/2³²)
/// rather than clamping to 1e-300, so its rng budget differs from `sample_normal` on that draw.
/// Never conflate the two — the pendant multiplier MUST use this.
pub(crate) fn standard_normal<R: FnMut() -> f64>(rng: &mut R) -> f64 {
    let mut u = rng();
    while u <= 0.0 {
        u = rng();
    }
    (-2.0 * u.dln()).sqrt() * (2.0 * std::f64::consts::PI * rng()).dcos()
}

/// Port of `ts/mcmc-runner.ts logNormalMultiplierSample`: `source·exp(σ·standard_normal())` — the
/// reattachMTM resampled-pendant proposal (`ℓ_mx = ℓ_jx·exp(σ·N)`).  1 pendant draw (via standard_normal).
pub(crate) fn log_normal_multiplier_sample<R: FnMut() -> f64>(rng: &mut R, source: f64, sigma: f64) -> f64 {
    source * (sigma * standard_normal(rng)).dexp()
}

/// Port of `ts/mcmc-runner.ts logNormalMultiplierLogDensity`: `log q(target | source)` for
/// `target = source·exp(σ·N)` (⇒ `log target ∼ N(log source, σ)`, carrying the `−log target`
/// Jacobian).  `−∞` on a non-positive length (out of support).
pub(crate) fn log_normal_multiplier_log_density(target: f64, source: f64, sigma: f64) -> f64 {
    if !(target > 0.0) || !(source > 0.0) {
        return NEG_INF;
    }
    let z = (target.dln() - source.dln()) / sigma;
    -target.dln() - sigma.dln() - 0.5 * (2.0 * std::f64::consts::PI).dln() - 0.5 * z * z
}

/// Validation entry: the logNormal-multiplier pendant sample (fresh MT19937 `seed`) + its reverse
/// log-density, for a bit-check vs TS `logNormalMultiplierSample`/`logNormalMultiplierLogDensity`.
pub fn engine_log_normal_multiplier(source: f64, sigma: f64, target: f64, seed: u32) -> String {
    let mut rng = MersenneTwister::new(seed);
    let sampled = log_normal_multiplier_sample(&mut || rng.random(), source, sigma);
    let density = log_normal_multiplier_log_density(target, source, sigma);
    format!("{{\"sampled\":{sampled:?},\"density\":{density:?}}}")
}

/// The INITIAL log-space slide width for every indel axis (`ts/substmodels/indel-rates.ts`
/// `kappaSigma`/`rateSigma`/`rSigma` default 0.3).  σ is ADAPTED per axis by [`EngineState::step`]
/// (the iter-99 finalise, even at burnIn=0 — see that method); `EngineState.indel_sigma` holds the
/// live per-axis widths.  `burnIn>0`'s multiple adaptations are DEFERRED (no burnIn param).
pub const SIGMA_INDEL: f64 = 0.3;

/// One decorrelated indel-parameter slide (axis 2 = κ=λ/μ holding μ; 3 = scale λ,μ by
/// `s=e^{σz}`; 4 = r), a port of the three `IndelSlideOperator` `step` strategies.  Returns
/// the proposed `[λ,μ,r]` and the proposal Hastings ratio (the transform Jacobian).
pub fn indel_axis_step(axis: u8, lam: f64, mu: f64, r: f64, z: f64, sigma: f64) -> ([f64; 3], f64) {
    let lg = |x: f64| (x / (1.0 - x)).dln();
    let expit = |y: f64| 1.0 / (1.0 + (-y).dexp());
    match axis {
        2 => {
            let kappa = lam / mu;
            let kn = expit(lg(kappa) + sigma * z);
            // W6.A-13 (#198): the HR in LOGIT space — `1 − κ` is never materialised.  See
            // `numerics::math::kappa_logit_slide_log_hr` for the identity and the measured table.
            ([kn * mu, mu, r], crate::numerics::math::kappa_logit_slide_log_hr(kappa, sigma * z))
        }
        3 => {
            let s = (sigma * z).dexp();
            ([lam * s, mu * s, r], 2.0 * s.dln())
        }
        _ => {
            let rn = expit(lg(r) + sigma * z);
            ([lam, mu, rn], ((rn * (1.0 - rn)) / (r * (1.0 - r))).dln())
        }
    }
}

/// Apply a branch-length change set to `h`, score the LIKELIHOOD (+ the prior DELTA), draw the
/// accept `ln(rng())`, accept iff `ln(u) < hr + (newLL − curLL) + (newPrior − curPrior)`, and
/// REVERT on reject.  Returns `(new_curLL [likelihood], logAccept, accepted)`.  `cur_ll` is the
/// CARRIED likelihood.  Mirrors the runner's `execute` accept exactly (the accept draw comes AFTER
/// the move's own proposal draws).  For treeScale/branchSlide only the branch-length prior differs
/// (others cancel), so `newPrior − curPrior = 0` when `--bl-prior-rate` is absent.
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_score_accept(
    h: &mut History, changes: &[(BranchKey, f64)], hr: f64, cur_ll: f64,
    rng: &mut MersenneTwister,
    // \u{2605}\u{2605} ONE `TargetSpace` REPLACES THE LOOSE `(q, pi, sub, table)`, and that is correctness rather
    // than tidiness.  The four were used at EXACTLY ONE line \u{2014} the `engine_likelihood` call below \u{2014} and
    // three of them were hand-spelled from the CHAIN's resident state (`q`, `pi`, `sub.mix`) while the
    // fourth (`table`) came from the target space.  Two spellings of one fact, agreeing by coincidence.
    // \u{26d4} It went wrong the moment `--final-target` \u{d7} a rate mixture made them differ: the swap model is
    // peeled SINGLE-CLASS while the chain carries a live `--gamma`/`--invariable` mixture, so a branch-length
    // accept wrote a MIXTURE-FOLDED `cur_ll` for a target that does not see the mixture.  Taking the space
    // makes that unrepresentable \u{2014} there is no longer a loose mixture in scope to pass by mistake.
    space: TargetSpace,
    bl_prior_rate: Option<f64>, caps: CapCfg,
    indel_factor: &IndelFactor, owner: SubOwnerRef, prior_terms: PriorTerms,
    trait_ref: Option<&TraitModel>) -> (f64, f64, bool) {
    let old: Vec<(BranchKey, f64)> = changes.iter().map(|&(bk, _)| (bk, *h.branch_length.get(&bk).unwrap())).collect();
    // ★★ PHASE 4 (option (a)): the prior is THE registry fold ([`full_prior_from_param`]), on the resident
    // terms — a branch-length move changes only the history, so every slot is constant and only the
    // `exponentialBranchLength` slot (computed from `h` inside the fold) moves.
    // ⛔ This site used to spell the fold out inline as `engine_prior + owner_prior + bl + trait_c`, which
    // OMITTED the `mixfragSampling` and `mixdom` slots entirely.  Both are constant across a bl move, so
    // they cancel ANALYTICALLY — but a shared addend changes the f64 fold SEED, so `(a+M)−(b+M) ≠ a−b`:
    // the **Class-E** pattern this file's own comment states for `owner_prior` and W6.A-9 fixed for
    // `trait_prior`, left unfixed for mixfrag.  Reachable: MixFrag owns the INDEL factor and composes with
    // every substitution owner, so `--sample-mixfrag` + a bl move is an ordinary configuration.
    // Mode-2: `None` — treeScale/branchSlide are Mode-1 builtins (the dated movers replace them), exactly
    // as before.
    let cur_prior = full_prior_from_param(prior_terms, bl_prior_rate, h, None);
    for &(bk, nl) in changes {
        h.branch_length.insert(bk, nl);
    }
    // codon-site-ω re-scores the per-column ω-mixture (the branch-length change shifts every grid cell's
    // ColumnLLCache); else the ordinary folded generator.
    let new_ll =
        engine_likelihood(h, &owner.sub_factor(space.q(), space.pi(), space.mix()), indel_factor, space.table(), trait_ref);
    let new_prior = full_prior_from_param(prior_terms, bl_prior_rate, h, None);
    // ⛔ β is NOT applied here any more.  It used to scale the TOTAL likelihood at this one site
    //    (and its two siblings), which tempered the INDEL model and reached only treeScale /
    //    branchSlide / the term-op arm — so a rung at β<1 mixed kernels reversible w.r.t. DIFFERENT
    //    laws.  β is now the `'sub'` temperature on `mix.t_sub` (`engine/run.rs`), applied inside
    let log_accept = hr + (new_ll - cur_ll) + (new_prior - cur_prior);
    let accept_draw = rng.random().dln();
    // treeScale/branchSlide change only branch lengths ⇒ respectsLengthCap can trip only on the
    // branch-length cap (seqLen unchanged); applied post-accept exactly as the runner does.
    let accepted = kernel_accept(accept_draw, log_accept, &h, &caps);
    let new_cur = if accepted {
        new_ll
    } else {
        for &(bk, ol) in &old {
            h.branch_length.insert(bk, ol);
        }
        cur_ll
    };
    (new_cur, log_accept, accepted)
}

/// The MixDom (slice 2b) branch-length accept for treeScale/branchSlide: identical to
/// [`apply_score_accept`] except the TARGET `new_ll` is the ordered forward
/// `mixdom_forward_logz_ordered(H, ψ)` (ψ unchanged — a branch-length change does not touch homology/
/// ordering), not base TKF92.  `hr` is the proposal Jacobian/Q-ratio; the prior delta is `engine_prior`
/// (bl-prior only — MixDom's sub is trivial, no indel-rate prior) matching the runner's `priorLogProb`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_score_accept_mixdom(
    h: &mut History, changes: &[(BranchKey, f64)], hr: f64, cur_ll: f64,
    rng: &mut MersenneTwister, md: &MixDomResident, prior_terms: PriorTerms,
    bl_prior_rate: Option<f64>, caps: CapCfg, table: &ObsTable, t_sub: f64,
    trait_ref: Option<&TraitModel>,
) -> (f64, f64, bool) {
    let old: Vec<(BranchKey, f64)> = changes.iter().map(|&(bk, _)| (bk, *h.branch_length.get(&bk).unwrap())).collect();
    // CLI order: mixdomTrain (owns the sub factor, registered ~975) BEFORE exponentialBranchLength (bl, 1159).
    // engine_prior(bl=None) is 0 here (MixDom's sub is trivial — no gtr/α/β/indel/gy94), then the OWNER prior
    // (mixdom_param_prior) seeds the fold, then bl is appended LAST — matching TS's flat sumPrior
    // (0 + paramPrior) + bl.  Omitting paramPrior left the bl delta seeded by 0, diverging ~1e-13 from TS's
    // paramPrior-seeded fold on every accepted bl move (#88 — same prior-sum class as #83).
    // ★★ PHASE 4: the one registry fold (`mixdom` slot + bl at its own position).  ⛔ It used to spell
    // `engine_prior + mixdom_param_prior + bl` inline and OMIT the trait slot, which `full_prior_from_param`
    // folds after bl — the same Class-E omission as its sibling above.
    let cur_prior = full_prior_from_param(prior_terms, bl_prior_rate, h, None);
    for &(bk, nl) in changes {
        h.branch_length.insert(bk, nl);
    }
    let new_ll = crate::engine::mixdom::mixdom_target(h, &md.sampled.params, &md.sampled.psi, &md.cfg.leaf_names, table, t_sub, trait_ref);
    let new_prior = full_prior_from_param(prior_terms, bl_prior_rate, h, None);
    // ⛔ β is NOT applied here any more.  It used to scale the TOTAL likelihood at this one site
    //    (and its two siblings), which tempered the INDEL model and reached only treeScale /
    //    branchSlide / the term-op arm — so a rung at β<1 mixed kernels reversible w.r.t. DIFFERENT
    //    laws.  β is now the `'sub'` temperature on `mix.t_sub` (`engine/run.rs`), applied inside
    let log_accept = hr + (new_ll - cur_ll) + (new_prior - cur_prior);
    let accept_draw = rng.random().dln();
    let accepted = kernel_accept(accept_draw, log_accept, &h, &caps);
    let new_cur = if accepted {
        new_ll
    } else {
        for &(bk, ol) in &old {
            h.branch_length.insert(bk, ol);
        }
        cur_ll
    };
    (new_cur, log_accept, accepted)
}

/// CO-3 summed-out-MSA branch-length accept for treeScale/branchSlide: identical to `apply_score_accept_mixdom`
/// except the TARGET `new_ll` is `ell(h, anc)` (the summed-out sequence target; anc UNCHANGED — a bl move does
/// not touch homology) and there is NO owner param prior (the summed-out term's `logProb ≡ 0`).  `engine_prior`
/// with a trivial `sub` + no gtr/gy94/indel is 0 here; only the bl-prior moves (appended LAST, CLI order).
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_score_accept_summed_out(
    h: &mut History, changes: &[(BranchKey, f64)], hr: f64, cur_ll: f64,
    rng: &mut MersenneTwister, so: &SummedOutResident, prior_terms: PriorTerms, q: &[f64], pi: &[f64], lambda: f64, mu: f64, r: f64,
    bl_prior_rate: Option<f64>, caps: CapCfg, t_sub: f64,
    trait_ref: Option<&TraitModel>,
) -> (f64, f64, bool) {
    let old: Vec<(BranchKey, f64)> = changes.iter().map(|&(bk, _)| (bk, *h.branch_length.get(&bk).unwrap())).collect();
    // ★★ PHASE 4: the one registry fold.  (The summed-out term's own `logProb ≡ 0`, so its owner slot is 0.)
    let cur_prior = full_prior_from_param(prior_terms, bl_prior_rate, h, None);
    for &(bk, nl) in changes {
        h.branch_length.insert(bk, nl);
    }
    let new_ll = crate::engine::summed_out::summed_out_target(h, so, &so.sampled.anc, q, pi, lambda, mu, r, t_sub, trait_ref);
    let new_prior = full_prior_from_param(prior_terms, bl_prior_rate, h, None);
    // ⛔ β is NOT applied here any more.  It used to scale the TOTAL likelihood at this one site
    //    (and its two siblings), which tempered the INDEL model and reached only treeScale /
    //    branchSlide / the term-op arm — so a rung at β<1 mixed kernels reversible w.r.t. DIFFERENT
    //    laws.  β is now the `'sub'` temperature on `mix.t_sub` (`engine/run.rs`), applied inside
    let log_accept = hr + (new_ll - cur_ll) + (new_prior - cur_prior);
    let accept_draw = rng.random().dln();
    let accepted = kernel_accept(accept_draw, log_accept, &h, &caps);
    let new_cur = if accepted {
        new_ll
    } else {
        for &(bk, ol) in &old {
            h.branch_length.insert(bk, ol);
        }
        cur_ll
    };
    (new_cur, log_accept, accepted)
}

#[derive(Serialize)]
pub struct MoveTraceRecord {
    /// 0 = treeScale, 1 = branchSlide, 2 = indelKappaSlide, 3 = indelRateScale, 4 = indelRSlide.
    pub move_type: u8,
    pub log_hr: f64,
    pub accepted: bool,
}

/// The indel-rate move config (`ts/substmodels/indel-rates.ts indelRatesPrior`): the λ-prior
/// rate `h` (the term is scored + its 3 slides join the selection pool iff present) + the
/// per-axis selection weights.  Slide widths START at [`SIGMA_INDEL`] and ADAPT per axis (the
/// iter-99 finalise in [`EngineState::step`], even at burnIn=0).  `kappaRange` fixed to the
/// default `[0,1]` in v1.
#[derive(Clone, Copy)]
pub struct IndelMoveCfg {
    pub h: f64,
    /// `--indel-kappa-max`: upper bound of the `U(0,kappa_max)` prior on κ=λ/μ (0<kappa_max≤1; the process
    /// needs μ>λ i.e. κ<1 for a finite equilibrium length).  Default 1.0 = full natural support ⇒
    /// byte-identical to the pre-flag path (support κ<1, `logKNorm=ln(1)=0`).  Port of TS `kappaRange=[0,k]`.
    pub kappa_max: f64,
    pub w_kappa: f64,
    pub w_rate: f64,
    pub w_r: f64,
}

/// ★ **W6.A-9's byte-neutrality rests on this, and it lives one file away from the claim.**
///
/// `full_prior_from_param` and `apply_score_accept` both append `+ trait_c` to a subtotal whose
/// right-most addend is `log_bl_prior(...)`.  With no trait model `trait_c == +0.0`, and `x + 0.0 == x`
/// bit-exactly for every f64 EXCEPT `-0.0` (`(-0.0) + (+0.0) == +0.0`, a different bit pattern) and a
/// signalling NaN (which Rust arithmetic never mints).  A sum is `-0.0` only when BOTH addends are, so the
/// subtotal cannot be `-0.0` provided `log_bl_prior` never is — which is what this pins.
///
/// ⛔ It is not decoration: `log_prior_full` escapes the engine into `logPriors[]`, and Rust formats
/// `-0.0` as `-0`, so a sign-of-zero flip is an OBSERVABLE byte difference in a shipped artifact, not a
/// no-op.  Change the accumulator's seed below from `0.0` to something that can be `-0.0`, or reorder the
/// fold in `full_prior_from_param` so `trait_c` follows a term that can be `-0.0`, and this fails.
#[cfg(test)]
mod bl_prior_zero_sign_tests {
    use super::*;

    /// `x + 0.0 != x` bitwise for exactly `-0.0` among the finite values — the premise of the pin.
    #[test]
    fn adding_positive_zero_is_bit_neutral_except_for_negative_zero() {
        for x in [1.0f64, -1.0, 0.0, f64::INFINITY, f64::NEG_INFINITY, f64::MIN_POSITIVE, -f64::MIN_POSITIVE] {
            assert_eq!((x + 0.0).to_bits(), x.to_bits(), "x + 0.0 must be bit-neutral for {x}");
        }
        // The one finite counterexample, stated as a FACT so the doc above cannot drift back to the
        // false "bit-exact for every finite p" form.
        assert_ne!(((-0.0f64) + 0.0).to_bits(), (-0.0f64).to_bits());
        assert_eq!(((-0.0f64) + 0.0).to_bits(), 0.0f64.to_bits());
    }

    /// The load-bearing invariant: `log_bl_prior` never returns `-0.0`, on ANY path.
    #[test]
    fn log_bl_prior_never_returns_negative_zero() {
        let neg_zero = (-0.0f64).to_bits();
        let mk = || History {
            tree: Default::default(), branch_length: Default::default(),
            seq_len: Default::default(), seqs: Default::default(), pairwise: Default::default(),
        };
        // (1) the `None` path — a literal `+0.0`.
        let h = mk();
        assert_ne!(log_bl_prior(&h, None).to_bits(), neg_zero, "the rate=None path must return +0.0");
        assert_eq!(log_bl_prior(&h, None).to_bits(), 0.0f64.to_bits());
        // (2) the empty-branch-set path — the `+0.0` seed, returned untouched.
        assert_ne!(log_bl_prior(&h, Some(1.0)).to_bits(), neg_zero, "the empty-tree path must return +0.0");
        // (3) a real sum that lands exactly on zero: with rate = 1, each term is `ln(1) - 1*ell = -ell`,
        //     so a single branch of length 0 would give -0.0 — except ell must be > 0, which the guard
        //     enforces by returning -inf.  Walk a spread of rates/lengths and assert none is -0.0.
        for rate in [1e-6f64, 0.5, 1.0, 2.0, 1e6] {
            for ell in [1e-12f64, 1.0, 1.0 / rate, 1e9] {
                let mut hh = mk();
                hh.branch_length.insert(crate::tree::make_branch_key(0, 1), ell);
                let v = log_bl_prior(&hh, Some(rate));
                assert_ne!(v.to_bits(), neg_zero, "log_bl_prior returned -0.0 at rate={rate} ell={ell}");
            }
        }
    }
}

// ============================================================================
// ★★ W12 port of `ts/__tests__/electric-monk-felsenstein.test.ts`.
//
// ✔ MEASURED: `engine_log_indel` has **ZERO test callers** repo-wide (one production site,
// `wasm_api.rs:2108`), and `IndelFactor::ConstantZero` has **zero value-level coverage** — the only
// test references to it are the SOURCE-TEXT guards in `state.rs mod factor_source_guards`, which
// assert that every `engine_likelihood` call site READS the resident factor. Those are valuable and
// orthogonal: they say the right factor is consulted, never that `ConstantZero` scores 0.
//
// ⚠ The TS suite's `makeTargetLogLikelihood` has no single-function counterpart — the composed target
// is assembled across `SubFactor::log_sub` + `IndelFactor::log_indel` and totalled in
// `EngineState::recompute_cur_ll`. ⇒ the port drives the two FACTORS, which is where the override
// lives, rather than inventing a wrapper that does not exist.
// ============================================================================
#[cfg(test)]
mod electric_monk_indel_tests {
    use super::*;
    use crate::engine::{HistoryData, PairwiseData};

    /// Two leaves under a root, with a GAP: leaf 1 is one residue shorter, so the alignment has a real
    /// indel to score and `logIndel` is not trivially zero for the wrong reason.
    fn gapped_pair() -> HistoryData {
        HistoryData {
            edges: vec![[0, 2], [1, 2]],
            branch_length: vec![(0, 2, 0.4), (1, 2, 0.6)],
            seq_len: vec![(0, 4), (1, 3), (2, 4)],
            seqs: vec![(0, vec![0, 1, 2, 3]), (1, vec![0, 1, 3])],
            pairwise: vec![
                PairwiseData { lo: 0, hi: 2, pairs: vec![[0, 0], [1, 1], [2, 2], [3, 3]] },
                // leaf 1 is MISSING the third column ⇒ a deletion on that branch.
                PairwiseData { lo: 1, hi: 2, pairs: vec![[0, 0], [1, 1], [2, 3]] },
            ],
        }
    }

    /// **TS blocks: "the indel override drops the indel factor: target === pure substitution" and
    /// "indel contribution is provably removed (L_off = L_full − logIndel)".**
    ///
    /// ⛔ The second is the one with content. "Returns 0" is trivially checkable and says nothing about
    /// the composed target; what matters is that turning the override ON removes EXACTLY the base
    /// TKF92 indel term and nothing else — i.e. the substitution half is untouched.
    #[test]
    fn the_constant_zero_override_removes_exactly_the_indel_term() {
        let d = gapped_pair();
        let h = History::from_data(&d);
        let (lambda, mu, r) = (0.03f64, 0.04f64, 0.45f64);

        let rates = IndelFactor::Rates { lambda, mu, r, temp_indel: 1.0 };
        let off = IndelFactor::ConstantZero;

        let full = rates.log_indel(&h);
        let none = off.log_indel(&h);

        assert_eq!(none, 0.0, "ConstantZero scored {none}, not 0");
        assert!(none.to_bits() == 0.0f64.to_bits(), "ConstantZero returned -0.0, not +0.0");

        // ⛔ NON-VACUITY, and the whole point: the term it removes must be SUBSTANTIAL. A fixture with
        //    no indel would make "the override removes the indel term" true of a no-op.
        assert!(full.is_finite(), "the base indel score is non-finite: {full}");
        assert!(
            full < -1.0,
            "the base indel score is {full} — too close to 0 for this test to distinguish an override \
             from an unaltered factor"
        );

        // `L_off = L_full − logIndel`, exactly: the composed target differs by the indel term alone.
        // Expressed over the FACTORS, since the engine has no single `makeTargetLogLikelihood`.
        let (q, pi) = {
            let mut q = vec![0.0f64; 16];
            for i in 0..4 {
                for j in 0..4 {
                    q[i * 4 + j] = if i == j { -1.0 } else { 1.0 / 3.0 };
                }
            }
            (q, vec![0.25f64; 4])
        };
        let sub = SubFactor::Folded { q: &q, pi: &pi, mix: MixtureCfg::trivial() };
        let log_sub = sub.log_sub(&h, &ObsTable::default());
        assert!(log_sub.is_finite() && log_sub < 0.0, "the substitution half is {log_sub}");

        let target_full = log_sub + full;
        let target_off = log_sub + none;

        // ⚠ **BITWISE IS NOT AVAILABLE FOR THIS IDENTITY, and my first version asserted it and failed
        //    by 1 ULP** (−7.956087568653834 vs −7.956087568653835). `(a + b) − b ≠ a` in f64: adding
        //    the indel term and subtracting it back does not restore the bits. This is the same
        //    non-associativity the repo records as the Class-E pattern — a term that cancels
        //    ANALYTICALLY does not cancel in floating point.
        assert!(
            (target_full - full - target_off).abs() < 1e-12,
            "L_off != L_full − logIndel: {target_off} vs {}",
            target_full - full
        );
        // ★ The identity that IS exact, and the stronger one: with the override the composed target is
        //   the substitution half UNCHANGED — not "equal after a round trip", but the same bits.
        //   ⚠ Relies on `log_sub + 0.0 == log_sub` bitwise, which holds for every finite value EXCEPT
        //      −0.0; asserted non-zero just above, so the exception cannot apply here.
        assert_eq!(
            target_off.to_bits(),
            log_sub.to_bits(),
            "adding ConstantZero perturbed the substitution half: {target_off} vs {log_sub}"
        );
        // ★ And the SUBSTITUTION half must be bit-identical with and without the override — the
        //   override owns the indel factor and must not perturb the other one.
        assert_eq!(
            log_sub.to_bits(),
            sub.log_sub(&h, &ObsTable::default()).to_bits(),
            "the substitution factor is not a pure function of its inputs"
        );
    }

    /// **TS block: "no override (undefined / empty config) reproduces base TKF92 bit-exactly".**
    ///
    /// ⛔ The default-off contract. Every golden cell, every `native-cli` byte-identity gate and every
    /// engine test runs with `indel_off` at its `false` default; if `Rates` ever stopped reproducing
    /// the plain TKF92 score, all of them would re-baseline at once.
    #[test]
    fn the_default_indel_factor_is_bit_identical_to_the_plain_tkf92_score() {
        let d = gapped_pair();
        let h = History::from_data(&d);
        for &(lambda, mu, r) in &[(0.03f64, 0.04f64, 0.45f64), (0.01, 0.011, 0.5), (0.1, 0.2, 0.0)] {
            let via_factor = IndelFactor::Rates { lambda, mu, r, temp_indel: 1.0 }.log_indel(&h);
            let direct = crate::engine::engine_log_indel(&d, lambda, mu, r);
            assert_eq!(
                via_factor.to_bits(),
                direct.to_bits(),
                "the Rates factor ({via_factor}) and engine_log_indel ({direct}) disagree at \
                 λ={lambda} μ={mu} r={r}"
            );
            assert!(via_factor.is_finite() && via_factor < 0.0, "indel score {via_factor} at r={r}");
        }
        // ⛔ NON-VACUITY: the three parameter sets must give three DIFFERENT scores, or the equality
        //    above is being checked three times against one number.
        let s: Vec<u64> = [(0.03f64, 0.04f64, 0.45f64), (0.01, 0.011, 0.5), (0.1, 0.2, 0.0)]
            .iter()
            .map(|&(l, m, rr)| crate::engine::engine_log_indel(&d, l, m, rr).to_bits())
            .collect();
        assert!(s[0] != s[1] && s[1] != s[2] && s[0] != s[2], "the indel score ignores its parameters");
    }

    /// **TS block: "missing-data remap leaves the substitution likelihood unchanged (wildcard =
    /// summed out)".**
    ///
    /// ⛔ This is what makes `--electric-monk` a FIXED-ALIGNMENT profile rather than a different model:
    /// a gap ingested as an all-ones wildcard must contribute the same as marginalising that leaf out,
    /// which for a 2-leaf tree means the column scores as if the leaf were absent.
    ///
    /// ⚠ The ingest half of the TS block (gap → wildcard → rectangular history) is `ObsTable::iupac`'s
    /// job and is covered by `likelihood.rs`'s own tests; what is asserted here is the CONSEQUENCE the
    /// TS block checks — that the wildcard is a true summing-out.
    #[test]
    fn a_wildcard_leaf_is_summed_out_rather_than_scored_as_a_residue() {
        // One column, two leaves under a root. Leaf 1 observes a WILDCARD (all four states).
        let one_col = |l1_state: Option<u32>| HistoryData {
            edges: vec![[0, 2], [1, 2]],
            branch_length: vec![(0, 2, 0.5), (1, 2, 0.5)],
            seq_len: vec![(0, 1), (1, if l1_state.is_some() { 1 } else { 0 }), (2, 1)],
            seqs: match l1_state {
                Some(s) => vec![(0, vec![0]), (1, vec![s])],
                None => vec![(0, vec![0])],
            },
            pairwise: vec![
                PairwiseData { lo: 0, hi: 2, pairs: vec![[0, 0]] },
                PairwiseData { lo: 1, hi: 2, pairs: if l1_state.is_some() { vec![[0, 0]] } else { vec![] } },
            ],
        };
        let mut q = vec![0.0f64; 16];
        for i in 0..4 {
            for j in 0..4 {
                q[i * 4 + j] = if i == j { -1.0 } else { 1.0 / 3.0 };
            }
        }
        let pi = vec![0.25f64; 4];

        // Leaf 1 ABSENT from the column ⇒ the column is a one-leaf peel.
        let absent = crate::engine::engine_log_sub(&one_col(None), &q, &pi, &ObsTable::default());
        // Leaf 1 present at each of the four states; summing those likelihoods must recover `absent`,
        // because the transition rows sum to 1 — that IS "the wildcard is summed out".
        let summed: f64 = (0..4u32)
            .map(|s| crate::engine::engine_log_sub(&one_col(Some(s)), &q, &pi, &ObsTable::default()).exp())
            .sum();
        assert!(
            (summed.ln() - absent).abs() < 1e-12,
            "Σ_s P(leaf = s) = {} but the leaf-absent column scores {absent} — a wildcard is NOT \
             equivalent to summing the leaf out",
            summed.ln()
        );
        // ⛔ NON-VACUITY: the four per-state likelihoods must genuinely DIFFER, or the sum is 4× one
        //    number and the identity is arithmetic rather than a statement about the peel.
        let per: Vec<f64> = (0..4u32)
            .map(|s| crate::engine::engine_log_sub(&one_col(Some(s)), &q, &pi, &ObsTable::default()))
            .collect();
        assert!((per[0] - per[1]).abs() > 1e-3, "the matched and mismatched states score alike: {per:?}");
    }
}

// ============================================================================
// ★★ W12 port of the ANALYTIC half of `ts/__tests__/pendant-multiplier-proposal.test.ts`.
//
// ⛔ The pendant multiplier is why reattach DB holds.  `\secref{timingwrapper}`'s source-independent
// `q(ℓ_mx)` was REPLACED by `ℓ_mx = ℓ_jx·exp(σ·N)` precisely because a run-constant rate baked from the
// INITIAL branch lengths drifted on resume — and the replacement is correct only because the
// multiplier's inversion symmetry leaves exactly the `−log ℓ` Jacobian.  That identity is arithmetic,
// not a chain property, and nothing tested it.
// ============================================================================
#[cfg(test)]
mod pendant_multiplier_tests {
    use super::*;

    /// **The inversion symmetry: `log q(b|a) − log q(a|b) == −log b + log a`.**
    ///
    /// ⛔ THE DB identity, and it is the whole reason the proposal is legal. The Gaussian core is
    /// symmetric in `log`, so everything cancels except the two `−log target` Jacobians — i.e. the
    /// Hastings ratio IS exactly the multiplier's Jacobian, with no residual depending on σ or on the
    /// lengths' scale. A proposal that forgot the `−log target` term would leave a residual here and
    /// bias every reattach toward shorter (or longer) pendants.
    #[test]
    fn the_log_normal_multiplier_hastings_ratio_is_exactly_its_jacobian() {
        for &sigma in &[0.1f64, 1.0, 3.0] {
            for &(a, b) in &[(0.1f64, 2.0f64), (1.0, 1.0), (1e-6, 1e3), (7.25, 0.125)] {
                let fwd = log_normal_multiplier_log_density(b, a, sigma);
                let rev = log_normal_multiplier_log_density(a, b, sigma);
                let want = -b.dln() + a.dln();
                assert!(
                    (fwd - rev - want).abs() < 1e-12,
                    "σ={sigma} a={a} b={b}: ratio {} != Jacobian {want}", fwd - rev
                );
            }
        }
        // ⛔ NON-VACUITY: the identity must not be trivially 0 on the fixtures — `a == b` is the one
        //    case where it is, and it is kept only as the degenerate anchor.
        let nz = [(0.1f64, 2.0f64), (1e-6, 1e3), (7.25, 0.125)]
            .iter().filter(|&&(a, b)| (-b.dln() + a.dln()).abs() > 1.0).count();
        assert_eq!(nz, 3, "the fixtures do not exercise a non-zero Jacobian");
    }

    /// **The density integrates to 1 over the TARGET length — it is a density in `ℓ`, not in `log ℓ`.**
    ///
    /// ⛔ That is exactly what the `−log target` Jacobian buys, and getting it wrong is invisible to the
    /// symmetry test above (dropping the Jacobian from BOTH legs cancels there). Integrated in `log`
    /// space with the change of variables `dℓ = ℓ d(log ℓ)`, so the quadrature does not have to resolve
    /// the lognormal's sharp left tail.
    #[test]
    fn the_log_normal_multiplier_density_normalises_over_the_target_length() {
        for &(source, sigma) in &[(1.0f64, 0.5f64), (0.3, 1.0), (4.0, 0.25)] {
            // ∫ q(t|s) dt = ∫ q(t|s)·t d(log t), over ±8σ about log(source).
            let c = source.dln();
            let (lo, hi) = (c - 8.0 * sigma, c + 8.0 * sigma);
            let n = 40_000;
            let h = (hi - lo) / n as f64;
            let mut acc = 0.0f64;
            for i in 0..n {
                let u = lo + (i as f64 + 0.5) * h;
                let t = u.dexp();
                acc += log_normal_multiplier_log_density(t, source, sigma).dexp() * t * h;
            }
            assert!((acc - 1.0).abs() < 1e-6, "source={source} σ={sigma}: ∫ = {acc}");
        }
    }

    /// **Out of support: a non-positive length on EITHER side is `−∞`.**
    ///
    /// ⚠ Both sides matter. A zero-length pendant is reachable — `delete_branch` can leave one — and a
    /// `log(0)` that produced `−∞` only on the forward leg would give a `(−∞) − (−∞) = NaN` Hastings
    /// ratio rather than a clean reject.
    #[test]
    fn a_non_positive_pendant_length_is_out_of_support_on_both_legs() {
        for &bad in &[0.0f64, -1.0, -1e-300] {
            assert_eq!(log_normal_multiplier_log_density(bad, 1.0, 0.5), NEG_INF, "target {bad}");
            assert_eq!(log_normal_multiplier_log_density(1.0, bad, 0.5), NEG_INF, "source {bad}");
        }
        assert!(log_normal_multiplier_log_density(1e-300, 1.0, 0.5).is_finite(), "a tiny POSITIVE length was refused");
    }

    /// **The sampler and the density agree: `exp(σ·N)` scaling, and σ → 0 is the identity.**
    #[test]
    fn the_sampler_scales_the_source_and_degenerates_to_the_identity_at_zero_sigma() {
        let mut rng = MersenneTwister::new(42);
        let mut f = || rng.random();
        // σ = 0 ⇒ exp(0) = 1 exactly ⇒ the source is returned BITWISE.
        for &src in &[0.25f64, 1.0, 9.5] {
            assert_eq!(log_normal_multiplier_sample(&mut f, src, 0.0).to_bits(), src.to_bits(), "σ=0 moved {src}");
        }
        // At σ > 0 the draws are positive, spread, and centred on the source in LOG space.
        let draws: Vec<f64> = (0..4000).map(|_| log_normal_multiplier_sample(&mut f, 2.0, 0.5)).collect();
        assert!(draws.iter().all(|&x| x > 0.0), "a non-positive pendant was sampled");
        let mean_log = draws.iter().map(|&x| x.dln()).sum::<f64>() / draws.len() as f64;
        assert!((mean_log - 2.0f64.dln()).abs() < 0.05, "mean log {mean_log} != log 2");
        let var_log = draws.iter().map(|&x| (x.dln() - mean_log).powi(2)).sum::<f64>() / draws.len() as f64;
        assert!((var_log - 0.25).abs() < 0.03, "var log {var_log} != σ² = 0.25");
    }
}

// ============================================================================
// ★★ W12 port of `ts/__tests__/pluggable-target.test.ts` — the ADDITIVITY of `engine_likelihood`.
//
// The TS suite builds targets whose factors return KNOWN CONSTANTS, precisely so the composition is
// checkable without the Felsenstein path.  Rust has no `makeTargetLogLikelihood`; the composition it
// asserts lives in `engine_likelihood`, and `IndelFactor::ConstantZero` is a genuine constant indel
// override that re-expresses the suite's "indel factor replaced by a constant" case exactly.
//
// ✔ GREPPED FIRST.  `engine_likelihood` has ONE test caller repo-wide
// (`engine/tests.rs tkfdp_and_mixfrag_own_separate_factors_and_compose_orthogonally`), which pins a
// TWO-term split at 1e-12 with `trait_model = None` — so it cannot see the trait term and its
// tolerance structurally cannot see a re-association.
//
// ⚠ TWO SIBLING MODULES EXIST AND THIS ONE DOES NOT REPEAT THEM.  `electric_monk_indel_tests` (this
// file) drives the two FACTORS and adds them by hand, never calling `engine_likelihood`;
// `topology/regraft.rs mod weight_assembly_tests` makes the three-term claim for the reattach WEIGHT
// (`history_weight_target`), a different function on a different path.  ⇒ what is new here is the
// claim at `engine_likelihood` ITSELF — the accept path's `cur_ll`/`new_ll` for every move — and the
// FOLD ORDER pinned BITWISE.
//
// ⛔ DECLARED NON-PORT: the TS block "a target overriding NEITHER factor is rejected at
// construction" has NO Rust subject.  `SubFactor`/`IndelFactor` are CLOSED enums; "overrides
// neither" is the default variant pair (`Folded` + `Rates`), i.e. the base model, not an error
// state.  There is nothing to refuse, so no refusal is invented.
//
// ⛔ AND A CROSS-SITE EQUALITY IS DELIBERATELY *NOT* ASSERTED.  ✔ MEASURED: `history_weight_target`
// takes no `SubFactor` at all — only a `TargetSpace` — so for any per-column / per-branch owner
// (Cat, SiteOmega, BranchOmega, MutSelSites, Partition, CMixture, SiteNu, TkfDp, BranchSiteOmega)
// the weight's substitution term is the SPACE's generator, not the owner's factor.  Whether that is
// a defect or the intended decoupling is an OPEN QUESTION (port-debt register row A-6), and a test
// asserting equality would silently pick a side.
// ============================================================================
#[cfg(test)]
mod engine_likelihood_additivity_tests {
    use super::*;

    /// Three leaves under one internal node, UNEQUAL branch lengths, and a GAP (leaf 1 skips column 2).
    ///
    /// ⛔ The gap is load-bearing: it is what makes `log_indel` SUBSTANTIAL.  On an ungapped
    /// alignment the indel half sits near the no-indel value, and "the override removes the indel
    /// term" becomes a statement about ~0.
    fn gapped_triple() -> History {
        History::from_data(&HistoryData {
            edges: vec![[0, 3], [1, 3], [2, 3]],
            branch_length: vec![(0, 3, 0.3), (1, 3, 0.55), (2, 3, 0.8)],
            seq_len: vec![(0, 4), (1, 3), (2, 4), (3, 4)],
            seqs: vec![(0, vec![0, 1, 2, 3]), (1, vec![0, 2, 3]), (2, vec![1, 1, 2, 0])],
            pairwise: vec![
                PairwiseData { lo: 0, hi: 3, pairs: vec![[0, 0], [1, 1], [2, 2], [3, 3]] },
                PairwiseData { lo: 1, hi: 3, pairs: vec![[0, 0], [1, 1], [2, 3]] },
                PairwiseData { lo: 2, hi: 3, pairs: vec![[0, 0], [1, 1], [2, 2], [3, 3]] },
            ],
        })
    }

    fn dna() -> (Vec<f64>, Vec<f64>) {
        let pi = vec![0.4, 0.3, 0.2, 0.1];
        let exch = vec![1.0, 2.6, 0.8, 1.3, 0.9, 1.7];
        (crate::kernels::block_gibbs::build_gtr_q(&exch, &pi, true), pi)
    }

    /// **`engine_likelihood` is the sum of its three factors, in THAT ORDER, BITWISE.**
    ///
    /// ★ The order is pinned, not just the value.  f64 `+` is not associative, so
    /// `(sub + indel) + trait` and `sub + (indel + trait)` are different numbers; the first is what
    /// the reference folds and what every accept decision has been scored against.  ⛔ A tolerance
    /// comparison — which is what the single existing caller uses — structurally cannot see a
    /// re-association, and a re-association silently re-baselines every chain.
    #[test]
    fn the_composed_likelihood_is_the_three_factor_sum_in_fold_order() {
        let h = gapped_triple();
        let (q, pi) = dna();
        let table = ObsTable::default();
        let sub = SubFactor::Folded { q: &q, pi: &pi, mix: MixtureCfg::trivial() };
        let indel = IndelFactor::Rates { lambda: 0.05, mu: 0.06, r: 0.4, temp_indel: 1.0 };
        let tm = parse_trait(r#"{"d":3,"freq":[0.5,0.3,0.2],"rate":1.3,"leaf_trait":[[0,0],[1,1],[2,2]]}"#)
            .expect("the trait payload is non-empty");

        let (s, i, t) = (sub.log_sub(&h, &table), indel.log_indel(&h), trait_log_likelihood(&h, &tm));
        assert!(s.is_finite() && i.is_finite() && t.is_finite(), "{s} / {i} / {t}");
        // ⛔ NON-VACUITY: all three must be SUBSTANTIAL, or the sum is dominated by one term and a
        //    dropped factor would be invisible.
        for (name, v) in [("sub", s), ("indel", i), ("trait", t)] {
            assert!(v < -0.5, "the {name} term is {v} — too small to see if it were dropped");
        }

        let got = engine_likelihood(&h, &sub, &indel, &table, Some(&tm));
        assert_eq!(got.to_bits(), ((s + i) + t).to_bits(), "the composed target is not `(sub + indel) + trait`");
        // ⚠⚠ A MEASURED NON-ASSERTION, and the honest limit of this test.  The OTHER association
        //    `sub + (indel + trait)` is BITWISE EQUAL on this fixture — the three terms are of
        //    similar magnitude, so the two groupings round identically.  ✔ So the test SWEEPS 40
        //    trait rates over four decades, requires at least one to separate them, and
        //    the test asserts the engine's grouping ONLY at those rates, so the fold-order claim is
        //    exercised rather than asserted vacuously.
        let mut separated = 0usize;
        for k in 0..40usize {
            let mut tm2 = tm.clone();
            tm2.sampled.rate = 0.01 * 1.3f64.powi(k as i32);
            let t2 = trait_log_likelihood(&h, &tm2);
            if !t2.is_finite() {
                continue;
            }
            if ((s + i) + t2).to_bits() != (s + (i + t2)).to_bits() {
                separated += 1;
                // Where the groupings DO differ, the engine must use the reference's one.
                let g = engine_likelihood(&h, &sub, &indel, &table, Some(&tm2));
                assert_eq!(
                    g.to_bits(), ((s + i) + t2).to_bits(),
                    "at trait rate {} the engine folds `sub + (indel + trait)`, not `(sub + indel) + trait`",
                    tm2.sampled.rate
                );
            }
        }
        assert!(
            separated > 0,
            "no trait rate in four decades separated the two associations — the fold-order claim is \
             untestable on this fixture and would need a different one"
        );
    }

    /// **A `None` trait model contributes EXACTLY `+0.0`, and a `ConstantZero` indel owner EXACTLY
    /// removes the indel term — both BITWISE.**
    ///
    /// ★ These are the two byte-neutrality claims the rest of the engine rests on: every non-trait
    /// chain and every `--electric-monk` chain must be bit-identical to a build without those
    /// features.  ⛔ Bitwise rather than to a tolerance, because `+0.0` is exact and anything else
    /// means a factor ran.
    #[test]
    fn an_absent_trait_and_a_constant_zero_indel_owner_are_exact() {
        let h = gapped_triple();
        let (q, pi) = dna();
        let table = ObsTable::default();
        let sub = SubFactor::Folded { q: &q, pi: &pi, mix: MixtureCfg::trivial() };
        let rates = IndelFactor::Rates { lambda: 0.05, mu: 0.06, r: 0.4, temp_indel: 1.0 };

        let s = sub.log_sub(&h, &table);
        let no_trait = engine_likelihood(&h, &sub, &rates, &table, None);
        assert_eq!(no_trait.to_bits(), (s + rates.log_indel(&h)).to_bits(), "a None trait model moved the target");

        let monk = engine_likelihood(&h, &sub, &IndelFactor::ConstantZero, &table, None);
        assert_eq!(monk.to_bits(), s.to_bits(), "a ConstantZero indel owner left a residue in the target");
        // ⛔ NON-VACUITY: the TKF92 owner must give a DIFFERENT number, or "removes the indel term"
        //    is a claim about an indel term that is always zero.
        assert!((no_trait - monk).abs() > 0.5, "the TKF92 indel owner contributes only {}", (no_trait - monk).abs());
    }

    /// **The two FACTORS are orthogonal: changing the indel owner cannot move the substitution term,
    /// and changing the generator cannot move the indel term.**
    ///
    /// ⚠ Weaker than it sounds and said so: it is a property of the TYPE (`log_sub` takes no indel
    /// data and `log_indel` takes no generator), so it could only fail if a factor reached into
    /// shared mutable state.  ⛔ It is kept because that is exactly what the `factor_source_guards`
    /// class WAS — eleven move sites re-spelling a factor by hand — and because a cached `cur_ll`
    /// threaded between them is the live hazard.
    #[test]
    fn the_substitution_and_indel_factors_are_orthogonal() {
        let h = gapped_triple();
        let (q, pi) = dna();
        let table = ObsTable::default();
        let sub = SubFactor::Folded { q: &q, pi: &pi, mix: MixtureCfg::trivial() };
        let other_pi = vec![0.25, 0.25, 0.25, 0.25];
        let other_q = crate::kernels::block_gibbs::build_gtr_q(&[1.0; 6], &other_pi, true);
        let sub2 = SubFactor::Folded { q: &other_q, pi: &other_pi, mix: MixtureCfg::trivial() };
        let a = IndelFactor::Rates { lambda: 0.05, mu: 0.06, r: 0.4, temp_indel: 1.0 };
        let b = IndelFactor::Rates { lambda: 0.2, mu: 0.25, r: 0.1, temp_indel: 1.0 };

        let s1 = sub.log_sub(&h, &table);
        let s2 = sub2.log_sub(&h, &table);
        assert!((s1 - s2).abs() > 0.1, "the two generators give near-identical logSub — the fixture is blind");
        let (ia, ib) = (a.log_indel(&h), b.log_indel(&h));
        assert!((ia - ib).abs() > 0.1, "the two indel owners give near-identical logIndel");

        // Changing the indel owner moves the total by EXACTLY the indel difference.
        let d_indel = engine_likelihood(&h, &sub, &b, &table, None) - engine_likelihood(&h, &sub, &a, &table, None);
        assert!((d_indel - (ib - ia)).abs() < 1e-12, "changing the indel owner moved {d_indel}, not {}", ib - ia);
        // ...and changing the generator by EXACTLY the substitution difference.
        let d_sub = engine_likelihood(&h, &sub2, &a, &table, None) - engine_likelihood(&h, &sub, &a, &table, None);
        assert!((d_sub - (s2 - s1)).abs() < 1e-12, "changing the generator moved {d_sub}, not {}", s2 - s1);
    }
}

// ─────────────────────────────────────────────────────────────────────────────────────────────────
#[cfg(test)]
mod prior_fold_guards {
    //! ★★ PHASE 4 (option (a)) — the guards that make "ONE fold, in the reference's registration
    //! order" a CHECKED property rather than a claim in a doc comment.
    //!
    //! ⛔ Before phase 4 the order was written in EIGHT places and FIVE of them disagreed, and the
    //! only thing that would have caught it is the measurement that eventually did: instrumenting
    //! two of the spellings against each other on a config where both were non-zero.  The two gates
    //! below are what a reader can run instead.
    use super::*;

    /// A vector of slot values chosen so that EVERY observable adjacent transposition of the fold
    /// changes the result — found by search, so the order pin has power at each boundary rather
    /// than only on average.  (Printed deltas at the time of selection: 1.5e-11 … 1.8e-12.)
    const DISCRIMINATING: [f64; 8] = [
        19786.912024004745,
        -0.07818641934801512,
        103440.78470177908,
        -0.00021714728079871853,
        -174381.0759924936,
        145.01978463690716,
        54290.59049793728,
        -0.025584139339060046,
    ];

    fn terms_from(v: [f64; 8]) -> PriorTerms {
        PriorTerms {
            gtr: v[0],
            gamma_alpha: v[1],
            invariable: v[2],
            indel_rates: v[3],
            mixfrag: v[4],
            sub_owner: v[5],
            gy94: v[6],
            mixdom: v[7],
            trait_ctmc: 0.0,
        }
    }

    /// The fold is a FLAT LEFT-ASSOCIATIVE accumulation over the slots in the reference's `pushTerm`
    /// registration order — asserted against an independent spelling written out here, bit-for-bit,
    /// and proven to have power at every observable boundary.
    #[test]
    fn the_prior_registry_folds_left_in_the_reference_registration_order() {
        let v = DISCRIMINATING;
        // The transcription anchor: the order as `ts/run-analysis.ts` pushes the terms, spelled out
        // independently of the production expression (see `PriorTerms`' doc for the line table).
        let expected = v[0] /* gtrBlockGibbs */
            + v[1] /* gammaIidRateMixture */
            + v[2] /* invariableSites */
            + v[3] /* indelRates */
            + v[4] /* mixfragSampling */
            + v[5] /* the resident substitution owner (cMixtureBlockGibbs's position) */
            + v[6] /* goldmanYangKaKs */
            + v[7] /* mixdom */;
        let got = terms_from(v).fold_to_bl();
        assert_eq!(got.to_bits(), expected.to_bits(), "the registry fold is not the left-fold in registration order: {got:?} vs {expected:?}");

        // POWER: every adjacent transposition from (1,2) onward must MOVE the result, so a re-ordering
        // anywhere in the tail fails this test rather than passing by luck on a flat fixture.
        for i in 1..7 {
            let mut w = v;
            w.swap(i, i + 1);
            let moved = terms_from(w).fold_to_bl();
            assert_ne!(moved.to_bits(), got.to_bits(), "swapping slots {i} and {} does not move the fold — this fixture cannot pin that boundary", i + 1);
        }
        // ⚠ DECLARED INERT, and it is a theorem not a gap: the first two slots are `(0 + a) + b` vs
        // `(0 + b) + a`, and IEEE-754 addition IS commutative, so `gtr` and `gamma_alpha` cannot be
        // distinguished by any fixture.  Their relative order is therefore unobservable and the
        // reference's choice of it carries no information.
        let mut w = v;
        w.swap(0, 1);
        assert_eq!(terms_from(w).fold_to_bl().to_bits(), got.to_bits(), "slots 0 and 1 are commutative — if this fails the fold is no longer seeded at the first slot");
    }

    /// An absent family's slot is a literal `0.0` at its OWN position, so adding a term the chain does
    /// not activate is the identity — which is what makes phase 4 byte-neutral for every configuration
    /// that activates neither `mixfragSampling` nor GY94-beside-mixfrag.
    #[test]
    fn an_absent_term_contributes_an_exact_zero_at_its_own_slot() {
        let mut v = DISCRIMINATING;
        let full = terms_from(v).fold_to_bl();
        v[4] = 0.0; // mixfrag absent
        let without = terms_from(v).fold_to_bl();
        let mut u = DISCRIMINATING;
        u[4] = 0.0;
        // Removing the slot entirely (folding the other seven in the same order) must agree bit-for-bit
        // with leaving a `0.0` in its place.
        let collapsed = u[0] + u[1] + u[2] + u[3] + u[5] + u[6] + u[7];
        assert_eq!(without.to_bits(), collapsed.to_bits(), "a 0.0 slot is not the identity here: {without:?} vs {collapsed:?}");
        assert_ne!(full.to_bits(), without.to_bits(), "the fixture's mixfrag slot is inert — this test asserts nothing");
    }

    /// The source files whose production halves are scanned.  ⚠ Each is truncated at its own
    /// `#[cfg(test)]` cut so a scraper cannot match its OWN prose or a synthetic fixture — the rule the
    /// resident-shape censuses learned the hard way (three self-matches in one increment).
    /// The production halves of every engine source, from the SHARED walk
    /// ([`crate::engine::source_census`]) rather than a hand-written list of six.
    ///
    /// ⛔ This census is a guard about code that does NOT EXIST YET — *"a NEW site here is a NINTH
    /// hand-spelled prior fold"* — so a six-file list made it blind to a ninth spelling written in
    /// any of the other 36 engine files.  ✔ MEASURED non-narrowing: walking all of them finds the
    /// same two sites the list did.
    fn production_sources() -> Vec<(String, &'static str)> {
        crate::engine::source_census::census::engine_sources()
            .iter()
            .map(|(f, s)| (format!("engine/{f}"), s.as_str()))
            .collect()
    }

    /// ★★ THE CENSUS: the branch-length prior is reached from exactly TWO production sites, and each is
    /// a DECLARED fold.  `log_bl_prior` is the term every hand-spelled prior fold has to name, so
    /// counting its call sites is how a NINTH spelling announces itself.
    ///
    /// ★★ **After I8b the reattach-family WEIGHT prior is THE registry fold too** — TS's weight prior is
    /// `undatedPriorOf(h) = priorLogProb(h)` (`mcmc-runner.ts:3393`), the FULL flat `sumPrior`, so the
    /// weight must carry every registered term at its registered position.  The 15 sites in
    /// `topology/moves.rs` used to spell `E(bl folded IN) + (T + O)`: a different grouping (✔ 8.5 % of
    /// randomised f64 trials move, worst 4.55e-13) AND missing the `mixfragSampling` and `mixdom` slots
    /// outright.  ⇒ `engine_prior`'s only remaining consumers are two deliberate SUBSETS, declared below.
    #[test]
    fn the_prior_fold_is_written_in_exactly_two_declared_places() {
        // (file, enclosing fn, why this site is allowed to fold the branch-length prior)
        const DECLARED: &[(&str, &str, &str)] = &[
            (
                "engine/timetree/dispatch.rs",
                "full_prior_from_param",
                "THE accept-path fold: the registry's branch-length slot, computed from the history at its own \
                 position in the reference's registration order.  Every accept arm goes through here.",
            ),
            (
                "engine/target.rs",
                "engine_prior",
                "★ I8b took the reattach-WEIGHT fold off this function and onto the registry, so its two \
                 remaining consumers are both deliberate SUBSETS rather than rival `sumPrior` spellings: \
                 `EngineState::current_log_target` (a documented readout that omits the owner/mode2 families) \
                 and `slice_branch_move`'s `gtilde` slice density, whose TS counterpart is likewise NOT the \
                 full prior — it scores the base model and is disabled for every owner that supplies its own \
                 factor.  ⚠ Neither is a `sumPrior`, and neither claims to be.",
            ),
        ];
        let mut found: Vec<String> = Vec::new();
        for (file, src) in production_sources() {
            let mut in_fn = String::from("<top level>");
            for line in src.lines() {
                let t = line.trim_start();
                if let Some(rest) = t.strip_prefix("pub(crate) fn ").or_else(|| t.strip_prefix("pub fn ")).or_else(|| t.strip_prefix("fn ")) {
                    in_fn = rest.split(['(', '<', ' ']).next().unwrap_or("?").to_string();
                }
                // Skip comment lines: prose that DISCUSSES the fold must not satisfy or break the census
                // (the self-match that bit the audit-order census and the webgpu runner census).
                if t.starts_with("//") {
                    continue;
                }
                if line.contains("log_bl_prior(") && !t.starts_with("pub(crate) fn log_bl_prior") {
                    found.push(format!("{file}::{in_fn}"));
                }
            }
        }
        found.sort();
        found.dedup();
        let declared: Vec<String> = DECLARED.iter().map(|(f, n, _)| format!("{f}::{n}")).collect();
        let mut declared_sorted = declared.clone();
        declared_sorted.sort();
        assert_eq!(
            found, declared_sorted,
            "the set of production sites folding the branch-length prior has changed.\n  found:    {found:?}\n  declared: {declared_sorted:?}\n\
             A NEW site here is a NINTH hand-spelled prior fold — the exact class phase 4 removed.  Route it through \
             `full_prior_from_param` (the registry fold) instead, or add it to DECLARED with a written reason."
        );
        // Non-vacuity: the scanner must actually be reading code (a truncation bug would empty it silently).
        assert_eq!(found.len(), 2, "the branch-length-prior census found {} sites, not 2 — is the production truncation eating the file?", found.len());
        for (_, _, why) in DECLARED {
            assert!(why.len() > 80, "a declared fold site needs a real reason, not a placeholder: {why}");
        }
    }
}

// ============================================================================================
// ★★ W12 `gtr-pooled.test.ts` BLOCK 1 — the pooled Holmes-Rubin statistics.
//
// The reference suite's block 1 is "kernel maths": `pooledHolmesRubinStats`
// (`ts/substmodels/gtr-pooled.ts:31`) is the elementwise sum of each family's E-step, and the
// one-family case reduces to the single-family answer.  ⛔ Nothing anywhere asserted either
// property, although the whole coupled `--gtr` path rests on them: if the pooling were not the
// corpus total, the shared-frequency block-Gibbs would be sampling from a conditional that is not
// the collection's.
//
// ⚠ PLAN CORRECTION (2026-12-20).  The census row routes these "next to
// `rust/src/kernels/holmes_rubin.rs:69`".  They live HERE instead, because the pooling is over
// `hr_estep_gated` — the MIXTURE-aware engine gate, not the bare kernel — so the function cannot
// sit in `kernels/` without inverting the dependency.  Blocks 2-3 of that suite (the collection
// operator and the F2.8 runner orchestration) remain blocked; this closes block 1 only, and the
// row says so rather than claiming the suite.
// ============================================================================================
#[cfg(test)]
mod pooled_stats_tests {
    use super::*;

    /// Family A: three leaves, one internal node, a GAP on leaf 1.
    fn family_a() -> History {
        History::from_data(&HistoryData {
            edges: vec![[0, 3], [1, 3], [2, 3]],
            branch_length: vec![(0, 3, 0.3), (1, 3, 0.55), (2, 3, 0.8)],
            seq_len: vec![(0, 4), (1, 3), (2, 4), (3, 4)],
            seqs: vec![(0, vec![0, 1, 2, 3]), (1, vec![0, 2, 3]), (2, vec![1, 1, 2, 0])],
            pairwise: vec![
                PairwiseData { lo: 0, hi: 3, pairs: vec![[0, 0], [1, 1], [2, 2], [3, 3]] },
                PairwiseData { lo: 1, hi: 3, pairs: vec![[0, 0], [1, 1], [2, 3]] },
                PairwiseData { lo: 2, hi: 3, pairs: vec![[0, 0], [1, 1], [2, 2], [3, 3]] },
            ],
        })
    }

    /// Family B — DELIBERATELY a different shape AND different residues from A: two leaves, a
    /// longer alignment, different branch lengths.  ⛔ Load-bearing: if the two families had the
    /// same statistics, "the pooled result is the sum" would be satisfied by a pooling that
    /// returned `2 ×` either one, and by several other wrong rules besides.
    fn family_b() -> History {
        let cols: Vec<[usize; 2]> = (0..12).map(|i| [i, i]).collect();
        History::from_data(&HistoryData {
            edges: vec![[0, 2], [1, 2]],
            branch_length: vec![(0, 2, 0.12), (1, 2, 1.4)],
            seq_len: vec![(0, 12), (1, 12), (2, 12)],
            seqs: vec![
                (0, vec![3, 3, 1, 0, 2, 2, 0, 1, 3, 0, 2, 1]),
                (1, vec![3, 0, 1, 2, 2, 1, 0, 3, 3, 2, 0, 1]),
            ],
            pairwise: vec![
                PairwiseData { lo: 0, hi: 2, pairs: cols.clone() },
                PairwiseData { lo: 1, hi: 2, pairs: cols },
            ],
        })
    }

    fn dna() -> (Vec<f64>, Vec<f64>) {
        let pi = vec![0.4, 0.3, 0.2, 0.1];
        let exch = vec![1.0, 2.6, 0.8, 1.3, 0.9, 1.7];
        (crate::kernels::block_gibbs::build_gtr_q(&exch, &pi, true), pi)
    }

    /// **The pooled statistics are the ELEMENTWISE SUM of the per-family E-steps, BITWISE.**
    ///
    /// ⛔ Bitwise, not within a tolerance: the shared-frequency conditional is built from these
    /// numbers and the native tier is required to reproduce the reference's chain byte for byte,
    /// so a re-association here is a different chain, not a rounding difference.
    #[test]
    fn pooling_is_the_elementwise_sum_of_the_per_family_estep() {
        let (a, b) = (family_a(), family_b());
        let (q, pi) = dna();
        let mix = MixtureCfg::trivial();

        let sa = crate::engine::hr_estep_gated(&a, &q, &pi, &mix);
        let sb = crate::engine::hr_estep_gated(&b, &q, &pi, &mix);

        // ⛔ NON-VACUITY, and it is what makes the sum a real claim: the two families must carry
        //    SUBSTANTIALLY different statistics.  Were they equal, a pooling that doubled either
        //    one — or that returned the mean, or the max — would satisfy the equality below.
        assert!((sa.log_l - sb.log_l).abs() > 0.5, "the two families' logL are too close: {} vs {}", sa.log_l, sb.log_l);
        let ti_gap = sa.ti.iter().zip(sb.ti.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f64, f64::max);
        assert!(ti_gap > 1e-3, "the two families' dwell times are too close (max gap {ti_gap})");

        let pooled = pooled_holmes_rubin_stats(&[&a, &b], &q, &pi, &mix);
        assert_eq!(pooled.log_l.to_bits(), (sa.log_l + sb.log_l).to_bits(), "logL is not the sum");
        for i in 0..pi.len() {
            assert_eq!(pooled.ti[i].to_bits(), (sa.ti[i] + sb.ti[i]).to_bits(), "ti[{i}] is not the sum");
            assert_eq!(
                pooled.root_occ[i].to_bits(), (sa.root_occ[i] + sb.root_occ[i]).to_bits(),
                "root_occ[{i}] is not the sum"
            );
            for j in 0..pi.len() {
                let k = i * pi.len() + j;
                assert_eq!(pooled.nij[k].to_bits(), (sa.nij[k] + sb.nij[k]).to_bits(), "nij[{i}][{j}] is not the sum");
            }
        }
    }

    /// **A ONE-family collection is BITWISE the single-family E-step** — so the coupled path is a
    /// strict generalisation of the single-family one, and an `N = 1` coupled run cannot
    /// re-baseline a chain that the uncoupled path already samples.
    ///
    /// ★ The mechanism is stronger than "`0.0 + x == x`": the accumulation loop never executes at
    /// all, so there is no addition to round.  That distinction matters because `0.0 + x` is NOT
    /// the identity for `x = -0.0`, and a pooling seeded with a zero accumulator rather than with
    /// the first family would be relying on exactly that.
    fn mixdom_fixture() -> (crate::engine::HistoryData, Vec<(crate::tree::Node, String)>) {
        let ung = vec![[0usize, 0], [1, 1], [2, 2], [3, 3]];
        let d = crate::engine::HistoryData {
            edges: vec![[0, 3], [1, 3], [2, 3]],
            branch_length: vec![(0, 3, 0.3), (1, 3, 0.55), (2, 3, 0.8)],
            seq_len: vec![(0, 4), (1, 4), (2, 4), (3, 4)],
            seqs: vec![(0, vec![0, 1, 2, 3]), (1, vec![0, 1, 3, 3]), (2, vec![1, 1, 2, 0])],
            pairwise: vec![
                crate::engine::PairwiseData { lo: 0, hi: 3, pairs: ung.clone() },
                crate::engine::PairwiseData { lo: 1, hi: 3, pairs: ung.clone() },
                crate::engine::PairwiseData { lo: 2, hi: 3, pairs: ung },
            ],
        };
        (d, vec![(0, "A".into()), (1, "B".into()), (2, "C".into())])
    }

    /// ψ is SEEDED BY `SamplePaths` inside `EngineState::new`, so an empty map is not a valid input
    /// (`mixdom_column_order` indexes per branch and panics).  ★ A tiny real chain is also how the
    /// coupled driver obtains it — per-family ψ travels on `MoveChainOut::final_psi` — so the fixture
    /// and the production path get ψ the same way rather than by two different constructions.
    fn mixdom_run(d: &crate::engine::HistoryData, names: &[(crate::tree::Node, String)], n: usize)
        -> crate::engine::MoveChainOut {
        let wire = crate::models::mixdom_d3f1::mixdom_d3f1_term_wire(
            names.iter().map(|(nd, s)| (*nd as i64, s.clone())).collect(), true);
        let mut c: crate::engine::NativeRunConfig = serde_json::from_str("{}").expect("serde defaults");
        c.lambda = 0.05; c.mu = 0.06; c.r = 0.4; c.seed = 11; c.n = n;
        c.w_align_branch = 1.0;
        c.mixdom_term = Some(wire);
        let a = 20usize;
        let mut q = vec![0.0f64; a * a];
        for (i, row) in q.chunks_mut(a).enumerate() {
            for (j, v) in row.iter_mut().enumerate() { *v = if i == j { -1.0 } else { 1.0 / (a as f64 - 1.0) }; }
        }
        crate::engine::run_mcmc_native(d, &q, &vec![1.0 / a as f64; a], c)
    }

    /// **The extracted `mixdom_freq_step` seam reproduces the arm it replaced, VALUE FOR VALUE.**
    ///
    /// ⛔⛔ THIS GATE EXISTS BECAUSE THE CHAIN CANNOT SEE THE SEAM.  ✔ MEASURED: forcing the seam's
    /// `op_log_hr` to `-inf` — "always reject" — leaves a `--sample-mixdom` chain BYTE-IDENTICAL at
    /// 8 columns AND at 70 columns over 200 iterations, on `-o` and the full trace.  `mixdomFreqGibbs`
    /// has an acceptance rate of ~0 on every fixture cheap enough to A/B, so an end-to-end comparison
    /// is blind to the one quantity the extraction could have broken.  ⚠ The reference behaves the
    /// same way (native and reference are byte-identical for `--sample-mixdom`), so this is a SHARED
    /// property, not a port defect — but it does mean the byte-identity A/B proves only that no RNG
    /// DRAW moved, which is a different claim from "the proposal is right".
    ///
    /// ⇒ So the arm's computation is transcribed INLINE here from the pre-extraction source and
    /// compared to the seam's return, driven off the SAME rng seed.  ⚠ Two independent rngs at the
    /// same seed, not one shared one: the two legs must consume the same draws in the same order, and
    /// a shared rng would hide a draw-order change instead of exposing it.
    #[test]
    fn the_mixdom_freq_seam_reproduces_the_arm_it_replaced() {
        use crate::kernels::block_gibbs as bg;
        use rustc_hash::FxHashMap;
        let (d, names) = mixdom_fixture();
        let out = mixdom_run(&d, &names, 2);
        let psi_rows = out.final_psi.expect("psi");
        let wire = crate::models::mixdom_d3f1::mixdom_d3f1_term_wire(
            names.iter().map(|(n, s)| (*n as i64, s.clone())).collect(), true);
        let res = wire.to_resident().expect("resident");
        let params = &res.sampled.params;
        let h = crate::engine::History::from_data(&d);
        let psi: FxHashMap<crate::tree::BranchKey, Vec<u8>> =
            psi_rows.iter().map(|(lo, hi, v)| (crate::tree::make_branch_key(*lo, *hi), v.clone())).collect();
        let nm: FxHashMap<crate::tree::Node, String> = names.iter().cloned().collect();
        let table = crate::engine::ObsTable::default();
        let (a_pi, freq_k, freq_s) = (res.prior.a_pi, res.adapt.freq_k, res.adapt.freq_s);

        let mut rng_seam = crate::numerics::rng::MersenneTwister::new(4242);
        let (got_d, got_pi, got_hr) =
            mixdom_freq_step(&[&h], params, &[&psi], &[&nm], &table, a_pi, freq_k, freq_s, &mut rng_seam);

        // ── the pre-extraction arm, transcribed ──────────────────────────────────────────────
        let mut rng_arm = crate::numerics::rng::MersenneTwister::new(4242);
        let a = params.a;
        let ndom = params.domains.len();
        let (per_cur, _m, _e, _n) = crate::engine::mixdom_estep_core(&h, params, &psi, &nm, &table);
        let want_d = ((rng_arm.random() * ndom as f64).floor() as usize).min(ndom - 1);
        let pi_cur = params.domains[want_d].freq.clone();
        let q_cur = bg::build_gtr_q(&params.domains[want_d].exch, &pi_cur, false);
        let b = bg::pick_block(a, freq_k, &mut rng_arm);
        let alpha_fwd = bg::uniformization_alpha(a, a_pi, &per_cur[want_d].ti, &per_cur[want_d].root_occ, &per_cur[want_d].nij, &q_cur, &pi_cur);
        let (want_pi, q_cur_p, q_new_p) = bg::propose_freq_sub_simplex(&pi_cur, &b, freq_s, &alpha_fwd, &mut rng_arm);
        let mut moved: crate::engine::MixDomParamsR = params.clone();
        moved.domains[want_d].freq = want_pi.clone();
        let (per_new, _m2, _e2, _n2) = crate::engine::mixdom_estep_core(&h, &moved, &psi, &nm, &table);
        let q_new = bg::build_gtr_q(&moved.domains[want_d].exch, &want_pi, false);
        let alpha_rev = bg::uniformization_alpha(a, a_pi, &per_new[want_d].ti, &per_new[want_d].root_occ, &per_new[want_d].nij, &q_new, &want_pi);
        let raw = bg::freq_sub_simplex_log_q(&q_cur_p, &b, freq_s, &alpha_rev)
            - bg::freq_sub_simplex_log_q(&q_new_p, &b, freq_s, &alpha_fwd);
        let want_hr = if raw.is_finite() { raw } else { f64::NEG_INFINITY };
        // ─────────────────────────────────────────────────────────────────────────────────────

        assert_eq!(got_d, want_d, "the domain pick moved");
        assert_eq!(got_pi.len(), want_pi.len(), "proposal length");
        for i in 0..want_pi.len() {
            assert_eq!(got_pi[i].to_bits(), want_pi[i].to_bits(), "pi_new[{i}] moved");
        }
        assert_eq!(got_hr.to_bits(), want_hr.to_bits(), "the operator logHR moved");
        // ⛔ NON-VACUITY: a proposal equal to the current frequencies, or a zero logHR, would make the
        //    comparison above hold for a seam that did nothing at all.
        assert!(want_hr.is_finite() && want_hr != 0.0, "the transcribed logHR is {want_hr}");
        assert!(
            (0..want_pi.len()).any(|i| want_pi[i] != pi_cur[i]),
            "the proposal did not move any frequency, so this compares two copies of pi_cur"
        );
        // …and the two legs must have consumed the SAME number of draws, or a later move re-phases.
        assert_eq!(rng_seam.save_state_hex(), rng_arm.save_state_hex(), "the rng streams diverged");
    }

    /// **The `nu` and `kappa_main` seams reproduce the arms they replaced, VALUE FOR VALUE.**
    ///
    /// ⛔ Needed for the SAME reason as the freq gate, and the scope is MEASURED rather than assumed.
    /// ✔ Forcing each seam's `op_log_hr` to `-inf` in turn and re-running a 200-iteration
    /// `--sample-mixdom` chain on a 70-column fixture:
    /// ```text
    ///   mixdomExchGibbs       -> the chain MOVES   (the byte-identity A/B has power)
    ///   mixdomNuGibbs         -> BYTE-IDENTICAL    (blind)
    ///   mixdomKappaMainGibbs  -> BYTE-IDENTICAL    (blind)
    /// ```
    /// ⇒ exch is covered end-to-end and needs no transcription here; these two are not, so their
    /// arms are transcribed inline and compared off the same seed.  ⚠ Two independent rngs, so a
    /// draw-order change is exposed rather than shared.
    #[test]
    fn the_mixdom_nu_and_kappa_seams_reproduce_the_arms_they_replaced() {
        use crate::kernels::block_gibbs as bg;
        use rustc_hash::FxHashMap;
        let (d, names) = mixdom_fixture();
        let psi_rows = mixdom_run(&d, &names, 2).final_psi.expect("psi");
        let wire = crate::models::mixdom_d3f1::mixdom_d3f1_term_wire(
            names.iter().map(|(n, s)| (*n as i64, s.clone())).collect(), true);
        let res = wire.to_resident().expect("resident");
        let params = &res.sampled.params;
        let h = crate::engine::History::from_data(&d);
        let psi: FxHashMap<crate::tree::BranchKey, Vec<u8>> =
            psi_rows.iter().map(|(lo, hi, v)| (crate::tree::make_branch_key(*lo, *hi), v.clone())).collect();
        let nm: FxHashMap<crate::tree::Node, String> = names.iter().cloned().collect();
        let table = crate::engine::ObsTable::default();

        // ── nu (op 93) ───────────────────────────────────────────────────────────────────────
        let alpha_nu = res.prior.alpha_nu;
        let mut r_seam = crate::numerics::rng::MersenneTwister::new(909);
        let (got_nu, got_hr) = mixdom_nu_step(&[&h], params, &[&psi], &[&nm], &table, alpha_nu, &mut r_seam);

        let mut r_arm = crate::numerics::rng::MersenneTwister::new(909);
        let (_p, _m, _e, en_cur) = crate::engine::mixdom_estep_core(&h, params, &psi, &nm, &table);
        let a_f: Vec<f64> = en_cur.iter().map(|&n| alpha_nu + n).collect();
        let want_nu = bg::sample_dirichlet(&a_f, &mut r_arm);
        let nu_cur = params.dom_dist.clone();
        let mut moved: crate::engine::MixDomParamsR = params.clone();
        moved.dom_dist = want_nu.clone();
        let (_p2, _m2, _e2, en_new) = crate::engine::mixdom_estep_core(&h, &moved, &psi, &nm, &table);
        let a_r: Vec<f64> = en_new.iter().map(|&n| alpha_nu + n).collect();
        let raw = bg::log_dirichlet_density(&nu_cur, &a_r) - bg::log_dirichlet_density(&want_nu, &a_f);
        let want_hr = if raw.is_finite() { raw } else { f64::NEG_INFINITY };

        for i in 0..want_nu.len() {
            assert_eq!(got_nu[i].to_bits(), want_nu[i].to_bits(), "nu[{i}] moved");
        }
        assert_eq!(got_hr.to_bits(), want_hr.to_bits(), "the nu logHR moved");
        assert!(want_hr.is_finite() && want_hr != 0.0, "the transcribed nu logHR is {want_hr}");
        assert!((0..want_nu.len()).any(|i| want_nu[i] != nu_cur[i]), "nu did not move");
        assert_eq!(r_seam.save_state_hex(), r_arm.save_state_hex(), "the nu rng streams diverged");

        // ── kappa_main (op 94) ───────────────────────────────────────────────────────────────
        let (a_kap, b_kap) = (res.prior.a_kap, res.prior.b_kap);
        let mut k_seam = crate::numerics::rng::MersenneTwister::new(1717);
        let (got_kap, got_khr) =
            mixdom_kappa_main_step(&[&h], params, &[&psi], &[&nm], &table, a_kap, b_kap, &mut k_seam);

        let mut k_arm = crate::numerics::rng::MersenneTwister::new(1717);
        let (_q, _mm, ed_cur, _nn) = crate::engine::mixdom_estep_core(&h, params, &psi, &nm, &table);
        let af = a_kap + ed_cur;
        let bf = b_kap + 1.0;
        let want_kap = bg::sample_beta(af, bf, &mut k_arm);
        let kap_cur = params.kappa_main;
        let mut moved2: crate::engine::MixDomParamsR = params.clone();
        moved2.kappa_main = want_kap;
        let (_q2, _mm2, ed_new, _nn2) = crate::engine::mixdom_estep_core(&h, &moved2, &psi, &nm, &table);
        let ar = a_kap + ed_new;
        let raw2 = bg::log_beta_pdf(kap_cur, ar, bf) - bg::log_beta_pdf(want_kap, af, bf);
        let want_khr = if raw2.is_finite() { raw2 } else { f64::NEG_INFINITY };

        assert_eq!(got_kap.to_bits(), want_kap.to_bits(), "kappa_main moved");
        assert_eq!(got_khr.to_bits(), want_khr.to_bits(), "the kappa_main logHR moved");
        assert!(want_khr.is_finite(), "the transcribed kappa logHR is {want_khr}");
        assert!(want_kap != kap_cur, "kappa_main did not move, so this compares two copies");
        assert_eq!(k_seam.save_state_hex(), k_arm.save_state_hex(), "the kappa rng streams diverged");
    }

    /// **A ONE-family collection is BITWISE the single-family MixDom E-step.**
    ///
    /// ★ The MixDom sibling of the GTR reduction below, and it carries the same weight: the coupled
    /// `--families` path must be a GENERALISATION of the single-family one, not a second
    /// implementation that happens to agree.  ⚠ Bitwise, because `pooled_mixdom_estep` SEEDS its
    /// accumulator with family 0 rather than with zeros — for a single family there is no addition
    /// to round, and `0.0 + x` is not the identity for `x = -0.0`.
    #[test]
    fn one_family_is_bitwise_the_single_family_mixdom_estep() {
        let (d, names) = mixdom_fixture();
        let wire = crate::models::mixdom_d3f1::mixdom_d3f1_term_wire(
            names.iter().map(|(n, s)| (*n as i64, s.clone())).collect(), true);
        let res = wire.to_resident().expect("the bundled d3f1 model builds a resident");
        let p = &res.sampled.params;
        let psi = mixdom_run(&d, &names, 2).final_psi.expect("a mixdom chain reports psi");

        let single = crate::engine::mixdom_estep_all_from_data(&d, p, &psi, &names);
        let pooled = pooled_mixdom_estep(&[&d], p, &[psi.clone()], &[names.clone()]);

        assert_eq!(single.0.len(), pooled.0.len(), "domain count");
        assert!(!single.0.is_empty(), "the d3f1 model has domains to pool over");
        for (dom, (a, b)) in single.0.iter().zip(pooled.0.iter()).enumerate() {
            assert_eq!(a.log_l.to_bits(), b.log_l.to_bits(), "domain {dom} log_l");
            for i in 0..a.ti.len() {
                assert_eq!(a.ti[i].to_bits(), b.ti[i].to_bits(), "domain {dom} ti[{i}]");
                assert_eq!(a.root_occ[i].to_bits(), b.root_occ[i].to_bits(), "domain {dom} root_occ[{i}]");
            }
            for i in 0..a.nij.len() {
                assert_eq!(a.nij[i].to_bits(), b.nij[i].to_bits(), "domain {dom} nij[{i}]");
            }
        }
        assert_eq!(single.2.to_bits(), pooled.2.to_bits(), "e_d");
        for i in 0..single.1.len() { assert_eq!(single.1[i].to_bits(), pooled.1[i].to_bits(), "mass[{i}]"); }
        for i in 0..single.3.len() { assert_eq!(single.3[i].to_bits(), pooled.3[i].to_bits(), "en_dom[{i}]"); }
    }

    /// **Two families pool to the ELEMENTWISE SUM — and the statistics are not already equal.**
    ///
    /// ⛔ Without the second leg this would pass against a pooling that returned family 0 and ignored
    /// the rest, which is exactly the defect "each family walks its own copy" describes.
    #[test]
    fn two_families_pool_to_the_elementwise_sum() {
        let (d0, names) = mixdom_fixture();
        let mut d1 = d0.clone();
        d1.seqs = vec![(0, vec![3, 2, 1, 0]), (1, vec![3, 2, 0, 0]), (2, vec![2, 2, 1, 3])];
        let wire = crate::models::mixdom_d3f1::mixdom_d3f1_term_wire(
            names.iter().map(|(n, s)| (*n as i64, s.clone())).collect(), true);
        let res = wire.to_resident().expect("resident");
        let p = &res.sampled.params;
        let psi = mixdom_run(&d0, &names, 2).final_psi.expect("a mixdom chain reports psi");

        let a = crate::engine::mixdom_estep_all_from_data(&d0, p, &psi, &names);
        let b = crate::engine::mixdom_estep_all_from_data(&d1, p, &psi, &names);
        let pooled = pooled_mixdom_estep(&[&d0, &d1], p, &[psi.clone(), psi.clone()], &[names.clone(), names.clone()]);

        // ⛔ NON-VACUITY, and it CAUGHT MY FIRST DISCRIMINATOR: `domains[0].log_l` is 0.0 for BOTH
        //    fixtures, so comparing it asserted nothing.  The statistic that carries the data is the
        //    transition-count tensor, so the check is over the WHOLE of it and names what differs.
        let differing: usize = a.0.iter().zip(b.0.iter())
            .map(|(x, y)| x.nij.iter().zip(y.nij.iter()).filter(|(p, q)| p != q).count())
            .sum();
        assert!(
            differing > 0,
            "the two fixtures produce IDENTICAL per-domain transition counts, so \"the pooled value \
             is the sum\" would hold for a pooling that ignored family 1 entirely"
        );
        for (dom, p_dom) in pooled.0.iter().enumerate() {
            for i in 0..p_dom.nij.len() {
                let want = a.0[dom].nij[i] + b.0[dom].nij[i];
                assert_eq!(p_dom.nij[i].to_bits(), want.to_bits(), "domain {dom} nij[{i}] is not the sum");
            }
        }
        assert_eq!(pooled.2.to_bits(), (a.2 + b.2).to_bits(), "e_d is not the sum");
    }

    #[test]
    fn one_family_is_bitwise_the_single_family_estep() {
        let a = family_a();
        let (q, pi) = dna();
        let mix = MixtureCfg::trivial();

        let single = crate::engine::hr_estep_gated(&a, &q, &pi, &mix);
        let pooled = pooled_holmes_rubin_stats(&[&a], &q, &pi, &mix);

        assert_eq!(pooled.log_l.to_bits(), single.log_l.to_bits());
        assert_eq!(pooled.ti.len(), single.ti.len());
        for i in 0..single.ti.len() {
            assert_eq!(pooled.ti[i].to_bits(), single.ti[i].to_bits(), "ti[{i}]");
            assert_eq!(pooled.root_occ[i].to_bits(), single.root_occ[i].to_bits(), "root_occ[{i}]");
        }
        for k in 0..single.nij.len() {
            assert_eq!(pooled.nij[k].to_bits(), single.nij[k].to_bits(), "nij[{k}]");
        }
    }
}
