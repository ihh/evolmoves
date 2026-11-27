//! Mode-2 tree-prior dispatch: `tree_prior_log_density`, the per-prior operator weights + op list, `mode2_log_prior`.
//!
//! Split out of the former monolithic `engine.rs` (pure code motion).

#[allow(unused_imports)]
use crate::engine::*;

/// The full Mode-2 prior = the runner's `sumPrior` for a coalescent + strict-clock chain:
/// `coalescentLogDensityFromS(S,N,Ne) + [neHyperLogPrior(Ne) if sampled] + lognormal(ρ,M,σ)`.
/// (timeTreeMovesTerm.logProb = 0.) Order matches TS priorTerms = [coalescent, strictClock, moves].
/// The tree-prior term's `logProb` (priorTerms[0]) — dispatched on the discriminant.  The one
/// tree-prior-SPECIFIC density term; `mode2_log_prior` adds the shared clock term on top.
pub(crate) fn tree_prior_log_density(m2: &Mode2State, tree: &Tree) -> f64 {
    match m2.tree_prior_kind {
        TreePriorKind::Coalescent => {
            let (n, s) = coalescent_intervals(tree, &m2.node_times);
            // constantCoalescentTerm.logProb = coalescentLogDensityFromS + (neHyperLogPrior if sampled Ne).
            let mut coal = coalescent_log_density(n, m2.ne, s);
            if m2.sample_ne {
                coal += ne_hyper_log_prior(m2.ne, m2.ne_hyper_rate);
            }
            coal
        }
        TreePriorKind::Yule => {
            let (n, tree_len, root_age) = yule_tree_stats(tree, &m2.node_times);
            if m2.sample_yule_lambda {
                // yuleTerm.logProb = yuleLogDensity + lambdaLogPrior + rootAgeLogPrior (this sum order).
                yule_log_density(n, tree_len, m2.yule_lambda)
                    + yule_lambda_log_prior(m2.yule_lambda, m2.yule_lambda_prior_rate)
                    + root_age_log_prior(root_age, m2.yule_root_age_prior_rate)
            } else {
                // yuleTermFixedLambda.logProb = yuleLogDensity + rootAgeLogPrior — NO λ-prior (λ is a
                // FIXED constant, not a random variable), mirroring constantCoalescentTermFixedNe.
                yule_log_density(n, tree_len, m2.yule_lambda) + root_age_log_prior(root_age, m2.yule_root_age_prior_rate)
            }
        }
        TreePriorKind::GrowthExp => {
            let (n, internal_ages, intervals) = coalescent_interval_list(tree, &m2.node_times);
            let density = growth_coalescent_exp_log_density(&intervals, &internal_ages, n, m2.growth_ne0, m2.growth_rate);
            if m2.sample_growth {
                // growthCoalescentExpTerm.logProb = density + neHyperLogPrior + growthRateLogPrior.
                density
                    + ne_hyper_log_prior(m2.growth_ne0, m2.growth_ne_hyper_rate)
                    + growth_rate_log_prior(m2.growth_rate, m2.growth_rate_sd)
            } else {
                // growthCoalescentExpTermFixed.logProb = density only (no hyperpriors, no moves).
                density
            }
        }
        TreePriorKind::GrowthLogistic => {
            let (_n, internal_ages, intervals) = coalescent_interval_list(tree, &m2.node_times);
            let density = growth_coalescent_logistic_log_density(&intervals, &internal_ages, m2.growth_n0, m2.growth_k, m2.growth_rate);
            if m2.sample_growth {
                // growthCoalescentLogisticTerm.logProb = density + neHyper(N0) + neHyper(K) + growthRatePrior.
                density
                    + ne_hyper_log_prior(m2.growth_n0, m2.growth_n0_hyper_rate)
                    + ne_hyper_log_prior(m2.growth_k, m2.growth_k_hyper_rate)
                    + growth_rate_log_prior(m2.growth_rate, m2.growth_rate_sd)
            } else {
                density
            }
        }
        TreePriorKind::BirthDeath => {
            // birthDeathTerm.logProb: guards d>0 / 0≤ε<1 (−∞), then density + d~Exp + [ε~Uniform ⇒ +0]
            // + rootAgePrior.  Fixed variant (sample_bd=false) = density + rootAgePrior only.
            if m2.sample_bd && (!(m2.bd_diversification > 0.0) || !m2.bd_diversification.is_finite()) {
                return f64::NEG_INFINITY;
            }
            if m2.sample_bd && (!(m2.bd_turnover >= 0.0) || !(m2.bd_turnover < 1.0)) {
                return f64::NEG_INFINITY;
            }
            let (lambda, mu) = lambda_mu_from_diversification_turnover(m2.bd_diversification, m2.bd_turnover);
            let (n, internal_ages, _iv) = coalescent_interval_list(tree, &m2.node_times);
            let root_age = internal_ages.last().copied().unwrap_or(0.0);
            let density = birth_death_log_density(&internal_ages, n, lambda, mu, m2.bd_rho, m2.bd_condition_on_survival);
            if m2.sample_bd {
                // +(ln dRate − dRate·d) [d~Exp] + 0 [ε~Uniform, +0.0 is identity ⇒ omitted] + rootAgePrior.
                density
                    + (m2.bd_diversification_prior_rate.dln() - m2.bd_diversification_prior_rate * m2.bd_diversification)
                    + root_age_log_prior(root_age, m2.bd_root_age_prior_rate)
            } else {
                // birthDeathTermFixed.logProb = density + rootAgePrior (λ,μ fixed — no d-prior).
                density + root_age_log_prior(root_age, m2.bd_root_age_prior_rate)
            }
        }
        TreePriorKind::Fbd => {
            // fbdTerm.logProb (removal r=1): guards d>0/0≤ε<1/ψ>0, then fbdLogDensity + paramPrior +
            // rootAgePrior, where paramPrior = (ln dRate − dRate·d) + [ε~Uniform +0 omitted] +
            // (ln psiRate − psiRate·ψ).  Fixed variant (sample_fbd=false) = density + rootAgePrior.
            // Reuses bd_diversification/bd_turnover (d,ε) + bd_diversification_prior_rate (dRate) +
            // bd_rho (ρ) + bd_root_age_prior_rate.
            if m2.sample_fbd && (!(m2.bd_diversification > 0.0) || !m2.bd_diversification.is_finite()) {
                return f64::NEG_INFINITY;
            }
            if m2.sample_fbd && (!(m2.bd_turnover >= 0.0) || !(m2.bd_turnover < 1.0)) {
                return f64::NEG_INFINITY;
            }
            if m2.sample_fbd && (!(m2.fbd_serial_rate > 0.0) || !m2.fbd_serial_rate.is_finite()) {
                return f64::NEG_INFINITY;
            }
            let (lambda, mu) = lambda_mu_from_diversification_turnover(m2.bd_diversification, m2.bd_turnover);
            // Inc 18: r<1 ⇒ the sampled-ancestor density (fbd_log_density_sa over the SA-classified stats);
            // r≥1 ⇒ the EXISTING Inc-7 path (byte-identical — the SA form differs by ~1e-14 f64 association,
            // so routing r=1 through fbd_log_density_sa would inject a canary).
            let (density, root_age) = if m2.fbd_removal_prob < 1.0 {
                let (n_extant, serial_tip_ages, sa_ages, internal_ages) = fbd_tree_stats_sa(tree, &m2.node_times, &m2.sampled_ancestors);
                let root_age = internal_ages.last().copied().unwrap_or(0.0);
                (fbd_log_density_sa(&internal_ages, &serial_tip_ages, &sa_ages, n_extant, lambda, mu, m2.fbd_serial_rate, m2.bd_rho, m2.fbd_removal_prob, m2.fbd_condition_on_sampling), root_age)
            } else {
                let (n_extant, serial_tip_ages, internal_ages) = fbd_tree_stats(tree, &m2.node_times);
                let root_age = internal_ages.last().copied().unwrap_or(0.0);
                (fbd_log_density(&internal_ages, &serial_tip_ages, n_extant, lambda, mu, m2.fbd_serial_rate, m2.bd_rho, m2.fbd_condition_on_sampling), root_age)
            };
            if m2.sample_fbd {
                let param_prior = (m2.bd_diversification_prior_rate.dln() - m2.bd_diversification_prior_rate * m2.bd_diversification)
                    + (m2.fbd_serial_rate_prior_rate.dln() - m2.fbd_serial_rate_prior_rate * m2.fbd_serial_rate);
                density + param_prior + root_age_log_prior(root_age, m2.bd_root_age_prior_rate)
            } else {
                density + root_age_log_prior(root_age, m2.bd_root_age_prior_rate)
            }
        }
        TreePriorKind::Bdsky => {
            // bdskyTerm.logProb: guards δ>0 / 0<s<1 / Re[i]>0 (−∞), then density + rePrior + δExp
            // + [s~Uniform ⇒ +0 omitted] + rootAgePrior.  Fixed variant = density + rootAgePrior.
            let l = m2.bdsky_re.len();
            let delta = m2.bdsky_delta;
            let s = m2.bdsky_s;
            if m2.sample_bdsky {
                if !(delta > 0.0) || !delta.is_finite() {
                    return f64::NEG_INFINITY;
                }
                if !(s > 0.0) || !(s < 1.0) {
                    return f64::NEG_INFINITY;
                }
            }
            let (n_extant, serial_tip_ages, internal_ages) = bdsky_tree_stats(tree, &m2.node_times, m2.bdsky_rho);
            let root_age = internal_ages.last().copied().unwrap_or(0.0);
            let change_times = if !m2.bdsky_change_times.is_empty() {
                m2.bdsky_change_times.clone()
            } else {
                equidistant_change_times(root_age, l)
            };
            let mut re_prior = 0.0f64;
            let mut lambda = Vec::with_capacity(l);
            let mut mu = Vec::with_capacity(l);
            let mut psi = Vec::with_capacity(l);
            for i in 0..l {
                let re = m2.bdsky_re[i];
                if m2.sample_bdsky {
                    if !(re > 0.0) || !re.is_finite() {
                        return f64::NEG_INFINITY;
                    }
                    re_prior += bdsky_log_normal_log_pdf(re, m2.bdsky_re_log_mean, m2.bdsky_re_log_sd);
                }
                let (ll, mm, pp) = lambda_mu_psi_from_re_delta_s(re, delta, s);
                lambda.push(ll);
                mu.push(mm);
                psi.push(pp);
            }
            let density = bdsky_log_density(
                &change_times, &lambda, &mu, &psi, m2.bdsky_rho,
                &internal_ages, &serial_tip_ages, n_extant, m2.bdsky_condition_on_sampling,
            );
            if m2.sample_bdsky {
                // density + rePrior + (ln deltaRate − deltaRate·δ) + [s~Uniform ⇒ +0 omitted] + rootAgePrior.
                density
                    + re_prior
                    + (m2.bdsky_delta_prior_rate.dln() - m2.bdsky_delta_prior_rate * delta)
                    + root_age_log_prior(root_age, m2.bdsky_root_age_prior_rate)
            } else {
                density + root_age_log_prior(root_age, m2.bdsky_root_age_prior_rate)
            }
        }
        TreePriorKind::Bdsir => {
            // bdsirTerm.logProb: guards R0>0/δ>0/0<s<1/N>0/N>#tips (SAMPLED term only), then density
            // (SIR-pinned rates → bdsky_log_density) + R0~LogNormal + δ~Exp + [s~Uniform +0 omitted]
            // + [N~LogNormal if sampled] + rootAgePrior.  Fixed variant = density + rootAgePrior.  I0=1.
            let r0 = m2.bdsir_r0;
            let delta = m2.bdsir_delta;
            let s_prop = m2.bdsir_s;
            let n = m2.bdsir_n;
            let l = m2.bdsir_intervals;
            let sub_steps = if m2.bdsir_substeps < 0 { None } else { Some(m2.bdsir_substeps as usize) };
            let (n_extant, serial_tip_ages, internal_ages) = bdsky_tree_stats(tree, &m2.node_times, m2.bdsir_rho);
            let root_age = internal_ages.last().copied().unwrap_or(0.0);
            if m2.sample_bdsir {
                if !(r0 > 0.0) || !r0.is_finite() {
                    return f64::NEG_INFINITY;
                }
                if !(delta > 0.0) || !delta.is_finite() {
                    return f64::NEG_INFINITY;
                }
                if !(s_prop > 0.0) || !(s_prop < 1.0) {
                    return f64::NEG_INFINITY;
                }
                if !(n > 0.0) || !n.is_finite() {
                    return f64::NEG_INFINITY;
                }
                let n_tips = n_extant + serial_tip_ages.len();
                if !(n > n_tips as f64) {
                    return f64::NEG_INFINITY; // N > #tips (sampled term only)
                }
            }
            let change_times = equidistant_change_times(root_age, l); // BDSIR always equidistant
            let density = bdsir_log_density(r0, delta, s_prop, n, 1.0, &change_times, &internal_ages, &serial_tip_ages, n_extant, m2.bdsir_rho, m2.bdsir_condition_on_sampling, sub_steps);
            if m2.sample_bdsir {
                density
                    + bdsky_log_normal_log_pdf(r0, m2.bdsir_r0_log_mean, m2.bdsir_r0_log_sd)
                    + (m2.bdsir_delta_prior_rate.dln() - m2.bdsir_delta_prior_rate * delta)
                    + (if m2.sample_bdsir_n { bdsky_log_normal_log_pdf(n, m2.bdsir_n_log_mean, m2.bdsir_n_log_sd) } else { 0.0 })
                    + root_age_log_prior(root_age, m2.bdsir_root_age_prior_rate)
            } else {
                density + root_age_log_prior(root_age, m2.bdsir_root_age_prior_rate)
            }
        }
        TreePriorKind::Phydyn => {
            // phydynTerm.logProb: guards R0>0/γ>0/origin>0/N>0/N>#leaves (SAMPLED term only), then the
            // SIR-coalescent density + R0~LogNormal + γ~Exp + origin~Exp + [N~LogNormal if sampled].
            // Fixed variant (phydynTermFixed) = density + origin~Exp (no N>#leaves guard, no R0/γ priors).
            // origin = a SAMPLED scalar (NOT the root age); I0 = 1.
            let r0 = m2.phydyn_r0;
            let gamma = m2.phydyn_gamma;
            let origin = m2.phydyn_origin;
            let n = m2.phydyn_n;
            let (n_leaves, internal_ages, intervals) = coalescent_interval_list(tree, &m2.node_times);
            let sub = if m2.phydyn_substeps < 0 { phydyn_substeps_for(r0, gamma, origin) } else { m2.phydyn_substeps as usize };
            if m2.sample_phydyn {
                if !(r0 > 0.0) || !r0.is_finite() {
                    return f64::NEG_INFINITY;
                }
                if !(gamma > 0.0) || !gamma.is_finite() {
                    return f64::NEG_INFINITY;
                }
                if !(origin > 0.0) || !origin.is_finite() {
                    return f64::NEG_INFINITY;
                }
                if !(n > 0.0) || !n.is_finite() {
                    return f64::NEG_INFINITY;
                }
                if !(n > n_leaves as f64) {
                    return f64::NEG_INFINITY; // N > #leaves (sampled term only)
                }
            }
            let density = phydyn_log_density(r0, gamma, n, 1.0, origin, &intervals, &internal_ages, n_leaves, sub);
            if m2.sample_phydyn {
                density
                    + bdsky_log_normal_log_pdf(r0, m2.phydyn_r0_log_mean, m2.phydyn_r0_log_sd)
                    + (m2.phydyn_gamma_prior_rate.dln() - m2.phydyn_gamma_prior_rate * gamma)
                    + root_age_log_prior(origin, m2.phydyn_origin_prior_rate)
                    + (if m2.sample_phydyn_n { bdsky_log_normal_log_pdf(n, m2.phydyn_n_log_mean, m2.phydyn_n_log_sd) } else { 0.0 })
            } else {
                density + root_age_log_prior(origin, m2.phydyn_origin_prior_rate)
            }
        }
        TreePriorKind::Epiinf => {
            // epiinfTerm.logProb: guards Re>0/δ>0/0<s<1 (SAMPLED only), then the serial-BD density (RK4
            // master-eq) + Re~LogNormal + δ~Exp + [s~Uniform +0 omitted] + rootAgePrior. Fixed variant
            // (epiinfTermFixed) = density + rootAgePrior only. origin = root age; ρ default 0.
            let re = m2.epiinf_re;
            let delta = m2.epiinf_delta;
            let s_prop = m2.epiinf_s;
            let sub_steps = if m2.epiinf_substeps < 0 { None } else { Some(m2.epiinf_substeps as usize) };
            let (n_extant, serial_tip_ages, internal_ages) = bdsky_tree_stats(tree, &m2.node_times, m2.epiinf_rho);
            let root_age = internal_ages.last().copied().unwrap_or(0.0);
            if m2.sample_epiinf {
                if !(re > 0.0) || !re.is_finite() {
                    return f64::NEG_INFINITY;
                }
                if !(delta > 0.0) || !delta.is_finite() {
                    return f64::NEG_INFINITY;
                }
                if !(s_prop > 0.0) || !(s_prop < 1.0) {
                    return f64::NEG_INFINITY;
                }
            }
            let density = epiinf_log_density(re, delta, s_prop, m2.epiinf_rho, &internal_ages, &serial_tip_ages, n_extant, m2.epiinf_condition_on_sampling, sub_steps);
            if m2.sample_epiinf {
                density
                    + bdsky_log_normal_log_pdf(re, m2.epiinf_re_log_mean, m2.epiinf_re_log_sd)
                    + (m2.epiinf_delta_prior_rate.dln() - m2.epiinf_delta_prior_rate * delta)
                    + root_age_log_prior(root_age, m2.epiinf_root_age_prior_rate)
            } else {
                density + root_age_log_prior(root_age, m2.epiinf_root_age_prior_rate)
            }
        }
        TreePriorKind::Bdmm => {
            // bdmmTerm.logProb (bdmm.ts logProb path): slot-length guards, δ~Exp (per interval) + s∈(0,1),
            // migration~Exp (iid over ALL entries), per-(interval,type) Re~LogNormal, optional origin-freq
            // ~Dirichlet, then the multi-type density + rootAgePrior. Sum order: density + rePrior +
            // deltaPrior [+ s Uniform ⇒ 0] + migPrior + originPrior + rootAgePrior.
            let k = m2.bdmm_k;
            let l = if !m2.bdmm_change_times.is_empty() { m2.bdmm_change_times.len() + 1 } else { std::cmp::max(1, m2.bdmm_intervals) };
            let re_len = l * k;
            let n_off = k * (k - 1);
            let delta_len = if m2.bdmm_skyline_delta { l } else { 1 };
            let s_len = if m2.bdmm_skyline_s { l } else { 1 };
            let mig_len = if m2.bdmm_skyline_mig && n_off > 0 { l * n_off } else { n_off };
            if m2.bdmm_re.len() != re_len {
                return f64::NEG_INFINITY;
            }
            if m2.bdmm_migration.len() != mig_len {
                return f64::NEG_INFINITY;
            }
            if m2.bdmm_delta.len() != delta_len || m2.bdmm_s.len() != s_len {
                return f64::NEG_INFINITY;
            }
            // δ prior (Exp per interval) + validity
            let mut delta_prior = 0.0f64;
            for &d in &m2.bdmm_delta {
                if !(d > 0.0) || !d.is_finite() {
                    return f64::NEG_INFINITY;
                }
                delta_prior += m2.bdmm_delta_prior_rate.dln() - m2.bdmm_delta_prior_rate * d;
            }
            for &sv in &m2.bdmm_s {
                if !(sv > 0.0) || !(sv < 1.0) {
                    return f64::NEG_INFINITY;
                }
            }
            let delta_of = |ell: usize| if m2.bdmm_skyline_delta { m2.bdmm_delta[ell] } else { m2.bdmm_delta[0] };
            let s_of = |ell: usize| if m2.bdmm_skyline_s { m2.bdmm_s[ell] } else { m2.bdmm_s[0] };
            // migration prior (Exp iid over ALL entries)
            let mut mig_prior = 0.0f64;
            for &mm in &m2.bdmm_migration {
                if mm < 0.0 || !mm.is_finite() {
                    return f64::NEG_INFINITY;
                }
                mig_prior += m2.bdmm_mig_prior_rate.dln() - m2.bdmm_mig_prior_rate * mm;
            }
            let mig_sky: Option<Vec<Vec<f64>>> = if m2.bdmm_skyline_mig && n_off > 0 { Some((0..l).map(|ell| m2.bdmm_migration[ell * n_off..(ell + 1) * n_off].to_vec()).collect()) } else { None };
            let mig_base: Vec<f64> = if m2.bdmm_skyline_mig && n_off > 0 { m2.bdmm_migration[0..n_off].to_vec() } else { m2.bdmm_migration.clone() };
            // per-(interval,type) (λ,μ,ψ) + rePrior (LogNormal)
            let mut re_prior = 0.0f64;
            let (mut lambda_sky, mut mu_sky, mut psi_sky) = (Vec::with_capacity(l), Vec::with_capacity(l), Vec::with_capacity(l));
            for ell in 0..l {
                let (mut la, mut mm, mut pp) = (Vec::with_capacity(k), Vec::with_capacity(k), Vec::with_capacity(k));
                for i in 0..k {
                    let re = m2.bdmm_re[ell * k + i];
                    if !(re > 0.0) || !re.is_finite() {
                        return f64::NEG_INFINITY;
                    }
                    re_prior += bdsky_log_normal_log_pdf(re, m2.bdmm_re_log_mean, m2.bdmm_re_log_sd);
                    let (l0, m0, p0) = lambda_mu_psi_from_re_delta_s(re, delta_of(ell), s_of(ell));
                    la.push(l0);
                    mm.push(m0);
                    pp.push(p0);
                }
                lambda_sky.push(la);
                mu_sky.push(mm);
                psi_sky.push(pp);
            }
            // optional sampled origin-freq π ~ Dirichlet(α)
            let (origin_pi, origin_prior): (Option<Vec<f64>>, f64) = if !m2.bdmm_origin_freq.is_empty() {
                let pi = m2.bdmm_origin_freq.clone();
                if pi.len() != k {
                    return f64::NEG_INFINITY;
                }
                for &p in &pi {
                    if !(p >= 0.0) || !p.is_finite() {
                        return f64::NEG_INFINITY;
                    }
                }
                let op = crate::kernels::block_gibbs::log_dirichlet_density(&pi, &vec![m2.bdmm_origin_freq_alpha; k]);
                if !op.is_finite() {
                    return f64::NEG_INFINITY;
                }
                (Some(pi), op)
            } else {
                (None, 0.0)
            };
            let root_age = bdmm_root_age(tree, &m2.node_times);
            let change_times = if !m2.bdmm_change_times.is_empty() { m2.bdmm_change_times.clone() } else { equidistant_change_times(root_age, l) };
            let sub_steps = None; // nEvents-derived (the wire has no bdmm_sub_steps override in v1)
            let density = bdmm_log_density_skyline(tree, &m2.node_times, &m2.bdmm_leaf_types, k, &change_times, &lambda_sky, &mu_sky, &psi_sky, &mig_base, &m2.bdmm_rho, m2.bdmm_condition_on_sampling, origin_pi.as_deref(), sub_steps, mig_sky.as_deref());
            density + re_prior + delta_prior + mig_prior + origin_prior + root_age_log_prior(root_age, m2.bdmm_root_age_prior_rate)
        }
        TreePriorKind::Masco => {
            // mascotTerm.logProb: neLogPrior(Ne) + migLogPrior(mig) THEN the structured-coalescent density
            // (sum order = prior first, matching mascot.ts:277+281/291).  Ne / migration ALWAYS sampled.
            let k = m2.mascot_k;
            // ne prior: 1/Ne_k ~ Exp(rate), Jacobian 1/Ne_k² (over ALL slot entries — K or L·K).
            let mut ne_prior = 0.0f64;
            for &nev in &m2.mascot_ne {
                if !(nev > 0.0) || !nev.is_finite() {
                    return f64::NEG_INFINITY;
                }
                ne_prior += m2.mascot_ne_hyper_rate.dln() - m2.mascot_ne_hyper_rate / nev - 2.0 * nev.dln();
            }
            // migration prior: M_{kl} ~ Exp(rate) iid.
            let mut mig_prior = 0.0f64;
            for &mv in &m2.mascot_migration {
                if mv < 0.0 || !mv.is_finite() {
                    return f64::NEG_INFINITY;
                }
                mig_prior += m2.mascot_mig_prior_rate.dln() - m2.mascot_mig_prior_rate * mv;
            }
            let prior = ne_prior + mig_prior;
            if prior == f64::NEG_INFINITY {
                return f64::NEG_INFINITY;
            }
            let deme_of = &m2.mascot_leaf_demes;
            let l = if !m2.mascot_change_times.is_empty() {
                m2.mascot_change_times.len() + 1
            } else {
                std::cmp::max(1, m2.mascot_intervals)
            };
            if l == 1 {
                // constant Ne — the pre-skyline path (bit-identical)
                return prior + masco_log_density(tree, &m2.node_times, deme_of, &m2.mascot_ne, &m2.mascot_migration, m2.mascot_nsub, None);
            }
            if m2.mascot_ne.len() != l * k {
                return f64::NEG_INFINITY;
            }
            // Skyline: equidistant change-times over the LIVE root age (recomputed every call — a stale grid
            // would break detailed balance under time moves), or the explicit boundaries.
            let mut root_age = f64::NEG_INFINITY;
            for &t in m2.node_times.values() {
                if t > root_age {
                    root_age = t;
                }
            }
            let change_times: Vec<f64> = if !m2.mascot_change_times.is_empty() {
                m2.mascot_change_times.clone()
            } else {
                equidistant_change_times(root_age, l)
            };
            let mut ne_by_interval: Vec<Vec<f64>> = Vec::with_capacity(l);
            for ll in 0..l {
                ne_by_interval.push(m2.mascot_ne[ll * k..(ll + 1) * k].to_vec());
            }
            let density = masco_log_density(tree, &m2.node_times, deme_of, &ne_by_interval[0], &m2.mascot_migration, m2.mascot_nsub, Some((&change_times, &ne_by_interval)));
            prior + density
        }
        TreePriorKind::Seir => {
            // seirPhydynTerm.logProb (sampled) / seirPhydynTermFixed: K per-deme SIR → structured-coalescent
            // density + hyperpriors.  origin = a SAMPLED scalar (>rootAge); I0 = seir_i0 (=1). (ts/timetree/seir-phydyn.ts)
            let k = m2.seir_k;
            let r0 = &m2.seir_r0;
            let gamma = m2.seir_gamma;
            let origin = m2.seir_origin;
            let n = &m2.seir_n;
            let mig = &m2.seir_migration;
            let sub = if m2.seir_substeps < 0 { seir_sir_substeps(r0, gamma, origin) } else { m2.seir_substeps as usize };
            if m2.sample_seir {
                if !(gamma > 0.0) || !gamma.is_finite() {
                    return f64::NEG_INFINITY;
                }
                if !(origin > 0.0) || !origin.is_finite() {
                    return f64::NEG_INFINITY;
                }
                if r0.len() != k || n.len() != k {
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
                // ΣN > nLeaves (sampled term only — seirPhydynTerm, not the fixed variant).
                let n_leaves = get_tree_nodes(tree).iter().filter(|&&nd| degree(nd, tree) <= 1).count();
                let total_n: f64 = n.iter().sum();
                if !(total_n > n_leaves as f64) {
                    return f64::NEG_INFINITY;
                }
            }
            // migration prior (= guard on any m<0), computed BEFORE the density, matching TS migLogPrior.
            let mut mig_prior = 0.0f64;
            for &mv in mig {
                if mv < 0.0 || !mv.is_finite() {
                    return f64::NEG_INFINITY;
                }
                mig_prior += m2.seir_mig_prior_rate.dln() - m2.seir_mig_prior_rate * mv;
            }
            let density = seir_phydyn_log_density(tree, &m2.node_times, &m2.seir_leaf_demes, k, r0, gamma, n, m2.seir_i0, origin, mig, sub, m2.seir_nsub);
            if density == f64::NEG_INFINITY {
                return f64::NEG_INFINITY;
            }
            if m2.sample_seir {
                // TS fold order (seirPhydynTerm): density + Σ_i R0~LogNormal + γ~Exp + origin~Exp + migPrior + [N~LogNormal].
                let mut re_prior = 0.0f64;
                for i in 0..k {
                    re_prior += bdsky_log_normal_log_pdf(r0[i], m2.seir_r0_log_mean, m2.seir_r0_log_sd);
                }
                let mut n_prior = 0.0f64;
                if m2.sample_seir_n {
                    for i in 0..k {
                        n_prior += bdsky_log_normal_log_pdf(n[i], m2.seir_n_log_mean[i], m2.seir_n_log_sd);
                    }
                }
                density
                    + re_prior
                    + (m2.seir_gamma_prior_rate.dln() - m2.seir_gamma_prior_rate * gamma)
                    + root_age_log_prior(origin, m2.seir_origin_prior_rate)
                    + mig_prior
                    + n_prior
            } else {
                density + root_age_log_prior(origin, m2.seir_origin_prior_rate)
            }
        }
    }
}

/// Total selection weight of the active tree prior's param-op(s) (priorTerms[0]'s operators) —
/// dispatched.  MUST equal the sum of the weights `push_tree_prior_ops` pushes (so the `total`
/// used for the selection draw matches the pooled axes).  Coalescent contributes neGibbs.
pub(crate) fn tree_prior_op_weight(m2: &Mode2State) -> f64 {
    match m2.tree_prior_kind {
        TreePriorKind::Coalescent => {
            if m2.sample_ne {
                m2.w_ne_gibbs
            } else {
                0.0
            }
        }
        TreePriorKind::Yule => {
            if m2.sample_yule_lambda {
                m2.w_yule_lambda_gibbs
            } else {
                0.0
            }
        }
        TreePriorKind::GrowthExp => {
            // Two ops (Ne0Gibbs + growthRateSlide); their pooled weight (only when the sampled term).
            if m2.sample_growth {
                m2.w_growth_ne0_gibbs + m2.w_growth_rate_slide
            } else {
                0.0
            }
        }
        TreePriorKind::GrowthLogistic => {
            // Three ops (N0Slide + KSlide + growthRateSlide); their pooled weight (sampled term only).
            if m2.sample_growth {
                m2.w_growth_n0_slide + m2.w_growth_k_slide + m2.w_growth_rate_slide
            } else {
                0.0
            }
        }
        TreePriorKind::BirthDeath => {
            // Two slides (diversification + turnover); pooled weight (sampled term only).
            if m2.sample_bd {
                m2.w_bd_diversification_slide + m2.w_bd_turnover_slide
            } else {
                0.0
            }
        }
        TreePriorKind::Fbd => {
            // Three slides (diversification + turnover + serialRate; sampled term only) + the SA toggle
            // (Inc 18; gated on removalProb<1 && w>0, OUTSIDE sample_fbd — fbdTermFixed keeps the toggle).
            let slides = if m2.sample_fbd {
                m2.w_bd_diversification_slide + m2.w_bd_turnover_slide + m2.w_fbd_serial_rate_slide
            } else {
                0.0
            };
            let toggle = if m2.fbd_removal_prob < 1.0 && m2.w_fbd_sa_toggle > 0.0 { m2.w_fbd_sa_toggle } else { 0.0 };
            slides + toggle
        }
        TreePriorKind::Bdsky => {
            // Three slides (ReSlide + deltaSlide + sSlide); pooled weight (sampled term only).
            if m2.sample_bdsky {
                m2.w_bdsky_re_slide + m2.w_bdsky_delta_slide + m2.w_bdsky_s_slide
            } else {
                0.0
            }
        }
        TreePriorKind::Bdsir => {
            // R0/δ/s slides (+ N slide when sampled); pooled weight (sampled term only).
            if m2.sample_bdsir {
                m2.w_bdsir_r0_slide
                    + m2.w_bdsir_delta_slide
                    + m2.w_bdsir_s_slide
                    + (if m2.sample_bdsir_n { m2.w_bdsir_n_slide } else { 0.0 })
            } else {
                0.0
            }
        }
        TreePriorKind::Phydyn => {
            // R0/γ/origin slides (+ N slide when sampled); pooled weight (sampled term only).
            if m2.sample_phydyn {
                m2.w_phydyn_r0_slide
                    + m2.w_phydyn_gamma_slide
                    + m2.w_phydyn_origin_slide
                    + (if m2.sample_phydyn_n { m2.w_phydyn_n_slide } else { 0.0 })
            } else {
                0.0
            }
        }
        TreePriorKind::Epiinf => {
            if m2.sample_epiinf {
                m2.w_epiinf_re_slide + m2.w_epiinf_delta_slide + m2.w_epiinf_s_slide
            } else {
                0.0
            }
        }
        TreePriorKind::Bdmm => {
            if m2.sample_bdmm {
                let n_off = m2.bdmm_k * (m2.bdmm_k - 1);
                m2.w_bdmm_re_slide
                    + m2.w_bdmm_delta_slide
                    + m2.w_bdmm_s_slide
                    + (if n_off > 0 { m2.w_bdmm_mig_slide } else { 0.0 })
                    + (if m2.sample_bdmm_origin_freq && m2.bdmm_k >= 2 { m2.w_bdmm_origin_freq_slide } else { 0.0 })
            } else {
                0.0
            }
        }
        TreePriorKind::Masco => {
            // NeSlide always present; migSlide only when K≥2 (n_off>0).  No sample gate (Ne/mig always sampled).
            let n_off = m2.mascot_k * (m2.mascot_k - 1);
            m2.w_mascot_ne_slide + (if n_off > 0 { m2.w_mascot_mig_slide } else { 0.0 })
        }
        TreePriorKind::Seir => {
            // R0/γ/origin slides always; migSlide only when K≥2 (n_off>0); NSlide only when sample_seir_n.
            let n_off = m2.seir_k * (m2.seir_k - 1);
            m2.w_seir_r0_slide
                + m2.w_seir_gamma_slide
                + m2.w_seir_origin_slide
                + (if n_off > 0 { m2.w_seir_mig_slide } else { 0.0 })
                + (if m2.sample_seir_n { m2.w_seir_n_slide } else { 0.0 })
        }
    }
}

/// Push the active tree prior's param-op axes (priorTerms[0]'s operators) into the term-op pool,
/// FIRST (before the shared node-time / clock-rate moves), matching TS's priorTerms[0] position.
pub(crate) fn push_tree_prior_ops(m2: &Mode2State, axes: &mut Vec<(u8, f64)>) {
    match m2.tree_prior_kind {
        TreePriorKind::Coalescent => {
            // coalescent.NeGibbs(18) — only when the sampled-Ne variant AND weight>0.
            if m2.sample_ne && m2.w_ne_gibbs > 0.0 {
                axes.push((18, m2.w_ne_gibbs));
            }
        }
        TreePriorKind::Yule => {
            // yule.lambdaGibbs(25) — only when the sampled-λ variant AND weight>0.
            if m2.sample_yule_lambda && m2.w_yule_lambda_gibbs > 0.0 {
                axes.push((25, m2.w_yule_lambda_gibbs));
            }
        }
        TreePriorKind::GrowthExp => {
            // growthCoalescentExpTerm.operators = [Ne0Gibbs, growthRateSlide] — push in THAT order
            // (operators[0] before operators[1]), only when the sampled variant.
            if m2.sample_growth {
                if m2.w_growth_ne0_gibbs > 0.0 {
                    axes.push((27, m2.w_growth_ne0_gibbs)); // growth.Ne0Gibbs
                }
                if m2.w_growth_rate_slide > 0.0 {
                    axes.push((28, m2.w_growth_rate_slide)); // growth.growthRateSlide
                }
            }
        }
        TreePriorKind::GrowthLogistic => {
            // growthCoalescentLogisticTerm.operators = [N0Slide, KSlide, growthRateSlide] — push in
            // THAT order, only when the sampled variant.
            if m2.sample_growth {
                if m2.w_growth_n0_slide > 0.0 {
                    axes.push((29, m2.w_growth_n0_slide)); // growth.N0Slide
                }
                if m2.w_growth_k_slide > 0.0 {
                    axes.push((30, m2.w_growth_k_slide)); // growth.KSlide
                }
                if m2.w_growth_rate_slide > 0.0 {
                    axes.push((28, m2.w_growth_rate_slide)); // growth.growthRateSlide (shared arm)
                }
            }
        }
        TreePriorKind::BirthDeath => {
            // birthDeathTerm.operators = [diversificationSlide, turnoverSlide] — push in THAT order.
            if m2.sample_bd {
                if m2.w_bd_diversification_slide > 0.0 {
                    axes.push((31, m2.w_bd_diversification_slide)); // bd.diversificationSlide
                }
                if m2.w_bd_turnover_slide > 0.0 {
                    axes.push((32, m2.w_bd_turnover_slide)); // bd.turnoverSlide
                }
            }
        }
        TreePriorKind::Fbd => {
            // fbdTerm.operators = [diversificationSlide, turnoverSlide, serialRateSlide] — push in
            // THAT order (reuses the crBD d/ε arms 31/32, adds ψ arm 33).
            if m2.sample_fbd {
                if m2.w_bd_diversification_slide > 0.0 {
                    axes.push((31, m2.w_bd_diversification_slide)); // bd.diversificationSlide (shared arm)
                }
                if m2.w_bd_turnover_slide > 0.0 {
                    axes.push((32, m2.w_bd_turnover_slide)); // bd.turnoverSlide (shared arm)
                }
                if m2.w_fbd_serial_rate_slide > 0.0 {
                    axes.push((33, m2.w_fbd_serial_rate_slide)); // fbd.serialRateSlide
                }
            }
            // Inc 18 SA toggle (56): AFTER the slides (TS fbdTerm.operators order [Div,Turn,Serial,Toggle]),
            // OUTSIDE the sample_fbd gate (TS `saOn && saWeight>0` — fbdTermFixed keeps the toggle w/o slides).
            if m2.fbd_removal_prob < 1.0 && m2.w_fbd_sa_toggle > 0.0 {
                axes.push((56, m2.w_fbd_sa_toggle)); // fbd.sampledAncestorToggle
            }
        }
        TreePriorKind::Bdsky => {
            // bdskyTerm.operators = [ReSlide, deltaSlide, sSlide] — push in THAT order (arms 35/36/37).
            if m2.sample_bdsky {
                if m2.w_bdsky_re_slide > 0.0 {
                    axes.push((35, m2.w_bdsky_re_slide)); // bdsky.ReSlide (per-interval)
                }
                if m2.w_bdsky_delta_slide > 0.0 {
                    axes.push((36, m2.w_bdsky_delta_slide)); // bdsky.deltaSlide
                }
                if m2.w_bdsky_s_slide > 0.0 {
                    axes.push((37, m2.w_bdsky_s_slide)); // bdsky.sSlide
                }
            }
        }
        TreePriorKind::Bdsir => {
            // bdsirTerm.operators = [R0Slide, deltaSlide, sSlide, (NSlide if sampleN)] — arms 38/39/40/41.
            if m2.sample_bdsir {
                if m2.w_bdsir_r0_slide > 0.0 {
                    axes.push((38, m2.w_bdsir_r0_slide));
                }
                if m2.w_bdsir_delta_slide > 0.0 {
                    axes.push((39, m2.w_bdsir_delta_slide));
                }
                if m2.w_bdsir_s_slide > 0.0 {
                    axes.push((40, m2.w_bdsir_s_slide));
                }
                if m2.sample_bdsir_n && m2.w_bdsir_n_slide > 0.0 {
                    axes.push((41, m2.w_bdsir_n_slide));
                }
            }
        }
        TreePriorKind::Phydyn => {
            // phydynTerm.operators = [R0Slide, gammaSlide, originSlide, (NSlide if sampleN)] — arms 42/43/44/45.
            if m2.sample_phydyn {
                if m2.w_phydyn_r0_slide > 0.0 {
                    axes.push((42, m2.w_phydyn_r0_slide));
                }
                if m2.w_phydyn_gamma_slide > 0.0 {
                    axes.push((43, m2.w_phydyn_gamma_slide));
                }
                if m2.w_phydyn_origin_slide > 0.0 {
                    axes.push((44, m2.w_phydyn_origin_slide));
                }
                if m2.sample_phydyn_n && m2.w_phydyn_n_slide > 0.0 {
                    axes.push((45, m2.w_phydyn_n_slide));
                }
            }
        }
        TreePriorKind::Epiinf => {
            // epiinfTerm.operators = [ReSlide, deltaSlide, sSlide] — arms 46/47/48. R_e is a SCALAR
            // (no skyline, no interval-pick draw). All three always pushed (no N conditional).
            if m2.sample_epiinf {
                if m2.w_epiinf_re_slide > 0.0 {
                    axes.push((46, m2.w_epiinf_re_slide));
                }
                if m2.w_epiinf_delta_slide > 0.0 {
                    axes.push((47, m2.w_epiinf_delta_slide));
                }
                if m2.w_epiinf_s_slide > 0.0 {
                    axes.push((48, m2.w_epiinf_s_slide));
                }
            }
        }
        TreePriorKind::Bdmm => {
            // bdmmTerm.operators = [ReSlide, deltaSlide, sSlide, migSlide, originFreqSlide] — arms 49-53.
            // migSlide only when n_off>0; originFreqSlide only when sample_origin_freq && K>=2.
            if m2.sample_bdmm {
                if m2.w_bdmm_re_slide > 0.0 {
                    axes.push((49, m2.w_bdmm_re_slide));
                }
                if m2.w_bdmm_delta_slide > 0.0 {
                    axes.push((50, m2.w_bdmm_delta_slide));
                }
                if m2.w_bdmm_s_slide > 0.0 {
                    axes.push((51, m2.w_bdmm_s_slide));
                }
                let n_off = m2.bdmm_k * (m2.bdmm_k - 1);
                if n_off > 0 && m2.w_bdmm_mig_slide > 0.0 {
                    axes.push((52, m2.w_bdmm_mig_slide));
                }
                if m2.sample_bdmm_origin_freq && m2.bdmm_k >= 2 && m2.w_bdmm_origin_freq_slide > 0.0 {
                    axes.push((53, m2.w_bdmm_origin_freq_slide));
                }
            }
        }
        TreePriorKind::Masco => {
            // mascotTerm.operators = [NeSlide, migSlide] — arms 57, 58 (57 BEFORE 58, matching TS order).
            // migSlide only present when K≥2 (n_off>0).  No sample gate (Ne/mig always sampled).
            if m2.w_mascot_ne_slide > 0.0 {
                axes.push((57, m2.w_mascot_ne_slide));
            }
            let n_off = m2.mascot_k * (m2.mascot_k - 1);
            if n_off > 0 && m2.w_mascot_mig_slide > 0.0 {
                axes.push((58, m2.w_mascot_mig_slide));
            }
        }
        TreePriorKind::Seir => {
            // seirPhydynTerm.operators = [R0Slide, gammaSlide, originSlide, migSlide?, NSlide?] — ops
            // 99,100,101,102,103 in TS operator order.  migSlide only when K≥2; NSlide only when sampleN.
            if m2.w_seir_r0_slide > 0.0 {
                axes.push((99, m2.w_seir_r0_slide));
            }
            if m2.w_seir_gamma_slide > 0.0 {
                axes.push((100, m2.w_seir_gamma_slide));
            }
            if m2.w_seir_origin_slide > 0.0 {
                axes.push((101, m2.w_seir_origin_slide));
            }
            let n_off = m2.seir_k * (m2.seir_k - 1);
            if n_off > 0 && m2.w_seir_mig_slide > 0.0 {
                axes.push((102, m2.w_seir_mig_slide));
            }
            if m2.sample_seir_n && m2.w_seir_n_slide > 0.0 {
                axes.push((103, m2.w_seir_n_slide));
            }
        }
    }
}

/// The active tree prior's resident sampled scalar param(s), for the `final_tree_prior_params`
/// parity read-out — dispatched.  Coalescent = [Ne], Yule = [λ].
pub(crate) fn tree_prior_sampled_params(m2: &Mode2State) -> Vec<f64> {
    match m2.tree_prior_kind {
        TreePriorKind::Coalescent => vec![m2.ne],
        TreePriorKind::Yule => vec![m2.yule_lambda],
        TreePriorKind::GrowthExp => vec![m2.growth_ne0, m2.growth_rate],
        TreePriorKind::GrowthLogistic => vec![m2.growth_n0, m2.growth_k, m2.growth_rate],
        TreePriorKind::BirthDeath => vec![m2.bd_diversification, m2.bd_turnover],
        TreePriorKind::Fbd => vec![m2.bd_diversification, m2.bd_turnover, m2.fbd_serial_rate],
        TreePriorKind::Bdsky => {
            let mut v = m2.bdsky_re.clone(); // Re[0..L]
            v.push(m2.bdsky_delta); // then δ
            v.push(m2.bdsky_s); // then s
            v
        }
        TreePriorKind::Bdsir => {
            let mut v = vec![m2.bdsir_r0, m2.bdsir_delta, m2.bdsir_s];
            if m2.sample_bdsir_n {
                v.push(m2.bdsir_n);
            }
            v
        }
        TreePriorKind::Phydyn => {
            let mut v = vec![m2.phydyn_r0, m2.phydyn_gamma, m2.phydyn_origin];
            if m2.sample_phydyn_n {
                v.push(m2.phydyn_n);
            }
            v
        }
        TreePriorKind::Epiinf => vec![m2.epiinf_re, m2.epiinf_delta, m2.epiinf_s],
        TreePriorKind::Bdmm => {
            // Flatten [Re…, δ…, s…, migration…, origin_freq…] for the parity read-out.
            let mut v = Vec::new();
            v.extend_from_slice(&m2.bdmm_re);
            v.extend_from_slice(&m2.bdmm_delta);
            v.extend_from_slice(&m2.bdmm_s);
            v.extend_from_slice(&m2.bdmm_migration);
            v.extend_from_slice(&m2.bdmm_origin_freq);
            v
        }
        TreePriorKind::Masco => {
            // Flatten [Ne…, migration…] for the parity read-out (matches TS operators [NeSlide, migSlide]).
            let mut v = Vec::new();
            v.extend_from_slice(&m2.mascot_ne);
            v.extend_from_slice(&m2.mascot_migration);
            v
        }
        TreePriorKind::Seir => {
            // Flatten [R0…, γ, origin, migration…, N…?] in TS operator order (NSlide only if sampled).
            let mut v = Vec::new();
            v.extend_from_slice(&m2.seir_r0);
            v.push(m2.seir_gamma);
            v.push(m2.seir_origin);
            v.extend_from_slice(&m2.seir_migration);
            if m2.sample_seir_n {
                v.extend_from_slice(&m2.seir_n);
            }
            v
        }
    }
}

pub(crate) fn mode2_log_prior(m2: &Mode2State, tree: &Tree) -> f64 {
    // The from-0 entry point used by every ACCEPT arm (they score cur/new as 0-seeded subtotals and take the
    // DELTA — the seed cancels, so 0 is correct there) and by the §29 series gate (engine_prior == 0 ⇒ acc == 0).
    mode2_log_prior_onto(0.0, m2, tree)
}

/// Mode-2 prior terms FOLDED onto a running accumulator `acc` (the per-iteration full-prior path, §P3 inc2):
/// TS `sumPrior` is a SINGLE flat left-associative accumulation over `priorTerms`, and the CLI
/// (`ts/run-analysis.ts`) registers the substitution/indel param terms (the engine_prior / owner / mixdom
/// families) BEFORE the Mode-2 tree-prior + clock + calibration terms.  So in a combined chain
/// (e.g. `--time-tree --sample-indel`) TS computes `((paramPrior + treePrior) + clock) + …`, which is NOT
/// equal (f64 non-associativity) to `paramPrior + (treePrior + clock + …)`.  `log_prior_full` therefore
/// seeds this accumulation with the running param-prior sum `acc` instead of adding a fresh-from-0 mode2
/// subtotal.  At `acc == 0` this is bit-identical to the standalone mode2 prior (`0.0 + x == x`), so the
/// accept arms and the §29 gate are unchanged.
pub(crate) fn mode2_log_prior_onto(acc: f64, m2: &Mode2State, tree: &Tree) -> f64 {
    // Match TS `sumPrior` EXACTLY (`Σ_t term.logProb`, over priorTerms = [treePrior, clock, moves]): each
    // term's logProb is computed INDEPENDENTLY (0-seeded), then the terms are summed onto the running
    // accumulator — so the float association is `(acc + tree_prior_term) + clock_term`, continuing the flat
    // CLI accumulation (NOT the clock lognormals accumulated into a tree-prior-seeded private running sum).
    let tree_prior = tree_prior_log_density(m2, tree);
    // clock term.logProb: STRICT = one lognormal on the shared rate; UCLN = Σ per-branch lognormal in
    // ascending-BranchKey order (0-seeded, matching TS uclnClockTerm; early −∞ on a non-positive rate).
    let clock = if m2.ucln {
        let mut keys: Vec<BranchKey> = m2.clock_rates.keys().copied().collect();
        keys.sort_unstable();
        let mut c = 0.0f64;
        for bk in keys {
            c += lognormal_log_density(*m2.clock_rates.get(&bk).unwrap(), m2.clock_log_mean, m2.clock_log_sd);
            if !c.is_finite() {
                break;
            }
        }
        c
    } else {
        lognormal_log_density(common_clock_rate(&m2.clock_rates), m2.clock_log_mean, m2.clock_log_sd)
    };
    // ADDITIVE priorTerms after the clock, in run-analysis push order [tipDatePrior, calibration…].
    // Each empty ⇒ inert (its block is skipped) ⇒ byte-identical to the pre-term prior.
    // `acc + tree_prior + clock` is left-associative = `(acc + tree_prior) + clock`; at acc==0 this is
    // `(0 + tree_prior) + clock` == `tree_prior + clock` (adding 0.0 is exact), so the from-0 path is unchanged.
    let mut lp = acc + tree_prior + clock;
    // tipDatePriorTerm.logProb: Σ over uncertain leaves of leafAgeLogDensity (ONE addend), −∞ on the
    // first out-of-support tip (TS returns −∞ then).  Sum order = spec order.
    if !m2.tip_date_specs.is_empty() {
        let mut tip = 0.0f64;
        for spec in &m2.tip_date_specs {
            let age = *m2.node_times.get(&spec.node).expect("tipDatePrior: missing age for uncertain leaf");
            let d = leaf_age_log_density(&spec.family, age);
            if d == f64::NEG_INFINITY {
                tip = f64::NEG_INFINITY;
                break;
            }
            tip += d;
        }
        lp += tip;
    }
    // nodeAgeCalibrationTerm.logProb (NAIVE, no Heled-Drummond correction — Inc 10): each calibration is
    // a SEPARATE priorTerm ⇒ its own addend.  −∞ if the clade is not monophyletic, else score t_MRCA(S)
    // under the offset+family density.  directed_topology built once (only when calibrations present).
    if !m2.calibration_specs.is_empty() {
        let dir = directed_topology(tree, m2.root);
        // Total leaf count N (for the HD marginal); computed once, only when calibrations are present.
        let n_leaves = get_tree_nodes(tree).iter().filter(|&&nd| degree(nd, tree) <= 1).count() as u32;
        for spec in &m2.calibration_specs {
            let c = if !is_monophyletic_clade(&spec.taxa, &dir, tree) {
                f64::NEG_INFINITY
            } else {
                let node_m = mrca_of(&spec.taxa, &dir);
                let age = *m2.node_times.get(&node_m).expect("calibration: missing age for MRCA node");
                let cal_log = calibration_log_density(age, spec.offset, &spec.family);
                // Heled-Drummond: if the correction is on AND calLog is finite, subtract the coalescent's
                // OWN marginal on t_MRCA (else the naive density; matches nodeAgeCalibrationTerm's guards).
                // Ne = m2.ne (the FIXED coalescent Ne — HD is only valid under constantCoalescentTermFixedNe).
                if !spec.hd_correction || !cal_log.is_finite() {
                    cal_log
                } else {
                    let marg = if spec.is_root {
                        coalescent_root_age_marginal_log_density(n_leaves, m2.ne, age)
                    } else {
                        coalescent_monophyletic_clade_age_marginal_log_density(n_leaves, spec.taxa.len() as u32, m2.ne, age)
                    };
                    if !marg.is_finite() {
                        f64::NEG_INFINITY
                    } else {
                        cal_log - marg
                    }
                }
            };
            lp += c;
        }
    }
    // Inc 17 monophylyConstraintTerm.logProb: a SEPARATE priorTerm INDICATOR — 0 if every constrained clade
    // is monophyletic under the DATED root, −∞ otherwise (ts/timetree/monophyly.ts logProb).  A correct-root
    // backstop for the initial state + any path bypassing the candidate filter; with the filter the chain
    // never leaves the constrained space ⇒ only ever 0 during sampling.  Empty ⇒ skipped ⇒ byte-identical.
    if !m2.monophyly_clades.is_empty() {
        let dir = directed_topology(tree, m2.root);
        for c in &m2.monophyly_clades {
            if !is_monophyletic_clade(c, &dir, tree) {
                lp = f64::NEG_INFINITY;
                break;
            }
        }
    }
    lp
}

/// The FULL per-state prior for an accept arm.  TS evaluates EVERY move's accept as `sumPrior(new) −
/// sumPrior(cur)` where `sumPrior` is a SINGLE flat left-associative accumulation over the priorTerms in CLI
/// registration order: `gtr → α → β → indel → [one substitution-OWNER] → bl → [dated terms]`.  So a move in
/// ONE family carries the OTHER families' (unchanged) priors as a constant accumulation SEED whose f64
/// rounding propagates into the running sum — a per-family delta is analytically identical but diverges
/// ~1e-14 in a combined chain.  `pp_no_bl` is the substitution+indel+OWNER subtotal WITHOUT the
/// branch-length prior (`engine_prior(bl=None) + owner` at that state); this helper appends `bl` AFTER the
/// owner (CLI order — the CLI registers `exponentialBranchLength` AFTER every substitution owner), then the
/// §A5 trait prior, and then folds the Mode-2 dated terms on last.  bl-after-owner is required for an
/// owner-plugin + `--bl-prior-rate` chain (task #83); for the common no-owner / no-bl case it is
/// bit-identical (`engine_prior(bl=None)+bl == engine_prior(bl)`; `log_bl_prior(None)=0`).  Mode-1 (no
/// mode2) ⇒ the dated fold is inert.
///
/// ★ **W6.A-9 (T0.1 / #101) — `trait_c` enters HERE, after `bl` and before the dated terms, and this is the
/// ONLY place the position is written.**  ⛔ The position is MEASURED off the reference, not inferred:
/// `ts/run-analysis.ts` pushes `exponentialBranchLength` at **:1220** and `traitCTMC` at **:1240**, so TS's
/// flat left-fold `sumPrior` is `(E + owner + bl) + T` — and the dated terms (`constantCoalescentFixedNe` et
/// al., :1388+) come after both.  The engine used to fold trait BEFORE bl in `log_prior_full` and to omit it
/// entirely from all 88 non-trait accept arms; `trait_prior` is history-INDEPENDENT so it cancels
/// ANALYTICALLY in `new − cur`, but not in f64 — `(a+T)−(b+T) ≠ a−b` — which is the **Class-E** pattern this
/// repo has now hit four times (reattach weight prior, realign prior delta, trait weight prior, here).
/// Measured consequence before the fix: `maxHRΔ = 3.553e-15` on a trait × `--bl-prior-rate` chain, with `-o`
/// and all 1200 trace rows byte-identical at the CLI — CLI-INVISIBLE, chased under the canary rule.
///
/// ⚠ **`trait_c` is the PRIOR scalar, never the trait likelihood.**  The data likelihood is a third additive
/// factor inside `engine_likelihood`; passing it here would double-count it against `cur_ll`.
///
/// ✔ **Byte-neutral for every non-trait chain** — no trait model ⇒ `trait_c == +0.0`.
/// ⛔ **BUT NOT because "`p + 0.0 == p` for every finite `p`" — that is FALSE.** `-0.0` is finite and is the
/// one finite counterexample: `(-0.0) + (+0.0) == +0.0`, a DIFFERENT bit pattern. (The only other
/// counterexample is a signalling NaN, which Rust arithmetic and libm never mint.) An earlier version of
/// this doc asserted the false form, and it was the entire written justification for the neutrality claim.
///
/// ★ **The real invariant: the addend immediately LEFT of `trait_c` is always `log_bl_prior(...)`, and that
/// function structurally cannot return `-0.0`** — `None` returns the literal `+0.0`, and the accumulator is
/// seeded `+0.0`, so `s` is `+0.0 + t` and never `-0.0` (`engine/target.rs::log_bl_prior`). Since a sum is
/// `-0.0` only when BOTH addends are, `pp_no_bl + log_bl_prior(..)` cannot be `-0.0` either ⇒ `+ trait_c` is
/// bit-neutral. The same argument covers `apply_score_accept`, whose chain also ends in `log_bl_prior`.
/// ⚠ That invariant lives in a DIFFERENT file and is pinned by `log_bl_prior_never_returns_negative_zero`:
/// reorder this fold so `trait_c` follows a term that CAN be `-0.0`, or change that accumulator's seed, and
/// the neutrality silently breaks while this doc still reads as true.
/// ⛔ **SCOPE — this argument covers the TWO sites where `trait_c` is the RIGHT addend** (here and
/// `apply_score_accept`). It does NOT cover the four reattach-family weight priors in `topology/moves.rs`,
/// where `trait_c` is the LEFT addend (`trait_prior(..) + owner_prior_const`) and the mirror hazard applies
/// to `owner_prior_const` instead. ✔ Traced, and it does not bite there — propagation would additionally
/// need `engine_prior` to be `-0.0`, and the downstream `reattach_weight` fold kills it — but `owner_prior_const`
/// CAN be `-0.0` in principle (`block_gibbs::log_dirichlet_density` seeds `-log_b`, which is `-0.0` for a
/// uniform Dirichlet), so the claim is scoped rather than stated as universal. `log_prior_full` escapes into
/// `logPriors[]`, and Rust prints `-0.0` as `-0`, so a sign-of-zero flip is an observable byte difference.
#[inline]
pub(crate) fn full_prior_from_param(pp_no_bl: f64, bl_rate: Option<f64>, trait_c: f64, h: &History, mode2: Option<&Mode2State>) -> f64 {
    let p = pp_no_bl + log_bl_prior(h, bl_rate) + trait_c;
    match mode2 {
        Some(m2) => mode2_log_prior_onto(p, m2, &h.tree),
        None => p,
    }
}
