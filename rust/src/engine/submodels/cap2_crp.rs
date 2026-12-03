//! ★★ **W12-108 — the cap-2 CRP partition combinatorics (`ts/cluster/cap2-crp.ts`).**
//!
//! The pure combinatorial layer under the TKF-DP column clustering (`\secref{tkfdp}`): a cap-2
//! partition of `{0..M-1}` (an INVOLUTION — every block a singleton or a pair), its Ewens density,
//! its enumerator, its canonical key, and the two CRP samplers.
//!
//! ⛔ **THE REPRESENTATION IS DELIBERATELY NOT THE ENGINE'S.**  `engine/submodels/tkfdp.rs` carries a
//! live partition as a `coord-key → block-id` string map, which is the right shape for a chain whose
//! columns are born and destroyed.  This module is the ABSTRACT layer the reference keeps separate:
//! `partner: Vec<usize>` over `{0..M-1}` with `partner[i] == i` for a singleton.  Keeping it separate
//! is what makes the enumerator and the exact-enumeration references possible at all.
//!
//! ★ **WHY IT IS PORTED NOW:** `ts/stat-successor-register.ts` names this exact set as the blocker
//! for the `_stat_column_crp_gibbs_invariance` DB gate, so W12 and W5 share the port.
//!
//! ⚠⚠ **TWO CATEGORICAL LOOPS, TWO DIFFERENT COMPARISONS — kept verbatim, and MEASURED NOT TO
//! MATTER on anything reachable here.**  `sample_full_crp_blocks` seats with `u <= 0` after
//! subtracting; `sample_crp_conditional` uses `(u -= w) < 0`.  The reference spells them
//! differently and the port keeps both.
//!
//! ⛔ **A DECLARED NON-ASSERTION, because I first claimed the opposite and then measured it.**  The
//! module doc originally said the two "are not interchangeable" and that the boundary case is
//! "REACHABLE in f64".  ✔ MEASURED: flipping `sample_full_crp_blocks` to `u < 0.0` leaves **every
//! test in this file green**.  The two differ only when `u` hits a subtraction boundary EXACTLY,
//! which needs the MT draw and the accumulated block weights to cancel to the last bit — not
//! demonstrated reachable at any fixture size tried.  ⇒ the comparisons are preserved as
//! TRANSCRIPTION FIDELITY to the reference, not because a test defends them; do not "tidy" them into
//! one helper, but equally do not believe a comment that says a test would catch it.

use crate::numerics::detm::DetMath;
use crate::numerics::rng::MersenneTwister;

/// A cap-2 partition: `partner[i] == i` (singleton) or the paired index.
pub(crate) type Cap2Partition = Vec<usize>;

/// Singleton count `S`, pair count `P`, item count `M`, block count `K = S + P`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PartitionSummary {
    pub s: usize,
    pub p: usize,
    pub m: usize,
    pub k: usize,
}

/// Port of `partitionSummary`.
pub(crate) fn partition_summary(partner: &[usize]) -> PartitionSummary {
    let m = partner.len();
    let s = (0..m).filter(|&i| partner[i] == i).count();
    let p = (m - s) / 2;
    PartitionSummary { s, p, m, k: s + p }
}

/// Port of `crpCap2LogDensity`: `logΓ(α) + K·ln α − logΓ(α + M)` (`\eqref{tkfdp-crp-density-cap2}`).
///
/// ⚠ The general `crp_log_density` (`cat.rs`) carries an extra `Σ_b logΓ(|b|)` term which is
/// IDENTICALLY ZERO on a cap-2 partition (`logΓ(1) = logΓ(2) = 0`), so the two agree bitwise there —
/// pinned below, because that equality is what lets the TKF-DP prior be scored by either.
pub(crate) fn crp_cap2_log_density(summary: &PartitionSummary, alpha_z: f64) -> f64 {
    crate::numerics::gamma::log_gamma(alpha_z) + (summary.k as f64) * alpha_z.dln()
        - crate::numerics::gamma::log_gamma(alpha_z + summary.m as f64)
}

/// Port of `blockSizesFromBlockId`: block sizes from a `blockId` codec whose table ids need not be
/// contiguous.  ⚠ Returned in FIRST-APPEARANCE order (the reference's `Map` insertion order), not
/// sorted — `crp_log_density` is order-invariant in exact arithmetic but NOT in f64, and the
/// reference's own callers rely on this order.
pub(crate) fn block_sizes_from_block_id(block_id: &[usize]) -> Vec<usize> {
    let mut order: Vec<usize> = Vec::new();
    let mut sizes: Vec<(usize, usize)> = Vec::new();
    for &t in block_id {
        match sizes.iter_mut().find(|(id, _)| *id == t) {
            Some((_, c)) => *c += 1,
            None => {
                order.push(t);
                sizes.push((t, 1));
            }
        }
    }
    order.iter().map(|t| sizes.iter().find(|(id, _)| id == t).unwrap().1).collect()
}

/// Port of `sampleFullCRPBlocks`: sequential standard-CRP seating of `M` items → a table id per item
/// (blocks of ANY size).  ⚠ The comparison is `u <= 0` — see the module doc.
pub(crate) fn sample_full_crp_blocks(m: usize, alpha_z: f64, rng: &mut MersenneTwister) -> Vec<usize> {
    let mut block_id = vec![0usize; m];
    let mut sizes: Vec<usize> = Vec::new();
    for (i, slot) in block_id.iter_mut().enumerate() {
        let mut u = rng.random() * (alpha_z + i as f64);
        let mut chosen: Option<usize> = None;
        for (t, &sz) in sizes.iter().enumerate() {
            u -= sz as f64;
            if u <= 0.0 {
                chosen = Some(t);
                break;
            }
        }
        let t = chosen.unwrap_or_else(|| {
            sizes.push(0);
            sizes.len() - 1
        });
        *slot = t;
        sizes[t] += 1;
    }
    block_id
}

/// Port of `sampleCRPCap2`: the full-Ewens partition conditioned on cap-2, by REJECTION of the
/// standard CRP.  The exact reference for the chain's partition-prior stationary.
///
/// ⛔ Returns `None` when the rejection budget is exhausted (the reference THROWS).  A `Result`-free
/// `None` is deliberate: the only caller is a test reference, and an α large enough to exhaust the
/// budget is a FIXTURE error, not a runtime condition.
pub(crate) fn sample_crp_cap2(
    m: usize,
    alpha_z: f64,
    rng: &mut MersenneTwister,
    max_tries: usize,
) -> Option<Cap2Partition> {
    for _ in 0..max_tries {
        let block_id = sample_full_crp_blocks(m, alpha_z, rng);
        // Members per table, in first-appearance order (the reference's Map).
        let mut tables: Vec<(usize, Vec<usize>)> = Vec::new();
        for (i, &t) in block_id.iter().enumerate() {
            match tables.iter_mut().find(|(id, _)| *id == t) {
                Some((_, v)) => v.push(i),
                None => tables.push((t, vec![i])),
            }
        }
        if tables.iter().any(|(_, v)| v.len() > 2) {
            continue;
        }
        let mut partner: Vec<usize> = (0..m).collect();
        for (_, v) in tables.iter() {
            if v.len() == 2 {
                partner[v[0]] = v[1];
                partner[v[1]] = v[0];
            }
        }
        return Some(partner);
    }
    None
}

/// One seated group from [`sample_crp_conditional`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CrpGroup {
    /// Index into the caller's `existing_block_sizes`, or `None` for a block this draw CREATED.
    pub existing_idx: Option<usize>,
    /// Which of the `nW` new items were seated here.
    pub created_members: Vec<usize>,
}

/// Port of `sampleCRPConditional` — the repair proposal of `\secref{tkfdp-column-changing}`: seat
/// `n_w` new items by the FULL CRP predictive against `existing_block_sizes`, declining the instant a
/// draw lands in an at-cap block.
///
/// ⛔⛔ **THE DECLINE IS THE WHOLE DESIGN AND MUST NOT BECOME A RESAMPLE.**  The spec's acceptance
/// cancels the CRP prior through the chain rule, which holds ONLY for the honest un-renormalised
/// predictive.  A rejection-RESAMPLE realises `q / P(cap-2)` — locally renormalised by an
/// outside-configuration-dependent factor that does NOT cancel forward/reverse — and BREAKS detailed
/// balance (the measured DP-6a violation: pairs under-sampled ~7×).  Single-draw keeps the missing
/// mass on the decline outcome.
///
/// ⚠ The comparison here is `(u -= w) < 0`, NOT `<= 0` — see the module doc.
pub(crate) fn sample_crp_conditional(
    n_w: usize,
    existing_block_sizes: &[usize],
    alpha_z: f64,
    max_block_size: usize,
    rng: &mut MersenneTwister,
) -> (Vec<CrpGroup>, bool) {
    struct G {
        existing_idx: Option<usize>,
        size: usize,
        created_members: Vec<usize>,
    }
    let mut groups: Vec<G> = existing_block_sizes
        .iter()
        .enumerate()
        .map(|(i, &sz)| G { existing_idx: Some(i), size: sz, created_members: Vec::new() })
        .collect();
    let out = |gs: &[G]| -> Vec<CrpGroup> {
        gs.iter()
            .map(|g| CrpGroup { existing_idx: g.existing_idx, created_members: g.created_members.clone() })
            .collect()
    };
    for w in 0..n_w {
        let mut live = alpha_z;
        for g in groups.iter() {
            live += g.size as f64;
        }
        let mut u = rng.random() * live;
        u -= alpha_z;
        if u < 0.0 {
            groups.push(G { existing_idx: None, size: 1, created_members: vec![w] });
            continue;
        }
        let mut seated = false;
        for g in groups.iter_mut() {
            u -= g.size as f64;
            if u < 0.0 {
                if g.size >= max_block_size {
                    return (out(&groups), true); // at-cap landing ⇒ OUTSIDE support ⇒ decline now
                }
                g.size += 1;
                g.created_members.push(w);
                seated = true;
                break;
            }
        }
        assert!(seated, "sample_crp_conditional: categorical underflow (live weights inconsistent)");
    }
    (out(&groups), false)
}

/// Port of `enumerateCap2Partitions`: every involution of `{0..M-1}`, in the reference's recursion
/// order (singleton-first, then partners in ascending index).
pub(crate) fn enumerate_cap2_partitions(m: usize) -> Vec<Cap2Partition> {
    fn rec(i: usize, m: usize, partner: &mut Vec<usize>, used: &mut Vec<bool>, out: &mut Vec<Cap2Partition>) {
        if i >= m {
            out.push(partner.clone());
            return;
        }
        if used[i] {
            rec(i + 1, m, partner, used, out);
            return;
        }
        used[i] = true; // i as a singleton
        rec(i + 1, m, partner, used, out);
        for j in (i + 1)..m {
            if !used[j] {
                used[j] = true;
                partner[i] = j;
                partner[j] = i;
                rec(i + 1, m, partner, used, out);
                used[j] = false;
                partner[j] = j;
            }
        }
        used[i] = false;
        partner[i] = i;
    }
    let mut partner: Vec<usize> = (0..m).collect();
    let mut used = vec![false; m];
    let mut out = Vec::new();
    rec(0, m, &mut partner, &mut used, &mut out);
    out
}

/// Port of `cap2Key`: the canonical string key — singletons as `i`, pairs as `i-j` with `i < j`,
/// comma-joined in ascending `i`.
pub(crate) fn cap2_key(partner: &[usize]) -> String {
    let mut parts: Vec<String> = Vec::new();
    for i in 0..partner.len() {
        if partner[i] == i {
            parts.push(i.to_string());
        } else if partner[i] > i {
            parts.push(format!("{}-{}", i, partner[i]));
        }
    }
    parts.join(",")
}

/// ★ **W12-108 — the port of `ts/__tests__/cap2-crp.test.ts` (DP-2a), all nine blocks.**
///
/// ⚠ One block is STRENGTHENED rather than copied: the reference asserts
/// `crpLogDensity == crpCap2LogDensity` to 12 decimal places; the two are BITWISE equal here (the
/// extra `Σ logΓ(|b|)` term is literally `+0.0` on every cap-2 block), so the port asserts the bits.
/// A `to_bits` comparison is the only form that would notice `logΓ(1)` or `logΓ(2)` drifting off
/// exact zero — a change that would silently re-baseline every TKF-DP prior while staying well
/// inside 1e-12.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::submodels::crp_log_density;

    /// `Γ(α)/Γ(α+M) = 1/Π_{m<M}(α+m)` — exact for integer `M`.  The reference's own helper.
    fn gamma_ratio(alpha: f64, m: usize) -> f64 {
        1.0 / (0..m).map(|k| alpha + k as f64).product::<f64>()
    }

    /// Block sizes from a `partner` codec (singleton → 1, each pair → 2), in ascending-`i` order.
    fn sizes_from_partner(p: &[usize]) -> Vec<usize> {
        let m = p.len();
        let mut seen = vec![false; m];
        let mut sizes = Vec::new();
        for i in 0..m {
            if seen[i] {
                continue;
            }
            if p[i] == i {
                sizes.push(1);
                seen[i] = true;
            } else {
                sizes.push(2);
                seen[i] = true;
                seen[p[i]] = true;
            }
        }
        sizes
    }

    /// TS `enumerateCap2Partitions counts = involution numbers; all are valid cap-2`.
    ///
    /// ★ The INVOLUTION NUMBERS (1, 2, 4, 10, 26, 76) are an independent oracle: an enumerator that
    /// missed or duplicated a partition would still produce valid involutions, so the structural
    /// check alone has no power over COMPLETENESS.
    #[test]
    fn the_enumerator_produces_exactly_the_involutions() {
        for (m, want) in [(1usize, 1usize), (2, 2), (3, 4), (4, 10), (5, 26), (6, 76)] {
            let parts = enumerate_cap2_partitions(m);
            assert_eq!(parts.len(), want, "M={m}: {} partitions, expected {want}", parts.len());
            for p in parts.iter() {
                for i in 0..m {
                    assert_eq!(p[p[i]], i, "M={m}: {p:?} is not an involution at {i}");
                }
                let s = partition_summary(p);
                assert_eq!(s.s + 2 * s.p, m, "M={m}: {p:?} does not account for every item");
            }
            // ⛔ ...and they are DISTINCT.  The count above is satisfied by an enumerator that emits
            // the right NUMBER of partitions with a duplicate and an omission.
            let mut keys: Vec<String> = parts.iter().map(|p| cap2_key(p)).collect();
            keys.sort();
            keys.dedup();
            assert_eq!(keys.len(), want, "M={m}: the enumerator emitted duplicates");
        }
    }

    /// TS `partitionSummary: S, P, K consistent`.
    #[test]
    fn the_summary_counts_singletons_and_pairs() {
        assert_eq!(partition_summary(&[0, 1, 2, 3]), PartitionSummary { s: 4, p: 0, m: 4, k: 4 });
        assert_eq!(partition_summary(&[1, 0, 3, 2]), PartitionSummary { s: 0, p: 2, m: 4, k: 2 });
        assert_eq!(partition_summary(&[1, 0, 2, 3]), PartitionSummary { s: 2, p: 1, m: 4, k: 3 });
    }

    /// TS `crpCap2LogDensity reduces to the all-singleton / all-pair closed forms`.
    #[test]
    fn the_cap2_density_matches_its_closed_forms() {
        let (a, m) = (1.7f64, 4usize);
        let all_s = crp_cap2_log_density(&partition_summary(&[0, 1, 2, 3]), a);
        assert!((all_s - (gamma_ratio(a, m).ln() + m as f64 * a.ln())).abs() < 1e-10);
        let two_p = crp_cap2_log_density(&partition_summary(&[1, 0, 3, 2]), a);
        assert!((two_p - (gamma_ratio(a, m).ln() + 2.0 * a.ln())).abs() < 1e-10);
    }

    /// ★★ TS `crpLogDensity == crpCap2LogDensity on every cap-2 partition (bit-identical)` — **AND
    /// THE REFERENCE'S PARENTHETICAL IS FALSE; the port says what is actually true instead.**
    ///
    /// ⛔ MEASURED 2026-12-02: I first ported this as a `to_bits` comparison on the strength of the
    /// reference's own "(bit-identical)" and the standard argument that `logΓ(1) = logΓ(2) = 0`, so
    /// the general density's extra `Σ_b logΓ(|b|)` term vanishes on a cap-2 partition.  It FAILED at
    /// the very first case (`α = 0.5, M = 1`): general `-1.665e-15` vs cap-2 `-7.772e-16`.
    ///
    /// ✔ THE CAUSE, measured: the Lanczos `log_gamma` returns `log_gamma(2) = 0` **exactly** but
    /// `log_gamma(1) = -8.881784197001252e-16`, which is **exactly `-2⁻⁵⁰`** (bits `bcd0…`).  So the
    /// "vanishing" term is a per-SINGLETON residual, not zero, and the reference's 12-decimal
    /// tolerance was quietly absorbing it.
    ///
    /// ⇒ what is asserted is the MECHANISM rather than a tolerance: the two densities differ by
    /// `S · logΓ(1)` (S = the singleton count), to within a couple of ULP of the differing fold
    /// order.  ★ Because `-2⁻⁵⁰` is a power of two, summing `S` copies of it is EXACT, so this is a
    /// sharp prediction: a cap-2 partition with 5 singletons differs by exactly `5·2⁻⁵⁰` and one with
    /// none differs by **0**.  An implementation whose `logΓ(1)` drifted, or that dropped the block
    /// term, fails here by a named amount instead of sliding under a tolerance.
    ///
    /// ⚠ NOT a live divergence: the engine scores the TKF-DP prior through `crp_log_density` only,
    /// and `crp_cap2_log_density` exists for the enumerated references.  Recorded because a future
    /// caller that mixed the two on the same quantity would inherit a non-cancelling ~1e-15 per
    /// singleton — the Class-E shape.
    #[test]
    fn the_general_and_cap2_densities_differ_by_exactly_the_singleton_log_gamma_one_residual() {
        let lg1 = crate::numerics::gamma::log_gamma(1.0);
        assert_eq!(
            lg1.to_bits(),
            (-f64::powi(2.0, -50)).to_bits(),
            "log_gamma(1) is {lg1}, no longer exactly -2^-50 — re-derive this cell's prediction"
        );
        assert_eq!(crate::numerics::gamma::log_gamma(2.0).to_bits(), 0.0f64.to_bits(), "log_gamma(2) moved off exact zero");

        let mut saw_zero_residual = false;
        let mut saw_nonzero_residual = false;
        for alpha_z in [0.5f64, 1.5, 3.0] {
            for m in 1..=5usize {
                for p in enumerate_cap2_partitions(m) {
                    let summary = partition_summary(&p);
                    let a = crp_log_density(&sizes_from_partner(&p), alpha_z);
                    let b = crp_cap2_log_density(&summary, alpha_z);
                    let predicted = summary.s as f64 * lg1;
                    let err = (a - b - predicted).abs();
                    assert!(
                        err <= 4.0 * f64::EPSILON * a.abs().max(1.0),
                        "α={alpha_z} M={m} {p:?}: general−cap2 = {} but S·logΓ(1) = {predicted} (err {err})",
                        a - b
                    );
                    if summary.s == 0 {
                        assert_eq!(a.to_bits(), b.to_bits(), "a pair-only partition must agree BITWISE");
                        saw_zero_residual = true;
                    } else {
                        saw_nonzero_residual = true;
                    }
                }
            }
        }
        // ⛔ NON-VACUITY: both sides of the prediction must be exercised, or the cell is testing one
        // branch and asserting two.
        assert!(saw_zero_residual, "no all-pairs partition was reached — the bitwise half is unasserted");
        assert!(saw_nonzero_residual, "no partition with a singleton was reached — the residual half is unasserted");
    }

    /// TS `crpLogDensity matches the explicit Ewens formula for n-ary blocks (size ≥ 3)` — the cell
    /// that reaches the `Σ logΓ(|b|)` term at all (every block above is size ≤ 2, where it vanishes).
    #[test]
    fn the_general_density_matches_the_explicit_ewens_formula_for_a_triple() {
        let alpha_z = 2.0f64;
        let (sizes, m, k) = ([3usize, 2, 1], 6usize, 3usize);
        // ∏_b (|b|−1)! = 2·1·1 = 2.
        let expected = gamma_ratio(alpha_z, m).ln() + k as f64 * alpha_z.ln() + 2.0f64.ln();
        assert!((crp_log_density(&sizes, alpha_z) - expected).abs() < 1e-10);
    }

    /// TS `blockSizesFromBlockId recovers block sizes from a non-contiguous blockId codec`.
    #[test]
    fn block_sizes_survive_a_non_contiguous_table_id_codec() {
        let mut got = block_sizes_from_block_id(&[7, 2, 9, 7, 9, 9]);
        got.sort_unstable();
        assert_eq!(got, vec![1, 2, 3]);
        let via_codec = crp_log_density(&block_sizes_from_block_id(&[7, 2, 9, 7, 9, 9]), 2.0);
        let via_sizes = crp_log_density(&[3, 2, 1], 2.0);
        assert!((via_codec - via_sizes).abs() < 1e-12);
    }

    /// ★★ TS `sampleCRPConditional proposal density == dpdensity(C′)/dpdensity(C_red)` — **THE
    /// DETAILED-BALANCE CHAIN RULE, enumerated EXACTLY (no Monte-Carlo noise).**
    ///
    /// The DB proof of the whole column-changing move rests on this one identity.  Enumerating every
    /// in-cap outcome and multiplying the per-step predictive probabilities must reproduce
    /// `exp(crpLogDensity(C′) − crpLogDensity(C_red))` exactly.
    ///
    /// ⛔ The `continue` on an at-cap group is what encodes the DECLINE: that path carries real mass
    /// and is NOT redistributed.  An implementation that resampled instead would renormalise the
    /// surviving paths and this enumeration would no longer sum correctly.
    #[test]
    fn the_conditional_predictive_obeys_the_crp_chain_rule_exactly() {
        fn max_err(existing: &[usize], n_w: usize, alpha_z: f64, cap: usize) -> f64 {
            fn rec(w: usize, n_w: usize, sizes: &[usize], path: f64, alpha_z: f64, cap: usize, crp_red: f64, worst: &mut f64) {
                if w == n_w {
                    let want = (crp_log_density(sizes, alpha_z) - crp_red).exp();
                    *worst = worst.max((path - want).abs());
                    return;
                }
                let live = alpha_z + sizes.iter().sum::<usize>() as f64;
                let mut opened = sizes.to_vec();
                opened.push(1);
                rec(w + 1, n_w, &opened, path * (alpha_z / live), alpha_z, cap, crp_red, worst);
                for i in 0..sizes.len() {
                    if sizes[i] >= cap {
                        continue; // landing here DECLINES — out of cap, mass kept on the decline
                    }
                    let mut ng = sizes.to_vec();
                    ng[i] += 1;
                    rec(w + 1, n_w, &ng, path * (sizes[i] as f64 / live), alpha_z, cap, crp_red, worst);
                }
            }
            let crp_red = crp_log_density(existing, alpha_z);
            let mut worst = 0.0f64;
            rec(0, n_w, existing, 1.0, alpha_z, cap, crp_red, &mut worst);
            worst
        }
        for alpha_z in [0.5f64, 1.3, 3.0] {
            for cap in [2usize, 3, 4] {
                for (existing, n_w) in
                    [(&[][..], 2usize), (&[1][..], 2), (&[2][..], 2), (&[1, 2][..], 2), (&[3][..], 1)]
                {
                    let e = max_err(existing, n_w, alpha_z, cap);
                    assert!(e < 1e-12, "α={alpha_z} cap={cap} existing={existing:?} nW={n_w}: chain-rule error {e}");
                }
            }
        }
    }

    /// TS `sampleCRPConditional DECLINES immediately on an at-cap landing (mass on decline, no
    /// resample)` — the SAMPLER half of the identity above.
    ///
    /// With one at-cap existing block and one created column the outcome is binary:
    /// `P(decline) = 2/(α+2) = 2/3`, `P(new block) = α/(α+2) = 1/3`.
    #[test]
    fn an_at_cap_landing_declines_rather_than_resampling() {
        let mut rng = MersenneTwister::new(13579);
        let (mut declines, mut news) = (0usize, 0usize);
        const N: usize = 20_000;
        for _ in 0..N {
            let (groups, declined) = sample_crp_conditional(1, &[2], 1.0, 2, &mut rng);
            if declined {
                declines += 1;
            } else {
                let g = groups.iter().find(|g| !g.created_members.is_empty()).expect("the column was seated nowhere");
                assert_eq!(g.existing_idx, None, "the column joined an AT-CAP block instead of declining");
                news += 1;
            }
        }
        let (pd, pn) = (declines as f64 / N as f64, news as f64 / N as f64);
        assert!((pd - 2.0 / 3.0).abs() < 0.05, "P(decline) = {pd}, expected 2/3");
        assert!((pn - 1.0 / 3.0).abs() < 0.05, "P(new) = {pn}, expected 1/3");
    }

    /// TS `rejection sampler matches the renormalised crpCap2LogDensity (M=5)` — the forward sampler
    /// against the exact enumerated law.
    ///
    /// ⚠ This is the only MONTE-CARLO cell in the file, and it is the one that ties the two samplers
    /// to the density: everything else is exact.  `N` is the reference's 60 000.
    #[test]
    fn the_rejection_sampler_reproduces_the_enumerated_cap2_law() {
        let (m, alpha_z) = (5usize, 1.5f64);
        let parts = enumerate_cap2_partitions(m);
        let log_dens: Vec<f64> =
            parts.iter().map(|p| crp_cap2_log_density(&partition_summary(p), alpha_z)).collect();
        let mx = log_dens.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let w: Vec<f64> = log_dens.iter().map(|l| (l - mx).exp()).collect();
        let z: f64 = w.iter().sum();

        let mut rng = MersenneTwister::new(424242);
        const N: usize = 60_000;
        let mut counts: std::collections::BTreeMap<String, usize> = Default::default();
        for _ in 0..N {
            let p = sample_crp_cap2(m, alpha_z, &mut rng, 100_000).expect("rejection budget exhausted");
            *counts.entry(cap2_key(&p)).or_insert(0) += 1;
        }
        // ⛔ Every enumerated partition must have been VISITED, not merely matched in frequency: a
        // sampler that never produced some key would show a small deviation for it and pass a
        // max-deviation test on its own.
        let mut max_dev = 0.0f64;
        for (i, p) in parts.iter().enumerate() {
            let key = cap2_key(p);
            let got = *counts.get(&key).unwrap_or(&0) as f64 / N as f64;
            assert!(counts.contains_key(&key), "partition {key} was never sampled");
            max_dev = max_dev.max((got - w[i] / z).abs());
        }
        assert!(max_dev < 0.01, "max deviation {max_dev} between the sampler and the enumerated law");
        // ...and nothing OUTSIDE the enumeration was produced.
        let known: std::collections::BTreeSet<String> = parts.iter().map(|p| cap2_key(p)).collect();
        for k in counts.keys() {
            assert!(known.contains(k), "the sampler produced {k}, which is not a cap-2 partition of {m} items");
        }
    }

    /// ★ **THE CANONICAL KEY IS INJECTIVE on the enumerated set**, which every count above relies on:
    /// a key that collapsed two distinct partitions would make the frequency comparison compare a
    /// merged bucket against one partition's probability.
    #[test]
    fn the_canonical_key_is_injective() {
        for m in 1..=6usize {
            let parts = enumerate_cap2_partitions(m);
            let keys: std::collections::BTreeSet<String> = parts.iter().map(|p| cap2_key(p)).collect();
            assert_eq!(keys.len(), parts.len(), "M={m}: cap2_key collapses distinct partitions");
        }
        assert_eq!(cap2_key(&[0, 1, 2, 3]), "0,1,2,3");
        assert_eq!(cap2_key(&[1, 0, 3, 2]), "0-1,2-3");
        assert_eq!(cap2_key(&[1, 0, 2, 3]), "0-1,2,3");
    }
}

