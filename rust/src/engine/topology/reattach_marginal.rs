//! M3b deferred-pendant BMTR — the pendant MARGINAL weight (`\secref{deferredpendant}`).
//!
//! Port of `ts/reattach-marginal.ts`.  The deferred variant of the batched reattachment
//! Rao-Blackwellises the pendant alignment `φ_mx`: instead of SAMPLING a pendant per candidate and
//! scoring that one state path, it scores each candidate by `log Σ_φ target` — the pendant marginal
//! — and samples the pendant for the WINNER alone, after selection.
//!
//! ⛔⛔ **THE CORRECTNESS IS THE MATCHED-REVERSE INVOLUTION, NOT WEIGHT-MATCHING.**  `deferredWeight`
//! and the sampled-pendant estimate DIVERGE (TS measures ~0.4 nat on gapped pendants) and that is
//! not a defect: the same source `temp_tree` and the same midpoint draws are used, and ONLY `φ_mx`
//! is marginalised and then re-drawn.  ⇒ do NOT "fix" a difference between the two weights; a gate
//! that asserted they agree would be asserting something the design does not claim.
//!
//! ★ The RB is EXACT because the winner's pendant is the weight-tilted draw
//! `q·W/W_marg = target/Σ target = π(φ | c*)`, which IS `align_nodes`' Forward traceback — so
//! select-by-`W_marg` then Gibbs-draw-the-winner's-pendant reproduces the joint exactly.

use rustc_hash::FxHashSet;

use crate::engine::*;
use crate::kernels::tkf92::{tkf92_joint_log_transition, tkf92_root_length_log_prob};
use crate::numerics::math::NEG_INF;
use crate::tree::{canonical_root, directed_topology, Node};

/// The CANDIDATE-VARYING, Forward-INDEPENDENT half of the deferred weight (TS `deferredWeightPrep`).
///
/// ★ It is split from the `O(Lm·Lx)` pendant Forward on purpose: the Forwards are the batchable work
/// (one dispatch, shared descendant), and everything here is a peel plus a few column evaluations.
pub(crate) struct DeferredPrep {
    /// `logHistoryRootPSWM(h_m, m)` — m's profile, the Forward's ANCESTOR argument.
    pub(crate) seqm: Vec<Vec<f64>>,
    /// Σ `ColumnLogProb` over the columns of `h_m` that do NOT contain `m` and DO contain the root.
    ///
    /// ⛔ The predicate is TS's verbatim (`if (nodes.has(m) || !nodes.has(root)) continue`): a column
    /// containing `m` is scored by the pendant Forward instead, and a column not reaching the root is
    /// not part of this history's likelihood.  Getting either half wrong double-counts or drops a
    /// column, and the error is a smooth offset that no structural assertion would catch.
    pub(crate) m_invisible_sub: f64,
    /// `logIndel(h_m)` — the base TKF92 indel likelihood of the pendant-less history.
    pub(crate) log_indel_rest: f64,
    /// `h_m.seqLen[m]` — m's length, for the root-length correction.
    pub(crate) lm: usize,
}

/// Port of `ts/reattach-marginal.ts deferredWeightPrep`.
pub(crate) fn deferred_weight_prep(
    h_m: &History, m: Node, space: SubSpace, indel_factor: &IndelFactor,
) -> DeferredPrep {
    let seqm = log_history_root_pswm(h_m, m, space);
    let tree = h_m.edges();
    let root = canonical_root(&tree);
    let dir = directed_topology(&tree, root);
    let post = crate::tree::postorder_from_dir(&dir, root);
    let msa = build_msa(h_m, root, &dir, &post);
    let spec = space.peel_spec();
    let (params, branch) = build_felsenstein_params_spec(h_m, root, &spec, space.block_a(), space.table());
    let a = params.alphabet_size;
    let mut scratch = FelsensteinProbspaceScratch::new(params.n_nodes, a);
    let mut m_invisible_sub = 0.0f64;
    for col in &msa {
        let present: FxHashSet<Node> = col.iter().map(|&(n, _)| n).collect();
        // TS: `if (nodes.has(m) || !nodes.has(root)) continue;`
        if present.contains(&m) || !present.contains(&root) {
            continue;
        }
        let column_nodes: Vec<Node> = col.iter().map(|&(n, _)| n).collect();
        let mut leaf_residues: Vec<(Node, u8)> = Vec::new();
        for &(n, pos) in col {
            if let Some(seq) = h_m.seq(n) {
                if pos < seq.len() {
                    leaf_residues.push((n, seq[pos] as u8));
                }
            }
        }
        let sroot = subtree_root(&present, root, &dir);
        m_invisible_sub +=
            column_log_prob_probspace(&params, &branch, &column_nodes, &leaf_residues, sroot, &mut scratch);
    }
    let log_indel_rest = indel_factor.log_indel(h_m);
    let lm = h_m.seq_len.get(&m).copied().unwrap_or(seqm.len());
    DeferredPrep { seqm, m_invisible_sub, log_indel_rest, lm }
}

/// The pendant MARGINAL `getLogForward` for one candidate (TS's `tsBatchForward` element).
///
/// ⚠ FULL envelope, deliberately: TS passes `FullEnvelope(seqm.length, seqx.length, nStates)`, so the
/// marginal is over EVERY pendant alignment.  A banded marginal would be a different quantity, and the
/// RB identity rests on this being the same normaliser the winner's traceback draws from.
pub(crate) fn deferred_pendant_log_forward(
    seqm: &Vec<Vec<f64>>, seqx: &Vec<Vec<f64>>, l_mx: f64,
    space: SubSpace, lambda: f64, mu: f64, r_frag: f64,
) -> f64 {
    let (a, aug, mix) = (space.block_a(), space.aug(), space.mix());
    let log_trans = tkf92_joint_log_transition(lambda, mu, r_frag, l_mx, mix.t_indel);
    let (log_sub, log_ins, log_del) = build_smide_emission_tables(space, l_mx);
    build_fwd_matrix(&log_trans, &log_sub, &log_ins, &log_del, seqm, seqx, aug, a, None)
        .get_log_forward()
}

/// `deferredWeight = (getLogForward + mInvisibleSub + logIndelRest) − tkf92RootLengthLogProb(Lm)`
/// (TS `ts/reattach-marginal.ts`).
///
/// ⛔ The root-length SUBTRACTION is the part that is easy to drop and impossible to see afterwards:
/// `logIndelRest` already carries `h_m`'s per-node root-length prior, which for `m` is about to be
/// re-supplied by the pendant Forward's own joint pair HMM.  Without the subtraction `m`'s length
/// prior is counted TWICE, which biases the candidate ranking smoothly — no structural check fires.
pub(crate) fn deferred_weight(
    prep: &DeferredPrep, get_log_forward: f64, lambda: f64, mu: f64, r_frag: f64, t_indel: f64,
) -> f64 {
    let log_w = get_log_forward + prep.m_invisible_sub + prep.log_indel_rest;
    let correction = tkf92_root_length_log_prob(prep.lm, lambda, mu, r_frag, t_indel);
    if log_w == NEG_INF && correction == NEG_INF {
        return NEG_INF; // safeLogSub: (−∞) − (−∞) must not be NaN
    }
    log_w - correction
}

/// Sample the WINNER's pendant against its OWN sampled midpoint (TS `ts/mcmc.ts
/// sampleDeferredWinnerPendant`).
///
/// ★ **THIS IS THE RAO-BLACKWELL FIREWALL, and it must run AFTER selection and OUTSIDE the accept.**
/// `h_prime_placeholder` is the winner's `prune_graft_deferred_forward` output — `h_m` plus the
/// placeholder no-match pendant.  Strip the placeholder and draw the real `(m,x)` pendant from
/// `align_nodes`' Forward, which is EXACTLY the conditional `π(φ_mx | m)`.  It does NOT enter the MTM
/// acceptance (that used the pendant-MARGINAL weight), so the draw cannot bias the chain — it is the
/// Gibbs completion of a state the marginal already accepted.
///
/// ⚠ The guide is built only when the band is FINITE.  TS's `MakePairGuide` always returns one, but at
/// `band_width = ∞` — the native default, and this project's standing posture — it is inert, and
/// `align_nodes` only requires `Some` when the band confines.  Same condition `split_and_align` uses.
#[allow(clippy::too_many_arguments)]
pub(crate) fn sample_deferred_winner_pendant<R: FnMut() -> f64>(
    j: Node, x: Node, l: Node, n: Node,
    original_history: &History, h_prime_placeholder: &History,
    space: SubSpace, lambda: f64, mu: f64, r_frag: f64, band_width: f64, rng: &mut R,
) -> History {
    let m = j;
    let (h_m, h_x, l_mx) = delete_branch(h_prime_placeholder, m, x);
    let guide = if band_width.is_finite() {
        let g_root = canonical_root(&original_history.tree);
        let g_dir = directed_topology(&original_history.tree, g_root);
        let g_post = crate::tree::postorder_from_dir(&g_dir, g_root);
        let guide_msa = build_msa(original_history, g_root, &g_dir, &g_post);
        // TS passes `relayFwd = nearFarEndpoints(originalHistory.tree, x, l, n)[0]` — the NEAR endpoint
        // of the target edge, the same relay `split_and_align`'s forward frame uses.
        let k_relay = near_far_endpoints(&original_history.tree, x, l, n).0;
        Some(compose_pairwise(
            &oriented_pairs(&h_m, make_branch_key(m, k_relay), m),
            &get_pair(&guide_msa, k_relay, x),
        ))
    } else {
        None
    };
    let (phi_mx, _log_prob, _log_fwd) = align_nodes(
        &h_m, m, &h_x, x, l_mx, space, lambda, mu, r_frag, None,
        guide.as_deref(), band_width, None, None, rng,
    );
    add_branch(m, x, &h_m, &h_x, l_mx, state_path_to_pair_align(&phi_mx))
}

/// The forward + home pendant-MARGINAL targets for one BMTR candidate under `--bmtr-defer-pendant`
/// (TS `mcmc-runner.ts`, the `if (deferPendant)` arm).
///
/// `bd.h_prime` carries the PLACEHOLDER pendant, so deleting `(m,x)` from it recovers exactly the
/// `(h_m, h_x, l_mx)` the deferred weight is defined over; `base` is the direction's current history,
/// whose `(j,x)` deletion gives the HOME split.
///
/// ⚠ `l_mx` is passed in rather than taken from the delete, because the proposal DREW it (the
/// log-normal pendant multiplier) and `add_branch` stored it — reading it back would be the same
/// value, but the parameter makes the provenance explicit at the call site.
#[allow(clippy::too_many_arguments)]
pub(crate) fn deferred_targets(
    bd: &PgaBreakdown, base: &History, j: Node, x: Node, l_mx: f64,
    spaces: PeelSpaces, lambda: f64, mu: f64, r_frag: f64, indel_factor: &IndelFactor,
) -> (f64, f64) {
    if !bd.valid {
        return (NEG_INF, NEG_INF);
    }
    let space = spaces.proposal().sub();
    let t_indel = space.mix().t_indel;
    let m = j;
    let one = |h: &History, pend_len: f64| -> f64 {
        let (h_m, h_x, stored_len) = delete_branch(h, m, x);
        let prep = deferred_weight_prep(&h_m, m, space, indel_factor);
        let seqx = log_history_root_pswm(&h_x, x, space);
        let ell = if pend_len.is_finite() { pend_len } else { stored_len };
        let fwd = deferred_pendant_log_forward(&prep.seqm, &seqx, ell, space, lambda, mu, r_frag);
        deferred_weight(&prep, fwd, lambda, mu, r_frag, t_indel)
    };
    (one(&bd.h_prime, l_mx), one(base, f64::INFINITY))
}

// ============================================================================
// M3b deferred-pendant guards.
//
// ⛔⛔ THESE EXIST BECAUSE THE CHAIN-LEVEL GATE IS MEASURED BLIND TO TWO OF THEM.  The deferred weight
// appears on BOTH sides of `log_a = log_zf − log_zr`, so a term perturbed the same way everywhere is
// very nearly COMMON-MODE: ✔ scaling `get_log_forward` by 1.05 (a ~1.25-nat shift per candidate) and
// DROPPING the `tkf92_root_length_log_prob(Lm)` correction outright both leave `-o` AND the full
// `--trace --thinning 1` BYTE-IDENTICAL, on a gapped fixture where `Lm` demonstrably varies.  The
// cross-tier byte gate catches an ASYMMETRIC defect (swapping the two targets moves acceptance
// 9/17 → 13/17) but not a symmetric one.  ⇒ the W5-37 discipline: when a gate is measured blind to a
// defect, MOVE the assertion rather than loosen the gate.
// ============================================================================
#[cfg(test)]
mod deferred_weight_tests {
    use super::*;
    use crate::engine::{HistoryData, PairwiseData};
    use crate::kernels::tkf92::tkf92_root_length_log_prob;

    fn fixture() -> History {
        let ung: Vec<[usize; 2]> = (0..4).map(|i| [i, i]).collect();
        History::from_data(&HistoryData {
            edges: vec![[0, 3], [1, 3], [2, 3]],
            branch_length: vec![(0, 3, 0.3), (1, 3, 0.5), (2, 3, 0.7)],
            seq_len: vec![(0, 4), (1, 4), (2, 4), (3, 4)],
            seqs: vec![(0, vec![0, 1, 2, 3]), (1, vec![0, 1, 3, 3]), (2, vec![1, 1, 2, 3])],
            pairwise: vec![
                PairwiseData { lo: 0, hi: 3, pairs: ung.clone() },
                PairwiseData { lo: 1, hi: 3, pairs: ung.clone() },
                PairwiseData { lo: 2, hi: 3, pairs: ung },
            ],
        })
    }

    /// ⛔ Inlined rather than a `-> SubSpace<'static>` helper: `SubSpace` BORROWS, so a helper would
    /// need either a threaded lifetime or an `unsafe` transmute — and this crate is `unsafe`-free by
    /// a clippy gate.  A macro keeps the borrows in the caller's scope where they belong.
    macro_rules! jc_setup {
        ($q:ident, $pi:ident, $table:ident, $space:ident) => {
            let $pi = vec![0.25; 4];
            let $q = crate::kernels::block_gibbs::build_gtr_q(&[1.0; 6], &$pi, true);
            let $table = ObsTable::default();
            let mix = MixtureCfg { p_inv: 0.0, gamma_alpha: 1.0, gamma_k: 1, t_sub: 1.0, t_indel: 1.0 };
            let $space = SubSpace::new(&$q, &$pi, mix, &$table);
        };
    }

    /// **`deferredWeight = logW − tkf92RootLengthLogProb(Lm)`, and the subtraction is NOT optional.**
    ///
    /// ★ Why the correction is there at all: `getLogForward` is the pendant pair HMM's own marginal,
    /// which ALREADY carries `m`'s root-length geometric; `logIndelRest` carries it a second time for
    /// the rest of the tree.  Subtracting it once removes the double count.  ⚠ TS states this as the
    /// "state-path-augmentation offset", which reads like a correction for summing over state paths —
    /// it is not; it is a length-prior double count, and enumerating DISTINCT alignments (not state
    /// paths) is what makes `Forward = Σ_align 2F1` exact.
    ///
    /// ⛔ NON-VACUITY IS LOAD-BEARING: the correction cancels wherever `Lm` is constant across the
    /// candidates, which is the common case on a gapless fixture — so the test asserts the subtrahend
    /// is substantively non-zero, else it would pass against `correction = 0.0`.
    #[test]
    fn the_deferred_weight_subtracts_ms_root_length_prior_exactly_once() {
        let h = fixture();
        jc_setup!(_q, _pi, _table, space);
        let indel = IndelFactor::Rates { lambda: 0.05, mu: 0.06, r: 0.4, temp_indel: 1.0 };
        let (lambda, mu, r_frag) = (0.05, 0.06, 0.4);

        let prep = deferred_weight_prep(&h, 3, space, &indel);
        assert_eq!(prep.lm, 4, "the fixture's internal node carries 4 residues");
        let correction = tkf92_root_length_log_prob(prep.lm, lambda, mu, r_frag, 1.0);
        assert!(
            correction.is_finite() && correction.abs() > 0.5,
            "NON-VACUITY: the root-length subtrahend is {correction}; a near-zero one would let this \
             test pass against a deferred weight that never subtracts it"
        );

        for &fwd in &[-25.6f64, -31.7, -22.0] {
            let got = deferred_weight(&prep, fwd, lambda, mu, r_frag, 1.0);
            let want = (fwd + prep.m_invisible_sub + prep.log_indel_rest) - correction;
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "deferredWeight must be logW − rootLen(Lm) EXACTLY (got {got}, want {want})"
            );
        }
    }

    /// **`−∞` propagates rather than becoming `NaN` — and the TWO-SIDED guard is DECLARED
    /// UNREACHABLE rather than presented as a defence.**
    ///
    /// ✔ WHAT IS REAL AND IS ASSERTED: an unreachable pendant gives `getLogForward = −∞`, and the
    /// weight must come back `−∞`, not `NaN` — `kernel_accept` is `#[track_caller]` and PANICS on a
    /// NaN acceptance ratio by design, so a NaN here would turn an ordinary impossible proposal into
    /// an abort.
    ///
    /// ⛔⛔ WHAT IS NOT: `deferred_weight`'s `log_w == −∞ && correction == −∞` guard CANNOT FIRE at
    /// any reachable parameter.  ✔ MEASURED over the sweep below: `tkf92_root_length_log_prob` is
    /// FINITE for every `(Lm, λ, μ, r)` with `λ < μ` — and `λ ≥ μ` is refused in the PARSER
    /// (unconditionally, since 2026-12-15), so no run can reach the other branch.  With a finite
    /// subtrahend `(−∞) − finite` is already `−∞`, so DELETING the guard breaks nothing.
    /// ⇒ it is kept as total-ness insurance and SAID SO, rather than left behind a comment asserting
    /// a defence that was never measured — the discipline this estate applied to the MC³ tempering
    /// loops' identical `!= NEG_INF` guard.
    #[test]
    fn an_unreachable_pendant_yields_neg_inf_not_nan() {
        let h = fixture();
        jc_setup!(_q, _pi, _table, space);
        let indel = IndelFactor::Rates { lambda: 0.05, mu: 0.06, r: 0.4, temp_indel: 1.0 };
        let prep = deferred_weight_prep(&h, 3, space, &indel);
        let got = deferred_weight(&prep, NEG_INF, 0.05, 0.06, 0.4, 1.0);
        assert!(got.is_infinite() && got < 0.0, "expected −∞, got {got}");
        assert!(!got.is_nan(), "a −∞ pendant forward must not produce NaN");

        // The measurement behind the "unreachable" declaration above.
        for &lm in &[0usize, 1, 4, 37, 400] {
            for &(lambda, mu) in &[(0.05f64, 0.06f64), (1e-6, 2e-6), (0.9, 0.95), (0.01, 10.0)] {
                for &r in &[0.0f64, 0.4, 0.99] {
                    let c = tkf92_root_length_log_prob(lm, lambda, mu, r, 1.0);
                    assert!(
                        c.is_finite(),
                        "the root-length subtrahend is NON-FINITE at Lm={lm} λ={lambda} μ={mu} r={r}                          ⇒ the two-sided guard IS reachable and this test's declaration is now STALE:                          re-point it at the input that reaches it."
                    );
                }
            }
        }
    }

    /// **`reattach_weight` is EXACTLY the default-targets case of the parameterised form.**
    ///
    /// ⛔ The deferred variant is a SWAP of two arguments and nothing else; if the delegation ever
    /// drifts from the inline expression it replaced, every sampled-pendant chain re-baselines
    /// silently.  Pinned BITWISE over a grid that includes the `!valid` short-circuit and a `−∞`
    /// target, since those are the arms a refactor is most likely to get wrong.
    #[test]
    fn reattach_weight_is_the_default_targets_case_of_the_parameterised_form() {
        let mk = |valid: bool, lh_p: f64, lh_h: f64| PgaBreakdown {
            valid,
            h_prime: fixture(),
            log_prob_sampled_paths: -3.0,
            log_prob_sampled_paths_prime: -4.0,
            log_prob_mid_fwd: -1.5,
            log_prob_mid_rev: -2.5,
            log_prob_align_fwd: -0.75,
            log_prob_align_rev: -1.25,
            log_prob_split: -2.0,
            log_prob_split_prime: -2.0,
            log_lh_prime: lh_p,
            log_lh_history: lh_h,
            len_ik: 0.9,
            len_ln: 0.8,
            src_lift_sum: -0.2,
            dest_lift_sum: -0.3,
        };
        for &(valid, lh_p, lh_h) in &[(true, -40.0, -41.0), (true, NEG_INF, -41.0), (false, -40.0, -41.0)] {
            let bd = mk(valid, lh_p, lh_h);
            let (a, b) = reattach_weight(&bd, -1.0, -1.1, -0.4, -0.6);
            let (c, d) = reattach_weight_with_targets(
                &bd,
                bd.log_lh_prime - bd.log_prob_align_fwd,
                bd.log_lh_history - bd.log_prob_align_rev,
                -1.0, -1.1, -0.4, -0.6,
            );
            assert_eq!(a.to_bits(), c.to_bits(), "w drifted at valid={valid} lh'={lh_p}");
            assert_eq!(b.to_bits(), d.to_bits(), "w_home drifted at valid={valid} lh'={lh_p}");
        }
    }
}
