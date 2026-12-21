//! Minimal-envelope pins, the reattach weight, and the prune-graft(-align) forward breakdowns.
//!
//! Split out of the former monolithic `engine.rs` (pure code motion).

#[allow(unused_imports)]
use crate::engine::*;

/// Transpose a pairwise (swap the two coordinates) — `ts/pairalign.ts PairwiseAlignment.transpose`.
pub(crate) fn transpose_pairs(pairs: &[[usize; 2]]) -> Vec<[usize; 2]> {
    pairs.iter().map(|&[a, b]| [b, a]).collect()
}

// ===== §X2 minimalRealignEnvelope (F2.10 pin machinery) =====

/// `true` iff MSA column `col` contains node `node`.
#[inline]
pub(crate) fn col_has(col: &[(Node, usize)], node: Node) -> bool {
    col.iter().any(|&(nn, _)| nn == node)
}
/// Node `node`'s residue position in MSA column `col`, if present.
#[inline]
pub(crate) fn col_get(col: &[(Node, usize)], node: Node) -> Option<usize> {
    col.iter().find(|&&(nn, _)| nn == node).map(|&(_, p)| p)
}

/// Port of `ts/msa.ts AlignedPos` (L87-94): the residue position of node `n` in the MSA column where node
/// `m` sits at position `i_m`; `None` if no column has both with `m` at `i_m`.  The relay proxy used by
/// MakePairGuide's minimal-pins resolution to map a relay endpoint's residue to the fresh midpoint `m`.
pub(crate) fn aligned_pos(msa: &[Vec<(Node, usize)>], m: Node, n: Node, i_m: usize) -> Option<usize> {
    for col in msa {
        if col_get(col, m) == Some(i_m) {
            if let Some(pn) = col_get(col, n) {
                return Some(pn);
            }
        }
    }
    None
}

/// The ORDERED set of anchor MSA columns pinned by the F2.10 minimal-realign envelope, read off the
/// MSA of the state the direction being scored proposes FROM: forward `P(history)` over the target
/// edge `(l,n)`, reverse `P(h_prime)` over `(i,k)` (`\secref{minimalrealignenvelope}`, amended
/// 2026-12-12 — the pin set is STATE-dependent, because the realign re-samples `a_mx` and so
/// `h_prime` can carry a match `history` does not).
///
/// ★ **THE PREDICATE: the column must be ungapped in `x` AND in the target edge's FAR endpoint.**
/// Two lemmas make that exactly "the topology move does not disturb this homology":
///   1. A `build_msa` column is a MATCH-CONNECTED component, so if two nodes are in it, every node
///      on the tree path between them is in it.  With `x` and the far endpoint `g` present, the whole
///      path `x — j — e — ... — f — g` is present, so BOTH endpoints of the target edge are.
///   2. `SampleMidpoint` is sigma-invariant (`a_lm . a_mn = a_ln`), so an `(l,n)` match necessarily
///      factors through an `m` residue.  A column holding both endpoints is therefore GUARANTEED to
///      hold the fresh midpoint `m`.
/// ⇒ the pin survives the split by construction, rather than by a proxy for it.
///
/// ⛔ It was previously the FIVE-WAY conjunction `{j, x, e, i, k}` with `e` the NEAR endpoint, which
/// achieves neither bound: too strong in demanding BOTH `i` and `k` (that is the condition for the
/// pin to be invariant in BOTH directions, which is only needed if one declines to recompute the
/// reverse), and too WEAK in demanding the near endpoint, since lemma 2 needs both endpoints and
/// `f` alone gives one.  ✔ MEASURED on BB12029 it pinned 406 of ~500 columns (~80 % frozen); the
/// bare `{j,x}` pendant match froze 100 % (a DB cell saw 1 distinct alignment state).
///
/// `flank_erode > 0` releases a pinnable column if a non-pinnable column lies within ±N (the
/// discriminating-pin erosion).  Returns the kept columns sorted ascending by x's position, or empty
/// (⇒ the caller falls back to full/banded ⇒ byte-identical) when none survive.
pub(crate) fn cross_topology_persistent_pin_columns(
    history: &History, x: Node, tgt_a: Node, tgt_b: Node, flank_erode: usize,
) -> Vec<Vec<(Node, usize)>> {
    // The FAR endpoint of the target edge, i.e. the one NOT reachable from `x` without crossing it.
    let far = near_far_endpoints(&history.tree, x, tgt_a, tgt_b).1;
    let root = canonical_root(&history.tree);
    let dir = directed_topology(&history.tree, root);
    let post = crate::tree::postorder_from_dir(&dir, root);
    let msa = build_msa(history, root, &dir, &post);
    // nonPin[p] = NOT (the column is ungapped in BOTH x and the target edge's FAR endpoint).
    let non_pin: Vec<bool> = msa.iter().map(|col| !(col_has(col, x) && col_has(col, far))).collect();
    if non_pin.iter().all(|&np| np) {
        return Vec::new(); // pinnableCount == 0
    }
    let len = msa.len();
    let mut kept: Vec<Vec<(Node, usize)>> = Vec::new();
    for (p, col) in msa.iter().enumerate() {
        if non_pin[p] {
            continue;
        }
        // Flank erosion: release a pinnable column if a NON-persistent column is within ±N.
        let near_disturbed = if flank_erode > 0 {
            let lo = p.saturating_sub(flank_erode);
            let hi = (p + flank_erode).min(len - 1);
            (lo..=hi).any(|q| non_pin[q])
        } else {
            false
        };
        if !near_disturbed {
            kept.push(col.clone());
        }
    }
    // Sort ascending by x's residue position (ts:255).
    kept.sort_by_key(|col| col_get(col, x).unwrap_or(usize::MAX));
    kept
}

/// The pruneGraft(-align) forward breakdown — the pruneGraft-relevant subset of
/// `ts/mcmc.ts PGAForwardBreakdown` (the w_z realign fields are computed by the reattach-align
/// path, not this non-realigning move).  `srcLiftSum`/`destLiftSum` = the two SamplePaths
/// densities; the two align densities are 0 for non-realigning pruneGraft.
pub(crate) struct PgaBreakdown {
    pub(crate) h_prime: History,
    pub(crate) log_prob_sampled_paths: f64,       // raw forward SamplePaths density (srcLiftSum before L_jx strip)
    pub(crate) log_prob_sampled_paths_prime: f64, // raw reverse SamplePaths density (destLiftSum before L_mx strip)
    pub(crate) log_prob_mid_fwd: f64,             // logProbMidFwd (the MID-only half)
    pub(crate) log_prob_mid_rev: f64,             // log_h2 / logProbMidRev (the MID-only half)
    /// `logProbSplit` / `logProbSplitPrime` — the FULL SplitAndAlign densities (mid + align), each
    /// with its OWN float grouping inside `split_and_align` / `log_split_and_align_prob`.
    ///
    /// ⛔ These are NOT `log_prob_mid_* + log_prob_align_*` re-added here: the two kernels return the
    /// total as a separate value, and the STANDALONE PruneGraftAlign Hastings ratio
    /// (`ts/mcmc.ts PruneGraftAlign`, `(splitPrime - split) + (pathsPrime - paths) + (lhPrime - lhHistory)`)
    /// is specified over THOSE totals.  `reattach_weight` uses the decomposed halves instead, which is
    /// why both pairs have to be carried: the MTM engine and the standalone assembly are different
    /// float expressions over the same quantities.
    /// ★ For a non-realigning pruneGraft the align densities are 0 and TS sets
    /// `logProbSplit: logProbMidFwd` / `logProbSplitPrime: logProbMidRev` verbatim (ts/mcmc.ts:2767-8).
    pub(crate) log_prob_split: f64,
    pub(crate) log_prob_split_prime: f64,
    pub(crate) log_lh_prime: f64,
    pub(crate) log_lh_history: f64,
    pub(crate) valid: bool,
    pub(crate) len_ln: f64,
    pub(crate) len_ik: f64,
    // w_z augmented-target weight fields (ts PGAForwardBreakdown).  For non-realigning pruneGraft the
    // align densities are 0 and the lift sums ARE the raw SamplePaths densities (no pendant lift to
    // strip, since PG's tempTree/tempTreePrime omit (j,x)/(m,x)).  For realigning reattachMtm they
    // carry the pendant AlignNodes densities + the pendant-lift-stripped sums.
    pub(crate) log_prob_align_fwd: f64, // logProbAlignFwd (0 for PG)
    pub(crate) log_prob_align_rev: f64, // logProbAlignRev (0 for PG)
    pub(crate) dest_lift_sum: f64,      // destLiftSum = logProbSampledPathsPrime − L_mx  (= logProbSampledPathsPrime for PG)
    pub(crate) src_lift_sum: f64,       // srcLiftSum  = logProbSampledPaths      − L_jx  (= logProbSampledPaths for PG)
}

/// M3b deferred-pendant SCORING forward (`\secref{deferredpendant}` Phase A) — port of
/// `ts/mcmc.ts pruneGraftDeferredForward`.
///
/// ⛔⛔ **IT IS NEITHER OF THE TWO EXISTING FORWARDS WITH A FLAG, AND THE DIFFERENCE IS IN THE RNG
/// STREAM, NOT JUST THE ARITHMETIC.**  It keeps `prune_graft_align_forward`'s FOUR-branch
/// `temp_tree` — `{(i,j),(j,k),(j,x),(l,n)}`, so the pendant path IS sampled and consumes draws —
/// and then strips `L_jx` from `src_lift_sum`.  `prune_graft_forward` OMITS `(j,x)` from its
/// `temp_tree` entirely ("nothing to strip"), so it draws a different number of paths.  A flag on
/// either one would desynchronise the chain from the reference at the first proposal.
///
/// What it does NOT do, relative to `prune_graft_align_forward`:
/// 1. `sample_midpoint_core` in place of `split_and_align` — **no per-candidate pendant AlignNodes
///    traceback and no `logLHPrime` Felsenstein**, which is the whole point: the caller scores the
///    candidate by the pendant MARGINAL and samples the pendant for the WINNER alone.
/// 2. a PLACEHOLDER no-match pendant, so `h_prime` is a valid full history for the branch-length
///    prior; it is REPLACED by the winner's sampled pendant after selection.
/// 3. the lifts EXCLUDE the pendant path (`dest_lift_sum` = `L_lm + L_mn + L_ik`, with no `L_mx` to
///    strip — the proposed tree never carries an `(m,x)` path here).
/// 4. `log_lh_prime` / `log_lh_history` / `log_prob_align_*` are UNUSED (the deferred weight is
///    pendant-marginal), so they are `NaN` / `0.0` exactly as TS leaves them.
#[allow(clippy::too_many_arguments)]
pub(crate) fn prune_graft_deferred_forward(
    rng: &mut MersenneTwister,
    i: Node, j: Node, x: Node, l: Node, n: Node,
    history: &History, l_lm: f64, l_mx: f64,
    lambda: f64, mu: f64, r_frag: f64, caps: CapCfg,
    spaces: PeelSpaces,
    mode2: Option<(f64, f64)>,
) -> PgaBreakdown {
    let tsp = spaces.target();
    let mix = tsp.mix();
    let m = j;
    let k = match neighbours_of(j, &history.tree).iter().find(|&&c| c != i && c != x) {
        Some(&k) => k,
        None => {
            return PgaBreakdown {
                h_prime: history.clone(), log_prob_sampled_paths: NEG_INF,
                log_prob_sampled_paths_prime: NEG_INF, log_prob_mid_fwd: NEG_INF,
                log_prob_mid_rev: NEG_INF, log_prob_split: NEG_INF, log_prob_split_prime: NEG_INF,
                log_lh_prime: f64::NAN, log_lh_history: f64::NAN,
                valid: false, len_ln: f64::NAN, len_ik: f64::NAN, log_prob_align_fwd: 0.0,
                log_prob_align_rev: 0.0, dest_lift_sum: NEG_INF, src_lift_sum: NEG_INF,
            };
        }
    };
    // ⛔ The FOUR-branch temp tree — the pendant `(j,x)` is sampled here and stripped from the lift
    //    below.  See the header: this is the rng-stream difference from `prune_graft_forward`.
    let temp_tree = [
        make_branch_key(i, j),
        make_branch_key(j, k),
        make_branch_key(j, x),
        make_branch_key(l, n),
    ];
    let (sampled_vec, log_prob_sampled_paths) =
        sample_paths(&mut || rng.random(), &temp_tree, i, history, lambda, mu, r_frag, mix.t_indel);
    let sampled: FxHashMap<BranchKey, Vec<u8>> = sampled_vec.into_iter().collect();

    let len_ln = *history.branch_length.get(&make_branch_key(l, n)).unwrap();
    let len_ik = match mode2 {
        Some((_, l_ik)) => l_ik,
        None => *history.branch_length.get(&make_branch_key(i, j)).unwrap()
            + *history.branch_length.get(&make_branch_key(j, k)).unwrap(),
    };
    let invalid = |lps: f64| PgaBreakdown {
        h_prime: history.clone(), log_prob_sampled_paths: lps,
        log_prob_sampled_paths_prime: NEG_INF, log_prob_mid_fwd: NEG_INF, log_prob_mid_rev: NEG_INF,
        log_prob_split: NEG_INF, log_prob_split_prime: NEG_INF,
        log_lh_prime: f64::NAN, log_lh_history: f64::NAN, valid: false, len_ln: f64::NAN,
        len_ik: f64::NAN, log_prob_align_fwd: 0.0, log_prob_align_rev: 0.0,
        dest_lift_sum: NEG_INF, src_lift_sum: NEG_INF,
    };
    // Forward over-length guard (ts/mcmc.ts:2743): reject BEFORE the surgery + SampleMidpoint.
    if caps.proposal_seq_cap.is_finite()
        && max_proposed_node_len(sampled.values().map(|p| p.as_slice())) as f64 > caps.proposal_seq_cap
    {
        return invalid(log_prob_sampled_paths);
    }
    let (history_j, history_x, _l_jx_len) = delete_branch(history, j, x);
    let mut history_ik = merge_branches(i, j, k, &history_j);
    if let Some((_, l_ik)) = mode2 {
        history_ik.branch_length.insert(make_branch_key(i, k), l_ik);
    }

    // (1) the MIDPOINT ONLY — no AlignNodes.
    let t_ln = *history_ik.branch_length.get(&make_branch_key(l, n)).unwrap();
    let phi_ln = sampled.get(&make_branch_key(l, n)).unwrap();
    let (phi_lm, phi_mn, seq_len_m, log_prob_mid_fwd) = sample_midpoint_core(
        lambda, mu, r_frag, t_ln, l_lm, phi_ln, mode2.map(|(l_mn, _)| l_mn), mix.t_indel,
        &mut || rng.random(),
    );
    let a_lm = state_path_to_pair_align(&phi_lm);
    let a_mn = state_path_to_pair_align(&phi_mn);
    let t_mn = match mode2 { Some((l_mn, _)) => l_mn, None => t_ln - l_lm };
    let h_m = split_branch(l, m, n, &history_ik, l_lm, t_mn, seq_len_m, a_lm, a_mn);

    // (2) the PLACEHOLDER no-match pendant: h' is a valid full history for the branch-length prior,
    //     and is REPLACED by the winner's sampled pendant after selection.
    let h_prime = add_branch(m, x, &h_m, &history_x, l_mx, Vec::new());

    // Reverse: the midpoint density of the (i,j,k) split (no AlignNodes reverse either).
    let psi_ij = sampled.get(&make_branch_key(i, j)).unwrap();
    let psi_jk = sampled.get(&make_branch_key(j, k)).unwrap();
    let phi_ik = compose_smide_state_paths(psi_ij, psi_jk);
    let t_ij = *history.branch_length.get(&make_branch_key(i, j)).unwrap();
    let t_jk = *history.branch_length.get(&make_branch_key(j, k)).unwrap();
    let log_prob_mid_rev =
        log_sampled_midpoint_path_prob(lambda, mu, r_frag, t_ij, t_jk, psi_ij, psi_jk, mix.t_indel);

    // (3) the lifts EXCLUDE the pendant: temp_prime has no (m,x), so dest_lift_sum IS the raw
    //     reverse SamplePaths density; src_lift_sum still strips L_jx, which WAS sampled.
    let dir_l = directed_topology(&h_prime.tree, l);
    let orient = |bk: BranchKey, src_anc: Node, path: &[u8]| -> (BranchKey, Vec<u8>) {
        let (lo, hi) = parse_branch(bk);
        if anc(lo, hi, &dir_l) == src_anc { (bk, path.to_vec()) } else { (bk, transpose_smide_state_path(path)) }
    };
    let temp_prime = [make_branch_key(l, m), make_branch_key(m, n), make_branch_key(i, k)];
    let proposed = vec![
        orient(make_branch_key(l, m), l, &phi_lm),
        orient(make_branch_key(m, n), m, &phi_mn),
        orient(make_branch_key(i, k), i, &phi_ik),
    ];
    let log_prob_sampled_paths_prime =
        log_sampled_paths_prob(&temp_prime, l, &h_prime, &proposed, lambda, mu, r_frag, mix.t_indel);
    let jx_bk = make_branch_key(j, x);
    let psi_jx = sampled.get(&jx_bk).unwrap();
    let jx_oriented = vec![(jx_bk, psi_jx.clone())]; // rooted i, anc(j,x)=j ⇒ (j→x) as-is
    let l_jx_lift =
        log_sampled_paths_prob(&[jx_bk], i, history, &jx_oriented, lambda, mu, r_frag, mix.t_indel);

    let valid = log_prob_mid_fwd.is_finite() && log_prob_sampled_paths.is_finite();
    PgaBreakdown {
        h_prime,
        log_prob_sampled_paths,
        log_prob_sampled_paths_prime,
        log_prob_mid_fwd,
        log_prob_mid_rev,
        // TS pruneGraftDeferredForward: `logProbSplit: logProbMidFwd`, `logProbSplitPrime: logProbMidRev`.
        log_prob_split: log_prob_mid_fwd,
        log_prob_split_prime: log_prob_mid_rev,
        // UNUSED by the deferred weight (which is pendant-marginal) — TS leaves them NaN.
        log_lh_prime: f64::NAN,
        log_lh_history: f64::NAN,
        valid,
        len_ln,
        len_ik,
        log_prob_align_fwd: 0.0,
        log_prob_align_rev: 0.0,
        dest_lift_sum: log_prob_sampled_paths_prime,
        src_lift_sum: log_prob_sampled_paths - l_jx_lift,
    }
}

/// Port of `ts/mcmc-runner.ts reattachWeight`: the coordinate-blind per-candidate MTM weight (fwd W
/// + home W̃) shared by pruneGraft (PG, align=0) and reattachMtm (PGA, w_z).  `prior_prime`/
/// `prior_hist` are the branch-length/tree prior at h′/h.  Returns `(logW, logWHome)`, `−∞` if invalid.
pub(crate) fn reattach_weight(
    bd: &PgaBreakdown, prior_prime: f64, prior_hist: f64, log_q: f64, log_q_tilde: f64,
) -> (f64, f64) {
    reattach_weight_with_targets(
        bd,
        bd.log_lh_prime - bd.log_prob_align_fwd,
        bd.log_lh_history - bd.log_prob_align_rev,
        prior_prime, prior_hist, log_q, log_q_tilde,
    )
}

/// The same weight with the TARGET TERM supplied by the caller — the seam the M3b deferred-pendant
/// variant needs.
///
/// ★ `--bmtr-defer-pendant` is a SWAP OF ONE TERM, not a new weight: TS (`mcmc-runner.ts`) replaces
/// `logLHPrime − logProbAlignFwd` (a state-PATH estimate over the SAMPLED pendant) with the pendant
/// MARGINAL `deferredWeight = log Σ_φ target`, and leaves the lifts, the midpoint densities, `q` and
/// the prior UNTOUCHED — that is the exact Rao-Blackwellisation.  Parameterising here rather than
/// branching inside keeps ONE expression for both variants.
///
/// ⚠ BYTE-NEUTRAL by construction: `reattach_weight` passes the two expressions it used to inline, in
/// the same order, so every existing caller computes the identical f64.
#[allow(clippy::too_many_arguments)]
pub(crate) fn reattach_weight_with_targets(
    bd: &PgaBreakdown, tgt_fwd: f64, tgt_home: f64,
    prior_prime: f64, prior_hist: f64, log_q: f64, log_q_tilde: f64,
) -> (f64, f64) {
    if !bd.valid {
        return (NEG_INF, NEG_INF);
    }
    let w = tgt_fwd + prior_prime + bd.dest_lift_sum
        - bd.log_prob_mid_fwd - log_q;
    let w_home = tgt_home + prior_hist + bd.src_lift_sum
        - bd.log_prob_mid_rev - log_q_tilde;
    (
        if w.is_finite() { w } else { NEG_INF },
        // ⛔⛔ `w_home` must preserve `+inf`, and the distinction is a DETAILED-BALANCE one.
        // `w_home` carries the REVERSE density in its DENOMINATOR (`- log_prob_align_rev`), so a
        // reverse density of `-inf` — the envelope-membership guard firing, i.e. the reverse kernel
        // CANNOT produce this state — sends `w_home` to `+inf`: an infinitely favourable home trial,
        // which must make `log_zr` infinite and the move REJECT.  Mapping it to `NEG_INF` says the
        // opposite (weight ZERO), and `log_sum_exp` then DROPS it, leaving `log_zr` finite and the
        // move ACCEPTABLE against a true `q(H'->H) = 0`.
        //
        // ⚠ At K=1 both spellings reject (`log_zr` is `-inf` or `+inf`, either way non-finite), which
        // is why this survived: it is reachable ONLY through a K>1 multiple-try reference set, i.e.
        // `reattach_mtm_move` at its DEFAULT `--pendant-tries 4`.  ✔ MEASURED on BB12029 under
        // `--minimal-realign-envelope`: 721 of 5148 reattachMtm proposals accepted against 31 of 5172
        // with the full envelope — a 23x over-acceptance — and the chain fell ~160 nats below a
        // high-posterior start and stayed there.
        //
        // Only NaN is mapped away now: `-inf - -inf` (an impossible history AND a zero reverse
        // density) is genuinely ambiguous, and dropping the trial is the pre-existing behaviour.
        if w_home.is_nan() { NEG_INF } else { w_home },
    )
}

/// Port of `ts/mcmc.ts pruneGraftForward` (\algoref{prunegraft}) — the NON-realigning SPR forward
/// construction + the two target likelihoods.  Draws SamplePaths over `{(i,j),(j,k),(l,n)}` (rooted
/// `i`, INSERTION order — rng-budget-critical) then SampleMidpoint on `(l,m=j,n)`; the pendant `x`
/// carries its homology through `j→l→m` (`a_mx = ((a_jl∘a_lm)^T)∘a_jx`).  Reverse density: the
/// merged `(i,k)` path `= compose(i→j, j→k)`, oriented anc→desc per root `l` (transpose when `k`
/// is the ancestor).  `logTarget = logSub + logIndel` (no prior — the runner adds that).
#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn prune_graft_forward(
    rng: &mut MersenneTwister,
    i: Node, j: Node, x: Node, l: Node, n: Node,
    history: &History, l_lm: f64, l_mx: f64,
    // ★ B3 step 5 — the TARGET peel space (was `q`/`pi`/`mix` + a separate `table`).  The non-realigning
    // SPR/NNI WEIGHT must peel the SAME generator the accept target does, folded profile mixture included.
    tsp: TargetSpace,
    lambda: f64, mu: f64, r_frag: f64, caps: CapCfg,
    indel_factor: &IndelFactor,
    trait_ref: Option<&TraitModel>,
) -> PgaBreakdown {
    let mix = tsp.mix();
    let m = j;
    // k = j's neighbour other than i and x (binary tree ⇒ unique; = Children(j,tree,i).find(≠x)).
    // propose_attachment_point guarantees j has 3 neighbours {i,x,k}, so this is unreachable for the
    // ported move; on malformed input (TS `Children(...).find` → undefined → throws → runner rejects)
    // return an invalid breakdown gracefully (move rejects; NO wasm abort) rather than panicking.
    let k = match neighbours_of(j, &history.tree).iter().find(|&&c| c != i && c != x) {
        Some(&k) => k,
        None => {
            return PgaBreakdown {
                h_prime: history.clone(),
                log_prob_sampled_paths: NEG_INF,
                log_prob_sampled_paths_prime: NEG_INF,
                log_prob_mid_fwd: NEG_INF,
                log_prob_mid_rev: NEG_INF,
                log_prob_split: NEG_INF,
                log_prob_split_prime: NEG_INF,
                log_lh_prime: f64::NAN,
                log_lh_history: f64::NAN,
                valid: false,
                len_ln: f64::NAN,
                len_ik: f64::NAN,
                log_prob_align_fwd: 0.0,
                log_prob_align_rev: 0.0,
                dest_lift_sum: NEG_INF,
                src_lift_sum: NEG_INF,
            };
        }
    };

    // BuildMSA → the transitive j→l homology a_jl.
    let root = canonical_root(&history.tree);
    let dir0 = directed_topology(&history.tree, root);
    let post0 = postorder(&history.tree, root);
    let msa = build_msa(history, root, &dir0, &post0);
    let a_jl = get_pair(&msa, j, l);

    // SamplePaths over {(i,j),(j,k),(l,n)} rooted at i (Set-INSERTION order).
    let temp_tree = [
        make_branch_key(i, j),
        make_branch_key(j, k),
        make_branch_key(l, n),
    ];
    let (sampled_vec, log_prob_sampled_paths) =
        sample_paths(&mut || rng.random(), &temp_tree, i, history, lambda, mu, r_frag, mix.t_indel);
    let sampled: FxHashMap<BranchKey, Vec<u8>> = sampled_vec.into_iter().collect();

    let len_ln = *history.branch_length.get(&make_branch_key(l, n)).unwrap();
    let len_ik = *history.branch_length.get(&make_branch_key(i, j)).unwrap()
        + *history.branch_length.get(&make_branch_key(j, k)).unwrap();

    let invalid = |lps: f64| PgaBreakdown {
        h_prime: history.clone(),
        log_prob_sampled_paths: lps,
        log_prob_sampled_paths_prime: NEG_INF,
        log_prob_mid_fwd: NEG_INF,
        log_prob_mid_rev: NEG_INF,
        log_prob_split: NEG_INF,
        log_prob_split_prime: NEG_INF,
        log_lh_prime: f64::NAN,
        log_lh_history: f64::NAN,
        valid: false,
        len_ln: f64::NAN,
        len_ik: f64::NAN,
        log_prob_align_fwd: 0.0,
        log_prob_align_rev: 0.0,
        dest_lift_sum: NEG_INF,
        src_lift_sum: NEG_INF,
    };

    // Forward over-length guard (ts/mcmc.ts:2754): reject BEFORE the surgery + SampleMidpoint.
    if caps.proposal_seq_cap.is_finite()
        && max_proposed_node_len(sampled.values().map(|p| p.as_slice())) as f64 > caps.proposal_seq_cap
    {
        return invalid(log_prob_sampled_paths);
    }
    // a_jx = the (j→x) alignment (= DeleteBranch's returned pendant alignment).
    let a_jx = oriented_pairs(history, make_branch_key(j, x), j);
    if a_jl.len() != a_jx.len() {
        return invalid(log_prob_sampled_paths); // guard 1: j-l matches j-x
    }
    let (history_j, history_x, _l_jx) = delete_branch(history, j, x);
    let history_ik = merge_branches(i, j, k, &history_j);

    // SampleMidpoint(l, m=j, n, history_ik, phi_ln, l_lm).
    let t_ln = *history_ik.branch_length.get(&make_branch_key(l, n)).unwrap();
    let phi_ln = sampled.get(&make_branch_key(l, n)).unwrap();
    let (phi_lm, phi_mn, seq_len_m, log_prob_mid) =
        sample_midpoint_core(lambda, mu, r_frag, t_ln, l_lm, phi_ln, None, mix.t_indel, &mut || rng.random());
    let a_lm = state_path_to_pair_align(&phi_lm); // l→m
    let a_mn = state_path_to_pair_align(&phi_mn); // m→n
    let t_mn = t_ln - l_lm;
    let h_m = split_branch(l, m, n, &history_ik, l_lm, t_mn, seq_len_m, a_lm.clone(), a_mn);

    // a_mj = (a_jl ∘ a_lm)^T ; guard 2 ; a_mx = a_mj ∘ a_jx ; h' = AddBranch(m,x).
    let a_jm = compose_pairwise(&a_jl, &a_lm); // j→m
    let a_mj = transpose_pairs(&a_jm); // m→j
    if a_mj.len() != a_jx.len() {
        return invalid(log_prob_sampled_paths); // guard 2: m-j matches j-x
    }
    let a_mx = compose_pairwise(&a_mj, &a_jx); // m→x
    let h_prime = add_branch(m, x, &h_m, &history_x, l_mx, a_mx);

    // Reverse: phi_ik = compose(i→j, j→k); log_h2 = midpoint density of the (i,j,k) split.
    let psi_ij = sampled.get(&make_branch_key(i, j)).unwrap(); // i→j
    let psi_jk = sampled.get(&make_branch_key(j, k)).unwrap(); // j→k
    let phi_ik = compose_smide_state_paths(psi_ij, psi_jk); // i→k
    let t_ij = *history.branch_length.get(&make_branch_key(i, j)).unwrap();
    let t_jk = *history.branch_length.get(&make_branch_key(j, k)).unwrap();
    let log_h2 = log_sampled_midpoint_path_prob(lambda, mu, r_frag, t_ij, t_jk, psi_ij, psi_jk, mix.t_indel);

    // Reverse SamplePaths density over {(l,m),(m,n),(i,k)} rooted at l — each path oriented
    // anc→desc per root l (BranchPaths.get transposes to the query orientation).
    let dir_l = directed_topology(&h_prime.tree, l);
    let orient = |bk: BranchKey, src_anc: Node, path: &[u8]| -> (BranchKey, Vec<u8>) {
        let (lo, hi) = parse_branch(bk);
        if anc(lo, hi, &dir_l) == src_anc {
            (bk, path.to_vec())
        } else {
            (bk, transpose_smide_state_path(path))
        }
    };
    let temp_prime = [
        make_branch_key(l, m),
        make_branch_key(m, n),
        make_branch_key(i, k),
    ];
    let proposed = vec![
        orient(make_branch_key(l, m), l, &phi_lm),
        orient(make_branch_key(m, n), m, &phi_mn),
        orient(make_branch_key(i, k), i, &phi_ik),
    ];
    let log_prob_sampled_paths_prime =
        log_sampled_paths_prob(&temp_prime, l, &h_prime, &proposed, lambda, mu, r_frag, mix.t_indel);

    // Mixture-aware weight likelihood (see the note in prune_graft_align_forward): the non-realigning
    // SPR / NNI weight must use the SAME +Γ/+I mixture as the accept target.  Trivial mix ⇒ log_sub_history.
    // §A5: the trait-CTMC DATA factor is part of TS's full target (makeTargetLogLikelihood =
    // logSub+logIndel+logTrait), so the reattach/SPR/NNI WEIGHT must add it too (same `(sub+indel)+trait`
    // association) — else the candidate selection + the weight-based logHR diverge by the trait-LL (nats).
    // ★ PORT-DEBT **A-5 CLOSED (2026-12-21)**: these two were a hand-written THIRD and SECOND copy of
    // `history_weight_target`'s expression — `mix` here IS `tsp.mix()`, so the substitution is
    // bit-identical by construction, not merely equal in value.  ⛔ The class matters more than the
    // tidiness: the 3-18-nat trait-omission defect §A5 fixed lived in exactly this shape, a weight
    // assembly re-spelled per call site, and only ONE of the three copies was covered by
    // `weight_assembly_tests`.  One derivation, three call sites.
    let log_lh_prime = history_weight_target(&h_prime, tsp, indel_factor, trait_ref);
    let log_lh_history = history_weight_target(history, tsp, indel_factor, trait_ref);
    let valid = log_prob_mid.is_finite() && log_prob_sampled_paths.is_finite();

    PgaBreakdown {
        h_prime,
        log_prob_sampled_paths,
        log_prob_sampled_paths_prime,
        log_prob_mid_fwd: log_prob_mid,
        log_prob_mid_rev: log_h2,
        // TS pruneGraftForward: `logProbSplit: logProbMidFwd`, `logProbSplitPrime: logProbMidRev`.
        log_prob_split: log_prob_mid,
        log_prob_split_prime: log_h2,
        log_lh_prime,
        log_lh_history,
        valid,
        len_ln,
        len_ik,
        // Non-realigning PG: no pendant realign ⇒ align densities 0; PG's tempTree/tempTreePrime omit
        // (j,x)/(m,x) so the lift sums ARE the raw SamplePaths densities (nothing to strip).
        log_prob_align_fwd: 0.0,
        log_prob_align_rev: 0.0,
        dest_lift_sum: log_prob_sampled_paths_prime,
        src_lift_sum: log_prob_sampled_paths,
    }
}

/// `kStar(b)` (ts/mcmc-runner.ts:3057): the K-or-N crossover above which the carried-CLV up-down peel
/// (`useFastLogSub`) beats the full re-peel — `ceil(2b/(b−2))` for `b>4`, `∞` (never) for `b≤4`, where
/// `b` = the CURRENT history's branch count (`history.tree.size`).  `useFastLogSub` fires iff
/// single-class + realign + `K ≥ kStar(b)`; the engine builds the carried scorer + routes `logLHPrime`
/// through it in EXACTLY those cases so the reattach weight matches the runner bit-for-bit.
pub(crate) fn k_star(b: usize) -> usize {
    if b > 4 {
        (3 * b - 3) / (b - 2) // = ceil(2b/(b−2)); child rate < parent ⇒ exact integer ceil
    } else {
        usize::MAX
    }
}

/// Port of `ts/mcmc.ts pruneGraftAlignForward` (the REALIGNING SPR forward + the w_z augmented-target
/// weight) — the realign=true path reattachMtm uses.  Full-envelope, no peels/mode2/fast-path (the
/// base case).  vs `prune_graft_forward`: (1) the tempTree carries (j,x) too ⇒ SamplePaths lifts the
/// pendant (L_jx); (2) SplitAndAlign (not SampleMidpoint) inserts m AND re-samples the pendant (m,x);
/// (3) the reverse uses logSplitAndAlignProbDecomposed; (4) tempTreePrime carries (m,x); (5) the w_z
/// lift sums STRIP the single pendant lift (destLiftSum = logProbSampledPathsPrime − L_mx, srcLiftSum
/// = logProbSampledPaths − L_jx), and the align densities are non-zero.
#[allow(clippy::too_many_arguments)]
/// The reattach WEIGHT's base-history target `logLHHistory` (= `makeTargetLogLikelihood(params,config)(h)`):
/// the tempered whole-tree substitution peel + indel + trait.  A pure, rng-free function of the base
/// history + fixed params — IDENTICAL across all K length-tries of a direction — so it is hoisted OUT of
/// the per-try loop by the callers (port of TS `pruneGraftAlignForward`'s `precomputedLogLHistory`, consumed
/// at ts/mcmc.ts:2669; the runner hoists it via `memoBaseLL`).  INC-O2b: computed ONCE per direction instead
/// of per-try (was 7 full peels / reattach move, only 2 distinct).  Bit-neutral — the value is byte-identical
/// to the former per-try recompute (same `log_sub_history_mix`), only the COUNT changes.
#[inline]
pub(crate) fn history_weight_target(
    // ★ B3 step 5 — the TARGET peel space (was a loose `(q, pi, mix, table)`), so a FOLDED profile
    // mixture's per-class generators reach the reattach/SPR/nni WEIGHT, not just the accept.
    h: &History, space: TargetSpace,
    indel_factor: &IndelFactor, trait_ref: Option<&TraitModel>,
) -> f64 {
    let mix = space.mix();
    temper_logsub(log_sub_history_space(h, space.sub()), mix.t_sub)
        + indel_factor.log_indel(h)
        + trait_ref.map_or(0.0, |tm| trait_log_likelihood(h, tm))
}

pub(crate) fn prune_graft_align_forward(
    rng: &mut MersenneTwister,
    i: Node, j: Node, x: Node, l: Node, n: Node,
    history: &History, l_lm: f64, l_mx: f64,
    // `q`/`pi` = the RESIDENT (current-model) generator — drives the ACCEPT scoring (logLHPrime /
    // logLHHistory = the substitution likelihood; for GY94 this is the override's CURRENT ω).
    // `scorer_q`/`scorer_pi` = the INPUT `params.sub` (base) — drives the realign PROPOSAL EMISSION
    // (split_and_align + its edge peel + log_split_and_align_prob).  TS's `pruneGraftAlignForward` scores
    // the realign proposal under `params.sub` (usePeel gates on subIsSingleClass, NOT factorOverrides —
    // ts/mcmc-runner.ts:3068) but the accept under the override (`reattachTargetConfig`), so for a
    // substitution-OVERRIDE model (GY94) the two Qs DIFFER once ω/κ drift off the base.  For non-override
    // / +I/+Γ chains `scorer_q == q` ⇒ byte-identical.
    // ★ B3 step 2 — `q`/`pi`/`scorer_q`/`scorer_pi`/`mix` are GONE as loose parameters; they arrive bound
    // to the observation table each must be peeled with, inside `spaces` below, and are rebound to the
    // same local names at the top of the body so every statement is byte-identical.
    lambda: f64, mu: f64, r_frag: f64, caps: CapCfg,
    // When `Some`, the reattach WEIGHT's substitution term `logLHPrime` is scored via the carried-CLV
    // up-down peel (`score_external_hprime`) — the runner's `useFastLogSub` fast path — instead of the
    // exact full peel; the scorer is built ONCE per (j,x) prune (candidate-invariant) by the caller.
    // `None` ⇒ exact full peel (`log_sub_history_mix`), byte-identical to the pre-fast-path forward.
    scorer: Option<&CarriedClvScorer>,
    // The reattach `usePeel` gate (ts/mcmc-runner.ts:3068): single-class + K≥kStar(b).  When true, the
    // ALIGNMENT-proposal midpoint `seqm` (BOTH forward `split_and_align` and reverse
    // `log_split_and_align_prob`) is read from the edge peel of `(l,n)`/`(i,k)` at the split fraction —
    // matching runMCMC's `peelsFor` seam bit-for-bit.  false ⇒ exact `log_history_root_pswm` ⇒ byte-identical.
    use_edge_peel: bool,
    // ★ B3 step 2 — ONE `PeelSpaces` carries BOTH peel descriptions: the TARGET/weight space
    // (`q`/`pi`/`mix` + the m·A table) and the PROPOSAL space (`scorer_q`/`scorer_pi`/`mix` + the base-A
    // table).  Cluster D had already fused the two TABLES (`PeelTables`), which stopped them being
    // swapped; folding the GENERATOR in as well is what stops a table being separated from the generator
    // it must match in the first place.
    spaces: PeelSpaces,
    // T2.6 (RASER × topology): the PROPOSAL-emission obs-table — base-A (`scorer_table`), the DUAL of the
    // weight's `table`.  `split_and_align`/`log_split_and_align_prob` peel the realign PROPOSAL over
    // `scorer_q`/`scorer_pi` (base-A for a sub factor-OVERRIDE like RASER/GY94/MutSel), so they MUST read the
    // base-A `scorer_table`, NOT the m·A `table` (RASER's `light_up` with the m·A table would write OOB
    // {k·A+x}).  The WEIGHT peels (`log_sub_history_mix`, `log_lh_prime`/`log_lh_history`) keep `table` (the
    // m·A compound for RASER).  For every non-RASER/non-site_nu chain `scorer_table == table` ⇒ byte-identical.
    // DATED (mode-2): `Some((l_mn, l_ik))` — the independently-drawn (m,n) branch length (threaded into
    // `split_and_align`'s midpoint) + the merged (i,k) edge length (replacing `bl(i,j)+bl(j,k)`). `None`
    // ⇒ Mode-1 free-branch-length (byte-identical to every existing caller: reattachMtm/pruneGraft/nni).
    mode2: Option<(f64, f64)>,
    indel_factor: &IndelFactor,
    // §X1 finite band (Infinity ⇒ full ⇒ byte-identical).  The realign guide MSA + relay endpoint are
    // built per direction below (fwd on history_ik, rev on h_prime).
    band_width: f64,
    // §X2 minimalRealignEnvelope: when true, pin the cross-topology-persistent columns (REPLACE the band —
    // confines even at band_width=Infinity).  flank_erode = the discriminating-pin run-edge release.
    minimal_realign_envelope: bool,
    flank_erode: usize,
    trait_ref: Option<&TraitModel>,
    // INC-O2b: the base-history target `logLHHistory`, computed ONCE per direction by the caller (port of
    // TS `precomputedLogLHistory`) instead of a full whole-tree peel per length-try.  Must equal
    // `history_weight_target(history, spaces.target(), indel_factor, trait_ref)` — bit-neutral (same value).
    base_log_lh_history: f64,
    // INC-O2d: forward/reverse edge-peel sweep caches (the ~80% up-down sweep, invariant across a reattach
    // direction's K tries).  `&mut None, &mut None` ⇒ build-each-call (byte-identical to the pre-cache path);
    // the reattach K-loops pass ONE cell pair per direction so each sweep is built once, not K times.
    fwd_peel_cache: &mut Option<EdgePeelByContent>,
    rev_peel_cache: &mut Option<EdgePeelByContent>,
) -> PgaBreakdown {
    // B3 step 2: rebind the one `PeelSpaces` to the local names the body already used, so every statement
    // below is byte-identical to the pre-fold version.  Both roles share one `mix` (the caller built them
    // from the same `sub.mix`), so reading it off the target is the same value the loose param carried.
    // ★ B3 step 3 — the PROPOSAL side no longer needs a `(scorer_q, scorer_pi, mix, scorer_table)`
    // rebinding: `split_and_align` / `log_split_and_align_prob` take `spaces.proposal()` whole.
    let tsp = spaces.target();
    let mix = tsp.mix();
    let m = j;
    let k = match neighbours_of(j, &history.tree).iter().find(|&&c| c != i && c != x) {
        Some(&k) => k,
        None => {
            return PgaBreakdown {
                h_prime: history.clone(), log_prob_sampled_paths: NEG_INF,
                log_prob_sampled_paths_prime: NEG_INF, log_prob_mid_fwd: NEG_INF,
                log_prob_mid_rev: NEG_INF, log_prob_split: NEG_INF, log_prob_split_prime: NEG_INF,
                log_lh_prime: f64::NAN, log_lh_history: f64::NAN,
                valid: false, len_ln: f64::NAN, len_ik: f64::NAN, log_prob_align_fwd: 0.0,
                log_prob_align_rev: 0.0, dest_lift_sum: NEG_INF, src_lift_sum: NEG_INF,
            };
        }
    };
    // SamplePaths over {(i,j),(j,k),(j,x),(l,n)} rooted i (Set-INSERTION order — includes the pendant).
    let temp_tree = [
        make_branch_key(i, j),
        make_branch_key(j, k),
        make_branch_key(j, x),
        make_branch_key(l, n),
    ];
    let (sampled_vec, log_prob_sampled_paths) =
        sample_paths(&mut || rng.random(), &temp_tree, i, history, lambda, mu, r_frag, mix.t_indel);
    let sampled: FxHashMap<BranchKey, Vec<u8>> = sampled_vec.into_iter().collect();

    let len_ln = *history.branch_length.get(&make_branch_key(l, n)).unwrap();
    let len_ik = match mode2 {
        Some((_, l_ik)) => l_ik, // dated: the merged (i,k) edge from the dated wrapper
        None => *history.branch_length.get(&make_branch_key(i, j)).unwrap() + *history.branch_length.get(&make_branch_key(j, k)).unwrap(),
    };
    let invalid = |lps: f64| PgaBreakdown {
        h_prime: history.clone(), log_prob_sampled_paths: lps,
        log_prob_sampled_paths_prime: NEG_INF, log_prob_mid_fwd: NEG_INF, log_prob_mid_rev: NEG_INF,
        log_prob_split: NEG_INF, log_prob_split_prime: NEG_INF,
        log_lh_prime: f64::NAN, log_lh_history: f64::NAN, valid: false, len_ln: f64::NAN,
        len_ik: f64::NAN, log_prob_align_fwd: NEG_INF, log_prob_align_rev: NEG_INF,
        dest_lift_sum: NEG_INF, src_lift_sum: NEG_INF,
    };
    // Forward over-length guard (ts/mcmc.ts:2521): reject BEFORE the O(L²) realign.
    if caps.proposal_seq_cap.is_finite()
        && max_proposed_node_len(sampled.values().map(|p| p.as_slice())) as f64 > caps.proposal_seq_cap
    {
        return invalid(log_prob_sampled_paths);
    }

    let (history_j, history_x, _l_jx) = delete_branch(history, j, x);
    let mut history_ik = merge_branches(i, j, k, &history_j);
    // DATED: the merged (i,k) edge is the wrapper's `l_ik` (ρ_ik·|t_i−t_k|), NOT merge_branches' default
    // `bl(i,j)+bl(j,k)` — so h' scores logLHPrime over the correct dated length (TS mcmc.ts:2598-2599).
    if let Some((_, l_ik)) = mode2 {
        history_ik.branch_length.insert(make_branch_key(i, k), l_ik);
    }
    // `sample_paths` stored the (l,n) path oriented anc→desc per the SAMPLE root `i`; `split_and_align`
    // expects it oriented l→n (TS `BranchPaths.get(l,n)`, which stores canonically + transposes).  When
    // the target edge's ancestor rooted at `i` is `n` (not `l`) — as the DATED move can produce, since
    // `time_valid_edges` orients (l,n) per the DATED root, which may disagree with the prune root `i` —
    // reorient to l→n.  For `reattach_mtm` (candidates oriented per `i`) `anc==l` always ⇒ no-op.
    let phi_ln_stored = sampled.get(&make_branch_key(l, n)).unwrap().clone();
    // Reorient to l→n ONLY in the DATED case (mode2.is_some()): Mode-1 callers (reattach_mtm/nni/align)
    // orient (l,n) per the SAME root `i` sample_paths uses ⇒ anc==l always ⇒ a proven no-op, so skip the
    // O(N) BFS entirely there.  Dated (time_valid_edges orients per the dated root) can disagree ⇒ transpose.
    let phi_ln = if mode2.is_none() || anc(l.min(n), l.max(n), &directed_topology(&history.tree, i)) == l {
        phi_ln_stored
    } else {
        transpose_smide_state_path(&phi_ln_stored)
    };
    // §X2 minimal-pins: the cross-topology-persistent anchor COLUMN set, built ONCE from the base `history`
    // + the invariant attachment {i,j=m,k,l,n,x}, then resolved PER FRAME inside split_and_align (fwd, h_m)
    // and log_split_and_align_prob (rev, history).  Empty ⇒ pins=None ⇒ byte-identical §X1 banded/full.
    let pin_cols: Vec<Vec<(Node, usize)>> = if minimal_realign_envelope {
        cross_topology_persistent_pin_columns(history, x, l, n, flank_erode)
    } else {
        Vec::new()
    };
    // SplitAndAlign: insert m on (l,n) + re-sample the pendant (m,x).  Returns the two midpoint paths,
    // the pendant path, h', and (logProbSplit=mid+align, logProbMidFwd=mid, logProbAlignFwd=align).
    // §X1 FWD band: guide MSA = BuildMSA(history) [the BASE history — TS pruneGraftAlignForward's
    // guideMSA=BuildMSA(history), ts/mcmc.ts:2567; x is present here for GetPair(k,x), unlike history_ik
    // which has x removed], relay = nearFarEndpoints(history, x, l, n).0.  Built when banding OR pinning
    // (the guide MSA + relay are needed for the per-frame pin resolution even at band_width=Infinity).
    let (relay_fwd, guide_msa_fwd): (Option<Node>, Vec<Vec<(Node, usize)>>) = if band_width.is_finite() || minimal_realign_envelope {
        let r = canonical_root(&history.tree);
        let d = directed_topology(&history.tree, r);
        let p = postorder(&history.tree, r);
        (Some(near_far_endpoints(&history.tree, x, l, n).0), build_msa(history, r, &d, &p))
    } else {
        (None, Vec::new())
    };
    let (phi_lm, phi_mn, phi_mx, h_prime, log_prob_split, log_prob_mid_fwd, log_prob_align_fwd) =
        split_and_align(&mut || rng.random(), l, m, n, x, &history_ik, &history_x, &phi_ln, l_lm, l_mx, spaces.proposal().sub(), lambda, mu, r_frag, use_edge_peel, mode2.map(|(l_mn, _)| l_mn), relay_fwd, &guide_msa_fwd, band_width, &pin_cols, None, fwd_peel_cache);

    // Reverse: phi_ik = compose(i→j, j→k); logSplitAndAlignProbDecomposed on the base history.
    let psi_ij = sampled.get(&make_branch_key(i, j)).unwrap();
    let psi_jk = sampled.get(&make_branch_key(j, k)).unwrap();
    let psi_jx = sampled.get(&make_branch_key(j, x)).unwrap();
    let phi_ik = compose_smide_state_paths(psi_ij, psi_jk);
    // §X1 REV band: guide MSA = BuildMSA(h_prime), relay = nearFarEndpoints(h_prime, x, i, k).0.  Built
    // when banding OR pinning (the §X2 reverse pin resolution runs on the base `history` frame below).
    let (relay_rev, guide_msa_rev): (Option<Node>, Vec<Vec<(Node, usize)>>) = if band_width.is_finite() || minimal_realign_envelope {
        let r = canonical_root(&h_prime.tree);
        let d = directed_topology(&h_prime.tree, r);
        let p = postorder(&h_prime.tree, r);
        (Some(near_far_endpoints(&h_prime.tree, x, i, k).0), build_msa(&h_prime, r, &d, &p))
    } else {
        (None, Vec::new())
    };
    // §X2 DB: the reverse density MUST be scored under the REVERSE KERNEL's own pin set, not the
    // forward's.  `pin_cols` is derived from `a_jx(history)` (the pendant alignment the realign
    // RESAMPLES), so the old path satisfies it BY CONSTRUCTION and the membership guard can never
    // fire — while the kernel actually invoked from `h_prime` would pin any match the forward just
    // CREATED and could not un-make it, i.e. q(H'->H) = 0 against a finite computed density.
    // Mirrored attachment: j is pruned from (l,n) and grafted onto (i,k), so i'=l, k'=n, l'=i, n'=k.
    // Empty when the pin machinery is off ⇒ identical to the pre-fix call.
    let pin_cols_rev: Vec<Vec<(Node, usize)>> = if minimal_realign_envelope {
        cross_topology_persistent_pin_columns(&h_prime, x, i, k, flank_erode)
    } else {
        Vec::new()
    };
    let (log_prob_split_prime, log_prob_mid_rev, log_prob_align_rev) =
        log_split_and_align_prob(i, j, k, x, history, psi_ij, psi_jk, psi_jx, spaces.proposal().sub(), lambda, mu, r_frag, use_edge_peel, relay_rev, &guide_msa_rev, band_width, &pin_cols_rev, None, rev_peel_cache);

    // Reverse SamplePaths density over {(l,m),(m,n),(m,x),(i,k)} rooted l, oriented anc→desc.
    let dir_l = directed_topology(&h_prime.tree, l);
    let orient = |bk: BranchKey, src_anc: Node, path: &[u8]| -> (BranchKey, Vec<u8>) {
        let (lo, hi) = parse_branch(bk);
        if anc(lo, hi, &dir_l) == src_anc {
            (bk, path.to_vec())
        } else {
            (bk, transpose_smide_state_path(path))
        }
    };
    let temp_prime = [
        make_branch_key(l, m),
        make_branch_key(m, n),
        make_branch_key(m, x),
        make_branch_key(i, k),
    ];
    let proposed = vec![
        orient(make_branch_key(l, m), l, &phi_lm),
        orient(make_branch_key(m, n), m, &phi_mn),
        orient(make_branch_key(m, x), m, &phi_mx),
        orient(make_branch_key(i, k), i, &phi_ik),
    ];
    let log_prob_sampled_paths_prime =
        log_sampled_paths_prob(&temp_prime, l, &h_prime, &proposed, lambda, mu, r_frag, mix.t_indel);

    // w_z lift strip: L_mx (root l, on h') and L_jx (root i, on history), each the pendant-only lift.
    let mx_bk = make_branch_key(m, x);
    let mx_oriented = vec![orient(mx_bk, m, &phi_mx)];
    let l_mx_lift = log_sampled_paths_prob(&[mx_bk], l, &h_prime, &mx_oriented, lambda, mu, r_frag, mix.t_indel);
    let jx_bk = make_branch_key(j, x);
    let jx_oriented = vec![(jx_bk, psi_jx.clone())]; // rooted i, anc(j,x)=j ⇒ psi_jx (j→x) as-is
    let l_jx_lift = log_sampled_paths_prob(&[jx_bk], i, history, &jx_oriented, lambda, mu, r_frag, mix.t_indel);
    let dest_lift_sum = log_prob_sampled_paths_prime - l_mx_lift;
    let src_lift_sum = log_prob_sampled_paths - l_jx_lift;

    // The MTM reattach weight's target likelihood MUST use the SAME mixture as the accept target
    // (TS `logLHPrime` routes through `computeLogSub` over the +Γ/+I blocky matrix).  Single-class
    // `log_sub_history` here would drop the mixture correction from the weight ⇒ the weight (hence
    // logHR) diverges by exactly the +Γ mixture term (the alignNode/alignSubtree moves score their
    // target via `engine_full_target`, which is already mixture-aware — that is why only reattachMtm
    // showed the divergence).  `log_sub_history_mix` reduces to `log_sub_history` for the trivial mix.
    // logLHPrime: the fast carried-CLV weight (matching the runner's `substLogSubFast`) when a scorer is
    // supplied, else the exact full peel.  logLHistory (the base's weight) is ALWAYS the exact peel —
    // matching TS `logTarget(history)` (ts/mcmc.ts:2643), which does NOT use the fast path.
    // §A5: add the trait-CTMC DATA factor to the weight (TS full target = logSub+logIndel+logTrait); the
    // trait-LL is a per-history scalar INDEPENDENT of the substitution fast-path, so it is appended to BOTH
    // the carried-CLV and the exact-peel branches identically.
    let trait_prime = trait_ref.map_or(0.0, |tm| trait_log_likelihood(&h_prime, tm));
    // C2a: the WEIGHT's substitution term is tempered RESULT-LEVEL by 1/T_sub (TS logLHPrime = the full
    // tempered target `invT_sub·logSub + logIndel[+trait]`); logIndel is already tempered per-transition
    // inside `indel_factor.log_indel`.  (The carried-CLV fast path `score_external_hprime` tempers the SAME
    // way — TS's `substLogSubFast` is scored at the rung temperature.)
    let log_lh_prime = match scorer {
        Some(sc) => temper_logsub(sc.score_external_hprime(&h_prime, m, l, n), mix.t_sub) + indel_factor.log_indel(&h_prime) + trait_prime,
        None => temper_logsub(log_sub_history_space(&h_prime, tsp.sub()), mix.t_sub) + indel_factor.log_indel(&h_prime) + trait_prime,
    };
    // INC-O2b: the caller passes `base_log_lh_history` (= history_weight_target(history, …)), hoisted once
    // per direction (was a full whole-tree peel here on EVERY length-try).  debug_assert pins the bit-identity
    // in debug builds (any drift = a canary the caller's hoist diverged from the per-try value).
    debug_assert_eq!(
        base_log_lh_history.to_bits(),
        history_weight_target(history, spaces.target(), indel_factor, trait_ref).to_bits(),
        "base_log_lh_history must equal history_weight_target(history, …) exactly"
    );
    let log_lh_history = base_log_lh_history;
    let valid = log_prob_split.is_finite() && log_prob_sampled_paths.is_finite();

    PgaBreakdown {
        h_prime,
        log_prob_sampled_paths,
        log_prob_sampled_paths_prime,
        log_prob_mid_fwd,
        log_prob_mid_rev,
        log_prob_split,
        log_prob_split_prime,
        log_lh_prime,
        log_lh_history,
        valid,
        len_ln,
        len_ik,
        log_prob_align_fwd,
        log_prob_align_rev,
        dest_lift_sum,
        src_lift_sum,
    }
}

/// Validation entry: run `prune_graft_forward` for a supplied attachment `(i,j,x,l,n)` +
/// offsets `(l_lm,l_mx)` with a fresh MT19937.  Returns JSON of the breakdown log-fields +
/// h′'s branch-length set + canonical pairwise (for a bit-check vs TS `pruneGraftForward`).
#[allow(clippy::too_many_arguments)]
/// Serialize a `PgaBreakdown` (all log-fields incl. the w_z align/lift fields) + h′'s branch-length
/// set + canonical pairwise, for a bit-check vs TS.  Shared by the PG + PGA validation entries.
pub(crate) fn pga_breakdown_json(bd: &PgaBreakdown) -> String {
    #[derive(Serialize)]
    struct Pw {
        lo: Node,
        hi: Node,
        pairs: Vec<[usize; 2]>,
    }
    #[derive(Serialize)]
    struct Out {
        #[serde(rename = "logProbSampledPaths")]
        log_prob_sampled_paths: f64,
        #[serde(rename = "logProbSampledPathsPrime")]
        log_prob_sampled_paths_prime: f64,
        #[serde(rename = "logProbMidFwd")]
        log_prob_mid_fwd: f64,
        #[serde(rename = "logProbMidRev")]
        log_prob_mid_rev: f64,
        #[serde(rename = "logProbAlignFwd")]
        log_prob_align_fwd: f64,
        #[serde(rename = "logProbAlignRev")]
        log_prob_align_rev: f64,
        #[serde(rename = "destLiftSum")]
        dest_lift_sum: f64,
        #[serde(rename = "srcLiftSum")]
        src_lift_sum: f64,
        #[serde(rename = "logLHPrime")]
        log_lh_prime: f64,
        #[serde(rename = "logLHistory")]
        log_lh_history: f64,
        valid: bool,
        #[serde(rename = "lenLn")]
        len_ln: f64,
        #[serde(rename = "lenIk")]
        len_ik: f64,
        branches: Vec<[f64; 3]>,
        pairwise: Vec<Pw>,
    }
    let mut branches: Vec<[f64; 3]> = bd
        .h_prime
        .tree
        .iter()
        .map(|&bk| {
            let (lo, hi) = parse_branch(bk);
            [lo as f64, hi as f64, *bd.h_prime.branch_length.get(&bk).unwrap_or(&0.0)]
        })
        .collect();
    branches.sort_by(|a, b| a[0].partial_cmp(&b[0]).unwrap().then(a[1].partial_cmp(&b[1]).unwrap()));
    let mut pairwise: Vec<Pw> = bd
        .h_prime
        .pairwise
        .iter()
        .map(|(&bk, p)| {
            let (lo, hi) = parse_branch(bk);
            Pw { lo, hi, pairs: p.clone() }
        })
        .collect();
    pairwise.sort_by_key(|pw| (pw.lo, pw.hi));
    serde_json::to_string(&Out {
        log_prob_sampled_paths: bd.log_prob_sampled_paths,
        log_prob_sampled_paths_prime: bd.log_prob_sampled_paths_prime,
        log_prob_mid_fwd: bd.log_prob_mid_fwd,
        log_prob_mid_rev: bd.log_prob_mid_rev,
        log_prob_align_fwd: bd.log_prob_align_fwd,
        log_prob_align_rev: bd.log_prob_align_rev,
        dest_lift_sum: bd.dest_lift_sum,
        src_lift_sum: bd.src_lift_sum,
        log_lh_prime: bd.log_lh_prime,
        log_lh_history: bd.log_lh_history,
        valid: bd.valid,
        len_ln: bd.len_ln,
        len_ik: bd.len_ik,
        branches,
        pairwise,
    })
    .unwrap_or_default()
}

pub fn engine_prune_graft_forward(
    d: &HistoryData, i: Node, j: Node, x: Node, l: Node, n: Node, l_lm: f64, l_mx: f64,
    q: &[f64], pi: &[f64], lambda: f64, mu: f64, r_frag: f64, seed: u32,
) -> String {
    let h = History::from_data(d);
    let mut rng = MersenneTwister::new(seed);
    // The isolation entry validates the forward algebra uncapped; the length cap is exercised
    // end-to-end through the full move at the default ratio (engine_move_chain).
    let bd = prune_graft_forward(&mut rng, i, j, x, l, n, &h, l_lm, l_mx, PeelSpaces::same(SubSpace::new(q, pi, MixtureCfg::trivial(), &ObsTable::default())).target(), lambda, mu, r_frag, CapCfg::UNCAPPED, &IndelFactor::Rates { lambda, mu, r: r_frag, temp_indel: 1.0 }, None);
    pga_breakdown_json(&bd)
}

/// Validation entry: `prune_graft_align_forward` (realign) for a supplied attachment + offsets,
/// fresh MT19937 — JSON breakdown (incl. w_z align/lift fields) for a bit-check vs TS.
#[allow(clippy::too_many_arguments)]
pub fn engine_prune_graft_align_forward(
    d: &HistoryData, i: Node, j: Node, x: Node, l: Node, n: Node, l_lm: f64, l_mx: f64,
    q: &[f64], pi: &[f64], lambda: f64, mu: f64, r_frag: f64, seed: u32,
) -> String {
    let h = History::from_data(d);
    let mut rng = MersenneTwister::new(seed);
    let idf = IndelFactor::Rates { lambda, mu, r: r_frag, temp_indel: 1.0 };
    let bllh = history_weight_target(&h, PeelSpaces::same(SubSpace::new(q, pi, MixtureCfg::trivial(), &ObsTable::default())).target(), &idf, None);
    // Cluster D: this wasm/test twin has no m*A compound shadow (single-class `q`), so ONE table serves
    // both roles — now SPELLED via `PeelTables::same` instead of two identical positional arguments.
    // (NB the `ObsTable::default()` here is one of the ~48 empty-table back-doors across the `*_from_data`
    // twins: an empty table means the LEGACY `obs + c*bs` replication, i.e. no IUPAC expansion — see the
    // batch report.)
    let dflt = ObsTable::default();
    let sp = SubSpace::new(q, pi, MixtureCfg::trivial(), &dflt);
    let bd = prune_graft_align_forward(&mut rng, i, j, x, l, n, &h, l_lm, l_mx, lambda, mu, r_frag, CapCfg::UNCAPPED, None, false, PeelSpaces::same(sp), None, &idf, f64::INFINITY, false, 0, None, bllh, &mut None, &mut None);
    pga_breakdown_json(&bd)
}


/// WASM/native entry: `SamplePaths` over the WHOLE tree (canonical order), MT19937 seed.
/// Returns JSON `{paths:[{lo,hi,path:[u8]}], logProb}`.
pub fn engine_sample_paths(d: &HistoryData, root: Node, lambda: f64, mu: f64, r_frag: f64, seed: u32) -> String {
    let h = History::from_data(d);
    let subtree = canonical_sorted_branches(&h);
    let mut rng = MersenneTwister::new(seed);
    let (paths, log_prob) = sample_paths(&mut || rng.random(), &subtree, root, &h, lambda, mu, r_frag, 1.0);
    #[derive(Serialize)]
    struct P {
        lo: Node,
        hi: Node,
        path: Vec<u8>,
    }
    #[derive(Serialize)]
    struct Out {
        paths: Vec<P>,
        #[serde(rename = "logProb")]
        log_prob: f64,
    }
    let ps: Vec<P> = paths
        .into_iter()
        .map(|(bk, path)| {
            let (lo, hi) = parse_branch(bk);
            P { lo, hi, path }
        })
        .collect();
    serde_json::to_string(&Out { paths: ps, log_prob }).unwrap_or_default()
}

// ============================================================================
// ★★ W12 port of `ts/__tests__/pga-fast-logsub-parity.test.ts` — the reattach WEIGHT's assembly.
//
// ⛔ The row's own argument is the W12 thesis verbatim: a cross-tier differential gate cannot see a
// weight that is assembled wrongly in BOTH tiers. The weight is `temper(logSub) + logIndel [+ trait]`,
// and the two places it is built — `history_weight_target` for the BASE and `log_lh_prime`'s two arms
// for `h′` — must assemble the SAME terms, or `new_ll − cur_ll` differences two different targets (the
// #86/#90D wrong-factor class).
//
// ⚠ The fast arm's substitution half is pinned by `carried_clv`'s
// `the_external_hprime_score_equals_the_from_scratch_peel_of_that_very_history` (W12-66); what is left,
// and what is pinned here, is the ASSEMBLY around it.
// ============================================================================
#[cfg(test)]
mod weight_assembly_tests {
    use super::*;

    fn wt_fixture() -> History {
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

    /// **The weight is `temper(logSub) + logIndel`, with the INDEL half NOT tempered a second time.**
    ///
    /// ⛔ The asymmetry is the content. `t_sub` scales the substitution term RESULT-LEVEL, while the
    /// indel temperature is already applied PER TRANSITION inside `log_indel` — so applying `1/t_sub`
    /// to the whole sum would temper the indel half twice, and at the cold rung (`t_sub == 1`) that
    /// mistake is INVISIBLE. ⚠ Which is why the test runs at `t_sub ≠ 1`: the single-chain default is
    /// exactly the configuration under which the defect cannot be seen.
    #[test]
    fn the_reattach_weight_tempers_the_substitution_half_only() {
        let h = wt_fixture();
        let pi = vec![0.3, 0.2, 0.25, 0.25];
        let exch = vec![1.0, 2.0, 0.8, 1.3, 0.9, 1.7];
        let q = crate::kernels::block_gibbs::build_gtr_q(&exch, &pi, true);
        let table = ObsTable::default();
        let indel = IndelFactor::Rates { lambda: 0.05, mu: 0.06, r: 0.4, temp_indel: 1.0 };
        let log_indel = indel.log_indel(&h);
        assert!(log_indel.is_finite() && log_indel < 0.0, "the indel half is {log_indel}");

        for &t_sub in &[1.0f64, 2.0, 0.5] {
            let mix = MixtureCfg { p_inv: 0.0, gamma_alpha: 1.0, gamma_k: 1, t_sub, t_indel: 1.0 };
            let space = SubSpace::new(&q, &pi, mix, &table);
            let got = history_weight_target(&h, PeelSpaces::same(space).target(), &indel, None);
            let log_sub = log_sub_history_space(&h, space);
            let want = log_sub / t_sub + log_indel;
            assert!((got - want).abs() < 1e-12, "t_sub={t_sub}: weight {got} != logSub/t + logIndel = {want}");
            // ⛔ The WRONG assembly — tempering the whole sum — must be DIFFERENT at t_sub ≠ 1.
            let wrong = (log_sub + log_indel) / t_sub;
            if (t_sub - 1.0).abs() > 1e-12 {
                assert!(
                    (got - wrong).abs() > 1e-6,
                    "t_sub={t_sub}: the correct and double-tempered assemblies agree — the test cannot discriminate"
                );
            } else {
                // ⚠ At the cold rung they COINCIDE, which is precisely why a single-chain gate is blind
                //   to this and why the loop must include a hot rung at all.
                assert!((got - wrong).abs() < 1e-12, "at t_sub=1 the two assemblies should coincide");
            }
        }
    }

    /// **The TRAIT factor is ADDITIVE and UNTEMPERED — it enters the weight exactly once.**
    ///
    /// ⛔ The §A5 trait likelihood is a THIRD additive factor, and the reattach WEIGHT omitting it was a
    /// real, measured defect worth 3-18 NATS: the align/slide moves score through `engine_likelihood`
    /// (already trait-aware) while the reattach family runs this separate weight path. ⚠ Pinned as an
    /// EXACT difference — adding a trait model must move the weight by precisely
    /// `trait_log_likelihood(h)` and by nothing else — so a weight that tempered it, scaled it, or added
    /// it twice fails even though every such weight is still finite and still plausible.
    #[test]
    fn the_trait_factor_enters_the_reattach_weight_exactly_once_and_untempered() {
        let h = wt_fixture();
        let pi = vec![0.3, 0.2, 0.25, 0.25];
        let exch = vec![1.0, 2.0, 0.8, 1.3, 0.9, 1.7];
        let q = crate::kernels::block_gibbs::build_gtr_q(&exch, &pi, true);
        let table = ObsTable::default();
        let indel = IndelFactor::Rates { lambda: 0.05, mu: 0.06, r: 0.4, temp_indel: 1.0 };
        // D=3 demes with ASYMMETRIC leaf states and a non-flat stationary, so the trait term is a
        // substantive number rather than something a scaling bug could leave looking right.
        let tm = parse_trait(
            r#"{"d":3,"freq":[0.5,0.3,0.2],"rate":1.7,"leaf_trait":[[0,0],[1,1],[2,2]]}"#,
        )
        .expect("the trait payload is non-empty so parse_trait must yield a model");
        let t_ll = trait_log_likelihood(&h, &tm);
        assert!(t_ll.is_finite() && t_ll < -0.5, "the trait term is {t_ll} — too small to discriminate");

        for &t_sub in &[1.0f64, 2.0, 0.5] {
            let mix = MixtureCfg { p_inv: 0.0, gamma_alpha: 1.0, gamma_k: 1, t_sub, t_indel: 1.0 };
            let space = PeelSpaces::same(SubSpace::new(&q, &pi, mix, &table)).target();
            let without = history_weight_target(&h, space, &indel, None);
            let with = history_weight_target(&h, space, &indel, Some(&tm));
            assert!(
                (with - without - t_ll).abs() < 1e-12,
                "t_sub={t_sub}: the trait factor moved the weight by {} but trait_log_likelihood is {t_ll}",
                with - without
            );
            // ⛔ The TEMPERED spelling must be a DIFFERENT number at a hot rung, or the equality above
            //    could be satisfied by a weight that divides the trait term by t_sub.
            if (t_sub - 1.0).abs() > 1e-12 {
                assert!(
                    (with - without - t_ll / t_sub).abs() > 1e-6,
                    "t_sub={t_sub}: untempered and tempered trait terms agree — the test cannot discriminate"
                );
            }
        }
        // ⚠ `None` must contribute EXACTLY +0.0 (bitwise, not to a tolerance) — that is the
        //   byte-neutrality property every non-trait chain rests on.
        let mix = MixtureCfg::trivial();
        let space = PeelSpaces::same(SubSpace::new(&q, &pi, mix, &table)).target();
        let a = history_weight_target(&h, space, &indel, None);
        let b = temper_logsub(log_sub_history_space(&h, space.sub()), 1.0) + indel.log_indel(&h);
        assert_eq!(a.to_bits(), b.to_bits(), "a None trait model did not contribute exactly +0.0");
    }

    /// **The ELECTRIC-MONK indel owner contributes EXACTLY zero, so the weight is purely substitution.**
    ///
    /// ⛔ `IndelFactor::ConstantZero` is a proper variant rather than a flag, and the weight must read
    /// it through the same dispatch as every other factor. ⚠ A weight that re-spelled
    /// `IndelFactor::Rates{..}` by hand instead of reading the resident one is the exact defect the
    /// `factor_source_guards` exist for — it was found at ELEVEN sites — and here it would show up as
    /// a weight that still carries a TKF92 indel term under `--electric-monk`.
    #[test]
    fn a_constant_zero_indel_owner_leaves_the_weight_purely_substitutional() {
        let h = wt_fixture();
        let pi = vec![0.3, 0.2, 0.25, 0.25];
        let exch = vec![1.0, 2.0, 0.8, 1.3, 0.9, 1.7];
        let q = crate::kernels::block_gibbs::build_gtr_q(&exch, &pi, true);
        let table = ObsTable::default();
        let space = PeelSpaces::same(SubSpace::new(&q, &pi, MixtureCfg::trivial(), &table)).target();
        let got = history_weight_target(&h, space, &IndelFactor::ConstantZero, None);
        let want = log_sub_history_space(&h, SubSpace::new(&q, &pi, MixtureCfg::trivial(), &table));
        assert_eq!(got.to_bits(), want.to_bits(), "a ConstantZero indel owner left a residue in the weight");
        // ⛔ NON-VACUITY: the ordinary TKF92 owner must give a DIFFERENT weight, or the equality above
        //    is about an indel term that is always zero.
        let rates = history_weight_target(
            &h, space, &IndelFactor::Rates { lambda: 0.05, mu: 0.06, r: 0.4, temp_indel: 1.0 }, None,
        );
        assert!((rates - got).abs() > 1e-6, "the TKF92 indel owner contributes nothing on this fixture");
    }
}

#[cfg(test)]
mod minimal_envelope_reverse_pin_tests {
    //! F2.10 minimal realign envelope — the REVERSE kernel pins a match the FORWARD created.
    //!
    //! `prune_graft_align_forward` builds ONE pin set from the BASE history (`:489`) and threads it
    //! into BOTH the forward `split_and_align` and the reverse `log_split_and_align_prob`.  Per-frame
    //! re-resolution makes the two FRAMES agree inside one call; it says nothing about the two
    //! KERNELS.  Pins are a subset of the EXISTING matches of `a_jx(H)` (`pendant persistence` reads
    //! the pendant pair), so an x-residue unmatched in H is unpinned forward — the realign may match
    //! it — while in H' that same residue IS a `(m,x)` match and can satisfy the reverse predicate.
    //!
    //! The fixture is CONSTRUCTED from that proof, not searched for:
    //!   * x = A carries ONE inserted residue (MSA column 2 holds A and nothing else), so in H it is
    //!     unmatched to its parent P and lies in a column reaching no node outside x's subtree;
    //!   * every other column is fully occupied, so in H' the merged column contains `{P,A,l,n,e'}`
    //!     and is reverse-pinnable.
    //! `SampleMidpoint` preserves `a_ln` (sigma-invariance), so the `(l,n)` match columns are the same
    //! in both frames — which is what lets the realign land the new match in a full column.
    use super::*;
    use crate::io::parse_tree_and_msa;

    fn alpha() -> Vec<String> { "acgt".chars().map(|c| c.to_string()).collect() }

    fn build(newick: &str, rows: &[(&str, &str)]) -> (History, Vec<String>) {
        let rows: Vec<(String, String)> =
            rows.iter().map(|(a, b)| (a.to_string(), b.to_string())).collect();
        let p = parse_tree_and_msa(newick, &rows, &alpha(), '-').expect("parse");
        (History::from_data(&p.history), p.node_names)
    }
    fn node(names: &[String], want: &str) -> Node {
        names.iter().position(|s| s == want).expect("name") as Node
    }
    /// x-residue indices that share an MSA column with `j`.
    fn matched_x(h: &History, j: Node, x: Node) -> Vec<usize> {
        let root = canonical_root(&h.tree);
        let dir = directed_topology(&h.tree, root);
        let post = postorder(&h.tree, root);
        build_msa(h, root, &dir, &post).iter()
            .filter(|col| col.iter().any(|&(nn, _)| nn == j))
            .filter_map(|col| col.iter().find(|&&(nn, _)| nn == x).map(|&(_, p)| p))
            .collect()
    }
    fn pinned_x(pins: &[Vec<(Node, usize)>], x: Node) -> Vec<usize> {
        pins.iter().filter_map(|c| c.iter().find(|&&(nn, _)| nn == x).map(|&(_, p)| p)).collect()
    }

    /// ⛔⛔ A ZERO reverse density must make the move REJECT, at EVERY K — not drop out of the
    /// multiple-try reference sum.
    ///
    /// `w_home` carries the reverse density in its DENOMINATOR, so when the envelope-membership guard
    /// fires (`log_prob_align_rev = -inf`, i.e. the reverse kernel cannot produce this state) the home
    /// weight is `+inf` and `log_zr` must be non-finite, which is what `reattach_mtm_move` tests to
    /// reject.  Mapping `+inf` to `NEG_INF` instead asserts the OPPOSITE — weight zero — and
    /// `log_sum_exp` then DROPS the entry, leaving `log_zr` finite and the move acceptable against a
    /// true `q(H'->H) = 0`.
    ///
    /// ⚠ A FLUX GATE IS THE WRONG INSTRUMENT HERE and this test exists because of that: the defect is
    /// reachable only through a K>1 reference set and only for the class the minimal envelope creates,
    /// which on a small fixture may never clear `assert_flux_balanced`'s `min_pairs` floor.  This is a
    /// deterministic arithmetic assertion with no chain, no seed and no threshold.
    #[test]
    fn a_zero_reverse_density_forces_a_reject_at_every_k() {
        let (h, _) = build("((A:0.1,B:0.1)P:0.1,(C:0.1,D:0.1)Q:0.1)R;",
            &[("A", "ac"), ("B", "ac"), ("C", "ac"), ("D", "ac")]);
        let bd = |align_rev: f64| PgaBreakdown {
            h_prime: h.clone(), log_prob_sampled_paths: -1.0, log_prob_sampled_paths_prime: -1.0,
            log_prob_mid_fwd: -1.0, log_prob_mid_rev: -1.0,
            log_prob_split: -2.0, log_prob_split_prime: -2.0,
            log_lh_prime: -10.0, log_lh_history: -10.0,
            valid: true, len_ln: 0.2, len_ik: 0.2, log_prob_align_fwd: -1.0,
            log_prob_align_rev: align_rev, dest_lift_sum: -1.0, src_lift_sum: -1.0,
        };
        // CONTROL: an ordinary finite reverse density gives a finite home weight.
        let (_, w_home_ok) = reattach_weight(&bd(-1.0), -1.0, -1.0, -1.0, -1.0);
        assert!(w_home_ok.is_finite(), "control: a finite reverse density must give a finite home weight, got {w_home_ok}");

        // THE DEFECT: guard fires ⇒ home weight is +inf, NOT -inf.
        let (_, w_home) = reattach_weight(&bd(NEG_INF), -1.0, -1.0, -1.0, -1.0);
        assert_eq!(w_home, f64::INFINITY,
            "a -inf reverse density must give an INFINITE home weight (the reverse kernel cannot \
             produce this state); got {w_home}, which as -inf would mean weight ZERO and be DROPPED \
             from the multiple-try reference sum");

        // And it must survive the reference sum at K=4, so `!log_zr.is_finite()` rejects.
        let k4 = [w_home, -2.0, -2.5, -3.0];
        let log_zr = crate::numerics::math::log_sum_exp(&k4);
        assert!(!log_zr.is_finite(),
            "log_zr over a K=4 reference set containing the +inf home weight must be non-finite so \
             `reattach_mtm_move` rejects; got {log_zr}");
        // K=1 rejects either way — which is exactly why this survived in the K=1 movers.
        assert!(!crate::numerics::math::log_sum_exp(&[w_home]).is_finite());
    }

    /// The reverse density must be scored under the REVERSE kernel's pin set.  A source guard,
    /// because the defect is a single argument at one call site: passing `&pin_cols` there is
    /// silently wrong (it is derived from `a_jx(history)`, which the old path satisfies by
    /// construction), and no value-level assertion on a non-pathological fixture would notice.
    #[test]
    fn the_reverse_density_uses_the_reverse_kernels_own_pin_set() {
        const SRC: &str = include_str!("regraft.rs");
        let body = SRC.split("fn prune_graft_align_forward").nth(1).expect("fn present");
        let rev_call = body
            .lines()
            .find(|l| l.contains("log_split_and_align_prob(i, j, k, x, history,"))
            .expect("reverse call present");
        assert!(rev_call.contains("&pin_cols_rev"),
            "the reverse density must take `pin_cols_rev` (built from h_prime), got: {rev_call}");
        assert!(!rev_call.contains("&pin_cols,"),
            "the reverse density must NOT take the FORWARD pin set: {rev_call}");
        assert!(body.contains("cross_topology_persistent_pin_columns(&h_prime, x, i, k, flank_erode)"),
            "`pin_cols_rev` must be read off h_prime's OWN MSA — the pin set is state-dependent");
    }

    #[test]
    fn the_reverse_kernel_pins_a_match_the_forward_created() {
        // H: P sits between B and U, pendant A.  Column 2 holds A ALONE (an insertion on (P,A)).
        let (h, nm) = build(
            "(((A:0.4,B:0.4)P:0.3,C:0.5)U:0.2,((D:0.4,E:0.4)Q:0.3,F:0.5)V:0.2)R;",
            &[("A", "acgt"), ("B", "ac-t"), ("C", "ac-t"), ("D", "ac-t"), ("E", "ac-t"),
              ("F", "ac-t"), ("P", "ac-t"), ("Q", "ac-t"), ("U", "ac-t"), ("V", "ac-t"), ("R", "ac-t")]);
        // H': P regrafted onto (Q,V); the realign has MATCHED A's residue 2, so every column is full.
        let (hp, nmp) = build(
            "((B:0.4,C:0.5)U:0.2,(((D:0.4,E:0.4)Q:0.3,A:0.4)P:0.3,F:0.5)V:0.2)R;",
            &[("A", "acgt"), ("B", "acgt"), ("C", "acgt"), ("D", "acgt"), ("E", "acgt"),
              ("F", "acgt"), ("P", "acgt"), ("Q", "acgt"), ("U", "acgt"), ("V", "acgt"), ("R", "acgt")]);

        let (j, x) = (node(&nm, "P"), node(&nm, "A"));
        let (l, n) = (node(&nm, "Q"), node(&nm, "V"));      // H: target edge (l,n)
        let (jp, xp) = (node(&nmp, "P"), node(&nmp, "A"));
        let (ip, kp) = (node(&nmp, "B"), node(&nmp, "U"));  // H': reverse target edge (i,k)

        // (1) In H, x-residue 2 is NOT matched to j.
        let m_h = matched_x(&h, j, x);
        assert!(!m_h.contains(&2), "fixture: x-residue 2 must be unmatched in H, got {m_h:?}");
        // (2) In H', it IS matched (the realign created it).
        let m_hp = matched_x(&hp, jp, xp);
        assert!(m_hp.contains(&2), "fixture: x-residue 2 must be matched in H', got {m_hp:?}");

        // (3) The FORWARD pin set does not pin it (pins come from existing matches of a_jx(H)).
        let p_fwd = cross_topology_persistent_pin_columns(&h, x, l, n, 0);
        let fwd = pinned_x(&p_fwd, x);
        assert!(!fwd.contains(&2), "forward must not pin an unmatched residue, got {fwd:?}");

        // (4) The REVERSE kernel (prune j from (l,n), graft onto (i,k)) DOES pin it.
        let p_rev = cross_topology_persistent_pin_columns(&hp, xp, ip, kp, 0);
        let rev = pinned_x(&p_rev, xp);
        println!("forward pins x-residues {fwd:?};  reverse pins {rev:?};  matched in H {m_h:?}");
        assert!(rev.contains(&2),
            "REVERSE must pin x-residue 2 (the match the forward created), got {rev:?}");

        // (5) Therefore the reverse kernel forces a match H does not have: q(H'->H) = 0,
        //     while the code scores the reverse density under the FORWARD pin set, which permits it.
        for p in &rev { assert!(m_hp.contains(p)); }
        assert!(rev.iter().any(|p| !m_h.contains(p)),
            "the reverse pins at least one residue H lacks -- the DB failure");
    }
}
