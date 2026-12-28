//! ★★ **F2.8 increment 6c — ONE shared genuine-NNI topology move across all families.**
//!
//! The `--shared-tree` sampler holds ONE topology and ONE set of branch lengths `b_e` across the
//! collection, each family carrying only its own alignment and a scalar rate multiplier `r_f`.  Every
//! other mover in that driver is deliberately per-family and alignment-only — `run_shared_tree`
//! ZEROES every topology mover inside the per-family block, because a family that moved the tree
//! would redefine the shared object.  This module is the ONLY thing that may move it, and it moves it
//! for every family at once.
//!
//! **The move** (port of `ts/multifamily-sharedtree.ts:459-566`): draw ONE interchange on the shared
//! tree and ONE offset fraction `u`; apply the SAME interchange to every family through the validated
//! realigning prune-and-regraft with `l_lm = u·r_f·b_e[l,n]` and `l_mx = r_f·b_e[j,x]` — DETERMINISTIC
//! lengths, so the tree stays synced across families and only the realignment is stochastic, each
//! family on its own rng sub-stream.  Accept over
//!
//! ```text
//!   Σ_f pgaLogHR_f  +  logLengthCorrection  +  Δ(b_e prior)  +  Δ(topology prior)
//! ```
//!
//! ⛔⛔ **THE LAST THREE TERMS ARE COUNTED ONCE, AND THAT IS THE WHOLE CORRECTNESS CONTENT.**
//! `logLengthCorrection` is written in SHARED coordinates, where every `r_f` cancels, and both prior
//! differences are read off FAMILY 0 — sound only because `r_0 ≡ 1` is the identifiability anchor the
//! shared-tree driver pins BITWISE.  Counting any of the three per family would target `prior^F`
//! instead of `prior`: a DIFFERENT STATIONARY LAW, not a slower chain, and it is the exact
//! silent-wrong-answer class the whole `GLOBAL_SLOTS_*` programme exists to prevent.
//!
//! ⛔ **WHY IT LIVES IN THE LIB AND NOT BESIDE THE REST OF THE DRIVER.**  Every kernel it needs —
//! `prune_graft_align_forward`, `enumerate_nni_moves`, `propose_nni_point` — is `pub(crate)`, and the
//! `[[bin]]` is a SEPARATE crate, so none of them is visible there.  Widening three production
//! kernels to `pub` to serve one `[[bin]]` consumer is the move this estate has already declined by
//! name (W5-32).  ⚠ And the one `pub` entry that LOOKS like a shortcut is a trap:
//! `engine_prune_graft_align_forward` is a wasm/test twin that hardcodes `MixtureCfg::trivial()` and
//! `ObsTable::default()`, so routing this move through it would SILENTLY DROP a `--gamma`/`--invariable`
//! mixture and fall back to legacy replication with no IUPAC expansion.
//!
//! ⚠ **SCOPE — v1 is the uniform-NNI, K=1 corner, which is BOTH reference defaults**
//! (`--shared-topology-beta` defaults to 0, `--shared-topology-mtm` to 1).  The data-guided β pick and
//! the offset-only MTM are separate increments and stay REFUSED BY NAME in the CLI until they land;
//! accepting either here would run a different sampler under a flag that claims otherwise.

use crate::engine::*;
use crate::numerics::detm::DetMath;
use crate::numerics::rng::MersenneTwister;
use std::rc::Rc;
use crate::tree::{make_branch_key, parse_branch};

const NEG_INF: f64 = f64::NEG_INFINITY;

/// The reference's per-stream seed stride (`ts/multifamily-sharedtree.ts:174`).
pub const SHARED_SEED_STRIDE: u32 = 0x9e37_79b9;

/// One shared-topology step's outcome, with the acceptance DECOMPOSED.
///
/// ⚠ The decomposition is not debug decoration: `d_prior_be` and `d_topo_prior` are SINGLE
/// differences, and that they are single is the property a flux-balance gate is structurally blind
/// to (a chain that counted them `F` times is still perfectly detailed-balanced — with respect to
/// the wrong law).  A gate therefore has to read these fields, not just the accept rate.
pub struct SharedTopologyOut {
    pub accepted: bool,
    /// Per-family proposed histories at EFFECTIVE lengths (`r_f · b_e'`).  Only meaningful when
    /// `accepted`; on reject the caller keeps its own state untouched.
    pub proposed: Vec<HistoryData>,
    /// The new SHARED lengths — family 0's proposed lengths, valid because `r_0 ≡ 1`.
    pub new_b_e: Vec<(u32, u32, f64)>,
    pub sum_pga_log_hr: f64,
    pub log_length_correction: f64,
    pub d_prior_be: f64,
    pub d_topo_prior: f64,
    /// The pooled ∝-likelihood SELECTION ratio `log q(rev|H') − log q(fwd|H)`.  Exactly `0.0` for the
    /// uniform pick (symmetric), so it is inert unless `--shared-topology-beta > 0`.
    pub sel_hr: f64,
    pub log_accept: f64,
    /// `false` when the step self-rejected BEFORE scoring (no interchange available, a missing edge,
    /// a non-finite per-family ratio, or the sync invariant failing).  ⚠ Distinct from
    /// `accepted == false`: a scored-and-rejected step consumed an accept draw, a self-reject did not.
    pub scored: bool,
}

fn reject(_n: usize) -> SharedTopologyOut {
    SharedTopologyOut {
        accepted: false, proposed: Vec::new(), new_b_e: Vec::new(),
        sum_pga_log_hr: NEG_INF, log_length_correction: 0.0, d_prior_be: 0.0, d_topo_prior: 0.0,
        sel_hr: 0.0, log_accept: NEG_INF, scored: false,
    }
}

/// Look a shared branch length up by its canonical key.
fn len_of(b_e: &[(u32, u32, f64)], a: u32, b: u32) -> Option<f64> {
    let k = make_branch_key(a, b);
    b_e.iter().find(|(x, y, _)| make_branch_key(*x, *y) == k).map(|(_, _, v)| *v)
}

/// The Mode-1 [`HistoryData`] view of a bare [`History`].
///
/// ⚠ `serialize_history_record` cannot serve here: it takes an `EngineState` (it reads the Mode-2
/// ages/rates and the state's `branch_lengths_sorted`), and this move has no chain state — only the
/// proposed history the realign produced.  The field order and the SORTS are the same, so a proposed
/// history round-trips to the driver byte-identically to one the driver produced itself.
fn history_to_data(h: &History) -> HistoryData {
    let mut edges: Vec<[Node; 2]> = h.tree.iter().map(|&bk| { let (a, b) = parse_branch(bk); [a, b] }).collect();
    edges.sort_unstable();
    let mut branch_length: Vec<(Node, Node, f64)> =
        h.branch_length.iter().map(|(&bk, &v)| { let (a, b) = parse_branch(bk); (a, b, v) }).collect();
    branch_length.sort_unstable_by(|x, y| (x.0, x.1).cmp(&(y.0, y.1)));
    let mut seq_len: Vec<(Node, usize)> = h.seq_len.iter().map(|(&k, &v)| (k, v)).collect();
    seq_len.sort_unstable();
    let mut seqs: Vec<(Node, Vec<u32>)> = h.seqs.iter().map(|(&k, v)| (k, v.clone())).collect();
    seqs.sort_unstable_by_key(|(k, _)| *k);
    let mut pairwise: Vec<PairwiseData> = h.pairwise.iter().map(|(&bk, p)| {
        let (lo, hi) = parse_branch(bk);
        PairwiseData { lo, hi, pairs: p.clone() }
    }).collect();
    pairwise.sort_unstable_by(|x, y| (x.lo, x.hi).cmp(&(y.lo, y.hi)));
    HistoryData { edges, branch_length, seq_len, seqs, pairwise }
}

/// The iid exponential branch-length prior over the SHARED lengths, `Σ_e [ln ρ − ρ·b_e]`.
///
/// ⚠ Evaluated on `b_e` itself, NOT on any family's effective `r_f · b_e` — the prior is a statement
/// about the shared object, which is why its difference is counted once.
fn shared_bl_log_prior(b_e: &[(u32, u32, f64)], rate: f64) -> f64 {
    if rate <= 0.0 { return 0.0; }
    b_e.iter().map(|(_, _, l)| rate.dln() - rate * *l).sum()
}

/// ONE shared-topology step.  Returns the decomposition whether or not it accepts.
///
/// `mat_hists` are the per-family histories ALREADY materialised at `r_f · b_e`; `sub_mix[f]` is that
/// family's `[p_inv, gamma_alpha]`.  `t_rng` is the driver's PERSISTENT topology stream — the
/// reference's `tRng = MT(seed ^ 0x6c6c6c6c)` — and is advanced by the interchange draw, the offset
/// draw and (when the step is scored) the accept draw.  `a_rng_base` seeds the per-family
/// realignment streams as `a_rng_base + (f+1)·SHARED_SEED_STRIDE`.
#[allow(clippy::too_many_arguments)]
pub fn engine_shared_topology_step(
    mat_hists: &[HistoryData],
    b_e: &[(u32, u32, f64)],
    rate: &[f64],
    sub_mix: &[[f64; 2]],
    q: &[f64],
    pi: &[f64],
    cfg: &NativeRunConfig,
    bl_prior_rate: f64,
    // ★ `--shared-topology-beta`: 0 selects the UNIFORM NNI (symmetric, selection HR 0); a positive
    // value draws the shared interchange ∝ exp(Σ_f β·carried-logSub_f) and owes the forward/reverse
    // importance ratio, computed below.  ⛔ The two paths have DIFFERENT rng phase — see the draw site.
    beta: f64,
    t_rng: &mut MersenneTwister,
    a_rng_base: u32,
) -> SharedTopologyOut {
    let n = mat_hists.len();
    assert!(n > 0, "engine_shared_topology_step: empty family collection");
    assert_eq!(rate.len(), n, "rate vector must be per-family");
    assert_eq!(sub_mix.len(), n, "sub_mix vector must be per-family");

    let ref_h = History::from_data(&mat_hists[0]);

    // ---- per-family CONFIG, hoisted ABOVE the draw ---------------------------------------------
    // ★ HOISTED 2026-12-28 for `--shared-topology-beta`: the pooled edge scorer must score EVERY
    //   family at the candidate edges BEFORE the interchange is chosen, so the per-family spaces can no
    //   longer be built inside the realignment loop.
    // ✔ BYTE-NEUTRAL BY CONSTRUCTION, not by hope: every value hoisted here is pure configuration
    //   derived from `cfg`/`sub_mix` and consumes NO rng, so moving it cannot re-phase the draw stream
    //   — which is the only way a hoist could move a bit in this function.
    let caps = CapCfg {
        proposal_seq_cap: cfg.max_seq_length,
        length_cap: cfg.max_internal_seq_len_ratio,
        abs_seq_cap: cfg.max_seq_length,
        branch_length_cap: cfg.max_branch_length,
    };
    let indel_factor = IndelFactor::Rates { lambda: cfg.lambda, mu: cfg.mu, r: cfg.r, temp_indel: 1.0 };
    let base_table = if cfg.gaps_as_missing || cfg.extended_obs {
        ObsTable::iupac(&cfg.alphabet)
    } else {
        ObsTable::legacy()
    };
    let fam_hists: Vec<History> = mat_hists.iter().map(History::from_data).collect();
    let mixes: Vec<MixtureCfg> = (0..n)
        .map(|f| MixtureCfg {
            p_inv: sub_mix[f][0], gamma_alpha: sub_mix[f][1], gamma_k: cfg.gamma_k,
            t_sub: 1.0, t_indel: 1.0,
        })
        .collect();
    // ⛔ The table is derived up to the peel's OWN block count, never left at one block — the B3 rule:
    //   a table that addresses a space the peel is not in writes past the leaf's CLV.
    let tables: Vec<ObsTable> = mixes
        .iter()
        .map(|mix| base_table.rederive_blocks(mix.peel_blocks()).unwrap_or_else(|| base_table.clone()))
        .collect();

    /// ★★ `pooledCarriedEdgeScores` (`ts/multifamily-sharedtree.ts:772`) — per candidate,
    /// `Σ_f β·(carried-alignment substitution logSub of family f)`, each family scored on its OWN
    /// history with NO realignment.  ⛔ `−∞` for any candidate unscoreable in SOME family, so it is
    /// never selected — the reference short-circuits the sum the same way.
    fn pooled_edge_scores(
        hists: &[History], mixes: &[MixtureCfg], tables: &[ObsTable], q: &[f64], pi: &[f64],
        beta: f64, j: Node, x: Node, cands: &[OrientedCandidate],
    ) -> Vec<f64> {
        let mut out = vec![0.0f64; cands.len()];
        let scorers: Vec<Option<super::carried_clv::CarriedClvScorer>> = (0..hists.len())
            .map(|f| {
                let space = SubSpace::new(q, pi, mixes[f], &tables[f]);
                super::carried_clv::CarriedClvScorer::new(Rc::new(hists[f].clone()), j, x, space)
            })
            .collect();
        for (m, c) in cands.iter().enumerate() {
            let mut acc = 0.0f64;
            for sc in &scorers {
                let sf = match sc {
                    Some(sc) => beta * sc.score_edge(c.l, c.n),
                    None => NEG_INF,
                };
                if !sf.is_finite() { acc = NEG_INF; break; }
                acc += sf;
            }
            out[m] = acc;
        }
        out
    }

    // ---- ONE shared interchange, drawn on the SHARED topology ----------------------------------
    // ⚠ Uniform (symmetric) ⇒ the selection Hastings is 0 and no term is owed.  The data-guided
    //   ∝ exp(Σ_f β·carried-logSub_f) pick is a separate increment; a β-weighted draw here WITHOUT
    //   its importance ratio would be a silently biased sampler, which is why the CLI refuses β > 0.
    // ⛔⛔ THE DRAW IS ON A FORK, NOT ON `t_rng` ITSELF.  The reference is
    //    `nnAttachmentProposal.sample(forkRng(tRng), refHist, true)` — a FORK consumes exactly ONE
    //    draw from the parent and takes the sample's own draws from the CHILD.  ✔ MEASURED: drawing
    //    directly from `t_rng` leaves it at a different position, so the shared offset `u` below and
    //    every accept draw after it diverge — proposed counts still MATCH (the move fires the right
    //    number of times) while the accepts and the reached topologies do not, which is exactly the
    //    signature that localises a one-draw phase error rather than a wrong accept assembly.
    //
    // ★★ TWO BRANCHES, AND THEIR RNG PHASE DIFFERS — transcribed from `drawSharedAttachment`
    //   (`ts/multifamily-sharedtree.ts:574`), NOT inferred:
    //     β == 0  `nnAttachmentProposal.sample(forkRng(tRng), …)` → ONE draw from the parent, the
    //              sample's own draws from the CHILD.  Selection HR is 0 (symmetric).
    //     β  > 0  THREE draws from `tRng` DIRECTLY and NO fork: the internal node, the pruned
    //              neighbour, then `pickProportionalLog`.  Owes the selection ratio.
    //   ⛔ Reusing the `fork()` for the β branch would leave the shared offset `u` and every accept
    //     draw at a different stream position: proposal COUNTS would still match while the accepts and
    //     the reached topologies would not — this estate's recorded signature for a one-draw phase
    //     error, and the reason the phase is written out here rather than assumed.
    let (att, log_q_fwd) = if beta > 0.0 {
        // CANONICAL (sorted) node/neighbour order — content-derived, so the rng-indexed picks are
        // reproducible from state content.  Mirrors `batch_reattach_move`'s prune exactly.
        let nodes = get_tree_nodes(&ref_h.tree);
        let mut internal: Vec<Node> =
            nodes.iter().copied().filter(|&v| degree(v, &ref_h.tree) >= 3).collect();
        internal.sort_unstable();
        if internal.is_empty() { return reject(n); }                       // 0 draws
        let jj = internal[(t_rng.random() * internal.len() as f64).floor() as usize];
        let mut nbrs = super::attach::neighbours_of(jj, &ref_h.tree);
        nbrs.sort_unstable();
        if nbrs.len() < 3 { return reject(n); }                            // 1 draw
        let xx = nbrs[(t_rng.random() * nbrs.len() as f64).floor() as usize];
        let cands = super::attach::enumerate_attachment_candidates(&ref_h.tree, jj, xx, &nbrs);
        if cands.is_empty() { return reject(n); }                           // 2 draws
        let fwd = pooled_edge_scores(&fam_hists, &mixes, &tables, q, pi, beta, jj, xx, &cands);
        let sel = super::attach::pick_proportional_log(&mut || t_rng.random(), &fwd);
        if sel < 0 { return reject(n); }
        let c = &cands[sel as usize];
        (
            AttachmentPoint {
                j: jj, x: xx, i: c.i, k: c.k, l: c.l, n: c.n, target_branch: c.target_branch,
            },
            Some(super::attach::selection_log_q(&fwd, sel as usize)),
        )
    } else {
        let mut nni_rng = t_rng.fork();
        match propose_nni_point(&mut || nni_rng.random(), &ref_h) {
            Some(a) => (a, None),
            None => return reject(n), // no interchange exists (e.g. a degree-2-rooted 4-taxon tree)
        }
    };
    let (i, j, x, k, l, nn) = (att.i, att.j, att.x, att.k, att.l, att.n);

    let (l_ln, l_jx, l_ij, l_jk) = match (
        len_of(b_e, l, nn), len_of(b_e, j, x), len_of(b_e, i, j), len_of(b_e, j, k),
    ) {
        (Some(a), Some(b), Some(c), Some(d)) => (a, b, c, d),
        _ => return reject(n),
    };

    let u = t_rng.random();   // ONE shared split-offset fraction

    // The offset Jacobian, in SHARED coordinates — every `r_f` cancels, so it is counted ONCE.
    let log_length_correction = l_ln.dln() - (l_ij + l_jk).dln();

    // ---- per-family realignment, SAME interchange and SAME offset -------------------------------
    // (`caps` / `indel_factor` / `base_table` / `mixes` / `tables` / `fam_hists` are hoisted above.)
    let mut proposed: Vec<HistoryData> = Vec::with_capacity(n);
    let mut proposed_hists: Vec<History> = Vec::with_capacity(n);
    let mut sum_pga_log_hr = 0.0f64;

    for f in 0..n {
        let h = fam_hists[f].clone();
        let spaces = PeelSpaces::same(SubSpace::new(q, pi, mixes[f], &tables[f]));

        let r = rate[f];
        let l_lm = u * r * l_ln;    // = r·(u·b_e[l,n]) ⇒ synced across families by construction
        let l_mx = r * l_jx;        // inherited pendant
        let mut child = MersenneTwister::new(a_rng_base.wrapping_add((f as u32 + 1).wrapping_mul(SHARED_SEED_STRIDE)));
        let mut forked = child.fork();

        let base_llh = history_weight_target(&h, spaces.target(), &indel_factor, None);
        // ⚠ `scorer: None` and `use_edge_peel: false` are the REFERENCE'S call, not a simplification:
        //   its top-level `PruneGraftAlign` passes neither, so supplying either would score a
        //   different weight than the tier this is matched against.
        let bd = prune_graft_align_forward(
            &mut forked, i, j, x, l, nn, &h, l_lm, l_mx,
            cfg.lambda, cfg.mu, cfg.r, caps, None, false, spaces, None, &indel_factor,
            cfg.band_width, false, 0, None, base_llh, &mut None, &mut None,
        );

        // The reference's exact three differences (`ts/mcmc.ts:2983`): the realign proposal ratio,
        // the sampled-path density ratio, and the likelihood ratio.  ⛔ NO length Jacobian and NO
        // priors — those are the shared, once-counted terms added below.
        let pga = if !bd.valid {
            NEG_INF
        } else {
            (bd.log_prob_split_prime - bd.log_prob_split)
                + (bd.log_prob_sampled_paths_prime - bd.log_prob_sampled_paths)
                + (bd.log_lh_prime - bd.log_lh_history)
        };
        if !pga.is_finite() { return reject(n); }
        sum_pga_log_hr += pga;
        proposed.push(history_to_data(&bd.h_prime));
        proposed_hists.push(bd.h_prime);
    }

    // ---- sync invariant: every family's proposed tree must be byte-identical --------------------
    // ⛔ This is a re-key COLLISION guard, not a tidiness check.  Node ids drive every canonical
    //    enumeration an rng-indexed move reads, so two families whose proposed trees differ in the
    //    BranchKey set are no longer one shared object — and the tree-less `--electric-monk` port
    //    measured exactly this class walking a different chain at exit 0.
    let mut ref_keys: Vec<u64> = proposed_hists[0].tree.iter().copied().collect();
    ref_keys.sort_unstable();
    if proposed_hists[0].tree.len() != ref_h.tree.len() { return reject(n); }
    for ph in proposed_hists.iter().skip(1) {
        let mut ks: Vec<u64> = ph.tree.iter().copied().collect();
        ks.sort_unstable();
        if ks != ref_keys { return reject(n); }
    }

    // ---- the three SHARED, once-counted terms ---------------------------------------------------
    let new_b_e: Vec<(u32, u32, f64)> = proposed[0].branch_length.clone();
    let d_prior_be = shared_bl_log_prior(&new_b_e, bl_prior_rate) - shared_bl_log_prior(b_e, bl_prior_rate);
    // ⚠ The topology prior is UNIFORM over topologies on both tiers, so its difference is exactly 0.
    //   It is kept as a named term rather than dropped: a non-uniform tree prior under `--shared-tree`
    //   would otherwise be silently ignored, and the reference carries the term for the same reason.
    let d_topo_prior = 0.0f64;

    // ---- the SELECTION Hastings -----------------------------------------------------------------
    // ★★ 0 for the uniform pick; the POOLED ∝-likelihood importance ratio for the data-guided one
    //   (`proposeSharedTopologyStep`, `ts/multifamily-sharedtree.ts:541-558`).
    //
    // ⛔ ONLY the TARGET-selection ratio survives, and the reference says why in its own words: *"The
    //   uniform (j,x) node/neighbour factors cancel (SPR preserves the internal-node count and j/x
    //   degrees)"*.  ⇒ the two uniform draws contribute equal densities forward and back, so a reader
    //   expecting four terms here is reading a ratio that has already cancelled.
    //
    // ⚠ The REVERSE set is enumerated on the PROPOSED tree with the same pendant `x` pruned at
    //   `m = j` — `PruneGraftAlign` reuses `j`'s index for the new midpoint — and the target that
    //   returns to the original topology is the MERGED `(i,k)` edge.  A reverse set that does not
    //   contain it is a self-reject, not a zero: scoring `log q = −∞` there would make the ratio
    //   infinite rather than refusing the move.
    let sel_hr = match log_q_fwd {
        None => 0.0,
        Some(q_fwd) => {
            let m = j;
            let mut nb = super::attach::neighbours_of(m, &proposed_hists[0].tree);
            nb.sort_unstable();
            let rev_cands =
                super::attach::enumerate_attachment_candidates(&proposed_hists[0].tree, m, x, &nb);
            let rev =
                pooled_edge_scores(&proposed_hists, &mixes, &tables, q, pi, beta, m, x, &rev_cands);
            let ik = make_branch_key(i, k);
            let idx = match rev_cands.iter().position(|c| c.target_branch == ik) {
                Some(ix) => ix,
                None => return reject(n), // reverse target not in the candidate set
            };
            let q_rev = super::attach::selection_log_q(&rev, idx);
            if !q_rev.is_finite() || !q_fwd.is_finite() { return reject(n); }
            q_rev - q_fwd
        }
    };

    let log_accept = sum_pga_log_hr + log_length_correction + d_prior_be + d_topo_prior + sel_hr;
    assert!(!log_accept.is_nan(), "engine_shared_topology_step: NaN logAccept");

    let accepted = t_rng.random().dln() < log_accept;
    SharedTopologyOut {
        accepted,
        proposed: if accepted { proposed } else { Vec::new() },
        new_b_e: if accepted { new_b_e } else { Vec::new() },
        sum_pga_log_hr, log_length_correction, d_prior_be, d_topo_prior, sel_hr, log_accept,
        scored: true,
    }
}
