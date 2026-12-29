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

/// ★★ **Per-family CONFIGURATION for one shared-topology step — PLAIN DATA, every field readable.**
///
/// ⛔ It exists because TWO movers now need it (`engine_shared_topology_step` and
/// `engine_shared_topology_mtm_step`) and the alternative was re-spelling the mixture + observation
/// table derivation in the second one.  That is this estate's highest-severity measured class — nine
/// sites hand-spelled a likelihood factor in one increment, every one inert until a flag made the two
/// spellings differ — so the derivation has exactly ONE home and both movers read it.
///
/// ✔ BYTE-NEUTRAL BY CONSTRUCTION, not by hope: every field is pure configuration derived from
/// `cfg`/`sub_mix` and consumes NO rng, so hoisting it cannot re-phase the draw stream — the only way
/// a hoist could move a bit in these movers.
struct FamilyCfg {
    caps: CapCfg,
    /// ⚠ `'static` rather than a threaded lifetime: the only variant built here is
    /// `Rates`, which carries no borrow.  A resident mixture variant would need the lifetime —
    /// and the `--shared-tree` driver zeroes every mover that could install one.
    indel_factor: IndelFactor<'static>,
    fam_hists: Vec<History>,
    mixes: Vec<MixtureCfg>,
    tables: Vec<ObsTable>,
}

impl FamilyCfg {
    fn build(mat_hists: &[HistoryData], sub_mix: &[[f64; 2]], cfg: &NativeRunConfig) -> Self {
        let n = mat_hists.len();
        let caps = CapCfg {
            proposal_seq_cap: cfg.max_seq_length,
            length_cap: cfg.max_internal_seq_len_ratio,
            abs_seq_cap: cfg.max_seq_length,
            branch_length_cap: cfg.max_branch_length,
        };
        let indel_factor =
            IndelFactor::Rates { lambda: cfg.lambda, mu: cfg.mu, r: cfg.r, temp_indel: 1.0 };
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
        // ⛔ The table is derived up to the peel's OWN block count, never left at one block — the B3
        //   rule: a table that addresses a space the peel is not in writes past the leaf's CLV.
        let tables: Vec<ObsTable> = mixes
            .iter()
            .map(|mix| {
                base_table.rederive_blocks(mix.peel_blocks()).unwrap_or_else(|| base_table.clone())
            })
            .collect();
        Self { caps, indel_factor, fam_hists, mixes, tables }
    }

    /// The per-family peel space, derived in ONE place so the two movers cannot disagree.
    fn space<'a>(&'a self, f: usize, q: &'a [f64], pi: &'a [f64]) -> SubSpace<'a> {
        SubSpace::new(q, pi, self.mixes[f], &self.tables[f])
    }
}

/// ★★ `pooledCarriedEdgeScores` (`ts/multifamily-sharedtree.ts:772`) — per candidate,
/// `Σ_f β·(carried-alignment substitution logSub of family f)`, each family scored on its OWN
/// history with NO realignment.  ⛔ `−∞` for any candidate unscoreable in SOME family, so it is
/// never selected — the reference short-circuits the sum the same way.
///
/// ⚠ `hists` is a PARAMETER rather than read off `fcfg`: the forward selection scores the CURRENT
/// histories while the reverse scores the PROPOSED ones, and reading the struct would silently score
/// the forward set in both directions — a selection ratio of 1, i.e. the term quietly dropped.
fn pooled_edge_scores(
    hists: &[History], fcfg: &FamilyCfg, q: &[f64], pi: &[f64], beta: f64, j: Node, x: Node,
    cands: &[OrientedCandidate],
) -> Vec<f64> {
    let mut out = vec![0.0f64; cands.len()];
    let scorers: Vec<Option<super::carried_clv::CarriedClvScorer>> = (0..hists.len())
        .map(|f| {
            let space = fcfg.space(f, q, pi);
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

/// Port of `drawSharedAttachment` (`ts/multifamily-sharedtree.ts:574`) — ONE interchange on the
/// SHARED tree, plus the forward selection density when the pick is data-guided.
///
/// ⛔⛔ **THE TWO BRANCHES HAVE DIFFERENT RNG PHASE, and that is the whole reason this is one
/// function rather than two call sites.**  Both the single-try and the MTM mover draw their shared
/// attachment here, so a future edit cannot re-phase one and not the other.
///
/// `None` ⇒ the caller must self-reject (no interchange exists, or the selection is degenerate).
fn draw_shared_attachment(
    ref_h: &History, fcfg: &FamilyCfg, q: &[f64], pi: &[f64], beta: f64,
    t_rng: &mut MersenneTwister,
) -> Option<(AttachmentPoint, Option<f64>)> {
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
    let out = if beta > 0.0 {
        // CANONICAL (sorted) node/neighbour order — content-derived, so the rng-indexed picks are
        // reproducible from state content.  Mirrors `batch_reattach_move`'s prune exactly.
        let nodes = get_tree_nodes(&ref_h.tree);
        let mut internal: Vec<Node> =
            nodes.iter().copied().filter(|&v| degree(v, &ref_h.tree) >= 3).collect();
        internal.sort_unstable();
        if internal.is_empty() { return None; }                       // 0 draws
        let jj = internal[(t_rng.random() * internal.len() as f64).floor() as usize];
        let mut nbrs = super::attach::neighbours_of(jj, &ref_h.tree);
        nbrs.sort_unstable();
        if nbrs.len() < 3 { return None; }                            // 1 draw
        let xx = nbrs[(t_rng.random() * nbrs.len() as f64).floor() as usize];
        let cands = super::attach::enumerate_attachment_candidates(&ref_h.tree, jj, xx, &nbrs);
        if cands.is_empty() { return None; }                           // 2 draws
        let fwd = pooled_edge_scores(&fcfg.fam_hists, fcfg, q, pi, beta, jj, xx, &cands);
        let sel = super::attach::pick_proportional_log(&mut || t_rng.random(), &fwd);
        if sel < 0 { return None; }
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
            None => return None, // no interchange exists (e.g. a degree-2-rooted 4-taxon tree)
        }
    };
    Some(out)
}

/// The SELECTION Hastings ratio — 0 for the uniform pick, the POOLED ∝-likelihood importance ratio
/// for the data-guided one (`proposeSharedTopologyStep`, `ts/multifamily-sharedtree.ts:541-558`).
///
/// ⛔ ONLY the TARGET-selection ratio survives, and the reference says why in its own words: *"The
/// uniform (j,x) node/neighbour factors cancel (SPR preserves the internal-node count and j/x
/// degrees)"*.  ⇒ the two uniform draws contribute equal densities forward and back, so a reader
/// expecting four terms here is reading a ratio that has already cancelled.
///
/// ⚠ The REVERSE set is enumerated on the PROPOSED tree with the same pendant `x` pruned at
/// `m = j` — `PruneGraftAlign` reuses `j`'s index for the new midpoint — and the target that returns
/// to the original topology is the MERGED `(i,k)` edge.  A reverse set that does not contain it is a
/// self-reject, not a zero: scoring `log q = −∞` there would make the ratio infinite rather than
/// refusing the move.  ⇒ `None` ⇒ the caller must self-reject.
///
/// ★ MTM reuses this VERBATIM: the attachment is drawn once per move, outside the try loop, so the
/// selection ratio is identical under both movers — which is what makes `--shared-topology-beta`
/// compose with `--shared-topology-mtm` rather than needing a second derivation.
fn selection_hastings(
    proposed_hists: &[History], fcfg: &FamilyCfg, q: &[f64], pi: &[f64], beta: f64,
    log_q_fwd: Option<f64>, i: Node, j: Node, x: Node, k: Node,
) -> Option<f64> {
    match log_q_fwd {
        None => Some(0.0),
        Some(q_fwd) => {
            let m = j;
            let mut nb = super::attach::neighbours_of(m, &proposed_hists[0].tree);
            nb.sort_unstable();
            let rev_cands =
                super::attach::enumerate_attachment_candidates(&proposed_hists[0].tree, m, x, &nb);
            let rev = pooled_edge_scores(proposed_hists, fcfg, q, pi, beta, m, x, &rev_cands);
            let ik = make_branch_key(i, k);
            let idx = rev_cands.iter().position(|c| c.target_branch == ik)?;
            let q_rev = super::attach::selection_log_q(&rev, idx);
            if !q_rev.is_finite() || !q_fwd.is_finite() { return None; }
            Some(q_rev - q_fwd)
        }
    }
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

    let fcfg = FamilyCfg::build(mat_hists, sub_mix, cfg);

    let (att, log_q_fwd) = match draw_shared_attachment(&ref_h, &fcfg, q, pi, beta, t_rng) {
        Some(v) => v,
        None => return reject(n),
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
        let h = fcfg.fam_hists[f].clone();
        let spaces = PeelSpaces::same(fcfg.space(f, q, pi));

        let r = rate[f];
        let l_lm = u * r * l_ln;    // = r·(u·b_e[l,n]) ⇒ synced across families by construction
        let l_mx = r * l_jx;        // inherited pendant
        let mut child = MersenneTwister::new(a_rng_base.wrapping_add((f as u32 + 1).wrapping_mul(SHARED_SEED_STRIDE)));
        let mut forked = child.fork();

        let base_llh = history_weight_target(&h, spaces.target(), &fcfg.indel_factor, None);
        // ⚠ `scorer: None` and `use_edge_peel: false` are the REFERENCE'S call, not a simplification:
        //   its top-level `PruneGraftAlign` passes neither, so supplying either would score a
        //   different weight than the tier this is matched against.
        let bd = prune_graft_align_forward(
            &mut forked, i, j, x, l, nn, &h, l_lm, l_mx,
            cfg.lambda, cfg.mu, cfg.r, fcfg.caps, None, false, spaces, None, &fcfg.indel_factor,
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
        // ⛔⛔ THE REFERENCE CHECKS **BOTH** HALVES HERE and this mover checked only the finiteness one
        //    until 2026-12-29 (port-debt I-29, found by transcribing the MTM loop line by line):
        //        ts/multifamily-sharedtree.ts:515
        //            if (!isValidHistory(proposed) || !Number.isFinite(pgaLogHR)) return reject;
        //    A proposal that fails STRUCTURAL validation was therefore accepted natively and rejected by
        //    the reference — a silent divergence, not a crash.  `requireBinaryTree` is `false`, matching
        //    `defaultIsValidHistoryOpts` (`ts/history.ts:80`); the MTM sibling at the analogous point
        //    carries the identical pair.
        // ⚠⚠ THE ORDER IS **REVERSED** FROM THE REFERENCE'S, DELIBERATELY, AND THAT IS WORTH SAYING OUT
        //    LOUD RATHER THAN LETTING THE LINE LOOK LIKE A TRANSCRIPTION.  The reference tests validity
        //    FIRST (`!isValidHistory(proposed) || !Number.isFinite(pgaLogHR)`); this tests finiteness
        //    first.  Both arms `reject`, and `isValidHistory` is a PURE predicate with no side effect, so
        //    the OUTCOME is identical either way — but the order here is required: when `bd.valid` is
        //    false `pga` is `NEG_INF`, so `!pga.is_finite()` is true and `||` must stop BEFORE
        //    `is_valid_history` reads `bd.h_prime`, which an invalid breakdown is not required to have
        //    populated.
        // ⚠ THE OBSERVABLE CONSEQUENCE, measured rather than reasoned: under a length cap the validity
        //    half is NEVER CONSULTED — ✔ `--max-seq-length 3` gives 32 finiteness rejections and **0**
        //    validity evaluations, because every rejection short-circuits first.  So if a length-capped
        //    run were ever the configuration that produced a structurally invalid history, this check
        //    would not be the thing that caught it.  The reference, testing validity first, would consult
        //    it there — and would still reject, so no trajectory differs.
        if !pga.is_finite() || is_valid_history(&bd.h_prime, false).is_err() {
            return reject(n);
        }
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
    let sel_hr =
        match selection_hastings(&proposed_hists, &fcfg, q, pi, beta, log_q_fwd, i, j, x, k) {
            Some(v) => v,
            None => return reject(n),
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

/// Reverse-RNG separator so a reverse trial's per-family stream never collides with a forward try's
/// (`ts/multifamily-sharedtree.ts:601`).
const MTM_REV_BASE: u32 = 0x5a5a_5a5a;

/// ★★★ **`--shared-topology-mtm K` (K > 1) — the OUTER-LEVEL multiple-try shared-topology move.**
/// Port of `proposeSharedTopologyMTM` (`ts/multifamily-sharedtree.ts:621`).
///
/// One shared attachment is drawn ONCE (offset-only MTM, à la `reattachMTM`); then K tries each draw
/// a shared offset `u_t` and realign EVERY family.  Each try's JOINT weight pools the per-family
/// **pga-LAW** weights; the reverse reference set is the selected try's pooled HOME weight plus
/// (K−1) reverse offset tries grafting `x` onto the merged `(i,k)` edge.  Accept on
///
/// ```text
///   (logZF − logZR) + logLengthCorrection + Δ(b_e prior) + Δ(topology prior) + selHR
/// ```
///
/// the four tail terms counted ONCE, exactly as the single-try mover counts them.
///
/// ⛔⛔ **THE WEIGHT IS THE pga-LAW, NOT THE pga HASTINGS RATIO, and the difference is the entire
/// move.**  The single-try sums `(splitPrime−split) + (pathsPrime−paths) + (lhPrime−lhHistory)`;
/// MTM's forward weight is `lhPrime − split − paths` and its home weight is
/// `lhHistory − splitPrime − pathsPrime`, so `forward − home` is that same HR **analytically**.
/// ⇒ K=1 reduces to the single-try — but *analytically*, not in f64: the two sum the same addends in
/// a DIFFERENT association, which is this estate's Class-E shape (a shared addend moves the fold
/// seed), paid for six times.  **That is why K=1 is NOT routed here.**
///
/// ★★ **K = 1 IS THE DISPATCHER'S JOB, NOT THIS FUNCTION'S — and the reference agrees.**
/// `ts/multifamily-sharedtree.ts:401` reads `topologyMtmK > 1 ? MTM : Step`, so the reference's own
/// K=1 never enters its MTM function either.  ✔ MEASURED rather than read (the one claim port-debt
/// I-28 flagged as resting on reading): the reference's `--shared-topology-mtm 1` run is
/// BYTE-IDENTICAL to its no-flag run, and the native's no-flag run matches both.  ⇒ the shipped
/// single-try path IS the K=1 corner, and `> 1` is the correct refusal/dispatch predicate on both
/// tiers.  ⛔ Do NOT "unify" the two movers: it would re-phase K=1 *and* re-associate its float fold,
/// moving every shipped `--shared-tree` run twice over.
#[allow(clippy::too_many_arguments)]
pub fn engine_shared_topology_mtm_step(
    mat_hists: &[HistoryData],
    b_e: &[(u32, u32, f64)],
    rate: &[f64],
    sub_mix: &[[f64; 2]],
    q: &[f64],
    pi: &[f64],
    cfg: &NativeRunConfig,
    bl_prior_rate: f64,
    beta: f64,
    k_tries: usize,
    t_rng: &mut MersenneTwister,
    a_rng_base: u32,
) -> SharedTopologyOut {
    let n = mat_hists.len();
    assert!(n > 0, "engine_shared_topology_mtm_step: empty family collection");
    assert_eq!(rate.len(), n, "rate vector must be per-family");
    assert_eq!(sub_mix.len(), n, "sub_mix vector must be per-family");
    assert!(k_tries >= 1, "engine_shared_topology_mtm_step: K must be >= 1");

    let ref_h = History::from_data(&mat_hists[0]);
    let fcfg = FamilyCfg::build(mat_hists, sub_mix, cfg);

    // Shared attachment drawn ONCE (offset-only MTM ⇒ fixed target ⇒ `l_ln` constant).  ★ This is
    // why β COMPOSES with MTM for free: the selection ratio is over a draw that happens once per
    // move, outside the try loop.
    let (att, log_q_fwd) = match draw_shared_attachment(&ref_h, &fcfg, q, pi, beta, t_rng) {
        Some(v) => v,
        None => return reject(n),
    };
    let (i, j, x, k, l, nn) = (att.i, att.j, att.x, att.k, att.l, att.n);

    let (l_ln, l_jx, l_ij, l_jk) = match (
        len_of(b_e, l, nn), len_of(b_e, j, x), len_of(b_e, i, j), len_of(b_e, j, k),
    ) {
        (Some(a), Some(b), Some(c), Some(d)) => (a, b, c, d),
        _ => return reject(n),
    };
    let log_length_correction = l_ln.dln() - (l_ij + l_jk).dln();

    // ---- forward: K offset tries ----------------------------------------------------------------
    struct TryOut {
        proposed: Vec<HistoryData>,
        hists: Vec<History>,
        /// `Σ_f (lhPrime − split − paths)` — the pooled forward pga-LAW weight.
        log_w: f64,
        /// `Σ_f (lhHistory − splitPrime − pathsPrime)` — the pooled HOME weight, carried per try
        /// because only the SELECTED try's home weight enters the reverse set.
        home_w: f64,
    }
    let mut tries: Vec<Option<TryOut>> = Vec::with_capacity(k_tries);
    for t in 0..k_tries {
        let u = t_rng.random();                       // ⛔ ONE draw per try, ALWAYS consumed
        let mut log_w = 0.0f64;
        let mut home_w = 0.0f64;
        let mut hists: Vec<History> = Vec::with_capacity(n);
        let mut datas: Vec<HistoryData> = Vec::with_capacity(n);
        let mut ok = true;
        for f in 0..n {
            let h = fcfg.fam_hists[f].clone();
            let spaces = PeelSpaces::same(fcfg.space(f, q, pi));
            let r = rate[f];
            let l_lm = u * r * l_ln;
            let l_mx = r * l_jx;
            // ⛔⛔ THE SEED INDEX IS `t·(N+1) + (f+1)`, NOT the single-try's `(f+1)`.  The `(N+1)`
            //   stride (not `N`) is the reference's, and it is what keeps try `t`'s family streams
            //   disjoint from try `t+1`'s.  Getting this wrong gives a move that PROPOSES the right
            //   number of times with correlated tries — a biased selection that no byte gate on a
            //   single try could see.
            let seed_idx = (t as u32)
                .wrapping_mul(n as u32 + 1)
                .wrapping_add(f as u32 + 1);
            let mut child = MersenneTwister::new(
                a_rng_base.wrapping_add(seed_idx.wrapping_mul(SHARED_SEED_STRIDE)),
            );
            let mut forked = child.fork();
            let base_llh = history_weight_target(&h, spaces.target(), &fcfg.indel_factor, None);
            let bd = prune_graft_align_forward(
                &mut forked, i, j, x, l, nn, &h, l_lm, l_mx,
                cfg.lambda, cfg.mu, cfg.r, fcfg.caps, None, false, spaces, None, &fcfg.indel_factor,
                cfg.band_width, false, 0, None, base_llh, &mut None, &mut None,
            );
            // ⚠ `isValidHistory` is the reference's check at this point and it guards BOTH movers.
            if !bd.valid || is_valid_history(&bd.h_prime, false).is_err() {
                ok = false;
                break;
            }
            let w = bd.log_lh_prime - bd.log_prob_split - bd.log_prob_sampled_paths;
            if !w.is_finite() { ok = false; break; }
            log_w += w;
            home_w +=
                bd.log_lh_history - bd.log_prob_split_prime - bd.log_prob_sampled_paths_prime;
            datas.push(history_to_data(&bd.h_prime));
            hists.push(bd.h_prime);
        }
        if !ok { tries.push(None); continue; }
        // ⛔ Sync invariant, per try — the same re-key COLLISION guard the single-try applies, and a
        //   failed try is a `None` (weight `−∞`) rather than a move-level reject: the reference
        //   degrades one try, not the whole move.
        let mut ref_keys: Vec<u64> = hists[0].tree.iter().copied().collect();
        ref_keys.sort_unstable();
        if hists[0].tree.len() != ref_h.tree.len() { tries.push(None); continue; }
        let mut synced = true;
        for ph in hists.iter().skip(1) {
            let mut ks: Vec<u64> = ph.tree.iter().copied().collect();
            ks.sort_unstable();
            if ks != ref_keys { synced = false; break; }
        }
        tries.push(if synced { Some(TryOut { proposed: datas, hists, log_w, home_w }) } else { None });
    }

    let log_ws: Vec<f64> =
        tries.iter().map(|t| t.as_ref().map_or(NEG_INF, |t| t.log_w)).collect();
    let log_zf = crate::numerics::math::log_sum_exp(&log_ws);
    if !log_zf.is_finite() { return reject(n); }
    // ⛔ K > 1 ALWAYS consumes the selection draw.  (K = 1 would select deterministically with no
    //   draw — unreachable here, because the dispatcher routes K ≤ 1 to the single-try mover.)
    let star = super::attach::pick_proportional_log(&mut || t_rng.random(), &log_ws);
    if star < 0 { return reject(n); }
    let sel = match tries[star as usize].take() {
        Some(s) => s,
        None => return reject(n),
    };
    let proposed_hists = sel.hists;
    let proposed = sel.proposed;

    // ---- reverse reference set, at the SELECTED joint state ---------------------------------------
    let mut ref_ws: Vec<f64> = vec![sel.home_w];

    let ik_key = make_branch_key(i, k);
    if !proposed_hists[0].branch_length.contains_key(&ik_key) { return reject(n); }
    // ⚠ CANONICAL (sorted) neighbour order, where the reference uses its tree's own ITERATION order.
    //   ⛔ Rust's `Tree` is an `FxHashSet`, so its iteration order is arbitrary and is NOT the
    //   reference's — relying on it would be the canonical-enumeration hazard this project bans by
    //   name.  ✔ The two orders give the SAME answer here, and it is a proof rather than a hope:
    //   `PruneGraftAlign` reuses `j` as the new midpoint, so in the proposed tree `j`'s neighbours
    //   are exactly `{l, n, x}` — degree 3.  `orient_gibbs_target` then picks `i` by subtree
    //   containment (unique) and `k` as the one remaining neighbour (unique once `i` and `x` are
    //   excluded), so no ordering can change either.  The assert below is what keeps that proof
    //   HONEST if a future graft ever changes the midpoint's degree.
    let mut nb_r = super::attach::neighbours_of(j, &proposed_hists[0].tree);
    // ⛔⛔ SORTED, AND THE FIRST CUT WAS NOT — caught by `every_neighbours_of_consumer_is_canonical_or_
    //   declared_order_free`, which named this exact line.  The comment above already CLAIMED canonical
    //   order while the code took `FxHashSet` iteration order, i.e. the prose and the code disagreed and
    //   only the prose was read.  ✔ The 9-cell cross-tier sweep was BYTE-IDENTICAL both before and after
    //   this sort, which is the order-independence proof above confirmed by measurement rather than left
    //   as an argument — but the sort stays, because "the order cannot reach the answer" is a property of
    //   today's degree-3 midpoint, not of the next person's graft.
    nb_r.sort_unstable();
    assert_eq!(
        nb_r.len(), 3,
        "shared-topology MTM: the grafted midpoint must have degree 3 for the reverse orientation \
         to be order-independent; got {} neighbours",
        nb_r.len()
    );
    let oriented_r =
        match super::attach::orient_gibbs_target(&proposed_hists[0].tree, j, x, &nb_r, ik_key) {
            Some(o) => o,
            None => return reject(n),
        };
    let (or_i, or_k, or_l, or_n) = oriented_r;
    let _ = or_k;

    let jx_key = make_branch_key(j, x);
    for tr in 0..(k_tries - 1) {
        let u_r = t_rng.random();                     // ⛔ ONE draw per reverse try, ALWAYS consumed
        let mut log_w_rev = 0.0f64;
        let mut ok = true;
        for f in 0..n {
            // ⛔⛔ THE XOR SEPARATOR.  `aRngBase ^ MTM_REV_BASE` is what keeps a reverse trial's
            //   per-family stream from colliding with a FORWARD try's — without it, reverse try `tr`
            //   and forward try `tr` would realign on the identical stream and the reverse set would
            //   be correlated with the thing it is supposed to normalise.
            let seed_idx = (tr as u32)
                .wrapping_mul(n as u32 + 1)
                .wrapping_add(f as u32 + 1);
            let mut child = MersenneTwister::new(
                (a_rng_base ^ MTM_REV_BASE).wrapping_add(seed_idx.wrapping_mul(SHARED_SEED_STRIDE)),
            );
            let mut forked = child.fork();
            let hp = &proposed_hists[f];
            // ⛔ NOT `r`-scaled, and that asymmetry with the forward half is deliberate: `Hp[f]`
            //   already carries EFFECTIVE lengths (it descends from `mat_hists[f]`, which is
            //   materialised with `r_f` folded in), so multiplying again would scale twice.
            let l_ik_f = match hp.branch_length.get(&ik_key) {
                Some(&v) => v,
                None => { ok = false; break; }
            };
            let l_mx_f = match hp.branch_length.get(&jx_key) {
                Some(&v) => v,
                None => { ok = false; break; }
            };
            let l_lm = u_r * l_ik_f;
            let spaces = PeelSpaces::same(fcfg.space(f, q, pi));
            let base_llh = history_weight_target(hp, spaces.target(), &fcfg.indel_factor, None);
            let bd_r = prune_graft_align_forward(
                &mut forked, or_i, j, x, or_l, or_n, hp, l_lm, l_mx_f,
                cfg.lambda, cfg.mu, cfg.r, fcfg.caps, None, false, spaces, None, &fcfg.indel_factor,
                cfg.band_width, false, 0, None, base_llh, &mut None, &mut None,
            );
            // ⚠ The reverse half checks `valid` ONLY — no `isValidHistory`.  That is the reference's
            //   asymmetry, not an omission: a reverse trial's history is never adopted, so its
            //   structural validity is irrelevant; only its WEIGHT is read.
            if !bd_r.valid { ok = false; break; }
            let w = bd_r.log_lh_prime - bd_r.log_prob_split - bd_r.log_prob_sampled_paths;
            if !w.is_finite() { ok = false; break; }
            log_w_rev += w;
        }
        // ⛔ A failed reverse try is `−∞`, NOT a move-level reject.
        ref_ws.push(if ok { log_w_rev } else { NEG_INF });
    }
    let log_zr = crate::numerics::math::log_sum_exp(&ref_ws);
    if !log_zr.is_finite() { return reject(n); }

    // ---- the shared, once-counted terms -----------------------------------------------------------
    let new_b_e: Vec<(u32, u32, f64)> = proposed[0].branch_length.clone();
    let d_prior_be =
        shared_bl_log_prior(&new_b_e, bl_prior_rate) - shared_bl_log_prior(b_e, bl_prior_rate);
    let d_topo_prior = 0.0f64;
    let sel_hr =
        match selection_hastings(&proposed_hists, &fcfg, q, pi, beta, log_q_fwd, i, j, x, k) {
            Some(v) => v,
            None => return reject(n),
        };

    let sum_pga_log_hr = log_zf - log_zr;
    let log_accept = sum_pga_log_hr + log_length_correction + d_prior_be + d_topo_prior + sel_hr;
    assert!(!log_accept.is_nan(), "engine_shared_topology_mtm_step: NaN logAccept");

    let accepted = t_rng.random().dln() < log_accept;
    SharedTopologyOut {
        accepted,
        proposed: if accepted { proposed } else { Vec::new() },
        new_b_e: if accepted { new_b_e } else { Vec::new() },
        sum_pga_log_hr, log_length_correction, d_prior_be, d_topo_prior, sel_hr, log_accept,
        scored: true,
    }
}
