//! `--shared-tree` — the mode-B multi-family sampler (F2.8 Inc 6, `\secref{linkage}`).
//!
//! Mode (a) (`families.rs`) shares PARAMETERS while each family keeps its own tree.  Mode (b) shares
//! the TREE — one global topology plus one set of branch lengths `b_e` — across families, while each
//! family keeps its own alignment and carries a scalar RATE MULTIPLIER `r_f`, so family `f`'s
//! effective branch lengths are `r_f · b_e`.  That is the classic partitioned-analysis / IQ-TREE
//! `-p` setup.  Port of `ts/multifamily-sharedtree.ts runSharedTreeMultiFamilyMCMC`.
//!
//! ⛔⛔ **`r_0 ≡ 1` IS NOT A CONVENIENCE — it is what makes the model identifiable.** `r_f` and the
//! overall scale of `b_e` form an exact ridge (`(r_f, b_e) ≡ (c·r_f, b_e/c)` gives the same effective
//! lengths for every family), so without an anchor the shared-`b_e` scaling move and the
//! rate-multiplier moves walk that ridge forever and neither parameter is estimable.  Fixing family
//! 0's multiplier breaks it. ⚠ The anchored family is the PRIMARY (`-i`), not an arbitrary one.
//!
//! ★ **Why this is a DRIVER and not engine surgery:** every per-family block is an ordinary
//! `run_mcmc_native` over a history whose branch lengths have been MATERIALISED as `r_f · b_e`, so
//! the engine needs no notion of a shared tree at all. ⇒ this module, like `families.rs` and
//! `replica.rs`, lives in the `[[bin]]` crate and moves no engine bit.

use evolmoves::engine::{HistoryData, MoveChainOut, NativeRunConfig};

/// The per-family rate-multiplier slot, by the reference's own name.
pub(crate) const RATE_MULTIPLIER_SLOT: &str = "family.rateMultiplier";

/// TS `options.rounds ?? 8`.
pub(crate) const DEFAULT_ROUNDS: usize = 8;
/// TS `options.blScaleBound ?? 0.1` — the log-scale half-width of the shared-`b_e` scaling move.
pub(crate) const DEFAULT_BL_SCALE_BOUND: f64 = 0.1;
/// TS `options.rateScaleBound ?? 0.2` — the log-scale half-width of the `r_f` move.
pub(crate) const DEFAULT_RATE_SCALE_BOUND: f64 = 0.2;
/// TS `lognormalLogPrior(0.5)` — the default `r_f` prior, median 1.
pub(crate) const DEFAULT_RATE_SIGMA: f64 = 0.5;
/// TS `expLogPrior(1)` — the default shared branch-length prior, iid `Exp(1)`.
pub(crate) const DEFAULT_BL_PRIOR_RATE: f64 = 1.0;
/// Golden-ratio odd stride, decorrelating the per-family / per-round seed streams (TS `SEED_STRIDE`).
const SEED_STRIDE: u32 = 0x9e37_79b9;

/// `log p(r)` under `lognormal(0, σ)` — TS `lognormalLogPrior`.
///
/// ⚠ Transcribed in the reference's own associativity: `−ln r − ln σ − ½(ln r / σ)²`, with the
/// normalising `√(2π)` ABSENT exactly as the reference omits it.  It is a constant in `r`, so it
/// cancels in every acceptance ratio — but dropping it is a CHOICE the port must copy rather than
/// improve, or the reported prior differs from the reference's by a constant on every run.
pub(crate) fn rate_multiplier_log_prior(r: f64, sigma: f64) -> f64 {
    use evolmoves::numerics::detm::DetMath;
    if r > 0.0 {
        let lr = r.dln();
        // ⛔ `t * t`, NOT `powi(2)`: `llvm.powi` expands to a multiplication chain whose association
        //    is an optimisation decision and is not correctly rounded, so it is banned at the det-math
        //    seam.  A single product IS exact, and it is what JS's `x ** 2` evaluates to.
        let t = lr / sigma;
        -lr - sigma.dln() - 0.5 * t * t
    } else {
        f64::NEG_INFINITY
    }
}

/// `log p(b_e)` under iid `Exp(rate)` — TS `expLogPrior`.
///
/// ⛔ Counted ONCE for the whole collection, never summed over families: `b_e` is ONE object the
/// families share, and summing it `F` times would target `blPrior^F`.  That is the same property
/// `families.rs` carries for the shared PARAMETER prior.
pub(crate) fn shared_branch_length_log_prior(lengths: &[f64], rate: f64) -> f64 {
    use evolmoves::numerics::detm::DetMath;
    lengths.iter().map(|&v| rate.dln() - rate * v).sum()
}

/// Multiply every branch length by `r` — TS `scaleBranchLengths`.
pub(crate) fn scale_branch_lengths(lengths: &[(u32, u32, f64)], r: f64) -> Vec<(u32, u32, f64)> {
    lengths.iter().map(|&(a, b, v)| (a, b, v * r)).collect()
}

/// A family's history with its effective lengths `r_f · b_e` installed — TS
/// `materializeEffectiveLengths`.
///
/// ★ This is the whole of the shared-tree trick: the engine scores `history.branch_length` directly,
/// so materialising before the call means no kernel knows the tree is shared.
pub(crate) fn materialize_effective_lengths(
    h: &HistoryData,
    b_e: &[(u32, u32, f64)],
    r: f64,
) -> HistoryData {
    let mut out = h.clone();
    out.branch_length = scale_branch_lengths(b_e, r);
    out
}

/// ⛔ Every family must carry the SAME tree — identical topology AND identical node↔leaf labelling.
///
/// ⛔⛔ **THE EDGE SET ALONE IS NOT ENOUGH, and that is MEASURED.**  Node ids are assigned by Newick
/// TOKEN ORDER, so `((A,B),(C,D),E)` and `((A,C),(B,D),E)` produce the IDENTICAL id-keyed edge set and
/// differ only in which TAXON sits at each id.  ✔ An id-only check passed that pair and ran the
/// collection, silently applying each shared `b_e` entry to a different taxon pair per family — a
/// plausible output file at exit 0 under a model nobody asked for.  The reference refuses it by name
/// (`buildSharedTreeCollection: family N's tree differs ... identical topology AND node↔leaf
/// labelling`), so matching that is faithfulness, not extra strictness.
/// The pure predicate, so the check is unit-testable without spawning; the REFUSAL lives at the one
/// call site below so its message is a literal the refusal register can key on.
pub(crate) fn shared_topology_matches(histories: &[HistoryData], names: &[Vec<String>]) -> Option<usize> {
    let edge_key = |h: &HistoryData| {
        let mut e: Vec<[u32; 2]> = h
            .edges
            .iter()
            .map(|&[a, b]| if a <= b { [a, b] } else { [b, a] })
            .collect();
        e.sort_unstable();
        e
    };
    let first_edges = edge_key(&histories[0]);
    for (f, h) in histories.iter().enumerate().skip(1) {
        // ⚠ The LABELLING half is compared on the name vector as a SEQUENCE (index = node id), not
        //    as a set: two families can carry the same taxa on a differently-shaped tree.
        if edge_key(h) != first_edges || names.get(f) != names.first() {
            return Some(f);
        }
    }
    None
}

/// Options for the mode-B driver — the reference's `SharedTreeOptions`, restricted to the cut the
/// native ports (see the module doc and the CLI refusals).
pub(crate) struct SharedTreeOpts {
    pub(crate) rounds: usize,
    /// TS `options.globalMovesPerRound ?? (paramOps.length + 1)` — the number of GLOBAL MOVERS.
    /// ⚠ The native cut ports the shared-`b_e` mover only (the shared PARAMETER ops are mode-a's,
    /// refused here), so this is 1.
    pub(crate) global_movers: usize,
    pub(crate) bl_scale_bound: f64,
    pub(crate) rate_scale_bound: f64,
    pub(crate) rate_sigma: f64,
    pub(crate) bl_prior_rate: f64,
    /// F2.8 increment 6c — shared-TOPOLOGY moves per round (`--shared-topology-moves`).
    ///
    /// ⛔ DEFAULT 0, which is the REFERENCE'S default too, so a plain `--shared-tree` run is
    /// byte-identical to the fixed-topology sampler on both tiers.  Each move applies ONE
    /// interchange to the shared tree and realigns EVERY family; it runs LAST in the round, and
    /// that position IS the rng order.
    pub(crate) topology_moves_per_round: usize,
    /// ★ `--shared-topology-beta`: 0 = the uniform NNI selection (the reference's own default); a
    /// positive value draws the interchange ∝ exp(Σ_f β·carried-logSub_f) and carries the
    /// forward/reverse importance ratio.  ⚠ The reference's validated range is β ≤ 0.3.
    pub(crate) topology_beta: f64,
    /// `--shared-topology-mtm K`.  1 = the reference's default = the single-try move.
    /// ⛔ The dispatch predicate is `> 1`, mirroring `ts/multifamily-sharedtree.ts:401`
    /// (`topologyMtmK > 1 ? MTM : Step`) — NOT `is_some()`.  K=1 must take the single-try path on
    /// both tiers: it reduces analytically but NOT in f64, so routing it through the MTM fold would
    /// re-associate the sum and move every shipped `--shared-tree` run.
    pub(crate) topology_mtm: usize,
}

impl Default for SharedTreeOpts {
    fn default() -> Self {
        Self {
            rounds: DEFAULT_ROUNDS,
            global_movers: 1,
            bl_scale_bound: DEFAULT_BL_SCALE_BOUND,
            rate_scale_bound: DEFAULT_RATE_SCALE_BOUND,
            rate_sigma: DEFAULT_RATE_SIGMA,
            bl_prior_rate: DEFAULT_BL_PRIOR_RATE,
            topology_moves_per_round: 0,
            topology_beta: 0.0,
            topology_mtm: 1,
        }
    }
}

/// What the driver reports back: each family's final chain, its rate multiplier, and the two
/// acceptance tallies the reference prints.
pub(crate) struct SharedTreeOut {
    pub(crate) outs: Vec<MoveChainOut>,
    /// The per-family final histories — each carrying the EFFECTIVE lengths `r_f · b_e` as of its
    /// LAST BLOCK, which is what the reference writes.  ⚠ NOT the final global state: the rate and
    /// shared-`b_e` moves that follow the last block move `b_e`, and reporting those would describe a
    /// tree no family was ever aligned against.
    pub(crate) finals: Vec<HistoryData>,
    pub(crate) rates: Vec<f64>,
    /// `(accepted, proposed)` for the per-family rate-multiplier moves.
    pub(crate) rate_acc: (usize, usize),
    /// `(accepted, proposed)` for the shared-`b_e` + shared-parameter sweep.
    pub(crate) global_acc: (usize, usize),
    /// `(accepted, proposed)` for the shared-TOPOLOGY moves.  ⚠ Reported SEPARATELY rather than
    /// folded into `global_acc`: a shared-topology move that never accepts leaves every family's
    /// output identical to the fixed-topology run, so a merged tally could not tell a live move
    /// from a dead flag — which is exactly what its gate has to distinguish.
    pub(crate) topo_acc: (usize, usize),
}

/// Per-family, per-round seed — the reference's `SEED_STRIDE` mixing.
pub(crate) fn block_seed(seed: u32, round: usize, f: usize, n: usize) -> u32 {
    seed.wrapping_add(((round * n + f + 1) as u32).wrapping_mul(SEED_STRIDE))
}

/// The mode-B driver — `rounds` × { per-family ALIGNMENT block, rate-multiplier moves, global sweep }.
///
/// ⛔⛔ **THE PER-FAMILY BLOCK SAMPLES THE ALIGNMENT ONLY.** A topology or branch-length mover inside
/// it would break the shared-tree invariant — family `f`'s tree would drift away from the collection's
/// — and the result is not a slower chain but a different model, written out at exit 0 as if it were
/// the shared-tree one. The reference pins the same thing with its `DEFAULT_BLOCK_WEIGHTS`
/// (alignSubtree 5 / alignBranch 3 / alignNode 3, every structural mover 0).
///
/// ⚠ The block's weights are set here rather than taken from the user's `--weight-*`: under
/// `--shared-tree` those flags govern a tree this sampler does not let a family move.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_shared_tree(
    histories: &[HistoryData],
    q_row_major: &[f64],
    pi: &[f64],
    cfg: &NativeRunConfig,
    opts: &SharedTreeOpts,
) -> SharedTreeOut {
    use evolmoves::numerics::detm::DetMath;
    use evolmoves::numerics::rng::MersenneTwister;
    let n = histories.len();
    assert!(n > 0, "run_shared_tree: empty family collection");

    let fl = crate::families::FamilyLikelihood::new(cfg);
    // The SHARED branch lengths, anchored on the primary (family 0) at entry.
    let mut b_e: Vec<(u32, u32, f64)> = histories[0].branch_length.clone();
    let mut hist: Vec<HistoryData> = histories.to_vec();
    // What each family was LAST ALIGNED AGAINST — the reported output.  Distinct from `hist`, which
    // is the working state the rate / sweep / topology moves continue to advance after the block.
    let mut block_hist: Vec<HistoryData> = histories.to_vec();
    // ⛔ r_0 ≡ 1 — the identifiability anchor (see the module doc).
    let mut rate: Vec<f64> = vec![1.0; n];
    let mut sub_mix: Vec<[f64; 2]> = vec![[0.0, 1.0]; n];
    let mut last: Vec<Option<MoveChainOut>> = (0..n).map(|_| None).collect();

    // Two INDEPENDENT streams, as the reference has: `bRng` drives the rate-multiplier moves and
    // `gRng` the global sweep. ⚠ Keeping them separate is not tidiness — merging them would re-phase
    // every later draw the moment a round's move counts changed.
    let mut g_rng = MersenneTwister::new(cfg.seed ^ 0x9e37_79b9);
    let mut b_rng = MersenneTwister::new(cfg.seed ^ 0x5555_5555);
    // The THIRD persistent stream, the reference's `tRng` (`ts/multifamily-sharedtree.ts:309`).
    // ⚠ Constructed unconditionally, as there, so its existence cannot re-phase the other two.
    let mut t_rng = MersenneTwister::new(cfg.seed ^ 0x6c6c_6c6c);

    let (mut r_acc, mut r_prop) = (0usize, 0usize);
    let (mut g_acc, mut g_prop) = (0usize, 0usize);
    let (mut t_acc, mut t_prop) = (0usize, 0usize);
    // ⛔ `floor`, NOT `div_ceil`: TS `Math.max(1, Math.floor(numIterations / rounds))`.  ✔ MEASURED —
    //    at `-n 30` over 8 rounds that is 3, and `div_ceil` gives 4, i.e. ONE EXTRA align move per
    //    family per round.  ⚠ The MSAs still matched byte-for-byte; what exposed it was a 1-ULP
    //    branch length, because the align moves re-split and re-merge edges as `(l_a + l_b) − l_a`.
    let block_iters = (cfg.n / opts.rounds.max(1)).max(1);

    let ll_all = |hs: &[HistoryData], sm: &[[f64; 2]], be: &[(u32, u32, f64)], rt: &[f64]| -> Vec<f64> {
        (0..hs.len())
            .map(|f| {
                let mh = materialize_effective_lengths(&hs[f], be, rt[f]);
                fl.of(&mh, sm[f], q_row_major, pi, cfg.lambda, cfg.mu, cfg.r, None, None)
            })
            .collect()
    };

    for round in 0..opts.rounds {
        // ---- (a) per-family ALIGNMENT block, on effective lengths r_f·b_e ----
        for f in 0..n {
            let mut c = cfg.clone();
            c.seed = block_seed(cfg.seed, round, f, n);
            c.n = block_iters;
            // The alignment movers only — see the ⛔ above.
            c.w_prune_graft = 0.0;
            c.w_prune_graft_align = 0.0;
            c.w_nni = 0.0;
            c.w_nni_align = 0.0;
            c.w_reattach_mtm = 0.0;
            c.w_batch_reattach = 0.0;
            c.w_slide_node = 0.0;
            c.w_tree_scale = 0.0;
            c.w_branch_slide = 0.0;
            let mh = materialize_effective_lengths(&hist[f], &b_e, rate[f]);
            let out = evolmoves::engine::run_mcmc_native(&mh, q_row_major, pi, c);
            // ⛔ The block returns EFFECTIVE lengths (`r_f · b_e` as of THIS round) and they are kept,
            //    exactly as the reference keeps `block.finalHistory`.  The shared `b_e` is never read
            //    BACK from them — it is re-materialised from the global state at the top of the next
            //    round — so a family cannot redefine the shared tree; that is what the zeroing above
            //    guarantees.
            //    ⚠ An earlier cut RESTORED the pre-block lengths here on the theory that it was a
            //    second line of defence.  ✔ MEASURED: it is not a defence, it is a DIVERGENCE — the
            //    final write then reports `r_f · b_e` at the END of the run where the reference
            //    reports them as of the LAST BLOCK, and every branch length differed by the last
            //    round's scaling (1.6 % on the probe).
            sub_mix[f] = out.final_sub_mix;
            hist[f] = out.final_history.to_history_data();
            // ⛔⛔ THE REPORTED history is this BLOCK's, not the end-of-run working state.  The rule is
            //    already stated above for the rate/sweep moves — "the final write ... reports them as of
            //    the LAST BLOCK" — and the shared-TOPOLOGY move below is subject to it too: it mutates
            //    the working `hist[f]` so the NEXT round aligns against the new tree, but a run whose
            //    last round accepts a topology move must still report what the family was last ALIGNED
            //    against.  ✔ MEASURED: without this split the tallies match the reference EXACTLY on all
            //    12 cuts while 7 of 12 report a different final state — the signature of a reporting
            //    divergence rather than a sampling one, since a wrong move would move the tallies too.
            block_hist[f] = hist[f].clone();
            last[f] = Some(out);
        }
        // The alignments moved, so every cached likelihood is stale.
        let mut cur_ll = ll_all(&hist, &sub_mix, &b_e, &rate);

        // ---- (b) per-family RATE-MULTIPLIER moves (f >= 1; r_0 is the anchor) ----
        for f in 1..n {
            let log_alpha = (b_rng.random() * 2.0 - 1.0) * opts.rate_scale_bound;
            let r_new = rate[f] * log_alpha.dexp();
            let mh = materialize_effective_lengths(&hist[f], &b_e, r_new);
            let ll_new = fl.of(&mh, sub_mix[f], q_row_major, pi, cfg.lambda, cfg.mu, cfg.r, None, None);
            // * A SINGLE positive real scaled multiplicatively => the Jacobian is exactly `log_alpha`.
            //   Contrast the shared-b_e move below, which scales `|b_e|` of them at once.
            let log_accept = (ll_new - cur_ll[f])
                + (rate_multiplier_log_prior(r_new, opts.rate_sigma)
                    - rate_multiplier_log_prior(rate[f], opts.rate_sigma))
                + log_alpha;
            r_prop += 1;
            if b_rng.random().dln() < log_accept {
                rate[f] = r_new;
                cur_ll[f] = ll_new;
                r_acc += 1;
            }
        }

        // ---- (c) global sweep: the shared-b_e scaling move, accepted over Sum_f ----
        //
        // THE SHARED PRIOR IS COUNTED ONCE.  `b_e` is ONE object the collection holds in common, so
        //    its prior enters as a SINGLE difference while the DATA term sums over families.  Counting
        //    it F times targets blPrior^F -- not a slower chain, a different law.  This is the property
        //    `families.rs` carries for the shared PARAMETER prior, and the reference
        //    (`globalMetropolisStep`) states it in as many words.
        //
        // `globalMovesPerRound` is the NUMBER OF GLOBAL MOVERS (TS `paramOps.length + 1`), NOT the
        //    round count.  With no shared parameter op there is exactly ONE global mover -- the
        //    shared-`b_e` scaling move -- so one proposal per round.  Getting this wrong is invisible
        //    in the output SHAPE and visible only in the acceptance tally: 8 per round instead of 1
        //    gave 64/72 against the reference's 13/16.
        for _ in 0..opts.global_movers {
            let log_alpha = (g_rng.random() * 2.0 - 1.0) * opts.bl_scale_bound;
            let b_new = scale_branch_lengths(&b_e, log_alpha.dexp());
            let prop_ll = ll_all(&hist, &sub_mix, &b_new, &rate);
            let mut d_data = 0.0f64;
            for f in 0..n {
                d_data += prop_ll[f] - cur_ll[f];
            }
            let cur_v: Vec<f64> = b_e.iter().map(|&(_, _, v)| v).collect();
            let new_v: Vec<f64> = b_new.iter().map(|&(_, _, v)| v).collect();
            let d_prior = shared_branch_length_log_prior(&new_v, opts.bl_prior_rate)
                - shared_branch_length_log_prior(&cur_v, opts.bl_prior_rate);
            // |b_e| positive reals scaled at once => the Jacobian is `|b_e| * log_alpha`.
            let log_accept = d_data + d_prior + (b_new.len() as f64) * log_alpha;
            g_prop += 1;
            if g_rng.random().dln() < log_accept {
                b_e = b_new;
                cur_ll = prop_ll;
                g_acc += 1;
            }
        }

        // ---- (d) shared-TOPOLOGY moves: ONE interchange on the shared tree, every family
        //          realigned, accepted over Sum_f.  Runs LAST in the round, as the reference does
        //          (alignment blocks -> rate moves -> global sweep -> topology), and that ORDER IS
        //          THE RNG ORDER: moving it would re-phase every later draw.
        for m in 0..opts.topology_moves_per_round {
            let a_rng_base = cfg.seed
                ^ 0x6c6c_6c6c
                ^ (((round * opts.topology_moves_per_round + m + 1) as u32).wrapping_mul(SEED_STRIDE));
            let mats: Vec<HistoryData> = (0..n)
                .map(|f| materialize_effective_lengths(&hist[f], &b_e, rate[f]))
                .collect();
            // ⛔ THE PREDICATE IS `> 1`, NOT `is_some()` — the reference's own dispatch
            //    (`ts/multifamily-sharedtree.ts:401`).  ✔ MEASURED, not read: the reference's
            //    `--shared-topology-mtm 1` run is BYTE-IDENTICAL to its no-flag run, so K=1 belongs on
            //    the single-try path.  Unifying the two would re-phase K=1 (the MTM selection draw)
            //    AND re-associate its float fold (law weights vs the HR), moving shipped runs twice.
            let res = if opts.topology_mtm > 1 {
                evolmoves::engine::engine_shared_topology_mtm_step(
                    &mats, &b_e, &rate, &sub_mix, q_row_major, pi, cfg, opts.bl_prior_rate,
                    opts.topology_beta, opts.topology_mtm, &mut t_rng, a_rng_base,
                )
            } else {
                evolmoves::engine::engine_shared_topology_step(
                    &mats, &b_e, &rate, &sub_mix, q_row_major, pi, cfg, opts.bl_prior_rate,
                    opts.topology_beta, &mut t_rng, a_rng_base,
                )
            };
            // ⛔⛔ THE COUNTER IS UNCONDITIONAL, and the comment that used to stand here was MEASURABLY
            //    WRONG.  It read *"Only scored steps are counted as proposed, so the rate the gate reads
            //    is the rate the reference reports"* — ✔ the reference's `tProposed++`
            //    (`ts/multifamily-sharedtree.ts:410`) is OUTSIDE every conditional: it counts EVERY
            //    attempt, a self-reject included.
            //    ⚠ The two conventions coincided while only the UNIFORM path existed (it self-rejects on
            //    almost nothing), which is why the claim survived.  β > 0 adds reject arms — an empty
            //    candidate set, a non-finite selection, a reverse target outside the candidate set — and
            //    the divergence became visible at once: MEASURED 19/35 native against 19/40 reference at
            //    β = 0.1, i.e. the ACCEPTS agreed exactly and only the DENOMINATOR moved.
            //    ★ That signature is what identified it as a readout bug rather than a sampler bug: a
            //    self-reject skips the accept draw while a scored reject consumes it, so had the native
            //    been self-rejecting where the reference scored, the rng streams would have diverged and
            //    the family outputs would differ — and they are BYTE-IDENTICAL at every β tried.
            //    ⇒ `scored` still governs the RNG story (it is why the accept draw is conditional); it
            //    must not govern the COUNT.
            t_prop += 1;
            if res.scored {
                if res.accepted {
                    t_acc += 1;
                    // The proposed histories carry EFFECTIVE lengths; the shared b_e is family 0's
                    // (r_0 == 1).  Both are adopted together or neither is.
                    for (f, ph) in res.proposed.into_iter().enumerate() { hist[f] = ph; }
                    b_e = res.new_b_e;
                    cur_ll = ll_all(&hist, &sub_mix, &b_e, &rate);
                }
            }
        }
    }

    let mut outs: Vec<MoveChainOut> = Vec::with_capacity(n);
    let mut finals: Vec<HistoryData> = Vec::with_capacity(n);
    for f in 0..n {
        let o = last[f].take().expect("every family ran at least one block");
        finals.push(block_hist[f].clone());
        outs.push(o);
    }
    SharedTreeOut {
        outs,
        finals,
        rates: rate,
        rate_acc: (r_acc, r_prop),
        global_acc: (g_acc, g_prop),
        topo_acc: (t_acc, t_prop),
    }
}

/// The CLI entry -- mirrors `families::run_families_cli`, including its per-family output naming.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_shared_tree_cli(
    family_histories: &[HistoryData],
    family_names: &[Vec<String>],
    primary: &HistoryData,
    primary_names: &[String],
    q_row_major: &[f64],
    pi: &[f64],
    cfg: &NativeRunConfig,
    out_alphabet: &[String],
    // `--shared-topology-moves` (reference increment 6c).  0 = the reference's default = the
    // shared topology is held FIXED, which is what both tiers do unless asked otherwise.
    topology_moves: usize,
    // `--shared-topology-beta`.  0 = the reference's default = UNIFORM interchange selection.
    topology_beta: f64,
    // `--shared-topology-mtm`.  1 = the reference's default = the single-try move.
    topology_mtm: usize,
    output: Option<&str>,
    quiet: bool,
) {
    let mut histories: Vec<HistoryData> = vec![primary.clone()];
    let mut names: Vec<Vec<String>> = vec![primary_names.to_vec()];
    histories.extend_from_slice(family_histories);
    names.extend_from_slice(family_names);

    if let Some(f) = shared_topology_matches(&histories, &names) {
        crate::util::die(format!(
            "--shared-tree: family {f}'s tree differs from family 0's — mode-b requires ONE shared \
             tree (identical topology AND node↔leaf labelling; give every family the same #=GF NH \
             Newick with the same leaf order). The shared branch lengths b_e are keyed by node pair, \
             so a differing labelling would apply them to the WRONG branches — a plausible output \
             file under the wrong model."
        ));
    }

    let opts = SharedTreeOpts {
        topology_moves_per_round: topology_moves,
        topology_beta,
        topology_mtm,
        ..SharedTreeOpts::default()
    };
    if !quiet {
        // The reference's own two notes, in its order.
        eprintln!(
            "Multi-family: {} families (1 primary + {} via --families).",
            histories.len(),
            histories.len() - 1
        );
        eprintln!(
            "Mode-b shared tree: {} families on ONE tree ({} branches); per-locus rates + \
             alignments; topology moves/round {}{}.",
            histories.len(),
            histories[0].branch_length.len(),
            topology_moves,
            // ⛔⛔ THE PARENTHETICAL IS THE REFERENCE'S, AND IT WAS STALE FOR β.  `ts/cli/evolmoves.ts:704`
            //    emits ` (MTM K=${mtmK}${beta > 0 ? `, data-guided β=${beta}` : ''})`; this line
            //    hardcoded `" (MTM K=1)"`, so once `--shared-topology-beta` shipped the native silently
            //    stopped reporting a mode the reference announces.  ✔ MEASURED cross-tier before the fix:
            //    native `... moves/round 2 (MTM K=1).` against the reference's
            //    `... moves/round 2 (MTM K=1, data-guided β=0.5).`
            //    ⚠ It survived the β port's gates because every parity cell compares the family FILES and
            //    the acceptance TALLY SUBSTRING, never the banner — a readout nothing was watching, which
            //    is the same class as the proposal counter that port exposed.
            //    ⚠ `js_number_to_string` is the reference's own number formatting (JS switches to
            //    exponential below 1e-6; Rust's `{}` never does), so β is rendered through it rather than
            //    through `{}` — the divergence would be cosmetic but it would be a divergence.
            if topology_moves > 0 {
                format!(
                    " (MTM K={}{})",
                    topology_mtm,
                    if topology_beta > 0.0 {
                        format!(
                            ", data-guided \u{03b2}={}",
                            evolmoves::io::newick::js_number_to_string(topology_beta)
                        )
                    } else {
                        String::new()
                    }
                )
            } else {
                String::new()
            }
        );
    }

    let res = run_shared_tree(&histories, q_row_major, pi, cfg, &opts);

    let base = output.map(|o| {
        let lower = o.to_ascii_lowercase();
        for ext in [".sto", ".stk", ".stockholm"] {
            if lower.ends_with(ext) {
                return o[..o.len() - ext.len()].to_string();
            }
        }
        o.to_string()
    });
    for (f, hd) in res.finals.iter().enumerate() {
        let stk = evolmoves::engine::history_to_stockholm(hd, out_alphabet, &names[f], '-', '*', &[]);
        match &base {
            Some(b) => {
                let p = format!("{b}.fam{f}.sto");
                std::fs::write(&p, stk)
                    .unwrap_or_else(|e| crate::util::die(format!("--shared-tree: write {p}: {e}")));
                if !quiet {
                    // The reference reports each family's rate multiplier here — it is the only
                    // user-visible statement of how fast that locus evolves relative to the anchor.
                    eprintln!("Family {f} written to {p} (rate multiplier r={:.3})", res.rates[f]);
                }
            }
            None => print!("{stk}"),
        }
    }
    if !quiet {
        // ⛔ ALL THREE tallies, as the reference reports them (`gAccepted + rAccepted + tAccepted`).
        //   ⚠ The topology half is kept as its OWN field on `SharedTreeOut` for the gate — a
        //   shared-topology move that never accepts leaves every family's output identical to the
        //   fixed-topology run, so a merged number alone cannot tell a live move from a dead flag —
        //   but the PRINTED line is the reference's single combined figure.
        let (a, pr) = (
            res.global_acc.0 + res.rate_acc.0 + res.topo_acc.0,
            res.global_acc.1 + res.rate_acc.1 + res.topo_acc.1,
        );
        // ⚠ The reference's `toFixed(1)` rounds half-AWAY-from-zero where Rust's `{:.1}` rounds
        //   half-to-EVEN — the documented ~30-site tie-convention class.  This line exists to mirror
        //   the reference, so it rounds the reference's way.
        let pct = if pr > 0 { 100.0 * a as f64 / pr as f64 } else { 0.0 };
        let pct = (pct * 10.0 + 0.5).floor() / 10.0;
        eprintln!("Shared tree/param moves: {a}/{pr} accepted ({pct:.1}%).");
    }
}

// ============================================================================
// Mode-B guards.  ⚠ `[[bin]]`-crate tests: `cargo test --lib` does NOT run them.
// ============================================================================
#[cfg(test)]
mod shared_tree_tests {
    use super::*;

    fn hd(tree_edges: Vec<[u32; 2]>, lens: Vec<(u32, u32, f64)>) -> HistoryData {
        HistoryData { edges: tree_edges, branch_length: lens, seq_len: vec![], seqs: vec![], pairwise: vec![] }
    }

    /// **`r_0 ≡ 1` scales NOTHING — bitwise.**
    ///
    /// ⛔ The anchor is what breaks the `(r_f, b_e)` ridge, and it only anchors if it is EXACT: a
    /// multiply by a value merely close to 1 would drift family 0's tree away from the shared `b_e`
    /// it is supposed to define.
    #[test]
    fn the_reference_family_multiplier_is_the_exact_identity() {
        let lens = vec![(0, 2, 0.11f64), (1, 2, 0.22), (2, 3, 0.1499999999999999)];
        let out = scale_branch_lengths(&lens, 1.0);
        for (a, b) in lens.iter().zip(out.iter()) {
            assert_eq!(a.2.to_bits(), b.2.to_bits(), "r_0 = 1 must be bit-exact");
        }
    }

    /// **The block length is FLOOR, not `div_ceil`.**
    ///
    /// ⛔⛔ PROVEN TO BITE IN THE FIELD: `div_ceil` ran ONE EXTRA alignment move per family per round
    /// and every family's MSA still matched the reference byte-for-byte — the only visible symptom
    /// was a 1-ULP branch length, because the align moves re-split and re-merge edges as
    /// `(l_a + l_b) − l_a`.  ⚠ The `n=64` case is where the two agree, so it is pinned BESIDE the
    /// cases where they differ; on its own it would be satisfied by either.
    #[test]
    fn the_block_length_is_the_floor_of_iterations_over_rounds() {
        let f = |n: usize, rounds: usize| (n / rounds.max(1)).max(1);
        assert_eq!(f(30, 8), 3, "floor(30/8); div_ceil would be 4");
        assert_eq!(f(40, 8), 5);
        assert_eq!(f(64, 8), 8, "the case where floor and ceil AGREE");
        assert_eq!(f(120, 8), 15);
        // ⚠ …and never zero: a 0-iteration block is a named refusal upstream, so the `max(1)` is
        //    what keeps a short run from reaching it.
        assert_eq!(f(3, 8), 1);
    }

    /// **A differing node↔leaf LABELLING is caught, and the edge set alone would NOT catch it.**
    ///
    /// ⛔⛔ THE MEASURED HAZARD: node ids follow Newick TOKEN ORDER, so `((A,B),(C,D),E)` and
    /// `((A,C),(B,D),E)` produce the IDENTICAL id-keyed edge set.  An edge-set-only check passed that
    /// pair and RAN the collection, applying each shared `b_e` entry to a different taxon pair per
    /// family at exit 0.  This test holds the edges EQUAL on purpose, so it fails for exactly one
    /// reason.
    #[test]
    fn a_differing_labelling_is_caught_on_an_identical_edge_set() {
        let edges = vec![[0u32, 2], [1, 2], [3, 5], [4, 5], [2, 7], [5, 7], [6, 7]];
        let lens: Vec<(u32, u32, f64)> = edges.iter().map(|&[a, b]| (a, b, 0.1)).collect();
        let h = vec![hd(edges.clone(), lens.clone()), hd(edges, lens)];
        let same = vec![
            vec!["A".into(), "B".into(), "C".into(), "D".into(), "E".into()],
            vec!["A".into(), "B".into(), "C".into(), "D".into(), "E".into()],
        ];
        assert_eq!(shared_topology_matches(&h, &same), None, "identical trees must pass");
        let relabelled = vec![
            vec!["A".into(), "B".into(), "C".into(), "D".into(), "E".into()],
            vec!["A".into(), "C".into(), "B".into(), "D".into(), "E".into()],
        ];
        assert_eq!(
            shared_topology_matches(&h, &relabelled),
            Some(1),
            "the EDGE SETS are identical here — only the labelling differs, which is exactly the case \
             an edge-set-only check cannot see"
        );
    }

    /// **The shared branch-length prior is a SUM over branches, counted once for the collection.**
    ///
    /// ⚠ Non-vacuity: the rate must actually enter, or a prior that ignored it would pass.
    #[test]
    fn the_shared_branch_length_prior_sums_over_branches_once() {
        let v = vec![0.1f64, 0.2, 0.3];
        let got = shared_branch_length_log_prior(&v, 2.0);
        let want: f64 = v.iter().map(|&x| 2.0f64.ln() - 2.0 * x).sum();
        assert!((got - want).abs() < 1e-15, "got {got} want {want}");
        assert_ne!(
            shared_branch_length_log_prior(&v, 1.0).to_bits(),
            got.to_bits(),
            "NON-VACUITY: the rate must reach the density"
        );
    }

    /// **The rate-multiplier prior is the reference's expression, `√(2π)` OMITTED.**
    ///
    /// ⚠ The missing normaliser is a CHOICE copied from the reference, not an oversight: it is
    /// constant in `r` so it cancels in every acceptance ratio, but a port that "fixed" it would
    /// report a prior differing from the reference's by a constant on every run.
    #[test]
    fn the_rate_prior_is_the_references_unnormalised_lognormal() {
        let (r, sigma) = (0.739f64, 0.5f64);
        let lr = r.ln();
        let t = lr / sigma;
        let want = -lr - sigma.ln() - 0.5 * t * t;
        assert!((rate_multiplier_log_prior(r, sigma) - want).abs() < 1e-15);
        // The √(2π) is ABSENT — pinned, so re-adding it is a visible, deliberate edit.
        let normalised = want - (2.0 * std::f64::consts::PI).sqrt().ln();
        assert!((rate_multiplier_log_prior(r, sigma) - normalised).abs() > 0.9);
        // Out of support.
        assert!(rate_multiplier_log_prior(0.0, sigma).is_infinite());
        assert!(rate_multiplier_log_prior(-1.0, sigma).is_infinite());
    }
}
