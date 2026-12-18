//! `EngineState` — the resident chain + `step`/`run_move` dispatch; RF distance + history signatures.
//!
//! Split out of the former monolithic `engine.rs` (pure code motion).

#[allow(unused_imports)]
use crate::engine::*;

/// §X4b port of `ts/diagnostics.ts bipartitions` (L32) + `historySplits` (L379), keyed by LEAF-ID instead of
/// leaf-name.  RF is invariant to the name↔id bijection AND to which canonical side is chosen (both the engine's
/// two compared trees use this same deterministic keying), so the integer RF matches TS bit-for-bit.  Root =
/// `canonical_root` (= `Math.max(ids)`, exactly TS `historySplits`'s root).  Each split key = the sorted
/// leaf-id list of the SMALLER side (balanced ⇒ lex-min of the two sorted-joined id-lists), joined by ','.
/// Leaf ⟺ `degree ≤ 1`.  Pure integer combinatorics — no float, no sum-order canary.
pub(crate) fn bipartitions_leaf_id(tree: &Tree) -> FxHashSet<String> {
    let mut result: FxHashSet<String> = FxHashSet::default();
    if tree.is_empty() {
        return result;
    }
    let root = canonical_root(tree);
    let nodes = get_tree_nodes(tree); // Vec<Node>
    let mut all_leaves: Vec<Node> = nodes.iter().copied().filter(|&n| degree(n, tree) <= 1).collect();
    all_leaves.sort_unstable();
    let total = all_leaves.len();
    if total == 0 {
        return result;
    }
    // Children map rooted at `root` (orientation via directed_topology; order is irrelevant — desc sets are unions).
    let dir = directed_topology(tree, root);
    let mut children: FxHashMap<Node, Vec<Node>> = FxHashMap::default();
    for &bk in tree.iter() {
        let (lo, hi) = parse_branch(bk);
        let m = anc(lo, hi, &dir);
        let n = desc(lo, hi, &dir);
        children.entry(m).or_default().push(n);
    }
    // Descendant-leaf-id SETS (sorted Vecs), postorder (children before parents).
    let post = postorder(tree, root);
    let mut desc_leaves: FxHashMap<Node, Vec<Node>> = FxHashMap::default();
    for &n in &post {
        let set: Vec<Node> = match children.get(&n) {
            None => vec![n],
            Some(ks) if ks.is_empty() => vec![n],
            Some(ks) => {
                let mut acc: Vec<Node> = Vec::new();
                for &c in ks {
                    if let Some(cd) = desc_leaves.get(&c) {
                        acc.extend_from_slice(cd);
                    }
                }
                acc.sort_unstable();
                acc.dedup();
                acc
            }
        };
        desc_leaves.insert(n, set);
    }
    let join_ids = |v: &[Node]| -> String { v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",") };
    for &n in &nodes {
        if n == root {
            continue;
        }
        let dl = match desc_leaves.get(&n) {
            Some(d) => d,
            None => continue,
        };
        let sz = dl.len();
        if sz == 0 || sz == total {
            continue;
        }
        let half = total - sz;
        let side: Vec<Node> = if sz < half {
            dl.clone() // already sorted
        } else if sz > half {
            all_leaves.iter().copied().filter(|x| !dl.contains(x)).collect() // sorted (all_leaves sorted)
        } else {
            // Balanced: lex-min of own vs complement (both sorted), compared by joined id string — deterministic.
            let own = dl.clone();
            let comp: Vec<Node> = all_leaves.iter().copied().filter(|x| !dl.contains(x)).collect();
            if join_ids(&own) <= join_ids(&comp) { own } else { comp }
        };
        result.insert(join_ids(&side));
    }
    result
}

/// §X4b port of `ts/diagnostics.ts robinsonFouldsDistance` (L133): the integer symmetric-difference count of
/// the two trees' bipartition sets (each rooted at `canonical_root`).  `|bp1∖bp2| + |bp2∖bp1|`.
pub(crate) fn robinson_foulds(t1: &Tree, t2: &Tree) -> usize {
    let bp1 = bipartitions_leaf_id(t1);
    let bp2 = bipartitions_leaf_id(t2);
    let mut diff = 0usize;
    for b in &bp1 {
        if !bp2.contains(b) {
            diff += 1;
        }
    }
    for b in &bp2 {
        if !bp1.contains(b) {
            diff += 1;
        }
    }
    diff
}

/// §X4b port of `ts/diagnostics.ts buildStructureSignatures` (L842) for ONE history: the topology split-set
/// (`historySplits` = leaf-id bipartitions) + the aligned-pair set (per leaf-id pair `i<j`, the 1-indexed
/// aligned residue positions from `BuildMSA`, keyed `"a,b:pa,pb"`).  Leaves = `h.seqs` keys sorted ascending
/// (= TS `Array.from(h.seqs.keys()).sort()`).  The downstream reads only set membership/cardinality, so the
/// key format is equivalence-invariant to TS.
pub(crate) fn history_signature(h: &History) -> HistSig {
    let topo = bipartitions_leaf_id(&h.tree);
    let mut aln: FxHashSet<String> = FxHashSet::default();
    if !h.tree.is_empty() {
        let root = canonical_root(&h.tree);
        let dir = directed_topology(&h.tree, root);
        let post = crate::tree::postorder_from_dir(&dir, root);
        let msa = build_msa(h, root, &dir, &post);
        let mut leaves: Vec<Node> = h.seqs.keys().copied().collect();
        leaves.sort_unstable();
        for i in 0..leaves.len() {
            for j in (i + 1)..leaves.len() {
                let a = leaves[i];
                let b = leaves[j];
                // 1-indexed running residue positions (ts extractAlignedPairs L191): posA/posB++ on presence,
                // emit (posA,posB) when BOTH present in the column.
                let mut pa = 0usize;
                let mut pb = 0usize;
                for col in &msa {
                    let ha = col_get(col, a).is_some();
                    let hb = col_get(col, b).is_some();
                    if ha {
                        pa += 1;
                    }
                    if hb {
                        pb += 1;
                    }
                    if ha && hb {
                        aln.insert(format!("{},{}:{},{}", a, b, pa, pb));
                    }
                }
            }
        }
    }
    HistSig { topo, aln }
}

/// A RESIDENT engine state — `History` + RNG + model params + the current logL — kept
/// in Rust across calls (the P2 "handle").  TS drives it move-by-move via
/// [`EngineState::step`] (one boundary crossing per move) or in batch; the History is

/// ⛔ THE PROFILE-MIXTURE PREDICATE, written ONCE.
///
/// A `--sample-cmixture` chain's substitution generator is a PROFILE mixture — C per-class
/// `(Q_c, pi^(c))` — so its peel allocates `C·A` states.  ⚠ `tkfdp.is_none()` is LOAD-BEARING, not
/// defensive: a `--sample-tkfdp` chain ALSO carries a `CMixtureResident` (the CLI reuses the loader to
/// seed TKF-DP's base profile VOCABULARY with the cmixture weights zeroed), but there the profile is
/// NOT the substitution generator — `SubFactor::TkfDp` combines it with the column partition and the
/// Potts field.
///
/// ⛔ WHY IT IS A FUNCTION.  This predicate previously existed at exactly one site, the `ProfileMix`
/// construction, while the obs-table derivation used `MixtureCfg::peel_blocks()` — the RATE-mixture
/// count, which is 1 for a plain cmixture chain.  ✔ MEASURED: that disagreement PANICKED
/// (`likelihood.rs` "observation table is incoherent with the generator — DERIVED for 20 states, but
/// this spec is 10 block(s) × 20") on any protein alignment containing a single IUPAC `X`, while the
/// TypeScript reference ran the same file to completion.  The assert's own comment claimed both sides
/// "come from the same provenance … a property of construction, not luck"; they did not.  Copying the
/// predicate to the derivation sites would have made a THIRD hand-written copy of one fact, which is
/// the defect class this estate keeps paying for — so it is derived from one place instead.
pub(crate) fn profile_mixture_owner<'a>(
    cmixture: Option<&'a CMixtureResident>,
    tkfdp_present: bool,
) -> Option<&'a CMixtureResident> {
    cmixture.filter(|_| !tkfdp_present)
}

/// The CANONICAL peel block count `C` the observation table must be derived at — the one number that
/// must equal `SubSpace::peel_blocks()`, which is what the peel actually allocates against.
/// Profile mixture ⇒ its class count; otherwise the rate mixture's `peel_blocks()`.
pub(crate) fn canonical_peel_blocks(
    cmixture: Option<&CMixtureResident>,
    tkfdp_present: bool,
    mix: &MixtureCfg,
) -> usize {
    match profile_mixture_owner(cmixture, tkfdp_present) {
        Some(rs) => rs.sampled.weights.len(),
        None => mix.peel_blocks(),
    }
}

/// never re-serialized.  This is the shared core of [`engine_move_chain`] and the wasm
/// `EngineHandle`, so the two are trajectory-identical by construction.
pub struct EngineState {
    /// How a realign move chooses its branch.  ⚠ Default `Uniform` ⇒ the historical behaviour,
    /// bit-identical; see [`BranchPick`] for why a non-uniform
    /// weighting over branch LENGTHS needs no Hastings term.
    pub(crate) branch_pick: BranchPick,
    pub(crate) history: History,
    pub(crate) rng: MersenneTwister,
    pub(crate) q: Vec<f64>,
    pub(crate) pi: Vec<f64>,
    /// The carried-CLV ATTACH SCORER's generator = the INPUT `params.sub` (base), NOT the resident
    /// (current-model) `q`.  For a factorOverride model (GY94) `params.sub` is NOT updated by the
    /// override (it stays the base ω/κ codon Q), so TS's `makeCarriedCLVScorer(…, params)` scores the
    /// attach PROPOSAL with the base Q — a DB-safe (MH-corrected) stale heuristic.  The engine must
    /// match it, so the likelihood-weighted attach reads these, while `q`/`pi` (current model) drive
    /// the WEIGHT logLHPrime + logSub.  For non-sampled / +I/+Γ chains `scorer_q == q` (the mixture is
    /// carried in `sub.mix`, so `input q + mix` == the runner's folded `params.sub`) ⇒ no behaviour change.
    pub(crate) scorer_q: Vec<f64>,
    pub(crate) scorer_pi: Vec<f64>,
    /// T2.2 `--final-target`: true ⇒ the TARGET generator `q`/`pi` was swapped to a fixed dense model (the
    /// ACCEPT/weight substitution) while `scorer_q`/`scorer_pi` stay the proposal `-m` base.  Gates OFF the
    /// carried-CLV reattach-weight fast path (so the weight uses the EXACT peel, matching TS `useFastLogSub`
    /// = false under finalTarget).  Default false ⇒ byte-identical.
    pub(crate) final_target: bool,
    pub(crate) lambda: f64,
    pub(crate) mu: f64,
    pub(crate) r: f64,
    pub(crate) cur_ll: f64,
    /// C2a replica MC³ two-axis temperatures for THIS rung.  `t_sub` scales the substitution
    /// emissions + Felsenstein logSub result-level; `t_indel` scales every TKF92 pair-HMM transition
    /// per-transition + the marginal-length prob.  Both 1.0 (default) ⇒ untempered ⇒ byte-identical.
    /// Threaded into the per-move `MixtureCfg` (`t_sub`/`t_indel`) + the base `IndelFactor::Rates`
    /// (`temp_indel`) + the pure-indel realign primitives (`sample_paths`/`log_sampled_paths_prob`).
    pub(crate) t_sub: f64,
    pub(crate) t_indel: f64,
    /// ★ PARITY: memo for `history_weight_target(history, …)` — the ONE full-tree peel in a topology
    /// attempt that is a pure function of the RESIDENT state (history + the target space + indel factor
    /// + trait), so after a REJECTED move it recomputes a BIT-IDENTICAL number.
    ///
    /// ⛔ INVALIDATION IS CONSERVATIVE AND LIVES IN ONE PLACE: `step()` clears it whenever a move is
    /// ACCEPTED.  Every path that can change the history or the substitution/indel/trait parameters goes
    /// through an accepted move, and a REJECTED move mutates nothing (`reattach_mtm_move` only assigns
    /// `*history` inside `if accepted`).  ⇒ reuse is bit-identical BY CONSTRUCTION, not by tolerance.
    ///
    /// ✔ MEASURED (BB12029, reattachMtm K=1/uniform): `prune_column_probspace_into` runs 3,206 column
    /// peels per attempt, of which ~665 are this one base-history peel (~20.7 % of peel work, ~7.5 % of
    /// the attempt).  The other two consumers are NOT cacheable — `log_history_root_pswm` is called only
    /// from `prune_graft_align_forward`/`log_align_nodes_prob`, i.e. on the PROPOSAL (`h_m`), and
    /// `base_llh_rev` peels `h_prime`.
    pub(crate) base_memo: Option<f64>,
    pub(crate) log_scale_bound: f64,
    pub(crate) w_tree_scale: f64,
    pub(crate) w_branch_slide: f64,
    /// iid Exp(rate) per-branch length prior (`--bl-prior-rate`); `None` ⇒ absent.
    pub(crate) bl_prior_rate: Option<f64>,
    /// TKF92 indel-rate resampling (`--sample-indel`); `None` ⇒ the 3 slides are absent
    /// and no indel-rate prior is scored (⇒ byte-identical to the fixed-param chain).
    pub(crate) indel: Option<IndelMoveCfg>,
    /// alignBranch (single-branch Holmes-Bruno realign) selection weight; 0 ⇒ absent.
    pub(crate) w_align_branch: f64,
    /// alignNode (Redelings-Suchard 3-star realign) selection weight; 0 ⇒ absent.
    pub(crate) w_align_node: f64,
    /// alignSubtree (random-subtree realign) selection weight; 0 ⇒ absent.
    pub(crate) w_align_subtree: f64,
    /// subtree-expansion probability for SampleSubtree (alignSubtree only).
    pub(crate) subtree_expansion_prob: f64,
    /// pruneGraft (non-realigning SPR) selection weight; 0 ⇒ absent.
    pub(crate) w_prune_graft: f64,
    /// reattachMtm (realign K-try MTM, the DEFAULT topology mover) selection weight; 0 ⇒ absent.
    pub(crate) w_reattach_mtm: f64,
    /// reattachMtm K (pendantTries, runner default 4) + the logNormal-multiplier pendant σ (default 1).
    pub(crate) reattach_k: usize,
    pub(crate) pendant_sigma: f64,
    /// Attachment policy for reattachMtm + pruneGraft (D3): `None` ⇒ uniform (config default);
    /// `Some(β)` ⇒ likelihood-weighted ∝exp(β·carried-logSub) (`--reattach-attach likelihood`, β
    /// default 0.1 — the CLI/production default).
    pub(crate) attach_likelihood: Option<f64>,
    /// BMTR (batchReattachMTM, MT=116) selection weight; 0 ⇒ absent ⇒ byte-identical.  `bmtr_candidates`
    /// = N; `bmtr_external_carried` = (external != "uniform"); `bmtr_reach` = BFS hop-reach; `bmtr_realign`
    /// = realign:true; `bmtr_beta` = carried β.  Phase-1 Mode-1 sampled-pendant (dated/deferred DEFERRED).
    pub(crate) w_batch_reattach: f64,
    pub(crate) bmtr_candidates: usize,
    pub(crate) bmtr_external_carried: bool,
    pub(crate) bmtr_reach: f64,
    pub(crate) bmtr_realign: bool,
    pub(crate) bmtr_beta: f64,
    /// NNI (non-realigning nearest-neighbour interchange, `attach:'nn'`) selection weight; 0 ⇒ absent.
    pub(crate) w_nni: f64,
    /// NNIA (realigning NNI, `attach:'nn'`) selection weight; 0 ⇒ absent.
    pub(crate) w_nnia: f64,
    /// NNIA F2.10 Part-1 `realignOnlyWhenNecessary` (CLI default TRUE): downgrade NNIA→NNI when the
    /// pendant homology is fully cross-topology-persistent.  (minimalRealignEnvelope Part-2 is still
    /// DEFERRED-BY-NAME — §15 NNI; its CLI default is false ⇒ full envelope, which is what we run.)
    pub(crate) realign_only_when_necessary: bool,
    /// §X1 `bandWidth` (CLI `--band-width`, default Infinity ⇒ full envelope ⇒ byte-identical).  Finite ⇒
    /// the realign/reattach SMIDE Forward runs an AlignmentBandedEnvelope centered on the per-move guide.
    pub(crate) band_width: f64,
    /// §X2 `minimalRealignEnvelope` (CLI `--minimal-realign-envelope`, default false ⇒ byte-identical).
    /// When true, the reattach-family realign pins the cross-topology-persistent columns (F2.10 Part-2).
    pub(crate) minimal_realign_envelope: bool,
    pub(crate) minimal_env_flank_erode: usize,
    /// §X5a SPRA (pruneGraftAlign): realigning K=1 inherited-pendant reattach under the SHARED cfgAttach
    /// policy (`attach_likelihood`).  0 ⇒ absent.  Carries its OWN `spra_realign_only` / `spra_minimal_env`
    /// (TS `config.X ?? true`, resolved harness-side), decoupled from reattachMtm's `?? false`.
    pub(crate) w_prune_graft_align: f64,
    pub(crate) spra_realign_only: bool,
    pub(crate) spra_minimal_env: bool,
    /// §X5a slideNode (non-realigning) / slideNodeAlign (realigning) — K=1 inherited-pendant reattach under
    /// the distance-weighted attach (`slide_reach` hop-reach, ∞ ⇒ whole reduced tree; `slide_decay`
    /// geometric per extra edge, 1 ⇒ uniform within reach).  0 ⇒ absent.  slideNodeAlign threads NEITHER
    /// realignOnly nor minimalEnv in TS ⇒ both off (full-envelope realign).
    pub(crate) w_slide_node: f64,
    pub(crate) w_slide_node_align: f64,
    pub(crate) slide_reach: f64,
    pub(crate) slide_decay: f64,
    /// §X5b sliceBranch: branch-length Gibbs log-slice sampler.  0 ⇒ absent.  `slice_width` = initial slice
    /// width (default 1); `slice_steps` = Neal stepping-out cap (default 10).
    pub(crate) w_slice_branch: f64,
    pub(crate) slice_width: f64,
    pub(crate) slice_steps: usize,
    /// §A7 ancestral-sequence Gibbs term (`ancestralSequencesTerm`).  `w_resample_ancestral` = the
    /// `resampleAncestral` op weight (0 ⇒ term absent ⇒ byte-identical).  `ancestral_resident` = the
    /// per-internal-node residues (filled on the first `resampleAncestral` redraw; the op ignores the
    /// current value ⇒ no setup seed needed).  Single-class only (mixtures DEFERRED-BY-NAME).
    pub(crate) w_resample_ancestral: f64,
    pub(crate) ancestral_resident: Option<FxHashMap<Node, Vec<u32>>>,
    /// §A2 INC-4 — fire the ancestral `onHistoryProposed` plain-hook on reattachMtm (false ⇒ never ⇒ byte-identical).
    pub(crate) ancestral_onhp: bool,
    /// §X3 `localEnvelope` (CLI `--local-envelope`, default false ⇒ byte-identical).  When true, alignSubtree
    /// draws a uniform 2-anchor env-coord box (F2.10 local realign envelope) + folds its `log q(env)` Hastings.
    pub(crate) local_envelope: bool,
    /// §X4a `adaptMoveWeights` (CLI `--adapt-weights`, `objective:'esjd'`): the within-class move-weight
    /// adaptation controller.  `None` ⇒ no tracking, no reweight ⇒ byte-identical to the fixed-weight engine.
    pub(crate) adapt: Option<AdaptState>,
    /// Electric Monk (`--electric-monk`): the indel model is OFF ⇒ the resident `IndelFactor` is
    /// `ConstantZero` (logIndel ≡ 0) instead of `Rates`.  Chain-constant.  false ⇒ ordinary TKF92 indel.
    pub(crate) indel_off: bool,
    /// MixFrag (`--mixfrag` / `--sample-mixfrag`): when `Some`, the resident `IndelFactor` is `Override`
    /// (the fragment-type mixture replaces TKF92's single `r`; λ/μ stay the current chain rates).  Fixed
    /// under `--mixfrag` (chain-constant); MUTATED by the two slides under `--sample-mixfrag` (so the next
    /// Override reads the current mixture — like the resident [λ,μ,r] under `--sample-indel`).  `None` ⇒
    /// base TKF92 / Electric Monk.  Takes precedence over `indel_off` if both set.
    pub(crate) mixfrag: Option<crate::models::mixfrag::MixFragMixture>,
    /// `--sample-mixfrag` config (`Some` ⇒ the two MH logit-slides mixfragExtSlide(114)/mixfragWeightSlide(115)
    /// + the U(0,1)/Dir(α0) prior are active; the mixture above becomes sampled state).  `None` ⇒ fixed `--mixfrag`.
    pub(crate) mixfrag_sample: Option<MixFragSampleCfg>,
    /// Per-slide adaptive σ `[ext, weight]` (init from the cfg, default 0.3; adapted at iter 99, clamp[1e-3,5]
    /// via `mfClampSigma`).  mixfrag_window `[(proposed,accepted); 2]` drives the adaptation (like indel_window).
    pub(crate) mixfrag_sigma: [f64; 2],
    pub(crate) mixfrag_window: [(u32, u32); 2],
    /// Proposal-length caps (forward `maxProposedNodeLen` guard + post-accept `respectsLengthCap`),
    /// derived once from the initial history — the runner's `maxInternalSeqLenRatio` / `maxSeqLength`
    /// / `maxBranchLength` machinery, applied to every move.
    pub(crate) caps: CapCfg,
    /// 0-based iteration counter (incremented once per `step`) — drives the indel-slide σ adaptation
    /// schedule (F5.5 extension F, `ts/mcmc-runner.ts:4746`).
    pub(crate) iter: usize,
    /// Per-indel-axis (κ, rate, r) adaptive slide width σ (init 0.3 = the TS `kappaSigma`/`rateSigma`/
    /// `rSigma` default).  Adapted at the hundred-boundaries `(iter+1)%100==0 && iter < burnIn+100`
    /// (`IndelSlideOperator.adapt`); burnIn is 0 for the engine ⇒ ONE adaptation at iter 99.
    pub(crate) indel_sigma: [f64; 3],
    /// Per-axis acceptance window `(proposed, accepted)` since the last adaptation — the `adaptWindow`
    /// (`ts/mcmc-runner.ts:4753`); reset after each adapt.  `acceptanceRate = accepted/proposed`.
    pub(crate) indel_window: [(u32, u32); 3],
    /// Substitution model: the mutable rate-mixture STATE (+I p_inv, +Γ α/K) + the immutable +I/+Γ MOVE
    /// config.  `SubModel::none()` ⇒ single-class Q, no param moves ⇒ byte-identical to the pre-1b engine.
    /// `pInvSlide`/`alphaSlide` mutate `sub.mix`; every move's `logSub`/prior reads the current `sub`.
    pub(crate) sub: SubModel,
    /// GTR block-Gibbs substitution sampler (`--gtr`).  `Some` ⇒ the resident `q`/`pi` are DERIVED from
    /// `gtr.exch`/`gtr.freq` (rebuilt on an accepted freq/exch move); `None` ⇒ `q`/`pi` are the fixed
    /// input generator (byte-identical to the pre-GTR engine).
    pub(crate) gtr: Option<GtrModel>,
    /// GY94 codon substitution sampler (`--sample-gy-omega`).  `Some` ⇒ the resident `q` is DERIVED from
    /// `gy94.omega`/`gy94.kappa` + the FIXED `gy94.codon_freqs` (rebuilt on an accepted ω/κ slide; `pi`
    /// never changes); `None` ⇒ the pre-GY94 behaviour.  Mutually exclusive with `gtr`.
    pub(crate) gy94: Option<Gy94Model>,
    /// RASER-global-ν covarion sampler (`--sample-raser`).  `Some` ⇒ the resident `q` is the DENSE m·A
    /// COMPOUND generator DERIVED from the base + current ν/α (rebuilt on an accepted ν/α slide; `pi` =
    /// the ν/α-independent compound stationary, fixed), and `obs_table` is the m·A leaf-broadcast CSR.
    /// `None` ⇒ pre-RASER.  Mutually exclusive with `gtr`/`gy94`.  RASER × align/topology moves is
    /// DEFERRED-BY-NAME (the A-alphabet proposal vs m·A target dual obs-table) — guarded off in `new`.
    pub(crate) raser: Option<RaserModel>,
    /// MutSel codon sampler (`--sample-mutsel`).  `Some` ⇒ the resident `q`/`pi` are DERIVED from the
    /// fitness vector + κ + fixed `nuc_freqs` (a fitnessSlide rebuilds BOTH q and pi — π depends on the
    /// fitness; a κ-slide rebuilds only q).  Same 61-codon alphabet as GY94 ⇒ composes with align/
    /// topology (NO obs-table change).  `None` ⇒ pre-MutSel.  Mutually exclusive with `gtr`/`gy94`/`raser`.
    pub(crate) mutsel: Option<MutSelModel>,
    /// codon-site-ω (FUBAR) resident (`--sample-site-omega`).  `Some` ⇒ the substitution factor is the
    /// per-column ω-mixture over the resident z-map (`SubFactor::SiteOmega`); reassign/weight Gibbs resample
    /// z / the grid weights.  FIXED-alignment ⇒ align/topology guarded off in `new`.  Mutually exclusive
    /// with `gtr`/`gy94`/`raser`/`mutsel`.  `None` ⇒ pre-codon-site-ω (byte-identical).
    pub(crate) site_omega: Option<SiteOmegaResident>,
    /// branch-ω (`--branch-omega`): the per-BRANCH ω-model override — each branch uses its class's GY94
    /// generator in the masked Felsenstein peel; the per-class ω's slide.  FIXED-topology + (v1) fixed-align
    /// ⇒ align/topology guarded off in `new`.  Mutually exclusive with the other substitution owners.
    /// `None` ⇒ pre-branch-ω (byte-identical).
    pub(crate) branch_omega: Option<BranchOmegaResident>,
    /// branch-site-ω (`--branch-site-omega`): the per-COLUMN 4-class × per-BRANCH masked override; ω0/ω2 slide
    /// + reassign/weight Gibbs.  FIXED alignment + topology.  Mutually exclusive with the other subst owners.
    /// `None` ⇒ pre-branch-site-ω (byte-identical).
    pub(crate) branch_site_omega: Option<BranchSiteOmegaResident>,
    /// MutSel-sites (`--sample-mutsel-sites`): the per-COLUMN K-class SAMPLED-fitness-profile mixture; reassign/
    /// weight Gibbs + the per-class additive fitness slide.  FIXED-alignment ⇒ align/topology guarded off.
    /// Mutually exclusive with the other substitution owners.  `None` ⇒ pre-MutSel-sites (byte-identical).
    pub(crate) mutsel_sites: Option<MutSelSitesResident>,
    /// CAT (`--sample-cat`): the per-COLUMN growable-K DP site-profile mixture; reassignGibbs (Neal Alg-8) +
    /// alphaZSlice + profileSlide (+ CAT-GTR rhoSlide).  FIXED-alignment ⇒ align/topology guarded off.
    /// Mutually exclusive with the other substitution owners.  `None` ⇒ pre-CAT (byte-identical).
    pub(crate) cat: Option<CatResident>,
    /// Partitions (`--partition`): the GIVEN-label per-column category selector (per-category relative rate +
    /// optional per-category GTR); rateSlide + (unlinked) freq/exch slides.  FIXED-alignment ⇒ align/topology
    /// guarded off.  Mutually exclusive with the other substitution owners.  `None` ⇒ pre-partition (byte-identical).
    pub(crate) partition: Option<PartitionResident>,
    /// C-mixture (`--sample-cmixture`): the immutable site-class PROFILE mixture (LG+C); weightGibbs +
    /// profileGibbs + (opt-in) exchGibbs block-Gibbs via the Holmes-Rubin mixture E-step.  FIXED-alignment ⇒
    /// align/topology guarded off.  Mutually exclusive with the other substitution owners.  `None` ⇒ pre-C-mixture.
    pub(crate) cmixture: Option<CMixtureResident>,
    /// TKF-DP cap-2 Potts column-clustering (`--sample-tkfdp`, §A1 Inc 2): the cluster-aware substitution
    /// OWNER (FIXED partition in Inc 2 — the reassign/pottsSlide/alphaZSlice MOVES are Inc 3-5).  Built from
    /// the `tkfdp` sub-object of x5_json.  `None` ⇒ no TkfDp factor ⇒ byte-identical.  Mutually exclusive with
    /// the other substitution owners.
    pub(crate) tkfdp: Option<TkfDpResident>,
    /// RASER per-site ν (`--sample-raser-persite`): the per-COLUMN ν-grid mixture OWNER (twin of
    /// codon-site-ω); the compound ν-grid is static (ν/α fixed), only reassignGibbs(112) + weightGibbs(113)
    /// run.  FIXED-alignment ⇒ align/topology guarded off; the m rate classes live INSIDE the compound ⇒
    /// a folded +Γ sub-mixture is refused.  Mutually exclusive with the other substitution owners; drives
    /// the m·A leaf-broadcast obs_table.  `None` ⇒ pre-RASER-per-site (byte-identical).
    pub(crate) site_nu: Option<SiteNuResident>,
    /// §I1 runner R2 — thinning interval (TS `config.thinning ?? 1`, iterations) + burn-in (TS
    /// `config.burnIn ?? 0`, iterations).  Read by the `engine_move_chain` recording loop to emit the
    /// thinned LL/prior series + burn_in_records.  (1, 0) ⇒ thinned == per-iter ⇒ byte-identical.
    pub(crate) thinning: usize,
    pub(crate) burn_in_iters: usize,
    /// §I1 R3 — record a sampled-History snapshot at each thinned post-burn-in iter (false ⇒ none ⇒ byte-identical).
    pub(crate) record_sampled: bool,
    /// W5-18 — record the LUMPED STATE KEY after the initial state and every ACCEPTED move.
    /// Default false ⇒ byte-identical; see `NativeRunConfig::record_state_keys` for the cost and
    /// the fixture obligation the leaf ORDER carries.
    pub(crate) record_state_keys: bool,
    /// W5-57 (port-debt H-9) — arm the proposal recorder.  Default false ⇒ byte-identical; see
    /// `NativeRunConfig::record_proposals`.
    pub(crate) record_proposals: bool,
    /// §I1 R4 — record per-iteration move-type + accept flag (TS `recordPerIter`; false ⇒ arrays empty).
    pub(crate) record_per_iter: bool,
    /// §I1 R5a-2 — the hands-free `--target-ess` loop-stop config.  `target_ess = None` ⇒ no stop ⇒
    /// byte-identical (full N iterations); R5a-2 handles `ess_metric == "logL"`, R5b the structure metrics.
    pub(crate) target_ess: Option<f64>,
    pub(crate) ess_metric: String,
    pub(crate) ess_check_interval: usize,
    pub(crate) ess_min_samples: usize,
    /// §I1 R5b — TS `alsoComputeAlignment` (= `!!onDiagnostic`): force essAlignment into the snapshot.
    pub(crate) ess_also_compute_alignment: bool,
    /// IUPAC / gaps-as-missing observation table (CSR): expands a leaf observed symbol to the SET of
    /// augmented states it lights up in the Felsenstein peel.  EMPTY (`ObsTable::default()`) ⇒ the
    /// exact-symbol broadcast (single-state per class) ⇒ byte-identical to the pre-IUPAC engine.  Passed
    /// (immutably) into every move's proposal/likelihood peel via `run_move`.
    pub(crate) obs_table: ObsTable,
    /// CO-2 (RASER): the BASE-alphabet observation table — the INPUT obs_table BEFORE a RASER/site_nu chain
    /// replaces `obs_table` with the m·A compound leaf-broadcast CSR.  The align PROPOSAL peels over the base
    /// generator (scorer_q, base-A) ⇒ it MUST use this base-A table, not the m·A `obs_table` (passing the m·A
    /// CSR to an A-sized proposal profile `light_up` writes OOB {k·A+x} — the leaf-broadcast landmine).  For
    /// every non-RASER/site_nu chain scorer_table == obs_table ⇒ byte-identical.
    pub(crate) scorer_table: ObsTable,
    /// Mode-2 (dated time-tree) state: node ages + per-edge clock rates + root + the coalescent/
    /// strict-clock config + the dated-move weights. `Some` ⇒ `history.branch_length` is DERIVED
    /// from it (`derive_branch_lengths_into`) and the dated term-ops (nodeHeightSlide/timesScaling/
    /// rootHeightSlide/upDown/neGibbs) run; `None` ⇒ Mode-1 (byte-identical to the pre-Mode-2 engine).
    pub(crate) mode2: Option<Mode2State>,
    /// MixDom (`--sample-mixdom`): the generalised Phylo-HMM that OWNS both likelihood factors via the
    /// `withIndelOrdering` seam.  `Some` ⇒ `cur_ll` carries `mixdom_forward_logz_ordered(H, ψ)` (NOT base
    /// TKF92), the resident `q`/`pi`/`lambda`/`mu`/`r` are the DECOUPLED base that shapes the realign +
    /// ψ PROPOSALS, the align moves apply the ordering reconcile + the telescoped target, and the
    /// `resampleOrdering` term-op (axis 88) resamples ψ.  FIXED-TOPOLOGY v1 (align + branch-length moves);
    /// topology refused in `new`.  `None` ⇒ pre-MixDom (byte-identical).
    pub(crate) mixdom_term: Option<MixDomResident>,
    /// §A5 Lemey discrete-trait phylogeography CTMC (`traitCTMCTerm`): an ADDITIVE likelihood factor on a
    /// discrete trait column (reversible Λ=δ·S·π) + its Dir/Dir/Gamma[/BSSVS] param prior + 3-4 term-ops.
    /// `None` ⇒ no trait factor ⇒ byte-identical.  (Populated from a `trait_json` wasm arg — wired by the
    /// build-gate loop; the data-factor threading through `engine_likelihood` is in place.)
    pub(crate) trait_model: Option<TraitModel>,
    /// CO-3 summed-out-MSA (`--summed-out-msa`, `ts/ancestral-target.ts withAncestralSeqs`): OWNS both
    /// likelihood factors — `cur_ll` carries `ell(h, anc)` (the summed-out sequence target), the resident
    /// `anc` is the ancestral-sequence slot, co-sampled by the op-108 MH `resampleAncestral` variant + the
    /// realign reconcile fold.  `None` ⇒ byte-identical (populated from `summed_out_json`).
    pub(crate) summed_out: Option<SummedOutResident>,
    /// CO-4 Tier B: burn-in adaptation state for the GUARDED scalar log-slides (goldman-yang ω/κ, raser ν/α,
    /// mutsel, mutsel-sites, + the Mode-2 tree-prior slides).  Keyed by the term-op `axis` code.
    /// `guarded_log_sigma[code]` = the Robbins-Monro-adapted `logσ` (lazy-init `log(initialSigma)` at the
    /// first propose; propose reads `exp(logσ)`); `guarded_window[code]` = (proposed, accepted) since the last
    /// boundary.  At burnIn=0 these never adapt (gated `iter < burn_in`) ⇒ `logσ` stays `log(initialSigma)` ⇒
    /// `exp(logσ)` == the pre-CO-4 `initialSigma.dln().dexp()` propose ⇒ byte-identical.  TS: each guarded
    /// `LogSlideOperator` owns its logSigma (`logSigma += (1/√(iter+1))·(acc−0.44)`, target 0.44, no clamp).
    pub(crate) guarded_log_sigma: FxHashMap<usize, f64>,
    pub(crate) guarded_window: FxHashMap<usize, (u32, u32)>,
}

/// CO-4 Tier B propose helper: the GUARDED scalar log-slide's current σ = `exp(logσ)`, with `logσ` lazy-init
/// to `log(initialSigma)` on first use (byte-identical to the pre-CO-4 `initialSigma.dln().dexp()` at burnIn=0).
/// Keyed by the term-op `axis` code so each slide-operator adapts its OWN logσ (TS builds one op per slide).
#[inline]
pub(crate) fn guarded_slide_sigma(map: &mut FxHashMap<usize, f64>, axis: usize, initial_sigma: f64) -> f64 {
    map.entry(axis).or_insert_with(|| initial_sigma.dln()).dexp()
}

/// CO-4 Tier B — the GUARDED scalar log-slide move codes whose σ adapts ONLY during burn-in (TS
/// `LogSlideOperator.adapt` guards `if(!isBurnIn) return`).  The window-accumulation (`step`) and the
/// burn-in-gated adapt loop drive exactly these codes; a code enters the set only once its propose site
/// reads `guarded_slide_sigma(...)` (so the set == what is actually wired + gated).  Substitution:
/// goldman-yang ω(16)/κ(17), raser ν(59)/α(60), mutsel fitness(63)/κ(64), mutsel-sites fitness(77).
/// Mode-2 tree-prior scalar slides (all guarded 0.44 log/logit/additive slides — `if(!isBurnIn) return`):
/// growth growthRate(28)/N0(29)/K(30); birth-death div(31)/turnover(32)/[fbd-serial](33); bdsky Re(35)/
/// δ(36)/s(37); bdsir R0(38)/δ(39)/s(40)/N(41); phydyn R0(42)/γ(43)/origin(44)/N(45); epiinf (46/47/48);
/// bdmm Re(49)/δ(50)/s(51).  (bdmm mig(52)=unguarded PositiveVectorSlide [adapts always]; bdmm
/// originFreq(53)=Dirichlet conc [target 0.30, its own arm, NOT this generic 0.44 loop].)
/// Substitution branch models (also guarded 0.44 log-slides): branch-ω per-class ClassOmegaSlide
/// (67+c, c=0..C−1 — 67..=71 covers C≤5); branch-site-ω ω0(73)/ω2(74).  (branch-site weightGibbs(72)
/// is a Dirichlet Gibbs ⇒ NOT a guarded slide.)
pub(crate) const GUARDED_SLIDE_CODES: &[usize] = &[
    16, 17, 59, 60, 63, 64, 77,
    28, 29, 30, 31, 32, 33, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51,
    67, 68, 69, 70, 71, 73, 74,
];

/// ⛔⛔ THE ONE DECLARATION OF WHICH RESIDENTS CONTRIBUTE TRACE COLUMNS, AND IN WHAT ORDER.
///
/// ✔ MEASURED 2026-12-17: before this, the list lived as a hand-written array of
/// `s.<field>.as_ref().map(|r| r.trace_entries())` lines inside `run.rs`'s writer, and deleting one
/// entry left ALL SEVEN slot-census tests green — a resident could be added to `EngineState` and
/// silently never traced.  The file's own comment records that this already happened once
/// (*"`--gtr`'s parameters went untraced until a later increment noticed"*).
///
/// ⚠ THE ORDER IS OBSERVABLE OUTPUT — it is the trace's column order — so this list is not merely a
/// set.  It reproduces the hand-written array's order exactly; reordering it re-baselines every
/// trace file.
///
/// ⛔ `indel.*`, `rates.*` and `bl.*` are NOT here: they are not residents (they read
/// `EngineState`'s own scalars and its branch-length map), and half-declaring them would be a worse
/// lie than leaving them visible at the writer.
macro_rules! declare_trace_residents {
    ($( $field:ident ),* $(,)?) => {
        /// The field names, for the census that compares this list to `EngineState`'s own fields.
        pub(crate) const TRACE_RESIDENT_FIELDS: &[&str] = &[ $( stringify!($field) ),* ];
        impl EngineState {
            /// Each resident's trace entries, in declaration order.  ★ DERIVED: a resident added to
            /// the list above is traced automatically, and one that is NOT in the list fails the
            /// census rather than going quietly untraced.
            pub(crate) fn trace_resident_entries(&self) -> Vec<Vec<(String, f64)>> {
                use crate::engine::slots::SampledSlots;
                let mut out = Vec::new();
                $( if let Some(r) = self.$field.as_ref() { out.push(r.trace_entries()); } )*
                out
            }
        }
    };
}

declare_trace_residents!(
    gy94, raser, gtr, mixdom_term, mode2, tkfdp, partition, cmixture, mutsel, branch_omega, cat,
);

/// ⛔⛔ **The ONE declaration of which residents a CHECKPOINT carries**, the sibling of
/// `declare_trace_residents!` — and the two populations are genuinely DIFFERENT, in both
/// directions, which is why one list could not serve both.
///
/// ✔ MEASURED 2026-12-17 over `EngineState`'s own fields: **16 residents carry a `sampled`
/// group; only 10 of them contribute trace entries.**  Six have sampler state and emit NO trace
/// column at all (`site_omega`, `branch_site_omega`, `mutsel_sites`, `site_nu`, `trait_model`,
/// `summed_out`), and `mode2` traces while having no `sampled` group to carry.
///
/// ⇒ *"contributes a trace column"* and *"has state a resume must restore"* are different
/// questions, and a resident missing from THIS list silently RESETS on resume — the defect class
/// the five `captured_in_snapshot: false` refusals exist to avoid.
macro_rules! declare_checkpoint_residents {
    ($( $field:ident ),* $(,)?) => {
        pub(crate) const CHECKPOINT_RESIDENT_FIELDS: &[&str] = &[ $( stringify!($field) ),* ];
        impl EngineState {
            /// Capture every resident's `sampled` + `adapt`, keyed by its `EngineState` field name.
            pub(crate) fn checkpoint_residents(
                &self,
            ) -> Result<std::collections::BTreeMap<String, crate::engine::checkpoint::ResidentCheckpoint>, serde_json::Error> {
                use crate::engine::checkpoint::ResidentState;
                let mut out = std::collections::BTreeMap::new();
                $( if let Some(r) = self.$field.as_ref() {
                    out.insert(stringify!($field).to_string(), r.checkpoint_state()?);
                } )*
                Ok(out)
            }
            /// ★★ **THE GENERIC SLOT CHANNEL — capture every resident's SAMPLED state by its
            /// reference slot NAME**, as one `{slotName: {kind, value}}` payload.
            ///
            /// ⛔ This is the half `serialize_extra` exists for, and the half the 13 bespoke
            /// `Snapshot` fields are being retired onto.  Each resident contributes
            /// `sampled_slots()`; a NEW plugin that declares a slot is carried with no edit here,
            /// which is clause 4's acceptance test.
            ///
            /// ⚠ **SAMPLED ONLY.**  ✔ MEASURED: 12 of these 16 residents also carry an `adapt`
            /// group, and the reference carries adaptation through a SEPARATE channel keyed on
            /// `${termName}.${op.name}` — an operator-name vocabulary this port does not yet have.
            /// So the bespoke fields keep the adaptation carry until that vocabulary exists, and
            /// this is a NAMED residue rather than an oversight.
            pub(crate) fn capture_sampled_slots(&self) -> crate::engine::slots::SlotList {
                use crate::engine::slots::SampledSlots;
                let mut out: crate::engine::slots::SlotList = Vec::new();
                $( if let Some(r) = self.$field.as_ref() { out.extend(r.sampled_slots()); } )*
                out.sort_by(|a, b| a.0.cmp(&b.0));
                out
            }

            /// Route a slot payload back to the residents that OWN its names.
            ///
            /// ⛔ **A SLOT NO RESIDENT CLAIMS IS A HARD ERROR, never a skip** — it means the
            /// checkpoint was written by a different composition, and dropping it silently is
            /// exactly the reset-on-resume defect the checkpoint declaration exists to prevent.
            /// ⛔ And a resident present in THIS chain whose slots the payload does not carry is
            /// equally an error, for the mirror reason.
            pub(crate) fn restore_sampled_slots(
                &mut self, slots: &crate::engine::slots::SlotList,
            ) -> Result<(), String> {
                use crate::engine::slots::SampledSlots;
                let mut claimed = 0usize;
                $( if let Some(r) = self.$field.as_mut() {
                    let names = r.slot_names();
                    let mine: crate::engine::slots::SlotList = slots
                        .iter()
                        .filter(|(n, _)| names.iter().any(|m| m == n))
                        .cloned()
                        .collect();
                    if mine.len() != names.len() {
                        let missing: Vec<&String> = names
                            .iter()
                            .filter(|n| !mine.iter().any(|(m, _)| m == *n))
                            .collect();
                        return Err(format!(
                            "resume: resident '{}' declares {} slot(s) and the payload carries {} — \
                             missing {missing:?}.  The checkpoint was written by a different \
                             composition than this run.",
                            stringify!($field), names.len(), mine.len()
                        ));
                    }
                    claimed += mine.len();
                    r.restore_slots(&mine).map_err(|e| format!(
                        "resume: resident '{}': {e}", stringify!($field)))?;
                } )*
                if claimed != slots.len() {
                    let owned: std::collections::BTreeSet<String> = {
                        let mut o = std::collections::BTreeSet::new();
                        $( if let Some(r) = self.$field.as_ref() {
                            for n in r.slot_names() { o.insert(n); } } )*
                        o
                    };
                    let orphan: Vec<&String> =
                        slots.iter().map(|(n, _)| n).filter(|n| !owned.contains(*n)).collect();
                    return Err(format!(
                        "resume: the checkpoint carries slot(s) {orphan:?} that NO resident in this \
                         run owns — the composition differs from the one that wrote it"
                    ));
                }
                Ok(())
            }

            /// Restore every resident present in BOTH the checkpoint and this chain.
            ///
            /// ⛔ A key the checkpoint carries for a resident this chain does NOT have is a hard
            /// error, not a skip: it means the resume is being applied to a different composition
            /// than the one that wrote it, and silently dropping that state is exactly the
            /// reset-on-resume defect this list exists to prevent.
            pub(crate) fn restore_checkpoint_residents(
                &mut self,
                m: &std::collections::BTreeMap<String, crate::engine::checkpoint::ResidentCheckpoint>,
            ) -> Result<(), String> {
                use crate::engine::checkpoint::ResidentState;
                let mut seen = 0usize;
                $( if let Some(c) = m.get(stringify!($field)) {
                    match self.$field.as_mut() {
                        Some(r) => { r.restore_checkpoint_state(c).map_err(|e| format!(
                            "resume: resident '{}' state does not fit this build: {e}", stringify!($field)))?; seen += 1; }
                        None => return Err(format!(
                            "resume: the checkpoint carries '{}' state but this run has no such resident —                              the composition differs from the one that wrote it", stringify!($field))),
                    }
                } )*
                if seen != m.len() {
                    let known: std::collections::BTreeSet<&str> = CHECKPOINT_RESIDENT_FIELDS.iter().copied().collect();
                    let unknown: Vec<&String> = m.keys().filter(|k| !known.contains(k.as_str())).collect();
                    return Err(format!("resume: the checkpoint carries unknown resident key(s) {unknown:?}"));
                }
                Ok(())
            }
        }
    };
}

declare_checkpoint_residents!(
    gtr,
    gy94,
    raser,
    mutsel,
    site_omega,
    branch_omega,
    branch_site_omega,
    mutsel_sites,
    cat,
    partition,
    cmixture,
    tkfdp,
    site_nu,
    mixdom_term,
    trait_model,
    summed_out,
);


impl EngineState {
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        d: &HistoryData, q_row_major: &[f64], pi: &[f64], lambda: f64, mu: f64, r: f64,
        seed: u32, log_scale_bound: f64, w_tree_scale: f64, w_branch_slide: f64,
        bl_prior_rate: Option<f64>, indel: Option<IndelMoveCfg>, w_align_branch: f64, w_align_node: f64,
        w_align_subtree: f64, subtree_expansion_prob: f64, w_prune_graft: f64,
        max_internal_seq_len_ratio: f64, max_seq_length: f64, max_branch_length: f64,
        w_reattach_mtm: f64, reattach_k: usize, pendant_sigma: f64, attach_likelihood: Option<f64>,
        w_nni: f64, w_nnia: f64, realign_only_when_necessary: bool, band_width: f64,
        minimal_realign_envelope: bool, minimal_env_flank_erode: usize, local_envelope: bool, adapt_json: &str, x5_json: &str, trait_json: &str, sub: SubModel,
        gtr: Option<GtrModel>, gy94: Option<Gy94Model>, obs_table: ObsTable, mode2: Option<Mode2State>,
        indel_off: bool,
        mixfrag: Option<crate::models::mixfrag::MixFragMixture>,
        mixfrag_sample: Option<MixFragSampleCfg>,
        raser: Option<RaserModel>,
        mutsel: Option<MutSelModel>,
        site_omega: Option<SiteOmegaResident>,
        branch_omega: Option<BranchOmegaResident>,
        branch_site_omega: Option<BranchSiteOmegaResident>,
        mutsel_sites: Option<MutSelSitesResident>,
        cat: Option<CatResident>,
        partition: Option<PartitionResident>,
        cmixture: Option<CMixtureResident>,
        mut mixdom_term: Option<MixDomResident>,
        site_nu: Option<SiteNuResident>,
    ) -> Self {
        // §X5: SPRA / slideNode / slideNodeAlign / sliceBranch config (empty JSON ⇒ all 0 / defaults).
        let mut x5 = parse_x5(x5_json);
        // C2a: stamp this rung's two-axis temperatures onto the SubModel's mix (the carrier threaded to every
        // move's proposal + the Felsenstein logSub) so `sub.mix.t_sub`/`t_indel` reach all substitution sites;
        // the alpha/pInv slides preserve them via `..sub_snap.mix` struct-update.  1.0/1.0 ⇒ byte-identical.
        let mut sub = sub;
        // ★ F4.4 β folds into the substitution temperature HERE, the one place `mix.t_sub` is set.
        //   `T_sub = T_axis / β` ⇒ `invT_sub = β/T_axis`, so β scales the SUBSTITUTION likelihood
        //   only, inside `engine_likelihood`, for EVERY move (owner decision, 2026-12-16 — it used
        //   to be a multiplier on the TOTAL at three accept sites, which tempered indel too and
        //   reached only treeScale/branchSlide/term-ops).  β=0 ⇒ ∞, reconstructed here rather than
        //   carried, because JSON has no non-finite f64 (`run.rs` sends β itself).
        //   ⚠ β=1 leaves this at the axis value ⇒ byte-identical for every non-stepping-stone run.
        sub.mix.t_sub = if x5.beta_power == 1.0 {
            x5.temperature_sub
        } else if x5.beta_power == 0.0 {
            f64::INFINITY
        } else {
            x5.temperature_sub / x5.beta_power
        };
        sub.mix.t_indel = x5.temperature_indel;
        let tkfdp = x5.tkfdp.take().and_then(build_tkfdp_resident); // §A1 Inc 2: cap-2 TkfDp resident from x5_json
        // CO-3 summed-out-MSA resident from the x5 channel (model selector only; anc seeded below).  `None` ⇒
        // byte-identical.  Carried via x5 (not a positional arg) to avoid breaking every engine_move_chain call.
        let mut summed_out = x5.summed_out_model.map(|m| SummedOutResident {
                                                             sampled: SummedOutSampled { anc: FxHashMap::default() },
                                                             cfg: SummedOutCfg { model: m, seq_q: Vec::new(), seq_pi: Vec::new() },
                                                         });
        // §X5b scope: sliceBranch's peel (make_peeled_log_sub) is SINGLE-CLASS + FOLDED-generator v1.  It
        // peels the RESIDENT `q` + scores the resident `indel_factor` in `g̃`; that is bit-identical to TS's
        // `makePeeledLogSub(params.sub)` + `computeLogIndel` ONLY when the model is FOLDED (base / GTR / +Γ
        // fold into `params.sub` ⇒ engine `q` == TS `params.sub`).  A factor-OVERRIDE owner keeps `params.sub`
        // = the BASE (GY94/MutSel/RASER substitution) and `computeLogIndel` = base TKF92 (MixFrag indel
        // override), while the engine folds them into `q`/`indel_factor` — so TS's peel/indel would use the
        // base and the engine the override ⇒ a SILENT branch-length divergence (adversarial-review §X5b
        // Findings 1-2).  A rate MIXTURE (+Γ/+I, non-trivial `sub.mix`) additionally needs the block-confined
        // per-length combine (Finding 3).  Refuse ALL of these LOUDLY (deferred-by-name) rather than run the
        // single-class folded peel and diverge; matches the RASER/MutSel align-move refusals (same seam).
        // ── Cluster B: the DECLARATIVE substitution-owner capability check (`engine/move_classes.rs`).
        // `OWNER_CAPS` is PURE DATA — one row per owner declaring which align/topology moves it permits,
        // whether it needs a trivial `sub.mix`, whether it owns the indel factor, whether it supports
        // Mode-2, and whether sliceBranch's folded peel is valid under it — and `check_owner_caps` is a
        // pure fn keyed by the row's tag.  This replaces ~48 hand-rolled asserts (twelve near-verbatim
        // align/topology conjunctions, twelve copies of the `m2_dated_topo` derivation, thirteen
        // `sub.mix.is_trivial()` copies, the 13-conjunct sliceBranch chain and the `[bool;13]` census).
        // Every refusal MESSAGE is carried verbatim in the table, so the stderr-pinning refusal tests are
        // unaffected, and the table's migration test pins each row against the predicate it replaced.
        let owner_pres = OwnerPresence {
            site_nu: site_nu.is_some(),
            branch_site_omega_moving: branch_site_omega.as_ref().map(|bs| bs.cfg.moving),
            branch_omega: branch_omega.is_some(),
            site_omega: site_omega.is_some(),
            raser: raser.is_some(),
            mutsel: mutsel.is_some(),
            mutsel_sites: mutsel_sites.is_some(),
            cat: cat.is_some(),
            partition: partition.is_some(),
            cmixture: cmixture.is_some(),
            tkfdp: tkfdp.is_some(),
            mixdom: mixdom_term.is_some(),
            summed_out: summed_out.is_some(),
            gy94: gy94.is_some(),
        };
        // §X5b scope: sliceBranch's peel (make_peeled_log_sub) is SINGLE-CLASS + FOLDED-generator v1.  It
        // peels the RESIDENT `q` + scores the resident `indel_factor` in `g̃`; that is bit-identical to TS's
        // `makePeeledLogSub(params.sub)` + `computeLogIndel` ONLY when the model is FOLDED (base / GTR / +Γ
        // fold into `params.sub` ⇒ engine `q` == TS `params.sub`).  A factor-OVERRIDE owner keeps `params.sub`
        // = the BASE (GY94/MutSel/RASER substitution) and `computeLogIndel` = base TKF92 (MixFrag indel
        // override), while the engine folds them into `q`/`indel_factor` — so TS's peel/indel would use the
        // base and the engine the override ⇒ a SILENT branch-length divergence (adversarial-review §X5b
        // Findings 1-2).  A rate MIXTURE (+Γ/+I, non-trivial `sub.mix`) additionally needs the block-confined
        // per-length combine (Finding 3).  Refuse ALL of these LOUDLY (deferred-by-name) rather than run the
        // single-class folded peel and diverge; matches the RASER/MutSel align-move refusals (same seam).
        // The per-column / cluster / MixDom owners carry `allows_slice_branch: false` in the table (TS zeros
        // sliceBranch for all of them via FIXED_ALIGNMENT_DISABLED_MOVES).  `tkfdp` used to be checked
        // INLINE here because it had no capability row; B2-d gave it one (`allows_slice_branch: false`), so
        // the inline `tkfdp.is_none()` conjunct is now redundant and has been dropped — ONE source for the
        // owner half of this guard.  `mixfrag` stays inline: it is an INDEL-factor override, not a
        // substitution owner, so it has no `OWNER_CAPS` row to carry the flag.  `summed-out` is in the table
        // too as of B2-e (it was `true`, a measured mis-score — see `move_classes.rs`).
        assert!(
            x5.w_slice_branch == 0.0
                || (sub.mix.is_trivial()
                    && mixfrag.is_none()
                    && OWNER_CAPS.iter().all(|c| c.allows_slice_branch || !owner_active(c.tag, &owner_pres))),
            "engine: sliceBranch is SINGLE-CLASS + FOLDED-generator v1 — refused under a rate-mixture (+Γ/+I) \
             OR a factor-override owner (GY94/MutSel/RASER substitution, MixFrag indel, or any per-column/cluster/\
             MixDom override: site-ω / branch-ω / branch-site-ω / MutSel-sites / CAT / partition / C-mixture / \
             TKF-DP / MixDom / summed-out-MSA / RASER-per-site), whose TS peel/indel \
             uses the BASE params.sub / base TKF92 while the engine folds them into q/indel_factor (would \
             diverge). Deferred-by-name (§X5b); GTR/base/codon-base are folded ⇒ supported. Use \
             treeScale/branchSlide for branch-length moves under those models."
        );
        // Mutual exclusion of the substitution-generator owners (the former `[bool;13]` census): the table's
        // `owns_substitution` rows + `gtr` (which declares no move restrictions, so it has no row).
        let n_sub_owners = OWNER_CAPS.iter().filter(|c| c.owns_substitution && owner_active(c.tag, &owner_pres)).count()
            + usize::from(gtr.is_some());
        assert!(n_sub_owners <= 1, "engine: gtr / gy94 / raser / mutsel / site_omega / branch_omega / branch_site_omega / mutsel_sites / cat / partition / cmixture / mixdom / site_nu are mutually exclusive (all own the substitution generator)");
        // The configured move weights, as plain data for `check_owner_caps`.  `dated_topo` is the single
        // `m2_dated_topo` derivation (was copied verbatim into twelve guard blocks).
        let mw = MoveWeights {
            align_branch: w_align_branch,
            align_node: w_align_node,
            align_subtree: w_align_subtree,
            prune_graft: w_prune_graft,
            prune_graft_align: x5.w_prune_graft_align,
            slide_node: x5.w_slide_node,
            slide_node_align: x5.w_slide_node_align,
            reattach_mtm: w_reattach_mtm,
            nni: w_nni,
            nnia: w_nnia,
            batch_reattach: x5.w_batch_reattach,
            dated_topo: mode2.as_ref().map_or(false, |m| m.w_time_valid_slide > 0.0 || m.w_time_valid_slide_mtm > 0.0),
        };
        // A §A5 trait-CTMC factor is requested iff `trait_json` is a non-empty payload (`parse_trait`
        // below returns `None` for exactly "").  Probed BEFORE the census so the owner rows can refuse
        // the composition by name; see `OwnerCaps::composes_with_trait`.
        let trait_json_present = !trait_json.is_empty();
        // ★ 2026-10-28 sweep, Pattern 5 — the owner × rate-mixture guard must key off the STRUCTURE
        // flags, NOT off the current numeric value.  `MixtureCfg::is_trivial()` is
        // `p_inv <= 0 && gamma_k <= 1`, but `--invariable` SEEDS `p_inv = 0` (the real value is drawn
        // later by `sample_initial_pinv`), so "a +I mixture was requested" and "the mixture is
        // numerically trivial right now" DISAGREE in exactly the construction window this assert runs in.
        // Consequence, MEASURED: `--sample-raser-persite --invariable` sailed past this guard
        // (`is_trivial()` was true) and then PANICKED (exit 101) in the `(q, pi, table)` coherence assert
        // once `sample_initial_pinv` made the mixture real against the owner's m·A compound table — while
        // the `--gamma 4` sibling (`gamma_k > 1` ⇒ not trivial) was caught here.  `SubMoveCfg`'s
        // `has_invariable`/`has_gamma` ARE the structure flags (`run.rs` builds them from the CLI), and
        // `SubModel::none()` carries `moves: None`, so this predicate is exactly "a rate mixture was
        // configured".  Faithful: TS refuses an override owner × +Γ/+I outright (Cluster H's derived
        // `conflictsWith: ['gamma-rate-mixture','invariable-sites']`).
        let mix_structurally_present =
            !sub.mix.is_trivial() || sub.moves.map_or(false, |m| m.has_invariable || m.has_gamma);
        // Check every ACTIVE owner, in the table's declaration order (= the order the replaced asserts ran
        // in).  The order is observable: `summed-out` can be co-active with a substitution owner, so a
        // doubly-invalid config reports the earlier row's message, exactly as before.  Per row the checks
        // run moves → trivial-mixture → indel-ownership → Mode-2, again matching the replaced blocks.
        // Cluster E: NO row sets `allows_mode2: false` any more — the former MixDom × `--time-tree` and
        // summed-out × `--time-tree` blanket refusals were deleted (TS explicitly supports
        // `--time-tree --sample-mixdom`, and `log_prior_full` already folds `mixdom_prior` then
        // `mode2_log_prior_onto` in CLI order while the dated movers seed from `param_prior_const`).  Dated
        // TOPOLOGY stays refused per row (`allows_topology.dated: false`) — that is genuinely unwired.
        for caps in OWNER_CAPS.iter() {
            if !owner_active(caps.tag, &owner_pres) {
                continue;
            }
            if let Err(msg) = check_owner_caps(caps, &mw) {
                panic!("{msg}");
            }
            assert!(!caps.needs_trivial_mix || !mix_structurally_present, "{}", caps.mix_msg);
            assert!(!caps.owns_indel || (!indel_off && mixfrag.is_none() && indel.is_none()), "{}", caps.indel_msg);
            assert!(caps.allows_mode2 || mode2.is_none(), "{}", caps.mode2_msg);
            // The §A5 trait factor is additive INSIDE `engine_likelihood`; the two both-factor owners
            // carry their own target instead, so a trait chain there would silently lose the trait term
            // from `cur_ll` (and have the trait term-ops clobber the owner target with a base-TKF92
            // value).  Refused BY NAME from the row rather than left to run — see
            // `OwnerCaps::composes_with_trait`.
            assert!(caps.composes_with_trait || !trait_json_present, "{}", caps.trait_msg);
        }
        let mut history = History::from_data(d);
        // Mode-2 (dated): branch lengths are DERIVED from node ages × clock rates (the source of
        // truth), overwriting the (redundant) input branch_length so cur_ll + every move score the
        // derived lengths.  Mode-1 (mode2 = None) leaves the input branch_length untouched.
        if let Some(m2) = &mode2 {
            derive_branch_lengths_into(&m2.node_times, &m2.clock_rates, &history.tree, m2.root, &mut history.branch_length);
        }
        // ★ B3 step 1 — DERIVE the obs-table at the canonical block count (`MixtureCfg::peel_blocks`, the
        // ONE provenance of C; see its doc).  A no-op for every family but `ObsSource::Iupac`, and a no-op
        // there too once the table already addresses `peel_blocks()` blocks — so the only value this can
        // move is a `+I` chain's pre-`sampleInitial` `cur_ll`, which `sample_initial_pinv` / the
        // `resume_sub_mix` restore unconditionally replace.  Done BEFORE `scorer_table` is captured so BOTH
        // roles get the same (mixture-folded) expansion the structure-flag expression used to hand them —
        // the proposal peel also folds `mix` (e.g. `candidate_logits_for_host(…, scorer_q, scorer_pi, mix, …)`
        // peels at `peel_blocks·A` over the BASE q), so a C=1 proposal table would be the wrong width.
        let obs_table = obs_table
            .rederive_blocks(canonical_peel_blocks(cmixture.as_ref(), tkfdp.is_some(), &sub.mix))
            .unwrap_or(obs_table);
        // CO-2: capture the BASE-A table for the align PROPOSAL peel BEFORE the m·A shadowing below
        // (scorer_table == obs_table for every non-RASER/site_nu chain ⇒ byte-neutral).
        let scorer_table = obs_table.clone();
        // A RASER chain replaces the observation table with the m·A leaf-broadcast CSR (residue x lights
        // {k·A+x}) so the LIKELIHOOD peel runs over the compound alphabet; non-RASER keeps the input table.
        // (`ObsTable::compound` records `aug = m·a` + `ObsSource::Compound`, so the m·A table can no longer
        // be mistaken for a base-A one at a peel-params build.)
        let obs_table = if let Some(rs) = &raser {
            ObsTable::compound(rs.cfg.m, rs.cfg.base_pi.len())
        } else if let Some(rs) = &site_nu {
            // RASER per-site ν peels over the SAME m·A compound alphabet ⇒ the SAME m·A leaf-broadcast CSR.
            ObsTable::compound(rs.cfg.m, rs.cfg.a)
        } else {
            obs_table
        };
        // A GTR/GY94/RASER chain OWNS the substitution model: the resident q/pi are DERIVED from the
        // initial params (the fixed input q/pi are ignored), rebuilt on every accepted param move.  GTR
        // rebuilds both q and pi (freq sampled); GY94 rebuilds only q (pi = normalized codon_freqs, fixed);
        // RASER's `q` is the m·A COMPOUND (rebuilt on ν/α slide) and `pi` = the ν/α-INDEPENDENT compound
        // stationary (fixed).
        let (q_res, pi_res): (Vec<f64>, Vec<f64>) = if let Some(rs) = &raser {
            rs.compound()
        } else if let Some(ms) = &mutsel {
            ms.build_q(&ms.sampled.fitness, ms.sampled.kappa)
        } else {
            match (&gtr, &gy94) {
                (Some(gm), _) => (crate::kernels::block_gibbs::build_gtr_q(&gm.sampled.exch, &gm.sampled.freq, gm.cfg.normalize), gm.sampled.freq.clone()),
                (_, Some(gy)) => crate::models::codon::build_gy94_rate_matrix(gy.sampled.omega, gy.sampled.kappa, &gy.cfg.codon_freqs, gy.cfg.normalize)
                    .expect("engine: initial GY94 codon matrix build"),
                (None, None) => (q_row_major.to_vec(), pi.to_vec()),
            }
        };
        // rng created HERE (not in the struct literal): a MixDom chain seeds its ψ auxiliary at
        // construction (consuming chain rng), matching TS runMCMC's `sampleInitial` so the engine stays in
        // rng-lockstep for the move loop.  For a non-MixDom chain rng is NOT consumed before `Self` ⇒
        // byte-identical to the prior `rng: MersenneTwister::new(seed)`.
        let mut rng = MersenneTwister::new(seed);
        // MixDom ψ seed — a whole-tree SamplePaths over `d.edges` ARRAY order (= TS `history.tree` Set
        // order, which `serializeHistory` emits + TS `sampleOrdering` iterates).  The per-branch traceback
        // consumes a VARIABLE number of draws, so the branch ORDER — not just the final stream position —
        // must match TS, else the sampled ψ values diverge.  Stored CANONICAL (lo→hi), like TS BranchPaths.
        if let Some(md) = &mut mixdom_term {
            let root = canonical_root(&history.tree);
            let dir = directed_topology(&history.tree, root);
            let order: Vec<BranchKey> = d.edges.iter().map(|e| make_branch_key(e[0], e[1])).collect();
            let (drawn, _lp) = sample_paths(&mut || rng.random(), &order, root, &history, lambda, mu, r, sub.mix.t_indel);
            let mut psi: FxHashMap<BranchKey, Vec<u8>> = FxHashMap::default();
            for (bk, ad) in drawn {
                let (lo, hi) = parse_branch(bk);
                psi.insert(bk, orient_psi_path(&ad, lo, anc(lo, hi, &dir)));
            }
            md.sampled.psi = psi;
        }
        // CO-3 summed-out anc seed — `sampleInitial` draws the initial ancestral residues (consuming chain
        // rng in the SAME `sample_ancestral_sequences` order op-108 uses), right after the MixDom ψ seed point,
        // so the move loop stays rng-locked.  `cur_ll` (below) carries `ell(h, anc0)`.  obs_table is the base
        // (summed-out refuses RASER/site_nu ⇒ no m·A shadow); q_res/pi_res = base (no sub-owner).
        // ⚠ UNLIKE the +Γ/+I `sample_initial_*` draws (which `run_mcmc_native` skips when
        // `cfg.resume_sub_mix` is present — the TS "skip sampleInitial when the slot is already in
        // resumeExtra" rule), this draw has NO skip-on-resume guard, because there is no
        // `resume_summed_out` restore channel to skip it in favour of.  So a RESUME, or a `--replica` block
        // ≥1, would re-draw the overlay here and consume rng TS does not consume.  Both are REFUSED rather
        // than tolerated: `run_mcmc_native` asserts `!(summed_out && resume_rng_hex)` and the native CLI
        // refuses `--summed-out-msa × {--replica, --checkpoint/--resume}` by name via the
        // `OWNER_CAPS` carry bits (`replica_uncarried_owner` / `resume_uncarried_owner`).
        if let Some(so) = &mut summed_out {
            // ★ W6.A-2: FREEZE the P_seq half's substitution parameters here, at construction, because that
            // is where the reference freezes them — `ts/run-analysis.ts:578` passes
            // `params.sub.getEqmProbs()` into the term's constructor and
            // `ts/summed-out-examples.ts:140` builds the pair HMM from it ONCE.  `q_res`/`pi_res` are the
            // BASE generator (summed-out refuses every substitution OWNER, so there is no owner-derived
            // generator these could be confused with), and they are captured BEFORE the move loop can move
            // them — `--gtr` is the only thing that can, and it moves the resident `q`/`pi`, not these.
            so.cfg.seq_q = q_res.clone();
            so.cfg.seq_pi = pi_res.clone();
            so.sampled.anc = sample_ancestral_sequences(&history, &q_res, &pi_res, &obs_table, &mut rng);
        }
        // cur_ll carries the LIKELIHOOD only (the runner's `currentLL`); the prior is recomputed per move.
        // MixDom ⇒ the ORDERED forward `mixdom_forward_logz_ordered(H, ψ)` (owns both factors).  Else the
        // initial cur_ll uses the resident IndelFactor — MixFrag ⇒ Override, Electric Monk ⇒ ConstantZero
        // (logIndel ≡ 0), else base TKF92 Rates.  Scoped so init_indel's borrow of `mixfrag` ends before
        // `mixfrag` is moved into the struct below.
        // §A5 trait-CTMC resident — None for now (populated from a `trait_json` wasm arg by the build-gate
        // loop); `trait_ref` is threaded into every `engine_likelihood` call (None ⇒ byte-identical).
        let trait_model: Option<TraitModel> = parse_trait(trait_json);
        let trait_ref = trait_model.as_ref();
        let cur_ll = if let Some(so) = &summed_out {
            // CO-3: the both-factors summed-out target `ell(h, anc0)` (overlay anc0 → seqLogLik + logServiceA).
            summed_out_ell(&history, so, &so.sampled.anc, &q_res, &pi_res, lambda, mu, r)
        } else if let Some(md) = &mixdom_term {
            mixdom_forward_logz_ordered(&history, &md.sampled.params, &md.sampled.psi, &md.cfg.leaf_names, &obs_table)
        } else {
            let init_indel = if let Some(mf) = &mixfrag {
                IndelFactor::Override { lambda, mu, mixture: mf, temp_indel: x5.temperature_indel }
            } else if indel_off {
                IndelFactor::ConstantZero
            } else {
                IndelFactor::Rates { lambda, mu, r, temp_indel: x5.temperature_indel }
            };
            let sf = SubOwnerRef {
            site_omega: site_omega.as_ref(), branch_omega: branch_omega.as_ref(),
            branch_site_omega: branch_site_omega.as_ref(), mutsel_sites: mutsel_sites.as_ref(),
            cat: cat.as_ref(), partition: partition.as_ref(), cmixture: cmixture.as_ref(),
            tkfdp: tkfdp.as_ref(), site_nu: site_nu.as_ref(),
        }
        .sub_factor(&q_res, &pi_res, sub.mix);
            engine_likelihood(&history, &sf, &init_indel, &obs_table, trait_ref)
        };
        let caps = CapCfg::from_initial(&history, max_internal_seq_len_ratio, max_seq_length, max_branch_length);
        EngineState {
            // ⚠ UNIFORM here ⇒ the historical single-draw arithmetic, bit-identical.  `run.rs`
            // overwrites it from the config AFTER construction, the way the `resume_*` fields are
            // applied: the initial `cur_ll` does not depend on it, and a direct-engine or wasm
            // caller that never sets it keeps exactly the behaviour it had.
            branch_pick: BranchPick::Uniform,
            base_memo: None, // ★ PARITY: starts cold; filled by the first reattachMtm, cleared by `step()` on accept
            history,
            rng,
            q: q_res,
            pi: pi_res,
            // The attach scorer's base generator = the INPUT params.sub (what TS's
            // makeCarriedCLVScorer(…, config.params) uses); the override/GTR do NOT update it.
            scorer_q: q_row_major.to_vec(),
            scorer_pi: pi.to_vec(),
            final_target: false, // T2.2 --final-target: run_mcmc_native flips this + swaps q/pi after new()
            lambda,
            mu,
            r,
            cur_ll,
            t_sub: x5.temperature_sub,
            t_indel: x5.temperature_indel,
            log_scale_bound,
            w_tree_scale,
            w_branch_slide,
            bl_prior_rate,
            indel,
            w_align_branch,
            w_align_node,
            w_align_subtree,
            subtree_expansion_prob,
            w_prune_graft,
            w_reattach_mtm,
            reattach_k,
            pendant_sigma,
            attach_likelihood,
            w_batch_reattach: x5.w_batch_reattach,
            bmtr_candidates: x5.bmtr_candidates.max(1),
            bmtr_external_carried: x5.bmtr_external != "uniform",
            bmtr_reach: x5.bmtr_reach,
            bmtr_realign: x5.bmtr_realign,
            bmtr_beta: x5.bmtr_beta,
            w_nni,
            w_nnia,
            realign_only_when_necessary,
            band_width,
            minimal_realign_envelope,
            minimal_env_flank_erode,
            // §X5: the four CLI-flag moves (empty x5_json ⇒ all 0 / defaults ⇒ byte-identical).
            w_prune_graft_align: x5.w_prune_graft_align,
            spra_realign_only: x5.spra_realign_only,
            spra_minimal_env: x5.spra_minimal_env,
            w_slide_node: x5.w_slide_node,
            w_slide_node_align: x5.w_slide_node_align,
            slide_reach: x5.slide_reach,
            slide_decay: x5.slide_decay,
            w_slice_branch: x5.w_slice_branch,
            slice_width: x5.slice_width,
            slice_steps: x5.slice_steps,
            w_resample_ancestral: x5.w_resample_ancestral,
            ancestral_resident: None, // filled on the first resampleAncestral redraw (op ignores current value)
            ancestral_onhp: x5.ancestral_onhp, // §A2 INC-4 (default false ⇒ byte-identical)
            thinning: x5.thinning, // §I1 R2 runner recording config (folded into x5_json; default 1/0 ⇒ byte-identical)
            burn_in_iters: x5.burn_in,
            record_sampled: x5.record_sampled, // §I1 R3 (default false ⇒ byte-identical)
            record_state_keys: x5.record_state_keys, // W5-18 (default false ⇒ byte-identical)
            record_proposals: x5.record_proposals, // W5-57 (default false ⇒ byte-identical)
            record_per_iter: x5.record_per_iter, // §I1 R4 (default false ⇒ arrays empty)
            target_ess: x5.target_ess, // §I1 R5a-2 (None ⇒ no stop ⇒ byte-identical)
            ess_metric: x5.ess_metric.clone(),
            ess_check_interval: x5.ess_check_interval,
            ess_min_samples: x5.ess_min_samples,
            ess_also_compute_alignment: x5.ess_also_compute_alignment, // §I1 R5b
            local_envelope,
            // §X4a: the adapt controller, built from the EFFECTIVE weights in mwInitial order (Mode-1 subset).
            adapt: parse_adapt(adapt_json, &[
                (7, w_align_subtree), (5, w_align_branch), (6, w_align_node),
                (8, w_prune_graft), (11, w_nnia), (10, w_nni),
                (0, w_tree_scale), (1, w_branch_slide), (9, w_reattach_mtm),
            ]),
            indel_off,
            mixfrag_sigma: mixfrag_sample.as_ref().map(|c| [c.ext_sigma, c.weight_sigma]).unwrap_or([0.3, 0.3]),
            mixfrag_window: [(0, 0); 2],
            mixfrag_sample,
            mixfrag,
            caps,
            iter: 0,
            indel_sigma: [SIGMA_INDEL; 3],
            indel_window: [(0, 0); 3],
            sub,
            gtr,
            gy94,
            raser,
            mutsel,
            site_omega,
            branch_omega,
            branch_site_omega,
            mutsel_sites,
            cat,
            partition,
            cmixture,
            tkfdp,
            site_nu,
            obs_table,
            scorer_table,
            mode2,
            mixdom_term,
            trait_model,
            summed_out,
            guarded_log_sigma: FxHashMap::default(),
            guarded_window: FxHashMap::default(),
        }
    }

    /// §N7 native-CLI `sampleInitial` — reproduce `gammaIidRateMixture.sampleInitial`'s α draw on the SAME
    /// chain rng, BETWEEN construction and the move loop (TS `runMCMC` walks `term.sampleInitial(rng, …)`
    /// in registration order before iterating).  For a plain `--gamma K` run `gammaIidRateMixture` is the
    /// ONLY prior term and its α is the FIRST (and only) `sampleInitial` draw — rng position 0 → 1 — so the
    /// native runner calls this ONCE immediately after `EngineState::new` (which, for a non-MixDom chain,
    /// consumes no rng before the struct is built ⇒ the α draw lands at position 0, matching TS).  Draws
    /// `α = −ln(max(1e-300, u)) / rate` (TS `sampleAlpha` exp branch, `gamma.ts:255-260`), sets it into the
    /// resident mixture, and re-scores `cur_ll` through the SAME `SubFactor::Folded` + base-TKF92 `Rates`
    /// path `new`'s initial compute (`SubOwnerRef::default().sub_factor(…) == Folded`) + `alphaSlide`'s `new_ll` use — so
    /// the post-seed state is bit-identical to a `new(gamma_alpha = α)` construction.
    ///
    /// Precondition: a FOLDED +Γ chain (no substitution OWNER; no MixFrag / Electric-Monk indel override) —
    /// the engine-parity gates instead pin α via a FULL `resumeExtra` (both `rates.gammaAlpha` AND
    /// `rates.gammaK`, the two-slot schema) so TS skips `sampleInitial` ⇒ this method is NOT on their path ⇒
    /// they stay byte-identical.  (A `lognormal` α prior or additional drawing terms are later N7 slices.)
    pub fn sample_initial_gamma_alpha(&mut self, prior_rate: f64) {
        // `gamma_k >= 1`, NOT `>= 2`.  `--gamma 1` is a configuration the reference supports: TS registers
        // `gammaIidRateMixture` with K=1 (a live `alphaSlide` + an Exp(1) α prior) and then
        // `tkf92ParamsFromState` SHORT-CIRCUITS the fold (`isPureGammaK1` ⇒ return the base dense Q), so the
        // likelihood is the base one — exactly what `MixtureCfg{gamma_k:1, p_inv:0}.is_trivial()` gives here
        // (`peel_blocks() == 1`, `yang_gamma_rates(1, α) == [1.0]` for every α).  So α is drawn, slid and
        // priored at K=1 while the peel stays single-class; the previous `>= 2` form was the engine-side
        // half of the native CLI's `has_gamma = gamma >= 2` silent drop of `--gamma 1`.
        debug_assert!(self.sub.mix.gamma_k >= 1, "sample_initial_gamma_alpha: not a +Γ (gamma_k<1) mixture");
        debug_assert!(self.mixdom_term.is_none() && self.mixfrag.is_none() && !self.indel_off,
            "sample_initial_gamma_alpha: folded +Γ precondition (no MixDom / MixFrag / Electric-Monk indel override)");
        debug_assert!(self.gtr.is_none() && self.gy94.is_none() && self.raser.is_none() && self.mutsel.is_none()
            && self.site_omega.is_none() && self.branch_omega.is_none() && self.branch_site_omega.is_none()
            && self.mutsel_sites.is_none() && self.cat.is_none() && self.partition.is_none()
            && self.cmixture.is_none() && self.tkfdp.is_none() && self.site_nu.is_none(),
            "sample_initial_gamma_alpha: folded +Γ precondition (no substitution owner)");
        let u = self.rng.random().max(1e-300);          // TS: Math.max(1e-300, rng())
        let alpha = -u.dln() / prior_rate;               // TS: -Util.log(u) / prior.rate
        self.sub.mix.gamma_alpha = alpha;
        self.recompute_cur_ll();
    }

    /// §N7 native-CLI `sampleInitial` — reproduce `invariableSitesPrior.sampleInitial`'s p_inv draw
    /// (`p = sampleBeta(a,b) = X/(X+Y)`, `X,Y ~ sampleGammaShape1` Marsaglia-Tsang, `invariable.ts:44-73`)
    /// on the SAME chain rng, between `new` and the move loop.  `sample_gamma_dirichlet` (the CLAMPED
    /// `max(1e-300,rng())` Box-Muller, scale 1) is bit-identical to `sampleGammaShape1` — same `shape<1`
    /// recursion, same squeeze, returns `d·v` — so the X-then-Y draw order + the rng stream match TS.  Under
    /// `--gamma --invariable` (CLI registration gamma(595) BEFORE invariable(600)) the native runner calls
    /// `sample_initial_gamma_alpha` THEN this, so the stream matches TS's registration-order `sampleInitial`
    /// walk; `--invariable` alone calls only this.  Precondition: a FOLDED mixture chain (same as the +Γ draw).
    pub fn sample_initial_pinv(&mut self, beta_a: f64, beta_b: f64) {
        debug_assert!(self.mixdom_term.is_none() && self.mixfrag.is_none() && !self.indel_off,
            "sample_initial_pinv: folded mixture precondition (no MixDom / MixFrag / Electric-Monk indel override)");
        debug_assert!(self.gtr.is_none() && self.gy94.is_none() && self.raser.is_none() && self.mutsel.is_none()
            && self.site_omega.is_none() && self.branch_omega.is_none() && self.branch_site_omega.is_none()
            && self.mutsel_sites.is_none() && self.cat.is_none() && self.partition.is_none()
            && self.cmixture.is_none() && self.tkfdp.is_none() && self.site_nu.is_none(),
            "sample_initial_pinv: folded mixture precondition (no substitution owner)");
        let x = crate::kernels::block_gibbs::sample_gamma_dirichlet(beta_a, &mut self.rng);
        let y = crate::kernels::block_gibbs::sample_gamma_dirichlet(beta_b, &mut self.rng);
        self.sub.mix.p_inv = x / (x + y);
        self.recompute_cur_ll();
    }

    /// §N7 native-CLI `sampleInitial` — reproduce `yuleTerm.sampleInitial`'s birth-rate draw
    /// (`yule.ts:178-182`: `let u=rng(); while(u<=0) u=rng(); λ = -Util.log(u)/lambdaRate` ⇒ `λ ~ Exp(lambdaRate)`)
    /// on the SAME chain rng.  Unlike the +Γ/+I folded-mixture draws this is a Mode-2 TREE-PRIOR param: it
    /// feeds `tree_prior_log_density` (the Yule arm), which `mode2_log_prior_onto` RECOMPUTES fresh from
    /// `mode2.yule_lambda` every step ⇒ NO carried-likelihood recompute (the prior is never carried).  Fires
    /// AFTER `sample_initial_gamma_alpha`/`sample_initial_pinv` in `run_mcmc_native` — CLI registration order
    /// is gammaIidRateMixture(595) / invariableSitesPrior(600) BEFORE the tree prior(1334), so the chain-rng
    /// stream matches TS's registration-order `sampleInitial` walk.  Composes with any substitution model
    /// (the tree prior is orthogonal) ⇒ no owner-exclusion precondition (unlike the folded-mixture draws).
    pub fn sample_initial_yule_lambda(&mut self) {
        use crate::numerics::detm::DetMath;
        let rate = {
            let m2 = self.mode2.as_ref().expect("sample_initial_yule_lambda: Mode-2 state absent");
            debug_assert!(m2.sample_yule_lambda, "sample_initial_yule_lambda: not a sampled-λ Yule prior");
            m2.yule_lambda_prior_rate
        };
        let mut u = self.rng.random();
        while u <= 0.0 {
            u = self.rng.random();
        }
        let lambda = -u.dln() / rate;
        self.mode2.as_mut().unwrap().yule_lambda = lambda;
    }

    /// §N7 native-CLI `sampleInitial` — reproduce `birthDeathTerm.sampleInitial`'s TWO draws
    /// (`birth-death.ts:380-389`): d FIRST (`let u=rng(); while(u<=0) u=rng(); d=-ln(u)/dRate` ⇒ d ~ Exp(dRate)),
    /// then ε (`let eps=rng(); while(eps<=0||eps>=1) eps=rng()` ⇒ ε ~ Uniform(0,1) on the OPEN interval so the
    /// logit slide starts finite).  Both PRIOR-only params (tree_prior_log_density's BirthDeath arm, recomputed
    /// fresh by mode2_log_prior_onto) ⇒ NO cur_ll recompute.  Fires AFTER gamma/invariable in run_mcmc_native
    /// (the Yule/tree-prior registration slot).  The d-then-ε order matches the TS sampleInitial draw order.
    pub fn sample_initial_bd(&mut self) {
        use crate::numerics::detm::DetMath;
        let rate = {
            let m2 = self.mode2.as_ref().expect("sample_initial_bd: Mode-2 state absent");
            debug_assert!(m2.sample_bd, "sample_initial_bd: not a sampled crBD prior");
            m2.bd_diversification_prior_rate
        };
        let mut u = self.rng.random();
        while u <= 0.0 {
            u = self.rng.random();
        }
        let d = -u.dln() / rate;
        let mut eps = self.rng.random();
        while eps <= 0.0 || eps >= 1.0 {
            eps = self.rng.random();
        }
        let m2 = self.mode2.as_mut().unwrap();
        m2.bd_diversification = d;
        m2.bd_turnover = eps;
    }

    /// §N7 native-CLI `sampleInitial` — reproduce `growthCoalescentExpTerm.sampleInitial`'s TWO draws
    /// (`growth-coalescent.ts:469-478`): Ne0 FIRST (`let u=rng(); while(u<=0) u=rng(); Ne0=1/(-ln(u)/neHyperRate)`
    /// ⇒ 1/Ne0 ~ Exp(neHyperRate)), then g (`g = σ_g · stdNormal(rng)`).  TS `stdNormal` CLAMPS u1 to 1e-300
    /// (NOT a while-loop) ⇒ it is byte-identical to the engine's `sample_normal` (the indel/clamp Box-Muller),
    /// NOT `standard_normal` (the reattach-pendant while-loop version) — the Ne0 draw and g draw use DIFFERENT
    /// u-handling, matching TS.  Both PRIOR-only (GrowthExp tree_prior_log_density arm) ⇒ NO cur_ll recompute.
    /// Fires after gamma/invariable/yule/bd in run_mcmc_native (the tree-prior registration slot).
    pub fn sample_initial_growth_exp(&mut self) {
        use crate::numerics::detm::DetMath;
        let (ne_rate, sigma_g) = {
            let m2 = self.mode2.as_ref().expect("sample_initial_growth_exp: Mode-2 state absent");
            debug_assert!(m2.sample_growth, "sample_initial_growth_exp: not a sampled growth-coalescent prior");
            (m2.growth_ne_hyper_rate, m2.growth_rate_sd)
        };
        let mut u = self.rng.random();
        while u <= 0.0 {
            u = self.rng.random();
        }
        let ne0 = 1.0 / (-u.dln() / ne_rate);
        let g = sigma_g * sample_normal(&mut self.rng); // TS stdNormal == sample_normal (clamp Box-Muller)
        let m2 = self.mode2.as_mut().unwrap();
        m2.growth_ne0 = ne0;
        m2.growth_rate = g;
    }

    /// §N7 native-CLI `sampleInitial` — reproduce `growthCoalescentLogisticTerm.sampleInitial`'s THREE draws
    /// (`growth-coalescent.ts:66-71`) in order: N0 FIRST (`1/(-ln(u)/n0HyperRate)`, while-u<=0 reject), THEN K
    /// (`1/(-ln(v)/kHyperRate)`, while-v<=0 reject), THEN g (`σ_g·stdNormal` ⇒ `sample_normal`, the clamp
    /// Box-Muller — see `sample_initial_growth_exp`).  Both N0/K prior-only + g prior-only (GrowthLogistic
    /// tree_prior_log_density arm) ⇒ NO cur_ll recompute.  Fires at the tree-prior registration slot.
    pub fn sample_initial_growth_logistic(&mut self) {
        use crate::numerics::detm::DetMath;
        let (n0_rate, k_rate, sigma_g) = {
            let m2 = self.mode2.as_ref().expect("sample_initial_growth_logistic: Mode-2 state absent");
            debug_assert!(m2.sample_growth, "sample_initial_growth_logistic: not a sampled growth-coalescent prior");
            (m2.growth_n0_hyper_rate, m2.growth_k_hyper_rate, m2.growth_rate_sd)
        };
        let mut u = self.rng.random();
        while u <= 0.0 {
            u = self.rng.random();
        }
        let n0 = 1.0 / (-u.dln() / n0_rate);
        let mut v = self.rng.random();
        while v <= 0.0 {
            v = self.rng.random();
        }
        let k = 1.0 / (-v.dln() / k_rate);
        let g = sigma_g * sample_normal(&mut self.rng);
        let m2 = self.mode2.as_mut().unwrap();
        m2.growth_n0 = n0;
        m2.growth_k = k;
        m2.growth_rate = g;
    }

    /// §N7 native-CLI `sampleInitial` — reproduce `fbdTerm.sampleInitial`'s THREE draws (`fbd.ts:69-74`) in
    /// order: d FIRST (`-ln(u)/dRate` ~ Exp, while-u<=0) → ε (`Uniform(0,1)` open, while-reject) → ψ
    /// (`-ln(up)/psiRate` ~ Exp, while-up<=0).  d/ε → bd_diversification/bd_turnover (FBD reuses the crBD slots);
    /// ψ → fbd_serial_rate.  All PRIOR-only (Fbd tree_prior_log_density arm) ⇒ NO cur_ll recompute.  Fires at the
    /// tree-prior slot; gated on sample_fbd (NOT sample_bd — FBD sets sample_bd=false while owning d/ε/ψ).
    pub fn sample_initial_fbd(&mut self) {
        use crate::numerics::detm::DetMath;
        let (d_rate, psi_rate) = {
            let m2 = self.mode2.as_ref().expect("sample_initial_fbd: Mode-2 state absent");
            debug_assert!(m2.sample_fbd, "sample_initial_fbd: not a sampled FBD prior");
            (m2.bd_diversification_prior_rate, m2.fbd_serial_rate_prior_rate)
        };
        let mut u = self.rng.random();
        while u <= 0.0 {
            u = self.rng.random();
        }
        let d = -u.dln() / d_rate;
        let mut eps = self.rng.random();
        while eps <= 0.0 || eps >= 1.0 {
            eps = self.rng.random();
        }
        let mut up = self.rng.random();
        while up <= 0.0 {
            up = self.rng.random();
        }
        let psi = -up.dln() / psi_rate;
        let m2 = self.mode2.as_mut().unwrap();
        m2.bd_diversification = d;
        m2.bd_turnover = eps;
        m2.fbd_serial_rate = psi;
    }

    /// §N7 native-CLI `sampleInitial` — reproduce `bdskyTerm.sampleInitial`'s draws (`bdsky.ts:68-73`): the
    /// per-interval R_e FIRST (for i in 0..L: `exp(reLogMean + reLogSd·stdNormal)` ⇒ LogNormal, L Box-Muller draws
    /// via `sample_normal` [the clamp variant == TS stdNormal]), THEN δ (`-ln(u)/deltaRate` ~ Exp, while-u<=0),
    /// THEN s (`Uniform(0,1)` open, while-reject).  L = bdsky_re.len() (the overlay seeds L placeholders).  All
    /// PRIOR-only (Bdsky tree_prior_log_density arm) ⇒ NO cur_ll recompute.  Gated on sample_bdsky.
    pub fn sample_initial_bdsky(&mut self) {
        use crate::numerics::detm::DetMath;
        let (l, re_lm, re_lsd, delta_rate) = {
            let m2 = self.mode2.as_ref().expect("sample_initial_bdsky: Mode-2 state absent");
            debug_assert!(m2.sample_bdsky, "sample_initial_bdsky: not a sampled BDSKY prior");
            (m2.bdsky_re.len(), m2.bdsky_re_log_mean, m2.bdsky_re_log_sd, m2.bdsky_delta_prior_rate)
        };
        let mut re = Vec::with_capacity(l);
        for _ in 0..l {
            re.push((re_lm + re_lsd * sample_normal(&mut self.rng)).dexp());
        }
        let mut u = self.rng.random();
        while u <= 0.0 {
            u = self.rng.random();
        }
        let delta = -u.dln() / delta_rate;
        let mut s = self.rng.random();
        while s <= 0.0 || s >= 1.0 {
            s = self.rng.random();
        }
        let m2 = self.mode2.as_mut().unwrap();
        m2.bdsky_re = re;
        m2.bdsky_delta = delta;
        m2.bdsky_s = s;
    }

    /// §N7 native-CLI `sampleInitial` — reproduce `bdsirTerm.sampleInitial`'s draws (`bdsir.ts`): R_0 FIRST
    /// (`exp(r0LogMean + r0LogSd·stdNormal)` LogNormal via `sample_normal`) → δ (`-ln(u)/deltaRate` ~ Exp,
    /// while-u<=0) → s (`Uniform(0,1)` open) → [N (`exp(nLogMean + nLogSd·stdNormal)`) only if sample_bdsir_n].
    /// R_e(t) is PINNED by the SIR RK4 solve (no R_e draw).  All PRIOR-only ⇒ NO cur_ll recompute.
    pub fn sample_initial_bdsir(&mut self) {
        use crate::numerics::detm::DetMath;
        let (r0_lm, r0_lsd, delta_rate, sample_n, n_lm, n_lsd) = {
            let m2 = self.mode2.as_ref().expect("sample_initial_bdsir: Mode-2 state absent");
            debug_assert!(m2.sample_bdsir, "sample_initial_bdsir: not a sampled BDSIR prior");
            (m2.bdsir_r0_log_mean, m2.bdsir_r0_log_sd, m2.bdsir_delta_prior_rate, m2.sample_bdsir_n, m2.bdsir_n_log_mean, m2.bdsir_n_log_sd)
        };
        let r0 = (r0_lm + r0_lsd * sample_normal(&mut self.rng)).dexp();
        let mut u = self.rng.random();
        while u <= 0.0 {
            u = self.rng.random();
        }
        let delta = -u.dln() / delta_rate;
        let mut s = self.rng.random();
        while s <= 0.0 || s >= 1.0 {
            s = self.rng.random();
        }
        let n = if sample_n { Some((n_lm + n_lsd * sample_normal(&mut self.rng)).dexp()) } else { None };
        let m2 = self.mode2.as_mut().unwrap();
        m2.bdsir_r0 = r0;
        m2.bdsir_delta = delta;
        m2.bdsir_s = s;
        if let Some(nv) = n {
            m2.bdsir_n = nv;
        }
    }

    /// §N7 native-CLI `sampleInitial` — reproduce `phydynTerm.sampleInitial`'s draws + the valid-origin
    /// construction (`phydyn.ts`): R_0 = max(1.5, exp(r0LogMean + r0LogSd·stdNormal)) [via `sample_normal`] →
    /// γ = -ln(u)/γRate (while-u<=0) → v (while-v<=0, the origin jitter) → [N0 = exp(nLogMean + nLogSd·stdNormal)
    /// only if sample_phydyn_n].  THEN the origin: seeded valid-BY-CONSTRUCTION from the tree — a rootAge /
    /// frozen-S-growth-time floor + an Exp(originRate) jitter (using `v`), then a DETERMINISTIC geometric bump
    /// (no rng) until `phydyn_log_density` is finite (≤60 tries).  The origin construction uses the SAME
    /// `coalescent_interval_list` + `phydyn_substeps_for` + `phydyn_log_density` the Phydyn arm uses.  All
    /// PRIOR-only ⇒ NO cur_ll recompute.  Gated on sample_phydyn.
    pub fn sample_initial_phydyn(&mut self) {
        use crate::numerics::detm::DetMath;
        let (r0_lm, r0_lsd, gamma_rate, origin_rate, sample_n, n_lm, n_lsd, substeps_cfg, population) = {
            let m2 = self.mode2.as_ref().expect("sample_initial_phydyn: Mode-2 state absent");
            debug_assert!(m2.sample_phydyn, "sample_initial_phydyn: not a sampled PhyDyn prior");
            (m2.phydyn_r0_log_mean, m2.phydyn_r0_log_sd, m2.phydyn_gamma_prior_rate, m2.phydyn_origin_prior_rate,
             m2.sample_phydyn_n, m2.phydyn_n_log_mean, m2.phydyn_n_log_sd, m2.phydyn_substeps, m2.phydyn_n)
        };
        // Draw order: R_0 (sample_normal) → u(γ) → v(origin jitter) → [N0 (sample_normal) if sampleN].
        let r0 = 1.5f64.max((r0_lm + r0_lsd * sample_normal(&mut self.rng)).dexp());
        let mut u = self.rng.random();
        while u <= 0.0 {
            u = self.rng.random();
        }
        let gamma = -u.dln() / gamma_rate;
        let mut v = self.rng.random();
        while v <= 0.0 {
            v = self.rng.random();
        }
        let n0 = if sample_n { (n_lm + n_lsd * sample_normal(&mut self.rng)).dexp() } else { population };
        // Origin: valid-by-construction from the tree (deterministic — NO rng).
        let (n_leaves, internal_ages, intervals) = {
            let node_times = &self.mode2.as_ref().unwrap().node_times;
            coalescent_interval_list(&self.history.tree, node_times)
        };
        let root_age = internal_ages.last().copied().unwrap_or(0.0);
        let g = gamma * (r0 - 1.0); // frozen-S growth rate β−γ
        let growth_floor = if g > 1e-9 { (2.0f64.max(n_leaves as f64)).dln() / g } else { root_age.max(1.0) * 4.0 };
        let mut origin = (root_age * 1.5).max(growth_floor) + (-v.dln() / origin_rate) + 1e-6;
        let mut tries = 0;
        while tries < 60 {
            let sub = if substeps_cfg < 0 { phydyn_substeps_for(r0, gamma, origin) } else { substeps_cfg as usize };
            if phydyn_log_density(r0, gamma, n0, 1.0, origin, &intervals, &internal_ages, n_leaves, sub).is_finite() {
                break;
            }
            origin = (origin * 1.5).max(root_age + origin); // grow until the density is finite
            tries += 1;
        }
        let m2 = self.mode2.as_mut().unwrap();
        m2.phydyn_r0 = r0;
        m2.phydyn_gamma = gamma;
        m2.phydyn_origin = origin;
        if sample_n {
            m2.phydyn_n = n0;
        }
    }

    /// §N7 native-CLI `sampleInitial` — reproduce `epiinfTerm.sampleInitial` (`epiinf.ts`): R_e FIRST
    /// (`exp(reLogMean + reLogSd·stdNormal)` LogNormal via `sample_normal`) → δ (`-ln(u)/deltaRate` ~ Exp,
    /// while-u<=0) → s (`Uniform(0,1)` open).  Origin = the root age (NOT sampled), so no origin draw.  All
    /// PRIOR-only ⇒ NO cur_ll recompute.  Gated on sample_epiinf.
    pub fn sample_initial_epiinf(&mut self) {
        use crate::numerics::detm::DetMath;
        let (re_lm, re_lsd, delta_rate) = {
            let m2 = self.mode2.as_ref().expect("sample_initial_epiinf: Mode-2 state absent");
            debug_assert!(m2.sample_epiinf, "sample_initial_epiinf: not a sampled EpiInf prior");
            (m2.epiinf_re_log_mean, m2.epiinf_re_log_sd, m2.epiinf_delta_prior_rate)
        };
        let re = (re_lm + re_lsd * sample_normal(&mut self.rng)).dexp();
        let mut u = self.rng.random();
        while u <= 0.0 {
            u = self.rng.random();
        }
        let delta = -u.dln() / delta_rate;
        let mut s = self.rng.random();
        while s <= 0.0 || s >= 1.0 {
            s = self.rng.random();
        }
        let m2 = self.mode2.as_mut().unwrap();
        m2.epiinf_re = re;
        m2.epiinf_delta = delta;
        m2.epiinf_s = s;
    }

    /// §N7 native-CLI `sampleInitial` — reproduce `bdmmTerm.sampleInitial` (`bdmm.ts:1356`): the DRAW order
    /// is R_e (L·K, `exp(reLogMean + reLogSd·stdNormal)` LogNormal via `sample_normal`) → δ (deltaLen,
    /// `-ln(u)/deltaRate` ~ Exp, while-u<=0) → s (sLen, `Uniform(0,1)` open) → if nOff>0: migration (migLen,
    /// `-ln(u)/migRate` ~ Exp) → if doOriginFreq (sample_bdmm_origin_freq && K≥2): π ~ Dirichlet(α·1_K) via
    /// `block_gibbs::sample_dirichlet` (== `gtr.ts sampleDirichlet`).  Lengths: reLen=L·K; deltaLen=skylineδ?L:1;
    /// sLen=skylineS?L:1; migLen=skylineMig?L·nOff:nOff with nOff=K(K−1).  All PRIOR-only ⇒ NO cur_ll recompute
    /// (the tree-prior density is recomputed fresh each step by `mode2_log_prior_onto`).  Gated on sample_bdmm.
    pub fn sample_initial_bdmm(&mut self) {
        use crate::numerics::detm::DetMath;
        let (k, l, sky_delta, sky_s, sky_mig, re_lm, re_lsd, delta_rate, mig_rate, do_of, of_alpha) = {
            let m2 = self.mode2.as_ref().expect("sample_initial_bdmm: Mode-2 state absent");
            debug_assert!(m2.sample_bdmm, "sample_initial_bdmm: not a sampled BDMM prior");
            (m2.bdmm_k, m2.bdmm_intervals, m2.bdmm_skyline_delta, m2.bdmm_skyline_s, m2.bdmm_skyline_mig,
             m2.bdmm_re_log_mean, m2.bdmm_re_log_sd, m2.bdmm_delta_prior_rate, m2.bdmm_mig_prior_rate,
             m2.sample_bdmm_origin_freq && m2.bdmm_k >= 2, m2.bdmm_origin_freq_alpha)
        };
        let n_off = k * (k - 1);
        let re_len = l * k;
        let delta_len = if sky_delta { l } else { 1 };
        let s_len = if sky_s { l } else { 1 };
        let mig_len = if sky_mig { l * n_off } else { n_off };
        let mut re = Vec::with_capacity(re_len);
        for _ in 0..re_len {
            re.push((re_lm + re_lsd * sample_normal(&mut self.rng)).dexp());
        }
        let mut delta = Vec::with_capacity(delta_len);
        for _ in 0..delta_len {
            let mut u = self.rng.random();
            while u <= 0.0 {
                u = self.rng.random();
            }
            delta.push(-u.dln() / delta_rate);
        }
        let mut s = Vec::with_capacity(s_len);
        for _ in 0..s_len {
            let mut x = self.rng.random();
            while x <= 0.0 || x >= 1.0 {
                x = self.rng.random();
            }
            s.push(x);
        }
        let mut mig = Vec::with_capacity(mig_len);
        if n_off > 0 {
            for _ in 0..mig_len {
                let mut um = self.rng.random();
                while um <= 0.0 {
                    um = self.rng.random();
                }
                mig.push(-um.dln() / mig_rate);
            }
        }
        let origin_freq = if do_of {
            crate::kernels::block_gibbs::sample_dirichlet(&vec![of_alpha; k], &mut self.rng)
        } else {
            Vec::new()
        };
        let m2 = self.mode2.as_mut().unwrap();
        m2.bdmm_re = re;
        m2.bdmm_delta = delta;
        m2.bdmm_s = s;
        if n_off > 0 {
            m2.bdmm_migration = mig;
        }
        if do_of {
            m2.bdmm_origin_freq = origin_freq;
        }
    }

    /// §N7 native-CLI `sampleInitial` — reproduce `seirPhydynTerm.sampleInitial` (`seir-phydyn.ts:434`), the
    /// structured-SIR coalescent; the hardest structured draw (PhyDyn's valid-origin landmine, per-deme).  Draw
    /// order: R0 (K, `max(1.5, exp(r0LM + r0LSd·stdNormal))`) → γ (`-ln(u)/γRate` Exp, while-u<=0) → N0 (K;
    /// sampleN ⇒ `exp(nLM_i + nLSd·stdNormal)` [PER-DEME nLM] else fixedN_i, NO rng) → migration (nOff,
    /// `max(0.05, -ln(um)/migRate)` Exp-floored, while-um<=0; drawn BEFORE + USED IN the origin check) → v
    /// (origin jitter, while-v<=0) → origin DETERMINISTIC from the tree (NO rng): γ CAPPED to the tree
    /// timescale (`min(γ, 3/max(rootAge,0.1))` — MUTATES the stored γ), growth-floor + Exp(v) jitter + ≤60-try
    /// geometric bump via `seir_phydyn_log_density` until finite.  Reads tree + node_times + seir_leaf_demes at
    /// draw time (like sample_initial_phydyn).  All PRIOR-only ⇒ NO cur_ll recompute.  Gated on sample_seir.
    pub fn sample_initial_seir(&mut self) {
        use crate::numerics::detm::DetMath;
        let (k, r0_lm, r0_lsd, gamma_rate, origin_rate, mig_rate, sample_n, n_lm, n_lsd, fixed_n, substeps_cfg, nsub) = {
            let m2 = self.mode2.as_ref().expect("sample_initial_seir: Mode-2 state absent");
            debug_assert!(m2.sample_seir, "sample_initial_seir: not a sampled SEIR prior");
            (m2.seir_k, m2.seir_r0_log_mean, m2.seir_r0_log_sd, m2.seir_gamma_prior_rate, m2.seir_origin_prior_rate,
             m2.seir_mig_prior_rate, m2.sample_seir_n, m2.seir_n_log_mean.clone(), m2.seir_n_log_sd, m2.seir_n.clone(),
             m2.seir_substeps, m2.seir_nsub)
        };
        let n_off = k * (k - 1);
        // (1) R0 (K, LogNormal floored at 1.5).
        let mut r0 = Vec::with_capacity(k);
        for _ in 0..k {
            r0.push(1.5_f64.max((r0_lm + r0_lsd * sample_normal(&mut self.rng)).dexp()));
        }
        // (2) γ (Exp, while-reject).
        let mut u = self.rng.random();
        while u <= 0.0 {
            u = self.rng.random();
        }
        let mut gamma = -u.dln() / gamma_rate;
        // (3) N0 (K; drawn only if sampleN, PER-DEME nLogMean; else the fixed per-deme population).
        let mut n0 = Vec::with_capacity(k);
        for i in 0..k {
            if sample_n {
                n0.push((n_lm[i] + n_lsd * sample_normal(&mut self.rng)).dexp());
            } else {
                n0.push(fixed_n[i]);
            }
        }
        // (4) migration (nOff, Exp floored at 0.05).
        let mut mig = Vec::with_capacity(n_off);
        for _ in 0..n_off {
            let mut um = self.rng.random();
            while um <= 0.0 {
                um = self.rng.random();
            }
            mig.push(0.05_f64.max(-um.dln() / mig_rate));
        }
        // (5) origin jitter v.
        let mut v = self.rng.random();
        while v <= 0.0 {
            v = self.rng.random();
        }
        // (6) origin valid-by-construction from the tree (NO rng; MUTATES γ by the tree-timescale cap).
        let mut origin = -v.dln() / origin_rate; // fallback (should not fire — Mode-2 always present here)
        {
            let m2 = self.mode2.as_ref().unwrap();
            let node_times = &m2.node_times;
            let deme_of = &m2.seir_leaf_demes;
            // seirPhydynTreeStats: nLeaves = degree≤1 count; rootAge = max internal-node (degree>1) age.
            let mut n_leaves = 0usize;
            let mut root_age = 0.0f64;
            for &nd in &get_tree_nodes(&self.history.tree) {
                let t = *node_times.get(&nd).unwrap_or(&0.0);
                if degree(nd, &self.history.tree) <= 1 {
                    n_leaves += 1;
                } else if t > root_age {
                    root_age = t;
                }
            }
            gamma = gamma.min(3.0 / root_age.max(0.1));
            let r0_min = r0.iter().cloned().fold(f64::INFINITY, f64::min);
            let g_min = gamma * (r0_min - 1.0);
            let growth_floor = if g_min > 1e-9 { (2.0f64.max(n_leaves as f64)).dln() / g_min } else { root_age.max(1.0) * 4.0 };
            origin = (root_age * 1.5).max(growth_floor) + (-v.dln() / origin_rate) + 1e-6;
            let mut tries = 0;
            while tries < 60 {
                let sub = if substeps_cfg < 0 { seir_sir_substeps(&r0, gamma, origin) } else { substeps_cfg as usize };
                if seir_phydyn_log_density(&self.history.tree, node_times, deme_of, k, &r0, gamma, &n0, 1.0, origin, &mig, sub, nsub).is_finite() {
                    break;
                }
                origin = (origin * 1.5).max(root_age + origin);
                tries += 1;
            }
        }
        let m2 = self.mode2.as_mut().unwrap();
        m2.seir_r0 = r0;
        m2.seir_gamma = gamma;
        m2.seir_origin = origin;
        if n_off > 0 {
            m2.seir_migration = mig;
        }
        if sample_n {
            m2.seir_n = n0;
        }
    }

    /// Cluster A — the resident per-column / per-branch / cluster substitution owners as ONE `Copy`
    /// descriptor (see [`SubOwnerRef`]).  `sub_owner().sub_factor(q, pi, mix)` is the SINGLE substitution
    /// factor dispatch; with no owner resident it is EXACTLY `SubFactor::Folded { q, pi, mix }`.
    pub(crate) fn sub_owner(&self) -> SubOwnerRef<'_> {
        SubOwnerRef {
            site_omega: self.site_omega.as_ref(),
            branch_omega: self.branch_omega.as_ref(),
            branch_site_omega: self.branch_site_omega.as_ref(),
            mutsel_sites: self.mutsel_sites.as_ref(),
            cat: self.cat.as_ref(),
            partition: self.partition.as_ref(),
            cmixture: self.cmixture.as_ref(),
            tkfdp: self.tkfdp.as_ref(),
            site_nu: self.site_nu.as_ref(),
        }
    }

    /// The ACTIVE indel factor, derived from the resident state — the SINGLE indel-factor dispatch, the
    /// sibling of [`Self::sub_owner`]/[`SubOwnerRef::sub_factor`].  With no indel owner resident it is
    /// EXACTLY `IndelFactor::Rates { lambda, mu, r, temp_indel }`, so every call site that used to spell
    /// that literal is byte-identical through this accessor.
    ///
    /// ★ This exists because the literal, hand-respelled at a move site, was the single
    /// highest-severity defect class of the 2026-10-28 owner-composition sweep: six adjacent term-op arms
    /// (pInvSlide / alphaSlide / exchBlockGibbs / freqBlockGibbs / gy94 ω / gy94 κ) wrote
    /// `&IndelFactor::Rates { .. }` instead of reading the resident factor, so with an indel OWNER
    /// resident (`ConstantZero` for `--electric-monk`, `Override` for `--mixfrag`) `new_ll − cur_ll`
    /// carried a spurious non-cancelling `(logIndel_TKF92 − logIndel_owner)` ⇒ a WRONG STATIONARY LAW,
    /// and on accept the wrong value was written back into `cur_ll` and propagated.  Measured: every
    /// `--mixfrag` × sub-param-slide cell's first divergent trace row is off by EXACTLY
    /// `logIndel_TKF92 − logIndel_mixfrag`.  The immediately PRECEDING arm (indelSlide) did it correctly
    /// by matching on the resident factor — the per-call-site human choice had drifted at six of seven
    /// adjacent sites.  Read it from here; never respell it.  Guarded by
    /// `engine_likelihood_sites_read_the_resident_indel_factor`.
    #[inline]
    pub(crate) fn indel_factor(&self) -> IndelFactor<'_> {
        if let Some(mf) = self.mixfrag.as_ref() {
            IndelFactor::Override { lambda: self.lambda, mu: self.mu, mixture: mf, temp_indel: self.t_indel }
        } else if self.indel_off {
            IndelFactor::ConstantZero
        } else {
            IndelFactor::Rates { lambda: self.lambda, mu: self.mu, r: self.r, temp_indel: self.t_indel }
        }
    }

    /// Re-score `cur_ll` through the ACTIVE substitution factor + the ACTIVE indel factor, exactly as
    /// `EngineState::new`'s initial compute does via [`SubOwnerRef::sub_factor`].  Used after any
    /// out-of-band mutation of the resident model: a `sample_initial_*` draw, a `--final-target` generator
    /// swap, and every §I3b resume restore (drifted `sub.mix` / GTR exch+freq / GY94 ω,κ / RASER ν,α /
    /// MutSel fitness / a per-column owner's z_map+weights).
    ///
    /// ★ This was TWO functions — `recompute_cur_ll_folded` (hardcoding `SubFactor::Folded`) and
    /// `recompute_cur_ll_owner` (dispatching via `sub_owner()`) — picked by a PER-CALL-SITE HUMAN CHOICE at
    /// thirteen sites, with the folded variant's own doc warning that it "would silently corrupt `cur_ll`
    /// for a per-column owner" and its owner-exclusion preconditions enforced only by `debug_assert!`
    /// (i.e. compiled out of the shipped binary).  The choice is now GONE: `SubOwnerRef::default()
    /// .sub_factor(q, pi, mix)` IS `SubFactor::Folded { q, pi, mix }` (see [`SubOwnerRef::sub_factor`]), so
    /// the folded case is the no-owner case of this one function — byte-identical wherever the old folded
    /// variant was correct, and correct-instead-of-silently-wrong wherever it was not.
    pub(crate) fn recompute_cur_ll(&mut self) {
        self.resync_obs_tables();
        let ll = engine_likelihood(
            &self.history,
            &self.sub_owner().sub_factor(self.q.as_slice(), self.pi.as_slice(), self.sub.mix),
            &self.indel_factor(),
            &self.obs_table,
            self.trait_model.as_ref(),
        );
        self.cur_ll = ll;
    }

    /// ★ B3 step 1 — keep the observation tables DERIVED at the canonical block count
    /// (`MixtureCfg::peel_blocks`, the ONE provenance of `C`) whenever the resident substitution state may
    /// have moved.  Called from [`Self::recompute_cur_ll`], which is exactly the "the substitution state
    /// changed, re-score" chokepoint — so the table cannot be left addressing a space the peel has left.
    ///
    /// For a folded rate mixture the block count can only move at `sample_initial_pinv` (`p_inv` 0 → >0;
    /// the logit-RW `pInvSlide` keeps it strictly inside (0,1) thereafter, and `gamma_k` is fixed for the
    /// run) and at the `resume_sub_mix` restore — both of which call `recompute_cur_ll`.  Every other
    /// family ([`ObsSource::Legacy`] / [`ObsSource::Compound`] / [`ObsSource::Supplied`]) and every
    /// already-correct `Iupac` table short-circuit inside `rederive_blocks`, so the steady state is an
    /// integer compare and allocates nothing.
    ///
    /// NOTE the m·A shadow: a RASER / RASER-per-site chain's `obs_table` is `ObsSource::Compound`, whose
    /// `m` is a compound-GENERATOR axis rather than a rate mixture (and `OwnerCaps::needs_trivial_mix`
    /// keeps RASER out of a mixture entirely), so it is deliberately left alone here.
    fn resync_obs_tables(&mut self) {
        let c = canonical_peel_blocks(self.cmixture.as_ref(), self.tkfdp.is_some(), &self.sub.mix);
        if let Some(t) = self.obs_table.rederive_blocks(c) {
            self.obs_table = t;
        }
        if let Some(t) = self.scorer_table.rederive_blocks(c) {
            self.scorer_table = t;
        }
    }

    /// The current resident state's full target log-density = the carried LIKELIHOOD (`cur_ll`) plus the
    /// full prior recomputed from the resident params (`engine_prior`, incl. the GTR Gamma+Dirichlet term
    /// — the readout is now complete, unlike the pre-restructure value which omitted the GTR constant).
    /// The prior recompute is O(params) (a few scalars + O(A²) GTR terms + O(#branches) bl) — dominated by
    /// the O(data) likelihood, so this is not an asymptotic regression.
    pub fn current_log_target(&self) -> f64 {
        let indel_h = self.indel.map(|c| (c.h, c.kappa_max));
        let gtr_args = self
            .gtr
            .as_ref()
            .map(|gm| (gm.sampled.exch.as_slice(), gm.sampled.freq.as_slice(), gm.prior.a_rho, gm.prior.b_rho, gm.prior.a_pi));
        let gy94_args = self
            .gy94
            .as_ref()
            .map(|gy| (gy.sampled.omega, gy.sampled.kappa, gy.prior.omega_shape, gy.prior.omega_rate, gy.prior.kappa_shape, gy.prior.kappa_rate, gy.cfg.sample_kappa));
        // MixDom (slice 4): the term's logProb is `base.logProb(0) + paramPrior`, so the full target is
        // `cur_ll (the ordered forward) + the MixDom param prior` (engine_prior is 0 — no bl/indel/sub/gtr).
        let mixdom_prior = self.mixdom_term.as_ref().map_or(0.0, mixdom_param_prior);
        self.cur_ll
            + engine_prior(&self.history, self.lambda, self.mu, self.r, self.bl_prior_rate, indel_h, self.sub, gtr_args, gy94_args)
            + mixdom_prior
    }

    /// The FULL absolute prior of the current resident state = TS `sumPrior`/`currentPrior` (the sum over
    /// every priorTerm's logProb).  Native runner (§P3 inc2) per-iteration `logPriors[]` source.  Assembles
    /// the SAME components the move arms use for their accept, in the CLI `priorTerms` registration order
    /// that matches TS sumPrior (gated): `engine_prior` (gtr + α(+Γ) + β(+I) + indel + gy94 + bl — CLI
    /// fold order, task #83) + the one active substitution-OWNER term's prior
    /// (site-ω/branch-ω/branch-site/mutsel-sites/cat/partition/cmixture/mutsel/raser — mutually exclusive; the
    /// SAME if-else chain as `run_move`'s `owner_prior`, KEEP IN SYNC) + the MixDom param prior, THEN the
    /// Mode-2 terms (tree-prior + clock + calibration + tip-date) FOLDED onto that running sum via
    /// `mode2_log_prior_onto` — NOT added as a fresh subtotal — so the flat accumulation matches TS `sumPrior`'s
    /// CLI registration order (param terms before the dated terms) bit-for-bit in combined chains.
    /// `current_log_target` is cur_ll + a SUBSET of this (it omits owner/mode2/raser/mutsel), so this is the
    /// authoritative full prior.
    pub fn log_prior_full(&self) -> f64 {
        let indel_h = self.indel.map(|c| (c.h, c.kappa_max));
        let gtr_args = self
            .gtr
            .as_ref()
            .map(|gm| (gm.sampled.exch.as_slice(), gm.sampled.freq.as_slice(), gm.prior.a_rho, gm.prior.b_rho, gm.prior.a_pi));
        let gy94_args = self
            .gy94
            .as_ref()
            .map(|gy| (gy.sampled.omega, gy.sampled.kappa, gy.prior.omega_shape, gy.prior.omega_rate, gy.prior.kappa_shape, gy.prior.kappa_rate, gy.cfg.sample_kappa));
        // The one active substitution-OWNER term's prior (mutually exclusive) + the MixDom param prior —
        // PRE-COMPUTED scalars for `full_prior_of`, which folds them + bl + the dated terms in the CLI
        // registration order (task #83).  Cluster A: `owner_log_prior` is the SINGLE tag dispatch shared
        // with `run_move` (it used to be a verbatim thirteen-arm copy carrying a "KEEP IN SYNC" comment).
        let owner_prior = owner_log_prior(&self.sub_owner(), self.mutsel.as_ref(), self.raser.as_ref(), &self.history);
        let mixdom_prior = self.mixdom_term.as_ref().map_or(0.0, mixdom_param_prior);
        // The resident full prior in EXACT CLI registration order (`ts/run-analysis.ts`): substitution/indel
        // (`engine_prior` with bl_rate=None ⇒ gtr+α+β+indel+gy94) → the one active substitution OWNER → MixDom
        // → branch-length (bl AFTER the owner slot, CLI 1159) → the Mode-2 dated terms (folded on last via
        // `mode2_log_prior_onto`, NOT a fresh subtotal).  Matches the accept arms' `param_prior_resident` +
        // `full_prior_from_param` EXACTLY (both now bl-after-owner), so inc2's logPriors are consistent with the
        // per-move accept trajectory.  f64 addition is non-associative, so this flat left-fold is what makes a
        // combined chain (owner+indel, owner+bl, `--time-tree --sample-indel`/`--gtr`/`--sample-gamma`)
        // bit-identical to TS `sumPrior` — a per-family delta diverges ~1e-15 (task #83).
        let mut p = engine_prior(&self.history, self.lambda, self.mu, self.r, None, indel_h, self.sub, gtr_args, gy94_args);
        p += owner_prior;
        p += mixdom_prior;
        // MixFrag mixture param prior (`--sample-mixfrag`) — KEEP IN SYNC with run_move's owner_prior fold.
        if let (Some(mf), Some(cfg)) = (self.mixfrag.as_ref(), self.mixfrag_sample.as_ref()) {
            p += mixfrag_log_prior(mf, cfg.weight_conc);
        }
        p += log_bl_prior(&self.history, self.bl_prior_rate); // bl AFTER the owner/mixdom slot (CLI order; task #83)
        // ★ W6.A-9: §A5 phylogeography prior, folded AFTER bl.  ⛔ This line used to sit BEFORE the one above,
        // which contradicted the reference: `ts/run-analysis.ts` pushes `exponentialBranchLength` at :1220 and
        // `traitCTMC` at :1240, so TS's flat `sumPrior` is `(… + bl) + T`.  Analytically identical, 3.553e-15
        // apart in f64 — and `log_prior_full` is what inc2's reported logPriors are read from, so the two
        // orders also have to AGREE with the accept arms' `full_prior_from_param`, which now folds it here.
        p += self.trait_model.as_ref().map_or(0.0, trait_prior);
        if let Some(m2) = self.mode2.as_ref() {
            p = mode2_log_prior_onto(p, m2, &self.history.tree);
        }
        p
    }

    /// One MCMC step on the resident state.  Runs the move dispatch ([`Self::run_move`]), then the
    /// per-iteration bookkeeping the runner does at the END of each iteration: accumulate the indel-slide
    /// acceptance window and, at the hundred-boundaries (`(iter+1)%100==0 && iter < burnIn+100`, burnIn=0
    /// for the engine ⇒ ONE adaptation at iter 99), adapt each indel axis's σ
    /// (`sigma = clamp(sigma·exp(accepted/proposed − 0.44), 1e-3, 5)`) and reset its window — the F5.5
    /// extension-F adaptation of `ts/mcmc-runner.ts:4746-4770` + `IndelSlideOperator.adapt`.  Detailed
    /// balance is preserved because adaptation is frozen after this finalise (burn-in-only).
    /// §X4a: write a re-tuned EFFECTIVE move weight back into the field `run_move`/`selectMove` reads next
    /// iteration (Mode-1 builtin moves only; Mode-2 dated-move weights are derived, DEFERRED-BY-NAME to §X4c).
    pub(crate) fn set_move_weight(&mut self, code: u8, w: f64) {
        match code {
            0 => self.w_tree_scale = w,
            1 => self.w_branch_slide = w,
            5 => self.w_align_branch = w,
            6 => self.w_align_node = w,
            7 => self.w_align_subtree = w,
            8 => self.w_prune_graft = w,
            9 => self.w_reattach_mtm = w,
            10 => self.w_nni = w,
            11 => self.w_nnia = w,
            95 => self.w_prune_graft_align = w, // §X5a SPRA
            96 => self.w_slide_node = w,        // §X5a slideNode
            97 => self.w_slide_node_align = w,  // §X5a slideNodeAlign
            98 => self.w_slice_branch = w,      // §X5b sliceBranch
            _ => {}
        }
    }

    pub fn step(&mut self) -> (u8, f64, bool) {
        let iter = self.iter;
        // §X4a: snapshot the log-target (logL + full prior) BEFORE the move, to score its squared jump
        // (ESJD).  Pure read, no rng/state touched — matches ts/mcmc-runner.ts:4456 `currentLL+currentPrior`
        // (computed after selectMove, but selectMove doesn't change the state ⇒ computing it here is identical).
        let adapt_t_before = if self.adapt.is_some() { self.cur_ll + self.log_prior_full() } else { 0.0 }; // F4.4: ESJD jump uses the β-scaled target (TS `_targetBefore = currentLL(β·LL)+currentPrior`)
        // §X4b (mixed objective only): snapshot the PRE-move tree, so an accepted topology move's RF jump
        // (pre vs post) can be scored (ts/mcmc-runner.ts:4621-4624 — `current` is still the old tree there).
        let adapt_mixed = self.adapt.as_ref().map(|a| a.objective == 1).unwrap_or(false);
        let adapt_pre_tree: Option<Tree> = if adapt_mixed { Some(self.history.tree.clone()) } else { None };
        let out = self.run_move();
        // ★ PARITY: the base-history peel memo is valid only while the resident state is UNCHANGED.  An
        // ACCEPTED move is the only way the history or the substitution/indel/trait parameters move, so
        // clearing it here is the single, conservative invalidation point (see `EngineState::base_memo`).
        if out.2 {
            self.base_memo = None;
        }
        // Accumulate the per-axis acceptance window (κ=2, rate=3, r=4 ⇒ index 0/1/2).
        if out.0 == 2 || out.0 == 3 || out.0 == 4 {
            let ax = (out.0 - 2) as usize;
            self.indel_window[ax].0 += 1;
            if out.2 {
                self.indel_window[ax].1 += 1;
            }
        }
        // MixFrag slide acceptance windows (114 ext → 0, 115 weight → 1) — the iter-99 σ-adapt source.
        if out.0 == 114 || out.0 == 115 {
            let ax = (out.0 - 114) as usize;
            self.mixfrag_window[ax].0 += 1;
            if out.2 {
                self.mixfrag_window[ax].1 += 1;
            }
        }
        // Accumulate the GTR freq(15)/exch(14) acceptance windows.
        if let Some(gm) = self.gtr.as_mut() {
            if out.0 == 15 {
                gm.adapt.freq_win.0 += 1;
                if out.2 {
                    gm.adapt.freq_win.1 += 1;
                }
            } else if out.0 == 14 {
                gm.adapt.exch_win.0 += 1;
                if out.2 {
                    gm.adapt.exch_win.1 += 1;
                }
            }
        }
        // Accumulate the BDMM mig-slide (op 52) window — the only UNGUARDED BDMM slide (PositiveVectorSlide
        // has no isBurnIn guard ⇒ adapts at every boundary even burnIn=0).  The scalar slides Re(49)/δ(50)/
        // s(51) ARE guarded log/logit-slides (they DO adapt during burn-in — handled by GUARDED_SLIDE_CODES,
        // CO-4 Tier B); originFreq(53) is a guarded Dirichlet conc slide (its own arm).
        if out.0 == 52 {
            if let Some(m2) = self.mode2.as_mut() {
                m2.bdmm_mig_win.0 += 1;
                if out.2 {
                    m2.bdmm_mig_win.1 += 1;
                }
            }
        }
        // CO-4 Tier B: accumulate the BDMM originFreqSlide (op 53) window — the guarded Dirichlet-conc slide.
        if out.0 == 53 {
            if let Some(m2) = self.mode2.as_mut() {
                m2.bdmm_origin_freq_win.0 += 1;
                if out.2 {
                    m2.bdmm_origin_freq_win.1 += 1;
                }
            }
        }
        // Accumulate the MASCO NeSlide (op 57) / migSlide (op 58) windows — BOTH are PositiveVectorSlides
        // that adapt at iter 99 (no isBurnIn guard), UNLIKE the coalescent's Ne-Gibbs.
        if out.0 == 57 {
            if let Some(m2) = self.mode2.as_mut() {
                m2.mascot_ne_win.0 += 1;
                if out.2 {
                    m2.mascot_ne_win.1 += 1;
                }
            }
        } else if out.0 == 58 {
            if let Some(m2) = self.mode2.as_mut() {
                m2.mascot_mig_win.0 += 1;
                if out.2 {
                    m2.mascot_mig_win.1 += 1;
                }
            }
        }
        // Accumulate the SEIR-PhyDyn slide windows (ops 99-103: R0/γ/origin/mig/N) — all PositiveVectorSlides
        // that adapt independently at iter 99 (no isBurnIn guard, clamp max 10), like MASCO.
        if (99..=103).contains(&out.0) {
            if let Some(m2) = self.mode2.as_mut() {
                let w = match out.0 {
                    99 => &mut m2.seir_r0_win,
                    100 => &mut m2.seir_gamma_win,
                    101 => &mut m2.seir_origin_win,
                    102 => &mut m2.seir_mig_win,
                    _ => &mut m2.seir_n_win,
                };
                w.0 += 1;
                if out.2 {
                    w.1 += 1;
                }
            }
        }
        // Accumulate the §A5 trait-CTMC exchMove(104)/freqMove(105)/rateSlide(106) windows — all adapt at
        // iter 99 (SimplexDirichletMove κ / TraitRateSlide σ; indicatorFlip(107) does NOT adapt).
        if (104..=106).contains(&out.0) {
            if let Some(tm) = self.trait_model.as_mut() {
                let w = match out.0 {
                    104 => &mut tm.adapt.exch_win,
                    105 => &mut tm.adapt.freq_win,
                    _ => &mut tm.adapt.rate_win,
                };
                w.0 += 1;
                if out.2 {
                    w.1 += 1;
                }
            }
        }
        // §A1 pottsSlide(110): accumulate the (proposed, accepted) window for the σ-adapt at iter 99.
        if out.0 == 110 {
            if let Some(rs) = self.tkfdp.as_mut() {
                rs.adapt.potts_win.0 += 1;
                if out.2 {
                    rs.adapt.potts_win.1 += 1;
                }
            }
        }
        // Accumulate the C-mixture mixProfileGibbs(86) / mixExchGibbs(87) windows — both adapt at iter 99
        // (MixProfileOperator / MixExchOperator have no isBurnIn guard; mixWeightGibbs does NOT adapt).
        if out.0 == 86 {
            if let Some(cm) = self.cmixture.as_mut() {
                cm.adapt.profile_win.0 += 1;
                if out.2 {
                    cm.adapt.profile_win.1 += 1;
                }
            }
        } else if out.0 == 87 {
            if let Some(cm) = self.cmixture.as_mut() {
                cm.adapt.exch_win.0 += 1;
                if out.2 {
                    cm.adapt.exch_win.1 += 1;
                }
            }
        }
        // Accumulate the MixDom train-move windows: freq(89)/exch(90)/indelKappa(91)/indelRate(92) ADAPT at
        // iter 99 (indices 0..3); nu(93)/kappaMain(94) do NOT adapt (their ops have no `adapt`).
        if (89..=92).contains(&out.0) {
            if let Some(md) = self.mixdom_term.as_mut() {
                let wi = (out.0 - 89) as usize;
                md.adapt.train_window[wi].0 += 1;
                if out.2 {
                    md.adapt.train_window[wi].1 += 1;
                }
            }
        }
        // CO-4 Tier B: accumulate the (proposed, accepted) window for every GUARDED scalar log-slide (keyed by
        // the move code == the propose-site axis in `guarded_log_sigma`).  Only the wired codes accumulate; the
        // burn-in-gated adapt loop in the hundred-boundary block below drains + (during burn-in) adapts them.
        if GUARDED_SLIDE_CODES.contains(&(out.0 as usize)) {
            let w = self.guarded_window.entry(out.0 as usize).or_insert((0, 0));
            w.0 += 1;
            if out.2 {
                w.1 += 1;
            }
        }
        // §X4a adaptMoveWeights (objective:'esjd'): accumulate the chosen builtin move's windowed ESJD, then
        // at the `(iter+1)%interval==0` boundary re-tune the within-class mix (diminishing adaptation, Roberts
        // & Rosenthal 2007).  Runs in the sampling phase too (NOT burn-gated) — ts/mcmc-runner.ts:4674-4698 +
        // 4829-4894.  `dt = Δ(logL + full prior)` reuses the EXACT full prior the accept uses; `dt=0` exactly
        // on reject (history + cur_ll unchanged).  No rng consumed ⇒ the weight change is deterministic; the
        // retuned weights feed selectMove on the NEXT step.
        if self.adapt.is_some() {
            let dt = (self.cur_ll + self.log_prior_full()) - adapt_t_before; // F4.4: β-scaled target delta (matches TS `_targetAfter − _targetBefore`)
            // §X4b (mixed): RF² for an ACCEPTED topology move (pre vs post tree), computed BEFORE borrowing
            // adapt mutably; + the current chain-state signature for the trace-ESS ring (pushed EVERY iter).
            let rf_sq: Option<(u8, f64)> = if adapt_mixed && out.2 && self.adapt.as_ref().unwrap().is_topo_code(out.0) {
                let pre = adapt_pre_tree.as_ref().unwrap();
                let rf = robinson_foulds(pre, &self.history.tree);
                Some((out.0, (rf * rf) as f64))
            } else {
                None
            };
            let sig: Option<HistSig> = if adapt_mixed { Some(history_signature(&self.history)) } else { None };
            {
                let adapt = self.adapt.as_mut().unwrap();
                adapt.accumulate(out.0, dt); // alignment-ESJD (both objectives)
                if let Some((code, r2)) = rf_sq {
                    adapt.accumulate_rf2(code, r2);
                }
                if let Some(s) = sig {
                    adapt.push_sig(s);
                }
            }
            if (iter + 1) % self.adapt.as_ref().unwrap().interval == 0 {
                // objective:'esjd' ⇒ scores = the windowed ESJD; 'mixed' ⇒ the share-combined utility from
                // the windowed trace-ESS (ts/mcmc-runner.ts:4838-4845).
                let scores: Vec<f64> = if adapt_mixed {
                    let (align_ess, topo_ess) = {
                        let adapt = self.adapt.as_mut().unwrap();
                        let win = adapt.hist_window.make_contiguous();
                        windowed_structure_ess(win)
                    };
                    let adapt = self.adapt.as_ref().unwrap();
                    mixed_adapt_scores(&adapt.esjd, &adapt.rf2, &adapt.prop, align_ess, topo_ess)
                } else {
                    self.adapt.as_ref().unwrap().esjd.clone()
                };
                let rebuilt = self.adapt.as_mut().unwrap().reweight_boundary(&scores);
                if let Some(ws) = rebuilt {
                    for (code, w) in ws {
                        self.set_move_weight(code, w);
                    }
                }
            }
        }
        // CO-4 Tier A: adapt σ / K / S at EVERY hundred-boundary with `iter < burnIn + 100` (TS runMCMC
        // `ts/mcmc-runner.ts:4789` — the isBurnIn boundaries + the single isFirstPostBurnIn finalise).  The
        // UNGUARDED ops below adapt at all of them; the GUARDED scalar log-slides (Tier B) adapt only during
        // burn-in (`iter < burn_in`, nested below).  At `burn_in = 0` this reduces to `iter < 100` ≡ iter == 99
        // ⇒ byte-identical to the pre-CO-4 single-fire.  `self.burn_in_iters` (= x5.burn_in) is the SAME burnIn
        // TS uses for BOTH the R2 recording layer and adaptation (there is only one burnIn).
        let burn_in = self.burn_in_iters;
        if (iter + 1) % 100 == 0 && iter < burn_in + 100 {
            for ax in 0..3 {
                let (proposed, accepted) = self.indel_window[ax];
                if proposed == 0 {
                    continue; // ts: `if (w.proposed === 0) continue;`
                }
                let rate = accepted as f64 / proposed as f64;
                self.indel_sigma[ax] = (self.indel_sigma[ax] * (rate - 0.44).dexp()).clamp(1e-3, 5.0);
                self.indel_window[ax] = (0, 0);
            }
            // MixFrag slide σ-adapt (port of Mixfrag{Ext,Weight}SlideOperator.adapt): `σ ← clamp(σ·exp(acc−0.44),
            // 1e-3, 5)` — the SCALAR-slide `mfClampSigma` bound (5, NOT the 10 of indel/trait/MASCO).  Fires only
            // when sampling (mixfrag_window stays (0,0) otherwise ⇒ the `proposed==0` guard skips it).
            if self.mixfrag_sample.is_some() {
                for ax in 0..2 {
                    let (proposed, accepted) = self.mixfrag_window[ax];
                    if proposed == 0 {
                        continue;
                    }
                    let rate = accepted as f64 / proposed as f64;
                    self.mixfrag_sigma[ax] = (self.mixfrag_sigma[ax] * (rate - 0.44).dexp()).clamp(1e-3, 5.0);
                    self.mixfrag_window[ax] = (0, 0);
                }
            }
            // GTR freq/exch adaptation (ports of gtr-blockgibbs.ts FreqBlockOperator.adapt /
            // ExchBlockOperator.adapt).  Independent of the indel adapt (each op adapts its own state).
            if let Some(gm) = self.gtr.as_mut() {
                // freqBlockGibbs: S → target 30% accept EVERY adapt; K → throughput hill-climb every 4th.
                let (fp, fa) = gm.adapt.freq_win;
                if fp > 0 {
                    let rate = fa as f64 / fp as f64;
                    gm.adapt.freq_s = (gm.adapt.freq_s * (0.4 * (0.30 - rate)).dexp()).clamp(2.0, 5000.0);
                    gm.adapt.freq_n_adapt += 1;
                    if gm.adapt.freq_n_adapt % 4 == 0 {
                        let tput = gm.adapt.freq_k as f64 * rate;
                        if tput < gm.adapt.freq_last_tput {
                            gm.adapt.freq_k_dir = -gm.adapt.freq_k_dir;
                        }
                        let a = gm.sampled.freq.len() as i64;
                        gm.adapt.freq_k = (gm.adapt.freq_k as i64 + gm.adapt.freq_k_dir).clamp(2, a) as usize;
                        gm.adapt.freq_last_tput = tput;
                    }
                    gm.adapt.freq_win = (0, 0);
                }
                // exchBlockGibbs: K → target 30% accept EVERY adapt.  `f64::round` here matches JS
                // `Math.round` (the arg `K·exp(·)` is strictly positive, and both round half up for
                // positive values — the only case where they'd diverge, negative halves, never arises).
                let (ep, ea) = gm.adapt.exch_win;
                if ep > 0 {
                    let rate = ea as f64 / ep as f64;
                    let a = gm.sampled.freq.len();
                    let num_pairs = (a * (a - 1) / 2) as i64;
                    gm.adapt.exch_k = ((gm.adapt.exch_k as f64 * (0.5 * (rate - 0.30)).dexp()).round() as i64)
                        .clamp(1, num_pairs.max(1)) as usize;
                    gm.adapt.exch_win = (0, 0);
                }
            }
            // BDMM mig-slide σ adaptation (mascot.ts PositiveVectorSlide.adapt): sigma = clamp(sigma·
            // exp(rate − 0.44), 1e-3, 10) — NOTE clamp max 10 (not the indel's 5). The scalar BDMM slides
            // do NOT adapt (their `adapt` guards !isBurnIn). Mirrors [[rust-port-adaptation-fires-at-iter99]].
            if let Some(m2) = self.mode2.as_mut() {
                let (p, a) = m2.bdmm_mig_win;
                if p > 0 {
                    let rate = a as f64 / p as f64;
                    m2.bdmm_mig_sigma = (m2.bdmm_mig_sigma * (rate - 0.44).dexp()).clamp(1e-3, 10.0);
                    m2.bdmm_mig_win = (0, 0);
                }
            }
            // CO-4 Tier B: BDMM originFreqSlide (op 53) Dirichlet-CONCENTRATION adaptation (port of
            // OriginFreqDirichletSlide.adapt) — GUARDED (`if(!isBurnIn) return`), so adapt only during burn-in:
            // `conc = clamp(conc·exp(0.30 − acc), 1, 1e6)` (target 0.30 — raise conc ⇒ smaller steps ⇒ higher
            // accept).  The op reads `bdmm_origin_freq_conc` directly ⇒ mutating it here feeds the next propose;
            // at burnIn=0 the window never adapts ⇒ byte-identical.  Reset the window at every boundary (TS).
            if let Some(m2) = self.mode2.as_mut() {
                let (p, a) = m2.bdmm_origin_freq_win;
                if p > 0 {
                    if iter < burn_in {
                        let rate = a as f64 / p as f64;
                        m2.bdmm_origin_freq_conc = (m2.bdmm_origin_freq_conc * (0.30 - rate).dexp()).clamp(1.0, 1e6);
                    }
                    m2.bdmm_origin_freq_win = (0, 0);
                }
            }
            // MASCO NeSlide/migSlide σ adaptation (mascot.ts PositiveVectorSlide.adapt): both adapt at iter
            // 99 (no isBurnIn guard); clamp max 10 (the PositiveVectorSlide bound, NOT the indel's 5).
            if let Some(m2) = self.mode2.as_mut() {
                let (p, a) = m2.mascot_ne_win;
                if p > 0 {
                    let rate = a as f64 / p as f64;
                    m2.mascot_ne_sigma = (m2.mascot_ne_sigma * (rate - 0.44).dexp()).clamp(1e-3, 10.0);
                    m2.mascot_ne_win = (0, 0);
                }
                let (p, a) = m2.mascot_mig_win;
                if p > 0 {
                    let rate = a as f64 / p as f64;
                    m2.mascot_mig_sigma = (m2.mascot_mig_sigma * (rate - 0.44).dexp()).clamp(1e-3, 10.0);
                    m2.mascot_mig_win = (0, 0);
                }
            }
            // SEIR-PhyDyn R0/γ/origin/mig/N slide σ adaptation (PositiveVectorSlide.adapt): each adapts
            // independently at iter 99 (no isBurnIn guard; clamp max 10), like MASCO.
            if let Some(m2) = self.mode2.as_mut() {
                for (win, sig) in [
                    (m2.seir_r0_win, 0usize),
                    (m2.seir_gamma_win, 1),
                    (m2.seir_origin_win, 2),
                    (m2.seir_mig_win, 3),
                    (m2.seir_n_win, 4),
                ] {
                    let (p, a) = win;
                    if p > 0 {
                        let rate = a as f64 / p as f64;
                        let f = (rate - 0.44).dexp();
                        match sig {
                            0 => { m2.seir_r0_sigma = (m2.seir_r0_sigma * f).clamp(1e-3, 10.0); m2.seir_r0_win = (0, 0); }
                            1 => { m2.seir_gamma_sigma = (m2.seir_gamma_sigma * f).clamp(1e-3, 10.0); m2.seir_gamma_win = (0, 0); }
                            2 => { m2.seir_origin_sigma = (m2.seir_origin_sigma * f).clamp(1e-3, 10.0); m2.seir_origin_win = (0, 0); }
                            3 => { m2.seir_mig_sigma = (m2.seir_mig_sigma * f).clamp(1e-3, 10.0); m2.seir_mig_win = (0, 0); }
                            _ => { m2.seir_n_sigma = (m2.seir_n_sigma * f).clamp(1e-3, 10.0); m2.seir_n_win = (0, 0); }
                        }
                    }
                }
            }
            // §A5 trait-CTMC adaptation (ports of SimplexDirichletMove.adapt / TraitRateSlide.adapt): the two
            // Dirichlet κ's grow toward the 0.44 optimum `κ=clamp(κ·exp(0.44−rate), 1, 1e4)` (direction OPPOSITE
            // the multiplicative slides — a larger κ ⇒ smaller steps ⇒ higher accept); the rate-slide σ is the
            // ordinary `σ=clamp(σ·exp(rate−0.44), 1e-3, 10)`.  indicatorFlip does NOT adapt.
            if let Some(tm) = self.trait_model.as_mut() {
                let (ep, ea) = tm.adapt.exch_win;
                if ep > 0 {
                    let rate = ea as f64 / ep as f64;
                    tm.adapt.exch_kappa = (tm.adapt.exch_kappa * (0.44 - rate).dexp()).clamp(1.0, 1e4);
                    tm.adapt.exch_win = (0, 0);
                }
                let (fp, fa) = tm.adapt.freq_win;
                if fp > 0 {
                    let rate = fa as f64 / fp as f64;
                    tm.adapt.freq_kappa = (tm.adapt.freq_kappa * (0.44 - rate).dexp()).clamp(1.0, 1e4);
                    tm.adapt.freq_win = (0, 0);
                }
                let (rp, ra) = tm.adapt.rate_win;
                if rp > 0 {
                    let rate = ra as f64 / rp as f64;
                    tm.adapt.rate_sigma = (tm.adapt.rate_sigma * (rate - 0.44).dexp()).clamp(1e-3, 10.0);
                    tm.adapt.rate_win = (0, 0);
                }
            }
            // §A1 pottsSlide σ-adapt (TS `PottsSlideOperator.adapt`): `σ=clamp(σ·exp(acc−0.44), 1e-3, 10)`,
            // fired at the hundred-boundary (iter 99 even burnIn=0, like the trait rate-slide).
            if let Some(rs) = self.tkfdp.as_mut() {
                let (pp, pa) = rs.adapt.potts_win;
                if pp > 0 {
                    let rate = pa as f64 / pp as f64;
                    rs.adapt.potts_sigma = (rs.adapt.potts_sigma * (rate - 0.44).dexp()).clamp(1e-3, 10.0);
                    rs.adapt.potts_win = (0, 0);
                }
            }
            // C-mixture profileGibbs K/S + exchGibbs K adaptation (ports of MixProfileOperator.adapt /
            // MixExchOperator.adapt — IDENTICAL arithmetic to the GTR freq/exch adapt above).
            if let Some(cm) = self.cmixture.as_mut() {
                // profileGibbs: S → 30% accept EVERY adapt; K → throughput hill-climb every 4th (clamp 2..A).
                let (pp, pa) = cm.adapt.profile_win;
                if pp > 0 {
                    let rate = pa as f64 / pp as f64;
                    cm.adapt.profile_s = (cm.adapt.profile_s * (0.4 * (0.30 - rate)).dexp()).clamp(2.0, 5000.0);
                    cm.adapt.profile_n_adapt += 1;
                    if cm.adapt.profile_n_adapt % 4 == 0 {
                        let tput = cm.adapt.profile_k as f64 * rate;
                        if tput < cm.adapt.profile_last_tput {
                            cm.adapt.profile_k_dir = -cm.adapt.profile_k_dir;
                        }
                        let a = cm.cfg.a as i64;
                        cm.adapt.profile_k = (cm.adapt.profile_k as i64 + cm.adapt.profile_k_dir).clamp(2, a.max(2)) as usize;
                        cm.adapt.profile_last_tput = tput;
                    }
                    cm.adapt.profile_win = (0, 0);
                }
                // exchGibbs: K → 30% accept EVERY adapt (clamp 1..numPairs; `f64::round` == JS Math.round here).
                let (ep, ea) = cm.adapt.exch_win;
                if ep > 0 {
                    let rate = ea as f64 / ep as f64;
                    let num_pairs = (cm.cfg.a * (cm.cfg.a.saturating_sub(1)) / 2).max(1) as i64;
                    cm.adapt.exch_k = ((cm.adapt.exch_k as f64 * (0.5 * (rate - 0.30)).dexp()).round() as i64)
                        .clamp(1, num_pairs) as usize;
                    cm.adapt.exch_win = (0, 0);
                }
            }
            // MixDom train adapt (ports of MixDomFreqOperator/MixDomExchOperator/MixDomIndelSlide.adapt):
            // freq S+K IDENTICAL to the GTR freq adapt; exch K IDENTICAL to the GTR exch adapt; the two
            // indel slides' σ IDENTICAL to the indel-rate adapt (clamp 1e-3..5).  Each op adapts its own
            // state (order-independent).  nu/kappaMain do NOT adapt.
            if let Some(md) = self.mixdom_term.as_mut() {
                let a = md.sampled.params.a;
                let (fp, fa) = md.adapt.train_window[0];
                if fp > 0 {
                    let rate = fa as f64 / fp as f64;
                    md.adapt.freq_s = (md.adapt.freq_s * (0.4 * (0.30 - rate)).dexp()).clamp(2.0, 5000.0);
                    md.adapt.freq_nadapt += 1;
                    if md.adapt.freq_nadapt % 4 == 0 {
                        let tput = md.adapt.freq_k as f64 * rate;
                        if tput < md.adapt.freq_last_tput {
                            md.adapt.freq_kdir = -md.adapt.freq_kdir;
                        }
                        md.adapt.freq_k = (md.adapt.freq_k as i64 + md.adapt.freq_kdir).clamp(2, (a as i64).max(2)) as usize;
                        md.adapt.freq_last_tput = tput;
                    }
                    md.adapt.train_window[0] = (0, 0);
                }
                let (ep, ea) = md.adapt.train_window[1];
                if ep > 0 {
                    let rate = ea as f64 / ep as f64;
                    let n_exch = (a * a.saturating_sub(1) / 2).max(1) as i64;
                    md.adapt.exch_k = ((md.adapt.exch_k as f64 * (0.5 * (rate - 0.30)).dexp()).round() as i64).clamp(1, n_exch) as usize;
                    md.adapt.train_window[1] = (0, 0);
                }
                let (kp, ka) = md.adapt.train_window[2];
                if kp > 0 {
                    let rate = ka as f64 / kp as f64;
                    md.adapt.kappa_sigma = (md.adapt.kappa_sigma * (rate - 0.44).dexp()).clamp(1e-3, 5.0);
                    md.adapt.train_window[2] = (0, 0);
                }
                let (rp, ra) = md.adapt.train_window[3];
                if rp > 0 {
                    let rate = ra as f64 / rp as f64;
                    md.adapt.rate_sigma = (md.adapt.rate_sigma * (rate - 0.44).dexp()).clamp(1e-3, 5.0);
                    md.adapt.train_window[3] = (0, 0);
                }
            }
            // CO-4 Tier B: the GUARDED scalar log-slides (`LogSlideOperator.adapt` guards `if(!isBurnIn) return`)
            // adapt ONLY during burn-in — `logσ += (1/√(iter+2))·(acc − 0.44)` (Robbins-Monro, target 0.44, NO
            // clamp; `1/√(iter+2)` = TS `1/√(args.iter+1)` with `args.iter = loopIter+1`).  The window is reset
            // at EVERY boundary for proposed>0 (TS resets `w=(0,0)` after the — possibly no-op — adapt call),
            // so past-burn-in the frozen `logσ` ⇒ the propose reads a frozen σ.  Keyed by move code == the
            // propose-site axis.  This whole loop is inert at burnIn=0 (adapt gated out) ⇒ byte-identical.
            let guarded_codes: Vec<usize> = self.guarded_window.keys().copied().collect();
            for code in guarded_codes {
                let (proposed, accepted) = self.guarded_window[&code];
                if proposed == 0 {
                    continue; // ts: `if (w.proposed === 0) continue;`
                }
                if iter < burn_in {
                    let rate = accepted as f64 / proposed as f64;
                    let lr = 1.0 / ((iter + 2) as f64).sqrt();
                    if let Some(ls) = self.guarded_log_sigma.get_mut(&code) {
                        *ls += lr * (rate - 0.44);
                    }
                }
                self.guarded_window.insert(code, (0, 0));
            }
        }
        self.iter += 1;
        out
    }

    /// The move dispatch: one move-SELECTION draw `rng()·total` accumulated in `selectMove` order
    /// (core moves — treeScale before branchSlide — THEN term-ops in declaration order: the 3 indel
    /// slides κ, rate, r), the selected move's proposal draws, then the accept draw.  Mutates the
    /// resident state in place (accept) or reverts.  Returns `(move_type, logHR, accepted)`.  The
    /// indel slides read the per-axis adaptive `indel_sigma`; [`Self::step`] does the window/adapt.
    pub(crate) fn run_move(&mut self) -> (u8, f64, bool) {
        let EngineState {
            branch_pick, history, rng, q, pi, scorer_q, scorer_pi, final_target, lambda, mu, r, cur_ll, log_scale_bound, w_tree_scale, w_branch_slide, bl_prior_rate, indel, w_align_branch, w_align_node, w_align_subtree, subtree_expansion_prob, w_prune_graft, w_reattach_mtm, reattach_k, pendant_sigma, attach_likelihood, w_batch_reattach, bmtr_candidates, bmtr_external_carried, bmtr_reach, bmtr_realign, bmtr_beta, w_nni, w_nnia, realign_only_when_necessary, band_width, minimal_realign_envelope, minimal_env_flank_erode, w_prune_graft_align, spra_realign_only, spra_minimal_env, w_slide_node, w_slide_node_align, slide_reach, slide_decay, w_slice_branch, slice_width, slice_steps, w_resample_ancestral, ancestral_resident, ancestral_onhp, local_envelope, adapt: _, indel_off, mixfrag, mixfrag_sample, mixfrag_sigma, mixfrag_window: _, caps, indel_sigma, iter: _, indel_window: _, sub, gtr, gy94, raser, mutsel, site_omega, branch_omega, branch_site_omega, mutsel_sites, cat, partition, cmixture, tkfdp, site_nu, thinning: _, burn_in_iters: _, record_sampled: _, record_state_keys: _, record_proposals: _, record_per_iter: _, target_ess: _, ess_metric: _, ess_check_interval: _, ess_min_samples: _, ess_also_compute_alignment: _, obs_table, scorer_table, mode2, mixdom_term, trait_model, summed_out, guarded_log_sigma, guarded_window: _, t_sub: _, t_indel, base_memo,
        } = self;
        let caps = *caps;
        let (reattach_k, pendant_sigma) = (*reattach_k, *pendant_sigma);
        let attach_likelihood = *attach_likelihood;
        // BMTR (MT=116): copy the five scalar fields by value (external_carried/realign bool, reach/beta f64).
        let (w_batch_reattach, bmtr_candidates, bmtr_external_carried, bmtr_reach, bmtr_realign, bmtr_beta) =
            (*w_batch_reattach, *bmtr_candidates, *bmtr_external_carried, *bmtr_reach, *bmtr_realign, *bmtr_beta);
        let (w_nni, w_nnia) = (*w_nni, *w_nnia);
        let realign_only_when_necessary = *realign_only_when_necessary;
        let band_width = *band_width;
        let minimal_realign_envelope = *minimal_realign_envelope;
        let minimal_env_flank_erode = *minimal_env_flank_erode;
        // §X5 (the four CLI-flag moves): weights + SPRA's own flags + the distance-attach + slice params.
        let (w_prune_graft_align, w_slide_node, w_slide_node_align) = (*w_prune_graft_align, *w_slide_node, *w_slide_node_align);
        let (spra_realign_only, spra_minimal_env) = (*spra_realign_only, *spra_minimal_env);
        let (slide_reach, slide_decay) = (*slide_reach, *slide_decay);
        let (w_slice_branch, slice_width, slice_steps) = (*w_slice_branch, *slice_width, *slice_steps);
        let w_resample_ancestral = *w_resample_ancestral; // §A7 ancestral Gibbs weight (ancestral_resident stays &mut)
        let local_envelope = *local_envelope;
        let indel_h = indel.map(|c| (c.h, c.kappa_max));
        let (w_kappa, w_rate, w_r) = match indel {
            Some(c) => (c.w_kappa, c.w_rate, c.w_r),
            None => (0.0, 0.0, 0.0),
        };
        // Substitution model: `sub_snap` (Copy) is the CURRENT mixture state (read by every move's logSub +
        // the folded +I/+Γ priors); the param arms below mutate the resident `sub` (&mut) on accept.  The
        // +I/+Γ term-ops (pInvSlide/alphaSlide) contribute to the pool by term PRESENCE (like the indel
        // slides), regardless of weight — matching the TS `terms[]`→`termOps` pooling.
        let sub_snap = *sub;
        let (has_pinv, has_alpha, w_pinv, w_alpha) = match sub_snap.moves {
            Some(sm) => (sm.has_invariable, sm.has_gamma, sm.w_pinv, sm.w_alpha),
            None => (false, false, 0.0, 0.0),
        };
        // GTR term-ops: exchBlockGibbs (pool order FIRST — the gtr term's operator[0]) then freqBlockGibbs.
        // Present ⟺ the gtr term is in `terms[]` (both ops pooled regardless of weight).
        let (has_gtr, w_exch, w_freq) = match gtr {
            Some(gm) => (true, gm.cfg.w_exch, gm.cfg.w_freq),
            None => (false, 0.0, 0.0),
        };
        // GY94 term-ops: omegaSlide (pool order FIRST — the goldman-yang term's operator[0]) then
        // kappaSlide (only when sample_kappa).  Present ⟺ the goldman-yang term is in `terms[]`.
        let (has_gy94, w_omega, w_kappa_gy, sample_kappa_gy) = match gy94 {
            Some(gy) => (true, gy.cfg.w_omega, if gy.cfg.sample_kappa { gy.cfg.w_kappa } else { 0.0 }, gy.cfg.sample_kappa),
            None => (false, 0.0, 0.0, false),
        };
        // RASER term-ops (`--sample-raser`, mutually exclusive with GY94): nuSlide (pool order FIRST —
        // the raser term's operator[0]) then alphaSlide (only when sample_alpha).  Present ⟺ the raser
        // term is in `terms[]`.  Codes 59 (nuSlide) / 60 (alphaSlide), above the Mode-2 range (≤58).
        let (has_raser, w_nu_r, w_alpha_r, sample_alpha_r) = match raser {
            Some(rs) => (true, rs.cfg.w_nu, if rs.cfg.sample_alpha { rs.cfg.w_alpha } else { 0.0 }, rs.cfg.sample_alpha),
            None => (false, 0.0, 0.0, false),
        };
        // MutSel term-ops (`--sample-mutsel`, mutually exclusive with GY94/GTR/RASER): fitnessSlide (pool
        // order FIRST — the mutsel term's operator[0]) then kappaSlide (only when sample_kappa).  Codes
        // 63 (fitnessSlide) / 64 (kappaSlide).
        let (has_mutsel, w_fit_m, w_kappa_m, sample_kappa_m) = match mutsel {
            Some(ms) => (true, ms.cfg.w_fitness, if ms.cfg.sample_kappa { ms.cfg.w_kappa } else { 0.0 }, ms.cfg.sample_kappa),
            None => (false, 0.0, 0.0, false),
        };
        // codon-site-ω term-ops (`--sample-site-omega`, subst owner, mutually exclusive with GY94/GTR/
        // RASER/MutSel): reassignGibbs (pool order FIRST — the term's operator[0]) then weightGibbs.  Both
        // are `kind:'gibbs'`, but the runner reports `logHR = Δll + Δprior` in the trace (mcmc-runner.ts:4503
        // sets `p.logHR = logAccept` before the deterministic-accept kernelAccept).  Codes 65/66.
        let (has_site_omega, w_reassign_so, w_weight_so) = match site_omega {
            Some(rs) => (true, rs.cfg.w_reassign, rs.cfg.w_weight),
            None => (false, 0.0, 0.0),
        };
        // RASER per-site ν term-ops (`--sample-raser-persite`, subst owner, twin of codon-site-ω): reassignGibbs
        // (pool order FIRST — the raserPerSitePrior term's operator[0]) then weightGibbs.  Both `kind:'gibbs'`;
        // the runner reports `logHR = Δll + Δprior` in the trace.  Codes 112 (reassignGibbs) / 113 (weightGibbs).
        let (has_site_nu, w_reassign_sn, w_weight_sn) = match site_nu {
            Some(rs) => (true, rs.cfg.w_reassign, rs.cfg.w_weight),
            None => (false, 0.0, 0.0),
        };
        // branch-ω term-ops (`--branch-omega`, subst owner): C `ClassOmegaSlide` ops (omegaSlide0..C-1), each
        // a `kind:'mh'` multiplicative log-space RW with the SAME selection weight `w_omega`.  Codes 67..67+C.
        let (has_branch_omega, w_bo, c_bo) = match branch_omega {
            Some(rs) => (true, rs.cfg.w_omega, rs.c()),
            None => (false, 0.0, 0usize),
        };
        // branch-site-ω term-ops (`--branch-site-omega`, subst owner): reassignGibbs(71) + weightGibbs(72) +
        // omega0Slide(73) + omega2Slide(74), in the term's operator[] order.
        let (has_branch_site, w_reassign_bs, w_weight_bs, w_omega0_bs, w_omega2_bs) = match branch_site_omega {
            Some(rs) => (true, rs.cfg.w_reassign, rs.cfg.w_weight, rs.cfg.w_omega0, rs.cfg.w_omega2),
            None => (false, 0.0, 0.0, 0.0, 0.0),
        };
        // MutSel-sites term-ops (`--sample-mutsel-sites`, subst owner): reassignGibbs(75) + weightGibbs(76) +
        // fitnessSlide(77), in the mutSelSites term's operator[0..2] order.
        let (has_mutsel_sites, w_reassign_ms, w_weight_ms, w_fitness_ms) = match mutsel_sites {
            Some(rs) => (true, rs.cfg.w_reassign, rs.cfg.w_weight, rs.cfg.w_fitness),
            None => (false, 0.0, 0.0, 0.0),
        };
        // CAT term-ops (`--sample-cat`, subst owner): reassignGibbs(78) + alphaZSlice(79) + profileSlide(80)
        // [+ (CAT-GTR) rhoSlide(81)], in the catPoissonPrior operator[] order.  (profileInformed is default-off
        // ⇒ absent from the pool.)  reassign/alpha arms land in slices 3/4 (unreachable until then — w=0-gated).
        let (has_cat, w_reassign_cat, w_alpha_cat, w_profile_cat, w_profile_informed_cat, w_rho_cat, cat_is_gtr) = match cat {
            Some(rs) => (true, rs.cfg.w_reassign, rs.cfg.w_alpha, rs.cfg.w_profile, rs.cfg.w_profile_informed, rs.cfg.w_rho, rs.sampled.rho.is_some()),
            None => (false, 0.0, 0.0, 0.0, 0.0, 0.0, false),
        };
        // Partition term-ops (`--partition`): rateSlide(82) [+ (unlinked-gtr) freqSlide(83) + exchSlide(84)],
        // in the partitionRatePrior operator[] order.  All Dirichlet-RW MH (the CAT profile/rho-slide pattern).
        let (has_part, w_rate_part, w_freq_part, w_exch_part, part_unlinked) = match partition {
            Some(rs) => (true, rs.cfg.w_rate, rs.cfg.w_freq, rs.cfg.w_exch, rs.cfg.unlinked),
            None => (false, 0.0, 0.0, 0.0, false),
        };
        // C-mixture term-ops (`--sample-cmixture`): mixWeightGibbs(85), mixProfileGibbs(86), mixExchGibbs(87),
        // in the cMixtureBlockGibbsPrior operator[] order (weights, profiles, exch; exch default weight 0).
        let (has_cmix, w_weight_cm, w_profile_cm, w_exch_cm) = match cmixture {
            Some(rs) => (true, rs.cfg.w_weight, rs.cfg.w_profile, rs.cfg.w_exch),
            None => (false, 0.0, 0.0, 0.0),
        };
        // MixDom (`--sample-mixdom`) term-ops: resampleOrdering(88) + the slice-4 train moves freq(89)/
        // exch(90)/indelKappa(91)/indelRate(92)/nu(93)/kappaMain(94), in the mixdomTrainTarget operator[]
        // order.  0 ⇒ absent.  The align/branch-length arms are MixDom variants in the core-move dispatch.
        let (w_resample, w_mix_freq, w_mix_exch, w_mix_ik, w_mix_ir, w_mix_nu, w_mix_km) = mixdom_term
            .as_ref()
            .map_or((0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0), |md| {
                (md.cfg.w_resample, md.cfg.w_freq, md.cfg.w_exch, md.cfg.w_indel_kappa, md.cfg.w_indel_rate, md.cfg.w_nu, md.cfg.w_kappa_main)
            });
        // The active substitution-OWNER prior term NOT already in engine_prior (site-ω / branch-ω / mutsel /
        // raser; GY94 & GTR ride in engine_prior) — Cluster A's single `owner_log_prior` tag dispatch, shared
        // with `log_prior_full`.  CONSTANT under a branch-length move ⇒ threaded into
        // apply_score_accept's cur/new prior so it cancels the runner's full-sumPrior diff bit-exactly
        // (Finding 1).  Computed once (current state; term-op arms compute their own cur/new).  0 ⇒ byte-identical.
        // Cluster A: the resident per-column/per-branch/cluster owners as ONE `Copy` descriptor.  Every
        // substitution-factor dispatch in this fn reads it (`sub_owner.sub_factor(q, pi, mix)`), replacing
        // the nine positional `Option<&…>` arguments that were re-spelled at each site.  `gtr`/`gy94`/
        // `raser`/`mutsel` are absent by design — they own the generator by MUTATING `q`, so `Folded{q,pi}`
        // already is their factor (hence `owner_log_prior`'s separate mutsel/raser arguments).
        let sub_owner = SubOwnerRef {
            site_omega: site_omega.as_ref(),
            branch_omega: branch_omega.as_ref(),
            branch_site_omega: branch_site_omega.as_ref(),
            mutsel_sites: mutsel_sites.as_ref(),
            cat: cat.as_ref(),
            partition: partition.as_ref(),
            cmixture: cmixture.as_ref(),
            tkfdp: tkfdp.as_ref(),
            site_nu: site_nu.as_ref(),
        };
        let owner_prior: f64 = owner_log_prior(&sub_owner, mutsel.as_ref(), raser.as_ref(), history);
        // MixFrag mixture param prior (`--sample-mixfrag`): fold the CURRENT-mixture prior into `owner_prior`
        // so it rides in EVERY arm's `engine_prior + owner_prior` cur/new (constant across a non-mixfrag move
        // ⇒ cancels; the two mixfrag slides below swap it to the PROPOSED mixture's prior in new_prior).  0
        // when not sampling ⇒ byte-identical.  (MixFrag is the INDEL factor — orthogonal to the sub `owner_prior`
        // chain above; co-active with a sub owner just sums the two constants.)
        let mixfrag_prior_cur: f64 = match (mixfrag.as_ref(), mixfrag_sample.as_ref()) {
            (Some(mf), Some(cfg)) => mixfrag_log_prior(mf, cfg.weight_conc),
            _ => 0.0,
        };
        // T2.6: the SUB-OWNER prior ALONE (pre-mixfrag) — the topology movers' `owner_prior_const` (the
        // reattach-weight Class-E fold).  Captured BEFORE the mixfrag shadow so it reproduces reattachMtm's
        // existing `mutsel`-term value bit-for-bit (no mixfrag) and extends it to RASER.
        let sub_owner_prior = owner_prior;
        let owner_prior = owner_prior + mixfrag_prior_cur;
        // The CURRENT GY94 prior args (Copy) — reused by every arm whose ω/κ are unchanged (indel/+I/+Γ/
        // treeScale/branchSlide + the topology weight sites); the ω/κ arms build their own cur/new tuples.
        let gy94_args: Gy94PriorArgs = gy94
            .as_ref()
            .map(|gy| (gy.sampled.omega, gy.sampled.kappa, gy.prior.omega_shape, gy.prior.omega_rate, gy.prior.kappa_shape, gy.prior.kappa_rate, gy.cfg.sample_kappa));
        // The GTR exch/freq prior args — threaded into the topology movers' reattach-WEIGHT priors so each
        // K-trial's prior_prime/prior_hist carries the (constant) GTR prior exactly as TS's flat priorLogProb
        // does.  Dropping it (gtr=None) cancels in the ∝W SELECTION (logSumExp max-subtraction removes the
        // constant) but NOT in the accept log-ratio `(gtr+a)−(gtr+b)` ⇒ a ULP under --gtr (#89B, prior-sum
        // class of #83/#88).  None for a non-GTR chain ⇒ byte-identical.
        let ga: GtrPriorArgs = gtr.as_ref().map(|gm| (gm.sampled.exch.as_slice(), gm.sampled.freq.as_slice(), gm.prior.a_rho, gm.prior.b_rho, gm.prior.a_pi));
        // The RESIDENT param-family prior subtotal (engine_prior + owner + mixdom) — the accumulation SEED a
        // MODE-2 move folds the dated terms onto (`mode2_log_prior_onto`), so the engine reproduces TS's flat
        // `sumPrior = ((paramPrior + treePrior) + clock + …)` for the dated move's accept (the params are
        // CONSTANT across a dated move ⇒ this resident value seeds BOTH its cur and new prior).  The param
        // ARMS instead fold the (constant) mode2 onto THEIR changing param subtotal via `full_prior_from_param`.
        // Mode-1 (mode2 == None) never reads this.  See `full_prior_from_param` for why the per-family delta
        // diverges ~1e-14 in a combined chain.
        let param_prior_const: f64 = {
            let ga_r = gtr.as_ref().map(|gm| (gm.sampled.exch.as_slice(), gm.sampled.freq.as_slice(), gm.prior.a_rho, gm.prior.b_rho, gm.prior.a_pi));
            let mixdom_prior_r = mixdom_term.as_ref().map_or(0.0, mixdom_param_prior);
            // CLI order: substitution/indel (NO bl) + owner + mixdom.  The branch-length prior is NOT baked
            // here: in Mode-2 a dated move DERIVES new branch lengths, so a pre-baked bl-prior would be STALE
            // for the proposed state (the dated move's bl-prior delta would read 0, where TS's flat sumPrior
            // sees the fresh derived lengths — a multi-NAT accept error, task #83 stale-bl fix).  Instead the
            // bl-prior is appended FRESH on the CURRENT history at every dated accept-arm fold below, i.e.
            // `full_prior_from_param(param_prior_const, *bl_prior_rate, trait_c, history, mode2.as_ref())` —
            // which reads the OLD derived lengths for cur (pre-derive) and the NEW ones for new (post-derive).
            // ★ W6.A-9 routed the 72 dated arms in this file (78 repo-wide) through that ONE helper; they used to spell its body inline as
            // `mode2_log_prior_onto(param_prior_const + log_bl_prior(…), mode2.as_ref().unwrap(), …)`, which is
            // the SAME float ops in the SAME order (⇒ bit-neutral) but was a second place the CLI fold order
            // had to be kept in step — and it was the place `trait_c` would have had to be added twice.
            // ⚠ The inline form `unwrap()`ed `mode2`; the helper takes an `Option` and returns `p` unfolded
            // on `None`.  That is NOT a silenced failure (T-17): every one of these arms is a DATED op code,
            // only ever pushed when `mode2` is `Some`, and each arm separately `unwrap()`s `mode2` for the
            // state it then mutates — so a `None` still panics, two lines later, in the same arm.
            // Bit-identical to the old baked form for Mode-1 and for every non-bl-changing dated move (history
            // unchanged ⇒ fresh == baked ⇒ cancels); fixes the bl-changing dated moves.
            engine_prior(history, *lambda, *mu, *r, None, indel_h, sub_snap, ga_r, gy94_args) + owner_prior + mixdom_prior_r
        };
        // ★ W6.A-9 (T0.1 / #101): the §A5 trait PRIOR scalar, bound ONCE per move and threaded into every
        // accept arm's `full_prior_from_param`, which folds it AFTER bl and BEFORE the dated terms — the
        // reference's registration order (`exponentialBranchLength` :1220, `traitCTMC` :1240).
        // ⛔ It is NOT part of `param_prior_const`: that subtotal is everything BEFORE bl, and trait comes
        // after.  Folding it in there would reproduce the very mis-position this row fixes.
        // ⚠ `trait_prior` is history-INDEPENDENT, so it cancels analytically in `new − cur` — but a shared
        // addend changes the f64 fold SEED, so omitting it diverged 3.553e-15 from TS's flat `sumPrior`
        // whenever a SECOND prior family (bl / indel / gtr) was co-active (the Class-E pattern).
        let trait_c = trait_model.as_ref().map_or(0.0, trait_prior);
        // The dated HELPERS (time_valid_slide/fbd_sa, codes 54/55/56) take `param_prior_const` + `bl_rate`
        // directly and fold the bl-prior FRESH on each MTM-candidate history (its own derived lengths), the
        // same stale-bl fix as the common dated slides.
        // The align/reattach/nni PROPOSAL + attach scorer runs over `params.sub` = TS's
        // `tkf92ParamsFromState(currentExtra, config.params).sub`.  A GY94 / MutSel / RASER factor-OVERRIDE
        // touches the TARGET factor ONLY (raserPrior/mutSelPrior/goldmanYangKaKsPrior register a
        // `likelihoodFactorOverride` and do NOT set `params.sub`), so `params.sub` stays the BASE input
        // (`scorer_q`, A-dim); GTR (`gtr.*`) / +Γ (`mix.*`) are FOLDED into `params.sub` by
        // `tkf92ParamsFromState`, so it is the CURRENT resident generator (`q`, rebuilt on accept).  Hence the
        // proposal scorer = base for an override, else current.  (The TARGET `new_ll` inside each move always
        // uses the current `q`.)  CO-2 RASER is the critical case: its resident `q` is the m·A COMPOUND, so
        // using `q` here would peel an m·A generator against the base-A `prop_table` (`scorer_table`) ⇒ an
        // out-of-bounds/garbage proposal profile and a multi-nat logHR divergence from TS's base-A AlignNodes.
        // For DNA/protein/base and +Γ (base generator not sampled) `scorer_q == q`, so this is a no-op there.
        // T2.2 `--final-target`: the PROPOSAL (realign emission + carried-CLV attach selection) uses the `-m`
        // base generator (`scorer_q`), while `q` carries the SWAPPED accept/weight target.  So force the
        // proposal onto `scorer_q` when final_target is set — the same branch the factor-override models take.
        let (prop_q, prop_pi): (&[f64], &[f64]) = if gy94.is_some() || mutsel.is_some() || raser.is_some() || *final_target { (scorer_q, scorer_pi) } else { (q, pi) };
        // §A0 Seam 1b: the resident indel factor threaded into the Electric-Monk move-path (pruneGraft/nni
        // targets + the prune_graft_forward weight + treeScale/branchSlide via apply_score_accept), so Inc 1
        // can flip it to ConstantZero.  Holds COPIES of the resident λ/μ/r (== the `r_frag` threaded verbatim
        // through those fns), so an inline `IndelFactor::Rates{lambda,mu,r:r_frag}` and `&indel_factor` are
        // arithmetically identical ⇒ this threading is bit-neutral.  Owned local (no borrow of λ/μ/r), so the
        // param arms below remain free to mutate them.
        // #90D — capture mixfrag-active as a plain bool NOW (no borrow held) so the r-slide weight override
        // below can read it without clashing with the immutable borrow `indel_factor` holds on *mixfrag.
        let has_mixfrag = mixfrag.is_some();
        // Clone the resident mixture into an owned local so `indel_factor`'s Override borrows THAT (not
        // `*mixfrag`), leaving `*mixfrag` free for the mixfrag slides (114/115) to read + mutate AND for the
        // prior / term-axes reads below.  Fixed `--mixfrag` never mutates `*mixfrag` ⇒ the clone is
        // value-identical ⇒ byte-identical; `--sample-mixfrag` mutates `*mixfrag` on accept and the NEXT
        // run_move re-clones (only one move fires per run_move ⇒ no intra-call staleness).
        let mixfrag_cur: Option<crate::models::mixfrag::MixFragMixture> = mixfrag.as_ref().cloned();
        let indel_factor = if let Some(mf) = mixfrag_cur.as_ref() {
            IndelFactor::Override { lambda: *lambda, mu: *mu, mixture: mf, temp_indel: *t_indel }
        } else if *indel_off {
            IndelFactor::ConstantZero
        } else {
            IndelFactor::Rates { lambda: *lambda, mu: *mu, r: *r, temp_indel: *t_indel }
        };
        // INC-O1 (item 6): bundle the run-constant config into ONE MoveCtx (built from the CURRENT resident
        // state each step), passed by `&ctx` to the move fns.  All values are the SAME expressions the call
        // sites passed individually (scorer_q/pi = the base-vs-current prop_q/pi; beta_power = bp), so this is
        // bit-neutral.  `ctx`'s borrows mirror the existing `ga`/`prop_q`/`&indel_factor` whole-arm borrows;
        // NLL ends `ctx` at the last builtin-move arm, before the term-op/param arms that take `gtr.as_mut()`.
        // ★ B3 step 2 — build the two peel SPACES first, then read `MoveCtx`'s generator fields OFF them.
        // The first cut of this wrote `scorer_q: prop_q` next to `SubSpace::new(scorer_q, …)` and the two
        // silently disagreed (see the `spaces` comment below).  Deriving the fields from the spaces makes
        // that divergence unrepresentable — the same "derive, don't validate" discipline this whole seam is
        // about, applied to its own assembly site.
        // ★ B3 step 5 — a FOLDED PROFILE MIXTURE (C-mixture / LG+C) is a THIRD kind of space.
        //
        // TS folds a C-mixture into `params.sub` as a blocky per-class matrix (`factorComposition:
        // 'folded-exclusive'`), so BOTH of TS's peels see per-class `(Q_c, π^(c))`: the align/attachment
        // PROPOSAL and the reattach/SPR/nni WEIGHT.  The engine's resident `q`/`pi` stay at the BASE here
        // (a profile mixture is not expressible as one A×A matrix — that inexpressibility is what made the
        // native CLI narrow `--sample-cmixture` to fixed topology + fixed alignment), and only the ACCEPT
        // target was correct, via `SubFactor::CMixture`.  Binding the profile onto the SPACES puts the
        // per-class generators into the proposal and the weight too, which is what the widening needs.
        //
        // ⛔ The wire recipe is MEASURED, not derived: RAW per-class `class_q` (`class_qs()` — which
        // returns the loaded raw Q when present and otherwise rebuilds `build_gtr_q(ρ, π^(c))`, exactly as
        // TS does on each tier) and the RAW slot `weights` (NOT a renormalised `class_weight(c)`).  The
        // `build_gtr_q` round-trip on a LOADED lg-c10 is ~3.7e-7 off, not a ULP.
        //
        // Owned locals so `ctx`'s borrows outlive the `MoveCtx`; `None` for every non-cmixture chain ⇒
        // `SubSpace::new` ⇒ byte-identical.
        //
        // ⛔ `tkfdp.is_none()` is LOAD-BEARING, not defensive.  A `--sample-tkfdp` chain ALSO carries a
        // `CMixtureResident` (`commands/mcmc.rs` reuses the C-mixture loader to seed TKF-DP's base profile
        // VOCABULARY, with the cmixture move weights zeroed), but there the profile mixture is NOT the
        // substitution generator — TKF-DP's own `SubFactor::TkfDp` combines that vocabulary with the
        // column partition + Potts field.  Building profile spaces for it would silently hand a
        // profile-mixture peel to a chain whose target is a different factor.  Today that is unreachable
        // (TKF-DP's `OWNER_CAPS` row is FIXED-alignment + FIXED-topology, so no consumer of these spaces
        // runs) — but "safe by refusal" is the fragile kind of safe, so the distinction is made here where
        // it is a property of the code rather than of a guard somewhere else.
        let cmix_classes: Option<(Vec<Vec<f64>>, &[Vec<f64>], &[f64])> =
            profile_mixture_owner(cmixture.as_ref(), tkfdp.is_some())
                .map(|rs| (rs.class_qs(), rs.sampled.frequencies.as_slice(), rs.sampled.weights.as_slice()));
        let cmix_profile: Option<ProfileMix> = cmix_classes
            .as_ref()
            .map(|(cq, cpi, w)| ProfileMix { class_q: cq.as_slice(), class_pi: cpi, weights: w });
        let (target_space, prop_space) = match cmix_profile {
            Some(pm) => (
                SubSpace::profile(q, pi, sub_snap.mix, obs_table, pm),
                SubSpace::profile(prop_q, prop_pi, sub_snap.mix, scorer_table, pm),
            ),
            None => (
                SubSpace::new(q, pi, sub_snap.mix, obs_table),
                SubSpace::new(prop_q, prop_pi, sub_snap.mix, scorer_table),
            ),
        };
        let ctx = MoveCtx {
            branch_pick: *branch_pick,
            q: target_space.q(),
            pi: target_space.pi(),
            lambda: *lambda,
            mu: *mu,
            r_frag: *r,
            bl_prior_rate: *bl_prior_rate,
            indel_h,
            sub: sub_snap,
            gtr: ga,
            gy94: gy94_args,
            caps,
            attach_likelihood,
            // ★ B3 step 2 — the ONE place the target/proposal peel SPACES are assembled, each binding a
            // generator to the observation table that addresses ITS augmented space.  The TARGET space is
            // the resident generator (`q`/`pi` — the m·A compound for a RASER / site_nu chain) with
            // `obs_table` (the m·A leaf-broadcast CSR there, base-A otherwise); the PROPOSAL space is
            // `prop_q`/`prop_pi` — the base-vs-current SELECTION decided just above, NOT the raw
            // `scorer_q` — with the base-A `scorer_table` the align/realign and attachment proposals peel
            // against.  Cluster D assigned the two TABLE roles here; folding the generator in means a
            // downstream call cannot take a correctly-roled table and re-pair it with the wrong `q`/`pi` —
            // which is exactly what the three fixed crossings did.
            //
            // ⛔ `prop_q`/`prop_pi`, NOT `scorer_q`/`scorer_pi`.  `MoveCtx.scorer_q` IS `prop_q` (the field
            // keeps the old name), so every move fn's destructured `scorer_q` / `scorer_pi: prop_pi` has
            // always been the SELECTION.  Building the proposal space from the raw `scorer_q` instead would
            // silently peel the `-m` BASE generator wherever the selection says CURRENT (any non-override,
            // non-final-target chain) — a real numeric change for `--gtr`, whose resident `q` is rebuilt
            // from the sampled exch/freq while `scorer_q` stays the input base.
            spaces: PeelSpaces::new(target_space, prop_space),
            indel_factor: &indel_factor,
            band_width,
            param_prior_const,
            owner_prior_const: sub_owner_prior,
            trait_ref: trait_model.as_ref(),
            // Cluster A: the owner descriptor the move fns dispatch their TARGET factor through.  `cat` /
            // `branch_site_omega` are zeroed because the realign arms below take them as `&mut` and divert
            // to a bespoke `*_realign_fold` whose base factor is the DECOUPLED base by design; `tkfdp` is
            // zeroed because it declares NO move restrictions (`engine/move_classes.rs` has no row for it),
            // so routing it here would change which factor a `--sample-tkfdp` realign/topology `cur_ll`
            // refresh scores — a named latent gap (its `cur_ll` is the TkfDp factor while a realign's
            // `new_ll` is the base fold), NOT something this byte-neutral restructuring may alter.
            // Constructed FIELD-BY-FIELD (not `..sub_owner`): `SubOwnerRef` has a single lifetime
            // parameter, so spreading the full descriptor would unify `cat`/`branch_site_omega`'s shared
            // borrows into the ctx's region and collide with the `cat.as_mut()` / `branch_site_omega.as_mut()`
            // realign arms below.
            sub_owner: SubOwnerRef {
                site_omega: site_omega.as_ref(),
                branch_omega: branch_omega.as_ref(),
                mutsel_sites: mutsel_sites.as_ref(),
                partition: partition.as_ref(),
                cmixture: cmixture.as_ref(),
                site_nu: site_nu.as_ref(),
                cat: None,
                branch_site_omega: None,
                tkfdp: None,
            },
            final_target: *final_target,
        };
        // Mode-2 dated term-ops: present ⟺ the chain is Mode-2 (mode2 = Some).  Pool order (TS
        // priorTerms = [coalescent, strictClock, timeTreeMovesTerm, timeTreeRateMovesTerm]):
        // coalescent.NeGibbs(18, only when sample_ne) FIRST, then nodeHeightSlide(19) / timesScaling(20)
        // / rootHeightSlide(21) (timeTreeMovesTerm), then upDown(22) (timeTreeRateMovesTerm).
        // (The per-op Mode-2 move weights — tree-prior-op / node-height / times-scaling / root-height /
        // up-down / clock-slide / clock-swap / tip-date — are read DIRECTLY off `m2.w_*` where the
        // selection pool is built below, e.g. `if m2.w_node_height > 0.0 { term_axes.push(...) }`; an
        // earlier up-front destructure of all eight was dead (superseded by those direct reads) + removed.)
        // Dated-topology moves (Mode-2, UCLN only): timeValidSlideMtm (wTVSM) + timeValidSlide (wTVS).
        // Both require the per-branch UCLN rates to resample the created pendant ⇒ guarded on `m2.ucln`
        // (under a strict clock TS refuses these weights upfront; the engine never sets them there).
        let (m2_tvsm, m2_tvs): (f64, f64) = match mode2.as_ref() {
            Some(m2) if m2.ucln => (m2.w_time_valid_slide_mtm, m2.w_time_valid_slide),
            _ => (0.0, 0.0),
        };
        // #89C — build the term-op SELECTION POOL `term_axes` BEFORE `total`, so the normalizer is
        // `builtins + Σ(term_axes)` with the term-op mass summed as ONE separate left-fold from 0.0 —
        // STRUCTURALLY identical to TS `selectMove`'s `totalWeight = <builtins fold> + wTermOps`, where
        // `wTermOps = termOps.reduce((s,{weight}) => s + weight, 0)` (mcmc-runner.ts).  Folding the term-ops
        // INLINE into the builtin fold (`((B + t0) + t1) + …`) is a DIFFERENT f64 sum than `B + (0 + t0 + t1
        // + …)` under FRACTIONAL move weights (`--class-weight-*` / calibrate-weights); integer weights are
        // order/grouping-invariant, so every integer gate passed yet `rng*total` could land in a different
        // selection bin than TS ⇒ selection desync.  Summing the pool via `.sum()` (fold from 0.0, in the
        // SAME push order the walk below consumes) ALSO fixes the latent branch-ω `w_bo * c_bo` multiply
        // (the walk + TS reduce use repeated additions `w_bo + w_bo + …`, which differ for fractional w_bo).
        // The pool push order IS the CLI priorTerms REGISTRATION order (run-analysis.ts) — NOT the historical
        // port order: the CLI registers gtr(589) → gamma/α(595) → invariable/p_inv(600) → indel(624) →
        // owners(~720) → [mode-2 treePrior/clock/tipDate], so the TS `selectMove` pool (a flat `for term in
        // priorTerms: for op in term.operators` sweep) is [gtr.exch(14), gtr.freq(15), alphaSlide(13),
        // pInvSlide(12), indel κ(2)/rate(3)/r(4), owners…, mode-2…].  A reversed pool maps the same RNG draw
        // to a DIFFERENT op ⇒ selection desync whenever ≥2 of {gtr, gamma, invariable, indel} are co-active
        // (#87).  gtr and the OWNERS are mutually exclusive (both own the generator), so gtr-before-owners is
        // harmless.  Pooling by WEIGHT>0 (a weight-0 op is never selected, rng ∈ [0,1) ⇒ measure-zero
        // fall-through) is bit-identical to TS's presence-pooling for the selection SEQUENCE.
        let mut term_axes: Vec<(u8, f64)> = Vec::new();
        // §A7 ancestral-sequence Gibbs term: resampleAncestral(108).  ★ Pooled FIRST — BEFORE gtr — because
        // that is where the REFERENCE registers it: `ts/run-analysis.ts:632` pushes `summedOutAncestralTerm`
        // into `priorTerms` and the GTR term is pushed at `:650`, AFTER it.  The pool order IS the
        // `selectMove` order, so a reversed pool maps the same RNG draw to a DIFFERENT op.
        //
        // ⛔ **W6.A-2, and the THIRD instance of the term-op PUSH-ORDER class.**  This block used to sit
        // LAST (after the trait ops), carrying the claim *"the standalone term registers after the
        // substitution/indel/tree-prior terms in the CLI priorTerms order; the gate runs it as the SOLE term
        // family ⇒ its pool position is exact"*.  Both halves were wrong in the way that matters: there is
        // no standalone ancestral term reachable from the CLI (`commands/mcmc.rs` sets
        // `w_resample_ancestral` to 1.0 iff `--summed-out-msa`, else 0.0), and *"the gate runs it as the
        // SOLE term family"* is precisely why the position was never TESTED — a one-element pool is
        // order-free, so the claim was unfalsifiable by its own gate.  ✔ MEASURED: with it last,
        // `--summed-out-msa --gtr` diverged native-vs-TS from trace iteration 1 (both tiers exit 0, a
        // ~9.5-nat gap, accept counts 16/40 vs 20/40); moving this one block makes it byte-identical.
        // ★ Moving it is byte-neutral for the §A7 gate for the same reason the old comment gave: that gate
        // pools ONE op, and a single-element pool has no order.
        if w_resample_ancestral > 0.0 {
            term_axes.push((108, w_resample_ancestral));
        }
        if has_gtr {
            // exchBlockGibbs(14) BEFORE freqBlockGibbs(15) — the gtr term's operator[0]/[1] order.
            term_axes.push((14, w_exch));
            term_axes.push((15, w_freq));
        }
        if has_alpha {
            term_axes.push((13, w_alpha));
        }
        if has_pinv {
            term_axes.push((12, w_pinv));
        }
        if indel.is_some() {
            term_axes.push((2, w_kappa));
            term_axes.push((3, w_rate));
            // #90D — MixFrag sets moveWeightOverrides={indelRSlide:0} (ts/substmodels/mixfrag.ts): the base
            // TKF92 fragment-extension `r` is INERT under the fragment-type mixture, so the r-slide's
            // EFFECTIVE weight is 0 (collectMoveWeightOverrides → base=0, mcmc-runner.ts:4174).  TS keeps the
            // op in `termOps` with weight 0 (never selected — rng∈[0,1) ⇒ measure-zero; adds 0 to wTermOps),
            // so push (4, 0.0) when mixfrag owns the indel factor — bit-identical in BOTH the selection walk
            // (acc_w += 0.0 is a no-op) and `total`'s `.sum()`.  κ/rate keep their weights (not overridden).
            // Without this the engine keeps the raw w_r (default 1), so under `--mixfrag --sample-indel` the
            // engine fires the r-slide TS never selects AND `total` carries an extra w_r ⇒ full selection
            // desync from iteration 0.
            let w_r_eff = if has_mixfrag { 0.0 } else { w_r };
            term_axes.push((4, w_r_eff));
        }
        // mixfragExtSlide(114) BEFORE mixfragWeightSlide(115) — the mixfragSamplingTarget operator[0]/[1]
        // order; weight op only when F>=2 (TS `if (F>=2) ops.push(weightOp)`), each only when its weight>0
        // (TS `ops.filter(w>0)`).  POSITION IS LOAD-BEARING (adversarial-review Finding 1): MixFrag is the
        // INDEL-side term and CO-OCCURS with exactly one substitution owner, so unlike the mutually-exclusive
        // owner pools (gy94/raser/mutsel/site_omega/site_nu/…) its pool position is NOT free — TS registers
        // `mixfragSampling` right AFTER the indel term and BEFORE every substitution owner (run-analysis.ts),
        // so push here (after indel 2/3/4, before gy94 16/17 + all later owners).  Pushing it after an owner
        // (as the first cut did) desyncs selectMove for `--sample-mixfrag --sample-{gy-omega,raser,mutsel,
        // site-omega,raser-persite}` (#87/#88 term-op-order class).  `total` picks these up via `term_axes.sum()`.
        if let Some(cfg) = mixfrag_sample {
            let f_mf = mixfrag.as_ref().map(|m| m.exts.len()).unwrap_or(0);
            if cfg.ext_weight > 0.0 {
                term_axes.push((114, cfg.ext_weight));
            }
            if f_mf >= 2 && cfg.weight_weight > 0.0 {
                term_axes.push((115, cfg.weight_weight));
            }
        }
        if has_gy94 {
            // omegaSlide(16) BEFORE kappaSlide(17) — the goldman-yang term's operator[0]/[1] order.
            term_axes.push((16, w_omega));
            if sample_kappa_gy {
                term_axes.push((17, w_kappa_gy));
            }
        }
        if has_raser {
            // nuSlide(59) BEFORE alphaSlide(60) — the raser term's operator[0]/[1] order (mutually
            // exclusive with GY94, so pooled after it is harmless — neither co-occurs).
            term_axes.push((59, w_nu_r));
            if sample_alpha_r {
                term_axes.push((60, w_alpha_r));
            }
        }
        if has_mutsel {
            // fitnessSlide(63) BEFORE kappaSlide(64) — the mutsel term's operator[0]/[1] order (mutually
            // exclusive with GY94/GTR/RASER, so pooling after them is harmless — none co-occur).
            term_axes.push((63, w_fit_m));
            if sample_kappa_m {
                term_axes.push((64, w_kappa_m));
            }
        }
        if has_site_omega {
            // reassignGibbs(65) BEFORE weightGibbs(66) — the codonSiteOmega term's operator[0]/[1] order
            // (subst owner, mutually exclusive with GY94/GTR/RASER/MutSel; pooling after them is harmless).
            term_axes.push((65, w_reassign_so));
            term_axes.push((66, w_weight_so));
        }
        if has_site_nu {
            // reassignGibbs(112) BEFORE weightGibbs(113) — the raserPerSite term's operator[0]/[1] order
            // (subst owner, mutually exclusive with all others; pooling position is harmless).  Pushing into
            // term_axes folds these into `total` automatically (#74 — a new term-op needs BOTH arm + push).
            term_axes.push((112, w_reassign_sn));
            term_axes.push((113, w_weight_sn));
        }
        if has_branch_omega {
            // ClassOmegaSlide 0..C-1 — the branchOmega term's operator[0..C-1] order (one slide per ω-class,
            // each with the same weight `w_omega`).  Codes 67+c (subst owner; pooling after the others is harmless).
            for c in 0..c_bo {
                term_axes.push((67 + c as u8, w_bo));
            }
        }
        if has_branch_site {
            // reassignGibbs(71) → weightGibbs(72) → omega0Slide(73) → omega2Slide(74) — the branchSiteOmega
            // term's operator[0..3] order (subst owner; pooled after the others is harmless — none co-occur).
            term_axes.push((71, w_reassign_bs));
            term_axes.push((72, w_weight_bs));
            term_axes.push((73, w_omega0_bs));
            term_axes.push((74, w_omega2_bs));
        }
        if has_mutsel_sites {
            // reassignGibbs(75) → weightGibbs(76) → fitnessSlide(77) — the mutSelSites term's operator[0..2]
            // order (subst owner; pooled after the others is harmless — none co-occur).
            term_axes.push((75, w_reassign_ms));
            term_axes.push((76, w_weight_ms));
            term_axes.push((77, w_fitness_ms));
        }
        if has_cat {
            // reassignGibbs(78) → alphaZSlice(79) → profileSlide(80) [→ (CAT-GTR) rhoSlide(81)] — the
            // catPoissonPrior operator[] order (subst owner).  reassign/alpha arms are ported in slices 3/4;
            // until then they are w=0-gated in the gate (never selected) and their dispatch arm panics loudly.
            term_axes.push((78, w_reassign_cat));
            term_axes.push((79, w_alpha_cat));
            term_axes.push((80, w_profile_cat));
            // T2.3 data-informed profile move (117) — opt-in; pooled AFTER profileSlide + BEFORE the optional
            // CAT-GTR rhoSlide, matching `cat.ts:296-302` (the operator is registered ONLY when weight>0).
            // weight 0 ⇒ absent from the pool ⇒ the shipped CAT selectMove draw is byte-identical.
            if w_profile_informed_cat > 0.0 {
                term_axes.push((117, w_profile_informed_cat));
            }
            if cat_is_gtr {
                term_axes.push((81, w_rho_cat));
            }
        }
        if has_part {
            // rateSlide(82) [→ (unlinked-gtr) freqSlide(83) → exchSlide(84)] — the partitionRatePrior operator[] order.
            term_axes.push((82, w_rate_part));
            if part_unlinked {
                term_axes.push((83, w_freq_part));
                term_axes.push((84, w_exch_part));
            }
        }
        if has_cmix {
            // mixWeightGibbs(85) → mixProfileGibbs(86) → mixExchGibbs(87) — the cMixtureBlockGibbsPrior
            // operator[] order (exch default weight 0 ⇒ absent from the pool unless opted in).
            term_axes.push((85, w_weight_cm));
            term_axes.push((86, w_profile_cm));
            term_axes.push((87, w_exch_cm));
        }
        if w_resample > 0.0 {
            // MixDom resampleOrdering(88) — the ψ independence sampler.
            term_axes.push((88, w_resample));
        }
        // MixDom slice-4 train moves, in the mixdomTrainTarget operator[] order (freq, exch, indelKappa,
        // indelRate, nu, kappaMain) — AFTER resampleOrdering.
        if w_mix_freq > 0.0 {
            term_axes.push((89, w_mix_freq));
        }
        if w_mix_exch > 0.0 {
            term_axes.push((90, w_mix_exch));
        }
        if w_mix_ik > 0.0 {
            term_axes.push((91, w_mix_ik));
        }
        if w_mix_ir > 0.0 {
            term_axes.push((92, w_mix_ir));
        }
        if w_mix_nu > 0.0 {
            term_axes.push((93, w_mix_nu));
        }
        if w_mix_km > 0.0 {
            term_axes.push((94, w_mix_km));
        }
        // §A1 TKF-DP cap-2 term-ops, in the columnCRPCap2Prior operator[] order: reassignColumns(109) →
        // pottsSlide(110) → alphaZSlice(111).
        //
        // ★ 2026-10-29 — MOVED UP, FROM AFTER THE MODE-2 / TRAIT / ANCESTRAL PUSHES TO BEFORE THEM.  This
        // block sat LAST in the pool, but TS `run-analysis.ts` registers `columnCRPCap2` **20th** — BEFORE
        // `traitCTMC` (25th) and before the Mode-2 terms (`constantCoalescentFixedNe` / the tree prior /
        // `timeTreeMoves` / `timeTreeRateMoves`, 26th-29th).  The pool order IS the `selectMove` order, so
        // with tkfdp co-active with ANY of those the two tiers drew a DIFFERENT op and the chains diverged
        // immediately — the #87/#88 term-op-ORDER class.
        //
        // It never bit before because almost every pair of substitution owners is MUTUALLY EXCLUSIVE, so
        // the engine's intra-owner push order is unobservable; tkfdp × Mode-2 / × trait / × ancestral are
        // among the few compositions where a relative order is actually reachable.
        //
        // MEASURED (protein-4, a 2-component mixture model, 40 iters, DEFAULT weights, `--thinning 1`):
        //   --sample-tkfdp alone                         -o SAME, trace SAME (41/41)
        //   --sample-tkfdp --time-tree --yule, ops ZEROED -o SAME, trace SAME  (so the dated half is fine)
        //   --sample-tkfdp --time-tree --yule, ops LIVE   -o DIFF at byte 33, 39 of 41 trace rows differ,
        //                                                 tree_height ALREADY differs at iteration 2
        // Both tiers exit 0 throughout — a SILENT WRONG ANSWER, the worst shape.
        if let Some(rs) = tkfdp.as_ref() {
            if rs.cfg.w_reassign > 0.0 {
                term_axes.push((109, rs.cfg.w_reassign));
            }
            if rs.cfg.w_potts > 0.0 {
                term_axes.push((110, rs.cfg.w_potts));
            }
            if rs.cfg.w_alphaz > 0.0 {
                term_axes.push((111, rs.cfg.w_alphaz));
            }
        }
        if let Some(m2) = mode2.as_ref() {
            // Mode-2 dated term-ops, priorTerms order [treePrior, clock, timeTreeMovesTerm,
            // timeTreeRateMovesTerm]: the TREE-PRIOR param-op(s) FIRST (priorTerms[0] — Coalescent ⇒
            // NeGibbs(18); dispatched by `push_tree_prior_ops`), then the SHARED dated moves
            // nodeHeightSlide(19)/timesScaling(20)/rootHeightSlide(21), then upDown(22).  Pooled by
            // WEIGHT>0 — a weight-0 op is never selected and the fall-through is measure-zero (rng ∈
            // [0,1)), so this is bit-identical to TS's presence-pooling for the selection SEQUENCE, and
            // lets the config include/omit each op (e.g. a moves-term with no rootHeightSlide sets
            // w_root_height=0).
            push_tree_prior_ops(m2, &mut term_axes);
            if m2.w_node_height > 0.0 {
                term_axes.push((19, m2.w_node_height));
            }
            if m2.w_times_scaling > 0.0 {
                term_axes.push((20, m2.w_times_scaling));
            }
            if m2.w_root_height > 0.0 {
                term_axes.push((21, m2.w_root_height));
            }
            if m2.w_up_down > 0.0 {
                term_axes.push((22, m2.w_up_down));
            }
            // UCLN per-branch rate moves (timeTreeRateMovesTerm ops after upDown): clockRateSlide(23),
            // clockRateSwap(24).
            if m2.w_clock_rate_slide > 0.0 {
                term_axes.push((23, m2.w_clock_rate_slide));
            }
            if m2.w_clock_rate_swap > 0.0 {
                term_axes.push((24, m2.w_clock_rate_swap));
            }
            // tipDateSlide(34) — the tipDatePriorTerm's operator, placed AFTER the timeTreeMovesTerm ops
            // (gate priorTerms order [treePrior, clock, moves, tipDatePrior] ⇒ its op comes last).  Only
            // when uncertain tips are declared AND its weight>0.
            if !m2.tip_date_specs.is_empty() && m2.w_tip_date_slide > 0.0 {
                term_axes.push((34, m2.w_tip_date_slide));
            }
        }
        // §A5 trait-CTMC term-ops (phylogeography), in the traitCTMCTerm operator[] order: exchMove(104) →
        // freqMove(105) → rateSlide(106) [→ (BSSVS) indicatorFlip(107)].  Pooled by WEIGHT>0 (a weight-0 op
        // is never selected; rng ∈ [0,1) ⇒ measure-zero fall-through — bit-identical to TS presence-pooling).
        // ⛔ 2026-12-15 — CORRECTED.  This previously read "Placed LAST (the trait term registers
        // AFTER the substitution/indel/tree-prior terms in the CLI priorTerms order)".  BACKWARDS:
        // ✔ `ts/run-analysis.ts` pushes `traitCTMC` at :1240 and the tree-prior / Mode-2 terms at
        // :1388-:1404, so trait registers BEFORE them.  The binary's own refusal for
        // `--time-tree × --trait-ctmc` says so correctly, 60 lines from a comment that did not.
        //
        // ⚠ The pool order IS the `selectMove` order, so this is a live sequencing obligation: lifting
        // that refusal requires moving this push AHEAD of the Mode-2 block.  Trait × Mode-2 is
        // CLI-refused today, so it is unreachable from the CLI but reachable via
        // `engine_run_mcmc_native` / wasm.
        //
        // ⛔ The old second clause — "trait is the sole term family, so its pool position is exact" —
        // is the same hedge MEASURED WRONG for op 108 (summed-out ancestral), where a one-element pool
        // made the claim unfalsifiable by its own gate and the real position cost ~9.5 nats on
        // `--summed-out-msa --gtr`.  A gate that cannot see a property is not evidence for it.
        if let Some(tm) = trait_model.as_ref() {
            if tm.cfg.w_exch > 0.0 {
                term_axes.push((104, tm.cfg.w_exch));
            }
            if tm.cfg.w_freq > 0.0 {
                term_axes.push((105, tm.cfg.w_freq));
            }
            if tm.cfg.w_rate > 0.0 {
                term_axes.push((106, tm.cfg.w_rate));
            }
            if tm.sampled.indicators.is_some() && tm.cfg.w_bssvs > 0.0 {
                term_axes.push((107, tm.cfg.w_bssvs));
            }
        }
        // `total` = TS `totalWeight` EXACTLY: the builtin left-fold (alignSubtree → … → reattachMtm →
        // timeValidSlideMtm/Slide; the engine's unported builtins — alignBranchFull/alignNodeFull/PGA/
        // tkfdpTopo/sliceBranch/slideNode/slideNodeAlign/BMTR — are 0, and a 0.0-add is an exact no-op, so
        // skipping them is bit-identical to TS summing them) PLUS the term-op pool summed as ONE addend via
        // `.sum()` (fold from 0.0, = TS `wTermOps`).
        // §X5: the four CLI-flag moves fold in at their TS BUILTIN_MOVE_TYPES positions (pruneGraftAlign
        // AFTER alignNode/before pruneGraft; sliceBranch/slideNode/slideNodeAlign AFTER branchSlide/before
        // reattachMtm).  Zero weights are exact-no-op adds ⇒ byte-identical to the pre-§X5 fold when off.
        let total = *w_align_subtree + *w_align_branch + *w_align_node + w_prune_graft_align + *w_prune_graft + w_nnia + w_nni + *w_tree_scale + *w_branch_slide + w_slice_branch + w_slide_node + w_slide_node_align + *w_reattach_mtm + w_batch_reattach + m2_tvsm + m2_tvs + term_axes.iter().map(|&(_, w)| w).sum::<f64>();
        // ── #188.  TS guards this EXACT normalizer before the loop (`mcmc-runner.ts`:4318-4323,
        // `if (!(totalWeight > 0)) throw`), and its own comment records WHY the predicate is `!(>0)` and
        // not `<= 0`: "catches NaN (an explicit NaN weight) as well as ≤0, instead of the old `<= 0`
        // which let NaN through to silently break move selection".  The engine had no such guard, and
        // `sel = rng.random() * total` then fails in THREE measured ways, none of them a clean error:
        //   * `total == 0` ⇒ `sel == 0` ⇒ EVERY `sel < acc_w` is false (the prefix sums are all 0) ⇒
        //     fall-through to the term-op default on an EMPTY pool ⇒ a bare `Option::unwrap()` panic
        //     (exit 101).  Reachable with no exotic flags: `--class-weight-{alignment,topology,
        //     branch-length,param} 0` alone does it, as does zeroing the six nonzero-default builtins.
        //   * `total` NaN (any NaN weight) ⇒ `sel` NaN ⇒ every `sel < acc_w` false AGAIN, but now
        //     `term_axes` may be NON-empty, so the `unwrap` SUCCEEDS and the chain silently runs the
        //     LAST pooled term-op every single iteration.  MEASURED: `--weight-scale nan --sample-indel`
        //     exits 0 with 40/40 iterations on `termOperator` and zero builtins proposed, i.e. a
        //     plausible output file from a sampler that is not the requested one.
        //   * `total < 0` ⇒ `sel` NEGATIVE ⇒ the FIRST comparison `sel < acc_w` is true for any positive
        //     prefix ⇒ alignSubtree is selected unconditionally.  MEASURED: `--weight-scale=-100` exits 0
        //     with 40/40 on alignSubtree.
        // So this is the authoritative guard, and it sits on the ONE site that computes `total` — it
        // cannot drift from the pool the way a restated sum in the CLI or the runner would.  The native
        // CLI mirrors the NaN half gracefully upstream (`commands/mcmc.rs`, the weight-finiteness
        // screen); this also backstops direct-engine / wasm callers, which have no CLI in front of them.
        // A legitimate chain whose BUILTIN mass is entirely zero stays legal: `total` includes the
        // term-op pool, so a Mode-2 dated run (every Mode-1 builtin zeroed, the dated term-ops positive)
        // is unaffected — the four `native-cli-parity` "dated chain" cells are exactly that shape.
        assert!(
            total > 0.0,
            "engine selectMove: total move weight must be a positive finite number (got {total}); at \
             least one move weight must be > 0 and none may be NaN.  The move-selection normalizer is \
             the sum of the builtin weights and the term-operator pool; with no positive mass there is \
             no move to draw.  Raise a --weight-* flag (or a --class-weight-* share, which multiplies \
             every weight in its class), and pass no NaN weight."
        );
        let sel = rng.random() * total;
        let mut acc_w = *w_align_subtree;
        if sel < acc_w {
            let mut child = rng.fork();
            return align_subtree_move(history, cur_ll, &mut child, *subtree_expansion_prob, &ctx, local_envelope, cat.as_mut(), mode2.as_ref(), mixdom_term.as_mut(), summed_out.as_mut());
        }
        acc_w += *w_align_branch;
        if sel < acc_w {
            // alignBranch: fork the move rng from the chain rng (1 chain draw), then run the move.
            let mut child = rng.fork();
            // MixDom (slice 2b): the ordering-coupled alignBranch (ψ reconcile + telescoped ordered target).
            if let Some(so) = summed_out.as_mut() {
                return align_branch_move_summed_out(history, cur_ll, &mut child, so, &ctx);
            }
            if let Some(md) = mixdom_term.as_mut() {
                return align_branch_move_mixdom(history, cur_ll, &mut child, md, &ctx);
            }
            // §A2 INC-1: a CAT chain routes alignBranch through the moving-alignment born-only repair
            // (onHistoryProposed).  CAT's resident generator IS base (q/pi) — the mixture lives in the
            // z-map/profiles — so the realign proposal scores decoupled on q/pi, then cat_realign_fold
            // fires the repair + the exact buildAlignProposal fold.
            if let Some(rs) = cat.as_mut() {
                return align_branch_move_cat(history, cur_ll, &mut child, rs, &ctx, mode2.as_ref());
            }
            // §A2 INC-3: a branch-site-ω moving chain (--branch-site-omega-moving) routes alignBranch through
            // the finite-mixture born-only repair fold (base generator q/pi = GY94(ω=1), the decoupled scorer).
            if let Some(rs) = branch_site_omega.as_mut() {
                return align_branch_move_branchsite(history, cur_ll, &mut child, rs, &ctx, mode2.as_ref());
            }
            return align_branch_move(history, cur_ll, &mut child, &ctx);
        }
        acc_w += *w_align_node;
        if sel < acc_w {
            let mut child = rng.fork();
            return align_node_move(history, cur_ll, &mut child, &ctx, cat.as_mut(), mode2.as_ref(), branch_site_omega.as_mut(), mixdom_term.as_mut(), summed_out.as_mut());
        }
        // §X5a pruneGraftAlign (SPRA, wPGA) — selectMove order: after the align moves (wABF/wANF are 0),
        // BEFORE pruneGraft.  Forks a child rng (1 chain draw), then the K=1 realigning SPR under cfgAttach.
        acc_w += w_prune_graft_align;
        if sel < acc_w {
            let mut child = rng.fork();
            return prune_graft_align_move(history, cur_ll, &mut child, &ctx, spra_realign_only, spra_minimal_env);
        }
        // pruneGraft (wPG) — selectMove order: after the align moves (wABF/wANF/wPGA are 0 here),
        // before treeScale.  Forks a child rng (1 chain draw), then runs the K=1 non-realigning SPR.
        acc_w += *w_prune_graft;
        if sel < acc_w {
            let mut child = rng.fork();
            return prune_graft_move(history, cur_ll, &mut child, &ctx);
        }
        // NNIA (wNNIA) then NNI (wNNI) — selectMove order: after pruneGraft, before treeScale.  Both fork
        // a child rng (1 chain draw) then run the K=1 inherited-pendant nn-attach move (realign=true/false).
        acc_w += w_nnia;
        if sel < acc_w {
            let mut child = rng.fork();
            return nni_move_impl(history, cur_ll, &mut child, &ctx, true, realign_only_when_necessary, minimal_realign_envelope, minimal_env_flank_erode);
        }
        acc_w += w_nni;
        if sel < acc_w {
            let mut child = rng.fork();
            // NNI is non-realigning ⇒ realign_only_when_necessary is inert (use_realign=false regardless).
            return nni_move_impl(history, cur_ll, &mut child, &ctx, false, realign_only_when_necessary, minimal_realign_envelope, minimal_env_flank_erode);
        }
        acc_w += *w_tree_scale;
        if sel < acc_w {
            let (changes, hr) = tree_scale(history, rng, *log_scale_bound);
            // CO-3 summed-out-MSA: the target is ell(h, anc) (anc unchanged by a bl move).
            if let Some(so) = summed_out.as_ref() {
                let (nc, la, acc) = apply_score_accept_summed_out(history, &changes, hr, *cur_ll, rng, so, sub_snap, q, pi, *lambda, *mu, *r, *bl_prior_rate, caps);
                *cur_ll = nc;
                return (0, la, acc);
            }
            // MixDom (slice 2b): the ordered forward is the target (ψ unchanged by a bl move).
            if let Some(md) = mixdom_term.as_ref() {
                let (nc, la, acc) = apply_score_accept_mixdom(history, &changes, hr, *cur_ll, rng, md, sub_snap, *lambda, *mu, *r, *bl_prior_rate, caps, obs_table);
                *cur_ll = nc;
                return (0, la, acc);
            }
            let ga = gtr.as_ref().map(|gm| (gm.sampled.exch.as_slice(), gm.sampled.freq.as_slice(), gm.prior.a_rho, gm.prior.b_rho, gm.prior.a_pi));
            let (nc, la, acc) = apply_score_accept(history, &changes, hr, *cur_ll, rng, q, pi, *lambda, *mu, *r, *bl_prior_rate, indel_h, sub_snap, ga, gy94_args, caps, obs_table, &indel_factor, sub_owner, owner_prior, trait_model.as_ref());
            *cur_ll = nc;
            return (0, la, acc);
        }
        acc_w += *w_branch_slide;
        if sel < acc_w {
            return match branch_slide(history, rng) {
                Some((bk_ij, nv_ij, bk_jk, nv_jk)) => {
                    let changes = [(bk_ij, nv_ij), (bk_jk, nv_jk)];
                    // CO-3 summed-out-MSA: the target is ell(h, anc) (anc unchanged by a bl move).
                    if let Some(so) = summed_out.as_ref() {
                        let (nc, la, a) = apply_score_accept_summed_out(history, &changes, 0.0, *cur_ll, rng, so, sub_snap, q, pi, *lambda, *mu, *r, *bl_prior_rate, caps);
                        *cur_ll = nc;
                        return (1, la, a);
                    }
                    // MixDom (slice 2b): the ordered forward is the target (ψ unchanged by a bl move).
                    if let Some(md) = mixdom_term.as_ref() {
                        let (nc, la, a) = apply_score_accept_mixdom(history, &changes, 0.0, *cur_ll, rng, md, sub_snap, *lambda, *mu, *r, *bl_prior_rate, caps, obs_table);
                        *cur_ll = nc;
                        return (1, la, a);
                    }
                    let ga = gtr.as_ref().map(|gm| (gm.sampled.exch.as_slice(), gm.sampled.freq.as_slice(), gm.prior.a_rho, gm.prior.b_rho, gm.prior.a_pi));
                    let (nc, la, a) = apply_score_accept(history, &changes, 0.0, *cur_ll, rng, q, pi, *lambda, *mu, *r, *bl_prior_rate, indel_h, sub_snap, ga, gy94_args, caps, obs_table, &indel_factor, sub_owner, owner_prior, trait_model.as_ref());
                    *cur_ll = nc;
                    (1, la, a)
                }
                // branch_slide returns None ONLY for a degenerate history with no degree-≥2 node (a 2-taxon
                // Mode-1 tree = a bare edge, both nodes degree-1).  TS's coreMove THROWS here
                // ("BranchSliding returned null (kernel/state invariant violation)", core-moves.ts) and the
                // runner dispatch UNCONDITIONALLY re-throws (aborting runMCMC) — so the engine must ABORT too,
                // not silently reject-and-continue (#89D, faithful-port: match TS's crash on the degenerate
                // input).  No rng was consumed before this (the empty-internal check precedes any draw), so a
                // chain that reaches here is pathological either way.
                None => panic!("BranchSliding returned null (kernel/state invariant violation)"),
            };
        }
        // §X5 sliceBranch / slideNode / slideNodeAlign (selectMove order: AFTER branchSlide, BEFORE
        // reattachMtm — the TS BUILTIN_MOVE_TYPES order).  Each forks a child rng (1 chain draw).
        // §X5b sliceBranch (wSlice) — branch-length Gibbs; draws from the CHAIN rng DIRECTLY (like
        // treeScale/branchSlide, NOT a forked child).
        acc_w += w_slice_branch;
        if sel < acc_w {
            return slice_branch_move(history, cur_ll, rng, &ctx, slice_width, slice_steps);
        }
        acc_w += w_slide_node;
        if sel < acc_w {
            let mut child = rng.fork();
            return slide_node_move(history, cur_ll, &mut child, &ctx, false, slide_reach, slide_decay);
        }
        acc_w += w_slide_node_align;
        if sel < acc_w {
            let mut child = rng.fork();
            return slide_node_move(history, cur_ll, &mut child, &ctx, true, slide_reach, slide_decay);
        }
        // reattachMtm (wSPM) — the DEFAULT topology mover; selectMove order places it AFTER branchSlide
        // and the §X5 slice/slide moves.  Forks a child rng (1 chain draw).
        acc_w += *w_reattach_mtm;
        if sel < acc_w {
            let mut child = rng.fork();
            return reattach_mtm_move(history, cur_ll, &mut child, &ctx, reattach_k, pendant_sigma, minimal_realign_envelope, minimal_env_flank_erode, mutsel.as_ref(), raser.as_ref(),
                if *ancestral_onhp { Some(&mut *ancestral_resident) } else { None }, base_memo);
        }
        // BMTR batchReattach (wBMTR, MT=116) — selectMove order places it AFTER reattachMtm (wSPM) and
        // BEFORE the dated movers (wTVSM/wTVS), matching TS selectMove (:4336).  Mode-1 only (dated BMTR is
        // DEFERRED-BY-NAME).  Forks a child rng (1 chain draw), like reattachMtm.
        acc_w += w_batch_reattach;
        if sel < acc_w {
            let mut child = rng.fork();
            return batch_reattach_move(history, cur_ll, &mut child, &ctx, bmtr_candidates, bmtr_external_carried, bmtr_reach, bmtr_realign, pendant_sigma, bmtr_beta, mutsel.as_ref(), raser.as_ref());
        }
        // Dated-topology moves (Mode-2, UCLN): timeValidSlideMtm (wTVSM, MT=54, K=pendant_tries, reach=slide_reach)
        // then timeValidSlide (wTVS, MT=55, K=1, reach=∞) — the DATED branch of reattachMTMProposal.  selectMove
        // (TS core-moves.ts) places them AFTER reattachMtm (wSPM) and the unported wBMTR(0).  Each forks a child
        // rng (1 chain draw), like reattachMtm.  Both share `attach_likelihood` (reattachAttach/-Beta config).
        acc_w += m2_tvsm;
        if sel < acc_w {
            let mut child = rng.fork();
            let m2 = mode2.as_mut().unwrap();
            let (k_tries, reach) = (m2.pendant_tries, m2.slide_reach);
            return time_valid_slide_move(history, cur_ll, &mut child, m2, &ctx, k_tries, reach, 54);
        }
        acc_w += m2_tvs;
        if sel < acc_w {
            let mut child = rng.fork();
            let m2 = mode2.as_mut().unwrap();
            return time_valid_slide_move(history, cur_ll, &mut child, m2, &ctx, 1, f64::INFINITY, 55);
        }
        // `term_axes` (the term-op selection pool) was built ABOVE, before `total` (#89C) — mirror TS
        // `selectMove`'s term-op pass EXACTLY: accumulate + first `sel < acc_w` wins, with a right-edge
        // rounding falling into the LAST pooled term-op (`termOps[termOps.length−1]`).  `acc_w` already holds
        // the builtin prefix sum (the builtin walk above accumulated it), so this continues the same fold.
        // Fall-through default = the last pooled term-op, reached by a right-edge rounding of `sel`
        // against `total` — which requires term-op mass, hence a non-empty `term_axes`.
        // #188: `.expect`, not `.unwrap`.  This WAS the bare-`Option::unwrap()` panic site, reached
        // whenever `total` was zero/NaN and so NO prefix comparison above could ever be true.  The
        // `assert!(total > 0.0)` at the `let total` binding now rejects that upstream, so an empty pool
        // here means a NEW route to a non-positive/non-finite `sel` that the assert did not see — and a
        // located message is the difference between naming it and re-deriving it from a line number.
        let mut axis = term_axes.last().map(|&(a, _)| a)
            .expect("engine selectMove: term-op fall-through reached with an EMPTY term_axes pool — \
                     `sel` fell past every builtin prefix sum, which can only happen if `sel` is not a \
                     finite value in [0, total) (see the total>0 assert at the `let total` binding)");
        for &(a, w) in &term_axes {
            acc_w += w;
            if sel < acc_w {
                axis = a;
                break;
            }
        }
        // The proposal + accept.  Every term-op family draws its proposal then takes the accept draw
        // (ALWAYS drawn — the runner's term-op MH path, even at −∞).  The accept follows the runner's
        // grouping EXACTLY: `logHR = op + (newLL − curLL) + (newPrior − curPrior)`, where `cur_ll` carries
        // the LIKELIHOOD (logSub+logIndel) and the prior is recomputed per move (engine_prior).  This keeps
        // the sampled prior a clean delta instead of folding it into the likelihood target (the old
        // `engine_full_target` (L+P)−(L+P), which lost ~1e-14 to catastrophic cancellation).
        match axis {
            2 | 3 | 4 => {
                // Indel slide: mix UNCHANGED (logSub uses the current `sub_snap`); adaptive per-axis σ.
                let z = sample_normal(rng);
                let sigma_axis = indel_sigma[(axis - 2) as usize];
                let ([nlam, nmu, nr], op_log_hr) = indel_axis_step(axis, *lambda, *mu, *r, z, sigma_axis);
                // logHR = op + (newLL − curLL) + (newPrior − curPrior).  An indel slide changes logIndel
                // (in newLL) + the indel-rates prior (in newPrior); logSub, sub/gtr/bl priors are unchanged
                // ⇒ cancel.  Recomputing the (cheap) prior on the RESIDENT state matches the runner's carried
                // `currentPrior` bit-for-bit.  gtr rides in the prior when a GTR chain co-samples indel.
                let ga = gtr.as_ref().map(|gm| (gm.sampled.exch.as_slice(), gm.sampled.freq.as_slice(), gm.prior.a_rho, gm.prior.b_rho, gm.prior.a_pi));
                // new_ll's SUBSTITUTION factor must be the ACTIVE owner's (dispatch via `sub_owner.sub_factor`), NOT a
                // hardcoded Folded{base q}: an indel slide does not touch the sub factor, so for an OVERRIDE owner
                // (cat/cmixture/mutsel_sites/site_omega/branch_omega/branch_site_omega/partition) the logSub stays
                // the owner's per-column mixture (cancels in ΔLL ⇒ ΔLL = logIndel delta, matching TS). Folded{base}
                // scored the BASE generator ⇒ a nats divergence + carried-ll corruption (#86). For RESIDENT owners
                // (gtr/gy94/raser/mutsel) `sub_factor` returns Folded ⇒ byte-identical to before.
                // new_ll's INDEL factor must be the ACTIVE one with the PROPOSED rates, NOT hardcoded Rates:
                // for a MixFrag `--mixfrag --sample-indel` chain the resident factor is `IndelFactor::Override`
                // (the fragment mixture scored over λ/μ), so a κ/rate slide that changes λ/μ must re-score the
                // mixfrag OVERRIDE with (nlam,nmu) — hardcoded `Rates{nlam,nmu,nr}` scores the BASE TKF92 indel
                // (which the mixfrag chain never uses) ⇒ new_ll mixes two indel models vs the carried cur_ll
                // ⇒ a NATS ΔLL divergence + flipped accepts (#90D part 2 — the #86 wrong-factor class, for the
                // INDEL factor in the indel-slide arm, exposed by the --mixfrag --sample-indel gate).  Rebuild
                // the current factor with the proposed rates: Override keeps its mixture ref; Rates takes nr too;
                // ConstantZero is unreachable here (electric-monk refuses --sample-indel ⇒ indel = None).
                let new_indel: IndelFactor = match &indel_factor {
                    IndelFactor::Override { mixture, .. } => IndelFactor::Override { lambda: nlam, mu: nmu, mixture, temp_indel: *t_indel },
                    IndelFactor::ConstantZero => IndelFactor::ConstantZero,
                    IndelFactor::Rates { .. } => IndelFactor::Rates { lambda: nlam, mu: nmu, r: nr, temp_indel: *t_indel },
                };
                let new_ll = engine_likelihood(history, &sub_owner.sub_factor(q, pi, sub_snap.mix), &new_indel, obs_table, trait_model.as_ref());
                // Fold the (constant-across-this-move) Mode-2 terms onto the param subtotal so the delta
                // matches TS's full flat `sumPrior(new) − sumPrior(cur)` (combined `--time-tree --sample-indel`).
                // No-op (returns the engine_prior value) in Mode-1 ⇒ §A0/Mode-1 arms bit-identical.
                let cur_prior = full_prior_from_param(engine_prior(history, *lambda, *mu, *r, None, indel_h, sub_snap, ga, gy94_args) + owner_prior, *bl_prior_rate, trait_c, history, mode2.as_ref());
                let new_prior = full_prior_from_param(engine_prior(history, nlam, nmu, nr, None, indel_h, sub_snap, ga, gy94_args) + owner_prior, *bl_prior_rate, trait_c, history, mode2.as_ref());
                let log_accept = op_log_hr + (new_ll - *cur_ll) + (new_prior - cur_prior);
                let accept_draw = rng.random().dln();
                // Post-accept length-cap flip (runner's respectsLengthCap on the structurally-unchanged
                // history — matters only if the current history already violates a cap).
                let accepted = kernel_accept(accept_draw, log_accept, &history, &caps);
                if accepted {
                    *lambda = nlam;
                    *mu = nmu;
                    *r = nr;
                    *cur_ll = new_ll;
                }
                (axis, log_accept, accepted)
            }
            12 => {
                // pInvSlide (port of invariable.ts PInvSlideOperator): logit-space symmetric Gaussian RW
                // `logit(p') = logit(p) + σ·z`; Jacobian logHR `ln[p'(1−p')/(p(1−p))]`.  Only logSub +
                // the Beta prior change (both fold into engine_full_target via the proposed mix).
                let sm = sub_snap.moves.unwrap();
                let cur_p = sub_snap.mix.p_inv;
                let z = sample_normal(rng);
                let u = (cur_p / (1.0 - cur_p)).dln() + sm.p_inv_sigma * z;
                let new_p = 1.0 / (1.0 + (-u).dexp());
                let op_log_hr =
                    new_p.dln() + (1.0 - new_p).dln() - cur_p.dln() - (1.0 - cur_p).dln();
                let new_sub = SubModel {
                    mix: MixtureCfg { p_inv: new_p, ..sub_snap.mix },
                    moves: sub_snap.moves,
                };
                // logHR = op + (newLL − curLL) + (newPrior − curPrior): a +I slide changes logSub (via the
                // proposed mix, in newLL) + the Beta prior (in newPrior); gtr/indel/bl cancel.
                let ga = gtr.as_ref().map(|gm| (gm.sampled.exch.as_slice(), gm.sampled.freq.as_slice(), gm.prior.a_rho, gm.prior.b_rho, gm.prior.a_pi));
                let new_ll = engine_likelihood(history, &SubFactor::Folded { q, pi, mix: new_sub.mix }, &indel_factor, obs_table, trait_model.as_ref());
                let cur_prior = full_prior_from_param(engine_prior(history, *lambda, *mu, *r, None, indel_h, sub_snap, ga, gy94_args) + owner_prior, *bl_prior_rate, trait_c, history, mode2.as_ref());
                let new_prior = full_prior_from_param(engine_prior(history, *lambda, *mu, *r, None, indel_h, new_sub, ga, gy94_args) + owner_prior, *bl_prior_rate, trait_c, history, mode2.as_ref());
                let log_accept = op_log_hr + (new_ll - *cur_ll) + (new_prior - cur_prior);
                let accept_draw = rng.random().dln();
                let accepted = kernel_accept(accept_draw, log_accept, &history, &caps);
                if accepted {
                    sub.mix.p_inv = new_p;
                    *cur_ll = new_ll;
                }
                (12, log_accept, accepted)
            }
            13 => {
                // alphaSlide (port of gamma.ts GammaAlphaSlideOperator): log-scale symmetric Gaussian RW
                // `log α' = log α + σ·z`; Jacobian logHR `ln(α'/α)`.  Only logSub + the Exp(α) prior change.
                let sm = sub_snap.moves.unwrap();
                let cur_alpha = sub_snap.mix.gamma_alpha;
                let z = sample_normal(rng);
                let new_alpha = cur_alpha * (sm.alpha_sigma * z).dexp();
                let op_log_hr = (new_alpha / cur_alpha).dln();
                let new_sub = SubModel {
                    mix: MixtureCfg { gamma_alpha: new_alpha, ..sub_snap.mix },
                    moves: sub_snap.moves,
                };
                // logHR = op + (newLL − curLL) + (newPrior − curPrior): a +Γ slide changes logSub (via the
                // proposed mix) + the Exp(α) prior; gtr/indel/bl cancel.
                let ga = gtr.as_ref().map(|gm| (gm.sampled.exch.as_slice(), gm.sampled.freq.as_slice(), gm.prior.a_rho, gm.prior.b_rho, gm.prior.a_pi));
                let new_ll = engine_likelihood(history, &SubFactor::Folded { q, pi, mix: new_sub.mix }, &indel_factor, obs_table, trait_model.as_ref());
                let cur_prior = full_prior_from_param(engine_prior(history, *lambda, *mu, *r, None, indel_h, sub_snap, ga, gy94_args) + owner_prior, *bl_prior_rate, trait_c, history, mode2.as_ref());
                let new_prior = full_prior_from_param(engine_prior(history, *lambda, *mu, *r, None, indel_h, new_sub, ga, gy94_args) + owner_prior, *bl_prior_rate, trait_c, history, mode2.as_ref());
                let log_accept = op_log_hr + (new_ll - *cur_ll) + (new_prior - cur_prior);
                let accept_draw = rng.random().dln();
                let accepted = kernel_accept(accept_draw, log_accept, &history, &caps);
                if accepted {
                    sub.mix.gamma_alpha = new_alpha;
                    *cur_ll = new_ll;
                }
                (13, log_accept, accepted)
            }
            14 => {
                // exchBlockGibbs (port of gtr-blockgibbs.ts ExchBlockOperator): resample a K-block of
                // exchangeabilities from their Gamma conditionals `[a_ρ+N_ij+N_ji, b_ρ+T_i π_j+T_j π_i]`,
                // Hastings = the reverse-E-step firewall `logQ_rev(cur; stats')−logQ_fwd(new; stats)`.
                let gm = gtr.as_mut().unwrap();
                let a = pi.len();
                let (a_rho, b_rho) = (gm.prior.a_rho, gm.prior.b_rho);
                let pairs = crate::kernels::block_gibbs::exch_pairs(a);
                let st = hr_estep_gated(history, q, pi, &sub_snap.mix);
                let blk = crate::kernels::block_gibbs::pick_block(pairs.len(), gm.adapt.exch_k, rng);
                // exch cond given E-step stats + frequencies π (freq unchanged by an exch move ⇒ π'=π).
                let cond = |e: usize, ti: &[f64], nij: &[f64], pv: &[f64]| -> (f64, f64) {
                    let (i, j) = pairs[e];
                    (a_rho + nij[i * a + j] + nij[j * a + i], b_rho + ti[i] * pv[j] + ti[j] * pv[i])
                };
                let mut exch_new = gm.sampled.exch.clone();
                crate::kernels::block_gibbs::sample_gamma_block_into(&mut exch_new, &blk, |e| cond(e, &st.ti, &st.nij, pi), rng);
                let q_prime = crate::kernels::block_gibbs::build_gtr_q(&exch_new, &gm.sampled.freq, gm.cfg.normalize);
                let st_new = hr_estep_gated(history, &q_prime, pi, &sub_snap.mix);
                let log_q_fwd = crate::kernels::block_gibbs::gamma_block_log_q(&blk, &exch_new, |e| cond(e, &st.ti, &st.nij, pi));
                let log_q_rev = crate::kernels::block_gibbs::gamma_block_log_q(&blk, &gm.sampled.exch, |e| cond(e, &st_new.ti, &st_new.nij, pi));
                let raw_hr = log_q_rev - log_q_fwd;
                let op_log_hr = if raw_hr.is_finite() { raw_hr } else { f64::NEG_INFINITY };
                // logHR = op + (newLL − curLL) + (newPrior − curPrior).  newLL uses Q' (new exch); the GTR
                // Gamma+Dirichlet prior now rides in engine_prior (freq unchanged ⇒ its Dirichlet part
                // cancels, the exch Gamma part is the delta) — the same value the old separate prior_delta
                // gave, now grouped exactly like the runner's sumPrior differencing (+I/+Γ sub-prior, if the
                // GTR chain co-samples a mixture, cancels too — but is summed into both to match TS rounding).
                // ⛔ **W6.A-2 — the TARGET must be the RESIDENT owner's, not the folded base.**  Under
                // `--summed-out-msa` the chain's `cur_ll` IS `summed_out_ell` (set at construction and by
                // the ancestral arm), so scoring `new_ll` with `engine_likelihood` here would make
                // `new_ll - cur_ll` a difference of TWO DIFFERENT TARGETS — the #86/#90D WRONG-FACTOR class,
                // and the exact shape the `--summed-out-msa x --sample-indel` refusal describes by name.
                // ✔ MEASURED: it froze the chain (every GTR move rejected) where the reference moves.
                let new_ll = if let Some(so) = summed_out.as_ref() {
                    summed_out_ell(history, so, &so.sampled.anc, &q_prime, pi, *lambda, *mu, *r)
                } else {
                    engine_likelihood(history, &SubFactor::Folded { q: &q_prime, pi, mix: sub_snap.mix }, &indel_factor, obs_table, trait_model.as_ref())
                };
                let cur_prior = full_prior_from_param(engine_prior(history, *lambda, *mu, *r, None, indel_h, sub_snap, Some((&gm.sampled.exch, &gm.sampled.freq, a_rho, b_rho, gm.prior.a_pi)), None), *bl_prior_rate, trait_c, history, mode2.as_ref());
                let new_prior = full_prior_from_param(engine_prior(history, *lambda, *mu, *r, None, indel_h, sub_snap, Some((&exch_new, &gm.sampled.freq, a_rho, b_rho, gm.prior.a_pi)), None), *bl_prior_rate, trait_c, history, mode2.as_ref());
                let log_accept = op_log_hr + (new_ll - *cur_ll) + (new_prior - cur_prior);
                let accept_draw = rng.random().dln();
                let accepted = kernel_accept(accept_draw, log_accept, &history, &caps);
                if accepted {
                    gm.sampled.exch = exch_new;
                    *q = q_prime; // resident generator := Q' (freq/π unchanged)
                    *cur_ll = new_ll;
                }
                (14, log_accept, accepted)
            }
            15 => {
                // freqBlockGibbs (port of gtr-blockgibbs.ts FreqBlockOperator): resample a K-block of
                // frequencies on their SUB-SIMPLEX from the uniformization-Dirichlet conditional
                // `Dirichlet(S·α̂_B)`; Hastings = the reverse-E-step firewall (α̂ from the proposed stats).
                let gm = gtr.as_mut().unwrap();
                let a = pi.len();
                let a_pi = gm.prior.a_pi;
                let s_conc = gm.adapt.freq_s;
                let st = hr_estep_gated(history, q, pi, &sub_snap.mix);
                let blk = crate::kernels::block_gibbs::pick_block(a, gm.adapt.freq_k, rng);
                let alpha_fwd =
                    crate::kernels::block_gibbs::uniformization_alpha(a, a_pi, &st.ti, &st.root_occ, &st.nij, q, pi);
                let (pi_new, q_cur_prop, q_new_prop) =
                    crate::kernels::block_gibbs::propose_freq_sub_simplex(pi, &blk, s_conc, &alpha_fwd, rng);
                let q_prime = crate::kernels::block_gibbs::build_gtr_q(&gm.sampled.exch, &pi_new, gm.cfg.normalize);
                let st_new = hr_estep_gated(history, &q_prime, &pi_new, &sub_snap.mix);
                let alpha_rev = crate::kernels::block_gibbs::uniformization_alpha(
                    a, a_pi, &st_new.ti, &st_new.root_occ, &st_new.nij, &q_prime, &pi_new,
                );
                let raw_hr = crate::kernels::block_gibbs::freq_sub_simplex_log_q(&q_cur_prop, &blk, s_conc, &alpha_rev)
                    - crate::kernels::block_gibbs::freq_sub_simplex_log_q(&q_new_prop, &blk, s_conc, &alpha_fwd);
                let op_log_hr = if raw_hr.is_finite() { raw_hr } else { f64::NEG_INFINITY };
                // logHR = op + (newLL − curLL) + (newPrior − curPrior).  newLL uses Q'/π' (new freq); the GTR
                // Gamma+Dirichlet prior rides in engine_prior (exch unchanged ⇒ its Gamma part cancels, the
                // freq Dirichlet part is the delta) — grouped exactly like the runner's sumPrior differencing.
                // ⛔ **W6.A-2 — the TARGET must be the RESIDENT owner's, not the folded base.**  Under
                // `--summed-out-msa` the chain's `cur_ll` IS `summed_out_ell` (set at construction and by
                // the ancestral arm), so scoring `new_ll` with `engine_likelihood` here would make
                // `new_ll - cur_ll` a difference of TWO DIFFERENT TARGETS — the #86/#90D WRONG-FACTOR class,
                // and the exact shape the `--summed-out-msa x --sample-indel` refusal describes by name.
                // ✔ MEASURED: it froze the chain (every GTR move rejected) where the reference moves.
                let new_ll = if let Some(so) = summed_out.as_ref() {
                    summed_out_ell(history, so, &so.sampled.anc, &q_prime, &pi_new, *lambda, *mu, *r)
                } else {
                    engine_likelihood(history, &SubFactor::Folded { q: &q_prime, pi: &pi_new, mix: sub_snap.mix }, &indel_factor, obs_table, trait_model.as_ref())
                };
                let cur_prior = full_prior_from_param(engine_prior(history, *lambda, *mu, *r, None, indel_h, sub_snap, Some((gm.sampled.exch.as_slice(), pi.as_slice(), gm.prior.a_rho, gm.prior.b_rho, a_pi)), None), *bl_prior_rate, trait_c, history, mode2.as_ref());
                let new_prior = full_prior_from_param(engine_prior(history, *lambda, *mu, *r, None, indel_h, sub_snap, Some((gm.sampled.exch.as_slice(), pi_new.as_slice(), gm.prior.a_rho, gm.prior.b_rho, a_pi)), None), *bl_prior_rate, trait_c, history, mode2.as_ref());
                let log_accept = op_log_hr + (new_ll - *cur_ll) + (new_prior - cur_prior);
                let accept_draw = rng.random().dln();
                let accepted = kernel_accept(accept_draw, log_accept, &history, &caps);
                if accepted {
                    gm.sampled.freq = pi_new.clone();
                    *q = q_prime; // resident generator := Q'
                    *pi = pi_new; // resident eqm := freq'
                    *cur_ll = new_ll;
                }
                (15, log_accept, accepted)
            }
            16 => {
                // omegaSlide (port of goldman-yang ScalarLogSlideOperator on codon.omega): multiplicative
                // log-space RW `ω' = ω·exp(σ·z)`; op logHR = `ln(ω') − ln(ω)` (TS: `log(xNew) − log(x)`, NOT
                // `log(xNew/x)` — the two differ in the last ULP).  σ is FIXED (the adapt is burn-in-only ⇒
                // never fires for the engine's burnIn=0).  Rebuilds the resident codon Q on accept (π fixed).
                let gy = gy94.as_mut().unwrap();
                let cur_omega = gy.sampled.omega;
                // TS ScalarLogSlideOperator stores `logSigma = ln(initialSigma)` at construction and
                // computes `sigma = exp(logSigma)` on EVERY propose — a ln→exp round-trip that shifts
                // initialSigma (e.g. 0.3) by up to 1 ULP.  Replicate it (σ is FIXED for GY94: the adapt
                // is burn-in-only ⇒ never fires for the engine's burnIn=0) so ω' is bit-identical — else
                // a 1-ULP σ ⇒ 1-ULP ω' ⇒ a ~1e-13 logSub drift that COMPOUNDS through the carried cur_ll.
                let sigma = guarded_slide_sigma(guarded_log_sigma, 16, gy.adapt.sigma);
                let z = sample_normal(rng);
                let new_omega = cur_omega * (sigma * z).dexp();
                let op_log_hr = new_omega.dln() - cur_omega.dln();
                // Proposed codon Q from the new ω (κ + freqs unchanged); the returned π == the resident pi
                // (both = normalized codon_freqs) ⇒ reuse `pi`.  ω>0 always (product of positives) ⇒ Ok.
                let (q_prime, _pi_prime) =
                    crate::models::codon::build_gy94_rate_matrix(new_omega, gy.sampled.kappa, &gy.cfg.codon_freqs, gy.cfg.normalize)
                        .expect("gy94 omegaSlide codon matrix build");
                // logHR = op + (newLL − curLL) + (newPrior − curPrior): only logSub (via Q', in newLL) + the
                // ω Gamma prior (in newPrior) change; gtr is None (mutually exclusive), indel/+I/+Γ/bl cancel.
                let gy_cur: Gy94PriorArgs = Some((cur_omega, gy.sampled.kappa, gy.prior.omega_shape, gy.prior.omega_rate, gy.prior.kappa_shape, gy.prior.kappa_rate, gy.cfg.sample_kappa));
                let gy_new: Gy94PriorArgs = Some((new_omega, gy.sampled.kappa, gy.prior.omega_shape, gy.prior.omega_rate, gy.prior.kappa_shape, gy.prior.kappa_rate, gy.cfg.sample_kappa));
                let new_ll = engine_likelihood(history, &SubFactor::Folded { q: &q_prime, pi, mix: sub_snap.mix }, &indel_factor, obs_table, trait_model.as_ref());
                let cur_prior = full_prior_from_param(engine_prior(history, *lambda, *mu, *r, None, indel_h, sub_snap, None, gy_cur), *bl_prior_rate, trait_c, history, mode2.as_ref());
                let new_prior = full_prior_from_param(engine_prior(history, *lambda, *mu, *r, None, indel_h, sub_snap, None, gy_new), *bl_prior_rate, trait_c, history, mode2.as_ref());
                let log_accept = op_log_hr + (new_ll - *cur_ll) + (new_prior - cur_prior);
                let accept_draw = rng.random().dln();
                let accepted = kernel_accept(accept_draw, log_accept, &history, &caps);
                if accepted {
                    gy.sampled.omega = new_omega;
                    *q = q_prime; // resident codon generator := Q' (π unchanged)
                    *cur_ll = new_ll;
                }
                (16, log_accept, accepted)
            }
            17 => {
                // kappaSlide (goldman-yang ScalarLogSlideOperator on codon.kappa): same multiplicative
                // log-space RW on κ; op logHR = `ln(κ') − ln(κ)`.  Only pooled when sample_kappa.
                let gy = gy94.as_mut().unwrap();
                let cur_kappa = gy.sampled.kappa;
                // Same ln→exp σ round-trip as omegaSlide (see the comment there) — bit-identical to TS.
                let sigma = guarded_slide_sigma(guarded_log_sigma, 17, gy.adapt.sigma);
                let z = sample_normal(rng);
                let new_kappa = cur_kappa * (sigma * z).dexp();
                let op_log_hr = new_kappa.dln() - cur_kappa.dln();
                let (q_prime, _pi_prime) =
                    crate::models::codon::build_gy94_rate_matrix(gy.sampled.omega, new_kappa, &gy.cfg.codon_freqs, gy.cfg.normalize)
                        .expect("gy94 kappaSlide codon matrix build");
                let gy_cur: Gy94PriorArgs = Some((gy.sampled.omega, cur_kappa, gy.prior.omega_shape, gy.prior.omega_rate, gy.prior.kappa_shape, gy.prior.kappa_rate, gy.cfg.sample_kappa));
                let gy_new: Gy94PriorArgs = Some((gy.sampled.omega, new_kappa, gy.prior.omega_shape, gy.prior.omega_rate, gy.prior.kappa_shape, gy.prior.kappa_rate, gy.cfg.sample_kappa));
                let new_ll = engine_likelihood(history, &SubFactor::Folded { q: &q_prime, pi, mix: sub_snap.mix }, &indel_factor, obs_table, trait_model.as_ref());
                let cur_prior = full_prior_from_param(engine_prior(history, *lambda, *mu, *r, None, indel_h, sub_snap, None, gy_cur), *bl_prior_rate, trait_c, history, mode2.as_ref());
                let new_prior = full_prior_from_param(engine_prior(history, *lambda, *mu, *r, None, indel_h, sub_snap, None, gy_new), *bl_prior_rate, trait_c, history, mode2.as_ref());
                let log_accept = op_log_hr + (new_ll - *cur_ll) + (new_prior - cur_prior);
                let accept_draw = rng.random().dln();
                let accepted = kernel_accept(accept_draw, log_accept, &history, &caps);
                if accepted {
                    gy.sampled.kappa = new_kappa;
                    *q = q_prime;
                    *cur_ll = new_ll;
                }
                (17, log_accept, accepted)
            }
            59 => {
                // nuSlide (raser LogSlideOperator on raser.nu): multiplicative log-space RW ν'=ν·exp(σ·z);
                // op logHR = ln(ν')−ln(ν) (TS: log(xNew)−log(x), NOT log(xNew/x)).  σ FIXED (the raser
                // LogSlideOperator.adapt guards `if(!isBurnIn) return` ⇒ never fires at burnIn=0), with the
                // SAME ln→exp round-trip as GY94 (else a 1-ULP σ ⇒ 1-ULP ν' ⇒ ~1e-13 logSub drift).  Rebuilds
                // the m·A COMPOUND Q on accept; the compound stationary π(k,x)=w_k·base_pi is ν-INDEPENDENT ⇒
                // reuse the resident `pi`.  Only logSub (compound at ν') + the ν Gamma prior change.
                let rs = raser.as_mut().unwrap();
                let cur_nu = rs.sampled.nu;
                let sigma = guarded_slide_sigma(guarded_log_sigma, 59, rs.adapt.sigma);
                let z = sample_normal(rng);
                let new_nu = cur_nu * (sigma * z).dexp();
                let op_log_hr = new_nu.dln() - cur_nu.dln();
                let rates = crate::numerics::gamma::yang_gamma_rates(rs.cfg.m, rs.sampled.alpha);
                let sw = vec![1.0 / rs.cfg.m as f64; rs.cfg.m];
                let (q_prime, _pi_prime) = crate::models::raser::build_raser_compound_q(&rs.cfg.base_q, &rs.cfg.base_pi, &rates, new_nu, &sw);
                let new_ll = engine_likelihood(history, &SubFactor::Folded { q: &q_prime, pi, mix: sub_snap.mix }, &indel_factor, obs_table, trait_model.as_ref());
                // FULL sumPrior (engine_prior[bl/indel] + own ν/α Gamma) so a co-registered const term (bl-prior)
                // cancels bit-exactly with the runner's `sumPrior(proposed)−currentPrior` (Finding 1); engine_prior
                // is ν-independent ⇒ identical cur/new ⇒ byte-identical when bl/indel are off (adds 0.0).
                let e_prior = engine_prior(history, *lambda, *mu, *r, None, indel_h, sub_snap, None, None); // bl folded AFTER owner by full_prior_from_param (CLI order; task #83)
                let cur_prior = full_prior_from_param(e_prior + raser_scalar_prior(cur_nu, rs.sampled.alpha, rs.prior.nu_shape, rs.prior.nu_rate, rs.prior.alpha_shape, rs.prior.alpha_rate, rs.cfg.sample_alpha), *bl_prior_rate, trait_c, history, mode2.as_ref());
                let new_prior = full_prior_from_param(e_prior + raser_scalar_prior(new_nu, rs.sampled.alpha, rs.prior.nu_shape, rs.prior.nu_rate, rs.prior.alpha_shape, rs.prior.alpha_rate, rs.cfg.sample_alpha), *bl_prior_rate, trait_c, history, mode2.as_ref());
                let log_accept = op_log_hr + (new_ll - *cur_ll) + (new_prior - cur_prior);
                let accept_draw = rng.random().dln();
                let accepted = kernel_accept(accept_draw, log_accept, &history, &caps);
                if accepted {
                    rs.sampled.nu = new_nu;
                    *q = q_prime;
                    *cur_ll = new_ll;
                }
                (59, log_accept, accepted)
            }
            60 => {
                // alphaSlide (raser LogSlideOperator on raser.gammaAlpha, only when sample_alpha): same
                // multiplicative log-space RW on α; op logHR = ln(α')−ln(α).  Rebuilds the compound (the
                // yang Γ rates change with α); the compound stationary is α-INDEPENDENT ⇒ reuse `pi`.
                let rs = raser.as_mut().unwrap();
                let cur_alpha = rs.sampled.alpha;
                let sigma = guarded_slide_sigma(guarded_log_sigma, 60, rs.adapt.sigma);
                let z = sample_normal(rng);
                let new_alpha = cur_alpha * (sigma * z).dexp();
                let op_log_hr = new_alpha.dln() - cur_alpha.dln();
                let rates = crate::numerics::gamma::yang_gamma_rates(rs.cfg.m, new_alpha);
                let sw = vec![1.0 / rs.cfg.m as f64; rs.cfg.m];
                let (q_prime, _pi_prime) = crate::models::raser::build_raser_compound_q(&rs.cfg.base_q, &rs.cfg.base_pi, &rates, rs.sampled.nu, &sw);
                let new_ll = engine_likelihood(history, &SubFactor::Folded { q: &q_prime, pi, mix: sub_snap.mix }, &indel_factor, obs_table, trait_model.as_ref());
                let e_prior = engine_prior(history, *lambda, *mu, *r, None, indel_h, sub_snap, None, None); // bl folded AFTER owner by full_prior_from_param (CLI order; task #83)
                let cur_prior = full_prior_from_param(e_prior + raser_scalar_prior(rs.sampled.nu, cur_alpha, rs.prior.nu_shape, rs.prior.nu_rate, rs.prior.alpha_shape, rs.prior.alpha_rate, rs.cfg.sample_alpha), *bl_prior_rate, trait_c, history, mode2.as_ref());
                let new_prior = full_prior_from_param(e_prior + raser_scalar_prior(rs.sampled.nu, new_alpha, rs.prior.nu_shape, rs.prior.nu_rate, rs.prior.alpha_shape, rs.prior.alpha_rate, rs.cfg.sample_alpha), *bl_prior_rate, trait_c, history, mode2.as_ref());
                let log_accept = op_log_hr + (new_ll - *cur_ll) + (new_prior - cur_prior);
                let accept_draw = rng.random().dln();
                let accepted = kernel_accept(accept_draw, log_accept, &history, &caps);
                if accepted {
                    rs.sampled.alpha = new_alpha;
                    *q = q_prime;
                    *cur_ll = new_ll;
                }
                (60, log_accept, accepted)
            }
            63 => {
                // fitnessSlide (mutsel MutSelFitnessSlideOperator): pick a uniformly random FREE index
                // (ONE rng draw: `free[min(len-1, floor(rng·len))]`), then an ADDITIVE Gaussian step
                // `F_k += σ·z` (op logHR=0, symmetric).  The rng ORDER is index-pick THEN Box-Muller
                // (u1 then u2 inside sample_normal) — EXACTLY TS.  σ FIXED (adapt burn-in-only ⇒ never at
                // burnIn=0), ln→exp round-trip.  π ∝ (∏φ)·e^{F} DEPENDS on F ⇒ rebuild BOTH q AND pi.
                let ms = mutsel.as_mut().unwrap();
                let len = ms.cfg.free_indices.len();
                let idx_draw = rng.random();
                let sel = ((idx_draw * len as f64).floor() as usize).min(len - 1);
                let k = ms.cfg.free_indices[sel];
                let z = sample_normal(rng);
                let sigma = guarded_slide_sigma(guarded_log_sigma, 63, ms.adapt.sigma_fitness);
                let mut new_fitness = ms.sampled.fitness.clone();
                new_fitness[k] = ms.sampled.fitness[k] + sigma * z;
                let (q_prime, pi_prime) = ms.build_q(&new_fitness, ms.sampled.kappa);
                let new_ll = engine_likelihood(history, &SubFactor::Folded { q: &q_prime, pi: &pi_prime, mix: sub_snap.mix }, &indel_factor, obs_table, trait_model.as_ref());
                // FULL sumPrior (engine_prior[bl/indel] + own fitness prior) — Finding 1; fitness-independent
                // engine_prior cancels ⇒ byte-identical when bl/indel off.
                let e_prior = engine_prior(history, *lambda, *mu, *r, None, indel_h, sub_snap, None, None); // bl folded AFTER owner by full_prior_from_param (CLI order; task #83)
                let cur_prior = full_prior_from_param(e_prior + mutsel_scalar_prior(&ms.sampled.fitness, &ms.cfg.free_indices, ms.prior.fitness_prior_sd, ms.sampled.kappa, ms.prior.kappa_shape, ms.prior.kappa_rate, ms.cfg.sample_kappa), *bl_prior_rate, trait_c, history, mode2.as_ref());
                let new_prior = full_prior_from_param(e_prior + mutsel_scalar_prior(&new_fitness, &ms.cfg.free_indices, ms.prior.fitness_prior_sd, ms.sampled.kappa, ms.prior.kappa_shape, ms.prior.kappa_rate, ms.cfg.sample_kappa), *bl_prior_rate, trait_c, history, mode2.as_ref());
                let log_accept = (new_ll - *cur_ll) + (new_prior - cur_prior); // op logHR 0 (additive symmetric)
                let accept_draw = rng.random().dln();
                let accepted = kernel_accept(accept_draw, log_accept, &history, &caps);
                if accepted {
                    ms.sampled.fitness = new_fitness;
                    *q = q_prime;
                    *pi = pi_prime; // π changes with the fitness (UNLIKE GY94)
                    *cur_ll = new_ll;
                }
                (63, log_accept, accepted)
            }
            64 => {
                // kappaSlide (mutsel MutSelKappaSlideOperator): multiplicative log-space RW κ'=κ·exp(σ·z);
                // op logHR = ln(κ')−ln(κ).  π ∝ (∏φ)·e^{F} is κ-INDEPENDENT ⇒ reuse the resident `pi`
                // (build recomputes the SAME π); rebuild only `q`.  σ FIXED, ln→exp round-trip.
                let ms = mutsel.as_mut().unwrap();
                let cur_kappa = ms.sampled.kappa;
                let sigma = guarded_slide_sigma(guarded_log_sigma, 64, ms.adapt.sigma_kappa);
                let z = sample_normal(rng);
                let new_kappa = cur_kappa * (sigma * z).dexp();
                let op_log_hr = new_kappa.dln() - cur_kappa.dln();
                let (q_prime, _pi_prime) = ms.build_q(&ms.sampled.fitness, new_kappa);
                let new_ll = engine_likelihood(history, &SubFactor::Folded { q: &q_prime, pi, mix: sub_snap.mix }, &indel_factor, obs_table, trait_model.as_ref());
                let e_prior = engine_prior(history, *lambda, *mu, *r, None, indel_h, sub_snap, None, None); // bl folded AFTER owner by full_prior_from_param (CLI order; task #83)
                let cur_prior = full_prior_from_param(e_prior + mutsel_scalar_prior(&ms.sampled.fitness, &ms.cfg.free_indices, ms.prior.fitness_prior_sd, cur_kappa, ms.prior.kappa_shape, ms.prior.kappa_rate, ms.cfg.sample_kappa), *bl_prior_rate, trait_c, history, mode2.as_ref());
                let new_prior = full_prior_from_param(e_prior + mutsel_scalar_prior(&ms.sampled.fitness, &ms.cfg.free_indices, ms.prior.fitness_prior_sd, new_kappa, ms.prior.kappa_shape, ms.prior.kappa_rate, ms.cfg.sample_kappa), *bl_prior_rate, trait_c, history, mode2.as_ref());
                let log_accept = op_log_hr + (new_ll - *cur_ll) + (new_prior - cur_prior);
                let accept_draw = rng.random().dln();
                let accepted = kernel_accept(accept_draw, log_accept, &history, &caps);
                if accepted {
                    ms.sampled.kappa = new_kappa;
                    *q = q_prime;
                    *cur_ll = new_ll;
                }
                (64, log_accept, accepted)
            }
            65 => {
                // reassignGibbs (codonSiteOmega SiteOmegaReassignGibbsOperator): per-column exact
                // full-conditional draw `p(z_c=g) ∝ w_g·f_c(g)` over the fixed ω-grid.  kind:'gibbs' ⇒
                // deterministic accept, but the runner reports `logHR = (newLL−curLL)+(newPrior−curPrior)`
                // (mcmc-runner.ts:4503 sets `p.logHR = logAccept` before kernelAccept).  new_ll = the full
                // override sub (fresh Σ over the new z, matching the runner's newLogLikelihood sum order) +
                // indel; the site-ω prior Δ is `Σ Δn_g·ln w_g` (w unchanged).  No accept draw.
                let rs = site_omega.as_mut().unwrap();
                // FULL sumPrior (engine_prior[bl/indel] + own site-ω prior) — Finding 1; engine_prior is
                // z-INDEPENDENT (bl unchanged by the sweep) ⇒ cancels ⇒ byte-identical when bl/indel off.
                let e_prior = engine_prior(history, *lambda, *mu, *r, None, indel_h, sub_snap, None, None); // bl folded AFTER owner by full_prior_from_param (CLI order; task #83)
                let cur_prior_so = full_prior_from_param(e_prior + site_omega_log_prior(rs, history), *bl_prior_rate, trait_c, history, mode2.as_ref());
                site_omega_reassign_sweep(history, rs, rng, obs_table); // mutates rs.z_map (two-phase rng order)
                let new_ll = engine_likelihood(history, &SubFactor::SiteOmega(rs), &indel_factor, obs_table, trait_model.as_ref());
                let new_prior_so = full_prior_from_param(e_prior + site_omega_log_prior(rs, history), *bl_prior_rate, trait_c, history, mode2.as_ref());
                let log_hr = (new_ll - *cur_ll) + (new_prior_so - cur_prior_so);
                *cur_ll = new_ll;
                (65, log_hr, true)
            }
            66 => {
                // weightGibbs (codonSiteOmega SiteOmegaWeightGibbsOperator): conjugate Dirichlet draw
                // `w | z ~ Dir(δ + n)` (n = omega_block_sizes, full-G).  kind:'gibbs' ⇒ deterministic accept;
                // the sub override is w-INDEPENDENT ⇒ ΔLL=0 exactly, so the reported logHR = Δ(site-ω prior).
                // Reuse the GTR-validated `block_gibbs::sample_dirichlet` (== TS `sampleDirichlet` bit-for-bit).
                let rs = site_omega.as_mut().unwrap();
                // FULL sumPrior (engine_prior[bl/indel] + own site-ω prior) — Finding 1; w-independent engine_prior
                // cancels ⇒ byte-identical when bl/indel off.
                let e_prior = engine_prior(history, *lambda, *mu, *r, None, indel_h, sub_snap, None, None); // bl folded AFTER owner by full_prior_from_param (CLI order; task #83)
                let cur_prior_so = full_prior_from_param(e_prior + site_omega_log_prior(rs, history), *bl_prior_rate, trait_c, history, mode2.as_ref());
                let n = omega_block_sizes(rs, history);
                let post: Vec<f64> = n.iter().map(|&ng| rs.prior.delta + ng as f64).collect();
                rs.sampled.weights = crate::kernels::block_gibbs::sample_dirichlet(&post, rng);
                let new_prior_so = full_prior_from_param(e_prior + site_omega_log_prior(rs, history), *bl_prior_rate, trait_c, history, mode2.as_ref());
                (66, new_prior_so - cur_prior_so, true) // ΔLL=0 (w doesn't enter the sub override); cur_ll unchanged
            }
            112 => {
                // reassignGibbs (raserPerSite SiteNuReassignGibbsOperator): per-column exact full-conditional
                // `p(z_c=g) ∝ w_g·f_c(g)` over the FIXED ν-grid (m·A COMPOUND generators).  kind:'gibbs' ⇒
                // deterministic accept; the runner reports `logHR = (newLL−curLL)+(newPrior−curPrior)`.  TWIN of
                // arm 65 (site_omega) — the compound grid + the m·A leaf-broadcast obs_table are the only diff.
                let rs = site_nu.as_mut().unwrap();
                // FULL sumPrior (engine_prior[bl/indel] + own raserPerSite prior) — #74; engine_prior is
                // z-INDEPENDENT (bl unchanged by the sweep) ⇒ cancels ⇒ byte-identical when bl/indel off.
                let e_prior = engine_prior(history, *lambda, *mu, *r, None, indel_h, sub_snap, None, None); // bl folded AFTER owner (task #83)
                let cur_prior_sn = full_prior_from_param(e_prior + site_nu_log_prior(rs, history), *bl_prior_rate, trait_c, history, mode2.as_ref());
                site_nu_reassign_sweep(history, rs, rng, obs_table); // mutates rs.z_map (two-phase rng order)
                let new_ll = engine_likelihood(history, &SubFactor::SiteNu(rs), &indel_factor, obs_table, trait_model.as_ref());
                let new_prior_sn = full_prior_from_param(e_prior + site_nu_log_prior(rs, history), *bl_prior_rate, trait_c, history, mode2.as_ref());
                let log_hr = (new_ll - *cur_ll) + (new_prior_sn - cur_prior_sn);
                *cur_ll = new_ll;
                (112, log_hr, true)
            }
            113 => {
                // weightGibbs (raserPerSite SiteNuWeightGibbsOperator): conjugate `w | z ~ Dir(δ + n)` (n =
                // nu_block_sizes, full-G).  kind:'gibbs' ⇒ deterministic accept; the sub override is
                // w-INDEPENDENT ⇒ ΔLL=0 exactly ⇒ reported logHR = Δ(raserPerSite prior).  TWIN of arm 66.
                let rs = site_nu.as_mut().unwrap();
                let e_prior = engine_prior(history, *lambda, *mu, *r, None, indel_h, sub_snap, None, None); // bl folded AFTER owner (task #83)
                let cur_prior_sn = full_prior_from_param(e_prior + site_nu_log_prior(rs, history), *bl_prior_rate, trait_c, history, mode2.as_ref());
                let n = nu_block_sizes(rs, history);
                let post: Vec<f64> = n.iter().map(|&ng| rs.prior.delta + ng as f64).collect();
                rs.sampled.weights = crate::kernels::block_gibbs::sample_dirichlet(&post, rng);
                let new_prior_sn = full_prior_from_param(e_prior + site_nu_log_prior(rs, history), *bl_prior_rate, trait_c, history, mode2.as_ref());
                (113, new_prior_sn - cur_prior_sn, true) // ΔLL=0 (w doesn't enter the sub override); cur_ll unchanged
            }
            114 => {
                // mixfragExtSlide (port of MixfragExtSlideOperator): pick f = min(F-1, ⌊rng·F⌋), logit-slide r_f
                // (`r' = expit(logit(r) + σ·sample_normal)`), op logHR = Jacobian `ln[r'(1−r')/(r(1−r))]` (−∞ if
                // non-finite ⇒ clean reject).  new_ll rebuilds the Override with the PROPOSED mixture (only
                // logIndel changes; the sub factor dispatches via `sub_owner.sub_factor` so a composed sub owner cancels).
                // new_prior swaps the mixfrag term current→proposed (owner_prior already carries the current one).
                let cfg = mixfrag_sample.as_ref().unwrap();
                let cur = mixfrag.as_ref().unwrap().clone();
                let fcount = cur.exts.len();
                let f = ((rng.random() * fcount as f64).floor() as usize).min(fcount - 1);
                let r_f = cur.exts[f];
                let z = sample_normal(rng);
                let y = (r_f / (1.0 - r_f)).dln() + mixfrag_sigma[0] * z;
                let r_n = 1.0 / (1.0 + (-y).dexp());
                let op_log_hr = { let l = ((r_n * (1.0 - r_n)) / (r_f * (1.0 - r_f))).dln(); if l.is_finite() { l } else { f64::NEG_INFINITY } };
                let mut proposed = cur.clone();
                proposed.exts[f] = r_n;
                let ga = gtr.as_ref().map(|gm| (gm.sampled.exch.as_slice(), gm.sampled.freq.as_slice(), gm.prior.a_rho, gm.prior.b_rho, gm.prior.a_pi));
                let new_indel = IndelFactor::Override { lambda: *lambda, mu: *mu, mixture: &proposed, temp_indel: *t_indel };
                let new_ll = engine_likelihood(history, &sub_owner.sub_factor(q, pi, sub_snap.mix), &new_indel, obs_table, trait_model.as_ref());
                let mixfrag_prior_new = mixfrag_log_prior(&proposed, cfg.weight_conc);
                let cur_prior = full_prior_from_param(engine_prior(history, *lambda, *mu, *r, None, indel_h, sub_snap, ga, gy94_args) + owner_prior, *bl_prior_rate, trait_c, history, mode2.as_ref());
                let new_prior = full_prior_from_param(engine_prior(history, *lambda, *mu, *r, None, indel_h, sub_snap, ga, gy94_args) + owner_prior - mixfrag_prior_cur + mixfrag_prior_new, *bl_prior_rate, trait_c, history, mode2.as_ref());
                let log_accept = op_log_hr + (new_ll - *cur_ll) + (new_prior - cur_prior);
                let accepted = kernel_accept(rng.random().dln(), log_accept, &history, &caps);
                if accepted {
                    *mixfrag.as_mut().unwrap() = proposed;
                    *cur_ll = new_ll;
                }
                (114, log_accept, accepted)
            }
            115 => {
                // mixfragWeightSlide (port of MixfragWeightSlideOperator): pick i≠j via `i=min(F-1,⌊rng·F⌋);
                // j=min(F-2,⌊rng·(F-1)⌋); if(j≥i)j++` (EXACTLY 2 rng draws before the Box-Muller — bit-critical
                // lockstep), hold s=w_i+w_j, logit-slide p=w_i/s; w_i'=s·p', w_j'=s·(1−p').  Jacobian logHR
                // `ln[p'(1−p')/(p(1−p))]`.  Simplex-preserving.  ΔLL + prior as in 114.
                let cfg = mixfrag_sample.as_ref().unwrap();
                let cur = mixfrag.as_ref().unwrap().clone();
                let fcount = cur.weights.len();
                let i = ((rng.random() * fcount as f64).floor() as usize).min(fcount - 1);
                let mut j = ((rng.random() * (fcount - 1) as f64).floor() as usize).min(fcount - 2);
                if j >= i { j += 1; }
                let wi = cur.weights[i];
                let wj = cur.weights[j];
                let s = wi + wj;
                let p = wi / s;
                let z = sample_normal(rng);
                let y = (p / (1.0 - p)).dln() + mixfrag_sigma[1] * z;
                let p_n = 1.0 / (1.0 + (-y).dexp());
                let op_log_hr = { let l = ((p_n * (1.0 - p_n)) / (p * (1.0 - p))).dln(); if l.is_finite() { l } else { f64::NEG_INFINITY } };
                let mut proposed = cur.clone();
                proposed.weights[i] = s * p_n;
                proposed.weights[j] = s * (1.0 - p_n);
                let ga = gtr.as_ref().map(|gm| (gm.sampled.exch.as_slice(), gm.sampled.freq.as_slice(), gm.prior.a_rho, gm.prior.b_rho, gm.prior.a_pi));
                let new_indel = IndelFactor::Override { lambda: *lambda, mu: *mu, mixture: &proposed, temp_indel: *t_indel };
                let new_ll = engine_likelihood(history, &sub_owner.sub_factor(q, pi, sub_snap.mix), &new_indel, obs_table, trait_model.as_ref());
                let mixfrag_prior_new = mixfrag_log_prior(&proposed, cfg.weight_conc);
                let cur_prior = full_prior_from_param(engine_prior(history, *lambda, *mu, *r, None, indel_h, sub_snap, ga, gy94_args) + owner_prior, *bl_prior_rate, trait_c, history, mode2.as_ref());
                let new_prior = full_prior_from_param(engine_prior(history, *lambda, *mu, *r, None, indel_h, sub_snap, ga, gy94_args) + owner_prior - mixfrag_prior_cur + mixfrag_prior_new, *bl_prior_rate, trait_c, history, mode2.as_ref());
                let log_accept = op_log_hr + (new_ll - *cur_ll) + (new_prior - cur_prior);
                let accepted = kernel_accept(rng.random().dln(), log_accept, &history, &caps);
                if accepted {
                    *mixfrag.as_mut().unwrap() = proposed;
                    *cur_ll = new_ll;
                }
                (115, log_accept, accepted)
            }
            // ★ 2026-10-28 sweep — this arm used to be `bo_code if bo_code >= 67 && has_branch_omega`,
            // with NO UPPER BOUND, so with branch-ω resident it SWALLOWED every later op family: SEIR
            // 99-103 and trait-CTMC 104-107 fell in here and indexed `rs.grid_omegas[code − 67]`.
            // MEASURED: `--branch-omega ... --seir-phydyn` panicked (exit 101) with "index out of bounds:
            // the len is 2 but the index is 33" — 100 (seirphydyn.gammaSlide) − 67 = 33 against a len-2
            // grid — while TS ran it fine.  The bound is the OWNER's class count, so the arm now claims
            // EXACTLY its own `67..67+C` range and every future family above 67 is unaffected.
            bo_code if has_branch_omega && bo_code >= 67 && (bo_code as usize) < 67 + c_bo => {
                // branch-ω ClassOmegaSlide (code 67+c): multiplicative log-space RW MH on ω-class `c`:
                // ω' = ω·exp(exp(logSigma)·N(0,1)), op logHR = ln(ω')−ln(ω) (port of ClassOmegaSlideOperator).
                // σ FIXED at burnIn=0 (its adapt guards `if !isBurnIn return` ⇒ NO iter-99 finalise, UNLIKE
                // GY94/indel); ln→exp round-trip on σ matches TS `Util.exp(logSigma)`.  Rebuild the masked peel
                // for new_ll (the changed ω_c reshapes only its class's branches; other ω's cancel in Δprior).
                let c = (bo_code - 67) as usize;
                let rs = branch_omega.as_mut().unwrap();
                let cur_omega = rs.sampled.grid_omegas[c];
                let sigma = guarded_slide_sigma(guarded_log_sigma, bo_code as usize, rs.adapt.sigma[c]);
                let z = sample_normal(rng);
                let new_omega = cur_omega * (sigma * z).dexp();
                let op_log_hr = new_omega.dln() - cur_omega.dln();
                // FULL sumPrior differences: engine_prior (bl/indel/+I+Γ — ω-INDEPENDENT ⇒ identical at cur/new)
                // PLUS the full-Σ_c branch-ω Gamma.  This mirrors the runner's `sumPrior(proposed) − currentPrior`
                // (a difference over ALL terms) EXACTLY: the other classes' Gamma cancels within branch_omega_log_prior,
                // and the bl/indel terms cancel because engine_prior(cur)==engine_prior(new) (byte-identical to the old
                // `branch_omega_log_prior`-only form when bl-prior/indel are off, since engine_prior==0 ⇒ (0+a)−(0+b)=a−b;
                // correct when they are on — the shared prior no longer FP-fails to cancel).  branch-ω owns sub ⇒ gtr/gy94 None.
                let cur_prior = full_prior_from_param(engine_prior(history, *lambda, *mu, *r, None, indel_h, sub_snap, None, None) + branch_omega_log_prior(rs), *bl_prior_rate, trait_c, history, mode2.as_ref());
                rs.sampled.grid_omegas[c] = new_omega;
                let new_ll = engine_likelihood(history, &SubFactor::BranchOmega(rs), &indel_factor, obs_table, trait_model.as_ref());
                let new_prior = full_prior_from_param(engine_prior(history, *lambda, *mu, *r, None, indel_h, sub_snap, None, None) + branch_omega_log_prior(rs), *bl_prior_rate, trait_c, history, mode2.as_ref());
                let log_accept = op_log_hr + (new_ll - *cur_ll) + (new_prior - cur_prior);
                let accept_draw = rng.random().dln();
                let accepted = kernel_accept(accept_draw, log_accept, &history, &caps);
                if accepted {
                    *cur_ll = new_ll;
                } else {
                    rs.sampled.grid_omegas[c] = cur_omega; // revert
                }
                (bo_code, log_accept, accepted)
            }
            71 => {
                // branch-site-ω reassignGibbs: per-column 4-class draw `p(z_c=k) ∝ p_k·f_c(k)` (kind:'gibbs',
                // deterministic accept; the runner reports Δll+Δprior).  Full sumPrior (e_prior[bl/indel] +
                // branch-site prior) — e_prior is z-independent ⇒ cancels; new_ll = full override (new z) + indel.
                let rs = branch_site_omega.as_mut().unwrap();
                let e_prior = engine_prior(history, *lambda, *mu, *r, None, indel_h, sub_snap, None, None); // bl folded AFTER owner by full_prior_from_param (CLI order; task #83)
                let cur_prior_bs = full_prior_from_param(e_prior + branch_site_omega_log_prior(rs, history), *bl_prior_rate, trait_c, history, mode2.as_ref());
                branch_site_reassign_sweep(history, rs, rng, obs_table); // mutates rs.z_map (two-phase rng)
                let new_ll = engine_likelihood(history, &SubFactor::BranchSiteOmega(rs), &indel_factor, obs_table, trait_model.as_ref());
                let new_prior_bs = full_prior_from_param(e_prior + branch_site_omega_log_prior(rs, history), *bl_prior_rate, trait_c, history, mode2.as_ref());
                let log_hr = (new_ll - *cur_ll) + (new_prior_bs - cur_prior_bs);
                *cur_ll = new_ll;
                (71, log_hr, true)
            }
            72 => {
                // branch-site-ω weightGibbs: conjugate Dirichlet `p | z ~ Dir(δ + n)` (kind:'gibbs').  ΔLL=0
                // (w doesn't enter the override) ⇒ report Δ(sumPrior) = e_prior cancels + Δ(branch-site prior).
                let rs = branch_site_omega.as_mut().unwrap();
                let e_prior = engine_prior(history, *lambda, *mu, *r, None, indel_h, sub_snap, None, None); // bl folded AFTER owner by full_prior_from_param (CLI order; task #83)
                let cur_prior_bs = full_prior_from_param(e_prior + branch_site_omega_log_prior(rs, history), *bl_prior_rate, trait_c, history, mode2.as_ref());
                let n = branch_site_block_sizes(rs, history);
                let post: Vec<f64> = (0..4).map(|k| rs.prior.delta + n[k] as f64).collect();
                rs.sampled.weights = crate::kernels::block_gibbs::sample_dirichlet(&post, rng);
                let new_prior_bs = full_prior_from_param(e_prior + branch_site_omega_log_prior(rs, history), *bl_prior_rate, trait_c, history, mode2.as_ref());
                (72, new_prior_bs - cur_prior_bs, true) // ΔLL=0; cur_ll unchanged
            }
            73 | 74 => {
                // branch-site-ω omega0Slide(73) / omega2Slide(74): multiplicative log-space RW MH (port of
                // OmegaSlideOperator).  σ FIXED at burnIn=0 (adapt guards isBurnIn ⇒ no iter-99 finalise).  ω2<1
                // ⇒ the prior's ω2≥1 reject makes new_prior −∞ ⇒ auto-reject (Hastings symmetry intact — the
                // constraint lives in the prior, not the kernel).  Full sumPrior differences.
                let rs = branch_site_omega.as_mut().unwrap();
                let is_omega2 = axis == 74;
                let (cur, sigma) = if is_omega2 { (rs.sampled.omega2, guarded_slide_sigma(guarded_log_sigma, 74, rs.adapt.sigma2)) } else { (rs.sampled.omega0, guarded_slide_sigma(guarded_log_sigma, 73, rs.adapt.sigma0)) };
                let z = sample_normal(rng);
                let new = cur * (sigma * z).dexp();
                let op_log_hr = new.dln() - cur.dln();
                let e_prior = engine_prior(history, *lambda, *mu, *r, None, indel_h, sub_snap, None, None); // bl folded AFTER owner by full_prior_from_param (CLI order; task #83)
                let cur_prior_bs = full_prior_from_param(e_prior + branch_site_omega_log_prior(rs, history), *bl_prior_rate, trait_c, history, mode2.as_ref());
                if is_omega2 { rs.sampled.omega2 = new; } else { rs.sampled.omega0 = new; }
                let new_ll = engine_likelihood(history, &SubFactor::BranchSiteOmega(rs), &indel_factor, obs_table, trait_model.as_ref());
                let new_prior_bs = full_prior_from_param(e_prior + branch_site_omega_log_prior(rs, history), *bl_prior_rate, trait_c, history, mode2.as_ref()); // −∞ if new ω2<1
                let log_accept = op_log_hr + (new_ll - *cur_ll) + (new_prior_bs - cur_prior_bs);
                let accept_draw = rng.random().dln();
                let accepted = kernel_accept(accept_draw, log_accept, &history, &caps);
                if accepted {
                    *cur_ll = new_ll;
                } else if is_omega2 {
                    rs.sampled.omega2 = cur;
                } else {
                    rs.sampled.omega0 = cur;
                }
                (axis, log_accept, accepted)
            }
            75 => {
                // MutSel-sites reassignGibbs: per-column exact full-conditional draw `p(z_c=k) ∝ w_k·f_c(k)`
                // over the K SAMPLED fitness profiles (kind:'gibbs', deterministic accept; the runner reports
                // Δll+Δprior).  Full sumPrior (e_prior[bl/indel] + mutsel-sites prior) — e_prior is z-INDEPENDENT
                // ⇒ cancels; new_ll = full override (new z) + indel.  new_ll matches the runner's newLL sum order.
                let rs = mutsel_sites.as_mut().unwrap();
                let e_prior = engine_prior(history, *lambda, *mu, *r, None, indel_h, sub_snap, None, None); // bl folded AFTER owner by full_prior_from_param (CLI order; task #83)
                let cur_prior_ms = full_prior_from_param(e_prior + mutsel_sites_log_prior(rs, history), *bl_prior_rate, trait_c, history, mode2.as_ref());
                mutsel_sites_reassign_sweep(history, rs, rng, obs_table); // mutates rs.z_map (one draw/column, build_msa order)
                let new_ll = engine_likelihood(history, &SubFactor::MutSelSites(rs), &indel_factor, obs_table, trait_model.as_ref());
                let new_prior_ms = full_prior_from_param(e_prior + mutsel_sites_log_prior(rs, history), *bl_prior_rate, trait_c, history, mode2.as_ref());
                let log_hr = (new_ll - *cur_ll) + (new_prior_ms - cur_prior_ms);
                *cur_ll = new_ll;
                (75, log_hr, true)
            }
            76 => {
                // MutSel-sites weightGibbs: conjugate Dirichlet `w | z ~ Dir(δ + n)` (kind:'gibbs').  ΔLL=0
                // (w doesn't enter the override) ⇒ report Δ(sumPrior) = e_prior cancels + Δ(mutsel-sites prior).
                let rs = mutsel_sites.as_mut().unwrap();
                let e_prior = engine_prior(history, *lambda, *mu, *r, None, indel_h, sub_snap, None, None); // bl folded AFTER owner by full_prior_from_param (CLI order; task #83)
                let cur_prior_ms = full_prior_from_param(e_prior + mutsel_sites_log_prior(rs, history), *bl_prior_rate, trait_c, history, mode2.as_ref());
                let n = mutsel_sites_block_sizes(rs, history);
                let post: Vec<f64> = (0..rs.k()).map(|k| rs.prior.delta + n[k] as f64).collect();
                rs.sampled.weights = crate::kernels::block_gibbs::sample_dirichlet(&post, rng);
                let new_prior_ms = full_prior_from_param(e_prior + mutsel_sites_log_prior(rs, history), *bl_prior_rate, trait_c, history, mode2.as_ref());
                (76, new_prior_ms - cur_prior_ms, true) // ΔLL=0; cur_ll unchanged
            }
            77 => {
                // MutSel-sites fitnessSlide (MutSelSitesFitnessSlideOperator): pick a random CLASS (1 rng), then
                // a random FREE AA (1 rng), then an ADDITIVE Gaussian step `F_k[a] += σ·z` (op logHR=0, symmetric;
                // 2 rng in sample_normal, u1 THEN u2 — EXACTLY TS's kk→a→Box-Muller order).  σ FIXED at burnIn=0
                // (adapt is burn-in-only ⇒ never fires at burnIn=0; NO iter-99 finalise), ln→exp round-trip.  A
                // profile change rebuilds that class's per-column f_c(k) ⇒ new_ll = the full override; revert on reject.
                let rs = mutsel_sites.as_mut().unwrap();
                let k_count = rs.k();
                let kk = ((rng.random() * k_count as f64).floor() as usize).min(k_count - 1);
                let len = rs.cfg.free_indices.len();
                let sel = ((rng.random() * len as f64).floor() as usize).min(len - 1);
                let a = rs.cfg.free_indices[sel];
                let z = sample_normal(rng);
                let sigma = guarded_slide_sigma(guarded_log_sigma, 77, rs.adapt.sigma_fitness);
                let cur_val = rs.sampled.profiles[kk][a];
                // FULL sumPrior (engine_prior[bl/indel] + own mutsel-sites prior) — Finding 1; profile-independent
                // engine_prior cancels ⇒ byte-identical when bl/indel off.
                let e_prior = engine_prior(history, *lambda, *mu, *r, None, indel_h, sub_snap, None, None); // bl folded AFTER owner by full_prior_from_param (CLI order; task #83)
                let cur_prior_ms = full_prior_from_param(e_prior + mutsel_sites_log_prior(rs, history), *bl_prior_rate, trait_c, history, mode2.as_ref());
                rs.sampled.profiles[kk][a] = cur_val + sigma * z;
                let new_ll = engine_likelihood(history, &SubFactor::MutSelSites(rs), &indel_factor, obs_table, trait_model.as_ref());
                let new_prior_ms = full_prior_from_param(e_prior + mutsel_sites_log_prior(rs, history), *bl_prior_rate, trait_c, history, mode2.as_ref());
                let log_accept = (new_ll - *cur_ll) + (new_prior_ms - cur_prior_ms); // op logHR 0 (additive symmetric)
                let accept_draw = rng.random().dln();
                let accepted = kernel_accept(accept_draw, log_accept, &history, &caps);
                if accepted {
                    *cur_ll = new_ll;
                } else {
                    rs.sampled.profiles[kk][a] = cur_val; // revert
                }
                (77, log_accept, accepted)
            }
            78 => {
                // CAT reassignGibbs (CatReassignGibbsOperator, Neal Algorithm 8): the growable-K DP site
                // reassignment sweep.  kind:'gibbs' ⇒ deterministic accept; the runner reports Δll+Δprior.  The
                // sweep mutates z + profiles + K; new_ll = the full CAT override under the new state.  Full
                // sumPrior (e_prior[bl/indel] + cat prior) — e_prior is z/profile-independent ⇒ cancels.
                let rs = cat.as_mut().unwrap();
                let e_prior = engine_prior(history, *lambda, *mu, *r, None, indel_h, sub_snap, None, None); // bl folded AFTER owner by full_prior_from_param (CLI order; task #83)
                let cur_prior = full_prior_from_param(e_prior + cat_log_prior(rs, history), *bl_prior_rate, trait_c, history, mode2.as_ref());
                cat_reassign_sweep(history, rs, rng, obs_table); // mutates rs.z_map + rs.profiles (Neal Alg-8 rng order)
                let new_ll = engine_likelihood(history, &SubFactor::Cat(rs), &indel_factor, obs_table, trait_model.as_ref());
                let new_prior = full_prior_from_param(e_prior + cat_log_prior(rs, history), *bl_prior_rate, trait_c, history, mode2.as_ref());
                let log_hr = (new_ll - *cur_ll) + (new_prior - cur_prior);
                *cur_ll = new_ll;
                (78, log_hr, true)
            }
            79 => {
                // CAT alphaZSlice (CatAlphaSliceOperator): a stepping-out slice sampler on t=ln(α_c) against
                // `crpLogDensity(blockSizes, e^t) + (shape-1)·t − rate·e^t + t` (Ewens over the CURRENT
                // occupancies + Gamma prior + the log-α Jacobian).  kind:'gibbs' ⇒ deterministic accept (NO
                // accept draw); the runner reports Δ(sumPrior) (ΔLL=0 — α is a prior-only param, not in the
                // CAT likelihood).  The internal density's blockSizes are FIRST-APPEARANCE order (TS
                // catBlockSizes, unsorted) — DISTINCT from cat_log_prior's sorted crp.
                let rs = cat.as_mut().unwrap();
                let bs_fa = cat_block_sizes_first_appearance(rs, history);
                let shape = rs.prior.alpha_shape;
                let rate = rs.prior.alpha_rate;
                let width = rs.cfg.slice_width;
                let g = |t: f64| -> f64 { let al = t.dexp(); crp_log_density(&bs_fa, al) + (shape - 1.0) * t - rate * al + t };
                let t0 = rs.sampled.alpha_z.dln();
                let t_new = slice_sample(&g, t0, width, 50, rng);
                let alpha_new = t_new.dexp();
                // Reported logHR = full sumPrior diff (gibbs, ΔLL=0): e_prior cancels + Δ(cat prior over α).
                let e_prior = engine_prior(history, *lambda, *mu, *r, None, indel_h, sub_snap, None, None); // bl folded AFTER owner by full_prior_from_param (CLI order; task #83)
                let cur_prior = full_prior_from_param(e_prior + cat_log_prior(rs, history), *bl_prior_rate, trait_c, history, mode2.as_ref());
                rs.sampled.alpha_z = alpha_new;
                let new_prior = full_prior_from_param(e_prior + cat_log_prior(rs, history), *bl_prior_rate, trait_c, history, mode2.as_ref());
                (79, new_prior - cur_prior, true) // gibbs: deterministic accept; cur_ll unchanged (α ∉ likelihood)
            }
            80 => {
                // CAT profileSlide (CatProfileSlideOperator): pick one occupied class in FIRST-APPEARANCE order
                // (`cat_occupied_first_appearance` == TS `[...new Set(msa.map(classOf))]`), then a Dirichlet-RW MH
                // π'~Dir(κ·π) on that class's profile; op logHR = logDir(π|κ·π') − logDir(π'|κ·π).  A non-finite
                // HR (a component underflowing κ·π→0) is a clean self-reject (state unchanged; the accept draw is
                // still taken, matching TS's `logHR=-∞` + the runner's unconditional accept draw).  new_ll = the
                // full CAT override under π'.  rng order: class-pick(1) → sample_dirichlet(A) → accept(1).
                let rs = cat.as_mut().unwrap();
                let occupied = cat_occupied_first_appearance(rs, history);
                let n = occupied.len();
                let e_prior = engine_prior(history, *lambda, *mu, *r, None, indel_h, sub_snap, None, None); // bl folded AFTER owner by full_prior_from_param (CLI order; task #83)
                if n == 0 || rs.sampled.profiles.is_empty() {
                    // TS no-op proposal (logHR 0, state unchanged); the runner still draws the accept.
                    let ad = rng.random().dln();
                    let accepted = kernel_accept(ad, 0.0, &history, &caps);
                    (80, 0.0, accepted)
                } else {
                    let pick = ((rng.random() * n as f64).floor() as usize).min(n - 1);
                    let c = occupied[pick];
                    let pi_old = rs.sampled.profiles[c].clone();
                    let alpha_fwd: Vec<f64> = pi_old.iter().map(|&p| rs.cfg.profile_kappa * p).collect();
                    let pi_new = crate::kernels::block_gibbs::sample_dirichlet(&alpha_fwd, rng);
                    let alpha_rev: Vec<f64> = pi_new.iter().map(|&p| rs.cfg.profile_kappa * p).collect();
                    let op_log_hr = crate::kernels::block_gibbs::log_dirichlet_density(&pi_old, &alpha_rev) - crate::kernels::block_gibbs::log_dirichlet_density(&pi_new, &alpha_fwd);
                    if !op_log_hr.is_finite() {
                        let _ad = rng.random().dln(); // accept draw still consumed (TS logHR=-∞ ⇒ reject)
                        (80, f64::NEG_INFINITY, false)
                    } else {
                        let cur_prior = full_prior_from_param(e_prior + cat_log_prior(rs, history), *bl_prior_rate, trait_c, history, mode2.as_ref());
                        rs.sampled.profiles[c] = pi_new;
                        let new_ll = engine_likelihood(history, &SubFactor::Cat(rs), &indel_factor, obs_table, trait_model.as_ref());
                        let new_prior = full_prior_from_param(e_prior + cat_log_prior(rs, history), *bl_prior_rate, trait_c, history, mode2.as_ref());
                        let log_accept = op_log_hr + (new_ll - *cur_ll) + (new_prior - cur_prior);
                        let ad = rng.random().dln();
                        let accepted = kernel_accept(ad, log_accept, &history, &caps);
                        if accepted {
                            *cur_ll = new_ll;
                        } else {
                            rs.sampled.profiles[c] = pi_old; // revert
                        }
                        (80, log_accept, accepted)
                    }
                }
            }
            117 => {
                // T2.3 CAT data-informed profile move (CatProfileInformedOperator, cat-moves.ts:345-429): pick
                // one occupied class in FIRST-APPEARANCE order (== TS `[...colByClass.keys()]`, identical to
                // profileSlide's `cat_occupied_first_appearance`), then π'~Dir(n(π)) where n(π) is the exact
                // expected-occupancy pseudo-count (leaf votes + root-marginal E-step).  op logHR = logDir(π|n(π'))
                // − logDir(π'|n(π)) — the REVERSE-E-step firewall (DB-exact: the occupancy statistic affects
                // mixing, never the stationary law).  Non-finite HR ⇒ clean self-reject.  new_ll = the full CAT
                // override under π'.  rng order: class-pick(1) → sample_dirichlet(A) → accept(1) — EXACTLY
                // profileSlide's order (so a mixed profileSlide+profileInformed pool stays rng-synced with TS).
                let rs = cat.as_mut().unwrap();
                let e_prior = engine_prior(history, *lambda, *mu, *r, None, indel_h, sub_snap, None, None);
                // Build the msa + group columns by class in first-appearance order (== TS colByClass over ctx.msa).
                let croot = canonical_root(&history.tree);
                let cdir = directed_topology(&history.tree, croot);
                let cpost = crate::tree::postorder_from_dir(&cdir, croot);
                let cmsa = build_msa(history, croot, &cdir, &cpost);
                let ccanon = canonicalize_tree(&history.tree, croot, rs.cfg.leaf_names.as_ref());
                let mut occupied: Vec<usize> = Vec::new();
                let mut cols_by_class: FxHashMap<usize, Vec<usize>> = FxHashMap::default();
                for (i, col) in cmsa.iter().enumerate() {
                    let c = *rs.sampled.z_map.get(&column_coords_key(col, &ccanon)).unwrap_or(&0);
                    if !cols_by_class.contains_key(&c) {
                        occupied.push(c);
                    }
                    cols_by_class.entry(c).or_default().push(i);
                }
                let n = occupied.len();
                if n == 0 || rs.sampled.profiles.is_empty() {
                    // TS no-op (occupied/profiles empty) — logHR 0, NO class-pick draw; the runner draws accept.
                    let ad = rng.random().dln();
                    (117, 0.0, kernel_accept(ad, 0.0, &history, &caps))
                } else {
                    let pick = ((rng.random() * n as f64).floor() as usize).min(n - 1);
                    let c = occupied[pick];
                    if c >= rs.sampled.profiles.len() {
                        // TS `piOld === undefined` ⇒ return state, logHR 0 (no Dirichlet draw); runner draws accept.
                        let ad = rng.random().dln();
                        (117, 0.0, kernel_accept(ad, 0.0, &history, &caps))
                    } else {
                        let col_idx = cols_by_class.get(&c).cloned().unwrap_or_default();
                        let pi_old = rs.sampled.profiles[c].clone();
                        let delta = rs.cfg.profile_informed_conc;
                        let rho = rs.sampled.rho.clone();
                        let normalize = rs.cfg.normalize;
                        let alpha_fwd = cat_profile_informed_occupancy(history, croot, &cmsa, &col_idx, &pi_old, rho.as_deref(), normalize, delta, obs_table);
                        let pi_new = crate::kernels::block_gibbs::sample_dirichlet(&alpha_fwd, rng);
                        let alpha_rev = cat_profile_informed_occupancy(history, croot, &cmsa, &col_idx, &pi_new, rho.as_deref(), normalize, delta, obs_table);
                        let op_log_hr = crate::kernels::block_gibbs::log_dirichlet_density(&pi_old, &alpha_rev) - crate::kernels::block_gibbs::log_dirichlet_density(&pi_new, &alpha_fwd);
                        if !op_log_hr.is_finite() {
                            let _ad = rng.random().dln();
                            (117, f64::NEG_INFINITY, false)
                        } else {
                            let cur_prior = full_prior_from_param(e_prior + cat_log_prior(rs, history), *bl_prior_rate, trait_c, history, mode2.as_ref());
                            rs.sampled.profiles[c] = pi_new;
                            let new_ll = engine_likelihood(history, &SubFactor::Cat(rs), &indel_factor, obs_table, trait_model.as_ref());
                            let new_prior = full_prior_from_param(e_prior + cat_log_prior(rs, history), *bl_prior_rate, trait_c, history, mode2.as_ref());
                            let log_accept = op_log_hr + (new_ll - *cur_ll) + (new_prior - cur_prior);
                            let ad = rng.random().dln();
                            let accepted = kernel_accept(ad, log_accept, &history, &caps);
                            if accepted {
                                *cur_ll = new_ll;
                            } else {
                                rs.sampled.profiles[c] = pi_old;
                            }
                            (117, log_accept, accepted)
                        }
                    }
                }
            }
            81 => {
                // CAT-GTR rhoSlide (CatRhoSlideOperator): Dirichlet-RW MH on the shared exchangeability SIMPLEX
                // s=ρ/Σρ (`s'~Dir(κ·s)`, store s' directly); op logHR = logDir(s|κ·s') − logDir(s'|κ·s).  Only
                // scheduled under CAT-GTR (rho Some); None ⇒ the TS no-op.  Non-finite HR ⇒ self-reject.  new_ll
                // = the full CAT override under s'.  rng order: sample_dirichlet(nExch) → accept(1).
                let rs = cat.as_mut().unwrap();
                let e_prior = engine_prior(history, *lambda, *mu, *r, None, indel_h, sub_snap, None, None); // bl folded AFTER owner by full_prior_from_param (CLI order; task #83)
                match rs.sampled.rho.clone() {
                    None => {
                        let ad = rng.random().dln();
                        (81, 0.0, kernel_accept(ad, 0.0, &history, &caps))
                    }
                    Some(rho_old) => {
                        let s = cat_normalise_simplex(&rho_old);
                        let alpha_fwd: Vec<f64> = s.iter().map(|&p| rs.cfg.rho_kappa * p).collect();
                        let s_new = crate::kernels::block_gibbs::sample_dirichlet(&alpha_fwd, rng);
                        let alpha_rev: Vec<f64> = s_new.iter().map(|&p| rs.cfg.rho_kappa * p).collect();
                        let op_log_hr = crate::kernels::block_gibbs::log_dirichlet_density(&s, &alpha_rev) - crate::kernels::block_gibbs::log_dirichlet_density(&s_new, &alpha_fwd);
                        if !op_log_hr.is_finite() {
                            let _ad = rng.random().dln();
                            (81, f64::NEG_INFINITY, false)
                        } else {
                            let cur_prior = full_prior_from_param(e_prior + cat_log_prior(rs, history), *bl_prior_rate, trait_c, history, mode2.as_ref());
                            rs.sampled.rho = Some(s_new);
                            let new_ll = engine_likelihood(history, &SubFactor::Cat(rs), &indel_factor, obs_table, trait_model.as_ref());
                            let new_prior = full_prior_from_param(e_prior + cat_log_prior(rs, history), *bl_prior_rate, trait_c, history, mode2.as_ref());
                            let log_accept = op_log_hr + (new_ll - *cur_ll) + (new_prior - cur_prior);
                            let ad = rng.random().dln();
                            let accepted = kernel_accept(ad, log_accept, &history, &caps);
                            if accepted {
                                *cur_ll = new_ll;
                            } else {
                                rs.sampled.rho = Some(rho_old); // revert
                            }
                            (81, log_accept, accepted)
                        }
                    }
                }
            }
            82 => {
                // Partition rateSlide (PartitionRateSlideOperator): Dirichlet-RW MH on the rate-mass simplex q
                // (q'~Dir(κ·q)); op logHR = logDir(q|κ·q') − logDir(q'|κ·q).  K<2 ⇒ no-op (TS logHR 0).  Non-finite
                // HR ⇒ self-reject (accept draw still taken).  new_ll = the full partition override under q'.
                let rs = partition.as_mut().unwrap();
                let k = rs.k();
                let e_prior = engine_prior(history, *lambda, *mu, *r, None, indel_h, sub_snap, None, None); // bl folded AFTER owner by full_prior_from_param (CLI order; task #83)
                if k < 2 {
                    let ad = rng.random().dln();
                    (82, 0.0, kernel_accept(ad, 0.0, &history, &caps))
                } else {
                    let q_old = rs.sampled.q.clone();
                    let alpha_fwd: Vec<f64> = q_old.iter().map(|&x| rs.cfg.rate_kappa * x).collect();
                    let q_new = crate::kernels::block_gibbs::sample_dirichlet(&alpha_fwd, rng);
                    let alpha_rev: Vec<f64> = q_new.iter().map(|&x| rs.cfg.rate_kappa * x).collect();
                    let op_log_hr = crate::kernels::block_gibbs::log_dirichlet_density(&q_old, &alpha_rev) - crate::kernels::block_gibbs::log_dirichlet_density(&q_new, &alpha_fwd);
                    if !op_log_hr.is_finite() {
                        let _ad = rng.random().dln();
                        (82, f64::NEG_INFINITY, false)
                    } else {
                        let cur_prior = full_prior_from_param(e_prior + partition_log_prior(rs), *bl_prior_rate, trait_c, history, mode2.as_ref());
                        rs.sampled.q = q_new;
                        let new_ll = engine_likelihood(history, &SubFactor::Partition(rs), &indel_factor, obs_table, trait_model.as_ref());
                        let new_prior = full_prior_from_param(e_prior + partition_log_prior(rs), *bl_prior_rate, trait_c, history, mode2.as_ref());
                        let log_accept = op_log_hr + (new_ll - *cur_ll) + (new_prior - cur_prior);
                        let ad = rng.random().dln();
                        let accepted = kernel_accept(ad, log_accept, &history, &caps);
                        if accepted {
                            *cur_ll = new_ll;
                        } else {
                            rs.sampled.q = q_old;
                        }
                        (82, log_accept, accepted)
                    }
                }
            }
            83 | 84 => {
                // Partition unlinked-GTR freqSlide(83) / exchSlide(84) (PerCategorySimplexSlideOperator): pick
                // one category uniformly (1 rng), Dirichlet-RW MH on that category's π_k (83) or ρ_k (84).
                // Empty slot ⇒ no-op (no pick rng); a 1-component vec ⇒ no-op (pick consumed).  Non-finite HR ⇒
                // self-reject.  new_ll = the full unlinked override under the proposed per-category vector.
                let is_exch = axis == 84;
                let rs = partition.as_mut().unwrap();
                let e_prior = engine_prior(history, *lambda, *mu, *r, None, indel_h, sub_snap, None, None); // bl folded AFTER owner by full_prior_from_param (CLI order; task #83)
                let k_count = if is_exch { rs.sampled.exch.len() } else { rs.sampled.freqs.len() };
                if k_count == 0 {
                    // TS early-return (slot absent/empty): logHR 0, state unchanged, NO pick rng; runner draws accept.
                    let ad = rng.random().dln();
                    (axis, 0.0, kernel_accept(ad, 0.0, &history, &caps))
                } else {
                    let kk = ((rng.random() * k_count as f64).floor() as usize).min(k_count - 1);
                    let v_old = if is_exch { rs.sampled.exch[kk].clone() } else { rs.sampled.freqs[kk].clone() };
                    if v_old.len() < 2 {
                        // 1-component simplex ⇒ nothing to move (TS logHR 0; the pick rng was consumed); accept draw.
                        let ad = rng.random().dln();
                        (axis, 0.0, kernel_accept(ad, 0.0, &history, &caps))
                    } else {
                        let kappa = if is_exch { rs.adapt.exch_kappa } else { rs.adapt.freq_kappa };
                        let alpha_fwd: Vec<f64> = v_old.iter().map(|&x| kappa * x).collect();
                        let v_new = crate::kernels::block_gibbs::sample_dirichlet(&alpha_fwd, rng);
                        let alpha_rev: Vec<f64> = v_new.iter().map(|&x| kappa * x).collect();
                        let op_log_hr = crate::kernels::block_gibbs::log_dirichlet_density(&v_old, &alpha_rev) - crate::kernels::block_gibbs::log_dirichlet_density(&v_new, &alpha_fwd);
                        if !op_log_hr.is_finite() {
                            let _ad = rng.random().dln();
                            (axis, f64::NEG_INFINITY, false)
                        } else {
                            let cur_prior = full_prior_from_param(e_prior + partition_log_prior(rs), *bl_prior_rate, trait_c, history, mode2.as_ref());
                            if is_exch { rs.sampled.exch[kk] = v_new; } else { rs.sampled.freqs[kk] = v_new; }
                            let new_ll = engine_likelihood(history, &SubFactor::Partition(rs), &indel_factor, obs_table, trait_model.as_ref());
                            let new_prior = full_prior_from_param(e_prior + partition_log_prior(rs), *bl_prior_rate, trait_c, history, mode2.as_ref());
                            let log_accept = op_log_hr + (new_ll - *cur_ll) + (new_prior - cur_prior);
                            let ad = rng.random().dln();
                            let accepted = kernel_accept(ad, log_accept, &history, &caps);
                            if accepted {
                                *cur_ll = new_ll;
                            } else if is_exch {
                                rs.sampled.exch[kk] = v_old;
                            } else {
                                rs.sampled.freqs[kk] = v_old;
                            }
                            (axis, log_accept, accepted)
                        }
                    }
                }
            }
            85 => {
                // C-mixture mixWeightGibbs (MixWeightOperator): data-informed full-simplex Dirichlet draw
                // w'~Dir(α_w + n_c), the responsibility masses n_c = the mixture-E-step classMass at the
                // CURRENT state; op logHR = logDir(w|α_w+n_c(rev)) − logDir(w'|α_w+n_c(fwd)) with n_c(rev)
                // the E-step classMass at the PROPOSED state (the reverse-E-step firewall ⇒ DB-exact).
                // The E-step consumes NO rng (1 sample_dirichlet then 1 accept draw, matching TS).
                let e_prior = engine_prior(history, *lambda, *mu, *r, None, indel_h, sub_snap, None, None); // bl folded AFTER owner by full_prior_from_param (CLI order; task #83)
                let rs = cmixture.as_mut().unwrap();
                let (_, _pc, mass_cur) = cmixture_estep(rs, history);
                let a_f: Vec<f64> = mass_cur.iter().map(|&n| rs.prior.alpha_w + n).collect();
                let w_new = crate::kernels::block_gibbs::sample_dirichlet(&a_f, rng);
                let cur_prior = full_prior_from_param(e_prior + cmixture_log_prior(rs), *bl_prior_rate, trait_c, history, mode2.as_ref());
                let w_old = rs.sampled.weights.clone();
                rs.sampled.weights = w_new.clone();
                let (_, _pc2, mass_rev) = cmixture_estep(rs, history);
                let a_r: Vec<f64> = mass_rev.iter().map(|&n| rs.prior.alpha_w + n).collect();
                let op_raw = crate::kernels::block_gibbs::log_dirichlet_density(&w_old, &a_r)
                    - crate::kernels::block_gibbs::log_dirichlet_density(&w_new, &a_f);
                let op = if op_raw.is_finite() { op_raw } else { f64::NEG_INFINITY };
                let new_ll = engine_likelihood(history, &SubFactor::CMixture(rs), &indel_factor, obs_table, trait_model.as_ref());
                let new_prior = full_prior_from_param(e_prior + cmixture_log_prior(rs), *bl_prior_rate, trait_c, history, mode2.as_ref());
                let log_accept = op + (new_ll - *cur_ll) + (new_prior - cur_prior);
                let ad = rng.random().dln();
                let accepted = kernel_accept(ad, log_accept, &history, &caps);
                if accepted {
                    *cur_ll = new_ll;
                } else {
                    rs.sampled.weights = w_old;
                }
                (85, log_accept, accepted)
            }
            86 => {
                // C-mixture mixProfileGibbs (MixProfileOperator): pick class c uniformly (1 rng), pickBlock
                // (K rng), uniformization-Dirichlet sub-simplex resample of that class's π^(c) from its
                // responsibility-weighted stats; op logHR = freqSubSimplexLogQ(qCur,B,S,αRev) −
                // freqSubSimplexLogQ(qNew,B,S,αFwd), αRev from the E-step at the PROPOSED state (firewall).
                let e_prior = engine_prior(history, *lambda, *mu, *r, None, indel_h, sub_snap, None, None); // bl folded AFTER owner by full_prior_from_param (CLI order; task #83)
                let rs = cmixture.as_mut().unwrap();
                let a = rs.cfg.a;
                let (_, pc_cur, _) = cmixture_estep(rs, history);
                let c = ((rng.random() * rs.c() as f64).floor() as usize).min(rs.c() - 1);
                let pi_cur = rs.sampled.frequencies[c].clone();
                let blk = crate::kernels::block_gibbs::pick_block(a, rs.adapt.profile_k, rng);
                let q_class = rs.class_qs(); // Q_c at CURRENT state (== blocky.getClassDense(c))
                let alpha_fwd = crate::kernels::block_gibbs::uniformization_alpha(
                    a, rs.prior.a_pi, &pc_cur[c].ti, &pc_cur[c].root_occ, &pc_cur[c].nij, &q_class[c], &pi_cur,
                );
                let s_conc = rs.adapt.profile_s;
                let (pi_new, q_cur, q_new) =
                    crate::kernels::block_gibbs::propose_freq_sub_simplex(&pi_cur, &blk, s_conc, &alpha_fwd, rng);
                let cur_prior = full_prior_from_param(e_prior + cmixture_log_prior(rs), *bl_prior_rate, trait_c, history, mode2.as_ref());
                let pi_old = rs.sampled.frequencies[c].clone();
                rs.sampled.frequencies[c] = pi_new.clone();
                let (_, pc_rev, _) = cmixture_estep(rs, history);
                let q_class_new = rs.class_qs(); // Q_c at the PROPOSED state
                let alpha_rev = crate::kernels::block_gibbs::uniformization_alpha(
                    a, rs.prior.a_pi, &pc_rev[c].ti, &pc_rev[c].root_occ, &pc_rev[c].nij, &q_class_new[c], &pi_new,
                );
                let op_raw = crate::kernels::block_gibbs::freq_sub_simplex_log_q(&q_cur, &blk, s_conc, &alpha_rev)
                    - crate::kernels::block_gibbs::freq_sub_simplex_log_q(&q_new, &blk, s_conc, &alpha_fwd);
                let op = if op_raw.is_finite() { op_raw } else { f64::NEG_INFINITY };
                let new_ll = engine_likelihood(history, &SubFactor::CMixture(rs), &indel_factor, obs_table, trait_model.as_ref());
                let new_prior = full_prior_from_param(e_prior + cmixture_log_prior(rs), *bl_prior_rate, trait_c, history, mode2.as_ref());
                let log_accept = op + (new_ll - *cur_ll) + (new_prior - cur_prior);
                let ad = rng.random().dln();
                let accepted = kernel_accept(ad, log_accept, &history, &caps);
                if accepted {
                    *cur_ll = new_ll;
                } else {
                    rs.sampled.frequencies[c] = pi_old;
                }
                (86, log_accept, accepted)
            }
            87 => {
                // C-mixture mixExchGibbs (MixExchOperator): pickBlock over the A(A−1)/2 exch pairs (K rng),
                // resample a block of the shared ρ from the POOLED Gamma conditional ρ_ij~Gamma(a_ρ +
                // Σ_c(N^c_ij+N^c_ji), b_ρ + Σ_c(T^c_i π^c_j + T^c_j π^c_i)) (each class's flux at its own
                // π^(c)); op logHR = gammaBlockLogQ(e_old; cond_rev) − gammaBlockLogQ(e_new; cond_fwd).
                let e_prior = engine_prior(history, *lambda, *mu, *r, None, indel_h, sub_snap, None, None); // bl folded AFTER owner by full_prior_from_param (CLI order; task #83)
                let rs = cmixture.as_mut().unwrap();
                let a = rs.cfg.a;
                let a_rho = rs.prior.a_rho;
                let b_rho = rs.prior.b_rho;
                let pairs = crate::kernels::block_gibbs::exch_pairs(a);
                let (_, pc_cur, _) = cmixture_estep(rs, history);
                let pis_cur = rs.sampled.frequencies.clone();
                // Pooled fwd Gamma conditional for every pair (c-ascending sum, == TS MixExch.cond).
                let cond_fwd: Vec<(f64, f64)> = (0..pairs.len())
                    .map(|e| {
                        let (i, j) = pairs[e];
                        let mut sh = a_rho;
                        let mut rt = b_rho;
                        for c in 0..pc_cur.len() {
                            sh += pc_cur[c].nij[i * a + j] + pc_cur[c].nij[j * a + i];
                            rt += pc_cur[c].ti[i] * pis_cur[c][j] + pc_cur[c].ti[j] * pis_cur[c][i];
                        }
                        (sh, rt)
                    })
                    .collect();
                let blk = crate::kernels::block_gibbs::pick_block(pairs.len(), rs.adapt.exch_k, rng);
                let e_old = rs.sampled.exchangeabilities.clone();
                let mut e_new = e_old.clone();
                crate::kernels::block_gibbs::sample_gamma_block_into(&mut e_new, &blk, |e| cond_fwd[e], rng);
                let cur_prior = full_prior_from_param(e_prior + cmixture_log_prior(rs), *bl_prior_rate, trait_c, history, mode2.as_ref());
                rs.sampled.exchangeabilities = e_new.clone();
                let (_, pc_rev, _) = cmixture_estep(rs, history);
                let pis_rev = rs.sampled.frequencies.clone();
                let cond_rev: Vec<(f64, f64)> = (0..pairs.len())
                    .map(|e| {
                        let (i, j) = pairs[e];
                        let mut sh = a_rho;
                        let mut rt = b_rho;
                        for c in 0..pc_rev.len() {
                            sh += pc_rev[c].nij[i * a + j] + pc_rev[c].nij[j * a + i];
                            rt += pc_rev[c].ti[i] * pis_rev[c][j] + pc_rev[c].ti[j] * pis_rev[c][i];
                        }
                        (sh, rt)
                    })
                    .collect();
                let log_q_fwd = crate::kernels::block_gibbs::gamma_block_log_q(&blk, &e_new, |e| cond_fwd[e]);
                let log_q_rev = crate::kernels::block_gibbs::gamma_block_log_q(&blk, &e_old, |e| cond_rev[e]);
                let op_raw = log_q_rev - log_q_fwd;
                let op = if op_raw.is_finite() { op_raw } else { f64::NEG_INFINITY };
                let new_ll = engine_likelihood(history, &SubFactor::CMixture(rs), &indel_factor, obs_table, trait_model.as_ref());
                let new_prior = full_prior_from_param(e_prior + cmixture_log_prior(rs), *bl_prior_rate, trait_c, history, mode2.as_ref());
                let log_accept = op + (new_ll - *cur_ll) + (new_prior - cur_prior);
                let ad = rng.random().dln();
                let accepted = kernel_accept(ad, log_accept, &history, &caps);
                if accepted {
                    *cur_ll = new_ll;
                } else {
                    rs.sampled.exchangeabilities = e_old;
                }
                (87, log_accept, accepted)
            }
            88 => {
                // MixDom resampleOrdering (indelOrderingTerm's `resampleOrdering`, kind mh): an ψ
                // INDEPENDENCE sampler on ONE branch.  Chain-rng order = TS `proposeResampleBranch`:
                // branch pick (1 rng, canonical-sorted) → `logQold = log_sampled_paths_prob({bk})`
                // (rng-FREE, FIRST) → `SamplePaths({bk})` (rng) → accept draw.  opLogHR = logQold −
                // logQnew; accept = op + (mixdom(H,ψ') − mixdom(H,ψ)) (the indelOrderingTerm prior is 0 ⇒
                // no prior delta — matching the runner's `priorDelta=0`).  ψ stored CANONICAL (lo→hi).
                let md = mixdom_term.as_mut().unwrap();
                let branches = canonical_sorted_branches(history);
                if branches.is_empty() {
                    (88, f64::NEG_INFINITY, false)
                } else {
                    let root = canonical_root(&history.tree);
                    let dir = directed_topology(&history.tree, root);
                    let idx = ((rng.random() * branches.len() as f64).floor() as usize).min(branches.len() - 1);
                    let bk = branches[idx];
                    let (lo, hi) = parse_branch(bk);
                    let anc_node = anc(lo, hi, &dir);
                    // Reverse density of the CURRENT ψ(bk) (rng-free, FIRST), oriented anc→desc per the root.
                    let old_anc_desc = orient_psi_path(md.sampled.psi.get(&bk).map(|v| v.as_slice()).unwrap_or(&[]), lo, anc_node);
                    let log_q_old = log_sampled_paths_prob(&[bk], root, history, &[(bk, old_anc_desc)], *lambda, *mu, *r, *t_indel);
                    // Forward: fresh ψ'(bk) draw + its density (consumes rng).
                    let (drawn, log_q_new) = sample_paths(&mut || rng.random(), &[bk], root, history, *lambda, *mu, *r, *t_indel);
                    let new_canon = orient_psi_path(&drawn[0].1, lo, anc_node);
                    let mut new_psi = md.sampled.psi.clone();
                    new_psi.insert(bk, new_canon);
                    let new_ll = mixdom_forward_logz_ordered(history, &md.sampled.params, &new_psi, &md.cfg.leaf_names, obs_table);
                    let log_accept = (log_q_old - log_q_new) + (new_ll - *cur_ll);
                    let ad = rng.random().dln();
                    // History structurally unchanged (ψ only) ⇒ respects_length_cap is the current state's
                    // (always true in a valid chain), kept for parity with the other term-op arms.
                    let accepted = kernel_accept(ad, log_accept, &history, &caps);
                    if accepted {
                        md.sampled.psi = new_psi;
                        *cur_ll = new_ll;
                    }
                    (88, log_accept, accepted)
                }
            }
            89 => {
                // MixDom mixdomFreqGibbs (slice 4): per-domain equilibrium π^(d) sub-simplex block move
                // (uniformization-Dirichlet, data-informed MH with the reverse-E-step firewall).  RNG order
                // = TS: eStep(cur) [rng-free] → domain pick (1) → pickBlock(A,K) (K) → proposeFreqSubSimplex
                // (sample_dirichlet) → eStep(new) [rng-free] → accept.
                let md = mixdom_term.as_mut().unwrap();
                let a = md.sampled.params.a;
                let ndom = md.sampled.params.domains.len();
                let (per_cur, _m, _ed, _en) = mixdom_estep_core(history, &md.sampled.params, &md.sampled.psi, &md.cfg.leaf_names, obs_table);
                let d = ((rng.random() * ndom as f64).floor() as usize).min(ndom - 1);
                let pi_cur = md.sampled.params.domains[d].freq.clone();
                let q_cur = crate::kernels::block_gibbs::build_gtr_q(&md.sampled.params.domains[d].exch, &pi_cur, false);
                let b = crate::kernels::block_gibbs::pick_block(a, md.adapt.freq_k, rng);
                let alpha_fwd = crate::kernels::block_gibbs::uniformization_alpha(a, md.prior.a_pi, &per_cur[d].ti, &per_cur[d].root_occ, &per_cur[d].nij, &q_cur, &pi_cur);
                let (pi_new, q_cur_p, q_new_p) = crate::kernels::block_gibbs::propose_freq_sub_simplex(&pi_cur, &b, md.adapt.freq_s, &alpha_fwd, rng);
                let cur_prior = full_prior_from_param(mixdom_param_prior(md), *bl_prior_rate, trait_c, history, mode2.as_ref());
                md.sampled.params.domains[d].freq = pi_new;
                let new_prior = full_prior_from_param(mixdom_param_prior(md), *bl_prior_rate, trait_c, history, mode2.as_ref());
                let (per_new, _m2, _ed2, _en2) = mixdom_estep_core(history, &md.sampled.params, &md.sampled.psi, &md.cfg.leaf_names, obs_table);
                let pi_new2 = md.sampled.params.domains[d].freq.clone();
                let q_new = crate::kernels::block_gibbs::build_gtr_q(&md.sampled.params.domains[d].exch, &pi_new2, false);
                let alpha_rev = crate::kernels::block_gibbs::uniformization_alpha(a, md.prior.a_pi, &per_new[d].ti, &per_new[d].root_occ, &per_new[d].nij, &q_new, &pi_new2);
                let op_raw = crate::kernels::block_gibbs::freq_sub_simplex_log_q(&q_cur_p, &b, md.adapt.freq_s, &alpha_rev) - crate::kernels::block_gibbs::freq_sub_simplex_log_q(&q_new_p, &b, md.adapt.freq_s, &alpha_fwd);
                let op = if op_raw.is_finite() { op_raw } else { f64::NEG_INFINITY };
                let new_ll = mixdom_forward_logz_ordered(history, &md.sampled.params, &md.sampled.psi, &md.cfg.leaf_names, obs_table);
                let log_accept = op + (new_ll - *cur_ll) + (new_prior - cur_prior);
                let ad = rng.random().dln();
                let accepted = kernel_accept(ad, log_accept, &history, &caps);
                if accepted {
                    *cur_ll = new_ll;
                } else {
                    md.sampled.params.domains[d].freq = pi_cur;
                }
                (89, log_accept, accepted)
            }
            90 => {
                // MixDom mixdomExchGibbs (slice 4): per-domain exchangeabilities S^(d) conjugate-Gamma block
                // move (data-informed MH, reverse-E-step firewall).  RNG: eStep(cur) → domain pick (1) →
                // pickBlock(nExch,K) (K) → sampleGammaBlockInto (K) → eStep(new) → accept.
                let md = mixdom_term.as_mut().unwrap();
                let a = md.sampled.params.a;
                let ndom = md.sampled.params.domains.len();
                let (a_s, b_s) = (md.prior.a_s, md.prior.b_s);
                let (per_cur, _m, _ed, _en) = mixdom_estep_core(history, &md.sampled.params, &md.sampled.psi, &md.cfg.leaf_names, obs_table);
                let d = ((rng.random() * ndom as f64).floor() as usize).min(ndom - 1);
                let pi_cur = md.sampled.params.domains[d].freq.clone();
                let pairs = crate::kernels::block_gibbs::exch_pairs(a);
                let n_exch = pairs.len();
                let blk = crate::kernels::block_gibbs::pick_block(n_exch, md.adapt.exch_k, rng);
                // TS `MixDomExchOperator` reads the "current exchangeabilities" via
                // `mixDomSlotsFromParams(stCur.params)` = `extractExchFlat(Q)` = `Q[i][j]/π[j]` — a 1-ULP
                // round-trip through the built `Q=S·π` (`S·π[j]/π[j] ≈ S`), and writes `exNew` =
                // extractExchFlat over ALL domains with domain `d`'s `blk` resampled.  Match it exactly:
                // round-trip every domain (`dom-rt`), resample `d`'s block into the round-tripped `d`.
                // (`doc/findings/rust-port-mixdom-exch-roundtrip-1ulp-2026-10-01.md`.)
                let orig_exch: Vec<Vec<f64>> = md.sampled.params.domains.iter().map(|dm| dm.exch.clone()).collect();
                let rt_all: Vec<Vec<f64>> = (0..ndom)
                    .map(|dd| {
                        let fr = &md.sampled.params.domains[dd].freq;
                        let q = crate::kernels::block_gibbs::build_gtr_q(&md.sampled.params.domains[dd].exch, fr, false);
                        pairs.iter().map(|&(i, j)| q[i * a + j] / fr[j]).collect::<Vec<f64>>()
                    })
                    .collect();
                let dom_exch_cur = rt_all[d].clone();
                let mut dom_exch_new = dom_exch_cur.clone();
                let cond_fwd = |e: usize| -> (f64, f64) {
                    let (i, j) = pairs[e];
                    (a_s + per_cur[d].nij[i * a + j] + per_cur[d].nij[j * a + i], b_s + per_cur[d].ti[i] * pi_cur[j] + per_cur[d].ti[j] * pi_cur[i])
                };
                crate::kernels::block_gibbs::sample_gamma_block_into(&mut dom_exch_new, &blk, &cond_fwd, rng);
                let cur_prior = full_prior_from_param(mixdom_param_prior(md), *bl_prior_rate, trait_c, history, mode2.as_ref());
                // proposed slot = ALL domains round-tripped (`exNew`), domain `d` with its `blk` resampled.
                for dd in 0..ndom {
                    md.sampled.params.domains[dd].exch = if dd == d { dom_exch_new.clone() } else { rt_all[dd].clone() };
                }
                let new_prior = full_prior_from_param(mixdom_param_prior(md), *bl_prior_rate, trait_c, history, mode2.as_ref());
                let (per_new, _m2, _ed2, _en2) = mixdom_estep_core(history, &md.sampled.params, &md.sampled.psi, &md.cfg.leaf_names, obs_table);
                let pi_new = md.sampled.params.domains[d].freq.clone(); // freq unchanged ⇒ = pi_cur
                let cond_rev = |e: usize| -> (f64, f64) {
                    let (i, j) = pairs[e];
                    (a_s + per_new[d].nij[i * a + j] + per_new[d].nij[j * a + i], b_s + per_new[d].ti[i] * pi_new[j] + per_new[d].ti[j] * pi_new[i])
                };
                let log_q_fwd = crate::kernels::block_gibbs::gamma_block_log_q(&blk, &dom_exch_new, &cond_fwd);
                let log_q_rev = crate::kernels::block_gibbs::gamma_block_log_q(&blk, &dom_exch_cur, &cond_rev);
                let op_raw = log_q_rev - log_q_fwd;
                let op = if op_raw.is_finite() { op_raw } else { f64::NEG_INFINITY };
                let new_ll = mixdom_forward_logz_ordered(history, &md.sampled.params, &md.sampled.psi, &md.cfg.leaf_names, obs_table);
                let log_accept = op + (new_ll - *cur_ll) + (new_prior - cur_prior);
                let ad = rng.random().dln();
                let accepted = kernel_accept(ad, log_accept, &history, &caps);
                if accepted {
                    *cur_ll = new_ll;
                } else {
                    // TS keeps the OLD slot on reject (it only patches `exNew` on accept) ⇒ revert every
                    // domain to the pre-move snapshot, NOT the round-tripped `dom_exch_cur`.
                    for (dd, ex) in orig_exch.into_iter().enumerate() {
                        md.sampled.params.domains[dd].exch = ex;
                    }
                }
                (90, log_accept, accepted)
            }
            91 | 92 => {
                // MixDom indel slides (slice 4): pick a domain (1 rng) → sample_normal (box-muller) → step;
                // 91 = mixdomIndelKappaSlide (κ_d=λ/μ logit-RW holding μ; Jacobian log(κ'(1−κ')/(κ(1−κ))));
                // 92 = mixdomIndelRateScale (scale λ,μ by s=e^{σz}; Jacobian 2·log s).  Prior-Metropolis: the
                // op logHR is the Jacobian; the target ratio + the param-prior delta are added here.
                let md = mixdom_term.as_mut().unwrap();
                let ndom = md.sampled.params.domains.len();
                let is_kappa = axis == 91;
                let sigma = if is_kappa { md.adapt.kappa_sigma } else { md.adapt.rate_sigma };
                let d = ((rng.random() * ndom as f64).floor() as usize).min(ndom - 1);
                let z = sample_normal(rng);
                let lam = md.sampled.params.domains[d].ins_rate;
                let mu = md.sampled.params.domains[d].del_rate;
                let (lam_n, mu_n, op) = if is_kappa {
                    let kappa = lam / mu;
                    let kappa_n = 1.0 / (1.0 + (-((kappa / (1.0 - kappa)).dln() + sigma * z)).dexp()); // expit(logit(κ)+σz)
                    // W6.A-13 (#198): the HR in LOGIT space — see `kappa_logit_slide_log_hr`.
                    (kappa_n * mu, mu, crate::numerics::math::kappa_logit_slide_log_hr(kappa, sigma * z))
                } else {
                    let s = (sigma * z).dexp();
                    (lam * s, mu * s, 2.0 * s.dln())
                };
                let cur_prior = full_prior_from_param(mixdom_param_prior(md), *bl_prior_rate, trait_c, history, mode2.as_ref());
                md.sampled.params.domains[d].ins_rate = lam_n;
                md.sampled.params.domains[d].del_rate = mu_n;
                let new_prior = full_prior_from_param(mixdom_param_prior(md), *bl_prior_rate, trait_c, history, mode2.as_ref());
                let new_ll = mixdom_forward_logz_ordered(history, &md.sampled.params, &md.sampled.psi, &md.cfg.leaf_names, obs_table);
                let log_accept = op + (new_ll - *cur_ll) + (new_prior - cur_prior);
                let ad = rng.random().dln();
                let accepted = kernel_accept(ad, log_accept, &history, &caps);
                if accepted {
                    *cur_ll = new_ll;
                } else {
                    md.sampled.params.domains[d].ins_rate = lam;
                    md.sampled.params.domains[d].del_rate = mu;
                }
                (axis, log_accept, accepted)
            }
            93 => {
                // MixDom mixdomNuGibbs (slice 4): domain distribution ν ~ Dirichlet(α_ν + E[n^dom])
                // (data-informed MH; sampleDirichlet = the CLAMPED gtr gamma).  ν enters log_v in the forward.
                let md = mixdom_term.as_mut().unwrap();
                let (_p, _m, _ed, en_cur) = mixdom_estep_core(history, &md.sampled.params, &md.sampled.psi, &md.cfg.leaf_names, obs_table);
                let a_f: Vec<f64> = en_cur.iter().map(|&n| md.prior.alpha_nu + n).collect();
                let nu_new = crate::kernels::block_gibbs::sample_dirichlet(&a_f, rng);
                let cur_prior = full_prior_from_param(mixdom_param_prior(md), *bl_prior_rate, trait_c, history, mode2.as_ref());
                let nu_cur = md.sampled.params.dom_dist.clone();
                md.sampled.params.dom_dist = nu_new.clone();
                let new_prior = full_prior_from_param(mixdom_param_prior(md), *bl_prior_rate, trait_c, history, mode2.as_ref());
                let (_p2, _m2, _ed2, en_new) = mixdom_estep_core(history, &md.sampled.params, &md.sampled.psi, &md.cfg.leaf_names, obs_table);
                let a_r: Vec<f64> = en_new.iter().map(|&n| md.prior.alpha_nu + n).collect();
                let op_raw = crate::kernels::block_gibbs::log_dirichlet_density(&nu_cur, &a_r) - crate::kernels::block_gibbs::log_dirichlet_density(&nu_new, &a_f);
                let op = if op_raw.is_finite() { op_raw } else { f64::NEG_INFINITY };
                let new_ll = mixdom_forward_logz_ordered(history, &md.sampled.params, &md.sampled.psi, &md.cfg.leaf_names, obs_table);
                let log_accept = op + (new_ll - *cur_ll) + (new_prior - cur_prior);
                let ad = rng.random().dln();
                let accepted = kernel_accept(ad, log_accept, &history, &caps);
                if accepted {
                    *cur_ll = new_ll;
                } else {
                    md.sampled.params.dom_dist = nu_cur;
                }
                (93, log_accept, accepted)
            }
            94 => {
                // MixDom mixdomKappaMainGibbs (slice 4): κ_main ~ Beta(a_κ + E[D], b_κ + 1) (data-informed MH;
                // sampleBeta = two UNCLAMPED block-gibbs gammas).  κ_main enters log_kappa in the forward.
                let md = mixdom_term.as_mut().unwrap();
                let (_p, _m, ed_cur, _en) = mixdom_estep_core(history, &md.sampled.params, &md.sampled.psi, &md.cfg.leaf_names, obs_table);
                let a_f = md.prior.a_kap + ed_cur;
                let b_f = md.prior.b_kap + 1.0;
                let kap_new = crate::kernels::block_gibbs::sample_beta(a_f, b_f, rng);
                let cur_prior = full_prior_from_param(mixdom_param_prior(md), *bl_prior_rate, trait_c, history, mode2.as_ref());
                let kap_cur = md.sampled.params.kappa_main;
                md.sampled.params.kappa_main = kap_new;
                let new_prior = full_prior_from_param(mixdom_param_prior(md), *bl_prior_rate, trait_c, history, mode2.as_ref());
                let (_p2, _m2, ed_new, _en2) = mixdom_estep_core(history, &md.sampled.params, &md.sampled.psi, &md.cfg.leaf_names, obs_table);
                let a_r = md.prior.a_kap + ed_new;
                let op_raw = crate::kernels::block_gibbs::log_beta_pdf(kap_cur, a_r, b_f) - crate::kernels::block_gibbs::log_beta_pdf(kap_new, a_f, b_f);
                let op = if op_raw.is_finite() { op_raw } else { f64::NEG_INFINITY };
                let new_ll = mixdom_forward_logz_ordered(history, &md.sampled.params, &md.sampled.psi, &md.cfg.leaf_names, obs_table);
                let log_accept = op + (new_ll - *cur_ll) + (new_prior - cur_prior);
                let ad = rng.random().dln();
                let accepted = kernel_accept(ad, log_accept, &history, &caps);
                if accepted {
                    *cur_ll = new_ll;
                } else {
                    md.sampled.params.kappa_main = kap_cur;
                }
                (94, log_accept, accepted)
            }
            18 => {
                // coalescent.NeGibbs (ts/timetree/coalescent.ts NeGibbsOperator): kind:'gibbs' — draws
                // x = 1/Ne ~ Gamma(N, S+neHyperRate) (Erlang) then Ne = 1/x, accepts DETERMINISTICALLY
                // (NO accept draw).  N propose draws (+ rare u≤0 retries), matching TS EXACTLY.  Ne is a
                // prior-only param ⇒ the likelihood is unchanged (cur_ll untouched); only mode2.ne moves.
                // cur_prior (old Ne) before the draw; the likelihood is Ne-INDEPENDENT (Ne is a prior
                // param, the history is unchanged) ⇒ ΔLL = 0 exactly, so the runner's reported logAccept
                // = op(0) + (newLL−curLL=0) + (newPrior−curPrior) = the coalescent+neHyper prior change.
                let cur_prior = full_prior_from_param(param_prior_const, *bl_prior_rate, trait_c, history, mode2.as_ref());
                let (n_leaves, s) = {
                    let m2 = mode2.as_ref().unwrap();
                    coalescent_intervals(&history.tree, &m2.node_times)
                };
                let beta = s + mode2.as_ref().unwrap().ne_hyper_rate;
                let mut logprod = 0.0f64;
                for _ in 0..n_leaves {
                    let mut u = rng.random();
                    while u <= 0.0 {
                        u = rng.random();
                    }
                    logprod += u.dln();
                }
                let x = -logprod / beta;
                mode2.as_mut().unwrap().ne = 1.0 / x;
                let new_prior = full_prior_from_param(param_prior_const, *bl_prior_rate, trait_c, history, mode2.as_ref());
                (18, new_prior - cur_prior, true) // gibbs: deterministic accept; report the prior-change logHR
            }
            25 => {
                // yule.lambdaGibbs (ts/timetree/yule.ts LambdaGibbsOperator): kind:'gibbs' — draws
                // λ ~ Gamma(max(1, N−1), treeLen + lambdaPriorRate) as an Erlang (NO reciprocal — unlike
                // neGibbs which draws 1/Ne then inverts).  max(1, N−1) propose draws (+ rare u≤0 retries),
                // matching TS `drawErlang(Math.max(1, N−1), treeLen + rate)` EXACTLY.  λ is a prior-only
                // param ⇒ ΔLL = 0 (history unchanged); report the (yule + λ-prior) prior change.
                let cur_prior = full_prior_from_param(param_prior_const, *bl_prior_rate, trait_c, history, mode2.as_ref());
                let (n_leaves, beta) = {
                    let m2 = mode2.as_ref().unwrap();
                    let (n, tl, _) = yule_tree_stats(&history.tree, &m2.node_times);
                    (n, tl + m2.yule_lambda_prior_rate) // Erlang rate = treeLen + lambdaPriorRate
                };
                let k = ((n_leaves as i64) - 1).max(1) as usize;
                let mut logprod = 0.0f64;
                for _ in 0..k {
                    let mut u = rng.random();
                    while u <= 0.0 {
                        u = rng.random();
                    }
                    logprod += u.dln();
                }
                let lambda = -logprod / beta;
                mode2.as_mut().unwrap().yule_lambda = lambda;
                let new_prior = full_prior_from_param(param_prior_const, *bl_prior_rate, trait_c, history, mode2.as_ref());
                (25, new_prior - cur_prior, true) // gibbs: deterministic accept; prior-change logHR
            }
            27 => {
                // growth.Ne0Gibbs (ts/timetree/growth-coalescent.ts Ne0GibbsOperator): kind:'gibbs' —
                // draws x = 1/Ne0 ~ Gamma(N, B(g)+neHyperRate) (Erlang shape N, WITH reciprocal — like
                // the coalescent neGibbs, but conditioning on the exp-growth kernel B(g) not S).  N
                // propose draws.  Ne0 is prior-only ⇒ ΔLL=0; report the growth-density prior change.
                let cur_prior = full_prior_from_param(param_prior_const, *bl_prior_rate, trait_c, history, mode2.as_ref());
                let (n_leaves, beta) = {
                    let m2 = mode2.as_ref().unwrap();
                    let (n, _internal, intervals) = coalescent_interval_list(&history.tree, &m2.node_times);
                    (n, exp_growth_b(&intervals, m2.growth_rate) + m2.growth_ne_hyper_rate)
                };
                let mut logprod = 0.0f64;
                for _ in 0..n_leaves {
                    let mut u = rng.random();
                    while u <= 0.0 {
                        u = rng.random();
                    }
                    logprod += u.dln();
                }
                let x = -logprod / beta;
                mode2.as_mut().unwrap().growth_ne0 = 1.0 / x;
                let new_prior = full_prior_from_param(param_prior_const, *bl_prior_rate, trait_c, history, mode2.as_ref());
                (27, new_prior - cur_prior, true)
            }
            28 => {
                // growth.growthRateSlide (ts/timetree/growth-coalescent.ts GrowthRateSlideOperator):
                // kind:'mh', ADDITIVE symmetric RW on the SIGNED g: g' = g + exp(logSigma)·Z (Z =
                // sample_normal, the max-clamp Box-Muller matching TS stdNormal).  σ FIXED at
                // exp(ln(initialSigma)) (the ln→exp round-trip TS does every propose) — the slide's
                // adapt guards `if(!isBurnIn) return`, so it never fires at the engine's burnIn=0.  g
                // is tree-prior-only ⇒ ΔLL=0, op_log_hr=0 (symmetric) ⇒ logAccept = Δ mode2_log_prior.
                let cur_prior = full_prior_from_param(param_prior_const, *bl_prior_rate, trait_c, history, mode2.as_ref());
                let sigma = guarded_slide_sigma(guarded_log_sigma, axis as usize, mode2.as_ref().unwrap().growth_slide_sigma);
                let g_old = mode2.as_ref().unwrap().growth_rate;
                let z = sample_normal(rng);
                mode2.as_mut().unwrap().growth_rate = g_old + sigma * z;
                let new_prior = full_prior_from_param(param_prior_const, *bl_prior_rate, trait_c, history, mode2.as_ref());
                let log_accept = new_prior - cur_prior; // op(0) + ΔLL(0) + Δprior
                let accept_draw = rng.random().dln();
                let accepted = kernel_accept(accept_draw, log_accept, &history, &caps);
                if !accepted {
                    mode2.as_mut().unwrap().growth_rate = g_old; // revert
                }
                (28, log_accept, accepted)
            }
            29 | 30 => {
                // growth.N0Slide (29) / growth.KSlide (30) — ts PositiveScalarSlideOperator: kind:'mh',
                // MULTIPLICATIVE log-space RW `x' = x·exp(exp(logSigma)·Z)` (Z = sample_normal), Jacobian
                // op_log_hr = ln(x') − ln(x); σ FIXED at exp(ln(initialSigma)) (adapt guards isBurnIn).
                // N0/K are tree-prior-only ⇒ ΔLL=0 ⇒ logAccept = op_log_hr + Δ mode2_log_prior.
                let cur_prior = full_prior_from_param(param_prior_const, *bl_prior_rate, trait_c, history, mode2.as_ref());
                let sigma = guarded_slide_sigma(guarded_log_sigma, axis as usize, mode2.as_ref().unwrap().growth_slide_sigma);
                let x_old = if axis == 29 { mode2.as_ref().unwrap().growth_n0 } else { mode2.as_ref().unwrap().growth_k };
                let z = sample_normal(rng);
                let x_new = x_old * (sigma * z).dexp();
                let op_log_hr = x_new.dln() - x_old.dln();
                if axis == 29 {
                    mode2.as_mut().unwrap().growth_n0 = x_new;
                } else {
                    mode2.as_mut().unwrap().growth_k = x_new;
                }
                let new_prior = full_prior_from_param(param_prior_const, *bl_prior_rate, trait_c, history, mode2.as_ref());
                let log_accept = op_log_hr + (new_prior - cur_prior);
                let accept_draw = rng.random().dln();
                let accepted = kernel_accept(accept_draw, log_accept, &history, &caps);
                if !accepted {
                    if axis == 29 {
                        mode2.as_mut().unwrap().growth_n0 = x_old;
                    } else {
                        mode2.as_mut().unwrap().growth_k = x_old;
                    }
                }
                (axis, log_accept, accepted)
            }
            31 => {
                // bd.diversificationSlide (ts birth-death.ts DiversificationSlideOperator): kind:'mh',
                // MULTIPLICATIVE log-space RW `d' = d·exp(exp(logSigma)·Z)`, Jacobian op_log_hr =
                // ln(d')−ln(d); σ FIXED (adapt guards isBurnIn).  d is tree-prior-only ⇒ ΔLL=0.
                let cur_prior = full_prior_from_param(param_prior_const, *bl_prior_rate, trait_c, history, mode2.as_ref());
                let sigma = guarded_slide_sigma(guarded_log_sigma, axis as usize, mode2.as_ref().unwrap().bd_slide_sigma);
                let d_old = mode2.as_ref().unwrap().bd_diversification;
                let z = sample_normal(rng);
                let d_new = d_old * (sigma * z).dexp();
                let op_log_hr = d_new.dln() - d_old.dln();
                mode2.as_mut().unwrap().bd_diversification = d_new;
                let new_prior = full_prior_from_param(param_prior_const, *bl_prior_rate, trait_c, history, mode2.as_ref());
                let log_accept = op_log_hr + (new_prior - cur_prior);
                let accept_draw = rng.random().dln();
                let accepted = kernel_accept(accept_draw, log_accept, &history, &caps);
                if !accepted {
                    mode2.as_mut().unwrap().bd_diversification = d_old;
                }
                (31, log_accept, accepted)
            }
            32 => {
                // bd.turnoverSlide (ts birth-death.ts TurnoverSlideOperator): kind:'mh', LOGIT-space RW
                // `y=logit(ε); y'=y+exp(logSigma)·Z; ε'=σ(y')`; Jacobian op_log_hr = ln(ε'(1−ε')) −
                // ln(ε(1−ε)).  σ FIXED.  ε tree-prior-only ⇒ ΔLL=0.  Boundary ε∉(0,1): TS returns
                // logHR=−∞ WITHOUT a stdNormal draw ⇒ the accept draw always rejects (state unchanged).
                let cur_prior = full_prior_from_param(param_prior_const, *bl_prior_rate, trait_c, history, mode2.as_ref());
                let eps_old = mode2.as_ref().unwrap().bd_turnover;
                if !(eps_old > 0.0) || !(eps_old < 1.0) {
                    let accept_draw = rng.random().dln();
                    let accepted = accept_draw < f64::NEG_INFINITY; // always false; ε unchanged
                    (32, f64::NEG_INFINITY, accepted)
                } else {
                    let sigma = guarded_slide_sigma(guarded_log_sigma, axis as usize, mode2.as_ref().unwrap().bd_slide_sigma);
                    let z = sample_normal(rng);
                    let y = (eps_old / (1.0 - eps_old)).dln();
                    let y_new = y + sigma * z;
                    let eps_new = 1.0 / (1.0 + (-y_new).dexp());
                    let op_log_hr = (eps_new * (1.0 - eps_new)).dln() - (eps_old * (1.0 - eps_old)).dln();
                    mode2.as_mut().unwrap().bd_turnover = eps_new;
                    let new_prior = full_prior_from_param(param_prior_const, *bl_prior_rate, trait_c, history, mode2.as_ref());
                    let log_accept = op_log_hr + (new_prior - cur_prior);
                    let accept_draw = rng.random().dln();
                    let accepted = kernel_accept(accept_draw, log_accept, &history, &caps);
                    if !accepted {
                        mode2.as_mut().unwrap().bd_turnover = eps_old;
                    }
                    (32, log_accept, accepted)
                }
            }
            33 => {
                // fbd.serialRateSlide (ts fbd.ts SerialRateSlideOperator): kind:'mh', MULTIPLICATIVE
                // ψ'=ψ·exp(exp(ln σ)·sample_normal), Jacobian op_log_hr=ln(ψ')−ln(ψ); σ FIXED (adapt
                // guards isBurnIn); uses bd_slide_sigma (= FBD's initialSigma).  ψ tree-prior-only ⇒ ΔLL=0.
                let cur_prior = full_prior_from_param(param_prior_const, *bl_prior_rate, trait_c, history, mode2.as_ref());
                let sigma = guarded_slide_sigma(guarded_log_sigma, axis as usize, mode2.as_ref().unwrap().bd_slide_sigma);
                let psi_old = mode2.as_ref().unwrap().fbd_serial_rate;
                let z = sample_normal(rng);
                let psi_new = psi_old * (sigma * z).dexp();
                let op_log_hr = psi_new.dln() - psi_old.dln();
                mode2.as_mut().unwrap().fbd_serial_rate = psi_new;
                let new_prior = full_prior_from_param(param_prior_const, *bl_prior_rate, trait_c, history, mode2.as_ref());
                let log_accept = op_log_hr + (new_prior - cur_prior);
                let accept_draw = rng.random().dln();
                let accepted = kernel_accept(accept_draw, log_accept, &history, &caps);
                if !accepted {
                    mode2.as_mut().unwrap().fbd_serial_rate = psi_old;
                }
                (33, log_accept, accepted)
            }
            34 => {
                // tipDateSlide (ts tip-dates.ts TipDateSlideMove): pick an uncertain leaf (1 draw),
                // t' = t + Uniform(−W,W) (1 draw, SYMMETRIC ⇒ op_log_hr=0).  Guard t' < t_parent (else a
                // negative pendant) — self-reject WITHOUT changing state, but the pick+slide draws WERE
                // consumed + the accept draw is still consumed.  Valid: set node_times[leaf]=t', re-derive
                // BL, accept via 0 + (newLL−curLL) + (newPrior−curPrior); mode2_log_prior folds in the
                // coalescent serial-timeline shift AND the leaf-age prior.  (Clone pattern, as 19-24.)
                let m2 = mode2.as_ref().unwrap().clone();
                let tree_root = m2.root;
                let idx = (rng.random() * m2.tip_date_specs.len() as f64).floor() as usize;
                let spec = m2.tip_date_specs[idx];
                let node = spec.node;
                let dir = directed_topology(&history.tree, tree_root);
                let parent = *dir.parent.get(&node).expect("tipDateSlide: uncertain leaf has no parent");
                let t_old = *m2.node_times.get(&node).unwrap();
                let t_parent = *m2.node_times.get(&parent).unwrap();
                let w = leaf_age_family_scale(&spec.family) * m2.tip_date_window_scale;
                let t_new = t_old + (rng.random() * 2.0 - 1.0) * w;
                if !t_new.is_finite() || !(t_new < t_parent) {
                    let accept_draw = rng.random().dln();
                    let accepted = accept_draw < f64::NEG_INFINITY; // always false; state unchanged
                    (34, f64::NEG_INFINITY, accepted)
                } else {
                    let mut m2_new = m2.clone();
                    m2_new.node_times.insert(node, t_new);
                    let cur_prior = full_prior_from_param(param_prior_const, *bl_prior_rate, trait_c, history, Some(&m2));
                    // save → derive-proposed → (accept | RESTORE the pre-move cache verbatim): the dated
                    // reject-must-not-re-derive contract, owned by `with_mode2_bl_proposal`.
                    with_mode2_bl_proposal(history, m2_new, tree_root, |history, m2_new| {
                        let new_prior = full_prior_from_param(param_prior_const, *bl_prior_rate, trait_c, history, Some(&m2_new));
                        let new_ll = engine_likelihood(history, &sub_owner.sub_factor(q, pi, sub_snap.mix), &indel_factor, obs_table, trait_model.as_ref());
                        let log_accept = (new_ll - *cur_ll) + (new_prior - cur_prior); // op_log_hr = 0 (symmetric)
                        let accept_draw = rng.random().dln();
                        let accepted = kernel_accept(accept_draw, log_accept, &history, &caps);
                        if accepted {
                            *cur_ll = new_ll;
                            *mode2 = Some(m2_new);
                        }
                        ((34, log_accept, accepted), accepted)
                    })
                }
            }
            35 => {
                // bdsky.ReSlide: pick interval i (1 rng draw) THEN multiplicative log-space slide on Re[i]
                // (sample_normal = 2 draws), op_log_hr=ln(Re')−ln(Re); σ FIXED (adapt guards isBurnIn).
                // Re is tree-prior-only ⇒ ΔLL=0.  RNG ORDER: [interval-pick, u1, u2, accept] — the pick
                // draw comes BEFORE sample_normal (the ONLY tree-prior slide with a pre-normal draw).
                let cur_prior = full_prior_from_param(param_prior_const, *bl_prior_rate, trait_c, history, mode2.as_ref());
                let sigma = guarded_slide_sigma(guarded_log_sigma, axis as usize, mode2.as_ref().unwrap().bdsky_slide_sigma);
                let len = mode2.as_ref().unwrap().bdsky_re.len();
                let i = ((rng.random() * len as f64).floor() as usize).min(len - 1);
                let re_old = mode2.as_ref().unwrap().bdsky_re[i];
                let z = sample_normal(rng);
                let re_new = re_old * (sigma * z).dexp();
                let op_log_hr = re_new.dln() - re_old.dln();
                mode2.as_mut().unwrap().bdsky_re[i] = re_new;
                let new_prior = full_prior_from_param(param_prior_const, *bl_prior_rate, trait_c, history, mode2.as_ref());
                let log_accept = op_log_hr + (new_prior - cur_prior);
                let accept_draw = rng.random().dln();
                let accepted = kernel_accept(accept_draw, log_accept, &history, &caps);
                if !accepted {
                    mode2.as_mut().unwrap().bdsky_re[i] = re_old;
                }
                (35, log_accept, accepted)
            }
            36 => {
                // bdsky.deltaSlide: multiplicative log-space RW δ'=δ·exp(exp(ln σ)·sample_normal),
                // op_log_hr=ln(δ')−ln(δ); σ FIXED.  δ tree-prior-only ⇒ ΔLL=0.
                let cur_prior = full_prior_from_param(param_prior_const, *bl_prior_rate, trait_c, history, mode2.as_ref());
                let sigma = guarded_slide_sigma(guarded_log_sigma, axis as usize, mode2.as_ref().unwrap().bdsky_slide_sigma);
                let d_old = mode2.as_ref().unwrap().bdsky_delta;
                let z = sample_normal(rng);
                let d_new = d_old * (sigma * z).dexp();
                let op_log_hr = d_new.dln() - d_old.dln();
                mode2.as_mut().unwrap().bdsky_delta = d_new;
                let new_prior = full_prior_from_param(param_prior_const, *bl_prior_rate, trait_c, history, mode2.as_ref());
                let log_accept = op_log_hr + (new_prior - cur_prior);
                let accept_draw = rng.random().dln();
                let accepted = kernel_accept(accept_draw, log_accept, &history, &caps);
                if !accepted {
                    mode2.as_mut().unwrap().bdsky_delta = d_old;
                }
                (36, log_accept, accepted)
            }
            37 => {
                // bdsky.sSlide: LOGIT-space RW on s ∈ (0,1) (like bd.turnoverSlide/arm 32): y=logit(s);
                // y'=y+σ·Z; s'=σ(y'); op_log_hr=ln(s'(1−s'))−ln(s(1−s)); σ FIXED.  s tree-prior-only ⇒
                // ΔLL=0.  Boundary s∉(0,1) → logHR=−∞ WITHOUT a stdNormal draw ⇒ the accept-draw rejects.
                let cur_prior = full_prior_from_param(param_prior_const, *bl_prior_rate, trait_c, history, mode2.as_ref());
                let s_old = mode2.as_ref().unwrap().bdsky_s;
                if !(s_old > 0.0) || !(s_old < 1.0) {
                    let accept_draw = rng.random().dln();
                    let accepted = accept_draw < f64::NEG_INFINITY;
                    (37, f64::NEG_INFINITY, accepted)
                } else {
                    let sigma = guarded_slide_sigma(guarded_log_sigma, axis as usize, mode2.as_ref().unwrap().bdsky_slide_sigma);
                    let z = sample_normal(rng);
                    let y = (s_old / (1.0 - s_old)).dln();
                    let y_new = y + sigma * z;
                    let s_new = 1.0 / (1.0 + (-y_new).dexp());
                    let op_log_hr = (s_new * (1.0 - s_new)).dln() - (s_old * (1.0 - s_old)).dln();
                    mode2.as_mut().unwrap().bdsky_s = s_new;
                    let new_prior = full_prior_from_param(param_prior_const, *bl_prior_rate, trait_c, history, mode2.as_ref());
                    let log_accept = op_log_hr + (new_prior - cur_prior);
                    let accept_draw = rng.random().dln();
                    let accepted = kernel_accept(accept_draw, log_accept, &history, &caps);
                    if !accepted {
                        mode2.as_mut().unwrap().bdsky_s = s_old;
                    }
                    (37, log_accept, accepted)
                }
            }
            38 => {
                // bdsir.R0Slide: multiplicative log-space R0'=R0·exp(exp(ln σ)·sample_normal); σ FIXED.
                let cur_prior = full_prior_from_param(param_prior_const, *bl_prior_rate, trait_c, history, mode2.as_ref());
                let sigma = guarded_slide_sigma(guarded_log_sigma, axis as usize, mode2.as_ref().unwrap().bdsir_slide_sigma);
                let x_old = mode2.as_ref().unwrap().bdsir_r0;
                let z = sample_normal(rng);
                let x_new = x_old * (sigma * z).dexp();
                let op_log_hr = x_new.dln() - x_old.dln();
                mode2.as_mut().unwrap().bdsir_r0 = x_new;
                let new_prior = full_prior_from_param(param_prior_const, *bl_prior_rate, trait_c, history, mode2.as_ref());
                let log_accept = op_log_hr + (new_prior - cur_prior);
                let accept_draw = rng.random().dln();
                let accepted = kernel_accept(accept_draw, log_accept, &history, &caps);
                if !accepted {
                    mode2.as_mut().unwrap().bdsir_r0 = x_old;
                }
                (38, log_accept, accepted)
            }
            39 => {
                // bdsir.deltaSlide: multiplicative log-space on bdsir_delta.
                let cur_prior = full_prior_from_param(param_prior_const, *bl_prior_rate, trait_c, history, mode2.as_ref());
                let sigma = guarded_slide_sigma(guarded_log_sigma, axis as usize, mode2.as_ref().unwrap().bdsir_slide_sigma);
                let x_old = mode2.as_ref().unwrap().bdsir_delta;
                let z = sample_normal(rng);
                let x_new = x_old * (sigma * z).dexp();
                let op_log_hr = x_new.dln() - x_old.dln();
                mode2.as_mut().unwrap().bdsir_delta = x_new;
                let new_prior = full_prior_from_param(param_prior_const, *bl_prior_rate, trait_c, history, mode2.as_ref());
                let log_accept = op_log_hr + (new_prior - cur_prior);
                let accept_draw = rng.random().dln();
                let accepted = kernel_accept(accept_draw, log_accept, &history, &caps);
                if !accepted {
                    mode2.as_mut().unwrap().bdsir_delta = x_old;
                }
                (39, log_accept, accepted)
            }
            40 => {
                // bdsir.sSlide: LOGIT-space (mirrors arm 37); s∉(0,1) → −∞ WITHOUT a sample_normal draw.
                let cur_prior = full_prior_from_param(param_prior_const, *bl_prior_rate, trait_c, history, mode2.as_ref());
                let s_old = mode2.as_ref().unwrap().bdsir_s;
                if !(s_old > 0.0) || !(s_old < 1.0) {
                    let accept_draw = rng.random().dln();
                    let accepted = accept_draw < f64::NEG_INFINITY;
                    (40, f64::NEG_INFINITY, accepted)
                } else {
                    let sigma = guarded_slide_sigma(guarded_log_sigma, axis as usize, mode2.as_ref().unwrap().bdsir_slide_sigma);
                    let z = sample_normal(rng);
                    let y = (s_old / (1.0 - s_old)).dln();
                    let y_new = y + sigma * z;
                    let s_new = 1.0 / (1.0 + (-y_new).dexp());
                    let op_log_hr = (s_new * (1.0 - s_new)).dln() - (s_old * (1.0 - s_old)).dln();
                    mode2.as_mut().unwrap().bdsir_s = s_new;
                    let new_prior = full_prior_from_param(param_prior_const, *bl_prior_rate, trait_c, history, mode2.as_ref());
                    let log_accept = op_log_hr + (new_prior - cur_prior);
                    let accept_draw = rng.random().dln();
                    let accepted = kernel_accept(accept_draw, log_accept, &history, &caps);
                    if !accepted {
                        mode2.as_mut().unwrap().bdsir_s = s_old;
                    }
                    (40, log_accept, accepted)
                }
            }
            41 => {
                // bdsir.NSlide: multiplicative log-space on bdsir_n (only pushed when sample_bdsir_n).
                let cur_prior = full_prior_from_param(param_prior_const, *bl_prior_rate, trait_c, history, mode2.as_ref());
                let sigma = guarded_slide_sigma(guarded_log_sigma, axis as usize, mode2.as_ref().unwrap().bdsir_slide_sigma);
                let x_old = mode2.as_ref().unwrap().bdsir_n;
                let z = sample_normal(rng);
                let x_new = x_old * (sigma * z).dexp();
                let op_log_hr = x_new.dln() - x_old.dln();
                mode2.as_mut().unwrap().bdsir_n = x_new;
                let new_prior = full_prior_from_param(param_prior_const, *bl_prior_rate, trait_c, history, mode2.as_ref());
                let log_accept = op_log_hr + (new_prior - cur_prior);
                let accept_draw = rng.random().dln();
                let accepted = kernel_accept(accept_draw, log_accept, &history, &caps);
                if !accepted {
                    mode2.as_mut().unwrap().bdsir_n = x_old;
                }
                (41, log_accept, accepted)
            }
            42 => {
                // phydyn.R0Slide: multiplicative log-space on phydyn_r0; σ FIXED (adapt guards !isBurnIn).
                let cur_prior = full_prior_from_param(param_prior_const, *bl_prior_rate, trait_c, history, mode2.as_ref());
                let sigma = guarded_slide_sigma(guarded_log_sigma, axis as usize, mode2.as_ref().unwrap().phydyn_slide_sigma);
                let x_old = mode2.as_ref().unwrap().phydyn_r0;
                let z = sample_normal(rng);
                let x_new = x_old * (sigma * z).dexp();
                let op_log_hr = x_new.dln() - x_old.dln();
                mode2.as_mut().unwrap().phydyn_r0 = x_new;
                let new_prior = full_prior_from_param(param_prior_const, *bl_prior_rate, trait_c, history, mode2.as_ref());
                let log_accept = op_log_hr + (new_prior - cur_prior);
                let accept_draw = rng.random().dln();
                let accepted = kernel_accept(accept_draw, log_accept, &history, &caps);
                if !accepted {
                    mode2.as_mut().unwrap().phydyn_r0 = x_old;
                }
                (42, log_accept, accepted)
            }
            43 => {
                // phydyn.gammaSlide: multiplicative log-space on phydyn_gamma (recovery rate γ≡δ).
                let cur_prior = full_prior_from_param(param_prior_const, *bl_prior_rate, trait_c, history, mode2.as_ref());
                let sigma = guarded_slide_sigma(guarded_log_sigma, axis as usize, mode2.as_ref().unwrap().phydyn_slide_sigma);
                let x_old = mode2.as_ref().unwrap().phydyn_gamma;
                let z = sample_normal(rng);
                let x_new = x_old * (sigma * z).dexp();
                let op_log_hr = x_new.dln() - x_old.dln();
                mode2.as_mut().unwrap().phydyn_gamma = x_new;
                let new_prior = full_prior_from_param(param_prior_const, *bl_prior_rate, trait_c, history, mode2.as_ref());
                let log_accept = op_log_hr + (new_prior - cur_prior);
                let accept_draw = rng.random().dln();
                let accepted = kernel_accept(accept_draw, log_accept, &history, &caps);
                if !accepted {
                    mode2.as_mut().unwrap().phydyn_gamma = x_old;
                }
                (43, log_accept, accepted)
            }
            44 => {
                // phydyn.originSlide: multiplicative log-space on phydyn_origin (the origin>rootAge
                // constraint enters ONLY through new_prior=−∞, not the proposal — matching TS).
                let cur_prior = full_prior_from_param(param_prior_const, *bl_prior_rate, trait_c, history, mode2.as_ref());
                let sigma = guarded_slide_sigma(guarded_log_sigma, axis as usize, mode2.as_ref().unwrap().phydyn_slide_sigma);
                let x_old = mode2.as_ref().unwrap().phydyn_origin;
                let z = sample_normal(rng);
                let x_new = x_old * (sigma * z).dexp();
                let op_log_hr = x_new.dln() - x_old.dln();
                mode2.as_mut().unwrap().phydyn_origin = x_new;
                let new_prior = full_prior_from_param(param_prior_const, *bl_prior_rate, trait_c, history, mode2.as_ref());
                let log_accept = op_log_hr + (new_prior - cur_prior);
                let accept_draw = rng.random().dln();
                let accepted = kernel_accept(accept_draw, log_accept, &history, &caps);
                if !accepted {
                    mode2.as_mut().unwrap().phydyn_origin = x_old;
                }
                (44, log_accept, accepted)
            }
            45 => {
                // phydyn.NSlide: multiplicative log-space on phydyn_n (only pushed when sample_phydyn_n).
                let cur_prior = full_prior_from_param(param_prior_const, *bl_prior_rate, trait_c, history, mode2.as_ref());
                let sigma = guarded_slide_sigma(guarded_log_sigma, axis as usize, mode2.as_ref().unwrap().phydyn_slide_sigma);
                let x_old = mode2.as_ref().unwrap().phydyn_n;
                let z = sample_normal(rng);
                let x_new = x_old * (sigma * z).dexp();
                let op_log_hr = x_new.dln() - x_old.dln();
                mode2.as_mut().unwrap().phydyn_n = x_new;
                let new_prior = full_prior_from_param(param_prior_const, *bl_prior_rate, trait_c, history, mode2.as_ref());
                let log_accept = op_log_hr + (new_prior - cur_prior);
                let accept_draw = rng.random().dln();
                let accepted = kernel_accept(accept_draw, log_accept, &history, &caps);
                if !accepted {
                    mode2.as_mut().unwrap().phydyn_n = x_old;
                }
                (45, log_accept, accepted)
            }
            46 => {
                // epiinf.ReSlide: multiplicative log-space on epiinf_re; σ FIXED (adapt guards !isBurnIn).
                let cur_prior = full_prior_from_param(param_prior_const, *bl_prior_rate, trait_c, history, mode2.as_ref());
                let sigma = guarded_slide_sigma(guarded_log_sigma, axis as usize, mode2.as_ref().unwrap().epiinf_slide_sigma);
                let x_old = mode2.as_ref().unwrap().epiinf_re;
                let z = sample_normal(rng);
                let x_new = x_old * (sigma * z).dexp();
                let op_log_hr = x_new.dln() - x_old.dln();
                mode2.as_mut().unwrap().epiinf_re = x_new;
                let new_prior = full_prior_from_param(param_prior_const, *bl_prior_rate, trait_c, history, mode2.as_ref());
                let log_accept = op_log_hr + (new_prior - cur_prior);
                let accept_draw = rng.random().dln();
                let accepted = kernel_accept(accept_draw, log_accept, &history, &caps);
                if !accepted {
                    mode2.as_mut().unwrap().epiinf_re = x_old;
                }
                (46, log_accept, accepted)
            }
            47 => {
                // epiinf.deltaSlide: multiplicative log-space on epiinf_delta (becoming-uninfectious δ).
                let cur_prior = full_prior_from_param(param_prior_const, *bl_prior_rate, trait_c, history, mode2.as_ref());
                let sigma = guarded_slide_sigma(guarded_log_sigma, axis as usize, mode2.as_ref().unwrap().epiinf_slide_sigma);
                let x_old = mode2.as_ref().unwrap().epiinf_delta;
                let z = sample_normal(rng);
                let x_new = x_old * (sigma * z).dexp();
                let op_log_hr = x_new.dln() - x_old.dln();
                mode2.as_mut().unwrap().epiinf_delta = x_new;
                let new_prior = full_prior_from_param(param_prior_const, *bl_prior_rate, trait_c, history, mode2.as_ref());
                let log_accept = op_log_hr + (new_prior - cur_prior);
                let accept_draw = rng.random().dln();
                let accepted = kernel_accept(accept_draw, log_accept, &history, &caps);
                if !accepted {
                    mode2.as_mut().unwrap().epiinf_delta = x_old;
                }
                (47, log_accept, accepted)
            }
            48 => {
                // epiinf.sSlide: LOGIT-space (mirrors bdsir arm 40); s∉(0,1) → −∞ WITHOUT a sample_normal draw.
                let cur_prior = full_prior_from_param(param_prior_const, *bl_prior_rate, trait_c, history, mode2.as_ref());
                let s_old = mode2.as_ref().unwrap().epiinf_s;
                if !(s_old > 0.0) || !(s_old < 1.0) {
                    let accept_draw = rng.random().dln();
                    let accepted = accept_draw < f64::NEG_INFINITY;
                    (48, f64::NEG_INFINITY, accepted)
                } else {
                    let sigma = guarded_slide_sigma(guarded_log_sigma, axis as usize, mode2.as_ref().unwrap().epiinf_slide_sigma);
                    let z = sample_normal(rng);
                    let y = (s_old / (1.0 - s_old)).dln();
                    let y_new = y + sigma * z;
                    let s_new = 1.0 / (1.0 + (-y_new).dexp());
                    let op_log_hr = (s_new * (1.0 - s_new)).dln() - (s_old * (1.0 - s_old)).dln();
                    mode2.as_mut().unwrap().epiinf_s = s_new;
                    let new_prior = full_prior_from_param(param_prior_const, *bl_prior_rate, trait_c, history, mode2.as_ref());
                    let log_accept = op_log_hr + (new_prior - cur_prior);
                    let accept_draw = rng.random().dln();
                    let accepted = kernel_accept(accept_draw, log_accept, &history, &caps);
                    if !accepted {
                        mode2.as_mut().unwrap().epiinf_s = s_old;
                    }
                    (48, log_accept, accepted)
                }
            }
            49 => {
                // bdmm.ReSlide: multiplicative log-space over the L·K Re vector — ALWAYS draws the
                // interval-pick (like bdsky arm 35), NO len==1 special-case. σ round-tripped.
                let cur_prior = full_prior_from_param(param_prior_const, *bl_prior_rate, trait_c, history, mode2.as_ref());
                let sigma = guarded_slide_sigma(guarded_log_sigma, axis as usize, mode2.as_ref().unwrap().bdmm_slide_sigma);
                let len = mode2.as_ref().unwrap().bdmm_re.len();
                let i = ((rng.random() * len as f64).floor() as usize).min(len - 1);
                let old = mode2.as_ref().unwrap().bdmm_re[i];
                let z = sample_normal(rng);
                let new = old * (sigma * z).dexp();
                let op_log_hr = new.dln() - old.dln();
                mode2.as_mut().unwrap().bdmm_re[i] = new;
                let new_prior = full_prior_from_param(param_prior_const, *bl_prior_rate, trait_c, history, mode2.as_ref());
                let log_accept = op_log_hr + (new_prior - cur_prior);
                let accepted = kernel_accept(rng.random().dln(), log_accept, &history, &caps);
                if !accepted {
                    mode2.as_mut().unwrap().bdmm_re[i] = old;
                }
                (49, log_accept, accepted)
            }
            50 => {
                // bdmm.deltaSlide: multiplicative log-space; len==1 ⇒ i=0 (NO pick draw) else pick.
                let cur_prior = full_prior_from_param(param_prior_const, *bl_prior_rate, trait_c, history, mode2.as_ref());
                let sigma = guarded_slide_sigma(guarded_log_sigma, axis as usize, mode2.as_ref().unwrap().bdmm_slide_sigma);
                let len = mode2.as_ref().unwrap().bdmm_delta.len();
                let i = if len == 1 { 0 } else { ((rng.random() * len as f64).floor() as usize).min(len - 1) };
                let old = mode2.as_ref().unwrap().bdmm_delta[i];
                let z = sample_normal(rng);
                let new = old * (sigma * z).dexp();
                let op_log_hr = new.dln() - old.dln();
                mode2.as_mut().unwrap().bdmm_delta[i] = new;
                let new_prior = full_prior_from_param(param_prior_const, *bl_prior_rate, trait_c, history, mode2.as_ref());
                let log_accept = op_log_hr + (new_prior - cur_prior);
                let accepted = kernel_accept(rng.random().dln(), log_accept, &history, &caps);
                if !accepted {
                    mode2.as_mut().unwrap().bdmm_delta[i] = old;
                }
                (50, log_accept, accepted)
            }
            51 => {
                // bdmm.sSlide: LOGIT-space; len==1 ⇒ i=0 else pick; s∉(0,1) ⇒ −∞ WITHOUT a sample_normal.
                let cur_prior = full_prior_from_param(param_prior_const, *bl_prior_rate, trait_c, history, mode2.as_ref());
                let len = mode2.as_ref().unwrap().bdmm_s.len();
                let i = if len == 1 { 0 } else { ((rng.random() * len as f64).floor() as usize).min(len - 1) };
                let s_old = mode2.as_ref().unwrap().bdmm_s[i];
                if !(s_old > 0.0) || !(s_old < 1.0) {
                    let accepted = rng.random().dln() < f64::NEG_INFINITY;
                    (51, f64::NEG_INFINITY, accepted)
                } else {
                    let sigma = guarded_slide_sigma(guarded_log_sigma, axis as usize, mode2.as_ref().unwrap().bdmm_slide_sigma);
                    let z = sample_normal(rng);
                    let y = (s_old / (1.0 - s_old)).dln();
                    let y_new = y + sigma * z;
                    let s_new = 1.0 / (1.0 + (-y_new).dexp());
                    let op_log_hr = (s_new * (1.0 - s_new)).dln() - (s_old * (1.0 - s_old)).dln();
                    mode2.as_mut().unwrap().bdmm_s[i] = s_new;
                    let new_prior = full_prior_from_param(param_prior_const, *bl_prior_rate, trait_c, history, mode2.as_ref());
                    let log_accept = op_log_hr + (new_prior - cur_prior);
                    let accepted = kernel_accept(rng.random().dln(), log_accept, &history, &caps);
                    if !accepted {
                        mode2.as_mut().unwrap().bdmm_s[i] = s_old;
                    }
                    (51, log_accept, accepted)
                }
            }
            52 => {
                // bdmm.migSlide (PositiveVectorSlide): σ stored DIRECTLY (NOT log-round-tripped); z=σ·N;
                // new=old·exp(z); op_log_hr=z. Only pushed when n_off>0 (so len>0 here).
                let cur_prior = full_prior_from_param(param_prior_const, *bl_prior_rate, trait_c, history, mode2.as_ref());
                let sigma = mode2.as_ref().unwrap().bdmm_mig_sigma; // NO .dln().dexp()
                let len = mode2.as_ref().unwrap().bdmm_migration.len();
                let i = ((rng.random() * len as f64).floor() as usize).min(len - 1);
                let old = mode2.as_ref().unwrap().bdmm_migration[i];
                let z = sigma * sample_normal(rng);
                let new = old * z.dexp();
                let op_log_hr = z;
                mode2.as_mut().unwrap().bdmm_migration[i] = new;
                let new_prior = full_prior_from_param(param_prior_const, *bl_prior_rate, trait_c, history, mode2.as_ref());
                let log_accept = op_log_hr + (new_prior - cur_prior);
                let accepted = kernel_accept(rng.random().dln(), log_accept, &history, &caps);
                if !accepted {
                    mode2.as_mut().unwrap().bdmm_migration[i] = old;
                }
                (52, log_accept, accepted)
            }
            53 => {
                // bdmm.originFreqSlide (Dirichlet-RW): reuse block_gibbs::sample_dirichlet + log_dirichlet_density
                // VERBATIM (a hand-rolled Gamma would desync the rng). Non-finite logHR ⇒ self-reject (draws
                // already consumed). op_log_hr = logDir(π_old; α_rev) − logDir(π_new; α_fwd).
                let cur_prior = full_prior_from_param(param_prior_const, *bl_prior_rate, trait_c, history, mode2.as_ref());
                let conc = mode2.as_ref().unwrap().bdmm_origin_freq_conc;
                let pi_old = mode2.as_ref().unwrap().bdmm_origin_freq.clone();
                let alpha_fwd: Vec<f64> = pi_old.iter().map(|p| conc * p).collect();
                let pi_new = crate::kernels::block_gibbs::sample_dirichlet(&alpha_fwd, rng);
                let alpha_rev: Vec<f64> = pi_new.iter().map(|p| conc * p).collect();
                let op_log_hr = crate::kernels::block_gibbs::log_dirichlet_density(&pi_old, &alpha_rev) - crate::kernels::block_gibbs::log_dirichlet_density(&pi_new, &alpha_fwd);
                if !op_log_hr.is_finite() {
                    let accepted = rng.random().dln() < f64::NEG_INFINITY;
                    (53, f64::NEG_INFINITY, accepted)
                } else {
                    mode2.as_mut().unwrap().bdmm_origin_freq = pi_new;
                    let new_prior = full_prior_from_param(param_prior_const, *bl_prior_rate, trait_c, history, mode2.as_ref());
                    let log_accept = op_log_hr + (new_prior - cur_prior);
                    let accepted = kernel_accept(rng.random().dln(), log_accept, &history, &caps);
                    if !accepted {
                        mode2.as_mut().unwrap().bdmm_origin_freq = pi_old;
                    }
                    (53, log_accept, accepted)
                }
            }
            19 | 20 | 21 | 22 | 23 | 24 => {
                // Mode-2 dated MH structural moves (ts/timetree/moves.ts).  Each: draw the proposal (in
                // the EXACT TS rng order), build proposed node_times (+ rates for upDown), re-derive the
                // branch lengths, then the runner's term-op accept: logHR = op + (newLL − curLL) +
                // (newPrior − curPrior).  newPrior/curPrior = mode2_log_prior (coalescent + strict clock);
                // newLL re-scores the derived lengths (upDown's ×s/÷s cancels only to ULP, so it too is
                // re-derived + re-scored — matching TS which re-derives via deriveBranchLengths).
                let m2 = mode2.as_ref().unwrap().clone();
                let tree_root = m2.root;
                let dir = directed_topology(&history.tree, tree_root);
                let mut m2_new = m2.clone();
                let mut op_log_hr = 0.0f64;
                let mut is_noop = false;
                match axis {
                    19 => {
                        // nodeHeightSlide: candidates = non-root internal nodes (canonical asc). Empty ⇒
                        // no-op (0 propose draws). Else pick m (1 draw), tNew = lo + rng·(hi−lo) (1 draw).
                        let candidates = non_root_internal_nodes(&history.tree, tree_root);
                        if candidates.is_empty() {
                            is_noop = true;
                        } else {
                            let idx = (rng.random() * candidates.len() as f64).floor() as usize;
                            let node_m = candidates[idx];
                            let lo = dir
                                .children
                                .get(&node_m)
                                .unwrap()
                                .iter()
                                .map(|c| *m2.node_times.get(c).unwrap())
                                .fold(f64::NEG_INFINITY, f64::max);
                            let p = *dir.parent.get(&node_m).unwrap();
                            let hi = *m2.node_times.get(&p).unwrap();
                            let t_new = lo + rng.random() * (hi - lo);
                            m2_new.node_times.insert(node_m, t_new);
                            op_log_hr = 0.0;
                        }
                    }
                    20 => {
                        // timesScaling: δ=(rng·2−1)·D (1 draw); scale internal ages ×s; logHR = kUp·δ;
                        // out-of-support (tip-dating) ⇒ −∞.
                        let d = m2.time_log_scale_bound;
                        let delta = (rng.random() * 2.0 - 1.0) * d;
                        let s = delta.dexp();
                        let mut k_up = 0.0f64;
                        for &n in get_tree_nodes(&history.tree).iter() {
                            if degree(n, &history.tree) <= 1 {
                                continue;
                            }
                            let t = *m2.node_times.get(&n).unwrap();
                            m2_new.node_times.insert(n, t * s);
                            k_up += 1.0;
                        }
                        if !time_order_valid(&m2_new.node_times, &dir, tree_root, &history.tree) {
                            op_log_hr = f64::NEG_INFINITY;
                        } else {
                            op_log_hr = k_up * delta;
                        }
                    }
                    21 => {
                        // rootHeightSlide: h = t_root − maxChildAge; if kids empty OR h≤0 ⇒ no-op (NO δ
                        // draw). Else δ=(rng·2−1)·D (1 draw); t_root' = maxChildAge + h·e^δ; logHR = δ.
                        let kids = dir.children.get(&tree_root).cloned().unwrap_or_default();
                        if kids.is_empty() {
                            is_noop = true;
                        } else {
                            let max_child_age = kids
                                .iter()
                                .map(|c| *m2.node_times.get(c).unwrap())
                                .fold(f64::NEG_INFINITY, f64::max);
                            let t_root = *m2.node_times.get(&tree_root).unwrap();
                            let h = t_root - max_child_age;
                            if !(h > 0.0) {
                                is_noop = true;
                            } else {
                                let d = m2.time_log_scale_bound;
                                let delta = (rng.random() * 2.0 - 1.0) * d;
                                m2_new.node_times.insert(tree_root, max_child_age + h * delta.dexp());
                                op_log_hr = delta;
                            }
                        }
                    }
                    22 => {
                        // upDown: δ=(rng·2−1)·D (1 draw); internal ages ×s, ALL rates ÷s;
                        // kDown = 1 (strict) / nRates (UCLN) ⇒ logHR = (kUp − kDown)·δ; out-of-support ⇒ −∞.
                        let d = m2.ud_log_scale_bound;
                        let delta = (rng.random() * 2.0 - 1.0) * d;
                        let s = delta.dexp();
                        let mut k_up = 0.0f64;
                        for &n in get_tree_nodes(&history.tree).iter() {
                            if degree(n, &history.tree) <= 1 {
                                continue;
                            }
                            let t = *m2.node_times.get(&n).unwrap();
                            m2_new.node_times.insert(n, t * s);
                            k_up += 1.0;
                        }
                        if !time_order_valid(&m2_new.node_times, &dir, tree_root, &history.tree) {
                            op_log_hr = f64::NEG_INFINITY;
                        } else {
                            let mut n_rates = 0.0f64;
                            for (_bk, rate) in m2_new.clock_rates.iter_mut() {
                                *rate /= s;
                                n_rates += 1.0;
                            }
                            // κ↓: STRICT clock ⇒ 1 (the shared rate is ONE coordinate); UCLN ⇒ nRates
                            // (each per-branch rate is a free coordinate), so logHR = (kUp − κ↓)·δ.
                            let k_down = if m2.ucln { n_rates } else { 1.0 };
                            op_log_hr = (k_up - k_down) * delta;
                        }
                    }
                    23 => {
                        // clockRateSlide (UCLN): pick a branch (canonical ascending), ρ' = ρ·e^δ,
                        // δ~U(−D,D); Jacobian e^δ ⇒ logHR = δ.  Only that branch length changes.
                        let mut keys: Vec<BranchKey> = m2.clock_rates.keys().copied().collect();
                        keys.sort_unstable();
                        let bk = keys[(rng.random() * keys.len() as f64).floor() as usize];
                        let delta = (rng.random() * 2.0 - 1.0) * m2.clock_rate_log_scale_bound;
                        let cur = *m2.clock_rates.get(&bk).unwrap();
                        m2_new.clock_rates.insert(bk, cur * delta.dexp());
                        op_log_hr = delta;
                    }
                    _ => {
                        // clockRateSwap (UCLN, axis 24): swap two distinct branches' rates (canonical
                        // ascending); symmetric ⇒ logHR = 0 (the exchangeable UCLN rate multiset is
                        // unchanged ⇒ the clock prior cancels; a likelihood-only relocation).  < 2 ⇒ no-op.
                        let mut keys: Vec<BranchKey> = m2.clock_rates.keys().copied().collect();
                        keys.sort_unstable();
                        if keys.len() < 2 {
                            is_noop = true;
                        } else {
                            let i = (rng.random() * keys.len() as f64).floor() as usize;
                            let mut j = (rng.random() * (keys.len() - 1) as f64).floor() as usize;
                            if j >= i {
                                j += 1;
                            }
                            let ri = *m2.clock_rates.get(&keys[i]).unwrap();
                            let rj = *m2.clock_rates.get(&keys[j]).unwrap();
                            m2_new.clock_rates.insert(keys[i], rj);
                            m2_new.clock_rates.insert(keys[j], ri);
                            op_log_hr = 0.0;
                        }
                    }
                }
                if is_noop {
                    // Identity no-op (still an MH op ⇒ still consumes the accept draw): logHR 0, no change.
                    let accept_draw = rng.random().dln();
                    let accepted = kernel_accept(accept_draw, 0.0, &history, &caps);
                    (axis, 0.0, accepted)
                } else if !op_log_hr.is_finite() {
                    // OUT-OF-SUPPORT (timesScaling axis 20 / upDown axis 22 scaled an internal node BELOW a
                    // fixed dated tip ⇒ time_order_valid failed ⇒ op_log_hr = −∞).  TS short-circuits
                    // (ts/timetree/moves.ts timesScaling:177 / upDown:335) returning the UNCHANGED state with
                    // logHR = −∞, so the runner scores newLL/newPrior on the unchanged history (= current)
                    // ⇒ logAccept = −∞ + 0 + 0 = −∞ and rejects.  The engine must NOT derive the out-of-order
                    // ages here: derive_branch_lengths_into would write a NEGATIVE pendant length (t_child >
                    // t_parent) and engine_likelihood would return NaN (log of a negative TKF92 time), so the
                    // recorded logHR would be NaN — diverging from TS's −∞ (#90C).  State stays unchanged; the
                    // accept draw is still consumed (MH op), and accept_draw < −∞ is always false ⇒ reject.
                    let accept_draw = rng.random().dln();
                    let accepted = kernel_accept(accept_draw, op_log_hr, &history, &caps);
                    (axis, op_log_hr, accepted)
                } else {
                    // cur_prior on the CURRENT state (borrows history.tree immutably) BEFORE the bl write.
                    let cur_prior = full_prior_from_param(param_prior_const, *bl_prior_rate, trait_c, history, Some(&m2));
                    // save → derive-proposed → (accept | RESTORE the pre-move cache verbatim).  The
                    // reject-must-RESTORE-never-re-derive contract lives in `with_mode2_bl_proposal` (see its
                    // doc comment for the 1-ULP canary it closes); both dated arms route through it.
                    with_mode2_bl_proposal(history, m2_new, tree_root, |history, m2_new| {
                        let new_prior = full_prior_from_param(param_prior_const, *bl_prior_rate, trait_c, history, Some(&m2_new));
                        let new_ll = engine_likelihood(history, &sub_owner.sub_factor(q, pi, sub_snap.mix), &indel_factor, obs_table, trait_model.as_ref());
                        let log_accept = op_log_hr + (new_ll - *cur_ll) + (new_prior - cur_prior);
                        let accept_draw = rng.random().dln();
                        let accepted = kernel_accept(accept_draw, log_accept, &history, &caps);
                        if accepted {
                            *cur_ll = new_ll;
                            *mode2 = Some(m2_new);
                        }
                        ((axis, log_accept, accepted), accepted)
                    })
                }
            }
            56 => {
                // Inc 18 fbd.sampledAncestorToggle: the reversible-jump leaf↔SA flip (topology + ages +
                // observed-internal likelihood).  Its own function (tree/pairwise/seq_len surgery + the full
                // engine_likelihood ΔLL — unlike the tree-prior-only slides).  Consumes the fossil-pick +
                // (sa→leaf) t_p + accept draws internally; returns (56, log_accept, accepted).
                fbd_sa_toggle_move(history, cur_ll, rng, mode2.as_mut().unwrap(), q, pi, *lambda, *mu, *r, sub_snap, SubOwnerRef { tkfdp: None, site_nu: None, ..sub_owner }, &indel_factor, caps, obs_table, param_prior_const, *bl_prior_rate, trait_model.as_ref())
            }
            57 => {
                // mascot.NeSlide (PositiveVectorSlide): σ stored DIRECTLY (NOT log-round-tripped); z=σ·N;
                // new=old·exp(z); op_log_hr=z.  Tree-prior-only ⇒ ΔLL=0 (mode2_log_prior carries the density).
                let cur_prior = full_prior_from_param(param_prior_const, *bl_prior_rate, trait_c, history, mode2.as_ref());
                let sigma = mode2.as_ref().unwrap().mascot_ne_sigma; // NO .dln().dexp()
                let len = mode2.as_ref().unwrap().mascot_ne.len();
                let i = ((rng.random() * len as f64).floor() as usize).min(len - 1);
                let old = mode2.as_ref().unwrap().mascot_ne[i];
                let z = sigma * sample_normal(rng);
                let new = old * z.dexp();
                let op_log_hr = z;
                mode2.as_mut().unwrap().mascot_ne[i] = new;
                let new_prior = full_prior_from_param(param_prior_const, *bl_prior_rate, trait_c, history, mode2.as_ref());
                let log_accept = op_log_hr + (new_prior - cur_prior);
                let accepted = kernel_accept(rng.random().dln(), log_accept, &history, &caps);
                if !accepted {
                    mode2.as_mut().unwrap().mascot_ne[i] = old;
                }
                (57, log_accept, accepted)
            }
            58 => {
                // mascot.migSlide (PositiveVectorSlide): identical to arm 57 on the migration vector.  Only
                // pushed when n_off>0 (so len>0 here).
                let cur_prior = full_prior_from_param(param_prior_const, *bl_prior_rate, trait_c, history, mode2.as_ref());
                let sigma = mode2.as_ref().unwrap().mascot_mig_sigma; // NO .dln().dexp()
                let len = mode2.as_ref().unwrap().mascot_migration.len();
                let i = ((rng.random() * len as f64).floor() as usize).min(len - 1);
                let old = mode2.as_ref().unwrap().mascot_migration[i];
                let z = sigma * sample_normal(rng);
                let new = old * z.dexp();
                let op_log_hr = z;
                mode2.as_mut().unwrap().mascot_migration[i] = new;
                let new_prior = full_prior_from_param(param_prior_const, *bl_prior_rate, trait_c, history, mode2.as_ref());
                let log_accept = op_log_hr + (new_prior - cur_prior);
                let accepted = kernel_accept(rng.random().dln(), log_accept, &history, &caps);
                if !accepted {
                    mode2.as_mut().unwrap().mascot_migration[i] = old;
                }
                (58, log_accept, accepted)
            }
            // SEIR-PhyDyn PositiveVectorSlides (ops 99-103): R0(Vec)/γ(scalar)/origin(scalar)/mig(Vec)/N(Vec).
            // Each clones arm 57: σ stored DIRECTLY; draw the index (even a len-1 scalar draws one rng for
            // sync, floor→0), z=σ·N, new=old·exp(z), op_log_hr=z; tree-prior-only ⇒ ΔLL=0.
            99 => {
                let cur_prior = full_prior_from_param(param_prior_const, *bl_prior_rate, trait_c, history, mode2.as_ref());
                let sigma = mode2.as_ref().unwrap().seir_r0_sigma;
                let len = mode2.as_ref().unwrap().seir_r0.len();
                let i = ((rng.random() * len as f64).floor() as usize).min(len - 1);
                let old = mode2.as_ref().unwrap().seir_r0[i];
                let z = sigma * sample_normal(rng);
                let new = old * z.dexp();
                mode2.as_mut().unwrap().seir_r0[i] = new;
                let new_prior = full_prior_from_param(param_prior_const, *bl_prior_rate, trait_c, history, mode2.as_ref());
                let log_accept = z + (new_prior - cur_prior);
                let accepted = kernel_accept(rng.random().dln(), log_accept, &history, &caps);
                if !accepted {
                    mode2.as_mut().unwrap().seir_r0[i] = old;
                }
                (99, log_accept, accepted)
            }
            100 => {
                let cur_prior = full_prior_from_param(param_prior_const, *bl_prior_rate, trait_c, history, mode2.as_ref());
                let sigma = mode2.as_ref().unwrap().seir_gamma_sigma;
                let _ = (rng.random() * 1.0_f64).floor(); // len-1 slot: draw the index (→0) for rng sync
                let old = mode2.as_ref().unwrap().seir_gamma;
                let z = sigma * sample_normal(rng);
                let new = old * z.dexp();
                mode2.as_mut().unwrap().seir_gamma = new;
                let new_prior = full_prior_from_param(param_prior_const, *bl_prior_rate, trait_c, history, mode2.as_ref());
                let log_accept = z + (new_prior - cur_prior);
                let accepted = kernel_accept(rng.random().dln(), log_accept, &history, &caps);
                if !accepted {
                    mode2.as_mut().unwrap().seir_gamma = old;
                }
                (100, log_accept, accepted)
            }
            101 => {
                let cur_prior = full_prior_from_param(param_prior_const, *bl_prior_rate, trait_c, history, mode2.as_ref());
                let sigma = mode2.as_ref().unwrap().seir_origin_sigma;
                let _ = (rng.random() * 1.0_f64).floor();
                let old = mode2.as_ref().unwrap().seir_origin;
                let z = sigma * sample_normal(rng);
                let new = old * z.dexp();
                mode2.as_mut().unwrap().seir_origin = new;
                let new_prior = full_prior_from_param(param_prior_const, *bl_prior_rate, trait_c, history, mode2.as_ref());
                let log_accept = z + (new_prior - cur_prior);
                let accepted = kernel_accept(rng.random().dln(), log_accept, &history, &caps);
                if !accepted {
                    mode2.as_mut().unwrap().seir_origin = old;
                }
                (101, log_accept, accepted)
            }
            102 => {
                let cur_prior = full_prior_from_param(param_prior_const, *bl_prior_rate, trait_c, history, mode2.as_ref());
                let sigma = mode2.as_ref().unwrap().seir_mig_sigma;
                let len = mode2.as_ref().unwrap().seir_migration.len();
                let i = ((rng.random() * len as f64).floor() as usize).min(len - 1);
                let old = mode2.as_ref().unwrap().seir_migration[i];
                let z = sigma * sample_normal(rng);
                let new = old * z.dexp();
                mode2.as_mut().unwrap().seir_migration[i] = new;
                let new_prior = full_prior_from_param(param_prior_const, *bl_prior_rate, trait_c, history, mode2.as_ref());
                let log_accept = z + (new_prior - cur_prior);
                let accepted = kernel_accept(rng.random().dln(), log_accept, &history, &caps);
                if !accepted {
                    mode2.as_mut().unwrap().seir_migration[i] = old;
                }
                (102, log_accept, accepted)
            }
            103 => {
                let cur_prior = full_prior_from_param(param_prior_const, *bl_prior_rate, trait_c, history, mode2.as_ref());
                let sigma = mode2.as_ref().unwrap().seir_n_sigma;
                let len = mode2.as_ref().unwrap().seir_n.len();
                let i = ((rng.random() * len as f64).floor() as usize).min(len - 1);
                let old = mode2.as_ref().unwrap().seir_n[i];
                let z = sigma * sample_normal(rng);
                let new = old * z.dexp();
                mode2.as_mut().unwrap().seir_n[i] = new;
                let new_prior = full_prior_from_param(param_prior_const, *bl_prior_rate, trait_c, history, mode2.as_ref());
                let log_accept = z + (new_prior - cur_prior);
                let accepted = kernel_accept(rng.random().dln(), log_accept, &history, &caps);
                if !accepted {
                    mode2.as_mut().unwrap().seir_n[i] = old;
                }
                (103, log_accept, accepted)
            }
            // ── §A5 trait-CTMC term-ops (phylogeography) ─────────────────────────────────────────────
            // The trait DATA-LL (`trait_log_likelihood`, folded into `engine_likelihood` via `Some(tm)`) changes
            // when the trait params change; the trait PRIOR (`trait_prior`: Dir(exch)+Dir(freq)+Gamma(rate)[+BSSVS])
            // changes too.  Both enter the accept `op + (newLL − curLL) + (newPrior − curPrior)`.  The SUBSTITUTION
            // factor is unchanged by a trait move (`sub_owner.sub_factor(…)` — same expr as the indel arm), so
            // newLL's sub/indel parts cancel ⇒ ΔLL = the trait-LL change, matching TS (the 'trait-ctmc' factor is
            // an ADDITIVE likelihood factor).
            // ★ W6.A-9 CLOSED the co-active-family deferral that stood here.  `trait_prior(tm)` is passed as
            // `full_prior_from_param`'s `trait_c`, so it is folded at the reference's CLI position — AFTER bl
            // (`exponentialBranchLength` :1220) and BEFORE the dated terms (:1388+) — instead of being added
            // to the `pp_no_bl` subtotal, which put it BEFORE bl.  With no second family `e_prior + owner_prior`
            // is 0 and the two spellings coincide; with `--bl-prior-rate` or `--sample-indel` co-active they
            // differ in the f64 fold seed, which is the 3.553e-15 canary.
            // ⛔ It is evaluated TWICE, straddling the mutation of `tm` — unlike the 88 non-trait arms, which
            // take the pre-bound `trait_c`, here the trait prior IS the moving quantity and its re-evaluation
            // IS the prior delta.  Substituting the loop-invariant `trait_c` would silently zero that delta.
            104 | 105 => {
                // trait.exchMove(104) / trait.freqMove(105) — SimplexDirichletMove on exch / freq: π'~Dir(κ·max(x,1e-12));
                // op logHR = logDir(cur|κ·max(next)) − logDir(next|κ·max(cur)).  The ts `max(x,1e-12)` floor is
                // LOAD-BEARING (distinct from the CAT profileSlide, which uses raw κ·p).  Non-finite HR ⇒ self-reject
                // (accept draw still taken).  rng: sample_dirichlet(len) → accept(1).  κ adapted at iter 99 (step()).
                let ga = gtr.as_ref().map(|gm| (gm.sampled.exch.as_slice(), gm.sampled.freq.as_slice(), gm.prior.a_rho, gm.prior.b_rho, gm.prior.a_pi));
                let e_prior = engine_prior(history, *lambda, *mu, *r, None, indel_h, sub_snap, ga, gy94_args) + owner_prior;
                let tm = trait_model.as_mut().unwrap();
                let (kappa, is_exch) = if axis == 104 { (tm.adapt.exch_kappa, true) } else { (tm.adapt.freq_kappa, false) };
                let old: Vec<f64> = if is_exch { tm.sampled.exch.clone() } else { tm.sampled.freq.clone() };
                let alpha_fwd: Vec<f64> = old.iter().map(|&x| kappa * x.max(1e-12)).collect();
                let new_vec = crate::kernels::block_gibbs::sample_dirichlet(&alpha_fwd, rng);
                let alpha_rev: Vec<f64> = new_vec.iter().map(|&x| kappa * x.max(1e-12)).collect();
                let op_log_hr = crate::kernels::block_gibbs::log_dirichlet_density(&old, &alpha_rev) - crate::kernels::block_gibbs::log_dirichlet_density(&new_vec, &alpha_fwd);
                if !op_log_hr.is_finite() {
                    let _ad = rng.random().dln();
                    (axis, f64::NEG_INFINITY, false)
                } else {
                    let cur_prior = full_prior_from_param(e_prior, *bl_prior_rate, trait_prior(tm), history, mode2.as_ref());
                    if is_exch { tm.sampled.exch = new_vec; } else { tm.sampled.freq = new_vec; }
                    let new_prior = full_prior_from_param(e_prior, *bl_prior_rate, trait_prior(tm), history, mode2.as_ref());
                    let new_ll = engine_likelihood(history, &sub_owner.sub_factor(q, pi, sub_snap.mix), &indel_factor, obs_table, Some(tm));
                    let log_accept = op_log_hr + (new_ll - *cur_ll) + (new_prior - cur_prior);
                    let accepted = kernel_accept(rng.random().dln(), log_accept, &history, &caps);
                    if accepted {
                        *cur_ll = new_ll;
                    } else if is_exch {
                        tm.sampled.exch = old;
                    } else {
                        tm.sampled.freq = old;
                    }
                    (axis, log_accept, accepted)
                }
            }
            106 => {
                // trait.rateSlide — multiplicative log-RW on the trait clock rate: z=σ·N(0,1); rate'=rate·exp(z);
                // op logHR = z.  rng: sample_normal(2) → accept(1).  σ adapted at iter 99 (step(), exp(acc−0.44)).
                let ga = gtr.as_ref().map(|gm| (gm.sampled.exch.as_slice(), gm.sampled.freq.as_slice(), gm.prior.a_rho, gm.prior.b_rho, gm.prior.a_pi));
                let e_prior = engine_prior(history, *lambda, *mu, *r, None, indel_h, sub_snap, ga, gy94_args) + owner_prior;
                let tm = trait_model.as_mut().unwrap();
                let z = tm.adapt.rate_sigma * sample_normal(rng);
                let old = tm.sampled.rate;
                let cur_prior = full_prior_from_param(e_prior, *bl_prior_rate, trait_prior(tm), history, mode2.as_ref());
                tm.sampled.rate = old * z.dexp();
                let new_prior = full_prior_from_param(e_prior, *bl_prior_rate, trait_prior(tm), history, mode2.as_ref());
                let new_ll = engine_likelihood(history, &sub_owner.sub_factor(q, pi, sub_snap.mix), &indel_factor, obs_table, Some(tm));
                let log_accept = z + (new_ll - *cur_ll) + (new_prior - cur_prior);
                let accepted = kernel_accept(rng.random().dln(), log_accept, &history, &caps);
                if accepted {
                    *cur_ll = new_ll;
                } else {
                    tm.sampled.rate = old;
                }
                (106, log_accept, accepted)
            }
            107 => {
                // trait.indicatorFlip — BSSVS single-bit flip: i=min(len−1,floor(rng·len)); toggle; logHR=0.
                // The flip changes Q (⇒ trait-LL) AND the bssvsLogPrior (⇒ −∞ if it disconnects the graph ⇒ clean
                // reject).  rng: index(1) → accept(1).  No adaptation (stateless move).
                let ga = gtr.as_ref().map(|gm| (gm.sampled.exch.as_slice(), gm.sampled.freq.as_slice(), gm.prior.a_rho, gm.prior.b_rho, gm.prior.a_pi));
                let e_prior = engine_prior(history, *lambda, *mu, *r, None, indel_h, sub_snap, ga, gy94_args) + owner_prior;
                let tm = trait_model.as_mut().unwrap();
                let len = tm.sampled.indicators.as_ref().map_or(0, |v| v.len());
                let i = ((rng.random() * len as f64).floor() as usize).min(len - 1);
                let old_bit = tm.sampled.indicators.as_ref().unwrap()[i];
                let cur_prior = full_prior_from_param(e_prior, *bl_prior_rate, trait_prior(tm), history, mode2.as_ref());
                tm.sampled.indicators.as_mut().unwrap()[i] = if old_bit > 0 { 0 } else { 1 };
                let new_prior = full_prior_from_param(e_prior, *bl_prior_rate, trait_prior(tm), history, mode2.as_ref());
                let new_ll = engine_likelihood(history, &sub_owner.sub_factor(q, pi, sub_snap.mix), &indel_factor, obs_table, Some(tm));
                let log_accept = (new_ll - *cur_ll) + (new_prior - cur_prior); // op logHR 0 (symmetric)
                let accepted = kernel_accept(rng.random().dln(), log_accept, &history, &caps);
                if accepted {
                    *cur_ll = new_ll;
                } else {
                    tm.sampled.indicators.as_mut().unwrap()[i] = old_bit;
                }
                (107, log_accept, accepted)
            }
            108 => {
                if let Some(so) = summed_out.as_mut() {
                    // CO-3 summed-out-MSA resampleAncestral (`withAncestralSeqs`, kind:'mh'): an MH INDEPENDENCE
                    // sampler (NOT the §A7 Gibbs below).  logQold (rng-FREE) FIRST → draw new anc (the rng, the
                    // SAME `sample_ancestral_sequences` order as the construction seed) → logQnew → the op logHR
                    // = logQold − logQnew.  The history is UNCHANGED (only the anc slot), so the tree/bl/param
                    // prior is unchanged ⇒ cancels; the summed-out logProb ≡ 0 ⇒ no param prior.  So the accept
                    // = (logQold−logQnew) + (temper(ell_new) − temper(ell_old=*cur_ll)) + accept draw.
                    let log_q_old = log_ancestral_sequences_prob(history, &so.sampled.anc, q, pi, obs_table);
                    let new_anc = sample_ancestral_sequences(history, q, pi, obs_table, rng);
                    let log_q_new = log_ancestral_sequences_prob(history, &new_anc, q, pi, obs_table);
                    let new_ll = summed_out_ell(history, so, &new_anc, q, pi, *lambda, *mu, *r);
                    let log_accept = (log_q_old - log_q_new) + (new_ll - *cur_ll);
                    let accepted = rng.random().dln() < log_accept; // history unchanged ⇒ no length-cap flip
                    if accepted {
                        so.sampled.anc = new_anc;
                        *cur_ll = new_ll;
                    }
                    return (108, log_accept, accepted);
                }
                // §A7 resampleAncestral (`ancestralSequencesTerm`, kind:'gibbs'): a FULL fresh ancestral
                // draw.  The sampled residues are a by-product — the term's logProb=0 AND they do NOT feed
                // the likelihood — and the op returns the SAME history (only the ancestral slot changes),
                // so Δll=0 ∧ Δprior=0 ⇒ logHR=0, always-accept (TS `resampleAncestral` returns logHR 0 for
                // the Gibbs op).  Consumes rng in the exact TS `sampleAncestralSequences` order (root draw →
                // stack-LIFO pre-order) via `draw_cat_log_ancestral`.  Uses the CURRENT `q`/`pi` (TS
                // `liveParams.sub` — for a fixed-model chain this is the base model).
                let anc = sample_ancestral_sequences(history, q, pi, obs_table, rng);
                *ancestral_resident = Some(anc);
                (108, 0.0, true)
            }
            109 => {
                // §A1 reassignColumns Gibbs sweep (TS `ReassignColumnsOperator`, kind:'gibbs'): resample
                // each swept column's cap-2 block from the exact f_β conditional via `tkfdp_reassign_sweep`
                // (⊥/pair weights + `draw_categorical_log`).  MUTATES the partition; ALWAYS-ACCEPT (gibbs);
                // the runner reports Δll+Δprior (pSmarg is partition-invariant ⇒ fSub cancels, only
                // fCoupExcess + the crp prior move).  rng: the subsample filter (ZERO draws at subsample>=1)
                // then one `draw_categorical_log` per swept column.  Mirrors the CAT reassignGibbs arm (78).
                let rs = tkfdp.as_mut().unwrap();
                let ga = gtr.as_ref().map(|gm| (gm.sampled.exch.as_slice(), gm.sampled.freq.as_slice(), gm.prior.a_rho, gm.prior.b_rho, gm.prior.a_pi));
                let e_prior = engine_prior(history, *lambda, *mu, *r, None, indel_h, sub_snap, ga, gy94_args);
                let cur_prior = full_prior_from_param(e_prior + rs.owner_log_prior(history), *bl_prior_rate, trait_c, history, mode2.as_ref());
                tkfdp_reassign_sweep(history, &rs.cmix, &mut rs.sampled.partition, &rs.sampled.potts_slot, rs.sampled.alpha_z, rs.cfg.leaf_names.as_ref(), rs.cfg.subsample_fraction, rng);
                let new_prior = full_prior_from_param(e_prior + rs.owner_log_prior(history), *bl_prior_rate, trait_c, history, mode2.as_ref());
                let new_ll = engine_likelihood(history, &SubFactor::TkfDp(&*rs), &indel_factor, obs_table, trait_model.as_ref());
                let log_accept = (new_ll - *cur_ll) + (new_prior - cur_prior);
                *cur_ll = new_ll; // gibbs ⇒ deterministic accept
                (109, log_accept, true)
            }
            110 => {
                // §A1 pottsSlide (TS `PottsSlideOperator`): RW-Metropolis slide of ONE packed Potts-H slot
                // entry (upper-tri incl diagonal; the (b,a) reflection is implicit in the slot).  idx =
                // min(len−1, floor(rng·len)); `H_slot[idx] += σ·N(0,1)`; op logHR 0 (SYMMETRIC).  rng order:
                // idx(1) → sample_normal(2) → accept(1).  The slide changes potts_slot ⇒ BOTH the cap-2
                // sub-logL (SubFactor::TkfDp) AND the owner prior (the Potts-H iid-normal term) move; both
                // are re-scored into the accept (the CAT-owner-move pattern — e_prior is the NON-owner prior,
                // constant across the slide).  σ adapts at the hundred-boundary in step() (exp(acc−0.44),
                // clamp [1e-3,10]); the window accumulates there.
                let rs = tkfdp.as_mut().unwrap();
                let ga = gtr.as_ref().map(|gm| (gm.sampled.exch.as_slice(), gm.sampled.freq.as_slice(), gm.prior.a_rho, gm.prior.b_rho, gm.prior.a_pi));
                let e_prior = engine_prior(history, *lambda, *mu, *r, None, indel_h, sub_snap, ga, gy94_args);
                let cur_prior = full_prior_from_param(e_prior + rs.owner_log_prior(history), *bl_prior_rate, trait_c, history, mode2.as_ref());
                let len = rs.sampled.potts_slot.len();
                let idx = ((rng.random() * len as f64).floor() as usize).min(len - 1);
                let old = rs.sampled.potts_slot[idx];
                let z = rs.adapt.potts_sigma * sample_normal(rng);
                rs.sampled.potts_slot[idx] = old + z;
                let new_prior = full_prior_from_param(e_prior + rs.owner_log_prior(history), *bl_prior_rate, trait_c, history, mode2.as_ref());
                let new_ll = engine_likelihood(history, &SubFactor::TkfDp(&*rs), &indel_factor, obs_table, trait_model.as_ref());
                let log_accept = (new_ll - *cur_ll) + (new_prior - cur_prior); // op logHR 0 (symmetric)
                let accepted = kernel_accept(rng.random().dln(), log_accept, &history, &caps);
                if accepted {
                    *cur_ll = new_ll;
                } else {
                    rs.sampled.potts_slot[idx] = old;
                }
                (110, log_accept, accepted)
            }
            111 => {
                // §A1 alphaZSlice (TS `AlphaZSliceOperator`, kind:'gibbs'): slice-sample t=ln(α_z) against the
                // Ewens crp density + Gamma(shape,rate) prior + the log-α Jacobian; set α_z=exp(t).  α_z is
                // PRIOR-ONLY (not in the cap-2 sub-logL) ⇒ Δll=0 (like CAT alphaZ, code 79); the runner
                // reports Δprior.  ALWAYS-ACCEPT (gibbs; slice_sample needs no accept draw).  block sizes are
                // msa-first-encounter (== tkfdp_log_prior's order ⇒ same crp float-sum).  The owner prior's
                // Gamma term is active only when alphaz_weight>0 (L14; the gate sets it).  Mirrors CAT 79.
                let rs = tkfdp.as_mut().unwrap();
                let ga = gtr.as_ref().map(|gm| (gm.sampled.exch.as_slice(), gm.sampled.freq.as_slice(), gm.prior.a_rho, gm.prior.b_rho, gm.prior.a_pi));
                let e_prior = engine_prior(history, *lambda, *mu, *r, None, indel_h, sub_snap, ga, gy94_args);
                let cur_prior = full_prior_from_param(e_prior + rs.owner_log_prior(history), *bl_prior_rate, trait_c, history, mode2.as_ref());
                let block_sizes = tkfdp_block_sizes(history, &rs.sampled.partition, rs.cfg.leaf_names.as_ref());
                let shape = rs.prior.alphaz_shape;
                let rate = rs.prior.alphaz_rate;
                let width = rs.cfg.alphaz_slice_width;
                let g = |t: f64| -> f64 { let al = t.dexp(); crp_log_density(&block_sizes, al) + (shape - 1.0) * t - rate * al + t };
                let t0 = rs.sampled.alpha_z.dln();
                let t_new = slice_sample(&g, t0, width, 50, rng);
                rs.sampled.alpha_z = t_new.dexp();
                let new_prior = full_prior_from_param(e_prior + rs.owner_log_prior(history), *bl_prior_rate, trait_c, history, mode2.as_ref());
                let log_accept = new_prior - cur_prior; // Δll = 0 (α_z is prior-only); op logHR 0
                (111, log_accept, true) // gibbs ⇒ deterministic accept
            }
            _ => unreachable!("term-op axis must be 2/3/4 (indel), 12/13 (+I/+Γ), 14/15 (GTR exch/freq), 16/17 (GY94 ω/κ), 18-24 (Mode-2 dated coalescent/UCLN), 25 (Yule λ), 27/28 (growth-exp Ne0/g), 29/30 (growth-logistic N0/K), 31/32 (crBD/FBD d/ε), 33 (FBD ψ), 34 (tip-date), 35/36/37 (BDSKY R_e/δ/s), 38/39/40/41 (BDSIR R0/δ/s/N), 42/43/44/45 (PhyDyn R0/γ/origin/N), 46/47/48 (EpiInf R_e/δ/s), 49-53 (BDMM Re/δ/s/mig/originFreq), 56 (FBD SA toggle), 57/58 (MASCO Ne/mig slide), 88 (MixDom resampleOrdering), 99-103 (SEIR R0/γ/origin/mig/N slide), 104/105/106/107 (trait-CTMC exch/freq/rate/indicator), or 109/110/111 (TKF-DP reassign/pottsSlide/alphaZSlice)"),
        }
    }

    /// The resident branch lengths, sorted by branch key: `(lo, hi, length)`.
    pub fn branch_lengths_sorted(&self) -> Vec<(Node, Node, f64)> {
        let mut fbl: Vec<(Node, Node, f64)> = self
            .history
            .branch_length
            .iter()
            .map(|(&bk, &l)| {
                let (a, b) = parse_branch(bk);
                (a, b, l)
            })
            .collect();
        fbl.sort_unstable_by_key(|&(a, b, _)| (a, b));
        fbl
    }

    /// The current resident TKF92 indel params `[λ, μ, r]` (mutated by the indel-rate slides).
    pub fn current_indel_rates(&self) -> [f64; 3] {
        [self.lambda, self.mu, self.r]
    }
}

#[cfg(test)]
mod factor_source_guards {
    //! ★ 2026-10-28 owner-composition sweep — the SOURCE-LEVEL guard against the sweep's
    //! highest-severity defect class: a move site RE-SPELLING one of `engine_likelihood`'s factor
    //! arguments by hand instead of reading the resident one.
    //!
    //! Six adjacent term-op arms (pInvSlide / alphaSlide / exchBlockGibbs / freqBlockGibbs / gy94 ω /
    //! gy94 κ) wrote `&IndelFactor::Rates { lambda: *lambda, .. }` where the resident factor was
    //! `ConstantZero` (`--electric-monk`) or `Override` (`--mixfrag`), so `new_ll − cur_ll` carried a
    //! spurious non-cancelling constant — a WRONG STATIONARY LAW, written back into `cur_ll` on accept.
    //! The arm IMMEDIATELY BEFORE them did it correctly, so this was per-call-site drift, not a
    //! misunderstanding of the model.  Rust cannot make that literal unconstructible at a move site
    //! without a private-constructor newtype over an enum used legitimately elsewhere, so the mechanism
    //! is pinned HERE instead: every `engine_likelihood` call in the dispatcher must take its indel
    //! factor from the resident `indel_factor` (or the rebuilt-from-it `new_indel`) and its trait factor
    //! from the resident `trait_model`.
    //!
    //! A SOURCE-TEXT test on purpose: it is the only form that catches a NEW arm written the old way,
    //! which is exactly how the six drifted in.
    //!
    //! ⛔ 2026-12-15 — CORRECTED.  This previously claimed the guard scans "BOTH producers", closing
    //! that a guard covering one of two "is a guard a new arm can be written around".  ✔ MEASURED: there
    //! were FOUR producers and it scanned two.  `topology/moves.rs` carried EIGHT production
    //! `*cur_ll = engine_likelihood(...)` accept-path refreshes — the reattach / SPR / NNI / slideNode /
    //! BMTR / sliceBranch movers, i.e. exactly the `#86` wrong-factor class this guard exists for — plus
    //! one `new_ll` site in `timetree/densities.rs`.  ⚠ None of the nine was WRONG; the COMPLETENESS
    //! CLAIM was, and a confident claim of completeness is what stops anyone re-measuring.  All four are
    //! scanned now, each with its own floor so none can go dark alone.
    //!
    //! ★ The original observation stands and is why the widening was owed: as first
    //! written it scanned `state.rs` only, yet the SAME class had also bitten `align/moves.rs` (the
    //! trailing-`None` trait argument in the cat + branch-site realign folds), so the file that
    //! actually drifted was outside the guard.  A guard that covers one of two producers is a guard
    //! a new arm can be written around.  The four remaining literal `None` trait arguments in
    //! `align/moves.rs` are SOUND and are opted out BY ENCLOSING FUNCTION NAME in
    //! `TRAIT_NONE_ALLOWED_FNS` below (an allow-list, not a pattern: a NEW arm written the old way is
    //! in a NEW function and therefore still fails).

    /// A scanned source file, as `(label, text)`.  `state.rs` is truncated at this guard module so the
    /// module's own prose/code is not scanned; `align/moves.rs` has no such module and is scanned whole.
    fn scanned_sources() -> Vec<(&'static str, &'static str)> {
        const STATE: &str = include_str!("state.rs");
        const MOVES: &str = include_str!("align/moves.rs");
        const TOPO: &str = include_str!("topology/moves.rs");
        const DATED: &str = include_str!("timetree/densities.rs");
        let marker = "mod factor_source_guards {";
        let state = &STATE[..STATE.find(marker).expect("the guard module marks the end of the scanned region")];
        vec![
            ("state.rs", state),
            ("align/moves.rs", MOVES),
            ("topology/moves.rs", TOPO),
            ("timetree/densities.rs", DATED),
        ]
    }

    /// Enclosing functions permitted to pass a literal `None` TRAIT argument.  Both are the DECOUPLED
    /// BASE evaluation inside an owner realign fold, whose owner carries its OWN target
    /// (`mixdom_forward_logz_ordered` / `summed_out_ell`) with no additive trait term — so
    /// `OwnerCaps::composes_with_trait = false` REFUSES `--trait-ctmc` for that owner by name and there
    /// is no reachable configuration in which a trait factor belongs at these sites.  Contrast the cat /
    /// branch-site folds, whose owners DO compose with trait and which were the actual drift.
    const TRAIT_NONE_ALLOWED_FNS: &[&str] = &["mixdom_realign_fold", "summed_out_realign_fold"];

    /// One `engine_likelihood(...)` call site: `(file, line, argument text, enclosing fn name)`.
    struct Call {
        file: &'static str,
        line: usize,
        text: String,
        in_fn: String,
    }

    impl Call {
        fn site(&self) -> String {
            format!("{}:{} (fn {}): {}", self.file, self.line, self.in_fn, self.text.trim())
        }
    }

    /// Every `engine_likelihood(...)` call in every scanned source: the call line plus, when the call is
    /// wrapped, the following lines up to its closing `);`, tagged with its enclosing function.
    fn engine_likelihood_calls() -> Vec<Call> {
        let mut out = Vec::new();
        for (file, src) in scanned_sources() {
            let lines: Vec<&str> = src.lines().collect();
            let mut in_fn = String::from("<file scope>");
            for (i, line) in lines.iter().enumerate() {
                // Track the enclosing function.  Free items declare at column 0; `impl` METHODS are
                // indented, so trim first (missing that reported `EngineState::new`'s construction site
                // under the name of an unrelated nested helper).
                let t = line.trim_start();
                if let Some(rest) = t
                    .strip_prefix("pub(crate) fn ")
                    .or_else(|| t.strip_prefix("pub fn "))
                    .or_else(|| t.strip_prefix("fn "))
                {
                    in_fn = rest.split(|c: char| !(c.is_alphanumeric() || c == '_')).next().unwrap_or("").to_string();
                }
                if !line.contains("engine_likelihood(") {
                    continue;
                }
                let mut text = line.to_string();
                if !line.contains(");") {
                    for extra in lines.iter().skip(i + 1).take(8) {
                        text.push(' ');
                        text.push_str(extra.trim());
                        if extra.contains(");") {
                            break;
                        }
                    }
                }
                out.push(Call { file, line: i + 1, text, in_fn: in_fn.clone() });
            }
        }
        out
    }

    #[test]
    fn engine_likelihood_calls_are_found() {
        // A tripwire on the scanner itself: if either producer is restructured so no call matches, the
        // guards below would pass VACUOUSLY for that file.  Per-file, so neither can go dark alone.
        for (file, min) in [
            ("state.rs", 20usize),
            ("align/moves.rs", 8usize),
            ("topology/moves.rs", 8usize),
            ("timetree/densities.rs", 1usize),
        ] {
            let n = engine_likelihood_calls().iter().filter(|c| c.file == file).count();
            assert!(n >= min, "the engine_likelihood scanner found only {n} calls in {file} (expected >= {min})");
        }
        // And the enclosing-fn tracker must actually resolve names, or the allow-list silently matches
        // nothing and every `None` site would be reported (or, if inverted, permitted).
        assert!(
            engine_likelihood_calls().iter().any(|c| c.in_fn == "mixdom_realign_fold"),
            "the enclosing-fn tracker failed to resolve a known call site"
        );
    }

    /// Every `engine_likelihood(` call reads its INDEL factor from the resident value.
    #[test]
    fn engine_likelihood_sites_read_the_resident_indel_factor() {
        let bad: Vec<String> = engine_likelihood_calls()
            .iter()
            // Permitted spellings of the indel argument.  `init_indel` is `EngineState::new`'s own
            // resident-derived local — the construction site the accessor was extracted from; in
            // `align/moves.rs` it is the `indel_factor` parameter threaded down from `run_move`.
            .filter(|c| {
                !(c.text.contains("&indel_factor")
                    || c.text.contains("indel_factor,")
                    || c.text.contains("&new_indel")
                    || c.text.contains("&self.indel_factor()")
                    || c.text.contains("&init_indel"))
            })
            .map(Call::site)
            .collect();
        assert!(
            bad.is_empty(),
            "an engine_likelihood call re-spells the indel factor instead of reading the resident one \
             (use EngineState::indel_factor() / the run_move `indel_factor` local):\n{}",
            bad.join("\n")
        );
    }

    /// Every `engine_likelihood(` call reads its TRAIT factor from the resident value — a literal `None`
    /// there silently DROPS the §A5 additive likelihood factor from that score.
    #[test]
    fn engine_likelihood_sites_read_the_resident_trait_factor() {
        let bad: Vec<String> = engine_likelihood_calls()
            .iter()
            .filter(|c| {
                !(c.text.contains("trait_model.as_ref()")
                    || c.text.contains("Some(tm)")
                    || c.text.contains("trait_ref")
                    || TRAIT_NONE_ALLOWED_FNS.contains(&c.in_fn.as_str()))
            })
            .map(Call::site)
            .collect();
        assert!(
            bad.is_empty(),
            "an engine_likelihood call passes a literal trait factor instead of the resident one \
             (thread `ctx.trait_ref` / the `trait_ref` parameter; if the site is genuinely trait-free \
             because its owner REFUSES --trait-ctmc by name, add its fn to TRAIT_NONE_ALLOWED_FNS with \
             that reason):\n{}",
            bad.join("\n")
        );
    }

    /// `engine_likelihood(<history>, &<name>, …)` ⇒ `Some("<name>")` when the factor argument is a BARE
    /// local reference (not an inline literal, not a method call).
    fn factor_arg_local(text: &str) -> Option<String> {
        let after = text.split_once("engine_likelihood(")?.1;
        let arg = after.split(',').nth(1)?.trim().strip_prefix('&')?;
        let name: String = arg.chars().take_while(|c| c.is_alphanumeric() || *c == '_').collect();
        // A bare local is the WHOLE argument — `&sf` not `&SubFactor::Folded { .. }` or `&x.y()`.
        if !name.is_empty() && arg.len() == name.len() && !name.starts_with(char::is_uppercase) {
            Some(name)
        } else {
            None
        }
    }

    /// Is `let <name> = …` in a scanned source built by a `sub_factor(…)` dispatch?
    fn binding_comes_from_a_dispatch(name: &str) -> bool {
        scanned_sources().iter().any(|(_, src)| {
            src.find(&format!("let {name} = ")).is_some_and(|i| {
                // The binding's own expression: up to its terminating `;`.
                src[i..].split_once(';').is_some_and(|(expr, _)| expr.contains("sub_factor("))
            })
        })
    }

    /// Enclosing functions permitted to pass the RESIDENT-spelling `SubFactor::Folded { q, pi, mix }`
    /// (bound as `base_fac`) to `engine_likelihood`.  All four are the DECOUPLED BASE inside an owner
    /// realign fold: TS strips the owner's substitution override for the realign, scores the proposal
    /// against the base TKF fold, and the fold then adds the owner's own delta — and the structure is
    /// NON-telescoped on purpose (reproducing `buildAlignProposal`'s two equal base evals so they cancel
    /// at the ULP; the telescoped form left a multi-branch ~1e-14 canary).  Routing these through the
    /// owner dispatch would score the OWNER factor and break the live §A2-CAT / §A0-MixDom gates.
    /// This is the `align/moves.rs` half of CLAUDE.md's "5 of 28 `SubFactor::Folded` literals must stay
    /// folded"; the fifth was `recompute_cur_ll_folded`, since collapsed into `recompute_cur_ll`.
    const RESIDENT_FOLDED_ALLOWED_FNS: &[&str] =
        &["mixdom_realign_fold", "summed_out_realign_fold", "cat_realign_fold", "branch_site_realign_fold"];

    /// Every `engine_likelihood(` call's SUBSTITUTION factor is either an owner DISPATCH, a factor built
    /// from a PROPOSED parameter, or an allow-listed decoupled base — never a hand-written re-spelling of
    /// the RESIDENT folded generator.
    ///
    /// ★ PLAN CORRECTION (2026-10-29).  The brief asked for the `sub_owner` half of "a move site must be
    /// structurally unable to re-spell its likelihood factors" to be finished the way the indel half was:
    /// make every site read the factor from the ctx.  **That is not achievable and would be WRONG.**
    /// Unlike the indel and trait arguments — where there is exactly ONE correct value per move, the
    /// resident one — the substitution argument has a LEGITIMATE per-site variation: a term-op arm scores
    /// the PROPOSED parameter.  Of the 32 call sites, 28 are deliberately not the resident factor:
    ///   * 10 `SubFactor::Folded` literals in `state.rs` name a PROPOSED value (`new_sub.mix` for the
    ///     +I/+Γ slides, `q_prime` / `pi_new` / `pi_prime` for the GTR block-Gibbs and GY94 ω/κ slides).
    ///     `sub_owner.sub_factor(q, pi, mix)` returns the RESIDENT generator and cannot express these.
    ///   * 18 owner-specific literals (`SubFactor::Cat` / `CMixture` / `Partition` / `SiteOmega` /
    ///     `SiteNu` / `BranchOmega` / `BranchSiteOmega` / `MutSelSites` / `TkfDp`) sit in that owner's OWN
    ///     term-op arm and score the PATCHED owner state the arm is proposing.
    /// So the invariant that IS both true and load-bearing is the narrower one this test pins: the
    /// RESIDENT spelling must not be hand-written, because that is the #86 wrong-factor class (an arm
    /// scoring the base generator while an owner is resident).  Cluster A removed those; this keeps them
    /// out.  The three remaining ACTIVE-target sites in `align/moves.rs` now go through
    /// `MoveCtx::target_likelihood`, which supplies all four arguments at once.
    #[test]
    fn engine_likelihood_sites_do_not_hardcode_the_resident_sub_factor() {
        let bad: Vec<String> = engine_likelihood_calls()
            .iter()
            .filter(|c| {
                // An owner dispatch, or the ctx bundle — always fine.
                if c.text.contains("sub_factor(") {
                    return false;
                }
                // …or a bare local bound FROM a dispatch (`let sf = SubOwnerRef{..}.sub_factor(..)`, the
                // `EngineState::new` construction site).  Resolved one level rather than allow-listed by
                // name, so renaming the local cannot silently exempt a NEW hand-written factor.
                if let Some(name) = factor_arg_local(&c.text) {
                    if binding_comes_from_a_dispatch(&name) {
                        return false;
                    }
                }
                // A factor built from a PROPOSED parameter, or an owner-specific factor in that owner's
                // own arm — fine (see the doc comment).
                if ["new_sub.mix", "q_prime", "pi_new", "pi_prime"].iter().any(|p| c.text.contains(p)) {
                    return false;
                }
                if c.text.contains("SubFactor::") && !c.text.contains("SubFactor::Folded") {
                    return false;
                }
                // What is left is the RESIDENT folded spelling (`base_fac` / an inline
                // `SubFactor::Folded { q, pi, mix: sub.mix }`): allowed only in the named folds.
                !RESIDENT_FOLDED_ALLOWED_FNS.contains(&c.in_fn.as_str())
            })
            .map(Call::site)
            .collect();
        assert!(
            bad.is_empty(),
            "an engine_likelihood call hand-writes the RESIDENT substitution factor instead of dispatching \
             through `MoveCtx::target_likelihood()` / `SubOwnerRef::sub_factor()` — with an owner resident \
             this scores the BASE generator and corrupts `cur_ll` (the #86 class).  If the site genuinely \
             needs the DECOUPLED BASE, add its fn to RESIDENT_FOLDED_ALLOWED_FNS with that reason:\n{}",
            bad.join("\n")
        );
    }

    // ⛔ REMOVED (2026-10-30): `target_likelihood_is_always_inlined`.
    //
    // That test pinned `MoveCtx::target_likelihood` to `#[inline(always)]` on the stated ground that a
    // plain `#[inline]` was NOT byte-neutral (`--sample-cmixture` and `--branch-omega` shifting, the
    // latter ~2 nats from trace iteration 3).  **The claim was refuted** by a 23-config Audit sweep:
    // 0 of 23 differ between the two attributes, at this HEAD and at `6d773ad8` where the claim
    // originated — and `#[inline]` vs `#[inline(never)]` compile to the BYTE-IDENTICAL binary, so the
    // discriminator the bisection relied on carries no information.  See the retraction on
    // `MoveCtx::target_likelihood` in `align/moves.rs` for the full measurement and controls.
    //
    // The test is DELETED rather than relaxed because it ENFORCED a falsehood: it would have blocked a
    // legitimate future change to that attribute while asserting a bit-identity property that does not
    // exist.  A test pinning a false rationale is worse than no test.  The attribute itself is kept on
    // perf grounds (three hot move sites); byte-neutrality is the backstop's job, not a source scan's.

    /// The resident indel factor is assembled from the `IndelFactor::Rates { lambda: *lambda, .. }`
    /// literal in exactly ONE place (the `run_move` local); every consumer reads that local.
    /// ★★ **W6.A-2 — every TERM-OP arm that can run under an owner with its OWN target must dispatch on
    /// that owner, not score the folded base.**
    ///
    /// ⛔ This is the INDEL-factor guard's class, ONE LEVEL UP, and it is here because the existing guard
    /// did not catch it: that one pins which INDEL factor a call reads, and said nothing about which
    /// TARGET the arm differences against.  Under `--summed-out-msa` the chain's `cur_ll` IS
    /// `summed_out_ell`, so a `new_ll` taken from `engine_likelihood` makes `new_ll - cur_ll` a difference
    /// of two DIFFERENT functions — the #86/#90D wrong-factor class.  ✔ MEASURED: it froze the chain (every
    /// GTR move rejected) where the reference moves, which is how it stayed invisible — a frozen chain
    /// still exits 0 and still writes a plausible history.
    ///
    /// ★ Scoped to the GTR arms BY NAME rather than "every arm", because that is the honest scope today:
    /// the other substitution term-ops (+Γ/+I, the codon owners) are REFUSED under summed-out, so they
    /// have no reachable configuration in which the dispatch matters.  ⚠ The day one of those refusals
    /// lifts (they are W6.B PORT rows), its arm needs the same dispatch — and the refusal-lift is exactly
    /// when someone will be editing that arm.
    ///
    /// A SOURCE-TEXT test on purpose, for the same reason its sibling is: it is the only form that catches
    /// a NEW arm written the old way, which is how this one drifted in.
    #[test]
    fn the_gtr_arms_score_against_the_resident_owner_target() {
        const STATE: &str = include_str!("state.rs");
        let marker = "mod factor_source_guards {";
        let src = &STATE[..STATE.find(marker).expect("guard module marks the scanned region")];
        // Both GTR block-Gibbs arms build a proposed generator named `q_prime`; each must consult the
        // summed-out resident before falling back to the folded base.
        let dispatches = src.matches("if let Some(so) = summed_out.as_ref() {").count();
        assert!(
            dispatches >= 2,
            "expected both GTR block-Gibbs arms (exch + freq) to dispatch on the summed-out resident for \
             their target, found {dispatches} dispatch site(s). An arm that scores `new_ll` with \
             `engine_likelihood` while `cur_ll` is `summed_out_ell` differences TWO DIFFERENT TARGETS."
        );
        // And the dispatch must actually reach the owner's target, not merely branch.
        // ⚠ The needle carries `.sampled.` since the resident split: `anc` is the summed-out
        // term's SAMPLER STATE (an owned auxiliary in the augmented target), so reading it through
        // the `sampled` group is now part of what this guard pins — an arm that reached for a
        // config field instead would no longer match.  ⛔ Do NOT relax this to a bare
        // `summed_out_ell(` count: the proposal site at the resample arm legitimately passes a
        // FRESH `&new_anc`, and counting it would let the resident-reading sites disappear.
        let owner_target = src.matches("summed_out_ell(history, so, &so.sampled.anc,").count();
        assert!(
            owner_target >= 2,
            "the summed-out dispatch must call `summed_out_ell` with the resident, found {owner_target} \
             call(s); branching without changing the scored function is a no-op that reads as a fix."
        );
    }

    /// ★ The §A7 ancestral term-op is pooled FIRST — the reference's registration order.
    ///
    /// ⛔ The pool order IS the `selectMove` order, so this is not stylistic: with the op pooled LAST,
    /// `--summed-out-msa --gtr` mapped the same RNG draw to a different op and diverged from the reference
    /// from trace iteration 1.  `ts/run-analysis.ts:632` pushes `summedOutAncestralTerm` into `priorTerms`
    /// BEFORE the GTR term at `:650`.
    ///
    /// ⚠ Pinned POSITIONALLY (the 108 push must precede the 14/15 pushes in the source) rather than by
    /// running a chain, because the behavioural gate for this lives cross-tier in
    /// `native-cli-summed-out.test.ts` — and a one-element pool is order-free, so no pure-Rust chain test
    /// can see the ordering at all. That blind spot is precisely what let the old position survive with a
    /// comment claiming "the gate runs it as the SOLE term family ⇒ its pool position is exact".
    #[test]
    fn the_ancestral_term_op_is_pooled_before_the_gtr_ops() {
        const STATE: &str = include_str!("state.rs");
        let marker = "mod factor_source_guards {";
        let src = &STATE[..STATE.find(marker).expect("guard module marks the scanned region")];
        let anc = src.find("term_axes.push((108, w_resample_ancestral));")
            .expect("the §A7 ancestral term-op push must exist");
        let exch = src.find("term_axes.push((14, w_exch));").expect("the GTR exch push must exist");
        let freq = src.find("term_axes.push((15, w_freq));").expect("the GTR freq push must exist");
        assert!(
            anc < exch && anc < freq,
            "the §A7 ancestral term-op (108) must be pushed BEFORE the GTR ops (14, 15): the reference \
             registers `summedOutAncestralTerm` before the GTR term (ts/run-analysis.ts:632 vs :650), and \
             the pool order is the selectMove order."
        );
    }

    #[test]
    fn the_indel_factor_literal_survives_only_at_its_construction_site() {
        let n: usize = scanned_sources()
            .iter()
            .map(|(_, src)| src.matches("IndelFactor::Rates { lambda: *lambda").count())
            .sum();
        assert_eq!(n, 1, "the `run_move` resident `indel_factor` must be assembled exactly once");
    }
}
