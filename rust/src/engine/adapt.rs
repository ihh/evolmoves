//! Move-weight adaptation + the X5 extended-move config.
//!
//! Split out of the former monolithic `engine.rs` (pure code motion).

#[allow(unused_imports)]
use crate::engine::*;

/// §X4a port of `ts/mcmc-runner.ts reweightMovesByESJD` (L1094-1145), operating on a class's `members`
/// (indices into the parallel `raw`/`esjd`/`prop` arrays).  Renormalises the within-class RAW weights `m_i`
/// back to the class's FIXED `active_total` (so `C_class` — hence the user's cross-class balance — is
/// untouched).  Constants `floor_frac=0.1, clamp_lo=0.7, clamp_hi=1.4`; the det-math `exp`/`ln` match TS
/// `Util.exp`/`Util.log`.  Returns `true` iff it retuned (⇒ `mwAdaptCount` increments) — INCLUDING the
/// single-member class (which trivially renorms to its own total but STILL returns true).  All sums iterate
/// `members` in FIXED order (a bit-identity canary).  Verbatim float formula: do NOT shortcut single-member.
pub(crate) fn reweight_moves_by_esjd_members(members: &[usize], raw: &mut [f64], esjd: &[f64], prop: &[f64], active_total: f64, gain: f64) -> bool {
    const FLOOR_FRAC: f64 = 0.1;
    const CLAMP_LO: f64 = 0.7;
    const CLAMP_HI: f64 = 1.4;
    if members.is_empty() || !(active_total > 0.0) {
        return false;
    }
    let mut total_esjd = 0.0f64;
    for &m in members {
        total_esjd += esjd[m];
    }
    if !(total_esjd > 0.0) {
        return false;
    }
    // Mean ESJD per member actually proposed this window; `None` ⇒ not proposed ⇒ keep weight.
    let mut means: Vec<Option<f64>> = vec![None; members.len()];
    let mut mean_sum = 0.0f64;
    let mut mean_count = 0usize;
    for (k, &m) in members.iter().enumerate() {
        let p = prop[m];
        if p > 0.0 {
            let mean = esjd[m] / p;
            means[k] = Some(mean);
            mean_sum += mean;
            mean_count += 1;
        }
    }
    let mean_of_means = if mean_count > 0 { mean_sum / mean_count as f64 } else { 0.0 };
    if !(mean_of_means > 0.0) {
        return false;
    }
    for (k, &m) in members.iter().enumerate() {
        let mean = match means[k] {
            Some(v) => v,
            None => continue,
        };
        let ratio = mean / mean_of_means;
        let mut factor = (gain * ratio.max(1e-12).dln()).dexp(); // Util.exp(gain·Util.log(max(ratio,1e-12)))
        factor = CLAMP_HI.min(CLAMP_LO.max(factor));
        raw[m] *= factor;
    }
    // Ergodicity floor that survives renormalisation (ts/mcmc-runner.ts:1137-1143).
    let floor = FLOOR_FRAC * active_total / members.len() as f64;
    let reserve = active_total - members.len() as f64 * floor;
    let mut adj_sum = 0.0f64;
    for &m in members {
        adj_sum += raw[m];
    }
    for &m in members {
        let share = if adj_sum > 0.0 { raw[m] / adj_sum } else { 1.0 / members.len() as f64 };
        raw[m] = floor + reserve * share;
    }
    true
}

/// §X4a (`--adapt-weights`, `objective:'esjd'`): the diminishing-adaptation controller over the WITHIN-class
/// move-weight mix (port of the `adaptMoveWeights` machinery in `ts/mcmc-runner.ts`).  `None` on EngineState
/// ⇒ no tracking, no reweight ⇒ byte-identical to the fixed-weight engine.  v1 scope: Mode-1 builtin moves
/// (codes 0/1/5/6/7/8/9/10/11) at `C_class=1` (the CLI default — no `--class-weight-*`), `objective:'esjd'`.
/// The `'mixed'` objective (§X4b: RF/MSA-signature trace diagnostics) + Mode-2 dated-move adaptation +
/// `classWeights≠1` (§X4c) are DEFERRED-BY-NAME.
pub(crate) struct AdaptState {
    pub(crate) objective: u8,                // 0 = esjd (§X4a), 1 = mixed (§X4b)
    pub(crate) interval: usize,
    pub(crate) gain0: f64,
    pub(crate) count: usize,                 // = mwAdaptCount (seedable via count0)
    pub(crate) active: Vec<u8>,              // move codes in mwInitial-filtered order
    pub(crate) raw: Vec<f64>,                // = mwCur (within-class RAW m_i; reweighted to the RAW class_total), parallel to active
    pub(crate) c_class: Vec<f64>,            // §X4c per-move C_class, parallel to active; SELECTION weight = raw[i]·c_class[i]
    pub(crate) esjd: Vec<f64>,               // windowed Σ(Δlog-target)² (= alignment-ESJD), parallel to active
    pub(crate) prop: Vec<f64>,               // windowed proposal counts, parallel to active
    // §X4b (mixed): per-move Σ RF² over ACCEPTED topology proposals (the topology-ESJD), parallel to active;
    // `is_topo[i]` flags whether active[i] is a TOPOLOGY_MOVES member; `hist_window` is the bounded
    // (cap `MW_HIST_WINDOW`=200) ring of recent chain-state SIGNATURES feeding the windowed trace-ESS.
    pub(crate) rf2: Vec<f64>,
    pub(crate) is_topo: Vec<bool>,
    pub(crate) hist_window: VecDeque<HistSig>,
    pub(crate) by_class: Vec<Vec<usize>>,    // member indices into `active`, per class, in class-insertion order
    pub(crate) class_total: Vec<f64>,        // the FIXED raw per-class total, parallel to by_class
    /// move-code → index into `active` (-1 if not active).  ⚠ Sized to admit the HIGHEST tracked
    /// move code, not the count of moves: `batchReattach` is 116 and `tkfdpTopology` is 118, so a
    /// `[_; 96]` (which this was while the table tracked only the nine low-coded moves) indexes out
    /// of bounds the moment either is adapted.
    pub(crate) idx_of: [i32; 128],
}

impl AdaptState {
    /// Accumulate the chosen builtin move's windowed ESJD (`dt = Δ(logL+logPrior)`): `esjd += dt²`,
    /// `prop += 1`.  Untracked codes (term-ops, inactive, out-of-scope) are no-ops — matching TS's
    /// `adaptMoveWeights && sel.kind==='builtin' && mwCur.has(moveType)` gate.
    pub(crate) fn accumulate(&mut self, code: u8, dt: f64) {
        if (code as usize) < self.idx_of.len() {
            let i = self.idx_of[code as usize];
            if i >= 0 {
                let i = i as usize;
                self.esjd[i] += dt * dt;
                self.prop[i] += 1.0;
            }
        }
    }

    /// §X4b: accumulate `rf²` (topology-ESJD) for an ACCEPTED topology move; no-op for untracked codes.
    pub(crate) fn accumulate_rf2(&mut self, code: u8, r2: f64) {
        if (code as usize) < self.idx_of.len() {
            let i = self.idx_of[code as usize];
            if i >= 0 {
                self.rf2[i as usize] += r2;
            }
        }
    }

    /// §X4b: push the current chain-state SIGNATURE onto the bounded (cap `MW_HIST_WINDOW`=200) FIFO ring.
    pub(crate) fn push_sig(&mut self, sig: HistSig) {
        self.hist_window.push_back(sig);
        if self.hist_window.len() > 200 {
            self.hist_window.pop_front();
        }
    }

    /// Is `code` a TOPOLOGY_MOVES member among the active moves?
    pub(crate) fn is_topo_code(&self, code: u8) -> bool {
        if (code as usize) < self.idx_of.len() {
            let i = self.idx_of[code as usize];
            if i >= 0 {
                return self.is_topo[i as usize];
            }
        }
        false
    }

    /// Boundary re-tune (`gain = gain0/(1+0.1·count)`, per-class `reweight_moves_by_esjd_members` against the
    /// caller-supplied `scores` — `esjd` for objective:'esjd', the share-combined `mixedAdaptScores` for
    /// 'mixed').  Returns `Some((code, new SELECTION weight))` for every active move iff ANY class retuned
    /// (⇒ `count++`), else `None`.  objective:'esjd' resets the esjd/prop/rf2 window every interval;
    /// 'mixed' keeps it CUMULATIVE (ts/mcmc-runner.ts:4892-4894).  The reweight runs on RAW `m_i` (to the RAW
    /// `class_total`); the SELECTION weight is then `raw[i]·c_class[i]` — the `·C_class` AFTER the
    /// floor+reserve·share (TS `mwCur[X]·classWeightOf(X)`, mcmc-runner.ts:4862; the L6 op order).  `raw`
    /// itself (reported as `final_move_weights`) stays the RAW `m_i`.
    pub(crate) fn reweight_boundary(&mut self, scores: &[f64]) -> Option<Vec<(u8, f64)>> {
        let gain = self.gain0 / (1.0 + 0.1 * self.count as f64);
        let mut changed = false;
        for ci in 0..self.by_class.len() {
            // Split the borrow: clone the small member-index list so `raw` can be &mut while we read it.
            let members = self.by_class[ci].clone();
            let total = self.class_total[ci];
            let c = reweight_moves_by_esjd_members(&members, &mut self.raw, scores, &self.prop, total, gain);
            changed = changed || c;
        }
        let out = if changed {
            self.count += 1;
            Some((0..self.active.len()).map(|i| (self.active[i], self.raw[i] * self.c_class[i])).collect())
        } else {
            None
        };
        if self.objective == 0 {
            for v in self.esjd.iter_mut() {
                *v = 0.0;
            }
            for v in self.prop.iter_mut() {
                *v = 0.0;
            }
            for v in self.rf2.iter_mut() {
                *v = 0.0;
            }
        }
        out
    }
}

/// §X4a move-code → move-class (0=alignment, 1=topology, 2=branchLength), for the engine's Mode-1 builtin
/// moves — the `classOfMove` taxonomy (`ts/moves/move-registry.ts`).  `None` for out-of-scope codes.
pub(crate) fn adapt_move_class(code: u8) -> Option<u8> {
    // ★ The classes are the REGISTRY'S, read off the reference rather than inferred: TS's
    // `classOfMove` is `moveClassOf(moveRegistry[mt])`, and evaluating it over all nineteen
    // `mwInitial` entries gives exactly the partition below.  ⚠ The two that look like they should
    // follow a sibling and do NOT are worth reading twice: `sliceBranch` is **branchLength**, not
    // alignment (it slices a branch length), and `slideNode`/`slideNodeAlign` are **topology**, not
    // branchLength.  Guessing either would put a move in the wrong per-class denominator, which is a
    // different adapted mix — not an error, just a silently different chain.
    match code {
        // ── alignment ────────────────────────────────────────────────────────────────────────────
        // ⚠ `alignBranchFull` (ABF) / `alignNodeFull` (ANF) are in TS's `mwInitial` and belong here,
        // but they are MEASURED unreachable: `config.moveWeights.alignBranchFull ?? 0` with NO CLI
        // flag on EITHER tier, so `mwActive` always filters them out and they can never enter a
        // class total.  They are named rather than silently omitted so the next reader does not
        // re-derive that.
        7 | 5 | 6 => Some(0),             // alignSubtree, alignBranch, alignNode
        // ── topology ─────────────────────────────────────────────────────────────────────────────
        // ⚠ THE CODES ARE `runner::builtin_move_name`'s, which is the authority — `pruneGraftAlign`
        // is 95, `slideNode` 96, `slideNodeAlign` 97, `sliceBranch` 98.  The `--adapt-weights`
        // untracked-move REFUSAL this replaces listed them as 12/13/14/15, which are not move codes
        // at all; that was inert there (it only tested membership, and neither list held them) and
        // becomes a SILENT NO-OP the moment such a code is tracked, because `accumulate` is keyed on
        // the real code and `set_move_weight` would fall through its `_ => {}`.
        8 | 11 | 10 | 9                   // pruneGraft, nniAlign, nni, reattachMtm
        | 95                              // pruneGraftAlign
        | 96 | 97                         // slideNode, slideNodeAlign  (topology, NOT branchLength)
        | 116                             // batchReattach
        | 118                             // tkfdpTopology
        // ★★ THE DATED MOVERS (54 timeValidSlideMtm / 55 timeValidSlide) — FILED 2026-12-25.  Their
        // weights live on the `mode2_json` wire rather than in the Mode-1 `x5` set, which is why they
        // were excluded; `EngineState::new` now reads them off the parsed `Mode2State` and appends them
        // to the `parse_adapt` array at their own `mwInitial` positions (LAST, Mtm then slide).
        // ✔ The class is the REGISTRY'S, EVALUATED not inferred: `moveClassOf(moveRegistry[m])` over all
        // seventeen reachable `mwInitial` entries returns `topology` for both — the same evaluation that
        // caught `sliceBranch` being branchLength and `slideNode` being topology.
        | 54 | 55 => Some(1),             // timeValidSlideMtm, timeValidSlide
        // ⚠ They were briefly filed here BEFORE the weights array carried them, and
        // `every_adapting_move_is_filed_under_the_class_its_lever_names` REFUSED it — correctly: a move
        // filed in a class the controller never measures is in a per-class denominator it cannot see.
        // The array entry is what makes the filing legitimate, so the two must land together.
        // ── branchLength ─────────────────────────────────────────────────────────────────────────
        0 | 1                             // treeScale, branchSlide
        | 98 => Some(2),                  // sliceBranch  (branchLength, NOT alignment)
        _ => None,
    }
}

/// §X4a wasm-boundary config for `--adapt-weights` (empty `adapt_json` ⇒ absent ⇒ byte-identical).
#[derive(serde::Deserialize)]
pub(crate) struct AdaptCfg {
    pub(crate) objective: String, // 'esjd' (ported) | 'mixed' (§X4b, deferred — rejected here)
    pub(crate) interval: usize,
    pub(crate) gain0: f64,
    pub(crate) count0: usize,
    // §X4c (R6) classWeights≠1 raw/effective split.  TS keeps `mwCur` = RAW `m_i` (reweighted to the RAW
    // per-class total) and forms the SELECTION weight as `mwCur[X]·classWeightOf(X)` — the `·C_class` applied
    // AFTER the floor+reserve·share.  Seeding `raw` with EFFECTIVE weights and reweighting those (the §X4a/b
    // path) agrees in exact arithmetic (positive homogeneity) but is a DIFFERENT f64 op sequence ⇒ ULP ⇒
    // eventual selection desync (landmine L6).  So pass the RAW `m_i` (code→m, NOT derived by effective/C —
    // that division is itself lossy) + per-move C_class (code→C) HERE; empty ⇒ fall back to the `weights`
    // arg as raw with C=1 (the CLI-default §X4a/b path ⇒ byte-identical).
    #[serde(default)] pub(crate) raw_weights: Vec<(u8, f64)>,
    #[serde(default)] pub(crate) class_weights: Vec<(u8, f64)>,
}

/// Build the `AdaptState` from the JSON cfg + the EFFECTIVE move weights (in mwInitial order, Mode-1 subset).
/// §X4c: the RAW `m_i` + per-move C_class come from `adapt_json` (`raw_weights`/`class_weights` code-keyed
/// maps); the `weights` arg supplies the mwInitial ITERATION ORDER (and the effective fallback when the maps
/// are empty ⇒ raw = effective, C = 1 ⇒ the §X4a/b path, byte-identical).  Empty JSON ⇒ `None` (byte-identical).
/// `objective:'mixed'` is REJECTED (§X4b not yet ported — a faithful refuse, not a silent downgrade to esjd).
pub(crate) fn parse_adapt(adapt_json: &str, weights: &[(u8, f64)]) -> Option<AdaptState> {
    if adapt_json.is_empty() {
        return None;
    }
    let cfg: AdaptCfg = serde_json::from_str(adapt_json).expect("invalid adapt_json");
    let objective: u8 = match cfg.objective.as_str() {
        "esjd" => 0,
        "mixed" => 1,
        o => panic!("unknown moveWeightAdaptObjective '{o}' (expected 'esjd' or 'mixed')"),
    };
    assert!(cfg.interval >= 1, "moveWeightAdaptInterval must be >= 1; got {}", cfg.interval);
    // §X4c: RAW m_i (code→m) + per-move C_class (code→C) from adapt_json; empty ⇒ fall back to the effective
    // `weights` as raw with C=1.  Looked up (NOT derived by effective/C — that division is lossy).
    let raw_map: std::collections::HashMap<u8, f64> = cfg.raw_weights.iter().copied().collect();
    let c_map: std::collections::HashMap<u8, f64> = cfg.class_weights.iter().copied().collect();
    let mut active: Vec<u8> = Vec::new();
    let mut raw: Vec<f64> = Vec::new();
    let mut c_class: Vec<f64> = Vec::new();
    let mut is_topo: Vec<bool> = Vec::new();
    let mut idx_of = [-1i32; 128];
    for &(code, w) in weights {
        // Iterate in the `weights` (mwInitial) order; take RAW m_i + C from the maps (fallback: eff / C=1).
        let raw_m = *raw_map.get(&code).unwrap_or(&w);
        let c = *c_map.get(&code).unwrap_or(&1.0);
        if raw_m > 0.0 {
            idx_of[code as usize] = active.len() as i32;
            active.push(code);
            raw.push(raw_m);
            c_class.push(c);
            is_topo.push(adapt_move_class(code) == Some(1)); // class 1 = TOPOLOGY_MOVES (pruneGraft/nniAlign/nni/reattachMtm)
        }
    }
    let n = active.len();
    // Per-class grouping in class-insertion (first-seen in `active`) order = TS mwByClass insertion order.
    let mut class_order: Vec<u8> = Vec::new();
    let mut by_class: Vec<Vec<usize>> = Vec::new();
    for (i, &code) in active.iter().enumerate() {
        let cls = adapt_move_class(code).expect("adapt-tracked builtin has a move class");
        match class_order.iter().position(|&c| c == cls) {
            Some(ci) => by_class[ci].push(i),
            None => {
                class_order.push(cls);
                by_class.push(vec![i]);
            }
        }
    }
    let class_total: Vec<f64> = by_class.iter().map(|mem| mem.iter().map(|&i| raw[i]).sum()).collect();
    Some(AdaptState {
        objective,
        interval: cfg.interval,
        gain0: cfg.gain0,
        count: cfg.count0,
        active,
        raw,
        c_class,
        esjd: vec![0.0; n],
        prop: vec![0.0; n],
        rf2: vec![0.0; n],
        is_topo,
        hist_window: VecDeque::new(),
        by_class,
        class_total,
        idx_of,
    })
}

// ── §X5 (the four CLI-flag moves reattachMTMProposal/sliceBranchMoveProposal reach) ──────────────────
// SPRA (pruneGraftAlign), slideNode, slideNodeAlign, sliceBranch arrive as ONE trailing JSON arg
// `x5_json` (empty ⇒ all weights 0 ⇒ byte-identical; the single-string channel mirrors `adapt_json`,
// avoiding a five-scalar fan-out across the ~96 harness call sites).  SPRA carries its OWN resolved
// realignOnlyWhenNecessary / minimalRealignEnvelope (TS `config.X ?? true`, decoupled from reattachMtm's
// `?? false`); the harness resolves them.  slideNodeAlign threads NEITHER in TS (⇒ both false) so the
// slide mover hardcodes them off.  slide_reach/slide_decay drive the distance-weighted attach; slice_*
// drive the §X5b branch-length slice sampler (threaded now so §X5b needs no re-threading).
pub(crate) fn x5_inf() -> f64 { f64::INFINITY }
pub(crate) fn x5_one() -> f64 { 1.0 }
pub(crate) fn x5_ten() -> usize { 10 }
pub(crate) fn x5_true() -> bool { true } // SPRA's F2.10 flags default TRUE (TS `config.X ?? true`, core-moves.ts:186-187)

/// C2a result-level substitution tempering `invT_sub · logSub` — EXACTLY `ts/mcmc.ts` line 1147
/// (`invT_sub = 1/T_sub` precomputed, then MULTIPLY — NOT `logSub / T_sub`, which rounds differently by a
/// ULP; the divide form is a canary).  `T_sub == 1` ⇒ identity (byte-identical no-op).  Applied to EVERY
/// substitution-likelihood READOUT that TS tempers: the Felsenstein `logSub` (SubFactor::Folded) + the
/// reattach/SPR/NNI WEIGHT's `logLHPrime`/`logLHistory` substitution term.
#[inline]
pub(crate) fn temper_logsub(logsub: f64, t_sub: f64) -> f64 {
    if t_sub == 1.0 { return logsub; }
    let inv = 1.0 / t_sub;
    // ⛔ `inv == 0` (i.e. `t_sub = ∞`, reachable from `beta_power = 0` — the stepping-stone prior
    //    rung) must NOT be applied as a multiply: `0 · (−∞)` is NaN, and `logsub` CAN be −∞ (a
    //    column the model gives zero mass).  The value wanted is `log(p_sub^0) = 0` for EVERY
    //    p_sub including 0.  Mirrors `ts/tkf.ts temperSubLogL`.
    if inv == 0.0 { 0.0 } else { inv * logsub }
}
#[derive(serde::Deserialize)]
pub(crate) struct X5Cfg {
    #[serde(default)] pub(crate) w_prune_graft_align: f64,
    #[serde(default)] pub(crate) w_slide_node: f64,
    #[serde(default)] pub(crate) w_slide_node_align: f64,
    #[serde(default = "x5_inf")] pub(crate) slide_reach: f64,
    #[serde(default = "x5_one")] pub(crate) slide_decay: f64,
    // SPRA's realignOnlyWhenNecessary / minimalRealignEnvelope default to TRUE — the TS SPRA dispatch resolves
    // `config.X ?? true` (NOT reattachMtm's `?? false`).  So an x5_json that sets `w_prune_graft_align` but
    // OMITS these runs the CLI-default SPRA (both F2.10 features ON), matching a default runMCMC SPRA
    // (adversarial-review Finding-2: a serde-false default would silently disable both).
    #[serde(default = "x5_true")] pub(crate) spra_realign_only: bool,
    #[serde(default = "x5_true")] pub(crate) spra_minimal_env: bool,
    #[serde(default)] pub(crate) w_slice_branch: f64,
    #[serde(default = "x5_one")] pub(crate) slice_width: f64,
    #[serde(default = "x5_ten")] pub(crate) slice_steps: usize,
    // §A7 ancestral-sequence Gibbs term (`ancestralSequencesTerm`): the `resampleAncestral` op weight
    // (0 ⇒ term absent ⇒ byte-identical to the current chain).  Folded into x5_json to avoid a new
    // positional wasm arg.
    #[serde(default)] pub(crate) w_resample_ancestral: f64,
    // §A2 INC-4 — activate the ancestral term's `onHistoryProposed` plain-hook on reattachMtm (the ONLY
    // move TS fires it on for the standalone `ancestralSequencesTerm`: `reattachMTMProposal` fires
    // `applyHistoryProposedHooks(terms,…)` on the selected candidate; align moves are repair-gated ⇒ no fire).
    // Default false ⇒ the hook never fires ⇒ byte-identical.  (The op-108 standalone redraw is separate,
    // gated by `w_resample_ancestral`.)
    #[serde(default)] pub(crate) ancestral_onhp: bool,
    // CO-3 summed-out-MSA (`--summed-out-msa`): the P_seq model selector (0 = fixed-pairhmm, 1 = tkf92-identity).
    // Carried via the x5 channel (NOT a new positional wasm arg — that would break every engine_move_chain call
    // site); `None` ⇒ no summed-out resident ⇒ byte-identical.  `EngineState::new` builds the resident from it.
    #[serde(default)] pub(crate) summed_out_model: Option<u8>,
    /// `--align-aux uniform` — the combinatorial uniform-matches alignment nuisance.  Pushed onto
    /// the x5 JSON only when TRUE, so an omitting caller is byte-identical (serde default false =
    /// the reference's own `opts.alignAux ?? 'tkf92'`).
    #[serde(default)] pub(crate) align_aux_uniform: bool,
    // §A1 Inc 2 cap-2 TKF-DP sub-object (partition + Potts + α_z + C-mixture base); absent ⇒ no TkfDp resident.
    #[serde(default)] pub(crate) tkfdp: Option<X5TkfDp>,
    // §I1 runner R2 — thinning + burn-in (TS `config.thinning ?? 1` / `config.burnIn ?? 0`, in ITERATIONS).
    // Folded into x5_json to avoid a new positional wasm arg; default (1, 0) ⇒ thinned == per-iter, 0 burn-in
    // ⇒ byte-identical.  The engine_move_chain loop reads these to emit log_likelihood_thinned/_prior_thinned
    // + burn_in_records (the runner's recording layer; a pure selection of the already-bit-identical per-iter
    // series — L1 store-don't-recompute).
    #[serde(default = "x5_one_usize")] pub(crate) thinning: usize,
    #[serde(default)] pub(crate) burn_in: usize,
    // §I1 R3 — snapshot the resident History into sampled_histories at each thinned post-burn-in iter (TS
    // `recordSampledHistories ?? !skipSampledHistoriesStorage`).  Default FALSE ⇒ no snapshots ⇒ byte-identical
    // to the pre-R3 engine (existing callers never read sampled_histories).
    #[serde(default)] pub(crate) record_sampled: bool,
    /// W5-18 — see `NativeRunConfig::record_state_keys`.  Default false ⇒ byte-identical.
    #[serde(default)] pub(crate) record_state_keys: bool,
    /// W5 `_stat_db_mixed_labeled_brlen` — see `NativeRunConfig::state_key_branch_bins`.
    #[serde(default)] pub(crate) state_key_branch_bin_edges: Vec<f64>,
    /// W5-57 — see `NativeRunConfig::record_proposals`.  Default false ⇒ byte-identical.
    #[serde(default)] pub(crate) record_proposals: bool,
    /// `--nn-log-trajectories` — see `NativeRunConfig::record_attach_selections`.  Default false ⇒
    /// byte-identical.
    #[serde(default)] pub(crate) record_attach_selections: bool,
    /// `--diagnostics-json` — see `NativeRunConfig::record_move_obs`.  Default false ⇒ byte-identical.
    #[serde(default)] pub(crate) record_move_obs: bool,
    // §I1 R4 — record per-iteration move-type + accept flag (TS `config.recordPerIter`, default false ⇒
    // the arrays stay empty ⇒ byte-identical).  lengthCapRejections is ALWAYS counted (free; via the
    // respects_length_cap thread-local) and needs no flag.
    #[serde(default)] pub(crate) record_per_iter: bool,
    // §I1 R5a-2 — the hands-free `--target-ess` loop-stop (TS runMCMC auto-stop, mcmc-runner.ts:4725-4760).
    // When `target_ess` is Some, at each thinned post-burn-in sample where `n >= ess_min_samples &&
    // n % ess_check_interval == 0` the runner computes `traceStopESS` and BREAKS when `essTarget >= target`,
    // recording `stopped_reason = "targetESS"`.  R5a-2 handles `ess_metric == "logL"` (essTarget = essLL via
    // trace_stop_ess_logl); the alignment/topology/mixed metrics are R5b.  `target_ess = None` ⇒ no stop ⇒
    // byte-identical (TS runs the full N iterations).  Defaults match TS: metric 'alignment', cadence/min 50.
    #[serde(default)] pub(crate) target_ess: Option<f64>,
    #[serde(default = "x5_alignment")] pub(crate) ess_metric: String,
    #[serde(default = "x5_fifty")] pub(crate) ess_check_interval: usize,
    #[serde(default = "x5_fifty")] pub(crate) ess_min_samples: usize,
    // §I1 R5b — TS `alsoComputeAlignment: !!config.onDiagnostic`: force essAlignment into the ESS snapshot
    // (for the onDiagnostic display) even when the stop tracks logL/topology.  Default false ⇒ essAlignment
    // only computed when the METRIC needs it.
    #[serde(default)] pub(crate) ess_also_compute_alignment: bool,
    // BMTR (batchReattachMTM, MT=116): the branch-axis MTM.  `w_batch_reattach` 0 ⇒ absent ⇒ byte-identical.
    // `bmtr_candidates` = N (TS `batch.N`, default 32); `bmtr_external` = "carried"|"uniform" (default
    // "carried"); `bmtr_reach` = BFS hop-reach (∞ ⇒ whole reduced tree); `bmtr_realign` = realign:true
    // (false ⇒ --bmtr-no-realign); `bmtr_beta` = carried-surrogate β (TS `batch.beta ?? 0.1`).
    #[serde(default)] pub(crate) w_batch_reattach: f64,
    /// tkfdpTopology (MT=118), the CAT variant.  0 ⇒ absent ⇒ byte-identical.
    #[serde(default)] pub(crate) w_tkfdp_topology: f64,
    /// M3b deferred-pendant BMTR.  false ⇒ byte-identical.
    #[serde(default)] pub(crate) bmtr_defer_pendant: bool,
    #[serde(default = "x5_bmtr_n")] pub(crate) bmtr_candidates: usize,
    #[serde(default = "x5_bmtr_ext")] pub(crate) bmtr_external: String,
    #[serde(default = "x5_inf")] pub(crate) bmtr_reach: f64,
    #[serde(default = "x5_true")] pub(crate) bmtr_realign: bool,
    #[serde(default = "x5_bmtr_beta")] pub(crate) bmtr_beta: f64,
    // F4.4 betaPower (stepping-stone / power-posterior tempering): the likelihood exponent β∈[0,1].
    // ⛔ THE SINGLE β CARRIER.  `EngineState::new` folds it into `mix.t_sub` (= `temperature_sub / β`),
    // so β enters the chain at exactly ONE place: `temper_logsub` inside `engine_likelihood`.  There is
    // no second spelling and no accept-site multiplier — a term-op arm cannot bypass it by forgetting a
    // `temper()` call, because `temper()` no longer exists.  ⚠ Carried as β ITSELF (finite on all of
    // [0,1]), never as `T_sub = 1/β`: β=0 means T_sub=∞, and a non-finite f64 cannot cross this JSON
    // boundary (`format!` renders `inf`, which does not parse; serde_json writes `null`, which is not an
    // f64 on the way back).  Default 1.0 ⇒ `temper_logsub(·,1)` identity ⇒ byte-identical.
    #[serde(default = "x5_one")] pub(crate) beta_power: f64,
    // C2a replica MC³ two-axis tempering (a rung's `(T_sub, T_indel)`).  Folded into x5_json (like
    // beta_power) ⇒ no new positional wasm arg.  Default 1.0/1.0 ⇒ untempered ⇒ byte-identical to the
    // pre-tempering chain.  T_sub scales the substitution emissions + Felsenstein logSub RESULT-LEVEL;
    // T_indel scales every TKF92 pair-HMM transition PER-TRANSITION + the marginal-length prob.
    #[serde(default = "x5_one")] pub(crate) temperature_sub: f64,
    #[serde(default = "x5_one")] pub(crate) temperature_indel: f64,
}
pub(crate) fn x5_bmtr_n() -> usize { 32 } // BMTR candidate count N (TS BmtrOpts default)
pub(crate) fn x5_bmtr_ext() -> String { "carried".to_string() } // BMTR external surrogate (TS batch.external default)
pub(crate) fn x5_bmtr_beta() -> f64 { 0.1 } // BMTR carried β (TS batch.beta ?? 0.1)
pub(crate) fn x5_one_usize() -> usize { 1 } // runner thinning default 1 (no thinning)
pub(crate) fn x5_fifty() -> usize { 50 } // §I1 R5a-2 essCheckIntervalSamples / essMinSamples default (TS ?? 50)
pub(crate) fn x5_alignment() -> String { "alignment".to_string() } // §I1 R5a-2 essMetric default (TS ?? 'alignment')
impl Default for X5Cfg {
    fn default() -> Self {
        X5Cfg {
            w_prune_graft_align: 0.0, w_slide_node: 0.0, w_slide_node_align: 0.0,
            slide_reach: f64::INFINITY, slide_decay: 1.0,
            spra_realign_only: true, spra_minimal_env: true,
            w_slice_branch: 0.0, slice_width: 1.0, slice_steps: 10,
            w_resample_ancestral: 0.0,
            ancestral_onhp: false,
            summed_out_model: None,
            align_aux_uniform: false,
            tkfdp: None,
            thinning: 1,
            burn_in: 0,
            record_sampled: false,
            record_state_keys: false,
            state_key_branch_bin_edges: Vec::new(),
            record_proposals: false,
            record_attach_selections: false,
            record_move_obs: false,
            record_per_iter: false,
            target_ess: None,
            ess_metric: "alignment".to_string(),
            ess_check_interval: 50,
            ess_min_samples: 50,
            ess_also_compute_alignment: false,
            w_batch_reattach: 0.0,
            w_tkfdp_topology: 0.0,
            bmtr_defer_pendant: false,
            bmtr_candidates: 32,
            bmtr_external: "carried".to_string(),
            bmtr_reach: f64::INFINITY,
            bmtr_realign: true,
            bmtr_beta: 0.1,
            beta_power: 1.0,
            temperature_sub: 1.0,
            temperature_indel: 1.0,
        }
    }
}
pub(crate) fn parse_x5(x5_json: &str) -> X5Cfg {
    if x5_json.is_empty() {
        return X5Cfg::default();
    }
    serde_json::from_str(x5_json).expect("invalid x5_json")
}

// ============================================================================
// ★★ W12 port of `ts/__tests__/class-move-weights.test.ts` (the `C_class` lever).
//
// ✔ MEASURED 2026-12-01: `adapt.rs` has **no `#[cfg(test)]` module at all**, and `parse_adapt`,
// `reweight_boundary`, `reweight_moves_by_esjd_members` and `adapt_move_class` each have **ZERO test
// callers** — one production call site apiece. This is the whole `--adapt-weights` controller plus the
// move→class map the `--class-weight-*` levers key off.
//
// ⛔ The two invariants below are what make the product model `w_i = C_class · m_i` MEAN anything:
// adaptation redistributes WITHIN a class and must not move mass ACROSS classes, or the user's
// cross-class balance silently drifts away from what they asked for while the run still looks healthy.
// ============================================================================
#[cfg(test)]
mod class_move_weight_tests {
    use super::*;

    /// **TS block (b): "adaptation redistributes WITHIN a class; each class's raw total is
    /// preserved".**
    ///
    /// ⛔ THE load-bearing invariant. The reweight ends in `raw[m] = floor + reserve · share` with
    /// `reserve = active_total − n·floor`, so the members' sum telescopes back to `active_total`
    /// EXACTLY — by construction, not approximately. If it did not, `--adapt-weights` would quietly
    /// re-balance the classes against the user's `--class-weight-*` settings.
    #[test]
    fn the_within_class_reweight_preserves_the_class_raw_total() {
        // Three alignment moves, deliberately UNEQUAL in both ESJD and proposal count so the
        // redistribution is real.
        let members = [0usize, 1, 2];
        let esjd = [30.0f64, 4.0, 11.0];
        let prop = [10.0f64, 10.0, 10.0];
        for &active_total in &[1.0f64, 5.0, 11.0] {
            let mut raw = vec![active_total / 3.0; 3];
            let before = raw.clone();
            let retuned = reweight_moves_by_esjd_members(&members, &mut raw, &esjd, &prop, active_total, 0.5);
            assert!(retuned, "the reweight declined to run at active_total={active_total}");

            let after: f64 = members.iter().map(|&m| raw[m]).sum();
            assert!(
                (after - active_total).abs() < 1e-12,
                "the class total moved: {after} vs {active_total} — adaptation is leaking mass across \
                 classes, which silently overrides the user's --class-weight-* balance"
            );
            // ⛔ NON-VACUITY: the mix must have genuinely CHANGED, or "the total is preserved" is a
            //    statement about a no-op.
            let moved = members.iter().map(|&m| (raw[m] - before[m]).abs()).fold(0.0f64, f64::max);
            assert!(moved > 1e-6, "no weight moved (max Δ {moved}) — nothing was redistributed");
            // …and in the right DIRECTION: the highest-ESJD member must gain.
            assert!(raw[0] > before[0], "the best-mixing move did not gain weight");
            assert!(raw[1] < before[1], "the worst-mixing move did not lose weight");
        }
    }

    /// The ERGODICITY FLOOR and the clamps, which are what stop the redistribution above from
    /// starving a move entirely.
    ///
    /// ⛔ A controller with no floor converges to "always propose the single best-mixing move", which
    /// is not an ergodic sampler. The floor is `0.1 · active_total / n` and survives renormalisation
    /// by construction (it is added before the proportional reserve).
    #[test]
    fn no_member_is_starved_below_the_ergodicity_floor() {
        let members = [0usize, 1, 2, 3];
        // One move with essentially all the ESJD; the others ~0 but still PROPOSED.
        let esjd = [1000.0f64, 1e-9, 1e-9, 1e-9];
        let prop = [25.0f64, 25.0, 25.0, 25.0];
        let active_total = 8.0f64;
        let mut raw = vec![2.0f64; 4];
        // Repeated application — the clamps bound each STEP, so starvation would arrive over many.
        for _ in 0..50 {
            assert!(reweight_moves_by_esjd_members(&members, &mut raw, &esjd, &prop, active_total, 1.0));
        }
        let floor = 0.1 * active_total / members.len() as f64;
        for &m in &members {
            assert!(
                raw[m] >= floor - 1e-12,
                "member {m} fell to {} , below the ergodicity floor {floor} — the sampler can no longer \
                 reach the states that move needs",
                raw[m]
            );
        }
        let total: f64 = members.iter().map(|&m| raw[m]).sum();
        assert!((total - active_total).abs() < 1e-12, "the total drifted to {total} over 50 rounds");
        // ⛔ NON-VACUITY: the dominant move must actually have WON, or the floor is being "respected"
        //    by a controller that did nothing.
        assert!(raw[0] > 3.0 * raw[1], "the dominant move did not pull ahead: {raw:?}");
    }

    /// The refusal paths — each exercised ALONE, since one over-broad early return would otherwise
    /// cover for the rest.
    ///
    /// ⚠ `total_esjd == 0` is the ordinary early-window case (no move has moved the target yet) and
    /// MUST decline rather than divide by zero; a `false` return is what keeps `mwAdaptCount` from
    /// incrementing on a window that taught it nothing.
    #[test]
    fn the_reweight_declines_rather_than_dividing_by_zero() {
        let members = [0usize, 1];
        let mut raw = vec![1.0f64, 1.0];
        let ok_esjd = [5.0f64, 3.0];
        let ok_prop = [4.0f64, 4.0];

        assert!(!reweight_moves_by_esjd_members(&[], &mut raw, &ok_esjd, &ok_prop, 2.0, 0.5), "empty members ran");
        assert!(!reweight_moves_by_esjd_members(&members, &mut raw, &ok_esjd, &ok_prop, 0.0, 0.5), "zero total ran");
        assert!(!reweight_moves_by_esjd_members(&members, &mut raw, &[0.0, 0.0], &ok_prop, 2.0, 0.5), "zero ESJD ran");
        assert!(
            !reweight_moves_by_esjd_members(&members, &mut raw, &ok_esjd, &[0.0, 0.0], 2.0, 0.5),
            "zero PROPOSALS ran — mean_of_means would be 0"
        );
        // Every decline must leave `raw` untouched: a controller that mutated and THEN declined would
        // corrupt the weights on exactly the windows it says it ignored.
        assert_eq!(raw, vec![1.0f64, 1.0], "a declined reweight still mutated the weights");
        // ⛔ NON-VACUITY: the same call with valid inputs must SUCCEED, or the four assertions above
        //    are satisfied by a function that always declines.
        assert!(reweight_moves_by_esjd_members(&members, &mut raw, &ok_esjd, &ok_prop, 2.0, 0.5));
    }

    /// **TS block (a), the half that ports: the move→CLASS map.**
    ///
    /// ⚠ The product `w_i = C_class · m_i` itself is applied in the separate `[[bin]]` crate
    /// (`commands/mcmc.rs`), so it is not reachable from here; what IS here, and is what block (a)
    /// depends on, is which moves belong to which class. A mis-filed move would be scaled by the wrong
    /// `--class-weight-*` lever — the user asks for more topology and gets more alignment.
    #[test]
    fn every_adapting_move_is_filed_under_the_class_its_lever_names() {
        // alignment
        for code in [5u8, 6, 7] {
            assert_eq!(adapt_move_class(code), Some(0), "move {code} is not filed as alignment");
        }
        // topology.  ⚠ The codes are `runner::builtin_move_name`'s: 95 pruneGraftAlign, 96 slideNode,
        // 97 slideNodeAlign, 116 batchReattach, 118 tkfdpTopology.  `slideNode`/`slideNodeAlign` are
        // TOPOLOGY, not branch-length — the registry says so (`moveClassOf(moveRegistry[m])`), and a
        // name-based guess gets them wrong.
        // ★ 54 timeValidSlideMtm / 55 timeValidSlide joined 2026-12-25, when `EngineState::new` started
        //   reading their weights off the parsed `Mode2State` into the `parse_adapt` array.  They were
        //   `None` before that, and CORRECTLY so — see the out-of-scope block below for why filing a
        //   move the controller cannot measure is the hazard this test exists for.
        for code in [8u8, 9, 10, 11, 54, 55, 95, 96, 97, 116, 118] {
            assert_eq!(adapt_move_class(code), Some(1), "move {code} is not filed as topology");
        }
        // branch length.  ⚠ 98 is `sliceBranch`, which is BRANCH-LENGTH despite the name reading like
        // an alignment move — again the registry's answer, not an inference.
        for code in [0u8, 1, 98] {
            assert_eq!(adapt_move_class(code), Some(2), "move {code} is not filed as branch-length");
        }
        // ⛔ Everything else is OUT of scope — `None`, not a silent default class. The v1 scope is
        //    Mode-1 builtins; a dated or term-op move silently joining a class would be adapted by a
        //    controller that never measured it.
        // ⚠ 12/13/14/15 are included deliberately: the `--adapt-weights` untracked-move refusal used
        //   to name them as pruneGraftAlign/sliceBranch/slideNode/slideNodeAlign, and they are NOT
        //   move codes at all (`runner::builtin_move_name` has none of them).  Pinning them as
        //   out-of-scope stops that mistake coming back as a silent no-op.
        //   ⚠ 54/55 were in this list until 2026-12-25 and are now TOPOLOGY — the scope widened because
        //   the weights array widened, not because the rule did.  56 (fbdSaToggle) stays out: it is a
        //   reversible-jump toggle, not a `mwInitial` member on either tier.
        for code in [2u8, 3, 4, 12, 13, 14, 15, 56, 117, 200] {
            assert_eq!(adapt_move_class(code), None, "move {code} was filed into a class");
        }
        // ⛔ NON-VACUITY: the three classes must be DISTINCT and all three populated.
        let classes: std::collections::HashSet<u8> =
            [5u8, 8, 0].iter().filter_map(|&c| adapt_move_class(c)).collect();
        assert_eq!(classes.len(), 3, "the three levers do not map to three distinct classes");
    }
}

// ============================================================================
// ★★ W12 port of `ts/__tests__/mcmc-adaptive-weights.test.ts` — the §X4a ESJD reweight.
//
// ⛔ `reweight_moves_by_esjd_members` is DIMINISHING ADAPTATION: it is allowed to break detailed
// balance only because the perturbation vanishes, and it is allowed to be aggressive only because an
// ERGODICITY FLOOR keeps every move reachable.  Both of those are properties of the arithmetic, not of
// any chain, and nothing tested them.
// ============================================================================
#[cfg(test)]
mod esjd_reweight_tests {
    use super::*;

    fn run(esjd: &[f64], prop: &[f64], raw0: &[f64], total: f64, gain: f64) -> (Vec<f64>, bool) {
        let members: Vec<usize> = (0..raw0.len()).collect();
        let mut raw = raw0.to_vec();
        let did = reweight_moves_by_esjd_members(&members, &mut raw, esjd, prop, total, gain);
        (raw, did)
    }

    /// **The class total is PRESERVED, and the direction is "more ESJD ⇒ more weight".**
    ///
    /// ⛔ Preservation is what keeps `--adapt-weights` orthogonal to `--class-weight-*`: the reweight
    /// is WITHIN a class, so the user's cross-class balance `C_class` must come out untouched.  A
    /// renormalisation that drifted would silently re-balance alignment against topology — a change the
    /// user never asked for and would read as the sampler's own behaviour.
    #[test]
    fn the_reweight_preserves_the_class_total_and_favours_the_higher_esjd_move() {
        let (raw, did) = run(&[10.0, 1.0], &[5.0, 5.0], &[1.0, 1.0], 2.0, 1.0);
        assert!(did, "a well-formed window did not retune");
        assert!((raw.iter().sum::<f64>() - 2.0).abs() < 1e-12, "total {} != 2.0", raw.iter().sum::<f64>());
        assert!(raw[0] > raw[1], "the high-ESJD move did not gain weight: {raw:?}");
    }

    /// **The CLAMP is a closed form, so it is pinned EXACTLY rather than with a tolerance.**
    ///
    /// With two members, `clamp_hi = 1.4` / `clamp_lo = 0.7` and a total of 2.0: floor = `0.1·2/2` =
    /// 0.1 each, reserve = `2 − 2·0.1` = 1.8, shares `1.4 : 0.7` ⇒ `0.1 + 1.8·(1.4/2.1) = 1.3` and
    /// `0.1 + 1.8·(0.7/2.1) = 0.7`.
    ///
    /// ⛔ This is the test that would catch a clamp constant being "tuned".  The constants bound how
    /// fast the mix can move per window, and that bound is half the diminishing-adaptation argument;
    /// a looser clamp is not a tuning knob, it is a different sampler.
    #[test]
    fn the_clamp_bounds_one_windows_movement_to_an_exact_closed_form() {
        // A gigantic ESJD ratio ⇒ both factors are driven hard into their clamps.
        let (raw, _) = run(&[1e9, 1e-9], &[1.0, 1.0], &[1.0, 1.0], 2.0, 1.0);
        assert!((raw[0] - 1.3).abs() < 1e-12, "clamped-high weight {} != 1.3", raw[0]);
        assert!((raw[1] - 0.7).abs() < 1e-12, "clamped-low weight {} != 0.7", raw[1]);
    }

    /// **The ERGODICITY FLOOR survives an unbounded number of one-sided windows.**
    ///
    /// ⛔ The floor is what makes adaptation safe: a move whose weight reached zero would become
    /// unreachable, and the chain would stop being ergodic over the state space the move is responsible
    /// for.  ⚠ Asserted after 100 SUSTAINED windows all pushing the same way, because a single window
    /// cannot distinguish a real floor from a merely-small clamp — the floor must be a FIXED POINT, not
    /// a slow decay.
    #[test]
    fn a_sustained_one_sided_window_can_never_drive_a_move_below_the_floor() {
        let members: Vec<usize> = vec![0, 1];
        let mut raw = vec![1.0, 1.0];
        let floor = 0.1 * 2.0 / 2.0;
        for _ in 0..100 {
            reweight_moves_by_esjd_members(&members, &mut raw, &[1e6, 1e-6], &[1.0, 1.0], 2.0, 1.0);
        }
        assert!(raw[1] >= floor - 1e-12, "the starved move fell to {} (floor {floor})", raw[1]);
        assert!((raw.iter().sum::<f64>() - 2.0).abs() < 1e-9, "the total drifted over 100 windows");

        // ⚠ CORRECTION, measured: it does NOT settle AT the floor (my first assertion said so and was
        //   wrong — it lands at 0.1896, well above 0.1).  The per-window clamp caps the starved move's
        //   shrink at ×0.7 BEFORE the floor+share renormalisation, so the two together have a FIXED
        //   POINT strictly above the floor.  That is a stronger guarantee than the floor alone, and it
        //   is the one worth pinning: the floor is a backstop the iteration never actually reaches.
        let before = raw.clone();
        reweight_moves_by_esjd_members(&members, &mut raw, &[1e6, 1e-6], &[1.0, 1.0], 2.0, 1.0);
        assert!(
            (raw[1] - before[1]).abs() < 1e-12,
            "not a fixed point: window 101 moved the starved weight {} -> {}", before[1], raw[1]
        );
        assert!(raw[1] > floor + 1e-3, "the fixed point sits AT the floor ({}), so the clamp is inert", raw[1]);
    }

    /// **The three refusals — each returns `false`, i.e. does NOT count as a retune.**
    ///
    /// ⚠ `mw_adapt_count` is the diminishing-adaptation clock: the gain decays with it.  Counting a
    /// window in which NOTHING was learned would make the gain decay on dead windows, so the refusals
    /// have to be distinguishable from a successful retune — which is exactly what the boolean is for.
    #[test]
    fn a_dead_window_is_refused_rather_than_counted_as_a_retune() {
        // (a) No ESJD at all — nothing moved.
        let (raw, did) = run(&[0.0, 0.0], &[5.0, 5.0], &[1.0, 1.0], 2.0, 1.0);
        assert!(!did, "a zero-ESJD window retuned");
        assert_eq!(raw, vec![1.0, 1.0], "a refused window still changed the weights");
        // (b) ESJD recorded but NOTHING proposed ⇒ no mean is definable.
        let (_, did) = run(&[1.0, 1.0], &[0.0, 0.0], &[1.0, 1.0], 2.0, 1.0);
        assert!(!did, "a no-proposals window retuned");
        // (c) A non-positive class total.
        let (_, did) = run(&[1.0, 1.0], &[1.0, 1.0], &[1.0, 1.0], 0.0, 1.0);
        assert!(!did, "a zero-total class retuned");
        // (d) An EMPTY class.
        let mut r: Vec<f64> = vec![];
        assert!(!reweight_moves_by_esjd_members(&[], &mut r, &[], &[], 1.0, 1.0), "an empty class retuned");
    }

    /// **A move that was never PROPOSED this window keeps its weight — it is not punished for silence.**
    ///
    /// ⛔ The distinction is `prop == 0` (no information) versus `esjd == 0` at `prop > 0` (measured to
    /// be useless).  Collapsing them would starve a rare-but-valuable move purely because the window
    /// was short, and the floor would then be the only thing keeping it alive.
    #[test]
    fn a_move_that_was_never_proposed_is_not_reweighted() {
        // Member 1 has no proposals; member 0 carries all the signal.
        let (raw, did) = run(&[4.0, 0.0], &[2.0, 0.0], &[1.0, 1.0], 2.0, 1.0);
        assert!(did);
        // Its RAW weight was untouched by the factor loop; only the final renormalisation moved it, and
        // with one informative member that renormalisation is the floor+share split.
        assert!(raw[1] > 0.1 - 1e-12, "the unproposed move fell below the floor: {raw:?}");
        assert!((raw.iter().sum::<f64>() - 2.0).abs() < 1e-12);

        // ⛔ The SINGLE-member class still returns `true`, and the comment above the function says so
        //    explicitly: it trivially renormalises to its own total but counts as a retune, because the
        //    adaptation clock must tick in lockstep with TS.
        let mut r = vec![3.0];
        assert!(reweight_moves_by_esjd_members(&[0], &mut r, &[1.0], &[1.0], 3.0, 1.0), "a single-member class refused");
        assert!((r[0] - 3.0).abs() < 1e-12, "a single-member class did not renorm to its own total: {r:?}");
    }
}
