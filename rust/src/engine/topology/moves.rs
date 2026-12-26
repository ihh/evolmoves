//! Topology moves: pruneGraft, reattachMtm, BMTR, dated timeValidSlide, NNI/NNIA, SPRA, slideNode, sliceBranch.
//!
//! Split out of the former monolithic `engine.rs` (pure code motion).

#[allow(unused_imports)]
use crate::engine::*;
use std::rc::Rc;

/// pruneGraft (non-realigning SPR) as a resident-state move — the K=1, `realign:false`,
/// `pendant:'inherited'`, uniform-attachment corner of `reattachMTMProposal` (ts/mcmc-runner.ts).
/// Child-rng order (matched exactly): attachment (3) → wrapper `l_lm` (1) → pruneGraftForward
/// (SamplePaths + SampleMidpoint) → MTM select (1) → accept (1).  Reject budget: a `None`
/// attachment consumes only the attachment's partial draws; `logZF`/`logZR` non-finite reject
/// with NO accept draw (select is consumed before the `logZR` check).  On accept, adopts H′ and
/// re-evaluates the full target (= runner's `evalLL + priorLogProb`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn prune_graft_move(
    history: &mut History, cur_ll: &mut f64, child: &mut MersenneTwister,
    ctx: &MoveCtx,
) -> (u8, f64, bool) {
    // The reattach_weight's prior_prime/prior_hist use the FULL `engine_prior` (= TS `priorLogProb`:
    // sub +I/+Γ + indel-rates + bl), NOT bl alone.  These terms are history-independent (a topology move
    // leaves the params fixed) so they CANCEL mathematically in logZF−logZR — but only in exact arithmetic;
    // TS includes them in EACH trial's weight, so `logSumExp(w_k + c) ≠ c + logSumExp(w_k)` in float.  The
    // engine must add the SAME `c` to bit-match TS's recorded logHR (the +Γ reattach 2.84e-14 residual; the
    // earlier "_indel_h inert" claim was wrong — it cancels in value, not in float rounding). The GY94 ω/κ
    // prior is threaded (`gy94`) for the SAME reason (GY94 × topology gate). GTR-prior is still None here (a
    // GTR+reattach chain's gtr-prior would also need threading — deferred, no regression: GTR × topology
    // is not yet gated, unlike GY94 × topology which is).
    let MoveCtx { lambda, mu, r_frag, bl_prior_rate, caps, attach_likelihood, spaces, prior_terms, indel_factor, trait_ref, .. } = *ctx;
    let table = spaces.target().table();
    const MT: u8 = 8; // pruneGraft move-type code
    // 1. attachment — 3 child draws (j, x, candidate) on the reachable path.  Uniform (config default)
    //    or likelihood-weighted ∝exp(β·carried-logSub) (`--reattach-attach likelihood`, CLI default —
    //    D3); likelihood consumes only 2 + rejects when no candidate is scorable (Z non-finite), per TS.
    // A1 (history-overlay Stage A): share the pre-move history by `Rc` with the D3 selection scorer.  PG is
    // non-realigning (no carried-CLV weight scorer), so only likelihood-attach consumes it ⇒ uniform ⇒ no clone.
    let history_rc: Option<Rc<History>> = attach_likelihood.map(|_| Rc::new(history.clone()));
    let (att, fwd_sel): (AttachmentPoint, Option<(Vec<OrientedCandidate>, Vec<f64>)>) = match attach_likelihood {
        Some(beta) => match propose_attachment_point_likelihood(&mut || child.random(), history_rc.as_ref().unwrap(), beta, spaces.proposal()) {
            Some((a, cands, ls)) => (a, Some((cands, ls))),
            None => return (MT, NEG_INF, false), // rejectP (no wrapper/forward/select/accept draws)
        },
        None => match propose_attachment_point(&mut || child.random(), history) {
            Some(a) => (a, None),
            None => return (MT, NEG_INF, false),
        },
    };
    let (i, j, x, k, l, n) = (att.i, att.j, att.x, att.k, att.l, att.n);
    // 2. undated wrapper, inherited pendant: l_lm = rng()·lenLn (1 draw), l_mx = lenJx (no draw).
    let len_ln = *history.branch_length.get(&make_branch_key(l, n)).unwrap();
    let len_jx = *history.branch_length.get(&make_branch_key(j, x)).unwrap();
    let len_ik = *history.branch_length.get(&make_branch_key(i, j)).unwrap()
        + *history.branch_length.get(&make_branch_key(j, k)).unwrap();
    let l_lm = child.random() * len_ln;
    let l_mx = len_jx;
    // inherited-pendant scalar densities: logQ = q(l_mx|lPend)/lenLn = −ln(lenLn) (q=0 inherited).
    let log_q = -(len_ln.dln());
    let log_q_tilde = -(len_ik.dln());
    // 3. forward breakdown (SamplePaths + SampleMidpoint draws; includes the over-length guard).
    let bd = prune_graft_forward(child, i, j, x, l, n, history, l_lm, l_mx, spaces.target(), lambda, mu, r_frag, caps, indel_factor, trait_ref);
    // reattachWeight (shared with reattachMtm): W = (logLHPrime − alignFwd) + prior(H') + destLiftSum
    // − midFwd − logQ; W̃ = (logLHistory − alignRev) + prior(H) + srcLiftSum − midRev − logQTilde.
    // For PG alignFwd/Rev=0 and destLift/srcLift = the raw SamplePaths densities.
    // ★★ I8b — the reattach WEIGHT prior is THE registry fold.  TS's weight prior is
    // `undatedPriorOf(h) = priorLogProb(h)` (`mcmc-runner.ts:3393`), i.e. the FULL flat `sumPrior`, so
    // the weight must carry EVERY registered term at its registered position — which is exactly what
    // `full_prior_from_param` does.
    // ⛔ This site used to be `engine_prior(…, bl folded IN, …) + (trait_prior + owner_prior_const)`:
    // a DIFFERENT grouping from the accept path's (8.5 % of randomised f64 trials move, worst 4.55e-13)
    // AND missing the `mixfragSampling` and `mixdom` slots entirely.  Those two are constant across a
    // topology move, so they cancel analytically and NOT in f64 — the prior sits MID-fold in
    // `reattach_weight` (`(lh − af) + prior + lift − mid − q`), with three addends after it, so adding
    // the same constant to BOTH priors does NOT leave `w − w_home` unchanged (✔ MEASURED over 200 000
    // randomised f64 trials in that exact six-term shape: 42.3 % move, worst 9.1e-13).
    // ⚠ That omission was real but UNDEMONSTRATED as a live divergence: ✔ five native-vs-TS configs with
    // the weight fold non-vacuously exercised beside a non-degenerate F=4 mixfrag mixture
    // (`reattachMtm 24/76`, `pruneGraft 26/80`) were byte-identical BEFORE this fix.  It is a
    // faithfulness fix, not a repair of a measured wrong answer — say which when citing it.
    let prior_prime = if bd.valid { full_prior_from_param(prior_terms, bl_prior_rate, &bd.h_prime, None) } else { 0.0 };
    let prior_hist = full_prior_from_param(prior_terms, bl_prior_rate, history, None);
    let (log_w, log_w_home) = reattach_weight(&bd, prior_prime, prior_hist, log_q, log_q_tilde);
    // logZF = logSumExp([logW]) (K=1).  Non-finite ⇒ reject with NO select/accept draw.
    let log_zf = log_w; // single-element logSumExp = the element
    if !log_zf.is_finite() {
        return (MT, NEG_INF, false);
    }
    // 4. select k* ∝ W (K=1 ⇒ always index 0) — 1 draw (consumed even though the pick is forced).
    let _target_sel = child.random().dln() + log_zf;
    // star = the single candidate; bd.valid ⇒ (logZF finite already implies it).
    // reverse reference set (K−1=0 trials): refWs = [logWHome]; uniform ⇒ logAttach = 0.
    let log_zr = log_w_home;
    if !log_zr.is_finite() {
        return (MT, NEG_INF, false); // rejectP (select consumed, no accept draw)
    }
    // logAttach: 0 for uniform; `log q(rev) − log q(fwd)` for likelihood (D3).  No rng; a −∞
    // (fwd/rev target absent — TS throws → reject) rejects before the accept draw.
    let log_attach = match attach_likelihood {
        Some(beta) => {
            // A1: share the pre-move base Rc; the reverse host (h_prime) is used only here in PG ⇒ build inline.
            let hp_rc = Rc::new(bd.h_prime.clone());
            attach_log_hr_likelihood(history_rc.as_ref().unwrap(), &hp_rc, i, j, x, k, l, n, beta, spaces.proposal(), fwd_sel.as_ref().map(|(c, ls)| (c.as_slice(), ls.as_slice())))
        }
        None => 0.0,
    };
    if log_attach == f64::NEG_INFINITY {
        return (MT, NEG_INF, false);
    }
    let log_a = log_zf - log_zr + log_attach; // + hook(=0)
    // 5. accept — 1 draw (kernelAccept: acceptDraw < logA), then the post-accept length-cap flip
    //    (runner's respectsLengthCap on h_prime; the accept draw is consumed regardless).
    let accept_draw = child.random().dln();
    let accepted = kernel_accept(accept_draw, log_a, &bd.h_prime, &caps);
    if accepted {
        *history = bd.h_prime;
        // cur_ll carries the LIKELIHOOD only; the topology logHR already scored bl_prior via reattach_weight.
        *cur_ll = engine_likelihood(history, &ctx.sub_factor(), indel_factor, table, trait_ref);
    }
    (MT, log_a, accepted)
}

/// TS `useFastLogSub` (`ts/mcmc-runner.ts`) — the OVERRIDE / TEMPERING / final-target half of the
/// reattach-WEIGHT carried-CLV gate, SHARED by [`reattach_mtm_move`] and [`batch_reattach_move`] (each
/// adds only its own `realign && enough` crossover conjunct).
///
/// The gate picks between two producers of `log_lh_prime` that differ by ~1e-12 (the carried-CLV fast
/// peel vs the exact `log_sub_history_mix` — see `engine/topology/regraft.rs`), so the two call sites
/// MUST agree with TS *and with each other*.  They did not: `batch_reattach_move` spelled its own
/// conjunction and omitted `raser` **and both tempering conjuncts**, so a tempered `--replica` BMTR rung
/// silently took the fast peel where TS takes the exact (tempered) one.  Deriving both from THIS ONE fn
/// is the fix — there is no per-call-site hand-list left to drift.
///
/// TS's predicate is `factorOverrides.size === 0 && untempered && !finalTarget`.  `factorOverrides` is
/// populated by every plugin that installs a likelihood-factor override, which engine-side means:
///  * the generator-MUTATING substitution owners `gy94` / `mutsel` / `raser` — engine-`Folded`, but a TS
///    `'substitution-felsenstein'` override all the same;
///  * the nine [`SubOwnerRef`] per-column / per-branch owners (engine [`SubFactor`] tags) —
///    [`SubOwnerRef::is_factor_override`];
///  * an indel override: MixFrag / Electric Monk (`!IndelFactor::is_rates()`);
///  * the trait-CTMC DATA factor (TS keys it `'trait-ctmc'` in `factorOverrides`).
/// `gtr` is deliberately ABSENT: TS's GTR block-Gibbs owns the generator without registering an
/// override, which is why a GTR × reattach chain legitimately keeps the fast path.
///
/// The [`SubOwnerRef`] conjunct is DEFENSIVE rather than live: all nine declare
/// `allows_topology: TopoSet::NONE` in `engine/move_classes.rs` `OWNER_CAPS`, so `EngineState::new`
/// already refuses them alongside a nonzero reattach/BMTR weight.  It is here so that WIDENING an
/// owner's `TopoSet` cannot silently widen this fast path too.  (`MoveCtx::sub_owner` is narrowed —
/// `cat` / `branch_site_omega` / `tkfdp` are forced `None` there — but those three are `TopoSet::NONE`
/// as well, so the narrowing hides nothing reachable.)
#[inline]
fn weight_fast_logsub_allowed(ctx: &MoveCtx, mutsel: Option<&MutSelModel>, raser: Option<&RaserModel>) -> bool {
    ctx.gy94.is_none()
        && mutsel.is_none()
        && raser.is_none()
        && !ctx.sub_owner.is_factor_override()
        && ctx.indel_factor.is_rates()
        && ctx.trait_ref.is_none()
        && ctx.sub.mix.t_sub == 1.0
        && ctx.sub.mix.t_indel == 1.0
        && !ctx.final_target
}

/// reattachMtm — the DEFAULT topology mover (§15 D5): the realign=true, K-try, logNormal-multiplier-
/// pendant, uniform-attachment corner of `reattachMTMProposal` (ts/mcmc-runner.ts).  Child-rng order:
/// attachment (3) → K forward trials [each wrapper `l_lm`(1)+pendant `standard_normal` → the realign
/// forward SamplePaths(4-branch)+SplitAndAlign] → MTM select (1) → K−1 reverse trials [each on H′,
/// same shape] → accept (1).  W̃(home) of the selected trial seeds the reverse reference set.  logA =
/// logZF − logZR (+ logAttach=0 uniform).  Reject budget matches TS: logZF non-finite ⇒ reject with
/// no select/accept draw; select consumed then star-invalid / non-orientable-reverse / logZR
/// non-finite ⇒ reject with no accept draw.
#[allow(clippy::too_many_arguments)]
pub(crate) fn reattach_mtm_move(
    history: &mut History, cur_ll: &mut f64, child: &mut MersenneTwister,
    ctx: &MoveCtx,
    k_tries: usize, pendant_sigma: f64,
    minimal_realign_envelope: bool, // §X2 (false ⇒ byte-identical)
    // Only the reattachMtm dispatch (MT9) threads the GLOBAL flank_erode here — matching TS reattachMtm
    // (core-moves.ts:260, the ONLY mover that threads minimalEnvFlankErode).  §X5 CAUTION: when SPRA
    // (pruneGraftAlign, K=1) is ported it will ALSO route through this fn, but TS SPRA (core-moves.ts:187)
    // threads minimalRealignEnvelope WITHOUT minimalEnvFlankErode ⇒ the SPRA caller MUST pass 0 here.
    minimal_env_flank_erode: usize,
    mutsel: Option<&MutSelModel>, // CO-2: a MutSel factorOverride ⇒ disable the carried-CLV weight fast path + fold the Class-E owner prior
    raser: Option<&RaserModel>, // T2.6: a RASER factorOverride ⇒ disable the carried-CLV weight fast path (sub override, TS useFastLogSub=false); the Class-E owner prior rides in `owner_prior_const`
    // §A2 INC-4: the standalone ancestral `onHistoryProposed` plain-hook.  `Some` ⇒ redraw the ancestral
    // residues on the SELECTED candidate h_prime (the TS `applyHistoryProposedHooks` fire at
    // mcmc-runner.ts:3600 — after logZR's finite check, before the accept draw; logHR 0), adopt on accept.
    // `None` ⇒ no draw ⇒ byte-identical.
    ancestral_hook: Option<&mut Option<FxHashMap<Node, Vec<u32>>>>,
    // ★ PARITY: see `EngineState::base_memo`.  `Some(v)` ⇒ the resident state is UNCHANGED since `v` was
    // computed (the previous move was REJECTED), so the base-history peel is skipped and `v` reused —
    // BIT-IDENTICAL by construction: the same function on the same unchanged inputs.  `step()` clears it
    // on any ACCEPTED move, which is the only way the history or the sub/indel/trait params can move.
    base_memo: &mut Option<f64>) -> (u8, f64, bool) {
    let MoveCtx { q, pi, lambda, mu, r_frag, bl_prior_rate, caps, attach_likelihood, spaces, prior_terms, indel_factor, band_width, trait_ref, .. } = *ctx;
    let table = spaces.target().table();
    const MT: u8 = 9; // reattachMtm move-type code
    // §A2 INC-4 — mirror TS `reattachMTMProposal`'s K>1 + hook REFUSAL (mcmc-runner.ts:2810: the MTM +
    // onHistoryProposed composition is NOT DB-validated ⇒ TS throws).  TS fires the hook ONLY at K=1 (the
    // rerouted PG/PGA/slide/nni moves).  The production reattachMtm uses K=pendantTries (default 4), so a
    // hook term + the default K is a REFUSAL in both tiers; only an explicit pendantTries=1 reaches the
    // single-try path below.  Panic BEFORE any rng is consumed, matching TS's early throw.
    if ancestral_hook.is_some() && k_tries > 1 {
        panic!(
            "reattachMTM: onHistoryProposed hook + K={}>1 (multiple-try) is not DB-validated.  Use K=1 \
             (the rerouted PG/PGA/slide moves), route the term through a dated/Mode-2 move, or DB-validate \
             the MTM+hook composition first.",
            k_tries,
        );
    }
    // Attachment selection: uniform (config default) or likelihood-weighted ∝exp(β·carried-logSub)
    // (`--reattach-attach likelihood`, the CLI/production default — D3).  On the reachable path both
    // consume 3 child draws (j, x, candidate) ⇒ identical downstream rng; likelihood consumes only 2
    // and rejects when NO candidate is scorable (all-−∞ logits ⇒ Z non-finite ⇒ pick returns −1 with
    // no draw), matching TS `pickProportionalLog` (ts/mcmc-runner.ts:740).
    // A1 (history-overlay Stage A): snapshot the pre-move history once into a shared `Rc`.  The D3 selection
    // scorer (propose) and the carried-CLV weight scorer both prune x off j in this SAME base; sharing one Rc
    // lets each `CarriedClvScorer::new` bump a refcount instead of deep-cloning.  Built iff likelihood-attach
    // (the only pre-propose consumer); the fast-weight path below reuses it or builds its own.  Uniform-attach
    // + no-fast-weight ⇒ never built ⇒ byte-identical AND no added clone (non-regressing).  Direct perf win is
    // ~0 (a History clone is O(N·L) µs vs the ms-scale realign); A1 is the Stage-B (per-candidate overlay) enabler.
    let history_rc: Option<Rc<History>> = attach_likelihood.map(|_| Rc::new(history.clone()));
    let (att, fwd_sel): (AttachmentPoint, Option<(Vec<OrientedCandidate>, Vec<f64>)>) = match attach_likelihood {
        Some(beta) => match propose_attachment_point_likelihood(&mut || child.random(), history_rc.as_ref().unwrap(), beta, spaces.proposal()) {
            Some((a, cands, ls)) => (a, Some((cands, ls))),
            None => return (MT, NEG_INF, false), // rejectP (no forward/select/accept)
        },
        None => match propose_attachment_point(&mut || child.random(), history) {
            Some(a) => (a, None),
            None => return (MT, NEG_INF, false),
        },
    };
    let (i, j, x, k, l, n) = (att.i, att.j, att.x, att.k, att.l, att.n);
    // §A5: TS's reattach WEIGHT prior is the FULL `priorLogProb(H')`, which includes the trait param prior
    // (Dir+Dir+Gamma+BSSVS).  It is CONSTANT across a reattach (trait params unchanged) ⇒ cancels in EXACT
    // arithmetic, but NOT through the K-trial `logSumExp` (`logSumExp(w+c)−logSumExp(w'+c) ≠ logSumExp(w)−
    // logSumExp(w')` in float — the Class-E non-cancellation), so it must enter EVERY trial weight's prior.
    // ⛔⛔ **RETRACTED (W6.A-9, 2026-11-27): this comment used to read "(The K=1 moves — pruneGraft/nni/SPRA
    // — cancel it exactly, so only this K-try MTM needs it.)"  That is FALSE.**  The K-trial `logSumExp` is
    // not what breaks the cancellation — `reattach_weight` puts the prior MID-fold
    // (`(lh − af) + prior + lift − mid − q`, three addends after it), so even the K=1 two-state ratio
    // `w − w_home` MOVES when the same constant is added to both priors.  ✔ MEASURED over 200 000 randomised
    // f64 trials in that exact six-term shape: 42.3% of cases differ, worst |Δ| 9.1e-13.  The four K=1
    // weight priors (pruneGraft / nni / SPRA / slideNode) now fold `trait_prior` too.
    // `trait_prior` is history-independent, so one constant serves all four weight priors.  CO-2: the MutSel
    // owner prior (factorOverride) is ALSO history-independent ⇒ folds in the same way (Class-E).  trait=0 for
    // a MutSel chain ⇒ the trait+mutsel sum order is moot.
    // ★★ I8b — CLOSED.  The deferral that stood here said: *"the owner-const-before-bl #83 ORDERING is
    // STILL DEFERRED-BY-NAME and NOT closed by W6.A-9; this fold is `engine_prior(…, bl, …) + (T + owner)`
    // where `full_prior_from_param` is `E(no bl) + owner + bl + T`, and no gate runs a bl-prior with a
    // topology move, so the discrepancy is unmeasured rather than known-benign."*  It is now the SAME fold:
    // the weight prior IS `full_prior_from_param`, so the ordering question cannot be asked twice.
    // ⚠ The deferral's own caveat was right and is worth keeping: *unmeasured, not known-benign*.  ✔ Five
    // native-vs-TS configs with the weight fold non-vacuously exercised were byte-identical BEFORE the fix,
    // so this closes a faithfulness gap rather than repairing a measured wrong answer.
    let prior_hist = full_prior_from_param(prior_terms, bl_prior_rate, history, None);

    // useFastLogSub (ts/mcmc-runner.ts): single-class + realign (always here) + K≥kStar(b), b=branch
    // count.  When on, the reattach WEIGHT logLHPrime is scored via the carried-CLV up-down peel — built
    // ONCE for the (j,x) prune (candidate-invariant across the K tries) — matching the runner bit-for-bit.
    // Off (mixture, or K<kStar) ⇒ None ⇒ the exact full peel (byte-identical to before).  A None scorer
    // (j not degree-3 ⇒ new() fails) also falls back to the exact peel, matching TS's null-scorer path.
    // Two DISTINCT gates (ts/mcmc-runner.ts): `use_edge_peel` = the realign-PROPOSAL edge peel (TS
    // `usePeel`, line 3068 — gated on subIsSingleClass ONLY, so ON for a single-class override like GY94);
    // `use_fast_logsub` = the WEIGHT logLHPrime carried-CLV shortcut (TS `useFastLogSub`, line 3141 — ALSO
    // requires `factorOverrides.size == 0` ⇒ OFF for GY94, which then scores logLHPrime via the exact full
    // peel over the CURRENT-ω override `q`).  Conflating them (the pre-GY94 `use_fast`) would peel the
    // emission over the current ω, not the base `scorer_q`.
    // §X2 DECOUPLING: the two fast paths share the base gate `single-class && K≥kStar` but have INDEPENDENT
    // extra conjuncts.  TS forces the realign-PROPOSAL edge peel (`usePeel`) OFF when a minimal-pins envelope
    // is active (buildMinimalEnv !== undefined, mcmc-runner.ts:3068) but KEEPS the WEIGHT carried-CLV shortcut
    // (`useFastLogSub`, :3141) ON — so they must NOT be derived from each other, else the weight logLHPrime
    // wrongly switches to the exact peel under minimal and diverges.
    // INC-O2 forward-peel C·A: the FORWARD edge peel (`use_edge_peel`, `midpoint_seqm_edge_peel`) now runs
    // under a rate MIXTURE too — the peel is block-diagonal C·A, probe-gated bit-identical (~1e-15) to the
    // exact `log_history_root_pswm` (`midpoint_edge_peel_matches_root_pswm_under_mixture`), so it is gated
    // only on the crossover `enough`, NOT on single-class.  Mirrors TS `usePeel` (drops subIsSingleClass).
    // (The BMTR BATCH forward peel — this file's whole-tree path / TS `usePeelBatch` — stays single-class
    // pending its own increment; `use_fast_logsub` already ran on mixtures since O3a-perf Part 2.)
    let enough = k_tries >= k_star(history.tree.len());
    let use_edge_peel = enough && !minimal_realign_envelope;
    // TS `useFastLogSub` (mcmc-runner.ts:3141) gates on `factorOverrides.size === 0` — ANY factor override
    // (sub via GY94, OR the indel-pairhmm override of MixFrag/Electric Monk) forces the exact peel.  So
    // disable the carried-CLV weight shortcut whenever the indel factor is an override, matching TS.  NOT
    // gated on minimal_realign_envelope (unlike use_edge_peel).
    // §A5: TS gates `useFastLogSub` on `factorOverrides.size === 0` (mcmc-runner.ts:3143) — and the
    // trait-CTMC DATA factor lives in `factorOverrides` (keyed 'trait-ctmc', mcmc.ts:1114).  So a trait
    // factor DISABLES the carried-CLV weight fast path in TS (it falls to the full `logTarget` peel); the
    // engine must match (else the weight's substitution term is the carried-CLV score, ~1 ULP off the full
    // peel — invisible without trait, since BOTH tiers take the fast path, but exposed once trait flips TS
    // to the full peel).  `gy94`/`indel_factor` already cover the sub/indel overrides; add the trait one.
    // C2a: TS additionally gates `useFastLogSub` on `(temperature ?? 1)===1 && (temperatureSub ?? 1)===1 &&
    // (temperatureIndel ?? 1)===1` (mcmc-runner.ts:3141-3144) — ANY tempered rung disables the carried-CLV
    // weight shortcut and routes `logLHPrime` through the full (tempered) peel.  The carried-CLV fast peel is
    // ~1 ULP off the exact peel, so under T≠1 the engine MUST take the exact `log_sub_history_mix` branch too
    // (now result-level-tempered by `temper_logsub`), else a ~1e-14 weight canary vs TS.
    // T2.2 `--final-target`: the weight target (`q`) differs from the proposal (`scorer_q`), so the
    // carried-CLV reattach-weight shortcut (~1 ULP off the exact peel) must be OFF — TS `useFastLogSub`
    // is `false` whenever `config.finalTarget` is set (mcmc-runner.ts).
    let use_fast_logsub = enough && weight_fast_logsub_allowed(ctx, mutsel, raser);
    // A1: reuse the shared base Rc (likelihood attach already built it) or build it here (uniform + fast).
    let fwd_scorer: Option<CarriedClvScorer> = if use_fast_logsub {
        let base = history_rc.clone().unwrap_or_else(|| Rc::new(history.clone()));
        CarriedClvScorer::new(base, j, x, spaces.target().sub())
    } else { None };

    // ── K forward trials: undated wrapper (l_lm + logNormal-multiplier pendant) → realign forward.
    // INC-O2b: the base-history weight target is invariant across the K tries → hoist it (one whole-tree
    // peel instead of K).  INC-O2d: ditto the fwd-split + reverse-density edge-peel SWEEPS (the ~80% cost) —
    // ONE cell pair for the whole forward loop (the sweeps depend only on the fixed base + prune, not u).
    // ★ PARITY: ~97 % of topology attempts are REJECTED, and a rejected attempt leaves `*history`
    // byte-identical (it is assigned only inside `if accepted`), so this full-tree peel would recompute a
    // bit-identical number.  ✔ MEASURED: ~665 of the 3,206 column peels per attempt (~7.5 % of an attempt).
    // ⚠ Only reattachMtm is wired; `time_valid_slide_move`'s identical line (below) is Mode-2 and is left
    // alone deliberately — it would need its own invalidation reasoning about the dated state.
    let base_llh_fwd = match *base_memo {
        Some(v) => v,
        None => {
            let v = history_weight_target(history, spaces.target(), indel_factor, trait_ref);
            *base_memo = Some(v);
            v
        }
    };
    let (mut rfwd_pc0, mut rfwd_pc1): (Option<EdgePeelByContent>, Option<EdgePeelByContent>) = (None, None);
    let mut fwd: Vec<(f64, f64, PgaBreakdown)> = Vec::with_capacity(k_tries);
    for _ in 0..k_tries {
        let len_ln = *history.branch_length.get(&make_branch_key(l, n)).unwrap();
        let len_pend = *history.branch_length.get(&make_branch_key(j, x)).unwrap();
        let len_merge = *history.branch_length.get(&make_branch_key(i, j)).unwrap()
            + *history.branch_length.get(&make_branch_key(j, k)).unwrap();
        let l_lm = child.random() * len_ln;
        let l_mx = log_normal_multiplier_sample(&mut || child.random(), len_pend, pendant_sigma);
        let log_q = log_normal_multiplier_log_density(l_mx, len_pend, pendant_sigma) - len_ln.dln();
        let log_q_tilde = log_normal_multiplier_log_density(len_pend, l_mx, pendant_sigma) - len_merge.dln();
        let bd = prune_graft_align_forward(child, i, j, x, l, n, history, l_lm, l_mx, lambda, mu, r_frag, caps, fwd_scorer.as_ref(), use_edge_peel, spaces, None, indel_factor, band_width, minimal_realign_envelope, minimal_env_flank_erode, trait_ref, base_llh_fwd, &mut rfwd_pc0, &mut rfwd_pc1);
        let prior_prime = if bd.valid { full_prior_from_param(prior_terms, bl_prior_rate, &bd.h_prime, None) } else { 0.0 };
        let (log_w, log_w_home) = reattach_weight(&bd, prior_prime, prior_hist, log_q, log_q_tilde);
        fwd.push((log_w, log_w_home, bd));
    }
    let log_ws: Vec<f64> = fwd.iter().map(|f| f.0).collect();
    let log_zf = log_sum_exp(&log_ws);
    if !log_zf.is_finite() {
        return (MT, NEG_INF, false); // rejectP (no select/accept draw)
    }
    // ── MTM select k* ∝ W (1 draw).
    let target_sel = child.random().dln() + log_zf;
    let mut acc = NEG_INF;
    let mut star_idx = fwd.len() - 1;
    for t in 0..fwd.len() {
        acc = log_sum_exp(&[acc, log_ws[t]]);
        if acc >= target_sel {
            star_idx = t;
            break;
        }
    }
    if !fwd[star_idx].2.valid {
        return (MT, NEG_INF, false); // star invalid: select consumed, no accept draw
    }
    let star_log_w_home = fwd[star_idx].1;
    let h_prime = fwd[star_idx].2.h_prime.clone();
    // A1: the proposed state is scored by the reverse-selection scorer (attach) + the reverse weight scorer,
    // both pruning (j,x) in h_prime.  Share one Rc across them (h_prime itself stays owned for the reverse
    // trials + accept materialization).  Built iff a scorer consumes it ⇒ non-regressing.
    let hprime_rc: Option<Rc<History>> =
        if attach_likelihood.is_some() || use_fast_logsub { Some(Rc::new(h_prime.clone())) } else { None };

    // ── logAttach (attachment-selection Hastings) — computed HERE, before the reverse trials, to match
    // TS `logHRContribution` (ts/mcmc-runner.ts:3529, before the reverse-trials loop at :3531).  It
    // consumes NO rng.  0 for uniform (config default); `log q(rev) − log q(fwd)` for likelihood (D3,
    // the CLI default).  A −∞ (a fwd/rev target absent from its candidate set — TS THROWS there, and
    // its throw fires before the reverse trials) ⇒ reject with no reverse-trial / accept draws.
    let log_attach = match attach_likelihood {
        Some(beta) => attach_log_hr_likelihood(history_rc.as_ref().unwrap(), hprime_rc.as_ref().unwrap(), i, j, x, k, l, n, beta, spaces.proposal(), fwd_sel.as_ref().map(|(c, ls)| (c.as_slice(), ls.as_slice()))),
        None => 0.0,
    };
    if log_attach == f64::NEG_INFINITY {
        return (MT, NEG_INF, false);
    }

    // ── Reverse reference set: home stratum (selected W̃) + K−1 reverse trials grafting x onto (i,k).
    let ik_key = make_branch_key(i, k);
    let mut neigh_r = neighbours_of(j, &h_prime.tree);
    neigh_r.sort_unstable();
    let oriented_r = match orient_gibbs_target(&h_prime.tree, j, x, &neigh_r, ik_key) {
        Some(o) => o,
        None => return (MT, NEG_INF, false), // non-orientable reverse (TS throws→reject): no accept draw
    };
    let (ir, kr, lr, nr) = oriented_r;
    let prior_hist_hp = full_prior_from_param(prior_terms, bl_prior_rate, &h_prime, None);
    // Reverse scorer: same gate, but the (j,x) prune is on h_prime (j is now the split node m, degree-3).
    // A1: reuse the shared h_prime Rc (built above whenever a scorer needs it).
    let rev_scorer: Option<CarriedClvScorer> = if use_fast_logsub {
        let base = hprime_rc.clone().unwrap_or_else(|| Rc::new(h_prime.clone()));
        CarriedClvScorer::new(base, j, x, spaces.target().sub())
    } else { None };
    // INC-O2b: the reverse base is h_prime, invariant across the (K−1) reverse tries → hoist its weight target.
    // INC-O2d: + the fwd-split (on h_prime) + reverse-density edge-peel sweeps — ONE cell pair per reverse loop.
    let base_llh_rev = history_weight_target(&h_prime, spaces.target(), indel_factor, trait_ref);
    let (mut rrev_pc0, mut rrev_pc1): (Option<EdgePeelByContent>, Option<EdgePeelByContent>) = (None, None);
    let mut ref_ws = vec![star_log_w_home];
    for _ in 0..k_tries.saturating_sub(1) {
        let len_ln_r = *h_prime.branch_length.get(&make_branch_key(lr, nr)).unwrap();
        let len_pend_r = *h_prime.branch_length.get(&make_branch_key(j, x)).unwrap();
        let len_merge_r = *h_prime.branch_length.get(&make_branch_key(ir, j)).unwrap()
            + *h_prime.branch_length.get(&make_branch_key(j, kr)).unwrap();
        let l_lm_r = child.random() * len_ln_r;
        let l_mx_r = log_normal_multiplier_sample(&mut || child.random(), len_pend_r, pendant_sigma);
        let log_q_r = log_normal_multiplier_log_density(l_mx_r, len_pend_r, pendant_sigma) - len_ln_r.dln();
        let log_q_tilde_r = log_normal_multiplier_log_density(len_pend_r, l_mx_r, pendant_sigma) - len_merge_r.dln();
        let bd_r = prune_graft_align_forward(child, ir, j, x, lr, nr, &h_prime, l_lm_r, l_mx_r, lambda, mu, r_frag, caps, rev_scorer.as_ref(), use_edge_peel, spaces, None, indel_factor, band_width, minimal_realign_envelope, minimal_env_flank_erode, trait_ref, base_llh_rev, &mut rrev_pc0, &mut rrev_pc1);
        let prior_prime_r = if bd_r.valid { full_prior_from_param(prior_terms, bl_prior_rate, &bd_r.h_prime, None) } else { 0.0 };
        let (log_w_r, _) = reattach_weight(&bd_r, prior_prime_r, prior_hist_hp, log_q_r, log_q_tilde_r);
        ref_ws.push(log_w_r);
    }
    let log_zr = log_sum_exp(&ref_ws);
    if !log_zr.is_finite() {
        return (MT, NEG_INF, false); // select consumed, no accept draw
    }
    let log_a = log_zf - log_zr + log_attach; // + hook.logHR (= 0 for the ancestral plain-hook, below)
    // §A2 INC-4: the standalone ancestral `onHistoryProposed` plain-hook — fire on the SELECTED candidate
    // `h_prime`, AFTER logZR's finite check (reject-before-hook, matching TS reattachMTMProposal
    // mcmc-runner.ts:3595→3600) and BEFORE the accept draw.  Only reachable here at K=1 (the early refusal
    // above panics on K>1 + hook, matching TS).  Consumes the SAME child rng TS's drawAncestralSeqs draws
    // (`sample_ancestral_sequences` = op-108's exact order), with current-model q/pi; hook.logHR = 0 ⇒
    // `log_a` unchanged.  `None` ⇒ no draw ⇒ byte-identical.  Adopt into the resident on accept.
    let anc_drawn = if ancestral_hook.is_some() {
        Some(sample_ancestral_sequences(&h_prime, q, pi, table, child))
    } else {
        None
    };
    let accept_draw = child.random().dln();
    let accepted = kernel_accept(accept_draw, log_a, &h_prime, &caps);
    // `--nn-log-trajectories`: record the FORWARD attachment selection.  Inert unless armed, and it
    // reads only what `propose_attachment_point_likelihood` already returned for the Lever-D reuse
    // (no rng, no re-scoring) — the reference's "pure SINK" property, which is why enabling it
    // cannot perturb the chain.  ⛔ Gated on `fwd_sel` being `Some`, i.e. on the LIKELIHOOD policy,
    // because that is the reference's own condition (`selectionSink` is filled only there).
    if let Some((cands, ls)) = fwd_sel.as_ref() {
        if let Some(ci) = cands.iter().position(|c| c.target_branch == att.target_branch) {
            record_attach_selection(MT, accepted, log_a, j, x, cands, ls, ci);
        }
    }
    if accepted {
        *history = h_prime;
        // cur_ll carries the LIKELIHOOD only; the topology logHR already scored bl_prior via reattach_weight.
        *cur_ll = engine_likelihood(history, &ctx.sub_factor(), indel_factor, table, trait_ref);
        if let (Some(slot), Some(drawn)) = (ancestral_hook, anc_drawn) {
            *slot = Some(drawn); // §A2 INC-4: adopt the redrawn ancestral slot
        }
    }
    (MT, log_a, accepted)
}

/// BMTR — batchReattachMTM (MT=116, `--weight-batch-reattach`): the branch-axis generalisation of
/// reattachMtm (`\secref{batchreattach}`).  The MTM trial set is the WHOLE candidate-branch SET of one
/// prune (j,x), not K length-tries on a single attach-chosen branch.  Reuses reattach_mtm_move's pieces
/// (the undated wrapper draws + reattach_weight + prune_graft_align_forward/prune_graft_forward) VERBATIM —
/// this fn IS reattach_mtm_move with the branch-axis loop.  EXHAUSTIVE (N≥|C|, external g inert, gFold=0)
/// or SUBSAMPLED (N<|C|, ∝g, the Z_g(H')/Z_g(H) normaliser folded into each weight).  Port of
/// `ts/mcmc-runner.ts:3287-3482` (the `if (opts.batch)` block) + the undated prune at `:2909-2920`.
/// Mode-1 only.  ★ The deferred-pendant RB variant (`--bmtr-defer-pendant`, M3b) SHIPPED 2026-12-20 and
/// is the `defer_pendant` arm below; DATED BMTR and the `usePeelBatch` forEdge sweep remain
/// DEFERRED-BY-NAME (`doc/plans/rust-port-bmtr-port-spec.md` Part 4).
/// ⚠ The reference's `pendant: 'inherited'` policy is ALSO absent here, deliberately: ✔ MEASURED, the
/// production BMTR dispatch hardcodes `{ sigma }` on BOTH tiers (`ts/moves/core-moves.ts`), so it is
/// not a CLI-reachable capability — only the reference's own DB gates drive it, and nothing in this
/// crate can reach a `MoveCtx` to pass it.  An arm here would be a parameter nothing ever sets.  `external_carried` = the carried-CLV
/// surrogate (TS `batch.external !== 'uniform'`); `beta` = TS `batch.beta ?? 0.1`; `realign` = TS
/// `opts.realign` (false ⇒ `--bmtr-no-realign`, the non-realigning pruneGraftForward path).
#[allow(clippy::too_many_arguments)]
pub(crate) fn batch_reattach_move(
    history: &mut History, cur_ll: &mut f64, child: &mut MersenneTwister,
    ctx: &MoveCtx,
    n_candidates: usize, external_carried: bool, reach: f64, realign: bool, pendant_sigma: f64, beta: f64,
    // M3b `--bmtr-defer-pendant` (`\secref{deferredpendant}`): Rao-Blackwellise the pendant — score each
    // candidate by the pendant MARGINAL instead of a sampled state path, and draw the pendant for the
    // WINNER alone after selection.  `false` ⇒ byte-identical to the sampled-pendant path.
    //
    // ⛔ TS REQUIRES `realign: true` here (`mcmc-runner.ts`: "batch.deferPendant requires realign:true"),
    // and the three substitution FAST PATHS are disabled under it (`usePeel` / `usePeelBatch` /
    // `useFastLogSub` are all `&& !deferPendant`) — their seqm shortcuts are defined against the
    // sampled-pendant forward, not the marginal one.
    defer_pendant: bool,
    mutsel: Option<&MutSelModel>, // CO-2: a MutSel factorOverride ⇒ disable the carried-CLV weight fast path + fold the Class-E owner prior
    // T2.6 symmetry with `reattach_mtm_move`: a RASER factorOverride must ALSO disable the carried-CLV
    // weight fast path (TS useFastLogSub=false).  Threaded even though `OWNER_CAPS` currently refuses
    // RASER × batchReattach (`batch_reattach: false`), so that wiring that pair later cannot re-open the
    // hole — the shared `weight_fast_logsub_allowed` then sees the truth with no signature change.
    raser: Option<&RaserModel>,
) -> (u8, f64, bool) {
    let MoveCtx { lambda, mu, r_frag, bl_prior_rate, caps, spaces, indel_factor, band_width, trait_ref, prior_terms, .. } = *ctx;
    let table = spaces.target().table();
    const MT: u8 = 116; // batchReattach move-type code
    // ★ #114: BMTR's realign seqm must use the MAX-rooted whole-tree `forEdge` peel (TS usePeelBatch), not
    // the l-rooted per-edge peel.  RAII-set the flag for the WHOLE move (fwd + reverse candidate loops); the
    // guard resets it on any exit (reject/accept/panic), so every other mover keeps the l-rooted peel.
    let _wtp = WholeTreePeelGuard::new();
    let n = n_candidates.max(1); // TS `Math.max(1, Math.floor(batch.N))`

    // ── Prune (j,x): 2 draws (TS mcmc-runner.ts:2909-2920, the batch UNDATED branch).  CANONICAL sorted
    // internal (degree≥3) nodes then sorted neighbours — content-derived for resume/ledger bit-identity.
    let nodes = get_tree_nodes(&history.tree);
    let mut internal: Vec<Node> = nodes.iter().copied().filter(|&v| degree(v, &history.tree) >= 3).collect();
    internal.sort_unstable();
    if internal.is_empty() { return (MT, NEG_INF, false); } // rejectP (0 draws)
    let j = internal[(child.random() * internal.len() as f64).floor() as usize];
    let mut nbrs0 = neighbours_of(j, &history.tree);
    nbrs0.sort_unstable();
    if nbrs0.len() < 3 { return (MT, NEG_INF, false); } // rejectP (1 draw)
    let x = nbrs0[(child.random() * nbrs0.len() as f64).floor() as usize];

    // ── Candidate SET enumeration + reach filter (TS `enumerateUndated`, :3308-3314).  Canonical
    // sorted-BranchKey order (enumerate_attachment_candidates already sorts).
    let enumerate_undated = |base: &History| -> Vec<OrientedCandidate> {
        let mut nb = neighbours_of(j, &base.tree);
        nb.sort_unstable();
        let all = enumerate_attachment_candidates(&base.tree, j, x, &nb);
        if !reach.is_finite() { return all; }
        let depths = bfs_node_depths(&base.tree, j);
        all.into_iter().filter(|c| depths.get(&c.l).copied().unwrap_or(f64::INFINITY) <= reach).collect()
    };
    let fwd_cands = enumerate_undated(history);
    if fwd_cands.is_empty() { return (MT, NEG_INF, false); } // reject (TS :3360)

    // ── External surrogate g (TS `scoreG`, :3337-3347).  carried ⇒ β·scoreEdge over the BASE params
    // (scorer_q/scorer_pi) via `candidate_logits_for_host` (which folds the degenerate-mixture exact
    // fallback = TS `gSubMulti && historyIsAttachDegenerate`); uniform ⇒ all-zeros.  Deterministic (no rng).
    let score_g = |host: &History, cands: &[OrientedCandidate]| -> Vec<f64> {
        if !external_carried { return vec![0.0; cands.len()]; }
        // A1: wrap the host in an Rc inline (BMTR is opt-in + rare, so reattach's cross-scorer Rc sharing isn't
        // worth threading here).  `Rc::new(host.clone())` is byte-identical to the scorer's former internal
        // `base.clone()` — same single deep copy ⇒ NON-regressing.
        candidate_logits_for_host(&Rc::new(host.clone()), j, x, cands, beta, spaces.proposal())
    };
    let g_fwd = score_g(history, &fwd_cands);
    let log_zg_fwd = log_sum_exp(&g_fwd);
    let exhaustive = n >= fwd_cands.len(); // TS :3363 (N >= |C|)

    // ── Fast-path gating — mirror reattach_mtm_move + TS's BATCH gates (ts/mcmc-runner.ts).  `enough_fast`
    // = N≥kStar(b) = TS `enoughTriesFast` for the batch path (:3140).  TWO fast paths, both gated on the
    // batch path N≥kStar:
    //  • use_edge_peel — the realign-PROPOSAL midpoint PSWM via the per-edge peel (TS gates the batch
    //    proposal through `usePeelBatch`'s whole-tree forEdge sweep, :3077; the engine's per-edge
    //    contentKeyedEdgePeel is BIT-IDENTICAL to that forEdge — reattach-wholetree-peel.test — so it is
    //    the faithful match, NOT the naive re-peel.  ★ The port spec's "re-peel == forEdge ⇒ use false"
    //    premise was WRONG: re-peel diverges from the edge-peel by ~5e-4 on protein-6, caught by the gate's
    //    canary.  The whole-tree amortization is a PERF tier (DEFERRED); the per-edge peel is the bit-match.)
    //  • use_fast_logsub — the WEIGHT `logLHPrime` carried-CLV scorer (TS `useFastLogSub` :3141), which
    //    DIVERGES from the full peel (~1e-12), so it MUST match TS's gate; also gated OFF under a sub/indel
    //    override (gy94/mixfrag) or a trait factor, matching TS's `factorOverrides.size==0`.
    // ⛔ TS gates all three substitution fast paths on `!deferPendant` — their `seqm` shortcuts are
    //    defined against the SAMPLED-pendant forward, which the deferred variant does not build.
    let enough_fast = !defer_pendant && n >= k_star(history.tree.len());
    // INC-O2 forward-peel C·A (Inc B): the BMTR whole-tree forward edge-peel now runs under a rate MIXTURE
    // too — `midpoint_seqm_edge_peel`'s whole-tree branch is block-diagonal C·A (same port as the l-rooted
    // branch, Inc A), so drop `sub.mix.is_trivial()`.  Pairs TS `usePeelBatch` (drops subIsSingleClass).
    let use_edge_peel = realign && enough_fast;
    // O3a-perf Part 2: the WEIGHT shortcut runs on a mixture too — base it on `realign && enough_fast`, NOT
    // `use_edge_peel` (which stays single-class for the FORWARD peel).  The override / tempering /
    // final-target half comes from the SHARED `weight_fast_logsub_allowed` (see its doc comment): this site
    // used to re-spell it and had drifted — missing `raser` and BOTH tempering conjuncts.
    let use_fast_logsub = realign && enough_fast && weight_fast_logsub_allowed(ctx, mutsel, raser);
    // The carried-CLV WEIGHT scorer is built ONCE per base and REUSED across the trial set (candidate-
    // invariant construction from (base, j, x); scoreExternalHPrime takes the candidate's (l,n)), exactly as
    // reattach_mtm_move + TS's forEdge/scoreExternalHPrime.  Reuse across DIFFERENT (l,n) is bit-safe
    // (verified: a fresh-per-candidate scorer gave byte-identical results ⇒ no RefCell state-leak).
    let fwd_scorer = if use_fast_logsub { CarriedClvScorer::new(Rc::new(history.clone()), j, x, spaces.target().sub()) } else { None };

    // ★ I8b: the trait + MutSel-owner Class-E consts used to be summed by hand HERE and added to
    // `engine_prior(...)`.  Both are registry SLOTS now (`trait_ctmc`, `sub_owner`), folded at their
    // registered positions by `full_prior_from_param` — so this site no longer decides an order.
    let prior_hist = full_prior_from_param(prior_terms, bl_prior_rate, history, None);

    // ── Trial index set (TS :3368-3370): exhaustive ⇒ 0..|C| (NO draws, g inert); subsampled ⇒ N i.i.d.
    // ∝g picks (1 pick_proportional_log draw each; a non-scorable set ⇒ bi<0 ⇒ reject before any forward).
    let trial_idx: Vec<usize> = if exhaustive {
        (0..fwd_cands.len()).collect()
    } else {
        let mut v = Vec::with_capacity(n);
        for _ in 0..n {
            let bi = pick_proportional_log(&mut || child.random(), &g_fwd);
            if bi < 0 { return (MT, NEG_INF, false); } // TS :3370 reject
            v.push(bi as usize);
        }
        v
    };

    // Shared undated wrapper + weight for one candidate `c` on `base` (the entire repeated body of the
    // forward/reverse loops; mirrors reattach_mtm_move's K-loop + TS `undatedWrapper`+`reattachWeight`).
    // Draw order per candidate: l_lm (1) then l_mx (2, Box-Muller) then the forward DP.
    let do_candidate = |child: &mut MersenneTwister, base: &History, c: &OrientedCandidate,
                        scorer: Option<&CarriedClvScorer>, prior_base: f64| -> (f64, f64, PgaBreakdown) {
        let len_ln = *base.branch_length.get(&make_branch_key(c.l, c.n)).unwrap();
        let len_pend = *base.branch_length.get(&make_branch_key(j, x)).unwrap();
        let len_merge = *base.branch_length.get(&make_branch_key(c.i, j)).unwrap()
            + *base.branch_length.get(&make_branch_key(j, c.k)).unwrap();
        let l_lm = child.random() * len_ln;
        let l_mx = log_normal_multiplier_sample(&mut || child.random(), len_pend, pendant_sigma);
        let log_q = log_normal_multiplier_log_density(l_mx, len_pend, pendant_sigma) - len_ln.dln();
        let log_q_tilde = log_normal_multiplier_log_density(len_pend, l_mx, pendant_sigma) - len_merge.dln();
        let bd = if defer_pendant {
            // M3b: the midpoint-only forward — no per-candidate pendant AlignNodes traceback and no
            // `logLHPrime` Felsenstein, because the weight below is the pendant MARGINAL.
            prune_graft_deferred_forward(child, c.i, j, x, c.l, c.n, base, l_lm, l_mx, lambda, mu, r_frag, caps, spaces, None)
        } else if realign {
            // INC-O2b: BMTR's do_candidate is called per-candidate over a per-direction `base`; the base
            // weight target is computed inline here (bit-identical, no regression vs the former per-call peel).
            // Hoisting it per-direction for BMTR is a follow-up (BMTR is not the measured default bottleneck).
            prune_graft_align_forward(child, c.i, j, x, c.l, c.n, base, l_lm, l_mx, lambda, mu, r_frag, caps, scorer, use_edge_peel, spaces, None, indel_factor, band_width, false, 0, trait_ref, history_weight_target(base, spaces.target(), indel_factor, trait_ref), &mut None, &mut None)
        } else {
            prune_graft_forward(child, c.i, j, x, c.l, c.n, base, l_lm, l_mx, spaces.target(), lambda, mu, r_frag, caps, indel_factor, trait_ref)
        };
        let prior_prime = if bd.valid { full_prior_from_param(prior_terms, bl_prior_rate, &bd.h_prime, None) } else { 0.0 };
        let (log_w, log_w_home) = if defer_pendant {
            // ★ THE SWAP: the TARGET term becomes the pendant MARGINAL on BOTH sides; the lifts, the
            // midpoint densities, `q` and the prior are UNTOUCHED (TS `mcmc-runner.ts`).  That is the
            // whole of the Rao-Blackwellisation.
            //
            // ⚠ `tgt_home` depends only on `base`, so it is the SAME value for every candidate in a
            // direction — recomputed per candidate anyway, as TS does.  It consumes no rng and is
            // deterministic, so hoisting would be bit-identical; it is left per-candidate so the two
            // tiers read the same way.
            let (tgt_fwd, tgt_home) = deferred_targets(&bd, base, j, x, l_mx, spaces, lambda, mu, r_frag, indel_factor);
            reattach_weight_with_targets(&bd, tgt_fwd, tgt_home, prior_prime, prior_base, log_q, log_q_tilde)
        } else {
            reattach_weight(&bd, prior_prime, prior_base, log_q, log_q_tilde)
        };
        (log_w, log_w_home, bd)
    };

    // ── Forward trial loop (TS :3401-3407): per trial, do_candidate then subtract the g-fold.
    let mut fwd: Vec<(f64, f64, PgaBreakdown, usize)> = Vec::with_capacity(trial_idx.len());
    for &bi in &trial_idx {
        let c = fwd_cands[bi];
        let (log_w, log_w_home, bd) = do_candidate(child, history, &c, fwd_scorer.as_ref(), prior_hist);
        let g_fold = if exhaustive { 0.0 } else { g_fwd[bi] - log_zg_fwd };
        fwd.push((log_w - g_fold, log_w_home, bd, bi)); // TS `res.logW - gFold` (exhaustive: −0 = exact)
    }
    let log_ws: Vec<f64> = fwd.iter().map(|f| f.0).collect();
    let log_zf = log_sum_exp(&log_ws);
    if !log_zf.is_finite() { return (MT, NEG_INF, false); } // TS :3410 (no select/accept draw)

    // ── MTM select ∝W (1 draw; TS :3412-3417).  star-invalid ⇒ reject (select consumed, no accept draw).
    let target_sel = child.random().dln() + log_zf;
    let mut acc = NEG_INF;
    let mut star_idx = fwd.len() - 1;
    for t in 0..fwd.len() {
        acc = log_sum_exp(&[acc, log_ws[t]]);
        if acc >= target_sel { star_idx = t; break; }
    }
    if !fwd[star_idx].2.valid { return (MT, NEG_INF, false); }
    let sc = fwd_cands[fwd[star_idx].3];
    let star_log_w_home = fwd[star_idx].1;
    let mut h_prime = fwd[star_idx].2.h_prime.clone();
    // M3b: the deferred SCORING forward left a PLACEHOLDER pendant on the winner; draw its REAL pendant
    // against its OWN sampled midpoint.  ★ This is the exact-conditional RB Gibbs step and it sits
    // OUTSIDE the MTM acceptance, which used the pendant-marginal weight — so it cannot bias the chain.
    // ⛔ It must happen HERE, before the reverse reference set: TS enumerates `revCands` on the REAL
    // `hPrime`, and the draw consumes rng between the selection and the reverse loop.
    if defer_pendant {
        h_prime = sample_deferred_winner_pendant(
            j, x, sc.l, sc.n, history, &h_prime, spaces.proposal().sub(), lambda, mu, r_frag,
            band_width, &mut || child.random(),
        );
    }
    // TS checks `isValidHistory(hPrime)` on BOTH paths at this point.
    if is_valid_history(&h_prime, false).is_err() { return (MT, NEG_INF, false); }
    let ik_key = make_branch_key(sc.i, sc.k);

    // ── Reverse reference SET (TS :3443-3472): home stratum (selected W̃ − homeGFold) + the K−1/|C|−1
    // other reverse candidates.  home_idx absent ⇒ reject (the batch analogue of reattachMtm's
    // reverse-reachability guard; select consumed, no accept draw).
    let rev_cands = enumerate_undated(&h_prime);
    let home_idx = match rev_cands.iter().position(|c| c.target_branch == ik_key) {
        Some(ix) => ix,
        None => return (MT, NEG_INF, false),
    };
    let g_rev = score_g(&h_prime, &rev_cands);
    let log_zg_rev = log_sum_exp(&g_rev);
    let home_g_fold = if exhaustive { 0.0 } else { g_rev[home_idx] - log_zg_rev };
    let prior_hist_hp = full_prior_from_param(prior_terms, bl_prior_rate, &h_prime, None);
    let rev_scorer = if use_fast_logsub { CarriedClvScorer::new(Rc::new(h_prime.clone()), j, x, spaces.target().sub()) } else { None };
    let mut ref_ws = vec![star_log_w_home - home_g_fold]; // TS :3453
    if exhaustive {
        for (ci, c) in rev_cands.iter().enumerate() {
            if ci == home_idx { continue; }
            let (log_w, _, _) = do_candidate(child, &h_prime, c, rev_scorer.as_ref(), prior_hist_hp);
            ref_ws.push(log_w); // TS :3459 (no g-fold in the exhaustive reverse set)
        }
    } else {
        for _ in 0..n.saturating_sub(1) {
            let bi = pick_proportional_log(&mut || child.random(), &g_rev);
            if bi < 0 { ref_ws.push(NEG_INF); continue; } // TS :3464
            let c = rev_cands[bi as usize];
            let (log_w, _, _) = do_candidate(child, &h_prime, &c, rev_scorer.as_ref(), prior_hist_hp);
            ref_ws.push(log_w - (g_rev[bi as usize] - log_zg_rev)); // TS :3468
        }
    }
    let log_zr = log_sum_exp(&ref_ws);
    if !log_zr.is_finite() { return (MT, NEG_INF, false); } // TS :3472 (no accept draw)

    // ── Accept min(1, ΣW/ΣW̄) (TS :3474-3481).  NO separate log_attach — BMTR folds the branch-selection
    // Hastings into each weight's g-fold.  No onHistoryProposed hook in production ⇒ hook.logHR = 0.
    let log_a = log_zf - log_zr;
    let accept_draw = child.random().dln();
    let accepted = kernel_accept(accept_draw, log_a, &h_prime, &caps);
    // `--nn-log-trajectories`: the BMTR batched counterpart of the `reattach_mtm_move` site.
    // ⛔ GATED ON `external_carried`, which is the reference's own condition
    // (`ts/mcmc-runner.ts:3635`: `opts.logTrajectory && batch.external === 'carried'`) — under the
    // UNIFORM external proposal `g` is inert, so its logits carry no selection information and the
    // reference declines to record them.
    // ⚠ The row's `logWs` is the EXTERNAL proposal `g_fwd` over `fwd_cands` and its `chosenIdx` is
    // `fwd[star_idx].3`, the index INTO `fwd_cands` — NOT `star_idx`, which indexes the trial list
    // `fwd` and would silently point at the wrong branch whenever a branch was drawn more than once.
    if external_carried {
        record_attach_selection(MT, accepted, log_a, j, x, &fwd_cands, &g_fwd, fwd[star_idx].3);
    }
    if accepted {
        *history = h_prime;
        *cur_ll = engine_likelihood(history, &ctx.sub_factor(), indel_factor, table, trait_ref);
    }
    (MT, log_a, accepted)
}

/// The dated timing wrapper (port of `ts/mcmc-runner.ts makeDatedWrapper`, ~3248-3283): for a graft of
/// x onto edge (ll,nn) with parent-side (ii,jj), draw the midpoint age t_m + two created-edge clock rates
/// (ρ_mn, ρ_mx), inherit ρ_lm=ρ_ln / ρ_ik=ρ_ij, and return the branch lengths + the log_q/log_q_tilde
/// selection densities + the re-keyed node_times/clock_rates. Draw order (5): t_m(1), ρ_mn(2), ρ_mx(2).
#[allow(clippy::too_many_arguments)]
pub(crate) fn dated_wrapper(times: &FxHashMap<Node, f64>, rates: &FxHashMap<BranchKey, f64>, cm: f64, cs: f64, ii: Node, jj: Node, kk: Node, xx: Node, ll: Node, nn: Node, child: &mut MersenneTwister) -> (f64, f64, f64, f64, f64, f64, FxHashMap<Node, f64>, FxHashMap<BranchKey, f64>) {
    let ld = |r: f64| lognormal_log_density(r, cm, cs);
    let t_x = *times.get(&xx).unwrap();
    let t_top = times.get(&ll).unwrap().max(*times.get(&nn).unwrap());
    let t_bot = times.get(&ll).unwrap().min(*times.get(&nn).unwrap());
    let lo = t_x.max(t_bot);
    let window = t_top - lo;
    let t_m = lo + child.random() * window; // DRAW 1
    // ρ_mn/ρ_mx from the UCLN marginal exp(M+σ·N).  Use `standard_normal` (resample-until-u>0), NOT
    // `sample_normal` (the indel Box-Muller that CLAMPS u1 to 1e-300 with no resample): TS makeDatedWrapper
    // draws via `standardNormal`, and the two diverge on a u==0 first draw (~1/2^32, reachable) — both the
    // VALUE and the rng draw-count differ.  Matches the undated pendant (log_normal_multiplier_sample).
    let rho_mn = (cm + cs * standard_normal(&mut || child.random())).dexp(); // DRAWS 2,3 (resample if u≤0)
    let rho_mx = (cm + cs * standard_normal(&mut || child.random())).dexp(); // DRAWS 4,5
    let rho_lm = *rates.get(&make_branch_key(ll, nn)).unwrap(); // inherit ρ_ln
    let rho_ik = *rates.get(&make_branch_key(ii, jj)).unwrap(); // inherit ρ_ij
    let (t_ii, t_kk) = (*times.get(&ii).unwrap(), *times.get(&kk).unwrap());
    let l_lm = rho_lm * (t_top - t_m);
    let l_mn = rho_mn * (t_m - t_bot);
    let l_mx = rho_mx * (t_m - t_x);
    let l_ik = rho_ik * (t_ii.max(t_kk) - t_ii.min(t_kk));
    let window_home = t_ii.max(t_kk) - t_x.max(t_ii.min(t_kk));
    let rho_jk = *rates.get(&make_branch_key(jj, kk)).unwrap(); // present k-side
    let rho_jx = *rates.get(&make_branch_key(jj, xx)).unwrap(); // present pendant
    let log_q = (ld(rho_mn) + ld(rho_mx)) - window.dln();
    let log_q_tilde = (ld(rho_jk) + ld(rho_jx)) - window_home.dln();
    let mut new_times = times.clone();
    new_times.insert(jj, t_m);
    let mut new_rates = rates.clone();
    new_rates.remove(&make_branch_key(ii, jj));
    new_rates.remove(&make_branch_key(jj, kk));
    new_rates.remove(&make_branch_key(ll, nn));
    new_rates.insert(make_branch_key(ii, kk), rho_ik);
    new_rates.insert(make_branch_key(ll, jj), rho_lm);
    new_rates.insert(make_branch_key(jj, nn), rho_mn);
    new_rates.insert(make_branch_key(jj, xx), rho_mx);
    (l_lm, l_mx, l_mn, l_ik, log_q, log_q_tilde, new_times, new_rates)
}

/// The dated-topology move timeValidSlide (MT=55, K=1) / timeValidSlideMtm (MT=54, K=pendant_tries): the
/// DATED branch of `reattachMTMProposal` (port of `ts/mcmc-runner.ts` dated path). Mirrors
/// `reattach_mtm_move` but with the time-valid candidate enumeration + the dated wrapper + the
/// reverse-reachability guard. Carried-CLV fast paths OFF for dated (scorer=None, use_edge_peel=false);
/// the dated prior is `mode2_log_prior` (tree-prior + UCLN) over the candidate's re-keyed times/rates.
#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn time_valid_slide_move(history: &mut History, cur_ll: &mut f64, child: &mut MersenneTwister, mode2: &mut Mode2State, ctx: &MoveCtx, k_tries: usize, reach: f64, mt: u8) -> (u8, f64, bool) {
    let MoveCtx { lambda, mu, r_frag, caps, attach_likelihood, spaces, indel_factor, prior_terms, bl_prior_rate: bl_rate, band_width, trait_ref, .. } = *ctx;
    let table = spaces.target().table();
    let base = mode2.clone(); // snapshot for reads (times/rates/root/clock hyper); mutate `mode2` on accept only
    let root = base.root;
    // (1) prune node j — canonical internal non-root degree≥3 — DRAW 1.
    let mut internal: Vec<Node> = get_tree_nodes(&history.tree).into_iter().filter(|&v| v != root && degree(v, &history.tree) >= 3).collect();
    internal.sort_unstable();
    if internal.is_empty() {
        return (mt, NEG_INF, false);
    }
    let j = internal[(child.random() * internal.len() as f64).floor() as usize];
    let dir = directed_topology(&history.tree, root);
    let i = match dir.parent.get(&j) {
        Some(&p) => p,
        None => return (mt, NEG_INF, false),
    };
    let mut kids: Vec<Node> = dir.children.get(&j).cloned().unwrap_or_default();
    kids.sort_unstable();
    if kids.len() != 2 {
        return (mt, NEG_INF, false);
    }
    // (2) pruned child x — DRAW 2.
    let x = kids[(child.random() * 2.0).floor() as usize];
    let k = if kids[0] == x { kids[1] } else { kids[0] };
    let t_x = *base.node_times.get(&x).unwrap(); // ORIGINAL x age (unchanged by the graft)
    let ik_key = make_branch_key(i, k);
    // Inc 17 Extension I: the pruned subtree's leaf set (x's side when (j,x) is cut) for the monophyly
    // candidate filter, computed once + reused for the reverse set (x's subtree is unchanged by the graft).
    // Empty clades ⇒ graft_keeps_clades returns true unconditionally ⇒ the filter is inert (byte-identical).
    let clades = &base.monophyly_clades;
    let x_leaves = if clades.is_empty() { FxHashSet::default() } else { pruned_leaf_set(x, j, &history.tree) };
    // Forward candidate set on the contracted tree T' = merge(i,j,k, delete(j,x)).
    let (hist_j, _hx, _ljx) = delete_branch(history, j, x);
    let tprime = merge_branches(i, j, k, &hist_j);
    let near = |e: &TimeValidEdge, d: &FxHashMap<Node, f64>| d.get(&e.parent).copied().unwrap_or(f64::INFINITY).min(d.get(&e.child).copied().unwrap_or(f64::INFINITY));
    let depths_f = if reach.is_finite() { Some(bfs_node_depths(&history.tree, j)) } else { None };
    let fwd_set: Vec<TimeValidEdge> = time_valid_edges(&tprime.tree, &base.node_times, root, t_x).into_iter().filter(|e| e.edge != ik_key && depths_f.as_ref().is_none_or(|d| near(e, d) <= reach) && graft_keeps_clades(&tprime.tree, root, x, &x_leaves, e.parent, e.child, clades)).collect();
    if fwd_set.is_empty() {
        return (mt, NEG_INF, false);
    }
    // (3) target-edge pick — DRAW 3 (uniform, or ∝ exp(β·carried logSub) via pick_proportional_log).
    let (l, n, fwd_scores, fwd_chosen_idx) = match attach_likelihood {
        Some(beta) => {
            let scores: Vec<f64> = fwd_set.iter().map(|e| score_dated_edge_exact(history, beta, j, x, i, e.parent, e.child, spaces.proposal())).collect();
            let idx = pick_proportional_log(&mut || child.random(), &scores);
            if idx < 0 {
                return (mt, NEG_INF, false);
            }
            let e = &fwd_set[idx as usize];
            (e.parent, e.child, Some(scores), Some(idx as usize))
        }
        None => {
            let idx = ((child.random() * fwd_set.len() as f64).floor() as usize).min(fwd_set.len() - 1);
            let e = &fwd_set[idx];
            (e.parent, e.child, None, None)
        }
    };
    // ★ W6.A-9: §A5 trait prior at the CLI position (after bl), on the home AND every candidate weight.
    // ⚠ NOT "because a K-trial logSumExp does not cancel a shared addend the way a 2-state ratio does" —
    // ✔ MEASURED, a 2-state ratio does not cancel it either: the prior sits MID-fold in `reattach_weight`,
    // so `w − w_home` moves in 42.3% of randomised f64 trials (worst |Δ| 9.1e-13).  The K-count is not the
    // mechanism; the fold POSITION is.  (Class-E.)  ★ Phase 4: it now rides in the registry's
    // `trait_ctmc` slot, so this arm cannot fold it anywhere but its registered position.
    // (4) K forward trials via the dated wrapper.
    let prior_hist = full_prior_from_param(prior_terms, bl_rate, history, Some(&base));
    // INC-O2b: hoist the dated-forward base weight target (invariant across the K dated tries).  INC-O2d: + edge-peel sweeps.
    let base_llh_fwd = history_weight_target(history, spaces.target(), indel_factor, trait_ref);
    let (mut dfwd_pc0, mut dfwd_pc1): (Option<EdgePeelByContent>, Option<EdgePeelByContent>) = (None, None);
    let mut fwd: Vec<(f64, f64, PgaBreakdown)> = Vec::with_capacity(k_tries);
    let mut fwd_extras: Vec<(FxHashMap<Node, f64>, FxHashMap<BranchKey, f64>)> = Vec::with_capacity(k_tries);
    for _ in 0..k_tries {
        let (l_lm, l_mx, l_mn, l_ik, log_q, log_q_tilde, nt, nr) = dated_wrapper(&base.node_times, &base.clock_rates, base.clock_log_mean, base.clock_log_sd, i, j, k, x, l, n, child);
        let bd = prune_graft_align_forward(child, i, j, x, l, n, history, l_lm, l_mx, lambda, mu, r_frag, caps, None, false, spaces, Some((l_mn, l_ik)), indel_factor, band_width, false, 0, trait_ref, base_llh_fwd, &mut dfwd_pc0, &mut dfwd_pc1);
        let prior_prime = if bd.valid {
            let mut cm = base.clone();
            cm.node_times = nt.clone();
            cm.clock_rates = nr.clone();
            full_prior_from_param(prior_terms, bl_rate, &bd.h_prime, Some(&cm))
        } else {
            0.0
        };
        let (log_w, log_w_home) = reattach_weight(&bd, prior_prime, prior_hist, log_q, log_q_tilde);
        fwd.push((log_w, log_w_home, bd));
        fwd_extras.push((nt, nr));
    }
    let log_ws: Vec<f64> = fwd.iter().map(|f| f.0).collect();
    let log_zf = log_sum_exp(&log_ws);
    if !log_zf.is_finite() {
        return (mt, NEG_INF, false);
    }
    // (5) MTM select k* ∝ W — 1 draw (taken even at K=1).
    let target_sel = child.random().dln() + log_zf;
    let mut acc = NEG_INF;
    let mut star_idx = fwd.len() - 1;
    for t in 0..fwd.len() {
        acc = log_sum_exp(&[acc, log_ws[t]]);
        if acc >= target_sel {
            star_idx = t;
            break;
        }
    }
    if !fwd[star_idx].2.valid {
        return (mt, NEG_INF, false);
    }
    let star_log_w_home = fwd[star_idx].1;
    let h_prime = fwd[star_idx].2.h_prime.clone();
    let (new_times, new_rates) = fwd_extras[star_idx].clone();
    // (6) Reverse: orient the return target (i,k) at H'.
    let mut neigh_r = neighbours_of(j, &h_prime.tree);
    neigh_r.sort_unstable();
    let (ir, kr, lr, nr) = match orient_gibbs_target(&h_prime.tree, j, x, &neigh_r, ik_key) {
        Some(o) => o,
        None => return (mt, NEG_INF, false),
    };
    // Reverse candidate set on the reverse-contracted tree T'' = merge(l,j,n, delete(j,x) at H').
    let ln_key = make_branch_key(l, n);
    let (hp_j, _, _) = delete_branch(&h_prime, j, x);
    let t_dprime = merge_branches(l, j, n, &hp_j);
    let depths_r = if reach.is_finite() { Some(bfs_node_depths(&h_prime.tree, j)) } else { None };
    let rev_set: Vec<TimeValidEdge> = time_valid_edges(&t_dprime.tree, &new_times, root, t_x).into_iter().filter(|e| e.edge != ln_key && depths_r.as_ref().is_none_or(|d| near(e, d) <= reach) && graft_keeps_clades(&t_dprime.tree, root, x, &x_leaves, e.parent, e.child, clades)).collect();
    // THE reverse-reachability GUARD: the reverse move must be able to return to (i,k).
    if !rev_set.iter().any(|e| e.edge == ik_key) {
        return (mt, NEG_INF, false);
    }
    // (7) logAttach (no rng): uniform count ratio, or the likelihood importance-selection ratio.
    let log_attach = match attach_likelihood {
        Some(beta) => {
            let rev_scores: Vec<f64> = rev_set.iter().map(|e| score_dated_edge_exact(&h_prime, beta, j, x, ir, e.parent, e.child, spaces.proposal())).collect();
            let ik_rev_idx = rev_set.iter().position(|e| e.edge == ik_key).unwrap();
            selection_log_q(&rev_scores, ik_rev_idx) - selection_log_q(fwd_scores.as_ref().unwrap(), fwd_chosen_idx.unwrap())
        }
        None => (fwd_set.len() as f64).dln() - (rev_set.len() as f64).dln(),
    };
    if log_attach == f64::NEG_INFINITY {
        return (mt, NEG_INF, false);
    }
    // (8) Reverse reference set: home stratum + (K−1) reverse trials grafting x onto (i,k) at H'.
    let mut prior_hp = base.clone();
    prior_hp.node_times = new_times.clone();
    prior_hp.clock_rates = new_rates.clone();
    let prior_hist_hp = full_prior_from_param(prior_terms, bl_rate, &h_prime, Some(&prior_hp));
    // INC-O2b: hoist the dated-reverse base weight target (invariant across the K−1 reverse tries).  INC-O2d: + sweeps.
    let base_llh_rev = history_weight_target(&h_prime, spaces.target(), indel_factor, trait_ref);
    let (mut drev_pc0, mut drev_pc1): (Option<EdgePeelByContent>, Option<EdgePeelByContent>) = (None, None);
    let mut ref_ws = vec![star_log_w_home];
    for _ in 0..k_tries.saturating_sub(1) {
        let (l_lm_r, l_mx_r, l_mn_r, l_ik_r, log_q_r, log_q_tilde_r, ntr, nrr) = dated_wrapper(&new_times, &new_rates, base.clock_log_mean, base.clock_log_sd, ir, j, kr, x, lr, nr, child);
        let bd_r = prune_graft_align_forward(child, ir, j, x, lr, nr, &h_prime, l_lm_r, l_mx_r, lambda, mu, r_frag, caps, None, false, spaces, Some((l_mn_r, l_ik_r)), indel_factor, band_width, false, 0, trait_ref, base_llh_rev, &mut drev_pc0, &mut drev_pc1);
        let prior_prime_r = if bd_r.valid {
            let mut cm = base.clone();
            cm.node_times = ntr;
            cm.clock_rates = nrr;
            full_prior_from_param(prior_terms, bl_rate, &bd_r.h_prime, Some(&cm))
        } else {
            0.0
        };
        let (log_w_r, _) = reattach_weight(&bd_r, prior_prime_r, prior_hist_hp, log_q_r, log_q_tilde_r);
        ref_ws.push(log_w_r);
    }
    let log_zr = log_sum_exp(&ref_ws);
    if !log_zr.is_finite() {
        return (mt, NEG_INF, false);
    }
    let log_a = log_zf - log_zr + log_attach; // dated hook logHR = 0 (onHistoryProposed refused)
    let accept_draw = child.random().dln();
    let accepted = kernel_accept(accept_draw, log_a, &h_prime, &caps);
    if accepted {
        *history = h_prime;
        mode2.node_times = new_times;
        mode2.clock_rates = new_rates;
        // ⛔ NO blanket `derive_branch_lengths_into` here — and that absence is LOAD-BEARING, not an
        // omission.  This arm used to re-derive EVERY branch from (times, rates) on accept; TS does NOT.
        // TS's dated reattach returns `proposedExtra: star.extra` + `hPrime`, and the runner's accept path
        // re-derives nothing in Mode-2 (`ts/mcmc-runner.ts`: the `tree.branchLengths` mirror refresh is
        // gated to `treeMode === 'mode1'`); only the time-tree TERM-OPS re-derive, "on every proposal",
        // which `with_mode2_bl_proposal` already mirrors exactly.  So `h_prime` carries the FOUR changed
        // edges at the dated wrapper's own `l_lm`/`l_mx`/`l_mn`/`l_ik` products, and every unchanged edge
        // keeps the value its last writer left.
        //
        // ★ MEASURED CANARY this closes (the surviving 1-ULP dated residual, finally localised): an
        // ALIGN move in Mode-2 rewrites the lengths it re-splits as `(l_a + l_b) − l_a`, which is up to a
        // few ULP off the exact product; TS keeps that, while the blanket re-derive silently "repaired" it
        // on the next dated-topology accept.  The visible symptom was a transient ~1-ULP difference in ONE
        // leaf's output branch length that HEALED at the next Mode-2 term-op accept (bisected to the
        // iteration: seed 11, dated MTM accepts at 150 ⇒ divergence, upDown accepts at 152 ⇒ gone).
        // ★ PLAN CORRECTION: this was recorded as a RASER-specific blocker.  It is NOT — it reproduces on
        // a PLAIN `--time-tree` chain with no owner at all (seed 11 @150 iters, seed 42 @240), i.e. it was
        // a live faithfulness defect in an ALREADY-SHIPPED config, and `native-cli-timevalid-slide.test.ts`
        // passed only because 80 iterations happens to fall outside a transient window.
        *cur_ll = engine_likelihood(history, &ctx.sub_factor(), indel_factor, table, trait_ref);
    }
    (mt, log_a, accepted)
}

/// Port of `scoreDatedEdge` (ts/mcmc-runner.ts:2850): `β·scoreCarriedEdgeSub` — the EXACT per-edge carried
/// logSub `β·log_sub_history_mix(build_carried_hprime(ci,j,x,l,n, host, 0.5·ℓ_ln, ℓ_jx))`.  The DATED
/// attach ALWAYS uses the exact carried logSub (NOT the `score_edge` up-down peel that Mode-1 reattach
/// uses) — matching TS `scoreDatedEdge`; the peel and the exact score differ by ~1e-14, which the exact-0
/// gate on the likelihood-attach variant catches.  `ci` = the candidate's `i` (prune parent forward, the
/// reverse-oriented `ir` for the reverse set).  Non-finite / missing lengths ⇒ −∞ (unscorable edge).
#[allow(clippy::too_many_arguments)]
/// ★ B3 step 2 — takes a [`ProposalSpace`]: this is the Mode-2 dated ATTACH scorer (the exact carried
/// edge sub-score), peeled over the PROPOSAL generator.  Handing it the TARGET space is now a compile
/// error — that mis-wire is the measured `felsenstein_probspace.rs` "len is 140 but the index is 140"
/// panic (the last of 7 nodes' 20-wide CLV slices at `6·20 + 20`, i.e. RASER's m·A table lighting state
/// 20 into a base-A peel).
pub(crate) fn score_dated_edge_exact(host: &History, beta: f64, j: Node, x: Node, ci: Node, cl: Node, cn: Node,
    space: ProposalSpace) -> f64 {
    let l_ln = match host.branch_length.get(&make_branch_key(cl, cn)) { Some(&v) => v, None => return f64::NEG_INFINITY };
    let l_jx = match host.branch_length.get(&make_branch_key(j, x)) { Some(&v) => v, None => return f64::NEG_INFINITY };
    match build_carried_hprime(ci, j, x, cl, cn, host, 0.5 * l_ln, l_jx) {
        Some(hp) => { let s = log_sub_history_space(&hp, space.sub()); if s.is_finite() { beta * s } else { f64::NEG_INFINITY } }
        None => f64::NEG_INFINITY,
    }
}

/// DIAGNOSTIC (task #36): dump build_felsenstein_params for cell-by-cell comparison vs TS
/// precomputeFelsensteinParams — postorder, per-node children, and the log-branch matrix per child.
pub fn engine_felsenstein_params_dbg(d: &HistoryData, root: Node, q_row_major: &[f64], pi: &[f64]) -> String {
    fn jf(x: f64) -> String { if x.is_finite() { format!("{}", x) } else { "null".to_string() } }
    let h = History::from_data(d);
    let (params, _) = build_felsenstein_params(&h, root, q_row_major, pi, &ObsTable::default());
    let post: Vec<String> = params.postorder.iter().map(|n| n.to_string()).collect();
    let children: Vec<String> = params.children_of.iter().enumerate()
        .filter(|(_, kids)| !kids.is_empty())
        .map(|(n, kids)| format!("[{},[{}]]", n, kids.iter().map(|k| k.to_string()).collect::<Vec<_>>().join(",")))
        .collect();
    // log-branch matrix per child node (flat a*a), only for nodes that have one.
    let lbm: Vec<String> = params.log_branch_matrix_per_child.iter().enumerate()
        .filter(|(_, m)| !m.is_empty())
        .map(|(c, m)| format!("[{},[{}]]", c, m.iter().map(|&x| jf(x)).collect::<Vec<_>>().join(",")))
        .collect();
    format!("{{\"postorder\":[{}],\"children\":[{}],\"logbranch\":[{}]}}",
        post.join(","), children.join(","), lbm.join(","))
}

/// DIAGNOSTIC (task #36): node-profile peel `log_history_root_pswm` as JSON `[[row..]..]` with `-inf`→`null`
/// (the pre-existing `engine_log_history_root_pswm` uses serde which can't serialize non-finite floats).
/// Single-class; for cell-by-cell parity vs TS `logHistoryRootPSWM`.
pub fn engine_log_history_root_pswm_dbg(d: &HistoryData, root: Node, q_row_major: &[f64], pi: &[f64]) -> String {
    fn jf(x: f64) -> String { if x.is_finite() { format!("{}", x) } else { "null".to_string() } }
    let prof = log_history_root_pswm(&History::from_data(d), root, SubSpace::new(q_row_major, pi, MixtureCfg::trivial(), &ObsTable::default()));
    let rows: Vec<String> = prof.iter().map(|r| format!("[{}]", r.iter().map(|&x| jf(x)).collect::<Vec<_>>().join(","))).collect();
    format!("[{}]", rows.join(","))
}


// ============================================================================
// NNI / NNIA — nearest-neighbour interchange (the symmetric `attach:'nn'` policy).
// Port of `enumerateNNIMoves` + `nnAttachmentProposal` (ts/mcmc-runner.ts:459-515) driving
// `reattachMTMProposal {K:1, pendant:'inherited', attach:'nn'}` (ts/moves/core-moves.ts:318-342).
// NNI (MT=10) = the non-realigning forward (prune_graft_forward); NNIA (MT=11) = the realigning
// forward (prune_graft_align_forward).  Both are the `prune_graft_move` structure (K=1, inherited
// pendant, logZR = the reattach_weight home stratum) with the 3-draw uniform attachment REPLACED by
// the ONE-draw NNI-index pick, and logAttach = 0 by the 2(n−3) count invariance (reject on a count
// mismatch — TS `nnAttachmentProposal.logHRContribution` THROWS there, unreachable on a valid binary
// tree).  Distinct from SPR: an edge-first enumeration, NOT a distance-1 filter of the SPR candidate
// set (the `nniOnly` path was removed upstream).
//
// SCOPE (rust-port.md §15): NNIA is ported at the FULL-envelope corner
// (realignOnlyWhenNecessary=false, minimalRealignEnvelope=false).  The NNIA CLI defaults
// (`realignOnlyWhenNecessary ?? true`, F2.10) are a SHARED mechanism (also SPRA) — DEFERRED-BY-NAME,
// like reattachMtm's own non-default options.  NNI (non-realigning) has no such flag ⇒ fully
// CLI-default-faithful.

/// Port of `enumerateNNIMoves` (ts/mcmc-runner.ts:459): the 2(n−3) nearest-neighbour interchanges of
/// a binary tree — edge-first, CANONICAL.  For each INTERNAL edge (a,b) (BOTH endpoints degree≥3),
/// prune a's smallest non-b neighbour `x`, and graft onto each of b's non-a neighbours, oriented via
/// the shared `orient_gibbs_target`.  Canonical sorts (branch key; a's + b's neighbour lists) make
/// the output + the `x` pick a pure function of tree CONTENT (resume-safe; [[checkpoint-resume-safety-class]]).
pub(crate) fn enumerate_nni_moves(tree: &Tree) -> Vec<AttachmentPoint> {
    let mut ordered: Vec<BranchKey> = tree.iter().copied().collect();
    ordered.sort_unstable();
    let mut out = Vec::new();
    for bk in ordered {
        let (a, b) = parse_branch(bk);
        if degree(a, tree) < 3 || degree(b, tree) < 3 {
            continue; // internal edge only (both endpoints internal)
        }
        let mut a_nbrs = neighbours_of(a, tree);
        a_nbrs.sort_unstable();
        let x = match a_nbrs.iter().copied().find(|&z| z != b) {
            Some(x) => x, // canonical smallest neighbour of a other than b
            None => continue,
        };
        let mut b_nbrs = neighbours_of(b, tree);
        b_nbrs.sort_unstable();
        for ntar in b_nbrs {
            if ntar == a {
                continue; // b's two non-a neighbours = the two interchanges
            }
            let target = make_branch_key(b, ntar);
            if let Some((i, k, l, n)) = orient_gibbs_target(tree, a, x, &a_nbrs, target) {
                out.push(AttachmentPoint { j: a, x, i, k, l, n, target_branch: target });
            }
        }
    }
    out
}

/// Port of `nnAttachmentProposal.sample` (ts/mcmc-runner.ts:498): draw ONE of the enumerated
/// interchanges uniformly — a SINGLE rng draw (vs uniform SPR's 3).  `None` (no draw) when the tree
/// has no interchange (e.g. a degree-2 root separates the internal nodes ⇒ no both-degree-3 edge).
pub(crate) fn propose_nni_point<R: FnMut() -> f64>(rng: &mut R, history: &History) -> Option<AttachmentPoint> {
    let moves = enumerate_nni_moves(&history.tree);
    if moves.is_empty() {
        return None;
    }
    let idx = (rng() * moves.len() as f64).floor() as usize;
    Some(moves[idx])
}

/// Port of `allMatchesPersistent` (ts/mcmc-runner.ts:152, F2.10 Part 1): is the realign UNNECESSARY?
/// TRUE iff EVERY pendant `j↔x` match has its x-residue ALSO matched to the near endpoint `e` of the
/// target edge (l,n) — i.e. x's homology carries through `e` unchanged, so the non-realigning forward
/// reproduces the same MSA and a realign does no new work.  Vacuously true for an empty pendant.  A pure
/// (no-rng) function of the INVARIANT attachment `{j,x,l,n}` — the direction-symmetry requirement.  A
/// boolean count-equality over `build_msa`+`get_pair` (already validated) ⇒ matches TS regardless of any
/// float ULP.  DB-safe to act on: PG/NNI are DB-validated ⇒ a downgrade adds no acceptance math (an
/// over-eager predicate is at worst a mixing regression, never a correctness bug).
pub(crate) fn all_matches_persistent(history: &History, j: Node, x: Node, l: Node, n: Node) -> bool {
    let (e, _f) = near_far_endpoints(&history.tree, x, l, n);
    let root = canonical_root(&history.tree);
    let dir = directed_topology(&history.tree, root);
    let post = crate::tree::postorder_from_dir(&dir, root);
    let msa = build_msa(history, root, &dir, &post);
    let a_jx = get_pair(&msa, j, x); // pendant matches [p_j, p_x]
    let a_ex = get_pair(&msa, e, x); // x's homology to the near endpoint [p_e, p_x]
    let x_matched_to_e: FxHashSet<usize> = a_ex.iter().map(|p| p[1]).collect();
    let persistent = a_jx.iter().filter(|p| x_matched_to_e.contains(&p[1])).count();
    persistent == a_jx.len()
}

/// NNI (MT=10, realign=false) / NNIA (MT=11, realign=true): `prune_graft_move` with the 1-draw NNI
/// attachment + count-invariant logAttach.  Child-rng order: NNI-index(1) → wrapper l_lm(1) →
/// prune_graft[_align]_forward(internal) → MTM select(1) → accept(1).  Inherited pendant.
/// `realign_only_when_necessary` (F2.10 Part 1, NNIA CLI default TRUE): when set + realigning + the
/// pendant homology is fully cross-topology-persistent, DOWNGRADE this move's forward to the
/// non-realigning `prune_graft_forward` (NNIA→NNI) — DB-safe (PG/NNI validated), rng-relevant (the two
/// forwards consume different draws), decided with NO rng before the wrapper (matching TS :2971).
#[allow(clippy::too_many_arguments)]
pub(crate) fn nni_move_impl(
    history: &mut History, cur_ll: &mut f64, child: &mut MersenneTwister,
    // `q`/`pi` = RESIDENT generator (accept scoring); `prop_q`/`prop_pi` = BASE params.sub (the realign
    // PROPOSAL emission) — for a factor-OVERRIDE owner (GY94/MutSel) these DIFFER once ω/κ/fitness drift
    // off the base (#90A: NNIA was the ONE realign mover #89A left un-threaded; the other six movers +
    // reattach_mtm all already take prop_q/prop_pi and TS pruneGraftAlignForward scores the proposal over
    // params.sub, mcmc-runner.ts:3160).  For non-override / +I/+Γ chains prop_q == q ⇒ byte-identical.
    ctx: &MoveCtx,
    realign: bool,
    realign_only_when_necessary: bool,
    minimal_realign_envelope: bool, // §X2 (false ⇒ byte-identical)
    // §X2 FAITHFULNESS: TS nniAlign (core-moves.ts:329) + SPRA (:187) pass `minimalRealignEnvelope`
    // to reattachMTMProposal but NEVER `minimalEnvFlankErode` ⇒ their realign forward reads
    // `opts.minimalEnvFlankErode ?? 0` = 0 ALWAYS.  Only reattachMtm (:260) threads it.  So this
    // param is ignored here and flank_erode is hardcoded 0 at the forward call (guard-inside so no
    // caller can diverge); reattach_mtm_move keeps the live global.
    _minimal_env_flank_erode: usize,
) -> (u8, f64, bool) {
    let MoveCtx { lambda, mu, r_frag, bl_prior_rate, caps, spaces, prior_terms, indel_factor, band_width, trait_ref, .. } = *ctx;
    let table = spaces.target().table();
    let mt: u8 = if realign { 11 } else { 10 }; // move identity (unchanged by any downgrade)
    // 1. NNI attachment — ONE child draw over the 2(n−3) interchanges (nnAttachmentProposal.sample).
    let att = match propose_nni_point(&mut || child.random(), history) {
        Some(a) => a,
        None => return (mt, NEG_INF, false), // no interchange ⇒ rejectP (no wrapper/forward/select/accept)
    };
    let (i, j, x, k, l, n) = (att.i, att.j, att.x, att.k, att.l, att.n);
    // F2.10 Part 1 downgrade (no rng): NNIA→NNI when the realign is unnecessary.  `mt` stays 11.
    let use_realign =
        realign && !(realign_only_when_necessary && all_matches_persistent(history, j, x, l, n));
    // 2. undated wrapper, inherited pendant: l_lm = rng()·lenLn (1 draw), l_mx = lenJx (no draw).
    let len_ln = *history.branch_length.get(&make_branch_key(l, n)).unwrap();
    let len_jx = *history.branch_length.get(&make_branch_key(j, x)).unwrap();
    let len_ik = *history.branch_length.get(&make_branch_key(i, j)).unwrap()
        + *history.branch_length.get(&make_branch_key(j, k)).unwrap();
    let l_lm = child.random() * len_ln;
    let l_mx = len_jx;
    let log_q = -(len_ln.dln()); // inherited pendant ⇒ q(l_mx)=0
    let log_q_tilde = -(len_ik.dln());
    // 3. forward breakdown — realigning (NNIA, not downgraded) vs non-realigning (NNI, or NNIA downgraded).
    let bd = if use_realign {
        // NNIA is K=1 ⇒ never K≥kStar ⇒ the runner's useFastLogSub is off ⇒ exact peel (None).
        prune_graft_align_forward(child, i, j, x, l, n, history, l_lm, l_mx, lambda, mu, r_frag, caps, None, false, spaces, None, indel_factor, band_width, minimal_realign_envelope, 0, trait_ref, history_weight_target(history, spaces.target(), indel_factor, trait_ref), &mut None, &mut None)
    } else {
        prune_graft_forward(child, i, j, x, l, n, history, l_lm, l_mx, spaces.target(), lambda, mu, r_frag, caps, indel_factor, trait_ref)
    };
    // ★★ I8b — the reattach WEIGHT prior is THE registry fold.  TS's weight prior is
    // `undatedPriorOf(h) = priorLogProb(h)` (`mcmc-runner.ts:3393`), i.e. the FULL flat `sumPrior`, so
    // the weight must carry EVERY registered term at its registered position — which is exactly what
    // `full_prior_from_param` does.
    // ⛔ This site used to be `engine_prior(…, bl folded IN, …) + (trait_prior + owner_prior_const)`:
    // a DIFFERENT grouping from the accept path's (8.5 % of randomised f64 trials move, worst 4.55e-13)
    // AND missing the `mixfragSampling` and `mixdom` slots entirely.  Those two are constant across a
    // topology move, so they cancel analytically and NOT in f64 — the prior sits MID-fold in
    // `reattach_weight` (`(lh − af) + prior + lift − mid − q`), with three addends after it, so adding
    // the same constant to BOTH priors does NOT leave `w − w_home` unchanged (✔ MEASURED over 200 000
    // randomised f64 trials in that exact six-term shape: 42.3 % move, worst 9.1e-13).
    // ⚠ That omission was real but UNDEMONSTRATED as a live divergence: ✔ five native-vs-TS configs with
    // the weight fold non-vacuously exercised beside a non-degenerate F=4 mixfrag mixture
    // (`reattachMtm 24/76`, `pruneGraft 26/80`) were byte-identical BEFORE this fix.  It is a
    // faithfulness fix, not a repair of a measured wrong answer — say which when citing it.
    let prior_prime = if bd.valid { full_prior_from_param(prior_terms, bl_prior_rate, &bd.h_prime, None) } else { 0.0 };
    let prior_hist = full_prior_from_param(prior_terms, bl_prior_rate, history, None);
    let (log_w, log_w_home) = reattach_weight(&bd, prior_prime, prior_hist, log_q, log_q_tilde);
    let log_zf = log_w;
    if !log_zf.is_finite() {
        return (mt, NEG_INF, false); // no select/accept draw
    }
    // 4. MTM select k* ∝ W (K=1 ⇒ index 0) — 1 draw (consumed even though forced).
    let _target_sel = child.random().dln() + log_zf;
    let log_zr = log_w_home;
    if !log_zr.is_finite() {
        return (mt, NEG_INF, false); // select consumed, no accept draw
    }
    // 4b. logAttach = 0 by the 2(n−3) count invariance; reject on a count mismatch (no rng) — TS
    //     nnAttachmentProposal.logHRContribution THROWS there (unreachable on a valid binary NNI).
    if enumerate_nni_moves(&history.tree).len() != enumerate_nni_moves(&bd.h_prime.tree).len() {
        return (mt, NEG_INF, false);
    }
    let log_a = log_zf - log_zr; // + logAttach(=0) + hook(=0)
    // 5. accept — 1 draw, then the post-accept length-cap flip.
    let accept_draw = child.random().dln();
    let accepted = kernel_accept(accept_draw, log_a, &bd.h_prime, &caps);
    if accepted {
        *history = bd.h_prime;
        // cur_ll carries the LIKELIHOOD only; the topology logHR already scored bl_prior via reattach_weight.
        *cur_ll = engine_likelihood(history, &ctx.sub_factor(), indel_factor, table, trait_ref);
    }
    (mt, log_a, accepted)
}

/// \secref{cat-topology} — the `tkfdpTopology` move (MT = 118), CAT variant: co-sample the TREE
/// jointly with the alignment and the DP site-class partition.
///
/// Port of `ts/mcmc-runner.ts tryTkfdpTopologyProposal`.  A SYMMETRIC nearest-neighbour interchange
/// (uniform over the invariant `2(n−3)` set ⇒ selection ratio 1 ⇒ `logAttach = 0`) plus a realign,
/// routed through the VALIDATED born-only column-changing repair.
///
/// ⛔⛔ **IT IS DELIBERATELY NOT BUILT ON THE MTM ENGINE, and that is the whole reason this is a
/// separate function rather than a flag on `nni_move_impl`.**  `reattach_weight` folds the PRIOR into
/// its `w_z` weights, which is incompatible with the decoupled-score-then-repair contract — the repair
/// re-adds the owner's factor and CANCELS the CRP prior through the patched-extra `priorDelta`, so a
/// prior already folded into the weight would be counted twice.  TS says so in as many words
/// (*"that is why `reattachMTM` throws for a repair term"*).  ⇒ this uses the STANDALONE
/// `PruneGraftAlign` Hastings ratio instead:
/// ```text
///   logHR_PGA = (logProbSplitPrime − logProbSplit)
///             + (logProbSampledPathsPrime − logProbSampledPaths)
///             + (logLHPrime − logLHistory)
/// ```
/// — which is why `PgaBreakdown` carries `log_prob_split`/`log_prob_split_prime` ALONGSIDE the
/// decomposed mid/align halves `reattach_weight` reads.  The two are different float expressions over
/// the same quantities; collapsing them would re-baseline one of the two engines.
///
/// ★ **Decoupled scoring is automatic, not arranged.**  `log_lh_prime`/`log_lh_history` are peeled at
/// `spaces.target()`, and under a CAT resident that IS the base generator (CAT's per-column mixture
/// lives in the z-map + profiles, not in a folded Q) — the same fact `align_branch_move_cat` relies
/// on.  So the PGA ratio is already the decoupled `ℓ_base` ratio TS gets by passing `params`.
///
/// ⚠ The `+ logLengthCorrection` term is the prune-graft branch-length Jacobian for the uniform split
/// `ℓ_lm = u·ℓ_ln` / merge `ℓ_ij + ℓ_jk → ℓ_ik`, i.e. `ln ℓ_ln − ln(ℓ_ij + ℓ_jk)`.  ⛔ It is NOT
/// `log_q_tilde − log_q` written differently and then reused: `nni_move_impl` forms the SAME quantity
/// as two separate negated logs feeding `reattach_weight`, and TS's tkfdpTopology forms it as one
/// subtraction of two positive logs.  Those are different float expressions; this one is TS's.
///
/// ⚠ **NO F2.10 Part-1 DOWNGRADE.**  TS calls `PruneGraftAlign` unconditionally — there is no
/// `realignOnlyWhenNecessary` on this path — so the realign always runs.  A downgrade would be a
/// different move, not an optimisation: the born-only repair's whole subject is the columns a realign
/// CREATES, and a non-realigning forward creates none.
///
/// rng order (child stream): NNI pick (1) → `l_lm` (1) → SamplePaths + SplitAndAlign (forward) →
/// the repair's `draw_by_weights` + `sample_dirichlet` per born column → accept (1).  Every early
/// reject returns BEFORE the repair and BEFORE the accept draw, matching TS's `acceptDraw: undefined`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn tkfdp_topology_move_cat(
    history: &mut History, cur_ll: &mut f64, child: &mut MersenneTwister, rs: &mut CatResident,
    ctx: &MoveCtx, mode2: Option<&Mode2State>,
) -> (u8, f64, bool) {
    let MoveCtx { q, pi, lambda, mu, r_frag, bl_prior_rate, caps, spaces, prior_terms, indel_factor, band_width, trait_ref, .. } = *ctx;
    let table = spaces.target().table();
    const MT: u8 = 118; // tkfdpTopology
    // 1. symmetric NNI attachment — ONE child draw (nnAttachmentProposal.sample).  null ⇒ reject with
    //    NO accept draw (TS returns `{ proposed: history, acceptDraw: undefined }`).
    let att = match propose_nni_point(&mut || child.random(), history) {
        Some(a) => a,
        None => return (MT, NEG_INF, false),
    };
    let (i, j, x, k, l, n) = (att.i, att.j, att.x, att.k, att.l, att.n);
    // 2. undated wrapper, inherited pendant: l_lm = rng()·ℓ_ln (1 draw), l_mx = ℓ_jx (no draw).
    let len_ln = *history.branch_length.get(&make_branch_key(l, n)).unwrap();
    let len_jx = *history.branch_length.get(&make_branch_key(j, x)).unwrap();
    let len_ij = *history.branch_length.get(&make_branch_key(i, j)).unwrap();
    let len_jk = *history.branch_length.get(&make_branch_key(j, k)).unwrap();
    let l_lm = child.random() * len_ln;
    let l_mx = len_jx;
    let log_length_correction = len_ln.dln() - (len_ij + len_jk).dln();
    // 3. the STANDALONE PruneGraftAlign forward (always realigning; K=1 ⇒ no fast peel, scorer None).
    let bd = prune_graft_align_forward(
        child, i, j, x, l, n, history, l_lm, l_mx, lambda, mu, r_frag, caps, None, false, spaces,
        None, indel_factor, band_width, false, 0, trait_ref,
        history_weight_target(history, spaces.target(), indel_factor, trait_ref), &mut None, &mut None,
    );
    // TS `PruneGraftAlign`: `!valid ⇒ -Infinity`, else the three grouped differences.
    let pga_log_hr = if !bd.valid {
        NEG_INF
    } else {
        (bd.log_prob_split_prime - bd.log_prob_split)
            + (bd.log_prob_sampled_paths_prime - bd.log_prob_sampled_paths)
            + (bd.log_lh_prime - bd.log_lh_history)
    };
    // `isValidHistory` + the non-finite guard — both reject with NO accept draw and NO repair draws.
    // ⛔ `require_binary_tree: FALSE`, and it is load-bearing rather than a default copied across.
    //    TS calls `isValidHistory(proposed)` with NO opts and `defaultIsValidHistoryOpts` is
    //    `{ requireBinaryTree: false }` (`ts/history.ts:80`).  ✔ Passing `true` here would reject every
    //    proposal on a TRIFURCATING-root fixture — and a trifurcating root is exactly what this move
    //    NEEDS, since `enumerate_nni_moves` keeps only interchanges whose edge has both endpoints of
    //    degree >= 3, so the usual `((A,B)P,(C,D)Q)R` shape yields ZERO of them.  The move would become a
    //    silent no-op on precisely the fixtures it is for.
    // ⚠ THE ORDER IS TS'S: `isValidHistory` FIRST (a clean reject), THEN the NaN THROW, THEN the
    //    non-finite reject.  They differ only when the history is invalid AND the ratio is NaN — TS
    //    rejects there and a NaN-first arrangement would panic instead.
    if is_valid_history(&bd.h_prime, false).is_err() {
        return (MT, NEG_INF, false);
    }
    // ⛔ TS THROWS on a NaN (`PruneGraftAlign returned NaN logHR (kernel bug)`); `kernel_accept` would
    //    too, but the throw must fire BEFORE the repair consumes rng, so it is asserted where TS asserts
    //    it.  `#[track_caller]` is unnecessary here: the message already names the producer.
    assert!(!pga_log_hr.is_nan(), "tkfdp_topology: prune_graft_align_forward returned NaN logHR (kernel bug)");
    if !pga_log_hr.is_finite() {
        return (MT, NEG_INF, false);
    }
    // 4. the shared CAT repair / prior / accept tail (TS `buildAlignProposal`).  `realignedRegion` is
    //    ALL nodes in TS — a non-empty PRESENCE gate so the born-only repair runs at all; the Rust
    //    `cat_column_changing_repair` recovers the created/destroyed columns by DIFFING the histories,
    //    so the region's contents are unused on both tiers and there is nothing to pass.
    let (log_a, accepted) = cat_repair_accept_fold(
        history, cur_ll, rs, child, bd.h_prime, pga_log_hr + log_length_correction,
        q, pi, spaces.target().mix().t_sub, bl_prior_rate, mode2, caps, table, indel_factor, trait_ref, prior_terms,
    );
    (MT, log_a, accepted)
}

/// §X5a SPRA (pruneGraftAlign, MT=95) — `reattachMTMProposal {realign:true, K:1, pendant:'inherited',
/// attach:cfgAttach, realignOnlyWhenNecessary:config??true, minimalRealignEnvelope:config??true}`
/// (ts/moves/core-moves.ts:171).  Structurally `nni_move_impl` with the NN attach swapped for the SHARED
/// cfgAttach policy (uniform / likelihood-weighted D3) — so it shares `prune_graft_align_forward` /
/// `reattach_weight` / `all_matches_persistent` verbatim (NO new numerics).  The realign forward's PROPOSAL
/// EMISSION is `prop_q`/`prop_pi` (= TS `params.sub`: base for a factor-override, current for folded — the
/// #90A-correct choice, matching the fixed `nni_move_impl`); the likelihood attach's carried-homology score
/// is `scorer_q`/`scorer_pi` (base `params.sub`).  SPRA carries its OWN `realign_only_when_necessary` /
/// `minimal_realign_envelope` (TS `config.X ?? true`, resolved harness-side), decoupled from reattachMtm's
/// `?? false`; `flank_erode` is HARDCODED 0 (TS SPRA threads `minimalRealignEnvelope` but NEVER
/// `minimalEnvFlankErode`, core-moves.ts:187).  Child-rng: attachment (uniform 3 / likelihood 2 + reject)
/// → wrapper l_lm (1) → forward SamplePaths/SplitAndAlign → MTM select (1) → accept (1).
#[allow(clippy::too_many_arguments)]
pub(crate) fn prune_graft_align_move(
    history: &mut History, cur_ll: &mut f64, child: &mut MersenneTwister,
    // `q`/`pi` = RESIDENT (accept scoring).  `prop_q`/`prop_pi` = TS `params.sub` (base for a factor-override
    // like GY94/MutSel, CURRENT folded Q for GTR/+Γ) — used for BOTH the likelihood-attach carried-homology
    // SELECTION score AND the realign PROPOSAL emission, exactly as TS `reattachMTMProposal` scores both at
    // `params.sub` and as the engine's `reattach_mtm_move` does (its `scorer_q` param is bound to `prop_q`
    // at the call site).  (Adversarial-review Finding-1: the earlier split — base `scorer_q` for the attach,
    // `prop_q` for the emission — diverged from runMCMC on a GTR-SAMPLED chain, where base ≠ current; the
    // static-matrix gate couldn't see it.)
    ctx: &MoveCtx,
    realign_only_when_necessary: bool, minimal_realign_envelope: bool,
) -> (u8, f64, bool) {
    let MoveCtx { lambda, mu, r_frag, bl_prior_rate, caps, attach_likelihood, spaces, prior_terms, indel_factor, band_width, trait_ref, .. } = *ctx;
    let table = spaces.target().table();
    const MT: u8 = 95; // pruneGraftAlign (SPRA) move-type code
    // 1. attachment — cfgAttach (uniform 3 draws, likelihood 2 + reject-if-unscorable).  null ⇒ reject.
    // A1: share the pre-move base Rc between the D3 selection scorer (propose) and attach's `history` arg.
    // Crucially attach REUSES fwd_sel (fwd_precomp Some) ⇒ it does NOT clone history itself, so the shared Rc
    // keeps history at ONE clone (= the old propose-internal clone) — an inline Rc::new there would regress.
    let history_rc: Option<Rc<History>> = attach_likelihood.map(|_| Rc::new(history.clone()));
    let (att, fwd_sel): (AttachmentPoint, Option<(Vec<OrientedCandidate>, Vec<f64>)>) = match attach_likelihood {
        Some(beta) => match propose_attachment_point_likelihood(&mut || child.random(), history_rc.as_ref().unwrap(), beta, spaces.proposal()) {
            Some((a, cands, ls)) => (a, Some((cands, ls))),
            None => return (MT, NEG_INF, false),
        },
        None => match propose_attachment_point(&mut || child.random(), history) {
            Some(a) => (a, None),
            None => return (MT, NEG_INF, false),
        },
    };
    let (i, j, x, k, l, n) = (att.i, att.j, att.x, att.k, att.l, att.n);
    // F2.10 Part 1 downgrade (no rng): SPRA→PG when the realign is unnecessary (SPRA is realign=true).
    let use_realign = !(realign_only_when_necessary && all_matches_persistent(history, j, x, l, n));
    // 2. undated wrapper, inherited pendant.
    let len_ln = *history.branch_length.get(&make_branch_key(l, n)).unwrap();
    let len_jx = *history.branch_length.get(&make_branch_key(j, x)).unwrap();
    let len_ik = *history.branch_length.get(&make_branch_key(i, j)).unwrap()
        + *history.branch_length.get(&make_branch_key(j, k)).unwrap();
    let l_lm = child.random() * len_ln;
    let l_mx = len_jx;
    let log_q = -(len_ln.dln());
    let log_q_tilde = -(len_ik.dln());
    // 3. forward breakdown — realigning (SPRA) vs downgraded non-realigning (PG).  K=1 ⇒ never ≥ kStar ⇒
    //    useFastLogSub off ⇒ exact peel (scorer None, use_edge_peel false); minimalRealignEnvelope threaded,
    //    flank_erode 0 (TS SPRA never threads minimalEnvFlankErode).
    let bd = if use_realign {
        prune_graft_align_forward(child, i, j, x, l, n, history, l_lm, l_mx, lambda, mu, r_frag, caps, None, false, spaces, None, indel_factor, band_width, minimal_realign_envelope, 0, trait_ref, history_weight_target(history, spaces.target(), indel_factor, trait_ref), &mut None, &mut None)
    } else {
        prune_graft_forward(child, i, j, x, l, n, history, l_lm, l_mx, spaces.target(), lambda, mu, r_frag, caps, indel_factor, trait_ref)
    };
    // ★★ I8b — the reattach WEIGHT prior is THE registry fold.  TS's weight prior is
    // `undatedPriorOf(h) = priorLogProb(h)` (`mcmc-runner.ts:3393`), i.e. the FULL flat `sumPrior`, so
    // the weight must carry EVERY registered term at its registered position — which is exactly what
    // `full_prior_from_param` does.
    // ⛔ This site used to be `engine_prior(…, bl folded IN, …) + (trait_prior + owner_prior_const)`:
    // a DIFFERENT grouping from the accept path's (8.5 % of randomised f64 trials move, worst 4.55e-13)
    // AND missing the `mixfragSampling` and `mixdom` slots entirely.  Those two are constant across a
    // topology move, so they cancel analytically and NOT in f64 — the prior sits MID-fold in
    // `reattach_weight` (`(lh − af) + prior + lift − mid − q`), with three addends after it, so adding
    // the same constant to BOTH priors does NOT leave `w − w_home` unchanged (✔ MEASURED over 200 000
    // randomised f64 trials in that exact six-term shape: 42.3 % move, worst 9.1e-13).
    // ⚠ That omission was real but UNDEMONSTRATED as a live divergence: ✔ five native-vs-TS configs with
    // the weight fold non-vacuously exercised beside a non-degenerate F=4 mixfrag mixture
    // (`reattachMtm 24/76`, `pruneGraft 26/80`) were byte-identical BEFORE this fix.  It is a
    // faithfulness fix, not a repair of a measured wrong answer — say which when citing it.
    let prior_prime = if bd.valid { full_prior_from_param(prior_terms, bl_prior_rate, &bd.h_prime, None) } else { 0.0 };
    let prior_hist = full_prior_from_param(prior_terms, bl_prior_rate, history, None);
    let (log_w, log_w_home) = reattach_weight(&bd, prior_prime, prior_hist, log_q, log_q_tilde);
    let log_zf = log_w;
    if !log_zf.is_finite() {
        return (MT, NEG_INF, false);
    }
    // 4. MTM select k* ∝ W (K=1 ⇒ index 0) — 1 draw (consumed even though forced).
    let _target_sel = child.random().dln() + log_zf;
    let log_zr = log_w_home;
    if !log_zr.is_finite() {
        return (MT, NEG_INF, false);
    }
    // 4b. logAttach — 0 (uniform) or `log q(rev) − log q(fwd)` (likelihood D3).  No rng; −∞ ⇒ reject.
    let log_attach = match attach_likelihood {
        // A1: history via the shared Rc (attach reuses fwd_sel ⇒ no history clone); h_prime inline (attach's
        // reverse genuinely prunes it ⇒ 1 clone, = the old internal clone ⇒ non-regressing).
        Some(beta) => attach_log_hr_likelihood(history_rc.as_ref().unwrap(), &Rc::new(bd.h_prime.clone()), i, j, x, k, l, n, beta, spaces.proposal(), fwd_sel.as_ref().map(|(c, ls)| (c.as_slice(), ls.as_slice()))),
        None => 0.0,
    };
    if log_attach == f64::NEG_INFINITY {
        return (MT, NEG_INF, false);
    }
    let log_a = log_zf - log_zr + log_attach; // + hook(=0)
    // 5. accept — 1 draw, then the post-accept length-cap flip.
    let accept_draw = child.random().dln();
    let accepted = kernel_accept(accept_draw, log_a, &bd.h_prime, &caps);
    if accepted {
        *history = bd.h_prime;
        *cur_ll = engine_likelihood(history, &ctx.sub_factor(), indel_factor, table, trait_ref);
    }
    (MT, log_a, accepted)
}

/// §X5a slideNode (MT=96, `realign:false`) / slideNodeAlign (MT=97, `realign:true`) — `reattachMTMProposal
/// {realign, K:1, pendant:'inherited', attach:{reach,decay}}` (ts/moves/core-moves.ts:211/224).  The
/// pruneGraft / pruneGraftAlign engine under the DISTANCE-WEIGHTED attach (`propose_attachment_point_distance`
/// + `distance_attach_log_hr`'s `log Z_fwd − log Z_rev`).  slideNodeAlign threads NEITHER
/// realignOnlyWhenNecessary NOR minimalRealignEnvelope in TS ⇒ both off (full-envelope realign); slideNode
/// is non-realigning.  Realign forward emission = `prop_q`/`prop_pi` (TS `params.sub`).  Child-rng:
/// attachment (3) → wrapper l_lm (1) → forward → MTM select (1) → accept (1).
#[allow(clippy::too_many_arguments)]
pub(crate) fn slide_node_move(
    history: &mut History, cur_ll: &mut f64, child: &mut MersenneTwister,
    ctx: &MoveCtx,
    realign: bool, slide_reach: f64, slide_decay: f64,
) -> (u8, f64, bool) {
    let MoveCtx { lambda, mu, r_frag, bl_prior_rate, caps, spaces, prior_terms, indel_factor, band_width, trait_ref, .. } = *ctx;
    let table = spaces.target().table();
    let mt: u8 = if realign { 97 } else { 96 };
    // 1. distance-weighted attachment — j(1)+x(1)+target(1).  null ⇒ reject.
    let att = match propose_attachment_point_distance(&mut || child.random(), history, slide_reach, slide_decay) {
        Some(a) => a,
        None => return (mt, NEG_INF, false),
    };
    let (i, j, x, k, l, n) = (att.i, att.j, att.x, att.k, att.l, att.n);
    // 2. undated wrapper, inherited pendant.
    let len_ln = *history.branch_length.get(&make_branch_key(l, n)).unwrap();
    let len_jx = *history.branch_length.get(&make_branch_key(j, x)).unwrap();
    let len_ik = *history.branch_length.get(&make_branch_key(i, j)).unwrap()
        + *history.branch_length.get(&make_branch_key(j, k)).unwrap();
    let l_lm = child.random() * len_ln;
    let l_mx = len_jx;
    let log_q = -(len_ln.dln());
    let log_q_tilde = -(len_ik.dln());
    // 3. forward breakdown — slideNodeAlign (realign, full envelope, no downgrade / minimal-env) vs slideNode.
    let bd = if realign {
        prune_graft_align_forward(child, i, j, x, l, n, history, l_lm, l_mx, lambda, mu, r_frag, caps, None, false, spaces, None, indel_factor, band_width, false, 0, trait_ref, history_weight_target(history, spaces.target(), indel_factor, trait_ref), &mut None, &mut None)
    } else {
        prune_graft_forward(child, i, j, x, l, n, history, l_lm, l_mx, spaces.target(), lambda, mu, r_frag, caps, indel_factor, trait_ref)
    };
    // ★★ I8b — the reattach WEIGHT prior is THE registry fold.  TS's weight prior is
    // `undatedPriorOf(h) = priorLogProb(h)` (`mcmc-runner.ts:3393`), i.e. the FULL flat `sumPrior`, so
    // the weight must carry EVERY registered term at its registered position — which is exactly what
    // `full_prior_from_param` does.
    // ⛔ This site used to be `engine_prior(…, bl folded IN, …) + (trait_prior + owner_prior_const)`:
    // a DIFFERENT grouping from the accept path's (8.5 % of randomised f64 trials move, worst 4.55e-13)
    // AND missing the `mixfragSampling` and `mixdom` slots entirely.  Those two are constant across a
    // topology move, so they cancel analytically and NOT in f64 — the prior sits MID-fold in
    // `reattach_weight` (`(lh − af) + prior + lift − mid − q`), with three addends after it, so adding
    // the same constant to BOTH priors does NOT leave `w − w_home` unchanged (✔ MEASURED over 200 000
    // randomised f64 trials in that exact six-term shape: 42.3 % move, worst 9.1e-13).
    // ⚠ That omission was real but UNDEMONSTRATED as a live divergence: ✔ five native-vs-TS configs with
    // the weight fold non-vacuously exercised beside a non-degenerate F=4 mixfrag mixture
    // (`reattachMtm 24/76`, `pruneGraft 26/80`) were byte-identical BEFORE this fix.  It is a
    // faithfulness fix, not a repair of a measured wrong answer — say which when citing it.
    let prior_prime = if bd.valid { full_prior_from_param(prior_terms, bl_prior_rate, &bd.h_prime, None) } else { 0.0 };
    let prior_hist = full_prior_from_param(prior_terms, bl_prior_rate, history, None);
    let (log_w, log_w_home) = reattach_weight(&bd, prior_prime, prior_hist, log_q, log_q_tilde);
    let log_zf = log_w;
    if !log_zf.is_finite() {
        return (mt, NEG_INF, false);
    }
    // 4. MTM select k* ∝ W (K=1) — 1 draw.
    let _target_sel = child.random().dln() + log_zf;
    let log_zr = log_w_home;
    if !log_zr.is_finite() {
        return (mt, NEG_INF, false);
    }
    // 4b. logAttach = log Z_fwd − log Z_rev (distance proposal).  No rng; −∞ (reverse pendant absent /
    //     empty normaliser — TS throws/returns −∞) ⇒ reject before the accept draw.
    let log_attach = distance_attach_log_hr(history, &bd.h_prime, j, x, slide_reach, slide_decay);
    if log_attach == f64::NEG_INFINITY {
        return (mt, NEG_INF, false);
    }
    let log_a = log_zf - log_zr + log_attach;
    // 5. accept.
    let accept_draw = child.random().dln();
    let accepted = kernel_accept(accept_draw, log_a, &bd.h_prime, &caps);
    if accepted {
        *history = bd.h_prime;
        *cur_ll = engine_likelihood(history, &ctx.sub_factor(), indel_factor, table, trait_ref);
    }
    (mt, log_a, accepted)
}

// ── §X5b sliceBranch (branch-length Gibbs log-slice sampler) ─────────────────────────────────────────
// Port of ts/mcmc-runner.ts `sliceBranchMoveProposal` + `ts/felsenstein.ts makePeeledLogSub` + `ts/slice.ts`.
// v1 is SINGLE-CLASS (the peel's per-length combine is single-class; guarded in EngineState::new so a
// rate-mixture sliceBranch refuses loudly — deferred-by-name).

/// Port of `makePeeledLogSub` (ts/felsenstein.ts:536): the substitution log-likelihood as a function of
/// ONE branch `(u,v)` length, with everything else precomputed.  Endpoint CLV profiles `Wu`/`Wv` (constant
/// across candidate lengths) + the static-column sum (columns missing `u` or `v` — length-independent) are
/// computed once; `evaluate(ℓ)` does only the length-dependent per-dynamic-column combine
/// `logSumExp_a[logπ_a + Wu_a + logSumExp_c(logP(a→c|ℓ) + Wv_c)]`.  This is TS's PEEL, NOT the full
/// re-score — they differ ~1e-13 per ℓ, and the slice sampler's shrink comparisons are sensitive to it, so
/// the engine must replicate the peel exactly for bit-identity.
pub(crate) struct PeeledLogSub {
    pub(crate) static_sum: f64,
    pub(crate) dyn_cols: Vec<(usize, usize)>, // (u-pos, v-pos) per dynamic column, in BuildMSA order
    pub(crate) wu: Vec<Vec<f64>>,            // CLV at u over u's side (looking away from v), per u-position; len A
    pub(crate) wv: Vec<Vec<f64>>,            // CLV at v over v's side; per v-position; len A
    pub(crate) log_pi: Vec<f64>,             // ln(eqm), len A
    pub(crate) rev: ReversibleExp,           // reversible exp handle for the (u,v) generator
    pub(crate) a: usize,
}
impl PeeledLogSub {
    pub(crate) fn evaluate(&self, ell: f64) -> f64 {
        // P = ln(max(exp(Q·ℓ), 0)) — the SAME `log_exp_at` P0.3 proved bit-identical to TS
        // `math.map(sub.exp(ℓ), log)`.
        let p = self.rev.log_exp_at(ell);
        let a = self.a;
        let mut total = self.static_sum;
        let mut acc = vec![0.0f64; a];
        let mut terms = vec![0.0f64; a];
        for &(pu, pv) in &self.dyn_cols {
            let clv_u = &self.wu[pu];
            let clv_v = &self.wv[pv];
            for ai in 0..a {
                for (c, t) in terms.iter_mut().enumerate() {
                    *t = p[(ai, c)] + clv_v[c];
                }
                acc[ai] = self.log_pi[ai] + clv_u[ai] + log_sum_exp(&terms);
            }
            total += log_sum_exp(&acc);
        }
        total
    }
}

pub(crate) fn make_peeled_log_sub(h: &History, space: TargetSpace, u: Node, v: Node, root: Node) -> PeeledLogSub {
    let (q, pi, mix, table) = (space.q(), space.pi(), space.mix(), space.table());
    // A REAL assert, not `debug_assert!`: this precondition is load-bearing for CORRECTNESS (the per-length
    // combine below is single-class, so a non-trivial mixture would silently mis-score every slice-sampler
    // shrink comparison — a ~1e-13-sensitive path, see the `PeeledLogSub` doc), and a guard compiled out of
    // release does not protect the shipped binary.  `EngineState::new` refuses the config upstream; this is
    // the backstop for a direct-engine/wasm caller.  Once per sliceBranch move, never per candidate ℓ.
    assert!(mix.is_trivial(), "make_peeled_log_sub is single-class (§X5b v1)");
    let a = pi.len();
    // (1) endpoint CLV profiles with branch (u,v) removed (TS: [, uSide]=DeleteBranch(v,u); [, vSide]=DeleteBranch(u,v)).
    //     Rust `delete_branch(h,x,y).1` (=hx) is the component containing `y` ⇒ delete_branch(h,v,u).1 = u-side.
    let (_, u_side, _) = delete_branch(h, v, u);
    let (_, v_side, _) = delete_branch(h, u, v);
    let wu = log_history_root_pswm(&u_side, u, space.sub());
    let wv = log_history_root_pswm(&v_side, v, space.sub());
    // (2) split columns (BuildMSA order): dynamic = both u,v present (keep the two residue positions);
    //     static = u or v absent (summed once, length-independent).
    let msa_root = canonical_root(&h.tree);
    let dir = directed_topology(&h.tree, msa_root);
    let post = postorder(&h.tree, msa_root);
    let msa = build_msa(h, msa_root, &dir, &post);
    let mut static_cols: Vec<(Vec<Node>, Vec<(Node, u8)>)> = Vec::new();
    let mut dyn_cols: Vec<(usize, usize)> = Vec::new();
    for col in &msa {
        let has_u = col.iter().find(|&&(n, _)| n == u).map(|&(_, p)| p);
        let has_v = col.iter().find(|&&(n, _)| n == v).map(|&(_, p)| p);
        match (has_u, has_v) {
            (Some(pu), Some(pv)) => dyn_cols.push((pu, pv)),
            _ => {
                let nodes: Vec<Node> = col.iter().map(|&(n, _)| n).collect();
                let mut residues: Vec<(Node, u8)> = Vec::new();
                for &(n, pos) in col {
                    if let Some(seq) = h.seqs.get(&n) {
                        if pos < seq.len() {
                            residues.push((n, seq[pos] as u8));
                        }
                    }
                }
                static_cols.push((nodes, residues));
            }
        }
    }
    // (3) static sum via the probspace column kernel rooted at `root` — the SAME fn the TS shim's
    //     `felsensteinMSALogLikelihood` dispatches to (the `if !nodes.contains(root) continue` skip is
    //     inside that fn and is replicated here), so it is bit-identical to TS's staticSum.
    let mut static_sum = 0.0;
    if !static_cols.is_empty() {
        let (params, branch) = build_felsenstein_params(h, root, q, pi, table);
        let mut scratch = FelsensteinProbspaceScratch::new(params.n_nodes, a);
        for (nodes, residues) in &static_cols {
            if !nodes.contains(&root) {
                continue;
            }
            static_sum += column_log_prob_probspace(&params, &branch, nodes, residues, root, &mut scratch);
        }
    }
    let rev = reversible_exp_cached(q, a, pi);
    let log_pi: Vec<f64> = pi.iter().map(|&p| p.dln()).collect();
    PeeledLogSub { static_sum, dyn_cols, wu, wv, log_pi, rev, a }
}

// §X5b reuses the slice sampler the CAT α-slice already validated bit-identical to ts/slice.ts:
// `slice_exponential1` / `slice_step_out` (m:i64, lower/upper — unbounded here) / `slice_sample(g, x0, w, m, rng)`.

/// §X5b sliceBranch (MT=98) — Gibbs log-slice-sample ONE branch length (ts/moves/core-moves.ts:202 →
/// `sliceBranchMoveProposal`).  Draws from the CHAIN rng DIRECTLY (like treeScale/branchSlide, NOT a forked
/// child): branch pick (1) → `sliceSample` on `log ℓ_b`.  `g̃(t) = peel.evaluate(eᵗ) + logIndel(hT) +
/// priorLogProb(hT) + t` (the `+t` log-length Jacobian; hT = history with ℓ_b=eᵗ).  Gibbs ⇒ logHR=0, always
/// accept; the constant param-priors cancel in the slice's offset-invariant comparisons, so only the
/// ℓ-dependent peel + logIndel + log_bl_prior matter for bit-identity.
#[allow(clippy::too_many_arguments)]
pub(crate) fn slice_branch_move(
    history: &mut History, cur_ll: &mut f64, rng: &mut MersenneTwister,
    ctx: &MoveCtx,
    slice_width: f64, slice_steps: usize,
) -> (u8, f64, bool) {
    let MoveCtx { lambda, mu, r_frag, bl_prior_rate, indel_h, sub, gtr, gy94, indel_factor, spaces, trait_ref, .. } = *ctx;
    let table = spaces.target().table();
    const MT: u8 = 98;
    // 1. canonical-sorted branch pick — 1 CHAIN draw (content-determined, resume-safe; ts:2562).
    let mut branches: Vec<BranchKey> = history.tree.iter().copied().collect();
    branches.sort_unstable();
    if branches.is_empty() {
        return (MT, NEG_INF, false); // rejectP (no draw) — TS acceptDraw undefined
    }
    let bk = branches[(rng.random() * branches.len() as f64).floor() as usize];
    let ell0 = *history.branch_length.get(&bk).unwrap_or(&0.0);
    if !(ell0 > 0.0) {
        return (MT, NEG_INF, false); // rejectP (branch pick consumed, no further draw)
    }
    let (bu, bv) = parse_branch(bk);
    let root = canonical_root(&history.tree);
    let peel = make_peeled_log_sub(history, spaces.target(), bu, bv, root);
    let base = history.clone();
    let gtilde = |t: f64| -> f64 {
        let ell = t.dexp();
        if !(ell > 0.0) || !ell.is_finite() {
            return f64::NEG_INFINITY;
        }
        let mut ht = base.clone();
        ht.branch_length.insert(bk, ell);
        let score = peel.evaluate(ell)
            + indel_factor.log_indel(&ht)
            + engine_prior(&ht, lambda, mu, r_frag, bl_prior_rate, indel_h, sub, gtr, gy94)
            + t;
        if score.is_finite() { score } else { f64::NEG_INFINITY }
    };
    let t_new = slice_sample(&gtilde, ell0.dln(), slice_width, slice_steps as i64, rng);
    let ell_new = t_new.dexp();
    history.branch_length.insert(bk, ell_new);
    // Gibbs: adopt unconditionally; refresh the carried likelihood at the new branch length.
    *cur_ll = engine_likelihood(history, &ctx.sub_factor(), indel_factor, table, trait_ref);
    (MT, 0.0, true)
}

#[derive(Serialize)]
pub struct MoveChainOut {
    pub trace: Vec<MoveTraceRecord>,
    /// Native-runner (§P3 inc1) acceptance aggregation over `trace` — TS `result.{iterations,
    /// acceptanceCounts (per builtin), acceptanceCounts.termOperator (lumped)}`.
    pub acceptance: crate::runner::AcceptanceSummary,
    /// Native-runner (§P3 inc2) per-iteration series — TS `result.logLikelihoods[]` (the carried `cur_ll`
    /// post-step) and `result.logPriors[]` (the full absolute prior `log_prior_full`), one entry per iter.
    pub log_likelihoods: Vec<f64>,
    pub log_priors: Vec<f64>,
    /// §I1 runner R2 — the THINNED series (TS `result.logLikelihoodThinned`/`logPriorThinned` = `trace.
    /// logLikelihood` + `logPriorThinned`): the per-iter ll/lp at `(iter+1)%thinning==0 && iter>=burnIn`
    /// (a pure selection of `log_likelihoods`/`log_priors`), + `burn_in_records` (TS `result.burnInRecords`
    /// = count of thinned records with `iter<burnIn`).  thinning=1/burnIn=0 ⇒ thinned == per-iter.
    pub log_likelihood_thinned: Vec<f64>,
    pub log_prior_thinned: Vec<f64>,
    pub burn_in_records: usize,
    /// §I1 R3 — the thinned post-burn-in sampled-History snapshots (TS `result.sampledHistories`), in
    /// thinned-record order.  Empty unless `record_sampled` (x5_json) is on ⇒ byte-identical by default.
    pub sampled_histories: Vec<HistoryRecord>,
    /// ★★ **The per-sampled-draw DATED STATE** — `(node, age)` and `(lo, hi, clock rate)` per thinned
    /// post-burn-in sample, index-parallel to `sampled_histories` and under the SAME `record_sampled`
    /// gate.  Empty for a Mode-1 chain, and empty unless recording is on ⇒ byte-neutral when off.
    ///
    /// ⛔⛔ **ADDED 2026-12-03 (W5-3) because the dated chain's PRIMARY STATE was untraceable.**  Node
    /// ages and clock rates were observable only at `final_node_times` / `final_clock_rates`, i.e.
    /// once per run.  ✔ MEASURED, that is not a gap one can work around: the `upDown` move scales
    /// times by `s` and rates by `1/s`, so every BRANCH LENGTH — and therefore `thinned_tree_height`,
    /// which `trace_tree_height` computes from lengths — is INVARIANT under it.  A statistical gate
    /// reading ages off the derived lengths is structurally blind to the one mover it is testing.
    ///
    /// ★ The TypeScript analogue is `MCMCConfig.recordSampledExtras` feeding `result.sampledExtras`
    /// (`tree.nodeTimes` / `tree.clockRates`), which the `_stat_timetree_*` suites read directly; this
    /// is the channel the Rust side was missing.
    /// ★★ **The per-sampled-draw SCALAR PARAMETER trace** — a schema in [`Self::scalar_param_names`]
    /// plus one index-parallel `Vec<f64>` per thinned post-burn-in sample.  Same `record_sampled`
    /// gate, empty when off ⇒ byte-neutral.
    ///
    /// ⛔⛔ **ADDED 2026-12-03 (W5-5) for the same reason as `sampled_node_times`: the chain's sampled
    /// MODEL parameters were observable only at the `final_*` fields, i.e. once per run.**  Every
    /// parameter-recovery gate in the W5 estate — ~20 suites comparing a sampled scalar's marginal to
    /// a grid or closed form — needs the TRACE, not the endpoint.  The reference gets it from
    /// `MCMCConfig.recordSampledExtras` → `result.sampledExtras`; this is the Rust channel.
    ///
    /// ⚠ **A SCHEMA + a flat row, deliberately, rather than a field per owner.**  A `(name, value)`
    /// pair per sample would allocate a `String` per scalar per draw; a bespoke `sampled_gy94`,
    /// `sampled_raser`, … would be one more field for every future owner.  Extending this is ONE line
    /// in the push block below.
    /// ★★ **The per-sampled-draw TREE-PRIOR parameters** — `tree_prior_sampled_params(mode2)` once
    /// per thinned sample, same `record_sampled` gate, empty for a Mode-1 chain.
    ///
    /// ⛔ ADDED 2026-12-03 (W5-7) alongside the other two trace channels, and it generalises where a
    /// per-prior field would not: the extractor already flattens whichever of the TWELVE tree priors
    /// is active, so the four phylodynamic DB suites (`_stat_bd_db`, `_stat_bdsky_db`,
    /// `_stat_bdsir_db`, `_stat_phydyn_db`) read the SAME channel with no further engine change.
    pub sampled_tree_prior_params: Vec<Vec<f64>>,
    /// W5-14 — per-thinned-sample CLASS ASSIGNMENTS of the resident per-column owner
    /// (`site_omega`, else `site_nu`), flattened by SORTED coord key.  Empty when no such owner is
    /// resident, and (like its siblings) populated only under `record_sampled`.
    pub sampled_site_classes: Vec<Vec<u32>>,
    /// W5-35 — the per-sample MixDom within-gap ORDERING ψ, one `(lo, hi, state path)` row per
    /// branch, parallel to [`Self::sampled_histories`].
    ///
    /// ⛔ It is traced because `(H, ψ)` is the JOINT state of a MixDom chain: the ordered forward
    /// `mixdom_forward_logz_ordered` is a function of BOTH, so a gate that binned by `H` alone
    /// would be pooling states with different densities.  Empty unless a MixDom term is resident.
    pub sampled_psi: Vec<Vec<(Node, Node, Vec<u8>)>>,
    /// ★ `--samples` v2 — the per-draw `#=GF param.<slot>` block, parallel to
    /// [`Self::sampled_histories`]: for each thinned post-burn-in draw, the
    /// [`crate::engine::slots::SAMPLED_PARAM_SLOTS`] entries that are PRESENT and `RealArray`, in
    /// the reference's own list order (which IS the emission order).
    ///
    /// ⛔ Captured from `capture_sampled_slots()` — the SAME walk the checkpoint uses — rather than
    /// from the `sampled_scalar_params` row, because that row speaks the TRACE COLUMN vocabulary
    /// (`indel.lambda`, `gtr.exch0`, …) while the reference's file speaks SLOT names. Reusing it
    /// would have meant a second, hand-maintained mapping between two vocabularies.
    ///
    /// Populated only under `record_sampled` ⇒ empty by default ⇒ byte-neutral.
    pub sampled_param_slots: Vec<Vec<(String, Vec<f64>)>>,
    /// W5-18 — the LUMPED STATE KEY of the initial state followed by the state after every ACCEPTED
    /// move (`analysis::state_lumping::state_key`).  Empty unless `record_state_keys`.
    ///
    /// ⚠ Consecutive entries may be EQUAL: an accepted branch-length move changes no lumped state.
    /// A flux gate must drop those self-loops; they are kept here because dropping them in the
    /// engine would make the trace unable to report how often that happens.
    /// ★★ W5-57 (port-debt H-9) — the PROPOSAL-level rows: `(src, tgt, log π(src), log π(tgt),
    /// accepted, move_type)` for EVERY proposal of a wired arm, rejected ones included.
    ///
    /// ⛔ This is the ONE channel that is not derivable from `state_key_trace`: that trace is pushed
    /// only `if accepted`, so a rejected proposal's TARGET — and its density — are unobservable from
    /// it.  Empty unless `NativeRunConfig::record_proposals`; see
    /// `engine::align::moves::proposal_rows_move_types` for the DECLARED arm census.
    pub proposal_rows: Vec<(String, String, f64, f64, bool, u8)>,
    /// `--nn-log-trajectories` — one entry per recorded FORWARD attachment selection:
    /// `(iter, move_type, accepted, log_hr, j, x, cand_branches, log_ws, chosen_idx)`.
    ///
    /// Empty unless `NativeRunConfig::record_attach_selections`.  See
    /// `engine::topology::attach::attach_rows_move_types` for the DECLARED arm census.
    #[allow(clippy::type_complexity)]
    pub attach_selections: Vec<(usize, u8, bool, f64, Node, Node, Vec<BranchKey>, Vec<f64>, usize)>,
    /// `--diagnostics-json` — per-move-type observations, `(move_type, sum_esjd, sum_rf_jump,
    /// topo_changes)`, one entry per move code that FIRED.  Empty unless
    /// `NativeRunConfig::record_move_obs`.
    ///
    /// ⚠ `sum_esjd` runs over every PROPOSAL (a reject contributes exactly 0, because the target is
    /// unchanged); `sum_rf_jump` / `topo_changes` only over ACCEPTED moves whose code is in
    /// `runner::topology_move_codes`.  That split is the reference's
    /// (`ts/mcmc-runner.ts:4849,4913`), not a convenience.
    pub move_obs: Vec<(u8, f64, f64, usize)>,
    pub state_key_trace: Vec<String>,
    /// W5-21 — the MOVE TYPE that produced each transition: `state_key_move_type[i]` is the move
    /// that took `state_key_trace[i]` to `state_key_trace[i + 1]`, so this is ONE SHORTER than the
    /// key trace (whose first entry is the initial state, produced by no move).
    ///
    /// ★ Why it is worth carrying: a per-move-type flux breakdown LOCALISES which mover breaks
    /// detailed balance.  A pooled check over a mixed chain can be green while one move is wrong
    /// and another is wrong the other way.
    pub state_key_move_type: Vec<u8>,
    pub scalar_param_names: Vec<String>,
    pub sampled_scalar_params: Vec<Vec<f64>>,
    pub sampled_node_times: Vec<Vec<(Node, f64)>>,
    pub sampled_clock_rates: Vec<Vec<(Node, Node, f64)>>,
    /// §A4 T2.8 — per-thinned-post-burn-in `(gamma_alpha, p_inv)`, index-parallel to `sampled_histories`
    /// (same `record_sampled` gate).  Lets `--rate4site` under `--gamma` read each draw's SAMPLED α
    /// (matching TS `resolveGrid`, which reads `rates.gammaAlpha` off each sample's extra).  Empty unless
    /// `record_sampled`.  Readout-only ⇒ byte-neutral.
    pub sampled_sub_mix: Vec<(f64, f64)>,
    /// §I1-WIRE — per-thinned-post-burn-in-sample trace rows for the native `--trace` TSV (parallel to
    /// `log_likelihood_thinned`): the 0-based iteration index, treeHeight, totalTreeLength, alignmentLength
    /// (TS `onThinnedSample`→`writeTraceRow(it+1, ll, treeHeight, totalTreeLength, alignmentLength, 0,0,0)`).
    /// Empty unless `record_sampled` ⇒ byte-neutral by default.
    pub thinned_iters: Vec<usize>,
    pub thinned_tree_height: Vec<f64>,
    pub thinned_total_tree_length: Vec<f64>,
    pub thinned_alignment_length: Vec<usize>,
    /// §I1 R4 — `lengthCapRejections` (TS `result.lengthCapRejections` = iters where the raw MH accept was
    /// flipped to reject by the length cap; counted via the respects_length_cap thread-local — always on,
    /// free), + the per-iteration move-type (builtin code / term-op code) and accept flag (TS
    /// `result.perIterMoveType`/`perIterAccepted`, populated only when `record_per_iter`).
    pub length_cap_rejections: usize,
    pub per_iter_move_type: Vec<u8>,
    pub per_iter_accepted: Vec<bool>,
    /// §I1 R5a-2 — the hands-free `--target-ess` stop: `stopped_reason` = TS `result.stoppedReason`
    /// (`Some("targetESS")` when the trace ESS reached the target and the chain broke early; `None` = ran
    /// the full N).  `ess_checks` = the per-cadence ESS snapshots (TS `onDiagnostic`): each
    /// `(samples, essLL, rHatLL, burnIn, postBurnIn)` from `trace_stop_ess_logl` (R5a-2 logL metric).
    /// Empty + `None` unless `target_ess` is set ⇒ byte-identical by default.  §I1 R5b: each snapshot is
    /// `(samples, essLL, rHatLL, essAlignment, essTopology, burnIn, postBurnIn)` — the full TS onDiagnostic
    /// snapshot (essAlignment/essTopology are NaN→null unless the metric or `alsoComputeAlignment` needs them).
    pub stopped_reason: Option<String>,
    pub ess_checks: Vec<(usize, f64, f64, f64, f64, usize, usize)>,
    /// §I1 R7 — `result.iterations` = the ACTUAL count of committed iterations (= `trace.len()`; < N iff the
    /// target-ess stop fired early, else N).  TS increments it per committed iter (mcmc-runner.ts:4435).
    pub iterations: usize,
    /// §I1 R8 — MCMCTrace projection fields (TS `result.trace`, mcmc-runner.ts:4938-4955).  `total_seq_length`
    /// / `max_seq_length` = per-sampled-history Σ / max over ALL nodes' seqLen (integer reductions, order-free;
    /// empty unless record_sampled — parallel to sampled_histories, matching TS `sampledHistories.map(...)`).
    /// `wall_clock_ms` = zeros, length = thinned count (TS `logLikelihoodThinned.map(()=>0)`; host wall-clock
    /// EXCLUDED).  `final_rng_state` = `(mt[624], mti)` — the exact MT stream position (TS result.finalRngState).
    /// (errorCounts all-0 [strictMoves is a no-op], treeDistance/alignmentDistance [] [default path], and
    /// finalMoveState {} [no adapting term-op] are structural constants the gate checks on the TS side.)
    pub total_seq_length: Vec<usize>,
    pub max_seq_length: Vec<usize>,
    pub wall_clock_ms: Vec<f64>,
    pub final_rng_state: (Vec<u32>, usize),
    /// C2b replica MC³: the UNTEMPERED (T=1) substitution + indel log-likelihood of the FINAL history —
    /// the swap criterion's `fSub`/`fInd` (TS `makeRungComponents(extra)(history)` = the untempered
    /// `{logSub, logIndel}`).  Base-TKF92 / folded (+Γ/+I/GTR) scope: `log_sub_history_mix` ignores t_sub
    /// (untempered by construction) + `log_indel_history(…, 1.0)`.  Unused by non-replica runs.
    pub final_log_sub_untempered: f64,
    pub final_log_indel_untempered: f64,
    pub final_branch_lengths: Vec<(Node, Node, f64)>,
    /// N3 (native-CLI): the COMPLETE final resident history (topology + alignment + seqs + seq-lengths,
    /// + Mode-2 ages/rates) as a standalone `HistoryRecord`, so the native binary can write the final
    /// state via `history_to_stockholm`.  Purely additive (TS consumers read specific fields by key).
    pub final_history: HistoryRecord,
    /// The final resident `[λ, μ, r]` (mutated by the indel-rate slides; unchanged when the
    /// indel move is off).
    pub final_indel_rates: [f64; 3],
    /// §I3b — the final per-axis indel-slide adaptation state (step σ + the (proposed, accepted)
    /// window-since-last-adapt), so a `--sample-indel` checkpoint can resume BYTE-IDENTICALLY (the
    /// iter-99 σ-adapt depends on the full-window counts, which a naive restart would reset).
    pub final_indel_sigma: [f64; 3],
    pub final_indel_window: [(u32, u32); 3],
    /// The final resident pairwise alignments, sorted by branch key: `(lo, hi, pairs)` — changed
    /// by realign moves (alignBranch); the resulting MSA for parity vs the runner's final history.
    pub final_pairwise: Vec<(Node, Node, Vec<[usize; 2]>)>,
    /// The final resident rate-mixture state `[p_inv, gamma_alpha]` (mutated by pInvSlide/alphaSlide;
    /// unchanged when those moves are off) — for parity vs the runner's `rates.invariantFraction` /
    /// `rates.gammaAlpha` slots.
    pub final_sub_mix: [f64; 2],
    /// The final resident GTR `(exch, freq)` (mutated by freqBlockGibbs/exchBlockGibbs; `None` when the
    /// GTR sampler is off) — for parity vs the runner's `gtr.exchangeabilities` / `gtr.frequencies` slots.
    pub final_gtr: Option<(Vec<f64>, Vec<f64>)>,
    /// §I3b — the full resumable GTR run-state (drifted exch/freq + the K/S adaptation); `None` for a
    /// non-GTR chain.  Superset of `final_gtr`, for a byte-identical `--gtr` checkpoint/resume.
    pub final_gtr_resume: Option<GtrResumeState>,
    /// The final resident GY94 `(omega, kappa)` (mutated by omegaSlide/kappaSlide; `None` when the GY94
    /// sampler is off) — for parity vs the runner's `codon.omega` / `codon.kappa` slots.
    pub final_gy94: Option<(f64, f64)>,
    /// The final resident RASER `(nu, alpha)` (mutated by nuSlide/alphaSlide; `None` when the RASER
    /// sampler is off) — for parity vs the runner's `raser.nu` / `raser.gammaAlpha` slots.
    pub final_raser: Option<(f64, f64)>,
    /// §A5 the final resident trait-CTMC `(exch, freq, rate, indicators)` (mutated by the exch/freq/rate/
    /// indicator moves; `None` when no trait model) — parity vs `trait.exch`/`.freq`/`.rate`/`.indicators`.
    pub final_trait: Option<(Vec<f64>, Vec<f64>, f64, Option<Vec<u8>>)>,
    /// §A7 the final resident ancestral residues `(node, residue-per-present-column)` for INTERNAL nodes
    /// (mutated by resampleAncestral; `None` when the ancestral term is off) — for parity vs the runner's
    /// `ancestral.sequences` slot.  Node order is ascending (deterministic read-out).
    pub final_ancestral: Option<Vec<(Node, Vec<u32>)>>,
    /// The final resident MutSel `(fitness vector, kappa)` (mutated by fitnessSlide/kappaSlide; `None`
    /// when the MutSel sampler is off) — for parity vs the runner's `mutsel.fitness` / `mutsel.kappa`.
    pub final_mutsel: Option<(Vec<f64>, f64)>,
    /// The final resident codon-site-ω `(z-map [coord-key → class], class weights)` (mutated by the
    /// reassign/weight Gibbs; `None` when the site-ω sampler is off) — for parity vs the runner's
    /// `site.omegaClass` StringMap + `siteOmega.weights`.
    pub final_site_omega: Option<(Vec<(String, usize)>, Vec<f64>)>,
    /// The final resident RASER-per-site ν z-map (sorted coord-key→cell) + grid weights (`None` when the
    /// raserPerSite sampler is off) — for parity vs the runner's `site.nuClass` StringMap + `siteNu.weights`.
    pub final_site_nu: Option<(Vec<(String, usize)>, Vec<f64>)>,
    /// The final resident MixFrag mixture `(exts, weights)` (mutated by mixfragExtSlide/weightSlide; `None`
    /// unless `--sample-mixfrag`) — for parity vs the runner's `mixfrag.mixture` RealArray slot.
    pub final_mixfrag: Option<(Vec<f64>, Vec<f64>)>,
    /// The final resident branch-ω per-class ω vector (mutated by the ClassOmegaSlide ops; `None` when the
    /// branch-ω sampler is off) — for parity vs the runner's `branchSub.classParams` slot.
    pub final_branch_omega: Option<Vec<f64>>,
    /// The final resident branch-site-ω `(z-map [coord-key→class], site-class weights, [ω0, ω2])` (mutated
    /// by the reassign/weight Gibbs + ω0/ω2 slides; `None` when off) — for parity vs the runner's slots.
    pub final_branch_site_omega: Option<(Vec<(String, usize)>, Vec<f64>, [f64; 2])>,
    /// The final resident MutSel-sites `(z-map [coord-key→class], class weights, flattened K×20 profiles)`
    /// (mutated by the reassign/weight Gibbs + the fitness slide; `None` when off) — for parity vs the
    /// runner's `site.mutselClass` StringMap + `siteMutsel.weights` + `siteMutsel.fitness` slots.
    pub final_mutsel_sites: Option<(Vec<(String, usize)>, Vec<f64>, Vec<f64>)>,
    /// The final resident CAT `(z-map [coord-key→class-id], K, flattened K·A profiles, α_z, ρ-or-empty)`
    /// (mutated by reassignGibbs/alphaZSlice/profileSlide/rhoSlide; `None` when off) — for parity vs the
    /// runner's `column.catClass` / `cat.profiles` / `cat.alphaZ` / `cat.rho` slots.
    pub final_cat: Option<(Vec<(String, usize)>, usize, Vec<f64>, f64, Vec<f64>)>,
    /// §I3b — the full resumable CAT run-state (growable profiles + z_map + α [+ ρ]); `None` for a non-CAT
    /// chain.  Lossless (nested profiles, Option rho) — for a byte-identical `--sample-cat` resume (the
    /// WASM/parity `final_cat` above is lossy-shaped: flattened profiles, None-ρ collapsed to empty).
    /// ★★ THE GENERIC SLOT PAYLOAD at the end of the chain — every resident's SAMPLED state by
    /// its reference slot name, in `serializeExtra`'s own `{slotName: {kind, value}}` shape.
    /// ⚠ `None` only if serialisation itself failed (a duplicate slot name), which the declaration
    /// censuses make unreachable.
    pub final_extra: Option<serde_json::Value>,
    /// §A1 the final resident TKF-DP cap-2 packed Potts-H slot (mutated by pottsSlide; `None` when off) —
    /// for parity vs the runner's `cluster.pottsMatrix` slot.
    pub final_tkfdp_potts: Option<Vec<f64>>,
    /// §A1 Inc 4 the final resident TKF-DP partition (coord-key → cluster-id), sorted, for parity vs the
    /// runner's `column.partition` slot after a reassign sweep.  `None` when the TkfDp factor is off.
    pub final_tkfdp_partition: Option<Vec<(String, String)>>,
    /// §A1 Inc 5 the final resident TKF-DP concentration α_z (mutated by alphaZSlice), for parity vs the
    /// runner's `cluster.alphaZ` slot.  `None` when the TkfDp factor is off.
    pub final_tkfdp_alphaz: Option<f64>,
    /// The final resident partition `(rate-mass q, flattened K·A freqs-or-empty, flattened K·E exch-or-empty)`
    /// (mutated by rateSlide/freqSlide/exchSlide; `None` when off) — for parity vs the runner's
    /// `partition.rates` / `partition.freqs` / `partition.exch` slots.
    pub final_partition: Option<(Vec<f64>, Vec<f64>, Vec<f64>)>,
    /// The final resident C-mixture `(weights, flattened C·A frequencies, shared exchangeabilities)` (mutated
    /// by weightGibbs/profileGibbs/exchGibbs; `None` when off) — for parity vs the runner's `mix.weights` /
    /// `mix.frequencies` / `mix.exchangeabilities` slots.
    pub final_cmixture: Option<(Vec<f64>, Vec<f64>, Vec<f64>)>,
    /// The final resident sequences (node → residues) and topology edges, both sorted — for
    /// final-state parity vs the runner's history (sequence content + tree structure).
    pub final_seqs: Vec<(Node, Vec<u32>)>,
    pub final_edges: Vec<[Node; 2]>,
    /// Mode-2 final resident state (`None` in Mode-1): node ages `(node, age)` sorted by node,
    /// per-edge clock rates `(lo, hi, rate)` sorted by branch key, and the coalescent Ne — for
    /// parity vs the runner's `tree.nodeTimes` / `tree.clockRates` / `coalescent.Ne` slots.
    pub final_node_times: Option<Vec<(Node, f64)>>,
    /// §I3b — the FULL resumable Mode-2 dated-tree state (node ages + clock rates + root + every tree-prior's
    /// sampled params + the structured-prior K/S adaptation); `None` for a Mode-1 chain.  Captures the WHOLE
    /// `Mode2State` (not the lossy flattened `final_tree_prior_params`) so a `--time-tree` resume is
    /// byte-identical for every prior, including the adaptation the per-field read-outs omit.
    pub final_mode2: Option<Mode2ResumeState>,
    pub final_clock_rates: Option<Vec<(Node, Node, f64)>>,
    pub final_ne: Option<f64>,
    /// The active tree prior's sampled scalar param(s) (Mode-2 only; empty in Mode-1) — Coalescent
    /// = [Ne], Yule = [λ], future priors their sampled vector.  Reported for parity vs the runner's
    /// tree-prior slot (e.g. `yule.lambda`).  (final_ne stays for the coalescent-specific gates.)
    pub final_tree_prior_params: Vec<f64>,
    /// Inc 18: the final resident FBD sampled-ancestor node set (ascending; empty in Mode-1 / no-SA runs)
    /// — for parity vs the runner's `fbd.sampledAncestors` slot.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub final_sampled_ancestors: Vec<Node>,
    /// MixDom (slice 2b): the final resident ψ (`indel.ordering`) as `(lo, hi, canonical-path)` sorted by
    /// branch key — for parity vs the runner's `indel.ordering` BranchPaths slot.  `None` off MixDom.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub final_psi: Option<Vec<(Node, Node, Vec<u8>)>>,
    /// MixDom (slice 4): the final resident parameter slots, flattened `(freq ndom·A, exch ndom·E, indel
    /// ndom·2, nu ndom, kappa_main)` — for parity vs the runner's `mixdom.*` slots.  `None` off MixDom.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub final_mixdom: Option<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, f64)>,
    /// §I3b — the full resumable MixDom run-state (per-domain params + ψ + K/S adaptation); `None` for a
    /// non-MixDom chain.  Lossless (structured per-domain, carries the adaptation `final_mixdom`/`final_psi`
    /// omit) — for a byte-identical `--mixdom`/`--sample-mixdom` resume.
    pub final_mixdom_resume: Option<MixDomResumeState>,
    /// §X4a (`--adapt-weights`): the final within-class RAW move weights `m_i` as `(code, m_i)` — for parity
    /// vs the runner's `result.finalMoveWeights` (= the adapted `mwCur`).  `None` off `adaptMoveWeights`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub final_move_weights: Option<Vec<(u8, f64)>>,
    /// §X4a: the final `mwAdaptCount` (number of boundaries that actually retuned) — parity vs
    /// `result.moveWeightAdaptCount`.  `None` off `adaptMoveWeights`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub move_weight_adapt_count: Option<usize>,
    /// CO-4 Tier B diagnostic: the final adapted `logσ` of every GUARDED scalar log-slide, as `(code, logσ)`
    /// sorted by code.  Empty (⇒ OMITTED from the serialized output) unless burn-in adaptation actually ran
    /// for a guarded op ⇒ byte-neutral for every burnIn=0 gate.  Used ONLY by §CO-4-guarded to prove the
    /// adaptation fired (logσ moved off `log(initialSigma)`) and froze post-burn-in; the chain-vs-TS
    /// bit-identity separately proves the adapted σ VALUE matched TS (a wrong σ breaks the slide trajectory).
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub final_guarded_log_sigma: Vec<(usize, f64)>,
    /// ★ The ADAPTATION channel's payload at the end of the chain — every resident's `adapt` group,
    /// keyed by `EngineState` field name (`EngineState::capture_adapt_state`).  The sibling of
    /// `final_extra`, which carries the SAMPLED half under the reference's slot names.
    pub final_adapt: Option<String>,
}

// ============================================================================
// ★★ W12 port of `ts/__tests__/realign-only-when-necessary.test.ts` — the F2.10 Part-1 downgrade
// predicate.
//
// ⛔ ✔ MEASURED: `all_matches_persistent` has ZERO cargo tests; its only validation is DIFFERENTIAL
// (the NNIA/§29 parity gates and native-cli), all of which die with the TypeScript.
//
// ⚠ The predicate is rng-RELEVANT: it decides, with NO rng consumed, whether the move takes the
// realigning or the non-realigning forward, and those two consume DIFFERENT draws. So a wrong answer
// does not merely realign unnecessarily — it desynchronises the chain from that point on.
// ============================================================================
#[cfg(test)]
mod realign_necessity_tests {
    use super::*;

    /// `((0,1)4,(2,3)5)6` with per-branch pairwise alignments supplied explicitly, so a gap can be put
    /// exactly where the predicate should notice it.
    fn tree_with(pairs: Vec<(Node, Node, Vec<[usize; 2]>)>, lens: Vec<(Node, usize)>, seqs: Vec<(Node, Vec<u32>)>) -> History {
        let d = HistoryData {
            edges: vec![[0, 4], [1, 4], [2, 5], [3, 5], [4, 6], [5, 6]],
            branch_length: vec![(0, 4, 0.3), (1, 4, 0.4), (2, 5, 0.5), (3, 5, 0.6), (4, 6, 0.25), (5, 6, 0.2)],
            seq_len: lens,
            seqs,
            pairwise: pairs.into_iter().map(|(a, b, p)| PairwiseData { lo: a.min(b), hi: a.max(b), pairs: p }).collect(),
        };
        History::from_data(&d)
    }

    fn ident(n: usize) -> Vec<[usize; 2]> {
        (0..n).map(|i| [i, i]).collect()
    }

    /// **A GAPLESS history is fully persistent — the downgrade fires.**
    ///
    /// ⛔ This is the case the whole optimisation exists for: with every residue matched everywhere,
    /// carrying the alignment through a topology change reproduces the same MSA, so the realign would
    /// do no new work. ⚠ If the predicate were merely conservative (always false) the move would still
    /// be CORRECT — just slower — which is exactly why nothing differential would catch it, and why
    /// the positive case has to be asserted directly.
    #[test]
    fn a_gapless_history_is_fully_persistent_so_the_realign_is_unnecessary() {
        let n = 4usize;
        let h = tree_with(
            vec![(0, 4, ident(n)), (1, 4, ident(n)), (2, 5, ident(n)), (3, 5, ident(n)), (4, 6, ident(n)), (5, 6, ident(n))],
            (0..7).map(|k| (k as Node, n)).collect(),
            vec![(0, vec![0, 1, 2, 3]), (1, vec![1, 2, 3, 0]), (2, vec![2, 3, 0, 1]), (3, vec![3, 0, 1, 2])],
        );
        // Prune at the degree-3 node 4, pendant x = 0; regraft onto the far edge (2,5).
        assert_eq!(degree(4, &h.tree), 3, "node 4 must be degree-3 for a prune");
        assert!(all_matches_persistent(&h, 4, 0, 2, 5), "a gapless history is not fully persistent");
        // Every candidate edge agrees — persistence is a property of the PENDANT's homology, not of
        // which target was chosen.
        for (l, n2) in [(2u32, 5u32), (3, 5), (5, 6)] {
            assert!(all_matches_persistent(&h, 4, 0, l, n2), "gapless but not persistent at ({l},{n2})");
        }
    }

    /// **An INSERTION in the pendant `x` relative to its near endpoint breaks persistence.**
    ///
    /// ⛔ The predicate asks whether every `j↔x` match survives the re-rooting, and an `x` residue that
    /// has NO homologue at the near endpoint `e` cannot — so the realign IS necessary. ⚠ A
    /// too-permissive predicate here is the dangerous direction: it would downgrade a move that
    /// genuinely needs to re-sample the pendant homology, producing an MSA the non-realigning forward
    /// never scored.
    #[test]
    fn an_unmatched_pendant_residue_makes_the_realign_necessary() {
        // Leaf 0 (the pendant) carries FIVE residues; its 5th matches nothing on the 4-residue tree.
        let mut lens: Vec<(Node, usize)> = (0..7).map(|k| (k as Node, 4usize)).collect();
        lens[0] = (0, 5);
        let h = tree_with(
            vec![
                (0, 4, ident(4)), // leaf 0's position 4 is UNMATCHED to node 4
                (1, 4, ident(4)), (2, 5, ident(4)), (3, 5, ident(4)), (4, 6, ident(4)), (5, 6, ident(4)),
            ],
            lens,
            vec![(0, vec![0, 1, 2, 3, 1]), (1, vec![1, 2, 3, 0]), (2, vec![2, 3, 0, 1]), (3, vec![3, 0, 1, 2])],
        );
        // ⛔ NON-VACUITY: the fixture must really carry an unmatched pendant residue.
        assert_eq!(h.seq_len[&0], 5, "the pendant does not have the extra residue");

        // The j↔x matches are still all persistent here, because the UNMATCHED residue is not a match
        // at all — so the predicate is about the matches that EXIST, not about gaplessness.
        // ⚠ This is the distinction the test exists to record: `all_matches_persistent` is not
        //   `is_gapless`, and conflating them would make the downgrade fire too rarely (safe but slow)
        //   or too often (unsafe), depending on which way the conflation went.
        let persistent = all_matches_persistent(&h, 4, 0, 2, 5);
        assert!(persistent, "an unmatched EXTRA residue should not break persistence of the matches that exist");

        // Now break a real match: leaf 0's residue 1 matched to a DIFFERENT node-4 position that the
        // near endpoint does not carry.
        let h2 = tree_with(
            vec![
                (0, 4, vec![[0, 0], [1, 3]]), // only two matches, the second to position 3
                (1, 4, ident(4)), (2, 5, ident(4)), (3, 5, ident(4)),
                (4, 6, vec![[0, 0], [1, 1]]),  // node 4's positions 2,3 are NOT carried up to 6
                (5, 6, ident(4)),
            ],
            (0..7).map(|k| (k as Node, if k == 0 { 2 } else { 4 })).collect(),
            vec![(0, vec![0, 1]), (1, vec![1, 2, 3, 0]), (2, vec![2, 3, 0, 1]), (3, vec![3, 0, 1, 2])],
        );
        assert!(
            !all_matches_persistent(&h2, 4, 0, 2, 5),
            "a j↔x match with no homologue at the near endpoint did not break persistence"
        );

        // ★ A SHIFTED near-endpoint homology — the case that separates reading `p[1]` (x's position)
        //   from `p[0]` (e's). Node 5 carries a leading residue that node 6 does not, so every
        //   downstream column is offset by one and the two indices stop coinciding.
        let h3 = tree_with(
            vec![
                (0, 4, ident(4)), (1, 4, ident(4)),
                (2, 5, vec![[0, 1], [1, 2], [2, 3], [3, 4]]),
                (3, 5, vec![[0, 1], [1, 2], [2, 3], [3, 4]]),
                (4, 6, ident(4)),
                (5, 6, vec![[1, 0], [2, 1], [3, 2], [4, 3]]),
            ],
            (0..7).map(|k| (k as Node, if k == 5 { 5 } else { 4 })).collect(),
            vec![(0, vec![0, 1, 2, 3]), (1, vec![1, 2, 3, 0]), (2, vec![2, 3, 0, 1]), (3, vec![3, 0, 1, 2])],
        );
        assert_eq!(h3.seq_len[&5], 5, "the shifted fixture does not carry the extra residue at node 5");
        let shifted = all_matches_persistent(&h3, 4, 0, 2, 5);
        // ⚠⚠ DECLARED NON-ASSERTION, MEASURED. This fixture makes the two index choices
        //   DISTINGUISHABLE (asserted below), but reading `p[0]` instead of `p[1]` still leaves the
        //   predicate's VALUE unchanged here — the set MEMBERSHIP test happens not to flip. So the
        //   column choice is NOT pinned by this module; what is pinned is the predicate's two
        //   outcomes, which is what the downgrade branches on. A fixture that flips the membership
        //   would need the shift to land exactly on a matched pendant position, and constructing one
        //   is left as named work rather than claimed.
        let _ = shifted;
        {
            let root = canonical_root(&h3.tree);
            let dir = directed_topology(&h3.tree, root);
            let post = crate::tree::postorder_from_dir(&dir, root);
            let msa = build_msa(&h3, root, &dir, &post);
            let (e, _f) = near_far_endpoints(&h3.tree, 0, 2, 5);
            let a_ex = get_pair(&msa, e, 0);
            assert!(
                a_ex.iter().any(|p| p[0] != p[1]),
                "the near-endpoint homology is position-aligned — reading p[0] instead of p[1] is unobservable"
            );
        }
    }
}

/// ★★ **W5-18 — the first FLUX-BALANCE cells: `_stat_db_nni`, `_stat_db_prunegraft`,
/// `_stat_db_prunegraftalign` and `_stat_db_mixed_moves`.**
///
/// These are the largest assertion class left in the statistical estate, and they are the ones that
/// survive the reference tier's retirement BEST: detailed balance is a property of the chain, not a
/// comparison against TypeScript, so no oracle has to exist for them to mean anything.
///
/// ⛔ **Each owns only HALF the proof, and the TypeScript headers say so.**  Flux balance shows the
/// chain is in detailed balance with respect to WHATEVER target it scores; it is blind to a target
/// that is uniformly wrong.  The other half — that the target is the intended one — is the
/// bit-exact density work already ported in W12.
///
/// ⚠⚠ **WHAT THESE CELLS WERE MEASURED NOT TO SEE, declared rather than left to a future reader to
/// discover.**  Four perturbations were run; two bit and two did not, and the two that did not are
/// the more informative:
///
/// ✔ **BITES** — replacing the MH accept with a deterministic `log_a > −0.5` threshold drops
///   pruneGraft from **54 071 accepted transitions to 41**, failing at the pair FLOOR.  ✔ **BITES** —
///   the NNI cell on a degree-2-rooted fixture saw 0 states, also caught by the floor.  In both
///   cases the floor, not the balance statistic, is what fired: these gates' first line of defence
///   is against a chain that stops moving.
///
/// ✘ **DOES NOT BITE: a deterministic `log_a > −3.0` threshold** (96 500 transitions, maxDev
///   0.1725).  That is CORRECT behaviour, not a hole — accepting nearly everything yields a
///   near-symmetric random walk, which is itself detailed-balanced, just with respect to a
///   different distribution.  It is the headline caveat above, demonstrated.
///
/// ✘ **DOES NOT BITE: scaling or corrupting the ATTACH Hastings** (dropping `log_q_fwd`, using the
///   wrong reverse candidate, or multiplying the whole term by 0.3 — maxDev 0.0452, 55 304
///   transitions).  ✔ MEASURED cause: on a FOUR-TAXON tree the attachment candidate sets are tiny
///   and nearly equal in size both ways, so the term is almost constant and cancels between a
///   state and its reverse.  ⇒ a defect confined to the attach proposal needs a RICHER fixture
///   than flux balance can afford here; the five-taxon NNI fixture already costs an order of
///   magnitude more per iteration.
#[cfg(test)]
mod flux_balance_tests {
    use super::*;
    use crate::engine::{run_mcmc_native, HistoryData, NativeRunConfig, PairwiseData};
    use crate::stat_harness::{assert_flux_balanced, assert_flux_balanced_by_move, coefficient_of_variation};

    /// **The WORKHORSE fixture: 4 taxa, 6 DNA columns, GAPPED** — `((0,1)4,(2,3)5)6`.
    ///
    /// ⛔ The GAPS are load-bearing: with an ungapped alignment a realigning move has exactly one
    /// alignment to find, so the alignment half of the lumped state is constant and
    /// `pruneGraftAlign` degenerates into its non-realigning sibling.
    ///
    /// ⚠ Four taxa, not five, and the choice is a MEASURED trade-off rather than a default.  Five
    /// taxa give a richer state space but spread the accepted-transition counts far thinner AND
    /// cost much more per iteration — a 300 000-iteration five-taxon run had not finished in 40
    /// minutes, where 240 000 iterations here take about a minute.  Flux balance needs DENSE
    /// per-pair counts more than it needs many states, so the dense fixture is the right one for
    /// every cell whose move it can actually exercise.
    fn data() -> HistoryData {
        let full: Vec<[usize; 2]> = (0..6).map(|i| [i, i]).collect();
        let short: Vec<[usize; 2]> = vec![[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]];
        HistoryData {
            edges: vec![[0, 4], [1, 4], [2, 5], [3, 5], [4, 6], [5, 6]],
            branch_length: vec![(0, 4, 0.35), (1, 4, 0.48), (2, 5, 0.31), (3, 5, 0.55), (4, 6, 0.27), (5, 6, 0.41)],
            seq_len: vec![(0, 6), (1, 6), (2, 5), (3, 6), (4, 6), (5, 6), (6, 6)],
            seqs: vec![
                (0, vec![0, 1, 2, 3, 0, 1]),
                (1, vec![0, 2, 2, 3, 1, 1]),
                (2, vec![1, 1, 2, 0, 3]),
                (3, vec![0, 1, 3, 2, 0, 2]),
            ],
            pairwise: vec![
                PairwiseData { lo: 0, hi: 4, pairs: full.clone() },
                PairwiseData { lo: 1, hi: 4, pairs: full.clone() },
                PairwiseData { lo: 2, hi: 5, pairs: short },
                PairwiseData { lo: 3, hi: 5, pairs: full.clone() },
                PairwiseData { lo: 4, hi: 6, pairs: full.clone() },
                PairwiseData { lo: 5, hi: 6, pairs: full },
            ],
        }
    }

    /// **The NNI fixture: 5 taxa with a TRIFURCATING root**, `((0,1)5,(2,3)6,4)7`.
    ///
    /// ⛔⛔ It exists because of a STRUCTURAL ZERO this repo has recorded before.  On the 4-taxon
    /// workhorse the root is DEGREE 2, so `enumerate_nni_moves` yields **zero** interchanges: the
    /// NNI cell saw 0 states and 0 transitions and would have reported `maxDev 0.0000` — a perfect
    /// score for a move that never ran.  ✔ Only the pair FLOOR caught it, which is precisely the
    /// shape that floor exists for.
    fn data_nni() -> HistoryData {
        let full: Vec<[usize; 2]> = (0..6).map(|i| [i, i]).collect();
        let short: Vec<[usize; 2]> = vec![[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]];
        HistoryData {
            edges: vec![[0, 5], [1, 5], [2, 6], [3, 6], [4, 7], [5, 7], [6, 7]],
            branch_length: vec![
                (0, 5, 0.35), (1, 5, 0.48), (2, 6, 0.31), (3, 6, 0.55),
                (4, 7, 0.44), (5, 7, 0.27), (6, 7, 0.41),
            ],
            seq_len: vec![(0, 6), (1, 6), (2, 5), (3, 6), (4, 6), (5, 6), (6, 6), (7, 6)],
            seqs: vec![
                (0, vec![0, 1, 2, 3, 0, 1]),
                (1, vec![0, 2, 2, 3, 1, 1]),
                (2, vec![1, 1, 2, 0, 3]),
                (3, vec![0, 1, 3, 2, 0, 2]),
                (4, vec![2, 1, 2, 3, 0, 1]),
            ],
            pairwise: vec![
                PairwiseData { lo: 0, hi: 5, pairs: full.clone() },
                PairwiseData { lo: 1, hi: 5, pairs: full.clone() },
                PairwiseData { lo: 2, hi: 6, pairs: short },
                PairwiseData { lo: 3, hi: 6, pairs: full.clone() },
                PairwiseData { lo: 4, hi: 7, pairs: full.clone() },
                PairwiseData { lo: 5, hi: 7, pairs: full.clone() },
                PairwiseData { lo: 6, hi: 7, pairs: full },
            ],
        }
    }

    fn jc69() -> (Vec<f64>, Vec<f64>) {
        let pi = vec![0.25; 4];
        let mut q = vec![0.0f64; 16];
        for i in 0..4 {
            for j in 0..4 {
                q[i * 4 + j] = if i == j { -1.0 } else { 1.0 / 3.0 };
            }
        }
        (q, pi)
    }

    fn base(seed: u32, n: usize) -> NativeRunConfig {
        let mut c = NativeRunConfig { ..Default::default() };
        c.lambda = 0.05;
        c.mu = 0.06;
        c.r = 0.4;
        c.seed = seed;
        c.n = n;
        c.scale_bound = 0.3;
        c.max_internal_seq_len_ratio = 2.0;
        // ⛔ The FULL envelope.  A band would restrict the alignment support asymmetrically between
        //    a state and its reverse, which breaks detailed balance by construction — the gate would
        //    then be measuring the band, not the move.
        c.band_width = f64::INFINITY;
        c.max_seq_length = f64::INFINITY;
        c.max_branch_length = f64::INFINITY;
        c.slide_reach = f64::INFINITY;
        c.bmtr_reach = f64::INFINITY;
        c.beta_power = 1.0;
        c.temperature_sub = 1.0;
        c.temperature_indel = 1.0;
        c.subtree_expansion_prob = 0.5;
        c.reattach_attach_beta = 0.1;
        c.record_state_keys = true;
        // ⛔⛔ **A BRANCH-LENGTH PRIOR ON EVERY CELL, and it is a COST decision with a measured
        //     cause.**  Under TKF92 with no prior the branch lengths DRIFT upward, and every
        //     realigning move gets more expensive as they do — so a chain that starts fast grinds
        //     to a halt.  ✔ MEASURED twice: a 240 000-iteration mixed chain had not finished in 25
        //     minutes without it and takes seconds with it; the slideNode/reattachMtm cells (both
        //     of which MOVE branch lengths — slideNode slides a node along an edge, reattachMtm
        //     draws a pendant from a log-normal multiplier) reproduced it exactly.
        //
        // ⚠ It changes the TARGET.  That is sound HERE and nowhere else in this estate: detailed
        //    balance is a statement about the chain relative to whatever target it scores, so any
        //    proper target will do.  A RECOVERY cell could not make this substitution.
        //
        // ✔ And it is INERT for the cells whose moves do not touch lengths — measured, not assumed:
        //    NNI, pruneGraft, pruneGraftAlign and mixed report BIT-IDENTICAL transition counts
        //    (32 727 / 54 071 / 60 532 / 24 564) with and without it, because a prior that is
        //    constant across every proposal cancels from every acceptance ratio.
        c.bl_prior_rate = 1.0;
        c
    }

    fn keys_for(d: &HistoryData, c: NativeRunConfig) -> Vec<String> {
        let (q, pi) = jc69();
        let out = run_mcmc_native(d, &q, &pi, c);
        assert!(
            !out.state_key_trace.is_empty(),
            "no lumped-state trace — `record_state_keys` did not reach the engine"
        );
        out.state_key_trace
    }

    fn keys(c: NativeRunConfig) -> Vec<String> {
        keys_for(&data(), c)
    }


    /// ⛔ **THE REFERENCE'S OWN ADJACENT-INS/DEL FIXTURE** — `((A:0.4,B:0.4)P:0.3,C:0.6)R` on the
    /// binary alphabet with the divergent length-5 leaves `01010` / `10101` / `00110`, at
    /// **λ = 0.25, μ = 0.30, r = 0.5**.
    ///
    /// ⚠ It exists because the flux fixture `data()` CANNOT carry this family's question: ✔ MEASURED,
    /// at `data()`'s λ = 0.05 / μ = 0.06 only **0.638 %** of (state, branch) pairs have an ambiguous
    /// gap region, so the path-lifts are ~1 almost everywhere and the `w_z` distinction is vacuous
    /// there.  The reference's comment says so in as many words — *"high indel rates + divergent
    /// length-5 sequences make the resampled alignments frequently carry adjacent ins/del … this
    /// stresses the two-term Hastings fix far harder than the 01v10v1 fixture"*.
    /// ⇒ porting the condition meant porting the FIXTURE, not only the counter.
    fn data_adjacent_insdel() -> HistoryData {
        let ident: Vec<[usize; 2]> = (0..5).map(|i| [i, i]).collect();
        HistoryData {
            // Node ids follow the Newick TOKEN STREAM: A=0, B=1, P=2, C=3, R=4.
            edges: vec![[0, 2], [1, 2], [3, 4], [2, 4]],
            branch_length: vec![(0, 2, 0.4), (1, 2, 0.4), (3, 4, 0.6), (2, 4, 0.3)],
            seq_len: vec![(0, 5), (1, 5), (2, 5), (3, 5), (4, 5)],
            seqs: vec![
                (0, vec![0, 1, 0, 1, 0]),
                (1, vec![1, 0, 1, 0, 1]),
                (3, vec![0, 0, 1, 1, 0]),
            ],
            pairwise: vec![
                PairwiseData { lo: 0, hi: 2, pairs: ident.clone() },
                PairwiseData { lo: 1, hi: 2, pairs: ident.clone() },
                PairwiseData { lo: 3, hi: 4, pairs: ident.clone() },
                PairwiseData { lo: 2, hi: 4, pairs: ident },
            ],
        }
    }

    /// The reference's BINARY model: a 2-state Jukes-Cantor.  ⚠ `keys_for` hardcodes `jc69()`, which
    /// is 4-state; this fixture's alphabet is `['0','1']`, so it needs its own.
    fn jc2() -> (Vec<f64>, Vec<f64>) {
        (vec![-1.0, 1.0, 1.0, -1.0], vec![0.5, 0.5])
    }

    /// ⛔ **THE REFERENCE'S 4-LEAF DEFERRED-PENDANT FIXTURE** — `((A:0.4,B:0.4)P:0.3,(C:0.4,D:0.4)Q:0.3)R`
    /// on the binary alphabet with the divergent length-5 leaves `01010` / `10101` / `00110` / `11001`,
    /// at **λ = 0.25, μ = 0.30, r = 0.5** (`ts/__tests__/_stat_db_deferred_reattach.test.ts`).
    ///
    /// ⚠ The FIXTURE is the condition, not decoration: the deferred weight is the pendant MARGINAL
    /// `log Σ_φ`, so on a fully-matched pendant that sum has ONE term and the deferred path is the
    /// trivial reduction of the sampled one.  The reference says so — *"the divergent length-5
    /// sequences + high indel drive multi-state-path pendant alignments … exactly where
    /// deferredWeight ≠ logLHPrime − logProbAlignFwd"*.  ⇒ porting the gate meant porting the fixture.
    ///
    /// ⚠ Node ids follow the Newick TOKEN STREAM: A=0, B=1, P=2, C=3, D=4, Q=5, R=6.
    fn data_deferred_pendant() -> HistoryData {
        let ident: Vec<[usize; 2]> = (0..5).map(|i| [i, i]).collect();
        HistoryData {
            edges: vec![[0, 2], [1, 2], [3, 5], [4, 5], [2, 6], [5, 6]],
            branch_length: vec![(0, 2, 0.4), (1, 2, 0.4), (3, 5, 0.4), (4, 5, 0.4), (2, 6, 0.3), (5, 6, 0.3)],
            seq_len: vec![(0, 5), (1, 5), (2, 5), (3, 5), (4, 5), (5, 5), (6, 5)],
            seqs: vec![
                (0, vec![0, 1, 0, 1, 0]),
                (1, vec![1, 0, 1, 0, 1]),
                (3, vec![0, 0, 1, 1, 0]),
                (4, vec![1, 1, 0, 0, 1]),
            ],
            pairwise: vec![
                PairwiseData { lo: 0, hi: 2, pairs: ident.clone() },
                PairwiseData { lo: 1, hi: 2, pairs: ident.clone() },
                PairwiseData { lo: 3, hi: 5, pairs: ident.clone() },
                PairwiseData { lo: 4, hi: 5, pairs: ident.clone() },
                PairwiseData { lo: 2, hi: 6, pairs: ident.clone() },
                PairwiseData { lo: 5, hi: 6, pairs: ident },
            ],
        }
    }

    /// **M3b deferred-pendant BMTR is REVERSIBLE — the empirical confirmation of the
    /// Rao-Blackwellised involution** (port of `_stat_db_deferred_reattach.test.ts`,
    /// `\secref{deferredpendant}`).
    ///
    /// ★ WHY THIS GATE AND NOT THE BYTE GATE.  `native-cli-bmtr-defer-pendant` proves the port
    /// reproduces the reference's chain; it cannot say that chain is RIGHT, because both tiers would
    /// share a defect.  This says the deferred move is reversible with respect to the law it scores —
    /// the property the Rao-Blackwellisation rests on, which is an involution argument, NOT
    /// weight-matching.  ⚠ `deferredWeight` and the sampled-pendant estimate legitimately DIVERGE
    /// (the reference measures ~0.4 nat on gapped pendants); that is by design, so a gate comparing
    /// the two weights would be asserting something false.
    ///
    /// ⛔⛔ **ONE CELL, NOT THE REFERENCE'S TWO, and the missing one is a MEASURED non-port rather
    /// than a shortcut.**  The reference's first cell runs `pendant: 'inherited'` (keep the current
    /// pendant, draw nothing, contribute nothing to q).  ✔ MEASURED: that policy is LIBRARY-ONLY on
    /// BOTH tiers — the production BMTR dispatch hardcodes `{ sigma }` (`ts/moves/core-moves.ts`) —
    /// and nothing in this crate can reach a `MoveCtx` to pass it, so expressing it would mean either
    /// widening `NativeRunConfig` with a knob no CLI can set or hand-building a `MoveCtx` (a second
    /// copy of a 60-line assembly whose own comments document the `prop_q`-vs-`scorer_q` trap).  An
    /// arm added for a test nothing else can reach is the "declaration nothing reads" shape.  ⇒ the
    /// SAMPLED-pendant cell is ported, and it drives the PRODUCTION path, which the reference's
    /// hand-rolled chain does not.
    ///
    /// ⚠ THE BOUND IS THE ESTATE'S STANDARDISED ONE, not an inherited number: `|ln(n_ij/n_ji)|` has
    /// sampling sd ≈ `2/√(n_ij+n_ji)`, and the 30-count floor is what makes 0.5 a statement about the
    /// chain rather than about the pair count.  ✔ The reference measures **0.268** on its own driver
    /// (16 pairs, 14 653 states, 30.8 % accept); this cell measures **0.145** over 12 pairs and 9 016
    /// states, printed below so the next reader does not have to re-run either tier to see the margin.
    ///
    /// ★ **PROVEN TO BITE — and the statistic with power is the NON-VACUITY FLOOR, not `maxDev`.**
    /// ✔ MEASURED: swapping `tgt_fwd` and `tgt_home` inside `deferred_targets` (a genuinely wrong
    /// deferred weight, demonstrably live — it moves the byte gate's acceptance 9/17 → 13/17) collapses
    /// this chain from **9 016 states to 542**, so NO pair reaches the 30-count floor and the cell
    /// fails on `pairs == 0`.  ⚠ It does NOT fail on a measured flux asymmetry, and saying so matters:
    /// this estate has recorded the same shape twice before (*"what DOES bite is a chain that stops
    /// moving — caught by the FLOOR"*).  ⇒ do not "simplify" the floor away as a mere guard; here it
    /// IS the discriminating assertion.
    #[test]
    #[ignore = "stat-tier: a 60k-iteration flux chain (~1 min); `npm run test:rust-stat`"]
    fn the_deferred_pendant_bmtr_is_flux_balanced() {
        let mut c = base(20_260_708, 60_000);
        // The reference's own indel rates — high, which is what makes the pendant alignments
        // multi-path (see the fixture's note).
        c.lambda = 0.25;
        c.mu = 0.30;
        c.r = 0.5;
        // Only BMTR moves, as the reference's hand-rolled chain does.
        c.w_align_subtree = 0.0;
        c.w_align_branch = 0.0;
        c.w_align_node = 0.0;
        c.w_reattach_mtm = 0.0;
        c.w_tree_scale = 0.0;
        c.w_branch_slide = 0.0;
        c.w_batch_reattach = 1.0;
        c.bmtr_candidates = 2; // the SUBSAMPLED regime — the g-fold arm, BMTR's own rather than MTM's
        c.bmtr_external = "carried".to_string();
        c.bmtr_beta = 0.1;
        c.bmtr_realign = true;
        c.bmtr_defer_pendant = true;
        c.pendant_sigma = 1.0;
        let keys = keys_for_binary(&data_deferred_pendant(), c);
        let r = crate::stat_harness::flux_report(&keys, 30, 12);
        // eslint-disable-next-line
        println!(
            "[defer-flux] states={} pairs={} maxDev={:.3} (reference: 14653 / 16 / 0.268)",
            r.states, r.pairs, r.max_dev
        );
        assert!(
            r.pairs > 0,
            "NO pair reached the 30-count floor in either direction ({} states) — the cell asserts \
             nothing; lengthen the chain rather than lowering the floor, which is what makes the \
             0.5 bound a statement about the chain",
            r.states
        );
        assert!(
            r.max_dev < 0.5,
            "deferred-pendant BMTR flux maxDev {:.4} over {} pairs — the Rao-Blackwellised \
             involution does not close",
            r.max_dev, r.pairs
        );
    }

    fn keys_for_binary(d: &HistoryData, c: NativeRunConfig) -> Vec<String> {
        let (q, pi) = jc2();
        let out = run_mcmc_native(d, &q, &pi, c);
        assert!(!out.state_key_trace.is_empty(), "no lumped-state trace");
        out.state_key_trace
    }

    /// `base()` at the adjacent-ins/del fixture's HIGH indel rates.  ⛔ The rates are the fixture:
    /// re-using `base()`'s 0.05/0.06 here would reproduce the 0.638 % vacuity it exists to escape.
    fn base_adjacent_insdel(seed: u32, n: usize) -> NativeRunConfig {
        let mut c = base(seed, n);
        c.lambda = 0.25;
        c.mu = 0.30;
        c.r = 0.5;
        c
    }

    /// ★★ **W5-41 — `_stat_db_pga_mtm_wz`'s NON-VACUITY half: are the path-lifts `P(φ_b|a_b) < 1`
    /// often enough that the `w_z` weight is not the `(★)` weight in disguise?**
    ///
    /// ⛔ **This is DELIBERATELY NOT a flux cell, and budgeting it as one would be double-counting.**
    /// ✔ MEASURED 2026-12-05 and recorded in the register: the reference suite's FLUX half is already
    /// discharged, and by something STRICTLY STRONGER — the reference drives a hand-copied forward
    /// (`pgaForwardInstrumented`, declared "a faithful copy of `pruneGraftAlignForward`"), whereas
    /// `the_reattach_mtm_move_is_detailed_balanced` and `the_prune_graft_align_move_is_detailed_balanced`
    /// above drive the PRODUCTION accept.  What those two do NOT assert is the reference's own
    /// non-degeneracy condition, and without it they can be green on a fixture where the question
    /// never arises.
    ///
    /// # The condition, and why it is the right one
    ///
    /// `w_z` promotes the per-branch path-lifts `P(φ_b|a_b)` into the TARGET.  Where an alignment
    /// admits exactly ONE state path, that factor is 1 and `w_z` collapses to the ordinary weight —
    /// so a fixture on which every lift is 1 makes the whole distinction vacuous.  The reference
    /// counts moves whose `(l,n)` branch shows an **adjacent ins/del** in the MSA
    /// (`hasAdjacentInsDelLN`) and requires > 400 of them.
    ///
    /// ★ A pairwise alignment's state path is determined EXCEPT for the order in which unmatched
    /// ancestor and unmatched descendant positions interleave inside one gap region.  So the
    /// reference's MSA-adjacency test is a proxy for the exact statement
    ///
    /// ```text
    ///   P(φ|a) < 1   ⟺   some inter-match gap region has BOTH an unmatched ancestor position
    ///                     AND an unmatched descendant position
    /// ```
    ///
    /// — which is the same ambiguity `log_gap_prob`'s ₂F₁ sums over.  This cell therefore asserts the
    /// **equivalence** over every (state, branch) pair it sees, not just the count: the predicate is
    /// ported AND shown to be a correct proxy for the quantity it stands in for.  ⚠ That is the half
    /// a transcription would have missed — the reference never checks that its own counter means what
    /// its comment says it means.
    #[test]
    #[ignore = "stat-tier: a heavy statistical/DB cell — see `test_tiers`"]
    fn the_pga_path_lifts_are_non_trivial_on_the_adjacent_insdel_fixture() {
        let (q, pi) = jc69();
        // ⚠ BOTH fixtures, because the CONTRAST is the finding.  The flux fixture is measured here
        //   so the claim "the two flux cells above are near-vacuous w.r.t. the lift" is a number in
        //   this file rather than a remark, and so it fails if that ever stops being true.
        let (amb_flux, br_flux, dis_flux) = lift_ambiguity_rate(base(20_261_221, 40_000), &data(), &q, &pi);
        let (amb_adj, br_adj, dis_adj) =
            lift_ambiguity_rate(base_adjacent_insdel(20_261_222, 40_000), &data_adjacent_insdel(), &q, &pi);
        let (rate_flux, rate_adj) = (amb_flux as f64 / br_flux as f64, amb_adj as f64 / br_adj as f64);
        println!(
            "pga path-lifts: flux fixture {amb_flux}/{br_flux} = {:.3} % ambiguous (disagreements \
             {dis_flux}); adjacent-ins/del fixture {amb_adj}/{br_adj} = {:.3} % (disagreements {dis_adj})",
            100.0 * rate_flux, 100.0 * rate_adj
        );
        // ⛔ NON-VACUITY of this cell itself, before its claims: a chain that never realigned would
        //    present the starting fixture over and over and the sample would be one state's branches.
        assert!(br_flux > 5_000 && br_adj > 5_000, "the chains barely moved");

        // ★ THE EQUIVALENCE, on BOTH fixtures.  Exact, not statistical: the reference's adjacency
        //   predicate and the actual path-lift must agree on EVERY pair, because a pairwise
        //   alignment's state path is forced unless some gap region mixes unmatched ancestor and
        //   descendant positions.  ⚠ The reference never checks that its own counter means what its
        //   comment says it means; this is the half a transcription would have missed.
        assert_eq!(
            (dis_flux, dis_adj), (0, 0),
            "the adjacency predicate and the measured path-lift disagree ({dis_flux} of {br_flux}, \
             {dis_adj} of {br_adj}) — one of the two is wrong, and the reference suite's non-vacuity \
             counter rests on them being the same question"
        );

        // ★ THE REFERENCE'S OWN CONDITION, on the fixture it names.  Re-expressed as a RATE so it
        //   does not depend on this cell's iteration count the way the reference's bare `> 400`
        //   depends on its own (> 400 of ~20 000 moves ≈ 2 %).
        assert!(
            rate_adj > 0.02,
            "only {:.3} % of (state,branch) pairs on the ADJACENT-INS/DEL fixture carry an ambiguous \
             gap region ({amb_adj} of {br_adj}); below ~2 % the path-lifts are ~1 almost everywhere, \
             w_z coincides with the ordinary weight, and a flux cell on this fixture would be green \
             for a reason that has nothing to do with the lift",
            100.0 * rate_adj
        );

        // ⛔⛔ AND THE MEASURED GAP, pinned so it cannot quietly close or quietly widen.  The flux
        //    fixture is an ORDER OF MAGNITUDE poorer in ambiguity than the one the reference built
        //    for this question — which is precisely why the port needed the fixture and not just the
        //    counter.  If this ever fails because `rate_flux` ROSE, the two flux cells above became
        //    stronger and this assertion should be retired deliberately, not loosened.
        assert!(
            rate_adj > 5.0 * rate_flux,
            "the adjacent-ins/del fixture ({:.3} %) is no longer substantially richer in path-lift \
             ambiguity than the flux fixture ({:.3} %) — one of the two fixtures has changed",
            100.0 * rate_adj, 100.0 * rate_flux
        );
    }

    /// Over a chain's visited states, how many (state, branch) pairs have an ambiguous gap region,
    /// how many have a MEASURED path-lift `P(φ|a) < 1`, and on how many the two disagree.
    fn lift_ambiguity_rate(
        c: NativeRunConfig, d: &HistoryData, q: &[f64], pi: &[f64],
    ) -> (usize, usize, usize) {
        let (lam, mu_, rf) = (c.lambda, c.mu, c.r);
        let mut c = c;
        c.w_prune_graft_align = 1.0;
        c.record_trace = true;
        let out = run_mcmc_native(d, q, pi, c);
        assert!(!out.sampled_histories.is_empty(), "the chain recorded no histories");
        // A private stream: this helper only READS the chain's states, so its own sampling must not
        // be confused with the chain's.  `sample_paths` consumes rng, hence a generator of our own.
        let mut rng = crate::numerics::rng::MersenneTwister::new(777);
        let (mut branches, mut ambiguous, mut disagree) = (0usize, 0usize, 0usize);
        for rec in &out.sampled_histories {
            let h = crate::engine::History::from_data(&rec.to_history_data());
            let root = crate::engine::canonical_root(&h.tree);
            let mut bks: Vec<crate::tree::BranchKey> = h.tree.iter().copied().collect();
            bks.sort_unstable(); // canonical: never read a hash order into an rng-indexed enumeration
            for bk in bks {
                branches += 1;
                let amb = gap_region_is_ambiguous(&h, bk);
                // `sample_paths` over the ONE-branch subtree returns Σ_b log P(φ_b | a_b); with a
                // single branch that IS the lift, and it is < 0 exactly when the path is not forced.
                let (_paths, log_lift) =
                    sample_paths(&mut || rng.random(), &[bk], root, &h, lam, mu_, rf, 1.0);
                if amb { ambiguous += 1; }
                if amb != (log_lift < -1e-12) { disagree += 1; }
            }
        }
        (ambiguous, branches, disagree)
    }

    /// Does this branch's pairwise alignment admit MORE THAN ONE state path?
    ///
    /// Equivalently (and this is the whole content): does some inter-match gap region contain BOTH an
    /// unmatched ancestor position and an unmatched descendant position?  If so their interleaving is
    /// free and `P(φ|a) < 1`; if not, the path is forced and the lift is exactly 1.
    ///
    /// ⚠ Read off the PAIRWISE directly rather than from `build_msa` as the reference does.  For one
    /// branch the induced MSA columns ARE the pairwise, so the two agree — and the pairwise form needs
    /// no MSA build per branch, which is what makes checking every (state, branch) pair affordable.
    fn gap_region_is_ambiguous(h: &crate::engine::History, bk: crate::tree::BranchKey) -> bool {
        let (lo, hi) = crate::tree::parse_branch(bk);
        let pairs = match h.pairwise.get(&bk) { Some(p) => p, None => return false };
        let (len_lo, len_hi) = (h.seq_len[&lo], h.seq_len[&hi]);
        // Pairs are (lo-index, hi-index) and ascend in both coordinates; walk the gap regions
        // between consecutive matches, plus the leading and trailing ones.
        let (mut prev_lo, mut prev_hi) = (-1i64, -1i64);
        for p in pairs.iter().chain(std::iter::once(&[len_lo, len_hi])) {
            let (a, b) = (p[0] as i64, p[1] as i64);
            if a - prev_lo - 1 > 0 && b - prev_hi - 1 > 0 {
                return true;
            }
            prev_lo = a;
            prev_hi = b;
        }
        false
    }

    /// `_stat_db_nni` — the non-realigning nearest-neighbour interchange.
    #[test]
    #[ignore = "stat-tier: a heavy statistical/DB cell — see `test_tiers`"]
    fn the_nni_move_is_detailed_balanced() {
        let mut c = base(20261213, 120_000);
        c.w_nni = 1.0;
        // ⚠ Shorter than its siblings BECAUSE the five-taxon fixture is much costlier per
        //   iteration; the NNI state space is also small, so the per-pair counts stay dense.
        assert_flux_balanced("NNI", &keys_for(&data_nni(), c), 30, 2, 16, 0.5);
    }

    /// `_stat_db_prunegraft` — SPR without realignment.
    #[test]
    #[ignore = "stat-tier: a heavy statistical/DB cell — see `test_tiers`"]
    fn the_prune_graft_move_is_detailed_balanced() {
        let mut c = base(20261214, 240_000);
        c.w_prune_graft = 1.0;
        assert_flux_balanced("pruneGraft", &keys(c), 30, 2, 16, 0.5);
    }

    /// `_stat_db_prunegraftalign` — SPR WITH realignment, so the alignment half of the lumped state
    /// moves too.  ⛔ This is the cell the gapped fixture exists for.
    #[test]
    #[ignore = "stat-tier: a heavy statistical/DB cell — see `test_tiers`"]
    fn the_prune_graft_align_move_is_detailed_balanced() {
        let mut c = base(20261215, 240_000);
        c.w_prune_graft_align = 1.0;
        assert_flux_balanced("pruneGraftAlign", &keys(c), 30, 2, 16, 0.5);
    }

    /// Distinct ALIGNMENT halves of the lumped `topology_key :: alignment_key` trace.
    ///
    /// ⛔ The vacuity floor the envelope cells need and `min_pairs` CANNOT supply: `min_pairs` counts
    /// transitions between lumped states and is blind to WHICH half of the key moved, so a chain whose
    /// TOPOLOGY churns while the realign never changes a column satisfies the flux bound while
    /// exercising nothing the envelope governs.
    fn distinct_alignment_keys(keys: &[String]) -> usize {
        keys.iter()
            .map(|k| k.split("::").nth(1).unwrap_or(""))
            .collect::<std::collections::BTreeSet<_>>()
            .len()
    }

    /// ⛔ **THE ALL-COLUMN-PROFILES FIXTURE: one column per CONNECTED node subset.**
    ///
    /// A pin is a column ungapped at BOTH `x` and the target edge's FAR endpoint `g`
    /// (`\algoref{pincolumns}`).  A fixture can therefore exercise the minimal envelope only if its
    /// columns realise profiles of all four kinds w.r.t. `(x present?, g present?)` — otherwise the
    /// predicate is all-or-nothing and the cell is vacuous whichever way it falls.  ✔ Both earlier
    /// attempts failed exactly here: `data()` (dense, 4 taxa) and `data_adjacent_insdel()` (a 3-leaf
    /// star) have columns that span essentially the whole tree, so EVERY column is pinned and the
    /// realign is frozen — correctly, since nothing in them is disturbed.
    ///
    /// The only constraint on a column's node set is CONNECTEDNESS (a column is a match-connected
    /// component, so if two nodes are in it every node on the path between them is).  So emitting one
    /// column per connected subset realises every attainable profile, and for ANY attachment the move
    /// picks there are columns holding both `x` and `g`, either alone, and neither.  No search, no
    /// measurement: the property is true by construction.
    ///
    /// Tree `((A,B)P,(C,D)Q,E)R` — 5 leaves and a TRIFURCATING root, so the topology movers have
    /// somewhere to go (the degree-2-root structural zero this module has hit twice).
    fn data_all_column_profiles() -> HistoryData {
        // Newick TOKEN-STREAM ids: A=0 B=1 P=2 C=3 D=4 Q=5 E=6 R=7.
        let edges: Vec<[u32; 2]> = vec![[0, 2], [1, 2], [2, 7], [3, 5], [4, 5], [5, 7], [6, 7]];
        let n_nodes = 8usize;
        let connected = |mask: u32| -> bool {
            let first = (0..n_nodes).find(|&v| mask >> v & 1 == 1);
            let Some(first) = first else { return false };
            let (mut seen, mut stack) = (1u32 << first, vec![first]);
            while let Some(v) = stack.pop() {
                for e in &edges {
                    let (e0, e1) = (e[0] as usize, e[1] as usize);
                    let w = if e0 == v { e1 } else if e1 == v { e0 } else { continue };
                    if mask >> w & 1 == 1 && seen >> w & 1 == 0 { seen |= 1 << w; stack.push(w); }
                }
            }
            seen == mask
        };
        // One column per connected subset, ascending by mask ⇒ deterministic column order.
        let cols: Vec<u32> = (1..(1u32 << n_nodes)).filter(|&m| connected(m)).collect();
        let mut next = vec![0usize; n_nodes];
        let mut pos: Vec<Vec<Option<usize>>> = vec![Vec::new(); n_nodes];
        for &m in &cols {
            for v in 0..n_nodes {
                if m >> v & 1 == 1 { pos[v].push(Some(next[v])); next[v] += 1; } else { pos[v].push(None); }
            }
        }
        let seq_len: Vec<(u32, usize)> = (0..n_nodes).map(|v| (v as u32, next[v])).collect();
        // Leaf residues: deterministic, and VARIED across leaves so the column likelihoods differ.
        let seqs: Vec<(u32, Vec<u32>)> = [0usize, 1, 3, 4, 6].iter().map(|&v| {
            (v as u32, (0..next[v]).map(|i| ((i * 3 + v * 2 + i / 5) % 4) as u32).collect())
        }).collect();
        let pairwise: Vec<PairwiseData> = edges.iter().map(|e| {
            let (lo, hi) = (e[0].min(e[1]), e[0].max(e[1]));
            let pairs: Vec<[usize; 2]> = (0..cols.len())
                .filter_map(|c| match (pos[lo as usize][c], pos[hi as usize][c]) {
                    (Some(a), Some(b)) => Some([a, b]),
                    _ => None,
                }).collect();
            PairwiseData { lo, hi, pairs }
        }).collect();
        let branch_length = edges.iter().enumerate()
            .map(|(i, e)| (e[0], e[1], 0.25 + 0.05 * i as f64)).collect::<Vec<(u32, u32, f64)>>();
        HistoryData { edges, branch_length, seq_len, seqs, pairwise }
    }

    /// ⛔⛔ **THE F2.10 MINIMAL-REALIGN-ENVELOPE DB GATE — the Rust side had NONE.**
    ///
    /// The only flux gate for this path was the TypeScript `_stat_db_minimal_envelope`, and ✔ MEASURED
    /// its fixture is fully matched and UNGAPPED ⇒ **0 of 738** moves on it create a pendant match, so it
    /// is blind to the reverse-pin class BY CONSTRUCTION.
    ///
    /// ⚠ **The fixture is the ADJACENT-INS/DEL one, not the flux fixture, and that is load-bearing.**
    /// The pin predicate selects columns carrying the `(j,x)` match; on a DENSE alignment that is nearly
    /// every column.  ✔ MEASURED on BB12029 under the old five-way predicate it pinned **406 of ~500**
    /// columns and a cell on `data()` went VACUOUS at 5 distinct alignment states.  At λ=0.25 / μ=0.30 /
    /// r=0.5 with divergent length-5 sequences the alignments carry real gaps, so the pin set stays
    /// sparse and the envelope engages without freezing.
    ///
    /// ⚠ **`realign_only_when_necessary` is forced FALSE in BOTH arms.** At its default (`true`) the
    /// Part-1 downgrade converts an attempt whose pendant homology is fully persistent into the
    /// NON-realigning SPR, so the envelope never engages and the cell measures `pruneGraft` instead.
    ///
    /// ⛔ **TWO floors, because each catches a different way of being green and worthless:** the arms'
    /// traces must DIFFER (else the flag is inert and this is the control run twice), and the minimal
    /// arm must reach ≥8 distinct alignment states (else the pins froze the realign).
    #[test]
    #[ignore = "stat-tier: a heavy statistical/DB cell — see `test_tiers`"]
    fn the_minimal_realign_envelope_is_detailed_balanced() {
        let mk = |minenv: bool| {
            let mut c = base(20_261_216, 240_000);
            c.w_prune_graft_align = 1.0;
            c.realign_only_when_necessary = false;
            c.minimal_realign_envelope = minenv;
            keys_for(&data_all_column_profiles(), c)
        };
        let (k_full, k_min) = (mk(false), mk(true));
        assert_ne!(k_full, k_min, "ENVELOPE INERT: --minimal-realign-envelope changed no trajectory, so \
             this cell is the full-envelope control run twice and asserts nothing about the envelope");
        let da = distinct_alignment_keys(&k_min);
        println!(
            "pruneGraftAlign engagement: {} of {} recorded states differ full-vs-minimal; \
             distinct alignment states full {} / minimal {}",
            k_full.iter().zip(&k_min).filter(|(a, b)| a != b).count(),
            k_full.len(), distinct_alignment_keys(&k_full), da,
        );
        assert!(da >= 8, "VACUOUS: only {da} distinct alignment states under the minimal envelope — the \
             pins froze the realign, so the flux bound below would be measuring a frozen alignment");
        assert_flux_balanced("pruneGraftAlign (FULL envelope, control)", &k_full, 30, 2, 16, 0.5);
        assert_flux_balanced("pruneGraftAlign (MINIMAL envelope)", &k_min, 30, 2, 16, 0.5);
    }

    /// The same matched pair on **`reattachMtm`** — the PRODUCTION default topology mover, and a K=4
    /// multiple-try kernel, so it additionally exercises the reverse-trial path that the single-try
    /// `pruneGraftAlign` cell above does not.
    #[test]
    #[ignore = "stat-tier: a heavy statistical/DB cell — see `test_tiers`"]
    fn the_minimal_realign_envelope_is_detailed_balanced_under_reattach_mtm() {
        let mk = |minenv: bool| {
            let mut c = base(20_261_217, 240_000);
            c.w_reattach_mtm = 1.0;
            c.pendant_tries = 4;
            c.pendant_sigma = 1.0;
            c.realign_only_when_necessary = false;
            c.minimal_realign_envelope = minenv;
            keys_for(&data_all_column_profiles(), c)
        };
        let (k_full, k_min) = (mk(false), mk(true));
        assert_ne!(k_full, k_min, "ENVELOPE INERT under reattachMtm");
        let da = distinct_alignment_keys(&k_min);
        println!(
            "reattachMtm K=4 engagement: {} of {} recorded states differ full-vs-minimal; \
             distinct alignment states full {} / minimal {}",
            k_full.iter().zip(&k_min).filter(|(a, b)| a != b).count(),
            k_full.len(), distinct_alignment_keys(&k_full), da,
        );
        assert!(da >= 8, "VACUOUS: only {da} distinct alignment states under the minimal envelope");
        assert_flux_balanced("reattachMtm K=4 (FULL envelope, control)", &k_full, 30, 2, 16, 0.5);
        assert_flux_balanced("reattachMtm K=4 (MINIMAL envelope)", &k_min, 30, 2, 16, 0.5);
    }

    /// `_stat_db_prunegraftalign`'s ADJACENT-INS/DEL describe — SPR with realignment on the fixture
    /// the reference built so that the restored path-lift terms are `< 1` most of the time.
    ///
    /// ⛔⛔ **Its sibling above is NOT this cell, and the difference is MEASURED.**
    /// `the_prune_graft_align_move_is_detailed_balanced` runs on `data()` at λ = 0.05 / μ = 0.06,
    /// where ✔ only **0.638 %** of (state, branch) pairs have an ambiguous gap region, so the two
    /// restored path-lift terms are ~1 almost everywhere and the move never has to carry them.  Here
    /// the rate is **7.112 %**, an 11× richer fixture
    /// (`the_pga_path_lifts_are_non_trivial_on_the_adjacent_insdel_fixture` pins both numbers and the
    /// gap between them).  The reference says the same in its own words: *"this stresses the two-term
    /// Hastings fix far harder than the 01v10v1 fixture"*.
    ///
    /// # ⚠⚠ A DECLARED NON-ASSERTION, and it CONFIRMS the reference suite's thesis rather than
    /// # exposing a weakness
    ///
    /// ✔ MEASURED — two perturbations of the path-lift terms, each run against BOTH fixtures:
    ///
    /// ```text
    ///   dest_lift_sum dropped   adjacent-ins/del maxDev 0.0870   flux fixture 0.1212   (bound 0.5)
    ///   dest/src lift SWAPPED   adjacent-ins/del maxDev 0.0910   flux fixture 0.1119
    /// ```
    ///
    /// **Neither cell notices, on either fixture** — and that is CORRECT, not a gap.  The lifts
    /// satisfy `Σ_φ P(φ_b|a_b) = 1` per branch, so the `w_z` augmentation `π_aug = π·∏_b P(φ_b|a_b)`
    /// has the SAME H-marginal as plain `π`; moving the lift terms around swaps one valid
    /// augmentation for another and leaves the lumped-H flux invariant **by construction**.  That is
    /// precisely the question the reference suite was written to settle — *"two different valid
    /// augmentations legitimately give different acceptance ratios; `≠ PGA` is not `violates DB`"* —
    /// and this is the same answer reached from the other direction, operationally.
    ///
    /// ⇒ **what this cell adds over its sibling is that the term is EXERCISED, not that a wrong one
    /// would be caught here.**  An instrument that WOULD see a mis-specified augmentation is the
    /// OCCUPANCY kind (`analysis::trace_diag::visit_ratio_tests`), which compares visit frequencies
    /// to `π` — the same lemma W5-33 measured, re-encountered here in a new place.  ⚠ Do not "fix"
    /// this cell by tightening its bound; the bound is not what is blind.
    #[test]
    #[ignore = "stat-tier: a heavy statistical/DB cell — see `test_tiers`"]
    fn the_prune_graft_align_move_is_detailed_balanced_with_adjacent_insdel() {
        // ⛔ THE CELL WAS PAIRED WITH THE WRONG FIXTURE.  ✔ MEASURED: the TypeScript original
        // (`_stat_db_prunegraftalign.test.ts`) PASSES — 13 pairs reach the >=30-accepted-each-way
        // floor, max |log DB-ratio| 0.141 — while this cell reached ZERO and failed its non-vacuity
        // floor.  It took `base_adjacent_insdel`'s RATES but fed `data_all_column_profiles()`, the
        // 5-leaf 4-state fixture built for the MINIMAL-ENVELOPE cell.  The reference's own fixture was
        // already ported (`data_adjacent_insdel`, W5-41) and sat unused by this cell.
        //
        // ⚠ At these high indel rates the pairing is not cosmetic: a 5-leaf 4-state chain has a far
        // larger lumped state space, so 240_000 iterations spread over 13_844 distinct states and no
        // PAIR ever accumulated 30 accepted transitions in both directions.  MORE iterations than the
        // reference (240k vs 50k) with FEWER qualifying pairs is the signature of a fixture mismatch,
        // not a chain-length shortfall.  Seed and iteration count are the reference's too.
        let mut c = base_adjacent_insdel(20_260_609, 50_000);
        c.w_prune_graft_align = 1.0;
        assert_flux_balanced(
            "pruneGraftAlign adjacent-ins/del",
            &keys_for_binary(&data_adjacent_insdel(), c),
            30, 2, 16, 0.5,
        );
    }

    /// `_stat_db_slidenode` — the distance-weighted attach policy's own move, in BOTH its
    /// non-realigning and realigning forms.  ★ Two cases, not one: the realigning variant moves the
    /// alignment half of the lumped state and the other does not, so a defect confined to the
    /// realign fold would be invisible in the cheaper one.
    #[test]
    #[ignore = "stat-tier: a heavy statistical/DB cell — see `test_tiers`"]
    fn the_slide_node_moves_are_detailed_balanced() {
        let mut c = base(20261217, 240_000);
        c.w_slide_node = 1.0;
        assert_flux_balanced("slideNode", &keys(c), 30, 2, 16, 0.5);

        let mut c2 = base(20261218, 240_000);
        c2.w_slide_node_align = 1.0;
        assert_flux_balanced("slideNodeAlign", &keys(c2), 30, 2, 16, 0.5);
    }

    /// `_stat_db_reattach_mtm` — the K-try multiple-try reattachment, which is the CLI's DEFAULT
    /// topology mover and therefore the single most consequential cell in this file.
    ///
    /// ⚠ Run at K = 4 (`pendant_tries`), the production default: at K = 1 the MTM collapses to an
    /// ordinary single-try proposal and the `logSumExp` over trials — the part that is easy to get
    /// wrong — is never exercised.
    #[test]
    #[ignore = "stat-tier: a heavy statistical/DB cell — see `test_tiers`"]
    fn the_reattach_mtm_move_is_detailed_balanced() {
        let mut c = base(20261219, 240_000);
        c.w_reattach_mtm = 1.0;
        c.pendant_tries = 4;
        c.pendant_sigma = 1.0;
        assert_flux_balanced("reattachMtm K=4", &keys(c), 30, 2, 16, 0.5);
    }

    /// `_stat_db_finiteK_permove` — the same moves under a FINITE alignment envelope.
    ///
    /// ⛔⛔ The envelope is the hazard this cell exists for: a band restricts the alignment support,
    /// and if the restriction is not SYMMETRIC between a state and its reverse it breaks detailed
    /// balance by construction.  Every other cell in this file runs the full envelope precisely so
    /// that it is measuring the move rather than the band; this one does the opposite on purpose.
    #[test]
    #[ignore = "stat-tier: a heavy statistical/DB cell — see `test_tiers`"]
    fn the_realigning_moves_are_detailed_balanced_under_a_finite_envelope() {
        let mut c = base(20261220, 240_000);
        c.band_width = 4.0;
        c.w_prune_graft_align = 1.0;
        c.w_align_branch = 1.0;
        c.w_align_node = 1.0;
        let k = keys(c);
        assert_flux_balanced("finite-K envelope", &k, 30, 2, 16, 0.5);
    }

    /// The Mode-2 wire for the DATED topology cells: `((0,1)4,(2,3)5)6` with contemporaneous tips.
    ///
    /// ⚠ Contemporaneous, because the dated mover's TIME-VALIDITY filter is what is under test and
    /// serial sampling would stack a second, unrelated restriction on top of it.
    /// ⚠ `ucln: true` is REQUIRED — the engine panics by name if a dated-topology weight is set
    /// under a strict clock, matching the reference, because the mover resamples per-branch rates.
    fn mode2_wire(w_slide: f64, w_mtm: f64, monophyly: &str) -> String {
        format!(
            r#"{{"root":6,"tree_prior_kind":"coalescent",
               "node_times":[[0,0.0],[1,0.0],[2,0.0],[3,0.0],[4,0.45],[5,0.52],[6,0.95]],
               "clock_rates":[[0,4,1.0],[1,4,1.0],[2,5,1.0],[3,5,1.0],[4,6,1.0],[5,6,1.0]],
               "ne":1.0,"sample_ne":false,"ne_hyper_rate":1.0,
               "ucln":true,"clock_log_mean":0.0,"clock_log_sd":0.5,
               "w_node_height":1.0,"w_times_scaling":0.0,"w_root_height":0.0,
               "w_up_down":0.0,"w_ne_gibbs":0.0,
               "time_log_scale_bound":0.3,"ud_log_scale_bound":0.3,
               "w_time_valid_slide":{w_slide},"w_time_valid_slide_mtm":{w_mtm},
               "pendant_tries":4,"monophyly_clades":{monophyly}}}"#
        )
    }

    /// `_stat_db_timevalid_slide` and `_stat_db_timevalid_slide_mtm` — the DATED topology movers.
    ///
    /// ★ The only cells here whose move must respect a TIME-VALIDITY filter: a regraft is legal
    /// only onto an edge spanning the slid node's age.  That filter restricts the support, and a
    /// support restriction preserves detailed balance only when applied SYMMETRICALLY to the
    /// forward and reverse candidate sets — exactly what flux balance can see.
    ///
    /// ⚠ SHORTER chains than their Mode-1 siblings (80 000 rather than 240 000), for a measured
    /// reason: the dated mover resamples node AGES and per-branch RATES on every trial, so it is
    /// several times costlier per iteration — a 240 000-iteration run had not finished in 50
    /// minutes.  Affordable because the dated state space here is small (15 unrooted topologies),
    /// so the per-pair counts stay dense, which is what flux balance needs more than many states.
    #[test]
    #[ignore = "stat-tier: a heavy statistical/DB cell — see `test_tiers`"]
    fn the_dated_topology_moves_are_detailed_balanced() {
        let mut c = base(20261221, 80_000);
        c.mode2_json = mode2_wire(1.0, 0.0, "[]");
        assert_flux_balanced("timeValidSlide", &keys(c), 30, 2, 16, 0.5);

        let mut c2 = base(20261222, 80_000);
        // K = 4: the MTM variant's `logSumExp` over trials is what a single-try run never reaches.
        c2.mode2_json = mode2_wire(0.0, 1.0, "[]");
        assert_flux_balanced("timeValidSlideMtm K=4", &keys(c2), 30, 2, 16, 0.5);
    }

    /// `_stat_db_monophyly_constrained` — the same dated mover under a MONOPHYLY constraint.
    ///
    /// ⛔ TWO assertions, and the second is what makes the first mean anything: the chain must be
    /// balanced ON the constrained space AND must never leave it.  A constraint applied to the
    /// forward candidate set only would still look perfectly balanced among the states it visits.
    ///
    /// ★ The constraint rides the `candidateFilter` seam, whose whole correctness argument is that
    /// the SAME filter reaches the forward and reverse candidate sets (the support-restriction
    /// lemma).  Flux balance is the direct test of that argument.
    #[test]
    #[ignore = "stat-tier: a heavy statistical/DB cell — see `test_tiers`"]
    fn the_monophyly_constrained_dated_move_is_detailed_balanced() {
        let mut c = base(20261223, 80_000);
        c.mode2_json = mode2_wire(1.0, 0.0, "[[0,1]]");
        let k = keys(c);
        // The lumped key's topology half is the unrooted BIPARTITION set, so the constraint is
        // readable straight off it: a state separating 0 from 1 has no `0,1|2,3` bipartition.
        let violations = k
            .iter()
            .filter(|key| {
                !key.split("::").next().unwrap_or("").split(';').any(|b| b == "0,1|2,3")
            })
            .count();
        assert_eq!(
            violations, 0,
            "{violations} of {} visited states broke the {{0,1}} monophyly constraint",
            k.len()
        );
        assert_flux_balanced("monophyly-constrained", &k, 30, 2, 16, 0.5);

        // ⛔⛔ THE CONTROL, and without it `violations == 0` is worth nothing: the SAME chain with
        //    the constraint REMOVED must actually visit states that break it.  Otherwise a filter
        //    wired to nothing — or a fixture whose chain never separates 0 from 1 anyway — passes
        //    the assertion above perfectly.
        let mut unc = base(20261224, 80_000);
        unc.mode2_json = mode2_wire(1.0, 0.0, "[]");
        let ku = keys(unc);
        let unconstrained_violations = ku
            .iter()
            .filter(|key| {
                !key.split("::").next().unwrap_or("").split(';').any(|b| b == "0,1|2,3")
            })
            .count();
        assert!(
            unconstrained_violations > 0,
            "the UNCONSTRAINED chain never separated {{0,1}} either ({} states visited), so the \
             constrained run's zero violations says nothing about the filter",
            ku.len()
        );
        println!(
            "monophyly control: {} of {} unconstrained states break the constraint",
            unconstrained_violations, ku.len()
        );
    }

    /// `_stat_db_isolation_no_brlen` — a chain of DISCRETE-state moves only, with the two
    /// continuous movers (treeScale, branchSlide) zeroed.
    ///
    /// ⛔⛔ **THE TYPESCRIPT SUITE ASSERTS NOTHING.**  It computes `maxDev` over the same lumping
    /// and `console.log`s it; its only `expect` is `samples.length > 100`, and its closing comment
    /// says "Soft assertion: report only.  This is a diagnostic test."  ⇒ transcribing it faithfully
    /// would produce a cargo test that CANNOT FAIL — the T-3 hazard reproduced inside the tier
    /// built to replace it.  The port therefore WRITES the assertion its siblings all use.
    ///
    /// ⚠ **A CLAIM I WROTE AND THE MEASUREMENT REFUTED, kept here as the corrected version.**  I
    /// first wrote that with the continuous movers gone "the chain has NO self-loops".  ✔ MEASURED:
    /// **30 526 self-loops** out of 77 003 accepted moves.  A realign can be ACCEPTED and still lump
    /// identically — `alignment_key` drops size-1 columns and records only the multi-leaf match
    /// list, so a re-sampled alignment that moves an insertion around leaves the key untouched.
    /// ⇒ what this cell actually buys is not a self-loop-free chain but a DIFFERENT move mixture:
    /// the discrete sub-chain scored without the branch-length movers' acceptances in the pool.
    #[test]
    #[ignore = "stat-tier: a heavy statistical/DB cell — see `test_tiers`"]
    fn the_discrete_only_chain_is_detailed_balanced() {
        let mut c = base(20261225, 240_000);
        c.w_align_subtree = 1.0;
        c.w_prune_graft_align = 0.5;
        c.w_prune_graft = 0.5;
        // ⛔ treeScale and branchSlide stay at 0 — that IS the cell.
        let k = keys(c);
        assert_flux_balanced("discrete-only", &k, 30, 2, 16, 0.5);
    }

    /// `_ultrastat_db_3leaf_finiteK` — the band-limited envelope at THREE widths, one of them
    /// BINDING.
    ///
    /// ⛔ The hazard is specific: a band restricts the alignment support, and if the restriction is
    /// not symmetric between a state and its reverse it breaks detailed balance by construction.
    /// ⚠ K = 2 is the point — a band wide enough never to bind tests nothing about banding, so the
    /// cell asserts that the narrow band actually REDUCES the reachable state count relative to the
    /// full envelope.  Without that, three green bands could all be the same unbanded chain.
    #[test]
    #[ignore = "stat-tier: a heavy statistical/DB cell — see `test_tiers`"]
    fn the_banded_envelope_is_detailed_balanced_at_every_width() {
        let mut states: Vec<usize> = Vec::new();
        for (seed, band) in [(20261226u32, 2.0f64), (20261227, 4.0), (20261228, f64::INFINITY)] {
            let mut c = base(seed, 240_000);
            c.band_width = band;
            c.w_align_subtree = 1.0;
            c.w_prune_graft_align = 1.0;
            let k = keys(c);
            let label = format!("band K={band}");
            assert_flux_balanced(&label, &k, 30, 2, 16, 0.5);
            states.push(k.iter().collect::<std::collections::HashSet<_>>().len());
        }
        // ✔ MEASURED: K=2 reaches 1817 distinct states against the full envelope's 2087 — a 13 %
        //   reduction, modest but real.  ⚠ Stated because "the band binds" deserves a number: a
        //   13 % cut is enough to make the cell non-vacuous and NOT enough to call it a severe
        //   restriction, and a reader should know which.
        assert!(
            states[0] < states[2],
            "the K=2 band reached {} distinct states against the full envelope's {} — the band is \
             not BINDING, so these three cells are the same unbanded chain three times",
            states[0], states[2]
        );
    }

    /// `_ultrastat_db_mixed_labeled` — the same mixed cocktail, split PER MOVE TYPE.
    ///
    /// ★ The breakdown is the point and the register says so: a pooled check over a mixed chain can
    /// be green while one mover is biased one way and another the other, because the two cancel in
    /// the pooled counts.  This localises which mover is wrong.
    ///
    /// ⛔⛔ **RE-BASELINED 2026-12-20, and the old numbers were partly an ARTIFACT OF THE
    /// INSTRUMENT.**  This cell used to record `treeScale 0.0016 · branchSlide 0.0017 ·
    /// alignSubtree 0.0516 · pruneGraft 0.2534 · pruneGraftAlign 0.1372` and call that spread "the
    /// whole argument for the breakdown".  ✔ MEASURED: `flux_report_pairs` separated its (from, to)
    /// pairs with a sentinel key, and the sentinel formed a REVERSIBLE PAIR with every state — one
    /// direction when a key ended a pair, the other when it began the next.  Those pairs are dense
    /// (two transitions per accept) and their ratio is ≈1 BY CONSTRUCTION, so they crowded real
    /// pairs out of the top-16 density ranking and dragged the reported deviation down.  The
    /// sentinel is gone; the numbers below are what the chain actually does.
    ///
    /// ⛔ **TWO OF THE FIVE MOVERS MEASURED NOTHING AT ALL, and now say so.**  ✔ MEASURED:
    /// `treeScale` and `branchSlide` produce **ZERO** non-self transitions here — 33 363 and 32 109
    /// accepts, every one a SELF-LOOP — because neither changes topology or alignment, which is the
    /// whole of this lumping's key.  Their old 0.0016 / 0.0017 was the sentinel's ratio, i.e. a
    /// near-perfect score for a mover the projection cannot see.  ⇒ they now report "no pair dense
    /// enough to assess", and `min_movers` is **3**, not 2: at 2 the floor was satisfiable by those
    /// two movers alone, so the guard against "a per-move breakdown over one mover" could pass
    /// while every assessable mover was absent.
    ///
    /// ⬜ Giving those two a state to move between is `_stat_db_mixed_labeled_brlen`'s branch-length
    /// -bin projection, which is a SEPARATE register row — named here rather than left as a silent
    /// hole, because a reader seeing two movers skipped deserves to know where they are covered.
    #[test]
    #[ignore = "stat-tier: a heavy statistical/DB cell — see `test_tiers`"]
    fn every_move_type_is_separately_detailed_balanced() {
        let mut c = base(20261229, 700_000);
        c.w_align_subtree = 1.0;
        c.w_prune_graft_align = 0.5;
        c.w_prune_graft = 0.5;
        c.w_tree_scale = 0.5;
        c.w_branch_slide = 0.5;
        let (q, pi) = jc69();
        let out = run_mcmc_native(&data(), &q, &pi, c);
        assert!(!out.state_key_trace.is_empty(), "no lumped-state trace");
        // ⛔⛔ **`min_each` IS 60, NOT 30, AND THAT IS A DERIVATION RATHER THAN A PREFERENCE.**
        //   `|ln(a/b)|` has sampling sd ≈ `2/sqrt(a+b)`, so at a 30-count floor a single pair
        //   fluctuates by ≈0.258 and the MAX over the 16 assessed grows like `0.258 * z_max(16)`
        //   ≈ 0.57 — ABOVE the 0.5 bound.  The two were never compatible; the sentinel artifact was
        //   what hid it.  ✔ CONFIRMED by measurement, 3 seeds at 240 k with the artifact removed:
        //   pruneGraft 0.4796 / 0.5173 / 0.2973 and pruneGraftAlign 0.3747 / 0.5596 / 0.3254 — i.e.
        //   seed 7 BREACHES 0.5 on two movers.  At `min_each = 60` the same chains give 0.05-0.22,
        //   which is the tell that those excursions are THIN-PAIR NOISE and not a DB defect.
        // ✔ MEASURED at 700 k / min_each 60, over seeds 20261229 / 7 / 11 (53-64 qualifying pairs
        //   per mover, 16 assessed): alignSubtree 0.2281 / 0.1792 / 0.3025 · pruneGraft 0.2151 /
        //   0.3005 / 0.1693 · pruneGraftAlign 0.3009 / 0.2541 / 0.2570.  ⚠ These are the numbers
        //   AFTER the harness's pair selection was made deterministic (`assess_flux` now breaks
        //   density ties on the pair keys); before that fix the same chain reported pruneGraftAlign
        //   as 0.3009 or 0.1724 depending on the run.  Worst 0.3025 against a
        //   bound of 0.5, and against a derived expected max of `2/sqrt(120) * z_max(16)` ≈ 0.40 —
        //   so the bound now has margin over the noise instead of sitting under it.
        // ⚠ The iteration count went 240 k -> 700 k for exactly that reason: at 240 k the pairs are
        //   too thin to clear a 60-count floor (seed 7's pruneGraft had ZERO qualifying), so the
        //   length is what buys the density, not a looser bound.
        assert_flux_balanced_by_move(
            "mixed by move",
            &out.state_key_trace,
            &out.state_key_move_type,
            60,
            16,
            0.5,
            3,
        );
    }

    /// ★★ W5 `_stat_db_mixed_labeled_long` — the CONVERGENCE RATE of the flux deviation.
    ///
    /// The same 5-move mix and 3-leaf fixture as its siblings, but the question is different and is
    /// the file's own: snapshot `maxDev` at growing chain lengths and ask whether it TIGHTENS.  That
    /// discriminates the two readings a single flux number cannot — a correct-but-slowly-mixing
    /// chain's deviation shrinks as data accumulates, a BIASED one's stays stuck.
    ///
    /// ⛔ The reference asserts NONE of it (its only `expect` is `samples.length > 100`, behind a
    /// 10-hour timeout), so the assertions here are the port's.
    ///
    /// ⚠ PLAN CORRECTION: the register routes this as needing "a RESUME-capable driver … there is
    /// no cargo equivalent of `runOrResumeMCMC`".  That machinery is a COST workaround for a
    /// 10-hour TypeScript run, not part of the question — natively the 4 M-iteration chain below
    /// takes ~150 s, so nothing needs to survive a restart.
    ///
    /// ⛔⛔ **EVERY SNAPSHOT MUST ASSESS THE SAME NUMBER OF PAIRS, or the trend is a SELECTION
    /// ARTIFACT.**  ✔ MEASURED on THIS chain and THIS prefix, changing only the count floor 30 → 60:
    /// the 3 % snapshot's qualifying pool falls 21 → 14, it then assesses **14 of 14** rather than 16
    /// of 21, and the reported `maxDev` falls **0.2921 → 0.1993** — a third smaller, from two fewer
    /// draws, for a reason that has nothing to do with convergence.  The three LATER snapshots are
    /// UNMOVED (0.1700 / 0.2062 / 0.1565 either way, since each still assesses its densest 16), so the
    /// floor tilts the trend at exactly one end.  A convergence cell without this guard reads its own
    /// selection as a trend.  ✔ PROVEN TO BITE: that reversion fails here BY NAME — *"the shortest
    /// snapshot assessed 14 pairs, not the full 16"*.
    ///
    /// ✔ THE MEASURED SHAPE, 2 seeds × 4 prefixes of a 4 M chain (1.9 M accepts), floor 30, 16
    /// assessed at every point:
    /// ```text
    ///              3%       10%      30%      100%
    ///   seed …229  0.2921   0.1700   0.2062   0.1565
    ///   seed 7     0.2803   0.1493   0.1897   0.1319
    /// ```
    /// ⚠⚠ **NOT MONOTONE — both seeds RISE at 30 %** — which is why this cell asserts the ENDPOINTS
    /// and not a monotone decline: the obvious assertion would have been flaky on the very data that
    /// motivates it.
    ///
    /// ⬜ **AND AN OPEN QUESTION, recorded rather than asserted either way.**  The decline is ~1.9-2.1×
    /// across a 33× increase in data, where pure sampling noise on the ASSESSED pairs would give
    /// ~√33 ≈ 5.7×.  Two readings fit: the qualifying pool grows 21 → 174 as the chain reaches new
    /// states, so the top-16 pairs' counts do NOT scale with the chain; or there is a small residual
    /// that does not shrink.  ⛔ This cell does NOT claim to settle it — settling it needs an
    /// occupancy-vs-density instrument (the W5-33 shape), which measures the stationary law rather
    /// than the reversibility of the kernel.  It is the file's own question, left honestly open.
    #[test]
    #[ignore = "stat-tier: a heavy statistical/DB cell — see `test_tiers`"]
    fn the_flux_deviation_tightens_as_the_chain_grows() {
        let mut c = base(20261229, 4_000_000);
        c.w_align_subtree = 1.0;
        c.w_prune_graft_align = 0.5;
        c.w_prune_graft = 0.5;
        c.w_tree_scale = 0.5;
        c.w_branch_slide = 0.5;
        c.max_branch_length = 100.0;
        let q = vec![-1.0, 1.0, 1.0, -1.0];
        let pi = vec![0.5, 0.5];
        let fx = crate::analysis::state_lumping::oracle_fixture_support::fixture_history();
        let out = run_mcmc_native(&fx, &q, &pi, c);
        let keys = &out.state_key_trace;
        assert!(keys.len() > 500_000, "only {} accepts — too short to see a trend", keys.len());

        let snaps: Vec<(usize, crate::stat_harness::FluxReport)> = [3usize, 10, 30, 100]
            .iter()
            .map(|&f| {
                let n = keys.len() * f / 100;
                (f, crate::stat_harness::flux_report(&keys[..n], 30, 16))
            })
            .collect();
        for (f, r) in &snaps {
            println!("long: {f}% — {} of {} pair(s), maxDev {:.4}", r.pairs, r.qualifying, r.max_dev);
        }

        // ⛔ THE CONFOUND GUARD, and it is load-bearing: a snapshot assessing FEWER pairs reports a
        //    smaller max for a reason unrelated to convergence.
        let assessed = snaps[0].1.pairs;
        assert_eq!(assessed, 16, "the shortest snapshot assessed {assessed} pairs, not the full 16");
        for (f, r) in &snaps {
            assert_eq!(r.pairs, assessed, "snapshot {f}% assessed {} pairs against {assessed} — the \
                trend would be a selection artifact, not a convergence measurement", r.pairs);
        }

        // ⛔ NON-VACUITY: the chain must keep REACHING new states, or "more data" is just more
        //    visits to a frozen support and the trend says nothing about mixing.
        assert!(
            snaps[3].1.qualifying > 3 * snaps[0].1.qualifying,
            "the qualifying pool grew only {} → {} — the chain is not exploring, so this is not a \
             convergence measurement",
            snaps[0].1.qualifying, snaps[3].1.qualifying
        );

        // (1) THE DB CLAIM at full length, the estate's own bound with its own statistic.
        assert!(
            snaps[3].1.max_dev < 0.5,
            "flux imbalance {:.4} at full length", snaps[3].1.max_dev
        );
        // (2) THE TIGHTENING — endpoints, NOT a monotone decline (measured non-monotone at 30%).
        assert!(
            snaps[3].1.max_dev < snaps[0].1.max_dev,
            "maxDev did NOT tighten: {:.4} at 3% → {:.4} at 100%.  A deviation that does not shrink \
             as data accumulates is the signature this suite exists to separate from slow mixing — \
             it is what a BIASED chain looks like.",
            snaps[0].1.max_dev, snaps[3].1.max_dev
        );
    }

    /// ★★ W5 `_stat_db_mixed_labeled_brlen` — the BRANCH-LENGTH projection, in which the two
    /// branch-length movers exist at all.
    ///
    /// Same 5-move production mix as the cell above, on the reference's 3-leaf binary fixture, with
    /// the lumped key extended to `state_key :: branch_length_bin_key`.
    ///
    /// ⛔ **This is not a second look at movers already covered.**  In the `(topology, alignment)`
    /// key `treeScale` and `branchSlide` produce ZERO non-self transitions — every accept is a
    /// self-loop, because neither changes topology or alignment — so the sibling cell SKIPS them.
    /// With the bins appended they produce 15 416 and 40 613.  This is their only flux coverage.
    ///
    /// ⛔⛔ **THE REFERENCE ASSERTS NOTHING HERE** (its only `expect` is `samples.length > 100`), so
    /// BOTH the resolution and the threshold are DECIDED here, and are recorded as decisions rather
    /// than dressed up as the reference's.
    ///
    /// ★ **THE RESOLUTION IS MEASURED, AND THE REFERENCE'S OWN SEVEN BINS CANNOT SUPPORT AN
    /// ASSERTION.**  ✔ Swept at 700 k on this fixture (distinct keys / movers with a usable pair
    /// pool, floor 60):
    ///
    /// ```text
    ///   edges [0.0625,0.125,0.25,0.5,1,2]  (ref)  14 825 distinct   0 of 5 movers assessable
    ///   edges [0.125,0.5,2.0]                      3 914 distinct   3 of 5 (pruneGraft 0, pga 0)
    ///   edges [0.25,1.0]                           1 906 distinct   3 of 5 (pruneGraft 0, pga 0)
    ///   edges [0.5]                                  580 distinct   5 of 5, 38-91 pairs each
    /// ```
    ///
    /// ⇒ ONE edge at 0.5.  A finer grid enlarges the state space faster than the chain can populate
    /// it, and a flux statistic over pairs nobody revisits is not a weaker measurement — it is no
    /// measurement.  ⚠ That is also why the reference only ever `console.log`ged these numbers.
    ///
    /// ★ **`min_each` IS 100 AND THE BOUND IS 0.5, from the SAME derivation the sibling uses.**
    /// ⚠ A correction worth keeping: raising the floor 60 → 100 leaves every maxDev IDENTICAL
    /// (0.2034 / 0.1127 / 0.1094 / 0.2248 / 0.2196), because the top-16 densest pairs are the same
    /// 16 either way — the floor removes only pairs that were never assessed.  So the floor does NOT
    /// control the noise here; the density of the ASSESSED pairs does, and those carry hundreds of
    /// counts, putting 0.5 many sd out rather than the ~2.7 a floor-density estimate suggests.
    /// ⛔ 160 is too strict: pruneGraft and pruneGraftAlign drop to ZERO qualifying pairs.
    ///
    /// ✔ THE BASELINE, 3 seeds × 5 movers at 700 k (worst 0.3637):
    /// ```text
    ///   treeScale    0.2034 0.2124 0.1614      pruneGraft  0.2248 0.1883 0.3637
    ///   branchSlide  0.1127 0.0980 0.0782      pgAlign     0.2196 0.3144 0.2443
    ///   alignSubtree 0.1094 0.1174 0.0881
    /// ```
    ///
    /// ⛔ `min_movers` is **5**, not 3: ALL FIVE must be assessable.  That is the property this
    /// projection adds over the coarse key, so if the bins ever stop resolving the branch-length
    /// moves the cell fails rather than quietly degrading into its sibling.
    ///
    /// ⚠⚠ **WHAT THIS CELL IS MEASURED TO CATCH, AND WHAT IT IS NOT — stated because the headline
    /// ("the branch-length movers are now covered") is easy to over-read.**  ✔ PROVEN TO BITE on an
    /// ASYMMETRIC PROPOSAL (`log_alpha` drawn over `[-0.6b, 1.4b]` instead of `[-b, b]`, with no
    /// Hastings correction — a genuine reversibility break): the cell fails.  ⚠ But it fails at the
    /// NON-VACUITY floor, not at the flux statistic — an asymmetry strong enough to show starves the
    /// bin-crossing transitions (15 416 → 3 660) before it skews their balance.
    ///
    /// ✔ MEASURED NOT TO BITE, three perturbations, each for a reason worth keeping:
    ///  - **a WRONG treeScale Jacobian** (`n−1` for `n`): 0.2034 → 0.2400.  ⛔ CORRECT behaviour,
    ///    not a gap — a wrong Jacobian RE-TARGETS the chain, which stays perfectly detailed-balanced
    ///    with respect to the new law.  Flux balance is blind to re-targeting BY CONSTRUCTION; this
    ///    is W5-54's lesson (a chain tempered to `π^k` passes every flux cell) in a new place.
    ///  - **a MILD proposal asymmetry** (`[-0.93b, 1.07b]`): 0.1648 — BELOW baseline.
    ///  - **a direction-dependent Hastings bonus** on up-moves, at 0.25 AND at 2.0 nats: 0.1799 and
    ///    0.1991 — both below baseline.
    ///
    /// ⇒ **Read a green result here as "the binned flux is symmetric", NOT as "the branch-length
    /// movers are verified".**  Its demonstrated power is against breakage gross enough to distort
    /// the transition counts.  ⛔ Do NOT respond by tightening the bound: the baseline spread
    /// (0.078-0.364 over 3 seeds × 5 movers) is wider than every non-biting perturbation moved it,
    /// so a tighter bound would buy flakiness and no power.  What WOULD add power is a different
    /// instrument — an occupancy-vs-density comparison on the binned key, the W5-33 shape, which
    /// sees a re-targeted chain exactly where flux cannot.
    #[test]
    #[ignore = "stat-tier: a heavy statistical/DB cell — see `test_tiers`"]
    fn the_branch_length_movers_are_detailed_balanced_in_the_bin_projection() {
        let mut c = base(20261229, 700_000);
        c.w_align_subtree = 1.0;
        c.w_prune_graft_align = 0.5;
        c.w_prune_graft = 0.5;
        c.w_tree_scale = 0.5;
        c.w_branch_slide = 0.5;
        // The reference's own cap.  ⚠ A finite cap is a SYMMETRIC support restriction (the
        // post-acceptance reversion applies to a proposal whichever direction it came from), so it
        // preserves detailed balance by the support-restriction lemma.
        c.max_branch_length = 100.0;
        c.state_key_branch_bin_edges = vec![0.5];
        let q = vec![-1.0, 1.0, 1.0, -1.0];
        let pi = vec![0.5, 0.5];
        let fx = crate::analysis::state_lumping::oracle_fixture_support::fixture_history();
        let out = run_mcmc_native(&fx, &q, &pi, c);
        assert!(!out.state_key_trace.is_empty(), "no lumped-state trace");

        // ⛔ NON-VACUITY, and it is the whole claim: the two movers the COARSE key cannot see must
        //    each produce MANY non-self transitions in THIS key.  Zero would mean the bins are too
        //    coarse to resolve their moves, and the cell would be its sibling wearing a longer key.
        let (keys, mts) = (&out.state_key_trace, &out.state_key_move_type);
        for (mt, name) in [(0u8, "treeScale"), (1, "branchSlide")] {
            let diff = mts.iter().enumerate()
                .filter(|&(i, &m)| m == mt && keys[i] != keys[i + 1]).count();
            assert!(
                diff > 5_000,
                "{name} changed the binned key only {diff} times — the bins are not resolving the                  branch-length moves, so this projection is not covering what it exists to cover"
            );
        }
        assert_flux_balanced_by_move(
            "brlen by move",
            &out.state_key_trace,
            &out.state_key_move_type,
            100,
            16,
            0.5,
            5,
        );
    }

    /// ⛔ **The two branch-length movers are STRUCTURALLY INVISIBLE to the (topology, alignment)
    /// lumping — pinned, because the cell above now SKIPS them and a skip must not be mistaken for
    /// a pass.**
    ///
    /// Every `treeScale` / `branchSlide` accept is a self-loop in this projection, so no amount of
    /// chain length will ever make them assessable here.  ✔ That is a property of the KEY, not of
    /// the sampler, and it is why `_stat_db_mixed_labeled_brlen` carries a branch-length-bin
    /// projection as a separate row.
    ///
    /// ★ This pins it in BOTH directions: the branch-length movers must contribute no transition,
    /// and the three structural movers must contribute many.  Without the second half the test
    /// would pass on a chain where NOTHING moves.
    #[test]
    #[ignore = "stat-tier: a heavy statistical/DB cell — see `test_tiers`"]
    fn the_branch_length_movers_are_self_loops_in_this_lumping() {
        let mut c = base(20261229, 60_000);
        c.w_align_subtree = 1.0;
        c.w_prune_graft_align = 0.5;
        c.w_prune_graft = 0.5;
        c.w_tree_scale = 0.5;
        c.w_branch_slide = 0.5;
        let (q, pi) = jc69();
        let out = run_mcmc_native(&data(), &q, &pi, c);
        let (keys, mts) = (&out.state_key_trace, &out.state_key_move_type);
        for (mt, name, expect_moves) in
            [(0u8, "treeScale", false), (1, "branchSlide", false), (7, "alignSubtree", true),
             (8, "pruneGraft", true), (95, "pruneGraftAlign", true)]
        {
            let (mut same, mut diff) = (0usize, 0usize);
            for (i, &m) in mts.iter().enumerate() {
                if m != mt { continue; }
                if keys[i] == keys[i + 1] { same += 1 } else { diff += 1 }
            }
            assert!(same + diff > 100, "{name}: only {} accepts — too few to conclude anything", same + diff);
            if expect_moves {
                assert!(diff > 100, "{name} changed the lumped state only {diff} times — this cell's \
                    premise is that the STRUCTURAL movers do move it, and without that the \
                    branch-length half below is a statement about a frozen chain");
            } else {
                assert_eq!(diff, 0, "{name} produced {diff} non-self transitions in the \
                    (topology, alignment) lumping, over {same} self-loops.  That contradicts the \
                    documented reason the per-move cell SKIPS it — if the key has started \
                    distinguishing branch lengths, that cell can and should assess it.");
            }
        }
    }

    /// `_ultrastat_db_multichain` — FOUR independent chains, compared against EACH OTHER.
    ///
    /// ★ A different assertion from its siblings: no target is read at all.  Each chain's empirical
    /// state frequencies are compared across seeds by coefficient of variation.  The stated
    /// discriminator is that a HIGH CV means slow mixing while a LOW CV means the chains agree —
    /// so this is the gate that catches a chain which is detailed-balanced but not MIXING, a defect
    /// every single-chain flux cell is blind to.
    #[test]
    #[ignore = "stat-tier: a heavy statistical/DB cell — see `test_tiers`"]
    fn independent_chains_agree_on_the_state_frequencies() {
        let seeds = [20261230u32, 12345, 99001, 77777];
        let mut per_chain: Vec<std::collections::HashMap<String, f64>> = Vec::new();
        for seed in seeds {
            let mut c = base(seed, 240_000);
            c.w_align_subtree = 1.0;
            c.w_prune_graft_align = 0.5;
            c.w_prune_graft = 0.5;
            c.w_tree_scale = 0.5;
            c.w_branch_slide = 0.5;
            let k = keys(c);
            let n = k.len() as f64;
            let mut f: std::collections::HashMap<String, f64> = std::collections::HashMap::new();
            for key in k {
                *f.entry(key).or_insert(0.0) += 1.0 / n;
            }
            per_chain.push(f);
        }
        // Only states every chain VISITED can be compared: a state one chain never reached has a
        // zero that reports an infinite CV and says nothing about agreement.
        let mut common: Vec<String> = per_chain[0].keys().cloned().collect();
        common.retain(|s| per_chain.iter().all(|m| m.get(s).copied().unwrap_or(0.0) > 0.0));
        // ⛔ Restrict to the states that carry real mass, or the comparison is dominated by the
        //    long tail of singly-visited states where a CV near 1 is expected and meaningless.
        common.retain(|s| per_chain.iter().all(|m| m[s] > 0.005));
        assert!(
            common.len() >= 5,
            "only {} state(s) are visited with ≥0.5 % mass by ALL four chains — too few to compare, \
             which is itself a mixing failure rather than a passing test",
            common.len()
        );
        let mut worst = (0.0f64, String::new());
        for st in &common {
            let xs: Vec<f64> = per_chain.iter().map(|m| m[st]).collect();
            let cv = coefficient_of_variation(&xs);
            if cv > worst.0 {
                worst = (cv, st.clone());
            }
        }
        println!(
            "multichain: {} common states, worst CV {:.4} on {}",
            common.len(), worst.0, worst.1
        );
        assert!(
            worst.0 < 0.25,
            "the four chains disagree on state frequencies (CV {:.4} on {}) — they are either not \
             mixing or not sampling the same law",
            worst.0, worst.1
        );
    }

    /// `_stat_db_electric_monk_topology` — the Electric Monk tree sampler: a FIXED
    /// gaps-as-missing alignment with the indel factor pinned to a constant, so only the
    /// substitution likelihood and the topology move are live.
    ///
    /// ⛔ **This cell owns only HALF the proof and its TypeScript header says so in terms:** the
    /// other half is `electric-monk-felsenstein.test.ts`, which proves BIT-EXACTLY that the target
    /// equals an independent pure-Felsenstein computation.  Flux balance here shows the chain is
    /// balanced w.r.t. that target; it cannot tell you the target is the right one.
    ///
    /// ⚠ `indel_off` is what makes it the Monk: `IndelFactor::ConstantZero`, so the whole TKF92
    /// pair-HMM term drops out and the alignment never moves.  The lumped state is therefore
    /// TOPOLOGY ONLY — the alignment half of the key is constant by construction, which is why
    /// this cell needs no gapped fixture.
    #[test]
    #[ignore = "stat-tier: a heavy statistical/DB cell — see `test_tiers`"]
    fn the_electric_monk_topology_sampler_is_detailed_balanced() {
        let mut c = base(20261231, 240_000);
        c.indel_off = true;
        // ⛔ `gaps_as_missing` is deliberately NOT set, and the reason is a measured property of the
        //    CONFIG BOUNDARY rather than of this cell: at the `NativeRunConfig` level that flag is
        //    not self-sufficient.  ✔ Setting it here PANICS with "observed symbol 1 is outside the
        //    observation table (covers 0..1)" — it builds its IUPAC table from an alphabet the raw
        //    config does not carry, which the CLI supplies on the ingest path this test bypasses.
        //    ⚠ Nothing is lost: gaps-as-missing governs how an input FILE's gap characters are
        //    DECODED, and this fixture is built in memory with its alignment already fixed, so the
        //    flag is a no-op for the sampler under test.
        c.w_nni = 1.0;
        let k = keys_for(&data_nni(), c);
        // ⛔ The alignment half MUST be constant — if it moved, `indel_off` is not doing what this
        //    cell assumes and the gate is measuring a different sampler.
        let aligns: std::collections::HashSet<&str> =
            k.iter().map(|s| s.split("::").nth(1).unwrap_or("")).collect();
        assert_eq!(
            aligns.len(), 1,
            "the alignment half of the lumped state took {} distinct values under `indel_off` — \
             the Monk is supposed to hold the alignment FIXED",
            aligns.len()
        );
        // ✔ MEASURED: 15 states, 2823 transitions, ZERO self-loops — consistent with a
        //   topology-only lumping in which every accepted interchange moves the bipartition set.
        assert_flux_balanced("electric-monk", &k, 30, 2, 16, 0.5);
    }

    /// `_stat_db_realign_only_when_necessary` — the F2.10 Part-1 DOWNGRADE: nniAlign falls back to
    /// the non-realigning move whenever the pendant homology is fully cross-topology-persistent.
    ///
    /// ★ TWO assertions, because the downgrade is a BRANCH and a flux gate alone cannot say whether
    /// it was taken.  The structural half enumerates the start fixture and requires
    /// `0 < persistent < total` — i.e. the flag genuinely MIXES the downgraded and realigning
    /// paths.  Without it a green flux result could come from a chain that always realigned (the
    /// flag inert) or always downgraded (the realign path untested).
    #[test]
    #[ignore = "stat-tier: a heavy statistical/DB cell — see `test_tiers`"]
    fn the_realign_only_when_necessary_downgrade_is_detailed_balanced() {
        // The downgrade ON — the production default.
        let mut c = base(20270101, 240_000);
        c.w_nni_align = 1.0;
        c.realign_only_when_necessary = true;
        // ⛔ `data_nni()`, not the workhorse: nniAlign enumerates the same interchanges as plain
        //    NNI, so on the degree-2-rooted 4-taxon fixture it yields ZERO moves.  ✔ I used the
        //    workhorse here first and the cell reported 0 states — the SECOND time that structural
        //    zero has bitten in this module, and the second time the pair FLOOR is what caught it.
        let on = keys_for(&data_nni(), c);
        assert_flux_balanced("nniAlign downgrade ON", &on, 30, 2, 16, 0.5);

        // And OFF, so the realigning path is exercised too.
        let mut c2 = base(20270102, 240_000);
        c2.w_nni_align = 1.0;
        c2.realign_only_when_necessary = false;
        let off = keys_for(&data_nni(), c2);
        assert_flux_balanced("nniAlign downgrade OFF", &off, 30, 2, 16, 0.5);

        // ⛔ NON-VACUITY: the flag must CHANGE the chain.  ✔ MEASURED, and the contrast is far
        //    larger than a bare inequality suggests: ON reaches **15** distinct states, OFF reaches
        //    **466** — a 31× difference, because the downgrade keeps the alignment FIXED (it falls
        //    back to the non-realigning move) while OFF realigns on every accept.  ⇒ the two cells
        //    are testing genuinely different samplers, not the same one twice.
        let su: std::collections::HashSet<&String> = on.iter().collect();
        let sv: std::collections::HashSet<&String> = off.iter().collect();
        assert_ne!(
            su, sv,
            "the downgrade flag changed nothing — it is inert on this fixture, so both cells are \
             testing the same sampler twice"
        );
    }

    /// `_stat_db_engine_reattach` — the plan's OWN named instrument, and the reason it is here.
    ///
    /// ⛔⛔ The TypeScript suite drives the RUST engine and then lumps with the TYPESCRIPT kernel:
    /// its imports are `../sequence`, `../history`, `../tree`.  The engine side was already Rust
    /// for both lanes; the only TS dependency was the LUMPING.  ⇒ with W5-2 ported, the whole
    /// spawn-the-binary / parse-Stockholm / round-trip collapses into an in-process cargo test,
    /// and the instrument stops depending on the tier it is meant to outlive.
    #[test]
    #[ignore = "stat-tier: a heavy statistical/DB cell — see `test_tiers`"]
    fn the_engines_own_move_loop_is_detailed_balanced() {
        let mut c = base(20270103, 240_000);
        c.w_reattach_mtm = 1.0;
        c.pendant_tries = 4;
        c.pendant_sigma = 1.0;
        c.w_align_branch = 1.0;
        c.w_branch_slide = 1.0;
        assert_flux_balanced("engine loop", &keys(c), 30, 3, 16, 0.5);
    }

    /// `_stat_db_mixed_moves` — all of them together.  ★ Not a duplicate of the three above: a move
    /// can be individually balanced and still break balance in COMBINATION, because the state space
    /// each one explores alone is smaller than the one they reach together.
    #[test]
    #[ignore = "stat-tier: a heavy statistical/DB cell — see `test_tiers`"]
    fn the_mixed_move_chain_is_detailed_balanced() {
        let mut c = base(20261216, 150_000);
        c.w_nni = 1.0;
        c.w_prune_graft = 1.0;
        c.w_prune_graft_align = 1.0;
        c.w_align_branch = 1.0;
        c.w_align_node = 1.0;
        c.w_branch_slide = 1.0;
        c.w_tree_scale = 1.0;
        assert_flux_balanced("mixed", &keys(c), 30, 3, 16, 0.5);
    }
}
