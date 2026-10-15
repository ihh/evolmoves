# BMTR (batchReattachMTM) -> Rust engine port spec

> Produced by the comprehension workflow wf_e3d9c8ae-67a (2026-10-15). The 3 sub-area maps
> (batched-mtm-core / deferred-pendant / engine-reuse) are in that workflow journal.jsonl.
> This is the synthesis. Phase-1 = sampled-pendant Mode-1 (both regimes, carried+uniform g).

# BMTR → Rust-engine port spec (implementation-ready)

## Architectural premise (decisive, resolves the CLAUDE.md note)

The CLAUDE.md "BMTR Phase I" note describes **Approach B** (reattachMTM byte-untouched, standalone `batchReattachMTM`). **The live TS has since been refactored to Approach A**: BMTR is a *mode* of the single `reattachMTMProposal` engine, selected by `opts.batch` (`ts/mcmc-runner.ts:2740`, `:2884`, batched block `:3287–3483`). `batchReattachMTMProposal` is a thin delegator mapping `BmtrOpts → ReattachOpts{K:1, attach:'uniform', batch:{N,external,beta,reach,deferPendant}}` (`ts/mcmc-runner.ts:3714–3736`). **Port target: a `batch:` arm inside `EngineState::step`, reusing every `reattach_mtm_move` primitive verbatim, not a new standalone kernel.** Confirmed no BMTR scaffolding exists in Rust yet (`rust/src/engine.rs:19691`, `:19836` both name `wBMTR` as unported/0; `w_batch_reattach` is implicitly 0 in `total` at `:19697`).

---

## Part 1 — Concrete step list

### 1.1 MoveType code
Use **`const MT_BMTR: u8 = 116`** (first clean code above the current max 115; 26/61/62 are also free but 116 avoids any term-op adjacency). Add `116 => "batchReattach"` to `builtin_move_name` (`rust/src/runner.rs:46`; the mapping at `:25` currently names it "stay 0"). The gate compares move *names*, so the integer need only be collision-free + mapped. `MoveTraceRecord.move_type` is `u8` — 116 fits.

### 1.2 Config plumbing (NO new wasm positional arg)
Follow the §X5 pattern — extend the `x5_json` config struct, do not add a positional wasm arg (honours [[wasm-api-handwritten-interface]]):
- **`X5Cfg`** (`rust/src/engine.rs:17776–17833`): add `w_batch_reattach: f64` (default 0.0), `bmtr_candidates: usize` (N, default 32), `bmtr_external: String` ("carried"/"uniform", default "carried"), `bmtr_reach: f64` (0 ⇒ map to `f64::INFINITY`), `bmtr_realign: bool` (default true). Reuse the already-positional `attach_beta` (`rust/src/wasm_api.rs:1865`/`:2674`) as the carried-surrogate β (TS `batch.beta ?? 0.1`, `ts/mcmc-runner.ts:3297`). Add `bmtr_defer_pendant: bool` as an accepted-but-must-be-false field for now (see Part 4).
- **`EngineState` fields** (topology-move block `rust/src/engine.rs:18040–18088`): add `w_batch_reattach`, `bmtr_candidates`, `bmtr_external`, `bmtr_reach`, `bmtr_realign` alongside `w_reattach_mtm`/`reattach_k`/`pendant_sigma`/`attach_likelihood` (`:18047–18054`).
- **Unpack** `x5_json → X5Cfg` in `engine_move_chain` / `engine_handle_new` (`rust/src/wasm_api.rs:1824`/`:2637`, already threading `x5_json` at `:1970`/`:2756`) — no signature change.

### 1.3 Dispatch arm (rng-position-critical)
Insert the BMTR arm in `EngineState::step` **immediately after the `reattach_mtm` arm** (`rust/src/engine.rs:19827–19833`) and **before `m2_tvsm`** (`:19838`), matching TS `selectMove` order `reattachMtm → wBMTR → wTVSM → wTVS` (`ts/mcmc-runner.ts:4336–4339`; `MODE1_TOPOLOGY_MOVES` `:1684–1687`). Add `w_batch_reattach` to the cumulative `total` (`:19697`); the arm forks a child rng with the standard seed `(rng.random()*4294967296.0).floor() as u32`, exactly like the reattachMtm arm. BMTR is Mode-1-only (disabled under Mode-2/tkfdp/dynfield) — gate the arm off when `mode2.is_some()`.

### 1.4 The batch move body `batch_reattach_move` (mirrors `ts/mcmc-runner.ts:3294–3482`)
Reuses `reattach_mtm_move`'s pieces (`rust/src/engine.rs:16397`) with a *branch-axis trial set* replacing the K length-try loop:

1. **Prune (fixes j,x; 2 rng draws).** Pick `j` uniformly from **canonically sorted** internal degree-≥3 nodes (TS `:2913`), then `x` uniformly from `j`'s **sorted** neighbours (TS `:2916`). `i=k=l=n` are per-candidate placeholders (`:2919`). Reuse the reattachMtm prune draws unchanged.
2. **Enumerate candidate SET.** `enumerate_undated` = `enumerate_attachment_candidates(tree, j, x, neighbours)` (`rust/src/engine.rs:9051–9069`, canonical sorted-BranchKey order → `Vec<OrientedCandidate{target_branch,i,k,l,n}>` `:8952`), then a **reach filter** via `bfs_node_depths(tree, j) ≤ reach` (`rust/src/engine.rs:5254`; TS `:3311–3313`).
3. **External `g` logits.** `score_g(base, cands) -> Vec<f64>`:
   - `uniform` ⇒ all-zeros (TS `:3338`) ⇒ `log_zg = ln|cands|`.
   - `carried` ⇒ per candidate `β·score_edge(l,n)` via `CarriedClvScorer::new(base,j,x,q,pi,mix,table)` (`rust/src/engine.rs:15864`, `score_edge` `:15985`) — the identical candidate-invariant scorer `reattach_mtm_move` uses (map 3 §3). Include the **degenerate-mixture exact fallback**: when `sub.mix` multi-class AND `history_is_attach_degenerate` (`:9177`), use the exact per-edge score (TS `gSubMulti && historyIsAttachDegenerate`, `:3340`) — the engine's Class-F fallback already does this.
   - `log_zg_fwd = log_sum_exp(g_fwd)` (TS `:3362`).
4. **Regime split.** `exhaustive = N >= cands.len()` (TS `:3363`). (`N = max(1, floor(bmtr_candidates))`.)
   - **Exhaustive:** `trial_idx = 0..cands.len()`; `g` inert ⇒ `g_fold = 0` (TS `:3369`, `:3382`).
   - **Subsampled:** draw `N` indices i.i.d. via `pick_proportional_log(rng, g_fwd)` (already ported `rust/src/engine.rs:9128`; TS `:3370`); per trial `g_fold = g_fwd[bi] − log_zg_fwd` (TS `:3405`).
5. **Forward trial loop (reuse `reattach_weight` verbatim).** For each `bi` in **`cands` order**:
   - `undated_wrapper`: `l_lm = rng()*len_ln` (1 draw, TS `:3180`); `l_mx = log_normal_multiplier_sample(source, pendant_sigma)` (2 draws, Box-Muller — production always resamples, `ts/moves/core-moves.ts:276`); derive `log_q`, `log_q_tilde` (the `log(len_ln)` / `−log q(ℓ_mx)` Jacobian ride inside `log_q`; TS `:3187–3188`).
   - `forward` = `prune_graft_align_forward(...)` (`rust/src/engine.rs:9738`, realign:true) or `prune_graft_forward(...)` (`:9548`, when `bmtr_realign=false` — the `--bmtr-no-realign` path, TS `ts/mcmc.ts:2789–2844`; carries alignment through, align densities 0).
   - `reattach_weight(bd, prior_prime, prior_hist, log_q, log_q_tilde)` (`rust/src/engine.rs:9524–9538`) → `(log_w, log_w_home)`. `prior_prime/prior_hist` built exactly as reattachMtm (`engine_prior + trait_prior_const`, `:16449–16450`, `:16496`).
   - **g-fold:** push `log_w − g_fold` (TS `:3405–3406`). This is the *entire new numeric content* — the branch-selection Hastings distributed into each weight rather than added as a separate `logAttach`.
6. **Select ∝ W (identical to `reattach_mtm_move:16500–16520`).** `log_zf = log_sum_exp(log_ws)`; non-finite ⇒ reject with **no select/accept draw** (TS `:3410`); `target_sel = rng().ln() + log_zf` (1 draw, TS `:3412`); cumulative `log_sum_exp` pick; star-invalid ⇒ fall back to last (TS `:3415`). Winner `star`, `sc = cands[star.bi]`, `h_prime = star.bd.h_prime`.
7. **Reverse reference SET.** `ik_key = make_branch_key(sc.i, sc.k)`; `rev_cands = enumerate_undated(h_prime)`; `home_idx = rev_cands.find(target_branch == ik_key)`, reject if `< 0` (TS `:3448–3449` — the batch analogue of reattachMtm's reverse-reachability guard). `home_g_fold = exhaustive ? 0 : (g_rev[home_idx] − log_zg_rev)` (TS `:3452`).
   - `ref_ws = [star.log_w_home − home_g_fold]` (TS `:3453` — the home stratum; matches `reattach_mtm_move`'s `ref_ws = [star_log_w_home]` seed at `:16549`, here g-fold-adjusted).
   - **Exhaustive:** append `log_w` of every non-home rev candidate (TS `:3454–3460`), each via the same `undated_wrapper + reattach_weight`, **no `pick_proportional_log` draw**.
   - **Subsampled:** append `N−1` reverse trials, each `bi = pick_proportional_log(rng, g_rev)` (1 draw) minus `g_rev[bi] − log_zg_rev` (TS `:3461–3469`).
   - `log_zr = log_sum_exp(ref_ws)`; non-finite ⇒ reject (TS `:3471–3472`).
8. **Accept `min(1, ΣW/ΣW̄)`.** `log_a = log_zf − log_zr + hook.log_hr` — **NO separate `log_attach`** (BMTR folds it into the weights; contrast single-target `:16567`). `accept_draw = rng().ln()` (1 draw, TS `:3480`); accept iff `accept_draw < log_a && respects_length_cap(h_prime, caps)` (`rust/src/engine.rs:10940`). `proposed_extra = with_branch_length_slot(...)`.
9. **Hook refusal.** Mirror reattachMtm's panic (`:16422`): batch + onHistoryProposed-hook + (exhaustive or N>1) ⇒ panic (TS `:3364–3366`); `realignDecoupledFactors` ⇒ refuse (TS `:3301–3304`). (No production term supplies either on BMTR.)

### 1.5 Scorer/peel reuse (Phase-1 minimal)
Reuse the engine's **existing per-candidate `score_edge` + the `CarriedClvScorer` RefCell caches** (`rust/src/engine.rs:15835`) — candidate-invariant, bit-parity by construction (map 3 §3, the §18-fix-2 amortization). `prune_graft_align_forward` already wires `score_external_hprime` for the weight fast path (`:9930–9931`). **Do NOT port** TS `usePeelBatch`'s whole-tree `contentKeyedWholeTreePeel.forEdge` sweep (`ts/mcmc-runner.ts:3077–3113`) — it is bit-identical to re-peel (map 1 §4: "Both OFF ⇒ re-peel ⇒ bit-identical"), so the chain gate reaches 0.00e+0 without it. It is a perf-only follow-up (Part 4).

---

## Part 2 — The N=1 reduction anchor (correctness proof + bit-check gate)

### 2.1 N=1, carried ⇒ `reattachMTM{K:1, attach:'likelihood'}` (the Phase-1 anchor)
With `N=1` and `|cands| ≥ 2`, `exhaustive = false`, so `trial_idx` is ONE `pick_proportional_log(rng, g_fwd)` draw — **the same ∝exp(β·s) branch pick** the likelihood-weighted single-target policy makes (`propose_attachment_point_likelihood`, `rust/src/engine.rs:9228`; TS `likelihoodWeightedAttachmentProposal.sample` `:841–850`). The `score_g` carried logits equal the single-target `scoreAll` logits (same `CarriedClvScorer::score_edge`, same β). The rng order matches term-for-term: pick j, pick x, ∝g branch pick, wrapper (`l_lm`, `l_mx`), forward DP (SamplePaths+SplitAndAlign), selection draw, accept draw ⇒ **the proposed `h'` is bit-identical**.

**logA algebra (the decisive canary call).** Let a=logW, b=gFold, c=logWHome, d=homeGFold. BMTR computes `log_zf = a−b` (logSumExp of a single element is exact), `log_zr = c−d`, so **logA_BMTR = (a−b)−(c−d)**. The single-target computes `log_zf − log_zr + log_attach = (a−c) + (d−b)`, where `log_attach = selection_log_q(rev) − selection_log_q(fwd) = d − b` (`attach_log_hr_likelihood` `:9264`; TS `selectionLogQ` `:747–749`). The four terms {+a,−b,−c,+d} are **algebraically identical** but summed in a different grouping — `((a−b)−(c−d))` vs `((a−c)+(d−b))` — so they differ at the **ULP (~1e-13)** in float, **in TS exactly as in Rust**.

**This ~1e-13 is NOT a canary.** It is an inherent, faithful float-grouping difference between two intentionally-distinct move expressions (BMTR's g-fold is *distributed per-trial into the logSumExp* and cannot be separated for N=1 without special-casing and breaking the N>1 path). TS has the identical residual, pinned at ~1e-13 by `batch-reattach-reduction.test.ts`. The [[machine-precision-residual-is-a-canary]] rule governs **engine-vs-TS** residuals (Part 5's chain gate, which IS 0.00e+0 because Rust-BMTR and TS-BMTR compute the *same* expression) — it does not apply to a BMTR-vs-reattachMTM cross-move reduction.

**Bit-check gate (Rust-internal reduction):**
- **PROVE bit-exact:** proposed `h'` — topology + branch lengths + MSA (every pairwise) — identical between `batch_reattach_move{N:1, external:"carried"}` and `reattach_mtm_move{K:1, attach:"likelihood"}` on the same forked rng. This is the rng-flow identity proof.
- **PROVE decision-identical:** given the same `accept_draw`, the accept/reject verdict matches (the ~1e-13 logA gap cannot flip it on the fixtures).
- **ASSERT (documented, not chased):** `|logA_BMTR − logA_single| ≤ 5e-13`, mirroring TS `batch-reattach-reduction.test.ts`. State explicitly in the gate comment that this is the single tolerated reduction floor and is faithful to TS.

### 2.2 N=1, uniform, dated ⇒ `timeValidSlide` (ships WITH the Mode-2 increment, deferred)
Dated BMTR `{external:"uniform", N:1, reach:∞}`: `score_g` all-zeros ⇒ `pick_proportional_log([0,0,…])` is a uniform pick over the time-valid set — the same selection as the single-target dated uniform `eSel = fwdSet[floor(rng·len)]` (TS `:2975`); the dated wrapper draws (`t_m`, `ρ_mn`, `ρ_mx`) are identical ⇒ reduces to `timeValidSlide` (~1e-15, TS `batch-reattach-dated-reduction.test.ts`). **This anchor is part of the deferred Mode-2 BMTR increment (Part 4), not Phase 1.**

---

## Part 3 — RNG-draw-order landmines (the #1 bit-identity risk)

All draws on the forked child rng (`ctx.forkRng(ctx.rng)`, `ts/moves/core-moves.ts:274`). Exact order, **production exhaustive Mode-1 carried** path (TS map 1 §6):

| # | Event | Draws | Anchor |
|---|---|---|---|
| 1 | pick `j` (`floor(rng()*internalNodes.len)`) | **1** | `:2915` |
| 2 | pick `x` | **1** | `:2918` |
| 3 | `score_g` (carried CLV / uniform) | **0** (deterministic) | `:3361` |
| 4 | `trial_idx` — exhaustive | **0** | `:3369` |
| 4' | `trial_idx` — subsampled: `N × pick_proportional_log` | **N** (1 each) | `:3370` |
| 5a | per candidate: `l_lm = rng()*len_ln` | **1** | `:3180` |
| 5b | per candidate: `l_mx` via `log_normal_multiplier_sample → standard_normal` | **2** (Box-Muller cos) | `:2499–2502`, core-moves `:276` |
| 5c | per candidate: forward DP — `SamplePaths` then `SplitAndAlign` (SMIDE/triad traceback) | variable | `ts/mcmc.ts:2576`, `:2631` |
| 6 | selection `target_sel = rng().ln() + log_zf` | **1** | `:3412` |
| 7 | reverse set — exhaustive: per non-home revCand, wrapper (5a+5b) + forward (5c), **no** `pick_proportional_log` | var | `:3454–3460` |
| 7' | reverse set — subsampled: `(N−1) × pick_proportional_log` + per-draw wrapper+forward | N−1 + var | `:3461–3469` |
| 8 | hook | **0** (production) | `:3473` |
| 9 | accept `rng().ln()` | **1** | `:3480` |

**Landmines, highest-severity first:**
1. **`standard_normal` = EXACTLY 2 draws** (Box-Muller cos variant) per pendant resample. Production always resamples (`pendant:{sigma}`). Getting this to 1 draw (or sin-variant) desyncs the entire chain. The engine already has `log_normal_multiplier_sample`/`standard_normal` from the reattach machinery — reuse unchanged.
2. **`pick_proportional_log` = EXACTLY 1 draw.** Subsampled consumes `N` (fwd) + `(N−1)` (rev) of these; exhaustive consumes **zero** `pick_proportional_log` draws (trial_idx and reverse set are enumerated). A mis-gated `exhaustive` boundary (`N >= cands.len()` must be `>=`, not `>`) flips the entire reverse-set rng budget.
3. **`l_lm` = 1 draw before `l_mx`'s 2 draws** — order is `l_lm` then `l_mx` per candidate (`:3180` before `:3184`).
4. **No `log_attach` draw.** The single-target path's `attach_log_hr_likelihood` is deterministic (0 draws) but BMTR omits it entirely — do not accidentally call it (it would still be 0 draws but would corrupt logA).
5. **Selection draw is `rng().ln()` not `floor(rng()*n)`** (MTM ∝W, `:3412`); the accept draw is also `rng().ln()` (`:3480`). Two log-uniform draws, selection before accept.
6. **Canonical-order invariants (resume/ledger bit-identity, [[canonical-enumeration-ledger-reproducibility]]):** every rng-indexed list must be content-sorted, never Set/insertion order — internal nodes sorted (`:2913`), neighbours sorted (`:2916`), `enumerate_attachment_candidates` iterates sorted BranchKeys (`:9051`, TS `:353`). The engine's `enumerate_attachment_candidates` already sorts; the prune `j`/`x` picks must sort too.
7. **Reject-with-no-draw paths:** non-finite `log_zf` (step 6) and `home_idx < 0` / non-finite `log_zr` (step 7) return BEFORE the accept draw — the rng must not advance past selection in those cases (TS `:3410`, `:3449`, `:3472`).

---

## Part 4 — Phased plan

### Phase 1 (THE smallest faithful increment — build this first)
**Sampled-pendant BMTR, Mode-1 only, both regimes, both externals:**
- MoveType 116 + `X5Cfg`/`EngineState` fields + dispatch arm (Part 1.1–1.4).
- `enumerate_undated` candidate set + reach filter.
- `score_g` carried (reusing existing `CarriedClvScorer::score_edge` + degenerate fallback) and uniform.
- Exhaustive AND subsampled regimes (the g-fold).
- Forward loop reusing `prune_graft_align_forward` (realign:true) + `reattach_weight` verbatim; `prune_graft_forward` for `--bmtr-no-realign`.
- Select ∝W, reverse reference set, accept `min(1,ΣW/ΣW̄)`.
- Reuse existing scorer caches / re-peel (no `usePeelBatch` forEdge sweep).

This reproduces the full default-chain BMTR law bit-for-bit. `w_batch_reattach` defaults 0 ⇒ byte-identical to the current engine when off (a 0.0-add is an exact no-op, `rust/src/engine.rs:19697`).

### DEFER-BY-NAME (each its own adversarial-review-gated increment)
1. **Deferred-pendant RB move (`--bmtr-defer-pendant`).** Rao-Blackwellise `φ_mx`: port `prune_graft_deferred_forward` (midpoint-only forward, placeholder empty pendant, lifts exclude `L_mx` — TS `ts/mcmc.ts:2704–2759`), the `deferred_weight` assembly `getLogForward + mInvisibleSub + logIndelRest − tkf92RootLengthLogProb(Lm)` (TS `ts/reattach-marginal.ts:634–638`), the `batchedDeferredWeights` seam, and `sample_deferred_winner_pendant` (one `AlignNodes` Gibbs draw, winner only, AFTER selection, outside the MTM accept — TS `ts/mcmc.ts:2769–2780`). **Correctness is the matched-reverse INVOLUTION** (same source `tempTree` + midpoint draws as sampled-pendant; only `φ_mx` marginalised then re-drawn), NOT weight-matching (`deferredWeight` and the sampled-pendant estimate diverge ~0.4 nat). Default-OFF ⇒ not a CLI-default gap. Its sub-primitives (`logHistoryRootPSWM`, `smideProbspaceLogForward`, `ColumnLogProb`, `tkf92RootLengthLogProb`, TKF92 `logIndel`) are all already in the engine; the one new numeric is the pendant marginal. Must land AFTER Phase 1 (reuses its MTM scaffolding).
2. **Mode-2 dated BMTR.** The `enumerate_dated` candidate set via `time_valid_edges` (`rust/src/engine.rs:5229`) + `dated_wrapper` (`:16597`) + `datedPriorOf` (coalescent×clock), reach filter, H'-derived reverse times/rates (TS `:3315–3321`, `:3430–3442`). Requires `realign:true` (TS `:3305`). **This increment carries the N=1 uniform dated ⇒ `timeValidSlide` reduction anchor (§2.2).** Production routing never reaches it (BMTR ∈ `MODE1_TOPOLOGY_MOVES`); reachable only via direct config (TS `_stat_db_batch_reattach_dated`). Not a CLI-default gap.
3. **GPU batched Forward (`deferBatchImpl = gpuBatchDeferredForward`).** A perf tier, NOT correctness — the default `tsBatchForward` is the bit-identical reference; a reduced-precision batch must never touch the acceptance arithmetic (`doc/tex/batch-reattach.tex:80–83`). Pairs with increment 1.
4. **`usePeelBatch` whole-tree `forEdge` sweep + N-gated `useFastLogSub`.** Perf-only; bit-identical to Phase-1's re-peel/scorer-cache path (map 1 §4). Adapt the gate `N ≥ kStar(b)` (`rust/src/engine.rs:9722`).
5. **N-candidate trajectory logging** (`--nn-log-trajectories`). Off ⇒ bit-identical; a pure sink, not a kernel change.

**Dependency order:** Phase 1 → (Mode-2 dated ∥ deferred-pendant) → GPU/peel perf tiers. Deferred-pendant depends on `AlignNodes`/`SplitAndAlign`/`SampleMidpoint` already being bit-identical (they are, per CLAUDE.md).

---

## Part 5 — Gate design (`§BMTR` in `engine-logsub-parity.test.ts`)

Section tag **`§BMTR`** (extends the topology-move family, `rust-port.md §15`; NOT §A0 — that is codon substitution plugins). Three gate tiers:

### 5.1 Cargo unit tests (primitives)
- `enumerate_undated` + reach filter == TS candidate set (branch keys, canonical order) across seed×fixture.
- `score_g` carried logits == TS `scoreG` (`makeCarriedCLVScorer.scoreEdge`) and uniform all-zeros; degenerate-mixture exact-fallback fires (multi-class + degenerate host).
- `log_sum_exp([x]) == x` exactly (the reduction-algebra load-bearer).

### 5.2 Reduction anchor (Rust-internal, Phase 1)
`batch_reattach_move{N:1, external:"carried", reach:∞}` vs `reattach_mtm_move{K:1, attach:"likelihood"}`, full envelope, DNA-4 + protein-6/8:
- **Proposed `h'` (topology + BL + MSA) BIT-IDENTICAL** (0.00e+0) — the rng-flow proof.
- **Accept decision identical** under the same `accept_draw`.
- `|logA_BMTR − logA_single| ≤ 5e-13`, documented as the faithful TS-mirrored grouping floor (NOT chased — see §2.1).

### 5.3 Chain gate vs `runMCMC {batchReattach}` (THE correctness gate — must be 0.00e+0)
A mixed chain `treeScale + branchSlide + batchReattach` vs the real TS `runMCMC`, **N=120** (adaptation fires at iter 99), on **4/6/8-taxon × DNA/protein**. Pin the required `MCMCConfig` fields ([[engine-parity-required-config-fields]]): `bandWidth: Infinity`, `batch:{N, external, reach:Infinity, realign:true, deferPendant:false}`, `pendantSigma`, `β` via `reattach_attach_beta`. Assert:
- **0 move-selection mismatches, 0 accept mismatches.**
- **maxHRΔ = 0.00e+0** (exactly — Rust-BMTR and TS-BMTR compute the identical expression; any residual is an unported path, chased per [[machine-precision-residual-is-a-canary]], never deferred as a "floor").
- **Final MSA (every pairwise) + topology + branch lengths BIT-IDENTICAL.**

**Non-vacuity (all must hold across the matrix):**
- BMTR actually selected (move-type count > 0) and actually accepts some proposals.
- **Both regimes exercised:** run with `N ≥ |cands|` (exhaustive) AND `N < |cands|` (subsampled) — size N against each fixture's degree-3 internal count (4-taxon gives a small candidate set, so both are reachable by varying N).
- **Both externals exercised:** `carried` (β=0.1) AND `uniform`.
- `--bmtr-no-realign` (`prune_graft_forward` path) covered in at least one fixture.
- Report the accept counts per regime/external to prove the gate isn't trivially rejecting.

Backstop: port TS `batch-reattach-wasm-parity` semantics as a Rust-vs-TS byte-replay under the engine's deterministic mode.

---

### File:line index (from the maps)
- TS batch block `ts/mcmc-runner.ts:3287–3483`; shared closures `:3156–3285`; `BmtrOpts`/delegator `:3654–3746`; `ReattachOpts.batch` `:2740`; prune `:2884–2920`; select `:3408–3417`; reverse+accept `:3448–3482`; selection primitives `:710–880`, `:2650–2662`; config `:4077–4114`.
- TS forward kernels `ts/mcmc.ts:2470–2844`; deferred `:2704–2780`; reattach-marginal `ts/reattach-marginal.ts:459–639`.
- TS dispatch `ts/moves/core-moves.ts:266–287`; `selectMove` `ts/mcmc-runner.ts:4336–4339`; `MODE1_TOPOLOGY_MOVES` `:1684–1687`; CLI `ts/options-spec.ts:158–164`.
- Rust: `reattach_mtm_move` `rust/src/engine.rs:16397` (MT=9 `:16416`); `prune_graft_align_forward` `:9738`; `prune_graft_forward` `:9548`; `reattach_weight` `:9524`; `PgaBreakdown` `:9500`; `CarriedClvScorer` `:15804` (`score_edge` `:15985`, `score_external_hprime` `:16108`); `enumerate_attachment_candidates` `:9051`; `propose_attachment_point[_likelihood]` `:9075`/`:9228`; `pick_proportional_log` `:9128`; `attach_log_hr_likelihood` `:9264`; `history_is_attach_degenerate` `:9177`; `time_valid_edges` `:5229`; `dated_wrapper` `:16597`; `bfs_node_depths` `:5254`; `k_star` `:9722`; `respects_length_cap` `:10940`; `X5Cfg` `:17776–17833`; EngineState topology fields `:18040–18088`; dispatch `:19697`, `:19827–19838`; `builtin_move_name` `rust/src/runner.rs:29–48`; wasm `rust/src/wasm_api.rs:1824`/`:2637`.
- LaTeX `doc/tex/batch-reattach.tex` (`\secref{batchreattach}`, `\eqnref{batchaccept}` `:62`; deferred-pendant `:85–110`).
- Tests: `batch-reattach-runmcmc.test.ts`, `batch-reattach-reduction.test.ts`, `batch-reattach-dated-reduction.test.ts`, `batch-reattach-wasm-parity.test.ts`, `_stat_db_batch_reattach{,_dated}.test.ts`.