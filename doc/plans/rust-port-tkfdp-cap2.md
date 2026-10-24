# TKF-DP cap-2 (Potts column-clustering) — Rust engine port plan

**Source:** comprehension workflow wf_2f4adefc-54b (2026-10-11, 8 agents). Drives the multi-increment bit-identical (0.00e+0) engine port of the F2.5b cap-2 TKF-DP flagship. Per-aspect specs are in the workflow journal.

> **STATUS (2026-10-11): Inc 1 SHIPPED bit-identical 0.00e+0.** `pair_column_log_prob_partial` (union-set partial-presence kernel) + `tkfdp_ppmarg` (C² pPmarg) + `tkfdp_sub_logl` (fSub+fCoupExcess) + `tkfdp_log_prior` (crp+Potts-normal+α_z-Gamma) + wasm value-gate exports `engine_tkfdp_sub_logl`/`engine_tkfdp_log_prior`. Gate `engine-logsub-parity` §A1-TkfDp-a (3 fixtures: same-presence DNA-4/-6 + a gapped CROSS-presence DNA-4 exercising the inserted/deleted birth factors + SubtreeRoot(union) root): all engine-vs-TS deltas (sub/prior/singleton/H≡0) EXACTLY 0.00e+0, non-vacuous coupling 0.70-1.20 nats. Reuses build_pair_rate_matrix + build_felsenstein_params(_profile_mixture) + crp_log_density + CMixtureResident. Next: Inc 2 (SubFactor::TkfDp + TkfDpResident + engine_move_chain wiring + fixed-partition chain gate).
> **Inc 2 SHIPPED (7fb6a007):** SubFactor::TkfDp + TkfDpResident + x5_json `tkfdp` sub-object + fixed-partition chain gate §A1-TkfDp-b (0.00e+0).
> **Inc 3 SHIPPED:** pottsSlide term-op (code 110) — RW-Metropolis Potts-H slot slide + σ-adapt (iter-99, exp(acc−0.44) clamp[1e-3,10]) + `final_tkfdp_potts` read-out. Gate §A1-TkfDp-c (treeScale+branchSlide+pottsSlide, N=120>99): final Potts H + bl + trajectory 0.00e+0, non-vacuous (47 fired/43 acc, all 10 H entries moved). Next: Inc 4 (reassign-Gibbs sweep, codes 109) + Inc 5 (alphaZSlice, 111).


> **STATUS (2026-10-11): Inc 2 SHIPPED bit-identical 0.00e+0.** `SubFactor::TkfDp(&TkfDpResident)` + `TkfDpResident` (C-mixture base + fixed partition + Potts slot + α_z) wired into `sub_factor_core` (+ `apply_score_accept` + the 2 owner_prior if-else chains, run_move + step); config folded into x5_json (`tkfdp` sub-object, absent ⇒ byte-identical). The Inc-1 `tkfdp_sub_logl`/`tkfdp_log_prior` refactored to take `&History` (the `_from_data` wrappers kept). Gate §A1-TkfDp-b: a FIXED-partition treeScale+branchSlide chain (reassign/potts/alphaZ weights 0) vs runMCMC {columnCRPCap2Prior} on aligned DNA-4/-6 — maxHRΔ=0.00e+0, 0 sel/acc mismatch, final BL bit-identical, non-vacuous (31/35 accepts); default byte-identical (slice-2 + §A0-CAT 0.00e+0). Next: Inc 3 (pottsSlide term-op).


# TKF-DP cap-2 (Potts column-clustering) — Bit-Identical Rust Engine Port Plan

**Status going in:** The ONLY cap-2 Rust that exists is the standalone `rust/src/kernels/felsenstein_paired.rs` pair-CTMC kernel (same-presence only), exported as `pair_column_log_prob_wasm` and driven from TS — it is NOT wired into `engine.rs`. The entire TKF-DP term, its `SubFactor`, its resident, and its 3 term-ops are net-new. The **CAT engine port is the structural template** (it already shares `crp_log_density`, `draw_categorical_log`, `slice_sample`, `sample_normal`, and the canon/coord-key infra). The dominant NEW numeric port is `pairColumnLogProbPartial`.

---


> **Inc 4 SHIPPED 0.00e+0 (reassign-Gibbs sweep, code 109):** `tkfdp_reassign_sweep` (per-column free→weigh→`draw_categorical_log`→seat; ⊥=logα_z+pSmarg(i), open-singleton j=log|B|+pPmarg(i,j)−pSmarg(j); subsample filter, zero draws at subsample=1) + the 109 gibbs arm (always-accept, Δll+Δprior) + `subsample_fraction` + `final_tkfdp_partition`. Gate §A1-TkfDp-d (treeScale+branchSlide+reassign, subsample=1, pairWasm-disabled, H≠0 AND H≡0 × DNA-4/-6): final partition+bl bit-identical, non-vacuous (partition reassigned). Landmines L8/L9/L10/L11/L2 all 0.00e+0 first run. Next: Inc 5 alphaZSlice (code 111).


> **Inc 5 SHIPPED (alphaZSlice, code 111; cap-2 TKF-DP move family Inc 1-5 COMPLETE):** `tkfdp_block_sizes` (msa-first-encounter) + the 111 gibbs slice arm (slice_sample on ln(α_z) vs Ewens crp + Gamma + Jacobian; α_z prior-only ⇒ Δll=0; always-accept) + `alphaz_slice_width` + `final_tkfdp_alphaz`. Gate §A1-TkfDp-e (treeScale+branchSlide+alphaZSlice, Gamma(2,1) prior × DNA-4/-6): CHAIN bit-identical (final α_z + BL + decisions + builtin logHRs all 0.00e+0). ★ The alphaZ gibbs REPORTED logHR carries a value-dependent ~1e-15 #83-class fold-order residual (new_prior−cur_prior full-sumPrior-subtract fold vs TS's runner sumPrior fold; owner VALUES match TS) — DIAGNOSTIC-only (gibbs always-accepts), bounded <1e-12, DEFERRED #106. Inc 1-4 are exact 0.00e+0.

## 1. Gated sub-increments (smallest-first)

Each gate must hit **exactly 0.00e+0** vs TS `runMCMC`. Standard gate matrix: 4/6/8-taxon × protein, **profile-mixture model** (`-m lg-c*.json`, C>1, to exercise the pPmarg C² sum), N>99 (adaptation fires at iter 99), fixed alignment / fixed topology.

### Inc 0 — Codec + scaffolding (folded into Inc 1; no standalone chain gate)
Pure deterministic functions, unit-gated by direct value comparison:
- `columnCoordsKey` (lossless `'K'+count+Σ',id.pos'`, sorted by canonical id) — **reuse CAT's `column_coords_key`**.
- partition codec: `pairClusterId`/`blockClusterId` (sorted coord-keys `.join(':')`), `blockMembersOf` (split `':'`), `partnerOf`.
- `pottsToSlot`/`slotToPotts` (upper-tri **incl diagonal**, row-major, length k(k+1)/2; reflection on unpack).
- `blockSizesFromSlot`, `buildClusterContext` (canonicalRoot + canonicalizeTree + BuildMSA + coord-key↔column maps + injectivity-throw).
- **Reduction anchor:** k = `base.sub.getRepresentativeDense().getSize()` (observed alphabet, NOT C·A).

### Inc 1 — Fixed-partition LIKELIHOOD + PRIORS value gate (RNG-FREE) ★ first real gate
The smallest self-contained gateable unit — the scored likelihood is **pure/deterministic** (no rng at all).
- **NEW port:** `pair_column_log_prob_partial` (the union-set partial-presence kernel, `felsenstein-paired.ts:179-292`) — THE big one; **this is the kernel the `substitution-felsenstein` override always calls**, even for same-presence pairs. Do NOT substitute the same-presence `prune` (differs ~1e-14/1e-9 — landmine L1/L2).
- **NEW port:** `pPmarg` (C² `for n1 {for n2}` logSumExp of `logW[n1]+logW[n2]+P_pair`), `clusterFactorDecomposition` (fSub + fCoupExcess left-fold), `clusterAwareSubstitutionLogL`.
- **NEW port:** the term `logProb` = `crp_log_density` + Σ `normalLogPdf(H_entry;0,σ_H)` over packed slot + optional `logGammaPdf(α_z;shape,rate)`.
- **New engine exports** for the gate: `engine_tkfdp_sub_logl` (== TS `clusterAwareSubstitutionLogL`) and `engine_tkfdp_log_prior` (== TS `columnCRPCap2Prior.logProb`), evaluated on EVOLVED / m-spliced histories.
- **Reduction anchors (both must be 0.00e+0):**
  - **all-singleton partition** ⇒ override ≡ plain `Σ ColumnLogProb` (the engine's existing blocky sub factor — byte-identical).
  - **H≡0 (factorable null)** ⇒ `p_pmarg(i,j) = p_smarg(i)+p_smarg(j)` ⇒ fCoupExcess ≡ 0.
  - **single-class base (C=1)** ⇒ pPmarg collapses to one `pair_column_log_prob_partial`, logW=log 1=0 (simplest sub-anchor).
- **Optional 1a/1b split:** 1a gate on gap-free fixtures (all pairs same-presence — but still matches the *partial* kernel's bytes, not the prune's); 1b adds gapped fixtures exercising cross-presence births. Prefer porting the whole partial kernel in 1a.

### Inc 2 — `SubFactor::TkfDp` + `TkfDpResident` + `tkfdp_json` + fixed-partition CHAIN gate
Wire Inc 1 into the engine's sub-factor dispatch so a chain runs.
- **Gate:** `treeScale + branchSlide` chain under `--sample-tkfdp` with reassign/pottsSlide/alphaZSlice **weights 0**, a NON-trivial fixed partition + Potts H, vs `runMCMC` = 0.00e+0 (final BL + logL, 0 selection/accept mismatches).
- **Reduction anchor:** all-singleton + H≡0 ⇒ byte-identical to a plain profile-mixture `runMCMC`.

### Inc 3 — `pottsSlide` term-op (MH, σ-adapting)
Numerically self-contained (easier to gate than the partition-moving sweep).
- **Reuse `sample_normal`** (Box-Muller, u1-clamp 1e-300). Draw order: `idx = min(len-1, floor(rng·len))` → u1 → u2 (3 rng) + accept. logHR 0 (symmetric); target delta flows through accept. σ-adapt `σ←clamp(σ·exp(acc−0.44),1e-3,10)`, init 0.3, **fires at iter 99 even burnIn=0**.
- **Gate:** `treeScale+branchSlide+pottsSlide`, **N>99**, vs `runMCMC` = 0.00e+0 (final H + BL + logL).

### Inc 4 — `reassignColumns` Gibbs sweep (the partition-moving kernel)
- **Reuse `draw_categorical_log` verbatim** (logSumExp-normalised, `u=rng()` unscaled, `u<=0` non-strict, fallback last).
- **NEW port:** `freeAndWeighColumn` + `seatColumn`, the subsample-filter rng pass, candidate enumeration (⊥ at index 0, then distinct open blocks in first-encounter BuildMSA order), the **cold** seating-weight branch only.
- **Decide gate wasm state up front (landmine L2):** gate with **`setPairWasmDisabled`** so the TS sweep uses `pairColumnLogProbPartial` for same-presence too ⇒ ONE kernel on both TS call-sites AND the engine ⇒ simplest path to 0.00e+0. A follow-up gate with wasm enabled validates the same-presence-prune-in-sweep path (where the sweep must match the native `prune`/WASM bytes while the override matches the partial kernel — the two legitimately disagree at ~1e-9).
- **Gate:** `treeScale+branchSlide+reassign(+pottsSlide)`, **subsampleFraction=1** (zero filter draws), vs `runMCMC` = 0.00e+0 (final partition + H + BL).
- **Reduction anchor:** H≡0 ⇒ partition drifts but likelihood is partition-invariant (the H≡0 invariance check, <1e-9 → drive to 0).

### Inc 5 — `alphaZSlice` (default weight 0)
- **Reuse `slice_sample`/`slice_step_out`/`slice_exponential1` verbatim** (m=50). Internal density uses **first-appearance** block-size order + Ewens+Gamma+Jacobian `+t`.
- **Gate:** under `--sample-tkfdp-alphaz`, N>99, vs `runMCMC` = 0.00e+0 (final α_z + partition + H + BL). Activates the full `logGammaPdf` α_z prior.

---

## 2. Engine integration points (exact seams)

| Concern | Seam | Mirror of |
|---|---|---|
| Sub-factor dispatch | `SubFactor` enum + `sub_factor_core` (`engine.rs:13290-13340`) — add `SubFactor::TkfDp` (TkfDp **owns** the sub factor, replaces the sub path, NOT additive) | CAT's `SubFactor::Cat` |
| Resident | New `tkfdp: Option<TkfDpResident>` field on `EngineState` (`engine.rs:16293/16347/19996`), NOT Copy | `cat: Option<CatResident>` |
| Resident parse | `parse_tkfdp_json` | `parse_cat_json` (`engine.rs:1721-1809`) |
| WASM arg | NEW **`tkfdp_json`** positional arg (empty ⇒ `None` ⇒ byte-identical) + parse + `EngineState` threading | `cat_json` (`wasm_api.rs:1902/2634`) |
| Move-type codes | `term_axes.push` + `run_move` arms at **109 reassign / 110 pottsSlide / 111 alphaZSlice** (current max term-op = 108 ancestral) | CAT codes 78-81 (`engine.rs:17265-17271, 17494-17504, 18331-18449`) |
| Move selection | **Each op needs BOTH `term_axes.push` AND a `selectMove` `total` addend** (the #74 lesson — a new term-op silently never fires otherwise) | CAT op wiring |
| Prior fold | term `logProb` (crp + Potts-N + α_z-Gamma) enters the engine's **flat `sumPrior` in CLI order** for the accept | `cat_log_prior` (`engine.rs:12697-12713`) |
| onHistoryProposed | **NOT wired** this increment (born-repair deferred — fixed-alignment has no column change) | — |

---

## 3. Reuse map

**REUSE VERBATIM (already in `rust/src`):**
- `felsenstein_paired.rs` `build_pair_rate_matrix` (`:57-174`) — Sinkhorn/IPF + gauge-fix + Q_pair rates; already bit-identical to TS. *The partial kernel calls it for coupled branches.*
- `felsenstein_paired.rs` `pair_branch_matrices` + `prune` (`:204-325`) — same-presence joint Felsenstein; reuse **only in the sweep's same-presence path** (WASM-matching), NOT in the override.
- `engine.rs` `crp_log_density` (`:12490`) — CRP/Ewens prior + alphaZ-slice density.
- `engine.rs` `draw_categorical_log` (`:12275`) — reassign seat draw.
- `engine.rs` `slice_sample`/`slice_step_out`/`slice_exponential1` (`:12653-12692`) — alphaZSlice.
- `engine.rs` `sample_normal` (Box-Muller, u1-clamp 1e-300) — pottsSlide.
- `gamma.rs` `log_gamma` (Lanczos g=7) — **the ONE logΓ; do NOT add a second** (the −8.88e-16 singleton term depends on it).
- `crate::matexp::ReversibleExp` — Q_pair exp (reversible by construction; same compiled handle TS routes through via `logExpBlocks`/P0.3).
- probspace `column_log_prob` / `build_felsenstein_params` — **IS `p_smarg` and IS `fSub`** (reuse as-is, same as CAT).
- `column_coords_key` / `canonicalize_tree` / `build_msa` / `subtree_root` / `directed_topology` / `canonical_root` — the CAT coord-key/canon infra.
- `getClassWeight` recompute path (`submat` mirror) — the ~1-ULP canary path.
- `block_gibbs` `log_gamma_pdf` — the Gamma(α_z) prior.
- `CatResident`/`CatWire`/`cat_reassign_sweep`/`cat_log_prior`/`cat_block_sizes(_first_appearance)` — the STRUCTURAL template.

**NEWLY PORT:**
1. `pair_column_log_prob_partial` (union-set partial-presence prune with per-branch coupled/factorised birth factors) — the override's kernel. *No Rust equivalent.*
2. `pPmarg` C² (n1,n2)-outer logSumExp (logW via `getClassWeight`) + p_smarg memo + per-class-pair memo (unbounded `FxHashMap`, no eviction).
3. `clusterFactorDecomposition` (fSub + fCoupExcess left-fold) + `clusterAwareSubstitutionLogL`.
4. Potts slot pack/unpack + `blockSizesFromSlot` + the term `logProb` (crp + Potts normal + α_z Gamma + `normalLogPdf`).
5. Partition slot codec (StringMap across the wasm boundary — reuse the CAT `column.catClass` StringMap codec path).
6. cap-2 reassign sweep (`freeAndWeighColumn`/`seatColumn`, subsample filter, candidate enumeration, cold weights).
7. `PottsSlideOperator` + `AlphaZSliceOperator` bodies.
8. `SubFactor::TkfDp` dispatch + `TkfDpResident` + `parse_tkfdp_json` + `tkfdp_json` arg + the 3 move-type codes.

---

## 4. Consolidated landmines + mitigations

| # | Landmine | Mitigation |
|---|---|---|
| L1 | **Wrong reference kernel:** the override (what enters accept) always uses `pairColumnLogProbPartial`, not the same-presence `prune` (differ ~1e-14). | Port the partial kernel and use it for the override/pPmarg. Same-presence `prune` only in the sweep (WASM-matching). |
| L2 | **WASM-vs-TS ~1e-9 canary** on the pair kernel — a ULP-level *defect*, not a floor. | Diagnose to EXACTLY 0: build Q_pair with byte-identical arithmetic, route exp via `ReversibleExp` (same compiled handle), accumulate Sinkhorn `maxErr` across **both** row+col passes before `<1e-14` break, apply the `nr/nc` gauge-fix. Gate with `setPairWasmDisabled` so TS sweep+override both use the partial kernel. |
| L3 | **getClassWeight canary:** `logW[c]=ln(getClassWeight(c))` = recomputed `Σ_i eqm[c·A+i]` (~1 ULP off raw w_c). | Use the engine's `getClassWeight` recompute path (the cmixture/CAT canary), never raw mixing weight. |
| L4 | **pPmarg logSumExp order:** `for n1 {for n2}` pushing `logW[n1]+logW[n2]+p`. | n1-major loop, left-fold via `crate::math::log_sum_exp`. |
| L5 | **couplingExcess left-fold order:** block cols current-first then remaining-sorted; `e=blockLogLik; for c e−=singletonLogLik(c)`. | Reproduce the order (order-invariant mathematically, pinned for bits). |
| L6 | **Root reads:** p_smarg/P_pair at `canonicalRoot`, but the partial kernel peels at `SubtreeRoot(Pi∪Pj)` — not the chain root (critical for gapped columns). | Partial kernel reads the union-set subtree root. |
| L7 | **detm seam:** `exp/ln` via `crate::detm` (dexp/dln→fdlibm), never bare `f64`. nalgebra `symmetric_eigen` sqrt is NOT detm-routed — native⇔TS match only via the same compiled `ReversibleExp`. | Route all transcendentals through detm; run the gate with the same exp path on both sides (wasm-on, or the shared compiled ReversibleExp). |
| L8 | **Reassign categorical convention:** `drawCategoricalLog` (u=rng() unit, Z=logSumExp, subtract `exp(logW[i]−Z)`, `u<=0`⇒i, fallback last) — NOT ancestral raw-max, NOT triad strict-`<`. | Reuse `draw_categorical_log` verbatim. |
| L9 | **Reassign rng ORDER:** subsample-filter pass FIRST (one rng/UNFLAGGED column, ONLY when subsample<1, short-circuit `flagged \|\| subsample>=1 \|\| rng()<frac`), `prepare` NO rng, then one rng/swept column. subsample=1⇒zero filter draws. | Mirror the `\|\|` short-circuit exactly. Gate at subsampleFraction=1. |
| L10 | **Candidate enumeration order:** ⊥ at index 0, then distinct open blocks in first-encounter BuildMSA order, deduped by cluster-id. | Enumerate in `ctx.msa` order; draw index maps to it. |
| L11 | **Cold-vs-tempered branch:** cold `blkBi−blkB` ≠ tempered-at-T=1 `invTSub·pSi + invTCoup·(blkBi−blkB−pSi)` in IEEE754. | Port the **cold** fast-path exactly; defer tempered (T_coup). `⊥` term `logAlphaZ+pSi ≡ logAlphaZ+1.0·pSi` (exact) so only the candidate term branches. |
| L12 | **CRP singleton term:** n-ary `crpLogDensity` sums `Σ logΓ(s_b)` over EVERY block incl singletons; `logΓ(1)=−8.88e-16` (NOT 0). | Reuse `crp_log_density` (CAT already does the loop); never skip size-1/2 blocks. |
| L13 | **Block-size order:** prior uses SORTED (cat_block_sizes), alphaZ-slice uses FIRST-APPEARANCE (cat_block_sizes_first_appearance). | Match the CAT pattern. (Order-invariant at cap-2 since all logΓ≤0; don't rely on it beyond cap-2.) |
| L14 | **α_z Gamma prior conditional** on `alphaZWeight>0` (else exactly 0); **two Gamma forms** (logProb full `logGammaPdf`; slice drops the normaliser, adds `+t` Jacobian). | Branch `logProb` the same way; keep the two Gamma forms distinct. |
| L15 | **coord-key = lossless `columnCoordsKey`**, NOT `columnDataHash` (FNV, collides duplicate-content columns). Singleton ABSENT from the map. | Use the lossless key; injectivity-throw; derive M from MSA column count, not map size; loud throw on stale member. |
| L16 | **Canonical ids:** engine `canonical_root`/`directed_topology` must equal `canonicalizeTree` ids (leaves by name then node-id, internals post-order) or partition keys misalign. | Verify against CAT (which already relies on this). |
| L17 | **FxHashMap/Set iteration order** feeding f64 sums / rng→candidate / diff. | Canonicalize (BTreeMap ascending / BuildMSA order) — the ledger-reproducibility rule. |
| L18 | **potts_sigma adapts at iter 99 even burnIn=0** (isFirstPostBurnIn). | Port the adapt; **gate N>99**. |
| L19 | **Potts slot** upper-tri **incl diagonal**, k(k+1)/2; slide picks a FLAT slot index (diagonal same weight; (b,a) reflection implicit). | Slide a slot index, not a full k×k. |
| L20 | **H absent ⇒ zeros k×k; α_z absent ⇒ 1; k = getRepresentativeDense size** (observed alphabet, NOT C·A). | Read defaults + k exactly. `logSize=log(1)=0` at cap-2 — keep for faithfulness. |

---

## 5. Defer-by-name (so the first gates are achievable)

- **T_coup replica tempering axis** (DP-7): the geometric ladder `2^(sCoup·c)`, the `(invT_coup−invT_sub)·fCoupExcess` likelihood correction, repair `invTc`, the swap third axis, the `'coupling-excess'` factor override, `logProbDecomposed('coup')`, `getTempCoup`. **Fully inert in single chain** (cold rung ⇒ T_coup=1 ⇒ correction exactly 0). Port only the **cold** reassign weights + keep `invT_coup===1` as an exact float short-circuit. Replica/Phase-3-4 concern.
- **tkfdpTopology move** (`--weight-tkfdp-topology`, default weight 0; NNI + standalone decoupled `PruneGraftAlign` + born-repair). `engine.rs:17608-17616` already lists it as a 0-weight unported builtin (exact no-op). CLI-default never reaches it.
- **Born-only column-changing REPAIR** (`onHistoryProposed`/`repairBookkeeping`/`reduceToCred`/`apexCredDraw`/`sampleCRPCap2Conditional`/`reassignBookkeeping`) and `realignDecoupledFactors` — only fires when alignment/topology moves are live (DEFAULT `--sample-tkfdp` is fixed-alignment/fixed-topology). Note its draw is the **linear-space `rng()*live` subtractive** convention with a **decline-not-resample** on size-3 (DB-critical) — distinct from the sweep's `drawCategoricalLog`.
- **DP-6b annealed repair** (`annealedRepairBookkeeping`/`couplingBetaLadder`, `--tkfdp-anneal-rungs>0`, default 0).
- **S-1 pinned-realign** (`opts.pinnedRealign`/`proposeRealignAnchors`).
- **Cross-presence partial-kernel branches** — unreachable on gap-free fixed-alignment fixtures; optional to defer within Inc 1 (1a gap-free → 1b gapped). Prefer porting the whole partial kernel.
- **n-ary cap>2 dynfield** (`--sample-dynfield`, `makeLatentFieldModel`) — a different `CovariationModel`, out of cap-2 scope.
- **F2.8 `multiFamilyLatentLogProb`** override-sharing split.
- **`BoundedPairLikelihoodCache` eviction** — correctness-neutral RAM memo; use an unbounded `FxHashMap` or none (a re-miss recomputes identical bits).
- **SBC / flux-DB gates** (`_stat_tkfdp_sbc`, `_stat_db_tkfdp_*`) — statistical/calibration, NOT bit-identity; not part of the 0.00e+0 parity ladder.

**Required core for the first 0.00e+0 chain gate (Inc 1→4):** `TkfDpResident` + `tkfdp_json` + `SubFactor::TkfDp` (p_smarg + pPmarg via the partial kernel) + crpCap2 prior (reuse `crp_log_density`) + the 3 term-ops (reassign→`draw_categorical_log`, pottsSlide→`sample_normal`, alphaZSlice→`slice_sample`), gated `treeScale+branchSlide+reassign+pottsSlide[+alphaZSlice]` vs `runMCMC` under a profile-mixture model at N>99 on 4/6/8-taxon protein, pairWasm disabled.

**Key file references:** NEW kernel `ts/felsenstein-paired.ts:179-292`; override assembly `ts/cluster/cluster-likelihood.ts:185-236`; pPmarg `ts/cluster/pair-marginal.ts:128-169`; sweep `ts/cluster/reassign.ts:111-324`; slides `ts/cluster/cluster-moves.ts:21-133`; term `ts/cluster/column-crp.ts:128-330`; priors `ts/cluster/cap2-crp.ts:40-61`. Reuse `rust/src/kernels/felsenstein_paired.rs:57-325`, `rust/src/engine.rs` {`12275`,`12490`,`12653-12692`,`13687`, CatResident `1721-1809`+`12697-12864`, SubFactor `13290-13340`}, `wasm_api.rs:1100-1155`.