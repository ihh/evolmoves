# Residual elimination — empirical diagnosis of the last 3 engine-vs-TS logHR residual classes (2026-09-27)

After the edge-peel port (`midpointColumnPSWMForSplitFromPeel`, task #40) closed the reattach/align chain
logHR to 0.00e+0, `engine-logsub-parity` passed 185/185 but with three residual CLASSES still logging a
nonzero `maxHRΔ` (all < 1e-9). A parallel diagnostic workflow (wf_3d1c9994-530: 3 empirical diagnose agents
+ 3 adversarial verify agents, ~39 min, 1.47M tokens) isolated each to a specific code path. Governing
lesson applied throughout: [[machine-precision-residual-is-a-canary]] — trace to a code path, confirm with a
probe, never label irreducible.

## Class A — lossy column-dedup key (VERIFIED, holds=True, bit-safe) → the sharpest canary yet

**Manifests:** engine-pg-likelihood DNA-4 2.84e-14, engine-gtr-align DNA-4 ~4.26e-14, engine-mixed DNA-4,
gtr-mix DNA, sampled-mix-topo DNA (all DNA-4 evolved-history target-logSub).

**Root cause (empirically confirmed by BOTH the diagnose + verify agent, independently reproduced with the
gate's INDEL={0.08,0.1,0.4}):** the TS runner's `makeTargetLogLikelihood` (the reattach/pruneGraft/alignBranch
logHR target) dedups MSA columns via `columnLeafKeyPacked` (`ts/cache/canonical-hash.ts`) in BOTH backends —
the `ts` ColumnCache (`mcmc.ts` ~1185) and the `wasm` `felsensteinMSALogLikelihoodAsync` dedup+columnMemo
(`ts/wasm/felsenstein-wasm.ts` ~701, `ts/cache/column-memo.ts`). That key packs ONLY observed-leaf residues,
but `ColumnLogProb` (`columnLogProbRescaled`) is NOT a pure function of observed residues — it depends on the
column's full PRESENT-NODE set (`ColumnNodes` / `msaColumn`), which sets the peel's node restriction + rescale
order. Two evolved-history columns with byte-identical observed residues but different present-node sets
(proven: `{node0:1}` with ColumnNodes `[0]` vs `[0,2]`; 6 collisions reproduced) yield `ColumnLogProb`
differing by ~1 ULP (4.4e-16…8.9e-16). The dedup reuses a representative's value ⇒ deduped logSub is ~7e-15
off the fresh per-column sum, target ~1.42e-14 off. The Rust engine (`log_sub_history`) peels EVERY column
fresh (no dedup) == `computeLogSub` == correct ⇒ the runner's per-move logHR diverges from the engine.
**This is ALSO a ledger-reproducibility bug** (the reused value depends on which colliding column is the
first-seen representative ⇒ column-iteration-order-dependent) — [[canonical-enumeration-ledger-reproducibility]].
It is the canary pattern exactly: a fast path (column-dedup) with an INCOMPLETE (lossy) key.

**Fix (verifier empirically confirmed: deduped==fresh==engine EXACTLY 0.000e+0 over all 120 histories):**
make `columnLeafKeyPacked` LOSSLESS — encode the full present-node set: a present node with no residue
(present-gap leaf OR internal node) gets a distinct marker (255) instead of 0 (=absent), so ColumnNodes is
faithfully encoded. Same key fixes both logSub consumers. **INTERACTION (must handle):** this key is SHARED
with the edge-peel content key (`reattach-marginal.ts:173` + my ported engine `column_content_key` in
`engine.rs midpoint_seqm_edge_peel`) — so the engine's key must be made lossless in LOCKSTEP or the just-fixed
reattach 0.00e+0 regresses. Fully-lossless ⇒ each distinct column its own group ⇒ both tiers compute
per-distinct-column ⇒ matched + correct. **Caveats:** the target sum shifts ~1e-14 on collision histories ⇒
re-baseline (decision-preserving) any NON-engine byte-identity golden that runs gapped chains (mcmc.test,
logHR/felsenstein goldens, resume/BMTR fingerprints); the committed probe `_diag_resA_logsub.test.ts` used the
WRONG INDEL (0.03/0.035) and does NOT reproduce — the real evidence is `_diag_verifyA_gateindel.test.ts`.

## Class B — alignSubtree protein-8 rewind proposal-density summation (localized; sub-summand to pin)

**Manifests:** engine-alignsubtree protein-8 2.13e-14 (DNA + protein-6 = 0). **Confirmed:** target ratio
Δ=0; the entire residual is in the PROPOSAL ratio, at move 11. **NOT yet pinned** to a summand (the diagnose
agent inferred "probspace association in the rewind SplitAndAlign density" but set needsNewExport=true;
verifier rejected the specifics as unmeasured + rejected the "re-score log_h1 via reverse route" fix as a
known no-op that would perturb a DB-validated kernel + re-baseline the 185 gates). **Correct next step:** add
a read-only engine export returning per-split `log_h1_mid/align` + `log_h2_mid/align` + `logFwd/logRev`,
compare vs TS on move 11, then canonicalize the divergent summation order (sorted BranchKey/split) on BOTH
tiers. NEVER re-score log_h1.

## Class C — GTR × rate-mixture Holmes-Rubin E-step summation (localized; sub-summand to pin)

**Manifests:** gtr-mix +Γ protein(uniform) 3.29e-14, +Γ DNA 2.22e-15, +I+Γ DNA 2.22e-15, +I+Γ protein
3.55e-15; sampled-mix-topo protein. **Confirmed:** the max-Δ move is always a `freqBlockGibbs`; ΔlogSub=0,
Δprior=0 (flat Dirichlet), single-class + per-class-scaled E-steps bit-identical ⇒ the residual is ENTIRELY
in the freq-proposal ratio (`uniformizationAlpha`→`freqSubSimplexLogQ`), fed by the mixture Holmes-Rubin
E-step. **NOT yet pinned** to a sub-sum. Candidate loci (verifier): (a) `equilibriumRate` `Σ_i π_i·(−M_ii)`
scale recovery — A-sized, recomputed both tiers, order-sensitive (verifier probe: 2.2e-16/class at A=20, and
×4 classes matches the A=20 3.3e-14 vs A=4 2.2e-15 magnitude pattern — the LEADING candidate); (b) per-column
`logZmix` logSumExp over classes; (c) γ-weighted per-class `G[k][l]`/`VGV` accumulation; (d) pooling
`T̃=Σ s_c·Ti`. **Correct next step:** add `engine_holmes_rubin_estep_gtrmix` export (pooled Ti/Nij/rootOcc +
recovered s_c), probe on an EVOLVED history (the static fixture is degenerate: 0 multi-node columns ⇒ Ti=0),
find the divergent sub-sum, canonicalize THAT order on both tiers (gated C>1 ⇒ 185 single-class gates stay 0;
firewalled by the reverse-E-step ⇒ no accept-decision change, DB preserved). Do NOT "reuse holmesRubinEStep"
(it is column-summed with the per-class normalizer and cannot carry the per-column γ_c responsibility).

## Class C — RESOLVED (2026-09-27): the mixture Holmes-Rubin E-step ORCHESTRATION ran in TS-JS, not Rust

**The earlier "FULLY TRACED — augmented-peel per-column association ULP" conclusion in this file was WRONG**
(it even recommended a fix — canonicalize the augmented-root logSumExp on both tiers — that would NOT have
worked). It is a textbook instance of [[machine-precision-residual-is-a-canary]]: a probe that reported a
component "matches (0.000e+0)" had the WRONG inputs, so the real divergence was mis-attributed. Recording the
correction so the wrong root cause does not mislead later.

**What the misleading probe got wrong.** The "mixture Holmes-Rubin E-step pooled stats: 0.000e+0 over 60
histories" probe compared TS-orchestration vs the engine on `baseQ` — where they happen to agree. But the
freqBlockGibbs E-step at move #23 runs on the move's PROPOSED generator, and there the TS-JS orchestration
(`columnEigContribs` peel + responsibility-weighted eigenbasis accumulation + pooling in `holmes-rubin.ts`)
diverged ~1 ULP from the engine's Rust orchestration (same eigenbasis; different accumulation
implementation). That ~1e-15 in `alphaFwd = uniformizationAlpha(stats)` propagated through the Dirichlet
draw `proposeFreqSubSimplex(piCur, B, S, alphaFwd, rng)` → a ~1e-15-different `pi_new` → a ~1e-14-different
`new_ll` (the mixture logSub under the proposed generator). The dual-tier probe correctly localized the
divergence to `new_ll`, but wrongly blamed the shared augmented peel — `new_ll` diverged because its INPUT
`pi_new` had already diverged upstream in the E-step, not because the peel associates differently.

**Actual root (the canary pattern, same class as Class A):** the SINGLE-CLASS Holmes-Rubin E-step already
ran entirely in the Rust WASM kernel (`holmesRubinEStepAuto`), but the MIXTURE E-step orchestration ran in
TS-JS (`holmesRubinGtrMixtureEStep`) while the engine ran it in Rust (`hr_estep_gated →
engine_holmes_rubin_estep_gtrmix`) — two numerically-different implementations of the same quantity, the ULP
floor between them the residual.

**Fix (VERIFIED 0.00e+0 by the gate, not asserted):** route the whole mixture E-step to the SAME Rust kernel
the engine uses. `engine_holmes_rubin_estep_gtrmix_flat` (engine.rs) + a `#[wasm_bindgen]`
`engine_holmes_rubin_estep_gtrmix(history_json, q, pi, alpha, k, p_inv)` (wasm_api.rs) — reconstructs the
History from `serializeHistoryData` (ts/history.ts) and calls the IDENTICAL internal
`engine_holmes_rubin_estep_gtrmix(&h, q, pi, &mix)` the move-time `hr_estep_gated` calls. TS
`holmesRubinGtrMixtureEStepAuto` (ts/wasm/holmes-rubin-wasm.ts) routes `foldedStats` (gtr-blockgibbs.ts) to
it, falling back to the TS reference when WASM is absent. Bit-identical by construction (same code, same
inputs — q/pi already bit-identical, proven by the single-class E-step already achieving 0). **Result: all 6
`engine-gtr-mix` cases (`+Γ`/`+I+Γ` × DNA-4/protein-6/protein-8) now maxHRΔ = 0.00e+0**; full
`engine-logsub-parity` 185/185; goldens unchanged (no mixture-golden touches the sampled-GTR path). The
engine's own move-time E-step is UNCHANGED ⇒ engine perf preserved; TS's mixture E-step gets faster (Rust
kernel instead of JS orchestration). The rejected "canonicalize the augmented peel" fix would have
re-baselined every mixture golden AND not addressed the true (E-step orchestration) source.

## Class B — RESOLVED (2026-09-27): TS `SamplePaths` iterated the subtree in Set-insertion order

`engine-alignsubtree protein-8` = 2.13e-14 (DNA + protein-6 = 0); target ratio Δ=0, so it was entirely in
the alignSubtree PROPOSAL ratio. This was chased WITHOUT the premature-guess mistakes — every hypothesis was
measured and REJECTED before the real one was found (the discipline that Class C's wrong "augmented-peel"
conclusion taught):
- SampleMidpoint / triad density: **0.00e+0** over 5040 sweep cases (NOT the source).
- AlignNodes PSWM: **0.00e+0** cell-by-cell (NOT the source).
- SamplePaths density function, given the SAME paths+root: **0.00e+0** (a first sweep showed 2.13e-14 but was
  a PROBE orientation bug — BranchPaths.set with an anc→desc path treated as canonical; fixed ⇒ 0).
- `align_traceback` under a MATCHED MT19937 stream: **ψ bit-identical**, all branches, 80 seeds.
- `SampleSubtree → SamplePaths` on ONE MT stream: **ψ bit-identical**, 120 seeds (draw-count parity holds).
- anc/desc orientation (TS `branchAncDesc` vs engine `anc`/`directed_topology`): **matches** all 7 branches.
- The decisive artifact-free probe: TS's density function scoring the ENGINE's clean ψ gave the ENGINE's
  value (−0.4926), while TS's own ψ gave −1.2217 ⇒ the density function AGREES; **the ψ itself differed**.

**Root cause:** TS `SamplePaths` (and `logSampledPathsProb`) iterated the subtree with `for (const branch of
subtree)` — **Set-insertion order**. `SamplePaths` assigns the rng-draw stream to branches in ITERATION
order, so the sampled ψ depended on how `SubtreeBranches` happened to build the Set. The Rust engine's
`sample_paths` iterates `canonical_sorted_branches` (sorted). Same branches, same rng, but a different
draw→branch assignment ⇒ a different (valid) ψ ⇒ logFwd −0.4926 vs −1.2217 (Δ 0.729), which CANCELS against
the rewind (also ψ-derived) leaving the ≤2.13e-14 total. This is ALSO a latent TS **ledger-reproducibility**
bug (the [[checkpoint-resume-safety-class]] / canonical-enumeration invariant the other rng-indexed
enumerations were already fixed for — `SampleSubtree`/attachment/etc.; **SamplePaths-in-AlignSubtree was
missed**): a cigartree round-trip on resume rebuilds the Set in a different order ⇒ a different ψ ⇒ broken
bit-exact replay.

**Fix (VERIFIED 0.00e+0):** sort the subtree at its source in `AlignSubtree` —
`subtreeToRealign = new Set([...SubtreeBranches(...)].sort((a,b)=>a-b))` — so SamplePaths + logSampledPathsProb
iterate canonically, matching the engine. SURGICAL: only AlignSubtree's subtree is sorted (a first attempt
that sorted `SamplePaths` universally desynced alignBranch/alignNode/pruneGraft — their engine counterparts
pass their own non-sorted region order — and failed 16 gates; reverted). Result: all 3 `engine-alignsubtree`
(DNA-4/protein-6/protein-8) maxHRΔ = **0.00e+0**; full `engine-logsub-parity` 185/185; mcmc.test +
attachment-proposal + branch-length-migration + deferred-reattach + history + resume goldens all green (98/98,
**no re-baseline** — the golden fixtures don't hit a Set-order≠sorted subtree); typecheck + cargo check clean.
The engine was already correct; this is a TS-side canonicalization (correctness + resume-safety) fix.

## Class D — the reattach edge-peel content-key MAPPING (the 1.75e-8) — RESOLVED 2026-09-27
`engine-reattach-likelihood` protein-8 (D3 β=0.1) = **1.75e-8** → **0.00e+0** (DNA-4/protein-6/protein-8).
This was a REAL ledger-reproducibility bug (the reattach WEIGHT is a pure function of state and must be
bit-identical across the two implementations of the kernel), not float noise: ~10⁵ ULPs.

**The earlier `score_external_hprime` diagnosis (above) was WRONG** — a mis-diagnosis, exactly the
"residual you keep mis-labelling is NOT understood" trap. A parallel comprehension workflow verified
`score_external_hprime` is **BIT-IDENTICAL (0.00e+0) over all 336 calls of the exact gate** (+ 1188 carried-
hprime + 2400 asymmetric-split cases). The residual was UPSTREAM, in `logProbAlignFwd` (the realign
SplitAndAlign density), reached ONLY via the `usePeel` **edge-peel** path (`use_fast` true) — which the
uniform-attach corner also takes, but whose divergent trials the likelihood policy's high-score edges select.

**Localization (dual-tier drains, each step driven to 0):** the edge-peel `seqm` (`midpoint_seqm_edge_peel`
vs `midpointColumnPSWMForSplitFromPeel`) diverged, and it tracked SHORT `u` (l_lm≈0.01·ℓ, the near-identity
pull where any latent message error passes through undiluted — worst per-column seqmΔ 2.9e+2). Ruled out in
turn (all 0.00e+0): the raw peel messages (l_side/n_side, 461210 columns), the u-pulled halves
(l_at_m/n_at_m), the full seqm on an all-match h_m, and the contracted history (`merge_branches` ==
`MergeBranches`, 738 cases). The decisive drain showed the h_m apply key and the contracted peel key were
**textually identical** yet the engine's `by_content` MISSED where TS's `byContent` HIT.

**Root cause:** the edge-peel content key included present-no-residue **INTERNAL** nodes (marker 255). But the
peel maps an m-column of the SPLIT history `h_m` onto a column of the CONTRACTED tree — two DIFFERENT trees
(m spliced on (l,n)) whose internal-node sets differ, and `build_msa` (engine) vs `BuildMSA` (TS) do not
annotate internal-node presence identically per column. So a lossless (internal-inclusive) key could not map
between the two trees; the engine fell through to the zeros fallback on a column TS resolved to a real message.
The edge-peel MESSAGE is provably a pure function of the OBSERVED-LEAF residues (fixed tree + branch lengths ⇒
internal nodes summed out identically — the documented `leafKey` intent), so an **observed-leaf-only key** is
the correct, tree-independent grouping. The lossless `columnLeafKeyPacked` (Class A) is for the felsenstein
ColumnLogProb dedup — a DIFFERENT, single-tree use where the present-node-set DOES change the value; conflating
the two (`leafKey` calling `columnLeafKeyPacked`) is what broke the edge peel.

**Fix (both tiers):** engine `column_content_key` → observed-leaf residues only; TS new
`columnObservedResidueKeyPacked` (canonical-hash.ts) used by the edge-peel `leafKey`. TS-behavior-NEUTRAL
(goldens unchanged, no re-baseline — same-observed-leaf columns share a message, so leaf-only == lossless in
RESULT, per the Steiner argument). Gates: single-class `engine-reattach-likelihood` 0.00e+0 (was 1.75e-8);
+I+Γ mix-align reattachMtm-L/pruneGraft-L 0.00e+0; +Γ mix-align 1.75e-8 → 2.84e-14 (now the mixture float-
association floor, below). Regression guard: `cache-canonical-hash.test.ts` `columnObservedResidueKeyPacked`
(present-internal / gap-leaf do NOT change the key; DISTINCT from the lossless key exactly there). Full fast
suite 3143 green; parity 185/185.

## Class E — reattach/pruneGraft/nni weight omitted the sub-mixture prior (the 2.84e-14) — RESOLVED 2026-09-27 (9fa078c1)
The +Γ mix-align reattachMtm/pruneGraft/nni/nniAlign (UNIFORM attach) protein-8 residual 2.84e-14 → **0.00e+0**.
**It WAS a real omission (canary), NOT a float floor** — my earlier "canary ruled out / genuine floor" read
(the section below, now superseded) was PREMATURE (rule 1: not found until the fix hit 0). Dual-tier drains
(logA-aligned, per-trial breakdown incl. the previously-uncaptured log_q + prior_prime) pinned it: every trial
had **priorPrimeΔ = EXACTLY 0.5**, all other terms 0. The engine's reattach `reattach_weight` prior_prime/
prior_hist used **`log_bl_prior` alone**, omitting the sub-mixture (+I Beta / +Γ Exp(α)) + indel-rates priors
that TS's `priorOf` (= `priorLogProb` = ALL prior terms, here `gammaIidRateMixture.logProb = logAlphaPrior(α)
= −0.5`) includes. These are history-independent (a topology move leaves params fixed) so they CANCEL in
logZF−logZR mathematically — the old "_indel_h inert / priors cancel" comment assumed that meant they could be
dropped. But TS adds them to EACH trial's weight, and `logSumExp(w_k + c) ≠ c + logSumExp(w_k)` in float: the
constant doesn't factor cleanly through the K-trial logSumExp, leaving a 2.84e-14 imperfect-cancellation
residual in the recorded logHR (a real ledger-repro divergence). Fix: route prior_prime/prior_hist through the
existing full `engine_prior` (sub + indel + bl; gtr=None — GTR+reattach gtr-prior threading deferred, no
regression). Single-class ⇒ engine_prior == log_bl_prior ⇒ BIT-IDENTICAL. Gates: uniform reattach/pruneGraft/
nni/nniAlign +Γ AND +I+Γ protein-8 → 0.00e+0; parity 185/185; cargo 86+ green.

## Class F — degenerate-host exact carried-CLV fallback (likelihood-attach +Γ 1.07e-14) — RESOLVED 2026-09-27 (cf332cf3)
**It was NOT a float floor either** — a THIRD real omission (the "score_edge is a FREE choice / floor" read
below is SUPERSEDED; rule 1 again). Drain traced the 1.07e-14 to the chosen candidate LOGITS (β·score_edge)
diverging ~1.4e-14 on BOTH fwd (evolved `history`) + rev (`h_prime`). Raw `score_edge` is byte-identical (a
fresh evolved-history sweep, 10824 cases, 0.00e+0), so it was NOT the peel — it was that TS `scoreAll` FALLS
BACK to the exact carried logSub (`scoreCarriedEdgeSub` = `computeLogSub` of the carried h') on DEGENERATE
multi-class hosts (degree-2 node / zero-length seq), where the carried-CLV up-down peel mis-combines a mixture's
identity/invariant block; the engine always used the peel. Fix: `candidate_logits_for_host` decides once per
host `use_exact = !mix.is_trivial() && history_is_attach_degenerate(host)` and, if so, scores each candidate by
`β·log_sub_history_mix(build_carried_hprime(...,0.5·ℓ,l_jx))` (= TS `pruneGraftCarriedLogSub`) instead of
`β·score_edge`; wired into BOTH the forward selection AND the fwd+rev logAttach. Single-class / non-degenerate ⇒
the peel path ⇒ BIT-IDENTICAL. Gates: reattachMtm-L/pruneGraft-L +Γ (DNA-4/protein-6/protein-8) → 0.00e+0; the
ENTIRE engine-logsub-parity suite now has EVERY maxHRΔ = 0.00e+0 (185/185); cargo 86+ green.

## ✅ ALL engine-vs-TS residuals eliminated to literal zero (Classes A–F, 2026-09-27)
A (lossless col key, 83c94c80) · B (canonical SamplePaths subtree order, 5ece1d41) · C (mixture E-step→WASM,
a511715e) · D (observed-leaf-only edge-peel key, 1.75e-8→0, c1410f2f) · E (reattach weight full engine_prior,
2.84e-14→0, 9fa078c1) · F (degenerate-host exact carried-CLV fallback, 1.07e-14→0, cf332cf3). Every one turned
out to be a REAL structural omission / order divergence (a canary), NOT an irreducible float floor — each of my
interim "float floor / canary ruled out" reads was premature until the FIX drove the gate to 0.00e+0.

## [SUPERSEDED by the Class F fix] earlier read of the 1.07e-14 as a carried-CLV peel float floor (2026-09-27)
After Class E, `reattachMtm-L`/`pruneGraft-L` (LIKELIHOOD attach) +Γ protein-8 = **1.07e-14** (uniform is now
0). Traced (drain on `logAttach = logQrev − logQfwd`): the divergence is in the **chosen candidate logits**
(β·`score_edge`), maxΔ 1.42e-14, on BOTH the forward (evolved `history`) AND reverse (`h_prime`) side — NOT the
`selection_log_q` (byte-identical algorithm). So it is the **carried-CLV `score_edge` probspace up-down peel's
IEEE float-association on EVOLVED +Γ histories** (the `engine_carried_clv_score_edge_mix` gate validated only
BASE-history fixtures at 0.00e+0; evolved histories with richer column/gap structure hit ~1e-14). This is the
documented ≤1.42e-14 realign/peel float floor class + the deferred degree-2 invariant-block carried-CLV peel
item (CLAUDE.md; TS's `scoreAll` even falls back to the exact `scoreCarriedEdgeSub` on degenerate mixture hosts,
"matching the Rust engine to ~1e-14"). `score_edge` is a FREE choice for detailed balance (the selection is a
proposal heuristic; DB is owned by the MTM Hastings), so this affects only the recorded logHR trace value, not
correctness/DB/the sampled output (final MSA+topology+branch-lengths bit-identical). Reaching literal 0 needs a
deep canonicalization of the carried-CLV mixture peel's summation order to bit-match TS on all evolved histories
(the same treatment the align `logHistoryRootPSWM` peel already got — that one IS 0 now). Task #24/#36.

## [SUPERSEDED by Class E] earlier read of the 2.84e-14 as "canary ruled out, genuine float floor" (2026-09-27)
**mix-align `reattachMtm`/`pruneGraft` under +Γ: ≤2.84e-14 (protein-8).** Extensively traced this session;
**it is NOT a route difference / dropped optimization (canary ruled out)** — every reattach-weight COMPONENT
is byte-identical (0.00e+0) in isolation:
  - `+Γ mixture logSub` on EVOLVED histories (`log_sub_history_mix` vs TS `computeLogSub`-blocky):
    0.00e+0 (`_diag_evolved_component_ulp.test.ts`) — so `logLHPrime` is byte-identical.
  - `+Γ realign density` (SplitAndAlign/AlignNodes over the C·A augmented alphabet): 0.00e+0 for ALL five
    align moves (alignBranch/alignNode/alignSubtree/nni/nniAlign) under +Γ on protein-8 (the mix-align gate).
  - `single-class reattachMtm/pruneGraft`: 0.00e+0 (the assembly ORDER — reattach_weight + logSumExp — matches).
  - `gammaIidRateMixture` is BLOCK-DIAGONAL (a BlockyRateMatrix, gamma.ts:9,312) == the engine's block-diagonal
    `MixtureCfg`, so the +Γ likelihood ALGORITHM is the same in both tiers (not a K-peel-vs-blocky difference).

Dual-tier drain (per-trial `[logLHPrime, logProbAlignFwd, logProbMidFwd, lifts, logQ, valid, logW]`) confirmed
the residual is a reattachMtm **logHR** on ONE specific protein-8 move (move#53 of the seed-7777 chain), NOT on
treeScale/branchSlide (0.00e+0) — it is the realign density on THAT move's specific grafted h′, which the
align-move gate's own h′ never visits. So it is the documented **realign-density IEEE float-association floor**
(the "assorted align/topology ≤1.42e-14" class), ~2× larger under the C·A augmented alphabet's wider logSumExp.
The SAMPLED output is byte-identical (the gate reports accMismatch=0, final MSA + branch lengths + topology
bit-identical, pwMismatch=0); only the recorded logHR trace value carries the 100-ULP association. `+I+Γ` is
0.00e+0 (its trajectory doesn't hit a divergent move). Task #36. Reaching literal 0 would require the C·A
realign-density logSumExp to associate identically on every h′ across the two independent codebases — the
same-order sum is already used (align moves = 0); this residual is the irreducible rounding of that same-order
sum on move#53's specific values, distinct in kind from the Class-A/B/C/D structural bugs (which WERE routes).

- assorted align/topology ≤ **1.42e-14** — the same realign-density float-association floor.

## Execution order (updated)
A DONE (lossless key, 83c94c80). C DONE (route mixture E-step to WASM, a511715e). B DONE (canonical
SamplePaths subtree order, 5ece1d41). **D DONE (observed-leaf-only edge-peel key — the 1.75e-8 → 0.00e+0).**
Next: the ≤2.84e-14 mix-align float-association floor (task #36).
