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

## Execution order
A first (highest leverage — one lossless-key change kills all DNA-4 target-logSub manifestations; TS + engine
key in lockstep; rebuild; re-baseline goldens). Then B + C (each: add export, pin sub-sum on evolved history,
canonicalize both tiers, rebuild, validate). Probe files: `ts/__tests__/_diag_res{A,B,C}_*.test.ts` +
`_diag_verify{A,C}_*.test.ts`.
