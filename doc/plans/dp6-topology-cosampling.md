# TKF-DP topology co-sampling (the third leg: alignment + partition + TREE)

Goal: TKF-DP co-samples TOPOLOGY with alignment + partition under detailed balance — completing
"fully tested TKF-DP sampling of alignment, partition, and tree". DP-6a/b already DB-validated the
column-changing repair under ALIGNMENT moves (region = realigned nodes); this extends it to TOPOLOGY
moves (region = whole sequence) and DB-validates via the exact oracle.

Spec: `main.tex \secref{tkfdp-column-changing}` already covers it — "a topology change … is
decomposed into unpair→realign→repair, accepted against the joint target with a single ratio; for a
topology change W is generally the whole sequence." No LaTeX change (the move is an instance of the
generic composite; DP-6a/b accept eq:tkfdp-column-changing-accept / eq:tkfdp-annealed-R apply).

## Architecture finding (the constraint that picks the approach)

- The VALIDATED column-changing repair lives in `acceptAlignProposal` (ts/mcmc-runner.ts): strip the
  cluster factor overrides → score the realign DECOUPLED (ℓ_sing) → fire `onHistoryProposed` with a
  `realignedRegion` → take `priorDelta` on the PATCHED extra (so CRP prior cancels the repair
  proposal). The align moves (alignSubtree/Branch/Node) use it; the exact oracle validated it.
- ALL production topology moves (nni, nniAlign, pruneGraft(Align), slideNode, reattachMtm) route
  through the unified `reattachMTM` engine, which FOLDS the prior into its MTM `w_z` weights and
  fires the hook with NO region (relabel only). It has an explicit `throw` (mcmc-runner.ts ~2198)
  refusing a `realignDecoupledFactors` term: "not DB-validated for reattachMTM … extend the
  column-changing move to topology (DP-6b)." So MTM ≠ the validated repair path.

## ✅ DEPENDS ON the born-only repair amendment — LANDED + DB-VALIDATED (2026-06-27)

Born-only is done: LaTeX amendment applied (commit 9470333), TS retrofit (commit f3ba29f),
exact-oracle DB-validated (n=0 TV 0.011, n=1 TV 0.011, both at/below the 0.0138 floor;
maxLogPiDisagree ~1e-14).  The kernel now diffs H vs H' over the lossless `columnCoordsKey`
(`reduceToCred`, collision-safe) — no node-set region thread needed.  `region` survives only as a
repair-vs-relabel PRESENCE gate.  So this topology task can build directly on it: a symmetric NNI
+ decoupled realign routed through `acceptAlignProposal` with a non-empty `realignedRegion` (any
non-empty set — contents unused) triggers the born-only repair, which re-draws only the columns the
topology move created.  REMAINING CAVEAT for topology: across a TREE change the canonical ids must be
computed consistently for H and H' (else a persisting column reads as created+destroyed and is
needlessly re-drawn) — verify the canonicalization is tree-change-stable, or key the diff on a
tree-invariant column identity, before the topology DB gate.

(original dependency note, for context:)

## ⚠️ DEPENDS ON the born-only repair amendment (doc/proposals/dp6-born-only-amendment.md)

Ian's insight (2026-06-27): the region-based repair (re-draw EVERY in-region column) is DB-correct
but OVER-CONSERVATIVE — it gratuitously dissolves the couplings of UNCHANGED columns.  The minimal
correct repair re-draws ONLY the columns the move CREATES (new content-hashes); columns that
PERSIST keep their Dirichlet-process keys (a column orphaned by a destroyed partner just becomes a
singleton — it does NOT move).  DB holds because the re-draw set can be any symmetric set with a
held-fixed complement; born-only holds the persisting columns fixed.  (The old "hash-diff" that
broke with a 1.56× skew did so because it RE-SEATED orphaned partners — the extra step born-only
omits.)  This is ESSENTIAL for topology here: region = whole sequence, so region-based would
re-draw the ENTIRE partition every topology move (nuking all coevolution → ~0 acceptance), whereas
born-only re-draws only the columns the topology move actually created, leaving the rest intact.

So this task is built on born-only (pending the LaTeX amendment + the DP-6a/b retrofit).  With
born-only the kernel no longer needs the realigned NODE-set region threaded through — the repair
diffs H vs H' content-hashes (created = hashes(H')∖hashes(H), destroyed = hashes(H)∖hashes(H'),
persisting = ∩).  The topology move then just proposes a symmetric NNI + decoupled realign and
routes through the (born-only) repair accept.

## Approach: simple symmetric NNI through the VALIDATED repair path (NOT the MTM retrofit)

The repair's correctness is independent of WHAT changed the columns — only that the region covers
them (whole sequence does). So the lowest-risk route to "topology + DB-validate" reuses 100% of the
validated `acceptAlignProposal` repair, with a NEW, simple, SYMMETRIC topology proposal:

- `tryTkfdpTopology` (new, TKF-DP-gated): pick an internal edge uniformly; do an NNI interchange
  (swap one of the two near subtrees with one of the two far subtrees — the symmetric 2(n-3)
  interchange set, proposal ratio 1); realign the affected region (or whole alignment) DECOUPLED;
  produce `(proposedHistory, logHR_decoupled)`; route through `acceptAlignProposal(..., proposed,
  logHR, ..., repairAccept, realignedRegion = ALL nodes, params)`. The repair (region = all ⇒ every
  column in W ⇒ C_red empty ⇒ apex re-draws the whole partition; n=0 DP-6a or n>0 annealed) then
  re-seats, and priorDelta cancels — EXACTLY the validated mechanism.
- This is the DB-VALIDATION milestone. Production-quality topology mixing (retrofitting the good
  reattachMTM likelihood-weighted moves to compose with the repair) is a SEPARATE follow-on
  (harder: the MTM `w_z` weight must use the decoupled target so the repair re-adds coupling).

## Phases

1. **Kernel** `tryTkfdpTopology` in mcmc-runner.ts: symmetric NNI proposal + decoupled realign
   (reuse the AlignSubtree realign DP on the affected region or full envelope) → route through
   `acceptAlignProposal` with region = all nodes + `repairAccept`. Symmetric proposal ⇒ Q ratio 0.
2. **Wire**: new `moveType` (e.g. `tkfdpTopology`) in the runner dispatch + a move weight; enable it
   under `--sample-tkfdp` (currently topo is zeroed). Keep default off until DB-validated.
3. **Harness**: extend `stat-tkfdp-column-changing-exact.ts` to include the topology move in
   `moveWeights` (the stateKey already captures the tree via the per-branch pairwise alignments +
   seq lengths). Add `STAT_TOPO` env.
4. **DB gate**: exact-oracle across-chain run (n=0 first, then n>0 annealed) WITH the topology move
   live. Clean = TV ≈ the n=0 baseline floor, maxLogPiDisagree ~0, no |z|>3 fixed bias. Use the
   matched-protocol + √N discipline (longer burn-in) from DP-6b.

## Risks / notes

- The exact-oracle fixture is a 3-leaf tree (((A,B)P,C)R) — only ONE internal edge / a tiny topology
  set. May need a 4-5-leaf fixture so the topology move has somewhere to go (≥2 topologies). Pick a
  fixture small enough to enumerate the joint (topology ⊕ alignment ⊕ partition) support yet with a
  non-trivial topology set.
- Degree-2 / root handling on the tiny tree (see [[mode1-degree2-suppression]]).
- The repair with region = ALL nodes is the most-exercised case of reduceToCred (C_red empty,
  survivingPairs none, all columns re-drawn) — already hit by the alignment gate when a realign
  touched all columns, but worth confirming on the topology fixture.
