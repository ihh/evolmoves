# Rust-engine realign moves: finite logHR where TS gives −∞ on evolved histories (2026-09-25)

**Status:** OPEN finding (pre-existing single-class divergence; paused for review).
**Where:** the Rust P2 engine (`rust/src/engine.rs`) `align_node_move` / `align_subtree_move` /
`reattach_mtm_move` — the split-and-align-based realign moves. NOT `align_branch_move` (bit-identical).
**Uncovered by:** the mixture×align increment (task #22, `doc/plans/rust-port.md` §15 [mixture × align]),
while gating alignNode/alignSubtree/reattachMtm under a +Γ mixture on a MIXED chain
(treeScale+branchSlide+realign). The mixture turned out to be a red herring (see below).

## The finding

On certain EVOLVED histories (reached after `treeScale`/`branchSlide` have moved the branch lengths),
the Rust engine's `alignNode` / `alignSubtree` / `reattachMtm` (its realign forward) compute a **finite,
very-negative** augmented-MH logHR, whereas TS `runMCMC` computes **−∞** (a structural reject — the
3-star / subtree realign is infeasible on that history). Same rng, same move selection (0 mtMismatch).

- **Single-class vs mixture: IDENTICAL.** The divergence appears in a plain single-class chain (no +Γ/+I)
  and is byte-for-byte the same with a +Γ mixture active. **The mixture is ORTHOGONAL** — it neither
  causes nor changes the divergence. (The initial hypothesis — a mixture-profile-at-arbitrary-nodes bug —
  was WRONG; the log-space vs prob-space profile choice gave identical move results.)
- **Benign for `alignNode`:** both sides reject (engine's finite logHR is negative enough that
  `accept_draw < logHR` ~never holds), so the accept DECISION matches and the final MSA is byte-identical
  (`pwMismatch=0`). Only the logHR TRACE differs (finite vs −∞).
- **State-diverging for `alignSubtree` / `reattachMtm`:** the finite logHR occasionally exceeds the
  accept draw where TS's −∞ never would ⇒ the engine ACCEPTS a move TS REJECTS ⇒ the sampled MSA
  diverges (`accMismatch` 6–20, `pwMismatch` 3–12 over 60 iters on the CASES DNA-4 / protein-6/8 fixtures).
- **`alignBranch` is UNAFFECTED** — fully bit-identical to `runMCMC` both single-class and under +Γ/+I
  (it aligns two nodes DIRECTLY via `align_nodes`, no midpoint/subtree realign; shipped in a20526a8).

## Repro

`ts/__tests__/engine-logsub-parity.test.ts` fixtures (`gappedDna` = `((A:0.9,B:1.1)P:0.8,(C:0.7,D:1.0)Q:0.6)R`,
seqs `ACG-TAC/A-GTTAC/ACGT-AC/-CGTAAC`, `dnaGtr`). A `runMCMC` with
`moveWeights:{treeScale:1,branchSlide:1,alignNode:1}`, `seed:7777`, `burnIn:0`, full envelope, vs the Rust
`engine_move_chain` with the same weights. On alignNode iters (e.g. i=4,8,9,11 at N=14), TS logHR = −∞,
engine logHR = −5.68 / −6.90 / −7.40 (finite), both `accepted=false`. IDENTICAL with `w_alpha=0` +Γ
(gamma_k=4, α=0.5 via resumeExtra) active. (Scratch repro:
`.../scratchpad/mixalign-cases.ts`.)

Note the earlier single-class alignNode/alignSubtree/reattach gates PASS — they use pure-move / initial-
history configs whose evolved histories stay feasible (TS and the engine AGREE on −∞ where they occur, or
both stay finite). The MIXED chain (treeScale/branchSlide interleaved) is what reaches the divergent
histories. So this is a **coverage gap in the earlier gates**, not a regression.

## Mechanism (hypothesis — needs TS instrumentation to confirm)

TS's realign logHR = Σ(log_h2 − log_h1) + (log_rev − log_fwd) + Δtarget. One term is −∞ on the infeasible
history; the engine's corresponding term is finite. Under a FULL envelope every alignment is reachable, so
the SMIDE Forward MARGINAL should be finite on both sides — which points AWAY from the marginal and TOWARD:
(a) a reverse-density term (`log_split_and_align_prob` / `log_sampled_midpoint_path_prob` /
`log_sampled_paths_prob`) scoring a path with a −∞ transition/emission that the engine's port does not
reproduce as −∞; or (b) a length/degree/feasibility guard in TS's `tryAlignNodeProposal` /
`AlignSubtree` that hard-rejects (−∞) a configuration the engine's port accepts as finite. The
`safe_log_sub(a,b)` convention (−∞ only when BOTH −∞) is a candidate site — if TS gets `(−∞)−(finite)`
where the engine gets `(finite)−(finite)`. **Not yet localized.**

## Impact / scope

- A genuine **single-class bit-identity gap** in `alignSubtree` / `reattachMtm` on evolved histories —
  the ported moves are NOT bit-identical to `runMCMC` on all reachable states (they were validated only
  on histories their gate configs reach). `alignNode` is benign (decision + MSA match; logHR trace only).
- Blocks the mixture×align closure for these moves (the mixture can't be validated until the underlying
  single-class realign matches).
- Does NOT affect: `alignBranch` (any model), the substitution likelihood / +I/+Γ / GTR moves, the
  topology moves' NON-realign path, or any chain that does not evolve into an infeasible-realign history.

## Next steps (when resumed)

1. Instrument TS (`tryAlignNodeProposal` / `logSplitAndAlignProbDecomposed` / the SamplePaths reverse
   density) to print the −∞-producing term on a divergent iter; identify which term the engine's port
   under-rejects.
2. Reproduce the −∞ in the engine port (match TS's guard / density exactly).
3. Add MIXED-chain regression gates (treeScale+branchSlide+realign) to the single-class
   alignNode/alignSubtree/reattach parity so the divergent evolved histories are covered.
4. Then the mixture×align closure for these moves follows (the mix threading is already in place +
   inert for the trivial path).

## P2 state at pause (2026-09-25)

Bit-identical to `runMCMC` (0 selection/accept mismatches, final state byte-identical, logHR Δ≲1e-13):
all substitution likelihoods; the +I `pInvSlide` / +Γ `alphaSlide` moves; GTR `freqBlockGibbs` /
`exchBlockGibbs` (incl. K/S adaptation); every align/topology move on the histories their gates reach;
**alignBranch under +Γ/+I**. Whole-class hardening: `serde_json float_roundtrip`
([[serde-json-float-roundtrip]]). Deferred-by-name (rust-port.md §15): this realign −∞ divergence;
GTR×mixture; the mixture profile at arbitrary nodes (only relevant once the realign −∞ is fixed);
non-default kappaRange; IUPAC; burnIn>0 adaptation; the P3 runner/native-CLI + fixed summation order.
