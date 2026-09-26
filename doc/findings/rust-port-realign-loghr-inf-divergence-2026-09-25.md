# Rust-engine realign moves under +Γ: RESOLVED — two test-config omissions + one real mix-threading bug (2026-09-25)

**Status:** RESOLVED. The originally-reported "pre-existing single-class realign −∞ divergence" was
**NOT an engine correctness bug in the single-class kernel.** It decomposed into three distinct causes,
all now fixed; every align + topology move is bit-identical to `runMCMC` single-class AND under +Γ.
**Where:** the Rust P2 engine (`rust/src/engine.rs`) `align_node_move` / `align_subtree_move` /
`reattach_mtm_move` / `prune_graft_move` / `nni_move_impl`, and the mixture×align gate in
`ts/__tests__/engine-logsub-parity.test.ts`.

## What actually happened

The finding was uncovered by a `runMCMC`-vs-engine repro (`treeScale`+`branchSlide`+a realign move,
seed 7777) that **omitted two required/production config knobs**, so the TS side ran in a
non-production regime the engine deliberately doesn't implement, and by a genuine but NARROW
mixture bug in the topology-move weight. In order of discovery:

1. **Test-config: `bandWidth` omitted (⇒ confining envelope).** `bandWidth` is a required `MCMCConfig`
   field. The repro/gate omitted it ⇒ `undefined`. TS `logAlignNodesProb` has an **envelope-membership
   guard** (`ts/mcmc.ts` ~693): when `envcoords !== null || K !== Infinity` it returns **−∞** for a
   scored (matched-reverse) path that leaves the confining envelope. With `K = undefined`,
   `undefined !== Infinity` is `true` ⇒ the guard fires ⇒ TS scored the all-gap reverse path −∞ where
   the engine (hardcoded `FullEnvelope`, matching the PRODUCTION default `bandWidth: Infinity`) stayed
   finite. This is why `alignNode` "diverged". **FIX:** the gate now pins `bandWidth: Infinity` (the
   production full envelope — the "no band for hard alignments" default). No engine change.

2. **Test-config: `subtreeExpansionProb` omitted (⇒ TS never grows the subtree).** Also a required
   `MCMCConfig` field. Omitted ⇒ `undefined`; `SampleSubtree` does `rng() < undefined`, which is **always
   false** ⇒ TS never expands the subtree ⇒ every `SampleSubtree` returns `nLeaves = 1` ⇒ every
   `alignSubtree` structurally rejects (`leaves.length < 2` → `{acceptDraw: undefined}` → logHR −∞). The
   engine used `subtree_expansion_prob = 0.5` ⇒ grew the region ⇒ realigned ⇒ finite logHR (and
   sometimes accepted where TS "rejected"). **FIX:** the gate now sets `subtreeExpansionProb: mv.exp`
   matching the engine. No engine change. (The `SampleSubtree` port itself is bit-identical — the
   30-seed parity gate always passed.)

3. **Real engine bug: the MTM/SPR weight likelihood was single-class under +Γ.** `prune_graft_align_forward`
   (used by `reattachMtm`) and `prune_graft_forward` (used by `pruneGraft`/non-realigning `nni`/`nniAlign`)
   computed the reattach-weight likelihood `logLHPrime`/`logLHHistory` via single-class `log_sub_history`,
   even under an active +Γ/+I mixture. TS's `logLHPrime` routes through `computeLogSub` over the blocky
   (mixture) matrix, so the weight — hence the augmented-MH logHR — diverged by exactly the +Γ mixture
   correction (≈0.7 nats on DNA-4, up to ~22 nats on protein ⇒ accept flips). The align moves
   (`alignNode`/`alignSubtree`/`alignBranch`) were UNAFFECTED because they score their target via
   `engine_full_target`, which was already mixture-aware — that is why only `reattachMtm`/`pruneGraft`/
   `nni`/`nniAlign` showed the +Γ divergence. **FIX:** route `logLHPrime`/`logLHHistory` through
   `log_sub_history_mix` (threaded `mix: MixtureCfg` into `prune_graft_forward`; `prune_graft_align_forward`
   already received it); `log_sub_history_mix` reduces to `log_sub_history` for the trivial mix, so every
   single-class gate stays byte-identical.

## Gate (the resolution's proof)

`ts/__tests__/engine-logsub-parity.test.ts` `describe('P2 (mixture × align/topology) …')`: a 60-iter
mixed chain (`treeScale`+`branchSlide`+the move) under a FIXED +Γ (K=4, α=0.5, alphaSlide weight 0) vs
`runMCMC`, over **7 moves** (`alignBranch`, `alignNode`, `alignSubtree`, `reattachMtm`, `pruneGraft`,
`nni`, `nniAlign`) × the **DNA-4 / protein-6 / protein-8** fixture matrix (21 tests). All:
**0 selection mismatches, 0 accept mismatches, final MSA bit-identical, maxHRΔ ≤ 1.14e-13** (the
pre-existing align/indel-density machine-precision, identical to the single-class realign gates). The
gate PINS `bandWidth: Infinity` + `subtreeExpansionProb: mv.exp` (guarding against the two config
omissions re-appearing) and uses the finite-guarded logHR compare (a structural reject reports −∞ on
both sides; the engine's −∞ serializes to JSON `null`).

## Corrected scope (supersedes the earlier OPEN framing)

- There was **no single-class realign kernel bug.** The single-class MIXED gate (all moves interleaved)
  was already bit-identical; the "single-class divergence" was entirely causes (1)+(2) — TS config.
- The one genuine engine defect was the mixture-unaware topology-move weight (cause 3), fixed and now
  gated. `alignBranch`/`alignNode`/`alignSubtree` needed NO engine change (already mixture-aware via
  `split_and_align` + `engine_full_target`) — only the two config pins.
- Deferred-by-name (rust-port.md §15): mixture × the substitution PARAMETER moves' interaction, GTR ×
  mixture, non-default kappaRange, IUPAC, burnIn>0 adaptation — unchanged by this resolution.
