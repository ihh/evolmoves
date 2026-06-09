# `resumeMCMC` non-reproducibility — node renumbering, not a round-trip fidelity gap

_2026-06-09 · Lambda · precise diagnosis of the one test that fails on
`fix/odds-emission-pswm` (`mcmc-checkpoint.test.ts`). Supersedes the earlier
loose "cigartree snapshot/resume round-trip gap" framing._

## Symptom

On `fix/odds-emission-pswm`, the otherwise-green suite (582/583) has one failure:
`mcmc-checkpoint.test.ts › snapshot + resume produces the same final history`.
A full 30-iter run ends at logL `-21.6776`; a resume from the iter-9 snapshot
ends at `-20.1244` (Δ = 1.553 nats). The test demands the two trajectories match
to 9 dp.

## It is NOT the obvious suspects (all ruled out empirically)

- **Cigartree round-trip is LL-lossless.** `historyToCigarTree → cigarTreeToHistory`
  on the actual iter-9 snapshot history reproduces its logL to `0.0e0` (and is
  idempotent on a second round-trip). `diag-cigar-roundtrip.ts`, `diag-snap9.ts`.
- **`fastForwardRNG` is bit-exact.** `fastForwardRNG(seed, N)` produces the
  identical LCG stream as advancing `seededRNG(seed)` N times, for N ∈ {0,1,5,333}.
  `diag-ff.ts`.
- **`rngCallCount` accounting is complete** (it reads the `CountedRNG` wrapper,
  which all move kernels draw from) and the snapshot is taken after the iteration
  is fully processed.

So at the start of iter 10 the resumed chain has an LL-identical history **and**
the exact same RNG position as the full run — yet iter 10 already diverges
(`diag-resume-traj.ts`: A and resume disagree from the first compared iteration).

## Root cause: node IDENTITIES are permuted by the round-trip, and the sampler is not invariant to that

`cigarTreeToHistory` re-derives the `Node`→name map by a traversal that does **not**
preserve the original integer node ids:

```
node->name orig : 0→a 1→b 2→e 3→c 4→d 5→f 6→g
node->name recon: 0→c 1→d 2→f 3→a 4→b 5→e 6→g
```

(The branch-key *set* and its sorted order are preserved, but the node integers
behind them are relabelled.) `SampleSubtree` / the subtree-expansion step select a
node/subtree in a way that depends on node-identity ordering, so the **same RNG
draw maps to a different subtree** after a resume. The chains then diverge.

**Why it was hidden until now.** Before the odds-emission fix, alignment moves
rejected/were-silent at this scale (`alignSubtree` proposed but produced no change),
so the renumbering never altered the realised history → the trajectory matched
trivially and the test passed. The odds fix makes alignment moves accept, so the
renumbering now changes which subtree each post-resume iteration touches → the
trajectory diverges. **The fix exposed this; it did not cause it.** Confirmed
reproducing with `EVOLMOVES_DISABLE_WASM=1` (pure-TS path), so it is unrelated to
the WASM/GPU tiers.

## Resolution (2026-06-09, commit ce79b10) — node-identity preservation + canonical sampler

Both were needed, and there turned out to be a SECOND order-sensitive factor
beyond renumbering:

1. **Node-identity-preserving snapshots.** `historyToCigarTree` now emits each
   node's integer id (`node` field); `cigarTreeToHistory` honours those exact ids
   when every node carries one (back-compat: fresh post-order numbering when any
   is missing). So the round trip no longer renumbers.

2. **Canonical sampler enumeration.** Node-id preservation alone did NOT fix it:
   the round trip ALSO permutes the `tree` Set's *iteration order* (JS
   Sets/Maps iterate in insertion order), and `SampleSubtree`'s branch draw,
   unvisited-node draw, neighbour expansion, and peripheral shuffle all read that
   order. Confirmed by `diag-resume-traj` (reordering `tree` alone restored
   bit-replay) and `diag-resume-mech` (passing the exact pre-round-trip History
   object reproduced the full run — proving the resume *mechanism* and
   `fastForwardRNG` were already correct, and the round trip was the sole cause).
   `SampleSubtree` now sorts each Set by id/key before the rng draw, making the
   proposal a pure function of the tree's logical content. Selection stays uniform
   and consumes the same rng draws → proposal distribution, M-H ratio, and
   rng-call accounting unchanged.

Result: full-run and snapshot+resume bit-replay (identical logL trajectories);
whole suite **583/583 with zero re-baseline** (every other MCMC test asserts a
distribution/identity, invariant to the rng→branch relabelling). This is a
latent-reproducibility fix, not just a test repair — any serialization path
(incl. `resumeMCMCAsync`) gets deterministic resume for free.

Not yet canonicalized: runner-level move selection (NNI / PG / branchSlide in
`mcmc-runner{,-async}.ts`) has the same latent order-sensitivity but is not
exercised by any resume test; it is being canonicalized on the surviving async
runner as part of the sync→async rollup (the sync runner is being deleted).
Diagnostics: `ts/experiments/benchmarks/m3/diag-{cigar-roundtrip,resume-traj}.ts`.
