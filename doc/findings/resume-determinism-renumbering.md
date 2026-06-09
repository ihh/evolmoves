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

## Options (a human decision — not actioned)

1. **Relax the test to semantic equivalence.** Bit-exact trajectory reproduction
   across a cigartree-based snapshot is *fundamentally impossible* while the
   round-trip renumbers nodes and the sampler is node-identity-sensitive. The test
   only ever passed because moves were silent. Assert instead: resume yields a
   valid `History`, continues the chain, and (over a longer run) the right
   stationary distribution — not a 9-dp trajectory match. Cheapest; honest about
   what cigartree snapshots guarantee (posterior-correct resume, not bit-replay).
2. **Make snapshots node-identity-preserving.** Store the `Node`→name (and node
   integers) alongside the cigartree, and have resume rebuild with the original
   numbering, so the post-resume sampler sees identical node ids → bit-replay.
   More work; touches the snapshot schema (and likely `resumeMCMCAsync`, which is
   cigartree-based too).
3. **Make move selection invariant to node renumbering** (canonical node order
   keyed by leaf-set / name, not integer id). Most principled but the largest
   blast radius (touches the sampler, shared-harness territory).

`resumeMCMC` is `@deprecated` in favour of `resumeMCMCAsync`; whichever option is
chosen should be applied to the async path too. Diagnostics:
`ts/experiments/benchmarks/m3/diag-{cigar-roundtrip,resume-traj}.ts`.

## Bearing on the odds-emission merge

The odds-emission fix itself is complete and validated across all three tiers
(TS, Rust/WASM, WGSL) with three-tier parity green and the live alignment-mixing
payoff (`alignment-mixing-conclusion.md`). This checkpoint failure is the **only**
red test, is pre-existing, and is independent of the emission change. Merging the
branch to `main` would land this one red test until one of the options above is
taken — hence the merge is held for a human call.
