# Attachment-locus ratchet fixtures

Frozen gold-standard fixtures for `attach-locus-ratchet.test.ts` — the anti-exaggeration gate on
reattachMTM's topology-move proposal quality.

Each fixture is anchored on a **real bali-phy accepted single-SPR move** (before/after history pair dumped
by the instrumented fork, `$BALIPHY_SPR_DUMP_DIR`). bali-phy proposed AND accepted the move, so a good
attachment provably exists — at the after-topology edge (`correctEdge`).

## Files per fixture `<name>` (= `<family>-<moveIdx>`)
- `<name>.before.{tree,fasta}` / `<name>.after.{tree,fasta}` — the committed bali-phy move (small; lets the
  ratchet reconstruct the prune + recompute the surrogate deterministically).
- `<name>.fixture.json` — the **frozen TRUE attachment-locus posterior**: per candidate edge (l,n),
  `truthEdge = logSumExp` over a dense grid of (split `u` × pendant length `l_mx` × sampled midpoint
  alignment) of the EXACT pendant-alignment marginal `deferredReattachWeightFromSplit(h_m,…).deferredWeight`.
  That marginal is validated to machine precision vs brute-force enumeration by
  `deferred-reattach-weight-{gapped,protein}.test.ts`, so these values are trustworthy and immutable.
  Each grid point records `mCols`/`lCols` so the all-match-vs-gapped midpoint mix is visible.

## What the ratchet checks
It re-scores the CHEAP, deterministic surrogate `scoreCarriedEdgeSub` (what reattachMTM's likelihood-weighted
policy selects by) live from `<name>.before`, and pins its fidelity to the frozen truth (correct-edge rank,
Spearman edge rank-correlation). A surrogate change moves the numbers ⇒ pins break ⇒ re-pin intentionally.

## The fixture set spans BOTH regimes (so no efficacy claim can be over-stated)
The `(surrRank, truthRank)` pair per move (rank of the bali-phy-accepted edge under the surrogate / the true
marginal; 0 = top) is pinned in the test's `EXPECT` map:
- AGREEMENT (surrRank 0): globins-7,12,13,15,22,40,45 — the surrogate ranks the accepted edge top.
- SURROGATE MIS-RANK (truthRank 0, surrRank 1): globins-16 — accepted edge is marginal-best but surrogate ranks
  it 2nd (a score-quality miss).
- STOCHASTIC MOVE (truthRank=surrRank=1): globins-25,30 — bali-phy accepted the 2nd-best edge (our target agrees).
- OUTGROUP ANOMALY (truthRank 13, surrRank 8, negative Spearman): globins-35 — bali-phy moved the divergent
  outgroup to our marginal's WORST edge; likely a parameter-landscape difference (fixture truth is under FIXED
  LG+λ=0.02; bali-phy sampled its own params). See `doc/findings/topology-mixing-gap-2026-07-13.md`.

## Regenerate (one command per move)
```
EVOLMOVES_DISABLE_WGSL=1 npx tsx ts/experiments/gen-attach-fixture.ts <dumpDir> <moveIdx> <family> \
    ts/__tests__/__data__/attach-locus/<family>-<moveIdx>.fixture.json [nSeeds]
# then copy <dumpDir>/move_<moveIdx>.{before,after}.{tree,fasta} to <family>-<moveIdx>.{before,after}.{tree,fasta}
# and update EXPECT[<family>-<moveIdx>] in attach-locus-ratchet.test.ts with the printed truthRank/surrRank/spearman.
```
Params are LG + indel λ=0.02 μ=0.021 r=0.5 (documented default), identical for truth and surrogate.
