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

## Regenerate (one command per move)
```
EVOLMOVES_DISABLE_WGSL=1 npx tsx ts/experiments/gen-attach-fixture.ts <dumpDir> <moveIdx> <family> \
    ts/__tests__/__data__/attach-locus/<family>-<moveIdx>.fixture.json [nSeeds]
# then copy <dumpDir>/move_<moveIdx>.{before,after}.{tree,fasta} to <family>-<moveIdx>.{before,after}.{tree,fasta}
# and update EXPECT[<family>-<moveIdx>] in attach-locus-ratchet.test.ts with the printed truthRank/surrRank/spearman.
```
Params are LG + indel λ=0.02 μ=0.021 r=0.5 (documented default), identical for truth and surrogate.
