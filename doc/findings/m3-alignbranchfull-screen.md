# M3 Stage-1 re-screen with alignBranchFull as the alignment workhorse (2026-06-10)

The committed banded-alignBranch Stage-1 screens (`m3-data/stage1-redo/`) showed a
fixture-dependent inconsistency: the alignment-move weight `wBranch` was the
dominant positive factor at F-std but **dead** at F-hard, while the `band` axis was
dead at F-std but the **dominant** factor at F-hard. Both reduce to one artifact —
the screen measured *banded* alignBranch (band-24), which is too tight at the
longer / more-diverged F-hard, so widening the band helped and the banded move
looked weak. Separately measured: `alignBranchFull` (unbanded Holmes–Bruno Gibbs)
is ~15× ESS/sec over banded alignBranch.

This re-screen retargets the alignment-weight factor `wBranch → wBranchFull`
(drives `alignBranchFull`; banded `alignBranch` zeroed in the baseline), keeping
the same PB-12 design and the `band` axis as a control. Same sizing (R=2 × 4 chains
× 2000 iter, gpuPolicy=neither, shared seedBase). Cache-off-equivalent (the F5.10
cache is ESS/sec-neutral here — see `diag-chain-throughput`).

## Result: the inconsistency is RESOLVED

|Δ|/noise (σ), signed by the effect's direction on ESS/sec:

| factor | banded F-std | banded F-hard | **Full F-std** | **Full F-hard** |
|---|---|---|---|---|
| alignment weight | **+4.6** | dead 0.3 | **+2.3** | **+3.6** |
| band            | dead 0.4 | **+1.8** | dead 0.4 | −2.1 |

- **alignBranchFull is consistently POSITIVE** on both fixtures (was dominant at
  F-std, dead at F-hard for banded). The unbanded workhorse helps everywhere.
- **band collapsed** from dominant-driver (banded F-hard) to dead / weak-negative —
  the full-envelope workhorse ignores it; where it registers (F-hard) a *wider*
  band slightly HURTS (the minor banded moves pay for it without benefit).
- ESS/sec roughly doubled overall: F-std best point 1.05 (vs banded 0.34),
  F-hard up to ~0.57 (vs banded ≤0.50) with a higher floor.

## Cross-fixture robust signals (both alignBranchFull screens)

- **alignBranchFull: positive** → the alignment workhorse.
- **wNode (alignNode): strongly negative** (−3.4σ / −4.2σ) → de-weight.
- **subExp: negative** (−1.4σ / −5.1σ) → minimal tree expansion (matches the
  internal-node-DOF analysis: expansion costs ESS/sec, value is escape-only).
- **alignSubtree: dead / negative** → minimal.
- Fixture-dependent (do NOT over-fit): treeScale (dominant+ at F-std, weak− at
  F-hard), wPG, wPGA, band-sign.

## F-big (8-leaf) — both designs

Ada's BANDED F-big (`m3-data/stage1-redo/F-big/`) and the alignBranchFull re-screen
(`m3-data/stage1-bf/F-big/`, this work) confirm the production-scale picture and the
band artifact (|Δ|/noise, signed):

| factor | banded F-big | **Full F-big** |
|---|---|---|
| alignment weight | dead (0.9) | **+2.0** |
| band             | **+3.6**   | dead (0.2) |
| treeScale        | dead (0.01) | dead (0.09) |
| subExp / wNode   | −6.5 / −1.5 | −1.3 / −1.3 |

- **band is the dominant driver in the banded design but DEAD with alignBranchFull**
  — the artifact is resolved at 8 leaves exactly as at the 4-leaf fixtures.
- **alignBranchFull is the SOLE strong survivor at 8 leaves** (+2.0σ, the only axis
  ≥1.5σ); everything else dead or weakly-negative.
- **treeScale is dead in BOTH designs** (0.01 / 0.09) — confirming it is a
  small-tree-only effect (dominant +4.9σ at F-std 4-leaf, gone by 8 leaves).

## Final cross-fixture conclusion (3 alignBranchFull fixtures)

| factor | F-std (4) | F-hard (4) | F-big (8) | verdict |
|---|---|---|---|---|
| alignBranchFull | +2.3 | +3.6 | +2.0 | **the workhorse — heavy** |
| wNode           | −3.4 | −4.2 | −1.3 | low |
| subExp          | −1.4 | −5.1 | −1.3 | low |
| alignSubtree    | dead | −1.8 | dead | low |
| band            | dead | −2.1 | dead | irrelevant (full-envelope workhorse) |
| treeScale       | +4.9 | −1.4 | dead | small-tree-only |

**Production config (8–12 leaf): alignBranchFull-heavy, everything else low.** The
only remaining free knob is the alignBranchFull *magnitude*.

## Stage-2 (collapsed)

The screen has reduced Stage-2 to a 1-D question — the optimal `wBranchFull`. Sweep
wBranchFull ∈ {1, 2, 4, 8} at F-big (8-leaf) and F-holdout (12-leaf), everything
else pinned at the screen-low baseline (band 24, treeScale low, node/expansion/
alignSubtree low), to find the ESS/sec peak (where extra alignment moves begin to
starve topology/branch-length exploration). Watch pTopo alongside ESS/sec — it is
low (~0.4–0.6) at 8 leaves, so topology mixing, not alignment, may become the
binding constraint at the production scale.

Data: `doc/findings/m3-data/stage1-bf/{F-std,F-hard,F-big}/`; banded reference at
`m3-data/stage1-redo/{F-std,F-hard,F-big}/`.
