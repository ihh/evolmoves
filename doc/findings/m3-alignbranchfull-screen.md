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

## Implied Stage-2

Heavy `alignBranchFull` + moderate `treeScale`, low node / expansion / alignSubtree,
`band` small (24; irrelevant). Stage 2 reduces to a small grid over
{wBranchFull × wTS} with the rest pinned low — a far smaller search than the banded
screen implied.

Data: `doc/findings/m3-data/stage1-bf/{F-std,F-hard}/`.
