# Band-compact, analytic-delete Forward (optimized envelope Forward)

**Status:** implementation note — **NOT a spec change.** TS implemented +
validated; Rust / WGSL / linear-space backward pending.
**Author:** Lambda agent, 2026-06-06
**Supersedes:** the earlier framing of this file ("propose a LaTeX envelope
tightening / reachability-prune"). That framing was wrong — see §1.

---

## 0. TL;DR

The coordinate-envelope δ-extension (the trailing-delete "staircase",
`main.tex` line 1292) is currently **materialized** by every Forward tier
(TS `SmideForwardMatrix`, WASM, WGSL). It shouldn't be: 51–69% of a banded
envelope's cells are in that staircase and most are backward-unreachable
dead-ends. The *optimized* Forward should materialize only the band
`[xbegin(y), xend(y))` and compute the staircase's geometric D-continuation
**analytically**, feeding it into the next row's overhang columns
`[xend(y), xend(y+1))`. This yields the **identical** `F(i,j,k)` and
`ForwardLikelihood` (it's an implementation optimization, not a different
model), so **no LaTeX change is needed**.

Implemented in TS as `SmideForwardBandCompact` (`ts/smide.ts`), validated
cell-for-cell (≤1e-14) against the materialize-everything oracle
(`ts/__tests__/smide-bandcompact.test.ts`).

## 1. Why this is NOT a spec change (correction)

`main.tex` §"Forward algorithm with envelope" (line ~1498) states its
cell-by-cell recurrence "is presented succinctly for debugging and
verification," and that "in practice, two implementations should be
developed," one optimized (lines 1499-1503). So an optimized Forward that
computes the *same* `F(i,j,k)` by a different procedure is explicitly within
the spec. The δ-extension (line 1292) exists for **connectivity** (bridging
guide deletions > K, line 1302-1305) and is correct as written; the
optimized implementation simply must not *store* the staircase it implies.

`SmideForwardMatrix` correctly stays as the materialize-everything oracle
(the "succinct verification" form). The gap was that the *optimized* tiers
mirrored the oracle instead of doing the analytic treatment.

## 2. The staircase is mostly dead, and always geometric

Empirical (near-diagonal banded guide, DNA), from the earlier probe:

| Lx×Ly | K | visited | end-reachable | staircase (D, i≥xend) |
|---|---|---|---|---|
| 150² | 20 | 19053 | 49% | ~51% of visited |
| 300² | 20 | 60828 | 31% | ~69% of visited |

In the staircase region `i ≥ xend(y)`, only D is admitted and M/I are
absent, so the D recurrence collapses to a pure geometric chain:
`F(i,y,D) = F(xend(y), y, D) · t_DD^{i − xend(y)}`, seeded by the last band
cell: `F(xend(y), y, D) = Σ_{k'∈{M,I,D}} F(xend(y)−1, y, k') · t_{k',D}`.

## 3. Algorithm (as implemented in TS)

Orientation: **outer over descendant rows j, inner over ancestor band i**
(transposed from `SmideForwardMatrix`'s i-outer loop), because `D` recurs
*within* a row (`D[i,j] ← (i−1,j)`) while `M`/`I` read the previous row.

Per row `j`, materialize only `i ∈ [xbegin(j), xend(j))`:
- `M[i,j] ← (i−1, j−1)` (prev row), + odds-ratio match emission.
- `I[i,j] ← (i, j−1)` (prev row).
- `D[i,j] ← (i−1, j)` (same row, just-filled).
- A unified accessor `internalF(i,j,state)` returns band cells from storage
  and, for `i ≥ xend(j)` with `state=D`, the geometric closed form. The
  recurrence calls it for the previous row, so the analytic staircase is fed
  into row j's overhang columns `[xend(j−1), xend(j))` automatically — no
  separate overhang code.
- After filling row j, cache `logDseed[j] = log F(xend(j), j, D)` from the
  last band cell, for the next row's overhang lookups.

`getLogF(i,j,k)` answers any cell (band from storage, staircase from the
closed form) so it stays cell-for-cell comparable to the oracle.

Cost: O(Σ_j band width) instead of O(Lx·Ly) — ~15× fewer cells at narrow
banded 300², for ALL tiers (the CPU tiers are arithmetic-bound, so this is a
direct speedup; on GPU it enables a true band-compact layout).

## 4. coordBounds (additive, code-only)

`AlignmentEnvelope` gained an optional `coordBounds: {xbegin[], xend[]}` set
by `CoordEnvelope` / `FullEnvelope` (and thus `AlignmentBandedEnvelope`).
Additive; does not change `visits()` semantics. Envelopes without it
(`LocalAlignmentEnvelope`'s path region) fall back to `SmideForwardMatrix`.

## 5. Status / remaining work

- [x] TS `SmideForwardBandCompact` — forward + `getLogF` + `getLogForward`,
      validated vs oracle (`smide-bandcompact.test.ts`, 9 cases, ≤1e-14).
- [ ] Full-storage **traceback** over the band-compact matrix: read band
      cells; where the forward arrived via the analytic delete-continuation,
      sample the delete-run length from its geometric weights (recompute from
      the seed). Tractable; the band-only storage suffices.
- [ ] **Linear-space divide-and-conquer** (Hirschberg) over the band-compact
      structure — the reverse strip's staircase handling is a genuinely
      *different analysis* (the geometric continuation must be seeded/summed
      in reverse, not by forward symmetry). Belongs with the strip kernels.
- [ ] Wire as the optimized reference; make WASM/WGSL match it.
- [ ] Rust port; WGSL port (transposed kernel: outer-j, inner-i band, D as
      the within-row affine scan).

## 6. Reference

Design follows the user's JAX sketch (`~/tmp/pairhmm.py`, rough/partially
debugged): band-compact `Fsparse`, `lax.scan` over rows wrapping
`associative_scan` over the band (D-recurrence), `Fprev_del_pad` = the
analytic delete continuation feeding the next row.
