# Proposal (spec-first draft): the anti-diagonal alignment envelope

**Status:** standalone spec draft for review. Not yet in LaTeX, TS, or Rust.
**Author:** Lambda agent, 2026-06-07
**Workflow (per IH):** define here (spec-first) → implement in TS (validate vs
the row-envelope oracle) → try on GPU → if it works, bless into `main.tex` and
build the Rust version. A slight, deliberate departure from latex-first: we are
still writing the spec first, just in this doc rather than the LaTeX.

---

## 1. Motivation

The current coordinate-based envelope (`main.tex` §"Coordinate-based",
`\envelopefor`) measures departure from the guide **along a row**: for each
descendant row `y`, an ancestor interval `[xbegin(y), xend(y))`. This has two
warts:

1. **The δ (D-state) staircase.** To stay connected when the guide has a
   deletion larger than the band, the indicator admits a δ-state at *every*
   `x ≥ xend(y)` (`main.tex` line 1292). Empirically (see
   `band-compact-analytic-delete-forward.md`) 51–69% of a banded envelope's
   cells are this staircase, and ~most are backward-unreachable dead cells.
   We work around it with the analytic delete-continuation (band-compact
   Forward), but it is an extra mechanism.
2. **Connectivity must be enforced by hand.** The spec requires
   `xbegin(0)=0`, `xend(Ly)=Lx+1`, `xend(y)>xbegin(y)`, and (for `y>0`)
   `xend(y)>xbegin(y-1)` — and even then the δ-states are needed for large
   guide deletions.

Measuring departure from the guide **along the anti-diagonal** instead removes
both warts: connectivity is automatic and there is no staircase. It also keeps
the same compact per-line storage indexing.

## 2. Coordinates

Let `(x, y)` be ancestor/descendant positions, `x ∈ [0,Lx]`, `y ∈ [0,Ly]`.
Define the **anti-diagonal index** `d = x + y ∈ [0, Lx+Ly]`. Within a fixed
`d`, a cell is identified by `x` alone (then `y = d − x`). The natural in-band
range of `x` on diagonal `d` is `x ∈ [max(0, d−Ly), min(Lx, d)]`.

Pair-HMM transitions in `(d, x)` coordinates:
- `M: (x,y) → (x+1,y+1)` ⇒ `d → d+2`, `x → x+1`.
- `I: (x,y) → (x,y+1)`   ⇒ `d → d+1`, `x → x`.
- `D: (x,y) → (x+1,y)`   ⇒ `d → d+1`, `x → x+1`.

So a cell on diagonal `d` reads only **earlier** diagonals:
`M(x) ← (d−2, x−1)`, `I(x) ← (d−1, x)`, `D(x) ← (d−1, x−1)`. (This is exactly
why an anti-diagonal sweep needs no within-line scan — see
`smide_forward_antidiag.wgsl`.)

## 3. The guide as a function of d

Let the guide alignment `A` be the monotone path `(0,0) → (Lx,Ly)` (as in
`\alignmentbandedenvelope`). Because `A` is monotone, `x` is non-decreasing
along it, so define `gx(d)` = the (piecewise-linear-interpolated) ancestor
coordinate where the guide crosses anti-diagonal `d`:
`gx(0)=0`, `gx(Lx+Ly)=Lx`, and `gx` non-decreasing with `0 ≤ gx(d+1)−gx(d) ≤ 1`
(the guide advances `x` by at most 1 per unit increase of `d`). [Construction:
walk `A`'s segments and interpolate `x` against `d=x+y`, mirroring the row
envelope's `f(y)` interpolation in `\alignmentbandedenvelope`.]

## 4. The anti-diagonal envelope

For a band half-width `K/2`, cell `(x, d−x)` is **admitted** iff
```
  xlo(d) ≤ x ≤ xhi(d),
  xlo(d) = max( max(0, d−Ly), ceil( gx(d) − K/2 ) ),
  xhi(d) = min( min(Lx, d),  floor( gx(d) + K/2 ) ).
```
The indicator depends only on `(d, x)` and the band functions `xlo, xhi`; **it
does not depend on the state `k`** (no δ-extension). Compare the row envelope's
`\envindicator`, whose only `k`-dependence was the δ-staircase — which is gone
here.

The admitted set is a per-anti-diagonal interval, exactly analogous to the row
envelope's per-row interval — so it stores the same way (§7).

## 5. Connectivity is automatic (sketch)

Claim: with `K ≥ 2`, every admitted cell lies on a complete `S→E` path inside
the envelope, and no hand-tuned boundary conditions are needed.

Because `0 ≤ gx(d+1) − gx(d) ≤ 1`, consecutive bands overlap: the predecessors
a cell on `d` needs — `(d−1, x)` and `(d−1, x−1)` for I/D, `(d−2, x−1)` for M —
fall within `[xlo(d−1), xhi(d−1)]` / `[xlo(d−2), xhi(d−2)]` whenever the band
half-width is ≥ 1 (so the centre `gx` shift of ≤1 per step is covered). The
start `(0,0)` is on `d=0` (the only cell) and the end `(Lx,Ly)` is on
`d=Lx+Ly` (the only cell), both forced in-band by `gx(0)=0`, `gx(Lx+Ly)=Lx`.
Hence a connected band of overlapping intervals from `d=0` to `d=Lx+Ly`. **No
`xbegin(0)=0`/`xend(Ly)=Lx+1`/δ-extension special cases.** (To be made rigorous
+ empirically checked in TS, §8.)

## 6. No D-staircase

Trailing deletes — the reason for the row envelope's δ-extension — are, in
anti-diagonal coordinates, simply `D` steps that advance `d → d+1` and stay in
the band (the band tracks the guide as it runs out to `(Lx, Ly)`). They are
ordinary band cells on later anti-diagonals, not a special lower-triangular
region. So the dead-cell problem (§1.1) does not arise: the band is ~`K·(Lx+Ly)`
cells with no staircase tail.

## 7. Storage

`band[d][x − xlo(d)]`, `d ∈ [0, Lx+Ly]`, width `W = max_d (xhi(d)−xlo(d)+1) ≈
K+1`. Identical compact indexing to the row band `band[y][x − xbegin(y)]`, so
the band-compact Forward machinery (TS/Rust/WGSL `SmideForwardBandCompact`)
ports with the line index reinterpreted as `d` instead of `y` and the within-
line axis as `x` instead of... `x` (same), with the recurrence's predecessor
offsets changed to the `(d−1, d−2)` pattern of §2.

## 8. Implementation plan

1. **TS** (`ts/envelope.ts` + a band-compact-style Forward): build the
   anti-diagonal envelope + an anti-diagonal Forward; validate `getLogForward`
   / `getLogF` **cell-for-cell against the row-envelope oracle**
   (`SmideForwardMatrix`) — the *same* posterior, since both sum the same
   pair-HMM over a band around the same guide (modulo which cells each admits;
   compare the Forward **likelihood**, which must match within f64 tol if the
   anti-diag band is a superset of the contributing cells, or re-derive the
   exact equivalence). Expect ~neutral-to-slightly-worse CPU perf (the user's
   prior: "probably only hurt performance … but maybe not by much").
2. **GPU**: anti-diagonal sweep (one pass per `d`, like
   `smide_forward_antidiag.wgsl`), band-compact storage. NB the perf caveat
   below.
3. **Bless into LaTeX** (`main.tex`): if TS+GPU validate, propose the
   `\envindicator` replacement / addition + the connectivity lemma.
4. **Rust**: port + parity, completing TS↔Rust↔WGSL.

## 9. Perf caveat (from the idea-(1) prototype)

The simple anti-diagonal *traversal* (one compute pass per diagonal,
`smide_forward_antidiag.wgsl`) was benchmarked at full scale and **ties, but
does not beat, the single-workgroup rowscan** (200²–800²: ~equal; both ~8×
WASM) — its multi-SM parallelism is eaten by per-pass overhead (`Lx+Ly` passes)
+ strided memory access. So the anti-diagonal envelope's primary value is
**formulation cleanliness** (no staircase, automatic connectivity), not a GPU
speedup. A GPU speedup from anti-diagonal would require a *tiled* block-
wavefront (≈`(Lx+Ly)/B` passes), which is a separate, larger effort. The clean
envelope may still pair well with that tiling later.

## 10. Open questions for review

1. Exact-equivalence vs the row envelope: do we want the anti-diag envelope to
   admit *exactly* the contributing cells (then the Forward likelihood equals
   the row-envelope Forward only if both bands cover all contributing paths), or
   is it a *different* (but still valid) restriction of the same target? For SBC
   correctness what matters is that the proposal `Q` is a proper normalized
   distribution over alignments — the envelope just bounds its support. State
   the intended invariant.
2. Band half-width `K/2` along the anti-diagonal vs the row `K`: the geometric
   relationship (an anti-diagonal band of half-width `K/2` corresponds to a
   row band of a different width). Pin the conversion so existing `bandWidth`
   configs map sensibly.
3. Does any consumer rely on the row envelope's `visits(i,j,k)` per-cell
   semantics beyond Forward + traceback? (Same question as the band-compact
   note.)
