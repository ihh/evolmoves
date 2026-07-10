# Consolidated LaTeX amendment — direction-invariant realign envelopes

**Status: APPROVED (Ian, 2026-06-30, "Full fix now"); supersedes
`makepairguide-relay-fix-latex-amendment.md` and the wiring section of
`f210-minimal-envelope-latex-amendment.md`.**

One root cause, three faces: realign envelopes were built from a **direction-variant
guide** — the relay node chosen by branch length, and the box corner resolved as a fixed
numeric `(m,x)` cell in m's **re-sampled** frame.  The membership guard (`\alignnodesprob`,
shipped) already keeps this *correct* by rejecting out-of-box reverse paths, but at the cost
of acceptance (over-rejection), and it is not in the spec.  The fix makes the envelope a
deterministic function of the move's **invariant homology columns, re-resolved per frame**,
so it is direction-invariant *by construction* — restoring efficiency, encoding the spec,
and unifying the local envelope with the F2.10 minimal envelope.  Confirmed (3 adversarial
proof passes): DB needs per-frame self-consistency + the guard, NOT envelope-cell equality;
the F2.10 zero-width-pin proof extends to the banded inter-pin window because each exchanged
path is scored against its own frame's per-frame-resolved band.

## A. `\makepairguide` relay → on-path endpoint (main.tex:2767-2772)

Current:
```
\If{$\ell_{lm} < \ell_{mn}$} \State $k \gets l$ \Else \State $k \gets n$ \EndIf
\State $\alpha^{(mx)} \gets \getpair_{mk}(\msa) \compose \getpair_{kx}(\guidemsa)$
```
Proposed (and add `\tree_0` — the pre-split tree where `(l,n)` is an edge and `x` is present
— to the inputs; callers already hold it):
```
\State $k \gets \nearendpoint(\tree_0, x, l, n)$
  \Comment{the endpoint of $(l,n)$ on $x$'s side (reached first walking from $x$ without
           crossing $(l,n)$); a topology property, direction-invariant}
\State $\alpha^{(mx)} \gets \getpair_{mk}(\msa) \compose \getpair_{kx}(\guidemsa)$
```
with the new helper (near `\alglabel{makepairguide}`):
> `\nearendpoint(\tree, x, l, n)`: the endpoint of edge `(l,n)` reached first on a walk from
> `x` that does not cross `(l,n)`.  By the column-connectivity lemma (a homology column's
> present-set is a connected subtree), this endpoint lies in every column linking `x` to the
> `(l,n)` region, so `\getpair_{mk}\compose\getpair_{kx}` recovers exactly the invariant
> m↔x homology set (complete, no false positives), independent of branch lengths and of
> realign direction.

## B. `\localalignmentenvelope` = the two-pin `\minimalrealignenvelope` (main.tex:1456-1464)

Current: `\localalignmentenvelope = \localenvelope(V^{(p)}, V^{(a)}, c_1, c_2)` (most-probable
state path outside a box, banded inside).

Proposed:
```
\localalignmentenvelope(\len_x,\len_y,a,K,c_1,c_2) = \minimalrealignenvelope(\len_x,\len_y,a,K,[c_1,c_2])
```
with the note:
> The two flanking match anchors $c_1, c_2$ are the two PINS of `\minimalrealignenvelope`
> (\secref{minimalrealignenvelope}); the band between them is the free window.  This replaces
> the earlier hybrid $\localenvelope(V^{(p)}, V^{(a)}, c_1, c_2)$, which (i) did not actually
> *force* the anchor matches — a banded corner admits an inserted residue at the anchor, the
> model permitting $\del\to\ins$ — and (ii) built the corner from a direction-VARIANT
> $\alignedpos$ in the re-sampled m-frame, so the forward and reverse boxes differed; the
> membership guard of \secref{forward} kept this correct by scoring out-of-box reverse paths
> $-\infty$ (correct, but over-rejecting).  The two-pin form forces the anchors as matches
> and, being a deterministic function of $(a, P)$ re-resolved per frame, is
> direction-invariant by construction — so the guard then does only its proper minimal job
> (zeroing genuinely-unproducible paths).

## C. Anchor / pin validity (main.tex `\secref{minimalrealignenvelope}` + `\makepairguide`)

Add to the pin definition:
> A pin/anchor column is valid iff it is an across-realigned-branch match (its attaching-node
> residue is matched to its $x$-residue) present in BOTH `\buildmsa(\history)` and
> `\buildmsa(\history')` — i.e. a column the realign neither creates nor destroys (a column
> "carried through intact").  A column failing this in either frame is demoted to the free
> band (not a pin) — applied symmetrically, so the forward and reverse pin sets agree on
> exactly the columns whose match genuinely persists across the move.  ($\alignedpos$ for
> such a column resolves to a real m-cell in each frame; for a non-pin column it is free.)

## Detailed-balance argument (for the spec prose / record)

The forward realign samples the new path in m's sampled frame ($h_m$); the reverse density
scores the old path in m's original frame ($\history_0$); the involution pairs them.  Each
path is scored against its **own** frame's envelope, re-resolved per frame from the same
invariant pin columns (and the band between pins re-interpolated per frame — never
transported).  DB therefore requires **per-frame self-consistency + the membership guard**,
not numeric envelope-cell equality across frames; the per-frame-invariant-column construction
provides exactly that.  This is the F2.10 zero-width-pin proof extended to the banded
inter-pin window (the band is a deterministic function of the per-frame-resolved pins + that
frame's $\len_x,\len_y$).  Residual the proof cannot close: the connectivity lemma (assumed),
and the analytic banded-interior extension (a flux/TV gate on a divergent real-m↔k-indel
fixture is the *refutation* backstop, never a proof).

## TypeScript / test impact

- `ts/history.ts`: `MakePairGuide` relay → `nearFarEndpoints(pre-split tree, x, l, n)`
  (thread `\tree_0`); emit per-frame pins; `MakeEnvelope` gains the pin-list dispatch
  (already present — wire it); `LocalAlignmentEnvelope` call → `minimalRealignBand` with the
  two anchors as pins.
- `ts/mcmc.ts`: export `nearFarEndpoints` (or move to `ts/tree.ts`); thread the pre-split
  tree + pins through `SplitAndAlign`/`logSplitAndAlignProb*`/`AlignNodes`/`logAlignNodesProb`
  and `pruneGraftAlignForward` / the AlignSubtree realign entry.  **Footguns:** the inter-pin
  band must be re-interpolated per frame (never transport `begin/end` arrays); anchor-validity
  evaluated per frame at pin selection.  Keep the membership guard (`mcmc.ts:682`).
- `ts/envelope.ts`: `minimalRealignBand` already implements the per-frame band; ensure
  `LocalAlignmentEnvelope` either delegates to it or is replaced at call sites.
- Tests: keep `_stat_db_finiteK_permove` green (banded DB); add a `_stat_db_*` flux/TV gate on
  a divergent fixture (refutation backstop); a unit test that `MakePairGuide`'s relay equals
  `nearFarEndpoints`; confirm AlignSubtree/AlignNode/PGA consistency tests (full-envelope
  bit-identical; local/banded trajectory changes → re-pin goldens; acceptance should improve).
