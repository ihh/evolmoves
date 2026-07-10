# Proposal: REVERT amendment B's `\localalignmentenvelope` redefinition

**Status: proposed (awaiting approval).  Supersedes the `\localalignmentenvelope`
part of `consolidated-realign-envelope-latex-amendment.md` (which is withdrawn —
it was wrong).**

## Why

Amendment B (committed `80c5bc2`) redefined `\localalignmentenvelope` as the bare two-pin
`\minimalrealignenvelope([c_1,c_2])`, on the stated grounds that the original hybrid form
"(i) did not actually force the anchor matches."  **That claim is false**, verified two ways:

1. **Formally**: the original `\localenvelope(V^{(p)},V^{(a)},c_1,c_2)` is built from
   `\hybridenvelope`, which **zeroes the off-diagonal quadrants** at each corner `c'`
   (main.tex:1447–1453: `\envindicator_{12}=0` unless both `x<x'∧y<y'` or `x≥x'∧y≥y'`).
   The only way from the lower-left (MPS) region into the upper-right (banded) region is to
   increment `x` and `y` together — a **forced match** at the corner.  So "flanked by match
   states at `c_1` and `c_2`" is guaranteed by construction.
2. **Empirically** (`ts/experiments/diag-oldbox-anchor-force.ts`): enumerating every alignment
   the old `LocalAlignmentEnvelope` admits, the anchors are matched in **100%** of admitted
   alignments across 4 fixtures (incl. m≠x lengths) at **both** K=∞ and K=2.

The redefinition also broke a property the original got right: the original **clamps the
regions outside `[c_1,c_2]` to the guide MPS** (a genuinely *local* realign), whereas
`\minimalrealignenvelope([c_1,c_2])` leaves the pre-`c_1`/post-`c_2` rows **free** (full at
K=∞) — that is the correct semantics for F2.10's scattered whole-branch pins, but **wrong**
for `\localalignmentenvelope`, whose purpose is "realign only the window, hold the rest
fixed."  The free pre/post region is per-frame-variant ⇒ extra membership-guard rejection ⇒
*worse* mixing (observed tau 8→33), the opposite of the amendment's intent.

The original local-envelope DB subtlety was never the anchor forcing; it was that the box's
m-axis *position* (`\alignedpos` of `c_1,c_2` in the re-sampled m-frame) is direction-variant.
That is handled — DB-correctly — by the membership guard (`\secref{forward}`), which scores
out-of-box reverse paths `-\infty`.  The original LaTeX + guard was already correct.

## The change (main.tex:1456–1474 → restore the pre-`80c5bc2` text)

REMOVE the amendment-B block (current 1456–1474, beginning "The `\localalignmentenvelope`
constrains the alignment to a banded central region flanked by forced match states… the
membership guard then performs only its proper minimal role.") and RESTORE the original:

```
The \localalignmentenvelope\ constrains the alignment to the most likely state path except in a banded central region, flanked by match states at $c_1$ and $c_2$
\[
\localalignmentenvelope(\len_x,\len_y,a,K,c_1,c_2) = \localenvelope(V^{(p)},V^{(a)},c_1,c_2)
\]
where
\begin{eqnarray*}
V^{(p)} & = & \statepathenvelope(\mostprobablestatepath(a,\len_x,\len_y)) \\
V^{(a)} & = & \alignmentbandedenvelope(\len_x,\len_y,a,K)
\end{eqnarray*}
```

No other lines change.  `\minimalrealignenvelope` (`\secref{minimalrealignenvelope}`, from
F2.10 commit `1914666`) is untouched — it remains the envelope for the topology-changing
PGA/NNIA realign, which is its correct and only scope.  `\nearendpoint` / the PGA on-path
relay (increment 1) is also untouched (it is correct, and topology-move-only).

## TypeScript / test impact

- **Already done** (TS reverted ahead of approval, commit `08479c7`): `MakeEnvelope`'s
  `envCoords≠null` branch is back to `LocalAlignmentEnvelope`; `smide-wasm` local path back to
  `smide_forward_local_wasm`; `LocalAlignmentEnvelope` un-deprecated; parity-test framing
  restored.  This restores TS/LaTeX consistency *once this revert is approved* (until then
  the LaTeX still carries amendment B and disagrees with the reverted TS).
- New committed DB test for the (correct) old-box local-envelope AlignSubtree to lock in its
  DB-correctness-via-guard (your Option A request).
