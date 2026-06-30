# LaTeX amendment proposal — F2.10 minimal realign envelope

**Status: PROPOSED, awaiting approval.**  Per the CLAUDE.md propose-first protocol for
`doc/tex/main.tex`.  This is the spec for the per-row-band minimal realign envelope (the
SPRA/NNIA "realign only the non-persistent span" feature).  No `main.tex` edit will be
staged until approved.

**Process note / mea culpa:** I committed the TS primitive `minimalRealignBand`
(`ts/envelope.ts`, commit d46d33c) — which introduces the *forbid-I-at-pin* envelope
semantics — before proposing it here.  That was a spec change committed ahead of the
proposal; it is **unwired** (no move uses it) and DB-neutral, but the order was wrong.
On approval I will reconcile the TS to the approved spec; if you'd rather, I'll revert
d46d33c and re-land after sign-off.

---

## 1. The two design facts that frame this (both now settled)

**(a) The (m,x) guide is already composed through the near endpoint — finding "#2" was a
non-issue.**  `\makepairguide` (algorithm `\alglabel{makepairguide}`, main.tex:2707)
already builds the pendant guide as

```
α^(mx) ← getpair_mk(msa) ∘ getpair_kx(guideMSA)      [k = near endpoint: l if ℓ_lm<ℓ_mn else n]
```

`getpair_mk(msa)` reads m's **sampled** residues from the post-`SplitBranch` MSA, so it
folds in the coordinate change `SampleMidpoint` introduces; `getpair_kx` is x↔near-endpoint
from the guide.  `α^(mx)` is therefore the direction-consistent x↔m alignment in the
sampled-m frame, and it is built identically in the forward `\splitandalign` and the
reverse `\splitandalignprob` (both call `\makepairguide`).  **The minimal-envelope pins are
just (a deterministic subset of) the match pairs of this existing `α^(mx)`** — no new
coordinate machinery.

**(b) A width-1 band row does NOT force a match in this model.**  The TKF92 joint pair HMM
admits `D→I` (verified), so even pinning the band to `[a,a+1)` at the match row and clamping
the previous row's `end` to `a` leaves the bypass `(a-1,b-1) →D→ (a,b-1) →I→ (a,b)`, which
reaches the pin cell as an **I** state — deleting x-residue `a-1` and inserting y-residue
`b-1` instead of matching them (empirically: 16 admitted alignments on a fully-pinned 4×4
diagonal, 15 un-matching).  Forcing the match requires the pin cell to **admit only the M
state** (forbid I).  That per-cell state restriction is the new envelope semantics this
proposal adds.  (It is within the existing envelope *framework* — `\statepathenvelope`
already restricts states per cell — but is a new constructor.)

**(b′) The pin is a CONNECTIVITY cut, reported through `visits`-as-reachability — not a
per-state occupancy rule.**  The envelope indicator already encodes connectivity, not pure
coordinates: the trailing-delete staircase clause ($x \ge \xend \Rightarrow$ only
$\statetype(k)=\del$) is a reachability statement.  The minimal envelope extends this: a
pinned realign makes the band **disconnected** at the pin, and the fix is to read `visits`
as **"reachable"** and cut the one connection that would un-pin the match.

Concretely, carry the band as $(\xbegin,\xend,\matchpin)$ where $\matchpin$ is a per-row
flag (default empty).  The flag modulates the **existing** trailing-D staircase mechanism:
at a pin row, the previous row's extended-D (the staircase beyond its $\xend$, clamped to
the pin column $a$) does **not** feed an $\ins$ into the pin row.  That cut leaves the pin
row's $\ins$-cell at $x=a$ with no in-envelope incoming connection, so it is **unreachable**
and `visits(a,b,\ins)=0` — as a consequence of reachability, not because the envelope
"forbids the $\ins$ state".  The only reachable entry to $(a,b)$ is the diagonal $\mat$ from
$(a-1,b-1)$, forcing the pinned match.

This is what makes it DB-safe.  The reverse-density membership guard
(`\algoref{alignnodesprob}` / `logAlignNodesProb`, mcmc.ts:682-690) rejects a candidate path
iff it passes through a cell with `visits=0`.  With `visits`=reachability, an un-pinning
reverse path (insertion at the pin) passes through the unreachable $\ins$-cell ⇒ guard
returns $-\infty$ ⇒ its density is 0, matching the forward sampler (which can never produce
it).  Support is symmetric; detailed balance holds.  (Had we instead suppressed the
$\del\to\ins$ only inside the Forward recurrence while leaving the band admitting $\ins$ at
$x=a$, the guard would NOT reject the un-pinning path and would score it a finite bare
density — $\del\to\ins$ is a finite transition — breaking DB.  Routing the cut through
`visits`-as-reachability avoids that.)

The flag rides the existing fast-path seam (the analytic-delete staircase / `\coordbounds`),
so the band-compact and GPU Forwards stay fast — they read $\matchpin$ and skip the
extended-D→$\ins$ feed at flagged rows.  The per-row cost is paid only at flagged rows;
$\matchpin$ empty ⇒ bit-identical to today.  Both the general `visits` path and the
band-compact path derive the cut from the SAME flag, so they agree by construction (no
four-kernel drift), and the envelope never reasons about HMM-state semantics beyond the
reachability it already encodes.

---

## 2. Passage(s) proposed for change

### 2a. NEW subsubsection after "Local envelope" (after main.tex:1462)

Quoting the end of the existing "Local envelope" subsubsection it follows:

> ```
> \localalignmentenvelope(\len_x,\len_y,a,K,c_1,c_2) = \localenvelope(V^{(p)},V^{(a)},c_1,c_2)
> ```
> where
> ```
> V^{(p)} = \statepathenvelope(\mostprobablestatepath(a,\len_x,\len_y))
> V^{(a)} = \alignmentbandedenvelope(\len_x,\len_y,a,K)
> ```

**Proposed new text (full):**

> `\subsubsection{Minimal realign envelope}`
> `\seclabel{minimalrealignenvelope}`
>
> The minimal realign envelope generalises `\alignmentbandedenvelope` to a set of
> **pinned match cells** that are forced to remain matched, with banded freedom between
> them — used by `\prunegraftalign` / NNIA to realign only the span whose homology the
> topology move actually disturbs, while holding the cross-topology-persistent matches
> fixed.
>
> Let $a \in \allpairwise(\len_x,\len_y)$ and let
> $P = [(p^x_1,p^y_1),\ldots,(p^x_r,p^y_r)] \subseteq a$ be an ordered list of pinned
> match coordinates, strictly increasing in both axes.  Let $f(y)$ be the piecewise
> linear curve through $P \cup \{(\len_x,\len_y)\}$ (as in `\alignmentbandedenvelope`,
> `\secref{alignband}`, but interpolating the pins rather than all of $a$), and let
> $R = \{ p^y_i + 1 \}$ be the **pin rows** with pinned column $\pi(p^y_i+1) = p^x_i+1$.
> Then
> \[
> \minimalrealignenvelope(\len_x,\len_y,a,K,P)(x,y,k) =
> \begin{cases}
>   \delta(x=\pi(y))\,\delta(\statetype(k)=\mat) \;+\; \delta(x>\pi(y))\,\delta(x\le\len_x)\,\delta(\statetype(k)=\del)
>     & y \in R \\[4pt]
>   \delta(\xbegin(y)\le x<\xend(y)) \;+\; \delta(x\ge\xend(y))\,\delta(x\le\len_x)\,\delta(\statetype(k)=\del)
>     & y \notin R
> \end{cases}
> \]
> where $\xbegin,\xend$ are the $K$-band of $f$ (`\algoref{alignband}`, lines computing
> $i,j$), with the connectivity fixes $\xbegin(0)=0$ and, if $\len_y \notin R$,
> $\xend(\len_y)=\len_x+1$.  When $P=[]$ this reduces exactly to
> $\alignmentbandedenvelope(\len_x,\len_y,a,K)$ (and to $\fullenvelope$ when additionally
> $K=\infty$).
>
> The indicator above is the **reachability** function for a band made disconnected at the
> pins.  At a pin row $y \in R$ the only reachable entry is the diagonal $\mat$ at the pinned
> column $\pi(y)$: the $\ins$-cell there is unreachable because the previous row's extended-D
> staircase (its only in-band incoming, the model admitting $\del\to\ins$) is cut at the pin
> (§1b′), and the $\del$-entry from the left is outside the width-one band.  So the pinned
> $y$-residue can only be consumed by matching it.  (A width-one coordinate band alone would
> NOT force the match, since $\del\to\ins$ would let the $y$-residue be inserted at the
> pinned column after a delete.)
>
> $\minimalrealignenvelope$ is represented as the coordinate band $(\xbegin,\xend)$ augmented
> with the per-row flag $\matchpin$ (the pin rows $R$).  The flag modulates the existing
> trailing-D staircase mechanism — at a flagged row the extended-D→$\ins$ feed from the
> previous row is cut — and that single cut is what both the `visits` reachability indicator
> and the band-compact recurrence read.  With $R=\emptyset$ the envelope is exactly
> $\alignmentbandedenvelope$ (or $\fullenvelope$), bit-identical to the unpinned path; the
> extra work is confined to flagged rows.  Because every Forward tier (general per-cell,
> band-compact, GPU) derives the cut from the same $\matchpin$, they agree on the pinned
> likelihood by construction.

### 2b. `\makeenvelope` (`\alglabel{makeenvelope}`, main.tex:2722) — add the pin path

Quoting the current dispatch (main.tex:2726-2734):

> ```
> \If{$\envcoords$ is nonempty}
>   $c_1, c_2 \gets \envcoords$
>   $V \gets \localalignmentenvelope(\len_x,\len_y,a,K,c_1,c_2)$
> \ElsIf{$K \neq \infty$}
>   $V \gets \alignmentbandedenvelope(\len_x,\len_y,a,K)$
> \Else
>   $V \gets \fullenvelope(\len_x,\len_y)$
> ```

**Proposed:** add a leading branch and a pin-list argument $P$ to the signature:

> ```
> \If{$P$ is nonempty}
>   $V \gets \minimalrealignenvelope(\len_x,\len_y,a,K,P)$
> \ElsIf{$\envcoords$ is nonempty}
>   ... (unchanged) ...
> ```

### 2c. `\makepairguide` (`\alglabel{makepairguide}`, main.tex:2692) — emit the pin list

`\makepairguide` already returns $\alpha^{(mx)}$.  **Proposed:** it additionally returns
the pin list $P$ = the cross-topology-persistent subset of the matches of $\alpha^{(mx)}$
(those whose homology the regraft preserves), as ($m$-position,$x$-position) pairs.  $P$ is
a deterministic function of the invariant move structure $\{i,j,k,l,n,x\}$ and the guide,
so it is identical in the forward construction and the reverse density.

---

## 3. Why (necessity)

- Without `\minimalrealignenvelope`, a topology move that disturbs only a local region of
  the pendant alignment must nonetheless resample the *entire* pendant alignment (or fall
  back to the carried non-realigning move).  The minimal envelope lets the realign be
  confined to the disturbed span while the persistent matches are held — the alignment
  analogue of a local topology move, and the mixing win F2.10 targets.
- The forbid-$\ins$-at-pin semantics is forced by the model's $\del\to\ins$ transition
  (§1b); a coordinate band cannot express it, so it is genuinely new spec, not an
  implementation detail.
- **Detailed balance.**  $\minimalrealignenvelope$ is a deterministic function of
  $\alpha^{(mx)}$ (built identically forward/reverse by `\makepairguide`, §1a) and the
  deterministic pin-selection rule, so the forward proposal and the reverse density use the
  byte-identical envelope.  Under the augmented-MH matched-reverse construction it therefore
  carries no extra Hastings factor — exactly as `\localalignmentenvelope` does today.  It
  must default OFF until the flux-DB gate (§4) is green.

---

## 4. TypeScript / test / downstream impact

- `ts/envelope.ts`: `minimalRealignBand` (already committed, d46d33c) gives the right
  reachability at pin rows (its `visits` returns false for I there ⇒ DB-safe) but via an
  opaque `visits` with no `coordBounds`, dropping the fast path for the whole matrix.
  **Rework to `(xbegin, xend, matchPin)`:** add `matchPin` (the pin-row set + pinned column)
  to `AlignmentEnvelope.coordBounds`; `visits` reports reachability (the staircase clause it
  already has, plus "I unreachable at a matchPin row"), and the band-compact recurrence reads
  the same `matchPin` to skip the extended-D→I feed at those rows.
- `ts/history.ts` `MakeEnvelope`: add the pin-list dispatch branch (2b).  `MakePairGuide`:
  emit the persistent pin subset of `α^(mx)` (2c).
- **Cross-tier consistency (load-bearing):** every Forward tier reads the SAME
  `(xbegin, xend, matchPin)` and applies the one cut (extended-D→I suppressed at flagged
  rows) — TS full-matrix (`SmideForwardMatrix`, via `visits`-reachability), TS linear-space
  (`LinearSpaceBackedForward`), WASM band-compact (`smide_forward_*`), WGSL.  The flag is
  empty for every connected band ⇒ the no-pin hot path is bit-identical and only a pinned
  realign pays, only at flagged rows.  The cut is a connectivity modulation of the existing
  staircase mechanism, derived once per tier from the shared flag — not a new per-state
  occupancy check duplicated across four kernels.
- `ts/mcmc.ts`: thread the pin list from `pruneGraftAlignForward` (the `envcoords=null`
  seam, mcmc.ts:2339) identically into `SplitAndAlign` and `logSplitAndAlignProbDecomposed`
  (and `logAlignNodesProb`'s membership guard), gated by a `useMinimalEnvelope` flag,
  default OFF.
- Gates: `minimal-envelope-pins.test.ts` (already committed — enumerates admitted paths,
  asserts pins forced + interior free + fallbacks) covers the primitive; add
  `_stat_db_minimal_envelope.test.ts` (clone of `_stat_db_finiteK_permove.test.ts`) as the
  flux-DB arbiter, plus a byte-identical-when-off regression.  Default-on only after the
  flux gate passes.
