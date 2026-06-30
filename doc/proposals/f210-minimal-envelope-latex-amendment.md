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
> A pin row admits **only** the match state at the pinned column (plus the trailing-delete
> $\del$ staircase): because the model admits $\del\to\ins$ transitions, a width-one
> coordinate band alone would not force the match — the $y$-residue could be inserted at
> the pinned column after a delete.  Forbidding $\ins$ at the pin cell makes the diagonal
> $\mat$ entry the only way to consume that $y$-residue, forcing the pinned match.
>
> Note $\minimalrealignenvelope$ is **not** a purely coordinate-based envelope (its pin
> rows restrict the state, not only the $x$-range), so it does not reduce to an
> $(\xbegin,\xend)$ band; the Forward recursion (`\secref{forward}`) must evaluate its
> indicator per cell rather than via the coordinate-band staircase.  Every accelerated
> Forward implementation must therefore use the general per-cell evaluation when pins are
> present (equivalently: a pinned envelope exposes no coordinate bounds, so the
> band-compact / GPU paths fall back to the general recursion); otherwise the tiers would
> disagree on the pinned likelihood.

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

- `ts/envelope.ts`: `minimalRealignBand` (already committed, d46d33c) is the
  `\minimalrealignenvelope` indicator; reconcile naming/signature to the approved spec.
- `ts/history.ts` `MakeEnvelope`: add the pin-list dispatch branch (2b).  `MakePairGuide`:
  emit the persistent pin subset of `α^(mx)` (2c).
- **Cross-tier consistency (load-bearing):** a pinned envelope must route through the
  general per-cell Forward in *every* tier — TS full-matrix (`SmideForwardMatrix`, already
  uses `visits`), TS linear-space (`LinearSpaceBackedForward` — confirm it honours `visits`
  when `coordBounds` is absent), WASM (`makeSmideForward` must NOT send a pinned env to the
  `smide_forward_local_wasm` box kernel or the band-compact `coordBounds` path), WGSL
  (full-envelope only ⇒ already CPU-fallback for any non-full env).  Mechanism: a pinned
  env exposes **no** `coordBounds`, and the dispatchers gate the fast paths on
  `coordBounds`/box presence ⇒ pins suppress the fast path uniformly.  This is the
  "lower-impact, consistent across every DP implementation" design — the no-pin hot path is
  untouched; only a pinned realign pays the general-path cost, and only one implementation
  (the per-cell `visits` recursion) needs to know the pin semantics.
- `ts/mcmc.ts`: thread the pin list from `pruneGraftAlignForward` (the `envcoords=null`
  seam, mcmc.ts:2339) identically into `SplitAndAlign` and `logSplitAndAlignProbDecomposed`
  (and `logAlignNodesProb`'s membership guard), gated by a `useMinimalEnvelope` flag,
  default OFF.
- Gates: `minimal-envelope-pins.test.ts` (already committed — enumerates admitted paths,
  asserts pins forced + interior free + fallbacks) covers the primitive; add
  `_stat_db_minimal_envelope.test.ts` (clone of `_stat_db_finiteK_permove.test.ts`) as the
  flux-DB arbiter, plus a byte-identical-when-off regression.  Default-on only after the
  flux gate passes.
