# LaTeX amendment proposal — F2.10 minimal realign envelope

**Status: APPROVED + MECHANISM LANDED (2026-06-30); live WIRING BLOCKED on a known DB
root cause (below).**  The spec (`\secref{minimalrealignenvelope}`, `\reach`) and the TS
mechanism (`minimalRealignBand` as a `(start,end,reach)` `CoordEnvelope`; `coordBounds.xreach`;
`CoordEnvelope`/`SmideForwardBandCompact` staircase capped at `reach`) are committed
(`1914666`) and DB-neutral while unwired.  `minimal-envelope-pins.test.ts` passes.

**Wiring blocker (do NOT default-on without resolving):** threading the pins into the live
SPRA/NNIA realign inherits the OPEN `local-envelope-alignsubtree-db-broken` root cause.  The
forward realign (`SplitAndAlign`→`AlignNodes(m,x,h_m,…)`) scores against m's *sampled
split-node* residue frame (`SampleMidpoint` re-samples m's length/attribution), while the
reverse density (`logSplitAndAlignProbDecomposed`→`logAlignNodesProb(m,x,history,…)`, m=j)
scores against m=j's *original* frame.  So any pin keyed to an m-axis coordinate (and the
envelope's `Lx`=m-length, hence its boundaries) differs forward vs reverse → asymmetric
support → DB breaks, the same ~30× over-visit class.  x's frame IS invariant (x untouched),
but the m-axis is not.  A DB-correct wiring therefore needs the pin set expressed so it is
identical in both frames — the spec-level fix the `local-envelope-alignsubtree-db-broken`
memory flags ("propose to Ian LaTeX-first").  The `_stat_db_minimal_envelope` flux gate is
the arbiter once a frame-invariant pin derivation exists; until then the move stays
unwired/default-OFF.  The mechanism is ready to consume that derivation.

---

(Original proposal text — approved — follows.)

**Per the CLAUDE.md propose-first protocol for `doc/tex/main.tex`.**  This is the spec for
the per-row-band minimal realign envelope (the SPRA/NNIA "realign only the non-persistent
span" feature).

**Process note / mea culpa:** I committed the TS primitive `minimalRealignBand`
(`ts/envelope.ts`, commit d46d33c) — which introduced *forbid-I-at-pin* envelope semantics
(an opaque `visits`) — before proposing it here.  That was a spec change committed ahead of
the proposal; it is **unwired** (no move uses it) and DB-neutral, but the order was wrong,
and the design has since improved: the approved direction (§1b′) replaces the per-state
forbid-I with the coordinate `\reach` (the pin falls out of reachability, no HMM-state
logic).  On approval I will rework `minimalRealignBand` to the `(start,end,reach)` form;
if you'd rather, I'll revert d46d33c and re-land clean after sign-off.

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
diagonal, 15 un-matching).  Forcing the match therefore needs more than a width-one band —
the pin cell's I-route must not exist.  §1b′ achieves this WITHOUT a per-state rule, by
bounding the previous row's staircase (`\reach`) so the I-source is unreachable.  (An
earlier draft forbade the I state at the pin cell directly; the `\reach` form below
supersedes it — same outcome, but purely coordinate/connectivity.)

**(b′) The pin is a CONNECTIVITY cut, reported through `visits`-as-reachability — a THIRD
band coordinate, NOT a per-HMM-state rule.**  The envelope indicator already encodes
connectivity, not pure coordinates: the trailing-delete staircase clause
($x \ge \xend \Rightarrow$ only $\statetype(k)=\del$) is a reachability statement.  A pinned
realign makes the band **disconnected**; the fix is to read `visits` as **"reachable"** and
bound the staircase so the connection that would un-pin the match doesn't exist.

The band coordinates per row go from $(\start,\xend)$ to $(\start,\xend,\reach)$, with
$\start \le \xend \le \reach \le \len_x+1$:
- $\xend$ — one past the last **stored** column (unchanged meaning — exactly today's
  $\xend$);
- $\reach$ — one past the last column the trailing-$\del$ staircase extends to (its *reach*,
  i.e. the last column from which a $\del$ may feed the next row).  Default $\reach=\len_x+1$
  reproduces today's behaviour (staircase to the end) exactly, so existing envelopes are
  byte-identical and need no migration.

The reachability indicator is then, per row:
\[
\statepathenvelope\text{-style } V(x,y,k) =
\begin{cases}
1 & \start(y) \le x < \xend(y) \quad\text{(stored band, any state)}\\
\delta(\statetype(k)=\del) & \xend(y) \le x < \reach(y) \quad\text{(staircase, D only)}\\
0 & \text{otherwise}
\end{cases}
\]

This subsumes every case: **full envelope** $\xend=\reach=\len_x+1$ (store all, no
staircase); **connected band (today)** $\reach=\len_x+1$; **disconnected bridge** $\reach=$
next segment start (the D-run bridges the gap and stops); **pin** — see below.  A Boolean
"no staircase here" would instead remove *every* staircase feed into a row, severing on a
gappy guide the legitimate D-run **bridge** to the next segment; $\reach$ caps the staircase
per row to exactly what is needed.

**Pin forcing falls out of reachability, with no per-state logic.**  A pin at $(a,b)$
(DP-cell coordinates) sets the pin row to a width-one band $\start(b)=a, \xend(b)=a+1$, and
on the **feeding** row sets $\xend(b{-}1)=\reach(b{-}1)=a$ (stores up to $a-1$, staircase
capped at $a$).  Then $(a,b{-}1)$ is `visits`$=0$ for every state, so the pin's $\ins$-cell
at $(a,b)$ — whose only non-diagonal incoming is the $\ins$ from $(a,b{-}1)$ — is
**unreachable**, and the only reachable entry to $(a,b)$ is the diagonal $\mat$ from
$(a-1,b{-}1)$ (still stored, since $\xend(b{-}1)=a$).  Every non-pin entry to row $b$ is
excluded by the width-one band (off-column $\mat$) or unreachable (the $\ins$ from the cut
$(a,b{-}1)$), so the match is forced.  Every legitimate route ($b{-}1$'s M into the pin, its
own end-deletions handled at its $\reach$, every other row's staircase at $\reach=\len_x+1$)
is untouched.

This is what makes it DB-safe.  The reverse-density membership guard
(`\algoref{alignnodesprob}` / `logAlignNodesProb`, mcmc.ts:682-690) rejects a candidate path
iff it steps through a cell with `visits=0`.  An un-pinning reverse path (insertion at the
pin) steps through the unreachable $(a,b{-}1)$ ⇒ guard returns $-\infty$ ⇒ density 0,
matching the forward sampler (which can never produce it).  Support is symmetric; detailed
balance holds.

**Storage invariant** (efficiency, not correctness): $\xend(j) \le \reach(j{-}1)+1$ — a band
cell draws incoming only from row $j{-}1$'s reachable columns (out to $\reach(j{-}1)$), so
storing past $\reach(j{-}1)+1$ is redundant (those cells are row $j$'s own staircase).
Harmless to exceed, just wasteful.  **Boundary:** the last row keeps $\reach(\len_y)=\len_x+1$
so trailing end-deletions reach the corner $(\len_x,\len_y)$.

$\reach$ rides the existing fast-path seam (`\coordbounds`): a band-compact Forward reads it
in one clause (cap the staircase at $\reach$ instead of $\len_x$).  Both the general `visits`
path and any band-compact path derive the staircase from the SAME triple, so they agree by
construction, and the envelope never reasons about HMM-state semantics beyond the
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
> An envelope is given by three per-row coordinates $(\start(y),\xend(y),\reach(y))$ with
> $\start(y)\le\xend(y)\le\reach(y)\le\len_x+1$, and its **reachability** indicator is
> \[
> V(x,y,k) =
> \begin{cases}
>   1 & \start(y) \le x < \xend(y) \quad\text{(stored band, any state)}\\
>   \delta(\statetype(k)=\del) & \xend(y) \le x < \reach(y) \quad\text{(staircase, $\del$ only)}\\
>   0 & \text{otherwise.}
> \end{cases}
> \]
> The pair $(\start,\xend)$ with $\reach\equiv\len_x+1$ recovers `\fullenvelope` /
> `\alignmentbandedenvelope` / `\envelopefor` exactly (the existing staircase clause is
> $\reach=\len_x+1$), so this is a strict generalisation.
>
> Given a guide $a \in \allpairwise(\len_x,\len_y)$, band width $K$, and an ordered pin list
> $P = [(p^x_1,p^y_1),\ldots,(p^x_r,p^y_r)] \subseteq a$ (strictly increasing in both axes),
> $\minimalrealignenvelope(\len_x,\len_y,a,K,P)$ sets, for each pin at DP cell
> $(a_i,b_i)=(p^x_i+1,p^y_i+1)$: the **pin row** to the width-one band
> $\start(b_i)=a_i,\ \xend(b_i)=a_i+1$, and the **feeding row** to
> $\xend(b_i-1)=\reach(b_i-1)=a_i$ (stores to $a_i-1$, staircase capped at $a_i$).  Free rows
> between pins take the $K$-band of the pin-interpolation curve (as `\alignmentbandedenvelope`,
> `\secref{alignband}`) with $\reach=\len_x+1$.  Connectivity boundaries: $\start(0)=0$ and
> $\reach(\len_y)=\len_x+1$.  $P=[]$ reduces exactly to
> $\alignmentbandedenvelope(\len_x,\len_y,a,K)$ (and $\fullenvelope$ when $K=\infty$).
>
> Pin forcing then follows from reachability with no per-state rule (§1b′): the feeding row's
> $\reach(b_i-1)=a_i$ makes $(a_i,b_i-1)$ unreachable for every state, so the pin's $\ins$-cell
> (whose only non-diagonal source is $(a_i,b_i-1)$) is unreachable, and the only entry to
> $(a_i,b_i)$ is the diagonal $\mat$ from the still-stored $(a_i-1,b_i-1)$.  The storage
> invariant $\xend(j)\le\reach(j-1)+1$ holds for efficiency.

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
- The $\reach$ coordinate is genuinely new spec, not an implementation detail: the model's
  $\del\to\ins$ transition (§1b) means a plain $(\start,\xend)$ band cannot force a pinned
  match, and $\reach$ (bounding the staircase so the un-pinning I-source is unreachable) is
  what makes a *disconnected* band well-defined.  It defaults to $\len_x+1$ (today), so it is
  additive — existing envelopes are byte-identical.
- **Detailed balance.**  $\minimalrealignenvelope$ is a deterministic function of
  $\alpha^{(mx)}$ (built identically forward/reverse by `\makepairguide`, §1a) and the
  deterministic pin-selection rule, so the forward proposal and the reverse density use the
  byte-identical envelope.  Under the augmented-MH matched-reverse construction it therefore
  carries no extra Hastings factor — exactly as `\localalignmentenvelope` does today.  It
  must default OFF until the flux-DB gate (§4) is green.

---

## 4. TypeScript / test / downstream impact

- `ts/envelope.ts`: extend `AlignmentEnvelope.coordBounds` from `{xbegin, xend}` to
  `{xbegin, xend, xreach}` (`xreach` default `Lx+1` ⇒ byte-identical).  `CoordEnvelope.visits`
  D-staircase clause becomes `xend ≤ x < xreach ⇒ D` (was `x ≥ xend`); that one clause is the
  whole reachability change.  **Rework `minimalRealignBand` (committed d46d33c) to set the
  per-row `(start, end, reach)` per §2a** and DROP its per-state forbid-I `visits` (the
  `reach` cap subsumes it — pins fall out of reachability), restoring the `coordBounds`
  fast-path eligibility.
- `ts/history.ts` `MakeEnvelope`: add the pin-list dispatch branch (2b).  `MakePairGuide`:
  emit the persistent pin subset of `α^(mx)` (2c).
- **Tier routing (load-bearing):** the live TS path is `SmideForwardMatrix` (full matrix via
  `visits`); the `xend ≤ x < xreach ⇒ D` clause makes it DB-correct for pins with no other
  change.  The WASM/WGSL banded kernels (`smide_forward_banded_wasm`, smide-wasm.ts:566)
  *synthesize a connected band from `(guide, K)` internally* and cannot express a disconnected
  pinned band — independent of representation — so v1 ROUTES pinned realigns to
  `SmideForwardMatrix` (the band is small ⇒ cheap); a WASM/WGSL explicit-per-row-`(start,end,
  reach)` kernel is a deferred perf follow-on, as is reviving the dormant
  `SmideForwardBandCompact` (smide.ts:817, `internalF` caps the staircase at `xreach` in one
  line).  The no-pin hot path (connected bands, `xreach=Lx+1`) is byte-identical and routes
  to WASM exactly as today.
- `ts/mcmc.ts`: thread the pin list from `pruneGraftAlignForward` (the `envcoords=null`
  seam, mcmc.ts:2339) identically into `SplitAndAlign` and `logSplitAndAlignProbDecomposed`
  (and `logAlignNodesProb`'s membership guard), gated by a `useMinimalEnvelope` flag,
  default OFF.
- Gates: `minimal-envelope-pins.test.ts` (already committed — enumerates admitted paths,
  asserts pins forced + interior free + fallbacks) covers the primitive; add
  `_stat_db_minimal_envelope.test.ts` (clone of `_stat_db_finiteK_permove.test.ts`) as the
  flux-DB arbiter, plus a byte-identical-when-off regression.  Default-on only after the
  flux gate passes.
