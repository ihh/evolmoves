# Proposal: reachability-pruning of the coordinate-based envelope

**Status:** awaiting review (LaTeX change — not yet applied)
**Author:** Lambda agent, 2026-06-06
**Scope:** `doc/tex/main.tex` §"Alignment envelopes / Coordinate-based"
(the $\envindicator$ definition); downstream `ts/envelope.ts`,
`ts/history.ts` (`MakeEnvelope`), all Forward tiers (TS/WASM/WGSL/Rust),
and the envelope parity tests.

---

## 1. The passages proposed for change

`doc/tex/main.tex`, §"Coordinate-based" (lines ~1285–1305).  The
coordinate-based envelope indicator currently is:

```latex
The indicator function depends only on these functions;
the only dependence on $k$ is to add extra $\del$-states
to help keep the envelope connected
\[
\envindicator_{\left[\xbegin, \xend\right]}(x,y,k) =
\left\{ \begin{array}{ll}
1 & \mbox{if $0 \leq y \leq \len_y$ and $\xbegin(y) \leq x < \xend(y)$} \\
1 & \mbox{if $\statetype(k)=\del$ and $\xend(y) \leq x$} \\
0 & \mbox{otherwise}
\end{array} \right.
\]
```

with the accompanying note:

```latex
It is possible to keep adding paths into the definition of this envelope
to ease the burden of keeping it connected,
but this comes at a cost of making the optimized Forward algorithm implementation increasingly elaborate.
The $\del$ states head off what would otherwise be
the major deficiency of the $K$-banded alignment envelopes of \secref{alignband}:
deletions larger than $K$ in the guide alignment would leave no way to connect them
without increasing the band size $K$.)
```

The second indicator clause (the $\del$-state extension, `$\statetype(k)=\del$
and $\xend(y) \leq x$`) is the source of a large, mostly-dead region of the DP
matrix.

---

## 2. Why the change is needed (the problem, with diagnostics)

The $\del$-extension admits a $\del$-state at **every** $(x,y)$ with
$x \geq \xend(y)$ — the entire lower-right "trailing-delete staircase"
below the band, for *all* descendant rows $y$, not just $y=\len_y$.

It is there for **connectivity** (bridging guide deletions $> K$), and that
purpose is real.  But it is far more inclusive than connectivity requires: the
vast majority of the staircase cells it admits are **backward-unreachable** —
no valid state path runs from them to the absorbing end cell
$(\len_x,\len_y)$ within the envelope — so they contribute **exactly zero** to
the Forward likelihood, yet every Forward tier computes them.

Empirical cell counts for a near-diagonal banded guide (DNA, $A=4$), from
`ts/__tests__/_envelope_reachability_pruning.test.ts`:

| $\len_x \times \len_y$ | $K$ | visited cells | end-reachable | **prunable (dead)** |
|---|---|---|---|---|
| $40\times38$ | 4 | 1311 | 608 (46%) | **54%** |
| $50\times50$ | 10 | 2628 | 1638 (62%) | **38%** |
| $80\times72$ | 12 | 5538 | 2840 (51%) | **49%** |
| $150\times150$ | 20 | 19053 | 9323 (49%) | **51%** |
| $300\times300$ | 20 | 60828 | 18923 (31%) | **69%** |

So at protein scale (~$300^2$) roughly **two-thirds** of the cells the
banded envelope computes are dead-ends.  This inflates:

- **TS / WASM Forward** (arithmetic-bound, cell-by-cell): ~2–3× wasted work.
- **WGSL envMask build + readback** (per-cell host work + transfer).
- **the WGSL row-scan** (when combined with a band-compact layout that iterates
  only live cells).

The spec itself flags this tension (lines 1299–1301: "this comes at a cost of
making the optimized Forward algorithm implementation increasingly elaborate").
Reachability-pruning resolves it without weakening connectivity: the cells that
the $\del$-extension adds *for* connectivity (the ones that actually bridge a
large guide deletion to a later band segment) are end-reachable and are kept;
only the provably-dead ones are dropped.

---

## 3. Value-preservation (proof)

Let $V$ be the envelope (set of admitted $(x,y,k)$ cells) and let the SMIDE
transition topology give, from a cell at coordinate $(x,y)$, the successor
emitting cells $\mat:(x{+}1,y{+}1)$, $\ins:(x,y{+}1)$, $\del:(x{+}1,y)$, plus
the end transition at $(\len_x,\len_y)$.

Define a cell **end-reachable** iff there is a sequence of such transitions from
it to $(\len_x,\len_y,\fin)$ with every intermediate cell in $V$.  Let
$V^\ast \subseteq V$ be the end-reachable cells.

**Claim.** The Forward likelihood
$\forwardlikelihood = \sum_{\statepath:\, \sta\to\fin,\ \statepath\subseteq V}
\pathprob(\statepath)$
is identical over $V$ and over $V^\ast$, and the stochastic-traceback path
distribution is identical.

**Proof.** Every *complete* path $\statepath$ (from $\sta$ at $(0,0)$ to $\fin$
at $(\len_x,\len_y)$) ends at $(\len_x,\len_y)$; hence every cell on
$\statepath$ is end-reachable, i.e. $\statepath \subseteq V^\ast$.  Therefore
restricting $V\to V^\ast$ removes no complete path, so $\forwardlikelihood$ is
unchanged.  The dropped cells $V\setminus V^\ast$ lie on no complete path, so
they contribute to no term of the sum.  Stochastic traceback samples a complete
path backward from $\fin$, visiting only cells on that path — all in $V^\ast$ —
so the path distribution is identical. $\qed$

Using the *topological* successor set (a superset of the nonzero-probability
transitions) means a cell is pruned only if it has **no** topological path to
the end, so it provably contributes 0; the prune never removes a contributing
cell.

**Consequence for the sampler.** The proposal density $\proposal$ (a Forward
likelihood) and the sampled alignment distribution are both unchanged, so the
move kernels and their Hastings ratios are **bit-unaffected** — this is an
implementation-level optimization of the *same* spec'd quantity, not a change to
the target or proposal distribution.

**Empirical check.** `_envelope_reachability_pruning.test.ts` computes
`SmideForwardMatrix(...).getLogForward()` over $V$ and over $V^\ast$ for 8
cases (DNA, $\len \in [30,300]$, $K\in[4,20]$) and asserts equality to
$<10^{-9}$.  All pass (e.g. $300^2$: both $=-961.716981$).

---

## 4. Proposed amendment (new text)

Two equivalent framings; I recommend (A) as it leaves the existing
$\envindicator$ formula and the connectivity discussion intact and adds the
prune as a defined, optional, value-preserving refinement.

### (A) Add a reachability-prune operation (recommended)

Insert, after the $\envset$ paragraph (line ~1318), a new short subsubsection:

```latex
\subsubsection{Reachability pruning}
\seclabel{envreach}

The $\del$-extension of $\envindicator$ (added for connectivity) admits cells
from which the end cell $(\len_x,\len_y)$ cannot be reached by any state path
staying within the envelope.  Such cells lie on no complete $\sta\to\fin$ path,
so they contribute nothing to $\forwardlikelihood$ and are never visited by
stochastic traceback.  An implementation MAY replace any envelope $V$ by its
{\em end-reachable subenvelope} $V^\ast$ without changing $\forwardlikelihood$
or the traceback distribution:
\[
V^\ast = \left\{ (x,y,k) \in V :
(x,y,k) \rightsquigarrow_V (\len_x,\len_y,\fin) \right\}
\]
where $u \rightsquigarrow_V v$ denotes the existence of a sequence of pair-HMM
state transitions from $u$ to $v$ with every cell in $V$.  $V^\ast$ is computed
by a single reverse pass over $V$ (postorder in $(x,y)$).  Pruning preserves the
connectivity guarantees of \secref{alignband} (any connecting path is, by
definition, end-reachable and is retained).
```

and amend the cost note (lines 1299–1301) to point at it, e.g. append:

```latex
(\secref{envreach} removes the dead cells this inclusiveness creates, so the
connectivity margin costs nothing in the optimized Forward.)
```

### (B) Fold reachability into the indicator (alternative)

Add the end-reachability predicate as a third conjunct on the $\del$-extension
clause of $\envindicator$ (line 1292):

```latex
1 & \mbox{if $\statetype(k)=\del$, $\xend(y) \leq x$, and $(x,y,k)\rightsquigarrow(\len_x,\len_y,\fin)$} \\
```

This is exact but makes $\envindicator$ self-referential (it now depends on the
whole envelope, not just $\xbegin,\xend$), which is why I prefer (A).

---

## 5. Code / test / doc updated to match

If (A) is approved:

- `ts/envelope.ts`: add `reachablePrune(env, Lx, Ly, stateType): AlignmentEnvelope`
  (reverse pass) and expose it; OR add an optional flag to `MakeEnvelope`.
- `ts/history.ts` `MakeEnvelope` (`\makeenvelope`): apply the prune (gated by a
  default-on flag) so all tiers inherit it.
- Forward tiers consume the pruned envelope unchanged (TS `SmideForwardMatrix`,
  WASM, WGSL dispatcher `envMask`, Rust). The WGSL dispatcher's `envMask` build
  becomes the pruned indicator; a band-compact layout (future) can then iterate
  only live cells for the GPU exec/readback win.
- Tests: promote `ts/__tests__/_envelope_reachability_pruning.test.ts` to a
  non-underscore regression test (value-preservation guard); confirm
  `run-smide-envelope-parity` / `run-smide-scalar-parity` still pass over the
  pruned envelope (they compare GPU vs TS over the *same* `MakeEnvelope`, so
  both sides prune identically).
- `CLAUDE.md` "DP shapes" / envelope cross-ref: note the prune.

**Caveat (resumability):** changing `MakeEnvelope` changes the cells computed
(not the values), but proposals are seed-driven; a chain resumed from a
records.jsonl produced *before* the change would diverge. So land this only
between campaign runs, not mid-run (the V2 run in flight is unaffected — it
neither resumes across this change nor depends on the cell set, only on Forward
values, which are identical).

---

## 6. Open questions for the reviewer

1. Approve framing (A) (prune as a defined optional refinement) vs (B)
   (indicator conjunct)?
2. Should the prune be default-on in `MakeEnvelope`, or opt-in per call site
   (e.g. on only for the optimized Forward, off for any code that inspects the
   raw $\del$-extension)?  I am not aware of a consumer that needs the dead
   cells, but you know the full call graph.
3. Any envelope consumer beyond Forward + traceback that depends on the cell
   *set* (not the Forward value)? If so, pruning must be scoped to exclude it.
