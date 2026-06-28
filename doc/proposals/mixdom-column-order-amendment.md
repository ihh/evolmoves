# Proposed `main.tex` amendment: MixDom canonical column order

**Status:** proposed 2026-06-28, awaiting Ian's approval. Per CLAUDE.md, `doc/tex/main.tex` is
not edited without explicit per-change permission.

## 1. Why

The MixDom block Forward (`\secref{mixdom}`) is **column-order sensitive**: the per-branch
last-touched carry `\eqref{eq:mixdom-tkfinc}` and the intra-block fragment scan
`\eqref{eq:mixdom-intra}` read columns left-to-right, so `Pr(M|T)` depends on the order the columns
$j=1..L$ are presented in. The spec currently uses the column index $j$ throughout but **never defines
what fixes that order** — it implicitly leans on `\buildmsa`'s default linearisation. That is
under-specified and, for the joint $(H,\psi)$ sampler (P2), wrong in one respect:

- **Cross-branch** order (which of two concurrent insertions on different branches comes first) — the
  generative MixDom process orders by *creation order* = preorder branch index. EvolMoves' `\buildmsa`
  already produces this order for a fixed-topology history (verified empirically on 2-/4-leaf
  fixtures), but only incidentally.
- **Within-branch** order (the I/D interleaving inside one gap) — `\buildmsa` derives each branch's
  path from `MostProbableStatePath`, which hardcodes all-insertions-before-all-deletions and **ignores
  the indel-ordering auxiliary $\psi$**. The Forward's per-branch carry is sensitive to this (I→D ≠
  D→I), so to sample over orderings the column order must follow $\psi$, not the fixed convention.

So the canonical column order needs to be *stated* (it determines the target value), and it must be
the **creation order**: cross-branch by tree preorder, within-branch by $\psi$. This matches the JAX
generative reference (`tree_mixdom.py` / `mixdom_gillespie.py`: each inserted residue gets a monotone
lineage id minted in preorder-branch then within-branch chronological order; the MSA is the columns in
ascending lineage id). The reconstruction Forward itself imposes no order — it scores whatever order it
is handed — so the order convention is the substantive spec element.

The current `f64` parity golds were generated from a **hand-typed** fixture MSA whose concurrent
cross-branch columns happen to be in an arbitrary order (not creation order); `mixdom.test.ts`
re-sorts `\buildmsa`'s columns back to that order to match. After this amendment the canonical order is
defined and (a) the indel-ordering plugin will provide its own column ordering under it, (b) the golds
will be regenerated/cross-checked against the generator's creation order.

## 2. Change A — new subsection defining the canonical column order

**Insert** a new subsection in `main.tex` immediately after the "Presence profile (read, not
reconstructed)" subsection (after line 6715, before `\subsection{Per-branch TKF state and transition
(last-touched carry)}`).

### New text (in full)

```latex
\subsection{Canonical column order (creation order)}
\seclabel{mixdom-colorder}

The block Forward of this appendix is \emph{column-order sensitive}: the per-branch last-touched carry
\eqref{eq:mixdom-tkfinc} and the intra-block scan \eqref{eq:mixdom-intra} read the columns left to
right, so the likelihood depends on the order in which the columns $j=1,\dots,L$ are presented.  We fix
that order to the order in which the residues are \emph{created}.

Each column has a unique \emph{creating branch}.  If the root \rootnode\ is present at the column, its
creating branch is the virtual root edge $r=0$.  Otherwise it is the edge $u\to w$ into the shallowest
node $w$ present at the column (its parent $u$ absent): the insertion $\tau_{u\to w}=\ins$ that
introduced the lineage.  A match $\mat$ or deletion $\del$ at a deeper branch continues or removes an
existing lineage and does not create a column, so every column has exactly one creating branch.

Order the columns by the lexicographic key
\begin{equation}
  \mathrm{key}(j) = \bigl(\,\mathrm{pre}(r_j),\ \mathrm{pos}(j)\,\bigr),
  \label{eq:mixdom-colkey}
\end{equation}
where $r_j$ is the creating branch of column $j$; $\mathrm{pre}(r)$ is the index of $r$ in a preorder
traversal of \tree\ from \rootnode\ (the virtual root edge $r=0$ first, then each node's child edges in
\emph{canonical child order}, recursing); and $\mathrm{pos}(j)$ is the position of the $\ins$ step that
created column $j$ within the creating branch's state path $\statepath_{r_j}$.  The canonical child
order ranks a node's child edges by the least leaf label in each child's subtree; since the subtrees of
distinct children have disjoint leaf sets this is a strict total order, and it depends only on the
rooted topology and the (observed) leaf labels.  Columns created on an earlier-preorder branch thus
precede those created on a later one, and within a single branch the within-gap order is exactly that
branch's $\statepath$.  This is the generative creation order: each inserted residue receives a
monotone lineage identifier in preorder-branch then within-branch order, and the columns are the
surviving lineages in ascending identifier.

The key \eqref{eq:mixdom-colkey} is thus a function of the rooted topology, the leaf labels, the
per-node presence, and $\statepath$ only — not of internal-node numbering or storage order.  The
cross-branch component is fixed by the rooted tree; the within-branch component is the indel-ordering
auxiliary $\statepath$.  The indel-ordering plugin orders the sampled history's columns by
\eqref{eq:mixdom-colkey} for the Forward to consume.
```

## 3. Change B — point the integration prose at the new subsection

**Existing text** (`main.tex`, the "Integration as an EvolMoves target" subsection, currently lines
6798–6804):

> The forward of \eqref{eq:mixdom-tkfinc} scores one indel \emph{ordering} (a specific within-gap
> insertion/deletion order), whereas the EvolMoves alignment moves marginalise orderings.  Joint
> alignment sampling under MixDom therefore carries the ordering as the auxiliary $\statepath$ of the
> indel-ordering plugin: it is carried on unchanged gaps and resampled on realigned ones with the
> matched dimension-matching Hastings term, so the chain marginalises $\statepath$ and targets the
> homology-level MixDom likelihood.  At a fixed alignment the ordering is determined and the target is
> a pure evaluation.

**Proposed replacement** (one clause added pointing to `\secref{mixdom-colorder}`; otherwise
unchanged):

> The forward of \eqref{eq:mixdom-tkfinc} scores one indel \emph{ordering} (a specific within-gap
> insertion/deletion order), whereas the EvolMoves alignment moves marginalise orderings.  Joint
> alignment sampling under MixDom therefore carries the ordering as the auxiliary $\statepath$ of the
> indel-ordering plugin, which fixes the within-branch component of the canonical column order
> \eqref{eq:mixdom-colkey}: $\statepath$ is carried on unchanged gaps and resampled on realigned ones
> with the matched dimension-matching Hastings term, so the chain marginalises $\statepath$ and targets
> the within-branch-order-marginal MixDom likelihood.  At a fixed alignment and ordering the column
> order \eqref{eq:mixdom-colkey} is determined and the target is a pure evaluation.

(The only substantive wording change is "homology-level" → "within-branch-order-marginal", which is
the precise object the $\psi$-marginal yields, plus the `\eqref{eq:mixdom-colkey}` pointers.)

## 4. TS code / tests / docs that must follow the approved LaTeX

- **`ts/substmodels/mixdom.ts`** — add a column-ordering composer `mixdomColumnOrder(history, ψ)` (the
  plugin's "own BuildMSA") implementing `\eqref{eq:mixdom-colkey}`: creating-branch per column +
  preorder branch index + within-branch $\psi$ step position. `mixdomForwardLogZForColumns` consumes
  its output. The fixed-alignment `mixdomTarget` calls it with the seeded $\psi$.
- **`ts/indel-ordering.ts`** — `withIndelOrdering(mixdomTarget, …)` wires the composer as the ordered
  scorer (P2 joint sampler); ψ supplies within-branch order.
- **Validation** — a simulator-produced cross-check: run the JAX generator, confirm
  `mixdomColumnOrder` reproduces its `sorted(lineage_id)` order and the score matches `f64`; regenerate
  / re-point the `mixdom-oracle.json` golds to creation order (the current golds use the hand-typed
  order). Then the joint-$(H,\psi)$ DB gate (mirroring `_stat_indel_ordering_joint_db`) under MixDom.
- **Docs** — `memory/mixdom-port.md`, `doc/proposals/indel-ordering-plugin.md` (note the column-order
  composer), plugin-author guide if the composer is a reusable surface.

## 5. Stability under reload and topology sampling (the reason for the leaf-label key)

The key `\eqref{eq:mixdom-colkey}` is deliberately defined on **leaf labels + presence + ψ + the
rooted topology**, never on internal-node ids or `Tree`-Set storage order. This is the explicit
guarantee against two failure modes, baked in now (not deferred):

- **Serialize → reload invariance.** Leaf labels and ψ (the `indel.ordering` slot) round-trip exactly;
  the creating branch and the preorder rank are recomputed from them, so a saved-and-reloaded history
  scores the identical column order and identical likelihood, regardless of how the `Tree` Set or node
  ids are reconstructed. (EvolMoves' default `BuildMSA` orders concurrent insertions by postorder over
  `max(node)` and Set-insertion order, which are *not* guaranteed stable across a reparse — hence the
  plugin must impose its own leaf-label order, exactly as Ian directed.)
- **Topology resampling.** The rule is well-defined for *any* rooted tree and is a pure function of the
  rooted topology, so a topology move that renumbers nodes cannot silently change the order for a fixed
  biological state; a genuinely different tree yields a different order deterministically. The rule
  does not change when topology sampling is enabled.

**Root.** MixDom is a rooted model (creation order begins at the root; the virtual root edge $r=0$ and
the branch directions in `\eqref{eq:mixdom-branchtype}` are defined relative to it). The order is taken
relative to the history's root \rootnode. For fixed-topology v1 this is the input tree's root (carried
in the history, so reload-stable). Enabling topology co-sampling requires only that the rooted tree
keep a root through moves (a rooted-SPR / tree-representation concern) — the column-order rule itself is
unchanged. **Open confirm for Ian:** treat MixDom as a rooted-tree model (root preserved through moves
and serialization), rather than re-rooting at `max(node)`? The amendment assumes yes.
