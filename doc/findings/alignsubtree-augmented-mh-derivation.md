# Augmented-MH Hastings ratio for `\alignsubtree` — worked derivation

_2026-06-09. Re-derivation of the realign-subtree move's H-R, in the worked-proof
style, for independent review. Notation follows `doc/tex/main.tex`. The state
(`\history`) is **alignment-level** (`PairwiseAlignment` = matched pairs only);
branch-splitting proposals are **augmented** with state-path auxiliaries that pin
the ins/del interleaving, and those auxiliary densities enter the ratio._

## 0. Notation / sentinel

- `ψ` (`\pathset`): the state paths associated with the **source** history `\history`
  (sampled forward, line 1 of `\alignsubtree`).
- `φ` (`\pathset'`): the state paths associated with the **destination** history
  `\history'` (produced by the rewind).
- `S_v = \rootprofile(\history^{(v)}, v)`: the Felsenstein/PSWM profile at node `v`.
- `⊥` (sentinel): "no node." A DEG peel record `(⊥,m,⊥,x,…)` marks the case where
  the popped leaf `x` has **no sibling in the realignment subtree** (`|\sibs|=0`),
  so there is no grandparent `l` and no sibling `n` to merge — only branch `(m,x)`
  is removed. (This `⊥` is new pseudocode convention, to be defined in the spec.)

## 1. The move and its augmented involution

`\alignsubtree` resamples the alignment of a rooted subtree `(\nodeset',\tree')`,
keeping topology and the root profile fixed. At the alignment level it maps
`\history → \history'` (same `\tree'`, new pairwise alignments on `\tree'`'s branches).

Augment with the auxiliary paths on `\tree'`. The forward direction samples the
**source** paths `ψ` (line 1) and, via the rewind, the **destination** paths `φ`.
The augmented trajectory is
```
\history  →  (ψ, φ)  →  \history'
```
with both legs `(ψ,φ)→\history` (read alignments off `ψ`) and `(ψ,φ)→\history'`
(read alignments off `φ`) **deterministic** (`\statepathtopairalign`). The reverse
move is the same procedure with `ψ↔φ` swapped (it samples `φ` first, then `ψ`).
Hence the involution `Φ(\history, ψ, φ) = (\history', φ, ψ)` is its own inverse,
discrete ⇒ unit Jacobian, and the augmented-MH acceptance is
```
h = [ Q(ψ,φ | \history') · π(\history') ] / [ Q(ψ,φ | \history) · π(\history) ].      (★)
```

The algorithm computes (lines 1, 7, [3331]–3334):
```
p_2 = P(ψ | \history)                          # SamplePaths over all of \tree'
h_rewind = Π_iters (h_2 / h_1)                 # \alignsubtreerewind
p_1 = P(φ | \history')                         # SampledPathsProb over all of \tree'
h = h_rewind · (p_1/p_2) · (π'/π)
```
So (★) holds **iff**
```
Q(ψ,φ | \history)  = p_2 · Π h_1 = P(ψ|\history) · P(φ | ψ, \history)        (A)
Q(ψ,φ | \history') = p_1 · Π h_2 = P(φ|\history') · P(ψ | φ, \history')      (B)
```
i.e. iff **`Π h_1 = P(φ | ψ, \history)`** and **`Π h_2 = P(ψ | φ, \history')`**.
That is the whole correctness question. Note `p_2`/`p_1` already lift the *entire*
subtree path set both directions, so unlike `\prunegraft`/`\prunegraftalign` there
is no missing single-branch-lift term at this outer level; the risk is entirely
in the two products `Π h_1`, `Π h_2`.

## 2. Per-iteration densities (from the helper algorithms)

`\splitandalign` (3163): `h_1 = \samplemidpoint · \alignnodes`
`= P(φ_lm,φ_mn | S_l,S_n, φ_ln) · P(φ_mx | S_m,S_x)`
`= P(φ_lm,φ_mn,φ_mx | S_l,S_n,S_x, φ_ln)` — conditioned on the **input** `(l,n)` path.

`\splitandalignprob` (3181): `h_2 = \samplemidpointpathprob · \alignnodesprob`
`= P(ψ_lm,ψ_mn | S_l,S_n, ψ_ln) · P(ψ_mx | S_m,S_x)`
`= P(ψ_lm,ψ_mn,ψ_mx | S_l,S_n,S_x, ψ_ln)`.

DEG branch: `h_1 = \alignnodes = P(φ_mx|S_m,S_x)`,
`h_2 = \alignnodesprob = P(ψ_mx|S_m,S_x)`.

Crucially, in `\alignsubtreerewind`:
- forward `h_1` is `\splitandalign(…, \pathset'_{ln}, …)` — conditioned on the
  **destination** path `φ_ln` (the prior iteration's output, in `\pathset'`);
- reverse `h_2` is `\splitandalignprob(…, \pathset, …)` — conditioned on the
  **source** path `ψ_ln` (the peel-time composite `\pathset_{ln}=\pathset_{lm}∘\pathset_{mn}`).

## 3. The peel (`\alignsubtreerecord`) and what it does to `ψ`

The peel pops leaves of `\tree'` one at a time. Each pop of leaf `x` (parent `m`):
- **STD** (`m`'s other subtree-child is `n∈\nodeset'`): delete `(m,x)`, merge
  `(l,m),(m,n)→(l,n)` where `l=\parent(m)`, and set `\pathset_{ln}=\pathset_{lm}∘\pathset_{mn}`
  (σ-invariance: this is the unique source path on the merged branch). Record
  `(l,m,n,x,…)`. The peeled history loses `m,x` and gains branch `(l,n)`.
- **DEG** (`m`'s other child ∉ `\nodeset'`): delete `(m,x)` only; record `(⊥,m,⊥,x,…)`.

So after the peel, `ψ` has been **extended** with composite `(l,n)` paths for every
merged branch, and `\history^\flat` is the subtree stripped to its root spine.

## 4. The rewind (`\alignsubtreerewind`) — node-chaining and DEG-first

Splits are replayed in **reverse** record order. `\pathset'` starts ∅.

**Claim it relies on (DEG-first):** the *first* replayed split (= last-peeled leaf)
must be DEG, because the STD branch reads `\pathset'_{ln}` and `\pathset'=∅` initially.
After a STD step on `(l,m,n)`, `\pathset'` drops its `(l,n)` entry and adds
`(l,m),(m,n),(m,x)`. So a later STD step on `(l',m',n')` finds its `\pathset'_{l'n'}`
**only if** the branch `(l',n')` is one of `{(l,m),(m,n)}` created by an earlier
(reverse-order) step — i.e. the splits form a chain where each STD step's target
branch was produced by a strictly-earlier replay step. The DEG step seeds the
chain by creating the first `(m,x)` branch with no prerequisite.

**RESOLVED (author's argument, 2026-06-09).**

*(1) The last-peeled leaf is always DEG.* A sibling must lie in `\nodeset'`
(line 3373: `\sibs=\children(m)\cap\nodeset'`). By the final pop every `\nodeset'`
node off the last leaf's root-spine has already been removed:
- A `\tree'`-leaf sibling would be in `\leafset'`, hence popped earlier (the last
  leaf is last), and `\deletebranch` removed it from the tree.
- An internal `\nodeset'` node `n` (full binary subtree ⇒ two `\tree'`-children) is
  **merged out** during the peel of its own subtree: popping a child of `n` makes
  `n` the parent `m` of a STD step, whose merge `(l,n),(n,q)→(l,q)` deletes `n`.
So when the last leaf `x` is popped, its parent has no surviving `\nodeset'`-child
other than `x` ⇒ `|\sibs|=0` ⇒ DEG.

**Correction (independent review, supersedes an earlier mis-statement here):** the
argument does NOT need a "proper binary subtree / no degree-2 internal node"
precondition — that is *false* of `\samplesubtree`, which takes the vertex-induced
subgraph (`SubtreeBranches`: both endpoints in `\nodeset'`) and so routinely yields
degree-2 internal `\tree'` nodes (e.g. an induced path `L1–A–B–L3`). The correct
lemma is: **`\leafset'` contains only genuine degree-1 `\tree'`-leaves, so a degree-2
internal node is never peeled**; it therefore never supplies a sibling to a popped
leaf (its single child's pop is itself DEG), and the DEG-first conclusion holds with
no binary-subtree assumption.

*(2) The replay chain covers every `\tree'` branch exactly once.* `\alignsubtreerewind`
processes `\splits` in **reverse**, i.e. it is the exact inverse of the peel. Each
STD peel step *created* a branch `(l,n)` by a merge; later peel steps may merge it
further. In reverse, those later steps are undone **first** (re-splitting whatever
they merged), so `(l,n)` is restored to `\history'`/`\pathset'` before the step that
splits it runs — hence `\pathset'_{ln}` is always populated. The DEG-first step (1)
seeds the chain with the first `(m,x)` that needs no prerequisite. So the replay
visits each **peeled** branch exactly once, building all of `φ`. (Un-peeled spine
branches are covered zero times; their path densities appear identically in `p_1`
and `p_2` and cancel — so it is "every *peeled* branch once," not literally every
`\tree'` branch.)

A worked 3-/4-leaf trace should still be added to the spec prose to make this legible.

## 5. The correctness conditions, made explicit

**(A) `Π h_1 = P(φ | ψ, \history)`?** Each forward `h_1` samples `(φ_lm,φ_mn,φ_mx)`
conditioned on `φ_ln` (the running destination path). Chained over the rewind, this
is the probability of building the *entire* destination path set `φ` by sequential
split-and-align, each step conditioned on previously-built `φ` branches. The seed is
`\history^\flat` (derived from `ψ` via the peel merges). So `Π h_1` is
`P(φ | \history^\flat)` where `\history^\flat` is a deterministic function of `ψ`
— i.e. `P(φ | ψ, \history)` **provided** the only `ψ`-dependence enters through
`\history^\flat` (the root spine + its paths) and the chain covers every `\tree'`
branch exactly once. The "exactly once" needs §4's chain to be a bijection onto the
branches of `\tree'`.

**(B) `Π h_2 = P(ψ | φ, \history')`?** Each reverse `h_2=\splitandalignprob(…,\pathset,…)`
scores `(ψ_lm,ψ_mn,ψ_mx)` conditioned on `ψ_ln` (the source composite). Chained, this
is `P(ψ | \history'^\flat)` — the reverse seed. By the `ψ↔φ` symmetry of the involution
this should mirror (A). The asymmetry to check: forward `h_1` conditions on the
**destination** `φ_ln`, reverse `h_2` on the **source** `ψ_ln`; the involution
demands these be the matched pair (forward builds `φ` from `φ`-context, reverse builds
`ψ` from `ψ`-context), which is exactly the `ψ`/`φ` bookkeeping. σ-invariance
(`φ_lm∘φ_mn=φ_ln`, `ψ_lm∘ψ_mn=ψ_ln`) is what keeps each composite consistent.

With §4 resolved — DEG-first proven and the replay a clean once-over cover of
`\tree'`'s branches — the chain builds all of `φ` (forward) / scores all of `ψ`
(reverse) exactly once, conditioned correctly via σ-invariance. So (A) and (B) hold:
`Π h_1 = P(φ|ψ,\history)` and `Π h_2 = P(ψ|φ,\history')`, and the move is **DB-exact**.
This matches the author's `source→(ψ,φ)→dest` framework, the refuted σ-mismatch, and
the passing per-state DB tests. **Conclusion: no Hastings-ratio bug in `\alignsubtree`**
— the only deficit is the missing prose/comments that made it un-verifiable, plus the
two preconditions that should be stated explicitly (proper-binary `\tree'`; DEG-first).

## 6. Questions for the reviewer

1. Is the augmented-MH ratio (★) and its reduction to conditions (A)/(B) correct?
2. Per-iteration: are the `h_1`/`h_2` density identifications (§2) right, including the
   forward-conditions-on-`φ_ln` / reverse-conditions-on-`ψ_ln` asymmetry?
3. §4: can you prove (or refute) that the last-peeled leaf is always DEG, and that the
   replay chain covers every `\tree'` branch exactly once? If not provable in general,
   is it a precondition `\samplesubtree` must guarantee?
4. §5: do (A) and (B) hold — i.e. `Π h_1 = P(φ|ψ,\history)` and `Π h_2 = P(ψ|φ,\history')`
   — given the chain structure? Any missing or double-counted factor (e.g. a peel-time
   merge density, or the `\history^\flat` root-spine paths, that should but doesn't appear)?
5. Is there any analogue of the `\prunegraft(align)` omission here (a lift density that
   is computed but not multiplied in, or never computed)?
