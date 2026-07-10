# LaTeX amendment proposal — `\makepairguide` relay must be the on-path endpoint

**Status: PROPOSED, awaiting approval.**  Propose-first for `doc/tex/main.tex`.

## The bug

`\makepairguide` (`\alglabel{makepairguide}`, main.tex:2767-2772) selects the relay node `k`
through which it composes the m↔x guide by **branch length**:

```
If  ℓ_lm < ℓ_mn  then  k ← l   else  k ← n
α^(mx) ← getpair_mk(msa) ∘ getpair_kx(guideMSA)
```

This is wrong.  The relay must be the endpoint of `(l,n)` that lies **on the path from x to
that edge** (equivalently: the endpoint reached first walking out from x without crossing
`(l,n)`).  `ℓ_lm` vs `ℓ_mn` are the *sampled* split branch lengths and have nothing to do
with which endpoint is on x's path; the rule picks the off-path (far) endpoint ~half the
time.  The codebase already computes the correct thing — `nearFarEndpoints` (mcmc.ts:2459),
used by `buildCarriedHPrime` (mcmc.ts:2508) — but `MakePairGuide` (history.ts:886) does not.

## Why the on-path endpoint is exactly right (proof sketch)

**Column-connectivity lemma:** under TKF (single birth, at-most-one deletion per lineage),
each homology column's present-set is a *connected subtree*.  The relay
`getpair(m,k)∘getpair(k,x)` captures an m↔x homology iff its column also contains a
`k`-residue.  In the guide frame m's residues are all (l,n)-region residues (σ-invariance:
`φ_lm∘φ_mn = φ_ln`).  The on-path endpoint `e` lies on the path from x to every region
residue, so by connectivity every column containing x and an m-residue also contains `e` ⇒
the relay through `e` captures **all** m↔x homologies (completeness), and `compose` emits no
spurious pairs (no false positives).  The far endpoint `f` misses every column present at x
and `e` but deleted before `f` (a strict subset).  And `e` is a function of the move's
**topology**, hence identical forward (split) and reverse (merge) — unlike the sampled
`ℓ_lm/ℓ_mn` — so the resulting guide / pin set is **direction-invariant**.

## Impact (so the change is scoped honestly)

- **Default full-envelope realign (`--band-width ∞`): no behavioural change.**  `FullEnvelope`
  ignores the guide and the `envcoords` corners are skipped, so `α^(mx)` is unused; the
  default posterior is unaffected.  (The fix is still correct to make.)
- **Banded realign (finite `--band-width`):** the band is currently miscentred ~half the
  time → recovered acceptance / mixing.  Not a DB change (DB held via the membership guard).
- **Local envelope (`\localalignmentenvelope`, `--local-envelope`):** the relay feeds the
  box corners (`\alignedpos_{km}`, main.tex:2775-2776; history.ts:904-905) and is chosen by
  *each direction's* branch lengths ⇒ direction-dependent corners.  This is a strong
  candidate root cause of the open `local-envelope-alignsubtree-db-broken` finding; the fix
  makes the corner relay topological (same both directions).  (Being investigated separately.)
- **F2.10 minimal-envelope pins:** prerequisite — pins read off a branch-length-relay guide
  are exactly the direction-variant pins the F2.10 proof excludes; the on-path relay is the
  "full invariant through-composition" that proof requires.

## Passage(s) proposed for change

### `\makeenvelope`/`\makepairguide` near-endpoint helper (new), main.tex near `\alglabel{makepairguide}`

Add a one-line definition (or reuse an existing tree primitive) for the on-path endpoint:

> `\nearendpoint(\tree, x, l, n)` = the endpoint of edge `(l,n)` reached first on a walk
> from `x` that does not cross `(l,n)` (equivalently, the endpoint on x's side when `(l,n)`
> is removed).  Computed on a tree in which `(l,n)` is an edge and `x` is present (the
> pre-split / guide configuration), **not** on the post-split tree where `(l,n)` no longer
> exists.

### `\makepairguide` body (main.tex:2767-2772)

Quoting current:
> ```
> \If{$\ell_{lm} < \ell_{mn}$}  \State $k \gets l$  \Else  \State $k \gets n$  \EndIf
> \State $\alpha^{(mx)} \gets \getpair_{mk}(\msa) \compose \getpair_{kx}(\guidemsa)$
> ```

Proposed:
> ```
> \State $k \gets \nearendpoint(\tree_0, x, l, n)$   \Comment{endpoint on x's path; $\tree_0$ = pre-split tree}
> \State $\alpha^{(mx)} \gets \getpair_{mk}(\msa) \compose \getpair_{kx}(\guidemsa)$
> ```

with the same `k` used for the `\envcoords^{(mx)}` corners (main.tex:2775-2776).  `\makepairguide`
gains the pre-split tree `\tree_0` (or the precomputed `k`) as an input; the callers
(`\splitandalign`, and the realign entry of `\prunegraftalign`/`\alignsubtree`/`\alignnodes`)
already have the original history before the prune/merge/split and thread it in — exactly
where `buildCarriedHPrime` computes `nearFarEndpoints` today.

## TypeScript / test impact

- `ts/history.ts:886`: replace `const k = lenLM < lenMN ? l : n;` with the on-path endpoint;
  thread the pre-split tree (or precomputed near endpoint) into `MakePairGuide`.  Export/
  share `nearFarEndpoints` from `ts/mcmc.ts:2459` (currently private) — or move it to
  `ts/tree.ts`.
- Callers: `SplitAndAlign` / `logSplitAndAlignProb*` (mcmc.ts:1826/1843/1857) and their
  callers (`pruneGraftAlignForward`, the AlignSubtree/AlignNode realign paths) compute the
  near endpoint on the original history (where `(l,n)` is an edge and `x` is present) and pass
  it down.
- Tests: a unit test that `MakePairGuide`'s relay equals `nearFarEndpoints` (not the
  branch-length pick) on a fixture where they differ; confirm the banded realign DB gates
  (`_stat_db_finiteK_permove`) stay green; confirm the AlignSubtree/AlignNode/PGA consistency
  tests stay green (full-envelope expected bit-identical; banded acceptance expected to
  improve; trajectory may change so re-pin any golden).
