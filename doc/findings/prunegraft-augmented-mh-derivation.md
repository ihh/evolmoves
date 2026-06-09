# Augmented-MH ratio for `PruneGraft` (SPR) — explicit derivation

_2026-06-09 · Lambda · derivation requested to decide path-form vs align-form for `PruneGraft`._

## 0. The fact that drives everything: the state is alignment-level

`PairwiseAlignment` stores `private pairs: [SeqPos,SeqPos][]` — **matched pairs
only**. The interleaving of an `l`-only column with an adjacent `m`-only column
(and the position of a phantom-`m`) is **not** represented. So state paths that
differ only in gap interleaving map to the **same** history `h`. Write `A(φ)` for
the alignment (matched pairs) of a path `φ`; `A` is **many-to-one**.

Two consequences, which together are the whole story:
- The collapsed proposal density `Q(h'|h)` is a **marginal over paths**, and
  `\samplemidpointalignprob` is exactly that marginal. → the align-form is the
  "correct object" for a collapsed chain. (It is just **miscomputed** — the
  phantom undercount.)
- A **path-density** ratio is *not* `Q(h'|h)/Q(h|h')`. It can still be correct,
  but only inside a genuine **augmented** (auxiliary-variable) MH whose marginal
  on alignments is the target. That is "scheme A" of `math-review-auxpath-elimination.md`
  §3 (proven kernel-equal to the align-form for the single-branch case).

So the question "path-form vs align-form" is really "augmented (scheme A) vs
collapsed (scheme B)" — both can be exact; they are *not* interchangeable
term-by-term.

## 1. The move as a deterministic map of auxiliaries

Forward, from `h` (params `i,j,x,l,n,ℓ_lm,ℓ_mx` chosen with selection prob
`s(·|h)`; `k` = sibling of `x`):
1. `a_ik ← a_ij ∘ a_jk` (merge `(i,j),(j,k)`); **deterministic**.
2. `φ_ln ~ \samplepaths(a_ln)` — density `q₁`. *(a_ln is the unchanged target
   branch; `\samplepaths` picks a gap-interleaving of `a_ln`.)*
3. `(φ_lm, φ_mn) ~ \samplemidpoint(φ_ln)` — density `q₂`; σ-invariance gives
   `φ_lm ∘ φ_mn = φ_ln`.
4. `a_lm ← A(φ_lm)`, `a_mj ← (a_jl ∘ a_lm)^T`, `a_mx ← a_mj ∘ a_jx`, graft → `h'`.
   **deterministic** given the paths.

Forward auxiliary `u = (φ_ln, φ_lm, φ_mn)` (equivalently `(φ_lm,φ_mn)`, since
`φ_ln` is their composition), density `g(u|h) = q₁ · q₂`.

Reverse, from `h'` (params `l,m,x,i,k,ℓ_ij,ℓ_jx`): merge `(l,m),(m,n)→(l,n)`
(recovers `a_ln`), `φ_ik ~ \samplepaths(a_ik)` (`q₁'`), `(φ_ij,φ_jk) ~
\samplemidpoint(φ_ik)` (`q₂'`), graft → `h`. Reverse auxiliary `u' =
(φ_ik, φ_ij, φ_jk)`, density `g(u'|h') = q₁' · q₂'`.

## 2. The augmented-MH ratio (scheme A)

Treat the chain as augmented with the per-move auxiliary. The matched-reverse
involution `R` pairs `u ↦ u' = R(u)`: the reverse draw that reconstructs `h`,
i.e. `φ_ij,φ_jk` = the paths whose alignments are `h`'s actual `a_ij,a_jk`, and
`φ_ik` their composition. The augmented-MH acceptance for the realised `(h,u)` is

```
α = min(1,  [π(h') · s(rev|h') · q₁'(φ_ik) · q₂'(φ_ij,φ_jk | φ_ik)]
          / [π(h)  · s(fwd|h)  · q₁(φ_ln)  · q₂(φ_lm,φ_mn | φ_ln)] )
```

With symmetric neighbourhood selection `s(fwd|h) = s(rev|h')` (same argument as
NNI/PG: the SPR neighbourhood is symmetric), the `s` cancels and

```
logHR = [logπ(h') − logπ(h)]
      + [ logq₁'(φ_ik) + logSampledMidpointPathProb(i,j,k,h,  φ_ik, φ_ij, φ_jk) ]
      − [ logq₁(φ_ln)  + logSampledMidpointPathProb(l,m,n,h', φ_ln, φ_lm, φ_mn) ]
```

This is the **path-form** ratio — `O(1)`, exact (uses the 12-dp-validated
`logSampledMidpointPathProb`), and free of the phantom-marginal bug.

## 3. Is it detailed-balance-exact? Two conditions

**(a) `R` is a clean involution.** `R(R(u)) = u` requires the reverse draw that
undoes `u` on the *history*, when itself undone, returns `u`. Because the history
is alignment-level, `R(u)` is determined by `A(φ_lm),A(φ_mn)` (what `h'` actually
stores), not by `u`'s interleaving. The σ-invariance argument (LaTeX 3261–3267)
is what is claimed to make `R` well-defined. For a **single midpoint** there is
no chaining, so the σ each direction conditions on is its **own** input
(`StripPath(φ_ln)` forward, `StripPath(φ_ik)` reverse) — the `0ccc3cb`
σ-mismatch (which is about a *peel-time* σ vs *rewind-output* σ across loop
iterations) **does not arise here**. This is the key point that distinguishes
`PruneGraft` from the `AlignSubtree` rewind.

**(b) The `q₁` auxiliaries belong in the ratio (RESOLVED — author's framing).**
The design is explicitly augmented: branch-splitting proposals introduce
auxiliary state-paths *precisely* to pin the ins/del interleaving the
alignment-level history does not record, and the Hastings ratio **includes those
auxiliaries**. So the question is not "do we keep the augmented form" (we do) but
"are *all* the auxiliary densities present." Two free auxiliaries per direction:
- `\samplepaths` → `AlignTraceback(rng,…)` is a **stochastic** traceback that
  samples the target branch's interleaving and returns its density `q₁`. It is
  **not** generically 1 (only in the unique-path / no-adjacent-I/D-gap limit),
  and `q₁ ≠ q₁'` (different branches `a_ln` vs `a_ik`).
- `\samplemidpoint` → the split auxiliary, density `q₂`.

Therefore the LaTeX `\prunegraft`'s "`q₁` returned but not needed" is correct
**only** in the no-indel-ambiguity limit; in general dropping `q₁`/`q₁'` is a
(usually small) omission. The fully-correct augmented ratio carries all four:
`q₁·q₂` forward, `q₁'·q₂'` reverse. σ-invariance (`φ_lm∘φ_mn = φ_ln`) makes the
forward/reverse pairing consistent (the reverse merge recovers `φ_ln`
deterministically), so `R` is a well-defined involution on the path auxiliaries.

### Provenance of the "not needed" annotation (settles §3(b))

`git`: the `$p^{(ln)}$ returned but not needed` comments entered `doc/tex/main.tex`
in `3e6e3d4` (2026-06-01, "clarify auxiliary path-density returns in PG/PGA") —
**~4 weeks after** the align-prob refactor `e6ab3a5` (2026-05-05). Both are
**agent commits** (per the author: every commit since March 2026 is agent-authored;
the "(LaTeX approved by author)" in `e6ab3a5` is an agent's assertion, not the
author's considered design). They codify the align-form's act of discarding the
path densities. With `\samplepaths` confirmed stochastic (`AlignTraceback(rng,…)`;
deterministic *only* when the path has no adjacent ins/del), the annotation is
**bogus for the correct augmented form** — the `q₁`/`q₁'` (and `q₂`/`q₂'`)
densities belong in the H-R. So the post-March LaTeX here is not authoritative
spec; it carries the same two agent errors as the code (phantom undercount +
bogus "not needed").

## 4. Where this leaves the recommendation

- **Correcting my earlier advice:** "just revert to the path form" was too glib.
  The state is alignment-level, so the path-form ratio is only valid *as a
  scheme-A augmented-MH*, and that validity hinges on §3(a) **and** §3(b).
- §3(a) is in good shape for a single midpoint (no σ-mismatch — unlike the
  `AlignSubtree` rewind).
- §3(b) — the `q₁`/`q₁'` target-path densities — is **unresolved** and must be
  settled before adopting the path-form, because dropping them (as the current
  spec/code do) is unjustified by this derivation.

## 5. Proposed way to resolve §3(b) empirically (cheap, decisive)

Reuse the arbiter: drive `PruneGraft` on a small fixture with a phantom-prone
target branch, and check the **per-state DB flux** under three H-R variants:
(i) current align-form, (ii) path-form **without** `q₁`/`q₁'`, (iii) path-form
**with** `q₁`/`q₁'`. The variant whose accepted-flux is symmetric
(`N(i→j) ≈ N(j→i)`) to within MC noise is the DB-exact one. This directly tells
us whether the `q₁` terms belong, without needing to win the algebra first.

(If (iii) is exact and (ii)/(i) are not, the fix is path-form **with** the
target-path densities — and `\samplemidpointalignprob` plus its anchor-walk/
gap-block phantom machinery becomes dead code, removable. That is the outcome
your intuition points at, but we should let the flux test confirm the `q₁`
question rather than assert it.)
