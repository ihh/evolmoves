# Verification target: augmented-MH Hastings ratio for PruneGraftAlign (SPRA) and PruneGraft (SPR)

_2026-06-09. This document states a derivation and a proposed correction for the
Hastings ratios of two MCMC moves. It is the TARGET of an independent math review.
The reviewer's job is to find errors in the derivation, the claimed omissions, and
the proposed fixes. Notation follows `doc/tex/main.tex` (the project spec)._

## 0. Setup / framework

The MCMC state (`\history`) is **alignment-level**: each branch carries a
`PairwiseAlignment` = a set of matched residue pairs only; the interleaving of
adjacent insertions/deletions (ins/del ordering) is NOT stored.

Branch-splitting proposals are **augmented**: they sample auxiliary state-paths to
pin the ins/del ordering, and the auxiliary densities enter the Hastings ratio.
Key facts used:
- `StatePathToPairAlign(φ)` deterministically gives the alignment of a path `φ`;
  it is many-to-one (paths differing in ins/del interleaving share an alignment).
- A state path on a single branch sampled from its alignment has density
  `P(φ|a) = PathTransProb(φ)/PairAlignGapProb(a)` (`\samplepaths`/`\aligntraceback`),
  deterministic (=1) iff `a` has no adjacent ins/del, else < 1.
- σ-invariance: `\samplemidpoint` conditions on `StripPath` of its input path,
  which is invariant under the m-attribution it samples, so the composed output
  `ψ_lm ∘ ψ_mn = ψ_ln` (the input). Hence `ψ_ln` is recoverable from `(ψ_lm,ψ_mn)`.

Detailed balance is established at the augmented level via an involution: the map
(input alignments) → (auxiliary paths) → (output alignments) has a deterministic
second leg whose two projections (forward output, reverse output) are the
involution. The Hastings ratio is then
`h = [Q(reverse aux | h') · π(h')] / [Q(forward aux | h) · π(h)]`.

## 1. PruneGraftAlign (SPRA), current algorithm (author's line numbers)

```
1  ν,T,ℓ,len,a ← history
2  guideMSA ← BuildMSA(history)
3  {k} ← childrenVia_i(j,T) \ {x}            # sibling of x
4  T' ← {(i,j),(j,k),(j,x)}
5  ψ, p2 ← SamplePaths(T', i, history)        # p2 = P(ψ|history)
6  history^j, history^x, ℓ_jx, a ← DeleteBranch(j,x,history)
7  history^ik, ℓ_ij, history^j ← MergeBranches(i,j,k,history^j)
8  m ← j
9  M_ln ← JointPairHMM(..., ℓ_ln)
10 φ^ln, p^ln ← AlignTraceback(M_ln, len_l, len_n, a_ln)   # p^ln "returned but not needed"
11 ξ ← ε
12 φ^lm, φ^mn, φ^mx, history', h1 ← SplitAndAlign(l,m,n,x, history^ik, history^x, φ^ln, ℓ_lm, ℓ_mx, guideMSA, K, ξ)
13 P' ← {φ^lm, φ^mn, φ^mx}
14 msa' ← BuildMSA(history')
15 h2 ← SplitAndAlignProb(i,j,k,x, history, ψ, msa', K, ξ)
16 T'' ← {(l,m),(m,n),(m,x)}
17 p1 ← SampledPathsProb(T'', l, history', P')
18 p1 ← p1 × targetdistribution(history')
19 p2 ← p2 × targetdistribution(history)
20 h  ← (h2/h1) × (p1/p2)
```
Branch lengths `ℓ_lm, ℓ_ij` are given; `P(ℓ_lm|ℓ_ln)`, `P(ℓ_ij|ℓ_ik)` accounted for
separately. The substitution emissions / `targetdistribution` and the paths on
branches unchanged by the move are suppressed below (they cancel or are explicit).

## 2. Author's derivation (to be checked)

Forward alignment-level map: `(a_ij,a_jk,a_jx,a_ln) → (a_ik,a_lm,a_mn,a_mx)`.
Augmented with auxiliary paths (alignments in []; deterministically implied by the
paths):
`([a_ij]φ_ij,[a_jk]φ_jk,[a_jx]φ_jx,[a_ln]ψ_lm,ψ_mn) → ([a_ik]φ_ij,φ_jk,[a_lm]ψ_lm,[a_mn]ψ_mn,[a_mx]ψ_mx)`.

So the full augmented path is
`(a_ij,a_jk,a_jx,a_ln) → (φ_ij,φ_jk,φ_jx,ψ_lm,ψ_mn,ψ_mx) → (a_ik,a_lm,a_mn,a_mx)`,
where the second leg (paths→output alignments) is deterministic, as is the reverse
(paths→input alignments). This is the involution.

**Forward proposal density.**
```
P(φ_ij,φ_jk,φ_jx,ψ_lm,ψ_mn,ψ_mx | a_ij,a_jk,a_jx,a_ln)
 = P(φ_ij|a_ij) P(φ_jk|a_jk) P(φ_jx|a_jx) · P(ψ_lm,ψ_mn|a_ln) · P(ψ_mx|S_m,S_x)
```
where `P(ψ_mx|S_m,S_x) = P(ψ_mx|ψ_lm,ψ_mn)` is the posterior of `ψ_mx` through the
(m,x) Pair HMM given the profiles `S_m,S_x` implied after cutting (j,x) and
assigning `ψ_lm,ψ_mn` (which specify m).

Using `P(ψ_lm,ψ_mn|a_ln) = Σ_{ψ_ln} P(ψ_ln|a_ln) P(ψ_lm,ψ_mn|ψ_ln)` and that
`ψ_ln = ψ_lm ∘ ψ_mn` is the unique consistent composition (drop the sum):
```
P(ψ_lm,ψ_mn|a_ln) = P(ψ_ln|a_ln) · P(ψ_lm,ψ_mn|ψ_ln).
```
Hence the forward density is
```
P(φ_ij|a_ij) P(φ_jk|a_jk) P(φ_jx|a_jx) · P(ψ_ln|a_ln) · P(ψ_lm,ψ_mn|ψ_ln) · P(ψ_mx|ψ_lm,ψ_mn).
```
Mapping to the algorithm:
- `p2 = P(φ_ij|a_ij) P(φ_jk|a_jk) P(φ_jx|a_jx)`  (SamplePaths, line 5)
- `p^ln = P(ψ_ln|a_ln)`  (AlignTraceback, line 10) — **computed but NOT multiplied in. CLAIMED ERROR.**
- `h1 = P(ψ_lm,ψ_mn|ψ_ln) · P(ψ_mx|ψ_lm,ψ_mn)`  (SplitAndAlign, line 12; the two
  factors are SplitAndAlign's internal h1 and h2)

**Reverse proposal density.**
```
P(φ_ij,φ_jk,φ_jx,ψ_lm,ψ_mn,ψ_mx | a_ik,a_lm,a_mn,a_mx)
 = P(ψ_lm|a_lm) P(ψ_mn|a_mn) P(ψ_mx|a_mx) · P(φ_ij,φ_jk|φ_ik) · P(φ_ik|a_ik) · P(φ_jx|φ_ij,φ_jk).
```
Mapping:
- `p1 = P(ψ_lm|a_lm) P(ψ_mn|a_mn) P(ψ_mx|a_mx)`  (SampledPathsProb, line 17)
- `h2 = P(φ_ij,φ_jk|φ_ik) · P(φ_jx|φ_ij,φ_jk)`  (SplitAndAlignProb, line 15)
- `P(φ_ik|a_ik)` — **never computed anywhere. CLAIMED ERROR.**

**Hastings ratio** (augmented): `h = [p1 · h2 · P(φ_ik|a_ik) · π'] / [p2 · p^ln · h1 · π]`.
The algorithm computes `h = (h2/h1)(p1/p2)(π'/π)`, i.e. it OMITS `P(ψ_ln|a_ln)` from
the forward denominator and `P(φ_ik|a_ik)` from the reverse numerator.

## 3. Author's proposed fix (to be checked)

Include the two omitted single-branch path densities by extending the SamplePaths
trees so the densities are computed and multiplied in:
- Line 4: `T' ← {(i,j),(j,k),(j,x),(l,n)}`  (so `p2` gains `P(ψ_ln|a_ln)`)
- Line 10: delete (SamplePaths now places `ψ_ln` in `P_ln` and returns its density)
- Line 12: feed `P_ln` (the SamplePaths entry) to SplitAndAlign
- new line after 12: `φ^ik ← P_ij ∘ P_jk`  (compose the forward-sampled old paths)
- Line 13: `P' ← {φ^lm,φ^mn,φ^mx, φ^ik}`
- Line 16: `T'' ← {(l,m),(m,n),(m,x),(i,k)}`  (so `p1` gains `P(φ_ik|a_ik)`)

Claim: this yields `h = (h2/h1)(p1/p2)(π'/π)` with
`p2 = P(φ_ij|a_ij)P(φ_jk|a_jk)P(φ_jx|a_jx)P(ψ_ln|a_ln)` and
`p1 = P(ψ_lm|a_lm)P(ψ_mn|a_mn)P(ψ_mx|a_mx)P(φ_ik|a_ik)`, matching §2.

## 4. PruneGraft (SPR, alignment-free) — analogous derivation (to be checked)

PruneGraft is the alignment-free version: x is NOT realigned (a_mx is the deterministic
composition `a_mj ∘ a_jx`, a_mj = (a_jl ∘ a_lm)^T), so there is no (j,x)/(m,x)
realignment auxiliary and no AlignNodes factor; the midpoint split density is
`\samplemidpointpathprob` (call it `P(ψ_lm,ψ_mn|ψ_ln)`) instead of SplitAndAlign.

Claimed augmented auxiliary (forward): lift the old branches and the target, then split:
`forward aux = (φ_ij, φ_jk, ψ_ln, ψ_lm, ψ_mn)` with `ψ_ln = ψ_lm∘ψ_mn`.
- `forward density = P(φ_ij|a_ij) P(φ_jk|a_jk) · P(ψ_ln|a_ln) · P(ψ_lm,ψ_mn|ψ_ln)`
- `reverse aux = (ψ_lm, ψ_mn, φ_ik, φ_ij, φ_jk)` with `φ_ik = φ_ij∘φ_jk`
- `reverse density = P(ψ_lm|a_lm) P(ψ_mn|a_mn) · P(φ_ik|a_ik) · P(φ_ij,φ_jk|φ_ik)`
- `h = [reverse · π'] / [forward · π]`, i.e.
```
p2 = P(φ_ij|a_ij) P(φ_jk|a_jk) P(ψ_ln|a_ln)        # SamplePaths on {(i,j),(j,k),(l,n)}
h1 = P(ψ_lm,ψ_mn|ψ_ln)                              # SampleMidpoint
φ_ik = φ_ij ∘ φ_jk
p1 = P(ψ_lm|a_lm) P(ψ_mn|a_mn) P(φ_ik|a_ik)         # SampledPathsProb on {(l,m),(m,n),(i,k)}
h2 = P(φ_ij,φ_jk|φ_ik)                              # logSampledMidpointPathProb (reverse)
h  = (h2/h1)(p1/p2)(π'/π)
```

## 5. Questions for the reviewer

1. Is the forward density factorization in §2 correct (in particular the
   `P(ψ_mx|ψ_lm,ψ_mn)` identification and the `ψ_ln` sum-collapse)?
2. Is the reverse density factorization in §2 correct?
3. Are the two claimed omissions real: `P(ψ_ln|a_ln)` (forward) and `P(φ_ik|a_ik)`
   (reverse) absent from the current algorithm's `h`?
4. Does the §3 fix correctly install exactly those two terms and nothing spurious?
   In particular, does adding `(l,n)` to the forward SamplePaths tree (rooted at i)
   and `(i,k)` to the reverse tree, with `φ_ik = P_ij ∘ P_jk`, do the right thing —
   including: is it legitimate that the forward `p2` density on the OLD paths and the
   reverse `p1` density on the NEW paths are the ones that appear (not vice versa)?
5. For §4 (PruneGraft): is the analogous H-R correct? In particular, must the
   forward `p2` include `P(φ_ij|a_ij) P(φ_jk|a_jk)` (the old-branch lifts) and the
   reverse `p1` include `P(ψ_lm|a_lm) P(ψ_mn|a_mn)` (the new-branch lifts)? An earlier
   draft (`doc/proposed-amendments/2026-06-09-prunegraft-path-form-revert.md`) had
   only `q1=P(ψ_ln|a_ln)`/`q1'=P(φ_ik|a_ik)` and OMITTED these branch lifts — is that
   draft wrong?
6. Any DB-breaking asymmetry, double-count, or missing Jacobian/normalisation?
