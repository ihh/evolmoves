# Math review: augmented-MH Hastings ratio for `PruneGraftAlign` (SPRA) and `PruneGraft` (SPR)

_2026-06-09. Independent mathematical review of
`doc/findings/spra-augmented-mh-verification-target.md` (the "target")._
_Reviewer mandate: find mathematical errors from first principles. Read-only;
no files under review were edited. Spec of record: `doc/tex/main.tex`._

Verification sources used:
- LaTeX algorithm bodies: `\samplepaths` / `\sampledpathsprob` (main.tex 2859–2899),
  `\aligntraceback` (1121–1140), `\samplemidpoint` / `\samplemidpointpathprob`
  (2903–2945), `\statepathtopairalign` (1200–1210), `\splitandalign` /
  `\splitandalignprob` (3153–3185), `\alignnodes` / `\alignnodesprob` (3066–3109),
  `\prunegraftalign` (3441–3484), `\prunegraft` (3509–3555), the augmented-MH /
  matched-reverse / σ-invariance prose (3219–3299), and the RJ topology-selection
  correction (3667–3719).
- TS grounding: `ts/mcmc.ts` `SamplePaths` (296), `logSampledPathsProb` (339),
  `SampleMidpoint` (390), `logSampledMidpointPathProb` (496), `SplitAndAlign`
  (1519), `logSplitAndAlignProb` (1539), `PruneGraft` (1386), `PruneGraftAlign`
  (1857).
- Cross-check: `doc/findings/prunegraft-augmented-mh-derivation.md`,
  `doc/proposed-amendments/2026-06-09-prunegraft-path-form-revert.md`,
  `doc/findings/math-review-auxpath-elimination.md` §3.

---

## Summary

The target document's central derivation is **CORRECT**. I verified the augmented
involution from first principles (Tierney auxiliary-variable MH / Green's
involutive MCMC; discrete state space ⇒ unit Jacobian) and reproduced the §2 boxed
Hastings ratio independently. The two claimed omissions are real and both are
required; the §3 fix installs exactly those two terms with no spurious factor and
the correct (un-swapped) old-forward / new-reverse assignment; the §4 PruneGraft
ratio is correct; and the cited draft proposal
(`2026-06-09-prunegraft-path-form-revert.md`) is **wrong** — it omits two required
single-branch path-lift densities per direction.

Verdicts (one line each; details below):

| Q | Topic | Verdict |
|---|---|---|
| 1 | Forward density factorization (§2) | **CONFIRMED-CORRECT** |
| 2 | Reverse density factorization (§2) | **CONFIRMED-CORRECT** |
| 3 | The two omissions are real | **CONFIRMED-CORRECT** (both absent and both required) |
| 4 | §3 fix installs exactly those two terms | **CONFIRMED-CORRECT** (no spurious, assignment not swapped) |
| 5 | §4 PruneGraft H-R; draft-revert omission | **ERROR-FOUND in the draft** (target §4 is correct; the draft is wrong) |
| 6 | DB-breaking asymmetry / double-count / Jacobian | **CONFIRMED-CORRECT** (none, within the move's scope) |

One **WARNING** the author did not flag (a LaTeX/TS naming inconsistency in
`\prunegraft`, harmless to the algebra) and one **STYLE** note are recorded at the
end. No additional mathematical errors found.

---

## The framework I verified against (so the algebra is auditable)

Augmented-MH on the pair `(h, u)` with a deterministic involution `Φ`. The spec
states this exactly at main.tex 3229–3239:

```
α = min(1,  [π(h') · P(reverse aux | h')] / [π(h) · P(forward aux | h)] )
```

For this to be the correct acceptance ratio I require (and verified) three things:

1. **`Φ` is an involution** `Φ(Φ(h,u)) = (h,u)`, with `Φ(h,u) = (h',u')`. The map's
   two legs (paths → output alignments, paths → input alignments) are each
   deterministic functions, so each direction is well-posed.
2. **Discrete state space ⇒ Jacobian = 1.** The alignment-level history is a finite
   combinatorial object and the auxiliaries are finite state paths; no continuous
   change-of-variables term is needed. (The continuous branch-length /
   topology-selection RJ Jacobian is a *separate*, out-of-scope factor — see Q6.)
3. **Paths → alignments deterministic both ways.** `A(φ) ≡ StatePathToPairAlign(φ)`
   (main.tex 1205–1207) is a function; the merges/compositions
   `a_ik = a_ij ∘ a_jk`, `a_mx = A(ψ_mx)`, etc. are functions. Both legs check out.

The load-bearing structural fact is **σ-invariance** (main.tex 3261–3267):
`SampleMidpoint` conditions on `StripPath(ψ_ln)`, which the m-attribution it samples
leaves invariant, so `ψ_lm ∘ ψ_mn = ψ_ln` on every sample. This makes `ψ_ln`
recoverable from `(ψ_lm, ψ_mn)`, which is what (a) collapses the sum
`Σ_{ψ_ln} P(ψ_ln|a_ln) P(ψ_lm,ψ_mn|ψ_ln)` to a single consistent term, and (b)
makes the reverse target path `φ_ik = φ_ij ∘ φ_jk` the unique composition.

**Building-block densities (verified against LaTeX + TS), used throughout:**
- `AlignTraceback(M, ·, ·, a)` returns `P(φ|a) = PathTransProb(φ)/PairAlignGapProb(a)`
  (main.tex 1136; TS `SamplePaths`/`logSampledPathsProb` 360). Stochastic in general;
  =1 only when `a` has no adjacent ins/del. The target's §0 statement of this is exact.
- `SamplePaths(T', ·, h, ·)` returns `Σ_branches P(φ_mn|a_mn)` — a product of
  per-branch `P(φ|a)` (main.tex 2872–2876; TS 316–319). `SampledPathsProb` returns
  the identical density (main.tex 2892–2894; TS 360). ✓
- `SampleMidpoint` returns `P(ψ_lm, ψ_mn | ψ_ln)` (main.tex 2920); `SampledMidpointPathProb`
  returns `P(ψ_lm,ψ_mn | ψ_lm∘ψ_mn)` by inverting the construction (main.tex 2941; TS
  548 `logPathProb_1 − logForwardLikelihood`, with `phi_ln` unused — consistent with
  σ-invariance making it redundant). ✓
- `AlignNodes` returns `P(ψ_mx | seq_m, seq_x)` (main.tex 3079); `AlignNodesProb`
  returns the same (main.tex 3105). The profiles `seq_m, seq_x` are determined by
  `ψ_lm, ψ_mn` (which fix node `m`) and the pruned `x`. So the target's identification
  `P(ψ_mx | S_m, S_x) = P(ψ_mx | ψ_lm, ψ_mn)` is exactly right. ✓

---

## Q1 — Forward density factorization (§2): **CONFIRMED-CORRECT**

Claimed:
```
P(φ_ij,φ_jk,φ_jx,ψ_lm,ψ_mn,ψ_mx | a_ij,a_jk,a_jx,a_ln)
 = P(φ_ij|a_ij)P(φ_jk|a_jk)P(φ_jx|a_jx) · P(ψ_lm,ψ_mn|a_ln) · P(ψ_mx|ψ_lm,ψ_mn)
 = P(φ_ij|a_ij)P(φ_jk|a_jk)P(φ_jx|a_jx) · P(ψ_ln|a_ln) · P(ψ_lm,ψ_mn|ψ_ln) · P(ψ_mx|ψ_lm,ψ_mn)
```

Verification. The forward draw is a chain of conditionally-independent sub-draws:
the three old-branch lifts are independent draws conditioned on their own
alignments (`SamplePaths` on `{(i,j),(j,k),(j,x)}`); the midpoint sub-draw lifts
`ψ_ln ~ P(·|a_ln)` then splits `(ψ_lm,ψ_mn) ~ SampleMidpoint`; and `ψ_mx` is drawn
from `AlignNodes` conditioned on the profiles that `ψ_lm, ψ_mn` induce at `m`. The
factorization is therefore the product of these conditionals — exactly the first
line.

The sum-collapse is valid: by the law of total probability,
`P(ψ_lm,ψ_mn|a_ln) = Σ_{ψ_ln} P(ψ_ln|a_ln) P(ψ_lm,ψ_mn|ψ_ln)`, and σ-invariance
forces a single nonzero term `ψ_ln = ψ_lm ∘ ψ_mn` (for any other `ψ_ln`,
`P(ψ_lm,ψ_mn|ψ_ln)=0` because SampleMidpoint of that input cannot yield this
split). Hence the sum drops to `P(ψ_ln|a_ln) · P(ψ_lm,ψ_mn|ψ_ln)`. Both the
`P(ψ_mx|ψ_lm,ψ_mn)` identification and the sum-collapse are correct.

## Q2 — Reverse density factorization (§2): **CONFIRMED-CORRECT**

Claimed:
```
P(φ_ij,φ_jk,φ_jx,ψ_lm,ψ_mn,ψ_mx | a_ik,a_lm,a_mn,a_mx)
 = P(ψ_lm|a_lm)P(ψ_mn|a_mn)P(ψ_mx|a_mx) · P(φ_ij,φ_jk|φ_ik) · P(φ_ik|a_ik) · P(φ_jx|φ_ij,φ_jk).
```

Verification. The reverse draw (from `h'`) mirrors the forward exactly with the
roles of the two trees swapped: the three new-branch lifts `ψ_lm, ψ_mn, ψ_mx` are
independent draws conditioned on their own alignments (`SampledPathsProb` on
`{(l,m),(m,n),(m,x)}`); the reverse midpoint sub-draw lifts `φ_ik ~ P(·|a_ik)` then
splits `(φ_ij,φ_jk) ~ SampleMidpoint(φ_ik)` (giving `P(φ_ik|a_ik)·P(φ_ij,φ_jk|φ_ik)`);
and `φ_jx ~ AlignNodes`-reverse conditioned on the profiles induced at `j` by
`φ_ij,φ_jk` (giving `P(φ_jx|φ_ij,φ_jk)`). Same σ-invariance argument supplies the
unique `φ_ik = φ_ij ∘ φ_jk`. The reverse factorization is correct.

**Consistency cross-check (the involution is symmetric).** The *same* 6-tuple
`u = (φ_ij,φ_jk,φ_jx,ψ_lm,ψ_mn,ψ_mx)` serves as forward auxiliary *and* reverse
auxiliary: `u` determines `h'` deterministically (forward leg: `a_ik=a_ij∘a_jk`,
`a_lm=A(ψ_lm)`, `a_mn=A(ψ_mn)`, `a_mx=A(ψ_mx)`) and `u` determines `h`
deterministically (reverse leg: `a_ij=A(φ_ij)`, `a_jk=A(φ_jk)`, `a_jx=A(φ_jx)`,
`a_ln = a_lm∘a_mn`). So `Φ(h,u)=(h',u)` and `Φ(h',u)=(h,u)`: `Φ∘Φ = id`. The
involution is clean. This is the structural justification (the target asserts it in
§2 "This is the involution"; I confirm it).

## Q3 — Are the two omissions real? **CONFIRMED-CORRECT** (absent AND required)

Assembling Q1/Q2 into `h = P(reverse|h')π'/[P(forward|h)π]`:

```
        P(ψ_lm|a_lm)P(ψ_mn|a_mn)P(ψ_mx|a_mx)·P(φ_ik|a_ik)·P(φ_ij,φ_jk|φ_ik)·P(φ_jx|φ_ij,φ_jk)·π'
  h  =  ──────────────────────────────────────────────────────────────────────────────────────────
        P(φ_ij|a_ij)P(φ_jk|a_jk)P(φ_jx|a_jx)·P(ψ_ln|a_ln)·P(ψ_lm,ψ_mn|ψ_ln)·P(ψ_mx|ψ_lm,ψ_mn)·π
```

This matches the target's §2 box. Mapping to the algorithm (main.tex 3460–3480; TS
`PruneGraftAlign` 1857–1915):
- `p2 = P(φ_ij|a_ij)P(φ_jk|a_jk)P(φ_jx|a_jx)` (SamplePaths, line 5 / TS 1873). ✓
- `h1 = P(ψ_lm,ψ_mn|ψ_ln)·P(ψ_mx|ψ_lm,ψ_mn)` (SplitAndAlign `h1·h2`, line 12 / TS
  `logProbSplit = logProbMid+logProbAlign`). ✓
- `h2 = P(φ_ij,φ_jk|φ_ik)·P(φ_jx|φ_ij,φ_jk)` (SplitAndAlignProb, line 15 / TS 1896,
  with `φ_ik = φ_ij∘φ_jk` supplied — TS 1895 `ComposeSmideStatePaths`). ✓
- `p1 = P(ψ_lm|a_lm)P(ψ_mn|a_mn)P(ψ_mx|a_mx)` (SampledPathsProb on
  `{(l,m),(m,n),(m,x)}`, line 17 / TS 1908). ✓
- `P(ψ_ln|a_ln)`: computed as `p^ln` by AlignTraceback (line 10), **never multiplied
  into `p2`** (line 10 comment "returned but not needed"; TS 1888 `_logProb_ln`
  with `void _logProb_ln`). → genuinely **absent from the forward denominator**. ✓
- `P(φ_ik|a_ik)`: **computed nowhere.** The reverse `φ_ik` is built and used only as
  the SampleMidpoint *input* inside `h2`; its lift-from-alignment density
  `P(φ_ik|a_ik)` is never evaluated. → genuinely **absent from the reverse
  numerator**. ✓

Both are required by the derivation (they are factors of the forward/reverse
proposal densities — Q1/Q2). Dropping them is a real error in `h`. The omission
size is `log P(ψ_ln|a_ln) − log P(φ_ik|a_ik)` (zero only when both target branches
have no adjacent ins/del; otherwise a nonzero, generally non-cancelling bias). The
claim is confirmed.

(Note: the TS `PruneGraftAlign` already does the `φ_ik = φ_ij∘φ_jk` composition that
§3's "new line after 12" prescribes, but it does **not** add `(l,n)` to the forward
SamplePaths tree nor `(i,k)` to the reverse SampledPathsProb tree — so the TS, like
the LaTeX, still omits exactly the two densities. The §3 fix is not yet applied.)

## Q4 — Does the §3 fix install exactly those two terms? **CONFIRMED-CORRECT**

The fix:
- Forward: `T' ← {(i,j),(j,k),(j,x),(l,n)}`; delete the standalone AlignTraceback
  (line 10); feed `P_ln` (the SamplePaths entry for `(l,n)`) to SplitAndAlign.
- Reverse: `φ^ik ← P_ij ∘ P_jk`; `T'' ← {(l,m),(m,n),(m,x),(i,k)}` with `P'` gaining `φ^ik`.

Four things to check, all pass:

1. **Forward — no double-count of `ψ_ln`.** Currently `ψ_ln` is lifted once
   (standalone AlignTraceback, density discarded) and fed to SplitAndAlign. After
   the fix it is lifted once *inside* SamplePaths (same `AlignTraceback` semantics,
   density now folded into `p2`) and that same entry `P_ln` is fed to SplitAndAlign.
   So `ψ_ln` is still sampled exactly once; only its density's *bookkeeping* changes
   (discarded → into `p2`). `p2` gains exactly `P(ψ_ln|a_ln)`. ✓ No double-count.

2. **Reverse — `φ_ik` consistency.** Adding `(i,k)` to `T''` makes
   `SampledPathsProb` evaluate `P(φ_ik|a_ik)` on the path `φ_ik = P_ij∘P_jk`. This is
   the **same** `φ_ik` that `h2 = SplitAndAlignProb` already uses as its
   SampleMidpoint input (so the `P(φ_ij,φ_jk|φ_ik)` and `P(φ_ik|a_ik)` factors refer
   to one coherent `φ_ik`). `p1` gains exactly `P(φ_ik|a_ik)`. ✓ Nothing spurious.

3. **Correct denominator/numerator placement (NOT swapped).** `p2` is the H-R
   denominator and carries the *forward* proposal density; the forward move lifts the
   *old* target `(l,n)`, so `P(ψ_ln|a_ln)` correctly enters `p2`. `p1` is the H-R
   numerator and carries the *reverse* proposal density; the reverse move lifts the
   *new* target `(i,k)`, so `P(φ_ik|a_ik)` correctly enters `p1`. The "old paths in
   forward `p2`, new paths in reverse `p1`" assignment the question asks about is the
   right one (it is the *general* augmented-MH rule: each direction's density is over
   the auxiliaries that direction samples, evaluated on that direction's current
   state). Swapping them would break DB. ✓

4. **Result.** After the fix,
   `p2 = P(φ_ij|a_ij)P(φ_jk|a_jk)P(φ_jx|a_jx)P(ψ_ln|a_ln)` and
   `p1 = P(ψ_lm|a_lm)P(ψ_mn|a_mn)P(ψ_mx|a_mx)P(φ_ik|a_ik)`, so
   `h = (h2/h1)(p1/p2)(π'/π)` reproduces the Q3 box exactly. ✓

The fix is correct and complete: exactly the two missing terms, no more, no less,
correctly placed.

## Q5 — §4 PruneGraft H-R, and the draft-revert omission: **ERROR-FOUND (in the draft)**

**Target §4 is CORRECT.** PruneGraft is SPRA minus the `(j,x)/(m,x)` realignment:
`x` is not realigned (`a_mx = a_mj ∘ a_jx` deterministic, `a_mj = (a_jl∘a_lm)^T`),
so there is no `(m,x)` path auxiliary and no AlignNodes factor; the midpoint density
is `\samplemidpointpathprob` instead of SplitAndAlign. Repeating the Q1–Q3 argument
with those two factors deleted gives:
```
forward density  = P(φ_ij|a_ij)P(φ_jk|a_jk) · P(ψ_ln|a_ln) · P(ψ_lm,ψ_mn|ψ_ln)
reverse density  = P(ψ_lm|a_lm)P(ψ_mn|a_mn) · P(φ_ik|a_ik) · P(φ_ij,φ_jk|φ_ik)
h = [reverse · π'] / [forward · π]
```
i.e. exactly the target §4 listing (`p2 = P(φ_ij|a_ij)P(φ_jk|a_jk)P(ψ_ln|a_ln)`,
`h1 = P(ψ_lm,ψ_mn|ψ_ln)`, `φ_ik = φ_ij∘φ_jk`,
`p1 = P(ψ_lm|a_lm)P(ψ_mn|a_mn)P(φ_ik|a_ik)`, `h2 = P(φ_ij,φ_jk|φ_ik)`,
`h = (h2/h1)(p1/p2)(π'/π)`). **Confirmed correct.**

**Why the old-branch lifts `P(φ_ij|a_ij)P(φ_jk|a_jk)` (forward) and the new-branch
lifts `P(ψ_lm|a_lm)P(ψ_mn|a_mn)` (reverse) MUST appear** — this is the subtle point
and the answer is yes, they must. The argument is dimensional/involutive, not
operational:

> The augmented chain's acceptance ratio is `g(u'|h')π(h')/[g(u|h)π(h)]`, where `g`
> is the density of **all** randomness the proposal consumes in that direction. The
> *reverse* PruneGraft genuinely draws `(φ_ij, φ_jk)` (by lifting `φ_ik` and
> splitting it via SampleMidpoint). For `Φ` to be a bijective involution, the
> forward auxiliary `u` and the reverse auxiliary `u'` must inhabit the **same**
> space — `u` must therefore *also* contain `(φ_ij, φ_jk)`. Operationally the forward
> move never "uses" `φ_ij, φ_jk` for anything (it merges `a_ij, a_jk` at the
> alignment level), but they are still **forward auxiliaries that must be sampled**,
> with density `P(φ_ij|a_ij)P(φ_jk|a_jk)` in `g(u|h)`. By the mirror argument the
> reverse must carry `(ψ_lm, ψ_mn)` with density `P(ψ_lm|a_lm)P(ψ_mn|a_mn)`.

This is precisely analogous to SPRA, where the forward `p2` carries the old-branch
lifts and the reverse `p1` the new-branch lifts (Q3/Q4). PruneGraft inherits the
identical structure on the `(i,j),(j,k)` / `(l,m),(m,n)` branches.

**Therefore the draft `2026-06-09-prunegraft-path-form-revert.md` is WRONG.** Its
proposed lines (its §2, §4) set only
```
q1  = P(ψ_ln|a_ln),   q2  = P(ψ_lm,ψ_mn|ψ_ln)      [forward]
q1' = P(φ_ik|a_ik),   q2' = P(φ_ij,φ_jk|φ_ik)       [reverse]
h   = (q1' q2')/(q1 q2) · π'/π
```
which **omits** `P(φ_ij|a_ij)P(φ_jk|a_jk)` from the forward density and
`P(ψ_lm|a_lm)P(ψ_mn|a_mn)` from the reverse density. The corrected draft H-R must be
```
h = [ P(ψ_lm|a_lm)P(ψ_mn|a_mn) · P(φ_ik|a_ik) · P(φ_ij,φ_jk|φ_ik) · π' ]
  / [ P(φ_ij|a_ij)P(φ_jk|a_jk) · P(ψ_ln|a_ln) · P(ψ_lm,ψ_mn|ψ_ln) · π  ]
```
i.e. it must add a `SampledPathsProb({(i,j),(j,k)}, …, {φ_ij,φ_jk})` factor to the
reverse numerator's companion and the forward `SamplePaths` must range over
`{(i,j),(j,k),(l,n)}` (not just `{(l,n)}`). Equivalently in the draft's TS sketch
(its §4): `q1 = logSampledPathsProb({(i,j),(j,k),(l,n)}, …)` forward and add
`q1'' = logSampledPathsProb({(l,m),(m,n)}, …)` to the reverse. The draft's
"only `q1`/`q1'`" framing — keeping the target lifts but dropping the merged-branch
lifts — is the error. (The draft's *empirical gate* in its §5 would catch this: the
per-state DB flux test would fail for the draft's reduced H-R and pass only for the
full one. But the algebra already settles it: the reduced H-R breaks DB whenever
`a_ij` or `a_jk` (forward) or `a_lm`/`a_mn` (reverse) carries adjacent ins/del.)

Note the target's `prunegraft-augmented-mh-derivation.md` §3(b) flags the `q1`
inclusion as "unresolved/empirical." It is in fact *resolvable analytically* and the
answer is unambiguous: **all** the per-direction auxiliary lifts (old-branch + target
+ split) belong, by the involution-symmetry argument above. The target document
(`spra-augmented-mh-verification-target.md` §4) gets this right; the derivation
doc's hedge is overcautious but not wrong, and the draft amendment acts on the wrong
(reduced) reading.

## Q6 — DB-breaking asymmetry / double-count / missing Jacobian: **CONFIRMED-CORRECT**

- **No double-count.** Each auxiliary path appears once per direction (Q4.1, Q4.2).
- **No DB-breaking asymmetry.** The forward density is over forward auxiliaries on
  `h`; the reverse density is over reverse auxiliaries on `h'`; the involution pairs
  the *same* 6-tuple (SPRA) / 4-tuple (SPR). The `P(ψ_mx|ψ_lm,ψ_mn)` (forward,
  AlignNodes, profile-conditioned) vs `P(ψ_mx|a_mx)` (reverse, AlignTraceback,
  alignment-conditioned) asymmetry for the *same* path `ψ_mx` is correct and
  intended: they are the two directions' proposal densities for that auxiliary, not
  a mismatch.
- **No missing Jacobian within scope.** Discrete combinatorial state + finite path
  auxiliaries ⇒ unit Jacobian. The **continuous** RJ pieces — the branch-length
  dimension-matching `g:(ℓ_ij,ℓ_jk,ℓ_ln,u_f)↦(ℓ_ik,ℓ_lm,ℓ_mn,u_r)` with
  `|det| = ℓ_ln/ℓ_ik`, and the topology-selection ratio — are applied **outside**
  `prunegraftalign`/`prunegraft` by the kernel (main.tex 3673–3719) and are
  explicitly out of scope for the move's internal `h` (target §0 lines 56–58). Their
  omission from `h` is correct for this derivation's scope. ✓
- **Normalisation.** No normaliser is needed; `g(·|·)` are exact conditional
  proposal densities (each Forward-traceback / AlignTraceback density is
  self-normalising over its support).

No DB-breaking issue found.

---

## Errors

- **ERROR (in the cited draft, not in the target).**
  `doc/proposed-amendments/2026-06-09-prunegraft-path-form-revert.md` proposes a
  PruneGraft H-R that **omits the merged/old-branch path lifts**
  `P(φ_ij|a_ij)P(φ_jk|a_jk)` (forward) and the new-branch lifts
  `P(ψ_lm|a_lm)P(ψ_mn|a_mn)` (reverse), keeping only the target lifts
  `q1=P(ψ_ln|a_ln)` / `q1'=P(φ_ik|a_ik)` and the split densities. This breaks
  detailed balance whenever any of `a_ij, a_jk` (forward) or `a_lm, a_mn` (reverse)
  contains an adjacent insertion/deletion pair (so the lift density ≠ 1). **Corrected
  H-R** (matching the target §4):
  ```
  h = [ P(ψ_lm|a_lm)P(ψ_mn|a_mn) · P(φ_ik|a_ik) · P(φ_ij,φ_jk|φ_ik) · π' ]
    / [ P(φ_ij|a_ij)P(φ_jk|a_jk) · P(ψ_ln|a_ln) · P(ψ_lm,ψ_mn|ψ_ln) · π  ]
  ```
  Concretely: the forward `SamplePaths` must range over `{(i,j),(j,k),(l,n)}` (not
  `{(l,n)}`), and a reverse `SampledPathsProb({(l,m),(m,n)}, …)` factor must be added
  alongside `q1'`. The target document itself does **not** contain this error — its
  §4 already includes the old/new-branch lifts; the error is solely in the draft
  amendment, and Q5 of the target correctly identifies the draft as suspect.

No errors found in the target document's own derivation (§2), claimed omissions
(§2–3), fix (§3), or PruneGraft listing (§4).

## Warnings

- **WARNING (LaTeX/TS naming inconsistency in `\prunegraft`, harmless to the math).**
  In `\prunegraft` (main.tex 3538–3539) the lifted target path is bound to the name
  `\statepath` on line 3538 (`\statepath, q_1 ← \samplepaths(...)`), but line 3539
  passes `\statepath^{(ln)}` to `\samplemidpoint`. These are intended to be the same
  object; the macro names don't match literally. This is a spec typo, not a
  mathematical error (and not in scope for the reviewer to edit — flagged for the
  author's attention only). The TS `PruneGraft` (mcmc.ts 1452–1462) correctly threads
  `sampledPaths.get(l,n)` so the implementation is unaffected.

- **WARNING (scope of the verification).** I verified the *acceptance-ratio algebra*
  of the augmented-MH construction. I did **not** re-derive that the marginal
  alignment-level chain so induced targets `\targetdistribution` (that is the standard
  Tierney/Green result, and `math-review-auxpath-elimination.md` §3 empirically
  confirms scheme-A ≡ scheme-B kernel-equality for the single-branch case). I take
  the marginalisation theorem as given; if the project wants belt-and-suspenders, the
  per-state DB flux test (target's §5 / the draft's §5 gate) on the **full** (not
  reduced) H-R is the right confirmation.

## Style

- **STYLE.** The target's §2 writes the forward map as
  `([a_ij]φ_ij,[a_jk]φ_jk,[a_jx]φ_jx,[a_ln]ψ_lm,ψ_mn) → ([a_ik]φ_ij,φ_jk,…)`. The
  bracket-prefix `[alignment]path` notation is compact but the second tuple reuses
  `φ_ij,φ_jk` with `[a_ik]` attached to `φ_ij` only — readers may misread which
  alignment each path determines. Recommend spelling out
  `a_ik = A(φ_ij∘φ_jk)` once. Purely presentational; the algebra is unambiguous given
  §2's prose.

- **STYLE.** Consider stating explicitly in §4 that, because `φ_jx`/`ψ_mx` are
  *deterministic compositions* in PruneGraft (not sampled), they contribute **no**
  auxiliary density to either side and therefore cancel out of the SPRA→SPR
  reduction. The target implies this ("no (j,x)/(m,x) realignment auxiliary") but a
  one-line "and they contribute no density factor" would forestall the exact mistake
  the draft amendment makes.

---

### Bottom line

The target document is mathematically sound on every point it asserts. Adopt the §3
fix for SPRA and the §4 form for SPR **as written**. Do **not** adopt the reduced
H-R in `2026-06-09-prunegraft-path-form-revert.md`; correct that draft to carry all
four per-direction auxiliary lifts (old-branch, target, and split) before any LaTeX
or TS change lands.
