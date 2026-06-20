# Proposal: `PruneGraftAlignMTM` (v2, amended) — alignment-marginal multiple-try prune-graft-align carrying branch-path auxiliaries

**Status:** v2 proposed 2026-06-19 (IH amended derivation after the v1 `math-review-prunegraftalign-mtm.md`). Awaiting
`math-verifier` v2 review + IH approval before any LaTeX or code edit. v1 review is preserved; v2 review →
`math-review-prunegraftalign-mtm-v2.md`.

## 0. What changed vs v1, and which v1 review findings that resolves

The **goal is the genuinely pendant-marginal move** (v1 review's "option B") — but NOT via the combined
triad⊗pendant marginal `M_z = Σ_{m-attr} P(m-attr|φ_ln)·F(m-attr)` the v1 review recommended. That DP is **O(L³)** when
`l,n` are poorly aligned (big gaps). bali-phy avoids this by **carrying an auxiliary state path on every branch** and
summing out only the *local* pendant alignment; this move mirrors that: carry the attachment-branch paths
`φ_lm,φ_mn` (and `φ_ij,φ_jk`) as auxiliaries (i.e. condition on a sampled midpoint split), and marginalise **only** the
pendant `(m,x)` alignment via `F^z`. That is O(L²).

Three v1-review findings are answered by IH's intended construction (now made explicit):
- **W3 (pendant treated three ways) — RESOLVED.** `φ_jx` is **not** sampled (v1 sampled it then never used it — an
  error). The pendant **path** is never used anywhere; only the pendant **alignment** `a_mx` (and `a_jx`), and `a_mx`
  at the chosen `z⋆` is sampled at the very end as a **conditional decoration whose path is discarded** and which does
  **not** enter the acceptance ratio. So within the MTM the pendant is consistently *marginalised* (`F^z`); there is no
  triple-treatment.
- **E2(a) (missing `(l,n)` source lift `P(φ_ln|a_ln)`) — RESOLVED.** All `z>N` candidates sit on the **same** `l–n`
  branch (N length-tries on one branch); all `z≤N` on the same `i–k` branch. Hence `φ_ln` is invariant (sampled once,
  shared), `P(φ_ln|a_ln)` is candidate-independent and cancels in `ΣW/ΣW̃`. (v1's E2(a) assumed candidates spanned
  different target branches.)

Two v1-review findings need **re-examination against the amended version** (see §3): **E3** (`peeled·F`) and **E2(b)**
(the active-pair `P(φ|a)/h_mid` ratio).

## 1. Primitive signature changes (unchanged from v1)
`AlignNodes, AlignNodesProb, SplitAndAlign, SplitAndAlignProb` each return their pendant Forward total `F` as a final
value (non-consumers destructure-and-ignore with a comment). `AlignNodesProb` additionally returns a Forward
stochastic-traceback path. `PruneGraftAlign` delegates to `PruneGraftAlignMTM` (`N=1` must be bit-identical — regression
test). Notation as v1 §0 (node `j`=`m` reused; `\ell_{mn}` independent; `\ell_{ik}=\ell_{ij}+\ell_{jk}` Mode-1 only).

## 2. The amended move (IH, faithful)

Candidate lists: `N<z\le 2N` on the **same** `l–n` branch, tuples `(\ell_{lm}^z,\ell_{mx}^z,\ell_{mn}^z,q^z)` (all three
lengths explicit; `\ell_{mn}` independent). `1\le z\le N` on the **same** `i–k` branch, tuples
`(\ell_{ij}^z,\ell_{jk}^z,\ell_{jx}^z,q^z)`; `z=1` is the move's starting state (lengths read off the history; only `q^1`
supplied). `q^z` is the caller's length-tuple proposal density.

1. From the original history, sample state paths on the `ij, jk, ln` branches (NO `jx`): `φ_{ij}^1,φ_{jk}^1,φ_{ln}`,
   from `P(φ_{ij}|a_{ij},\ell_{ij})`, `P(φ_{jk}|a_{jk},\ell_{jk})`, etc.
2. Cut `m–x`, detach the pendant; delete `m`(`=j`), composing `φ_{ik}=φ_{ij}^1\circ φ_{jk}^1`, `a_{ik}=a_{ij}\circ a_{jk}`
   (invariant).
3. For each `z>1`, `SplitAndAlign` → `(φ_{ij}^z,φ_{jk}^z,φ_{jx}^z)` (`z\le N`) or `(φ_{lm}^z,φ_{mn}^z,φ_{mx}^z)` (`z>N`),
   plus path-level proposal density `h^z` and Forward total `F^z`. Each path `φ` has `a=StatePathToPairAlign(φ)`.
   **We use only `a_{mx}` and `a_{jx}` — never `φ_{mx}` or `φ_{jx}`** (these are not in `h_mid^z`). For `z>N`,
   `h^z = P(φ_{lm}^z,φ_{mn}^z|φ_{ln},\ell_{lm}^z,\ell_{mn}^z)·P(φ_{mx}^z,a_{mx}^z|φ_{lm}^z,φ_{mn}^z,\ell^z…)`; define
   `h_mid^z :=` the first factor. For `z\le N`, `h_mid^z := P(φ_{ij}^z,φ_{jk}^z|φ_{ik},\ell_{ij}^z,\ell_{jk}^z)`. For
   `z=1`, `SplitAndAlignProb` → `h^1,F^1`.
4. `H^z` := the history at endpoint `z` **before** sampling the pendant alignment/path. `P(H^z) = [\text{peeled subtree
   likelihoods at each end of the pendant branch}]·F^z` (tree prior factored in, accounting for the `\ell`'s).
5. **Forward weight (`z>N`):** joint prob of `H^z` AND auxiliaries-conditional-on-`H^z`, over the proposal prob of
   generating the auxiliary-augmented state from the start. Pendant state path **excluded**; `F^z` used (not `h^z`);
   attachment-branch state paths **included** (they fix the profile at `m`/`j`):
   ```
   w_z = P(H^z) · P(φ_{ik}|a_{ik},\ell_{ik}) · P(φ_{lm}^z|a_{lm}^z,\ell_{lm}) · P(φ_{mn}^z|a_{mn}^z,\ell_{mn})
       / ( q^z · h_mid^z ).
   ```
   `P(φ_{ij}^1,φ_{jk}^1|a_{ij},\ell^1)` (node-`j` midpoint-sampling prob) cancels num/denom (deleted midpoint: its
   endpoint conditional-marginal IS its proposal).
6. Select `z⋆\sim w_z/Σ_{z>N}w_z`; MTM acceptance from the reverse weights `\widetilde w_z` (`z\le N`, `z=1`=home) the
   usual way; then sample the pendant `(m,x)` alignment at `z⋆` from its conditional (path discarded).

**IH's correctness argument (unchanged):** every move ends with the same four auxiliaries
`(φ_{ij},φ_{jk},φ_{lm},φ_{mn})` ⇒ proper involution; two cancel (proposal density = conditional density); the lengths
`(\ell_{ij},\ell_{jk},\ell_{lm},\ell_{mn})` enter via `q^z` (proposal) and `P(H^z)` (target). "MTM, summed over the
pendant alignment, with four extra branch-path auxiliaries." Conjectured to extend to per-branch clock rates as
auxiliaries.

## 3. The two re-examination points (math-verifier v2 focus)

**E3-redux — is `peeled·F^z` the pendant-marginal once the TREE PRIOR is included?** The v1 review proved bare `F`
overshoots the true pendant-marginal by a constant ~1.2 nat on the keystone fixture, because `F` (the JOINT pair-HMM
Forward total) carries the pendant pair-HMM's own ancestor `\rootlengthprob(\len_m)`. **But** `\secref{likelihood}`
(`main.tex` 810–827, `marginallengthprob` denominator `∏_n marginallengthprob^{\deg(n)-1}`) charges the equilibrium
length factor for an INTERNAL node exactly once net, removing per-branch over-counts. Node `m` has degree 3; the
question is whether the tree-prior denominator at `m`, included in `P(H^z)` ("tree prior factored in"), **exactly
cancels** `F^z`'s spurious `\rootlengthprob(\len_m)`, so that `peeled·F^z = Σ_{a_mx}π(H^z,a_mx)`. Conjecture: yes — the
v1 keystone compared *bare* `F` to the marginal WITHOUT the tree-prior denominator, which is exactly the missing factor.
Must be shown to machine precision on an enumerable fixture (Mode 1 AND the Mode-2 independent-`\ell_{mn}` case), since
this is the linchpin the v1 review (and the agent earlier) got wrong.

**E2(b)-redux — is the active-pair `P(φ_{lm}|a_{lm})P(φ_{mn}|a_{mn})/h_mid^z` a valid contribution?** The v1 review
called this an invalid ratio of an alignment-conditioned lift over a path-conditioned (`φ_ln`-fibre) `h_mid`. **However,
this exact ratio appears in PGA's own validated Hastings ratio**: v1 review's E1 box has `P(φ_{lm}|a_{lm})P(φ_{mn}|a_{mn})`
in `p_1` (reverse proposal, numerator) and `P(φ_{lm},φ_{mn}|φ_{ln})` in `h_1` (forward proposal, denominator) — opposite
directions of a *valid* ratio. The move carries all four paths as auxiliaries and the involution `\matchedrev` swaps the
active/inactive pair, so the per-candidate weight should be re-derived as the matched-reverse forward/reverse **proposal**
ratio (× target ratio), in PGAG's "full `\Bprime` on both sides" stay-stratum form (v1 review W4), NOT as a
within-candidate target÷proposal sub-ratio. Question for v2: under that correct matched-reverse bookkeeping, does `w_z`
reduce to IH's expression (with `h_mid^z` in the forward proposal and the inactive pair cancelling), and is it
detailed-balance-exact? Re-examine specifically whether the `φ_ln`-fibre support of `h_mid` and the product-measure of
the carried lifts are reconciled by σ-invariance (`φ_{lm}\circ φ_{mn}=φ_{ln}` preserved, glossary 419; spec 3109–3147)
given that all `z>N` share the one invariant `φ_ln`.

## 3b. Clarifications correcting the v2-review's two misreadings (IH, 2026-06-19)

The v2 review (`math-review-prunegraftalign-mtm-v2.md`) declared E2(b) and E3 still standing. Both rest on a
misreading; the construction is unchanged, the *interpretation* is corrected here.

**(i) The carried lifts are AUGMENTED-TARGET terms, not reverse-proposal terms.** The framework is augmented-MH (as in
`\secref{alignsubtree}`): the target is `π_aug = π(H)·∏_b P(φ_b|a_b)` over the four adjacent-branch paths. `P(φ_lm|a_lm)`,
`P(φ_mn|a_mn)` are the augmented-target factors (the alignment `a_lm,a_mn` is part of `H`; the auxiliary augmentation
draws the path conditioned on it) → numerator. The **forward** proposal of `(φ_lm,φ_mn)` is `h_mid^z` → denominator. The
old paths `(φ_ij¹,φ_jk¹)` are re-sampled at step 1 (forward proposal, density `h_mid¹`) AND carried at the endpoint
(augmented target, same density, no endpoint evidence) → they cancel **within** `w_z`. So `w_z` IS `π_aug/q^F` with the
lifts on the correct (target) side. The v2 review collapsed to the alignment-level target and assigned the lifts to PGA's
reverse `p_1`; in the augmented framing they are target factors. (The review itself conceded the two framings coincide
for single-try PGA; the claim that they diverge for this MTM is the error.)

**(ii) "peeled" = rest-of-tree INDEL + length only; substitution is already in `F`.** `F`'s Felsenstein profiles
`seqm = logHistoryRootPSWM(hm,m)` and `seqx` already carry the **substitution** likelihood of the entire rest of the
tree. So `peeled` must NOT re-count substitution; it counts only the indels on the non-pendant branches and the columns
not aligned to any `l`/`n` residue, plus the length bookkeeping. The v2 brute force tested `peeled = logTarget(hm)`
(substitution + indel) → it double-counts substitution, hence its 1.65–6.48-nat miss. The required
`peeled = marg − F = −1.20014` on the keystone fixture is that indel+length residual, NOT a Felsenstein-scale subtree
likelihood.

These two corrections turn the v2 verdict into two **numerical** questions (§4), to be settled by computation, not by
the framing argument the review used.

## 3c. Refinement: the per-candidate target is the FULL pendant-marginal, not `peeled·F` (IH, 2026-06-19)

Two further observations close the `P(H^z)` question:

1. **The truly-far rest-of-tree cancels.** `peeled` (indel + length on branches NOT incident to `m` and NOT the
   home/target `i–k`/`l–n` branches) is identical for every candidate (the move only edits the `m`-attachment region),
   so it factors out of `Σ_{z>N}W_z` and `Σ_{z≤N}W̃_z` as the same constant and cancels in selection AND acceptance.
   ⇒ whether `peeled·F=marg` is **moot**; `peeled`'s value never enters. (Dissolves the v2 E3 dispute.)
2. **But `peeled·F` is the wrong per-candidate factor anyway**, because it drops the `l–m–n` columns that carry an `l`
   or `n` residue but a **gap in `m`** (deletions on `l→m`, insertions on `m→n`). Those columns are candidate-dependent
   (they move with the sampled `(φ_lm^z,φ_mn^z)`), are absent from `F^z` (gap in `m` ⇒ not in `seqm`), and are inside the
   edited region (not in the cancelling far-`peeled`). They MUST enter the per-candidate weight.

⇒ **Correct statement:** the per-candidate target factor is the **exact pendant-marginal** of the candidate history,
`P(H^z) = Σ_{a_mx} π(H^z,a_mx)`, evaluated over ALL `l–m–n` columns (Felsenstein on the `m`-gap columns included; pendant
summed via `F`). NOT `peeled·F`. The far-`peeled` cancels and need not be computed. This is precisely the `marg(H'_b)`
that the validated `gibbsSPRMove` weight `(★) = marg·ℓ/(p_2·h_mid)` already evaluates — so the per-candidate *marginal*
agrees with the validated move; `PruneGraftAlignMTM` adds the explicit `(ℓ_lm,ℓ_mn,ℓ_mx)` length-tuple MTM and the
augmented branch-path auxiliaries on top of that same marginal.

**Status of the v2 review after §3b+§3c:** E3 dissolved (peeled cancels; and the real factor is the full marginal, which
includes the m-gap columns). E2(b) framing corrected (augmented target). The single remaining bookkeeping item is the
home/target lift `φ_ik`/`φ_ln` cross-block residual — settled, like everything else, by per-state DB.

## 4. Identities that MUST hold (implementation gate)
1. `peeled·F^z` (tree prior incl.) `= Σ_{a_mx} π(H^z,a_mx)` — machine precision, enumerable fixture, Mode 1 + Mode 2.
   **VERIFIED** by the v3 reviewer to ≤3.6e−15 (E3-redux RESOLVED).
2. The `w_z` MTM is detailed-balance-exact (matched-reverse, four path auxiliaries, two cancel) — per-state DB test.
   **VERIFIED at single-try (k=1)** — see §6.
3. ~~`N=1` ⇒ PGA bit-identical~~ — **RETRACTED as a gate (IH, 2026-06-19).** `w_z` is a *different* augmentation
   of the same `π` than PGA/(★) (path-lifts in the TARGET `π_aug=π·∏P(φ_b|a_b)` + refreshed each move, vs PGA's
   paths-as-proposal); two valid kernels with the same stationary `π` legitimately give different acceptance ratios.
   `N=1≠PGA` (the v3 reviewer's 0.064-nat gap) is the expected two-kernels-same-`π` difference, NOT a defect.  The
   criterion-free arbiter is §6's per-state DB *flux* test, which has no PGA reference.
4. Clock-rate scalar auxiliaries preserve the structure AND every candidate `H^z` re-keys per-branch rates consistently
   (v1 review W5; memory `mode2-mode1-topology-move-corruption`).

## 6. VERDICT — per-state DB confirms `w_z` is detailed-balance-exact (IH right; v3 E2(b) refuted) — 2026-06-19

The v3 review's E2(b) ("the product-lift `P(φ_lm|a_lm)P(φ_mn|a_mn)` vs fibre `P(φ_ln|a_ln)·h_mid` are different base
measures ⇒ `w_z` not DB-exact") was settled by **direct per-state detailed-balance**, the criterion-free arbiter that
makes NO PGA reference (`ts/__tests__/_stat_db_pga_mtm_wz.test.ts`).  Single-try (`k=1`) `w_z` move, accept
`min(1, w_fwd/w_rev)` with

```
log w(H'←H) = log π_aug(H') − log T(H→H')
            = [π_marg(H') + L_lm + L_mn + L_ik]  −  [−log ℓ_ln + h_mid] ,
```

i.e. the destination path-lifts in the **target** `π_aug` (carried as the auxiliary refresh density `∏_b P(φ_b|a_b)`),
the pendant marginalised via the keystone (`π_marg = logTarget − logProbAlign`), `P(φ_ln)` **not** re-added, and the
forward proposal density `h_mid` (+offset Jacobian) in the **weight** — exactly the §2 construction.  This single-try
weight ratio equals the augmented-MH refreshment acceptance (the split aux densities land as `h_mid_rev − h_mid_fwd`,
`P(u')/P(u)`).

Result on the non-degenerate adjacent-ins/del fixture (`((A:.4,B:.4)P:.3,C:.6)R`, λ=.25 μ=.30 r=.5, len-5; 80k iter,
seed 20260619, TS reference tier):

| chain | accept | distinct states | adj-ins/del moves | reliable DB pairs | **Max \|log DB-ratio\|** |
|---|---|---|---|---|---|
| PGA control (validates rig) | 33.9% | 2776 | 3100 | 9 | **0.089** |
| `w_z` arbiter | 34.2% | 3372 | 4924 | 11 | **0.079** |

`w_z` flux-balances *as tightly as* the DB-validated PGA control (high-count pairs `|log|` = 0.012, 0.026, 0.031).
Non-vacuous: 4924 moves carried adjacent ins/del (path-lifts `< 1`), the exact regime where `w_z`'s product-lift
differs from the fibre density — DB held anyway.  `w_z` is a *genuinely different* kernel (different accept rate; it
explores MORE states/adjacent moves than PGA), yet same stationary `π`.  ⇒ **path-lifts-in-the-target is correct; the
`fibreVsProduct` term is a legitimate acceptance factor, not a base-measure bug.**

Remaining rigor (not blocking): the test is single-try.  The full MTM (`k>1`) drives *selection* by the same `w_z`
(canonical LLW `w=π_aug/T`, `λ=1/[T(x→y)T(y→x)]`); by the LLW theorem it is exact given the weight is that form,
which `k=1` confirms.  A `k>1` flux test (selection + reference-set bookkeeping) would close it fully — cheap follow-up.

⇒ §5 implementation is UNBLOCKED (math gate met); `N=1`-bit-identical-to-PGA in §1/§5(b) is dropped (see §4.3) —
`PruneGraftAlign` need not be the `N=1` reduction; `w_z` stands on its own DB.

## 5. Implementation order (DEFERRED until §4 verified + IH approves)
(a) four-function `F` exposure + `AlignNodesProb` traceback (code: 2/4 done; +2 `*Prob`; LaTeX `\Return`s propose-first).
(b) `PruneGraftAlignMTM` helper; `PruneGraftAlign` delegates (`N=1` bit-identical). (c) DB + N=1 + identity-1 tests.
(d) wire the Mode-1 & Mode-2 alignment-marginal topology move on it. (e) **remove the alignment-sampling "discard"
moves** (gibbsSPR π/q + derivatives `slicedSlideNodeAlign`, the timeValid MTM slides, spraPendantMtm) from
runners/tests/move-weights/code/spec (propose-first for LaTeX) — only after (a–d) validate, so the kernel is never
without a topology move.
