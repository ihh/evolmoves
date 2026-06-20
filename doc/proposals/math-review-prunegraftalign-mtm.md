# Mathematical Review: prunegraftalign-mtm.md

Reviewer mandate: find mathematical errors in the detailed-balance / MTM
construction of `PruneGraftAlignMTM` (`doc/proposals/prunegraftalign-mtm.md`).
Everything below is derived from first principles and cross-checked against the
authoritative spec (`doc/tex/main.tex`: `\secref{prunegraftalign}`,
`\secref{pgag}`, `\secref{spraPendantMTM}`, `\secref{alignnodes}`,
`\secref{splitalign}`, `\secref{samplemid}`, `\secref{likelihood}`) and the
committed reference code (`ts/mcmc.ts`, `ts/mcmc-runner.ts`).

Convention used throughout this review (matching the spec and code):
- `P(φ_b | a_b)` denotes the **path-lift conditional** of a path given its own
  alignment, `= pathtransprob(φ_b,M_b) / pairaligngapprob(a_b,…,M_b)`. This is
  the quantity `samplepaths` / `sampledpathsprob` produce and is the thing
  `SampleMidpoint`/`SampleSubtree` lift with. It is **scored against an
  alignment** `a_b`.
- `P(φ_mx | 𝐱_m, 𝐱_x)` denotes the **profile-conditional path posterior**
  `= P_joint(φ_mx) / F`, where `F = forwardlikelihood` is the pendant pair-HMM
  Forward total and `P_joint(φ_mx)` is the joint pair-HMM path probability
  including emissions. This is what `AlignNodes` returns as `h` (alg
  `\alignnodes` line 2927: `h = P(φ | 𝐱_m,𝐱_x)`) and what `logAlignNodesProb`
  returns as `h_1/h_2 = pathprob/forwardlikelihood` (alg `\alignnodesprob`
  lines 2951–2953). **These two conditionals are not equal**:
  `P(φ_mx | 𝐱_m,𝐱_x)` conditions only on the endpoint sequences/profiles and is
  spread over *all* alignments; `P(φ_mx | a_mx)` further conditions on the
  alignment. They differ by `pairaligngapprob(a_mx)/F ≠ 1`. This distinction is
  load-bearing for the cancellation argument and the proposal text conflates the
  two (see Error E2).

---

## Summary

**Verdict: the construction as written is NOT detailed-balance-exact, and the
central importance weight `w_z` (§2 step 5) is mis-specified.** Three genuine
errors (E1–E3, mutually reinforcing), plus five warnings flagging the
identities/conditions an implementation must satisfy. The move *is* salvageable —
two self-consistent corrected weights are in W1, and one of them (the non-marginal
PGAG+pendant form) is already implemented and validated in the code. Concretely:

- **E1 (importance-weight identity fails).** `w_z = P(H^z)·P(φ_ik|a_ik)·
  P(φ_lm^z|a_lm^z)·P(φ_mn^z|a_mn^z)/(q^z·h_mid^z)` is *not* the LLW
  `π_aug/q^F` weight for the stated collapsed target `π_aug = π_marg(H)·∏_4
  P(φ_b|a_b)`. With `P(H^z)=peeled·F^z` the pendant-marginal factor `F^z` and
  the active-pair lift factors are mutually inconsistent: the keystone identity
  that makes `π_marg` exact is `π_marg = π(H_mx)/P_joint(φ_mx)` (target ÷ pendant
  **path-joint**), **not** `peeled·F` (Error E3), and the active-pair lifts that
  the proposal keeps are scored against `a_lm,a_mn` (alignments) whereas the
  proposal density that actually generated `φ_lm,φ_mn` is `h_mid` conditioned on
  `φ_ln` — these do not combine into a single path-lift importance ratio without
  an extra, unaccounted, change-of-conditioning factor.

- **E2 (the `w_z` denominator drops the `(l,n)` source lift, and §2/§3 disagree
  on the merged-branch factor).** Two concrete, falsifiable problems. (a) The
  forward proposal of any candidate samples the source paths on the old branches
  `{(i,j),(j,k),(j,x),(l,n)}`, so `q^F_z` contains the target-branch source lift
  `P(φ_ln^z|a_ln)` (PGA `p_2`, line 3340/3379) — but the proposal's `w_z`
  denominator `q^z·h_mid^z` has **no `P(φ_ln^z|a_ln)`**. PGA's derivation (lines
  3388–3389) explicitly flags this as one of "the two factors easily overlooked";
  the proposal overlooked it. It is candidate-dependent ⇒ does not cancel in
  `ΣW/ΣW̃`. (b) §2's `w_z` carries `P(φ_ik|a_ik)` (merged lift) while §3's `π_aug`
  carries `P(φ_ij|a_ij)P(φ_jk|a_jk)` (split lifts) — internally inconsistent; PGA
  puts the merged lift in `p_1` (target) and the split lifts in `p_2` (proposal),
  and they cancel *across directions* (PGAG `\stayweight`), not within `w_z`. The
  general defect: §3 imports AlignSubtree/PGA's *cross-direction* path-lift
  cancellation into a *within-candidate* weight, where the conditioning objects
  (alignment-lift vs path-conditioned `h_mid`) do not match.

- **E3 (the §4(i) normalisation claim is false as stated).** `P(H^z) =
  [peeled-subtree likelihoods] · F^z` is **not** the pendant-marginal of `π`.
  The keystone (`ts/__tests__/_diag_gibbsspr_marginal_keystone.test.ts`, and the
  gibbs-spr.md keystone note) shows `π_marg(H) = logTarget(H_mx) −
  logAlignNodesProb(φ_mx) = logTarget(H_mx) − logP_joint(φ_mx) + logF`. The
  pendant-branch joint `pairaligngapprob(a_mx)` and the pendant Felsenstein
  columns are part of `logTarget(H_mx)`; dividing by `P_joint(φ_mx)` and
  multiplying by `F` is **not** the same as "peel off the pendant subtree and
  keep `F`". `F` is the *joint* pair-HMM Forward total carrying its own
  root-length normaliser `\rootlengthprob`, which the gibbs-spr.md keystone
  explicitly flags as a ~1.2-nat attachment-dependent offset from the true
  marginal. The peeled-subtree factor does **not** repair this unless it is
  *defined* as `π(H_mx)/P_joint(φ_mx)` — at which point `F^z` must be dropped, not
  multiplied in (Warning W1 gives the corrected weight).

These three are the same defect viewed three ways: the proposal tries to be a
*pendant-marginal* MTM (drop the pendant path from the auxiliaries) **and** keep
PGA's path-lift cancellation machinery, but the marginalisation and the
path-lift cancellation are accomplished by *different* identities that do not
compose the way §2–§3 assert.

**What is correct.** The *topological/involution* skeleton is sound: the
deterministic prune makes `𝓑'` forward/reverse-symmetric (as in PGAG), the
home/`(i,k)` stay-stratum bookkeeping is right, the asymmetric forward(`z>N`)/
reverse(`z≤N`) split with `z=1`=home is a legitimate LLW stratification, and the
independent-`ℓ_mn` + `1/q^z` pendant-length bookkeeping mirrors the already-valid
`\secref{spraPendantMTM}`. The bug is confined to the *weight expression* — and,
crucially, **the committed code does the right thing already** (it uses
`W_b = logTarget(H'_b)/q^F_b` with the **full** `q^F_b = p_2·h_1` including the
pendant lift, `ts/mcmc-runner.ts:2242`, `ts/mcmc.ts:1954–1984`), so the simplest
correct realisation of this move is "PGAG with `q^z` and `1/q^z(ℓ_mx)` added per
`\secref{spraPendantMTM}`", i.e. **without** the `peeled·F` / pendant-marginal
rewrite the proposal introduces. If a genuinely *pendant-marginal* weight is
wanted (the bali-phy `pr_sum_out_A` parity goal of `marginal-spr-restore.md`),
the correct marginal is `M_z = Σ_{m-attr} P(m-attr|φ_ln)·F(m-attr)` — the
combined triad⊗pendant Forward — used as `W_z = π_peeled·M_z·(Jacobian)/(q^z·p_2)`
with the pendant path **fully absent from both** target and proposal (Warning W1).

Detailed derivations follow.

---

## Errors

### E1 — `w_z` (§2 step 5) is not `π_aug / q^F` for the stated augmented target

**Claim under test.** §3 states the augmented target is
`π_aug = π_marg(H)·∏_{b∈{ij,jk,lm,mn}} P(φ_b|a_b)`, and §2 step 5 gives the
forward importance weight (for `z>N`)
```
w_z = P(H^z)·P(φ_ik|a_ik)·P(φ_lm^z|a_lm^z)·P(φ_mn^z|a_mn^z) / ( q^z · h_mid^z ).
```
with the assertion that `P(φ_ij^1,φ_jk^1|a_ij,a_jk)` cancels.

**Anchor: the N=1 case must be PGA, and PGA's weight is known-correct.** From
`\algoref{prunegraftalign}` (lines 3335–3356) and its derivation (lines
3360–3389), the PGA augmented MH ratio is
```
h = [ q(ψ,ψ'|H') · π(H') ] / [ q(ψ,ψ'|H) · π(H) ],
```
with **full** forward / reverse augmented proposal densities
```
q(ψ,ψ'|H)  = P(ψ_ij|a_ij)P(ψ_jk|a_jk)P(ψ_jx|a_jx)P(ψ_ln|a_ln)   ·  P(φ_lm,φ_mn|ψ_ln)·P(φ_mx|𝐱_m,𝐱_x)
              \__________________ p_2 _______________________/        \________________ h_1 ______________/
q(ψ,ψ'|H') = P(φ_lm|a_lm)P(φ_mn|a_mn)P(φ_mx|a_mx)P(φ_ik|a_ik)    ·  P(ψ_ij,ψ_jk|φ_ik)·P(ψ_jx|𝐱_j,𝐱_x)
              \__________________ p_1 _______________________/        \________________ h_2 ______________/
```
and `π(H), π(H')` are the **alignment-level** targets (`\targetdistribution`,
`\secref{likelihood}`; ins/del orderings of *every* branch already summed out).
The LLW importance weight for the forward candidate is `W = π(H')/q^F =
π(H')/(p_2·h_1)` (this is exactly `\algoref{pgag}` line 3538 / `ts/mcmc.ts:2242`,
plus the `ℓ_ln` Jacobian). Note three structural facts that the proposal's `w_z`
violates:

1. **The pendant appears on both sides of `q^F`.** `p_2` contains the source
   pendant lift `P(ψ_jx|a_jx)` and `h_1` contains the destination pendant
   `P(φ_mx|𝐱)`. The proposal's `w_z` has **neither** — it has no `(j,x)`/`(m,x)`
   path factor and uses `F^z` (the pendant Forward total) in `P(H^z)`. So `w_z`
   is a *collapsed* object, not the PGA `π/q^F`.

2. **The target is `π(H')` (alignment-level), not `peeled·F`.** PGA's `W` uses
   the genuine `\targetdistribution(H')`. The proposal substitutes
   `P(H^z)=peeled·F^z`, a different object (Error E3).

3. **The kept lifts are scored against alignments**, `P(φ_lm|a_lm)P(φ_mn|a_mn)`,
   exactly as in `p_1`. But the proposal *also* keeps `h_mid^z =
   P(φ_lm,φ_mn|φ_ln)` in the denominator, which is the `h_1`-side midpoint
   factor scored against the **path** `φ_ln`. In PGA these never sit in the same
   ratio: `p_1` lifts `(φ_lm,φ_mn)` from their alignments (reverse side), while
   `h_1` produces them from `φ_ln` (forward side); they appear in *different*
   directions of the ratio and are each cancelled/retained against their own
   counterpart, never against each other.

**Direct expansion shows the mismatch.** Take the proposal's collapsed target as
*defined* by the keystone (the only definition that makes `π_marg` an exact
marginal of `π`; see E3):
```
π_marg(H^z) = π(H^z_full) / P_joint(φ_mx^z)          ... (KEYSTONE, rearranged)
```
where `H^z_full` is `H^z` with the sampled pendant alignment `a_mx^z` installed
and `P_joint(φ_mx^z)=` the pendant pair-HMM joint path probability. (Equivalently
`π_marg = π(H^z_full)/P_joint = π(H^z_full)/[P(φ_mx|𝐱)·F] = [π(H^z_full)/
P(φ_mx|𝐱)] / F`.) To isolate the `peeled·F` mismatch from the
(separate) E2 issues, take the **most charitable reading of the proposal's own
structure** — a pendant-marginal MTM whose destination factor is
`P(φ_ik|a_ik)P(φ_lm|a_lm)P(φ_mn|a_mn)` and whose forward proposal is
`q^z·(source lifts, pendant excluded)·h_mid^z`:
```
W_z^charitable = π_marg(H^z) · P(φ_ik|a_ik)P(φ_lm|a_lm)P(φ_mn|a_mn)
                 / [ q^z · (source lifts, no pendant) · h_mid^z ].          (†)
```
(This is **not** my recommended weight — that is W1; the truly-correct marginal
form folds the midpoint into `M_z` and has *no* `h_mid^z`, and (†) additionally
still suffers the E2 missing-`P(φ_ln|a_ln)` defect. (†) is only a vehicle to test
the §4(i) `peeled·F` claim in isolation.) Working (†) against the keystone, the
active term is
```
π_marg(H^z) · P(φ_lm^z|a_lm^z)P(φ_mn^z|a_mn^z) / h_mid^z
   = [π(H^z_full)/P_joint(φ_mx^z)] · P(φ_lm^z|a_lm^z)P(φ_mn^z|a_mn^z) / P(φ_lm^z,φ_mn^z|φ_ln).
```
For this to equal the proposal's `w_z = P(H^z)·(…)/ (q^z h_mid^z) = peeled·F^z·
P(φ_lm|a_lm)P(φ_mn|a_mn)P(φ_ik|a_ik)/(q^z h_mid^z)` we would need
```
peeled · F^z · P(φ_ik|a_ik)  =  π(H^z_full) / P_joint(φ_mx^z) · (q^z cancels).
```
i.e. `peeled·F^z = π(H^z_full)/[P_joint(φ_mx^z)·P(φ_ik|a_ik)]`. The right-hand
side is the full target divided by the **pendant path joint** and the
**merged-branch lift**; the left-hand side is "peeled subtrees" times the pendant
**Forward total**. These are equal only if
```
F^z · P_joint(φ_mx^z) · P(φ_ik|a_ik) · peeled  =  π(H^z_full),
```
and since `π(H^z_full)` already contains `pairaligngapprob(a_mx^z)` (NOT
`F^z·P_joint`) on the pendant branch and `pairaligngapprob(a_ik)` (NOT
`P(φ_ik|a_ik)·F`) on the merged branch, the equality fails by the factor
```
[F^z · P_joint(φ_mx^z) / pairaligngapprob(a_mx^z)] · [P(φ_ik|a_ik) · (lift-vs-gapprob)] ≠ 1.
```
The first bracket is `F·P_joint/Σ_{φ:a=a_mx}P_joint(φ) = F·P(φ_mx|𝐱)/1`-type and
is **not** unity. **Conclusion: `w_z` as written is off by an
attachment-dependent, path-dependent factor.** It is neither the PGA `π/q^F`
(which keeps the pendant on both sides) nor a clean pendant-marginal weight
(which would drop `F` and use `π_peeled·M_z`, W1). Because the factor depends on
`φ_mx^z` (which the proposal claims to have integrated out) and on the candidate
`z`, it does **not** cancel in the MTM `ΣW / ΣW̃` ratio.

**The inactive-pair cancellation, in isolation, is correct (answering Q2).** The
*deleted-midpoint* pair `(φ_ij^1,φ_jk^1)` genuinely cancels: the forward proposal
lifts it from `(a_ij,a_jk)` with density `P(φ_ij|a_ij)P(φ_jk|a_jk)` (`samplepaths`,
`p_2`), and the **same** `P(φ_ij|a_ij)P(φ_jk|a_jk)` is the corresponding factor of
the §3 augmented target `π_aug = π_marg·∏_4 P(φ_b|a_b)`. Same alignment-conditioned
object on both sides ⇒ ratio 1 ⇒ cancels. This requires exactly the two conditions
the proposal names (retain the old split as the `z=1` candidate; use the path-lift
conditional). **So Q2's premise — "the inactive pair cancels under those
conditions" — is sound.** The defect is *not* the inactive cancellation; it is (i)
that `π_marg ≠ peeled·F` (E3), and (ii) that the *active* pair does not leave the
clean ratio the proposal writes (E2 — the asymmetry between an
alignment-conditioned lift and a path-conditioned `h_mid` is not a valid importance
ratio). So "the active pair correctly does NOT cancel" is true, but *what it leaves*
is mis-stated.

**Minimal corrected weights** are in Warning W1 (two self-consistent options).

---

### E2 — the active-pair residue in §3 mixes path-conditioned and alignment-conditioned densities

**Claim under test (§3, "Why the inactive pair cancels" / active pair):** the
active pair "are physical, proposed by `h_mid^z` (given `φ_ln`) but targeted by
`P(φ|a)`, leaving the genuine importance ratio
`P(φ_lm^z|a_lm^z)P(φ_mn^z|a_mn^z)/h_mid^z`."

This is the heart of the error and is worth isolating from E1. The asserted
"importance ratio" is
```
R_active = P(φ_lm^z | a_lm^z) · P(φ_mn^z | a_mn^z) / P(φ_lm^z, φ_mn^z | φ_ln).
```
**Numerator and denominator condition on different objects.** The denominator
`P(φ_lm,φ_mn|φ_ln)` (`= h_mid`, `\algoref{samplemid}`/`SampleMidpoint`) is the
triad-HMM split probability **conditioned on the (l,n) path** `φ_ln`. By
`\sigmainvariance` (glossary line 419; spec lines 3109–3115) the composition is
forced: `φ_lm∘φ_mn = φ_ln` on every sample, so `h_mid` is a distribution over
the *m-attribution* of `φ_ln`'s indels — a distribution whose support is
`{(φ_lm,φ_mn): φ_lm∘φ_mn=φ_ln}`. The numerator lifts `P(φ_lm|a_lm)P(φ_mn|a_mn)`
are conditioned on the **alignments** `a_lm=a(φ_lm)`, `a_mn=a(φ_mn)`, with no
constraint tying them to a common `φ_ln`.

For `R_active` to be a legitimate "target/proposal" importance ratio in an MTM,
the **proposal density of the auxiliaries** and the **augmented-target density of
the same auxiliaries** must be over the **same sample space with the same
sigma-algebra**. They are not:
- *Proposal*: `(φ_lm,φ_mn)` are drawn from `h_mid(·|φ_ln)`, supported on the
  composition-fibre of `φ_ln`.
- *Augmented target*: §3 declares the target factor `P(φ_lm|a_lm)P(φ_mn|a_mn)`,
  i.e. two **independent** path-lifts, *not* restricted to any composition fibre,
  and not even guaranteed to compose to a single `φ_ln`.

These are densities w.r.t. different base measures (one on the fibre, one on the
product of two lift spaces). Their ratio is **not** the Radon–Nikodym derivative
the MTM acceptance needs, so the per-candidate weight does not certify detailed
balance. This is exactly why PGA/AlignSubtree do **not** do this: in PGA the
midpoint factor `P(φ_lm,φ_mn|φ_ln)` sits in `h_1` (forward direction) and the
lifts `P(φ_lm|a_lm)P(φ_mn|a_mn)` sit in `p_1` (reverse direction) — they are in
*opposite* directions of the Hastings ratio, each cancelling against the *other
direction's* matched factor, and the augmented state on the destination side is
`(φ_lm,φ_mn,φ_mx,φ_ik)` lifted from alignments (a well-defined product measure),
while the *forward proposal that produced them* is `h_1` (the fibre measure). The
ratio `q(ψ,ψ'|H')/q(ψ,ψ'|H)` is a ratio of **two full augmented proposals over
the same `(ψ,ψ')` space**, which *is* a valid RN derivative. The proposal's `w_z`
instead forms a within-candidate ratio of a *target* factor over a *proposal*
factor that live on different spaces. (See spec lines 3117–3147, which stress
that augmented DB "does not require any `ψ'`-level composition identity" — the
correctness there rests on `\matchedrev` matching *full* forward and reverse
*proposal* densities, not on equating a lift to a midpoint density.)

**Concrete missing factor: the `(l,n)` source lift `P(φ_ln^z|a_ln)`.** Even
granting §3's augmented target verbatim, write out `w_z = π_aug(H^z)/q^F_z` with
the *full* forward proposal `q^F_z` (the PGA `p_2·h_1` for this candidate). The
forward proposal of candidate `z>N` samples the source paths on the **old**
branches `{(i,j),(j,k),(j,x),(l,n)}` — so `q^F_z` contains `P(φ_ln^z|a_ln)` (the
target-branch source lift, PGA `p_2`, `\algoref{prunegraftalign}` line 3340 / line
3379) — and then `h_mid^z = P(φ_lm^z,φ_mn^z|φ_ln^z)`. The proposal's `w_z`
denominator is `q^z·h_mid^z` with **no `P(φ_ln^z|a_ln)` factor**. PGA keeps it
(line 3379, `\prob{\pathset_{ln}|\pairwise_{ln}}` underbraced into `p_2`); the
proposal drops it. Since `φ_ln^z` is the *current* l–n alignment's lift and is
**candidate-dependent** (different target branches have different `a_ln`), this is
not a constant that cancels in `ΣW/ΣW̃`. **This is a concrete, falsifiable
omission**: PGA's own derivation (lines 3388–3389) flags `\prob{\pathset_{ln}|
\pairwise_{ln}}` as one of "the two factors easily overlooked"; the proposal has
overlooked exactly it.

**Second internal inconsistency (§2 vs §3) on the merged branch.** §2 step 5's
`w_z` numerator carries `P(φ_ik|a_ik)` (the *merged* `(i,k)` lift); §3's augmented
target carries `P(φ_ij|a_ij)P(φ_jk|a_jk)` (the *split* lifts). At `H^z` the branch
`(i,k)` exists and `(i,j),(j,k)` do not, so the destination lift should be
`P(φ_ik|a_ik)` (matching PGA's `p_1`, line 3385) — making §3's "four adjacent
branch lifts include `(ij),(jk)`" wrong (those are source-side, belong in `q^F`,
not in `π_aug(H^z)`). The two sections disagree on what the merged-branch target
factor is. PGA is unambiguous: destination merged lift `P(φ_ik|a_ik)` in `p_1`
(target side); source split lifts `P(φ_ij|a_ij)P(φ_jk|a_jk)` in `p_2` (proposal
side). The proposal must pick PGA's assignment, after which the "inactive pair
cancels" story changes shape (it is then `P(φ_ij|a_ij)P(φ_jk|a_jk)` in `q^F`
cancelling against the *reverse* move's `h_2 = P(φ_ij,φ_jk|φ_ik)` — the PGAG
`\stayweight` structure — not a within-`w_z` cancellation).

**Corrected statement.** The active pair does **not** reduce to `R_active`. In a
correctly-posed pendant-marginal MTM the midpoint factor `h_mid^z` belongs in the
forward proposal `q^F_z` (denominator of `W_z`) and its *reverse* counterpart
(the midpoint-prob of re-deriving the same split, `\samplemidpointpathprob`)
appears only in the reference/`W̃` weights — never as a same-candidate ratio
against alignment lifts. The lifts `P(φ_lm|a_lm)P(φ_mn|a_mn)` should appear in
`q^F_z` *only if* `φ_lm,φ_mn` were sampled by `samplepaths` from those alignments
(they were not — they were sampled by `SampleMidpoint` from `φ_ln`), so they
should **not** appear at all on the forward side. See W1.

---

### E3 — `P(H^z) = peeled-subtrees · F^z` is not the pendant-marginal of `π`

**Claim under test (§2 step 4, §4 point (i)):** `P(H^z) = [peeled subtree
likelihoods at each end of the pendant branch] · F^z` is exactly the
pendant-alignment-marginalised history target, "with the rest-of-tree/root-length
normalisation that bare `F` omits supplied by the peeled-subtree factor."

**This is refuted by the project's own keystone diagnostic.** The keystone
(`ts/__tests__/_diag_gibbsspr_marginal_keystone.test.ts`, lines 10–17;
`doc/proposals/gibbs-spr.md` §4 lines 90–109) establishes, to 1.8e-15:
```
log π_marg(H) = logTarget(H_mx) − logAlignNodesProb(φ_mx)            (KEYSTONE)
              = logTarget(H_mx) − [ logP_joint(φ_mx) − logF ]
              = logTarget(H_mx) − logP_joint(φ_mx) + logF.
```
Here `logAlignNodesProb = log(h_1/h_2) = log P_joint(φ_mx) − log F`
(`\algoref{alignnodesprob}` lines 2951–2953). So the **true** pendant-marginal is
```
π_marg(H) = π(H_mx) · F / P_joint(φ_mx),
```
i.e. *the full alignment-level target with the pendant branch's*
`pairaligngapprob(a_mx)` *factor removed and replaced by* `F` *(the sum over all
pendant alignments), and the pendant Felsenstein columns likewise integrated*.
Crucially `π(H_mx)` contains the pendant in the form `pairaligngapprob(a_mx,…)`
times the pendant column-likelihoods — **not** in the form `P_joint(φ_mx)`. The
two differ: `P_joint(φ_mx)` is a single *path* probability (one ins/del
ordering), whereas `pairaligngapprob(a_mx)` already sums orderings for the
*alignment* `a_mx`. So `π(H_mx)/P_joint(φ_mx) ≠ peeled-subtrees`: the left side
still carries the pendant-branch's gap-summed factor divided by a single path,
which is a ratio, not a clean "peel."

**Why `peeled·F` cannot be right (independent argument).** I re-ran the keystone
diagnostic; its own numbers settle it. On the 3-leaf internal-`m` fixture, across
3 distinct sampled `φ_mx`:

| `φ_mx`        | `logProbAlign` | `getLogFwd` (=`F`) | `logTarget` | `marg`=lt−lpA |
|---------------|---------------:|-------------------:|------------:|--------------:|
| 0,1,1,3,4     |     −0.449628  |      **−9.712240** |  −11.362004 | **−10.912375**|
| 0,3,1,1,4     |     −2.348603  |      **−9.712240** |  −13.260978 | **−10.912375**|
| 0,1,3,1,4     |     −1.426740  |      **−9.712240** |  −12.339116 | **−10.912375**|

`F = −9.712240` (constant) and the *true* pendant-marginal `marg = −10.912375`
(constant) differ by **exactly 1.200135 nats**, while `logTarget` varies by ~1.9
nats across the alignments (as it must — it depends on `a_mx`) and `marg` is
bit-constant (`spread = 1.78e-15`). So `F` overshoots `π_marg` by ~1.2 nats
*here*; the offset is attachment-dependent (gibbs-spr.md records `−9.71` vs
`−10.91` at a different attachment). **For `peeled·F = π_marg` the peeled factor
must equal `π_marg/F = exp(−1.200135)` here — a number that depends on the
attachment and on the pendant alignment-marginal, i.e. it is precisely
`π(H_mx)/[P_joint(φ_mx)·F]`, NOT "subtree likelihoods."** This is the algebraic
content of E3: the proposal's decomposition relabels `π(H_mx)/P_joint(φ_mx)` (a
target÷path ratio) as "peeled subtrees," which it is not.

The gibbs-spr.md keystone note (lines 103–109) independently records the same
gap: bare `getLogForward` (= `F`, the joint pair-HMM Forward total) `= −9.71` vs
the true marginal `= −10.91`, "a ~1.2-nat attachment-point-dependent offset," and
states explicitly
that recovering the marginal from `F` "needs the rest-of-tree Felsenstein peel —
i.e. essentially `logTarget`." The proposal asserts the peeled-subtree factor
supplies *exactly* this 1.2 nat. **But `F` carries the pendant pair-HMM's own
`\rootlengthprob` root-length normaliser** (`\secref{tkfjoint}`,
`\secref{tkfeqmlen}`; and the `marginallengthprob` denominator bookkeeping of
`\secref{likelihood}` lines 810–827). The full target `π` charges *exactly one*
`\rootlengthprob` for the whole tree (the `∏_n marginallengthprob^{deg(n)-1}`
denominator collapses the per-branch `marginallengthprob`'s to a single root
factor). When you write `peeled·F`, `F` injects an *extra* `\rootlengthprob`
(its joint pair-HMM normaliser) at node `m`/`x` that the genuine marginal does
**not** double-charge. For `peeled·F = π_marg` to hold, "peeled" would have to be
*defined* to cancel that spurious normaliser — i.e. `peeled := π(H_mx)/
[P_joint(φ_mx)·F]·F = π(H_mx)/P_joint(φ_mx)` — which (a) is not "subtree
likelihoods," and (b) makes the product `peeled·F = π(H_mx)·F/P_joint(φ_mx)`,
which is the keystone marginal **only** if `F` is the *same* `F` and is kept,
contradicting the proposal's intent to use `F^z` as a *standalone* marginal.

**Net:** `P(H^z)=peeled·F^z` is at best ill-defined and at worst double-counts
the TKF92 equilibrium length factor by one `\rootlengthprob` per attachment. The
only well-posed exact pendant-marginal available from the existing primitives is
the **combined attachment-marginal DP** `M_z = Σ_{m-attr} P(m-attr|φ_ln)·F(m-attr)`
(the bali-phy `pr_sum_out_A` analogue; `marginal-spr-restore.md` §2 lines 46–63
spells out that this is *not* a bare `F` and that `TriadForwardMatrix` lacks even
a `getLogForward` today). Use `M_z`, with the pendant absent from the proposal —
W1.

---

## Warnings

### W1 — Two self-consistent corrected weights (the move is salvageable)

The construction is fixable; pick **one** of these consistent formulations.
Both are LLW (`\cite{LiuLiangWong2000}` Thm 1) with `λ=1/[q^F q^R]`.

**(A) Non-marginal (recommended; this is what the code already implements).**
Keep the pendant path as a genuine auxiliary, exactly as PGA/PGAG. Then the
per-candidate forward weight is the PGAG weight with the
`\secref{spraPendantMTM}` `1/q` factor for the independent `ℓ_mx`:
```
W_z = π(H^z_full) · J_z / ( p_2^z · h_1^z · q^z(ℓ_lm,ℓ_mn) · q_pen^z(ℓ_mx) ),
```
where `π(H^z_full)=\targetdistribution` (full, with `a_mx^z` installed — **no**
`peeled·F`), `p_2^z·h_1^z = q^F_z` is the *full* PGA forward proposal (pendant
lift present on both sides), `J_z` is the position Jacobian (`ℓ_ln` in Mode 1;
the `\secref{timevalidspr}` factor in Mode 2), and `q^z,q_pen^z` are the
caller's length proposals (with the `\secref{spraPendantMTM}` cancellation if
`q_pen` = the branch-length prior). This has **no** active/inactive cancellation
to get right — it is PGA's weight verbatim, multiplied across candidates. The
"two paths cancel" story (§2 step 5 / §3) is then simply *deleted*; nothing
cancels because nothing is marginalised. **This is `ts/mcmc.ts:1954–1984`
(`pruneGraftAlignForward`) + `ts/mcmc-runner.ts:2238–2243` + the
`\secref{spraPendantMTM}` `1/q(ℓ_mx)` factor; the move already exists as
`gibbsSPRMove`, validated.** The proposal's §1 "four-function Forward-total
exposure" is *not needed* for (A).

**(B) Genuinely pendant-marginal (the `marginal-spr-restore.md` goal).** Drop
the pendant path from the auxiliaries on **both** sides. Then the forward
auxiliaries are only the source lifts on `{(i,j),(j,k),(l,n)}` (no `(j,x)`) plus
the *midpoint* split — and the candidate target is `π_peeled·M_z` where:
```
π_peeled = the target of the reduced history with x removed, evaluated by
           Felsenstein-peeling the m/x ends (this is the genuine rest-of-tree
           factor, NOT F);
M_z      = Σ_{m-attr} P(m-attr|φ_ln) · F_pendant(m-attr)   (combined triad⊗pendant
           Forward total; bali-phy pr_sum_out_A; marginal-spr-restore.md §2).
```
giving
```
W_z = π_peeled(H^z) · M_z · J_z / ( p_2^z · q^z(ℓ_lm,ℓ_mn) · q_pen^z(ℓ_mx) ),
      with p_2^z = P(ψ_ij|a_ij)P(ψ_jk|a_jk)P(ψ_ln|a_ln)   (no (j,x) lift),
```
and **no** `h_mid` factor of any kind in `W_z` (the midpoint split is integrated
into `M_z`, not sampled-then-divided). The active/inactive lift story disappears
here too: there are no per-branch lift ratios, only the marginal `M_z`. Detailed
balance then needs `π_peeled·M_z = π_marg` (the keystone marginal), which is the
identity `marginal-spr-restore.md` §2 step 2 is built to satisfy — but it
requires (i) `TriadForwardMatrix.getLogForward`, (ii) the combined DP, neither of
which exists yet. **The proposal's `peeled·F` is a *broken approximation* to
`π_peeled·M_z`** (it replaces the m-attribution sum by a single sampled
attribution and replaces the pendant marginal by bare `F`).

**Precise identity that MUST hold for (B) to be exact** (record this as the gate
for any implementation):
```
π_peeled(H^z) · M_z  ≡  Σ_{a_mx} π(H^z with a_mx)      (exact pendant + midpoint marginal)
```
to machine precision on an enumerable fixture, for every candidate `z`. If an
implementation uses bare `F` for `M_z`, this identity fails by the measured
~1.2 nat and the MTM is biased.

### W2 — `h^z` (§2 step 3) is mis-stated relative to `SplitAndAlign`

§2 step 3 writes the second factor of `h^z` as
`P(φ_mx^z, a_mx^z | φ_lm^z,φ_mn^z, ℓ…)` — a **joint** of path *and* alignment.
The `SplitAndAlign` return it is identified with (`logProbAlign`,
`ts/mcmc.ts:1497–1499`) is `P(φ_mx | 𝐱_m,𝐱_x) = h_1/h_2 = P_joint(φ_mx)/F`, the
**profile-conditional path posterior** — there is no separate `a_mx` factor;
`a_mx` is a deterministic function of `φ_mx`. The joint `P(φ_mx,a_mx|…)` would be
`P_joint(φ_mx)` (un-normalised by `F`), which is a *different* number. This
mis-identification propagates into the claim (E1/E3) that `F^z` is "used (not
`h^z`)": dropping `P(φ_mx|𝐱)` and using `F` is only the same as "marginalising
the pendant" if `π_marg = π/P_joint·F` (keystone) — which is **not** `peeled·F`.
State `h^z` as `h_mid^z · P(φ_mx^z|𝐱_m,𝐱_x)` to match the code, and then E3
shows the marginalisation does not reduce to `peeled·F`.

### W3 — Involution well-definedness assumes a fact the §3 argument does not supply

§3 asserts the involution "exchanges active/auxiliary roles — well-defined
because both endpoints carry all four [paths]." For the augmented MTM to be a
genuine involution on `(H, four paths)` with unit Jacobian (as PGA is, lines
3361–3373), the four-path tuple at `H^z` must be **the same coordinate set** that
the reverse move samples, with matching base measures. Under formulation (A)
this holds (it is PGA's involution, with the extra continuous `ℓ_mx` made
reversible by the home stratum carrying the present `ℓ_jx`, exactly as
`\secref{spraPendantMTM}` lines 3918–3922). Under formulation (B) there is **no**
pendant path in the coordinates, so the involution is over `(H, φ_lm,φ_mn /
φ_ij,φ_jk)` and the pendant is integrated, not swapped.

**The proposal mixes the two formulations within a single move.** Note that §3's
"four adjacent branch-path lifts" are explicitly `(φ_ij,φ_jk,φ_lm,φ_mn)` — they
**already exclude** the pendant `(j,x)`/`(m,x)`. Yet §2 step 1 *samples*
`φ_jx^1` (a pendant path), step 5 uses `F^z` (pendant *marginalised*), and step 6
*samples the pendant `(m,x)` alignment at `z⋆`* (pendant live again). So within
one move the pendant is treated as (i) a sampled source auxiliary, (ii)
marginalised in the weight, and (iii) a sampled destination auxiliary. These
cannot all be true of a single well-defined augmented target. A correct move must
choose: **(A)** the pendant is a genuine auxiliary on both sides, swapped by the
involution, *nothing cancels*, weight `= π(H_full)/q^F` (PGA/PGAG); or **(B)** the
pendant is integrated out of the augmented target via the combined marginal `M_z`,
*absent from the coordinates*, sampled only as a final non-reversible decoration
that does **not** enter the acceptance ratio (a deterministic-given-`H'`
post-selection draw, like reading off a consensus). The proposal's §2 is neither.

### W4 — §4(iii) "forward/reference strata coincide" needs the home stratum to be a *stay*, as in PGAG — confirm it is not double-counted with the asymmetric split

§4(iii) asks whether the asymmetric split (forward sums `z>N` on the l–n side,
reverse sums `z≤N` on the i–k side, `z=1`=home) is the LLW importance-weight MTM.
The PGAG precedent (lines 3515–3519, 3574–3575) makes the **full** `𝓑'` appear in
*both* `ΣW` and `ΣW̃`, with the home `(i,k)` as a `\stayweight` stay-stratum on
*each* side and the selected branch `b⋆` as its own stay on the reference side.
The proposal's §2 step 6 sums `Σ_{z>N} w_z` (forward) against `Σ_{z≤N} w̃_z`
(reverse) with `z=1` home. **This is a *different* stratification from PGAG**: PGAG
sums the *same* `𝓑'` on both sides; the proposal sums `{z>N}` forward and
`{z≤N}` reverse. For LLW these must be the forward *trial set* and the reverse
*reference set*, and they must be the **same candidate set under the involution**.
Under the deterministic prune the candidate *branches* coincide, but the proposal
has indexed them as two disjoint halves `z≤N` vs `z>N` of a `2N` list, with the
i–k side (`z≤N`) playing "reverse" and the l–n side (`z>N`) playing "forward."
**This needs an explicit statement that `{z≤N}` and `{z>N}` are the *same physical
branch set* re-indexed (so the home `z=1` is the contracted `(i,k)` on both sides),
and that the home stay-stratum is present in *both* sums** — otherwise, as the
PGAG DB paragraph warns (line 3575), "omitting either stay stratum makes the
forward and reference sums range over different strata and breaks the balance."
As written, §2 step 6's `ΣW/ΣW̃` over disjoint halves is *not* obviously the LLW
`Σw(y,x_k)/Σw(x,y_j)` with shared strata; I cannot certify it without that
identification. (This is a presentational gap that may be fine in code — the
committed `gibbsSPRMove`/PGAG do it correctly — but the proposal's `2N`-list
framing obscures it and should be rewritten in PGAG's "full `𝓑'` on both sides"
form.)

### W5 — Clock-rate auxiliaries (§4 vi): the cancellation that fails for paths fails identically for rates

§4(vi) conjectures the "inactive-pair cancels / active-pair importance ratio"
structure survives adding per-branch clock rates `ρ_b` as auxiliaries. **Under
formulation (A) this is fine and trivial**: rates are just more continuous
coordinates of `H^z_full`, entering `π` (via the clock prior `\secref{ucln}` and
the branch-likelihood `B_b=ρ_b·t_b`, `\secref{likelihoodinvariance}`) and `q^z`
(the proposal), with the home stratum carrying the present rates to make them
reversible — exactly the `\secref{spraPendantMTM}`/`\secref{timevalidreattach}`
pattern. **Under formulation (B) (or the proposal's broken hybrid) the same E2
defect recurs**: if a rate is "proposed from a distribution but targeted by its
conditional," you again need the proposal and target to be over the same measure;
a rate "lift conditional" `P(ρ_b|…)` divided by a rate *proposal* `q(ρ_b)` is a
legitimate importance ratio *only* if both are densities on the same space — which
they are for a scalar rate, so rates are actually **less** problematic than paths
(no fibre/measure mismatch). The real risk flagged by the memory note
`mode2-mode1-topology-move-corruption` is **orthogonal and more serious**: a
Mode-1 topology move that re-topologises without re-keying the `clockRates` slot
corrupts state. The math of adding rate auxiliaries is sound *iff* every
candidate `H^z` re-keys its per-branch rates consistently (the inserted node `m`
gets a rate; the merged `(i,k)` edge's rate is well-defined). Record this as a
gating correctness condition, not a free extension.

---

## Style Suggestions

- **S1.** §0/§2 reuse `j` for both the old and new midpoint (`m=j`). This matches
  `\algoref{prunegraftalign}` line 3343 but, combined with the `2N`-candidate
  indexing, makes the `w_z` formula ambiguous about *which* node's incident
  paths `P(φ_lm^z|a_lm^z)` refers to for `z≤N` vs `z>N`. Use distinct symbols in
  the derivation (e.g. `m_z`) even if the implementation reuses the index.

- **S2.** The proposal calls `h_mid^z` "the triad probability returned by
  `SampleMidpoint`/`SampleMidpointProb`." The code object is `logProbMid`
  (`SampleMidpoint`, `ts/mcmc.ts:438,1492`) and `\algoref{samplemid}` line 2855
  (`p=p_1 p_2 = P(φ_lm,φ_mn|φ_ln)`). Name it consistently and cite the algorithm
  line; this matters because E2 turns on `h_mid` being conditioned on the *path*
  `φ_ln`, which the algorithm makes explicit (`StripPath(φ_ln)` input).

- **S3.** §4(ii) "the *active* pair correctly does NOT cancel" — given E2, this
  framing is the source of the bug. Recommend replacing the entire "two cancel,
  two don't" exposition with the PGA derivation (full `q^F`/`q^R`, nothing
  cancels) plus an explicit marginalisation lemma (W1-B identity) if the marginal
  variant is pursued. The cancellation language imports AlignSubtree's
  *cross-direction* path-lift cancellation into a *within-candidate* setting where
  it does not apply.

- **S4.** §1 requires exposing Forward totals from all four `*`/`*Prob`
  functions. Per W1-(A) this is unnecessary; per W1-(B) the needed primitive is
  `TriadForwardMatrix.getLogForward` + the combined DP (`marginal-spr-restore.md`
  §2 lines 58–62), **not** the four-function exposure. Re-scope §1 to whichever
  formulation is chosen.

---

## Pointers (for the author / implementer)

- N=1⇒PGA (§4 v): **holds for formulation (A)** by inspection (the single l–n
  candidate's `W` is PGA's `π(H')·J/q^F`, the home stay is PGA's reverse
  `π(H)·J/q^R`, and `A=min(1, W/W̃)` is PGA's `min(1, h)`). It does **not** hold
  for the proposal's `peeled·F` weight, because at N=1 that weight is not PGA's
  `π(H')/q^F` (it drops the pendant path and substitutes `peeled·F` for `π`). The
  required regression test ("`N=1` bit-identical to PGA") will therefore **fail**
  against the proposal's `w_z` and **pass** against W1-(A). This is a concrete,
  cheap falsification: implement `w_z` as written and the bit-identicality test
  breaks.

- Files: `doc/tex/main.tex` `\secref{prunegraftalign}` (3296), `\secref{pgag}`
  (3499), `\secref{spraPendantMTM}` (3876), `\secref{alignnodes}`/`\secref{splitalign}`
  (2888/2962), `\secref{samplemid}` (2838); `ts/mcmc.ts:641,1477–1500,1893–1986`;
  `ts/mcmc-runner.ts:2238–2243,2282…`; keystone test
  `ts/__tests__/_diag_gibbsspr_marginal_keystone.test.ts`; plan
  `doc/plans/marginal-spr-restore.md` §2.
