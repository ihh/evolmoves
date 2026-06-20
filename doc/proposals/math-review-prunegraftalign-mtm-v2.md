# Mathematical Review v2: prunegraftalign-mtm.md (amended)

Reviewer mandate: re-examine, from first principles, whether the **v2-amended**
`PruneGraftAlignMTM` construction (`doc/proposals/prunegraftalign-mtm.md`) is
detailed-balance-exact, focusing on the two findings the author re-opened
(E3-redux, E2(b)-redux) and confirming the two the author claims resolved
(W3, E2(a)).  Everything below is re-derived; I do **not** defer to my v1 review
(`math-review-prunegraftalign-mtm.md`).  All claimed cancellations are expanded
on both sides; the linchpin `peeled·F = marginal` claim is checked by
**brute-force enumeration** against the authoritative TS reference.

Authoritative sources consulted: `doc/tex/main.tex` `\secref{likelihood}`
(810–827, the `\marginallengthprob` length bookkeeping), `\secref{tkfeqmlen}`
(1958–1963), `\secref{tkfjointmatrix}`/`\secref{tkfjoint}` (1974–2018),
`\secref{tkf91condmatrix}` (1928–1951, the joint = cond-WFST × singlet
identity), `\secref{prunegraftalign}` (3296–3389), `\secref{pgag}` (3499–3575),
`\secref{spraPendantMTM}` (3876–3926), `\secref{alignnodes}`/`\secref{splitalign}`
(2914–3033), `\secref{samplemid}` (2838–2882), the augmented-MH foundation
(3067–3147); the keystone `ts/__tests__/_diag_gibbsspr_marginal_keystone.test.ts`;
the **already-validated** marginal-SPR MTM `ts/mcmc.ts:1893–1986`
(`pruneGraftAlignForward`) and `ts/mcmc-runner.ts:2144–2400` (`gibbsSPRMove`,
`enumerateGibbsCandidates`, `gibbsCandidateWeight`, `gibbsHomeWeight`).

---

## Summary

**Verdict: v2 is NOT detailed-balance-exact. The central weight `w_z` is still
mis-specified.**  Of the four v1 findings the author addressed:

- **W3 (pendant treated three ways): genuinely RESOLVED at the level of intent.**
  Not sampling `φ_jx` and drawing `a_mx` only as a post-selection decoration is a
  consistent *design*.  But it forces the augmented target to be the
  **pendant-marginal** `\sum_{a_{mx}}\pi`, which makes E3-redux the load-bearing
  identity — and that identity fails (below).
- **E2(a) (missing `(l,n)` source lift): NOT resolved (over-claimed).** The
  shared-`φ_ln` observation is correct for the *selection probability within the
  `l–n` block*, but it does **not** license dropping `P(φ_ln|a_ln)` from the
  weight: the lift does not cancel in the acceptance ratio `ΣW/ΣW̃` against the
  reverse `i–k` block, which carries a *different* shared lift `P(φ_ik|a_ik)`.
  The validated `gibbsSPR` **retains** `P(φ_ln|a_ln)` per candidate (it is PGA's
  "easily overlooked" factor, `\secref{prunegraftalign}` line 3389); v2 drops it.
- **E3-redux (the linchpin): FALSE — the v1 error STANDS, now confirmed by
  brute-force enumeration.** `peeled·F^z` is **not** `\sum_{a_{mx}}\pi(H^z,a_{mx})`,
  with or without the tree-prior denominator.  On the keystone fixture the
  required `log(peeled)=marg−F=−1.20013582` is **not** any tree-prior length
  factor; the nearest natural "peeled subtrees + tree prior" candidate is off by
  **1.65–6.48 nats**, a *Felsenstein-scale* discrepancy.  The mechanism is a
  **double-count of the rest-of-tree subtree likelihood**: `F` already carries
  the `{rest-of-tree}` conditional likelihood through the root profile
  `seqm = logHistoryRootPSWM(hm,m)` (`ts/mcmc.ts:624,662`), so `logTarget(hm)·F`
  counts that subtree *twice*.  The tree-prior `\marginallengthprob` factor at
  `m` (one `RootLengthProb(len_m)`, ≈ 2.48 nats here) cannot reconcile a
  many-nat Felsenstein double-count.
- **E2(b)-redux: STANDS.** The author is *correct* that the ratio
  `R_active = P(φ_lm|a_lm)P(φ_mn|a_mn)/h_mid` appears in PGA's validated Hastings
  ratio — but it appears there as `q^R/q^F` (reverse proposal ÷ forward
  proposal), i.e. the lifts are the **reverse-proposal density `p_1`**.  In a
  Liu–Liang–Wong importance-weight MTM with `λ=1/[q^F q^R]`, the trial weight is
  `w=π(y)/q^F`; the reverse proposal `q^R=p_1 h_2` **cancels against `λ`** and
  must **not** be written into `w_z`.  v2 puts the `p_1` lifts
  `P(φ_lm|a_lm)P(φ_mn|a_mn)P(φ_ik|a_ik)` in the `w_z` *numerator* (wrong side)
  and omits the `p_2` source lift `P(φ_ln|a_ln)` from the denominator.

**The decisive, constructive fact (settles both substantive points):** the
project **already has** the genuinely pendant-marginal MTM the author wants —
`gibbsSPRMove` (`ts/mcmc-runner.ts:2282`), validated, **O(L²) per candidate**,
**no `peeled·F`, no dropped pendant path**.  Its per-candidate weight is

```
log W_b = logTarget(H'_b) + prior(H'_b) − logProbSampledPaths − logProbSplit + log(ℓ_b)
        = log π(H'_b) + log ℓ_b − log(p_2) − log(h_1),      q^F_b = p_2·h_1   (FULL PGA forward, pendant present)
```

and by the keystone the sampled pendant path `φ_mx` **cancels exactly**, leaving

```
W_b = marg(H'_b) · ℓ_b / ( p_2'·h_mid ),   p_2' = P(φ_ij|a_ij)P(φ_jk|a_jk)P(φ_ln|a_ln)   (★)
```

— the **exact** pendant-marginal weight (bali-phy `pr_sum_out_A`), with
`P(φ_ln|a_ln)` retained.  I verify the cancellation algebraically in §E3-redux.
This `(★)` is what a correct `w_z` must equal; v2's expression does not, on three
independent counts (wrong `peeled·F` target; `p_1` lifts on the wrong side;
missing `p_2'` lift).  The author's stated motivation for the `peeled·F` rewrite
— "the combined marginal `M_z` is O(L³); carry paths to get O(L²)" — is **already
met** by `(★)`: it is one `SplitAndAlign` (one Forward) per candidate, O(L²), and
needs neither a triad-⊗-pendant DP nor `peeled·F`.

Detailed derivations follow.

---

## Errors

### E3-redux — `peeled·F^z` is NOT the pendant marginal, tree prior included (brute-force confirmed)

**Claim under test (v2 §2 step 4, §3, §4 gate 1):** `P(H^z)=[peeled subtree
likelihoods at each end of the pendant branch]·F^z` (`tree prior factored in`)
equals `Σ_{a_{mx}} π(H^z,a_{mx})`, because the tree-prior denominator
`∏_n \marginallengthprob(len_n)^{\deg(n)-1}` at the degree-3 node `m` exactly
cancels `F^z`'s spurious `\rootlengthprob(len_m)`.

**The premise about `F` is half-right; the conclusion is false.**

*What `F` actually carries.* `\secref{tkf91condmatrix}` (1928–1934) states the
joint pair HMM **is** the conditional WFST times the singlet:
`JointPairHMM = CondWFST · \rootlengthprob`.  So
`F = \forwardlikelihood = \rootlengthprob(len_m) · [conditional descendant
Forward]`.  The author is therefore right that `F` injects one factor of the
equilibrium length distribution at the ancestor `m` — matching the
`\secref{likelihood}` bookkeeping note (line 824, "each per-branch joint pair HMM
walk implicitly contributes one factor of `\marginallengthprob(len_{anc})`").
**But `F` *also* carries the entire rest-of-tree conditional likelihood**: in
`\alignnodes` (`\secref{alignnodes}` line 2921, `ts/mcmc.ts:624,662`) the ancestor
profile is `seqm = \rootprofile(history^{(m)}, m) = logHistoryRootPSWM(hm,m)` —
the Felsenstein **conditional** likelihood vector of every leaf below `m`.  `F`
contracts that profile.  So `F` is *not* a pure pendant/indel quantity; it
contains the `{rest-of-tree}` substitution likelihood.

*The double-count.* `peeled = logTarget(hm)` (the peeled subtree's own target)
**also** contains the rest-of-tree likelihood, but as the *marginal* column
probability `\columnprob = Σ_ω π_ω E(root,ω)` (`\secref{felsenstein}` line 866).
Forming `peeled · F` therefore counts the rest-of-tree subtree **twice** — once
marginally (in `peeled`), once conditionally (in `F`).  No single
`\marginallengthprob` factor repairs that.

*Numerical proof (brute force, no enumeration of the keystone identity needed).*
On the keystone 3-leaf fixture (`A:011, B:010, x:01`, internal `m`, params
`λ=0.15,μ=0.18,r=0.2`) I enumerated **all 10 pendant pairwise alignments** `a_mx`
of `(len_m=3)×(len_x=2)`, built each full history via `AddBranch`, and
`logSumExp`'d `makeTKFLogLikelihood` (TS reference tier, `EVOLMOVES_DISABLE_WASM=1`):

```
Σ_{a_mx} π(H^z, a_mx)  (brute force)  = −10.91237543
keystone marginal logTarget − logProbAlign = −10.91237543   (Δ = 0.0e0, identical)
F = getLogForward                            =  −9.71224  (≈, sample-independent)
required  log(peeled) = marg − F             =  −1.20013582
```

The unique `log(peeled)` that makes `peeled·F = marg` is `−1.20013582`.  But:

| candidate "peeled" (φ_mx-independent, from hm/hx + tree prior)        | log(peeled) | (peeled·F) − marg |
|----------------------------------------------------------------------|------------:|------------------:|
| `logTarget(hm)+logTarget(hx)`                                         |   −7.676167 |       **−6.476** |
| `logTarget(hm)` (lone leaf x ⇒ logTarget(hx)=0)                       |   −7.676167 |       **−6.476** |
| `logTarget(hm) − Mlen(len_m)`  [bump m to deg-3]                      |   −5.192740 |       **−3.993** |
| `logTarget(hm) + Mlen(len_m)`                                         |  −10.159593 |       **−8.959** |
| `logTarget(hm) − Mlen(len_m) − Mlen(len_x)`                           |   −2.852415 |       **−1.652** |

`Mlen(3)=−2.483426`, `Mlen(2)=−2.340325` — the required `−1.200135` is **not**
`±Mlen`, not `±2·Mlen`, not any integer combination.  Every natural
"peeled subtrees + tree prior" candidate is off by a **Felsenstein-scale 1.65–6.48
nats**.  The closest (subtracting *both* node length factors) is still off by
1.65 nats — precisely the rest-of-tree double-count `F` introduces via `seqm`,
which no length factor can absorb.

**Conclusion.** `peeled·F^z = Σ_{a_mx}π` holds **only** if "peeled" is *defined*
as `π(H_mx)/P_joint(φ_mx)` (a target÷pendant-path ratio) — exactly the v1 E3
conclusion — which is **not** "peeled subtree likelihoods, tree prior factored
in."  v2's reframing ("the tree-prior denominator at `m` supplies the missing
factor") is incorrect: the missing factor is a many-nat Felsenstein
reconciliation, not the ≈2.48-nat `\rootlengthprob(len_m)`.  **v2 gate 1 will
FAIL to machine precision on this fixture in both Mode 1 and Mode 2** (the
independent-`ℓ_mn` of Mode 2 only rescales the branch lengths feeding the gapprob
/ Felsenstein; it does not change that `F` carries `seqm`, so the double-count is
mode-independent).

*Why the validated `gibbsSPR` succeeds where `peeled·F` fails (the algebra of
`(★)`).* Keep the pendant path as a genuine auxiliary (do **not** substitute
`peeled·F`).  The keystone is
`marg = π(H'_b)·F / P_joint(φ_mx)` ⇒ `π(H'_b) = marg·P_joint(φ_mx)/F`.  The full
PGA forward proposal is `q^F_b = p_2·h_1 = p_2·h_mid·P(φ_mx|x_m,x_x)
= p_2·h_mid·P_joint(φ_mx)/F`.  Hence

```
W_b = π(H'_b)·ℓ_b / q^F_b
    = [marg·P_joint(φ_mx)/F] · ℓ_b / [p_2·h_mid·P_joint(φ_mx)/F]
    = marg(H'_b)·ℓ_b / (p_2·h_mid).      ← P_joint(φ_mx)/F cancels EXACTLY  (★)
```

The pendant path cancels; the weight is `φ_mx`-independent and equals the exact
pendant marginal.  This needs **no** `peeled·F` and **no** dropped pendant path,
and it is O(L²).  The committed code does exactly this (`ts/mcmc-runner.ts:2144`,
`gibbsCandidateWeight` → `pruneGraftAlignForward`).

---

### E2(b)-redux — the `p_1` lifts are on the wrong side of `w_z`; `R_active` is a `q^R/q^F` factor, not a trial-weight numerator factor

**Claim under test (v2 §3):** because all four branch paths are carried as
auxiliaries and `\matchedrev` swaps the active/inactive pair, and because
`R_active = P(φ_lm|a_lm)P(φ_mn|a_mn)/h_mid` *does* appear in PGA's validated
Hastings ratio, the v2 `w_z` (with `P(φ_lm|a_lm)P(φ_mn|a_mn)P(φ_ik|a_ik)` in the
numerator over `h_mid` in the denominator) is the correct matched-reverse
forward/reverse proposal ratio × target ratio, and is DB-exact.

**The PGA observation is true; the inference is wrong.**  Write PGA's single-move
augmented Hastings ratio (`\secref{prunegraftalign}` 3372–3387) for candidate `z`:

```
h_z = q(ψ,ψ'|H^z)·π(H^z) / [ q(ψ,ψ'|H)·π(H) ],
q(ψ,ψ'|H)   = p_2·h_1  (forward)  = P(φ_ij|a_ij)P(φ_jk|a_jk)P(φ_jx|a_jx)P(φ_ln|a_ln) · P(φ_lm,φ_mn|φ_ln)P(φ_mx|x),
q(ψ,ψ'|H^z) = p_1·h_2  (reverse)  = P(φ_lm|a_lm)P(φ_mn|a_mn)P(φ_mx|a_mx)P(φ_ik|a_ik) · P(φ_ij,φ_jk|φ_ik)P(φ_jx|x).
```

`R_active` is indeed the sub-ratio
`[p_1: P(φ_lm|a_lm)P(φ_mn|a_mn)] / [h_1: P(φ_lm,φ_mn|φ_ln)]` — the **reverse**
proposal lifts over the **forward** proposal midpoint.  Its appearance in `h_z`
is legitimate **because `h_z` is a full two-sided proposal ratio** `q^R/q^F`.

Now pass to the MTM.  Liu–Liang–Wong (`\cite{LiuLiangWong2000}` Thm 1, the basis
of `\secref{pgag}` line 3575) with `λ(x,y)=1/[q(x,y)q(y,x)]` gives the trial
weight `w(x,y)=π(y)·q(y,x)·λ(x,y)=π(y)/q(x,y)`.  The reverse proposal `q(y,x)`
**cancels against the `q(y,x)` in `λ`**.  Concretely, for the augmented state
`x=(H,ψ_home)`, `y=(H^z,ψ'_z)`:

```
w_z = π_aug(y)/q(x,y) = π(H^z) / (p_2·h_1)      ← PGAG's W_b = π(H')/q^F_b, line 3508
```

— **no `p_1` factor, no `h_2` factor**.  The reverse densities `p_1·h_2` live in
the *reference* weights `W̃` (the home stratum, `\secref{pgag}` line 3545,
`q^R_{b*}=p_1 h_2`) and inside `λ`; they are **not** multiplied into the forward
trial weight.  This is exactly the committed structure
(`ts/mcmc-runner.ts:2333–2334` forward `ΣW`; `:2380–2382` reverse home stratum).

**Therefore v2's `w_z` has the `p_1` lifts on the wrong side.**  The correct
pendant-marginal trial weight is `(★)`:
`marg(H^z)·ℓ_ln / (p_2'·h_mid^z)`, with
`p_2' = P(φ_ij|a_ij)P(φ_jk|a_jk)P(φ_ln|a_ln)` and **no** numerator lifts.  v2
instead writes `peeled·F^z·P(φ_ik|a_ik)P(φ_lm^z|a_lm^z)P(φ_mn^z|a_mn^z)/(q^z
h_mid^z)`.  Even granting `peeled·F^z = marg` (it does not, E3-redux), the two
differ by the spurious product `P(φ_ik|a_ik)P(φ_lm|a_lm)P(φ_mn|a_mn)/P(φ_ln|a_ln)
≠ 1` — a candidate-dependent factor that does **not** cancel in `ΣW/ΣW̃`.

*Is v2's `w_z` perhaps a valid weight under the AlignSubtree-style augmented
target `π·∏P(φ_b|a_b)`?*  No.  Under that augmentation the H-R numerator is
`π(H^z)·p_1·h_2` and denominator `π(H)·p_2·h_1` (identical to the PGA H-R above —
the lifts `p_1` are simultaneously "destination-path-lift factors of the
augmented target" and "the reverse proposal"; the two framings coincide).  The
LLW reduction still cancels `p_1·h_2` via `λ`, giving `w_z=π(H^z)/(p_2·h_1)`
again.  There is no consistent `λ`/target pairing in which the **destination**
lifts `P(φ_lm|a_lm)P(φ_mn|a_mn)` survive in the *forward* trial weight: the
forward proposal that generated `(φ_lm,φ_mn)` is `h_mid` (from `φ_ln`), and its
own density — not the destination alignment-lift — is what divides `π` in `w_z`.

**σ-invariance / fibre-support, settled.** v1 worried that `R_active` is a ratio
of densities on different sample spaces (the `φ_ln`-fibre vs the product of two
lift spaces).  Re-examined: this is **not** an obstruction *per se*, because in
the correct two-sided H-R both factors are honest densities in their own
direction (`h_mid` forward on the fibre; `P(φ_lm|a_lm)P(φ_mn|a_mn)` reverse on
the product space), and σ-invariance (`φ_lm∘φ_mn=φ_ln`, spec 3109–3115)
guarantees the forward-sampled `(φ_lm,φ_mn)` lands on the fibre of the *shared*
`φ_ln`, so `h_mid` is a genuine conditional.  The committed `gibbsSPR` carries
exactly these objects and is DB-validated.  So the v1 "different base measure"
framing was **too strong** — the densities are fine.  The actual defect is purely
**bookkeeping**: in an importance-weight MTM the reverse lifts cancel via `λ` and
must not be written into `w_z`.  v2's `w_z` writes them in.  (I therefore
*partially retract* the v1 E2 "invalid RN-derivative" framing in favour of this
sharper statement; the *conclusion* — v2's `w_z` is wrong — is unchanged.)

---

## Warnings

### W1 — E2(a) is over-claimed: `P(φ_ln|a_ln)` must be RETAINED, not cancelled

v2 §0 asserts E2(a) is resolved because "all `z>N` sit on the same `l–n` branch,
so `φ_ln` is shared and `P(φ_ln|a_ln)` cancels in `ΣW/ΣW̃`."  Expanding both
sums: the shared `1/P(φ_ln|a_ln)` factors out of the forward sum `Σ_{z>N}W_z`,
and a *different* shared `1/P(φ_ik|a_ik)` factors out of the reverse sum
`Σ_{z≤N}W̃_z` (the `i–k` block).  In the acceptance ratio
`Σ_{z>N}W_z / Σ_{z≤N}W̃_z` these leave a residual
`P(φ_ik|a_ik)/P(φ_ln|a_ln) ≠ 1`.  So the factor does **not** cancel out of the
acceptance ratio; it cancels only inside the *selection* probability
`w_{z⋆}/Σ_{z>N}w_z`.  The correct weight `(★)` **keeps** `P(φ_ln|a_ln)` in `p_2'`
(it is candidate-dependent across the full reduced-tree candidate set — different
target branches have different `a_ln`), exactly as the validated `gibbsSPR` does
(`pruneGraftAlignForward` samples paths on `{(i,j),(j,k),(j,x),(l,n)}`,
`ts/mcmc.ts:1917–1920`, comment "(l,n) is included so SamplePaths returns the
source target-branch lift `P(φ_ln|a_ln)`").  **Recommendation:** retain the lift;
do not rely on a same-branch cancellation that the two-sided `i–k`/`l–n`
stratification breaks.

### W2 — adopt the validated `gibbsSPR` weight `(★)`; the `peeled·F` rewrite is unnecessary and the `1/q(ℓ_mx)` pendant-length factor is its only genuine addition

The only mathematically novel ingredient v2 needs beyond the committed
`gibbsSPRMove` is the **independent pendant length `ℓ_mx`** resample — which
already has a validated home in `\secref{spraPendantMTM}` (3876–3926): the PGAG
weight times `1/q(ℓ_mx^{(k)})`, with the home stratum carrying the present
`(u_r,ℓ_jx)` and its own `1/q(ℓ_jx)` to make the continuous pendant reversible.
Compose that with `gibbsSPR`'s per-branch marginal weight `(★)` and you get a
DB-exact alignment-marginal offset-and-pendant SPRA **with no `peeled·F` and no
four-path rewrite**.  The independent `ℓ_mn` (Mode-2) likewise rides on
`\secref{spraPendantMTM}`/`\secref{timevalidspr}` Jacobians, not on `peeled·F`.

### W3 — N=1 ⇒ PGA bit-identical FAILS for v2's `w_z` (cheap falsifier)

For `(★)`/`gibbsSPR`, `N=1` is PGA by inspection (the single `l–n` candidate's
`W = π(H')ℓ_ln/q^F` is PGA's forward half; the home stay is PGA's reverse half;
`A=min(1,W/W̃)=min(1,h_PGA)`).  For v2's `w_z` it does **not**: at `N=1`,
`w_{z=2}=peeled·F²·P(φ_ik|a_ik)P(φ_lm²|a_lm²)P(φ_mn²|a_mn²)/(q²h_mid²)` is neither
PGA's `π(H')/q^F` (it substitutes `peeled·F²` for `π` and puts dest lifts in the
numerator) nor equal to it after cancellation (E2(b)).  v2 gate 3 ("N=1
bit-identical to PGA") will fail for the written `w_z` and pass for `(★)`.  This
is the cheapest single falsification: implement `w_z` as written and the
regression breaks.

### W4 — the asymmetric `{z>N}`/`{z≤N}` stratification needs PGAG's "full 𝓑′ on
both sides", with home present in BOTH sums

v2 §2 step 6 selects among `{z>N}` (forward, `l–n` side) and references `{z≤N}`
(reverse, `i–k` side), `z=1`=home.  As in v1 W4, this is presentationally
distinct from PGAG, which sums the **same** `𝓑′` in both `ΣW` and `ΣW̃` with the
home `(i,k)` as a `\stayweight` stratum on *each* side and `b⋆` as its own stay
on the reference side (`\secref{pgag}` 3515–3519, 3574–3575: "omitting either
stay stratum makes the forward and reference sums range over different strata and
breaks the balance").  The validated `gibbsSPRMove` does this correctly
(`ts/mcmc-runner.ts:2318–2334` forward over `B'` incl. home stay via
`gibbsHomeWeight`; `:2372–2395` reference at `h'_{b*}` with home = present state
via `q^R_{b*}` and `b*` = its own stay).  **Recommendation:** rewrite v2's
`2N`-list as PGAG's shared-`B'` form; the `l–n`/`i–k` two-block framing obscures
whether the home stay is double-counted or dropped, and §3's argument does not
establish that the two blocks are the same physical candidate set under the
involution.

### W5 — clock-rate scalar auxiliaries (gate 4): fine under `(★)`, not under v2's `w_z`

As in v1 W5: under the correct PGA/`(★)` weight, per-branch rates `ρ_b` are just
more continuous coordinates of `H^z` (entering `π` via `\secref{ucln}`/`B_b=ρ_b
t_b` and the proposal via `q^z`), with the home stratum carrying the present
rates for reversibility — the `\secref{spraPendantMTM}`/`\secref{timevalidreattach}`
pattern.  A scalar-rate "lift ÷ proposal" is a legitimate importance ratio
(same 1-D base measure), so rates are *less* delicate than paths.  The real
hazard is orthogonal and remains the gating condition: every candidate `H^z` must
**re-key its per-branch `clockRates` slot** consistently (memory
`mode2-mode1-topology-move-corruption`: Mode-1 topology moves that re-topologise
without re-keying rates corrupt state → `deriveBranchLengths` crash).  Record as
a correctness precondition, not a free extension.  Under v2's broken `w_z` the
E2(b) "wrong-side" defect would recur for any rate-lift written into the
numerator.

---

## Style

- **S1.** v2 §2 reuses `j=m` and a `2N`-candidate index, leaving `w_z`'s
  `P(φ_lm^z|a_lm^z)` ambiguous about which node's incident paths are meant for
  `z≤N` vs `z>N`.  Use distinct symbols (e.g. `m_z`) in the derivation.
- **S2.** Name `h_mid^z` consistently with the code/spec: it is `logProbMid`
  (`SampleMidpoint`, `ts/mcmc.ts:1492`; `\samplemid` line 2855,
  `p=p_1 p_2 = P(φ_lm,φ_mn|φ_ln)`).  E2(b) turns on `h_mid` being conditioned on
  the *path* `φ_ln`, which `\samplemid` makes explicit (its input is
  `\strippath(φ_ln)`).
- **S3.** v2 §3's "two cancel, two don't / active-pair importance ratio" framing
  is the source of the wrong-side error.  Replace it with PGAG's `W_b=π(H')/q^F`
  (nothing cancels in the trial weight; `p_1 h_2` is reference/`λ`) plus the
  keystone cancellation `(★)` if the marginal variant is pursued.
- **S4.** v2 §1's four-function Forward-total exposure is unnecessary for `(★)`
  (the committed `gibbsSPR` already returns what it needs); re-scope §1 to the
  `\secref{spraPendantMTM}` `1/q(ℓ_mx)` addition only.

---

## Pointers (for the author)

- The existing **validated** pendant-marginal MTM is `gibbsSPRMove`
  (`ts/mcmc-runner.ts:2282`), weight `(★)`, O(L²), no `peeled·F`.  Add
  `\secref{spraPendantMTM}`'s `1/q(ℓ_mx)` (and Mode-2 `ℓ_mn` Jacobian) to get the
  offset-and-pendant variant; that is the whole job.
- The keystone (`ts/__tests__/_diag_gibbsspr_marginal_keystone.test.ts`) is the
  identity that makes `(★)` exact; my brute-force enumeration over all 10 pendant
  alignments reproduces its marginal to Δ=0 and shows `peeled·F` misses it by
  1.65–6.48 nats.
- Files: `doc/tex/main.tex` `\secref{prunegraftalign}` (3296), `\secref{pgag}`
  (3499), `\secref{spraPendantMTM}` (3876), `\secref{tkf91condmatrix}` (1928, the
  joint=cond·singlet identity that pins what `F` carries), `\secref{likelihood}`
  (810–827); `ts/mcmc.ts:624,662,1893–1986`;
  `ts/mcmc-runner.ts:2144–2400`.

---

## Final verdict

**v2 is NOT detailed-balance-exact as written.**
- **W3** (pendant treated three ways): resolved *as a design intent*, but it
  shifts all the weight onto the pendant-marginal identity.
- **E3-redux** (linchpin): **the v1 error STANDS** — brute-force enumeration shows
  `peeled·F^z ≠ Σ_{a_mx}π`, off by a Felsenstein-scale 1.65–6.48 nats; the
  tree-prior `\marginallengthprob(len_m)` factor (≈2.48 nats) cannot reconcile a
  rest-of-tree *double-count* that `F` carries through `seqm`.  Gate 1 fails,
  both modes.
- **E2(b)-redux**: **STANDS** — `R_active` is real in PGA but as a `q^R/q^F`
  factor; in the LLW MTM the reverse lifts cancel via `λ` and must not be in
  `w_z`.  v2 has the `p_1` lifts on the wrong side and the `p_2` lift `P(φ_ln|
  a_ln)` missing.  (I sharpen, and partially retract, the v1 "different base
  measure" framing: the densities are valid; the defect is bookkeeping.)
- **E2(a)**: over-claimed — `P(φ_ln|a_ln)` does not cancel in the acceptance
  ratio and must be retained, as the validated `gibbsSPR` does.

The move **is** salvageable, and trivially so: the project already ships the
correct O(L²) pendant-marginal MTM (`gibbsSPRMove`, weight `(★)`); the only
missing piece is the `\secref{spraPendantMTM}` `1/q(ℓ_mx)` pendant-length resample
composed onto it.  No `peeled·F`, no four-path rewrite, no dropped pendant path.

Review file: `doc/proposals/math-review-prunegraftalign-mtm-v2.md`.
