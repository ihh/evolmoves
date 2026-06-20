# Mathematical Review v3: prunegraftalign-mtm.md (after §3b clarifications)

Reviewer mandate: re-examine, by **computation**, the two findings I declared
standing in v2 (`math-review-prunegraftalign-mtm-v2.md`) — E3-redux and
E2(b)-redux — against the author's §3b "Clarifications" in
`doc/proposals/prunegraftalign-mtm.md`:

- **Correction 1.** "peeled" is rest-of-tree **indel + length only** (substitution
  is already carried by `F` through the Felsenstein root profile `seqm`); the v2
  brute force tested `peeled = logTarget(hm)` and so double-counted substitution.
- **Correction 2.** The carried lifts are **augmented-target** factors (the
  `\secref{alignsubtree}` framework `\pi_{\rm aug}=\pi\cdot\prod_b\prob{\statepath_b|a_b}`),
  not reverse-proposal factors.

I was explicitly asked to be willing to **retract**, but to settle each point by
computation, not by which framing reads better. I wrote two throw-away `tsx`
diagnostics, ran them against the TS reference tier (`EVOLMOVES_DISABLE_WASM=1`),
and deleted them. Every number below is reproduced from those runs.

Authoritative sources consulted: `doc/tex/main.tex` `\secref{likelihood}`
(810–827, the `\marginallengthprob` length bookkeeping), `\secref{alignsubtree}`
(the augmented-MH foundation 3067–3147; the algorithm 3186–3213),
`\secref{prunegraftalign}` (3318–3389), `\secref{pgag}` (3499–3575),
`\secref{samplemid}` (2838–2882), `\sigmainvariance` (228, 3109–3115, glossary
419); the keystone `ts/__tests__/_diag_gibbsspr_marginal_keystone.test.ts`; the
committed, DB-validated `gibbsSPRMove` / `gibbsCandidateWeight` /
`gibbsHomeWeight` / `pruneGraftAlignForward` (`ts/mcmc-runner.ts:2222–2417`,
`ts/mcmc.ts:1893–1986`); `logHistoryRootPSWM` (`ts/mcmc.ts:624,662`);
`makeTKFLogLikelihoodComponents` / `computeLogIndel` (`ts/mcmc.ts:889–997`).

---

## Summary

The two corrections split cleanly, one each way.

- **E3-redux (Correction 1): RESOLVED — I RETRACT my v2 finding.** The author is
  right. With "peeled" defined as the author specifies — **rest-of-tree gap terms
  + the full-history length denominator, substitution EXCLUDED** — the identity
  `peeled \cdot F = \sum_{a_{mx}}\pi` holds to **machine precision** on the
  keystone fixture and on three further fixtures (including two Mode-2
  independent-`\ell_{mx}` cases). My v2 brute force tested `peeled = logTarget(hm)`,
  which carries the rest-of-tree substitution likelihood *marginally* while `F`
  carries it *conditionally* through `seqm = logHistoryRootPSWM(hm,m)`; that
  double-count is exactly the 1.65–6.48-nat "Felsenstein-scale" gap I reported.
  The gap was an artefact of my test, not of the construction.

- **E2(b)-redux (Correction 2): STANDS — the augmented-target framing does not
  rescue `w_z`.** I settled the "fibre vs product measure" question my v2
  *retracted* (and v1 raised) by direct computation, and v1 was right: the
  augmented-target dest-pair lift `\prob{\statepath^{(lm)}|a_{lm}}\,
  \prob{\statepath^{(mn)}|a_{mn}}` (a **product**-measure object) is **not equal**
  to the forward-proposal density `\prob{\statepath^{(ln)}|a_{ln}}\cdot h_{\rm mid}`
  of the **same** `(\statepath^{(lm)},\statepath^{(mn)})` (a **fibre**-measure
  object). On a non-degenerate fixture the discrepancy is candidate-dependent and
  as large as **6.88 nat**. Consequently `w_z` differs from the validated
  pendant-marginal weight `(\star)` by a **candidate-dependent** factor (not a
  constant), the full MTM acceptance differs by **−0.408 nat**, and **N=1 does not
  reduce to PGA** (off by −0.064 nat). `w_z = \pi_{\rm aug}/q^F` is not a valid
  importance weight because its numerator (`\pi_{\rm aug}`, product-normalised) and
  its denominator (`q^F=p_2'h_{\rm mid}`, fibre-supported) are densities w.r.t.
  **different base measures**.

So one decisive numerical question resolved in the author's favour (Correction 1),
one against (Correction 2). The move is **still not detailed-balance-exact as
written**, but for a *single, sharply localised* reason (the product-vs-fibre lift
substitution), and — importantly — the linchpin `peeled \cdot F` machinery the
author built **is correct** and is now proven exact. The fix is the one I gave in
v2/v1 W1–W2: keep `h_{\rm mid}` (the genuine forward proposal) in the weight rather
than the product lifts, i.e. use `(\star)` (the committed `gibbsSPRMove` weight),
which **already equals `peeled \cdot F \cdot \ell/(p_2'h_{\rm mid})`** after the
keystone cancellation. The author's `peeled \cdot F` and `(\star)` are the same
pendant-marginal; the only divergence is the spurious destination-lift product
`w_z` multiplies on top.

---

## Errors

### E3-redux — `peeled \cdot F = \sum_{a_{mx}}\pi` HOLDS (substitution excluded). **RESOLVED; v2 RETRACTED.**

**What I tested in v2 (and why it was wrong).** v2 enumerated all 10 pendant
alignments, computed `marg = \log\sum_{a_{mx}}\pi = −10.91237543`, `F = −9.71224`,
and the required `\log\,peeled = marg − F = −1.20013582`; then I tried
`peeled = logTarget(hm)`-family candidates and found a 1.65–6.48-nat miss. The
author's §3b(ii) objection is correct: `logTarget(hm)` **includes** the
rest-of-tree substitution (as marginal `\columnprob`s), but `F` **already** carries
that same rest-of-tree substitution **conditionally** — its match emissions
contract the Felsenstein root profile `seqm = logHistoryRootPSWM(hm,m)`
(`ts/mcmc.ts:624`), which *is* the conditional column-likelihood of every leaf
below `m`. So `peeled` must count **no** substitution at all.

**The right "peeled", and the structural derivation.** Write the target
(`\secref{likelihood}` 810–820) as
```
log π(H_mx) = Σ_b log gap(a_b)  −  Σ_n (deg_H n − 1)·Mlen(L_n)  +  Sub_full ,
```
where `gap = pairaligngapprob` (which, as implemented, carries the ancestor
`\rootlengthprob` singlet per branch — `\secref{likelihood}` line 824), the
`Mlen = \marginallengthprob = \rootlengthprob` denominator removes the
over-counts, and `Sub_full` is the whole-tree Felsenstein term. The joint pair HMM
forward total over the pendant `m–x` branch factors as (`\secref{tkf91condmatrix}`
+ the profile contraction)
```
F  =  Mlen(L_m) · Σ_{a_mx} [ gap(a_mx) · exp Sub_full(a_mx) ] ,
```
with `Mlen(L_m)` pulled out because `L_m` is fixed across `a_mx`. The pendant
marginal splits the **candidate-`a_mx`-independent** rest-of-tree gap terms and the
**entire** length denominator out of the sum:
```
marg = Σ_{a_mx} π(H_mx)
     = exp( RESTgap − LenDenom ) · Σ_{a_mx} [ gap(a_mx) · exp Sub_full(a_mx) ] ,
RESTgap  = Σ_{b≠(m,x)} log gap(a_b),     LenDenom = Σ_n (deg_H n − 1)·Mlen(L_n) .
```
Dividing,
```
  log(peeled)  :=  marg − F  =  RESTgap − LenDenom .            (substitution absent;
                                                                 Mlen(L_m) cancels —
                                                                 see below)
```
**No substitution, and no separate `−Mlen(L_m)` correction** — the single
`Mlen(L_m)` that `F` injects is already accounted for inside the full-history
`LenDenom` (node `m` has degree 3, so `LenDenom` charges `2·Mlen(L_m)`, balancing
`F`'s one singlet plus the two non-pendant incident branches' singlets).

**Numerical proof (4 fixtures; TS reference tier).** Computing `peeled = RESTgap −
LenDenom` directly:

| fixture | `\ell_{mx}` | `marg` | `F` | required `marg−F` | `peeled` (RESTgap−LenDenom) | `peeled+F−marg` |
|---|---:|---:|---:|---:|---:|---:|
| keystone (`A:011,B:010,x:01`) | 0.45 | −10.91237543 | −9.71223961 | −1.20013582 | −1.20013582 | **−3.6e−15** |
| keystone, other branch lengths | 0.70 | (matches keystone identity, Δ=1.8e−15) | — | — | — | **−3.6e−15** |
| Mode-2 (independent `\ell_{mx}`) | 0.123 | (Δ keystone=0) | — | — | — | **−1.8e−15** |
| Mode-2 (independent `\ell_{mx}`) | 1.700 | (Δ keystone=0) | — | — | — | **−1.8e−15** |

`marg` was computed two ways and agrees to Δ=0: (i) the keystone identity
`logTarget(H_mx) − logAlignNodesProb(\phi_{mx})`, and (ii) brute force
`\log\sum_{a_{mx}}` over all 10 enumerated pendant alignments — reproducing v2's
`−10.91237543`. **`peeled \cdot F = \sum_{a_{mx}}\pi` to ~1–2 ulp**, in Mode 1 and
in the Mode-2 independent-`\ell` case the gate (§4 identity 1) demands. **v2 gate 1
PASSES.** I retract the v2 E3-redux verdict in full; my "Felsenstein-scale
double-count" was my brute force double-counting, exactly as the author diagnosed.

(For the record, the v2 statement "`peeled·F = marg` holds only if peeled is
*defined* as `π(H_mx)/P_joint(φ_mx)`" was also wrong: `peeled = RESTgap − LenDenom`
is a perfectly ordinary rest-of-tree indel+length quantity — computable from
`makeTKFLogLikelihoodComponents`-style per-branch gap terms plus the full-history
`Mlen` denominator — with no pendant-path ratio anywhere.)

---

### E2(b)-redux — the augmented-target lifts are a PRODUCT measure; the forward proposal is a FIBRE measure; they differ candidate-dependently. **STANDS.**

**Claim under test (§3b(i)).** Under `\pi_{\rm aug}=\pi\cdot\prod_b
\prob{\statepath_b|a_b}` the lifts `\prob{\statepath^{(lm)}|a_{lm}}
\prob{\statepath^{(mn)}|a_{mn}}` are augmented-**target** factors (numerator), the
forward proposal of `(\statepath^{(lm)},\statepath^{(mn)})` is `h_{\rm mid}`
(denominator), the deleted-midpoint paths cancel within `w_z`, and therefore
`w_z = \pi_{\rm aug}(H^z)/q^F_z` has the lifts on the correct (target) side — so my
v2 "wrong side" finding is retracted.

**The framing is internally coherent; the measure is not.** I grant immediately
that `w_z` *can* be read as `\pi_{\rm aug}/q^F` with `\pi_{\rm aug}(H^z,\psi'_z) =
\pi_{\rm marg}(H^z)\cdot\prob{\statepath^{(lm)}|a_{lm}}\prob{\statepath^{(mn)}
|a_{mn}}\prob{\statepath^{(ik)}|a_{ik}}` and `q^F_z = p_2'\cdot h_{\rm mid}`, with
`\pi_{\rm marg} = peeled\cdot F` (now proven). I also confirm numerically the
clean per-candidate algebra
```
log w_z − log (★)_z  =  destLifts_z + P_jx ,
destLifts_z = log[ P(φ_lm^z|a_lm)·P(φ_mn^z|a_mn)·P(φ_ik|a_ik) ],   P_jx = log P(φ_jx|a_jx),
```
to <1e-9, where `(\star)` is the committed `gibbsSPRMove` weight
`\pi(H')\ell/(p_2 h_1)` (= `peeled\cdot F\cdot\ell/(p_2'h_{\rm mid})` after the
keystone cancellation; `gibbsCandidateWeight`, `ts/mcmc-runner.ts:2242`).

**But for `w_z=\pi_{\rm aug}/q^F` to be a valid importance weight, the numerator
and denominator must be densities w.r.t. the SAME dominating measure on the
auxiliary `(\statepath^{(lm)},\statepath^{(mn)})` space.** They are not, and the
gap is exactly the v1 "fibre vs product" concern that v2 retracted as "too strong".
I tested the identity directly:
```
  prodPair  :=  log P(φ_lm|a_lm) + log P(φ_mn|a_mn)        (augmented-target factor)
  fwdPair   :=  log P(φ_ln|a_ln) + log h_mid                (forward density of the SAME
                                                             (φ_lm,φ_mn), via sample-φ_ln-then-split)
```
On a fixture engineered so the path-lifts are **non-trivial** (internal node `j`
given an explicit MSA gap, forcing an adjacent insertion+deletion on `(j,B)` so the
indel ordering is genuinely ambiguous), across three reattachment candidates:
```
  fibreVsProduct = prodPair − fwdPair  =  [ 0.0046 ,  0.1376 ,  6.8758 ]  nat .
```
**Non-zero and candidate-dependent.** `\sigma`-invariance (`\secref{samplemid}`,
3109–3115) guarantees `\statepath^{(lm)}\compose\statepath^{(mn)}=\statepath^{(ln)}`
— i.e. the forward-sampled pair lands on the *composition fibre* of the shared
`\statepath^{(ln)}` — so `P(\statepath^{(ln)}|a_{ln})\cdot h_{\rm mid}` is the
honest joint density of `(\statepath^{(lm)},\statepath^{(mn)})` the forward
produces. The product `P(\statepath^{(lm)}|a_{lm})P(\statepath^{(mn)}|a_{mn})`
treats the two paths as *independent* (it is normalised over the product space, not
the fibre). These coincide only when the lifts are trivial (the degenerate short
fixtures — exactly why the keystone-style all-`*` encoding hid this: with internal
nodes present in every column there are no insertions on any incident branch, every
lift is 1, and `fibreVsProduct ≡ 0` vacuously).

**Consequence 1 — `w_z` is a *different* kernel from the validated `(\star)`, not
the same one in other bookkeeping.** Since `log w_z − log(\star) = destLifts_z +
P_jx` is **candidate-dependent** (measured spread 0.39 nat across candidates: the
`destLifts` term was −0.375, −0.375, −0.767), `w_z \neq (\star)\cdot\text{const}`,
so it does **not** cancel in `\sum W/\sum\widetilde W`. Computing the full MTM
acceptance forward+reverse on the same realised move:
```
  (★):  logΣW_f = −24.5622 ,  logΣW_r = −25.2777 ,  logA = +0.7155
  w_z:  logΣW_f = −25.0400 ,  logΣW_r = −25.3471 ,  logA = +0.3070
  logA_wz − logA_star = −0.408 nat .
```
The `(\star)` kernel is DB-validated; `w_z` gives a materially different
acceptance. (I built `w_z`'s reverse symmetrically, sharing the stay strata with
`(\star)`; no symmetric reverse can fix this, because the defect is the
numerator/denominator base-measure mismatch *within each forward weight*, not the
reverse bookkeeping.)

**Consequence 2 — N=1 does not reduce to PGA (gate 3 fails).** On a fixture with
exactly **one** real candidate (so the MTM is PGA with the home stay), with
non-trivial lifts:
```
  (★) acceptance = +1.9387   (= PGA, by construction)
  w_z acceptance = +1.8748
  difference     = −0.064 nat .
```
`(\star)` reduces to PGA at N=1; `w_z` does not. This is the cheap falsifier
flagged in v1/v2: implement `w_z` as written and the "`N=1` bit-identical to PGA"
regression breaks (here by 0.064 nat; at a state where `\min(1,\cdot)` bites it
changes the accept rate).

**Why the augmented-target reading does not rescue it (the precise statement).**
`\pi_{\rm aug}` marginalises to `\pi` only if `\int \prod_b\prob{\statepath_b|a_b}
\,d\psi = 1` *under the measure the proposal dominates*. Each lift is normalised
over paths consistent with its own alignment under the **counting/product**
measure. But the forward proposal of `(\statepath^{(lm)},\statepath^{(mn)})` is
supported on the **fibre** `\{\statepath^{(lm)}\compose\statepath^{(mn)}=
\statepath^{(ln)}\}`, and `fibreVsProduct\neq 0` is precisely the statement that
the product lift, restricted to / re-expressed on that fibre, is **not** the
forward density. So `w_z=\pi_{\rm aug}/q^F` is `(\star)` times the **uncancelled**
`fibreVsProduct` (plus a merged-vs-split lift term `P(\statepath^{(ik)}|a_{ik}) −
P(\statepath^{(ij)}|a_{ij}) − P(\statepath^{(jk)}|a_{jk})`), both candidate-dependent.
The author's own correctness anchor — the spec's augmented-MH derivation — puts the
lifts in the **proposal** `q` (`\secref{prunegraftalign}` 3377–3389: `p_2` and
`p_1` are *proposal* densities multiplying `\proposal`, not `\targetdistribution`),
and the matched-reverse view (`\secref{alignsubtree}` 3117–3147) is explicit that
"augmented detailed balance … does **not** require any `\pathset'`-level
composition identity" — i.e. it is built on `\matchedrev` matching *full forward
and reverse proposal densities*, never on equating a product lift to a fibre
midpoint density. `w_z` does the latter.

**Net.** The lifts are legitimately augmented-target factors **in the framing**;
the error is that writing them as a **product** of per-branch lifts, while the
forward proposal that generated those paths is the **fibre** density `h_{\rm mid}`,
substitutes one measure for another. The substitution is exactly `fibreVsProduct`,
which is candidate-dependent and uncancelled. **E2(b)-redux STANDS.** (I re-instate
the v1 "different base measure" framing that v2 retracted — v2's retraction was the
error; the densities are genuinely on different base measures, now quantified.)

The remedy is unchanged and trivial: do **not** substitute the product lifts.
Keep `h_{\rm mid}` (the genuine forward proposal) and the **full** `p_2` (pendant
present), i.e. the committed `(\star)` weight `\pi(H')/(p_2 h_1)`. By the keystone
this already equals `peeled\cdot F\cdot\ell/(p_2'h_{\rm mid})` — the exact
pendant-marginal the author wants — with the pendant path cancelling instead of
being product-lifted. The `peeled\cdot F` identity (E3, now proven) is the *correct*
content of the proposal; only the lift substitution is wrong.

---

## Warnings

### W1 — E2(a): the same-branch cancellation is VALID for the length-tries geometry, but does not rescue the move (E2(b) dominates), and the two-block asymmetry still leaves `P(φ_ik|a_ik)/P(φ_ln|a_ln)`

The author's §0 E2(a) resolution is **geometry-specific and, for the author's
actual geometry, sound**: §2 makes all `z>N` candidates **`N` length-tries on the
one chosen `l–n` branch** (not one try per distinct branch as in `gibbsSPR`/PGAG).
So `\statepath^{(ln)}` genuinely *is* sampled once and shared across the `z>N`
forward weights, and `\prob{\statepath^{(ln)}|a_{ln}}` is a common forward factor.
Two caveats remain:

1. It still does not cancel in the **acceptance ratio**. The reverse block (`z≤N`,
   the `i–k` side) shares `\prob{\statepath^{(ik)}|a_{ik}}` instead, so
   `\sum_{z>N}W/\sum_{z≤N}\widetilde W` retains a residual
   `\prob{\statepath^{(ik)}|a_{ik}}/\prob{\statepath^{(ln)}|a_{ln}}\neq 1` (v2 W1).
   The committed `(\star)` avoids this by keeping every lift in `p_2`/`p_1` on its
   own side, where the PGAG `\stayweight` strata match them across directions.

2. It is moot relative to E2(b): the `fibreVsProduct` defect corrupts **each**
   per-candidate weight regardless of whether candidates differ by branch or by
   length, so even granting E2(a) verbatim the move is not DB-exact.

**Recommendation:** retain `\prob{\statepath^{(ln)}|a_{ln}}` per candidate in `p_2`
(as `pruneGraftAlignForward` does, `ts/mcmc.ts:1917–1920`), and drop the product-lift
substitution (W2).

### W2 — adopt `(\star)`; the proven `peeled\cdot F` is its pendant-marginal identity, the lift substitution is the only defect

`(\star) = \pi(H')\ell/(p_2 h_1)` is the committed, validated, O(L²) pendant-marginal
weight, and — by the now-proven E3 identity plus the keystone — it equals
`peeled\cdot F\cdot\ell/(p_2'h_{\rm mid})`. So the author's `peeled\cdot F`
machinery is **correct and already realised**; `(\star)` *is* the
"alignment-marginal carrying branch-path auxiliaries" goal. The only genuinely new
ingredient the proposal needs beyond `gibbsSPRMove` is the independent pendant
length `\ell_{mx}` (and Mode-2 `\ell_{mn}`) resample, which has a validated home in
`\secref{spraPendantMTM}` (the PGAG weight × `1/q(\ell_{mx})`). Compose that onto
`(\star)`; do not introduce the product lifts.

### W3 — `N=1 ⇒ PGA` is the gate to run first

Confirmed by computation: `(\star)` reduces to PGA at N=1; `w_z` does not (−0.064
nat on the tested fixture). This is the cheapest falsifier and should be the first
implementation gate. It passes for `(\star)`/`gibbsSPRMove` and fails for the
written `w_z`.

### W4 — engineer the DB test fixture to have non-trivial lifts

The standard short fixtures (the keystone, `01v10v1`, all-`*` internal encodings)
make **every** path-lift `\prob{\statepath_b|a_b}=1` (internal nodes present in
every column ⇒ no insertions on incident branches ⇒ unique indel ordering), so
`fibreVsProduct\equiv 0` and the defect is invisible. Any per-state DB / weight
test for this move **must** use a fixture with an internal-node MSA gap that forces
an adjacent insertion+deletion on an incident branch (I used internal `j` =
`01-11` with leaf `B` = `011-1`, giving lifts up to −1.14 nat and `fibreVsProduct`
up to 6.88 nat). Otherwise the test is vacuous on exactly the term that
distinguishes `w_z` from `(\star)`.

### W5 — clock-rate scalar auxiliaries: fine under `(\star)`, recur the defect under `w_z`

Unchanged from v2 W5: under `(\star)` per-branch rates are extra continuous
coordinates of `H^z` (into `\pi` via `B_b=\rho_b t_b` and into `q^z`), reversibility
from the home stratum (`\secref{spraPendantMTM}`); a scalar-rate lift÷proposal is a
legitimate 1-D importance ratio (no fibre issue). Under `w_z` any rate-lift written
as a product factor alongside the path lifts inherits the same measure-mismatch
risk. The orthogonal hazard remains: every candidate `H^z` must re-key its
per-branch `clockRates` slot (memory `mode2-mode1-topology-move-corruption`).

---

## Style

- **S1.** §2's `w_z` writes the destination factor as the **product**
  `\prob{\statepath^{(lm)}|a_{lm}}\,\prob{\statepath^{(mn)}|a_{mn}}`. Per E2(b) this
  is the load-bearing error; state the destination-pair density as what the forward
  actually samples, `\prob{\statepath^{(ln)}|a_{ln}}\cdot h_{\rm mid}` (= the
  `\samplemid` density on the fibre), and the product substitution disappears
  together with the bias.
- **S2.** §3b(i) says the deleted-midpoint paths `(\statepath^{(ij)},
  \statepath^{(jk)})` "cancel within `w_z`". They do not: at `H^z` the branches
  `(i,j),(j,k)` do not exist (merged to `(i,k)`), so they appear only in the
  denominator `p_2'` (as the source-side lift), with no numerator partner. What
  *does* happen is the PGAG cross-direction cancellation (their `h_2`-side reverse
  partner), which is the `(\star)` bookkeeping, not a within-`w_z` cancellation.
- **S3.** Name `h_{\rm mid}` as `logProbMid` (`SampleMidpoint`, `ts/mcmc.ts:1492`;
  `\samplemid` 2855, `p=p_1p_2=\prob{\statepath^{(lm)},\statepath^{(mn)}|
  \statepath^{(ln)}}`). E2(b) turns on its being conditioned on the **path**
  `\statepath^{(ln)}` (input `\strippath(\statepath^{(ln)})`), i.e. the fibre.
- **S4.** §1's four-function Forward-total exposure is not needed for `(\star)`
  (the committed `gibbsSPR` already returns what it needs); re-scope to the
  `\secref{spraPendantMTM}` `1/q(\ell_{mx})` addition only (v2 S4).

---

## Final verdict

**v2 (amended) is still NOT detailed-balance-exact as written, but for one reason,
and the central new machinery is correct.**

- **E3-redux (Correction 1): RESOLVED. I RETRACT my v2 finding.** With "peeled" =
  rest-of-tree gap + full-history length denominator, **substitution excluded**,
  `peeled\cdot F = \sum_{a_{mx}}\pi` to machine precision (≤3.6e−15) on the keystone
  and three further fixtures, Mode 1 and Mode 2 (independent `\ell_{mx}`). My v2
  brute force double-counted rest-of-tree substitution (which `F` carries through
  `seqm`), exactly as the author diagnosed. **Gate 1 PASSES.**

- **E2(b)-redux (Correction 2): STANDS.** The augmented-target framing is coherent
  *as a framing*, but `w_z`'s destination factor is a **product** lift
  `\prob{\statepath^{(lm)}|a_{lm}}\prob{\statepath^{(mn)}|a_{mn}}` while the forward
  proposal of those paths is the **fibre** density `\prob{\statepath^{(ln)}|a_{ln}}
  h_{\rm mid}`; these are densities on **different base measures**, differing
  candidate-dependently by `fibreVsProduct = [0.0046, 0.1376, 6.8758]` nat on a
  non-degenerate fixture. Hence `w_z` is **not** `(\star)\cdot\text{const}` (spread
  0.39 nat), the MTM acceptance differs by −0.408 nat, and **N=1 ⇒ PGA fails**
  (−0.064 nat). `w_z=\pi_{\rm aug}/q^F` is not a valid importance weight. I
  **re-instate** the v1 "different base measure" framing that v2 retracted; v2's
  retraction was the mistake, the densities are genuinely on different measures.

- **E2(a): VALID for the author's length-tries geometry, but moot** — `\statepath
  ^{(ln)}` is genuinely shared among the same-branch `z>N` tries, so its lift is a
  common forward factor; it nonetheless leaves `\prob{\statepath^{(ik)}|a_{ik}}/
  \prob{\statepath^{(ln)}|a_{ln}}` in the two-block acceptance ratio, and is
  dominated by E2(b) regardless.

- **N=1 ⇒ PGA: holds for `(\star)`, fails for `w_z`** (computation above).

The move is salvageable with **no new machinery**: the committed `gibbsSPRMove`
weight `(\star) = \pi(H')/(p_2 h_1)` **is** the proven pendant-marginal
`peeled\cdot F\cdot\ell/(p_2'h_{\rm mid})` (the author's E3 identity, now exact),
realised in O(L²) with the pendant path cancelling rather than product-lifted. Add
only the `\secref{spraPendantMTM}` `1/q(\ell_{mx})` (and Mode-2 `\ell_{mn}`)
pendant-length resample. Keep `peeled\cdot F`; drop the product lifts.

Review file: `doc/proposals/math-review-prunegraftalign-mtm-v3.md`.
Diagnostics: two throw-away `ts/__tests__/_scratch_*` tsx tests (TS reference tier,
`EVOLMOVES_DISABLE_WASM=1`), written, run, and deleted; numbers above reproduce
their output.
