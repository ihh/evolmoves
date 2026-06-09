# Math review v2: single-branch `alignBranch` Hastings ratio — adjudicating the prior review vs the author's hypothesis

**Mandate:** the single-branch alignment-resample move (`alignBranch` =
degenerate-peel `AlignSubtree`, `nodesToRealign={u,v}`, root `u`, leaves
`[v]`) should be a Gibbs move over alignments (`logHR ≡ 0` at full band).
Empirically it is not. The prior review (`math-review-alignbranch-hr.md`)
blamed the odds-ratio Forward-DP emission optimisation on un-normalised
Felsenstein CLV profiles. The author disputes this and hypothesises the
real cause is that `AlignNodesProb`/`SplitAndAlignProb` score the **state-
path** density (`SampledMidpointPathProb`) instead of the marginalized
**alignment** density (`SampledMidpointAlignProb`, as `PruneGraft` uses),
leaving an indel-ordering / auxiliary-path residual.

**Method:** read-only trace + throwaway `tsx` probes (now reverted; the
working tree is unchanged except this doc). Probes ran with
`EVOLMOVES_DISABLE_WASM=1` (pure-TS path).

---

## TL;DR verdict

1. **The prior review's *mechanism* is correct.** The non-zero `logHR`
   is exactly the **row-sum distortion of the odds-DP on un-normalised
   profiles**, and nothing else. Proven to machine precision:
   `logHR_current = Δ(a_old) − Δ(a_new)` with the closed form
   ```
   Δ(a) = Σ_{matched cells (i,j) ∈ a}  [ log rowsum(profile_u[i])
                                       + log rowsum(profile_v[j]) ].
   ```
   Max `|logHR − (Δ_old − Δ_new)|` over 800 proposals across two
   internal branches: **7.8e-15 / 4.0e-14**.

2. **The author's hypothesis is WRONG as stated.** The residual is a
   **deterministic function of the two alignments**, *not* of the sampled
   state paths. For every distinct proposed alignment, the residual was
   identical (range `[x,x]`, min == max) across all auxiliary-path draws
   `ψ`. The `pathtransprob` terms **do cancel exactly** (the prior review's
   §2 cancellation is correct; re-derived below). There is **no indel-
   ordering / path-vs-alignment entropy** left in the H-R. So "score the
   alignment density instead of the path density" does not describe the
   bug — the bug survives at the alignment level.

3. **BUT the author's proposed *fix* (use the alignment-marginal density)
   does zero `logHR` — for a reason adjacent to, not identical to, the one
   the author gave.** It works because the alignment-marginal density is
   evaluated with the **direct emission form** (`logPairAlignEmitProb`,
   summing residue emissions per column), which carries **no row-sum
   distortion** — *not* because "marginalising the path" removes an
   indel-ordering term (there is none to remove). Marginalising the path
   while still using the odds-DP would **not** fix it (the odds-DP marginal
   `getLogForward` is itself distorted: §1).

4. **Three-way empirical discriminator — both fixes zero `logHR`:**

   | branch | (a) current | (b) rows-normalised | (c) alignment-density |
   |---|---|---|---|
   | g–e (internal–internal) | maxAbs **0.487**, 30/300 ≠0 | **0.0**, 0/300 | **0.0** (`\|ppRatio−tgtRatio\|≤7e-15`) |
   | e–a (internal–leaf)     | maxAbs **0.519**, 34/300 ≠0 | **0.0**, 0/300 | **0.0** (`\|ppRatio−tgtRatio\|≤3e-14`) |

   Both (b) and (c) zero it. **Relationship:** they are the *same fix*
   viewed two ways. Normalising rows sets every `rowsum = 1`, so `Δ(a) ≡ 0`
   and the odds-DP becomes exact; computing the alignment density directly
   sidesteps the odds-DP entirely, which is where the `rowsum` factor was
   introduced. (b) keeps the odds machinery and removes its precondition
   violation; (c) replaces the distorted estimator with an undistorted one.

5. **One prior-review sub-claim is itself wrong** and should not be carried
   forward: §4's assertion that the *indel*-side accounting is "distorted
   too" because the DP gives `DEL,INS` and `INS,DEL` different weights.
   Those two orderings differ **only by their TKF92 transition
   probabilities** (`transProb = −9.93` vs `−9.21`; `oddsEmit = 0` for
   both — correct), which is a *legitimate* model asymmetry present
   identically in brute-force `pairprob`. The **only** distortion is the
   `rowsum` factor on **matched** cells. Non-match paths are scored
   exactly.

6. **The auxiliary state-path machinery (`SamplePaths`/`logSampledPathsProb`,
   the `p1−p2` term) is NOT the bug and is NOT redundant for `alignBranch`**:
   it cancels cleanly and contributes 0 to the residual. Whether it *can*
   be removed by restructuring `alignBranch` to a direct alignment-Gibbs
   proposal is a real cleanliness question (§5) — but it is orthogonal to
   the defect, and removing it without also removing the odds-DP distortion
   would still leave `logHR ≠ 0`.

---

## 1. The odds factorisation is *not* exact on un-normalised profiles (Probe 1)

The DP convention (`ts/smide.ts:313-360`) asserts the per-path emission
product factorises as
```
pathEmitProb(π) = logDelTotal + logInsTotal + logOddsEmit(π),
```
with `logDelTotal, logInsTotal` path-independent and `oddsEmit(i,j) =
e_M/(e_D·e_I)` per matched cell. This is **exact iff every profile row sums
to 1**. For raw Felsenstein CLVs (`logHistoryRootPSWM`), rows sum to ≪ 1,
and the identity fails **per matched cell**:

```
oddsEmit(i,j) · E_D(i) · E_I(j) = E_M(i,j) · rowsum(X_i) · rowsum(Y_j).
```

Probe 1 (Lx=Ly=2, un-normalised `X`,`Y`) enumerated all paths:

- `getLogForward() = −6.900` vs brute `Σ_paths pairprob = −7.425`
  (Δ = **+0.524** = the marginal is distorted — so a marginal computed
  *through the odds-DP* is wrong even after summing over paths).
- Per path, `[logOddsEmit + logDelTotal + logInsTotal] − logPathEmitProb`
  equals **`Σ_{matched cells} log(rowsum(X_i)·rowsum(Y_j))`** to 12 dp:
  - path with matches (0,0),(1,1): Δ = log(0.65) + log(2.6) = +0.5247 ✓
  - path with single match (1,0): Δ = log(2.0·1.0) = +0.6931 ✓
  - all-indel (no-match) paths: Δ = **0** ✓ (delete/insert un-inflated)

This reproduces the prior review's §4 table and pins the distortion to
matched cells only.

## 2. The single-branch H-R reduces to the alignment-level distortion (algebra + Probe 3)

Tracing the degenerate peel (`AlignSubtree` → `rewindIterDeg`,
`ts/mcmc.ts:1891`): the single-branch move never touches the
triad/midpoint path; it is pure `AlignNodes`. The reported ratio is
```
logHR = (log_h2 − log_h1) + (p1 − p2) + (log π(h') − log π(h)),         (★)
  log_h1 = AlignNodes density of new path φ  = transProb(φ)+oddsEmit(φ) − Z_int
  log_h2 = logAlignNodesProb of old path ψ   = transProb(ψ)+oddsEmit(ψ) − Z_int
  p2     = logProbSampledPathsFwd            = pathTransProb(ψ) − gapProb(a)
  p1     = logSampledPathsProb(postRebuild)  = pathTransProb(φ) − gapProb(a')
```
Same branch length ⇒ same HMM ⇒ `transProb(·) = pathTransProb(·)` and the
profiles are identical between `h` and `h'` (only `a_uv` changed, lengths
fixed) ⇒ `Z_int` cancels. The four transition terms cancel **exactly**:
```
(log_h2 − log_h1) + (p1 − p2) = oddsEmit(ψ) − oddsEmit(φ) + gapProb(a) − gapProb(a').
```
Substituting `oddsEmit(π) = pairEmit(align π) − (logDelTotal+logInsTotal) + Δ(align π)`
(the constant cancels; `Δ` is the §1 row-sum sum over the alignment's
match set):
```
(log_h2 − log_h1) + (p1 − p2) = [pairprob(a) − pairprob(a')] + [Δ(a) − Δ(a')].
```
With the Felsenstein factorisation `π(h) = pairprob_uv(a)·const` (§3
below), `pairprob(a) − pairprob(a') = log π(h)/π(h')`, so **(★) collapses to**
```
logHR = Δ(a) − Δ(a').                                                    (✦)
```

**`Δ` depends only on the alignments' match sets — not on `ψ`, `φ`, or any
indel ordering.** Probe 3 confirmed (✦) to machine precision (max error
≤ 4e-14) AND demonstrated per-alignment determinism: every auxiliary-path
draw producing a given `a'` returned an identical `logHR`. This is the
crux result that refutes the author's "different state-path probabilities"
diagnosis.

## 3. The alignment-density ratio equals the target ratio exactly (Probe 2c)

`pairprob_uv(a) = pairaligngapprob(a)·pairemitprob(a, seq_u, seq_v)`,
computed via `logPairAlignGapProb + logPairAlignEmitProb` on the deleted-
branch profiles. Across 600 proposals on two internal branches,
`log[pairprob(a)/pairprob(a')]` matched `log[π(h)/π(h')]`
(`makeTKFLogLikelihood`) to **≤ 3e-14**. So the single-branch profile
probability is an exact conditional of the full-tree target — Gibbs is
mathematically achievable, confirming prior-review §3.

## 4. Three-way discriminator (Probes 2 + the row-normalise edit)

Fixture: 4-leaf `((a,b)e,(c,d)f)g` TKF92 sim (λ=0.5, μ=0.7, r=0.5),
soft internal CLVs; single-branch `alignBranch` on internal branches.

- **(a) current:** `logHR ≠ 0` exactly when the proposal **changes the
  match set** (e.g. drops a matched column carrying a rowsum < 1). Sizes
  here are small (~0.5) because these CLV rowsums are close to 1; on a
  12-leaf protein with deep internal nodes the CLV rowsums are far smaller
  and there are many matched columns, so `logHR = Σ_matches log(rowsum)`
  accumulates to the reported ≈ −1000. The "exactly 0 for one-hot/leaf
  profiles" and "≈0 for very short sequences" observations are explained:
  one-hot rows sum to 1 (`Δ=0`); short/low-divergence sequences keep the
  match set fixed (`Δ(a)=Δ(a')`).
- **(b) rows row-normalised** (throwaway edit wrapping `logHistoryRootPSWM`
  in both `AlignNodes` and `logAlignNodesProb`): `logHR ≡ 0`, **0/300** on
  both branches. The proposal still explores the same alignments — only the
  rejection vanishes.
- **(c) alignment-density H-R** (`ppRatio + (logπ(h')−logπ(h))`):
  `logHR ≡ 0` because `ppRatio == tgtRatio` (≤ 3e-14).

**Relationship (b)↔(c):** identical fixes. (b) makes `rowsum = 1` so the
odds-DP becomes exact and `Δ ≡ 0`; (c) computes the same emission product
directly (`logPairAlignEmitProb`), never invoking the odds-DP, so it never
acquires `Δ`. Both subsume the row-sum issue; neither needs anything to do
with indel ordering.

## 5. Is the author's restructure correct / sufficient / does it subsume the row-sum issue?

- **(i) Correct?** *Partly.* The conclusion ("use the marginalized
  alignment probability") yields a Gibbs move, so the **fix direction is
  right**. The stated **reason** ("forward and reverse state paths had
  different probabilities") is **wrong** — the path-transition factors
  cancel (§2); the residual is alignment-level, not path-level. The PG
  analogy is also imperfect: PG's `logSampledMidpointAlignProb` is a
  **purely structural** (indel-only, dummy-alphabet `TriadGapBlockMatrix`)
  conditional with **no residue emissions**, valid because the midpoint
  move is **emission-preserving**. `alignBranch` **re-pairs residues**, so
  its alignment density **must include emissions** (`logPairAlignEmitProb`).
  A literal copy of PG's structural-only density into `alignBranch` would
  be **incorrect** (it would drop the emission factor that legitimately
  changes when the match set changes).

- **(ii) Sufficient by itself?** *Yes, if implemented as the emission-
  inclusive alignment density* (variant c) — it zeroes `logHR` outright.
  Sufficiency comes from evaluating emissions directly, not from any
  path-marginalisation.

- **(iii) Does it subsume the row-sum issue?** *Yes* — because it doesn't
  use the odds-DP for the H-R emission factor, the row-sum precondition
  never applies. Equivalently, row-normalisation (b) is the minimal patch
  that keeps the odds-DP and restores its precondition.

- **Can the auxiliary state-path machinery be eliminated for `alignBranch`?**
  *Yes, in principle, and cleanly* — but it is a **refactor, not the bug
  fix**, and the two must not be conflated:
  - **What goes:** for the single-branch case, the `SamplePaths` forward
    draw `ψ`, the `p1−p2` term, and the `AlignNodes`/`logAlignNodesProb`
    path-density pair. Replace the proposal by a direct alignment-Gibbs
    draw `a' ~ pairprob_uv(·)/Z` (stochastic traceback over the **same**
    SMIDE Forward DP, but reading off the **alignment**, with the H-R
    `logHR = [log pairprob(a) − log pairprob(a')] + [log π(h') − log π(h)]`,
    which is `0` at full band by §3).
  - **What stays / what must change:** the SMIDE Forward DP itself stays,
    but its **emission scoring must be de-distorted** (normalise rows, or
    score emissions directly) — otherwise the *sampler* still draws from
    the distorted conditional `q_DP ∝ pairprob·Δ` and `logHR ≠ 0` even with
    the path term removed. **This is the load-bearing point: dropping the
    auxiliary path does NOT by itself fix the move; fixing the odds-DP
    distortion does.**
  - **Caveat:** the multi-branch `AlignSubtree` (with real midpoints) still
    needs the triad/`SplitAndAlign` machinery; this elimination only
    applies to the degenerate single-branch peel. And note `SplitAndAlign`
    *also* routes its emission through `logAlignNodesProb` (the same odds-DP)
    for the `(m,x)` leg, so the **same distortion is latent in the full
    `AlignSubtree`/`PruneGraftAlign` align-leg** — the fix should be made in
    the shared `AlignNodes`/`logAlignNodesProb`/`SmideForwardMatrix`
    emission path, not only in the single-branch wrapper.

## 6. Recommended fix

Make the SMIDE-Forward emission scoring exact for un-normalised PSWMs, in
the **shared** path used by both the sampler and the reverse density:

- **Minimal (preferred): row-normalise the PSWM rows** at the
  `AlignNodes` / `logAlignNodesProb` boundary (one pass each), leaving the
  odds machinery untouched. Verified to zero `logHR` (variant b). The
  normalisation constant is alignment-independent (every residue is used
  exactly once), so it cancels in the H-R and changes no other move's
  correctness — but it **must** be applied identically in `AlignNodes`,
  `logAlignNodesProb`, `logSplitAndAlignProb`, **and** the WASM/WGSL/linear-
  space backings, or detailed balance breaks between forward sampling and
  reverse scoring (the prior review's caveat stands).
- **Alternative: score the H-R emission via the direct form**
  (`logPairAlignEmitProb`-style) — equivalent (variant c), larger surface
  area.

This is an **efficiency/Gibbs-property repair, not a detailed-balance
correctness fix**: the existing move is DB-valid (forward sampler and
reverse density use the same distorted DP, so the M-H ratio is a correct
ratio for the distorted proposal; the target ratio compensates). The harm
is rejections where a true Gibbs move would always accept — which is the
≈ −1000 `logHR` symptom. (Per project rules, the odds-DP normalisation
precondition in the LaTeX would need a *proposed* amendment before any
code/LaTeX change — not done here.)

---

## Appendix — what each side got right / wrong

| Claim | Prior review | Author | This review's finding |
|---|---|---|---|
| Cause is the odds-DP row-sum distortion on un-normalised CLVs | ✅ correct | ✗ disputes | **✅ correct** (✦), to 1e-14 |
| `pathtransprob` terms cancel in the H-R | ✅ claims (§2) | ✗ implies they don't | **✅ they cancel** (§2, Probe 3) |
| Residual is path/indel-ordering dependent | (says φ-dependent) | ✅ claims | **✗ it is alignment-dependent only** |
| Per-match odds weight over-counts by `rowsum·rowsum` | ✅ correct | — | **✅ exact** |
| Indel-side (DEL,INS vs INS,DEL) is *also* distorted | ✗ wrong (§4) | — | **✗ that gap is correct TKF92 transProb** |
| "Scaling profiles cancels in num/denom" | (implicitly no, via Δ) | ✅ asserts | **partly: the *constant* cancels; the *per-match* `Δ` does not** |
| Fix: normalise rows | ✅ proposes | — | **✅ zeroes logHR (variant b)** |
| Fix: use alignment (marginal) density | — | ✅ proposes | **✅ zeroes logHR (variant c), but for the emission-direct reason, not path-marginal** |
| Can drop auxiliary path threading | "not the break" | ✅ proposes | **✅ possible for single-branch, but it is a refactor; it does NOT fix the move unless the odds-DP distortion is also fixed** |

The author's instinct ("scaling the posterior profiles should cancel") is
*half* right and identifies the correct cure, but misattributes the
*disease*: the alignment-**independent** scale cancels; the
match-set-**dependent** `Δ(a) = Σ_matches log(rowsum·rowsum)` does not, and
that — not any path-vs-alignment entropy — is the entire residual.
