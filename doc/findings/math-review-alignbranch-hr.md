# Math review: single-branch `alignBranch` Metropolis–Hastings ratio

**Reviewer mandate:** determine algebraically whether `logHR = 0` for the
single-branch AlignSubtree move at **full band**, and if not, pinpoint the
exact term that breaks it.

**Scope:** read-only analysis. No production code or `doc/tex/` edited.
All numerical probes were throwaway (`tsx`) scripts, since removed.

---

## TL;DR verdict

1. **Mathematically, the single-branch move at full band IS exactly a Gibbs
   move and `logHR` *should* be identically 0.** I verified this from first
   principles AND numerically: the un-normalised proposal weight
   `pairprob_{uv}(a, seq_u, seq_v)` (the single-branch pair-HMM probability
   with the deleted-branch Felsenstein profiles as PSWMs) has likelihood
   *ratios* that equal the full-tree target likelihood ratios to machine
   precision. Concretely, over 144 single-branch full-band moves on 12
   independent simulations, `log[pairprob(a_old)/pairprob(a_new)]` equalled
   `log[π(h)/π(h')]` to <1e-6 in **every** case, including the 75 cases
   where `logHR ≠ 0` (see §4, §6).

2. **But the implemented `logHR` is NOT 0 at full band.** It is frequently
   large (measured up to `|logHR| ≈ 32` on a 4-leaf protein-free DNA
   fixture). This is a real defect: the move is supposed to be Gibbs and
   it is not.

3. **Root cause (ERROR, located): the Forward DP's odds-ratio emission
   optimisation in `SmideForwardMatrix` is invalid when the input PSWM rows
   are not normalised to sum 1 — which is exactly the case for the raw
   Felsenstein conditional-likelihood vectors (CLVs) returned by
   `logHistoryRootPSWM`.** Because of this, the Forward likelihood
   `getLogForward()` does **not** equal the true marginal
   `Σ_paths pairprob(path)`, and the stochastic traceback therefore samples
   alignments from a *distorted* conditional — not the target conditional
   `P(a_uv | rest)`. This makes the move non-Gibbs (so `logHR ≠ 0`).

4. **This is NOT a detailed-balance bug.** The forward sampler
   (`AlignNodes` traceback) and the reverse density (`logAlignNodesProb`)
   use the *same* distorted DP and are mutually consistent (the
   `_alignnodes_sample_vs_density` test passes). So `Q(a'|a)` and `Q(a|a')`
   in the M-H ratio are the *actual* (distorted) proposal densities, the
   target ratio compensates, and the chain still targets the correct
   posterior. The move is a **valid but non-Gibbs M-H move**. The only
   harm is efficiency (rejections occur where a true Gibbs move would
   always accept) — not correctness of the stationary distribution.

5. **The user's empirical anchor is explained.** "Proposal terms sum to
   −402 when they should be +622" is exactly the signature of the
   distortion: the proposal terms equal
   `log[pairprob(a_old)/pairprob(a_new)] + (logZ_distortion_old −
   logZ_distortion_new)`, and the distortion term does not vanish because
   `getLogForward()` is computed on un-normalised profiles. There is **no
   sign error** and **no forward/reverse swap** in the kernel.

---

## 1. What the single-branch move actually does (the degenerate peel)

For `alignBranch` the caller sets `nodesToRealign = {u, v}`,
`rootNode = u`, `orderedLeaves = [v]`. Tracing
`AlignSubtree` (`ts/mcmc.ts:1576`):

- `SubtreeBranches({u,v}, tree)` = the single branch `(u,v)`.
- `SamplePaths` (`ts/mcmc.ts:285`) samples one auxiliary state path `ψ` on
  `(u,v)` from `P(ψ | a_uv, h) = pathtransprob(ψ)/pairaligngapprob(a_uv)`,
  density `p₂` (`logProbSampledPathsFwd`).
- `AlignSubtreeRecordSplits` (`ts/mcmc.ts:1762`): pops `x=v`, `m=Parent(v)=u`,
  `sibs = Children(u,tree,u) ∩ {u,v} \ {v} = ∅` → **the degenerate branch
  (`|sibs|=0`) case**. So the rewind runs `rewindIterDeg`
  (`ts/mcmc.ts:1891`), **NOT** `SplitAndAlign`. The single-branch move never
  touches the triad/midpoint machinery — it is pure `AlignNodes`.
- `rewindIterDeg`:
  - forward: `AlignNodes(rng, u, v, history', history_x, l_uv, a_mx, …)`
    (`ts/mcmc.ts:860`) builds a SMIDE Forward DP over profiles
    `seq_u = logHistoryRootPSWM(h_u,u)`, `seq_v = logHistoryRootPSWM(h_v,v)`,
    stochastic-tracebacks a new path `φ`, density `log_h1`.
  - reverse: `logAlignNodesProb(u, v, history_0, ψ, statepathtopairalign(φ),
    …)` (`ts/mcmc.ts:949`), density `log_h2`.
  - `rewindLogHR = log_h2 − log_h1`.
- Closing H-R (`ts/mcmc.ts:1673`–`1680`):
  `logHR = rewindLogHR + (p₁ − p₂) + (logπ(h') − logπ(h))`,
  where `p₁ = logSampledPathsProb(.., h', postRebuildPaths)`
  (`ts/mcmc.ts:328`) is the reverse `SamplePaths` density of `φ` on `h'`.

The runner adds only the prior delta (0 for an alignment-only move), so
`logAccept = logHR` (`ts/mcmc-runner.ts:622`–`624`).

This matches the LaTeX `\alignsubtree` (`doc/tex/main.tex:3311`–3338),
`\alignsubtreerewind` (`:3391`–3417, degenerate branch on line 3407–3409),
`\alignnodes` (`:3066`–3085), `\alignnodesprob` (`:3088`–3109).

---

## 2. The correct single-branch M-H ratio, from first principles

Let `a` ≡ `a_uv` be the old alignment, `a'` the proposed one, and
`seq_u`, `seq_v` the Felsenstein profiles at `u`, `v` over their
respective sides after deleting `(u,v)`. Define the single-branch
pair-HMM probability with profile emissions (LaTeX `\pairprob`,
`doc/tex/main.tex:1186`):

```
pairprob_uv(a) = pairaligngapprob(a) · pairemitprob(a, seq_u, seq_v).
```

Define the conditional `Q̃(a) = pairprob_uv(a) / Z`,
`Z = Σ_{a''} pairprob_uv(a'')`. A *true* Gibbs move would draw
`a' ~ Q̃` and have `logHR ≡ 0`.

Now expand the implemented terms. Note three facts that hold at full band:

- **F1.** `logAlignNodesProb` returns `pathprob(ψ)/Z_rev` and the
  `AlignNodes` traceback returns `pathprob(φ)/Z_fwd`, where
  `Z_fwd, Z_rev` are the *Forward likelihoods of the DP* (LaTeX Alg
  `Traceback`, `:1558`; `\alignnodesprob`, `:3103`–3105). The odds-ratio
  internal form (`ts/smide.ts:313`–358) is designed so the
  `logDelTotal + logInsTotal` offset cancels and the returned density is
  `pathprob/realZ`. *This is true given the DP — see §3 for the catch.*

- **F2.** `pathprob(ψ) = pathtransprob(ψ)·pathemitprob(ψ)`, and
  `pathemitprob(ψ) = pairemitprob(statepathtopairalign(ψ)) =
  pairemitprob(a)` (LaTeX `:995`).

- **F3.** `p₂ = pathtransprob(ψ)/pairaligngapprob(a)` and
  `p₁ = pathtransprob(φ)/pairaligngapprob(a')` (LaTeX `\samplepaths`,
  `\sampledpathsprob`, `:2860`–2899).

Then `proposalTerms ≔ rewindLogHR + (p₁ − p₂)` telescopes:

```
proposalTerms
 = [log pathprob(ψ) − log Z_rev] − [log pathprob(φ) − log Z_fwd]   (rewind, F1)
   + [log pathtransprob(φ) − log pairaligngapprob(a')]              (p₁, F3)
   − [log pathtransprob(ψ) − log pairaligngapprob(a)]               (p₂, F3)

 = (log Z_fwd − log Z_rev)
   + [log pairemitprob(a) + log pairaligngapprob(a)]                (F2, transprobs cancel)
   − [log pairemitprob(a') + log pairaligngapprob(a')]

 = (log Z_fwd − log Z_rev) + log pairprob_uv(a) − log pairprob_uv(a').
```

The `pathtransprob(ψ)` and `pathtransprob(φ)` terms cancel exactly (the
auxiliary-path/`matchedrev` cancellation). So

```
logHR = proposalTerms + (logπ(h') − logπ(h))
      = (log Z_fwd − log Z_rev)
        + [log pairprob_uv(a) − log pairprob_uv(a')]
        + [log π(h') − log π(h)].                                   (★)
```

For Gibbs we need `logHR ≡ 0`, i.e.

```
(log Z_fwd − log Z_rev) + [log pairprob_uv(a) − log pairprob_uv(a')]
                        = log π(h) − log π(h').
```

There are two independent requirements:

- **(G1) Profile invariance / Z cancellation:** `Z_fwd = Z_rev`. Changing
  only `a_uv` (with `L_u, L_v` fixed — `AlignNodes` forces
  `AncestorLength(φ)=L_u`, `DescendantLength(φ)=L_v`) leaves `seq_u, seq_v`
  unchanged between `h` and `h'`, so the two Forward likelihoods are over
  identical profiles. **Verified numerically: `ΔZ = 0` and profile max-diff
  `= 0` in every case.** So `(G1)` holds.

- **(G2) Conditional = target conditional:**
  `log[pairprob_uv(a)/pairprob_uv(a')] = log[π(h)/π(h')]`. Equivalently,
  the single-branch profile probability is a *valid conditional* of the
  full-tree target.

---

## 3. `(G2)` holds in exact arithmetic — the Felsenstein factorisation

The TKF92 joint pair-HMM emissions (LaTeX `:1982`–1990; code
`ts/tkf.ts:340`–361) are
`e_M(ω,ω') = π_ω · exp(Qℓ)[ω,ω']`, `e_D(ω) = π_ω`, `e_I(ω') = π_ω'`.
With these and the Felsenstein column formula `ColumnProb =
Σ_ω π_ω E_ρ(SubtreeRoot, ω)` (LaTeX `:840`), the full-tree substitution
likelihood `FelsCols(h)` factorises across the `(u,v)` branch as

```
FelsCols(h) = pairemitprob(a_uv, seq_u, seq_v) · G,
```

where `G` is the product of column-probs for columns containing *neither* a
`u`- nor a `v`-residue, and is therefore independent of `a_uv` (re-pairing
`u`-residues with `v`-residues cannot move a residue into/out of a column
that has neither). Per column type:

- matched `(i,j)`: `ColumnProb = Σ_{ω,ω'} π_ω seq_u[i,ω] exp(Qℓ)[ω,ω']
  seq_v[j,ω'] = E_M(i,j)` (this matches even when `u` is the chain root or
  not, by detailed balance `π_ω exp(Qℓ)[ω,ω'] = π_{ω'} exp(Qℓ)[ω',ω]`);
- `u`-only `(i)`: `Σ_ω π_ω seq_u[i,ω] = E_D(i)`;
- `v`-only `(j)`: `Σ_{ω'} π_{ω'} seq_v[j,ω'] = E_I(j)`.

Combined with the per-branch `pairaligngapprob` factor (which is what
`makeTKFLogLikelihood` uses, `ts/mcmc.ts:1261`) and the `a_uv`-independent
degree-correction, this gives

```
π(h) = pairprob_uv(a_uv, seq_u, seq_v) · (a_uv-independent constant).
```

So `(G2)` holds in exact arithmetic. **Verified numerically:**
`log[pairprob_uv(a)/pairprob_uv(a')]` (computed via
`logPairAlignGapProb + logPairAlignEmitProb` on the deleted-branch profiles)
equalled `log[π(h)/π(h')]` (computed via `makeTKFLogLikelihood`) to <1e-9 in
**all** 144 tested moves. `pairemitprob`/`logPairAlignEmitProb` was confirmed
to implement LaTeX `\pairemitprob` exactly (`E_M, E_D, E_I` reproduced).

**Conclusion of §2–§3: in exact arithmetic, `logHR ≡ 0` at full band. The
single-branch move IS Gibbs.** Any non-zero `logHR` is an implementation
defect, not a property of the move.

---

## 4. ERROR — the odds-ratio Forward DP is wrong for un-normalised profiles

`logHR` is in fact *not* 0. The break is in `(G1)`/F1: although the *real*
Forward likelihood `getLogForward()` is equal on the two sides
(`Z_fwd = Z_rev`, so `(G1)` as I stated it holds), the value
`getLogForward()` itself is **not** the true marginal `Σ_paths pairprob`,
and — crucially — the **per-path DP weight is not `pairprob(path)`**. So the
traceback samples `φ` from a distorted distribution `≠ Q̃`, and the
self-consistent (F1) density of that distorted draw, when plugged into (★),
no longer cancels the target ratio.

### The mechanism (located exactly)

`SmideForwardMatrix` (`ts/smide.ts:601`–689) factorises the per-path
emission product using the odds-ratio identity (documented at
`ts/smide.ts:313`–358):

```
pathEmitProb(π) ?= logDelTotal · logInsTotal · Π_{match (i,j)} oddsEmit(i,j),
oddsEmit(i,j) = Σ_k xOdds[i][k]·Y[j][k],   xOdds[i][k] = Σ_κ X[i][κ]·odds[κ][k],
odds[κ][k] = e_M(κ,k)/(e_D(κ)·e_I(k)) = exp(Qℓ)[κ,k]/π_k.
```

For this identity to hold, the per-match factor must satisfy
`oddsEmit(i,j) = E_M(i,j)/(E_D(i)·E_I(j))` with `E_D(i)=Σ_κ X[i][κ]π_κ`,
`E_I(j)=Σ_k π_k Y[j][k]`. **It does not.** Working it out (uniform `π=1/A`
for clarity):

```
oddsEmit(i,j)·E_D(i)·E_I(j)
   = [Σ_{κ,k} X[i][κ] exp(Qℓ)[κ,k] Y[j][k] / π_k]·(Σ_κ X[i][κ]π_κ)·(Σ_k π_k Y[j][k])
   = E_M(i,j) · (Σ_k Y[j][k]) · (Σ_κ X[i][κ]),     [the cross-terms collapse]
```

i.e. it is **too large by the row-sums of the two profiles**. When the rows
are normalised (`Σ_k Y[j][k] = Σ_κ X[i][κ] = 1`) the factors are 1 and the
identity holds. **Felsenstein CLVs are conditional likelihoods, *not*
normalised** — `logHistoryRootPSWM` (`ts/felsenstein.ts:288`; LaTeX
`\rootprofile`, `:879`) returns `[felsmx(subtreeroot, ω)]_ω`, whose rows
generally sum to `≪ 1`.

Net effect on the sampled distribution: the DP weight of a path `φ` is

```
DPweight(φ) ∝ pairprob(φ) · Π_{matched residues touched by φ} rowsum(profile),
```

so alignments are re-weighted by how many residues they *match* (each
matched residue carries a spurious `rowsum` factor; inserted/deleted
residues are accounted differently in `logInsTotal/logDelTotal`). This
factor is **`φ`-dependent**, so the traceback samples from a distorted
conditional, not `Q̃`.

### Numerical proof (controlled)

`getLogForward()` vs brute-force `Σ_paths [logPairAlignGapProb +
logPairAlignEmitProb]` over the same profiles:

| profiles (rows)                    | DP `getLogForward` | brute `Σ_paths pairprob` | Δ |
|---|---|---|---|
| one-hot × one-hot                  | −7.6770 | −7.6770 | 0.0000 |
| one-hot × soft (Σrow=1)            | −7.1341 | −7.1341 | 0.0000 |
| soft × soft (Σrow=1)               | −5.0212 | −5.0212 | 0.0000 |
| **real CLV pair (Σrow≠1)**         | **−17.0196** | **−12.9132** | **−4.1064** |
| real CLV pair, **rows renormalised** | −8.6156 | −8.6156 | 0.0000 |
| soft-ancestor(Σ≠1) × one-hot-desc  | −11.5816 | −7.6687 | −3.9130 |

Per-path, for a 1×1 cell (one-hot ancestor `G`, real soft descendant):

| path  | DP weight | brute `pairprob` | Δ |
|---|---|---|---|
| MATCH   | −11.6013 | −7.6691  | **−3.9322 = `log rowsum(Y)` exactly** |
| DEL,INS | −16.6366 | −15.5210 | −1.1156 |
| INS,DEL | −15.9181 | −15.5210 | −0.3971 |

Note also that DP assigns **different** weights to `DEL,INS` and `INS,DEL`
— two paths of the *same* (empty) alignment — while brute correctly gives
them equal weight; so the indel-side accounting is distorted too. The clean
diagnostic is the **MATCH** row: `Δ = log rowsum(Y)` to 12 dp.

### End-to-end proof on a real move

For a real single-branch move `(B→P)` on a 4-leaf DNA simulation
(`λ=0.08, μ=0.11, r=0.37`, full band), decomposed via the
`AlignSubtreeBreakdown`:

```
logHR        = −4.298
proposalTerms = rewindLogHR + (p1 − p2) = 3.292
ppRatio      = log[pairprob(a_old)/pairprob(a_new)] = 7.590
-targetRatio = log[π(h)/π(h')]                       = 7.590   ← equals ppRatio (Gibbs achievable)
Δ            = proposalTerms − ppRatio = −4.298 = logHR
```

i.e. `logHR = proposalTerms + targetRatio = (proposalTerms − ppRatio)`
(since `ppRatio = −targetRatio`), and `proposalTerms − ppRatio` is exactly
the residual distortion `(log Z_fwd^distorted − log Z_rev^distorted)`-type
mismatch that would be zero if the DP used the true marginal. The reverse
density `h2 = logAlignNodesProb(...) = −0.200`, while the *true*
`pathprob(ψ)/realZ = +4.098`; the −4.298 gap is entirely the un-normalised
odds distortion (the forward side `h1` is internally consistent because the
traceback samples and scores under the *same* distorted DP).

### Generality

Across 144 single-branch full-band moves on 12 independent simulations:
**75 had `logHR ≠ 0`** (up to `|logHR| ≈ 32`), and in **all 75**
`ppRatio == −targetRatio` to <1e-6 — i.e. Gibbs was always mathematically
achievable and the kernel always failed it by the distortion amount. The
non-zero cases were those where the proposal genuinely re-sampled a
different alignment against a soft (internal-node) profile; cases that
re-sampled the identical alignment trivially gave `logHR = 0`.

---

## 5. Is this a detailed-balance bug? No.

The forward sampler (`AlignNodes` traceback, `ts/smide.ts:smideTraceback`)
returns, as its `logProb`, the density of the path it just sampled *under
the DP it built* — `internalWeight(φ)/internalLogForward`, telescoped over
the traceback steps. The reverse scorer `logAlignNodesProb` recomputes
exactly that same quantity (`logTransProb + logOddsEmit − internalLogForward`)
from the same `getLogF(·,·,E)` normaliser. These two are the *same formula*
and agree for **any** profiles (the agreement is the odds-form algebra of
`ts/smide.ts:338`–355, not a property of normalised inputs);
`_alignnodes_sample_vs_density.test.ts` confirms this formula-identity
empirically (its "Layer A" check, `claimedProbFromAlignNodes ==
claimedProbFromDensity`) and **passes** (re-run during this review). It uses
two *leaves* (one-hot profiles), so it does not itself exercise the soft
profile, but the consistency it verifies is profile-independent and is what
detailed balance needs. Therefore in (★), `h1 = Q(a'|a)` and `h2 = Q(a|a')`
are the *true* densities of the *actual* (distorted) proposal kernel, the
target ratio `π(h')/π(h)` is exact, and the M-H acceptance ratio is a correct
M-H ratio for that kernel. **Detailed balance holds; the chain targets the
correct posterior `π`.** The only consequence of the distortion is **reduced
acceptance / loss of the Gibbs property**: the move rejects in cases where a
true Gibbs move would accept with probability 1. This is consistent with all
prior observations:

- `_stat_atomic_alignnodes_gibbs.test.ts` reports the always-accept
  single-branch chain converging to the *proposal* (ν-singlet) distribution,
  not the target — that "proposal" distribution is precisely the distorted
  conditional `DPweight(·)/Z_DP`, and the test was designed to detect
  exactly that gap.
- `_stat_alignsubtree_always_accept.test.ts` shows the same.
- `_stat_alignsubtree_mh_vs_exact` passing is consistent: M-H corrects the
  distorted proposal back to the exact posterior.

So: **the move is a valid, DB-correct, but non-Gibbs M-H move at full band.**
The user's hypothesis that "the auxiliary-path mechanism (`SamplePaths`)
might not preserve the Gibbs property" is *not* where the break is — the
`pathtransprob`/`matchedrev` auxiliaries cancel cleanly (§2). The break is
strictly in the Forward DP emission optimisation.

---

## 6. What would make it Gibbs (`logHR ≡ 0` at full band)

Either of:

- **(A) Normalise the PSWM rows** before the Forward DP (and use the same
  normalisation in `logAlignNodesProb`). Row-normalising scales every
  column emission touching residue `j` by `1/rowsum(profile[j])` — a
  *path-independent* constant (every alignment uses every residue exactly
  once, as match or as indel), so `pairprob_normalised(φ) = pairprob(φ)·C`
  with `C` independent of `φ`. The traceback then samples `φ ∝ pairprob(φ)`
  = the true target conditional `Q̃`, and (★) collapses to `logHR = 0`.
  **Verified:** with rows renormalised, `getLogForward()` matches
  `Σ_paths pairprob` exactly (§4 table, row "rows renormalised").
- **(B) Drop the odds-ratio optimisation** and emit with the direct LaTeX
  form `Σ_{ω,ω'} seq_x[ω] e_M(ω,ω') seq_y[ω']` (delete: `Σ_ω seq_x[ω] e_D(ω)`;
  insert: `Σ_ω' e_I(ω') seq_y[ω']`), i.e. the form `logPairAlignEmitProb`
  already implements and which matches the target. This is the unoptimised
  Forward of LaTeX `:1500`–1507; it has no normalisation precondition.

Caveats before any fix:

- **The odds optimisation is on a hot path and is bit-for-bit relied upon
  for SBC reproducibility (and mirrored in WASM/WGSL).** Any change must be
  made consistently in `SmideForwardMatrix`, `logAlignNodesProb`,
  `logSplitAndAlignProb`, the WASM/WGSL kernels, AND the linear-space
  backings, or DB will break between forward sampling and reverse scoring.
  (Option A is the smaller, safer change: one renormalisation pass on the
  profiles at the boundary, leaving the odds machinery untouched.)
- **This is a correctness/efficiency improvement, not a DB fix.** Because DB
  already holds (§5), this is not urgent for posterior correctness; it is a
  mixing-efficiency improvement (recovers the intended ~100%-acceptance
  Gibbs behaviour of `alignBranch` at full band).
- **The LaTeX should arguably be amended** to state the normalisation
  precondition of the odds-ratio optimisation (`doc/tex/main.tex:1518`–1524
  invites the odds-space optimisation without noting it requires
  `Σ_ω seq_x[i,ω] = Σ_ω' seq_y[j,ω'] = 1`). Per project rules this needs a
  written proposal and the author's approval — **not done here.**

---

## 7. Answers to the specific questions in the mandate

- **Is the proposal density the exact conditional `P(a_uv | rest)` at full
  band?** It *would* be (the Forward sums over all paths and the traceback
  is exact for the DP it represents), **but the DP it represents is not the
  target** because of the un-normalised-profile odds distortion. So: no, not
  as implemented; yes, if the profiles are normalised (Option A).
- **Do the auxiliary paths cancel (`matchedrev`)?** Yes — the `pathtransprob`
  factors cancel exactly in §2; `rewindLogHR + (p₁ − p₂)` correctly realises
  the auxiliary-trajectory cancellation. The residual is *not* an
  auxiliary-path leftover; it is the DP normalisation distortion.
- **Sign error / forward-reverse swap?** No. The kernel uses
  `logSampledPathsProbRev_usingPostRebuild` (φ on h', the LaTeX-correct
  reverse argument) and subtracts `logProbSampledPathsFwd` (ψ on h). The
  signs in `rewindLogHR = log_h2 − log_h1` and in the closing ratio
  (`ts/mcmc.ts:1677`) are correct. The observed "wrong sign/magnitude" of
  the proposal terms is the distortion of §4, not a swapped term.
- **Local (single-branch) proposal vs full (history) target — do non-local
  factors cancel?** Yes, exactly (§3: `π(h) = pairprob_uv(a_uv)·const`).
  The full-history target ratio reduces to the single-branch
  `pairprob_uv` ratio; the proposal is local and *would* be the matching
  conditional but for the DP distortion.

---

## Appendix — files / symbols cited

- `ts/mcmc.ts`: `AlignSubtree` (1576), `AlignSubtreeRecordSplits` (1762),
  `AlignSubtreeRewindSplits` (1918), `rewindIterDeg` (1891),
  `AlignNodes` (860), `logAlignNodesProb` (949), `SamplePaths` (285),
  `logSampledPathsProb` (328), `makeTKFLogLikelihood` (1253), closing H-R
  (1673–1680), `AlignSubtreeBreakdown` (1517).
- `ts/smide.ts`: `SmideForwardMatrix` (601–689), odds-ratio convention
  doc (313–358), `getLogForward` (541), `getLogF` (509),
  `smideTraceback` (384).
- `ts/hmm.ts`: `logPairAlignEmitProb` (364), `logPairAlignGapProb` (490),
  `logPathTransProb` (342), `StatePathToPairAlign` (414).
- `ts/felsenstein.ts`: `logHistoryRootPSWM` (288), `ColumnLogProfile` (203),
  `ColumnLogProb` (224).
- `ts/tkf.ts`: `TKF92JointPairHMM` emissions (340–361).
- `ts/mcmc-runner.ts`: `tryAlignSubtree` (559), prior-only delta (622–624).
- `doc/tex/main.tex` (READ-ONLY): likelihood (734–795), Felsenstein column
  (838–869), `\rootprofile` (879–886), joint pair-HMM emissions (1982–1990),
  `\pairemitprob`/`\pairprob` (1167–1191), Forward + odds-space invitation
  (1478–1531), Alg `Traceback` (1541–1562), `\samplepaths`/
  `\sampledpathsprob` (2860–2899), `\alignnodes`/`\alignnodesprob`
  (3066–3109), `\alignsubtree` (3311–3338), `\alignsubtreerewind`
  (3391–3417), augmented-MH / `matchedrev` discussion (3219–3299).
- Tests cross-referenced: `_alignnodes_sample_vs_density.test.ts` (passes),
  `_stat_atomic_alignnodes_gibbs.test.ts`,
  `_stat_alignsubtree_always_accept.test.ts`,
  `_stat_alignsubtree_mh_vs_exact.test.ts`.
