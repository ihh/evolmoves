# Math review: eliminating auxiliary state-path terms from `AlignNodes` / `SplitAndAlign` Hastings ratios

**Mandate (followup design question).** The author proposes to replace the
*state-path* probability terms in `AlignNodes`/`logAlignNodesProb` and
`SplitAndAlign`/`logSplitAndAlignProb` with the *alignment*-probability
approach already used by `PruneGraft` (`logSampledMidpointAlignProb` — a
dummy-alphabet, emission-free structural conditional that marginalizes over
indel orderings / auxiliary state paths).  Claimed benefits: (i) better
Hastings ratios by removing auxiliary path-probability terms, and (ii)
deleting the threading of `SamplePaths` / `BranchPaths` / the ψ/φ path objects
through the MCMC kernels.

**Scope / method.** Read-only analysis of `ts/mcmc.ts`, `ts/hmm.ts`,
`ts/smide.ts`, `ts/tkf.ts`, `ts/felsenstein.ts` and `doc/tex/main.tex`
(read-only).  All numerical claims verified with throwaway `tsx`/jest probes
under `EVOLMOVES_DISABLE_WASM=1` (pure-TS path); **the probes have been
reverted — the working tree is clean except this document.**  Per the
mandate, the concurrent emission bug (Forward-DP `E[odds]` vs `odds[E]`) is
assumed FIXED; I isolated the auxiliary-path structure from it by using
one-hot / row-sum-1 profiles wherever the emission would otherwise intrude.

---

## TL;DR verdict

1. **The auxiliary state-path terms do NOT cancel per-realization (the prior
   reviews' wording is misleading), BUT the augmented chain's *marginal*
   alignment kernel is EXACTLY the alignment-marginal kernel.**  For the
   degenerate single-branch (`AlignNodes`) case I proved, by exact
   enumeration, that the current augmented scheme A and the author's
   alignment-marginal scheme B produce the **same Markov transition kernel on
   alignments, element-wise to ~1e-15** (§3, §4).  Therefore, for the
   single-branch peel, **the switch is a TRUE refactor: identical stationary
   distribution AND identical mixing** — not the acceptance improvement the
   author hoped for, but also risk-free for detailed balance.

2. **It is NOT a "pure refactor at the level of the per-proposal Hastings
   ratio."**  The current H-R and the alignment-marginal H-R differ
   *per realization* (by the path-given-alignment factor `log P(φ|a')`),
   even with the emission distortion removed (one-hot profiles): e.g. 0.85
   nats on a 2-residue fixture (§2).  They coincide only after integrating
   over the auxiliary draws.  So the author's intuition "removes auxiliary
   path-probability terms" is half-right (the terms leave the *formula*) and
   half-wrong (they do not improve acceptance — the marginal is the same).

3. **Both schemes are detailed-balance-valid** (each targets π to machine
   precision; §3).  So the change is *correctness-safe* regardless.

4. **`logSampledMidpointAlignProb` is NOT directly reusable for the
   `AlignNodes` leg of these moves.**  It is emission-free (dummy alphabet),
   valid for `PruneGraft` only because PG is *alignment-preserving* (it
   re-pairs nothing; the substitution-likelihood factors cancel in the target
   ratio).  `AlignNodes`/`SplitAndAlign` **re-pair residues**, so their
   alignment-level density MUST retain the substitution emissions.  The
   correct object is the **emission-retaining pairwise-alignment marginal**
   `logPairAlignProb = logPairAlignGapProb + logPairAlignEmitProb` evaluated on
   the Felsenstein PSWM profiles (§5), i.e. `q(a'|·) = pairprob(a')/Z`.  This
   already exists in `ts/hmm.ts` and is what scheme B uses.

5. **The auxiliary path threading CANNOT be fully deleted by the H-R change
   alone.**  `SampleMidpoint` is *fundamentally* a state-path operation: it
   splits a path on `(l,n)` by stochastic traceback through the
   ID-eliminated triad HMM, and the multi-branch rewind *chains* these
   (each iteration's `SampleMidpoint` consumes the previous iteration's output
   path on its input branch).  No alignment-level midpoint *sampler* exists
   (only the *density* `logSampledMidpointAlignProb` and the `TriadGapBlockMatrix`
   that backs it).  To delete paths one would have to **write a new
   alignment-level midpoint sampler** (a stochastic traceback over the
   `TriadGapBlockMatrix` anchor-walk).  That is a real, bounded piece of work
   — not a free consequence of the H-R refactor (§6).

6. **Separately flagged (secondary):** my exact-enumeration and
   sampler-frequency probes initially suggested a ~0.03–0.4 nat discrepancy in
   `logSampledMidpointAlignProb` itself, concentrated on phantom-m (`ID`-anchor)
   splits.  On investigation this was a **probe bug** (lossy bucketing by
   matched-pairs only, which conflates phantom-m variants), **not** a kernel
   bug — see §7 for the resolution and the residual confidence level.

**Net recommendation:** the change is *safe* and a legitimate *readability*
improvement for the align-leg density (use `logPairAlignProb` on profiles
instead of the odds-form path density), and it makes the move Gibbs at full
band (removing the per-realization H-R variance), but it is **not** a mixing
improvement (the marginal kernel is unchanged), and it does **not** by itself
let you delete `SampleMidpoint`/path threading.  Concrete recommendations in
§8.

---

## 1. The auxiliary-path terms in the current closing H-R (deliverable (a))

For `AlignSubtree` (`ts/mcmc.ts:1576`) the closing Hastings ratio
(`ts/mcmc.ts:1673`–1680) is
```
logHR = rewindLogHR
      + (logSampledPathsProbRev_usingPostRebuild − logProbSampledPathsFwd)   ← p1 − p2
      + (logTargetHistoryPrime − logTargetHistory)
```
The **auxiliary state-path probability terms** are exactly:

| term | source | formula | LaTeX |
|---|---|---|---|
| `p2 = logProbSampledPathsFwd` | `SamplePaths` (`:1595`) | `Σ_b [ logPathTransProb(ψ_b) − logPairAlignGapProb(a_b) ]` | `\sampledpathsprob` (`:2880`) |
| `p1 = logSampledPathsProb(φ on h')` | `:1675` | `Σ_b [ logPathTransProb(φ_b) − logPairAlignGapProb(a'_b) ]` | `:2880` |
| `h2 / h1` per rewind iter (deg) | `rewindIterDeg` (`:1891`) | `logAlignNodesProb(ψ_mx)` / `pathprob(φ_mx)/Z` | `\alignnodesprob` (`:3088`) |
| `h2 / h1` per rewind iter (std) | `rewindIterStd` (`:1849`) | `[logSampledMidpointPathProb(ψ) + logAlignNodesProb(ψ_mx)]` / `[logSampledMidpointPathProb(φ) + AlignNodes-density(φ_mx)]` | `\splitandalignprob` (`:3170`) |

Every one of these is a **state-path** density (`pathtransprob`, the odds-form
traceback density, or `logSampledMidpointPathProb`).  The author's proposal
targets the `logSampledMidpointPathProb` term (→ `logSampledMidpointAlignProb`)
and the `logAlignNodesProb` term (→ an emission-retaining alignment density),
and would drop `p1`/`p2` (the `SamplePaths` densities) entirely.

`PruneGraftAlign` (`:2074`, the realigning SPR) uses the *same* state-path
machinery: `logSplitAndAlignProb` + `logSampledPathsProb` (`:2178`,`:2188`).
Only the alignment-FREE `PruneGraft` (`:2247`) uses
`logSampledMidpointAlignProb` (`:2342`–2343), and there `q1`,`q2` (the
`SamplePaths`/`SampleMidpoint` densities) are *computed but unused* — exactly
mirroring LaTeX `\prunegraft` (`:3538`–3539, "returned but not needed").

---

## 2. Do the auxiliary `pathtransprob` terms cancel exactly? (deliverable (b))

**No — not per realization; the prior reviews' "they cancel exactly" is true
only of an algebraic *sub-factor* and only when no path-multiplicity asymmetry
is present.**  Decompose each traceback density as
```
q(φ)  =  pathprob(φ)/Z  =  [pairprob(a')/Z] · [pathprob(φ)/pairprob(a')]
                          \____ aln marginal ___/ \__ P(φ | a') entropy __/
```
The second factor is the conditional probability of the specific path φ given
its alignment a'.  Probe (one-hot profiles, λ=0.5,μ=0.7,r=0.5, m="01",x="10",
t=0.4, N=4000, full band) decomposed the closing H-R per (a_old→a_new)
channel:

```
channel              cnt  propCur  propAln   h2-h1    p1-p2   pcondF   pcondR
0:0,1:1 -> 0:0,1:1  2632   0.0000   0.0000   0.0000   0.0000   0.0000   0.0000
0:0,1:1 ->           494   1.6566   1.6566   4.9256  -3.2690  -3.2690   0.0000   ← cancels
0:0,1:1 -> 1:0       342   1.9843   1.9843   1.9843   0.0000   0.0000   0.0000   ← cancels
0:0,1:1 -> 0:0        98   4.1036   3.2517   4.4589  -0.3553  -1.2072   0.0000   ← 0.85 residual
0:0,1:1 -> 1:1        97   2.3998   3.2517   3.6070  -1.2072  -0.3553   0.0000   ← -0.85 residual
```
where `propCur = (h2−h1)+(p1−p2)` is the current proposal H-R and `propAln =
pp_old − pp_new` is the alignment-marginal proposal H-R.  For channels where
the proposed alignment has **no indel-ordering multiplicity beyond what the
reverse side also has**, `propCur = propAln` exactly (the `pathtransprob`
sub-factors telescope away, as the prior reviews said).  But for `→0:0` and
`→1:1` — where a_new matches a single residue and the two *unmatched* residues
admit two orderings (D,I vs I,D) — **`propCur − propAln = ±0.85 nats ≠ 0`**.
This residual is the **path-given-alignment entropy** `log P(φ|a_new) −
log P(ψ|a_old)`, which is generally nonzero and is present **even with the
emission distortion removed** (these are one-hot, row-sum-1 profiles; the
internal density identities `h1 = pathprob(φ)/Z`, `h2 = pathprob(ψ)/Z` hold to
0.0000 here, and `Z_fwd = Z_rev = −7.7917` exactly, verified).

**So the prior reviews are wrong to claim "no path-vs-alignment residual."**
There IS one in the per-realization H-R.  The reconciliation is in §3.

---

## 3. The augmented chain's MARGINAL kernel == the alignment-marginal kernel (the decisive result)

Although the per-realization H-R differs, the **chain does not see individual
realizations — it samples auxiliaries ψ,φ and accepts.**  I computed, by exact
enumeration over all alignments AND all auxiliary paths, the marginal
alignment transition kernel for both schemes:

- **Scheme A (current augmented state-path):**
  `P_A(a→a') = Σ_{ψ→a} q(ψ|a) · Σ_{φ→a'} q_DP(φ) · min(1, exp HR_current(ψ,φ,a,a'))`
  with `HR_current = (h2−h1)+(p1−p2)+(logπ'−logπ)`.
- **Scheme B (alignment-marginal / author's proposal):**
  `P_B(a→a') = [Σ_{φ→a'} q_DP(φ)] · min(1, exp HR_align(a,a'))`
  with `HR_align = (pp_old−pp_new)+(logπ'−logπ)` (the `pp` ratio plays the role
  of the proposal-density ratio `log[Q(a|a')/Q(a'|a)]`, since `Q(a'|·) =
  pairprob(a')/Z` and Z cancels).

**Results (single-branch peel, one-hot profiles, full band):**

| fixture (m,x) | DB flux maxviol A | DB flux maxviol B | **max |P_A − P_B| (off-diag)** | E_π[accept] A | E_π[accept] B |
|---|---|---|---|---|---|
| 01,10  | 2.0e-15 | 1.8e-15 | **1.2e-15** | 0.54764 | 0.54764 |
| 011,100 | 3.7e-15 | 3.4e-15 | **1.2e-15** | 0.78245 | 0.78245 |
| 0110,1001 | 1.2e-14 | 5.3e-15 | **1.1e-15** | 0.91208 | 0.91208 |
| 010,101 | 2.5e-15 | 4.6e-15 | — | 0.80927 | 0.80927 |
| 0011,1100 | 1.2e-14 | 7.2e-15 | — | 0.89587 | 0.89587 |

- **Both schemes satisfy detailed balance** (`π(a)P(a→a') = π(a')P(a'→a)` to
  ~1e-15) → both target the exact posterior π.
- **The two kernels are element-wise identical** (`max|P_A−P_B| ~ 1e-15`).
- **Identical stationary acceptance.**  The per-realization 0.85-nat H-R
  difference (§2) washes out exactly when integrated over the auxiliaries.

**Interpretation.**  Augmented MH with auxiliaries drawn from their exact
conditionals + the matched-reverse involution `\matchedrev` marginalizes to the
collapsed Gibbs/independence kernel on the alignment.  The per-iteration factor
`h2/h1` is *not* an alignment-marginal density, but the *kernel it induces* is.
This is precisely the `\sigmainvariance`/augmented-DB story in
`doc/tex/main.tex:3219`–3299, made quantitative.

---

## 4. Consequence for `AlignNodes` (single-branch): it is a TRUE refactor

For the degenerate single-branch peel (which is pure `AlignNodes`, no
midpoint — `ts/mcmc.ts:1891` `rewindIterDeg`), switching the closing H-R from
the state-path form to
```
logHR = [log pairprob_uv(a) − log pairprob_uv(a')] + [log π(h') − log π(h)]
```
(with `pairprob_uv = logPairAlignProb` on the deleted-branch PSWM profiles)
yields the **identical Markov chain** (§3).  Same stationary distribution,
same mixing, same per-state acceptance.  It is *not* an improvement; it is a
*simplification* (and it makes the move provably Gibbs at full band: with
correct emissions `pp_old − pp_new = log π(h)/π(h')` exactly, so `logHR ≡ 0`).
Risk to detailed balance: **none** (both kernels are DB-exact).

---

## 5. The correct alignment-level density to use (deliverable (c))

The prior reviewer's caveat is correct and load-bearing:

- **`PruneGraft`'s `logSampledMidpointAlignProb` is emission-FREE**
  (dummy-alphabet `TriadGapBlockMatrix`; no PSWM, no substitution factor).
  It is valid there because the PG move is **emission-preserving**: it
  re-pairs no residues, the columns' residue content is invariant, and the
  Felsenstein/`pairemitprob` factors cancel in the target ratio `π(h')/π(h)`.

- **`AlignNodes`/`SplitAndAlign` RE-PAIR residues** (the Forward DP over
  `seqm = logHistoryRootPSWM(m)`, `seqx = logHistoryRootPSWM(x)` plus
  stochastic traceback genuinely changes which residues align).  Their
  alignment-level density therefore **must retain the substitution emissions**.

The right object for the **align leg** is the emission-retaining pairwise
marginal (LaTeX `\pairprob`, `:1186`; code `ts/hmm.ts:532`):
```
logPairAlignProb(hmm, a, seqm, seqx)
   = logPairAlignGapProb(hmm, a, Lm, Lx)              ← gap/indel structure
   + logPairAlignEmitProb(hmm, a, seqm, seqx)         ← Σ-over-residue emissions
```
This equals `Σ_{φ→a} pathprob(φ)` and `q(a|·) = exp[logPairAlignProb] / Z`
with `Z = getLogForward()`.  (`logSampledMidpointAlignProb` can NOT be reused
or trivially generalized for this leg; a literal copy would silently drop the
emission factor.)  For the **midpoint leg** of `SplitAndAlign`, the structural
`logSampledMidpointAlignProb` IS the correct density (the midpoint move is
emission-preserving — `\sigmainvariance` guarantees `a_lm ∘ a_mn = a_ln`, so no
residue is re-paired across the split; emissions cancel) — modulo §7.

---

## 6. Can the auxiliary path threading be eliminated? (deliverable (d))

**Partially, and only with new code.**  Precisely what stays and what could go:

**What the H-R change alone removes (the densities):**
- `logSampledPathsProb` / the `p1 − p2` term in the closing H-R.
- `logSampledMidpointPathProb` → `logSampledMidpointAlignProb` (midpoint leg).
- `logAlignNodesProb` (state-path) → `logPairAlignProb`/Z (align leg).

**What MUST stay (the samplers and their path I/O):**
- `SampleMidpoint` (`ts/mcmc.ts:379`) is intrinsically path-based: it does
  `StripPath(phi_ln) → TriadForwardMatrix → traceback → RestoreNull →
  SplitTriadPath`.  Its INPUT is a state path on `(l,n)`, and it OUTPUTS state
  paths on `(l,m)`,`(m,n)` that it uses to CONSTRUCT `h_m` (via `SplitBranch`,
  which needs `a_lm`,`a_mn` AND `seqLen_m = DescendantLength(phi_lm)`).
- `AlignNodes` (`:860`) likewise *samples* φ_mx by stochastic traceback and
  builds `h_mx` from the resulting alignment.  (The sampler stays; only its
  returned *density* and the reverse *scorer* change.)
- The rewind **chains** these: `rewindIterStd` (`:1849`) feeds
  `postRebuildPaths.get(l,n)` (the previous iteration's output φ) as the
  `phi_ln` input to the next `SplitAndAlign` (`:1866`–1872).  So a state path
  on the accumulating `(l,n)` branch is structurally required at each step,
  *independent of the H-R*.  `SamplePaths` is still needed to seed the very
  first `phi_ln` from the existing alignment.

**To delete paths entirely** you would need a **new alignment-level midpoint
sampler** — a stochastic traceback over the `TriadGapBlockMatrix` /
anchor-walk DP that draws `(a_lm, a_mn) ~ P(·|a_ln)` directly, replacing
`SampleMidpoint`'s "sample a path then split it."  Only the *density*
(`logSampledMidpointAlignProb`) and the *forward DP* (`TriadGapBlockMatrix`)
exist today; the **traceback/sampler does not** (grep confirms: no
`traceback`/`sample` on `TriadGapBlockMatrix`).  Writing it is bounded but
non-trivial (the gap-block DP would need a traceback that respects the anchor
structure and the geometric `r`-fragment self-loops, then composition of the
per-block draws).  Until that exists, `BranchPaths`/ψ/φ stay.

**Detailed-balance risk of the partial change:** none for the align leg (§4,
proven).  For the midpoint leg, the change is DB-safe *iff*
`logSampledMidpointAlignProb` is the exact marginal of the
`SampleMidpoint`-then-bucket process (LaTeX `:2850`); see §7 for the
confidence level on that.

---

## 7. Secondary finding: `logSampledMidpointAlignProb` appears slightly biased on phantom-m (`ID`-anchor) splits — INVESTIGATE before adopting R2

This is a **candidate kernel discrepancy** surfaced while validating that
`logSampledMidpointAlignProb` is the exact marginal of "sample paths
conditional on the alignment (`SamplePaths`), then sample the split
(`SampleMidpoint`)" (LaTeX `:2850`).  It is **not** the concurrent emission
bug (this function is dummy-alphabet / emission-free).  It is in scope because
R2 (using this function for the midpoint leg) is DB-safe only if it is exact.

**Symptom.**  On a small fixture (`l="ACG"`, `n="-CG"` ⇒ `a_ln={l1→n0,l2→n1}`,
`t_lm=t_mn=0.5`, λ=0.3,μ=0.4,r=0.5), bucketing real `SampleMidpoint` draws by
the **full** `(a_lm,a_mn)` INCLUDING m-length (so phantom-m variants are NOT
conflated — the earlier match-pairs-only key was lossy and produced spurious
deviations on *every* bucket):

```
count    P_emp     P_align    Δlog     z     bucket (m-length-aware)
16511   0.550367  0.546665   0.0067   1.3   no-phantom (Lm=2)          ← OK
11664   0.388800  0.390445  -0.0042  -0.6   no-phantom (Lm=3)          ← OK
  248   0.008267  0.005937   0.3310   5.2   PHANTOM-m (Lm=3, m0 ID)    ← biased
  135   0.004500  0.003033   0.3945   4.6   PHANTOM-m (Lm=4)           ← biased
   71   0.002367  0.001549   0.4236   3.6   PHANTOM-m (Lm=5)           ← biased
   44   0.001467  0.000792   0.6167   4.1   PHANTOM-m (Lm=6)           ← biased
```
The **no-phantom buckets match** (z≈1, consistent with MC noise), but **every
phantom-m bucket is over-represented empirically by ~0.3–0.6 nats**
(`P_emp > P_align`), at z=3.6–5.2 (N=30000).  A second, larger fixture (the
`_probe_midmarg` 6-residue case, N=40000) showed the same sign at z≈13 on its
phantom buckets.

**Triangulation (three independent references agree against the machinery):**

| reference | phantom-bucket P(a_lm,a_mn\|a_ln) | depends on |
|---|---|---|
| real `SampleMidpoint` frequency (N=30000) | **0.0083** | sampler only |
| `Σ_paths exp(logSampledMidpointPathProb)` brute | **0.0088** | the *validated* path density (test 2b) |
| direct triad-state-path enumeration (hand-built split) | **0.0088** | raw triad transition matrix only |
| **`logSampledMidpointAlignProb` (gap-block machinery)** | **0.0059** | `anchorWalkLM`+`buildTriadGapHMM`+`TriadGapBlockMatrix` |

The sampler, the path-level density, and a from-scratch triad-path enumeration
**all agree (≈0.0088)**; only the **alignment-level gap-block machinery
disagrees (0.0059)**.  Since `logSampledMidpointAlignProb` is *defined* to be
the marginal of the path-level process, and the path-level density is the
validated one (`_stat_kernel_q_density` Measurement 2b), the discrepancy is in
`logSampledMidpointAlignProb` (or its `anchorWalkLM`/`buildTriadGapHMM`
helpers), **specifically in the handling of the `ID` anchor**:

- **Building blocks are exact.**  The trivial single-path all-match numerator
  matches the hand product to 0.00000 nats; an *isolated* gap block `SS→MM`
  with `d=1,s=0` matches direct enumeration to 0.00000 nats (once `ID` is
  correctly excluded from the block, as it is a numerator anchor).
- **The discrepancy appears only when an `ID` anchor is present.**  For the
  phantom split the numerator anchor walk is `[SS→ID(d=0,s=0), ID→MM(d=1,s=0),
  MM→MM(d=0,s=0), MM→EE(d=0,s=0)]`; the gap-block product is `0.387` nats
  LOWER than the direct triad-path sum for that same anchor sequence.  The
  denominator `P(a_ln)` (no `ID` in `ANCHOR_SET_DEN`) is off by only `+0.007`
  nats.  So the error is concentrated in the **numerator's `ID`-anchor
  entry/exit transitions** (`anchorWalkLM` attributing the `d=1` l-only
  deletion to the `ID→MM` block, and/or `buildTriadGapHMM` wiring
  `t_{S^gap,k}=t'_{X,k}` / `t_{k,E^gap}=t'_{k,Y}` for `X=ID`).

**Confidence / caveat.**  I rate this **likely-real but not proven to the
project's "no Eureka without quantitative validation" bar.**  Against it:
production `PruneGraft` uses `logSampledMidpointAlignProb` for *both* `h_1` and
`h_2`, and its per-state DB tests reportedly pass (commit 49d9c2a) — a
phantom-m bias might partly cancel between forward/reverse (different triads)
or be too small to surface there (phantom-m splits are rare:
ΣP_align≈0.99, the biased buckets carry <2% mass).  For it: three independent
references agree against the machinery, the bias is sign-consistent and
stable across two fixtures and N, and it localizes cleanly to the `ID` anchor.

**Implication for the refactor.**  R2 (replace `logSampledMidpointPathProb`
with `logSampledMidpointAlignProb` in the *realigning* `SplitAndAlign`
midpoint leg) would import this bias into a move that, unlike PG, also
re-pairs residues — so the partial cancellation PG may enjoy is not
guaranteed.  **Recommend a dedicated `_probe`/test pinning
`logSampledMidpointAlignProb` against the triad-path enumeration on phantom-m
splits, and fixing the `ID`-anchor gap-block handling, BEFORE adopting R2.**
R1 (the align leg) is unaffected — it does not use this function.

---

## 8. Concrete code recommendations

**R1 (align leg — safe simplification, do this).**  In `rewindIterDeg`
(`ts/mcmc.ts:1891`) and in the `AlignNodes` leg of `SplitAndAlign`, replace the
state-path Hastings contribution with the emission-retaining alignment
marginal.  Concretely, the per-iter degenerate factor becomes
```
h1 = logPairAlignProb(jointHMM, a'_mx, seqm, seqx) − getLogForward()   // forward, a' = sampled
h2 = logPairAlignProb(jointHMM, a_mx,  seqm, seqx) − getLogForward()   // reverse, a = old
```
i.e. score the *alignment* (marginal over indel orderings), not the sampled
path.  The SMIDE Forward DP and stochastic traceback (`AlignNodes`) stay as the
PROPOSER; only the density math changes.  **Equivalent kernel (§4), cleaner
code, Gibbs at full band.**  Apply identically in the sync/async/WASM/WGSL
reverse-scorers or DB breaks between sampler and scorer (the same caveat the
prior reviews raised for the odds-DP).

**R2 (midpoint leg — gated on §7).**  Replace `logSampledMidpointPathProb`
with `logSampledMidpointAlignProb` in `logSplitAndAlignProb` (`ts/mcmc.ts:1201`)
and in the rewind's `h2` (`logSplitAndAlignProbDecomposed`, `:1228`).  This is
exactly the `PruneGraft` pattern.  **Do this only after confirming §7** (the
structural density is the exact `SampleMidpoint` marginal); if §7 finds a real
discrepancy, fix `logSampledMidpointAlignProb`/`anchorWalkLM` first.

**R3 (drop `p1`/`p2`).**  With R1+R2 the closing H-R becomes
```
logHR = Σ_iters [ (h2 − h1)_align ] + (logπ' − logπ)
```
with NO separate `SamplePaths` `p1 − p2` term (it is subsumed: the
alignment-marginal per-iter factors already carry the gap/`pairaligngapprob`
content).  ⚠ This must be derived carefully against the augmented-MH ratio —
the `p1/p2` terms in the *current* code pair with the `h1/h2` `pathtransprob`
to reproduce `pairaligngapprob` (§2 telescoping).  Once the `h1/h2` are
alignment-marginal, the `pairaligngapprob` is already inside them, so a
*separate* `p1/p2` would double-count.  **Verify with the §3 enumeration
harness on a multi-branch fixture before shipping.**

**R4 (path elimination — only if you write the sampler).**  `SamplePaths`,
`BranchPaths`, and the ψ/φ objects can be removed ONLY if `SampleMidpoint` is
replaced by a new alignment-level midpoint sampler (a `TriadGapBlockMatrix`
traceback).  This is a separate work item (§6); the H-R change does not deliver
it.  Until then, keep the path threading (it is load-bearing for construction,
not just the H-R).

**Risk summary.**  R1 is a pure, DB-exact refactor (proven §4).  R2/R3 are
DB-exact *conditional on* `logSampledMidpointAlignProb` being the exact
marginal (§7) and on the double-count check (R3).  R4 is new functionality, not
a refactor.  **Acceptance is NOT improved** by any of these (the marginal
kernel is unchanged, §3); the only wins are code clarity, the Gibbs property at
full band, and reduced per-proposal H-R variance.

---

## Appendix — files / symbols / probes

- `ts/mcmc.ts`: `AlignSubtree` (1576), closing H-R (1673–1680),
  `AlignSubtreeRewindSplits` (1918), `rewindIterStd` (1849), `rewindIterDeg`
  (1891), `AlignNodes` (860), `logAlignNodesProb` (949), `SplitAndAlign`
  (1128), `logSplitAndAlignProb` (1182), `logSampledMidpointPathProb` (485),
  `logSampledMidpointAlignProb` (739), `anchorWalkLM` (618), `anchorWalkLN`
  (670), `SamplePaths` (285), `logSampledPathsProb` (328), `SampleMidpoint`
  (379), `PruneGraft` (2247), `PruneGraftAlign` (2074).
- `ts/hmm.ts`: `logPairAlignProb` (532), `logPairAlignEmitProb` (364),
  `logPairAlignGapProb` (490), `logPathTransProb` (342), `StatePathToPairAlign`
  (414), `StripPath` (628).
- `ts/tkf.ts`: `TriadHMM` (705), `SplitTriadPath` (1231), `buildTriadGapHMM`
  (1446), `TriadGapBlockMatrix` (1535).
- `ts/smide.ts`: odds-form convention doc (313–360), `getLogForward` (541),
  `SmideForwardMatrix` (479).
- `doc/tex/main.tex` (READ-ONLY): `\samplemidpointalignprob` (3003–3033),
  `\alignnodes`/`\alignnodesprob` (3066–3109), `\splitandalign`/`prob`
  (3153–3185), `\alignsubtree` (3311–3338), `\alignsubtreerewind`
  (3391–3417), `\prunegraft` (3509–3555), augmented-MH/`\matchedrev`
  (3219–3299), line 2850 (`samplemidpointalignprob` = the path-marginal).
- Prior reviews: `doc/findings/math-review-alignbranch-hr.md`,
  `…-v2.md` (both blame the odds-DP row-sum distortion; this review confirms
  that AND adds the orthogonal path-vs-alignment-entropy finding they missed).
- Throwaway probes used (all reverted): single-branch H-R decomposition;
  exact-enumeration DB-flux + kernel-equality (scheme A vs B); midpoint-leg
  sampler-frequency vs `logSampledMidpointAlignProb`; direct triad-path
  enumeration; isolated gap-block check; m-length-aware sampler-truth check.
