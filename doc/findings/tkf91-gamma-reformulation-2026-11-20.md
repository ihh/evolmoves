# #193 + #194: two cancellation defects reformulated away — a deliberate, measured re-baseline

**Date** 2026-11-20. **Tasks** #193, #194 (both CLOSED). **Approval** Ian, 2026-11-20 — fix both as
ONE re-baseline batch, since each costs the same fixed golden-re-mint + backstop overhead.
**Predecessor** `doc/findings/absolute-reference-tier-2026-11-19.md` (T4.ABS), which first MEASURED
both defects by comparing the engine against mpmath instead of against TypeScript.
**Spec** the `\secref{logspace}` LaTeX amendment this fix required was **APPROVED + APPLIED
2026-11-21** (build clean, zero undefined references); the proposal is archived at
`doc/archive/proposals/tkf-gamma-expm1-latex-amendment.md`, whose §4 records the as-applied scope.

Both defects are **ACCURACY** defects, not detailed-balance defects: a slightly wrong `log γ` is a
slightly wrong *target*, and the sampler remains exactly reversible with respect to that perturbed
target. So no DB/flux re-proof was run, and none is required. Both remedies are **reformulations**
per `[[no-invisible-clamps-reformulate-instead]]` — no floor, no clamp, no new magic constant, and
in both cases a pre-existing threshold was **retired**.

---

## 1. #193 — TKF91 `log γ`

### The defect

`compute_tkf_indel_logs` (`rust/src/kernels/tkf92.rs`) and its TS twin `ComputeTKFProbs`
(`ts/tkf.ts`) evaluated

```
γ = 1 − μβ / (λ(1−α))          α = e^{−μt},  β = λ·e1/denom_mix
```

a difference of two nearly-equal `O(1)` quantities, and papered over the cancellation with a
`(μ−λ)t < 1e-6` switch to a two-term Taylor series carrying the magic constant `(5μ+2λ)/6`.

That switch is a **cliff**, and ★ **the direction is the opposite of the intuitive one — worth stating
because it is easy to get backwards.** BOTH arms are inadequate, in different ways: the Taylor arm is
truncated (relative error `O(t²)`), and the closed-form arm cancels (relative error `≈ 2·eps/(λt)²`).
At the PRODUCTION rates (λ=0.01, μ=0.011) the threshold sits at `t = 1e-3`, and the error **jumps
58,000× across it, with the CLOSED-FORM side being the bad one**:

| t | (μ−λ)·t | arm taken | abs err in `log γ` |
|---|---|---|---|
| 9.99e-4 | 9.99e-7 | Taylor | 1.309e-10 |
| 1.000e-3 | 1.000e-6 | Taylor | 1.312e-10 |
| **1.001e-3** | **1.001e-6** | **closed-form** | **7.591e-06** |
| 1.100e-3 | 1.100e-6 | closed-form | 7.516e-06 |

So the threshold did not protect the closed form — it *handed over to* it exactly where it starts to
fail. (And the Taylor side's 1.3e-10 is itself ~1e5× worse than the new form's ~1e-15, so neither arm
was good; the discontinuity is simply the most visible symptom.)

### The reformulation

With `d = μ−λ` and `φ(x) = eˣ − 1 − x`, the numerator collapses (using `d + λ = μ`) to

```
γ   = α · S / (denom_mix · (1−α)),     S = d·φ(λt) + λ·φ(−dt)
1−γ = μ · e1 / (denom_mix · (1−α))
```

The two `O(t)` terms of `S` — `dλt` and `−λdt` — cancel **symbolically**, so nothing cancels in
floating point: `φ ≥ 0` for every real argument and `d, λ > 0` on this branch, making `S` a sum of
two **non-negative** terms. `log(1−γ)` needs no `φ` at all — every factor is well-conditioned, so it
is now four exact logs instead of `log1p(−γ)` inheriting γ's cancellation error.

**Algebra verified EXACT**: identity vs definition at per-case precision sized to the magnitude of γ
itself — worst relative deviation **9.8e-92** over 175 `(λ, μ/λ, t)` cells spanning
`λ ∈ [1e-4, 3]`, `μ/λ ∈ [1.0001, 10]`, `t ∈ [1e-9, 100]`. A naive 80-digit check is **not enough**:
at `λ=3, μ=30, t=10` the *definition* returns exactly 0 (its `1 − 1` cancellation consumes all 80
digits) where the truth is ~1e-117, so the identity is strictly better even in high precision.

`φ(x)` itself (`numerics/math.rs exp_m1_minus_x` / `mathutil.ts expm1MinusX`) is **two
representations of one analytic function**, not a clamp and not a truncation:
`|x| ≥ 1` → the direct difference (`|expm1(x)|/|φ(x)| ≤ 2.4`, so ≤ ~2 ULP); `|x| < 1` → the Maclaurin
series `Σ_{n≥2} xⁿ/n!` summed until the running term falls below the partial sum's own ULP (no fixed
term count, no fitted constant). The arms agree to **≤ 6.0e-16 relative** throughout the overlap, so
the crossover introduces no step — the property that distinguishes it from the cliff it replaced, and
it is pinned by `expm1_minus_x_arms_agree_at_the_crossover`.

### Measured, in ABSOLUTE nats

A log-probability is **summed** into a log-likelihood, so absolute error is the metric that matters —
the relative-vs-absolute lesson from #191, applied again. (Reporting `log(1−γ)` *relatively* gives a
meaningless "1.5e+23" at `λ=1, μ=10, t=10`, where the truth is `−7.4e-40`, below f64 resolution
against 1, and both implementations correctly return `0`.)

Over a 300-cell `(λ, μ/λ, t)` grid:

| quantity | CURRENT worst ABS | NEW worst ABS |
|---|---|---|
| `log γ` | **inf** (1 cell) — worst finite **5.34e+01 nats** | **1.11e-14** |
| `log(1−γ)` | 5.81e-07 | 6.21e-15 |

At the production defaults (`μ = 1.1λ`), absolute error in `log γ`:

| λ | t | λ·t | CURRENT | NEW | ratio |
|---|---|---|---|---|---|
| 1e-4 | 1e-2 | 1e-06 | 1.31e-12 | 2.00e-15 | 657× |
| 1e-2 | 1e-3 | 1e-05 | **7.05e-06** | 2.45e-15 | 2.9e+09× |
| 1e-2 | 0.35 | 3e-03 | 4.99e-11 | 1.85e-15 | 27,080× |
| 1.0 | 1e-5 | 1e-05 | **7.05e-06** | 1.55e-15 | 4.5e+09× |
| 1.0 | 1.0 | 1.0 | 8.41e-16 | 9.59e-16 | 0.9× |

Two findings beyond the brief's framing:

★ **The cliff is SCALE-INVARIANT in `λ·t`**, confirming the predecessor's analysis: the worst error
sits at `λ·t ≈ 1e-5` for *every* λ. At the production `λ = 0.01` that is `t = 1e-3`, exactly the NJ
warm-start branch-length floor `ε = 1e-3`; at `insrate = 1e-4` it is `t = 0.1`, an ordinary branch
length.

★ **A SECOND, far more severe regime, not previously named.** At large `μt` with `κ = λ/μ ≪ 1` the
`1 − μβ/(λ(1−α))` cancellation becomes *total*: at `λ=1, μ=10, t=10` the old code returns
`log γ = −36.74` where the truth is `−90.11` — a **53-nat** error — and at `λ=3, μ=30, t=10` it
returns **`−∞`** for a finite `log γ ≈ −270.1`. Measured scope: 3 of 300 grid cells exceed 1e-3 nats,
all with `μt ≥ 60` and `κ ≤ 0.5`. At the production `μ = 0.011` that needs `t ≳ 5500`, so it is NOT
the production default; it is reachable on a chain with no branch-length prior (which CLAUDE.md
already notes can drift to huge lengths). The new form is 1.11e-14 there.

★ **The brief's warning about a ~5× regression at `t = 1e-6` does NOT reproduce.** Across the whole
production table the new form is better or equal at every cell except `λ=1, t=1` and `λ=1e-4, t=1e-5`,
where it is **1.1× worse** (9.59e-16 vs 8.41e-16) — both at the ULP floor, i.e. noise. Recorded
rather than smoothed over.

### Emulation validated against the real Rust measurement

The Python f64 emulation used for the tables above **reproduces the two golden cells' recorded
engine-vs-oracle deltas**: `4.995e-11` vs the cell's measured `4.906e-11` (t=0.35, 2% apart) and
`5.052e-12` vs `5.389e-12` (t=1.0, 7% apart). That is why the design numbers can be trusted before
the Rust build existed.

---

## 2. #194 — `yang_gamma_rates` at small α

### The defect

`inv_reg_lower_inc_gamma` bisected to an **ABSOLUTE** `|hi − lo| < 1e-14·(1 + |mid|)` from `lo = 0`.
The quantile behaves like `(p·Γ(a+1))^{1/a}` and so spans the whole exponent range as `a → 0`
(`1.2e-58` at `a = 0.02, p = 0.0625`), so for any root far below `1e-14` the function returned **the
bracket midpoint**. The 80-iteration cap was equally binding: arithmetic bisection of `[0,1]` bottoms
out at `2⁻⁸⁰ ≈ 8e-25`, so no iteration count could have reached `1e-58`.

The failure needs no arithmetic to see: `yang_gamma_rates(8, 0.02)` returned `r[0..3]` as **four
bit-identical values** (`1.2261815731969394e-12`) where the truth spans `1.2e-58 … 2.2e-16`.

### The reformulation

Bracket **geometrically** — grow `hi` by doubling until it is above the root, then shrink `lo` by
halving until it is below — which makes the initial bracket ratio exactly 2, after which arithmetic
bisection *is* relative (each step halves `(hi−lo)/lo`). Stop on `hi − lo < 1e-14·lo`. ~47 of the 80
iterations suffice at any `a`. No threshold, no fitted constant, uniformly accurate through `a → 0`.

### Measured, against 60-digit mpmath

| | worst RELATIVE | worst ABSOLUTE |
|---|---|---|
| CURRENT | 1.6e+106 (α=0.01, K=8) | **3.85e-02** (α=0.01, K=2) |
| NEW | **4.71e-14** (α=0.01, K=8) | **5.15e-15** |

over α ∈ {0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5} × K ∈ {2, 4, 8}. The residual `1/a` growth is
**inherent to the inverse problem** (`P ∝ xᵃ` ⇒ `rel(x) = rel(P)/a`) and is bounded by
`reg_lower_inc_gamma`'s own `1e-15` convergence test, not by the bracket.

`yang_gamma_rates(8, 0.02)`, before → after → truth:

| k | CURRENT | NEW | TRUTH | new rel |
|---|---|---|---|---|
| 0 | 1.22618157319693936e-12 | 1.22571371005578155e-58 | 1.2257137100557861e-58 | 3.8e-15 |
| 1 | 1.22618157319693936e-12 | 8.79937405935362622e-35 | 8.7993740593536373e-35 | 1.3e-15 |
| 2 | 1.22618157319693936e-12 | 1.08865246600211637e-23 | 1.0886524660021256e-23 | 8.5e-15 |
| 3 | 1.22618157319693936e-12 | 2.20440325982899171e-16 | 2.2044032598289972e-16 | 2.5e-15 |
| 7 | 7.99389526849270560e+00 | 7.99389526849830201e+00 | 7.9938952684983027 | 9.1e-17 |

**Emulation validated**: the emulated CURRENT `r[0]` for (K=4, α=0.05) is
`3.37259332353645776e-13`, matching the golden cell's recorded engine value **digit for digit**.

α is **always sampled** — there is no `--gamma-alpha` on either tier; it is drawn `Exp(1)` at
`sampleInitial` and then slid — so `P(α < 0.05) ≈ 4.9%` from the prior alone. The configuration is
reachable, which is why this was fixed rather than declined.

---

## 3. What the cliff removal bought, structurally

Two magic constants and two thresholds are **gone, not relocated, from the two `f64` tiers** (TS and
Rust — the definitive reference and the production engine). ⚠ **Scope correction, 2026-11-21: an
earlier version of this section claimed the sweep was complete and it was not** — see "What still
carries the retired scheme" below. The claim was refuted by a one-line `grep`, which is worse than no
claim; the bullets are now scoped to the tiers actually swept.

* `(5μ + 2λ)/6` — the Taylor correction coefficient. Gone from `ts/tkf.ts` and
  `rust/src/kernels/tkf92.rs`. (The earlier wording — "`grep` for it now returns only the comment
  explaining its removal" — was **false**: see below.)
* `(μ−λ)t < 1e-6` — the γ cliff, in both the real-space and log-space arms, **on the two `f64`
  tiers**. (The earlier wording said "on both tiers", which undercounts the project's own
  three-tier hierarchy — CLAUDE.md lists WebGPU/WGSL as a *paired* production acceleration tier.)
* `1e-14·(1 + |mid|)` — the absolute bracket tolerance, replaced by a relative one.
* Real-space `γ` is **deleted from Rust entirely**: `TkfIndelLogs` exposes only logs, and its one
  consumer was `log(γ)`, which the new form computes directly.

★ **Incidental: the old real-space and log-space γ DISAGREED in the degenerate κ ≥ 1 case.** For
`d = μ−λ ≤ 0` the condition `(μ−λ)·t < 1e-6` is trivially true, so the real-space γ took the Taylor
arm and returned a strictly POSITIVE `λt/2·(1 − …)`, while the log-space block's `muMinusLam <= 0`
branch returned `logGamma = −∞`, i.e. γ = 0. The new TS real-space form returns 0 for `d ≤ 0`,
matching the log block. Impact is nil in practice (κ ≥ 1 is a transient boundary proposal that the
κ-prior rejects, and `TKFProbs.gamma` has no consumer outside `tkf.ts`), so this is recorded as a
consistency improvement rather than a fixed bug.

### What still carries the retired scheme — ★ ALL CLOSED 2026-11-21

Named rather than left to a future `grep`, because the completeness claim above went stale within a
day of being written. **Every item below is now fixed**; they are retained as the diagnosis trail, and
a repo-wide `git grep` over 2082 files confirms no executable instance of the `(5μ+2λ)/6` coefficient,
the `1e-6` cliff, a γ-path Taylor branch, or `log1mexp(−log γ)` survives in any tier. The surviving
textual mentions are all either "this is what was retired" or a different function.

1. **`webgpu/kernels/wgsl/triad_transfer_build.wgsl` — ★ PORTED 2026-11-21.** It was LIVE EXECUTABLE
   CODE carrying the whole retired scheme verbatim, in a tier this finding's own completeness claim
   had not counted. ⚠ Two things worth keeping from the port: (a) **the f64 repair is WRONG for f32** —
   a bounded `α·S` product is *subnormal* in f32 (1.9e-44 at λ=1, μ=1.2, t=100, against a minimum
   normal of 1.18e-38), so that tier keeps the separated `log α + log S` and takes
   `log S = log d + λt` asymptotically, selecting on the INPUTS rather than on `is_finite` because
   WGSL leaves an overflowed f32 *indeterminate*; (b) **all four pre-existing parity cells sat at
   `(μ−λ)t ≥ 2.5e-4`, `λt ≤ 0.4`, so the retired branch was never once executed by the harness that
   certified the kernel** — its green PASS asserted nothing about it. Three cells were added (κ→1,
   `λt ≫ ln f32max`, and the production crossover), each proven to bite against the pre-port kernel,
   and all 9 now pass GPU-validated on real hardware. The original measurement below stands as the
   diagnosis. The `(μ−λ)t < 1e-6` threshold twice (real-space γ at `:86`, log-space at `:105`), the
   `(5μ+2λ)/6` coefficient at `:87` and `:106`, the cancelling closed form `1 − μβ/(λ(1−α))` at `:91`,
   and `log1mexp_f(-log_gamma)` at `:112` — the exact line the LaTeX amendment deleted. This now
   contradicts the *definitive spec*, whose new intro paragraph states that no identity subtracts
   nearly-equal quantities and none selects on the magnitude of a rate or a branch length.
   **Measured** (lines 43-116 transcribed into `numpy` `float32`, including the shader's own
   `expm1_f`/`log1p_f`/`log1mexp_f` series and its `f32` `ln 2` literal, vs mpmath `dps=60`, at the
   production λ=0.01/μ=0.011): worst `|Δ log γ| = 2.390e-02` at `t = 1.001e-3` — **~24× over the
   kernel's own declared `atol 1e-3`** (`:13`) — and `1.320e-02` at `t = 1e-3`. The cliff is directly
   visible: `log γ` **jumps `2.590e-02` across the threshold while the truth moves `2.000e-03`**, and
   the bracketing pair is `9.99e-4` (Taylor arm, `|Δ| = 2.4e-08`, fine) vs `1.001e-3` (closed-form
   arm, `|Δ| = 2.4e-02`) — reproducing this finding's own "**the closed-form side is the bad one**"
   result, one tier over. *Mitigating:* the dispatcher is imported only by its own parity harness
   (`ts/webgpu/scripts/run-triad-transfer-parity.ts`) and `scripts/test-gpu.sh`, nothing in the
   production path, so no shipped run is affected today; and the `clamp(…,0,1)` at `:91` means this
   tier carries #193 but is **immune to #196** (it cannot return `log γ = +∞`).
2. **Two PRESCRIPTIVE port specs that would propagate the retired scheme to the next tier** —
   `doc/plans/jax-port.md` (§"Special-case: γ catastrophic cancellation at small `(μ-λ)·t`", which
   gives the Python verbatim and instructs "Mirror it in JAX … with the same threshold and the same
   Taylor coefficients") and `doc/plans/rust-port-mixfrag-port-spec.md:46`/`:101`. This is the
   mechanism by which the WGSL copy exists, aimed at the next tier. ⚠ `jax-port.md` also
   mis-identifies its own regression test — and worse than "wrong file". It says "The TS regression
   test for this is `ts/__tests__/_diag_triad_logT_underflow.test.ts` … Per the project's
   bug-propagation policy, this regression test exists in every implementation tier." That file
   sweeps `TriadHMM` `logT[Dm→IM]` for an **underflow**, contains no γ-cliff assertion, and in fact
   asserts **nothing**: all six of its `expect` calls are `expect(true).toBe(true)` (it is a
   `_diag_`-prefixed printout). So the cited policy is satisfied by a test that cannot fail — the
   γ cliff has never had a regression test on any tier.

Neither is a shipped-run defect; both are documentation/tier debt against a now-definitive spec.
Production-path check, verified: `ts/webgpu/dispatchers/triad.ts` (which owns the only
`triadTransferScanWebGPU` export) is imported by **exactly one** file repo-wide — its own harness,
`ts/webgpu/scripts/run-triad-transfer-parity.ts`.

The two surviving `== 0.0` tests are **exact-zero tests on computed quantities** (the house
`if e1 == 0.0 { NEG_INF }` idiom), not epsilon guards: `S == 0 ⟺ γ` underflows to 0 (which also
subsumes the old explicit `t == 0` case), and `e1 == 0 ⟺ 1−γ` rounds to exactly 1. `S > 0` implies
`μt > 0` (since `S ≈ λdμt²/2` underflows well before `μt` does), which is what keeps
`(−μt) + (−∞) − … − (−∞)` from being NaN.

---

## 4. Measured blast radius

**Cross-tier identity PRESERVED.** `npm run build:wasm` ran in the same change as the native build
(both wasm targets moved `694eb02bd212de42…` → `f6eeee9a3ea4d71c…`, size −259 bytes, and the two
targets are identical to each other). Native `--reproducible` vs `npx tsx ts/cli/evolmoves.ts` on the
`mcmc/base-dna` argv is **byte-identical on `out.sto` AND the full per-iteration trace**. Both tiers
moved together, which is the property a native-only rebuild would have destroyed
(`[[wasm-rebuild-target-nodejs]]`).

**Golden fixtures.** `golden verify`: `KNOWN DEFECT=6 OK=27` → **`KNOWN DEFECT=3 OK=30`, exit 0**.
The arithmetic: three declarations cleared, so `6−3 = 3` and `27+3 = 30` over the same 33 cells.

The **red-on-arrival mechanism completed its cycle** exactly as T4.ABS designed it: on first run
after the fix, `verify` exited **6 (KNOWN DEFECT RESOLVED)** and named the three cells whose
declaration had become "the lie", instructing their deletion. A declared defect is therefore never
silently green *and* never red forever.

| cell | at_mint | now | err before → after |
|---|---|---|---|
| `kernel/tkf91-joint-log-prod-t0.35` | 96.242× bound | **0.003** | 4.906e-11 → 1.776e-15 (**27,600×**) |
| `kernel/tkf91-joint-log-prod-t1` | 29.960× bound | **0.005** | 5.389e-12 → 8.882e-16 (**6,070×**) |
| `kernel/gamma-rates-k4-a0.05` | 1.686× bound | **0.002** | 3.372e-13 → 4.441e-16 (**759×**) |

The three **out-of-scope** declarations are unchanged at their `at_mint` values — `expm-ecm61-t0.3`
(#191, 425.246) and the two lossy-`√π`-round-trip zero-generator cells (inf) — confirming the fix
did not leak.

★ **#194 also tightened every ALREADY-GREEN `gamma-rates` cell**, which is independent evidence that
the absolute tolerance was degrading accuracy across the whole α range and not only at small α:

| cell | before | after | |
|---|---|---|---|
| `gamma-rates-k4-a0.05` | 1.686 (declared) | **0.002** | 759× |
| `gamma-rates-k4-a0.1` | 0.358 | **0.011** | 32× |
| `gamma-rates-k4-a0.5` | 0.401 | **0.030** | 13× |
| `gamma-rates-k4-a2` | 0.383 | **0.092** | 4.2× |
| `gamma-rates-k4-a1` | 0.207 | **0.100** | 2.1× |
| `gamma-rates-k1-is-exactly-one` | EXACT | **EXACT** | unchanged (bit equality preserved) |

Consequently the tier's **bound-separation gap widened from 4.2× to 1701×**
(`the_bound_separates_good_implementations_from_the_declared_defects` now prints
`worst GREEN 0.250 of bound, closest DECLARED defect 4.252e2× ⇒ a gap of 1.701e3×`). The worst green
cell is no longer a `gamma-rates` cell at 0.401 but `expm-gtr-dna4` at 0.250, untouched by this work.
The α=0.05 cell had been "the closest call in the family"; it is now the second-best cell in it.

★ **PLAN CORRECTION.** The task brief predicted `KNOWN DEFECT=4 OK=29` on the premise that #193
carried one declaration. It carries **two** (t=0.35 *and* t=1), so **3 cells / 2 defect-ids** clear.
The observed 3/30 confirms the correction the rebase phase had already made.

### The four `mcmc` cells: zero accept flips

All four moved at the **trajectory-digest** layer only. Re-measured directly against the frozen
artifacts:

| cell | `out.sto` | `move-stats.tsv` | trace rows differing | max abs Δ `log_likelihood` | structural columns |
|---|---|---|---|---|---|
| `mcmc/base-dna` | UNCHANGED | UNCHANGED | 5/100 | 2.2737e-13 | all exactly 0 |
| `mcmc/gtr` | UNCHANGED | UNCHANGED | 13/100 | 1.2108e-11 | all exactly 0 |
| `mcmc/gamma4` | UNCHANGED | UNCHANGED | 59/100 | 2.8422e-13 | all exactly 0 |
| `mcmc/gy94-codon` | UNCHANGED | UNCHANGED | 20/20 | 2.8137e-11 | all exactly 0 |

`move-stats.tsv` is the per-move `proposed/accepted` counter table, so "UNCHANGED 4/4" is a **direct
measurement of zero accept flips**, not an inference. `tree_height`, `total_tree_length` and
`alignment_length` are `0.0000e+00` with **0 rows changed** on every cell. The chains, the sampled
alignments and the acceptance counts are identical; only the *reported* log-likelihood moved, by
≤ 2.81e-11.

Only the trajectory-digest broke because it hashes per-move `log_hr` bits — the most sensitive of
the three redundant artifact layers, exactly as T4.2 measured when it established that `out.sto`
alone is blind to a ~1-ULP shift.

⚠ **The four `mcmc` cells were re-baselined with `golden regen`, which BY DESIGN flips
`minted.oracle` from `ts-cli` to `rust-regen`** — the documented signal that a cell is no longer
certified against the reference implementation — and appends the prior artifact digests + prior build
block to the cell's append-only `history[]` together with the mandatory `--reason`. That is the
correct verb for an intentional re-baseline, and it preserves the audit trail. **Named follow-up, not
done here:** because native == TS is now independently PROVEN byte-identical on these argv (§4), the
four cells could be re-MINTED through `scripts/golden/mint.ts` to restore full `ts-cli` certification.
That was deliberately left to the reviewer rather than taken unilaterally, since a re-mint would
rewrite the history entry this re-baseline just created.

---

## 5. Guards, each proven non-vacuous by reintroducing the bug

`rust/src/numerics/gamma.rs` (3 tests) and `rust/src/numerics/math.rs` (3 tests). Both families were
re-run with the old implementation restored, and **every guard failed with its documented
signature**:

* `yang_gamma_rates_are_strictly_increasing_even_at_small_alpha` → `r[0]==r[1]==1.5810348420078998e-8`
  at (K=4, α=0.01). Strict monotonicity is the property an absolute stop condition destroys, and it
  needs **no reference value at all** — quantiles at strictly increasing `p` must strictly increase.
* `inv_reg_lower_inc_gamma_is_relatively_accurate_at_small_a` → returned `3.552713678800501e-15` (the
  bracket midpoint) against a reference of `3.55135810159927e-61`, rel `1.0e+46`.
* `yang_gamma_rates_span_the_true_orders_of_magnitude_at_small_alpha` → `r[0] = 1.2261815731969394e-12`,
  the exact pre-fix plateau. (Present because an ordering-only guard could be satisfied by eight
  barely-separated values near that plateau.)
* `expm1_minus_x_is_cancellation_free_where_the_naive_form_is_not` → rel `1.35e-8` at `x = 1e-8`. It
  also asserts that the naive `expm1(x) − x` **is** badly wrong at `x = 1e-11`, so the guard fails
  loudly if it ever goes vacuous.

★ The accuracy guard's reference is **oracle-free and in-Rust**: from the series
`P(a,x) = xᵃ/Γ(a+1)·(1 − a·x/(a+1) + O(x²))`, one substitution gives
`x ≈ x₀·(1 + x₀/(a+1))` with `x₀ = (p·Γ(a+1))^{1/a}` — sharing no code with the bisection (no
`reg_lower_inc_gamma`, no bracketing), so it needs neither mpmath nor a frozen fixture. Verified
against 150-digit mpmath at exactly its five test points: ≤ 3.3e-19, about 1e8× tighter than the
assertion. The **unrefined** `x₀` would only have been good to 5.1e-10 at `a = 0.1` — my first
attempt used it and the test failed on its own tolerance, not on the code, which is why the second
series term is carried and why the guard is restricted to `a ≤ 0.1` (the truncation grows to 3.5e-10
at `a = 0.2` and 8.7e-05 at `a = 0.5`).

---

## 5b. ★ A SIDE FINDING, and it is a real one: three T4.ABS mechanism tests were taken out by the fix

Fixing the defects broke **three tests of the known-defect machinery itself** — the machinery whose
entire purpose is to survive a defect being fixed. Two distinct causes, both now fixed in
`rust/tests/golden_kernel.rs`:

1. **Two mechanism tests BORROWED a live declaration, anchored BY NAME.**
   `kernel_refuses_a_known_defect_with_no_declared_scope` and
   `a_declared_known_defect_does_not_excuse_an_undeclared_entry` both did
   `spec_in(&idx, "kernel/tkf91-joint-log-prod-t0.35")` then
   `.expect("declares a defect")`, so deleting that declaration killed them with a bare `expect`
   message giving no hint why. This is [[hand-maintained-list-drift-class]] in a new place: **a
   mechanism test must not depend on which defects happen to be live.** ★ The repo already contained
   the right pattern — the *passing* sibling `kernel_fails_when_a_declared_known_defect_is_actually_fixed`
   SYNTHESIZES a declaration on a green cell using `cell.engine_at_mint.worst_label`, which is exactly
   why it survived. The scope-rule test now uses that pattern and can never be invalidated again.
   The non-excuse test genuinely **cannot** be synthesized (it needs a real over-bound entry to expose
   once the scope moves off it), so it stays anchored — but now to the zero-generator cell, with its
   label DERIVED from the cell and a `panic!` that explains what to do if that defect is fixed too.
   ⚠ `expm-ecm61-t0.3` (#191) cannot serve as that anchor: it declares `whole_value: true`, so it
   never exercises the label-scoped path.

2. **`the_bound_separates_good_implementations_from_the_declared_defects` asserted over
   `engine_at_mint`, which is frozen PROVENANCE.** For an undeclared cell it required
   `engine_at_mint.worst_fraction_of_bound ≤ 1.0` — but a cell minted against a broken engine keeps
   its over-bound at-mint value *forever*, including after the defect is fixed and the declaration
   correctly removed. So the three cleared cells failed the invariant **while being completely
   correct** (`gamma-rates-k4-a0.05 is at 1.686e0 of its bound at mint but is not declared a known
   defect`). The separation claim is about where the engine sits relative to the bound **now**, so the
   green side now reads a live `verify_kernel_cell` (the whole family verifies in 0.07 s) and
   additionally asserts the verdict is `Ok`. That makes the test *stronger*, not weaker: it now
   asserts the engine is inside bound today rather than that it was at mint.
   ⛔ The alternative — overwriting `engine_at_mint` with the post-fix value — was **rejected**: it
   would destroy the "this cell was minted against a broken engine" record and silently erase the
   before/after evidence that `verify` prints on every line (`at_mint 1.686` next to `worst 0.002`).

**The reusable lesson**: a test of a *mechanism for recording defects* must be independent of the
defect population, or the mechanism's test suite becomes a reason not to fix defects. The three
surviving declarations made this cheap to miss — the tests only broke because the fix cleared the
particular cell they happened to name.

---

## 6. What is NOT covered

* **No DB/flux re-proof was run**, deliberately: both defects perturb the target, not the
  reversibility with respect to it.
* **The downstream effect on `logL` is now measured but was NOT the claim being fixed.** The
  measurement is §4: ≤ 2.81e-11 nats on the four golden cells with zero accept flips. Whether some
  *other* configuration can amplify a 7e-06-nat `log γ` error into an accept flip is not asserted
  here; the `λ·t ≈ 1e-5` cliff sat at the NJ warm-start floor, so the pre-fix exposure was real, but
  quantifying it would need a dedicated sweep.
* **The large-`μt`, `κ ≪ 1` 53-nat regime is fixed but was never gated**, because no golden cell
  exercises `μt ≥ 60`. It is named here so it is not rediscovered as new.
* **Underflow of the smallest Γ quantile is unfixed and unfixable in f64**: for `a ≲ 0.0035` the true
  value is below `f64::MIN_POSITIVE`, `lo` halves to 0, the relative condition cannot fire, and the
  bounded loop returns a denormal or 0 — which *is* the correctly-rounded answer. Documented at the
  function rather than guarded.
* ~~**`φ`'s `|x| ≥ 1` arm is not exercised by the TKF91 call sites at production rates** (`λt` and
  `dt` are both ≪ 1 there); it is covered by the crossover unit test, not by a chain-level gate.~~
  ⛔ **FALSE — RETRACTED, see §8.** `λt` reaches **3008** on a live `reattachMtm` chain in
  `_diag_pswm_isolation` (branch length 100281 at λ=0.03), because a chain with no branch-length
  prior has no mechanism stopping a length runaway. The `|x| ≥ 1` arm is not merely exercised, it
  OVERFLOWS there, and that assumption is exactly why the overflow shipped.
* **The LaTeX amendment WAS proposed, approved and APPLIED (2026-11-21).** This bullet originally read
  "no LaTeX amendment is proposed here… flagged, not edited", on the reasoning that `doc/tex` specs
  γ's *definition* while the evaluation order is an implementation concern. That reasoning was wrong
  about this passage: `\secref{logspace}` is specifically the *evaluation* subsection and it specified
  the retired `1e-6` threshold NORMATIVELY, in a two-case `\begin{cases}` display — not merely in
  prose. The amendment (proposal now at `doc/archive/proposals/tkf-gamma-expm1-latex-amendment.md`)
  replaced the displays, the intro paragraph that introduced the threshold parameter, and the error
  analysis. ★ An adversarial four-lens verification of that amendment then found three FALSE claims in
  the first rendering of it — see §8 — so the amendment as it stands is the corrected text, not the
  originally drafted one.

---

## 7. Reusable lessons

1. **For a log-probability, measure ABSOLUTE error.** Relative error reported `1.5e+23` for a
   `log(1−γ)` whose absolute error was 2.2e-16 and whose truth was below f64 resolution. This is the
   #191 trap in the opposite direction, and it is now the second time it has misdirected a severity
   claim in this family.
2. **A high-precision check must be sized to the quantity, not to a fixed `dps`.** An 80-digit
   comparison of the γ identity against its own definition reported a relative deviation of `1.0`
   and then `4.7e+771` — because the *definition* loses the answer entirely at large `μt`. Only
   per-case precision (`dps ≈ μt/ln 10 + guard`) showed the identity to be exact.
3. **A cancellation with symbolically-cancelling leading terms has a canonical cure**: subtract the
   linear parts analytically and evaluate the remainder with `φ(x) = eˣ−1−x`. Any two-term regrouping
   of the *same* expression still cancels — three independent groupings were tried and all three
   reproduced the `O(t) → O(t²)` loss.
4. **A representation switch is not a clamp, but you must prove it.** The distinguishing property is
   that the two arms agree to a few ULP in the overlap (so the value is continuous), which a Taylor
   cliff does not. Assert it.
5. **A structural property can be a stronger drift guard than a numeric one, and needs no oracle.**
   "The rates must be strictly increasing" catches #194 by equality alone.

---

## 8. ★ FOLLOW-UP: the reformulation introduced an OVERFLOW at large `t` — three sites, one of them a SILENT sign inversion

Found by the tier-1 suite (5 failing tests) after §1–§7 were written. All three sites are the same
expression; all three are fixed by one exact algebraic rewrite, measured byte-neutral everywhere the
old form was representable.

### The mechanism

`S = d·φ(λt) + λ·φ(−dt)` contains `e^{λt}`, so **`S` overflows to `+∞` once `λt > ~709.78`**, while
`α = e^{−μt}` **underflows to 0 once `μt > ~745.13`**. The γ numerator is the product `α·S`, and
**which limit is hit first depends on `μ/λ`** — `745.13/709.78 ≈ 1.0498` is the dividing line. The
two sides fail *differently*:

| regime | what happens | `γ` | `log γ` |
|---|---|---|---|
| `μ/λ > 1.0498` (e.g. the production defaults, `μ = 1.1λ`) | `α` underflows first ⇒ `0 · ∞` | **NaN** (loud) | `+∞` |
| `μ/λ < 1.0498` (e.g. `μ = 1.001λ`) | `S` overflows first ⇒ `finite · ∞` | `clamp01(+∞) =` **1** | `+∞` |

The second row is the dangerous one: **γ = 1 where the truth is 9.65e-4**, and `log γ = +∞` — a
log-probability above zero, with the sign of the true limit (`γ → 0`, `log γ → −∞`) **inverted**,
flowing straight into the triad `drow` entries (`tkf92.rs:157`, `:253`). Silent, hence strictly
worse than the NaN.

⛔ **`engine-logsub-parity` is blind to this BY CONSTRUCTION**: TS and Rust share the expression, so
the differential tier was comparing `+∞` to `+∞`. Its 0.00e+0 is not evidence about large `t`.

### Three sites, not one

1. `ts/tkf.ts` real-space γ — the NaN the tier-1 `tkf.test.ts` spectrum cases caught.
2. `ts/tkf.ts` log-space `logGamma` — the `+∞`. **No test asserted `log γ ≤ 0`**, which is how it shipped.
3. `rust/src/kernels/tkf92.rs` log-space `log_gamma` — the same `+∞`. (Easy to miss by grep: the
   Rust spelling is `exp_m1_minus_x`, not `expm1MinusX`.)

### Is it reachable? Yes — measured on a live chain

`_diag_pswm_isolation` (protein-6, `λ=0.03`) reaches branch length **100281** ⇒ `λt = 3008`. Pre-fix
it dies with `logSampledMidpointPathProb returned NaN … t_lm = 27131.48` (`λt = 814`). A chain with
no branch-length prior has nothing stopping a length runaway, so this is not a synthetic corner.

### The repair — an exact rewrite, not a threshold

The overflow-free quantity is the PRODUCT, not `S` alone. From `α·e^{λt} = e^{−dt}`:

```
  α·S = d·(e^{−dt} − α(1+λt)) + λ·α·φ(−dt)
```

Every term is bounded (`e^{−dt} ≤ 1`, and the exponential `α` beats both linear factors). That form
**cancels as `t → 0`** (both terms → `1−dt`, an `O(t²)` result from `O(1)` operands) — precisely
where the direct product is exactly representable. So the two forms are selected on
**REPRESENTABILITY** (`Number.isFinite` / `is_finite`), each exact on its own side, **no fitted
constant**. The log path keeps the separated `log α + log S` where `S` is representable (it also
avoids underflowing the product when `α` is tiny and `S` modest) and takes a single `log(α·S)` from
the bounded identity where it is not.

⛔ **`α === 0` is NOT a fix** and must not be re-proposed: in the `S`-overflows-first regime `α` has
not underflowed, so the guard does not fire (γ stays 1), and at larger `t` in that same regime it
*does* fire and returns 0 where the truth is 5.81e-4. Wrong in both directions. Measured.

### ★ FOLLOW-UP TO THE FOLLOW-UP: the bounded product UNDERFLOWS — `−∞` where the truth is finite (open, 2026-11-21)

Found by the `\secref{logspace}` LaTeX verification, not by a test. The repair above fixed the
`+∞` but introduced its mirror image: the bounded identity is overflow-free, and it is also
**UNDERFLOW-prone**, because past the onset its dominant term is `d·e^{−dt}` and `e^{−dt}`
underflows to 0 once `dt > ~745`. The log path then takes `log(0) = −∞` for a `log γ` that is
perfectly finite. **MEASURED** at `λ = 0.01`, `μ/λ = 1.1`, `t = 1e6` (so `dt = 1000`): the f64
bounded product is exactly `0.0` ⇒ `log γ = −∞`, against mpmath `dps = 60` truth
**`−1002.397895`** — and the truth is not even extreme, it is `ln(d) − dt − ln(D)` to the digit.
Same shape as #196 (a limit replaced by an infinity) with the sign flipped, and for the same
reason: the *product* is bounded above but nothing bounds it away from zero.

**The fix is to evaluate `log S` in LOG SPACE** rather than to take a log of a product computed in
real space — `log γ = log α + log S − log D − log(1−α)` with `log S` assembled from the logs of its
two bounded terms, which at `dt = 1000` gives `ln(0.001) − 1000 + 4.5099 = −1002.397895` with no
intermediate below the f64 range at all. The real-space `α·S` identity stays where it is exact
(small `t`); it is only the *log* consumer that must stop routing through it. Another agent owns
the code change; recorded here so the defect is not re-discovered from the `−∞`.

### Measured against 80-digit mpmath

* **BIT-IDENTICAL to the direct product in 744 of 744** representable `(λ, μ/λ, t)` cells, for both
  the real-space and the log-space value ⇒ §4's blast-radius numbers and the §5 guards stand
  unchanged, and the two logHR goldens' shift is attributable to §1 alone (confirmed: the
  regenerated `bl` iter-5 hex `603845d8d9afe9bf` is exactly what the pre-repair tree produced; the
  fixtures' longest branch is 2.01/2.31, far below the onset).
* **0 non-finite results** over the sweep, vs **216** for the pre-repair form. ⚠ Scoped by the
  sweep's own grid, which tops out below `dt ≈ 745`: extend it and the `−∞` of the subsection above
  appears. "0 non-finite" is a statement about that grid, not about the whole domain.
* Over **378 cells of the `S`-overflows-first window**, worst relative error **3.53e-15**; the
  pre-repair form is wrong in **all 378**.

### A 4th, much smaller finding, reported not fixed

`log(1−γ)`'s new four-log form (`log μ + log E1 − log denomMix − log(1−α)`) has an ABSOLUTE error of
a few ULP of its largest summand, so where the true value is `0⁻` it rounds microscopically
**positive**: measured worst **+2.27e-13** (λ=1e-4, t=1e-300, summands ~700) and **≤ 1.4e-87** for
any reachable branch length `t ∈ [1e-9, 1e3]`. A different class from the `+∞` (which inverts a
limit); the gates therefore bound it by a **derived** `64·ε·max(1, |log α|, |log(1−α)|)` rather than
asserting `≤ 0` (false) or clamping.

### Gates (each proven non-vacuous by reverting)

* TS `ts/__tests__/tkf.test.ts` — `γ` and `log γ` stay probabilities across a 19-point `t` spectrum
  in **four** rate regimes incl. both sides of `μ/λ = 1.0498`; plus 5 mpmath cells asserting `γ` is
  **ACCURATE** past the onset, not merely finite. Reverted: 4 tests fail, incl.
  `γ … got 1, mpmath 0.000965` and `logGamma = Infinity > 0`.
* Rust `rust/src/kernels/tkf92.rs` — the same two, plus a `to_bits()` bit-identity sweep over 344
  representable cells. Reverted: `log_gamma = inf > 0 at lambda=0.01 mu=0.011 t=7.1e4`.

### Reusable lesson (6)

**A log-probability deserves a `≤ 0` assertion, and a probability a `[0,1]` one, across the whole
argument spectrum.** It costs nothing, needs no oracle, and is the one check that would have caught
this the day it shipped — the existing gates asserted finiteness of `γ` but said nothing whatever
about `log γ`. The corollary: when a reformulation introduces an unbounded intermediate (`e^{λt}`
here), the quantity to ask about is the one that was previously *bounded* — `γ` never exceeded 1,
but the expression now computing it passes through `e^{λt}`.
