# The absolute-reference test tier (`kernel` golden family) — what it is, and whether it would have caught the three defects that motivated it

**Date** 2026-11-19 (verification pass 2026-11-20) · **Branch** `rust-port-p0-kernel-gaps` @ `22215a1d`
**Plan** `doc/plans/rust-port-ts-retirement.md` Tranche 4 (`T4.ABS`)
**Artifacts** `rust/src/cli/golden_probes.rs`, `rust/tests/golden_kernel.rs`,
`rust/tests/golden/cells/kernel/*.json` (24 cells), `scripts/golden/reference/kernel_oracles.py`
(generation-time only), `evolmoves golden {verify,mint-kernel}`

> **Status of this document.** It records a VERIFICATION pass over an increment that was already
> built. Everything below that is stated as a number was re-measured here; two defects in the
> increment itself are recorded in §7, and two of the brief's own expectations turned out to be
> inverted (§4.2, §4.4).

---

## 1. What the tier is

A fifth golden family, `kernel`, alongside the four existing `mcmc` cells. A cell asks ONE kernel
question at NAMED inputs (`exp(Q·t)` on a given generator at a given branch length; the generator
itself; the Yang discretised-Γ rates; the TKF91 joint log-transition matrix), and compares EVERY
entry of the engine's answer against a frozen high-precision reference.

Three things make it a different instrument from everything else in the repo:

* **The oracle is not the engine, and not TypeScript.** `minted.oracle: "high-precision"`, with a
  committed mpmath generator whose sha256 is recomputed in Rust at mint AND at load. The verify path
  spawns nothing and compiles in no generation-time artefact; mpmath is a generation-time dependency
  only. **No new runtime or dev dependency** was added (`git diff rust/Cargo.toml rust/Cargo.lock`
  is empty; `BuildInfo::float_deps` stays at exactly 4).
* **The comparison has no threshold and no subsetting.** `compare_to_oracle` walks every entry; the
  bound is either `Exact` (which carries no number at all — bit equality) or `Derived` (a TAG into a
  Rust formula, with only the formula's declared inputs frozen). Every run prints the measured error
  as a FRACTION OF BOUND, for passes as well as failures, so degradation shows up as "now at 0.7 of
  bound" instead of flipping silently.
* **Known defects are DECLARED, SCOPED and COUNTED, and fail loudly when fixed.** A declaration
  names labels (or sets `whole_value: true`; an empty scope is refused), never excuses an undeclared
  entry, and flips to `KnownDefectResolved` (exit 6) the day the defect goes away.

Measured surface: **24 cells, verifying in 0.07 s**, 18 green at **0.013–0.401 of bound**, 6
declared defects at **1.686×–425×**.

## 2. Why the differential and golden tiers are both blind to this class

* **Differential gates** (`native-cli-*`, `engine-logsub-parity`) compare the native binary to
  `npx tsx ts/cli/evolmoves.ts`. TypeScript reaches the engine over wasm, so a KERNEL defect is
  shared by both legs BY CONSTRUCTION and the comparison is identically wrong on both sides. All
  three motivating defects (#189, #187/#190, the `+I` zero generator) sat inside a fully green gate
  suite.
* **Golden `mcmc` cells** freeze whatever the engine said. A wrong-but-stable engine mints a
  wrong-but-stable golden; T4.2's own design doc says a golden has "zero statistical power about
  correctness". The `mcmc` family's own `trust` is `single-oracle` on all four cells — and this
  increment did NOT change that field (what it adds is a `kernel coverage` cross-reference, printed
  every run, linking each `mcmc` cell to the kernel cells that now have an absolute reference for its
  numerics; measured: `mcmc cells with NO kernel coverage: none`).
* **Direct-value likelihood comparison cannot see sub-ULP-of-aggregate kernel error** — the `+I`
  finding measured `engine_log_sub_invariable` reading `0.00e+0` with the fix reverted, because
  ~1e-16 in one `logSumExp` term is 100× below 1 ULP of a logL of ~70.

The tier closes exactly one gap: "is this the arithmetic the mathematics says?", asked of a named
kernel value, answered by an implementation that shares no code with the engine.

## 3. The cells, their bounds, and the derivations

### 3.1 `Exact` — no tolerance at all (3 cells)

| cell | assertion | why representable | result |
|---|---|---|---|
| `gamma-rates-k1-is-exactly-one` | `yang_gamma_rates(1, 0.37)` is exactly `[1.0]`, as bits | K=1 is one category over the whole distribution, so its only mean-1 rate is 1.0 | **0.000** |
| `expm-zero-generator-is-exactly-identity` | `exp(0·t) = I` exactly, all 400 entries | `expm1(0)=0` exactly and `U Uᵀ=I`, so the identity-explicit form yields `P_sym = I` with nothing to round | **DECLARED** at 3 of 400 |
| `log-expm-zero-generator-is-exactly-log-identity` | `ln(exp(0·t))` is exactly `{0 diag, −∞ off}` | same | **DECLARED** at 3 of 400 |

The two zero-generator declarations are scoped to `P[9][9]`, `P[10][10]`, `P[16][16]` — the three
LG08 states the `+I` finding names — so the other **397 entries are still asserted EXACTLY**.

### 3.2 `Derived` — four formulas, each a tag into Rust (21 cells)

**`expm-backward-stable`** (11 expm cells; ⚠ this originally read "11 expm cells + 1 log cell", which
was a miscount — the only `reversible-log-expm` cell is the zero-generator one, and its bound is
`Exact`, per §3.1.  11 + 3 `rate-matrix` + 5 `gamma` + 2 `tkf` = the 21 `Derived` cells in this
section's own heading). As IMPLEMENTED:

```
allowed = n·u·(1 + ‖S‖₂·t)  +  (n+2)·u·‖Q‖_∞·t
```

Term 1 is backward stability of the symmetric eigensolve (`‖ΔS‖₂ ≤ n·u·‖S‖₂` ⇒
`‖exp((S+ΔS)t) − exp(St)‖ ≤ ‖exp(St)‖(e^{‖ΔS‖t}−1) ≈ n·u·‖S‖₂t`, with `‖exp(St)‖₂ = 1`) plus
`n·u·‖U‖² = n·u` for the two orthogonal matmuls. Term 2 is the engine's own f64 construction of `Q`
(one division by an n-term sum ⇒ `‖ΔQ‖/‖Q‖ ≤ (n+2)u`) propagated by the same perturbation argument.
`‖S‖₂` is the only frozen coefficient and is REFUSED if it exceeds the Rust-computed `‖S‖_∞` (for
symmetric `S`, `‖S‖₂ = ρ(S) ≤ ‖S‖_∞`, so an inflated value would widen the bound — i.e. weaken the
test rather than break it, which is why that direction needs an explicit refusal). `‖Q‖_∞` is
recomputed in Rust. ⚠ **The fixtures' prose originally described a THIRD term that is NOT implemented;
the prose was corrected and all 24 cells re-minted on 2026-11-20 — see §7.1 for the decision, the
measured immateriality of the term, and the two gates that now hold prose and code to the same
formula.** The two terms above are the whole allowance, and the prose now says so.

**`rate-matrix-construction`** (3 cells): `(n+2)·u·|truth| + n·u·scale`. An off-diagonal is one JSON
read plus at most one division by an n-term sum ⇒ `(n+2)u` relative; the diagonal is an n-term sum of
those ⇒ `n·u·scale` absolute. The absolute term is load-bearing because **3134 of ECM's 3660
off-diagonals are EXACTLY ZERO** and a relative metric is undefined there. These cells BISECT the
`expm` pipeline, and the bisection is observable: under the #189 perturbation (§4.1)
`rate-matrix-cat189` stays green at 0.047 while both `expm-cat189` cells blow out — "the generator is
fine, the exponential is wrong", read directly off the verdicts.

**`gamma-bisection`** (6 cells): `tol·(1+α|r_k|)/α + (k+2)·u·|r_k|` with `tol = 1e-14`. That is not a
chosen number: it is the ABSOLUTE bracket tolerance `inv_reg_lower_inc_gamma` itself declares
(`|hi−lo| < 1e-14·(1+|mid|)` after 80 bisections), propagated through `r = x/α`, plus the mean
renormalisation.

> **RE-DERIVED 2026-11-21, because #194 retired the mechanism this bound modelled.** The stop
> condition is now RELATIVE (`|hi−lo| < 1e-14·lo`), so the bracket term is relative and `α` cancels
> out of it; what carries the small-α amplification instead is the fact that the bisection brackets the
> root of the *computed* `P`, whose own declared `1e-15` convergence test is magnified by
> `1/s`, `s = d(log P)/d(log x) → α`. New form, with every coefficient a tolerance the shipped code
> declares: **`bound = (tol + δ_P/α + (k+3)·u)·|r_k|`, `tol = 1e-14`, `δ_P = 1e-15`.** ★ The `1/α`
> stand-in for `1/s` is MEASURED, not assumed: `s_k < α` at every quantile and as low as `0.40·α` at
> `α = 2`, so the WHOLE bound is understated by at most **1.20×** across the five cells, against
> `δ_P = 1e-15` being ~20–45× the few ULP the series actually achieves — a conservatism in the same
> direction and larger.

**`tkf-gamma-cancellation`** (2 cells): `8·u·(1+κ_γ)`, `κ_γ = (1−γ)/γ`. Derived: the subtrahend of
`γ = 1 − μβ/(λ(1−α))` IS `1−γ`, so `d(log γ)/d(log(1−γ)) = −(1−γ)/γ` and a half-ULP error in the
subtrahend lands in `log γ` magnified by exactly that; the 8 is the entry's flop count.

> **RENAMED `tkf-log-assembly` and RE-DERIVED 2026-11-21, because #193 deleted the subtraction.** The
> engine now computes `log γ = log α + log S − log D − log(1−α)` with `S = d·φ(λt) + λ·φ(−dt)`, a sum
> of two NON-NEGATIVE terms, so there is no cancellation left to condition and a condition-number
> bound describes a program that no longer exists. The replacement is a FLOP COUNT, because the
> reformulated assembly is `O(u)` uniformly: **`bound = 36·u·log_mag_max + 16·u`**, where
> `log_mag_max` is a new oracle input (the largest `|ln|` the assembly touches) and
> `36 = m + (m−1)·m` at `m = 6` primitive logs per entry, `16` the argument-rounding floor. ⚠
> `log_mag_max` is taken over the INTERMEDIATES, not the answers: `|log S| = 18.8` at `t = 0.35` where
> no entry exceeds 6.4. The re-derivation TIGHTENS the allowance 6.6× (5.10e-13 → 7.70e-14 at
> `t = 0.35`). ⚠ Also corrected here: the retired prose's `κ_γ ≈ 1e4 even at t = 1` was wrong by 50×
> in its own terms — `κ_γ = 2/(λt)`, MEASURED at 572.9 (`t = 0.35`) and 201.5 (`t = 1`), now carried
> as `diagnostics.cancelling_form_kappa_gamma` rather than asserted in prose.

### 3.3 Structural invariants on the FROZEN value — neither engine nor oracle

`stochastic` (`P_ij ∈ [0,1]`, **zero** tolerance), `rows-sum-1`, `rows-sum-0`, `offdiag-nonneg`,
`detailed-balance`, `identity`, `log-identity`, `log-probs-nonpositive`, `mean-1`, `k1-exactly-one`.
★ `stochastic` alone catches #189's `8.4e13` entry using neither the engine nor the oracle's
arithmetic, and that is pinned by a lib unit test that plants exactly that value.

### 3.4 Independent re-derivation of the frozen references (done in THIS pass)

The dominant risk of the tier is freezing a WRONG reference, which would make the bug immortal AND
protected. So the references were re-derived here by **my own code, a third route**, not by the
committed generator and not by importing it:

| cells | my independent route | worst relative disagreement vs frozen |
|---|---|---|
| `expm-gtr-dna4-t0.3` / `-t1e-09` | direct **Taylor series** at dps 80 (no scaling, no squaring, no linear solve) over an exactly re-derived `Q` | **3.96e-25** / 1.80e-25 |
| `expm-lg08-t0.3` / `-t1e-09` | same | 4.63e-25 / 4.45e-25 |
| `expm-cat189-degenerate-t0.3` / `-t1` | same (π_min = 3.3e-61) | 3.67e-25 / 2.57e-25 |
| **`expm-ecm61-t0.3`** (the #191 cell) | same, 61×61, 60 terms, 29 s | **4.92e-25** over all 3721 entries |
| all 6 `gamma-rates-*` | mpmath `gammainc` + 500-step bisection on the median quantile | 2.15e-15 (α=0.05 `r[0]`, a 4.8e-17 value); **≤3.6e-25 for α ≥ 0.5**; exact for K=1 |
| both `tkf91-joint-log-*` | the closed form at dps 60 | 6.6e-18 / 4.0e-18, and it CONFIRMS the identification `T[D][I] = log γ` |

So the frozen references agree with a fully independent implementation to the **full 25 significant
digits they record**. ⚠ Recorded because it cost time and is a reusable trap: my first attempt
disagreed with every expm cell at ~1e-16 and I nearly reported it as a fixture defect. The cause was
in MY checker — `mpf(repr(x))` re-interprets the shortest round-trip DECIMAL at high precision
instead of taking the exact binary f64 (`mpf(float(x))`). The committed generator does it correctly.
A high-precision cross-check of an f64-input kernel must ingest the inputs as exact binary.

## 4. Retroactive catch — would it have caught them?

Every row below is a MEASUREMENT: the fix was actually reverted, the lib and binary rebuilt, and the
tier re-run. The tree was restored after each and the final `golden verify` output is **byte-identical
to the pre-experiment baseline**.

### 4.1 #189 — the `PI_COND_FLOOR` guard (ill-conditioned π) — **CAUGHT, 9.2e27×**

Perturbation: `PI_COND_FLOOR = 1e-14 → 0.0`, so `pi_ill_conditioned` never fires and the degenerate
CAT profile (π_min = 3.3e-61) goes through the symmetrised eigensolve instead of Padé-on-Q.

```
FAIL kernel/expm-cat189-degenerate-t0.3 [ENGINE INACCURATE] worst 9.165e27 of bound @ 288 [P[14][8]]
  engine 4.19824225039915234e13  vs  truth 2.374185109720482938628211e-2
  |Δ| = 4.198242e13   allowed = 4.580615e-15   (400 entries compared, none excluded)
```

`-t1` likewise at 9.711e27×. Exit code 5; `cargo test --test golden_kernel` 15 passed / 1 failed.
The message names the kernel, the entry, both values, the allowance and the margin. And
`rate-matrix-cat189` stayed GREEN at 0.047 — the bisection localising the defect to the exponential.
Independently, the `stochastic` invariant would have flagged `4.2e13` with no oracle at all.

### 4.2 #187 / #190 — the pre-fix `U·diag(exp(λt))·Uᵀ` form — **CAUGHT, but NARROWLY (1.10×–1.68×), and this inverts the brief's expectation**

Perturbation: `.dexp_m1()` → `.dexp()` and the explicit `+= 1.0` identity add removed — exactly
`pre_fix_exp_at`.

| cell | fraction of bound | |Δ| | allowed | worst entry |
|---|---|---|---|---|
| `expm-gtr-dna4-t1e-05` | **1.682×** | 7.468e-16 | 4.441e-16 | `P[2][0]` |
| `expm-gtr-dna4-t1e-09` | **1.530×** | 6.793e-16 | 4.441e-16 | `P[2][0]` |
| `expm-lg08-t1e-05` | **1.250×** | 2.776e-15 | 2.221e-15 | `P[12][12]` |
| `expm-lg08-t1e-09` | **1.100×** | 2.442e-15 | 2.220e-15 | `P[12][12]` |

The four ordinary-`t` cells stayed GREEN (`gtr-t0.3` 0.145→0.485, `lg08-t1` 0.184→0.077): at `t = 0.3`
the cancellation is not significant, so only the small-`t` cells see it.

★ **The brief expected #191 to be the near-miss and #187 the clean catch. It is the other way round,
and the reason is structural, not incidental.** #187 is a RELATIVE-error defect: the pre-fix form
obtains an `O(t)` off-diagonal by cancelling the `O(1)` `U Uᵀ = I` part, so its fixed absolute
round-off `≈ ε` becomes a relative error `≈ ε/t`. This family's metric is ABSOLUTE by deliberate
choice (a peel consumes `Σ_j P_ij L_j`, so an entry contributes in proportion to its magnitude). An
absolute metric sees a roughly CONSTANT `~1e-16`-scale error from this defect while the bound's
dominant term `n·u` is also constant in `t` — so the ratio is flat at ~1.1–1.7× and does NOT improve
by freezing a smaller `t`. Measured confirmation of the flatness: GTR 1.682× at `t=1e-5` vs 1.530× at
`t=1e-9`. The detection actually happens on the DIAGONAL (`P[12][12]`), where the true value is ≈1 so
absolute ≈ relative, not on the small off-diagonals where the relative error is largest.

⚠ **And #187's catch is not uniquely attributable to this tier.** The pre-existing
`numerics::matexp::tests::exp_at_is_relatively_accurate_at_tiny_t` ALSO fails under the same
perturbation (measured: that test and `diag_133_expat_fingerprint` both FAILED), and it is the sharper
instrument — a derivation-free reference (`exp(Q·t)_ij → Q_ij·t`) with a RELATIVE metric at `t=1e-13`
and an in-test non-vacuity leg. Honest statement: for the #187 class the tier is a weak second
witness, and the gap it closes is that the pre-existing guard exists for `exp_at` ONLY, by hand, for
one fixture.

### 4.3 The `+I` zero generator — **CAUGHT, and BIDIRECTIONALLY**

This one is caught at HEAD, as a declared, counted failure: `engine 9.99999999999999889e-1` vs
`truth 1.0`, `|Δ| = 1.110223e-16` against a ZERO allowance, at `P[9][9]`/`P[10][10]`/`P[16][16]`, and
`logP[9][9] = −1.11022302462515654e-16` — the finding's reported diagonal, digit for digit. Two
perturbations prove the assertion is live rather than merely declared:

* **(a) re-point the declared scope** to three entries that are exact (`P[1][1..3][3]`) ⇒ hard
  `ENGINE INACCURATE` (exit 5), naming `every over-bound entry: P[9][9] (inf×), P[10][10] (inf×),
  P[16][16] (inf×)`. So the 397-entry exactness claim is real.
* **(b) APPLY the named fix** — take `p[(i,i)] = p_sym[(i,i)] directly`, skipping the lossy `√π`
  multiply-divide round-trip on the diagonal — ⇒ both cells flip to `KNOWN DEFECT RESOLVED` (exit 6)
  at `0.000` of bound, with the message instructing that the `known_defect` block be deleted.

⚠ The brief asked for the perturbation to be "the engine writes the EXACT identity for
`PeelBlock::Invariant`; perturb it to go through the generic eigensolve". That is not the shape here
and the distinction matters: the cell does not go through `PeelSpec` at all — it probes
`reversible_exp_cached(...).exp_at(t)` on an identically-zero generator DIRECTLY, i.e. the code path
TypeScript took when it folded the invariant class as a zero `DenseRateMatrix`. Both cells' own notes
say so: the Rust production `+I` path bypasses this (`PeelSpec::block_rev(PeelBlock::Invariant)` is
`None`) and TS was fixed by short-circuiting `DenseRateMatrix.zeroGen`, so these cells assert a kernel
property currently protected by two independent guards on two tiers — which is what a frozen cell is
for, and the cells say it rather than implying production is broken today.

★ **A by-product worth Ian's attention.** Under fix (b) the four small-`t` expm cells go to
**EXACTLY 0.000 of bound** (|Δ| 7.6e-21, 7.2e-25, 3.7e-20, 3.7e-24, down from 0.250/0.250/0.050/0.100)
— the diagonal round-trip is the dominant residual there — while `mcmc/gtr` and `mcmc/gy94-codon`
report `ENGINE CHANGED`. That is the full decision picture in one run: the kernel family says the fix
is correct and materially more accurate, the `mcmc` family says it re-baselines two frozen chains.
Exactly the "broad deliberate re-baseline on both tiers" CLAUDE.md records as Ian's call.

### 4.4 #191 — nalgebra `symmetric_eigen` at A=61 — **CAUGHT, 425×, and this too inverts the brief's expectation**

The brief expected a near-miss ("~1e-11 absolute and ~1.8e-15 at a peel step"). Measured: the
matrix-level cell flags it at **425.246× the derived bound**, |Δ| = 1.197532e-11 at `P[15][36]`
(engine `1.20645346056542503e-5` vs truth `1.206454658096978025024368e-5`) — reproducing the
finding's 1.198e-11 to four digits from an oracle that shares no code with it, and confirmed here by
my own independent Taylor route to 4.9e-25.

**The bound is not fitted to catch it**, and that is checkable rather than assertable: ONE formula
serves all 12 `expm` cells; seven of them are GREEN at 0.013–0.401 of bound on four different
generators at four branch lengths, and `expm-ecm61` is the only one over. A bound tuned to catch ECM
would have had to be tuned per-cell, and `kernel_question_digest` covers the bound, so changing one
reports `FIXTURE STALE` and forces a re-mint with a new written derivation.

Non-vacuity for this `whole_value` cell runs the other way, and was measured: forcing
`pi_ill_conditioned → true` so that EVERY generator goes through Padé-on-Q (the finding's named fix)
takes it from **425.246× over bound to 0.028 OF bound** (|Δ| 1.198e-11 → 7.772e-16, a ~15,000×
improvement) and the cell reports `KNOWN DEFECT RESOLVED`. So the cell independently confirms both the
defect and its proposed remedy, and will force the declaration's deletion the day the remedy lands.

## 5. Non-vacuity, per cell

Every one of the 24 cells was made to fail by a deliberate perturbation. 16 fell to one combined
engine perturbation applied across the five probe families; the other 8 needed targeted ones.

| cells | perturbation | verdict / margin |
|---|---|---|
| `expm-cat189-degenerate-t0.3`, `-t1` | `exp_at`: `t → t·(1+1e-12)` | INACCURATE 57.200×, 39.890× |
| `expm-gtr-dna4-t0.3`, `-t1` | same | INACCURATE 213.444×, 102.059× |
| `expm-lg08-t0.3`, `-t1` | same | INACCURATE 53.119×, 27.288× |
| `expm-gtr-dna4-t1e-05`, `-t1e-09`, `expm-lg08-t1e-05`, `-t1e-09` | §4.2 pre-fix `exp` form (the `t`-scale perturbation is INVISIBLE at tiny `t`: `‖Q‖·t·1e-12 ≈ 1e-21`) | INACCURATE 1.682×, 1.530×, 1.250×, 1.100× |
| `expm-ecm61-t0.3` (`whole_value`) | §4.4 force Padé-on-Q | KNOWN DEFECT RESOLVED, 0.028 of bound |
| `expm-zero-generator-...`, `log-expm-zero-generator-...` | §4.3 (a) re-point scope / (b) apply the named fix | INACCURATE inf× / KNOWN DEFECT RESOLVED |
| `rate-matrix-cat189` | `build_gtr_q` result `×(1+1e-13)` | INACCURATE 21.388× |
| `rate-matrix-lg08`, `-ecm61` | `load_model_dense_json` `q ×(1+1e-13)` | INACCURATE 21.401×, 7.268× |
| `gamma-rates-k1-is-exactly-one` | `yang_gamma_rates ×(1+1e-11)` | INACCURATE inf× (zero allowance) |
| `gamma-rates-k4-a0.1`, `-a0.5`, `-a1`, `-a2` | same | INACCURATE 275.027×, 558.928×, 663.483×, 751.042× |
| `gamma-rates-k4-a0.05` (scoped to `r[0]`,`r[3]`) | `yang_gamma_rates +1e-11` — ADDITIVE, so it reaches the UNDECLARED small rates (the multiplicative one leaves `r[1]`,`r[2]` in bound) | INACCURATE 51.686× |
| `tkf91-joint-log-prod-t0.35`, `-t1` | `tkf91_joint_log_transition +1e-9` on every finite entry | INACCURATE 2057.978×, 5560.010× (the `-t1` worst at `T[D][M]`, i.e. an UNDECLARED entry) |

Plus 10 fixture-side controls already in `golden_kernel.rs`, each verified to fail for the right
reason: 12 edit/tamper cases, a frozen reference violating its own invariant (planted as an 8.4e13
entry), an inflated frozen `‖S‖₂`, a changed input ⇒ `FIXTURE STALE` naming `t`, a changed BOUND ⇒
`FIXTURE STALE`, and three unscoped-declaration refusals.

**Separation, measured:** worst GREEN cell **0.401** of bound, closest DECLARED defect **1.686×** ⇒ a
gap of **4.200×**. ⚠ That is the family's tightest call and it narrowed the gap from 74.6×; a green
cell reaching its bound makes
`the_bound_separates_good_implementations_from_the_declared_defects` fail with "re-derive it; do NOT
widen it by a round number".

## 6. Gates

| gate | result | baseline | verdict |
|---|---|---|---|
| `cargo test --release --features cli` | **292 passed / 0 failed**, 17 binaries, exit 0 | 266/0 | +26, exactly additive (17 in `golden_kernel.rs`, 1 in `golden_mcmc.rs`, 8 lib unit tests in `cli::golden_probes::tests`); lib subtotal 208 → **216**.  ⚠ As first measured this read **289/0** with 16 / 0 / 7; the §7.1 + §7.4 fixes (2026-11-20) added the three drift/refusal guards |
| det-math clippy, lib | exit 0 | exit 0 | unchanged |
| det-math clippy, `--features cli` | exit 0 | exit 0 | unchanged |
| tier-1 fast suite | 363 passed / 1 failed / 2 skipped of 366 suites; 3199 / 1 / 7 of 3207 | 364/366, 3200/3207 | **at baseline** — the single failure is `ts/wasm/__test__/smide-forward-shim.test.ts`'s RSS-delta check (`grewNoFree` 62.7 vs the +80 MB margin), the flake CLAUDE.md names; I was running a 61×61 mpmath job concurrently. **Re-run alone: 15/15 PASS.** |
| `npx jest native-cli- --runInBand` | **73 suites / 741 tests, 0 failures**, 2279 s, exit 0 | 73 / 741 | **at baseline**, exactly additive |
| `evolmoves golden verify` | exit 0, `KNOWN DEFECT=6 OK=22` | — | byte-identical before and after every perturbation experiment |
| `npm run typecheck` | exit 0 | exit 0 | unchanged |

**TS-independence** (the Phase-4 point). Command, exactly as run:

```
env -i PATH=/tmp/.../t4abs/emptybin  rust/target/release/deps/golden_kernel-1173344ed0748844 --nocapture
```

with the PATH directory empty — verified by
`env -i PATH=<emptydir> /bin/sh -c 'command -v node npx tsx npm sh bash python3'` → **exit 127**, so
not even `sh` resolves from it. **Result: 16 passed / 0 failed, exit 0.** The sibling `golden_mcmc`
binary under the same environment: **12 passed / 0 failed, exit 0**. (Re-measured after the §7.1 +
§7.4 fixes with the same command and the same empty PATH, against the rebuilt binaries: **17 / 0** and
**13 / 0**, both exit 0.  ⚠ Run the BUILT TEST BINARY, never `env -i cargo test` — the latter needs a
toolchain on PATH, so it would test the harness instead of the tier.) A structural test
(`the_kernel_harness_spawns_nothing_at_all`) additionally forbids any child-process type or
`include_str!`/`include_bytes!` of a generation-time artefact in the verify path, with its needles
assembled at runtime so the guard is not stated in the text it guards.

**The `engine-logsub-parity` backstop is a FORMALITY here and was not run.** The stated condition is
"if and only if no `rust/src` numeric path changed". Measured:
`git status --porcelain | grep -E 'rust/src/(engine|numerics|kernels|models)/'` returns **nothing**;
the only `rust/src` changes are `cli/golden.rs`, `cli/mod.rs`, `cli/golden_probes.rs` (new) and the
two `bin/evolmoves` files. The perturbation experiments of §4–5 DID touch numeric paths, and all were
reverted with `git checkout`; the post-restore `golden verify` output is byte-identical to the
pre-experiment baseline and the full cargo suite is back at 289/0. No `npm run build:wasm` was run at
any point, so neither wasm artifact was ever built from perturbed source.

All gates were re-confirmed AFTER the perturbation experiments of §4–5 were reverted: a second full
`cargo test --release --features cli` reads **289 / 0** over 17 binaries, both clippy gates exit 0,
and `golden verify` is byte-identical to the pre-experiment baseline for the third time. No
`rust/src` numeric file carries a modification; `git status` shows exactly the files the increment
itself touched, plus this document.

⚠ One PRE-EXISTING doc staleness noticed in passing, not caused by this increment: CLAUDE.md's
"Current state" tier-3 line records `native-cli-*` at **72 suites / 732 tests** (re-measured
2026-11-01), while the measured figure today is **73 / 741**. One suite / nine tests landed after
that measurement and the line was not bumped. The T4.ABS landmark correctly adds no jest tests, so
this is not its drift — but the line should be corrected while the rest of the doc-sync happens.

## 7. Defects found IN the increment

### 7.1 The `expm` bound's written derivation did not match the code that computes it — **FIXED**

> **RESOLVED 2026-11-20 (prose corrected, 24 cells re-minted).** Ian's call, and the one implemented:
> **correct the PROSE to the two-term bound that is implemented; do NOT add the third term.** The
> reasoning is now part of the frozen argument rather than a decision recorded elsewhere — the
> implemented bound is TIGHTER, so the omission can only ever cause a false FAIL and never a false
> PASS; adding the term would LOOSEN it and erode the family's headline separation (worst green cell
> 0.401 of bound vs the closest declared defect at 1.686×, a gap of 4.200×) for a term that changes no
> verdict; and the honest justification for the fold is that term 1's `p(n) = n` is a conservative
> stand-in for the backward-stability polynomial whose slack is MEASURED (a good implementation
> consumes ≤ 12% of term 1, leaving ~88% unused — an order of magnitude more than the ≤ 4.2% the
> asymmetry residual would need). The `sym_asym` and symmetrised-eigen numbers stay as DIAGNOSTICS,
> which is what calibrates the fold, so no measured fact was dropped.
>
> **What changed.** `BOUND_ARGUMENTS["expm-backward-stable"]` in the generator (the single source of
> the frozen prose) plus the three other places that repeated the "carried as a TERM IN THE BOUND"
> claim (the module docstring's defence 2, `max_s_asymmetry`'s docstring, and the comment above
> `sym_eigen_worst_abs_dev`); the `bound_allowed` doc comment in `rust/src/cli/golden_probes.rs` gained
> the same argument, so the reasoning sits where the formula is implemented.
>
> **The re-mint.** Editing the generator moves its sha256, which `load_kernel_cell` RECOMPUTES, so all
> **24** cells — not just the 11 carrying this bound (see §3.2: the original text's "12" double-counted
> the zero-generator log cell, whose bound is `Exact`) — were refused at load (`GOLDEN UNTRUSTED`, "the generator
> has been edited since this value was derived … Re-run the generator and re-mint") and were re-minted
> from a fresh generator run. ⚠ Note the verdict: the mechanism that forces the re-mint here is the
> **generator hash**, not `FIXTURE STALE` — `kernel_question_digest` covers the `Bound` enum (the
> formula NAME), not the prose, so the question digest is unchanged, as it should be: the question did
> not change, only its written justification. Measured: every cell's `oracle` block (values_dec,
> values_hex, round_residual_ulp, bound, bound_inputs, cross_checks, diagnostics, invariants) is
> **identical** to the pre-edit cell, 24/24, and the per-cell `engine_at_mint` margins are
> **byte-identical** before and after, 24/24 — ECM61 stays at **425.246×** (not the 415.6× the
> three-term bound would have given), the zero-generator cells at `inf`, tkf91 at 96.242× / 29.960×,
> `gamma-rates-k4-a0.05` at 1.686×, and the worst green cell at 0.401. `golden verify` is back at
> **`KNOWN DEFECT=6 OK=22`, exit 0**.
>
> **And the drift itself is now gated, not just repaired** — this was the
> [[hand-maintained-list-drift-class]] on a bound's audit trail, so the fix is a mechanism:
> * `BOUND_FORMULA_EXPR` (`golden_probes.rs`, three lines above the `match` that implements it) declares
>   each formula's ASCII shape ONCE, and the new
>   `kernel_bound_prose_states_the_formula_the_code_evaluates` (`golden_kernel.rs`) asserts every
>   `Derived` cell's prose contains it VERBATIM — plus the complement, that no prose states
>   `n*(asym/2)*t` as a term OF the bound. It asserts no number, so it is not a tolerance; and it
>   refuses to pass vacuously (≥ 21 `Derived` cells must be checked).
> * `the_expm_bound_tracks_its_derivation` now pins the implemented allowance EXACTLY at `t > 0`
>   (`20u(1+2.1162·0.3) + 22u·6·0.3`). Its previous strongest check was `at(t = 0) == n·u`, which a
>   `·t` term — exactly the drifted one — vanishes from, so a third term could have been ADDED to the
>   code without failing anything either.
> * `every_registered_probe_and_bound_formula_is_exercised` now requires a `BOUND_FORMULA_EXPR` entry
>   per registered formula (and no orphans), so a NEW formula cannot ship with prose nothing checks.
>
> **Non-vacuity of all three, MEASURED by reintroducing exactly the defect each catches** (tree
> restored and re-validated after every one): re-inserting `+ n*(asym/2)*t` into ONE cell's prose ⇒
> `kernel_bound_prose_states_the_formula_the_code_evaluates` FAILS naming the term and the cell;
> rewriting that prose to state a different formula (`bound = 4*n*eps*(1 + ||S||_2*t)`) ⇒ it FAILS
> printing both the prose and the declared `BOUND_FORMULA_EXPR`; adding the third term to
> `bound_allowed` itself (`+ n*(6.1e-17/2)*t`) and rebuilding ⇒ `the_expm_bound_tracks_its_derivation`
> FAILS on the equality (`left 8.209601605592987e-15`, `right 8.026601605592987e-15`) — a perturbation
> the pre-fix version of that test passed.
>
> **★ Two more inherited prose claims were corrected in the same pass, found by checking the frozen
> text against each cell's own `diagnostics` block.** The `expm` argument is ONE string frozen into
> every cell on that bound, so a number true of one fixture reads as universal: it said `asym` is
> "EXACTLY 0 for a `build_gtr_q` generator" (those cells' own `sym_asym` reads ~1.6e-61 — the oracle's
> dps-60 round-off, not a property of the model) and that the symmetrised-eigen deviation is "8.2e-18
> on LG08, FLAT across dps" (8.206e-18 at `t = 0.3`, but **1.379e-17** at `t = 1`, and **3.2e-32** on
> the degenerate CAT profile, where the de-symmetrisation's own `1/√π_min` amplification dominates at
> any precision — #189's mechanism, visible in a diagnostic). Both now state the family's measured
> range and name `oracle.diagnostics` as the authority. **Every numeric claim in the corrected prose
> was then re-checked against the frozen artifacts**: 11 cells on the bound; term-3 shares 4.20%
> (LG08 t=1) / 3.09% (LG08 t=0.3) / 2.32% (ECM) with 8 cells under 0.01%; `asym` 6.1e-17 / 7.1e-17 /
> ~1e-61 / ~1e-62; the eigen deviations above; and ECM61 reading **415.6×** with the term against
> 425.246× without — the figure the decision rests on, recomputed from the cell rather than quoted.
> (This is why the cells were minted three times in one session: each prose correction moves the
> generator hash and therefore re-mints all 24.  The margins are identical across all three.)
>
> The original report follows.

Every `expm` cell's `derivation.bound_argument` describes a **three**-term bound —
`n·u·(1+‖S‖₂t) + (n+2)·u·‖Q‖_∞·t + n·(asym/2)·t` — with a paragraph of justification for term 3 (the
input asymmetry: `ReversibleExp::new` force-averages `S`'s off-diagonals and a model file's `subrate`
is reversible only to f64) ending "asym is RECOMPUTED in Rust, never frozen".

**There is no `asym` term in `bound_allowed`, and no such field on `ProbeAux`** (`n`, `q_inf_norm`,
`s_inf_norm`, `scale` only). `sym_asym` exists only in the cells' `diagnostics` block. The unit test
`the_expm_bound_tracks_its_derivation` pins the TWO-term formula.

Direction and materiality, measured: the implemented bound is TIGHTER than documented, so it cannot
cause a false PASS. The missing term is **0% of the allowance on 9 of 12 cells** (where asym is
~1e-61) and at most **4.2%** (`expm-lg08-t1`; `expm-ecm61` 2.3%, `expm-lg08-t0.3` 3.1%). Adding it
changes no verdict: ECM61 would read 415.6× instead of 425.2×, and no green cell moves.

It is still worth fixing, because the prose IS the tier's defence against a chosen tolerance — the
provenance test asserts `bound_argument.len() > 200` precisely so the bound is an argument rather than
a label — and an audit trail that misdescribes the implementation undermines that. Two honest
resolutions: implement term 3 (plumb `asym` onto `ProbeAux` and recompute it in Rust as the prose
claims), or cut term 3 from the prose and say that the force-averaging residual is folded into term 1.
The first is what the prose promises. Either is a question change for all 12 cells
(`kernel_question_digest` covers the bound) ⇒ `FIXTURE STALE` ⇒ a re-mint, which is the mechanism
working.

### 7.2 Two count misstatements in the handover

* "The lib subtotal is 208 (+7)" — 208 is the PRE-change subtotal; it was **215** as measured here
  (and is **216** after the §7.1 / §7.4 fixes added one more lib unit test). The total 289 and the
  delta +23 were correct as measured here; both moved to 292 / +26 with those fixes.
* The claim that the kernel family "upgrades cells from single-oracle to genuinely cross-checked"
  overstates what shipped: the four `mcmc` cells' `trust` field is still `single-oracle` (census:
  `4 single-oracle, 0 independent, 24 high-precision`). What shipped is the `kernel coverage`
  cross-reference printed every run. The weaker, accurate claim is the one the code makes.

### 7.3 An orphaned build-phase sweep was still running, and its own output is invalid

Found while diagnosing why the timing-sensitive gates were slow: a `sweep.sh` fan-out from the build
phase ("T4.1 job-2 re-measure: Throughput vs Audit, post-#190", `xargs -P 5` over
`scratchpad/t4abs/cellsC.txt`) was **still running after ~5 hours**, orphaned (PPID 1, its parent
shell gone), with one `evolmoves mcmc` child pinned at 100% CPU under a `timeout 7200`.

Two consequences, both measured:

* **It contaminated the gates.** It is the reason tier-1's `smide-forward-shim` RSS-delta check failed
  (`grewNoFree` 62.7 MB against a +80 MB margin) — that suite is documented as flaky on a loaded box,
  and the box was loaded by a process the brief said was not there ("CPU FREE"). Re-run alone: 15/15
  PASS. Correctness gates are byte/value comparisons and are unaffected by load; only the one RSS
  heuristic and wall-clock durations were.
* **★ Its own results are garbage, and that is the more important half.** It invokes the SHARED
  `rust/target/release/evolmoves`, which I rebuilt **six times** during §4–5 with deliberate numeric
  perturbations (`PI_COND_FLOOR = 0`, the pre-#190 `exp` form, a diagonal-skipping de-symmetrisation,
  a `t`-scale, a perturbed `build_gtr_q`/`load_model_dense_json`/`yang_gamma_rates`/
  `tkf91_joint_log_transition`, and force-Padé). Anything it wrote into `scratchpad/t4abs/runs/` after
  ~03:00 is a measurement of a deliberately-wrong engine. I killed the process tree and dropped a
  `README_INVALID.txt` in that directory.

**Reusable lesson:** a perturb-rebuild-restore experiment and ANY concurrent consumer of
`target/release/<bin>` are mutually exclusive — the binary is shared mutable state. Before starting
one, enumerate processes **by binary path** (`ps -eo args | grep <abs path>`), not by name, and kill
or wait out anything holding it. Orphaned background fan-outs survive the agent turn that launched
them, so "the build phase finished" does not imply "the build phase's processes finished".

### 7.4 `golden regen` on a kernel cell refused for the wrong stated reason — **FIXED**

> **RESOLVED 2026-11-20.** `regen` now dispatches on `spec.probe.is_some()` — the SAME predicate
> `verify` uses — and refuses by name through the single-sourced
> `probes::regen_refused_for_kernel_cell`, which states the true reason: a kernel cell has no regen
> path because there is no legitimate re-baseline of a mathematical truth; if the engine disagrees the
> ENGINE is what changed (`verify` already reports that as `ENGINE INACCURATE`, exit 5); and if the
> REFERENCE is believed wrong, what changes is the generator and its cross-check route, after which the
> cell is RE-MINTED — with the `mint-kernel` invocation spelled out. Measured, exit 1, nothing written:
>
> ```
> evolmoves: golden regen: refused for kernel/expm-lg08-t0.3 — a kernel cell has NO regen path, and
> that absence is the family's whole point.  `regen` RE-BASELINES a cell to whatever the engine says
> today; a kernel cell's frozen value is a HIGH-PRECISION reference computed independently of the
> engine, and there is no legitimate re-baseline of a mathematical truth.  …
> ```
>
> **★ Fixed as a MECHANISM, not an instance: the SIBLING verb had the same hazard.** `golden mint` is
> the `mcmc` family's mint (its authority is byte agreement with the reference CLI at a named argv) and
> it also routed a kernel cell into the `mcmc` path, where `run_cell` would have spawned the binary with
> that cell's empty `argv`. Both verbs now take the one `probe`-presence dispatch, so `verify`, `mint`
> and `regen` share a single notion of "which family is this" and a future fourth verb cannot quietly
> re-open it; `mint` points the user at `mint-kernel` (`mint_refused_for_kernel_cell`). The mirror
> direction — `mint-kernel --cell mcmc/...` — was already correct and named, and was re-measured:
> `mint refused for mcmc/base-dna: the index entry has no \`probe\` block`.
>
> **Pinned on the MESSAGE, per the repo's own rule** (an exit code cannot say WHICH guard fired):
> `golden_regen_and_mint_refuse_a_kernel_cell_by_name` (`rust/tests/golden_mcmc.rs`, which already
> spawns only `CARGO_BIN_EXE_evolmoves`) asserts, per verb, that the refusal states the true reason,
> that the OLD FALSE claim is gone (`does not parse` / `missing field` — the needles that would come
> back the moment the verb is mis-dispatched again), that the exit code is 1, and that the frozen cell
> on disk is **byte-unchanged** by the refused re-baseline. The wording is additionally pinned at its
> single source by the lib unit test `the_kernel_cell_refusals_name_the_real_reason`.
>
> **Non-vacuity, MEASURED:** with the `probe`-presence dispatch deleted from both verbs and the binary
> rebuilt, the new test FAILS and prints the ORIGINAL defect verbatim —
> `GOLDEN UNTRUSTED [kernel/expm-cat189-degenerate-t0.3]: refused at load — the cell file … does not
> parse: missing field \`argv\` at line 41 column 3` — so the gate catches this exact regression and
> not something adjacent to it. Tree restored, rebuilt, and `golden verify` re-confirmed
> byte-identical afterwards.
>
> The original report follows.

The design claim "`WriteMode::Regen` is refused outright for this family" is true in substance:
`write_kernel_cell` takes no `WriteMode` parameter at all, so no regen path for a kernel cell exists.
But the CLI entry point routes `golden regen --cell kernel/...` through the `mcmc` loader, so the
user-facing refusal is:

```
GOLDEN UNTRUSTED [kernel/expm-lg08-t0.3]: refused at load — the cell file …/expm-lg08-t0.3.json
does not parse: missing field `argv` at line 20 column 3.
```

Exit 1, so the capability is closed — but the message asserts a false fact (the cell parses
perfectly; it is being handed to the wrong parser), and it does not say the thing a reader needs to
hear: that there is no legitimate re-baseline of a mathematical truth, which is the entire reason the
path is absent. One-line fix: dispatch on `spec.probe.is_some()` in the `Regen` arm and refuse by
name. This is the repo's own Pattern 8 (a refusal asserting a false/stale fact), inside the
mechanism whose job is to stop a wrong answer being blessed.

### 7.5 Cosmetic

`EngineAtMint.worst_fraction_of_bound` is `Option<f64>` with `None` for a non-finite fraction (an
`Exact` cell whose engine value differs at all), recorded as `null`. The report line then prints
`at_mint inf`, while a human reading the JSON sees `null`. Deliberate per the handover (capping would
state a false magnitude; `f64::INFINITY` is not JSON-representable) and worth leaving, but the two
spellings of the same fact are a small readability cost.

## 8. What this tier does NOT cover

* **Composition.** Every cell is a single kernel value. Nothing here says the Felsenstein peel, the
  SMIDE Forward, the triad, the up-down sweep or any accept decision composes those values correctly.
  **O2 — a Felsenstein column against the exact ancestral-state sum — is DEFERRED BY NAME**, and the
  deferral is justified by measurement rather than by ranking: at the per-peel-step level #191's error
  is 1.79e-15 = 0.013 of that cell's bound, so an O2 cell would NOT have caught #191 and the
  matrix-level cell is strictly stronger. O5 and O7–O11 are regression guards rather than discovery
  instruments and every one measured is already at its floor.
* **Severity.** A cell says "this quantity is `k×` outside its derived bound". It says nothing about
  the consequence for a logL, an accept decision or a posterior. Both new candidate defects (§9) are
  stated as claims about the QUANTITY, with the downstream effect explicitly NOT asserted.
* **Relative accuracy at small `t`.** §4.2: the metric is absolute by design, which makes the family
  a weak instrument for the #187 relative-error class. The sharp guard for that class is the
  pre-existing hand-written `exp_at_is_relatively_accurate_at_tiny_t`, and there is no equivalent for
  the other kernels.
* **Coverage breadth.** 5 probes, 4 generator kinds, 4 branch lengths, 2 alphabet sizes beyond DNA.
  No cell covers: the TKF92 `r`-correction or the triad transition matrix; `log_exp_at` on a
  non-trivial generator (only the zero one); `expm` at A=61 at any `t` other than 0.3 (3721 entries ×
  three representations is ~330 KB and a second `t` adds a data point, not a question); the blocky /
  profile-mixture peel spaces; anything under `ExecMode::Throughput` (the whole family is Audit).
* **`golden regen` for kernel cells** is refused by design — there is no legitimate re-baseline of a
  mathematical truth.  (Refused BY NAME, with that as the stated reason, since 2026-11-20 — §7.4.  So
  is the `mcmc` family's `golden mint`, which had the same mis-dispatch.)
* **The mint's self-check is NECESSARY CONDITIONS, not re-verification.** Rust cannot re-derive 60
  digits, which is exactly why a second independent high-precision route is mandatory per cell and why
  §3.4 re-derived them a third time here.
* ⛔ **A kernel cell disagreeing with a green differential gate is INFORMATION, not a fixture bug.**
  The frozen cells are ADDITIVE until TypeScript is retired.

## 9. Two candidate defects first measured by this tier

> **RESOLVED 2026-11-20 (#193 / #194) — see
> `doc/findings/tkf91-gamma-reformulation-2026-11-20.md`; both subsections below are retained as the
> diagnosis trail.** All four cells now verify OK and their `KnownDefect` declarations are deleted;
> the sentence "Neither is fixed" below describes the state AT THIS PASS, 2026-11-19.

Neither is fixed *as of this pass*. Both are kernel changes on paths TypeScript reaches over wasm,
i.e. deliberate cross-tier re-baselines, and the increment was required to be byte-neutral. Both are
DECLARED, SCOPED and tracked in `doc/plans/rust-port-ts-retirement.md` Tranche 4.

> **RESOLVED 2026-11-20 (#193) — see `doc/findings/tkf91-gamma-reformulation-2026-11-20.md`; retained
> as the diagnosis trail.**

**(1) TKF91 `log γ` — 96.2× over bound at `t = 0.35`, 30.0× at `t = 1.0`, at the PRODUCTION default
indel rates.** `compute_tkf_indel_logs` takes `log γ = ln(γ)` with `γ = 1 − μβ/(λ(1−α))`, so the
cancellation is fully exposed — unlike `log β`, which is computed from the well-conditioned
`log λ + log e1 − log denom_mix`. Engine `−6.35250800979494645` vs truth
`−6.352508009844006197274252` (|Δ| = 4.906e-11); at `t = 1.0`, |Δ| = 5.389e-12. Independently
reproduced here at dps 60 (§3.4): `log γ = −6.352508009844006155088062`, agreeing with the frozen
truth to 6.6e-18 relative, while `log β = −5.658660584344147861769538` is a different,
well-conditioned quantity — so the identification of the single bad entry is confirmed, not inferred.
`λ = 0.01`, `μ = 0.011` are the values in `lg.json`, `ecm-rest.json` and the modelless path alike, and
`γ` feeds the D-row of the TKF91 joint matrix, i.e. every gap probability on every branch
(`κ_γ = (1−γ)/γ ≈ 1e4` even at `t = 1`). Remedy per the standing anti-clamp instruction: write `γ` in
an `expm1` form with NO branch, retiring both the magic `(5μ+2λ)/6` Taylor constant and the
`(μ−λ)t < 1e-6` cliff. The declaration is scoped to `T[D][I]`, so the other 24 entries — the whole M
row and `log β` — stay asserted at full strength.

> **RESOLVED 2026-11-20 (#194) — see `doc/findings/tkf91-gamma-reformulation-2026-11-20.md`; retained
> as the diagnosis trail.**

**(2) `yang_gamma_rates` at small α — and the measurement CORRECTS the framing it arrived with.** The
survey's headline was a RELATIVE error of ~7000× on the smallest rate at α = 0.05 (engine
`3.37259332353645776e-13` vs truth `4.812394300520985766624634e-17`; independently reproduced here to
`4.812394300520975e-17`, 2.2e-15 relative). Against the bisection's OWN declared absolute tolerance
the breach is only **1.686×** at `r[0]` and 1.305× at `r[3]`. So the right statement is neither "7000×
wrong" nor "fine": the engine very nearly delivers what `inv_reg_lower_inc_gamma` promises, and the
PROMISE is what is weak at small α (it bisects to `|hi−lo| < 1e-14·(1+|mid|)`, which at small α is a
bracket wider than the root). ★ **A relative metric would have reported a four-order emergency; the
derived absolute bound reports 1.7×** — the clearest vindication in this pass of the family's absolute
metric, and the mirror image of §4.2's cost. α is sampled by `alphaSlide` under an Exp prior and
settable with `--gamma-alpha`, so the configuration is reachable. Remedy: a RELATIVE stop condition,
uniformly accurate through the limit, no threshold. The TypeScript twin
`inverseRegularizedLowerIncompleteGamma` declares the same absolute tolerance.

---

### Reusable lessons

1. **A differential tier is blind to a shared defect, and a golden tier is blind to a stable one.**
   Only an oracle that shares no code with the engine distinguishes "we agree" from "we are right".
2. **The metric is a modelling choice with a cost.** The absolute metric caught #189 at 9e27× and
   #191 at 425×, corrected a false 7000× severity claim to 1.7×, and was a WEAK instrument against
   #187 (1.1×). Neither absolute nor relative is universally right; whichever is chosen, the other
   class needs its own cell.
3. **A high-precision cross-check of an f64-input kernel must ingest its inputs as exact binary.**
   `mpf(repr(x))` cost an hour and nearly produced a false fixture-defect report (§3.4).
4. **A red-by-design fixture needs the OTHER half of the assertion.** Every declared defect here
   flips to a loud `KnownDefectResolved` when fixed; that is what stopped the ECM and zero-generator
   declarations from becoming permanent exceptions, and it is how §4.3(b) and §4.4 measured their
   remedies at all.
5. **A written derivation that nobody re-reads drifts from the code that implements it** (§7.1) — the
   [[hand-maintained-list-drift-class]] applied to a bound's prose, inside the very mechanism built to
   prevent a chosen tolerance.  ★ And a LENGTH check on prose (`> 200` chars) is not a check on prose:
   a wrong argument passes it exactly as easily as a right one.  The repair that holds is to declare
   the formula's SHAPE once next to the code, assert the artifacts quote it VERBATIM, and pin the
   implemented arithmetic by EQUALITY at an input where every term is live — the drifted term vanished
   at `t = 0`, which is the only place the old test checked a value.
6. **A refusal routed to the wrong parser tells the user a falsehood, and exit 1 hides it** (§7.4).
   The capability was genuinely closed, so no wrong answer was ever blessed — and that is exactly why
   nobody noticed the message asserting a non-existent parse error.  Dispatch every verb on the same
   family predicate, and pin the refusal on its MESSAGE: an exit code cannot say which guard fired.
