# LaTeX amendment PROPOSAL — `\secref{logspace}`'s TKF91 `γ` Taylor regime

**APPROVED + APPLIED 2026-11-21** (Ian). `doc/tex/main.tex` `\subsubsection{Calculations in log
space}` now carries the `\expmmx` form; the build is clean (`cd doc/tex && make` exits 0, zero
undefined references / citations / multiply-defined labels). The LaTeX edit was still uncommitted
when this file was archived, so it lands **in the following commit** rather than a hash quotable
here. Moved to `doc/archive/proposals/` per the CLAUDE.md doc-hierarchy taxonomy.

⚠ **The applied scope was LARGER than the passage quoted in §1 below** — see §4 for what actually
changed and why the proposal's own downstream list was incomplete.

---

**Status (as proposed): PROPOSED, awaiting approval. No LaTeX has been edited.** Per CLAUDE.md the main body is
amended only by written proposal + explicit approval, and this passage is in the main body (not under
the phylodynamics / substitution / decoding standing exemptions).

**Why now:** tasks #193/#194 replaced the implementation this passage describes. The spec and the code
now disagree, and — the substantive part — **the passage's own error analysis is wrong by about
6×10⁴**, which is precisely why the threshold it justifies sits where it does.

---

## 1. The exact passage proposed for change

`doc/tex/main.tex`, `\subsubsection{Calculations in log space}` (`\seclabel{logspace}`), the paragraph
beginning "The Taylor regime is necessary because…" through "…not with either rate alone."
Quoted verbatim:

> The Taylor regime is necessary because the closed form
> `γ = 1 - μ β / (λ (1-α))` suffers catastrophic cancellation when both `β` and `1−α` are small.
> The numerator of `γ` in the closed form, `λ(1−α) − μβ`, is genuinely `O(ℓ²)` while both terms
> separately are `O(ℓ)`. The relative error of the subtraction in IEEE-754 double precision is
> `~ u / ((μ − λ) ℓ)`, where `u ≈ 10⁻¹⁶` is the unit roundoff. At `(μ − λ)ℓ ≈ √u` the closed form
> loses half its significant digits, and at `(μ − λ)ℓ ≲ 10⁻⁹` it rounds to exactly zero. The
> two-term Taylor expansion
>
>     γ = λℓ/2 − λ(5μ + 2λ)ℓ²/12 + O(ℓ³)
>
> has relative error `O((μ + λ)² ℓ²)`. We use the closed form only above the threshold
> `ε' ≈ 10⁻⁶`, chosen so that the closed-form relative error `u / ((μ − λ)ℓ) ≤ u / ε' = 10⁻¹⁰` is
> well below double-precision noise, and use the two-term Taylor below. At the crossover the
> Taylor's error `~ (μ + λ)²(ε' / (μ − λ))²` is also comfortably below noise for typical parameters
> (e.g. `μ, λ ~ 0.01–1.0`). Note: the threshold gates on `(μ − λ)ℓ`, not on `μℓ`, because the
> cancellation depth scales with the gap between rates, not with either rate alone.

## 2. Why it is necessary — two independent reasons

### (a) The error model is wrong, and it is the load-bearing claim

The passage states the relative error of the cancellation as **`~ u / ((μ − λ)ℓ)`** — a *single*
cancellation, linear in the small parameter. **Measured against an 80-digit mpmath reference, the true
behaviour is `~ 2u / (λℓ)²`** — a *double* cancellation, quadratic. Both cancellations are real and
the passage accounts for only one:

1. `β`'s numerator `λ(e^{−λℓ} − e^{−μℓ})` contributes a factor `u/(λℓ)`;
2. the final subtraction `1 − (1 − γ)` contributes a further `1/(λℓ/2)`.

At the production default indel rates (`λ = 0.01`, `μ = 0.011` — the values in `lg.json`,
`ecm-rest.json` *and* the modelless path), at the worst point `λℓ = 10⁻⁵`:

| | predicted / measured |
|---|---|
| passage's model `u/((μ−λ)ℓ)` | 2.220e-10 |
| measured model `2u/(λℓ)²` | 4.441e-06 |
| **actually measured** | **1.328e-05** |
| **passage underpredicts by** | **6.0 × 10⁴** |

★ This matters more than a stale number, because the threshold is *derived from* the wrong model: the
passage chooses `ε' ≈ 10⁻⁶` explicitly "so that the closed-form relative error `u/ε' = 10⁻¹⁰` is well
below double-precision noise". The true error at that threshold is `~1.3 × 10⁻⁵`, i.e. five orders
*above* noise, so the stated justification does not hold and the threshold was never in the right
place. Measured consequence: the error **peaks at the crossover** rather than being bounded by it.

A second, smaller correction in the same paragraph: the closing "Note" asserts the cancellation depth
"scales with the gap between rates, not with either rate alone." Measured, the governing parameter is
**`λℓ`**, not `(μ−λ)ℓ`. Under the `μ = 1.1λ` relation the engine's guard enforces, the error peak is
**scale-invariant at `λℓ = 10⁻⁵`** for every `λ` (verified `λ = 10⁻⁴ … 1.0`, identical to four
digits). The practical reading is sharper than the current text: at the production `λ = 0.01` the peak
is at `ℓ = 10⁻³`, which is *exactly* the BioNJ warm-start branch-length floor `ε = 10⁻³`
(`\secref{warmstart-decoderchoice}`); for a model with `insrate = 10⁻⁴` it is at `ℓ = 0.1`, an
ordinary branch length.

### (b) The implementation no longer matches

Task #193 (approved by Ian 2026-11-20, implemented, validated) replaced the two-regime scheme with an
`expm1` formulation carrying no accuracy threshold, per the standing instruction to prefer a
formulation uniformly accurate through the degenerate limit over a threshold
([[no-invisible-clamps-reformulate-instead]]). Both the `ε' = 10⁻⁶` threshold and the
`λ(5μ + 2λ)ℓ²/12` Taylor constant are **gone from the code** in both tiers. Measured outcome: worst
relative error over `λℓ ∈ [10⁻⁶ … 10]` falls from **1.328e-05 to 4.207e-15**, and the crossover peak
is removed entirely rather than relocated.

⚠ One honest qualification, since it bears on the replacement text: the new form is **not** literally
a single expression over the whole domain. `φ(λℓ)` overflows at `λℓ > 709.78`, so above that point an
exact bounded rearrangement of the same product is used instead, selected on representability. That is
not a reinstatement of `ε'` — there is no fitted constant and both arms are exact — but §3 states it
rather than claiming a branch-free implementation. The overflow was introduced *by* the #193 rewrite
(the old closed form reached the same regime through `β`'s `denominator == 0` guard) and left `log γ`
at `+∞` for `λℓ > 709.78` until it was repaired; the spec text below describes the repaired form.

## 3. The proposed replacement text, in full

> The closed form `γ = 1 − μβ / (λ(1−α))` cannot be evaluated directly: its numerator
> `λ(1−α) − μβ` is genuinely `O(ℓ²)` while both terms separately are `O(ℓ)`, and a second
> cancellation is hidden inside `β`, whose numerator `λ(e^{−λℓ} − e^{−μℓ})` is itself a difference of
> nearly equal quantities. The two compound: the relative error of the direct evaluation in
> IEEE-754 double precision is `~ 2u / (λℓ)²`, where `u ≈ 2.2 × 10⁻¹⁶` is the unit roundoff — not
> `u / (λℓ)`, as a single-cancellation analysis would suggest. At the production indel rates
> (`λ = 0.01`, `μ = 1.1λ`) this reaches `1.3 × 10⁻⁵` at `ℓ = 10⁻³`, which is the BioNJ warm-start
> branch-length floor of `\secref{warmstart-decoderchoice}`.
>
> We therefore do not evaluate the closed form, and we do not switch between regimes at a threshold.
> Writing the difference of exponentials in terms of `φ(x) = e^x − 1 − x` makes both cancellations
> explicit, so that `log γ` is obtained with no subtraction of nearly-equal quantities. With
> `α = e^{−μℓ}`, `d = μ − λ`, and `e_1 = −(e^{−dℓ} − 1)`,
>
>     α·S  =  d·φ(λℓ)·α  +  λ·φ(−dℓ)·α
>     log γ  =  log(α·S) − log(d + λ·e_1) − log(1 − α)
>
> The relative error of this form is `O(u)` uniformly in `λℓ`, measured at `≤ 4.3 × 10⁻¹⁵` over
> `λℓ ∈ [10⁻⁶, 10]` against an 80-digit reference. The regime distinction, the threshold `ε'`, and
> the two-term Taylor expansion that the threshold selected are all retired: there is no parameter
> range in which a *less accurate* expression is used, and no fitted constant appears anywhere.
>
> One caveat belongs here because it is a property of the representation rather than of the
> mathematics. The factor `φ(λℓ)` contains `e^{λℓ}`, which exceeds the double-precision range at
> `λℓ > 709.78`; a chain sampling branch lengths under no length prior does reach this (measured
> `λℓ ≈ 3·10³`). Above it the same product is evaluated through the algebraically identical bounded
> rearrangement
>
>     α·S  =  d·( e^{−dℓ} − α·(1 + λℓ) )  +  λ·α·φ(−dℓ)
>
> in which every term is bounded, since `e^{−dℓ} ≤ 1` and `α·(1 + λℓ) → 0`. Neither form covers the
> whole range alone: the second reintroduces, below `λℓ ≈ 1`, exactly the cancellation this section
> exists to remove. The selection between them is made on **representability** — whether the first
> evaluated to a finite double — and so introduces no accuracy threshold and no tuned constant. Both
> arms are exact on their own side, and they are bit-identical wherever both are representable
> (measured: 744 of 744 cells).

⚠ The displayed identities are transcribed from the shipped `rust/src/kernels/tkf92.rs`
(`tkf_gamma_alpha_s`, `compute_tkf_indel_logs`) and its operation-for-operation TS twin
`ts/tkf.ts tkfGammaAlphaS`, as validated. On approval I will render them in the document's own
notation (the house `\insrate`/`\delrate`/`\branchlen` macros rather than the `λ/μ/ℓ` shorthand used
here) and verify the build completes with zero undefined references.

## 4. Downstream updates — AS APPLIED (2026-11-21)

### 4.0 ⚠ Two things this section got wrong or incomplete

**(i) `\eps'` needed no macro removal — the check it asked for returns "no".** The proposal said
"`\eps'` may become unused; check before removing its `\newcommand`." MEASURED: there was never an
`\eps'` macro to remove. `\eps` is `\newcommand\eps{\varepsilon}` (`main.tex:165`), a
general-purpose macro, and `\eps'` in the retired `\begin{cases}` conditions was simply `\eps`
followed by a prime. `\eps` itself is still used at **18 sites** in `main.tex` — all of them the
FSA / forward-backward *posterior threshold* (`\forwardbackwarddense`, `\pairposteriors`,
`\initialalignmentpipeline`, and the `\eps = 10^{-2}` default), entirely unrelated to the retired
`γ` threshold. So **no macro was removed**, and removing one would have broken the FSA appendix.

**(ii) §1 quoted only the PROSE paragraph; the applied scope was larger.** The two displayed
identities for `\log\gamma` and `\log(1-\gamma)` were **two-case `\begin{cases}` splits** gated on
`(\delrate - \insrate)\ell \geq \eps'`, and the paragraph *introducing* `\eps` as "a small
parameter chosen to bound the loss of significance" was a third threshold-carrying region. Replacing
only the quoted prose would have left the spec self-contradicting: narrative text saying "no
threshold is used" sitting directly above two displayed equations that select on one. Recording this
as a **scope correction**, not smoothing it over: a proposal for a numerics passage must quote every
region that mentions the retired mechanism, including displayed equations, not just the paragraph
that *justifies* it.

### 4.1 What actually changed in `doc/tex/main.tex`

Four regions, all inside `\subsubsection{Calculations in log space}` (`\seclabel{logspace}`) except
the macro:

1. **New macro** `\newcommand\expmmx{\mbox{\tt expm1mx}}` at `main.tex:162`, immediately after the
   existing `\expm`, with the comment `expm1mx(x) = e^x - 1 - x`.
2. **The intro paragraph** of `\paragraph{TKF91 probabilities.}` — the "Let `\eps > 0` be a small
   parameter…" sentence is replaced by the definitions of `\expmmx(x) = e^x - 1 - x` and
   `e_1 = -\expm(-(\delrate - \insrate)\ell)`, plus two explicit claims: no identity subtracts two
   nearly-equal quantities, and none selects on the magnitude of a rate or a branch length.
3. **The two displayed identities** — both `\begin{cases}` splits collapse to single expressions
   (`\log\gamma = \log\alpha + \log S - \log D - \log(1-\alpha)`;
   `\log(1-\gamma) = \log\delrate + \log e_1 - \log D - \log(1-\alpha)`), `D` is restated as
   `(\delrate - \insrate) + \insrate e_1`, a display for `S` is added, and the exact-zero boundary
   values (`S = 0 \Rightarrow \log\gamma = -\infty`; `e_1 = 0 \Rightarrow \log(1-\gamma) = 0`) are
   stated as exact tests rather than tolerances. The `\logonemexp(-\log\gamma)` line is gone (the
   macro itself survives — the new prose still names it, to say why it is *not* used here).
4. **The prose paragraph** → three paragraphs: the double-cancellation error model (§2a), the
   symbolic-cancellation argument for the `\expmmx` form, and the representability caveat for
   `\insrate\ell > 709.78` with the bounded rearrangement (§3's last block).

### 4.2 Cross-references and build

**No `\eqref` or `\secref` target was removed** (the Taylor display was unnumbered), so nothing
broke. One reference was **added**: `\secref{warmstart-decoderchoice}` in the new error-model
paragraph — target verified present at `main.tex:5857`. Build: `cd doc/tex && make` exits 0 with
zero undefined references, zero undefined citations and zero multiply-defined labels.

### 4.3 Code, tests, findings

* **Code: was already done** (`rust/src/kernels/tkf92.rs`, `rust/src/numerics/math.rs`, and the TS
  twins `ts/tkf.ts` / `ts/mathutil.ts`), shipped in `42468cda`; this proposal only brought the spec
  into line, so the normal spec-first ordering was **inverted here**. That inversion is worth
  flagging: #193 was approved and executed as a numerical-accuracy fix on measured evidence, and the
  LaTeX implication surfaced only afterwards — a process correction to take for the next numerics
  fix of this shape.
* **Tests: renamed, not re-asserted.** `ts/__tests__/tkf-log-probs.test.ts`'s `t = 1e-8` case was
  labelled `'tiny — Taylor boundary'`, naming a boundary that no longer exists. Renamed to
  `'tiny — real-form precision floor'`, which is what the case now measures (at `t = 1e-8` the
  tolerance is the *real-form's* loss of significance, and the `γ` assertions are skipped by the
  pre-existing `\delrate t \geq 10^{-8}` guard). The assertions are byte-unchanged and the suite
  still passes.
* **Findings:** `doc/findings/tkf91-gamma-reformulation-2026-11-20.md` records the measurements this
  proposal cites, and now records this approval + the archived path.
* **`\cite`:** none needed; the `expm1` identity is elementary. Unchanged.

### 4.4 ⚠ Still open after this amendment — the WGSL tier contradicts the now-definitive spec

The completeness sweep run alongside this archival found that **`webgpu/kernels/wgsl/triad_transfer_build.wgsl`
still implements the entire retired scheme verbatim**: the `(\delrate - \insrate) t < 10^{-6}`
threshold twice (real-space `γ` at `:86`, log-space at `:105`), the magic `(5\delrate + 2\insrate)/6`
coefficient at `:87` and `:106`, the cancelling closed form at `:91`, and
`log1mexp_f(-log_gamma)` at `:112` — exactly the line this amendment deleted. That directly
contradicts the new intro paragraph's two claims. Measured by transcribing lines 43-116 into `numpy`
`float32` (including the shader's own `expm1_f` / `log1p_f` / `log1mexp_f` series and its `f32` `ln 2`
literal `0.6931472`) and comparing to mpmath at `dps = 60`, at the production rates
(`\insrate = 0.01`, `\delrate = 0.011`): worst `|Δ \log\gamma| = 2.390 \times 10^{-2}` at
`t = 1.001 \times 10^{-3}`, i.e. **~24× over that kernel's own declared `atol 1e-3`**
(`triad_transfer_build.wgsl:13`), and `1.320 \times 10^{-2}` at `t = 10^{-3}` exactly. The
discontinuity is directly visible: across the threshold the kernel's `\log\gamma` **jumps
`2.590 \times 10^{-2}` while the truth moves `2.000 \times 10^{-3}`** — an order of magnitude more
motion than the function actually has. The two `t` values bracketing the cliff are `9.99 \times 10^{-4}`
(Taylor arm, `|Δ| = 2.4 \times 10^{-8}`, i.e. *fine*) and `1.001 \times 10^{-3}` (closed-form arm,
`|Δ| = 2.4 \times 10^{-2}`), reproducing #193's finding that **the closed-form side is the bad one**.
⚠ These are transcribed-`f32` figures, not a GPU execution, so the GPU's own `exp`/`log` may shift the
last digits; the `10^{-2}`-vs-`atol 10^{-3}` conclusion is far larger than that uncertainty. (A
phase-1 pass of the same transcription reported `1.061 \times 10^{-2}` as the worst; my grid includes
`t = 1.001 \times 10^{-3}` and finds the peak there instead — the discrepancy is grid choice, not
method, and both land in the same `10^{-2}` class.) Mitigating: the dispatcher is
imported only by its own parity harness and `scripts/test-gpu.sh`, nothing in the production path, and
the `clamp(...,0,1)` at `:91` means that tier cannot reproduce #196's `\log\gamma = +\infty`. Two
**prescriptive** copies also survive and would propagate the retired scheme to the next tier:
`doc/plans/jax-port.md` and `doc/plans/rust-port-mixfrag-port-spec.md`. These are tracked outside this
proposal; the spec is the authority and the WGSL kernel is the lagging tier.

## 5. What is NOT proposed

* No change to `\secref{tkfjointmatrix}`, the `α`/`β` definitions, or the joint-matrix construction —
  only the `γ` evaluation paragraph.
* No change to the "Joint pair HMM transition matrix" paragraph that follows (log-space-direct
  construction, the `(1−α) ≈ μℓ` subnormal argument); that reasoning is unaffected and still correct.
* Nothing about #194 (`yang_gamma_rates`): the discretised-Γ bisection's stop condition is an
  implementation detail with no main-body spec text, so it needs no amendment. Confirmed by grep.
