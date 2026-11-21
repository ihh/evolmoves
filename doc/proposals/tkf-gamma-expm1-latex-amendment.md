# LaTeX amendment PROPOSAL — `\secref{logspace}`'s TKF91 `γ` Taylor regime

**Status: PROPOSED, awaiting approval. No LaTeX has been edited.** Per CLAUDE.md the main body is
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

## 4. Downstream updates required if approved

* **`doc/tex/main.tex`** — the paragraph above. `\eps'` may become unused; check before removing its
  `\newcommand`.
* **No `\eqref` or `\secref` targets are removed**, so no cross-reference breaks. The Taylor display is
  unnumbered.
* **Code: already done** (`rust/src/kernels/tkf92.rs`, `rust/src/numerics/math.rs`, and the TS twins
  `ts/tkf.ts` / `ts/mathutil.ts`); this proposal only brings the spec into line, so the normal
  spec-first ordering is **inverted here**. That inversion is itself worth flagging: #193 was
  approved and executed as a numerical-accuracy fix on measured evidence, and the LaTeX implication
  surfaced only afterwards. If you would rather the spec had been amended first, that is a process
  correction I should take for the next numerics fix of this shape.
* **Tests:** `ts/__tests__/tkf-log-probs.test.ts` has a "Taylor boundary t = 1e-8" case that still
  passes (both arms now use the same identity) but whose *name* now describes a boundary that no
  longer exists — rename when the spec lands.
* **Findings:** `doc/findings/tkf91-gamma-reformulation-2026-11-20.md` records the measurements this
  proposal cites.
* **`\cite`:** none needed; the `expm1` identity is elementary.

## 5. What is NOT proposed

* No change to `\secref{tkfjointmatrix}`, the `α`/`β` definitions, or the joint-matrix construction —
  only the `γ` evaluation paragraph.
* No change to the "Joint pair HMM transition matrix" paragraph that follows (log-space-direct
  construction, the `(1−α) ≈ μℓ` subnormal argument); that reasoning is unaffected and still correct.
* Nothing about #194 (`yang_gamma_rates`): the discretised-Γ bisection's stop condition is an
  implementation detail with no main-body spec text, so it needs no amendment. Confirmed by grep.
