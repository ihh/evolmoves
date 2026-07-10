# Proposal: fossilised birth-death (serially-sampled) — LaTeX amendment + implementation plan

**Status:** propose-only, awaiting explicit approval before any `doc/tex/` edit.
**Date:** 2026-07-01. **Author:** agent, for Ian's review.
**Task:** F3 remaining tree priors — FBD (the queued "when you've done serial MASCO, do FBD").

Spec-first per `CLAUDE.md`: this proposes the LaTeX amendment first; on approval I apply
the LaTeX, then the TypeScript to match. Nothing under `doc/tex/` is staged yet.

---

## 0. Scope and increment plan (please confirm)

The fossilised birth-death is the birth-death process with **sampling through time**
(a Poisson serial-sampling rate ψ producing dated tips), the forward-time sibling of the
serial coalescent we just shipped. It splits cleanly into two increments; I propose to
build **Increment 1 now** and defer Increment 2 (named, not silently dropped):

- **Increment 1 — serial-tip FBD (removal on sampling, `r = 1`, NO sampled ancestors).**
  Every sample — extant (present-day, ρ) or fossil/serial (age > 0, ψ) — is a **terminal
  tip**. This is a fully coherent model (it is exactly the epidemiological birth-death with
  removal-on-sampling, the mathematical basis of BDSKY). It reuses the **tip-dating**
  machinery already shipped (a fossil = a dated leaf) with **zero new topology moves**, and
  is DB/SBC-validatable exactly like crBD. This increment is the subject of the LaTeX
  amendment below and is fully specified + cross-checked.

- **Increment 2 — sampled ancestors (`r < 1`, degree-2 nodes; Gavryushkina 2014).** A
  sample may be a *direct ancestor* of another sample (a degree-2 node on a branch). This
  needs the removal probability `r`, the sampled-ancestor density factors, and **new
  sampled-ancestor add/remove MCMC moves** (a genuinely different topology space). Deferred
  to its own spec-first proposal when built.

Downstream (roadmap `doc/findings/phylodynamics-roadmap-2026-07-01.md`): **BDSKY**
(`R_e(t)` skyline) is Increment 1's density made piecewise-constant on the existing skyline
interval backbone — the highest-value epi feature, and a direct reuse of `\eqref{eq:fbdfunctions}`.

**Question for you:** approve Increment 1 as the current build, with Increment 2 (sampled
ancestors) and BDSKY named as follow-ups? Or do you want sampled ancestors folded in now?

---

## 1. The mathematics (fully cross-checked)

Constant-rate birth-death with birth λ, death (without sampling) μ, serial (Poisson
through-time) sampling rate ψ, present-day sampling probability ρ. Define

```
c1 = sqrt( (λ − μ − ψ)^2 + 4 λ ψ )
c2 = − (λ − μ − 2 λ ρ − ψ) / c1
```

Two functions of a lineage age τ (measured back from the present) carry the process
(Stadler 2010; the ODE / pruning form is MacPherson et al. 2022):

```
E(τ) = [ (λ + μ + ψ) + c1 · ( e^{−c1 τ}(1−c2) − (1+c2) ) / ( e^{−c1 τ}(1−c2) + (1+c2) ) ] / (2λ)
q(τ) = 4 e^{−c1 τ} / ( e^{−c1 τ}(1−c2) + (1+c2) )^2
```

with `E(τ)` = P(a lineage of age τ leaves no sampled descendant), `E(0) = 1 − ρ`, and `q`
the branch propagator, `q(0) = 1`. Equivalently `E' = −(λ+μ+ψ)E + λE² + μ`,
`q(τ) = exp ∫₀^τ (2λE − (λ+μ+ψ))`.

**Derivation cross-check (I verified this analytically).** Integrating the ODE for `q`
with the closed-form `E` gives `q(τ) = 4 e^{−c1 τ} / D(τ)²`, `D(τ)=e^{−c1τ}(1−c2)+(1+c2)`,
which is algebraically identical to Stadler's standard propagator
`q(τ) = 4 / (2(1−c2²) + e^{−c1τ}(1−c2)² + e^{c1τ}(1+c2)²)`. Two independent forms agree.

**Reduction check ψ = 0, ρ = 1 (I verified this analytically).** Then `c1 = λ−μ = r`,
`c2 = (λ+μ)/r`, and
```
E(τ) → μ(1 − e^{−rτ}) / (λ − μ e^{−rτ}) = p0(τ)      [crBD \eqref{eq:bdfunctions}]
q(τ) → r² e^{−rτ} / (λ − μ e^{−rτ})²   = p1(τ)      [crBD \eqref{eq:bdfunctions}]
```
So FBD collapses to crBD at ψ=0,ρ=1, which itself collapses to Yule at μ=0. This is a
**bit-checkable** reduction chain (FBD → crBD → Yule) — the correctness backbone of the
tests, exactly as we did for crBD→Yule and serial-MASCO→serial-coalescent.

**Increment-1 density (removal r = 1, no sampled ancestors).** For the reconstructed tree
with N tips — N₀ extant (age 0, ρ-sampled) and N_ψ serial (ages y₁..y_{N_ψ}, ψ-sampled) —
and N−1 branching nodes at ages t₁ > … > t_{N−1} (t₁ = root = origin), the oriented-tree
log-density telescopes (the MacPherson `L_C` at r=1, m=0) to

```
log P = N₀ log ρ + (N−1) log λ + N_ψ log ψ
        + log q(t₁) + Σ_{i=1}^{N−1} log q(t_i) − Σ_{j=1}^{N_ψ} log q(y_j)
```

conditioned on the origin = root (t₁ carries the doubled `q(t₁)`, exactly as crBD's
`2 log p1(t₁)`). Optional additional conditioning on **sampling at least one** subtracts
`log(1 − E(t₁))`. At ψ = 0 (N_ψ = 0, ρ = 1) this is **bit-identical** to crBD
`\eqref{eq:bddensity}`.

**Sources.** Stadler (2010, *JTB* 267:396) sampling-through-time; Heath–Huelsenbeck–Stadler
(2014, *PNAS*) FBD; MacPherson–Louca–McLaughlin–Joy–Pennell (2022, *Syst Biol* 71:172)
unifying pruning form (the E/q ODE + closed forms + the general `L_C`); Gavryushkina et al.
(2014, *PLoS Comp Biol* 10:e1003919) sampled ancestors (Increment 2); Stadler et al.
(2013, *PNAS*) BDSKY (downstream).

---

## 2. Proposed LaTeX amendment

Three edits to `doc/tex/main.tex`, all requiring approval.

### 2a. Quote to change — the FBD deferral note (end of `\secref{bdpriors}`, lines ~4735–4742)

Current text:

> The {\em fossilised} birth-death
> \cite{Stadler2010,HeathHuelsenbeckStadler2014} (serially-sampled, with
> sampled-ancestor moves of \secref{timetreemoves} and tip dates of
> \secref{calibration}) is a later increment: serially-sampled tips under a
> birth-death process require the sampling-through-time density \cite{Stadler2010}
> (a Poisson sampling rate through time), a genuinely different process from the
> present-day-$\samplefrac$-sampling reconstructed crBD above --- so tip-dating v1
> pairs with the serial coalescent (\secref{coalescent}), not this prior.

**Replace with** a one-line forward pointer:

> The {\em fossilised} birth-death (serially-sampled tips under a birth-death process,
> the forward-time sibling of the serial coalescent \secref{coalescent}) is
> \secref{fbd}.

### 2b. New subsubsection after `\secref{bdpriors}` (before `\subsection{Molecular clock priors}`)

```latex
\subsubsection{Fossilised birth-death (serially-sampled)}
\seclabel{fbd}

The fossilised birth-death (FBD) process
\cite{Stadler2010,HeathHuelsenbeckStadler2014} augments the crBD
(\secref{bdpriors}) with sampling {\em through time}: besides present-day sampling
with probability $\samplefrac$, each extant lineage is sampled at Poisson rate
$\serialrate$, producing dated tips (fossils, or serially-sampled pathogen genomes)
at ages $\nodeage>0$ --- input data of \secref{calibration}, the forward-time
counterpart of the serial coalescent's heterochronous tips.  Write
$c_1=\sqrt{(\yulerate-\deathrate-\serialrate)^2+4\yulerate\serialrate}$ and
$c_2=-(\yulerate-\deathrate-2\yulerate\samplefrac-\serialrate)/c_1$; two functions
of a lineage age $\nodeage$ carry the process \cite{Stadler2010,MacPhersonEtAl2022}:
\begin{equation}
E(\nodeage)=\frac{(\yulerate+\deathrate+\serialrate)
   +c_1\,\dfrac{e^{-c_1\nodeage}(1-c_2)-(1+c_2)}
               {e^{-c_1\nodeage}(1-c_2)+(1+c_2)}}{2\yulerate},
\qquad
q(\nodeage)=\frac{4\,e^{-c_1\nodeage}}
   {\big(e^{-c_1\nodeage}(1-c_2)+(1+c_2)\big)^2},
\eqnlabel{fbdfunctions}
\end{equation}
$E(\nodeage)$ the probability a lineage of age $\nodeage$ leaves no sampled
descendant ($E(0)=1-\samplefrac$) and $q$ the branch propagator ($q(0)=1$);
equivalently $E'=-(\yulerate+\deathrate+\serialrate)E+\yulerate E^2+\deathrate$ and
$q(\nodeage)=\exp\!\int_0^\nodeage\!\big(2\yulerate E-(\yulerate+\deathrate
+\serialrate)\big)$ \cite{MacPhersonEtAl2022}.  At $\serialrate=0,\samplefrac=1$
they reduce to the crBD functions \eqref{eq:bdfunctions}: $E\to p_0$, $q\to p_1$.

For the reconstructed tree with $\nseqs$ tips --- $\nseqs_0$ sampled at the present
(age $0$) and $\nseqs_\serialrate$ serially sampled at ages
$y_1,\dots,y_{\nseqs_\serialrate}$ --- and $\nseqs-1$ branching nodes at ages
$\nodeage_1>\cdots>\nodeage_{\nseqs-1}$ ($\nodeage_1$ the root $=$ origin), each
sample terminal (removal on sampling; no sampled ancestors), the oriented-tree
density telescopes to
\begin{equation}
\log\prob{\tree,\{\nodeage_n\},\{y_j\}\mid
   \yulerate,\deathrate,\serialrate,\samplefrac}
 = \nseqs_0\log\samplefrac+(\nseqs-1)\log\yulerate
   +\nseqs_\serialrate\log\serialrate
   +\log q(\nodeage_1)+\sum_{i=1}^{\nseqs-1}\log q(\nodeage_i)
   -\sum_{j=1}^{\nseqs_\serialrate}\log q(y_j),
\eqnlabel{fbddensity}
\end{equation}
conditioned on the origin ($\nodeage_1$; the root carries the doubled
$q(\nodeage_1)$, as the crBD root carries $2\log p_1$ in \eqref{eq:bddensity}).
Conditioning additionally on sampling at least one lineage subtracts
$\log\!\big(1-E(\nodeage_1)\big)$.  At $\serialrate=0$ (no serial samples,
$\nseqs_\serialrate=0$) \eqref{eq:fbddensity} is exactly the crBD
\eqref{eq:bddensity} --- a bit-checked reduction.

The sampled parameters extend the crBD $(d,\epsilon)$ (\secref{bdpriors}) with the
serial sampling rate $\serialrate$ (equivalently the epidemiological
reparameterisation \cite{Stadler2013}: becoming-uninfectious rate
$\delta=\deathrate+\serialrate$, reproduction number $R_e=\yulerate/\delta$,
sampling proportion $\serialrate/\delta$); $\serialrate$ has no closed-form
conjugate and is resampled by a Metropolis slide.  The serial tip ages $y_j$ are
input data (\secref{calibration}), not sampled.  The {\em sampled-ancestor}
generalisation \cite{Gavryushkina2014} --- a nonzero probability that a sample is a
direct ancestor (a degree-2 node), requiring a removal probability $r<1$ and
sampled-ancestor add/remove moves --- is a later increment.  The {\em birth-death
skyline} \cite{Stadler2013} makes $(\yulerate,\deathrate,\serialrate)$
piecewise-constant on time intervals, reusing \eqref{eq:fbdfunctions} per interval.
```

New macro (add near `\samplefrac` at line ~372): `\newcommand\serialrate{\psi}
% serial (through-time) sampling rate (\secref{fbd})`.

### 2c. Update the placeholder note (line ~4552–4553)

> Yule, birth-death, and the fossilised birth-death are labelled placeholders
> (\secref{yuleprior}, \secref{bdpriors}) filled when their (sampled-ancestor) moves land.

**Replace with:**

> Yule (\secref{yuleprior}), constant-rate birth-death (\secref{bdpriors}) and the
> serially-sampled fossilised birth-death (\secref{fbd}) are given below; FBD with
> sampled ancestors (degree-2 nodes) is a later increment.

### 2d. `refs.bib` — add two keys

`MacPhersonEtAl2022` (Unifying Phylogenetic Birth–Death Models, *Syst Biol* 71(1):172–189,
2022) and `Gavryushkina2014` (Bayesian Inference of Sampled Ancestor Trees, *PLoS Comp Biol*
10(12):e1003919, 2014). `Stadler2013` (BDSKY, *PNAS* 110:228) if not already present.
`Stadler2010`, `HeathHuelsenbeckStadler2014`, `Nee1994`, `Stadler2009` already present.

---

## 3. TypeScript / test / doc changes (after LaTeX approval)

Mirrors `ts/timetree/birth-death.ts` almost line-for-line (a new `ownsTreePrior` sibling).

- **`ts/timetree/fbd.ts`** (new):
  - `fbdC1C2(λ,μ,ψ,ρ)`, `fbdE(τ,…)`, `fbdLogQ(τ,…)` — `\eqref{eq:fbdfunctions}` (log-space q).
  - `fbdLogDensity(internalAgesAsc, serialTipAges[], N0extant, λ, μ, ψ, ρ, conditionOnSampling)`
    — `\eqref{eq:fbddensity}`.
  - `fbdTreeStats(tree, nodeTimes)` — splits tips into extant (age≈0) vs serial (age>0),
    collects internal ages ascending (root = max). Extends `birthDeathTreeStats`.
  - `fbdTerm(opts)` — samples `bd.diversification` + `bd.turnover` (reuse crBD's `(d,ε)`
    slides verbatim) **plus** `fbd.serialRate` (ψ, Exp prior, multiplicative log-slide MH,
    ARR-adapted — a clone of `DiversificationSlideOperator`). `ownsTreePrior`,
    `providesTimeCalibration` (λ,μ set the height scale, and tip dates calibrate directly).
  - `fbdTermFixed(λ,μ,ψ,ρ)` — the clean fixed-parameter target for DB / reduction tests.
- **CLI** (`ts/cli/evolmoves.ts`): `--fbd` in the same genealogy-prior if/else that picks
  masco/yule/birth-death/coalescent (mutually exclusive with all of them; implies
  `--time-tree`); `--fbd-sampling-rate-prior`, `--fbd-sampling-fraction` (ρ, default 1),
  `--weight-fbd-serial-rate`, condition-on-sampling flag. Serial tips arrive via the
  existing `--dates` tip-dating seeder — no new input path. `options-spec.ts` help strings.
- **Tests** `ts/timetree/__tests__/fbd.test.ts`:
  - `fbdE/fbdLogQ` closed-form vs the ODE numerically integrated (E' and q-integral).
  - **ψ=0,ρ=1 reduction: `fbdLogDensity` bit-identical to `birthDeathLogDensity`** (the
    key regression); μ=0 further → Yule.
  - `q(0)=1`, `E(0)=1−ρ`; the two q closed forms agree.
  - density on a dated fixture is finite; serial-tip count enters `N_ψ log ψ`.
  - `_stat_fbd_db.test.ts` — the ψ-slide (+ d,ε slides) DB-validated on a dated fixture
    (MH vs an independent importance-sampling reference, as the crBD `_stat_bd_db` does —
    grid is unreliable on the ridge, cf. `[[exact-grid-unreliable-for-ridge-posteriors]]`).
  - Generative SBC deferred with the crBD/Yule SBC pattern (`drawTreePriorTruthSNIS`) as a
    `_stat_fbd_sbc` follow-up (named, not dropped).
- **Docs**: `CLAUDE.md` F3 landmark + test count; `README.md` capability line;
  roadmap §0bis F3 row; memory (`birth-death-tree-prior.md` sibling or a new `fbd.md`);
  `doc/findings/phylodynamics-roadmap-2026-07-01.md` flip FBD `in progress → Inc 1 shipped`.

**No new topology moves in Increment 1** — fossils are dated tips handled by the shipped
tip-dating machinery. This is why Increment 1 is low-risk and fast.

---

## 4. Why this is necessary / correct-by-construction

- FBD is the explicitly queued F3 task and the foundation of the phylodynamics roadmap's P0
  (BDSKY). The crBD spec (`\secref{bdpriors}`) already anticipates it with a deferral note.
- The density is not speculative: it is cross-checked two ways (independent closed forms of
  `q` agree; the ψ=0,ρ=1 reduction to crBD is analytically verified and will be bit-checked).
- Increment 1 introduces **no new tree-space** (terminal tips only), so it inherits the
  crBD/serial-coalescent DB + SBC validation apparatus wholesale.
```
