# CO-4 (#139): engine burnIn>0 multi-boundary σ/K/S adaptation (+ adapt-weights mixed/classWeights)

> **STATUS (2026-10-21): COMPLETE — bit-identical / byte-neutral.**  Tier A (gate `iter < burn_in + 100`)
> + Tier B (every GUARDED scalar slide adapts during burn-in) SHIPPED; adapt-weights X4b/c were already
> shipped (dd13f10f/37968c81).  The generic mechanism = a code-keyed `guarded_log_sigma` map + a
> Robbins-Monro 0.44 loop (`logσ += (1/√(iter+2))·(acc−0.44)`, no clamp) gated `iter < burn_in`, byte-identical
> at burnIn=0; the ONE non-log-slide (bdmm originFreq) gets a dedicated Dirichlet-conc arm (target 0.30,
> clamp[1,1e6], in-place).  Keying by the MOVE CODE handles the A1 one-field-backs-N-slides split for free
> (GY94 ω/κ, raser ν/α, growth N0/K combined-arm, branch-ω per-class).  Diagnostic readout
> `MoveChainOut.final_guarded_log_sigma` (skip-when-empty ⇒ byte-neutral at burnIn=0).
>
> **Wired + burnIn>0 bit-identical (maxHRΔ=0.00e+0, N=500/burnIn=300 unless noted):** GY94 ω(16)/κ(17)
> [§CO4-guarded]; raser ν(59)/α(60) [§A0-Inc3b guarded]; mutsel fitness(63)/κ(64) [§A0-MutSel-b]; mutsel-sites
> fitness(77) [§A0-MutSelSites-B]; crBD bd div(31)/turnover(32) [§N7-Mode2-crBD, N=350/burnIn=250 — the
> representative Mode-2 adaptation gate].  **Wired + byte-neutral-regressed at burnIn=0 + mechanism-proven:**
> all other Mode-2 tree-prior slides (growth 28/29/30, fbd 33, bdsky 35-37, bdsir 38-41, phydyn 42-45, epiinf
> 46-48, bdmm Re/δ/s 49/50/51), branch-ω (67+c), branch-site-ω (73/74), bdmm originFreq (53, conc-adapt).
>
> **DEFERRED-BY-NAME:** (1) nucleotide-κ (HKY/K80) sampler — NOT CLI-reachable (`--subst-model k80/hky85` is
> a FIXED matrix; no `--sample-nuc-kappa`; the sampled families are gtr/cat/cmixture/mutsel/m0/raser/fubar),
> a library-only `nucleotidePrior` term outside the faithful-CLI-port scope.  (2) bdmm-originFreq(53) burnIn>0
> BIT-IDENTITY chain gate — the conc-adapt is a 1-line direct port of OriginFreqDirichletSlide.adapt,
> byte-neutral-regressed at burnIn=0; a dedicated burnIn>0 gate is blocked by the §N7-Mode2 shared-cfg-line
> anchors + the 18-RK4-chain cost, and the Re/δ/s siblings share the proven generic loop.  (3) resume-under-
> burn-in-adaptation + Mode-2 dated-move WEIGHT adaptation (both named below).


Comprehension-workflow-verified spec (wf_0c4acde2-734, 4 agents + critic, all claims checked in-tree).
TS fires `op.adapt` at EVERY hundred-boundary with `iter < burnIn+100` (the `(iter+1)%100==0` schedule,
`ts/mcmc-runner.ts:4789-4814`), per op `if(w.proposed===0) continue; op.adapt({acceptanceRate, iter:iter+1,
isBurnIn}); w=(0,0)`.  The engine fires adapt ONCE (iter 99) because `BURN_IN` is hardcoded 0
(`engine.rs:22449`).  `self.burn_in_iters` (= x5.burn_in, field 21072 ← 21548) ALREADY exists (feeds the R2
recording layer) and is the SAME `config.burnIn` TS uses for BOTH recording + adaptation — DO NOT add a
second burn-in param.

## Two op families
- **UNGUARDED** (adapt at EVERY boundary ≤ burnIn+100, incl. the isFirstPostBurnIn finalise): indel σ[3],
  GTR freq-S/K + exch-K, cmixture profile-S/K + exch-K, mixdom freq/exch/κ/rate, mixfrag ext/weight σ,
  mascot Ne/mig σ, bdmm-mig σ, SEIR σ, trait exch/freq-κ + rate σ, potts σ.  Already ported (fire at iter
  99 today); Tier-A just generalizes the gate.
- **GUARDED** (adapt ONLY during burn-in, `if(!isBurnIn) return`): the "simple-prior" scalar log-slides —
  goldman-yang ω/κ, nucleotide κ, raser ν/α, branch-omega (per-class), branch-site-omega ω0/ω2, mutsel
  fitness/κ, mutsel-sites, AND every Mode-2 tree-prior scalar slide (birth-death div/turnover, fbd
  div/turnover/serial, bdsky Re/δ/s, bdsir R0/δ/s, growth-coalescent exp+logistic, phydyn, epiinf, bdmm
  Re/mig + originFreq-conc).  NOT ported at all (never adapt at burnIn=0).  Rule: `logSigma += (1/√(iter+2))
  ·(acc − 0.44)` (Robbins-Monro, target 0.44, NO clamp), propose reads `exp(logSigma)`.  bdmm originFreq is
  the sole non-log-slide: Dirichlet `conc = clamp(conc·exp(0.30−acc), 1, 1e6)`.

## Implementation order (critic-verified; each independently gateable)
0. **Doc cleanup** (zero numeric risk): the stale `engine.rs:22448` "engine has no burnIn param" comment
   (the field exists); the `AdaptState` deferral comments (20355-56, 20494, 20503).  PRESERVE the still-real
   **Mode-2-dated-move WEIGHT-adaptation** deferral (adaptMoveWeights over dated codes 54/55/56 — distinct
   from σ adaptation, outside §X4a's Mode-1-codes scope).  §X4b (dd13f10f) + §X4c (37968c81) already SHIPPED.
1. **Tier A** (2-line: `const BURN_IN=0` → `let burn_in = self.burn_in_iters`).  Gate = the REGRESSION WALL:
   full existing suite at burn_in=0 stays 0.00e+0 (`iter<burn_in+100` ≡ `iter==99`).  THEN Tier-A non-vacuity
   (burnIn=250/450, indel+GTR vs runMCMC{burnIn}; assert `freq_k` steps at the 4th boundary — needs burnIn≥450,
   since 99/199/349-finalise = only 3 fires at burnIn=250, B5).
2. **Tier B single-slide no-split op** (nucleotide κ, or epiinf — verify one slide): σ→log_σ (init `log(σ)`,
   bit-identical at burn_in=0 since log_σ never changes), add a window, the adapt sub-block gated `iter<burn_in`.
   Gate §CO-4-guarded: log_σ moves at 99/199, FROZEN after finalise (probe σ 250→350 unchanged), param+MSA+BL
   bit-identical, maxHRΔ=0.
3. **Tier B split-required** — ★ A1 HAZARD: `RaserResident` has ONE `sigma: f64` but TS builds TWO independent
   `LogSlideOperator`s (nuSlide+alphaSlide, each own logSigma) → split into `log_sigma_nu`+`log_sigma_alpha` +
   two windows.  AUDIT site_nu (arms 112/113) + every σ-backed resident for the one-field-backs-N-slides shape
   (mutsel `sigma_fitness`/`sigma_kappa`, branch-omega `sigma: Vec`, branch-site-omega `sigma0`/`sigma2`
   ALREADY split — safe).
4. **Tier B Mode-2 family** (bd/fbd/bdsky/bdsir/growth×2/phydyn/epiinf) — mechanical repeat; ★ B4 VERIFY each
   targetRate (0.44 confirmed for goldman-yang/raser/branch-omega/branch-site-omega/bdsky/growth/bdmm;
   SPOT-CHECK fbd/bdsir/phydyn/epiinf/birth-death).  Gate per family under §29 with burnIn>0.
5. **bdmm originFreq** (B3: its own arm — Dirichlet conc, target 0.30, multiplicative, clamp[1,1e6]; do NOT
   route through the generic 0.44 helper).
6. **Mixed gate** (indel + goldman-yang, burnIn=250) — coexistence + unchanged selection pool.

## Hazards / rules
- **A2**: the in-RAM FINAL log_σ readout (gate-5 direct-value probe vs TS `op.serializeState().logSigma`) is
  REQUIRED — via a DEDICATED diagnostic export, NOT a new always-on `MoveChainOut` field (B1 — a serialized
  guarded window risks shifting an existing struct gate).  Only the fs/checkpoint resume round-trip is deferred.
- **B2**: `sqrt` is correctly-rounded both tiers (NOT a canary); only `exp`/`ln` need detm.  Don't chase sqrt.
- **B6**: keep the adapt block at `self.`-level in `step()` (before run_move's destructure of `burn_in_iters: _`).
- **LEAVE ALONE (trap, not gap)**: `adapts:false` ops — CAT profileSlide, +Γ alphaSlide, +I pInvSlide,
  codon-site-ω, dynfield, indicatorFlip(107), MixDom nu/kappaMain, scalar BDMM slides 49/50/51/53.  TS NEVER
  adapts them at ANY burnIn; adding arms would make burnIn>0 WRONG.

## DEFER-BY-NAME
- resume-under-burn-in-adaptation (fs/store round-trip of the new guarded-op log_σ + windows).
- Mode-2 dated-move WEIGHT adaptation (adaptMoveWeights codes 54/55/56).
