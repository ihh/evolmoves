# Phylodynamics / genomic-epidemiology feature roadmap

**Date:** 2026-07-01.  **Source:** a research agent's survey verified against BEAST2 package docs,
the Attwood et al. (2022) *Virus Evolution* phylodynamics review, and primary method papers
(Stadler, Kühnert, Vaughan, Volz, Müller, Louca & Pennell).  Captured here so the prioritisation
survives the session.

## Headline

The single **highest-value feature after FBD** is **BDSKY (birth-death skyline, `R_e(t)`)** — the
de-facto genomic standard for estimating the effective reproduction number through time from dated
genomes (SARS-CoV-2, HIV, TB, HCV, Ebola).  It is **LOW effort for EvolMoves**: BDSKY is precisely
the FBD sampling-through-time density (Stadler 2010, the ψ serial-sampling rate) made
**piecewise-constant on the skyline interval backbone EvolMoves already has**, reparameterised into
`(R_e(t), δ(t), sampling-proportion p(t))`.  It is the feature that turns EvolMoves from a
phylogenetics tool into a genomic-epidemiology tool.

## The three model families (all are `ownsTreePrior` seams)

- **Coalescent-based** (backward, sampling exogenous): constant-Ne Kingman ✓, Bayesian-skyline ✓,
  skygrid ✓, exponential/logistic-growth coalescent, structured coalescent (MASCOT ✓ / exact
  MultiTypeTree / BASTA), Volz coalescent-SIR (PhyDyn).
- **Birth-death-sampling** (forward, sampling is a modelled parameter ψ/ρ): crBD ✓ (ρ present-day),
  **FBD / sampling-through-time** (in progress), sampled-ancestor BD, **BDSKY** (R_e(t) skyline),
  **BDSIR** (BD driven by deterministic SIR), **BDMM** multi-type/structured BD, BDMM-Prime
  (+incidence/prevalence trajectories), BDEI (SEIR via an Exposed type).
- **Mechanistic/compartmental**: PhyDyn (ODE-driven structured SIR/SEIR coalescent), EpiInf
  (particle-filter exact stochastic SIR/SIS + prevalence trajectories), EpiFusion (genomic+case).

Key BD↔epi reparameterisation (Stadler 2013): **δ = μ+ψ** (becoming-uninfectious), **R_e = λ/δ**,
**sampling proportion = ψ/δ**, **R_0 = λ/(μ+ψ)**.

## Prioritised roadmap (marginal-value / effort)

| P | Feature | Epi output | Core reuse in EvolMoves | Effort |
|---|---|---|---|---|
| **P0** | **BDSKY** (birth-death skyline) | **`R_e(t)`**, δ, sampling proportion | FBD ψ-density + the skyline interval backbone; crBD (d,ε)-style slides | **LOW** |
| P1a | **BDSIR** (BD-as-SIR reparam) | `R_0`, `S(0)`, infectious period | BDSKY density + deterministic `S(t)` on the skyline grid | LOW–MED |
| P1b | exp / logistic-growth coalescent | growth rate, doubling time | skyline coalescent interval integration (closed-form N_e(t) integrals) | LOW |
| P2 | multi-type / structured BD (BDMM) | between-deme transmission, per-type `R_e`, source attribution | **MASCOT per-lineage per-deme bookkeeping** + FBD/BDSKY per-type density | MED |
| P3a | PhyDyn ODE structured-SIR/SEIR | β, γ, `R_0`, latent period, I(t) | MASCOT as the scorer + a compartmental ODE integrator | HARD |
| P3b | EpiInf / BDMM-Prime particle-filter | incidence + prevalence trajectories | a new particle-filter likelihood layer | HARD/research |

## The user's SI/SIR/SEIR question

- **SIR** enters two ways: (1) **Volz coalescent-SIR** (PhyDyn — arbitrary ODE, general but needs an
  ODE solve per MCMC step, P3); (2) the **birth-death mapping** (λ↔transmission, μ↔recovery,
  ψ↔sampling; `R_0 = λ/(μ+ψ)`), which is closed-form and cheap.
- **BD-as-SIR (BDSKY→BDSIR) is confirmed the pragmatic cheap route** to genuine epidemic parameters
  (`R_0`, `R_e(t)`, `S(0)`, infectious period) with **no ODE solver, no particle filter, no new tree
  moves** beyond FBD's sampled ancestors.  Volz/PhyDyn gives the same params but at ODE cost (P3).
- **SEIR** (latent/Exposed, non-infectious period) is specialist — via a BDEI Exposed type
  (multi-type BD) or a PhyDyn ODE.  P3-tier; matters for measles/Ebola-like incubation.

## Critical build constraints (bake in from the start)

- **Piecewise-constant BD rates only.**  Louca & Pennell (2020, *Nature* 580:502) proved smoothly
  time-varying `(λ(t),μ(t))` birth-death is **unidentifiable** from tree/LTT data (congruence
  classes); Kaya et al. (2022, *PNAS*) / Legried & Terhorst (2022) show **piecewise-constant rates
  restore identifiability**.  Build BDSKY as piecewise-constant, never smooth-rate.
- **BDSKY λ/δ/p confounding:** the three enter only through combinations, so they are not
  individually estimable without fixing one — standard practice fixes **δ = 1/(infectious period)**
  from clinical data.  A BDSKY term must expose this and default to an informative δ prior.
- **Coalescent vs BD sampling assumption:** the coalescent assumes sparse exogenous sampling (biased
  R_e at high/time-varying sampling); BD models sampling but is sensitive to sampling-model
  misspecification (constant-ψ, sampling-effort changes masquerading as R_e changes).  Tip-sampling
  bias biases both.

## Key references

Stadler (2010, *JTB*) sampling-through-time; Heath–Huelsenbeck–Stadler (2014, *PNAS*) FBD;
Gavryushkina et al. (2014) sampled ancestors; **Stadler et al. (2013, *PNAS*) BDSKY**;
Kühnert–Stadler–Vaughan–Drummond (2014) BDSIR; Kühnert et al. (2016, *MBE*) BDMM;
Vaughan & Stadler (2025, *MBE*) BDMM-Prime trajectories; Volz et al. (2009) / Volz (2012) /
Volz & Siveroni (2018) PhyDyn; Vaughan et al. (2019) EpiInf; Müller–Rasmussen–Stadler (2017/18)
MASCOT; Drummond et al. (2005) BSP; Gill et al. (2013) skygrid; **Louca & Pennell (2020) +
Kaya et al. (2022, *PNAS*)** identifiability.
