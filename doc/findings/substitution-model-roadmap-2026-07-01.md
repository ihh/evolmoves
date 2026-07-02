# Substitution-axis models for viral/pathogen analysis — plugin roadmap

> **Status (2026-07-02):** **S0 codon site-ω (FUBAR-style) SHIPPED** (`--sample-site-omega`,
> `\secref{codonsiteomega}`, DB-gated). **S1 covarion / RASER — global-ν v1 SHIPPED**
> (`--sample-raser`, `\secref{raser}`, reductions + reversibility + ν-DB-gated); PER-SITE ν (the
> full RASER shift-branch report) is the named increment 2. Note the numbering below tags BOTH
> branch-site ω (row 2) and covarion/RASER (row 3) as "S1" — they were parallel second-tier
> candidates; RASER was built as the S1 realised. Branch-site ω remains a future increment.

**Date:** 2026-07-01. **Source:** a research agent's primary-source survey (HyPhy/Datamonkey,
PAML, Pupko-lab tools, BEAST X, PHASE). Companion to the demographic/tree-prior survey
`phylodynamics-roadmap-2026-07-01.md`. These are the **substitution-model / rate-variation /
selection** extensions (phylogenetics-like, on a fixed-ish tree) — the `'substitution-felsenstein'`
override / per-site-latent-class axis, NOT the `ownsTreePrior` tree-prior axis.

## Headline

**Build codon site-ω selection mixtures first** (PAML M1a/M2a, M7/M8; HyPhy FEL/MEME/**FUBAR**):
"which sites/branches are under positive selection?" is *the* question asked of every HIV /
influenza / HCV / SARS-CoV-2 dataset, and it is **near-free** given EvolMoves's seams — it is a
literal fusion of two shipped plugins:
- **Goldman-Yang M0** (`ts/substmodels/goldman-yang.ts`): owns `codon.omega`, rebuilds the
  61-codon GY94 matrix `Q = π_j·(ts?κ:1)·(nonsyn?ω:1)`, resamples ω by Metropolis.
- **CAT** (`ts/cluster/cat.ts`): a per-column mixture over `'substitution-felsenstein'` with
  Neal-Alg-8 DP class reassignment.

Promote ω from Goldman-Yang's single scalar to a **CAT-style per-site latent over an ω-grid** and
you get M1a/M2a/M7/M8 + a Bayesian FUBAR analog for the cost of a prior/mixture wrapper — no new
DP shape, no new tree move. Because the kernel is already an MCMC sampler, the Bayesian ω-grid
(FUBAR / M8) is *more* natural here than in the ML/variational HyPhy tooling it emulates.

## Prioritized table (value ÷ effort given the seams)

| # | Model | Question | Authority | Fit to EvolMoves | Priority |
|---|---|---|---|---|---|
| 1 | **Codon site-ω mixtures** (M1a/M2a, M7/M8, FEL/MEME/FUBAR) | per-site pervasive/episodic positive selection (escape, resistance, antigenic sites) | HyPhy+PAML field standard | **Near-free** — Goldman-Yang ω → CAT per-site ω-grid mixture | **S0** |
| 2 | **Branch-site ω** (aBSREL / BUSTED / Contrast-FEL; PAML clade test) | selection on specific lineages (a VOC stem, host-shift branch) | Very high | **Cheap given #1** — per-branch ω multiplier on the site-ω mixture + branch-partition input | **S1** |
| 3 | **Covarion / Markov-modulated rate-switch = RASER** (Tuffley-Steel, Galtier, Pupko) | site-specific rate *shifts* / heterotachy (functional divergence, specificity determinants) | High; BEAST X ships the general MMM | **Good** — discrete-latent-class-per-site + Gamma+I; `Q = Q_switch ⊗ I + I ⊗ diag(rᵢQᵢ)`, larger `k×A` state, same Felsenstein override | **S1** |
| 4 | **Rate4Site / LEISR** (empirical-Bayes per-site rate) | per-site conservation scoring (ConSurf; epitope/constraint mapping) | High (ubiquitous) | **Near-free** — a *reporting* layer over the per-site Gamma posterior already sampled | **S2 (quick win)** |
| 5 | **Site-heterogeneous mutation-selection** (FMutSel; Rodrigue-Lartillot MutSel) | site-specific AA fitness / popgen-grounded dN/dS | Moderate-high (methods) | **Good** — CAT DP mixture with per-class *codon-fitness* profiles instead of Poisson-π; reuses Neal-Alg-8 | **S2** |
| 6 | **RNA doublet / paired-site** (RNA16/7/6; PHASE) | correlated evolution in base-paired stems of structured RNA viruses | Niche but authoritative | **Moderate** — a *paired-column* factor breaks per-column independence (needs a 2-column joint override + stem annotation) | **S3** |
| 7 | **Non-stationary / non-reversible** (NREV12, non-homog GTR) | compositional/strand-bias, host-shift detection | Moderate | **Kernel-adjacent** — a non-reversible Q touches the reversible-eigendecomp fast paths + root handling (TKF92 leans on reversibility) | **S3** |
| 8 | **Trait-dependent rate** (TraitRate/TraitRateProp, Pupko) | sites whose rate shifts *with* a phenotype change on the tree | Moderate | **Moderate** — a co-sampled binary-trait CTMC coupling into per-site rates; composable `LogTargetTerm` | **S3** |
| 9 | **GARD (recombination breakpoints)** | mosaic-genome / non-recombinant blocks | Very high in practice | **Poor fit / large** — multiple trees per alignment ≠ single-tree joint sampler; best as an upstream pre-screen (near-mandatory BEFORE selection analyses) | **S4 (defer)** |
| 10 | **Fitness-from-phylogeny (Neher LBI); antigenic (Bedford); Potts epistasis** | lineage forecasting, antigenic drift, epistatic escape | High impact | **Poor fit / large** — post-hoc tree statistic / phenotype diffusion / non-tree pairwise landscapes; out of scope for the substitution-override seam | **S4 (defer)** |

## What to build first, and why

The codon site-ω selection mixture (S0) — a FUBAR-/M8-style per-site ω over a small fixed grid,
then the branch-site ω test (S1) — is the rare alignment of highest value and lowest effort: it is
the most-asked question in viral molecular epidemiology, and a near-literal fusion of the shipped
Goldman-Yang M0 and CAT plugins with no new DP or tree move. Covarion/RASER (S1) is the strong
heterotachy follow-on; Rate4Site (S2) is a free reporting win. GARD and fitness/antigenic models
are architecturally out of scope for the substitution-override seam (GARD is a useful upstream
pre-screen, not a plugin).

## Relationship to the two roadmaps

Two orthogonal extension axes now have prioritized roadmaps:
- **Tree-prior axis** (`ownsTreePrior`) — `phylodynamics-roadmap-2026-07-01.md`: FBD ✓ → BDSKY →
  BDSIR → growth-coalescent → BDMM → PhyDyn → EpiInf.
- **Substitution axis** (`'substitution-felsenstein'` override / per-site latent) — this doc:
  codon site-ω → branch-site ω → covarion/RASER → Rate4Site → MutSel.

They compose (a BDSKY tree prior with a site-ω selection likelihood is a single chain), which is
the point of the plugin architecture.
