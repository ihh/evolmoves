# Introduction

EvolMoves is an MCMC kernel for reconstruction of evolutionary history.
It jointly samples of the phylogenetic tree and multiple sequence alignment of a set of sequences,
using HMM-based sampling algorithms described in the following papers:

- [Holmes & Bruno (2001).](https://doi.org/10.1093/bioinformatics/17.9.803) Evolutionary HMMs: A Bayesian Approach to Multiple Alignment. Bioinformatics, 17(9).
- [Redelings & Suchard (2005).](https://doi.org/10.1080/10635150590947041) Joint Bayesian Estimation of Alignment and Phylogeny. Systematic Biology, 54(3).

The target distribution for the sampler is the posterior over evolutionary histories implied by the Generalized Geometric Indel model (the maximum-entropy continuous-time indel/substitution model for given mean rates and sequence lengths).
The GGI model, in turn, is well approximated by the TKF92 model, as described in the following papers:

- [Thorne, Kishino & Felsenstein (1992).](https://doi.org/10.1080/10635150590947041) Inching toward reality: an improved likelihood model of sequence evolution. J Mol Evol, 34(1).
- [Holmes (2020).](https://doi.org/10.1534/genetics.120.303630) A Model of Indel Evolution by Finite-State, Continuous-Time Machines. Genetics, 216(4).

Further documentation of the kernel, along with discussion of the indel model, can be found in the LaTeX documentation.

# TypeScript

The reference implementation of EvolMoves is in TypeScript.

## Repository structure
- `doc/` Documentation
    - `tex/` LaTeX documentation of underlying algorithms
        - `main.pdf` Main documentation file
            - Rebuild using `make`
    - `typedoc/` TypeDoc documentation of TypeScript functions
        - `index.html` Documentation main page
            - Build using `npm run doc`
- `ts/` TypeScript implementation source files
    - `__tests__/` Unit tests
        - Run using `npm test` ... short for `npm run test`
    - `mcmc.ts` Top level TypeScript entry point for MCMC kernel functions

## Installation

The CLI runs its kernel as WebAssembly compiled from `rust/`. The compiled module is not
checked in, so building it is part of installation:

1. Install Node.js (≥ 20) and a Rust toolchain via [rustup](https://rustup.rs), then
   `rustup target add wasm32-unknown-unknown` and `cargo install wasm-pack`.
2. `npm install`
3. `npm run build:wasm` — builds `rust/pkg/` (Node) and `rust/pkg-web/` (browser).
   `npm run build:wasm:node` is enough for the CLI alone. Rerun it after any change under `rust/src/`.

Without the WASM build, `evolmoves` refuses to run. Pass `--allow-ts-fallback` to run on the
TypeScript reference instead: it gives the same results, about 2× more slowly.

## Capabilities

The kernel jointly samples the tree topology, branch lengths, ancestral sequences, and
the multiple alignment under the TKF92 indel model, and additionally supports:

- **Substitution models** — dense reversible (GTR), block-diagonal site-class mixtures
  (the LG-C series), +Γ rate variation, +I invariant sites, and empirical codon models
  (61-sense-codon ECM, `-m ecm-rest.json`); substitution/indel parameters are themselves
  sampleable — GTR exchangeabilities/frequencies, +Γ, +I, indel rates, site-class mixtures
  (`--gtr`, `--gamma`, `--invariable`, `--sample-indel`, `--sample-cmixture`), the codon
  dN/dS ratio ω (Goldman-Yang Ka/Ks, `--sample-gy-omega`), per-site positive selection (a
  codon site-ω mixture, FUBAR/M8-style, `--sample-site-omega`, reporting per-site P(ω>1)),
  the CAT site-heterogeneity model (PhyloBayes-style Dirichlet-process per-site profile
  mixture, `--sample-cat`), and rate variation *across lineages* — a covarion / RASER
  heterotachy model in which a hidden rate class switches along branches at a sampled rate ν
  (`--sample-raser`, reducing to +Γ at ν=0), with a *per-site* variant that detects which sites
  shift their rate and on which branches (`--sample-raser-persite`, reporting per-site P(ν>0) and
  a shift-branch report), and *lineage-specific* selection — a branch-site dN/dS test that places a
  foreground clade under its own ω versus a background ω (`--branch-omega "A,B"`, the PAML two-ratio
  branch model; ω_foreground>1 flags positive selection on that lineage), plus the full **branch-site**
  test (`--branch-site-omega "A,B"`, Yang-Nielsen model A) in which a *fraction of sites* on the
  foreground clade carry positive selection (ω₂≥1) while the background stays purifying/neutral,
  reporting a per-site posterior of foreground positive selection — each SBC- or
  detailed-balance-gated.  A per-site *evolutionary-rate* (conservation) score in the style of
  Rate4Site (`--rate4site`) reports each column's empirical-Bayes posterior-mean relative rate
  (below 1 = conserved, above 1 = variable) plus a credibility band, as a trace-averaged readout
  over any fixed-alignment run.  A mechanistic **mutation-selection** codon model
  (`--sample-mutsel`, Halpern-Bruno / Yang-Nielsen FMutSel) is also available, decomposing the
  codon process into a nucleotide mutation matrix × per-amino-acid scaled fitnesses and estimating
  those selective preferences directly.
- **Tree & clock priors** — uniform (Mode 1) and dated time-tree (Mode 2, `--time-tree`)
  with constant-N_e coalescent (with serial/heterochronous tips) + UCLN relaxed clock;
  diversification priors — Yule pure-birth (`--yule`), constant-rate birth-death
  (`--birth-death`, with net diversification + turnover inferred), the serially-sampled
  fossilised birth-death (`--fbd`, sampling through time at rate ψ for fossils / dated
  pathogen genomes), the birth-death skyline (`--bdsky`, the genomic-epidemiology
  estimator of the effective reproduction number R_e(t) through time), and the birth-death
  SIR (`--bdsir`, a mechanistic epidemic giving R₀, susceptible population size and the
  prevalence trajectory), the parametric growth coalescent (`--growth-coalescent-exp` /
  `--growth-coalescent-logistic`, reading an exponential or logistic population growth rate off
  dated genomes), the multi-type / structured birth-death (`--bdmm`, per-type R_e + between-type
  migration for structured epidemics — the birth-death analog of the structured coalescent), and the
  PhyDyn ODE-structured SIR coalescent (`--phydyn`, a mechanistic epidemic — R₀, recovery rate and
  prevalence — the coalescent analog of `--bdsir`), and EpiInf (`--epiinf`, the exact
  stochastic-epidemic tree likelihood — this version the tractable linear birth-death limit giving
  R_e, becoming-uninfectious rate and sampling proportion); node-age
  fossil calibrations (`--calibrate`) and monophyly constraints
  (`--constraint`, enforced at proposal construction); structured coalescent (MASCO, with
  serial tips) and discrete-trait phylogeography (Lemey CTMC) terms.
- **Fixed alignment** (`--electric-monk`; `--beast-mode` is a back-compat alias) — a drop-in
  fixed-alignment run the way BEAST / RAxML / IQ-TREE do it: hold the input alignment fixed and
  **ignore the indel part of the likelihood** — gaps become missing data and the indel model is
  switched off, so the likelihood is pure Felsenstein substitution over the fixed columns. Disables the
  re-aligning proposals but keeps tree-topology (SPR/NNI), branch-length and substitution-parameter
  moves; several-fold faster per iteration than the joint alignment+tree sampler (≈3× on a
  10-sequence × 159-column protein set, and the gap widens ~linearly with sequence length L — the joint
  sampler's re-aligning moves each run a pairwise Forward DP that is O(L²) in sequence length, whereas a
  fixed-alignment run only ever pays the O(L) column-wise Felsenstein likelihood), and composes with any
  substitution model (`--gtr`, `--gamma`, `--invariable`, `--sample-cat`, the codon models, …). The
  `--electric-monk` flag name is a nod to Douglas Adams' Electric Monk — a labour-saving device that
  believes things so you don't have to.
- **Indel / alignment plugins** — MixFrag fragment-mixture indels (`--mixfrag`), MixDom
  domain-segmentation models (`--mixdom`), the TKF-DP column-covariation sampler
  (`--sample-tkfdp`) and its cap>2 dynamic latent field (`--sample-dynfield`, with optional
  discretised-Γ+I heterotachy on the per-cluster field-flip rate and the per-site substitution rate,
  `--dynfield-field-rate-bins` / `--dynfield-site-rate-bins`).
- **Summed-out-MSA / full-sequence targets** (`--summed-out-msa`) — sample
  `π(H,anc) ∝ P_seq(all node seqs)·P(align|seqs)`, the seam for sequence models that score
  full sequences without emitting an alignment (e.g. neural seq2seq evolution models). See
  the plugin author guide's "auxiliary-state targets" section.
- **Sampling machinery** — ESS / structure-ESS diagnostics, adaptive move weighting,
  replica-exchange (MC³), MEA consensus decoding, posterior-predictive checks, and
  **batched multiple-try reattachment** (`--weight-batch-reattach`) — a topology move that
  evaluates many reattachment configurations (target branch, midpoint split, pendant length,
  and, in the dated time-tree, the created-edge clock rates) of one prune as a single
  multiple-try trial set, selecting among them by their exact realign-marginal weight, with
  the candidate set drawn/weighted by a cheap substitution-only surrogate (`--bmtr-external`,
  `--bmtr-candidates`); detailed-balance-gated, and free-branch-length or dated. Add
  `--bmtr-defer-pendant` to Rao-Blackwellise the pendant: score every candidate by its
  pendant-marginal (one batched linear-space Forward per candidate, GPU-batched when a device is
  present) and sample the concrete pendant alignment for the winner only — same target, fewer
  per-candidate alignment tracebacks.
- **Acceleration** — WASM + WebGPU/WGSL ports of the hot DP kernels (Forward, Felsenstein,
  Viterbi, MixDom), validated bit-for-bit against the TypeScript reference. The CLI runs CPU/WASM
  (bit-exact, reproducible) by default; `--gpu` opts into the WebGPU backend (faster on large data,
  but not bit-reproducible — a statistical run).
- **BEAST2 interoperability** — the `evolmoves import <xml>` subcommand converts a BEAST2 XML
  analysis into a runnable EvolMoves run-manifest + sidecars (wrapping `ts/io/beast-import.ts`),
  mapping BEAST tree priors (coalescent / exponential- & logistic-growth / Yule / birth-death /
  FBD / BDSKY / BDMM / Mascot, including generic `StructuredCoalescent` with an extracted deme trait), substitution + site models (GTR/HKY, +Γ, +I, codon GY94,
  identifiable foreground branch/branch-site models), clocks and MRCA calibrations to the corresponding CLI flags; warnings and
  unsupported constructs are always surfaced (never silently dropped). Imports retain joint alignment
  sampling; use `--electric-monk` with `mcmc`, or set `options.electricMonk` to `true` in
  the imported manifest before `launch`, for fixed alignment with the indel likelihood off.
  Fixed columns are preserved with a supplied tree or a tree-less BioNJ warm start.
  A library of worked example
  configs (`doc/examples/beast/`) and an honest compatibility matrix
  (`doc/beast-compatibility-matrix.md`). BDMM imports wire extracted leaf types;
  BDSIR/PhyDyn and custom datatypes carry explicit unsupported-conversion guidance.
  Fixed JC69/protein selectors and per-site selection still require manual review.
- **Runs in the browser** — the same MCMC kernel compiles to WASM and runs client-side, no
  server required. **EvolBrew** (evolbrew.org) is a web app built on this: a live run
  dashboard, a post-run results/analysis view (consensus MSA + consensus tree + diagnostics +
  export), an **opt-in 3-D structure viewer** that live-fetches a reference structure from
  AlphaFold / RCSB PDB / UniProt and colours it by per-site alignment confidence — with a
  **linked MSA↔structure view** (react-msaview) where hovering an alignment column spotlights the
  mapped structure residue and vice-versa (lazy-loaded so its heavy JBrowse/MUI graph never touches
  the entry bundle), and an optional crowdsourcing **ledger** — contribute idle browser compute to a
  shared chain and merge results with other contributors. Inline tip-date TSV and
  model JSON are validated and used by the browser run. An active file path takes
  precedence over retained pasted content and requires a CLI launch. Configuration
  stays locked until Reset; results survive optional viewer loading failures.

New models are added as **plugins** (`LogTargetTerm`s); see `doc/plugin-author-guide.md`.

## Usage

The MCMC command reads a Stockholm alignment and a JSON substitution model:

```bash
npx evolmoves -i input.stk -m model.json -n 10000 -s 1 -o samples.stk
```

Add `--gpu` to use the WebGPU compute backend (faster on large alignments; not bit-reproducible).
The default CPU/WASM backend is bit-exact and reproducible.

**Checkpoint / resume.** Add `--checkpoint run.ckpt.json` to save the full chain state (alignment +
tree, sampled parameters, move-adaptation state, and the exact random-number-generator position)
every `--snapshot-interval` iterations and again at the end of the run. Continue a saved run with
`--resume run.ckpt.json`, which reloads that state and runs for `--iterations` more — a deterministic,
bit-identical continuation given the same model, data, and seed:

```bash
npx evolmoves -i input.stk -m model.json -n 5000 -s 1 --checkpoint run.ckpt.json   # run, checkpointing
npx evolmoves -i input.stk -m model.json -n 5000 -s 1 --resume run.ckpt.json -o out.stk   # 5000 more
```

Resuming fails with a clear message if the checkpoint is missing, corrupt, or was written for a
different run. (Single-chain, free-branch-length runs; not yet `--replica`, `--time-tree`, or
`--adapt-weights`.)

**Trace dashboard.** Add `--trace-dashboard run.html` to write a self-contained HTML diagnostics
page for the run: the log-likelihood / log-posterior trace with the burn-in cut marked, ESS and
R-hat tiles, per-parameter trace + running-mean plots for every sampled scalar (indel rates, GTR
parameters, ω, clock/tree-prior parameters), and acceptance rates per move type. It opens offline
in any browser (inline styles + scripts, data embedded, no network). Off by default, and enabling
it does not change the chain. For a `--replica` run it summarises the cold (T=1) chain.

```bash
npx evolmoves -i input.stk -m model.json -n 5000 -s 1 --gtr --sample-indel --trace-dashboard run.html
```

`npx evolmoves --help` lists every flag (grouped by category). Subcommands `init`
(build an initial alignment from unaligned FASTA), `import` (convert a BEAST2 XML
into a runnable manifest + sidecars), `launch` (re-run a saved manifest),
`model-finder` (rank a menu of substitution models + rate schemes for a fixed
alignment by AIC/AICc/BIC, ModelFinder-style — or one best model per partition
with `--partition codon|<ranges>`), `calibrate-weights` (tune how much sampling
effort to spend on tree-topology moves by measuring topology mixing — effective
sample size — on your alignment or on model-simulated data; `--emit-weights`
writes a file you load with `mcmc --weights`), `consensus-alignment`, and
`posterior-predictive` cover the surrounding workflow. Manifests written by `mcmc --manifest`
record the calibrated `--weights` file as an absolute path, so `launch` can find it
from another working directory while the original input files remain available.

No install needed to just try it out: **evolbrew.org** runs the kernel in-browser via WASM,
with a live dashboard and results view, and lets you optionally contribute compute to a
shared crowdsourcing ledger.
