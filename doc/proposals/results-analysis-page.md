# Results analysis page — design proposal

**Status:** proposal (2026-07-08, Ian). Not yet built (the roadmap's "post-run analysis view").
**Goal:** the post-run surface of EvolBrew — turn a finished (or in-progress) run's trace into interpretable
results: consensus structures with confidence, posterior visualizations, and exportable trace files. Consumes
the `OutputType` grid the plugin registry already defines (`ts/plugin-registry.ts`), so each plugin's outputs
render without page-specific code.

## The consumer of `OutputType`
The plugin registry's closed `OutputType` enum (`timed-tree`, `alignment`, the {site,node}×{label,quantity}
grid, `trajectory`, `coupling-matrix`, `scalar-posterior`) is the contract: each maps to ONE file format + ONE
renderer. The analysis page is where those renderers live — a plugin declaring `outputs: ['trajectory']`
automatically gets an I(t)/R_e(t) plot here; `['site-quantity']` gets a per-column track; etc. Adding an
analysis view = adding a renderer keyed by `OutputType`, not per-plugin UI.

## Capabilities
- **Consensus alignment with per-column confidence** — MEA consensus (`consensus.ts:decodeMEA`, TCS/SPS
  objectives, already implemented) rendered as columns, each annotated with its posterior support / expected
  accuracy; per-column confidence as a track or heat colouring.
- **Consensus tree with per-branch confidence** — the majority-rule / MAP topology with posterior clade
  support on each branch (and node-age credible intervals in Mode-2 time-tree runs).
- **Posterior visualizations**, by domain (each a renderer over the sampled trace):
  - **substitution/indel params** — GTR exchangeabilities/frequencies, +Γ α, p_inv, TKF92 λ/μ/r, ω (dN/dS),
    per-site ω / ν selection tracks (`site-quantity` outputs) as marginals + traces.
  - **popgen** — Ne (constant / skyline / growth exp+logistic), growth rate — as marginals + the Ne(t)/
    trajectory plot.
  - **phylodynamics** — R_e(t) skyline (BDSKY), R_0 + prevalence I(t) (BDSIR / PhyDyn), per-type R_e +
    migration (BDMM) — the `trajectory` + `scalar-posterior` renderers.
  - Standard MCMC diagnostics — per-parameter trace, marginal density, ESS, and the burn-in view.
- **Trace export** — download the sampled trace in interoperable formats: **BEAST** (`.log` + `.trees`),
  **RevBayes**, and other (Tracer-compatible tabular, NEXUS trees, Newick, Stockholm MSA). Ties to
  `doc/beast-compatibility-matrix.md`; the export is the reverse of the BEAST importer (F5.5).

## Scope / staging
- v1: consensus alignment + tree with confidence + the standard MCMC diagnostics + BEAST/Tracer export — the
  highest-value, lowest-new-renderer path.
- v2: the domain posterior visualizations wired through the `OutputType` renderers (this is where the site/node
  and trajectory renderers, currently "computed but not rendered" for several plugins — codon-site-ω, RASER,
  BDSKY/BDSIR/PhyDyn I(t) — finally get their UI).
- v3: RevBayes + broader export formats; comparative/overlay views (multiple chains, GPU-vs-CPU reference).

## Open questions
- In-browser vs server rendering for large traces (memory); streaming the trace from the ledger for a
  crowdsourced chain vs a local run.
- The `trajectory`/`coupling-matrix` renderers are the main net-new work; the site/node label/quantity tracks
  reuse the alignment column view.
