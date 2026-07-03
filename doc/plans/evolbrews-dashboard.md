# EvolBrews — manifest-construction dashboard

> **Branding (2026-07-02).** "EvolBrews" is the INTERNAL name for this dashboard workstream; the
> shipped product is branded **EvolMoves**, living at **EvolMoves.org**. The dashboard, the CLI, the
> kernel, and the docs are all one product ("EvolMoves") to the user — EvolBrews is just how we refer
> to the config-builder/dashboard piece in the repo.
>
> **Framework: React** (decided 2026-07-02 — supersedes the "React or SolidJS or Svelte" note below).
> The visualization ecosystem we want (react-msaview / JBrowse-family) is React-native, which settles it.

**Status.** Draft proposal, 2026-06-11.  Cross-referenced from
`competitive-platform-roadmap.md` §F6.X.

EvolBrews is the BEAUti-equivalent for EvolMoves: a web-based dashboard
that grows from a static config-builder (v1) into a live chain monitor
(v2) into a checkpoint-edit-resume workflow (v3).  All three tiers
target the same manifest.json artifact; later tiers add capabilities
without invalidating earlier-tier usage.

## Why this is high leverage

BEAST's success owes a lot to BEAUti.  RevBayes is more powerful but
the Rev-script learning curve gates adoption.  PhyloBayes has CLI
only.  None of the competitors has a modern web dashboard.

EvolMoves's manifest.json infrastructure is already in place (F1.3,
landed) and runnable verbatim — the only missing piece is the
configuration UI.  EvolBrews is mostly a frontend build over a thin
manifest-schema validator + plugin-introspection layer.

## Architectural strategy — manifest as canonical artifact

The user's interaction with EvolBrews produces a single artifact:
the manifest.  Nothing else.  No "session state", no "project files",
no proprietary save format.  The manifest.json IS the project file
— versionable, diff-able, runnable in CI.

This is the BEAST XML equivalent role in EvolMoves's existing
architecture; F1.6 §"Manifest as the canonical artifact" already
endorses this framing.  EvolBrews is the manifest construction tool.

```
[alignment / tree / annotations]  ──┐
                                    ├─► EvolBrews UI ──► manifest.json ──► evolmoves launch manifest.json
[user config choices]               ──┘                                          │
                                                                                 ▼
                                                                          [run output]
```

## Tech stack (proposed)

- **Frontend:** TypeScript + **React** (decided 2026-07-02).  The architecture below stays
  framework-agnostic in principle, but React is the target — chiefly so we can drop in the
  React-native visualization ecosystem (react-msaview / JBrowse-family, below).
- **Bundling:** a browser bundle of the EvolMoves TS kernel (the SAME source the Node/CLI path uses,
  no fork) + the WASM binary, tree-shaken to what an analysis needs.  Bundler + minification scoped
  as prep infrastructure (see the execution plan `doc/plans/evolbrews-execution-plan.md`).
- **Backend (only if needed):** static site initially — manifest is
  generated client-side and downloaded as a JSON blob.  No server
  required for v1.  Server addition only needed if we want
  remote-run-submission features (post-MVP).
- **Validation:** the existing manifest schema reused.  A
  TypeScript JSON-Schema generator over the existing types gives
  client-side validation for free.
- **Plugin introspection:** see "Plugin discovery" below.

## Plugin discovery — the design problem

BEAUti has hardcoded knowledge of every BEAST module.  This worked
for the BEAST team but doesn't scale to third-party plugins, and
it's exactly the cost EvolMoves's plugin architecture is designed
to avoid.

The EvolMoves equivalent: each plugin (term) exposes a small
**descriptor** alongside its runtime implementation.  Descriptors
declare what UI controls the plugin needs, what the parameters
mean, what defaults are reasonable, what input data (e.g., leaf
annotations) the plugin requires.

**STATUS (2026-07-01): the `PluginDescriptor` is IMPLEMENTED** — it now drives the
CLI (plugin selection + mutual-exclusion + `--time-tree` implication) and is ready for
EvolBrews to consume for its UI.  The authoritative schema lives in
**`ts/plugin-registry.ts`** (`PluginDescriptor`, `ParameterDescriptor`, `OutputType`),
with the two exclusive-group registries in `ts/timetree/tree-prior-registry.ts`
(`treePriorRegistry` + `selectTreePrior`) and `ts/factor-registry.ts`
(`factorPluginRegistry` + `checkFactorExclusivity`).  The one-page reference is the new
"Plugin registry" section of `doc/plugin-author-guide.md`; the design/migration plan is
`doc/plans/plugin-registry.md`.

The shipped schema (see `ts/plugin-registry.ts` for the exact source):
- `name` / `displayName` / `category` (`tree-prior`|`substitution`|`indel`|`clock`|
  `phylogeography`|`site-rate`) / `description`.
- **CLI-integration fields** (required): `flagKey`, `cliFlag`, `exclusiveGroup`
  (`tree-prior`|`substitution-factor`|`indel-factor` — ≤1 active per group), `impliesTimeTree`.
- **EvolBrews/export fields** (optional, filled lazily per plugin): `parameters`
  (each a `ParameterDescriptor` with a STATISTICAL `semanticType`:
  `real`/`positive-real`/`rate`/`probability`/`simplex`/`matrix`/`count` — drives the
  trace + priors/posteriors panel); `outputs` (a CLOSED `OutputType` enum — drives
  visualisation + export, below); `operators` (name + default weight, for the
  operator-weight panel); `requiresLeafAnnotations` (e.g. `['phylogeography.deme']`).

**The `OutputType` enum is the key to "a few visualisations cover everything".**  A
plugin declares output *types* (not visualisations); each type maps to ONE canonical file
format and ONE default renderer in the core — a plugin picks from the menu, it never names
a widget or invents a type.  The systematic `{site,node} × {label,quantity}` grid plus
structural + other-axis specials:

| OutputType | value shape | file format → renderer | example plugins |
|---|---|---|---|
| `timed-tree` | tree + node dates | Nexus → tree viewer | all tree priors |
| `alignment` | MSA | Stockholm → MSA viewer | (core) |
| `site-label` | per-site discrete class | column TSV → alignment track | CAT, MixDom |
| `site-quantity` | per-site real | column TSV → alignment track | Rate4Site, codon site-ω (P(ω>1)) |
| `node-label` | per-node/branch discrete | annotated tree → tree colouring | MASCO deme, ancestral state, RASER shift-branch |
| `node-quantity` | per-node/branch real | annotated tree → tree colouring | per-branch rate/ω, LBI |
| `trajectory` | per-time real(s) | (time,value,hpd) TSV → skyline plot | BDSKY R_e(t), BDSIR prevalence, skyline N_e(t) |
| `coupling-matrix` | per-pair real | matrix TSV → heatmap | TKF-DP, dynfield |
| `scalar-posterior` | a global scalar/vector | trace → histogram | ω, indel rates, grid weights |

So EvolBrews reads a plugin's `outputs` and knows which panels/exporters to offer with no
per-plugin code; the type↔format↔renderer table is a fixed, few-hundred-line core artifact.
EvolBrews assembles the manifest + UI from descriptor metadata; third-party plugins appear
as soon as they expose a descriptor (compiled-in for v1; user-loaded-from-URL is a post-v1
concern, §"Tiered roadmap").

**Concrete renderers (decided 2026-07-02 — keep configurable, don't hard-wire).**  Each
`OutputType` maps to a default React renderer, but the renderer is a pluggable slot so a plugin/user
can swap it:
- `alignment` + `timed-tree` + `site-label`/`site-quantity`/`node-label`/`node-quantity`:
  **react-msaview** (the GMOD/JBrowse MSA+tree component) is the primary renderer — it does MSAs,
  linked trees, AND annotation tracks (per-site / per-branch), which covers the whole `{site,node}`
  grid as tracks on one widget.  Keep it behind our own renderer interface so it stays swappable.
- A **zoomed-out one-pixel-per-residue** overview (a small handwritten canvas) as a second
  `alignment` renderer for whole-genome / large-MSA scale — complements react-msaview's detailed view.
- `trajectory` (BDSKY R_e(t), BDSIR prevalence, skyline N_e(t)): a skyline/HPD line plot
  (a small recharts/vega-lite/D3 component — pick one, keep simple).
- `coupling-matrix` (TKF-DP, dynfield): a heatmap.
- `scalar-posterior`: a trace + histogram (the standard MCMC-diagnostics widget).
Principle: ship SOMETHING simple for each type (or wire an existing third-party tool), keep every
renderer behind the pluggable slot so we can upgrade per type without touching the core.  For v1,
react-msaview + a histogram + a line plot cover the demo output types; the rest get a JSON/TSV
"download + open in your tool" fallback until a native renderer lands.

## UI panels (BEAUti-equivalent)

| Panel | Content | Manifest field driven |
|---|---|---|
| **Taxa** | Show parsed taxa from uploaded alignment | (input file ref) |
| **Sites / Substitution model** | Choose GTR / +Γ / +I / CAT / ... | `model.substitution` |
| **Clocks** | Strict / relaxed | `model.clock` (future F3.4) |
| **Trees** | Yule / BD / FBD / MASCO / ... | `model.treePrior` (future F3.1) |
| **Annotations** | Upload per-leaf TSVs, parse dates from taxon names | `data.leafAnnotations` (F1.6) |
| **Calibrations** | Configure node-age priors | (future F3.3) |
| **Priors** | Show all sampled parameters; configure prior dists | `model.priors` |
| **Operators** | Per-op weight, adaptation on/off | `mcmc.moveWeights` |
| **MCMC** | Iters, burn-in, thinning, replica ladder | `mcmc` |
| **Run** | Save manifest.json / "Copy to clipboard" | (download) |

The progression mirrors BEAUti exactly — users familiar with BEAST
can switch over without retraining.

A **simple read-only MSA + tree view** lives as one of the plugin
panels (using whatever existing browser-component the data-viz pick
gives us — vanilla canvas / React-MSA-Viewer / a small handwritten
component).  It's NOT a full editor; it's an inspect-the-data
sidekick so users can verify they uploaded what they think they
uploaded, scroll the alignment, see the tree topology, and pick
clades by click for monophyly / calibration entries.  The MSA + tree
view is just another EvolBrews panel — same `PluginDescriptor`
machinery as every other plugin's UI; no special infrastructure.

## Tiered roadmap — v1 → v2 → v3

EvolBrews grows in three tiers.  Each ships independently; each is
the natural ramp into the next.

### v1 — BEAUti-faithful (static config-builder)

**User flow:** open EvolBrews → upload alignment → walk panels →
download manifest.json → run separately via CLI
(`evolmoves launch manifest.json`).

**Scope:**
- Panel sequence as above (Taxa / Sites / Clocks / Trees /
  Annotations / Calibrations / Priors / Operators / MCMC / Run).
- Read-only MSA + tree view panel (plugin).
- Plugin discovery via `PluginDescriptor` metadata.
- JSON-Schema validation client-side.
- Static-site deployment — no server.

**Effort:** ~2000 LOC frontend + ~80 LOC TS-backend integration
(`PluginDescriptor` field on `LogTargetTerm`, JSON-Schema generator
wiring, manifest schema validator).  **M-tier (≈ 4–8 PM)** for v1
including CSS polish.

**Validation:** BEAST-tutorial-parity demo (replicate H5N1
phylogeography setup; manifest runs in EvolMoves CLI; posterior
summaries match BEAST within MC noise).

**Why ship this first:** BEAUti users feel instantly at home;
adoption uplift independent of any later capability.

### v2 — In-browser launcher + live dashboard

**User flow:** configure (v1) → click **Run** → chain runs locally in
the browser via Rust/WASM (F5.2 tier) → dashboard pane updates live
with trace plots, ESS estimates, per-operator acceptance rates,
divergence indicators → user can Stop / Save partial trace / re-Save
manifest with current state.

**Adds on top of v1:**
- WASM-engine bridge — wire `runMCMC` to the browser via the existing
  Rust/WASM SMIDE + Felsenstein build.  Stream `onProposal` /
  `onSample` events to the dashboard.
- Dashboard pane components: live trace plot, ESS estimator, per-op
  acceptance histogram, recent-divergence list.  Renderer is a pure
  function: `renderDashboard(chainState) → ComponentTree`.
- Run controls: Start / Pause / Stop / Save.
- Local persistence: chain state survives browser refresh
  (IndexedDB).

**Scope NOT in v2:** mid-run config edits, remote orchestration,
multi-chain orchestration via a backend service.  These are v3+.

**Effort:** ~500 LOC additional on top of v1.  **S-tier (≈ 2–3 PM)**
incremental.

**Validation:** chain that runs in v2 must produce a posterior
indistinguishable (within MC noise) from the same manifest run via
the CLI engine — the two engines (browser WASM, native CLI) must
agree.  Reuses the existing browser/Node parity tests.

**Why ship this second:** v2 is the BEAUti-improvement story —
"configure AND watch, in one tab."  No competing tool has this for
Bayesian phylogenetics; BEAST users currently jump from BEAUti to
terminal + Tracer.

### v3 — Checkpoint-edit-resume (the marquee feature)

**User flow:** chain is running in v2.  User sees that operator X has
3% acceptance and operator Y has 98% (both pathological).  Click
**Pause** → chain checkpoints to local snapshot.  The Operators
panel comes alive with current acceptance-rate annotations; user
adjusts weights (drag a slider; or "lock at observed rate"; or
"reset to plugin default").  Click **Resume** → chain continues from
checkpoint with the new operator weights — *without restarting from
scratch*.  Chain trajectory branches into two posterior streams
(pre-edit + post-edit); user can keep both, discard the pre-edit
half, or save both.

**The user-facing pitch:** tune operator weights during the run,
without losing the burn-in.  No mainstream Bayesian phylogenetics
tool offers this; MrBayes has restart-only, BEAST has restart-only,
RevBayes has restart-only.

**Adds on top of v2:**
- **Checkpoint-as-snapshot mechanic.**  Already supported by F1.3
  `runOrResumeMCMC` infrastructure.  Pause = write snapshot; Resume =
  load snapshot + new config.  Branched chains are two snapshots with
  shared ancestry.
- **Editable manifest at pause time.**  The same panels that built the
  manifest in v1 are re-opened for the paused chain, but with
  observed-state annotations: per-operator current acceptance rate,
  current ESS per parameter, current divergences-since-pause count.
  User edits → resume manifest gets the deltas.
- **Editable surface restricted to safe deltas.**  Operator weights:
  yes.  Adaptation step-sizes (F5.5 extension F state): yes (the
  adapt method can be called manually).  Likelihood model: NO
  (changes the target distribution; would invalidate the chain).
  Tree prior: NO.  The UI greys out unsafe fields with explanatory
  tooltips.
- **Branch-and-keep workflow.**  Pause creates a snapshot tagged
  `<chain-id>-pre-edit-<timestamp>`.  Resume creates the post-edit
  branch.  Both are persisted; user can later compare posteriors,
  diagnose whether the edit improved things, discard whichever
  branch.
- **Multi-pause history.**  Each pause-edit-resume cycle adds another
  snapshot to the chain's history; the manifest gets an `editLog`
  field recording every edit (timestamp, what changed, observed
  rates that motivated the edit).  Manifests with `editLog` are
  reproducible via `evolmoves launch` — replay applies the same edits
  at the same checkpoint iterations.

**F5.5 extension F synergy:** the adaptive-operator-tuning hook from
extension F dovetails with v3.  The adapt method already mutates
operator step sizes during burn-in based on rolling acceptance
rates.  v3 exposes that adaptation to the user — the dashboard shows
the adapt-trajectory, the user can override or accelerate it.  Two
adaptation regimes: automatic (extension F adapt during burn-in) and
manual (user-driven via the pause-edit-resume cycle).

**Scope NOT in v3:** mid-iter in-process state mutation (chain
keeps running while user edits).  That's Tier 5 of the earlier
sketch and is deferred indefinitely — diminishing returns over the
checkpoint-mediated workflow at much higher engineering cost.

**Effort:** ~1000 LOC additional on top of v2.  **M-tier (≈ 3–5 PM)**
incremental.  Most of the work is UI state management for the
pause-edit-resume cycle + the safe-delta enforcement + the editLog
schema; the checkpoint/resume engine work is essentially zero (F1.3
already shipped that).

**Validation:**
- A v3 chain that pauses → resumes without editing must produce a
  posterior bit-identical to the unpaused chain.  Bit-identicality
  regression (the F3.2 pattern) pins this.
- Re-running a manifest with `editLog` via `evolmoves launch`
  reproduces the same posterior bit-identically.
- Operator-weight edit that increases a high-rejection operator's
  weight (e.g., raise a 3% operator from weight 0.1 to 0.5) must NOT
  bias the eventual posterior — once the edit happens, the post-edit
  chain converges to the true target.  Verify on a simulated
  ground-truth fixture.
- UI greying-out of unsafe edits — the model and tree-prior fields
  remain read-only when a chain is paused, regardless of what the
  user clicks.

**Why ship this third:** v3 is the real workflow improvement.  Once
v3 lands, EvolMoves's pitch becomes "the Bayesian phylogenetics
tool where you can tune as you go" — a story no competitor has.

## Sequencing within F6 and beyond

F6 currently covers Polish, GUI, validation.  EvolBrews is the
headline "GUI" deliverable; v1 lands AFTER:

- F1.6 manifest schema extension (so EvolBrews has the full manifest
  surface to target).
- A couple of concrete plugins shipped with descriptors (GTR, Γ, I —
  already shipped; need to add `descriptor?` field and example values).
- Enough of F3.x to have a phylogeography-flavour worked example
  (MASCO is the headline EvolBrews demo — "build a structured-
  coalescent analysis in 5 panels").

v2 lands after v1 has user traction (no point building the live
dashboard if the config-only flow hasn't been validated).  v3 lands
after v2 has stabilised — the checkpoint-edit-resume workflow is
load-bearing on the dashboard already being reliable.

EvolBrews always ships with whichever plugins have descriptors.
Subsequent plugins gain EvolBrews support by adding their descriptor;
no EvolBrews rebuild needed.

## v4 (stretch) — thin-cloud convenience, still no accounts (2026-07-02)

The v1–v3 tiers above are ENTIRELY client-side (static site + WASM engine, no server).  v4 adds
OPTIONAL thin-cloud convenience — always as an addition to, never a replacement for, the free
offline/CLI/BYO-cloud paths.  **Guiding principle (Ian): the infrastructure to do things FREE always
ships before any paid service; every cloud feature has a fully-offline equivalent.**  Each config
gets a **name** (for identifiability) and MAY gently nudge for an **email** (for lost-password
recovery only — NOT an account).

- **v4a — save/resume state+trace via a bookmark URL (no local disk, no accounts).**  From any
  EvolBrews page, "save to cloud" pushes the current manifest + chain state (+ the trace, uploaded
  INCREMENTALLY as it grows) to a very thin backend — an **AWS Lambda → DynamoDB** (a single
  PutItem/GetItem on a `{configName, password} → {manifest, state, traceChunks}` item).  You get a
  **bookmark URL** (config name + a generated password/token in the fragment) that resumes the run on
  a DIFFERENT computer's browser — no local state file.  Trace is chunked so a long run streams up
  rather than re-uploading.  Download-with-password at any time.  (This is the cloud twin of v3's
  local checkpoint-edit-resume — the SAME manifest+state artifact, just stored remotely.)
- **v4b — "instant cluster" via N-browser fan-out (no accounts).**  Configure an analysis with **N
  replicates**; EvolBrews returns **one URL** you point N different computers' browsers at.  Each
  browser runs one replicate's chain (client-side WASM), streaming its trace to the same thin
  cloud store under the named config; you download all N results with the config password.  No
  orchestration server — the browsers are the workers, the Lambda/DynamoDB is just the shared
  results bucket (+ optionally the MC³ swap relay, a later refinement).  Instant heterogeneous
  cluster from whatever machines you can open a browser tab on.

Both v4 pieces are a THIN backend (stateless Lambda + a key-value store); no accounts, no
orchestration, no long-lived servers.  Effort: a small serverless stack (one Lambda + one DynamoDB
table + an S3 bucket for large trace chunks) + the client upload/resume glue.  Scoped in the
execution plan.

## Open design questions

1. **Web app or local-only, and the eventual PAID orchestration option.**  v1–v3 ship static-site
   (local-only); v4 (above) adds thin-cloud convenience with NO accounts.  A further, LATE-roadmap
   option (Ian, 2026-07-02): **managed AWS orchestration** — run/scale chains on AWS entirely through
   the app, paid via Stripe (needs real user accounts).  This is a PURE CONVENIENCE tier and one of
   the LAST things on the roadmap: users will ALWAYS be able to run offline, use the CLI, or do their
   own cloud orchestration for free.  The free path (v4's browser-fan-out "instant cluster" + BYO
   cloud) precedes and outlives any paid service; the paid service is additive monetisation, not a
   gate.  (No longer "NOT a tier" — it IS a planned, final tier, just deliberately last and behind
   all the free equivalents.)

2. **Plugin discovery for third-party terms.**  v1: plugins compiled
   in.  Post-v1: consider supporting user-loaded-from-URL plugin
   descriptors so a community plugin can appear in EvolBrews without
   an EvolMoves release.

3. **Versioning (design settled — see the execution plan).**  The manifest already records
   `evolmovesVersion` + `gitSha`.  The prep design adds THREE more axes: a per-plugin `version`
   field on `PluginDescriptor`; a `registrySchemaVersion` (the descriptor-shape gate, distinct from
   the file-shape `manifestVersion`); and a `pluginVersions` map in the manifest (active plugin →
   version) with a load-time compat check (refuse-newer / warn-older, per-plugin).  Third-party
   plugins carry `minRegistrySchemaVersion` + `minEvolmovesVersion` and must map to an existing
   codec `specType` (a community plugin is a new UI/config of an existing term, not new inference
   code).  Full design + effort in `doc/plans/evolbrews-execution-plan.md`.

4. **Naming — SETTLED (2026-07-02).**  "EvolBrews" is the internal repo name for the dashboard
   workstream; the product is branded **EvolMoves** at **EvolMoves.org** (see the header note).

5. **v3 safe-delta enforcement.**  The "what can be edited at pause
   time" boundary is load-bearing for correctness.  Conservative
   default: only operator weights and adaptation step-sizes are
   editable; everything else is read-only.  Could widen to include
   things that don't change the target (e.g., thinning interval,
   snapshot cadence) but each addition needs explicit verification
   that posterior distributions are unaffected.

## Validation criteria

- Round-trip: EvolBrews-emitted manifest, run via `evolmoves launch`,
  produces a coherent chain.
- BEAST-tutorial-parity demo: replicate the BEAST H5N1 phylogeographic
  tutorial through EvolBrews + EvolMoves, match posterior summaries
  within MC noise.
- Diff-able config: two EvolBrews sessions producing the same
  configuration choices produce byte-identical manifests (modulo
  timestamp / sessionId fields, which should not exist in the
  manifest).
- Cross-platform: works in Chrome / Firefox / Safari on macOS, Linux,
  Windows.
- Accessibility: WCAG AA at minimum.

## Strategic claim

When this ships, EvolMoves has the only Bayesian phylogenetic web
dashboard that:

- Generates a fully self-contained config file (no proprietary save
  format).
- Discovers plugins via descriptors (no per-plugin dashboard code).
- Runs entirely client-side for the config phase (no server needed for
  trial / academic use).
- Targets a manifest that runs unchanged on local machine, CI, or AWS
  fleet.

This is the BEAST competitive parity story for adoption ergonomics.
