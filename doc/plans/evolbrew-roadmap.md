# EvolBrew roadmap / backlog

The living backlog for the **EvolBrew** web UI (the EvolMoves.org config builder, `web/`) and the
CLI/kernel work it depends on. This is the durable, repo-tracked home for pending + future items —
agent task lists are ephemeral; this file is the record.

Companion docs: `evolbrew-execution-plan.md` (the phased plan), `evolbrew-dashboard.md` (plugin-discovery
design), `evolbrew-kickoff.md`. The overall platform roadmap is `competitive-platform-roadmap.md`.

_Last updated 2026-07-03._

---

## Recently shipped (this stream)
- Generic multi-group **`exclusiveGroups`** conflict mechanism (retired per-category custom logic;
  clock/phylogeography single-select, MixDom↔MixFrag, MASCO↔Lemey/↔Yule all fall out of one rule).
- MASCO cross-panel "selected under Trees" note. Auto-detect alphabet default + proposal note.
- **K80** preset. Substitution **promote-to-parametric** (empirical→GTR seeded, codon→GY; warning for
  non-promotable). **`proposalMoveKeys`** (archetype split-merge → Sampler pane) + TKF-DP hyperparameters.
- Stockholm `#=GF` extra-annotation fix; the **`#=GC`/`#=GS`/`#=GR` codec** (`ts/io/stockholm-annotations.ts`).
- **strict-clock** wired (`--strict-clock`) — CLI+kernel v1 (DB-validation in progress).

## Near-term UI (App.tsx — mostly blocked on the Trees-restructure merge, same file)
1. **Indel back in Parameters.** Remove the separate "Indel rates" compositional panel; the TKF92 base
   indel sampling appears automatically in **Parameters — what to sample** alongside "Substitution model
   (base)", with the all-unchecked warning. (Correcting an earlier dedupe that kept the wrong one.)
2. **Substitution radio subdivided by alphabet** (DNA / protein / codon groupings), mirroring the Trees
   pop-gen/phylodynamic split.
3. **Value-flag plugin input labels** — `trait-ctmc` (`<states>`), `exponential-branch-length`
   (`<rate>`), `branch-omega`/`branch-site-omega` (`<taxa>`) need human labels ("Foreground taxa", …)
   instead of the raw flag; MixFrag's optional `[file]` should read as optional. (task #26)
4. **Strict-clock UI toggle** — enable the Strict radio in the Trees clock sub-region once strict-clock
   is DB-validated (currently rendered disabled "coming soon").
5. **`-m` model-file semantics UX** — make clear in the UI that "Model JSON" is the fixed *base/proposal*
   (substitution matrix + TKF92 indel + alphabet), promoted to sample its params, and that plugin
   targets (CAT/TKF-DP/MixFrag/…) are chosen separately and override a factor. (See the FAQ note below.)
6. **Sub-param collapse transition.** When a radio's sub-params disappear (selecting a sibling), the
   radios shift and the user loses sight of the option they just clicked. Give the sub-param containers a
   max-height/opacity collapse transition (contraction delay) so the shift is gradual and the eye can
   follow — i.e. keep the container mounted and toggle a `.collapsed` class rather than instant-unmount.

## Round-2 UI feedback (Ian, 2026-07-03) — to action
- **"Empirical model (from -m)" label** is unclear — clarify (it's the fixed matrix from the `-m` file,
  or the auto-picked built-in when none). Say what it actually is.
- **Add Jukes-Cantor, F81, GTR as models for ANY alphabet** (incl. custom). F81 + HKY85 should
  **warm-init their frequencies from the input data** (empirical π). Likely needs a custom plugin per
  model + wiring so they're offered for every alphabet kind.
- **"Sample GTR substitution parameters"** needs the all-unchecked warning (like "Sample the indel
  parameters") when both sub-options (π, exchangeabilities) are off.
- **"No MCMC sampling moves…" warning** should be a FALLBACK only (a newly-authored plugin that failed
  to expose a promotion scheme). Our plugins shouldn't trigger it. Jukes-Cantor is the one legitimate
  case → give it a custom message: **"The Jukes-Cantor model has no free parameters that can be sampled."**
- **Manifest.json pane still shows manifest-builder errors for some options** — many from empty required
  text inputs. Action: **drive a browser + systematically sweep** every option for build errors; and
  when the cause is an empty required input, **error-style that input** (same color as the error text),
  not just the manifest pane.
- **"Summed-out MSA" is mis-categorised** — it's an INDEL scoring scheme, not a substitution model. Move
  it to the Indel-model group; rename to something like **"Marginalize indels; sample ancestral sequences"**.
- **Branch-site ω** — is "Branch-**SITE**" caps intentional/standard? (No — lowercase it: "branch-site".)
- **coupling-matrix output for TKF-DP** should be available even when param-sampling is off (the Potts
  coupling structure exists regardless) — investigate why it's greyed.
- **Alphabet dropdown**: drop the "(ACGT)"/"(ACGU)" spell-outs and the "(20 aa)" reminder.
- **"Free branch lengths" submenu collapses instantly** — the collapse transition isn't applied there;
  make the collapse styling uniform across ALL sub-param containers.
- **General mechanism #1 — cross-group decorative text.** A plugin located in one group should be able to
  declare hint text in ANOTHER group (e.g. Phylogeography shows "structured-coalescent phylogeography
  (MASCO) is under Trees" as a wayfinding hint, distinct from the existing conflict "selected elsewhere" note).
- **General mechanism #2 — aligned option grids.** Any group of options presented together (e.g. the MCMC
  panel: label / input / default) should align in a grid/table, not ragged. Make it a shared style.
- **Then: naive-user QA.** Delegate an adversarial "naive user" agent to poke around the live page
  cluelessly and file a usage report.

## Refactors (grown-monolith cleanups)
- **Extract components from `App.tsx`** — the Trees / Parameters / Sampler / Files panels + the promote
  control into their own files before the SPA grows further.
- **Restructure `cli/evolmoves.ts`** — the `mcmc` handler is a very large monolith; split by concern
  (model loading, Mode-2 setup, move registration, output).
- **Scrub "Mode 1" / "Mode 2" from user-facing messages** (see guideline below) — many `--time-tree`
  stderr lines say "Mode-2 (time-tree): …"; reword to plain language.

## ⚠ Deployment blocker (fix in progress)
- **`cd web && npm run build` (vite/rollup production build) fails** — `ts/webgpu/host.ts` (reached via
  the wasm shims' `import('../webgpu/host')`) statically imports the Node-only `webgpu` npm package
  (`createRequire`/`node:path`), which rollup can't resolve for the browser. The app dev-serves fine
  (esbuild is lenient) but can't be deployed. The browser never uses the Node `webgpu` package
  (`navigator.gpu` + guarded host construction), so the fix is a vite alias/stub for the browser build —
  not a kernel change. (Pre-existing EvolBrew-0B browser-safe-entry hole.)

## Kernel / CLI
- **strict-clock DB validation** (in progress) — confirm the shared rate + node times sample the correct
  posterior; add a permanent regression test; decide whether a dedicated shared-rate move is needed
  beyond `upDownOp`.
- **CLI reframe** (older items): Model(target)-vs-Sampler(proposal) help groups (#16);
  `--subst-model`/`--indel-model` structure selectors (#18).
- **Data-fit proposal π** — call `warm-init.resolveProposalQ` in the CLI init pass so the modelless
  proposal's frequencies come from the alignment, not uniform.

## Downstream / future deliverables
- **Auto-generate an MCP server from the plugin registry.** Emit an MCP tool/resource file directly
  from the `PluginDescriptor` registry (the same source that drives the CLI + EvolBrew UI), so the
  EvolMoves models/moves are callable as MCP tools without hand-maintaining a separate schema.
  (Ian, 2026-07-04.)
- **EvolBrew input UX** — multiple input formats + autodetection; paste-in trees/alignments in the web
  form (not just file paths); baked-in worked examples for every alphabet + several models; drag-and-drop
  upload with highlighting hints. (task #29)
- **Stockholm codec → trace outputs.** The `#=GC/#=GS/#=GR` codec exists; connect it to plugin trace
  outputs (trace-averaging) via the `OutputType`→renderer plumbing, closing the deferred per-site/per-node
  reports for codon-site-ω, RASER, branch-ω, branch-site-ω. Add a `site-node-*` `OutputType` cell for the
  per-(site,branch) `#=GR` grain (RASER's shift report is latently this).
- **★ Integrated viewer → rate-colored structure pipeline.** [react-msaview](https://github.com/GMOD/react-msaview)
  (JBrowse MSA) is the intended alignment+tree viewer and consumes Stockholm `#=Gx` metadata directly.
  Stockholm tags can carry **PDB IDs** (and/or react-msaview can resolve **UniProt IDs → the AlphaFold
  structure database**); react-msaview renders protein **structures** linked to the alignment by mouseover.
  ⇒ a fully-integrated front end taking a user from **sequences → alignment+tree → a rate-colored 3-D
  structure**. The `#=Gx` codec + the per-site/per-node `OutputType` reports are the data-side groundwork.

---

## Guidelines (repo conventions, applied to EvolBrew + kernel messaging)
- **No "Mode 1" / "Mode 2" in user-facing text.** These are internal jargon for the branch-length-vs-
  time-tree parameterisations. In UI copy, CLI help, and CLI stderr, use plain language ("free branch
  lengths" / "dated time-tree") instead. (Ian, 2026-07-03.)

## FAQ / clarifications
- **What is "Model JSON" (`-m`)?** The fixed **base model = proposal**: an alphabet + a substitution
  matrix (single or a profile mixture) + TKF92 indel rates (λ, μ, r). It is *not* auto-promoted to
  sample-able — you **promote** it explicitly (substitution → GTR/Goldman-Yang in *Parameters — what to
  sample*; indel → the indel-sampling group). It does **not** itself contain TKF-DP / CAT / MixFrag /
  MixDom params — those are separate plugin **targets** selected in the Substitution/Indel menus that
  *override* the base factor they own (some also *read* the `-m`, e.g. TKF-DP takes its column classes
  from an `-m` profile mixture; Goldman-Yang reuses the `-m` codon alphabet). So `-m` = the proposal +
  alphabet + seed; promotion and plugins are the sampled targets.
