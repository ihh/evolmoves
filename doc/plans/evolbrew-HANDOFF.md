# EvolBrew / EvolMoves.org — HANDOFF & resume-from-hiatus pointer

*Single source of "where are we, what's next, how to pick up". Written 2026-07-04 at the end of a long
build session. Read this first after a break.*

## Which docs are which (the roadmap sprawl, resolved)

- **`evolbrew-execution-plan.md`** = the **authoritative phased plan** (Phase 0→4). Start here.
- **`evolbrew-roadmap.md`** = the running **backlog** (durable feature ideas; not sequenced).
- **`competitive-platform-roadmap.md`** = the **kernel** feature audit (§0bis table) — models/moves/priors,
  not the web app.
- **Superseded** (kickoff / one-time handoff docs; each now carries a "SUPERSEDED → this file" header,
  kept in place because they're still referenced): `evolbrew-kickoff.md`, `nn-kernel-kickoff.md`. (The
  nn-kernel branch is separate + still highly experimental — see "Branches" below.)
- **Still-live technical detail** (referenced from the execution plan — don't move without rewiring refs):
  `web-readiness.md` (the platform-adapter blueprint), `evolbrew-dashboard.md` (plugin-discovery / OutputType
  design, 10 refs), `evolbrew-review-mechanisms.md` (the M-series generic mechanisms). Fuller consolidation
  (moving these to `doc/archive/` + fixing ~16 refs) is a deliberate follow-up, not done at the hiatus.

## Where we are (branch `evolbrew-param-sampling`, merged to `main`)

**Phase 2 is DONE** and verified end-to-end in a real browser. EvolBrew (the EvolMoves.org config builder at
`web/`) now:
- Builds a self-contained `manifest.json` from model choices (runs unchanged via `evolmoves launch`).
- Takes data by **paste / upload / drag-drop** in the browser; a **tree-less alignment builds a BioNJ start**
  (subs-only distance by default); two authentic **worked examples** (BEAST primate-mtDNA, BAli-Phy globins).
- **Runs the MCMC IN THE BROWSER** (`sampler.worker.ts`, WASM-backed) off one click, streaming a **live
  dashboard**: logL/logPrior/param traces (bounded O(N), not O(N²)), a live **tree glyph** + **alignment
  overview**, **Stop** (keeps the partial trace), **Download trace (TSV)**.
- Move-weight controls (alignment / tree / advanced), Site-rate (+Γ/+I) folded into Substitution, prominent
  Run action, config freezes while running.

This session's landmarks (all on the branch): moon-phase logo; subs-only warm-init distance
([[subs-only-warm-init-distance]] in agent memory); self-contained inline manifests; the Phase-2 worker +
dashboard; three real browser-only bugs found + fixed (Vite worker dep-reload, WASM URL base, stale
`rust/pkg-web`).

**Phase-2c shipped after that (2026-07-04), all browser-verified:**
- **Post-run analysis view** — on a completed *or* stopped run the worker decodes the posterior
  **consensus tree** (`tree-consensus.ts:maxCladeCredibilityTree`, MCC) + **consensus alignment**
  (`consensus.ts:decodeMEA`, MEA) from the retained `sampledHistories`; the `ResultsPanel` renders them
  (TreeGlyph + MsaOverview + MEA/clade-credibility scores).
- **Cooperative Stop** — `MCMCConfig.shouldStop` (node byte-identical, cli.test 64/64) lets a Stopped run
  RETURN its partial trace so the consensus still decodes (a hard `terminate()` used to discard it).
- **Live MSA fisheye** — `msa-fisheye.ts` (`updateActivity` + `allocate`): the worker diffs the overview
  every thinned sample into per-**column** + per-**row** exponential-decay change-recency; `MsaOverview`
  gains opt-in `colActivity`/`rowActivity` props → a **canvas 2D fisheye** (mutated column widens strongly
  MAG_H=12; its row heightens subtly MAG_V=2.5; fixed total canvas so the region magnifies + fades). The
  consensus/input MsaOverview passes no activity ⇒ byte-identical uniform. Caption "size ∝ recent change".
  - **Deferred smoothing (the "careful way", Ian 2026-07-04):** the fisheye updates in ~10-sample steps
    (msa cadence). Canvas is the agreed renderer (not CSS — scales to big alignments). The elegant smooth
    version is a **spring / quadratic-potential force-layout** — columns repel with springs, energy-minimizing
    — so widths relax continuously instead of stepping. "A roving fisheye is fine for now."

## Next steps (in rough priority)

1. **Post-run analysis / results view** (the high-value near-term; "Phase 2c" that did NOT ship — only the
   *live* dashboard did). On `done`, decode in the worker: **consensus tree** (majority-rule) + **consensus
   alignment** (`consensus.ts:decodeMEA`, TCS/SPS) + the per-plugin **`OutputType` renderers** (site-quantity,
   node-label, trajectory, scalar-posterior). Present in a results view; this is where **react-msaview** slots
   in (lazy-loaded, separate page — see the viewer decision in the execution plan).
2. **Phase 3 — checkpoint-edit-resume + the evolmov.es shared page.** IndexedDB `CheckpointStore` impl on top
   of the already-landed split; the "Create a public page" flow. **The evolmov.es crowdsourcing spec ("instant
   cluster via shared URL", contrib/trace/leaderboard one-time passwords, Lambda→DynamoDB, screensaver plugin
   registry) is written up in the execution plan Phase 3/4 — read it there.**
2b. **AWS deployment plan** — write `doc/plans/aws-deployment.md` (the serverless surface: Lambda + DynamoDB
   + S3). Needed for Phase 3/4.
3. **Deploy** — LAST, on Ian's explicit call. Domain: **evolmov.es** (short URLs). Do NOT deploy unprompted.

Trace-processing algorithms (consensus, ESS, decodeMEA rendering) are the natural "one or two" tasks to pick
off next if there's an hour.

## How to resume / run it

```bash
npm install
npm run build:wasm      # rebuilds BOTH node (rust/pkg) AND web (rust/pkg-web) tiers now
cd web && npm run dev   # dev server on http://localhost:5173/
```
- **⚠ WASM gotcha (bit us this session):** `rust/pkg-web` (the browser WASM the worker loads) is gitignored
  and was silently stale (missing a function added later to `rust/src`). `npm run build:wasm` now rebuilds
  BOTH tiers — run it after any `rust/src` change. If the browser MCMC throws
  `mod.<fn> is not a function`, that's a stale `rust/pkg-web`.
- **Vite worker deps:** `web/vite.config.ts` `optimizeDeps.entries` crawls the worker so its kernel-only deps
  (e.g. `mersennetwister`) are pre-bundled — otherwise the first run force-reloads the page mid-run.
- Tests: `npm test` (fast, ~4 min), `npm run typecheck`, `cd web && npx tsc --noEmit && npm run build`.
- Commit hygiene: Ian authorized **regular commit+push** on this branch ([[commit-push-regularly-evolbrew]]).

## Branches / repo

- **`main`** ← fast-forwarded to `evolbrew-param-sampling` (this work) so the separate **nn-kernel** branch can
  pick it up from `main`. We are NOT pulling nn-kernel's (highly experimental, not-yet-working) code in.
- **Repo separation (decided):** keep `@ihh/evolmoves` PRIVATE (full monorepo); publish a curated public
  SUBSET to `@evoldoers/evolmoves` (kernel + web app + docs). See the execution plan.
- Stale agent worktrees/branches were pruned; SBC/test result dirs were untracked + gitignored (they'd been
  committed to the repo root by mistake).
