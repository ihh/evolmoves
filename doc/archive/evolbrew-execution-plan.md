# EvolBrew / EvolMoves.org — detailed execution plan

**Companion to** `doc/archive/evolbrew-dashboard.md` (the design). This is the *how* + *in what order*.
Scoped 2026-07-02 from three prep-scoping passes (build/release/bundling; plugin discovery/versioning;
neural-kernel groundwork) whose full reports are summarised below.

**Prior art:** `doc/archive/web-readiness.md` (2026-06-24) is the **code-level blocker analysis**
(file:line evidence per browser blocker), the **adapter-injection architecture** (§3), and the
**risk register** (§6) this plan builds on. Its §2-B (WASM web loader), §2-E (browser entry), and §8
(the `OptionSpec` single-source-of-truth registry) have since SHIPPED and are marked ECLIPSED there;
its §2-C (Web-Worker harness) and §2-D (CheckpointStore adapter) remain live and are absorbed into
Phase 2 / Phase 3 below. Consult it for the *how* behind a blocker; consult this doc for *sequence/scope*.

**Product framing (decided 2026-07-02).** One product, **EvolMoves**, at **EvolMoves.org**. "EvolBrew"
is the internal name for the config-builder/dashboard workstream only. **Frontend: React** (settles the
"React/Solid/Svelte" open question — the target viz ecosystem, react-msaview/JBrowse, is React-native).
**Guiding principle (Ian):** the free path always ships before any paid service; every cloud feature has
a fully-offline equivalent; the paid managed-AWS tier is deliberately LAST.

The plan is FOUR foundational infrastructure tracks (Phase 0, parallelisable, mostly "safe to build now")
feeding the FOUR product tiers (v1→v4) already specified in the design doc.

## ⇒ Current execution order (Ian, 2026-07-04)

**STATUS (2026-07-04, end of the marathon build session).** Steps 1–3 below are ✅ **DONE**: Phase 1 (v1
config builder + lean input inspector), direct in-browser data entry (paste/upload/drag + BioNJ tree-less
start + worked examples), and **Phase 2 (in-browser WASM MCMC Worker + live dashboard)** — all shipped on
`evolbrew-param-sampling` and verified END-TO-END in a real browser run (a WASM-backed chain streaming
logL/params traces + a live tree + alignment glyph). The **next steps** are Phase 3 (checkpoint-resume + the
evolmov.es shared page below) and the high-value near-term **post-run analysis view** (consensus tree +
`decodeMEA` consensus alignment + per-`OutputType` renderers — the "2c" renderers; only the *live* dashboard
shipped, not the *results* view). **→ For resuming after a break, read `doc/archive/evolbrew-HANDOFF.md`.**

Do these IN THIS ORDER, deferring public deployment:

1. **Finish Phase 1 — EXCEPT deploy.** Complete the config-builder v1 (naive-user QA fixes landed as the
   M9–M15 generic mechanisms; remaining: the read-only **input inspector**, and any descriptor-completion
   tail). Do NOT do the 0A hosting/deploy step yet — v1 keeps running from the Vite dev/build locally.

   **Viewer decision (Ian, 2026-07-04).** The INPUT inspector is a LEAN custom **1–2 px/residue canvas MSA
   overview** (`web/src/panels/MsaOverview.tsx`) — the whole alignment at a glance for QC (conserved
   blocks, gappy/ragged regions), one `ImageData` blit, ZERO new deps. NOT react-msaview: it's built on
   MUI + MST (~200 KB gz + a UI framework this lean plain-CSS app doesn't otherwise use; the `@jbrowse/*`
   deps are just `svgcanvas` + a MST fork, NOT the JBrowse browser). **react-msaview is reserved for a
   SEPARATE, lazy-loaded results page** on the CONSENSUS alignment (Phase 2), where its interactivity —
   annotation tracks, structure links, sequence search — earns the weight; loading it there keeps it off
   the core bundle.
2. **Direct entry of sequences / data via the UI** (was backlog #29). Let the user PASTE or UPLOAD/drag-drop
   the actual sequence data (FASTA / Stockholm / Newick) in the browser, not just type a file PATH for the
   CLI to read. This also resolves the top naive-user QA blocker (input must be Stockholm-with-embedded-tree,
   no FASTA/Newick ingest) — pair it with an in-browser `evolmoves init`-equivalent (FASTA + optional Newick
   → prepared Stockholm). Having the data client-side is ALSO the prerequisite for Phase 2 running the chain
   in-browser, so this bridges v1 → v2.
3. **Phase 2 — in-browser launcher + live dashboard.** Broken into:
   - **2a ✅ (done, `a5b090a`).** `CheckpointStore` adapter (`ts/checkpoint-store.ts`) — the runners drop their
     `import 'fs'` (lazy-require pattern), so a Web Worker can import them; Node behavior byte-identical.
   - **2b-i (the load-bearing refactor).** The CLI `mcmc` action (`ts/cli/evolmoves.ts` ~488–2300) builds the
     target + registers plugins + dispatches the run ALL inline, reading files via `fs` (`loadModel`, input
     `parseStockholm`, `detectAlphabet`). Extract a PURE, fs-free `runFromManifest`-style core over the
     SINGLE-CHAIN path (`runMCMC` ~2296) that takes an in-memory `History` + resolved params/alphabet + the
     parsed opts + callbacks (`onSample`, `checkpointStore`); the CLI does its file reads then calls it
     (behavior unchanged — existing `mcmc`/CLI tests are the equivalence gate). Families/replica/multichain
     stay CLI-only for browser v1.
   - **2b-ii.** `sampler.worker.ts` wrapping the pure core; `onThinnedSample`/`onAsdsf` → `postMessage`;
     start/pause/resume; thinned + batched payloads.
   - **2c.** One React renderer per `OutputType` (trace+histogram `scalar-posterior`, skyline/HPD
     `trajectory`, MSA-overview + tracks `site-*`/`node-*`, heatmap `coupling-matrix`), fed the in-memory
     alignment from the direct-data-entry increment — no file round-trip.

Deploy (0A hosting on EvolMoves.org) happens AFTER, when Ian calls for it.

---

## Phase 0 — foundational infrastructure (parallel tracks, start now)

### 0A. Packaging + versioned releases  *(build-agent report; ~2–3 days; some steps blocked on decisions)*

Current state: `package.json` is a scaffold — `version 1.0.0`, `main: index.js` (nonexistent), CLI `bin`
points at a `.ts` file with a `#!/usr/bin/env npx tsx` shebang → **the package cannot be `npm install`-ed
and run by a consumer**. `evolmovesVersion`/`gitSha` are real at dev-time but read the source
`package.json` + shell `git` — neither works from a published/bundled artifact.

Steps (SAFE NOW, no decision): `tsconfig.build.json` (declaration + outDir, emits); a `tsup` (esbuild)
`build` script emitting ESM+CJS+`.d.ts` to `dist/`; a **build-time `ts/version.ts` generator**
(`EVOLMOVES_VERSION`/`GIT_SHA` constants, injected at build) and rewire `writeManifest` to import them
(keeps the manifest's version real in published builds); change the CLI `bin` shebang to
`#!/usr/bin/env node` pointing at `dist/cli/evolmoves.js`; split `build:wasm` into
`--target nodejs → rust/pkg-node` and `--target web → rust/pkg-web`; a `.github/workflows/ci.yml`
(typecheck + fast suite + browser-bundle build + size-limit on push/PR).
Steps (need a decision — see §Decisions): `package.json` `exports`/`files`/metadata; Changesets +
`.github/workflows/release.yml` (tag `v*` → build wasm{node,web} → build → test → publish → `gh release`
with the WASM + browser bundle + shaders as assets).

### 0B. Browser WASM path + bundling  *(build-agent report; ~3–5 days; THE hard blocker for in-browser MCMC)*

**Biggest gap:** there is currently **no browser WASM path at all** — all 7 `ts/wasm/*-wasm.ts` shims are
node-only (`createRequire`, `fs.existsSync`, `require` the `--target nodejs` package with synchronous
`fs.readFileSync`). Nothing runs in the browser without this.

Steps (SAFE NOW, all additive, no fork): (1) `ts/browser.ts` kernel entry re-exporting the SAME kernel
modules the Node/CLI path uses (never importing CLI/IO/replica-worker/AWS-SDK). (2) `wasm-pack --target
web → rust/pkg-web` + a browser branch in the wasm shims (`isBrowser()` ⇒ dynamic `import()` +
`WebAssembly.instantiateStreaming(fetch(new URL('evolmoves_bg.wasm', import.meta.url)))`); keep the Node
path unchanged; the kernel already degrades to TS when WASM is absent, so first paint works pre-instantiate.
(3) Guard `ts/felsenstein.ts:45` `createRequire(import.meta.url)` behind `isBrowser()` (bundler-hostile).
(4) **Slim `mathjs`** — an 18 MB dep imported as a namespace by 12 files but using ~10 symbols; per-function
imports or replace the hot-path `expm`/`eigs`/`multiply` with the small dense helpers the Rust tier already
has (the ~2 MB-vs-5 MB+ bundle lever). (5) Keep `@aws-sdk/*` + `worker_threads` (replica exchange) OUT of the
browser entry. (6) `sideEffects: false` (audit the registries first — if any register by import side-effect,
list them). (7) WGSL shaders (already git-tracked in `webgpu/kernels/wgsl/`, and `host.ts:loadShaderAsync`
already `fetch()`es them in-browser) copied to the app's asset dir.
Bundler: **Vite** for the React app (Rollup+esbuild, first-class WASM + `?url`/`?raw` asset imports + React
dev-server); `tsup`/esbuild for the reusable `evolmoves/browser` library the app imports. Add `size-limit`
(gzip budget: JS ≤ ~1.5 MB, WASM ~200–400 KB async, rare plugins lazy-loaded) as a CI gate + a Playwright
in-page WASM smoke test.

### 0C. Plugin discovery export + versioning  *(plugin-agent report; ~7–8 days, mostly the descriptor-completion backlog)*

Current state: the `PluginDescriptor` schema + the two exclusive-group registries are shipped and drive the
CLI, but for EvolBrew there is **no `allPlugins()` aggregator, no `emit-registry` script, no `registry.json`**,
**zero descriptors have `parameters` or `operators` populated** (the Priors + Operators panels have no data),
**~8 shipped plugins have no descriptor at all** (default coalescent, both clocks, trait-CTMC, +Γ, +I,
indel-rates, calibration, monophyly), and **no descriptor↔codec `specType` link** (EvolBrew can render a
panel but can't emit a runnable manifest term).

Steps:
1. `ts/plugin-registry-index.ts` `allPlugins()` = tree-prior + factor + a new `compositionalDescriptors`
   array (the non-exclusive plugins) + the default coalescent; add a `compositional?: boolean` flag so
   EvolBrew renders them as checkboxes not radios.
2. Add to `PluginDescriptor`: `specType?` (the `LogTargetTermSpec['type']` this serialises to — the
   descriptor↔codec bridge, optional since calibration/monophyly have no codec) + `version: string` (per-plugin
   semver) + a registry `schemaVersion` constant. Add `optionKeys?: string[]` (or an `owningPlugin?` tag on
   `OPTION_SPECS` rows) so per-plugin sub-options bind to the dashboard form.
3. `scripts/emit-registry.ts` (`npm run emit-registry`) → `registry.json` `{schemaVersion, evolmovesVersion,
   gitSha, outputTypeTable, plugins:[…]}` + a snapshot test. This is the machine-readable file EvolBrew reads.
4. **Descriptor-completion backlog** (the bulk, parallelisable per-plugin): write descriptors for the ~8
   missing plugins; fill `parameters` (ParameterDescriptor + semanticType) on ALL descriptors — drives the
   Priors panel; fill `operators` (name + default weight) on all — drives the Operators panel; fill `outputs`
   on the 5 factor descriptors missing it. This is F5.6 / task #36 territory (options-in-descriptor).
5. Versioning: manifest `pluginVersions` map (active plugin → version) + `registrySchemaVersion`, bump
   `manifestVersion` 1→2 (accept both; missing `pluginVersions` ⇒ `{}` back-compat), + a load-time compat
   check (refuse newer registry-schema, warn older, per-plugin version warn/error). Third-party contract
   (post-v1): a plugin ships a standalone descriptor JSON with `minRegistrySchemaVersion`/`minEvolmovesVersion`
   and must map to an existing `specType` (a community plugin is a new UI/config of an existing term, not new
   inference code).

### 0D. Neural-proposal-kernel groundwork  *(nn-agent report; ~2–2.5 person-weeks; ALL always-off / correctness-neutral)*

The `reattachMTM` seam is exactly where the design says; `attachmentPolicy` already reserves the
`candidateScorer` spot (`ts/priors.ts:527`, doc-comment) next to the shipped `candidateFilter`. Front-load the
three longest-lead items so a future net "wires to an existing seam + log format":
1. **Trajectory logger** (~3–4 d): an optional `reattachTrace` on `MoveOutcome` (populated only under a new
   `logTrajectory` flag; the `fwd` candidate array already exists), a `ts/experiments/nn-trajectory-logger.ts`
   reading the existing `onProposal` hook, a `--nn-log-trajectories <file.jsonl>` flag, and a second-pass
   backward-windowed MSD reward (reuse `windowedStructureESS`'s signature builder + the RF/branch-length/
   alignment diagnostics distances). Versioned JSONL row. Bit-identical when off.
2. **`candidateScorer` interface** (~2–3 d): add the pluggable real-valued per-candidate residual to
   `attachmentPolicy`, applied identically fwd+rev in `likelihoodWeightedAttachmentProposal.scoreAll` (and the
   Mode-2 dated path) — DB-safe by the same firewall lemma as `candidateFilter`; **zero-init ⇒ bit-identical**
   (pin with a `candidate-scorer-bit-identical.test.ts`). NB `opts.attach==='nn'` already means NNI — the
   residual rides INSIDE the `uniform`/`likelihood` policies, not a new `attach` tag.
3. **Shared featurizer** (~2–3 d): `ts/nn-features.ts` `extractCandidateFeatures(...)` (cheap per-candidate
   scalars: carried-CLV `sSubst`, branch lengths, subtree size, graph distance) + a versioned schema + a
   `nn-features-invariance.test.ts` (features identical under child-permutation + leaf-relabel — the one
   correctness-adjacent item, so fwd/rev featurization agrees). Marginals/∂ℓ∂t/residue-Fitch DEFER to training.
4. Cheap-now (~2–3 d): a feature-schema doc, a `ts/nn-reward.ts` (EMA-standardised composite), a
   `ts/experiments/nn-replay.ts` replay-harness stub (round-trips the JSONL, re-derives `selectionLogQ` from
   logged logits to prove the logs reconstruct ∇log π_θ), a simulator-curriculum tap.
Decision (spec-first): `candidateScorer` is a one-paragraph `\secref{pluggableattach}` amendment (the residual
generalises the filter's {0,−∞} mask to a real additive logit; DB by the same lemma) — propose before landing.

---

## Phase 1 — EvolBrew v1 (BEAUti-faithful static config builder)

Prereqs: 0C (descriptor completion + `registry.json` export) is the load-bearing dependency; 0A (a real npm
package) helps but v1 can run from a Vite app importing the workspace source.

Build: a Vite + React SPA that (1) fetches `registry.json`, (2) renders the 10 BEAUti-equivalent panels
(Taxa / Substitution / Clocks / Trees / Annotations / Calibrations / Priors / Operators / MCMC / Run) purely
from descriptor metadata — the `parameters` semanticTypes drive the Priors panel, `operators` the Operators
panel, `outputs` the (future) results panels, `exclusiveGroup`/`compositional` the radio-vs-checkbox choice,
`requiresLeafAnnotations` the Annotations uploads — (3) emits a `manifest.json` (download / copy) that runs
unchanged via `evolmoves launch`. Read-only MSA+tree inspector via react-msaview. Headline demo: "build a
MASCO / BDMM structured-epidemic analysis in 5 panels." Validation: EvolBrew-emitted manifest → `evolmoves
launch` → coherent chain; byte-identical manifests for identical choices; the BEAST-tutorial-parity demo.

## Phase 2 — v2 in-browser launcher + live dashboard

Prereqs: 0B (browser WASM path) is load-bearing. Run the chain client-side via the browser WASM kernel
(0B); stream `onThinnedSample` into live panels — trace/histogram (`scalar-posterior`), skyline/HPD line
plot (`trajectory`), react-msaview tracks (`site-*`/`node-*`), heatmap (`coupling-matrix`), the tree/MSA
viewers. Each `OutputType` → a pluggable React renderer (swap per type). Pause/resume the in-browser chain.

**Load-bearing architecture (web-readiness §2-C, ~1–1.5 wk).** The MCMC loop does **not** yield to the
event loop (no `setImmediate`/`requestIdleCallback` in `mcmc-runner.ts`), so a long run on the UI thread
**freezes the browser**. v2 MUST run the sampler inside a **Web Worker** (`new Worker(new
URL('./sampler.worker.ts', import.meta.url), {type:'module'})`): WASM and WebGPU both work in-worker; the
`onThinnedSample`/`onAsdsf` callbacks become the `postMessage` progress channel; the message payloads are
already codec-serialized (`tkf-params-codec.ts`/`term-codec.ts`). Two watch-items from web-readiness §6:
**thin the per-sample payload** (post summaries, not full histories — §6.4) and **batch** them; single-chain
first (in-browser replica exchange = the deferred `WorkerHost` Web-Worker port, decision #4). This is the
*how* behind "run the chain client-side" above.

## Phase 3 — v3 checkpoint-edit-resume + the evolmov.es shared-run page

Client-side pause → edit the safe-delta set (operator weights, adaptation step-sizes; widen only with
verified-posterior-invariance) → resume, via the WASM engine + the checkpoint/resume machinery (F4.6, task
#26). `editLog` manifest field (ignored by v1/v2). No server for the single-user case.

### ★ evolmov.es "instant cluster via shared URL" (Ian, 2026-07-04) — the crowdsourcing centrepiece

The short-URL domain is **evolmov.es**. A user prepares an analysis at **evolbrew.org**, clicks
**"Create a public page"**, and the app mints an **evolmov.es shortURL** (with an **admin password**) and
redirects them there. The whole design is **one-time passwords, no user accounts** — everything is a
shareable secret, so cloud state stays trivial.

- **The public run page (admin view).** From the evolmov.es page the admin can: set **max parallel
  replicates**, toggle **results visible to the public** (viewable without a password), and perform other
  live-run management tasks.
- **Contributor links.** The page exposes links carrying a **query-param-encoded "contrib password"** to
  hand out to crowdsourcing volunteers. A volunteer just **points their machine at the link** → it connects
  to an **AWS Lambda** → posts a **temporary lock** → retrieves the current state → starts running MCMC
  **in-browser** → **pushes state regularly back via Lambda → DynamoDB, renewing the lock** (the lock is
  eventually released if no contribs arrive for a while). Optionally the volunteer associates a
  **name/handle + a (hidden?) email address** with their contributions — **for the leaderboard only**.
- **★ The contribution protocol — dead-simple, stateless (Ian, 2026-07-05).** The wire protocol is a pure
  state-transition exchange; the server holds **NO MCMC logic** — it just stores, dedups, and brokers
  seeds. One round-trip:
  - **Checkout (client GET).** For a `manifest`, the client asks for an **open seed** (see "seeds" below).
    Server returns that seed's current frontier: `{ manifest, runTracker, state (History + params + extra
    state), rng }`.
  - **Submit (client POST).** The client runs a **fixed increment** of moves in-browser, then posts back
    `{ runTracker' (move count advanced by exactly that fixed step), nextState (next History + params +
    extra), nextRng }`.
  - **Store + dedup.** The server **stores every submission** and **dedups** them — idempotent on
    `{seed, moveCount}`, so re-posting an already-recorded frontier (or two volunteers landing the same
    corroborating increment) is absorbed, not double-counted.
  - **Seeds = parallel chains.** Each **seed is an independent parallel chain.** The server can **list the
    open (available) seeds** for a manifest, under **server-defined policies** — e.g. whether an increment
    must be **corroborated N-fold** (two+ volunteers reproduce the same next-frontier from the same
    (state, rng)) before the chain advances, or not; and how many seeds may be checked out at once.
  - **Admin** decides **how many initial seeds to post** (= the number of parallel chains launched).
  - Net: the server is a content-addressed store of `{ seed → chain of (moveCount, state, rng) frontiers }`
    with a checkout + dedup + optional-corroboration policy. Determinism (same state + same rng ⇒ same next
    frontier — the RNG-replay property in `ts/rng.ts`) makes corroboration a byte-for-byte equality check.
- **The password model (all changeable/disableable by the admin at any time):**
  - **admin password** — full control; can change the contrib password at any time. (Maybe prompt the admin
    for a **recovery email** when first creating the evolmov.es link — the ONLY optional identity, recovery
    only, not an account.)
  - **contrib password** — embedded in the contributor links; gates contributing MCMC time.
  - **trace password** — gates downloading traces.
  - **leaderboard password** — gates seeing whose **IP address** (or **name/handle** if entered) has
    contributed the most cycles.
- **Cloud load is deliberately light** (serverless / very cheap): download the registry + current state,
  upload/stash **compressed** trace data, compute the leaderboard. No user management, no heavy state.
- **Bonus — screensaver plugin registry.** An incentive layer: a contributor gets to **watch a little
  cartoon / procedural animation / etc. while their CPU grinds** (a plugin *registry* so the screensavers
  are pluggable, like the model/OutputType registries).

**AWS deployment plan** is needed at this stage (checkpoint/resume + the shared page + the Lambda/DynamoDB
backend) — see `doc/plans/aws-deployment.md` (to be written; `aws-execution.md` holds the earlier SBC-fanout
infra, a different concern). The serverless surface is small: Lambda (stateless Put/Get + lock renew),
DynamoDB (`{configName,password} → {manifest,state,leaderboard}`), S3 for large compressed trace chunks.

**Checkpoint I/O adapter (web-readiness §2-D/§3, ~3–4 d).** The kernel's snapshot save/load is the ONE
remaining embedded `fs` call in core (`mcmc-runner.ts` ~2560/3213, `replica-mcmc.ts`). Introduce a
`CheckpointStore { save(snapshot):Promise<void>; load():Promise<Snapshot|null> }` adapter — Node impl =
`fs`, browser impl = **IndexedDB** (or a download/upload blob for portability, since IndexedDB is
origin-scoped — §6.5) — and inject it at startup. **NOTE:** the Phase-2 worker already landed a
`CheckpointStore` split (`ts/checkpoint-store.ts` + fs-free `ts/checkpoint-store-memory.ts`); this Phase-3
work adds the IndexedDB impl + the resume UI on top of it.

**Checkpoint I/O adapter (web-readiness §2-D/§3, ~3–4 d).** The kernel's snapshot save/load is the ONE
remaining embedded `fs` call in core (`mcmc-runner.ts` ~2560/3213, `replica-mcmc.ts`). Introduce a
`CheckpointStore { save(snapshot):Promise<void>; load():Promise<Snapshot|null> }` adapter — Node impl =
`fs`, browser impl = **IndexedDB** (or a download/upload blob for portability, since IndexedDB is
origin-scoped — §6.5) — and inject it at startup. This is one instance of web-readiness §3's guiding
principle: **core stays pure; every platform-specific concern (checkpoints, progress `Sink`, `WasmBackend`,
`ShaderSource`, parallel `WorkerHost`) lives behind a small adapter injected at app/worker startup.** Small
residual core-I/O cleanups ride along: split `leaf-annotations.ts` parser (pure, keep) from its `fs` loader,
and route `posterior/stepping-stone.ts` `process.stderr.write` through the progress `Sink`.

## Phase 4 — thin-cloud convenience (v4), then the eventual paid tier (last)

- **v4a save/resume via bookmark URL** + **v4b instant-cluster N-browser fan-out**: the concrete realization
  of the Phase-3 evolmov.es spec above — the thin serverless stack (Lambda stateless Put/Get + lock renew,
  DynamoDB `{configName,password} → {manifest,state,leaderboard}`, S3 for compressed trace chunks), the
  contributor-link flow, incremental trace upload, the **leaderboard** computation (cycles by IP / handle),
  the **screensaver plugin registry**, and password rotation. The browsers are the workers; the cloud is just
  the shared results store + lock coordinator (+ an optional MC³ swap relay later).
- **Managed AWS orchestration (paid, LAST):** run/scale on AWS through the app, Stripe billing, real accounts —
  a pure-convenience final tier, always behind the free browser-fan-out + BYO-cloud + CLI paths. Not built until
  the free stack is mature.

## Repo separation (Ian, 2026-07-04, cross-cutting decision)

There is (and will be more) **back-end / cloud infrastructure we don't necessarily want to release**. Two
options were weighed; **Ian prefers the second**:

1. ~~Public `@ihh/evolmoves` + split the backend into a separate (private) repo.~~
2. **✅ Keep `@ihh/evolmoves` PRIVATE (the full repo), and publish a curated public SUBSET to
   `@evoldoers/evolmoves`.** The public subset = the kernel + web app + docs (everything a user/contributor
   needs); the private-only = backend/cloud infra (Lambda, DynamoDB glue, orchestration) + any unreleased
   services. A publish script (subtree/filtered export) keeps `@evoldoers/evolmoves` in sync from the private
   monorepo. This keeps one dev repo while controlling what's public.

---

## Decisions for Ian (consolidated)

**Build/release/bundling (0A/0B):** (1) npm-publish vs GitHub Packages (rec: public npm). (2) Keep WASM
gitignored + ship as a built release asset (rec) vs commit it. (3) Vite for the app (rec) vs pure-esbuild.
(4) In-browser replica exchange (Web Worker port) in scope for v2, or defer (rec: defer).
**Plugin discovery/versioning (0C):** (5) Add `specType` to descriptors (rec: yes — the codec bridge).
(6) `optionKeys` on descriptors vs `owningPlugin` on OPTION_SPECS rows. (7) `manifestVersion` 1→2 + a
separate `registrySchemaVersion` (rec: both axes). (8) `compositional?` flag for non-exclusive plugins (rec: yes).
(9) Third-party = descriptor-only over existing `specType`s (rec: yes).
**Neural kernel (0D):** (10) RLOO baseline over the candidate set (not the K length-retries). (11) Propose the
`candidateScorer` LaTeX amendment now (rec: yes). (12) Freeze the v1 feature-schema before logging.

## Sequencing + effort

Phase 0 tracks run in PARALLEL and are mostly "safe now" (additive, no fork, no kernel-logic change):
0A ≈ 2–3 d, 0B ≈ 3–5 d, 0C ≈ 7–8 d (descriptor backlog is the bulk, per-plugin parallel), 0D ≈ 2–2.5 wk.
The critical path to a usable EvolBrew v1 is **0C (descriptors + registry.json) + a Vite React shell**; the
critical path to v2 (live in-browser) is **0B (browser WASM)**. 0D (neural groundwork) is an independent track
that banks training data + the DB-safe seam early. The paid tier is explicitly last.

## Risks to measure (from web-readiness §6)

Carried forward from the code-level audit; measure early (the 0B Playwright smoke + a P0 micro-benchmark are
the natural home):
1. **WASM linear-memory growth in long browser runs** — wasm-bindgen reclaims only on JS GC; verify under a
   browser's GC + `memory.grow` limits for large sequences / long chains.
2. **Bundle size** — `mathjs` (the ~2 MB lever, 0B step 4) + the WASM binary + WGSL; lazy-load the WASM/GPU
   paths; gate with `size-limit` (JS ≤ ~1.5 MB gzip, WASM ~200–400 KB async).
3. **Performance vs native** — browser WASM ≈ 1.5–2× slower; set UX expectations (smaller datasets, or GPU).
4. **Worker serialization cost** — per-sample `postMessage` of large histories can dominate; post summaries
   not full histories (Phase 2), and batch.
5. **Checkpoint portability** — IndexedDB snapshots are origin-scoped; offer explicit file download/upload as
   the portable resume transport (Phase 3, and the v4 cloud store).
