# Web-readiness audit & refactor plan (single-page web app deployment)

**Status:** audit / plan. Prepared 2026-06-24. **PARTIALLY SUPERSEDED 2026-07-02.**
**Goal:** run the EvolMoves sampler in a browser single-page app (SPA) — load
sequences, configure a model, run MCMC, watch progress, download results — with
WASM (CPU) and optional WebGPU acceleration, all client-side.

> **⚠ Read this first (2026-07-02).** The current AUTHORITATIVE web plan is the
> EvolPlans pair: **`evolplans-execution-plan.md`** (the *how* + order — Phase 0
> infra tracks 0A–0D feeding product tiers v1–v4) and **`evolplans-dashboard.md`**
> (the *design*: EvolMoves.org, React, react-msaview, the thin-cloud v4). This
> document remains the **detailed file:line blocker analysis + the adapter
> architecture (§3) + the risks (§6)** those plans build on — but several §2/§8
> recommendations have SHIPPED or been folded into the execution plan and are
> marked **[ECLIPSED → …]** in place below. What is still live and load-bearing:
> **§2-C (Web-Worker harness / main-thread yielding)** — folded into execution-plan
> Phase 2; **§2-D (CheckpointStore adapter)** — Phase 3; **§3 (adapter-injection
> principle)** and **§6 (risks)** — referenced by both. Where the two disagree,
> the execution plan wins on *sequencing/scope*; this doc wins on *code-level detail*.

---

## 0. Verdict

**The core is in better shape than a typical Node project**, and the refactor
is *moderate and well-bounded*, not a rewrite. Two structural facts make this
easy:

1. **Core algorithm modules are already environment-agnostic.** Every Node-API
   touch in the kernel is a *feature-flag guard* written defensively as
   `typeof process !== 'undefined' && process.env.X === '1'` — e.g.
   `felsenstein.ts:344`, `mcmc.ts:1044/1054`, `submat.ts:200`, `gpu-policy.ts:52`,
   `cache/column-memo.ts:121`, `substmodels/mixfrag.ts:393`. In a browser these
   evaluate to "flag absent → default behaviour"; they do **not** crash.
2. **Output is already callback-based.** The runner does **not** write traces /
   samples / diagnostics itself — it calls back (`onThinnedSample`, `onRecord`,
   `onAsdsf`, …) and the **CLI** wires `fs` to those callbacks
   (`cli/evolmoves.ts`). So the "abstract file-writing out of core" work the
   user flagged is *mostly already done*. The one exception is **checkpoint
   snapshots** (see §2-D).

Net estimate for a **minimal single-chain SPA** (WASM CPU + optional WebGPU, no
parallel replicas): **~4–6 person-weeks.** Parallel replicas in the browser add
**~1–2 weeks** and are deferrable.

---

## 1. What is already web-ready (do NOT redo)

| Area | Evidence | Status |
|---|---|---|
| Env-guarded feature flags in core | `felsenstein.ts:344`, `mcmc.ts:1044`, `submat.ts:200`, `gpu-policy.ts:52`, `mixfrag.ts:393`, `column-memo.ts:121` | All `typeof process` guarded → safe in browser |
| Trace/sample/diagnostic **output** | runner uses `onThinnedSample`/`onRecord` callbacks; `fs.writeSync` lives only in `cli/evolmoves.ts` | Already abstracted |
| WebGPU host | `webgpu/host.ts:101,108,116` branch on `navigator.gpu`; `loadShaderAsync` (`host.ts:178-185`) already `fetch()`es WGSL in browser | Browser branch exists |
| RNG / determinism | `rng.ts` LCG + `mersennetwister` (pure JS, seeded) | Browser-safe |
| Dependency hygiene | **no** core module imports `@aws-sdk/*` or `commander` (both are CLI/infra only); no Node `Buffer` in core | Bundle-safe |
| Serialization | `History`↔JSON via cigartree codecs; `tkf-params-codec.ts`, `term-codec.ts` already exist for the worker boundary | Reusable for worker messages |

---

## 2. Blockers, by category (file:line evidence + effort)

### A. Build system & module format — **~3–5 days**

> **[PARTIALLY ECLIPSED → execution-plan 0A/0B]** The `--target web` WASM build
> (`build:wasm:web` → `rust/pkg-web`) and the browser kernel entry shipped 0B
> (2026-07-02). The `newick-meta.ts` `require('../tree')` sites are gone; one
> `require('../felsenstein')` remains at `felsenstein-wasm.ts:373` (a lazy
> circular-import avoidance) and `mathjs`-slim is still open — both are named 0B
> deferrals. The Vite bundler config + tree-shaking confirmation are execution-plan 0A/0B.

- `tsconfig.json` emits `module: commonjs`, `target: es2016`
  (`tsconfig.json:14,28`), while `package.json` is `type: module`. The project
  runs via `tsx`, not a browser bundler. A SPA needs **ESM output + a bundler**
  (Vite or esbuild recommended).
- **Dynamic CJS `require()` in core** breaks under an ESM bundler:
  `io/newick-meta.ts:151` (`require('../tree')`), `:170` (`require('../tree')`),
  `wasm/felsenstein-wasm.ts:389` (`require('../felsenstein')`). Convert to
  static `import` or `await import()`.
- Worker bootstrap uses `import.meta` + `fileURLToPath` (`replica-worker-pool.ts:13,19`)
  — Node-flavoured (see §2-C).

**Work:** add Vite/esbuild config; switch a *web* tsconfig to `module: esnext`,
`moduleResolution: bundler`; fix the 3 `require()` sites; confirm tree-shaking
drops `cli/` and `experiments/`.

### B. WASM browser target + dual loader — **~1 week**

> **[ECLIPSED → SHIPPED 0B, 2026-07-02]** Done. `ts/wasm/wasm-loader.ts` provides
> `isBrowser()` + `getWasmModuleSync()` (Node lazy `createRequire`) +
> `initBrowserWasm()` (async `instantiateStreaming` of `rust/pkg-web`); all 7
> `ts/wasm/*-wasm.ts` shims migrated to it; `package.json` has `build:wasm:node` +
> `build:wasm:web` and a browser/node `exports` map. Node byte-identical (wasm-parity
> + `mcmc.test.ts` green). The "pre-`init()` once, keep sync accessors" pattern this
> section recommended is exactly what shipped.

- Build is `wasm-pack build --target nodejs` (`package.json:13`). The loader
  `tryLoadWasm()` (`wasm/smide-wasm.ts`) does
  `new URL(import.meta.url)` → `path.resolve(... 'rust/pkg/evolmoves.js')` →
  `fs.existsSync` → `nodeRequire(pkg)`. This is Node-only on three counts
  (`fs`, `nodeRequire`, the nodejs-target glue). Same pattern in
  `wasm/{felsenstein,fsa,holmes-rubin}-wasm.ts` (each has its own
  `fs.existsSync(pkg)` loader: `felsenstein-wasm.ts:92`, `fsa-wasm.ts:224`,
  `holmes-rubin-wasm.ts:56`, `smide-wasm.ts`).
- **Browser needs** a `wasm-pack build --target web` (or `bundler`) artifact and
  an async `init(wasmUrl)` loader. The current loaders are **synchronous**
  (`wasmAvailable()` is sync) — the browser WASM init is **async** (fetch +
  compile). Either pre-`init()` once at app start and keep the sync accessors,
  or make availability async.

**Work:** (1) dual Rust build (`build:wasm:node` + `build:wasm:web`); (2) a
`WasmBackend` adapter with a Node branch (today's `require`) and a browser branch
(`import init, * as wasm from '.../pkg-web/evolmoves.js'; await init()`); (3)
one-time async init in the app/worker startup so the four `*-wasm.ts` modules
keep their sync `wasmAvailable()` afterwards.

### C. Concurrency & main-thread blocking — **~1–1.5 weeks**

> **[STILL LIVE → execution-plan Phase 2]** Not yet addressed (still `worker_threads`;
> no main-thread yield in `mcmc-runner.ts`). This is the load-bearing architecture for
> the v2 in-browser launcher: the chain MUST run in a Web Worker or it freezes the UI.
> Folded into execution-plan Phase 2 (which otherwise says only "run the chain
> client-side" — this section is the *how*, incl. the per-sample `postMessage` payload
> thinning of §6.4).

- **The MCMC loop does not yield to the event loop.** No `setImmediate`,
  `await new Promise(setTimeout)`, `requestIdleCallback`, or `process.nextTick`
  anywhere in `mcmc-runner.ts` / `replica-mcmc.ts`. `runMCMC` is `async` and
  awaits GPU readbacks on the WGSL path, but the CPU/WASM path has no macrotask
  yields → a long run **freezes the browser UI**.
  → **Run the whole sampler inside a Web Worker.** This is the standard SPA
  pattern, keeps the UI thread free, and gives a clean progress channel
  (`postMessage` the `onThinnedSample`/`onAsdsf` callbacks). WASM and WebGPU both
  work inside Workers.
- **Parallel replicas use Node `worker_threads`**, not Web Workers:
  `replica-worker-pool.ts:17` (`import { Worker } from 'worker_threads'`),
  `:111` (`new Worker(bootPath, { workerData })`), and `replica-worker.ts:28`
  (`parentPort`, `workerData`). The browser equivalent is
  `new Worker(new URL('./worker.js', import.meta.url), { type: 'module' })` +
  `postMessage`. The message *payloads* are already codec-serialized
  (`tkf-params-codec.ts`, `term-codec.ts` exist precisely for the worker
  boundary), so only the **transport** differs.

**Work:** (1) a `sampler.worker.ts` that hosts `runMCMC`/`runReplicaMCMC` and
streams progress; (2) a thin main-thread client (Promise + progress events);
(3) for parallel replicas, a `WorkerHost` interface with a `worker_threads`
impl (today) and a Web-Worker impl (new) — **deferrable**: ship single-chain
first (`workerThreads = 1` runs rungs in-thread).

### D. Embedded file I/O in core — **~3–4 days** (the user's "loggers" concern)

> **[STILL LIVE → execution-plan Phase 3]** The `CheckpointStore` adapter (Node `fs`
> / browser IndexedDB) is the enabler for the v3 checkpoint-edit-resume tier and pairs
> with F4.6 (task #26). The residual `leaf-annotations.ts`/`stepping-stone.ts` I/O
> sites below are small cleanups still open.

Mostly already abstracted (§0). Residual embedded I/O:

- **Checkpoint snapshots** (the real one): `mcmc-runner.ts:2560`
  (`fs.writeFileSync(path, JSON.stringify(snapshot))`), `:3213`
  (`fs.readFileSync(snapshotPath)`); `replica-mcmc.ts:410`, `:955`. Config is
  `snapshotPath`/`snapshotInterval` (`mcmc-runner.ts:1031-1032`).
  → Introduce a `CheckpointStore { save(snapshot): Promise<void>; load():
  Promise<Snapshot|null> }` interface; Node impl = `fs`; browser impl =
  IndexedDB (or `localStorage` for small, or a download/upload blob). Replace
  the 4 embedded calls with the interface; the snapshot object is already a
  plain JSON-serializable struct.
- **`leaf-annotations.ts:178`** `fs.readFileSync` inside `loadLeafAnnotationsTSV`
  — split the **parser** (pure, keep) from the **loader** (I/O, move to a
  platform adapter / accept a string).
- **`posterior/stepping-stone.ts:273`** `process.stderr.write` — route through a
  `log`/progress callback instead of stderr.

### E. Browser entry point & dependency weight — **~2–3 days**

> **[ECLIPSED (entry) → SHIPPED 0B]** The curated barrel this section calls for
> shipped as **`ts/browser.ts`** (2026-07-02) — a node-builtin-free kernel entry whose
> import closure excludes `cli/`, `experiments/`, `io/`, `replica-*`, AWS-SDK, and
> `worker_threads`; `package.json` `exports` map wires it as the browser condition.
> **`mathjs`-slim (the ~2 MB bundle lever) remains open** (a named 0B deferral,
> execution-plan 0B step 4).

- **No library entry point.** `package.json main: index.js` but no `index.ts`/
  `index.js` exists; CLI and tests import deep paths (`./mcmc-runner`,
  `./history`, …). A SPA needs a curated **`ts/web.ts` barrel** that re-exports
  the browser-safe public API and pulls in **none** of `cli/`, `experiments/`,
  or the AWS/worker_threads code. This also becomes the bundler entry.
- **`mathjs`** (`submat.ts` matrix-exponentiation) is heavy (~hundreds of KB).
  Works in-browser but bloats the bundle; consider importing only the used
  functions or replacing the handful of calls. Not a blocker — a size
  optimisation.

### F. WebGPU residuals — **~2–3 days**

- `loadShaderAsync` already `fetch()`es WGSL in the browser (`host.ts:178`), so
  the **WGSL files must be served at a base URL** (or inlined at build time).
  Decide: static-serve `webgpu/kernels/wgsl/` vs. bundle the shader strings.
- The sync `loadShader` (`host.ts:194`) throws in browser by design — confirm no
  browser path calls it (scripts only).
- `navigator.gpu` feature-detection UX: graceful fallback to WASM when WebGPU is
  absent already exists in policy (`gpu-policy.ts`); surface it in the UI.

---

## 3. Recommended target architecture

```
┌─ UI thread (SPA: React/Svelte/vanilla) ────────────────┐
│  load FASTA/Newick, pick model, render trace/tree/MSA   │
│         │  postMessage(config)        ▲ progress events │
└─────────┼────────────────────────────┼─────────────────┘
          ▼                             │
┌─ sampler.worker (Web Worker) ─────────┴─────────────────┐
│  runMCMC / runReplicaMCMC  (core, unchanged)            │
│  CheckpointStore = IndexedDB   Sink = postMessage       │
│  WasmBackend = init(web)       ShaderSource = fetch      │
│        │ navigator.gpu (in-worker)   │ WASM (in-worker)  │
└────────┼─────────────────────────────┼──────────────────┘
         ▼                             ▼
     WebGPU                         Rust→WASM (web target)
```

Principle: **core stays pure**; everything platform-specific moves behind small
adapter interfaces injected at startup:

| Concern | Interface | Node impl (today) | Browser impl (new) |
|---|---|---|---|
| Checkpoints | `CheckpointStore` | `fs` | IndexedDB / blob |
| Progress/logging | `Sink` (already ~callbacks) | `fs`/stderr in CLI | `postMessage` |
| WASM module | `WasmBackend` | `require(pkg-node)` | `await init(pkg-web)` |
| WGSL source | `ShaderSource` | `fs.readFileSync` | `fetch` (exists) |
| Parallel rungs | `WorkerHost` | `worker_threads` | Web Workers |

---

## 4. Phased plan

- **P0 — Spike (3–5 d).** Vite app; `ts/web.ts` barrel; bundle the core
  TS-only path (no WASM/GPU); run a tiny single-chain MCMC on the **main
  thread** to prove the pure-TS kernel bundles and runs in-browser. Flushes out
  the `require()` sites and any hidden Node imports.
- **P1 — Minimal SPA (≈2 wk).** Move the sampler into a Web Worker (§2-C);
  `CheckpointStore` IndexedDB impl (§2-D); WASM web target + dual loader (§2-B);
  progress UI + result download. *Deliverable: load → run (WASM CPU) → watch →
  download, single chain.* **The configuration form rides on workstream G (§8)
  — land the `OptionSpec` registry first so the form is generated, not
  hand-wired.**
- **P2 — WebGPU (≈1 wk).** Serve/bundle WGSL (§2-F); enable `navigator.gpu`
  inside the worker; fallback UX. *Deliverable: GPU acceleration when available.*
- **P3 — Parallel replicas (≈1–2 wk, deferrable).** `WorkerHost` Web-Worker
  pool replacing `worker_threads` (§2-C). *Deliverable: replica-exchange in
  browser.*

---

## 5. Effort summary

| Category | Effort | Blocks first deploy? |
|---|---|---|
| A. Build/ESM/bundler | 3–5 d | Yes |
| B. WASM web target + loader | ~1 wk | Yes (for CPU accel; pure-TS works without) |
| C. Web Worker harness (single chain) | 1–1.5 wk | Yes (UI responsiveness) |
| D. Checkpoint I/O abstraction | 3–4 d | Only if resume is in-scope for v1 |
| E. Entry point + dep hygiene | 2–3 d | Yes (entry); dep-slim optional |
| F. WebGPU residuals | 2–3 d | No (optional accel) |
| G. Options single-source (`OptionSpec` → CLI+manifest+form, §8) | 2–3 wk | Enables the config **form**; do before it |
| (P3) Parallel replicas in browser | 1–2 wk | No (single chain ships first) |

**Minimal SPA (A+C+E + pure-TS, WASM optional): ~3–4 wk. With WASM+GPU: ~5–6 wk.**
Add **G (~2–3 wk)** when the configuration form is in scope — it is largely
CLI-side refactoring with standalone value (§8.4) and is the enabler that keeps
the form from becoming a 153-control hand-wiring liability.

---

## 6. Risks / open questions

> **[STILL LIVE]** These six risks are still open and are the source for the "Risks"
> note now added to `evolplans-execution-plan.md`; #1 (WASM memory), #3 (perf ≈1.5–2×
> native), #4 (worker serialization cost) and #2 (bundle size / `mathjs`) are the ones
> to measure in the execution-plan 0B Playwright smoke + P0 micro-benchmark.


1. **WASM memory in long browser runs.** The loaders note wasm-bindgen only
   reclaims linear memory on JS GC (`smide-wasm.ts:151-157`); hot loops already
   call `free?.()`. Verify this holds under a browser's GC and `memory.grow`
   limits for large sequences/long chains.
2. **Bundle size.** `mathjs` + WASM binary + WGSL. Budget and measure; lazy-load
   the WASM/GPU paths.
3. **Performance vs. native.** Browser WASM ≈ 1.5–2× slower than native; set UX
   expectations (smaller datasets, or GPU). Worth a P0 micro-benchmark.
4. **Worker serialization cost.** Per-sample `postMessage` of large histories
   could dominate; thin the progress payload (summaries, not full histories) and
   batch.
5. **Checkpoint portability.** IndexedDB snapshots are origin-scoped; offer
   explicit file download/upload for portability (and as the resume transport).
6. **Scope of v1.** Confirm whether resume (D) and parallel replicas (P3) are in
   the first release; both are cleanly deferrable.

---

## 7. What this plan deliberately does NOT require

- No rewrite of the kernel: `mcmc.ts`, `felsenstein.ts`, `tkf.ts`, `submat.ts`,
  `history.ts`, envelopes, HMMs are already environment-agnostic.
- No change to the output/callback design (already abstracted).
- No change to the WebGPU dispatch math (host already browser-aware).
- The CLI (`cli/`) and `experiments/` stay Node-only and are simply excluded
  from the web bundle entry.

---

## 8. Options as a single source of truth (CLI + manifest + form)

> **[LARGELY ECLIPSED → SHIPPED]** §8.2's `OptionSpec` registry is BUILT:
> `ts/options-spec.ts` (`OPTION_SPECS`, one typed descriptor per option with
> `cliFlag`/`kind`/`default`/`group`/`help`) now DRIVES the CLI — `cli/evolmoves.ts`
> imports `optionSpecsFor`/`parseOptions` and registers commander from the specs
> (only ~4 residual hand `.option()` calls remain, was 153), and the manifest +
> `cli-manifest-drift.test.ts` validate against the same registry (§8.1's drift-risk
> is closed by construction). What's STILL OPEN and now tracked in the execution plan:
> the **web-form projection** (a generic `<OptionControl spec>` renderer — execution-plan
> 0C/Phase-1 v1), the per-plugin `owningPlugin`/`optionKeys` binding (execution-plan 0C
> step 2), and the shared `validateConfig` cross-option layer (§8.3, still to build).
> §8.4's "do it regardless of the web app" call was correct and is done.

**The form must not be a third hand-wired copy of the option set.** This is the
single most important design decision for the web UI, and the current code is
set up in a way that would otherwise guarantee drift.

### 8.1 Current state (the drift risk is real)

- **153 `commander` options** are declared inline in `cli/evolmoves.ts`
  (`.option('--weight-align <w>', 'desc', '5')`, …). Commander knows only:
  flag name, whether it takes a value, a description, and a *string* default.
- **Type/enum/range/clamp logic is scattered imperatively in the handler**:
  `evolmoves.ts:475-518` — `parseInt(opts.iterations, 10)`,
  `parseFloat(opts.weightAlign)`, `Math.max(2, parseInt(opts.chains,10)||2)`,
  enum via `opts.essMetric === 'logL' ? … : 'alignment'`. So the *type* of an
  option, its *valid choices*, its *numeric range*, and its *fallback* live in
  procedural code, not in any declaration.
- The **manifest** doesn't re-declare options — it stores commander's parsed
  `opts` blob verbatim (`RunManifest.options: Record<string,unknown>`,
  `evolmoves.ts:240`) and derives its valid-key set from commander
  (`validMcmcOptionKeys()`, `:304`). A **drift test**
  (`cli-manifest-drift.test.ts`) exists *only because* CLI and manifest are
  separate surfaces that can fall out of sync.

So today there is exactly **one** declaration of *which keys exist* (commander),
but **no** declaration of each option's **type, choices, range, group, or
human label** — that knowledge is split across the commander string and the
handler. A web form needs precisely that missing metadata, so building it
naively re-encodes types/enums/ranges a **third** time → the "cumulatively
multiplying probability of being wired wrong" the user warned about.

### 8.2 Target: one declarative `OptionSpec` registry; everything else is a projection

Introduce a platform-agnostic `ts/options-spec.ts` (no I/O → browser-safe, lives
in the shared core per §3). One typed descriptor per option:

```ts
interface OptionSpec {
  key: string;                       // camelCase attr ('weightAlign')
  cliFlag: string;                   // '--weight-align <w>'
  kind: 'int'|'number'|'string'|'enum'|'boolean'|'file';
  default?: unknown;                 // TYPED default (5, not '5')
  choices?: string[];                // enum options ('alignment'|'topology'|…)
  min?: number; max?: number; step?: number;   // numeric controls
  group: string;                     // 'Run'|'Replica'|'Move weights'|'Model'…
  label: string; help: string;       // human label + tooltip (≠ CLI flag)
  enabledWhen?: (cfg) => boolean;     // e.g. rungs only if replica
}
export const OPTION_SPECS: OptionSpec[] = [ … ];
```

**Derive all four surfaces from it** — each option declared once:

1. **CLI** — loop the specs to register commander options (replaces the 153
   hand `.option()` calls); commander behaviour stays identical.
2. **Typed parse/validate** — one `parseOptions(raw): RunConfig` driven by
   `kind`/`choices`/`min`/`max`, replacing the scattered `parseInt`/`parseFloat`/
   enum-ternaries at `evolmoves.ts:475-518`. The **same** function validates
   CLI input and form input → identical coercion and identical error messages.
3. **Manifest** — valid-key set *and* per-key type validation both come from the
   specs; the bespoke `validMcmcOptionKeys()` + the drift test reduce to "validate
   against `OPTION_SPECS`" (the drift class disappears by construction).
4. **Web form** — a generic `<OptionControl spec={…}>` renders the right widget
   per `kind` (number→input/slider with min/max/step, enum→select from
   `choices`, boolean→checkbox, file→upload/paste, string→text), with `label`/
   `help` from the spec. **Custom layout is preserved**: layout is a *separate*
   artifact (e.g. an ordered `{group, keys[]}[]` or a template that places
   `<OptionControl key=…>` by key) — the layout author *arranges* controls; it
   never *wires* type/default/validation. Adding an option = one spec entry →
   it appears, correctly typed and validated, in CLI, manifest, and form.

### 8.3 Caveats

- **Cross-option validity** (e.g. `--target-ess` implies `--auto`;
  `--rung-concurrency > 1` requires no prior terms) goes in a shared
  `validateConfig(cfg)` used by both CLI and form (form uses it for
  enable/disable + inline errors; `enabledWhen` covers the simple cases).
- **Commander edge features** (negatable `--no-x`, variadic, custom parsers) must
  be representable in `OptionSpec`; the set in use here is simple (value-or-
  boolean + default), so this is low-risk.
- **File/model inputs** (`-i`, `-m`, `--mixfrag`, `--tree`) become `kind:'file'`
  → upload/paste widgets in the browser. The **model JSON's own schema**
  (alphabet, subrate, …) is a deeper, separate form; schema-driving that too is a
  sensible follow-on, not v1.

### 8.4 Why do this regardless of the web app

The `OptionSpec` refactor *de-scatters* the handler's coercion, makes validation
uniform, and removes the drift-test burden — net wins for the CLI alone. It is
also the **enabler** that makes the form nearly free instead of a 153-control
liability. Build it *before* the form.

**Effort:** registry + commander generator + `parseOptions` + manifest validation
(migrating 153 options, with `cli.test.ts` + the drift test pinning unchanged CLI
behaviour) ≈ **1–1.5 wk**; generic form-control layer + layout binding ≈ **3–5 d**;
shared `validateConfig` ≈ **2–3 d**. ~**2–3 wk** total, and it *removes* per-control
form wiring that would otherwise scale with the option count.
