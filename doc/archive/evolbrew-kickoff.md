# EvolBrew / EvolMoves.org — parallel-agent kickoff handoff

> **⚠ SUPERSEDED (2026-07-04)** — one-time kickoff/handoff doc. Current state + next steps: **doc/archive/evolbrew-HANDOFF.md**; authoritative plan: **doc/archive/evolbrew-execution-plan.md**.

**Purpose:** a start-here handoff for an agent (in a separate checkout / branch) picking up the
**EvolBrew** frontend workstream while the kernel-side agent continues on `main`. Prepared 2026-07-02.

---

## 0. Repo state — you're good to start

- `origin/main` is clean and green (fast suite ~1861 tests / 211 suites) at the dynfield split-merge
  landing. The **kernel is a stable contract** for you — the kernel-side agent maintains it + the
  planning docs and will not break the seams below out from under you.
- **Work on a branch** (e.g. `evolbrew`), not `main`. Kernel changes and the frontend rarely touch the
  same files, but a branch keeps our two lines collision-free on push. Rebase onto `main` periodically.
- EvolBrew is **file-disjoint** from ongoing kernel work (frontend + a `registry.json` export script vs.
  `ts/cluster/…` / MCMC internals).

## 1. Read these first (authoritative, in order)

1. `doc/archive/evolbrew-execution-plan.md` — the *how* + order: Phase-0 infra tracks (0A–0D) → product
   tiers v1–v4. **This is the spine.**
2. `doc/archive/evolbrew-dashboard.md` — the *design* (EvolMoves.org, panels, viz, the v4 thin-cloud).
3. `doc/archive/web-readiness.md` — the **code-level blocker analysis + the adapter architecture (§3) +
   the risk register (§6)**. Note its `[ECLIPSED → …]` markers: §2-B (WASM web loader), §2-E (browser
   entry), and §8 (the `OptionSpec` registry) have SHIPPED; §2-C (Web-Worker harness) and §2-D
   (CheckpointStore adapter) are still live and folded into execution-plan Phases 2/3.

## 2. What's already shipped for you (do NOT rebuild)

- **0B — browser-WASM path (SHIPPED).** `ts/browser.ts` is a curated, node-builtin-free kernel entry
  (import this, never `cli/`/`io/`/`replica-*`/AWS-SDK). `ts/wasm/wasm-loader.ts` gives `isBrowser()` +
  `getWasmModuleSync()` + `initBrowserWasm()`; `package.json` has `build:wasm:web` (→ `rust/pkg-web`) and a
  browser/node `exports` map. The kernel degrades to pure-TS when WASM is absent, so first paint works
  pre-instantiate.
- **`ts/options-spec.ts` — the single-source-of-truth option registry (SHIPPED).** One typed `OptionSpec`
  per CLI option (`cliFlag`/`kind`/`default`/`choices`/`group`/`help`); it drives the CLI and the manifest
  today. Your config form is a **projection of this**, not a third hand-wired copy (web-readiness §8).
- **`ts/plugin-registry.ts` `PluginDescriptor` + the two exclusive-group registries** (tree-prior,
  substitution/indel factor) — partial: they drive the CLI but lack the EvolBrew export (see 0C).

## 3. Build 0C FIRST — the load-bearing prereq

The v1 config-builder renders every panel *from descriptor metadata*, so **nothing renders until
`registry.json` exists**. Per execution-plan §0C:
1. `ts/plugin-registry-index.ts` `allPlugins()` = tree-prior + factor + a new `compositionalDescriptors`
   array + the default coalescent (+ a `compositional?` flag so non-exclusive plugins render as checkboxes,
   not radios).
2. Extend `PluginDescriptor`: `specType?` (the `LogTargetTermSpec['type']` bridge to the codec), `version`,
   a registry `schemaVersion`, and an `optionKeys?`/`owningPlugin?` link binding per-plugin sub-options to
   the form.
3. `scripts/emit-registry.ts` (`npm run emit-registry`) → `registry.json`
   `{schemaVersion, evolmovesVersion, gitSha, outputTypeTable, plugins:[…]}` + a snapshot test. **This is
   the machine-readable file the frontend reads.**
4. The descriptor-completion backlog (the bulk, parallelizable per-plugin): the ~8 missing descriptors +
   fill `parameters`/`operators`/`outputs` on all. Drives the Priors/Operators/Results panels.

The kernel-side agent owns these registries; coordinate if you change `PluginDescriptor`'s shape (it's a
shared type). Adding the export script + filling descriptors is safe parallel work.

## 4. The stable kernel↔UI contracts (keep the interop surface narrow)

Route kernel interop through these artifacts, NOT kernel internals — the manifest is the reproducible run
artifact and the registry is the single source of panel metadata:

| Contract | Direction | Meaning |
|---|---|---|
| `registry.json` | kernel → UI | plugins + parameters + operators + `outputTypeTable`; drives every panel |
| `manifest.json` | UI → kernel | the emitted run config; `evolmoves launch <manifest>` runs it unchanged |
| `OutputType` enum | shared | `timed-tree`/`alignment`/`site-*`/`node-*`/`trajectory`/`coupling-matrix`/`scalar-posterior` — each maps to ONE renderer |
| `onThinnedSample`/`onAsdsf` callbacks | kernel → UI (v2) | the live-progress channel (becomes `postMessage` from the Web Worker) |

**v1 (static config builder) touches only the top two — pure JSON in/out.** That's the clean part; start
there. v2 (in-browser launcher) adds the callback + Web-Worker boundary (web-readiness §2-C) — the harder
interop; do it after v1.

## 5. Frontend stack — React + TypeScript (settled); app framework open

The stack is **React + TypeScript** (decided). The particular **React app framework / build tooling is
open** — Vite is the plan's recommendation (Rollup+esbuild, first-class WASM + `?url`/`?raw` asset
imports, React dev-server), but Next.js / Remix / TanStack Start / plain-Vite-SPA are the author's call;
pick per the app's needs (v1 is a static SPA, so a plain Vite SPA is the low-friction default).

Because the frontend and the kernel are the **same language (TypeScript)**, there is **no language
boundary**: you can import `ts/browser.ts` and its types directly, and the §4 contracts are shared TS
types, not a foreign-language bridge. Still route interop through those contracts (§4) rather than reaching
into kernel internals — the manifest is the reproducible run artifact and the registry is the single
source of panel metadata, so keeping the surface narrow is good architecture, not a language workaround.

The remaining real work is browser-runtime, not language interop:
- **v2 runner + Web Worker (web-readiness §2-C):** the sampler loop doesn't yield, so v2 must run
  `runMCMC` inside a Web Worker (or it freezes the UI); the `onThinnedSample`/`onAsdsf` callbacks become
  the `postMessage` progress channel, with per-sample payload thinning + batching. This is the harder part
  — do it after v1.
- **react-msaview** is a React/TS component — wire it directly (no interop shim); just supply its props
  from the MSA/tree outputs.

Recommendation: build the **v1 static config-builder first** (`registry.json` in → form →
`manifest.json` out), validate the round-trip via `evolmoves launch`, then take on the v2 in-browser
runner + Web Worker.

## 6. First-tasks checklist

- [x] Branch `evolbrew` off `main`.
- [x] 0C: `allPlugins()` + `scripts/emit-registry.ts` → `registry.json` (+ snapshot test). **SHIPPED** — see §6bis.
- [x] Scaffold the React + TypeScript app (Vite) importing `registry.json`. **SHIPPED** — `web/` (see §6ter).
- [x] v1: render the BEAUti-equivalent panels from descriptor metadata; emit `manifest.json`; validate
      round-trip via `evolmoves launch`. **SHIPPED** — the round-trip is a jest test (`manifest-builder.test.ts`)
      that runs a builder-emitted manifest through `evolmoves launch`; browser-smoke-verified live.
- [x] Descriptor-completion backlog (parallelizable) to fill the Priors/Operators/Results panels — **DONE**
      for all 36 plugins (parameters + operators + outputs + specType). Remaining named deferral: a full
      per-operator default-weight audit for the advanced covariation plugins (dynfield's 13 ops — the
      always-on Gibbs weights are pinned; the opt-in tempered/rate/split-merge weights are set to their
      off-by-default 0).
- [ ] Defer v2 (in-browser launcher + Web Worker), v3 (checkpoint-edit-resume), v4 (thin-cloud) per the
      execution plan.

## 6bis. 0C — what shipped (2026-07-02, on branch `evolbrew`)

The load-bearing registry export is done and green (`ts/__tests__/registry.test.ts`, 9 assertions + snapshot):

- **`ts/plugin-registry.ts`** — `PluginDescriptor` extended (all fields ADDITIVE + optional, so the
  kernel-side CLI usage is unaffected): `specType?` (the `LogTargetTermSpec['type']` codec bridge, a
  type-only import so no runtime dep), `version?`, `compositional?`, `optionKeys?`. New exports:
  `REGISTRY_SCHEMA_VERSION = 1`, `OUTPUT_TYPE_TABLE` (the closed OutputType → format/renderer/meaning map),
  and a new `'constraint'` `PluginCategory` (monophyly / calibration). **⚠ Coordination point:** this touches
  the shared `PluginDescriptor` type — the change is backward-compatible (additive optional fields), but the
  kernel-side agent should be aware.
- **`ts/plugin-registry-index.ts`** — `allPlugins()` = the 10 tree priors + the default coalescent +
  the 15 likelihood factors + 9 `compositionalDescriptors` (the freely-composable +Γ / +I / indel-rates /
  trait-CTMC / clocks / calibration / monophyly / exp-bl). Browser-safe (no `fs`, no term factories).
- **`scripts/emit-registry.ts`** (`npm run emit-registry`) → **`registry.json`** = `{schemaVersion,
  evolmovesVersion, gitSha, outputTypeTable, plugins:[…]}`. Pure projection of `allPlugins()`; only
  version/gitSha are non-reproducible (the snapshot test asserts the version-independent body).
- Descriptors filled with `parameters` (semanticType-typed), `operators` (name + default weight), `outputs`,
  and `specType` where a codec exists (tree priors bdsky/bdsir/fbd/phydyn/growth/bdmm/masco have NO codec —
  Mode-2 single-chain, reconstructed from CLI flags — so `specType` is correctly absent there).

## 6ter. v1 config-builder — what shipped (2026-07-02, on branch `evolbrew`)

The §4 contract realised: `registry.json` in → `manifest.json` out, runnable via `evolmoves launch`.

- **`ts/evolbrew/manifest-builder.ts`** — the browser-safe, kernel-DECOUPLED core: maps plugin
  selections + option values → a `RunManifest` byte-compatible with `mcmc --manifest`. Takes the plugin
  list as DATA (the frontend passes `registry.json`'s `plugins`), so its only runtime import is the pure
  `options-spec` (reuses `parseOptions` ⇒ the form coerces exactly as the CLI). Handles boolean-flag vs
  VALUE-flag plugins (`--gamma <K>` needs a value) and exclusive-group validation.
- **`ts/__tests__/manifest-builder.test.ts`** — 7 tests incl. the load-bearing acceptance test: a
  builder-emitted manifest runs unchanged through `evolmoves launch` and produces a coherent chain.
- **`web/`** — Vite + React + TS SPA. Fetches `registry.json`; renders tree-prior/factor RADIOS +
  compositional CHECKBOXES + per-plugin option sub-forms (from `optionKeys` → `OPTION_SPECS`); live
  `manifest.json` preview + download. `npm run gen-registry` projects the kernel registries into
  `web/public/registry.json` (gitignored). Builds clean (254 KB / 75 KB gzip; the `import type`
  term-codec import keeps the kernel/`fs` out of the bundle). Browser-smoke-verified: selecting BDSKY+GTR
  emits `{bdsky:true, timeTree:true, gtr:true, bdskyIntervals:5, …}`.

All tree-prior + factor + compositional descriptors now carry `optionKeys`, so every plugin's
sub-options render in its panel (the full "MASCO/BDMM structured-epidemic in 5 panels" demo). The
registry snapshot test validates every `flagKey`/`optionKey` against `OPTION_SPECS`, so a stale key
fails loudly.

**Next:** v2 (in-browser launcher + Web Worker running `runMCMC` off the UI thread, streaming
`onThinnedSample` into live panels), per execution-plan Phase 2 (0B browser-WASM path is its prereq
and is already shipped).

## 7. Design language (Ian, 2026-07-02) — keep it light + Apple-clean

The frontend's visual direction is **light, user-friendly, approachable — the clean simplicity of a
Mac app** (the *spirit* of macOS/Apple design, NOT a literal skin of it). Explicitly **NOT** dark-mode,
cyberpunk, "Matrix" / terminal-glow aesthetics. Concretely, as realised in `web/src/styles.css`:

- **Light canvas** (`#f5f5f7`), content as **white cards** with soft low shadows + generous rounded
  corners (14px) and whitespace. No hard borders or neon.
- **System typography** (`-apple-system`/SF Pro stack); tight heading letter-spacing; **uppercase,
  muted, small-caps-style panel headers** (the macOS System-Settings look).
- **One restrained accent** — Apple blue `#0071e3` — used sparingly (focus rings, the pill primary
  button). Output-type tags are a soft green pill. Near-black text `#1d1d1f`, secondary grays.
- **No cheesy/literal logo.** The DNA emoji has been removed. Ian will supply a logo he likes; until
  then the wordmark "EvolBrew" stands alone. Do NOT reintroduce a placeholder emoji/mascot.

Any new panels/renderers (v2 live dashboard, v3 results) MUST inherit this system — reuse the CSS
variables + card/panel classes, keep it calm and legible. When in doubt: fewer borders, more space,
one accent.

**Contract with the kernel-side agent:** it keeps `ts/browser.ts`, `options-spec.ts`, the registries, the
`OutputType` enum, and the manifest/rerun path stable, and updates these planning docs. If you need a
descriptor-shape change or a new kernel export, that's a coordination point — flag it.
