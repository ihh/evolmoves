# EvolPlans / EvolMoves.org — parallel-agent kickoff handoff

**Purpose:** a start-here handoff for an agent (in a separate checkout / branch) picking up the
**EvolPlans** frontend workstream while the kernel-side agent continues on `main`. Prepared 2026-07-02.

---

## 0. Repo state — you're good to start

- `origin/main` is clean and green (fast suite ~1861 tests / 211 suites) at the dynfield split-merge
  landing. The **kernel is a stable contract** for you — the kernel-side agent maintains it + the
  planning docs and will not break the seams below out from under you.
- **Work on a branch** (e.g. `evolplans`), not `main`. Kernel changes and the frontend rarely touch the
  same files, but a branch keeps our two lines collision-free on push. Rebase onto `main` periodically.
- EvolPlans is **file-disjoint** from ongoing kernel work (frontend + a `registry.json` export script vs.
  `ts/cluster/…` / MCMC internals).

## 1. Read these first (authoritative, in order)

1. `doc/plans/evolplans-execution-plan.md` — the *how* + order: Phase-0 infra tracks (0A–0D) → product
   tiers v1–v4. **This is the spine.**
2. `doc/plans/evolplans-dashboard.md` — the *design* (EvolMoves.org, panels, viz, the v4 thin-cloud).
3. `doc/plans/web-readiness.md` — the **code-level blocker analysis + the adapter architecture (§3) +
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
  substitution/indel factor) — partial: they drive the CLI but lack the EvolPlans export (see 0C).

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

## 4. The stable contracts (the language-agnostic seam — keep these narrow)

Whatever the frontend is written in, route interop through these JSON artifacts, NOT kernel internals:

| Contract | Direction | Meaning |
|---|---|---|
| `registry.json` | kernel → UI | plugins + parameters + operators + `outputTypeTable`; drives every panel |
| `manifest.json` | UI → kernel | the emitted run config; `evolmoves rerun <manifest>` runs it unchanged |
| `OutputType` enum | shared | `timed-tree`/`alignment`/`site-*`/`node-*`/`trajectory`/`coupling-matrix`/`scalar-posterior` — each maps to ONE renderer |
| `onThinnedSample`/`onAsdsf` callbacks | kernel → UI (v2) | the live-progress channel (becomes `postMessage` from the Web Worker) |

**v1 (static config builder) touches only the top two — pure JSON in/out.** That's the clean part; start
there. v2 (in-browser launcher) adds the callback + Web-Worker boundary (web-readiness §2-C) — the harder
interop; do it after v1.

## 5. Frontend language — NOT decided; keep it reversible

The **architecture** is settled as **React** (the target viz ecosystem — react-msaview / JBrowse — is
React-native). The **implementation language is open**; candidates include:
- **TypeScript + JSX** (most direct — same language as the kernel, no interop boundary for shared types).
- **F# via Fable** (Feliz/Elmish → compiles to React; the human is evaluating this). Clean for v1 (pure
  JSON in/out) since the interop is language-agnostic there.
- (or another React-compiling language.)

**Design so the choice is reversible:** keep ALL kernel interop on the §4 JSON contracts. Then the
frontend language only affects the UI layer, not the kernel seam.

Friction points to weigh — **generic to any non-TS frontend, more acute the further from TS**:
- **v2 runner boundary:** importing the WASM-backed `evolmoves/browser` kernel, calling `runMCMC`, and
  marshalling `onThinnedSample` across the language↔JS boundary AND the Web Worker. Non-trivial; write
  those bindings deliberately, after v1.
- **react-msaview** is a JS React component — a non-TS frontend hand-writes interop bindings for its props.
- **type drift** at any non-JSON boundary — minimise it by not reaching past the §4 contracts.

Recommendation: build the **v1 static config-builder first** (registry.json in → form → manifest.json out
— clean for any language), which exercises the toolchain on the low-risk part and de-risks the interop
before the v2 runner. If a non-default language is chosen, record it in one line in
`evolplans-dashboard.md` so the design record stays accurate.

## 6. First-tasks checklist

- [ ] Branch `evolplans` off `main`.
- [ ] 0C: `allPlugins()` + `scripts/emit-registry.ts` → `registry.json` (+ snapshot test). **First.**
- [ ] Scaffold the Vite app (+ the chosen frontend toolchain) importing `registry.json`.
- [ ] v1: render the BEAUti-equivalent panels from descriptor metadata; emit `manifest.json`; validate
      round-trip via `evolmoves rerun`.
- [ ] Descriptor-completion backlog (parallelizable) to fill the Priors/Operators/Results panels.
- [ ] Defer v2 (in-browser launcher + Web Worker), v3 (checkpoint-edit-resume), v4 (thin-cloud) per the
      execution plan.

**Contract with the kernel-side agent:** it keeps `ts/browser.ts`, `options-spec.ts`, the registries, the
`OutputType` enum, and the manifest/rerun path stable, and updates these planning docs. If you need a
descriptor-shape change or a new kernel export, that's a coordination point — flag it.
