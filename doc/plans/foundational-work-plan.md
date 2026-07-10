# Foundational-work plan — BEAST compatibility, BEAST fast mode, MCP registry

**Status:** planning deliverable (no production code). Sequences the shared foundational work
for three capabilities and slots them into the existing roadmap (`competitive-platform-roadmap.md`
§0bis feature-IDs). Drafted 2026-07-09.

**TL;DR of the crux (§2):** the "canonical machine-readable description of an analysis" that all
three capabilities need is **already ~80% built** — `RunManifest` + the `PluginDescriptor` registry
(`allPlugins()` / `registry.json`) + `BuilderConfig` + `buildRunManifest` + `validateSelection`.
The genuine shared work is *narrow*: (S1) retarget the BEAST importer to emit a **`BuilderConfig`**
instead of raw flag strings, (S2) promote `validateSelection` → a single **`validateComposition`**
legality gate, (S3) a **round-trip fixture corpus**. Two design docs that describe this layer as
mostly TODO — `evolbrew-agentic-interface.md` §1 and `evolbrew-execution-plan.md` §0C — are **STALE**
(see §6).

---

## 0. Decisions locked (Ian, 2026-07-09)

Four architecture decisions were taken after review; they refine §3–§5 as follows:

1. **Fast mode = a config/manifest profile, NOT a forked code path.** BEAST fast mode is a
   `BuilderConfig`/`RunManifest` profile bundling indel-off + gaps-as-missing-data + move-disable,
   run by the ordinary `evolmoves launch`. The ★ make-or-break gate stays: it must be DB-exact as a
   Felsenstein-only fixed-alignment reference. (Closes Q3; matches §3 Capability-2's recommendation.)
2. **MCP server = in-repo package; run-lifecycle host = the Node CLI.** `launch`/`get_diagnostics`
   drive the existing `evolmoves` Node CLI (reusing checkpoint/resume). Not the browser worker, not
   the ledger. (Closes Q2.)
3. **BEAST-XML coverage this phase = MINIMAL:** the two code-gap fixes (strict-clock, branch-site) +
   the `beastToBuilderConfig` retarget so common analyses round-trip. `--bdsir`/`--phydyn` auto-detect,
   calendar-date parsing, and multi-partition import are **deferred** (named, not dropped). (Closes Q1.)
4. **S2 = the FULL `EffectClass` / `buildRunFromConfig` legality layer** (`compatibility-by-default.md`),
   NOT the minimal `validateSelection` fold-in. This is the one deviation from the plan's default: S2
   grows from a quick win into a larger foundational block. **It stays FIRST in the sequence** — it is
   the gate import/CLI/builder/MCP all funnel through, so the principled version pays off across every
   track — but budget it as real foundational work, not a one-day promote. (Closes Q4.)

Plus: **the stale-doc corrections (§6) are folded into this work** — `evolbrew-agentic-interface.md`
§1/§7 and `evolbrew-execution-plan.md` §0C get their "registry/emit-registry/descriptors = TODO"
claims corrected to "shipped" when the corresponding track starts. Spec obligation: fast-mode MVP
needs **no new LaTeX** (it reuses the already-specced missing-data / Felsenstein math).

**Net effect on sequencing (§4):** S2 (full EffectClass layer) is now the largest shared item but
remains the first gate; S1 + S3 follow; then the three parallel tracks (A fast-mode kernel profile,
B BEAST I/O minimal, C MCP-over-Node-CLI). Fast mode's kernel seams remain parallelisable with S1/S2
since they touch different files.

### Status correction (2026-07-09, after building S2.1)

Grounding S2 against the CURRENT code (not the 2026-06-29 design doc) shows **`compatibility-by-default.md`
Tier (i) and most of Tier (ii) are already SHIPPED** — the design doc's "TODO" framing is stale:
- **Done:** the closed `EffectClass` enum + `Operator.effectClass?`; `TreeConstraints.fixedTopology`/
  `derivedBranchLengths`; the two verified-stale guard fixes (`TOPOLOGY_MOVES` now derives from the
  canonical Mode-1∪Mode-2 sets incl. `tkfdpTopology`; the TKF-DP fixed-alignment disable-list derives
  from `ALIGNMENT_MOVES ∪ …`); the completeness tests (`mode2-move-guards.test.ts`, 15). S2.1 additionally
  collapsed six duplicated inline fixed-alignment disable literals in `run-analysis.ts` into two guarded
  exported constants (`FIXED_ALIGNMENT_DISABLED_MOVES` / `FIXED_TOPOLOGY_DISABLED_MOVES`).
- **Wired:** `validateTermOpModeCompatibility` is called at runner startup (`mcmc-runner.ts`), closing the
  term-op Mode-2 blind spot; the **combination-matrix smoke harness exists** (`combination-matrix.test.ts`,
  Tier (ii) item 6).
- **Individual validators all present:** `validateSelection` (exclusive-group/conflict/required gate, used
  by the builder), the ownership validators, `validateBackend`/`validateGpuPolicy`/`validateTreeStateMode`/
  `validateCalibrationMandate`, etc.

**So the genuine remaining S2 work is unification + exposure, not building checks from scratch:**
- **S2.2 — SHIPPED (2026-07-09).** `validateComposition(config): CompositionResult` + the fail-loud
  `assertComposition(config)` wrapper live in `ts/evolbrew/manifest-builder.ts` (next to `validateSelection`,
  the browser-safe pure module the builder / CLI / BEAST importer / future MCP `check_composition` all
  import). It COMPOSES the config-expressible validators — exclusive-group + `conflictsWith` (the shared
  non-throwing core `validateSelection` now delegates to), `requiresGroup` (M5), `alphabetKinds` (M9),
  `requiresInput` (M10), `requiredOptionKeys` (M8) — returning coded violations (never throwing for a
  legality problem). `buildRunManifest` calls `assertComposition` as the single enforcement point. The
  runtime-only checks (term-op×mode, ownership, tree-state-mode, calibration-mandate, backend/GPU) stay at
  runner startup (they need a live ChainState/terms/host). **`checkMoveCompatibility` was DELETED** (not
  wired): zero callers, `requiredConstraints` never populated non-empty (a permanent no-op), and its
  empty-`preserves` footgun made it un-wirable — its mode axis is covered by `validateTermOpModeCompatibility`.
- **S2.3 = `buildRunFromConfig`** (Tier (iii) item 8) — the host-agnostic `BuilderConfig → run` path with an
  injected file-resolver. On the critical path for the MCP-over-Node-CLI host + the fast-mode-as-manifest
  profile.
  - **S2.3a SHIPPED (2026-07-09).** `FileResolver` seam (`ts/io/file-resolver.ts`: `fsFileResolver` /
    `mapFileResolver`) threaded through the CLI's 9 mcmc-path input reads; `fs` pulled out of
    `leaf-annotations.ts`. Behavior-identical; map-resolver equivalence test.
  - **S2.3b SHIPPED (2026-07-09).** `buildRunFromConfig(opts, fileResolver, hooks) → BuiltRunInputs`
    (`ts/evolbrew/build-run.ts`, **browser-safe** — enforced by re-export from `ts/browser.ts`'s node-free
    barrel; web build clean). Extracted the input assembly (model/alphabet load → history → validation),
    all reads resolver-injected; CLI rewired onto it, byte-identical goldens. Families/replica deferred
    (they call the pre-existing browser-safe `buildAnalysisConfig` unchanged). **`buildRunFromConfig` ∘
    `buildAnalysisConfig` = everything up to `runMCMC`, both browser-safe — so BOTH agent hosts can now
    consume it.**
  - **S2.3c (OPTIONAL, deferred) — converge the browser worker.** `web/src/sampler-inputs.ts:resolveRunInputs`
    is a parallel browser assembly returning the same `{initialHistory, params, alphabet}` core; converging it
    onto `buildRunFromConfig` (via a `mapFileResolver` over the manifest's inline `inputData`) dedups the two
    paths. NOT required to unblock the agent hosts (both can already call `buildRunFromConfig`); it touches the
    LIVE evolbrew.org run path, so it is lower-urgency cleanup with a web-app smoke-test gate.
- **The legality-gate portion of S2 (S2.1 + S2.2) AND the host-agnostic run builder (S2.3a/b) are COMPLETE.**
  The S2 foundation is done for the three tracks + both agent hosts; S2.3c is optional dedup.

Revised sequence: **S2.2 (unify) → S2.3 (`buildRunFromConfig`) → S1 (`beastToBuilderConfig`, retargets onto
S2.3) → S3 (fixtures) → tracks A/B/C**. `proposeAsync`/`requiresBackend`/full capability-driven runner
(Tier iii items 8-tail/9) stay deferred to the neural-kernel track.

---

## 1. Summary of the three capabilities

### (1) Advance BEAST compatibility — F1.1 (import) / F1.2 (export)
**What:** widen the BEAST2/BEAST1 XML → EvolMoves converter and the results-export writers so an
EvolMoves run is a drop-in for a BEAST workflow, closing gaps in `doc/beast-compatibility-matrix.md`.

**Groundwork that already exists:**
- **Import:** `ts/io/beast-xml.ts` (parser) + `ts/io/beast-import.ts` (`beastToEvolMoves`) map ~47
  BEAST constructs (25 ✓ / 14 ~ / 8 ✗) onto CLI flags, never silently dropping (unmapped →
  `conversion.unsupported`). Fixtures + `.expected` under `doc/examples/beast/` drive
  `io-beast-xml.test.ts`. `leafAnnotationsFromBeastTaxa` (`ts/leaf-annotations.ts:461`) is the
  BEAST-taxa → leaf-annotation reader for the future importer.
- **Export ("results out") is largely SHIPPED** (roadmap F1.2, all ✓): `ts/io/writers.ts` has
  `renderBeastLog` (Tracer `.log`), `renderTreeAnnotatorNexus` (`.trees`), `renderBaliPhyMAP`,
  `renderMrBayesT`/`renderMrBayesP`.

**Biggest risk/unknown:** the importer targets **flag strings** (`CliFlag[]`), not the shared
canonical config — so it neither round-trips through `buildRunManifest` nor validates through
`validateSelection`, and it can't be reused by the MCP `import_beast` tool without re-plumbing. The
two named *code* gaps in the matrix (strict-clock emits only `--time-tree`; branch-site/two-ratio
emit a warning but no `--branch-omega` flag) are small; the structural gap is the representation.

### (2) BEAST fast mode — the `doc/proposals/beast-fast-mode.md` design
**What:** a run mode with the alignment held fixed, **gaps treated as missing data**, the **indel
likelihood off**, and all realigning proposals disabled — a plain "fixed alignment + tree" Bayesian
analysis at BEAST/RevBayes-class per-iteration cost.

**Groundwork that already exists:** the proposal (READ IN FULL) shows the math is present — the
missing-data kernel path (`ts/felsenstein.ts` initialises absent nodes to log-1; IUPAC wildcards via
`buildObservationMap`/`extendedObservedAlphabet`), the clean `computeLogSub` split
(`ts/mcmc.ts` — "exactly the BEAST-equivalent core"), the factor-override machinery (`indel-pairhmm`),
and the **move-disable template**: the fixed-alignment substitution plugins (`--sample-cat`, etc.)
already zero the realigning + topology moves in `ts/run-analysis.ts:~194` off the canonical effect-class
sets (`ALIGNMENT_MOVES`, `MODE1_TOPOLOGY_MOVES`, …).

**Biggest risk/unknown:** proposal subtlety #2 — the **non-realigning topology moves** (`pruneGraft`
carried-homology, `nni`) manipulate per-branch pairwise alignments + internal `seqLen`s and assume
the indel model is *live*. With indels off + fixed leaf columns, they must not mutate leaf columns nor
feed the disabled indel factor. This needs a **detailed-balance / Felsenstein-only reference
validation** (the make-or-break test). Secondary unknown: the all-ones wildcard-expansion check for
codon/large (non-IUPAC) alphabets. Note the proposal is dated 2026-07-10 (ahead of today) and cites
line numbers that should be re-confirmed at implementation time, but its seams (`TargetConfig` at
`ts/mcmc.ts:839`, the override registry, the run-analysis disable block) are all confirmed present.

### (3) MCP registry capability — the `evolbrew-agentic-interface.md` Layer 0
**What:** expose EvolMoves/EvolBrew as MCP tools generated *from the plugin registry* (never a
hand-maintained schema), so agents/external tools can list models, check composition, build+launch a
run, read diagnostics, and summarize results.

**Groundwork that already exists (more than the docs admit):** `ts/plugin-registry.ts`
(`PluginDescriptor` with typed `parameters[].semanticType`, closed `OutputType` `outputs`, and the
composition predicates `pluginsConflict`/`exclusiveGroupsOf`/`pluginServesAlphabet`), the
`allPlugins()` aggregator (`ts/plugin-registry-index.ts:280`), `scripts/emit-registry.ts` →
`registry.json` (**shipped**; a 62 KB `web/public/registry.json` is generated), `OPTION_SPECS`
(`ts/options-spec.ts`, browser-safe), `BuilderConfig`+`buildRunManifest`+`validateSelection`
(`ts/evolbrew/manifest-builder.ts`), and structured diagnostics (`ts/diagnostics.ts`,
`convergenceReport`). The MCP schema-generation is a *serializer over registries that already are the
single source of truth*.

**Biggest risk/unknown:** **runtime + safety, not schema.** The read-only catalogue tools are thin
projections; the load-bearing decisions are (a) where the MCP server lives (separate package vs
in-repo) and what host actually executes `launch`/`get_diagnostics`/`apply_edit` (Node CLI, browser
Web Worker, or ledger), and (b) enforcing the **safe-delta boundary** (weights/adaptation/iters may
change mid-run; model/tree-prior may not) so an agent can't silently produce a degraded analysis.

---

## 2. Shared foundational work — the crux

**Evaluating the three hypotheses against the actual code:**

### (a) "Canonical machine-readable analysis = manifest + descriptors + registries" — **CONFIRMED, and already built**
The right architecture *and* mostly shipped. The canonical objects are:
- **`BuilderConfig`** (`manifest-builder.ts:54`) — the *structured input*: `activePlugins: string[]`
  (plugin `name`s) + `optionValues` (keyed by `OPTION_SPECS` key) + inline/path inputs. This is what a
  producer (importer, agent, web form) *writes*.
- **`buildRunManifest(config, plugins)`** (`manifest-builder.ts:300`) — the deterministic projection
  `BuilderConfig → RunManifest`.
- **`RunManifest`** (`manifest-builder.ts:20`, mirrors `cli/evolmoves.ts`) — the *runnable* artifact
  (`options` + inline `inputData`/`modelData`/`leafAnnotationData`), executed verbatim by
  `evolmoves launch <manifest>` or the browser Web Worker. This is the BEAST-XML-equivalent.
- **`registry.json`** (`allPlugins()` → `emit-registry.ts`) — the machine-readable ontology.

So the shared layer to build once is **not** the registry (done). It is the *narrow* work of making
all three producers/consumers funnel through `BuilderConfig`/`RunManifest`:
- **BEAST import must map INTO `BuilderConfig`** — today it emits `CliFlag[]` (a parallel path).
- **fast mode is a `BuilderConfig`/manifest profile** — a set of `optionValues` + a `beastMode`
  toggle, plus the kernel seams it needs.
- **MCP EXPOSES `registry.json` + `BuilderConfig`** — `build_run(BuilderConfig)` = `buildRunManifest`.

### (b) "`PluginDescriptor` typed `parameters`/`outputs` = the common vocabulary" — **CONFIRMED**
`parameters[].semanticType` (`rate`/`probability`/`simplex`/…) and the closed `OutputType` enum
(`site-quantity`/`trajectory`/`coupling-matrix`/…) with its `OUTPUT_TYPE_TABLE`
(type↔format↔renderer) are exactly the richer-than-JSON-Schema vocabulary the MCP tools reason over
and the export writers key off. The descriptor set is **complete** — the "~8 missing descriptors"
(default coalescent, both clocks, trait-CTMC, +Γ, +I, indel-rates, calibration, monophyly) are all
present in `compositionalDescriptors` (`plugin-registry-index.ts`), and `parameters`/`operators` are
populated across the three registries. No shared-layer work needed here beyond the S1–S3 below.

### (c) "Round-trip fixtures" — **CONFIRMED as a real shared need, partially present**
`doc/examples/beast/*.xml` + `.expected` exist for import. What's missing is a **round-trip** corpus:
BEAST XML → `BuilderConfig` → `RunManifest` → (launch) → BEAST-format export, with golden expectations
at each hop. This corpus is the correctness backbone for *all three* (import fidelity, fast-mode
semantics, MCP tool outputs).

### What the shared layer must provide (build ONCE, first)
- **S1 — `beastToBuilderConfig`:** retarget the importer so its primary output is a `BuilderConfig`
  (plugin `name`s + `optionValues`), with `CliFlag[]`/`cliString` kept as a thin projection for
  back-compat. This is the single funnel that gives import a round-trip through `buildRunManifest`
  and makes it reusable by the MCP `import_beast` tool. **Reuses:** the existing `mapTreePrior` /
  `mapSubstitutionModel` / `mapClockModel` / `mapCalibrations` decision logic — only the *sink*
  changes (append a plugin `name` + set `optionValues[key]` instead of pushing a `CliFlag`). Requires
  a flag→plugin-name lookup (derivable from descriptors' `flagKey`/`cliFlag`).
- **S2 — `validateComposition`:** promote `validateSelection` (exclusive-group + `conflictsWith`
  today) to the single legality gate that also enforces M8 `requiredOptionKeys`, M9
  `pluginServesAlphabet`, M10 `requiresInput`, and the `compatibility-by-default.md` §3b
  `EffectClass` / mode-incompatibility checks (the seam fast mode's exclusivity and the CLI's move
  guards both need). One function called by: the importer (validate its emitted config), the CLI
  entry, `buildRunManifest`, and the MCP `check_composition` tool.
- **S3 — round-trip fixture corpus + harness:** extend `doc/examples/beast/` with per-fixture
  `BuilderConfig`/`RunManifest` goldens and a fixed-alignment/fast-mode variant, driving one shared
  test that all three capabilities extend.

**Explicitly NOT shared (build per-capability):** the fast-mode kernel seams (`indelOff`,
gaps-as-missing-data remap) are likelihood/parse changes, not registry changes; the MCP transport/host
and the agentic reasoners (Layers 2/4/5) are net-new and sit *above* the shared layer.

---

## 3. Per-capability plan

### Capability 1 — BEAST compatibility (F1.1 import / F1.2 export)
Spec-first is **not** required here (I/O converters touch nothing in the LaTeX-specced kernel; the
importer's header says so explicitly). Correctness is gated by **round-trip fixtures**, not DB tests.

**Increments:**
1. **`beastToBuilderConfig`** (the S1 shared item) — importer emits `BuilderConfig`; `beastToEvolMoves`
   becomes a thin `CliFlag[]` projection over it. *Files:* `ts/io/beast-import.ts` (+ a flag→plugin
   lookup helper from `allPlugins()`). *Reuses:* all mapping logic. *Validation:* the
   `doc/examples/beast/*.expected` extended with a `BuilderConfig` golden.
2. **Close the two named code gaps** — strict-clock emits `--strict-clock` (not just `--time-tree`)
   when the XML clock is strict; branch-site/two-ratio emits `--branch-omega`/`--branch-site-omega`
   with a best-effort clade→leaf-name resolution (fall back to the current warning when unresolved).
   *Files:* `ts/io/beast-import.ts` (`mapClockModel`, `mapSubstitutionModel`). *Flips two `~` matrix
   rows toward `✓`.*
3. **`evolmoves import <xml>` subcommand** — wraps the library (writes alignment/dates/trait sidecars +
   the manifest, prints warnings/unsupported). Removes the "library-only" caveat in the examples README.
   *Files:* `ts/cli/evolmoves.ts`. *Validation:* a `cli.test.ts` end-to-end on a fixture.
4. **Widen coverage (opt-in, ranked by matrix gaps):** auto-detect `--bdsir`/`--phydyn` (currently
   ✗ auto-detect), calendar-date-string → decimal-year parsing (a matrix ✗), and a
   `conversion.unsupported` → structured report surfaced by the subcommand. *Scope decision is an open
   question (§5).*
5. **Export round-trip (F1.2 hardening):** confirm the shipped writers (`renderBeastLog`,
   `renderTreeAnnotatorNexus`) round-trip against Tracer/TreeAnnotator format expectations on a fixture;
   add any missing column (e.g. tree-prior hyperparameters) an agent/Tracer user expects. *Files:*
   `ts/io/writers.ts` + `io-writers.test.ts`.

**Reused vs net-new:** ~all mapping logic reused; net-new = the `BuilderConfig` sink, the subcommand,
the two gap fixes, calendar-date parsing.
**Deferred (named):** RevBayes-script import; multi-partition joint import beyond `--families`;
sampled-ancestor FBD (`SABirthDeathModel`), non-parametric skylines (SkyGrid/EBSP), UCED/RLC clocks —
all already recorded as matrix ✗ with fallbacks.

### Capability 2 — BEAST fast mode (proposal → implementation; new ID **F1.7**)
The proposal already phases this. Spec status: gaps-as-missing-data + indel-off is a *mode*, not a new
algorithm — **no new LaTeX section is required for MVP** (it reuses specced Felsenstein/missing-data
math); if the CLV cache (Phase 2) lands, its incremental-recompute correctness may warrant a note.

**Phase 1 — correct BEAST semantics (MVP):**
1. **`TargetConfig.indelOff`** — skip the indel block entirely (don't just zero it — avoid *building*
   the per-branch `TKF92JointPairHMM`). *Files:* `ts/mcmc.ts` (`TargetConfig:839`, indel block).
   Temperature-safe (consistent with `invT_indel`).
2. **Gaps-as-missing-data** — a mode-gated `-`/`.`/`~` → all-ambiguity-wildcard remap at ingest,
   reusing the IUPAC path (no new column builder). *Files:* input readers (FASTA/Stockholm parse),
   `ts/iupac.ts`. **Verify the all-ones expansion for codon/large alphabets** (the whole risk surface).
3. **Move-disable block** — disable `ALIGNMENT_MOVES` ∪ realigning-topology moves; **keep** the
   non-realigning topology moves (`nni`, `pruneGraft`) + branch-length + `termOperator`. *Files:*
   `ts/run-analysis.ts:~194` (copy the `--sample-cat` template, but keep BEAST tree search on),
   mirror in `ts/cli/evolmoves.ts`. Keep `sliceBranch` disabled (inherited caveat).
4. **`--beast-mode` flag** threaded into `MCMCConfig` (`ts/options-spec.ts`, `ts/priors.ts`,
   `ts/mcmc-runner.ts`). Bundles all three sub-behaviours (proposal's naming recommendation).
5. **THE validation gate (make-or-break):** a detailed-balance / Felsenstein-only reference test — the
   tree posterior under indel-off + fixed leaf columns matches an independent fixed-alignment sampler
   on a small enumerable tree. This is the correctness hinge for the kept non-realigning topology moves.
6. **Docs:** the matrix "add `--weight-align 0 …`" advice collapses to `--beast-mode`; README + CLI help.

**Phase 2 — BEAST-class speed (optional fast-follow):** incremental dirty-node CLV cache in
`felsenstein.ts` (the real BEAST-parity lever; the constant-factor wins are free in Phase 1). Separate
proposal; correctness-gated by the same reference test + a per-move CLV-reuse equivalence check.

**Reused vs net-new:** missing-data kernel path, `computeLogSub`, move effect-class sets, the
plugin move-disable template — all reused. Net-new = `indelOff` seam, the ingest remap, the disable
block, the DB reference test.
**Deferred (named):** the CLV cache (Phase 2); an independently-toggleable `--gaps-missing` (proposal
recommends bundling unless a user asks); `validateComposition` must learn `--beast-mode` is exclusive
with the statistical-alignment moves + indel-rate samplers (this is an **S2** entry — a shared-layer
touchpoint).

### Capability 3 — MCP registry (agentic Layer 0; roadmap "auto-generate MCP server", new ID **F5.7**)
Grounded in `evolbrew-agentic-interface.md` §§3–4. The registry foundation is shipped; this builds the
**serializer + server + safety rails**, not a schema.

**Increments:**
1. **`emit-mcp` (schema serializer)** — a projection over `allPlugins()` + `OPTION_SPECS` +
   `OUTPUT_TYPE_TABLE` producing MCP tool definitions (mechanical: `OptionSpec.kind`→JSON-Schema
   `type`/`enum`, `help`→`description`, `semanticType`→enriched param docs). *Files:* a new
   `scripts/emit-mcp.ts` (sibling of `emit-registry.ts`) + a snapshot test. **Reuses** the exact same
   registries. No descriptor completion needed (already done).
2. **Read-only catalogue tools** — `list_models`, `describe_model`, `check_composition` (backed by
   `allPlugins()` + the S2 `validateComposition`). Pure, host-agnostic, safe.
3. **Config tools** — `import_beast` (backed by the S1 `beastToBuilderConfig`), `build_run`
   (`buildRunManifest`). Both are thin wrappers once S1 lands.
4. **Run-lifecycle tools** — `launch`/`stop`/`get_diagnostics` over a chosen host (the §5 open
   question). Backed by `runMCMC`/`shouldStop`/`convergenceReport` + `--diagnostics-json`.
5. **Safety rails (load-bearing):** closed-world grounding (select only from the descriptor catalogue),
   `validateComposition` must pass before `launch`, and edits restricted to the **safe-delta boundary**
   (`apply_edit` may change weights/adaptation/iters only; model/tree-prior changes start a new run).
6. **Reasoners (net-new, agentic — Layers 2/4/5, deferred past MVP):** NL→`BuilderConfig`,
   diagnose→propose-delta tuner, results narration. These are the genuinely new capability; the tool
   surface (1–5) is the callable substrate they sit on.

**Reused vs net-new:** registries, `buildRunManifest`, `validateSelection`→`validateComposition`,
diagnostics — reused. Net-new = the MCP serializer, the server/transport, the run-lifecycle host
wiring, and (deferred) the reasoners.
**Validation:** a snapshot test on the emitted MCP schema (drift-catcher, like the registry snapshot);
tool-level unit tests over fixtures; the round-trip corpus (S3) exercises `import_beast`→`build_run`.
**Deferred (named):** the three reasoners (Layers 2/4/5); autonomous mode; RevBayes ingestion.

---

## 4. Sequencing (dependency-ordered; foundational-shared-layer first)

```
        ┌──────────────────────── SHARED LAYER (build first) ────────────────────────┐
  [S2] validateComposition  ──┐
  [S1] beastToBuilderConfig ──┼──▶ [S3] round-trip fixture corpus + harness
                              │
        └───────────────────────────────────────────────────────────────────────────┘
                              │
        ┌─────────────────────┼───────────────────────┬───────────────────────────────┐
        ▼                     ▼                        ▼
  CAP1 BEAST import     CAP2 fast mode           CAP3 MCP registry
  1. (uses S1)          1. indelOff seam         1. emit-mcp serializer (indep.)
  2. code-gap fixes     2. gaps→missing ingest   2. catalogue tools (uses S2)
  3. import subcommand  3. move-disable block    3. config tools (uses S1)
  4. widen coverage     4. --beast-mode flag     4. run-lifecycle (host decision)
  5. export round-trip  5. DB reference test ★   5. safety rails (uses S2 boundary)
                        6. docs                   6. reasoners (deferred)
```

**Ordered increment list:**
1. **S2 `validateComposition`** — unblocks CAP1 (validate imported config), CAP2 (fast-mode
   exclusivity), CAP3 (`check_composition`). *Smallest, highest-fan-out; do first.*
2. **S1 `beastToBuilderConfig`** — unblocks CAP1 round-trip and CAP3 `import_beast`. Depends on the
   descriptor `flagKey`→name lookup (data already present).
3. **S3 round-trip fixture corpus** — depends on S1; then serves as the correctness backbone all three
   extend.
4. **CAP2 fast-mode Phase-1** (increments 1–6) — **independent of S1/S2 for the kernel seams**
   (indelOff, ingest remap, move-disable, DB test); only its exclusivity registration touches S2. Can
   start **in parallel** with S1/S2. ★ increment 5 (the DB reference test) is the gate.
5. **CAP1 increments 2–5** (code-gap fixes, import subcommand, coverage, export round-trip) — after S1.
6. **CAP3 increment 1 (`emit-mcp`)** — **independent**, can start any time (registries shipped).
7. **CAP3 increments 2–5** (catalogue/config/lifecycle/rails) — after S1+S2; the host decision (§5)
   gates run-lifecycle.
8. **CAP3 increment 6 + CAP2 Phase-2 CLV cache + agentic reasoners** — deferred; new capability / perf.

**Parallelization:** three tracks run concurrently after the shared layer — (A) fast-mode kernel
(CAP2, mostly independent), (B) BEAST I/O (S1 → CAP1), (C) MCP (`emit-mcp` now; tools after S1/S2).
The DB reference test (CAP2 ★) and the host decision (CAP3) are the two serial bottlenecks.

---

## 5. Open questions for the user

1. **BEAST-XML coverage scope (CAP1):** stop at the two named code-gap fixes (strict-clock,
   branch-site) + the `BuilderConfig` retarget, or also invest in the currently-✗ auto-detection
   (`--bdsir`/`--phydyn`), calendar-date-string parsing, and multi-partition import? (Each is a
   discrete, matrix-tracked item.)
2. **MCP server: separate package or in-repo?** (`evolbrew-agentic-interface.md` §8 flags this.) And
   **which host executes the run-lifecycle tools** — the Node CLI, the browser Web Worker (privacy /
   no-upload), or the ledger? This gates CAP3 increments 4–5.
3. **Fast mode: distinct code path or config profile?** Recommendation from the analysis: a
   **`BuilderConfig`/manifest profile** (`--beast-mode` = a bundle of option values + the `indelOff`
   seam + the move-disable set), *not* a forked kernel. Confirm, and confirm the naming (`--beast-mode`
   umbrella vs exposing `--gaps-missing` independently).
4. **`validateComposition` scope (S2):** minimal (fold M8/M9/M10 into `validateSelection`), or the full
   `compatibility-by-default.md` §3b `EffectClass`/mode layer with `buildRunFromConfig` extraction?
   The latter is more work but is the surface CAP3's agent writes and CAP2's mode-exclusivity wants.
5. **Spec obligations:** fast-mode MVP needs **no** LaTeX (reuses specced missing-data/Felsenstein
   math) — confirm. The Phase-2 CLV cache's incremental-recompute correctness *might* warrant a note;
   defer that decision to Phase 2.
6. **Stale-doc cleanup:** `evolbrew-agentic-interface.md` §1/§7 and `evolbrew-execution-plan.md` §0C
   both assert the registry/`emit-registry`/`registry.json`/descriptors are TODO — they are **shipped**
   (§6 below). Want these corrected as part of this work (they mislead the sequencing)?

---

## 6. Stale / contradicted docs flagged (grounded in the current code)

- **`evolbrew-execution-plan.md` §0C** says "no `allPlugins()` aggregator, no `emit-registry` script,
  no `registry.json`, zero descriptors have `parameters`/`operators`, ~8 shipped plugins have no
  descriptor." **All shipped:** `allPlugins()` at `plugin-registry-index.ts:280`;
  `scripts/emit-registry.ts` + generated `web/public/registry.json` (62 KB, present); `parameters`/
  `operators` populated across the three registries; the "~8 missing" descriptors (default coalescent,
  both clocks, trait-CTMC, +Γ, +I, indel-rates, calibration, monophyly) all present in
  `compositionalDescriptors`.
- **`evolbrew-agentic-interface.md` §1 "What's missing"** repeats the same stale claim ("no MCP/tool
  server or `registry.json` emitter (and ~8 plugins still lack descriptors)"). The `registry.json`
  emitter and descriptors exist; only the **MCP** emitter and the reasoners are genuinely missing. §7
  step 1 ("Complete the descriptor set + ship `emit-registry`") is effectively **done**.
- **`compatibility-by-default.md`** `validateComposition` / `buildRunFromConfig` are **planned, not
  built** (no `export function` in `ts/`); today only `validateSelection` (exclusive-group +
  `conflictsWith`) exists — this plan's S2 promotes it.
- **`doc/examples/beast/README.md` + `beast-import.ts` header** advise the manual
  `--weight-align 0 …` incantation for fixed-alignment semantics; once CAP2 ships that collapses to
  `--beast-mode` (the proposal §8 notes this). The importer's "library function today (a future
  `evolmoves import` subcommand will wrap it)" is addressed by CAP1 increment 3.
- **`beast-fast-mode.md`** is dated 2026-07-10 and cites specific `ts/mcmc.ts` line numbers — the
  seams are confirmed present (`TargetConfig` at `:839`, override registry, run-analysis disable
  block) but exact line numbers should be re-confirmed at implementation time.
