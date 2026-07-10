# The Dream Agentic EvolBrew

**Status:** vision / forward-looking design doc. Aspirational — sets a target and a
build order, not a committed schedule.
**Author:** drafted 2026-07-10.
**One-line pitch:** turn EvolBrew from a *form the user fills in* into a
*collaborator the user talks to* — an LLM agent that ingests messy data and intent,
composes a valid Bayesian phylogenetic analysis from the plugin registry, launches
and monitors it in the browser, reads the diagnostics, and tunes the run — closing
the specify → run → diagnose → iterate loop conversationally.

---

## 1. Why EvolBrew is unusually ready for an agent

EvolMoves already has the substrate most tools lack. An agent needs a
*machine-readable ontology of what it can do* and a *declarative way to say what to
run*; both exist.

- **A model/plugin descriptor registry** (`ts/plugin-registry.ts` `PluginDescriptor`,
  plus `ts/factor-registry.ts` and `ts/timetree/tree-prior-registry.ts`). Each
  plugin declares — in one place that already drives the CLI *and* the EvolBrew UI —
  its `category`, `description`, hyperlinked `doc`/citations, CLI flag,
  **composition logic** (`exclusiveGroup(s)`, `conflictsWith`, `impliesTimeTree`,
  `requiresGroup`, `requiresInput`, `requiredOptionKeys`, `requiresLeafAnnotations`,
  `alphabetKinds`), typed `parameters` (`semanticType`: `rate`/`probability`/
  `simplex`/…), `operators` (+ default weights), and `outputs` (the closed
  `OutputType` enum → one file format + one renderer each). Pure predicates
  (`pluginsConflict`, `exclusiveGroupsOf`, `pluginServesAlphabet`) already decide
  legality.
- **A single declarative option registry** (`ts/options-spec.ts` `OPTION_SPECS`,
  ~200 typed entries) from which the CLI, the manifest key-set, and the web form are
  all projections. It imports nothing (browser-safe).
- **A self-contained run artifact** — the `RunManifest`
  (`ts/cli/evolmoves.ts:334`, browser mirror `ts/evolbrew/manifest-builder.ts:20`).
  A run *is already* a JSON object (`options` + inline `inputData`/`modelData`), run
  unchanged via `evolmoves launch manifest.json` or the in-browser Web Worker. This
  is the BEAST-XML-equivalent, and the natural thing for an agent to emit.
- **An ingestion path** — `ts/io/beast-import.ts` converts BEAST XML → EvolMoves
  config, never silently dropping (unmapped constructs → `conversion.unsupported`
  with reasons; see `doc/beast-compatibility-matrix.md`).
- **Structured diagnostics** — `ts/diagnostics.ts` (ESS family, `rHat`/`vatsKnudson`,
  ASDSF, Geweke, `autoBurnIn`, `convergenceReport()`), the `--diagnostics-json`
  per-move observability profile (acceptance, wall, ESJD, RF-jump), and post-run
  decoders (`ts/consensus.ts:decodeMEA`, `ts/tree-consensus.ts:maxCladeCredibilityTree`).

The **one existing agentic hook** is the roadmap intent (`doc/plans/evolbrew-roadmap.md`):
*"Auto-generate an MCP server from the plugin registry — emit an MCP tool/resource
file directly from the `PluginDescriptor` registry, so the models/moves are callable
as MCP tools without hand-maintaining a separate schema."* That is the seed. This
doc builds it out.

**What's missing** (the gaps this doc targets): no structured-config *input API*
distinct from CLI flags; no MCP/tool server or `registry.json` emitter (and ~8
plugins still lack descriptors); no programmatic diagnose → propose-delta loop; no
natural-language → config mapping and no NL narration of results.

---

## 2. The agentic loop

The existing product loop is **specify → run → diagnose → iterate** (see
`doc/archive/evolbrew-dashboard.md`, `doc/archive/evolbrew-execution-plan.md`). The
agent slots into every step. The dream is that the human states a goal in plain
language and supervises; the agent does the mechanical composition, launching,
reading of diagnostics, and tuning — surfacing decisions, never hiding them.

```
   user intent (NL) + data
            │
            ▼
   ┌─────────────────────┐     introspects registry.json / MCP tools
   │  SPECIFY  (agent)   │◀──  maps intent → BuilderConfig
   │                     │     validates via pluginsConflict / validateSelection
   └─────────┬───────────┘     explains conflicts & required inputs, asks when unsure
             ▼  manifest.json
   ┌─────────────────────┐
   │   RUN   (agent)     │     launch (browser Web Worker or CLI/ledger)
   │                     │     monitors the live trace stream
   └─────────┬───────────┘
             ▼  trace + --diagnostics-json
   ┌─────────────────────┐     reads convergenceReport / ESS / ASDSF / per-move accept
   │ DIAGNOSE (agent)    │     "converged? which operator is pathological?"
   │                     │     narrates the posterior (consensus tree/alignment, R_e(t)…)
   └─────────┬───────────┘
             ▼  proposed config delta (SAFE deltas only)
   ┌─────────────────────┐     tune operator weights / adaptation / more iters
   │ ITERATE (agent)     │     checkpoint-edit-resume (v3), replayable editLog
   └─────────┬───────────┘
             └──────────────▶ back to RUN (or done → report)
```

---

## 3. Architecture — six layers

The agent is a thin reasoning layer over EvolMoves's existing surfaces. Build order
is roughly bottom-up; each layer is independently useful.

### Layer 0 — `registry.json` + an auto-generated MCP tool server

The foundation. Emit two machine-readable artifacts from the *same* descriptor
registry that drives the CLI/UI (no hand-maintained schema):

- **`registry.json`** (planned as `emit-registry`, execution-plan §0C): the full
  `PluginDescriptor` set + `OPTION_SPECS`, serialized. Prerequisite: complete the ~8
  missing descriptors (default coalescent, both clocks, trait-CTMC, +Γ, +I,
  indel-rates, calibration, monophyly) so the ontology is total.
- **An MCP server** generated from that registry, exposing the model catalogue and
  the run lifecycle as tools (see §4). Because it is generated, it never drifts from
  the CLI/UI.

**MCP is already on the roadmap — but underspecified; this is the expansion.** The
one-line roadmap hook (`doc/plans/evolbrew-roadmap.md`: "auto-generate an MCP server
from the plugin registry") states the intent; it does not say *how* the tool schema
is produced or what the tool set is. The answer is that **EvolMoves already built the
hard part** — the self-documenting option typing developed for EvolBrew *is* an MCP
tool schema in all but serialization:

- **`OPTION_SPECS` (`ts/options-spec.ts`) → typed MCP tool parameters, mechanically.**
  Each `OptionSpec` already carries `kind` (`int`/`number`/`string`/`enum`/`boolean`/
  `file` → the JSON-Schema `type`/`enum`), `choices` (→ `enum` values), `default`, a
  user-facing `help` string (→ the parameter `description`), and `manifestRole`
  (`binding`/`non-binding`/`tier-forcing` → whether the param defines the sampled
  target). That is exactly the (name, type, constraints, description) tuple an MCP
  input schema needs. No hand-authoring — the emitter is a projection, the same way
  the commander CLI and the web form already are.
- **`PluginDescriptor` (`ts/plugin-registry.ts`) → the tool *catalogue* and its
  guardrails.** `category`/`description`/`doc`/citations become tool docs the agent
  reasons over; `parameters[].semanticType` (`rate`/`probability`/`simplex`/…) gives
  each param a *statistical* type richer than JSON-Schema primitives (an agent should
  know a value is a probability, not just a number); `outputs: OutputType[]` tells the
  agent what artifacts a tool call will produce; and the composition predicates
  (`exclusiveGroups`, `conflictsWith`, `requiresGroup`, `requiresInput`,
  `pluginServesAlphabet`) become the `check_composition` tool's logic.

So the MCP schema-generation task reduces to a serializer over two registries that
already exist and are already the single source of truth — **not** a parallel schema
to hand-maintain and keep in sync. The expansion this doc adds beyond the roadmap
line: the concrete tool set (§4), the run-lifecycle tools (launch/diagnose/tune, not
just model selection), and the safety rails (§6) an agent-callable surface needs.
The two prerequisites are the same as for `registry.json`: complete the ~8 missing
descriptors, and give `OptionSpec` params their `semanticType` binding to the owning
descriptor (§0C's descriptor↔option `optionKeys` work).

### Layer 1 — a structured-config *input API* (`buildRunFromConfig`)

Today the only host-agnostic entry point is the CLI/manifest path with
stringly-typed option values. The `compatibility-by-default` plan (§3e) already
proposes `buildRunFromConfig` — a typed `BuilderConfig { activePlugins, optionValues,
inputData, … }` → validated `RunManifest`. Build it. This is the surface the agent
*writes* (an agent produces a `BuilderConfig`, not flag strings), and it is where
`validateComposition` (the full legality layer) lives.

### Layer 2 — natural language → `BuilderConfig`

The agent maps intent to a config using the registry as its grounding:

- enumerate candidate models by `category`/`alphabetKinds`/goal, read
  `description`/`doc`/citations to *choose*;
- check legality with `pluginsConflict` / `exclusiveGroupsOf` / `requiresGroup` /
  `requiresInput` / `pluginServesAlphabet`;
- determine required data (`requiresLeafAnnotations`, `--dates`, deme TSVs) and ask
  the user for what's missing;
- emit a `BuilderConfig`, validate, and **explain the choice back** (which model,
  why, what it needs, what it will output).

This must be *grounded, not free-associating*: the registry is the closed world; the
agent selects within it and refuses/flags anything outside it (mirroring the
importer's never-silently-drop discipline).

### Layer 3 — run control

Launch via the in-browser Web Worker (`web/src/.../sampler.worker.ts`, streaming
`onThinnedSample`) for interactive runs, or the CLI/ledger path for heavy runs
(`doc/archive/evolbrew-ledger-server.md` — signed, content-addressed increments;
volunteer browsers via a shared URL). The agent starts the run, watches the stream,
and can cooperatively stop (`MCMCConfig.shouldStop`).

### Layer 4 — diagnose → propose delta (the closed-loop tuner)

The highest-leverage agentic capability, and today entirely absent as an automated
reasoner. Inputs: `convergenceReport()`, ESS/ASDSF/Geweke, and the
`--diagnostics-json` per-move profile. The agent reasons: *"topology ESS is low and
ASDSF is 0.08 > 0.01 → not converged; `reattachMtm` accepts at 3% while
`branchSlide` accepts at 80% → shift weight off `reattachMtm`; extend by N
iterations."* Output: a **config delta restricted to SAFE edits**.

**Safety rail (load-bearing):** the v3 checkpoint-edit-resume story
(`doc/archive/evolbrew-dashboard.md`) already defines the *safe-delta boundary* —
operator weights and adaptation step-sizes may change mid-run; the likelihood model
and tree prior may **not** (they change the target and invalidate burn-in). The
agent's proposals are constrained to that boundary, and every edit is recorded in
the manifest `editLog` for reproducibility/replay. An agent that respects this
boundary can automate exactly the "tune as you go" feature that is EvolBrew v3's
marquee differentiator.

### Layer 5 — narrate the results

The agent turns outputs into explanation, grounded in `OutputType` semantics:
consensus tree + clade supports (`maxCladeCredibilityTree`), MEA consensus alignment
+ per-column confidence (`decodeMEA`), and the per-`OutputType` renderers from the
results-analysis page proposal (`doc/proposals/results-analysis-page.md`) — skyline
trajectory plots, site/node tracks, coupling heatmaps, scalar-posterior histograms.
Example narration: *"R_e crossed 1 around March 2020 (95% HPD …); the two clades are
strongly supported (posterior 0.98/0.95); columns 40–55 of the alignment are
low-confidence."*

---

## 4. The concrete MCP tool surface

Generated from the registry; illustrative shape:

| Tool | Purpose | Backed by |
|---|---|---|
| `list_models(category?, alphabet?, goal?)` | enumerate plugins with descriptions/citations/outputs | `allPlugins()` + descriptor fields |
| `describe_model(name)` | full descriptor: params, conflicts, required inputs, outputs | `PluginDescriptor` |
| `check_composition(activePlugins[])` | legality + reasons + required inputs/data | `validateSelection` / `pluginsConflict` |
| `build_run(BuilderConfig)` | validated `manifest.json` | `buildRunFromConfig` (Layer 1) |
| `import_beast(xml)` | BEAST XML → config + warnings + unsupported list | `beastToEvolMoves` |
| `launch(manifest)` / `stop(runId)` | start/stop; returns a stream handle | Web Worker / CLI / ledger |
| `get_diagnostics(runId)` | ESS/ASDSF/rHat/Geweke + per-move profile | `convergenceReport` / `--diagnostics-json` |
| `propose_tuning(runId)` | SAFE config delta from diagnostics | Layer 4 reasoner (agent) |
| `apply_edit(runId, delta)` | checkpoint-edit-resume within safe-delta boundary | v3 edit path + `editLog` |
| `summarize_results(runId)` | consensus tree/alignment + per-OutputType renders | `decodeMEA` / `maxCladeCredibilityTree` / renderers |

Most are thin wrappers over functions that already exist; the two net-new reasoners
are `propose_tuning` (Layer 4) and the NL front-end (Layer 2).

---

## 5. Worked scenarios

- **"Estimate R_e over time for these dated SARS-CoV-2 genomes."** Agent: detects
  nucleotide alignment + dates → proposes `--bdsky` (BDSKY R_e(t) skyline) with
  `--dates`, picks an interval count, checks composition, explains the reparam
  (R_e, δ, s), launches, watches ESS, narrates "R_e crossed 1 around …". If the
  user pastes a BEAST BDSKY XML instead, `import_beast` seeds the same config +
  surfaces the interval/prior caveats from the compatibility matrix.
- **"Align these sequences and build a tree — I'm not sure they're even
  alignable."** Agent: this is EvolMoves's home turf (joint alignment+tree). Proposes
  the default TKF92 co-sampling, warns that this is *not* a fixed-alignment BEAST run
  (the differentiator), monitors alignment-trace ESS, returns the MEA consensus
  alignment with low-confidence columns flagged.
- **"Make it converge — it's been running for hours."** Agent: reads
  `--diagnostics-json`, finds `reattachMtm` at 3% accept and low topology ESS,
  proposes a SAFE weight reallocation + extension, applies via checkpoint-resume
  (burn-in preserved), re-checks ASDSF. This is the closed loop, fully automated.
- **"I have a BEAST workflow — just do the same thing, faster."** Agent:
  `import_beast`, then (once the fast mode of `doc/proposals/beast-fast-mode.md`
  ships) proposes `--beast-mode` for the fixed-alignment/gaps-as-missing-data path.

---

## 6. Safety & correctness rails

An agent that composes novel model stacks and edits live runs must not be able to
produce a wrong or silently-degraded analysis.

1. **Grounded in the registry, closed-world.** The agent selects only from the
   descriptor catalogue; anything outside it is refused/flagged, mirroring the
   importer's never-silently-drop rule.
2. **Composition validated before launch.** `validateComposition` /
   `validateSelection` must pass; conflicts and missing inputs are explained, not
   worked around.
3. **Edits restricted to the safe-delta boundary.** Model/tree-prior changes start a
   *new* run (new target); only weights/adaptation/iteration-count change mid-run.
   Every edit is in the replayable `editLog`.
4. **Determinism & provenance.** Prefer the `wasm-f64` bit-exact tier for
   signable/re-runnable increments (ledger); the manifest is the full provenance
   record.
5. **Human-in-the-loop by default.** The agent proposes and explains; the human
   approves model choices and stopping. Autonomy (auto-tune-to-convergence) is an
   opt-in mode over the same tools, bounded by the safe-delta rail and
   `--asdsf`/`--target-ess` auto-stop that already exist (`--auto`).

---

## 7. Build order (maps onto existing plan phases)

1. **Complete the descriptor set** + `emit-registry` → `registry.json`. **SHIPPED** (was
   found already done during the S2 status audit — `allPlugins()` + `scripts/emit-registry.ts`).
2. **`buildRunFromConfig` + `validateComposition`** (compatibility-by-default §3e). **SHIPPED
   (2026-07-09)** — `validateComposition`/`assertComposition` (S2.2) + the browser-safe
   `buildRunFromConfig` (S2.3a/b, `ts/evolbrew/build-run.ts`).
3. **Auto-generate the MCP server** from the registry. **SHIPPED (2026-07-09) — Host A functionally
   complete.** `ts/agent/tools.ts` = the host-agnostic, browser-safe capability API (`listModels`/
   `describeModel`/`checkComposition`/`buildRun` + the `RunHost` interface + `launch`/`get_diagnostics`/
   `stop`/`summarize_results`; `callAgentTool` async dispatch, `AGENT_TOOLS` schemas). `ts/mcp/server.ts`
   = the stdio MCP server over `@modelcontextprotocol/sdk` (`npm run mcp`); `ts/mcp/run-host.ts` =
   the in-process `NodeRunHost` (mirrors the web worker's progress/cancel/yield/samples). 8 tools live;
   only `import_beast` deferred (needs `beastToBuilderConfig`). Ledger tools deliberately ABSENT
   (human-gate rail). Autonomous launch. Both agent hosts consume the SAME `ts/agent/tools.ts`;
   Host B (browser) will add a `WorkerRunHost` implementation of `RunHost`.
4. **NL → BuilderConfig** (Layer 2) + **results narration** (Layer 5) — the LLM
   layers consuming the descriptor `doc`/`OutputType` semantics. *NEXT (the genuinely-new reasoners).*
5. **Diagnose → propose-delta reasoner** (Layer 4) over diagnostics +
   `convergenceReport`, bounded by the safe-delta boundary.
6. **Autonomous mode** — the closed loop run unattended to a convergence target.

Steps 1–3 are **DONE** (the plumbing); steps 4–6 are the genuinely new agentic capability
(the LLM reasoners + the closed loop). Host B (in-browser pasted-key agent, §10) = a `WorkerRunHost`
+ the key UX + the client-side loop, riding on the same capability API.

---

## 8. Open questions

- **Where does the agent run?** In-browser (privacy, no upload — fits the
  no-accounts thin-cloud vision) vs. a hosted assistant. The MCP surface supports
  both; the browser-WASM kernel (CLAUDE.md "EvolBrew 0B") makes in-browser viable.
- **How much autonomy by default?** Recommendation: propose-and-explain by default;
  autonomy opt-in and rail-bounded.
- **RevBayes ingestion.** Only BEAST *import* exists; a RevBayes-script importer (or
  letting the agent read Rev scripts directly) would widen the on-ramp.
- **Trust for the tuning reasoner.** The `propose_tuning` heuristics should be
  validated against the existing mixing findings (`doc/findings/*mixing*`,
  `slidenode-mixing-*`, `replica-exchange-mixing-*`) before being trusted unattended.

---

## 9. Relationship to existing docs

- `doc/plans/evolbrew-{roadmap,dashboard,execution-plan,HANDOFF,review-mechanisms}.md`
  — the product & architecture this layers onto (esp. the roadmap's MCP hook and the
  dashboard's v3 safe-delta boundary).
- `doc/plans/compatibility-by-default.md` — `buildRunFromConfig` + `validateComposition`
  (Layers 1 & 6's safety rail).
- `doc/proposals/results-analysis-page.md` — the renderers Layer 5 narrates.
- `doc/proposals/beast-fast-mode.md` — the fast path an agent proposes for
  BEAST-style workflows.
- `ts/plugin-registry.ts`, `ts/factor-registry.ts`, `ts/timetree/tree-prior-registry.ts`,
  `ts/options-spec.ts`, `ts/evolbrew/manifest-builder.ts`, `ts/io/beast-import.ts`,
  `ts/diagnostics.ts` — the concrete surfaces the tools wrap.

---

## 10. Two agent hosts + the ledger human-gate (2026-07-09 scoping)

Resolves §8's "where does the agent run?" — the answer is **both**, over ONE host-agnostic
tool surface (§4 already says "Backed by: Web Worker / CLI / ledger"). Two deployment targets:

**Host A — MCP-over-CLI (agent on a machine with the Node CLI).** The MCP server (Layer 0)
exposes the §4 tools; `launch`/`get_diagnostics` drive the `evolmoves` Node CLI via
`buildRunFromConfig` + the `fsFileResolver`. This is the foundational-plan's committed path
(`foundational-work-plan.md` §0, decision: MCP host = Node CLI).

**Host B — in-browser agent, pasted LLM API key, everything through WASM (NEW first-class
target).** The LLM loop runs CLIENT-SIDE: the user pastes their own LLM-provider API key, the
browser runs the agent loop, and the tools drive the **in-browser WASM kernel** (Web Worker) via
the SAME `buildRunFromConfig` + a **`mapFileResolver`** over uploaded data (no `fs`, no server).
This is viable BECAUSE the run/build/validate/results stack is already shipped:

| Piece Host B needs | Status |
|---|---|
| In-browser WASM MCMC + Web Worker + live dashboard + results view | SHIPPED (EvolBrew) |
| `buildRunFromConfig` (host-agnostic run path) + `FileResolver` seam | S2.3a SHIPPED (`fs`/map resolvers); S2.3b (extract) IN FLIGHT |
| `validateComposition` (the `check_composition` tool logic) | SHIPPED (S2.2) |
| Registry → tool catalogue/schema (`OPTION_SPECS`/descriptors) | SHIPPED (the Layer-0 "emit-registry TODO" in §7/§0C is STALE — `registry.json` ships) |
| Reproducibility firewall (browser-WASM run ≡ CLI run, bit-for-bit) | SHIPPED — so a Host-B run is ledger-postable identically |
| Client-side secret UX (localStorage, reveal/erase-gated) | SHIPPED pattern — the contributor Ed25519 key-management UX is the exact template |

**So Host B's genuinely-new work is narrow:** (1) a **pasted-LLM-key UX** (localStorage, reusing
the contributor-key panel's reveal/erase-gated pattern — never networked except to the LLM
provider); (2) a **client-side agent loop** (the LLM tool-calling harness — Layers 2/4/5's
reasoners, host-independent); (3) **browser→LLM-provider calls** (the one real unknown: providers
gate browser-origin CORS — e.g. Anthropic requires the `anthropic-dangerous-direct-browser-access`
header; the key lives client-side, which is the SAME trust model as the contributor key — the
user's own key on their own machine — but must be stated plainly); (4) **binding the §4 tool
surface to browser implementations** (thin — they wrap already-shipped functions). Lazy-load the
agent panel + provider SDK so it does not inflate first paint (the standing page-load concern).

**Design consequence:** define the §4 tools ONCE as a host-agnostic *capability API* (pure
functions over `buildRunFromConfig`/`validateComposition`/the Worker-or-CLI runner/`diagnostics`/
renderers), then add TWO thin bindings — MCP-stdio (Host A) and in-browser function-call (Host B).
Do not fork the tool logic per host.

**Credit-card / paid compute — DEFERRED** (user, 2026-07-09): same wheelhouse as paid AWS
services; out of scope until the free pasted-key path is proven. Matches the thin-cloud /
no-accounts vision.

**The ledger human-gate (hard rail; extends §6).** The agent may **READ** the ledger freely —
`ledger_status(chainId)`, `leaderboard()`, `available_work(manifestId)` are informational, safe,
autonomous. But **POSTING a block is HUMAN-GATED**: the agent may PREPARE a contribution and
surface "ready to post to chain X — approve?", but the Ed25519 signing + submit happens ONLY on an
explicit human confirmation in the UI (reusing the shipped contribute flow + the confirmation-gate
UX). The agent NEVER auto-signs or auto-posts, even in autonomous-tuning mode. This is a stronger,
categorical rule than §6.5's "human approves model choices" — encode it as: **ledger-write tools
require a per-post human-confirmation token the agent cannot mint.**

### Difficulty summary
- **Host A (MCP-over-CLI):** medium — mostly the committed foundational plan (buildRunFromConfig + a registry-serializer MCP server).
- **Host B (browser agent + pasted key + WASM):** medium-high, but new-code-LIGHT — reuses the entire shipped run/build/validate/results/key-UX stack; genuinely-new = the client-side agent loop, browser LLM calls (CORS caveat), key UX, browser tool bindings.
- **Ledger human-gate:** low-medium — a policy boundary + a confirmation-token UI over the shipped contribute flow.
- **Credit-card:** deferred.
- **Biggest unknowns:** browser→LLM-provider CORS/direct-access; the Layer-2/4 reasoner quality (not architectural); bundle size (mitigated by lazy-load).
- **Net:** no re-architecting — the host-agnostic tool surface + `buildRunFromConfig` (in flight) are the linchpin, and they are exactly the foundational work already underway. Host B rides on S2.3, does not compete with it.
