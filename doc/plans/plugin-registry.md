# Plugin registry (PluginDescriptor) — design + migration plan

**Status:** plan, 2026-07-01. **Goal:** make adding a plugin = *one descriptor file, zero
shared-file edits*, so the parallel substitution-axis fan-out is conflict-free — and land the
EvolPlans plugin-discovery layer as a side effect.

**Alignment:** this IS the `PluginDescriptor` sketched in `doc/plans/evolplans-dashboard.md`
(§"Plugin discovery"). The same descriptors that drive the CLI here will drive EvolPlans's
BEAUti-style UI with no per-plugin dashboard code. So the registry is not a throwaway CLI
mechanism — it's the discovery foundation. We add the CLI-integration fields now and leave the
richer UI-parameter fields optional (filled per plugin over time).

## The problem being solved

Two shared files collide when N plugins are added in parallel:
1. **`ts/options-spec.ts`** — each plugin appends CLI-flag entries to one array.
2. **`ts/cli/evolmoves.ts`** — each plugin adds a selection branch AND, for substitution
   factors, appears in *every sibling's* hard-coded `mutually exclusive with …` list
   (`opts.gtr || opts.sampleCmixture || opts.mixdom || …` repeated ~8×). Adding a factor
   means editing all eight lists — the worst conflict surface in the tree.

(LaTeX is already de-conflicted: each plugin writes its own `\input`-ed mini-file.)

## The descriptor

```ts
// ts/plugin-registry.ts
export interface PluginDescriptor {
  name: string;                 // 'bdsky-tree-prior' — stable id
  displayName: string;          // 'Birth-death skyline' (EvolPlans)
  category: PluginCategory;     // 'tree-prior' | 'substitution' | 'indel' | 'clock' | 'phylogeography'
  description: string;          // user-facing one-liner
  // --- CLI integration ---
  flagKey: string;              // the boolean opts key that selects it ('bdsky', 'sampleCat', …)
  options: OptionSpec[];        // the CLI flags this plugin contributes (the current options-spec rows)
  exclusiveGroup?: string;      // 'tree-prior' | 'substitution-factor' — at most one active per group
  impliesTimeTree?: boolean;    // tree priors that need Mode 2
  build: (opts: any) => Promise<BuiltPlugin> | BuiltPlugin;   // lazy: does the dynamic import
  // --- EvolPlans UI + export (optional; filled lazily per plugin) ---
  parameters?: ParameterDescriptor[];   // sampled scalars, with STATISTICAL types (trace/priors panel)
  outputs?: OutputType[];               // inference ARTIFACTS, with FORMAT/modality types (viz + export)
  operators?: { name: string; defaultWeight: number }[];
  requiresLeafAnnotations?: string[];
}

// A sampled parameter's statistical type (richer than the storage StateSlot kind).
interface ParameterDescriptor {
  name: string;                         // canonical slot name
  semanticType: 'real' | 'positive-real' | 'rate' | 'probability' | 'simplex' | 'matrix' | 'count';
  displayName: string; description: string; defaultValue?: unknown;
}

// The inference-artifact types — a CLOSED, curated enum.  Each maps to ONE canonical file
// format and ONE default renderer IN THE CORE (the type↔format↔renderer table); a plugin picks
// from the menu, it never names a widget or invents a type.  Declaring output TYPES (not
// visualisations) is what lets a handful of renderers cover the whole roadmap.
type OutputType =
  | 'timed-tree' | 'alignment'    // structural artifacts (core already emits)
  // the systematic {site, node} × {label, quantity} annotation grid:
  | 'site-label'         // per-site DISCRETE: CAT/MixDom class, discrete site annotation → alignment track
  | 'site-quantity'      // per-site QUANTITATIVE: Rate4Site rate, per-site ω, selection posterior → alignment track
  | 'node-label'         // per-node/branch DISCRETE: ancestral state, deme/geography, RASER shift-branch → annotated tree
  | 'node-quantity'      // per-node/branch QUANTITATIVE: per-branch rate/ω, LBI → annotated tree (Nexus [&key=…])
  // other axes:
  | 'trajectory'         // per-TIME: R_e(t), N_e(t), prevalence I(t) → skyline plot (a (time,value,hpd) TSV)
  | 'coupling-matrix'    // per-PAIR: site×site / class couplings   → heatmap  (TKF-DP, dynfield)
  | 'scalar-posterior';  // a GLOBAL sampled scalar/vector          → histogram + trace
```

**`parameters` vs `outputs` — two lists, two questions.** `parameters` drives the trace log +
priors/posteriors panel (statistical types).  `outputs` drives visualisation + export (a closed
enum of artifact/format types, e.g. BDSKY/BDSIR → `['timed-tree','trajectory']`, TKF-DP →
`['coupling-matrix','alignment','timed-tree']`, MASCO → `['timed-tree','geographic-trait']`, a
codon site-ω plugin → `['site-partition','scalar-posterior']`).  Both are OPTIONAL in v1 (the CLI
ignores them; the trace exporter + EvolPlans consume them).  The `trajectory` output is the
deliverable of the phylodynamics push (R_e(t), N_e(t), prevalence) — worth a real export contract
regardless of the dashboard.

`BuiltPlugin` is a small union: `{ kind: 'genealogyPrior', term }` for tree priors, or
`{ kind: 'pushTerms', terms, factorOverrides }` for substitution/indel factors — matching how
the CLI currently consumes them (`genealogyPrior = …` vs `pushTerm(...)` + factor registry).

## Registry mechanics

- `ts/plugin-registry.ts` exports `registerPlugin(d)` and `allPlugins()`.
- Each plugin's descriptor lives next to its term (e.g. `ts/timetree/bdsky.ts` exports
  `bdskyDescriptor`). A single `ts/plugin-registry-index.ts` imports each descriptor module and
  calls `registerPlugin` — the ONLY shared file a new plugin touches (one line), and it's an
  append that rarely conflicts; in the parallel fan-out I add these lines in the integration pass.
- `options-spec.ts` becomes `[...STATIC_OPTIONS, ...allPlugins().flatMap(p => p.options)]` — no
  per-plugin edit.
- CLI selection: `selectExclusive('tree-prior', opts)` returns the single descriptor whose
  `flagKey` is set (erroring if >1), applies `impliesTimeTree`, and calls `build`. The genealogy
  `if/else` (7 branches) and its 5 mutual-exclusion blocks collapse to this. Likewise
  `selectExclusive('substitution-factor', opts)` replaces the ~8 scattered hard-coded lists with
  one automatic check.

## Migration increments (each independently green)

1. **Define** `PluginDescriptor` + registry + `selectExclusive` + the options-spec generation
   (no behaviour change yet; STATIC_OPTIONS = the current array).
2. **Tree priors** (low-risk, uniform): give coalescent/yule/birth-death/fbd/bdsky/bdsir/masco a
   descriptor each; replace the genealogy `if/else` + exclusion blocks with `selectExclusive`.
   Move their options-spec rows into the descriptors. Full suite must stay green (the CLI
   behaviour is identical; a golden `--help` diff + the existing cli tests pin it).
3. **Substitution factors**: register gtr/cat/mixdom/gy-omega/tkfdp/dynfield/cmixture/mixfrag as
   `exclusiveGroup: 'substitution-factor'`; replace the scattered lists with the auto check.
   (Higher entanglement — do carefully, keep each plugin's build logic, only centralise the
   exclusion + options.)
4. **Fan-out ready**: a new substitution plugin = a descriptor file + a registry-index line +
   a LaTeX mini-file. Nothing else.

## Non-goals (v1)

- No dynamic/user-loaded plugins (compiled-in only; EvolPlans post-v1 concern).
- The rich EvolPlans `parameters` UI fields are optional and filled lazily; only the CLI fields
  are required now.
- Not touching the indel-factor / clock selection beyond registering them for exclusivity.

## Validation

The refactor is behaviour-preserving, so the gate is: (a) full fast suite green, (b) a golden
`mcmc --help` snapshot unchanged (flags + help text identical), (c) the existing `cli-*.test.ts`
pass, (d) each tree prior still selectable + mutually exclusive (a small `plugin-registry.test.ts`
asserting `selectExclusive` errors on two tree priors, applies impliesTimeTree, builds each).
