# EvolPlans — manifest-construction dashboard

**Status.** Draft proposal, 2026-06-11.  Cross-referenced from
`competitive-platform-roadmap.md` §F6.X.

EvolPlans is the BEAUti-equivalent for EvolMoves: a web-based dashboard
for constructing `evolmoves rerun`-compatible manifest.json files.  A
user uploads an alignment, configures model + priors + operators +
plugins via panel-based UI, hits Save, and downloads a manifest.json
runnable via `evolmoves rerun manifest.json`.

## Why this is high leverage

BEAST's success owes a lot to BEAUti.  RevBayes is more powerful but
the Rev-script learning curve gates adoption.  PhyloBayes has CLI
only.  None of the competitors has a modern web dashboard.

EvolMoves's manifest.json infrastructure is already in place (F1.3,
landed) and runnable verbatim — the only missing piece is the
configuration UI.  EvolPlans is mostly a frontend build over a thin
manifest-schema validator + plugin-introspection layer.

## Architectural strategy — manifest as canonical artifact

The user's interaction with EvolPlans produces a single artifact:
the manifest.  Nothing else.  No "session state", no "project files",
no proprietary save format.  The manifest.json IS the project file
— versionable, diff-able, runnable in CI.

This is the BEAST XML equivalent role in EvolMoves's existing
architecture; F1.6 §"Manifest as the canonical artifact" already
endorses this framing.  EvolPlans is the manifest construction tool.

```
[alignment / tree / annotations]  ──┐
                                    ├─► EvolPlans UI ──► manifest.json ──► evolmoves rerun manifest.json
[user config choices]               ──┘                                          │
                                                                                 ▼
                                                                          [run output]
```

## Tech stack (proposed)

- **Frontend:** TypeScript + React (or SolidJS, lighter; or Svelte for
  minimum bundle).  Choose based on whoever's building it; the
  architecture below is framework-agnostic.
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

```typescript
// Sketch — exact schema TBD during EvolPlans v1.
export interface PluginDescriptor {
    name: string;                          // 'gtr-substitution', 'masco-tree-prior', ...
    displayName: string;                   // shown in EvolPlans UI
    category: 'substitution' | 'tree-prior' | 'clock' | 'phylogeography' | ...
    description: string;                   // user-facing one-liner

    // Parameter UI definitions.
    parameters: {
        name: string;                      // canonical slot name
        kind: 'real' | 'positive-real' | 'integer' | 'simplex' | 'matrix' | ...
        displayName: string;
        description: string;
        defaultValue?: unknown;
        validation?: { min?, max?, sumToOne?, symmetric?, ... };
    }[];

    // What annotation kinds this plugin REQUIRES from leafAnnotations.
    requiresLeafAnnotations?: string[];

    // What operators this plugin contributes (so EvolPlans shows them
    // in the operator-weight panel).
    operators: { name: string; defaultWeight: number; }[];
}
```

EvolPlans reads descriptor metadata and assembles the manifest fields
automatically — no per-plugin EvolPlans code.  Third-party plugins
appear as soon as they expose a descriptor.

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

## Effort estimate

- **Plugin descriptor machinery:** add `descriptor?` field on
  `LogTargetTerm`; ~50 LOC of type definitions + a couple of
  representative descriptors for existing terms (GTR, Γ, I).  Easy.
- **JSON-Schema generation:** off-the-shelf libraries (e.g.
  `ts-json-schema-generator`) over the existing manifest type
  definitions; ~30 LOC of build-tool wiring.
- **Frontend skeleton:** standard React/Solid/Svelte starter; routing
  for the panel sequence.
- **Per-panel UI:** ~7 panels × ~200 LOC = ~1400 LOC of form-y UI.
  Mostly tedium, not novel work.
- **Manifest download + validation:** ~100 LOC; client-side blob URL +
  JSON Schema validation.
- **CSS / polish:** scope to taste.

**Total:** ~2000 LOC of frontend, ~80 LOC of TS-backend integration.
M-tier (≈ 4–8 PM) if done end-to-end including polish.

## Sequencing within F6

F6 currently covers Polish, GUI, validation.  EvolPlans is the headline
"GUI" deliverable; it lands AFTER:

- F1.6 manifest schema extension (so EvolPlans has the full manifest
  surface to target).
- A couple of concrete plugins shipped with descriptors (GTR, Γ, I —
  already shipped; need to add `descriptor?` field and example values).
- Enough of F3.x to have a phylogeography-flavour worked example
  (MASCO is the headline EvolPlans demo — "build a structured-
  coalescent analysis in 5 panels").

EvolPlans v1 ships with whichever plugins have descriptors.
Subsequent plugins gain EvolPlans support by adding their descriptor;
no EvolPlans rebuild needed.

## Open design questions

1. **Web app or local-only?**  Local-only (static site → user
   downloads → user runs EvolMoves locally) is simpler but loses the
   "click here to run on AWS" pitch.  Compromise: ship as a static
   site initially; add a remote-run-submission backend post-MVP.

2. **Plugin discovery for third-party terms.**  At v1, plugins are
   compiled in.  Post-v1, consider whether to support
   user-loaded-from-URL plugin descriptors so a community plugin can
   appear in EvolPlans without an EvolMoves release.

3. **Versioning.**  The manifest already records `evolmovesVersion`
   and `gitSha`.  EvolPlans should refuse to load a manifest from a
   newer EvolMoves than it was built against (forwards-compat) and
   warn on older (might miss new fields).

4. **Naming.**  EvolPlans is the working name.  Other candidates:
   EvolMaker, EvolBuilder, EvolMojo, EvolForge.  User's choice.

## Validation criteria

- Round-trip: EvolPlans-emitted manifest, run via `evolmoves rerun`,
  produces a coherent chain.
- BEAST-tutorial-parity demo: replicate the BEAST H5N1 phylogeographic
  tutorial through EvolPlans + EvolMoves, match posterior summaries
  within MC noise.
- Diff-able config: two EvolPlans sessions producing the same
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
