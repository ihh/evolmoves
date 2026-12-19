# EvolMoves plugin author guide (F5.5)

This is the one-page reference for building a plugin against the F5.5
plugin framework.  Read this first when starting a new term (F2.5b TKF-DP,
F3.4 relaxed clock, F3.6 phylogeography, F2.6 partitioned models, etc.).

The framework provides seven additive, backward-compatible extension
points (A–G) plus the foundational `LogTargetTerm` interface.  Each
extension is opt-in: a term that doesn't need it omits the corresponding
field/method and the runner does what it always did.

## Anatomy of a `LogTargetTerm`

A plugin is a value of type `LogTargetTerm` (declared in `ts/priors.ts`).
The minimum-viable term:

```typescript
const myTerm: LogTargetTerm = {
    name: 'my-term',                    // stable identifier for logs/traces
    stateSchema: [],                    // canonical slots this term owns
    requiredConstraints: {},            // tree-structure constraints
    operators: [],                      // MCMC operators this term provides
    sampleInitial: () => new Map(),     // seed extra-state at chain start
    logProb: (state) => 0,              // contribution to log-target
};
```

A no-op term that contributes 0 to the log-target.  Useful as a starting
template.  The rest of this document covers what each extension lets you
plug into.

---

## Building a target-likelihood plugin (R1–R3 — the common case)

Most new plugins — MixFrag (shipped), and the C-mixture / TKF-DP samplers — are
**target-likelihood overrides**: they replace a data-likelihood factor.  Three
conveniences make that the shortest path (see `doc/archive/extension-surface-tidy.md`).

### `factorOverrideTerm` (R1) — the no-own-state shortcut

If your plugin holds its parameters FIXED (no sampled state), don't hand-roll the
six core fields — use the helper:

```typescript
import { factorOverrideTerm } from './priors';

const myTerm = factorOverrideTerm({
    name: 'my-indel-model',
    overrides: new Map([['indel-pairhmm', async (history, params, extra) => myIndelLogL(history, params)]]),
    moveWeightOverrides: new Map([['someMove', 0]]),   // optional
});
```

Both `'indel-pairhmm'` and `'substitution-felsenstein'` are live factors (MixFrag
overrides the former; F2.5b TKF-DP the latter).  The override returns the
**untempered** factor; the framework applies the per-axis temperature outside
(note: result-level — see `mixfragIndelTarget` for the tempering convention).
`PluggableFinalTarget` (`ts/mcmc.ts`) is a higher-level convenience that *compiles
to* such a term; prefer the term path unless you want its `columnLogProb` +
`perColumnCacheable` column-cache helper.

### Slot-fold vs `boundExtra`-read (R2) — which pattern when you DO sample params

- **Retuning a BUILT-IN TKF92 param** (the substitution Q, indel λ/μ/r, Γ/I)?
  Declare a `TKF92_SLOT_SPECS` slot in `stateSchema`; `tkf92ParamsFromState` folds
  it into the params the default likelihood reads (the GTR / +Γ / +I / indel-rate
  pattern).
- **Owning your own factor** (the MixFrag pattern)?  Own a slot, declare it on
  `stateSchema`, and READ it from the bound `extra` inside your override — do NOT
  fold into `TKF92Params`.  The cleaner, model-agnostic path:

  ```typescript
  const indelOverride = async (history, params, extra) => {
      const mixture = readMixtureFromExtra(extra);   // your sampled slot
      return scoreWithMixture(history, params, mixture);
  };
  ```

### Capability facets (R3)

`LogTargetTerm` is a small required core plus opt-in capabilities.  Named facet
interfaces + type-guards (in `priors.ts`) let you and the runner work by
capability instead of probing fields — `isFactorOverriding`, `isMoveWeighting`,
`isStateful`, `isDecomposable`, `isHistoryHooking`, `isCalibrating`.  Implement
only the facets you need.

### Auxiliary-state targets — a target that OWNS a sampled auxiliary AND overrides factors

Some targets need an auxiliary latent the ordinary Felsenstein-marginal likelihood sums
out: the within-gap indel ORDERING ψ (order-sensitive indel models), the per-domain
segmentation (MixDom), or the explicit ANCESTRAL residues (summed-out / neural-seq2seq
targets).  The shared recipe — an owned slot + a resample operator + a factor override
that reads the slot + an `onHistoryProposed` reconcile — is captured by two composition
helpers you should COPY rather than re-derive:

- **`withIndelOrdering(params, opts)`** (`ts/indel-ordering.ts`) — auxiliary = the branch
  state-paths ψ.
- **`withAncestralSeqs(params, opts)`** (`ts/ancestral-target.ts`) — auxiliary = the
  internal-node residues; samples `π(H,anc) ∝ P_seq(all node seqs)·P(align|seqs)` for any
  sequence model `P_seq` (see `ts/summed-out-examples.ts` for a worked non-TKF92 pair-HMM
  consumer).

The load-bearing rules (get these wrong and you target the WRONG distribution — both were
caught by joint-DB gates):

1. **Own the factors you replace, and SUBTRACT their base in the reconcile.**  The target
   declares its factors (`substitution-felsenstein` / `indel-pairhmm`) as
   `realignDecoupledFactors`, so an alignment/topology move scores its realign against the
   DECOUPLED base (keeping `AlignSubtree` an exact M-H kernel).  In `onHistoryProposed` you
   then re-add `ℓ̃ = ℓ − base_of_owned_factors` (via `makeTKFLogLikelihoodComponents`), so
   `ℓ` REPLACES — not stacks on — the base.  Telescopes to `π ∝ exp(ℓ + Σ_{non-owned} base)`.
2. **Reconcile the auxiliary with its rjMCMC dimension-matching density.**  When a history
   move changes the auxiliary's support, carry-or-redraw it and fold `Σ reverse − Σ forward`
   draw-density into the hook's `logHR` (mirror `reconcileOrdering`; `withAncestralSeqs`
   full-redraws with `logAncestralSequencesProb` as the density).
3. **The resample operator is `kind:'mh'` (independence sampler), not `'gibbs'`,** unless the
   proposal is provably the target's exact conditional — return `logHR = logq(old) − logq(new)`
   and let the runner add the target ratio.

Topology via the multiple-try (K>1) reattach workhorse is NOT DB-validated with
`realignDecoupledFactors` set (the runner throws) — route topology through K=1 reattach /
NNI / PG / PGA, or disable native topology moves.

---

## Extension A — Named tempering-axes registry

**When to use:**  Your term contributes a factor that should be tempered on
a per-chain temperature axis distinct from `'sub'` / `'indel'`.  E.g.
F2.5b's `'coup'` (coupling-side factor) or F3.4's `'clock'` (clock-rate
prior).

**How:**

```typescript
// Read the axis temperature inside any kernel:
import { getTempAxis } from './tkf';
const T = getTempAxis(params, 'coup');
const factorContribution = untempered / T;
```

The runner populates `params.temperatures.set('coup', T_c)` per chain in
replica-exchange.  Single-chain runs leave the map empty; `getTempAxis`
falls back to `temperatureSub` / `temperatureIndel` / `temperature` /
`1`.

**Companion**: extension B for per-axis decomposed contributions to
`logProb`.

---

## Extension B — Decomposed `logProb`

**When to use:**  Your term's contribution to the prior splits across
multiple tempering axes (e.g., F2.5b's CRP-prior contribution belongs on
`'coup'`, but other parts of the same term could land on `'sub'`).

**How:**

```typescript
const myTerm: LogTargetTerm = {
    // ... other fields
    logProb: (state) => crpPriorLogProb(state) + sumDeltaCoup(state),  // total
    logProbDecomposed: (state) => new Map([
        ['coup', crpPriorLogProb(state) + sumDeltaCoup(state)],
    ]),
};
```

Both methods must agree: `sum(logProbDecomposed(state).values()) ===
logProb(state)`.  The decomposed method is OPTIONAL; runners that don't
need per-axis tempering call `logProb` and ignore the decomposition.

**Helper:** `sumTermLogProbsTempered(terms, state, tempLookup)` builds the
tempered prior contribution for runners that DO temper the prior.

---

## Extension C — Likelihood-factor override registry

**When to use:**  Your term wants to REPLACE a piece of the data likelihood.
Both factors are live: `'substitution-felsenstein'` (F2.5b TKF-DP replaces the
per-column Felsenstein sum with a cluster-aware sum; F2.6 partitioned models
override per-partition) and `'indel-pairhmm'` (MixFrag replaces the TKF92 indel
gap probability — `ts/substmodels/mixfrag.ts`).  See the "Building a
target-likelihood plugin" section above for the `factorOverrideTerm` shortcut.

**How:**

```typescript
const myTerm: LogTargetTerm = {
    // ... other fields
    likelihoodFactorOverrides: new Map([
        ['substitution-felsenstein', async (history, params, extra) => {
            // Return the UNTEMPERED substitution-side log-likelihood.
            // makeTKFLogLikelihood applies T_sub on the outside.
            return await myCustomSubstitutionLogL(history, params, extra);
        }],
    ]),
};
```

At chain start, `validateLikelihoodOverrideOwnership(terms)` enforces
single ownership per factor name.

---

## Extension D — `StringMap` and `RealMap` slot codecs

**When to use:**  Your term's sampled state is a string-keyed map (string
values for `StringMap`; numeric values for `RealMap`).  Both round-trip
losslessly via JSON.

**Reserved canonical slot:**  F3.2 owns `'tree.branchLengths'` (RealMap,
BranchKey→Real) — do NOT claim this in any term's `stateSchema`.

**How:**

```typescript
const myTerm: LogTargetTerm = {
    name: 'cluster-CRP',
    stateSchema: [
        { slotName: 'column.partition', kind: 'StringMap' },     // coordsHash → clusterId
        { slotName: 'cluster.pottsMatrix', kind: 'RealArray' },  // symmetric Potts
    ],
    // ...
    sampleInitial: (rng, partial) => new Map<string, StateSlot>([
        ['column.partition', { kind: 'StringMap', value: new Map<string, string>() }],
        ['cluster.pottsMatrix', { kind: 'RealArray', value: new Array(K).fill(0) }],
    ]),
};
```

---

## Extension E — Gibbs operator variant

**When to use:**  Your operator samples from the exact conditional
posterior; an M-H test would always accept.  E.g. F2.5b's
`cluster.reassignColumns` sweeps each new column through its CRP-Gibbs
conditional.

**How:**

```typescript
const reassignOp: Operator = {
    name: 'cluster.reassignColumns',
    constraints: { binaryTree: true },
    weight: 1.0,
    kind: 'gibbs',                       // tell the runner to skip the M-H test
    propose: (state, rng) => {
        const newExtra = gibbsSweep(state, rng);
        return { proposed: { history: state.history, extra: newExtra }, logHR: 0 };  // logHR ignored
    },
};
```

Runner accepts deterministically; counts surface as `'termOperator'`
moves with per-op breakdown in `MCMCResult.termOpAcceptanceCounts`.
NaN `logAccept` still throws as a bug signal.

---

## Extension F — Operator adaptation hook

**When to use:**  Your operator has a tunable step size and you want it
adapted toward a target acceptance rate (Atchadé-Roberts-Rosenthal: 0.234
for vector RW, 0.44 for 1D, ~0.5 for Metropolis-on-log-target).

**How:**

```typescript
class PottsSlideOp implements Operator {
    name = 'cluster.pottsSlide';
    constraints = {};
    weight = 0.5;
    private logSigma = Math.log(0.1);
    private readonly targetRate = 0.234;

    propose(state, rng) {
        const sigma = Math.exp(this.logSigma);
        // ... sample step from N(0, sigma^2) ...
    }

    adapt({ acceptanceRate, iter, isBurnIn }) {
        if (!isBurnIn) return;  // freeze adaptation post-burn-in
        const lr = 1 / Math.sqrt(iter + 1);
        this.logSigma += lr * (acceptanceRate - this.targetRate);
    }
}
```

Runner calls `adapt` every 100 iters during burn-in with rolling-window
stats; one final call right after burn-in ends; no calls during sampling
(preserves detailed balance).

---

## Extension G — Topology-validity hook

**When to use:**  Your term constrains tree topology in a way that should
short-circuit constraint-violating proposals.  E.g. F3.3 calibration
constraints, F3.5 tip-dating, monophyly constraints.

**How:**

```typescript
const monophylyTerm: LogTargetTerm = {
    // ... other fields
    isValidHistory: (history) => {
        const cladeOK = checkMonophyly(history.tree, requiredClade);
        return cladeOK
            ? true
            : { ok: false, reason: `Clade ${requiredClade} not monophyletic` };
    },
};
```

Runner calls `isValidHistory` on the proposed history after each move; if
any term rejects, the move auto-rejects.  Reason string is logged.  The
current implementation runs the check AFTER the M-H accept test (so the
LL/prior delta is still computed); a future optimisation moves the
check INSIDE each `try*` move kernel to skip LL evaluation entirely on
constraint violation.

---

## Plugin registry — `PluginDescriptor` (CLI + EvolBrew discovery)

**When to use:**  Every user-selectable plugin (a tree prior, a substitution/indel factor,
a clock) should expose a **`PluginDescriptor`** (`ts/plugin-registry.ts`) so it is discovered
without editing the CLI's selection/exclusion logic — and so the future **EvolBrew** dashboard
can render its UI with no per-plugin code.  The *same descriptor* drives both.  This is what
makes adding a plugin one file + one registry-line rather than edits scattered across
`options-spec.ts`, the CLI `if/else`, and every sibling's mutual-exclusion list.

**The schema** (`ts/plugin-registry.ts` is the source of truth):

```typescript
interface PluginDescriptor {
  name: string;                 // stable id, e.g. 'bdsky-tree-prior'
  displayName: string;          // shown in EvolBrew
  category: 'tree-prior' | 'substitution' | 'indel' | 'clock' | 'phylogeography' | 'site-rate' | 'constraint';
  description: string;          // user-facing one-liner
  // --- CLI integration (required) ---
  flagKey: string;              // the opts key that selects it ('bdsky', 'sampleCat', …).  If its
                                //   OPTION_SPECS `kind` is NOT boolean (e.g. `--branch-omega <taxa>`),
                                //   it is a VALUE-flag: the form renders its input automatically so the
                                //   user supplies the required value.
  cliFlag?: string;             // the user-facing flag ('--bdsky') — for error messages
  exclusiveGroup?: string;      // 'tree-prior' | 'substitution-factor' | 'indel-factor' — ≤1 active/group
  impliesTimeTree?: boolean;
  compositional?: boolean;      // non-exclusive → EvolBrew renders a CHECKBOX not a radio
  // --- EvolBrew UI + export (OPTIONAL; fill lazily per plugin) ---
  specType?: LogTargetTermSpecType;     // the term-codec tag it serialises to (descriptor↔codec bridge)
  version?: string;                     // per-plugin semver (defaults to '1.0.0' at emit time)
  optionKeys?: string[];                // its OPTION_SPECS sub-options for the form.  Structural settings
                                        //   (priors, grids) render in the config panel; `weight*` keys are
                                        //   the sampling TOGGLES and render in the "Parameters" panel.
  // --- structure vs sampling (a model with a fixed AND a "sample its params" variant) ---
  sampledFlagKey?: string;              // on the FIXED descriptor: the opts key that switches it to sampled
                                        //   mode (e.g. mixfrag → 'sampleMixfrag').  EvolBrew shows ONE model +
                                        //   a "sample its parameters" toggle; the manifest emits this flag
                                        //   when on, else the fixed `flagKey`.
  sampledParamsLabel?: string;          // a short label for that toggle, e.g. "the fragtype mixture (…)"
  variantOf?: string;                   // on the SAMPLED sibling: names the fixed model it folds into;
                                        //   EvolBrew hides it from the model radios (it stays for the CLI).
  priority?: number;                    // display priority (higher = nearer the top of its panel list);
                                        //   set centrally in plugin-registry-index.ts (roadmap-ish order)
  doc?: string;                         // self-documenting Markdown shown in the Selected-model panel when
                                        //   selected — what it does + a hyperlinked citation, e.g.
                                        //   `[Yang (1994)](https://…)`.  Supports [text](url) / *em* / **strong**.
  parameters?: ParameterDescriptor[];   // sampled scalars, with STATISTICAL types (trace/priors panel)
  outputs?: OutputType[];               // inference ARTIFACTS, with FORMAT types (viz + export)
  outputDocs?: Partial<Record<OutputType, string>>;  // what EACH output MEANS for THIS model, shown in
                                        //   the Selected-model panel (e.g. RASER per-site `node-label` =
                                        //   "the branches on which a site's rate shifts").  Falls back to
                                        //   the generic OUTPUT_TYPE_TABLE description when omitted.
  operators?: { name: string; defaultWeight: number }[];
  requiresInput?: string[];             // shared option inputs, e.g. ['dates']
  inputLeafAnnotations?: Record<string, string>; // alternatives, e.g. { dates: 'sampling.date' }
  requiresLeafAnnotations?: string[];   // e.g. ['phylogeography.deme']
}

// A required shared input accepts either a nonblank option value or nonblank inline
// leafAnnotationData matching inputLeafAnnotations[key]. Without that optional mapping,
// the option remains required. The run's annotation loader validates the content later;
// this metadata only declares how to satisfy composition.

interface ParameterDescriptor {         // a sampled parameter's STATISTICAL type
  name: string;                         // canonical slot name
  semanticType: 'real'|'positive-real'|'rate'|'probability'|'simplex'|'matrix'|'count';
  displayName: string; description: string; defaultValue?: unknown;
}

// The inference-ARTIFACT types — a CLOSED, curated enum.  Each maps to ONE canonical file
// format + ONE default renderer in the core; a plugin PICKS from the menu, never invents a
// type or names a widget (declaring TYPES, not visualisations, is what lets a handful of
// renderers cover everything).  The systematic {site,node} × {label,quantity} grid + specials:
type OutputType =
  | 'timed-tree' | 'alignment'          // structural artifacts (core already emits)
  | 'site-label'      // per-site DISCRETE  (CAT/MixDom class)            → alignment track
  | 'site-quantity'   // per-site QUANTITATIVE (Rate4Site rate, per-site ω) → alignment track
  | 'node-label'      // per-node/branch DISCRETE (ancestral state, deme)  → annotated tree
  | 'node-quantity'   // per-node/branch QUANTITATIVE (per-branch rate/ω)  → annotated tree
  | 'trajectory'      // per-TIME (R_e(t), N_e(t), prevalence)             → skyline plot
  | 'coupling-matrix' // per-PAIR (site×site couplings)                    → heatmap
  | 'scalar-posterior'; // a GLOBAL scalar/vector                          → histogram + trace
```

**How to register.**  There are two exclusive-group registries; add your descriptor to the
matching one (its `build`/exclusion is then automatic):
- **Tree priors** → `ts/timetree/tree-prior-registry.ts` `treePriorRegistry` — a
  `TreePriorDescriptor` (extends `PluginDescriptor`) with a lazy `build(opts, ctx)` that does
  the dynamic import + term construction, and an `impliesTimeTreeMessage`.  `selectTreePrior(opts)`
  enforces one-active + implies-`--time-tree`; the CLI calls `activeTreePrior.build(...)`.
- **Substitution / indel factors** → `ts/factor-registry.ts` `factorPluginRegistry` — a
  `FactorPluginDescriptor` with `ownsSubstitution?` / `ownsIndel?`.  `checkFactorExclusivity(opts)`
  auto-rejects two owners of the same factor (the single-owner contract), across factor groups
  (a substitution owner composes with an indel owner — do NOT hand-add a cross-factor exclusion).

**Worked example** (the codon site-ω factor plugin, `ts/factor-registry.ts`):

```typescript
{ name: 'codon-site-omega', displayName: 'Codon site-ω selection mixture',
  category: 'substitution', description: 'Per-site dN/dS (ω) mixture over GY94 matrices.',
  flagKey: 'sampleSiteOmega', cliFlag: '--sample-site-omega',
  exclusiveGroup: 'substitution-factor', ownsSubstitution: true,
  outputs: ['site-quantity', 'scalar-posterior'] },
```

That one entry gives it exclusivity against every other substitution owner, composition with
`--mixfrag`, and (once EvolBrew exists) its dashboard panel + export contract — no other edits.
Design + migration plan: `doc/plans/plugin-registry.md`.  EvolBrew consumption:
`doc/archive/evolbrew-dashboard.md`.

**Declarative descriptor seams (the "declarative field + one generic consumer" pattern).**  Prefer a
declarative `PluginDescriptor` field consumed by ONE generic call site over an `if (opts.myFlag)`
branch scattered through the CLI / runner / ingest.  Existing seams (a new plugin can just SET them):
- `requiresBinaryTree?: boolean` — the density needs a rooted-binary tree (warm-start root-normalised,
  arity-breaking moves disabled; `ts/run-analysis.ts`).
- `disablesMoves?: MoveType[]` — the runner zeroes the weight of every listed builtin move when the
  plugin is active (`ts/run-analysis.ts`).  Electric Monk (`--electric-monk`) declares the re-aligning
  + realigning-topology moves (= `ELECTRIC_MONK_DISABLED_MOVES`, effect-derived, pinned by a membership
  test) so its fixed-alignment profile keeps only tree-search + branch-length + substitution moves.
- `ingestGapsAsMissing?: boolean` — the ingest reads gaps as fully-ambiguous wildcard leaves (missing
  data) instead of absences (`ingestGapsAsMissingActive(opts)` in `ts/evolbrew/build-run.ts`).

Electric Monk (`ts/substmodels/electric-monk.ts` + the `electric-monk` `FactorPluginDescriptor`) is the
worked example combining all three declarative seams with a `factorOverrideTerm` (`indel-pairhmm` → a
constant `logIndel=0`): four composable pieces, zero forked code paths.

---

## Owner move-capabilities in the Rust engine — `OWNER_CAPS` (declare, don't hand-roll)

A plugin that OWNS the substitution factor (or both factors) almost always restricts which MCMC moves may
run: a column-keyed latent `z` forbids the re-aligning moves, a topology-keyed foreground set forbids the
topology moves, an owner that folds its own mixture forbids a composed `+Γ`/`+I` rate mixture, and an indel
owner forbids the base indel machinery.

In the Rust engine those restrictions are **PURE DATA**, not hand-rolled asserts: one
[`OwnerCaps`](../rust/src/engine/move_classes.rs) row per owner in `OWNER_CAPS`, checked by the pure
function `check_owner_caps`, with the owner selected by its string `tag` via `owner_active`. This is the
same "data + a pure function keyed by a tag" shape as `SubFactor` / `TreePriorKind` / `adapt_move_class`,
and it is required by the repo's no-stored-closures rule.

**Adding an owner = adding a row.** Each row declares:

| Field | Meaning |
|---|---|
| `tag` / `flag` / `plugin` | the dispatch key, the CLI flag, and the TS `PluginDescriptor` name |
| `allows_align: AlignSet` | per-move: `alignBranch` / `alignNode` / `alignSubtree` |
| `allows_topology: TopoSet` | per-move: `pruneGraft` / SPRA / `slideNode` / `slideNodeAlign` / `reattachMtm` / `nni` / `nniAlign` / `batchReattach` / dated |
| `needs_trivial_mix` | the owner folds its own mixture ⇒ a composed `+Γ`/`+I` would double-count |
| `owns_indel` / `owns_substitution` | which factor(s) it owns (cross-checked against the TS registry) |
| `allows_mode2` / `allows_slice_branch` | dated time-tree at all; whether sliceBranch's folded peel is valid |
| `carried_across_replica_blocks` | does the owner's LATENT STATE survive an inter-swap `--replica` block boundary? (i.e. is it in `rust/src/bin/evolmoves/replica.rs` `RungCarry` — only `indel`/`sub_mix`/`gtr`/`gy94`/`raser`/`mutsel` are) |
| `captured_in_snapshot` | is it captured in / restored from a `--checkpoint` `Snapshot`? ⚠ **The test for this CHANGED**: it used to mean *"does a `NativeRunConfig::resume_<owner>` field exist?"*, and for most owners that field is now GONE. It means: does the resident declare its slots (`SampledSlots`) and sit in `declare_checkpoint_residents!`? See **The state channel** below — ⛔ do NOT add a `resume_<owner>` field for a new plugin. |
| `msg` / `mix_msg` / `indel_msg` / `mode2_msg` | the refusal text, verbatim |

**The two carry bits are a HARD obligation, and they are deliberately TWO bits, not one.** The two carry
mechanisms cover different owner sets — ⚠ `cat` / `site_omega` / `branch_omega` / `branch_site_omega` /
`mutsel_sites` / `mixdom` / `site_nu` are resumable but NOT replica-carried, so one bit could not serve
both. ⚠ **Both mechanisms now route most state through the same generic channel** (`RungCarry` carries
`extra` exactly as the `Snapshot` does), but the BITS still differ, because `--replica` refuses an
uncarried owner for reasons of its own. `false` on either bit means the native CLI must REFUSE the corresponding
flag combination by name, which it now does automatically: `pub fn replica_uncarried_owner` /
`resume_uncarried_owner` (`move_classes.rs`) are DERIVED from these bits, so `commands/mcmc.rs` needs no
edit when you add a row. Get them wrong in the optimistic direction and the failure is silent and nasty —
an owner whose state is not carried has its `z`-map / weights / partition / overlay RE-INITIALISED from the
template at every swap interval (or on every resume) while the rng stream continues, i.e. the chain
sampled is not the chain requested. That is exactly how `--sample-raser-persite`, `--sample-tkfdp` and
`--summed-out-msa` sat admitted by both hand-maintained predicates until Batch C.

Three rules that are easy to get wrong:

1. **`false` means "refused", `true` means "this row does not constrain that weight"** — which is sometimes
   "wired + validated" and sometimes "never checked". Those are different claims; say which in the row's
   comment. The table deliberately preserves two pre-existing asymmetries (only the RASER row constrains
   `batchReattach` — its `dated` half only, since the `batchReattach` half was LIFTED by Batch B3 once the
   proposal-space seam made the obs-table crossing a type error; only `summed-out` is absent from the
   sliceBranch refusal set) rather than quietly "tidying" them, because closing either is a behaviour change
   that needs its own refusal gate.
   ⚠ And a LIFT needs a gate that cannot pass vacuously. Lifting RASER × `batchReattach` to `true` and
   asserting only `exit == 0` would have proved nothing: at `--weight-batch-reattach 1` the move is proposed
   ONCE, rejected, and native == TS byte-identically. The gate
   (`ts/__tests__/native-cli-raser-bmtr.test.ts`) forces real traffic (weight 6, 40 iters) and asserts from
   the TS acceptance table that the move was PROPOSED, ACCEPTED, and changed the topology — because the
   native binary prints nothing on success, so the counts have to come from the TS side.
2. **Pin the row against the behaviour it encodes, and pin a refusal on its MESSAGE.** `move_classes.rs`
   carries a migration test asserting each row's declared set equals the predicate it replaced, plus a
   per-weight exactness test. CLI refusal tests must assert on the stderr text, never on `status !== 0`:
   an exit code cannot say WHICH guard fired, and that circularity once let a wholly fictitious
   "codon-model slideNode defect" justify a refusal for a release. Pin the DEFAULT invocation too: a gate
   that isolates one mover per variant (zeroing `reattachMtm`, the default topology mover at weight
   4 × `C_topology` 3) does not cover the command the help text documents — that is how
   `--sample-mutsel` at default weights went ungated, and how a stale "known K=4-MTM divergence" note
   survived in two files after the divergence was gone. `native-cli-default-weights-parity.test.ts` is
   where a new owner's default-weight case belongs.
3. **The ownership booleans are NOT hand-maintained** — `owner_caps_match_plugin_registry` cross-checks
   `owns_substitution` / `owns_indel` against the embedded TS registry dump (`plugin_descriptors.json`).
   The MOVE capabilities cannot come from there yet: only `electric-monk` declares `disablesMoves` in TS
   (see the `disablesMoves` seam above); the engine-side owners hand-roll their disables in
   `ts/run-analysis.ts`, so adding `disablesMoves` to those descriptors is the next single-sourcing step.

**The matching TS side still matters.** The engine refusing a move is NOT the same as TS zeroing it. If TS
zeroes the move (the `FIXED_ALIGNMENT_DISABLED_MOVES` pattern), the CLI must zero it too — otherwise the
engine's guard turns a run TS performs happily into a hard failure. If TS does *not* zero it, the CLI must
REFUSE by name — silently zeroing would make the native tier emit a trajectory the reference cannot
produce. Decide which of the two your plugin is, and gate it.

**One substitution factor, one owner prior.** A new factor-owning plugin plugs into exactly two shared
dispatches, not into every call site: `SubOwnerRef::sub_factor` (`engine/target.rs`) selects the
`SubFactor` variant, and `owner_log_prior` selects the owner prior term. Add an arm to each; never
re-spell the dispatch at a call site. Note that the realign folds (`mixdom_realign_fold`,
`cat_realign_fold`, …) deliberately score the **decoupled base** `SubFactor::Folded` even though an owner
is resident — do not "fix" those to use the owner dispatch.

---

## The state channel — how a plugin's sampled state reaches checkpoint, resume and the ledger

⛔ **Do NOT add a `NativeRunConfig::resume_<yourplugin>` field or a `Snapshot` field.** That was the
old pattern and it is retired: it meant one Rust type, one wire field, one restore block and one
snapshot field PER PLUGIN, so adding a plugin meant editing the checkpoint FORMAT. Eight owners
have been moved off it.

Instead a plugin **declares what state it has**, and the generic channel carries it. The wire shape
is the reference's own `serializeExtra` — `{slotName: {kind, value}}`, slot names sorted — so a
checkpoint written by either tier names the same slots.

### The three touchpoints (all declarative)

**1. Implement `SampledSlots` for your resident** (`rust/src/engine/slots.rs`). Four methods:

```rust
impl crate::engine::slots::SampledSlots for Gy94Model {
    fn slot_names(&self) -> Vec<String> {           // what state do I have?
        ["codon.omega", "codon.kappa"].iter().map(|s| s.to_string()).collect()
    }
    fn sampled_slots(&self) -> SlotList {            // capture it
        vec![("codon.omega".into(), SlotValue::scalar(self.sampled.omega)),
             ("codon.kappa".into(), SlotValue::scalar(self.sampled.kappa))]
    }
    fn restore_slots(&mut self, slots: &SlotList) -> Result<(), String> {  // put it back
        self.sampled.omega = scalar(slots, "codon.omega")?;
        self.sampled.kappa = scalar(slots, "codon.kappa")?;
        Ok(())
    }
    fn trace_entries(&self) -> Vec<(String, f64)> { /* trace COLUMNS — a different vocabulary */ }
}
```

⛔ **The slot names are the REFERENCE's, not names of your choosing.** They are frozen in
`REFERENCE_SLOT_NAMES` and a cross-tier census compares them against a live extraction from `ts/`
for as long as the reference survives. A name that exists nowhere in the reference fails that
census. (Nine Rust slot names were invented before this was checked; all nine were renamed.)

⚠ **`trace_entries` is NOT `sampled_slots`.** Trace columns are a user-visible vocabulary that
flattens arrays into indexed columns (`gtr.exchangeabilities` → `gtr.exch0`, `gtr.exch1`, …) and
omits configuration. Several residents have sampler state and emit NO trace column at all.

**2. Add one line to `declare_checkpoint_residents!`** (`engine/state.rs`). This is the only edit
outside your plugin, and a census (`every_resident_with_sampler_state_is_in_the_checkpoint_
declaration`) FAILS if you forget it — a resident missing here silently RESETS on resume while
every other test stays green.

**3. Set `captured_in_snapshot: true` in your `OWNER_CAPS` row.** `resume_uncarried_owner` derives
the CLI refusal from this bit, so `commands/mcmc.rs` needs no edit either way.

### What you get for free, and what you still owe

✔ **Free:** checkpoint write, resume restore, the replica per-rung carry, and the sorted canonical
wire form the ledger's content-addressing needs.

⚠ **You still owe the POST-RESTORE if your state is DERIVED from what you restored.** The channel
is transport; it does not know that your generator must be rebuilt. A per-column owner needs
nothing (its generator is rebuilt inside its own peel), but a *generator-mutating* owner does —
GY94 rebuilds its codon matrix from (ω, κ), MutSel rebuilds `q` and `pi` from (fitness, κ). Those
rebuilds live in the post-restore block in `run.rs`. ⛔ Omit yours and the chain scores against the
PRE-resume generator with the parameters restored correctly: a silently wrong carried likelihood.

⛔ **Use `recompute_cur_ll()`, never a hand-written `engine_likelihood(...)`.** It reads BOTH the
substitution and indel factors off resident state. A literal `IndelFactor::Rates { .. }` is wrong
the moment your substitution owner composes with an indel owner (`--mixfrag`, `--electric-monk`) —
this exact mistake shipped once and is the `#86/#90D` wrong-factor class.

### What the channel does NOT yet carry

**Adaptation.** 12 of 16 checkpoint residents also have an `adapt` group, and the live adapted step
sizes are in `EngineState::guarded_log_sigma`, which no channel reaches. If your plugin's resume
state is purely sampled you are done; if it genuinely adapts (block-Gibbs K/S, as `gtr` and
`mixdom` do) keep a bespoke field for that half and say so in your `SNAPSHOT_REFUSED` row.

⚠ **Do not trade a refusal for a sampled-only resume where adaptation drifts.** A refusal is safe;
a chain that resumes with its adaptation silently reset continues and looks plausible.

### The censuses that hold you to it

| census | what it refuses |
|---|---|
| `every_impl_declares_exactly_the_slots_it_emits` | `slot_names()` disagreeing with `sampled_slots()`'s keys |
| `every_impl_restores_every_slot_it_declares` | a `restore_slots` that silently skips a slot |
| `every_checkpoint_resident_can_declare_its_state` | a checkpoint resident with no `SampledSlots` impl |
| `slot-vocabulary-parity` (jest) | a slot name that is not the reference's |
| the per-term census | a resident declaring SOME of its term's slots (CAT declared 1 of 4) |

⚠ Put your impl **above** any `#[cfg(test)]` module in the file: the scrapers read production
source only, and an impl below that cut is invisible to every census above.

## The prior fold — where your term's prior goes, and why the POSITION matters

A term's `logProb` is one addend in the runner's `sumPrior`, which is a **flat left-associative
reduce over `priorTerms` in the order the CLI registered them** (`pushTerm` in
`ts/run-analysis.ts`). f64 addition is not associative, so **the registration ORDER is part of the
specification**, not a detail: the same terms summed in a different order give a different number,
and in a chain that number is an accept threshold.

The Rust engine mirrors this with a **term registry**, `PriorTerms` (`rust/src/engine/target.rs`):
one `f64` slot per registered term, in the reference's `pushTerm` order, folded in exactly one
place — `PriorTerms::fold_to_bl()` continued by `full_prior_from_param`, which appends the
branch-length slot (a function of the history) and then the trait slot, and folds the Mode-2 block
on last.

**What you owe when you add a prior term**

1. Give it a slot in `PriorTerms`, **at the position the CLI registers it** (the struct's doc
   carries the full `pushTerm` table). If your term is a substitution OWNER it shares the
   `sub_owner` slot — the owners are mutually exclusive, so at most one is ever non-zero.
2. Fill the slot in `prior_terms_from_params`, and add a `with_<slot>` swap if a move of yours
   changes it.
3. Add a row to `ts/__tests__/prior-term-registration-order.test.ts`'s `TERM_TO_SLOT`. That test
   compares the live `pushTerm` sequence to the live Rust fold expression, **both directions**, so
   a new term with no disposition fails it by name.

⛔ **Never spell the fold yourself.** An accept arm that needs the prior at a proposed parameter
writes `prior_terms.with_gtr(<proposed>)` and re-folds; it does not re-assemble
`engine_prior(...) + owner_prior`. That is not style: before the registry existed the order was
written at 184 call sites in **eight** spellings, **five** of which disagreed — one of them omitting
two whole terms — and the disagreement was found only by instrumenting two of them against each
other (9 of 200 iterations, worst 1.776e-15).

⚠ **A term that is CONSTANT across your move still has to be in both sides of the delta.** It
cancels analytically and not in f64: a shared addend changes the fold SEED, so `(a+C) − (b+C)` is
not `a − b`. This repo calls that the **Class-E** pattern and has now been bitten by it five times.

| census | what it refuses |
|---|---|
| `the_prior_registry_folds_left_in_the_reference_registration_order` | a re-ordered fold (every observable adjacent transposition is proven to move the result) |
| `the_prior_fold_is_written_in_exactly_two_declared_places` | a NEW hand-spelled fold anywhere in the engine |
| `prior-term-registration-order` (jest) | a slot order that is not the reference's registration order; an undispositioned or stale term |

## Mode-2 tree-prior slides — don't spell one out either

The same argument the prior fold makes about ORDER, the slide drivers make about **rng draws and
float form**. A Mode-2 tree-prior scalar is sampled by one of five kernels in
`rust/src/engine/timetree/slides.rs`, and an arm of `run_move` is a six-line call into one:

```rust
38 => mode2_log_slide(
    38,
    |m: &mut Mode2State| -> &mut f64 { &mut m.bdsir_r0 },
    |m: &Mode2State| m.bdsir_slide_sigma,
    mode2, history, rng, guarded_log_sigma, prior_terms, *bl_prior_rate, &caps,
),
```

Pick the driver by the three axes the reference fixes, NOT by what looks tidiest:

| axis | values | why it is not cosmetic |
|---|---|---|
| σ | `guarded_slide_sigma` (a `ln`→`exp` round-trip keyed on the move code) vs read DIRECTLY | the round-trip moves σ by a ULP, and hence the proposal |
| index draw | always, or skipped at length 1 | an unspent `rng.random()` re-phases the whole chain |
| Jacobian | `ln x′ − ln x` vs `σz` | equal in exact arithmetic, DIFFERENT f64s |

⇒ there is **one driver per combination that actually occurs**, so a combination that does not occur
is unrepresentable rather than merely untested. ⛔ If your operator's combination is new, add a
driver and a `STATED` row — do not add a flag to an existing one, because a flag hides exactly the
axis that decides whether the chain stays in rng lockstep with the reference.

⚠ **The reference is not internally uniform here, and the port reproduces it rather than tidying
it.** `PositiveVectorSlide` (`ts/phylogeo/mascot.ts`) and `ReSlideOperator` (`ts/timetree/bdmm.ts`)
draw the element index unconditionally — `Math.floor(rng() * 1)` still consumes a draw at length 1 —
while `DeltaSlideOperator` and `SamplingProportionSlideOperator` in that same file write
`this.len === 1 ? 0 : …   // len 1 ⇒ no extra rng`. ⇒ read YOUR operator, not its neighbour.

`mode2_slide_census` (same file) holds you to it: no two arms may slide the same field, each arm
passes its own match code, both selectors must name real `Mode2State` fields with the σ one ending
in `_sigma`, and the per-driver counts are stated literals. An arm left inline must be DECLARED with
a reason AND still have the property it was declared for.

## Refusals — every one needs a disposition, and the census will tell you

If your plugin refuses a configuration — a composition guard, a missing companion flag, a
deferred-by-name narrowing — you are adding a row to a register, whether or not you write one.
`rust/src/bin/evolmoves/refusals.rs` enumerates **every refusal the native binary can emit** and
requires each to carry a disposition, because D-C (*"No capability losses"*) is discharged by proving
**no refusal is absent**, not by describing the ones somebody remembered.

**The population is derived from your source, in two idioms** — `util::die(msg)` and
`eprintln!("Error: …"); exit(1)` — so you cannot opt out by picking the other one.  Add a refusal and
`cargo test --features cli` fails naming your message and its line:

```text
1 refusal(s) in the native binary have NO disposition — which is how a capability loss enters
without anybody deciding to accept one (D-C).  Add a row to `register::ROWS`:
  [commands/score_msa.rs Error: …]  at commands/score_msa.rs:15
```

**What to write.** Pick the class that is TRUE, not the one that is cheapest:

* **Five classes dispose of themselves** and need no prose — `precondition` (a flag needs its
  companion data; an input must exist), `argument-validation` (a bad VALUE), `error-propagation` (you
  are wrapping an IO/parse error), `native-only-tooling` (your subcommand has no reference
  counterpart — ⚠ CHECKED against `NATIVE_ONLY_SUBCOMMANDS`, so you cannot claim it), and
  `internal-invariant`.
* **Four owe a `why` and a `w6b`** — `port`, `mirrored-refusal`, `composition-guard`,
  `dropped-because` — because the class does not say which way the capability went.

⛔ **If your refusal is a `port` or a `mirrored-refusal`, MEASURE it.**  Run the same command on the
reference and record the exit code and the message in the `why`.  ✔ Both of the two `port` rows I10 ADDED (the register
carries 41 in all) were classified that way, and both turned out to be real gaps (the reference RUNS codon `init` and codon
`calibrate-weights`); a row classified from the refusal's own wording would have got one of them
wrong, because *a refusal that talks ABOUT the other tier is not one the other tier SHARES*.

⛔ **`dropped-because` is CLOSED without an owner exception**, and `permanent-narrowing` is not a
class at all — it is a variant that does not exist on the enum, so proposing one is a visible edit to
a type in a reviewed diff rather than a row slipped into a data file.

⚠ **Rewording an existing refusal turns the census red, on purpose.**  The key is `file + message`,
so a reworded refusal is one whose disposition somebody should re-read; the fix is a one-line row edit
recording that they did.  Keying on line numbers instead would be red on every unrelated edit, and a
register that is red constantly gets regenerated without being read.

## Putting it all together — a worked example

A minimal coupling-prior term that exercises four extensions:

```typescript
import { LogTargetTerm, Operator } from './priors';
import { getTempAxis } from './tkf';

const couplingTerm: LogTargetTerm = {
    name: 'coupling-prior',
    stateSchema: [
        { slotName: 'coupling.strength', kind: 'RealArray' },  // length-1 scalar
    ],
    requiredConstraints: {},
    operators: [{
        name: 'coupling.strengthSlide',
        constraints: {},
        weight: 0.2,
        kind: 'mh',
        propose: (state, rng) => { /* MH slide on log strength */ },
        adapt: ({ acceptanceRate, isBurnIn }) => { /* ARR adaptation */ },
    }],

    // Extension D: declare RealArray slot (existing codec; no codec work)
    sampleInitial: (rng) => new Map([
        ['coupling.strength', { kind: 'RealArray', value: [1.0] }],
    ]),

    // Extension B: this term's contribution lives on the 'coup' axis only
    logProb: (state) => {
        const k = (state.extra.get('coupling.strength')!.value as number[])[0];
        return logPriorOnStrength(k);
    },
    logProbDecomposed: (state) => new Map([
        ['coup', this.logProb(state)],
    ]),

    // (Extensions A, F, G not used by this minimal example.)
};
```

---

## Cross-references

- `ts/priors.ts` — every extension's interface declarations.
- `ts/mcmc.ts` — `makeTKFLogLikelihood(params, factorOverrides?)` for extension C.
- `ts/mcmc-runner.ts` — operator dispatch (E), adaptation loop (F), validity hook (G).
- `ts/tkf.ts` — `getTempAxis`, `getTempSub`, `getTempIndel` for extension A.
- `doc/plans/roadmap.md` §F5.5 — strategic motivation.
- `doc/archive/f25b-dp-column-clustering.md` §5.5 — the requirements that motivated extensions A–E.
- `doc/migration-playbook.md` — pattern for "this state should live in extra" migrations.
- LaTeX `\secref{tkfdp}` — first concrete plugin's spec (F2.5b TKF-DP).
- **Worked exemplar — a "resample any target" substitution sampler:** the
  site-class mixture data-informed block-Gibbs sampler
  (`ts/substmodels/cmixture.ts`, LaTeX `\secref{subparamgibbsmix}`,
  `--sample-cmixture`) is the reference for the **slot-fold + block-Gibbs**
  pattern (vs MixFrag's `boundExtra`-read override): it owns canonical slots,
  folds them into `params.sub`, and resamples them from data-informed
  conditionals built off the Holmes–Rubin E-step.  Its surface audit
  (`doc/findings/hr-facility-surface-audit-2026-06-24.md`) records which
  extensions a full substitution-parameter sampler needed (none new), and two
  reusable gotchas: use `getRepresentativeDense()` as the single-class mapping
  carrier when rebuilding per-class blocks from a mixture base, and use a
  **label-invariant** statistic for any mixture-parameter detailed-balance test.
- **Worked exemplar — the SHORTEST "own a factor + resample a scalar" plugin:**
  the Goldman–Yang (1994) codon Ka/Ks sampler (`ts/substmodels/goldman-yang.ts`;
  tests `goldman-yang.test.ts` + `_stat_goldman_yang_omega_db.test.ts`).  It is the
  minimal end-to-end template for "I have a substitution model with a free parameter,
  make the sampler estimate its posterior": it OWNS the `codon.omega` (+ optional
  `codon.kappa`) `RealArray` slots, overrides `'substitution-felsenstein'` by rebuilding
  a 61-codon reversible `Q` from ω/κ and scoring the shared `computeLogSub` (mcmc.ts —
  the SAME per-column Felsenstein sum the base target uses, so no divergent
  re-implementation), and resamples ω/κ with a **multiplicative (log-space) RW
  Metropolis slide** that returns ONLY the proposal Hastings ratio `log(x'/x)` (the
  runner adds `Δloglik + Δlogprior`, extension F adapts σ).  This is pattern (2) from
  `ts/tkf.ts` — own your factor via a `boundExtra`-read override — not the closed
  built-in slot-fold, because a codon `Q` is not a TKF92 parameter shape.  Reusable
  gotchas: (a) a codon/large-alphabet history needs its internal nodes marked
  present-but-unobserved (the `'***'` placeholder rows) or the Felsenstein pruning has
  nothing to propagate and `computeLogSub` collapses to the equilibrium-only Σ log π;
  (b) a scalar-parameter detailed-balance gate is cheap and tight when you precompute
  the smooth 1-D target on a fine grid ONCE and drive many MCMC steps against a linear
  interpolant (the likelihood dominates cost; the DB risk is in the move, not the grid).
- **Worked exemplar — a Dirichlet-process per-column-latent mixture (CAT):** the CAT
  model (`ts/cluster/cat.ts` + `cat-moves.ts`, LaTeX `\secref{cat}`, `--sample-cat`) is
  the reference for "own a `substitution-felsenstein` factor whose per-column score
  depends on a sampled DISCRETE latent, under a Dirichlet-process (unbounded-class)
  prior."  It is a THIRD sibling of `columnCRPCap2Prior` / `columnDynfieldPrior` and lifts
  their partition scaffolding wholesale: `crpLogDensity` (the Ewens prior),
  `buildClusterContext`/`columnCoordsKey` (lossless per-column keying — key persisted
  latents by this, NOT a content hash), the StringMap slot codec, and the born-only
  column-repair (deferred).  What is CAT-specific: the class is a single-column PROFILE
  (`buildF81PoissonQ(π_c)`, the uniform-exchangeability case of `buildGtrRateMatrix`),
  the override builds one `precomputeFelsensteinParams` per OCCUPIED class and scores
  each column under its own (the MixDom per-class-prefels pattern), and the reassignment
  is **Neal's Algorithm 8** (non-conjugate DP: `m` auxiliary `G_0` draws for the
  fresh-class weight, singleton-reuse for exactness) — the reference for a DP-over-latents
  Gibbs.  Reusable gotchas: (a) Neal Alg 8 (reassignment) is only HALF the sampler — it
  freezes class parameters at their creation draw, so it needs a paired parameter
  resample to target the true DP posterior; validate the two TOGETHER; (b) a DP-mixture
  detailed-balance gate is tractable on a 2-column fixture — the exact partition marginal
  is the base-measure integral (Monte-Carlo) times the two-item `1:α` CRP ratio.
- **Worked exemplar — a compound-generator (latent × residue) substitution factor
  (RASER / covarion):** the RASER model (`ts/substmodels/raser.ts`, LaTeX `\secref{raser}`,
  `--sample-raser`) is the reference for a substitution factor that owns
  `'substitution-felsenstein'` NOT by mixing over a per-column discrete latent (CAT /
  codon-site-ω) but by ENLARGING the state space: a hidden rate class evolves ALONG each
  branch, so the generator becomes a dense compound `Q = ν(F−I)⊗I + I⊗diag(r_k·Q_base)` on
  the `m·A` product state (`buildRaserCompoundQ`) and the override runs the ORDINARY
  per-column Felsenstein on it — the latent is integrated out by the pruning, not by an
  explicit mixture sum.  Global scalars only (`raser.nu`, optional `raser.gammaAlpha`), so
  it composes with alignment/topology co-sampling (no column-keyed latent to repair).  The
  **load-bearing gotcha — the leaf-broadcast landmine:** an observed leaf residue `x` must
  light up ALL `m` compound copies `{k·A+x}` (the hidden class is unobserved at the tips),
  which requires an `AlphabetMapping` whose *matrix* is `m·A` with `observedSym = sym%A` — a
  `LatentAlphabetMapping`/dummy-`A` mapping would size the `DenseRateMatrix` at `A×A` and is
  WRONG.  Validate by the two REDUCTIONS (both machine-precision, not bit-identical since the
  dense compound Q loses the block-diagonal fast path): `ν=0` ⇒ block-diagonal ⇒ the `+Γ`
  per-class `logSumExp`; `m=1` ⇒ the base generator; plus a direct compound-Q reversibility
  check `π_i Q_ij = π_j Q_ji` (the DB claim is settled by that proof, not by the MCMC gate —
  the `_stat_` gate is the grid-vs-MCMC backstop for the ν-slide, the goldman-yang ω pattern).
- `doc/archive/ais-partition-reinstantiation.md` §R.4 — prospective **Extension H**
  (term-supplied alignment-envelope-coords proposer), letting a term steer local
  realignment (e.g. TKF-DP pinning its covariant columns as anchors). The
  underlying kernel already exists (`AlignSubtree` + `MCMCConfig.proposeEnvCoords`
  + `LocalAlignmentEnvelope`); only the plugin hook is missing. Not yet landed.
