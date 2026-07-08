# MoveDescriptor — schema draft

A machine-readable registry of MCMC moves that generates (1) the user-facing **property matrix**, (2) the
EvolBrew **UI grey-out**, and (3) the **CLI upfront reject** — from one source, the same pattern as
`PluginDescriptor` / `factor-registry` / `tree-prior-registry`.

**Relationship to the runtime.** The runtime `Operator` (`ts/priors.ts`) already owns `propose()`, `kind`
(`gibbs`/`mh`), `effectClass` (`EffectClass[]` — what it MUTATES), and `constraints.preserves`, and there is a
runtime `checkMove` admissibility test (fixed-topology / Mode-2). `MoveDescriptor` does **not** duplicate the
propose function; it is the descriptive + policy sibling, keyed by the same `name`, that carries the matrix
columns the `Operator` doesn't and generalises `checkMove` into a data-driven, severity-tagged, UI-consumable
form. `samples`/`preserves` reuse the runtime `EffectClass`.

## Schema

```ts
import type { EffectClass } from '../priors';   // 'topology'|'branchLength'|'alignment'|'param'|'ordering'|'partition'

/** Big-O cost as symbolic functions of the scale variables — for the matrix AND the GPU scheduler.
 *  Vars: L=columns, N=taxa, T=subtree size, B=band width, C=candidate/batch count, A=alphabet size. */
export interface MoveCost {
    total: string;                 // total work, e.g. 'L·B', 'T·L²', 'C·L·A'
    span: string;                  // parallel depth (what can't parallelise), e.g. 'L', 'log L', '1'
    memory: string;                // peak memory, e.g. 'L·B', 'L²'
    class: 'cheap' | 'moderate' | 'expensive';   // scannable summary derived from `total` at typical scale
}

export type MoveTier   = 'core' | 'plugin';                 // core state-space move vs plugin-owned param sampler
export type MoveKind   = 'gibbs' | 'mh';                    // exact (100% accept) vs Metropolis-Hastings
export type DbStatus   = 'gibbs-exact' | 'db-validated' | 'sbc-validated' | 'experimental';
export type ChainType  = 'single' | 'replica' | 'multi-family';
export type TreeMode   = 'free-branch-lengths' | 'dated-time-tree';   // plain language, never "Mode 1/2"

/** The active configuration a compat predicate may inspect. */
export interface MoveCompatContext {
    mode: TreeMode;
    activePlugins: Set<string>;    // flagKeys of active plugins (factors / tree priors / …)
    activeMoves: Set<string>;      // names of other enabled moves (for move↔move deps)
    fixedTopology: boolean;
    fixedAlignment: boolean;
    alphabet: string;              // 'dna'|'rna'|'protein'|'codon'|custom
    hasDatedTips: boolean;
    demeCount: number;
    chainType: ChainType;
}

/** One compatibility rule = a predicate + a SEVERITY (the three-tier split: block vs two advisories). */
export interface MoveCompatRule {
    severity: 'illegal'          // hard block — would break DB / give wrong results ⇒ UI greys out, CLI rejects
            | 'degenerate'       // legal but a no-op/waste ⇒ soft warn
            | 'mixing-required'; // legal, but OMITTING it breaks convergence ⇒ soft warn
    reason: string;              // shown in the UI tooltip / CLI message
    when: (ctx: MoveCompatContext) => boolean;   // true ⇒ the rule FIRES in this config
}

export interface MoveDescriptor {
    // --- identity ---
    name: string;                  // operator name, matches Operator.name (e.g. 'batchReattach')
    cliFlag: string;               // '--weight-batch-reattach'
    weightKey: string;             // opts key, 'weightBatchReattach'
    label: string;                 // UI display name
    tier: MoveTier;
    owner?: string;                // plugin flagKey when tier==='plugin' (auto-on/off with that plugin)

    // --- behaviour ---
    summary: string;               // one-line human description (the matrix cell / tooltip)
    samples: EffectClass[];        // what it MUTATES (reuses the runtime effect classes)
    preserves: EffectClass[];      // what it holds fixed (the complement — for composition reasoning)
    kind: MoveKind;
    policy: string;                // proposal mechanism, e.g. 'multiple-try over reattachment configs, surrogate-weighted'
    attachmentPolicy?: string;     // for regraft moves: the candidate policy (extends \secref{pluggableattach})

    // --- cost / performance ---
    cost: MoveCost;
    gpuKernel: boolean;            // has a WGSL kernel
    batchable: boolean;            // batchable across candidates/columns ⇒ GPU wins at low per-item size

    // --- correctness / trust ---
    db: DbStatus;
    typicalAccept?: number;        // Gibbs=1; MH varies — expectation-setting + diagnostics
    adapts: boolean;               // self-tuning (F5.5 ext-F adaptation hook)
    specRef?: string;              // LaTeX \secref (spec provenance)
    citations?: string[];          // bib keys

    // --- compatibility (the hard block + soft warns) ---
    modes: TreeMode[];             // tree modes it is legal in
    chainTypes: ChainType[];       // single / replica / multi-family
    compat: MoveCompatRule[];      // severity-tagged predicates (drive grey-out / reject / advisories)

    // --- user guidance (which & when) ---
    whenToEnable: string;          // the regime where it helps
    fixes: string;                 // the mixing problem it addresses (the "why")
    defaultOn: boolean;
    defaultWeight: number;
}

export const moveRegistry: Record<string, MoveDescriptor> = { /* … */ };
```

## Worked example — the batched reattachment move

```ts
export const batchReattach: MoveDescriptor = {
    name: 'batchReattach', cliFlag: '--weight-batch-reattach', weightKey: 'weightBatchReattach',
    label: 'Batched reattachment (multiple-try SPR)', tier: 'core',
    summary: 'Prune a subtree and score many reattachment configurations at once as one multiple-try trial set, '
           + 'selecting by exact realign-marginal weight.',
    samples: ['topology', 'branchLength', 'alignment'], preserves: [],
    kind: 'mh',
    policy: 'multiple-try over {target branch, midpoint split, pendant length[, created-edge clock rates]}; '
          + 'candidate set drawn/weighted by a substitution-only surrogate',
    attachmentPolicy: 'surrogate-weighted candidate set (--bmtr-external / --bmtr-candidates)',
    cost: { total: 'C·L·A', span: 'L', memory: 'C·L', class: 'expensive' },   // C candidates batched into one Forward
    gpuKernel: true, batchable: true,
    db: 'db-validated', adapts: false, specRef: '\\secref{bmtr}', citations: [],
    modes: ['free-branch-lengths', 'dated-time-tree'], chainTypes: ['single', 'replica'],
    compat: [
        { severity: 'illegal', reason: 'changes topology — illegal with a fixed-topology factor', when: c => c.fixedTopology },
        { severity: 'illegal', reason: 'realigns the pruned region — illegal with a fixed alignment', when: c => c.fixedAlignment },
        { severity: 'mixing-required', reason: 'needs a branch-length move (scale/slide) to mix lengths',
          when: c => !c.activeMoves.has('branchSlide') && !c.activeMoves.has('treeScale') },
    ],
    whenToEnable: 'large trees with topological uncertainty; the batched/GPU path pays off as candidate count and L grow',
    fixes: 'joint topology + realignment exploration — escapes local topologies single-branch moves cannot reach',
    defaultOn: false, defaultWeight: 0,
};
```

## How the three consumers use it

- **Matrix (docs + UI table)** — render every descriptor's columns; group `tier:'plugin'` rows under their
  `owner`; sort core moves first.
- **UI grey-out** — evaluate `compat` against the live `MoveCompatContext`; an `illegal` rule that fires
  disables the control with its `reason` as the tooltip; `degenerate`/`mixing-required` show an advisory.
- **CLI reject** — the same evaluation at startup: any fired `illegal` rule → error + `reason` (the way
  `checkFactorExclusivity` already rejects illegal factor combos); advisories → stderr warning.

## Open questions
1. **Registry vs Operator overlap** — do we keep `MoveDescriptor` separate (keyed by `name`) or fold these
   fields onto `Operator`? Separate keeps the runtime lean + lets docs/UI import it without the propose closure;
   the risk is the two drifting. A startup assertion (`every Operator.name has a descriptor, effectClass ==
   descriptor.samples`) closes the drift.
2. **`cost.class` derivation** — hand-set, or computed from `total` + a typical-scale profile?
3. **`typicalAccept`** — populate from the DB/SBC test fixtures where they exist; leave undefined otherwise.
4. **Plugin param-mover generation** — the ~70 plugin param moves should get their descriptors *generated* from
   the owning `PluginDescriptor` (owner, samples=`['param']`, cost cheap, compat = the plugin's own compat),
   not hand-authored — so a new plugin's movers appear in the matrix for free.
