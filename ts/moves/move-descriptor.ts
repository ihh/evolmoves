/**
 * move-descriptor.ts — the machine-readable property-matrix row for an MCMC move.  One `MoveDescriptor` per
 * move drives (1) the user-facing move matrix (docs + EvolBrew UI table), (2) the UI grey-out, and (3) the CLI
 * upfront reject — the same single-source pattern as `PluginDescriptor` / the factor + tree-prior registries.
 *
 * It is the DESCRIPTIVE + POLICY sibling of the runtime {@link import('../priors').Operator}: it never carries
 * `propose()`, only the metadata the operator can't express in an inspectable way.  `samples`/`preserves`
 * reuse the runtime {@link import('../priors').EffectClass}; the compat predicates generalise the runtime
 * `checkMove` admissibility test into a data-driven, severity-tagged, UI-consumable form.
 *
 * Design record: `doc/proposals/move-descriptor-schema.md`.
 */
import type { EffectClass } from '../priors';

/** Big-O cost as symbolic functions of the scale variables — for the matrix AND the GPU dispatch cost model.
 *  Vars: L=columns, N=taxa, T=subtree size, B=band width, C=candidate/batch count, A=alphabet size. */
export interface MoveCost {
    /** Total work, e.g. `'L·B'` (banded Forward), `'T·L²'`, `'C·L·A'` (batched). */
    total: string;
    /** Parallel span / depth — what cannot be parallelised, e.g. `'L'` (row scan), `'log L'` (assoc-scan), `'1'`. */
    span: string;
    /** Peak memory, e.g. `'L·B'`, `'L²'`. */
    memory: string;
    /** Scannable summary derived from `total` at typical scales. */
    class: 'cheap' | 'moderate' | 'expensive';
}

/** The effort-allocation bucket a move belongs to — the `C_class` axis of the class×move product weight model
 *  (`doc/archive/proposals/sampler-intent-redesign.md` §2).  Deliberately the SAME taxonomy as the runtime
 *  {@link import('../priors').EffectClass} (NOT a parallel one): a move's class is its PRIMARY effect,
 *  `samples[0]` — 'alignment' / 'topology' / 'branchLength' / 'param' (Parameters + Phylodynamics scalars) /
 *  'ordering' / 'partition'.  The user's class-effort levers (`MCMCConfig.classWeights`) key off this;
 *  within-class adaptation renormalises the `m_i` per class so those levers are never disturbed. */
export type MoveClass = EffectClass;

/** A global (cross-move) sampler policy — the shared tuning knobs SEVERAL moves read, that should live
 *  ONCE and surface on demand (`doc/archive/proposals/sampler-intent-redesign.md` §3): the alignment band
 *  width, the "preserve alignments when DB-safe" intent, and the regraft attachment rule (+ its sharpness
 *  β).  Contrast a move's LOCAL tuning (BMTR's candidate-N / external), which lives under that move. */
export type GlobalPolicyKey = 'bandWidth' | 'preserveAlignmentsWhenSafe' | 'reattachAttach' | 'reattachAttachBeta';

/** One move→global-policy dependence.  `activeWhen` (optional) makes it CONDITIONAL on the move's OWN
 *  settings — exactly "depends on band width in setting A but not B" (proposal §3).  Absent ⇒ the move
 *  depends on the policy whenever it is enabled. */
export interface PolicyDep {
    policy: GlobalPolicyKey;
    /** True ⇒ the dependence is live for these move settings.  Receives the move's own option values. */
    activeWhen?: (moveSettings: Record<string, unknown>) => boolean;
}

export type MoveTier = 'core' | 'plugin';           // core state-space move vs plugin-owned parameter sampler
export type MoveKind = 'gibbs' | 'mh';              // exact (100 % accept) vs Metropolis-Hastings
export type DbStatus = 'gibbs-exact' | 'db-validated' | 'sbc-validated' | 'experimental';
export type ChainType = 'single' | 'replica' | 'multi-family';
/** Plain-language tree parameterisation (never the internal "Mode 1/2" jargon). */
export type TreeMode = 'free-branch-lengths' | 'dated-time-tree';

/** The active configuration a compat predicate may inspect. */
export interface MoveCompatContext {
    mode: TreeMode;
    activePlugins: ReadonlySet<string>;     // flagKeys of active plugins (factors / tree priors / …)
    activeMoves: ReadonlySet<string>;       // names of other enabled moves (for move↔move dependencies)
    fixedTopology: boolean;
    fixedAlignment: boolean;
    alphabet: string;                       // 'dna' | 'rna' | 'protein' | 'codon' | custom
    hasDatedTips: boolean;
    demeCount: number;
    chainType: ChainType;
}

/** One compatibility rule — a pure predicate + a SEVERITY.  The three-tier split is the crux: only `illegal`
 *  blocks; the other two are advisories. */
export interface MoveCompatRule {
    /** `illegal` = would break detailed balance / give wrong results ⇒ UI greys out, CLI rejects.
     *  `degenerate` = legal but a no-op/waste ⇒ soft warn.
     *  `mixing-required` = legal, but OMITTING it breaks convergence ⇒ soft warn. */
    severity: 'illegal' | 'degenerate' | 'mixing-required';
    /** Shown in the UI tooltip / CLI message when the rule fires. */
    reason: string;
    /** Pure predicate: true ⇒ the rule FIRES in this configuration. */
    when: (ctx: MoveCompatContext) => boolean;
}

export interface MoveDescriptor {
    // --- identity ---
    name: string;                   // matches Operator.name (e.g. 'omegaSlide', 'alignSubtree')
    cliFlag: string;                // '--weight-...'
    weightKey: string;              // opts key, e.g. 'weightAlign'
    label: string;                  // UI display name
    tier: MoveTier;
    owner?: string;                 // plugin flagKey when tier==='plugin' (auto-on/off with that plugin)

    // --- behaviour ---
    summary: string;                // one-line human description (the matrix cell / tooltip)
    /** The effort-allocation bucket for the class×move product weight (`C_class` axis).  The move's PRIMARY
     *  effect — by convention `samples[0]` — reusing the {@link MoveClass}/`EffectClass` taxonomy.  The core
     *  registry factories ({@link import('./move-registry')}) always set it, so every REGISTERED move is
     *  mapped; a hand-authored plugin descriptor MAY omit it, in which case consumers derive it as
     *  `samples[0]` (the {@link moveClassOf} accessor). */
    class?: MoveClass;
    samples: EffectClass[];         // what it MUTATES (reuses the runtime effect classes)
    preserves: EffectClass[];       // what it holds fixed (the complement — for composition reasoning)
    kind: MoveKind;
    policy: string;                 // proposal mechanism, e.g. 'multiplicative log-space random walk'
    attachmentPolicy?: string;      // for regraft moves: the candidate policy (extends \secref{pluggableattach})

    // --- global-policy dependence + the preserve-alignments intent (sampler-intent-redesign §3) ---
    /** The global (cross-move) policies this move READS.  The UI surfaces a policy control iff some ACTIVE
     *  move depends on it (union over active moves, honouring each dep's `activeWhen`) — so an obscure knob
     *  appears only when an active move consumes it.  Absent ⇒ no global-policy dependence. */
    policyDeps?: PolicyDep[];
    /** Whether this move has a DB-safe alignment-PRESERVING (non-realigning) variant, for the "Preserve
     *  alignments when DB-safe" intent (proposal §3): a detach-reattach move that can carry the current
     *  alignment through unchanged where valid.  `'always'` = always safe to preserve; `'conditional'` =
     *  per-reattachment (the SPRA/NNIA downgrade-when-necessary case); `'never'` = the move exists to
     *  realign / has no preserving variant.  Absent ⇒ `'never'` (see {@link moveCanPreserveAlignment}). */
    canPreserveAlignment?: 'always' | 'conditional' | 'never';

    // --- cost / performance ---
    cost: MoveCost;
    gpuKernel: boolean;             // has a WGSL kernel
    batchable: boolean;             // batchable across candidates/columns ⇒ GPU wins at low per-item size

    // --- correctness / trust ---
    db: DbStatus;
    typicalAccept?: number;         // Gibbs=1; MH varies — expectation-setting + diagnostics
    adapts: boolean;                // self-tuning (F5.5 ext-F adaptation hook)
    specRef?: string;               // LaTeX \secref (spec provenance)
    citations?: string[];           // bib keys

    // --- compatibility (the hard block + soft warns) ---
    modes: TreeMode[];              // tree modes it is legal in
    chainTypes: ChainType[];        // single / replica / multi-family
    compat: MoveCompatRule[];       // severity-tagged predicates (drive grey-out / reject / advisories)

    // --- user guidance (which & when) ---
    whenToEnable: string;           // the regime where it helps
    fixes: string;                  // the mixing problem it addresses (the "why")
    defaultOn: boolean;
    defaultWeight: number;
}

/** The class×move product-weight bucket of a descriptor — its explicit `class` if set, else its primary
 *  effect `samples[0]`.  The single source consumers use so a hand-authored descriptor that omits `class`
 *  still maps correctly (proposal §5: "reuse `samples[0]`'s bucket"). */
export function moveClassOf(d: Pick<MoveDescriptor, 'class' | 'samples'>): MoveClass {
    return d.class ?? d.samples[0];
}

/** The global-policy dependences a descriptor declares (empty ⇒ none) — the single accessor consumers use
 *  so a descriptor that omits `policyDeps` is treated as depending on nothing. */
export function movePolicyDeps(d: Pick<MoveDescriptor, 'policyDeps'>): PolicyDep[] {
    return d.policyDeps ?? [];
}

/** A move's alignment-preserving capability, defaulting to `'never'` when unset (the move has no DB-safe
 *  non-realigning variant) — the accessor the "preserve alignments when DB-safe" intent reads. */
export function moveCanPreserveAlignment(d: Pick<MoveDescriptor, 'canPreserveAlignment'>): 'always' | 'conditional' | 'never' {
    return d.canPreserveAlignment ?? 'never';
}

/** Fields every descriptor must define (the well-formedness the drift guardrail checks). */
export const REQUIRED_DESCRIPTOR_KEYS: (keyof MoveDescriptor)[] = [
    'name', 'cliFlag', 'weightKey', 'label', 'tier', 'summary', 'class', 'samples', 'preserves',
    'kind', 'policy', 'cost', 'gpuKernel', 'batchable', 'db', 'adapts',
    'modes', 'chainTypes', 'compat', 'whenToEnable', 'fixes', 'defaultOn', 'defaultWeight',
];

/**
 * Factory for the common "plugin parameter slide" descriptor — a multiplicative log-space random-walk
 * Metropolis move on one scalar slot.  Fills the boilerplate so a plugin's param movers get a valid descriptor
 * without hand-authoring every field; this is the seed of the future PluginDescriptor-generated movers.  Cost
 * reflects the substitution-likelihood recompute a param change triggers (the proposal itself is O(1)).
 */
export function paramSlideDescriptor(o: {
    name: string; cliFlag: string; weightKey: string; label: string; summary: string;
    owner?: string; db?: DbStatus; adapts?: boolean; defaultOn?: boolean; defaultWeight?: number;
    specRef?: string; citations?: string[];
}): MoveDescriptor {
    return {
        name: o.name, cliFlag: o.cliFlag, weightKey: o.weightKey, label: o.label,
        tier: 'plugin', owner: o.owner,
        summary: o.summary, class: 'param', samples: ['param'], preserves: [], kind: 'mh',
        policy: 'multiplicative log-space random-walk Metropolis',
        cost: { total: 'N·L·A', span: 'log N', memory: 'N·L', class: 'moderate' },   // triggers a Felsenstein recompute
        gpuKernel: false, batchable: false,
        db: o.db ?? 'db-validated', adapts: o.adapts ?? true,
        specRef: o.specRef, citations: o.citations,
        modes: ['free-branch-lengths', 'dated-time-tree'],
        chainTypes: ['single', 'replica', 'multi-family'],
        compat: [],
        whenToEnable: 'auto-enabled with its owning model factor',
        fixes: `resamples the ${o.label} parameter`,
        defaultOn: o.defaultOn ?? true, defaultWeight: o.defaultWeight ?? 1,
    };
}
