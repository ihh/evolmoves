/**
 * move-registry.ts — the (growing) registry of move descriptors.  For the foundation increment it holds the
 * hand-authored CORE move descriptors; the ~30 closure operators and the ~70 plugin param-movers migrate in
 * later (the latter mostly via {@link paramSlideDescriptor}-style generation).  The registry is the single
 * source the move matrix / UI grey-out / CLI reject read.  Design record: `doc/proposals/move-descriptor-schema.md`.
 */
import type {
    MoveDescriptor, MoveCost, MoveKind, MoveCompatRule, DbStatus, MoveClass, PolicyDep, GlobalPolicyKey,
} from './move-descriptor';
import { movePolicyDeps } from './move-descriptor';
import type { EffectClass } from '../priors';

/** A realign-cost profile (T subtree branches × banded Forward) — shared by the alignment + realigning moves. */
const REALIGN_COST: MoveCost = { total: 'T·L·B', span: 'L', memory: 'L·B', class: 'moderate' };
/** Cheap O(1)-proposal branch-length move (an O(N·L·A) likelihood recompute follows on accept). */
const LENGTH_COST: MoveCost = { total: 'N·L·A', span: 'log N', memory: 'N·L', class: 'cheap' };

// --- shared global-policy dependences (sampler-intent-redesign §3) -------------------------------------
/** Depends on the alignment band width (any move that runs a BANDED Forward). */
const DEP_BAND: PolicyDep = { policy: 'bandWidth' };
/** Depends on the "preserve alignments when DB-safe" intent (a realigning topology move that can downgrade
 *  to its non-realigning sibling when carrying the alignment through reproduces the same MSA). */
const DEP_PRESERVE: PolicyDep = { policy: 'preserveAlignmentsWhenSafe' };
/** Depends on the regraft attachment RULE (likelihood-weighted vs uniform edge selection). */
const DEP_ATTACH: PolicyDep = { policy: 'reattachAttach' };
/** Depends on the attachment sharpness β — but only when the LIKELIHOOD-weighted rule is in effect
 *  (β is unused under uniform selection), so the knob surfaces only when it actually bites. */
const DEP_ATTACH_BETA: PolicyDep = {
    policy: 'reattachAttachBeta',
    activeWhen: (s) => (s.reattachAttach ?? 'likelihood') === 'likelihood',
};

const FIXED_ALIGNMENT_ILLEGAL: MoveCompatRule = {
    severity: 'illegal', reason: 'resamples the alignment — illegal when the alignment is held fixed',
    when: (c) => c.fixedAlignment,
};
const FIXED_TOPOLOGY_ILLEGAL: MoveCompatRule = {
    severity: 'illegal', reason: 'changes the tree topology — illegal when the topology is held fixed',
    when: (c) => c.fixedTopology,
};

/** Factory for a CORE (state-space) move descriptor — fills the boilerplate so each core move authors only the
 *  fields that distinguish it.  The sibling of {@link paramSlideDescriptor} for the built-in runner moves. */
function coreDescriptor(o: {
    name: string; cliFlag: string; weightKey: string; label: string; summary: string;
    samples: EffectClass[]; preserves: EffectClass[]; kind: MoveKind; policy: string;
    whenToEnable: string; fixes: string; defaultOn: boolean; defaultWeight: number;
    class?: MoveClass;      // override the primary-effect default (`samples[0]`)
    cost?: MoveCost; gpuKernel?: boolean; batchable?: boolean; db?: DbStatus;
    compat?: MoveCompatRule[]; specRef?: string; attachmentPolicy?: string; typicalAccept?: number;
    policyDeps?: PolicyDep[]; canPreserveAlignment?: 'always' | 'conditional' | 'never';
}): MoveDescriptor {
    return {
        name: o.name, cliFlag: o.cliFlag, weightKey: o.weightKey, label: o.label, tier: 'core',
        // Class = the PRIMARY effect (`samples[0]`) for the class×move product weight, unless overridden.
        summary: o.summary, class: o.class ?? o.samples[0], samples: o.samples, preserves: o.preserves, kind: o.kind, policy: o.policy,
        attachmentPolicy: o.attachmentPolicy,
        policyDeps: o.policyDeps, canPreserveAlignment: o.canPreserveAlignment,
        cost: o.cost ?? REALIGN_COST, gpuKernel: o.gpuKernel ?? false, batchable: o.batchable ?? false,
        db: o.db ?? 'db-validated', adapts: false, specRef: o.specRef, typicalAccept: o.typicalAccept,
        modes: ['free-branch-lengths', 'dated-time-tree'],
        chainTypes: ['single', 'replica', 'multi-family'],
        compat: o.compat ?? [],
        whenToEnable: o.whenToEnable, fixes: o.fixes, defaultOn: o.defaultOn, defaultWeight: o.defaultWeight,
    };
}

/** Realign a random subtree — the core alignment sampler (`AlignSubtree`, augmented-MH). */
export const alignSubtreeDescriptor: MoveDescriptor = {
    name: 'alignSubtree', cliFlag: '--weight-align', weightKey: 'weightAlign', label: 'Realign subtree',
    tier: 'core',
    summary: 'Resample the alignment of a random subtree by stochastic Forward traceback on the '
           + 'envelope-restricted TKF92 triad HMMs (augmented-MH).',
    class: 'alignment',
    samples: ['alignment'], preserves: ['topology', 'branchLength'],   // realigns only; tree + lengths fixed
    kind: 'mh',
    policy: 'sample a random subtree; Forward-sample its internal alignment on the banded pair/triad HMMs',
    cost: { total: 'T·L·B', span: 'L', memory: 'L·B', class: 'moderate' },   // T subtree branches × banded Forward
    gpuKernel: true, batchable: false,
    db: 'db-validated', adapts: false, specRef: '\\secref{alignsubtree}',
    modes: ['free-branch-lengths', 'dated-time-tree'],
    chainTypes: ['single', 'replica', 'multi-family'],
    compat: [
        { severity: 'illegal', reason: 'realigns the subtree — illegal when the alignment is held fixed',
          when: (c) => c.fixedAlignment },
    ],
    policyDeps: [DEP_BAND], canPreserveAlignment: 'never',
    whenToEnable: 'on by default — the primary alignment sampler; essential whenever indels are uncertain',
    fixes: 'alignment (indel-placement) uncertainty, jointly with the tree',
    defaultOn: true, defaultWeight: 1,
};

/** Single-branch Holmes-Bruno realignment (`alignBranch`, a verified Gibbs move). */
export const alignBranchDescriptor: MoveDescriptor = coreDescriptor({
    name: 'alignBranch', cliFlag: '--weight-branch', weightKey: 'weightBranch', label: 'Realign branch',
    summary: 'Holmes-Bruno single-branch Gibbs realignment on the banded pair HMM (~100% accept at full envelope).',
    samples: ['alignment'], preserves: ['topology', 'branchLength'], kind: 'gibbs', typicalAccept: 1, gpuKernel: true,
    policy: 'resample one branch\'s pairwise alignment by Forward traceback', db: 'db-validated', specRef: '\\secref{alignbranch}',
    compat: [FIXED_ALIGNMENT_ILLEGAL], policyDeps: [DEP_BAND], canPreserveAlignment: 'never',
    whenToEnable: 'on by default — the cheap single-branch alignment mixer', fixes: 'local per-branch alignment uncertainty',
    defaultOn: true, defaultWeight: 3,
});

/** Node-centred Redelings-Suchard 3-star realignment (`alignNode`, a DB-correct MH move). */
export const alignNodeDescriptor: MoveDescriptor = coreDescriptor({
    name: 'alignNode', cliFlag: '--weight-node', weightKey: 'weightNode', label: 'Realign node',
    summary: 'Redelings-Suchard node-centred 3-star realignment (augmented-MH) on the banded triad HMMs.',
    samples: ['alignment'], preserves: ['topology', 'branchLength'], kind: 'mh', gpuKernel: true,
    policy: 'resample the alignment of a node and its three incident branches', specRef: '\\secref{alignnode}',
    compat: [FIXED_ALIGNMENT_ILLEGAL], policyDeps: [DEP_BAND], canPreserveAlignment: 'never',
    whenToEnable: 'on by default — mixes indels around internal nodes', fixes: 'node-local alignment uncertainty',
    defaultOn: true, defaultWeight: 3,
});

/** Full-envelope (unbanded) Holmes-Bruno single-branch Gibbs realignment. */
export const alignBranchFullDescriptor: MoveDescriptor = coreDescriptor({
    name: 'alignBranchFull', cliFlag: '--weight-branch-full', weightKey: 'alignBranchFull', label: 'Realign branch (full envelope)',
    summary: 'Unbanded Holmes-Bruno single-branch realignment — a true Gibbs move over the whole branch alignment.',
    samples: ['alignment'], preserves: ['topology', 'branchLength'], kind: 'gibbs', typicalAccept: 1,
    policy: 'resample one branch\'s alignment on the FULL (Infinity-band) envelope', specRef: '\\secref{alignbranch}',
    compat: [FIXED_ALIGNMENT_ILLEGAL],
    whenToEnable: 'small alignments where a full-envelope Gibbs sweep is affordable', fixes: 'branch-alignment uncertainty (unbanded)',
    defaultOn: false, defaultWeight: 0,
});

/** Full-envelope (unbanded) Redelings-Suchard node realignment. */
export const alignNodeFullDescriptor: MoveDescriptor = coreDescriptor({
    name: 'alignNodeFull', cliFlag: '--weight-node-full', weightKey: 'alignNodeFull', label: 'Realign node (full envelope)',
    summary: 'Unbanded Redelings-Suchard node-centred realignment (augmented-MH) over the whole 3-star alignment.',
    samples: ['alignment'], preserves: ['topology', 'branchLength'], kind: 'mh',
    policy: 'resample a node\'s 3-star alignment on the FULL (Infinity-band) envelope', specRef: '\\secref{alignnode}',
    compat: [FIXED_ALIGNMENT_ILLEGAL],
    whenToEnable: 'small alignments where a full-envelope node sweep is affordable', fixes: 'node-alignment uncertainty (unbanded)',
    defaultOn: false, defaultWeight: 0,
});

/** Subtree prune-and-regraft WITH realignment (SPRA), through the unified reattach engine (K=1). */
export const pruneGraftAlignDescriptor: MoveDescriptor = coreDescriptor({
    name: 'pruneGraftAlign', cliFlag: '--weight-spra', weightKey: 'weightSpra', label: 'Prune-graft with realign (SPRA)',
    summary: 'Prune a subtree and regraft it at a likelihood-weighted edge, realigning the reattachment (augmented-MH).',
    samples: ['topology', 'alignment'], preserves: ['branchLength'], kind: 'mh', gpuKernel: true,
    policy: 'prune a random subtree; regraft (single-try) at an edge chosen by the shared attach policy; realign',
    attachmentPolicy: 'likelihood-weighted edge selection (bali-phy) or uniform', specRef: '\\secref{prunegraftalign}',
    compat: [FIXED_TOPOLOGY_ILLEGAL, FIXED_ALIGNMENT_ILLEGAL],
    policyDeps: [DEP_BAND, DEP_PRESERVE, DEP_ATTACH, DEP_ATTACH_BETA], canPreserveAlignment: 'conditional',
    whenToEnable: 'on by default — the primary topology sampler', fixes: 'tree topology uncertainty, jointly with the alignment',
    defaultOn: true, defaultWeight: 1,
});

/** Subtree prune-and-regraft WITHOUT realignment (SPR). */
export const pruneGraftDescriptor: MoveDescriptor = coreDescriptor({
    name: 'pruneGraft', cliFlag: '--weight-spr', weightKey: 'weightSpr', label: 'Prune-graft (SPR)',
    summary: 'Prune a subtree and regraft it at a likelihood-weighted edge WITHOUT realigning (fixed-MSA topology move).',
    samples: ['topology'], preserves: ['branchLength', 'alignment'], kind: 'mh', gpuKernel: true,
    policy: 'prune a random subtree; regraft (single-try) at an edge chosen by the shared attach policy',
    attachmentPolicy: 'likelihood-weighted edge selection (bali-phy) or uniform', specRef: '\\secref{prunegraft}',
    compat: [FIXED_TOPOLOGY_ILLEGAL], policyDeps: [DEP_ATTACH, DEP_ATTACH_BETA], canPreserveAlignment: 'always',
    whenToEnable: 'on by default — topology moves without an alignment change', fixes: 'tree topology uncertainty (fixed alignment)',
    defaultOn: true, defaultWeight: 1,
});

/** Gibbs slice-sample of one branch length (log-space). */
export const sliceBranchDescriptor: MoveDescriptor = coreDescriptor({
    name: 'sliceBranch', cliFlag: '--weight-slice-branch', weightKey: 'weightSliceBranch', label: 'Slice-sample branch length',
    summary: 'Gibbs slice-sample one branch length in log-space.',
    samples: ['branchLength'], preserves: ['topology', 'alignment'], kind: 'gibbs', typicalAccept: 1,
    cost: LENGTH_COST, policy: 'stepping-out slice sampler on one log-branch-length', specRef: '\\secref{slicesample}',
    whenToEnable: 'when branch lengths mix slowly under the random-walk slide', fixes: 'per-branch length mixing',
    defaultOn: false, defaultWeight: 0,
});

/** SlideNode — local distance-weighted prune-graft, single MH (fixed MSA). */
export const slideNodeDescriptor: MoveDescriptor = coreDescriptor({
    name: 'slideNode', cliFlag: '--weight-slide-node', weightKey: 'weightSlideNode', label: 'Slide node (local SPR)',
    summary: 'Local (distance-weighted, reach-d) fixed-MSA prune-graft, single MH.',
    samples: ['topology'], preserves: ['branchLength', 'alignment'], kind: 'mh',
    policy: 'prune and regraft within a distance-d neighbourhood, exact Z_fwd/Z_rev selection',
    attachmentPolicy: 'distance-weighted (reach-d) edge selection', specRef: '\\secref{slidenode}',
    compat: [FIXED_TOPOLOGY_ILLEGAL],
    whenToEnable: 'local topology refinement near the current tree', fixes: 'local topology mixing (fixed alignment)',
    defaultOn: false, defaultWeight: 0,
});

/** SlideNodeAlign — local reach-d prune-graft-align, single MH. */
export const slideNodeAlignDescriptor: MoveDescriptor = coreDescriptor({
    name: 'slideNodeAlign', cliFlag: '--weight-slide-node-align', weightKey: 'weightSlideNodeAlign', label: 'Slide node with realign',
    summary: 'Local (reach-d) prune-graft-align, single MH — the realigning sibling of SlideNode.',
    samples: ['topology', 'alignment'], preserves: ['branchLength'], kind: 'mh',
    policy: 'prune and regraft within a distance-d neighbourhood, realigning the reattachment',
    attachmentPolicy: 'distance-weighted (reach-d) edge selection', specRef: '\\secref{slidenode}',
    compat: [FIXED_TOPOLOGY_ILLEGAL, FIXED_ALIGNMENT_ILLEGAL],
    policyDeps: [DEP_BAND, DEP_PRESERVE], canPreserveAlignment: 'conditional',
    whenToEnable: 'local topology + alignment refinement near the current tree', fixes: 'local topology mixing, jointly with the alignment',
    defaultOn: false, defaultWeight: 0,
});

/** Unified single-target reattachment MTM (K-try offset+pendant, resampled pendant). */
export const reattachMtmDescriptor: MoveDescriptor = coreDescriptor({
    name: 'reattachMtm', cliFlag: '--weight-spra-pendant-mtm', weightKey: 'weightSpraPendantMtm', label: 'Reattachment MTM',
    summary: 'Single-target SPRA that RESAMPLES the pendant length via a K-try MTM over (offset, pendant) pairs.',
    samples: ['topology', 'alignment', 'branchLength'], preserves: [], kind: 'mh', gpuKernel: true,
    policy: 'K-try (offset, pendant) MTM on one uniform-chosen target branch, w_z augmented-target selection',
    attachmentPolicy: 'likelihood-weighted or uniform target selection + resampled pendant', specRef: '\\secref{prunegraftalign}',
    compat: [FIXED_TOPOLOGY_ILLEGAL], policyDeps: [DEP_BAND, DEP_ATTACH, DEP_ATTACH_BETA], canPreserveAlignment: 'conditional',
    whenToEnable: 'when the pendant length benefits from co-resampling with the regraft', fixes: 'joint topology + pendant-length mixing',
    defaultOn: false, defaultWeight: 0,
});

/** BMTR — batched product-space multiple-try reattachment. */
export const batchReattachDescriptor: MoveDescriptor = coreDescriptor({
    name: 'batchReattach', cliFlag: '--weight-batch-reattach', weightKey: 'weightBatchReattach', label: 'Batched multiple-try reattachment (BMTR)',
    summary: 'Evaluates the whole (target branch, split, pendant) product space of one prune as ONE MTM trial set '
           + '— reattachMtm generalised along the branch axis.',
    samples: ['topology', 'alignment', 'branchLength'], preserves: [], kind: 'mh', gpuKernel: true, batchable: true,
    policy: 'batched realign-marginal Forward over N candidate reattachments, select ∝ W; external proposal shapes trials',
    attachmentPolicy: 'external proposal g (carried surrogate / uniform) shapes trials; MH owns correctness',
    specRef: '\\secref{batchreattach}',
    compat: [FIXED_TOPOLOGY_ILLEGAL,
        { severity: 'illegal', reason: 'available only with free branch lengths, not a dated time-tree (v1)', when: (c) => c.mode === 'dated-time-tree' }],
    // Band width (finite-band caveat — see the BMTR realign DB audit) + β, but β only bites under the
    // carried surrogate proposal (`--bmtr-external carried`), not uniform trial selection.
    policyDeps: [DEP_BAND, { policy: 'reattachAttachBeta', activeWhen: (s) => (s.bmtrExternal ?? 'carried') === 'carried' }],
    canPreserveAlignment: 'conditional',
    whenToEnable: 'larger alignments where batched candidate evaluation (GPU) pays off', fixes: 'topology mixing via product-space multiple-try',
    defaultOn: false, defaultWeight: 0,
});

/** Mode-2 time-valid subtree-slide, reach-d MULTIPLE-TRY. */
export const timeValidSlideMtmDescriptor: MoveDescriptor = coreDescriptor({
    name: 'timeValidSlideMtm', cliFlag: '--weight-timevalid-slide-mtm', weightKey: 'weightTimevalidSlideMtm', label: 'Time-valid subtree-slide MTM',
    summary: 'gibbsSPR over time-valid attachment edges (K age+rate tries), exploiting relaxed-clock reattachment freedom.',
    samples: ['topology', 'branchLength', 'alignment'], preserves: [], kind: 'mh',
    policy: 'K age+rate tries on one time-valid target edge, |B_valid| count selection', specRef: '\\secref{timingwrapper}',
    compat: [FIXED_TOPOLOGY_ILLEGAL,
        { severity: 'illegal', reason: 'requires a dated time-tree chain with a UCLN clock term', when: (c) => c.mode !== 'dated-time-tree' }],
    policyDeps: [DEP_BAND], canPreserveAlignment: 'conditional',
    whenToEnable: 'dated time-tree chains with a relaxed clock', fixes: 'time-tree topology mixing (multiple-try)',
    defaultOn: false, defaultWeight: 0,
});

/** Mode-2 SINGLE-TRY time-valid subtree-slide. */
export const timeValidSlideDescriptor: MoveDescriptor = coreDescriptor({
    name: 'timeValidSlide', cliFlag: '--weight-timevalid-slide', weightKey: 'weightTimevalidSlide', label: 'Time-valid subtree-slide',
    summary: 'Single-try time-valid subtree-slide — one realignment DP at one drawn edge, single-MH accept.',
    samples: ['topology', 'branchLength', 'alignment'], preserves: [], kind: 'mh',
    policy: 'single-try realignment at one time-valid edge (bali-phy-shaped)', specRef: '\\secref{timingwrapper}',
    compat: [FIXED_TOPOLOGY_ILLEGAL,
        { severity: 'illegal', reason: 'requires a dated time-tree chain', when: (c) => c.mode !== 'dated-time-tree' }],
    policyDeps: [DEP_BAND], canPreserveAlignment: 'conditional',
    whenToEnable: 'dated time-tree chains (the default time-tree topology mixer)', fixes: 'time-tree topology mixing',
    defaultOn: false, defaultWeight: 0,
});

/** NNI with realignment (NNIA) — symmetric nearest-neighbour interchange + realign. */
export const nniAlignDescriptor: MoveDescriptor = coreDescriptor({
    name: 'nniAlign', cliFlag: '--weight-nnia', weightKey: 'weightNnia', label: 'NNI with realign (NNIA)',
    summary: 'Symmetric nearest-neighbour-interchange topology move + localized realignment (the BAli-Phy mixing fix at scale).',
    samples: ['topology', 'alignment'], preserves: ['branchLength'], kind: 'mh', gpuKernel: true,
    policy: 'uniform interchange over the 2(n-3) NNIs (ratio 1) + realign the reattachment', specRef: '\\secref{prunegraftalign}',
    attachmentPolicy: 'symmetric nearest-neighbour interchange',
    compat: [FIXED_TOPOLOGY_ILLEGAL, FIXED_ALIGNMENT_ILLEGAL],
    policyDeps: [DEP_BAND, DEP_PRESERVE], canPreserveAlignment: 'conditional',
    whenToEnable: 'on by default — local topology mixing at scale', fixes: 'local topology mixing, jointly with the alignment',
    defaultOn: true, defaultWeight: 2,
});

/** NNI (topology only) — symmetric interchange without realignment. */
export const nniDescriptor: MoveDescriptor = coreDescriptor({
    name: 'nni', cliFlag: '--weight-nni', weightKey: 'weightNni', label: 'NNI (topology only)',
    summary: 'Symmetric nearest-neighbour-interchange topology move WITHOUT realignment (fixed MSA).',
    samples: ['topology'], preserves: ['branchLength', 'alignment'], kind: 'mh', gpuKernel: true,
    policy: 'uniform interchange over the 2(n-3) NNIs (ratio 1)', specRef: '\\secref{prunegraft}',
    attachmentPolicy: 'symmetric nearest-neighbour interchange',
    compat: [FIXED_TOPOLOGY_ILLEGAL],
    whenToEnable: 'on by default — local topology mixing (fixed alignment)', fixes: 'local topology mixing',
    defaultOn: true, defaultWeight: 2,
});

/** TKF-DP topology co-sampling — symmetric NNI + decoupled realign through the born-only column repair. */
export const tkfdpTopologyDescriptor: MoveDescriptor = coreDescriptor({
    name: 'tkfdpTopology', cliFlag: '--weight-tkfdp-topology', weightKey: 'weightTkfdpTopology', label: 'TKF-DP topology co-sampling',
    summary: 'Symmetric NNI + decoupled realign routed through the born-only column-changing repair — samples the tree '
           + 'jointly with the alignment and the coevolution partition.',
    samples: ['topology', 'alignment'], preserves: ['branchLength'], kind: 'mh',
    policy: 'symmetric NNI + decoupled realign with a born-only column-changing repair accept', specRef: '\\secref{tkfdp}',
    compat: [FIXED_TOPOLOGY_ILLEGAL, FIXED_ALIGNMENT_ILLEGAL,
        { severity: 'illegal', reason: 'requires the TKF-DP column-clustering factor', when: (c) => !c.activePlugins.has('sampleTkfdp') }],
    policyDeps: [DEP_BAND], canPreserveAlignment: 'conditional',
    whenToEnable: 'with the TKF-DP column-clustering factor, to co-sample the tree', fixes: 'topology mixing under the TKF-DP partition',
    defaultOn: false, defaultWeight: 0,
});

/** Tree scaling — multiplicative rescale of all branch lengths about the root. */
export const treeScaleDescriptor: MoveDescriptor = coreDescriptor({
    name: 'treeScale', cliFlag: '--weight-scale', weightKey: 'weightScale', label: 'Tree scaling',
    summary: 'Multiplicatively rescale all branch lengths by a shared factor (log-uniform proposal).',
    samples: ['branchLength'], preserves: ['topology', 'alignment'], kind: 'mh',
    cost: LENGTH_COST, policy: 'scale every branch length by exp(U(-A, A))', specRef: '\\secref{treescale}',
    whenToEnable: 'on by default — mixes the overall tree scale', fixes: 'global tree-scale (total divergence) mixing',
    defaultOn: true, defaultWeight: 2,
});

/** Branch sliding — random-walk perturbation of a single branch length. */
export const branchSlideDescriptor: MoveDescriptor = coreDescriptor({
    name: 'branchSlide', cliFlag: '--weight-slide', weightKey: 'weightSlide', label: 'Branch sliding',
    summary: 'Random-walk perturbation of one branch length (multiplicative log-space step).',
    samples: ['branchLength'], preserves: ['topology', 'alignment'], kind: 'mh',
    cost: LENGTH_COST, policy: 'multiplicative random-walk on one branch length', specRef: '\\secref{branchslide}',
    whenToEnable: 'on by default — the primary per-branch length mixer', fixes: 'per-branch length mixing',
    defaultOn: true, defaultWeight: 3,
});

/** The registry, keyed by move name (matches Operator.name / the runner's MoveType). */
export const moveRegistry: Record<string, MoveDescriptor> = Object.fromEntries(
    [
        alignSubtreeDescriptor, alignBranchDescriptor, alignNodeDescriptor,
        alignBranchFullDescriptor, alignNodeFullDescriptor,
        pruneGraftAlignDescriptor, pruneGraftDescriptor, sliceBranchDescriptor,
        slideNodeDescriptor, slideNodeAlignDescriptor, reattachMtmDescriptor,
        batchReattachDescriptor, timeValidSlideMtmDescriptor, timeValidSlideDescriptor,
        nniAlignDescriptor, nniDescriptor, tkfdpTopologyDescriptor,
        treeScaleDescriptor, branchSlideDescriptor,
    ].map((d) => [d.name, d]),
);

// =======================================================================================================
// Global (cross-move) sampler policies — the shared "Sampler tuning" registry (sampler-intent-redesign §3).
// A policy lives ONCE here; a move DECLARES its dependence via `MoveDescriptor.policyDeps`; the UI surfaces
// a policy control iff SOME ACTIVE move depends on it (the union, honouring each dep's `activeWhen`).  This
// reuses the same descriptor-derived derivation that already drives the compat grey-out.
// =======================================================================================================

/** One global-policy descriptor: the shared control several moves read.  `optionKey` binds it to an MCMC
 *  option (so the UI control + the manifest carry its value); `boolInvertsFlag` marks a `--no-…` negation
 *  boolean whose ON state = the option being TRUE (the "preserve alignments when safe" default-on case). */
export interface GlobalPolicy {
    key: GlobalPolicyKey;
    label: string;
    optionKey: string;
    summary: string;
    /** The headline "intent" policies shown prominently (vs. the finer knobs surfaced under tuning). */
    headline?: boolean;
    /** True ⇒ the bound option is a `--no-…` negation boolean: ON (checked) = keep the DEFAULT behaviour
     *  (option value TRUE / flag absent), OFF = pass the `--no-…` flag (option value FALSE). */
    boolInvertsFlag?: boolean;
}

/** The global-policy registry, in stable display order (headline intent first). */
export const GLOBAL_POLICIES: Record<GlobalPolicyKey, GlobalPolicy> = {
    preserveAlignmentsWhenSafe: {
        key: 'preserveAlignmentsWhenSafe', label: 'Preserve alignments when DB-safe', optionKey: 'realignOnlyWhenNecessary',
        summary: 'For every prune-regraft-with-realign move, carry the current alignment through unchanged wherever that '
               + 'reproduces the same alignment (no realignment needed) — realign only where required. Same posterior, faster.',
        headline: true, boolInvertsFlag: true,
    },
    bandWidth: {
        key: 'bandWidth', label: 'Alignment band width', optionKey: 'bandWidth',
        summary: 'Half-width of the banded window the realignment Forward searches around the current alignment '
               + '(wider = more thorough but slower; the full envelope removes the band).',
    },
    reattachAttach: {
        key: 'reattachAttach', label: 'Regraft attachment rule', optionKey: 'reattachAttach',
        summary: 'How a prune-regraft chooses where to reattach: likelihood-weighted (data-guided) or uniform. '
               + 'Hastings-corrected either way, so it changes mixing speed, not the posterior.',
    },
    reattachAttachBeta: {
        key: 'reattachAttachBeta', label: 'Attachment selection sharpness (β)', optionKey: 'reattachAttachBeta',
        summary: 'Sharpness of the likelihood-weighted attachment selection (larger β = sharper). '
               + 'Only in effect under the likelihood-weighted rule.',
    },
};

/** The global policies a move reads, honouring each dep's `activeWhen` against the move's own settings. */
export function movePolicyKeys(name: string, moveSettings: Record<string, unknown> = {}): GlobalPolicyKey[] {
    const d = moveRegistry[name];
    if (!d) return [];
    return movePolicyDeps(d).filter((dep) => !dep.activeWhen || dep.activeWhen(moveSettings)).map((dep) => dep.policy);
}

/**
 * The set of global policies to SURFACE in the shared tuning area: the union over ACTIVE moves of the
 * policies each depends on (mirrors the compat-derivation the Moves panel already runs).  `moveSettings`
 * supplies a move's own option values so a conditional dep (`activeWhen`) can be evaluated — e.g. the
 * attachment-β knob appears only while a likelihood-weighted regraft is active.  Returned in the stable
 * `GLOBAL_POLICIES` declaration order.
 */
export function visibleGlobalPolicies(
    activeMoves: Iterable<string>,
    moveSettings: (name: string) => Record<string, unknown> = () => ({}),
): GlobalPolicyKey[] {
    const seen = new Set<GlobalPolicyKey>();
    for (const name of activeMoves) for (const k of movePolicyKeys(name, moveSettings(name))) seen.add(k);
    return (Object.keys(GLOBAL_POLICIES) as GlobalPolicyKey[]).filter((k) => seen.has(k));
}
