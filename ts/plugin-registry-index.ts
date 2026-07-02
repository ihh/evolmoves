/**
 * Plugin-registry INDEX — the single `allPlugins()` aggregator that EvolPlans reads (via the
 * emitted `registry.json`, see `scripts/emit-registry.ts`).  It unions the three descriptor
 * sources into one flat, panel-ready list:
 *
 *   1. `treePriorRegistry`      — the `exclusiveGroup: 'tree-prior'` members (Yule, BD, FBD,
 *                                 BDSKY, …) plus the DEFAULT constant-size coalescent below.
 *   2. `factorPluginRegistry`   — the `exclusiveGroup: 'substitution-factor' | 'indel-factor'`
 *                                 members (GTR, CAT, MixDom, Goldman-Yang, RASER, MixFrag, …).
 *   3. `compositionalDescriptors` — the NON-exclusive, freely-composable terms (+Γ, +I, indel
 *                                 rates, trait CTMC, clocks, calibration, monophyly, exp-bl):
 *                                 `compositional: true`, so EvolPlans renders them as checkboxes.
 *
 * This module is PLATFORM-AGNOSTIC and browser-safe (it imports only the descriptor arrays +
 * the pure `plugin-registry` types — no `fs`, no term factories).  Adding a plugin's UI/export
 * metadata is a descriptor entry here or in one of the two registries, never per-panel UI code.
 *
 * See `doc/plans/evolplans-execution-plan.md` §0C.
 */
import { PluginDescriptor, REGISTRY_SCHEMA_VERSION } from './plugin-registry';
import { treePriorRegistry } from './timetree/tree-prior-registry';
import { factorPluginRegistry } from './factor-registry';

export { REGISTRY_SCHEMA_VERSION };

/**
 * The Mode-2 DEFAULT genealogy prior: a constant-size coalescent, active whenever `--time-tree`
 * is set and NO exclusive tree-prior flag is chosen.  It is NOT a member of `treePriorRegistry`
 * (that array is the mutual-exclusion set `selectTreePrior` iterates) — but for the UI it belongs
 * in the same `exclusiveGroup: 'tree-prior'` radio group as the "default (none-selected)" option.
 */
export const defaultCoalescentDescriptor: PluginDescriptor = {
    name: 'constant-coalescent', displayName: 'Constant-size coalescent (default)', category: 'tree-prior',
    description: 'The Mode-2 default genealogy prior: a constant effective population size Ne (Kingman / serial coalescent).',
    flagKey: 'timeTree', cliFlag: '--time-tree', exclusiveGroup: 'tree-prior', impliesTimeTree: true,
    specType: 'constantCoalescent', outputs: ['timed-tree'],
    optionKeys: ['coalescentNe'],
    parameters: [
        { name: 'coalescent.Ne', semanticType: 'positive-real', displayName: 'Effective population size Ne',
          description: 'Constant coalescent effective population size (Gibbs-resampled from the conjugate Gamma).' },
    ],
    operators: [{ name: 'coalescent.NeGibbs', defaultWeight: 1 }],
};

/**
 * The freely-composable (non-exclusive) plugins — each renders as a CHECKBOX in EvolPlans and
 * composes with any factor / tree-prior choice.  These are the plugins execution-plan §0C step 4
 * flagged as "missing a descriptor" (the CLI wired them but no panel metadata existed).
 */
export const compositionalDescriptors: PluginDescriptor[] = [
    {
        name: 'gamma-rate-mixture', displayName: '+Γ (gamma rate variation)', category: 'site-rate', compositional: true,
        description: 'Among-site rate heterogeneity: a K-category discretised-Γ IID rate mixture (Yang 1994).',
        flagKey: 'gamma', cliFlag: '--gamma', specType: 'gammaIidRateMixture',
        outputs: ['scalar-posterior'], optionKeys: ['gamma', 'weightGammaAlpha'],
        parameters: [
            { name: 'rates.gammaAlpha', semanticType: 'positive-real', displayName: 'Γ shape α',
              description: 'Gamma shape parameter — smaller α ⇒ more among-site rate heterogeneity.' },
        ],
        operators: [{ name: 'alphaSlide', defaultWeight: 1 }],
    },
    {
        name: 'invariable-sites', displayName: '+I (invariable sites)', category: 'site-rate', compositional: true,
        description: 'An invariable-sites class: a fraction p_inv of columns evolve at rate zero.',
        flagKey: 'invariable', cliFlag: '--invariable', specType: 'invariableSites',
        outputs: ['scalar-posterior'], optionKeys: ['invariable', 'weightInvariablePinv'],
        parameters: [
            { name: 'rates.pInv', semanticType: 'probability', displayName: 'Invariable fraction p_inv',
              description: 'Prior/posterior probability that a site is invariable (rate zero).' },
        ],
        operators: [{ name: 'pInvSlide', defaultWeight: 1 }],
    },
    {
        name: 'indel-rates', displayName: 'TKF92 indel rates (λ, μ, r)', category: 'indel', compositional: true,
        description: 'Resample the TKF92 insertion/deletion rates λ, μ and fragment-extension r under their priors.',
        flagKey: 'sampleIndel', cliFlag: '--sample-indel', specType: 'indelRates',
        outputs: ['scalar-posterior'],
        optionKeys: ['sampleIndel', 'weightIndelKappa', 'weightIndelRate', 'weightIndelR', 'indelRatePriorMean'],
        parameters: [
            { name: 'indel.lambda', semanticType: 'rate', displayName: 'Insertion rate λ', description: 'TKF92 insertion rate.' },
            { name: 'indel.mu', semanticType: 'rate', displayName: 'Deletion rate μ', description: 'TKF92 deletion rate.' },
            { name: 'indel.r', semanticType: 'probability', displayName: 'Fragment extension r', description: 'TKF92 fragment-extension probability.' },
        ],
        operators: [
            { name: 'indelKappaSlide', defaultWeight: 1 },
            { name: 'indelRateScale', defaultWeight: 1 },
            { name: 'indelRSlide', defaultWeight: 1 },
        ],
    },
    {
        name: 'trait-ctmc', displayName: 'Lemey phylogeography trait CTMC', category: 'phylogeography', compositional: true,
        description: 'A discrete trait (e.g. sampling location) evolves down the tree under a reversible CTMC; ancestral-state reconstruction with optional BSSVS rate selection.',
        flagKey: 'traitCtmc', cliFlag: '--trait-ctmc', specType: 'traitCTMC',
        outputs: ['node-label'], requiresLeafAnnotations: ['phylogeography.deme'],
        optionKeys: ['traitCtmc', 'traitData', 'traitKind', 'traitBssvs'],
        parameters: [
            { name: 'trait.exch', semanticType: 'simplex', displayName: 'Exchangeabilities S', description: 'Symmetric exchangeability rates (Dirichlet).' },
            { name: 'trait.freq', semanticType: 'simplex', displayName: 'State frequencies φ', description: 'Stationary trait-state frequencies (Dirichlet).' },
            { name: 'trait.rate', semanticType: 'rate', displayName: 'Trait clock rate', description: 'Per-trait overall CTMC rate.' },
        ],
        operators: [
            { name: 'trait.exchMove', defaultWeight: 1 },
            { name: 'trait.freqMove', defaultWeight: 1 },
            { name: 'trait.rateSlide', defaultWeight: 1 },
            // trait.indicatorFlip is added only under --trait-bssvs (default weight 1 when present).
        ],
    },
    {
        name: 'ucln-clock', displayName: 'UCLN relaxed clock', category: 'clock', compositional: true,
        description: 'Uncorrelated-lognormal relaxed clock: per-branch rates i.i.d. lognormal(M, σ). The Mode-2 default clock.',
        flagKey: 'timeTree', cliFlag: '--time-tree', specType: 'uclnClock',
        outputs: ['node-quantity'], optionKeys: ['clockMean', 'clockSd'],
        parameters: [
            { name: 'tree.clockRates', semanticType: 'positive-real', displayName: 'Per-branch clock rates',
              description: 'System-owned per-branch substitution-rate multipliers (scored i.i.d. lognormal).' },
        ],
        operators: [],   // the per-branch rate moves are the system time-tree operators, not clock-term-owned
    },
    {
        name: 'strict-clock', displayName: 'Strict clock', category: 'clock', compositional: true,
        description: 'A single global substitution rate shared across all branches (the strict molecular clock).',
        flagKey: 'timeTree', cliFlag: '--time-tree', specType: 'strictClock',
        outputs: [], optionKeys: [],
        parameters: [], operators: [],
    },
    {
        name: 'exponential-branch-length', displayName: 'Exponential branch-length prior', category: 'tree-prior', compositional: true,
        description: 'Mode-1 branch-length prior: i.i.d. Exp(rate) per branch (a fixed-rate regulariser, not sampled).',
        flagKey: 'blPriorRate', cliFlag: '--bl-prior-rate', specType: 'exponentialBranchLength',
        outputs: [], optionKeys: ['blPriorRate'],
        parameters: [], operators: [],
    },
    {
        name: 'node-age-calibration', displayName: 'Node-age calibration', category: 'constraint', compositional: true,
        description: 'A prior on the age of the MRCA of a taxon set (the set is simultaneously constrained monophyletic).',
        flagKey: 'calibrate', cliFlag: '--calibrate', impliesTimeTree: true,
        outputs: [], optionKeys: ['calibrate'],
        parameters: [], operators: [],   // Mode-2 single-chain: reconstructed from the CLI flag, no codec (specType)
    },
    {
        name: 'monophyly-constraint', displayName: 'Monophyly constraint', category: 'constraint', compositional: true,
        description: 'Require a named taxon set to remain a clade throughout the run (enforced at proposal construction).',
        flagKey: 'constraint', cliFlag: '--constraint', impliesTimeTree: true,
        outputs: [], optionKeys: ['constraint'],
        parameters: [], operators: [],   // no codec (specType): a proposal-side support restriction, not a serialised term
    },
];

/**
 * The flat, panel-ready plugin list EvolPlans consumes.  Order = tree priors (incl. the default
 * coalescent) → likelihood factors → compositional terms, matching the BEAUti panel order
 * (Trees → Substitution/Indel → the compose-on-top modifiers).
 */
export function allPlugins(): PluginDescriptor[] {
    return [
        ...treePriorRegistry,
        defaultCoalescentDescriptor,
        ...factorPluginRegistry,
        ...compositionalDescriptors,
    ];
}
