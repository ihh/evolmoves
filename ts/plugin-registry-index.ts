/**
 * Plugin-registry INDEX — the single `allPlugins()` aggregator that EvolBrew reads (via the
 * emitted `registry.json`, see `scripts/emit-registry.ts`).  It unions the three descriptor
 * sources into one flat, panel-ready list:
 *
 *   1. `treePriorRegistry`      — the `exclusiveGroup: 'tree-prior'` members (Yule, BD, FBD,
 *                                 BDSKY, …) plus the DEFAULT constant-size coalescent below.
 *   2. `factorPluginRegistry`   — the `exclusiveGroup: 'substitution-factor' | 'indel-factor'`
 *                                 members (GTR, CAT, MixDom, Goldman-Yang, RASER, MixFrag, …).
 *   3. `compositionalDescriptors` — the NON-exclusive, freely-composable terms (+Γ, +I, indel
 *                                 rates, trait CTMC, clocks, calibration, monophyly, exp-bl):
 *                                 `compositional: true`, so EvolBrew renders them as checkboxes.
 *
 * This module is PLATFORM-AGNOSTIC and browser-safe (it imports only the descriptor arrays +
 * the pure `plugin-registry` types — no `fs`, no term factories).  Adding a plugin's UI/export
 * metadata is a descriptor entry here or in one of the two registries, never per-panel UI code.
 *
 * See `doc/archive/evolbrew-execution-plan.md` §0C.
 */
import { PluginDescriptor, OutputType, REGISTRY_SCHEMA_VERSION } from './plugin-registry';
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
    name: 'constant-coalescent', displayName: 'Constant-size coalescent', category: 'tree-prior',
    description: 'The default genealogy prior for a dated (time-calibrated) tree: a constant effective population size Ne (Kingman / serial coalescent).',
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
 * The freely-composable (non-exclusive) plugins — each renders as a CHECKBOX in EvolBrew and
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
        name: 'trait-ctmc', displayName: 'Lemey phylogeography trait CTMC', category: 'phylogeography', compositional: true, exclusiveGroups: ['phylogeography'],
        description: 'A discrete trait (e.g. sampling location) evolves down the tree under a reversible CTMC; ancestral-state reconstruction with optional BSSVS rate selection.',
        flagKey: 'traitCtmc', cliFlag: '--trait-ctmc', specType: 'traitCTMC',
        outputs: ['node-label'], requiresLeafAnnotations: ['phylogeography.deme'],
        optionKeys: ['traitCtmc', 'traitData', 'traitKind', 'traitBssvs'],
        // The trait-CTMC (a trait-LIKELIHOOD factor) COMPOSES with the MASCO structured-coalescent
        // genealogy prior — they own different factors — as long as they read DISTINCT annotation
        // kinds (--trait-kind ≠ MASCO's phylogeography.deme; the CLI enforces this when both are on).
        // (M8) --trait-data (each leaf's trait state) is REQUIRED for the run (CLI refuses without it).
        requiredOptionKeys: ['traitData'],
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
        name: 'ucln-clock', displayName: 'UCLN relaxed clock', category: 'clock', compositional: true, exclusiveGroups: ['clock'],
        requiresGroup: 'tree-prior',   // (M5) a molecular clock needs an active dated tree prior.
        description: 'Uncorrelated-lognormal relaxed clock: per-branch rates i.i.d. lognormal(M, σ). The default molecular clock for a dated tree.',
        flagKey: 'timeTree', cliFlag: '--time-tree', specType: 'uclnClock',
        outputs: ['node-quantity'], optionKeys: ['clockMean', 'clockSd'],
        parameters: [
            { name: 'tree.clockRates', semanticType: 'positive-real', displayName: 'Per-branch clock rates',
              description: 'System-owned per-branch substitution-rate multipliers (scored i.i.d. lognormal).' },
        ],
        operators: [],   // the per-branch rate moves are the system time-tree operators, not clock-term-owned
    },
    {
        name: 'strict-clock', displayName: 'Strict clock', category: 'clock', compositional: true, exclusiveGroups: ['clock'],
        requiresGroup: 'tree-prior',   // (M5) a molecular clock needs an active dated tree prior.
        description: 'A single global substitution rate shared across all branches (the strict molecular clock).',
        flagKey: 'strictClock', cliFlag: '--strict-clock', impliesTimeTree: true, specType: 'strictClock',
        outputs: [], optionKeys: [],
        parameters: [], operators: [],
    },
    {
        name: 'exponential-branch-length', displayName: 'Exponential branch-length prior', category: 'tree-prior', compositional: true,
        description: 'Free-branch-length prior: i.i.d. Exp(rate) per branch (a fixed-rate regulariser, not sampled).',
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

/** Display-priority order within each panel (most important first) — a roadmap-ish importance
 *  ranking.  Names not listed sort to the bottom (priority 0). */
const PLUGIN_PRIORITY: string[] = [
    // tree priors
    'constant-coalescent', 'yule-tree-prior', 'birth-death-tree-prior', 'fbd-tree-prior',
    'bdsky-tree-prior', 'growth-coalescent-exp-tree-prior', 'growth-coalescent-logistic-tree-prior',
    'bdsir-tree-prior', 'phydyn-tree-prior', 'bdmm-tree-prior', 'masco-tree-prior',
    // substitution factors
    'gtr', 'c-mixture', 'cat', 'goldman-yang', 'codon-site-omega', 'branch-omega', 'branch-site-omega',
    'raser', 'raser-persite', 'tkfdp', 'dynfield', 'mixdom', 'mixdom-sampled',
    // indel factors
    'mixfrag', 'mixfrag-sampled', 'summed-out',
    // compositional
    'gamma-rate-mixture', 'invariable-sites', 'indel-rates', 'ucln-clock', 'strict-clock',
    'node-age-calibration', 'monophyly-constraint', 'trait-ctmc', 'exponential-branch-length',
];

/** A hyperlinked citation → the real article page: a numeric `id` is a PubMed PMID, anything else a
 *  DOI.  PMIDs/DOIs were resolved + title-verified against NCBI/Crossref (not guessed). */
const cite = (label: string, id: string) =>
    `[${label}](${/^\d+$/.test(id) ? `https://pubmed.ncbi.nlm.nih.gov/${id}/` : `https://doi.org/${id}`})`;

/** Self-documentation (Markdown) shown in the Selected-model panel when a plugin is chosen. */
const PLUGIN_DOCS: Record<string, string> = {
    // --- tree priors ---
    'constant-coalescent': `The neutral **coalescent** under a constant effective population size *Ne* — the standard neutral genealogy prior. ${cite('Kingman (1982)', '10.1016/0304-4149(82)90011-4')}.`,
    'yule-tree-prior': `**Pure-birth** diversification: every lineage splits at a constant rate λ, no extinction. ${cite('Yule (1925)', '10.2307/2341419')}.`,
    'birth-death-tree-prior': `Constant-rate **birth–death**: speciation λ and extinction μ, with present-day sampling. ${cite('Nee et al. (1994)', '7938201')}; ${cite('Stadler (2009)', '10.1016/j.jtbi.2009.07.018')}.`,
    'fbd-tree-prior': `**Fossilised birth–death**: serial sampling through time at rate ψ (fossils / dated genomes). ${cite('Stadler (2010)', '20851708')}; ${cite('Heath et al. (2014)', '25009181')}.`,
    'bdsky-tree-prior': `**Birth–death skyline** — the piecewise-constant genomic-epidemiology estimator of *R_e(t)*. ${cite('Stadler et al. (2013)', '23248286')}.`,
    'bdsir-tree-prior': `**Birth–death SIR**: R_e(t) driven by a deterministic SIR epidemic — recovers R₀, N, prevalence. ${cite('Kühnert et al. (2014)', '24573331')}.`,
    'phydyn-tree-prior': `**PhyDyn** — the ODE-structured SIR *coalescent* (Volz): Ne(t)=I²/2f from a deterministic SIR. ${cite('Volz (2012)', '22042576')}.`,
    'growth-coalescent-exp-tree-prior': `**Exponential-growth coalescent**: Ne(t)=Ne₀·e^(−g·t) — read a growth rate off dated genomes. ${cite('Griffiths & Tavaré (1994)', '7800710')}.`,
    'growth-coalescent-logistic-tree-prior': `**Logistic-growth coalescent**: a saturating population (present size N₀, capacity K, rate g). ${cite('Pybus et al. (2000)', '10.1126/science.1058321')}.`,
    'bdmm-tree-prior': `**BDMM** — multi-type birth–death-migration: per-type R_e + between-type migration (structured epidemics). ${cite('Kühnert et al. (2016)', '27189573')}.`,
    'masco-tree-prior': `**MASCOT** — the structured (multi-deme) coalescent with migration, marginalised over lineage demes. ${cite('Müller et al. (2017)', '28666382')}.`,
    // --- substitution factors ---
    'gtr': `**General time-reversible** substitution — the standard nucleotide/amino-acid reversible model. Tavaré (1986); ${cite('Lanave et al. (1984)', '10.1007/BF02101990')}.`,
    'c-mixture': `A data-informed **site-class mixture** of reversible substitution matrices.`,
    'cat': `**CAT** (PhyloBayes) — a Dirichlet-process mixture of site-specific equilibrium profiles. ${cite('Lartillot & Philippe (2004)', '15014145')}.`,
    'goldman-yang': `**Goldman–Yang M0** codon model — a single genome-wide dN/dS ratio ω. ${cite('Goldman & Yang (1994)', '7968486')}.`,
    'codon-site-omega': `**Per-site** dN/dS: detect positively-selected sites (FUBAR-style empirical Bayes). ${cite('Murrell et al. (2013)', '23420840')}.`,
    'branch-omega': `The PAML **two-ratio branch** model — a foreground clade with its own ω (lineage-specific selection). ${cite('Yang & Nielsen (1998)', '9541535')}.`,
    'branch-site-omega': `**Branch-site model A** — site×branch positive selection on a foreground clade. ${cite('Zhang, Nielsen & Yang (2005)', '16107592')}.`,
    'raser': `**Covarion / SSRV** heterotachy — a hidden rate class switches along branches at rate ν. ${cite('Tuffley & Steel (1998)', '9401352')}; ${cite('Penn et al. (2008)', '10.1371/journal.pcbi.1000214')}.`,
    'raser-persite': `**RASER per-site** rate-shift detection + a shift-branch report. ${cite('Penn et al. (2008)', '10.1371/journal.pcbi.1000214')}.`,
    'tkfdp': `The EvolMoves **TKF-DP** correlated-substitution model — alignment columns cluster into co-evolving groups (pairwise coupling) over the TKF92 indel process. ${cite('Thorne, Kishino & Felsenstein (1992)', '1556741')}.`,
    'dynfield': `The EvolMoves **TKF-DP dynamic latent field** — an exact polynomial model of column co-evolution (multi-column groups, beyond pairwise) over the TKF92 process.`,
    'mixdom': `A domain-wise **phylo-HMM**: the alignment is a mixture over evolutionary domains, each its own substitution+indel regime.`,
    'mixdom-sampled': `Domain-wise phylo-HMM (as *MixDom*) with its per-domain parameters **co-sampled** during MCMC.`,
    // --- indel factors ---
    'mixfrag': `**MixFrag** — a fragment-mixture (phase-type geometric) indel model generalising TKF92 fragments.`,
    'mixfrag-sampled': `MixFrag with its fragment parameters (extension, fragtype weights) **co-sampled** during MCMC.`,
    'summed-out': `An **experimental / reference** indel scheme — the alignment (indels) is marginalised out, with ancestral sequences carried as a normalised nuisance. A research target, not a general ancestral-sequence reconstruction method.`,
    // --- compositional ---
    'gamma-rate-mixture': `**+Γ** among-site rate variation — a K-category discretised gamma. ${cite('Yang (1994)', '7932792')}.`,
    'invariable-sites': `**+I** — an invariable-sites class (a fraction of columns evolve at rate zero).`,
    'indel-rates': `Resample the **TKF92** insertion/deletion rates λ, μ and fragment-extension r. ${cite('Thorne, Kishino & Felsenstein (1992)', '1556741')}.`,
    'ucln-clock': `**UCLN** uncorrelated-lognormal relaxed clock — per-branch rates i.i.d. lognormal. ${cite('Drummond et al. (2006)', '10.1371/journal.pbio.0040088')}.`,
    'strict-clock': `A **strict molecular clock** — one global substitution rate across all branches. ${cite('Zuckerkandl & Pauling (1965)', '10.1016/b978-1-4832-2734-4.50017-6')}.`,
    'node-age-calibration': `A **node-age calibration** prior on the MRCA of a taxon set (which is held monophyletic). ${cite('Yang & Rannala (2006)', '16177230')}.`,
    'monophyly-constraint': `Force a named taxon set to remain a **clade** throughout the run.`,
    'trait-ctmc': `**Bayesian phylogeography** — a discrete trait (e.g. location) evolves under a reversible CTMC; ancestral reconstruction + BSSVS. ${cite('Lemey et al. (2009)', '19779555')}.`,
    'exponential-branch-length': `A free-branch-length i.i.d. **Exp(rate)** per-branch prior (a regulariser).`,
};

/** The DEFAULT models that apply when no plugin claims a factor — documented (Markdown + citation)
 *  in the Selected-model panel so the base chain is never a mystery.  `substitution` shows when no
 *  substitution factor is active; `indel` when no indel factor is active. */
export const BASE_MODELS = {
    substitution: {
        label: 'Base substitution model',
        doc: `Felsenstein pruning under a fixed substitution matrix — your \`-m\` model (e.g. **LG08** for proteins) or a built-in model for the chosen or auto-detected alphabet. Its rates are the fixed *proposal*; **promote** it in **Parameters — what to sample** (GTR for nucleotide/empirical models, Goldman–Yang ω for codons) to infer them as a sampled *target*. ${cite('Le & Gascuel (2008)', '18367465')}; ${cite('Felsenstein (1981)', '7288891')}.`,
    },
    indel: {
        label: 'TKF92 indels',
        doc: `The **TKF92** long-indel model — insertions/deletions of geometric-length fragments (the GGI approximation EvolBrew samples). Its rates λ, μ, r are *held fixed* by default; enable them under **Parameters — what to sample → TKF92 (base indel)** to co-sample, then pick which of λ/μ, rate, and r to infer. ${cite('Thorne, Kishino & Felsenstein (1992)', '1556741')}.`,
    },
};

/** Per-plugin, per-output MEANINGS — what each output represents for THIS model (falls back to the
 *  generic OUTPUT_TYPE_TABLE description when a plugin omits one). */
const PLUGIN_OUTPUT_DOCS: Record<string, Partial<Record<OutputType, string>>> = {
    // tree priors
    'constant-coalescent': { 'timed-tree': 'The dated genealogy + effective population size Ne.' },
    'yule-tree-prior': { 'timed-tree': 'The dated tree + birth rate λ.' },
    'birth-death-tree-prior': { 'timed-tree': 'The dated tree + net diversification and turnover.' },
    'fbd-tree-prior': { 'timed-tree': 'The dated tree (with serial/fossil tips) + diversification + sampling rate ψ.' },
    'bdsky-tree-prior': { 'trajectory': 'Effective reproduction number R_e(t) through time.' },
    'bdsir-tree-prior': { 'trajectory': 'R_e(t), prevalence I(t) and susceptibles S(t) from the SIR solve.' },
    'phydyn-tree-prior': { 'trajectory': 'Prevalence I(t) / effective size Ne(t) from the SIR coalescent.' },
    'growth-coalescent-exp-tree-prior': { 'trajectory': 'Effective population size Ne(t) = Ne₀·e^(−g·t).' },
    'growth-coalescent-logistic-tree-prior': { 'trajectory': 'Logistic effective population size Ne(t).' },
    'bdmm-tree-prior': { 'trajectory': 'Per-type effective reproduction number R_e(t).', 'node-label': 'Ancestral type / deme at each node.', 'scalar-posterior': 'Per-type R_e, migration rates.' },
    'masco-tree-prior': { 'node-label': 'Ancestral deme (geographic state) at each node.' },
    // substitution factors
    'gtr': { 'scalar-posterior': 'Equilibrium frequencies π and exchangeability rates.' },
    'c-mixture': { 'site-label': 'Per-site substitution-class assignment.', 'scalar-posterior': 'Per-class frequencies / exchangeabilities.' },
    'cat': { 'site-label': 'Per-site CAT profile-class assignment.' },
    'goldman-yang': { 'scalar-posterior': 'Genome-wide dN/dS ratio ω (and κ).' },
    'codon-site-omega': { 'site-quantity': 'Per-site dN/dS (ω) posterior — positive-selection signal.', 'scalar-posterior': 'ω-grid class weights.' },
    'branch-omega': { 'scalar-posterior': 'Foreground vs background dN/dS (ω).', 'node-label': 'Foreground vs background branch assignment.' },
    'branch-site-omega': { 'site-quantity': 'Per-site P(positive selection) on the foreground clade.', 'scalar-posterior': 'ω₀, ω₂ and site-class weights.', 'node-label': 'Foreground-clade membership per branch.' },
    'raser': { 'scalar-posterior': 'Switching rate ν (heterotachy strength).' },
    'raser-persite': { 'site-quantity': 'Per-site rate-shift propensity (P(ν>0)).', 'node-label': 'The branches on which a site’s rate shifts.', 'node-quantity': 'Expected number of rate switches per branch (Nielsen-2002 stochastic-mapping count).', 'scalar-posterior': 'ν-grid class weights.' },
    'tkfdp': { 'coupling-matrix': 'Column×column co-evolution coupling (pairwise).' },
    'dynfield': { 'coupling-matrix': 'Column×column co-evolution coupling (latent field).' },
    'cat-poisson': {},
    'mixdom': { 'site-label': 'Per-column evolutionary-domain assignment.' },
    'mixdom-sampled': { 'site-label': 'Per-column evolutionary-domain assignment.' },
    // compositional
    'gamma-rate-mixture': { 'scalar-posterior': 'Γ shape α (among-site rate heterogeneity).' },
    'invariable-sites': { 'scalar-posterior': 'Invariable-sites fraction p_inv.' },
    'indel-rates': { 'scalar-posterior': 'TKF92 indel rates λ, μ and fragment-extension r.' },
    'ucln-clock': { 'node-quantity': 'Per-branch substitution rate (relaxed clock).' },
    'trait-ctmc': { 'node-label': 'Ancestral trait (e.g. sampling location) at each node.' },
    'mixfrag-sampled': { 'scalar-posterior': 'MixFrag fragment-extension + fragtype weights.' },
};

/**
 * The flat, panel-ready plugin list EvolBrew consumes, each enriched with a display `priority`
 * (roadmap-ish importance), a `doc` (self-documenting Markdown + citation), and per-output meanings
 * (`outputDocs`).  Order = tree priors (incl. the default coalescent) → likelihood factors →
 * compositional terms.
 */
export function allPlugins(): PluginDescriptor[] {
    const raw = [
        ...treePriorRegistry,
        defaultCoalescentDescriptor,
        ...factorPluginRegistry,
        ...compositionalDescriptors,
    ];
    return raw.map((p) => {
        const idx = PLUGIN_PRIORITY.indexOf(p.name);
        return {
            ...p,
            priority: p.priority ?? (idx >= 0 ? PLUGIN_PRIORITY.length - idx : 0),
            doc: p.doc ?? PLUGIN_DOCS[p.name],
            outputDocs: p.outputDocs ?? PLUGIN_OUTPUT_DOCS[p.name],
        };
    });
}
