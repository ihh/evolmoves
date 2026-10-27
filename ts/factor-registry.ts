/**
 * Likelihood-factor plugin registry — the `exclusiveGroup: 'substitution-factor'` and
 * `'indel-factor'` members.  A plugin may own the substitution-felsenstein factor, the
 * indel-pairhmm factor, or (MixDom / summed-out) both; at most one owner of each factor may be
 * active.  `checkFactorExclusivity` replaces the ~8 scattered, asymmetric, gap-prone
 * "mutually exclusive with X / Y / Z" lists in the CLI with one automatic check — so adding a
 * substitution plugin (codon site-ω, RASER, …) is a registry entry, not an edit to every
 * sibling's list.  See `doc/plans/plugin-registry.md`.
 */
import { PluginDescriptor } from './plugin-registry';

export interface FactorPluginDescriptor extends PluginDescriptor {
    cliFlag: string;
    ownsSubstitution?: boolean;   // owns the 'substitution-felsenstein' factor
    ownsIndel?: boolean;          // owns the 'indel-pairhmm' factor
    /**
     * HOW this owner supplies its factor — the one declarative bit two whole bug classes derive from
     * (see {@link deriveFactorComposition}).  Mandatory for every factor owner (drift-guarded).
     *
     *  - `'folded-composable'` — the owner FOLDS its parameters into `params.sub` (via
     *    `tkf92ParamsFromState`), and its structure leaves the rate axis free, so +Γ / +I compose on
     *    top and every consumer that reads `params.sub` sees the current generator.  **GTR only.**
     *  - `'folded-exclusive'` — folds into `params.sub` as above (so `params.sub` consumers are
     *    correct), but the owner supplies its OWN per-class structure, so a rate mixture on top is
     *    not expressible.  **C-mixture only.**
     *  - `'override-single-class'` — the owner installs a `likelihoodFactorOverrides` entry
     *    (`'substitution-felsenstein'` and/or `'indel-pairhmm'`) and computes that factor itself.
     *    `params.sub` / the base TKF92 pair HMM are then NOT the live model, which has two
     *    consequences every such owner shares, and which are therefore DERIVED, never hand-listed:
     *      (a) a +Γ / +I rate mixture folded into `params.sub` is silently IGNORED by the override ⇒
     *          `conflictsWith: ['gamma-rate-mixture','invariable-sites']`;
     *      (b) `sliceBranch` is blind to overrides — `sliceBranchMoveProposal` takes no `TargetConfig`
     *          at all and scores `makePeeledLogSub(history, params.sub, …) + computeLogIndel(…)`
     *          directly, then returns `kind:'gibbs', logHR: 0` (accept with probability one) ⇒ a
     *          WRONG STATIONARY LAW, not a rejected proposal ⇒ `disablesMoves: ['sliceBranch']`.
     */
    factorComposition?: 'folded-composable' | 'folded-exclusive' | 'override-single-class';
}

/**
 * Derive the two consequences of {@link FactorPluginDescriptor.factorComposition} onto every factor
 * descriptor, so neither is a hand-maintained per-plugin list that can drift.
 *
 * ★ THE BUG CLASS THIS CLOSES.  Both lists HAD drifted.  `conflictsWith` was declared by 10 of the 15
 * substitution-override owners and silently missing from `raser-persite`, `tkfdp`, `dynfield` and
 * `mixdom-sampled`, so e.g. `--sample-raser-persite --gamma 4` was ACCEPTED (exit 0) and ran with the
 * +Γ mixture silently ignored by the override — plus a free-wandering α in the trace.  `sliceBranch`
 * was zeroed only by the owners that happened to route through `FIXED_ALIGNMENT_DISABLED_MOVES`, so it
 * stayed LIVE (and, being Gibbs, accepted 100%) under `--sample-gy-omega`, `--sample-raser`,
 * `--sample-mutsel`, `--sample-mutsel-sites`, `--branch-omega`, `--mixdom`, `--sample-mixdom`,
 * `--summed-out-msa`, `--mixfrag` and `--sample-mixfrag`.  Reproduced on all of them.
 *
 * Both are now consequences of ONE declared bit, so a NEW factor owner cannot forget either.
 * Idempotent and union-based: a descriptor that already declares the value keeps it (so the 10
 * pre-existing `conflictsWith` declarations and Electric Monk's 13-move `disablesMoves` are unchanged,
 * byte-for-byte, in the dumped registry).
 */
function deriveFactorComposition(d: FactorPluginDescriptor): FactorPluginDescriptor {
    const union = <T extends string>(have: readonly T[] | undefined, add: readonly T[]): T[] | undefined => {
        const out: T[] = [...(have ?? [])];
        for (const x of add) if (!out.includes(x)) out.push(x);
        return out.length > 0 ? out : undefined;
    };
    const comp = d.factorComposition;
    // (a) An override NEVER sees a folded rate mixture; `folded-exclusive` carries its own class
    //     structure.  Only a SUBSTITUTION owner can clash with +Γ / +I (the rate mixture is a
    //     substitution-axis modifier), so an indel-only owner is untouched.
    const conflictsWith = d.ownsSubstitution && comp !== 'folded-composable'
        ? union(d.conflictsWith, ['gamma-rate-mixture', 'invariable-sites'])
        : d.conflictsWith;
    // (b) `sliceBranch` reads the BASE generator + the base `computeLogIndel`, so it is wrong for an
    //     override of EITHER factor (indel included: MixFrag's pair-HMM override is bypassed too).
    const disablesMoves = comp === 'override-single-class'
        ? union(d.disablesMoves, ['sliceBranch'])
        : d.disablesMoves;
    return { ...d, ...(conflictsWith ? { conflictsWith } : {}), ...(disablesMoves ? { disablesMoves } : {}) };
}

/** The likelihood-factor owners.  (GTR is the opt-in base substitution; the +Γ / +I modifiers
 *  compose with it and are NOT factor owners — see the CLI's cmixture-vs-gamma/invariable rule.) */
const factorPluginRegistryRaw: FactorPluginDescriptor[] = [
    {
        name: 'gtr', displayName: 'GTR', category: 'substitution', description: 'General time-reversible substitution.',
        factorComposition: 'folded-composable',
        flagKey: 'gtr', cliFlag: '--gtr', exclusiveGroup: 'substitution-factor', ownsSubstitution: true, specType: 'gtrBlockGibbs',
        outputs: ['scalar-posterior'],
        optionKeys: ['weightGtrFreq', 'weightGtrExch'],
        parameters: [
            { name: 'gtr.frequencies', semanticType: 'simplex', displayName: 'Equilibrium frequencies π', description: 'Stationary residue frequencies.' },
            { name: 'gtr.exchangeabilities', semanticType: 'simplex', displayName: 'Exchangeabilities', description: 'Symmetric exchangeability rates (weakly identified for protein — off by default).' },
        ],
        // freqBlockGibbs default 1, exchBlockGibbs default 0 (exchangeabilities weakly identified for protein).
        operators: [{ name: 'freqBlockGibbs', defaultWeight: 1 }, { name: 'exchBlockGibbs', defaultWeight: 0 }],
    },
    {
        name: 'c-mixture', displayName: 'Site-class mixture', category: 'substitution', description: 'Data-informed site-class substitution mixture.',
        factorComposition: 'folded-exclusive',
        flagKey: 'sampleCmixture', cliFlag: '--sample-cmixture', exclusiveGroup: 'substitution-factor', ownsSubstitution: true, specType: 'cMixtureBlockGibbs',
        // (M2) The site-class mixture supplies its OWN per-class among-site rate structure, so it is
        // mutually exclusive with +Γ / +I (which carry no exclusive group; gtr is already caught by the
        // shared substitution-factor group).  The CLI's opts-level check + validateSelection derive from this.
        conflictsWith: ['gamma-rate-mixture', 'invariable-sites'],
        outputs: ['site-label', 'scalar-posterior'],
        optionKeys: ['weightCmixtureWeights', 'weightCmixtureProfiles', 'weightCmixtureExch'],
        parameters: [
            { name: 'mix.frequencies', semanticType: 'simplex', displayName: 'Per-class frequencies', description: 'Per-class equilibrium frequencies.' },
            { name: 'mix.exchangeabilities', semanticType: 'simplex', displayName: 'Per-class exchangeabilities', description: 'Per-class exchangeability rates.' },
        ],
        operators: [{ name: 'mixWeightGibbs', defaultWeight: 1 }, { name: 'mixProfileGibbs', defaultWeight: 1 }, { name: 'mixExchGibbs', defaultWeight: 0 }],
    },
    {
        name: 'goldman-yang', displayName: 'Goldman-Yang M0 (Ka/Ks)', category: 'substitution', description: 'Codon dN/dS (ω) substitution.',
        factorComposition: 'override-single-class',
        flagKey: 'sampleGyOmega', cliFlag: '--sample-gy-omega', exclusiveGroup: 'substitution-factor', ownsSubstitution: true, specType: 'goldmanYangKaKs',
        // #90B — refuse +Γ/+I: this substitution factor single-classes a rate mixture in TS (its subOverride
        // ignores params.sub, where +Γ/+I fold as a blocky matrix), so engine_move_chain diverges (it folds
        // the mixture).  GTR (the one resident owner) folds +Γ correctly and keeps composing.  Both tiers refuse.
        conflictsWith: ['gamma-rate-mixture', 'invariable-sites'],
        alphabetKinds: ['codon'],   // (M9) 61-codon GY94 — codon data only
        outputs: ['scalar-posterior'],
        // `sampleGyKappa` (the boolean master, owned here so M1 clears it on deselect) + the two weights.
        optionKeys: ['sampleGyKappa', 'weightGyOmega', 'weightGyKappa'],
        // (M4) κ only samples when the master boolean --sample-gy-kappa is ALSO on; the weight alone
        // does nothing (kernel gates κ on sampleGyKappa, cli:1513).
        optionMasters: { weightGyKappa: 'sampleGyKappa' },
        parameters: [
            { name: 'codon.omega', semanticType: 'positive-real', displayName: 'dN/dS ratio ω', description: 'Nonsynonymous/synonymous substitution-rate ratio.' },
            { name: 'codon.kappa', semanticType: 'positive-real', displayName: 'Transition/transversion κ', description: 'Transition/transversion rate ratio (optional).' },
        ],
        operators: [{ name: 'omegaSlide', defaultWeight: 1 }, { name: 'kappaSlide', defaultWeight: 1 }],
    },
    {
        name: 'codon-site-omega', displayName: 'Codon site-ω selection mixture', category: 'substitution',
        factorComposition: 'override-single-class',
        description: 'Per-site dN/dS (ω) mixture over GY94 matrices — positive-selection detection (FUBAR/M8-style).',
        flagKey: 'sampleSiteOmega', cliFlag: '--sample-site-omega', exclusiveGroup: 'substitution-factor', ownsSubstitution: true, specType: 'codonSiteOmega',
        conflictsWith: ['gamma-rate-mixture', 'invariable-sites'], // #90B refuse override×(+Γ/+I): TS single-classes params.sub ⇒ engine diverges
        alphabetKinds: ['codon'],   // (M9) 61-codon GY94 grid — codon data only
        outputs: ['site-quantity', 'scalar-posterior'],
        parameters: [
            { name: 'siteOmega.weights', semanticType: 'simplex', displayName: 'ω-grid class weights', description: 'Mixture weights over the fixed ω grid (conjugate Dirichlet).' },
        ],
        operators: [{ name: 'siteOmega.reassignGibbs', defaultWeight: 1 }, { name: 'siteOmega.weightGibbs', defaultWeight: 1 }],
    },
    // v1 is the GLOBAL-ν covarion (one switching rate ν over m Γ rate classes ⇒ heterotachy);
    // per-site ν (the full RASER rate-shift report ⇒ site-quantity + node-label) is a named later increment.
    {
        name: 'raser', displayName: 'RASER covarion (heterotachy)', category: 'substitution',
        factorComposition: 'override-single-class',
        description: 'Covarion / heterotachy — a site’s substitution rate switches on and off along branches (across-lineage rate variation).',
        flagKey: 'sampleRaser', cliFlag: '--sample-raser', exclusiveGroup: 'substitution-factor', ownsSubstitution: true, specType: 'raser',
        conflictsWith: ['gamma-rate-mixture', 'invariable-sites'], // #90B refuse override×(+Γ/+I): TS single-classes params.sub ⇒ engine diverges (RASER's OWN --sample-raser-alpha is unaffected)
        outputs: ['scalar-posterior'],
        optionKeys: ['weightRaserNu', 'weightRaserAlpha'],
        parameters: [
            { name: 'raser.nu', semanticType: 'rate', displayName: 'Switching rate ν', description: 'Rate at which the hidden rate class switches along branches.' },
            { name: 'raser.gammaAlpha', semanticType: 'positive-real', displayName: 'Γ shape α', description: 'Shape of the Γ rate classes tensored with the switch (optional).' },
        ],
        operators: [{ name: 'nuSlide', defaultWeight: 1 }, { name: 'alphaSlide', defaultWeight: 1 }],
    },
    // Per-site RASER (increment 2): a per-column ν-grid mixture (FUBAR-style) + the shift-branch
    // report ⇒ per-site rate-shift detection (site-quantity) + which branches shift (node-label,
    // endpoint indicator) + the expected NUMBER of switches per branch (node-quantity, F2.13 full
    // Nielsen-2002 stochastic-mapping count).
    {
        name: 'raser-persite', displayName: 'RASER per-site rate shifts', category: 'substitution',
        factorComposition: 'override-single-class',
        description: 'Per-site covarion — detects which sites change substitution rate across the tree, and which branches the shift occurs on.',
        flagKey: 'sampleRaserPersite', cliFlag: '--sample-raser-persite', exclusiveGroup: 'substitution-factor', ownsSubstitution: true, specType: 'raserPerSite',
        outputs: ['site-quantity', 'node-label', 'node-quantity', 'scalar-posterior'],
        parameters: [
            { name: 'siteNu.weights', semanticType: 'simplex', displayName: 'ν-grid class weights', description: 'Mixture weights over the fixed ν grid (conjugate Dirichlet).' },
        ],
        operators: [{ name: 'siteNu.reassignGibbs', defaultWeight: 1 }, { name: 'siteNu.weightGibbs', defaultWeight: 1 }],
    },
    // Branch-site ω (F2.12 worked example): the PAML two-ratio branch model — a foreground clade
    // with its own dN/dS ω, a background ω for the rest (positive selection on specific lineages).
    {
        name: 'branch-omega', displayName: 'Branch-site ω (lineage selection)', category: 'substitution',
        factorComposition: 'override-single-class',
        description: 'Per-branch codon dN/dS (ω): a foreground clade under its own ω vs a background ω — detects positive selection on specific lineages (PAML branch test).',
        flagKey: 'branchOmega', cliFlag: '--branch-omega', exclusiveGroup: 'substitution-factor', ownsSubstitution: true, specType: 'branchOmega',
        conflictsWith: ['gamma-rate-mixture', 'invariable-sites'], // #90B refuse override×(+Γ/+I): TS single-classes params.sub ⇒ engine diverges
        alphabetKinds: ['codon'],   // (M9) 61-codon GY94 — codon data only
        outputs: ['scalar-posterior', 'node-label'],
        optionKeys: ['weightBranchOmega'],
        parameters: [
            { name: 'branchSub.classParams', semanticType: 'positive-real', displayName: 'Per-class ω (bg, fg)', description: 'Per-branch-class dN/dS ratios (length-C vector: background, foreground).' },
        ],
        operators: [{ name: 'omegaSlide0', defaultWeight: 1 }, { name: 'omegaSlide1', defaultWeight: 1 }],
    },
    {
        name: 'branch-site-omega', displayName: 'Branch-site ω (Yang-Nielsen model A)', category: 'substitution',
        factorComposition: 'override-single-class',
        description: 'Branch-site codon dN/dS: a 4-class site×branch mixture where a foreground clade may carry sites under positive selection (ω2>1) while the background stays purifying/neutral — per-site empirical-Bayes P(positive) (PAML branch-site test / model A).',
        flagKey: 'branchSiteOmega', cliFlag: '--branch-site-omega', exclusiveGroup: 'substitution-factor', ownsSubstitution: true, specType: 'branchSiteOmega',
        conflictsWith: ['gamma-rate-mixture', 'invariable-sites'], // #90B refuse override×(+Γ/+I): TS single-classes params.sub ⇒ engine diverges
        alphabetKinds: ['codon'],   // (M9) 61-codon GY94 — codon data only
        outputs: ['site-quantity', 'scalar-posterior', 'node-label'],
        optionKeys: ['weightBranchSiteOmega'],
        parameters: [
            { name: 'branchSite.omegas', semanticType: 'positive-real', displayName: 'ω pair (ω0, ω2)', description: 'Purifying ω0 and positive-selection ω2≥1.' },
            { name: 'branchSite.weights', semanticType: 'simplex', displayName: 'Site-class weights', description: 'Mixture weights over the 4 site-classes (conjugate Dirichlet).' },
        ],
        operators: [
            { name: 'branchSite.reassignGibbs', defaultWeight: 1 }, { name: 'branchSite.weightGibbs', defaultWeight: 1 },
            { name: 'omega0Slide', defaultWeight: 1 }, { name: 'omega2Slide', defaultWeight: 1 },
        ],
    },
    {
        name: 'mutsel', displayName: 'MutSel (mutation-selection codon model)', category: 'substitution',
        factorComposition: 'override-single-class',
        description: 'Mechanistic codon model — a nucleotide mutation matrix × amino-acid scaled fitnesses (Halpern-Bruno / Yang-Nielsen FMutSel): the substitution rate is the mutation rate times the mutation-selection fixation term, estimating per-amino-acid selective preferences.',
        flagKey: 'sampleMutsel', cliFlag: '--sample-mutsel', exclusiveGroup: 'substitution-factor', ownsSubstitution: true, specType: 'mutSel',
        conflictsWith: ['gamma-rate-mixture', 'invariable-sites'], // #90B refuse override×(+Γ/+I): TS single-classes params.sub ⇒ engine diverges
        alphabetKinds: ['codon'],   // (M9) 61-codon MutSel — codon data only
        outputs: ['scalar-posterior'],
        optionKeys: ['sampleMutselKappa', 'mutselKappa', 'mutselFitnessSd', 'mutselNucFreqs', 'mutselFitness', 'weightMutselFitness', 'weightMutselKappa'],
        optionMasters: { weightMutselKappa: 'sampleMutselKappa' },
        parameters: [
            { name: 'mutsel.fitness', semanticType: 'real', displayName: 'Amino-acid / codon scaled fitnesses F', description: 'Per-amino-acid (19 free) or per-codon (60 free) scaled selection coefficients, one reference pinned to 0.' },
            { name: 'mutsel.kappa', semanticType: 'positive-real', displayName: 'Mutation transition/transversion κ', description: 'Nucleotide-mutation transition/transversion rate ratio (optional).' },
        ],
        operators: [{ name: 'fitnessSlide', defaultWeight: 1 }, { name: 'kappaSlide', defaultWeight: 1 }],
    },
    {
        name: 'mutsel-sites', displayName: 'MutSel-CAT (site-heterogeneous fitness)', category: 'substitution',
        factorComposition: 'override-single-class',
        description: 'Site-heterogeneous mutation-selection codon model — each alignment column carries its own amino-acid fitness profile drawn from a shared mixture of K sampled profiles (the MutSel analogue of CAT; Rodrigue-Philippe-Lartillot). Per-column class assignment + conjugate mixture weights + per-class fitness slides, with a per-site empirical-Bayes profile readout.',
        flagKey: 'sampleMutselSites', cliFlag: '--sample-mutsel-sites', exclusiveGroup: 'substitution-factor', ownsSubstitution: true, specType: 'mutSelSites',
        conflictsWith: ['gamma-rate-mixture', 'invariable-sites'], // #90B refuse override×(+Γ/+I): TS single-classes params.sub ⇒ engine diverges
        alphabetKinds: ['codon'],   // (M9) 61-codon MutSel — codon data only
        outputs: ['site-quantity', 'scalar-posterior'],
        optionKeys: ['mutselSitesKappa', 'mutselSitesFitnessSd', 'mutselSitesConc', 'mutselSitesNucFreqs', 'weightMutselSitesFitness', 'weightMutselSitesReassign', 'weightMutselSitesWeights'],
        parameters: [
            { name: 'siteMutsel.fitness', semanticType: 'real', displayName: 'Per-class fitness profiles', description: 'K amino-acid scaled-fitness profiles (each 19 free, one reference pinned to 0).' },
            { name: 'siteMutsel.weights', semanticType: 'simplex', displayName: 'Profile-class weights', description: 'Mixture weights over the K fitness profiles (conjugate Dirichlet).' },
        ],
        operators: [
            { name: 'siteMutsel.reassignGibbs', defaultWeight: 1 }, { name: 'siteMutsel.weightGibbs', defaultWeight: 1 },
            { name: 'siteMutsel.fitnessSlide', defaultWeight: 1 },
        ],
    },
    {
        name: 'tkfdp', displayName: 'TKF-DP (Potts model)', category: 'substitution', description: 'Correlated-substitution model — alignment columns cluster into co-evolving groups, inferred jointly with the tree and alignment (pairwise column coupling).',
        factorComposition: 'override-single-class',
        flagKey: 'sampleTkfdp', cliFlag: '--sample-tkfdp', exclusiveGroup: 'substitution-factor', ownsSubstitution: true, specType: 'columnCRPCap2',
        intrinsicSampling: true,   // (M7) the reassign/Potts DP Gibbs sweeps are ALWAYS on — never "nothing sampled".
        // Structural hyperparameters (Potts prior σ_H, CRP α_z, reassign subsample) as sub-options;
        // topology co-sampling is a PROPOSAL move. K_c comes from the -m profile-mixture model (no flag).
        // The always-on reassign/Potts Gibbs sweeps are intrinsic (not exposed).
        optionKeys: ['tkfdpSigmaH', 'tkfdpAlphaz', 'tkfdpReassignSubsample', 'weightTkfdpTopology'],
        proposalMoveKeys: ['weightTkfdpTopology'],
        outputs: ['coupling-matrix'],
        parameters: [
            { name: 'potts.coupling', semanticType: 'real', displayName: 'Potts coupling', description: 'Pairwise column-coupling strength.' },
            { name: 'crp.alphaZ', semanticType: 'positive-real', displayName: 'CRP concentration α', description: 'Dirichlet-process concentration for the column partition.' },
        ],
        operators: [
            { name: 'cluster.reassignColumns', defaultWeight: 1 }, { name: 'cluster.pottsSlide', defaultWeight: 1 }, { name: 'cluster.alphaZSlice', defaultWeight: 1 },
        ],
    },
    {
        name: 'dynfield', displayName: 'TKF-DP (dynamic latent field)', category: 'substitution', description: 'Correlated-substitution model — co-evolving column groups via a latent field, capturing multi-column (not just pairwise) covariation.',
        factorComposition: 'override-single-class',
        flagKey: 'sampleDynfield', cliFlag: '--sample-dynfield', exclusiveGroup: 'substitution-factor', ownsSubstitution: true, specType: 'columnDynfield',
        intrinsicSampling: true,   // (M7) the archetype/π/ρ DP Gibbs sweeps are ALWAYS on — never "nothing sampled".
        // Structural hyperparameters (grid sizes, concentrations, Γ+I rate-axis knobs) render as
        // sub-options under the model; the opt-in --weight-* moves are toggles. The always-on Gibbs
        // sweeps that realise the DP are intrinsic (not exposed). NOTE: K_a (archetypes) has no flag —
        // it is derived as K_c·L — so it is not listed. weightDynfieldSplitMerge is a PROPOSAL move.
        optionKeys: [
            'dynfieldClasses', 'dynfieldFields', 'dynfieldAlphaz', 'dynfieldRhoChain',
            'dynfieldFieldRateBins', 'dynfieldFieldRateAlpha', 'dynfieldFieldRatePinv',
            'dynfieldSiteRateBins', 'dynfieldSiteRateAlpha', 'dynfieldSiteRatePinv',
            'weightDynfieldSplitMerge', 'weightDynfieldFieldRate', 'weightDynfieldSiteRate',
        ],
        proposalMoveKeys: ['weightDynfieldSplitMerge'],
        outputs: ['coupling-matrix'],
        parameters: [
            { name: 'dynfield.piArch', semanticType: 'simplex', displayName: 'Archetype stationaries', description: 'Shared vocabulary of archetype equilibrium distributions.' },
            { name: 'dynfield.rhoBetas', semanticType: 'real', displayName: 'Field flip-rate ρ', description: 'Latent-field switching-rate parameters.' },
        ],
        // The always-on conjugate Gibbs sweeps (weight 1) + the opt-in tempered/rate/split-merge moves (weight 0).
        operators: [
            { name: 'dynfield.archReassignGibbs', defaultWeight: 1 }, { name: 'dynfield.piClassGibbs', defaultWeight: 1 },
            { name: 'dynfield.rhoChainGibbs', defaultWeight: 1 }, { name: 'dynfield.rhoArchTsbGibbs', defaultWeight: 1 },
            { name: 'dynfield.siteClassGibbs', defaultWeight: 1 }, { name: 'dynfield.piArchBlockGibbs', defaultWeight: 1 },
            { name: 'dynfield.archSplitMerge', defaultWeight: 0 },
            { name: 'dynfield.fieldRateAlphaSlide', defaultWeight: 0 }, { name: 'dynfield.fieldRatePinvSlide', defaultWeight: 0 },
            { name: 'dynfield.siteRateAlphaSlide', defaultWeight: 0 }, { name: 'dynfield.siteRatePinvSlide', defaultWeight: 0 },
        ],
    },
    {
        name: 'partition-rate', displayName: 'Partitioned relative rates', category: 'substitution',
        factorComposition: 'override-single-class',
        description: 'Given-label category partition — the user supplies a per-column category (codon position, gene, structure) and each category gets its own relative substitution rate over a shared base model, OR (unlinked-gtr) its own full GTR model.',
        flagKey: 'partition', cliFlag: '--partition', exclusiveGroup: 'substitution-factor', ownsSubstitution: true, specType: 'partitionRate',
        conflictsWith: ['gamma-rate-mixture', 'invariable-sites'], // #90B refuse override×(+Γ/+I): TS single-classes params.sub ⇒ engine diverges (partition carries its own per-category rate)
        outputs: ['scalar-posterior'],
        optionKeys: ['partitionConc', 'partitionModel', 'partitionFreqConc', 'partitionExchConc', 'weightPartitionRate', 'weightPartitionFreq', 'weightPartitionExch'],
        parameters: [
            { name: 'partition.rates', semanticType: 'simplex', displayName: 'Per-category rate mass', description: 'Rate-mass simplex q (q_k = p_k·r_k); the per-category relative rate is r_k = q_k/p_k with Σ p_k r_k = 1.' },
            { name: 'partition.freqs', semanticType: 'simplex', displayName: 'Per-category frequencies', description: 'Under unlinked-gtr: each category’s own equilibrium frequencies π_k.' },
            { name: 'partition.exch', semanticType: 'simplex', displayName: 'Per-category exchangeabilities', description: 'Under unlinked-gtr: each category’s own GTR exchangeabilities ρ_k.' },
        ],
        operators: [
            { name: 'partition.rateSlide', defaultWeight: 1 },
            { name: 'partition.freqSlide', defaultWeight: 1 },
            { name: 'partition.exchSlide', defaultWeight: 1 },
        ],
    },
    {
        name: 'cat', displayName: 'CAT (PhyloBayes DP)', category: 'substitution', description: 'Dirichlet-process site-profile mixture.',
        factorComposition: 'override-single-class',
        flagKey: 'sampleCat', cliFlag: '--sample-cat', exclusiveGroup: 'substitution-factor', ownsSubstitution: true, specType: 'catPoisson',
        conflictsWith: ['gamma-rate-mixture', 'invariable-sites'], // #90B refuse override×(+Γ/+I): TS single-classes params.sub ⇒ engine diverges (CAT-Γ is a named future enhancement)
        outputs: ['site-label'],
        parameters: [
            { name: 'cat.profiles', semanticType: 'simplex', displayName: 'Per-class profiles', description: 'Per-class F81/Poisson equilibrium profiles.' },
            { name: 'cat.alphaZ', semanticType: 'positive-real', displayName: 'DP concentration α', description: 'Dirichlet-process concentration for the site-class partition.' },
        ],
        operators: [{ name: 'cat.reassignGibbs', defaultWeight: 1 }, { name: 'cat.profileSlide', defaultWeight: 1 }, { name: 'cat.alphaZSlice', defaultWeight: 1 }],
    },
    {
        name: 'mixdom', displayName: 'MixDom (mixture of TKF92 domains)', category: 'substitution', description: 'Domain-wise Phylo-HMM (owns substitution + indel).',
        factorComposition: 'override-single-class',
        flagKey: 'mixdom', cliFlag: '--mixdom', exclusiveGroup: 'substitution-factor', ownsSubstitution: true, ownsIndel: true, specType: 'mixdom',
        conflictsWith: ['gamma-rate-mixture', 'invariable-sites'], // #90B refuse override×(+Γ/+I): TS single-classes params.sub ⇒ engine diverges (MixDom owns both factors; per-domain rate structure)
        sampledFlagKey: 'sampleMixdom', sampledParamsLabel: 'the per-domain profiles (equilibria, exchangeabilities)',
        // (M3) MixDom owns BOTH the substitution and the indel factor, so the Indel panel must show a
        // note (not a silent-delete trap) that TKF92-vs-MixDom lives under Substitution.
        groupNotes: [{
            group: 'indel',
            whenActive: 'MixDom owns the indel factor (it is selected under Substitution).',
            always: 'MixDom supplies its own indel model — pick it under Substitution.',
        }],
        outputs: ['site-label'],
        parameters: [], operators: [],   // fixed-parameter domain HMM; the sampled variant is folded in via sampledFlagKey
    },
    {
        name: 'mixdom-sampled', displayName: 'MixDom (sampled)', category: 'substitution', description: 'MixDom with resampled parameters.',
        factorComposition: 'override-single-class',
        variantOf: 'mixdom',   // the sampled sibling — folded into MixDom's "sample its parameters" toggle (hidden from UI radios)
        flagKey: 'sampleMixdom', cliFlag: '--sample-mixdom', exclusiveGroup: 'substitution-factor', ownsSubstitution: true, ownsIndel: true, specType: 'mixdomTrain',
        outputs: ['site-label'],
        parameters: [
            { name: 'mixdom.freq', semanticType: 'simplex', displayName: 'Per-domain frequencies', description: 'Per-domain equilibrium frequencies.' },
            { name: 'mixdom.exch', semanticType: 'simplex', displayName: 'Per-domain exchangeabilities', description: 'Per-domain exchangeability rates.' },
        ],
        operators: [
            { name: 'mixdomFreqGibbs', defaultWeight: 1 }, { name: 'mixdomExchGibbs', defaultWeight: 1 },
            { name: 'mixdomKappaMainGibbs', defaultWeight: 1 }, { name: 'mixdomNuGibbs', defaultWeight: 1 },
            { name: 'mixdomIndelKappaSlide', defaultWeight: 1 },
        ],
    },
    {
        name: 'electric-monk', displayName: 'Fixed alignment', category: 'indel',
        factorComposition: 'override-single-class',
        description: 'Hold the input alignment fixed and IGNORE the indel part of the likelihood: gaps are treated as missing data and the indel model is switched OFF, so the likelihood is pure Felsenstein substitution over the fixed columns (a BEAST / RAxML / IQ-TREE-style fixed-alignment run). The tree and substitution parameters are still sampled; the alignment is not. Composes with any substitution model.',
        flagKey: 'electricMonk', cliFlag: '--electric-monk', exclusiveGroup: 'indel-factor', ownsIndel: true, specType: 'electricMonk',
        // The two declarative descriptor seams (consumed generically — no per-plugin `if`):
        //  - ingest gaps as MISSING DATA (wildcard leaves) ⇒ gap-free rectangular alignment (build-run.ts);
        //  - zero the re-aligning + realigning-topology moves, keep tree-search + branch-length + subst
        //    moves (run-analysis.ts).  The list MUST equal `ELECTRIC_MONK_DISABLED_MOVES` (mcmc-runner.ts),
        //    which is effect-class-derived so a new realigning move is auto-caught (pinned by the membership
        //    test); it is spelled out here (declaratively, per the descriptor pattern) since factor-registry
        //    is browser-safe and cannot import the heavy runner closure.
        ingestGapsAsMissing: true,
        disablesMoves: [
            'alignSubtree', 'alignBranch', 'alignNode', 'alignBranchFull', 'alignNodeFull',
            'pruneGraftAlign', 'nniAlign', 'slideNodeAlign', 'reattachMtm', 'batchReattach',
            'tkfdpTopology', 'timeValidSlideMtm', 'sliceBranch',
        ],
        // A pure indel-factor override (constant logIndel=0); no own sampled parameters/operators.
        parameters: [], operators: [],
    },
    {
        name: 'summed-out', displayName: 'Marginalise indels; sample ancestral sequences', category: 'indel',
        factorComposition: 'override-single-class',
        description: 'Experimental / reference indel scheme — marginalises over the alignment (indels), carrying ancestral sequences as a normalised nuisance. A research target, not a general ancestral-sequence reconstruction method.',
        experimental: true,   // (M11) a reference / research seam — surfaced behind the Advanced / experimental disclosure.
        flagKey: 'summedOutMsa', cliFlag: '--summed-out-msa', exclusiveGroup: 'indel-factor', ownsIndel: true,
        // No codec (specType): a free-branch-lengths target, reconstructed from CLI flags.  Ancestral resample is a system move.
        // It owns the indel-pairhmm factor (marginalises indels; samples ancestral sequences), so it lives in the
        // Indel menu, mutually exclusive with the other indel-factor owners (MixFrag / MixDom).
        parameters: [], operators: [],
    },
    {
        name: 'mixfrag', displayName: 'MixFrag (TKF92 with geometric mixture on fragment lengths)', category: 'indel', description: 'Fragment-mixture indel model.',
        factorComposition: 'override-single-class',
        flagKey: 'mixfrag', cliFlag: '--mixfrag', exclusiveGroup: 'indel-factor', ownsIndel: true, specType: 'mixfrag',
        sampledFlagKey: 'sampleMixfrag', sampledParamsLabel: 'the fragtype mixture (extension, weights)',
        parameters: [], operators: [],   // fixed-parameter fragment mixture; the sampled variant is folded in via sampledFlagKey
    },
    {
        name: 'mixfrag-sampled', displayName: 'MixFrag (sampled)', category: 'indel', description: 'MixFrag with resampled parameters.',
        factorComposition: 'override-single-class',
        variantOf: 'mixfrag',   // the sampled sibling — folded into MixFrag's "sample its parameters" toggle (hidden from UI radios)
        flagKey: 'sampleMixfrag', cliFlag: '--sample-mixfrag', exclusiveGroup: 'indel-factor', ownsIndel: true, specType: 'mixfragSampling',
        parameters: [
            { name: 'mixfrag.ext', semanticType: 'probability', displayName: 'Fragment extension', description: 'Per-fragtype extension probability.' },
            { name: 'mixfrag.weights', semanticType: 'simplex', displayName: 'Fragtype weights', description: 'Mixture weights over fragment types.' },
        ],
        operators: [{ name: 'mixfragExtSlide', defaultWeight: 1 }, { name: 'mixfragWeightSlide', defaultWeight: 1 }, { name: 'indelRSlide', defaultWeight: 1 }],
    },
];

/** The factor owners, with every {@link factorComposition} consequence derived (see
 *  {@link deriveFactorComposition}).  This — not the raw literal — is what every consumer, the
 *  `plugin_descriptors.json` dump and the EvolBrew UI read. */
export const factorPluginRegistry: FactorPluginDescriptor[] = factorPluginRegistryRaw.map(deriveFactorComposition);

/**
 * Back-compat alias: `--beast-mode` (the original name for the Electric Monk fixed-alignment
 * profile — F1.7) selects the SAME plugin as `--electric-monk`.  Normalise the alias onto the
 * canonical `electricMonk` opts key so the descriptor's `flagKey`, `checkFactorExclusivity`, and
 * every declarative consumer (ingest, move-disable, term registration) see it — and so pre-refactor
 * manifests that carry `beastMode: true` in their options keep working unchanged.  Idempotent; call
 * it once, early, on any path (CLI, manifest launch, in-browser build-run) that reads these flags.
 */
export function normalizeElectricMonkAlias(opts: Record<string, unknown>): void {
    if (opts.beastMode) opts.electricMonk = true;
}

/** Whether any ACTIVE plugin requests gaps-as-missing ingest (currently only Electric Monk).  The
 *  ONE generic consumer of {@link PluginDescriptor.ingestGapsAsMissing} — no per-plugin `if`.
 *  Alias-aware (normalises `--beast-mode` first). */
export function ingestGapsAsMissingActive(opts: Record<string, unknown>): boolean {
    normalizeElectricMonkAlias(opts);
    return factorPluginRegistry.some((p) => p.ingestGapsAsMissing && (opts as Record<string, unknown>)[p.flagKey]);
}

/** Reject (exit 1) if two owners of the same likelihood factor are active — the single-owner
 *  contract for the 'substitution-felsenstein' / 'indel-pairhmm' factors.  A superset of the old
 *  scattered checks (it also closes their latent gaps, e.g. `--summed-out-msa --sample-cat`). */
export function checkFactorExclusivity(opts: any): void {
    normalizeElectricMonkAlias(opts);
    const subOwners = factorPluginRegistry.filter(p => p.ownsSubstitution && opts[p.flagKey]);
    if (subOwners.length > 1) {
        process.stderr.write(`Error: ${subOwners.map(p => p.cliFlag).join(' / ')} each own the substitution-felsenstein likelihood factor; choose one.\n`);
        process.exit(1);
    }
    const indelOwners = factorPluginRegistry.filter(p => p.ownsIndel && opts[p.flagKey]);
    if (indelOwners.length > 1) {
        process.stderr.write(`Error: ${indelOwners.map(p => p.cliFlag).join(' / ')} each own the indel-pairhmm likelihood factor; choose one.\n`);
        process.exit(1);
    }
    // F1.7 Electric Monk turns the indel model OFF (its `indel-pairhmm` override is a constant 0),
    // so the base TKF92 indel RATES are irrelevant — refuse the contradictory `--sample-indel`.
    // (This differs from MixFrag, which owns the indel factor but still USES λ/μ, so it composes
    // with `--sample-indel`.  `--sample-indel` is a base-rate-sampling toggle, not a factor owner,
    // so it is not caught by the single-owner check above.)
    if (opts.electricMonk && opts.sampleIndel) {
        process.stderr.write('Error: --electric-monk turns the indel model off, so there are no indel rates to sample; drop --sample-indel.\n');
        process.exit(1);
    }
}
