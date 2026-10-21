/**
 * Tree-prior registry — the `exclusiveGroup: 'tree-prior'` members, each a `PluginDescriptor`
 * plus a lazy `build` (does the dynamic import + term construction, verbatim from the old CLI
 * if/else) and the "implies --time-tree" message.  The CLI iterates this to enforce single-
 * ownership, imply Mode 2, and construct the genealogy prior — replacing the per-prior
 * mutual-exclusion + construction branches.  Adding a tree prior is now a descriptor here, not
 * scattered CLI edits.  (The panmictic coalescent is the default — NOT a member of this group.)
 *
 * See `doc/plans/plugin-registry.md`.
 */
import { PluginDescriptor } from '../plugin-registry';
import { LogTargetTerm } from '../priors';
import type { LogTargetTermSpec } from '../term-codec';

/** Context the `build` functions may need beyond the raw options (MASCO demes / BDMM types). */
export interface TreePriorContext {
    mascoDemes?: string[];
    bdmmTypes?: string[];
    seirPhydynDemes?: string[];
}

export interface TreePriorDescriptor extends PluginDescriptor {
    /** The "--x implies --time-tree (Mode 2): …" line printed when the flag is set. */
    impliesTimeTreeMessage: string;
    build: (opts: any, ctx: TreePriorContext) => Promise<LogTargetTerm>;
    /** Plain-data term-codec spec for the worker boundary (`--time-tree --replica
     *  --rung-concurrency > 1`) — the SAME resolved factory opts `build` passes, wrapped as a
     *  {@link LogTargetTermSpec}.  `buildTerm(buildSpec(opts, ctx))` must equal `build(opts, ctx)`
     *  (pinned by the drift-guard test).  Absent ⇒ the prior CANNOT cross the worker boundary (the
     *  STRUCTURED priors — BDMM/MASCO/SEIR-PhyDyn — omit it pending the leaf-annotation channel), so
     *  the CLI keeps that prior on the serial rung path. */
    buildSpec?: (opts: any, ctx: TreePriorContext) => LogTargetTermSpec;
}

// Undefined-safe coercion: a missing opt falls through to the TERM's own default (so a
// descriptor is buildable from partial opts — EvolBrew / tests — not just the CLI where
// options-spec always supplies defaults).  With a real value the behaviour is parseFloat/parseInt.
const num = (v: any): number | undefined => (v === undefined || v === null || v === '') ? undefined : parseFloat(v);
const int = (v: any): number | undefined => (v === undefined || v === null || v === '') ? undefined : parseInt(v, 10);

export const treePriorRegistry: TreePriorDescriptor[] = [
    {
        name: 'yule-tree-prior', displayName: 'Yule (pure-birth)', category: 'tree-prior',
        description: 'Pure-birth diversification prior.', flagKey: 'yule', cliFlag: '--yule',
        exclusiveGroup: 'tree-prior', impliesTimeTree: true, specType: 'yule', outputs: ['timed-tree'],
        optionKeys: ['yuleLambdaPrior', 'yuleRootPrior', 'weightYuleLambda'],
        impliesTimeTreeMessage: '--yule implies --time-tree (Mode-2): the Yule prior scores node times.',
        parameters: [
            { name: 'yule.lambda', semanticType: 'rate', displayName: 'Birth rate λ', description: 'Pure-birth diversification (speciation) rate; conjugate-Gamma resampled.' },
        ],
        operators: [{ name: 'yule.lambdaGibbs', defaultWeight: 1 }],
        buildSpec: (opts) => ({ type: 'yule', opts: {
            lambdaPriorRate: num(opts.yuleLambdaPrior),
            rootAgePriorRate: num(opts.yuleRootPrior),
            lambdaWeight: num(opts.weightYuleLambda),
        } }),
        build: async (opts) => {
            const { yuleTerm } = await import('./yule');
            return yuleTerm({
                lambdaPriorRate: num(opts.yuleLambdaPrior),
                rootAgePriorRate: num(opts.yuleRootPrior),
                lambdaWeight: num(opts.weightYuleLambda),
            });
        },
    },
    {
        name: 'birth-death-tree-prior', displayName: 'Constant-rate birth-death', category: 'tree-prior',
        description: 'Death-augmented diversification prior (net diversification + turnover).',
        flagKey: 'birthDeath', cliFlag: '--birth-death', exclusiveGroup: 'tree-prior', impliesTimeTree: true,
        specType: 'birthDeath', outputs: ['timed-tree'],
        optionKeys: ['bdDiversificationPrior', 'bdSamplingFraction', 'bdRootPrior', 'weightBdDiversification', 'weightBdTurnover'],
        impliesTimeTreeMessage: '--birth-death implies --time-tree (Mode-2): the birth-death prior scores node times.',
        parameters: [
            { name: 'bd.diversification', semanticType: 'positive-real', displayName: 'Net diversification d=λ−μ', description: 'Net diversification rate (birth minus death).' },
            { name: 'bd.turnover', semanticType: 'probability', displayName: 'Turnover ε=μ/λ', description: 'Extinction/speciation ratio ∈ [0,1).' },
        ],
        operators: [{ name: 'bd.diversificationSlide', defaultWeight: 1 }, { name: 'bd.turnoverSlide', defaultWeight: 1 }],
        buildSpec: (opts) => ({ type: 'birthDeath', opts: {
            diversificationPriorRate: num(opts.bdDiversificationPrior),
            samplingFraction: num(opts.bdSamplingFraction),
            rootAgePriorRate: num(opts.bdRootPrior),
            diversificationWeight: num(opts.weightBdDiversification),
            turnoverWeight: num(opts.weightBdTurnover),
        } }),
        build: async (opts) => {
            const { birthDeathTerm } = await import('./birth-death');
            return birthDeathTerm({
                diversificationPriorRate: num(opts.bdDiversificationPrior),
                samplingFraction: num(opts.bdSamplingFraction),
                rootAgePriorRate: num(opts.bdRootPrior),
                diversificationWeight: num(opts.weightBdDiversification),
                turnoverWeight: num(opts.weightBdTurnover),
            });
        },
    },
    {
        name: 'fbd-tree-prior', displayName: 'Fossilised birth-death (serial)', category: 'tree-prior',
        description: 'Serially-sampled birth-death: sampling through time at rate ψ (fossils / dated genomes).',
        flagKey: 'fbd', cliFlag: '--fbd', exclusiveGroup: 'tree-prior', impliesTimeTree: true,
        outputs: ['timed-tree'],
        // (M10) serial/dated tree prior — needs dated (fossil / through-time) tips via --dates, else every
        // tip is age 0 and the through-time-sampling model is degenerate at launch.
        requiresInput: ['dates'],
        inputLeafAnnotations: { dates: 'sampling.date' },
        optionKeys: ['fbdDiversificationPrior', 'fbdSerialRatePrior', 'fbdSamplingFraction', 'fbdRootPrior', 'fbdRemovalProb', 'weightFbdDiversification', 'weightFbdTurnover', 'weightFbdSerialRate', 'weightFbdSa'],
        impliesTimeTreeMessage: '--fbd implies --time-tree (Mode-2): the fossilised birth-death prior scores node times (serial tip ages via --dates).',
        parameters: [
            { name: 'bd.diversification', semanticType: 'positive-real', displayName: 'Net diversification d=λ−μ', description: 'Net diversification rate (birth minus death).' },
            { name: 'bd.turnover', semanticType: 'probability', displayName: 'Turnover ε=μ/λ', description: 'Extinction/speciation ratio ∈ [0,1).' },
            { name: 'fbd.serialRate', semanticType: 'rate', displayName: 'Serial sampling rate ψ', description: 'Through-time (fossil / serial genome) sampling rate.' },
        ],
        operators: [{ name: 'bd.diversificationSlide', defaultWeight: 1 }, { name: 'bd.turnoverSlide', defaultWeight: 1 }, { name: 'fbd.serialRateSlide', defaultWeight: 1 }, { name: 'fbd.sampledAncestorToggle', defaultWeight: 0 }],
        buildSpec: (opts) => ({ type: 'fbd', opts: {
            diversificationPriorRate: num(opts.fbdDiversificationPrior),
            serialRatePriorRate: num(opts.fbdSerialRatePrior),
            samplingFraction: num(opts.fbdSamplingFraction),
            rootAgePriorRate: num(opts.fbdRootPrior),
            diversificationWeight: num(opts.weightFbdDiversification),
            turnoverWeight: num(opts.weightFbdTurnover),
            serialRateWeight: num(opts.weightFbdSerialRate),
            removalProb: num(opts.fbdRemovalProb),
            sampledAncestorWeight: num(opts.weightFbdSa),
        } }),
        build: async (opts) => {
            const { fbdTerm } = await import('./fbd');
            return fbdTerm({
                diversificationPriorRate: num(opts.fbdDiversificationPrior),
                serialRatePriorRate: num(opts.fbdSerialRatePrior),
                samplingFraction: num(opts.fbdSamplingFraction),
                rootAgePriorRate: num(opts.fbdRootPrior),
                diversificationWeight: num(opts.weightFbdDiversification),
                turnoverWeight: num(opts.weightFbdTurnover),
                serialRateWeight: num(opts.weightFbdSerialRate),
                removalProb: num(opts.fbdRemovalProb),
                sampledAncestorWeight: num(opts.weightFbdSa),
            });
        },
    },
    {
        name: 'bdsky-tree-prior', displayName: 'Birth-death skyline (R_e(t))', category: 'tree-prior',
        description: 'Piecewise-constant birth-death: the genomic-epidemiology R_e(t) estimator.',
        flagKey: 'bdsky', cliFlag: '--bdsky', exclusiveGroup: 'tree-prior', impliesTimeTree: true,
        outputs: ['timed-tree', 'trajectory'],
        // (M10) serial (through-time-sampling) tree prior — requires dated tips via --dates.
        requiresInput: ['dates'],
        inputLeafAnnotations: { dates: 'sampling.date' },
        optionKeys: ['bdskyIntervals', 'bdskyChangeTimes', 'bdskyRho', 'bdskyReSd', 'bdskyDeltaPrior', 'bdskyRootPrior', 'weightBdskyRe', 'weightBdskyDelta', 'weightBdskySamplingProportion'],
        impliesTimeTreeMessage: '--bdsky implies --time-tree (Mode-2): the birth-death skyline scores node times (serial tip ages via --dates).',
        parameters: [
            { name: 'bdsky.Re', semanticType: 'positive-real', displayName: 'Effective reproduction number R_e(t)', description: 'Per-interval effective reproduction number (skyline vector).' },
            { name: 'bdsky.delta', semanticType: 'rate', displayName: 'Becoming-uninfectious rate δ', description: 'Shared becoming-uninfectious rate δ=μ+ψ.' },
            { name: 'bdsky.s', semanticType: 'probability', displayName: 'Sampling proportion s', description: 'Shared sampling proportion s=ψ/δ ∈ [0,1].' },
        ],
        operators: [{ name: 'bdsky.ReSlide', defaultWeight: 1 }, { name: 'bdsky.deltaSlide', defaultWeight: 1 }, { name: 'bdsky.sSlide', defaultWeight: 1 }],
        buildSpec: (opts) => ({ type: 'bdsky', opts: {
            intervals: int(opts.bdskyIntervals),
            changeTimes: opts.bdskyChangeTimes ? String(opts.bdskyChangeTimes).split(',').map((x: string) => parseFloat(x.trim())) : undefined,
            samplingFraction: num(opts.bdskyRho),
            rePriorLogSd: num(opts.bdskyReSd),
            deltaPriorRate: num(opts.bdskyDeltaPrior),
            rootAgePriorRate: num(opts.bdskyRootPrior),
            reWeight: num(opts.weightBdskyRe),
            deltaWeight: num(opts.weightBdskyDelta),
            sWeight: num(opts.weightBdskySamplingProportion),
        } }),
        build: async (opts) => {
            const { bdskyTerm } = await import('./bdsky');
            return bdskyTerm({
                intervals: int(opts.bdskyIntervals),
                changeTimes: opts.bdskyChangeTimes ? String(opts.bdskyChangeTimes).split(',').map((x: string) => parseFloat(x.trim())) : undefined,
                samplingFraction: num(opts.bdskyRho),
                rePriorLogSd: num(opts.bdskyReSd),
                deltaPriorRate: num(opts.bdskyDeltaPrior),
                rootAgePriorRate: num(opts.bdskyRootPrior),
                reWeight: num(opts.weightBdskyRe),
                deltaWeight: num(opts.weightBdskyDelta),
                sWeight: num(opts.weightBdskySamplingProportion),
            });
        },
    },
    {
        name: 'bdsir-tree-prior', displayName: 'Birth-death SIR', category: 'tree-prior',
        description: 'Mechanistic SIR-driven birth-death: R_0, population size, prevalence trajectory.',
        flagKey: 'bdsir', cliFlag: '--bdsir', exclusiveGroup: 'tree-prior', impliesTimeTree: true,
        outputs: ['timed-tree', 'trajectory'],
        // (M10) serial (through-time-sampling) tree prior — requires dated tips via --dates.
        requiresInput: ['dates'],
        inputLeafAnnotations: { dates: 'sampling.date' },
        optionKeys: ['bdsirIntervals', 'bdsirPopulation', 'bdsirSampleN', 'bdsirR0Mean', 'bdsirR0Sd', 'bdsirDeltaPrior', 'bdsirRho', 'bdsirRootPrior', 'weightBdsirR0', 'weightBdsirDelta', 'weightBdsirSamplingProportion', 'weightBdsirN'],
        impliesTimeTreeMessage: '--bdsir implies --time-tree (Mode-2): the birth-death-SIR prior scores node times (serial tip ages via --dates).',
        parameters: [
            { name: 'bdsir.R0', semanticType: 'positive-real', displayName: 'Basic reproduction number R_0', description: 'SIR basic reproduction number.' },
            { name: 'bdsir.delta', semanticType: 'rate', displayName: 'Becoming-uninfectious rate δ', description: 'Becoming-uninfectious rate δ.' },
            { name: 'bdsir.s', semanticType: 'probability', displayName: 'Sampling proportion s', description: 'Sampling proportion s=ψ/δ ∈ [0,1].' },
            { name: 'bdsir.N', semanticType: 'positive-real', displayName: 'Population size N', description: 'Total (S+I) population size — fixed unless --bdsir-sample-n.' },
        ],
        operators: [{ name: 'bdsir.R0Slide', defaultWeight: 1 }, { name: 'bdsir.deltaSlide', defaultWeight: 1 }, { name: 'bdsir.sSlide', defaultWeight: 1 }, { name: 'bdsir.NSlide', defaultWeight: 1 }],
        buildSpec: (opts) => ({ type: 'bdsir', opts: {
            intervals: int(opts.bdsirIntervals),
            populationSize: num(opts.bdsirPopulation),
            sampleN: !!opts.bdsirSampleN,
            samplingFraction: num(opts.bdsirRho),
            r0PriorLogMean: num(opts.bdsirR0Mean),
            r0PriorLogSd: num(opts.bdsirR0Sd),
            deltaPriorRate: num(opts.bdsirDeltaPrior),
            rootAgePriorRate: num(opts.bdsirRootPrior),
            r0Weight: num(opts.weightBdsirR0),
            deltaWeight: num(opts.weightBdsirDelta),
            sWeight: num(opts.weightBdsirSamplingProportion),
            nWeight: num(opts.weightBdsirN),
        } }),
        build: async (opts) => {
            const { bdsirTerm } = await import('./bdsir');
            return bdsirTerm({
                intervals: int(opts.bdsirIntervals),
                populationSize: num(opts.bdsirPopulation),
                sampleN: !!opts.bdsirSampleN,
                samplingFraction: num(opts.bdsirRho),
                r0PriorLogMean: num(opts.bdsirR0Mean),
                r0PriorLogSd: num(opts.bdsirR0Sd),
                deltaPriorRate: num(opts.bdsirDeltaPrior),
                rootAgePriorRate: num(opts.bdsirRootPrior),
                r0Weight: num(opts.weightBdsirR0),
                deltaWeight: num(opts.weightBdsirDelta),
                sWeight: num(opts.weightBdsirSamplingProportion),
                nWeight: num(opts.weightBdsirN),
            });
        },
    },
    {
        name: 'phydyn-tree-prior', displayName: 'PhyDyn ODE-structured SIR coalescent', category: 'tree-prior',
        description: 'Mechanistic SIR-driven coalescent (Volz): R_0, recovery rate γ, prevalence trajectory; the coalescent analog of BDSIR.',
        flagKey: 'phydyn', cliFlag: '--phydyn', exclusiveGroup: 'tree-prior', impliesTimeTree: true,
        outputs: ['timed-tree', 'trajectory'],
        // (M10) serial (through-time-sampling) tree prior — requires dated tips via --dates.
        requiresInput: ['dates'],
        inputLeafAnnotations: { dates: 'sampling.date' },
        optionKeys: ['phydynPopulation', 'phydynSampleN', 'phydynR0Mean', 'phydynR0Sd', 'phydynGammaPrior', 'phydynOriginPrior', 'phydynSubsteps', 'weightPhydynR0', 'weightPhydynGamma', 'weightPhydynOrigin', 'weightPhydynN'],
        impliesTimeTreeMessage: '--phydyn implies --time-tree (Mode-2): the PhyDyn SIR coalescent scores node times (serial tip ages via --dates).',
        parameters: [
            { name: 'phydyn.R0', semanticType: 'positive-real', displayName: 'Basic reproduction number R_0', description: 'SIR basic reproduction number.' },
            { name: 'phydyn.gamma', semanticType: 'rate', displayName: 'Recovery rate γ', description: 'Pure recovery rate γ (no sampling removal in the coalescent).' },
            { name: 'phydyn.origin', semanticType: 'positive-real', displayName: 'Origin height above root', description: 'Epidemic origin, sampled strictly above the root.' },
            { name: 'phydyn.N', semanticType: 'positive-real', displayName: 'Population size N', description: 'Total (S+I) population size — fixed unless --phydyn-sample-n.' },
        ],
        operators: [{ name: 'phydyn.R0Slide', defaultWeight: 1 }, { name: 'phydyn.gammaSlide', defaultWeight: 1 }, { name: 'phydyn.originSlide', defaultWeight: 1 }, { name: 'phydyn.NSlide', defaultWeight: 1 }],
        buildSpec: (opts) => ({ type: 'phydyn', opts: {
            populationSize: num(opts.phydynPopulation),
            sampleN: !!opts.phydynSampleN,
            subSteps: int(opts.phydynSubsteps),
            r0PriorLogMean: num(opts.phydynR0Mean),
            r0PriorLogSd: num(opts.phydynR0Sd),
            gammaPriorRate: num(opts.phydynGammaPrior),
            originPriorRate: num(opts.phydynOriginPrior),
            r0Weight: num(opts.weightPhydynR0),
            gammaWeight: num(opts.weightPhydynGamma),
            originWeight: num(opts.weightPhydynOrigin),
            nWeight: num(opts.weightPhydynN),
        } }),
        build: async (opts) => {
            const { phydynTerm } = await import('./phydyn');
            return phydynTerm({
                populationSize: num(opts.phydynPopulation),
                sampleN: !!opts.phydynSampleN,
                subSteps: int(opts.phydynSubsteps),
                r0PriorLogMean: num(opts.phydynR0Mean),
                r0PriorLogSd: num(opts.phydynR0Sd),
                gammaPriorRate: num(opts.phydynGammaPrior),
                originPriorRate: num(opts.phydynOriginPrior),
                r0Weight: num(opts.weightPhydynR0),
                gammaWeight: num(opts.weightPhydynGamma),
                originWeight: num(opts.weightPhydynOrigin),
                nWeight: num(opts.weightPhydynN),
            });
        },
    },
    {
        name: 'seir-phydyn-tree-prior', displayName: 'Structured PhyDyn (multi-deme SIR coalescent)',
        category: 'phylogeography', exclusiveGroups: ['phylogeography'],
        description: 'Multi-deme SIR-structured coalescent (the structured sibling of --phydyn, coalescent analog of --bdmm): a deterministic per-deme SIR pins each deme\'s Ne_i(t); lineages carry a deme, coalesce within-deme, and migrate (MASCO-style). Delivers per-deme R_0, recovery rate γ, prevalence.',
        flagKey: 'seirPhydyn', cliFlag: '--seir-phydyn', exclusiveGroup: 'tree-prior', impliesTimeTree: true,
        outputs: ['timed-tree'],
        requiresLeafAnnotations: ['phylogeography.deme'],
        requiresBinaryTree: true,
        requiresInput: ['dates'],
        inputLeafAnnotations: { dates: 'sampling.date' },
        requiredOptionKeys: ['seirPhydynDemeData'],
        optionKeys: ['seirPhydynDemeData', 'seirPhydynDemes', 'seirPhydynPopulation', 'seirPhydynSampleN', 'seirPhydynR0Mean', 'seirPhydynR0Sd', 'seirPhydynGammaPrior', 'seirPhydynOriginPrior', 'seirPhydynMigPrior', 'seirPhydynSubsteps', 'weightSeirPhydynR0', 'weightSeirPhydynGamma', 'weightSeirPhydynOrigin', 'weightSeirPhydynMig', 'weightSeirPhydynN'],
        groupNotes: [{
            group: 'phylogeography',
            whenActive: 'Structured PhyDyn (multi-deme SIR coalescent) is selected under Trees.',
            always: 'Mechanistic structured-coalescent phylogeography is under Trees (structured PhyDyn).',
        }],
        impliesTimeTreeMessage: '--seir-phydyn implies --time-tree (Mode-2): the structured SIR coalescent scores node times (serial tip ages via --dates; per-leaf demes via --seir-phydyn-deme-data).',
        parameters: [
            { name: 'seirphydyn.R0', semanticType: 'positive-real', displayName: 'Per-deme R_0', description: 'Per-deme basic reproduction number (length-K vector).' },
            { name: 'seirphydyn.gamma', semanticType: 'rate', displayName: 'Recovery rate γ', description: 'Shared pure recovery rate γ (no sampling removal in the coalescent).' },
            { name: 'seirphydyn.origin', semanticType: 'positive-real', displayName: 'Origin height above root', description: 'Shared epidemic origin, sampled strictly above the root.' },
            { name: 'seirphydyn.migration', semanticType: 'rate', displayName: 'Between-deme migration', description: 'Backward between-deme migration rates (K(K−1) off-diagonal).' },
            { name: 'seirphydyn.N', semanticType: 'positive-real', displayName: 'Per-deme population N', description: 'Per-deme total (S+I) size — fixed unless --seir-phydyn-sample-n.' },
        ],
        operators: [{ name: 'seirphydyn.R0Slide', defaultWeight: 1 }, { name: 'seirphydyn.gammaSlide', defaultWeight: 1 }, { name: 'seirphydyn.originSlide', defaultWeight: 1 }, { name: 'seirphydyn.migSlide', defaultWeight: 1 }, { name: 'seirphydyn.NSlide', defaultWeight: 1 }],
        buildSpec: (opts, ctx) => {
            const demes = ctx.seirPhydynDemes ?? [];
            const parseList = (v: any) => String(v).split(',').map((s: string) => parseFloat(s.trim()));
            return { type: 'seirPhydyn', opts: {
                demes,
                annotationKind: 'phylogeography.deme',
                populationSize: opts.seirPhydynPopulation ? parseList(opts.seirPhydynPopulation) : undefined,
                sampleN: !!opts.seirPhydynSampleN,
                subSteps: int(opts.seirPhydynSubsteps),
                r0PriorLogMean: num(opts.seirPhydynR0Mean),
                r0PriorLogSd: num(opts.seirPhydynR0Sd),
                gammaPriorRate: num(opts.seirPhydynGammaPrior),
                originPriorRate: num(opts.seirPhydynOriginPrior),
                migPriorRate: num(opts.seirPhydynMigPrior),
                r0Weight: num(opts.weightSeirPhydynR0),
                gammaWeight: num(opts.weightSeirPhydynGamma),
                originWeight: num(opts.weightSeirPhydynOrigin),
                migWeight: num(opts.weightSeirPhydynMig),
                nWeight: num(opts.weightSeirPhydynN),
            } };
        },
        build: async (opts, ctx) => {
            const { seirPhydynTerm } = await import('./seir-phydyn');
            const demes = ctx.seirPhydynDemes ?? [];
            if (demes.length < 1) { process.stderr.write('Error: --seir-phydyn found no demes (empty --seir-phydyn-deme-data)\n'); process.exit(1); }
            const parseList = (v: any) => String(v).split(',').map((s: string) => parseFloat(s.trim()));
            return seirPhydynTerm({
                demes,
                annotationKind: 'phylogeography.deme',
                populationSize: opts.seirPhydynPopulation ? parseList(opts.seirPhydynPopulation) : undefined,
                sampleN: !!opts.seirPhydynSampleN,
                subSteps: int(opts.seirPhydynSubsteps),
                r0PriorLogMean: num(opts.seirPhydynR0Mean),
                r0PriorLogSd: num(opts.seirPhydynR0Sd),
                gammaPriorRate: num(opts.seirPhydynGammaPrior),
                originPriorRate: num(opts.seirPhydynOriginPrior),
                migPriorRate: num(opts.seirPhydynMigPrior),
                r0Weight: num(opts.weightSeirPhydynR0),
                gammaWeight: num(opts.weightSeirPhydynGamma),
                originWeight: num(opts.weightSeirPhydynOrigin),
                migWeight: num(opts.weightSeirPhydynMig),
                nWeight: num(opts.weightSeirPhydynN),
            });
        },
    },
    {
        name: 'epiinf-tree-prior', displayName: 'EpiInf (stochastic-epidemic tree likelihood)', category: 'tree-prior',
        description: 'Exact stochastic-epidemic tree likelihood (Vaughan et al.): the tractable linear birth-death limit, integrated by the EpiInf master-equation ODE scheme; delivers R_e, δ, sampling proportion.',
        flagKey: 'epiinf', cliFlag: '--epiinf', exclusiveGroup: 'tree-prior', impliesTimeTree: true,
        outputs: ['timed-tree'],
        // (M10) serial (through-time-sampling) tree prior — requires dated tips via --dates.
        requiresInput: ['dates'],
        inputLeafAnnotations: { dates: 'sampling.date' },
        optionKeys: ['epiinfRho', 'epiinfSubsteps', 'epiinfReMean', 'epiinfReSd', 'epiinfDeltaPrior', 'epiinfRootPrior', 'weightEpiinfRe', 'weightEpiinfDelta', 'weightEpiinfSamplingProportion'],
        impliesTimeTreeMessage: '--epiinf implies --time-tree (Mode-2): the EpiInf stochastic-epidemic prior scores node times (serial tip ages via --dates).',
        parameters: [
            { name: 'epiinf.Re', semanticType: 'positive-real', displayName: 'Effective reproduction number R_e', description: 'Effective reproduction number R_e=λ/δ.' },
            { name: 'epiinf.delta', semanticType: 'rate', displayName: 'Becoming-uninfectious rate δ', description: 'Becoming-uninfectious rate δ=μ+ψ.' },
            { name: 'epiinf.s', semanticType: 'probability', displayName: 'Sampling proportion s', description: 'Sampling proportion s=ψ/δ ∈ [0,1].' },
        ],
        operators: [{ name: 'epiinf.ReSlide', defaultWeight: 1 }, { name: 'epiinf.deltaSlide', defaultWeight: 1 }, { name: 'epiinf.sSlide', defaultWeight: 1 }],
        buildSpec: (opts) => ({ type: 'epiinf', opts: {
            samplingFraction: num(opts.epiinfRho),
            subSteps: int(opts.epiinfSubsteps),
            rePriorLogMean: num(opts.epiinfReMean),
            rePriorLogSd: num(opts.epiinfReSd),
            deltaPriorRate: num(opts.epiinfDeltaPrior),
            rootAgePriorRate: num(opts.epiinfRootPrior),
            reWeight: num(opts.weightEpiinfRe),
            deltaWeight: num(opts.weightEpiinfDelta),
            sWeight: num(opts.weightEpiinfSamplingProportion),
        } }),
        build: async (opts) => {
            const { epiinfTerm } = await import('./epiinf');
            return epiinfTerm({
                samplingFraction: num(opts.epiinfRho),
                subSteps: int(opts.epiinfSubsteps),
                rePriorLogMean: num(opts.epiinfReMean),
                rePriorLogSd: num(opts.epiinfReSd),
                deltaPriorRate: num(opts.epiinfDeltaPrior),
                rootAgePriorRate: num(opts.epiinfRootPrior),
                reWeight: num(opts.weightEpiinfRe),
                deltaWeight: num(opts.weightEpiinfDelta),
                sWeight: num(opts.weightEpiinfSamplingProportion),
            });
        },
    },
    {
        name: 'growth-coalescent-exp-tree-prior', displayName: 'Exponential-growth coalescent', category: 'tree-prior',
        description: 'Parametric coalescent with an exponentially growing/declining population Ne(t)=Ne0·e^{−g·t}.',
        flagKey: 'growthCoalescentExp', cliFlag: '--growth-coalescent-exp', exclusiveGroup: 'tree-prior', impliesTimeTree: true,
        outputs: ['timed-tree', 'trajectory'],
        optionKeys: ['growthExpNePrior', 'growthExpRateSd', 'weightGrowthExpNe', 'weightGrowthExpRate'],
        impliesTimeTreeMessage: '--growth-coalescent-exp implies --time-tree (Mode-2): the growth coalescent scores node times (serial tip ages via --dates).',
        parameters: [
            { name: 'growth.Ne0', semanticType: 'positive-real', displayName: 'Present effective size Ne0', description: 'Effective population size at the present; conjugate-Gibbs resampled.' },
            { name: 'growth.growthRate', semanticType: 'real', displayName: 'Growth rate g', description: 'Signed exponential growth rate (g>0 growing, g<0 declining).' },
        ],
        operators: [{ name: 'growth.Ne0Gibbs', defaultWeight: 1 }, { name: 'growth.growthRateSlide', defaultWeight: 1 }],
        buildSpec: (opts) => ({ type: 'growthCoalescentExp', opts: {
            neHyperRate: num(opts.growthExpNePrior),
            growthRateSd: num(opts.growthExpRateSd),
            ne0Weight: num(opts.weightGrowthExpNe),
            growthRateWeight: num(opts.weightGrowthExpRate),
        } }),
        build: async (opts) => {
            const { growthCoalescentExpTerm } = await import('./growth-coalescent');
            return growthCoalescentExpTerm({
                neHyperRate: num(opts.growthExpNePrior),
                growthRateSd: num(opts.growthExpRateSd),
                ne0Weight: num(opts.weightGrowthExpNe),
                growthRateWeight: num(opts.weightGrowthExpRate),
            });
        },
    },
    {
        name: 'growth-coalescent-logistic-tree-prior', displayName: 'Logistic-growth coalescent', category: 'tree-prior',
        description: 'Parametric coalescent with a logistic population Ne(t) (present size N0, carrying capacity K, growth rate g).',
        flagKey: 'growthCoalescentLogistic', cliFlag: '--growth-coalescent-logistic', exclusiveGroup: 'tree-prior', impliesTimeTree: true,
        outputs: ['timed-tree', 'trajectory'],
        optionKeys: ['growthLogisticN0Prior', 'growthLogisticKPrior', 'growthLogisticRateSd', 'weightGrowthLogisticN0', 'weightGrowthLogisticK', 'weightGrowthLogisticRate'],
        impliesTimeTreeMessage: '--growth-coalescent-logistic implies --time-tree (Mode-2): the logistic-growth coalescent scores node times (serial tip ages via --dates).',
        parameters: [
            { name: 'growth.N0', semanticType: 'positive-real', displayName: 'Present size N0', description: 'Effective population size at the present.' },
            { name: 'growth.K', semanticType: 'positive-real', displayName: 'Carrying capacity K', description: 'Logistic carrying capacity.' },
            { name: 'growth.growthRate', semanticType: 'real', displayName: 'Growth rate g', description: 'Signed logistic growth rate.' },
        ],
        operators: [{ name: 'growth.N0Slide', defaultWeight: 1 }, { name: 'growth.KSlide', defaultWeight: 1 }, { name: 'growth.growthRateSlide', defaultWeight: 1 }],
        buildSpec: (opts) => ({ type: 'growthCoalescentLogistic', opts: {
            n0HyperRate: num(opts.growthLogisticN0Prior),
            kHyperRate: num(opts.growthLogisticKPrior),
            growthRateSd: num(opts.growthLogisticRateSd),
            n0Weight: num(opts.weightGrowthLogisticN0),
            kWeight: num(opts.weightGrowthLogisticK),
            growthRateWeight: num(opts.weightGrowthLogisticRate),
        } }),
        build: async (opts) => {
            const { growthCoalescentLogisticTerm } = await import('./growth-coalescent');
            return growthCoalescentLogisticTerm({
                n0HyperRate: num(opts.growthLogisticN0Prior),
                kHyperRate: num(opts.growthLogisticKPrior),
                growthRateSd: num(opts.growthLogisticRateSd),
                n0Weight: num(opts.weightGrowthLogisticN0),
                kWeight: num(opts.weightGrowthLogisticK),
                growthRateWeight: num(opts.weightGrowthLogisticRate),
            });
        },
    },
    {
        name: 'bdmm-tree-prior', displayName: 'BDMM (multi-type birth-death)', category: 'phylogeography', exclusiveGroups: ['phylogeography'],
        description: 'Multi-type / structured birth-death-migration: per-type R_e + between-type migration (structured epidemics).',
        flagKey: 'bdmm', cliFlag: '--bdmm', exclusiveGroup: 'tree-prior', impliesTimeTree: true,
        outputs: ['timed-tree', 'trajectory', 'node-label', 'scalar-posterior'],
        requiresLeafAnnotations: ['phylogeography.deme'],
        requiresBinaryTree: true,
        // (M10) structured serial (through-time-sampling) tree prior — requires dated tips via --dates.
        requiresInput: ['dates'],
        inputLeafAnnotations: { dates: 'sampling.date' },
        optionKeys: ['bdmmDemeData', 'bdmmIntervals', 'bdmmChangeTimes', 'bdmmRho', 'bdmmReSd', 'bdmmDeltaPrior', 'bdmmMigPrior', 'bdmmRootPrior', 'bdmmSkylineDelta', 'bdmmSkylineS', 'bdmmSkylineMig', 'bdmmOriginFreq', 'bdmmOriginFreqAlpha', 'weightBdmmRe', 'weightBdmmDelta', 'weightBdmmSamplingProportion', 'weightBdmmMigration', 'weightBdmmOriginFreq'],
        // (M8) --bdmm-deme-data (leaf→type TSV) is REQUIRED for the run (CLI refuses without it, cli:1313).
        requiredOptionKeys: ['bdmmDemeData'],
        // (M3) BDMM is a structured birth-death tree prior chosen under Trees — the Phylogeography panel
        // shows this wayfinding note (even when inactive) so users know where structured phylogeography lives.
        groupNotes: [{
            group: 'phylogeography',
            whenActive: 'BDMM (multi-type birth-death) is selected under Trees.',
            always: 'Structured birth-death phylogeography is under Trees (BDMM).',
        }],
        impliesTimeTreeMessage: '--bdmm implies --time-tree (Mode-2): the multi-type birth-death scores node times (serial tip ages via --dates; per-leaf types via --bdmm-deme-data).',
        parameters: [
            { name: 'bdmm.Re', semanticType: 'positive-real', displayName: 'Per-type R_e', description: 'Per-type (and, with --bdmm-intervals L>1, per-interval time-skyline) effective reproduction number (length-L·K vector, interval-major).' },
            { name: 'bdmm.delta', semanticType: 'rate', displayName: 'Becoming-uninfectious rate δ', description: 'Shared becoming-uninfectious rate.' },
            { name: 'bdmm.s', semanticType: 'probability', displayName: 'Sampling proportion s', description: 'Sampling proportion ∈ [0,1] (per-interval time-skyline with --bdmm-skyline-s).' },
            { name: 'bdmm.migration', semanticType: 'rate', displayName: 'Between-type migration', description: 'Forward between-type migration rates (K(K−1) off-diagonal; per-interval time-skyline with --bdmm-skyline-mig).' },
            { name: 'bdmm.originFreq', semanticType: 'probability', displayName: 'Origin type-frequency π', description: 'Sampled origin type-frequency simplex (K-vector; opt-in --bdmm-origin-freq, else fixed uniform 1/K).' },
        ],
        operators: [{ name: 'bdmm.ReSlide', defaultWeight: 1 }, { name: 'bdmm.deltaSlide', defaultWeight: 1 }, { name: 'bdmm.sSlide', defaultWeight: 1 }, { name: 'bdmm.migSlide', defaultWeight: 1 }, { name: 'bdmm.originFreqSlide', defaultWeight: 1 }],
        // Structured prior: the spec embeds the RESOLVED types (the worker has no TreePriorContext); per-leaf
        // demes are transported name-keyed (leafAnnotationsByName) + re-attached worker-side.
        buildSpec: (opts, ctx) => {
            const types = ctx.bdmmTypes ?? [];
            return { type: 'bdmm', opts: {
                types,
                annotationKind: 'phylogeography.deme',
                intervals: int(opts.bdmmIntervals),
                changeTimes: opts.bdmmChangeTimes ? String(opts.bdmmChangeTimes).split(',').map((x: string) => parseFloat(x.trim())) : undefined,
                samplingFraction: opts.bdmmRho !== undefined && opts.bdmmRho !== '' ? types.map(() => parseFloat(opts.bdmmRho)) : undefined,
                rePriorLogSd: num(opts.bdmmReSd),
                deltaPriorRate: num(opts.bdmmDeltaPrior),
                migPriorRate: num(opts.bdmmMigPrior),
                rootAgePriorRate: num(opts.bdmmRootPrior),
                skylineDelta: !!opts.bdmmSkylineDelta,
                skylineS: !!opts.bdmmSkylineS,
                skylineMig: !!opts.bdmmSkylineMig,
                sampleOriginFreq: !!opts.bdmmOriginFreq,
                originFreqPriorAlpha: num(opts.bdmmOriginFreqAlpha),
                reWeight: num(opts.weightBdmmRe),
                deltaWeight: num(opts.weightBdmmDelta),
                sWeight: num(opts.weightBdmmSamplingProportion),
                migWeight: num(opts.weightBdmmMigration),
                originFreqWeight: num(opts.weightBdmmOriginFreq),
            } };
        },
        build: async (opts, ctx) => {
            const { bdmmTerm } = await import('./bdmm');
            const types = ctx.bdmmTypes ?? [];
            if (types.length < 1) { process.stderr.write('Error: --bdmm found no types (empty --bdmm-deme-data)\n'); process.exit(1); }
            return bdmmTerm({
                types,
                annotationKind: 'phylogeography.deme',
                intervals: int(opts.bdmmIntervals),
                changeTimes: opts.bdmmChangeTimes ? String(opts.bdmmChangeTimes).split(',').map((x: string) => parseFloat(x.trim())) : undefined,
                samplingFraction: opts.bdmmRho !== undefined && opts.bdmmRho !== '' ? types.map(() => parseFloat(opts.bdmmRho)) : undefined,
                rePriorLogSd: num(opts.bdmmReSd),
                deltaPriorRate: num(opts.bdmmDeltaPrior),
                migPriorRate: num(opts.bdmmMigPrior),
                rootAgePriorRate: num(opts.bdmmRootPrior),
                skylineDelta: !!opts.bdmmSkylineDelta,
                skylineS: !!opts.bdmmSkylineS,
                skylineMig: !!opts.bdmmSkylineMig,
                sampleOriginFreq: !!opts.bdmmOriginFreq,
                originFreqPriorAlpha: num(opts.bdmmOriginFreqAlpha),
                reWeight: num(opts.weightBdmmRe),
                deltaWeight: num(opts.weightBdmmDelta),
                sWeight: num(opts.weightBdmmSamplingProportion),
                migWeight: num(opts.weightBdmmMigration),
                originFreqWeight: num(opts.weightBdmmOriginFreq),
            });
        },
    },
    {
        name: 'masco-tree-prior', displayName: 'MASCOT (structured coalescent)', category: 'phylogeography', exclusiveGroups: ['phylogeography'],
        description: 'Structured (multi-deme) coalescent with migration.', flagKey: 'masco', cliFlag: '--masco',
        exclusiveGroup: 'tree-prior', impliesTimeTree: true, outputs: ['timed-tree', 'node-label'],
        requiresLeafAnnotations: ['phylogeography.deme'],
        requiresBinaryTree: true,
        optionKeys: ['mascoDemeData', 'mascoNe', 'mascoMigration', 'mascoNePrior', 'mascoMigPrior', 'mascoNeIntervals', 'mascoNeChangeTimes', 'weightMascoNe', 'weightMascoMigration'],
        // (M8) --masco-deme-data (leaf→deme TSV) is REQUIRED for the run (CLI refuses without it, cli:1287).
        requiredOptionKeys: ['mascoDemeData'],
        // MASCO (the structured-coalescent GENEALOGY prior) COMPOSES with the Lemey trait-CTMC (a
        // trait-LIKELIHOOD factor) — they own different factors — provided they read DISTINCT leaf-
        // annotation kinds (--trait-kind ≠ MASCO's phylogeography.deme; enforced in the CLI).
        // (M3) MASCO is a structured-coalescent tree prior chosen under Trees — the Phylogeography panel
        // shows this wayfinding note (even when inactive) so users know where structured phylogeography lives.
        groupNotes: [{
            group: 'phylogeography',
            whenActive: 'MASCO (structured coalescent) is selected under Trees.',
            always: 'Structured-coalescent phylogeography is under Trees (MASCO).',
        }],
        impliesTimeTreeMessage: '--masco implies --time-tree (Mode-2): the structured coalescent needs node times.',
        parameters: [
            { name: 'mascot.Ne', semanticType: 'positive-real', displayName: 'Per-deme effective size Ne', description: 'Per-deme effective population size (length-K vector).' },
            { name: 'mascot.migration', semanticType: 'rate', displayName: 'Between-deme migration', description: 'Backward between-deme migration rates (K(K−1) off-diagonal).' },
        ],
        operators: [{ name: 'mascot.NeSlide', defaultWeight: 1 }, { name: 'mascot.migSlide', defaultWeight: 1 }],
        // Structured prior: the spec embeds the RESOLVED demes; per-leaf demes ride the name-keyed
        // leafAnnotations channel to the worker.  Mirrors build's opts computation (the initNe/initMig
        // length validation lives in build, which runs first on the main thread).
        buildSpec: (opts, ctx) => {
            const demes = ctx.mascoDemes ?? [];
            const parseList = (v: any) => String(v).split(',').map((s: string) => parseFloat(s.trim()));
            const initNe = opts.mascoNe ? parseList(opts.mascoNe) : undefined;
            const initMig = opts.mascoMigration ? parseList(opts.mascoMigration) : undefined;
            const neChangeTimes = opts.mascoNeChangeTimes ? parseList(opts.mascoNeChangeTimes) : undefined;
            const neIntervals = neChangeTimes ? neChangeTimes.length + 1 : (opts.mascoNeIntervals !== undefined ? Math.round(parseFloat(String(opts.mascoNeIntervals))) : undefined);
            return { type: 'mascot', opts: {
                demes, annotationKind: 'phylogeography.deme', initNe, initMig, neIntervals, neChangeTimes,
                neHyperRate: opts.mascoNePrior !== undefined ? num(opts.mascoNePrior) : undefined,
                migPriorRate: opts.mascoMigPrior !== undefined ? num(opts.mascoMigPrior) : undefined,
                neWeight: num(opts.weightMascoNe ?? '1'),
                migWeight: num(opts.weightMascoMigration ?? '1'),
            } };
        },
        build: async (opts, ctx) => {
            const { mascotTerm } = await import('../phylogeo/mascot');
            const demes = ctx.mascoDemes ?? [];
            const K = demes.length;
            const parseList = (v: any) => String(v).split(',').map((s: string) => parseFloat(s.trim()));
            const initNe = opts.mascoNe ? parseList(opts.mascoNe) : undefined;
            const initMig = opts.mascoMigration ? parseList(opts.mascoMigration) : undefined;
            // Skyline Ne(t): L equidistant intervals (--masco-ne-intervals) OR explicit boundaries
            // (--masco-ne-change-times, ascending ages).  L=1 (the default) = constant Ne.
            const neChangeTimes = opts.mascoNeChangeTimes ? parseList(opts.mascoNeChangeTimes) : undefined;
            const neIntervals = neChangeTimes ? neChangeTimes.length + 1 : (opts.mascoNeIntervals !== undefined ? Math.round(parseFloat(String(opts.mascoNeIntervals))) : undefined);
            const L = neIntervals ?? 1;
            if (initNe && initNe.length !== K && initNe.length !== L * K) { process.stderr.write(`Error: --masco-ne needs ${K} (per-deme) or ${L * K} (per-interval-per-deme) values, got ${initNe.length}\n`); process.exit(1); }
            if (initMig && initMig.length !== K * (K - 1)) { process.stderr.write(`Error: --masco-migration needs ${K * (K - 1)} values (K(K-1) off-diagonal), got ${initMig.length}\n`); process.exit(1); }
            return mascotTerm({
                demes, annotationKind: 'phylogeography.deme', initNe, initMig, neIntervals, neChangeTimes,
                neHyperRate: opts.mascoNePrior !== undefined ? num(opts.mascoNePrior) : undefined,
                migPriorRate: opts.mascoMigPrior !== undefined ? num(opts.mascoMigPrior) : undefined,
                neWeight: num(opts.weightMascoNe ?? '1'),
                migWeight: num(opts.weightMascoMigration ?? '1'),
            });
        },
    },
];

/** The single active tree prior (its flag set), or null (⇒ default coalescent).  Errors + exits
 *  if more than one is set. */
export function selectTreePrior(opts: any): TreePriorDescriptor | null {
    const set = treePriorRegistry.filter(d => opts[d.flagKey]);
    if (set.length > 1) {
        const flags = set.map(d => d.cliFlag).join(' and ');
        process.stderr.write(`Error: ${flags} both own the tree prior; choose one.\n`);
        process.exit(1);
    }
    return set.length === 1 ? set[0] : null;
}

/**
 * Refusal reason for the FBD sampled-ancestor toggle (`--weight-fbd-sa > 0`) on a CLI / manifest /
 * web run, or `undefined` when the options are fine.  Issue #54 item 5.
 *
 * The toggle (`fbd.sampledAncestorToggle`, `ts/timetree/fbd.ts`) is DB-validated only on its library
 * fixtures (every clock rate fixed at 1, no clock prior, single-column alignment).  A real run always
 * goes through the dated-tree path with a clock prior (UCLN or strict) and multi-residue alignments,
 * and there the toggle is NOT an exact reversible jump:
 *   - it removes/creates a per-branch CLOCK RATE together with the deleted/reinserted parent node,
 *     setting created rates to 1 deterministically with no proposal density for the rate dimension
 *     it adds or removes (and breaking a strict clock's all-rates-equal invariant outright);
 *   - leaf→SA composes the alignment through the deleted parent for ANY parent alignment, while the
 *     reverse reinserts the parent only as an exact copy of the fossil, so for multi-residue
 *     histories the move is not an involution (the forward move has no reverse move for most states).
 * The runner's dated-tree compatibility check (`validateTermOpModeCompatibility`) therefore — correctly
 * — rejects the operator at the first move.  Declaring `preserves: ['derivedBranchLengths']` would be
 * dishonest until the reversible jump is extended (a `\secref{fbdsa}` amendment + the move); until
 * then the option is refused upfront with a clear message instead of crashing mid-run.
 */
export function fbdSampledAncestorUnsupportedReason(opts: any): string | undefined {
    const w = num(opts?.weightFbdSa);
    if (!opts?.fbd || w === undefined || !(w > 0)) return undefined;
    return 'Error: --weight-fbd-sa (the add/remove-sampled-ancestor move) is not yet supported from the CLI: '
        + 'in a dated time-tree run the move does not yet handle the clock rates or the alignment of the node '
        + 'it removes/reinserts exactly, so it cannot sample the posterior correctly. Leave --weight-fbd-sa at 0 '
        + '(--fbd-removal-prob below 1 is still accepted; sampled ancestors are then not proposed).\n';
}
