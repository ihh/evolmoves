/**
 * Site-heterogeneous MutSel — the MutSel-CAT (`\secref{mutselsites}` in
 * `doc/tex/substitution.tex`).  The mutation-selection analogue of CAT
 * (`ts/cluster/cat.ts`) / the codon site-ω mixture (`ts/substmodels/codon-site-omega.ts`):
 * each alignment column carries its OWN amino-acid scaled-fitness PROFILE, drawn from a
 * shared mixture of K profiles.  Where codon site-ω mixes a scalar ω over a FIXED grid,
 * here the mixing axis is a full fitness vector, and the K profiles are SAMPLED (per-class
 * additive fitness slides) — the finite-K truncation of the Dirichlet-process MutSel-CAT of
 * Rodrigue, Philippe & Lartillot (2010).
 *
 * ## The model (`\eqref{eq:mutselsitesmix}`)
 *
 *   log P_sub = Σ_c log Σ_{k=1}^{K} w_k · f_c(k),   f_c(k) = exp[ColumnLogProb(c | Q(F^{(k)}))],
 *
 * with `Q(F^{(k)})` the MutSel generator (`ts/substmodels/mutsel.ts` `buildMutSelRateMatrix`,
 * shared mutation φ/κ) built from profile k's amino-acid fitnesses, `z_c` the per-column class,
 * and `w ~ Dirichlet(δ·1)` the class weights.
 *
 * ## Sampling (the three FUBAR/CAT kernels)
 *   - per-column class: exact finite-mixture Gibbs `p(z_c=k) ∝ w_k f_c(k)` (`kind:'gibbs'`);
 *   - weights: conjugate `w | z ~ Dir(δ + n)` (`kind:'gibbs'`, as in codon site-ω);
 *   - each profile's free fitnesses: the per-AA ADDITIVE random-walk Metropolis slide of
 *     `\secref{mutsel}` (Hastings ratio 1), scored against the mixture likelihood.
 *
 * At K=1 the mixture collapses to a single profile and the substitution factor is BIT-IDENTICAL
 * to the global MutSel of `\secref{mutsel}` (the load-bearing reduction).  FIXED-alignment v1;
 * a full Dirichlet process over the profiles (unbounded K) is the named `\secref{mutselsites}`
 * extension.  \cite{RodriguePhilippeLartillot2010,LartillotPhilippe2004,HalpernBruno1998}
 */
import { ChainState, StateSlot, LogTargetTerm, Operator, OperatorAdaptArgs, EffectClass, LikelihoodFactorOverride } from '../priors';
import { type Move } from '../moves/move';
import { type MoveDescriptor } from '../moves/move-descriptor';
import { precomputeFelsensteinParams, ColumnLogProb } from '../felsenstein';
import { ColumnResidues } from '../msa';
import { buildClusterContext, ClusterContext } from '../cluster/cluster-likelihood';
import { buildMutSelRateMatrix, N_AMINO_ACIDS, N_SENSE_CODONS, AA_ORDER } from './mutsel';
import { sampleDirichlet, logDirichletDensity } from './gtr';
import { DenseRateMatrix } from '../submat';
import { Real, RandomNumberGenerator, logSumExp, Util } from '../mathutil';

/** coord-key → class-index (decimal string); a column absent ⇒ class 0. */
export const SITE_MUTSEL_CLASS_SLOT = 'site.mutselClass';
/** Length-K `[w_0…w_{K-1}]` — the Dirichlet class weights. */
export const SITE_MUTSEL_WEIGHT_SLOT = 'siteMutsel.weights';
/** Flattened K×20 amino-acid fitness profiles (`profile k = [k·20 … (k+1)·20)`). */
export const SITE_MUTSEL_FITNESS_SLOT = 'siteMutsel.fitness';

/** Read the per-column class assignment (coord-key → class index); missing ⇒ class 0. */
export function readMutselClass(extra: Map<string, StateSlot>): Map<string, number> {
    const m = extra.get(SITE_MUTSEL_CLASS_SLOT)?.value as Map<string, string> | undefined;
    const out = new Map<string, number>();
    if (m) for (const [k, v] of m) out.set(k, parseInt(v, 10));
    return out;
}

/** Read the class weights (length K); missing ⇒ uniform. */
function readWeights(extra: Map<string, StateSlot>, K: number): Real[] {
    const w = extra.get(SITE_MUTSEL_WEIGHT_SLOT)?.value as number[] | undefined;
    return (w && w.length === K) ? w : new Array(K).fill(1 / K);
}

/** Read the K flattened profiles as an array of length-20 fitness vectors; missing ⇒ `fallback`. */
export function readProfiles(extra: Map<string, StateSlot>, K: number, fallback: Real[][]): Real[][] {
    const flat = extra.get(SITE_MUTSEL_FITNESS_SLOT)?.value as number[] | undefined;
    if (!flat || flat.length !== K * N_AMINO_ACIDS) return fallback;
    const out: Real[][] = [];
    for (let k = 0; k < K; k++) out.push(flat.slice(k * N_AMINO_ACIDS, (k + 1) * N_AMINO_ACIDS));
    return out;
}

/** Flatten K profiles into one RealArray. */
function flatten(profiles: Real[][]): Real[] {
    const out: Real[] = [];
    for (const p of profiles) out.push(...p);
    return out;
}

/** FULL-length-K occupancy counts (INCLUDING zero-count classes — required for the conjugate
 *  Dirichlet posterior + the multinomial-allocation prior term). */
export function mutselBlockSizes(cls: Map<string, number>, ctx: ClusterContext, K: number): number[] {
    const n = new Array<number>(K).fill(0);
    for (const col of ctx.msa) {
        const k = cls.get(ctx.colHash.get(col)!) ?? 0;
        if (k >= 0 && k < K) n[k] += 1;
    }
    return n;
}

/** A fingerprint of the branch lengths AND the K profiles + κ: the per-(column,class) column
 *  log-likelihoods only need rebuilding when this changes (a fitness slide or a treeScale move). */
function tableSignature(branchLength: Map<number, number>, profiles: Real[][], kappa: Real): string {
    const bl = [...branchLength.entries()].sort((a, b) => a[0] - b[0]).map(([k, v]) => `${k}:${v}`).join(',');
    return `${kappa}|${profiles.map(p => p.join(',')).join(';')}|${bl}`;
}

/**
 * Caches the per-(column, class) column log-likelihood `f_c(k) = ColumnLogProb(c | Q(F^{(k)}))`.
 * UNLIKE codon site-ω's fixed-grid cache, the K matrices are rebuilt whenever ANY profile's
 * fitness changes (or the branch lengths change) — the profiles are sampled, so a fitness slide
 * invalidates the table.  K is small, so rebuilding the K 61-codon Felsenstein passes per epoch
 * is acceptable.
 */
class ColumnLLCache {
    private sig: string | null = null;
    private table = new Map<string, number[]>();
    constructor(
        private readonly nucFreqs: Real[],
        private readonly kappa: Real,
        private readonly normalize: boolean,
        private readonly fallbackProfiles: Real[][],
    ) {}
    get(state: ChainState, ctx: ClusterContext): Map<string, number[]> {
        const K = this.fallbackProfiles.length;
        const profiles = readProfiles(state.extra, K, this.fallbackProfiles);
        const history = state.history;
        const s = tableSignature(history.branchLength, profiles, this.kappa);
        if (s !== this.sig) {
            const gridQ: DenseRateMatrix[] = profiles.map(F => buildMutSelRateMatrix(F, this.kappa, this.nucFreqs, this.normalize));
            const prefels = gridQ.map(Q => precomputeFelsensteinParams(Q, history.branchLength, history.tree, ctx.root));
            this.table = new Map();
            for (const col of ctx.msa) {
                const res = ColumnResidues(col, history.seqs);
                this.table.set(ctx.colHash.get(col)!, prefels.map(pf => ColumnLogProb(res, col, history.tree, pf, ctx.root)));
            }
            this.sig = s;
        }
        return this.table;
    }
}

export interface MutSelSitesOpts {
    /** Number of fitness-profile classes K (default 2). */
    numClasses?: number;
    /** Nucleotide mutation frequencies φ (length 4, ACGT).  Default uniform. */
    nucFreqs?: Real[];
    /** Fixed mutation ts/tv ratio κ (default 2). */
    kappa?: Real;
    /** SD of the zero-mean Gaussian prior on each free scaled fitness (default 2). */
    fitnessPriorSd?: Real;
    /** Symmetric Dirichlet concentration δ on the class weights (default 1). */
    dirichletConc?: Real;
    /** Which amino acids are FREE (sampled) within each profile.  Default: all 20 except the reference. */
    freeAAs?: string[];
    /** The reference amino acid, pinned to 0 in EVERY profile (default 'A'). */
    referenceAA?: string;
    /** Initial per-class profiles (each a Record<aa, fitness>); default all 0. */
    initialProfiles?: Record<string, Real>[];
    /** GY94/MutSel unit-rate normalisation (default true). */
    normalize?: boolean;
    /** Move weights. */
    reassignWeight?: Real; weightUpdateWeight?: Real; fitnessWeight?: Real;
    /** Initial additive-RW step σ for the fitness slide (default 0.5); adapted in burn-in. */
    initialSigma?: Real;
}

function aaIndex(aa: string): number {
    const k = AA_ORDER.indexOf(aa);
    if (k < 0) throw new Error(`mutSelSitesPrior: amino acid '${aa}' is not one of the 20 standard residues (${AA_ORDER}).`);
    return k;
}

/** log N(x | 0, sd²) density (full normaliser). */
function logNormalZeroMean(x: Real, sd: Real): Real {
    const v = sd * sd;
    return -0.5 * Util.log(2 * Math.PI * v) - (x * x) / (2 * v);
}

/** The site-heterogeneous MutSel (MutSel-CAT) term (`\secref{mutselsites}`). */
export function mutSelSitesPrior(opts: MutSelSitesOpts = {}): LogTargetTerm {
    const K = opts.numClasses ?? 2;
    if (!(K >= 1)) throw new Error(`mutSelSitesPrior: numClasses must be ≥ 1, got ${K}`);
    const nucFreqs = opts.nucFreqs ?? [0.25, 0.25, 0.25, 0.25];
    if (nucFreqs.length !== 4) throw new Error(`mutSelSitesPrior: nucFreqs must have length 4 (ACGT), got ${nucFreqs.length}`);
    const kappa = opts.kappa ?? 2;
    const normalize = opts.normalize ?? true;
    const fitnessPriorSd = opts.fitnessPriorSd ?? 2;
    const delta = opts.dirichletConc ?? 1;
    if (!(delta > 0)) throw new Error(`mutSelSitesPrior: dirichletConc must be positive, got ${delta}`);
    const refIdx = aaIndex(opts.referenceAA ?? 'A');
    const freeIndices = (opts.freeAAs
        ? opts.freeAAs.map(aaIndex)
        : AA_ORDER.split('').map((_, k) => k).filter(k => k !== refIdx)).filter(k => k !== refIdx);
    if (freeIndices.length === 0) throw new Error('mutSelSitesPrior: no free amino-acid fitnesses to sample.');

    // Initial K profiles: 0 everywhere, overridden by initialProfiles, reference pinned to 0.
    const initialProfiles: Real[][] = [];
    for (let k = 0; k < K; k++) {
        const f = new Array<Real>(N_AMINO_ACIDS).fill(0);
        const spec = opts.initialProfiles?.[k];
        if (spec) for (const [aa, v] of Object.entries(spec)) f[aaIndex(aa)] = v;
        f[refIdx] = 0;
        initialProfiles.push(f);
    }
    const dirichletPrior = new Array<Real>(K).fill(delta);

    const ovCache = new ColumnLLCache(nucFreqs, kappa, normalize, initialProfiles);
    const subOverride: LikelihoodFactorOverride = async (history, _params, extra) => {
        const state: ChainState = { history, extra };
        const ctx = buildClusterContext(history);
        const table = ovCache.get(state, ctx);
        const cls = readMutselClass(extra);
        let sum = 0;
        for (const col of ctx.msa) sum += table.get(ctx.colHash.get(col)!)![cls.get(ctx.colHash.get(col)!) ?? 0];
        return sum;
    };

    // Prior: Dirichlet(δ) on weights + the multinomial allocation Σ n_k log w_k + the
    // zero-mean Gaussian on every free fitness across all K profiles.
    const logProb = (state: ChainState): Real => {
        const ctx = buildClusterContext(state.history);
        const n = mutselBlockSizes(readMutselClass(state.extra), ctx, K);
        const w = readWeights(state.extra, K);
        let lp = logDirichletDensity(w, dirichletPrior);
        for (let k = 0; k < K; k++) if (n[k] > 0) lp += n[k] * Util.log(w[k]);
        const profiles = readProfiles(state.extra, K, initialProfiles);
        for (let k = 0; k < K; k++) for (const a of freeIndices) lp += logNormalZeroMean(profiles[k][a], fitnessPriorSd);
        return lp;
    };

    return {
        name: 'mutselSites',
        stateSchema: [
            { slotName: SITE_MUTSEL_CLASS_SLOT, kind: 'StringMap' },
            { slotName: SITE_MUTSEL_WEIGHT_SLOT, kind: 'RealArray' },
            { slotName: SITE_MUTSEL_FITNESS_SLOT, kind: 'RealArray' },
        ],
        requiredConstraints: {},
        logProb,
        operators: [
            new MutSelSitesReassignGibbsOperator(nucFreqs, kappa, normalize, initialProfiles, K, opts.reassignWeight ?? 1),
            new MutSelSitesWeightGibbsOperator(dirichletPrior, K, opts.weightUpdateWeight ?? 1),
            new MutSelSitesFitnessSlideOperator(freeIndices, K, initialProfiles, opts.fitnessWeight ?? 1, opts.initialSigma ?? 0.5),
        ],
        likelihoodFactorOverrides: new Map([['substitution-felsenstein', subOverride]]),
        sampleInitial: (): Map<string, StateSlot> => new Map<string, StateSlot>([
            [SITE_MUTSEL_CLASS_SLOT, { kind: 'StringMap', value: new Map<string, string>() }],   // all class 0
            [SITE_MUTSEL_WEIGHT_SLOT, { kind: 'RealArray', value: new Array(K).fill(1 / K) }],
            [SITE_MUTSEL_FITNESS_SLOT, { kind: 'RealArray', value: flatten(initialProfiles) }],
        ]),
    };
}

/** Inline `MoveDescriptor` for an exact-Gibbs plugin operator. */
function mutselSitesGibbsDescriptor(o: { name: string; summary: string; samples: EffectClass[]; fixes: string }): MoveDescriptor {
    return {
        name: o.name, cliFlag: `--weight-${o.name}`, weightKey: `weight_${o.name}`, label: o.name,
        tier: 'plugin', owner: 'sampleMutselSites',
        summary: o.summary, samples: o.samples, preserves: [], kind: 'gibbs',
        policy: 'exact Gibbs full-conditional draw',
        cost: { total: 'N·L·A', span: 'log N', memory: 'N·L', class: 'moderate' },
        gpuKernel: false, batchable: false,
        db: 'gibbs-exact', adapts: false, specRef: '\\secref{mutselsites}',
        modes: ['free-branch-lengths', 'dated-time-tree'],
        chainTypes: ['single', 'replica', 'multi-family'],
        compat: [],
        whenToEnable: 'auto-enabled with its owning model factor', fixes: o.fixes,
        defaultOn: true, defaultWeight: 1,
    };
}

function drawCategoricalLog(logW: Real[], rng: RandomNumberGenerator): number {
    const Z = logSumExp(logW);
    let u = rng();
    for (let i = 0; i < logW.length; i++) { u -= Util.exp(logW[i] - Z); if (u <= 0) return i; }
    return logW.length - 1;
}

/** Per-site finite-mixture Gibbs reassignment: `p(z_c=k) ∝ w_k · f_c(k)` (`kind:'gibbs'`). */
class MutSelSitesReassignGibbsOperator implements Move {
    readonly name = 'siteMutsel.reassignGibbs';
    readonly constraints = { preserves: [] };
    readonly effectClass: EffectClass[] = ['partition'];
    readonly kind = 'gibbs' as const;
    readonly weight: Real;
    readonly descriptor: MoveDescriptor;
    private readonly cache: ColumnLLCache;
    constructor(nucFreqs: Real[], kappa: Real, normalize: boolean, fallbackProfiles: Real[][], private readonly K: number, weight: Real) {
        this.weight = weight;
        this.cache = new ColumnLLCache(nucFreqs, kappa, normalize, fallbackProfiles);
        this.descriptor = mutselSitesGibbsDescriptor({
            name: this.name, samples: ['partition'],
            summary: 'Exact per-site Gibbs reassignment over the K MutSel fitness profiles.',
            fixes: 'resamples the per-column fitness-profile class assignment',
        });
    }
    propose(state: ChainState, rng: RandomNumberGenerator): { proposed: ChainState; logHR: Real } {
        const ctx = buildClusterContext(state.history);
        const table = this.cache.get(state, ctx);
        const logW0 = readWeights(state.extra, this.K).map(x => Util.log(x));
        const assign = readMutselClass(state.extra);
        for (const col of ctx.msa) {
            const key = ctx.colHash.get(col)!;
            const f = table.get(key)!;
            const logW: Real[] = new Array(this.K);
            for (let k = 0; k < this.K; k++) logW[k] = logW0[k] + f[k];
            assign.set(key, drawCategoricalLog(logW, rng));
        }
        const strMap = new Map<string, string>();
        for (const [k, v] of assign) strMap.set(k, String(v));
        const patched = new Map(state.extra);
        patched.set(SITE_MUTSEL_CLASS_SLOT, { kind: 'StringMap', value: strMap });
        return { proposed: { history: state.history, extra: patched }, logHR: 0 };
    }
}

/** Conjugate Gibbs draw of the class weights `w | z ~ Dirichlet(δ + n)` (`kind:'gibbs'`). */
class MutSelSitesWeightGibbsOperator implements Move {
    readonly name = 'siteMutsel.weightGibbs';
    readonly constraints = { preserves: [] };
    readonly effectClass: EffectClass[] = ['param'];
    readonly kind = 'gibbs' as const;
    readonly weight: Real;
    readonly descriptor: MoveDescriptor;
    constructor(private readonly dirichletPrior: Real[], private readonly K: number, weight: Real) {
        this.weight = weight;
        this.descriptor = mutselSitesGibbsDescriptor({
            name: this.name, samples: ['param'],
            summary: 'Conjugate Dirichlet draw of the fitness-profile mixture weights.',
            fixes: 'resamples the fitness-profile mixture weights',
        });
    }
    propose(state: ChainState, rng: RandomNumberGenerator): { proposed: ChainState; logHR: Real } {
        const ctx = buildClusterContext(state.history);
        const n = mutselBlockSizes(readMutselClass(state.extra), ctx, this.K);
        const post = this.dirichletPrior.map((a, k) => a + n[k]);
        const wNew = sampleDirichlet(post, rng);
        const patched = new Map(state.extra);
        patched.set(SITE_MUTSEL_WEIGHT_SLOT, { kind: 'RealArray', value: wNew });
        return { proposed: { history: state.history, extra: patched }, logHR: 0 };
    }
}

/** Per-(class, free-AA) ADDITIVE random-walk MH on the profiles (the `\secref{mutsel}` fitness
 *  slide, one profile at a time): pick a random class + a random free amino acid and shift its
 *  fitness by `σ·Z`.  The additive Gaussian kernel is symmetric ⇒ logHR 0; the runner adds the
 *  mixture-LL + Gaussian-prior deltas.  σ adapts toward the 1-D RW optimum (0.44) during burn-in. */
class MutSelSitesFitnessSlideOperator implements Move {
    readonly name = 'siteMutsel.fitnessSlide';
    readonly constraints = { preserves: [] };
    readonly effectClass: EffectClass[] = ['param'];
    readonly kind = 'mh' as const;
    readonly weight: Real;
    readonly descriptor: MoveDescriptor = {
        name: 'siteMutsel.fitnessSlide', cliFlag: '--weight-mutsel-sites-fitness',
        weightKey: 'weight_siteMutsel.fitnessSlide', label: 'siteMutsel.fitnessSlide',
        tier: 'plugin', owner: 'sampleMutselSites',
        summary: 'Per-class additive random-walk Metropolis slide on the site-heterogeneous MutSel fitness profiles.',
        samples: ['param'], preserves: [], kind: 'mh',
        policy: 'additive symmetric random walk (Hastings ratio 1)',
        cost: { total: 'N·L·A', span: 'log N', memory: 'N·L', class: 'moderate' },
        gpuKernel: false, batchable: false,
        db: 'db-validated', adapts: true, specRef: '\\secref{mutselsites}',
        modes: ['free-branch-lengths', 'dated-time-tree'],
        chainTypes: ['single', 'replica', 'multi-family'],
        compat: [],
        whenToEnable: 'auto-enabled with its owning model factor',
        fixes: 'resamples the per-class amino-acid fitness profiles',
        defaultOn: true, defaultWeight: 1,
    };
    private logSigma: Real;
    constructor(
        private readonly freeIndices: readonly number[],
        private readonly K: number,
        private readonly fallbackProfiles: Real[][],
        weight: Real,
        initialSigma: Real,
    ) {
        this.weight = weight;
        this.logSigma = Util.log(initialSigma);
    }
    serializeState(): { logSigma: number } { return { logSigma: this.logSigma }; }
    restoreState(state: unknown): void { this.logSigma = (state as { logSigma: number }).logSigma; }
    propose(state: ChainState, rng: RandomNumberGenerator): { proposed: ChainState; logHR: Real } {
        const profiles = readProfiles(state.extra, this.K, this.fallbackProfiles);
        const flat = flatten(profiles.map(p => [...p]));
        const kk = Math.min(this.K - 1, Math.floor(rng() * this.K));                 // random class
        const a = this.freeIndices[Math.min(this.freeIndices.length - 1, Math.floor(rng() * this.freeIndices.length))];  // random free AA
        const u1 = Math.max(rng(), 1e-300), u2 = rng();
        const z = Math.sqrt(-2 * Util.log(u1)) * Util.cos(2 * Math.PI * u2);
        flat[kk * N_AMINO_ACIDS + a] += Util.exp(this.logSigma) * z;
        const patched = new Map(state.extra);
        patched.set(SITE_MUTSEL_FITNESS_SLOT, { kind: 'RealArray', value: flat });
        return { proposed: { history: state.history, extra: patched }, logHR: 0 };
    }
    adapt(args: OperatorAdaptArgs): void {
        if (!args.isBurnIn) return;
        this.logSigma += (1 / Math.sqrt(args.iter + 1)) * (args.acceptanceRate - 0.44);
    }
}

/** Per-site empirical-Bayes class posterior `p(z_c=k | ·) ∝ w_k f_c(k)` — the `site-quantity`
 *  readout of which fitness regime governs each column.  Returns, per column key, the
 *  posterior-mean class index (a soft label in `[0, K−1]`). */
export function mutSelSitesClassPosterior(
    state: ChainState, opts: { numClasses: number; nucFreqs: Real[]; kappa: Real; normalize?: boolean; fallbackProfiles: Real[][] },
): Map<string, number> {
    const K = opts.numClasses;
    const ctx = buildClusterContext(state.history);
    const cache = new ColumnLLCache(opts.nucFreqs, opts.kappa, opts.normalize ?? true, opts.fallbackProfiles);
    const table = cache.get(state, ctx);
    const logW0 = readWeights(state.extra, K).map(x => Util.log(x));
    const out = new Map<string, number>();
    for (const col of ctx.msa) {
        const key = ctx.colHash.get(col)!;
        const f = table.get(key)!;
        const logP: Real[] = new Array(K);
        for (let k = 0; k < K; k++) logP[k] = logW0[k] + f[k];
        const Z = logSumExp(logP);
        let mean = 0;
        for (let k = 0; k < K; k++) mean += k * Util.exp(logP[k] - Z);
        out.set(key, mean);
    }
    return out;
}

// Re-export codon-count constants used by callers/tests.
export { N_AMINO_ACIDS, N_SENSE_CODONS };
