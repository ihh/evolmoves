/**
 * S0 codon site-ω selection mixture (`\secref{codonsiteomega}`) — per-site positive-selection
 * detection, the workhorse of viral molecular epidemiology (HIV env, flu HA, SARS-CoV-2 spike).
 *
 * A per-site latent ω-class over a FIXED grid of ω-values, each an unnormalised-rate GY94
 * 61-codon matrix `Q(ω_g)` (reusing `buildGY94RateMatrix` from `ts/substmodels/goldman-yang.ts`).
 * The substitution factor is a per-column mixture; the grid weights `w ~ Dirichlet(δ)` are the
 * only continuous sampled object.  This is the **FUBAR** formulation (Murrell et al. 2013) —
 * literally CAT (`ts/cluster/cat.ts`) with the Dirichlet-process frozen to a fixed finite grid
 * and the CRP replaced by a Dirichlet, so the per-site reassignment is a plain finite-mixture
 * Gibbs (no Neal-Alg-8 auxiliaries) and the weights are a CONJUGATE Gibbs draw `w|z ~ Dir(δ+n)`.
 *
 * Design + math workflow-verified (M1a/M2a/M7/M8/FUBAR; Yang-Nielsen-Goldman-Pedersen 2000,
 * Yang-Wong-Nielsen 2005, Murrell et al. 2013).  At a single-cell grid it reduces to the
 * Goldman-Yang M0 substitution factor (a bit-checked reduction).
 *
 * The per-site outputs (posterior-mean ω, `P(ω>1)`) are EMPIRICAL-BAYES site posteriors under
 * the shared-weight mixture — calibrated only in aggregate, not per-site MLEs (few substitutions
 * per column ⇒ the per-site class posterior is weight-dominated).  κ is held fixed (cached
 * matrices); sampled κ and the M8 Beta+point-mass reshaping are named follow-ons.  FIXED-ALIGNMENT
 * v1 (like CAT).
 */
import { ChainState, StateSlot, LogTargetTerm, Operator, EffectClass, LikelihoodFactorOverride } from '../priors';
import { precomputeFelsensteinParams, ColumnLogProb, PrecomputedFelsensteinParams } from '../felsenstein';
import { ColumnResidues } from '../msa';
import { buildClusterContext, ClusterContext } from '../cluster/cluster-likelihood';
import { buildGY94RateMatrix, N_SENSE_CODONS } from './goldman-yang';
import { sampleDirichlet, logDirichletDensity } from './gtr';
import { DenseRateMatrix } from '../submat';
import { Real, RandomNumberGenerator, logSumExp } from '../mathutil';

/** coord-key → ω-grid-index (decimal string); a column absent ⇒ grid cell 0. */
export const SITE_OMEGA_CLASS_SLOT = 'site.omegaClass';
/** Length-G `[w_0…w_{G-1}]` — the Dirichlet grid weights. */
export const SITE_OMEGA_WEIGHT_SLOT = 'siteOmega.weights';

/** Read the per-column ω-grid assignment (coord-key → grid index); missing ⇒ cell 0. */
export function readOmegaClass(extra: Map<string, StateSlot>): Map<string, number> {
    const m = extra.get(SITE_OMEGA_CLASS_SLOT)?.value as Map<string, string> | undefined;
    const out = new Map<string, number>();
    if (m) for (const [k, v] of m) out.set(k, parseInt(v, 10));
    return out;
}

/** Read the grid weights (length G); missing ⇒ uniform. */
function readWeights(extra: Map<string, StateSlot>, G: number): Real[] {
    const w = extra.get(SITE_OMEGA_WEIGHT_SLOT)?.value as number[] | undefined;
    return (w && w.length === G) ? w : new Array(G).fill(1 / G);
}

/** FULL-length-G occupancy counts (INCLUDING zero-count cells — required for the conjugate
 *  Dirichlet posterior + `log w_g`; contrast `catBlockSizes` which returns only occupied). */
export function omegaBlockSizes(omegaClass: Map<string, number>, ctx: ClusterContext, G: number): number[] {
    const n = new Array<number>(G).fill(0);
    for (const col of ctx.msa) {
        const g = omegaClass.get(ctx.colHash.get(col)!) ?? 0;
        if (g >= 0 && g < G) n[g] += 1;
    }
    return n;
}

/** Default ω-grid of `G` cells: `G-1` values spread over (0,1] plus one positive-selection cell
 *  at 2.0 (M3-discrete style).  Explicit grids override this. */
export function defaultOmegaGrid(G: number): Real[] {
    if (G <= 1) return [1.0];
    const grid: Real[] = [];
    for (let i = 0; i < G - 1; i++) grid.push(0.1 + (0.9 * i) / (G - 1));   // (0,1]
    grid.push(2.0);                                                          // ω>1 (positive selection)
    return grid;
}

export interface CodonSiteOmegaOpts {
    /** 61 codon equilibrium frequencies (from the `-m` model); default uniform. */
    codonFreqs?: Real[];
    /** Fixed ts/tv ratio κ (default 2). */
    kappa?: Real;
    /** Explicit fixed ω-grid; overrides `gridSize`. */
    omegaGrid?: Real[];
    /** Number of grid cells if `omegaGrid` is not given (default 4). */
    gridSize?: number;
    /** Symmetric Dirichlet concentration δ on the grid weights (default 1). */
    dirichletConc?: Real;
    /** GY94 unit-rate normalisation (default true). */
    normalize?: boolean;
    /** Move weights. */
    reassignWeight?: Real; weightUpdateWeight?: Real;
    /** Fraction of columns swept per reassignment call (default 1 = full systematic scan). */
    reassignSubsample?: Real;
}

/** The codon site-ω selection-mixture term (`\secref{codonsiteomega}`). */
export function codonSiteOmegaPrior(opts: CodonSiteOmegaOpts = {}): LogTargetTerm {
    const kappa = opts.kappa ?? 2;
    const normalize = opts.normalize ?? true;
    const delta = opts.dirichletConc ?? 1;
    const codonFreqs = opts.codonFreqs ?? new Array(N_SENSE_CODONS).fill(1 / N_SENSE_CODONS);
    if (codonFreqs.length !== N_SENSE_CODONS) throw new Error(`codonSiteOmegaPrior: expected ${N_SENSE_CODONS} codon frequencies, got ${codonFreqs.length}`);
    const omegaGrid = opts.omegaGrid ?? defaultOmegaGrid(opts.gridSize ?? 4);
    const G = omegaGrid.length;
    if (!(G >= 1)) throw new Error('codonSiteOmegaPrior: ω-grid must be non-empty');
    if (!(delta > 0)) throw new Error(`codonSiteOmegaPrior: dirichletConc must be positive, got ${delta}`);
    for (const w of omegaGrid) if (!(w >= 0) || !Number.isFinite(w)) throw new Error(`codonSiteOmegaPrior: ω-grid values must be finite ≥ 0, got ${w}`);

    // One GY94 matrix per grid cell — built ONCE (κ and freqs fixed ⇒ the grid is static).
    const gridQ: DenseRateMatrix[] = omegaGrid.map(w => buildGY94RateMatrix(w, kappa, codonFreqs, normalize));
    const dirichletPrior = new Array<Real>(G).fill(delta);

    // 'substitution-felsenstein' override: Σ_columns ColumnLogProb(col | Q(ω_{class(col)})), one
    // prefels per OCCUPIED grid cell (≤ G eigendecomps per eval; rebuilt per call since branch
    // lengths may move under treeScale — NOT persistently cached).  UNTEMPERED.
    const subOverride: LikelihoodFactorOverride = async (history, _params, extra) => {
        const ctx = buildClusterContext(history);
        const omegaClass = readOmegaClass(extra);
        const prefelsByClass = new Map<number, PrecomputedFelsensteinParams>();
        let sum = 0;
        for (const col of ctx.msa) {
            const g = omegaClass.get(ctx.colHash.get(col)!) ?? 0;
            let pf = prefelsByClass.get(g);
            if (pf === undefined) {
                pf = precomputeFelsensteinParams(gridQ[g], history.branchLength, history.tree, ctx.root);
                prefelsByClass.set(g, pf);
            }
            sum += ColumnLogProb(ColumnResidues(col, history.seqs), col, history.tree, pf, ctx.root);
        }
        return sum;
    };

    // Prior: the multinomial allocation over the grid weights + the Dirichlet(δ) on the weights.
    const logProb = (state: ChainState): Real => {
        const ctx = buildClusterContext(state.history);
        const n = omegaBlockSizes(readOmegaClass(state.extra), ctx, G);
        const w = readWeights(state.extra, G);
        let lp = logDirichletDensity(w, dirichletPrior);
        for (let g = 0; g < G; g++) if (n[g] > 0) lp += n[g] * Math.log(w[g]);
        return lp;
    };

    return {
        name: 'codonSiteOmega',
        stateSchema: [
            { slotName: SITE_OMEGA_CLASS_SLOT, kind: 'StringMap' },
            { slotName: SITE_OMEGA_WEIGHT_SLOT, kind: 'RealArray' },
        ],
        requiredConstraints: {},
        logProb,
        operators: [
            siteOmegaReassignGibbsOperator(gridQ, G, opts.reassignWeight ?? 1, opts.reassignSubsample ?? 1),
            siteOmegaWeightGibbsOperator(dirichletPrior, G, opts.weightUpdateWeight ?? 1),
        ],
        likelihoodFactorOverrides: new Map([['substitution-felsenstein', subOverride]]),
        sampleInitial: (): Map<string, StateSlot> => new Map<string, StateSlot>([
            [SITE_OMEGA_CLASS_SLOT, { kind: 'StringMap', value: new Map<string, string>() }],   // all cell 0
            [SITE_OMEGA_WEIGHT_SLOT, { kind: 'RealArray', value: new Array(G).fill(1 / G) }],
        ]),
    };
}

/** Per-site finite-mixture Gibbs reassignment: each column's exact full conditional over the G
 *  grid cells is `p(z_c=g) ∝ w_g · Col(c | Q(ω_g))`.  `kind:'gibbs'` (deterministic accept). */
export function siteOmegaReassignGibbsOperator(gridQ: DenseRateMatrix[], G: number, weight: Real, subsample: Real): Operator {
    return {
        name: 'siteOmega.reassignGibbs',
        constraints: { preserves: [] },
        effectClass: ['partition'] as EffectClass[],
        kind: 'gibbs',
        weight,
        propose: (state: ChainState, rng: RandomNumberGenerator): { proposed: ChainState; logHR: Real } => {
            const ctx = buildClusterContext(state.history);
            const { root } = ctx;
            const w = readWeights(state.extra, G);
            const logW0 = w.map(x => Math.log(x));
            const assign = readOmegaClass(state.extra);
            // Precompute all G prefels once (static within this sweep).
            const prefels: PrecomputedFelsensteinParams[] = gridQ.map(Q =>
                precomputeFelsensteinParams(Q, state.history.branchLength, state.history.tree, root));
            const sweep = ctx.msa.filter(() => subsample >= 1 || rng() < subsample);
            for (const col of sweep) {
                const logW: Real[] = new Array(G);
                const res = ColumnResidues(col, state.history.seqs);
                for (let g = 0; g < G; g++) logW[g] = logW0[g] + ColumnLogProb(res, col, state.history.tree, prefels[g], root);
                assign.set(ctx.colHash.get(col)!, drawCategoricalLog(logW, rng));
            }
            const strMap = new Map<string, string>();
            for (const [k, v] of assign) strMap.set(k, String(v));
            const patched = new Map(state.extra);
            patched.set(SITE_OMEGA_CLASS_SLOT, { kind: 'StringMap', value: strMap });
            return { proposed: { history: state.history, extra: patched }, logHR: 0 };
        },
    };
}

/** Conjugate Gibbs draw of the grid weights `w | z ~ Dirichlet(δ + n)` (finite mixture +
 *  symmetric-Dirichlet prior ⇒ exact conjugate posterior).  `kind:'gibbs'`. */
export function siteOmegaWeightGibbsOperator(dirichletPrior: Real[], G: number, weight: Real): Operator {
    return {
        name: 'siteOmega.weightGibbs',
        constraints: { preserves: [] },
        effectClass: ['param'] as EffectClass[],
        kind: 'gibbs',
        weight,
        propose: (state: ChainState, rng: RandomNumberGenerator): { proposed: ChainState; logHR: Real } => {
            const ctx = buildClusterContext(state.history);
            const n = omegaBlockSizes(readOmegaClass(state.extra), ctx, G);
            const post = dirichletPrior.map((a, g) => a + n[g]);
            const wNew = sampleDirichlet(post, rng);
            const patched = new Map(state.extra);
            patched.set(SITE_OMEGA_WEIGHT_SLOT, { kind: 'RealArray', value: wNew });
            return { proposed: { history: state.history, extra: patched }, logHR: 0 };
        },
    };
}

function drawCategoricalLog(logW: Real[], rng: RandomNumberGenerator): number {
    const Z = logSumExp(logW);
    let u = rng();
    for (let i = 0; i < logW.length; i++) { u -= Math.exp(logW[i] - Z); if (u <= 0) return i; }
    return logW.length - 1;
}
