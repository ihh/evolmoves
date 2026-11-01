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
import { type Move } from '../moves/move';
import { type MoveDescriptor } from '../moves/move-descriptor';
import { precomputeFelsensteinParams, ColumnLogProb, PrecomputedFelsensteinParams } from '../felsenstein';
import { ColumnResidues } from '../msa';
import { buildClusterContext, ClusterContext } from '../cluster/cluster-likelihood';
import { buildGY94RateMatrix, N_SENSE_CODONS } from './goldman-yang';
import { sampleDirichlet, logDirichletDensity } from './gtr';
import { DenseRateMatrix } from '../submat';
import { Real, RandomNumberGenerator, logSumExp , Util } from '../mathutil';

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

/** A cheap fingerprint of the branch lengths (+ implicitly the topology, since the keys ARE the
 *  branches): the column log-likelihoods only need rebuilding when this changes (a treeScale move). */
function branchLengthSignature(branchLength: Map<number, number>): string {
    return [...branchLength.entries()].sort((a, b) => a[0] - b[0]).map(([k, v]) => `${k}:${v}`).join(',');
}

/**
 * Caches the per-(column, grid-cell) column log-likelihood `f_c(g)=ColumnLogProb(c | Q(ω_g))`.
 * These are CONSTANT given the branch lengths (the grid ω's are fixed, and the plugin is
 * fixed-alignment/fixed-topology), so the codon Felsenstein (61×61 expm per branch) runs ONCE per
 * branch-length epoch — the reassignment sweep and the override then just READ the table instead of
 * re-scoring every column under every cell every sweep (the 61-codon expm otherwise dominates).
 */
class ColumnLLCache {
    private sig: string | null = null;
    private table = new Map<string, number[]>();   // coord-key → [f_c(g) for g in 0..G-1]
    private prefels: PrecomputedFelsensteinParams[] = [];
    constructor(private readonly gridQ: DenseRateMatrix[], _G: number) {}
    /**
     * The per-column LL table for `history`.  Rebuilds the prefels on a `branchSig` miss; on a HIT any
     * column key not yet in the table is filled lazily from the retained prefels.
     *
     * ★ THE LAZY FILL IS THE ISSUE-#43 GUARD (applied here 2026-11-01 as a PRE-EMPTIVE fix on shared
     * machinery, per the project's guard-every-consumer rule).  `branchLengthSignature` covers the
     * branch lengths and — since it emits `${branchKey}:${len}` pairs — the topology, but NOT the
     * ALIGNMENT: an accepted alignment move changes the COLUMN SET while leaving every branch length
     * untouched, so the signature would match, the stale table would be returned, and a BORN column's
     * `table.get(key)` would be `undefined`.  That is exactly how `--rate4site --thinning 1` crashed the
     * TS CLI (`TypeError: Cannot read properties of undefined (reading 'map')`), and how issue #43
     * crashed branch-site-ω under `--branch-site-omega-moving`.
     *
     * THIS owner is FIXED-ALIGNMENT today (its latent is column-keyed), so the hazard is LATENT, not
     * live — the lazy fill is a no-op `has()` check per column and the cached values are unchanged.
     * Reusing an entry is EXACT: a coordinate key pins every node's residue position in the column, and
     * the topology + branch lengths are in the signature, so an identical key has an identical `f_c`.
     */
    get(history: ChainState['history'], ctx: ClusterContext): Map<string, number[]> {
        const s = branchLengthSignature(history.branchLength);
        if (s !== this.sig) {
            this.prefels = this.gridQ.map(Q => precomputeFelsensteinParams(Q, history.branchLength, history.tree, ctx.root));
            this.table = new Map();
            this.sig = s;
        }
        for (const col of ctx.msa) {
            const key = ctx.colHash.get(col)!;
            if (this.table.has(key)) continue;
            const res = ColumnResidues(col, history.seqs);
            this.table.set(key, this.prefels.map(pf => ColumnLogProb(res, col, history.tree, pf, ctx.root)));
        }
        return this.table;
    }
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

    // 'substitution-felsenstein' override: Σ_columns ColumnLogProb(col | Q(ω_{class(col)})).
    // The per-(column, grid-cell) column log-likelihoods are CONSTANT given the branch lengths
    // (grid ω's fixed, alignment fixed, topology fixed), so they are cached and rebuilt only when
    // the branch lengths change (a treeScale move) — otherwise every LL eval would redo the codon
    // Felsenstein (the 61×61 expm) for every column.  UNTEMPERED.
    const ovCache = new ColumnLLCache(gridQ, G);
    const subOverride: LikelihoodFactorOverride = async (history, _params, extra) => {
        const ctx = buildClusterContext(history);
        const table = ovCache.get(history, ctx);
        const omegaClass = readOmegaClass(extra);
        let sum = 0;
        for (const col of ctx.msa) sum += table.get(ctx.colHash.get(col)!)![omegaClass.get(ctx.colHash.get(col)!) ?? 0];
        return sum;
    };

    // Prior: the multinomial allocation over the grid weights + the Dirichlet(δ) on the weights.
    const logProb = (state: ChainState): Real => {
        const ctx = buildClusterContext(state.history);
        const n = omegaBlockSizes(readOmegaClass(state.extra), ctx, G);
        const w = readWeights(state.extra, G);
        let lp = logDirichletDensity(w, dirichletPrior);
        for (let g = 0; g < G; g++) if (n[g] > 0) lp += n[g] * Util.log(w[g]);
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

/** Inline `MoveDescriptor` for an exact-Gibbs plugin operator (no adapt ⇒ stateless; `paramSlideDescriptor`
 *  can't be reused because it forces `kind:'mh'` + `samples:['param']`). */
function siteOmegaGibbsDescriptor(o: { name: string; summary: string; samples: EffectClass[]; fixes: string }): MoveDescriptor {
    return {
        name: o.name, cliFlag: `--weight-${o.name}`, weightKey: `weight_${o.name}`, label: o.name,
        tier: 'plugin', owner: 'sampleSiteOmega',
        summary: o.summary, samples: o.samples, preserves: [], kind: 'gibbs',
        policy: 'exact Gibbs full-conditional draw',
        cost: { total: 'N·L·A', span: 'log N', memory: 'N·L', class: 'moderate' },
        gpuKernel: false, batchable: false,
        db: 'gibbs-exact', adapts: false, specRef: '\\secref{codonsiteomega}',
        modes: ['free-branch-lengths', 'dated-time-tree'],
        chainTypes: ['single', 'replica', 'multi-family'],
        compat: [],
        whenToEnable: 'auto-enabled with its owning model factor', fixes: o.fixes,
        defaultOn: true, defaultWeight: 1,
    };
}

/** Per-site finite-mixture Gibbs reassignment: each column's exact full conditional over the G
 *  grid cells is `p(z_c=g) ∝ w_g · f_c(g)`.  `kind:'gibbs'` (deterministic accept).  The column
 *  log-likelihoods `f_c(g)` are cached (constant given the branch lengths, `ColumnLLCache`), so a
 *  sweep is just a categorical draw per column — no Felsenstein. */
class SiteOmegaReassignGibbsOperator implements Move {
    readonly name = 'siteOmega.reassignGibbs';
    readonly constraints = { preserves: [] };
    readonly effectClass: EffectClass[] = ['partition'];
    readonly kind = 'gibbs' as const;
    readonly weight: Real;
    readonly descriptor: MoveDescriptor;
    // Pure per-history likelihood memoization (not chain state — a fresh cache recomputes identically),
    // so no serializeState is required by the Move contract.
    private readonly cache: ColumnLLCache;
    constructor(gridQ: DenseRateMatrix[], private readonly G: number, weight: Real, private readonly subsample: Real) {
        this.weight = weight;
        this.cache = new ColumnLLCache(gridQ, G);
        this.descriptor = siteOmegaGibbsDescriptor({
            name: this.name, samples: ['partition'],
            summary: 'Exact per-site Gibbs reassignment over the fixed ω grid.',
            fixes: 'resamples the per-column ω-class assignment',
        });
    }
    propose(state: ChainState, rng: RandomNumberGenerator): { proposed: ChainState; logHR: Real } {
        const ctx = buildClusterContext(state.history);
        const table = this.cache.get(state.history, ctx);
        const logW0 = readWeights(state.extra, this.G).map(x => Util.log(x));
        const assign = readOmegaClass(state.extra);
        const sweep = ctx.msa.filter(() => this.subsample >= 1 || rng() < this.subsample);
        for (const col of sweep) {
            const key = ctx.colHash.get(col)!;
            const f = table.get(key)!;
            const logW: Real[] = new Array(this.G);
            for (let g = 0; g < this.G; g++) logW[g] = logW0[g] + f[g];
            assign.set(key, drawCategoricalLog(logW, rng));
        }
        const strMap = new Map<string, string>();
        for (const [k, v] of assign) strMap.set(k, String(v));
        const patched = new Map(state.extra);
        patched.set(SITE_OMEGA_CLASS_SLOT, { kind: 'StringMap', value: strMap });
        return { proposed: { history: state.history, extra: patched }, logHR: 0 };
    }
}
export function siteOmegaReassignGibbsOperator(gridQ: DenseRateMatrix[], G: number, weight: Real, subsample: Real): Operator {
    return new SiteOmegaReassignGibbsOperator(gridQ, G, weight, subsample);
}

/** Conjugate Gibbs draw of the grid weights `w | z ~ Dirichlet(δ + n)` (finite mixture +
 *  symmetric-Dirichlet prior ⇒ exact conjugate posterior).  `kind:'gibbs'`. */
class SiteOmegaWeightGibbsOperator implements Move {
    readonly name = 'siteOmega.weightGibbs';
    readonly constraints = { preserves: [] };
    readonly effectClass: EffectClass[] = ['param'];
    readonly kind = 'gibbs' as const;
    readonly weight: Real;
    readonly descriptor: MoveDescriptor;
    constructor(private readonly dirichletPrior: Real[], private readonly G: number, weight: Real) {
        this.weight = weight;
        this.descriptor = siteOmegaGibbsDescriptor({
            name: this.name, samples: ['param'],
            summary: 'Conjugate Dirichlet draw of the ω-grid mixture weights.',
            fixes: 'resamples the ω-grid mixture weights',
        });
    }
    propose(state: ChainState, rng: RandomNumberGenerator): { proposed: ChainState; logHR: Real } {
        const ctx = buildClusterContext(state.history);
        const n = omegaBlockSizes(readOmegaClass(state.extra), ctx, this.G);
        const post = this.dirichletPrior.map((a, g) => a + n[g]);
        const wNew = sampleDirichlet(post, rng);
        const patched = new Map(state.extra);
        patched.set(SITE_OMEGA_WEIGHT_SLOT, { kind: 'RealArray', value: wNew });
        return { proposed: { history: state.history, extra: patched }, logHR: 0 };
    }
}
export function siteOmegaWeightGibbsOperator(dirichletPrior: Real[], G: number, weight: Real): Operator {
    return new SiteOmegaWeightGibbsOperator(dirichletPrior, G, weight);
}

function drawCategoricalLog(logW: Real[], rng: RandomNumberGenerator): number {
    const Z = logSumExp(logW);
    let u = rng();
    for (let i = 0; i < logW.length; i++) { u -= Util.exp(logW[i] - Z); if (u <= 0) return i; }
    return logW.length - 1;
}
