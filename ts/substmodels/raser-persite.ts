/**
 * RASER per-site ν (`\secref{raserpersite}`) — increment 2 of the covarion / RASER model
 * (`\secref{raser}`), the full Rate Shift EstimatoR of Penn et al. (2008).  v1 (`raser.ts`)
 * samples one GLOBAL switching rate ν; this makes ν PER-COLUMN over a FIXED grid, exactly the
 * FUBAR construction of the codon site-ω mixture (`ts/substmodels/codon-site-omega.ts`) but with
 * the grid axis being the switching rate ν instead of the selection ratio ω, and adds the
 * SHIFT-BRANCH report (which branches carry a rate switch for a given site).
 *
 * Part 1 — the per-site mixture.  A per-column latent z_c allocates column c to one of G fixed
 * ν-grid cells, each a compound (rate-class × residue) generator Q^{(g)}=buildRaserCompoundQ(ν_g)
 * (`\eqref{eq:rasercompound}`).  The substitution factor is the per-column mixture
 * Σ_c log Σ_g w_g P(c|Q^{(g)}); per-site reassignment is the exact finite-mixture Gibbs
 * p(z_c=g)∝w_g P(c|Q^{(g)}) and the grid weights are the CONJUGATE draw w|z~Dir(δ+n) — the same
 * two exact-Gibbs kernels as codon site-ω.  Cell ν_1=0 is the static-rate (homotachous) cell,
 * inheriting the ν=0⇒+Γ reduction of `\eqref{eq:raserreductions}`, so its occupancy is the
 * fraction of sites with no rate shift.
 *
 * Part 2 — the shift-branch report.  For a recorded sample, each column is decoded by
 * `sampleAncestralColumn` (Nielsen-2002 stochastic mapping) under its ASSIGNED cell Q^{(z_c)}: the
 * compound generator is a DENSE matrix (the switch couples classes ⇒ one connected component), so
 * the downward traceback samples each child over ALL m·A compound states and a parent→child
 * rate-class CHANGE is drawn wherever the data support it.  The per-branch ENDPOINT class-change
 * probability P(class(s_u)≠class(s_v)) is the shift indicator; averaging over the MCMC trace
 * integrates z_c out (the tower property).  Part 2c upgrades this to the expected NUMBER of switches
 * ALONG each branch (the strict superset via full Nielsen-2002 stochastic mapping + Minin-Suchard
 * 2008 robust counting), rendered through the `node-quantity` renderer.
 *
 * THE DECODE LANDMINE (adversarial-verified): decode the class with `augSymToClass(s, A)` where
 * A = baseQ.getSize() (the BASE alphabet size), NOT `params.blockSize` — for the dense compound
 * matrix `blockSize = m·A` (one connected component), but the compound layout is s = k·A + x, so
 * the class is floor(s/A).  Using blockSize (=m·A) would decode every symbol to class 0 ⇒ P(shift)≡0
 * silently.  This is the leaf-broadcast landmine of `raser.ts` inverted.
 *
 * FIXED-ALIGNMENT (like codon site-ω, UNLIKE the global-ν v1): the per-column z_c is column-keyed,
 * so alignment/topology moves are disabled (the CLI zeroes them); branch-length scaling stays.
 */
import { ChainState, StateSlot, LogTargetTerm, Operator, EffectClass, LikelihoodFactorOverride } from '../priors';
import { type Move } from '../moves/move';
import { type MoveDescriptor } from '../moves/move-descriptor';
import { precomputeFelsensteinParams, ColumnLogProb, PrecomputedFelsensteinParams } from '../felsenstein';
import { ColumnResidues, ColumnNodes } from '../msa';
import { buildClusterContext, ClusterContext } from '../cluster/cluster-likelihood';
import { DenseRateMatrix } from '../submat';
import { TKF92Params } from '../tkf';
import { buildRaserCompoundQ } from './raser';
import { yangGammaRates } from './gamma';
import { sampleDirichlet, logDirichletDensity } from './gtr';
import { sampleAncestralColumn, augSymToClass } from '../ancestral';
import { makeBranchKey, Node } from '../tree';
import { Real, RandomNumberGenerator, logSumExp , Util } from '../mathutil';
import * as math from 'mathjs';

/** coord-key → ν-grid-index (decimal string); a column absent ⇒ grid cell 0. */
export const SITE_NU_CLASS_SLOT = 'site.nuClass';
/** Length-G `[w_0…w_{G-1}]` — the Dirichlet grid weights over the ν-grid. */
export const SITE_NU_WEIGHT_SLOT = 'siteNu.weights';

/** Read the per-column ν-grid assignment (coord-key → grid index); missing ⇒ cell 0. */
export function readNuClass(extra: Map<string, StateSlot>): Map<string, number> {
    const m = extra.get(SITE_NU_CLASS_SLOT)?.value as Map<string, string> | undefined;
    const out = new Map<string, number>();
    if (m) for (const [k, v] of m) out.set(k, parseInt(v, 10));
    return out;
}

/** Read the grid weights (length G); missing ⇒ uniform. */
function readWeights(extra: Map<string, StateSlot>, G: number): Real[] {
    const w = extra.get(SITE_NU_WEIGHT_SLOT)?.value as number[] | undefined;
    return (w && w.length === G) ? w : new Array(G).fill(1 / G);
}

/** FULL-length-G occupancy counts (INCLUDING zero-count cells — required for the conjugate
 *  Dirichlet posterior + `log w_g`). */
export function nuBlockSizes(nuClass: Map<string, number>, ctx: ClusterContext, G: number): number[] {
    const n = new Array<number>(G).fill(0);
    for (const col of ctx.msa) {
        const g = nuClass.get(ctx.colHash.get(col)!) ?? 0;
        if (g >= 0 && g < G) n[g] += 1;
    }
    return n;
}

/** Default ν-grid of `G` cells: cell 0 is ν=0 (the static-rate / homotachous cell), then `G-1`
 *  geometric switching rates (doubling from 0.5).  Explicit grids override this. */
export function defaultNuGrid(G: number): Real[] {
    if (G <= 1) return [0];
    const grid: Real[] = [0];
    for (let i = 0; i < G - 1; i++) grid.push(0.5 * Util.pow(2, i));   // 0.5, 1, 2, 4, …
    return grid;
}

/** A cheap fingerprint of the branch lengths (+ implicitly the topology): the column
 *  log-likelihoods only need rebuilding when this changes (a treeScale move). */
function branchLengthSignature(branchLength: Map<number, number>): string {
    return [...branchLength.entries()].sort((a, b) => a[0] - b[0]).map(([k, v]) => `${k}:${v}`).join(',');
}

/**
 * Caches the per-(column, grid-cell) column log-likelihood `f_c(g)=ColumnLogProb(c | Q^{(g)})`.
 * CONSTANT given the branch lengths (grid ν's fixed, fixed-alignment/topology), so the compound
 * Felsenstein (an m·A × m·A eigendecomposition per branch) runs ONCE per branch-length epoch and
 * the reassignment sweep + override then just READ the table.
 */
class ColumnLLCache {
    private sig: string | null = null;
    private table = new Map<string, number[]>();
    private prefels: PrecomputedFelsensteinParams[] = [];
    constructor(private readonly gridQ: DenseRateMatrix[]) {}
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

export interface RaserPerSiteOpts {
    /** Number of Γ rate classes m (compound state = m·A; default 4). */
    gammaK?: number;
    /** Γ shape α (default 1). */
    gammaAlpha?: Real;
    /** Explicit fixed ν-grid; overrides `gridSize`.  Cell 0 = ν=0 is conventional (static-rate). */
    nuGrid?: Real[];
    /** Number of grid cells if `nuGrid` is not given (default 4). */
    gridSize?: number;
    /** Symmetric Dirichlet concentration δ on the grid weights (default 1). */
    dirichletConc?: Real;
    /** Move weights. */
    reassignWeight?: Real; weightUpdateWeight?: Real;
    /** Fraction of columns swept per reassignment call (default 1 = full systematic scan). */
    reassignSubsample?: Real;
}

/**
 * The shared per-site RASER configuration — the ν-grid, the m·A compound generators (one per cell),
 * and the base-alphabet size A used to decode the hidden rate class.  Built once (the grid is
 * static: ν's, α, m, and the base generator are all fixed).  Consumed by BOTH the term and the
 * shift-branch report accumulator.
 */
export interface RaserPerSiteConfig {
    /** m·A compound generator per ν-grid cell. */
    gridQ: DenseRateMatrix[];
    nuGrid: Real[];
    /** Number of grid cells G. */
    G: number;
    /** Γ rate classes m. */
    m: number;
    /** BASE alphabet size A — decode the class with `augSymToClass(s, A)` (NOT blockSize=m·A). */
    A: number;
    /** Symmetric Dirichlet concentration δ. */
    delta: Real;
}

/** Build the shared per-site config (grid of compound generators + A). */
export function buildRaserPerSiteConfig(base: TKF92Params, opts: RaserPerSiteOpts = {}): RaserPerSiteConfig {
    const m = opts.gammaK ?? 4;
    const alpha = opts.gammaAlpha ?? 1;
    const delta = opts.dirichletConc ?? 1;
    if (!(m >= 1)) throw new Error(`buildRaserPerSiteConfig: gammaK must be >= 1, got ${m}`);
    if (!(alpha > 0)) throw new Error(`buildRaserPerSiteConfig: gammaAlpha must be positive, got ${alpha}`);
    if (!(delta > 0)) throw new Error(`buildRaserPerSiteConfig: dirichletConc must be positive, got ${delta}`);
    const nuGrid = opts.nuGrid ?? defaultNuGrid(opts.gridSize ?? 4);
    const G = nuGrid.length;
    if (!(G >= 1)) throw new Error('buildRaserPerSiteConfig: ν-grid must be non-empty');
    for (const v of nuGrid) if (!(v >= 0) || !Number.isFinite(v)) throw new Error(`buildRaserPerSiteConfig: ν-grid values must be finite ≥ 0, got ${v}`);
    const baseQ = base.sub.getRepresentativeDense();   // SINGLE-class base expected (the m Γ classes come from RASER)
    const A = baseQ.getSize();
    const rates = yangGammaRates(m, alpha);
    const switchWeights = new Array<Real>(m).fill(1 / m);
    const gridQ = nuGrid.map(nu => buildRaserCompoundQ(baseQ, rates, nu, switchWeights));
    return { gridQ, nuGrid, G, m, A, delta };
}

/** The per-site RASER (covarion) mixture term (`\secref{raserpersite}`).  Needs the base
 *  substitution model params (any alphabet — DNA / protein / codon). */
export function raserPerSitePrior(base: TKF92Params, opts: RaserPerSiteOpts = {}): LogTargetTerm {
    const cfg = buildRaserPerSiteConfig(base, opts);
    const { gridQ, G, delta } = cfg;
    const dirichletPrior = new Array<Real>(G).fill(delta);

    // 'substitution-felsenstein' override: Σ_columns ColumnLogProb(col | Q^{(z_c)}), the assigned
    // compound generator per column.  Per-(column,cell) LLs cached (constant given branch lengths).
    const ovCache = new ColumnLLCache(gridQ);
    const subOverride: LikelihoodFactorOverride = async (history, _params, extra) => {
        const ctx = buildClusterContext(history);
        const table = ovCache.get(history, ctx);
        const nuClass = readNuClass(extra);
        let sum = 0;
        for (const col of ctx.msa) sum += table.get(ctx.colHash.get(col)!)![nuClass.get(ctx.colHash.get(col)!) ?? 0];
        return sum;
    };

    const logProb = (state: ChainState): Real => {
        const ctx = buildClusterContext(state.history);
        const n = nuBlockSizes(readNuClass(state.extra), ctx, G);
        const w = readWeights(state.extra, G);
        let lp = logDirichletDensity(w, dirichletPrior);
        for (let g = 0; g < G; g++) if (n[g] > 0) lp += n[g] * Util.log(w[g]);
        return lp;
    };

    return {
        name: 'raserPerSite',
        stateSchema: [
            { slotName: SITE_NU_CLASS_SLOT, kind: 'StringMap' },
            { slotName: SITE_NU_WEIGHT_SLOT, kind: 'RealArray' },
        ],
        requiredConstraints: {},
        logProb,
        operators: [
            siteNuReassignGibbsOperator(gridQ, G, opts.reassignWeight ?? 1, opts.reassignSubsample ?? 1),
            siteNuWeightGibbsOperator(dirichletPrior, G, opts.weightUpdateWeight ?? 1),
        ],
        likelihoodFactorOverrides: new Map([['substitution-felsenstein', subOverride]]),
        sampleInitial: (): Map<string, StateSlot> => new Map<string, StateSlot>([
            [SITE_NU_CLASS_SLOT, { kind: 'StringMap', value: new Map<string, string>() }],   // all cell 0
            [SITE_NU_WEIGHT_SLOT, { kind: 'RealArray', value: new Array(G).fill(1 / G) }],
        ]),
    };
}

/** Inline `MoveDescriptor` for an exact-Gibbs plugin operator (no adapt ⇒ stateless; `paramSlideDescriptor`
 *  can't be reused because it forces `kind:'mh'` + `samples:['param']`). */
function siteNuGibbsDescriptor(o: { name: string; summary: string; samples: EffectClass[]; fixes: string }): MoveDescriptor {
    return {
        name: o.name, cliFlag: `--weight-${o.name}`, weightKey: `weight_${o.name}`, label: o.name,
        tier: 'plugin', owner: 'sampleRaserPersite',
        summary: o.summary, samples: o.samples, preserves: [], kind: 'gibbs',
        policy: 'exact Gibbs full-conditional draw',
        cost: { total: 'N·L·A', span: 'log N', memory: 'N·L', class: 'moderate' },
        gpuKernel: false, batchable: false,
        db: 'gibbs-exact', adapts: false, specRef: '\\secref{raserpersite}',
        modes: ['free-branch-lengths', 'dated-time-tree'],
        chainTypes: ['single', 'replica', 'multi-family'],
        compat: [],
        whenToEnable: 'auto-enabled with its owning model factor', fixes: o.fixes,
        defaultOn: true, defaultWeight: 1,
    };
}

/** Per-site finite-mixture Gibbs reassignment: `p(z_c=g) ∝ w_g · f_c(g)`.  `kind:'gibbs'`. */
class SiteNuReassignGibbsOperator implements Move {
    readonly name = 'siteNu.reassignGibbs';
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
        this.cache = new ColumnLLCache(gridQ);
        this.descriptor = siteNuGibbsDescriptor({
            name: this.name, samples: ['partition'],
            summary: 'Exact per-site Gibbs reassignment over the fixed ν grid.',
            fixes: 'resamples the per-column ν-class assignment',
        });
    }
    propose(state: ChainState, rng: RandomNumberGenerator): { proposed: ChainState; logHR: Real } {
        const ctx = buildClusterContext(state.history);
        const table = this.cache.get(state.history, ctx);
        const logW0 = readWeights(state.extra, this.G).map(x => Util.log(x));
        const assign = readNuClass(state.extra);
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
        patched.set(SITE_NU_CLASS_SLOT, { kind: 'StringMap', value: strMap });
        return { proposed: { history: state.history, extra: patched }, logHR: 0 };
    }
}
export function siteNuReassignGibbsOperator(gridQ: DenseRateMatrix[], G: number, weight: Real, subsample: Real): Operator {
    return new SiteNuReassignGibbsOperator(gridQ, G, weight, subsample);
}

/** Conjugate Gibbs draw of the grid weights `w | z ~ Dirichlet(δ + n)`.  `kind:'gibbs'`. */
class SiteNuWeightGibbsOperator implements Move {
    readonly name = 'siteNu.weightGibbs';
    readonly constraints = { preserves: [] };
    readonly effectClass: EffectClass[] = ['param'];
    readonly kind = 'gibbs' as const;
    readonly weight: Real;
    readonly descriptor: MoveDescriptor;
    constructor(private readonly dirichletPrior: Real[], private readonly G: number, weight: Real) {
        this.weight = weight;
        this.descriptor = siteNuGibbsDescriptor({
            name: this.name, samples: ['param'],
            summary: 'Conjugate Dirichlet draw of the ν-grid mixture weights.',
            fixes: 'resamples the ν-grid mixture weights',
        });
    }
    propose(state: ChainState, rng: RandomNumberGenerator): { proposed: ChainState; logHR: Real } {
        const ctx = buildClusterContext(state.history);
        const n = nuBlockSizes(readNuClass(state.extra), ctx, this.G);
        const post = this.dirichletPrior.map((a, g) => a + n[g]);
        const wNew = sampleDirichlet(post, rng);
        const patched = new Map(state.extra);
        patched.set(SITE_NU_WEIGHT_SLOT, { kind: 'RealArray', value: wNew });
        return { proposed: { history: state.history, extra: patched }, logHR: 0 };
    }
}
export function siteNuWeightGibbsOperator(dirichletPrior: Real[], G: number, weight: Real): Operator {
    return new SiteNuWeightGibbsOperator(dirichletPrior, G, weight);
}

function drawCategoricalLog(logW: Real[], rng: RandomNumberGenerator): number {
    const Z = logSumExp(logW);
    let u = rng();
    for (let i = 0; i < logW.length; i++) { u -= Util.exp(logW[i] - Z); if (u <= 0) return i; }
    return logW.length - 1;
}

// ---------------------------------------------------------------------------------------------
//  Part 2 — the per-site EMPIRICAL-BAYES ν posterior + the shift-branch report.
// ---------------------------------------------------------------------------------------------

/**
 * Per-site posterior-mean switching rate `ν̄_c = Σ_g ν_g · p(z_c=g | data)` under the shared-weight
 * mixture `p(z_c=g | data) ∝ w_g · f_c(g)` — the EMPIRICAL-BAYES site posterior (weight-dominated,
 * calibrated in aggregate; the codon-site-ω `ω̄` analog).  Also returns the per-site posterior
 * `P(ν>0 | data)` (the total weight on the non-static cells).  A cheap accessor (reads the cached
 * per-(column,cell) LL table + the current weights) — NOT the shift-branch report (Part 2b).
 */
export function raserPerSiteNuPosterior(
    cfg: RaserPerSiteConfig, history: ChainState['history'], extra: Map<string, StateSlot>,
): { nuMean: Map<string, number>; pShifting: Map<string, number> } {
    const ctx = buildClusterContext(history);
    const table = new ColumnLLCache(cfg.gridQ).get(history, ctx);
    const w = readWeights(extra, cfg.G);
    const logW0 = w.map(x => Util.log(Math.max(x, 1e-300)));
    const nuMean = new Map<string, number>(), pShifting = new Map<string, number>();
    for (const col of ctx.msa) {
        const key = ctx.colHash.get(col)!;
        const f = table.get(key)!;
        const lp = f.map((fc, g) => logW0[g] + fc);
        const Z = logSumExp(lp);
        const p = lp.map(l => Util.exp(l - Z));
        let mean = 0, ps = 0;
        for (let g = 0; g < cfg.G; g++) { mean += cfg.nuGrid[g] * p[g]; if (cfg.nuGrid[g] > 0) ps += p[g]; }
        nuMean.set(key, mean); pShifting.set(key, ps);
    }
    return { nuMean, pShifting };
}

/**
 * One shift-branch report sample: for each column, decode the hidden rate class at every node
 * under the column's ASSIGNED cell Q^{(z_c)} (via `sampleAncestralColumn`, K inner draws), and tally
 * the per-branch ENDPOINT class-change indicator P(class(u)≠class(v)).  Returns, per coord-key: the
 * per-branch switch fraction (branchKey → fraction of the K draws with a class change) — the
 * denominator is K.  The class is decoded with `augSymToClass(s, cfg.A)` (the BASE alphabet size,
 * NOT blockSize=m·A — see the module header).  Averaging these samples over the MCMC trace (with z_c
 * resampled each sweep) integrates z_c out.  Runs OUT of the hot loop (recorded samples only).
 */
export function raserShiftReportSample(
    cfg: RaserPerSiteConfig, history: ChainState['history'], extra: Map<string, StateSlot>,
    rng: RandomNumberGenerator, K: number = 8,
): Map<string, Map<number, number>> {
    const ctx = buildClusterContext(history);
    const nuClass = readNuClass(extra);
    // prefels per (cell, branch-length epoch) — but branch lengths are fixed within a call.
    const prefelsByCell = new Map<number, PrecomputedFelsensteinParams>();
    const prefelsFor = (g: number): PrecomputedFelsensteinParams => {
        let pf = prefelsByCell.get(g);
        if (!pf) { pf = precomputeFelsensteinParams(cfg.gridQ[g], history.branchLength, history.tree, ctx.root); prefelsByCell.set(g, pf); }
        return pf;
    };
    const out = new Map<string, Map<number, number>>();
    for (const col of ctx.msa) {
        const key = ctx.colHash.get(col)!;
        const g = nuClass.get(key) ?? 0;
        const pf = prefelsFor(g);
        const res = ColumnResidues(col, history.seqs);
        const present = ColumnNodes(col);
        const branchSwitch = new Map<number, number>();
        for (let k = 0; k < K; k++) {
            const sampled = sampleAncestralColumn(pf, col, res, history.tree, ctx.root, rng);
            const classOf = new Map<Node, number>();
            for (const [node, augSym] of sampled) classOf.set(node, augSymToClass(augSym, cfg.A));
            for (const [parent, children] of pf.parentToChildrenMap) {
                if (!present.has(parent) || !classOf.has(parent)) continue;
                for (const child of children) {
                    if (!present.has(child) || !classOf.has(child)) continue;
                    const bk = makeBranchKey(parent, child);
                    const switched = classOf.get(parent) !== classOf.get(child) ? 1 : 0;
                    branchSwitch.set(bk, (branchSwitch.get(bk) ?? 0) + switched / K);
                }
            }
        }
        out.set(key, branchSwitch);
    }
    return out;
}

/**
 * Accumulate the shift-branch report over an array of recorded MCMC samples (each a
 * `{history, extra}`).  Returns, per coord-key, the per-branch posterior shift probability
 * (averaged over samples × inner draws) and the aggregate per-site P(any shift).  This is the
 * `node-label` (shift branches) + `site-quantity` (per-site shift probability) report.
 */
export function accumulateRaserShiftReport(
    cfg: RaserPerSiteConfig, samples: { history: ChainState['history']; extra: Map<string, StateSlot> }[],
    rng: RandomNumberGenerator, K: number = 8,
): { perBranch: Map<string, Map<number, number>>; perSiteAnyShift: Map<string, number> } {
    const perBranch = new Map<string, Map<number, number>>();
    if (samples.length === 0) return { perBranch, perSiteAnyShift: new Map() };
    for (const s of samples) {
        const one = raserShiftReportSample(cfg, s.history, s.extra, rng, K);
        for (const [key, bs] of one) {
            let acc = perBranch.get(key);
            if (!acc) { acc = new Map(); perBranch.set(key, acc); }
            for (const [bk, p] of bs) acc.set(bk, (acc.get(bk) ?? 0) + p / samples.length);
        }
    }
    const perSiteAnyShift = new Map<string, number>();
    for (const [key, bs] of perBranch) {
        // P(any shift on the site) ≈ 1 − Π_branch (1 − p_branch)  (independence approximation across branches).
        let noneProb = 1;
        for (const p of bs.values()) noneProb *= (1 - Math.min(1, Math.max(0, p)));
        perSiteAnyShift.set(key, 1 - noneProb);
    }
    return { perBranch, perSiteAnyShift };
}

// ---------------------------------------------------------------------------------------------
//  Part 2c — the EXPECTED SWITCH-COUNT report (full Nielsen-2002 stochastic mapping).
//
//  The endpoint indicator (Part 2b) reports only P(class(u)≠class(v)) at the branch ENDPOINTS.  The
//  expected NUMBER of class switches ALONG a branch is the strict superset (a branch can carry ≥2
//  switches yet return to its starting class ⇒ the endpoint indicator misses them): given the sampled
//  compound endpoint states (a at the parent, b at the child), the branch length t, and the cell's
//  compound generator Q, it is the Minin & Suchard (2008) "robust counting" conditional expectation
//
//      E[#switches | X(0)=a, X(t)=b] = [∫₀ᵗ e^{Qs} B e^{Q(t−s)} ds]_{a,b} / [e^{Qt}]_{a,b},
//
//  where the register matrix B = L∘Q masks Q to the CLASS-CHANGING transitions only
//  (L_{ij}=1 iff class(i)≠class(j); class(s)=⌊s/A⌋ — for the RASER compound these are exactly the
//  residue-preserving switch transitions (k,x)→(l,x) at rate ν·w_l, so ν=0 ⇒ B≡0 ⇒ 0 switches).  The
//  inner integral is evaluated by the Van Loan (1978) block-triangular matrix exponential
//
//      exp( [[Qt, Bt],[0, Qt]] ) = [[ e^{Qt},  ∫₀ᵗ e^{Qs} B e^{Q(t−s)} ds ],[ 0,  e^{Qt} ]],
//
//  whose top-right block IS the integral (one 2n×2n expm per (cell, branch length); n = m·A).
//  Averaging over the K ancestral draws integrates the endpoint states out; averaging over the MCMC
//  trace (with z_c resampled each sweep) integrates z_c out.  Renders through the `node-quantity`
//  renderer.  `\cite{Nielsen2002,MininSuchard2008}`.
// ---------------------------------------------------------------------------------------------

/** Class-change register `B = L∘Q` for the compound layout `s = k·A + x` (class = ⌊s/A⌋):
 *  `B_{ij}=Q_{ij}` when `class(i)≠class(j)` (i≠j), else 0 — the CLASS-CHANGING transition rates.
 *  For the RASER compound these are precisely the switch-part rates, so `B≡0` at ν=0. */
export function classSwitchRegister(Q: number[][], A: number): number[][] {
    const n = Q.length;
    const B = Array.from({ length: n }, () => new Array<number>(n).fill(0));
    for (let i = 0; i < n; i++) {
        const ci = Math.floor(i / A);
        for (let j = 0; j < n; j++) {
            if (i === j) continue;
            if (Math.floor(j / A) !== ci) B[i][j] = Q[i][j];
        }
    }
    return B;
}

/** Van Loan (1978) evaluation of the labelled-transition expected-count kernel: for generator `Q`,
 *  register `B`, and branch length `t`, returns `P = e^{Qt}` and
 *  `integral = ∫₀ᵗ e^{Qs} B e^{Q(t−s)} ds` (the bottom-right / top-right blocks of the block-triangular
 *  matrix exponential `exp([[Qt,Bt],[0,Qt]])`).  Then, for endpoint states a,b,
 *  `E[#labelled transitions | X(0)=a, X(t)=b] = integral_{a,b} / P_{a,b}` (Minin & Suchard 2008). */
export function vanLoanTransitionIntegral(Q: number[][], B: number[][], t: number): { P: number[][]; integral: number[][] } {
    const n = Q.length;
    const M = Array.from({ length: 2 * n }, () => new Array<number>(2 * n).fill(0));
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
        M[i][j] = Q[i][j] * t;             // top-left  = Qt
        M[i][j + n] = B[i][j] * t;         // top-right = (tB)  ⇒ the u=s/t substitution folds t into B
        M[i + n][j + n] = Q[i][j] * t;     // bottom-right = Qt
    }
    const E = math.expm(math.matrix(M)).toArray() as number[][];
    const P = Array.from({ length: n }, () => new Array<number>(n).fill(0));
    const integral = Array.from({ length: n }, () => new Array<number>(n).fill(0));
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
        P[i][j] = E[i + n][j + n];
        integral[i][j] = E[i][j + n];
    }
    return { P, integral };
}

/** `E[#class-switches | X(0)=a, X(t)=b]` for one branch from a precomputed Van Loan `{P,integral}`.
 *  Guards a numerically-tiny / non-positive endpoint transition prob (⇒ 0) and clamps small negative
 *  integral noise (⇒ 0). */
export function expectedSwitchCountFromVanLoan(vl: { P: number[][]; integral: number[][] }, a: number, b: number): number {
    const p = vl.P[a][b];
    if (!(p > 1e-300)) return 0;
    const c = vl.integral[a][b] / p;
    return c > 0 ? c : 0;
}

/**
 * One expected-switch-COUNT report sample — the full-Nielsen-2002 strict superset of the endpoint
 * indicator {@link raserShiftReportSample}.  For each column, decode the hidden rate class at every
 * node under the column's ASSIGNED cell Q^{(z_c)} via `sampleAncestralColumn` (K inner draws), and for
 * each branch accumulate `E[#class-switches | sampled endpoint states, branch length, Q^{(z_c)}]`
 * (Van Loan / Minin-Suchard 2008).  Returns, per coord-key: branchKey → mean expected switch count
 * over the K draws.  Averaging over the MCMC trace (z_c resampled each sweep) integrates z_c out.
 * The compound generator + its class-change register are built once per cell, and the Van Loan
 * `{P,integral}` cached per (cell, branch length).  Runs OUT of the hot loop (recorded samples only).
 */
export function raserSwitchCountSample(
    cfg: RaserPerSiteConfig, history: ChainState['history'], extra: Map<string, StateSlot>,
    rng: RandomNumberGenerator, K: number = 8,
): Map<string, Map<number, number>> {
    const ctx = buildClusterContext(history);
    const nuClass = readNuClass(extra);
    // Per cell: the compound generator Q^{(g)} + its class-change register B^{(g)} (built once).
    const cellQB = new Map<number, { Q: number[][]; B: number[][] }>();
    const cellData = (g: number): { Q: number[][]; B: number[][] } => {
        let qb = cellQB.get(g);
        if (!qb) {
            const Q = cfg.gridQ[g].getMatrix().toArray() as number[][];
            qb = { Q, B: classSwitchRegister(Q, cfg.A) };
            cellQB.set(g, qb);
        }
        return qb;
    };
    // Per (cell, branch length) Van Loan matrices (branch lengths are fixed within this call).
    const vlCache = new Map<string, { P: number[][]; integral: number[][] }>();
    const vlFor = (g: number, t: number): { P: number[][]; integral: number[][] } => {
        const key = `${g}|${t}`;
        let vl = vlCache.get(key);
        if (!vl) { const { Q, B } = cellData(g); vl = vanLoanTransitionIntegral(Q, B, t); vlCache.set(key, vl); }
        return vl;
    };
    // prefels per cell (for the ancestral decode of the endpoint compound states).
    const prefelsByCell = new Map<number, PrecomputedFelsensteinParams>();
    const prefelsFor = (g: number): PrecomputedFelsensteinParams => {
        let pf = prefelsByCell.get(g);
        if (!pf) { pf = precomputeFelsensteinParams(cfg.gridQ[g], history.branchLength, history.tree, ctx.root); prefelsByCell.set(g, pf); }
        return pf;
    };
    const out = new Map<string, Map<number, number>>();
    for (const col of ctx.msa) {
        const key = ctx.colHash.get(col)!;
        const g = nuClass.get(key) ?? 0;
        const pf = prefelsFor(g);
        const res = ColumnResidues(col, history.seqs);
        const present = ColumnNodes(col);
        const branchCount = new Map<number, number>();
        for (let k = 0; k < K; k++) {
            const sampled = sampleAncestralColumn(pf, col, res, history.tree, ctx.root, rng);
            for (const [parent, children] of pf.parentToChildrenMap) {
                if (!present.has(parent) || !sampled.has(parent)) continue;
                for (const child of children) {
                    if (!present.has(child) || !sampled.has(child)) continue;
                    const bk = makeBranchKey(parent, child);
                    const t = history.branchLength.get(bk);
                    if (t === undefined || !(t > 0)) continue;
                    const c = expectedSwitchCountFromVanLoan(vlFor(g, t), sampled.get(parent)!, sampled.get(child)!);
                    branchCount.set(bk, (branchCount.get(bk) ?? 0) + c / K);
                }
            }
        }
        out.set(key, branchCount);
    }
    return out;
}

/**
 * Accumulate the expected-switch-COUNT report over an array of recorded MCMC samples.  Returns, per
 * coord-key, the per-branch posterior-mean expected switch count (averaged over samples × inner
 * draws) — the `node-quantity` per-site report — plus the per-branch TOTAL expected switch count
 * summed over sites (the aggregate `node-quantity` map the CLI renders through the node renderer).
 */
export function accumulateRaserSwitchCountReport(
    cfg: RaserPerSiteConfig, samples: { history: ChainState['history']; extra: Map<string, StateSlot> }[],
    rng: RandomNumberGenerator, K: number = 8,
): { perSiteBranch: Map<string, Map<number, number>>; perBranchTotal: Map<number, number> } {
    const perSiteBranch = new Map<string, Map<number, number>>();
    const perBranchTotal = new Map<number, number>();
    if (samples.length === 0) return { perSiteBranch, perBranchTotal };
    for (const s of samples) {
        const one = raserSwitchCountSample(cfg, s.history, s.extra, rng, K);
        for (const [key, bc] of one) {
            let acc = perSiteBranch.get(key);
            if (!acc) { acc = new Map(); perSiteBranch.set(key, acc); }
            for (const [bk, c] of bc) {
                acc.set(bk, (acc.get(bk) ?? 0) + c / samples.length);
                perBranchTotal.set(bk, (perBranchTotal.get(bk) ?? 0) + c / samples.length);
            }
        }
    }
    return { perSiteBranch, perBranchTotal };
}
