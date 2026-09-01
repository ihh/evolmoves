/**
 * S2 full BRANCH-SITE ω model (Yang-Nielsen 2002 / Zhang-Nielsen-Yang 2005 improved branch-site
 * test, "model A") — the site×branch composition of the two shipped codon plugins.  A per-column
 * 4-class mixture whose per-class factor is a BRANCH-MASKED Route-A Felsenstein pruning: each
 * site-class assigns a per-branch ω that depends jointly on the site-class AND on
 * foreground/background branch status.
 *
 * ## The 4 site-classes (Zhang-Nielsen-Yang 2005 Table 1)
 *
 *   | class | background ω | foreground ω |
 *   |-------|--------------|--------------|
 *   | 0     | ω0 (< 1)     | ω0           |   purifying on all branches
 *   | 1     | 1  (neutral) | 1            |   neutral on all branches
 *   | 2a    | ω0           | ω2 (≥ 1)     |   purifying bg, positive-selection fg
 *   | 2b    | 1            | ω2 (≥ 1)     |   neutral   bg, positive-selection fg
 *
 * So a fraction of sites (classes 2a, 2b) get ω2 ≥ 1 ONLY on the foreground branches — the
 * signature the branch-site test detects.  There are exactly THREE distinct generators
 * `Q(ω0), Q(1), Q(ω2)`; each site-class is a per-branch splice of two of them.
 *
 * ## Composition of two shipped plugins (the FIRST two-plugin composition; owns ONE factor)
 *
 *   - the MIXTURE half — per-column class allocation (StringMap), conjugate Dirichlet weights
 *     `p ~ Dir(δ+n)`, per-site reassignment Gibbs `p(z_c=k) ∝ p_k f_c(k)` — is the codon-site-ω
 *     pattern (`ts/substmodels/codon-site-omega.ts`), here with G=4 site-classes;
 *   - the per-BRANCH-DISPATCH half — `foregroundBranchSet` + `branchMaskedPrefels` (Route-A
 *     per-branch prefels splice) — is the branch-ω pattern (`ts/substmodels/branch-omega.ts`),
 *     here supplying the per-class branch→matrix assignment.
 *
 * The substitution factor is `Σ_columns log Σ_{k∈{0,1,2a,2b}} p_k · P(col | branch-masked prefels
 * for class k)` — realised in the augmented representation: the override scores the ASSIGNED class
 * `table[z_c]` per column (NOT a marginalised sum); the mixture is recovered by integrating z out,
 * exactly as codon-site-ω does.
 *
 * ## The ω-KEYED cache (landmine — NOT a copy of codon-site-ω's ColumnLLCache)
 *
 * codon-site-ω's `ColumnLLCache` takes a FIXED `gridQ` at construction because its ω-grid is
 * fixed.  Here ω0 and ω2 are SAMPLED, so the 3 base matrices AND the 4 branch-masked prefels must
 * rebuild on every ω change.  {@link BranchSiteColumnLLCache} therefore keys on
 * `${ω0}|${ω2}|${branchSig}` and rebuilds `[Q(ω0),Q(1),Q(ω2)]` + the 4 `branchMaskedPrefels` on a
 * miss (reading ω0/ω2 from `extra`, never from a closed-over initial value).  This is the
 * branch-ω "fingerprint must include the ω-vector" landmine, but stronger because the cache also
 * holds the derived per-column table.
 *
 * ## Constraints (baked defaults, from the verified design's open-question resolutions)
 *
 *   - ω2 ≥ 1 is enforced as a −∞ reject in `logProb` (the positive-selection semantics of the
 *     branch-site test; without it classes 2a/2b lose meaning).  NOT enforced inside the slide's
 *     `propose` (that would corrupt the multiplicative-kernel Hastings symmetry) — the runner's
 *     accept rule turns the −∞ target into an auto-reject.
 *   - ω0 > 0 is UNCONSTRAINED (matching branch-ω, letting the data pull ω0 below 1).  PAML's named
 *     branch-site test hard-caps ω0 ∈ (0,1); to adopt that convention, add `ω0 ≥ 1 ? -∞` to
 *     `logProb` — a one-line change, deliberately not the default here.
 *   - The node-label output (foreground branches) is the FIXED user annotation (deterministic),
 *     unlike RASER's SAMPLED shift-branches.
 *
 * FIXED-ALIGNMENT and FIXED-TOPOLOGY v1 (z is column-keyed; the foreground set is topology-keyed).
 *
 * `\cite{ZhangNielsenYang2005,YangNielsen1998,KosakovskyPondEtAl2011}`.
 */
import { History } from '../history';
import { ChainState, StateSlot, LogTargetTerm, Operator, OperatorAdaptArgs, EffectClass, LikelihoodFactorOverride } from '../priors';
import { type Move } from '../moves/move';
import { paramSlideDescriptor, type MoveDescriptor } from '../moves/move-descriptor';
import { ColumnLogProb } from '../felsenstein';
import { ColumnResidues } from '../msa';
import { buildClusterContext, ClusterContext } from '../cluster/cluster-likelihood';
import { DenseRateMatrix } from '../submat';
import { buildGY94RateMatrix, GammaPrior, logGammaDensity, N_SENSE_CODONS } from './goldman-yang';
import { branchMaskedPrefels, foregroundBranchSet, BranchOmegaMode } from './branch-omega';
import { sampleDirichlet, logDirichletDensity } from './gtr';
import { resolveClades } from '../timetree/monophyly';
import { BranchKey, Node } from '../tree';
import { TKF92Params } from '../tkf';
import { Real, RandomNumberGenerator, logSumExp , Util } from '../mathutil';
import { branchSiteColumnChangingRepair } from './branch-site-omega-repair';

// ---------------------------------------------------------------------------------------------
//  Slots
// ---------------------------------------------------------------------------------------------

/** coord-key → site-class-index (decimal string, 0..3 = {0, 1, 2a, 2b}); a column absent ⇒ class 0. */
export const BRANCH_SITE_OMEGA_CLASS_SLOT = 'branchSite.siteClass';
/** Length-4 `[p_0, p_1, p_2a, p_2b]` — the Dirichlet site-class weights. */
export const BRANCH_SITE_OMEGA_WEIGHT_SLOT = 'branchSite.weights';
/** Length-2 `[ω0, ω2]` — the two sampled dN/dS ratios (ω1 ≡ 1 is fixed, not a slot). */
export const BRANCH_SITE_OMEGA_PARAMS_SLOT = 'branchSite.omegas';

/** The number of site-classes (0, 1, 2a, 2b). */
export const N_SITE_CLASSES = 4;

/** Read the per-column site-class assignment (coord-key → class index 0..3); missing ⇒ class 0. */
export function readSiteClass(extra: Map<string, StateSlot>): Map<string, number> {
    const m = extra.get(BRANCH_SITE_OMEGA_CLASS_SLOT)?.value as Map<string, string> | undefined;
    const out = new Map<string, number>();
    if (m) for (const [k, v] of m) out.set(k, parseInt(v, 10));
    return out;
}

/** Read the site-class weights (length 4); missing ⇒ uniform. */
export function readWeights(extra: Map<string, StateSlot>): Real[] {
    const w = extra.get(BRANCH_SITE_OMEGA_WEIGHT_SLOT)?.value as number[] | undefined;
    return (w && w.length === N_SITE_CLASSES) ? w : new Array(N_SITE_CLASSES).fill(1 / N_SITE_CLASSES);
}

/** Read the two sampled ω's `[ω0, ω2]`; missing ⇒ `fallback`. */
export function readOmegas(extra: Map<string, StateSlot>, fallback: [Real, Real]): [Real, Real] {
    const v = extra.get(BRANCH_SITE_OMEGA_PARAMS_SLOT)?.value as number[] | undefined;
    return (v && v.length === 2) ? [v[0], v[1]] : fallback;
}

/** FULL-length-4 site-class occupancy counts (INCLUDING zero-count classes — required for the
 *  conjugate Dirichlet posterior + `log p_k`). */
export function siteClassBlockSizes(siteClass: Map<string, number>, ctx: ClusterContext): number[] {
    const n = new Array<number>(N_SITE_CLASSES).fill(0);
    for (const col of ctx.msa) {
        const k = siteClass.get(ctx.colHash.get(col)!) ?? 0;
        if (k >= 0 && k < N_SITE_CLASSES) n[k] += 1;
    }
    return n;
}

// ---------------------------------------------------------------------------------------------
//  SITE_CLASS_OF — the 4 branch→gridQ-index tables
// ---------------------------------------------------------------------------------------------

/** gridQ index constants into `[Q(ω0), Q(1), Q(ω2)]` — the three distinct GY94 generators. */
export const GRIDQ_OMEGA0 = 0;   // Q(ω0), purifying
export const GRIDQ_ONE = 1;      // Q(1),  neutral
export const GRIDQ_OMEGA2 = 2;   // Q(ω2), positive-selection (foreground)

/**
 * The 4 site-class branch→gridQ-index builders, keyed by site-class label.  Each returns a
 * `classOf: (b) => index` mapping a branch to its gridQ index (into `[Q(ω0),Q(1),Q(ω2)]`) GIVEN
 * the foreground set `fg`.  Encoded as one explicit table so the single most error-prone cell —
 * class-2b BACKGROUND = Q(1) = index 1 (NOT Q(ω0)=0, a copy-paste from 2a would get this wrong) —
 * is visible in one place, not derived.  (Zhang-Nielsen-Yang 2005 Table 1.)
 */
export const SITE_CLASS_OF: ((fg: Set<BranchKey>) => (b: BranchKey) => number)[] = [
    // class 0: ω0 on every branch (fg and bg).
    (_fg) => (_b) => GRIDQ_OMEGA0,
    // class 1: ω1 ≡ 1 on every branch.
    (_fg) => (_b) => GRIDQ_ONE,
    // class 2a: bg = ω0, fg = ω2.
    (fg) => (b) => (fg.has(b) ? GRIDQ_OMEGA2 : GRIDQ_OMEGA0),
    // class 2b: bg = 1, fg = ω2.   (BACKGROUND IS Q(1)=index 1, NOT Q(ω0).)
    (fg) => (b) => (fg.has(b) ? GRIDQ_OMEGA2 : GRIDQ_ONE),
];

// ---------------------------------------------------------------------------------------------
//  The ω-keyed per-(column, site-class) log-likelihood cache
// ---------------------------------------------------------------------------------------------

/** A cheap fingerprint of the branch lengths (+ implicitly the topology, since the keys ARE the
 *  branches): rebuild only on a treeScale / topology change. */
function branchLengthSignature(branchLength: Map<number, number>): string {
    return [...branchLength.entries()].sort((a, b) => a[0] - b[0]).map(([k, v]) => `${k}:${v}`).join(',');
}

/**
 * Caches the per-(column, site-class) column log-likelihood `f_c(k)` = `ColumnLogProb(c |
 * branch-masked prefels for class k)`, for the 4 site-classes.
 *
 * Unlike codon-site-ω's `ColumnLLCache` (which takes a FIXED gridQ at construction), this cache is
 * ω-KEYED: ω0 and ω2 are sampled, so on an `(ω0, ω2, branchSig)` miss it rebuilds the 3 base
 * matrices `[Q(ω0),Q(1),Q(ω2)]` and the 4 `branchMaskedPrefels` (one per site-class classOf), then
 * fills the `[#cols][4]` table.  The reassign sweep and the override just READ this table.
 *
 * v1 builds one full `precomputeFelsensteinParams` per gridQ element inside each of the 4
 * `branchMaskedPrefels` calls (up to 3×4 = 12 codon eigendecompositions per miss); "build the 3
 * base prefels once and splice 4 branch-maps" (→ 3 precomputes + 4 map-merges) is the named v1.1
 * perf follow-on.  At 61 codons this per-slide cost is the axis to watch at protein/codon scale
 * (cf. [[tkfdp-reassign-protein-cost]]).
 */
/**
 * Identity of the MSA's COLUMN SET, for cache invalidation.
 *
 * Combines the column count with a 64-bit FNV-1a rolling hash (two 32-bit lanes) over the coord
 * keys in MSA order, so both a changed number of columns and a re-homologised same-size alignment
 * invalidate.  A rolling hash avoids allocating a signature string proportional to the whole
 * alignment on every likelihood evaluation; `BranchSiteColumnLLCache.get` additionally compares
 * `table.size` against the column count, so a count change is caught exactly rather than by hash.
 */
function columnSetSignature(ctx: ClusterContext): string {
    let h1 = 0x811c9dc5, h2 = 0x01000193;
    for (const col of ctx.msa) {
        const key = ctx.colHash.get(col)!;
        for (let i = 0; i < key.length; i++) {
            const c = key.charCodeAt(i);
            h1 = Math.imul(h1 ^ c, 0x01000193) >>> 0;
            h2 = Math.imul(h2 + c, 0x85ebca6b) >>> 0;
        }
        h1 = Math.imul(h1 ^ 0x2c, 0x01000193) >>> 0;   // separator, so ["ab","c"] != ["a","bc"]
        h2 = Math.imul(h2 + 0x2c, 0x85ebca6b) >>> 0;
    }
    return `${ctx.msa.length}:${h1.toString(36)}${h2.toString(36)}`;
}

export class BranchSiteColumnLLCache {
    private sig: string | null = null;
    private table = new Map<string, number[]>();   // coord-key → [f_c(k) for k in 0..3]
    constructor(
        private readonly kappa: Real,
        private readonly codonFreqs: Real[],
        private readonly normalize: boolean,
        private readonly foregroundOf: (history: History, root: Node) => Set<BranchKey>,
    ) {}

    /**
     * The `[#cols][4]` table under the given `(ω0, ω2)`.  Rebuilds on an
     * `(ω0, ω2, branchSig, columnSig)` miss.
     *
     * The column signature is LOAD-BEARING under `--branch-site-omega-moving`: `alignBranch` /
     * `alignNode` change the alignment's coordinate keys without necessarily changing ω or any
     * branch length, so a signature over `(ω0, ω2, branchLengths)` alone went on serving a table
     * built for the PREVIOUS column set.  The next target evaluation or site-class Gibbs sweep
     * then looked up a coordinate key that table never had and dereferenced `undefined`,
     * terminating the run after an accepted realignment (issue #43).
     */
    get(history: ChainState['history'], ctx: ClusterContext, omega0: Real, omega2: Real): Map<string, number[]> {
        const s = `${omega0}|${omega2}|${branchLengthSignature(history.branchLength)}` +
                  `|${columnSetSignature(ctx)}`;
        if (s !== this.sig || this.table.size !== ctx.msa.length) {
            const gridQ: DenseRateMatrix[] = [
                buildGY94RateMatrix(omega0, this.kappa, this.codonFreqs, this.normalize),   // Q(ω0)
                buildGY94RateMatrix(1, this.kappa, this.codonFreqs, this.normalize),        // Q(1)
                buildGY94RateMatrix(omega2, this.kappa, this.codonFreqs, this.normalize),   // Q(ω2)
            ];
            const fg = this.foregroundOf(history, ctx.root);
            // One branch-masked prefels per site-class (each splices two of the 3 generators).
            const prefels = SITE_CLASS_OF.map(build => branchMaskedPrefels(gridQ, history, ctx.root, build(fg)));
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

// ---------------------------------------------------------------------------------------------
//  The shared config
// ---------------------------------------------------------------------------------------------

export interface BranchSiteOmegaOpts {
    /** 61 codon equilibrium frequencies (from the `-m` model); default uniform. */
    codonFreqs?: Real[];
    /** Fixed ts/tv ratio κ (default 2). */
    kappa?: Real;
    /** Foreground taxon names (the clade whose branch/subtree carries ω2 in classes 2a/2b).
     *  Required unless `foregroundSetOverride` is given (test-only). */
    foregroundTaxa?: string[];
    /** stem (single edge into the clade) or clade (the whole subtree + stem).  Default stem. */
    mode?: BranchOmegaMode;
    /**
     * The foreground branch set, passed DIRECTLY (bypassing `foregroundBranchSet`/`foregroundTaxa`).
     * TEST-ONLY escape hatch — the R3 empty-foreground reduction needs `new Set()`, which
     * `foregroundBranchSet` cannot produce (whole-tree stem throws).  Ignored when unset.
     */
    foregroundSetOverride?: Set<BranchKey>;
    /** Initial `[ω0, ω2]` (default `[0.4, 2.0]`). */
    initialOmegas?: [Real, Real];
    /** Gamma prior on ω0 (default {shape:1, rate:1}, mean 1). */
    omega0Prior?: GammaPrior;
    /** Gamma prior on ω2 (default {shape:1, rate:1}, mean 1); the ω2 ≥ 1 reject applies on top. */
    omega2Prior?: GammaPrior;
    /** Symmetric Dirichlet concentration δ on the 4 site-class weights (default 1). */
    dirichletConc?: Real;
    /** GY94 unit-rate normalisation (default true). */
    normalize?: boolean;
    /** Move weights. */
    reassignWeight?: Real; weightUpdateWeight?: Real; omega0Weight?: Real; omega2Weight?: Real;
    /** Fraction of columns swept per reassignment call (default 1 = full systematic scan). */
    reassignSubsample?: Real;
    /** Initial RW step σ for the ω slides (default 0.3; adapted in burn-in). */
    initialSigma?: Real;
    /**
     * The base TKF92 params — enables MOVING-ALIGNMENT column co-sampling
     * (`\secref{branchsite-moving-align}`): when provided, the term declares
     * `realignDecoupledFactors` + `onHistoryProposed` (the born-only column repair) so
     * alignBranch/alignNode co-sample the alignment.  ABSENT ⇒ fixed-alignment v1
     * (the repair fields are not present ⇒ bit-identical).  Must be the SAME `params.sub` the
     * runner's decoupled realign scores with.  Topology stays fixed (the foreground clade is
     * topology-keyed and only well-defined where it is monophyletic — see the module deferral note).
     * NOT JSON-serializable ⇒ the term-codec injects it from `ctx.base` when {@link moving} is set.
     */
    base?: TKF92Params;
    /** Serializable moving-alignment intent flag (the term-codec injects {@link base} from ctx.base
     *  when this is set).  Default false ⇒ fixed-alignment. */
    moving?: boolean;
}

export interface BranchSiteOmegaConfig {
    kappa: Real;
    codonFreqs: Real[];
    normalize: boolean;
    delta: Real;
    dirichletPrior: Real[];
    initialOmegas: [Real, Real];
    omega0Prior: GammaPrior;
    omega2Prior: GammaPrior;
    /** Resolves the foreground branch set for a history/root (cached; from taxa or the override). */
    foregroundOf: (history: History, root: Node) => Set<BranchKey>;
}

/** Build the shared config (validation + the cached foreground resolver). */
export function buildBranchSiteOmegaConfig(opts: BranchSiteOmegaOpts): BranchSiteOmegaConfig {
    const kappa = opts.kappa ?? 2;
    const normalize = opts.normalize ?? true;
    const delta = opts.dirichletConc ?? 1;
    const codonFreqs = opts.codonFreqs ?? new Array(N_SENSE_CODONS).fill(1 / N_SENSE_CODONS);
    if (codonFreqs.length !== N_SENSE_CODONS) throw new Error(`branchSiteOmegaPrior: expected ${N_SENSE_CODONS} codon frequencies, got ${codonFreqs.length}`);
    if (!(delta > 0)) throw new Error(`branchSiteOmegaPrior: dirichletConc must be positive, got ${delta}`);
    const initialOmegas: [Real, Real] = opts.initialOmegas ?? [0.4, 2.0];
    for (const w of initialOmegas) if (!(w > 0) || !Number.isFinite(w)) throw new Error(`branchSiteOmegaPrior: ω must be finite > 0, got ${w}`);
    const omega0Prior: GammaPrior = opts.omega0Prior ?? { shape: 1, rate: 1 };
    const omega2Prior: GammaPrior = opts.omega2Prior ?? { shape: 1, rate: 1 };

    const mode: BranchOmegaMode = opts.mode ?? 'stem';
    // Foreground resolved ONCE (fixed-topology v1), against the SAME root the likelihood uses.
    // TEST-ONLY override bypasses foregroundBranchSet (the empty-fg R3 reduction, which
    // foregroundBranchSet cannot produce — whole-tree stem throws).
    let fgSet: Set<BranchKey> | null = null;
    const foregroundOf = (history: History, root: Node): Set<BranchKey> => {
        if (opts.foregroundSetOverride !== undefined) return opts.foregroundSetOverride;
        if (fgSet === null) {
            if (!opts.foregroundTaxa || opts.foregroundTaxa.length === 0) throw new Error('branchSiteOmegaPrior: foregroundTaxa is required (the foreground branch/clade), or pass foregroundSetOverride (test-only)');
            const leafSet = resolveClades([{ taxa: opts.foregroundTaxa }], history)[0];
            fgSet = foregroundBranchSet(leafSet, history.tree, root, mode);   // throws (whole-tree stem) at first eval
        }
        return fgSet;
    };

    return {
        kappa, codonFreqs, normalize, delta,
        dirichletPrior: new Array<Real>(N_SITE_CLASSES).fill(delta),
        initialOmegas, omega0Prior, omega2Prior, foregroundOf,
    };
}

// ---------------------------------------------------------------------------------------------
//  The ω slide (multiplicative log-space RW MH on ω0 or ω2)
// ---------------------------------------------------------------------------------------------

function stdNormal(rng: RandomNumberGenerator): Real {
    const u1 = Math.max(rng(), 1e-300), u2 = rng();
    return Math.sqrt(-2 * Util.log(u1)) * Util.cos(2 * Math.PI * u2);
}

/** Multiplicative log-space RW MH on ONE element (index 0=ω0, 1=ω2) of the omegas array.  Returns
 *  only the proposal Hastings ratio `log(x'/x)` (the Jacobian of the multiplicative kernel; the
 *  Gaussian is symmetric in log-space and cancels); the runner adds the target + prior deltas.
 *  The ω2 ≥ 1 constraint is NOT enforced here (it lives in `logProb` as a −∞ reject, so the
 *  Hastings symmetry stays intact — see the module header). */
class OmegaSlideOperator implements Move {
    readonly constraints = { preserves: [] };
    readonly effectClass: EffectClass[] = ['param'];
    readonly weight: Real;
    readonly kind = 'mh' as const;
    readonly name: string;
    readonly descriptor: MoveDescriptor;
    private logSigma: Real;
    private readonly targetRate = 0.44;
    constructor(private readonly index: 0 | 1, private readonly fallback: [Real, Real], weight: Real, initialSigma: Real) {
        // No term-name prefix: the runner displays `${termName}.${op.name}` ⇒ `branchSiteOmega.omega0Slide`.
        this.name = index === 0 ? 'omega0Slide' : 'omega2Slide';
        this.weight = weight; this.logSigma = Util.log(initialSigma);
        this.descriptor = paramSlideDescriptor({
            name: this.name, cliFlag: `--weight-${this.name}`, weightKey: `weight_${this.name}`, label: this.name,
            summary: `Multiplicative log-space random-walk Metropolis slide on branch-site ω${index === 0 ? '0' : '2'}.`,
            owner: 'branchSiteOmega', specRef: '\\secref{branchsite}',
        });
    }
    /** Explicit adaptation state (the `logSigma` step size) — checkpoint-serializable, not buried in a closure. */
    serializeState(): { logSigma: number } { return { logSigma: this.logSigma }; }
    restoreState(state: unknown): void { this.logSigma = (state as { logSigma: number }).logSigma; }
    propose(state: ChainState, rng: RandomNumberGenerator): { proposed: ChainState; logHR: Real } {
        const cur = readOmegas(state.extra, this.fallback);
        const x = cur[this.index];
        const xNew = x * Util.exp(Util.exp(this.logSigma) * stdNormal(rng));
        const next: [Real, Real] = [cur[0], cur[1]];
        next[this.index] = xNew;
        const patched = new Map(state.extra);
        patched.set(BRANCH_SITE_OMEGA_PARAMS_SLOT, { kind: 'RealArray', value: next });
        return { proposed: { history: state.history, extra: patched }, logHR: Util.log(xNew) - Util.log(x) };
    }
    adapt(args: OperatorAdaptArgs): void {
        if (!args.isBurnIn) return;
        this.logSigma += (1 / Math.sqrt(args.iter + 1)) * (args.acceptanceRate - this.targetRate);
    }
}

// ---------------------------------------------------------------------------------------------
//  The mixture Gibbs operators (per-site reassignment + conjugate Dirichlet weights)
// ---------------------------------------------------------------------------------------------

function drawCategoricalLog(logW: Real[], rng: RandomNumberGenerator): number {
    const Z = logSumExp(logW);
    let u = rng();
    for (let i = 0; i < logW.length; i++) { u -= Util.exp(logW[i] - Z); if (u <= 0) return i; }
    return logW.length - 1;
}

/** Inline `MoveDescriptor` for an exact-Gibbs plugin operator (no adapt ⇒ stateless; `paramSlideDescriptor`
 *  can't be reused because it forces `kind:'mh'` + `samples:['param']`). */
function branchSiteGibbsDescriptor(o: { name: string; summary: string; samples: EffectClass[]; fixes: string }): MoveDescriptor {
    return {
        name: o.name, cliFlag: `--weight-${o.name}`, weightKey: `weight_${o.name}`, label: o.name,
        tier: 'plugin', owner: 'branchSiteOmega',
        summary: o.summary, samples: o.samples, preserves: [], kind: 'gibbs',
        policy: 'exact Gibbs full-conditional draw',
        cost: { total: 'N·L·A', span: 'log N', memory: 'N·L', class: 'moderate' },
        gpuKernel: false, batchable: false,
        db: 'gibbs-exact', adapts: false, specRef: '\\secref{branchsite}',
        modes: ['free-branch-lengths', 'dated-time-tree'],
        chainTypes: ['single', 'replica', 'multi-family'],
        compat: [],
        whenToEnable: 'auto-enabled with its owning model factor', fixes: o.fixes,
        defaultOn: true, defaultWeight: 1,
    };
}

/** Per-site finite-mixture Gibbs reassignment: each column's exact full conditional over the 4
 *  site-classes is `p(z_c=k) ∝ p_k · f_c(k)`, with `f_c(k)` the branch-masked column LL from the
 *  ω-keyed cache.  `kind:'gibbs'` (deterministic accept). */
class BranchSiteReassignGibbsOperator implements Move {
    readonly name = 'branchSite.reassignGibbs';
    readonly constraints = { preserves: [] };
    readonly effectClass: EffectClass[] = ['partition'];
    readonly kind = 'gibbs' as const;
    readonly weight: Real;
    readonly descriptor: MoveDescriptor;
    // Pure per-history likelihood memoization (not chain state — a fresh cache recomputes identically),
    // so no serializeState is required by the Move contract.
    private readonly cache: BranchSiteColumnLLCache;
    constructor(private readonly cfg: BranchSiteOmegaConfig, weight: Real, private readonly subsample: Real) {
        this.weight = weight;
        this.cache = new BranchSiteColumnLLCache(cfg.kappa, cfg.codonFreqs, cfg.normalize, cfg.foregroundOf);
        this.descriptor = branchSiteGibbsDescriptor({
            name: this.name, samples: ['partition'],
            summary: 'Exact per-site Gibbs reassignment over the 4 branch-site ω classes.',
            fixes: 'resamples the per-column site-class assignment',
        });
    }
    propose(state: ChainState, rng: RandomNumberGenerator): { proposed: ChainState; logHR: Real } {
        const ctx = buildClusterContext(state.history);
        const [omega0, omega2] = readOmegas(state.extra, this.cfg.initialOmegas);
        const table = this.cache.get(state.history, ctx, omega0, omega2);
        const logW0 = readWeights(state.extra).map(x => Util.log(x));
        const assign = readSiteClass(state.extra);
        const sweep = ctx.msa.filter(() => this.subsample >= 1 || rng() < this.subsample);
        for (const col of sweep) {
            const key = ctx.colHash.get(col)!;
            const f = table.get(key)!;
            const logW: Real[] = new Array(N_SITE_CLASSES);
            for (let k = 0; k < N_SITE_CLASSES; k++) logW[k] = logW0[k] + f[k];
            assign.set(key, drawCategoricalLog(logW, rng));
        }
        const strMap = new Map<string, string>();
        for (const [k, v] of assign) strMap.set(k, String(v));
        const patched = new Map(state.extra);
        patched.set(BRANCH_SITE_OMEGA_CLASS_SLOT, { kind: 'StringMap', value: strMap });
        return { proposed: { history: state.history, extra: patched }, logHR: 0 };
    }
}
export function branchSiteReassignGibbsOperator(cfg: BranchSiteOmegaConfig, weight: Real, subsample: Real): Operator {
    return new BranchSiteReassignGibbsOperator(cfg, weight, subsample);
}

/** Conjugate Gibbs draw of the site-class weights `p | z ~ Dirichlet(δ + n)` (finite mixture +
 *  symmetric-Dirichlet prior ⇒ exact conjugate posterior).  `kind:'gibbs'`. */
class BranchSiteWeightGibbsOperator implements Move {
    readonly name = 'branchSite.weightGibbs';
    readonly constraints = { preserves: [] };
    readonly effectClass: EffectClass[] = ['param'];
    readonly kind = 'gibbs' as const;
    readonly weight: Real;
    readonly descriptor: MoveDescriptor;
    constructor(private readonly cfg: BranchSiteOmegaConfig, weight: Real) {
        this.weight = weight;
        this.descriptor = branchSiteGibbsDescriptor({
            name: this.name, samples: ['param'],
            summary: 'Conjugate Dirichlet draw of the branch-site class weights.',
            fixes: 'resamples the site-class mixture weights',
        });
    }
    propose(state: ChainState, rng: RandomNumberGenerator): { proposed: ChainState; logHR: Real } {
        const ctx = buildClusterContext(state.history);
        const n = siteClassBlockSizes(readSiteClass(state.extra), ctx);
        const post = this.cfg.dirichletPrior.map((a, k) => a + n[k]);
        const wNew = sampleDirichlet(post, rng);
        const patched = new Map(state.extra);
        patched.set(BRANCH_SITE_OMEGA_WEIGHT_SLOT, { kind: 'RealArray', value: wNew });
        return { proposed: { history: state.history, extra: patched }, logHR: 0 };
    }
}
export function branchSiteWeightGibbsOperator(cfg: BranchSiteOmegaConfig, weight: Real): Operator {
    return new BranchSiteWeightGibbsOperator(cfg, weight);
}

// ---------------------------------------------------------------------------------------------
//  The plugin term
// ---------------------------------------------------------------------------------------------

/** The full branch-site ω term (`\secref{branchsiteomega}`). */
export function branchSiteOmegaPrior(opts: BranchSiteOmegaOpts): LogTargetTerm {
    const cfg = buildBranchSiteOmegaConfig(opts);

    // 'substitution-felsenstein' override: Σ_columns f_c(z_c) — the ASSIGNED site-class per column
    // (NOT a marginalised mixture; the mixture is recovered by integrating z out via reassignGibbs).
    // ω0/ω2 are read from `extra`; the ω-keyed cache rebuilds the 3 matrices + 4 branch-masked
    // prefels on an (ω0, ω2, branch-length) miss.
    const ovCache = new BranchSiteColumnLLCache(cfg.kappa, cfg.codonFreqs, cfg.normalize, cfg.foregroundOf);
    const subOverride: LikelihoodFactorOverride = async (history, _params, extra) => {
        const ctx = buildClusterContext(history);
        const [omega0, omega2] = readOmegas(extra, cfg.initialOmegas);
        if (!(omega0 > 0) || !(omega2 > 0)) return -Infinity;
        const table = ovCache.get(history, ctx, omega0, omega2);
        const siteClass = readSiteClass(extra);
        let sum = 0;
        for (const col of ctx.msa) {
            const key = ctx.colHash.get(col)!;
            sum += table.get(key)![siteClass.get(key) ?? 0];
        }
        return sum;
    };

    // Prior: Dirichlet(δ) on p + the multinomial allocation Σ_k n_k log p_k (couples z and w — this
    // is exactly what makes weightGibbs conjugate) + the two Gamma priors on ω0/ω2 + the ω2 ≥ 1
    // reject (positive-selection semantics).
    const logProb = (state: ChainState): Real => {
        const [omega0, omega2] = readOmegas(state.extra, cfg.initialOmegas);
        if (!(omega0 > 0) || !Number.isFinite(omega0)) return -Infinity;
        if (!(omega2 >= 1) || !Number.isFinite(omega2)) return -Infinity;   // ω2 ≥ 1 (branch-site test)
        // (To adopt PAML's ω0 ∈ (0,1) convention, add: `if (omega0 >= 1) return -Infinity;` here.)
        const ctx = buildClusterContext(state.history);
        const n = siteClassBlockSizes(readSiteClass(state.extra), ctx);
        const w = readWeights(state.extra);
        let lp = logDirichletDensity(w, cfg.dirichletPrior);
        for (let k = 0; k < N_SITE_CLASSES; k++) if (n[k] > 0) lp += n[k] * Util.log(w[k]);
        lp += logGammaDensity(omega0, cfg.omega0Prior);
        lp += logGammaDensity(omega2, cfg.omega2Prior);
        return lp;
    };

    return {
        name: 'branchSiteOmega',
        stateSchema: [
            { slotName: BRANCH_SITE_OMEGA_CLASS_SLOT, kind: 'StringMap' },
            { slotName: BRANCH_SITE_OMEGA_WEIGHT_SLOT, kind: 'RealArray' },
            { slotName: BRANCH_SITE_OMEGA_PARAMS_SLOT, kind: 'RealArray' },
        ],
        requiredConstraints: {},
        logProb,
        operators: [
            branchSiteReassignGibbsOperator(cfg, opts.reassignWeight ?? 1, opts.reassignSubsample ?? 1),
            branchSiteWeightGibbsOperator(cfg, opts.weightUpdateWeight ?? 1),
            new OmegaSlideOperator(0, cfg.initialOmegas, opts.omega0Weight ?? 1, opts.initialSigma ?? 0.3),
            new OmegaSlideOperator(1, cfg.initialOmegas, opts.omega2Weight ?? 1, opts.initialSigma ?? 0.3),
        ],
        likelihoodFactorOverrides: new Map([['substitution-felsenstein', subOverride]]),
        // F2.12 moving-alignment column repair (`\secref{branchsite-moving-align}`): when a base
        // model is supplied a column-changing alignment move is scored DECOUPLED (this factor
        // stripped ⇒ base Felsenstein), then `onHistoryProposed` carries persisting columns' classes
        // + seats born columns from the Cat(w) prior predictive, supplying the class-aware correction
        // `\eqref{eq:branchsiterepairhr}`.  Absent `base` ⇒ the fields are omitted ⇒ fixed-alignment
        // v1 (bit-identical).  Topology stays fixed (the foreground clade is topology-keyed).
        ...(opts.base
            ? {
                realignDecoupledFactors: ['substitution-felsenstein'],
                onHistoryProposed: (oldState: ChainState, proposedHistory: History, rng: RandomNumberGenerator) =>
                    branchSiteColumnChangingRepair(oldState, proposedHistory, rng, { cfg, base: opts.base! }),
            }
            : {}),
        sampleInitial: (): Map<string, StateSlot> => new Map<string, StateSlot>([
            [BRANCH_SITE_OMEGA_CLASS_SLOT, { kind: 'StringMap', value: new Map<string, string>() }],   // all class 0
            [BRANCH_SITE_OMEGA_WEIGHT_SLOT, { kind: 'RealArray', value: new Array(N_SITE_CLASSES).fill(1 / N_SITE_CLASSES) }],
            [BRANCH_SITE_OMEGA_PARAMS_SLOT, { kind: 'RealArray', value: [cfg.initialOmegas[0], cfg.initialOmegas[1]] }],
        ]),
    };
}

// ---------------------------------------------------------------------------------------------
//  The per-site EMPIRICAL-BAYES class posterior (the site-quantity output)
// ---------------------------------------------------------------------------------------------

/**
 * Per-site posterior `P(z_c ∈ {2a, 2b} | data)` — the total weight on the two positive-selection
 * classes, under the shared-weight mixture `p(z_c=k | data) ∝ p_k · f_c(k)`.  This is the
 * EMPIRICAL-BAYES site posterior (weight-dominated, calibrated in aggregate; the codon-site-ω
 * `P(ω>1)` analog) — the site-quantity output identifying which sites are under foreground positive
 * selection.  A cheap accessor (reads the cached per-(column, class) LL table + the current
 * weights + ω's), NOT part of the hot loop.
 */
export function branchSiteClassPosterior(
    cfg: BranchSiteOmegaConfig, history: ChainState['history'], extra: Map<string, StateSlot>,
): { pPositive: Map<string, number>; pClass: Map<string, number[]> } {
    const ctx = buildClusterContext(history);
    const [omega0, omega2] = readOmegas(extra, cfg.initialOmegas);
    const table = new BranchSiteColumnLLCache(cfg.kappa, cfg.codonFreqs, cfg.normalize, cfg.foregroundOf).get(history, ctx, omega0, omega2);
    const w = readWeights(extra);
    const logW0 = w.map(x => Util.log(Math.max(x, 1e-300)));
    const pPositive = new Map<string, number>(), pClass = new Map<string, number[]>();
    for (const col of ctx.msa) {
        const key = ctx.colHash.get(col)!;
        const f = table.get(key)!;
        const lp = f.map((fc, k) => logW0[k] + fc);
        const Z = logSumExp(lp);
        const p = lp.map(l => Util.exp(l - Z));
        pClass.set(key, p);
        pPositive.set(key, p[2] + p[3]);   // classes 2a, 2b
    }
    return { pPositive, pClass };
}
