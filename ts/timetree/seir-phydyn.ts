/**
 * P3a(struct) — structured / multi-deme SIR PhyDyn: the ODE-structured STRUCTURED coalescent
 * tree prior (`\secref{seirphydyn}`).
 *
 * The COALESCENT analog of BDMM (`ts/timetree/bdmm.ts`) and the multi-deme generalisation of the
 * single-population PhyDyn (`ts/timetree/phydyn.ts`): a DETERMINISTIC per-deme SIR epidemic pins the
 * per-deme effective size Ne_i(t), and the timed genealogy is scored under the MASCO STRUCTURED
 * coalescent (`ts/phylogeo/mascot.ts`) with those Ne_i(t) substituted for MASCO's free constants.
 * Lineages carry a discrete DEME, coalesce WITHIN a deme at rate 1/Ne_i(t), and migrate between
 * demes at a free constant BACKWARD rate m_ij (the MASCO convention — NOT the BDMM forward
 * convention).  This is exactly MASCO with mechanistic per-deme effective sizes.
 *
 * v1 SCOPE (deliberately scoped; the deferred pieces are NAMED at the bottom):
 *   - SIR per deme (NO exposed/incubation compartment — the "S" of SEIR only; +E is deferred).
 *   - INDEPENDENT per-deme SIR (within-deme transmission β_i = R0_i·γ, shared recovery γ); the demes
 *     are coupled ONLY through the genealogy's migration, NOT through between-deme transmission (the
 *     metapopulation β_ij coupling is deferred).
 *   - FREE constant backward migration m_ij (sampled, MASCO-style) — NOT derived from the SIR.
 *   - density only (no ancestral-deme reconstruction node-label output).
 *
 * Structured Volz coalescent rate.  In deme i the within-deme pairwise coalescence rate at forward
 * time t is 2 f_i(t)/I_i(t)² with within-deme incidence f_i = β_i S_i I_i / N_i, so (as in PhyDyn,
 * `\eqref{eq:phydynne}`) the per-deme effective size is
 *
 *   Ne_i(t) = I_i(t)² / (2 f_i(t)) = N_i · I_i(t) / (2 β_i S_i(t)),   β_i = R0_i·γ.
 *
 * ORIGIN ABOVE THE ROOT (locked, as in PhyDyn).  A single shared sampled `seirphydyn.origin`
 * strictly above the tree root; each deme's SIR is solved forward from the origin (I_i(0)=1,
 * S_i(0)=N_i−1) to the present, and Ne_i is read in AGE coordinates with the flip t_fwd = origin−age.
 *
 * Reductions (the correctness backbone, `\secref{seirphydyn}`):
 *   R1 — single deme K=1 (no migration): the structured density collapses to the PhyDyn density
 *        `phydynLogDensity` EXACTLY (to integration precision): MASCO's within-deme penalty with a
 *        one-hot p becomes C(k,2)/Ne(t), and the coalescence merge becomes −log Ne(t).
 *   R2 — constant per-deme Ne (frozen SIR / N→∞, R0=1): the structured density collapses to the
 *        constant-Ne STRUCTURED coalescent `mascotLogDensity` with those constant Ne_i and the same
 *        migration.  The shared core {@link structuredCoalescentLogDensity} with a CONSTANT invNe
 *        provider is BIT-IDENTICAL to `mascotLogDensity` (same left-point / migrate-after scheme).
 *
 * Design mirrors PhyDyn/BDMM: pure per-deme SIR solves (`sirTrajectory`), recomputed every logProb,
 * NEVER memoised; multiplicative log-space RW-MH slides (the same DB-proven kernel); per-leaf demes
 * via leaf annotations; the SIR trajectory guards (blow-up → null → −∞) plus the phydyn I≥k
 * feasibility guard generalised to total prevalence ≥ extant lineages.
 * `\cite{Volz2012,VolzSiveroni2018,KuhnertEtAl2016,MullerEtAl2017masco}`.
 */
import { expmPade13, transposeDense, scaleMat, matVec } from './expm';
import { Tree, Node, degree, GetTreeNodes, Children } from '../tree';
import { ChainState, StateSlot, LogTargetTerm, Operator } from '../priors';
import { nodeTimesFromState } from '../tree-state';
import { Real, RandomNumberGenerator, Util } from '../mathutil';
import { migrationGenerator, leafDemes, PositiveVectorSlide } from '../phylogeo/mascot';
import { sirTrajectory, phydynNeAt, subStepsFor } from './phydyn';
import { rootAgeLogPrior } from './yule';
import { stdNormal } from './birth-death';

export const SEIR_R0_SLOT = 'seirphydyn.R0';           // (K,) per-deme basic reproduction number R0_i (>0)
export const SEIR_GAMMA_SLOT = 'seirphydyn.gamma';     // shared recovery rate γ (>0) — pure recovery (no ψ)
export const SEIR_ORIGIN_SLOT = 'seirphydyn.origin';   // shared epidemic origin above the root (>rootAge)
export const SEIR_MIG_SLOT = 'seirphydyn.migration';   // (K(K−1),) off-diagonal BACKWARD migration rates
export const SEIR_NPOP_SLOT = 'seirphydyn.N';          // (K,) per-deme population N_i, sampled only when sampleN

/** A lightweight per-deme SIR trajectory (the S,I grids `sirTrajectory` returns, minus the unused
 *  coalescent-hazard accumulator; `phydynNeAt` reads Ne_i(age) off it). */
export interface DemeTrajectory { SGrid: number[]; IGrid: number[]; h: number; M: number; }

/** Solve the K INDEPENDENT per-deme SIR epidemics forward from the shared origin (I_i(0)=I0,
 *  S_i(0)=N_i−I0) with RK4 (reusing PhyDyn's `sirTrajectory`).  Returns null if ANY deme's
 *  trajectory is invalid (blow-up / I→0), so the whole density is −∞.  Pure; never memoised. */
export function sirDemeTrajectories(
    R0: number[], gamma: number, N: number[], I0: number, origin: number, subSteps: number,
): DemeTrajectory[] | null {
    const K = R0.length;
    const out: DemeTrajectory[] = [];
    for (let i = 0; i < K; i++) {
        const traj = sirTrajectory(R0[i], gamma, N[i], I0, origin, subSteps);
        if (traj === null) return null;
        out.push({ SGrid: traj.SGrid, IGrid: traj.IGrid, h: traj.h, M: traj.M });
    }
    return out;
}

/** Linear interpolation of a grid value at forward time `f ∈ [0, origin]` (matches PhyDyn's
 *  internal `interpGrid`; used only by the prevalence feasibility guard). */
function interpGrid(grid: number[], f: number, h: number, M: number): number {
    const x = f / h;
    let kk = Math.floor(x);
    if (kk >= M) return grid[M];
    if (kk < 0) return grid[0];
    const frac = x - kk;
    return grid[kk] * (1 - frac) + grid[kk + 1] * frac;
}

/**
 * The STRUCTURED-coalescent log-density with a TIME-VARYING per-deme inverse effective size
 * (the data part, WITHOUT the parameter priors) — the generalisation of `mascotLogDensity` in
 * which the constant `invNe[k]` is replaced by the provider `invNeAt(k, age)`.  Everything else
 * (the MASCO backward-p propagation `p ← exp(w Gᵀ) p`, the left-point no-coalescence penalty, the
 * merge `p_k ∝ invNe_k p_a,k p_b,k`) is IDENTICAL to `mascotLogDensity`, so a CONSTANT `invNeAt`
 * reproduces `mascotLogDensity` bit-for-bit (the R2 reduction anchor).
 *
 * @param invNeAt   `(k, age) => 1/Ne_k(age)` (≥ 0); read at each substep's left-point age and at
 *                  each coalescence age.
 * @param feasibleAt optional `(age, extantCount) => boolean`; when it returns false the density is
 *                  −∞ (the PhyDyn I≥k prevalence guard generalised).  Undefined ⇒ no guard (the
 *                  MASCO-parity path).
 * @param nSub      substeps per interval for the no-coalescence integral (K=1-constant is exact).
 */
export function structuredCoalescentLogDensity(
    tree: Tree, nodeTimes: Map<Node, Real>, demeOf: Map<Node, number>, K: number,
    invNeAt: (k: number, age: number) => number, migOffdiag: number[],
    feasibleAt?: (age: number, extantCount: number) => boolean, nSub = 16,
): Real {
    if (K < 1) return -Infinity;
    const G = migrationGenerator(migOffdiag, K);
    const Gt = transposeDense(G);   // p evolves as dp/dt = Gᵀ p (backward); shared Padé expm ⇒ matches mascotLogDensity + the Rust engine bit-for-bit

    const p = new Map<Node, number[]>();
    const extant = new Set<Node>();
    type Ev = { node: Node; age: number; sample: boolean };
    const events: Ev[] = [];
    let root: Node | undefined; let rootAge = -Infinity;
    for (const n of GetTreeNodes(tree)) {
        const t = nodeTimes.get(n);
        if (t === undefined) throw new Error(`seirPhydyn: missing age for node ${n}`);
        if (degree(n, tree) <= 1) {
            const d = demeOf.get(n);
            if (d === undefined || d < 0 || d >= K) throw new Error(`seirPhydyn: leaf ${n} has no valid deme (got ${d}, K=${K})`);
            events.push({ node: n, age: t, sample: true });
        } else {
            events.push({ node: n, age: t, sample: false });
            if (t > rootAge) { rootAge = t; root = n; }
        }
    }
    if (root === undefined) return 0;             // a single leaf (no coalescences)
    events.sort((a, b) => (a.age - b.age) || (a.sample === b.sample ? 0 : a.sample ? -1 : 1));

    let logD = 0, prevAge = events[0].age;
    for (const ev of events) {
        const w = ev.age - prevAge;
        if (w < 0) return -Infinity;              // time-order violation
        if (w > 0 && extant.size >= 1) {
            const substep = extant.size >= 2;
            if (substep && feasibleAt && !feasibleAt(ev.age, extant.size)) return -Infinity;   // prevalence guard (older edge)
            const steps = substep ? nSub : 1;
            const dt = w / steps;
            const Pstep = expmPade13(scaleMat(Gt, dt));
            const ext = [...extant];
            for (let s = 0; s < steps; s++) {
                if (substep) {
                    const age = prevAge + s * dt;           // left-point age of this substep
                    const invNe = new Array<number>(K);
                    for (let k = 0; k < K; k++) invNe[k] = invNeAt(k, age);
                    let rate = 0;
                    for (let i = 0; i < ext.length; i++) for (let j = i + 1; j < ext.length; j++) {
                        const pa = p.get(ext[i])!, pb = p.get(ext[j])!;
                        let r = 0; for (let k = 0; k < K; k++) r += invNe[k] * pa[k] * pb[k];
                        rate += r;
                    }
                    if (!(rate >= 0) || !Number.isFinite(rate)) return -Infinity;
                    logD -= rate * dt;
                }
                for (const n of ext) p.set(n, matVec(Pstep, p.get(n)!));
            }
        }
        if (ev.sample) {                           // a leaf-lineage enters as a one-hot in its deme
            const d = demeOf.get(ev.node)!;
            const v = new Array<number>(K).fill(0); v[d] = 1;
            p.set(ev.node, v); extant.add(ev.node);
        } else {                                   // coalescence: the two children merge
            const kids = Children(ev.node, tree, root);
            // Non-binary coalescence ⇒ out-of-support clean −∞ reject (Layer-2 backstop; the
            // `requiresBinaryTree` descriptor flag normalises the warm-start so this never fires
            // on a well-formed run — it guards a stray proposal instead of crashing the chain).
            if (kids.length !== 2) return -Infinity;
            const [c1, c2] = kids;
            const pa = p.get(c1)!, pb = p.get(c2)!;
            let lambda = 0; const merged = new Array<number>(K).fill(0);
            for (let k = 0; k < K; k++) { const m = invNeAt(k, ev.age) * pa[k] * pb[k]; merged[k] = m; lambda += m; }
            if (!(lambda > 0) || !Number.isFinite(lambda)) return -Infinity;   // no shared deme support / invalid Ne
            logD += Util.log(lambda);
            for (let k = 0; k < K; k++) merged[k] /= lambda;
            extant.delete(c1); extant.delete(c2);
            p.set(ev.node, merged); extant.add(ev.node);
        }
        prevAge = ev.age;
    }
    if (!Number.isFinite(logD)) return -Infinity;
    return logD;
}

/**
 * The multi-deme SIR PhyDyn structured-coalescent log-density (`\secref{seirphydyn}`), WITHOUT
 * the parameter hyperpriors.  Solves the K per-deme SIR epidemics, then scores the timed tree via
 * {@link structuredCoalescentLogDensity} with Ne_i(age) = N_i·I_i(origin−age)/(2 β_i S_i(origin−age))
 * (`phydynNeAt`) and a total-prevalence feasibility guard.  Returns −∞ on an invalid trajectory,
 * an origin at/below the root, or an epidemic incompatible with the sample.
 *
 * At K=1 (no migration) this is `phydynLogDensity` to integration precision (R1); with a constant
 * Ne it is `mascotLogDensity` (R2, via the shared core).
 */
export function seirPhydynLogDensity(
    tree: Tree, nodeTimes: Map<Node, Real>, demeOf: Map<Node, number>, K: number,
    R0: number[], gamma: number, N: number[], I0: number, origin: number, migOffdiag: number[],
    subSteps: number, nSub = 16,
): Real {
    if (!(origin > 0) || !Number.isFinite(origin)) return -Infinity;
    if (!(gamma > 0) || !Number.isFinite(gamma)) return -Infinity;
    for (let i = 0; i < K; i++) {
        if (!(R0[i] > 0) || !Number.isFinite(R0[i])) return -Infinity;
        if (!(N[i] > 0) || !Number.isFinite(N[i])) return -Infinity;
    }
    for (const m of migOffdiag) if (!(m >= 0) || !Number.isFinite(m)) return -Infinity;

    // origin must sit strictly above the oldest coalescence (the root).
    let rootAge = 0;
    for (const n of GetTreeNodes(tree)) {
        if (degree(n, tree) > 1) { const t = nodeTimes.get(n)!; if (t > rootAge) rootAge = t; }
    }
    if (!(origin > rootAge)) return -Infinity;

    const trajs = sirDemeTrajectories(R0, gamma, N, I0, origin, subSteps);
    if (trajs === null) return -Infinity;

    // invNe_k(age) = 1 / Ne_k(age); Ne_k via phydynNeAt on deme k's trajectory (the age→forward flip).
    const invNeAt = (k: number, age: number): number => {
        const Ne = phydynNeAt(trajs[k], R0[k], gamma, N[k], origin, age);
        return (Ne > 0 && Number.isFinite(Ne)) ? 1 / Ne : Infinity;   // Infinity ⇒ core rejects (−∞)
    };
    // Feasibility: total prevalence must support the extant sampled lineages (the PhyDyn I≥k guard,
    // summed over demes — a coarse structured guard; the per-deme refinement is deferred).
    const feasibleAt = (age: number, extantCount: number): boolean => {
        const f = origin - age;
        let totalI = 0;
        for (let k = 0; k < K; k++) totalI += interpGrid(trajs[k].IGrid, f, trajs[k].h, trajs[k].M);
        return totalI >= extantCount;
    };
    return structuredCoalescentLogDensity(tree, nodeTimes, demeOf, K, invNeAt, migOffdiag, feasibleAt, nSub);
}

/** The per-deme SIR RK4 substep count: the max over demes of PhyDyn's `subStepsFor`, CAPPED at
 *  `MAX_SIR_SUBSTEPS` so a pathological (huge-origin) seed cannot request an unallocatable array. */
export const MAX_SIR_SUBSTEPS = 200000;
export function seirSirSubSteps(R0: number[], gamma: number, origin: number): number {
    return Math.min(MAX_SIR_SUBSTEPS, Math.max(...R0.map((r) => subStepsFor(r, gamma, origin))));
}

/** Extract `(N leaves, rootAge, per-deme leaf counts)` from the timed tree + deme map. */
export function seirPhydynTreeStats(tree: Tree, nodeTimes: Map<Node, Real>, demeOf: Map<Node, number>, K: number): {
    nLeaves: number; rootAge: number; demeLeafCount: number[];
} {
    let nLeaves = 0, rootAge = 0;
    const demeLeafCount = new Array<number>(K).fill(0);
    for (const n of GetTreeNodes(tree)) {
        const t = nodeTimes.get(n);
        if (t === undefined) throw new Error(`seirPhydyn: missing age for node ${n}`);
        if (degree(n, tree) <= 1) { nLeaves += 1; const d = demeOf.get(n); if (d !== undefined && d >= 0 && d < K) demeLeafCount[d] += 1; }
        else if (t > rootAge) rootAge = t;
    }
    return { nLeaves, rootAge, demeLeafCount };
}

// ---------------------------------------------------------------------------
// Priors + slides
// ---------------------------------------------------------------------------

function readArray(state: ChainState, slot: string): Real[] | undefined {
    const s = state.extra.get(slot);
    return s ? (s.value as Real[]) : undefined;
}

/** LogNormal(logMean, logSd) log-density at x>0. */
function logNormalLogPdf(x: Real, logMean: Real, logSd: Real): Real {
    if (!(x > 0)) return -Infinity;
    const lx = Util.log(x);
    return -Util.log(x) - Util.log(logSd) - 0.5 * Util.log(2 * Math.PI) - ((lx - logMean) * (lx - logMean)) / (2 * logSd * logSd);
}

/** log prior on the migration rates: `m_ij ~ Exp(migPriorRate)` iid. */
function migLogPrior(migOffdiag: number[], migPriorRate: number): Real {
    let lp = 0;
    for (const m of migOffdiag) { if (m < 0 || !Number.isFinite(m)) return -Infinity; lp += Util.log(migPriorRate) - migPriorRate * m; }
    return lp;
}

// ---------------------------------------------------------------------------
// The terms
// ---------------------------------------------------------------------------

export interface SeirPhydynOpts {
    /** Deme labels (the K locations), in the order R0 / N / migration index them. */
    demes: string[];
    /** Leaf-annotation kind holding the deme (default `'phylogeography.deme'`). */
    annotationKind?: string;
    /** RK4 sub-steps for each per-deme SIR solve (default max over demes of `subStepsFor`). */
    subSteps?: number;
    /** Substeps per interval for the no-coalescence integral (default 16, as MASCO). */
    nSub?: number;
    /** Per-deme total population N_i.  FIXED unless `sampleN` (default 1000 each). */
    populationSize?: number[];
    /** Sample N (opt-in — weakly identified; needs an informative prior).  Default false. */
    sampleN?: boolean;
    /** LogNormal prior on each R0_i: log-mean (default log 2 ⇒ median 2) + log-sd (default 0.5). */
    r0PriorLogMean?: Real; r0PriorLogSd?: Real;
    /** Rate of the Exponential prior on γ (default 1). */
    gammaPriorRate?: Real;
    /** Rate of the Exponential prior on the origin above the root (default 1). */
    originPriorRate?: Real;
    /** Rate of the Exponential prior on each backward migration rate (default 1). */
    migPriorRate?: Real;
    /** LogNormal prior on N_i when sampled: log-mean (default log populationSize) + log-sd (default 1). */
    nPriorLogMean?: Real; nPriorLogSd?: Real;
    /** Move weights + slide steps. */
    r0Weight?: Real; gammaWeight?: Real; originWeight?: Real; migWeight?: Real; nWeight?: Real;
    initialSigma?: Real; migSigma?: Real;
}

/** SEIR-PhyDyn with KNOWN (fixed) `(R0-vec, γ, N-vec, origin, migration)` — the clean
 *  fixed-parameter target for the reduction / DB tests (mirrors `phydynTermFixed`). */
export function seirPhydynTermFixed(
    demes: string[], R0: number[], gamma: number, N: number[], origin: number, migOffdiag: number[],
    opts: { annotationKind?: string; originPriorRate?: Real; subSteps?: number; nSub?: number; I0?: number } = {},
): LogTargetTerm {
    const K = demes.length;
    const kind = opts.annotationKind ?? 'phylogeography.deme';
    const originRate = opts.originPriorRate ?? 1;
    const I0 = opts.I0 ?? 1;
    const nSub = opts.nSub ?? 16;
    return {
        name: 'seirPhydynFixed',
        // ⛔ A tree-prior variant must declare ownership like its non-fixed sibling: the CLI
        // registers THIS one (constantCoalescentFixedNe et al.) when the hyperparameter is seeded,
        // so `validateTreePriorOwnership` was blind to the default Mode-2 prior without it.
        ownsTreePrior: true,
        stateSchema: [],
        requiredConstraints: {},
        providesTimeCalibration: true,
        logProb: (state: ChainState): Real => {
            const nodeTimes = nodeTimesFromState(state.extra);
            if (nodeTimes === undefined) throw new Error('seirPhydynFixed requires Mode 2 (tree.nodeTimes)');
            const demeOf = leafDemes(state.history, kind, demes);
            const sub = opts.subSteps ?? seirSirSubSteps(R0, gamma, origin);
            return seirPhydynLogDensity(state.history.tree, nodeTimes, demeOf, K, R0, gamma, N, I0, origin, migOffdiag, sub, nSub)
                + rootAgeLogPrior(origin, originRate);
        },
        operators: [],
        sampleInitial: (): Map<string, StateSlot> => new Map<string, StateSlot>(),
    };
}

/** The structured multi-deme SIR PhyDyn tree-prior term (`\secref{seirphydyn}`). */
export function seirPhydynTerm(opts: SeirPhydynOpts): LogTargetTerm {
    const demes = opts.demes;
    const K = demes.length;
    if (!(K >= 1)) throw new Error(`seirPhydynTerm: need ≥1 deme, got ${K}`);
    const kind = opts.annotationKind ?? 'phylogeography.deme';
    const nOff = K * (K - 1);
    const fixedN = opts.populationSize ?? new Array<number>(K).fill(1000);
    if (fixedN.length !== K) throw new Error(`seirPhydynTerm: populationSize must have length K=${K}, got ${fixedN.length}`);
    for (const n of fixedN) if (!(n > 0)) throw new Error(`seirPhydynTerm: each populationSize must be positive, got ${n}`);
    const sampleN = opts.sampleN ?? false;
    const r0LogMean = opts.r0PriorLogMean ?? Util.log(2);
    const r0LogSd = opts.r0PriorLogSd ?? 0.5;
    const gammaRate = opts.gammaPriorRate ?? 1;
    const originRate = opts.originPriorRate ?? 1;
    const migRate = opts.migPriorRate ?? 1;
    const nLogSd = opts.nPriorLogSd ?? 1;
    const initialSigma = opts.initialSigma ?? 0.3;
    const migSigma = opts.migSigma ?? 0.4;
    const nSub = opts.nSub ?? 16;
    if (!(r0LogSd > 0)) throw new Error(`seirPhydynTerm: r0PriorLogSd must be positive, got ${r0LogSd}`);
    if (!(gammaRate > 0) || !Number.isFinite(gammaRate)) throw new Error(`seirPhydynTerm: gammaPriorRate must be positive finite, got ${gammaRate}`);
    if (!(originRate > 0) || !Number.isFinite(originRate)) throw new Error(`seirPhydynTerm: originPriorRate must be positive finite, got ${originRate}`);
    if (!(migRate > 0) || !Number.isFinite(migRate)) throw new Error(`seirPhydynTerm: migPriorRate must be positive finite, got ${migRate}`);

    const schema: { slotName: string; kind: 'RealArray' }[] = [
        { slotName: SEIR_R0_SLOT, kind: 'RealArray' },
        { slotName: SEIR_GAMMA_SLOT, kind: 'RealArray' },
        { slotName: SEIR_ORIGIN_SLOT, kind: 'RealArray' },
    ];
    if (nOff > 0) schema.push({ slotName: SEIR_MIG_SLOT, kind: 'RealArray' });
    if (sampleN) schema.push({ slotName: SEIR_NPOP_SLOT, kind: 'RealArray' });

    const operators: Operator[] = [
        new PositiveVectorSlide('seirphydyn.R0Slide', SEIR_R0_SLOT, initialSigma, opts.r0Weight ?? 1),
        new PositiveVectorSlide('seirphydyn.gammaSlide', SEIR_GAMMA_SLOT, initialSigma, opts.gammaWeight ?? 1),
        new PositiveVectorSlide('seirphydyn.originSlide', SEIR_ORIGIN_SLOT, initialSigma, opts.originWeight ?? 1),
    ];
    if (nOff > 0) operators.push(new PositiveVectorSlide('seirphydyn.migSlide', SEIR_MIG_SLOT, migSigma, opts.migWeight ?? 1));
    if (sampleN) operators.push(new PositiveVectorSlide('seirphydyn.NSlide', SEIR_NPOP_SLOT, initialSigma, opts.nWeight ?? 1));

    const nLogMean = (i: number): Real => opts.nPriorLogMean ?? Util.log(fixedN[i]);

    return {
        name: `seirPhydyn[${kind}]`,
        stateSchema: schema,
        requiredConstraints: {},
        providesTimeCalibration: true,
        ownsTreePrior: true,
        logProb: (state: ChainState): Real => {
            const R0 = readArray(state, SEIR_R0_SLOT);
            const gammaArr = readArray(state, SEIR_GAMMA_SLOT);
            const originArr = readArray(state, SEIR_ORIGIN_SLOT);
            if (R0 === undefined) throw new Error('seirPhydyn: seirphydyn.R0 slot absent');
            if (gammaArr === undefined) throw new Error('seirPhydyn: seirphydyn.gamma slot absent');
            if (originArr === undefined) throw new Error('seirPhydyn: seirphydyn.origin slot absent');
            if (R0.length !== K) return -Infinity;
            const gamma = gammaArr[0], origin = originArr[0];
            const mig = nOff > 0 ? (readArray(state, SEIR_MIG_SLOT) ?? new Array<number>(nOff).fill(0)) : [];
            if (mig.length !== nOff) return -Infinity;
            const N = sampleN ? readArray(state, SEIR_NPOP_SLOT) : fixedN;
            if (N === undefined || N.length !== K) return -Infinity;
            const nodeTimes = nodeTimesFromState(state.extra);
            if (nodeTimes === undefined) throw new Error('seirPhydyn requires Mode 2 (tree.nodeTimes)');
            if (!(gamma > 0) || !Number.isFinite(gamma)) return -Infinity;
            if (!(origin > 0) || !Number.isFinite(origin)) return -Infinity;
            for (let i = 0; i < K; i++) { if (!(R0[i] > 0) || !Number.isFinite(R0[i])) return -Infinity; if (!(N[i] > 0) || !Number.isFinite(N[i])) return -Infinity; }
            const migPrior = migLogPrior(mig, migRate);
            if (migPrior === -Infinity) return -Infinity;
            const demeOf = leafDemes(state.history, kind, demes);
            const { nLeaves } = seirPhydynTreeStats(state.history.tree, nodeTimes, demeOf, K);
            let totalN = 0; for (const n of N) totalN += n;
            if (!(totalN > nLeaves)) return -Infinity;   // total population must exceed the sample count
            const sub = opts.subSteps ?? seirSirSubSteps(R0, gamma, origin);
            const density = seirPhydynLogDensity(state.history.tree, nodeTimes, demeOf, K, R0, gamma, N, 1, origin, mig, sub, nSub);
            if (density === -Infinity) return -Infinity;
            let rePrior = 0;
            for (let i = 0; i < K; i++) rePrior += logNormalLogPdf(R0[i], r0LogMean, r0LogSd);
            let nPrior = 0;
            if (sampleN) for (let i = 0; i < K; i++) nPrior += logNormalLogPdf(N[i], nLogMean(i), nLogSd);
            return density
                + rePrior                                       // R0_i ~ LogNormal (per deme)
                + (Util.log(gammaRate) - gammaRate * gamma)     // γ ~ Exp
                + rootAgeLogPrior(origin, originRate)           // origin ~ Exp (>0)
                + migPrior                                       // m_ij ~ Exp
                + nPrior;                                         // N_i ~ LogNormal (only if sampled)
        },
        operators,
        sampleInitial: (rng: RandomNumberGenerator, partial: ChainState): Map<string, StateSlot> => {
            // R0_i > 1 (a growing epidemic — a support constraint given multi-tip data, like PhyDyn).
            const R0: number[] = [];
            for (let i = 0; i < K; i++) R0.push(Math.max(1.5, Util.exp(r0LogMean + r0LogSd * stdNormal(rng))));
            let u = rng(); while (u <= 0) u = rng();
            let gamma = -Util.log(u) / gammaRate;
            const N0: number[] = [];
            for (let i = 0; i < K; i++) N0.push(sampleN ? Util.exp(nLogMean(i) + nLogSd * stdNormal(rng)) : fixedN[i]);
            // Draw migration BEFORE the origin-validity check and use it THERE (not a zero vector): a
            // tree that requires cross-deme coalescence (a branching node whose children carry different
            // demes) has density −∞ under ZERO migration, so a zero-mig validity check would ALWAYS fail
            // and run the origin away to ∞ (bumping origin never fixes a migration-support violation).
            // Floor each rate at 0.05 so some cross-deme flux is always feasible from the seed.
            const mig: number[] = [];
            for (let i = 0; i < nOff; i++) { let um = rng(); while (um <= 0) um = rng(); mig.push(Math.max(0.05, -Util.log(um) / migRate)); }
            let v = rng(); while (v <= 0) v = rng();
            // Seed the origin valid-BY-CONSTRUCTION (above rootAge AND large enough that the total
            // prevalence supports the sampled lineages) — the PhyDyn seed-validity landmine.
            let origin = -Util.log(v) / originRate;   // fallback (no Mode-2 tree in partial)
            const nodeTimes = nodeTimesFromState(partial.extra);
            let demeOf: Map<Node, number> | undefined;
            try { demeOf = leafDemes(partial.history, kind, demes); } catch { demeOf = undefined; }
            if (nodeTimes && demeOf) {
                const { nLeaves, rootAge } = seirPhydynTreeStats(partial.history.tree, nodeTimes, demeOf, K);
                // Cap the seed γ to the tree timescale: an absurdly short infectious period (a rare
                // Exp-tail γ draw) burns the epidemic out over the tree window ⇒ Ne→0 ⇒ −∞ that no
                // origin bump can fix (a larger origin only lengthens the post-peak crash). The seed is
                // just a valid starting point; the γ move explores the full prior from here.
                gamma = Math.min(gamma, 3 / Math.max(rootAge, 0.1));
                const gMin = gamma * (Math.min(...R0) - 1);
                const growthFloor = gMin > 1e-9 ? Util.log(Math.max(2, nLeaves)) / gMin : Math.max(rootAge, 1) * 4;
                origin = Math.max(rootAge * 1.5, growthFloor) + (-Util.log(v) / originRate) + 1e-6;
                // Recompute `sub` with the CURRENT origin each try (a coarse grid on a growing origin
                // would go unstable → −∞ → runaway origin; capped by seirSirSubSteps).
                for (let tries = 0; tries < 60 && !Number.isFinite(
                        seirPhydynLogDensity(partial.history.tree, nodeTimes, demeOf, K, R0, gamma, N0, 1, origin,
                            mig, opts.subSteps ?? seirSirSubSteps(R0, gamma, origin), nSub)); tries++) {
                    origin = Math.max(origin * 1.5, rootAge + origin);
                }
            }
            const m = new Map<string, StateSlot>([
                [SEIR_R0_SLOT, { kind: 'RealArray', value: R0 }],
                [SEIR_GAMMA_SLOT, { kind: 'RealArray', value: [gamma] }],
                [SEIR_ORIGIN_SLOT, { kind: 'RealArray', value: [origin] }],
            ]);
            if (nOff > 0) m.set(SEIR_MIG_SLOT, { kind: 'RealArray', value: mig });
            if (sampleN) m.set(SEIR_NPOP_SLOT, { kind: 'RealArray', value: N0 });
            return m;
        },
    };
}

/**
 * DEFERRED (named, NOT dropped):
 *   - The EXPOSED compartment (full SEIR): dE_i/dt = incidence − σ E_i, dI_i/dt = σ E_i − γ I_i
 *     (incubation rate σ); v1 is SIR (no E).
 *   - METAPOPULATION coupling: between-deme transmission β_ij so the per-deme SIRs are epidemiologically
 *     coupled forward (dI_i/dt gains Σ_j β_ij S_i I_j / N_i); v1 runs INDEPENDENT per-deme SIRs coupled
 *     only through the genealogy's migration.
 *   - MECHANISTIC backward migration derived from the SIR (Volz–Siveroni rate matrices) instead of the
 *     v1 free constant m_ij; and CROSS-deme coalescence (v1 allows within-deme coalescence only, the
 *     MASCO restriction).
 *   - Ancestral-deme reconstruction (`node-label` output) + the I_i(t) trajectory renderer (same state
 *     as PhyDyn/BDSIR — computed, not yet rendered).
 *   - A generative SBC.
 */
