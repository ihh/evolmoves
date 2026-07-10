/**
 * CAT (PhyloBayes-style) Dirichlet-process site-profile mixture — `\secref{cat}`
 * (roadmap F2.5).  A third sibling of {@link columnCRPCap2Prior} /
 * {@link columnDynfieldPrior}: it owns a per-column class assignment under a
 * Dirichlet-process (CRP) prior, where a class is a single-column substitution
 * PROFILE (a 20-aa equilibrium `π^(c)`), not a coupled column pair.  CAT-Poisson:
 * uniform exchangeabilities, so each class's generator is the F81/Poisson matrix
 * `Q^(c)_ij = π^(c)_j`.
 *
 * ## Increment 1 (this file, initial landing)
 * The likelihood + prior + no-op reduction:
 *   - {@link buildF81PoissonQ} — a class's F81/Poisson generator from `π^(c)`.
 *   - the `'substitution-felsenstein'` override — one `precomputeFelsensteinParams`
 *     per OCCUPIED class (the MixDom per-class-prefels pattern), each column scored
 *     under its assigned class's prefels and summed (= `\eqref` L_sub of `\secref{cat}`).
 *   - `logProb` = the Ewens CRP density over class occupancies + a Dirichlet prior
 *     on each occupied `π^(c)` + a Gamma prior on the concentration α_c.
 *   - `sampleInitial` — a single class at the base equilibrium, so registering the
 *     term is a substitution-likelihood NO-OP (`Σ_col ColumnLogProb` under the base
 *     F81 Q), matching `\secref{subparamgibbsmix}`'s N=1 reduction.
 *
 * Deferred to later increments (kept out of the operators list here):
 *   - Inc 2: the DP-mixture site-reassignment Gibbs sweep (Neal Algorithm 8,
 *     `\secref{cat-inference}`) + the α_c slice (`alphaZSliceOperator`).
 *   - Inc 3: the per-class profile resample (the uniformization-Dirichlet move of
 *     `\secref{subparamgibbsmix}` over the live DP classes).
 *   - Inc 4: CLI + term-codec wiring.  Inc 5: moving-alignment column repair; CAT-GTR.
 */
import { Real, RandomNumberGenerator } from '../mathutil';
import { TKF92Params, buildGtrRateMatrix } from '../tkf';
import { DenseRateMatrix, RateMatrix } from '../submat';
import { LogTargetTerm, ChainState, StateSlot, LikelihoodFactorOverride } from '../priors';
import { precomputeFelsensteinParams, ColumnLogProb, PrecomputedFelsensteinParams } from '../felsenstein';
import { ColumnResidues } from '../msa';
import { buildClusterContext, ClusterContext } from './cluster-likelihood';
import { crpLogDensity } from './cap2-crp';
import { logDirichletDensity } from '../substmodels/gtr';
import { logGammaDensity, GammaPrior } from '../substmodels/goldman-yang';
import { catReassignGibbsOperator, catAlphaSliceOperator, catProfileSlideOperator } from './cat-moves';
import { catColumnChangingRepair } from './cat-repair';

// ---------------------------------------------------------------------------
// Slot names (PRIVATE to this term)
// ---------------------------------------------------------------------------

/** coord-key → class-id (as a decimal string).  A column absent from the map is
 *  class 0 (so an all-singleton-class start needs no per-column entries). */
export const CAT_CLASS_SLOT = 'column.catClass';
/** Flat `[K, π_0[0..A-1], π_1[0..A-1], …]` — K occupied classes, each an A-vector. */
export const CAT_PROFILES_SLOT = 'cat.profiles';
/** Length-1 `[α_c]` — the site-class DP concentration. */
export const CAT_ALPHA_SLOT = 'cat.alphaZ';

// ---------------------------------------------------------------------------
// F81 / Poisson class generator
// ---------------------------------------------------------------------------

/**
 * Build the CAT-Poisson class rate matrix from an equilibrium `π^(c)`: the
 * F81/Poisson generator `Q_ij = π_j` (`i ≠ j`), diagonal by row-sum, rescaled to
 * unit expected substitution rate (so branch lengths stay in expected-substitutions
 * per site independent of the class, matching `\secref{subparam}`).  This is the
 * uniform-exchangeability special case of {@link buildGtrRateMatrix}.
 *
 * @param pi the class equilibrium (length = alphabet size A; rescaled to a simplex).
 * @param baseSub any rate matrix over the SAME alphabet — used only for its
 *   alphabet mapping (its rates are ignored).
 */
export function buildF81PoissonQ(pi: Real[], baseSub: RateMatrix, normalize = true): DenseRateMatrix {
    const A = baseSub.getRepresentativeDense().getSize();
    if (pi.length !== A) {
        throw new Error(`buildF81PoissonQ: profile length ${pi.length} != alphabet size ${A}.`);
    }
    // Uniform exchangeabilities (all 1) ⇒ Q_ij = 1·π_j = F81/Poisson.
    const exch = new Array(A * (A - 1) / 2).fill(1);
    return buildGtrRateMatrix(exch, pi, baseSub.getRepresentativeDense(), normalize);
}

// ---------------------------------------------------------------------------
// Slot read/write helpers
// ---------------------------------------------------------------------------

/** Read the per-column class assignment (coord-key → class-id); missing ⇒ class 0. */
export function readCatClass(extra: Map<string, StateSlot>): Map<string, number> {
    const m = extra.get(CAT_CLASS_SLOT)?.value as Map<string, string> | undefined;
    const out = new Map<string, number>();
    if (m) for (const [k, v] of m) out.set(k, parseInt(v, 10));
    return out;
}

/** Read the per-class profiles as `π^(0..K-1)` (each an A-vector). */
export function readProfiles(extra: Map<string, StateSlot>): Real[][] {
    const arr = extra.get(CAT_PROFILES_SLOT)?.value as number[] | undefined;
    if (!arr || arr.length === 0) return [];
    const K = arr[0];
    const A = (arr.length - 1) / K;
    if (!Number.isInteger(A)) throw new Error(`readProfiles: cat.profiles length ${arr.length} inconsistent with K=${K}.`);
    const out: Real[][] = [];
    for (let c = 0; c < K; c++) out.push(arr.slice(1 + c * A, 1 + (c + 1) * A));
    return out;
}

/** Serialize `π^(0..K-1)` into the flat `[K, …]` RealArray slot. */
export function writeProfiles(profiles: Real[][]): StateSlot {
    const flat: number[] = [profiles.length];
    for (const p of profiles) flat.push(...p);
    return { kind: 'RealArray', value: flat };
}

/** Class occupancies (block sizes) over the CURRENT MSA columns, for the Ewens density. */
export function catBlockSizes(catClass: Map<string, number>, ctx: ClusterContext): number[] {
    const counts = new Map<number, number>();
    for (const col of ctx.msa) {
        const cid = catClass.get(ctx.colHash.get(col)!) ?? 0;
        counts.set(cid, (counts.get(cid) ?? 0) + 1);
    }
    return [...counts.values()];
}

/** The set of class-ids actually occupied over the current MSA columns. */
export function occupiedClasses(catClass: Map<string, number>, ctx: ClusterContext): Set<number> {
    const s = new Set<number>();
    for (const col of ctx.msa) s.add(catClass.get(ctx.colHash.get(col)!) ?? 0);
    return s;
}

// ---------------------------------------------------------------------------
// The term
// ---------------------------------------------------------------------------

export interface CatPoissonOpts {
    /** CRP concentration α_c (initial `cat.alphaZ`).  Default 1. */
    alphaZ?: Real;
    /** `Gamma(shape, rate)` prior on α_c (default 1,1 = Exp(1), mean 1). */
    alphaZPrior?: GammaPrior;
    /** Symmetric Dirichlet base-measure concentration a_π on each class profile
     *  (default 1 = uniform on the simplex). */
    dirichletConc?: Real;
    /** Number of Neal Algorithm-8 auxiliary classes m for the reassignment sweep.
     *  Default 3. */
    auxClasses?: number;
    /** Reassignment Gibbs sweep: subsample fraction (default 1 = full scan) + weight (default 1). */
    reassignSubsample?: Real;
    reassignWeight?: Real;
    /** α_c slice-sampler weight (default 1 = sample the concentration) + slice width (default 1). */
    alphaWeight?: Real;
    alphaSliceWidth?: Real;
    /** Per-class profile Dirichlet-RW move: weight (default 1) + proposal concentration κ
     *  (default 500 — larger κ ⇒ smaller steps). */
    profileWeight?: Real;
    profileKappa?: Real;
}

/**
 * The CAT-Poisson `LogTargetTerm` (`\secref{cat}`).  Increment 1: owns the
 * `column.catClass` / `cat.profiles` / `cat.alphaZ` slots, overrides
 * `'substitution-felsenstein'` with the per-column F81 mixture, and contributes the
 * CRP + Dirichlet + Gamma prior via `logProb`.  Operators (site reassignment,
 * profile resample, α slice) land in later increments; at the initial single-class
 * state the override is a no-op (`Σ_col ColumnLogProb` under the base F81 Q).
 */
export function catPoissonPrior(base: TKF92Params, opts: CatPoissonOpts = {}): LogTargetTerm {
    const alphaZ0 = opts.alphaZ ?? 1;
    if (!(alphaZ0 > 0) || !Number.isFinite(alphaZ0)) {
        throw new Error(`catPoissonPrior: alphaZ must be positive finite, got ${alphaZ0}`);
    }
    const alphaPrior: GammaPrior = opts.alphaZPrior ?? { shape: 1, rate: 1 };
    const aPi = opts.dirichletConc ?? 1;
    const A = base.sub.getRepresentativeDense().getSize();
    const baseEqm = base.sub.getRepresentativeDense().getEqmProbs();

    const readAlphaZ = (extra: Map<string, StateSlot>): Real =>
        (extra.get(CAT_ALPHA_SLOT)?.value as number[] | undefined)?.[0] ?? alphaZ0;

    // 'substitution-felsenstein' override: Σ_columns ColumnLogProb(col | Q^(class(col))),
    // one prefels per OCCUPIED class (built lazily, reused across that class's columns —
    // the MixDom per-class-prefels amortisation).  UNTEMPERED (runner applies 1/T_sub).
    const subOverride: LikelihoodFactorOverride = async (history, _params, extra) => {
        const ctx = buildClusterContext(history);
        const catClass = readCatClass(extra);
        const profiles = readProfiles(extra);
        const prefelsByClass = new Map<number, PrecomputedFelsensteinParams>();
        let sum = 0;
        for (const col of ctx.msa) {
            const cid = catClass.get(ctx.colHash.get(col)!) ?? 0;
            let pf = prefelsByClass.get(cid);
            if (pf === undefined) {
                const pi = profiles[cid] ?? baseEqm;   // guard a not-yet-materialised class
                const Qc = buildF81PoissonQ(pi, base.sub);
                pf = precomputeFelsensteinParams(Qc, history.branchLength, history.tree, ctx.root);
                prefelsByClass.set(cid, pf);
            }
            sum += ColumnLogProb(ColumnResidues(col, history.seqs), col, history.tree, pf, ctx.root);
        }
        return sum;
    };

    // Prior: Ewens CRP over class occupancies + Dirichlet(a_π) on each OCCUPIED profile
    // + Gamma(α_c).  (The per-class Dirichlet is summed only over occupied classes — an
    // empty class carries no equilibrium in the DP.)
    const logProb = (state: ChainState): Real => {
        const ctx = buildClusterContext(state.history);
        const catClass = readCatClass(state.extra);
        const profiles = readProfiles(state.extra);
        const alphaZ = readAlphaZ(state.extra);
        let lp = crpLogDensity(catBlockSizes(catClass, ctx), alphaZ);
        const aVec = new Array(A).fill(aPi);
        for (const cid of occupiedClasses(catClass, ctx)) {
            lp += logDirichletDensity(profiles[cid] ?? baseEqm, aVec);
        }
        lp += logGammaDensity(alphaZ, alphaPrior);
        return lp;
    };

    return {
        name: 'catPoissonPrior',
        stateSchema: [
            { slotName: CAT_CLASS_SLOT, kind: 'StringMap' },
            { slotName: CAT_PROFILES_SLOT, kind: 'RealArray' },
            { slotName: CAT_ALPHA_SLOT, kind: 'RealArray' },
        ],
        requiredConstraints: {},
        logProb,
        operators: [
            // Inc 2: DP-mixture site reassignment (Neal Alg 8) + α_c slice.
            catReassignGibbsOperator(base, {
                dirichletConc: aPi, auxClasses: opts.auxClasses ?? 3,
                subsampleFraction: opts.reassignSubsample, weight: opts.reassignWeight, alphaZ: alphaZ0,
            }),
            catAlphaSliceOperator(alphaPrior.shape, alphaPrior.rate, opts.alphaSliceWidth ?? 1, opts.alphaWeight ?? 1),
            // Inc 3: per-class profile resample (Dirichlet-RW MH).
            catProfileSlideOperator(opts.profileKappa ?? 500, opts.profileWeight ?? 1),
        ],
        likelihoodFactorOverrides: new Map([['substitution-felsenstein', subOverride]]),
        // F2.5 moving-alignment column repair (`\secref{cat-moving-align}`): a column-changing
        // alignment/topology move is scored DECOUPLED (this factor stripped ⇒ base Felsenstein),
        // then `onHistoryProposed` re-keys persisting columns' classes + seats born columns from
        // the CRP prior predictive, supplying the class-aware correction `\eqref{eq:catrepairhr}`.
        // Absent-of-any-align-move ⇒ never fires (fixed-alignment CAT stays bit-identical).
        realignDecoupledFactors: ['substitution-felsenstein'],
        onHistoryProposed: (oldState, proposedHistory, rng) =>
            catColumnChangingRepair(oldState, proposedHistory, rng, { base, aPi, alphaZ: alphaZ0 }),
        sampleInitial: (_rng: RandomNumberGenerator): Map<string, StateSlot> => {
            const m = new Map<string, StateSlot>();
            m.set(CAT_CLASS_SLOT, { kind: 'StringMap', value: new Map<string, string>() }); // all class 0
            m.set(CAT_PROFILES_SLOT, writeProfiles([[...baseEqm]]));                          // 1 class = base π
            m.set(CAT_ALPHA_SLOT, { kind: 'RealArray', value: [alphaZ0] });
            return m;
        },
    };
}
