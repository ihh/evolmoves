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
import { catReassignGibbsOperator, catAlphaSliceOperator, catProfileSlideOperator, catProfileInformedOperator, catRhoSlideOperator } from './cat-moves';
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
/** CAT-GTR (`\secref{cat-gtr}`): the SHARED GTR exchangeability vector ρ (length A(A−1)/2,
 *  scale-free — normalised to unit rate per class).  Present ONLY under `--cat-gtr`; absent ⇒
 *  CAT-Poisson (uniform exchangeabilities), and the whole feature is bit-identical. */
export const CAT_RHO_SLOT = 'cat.rho';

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

/**
 * Build a CAT class's rate matrix from its equilibrium `π^(c)` and the model's
 * exchangeabilities (`\secref{cat-gtr}` `\eqref{eq:catgtrq}`): when `rho` is given
 * (CAT-GTR — a SHARED GTR exchangeability vector over the DP classes) the class
 * generator is `Q_ij = ρ_ij·π_j` (`buildGtrRateMatrix`, unit-rate normalised); when
 * `rho` is `undefined` (CAT-Poisson) it is EXACTLY {@link buildF81PoissonQ} — the same
 * call, so the CAT-Poisson path is bit-identical.  A UNIFORM `rho` (all equal) reduces
 * CAT-GTR to CAT-Poisson (at `rho = [1,1,…]` it is the identical `buildGtrRateMatrix`
 * call as `buildF81PoissonQ`, hence Object.is-identical).
 */
export function buildCatClassQ(pi: Real[], rho: Real[] | undefined, baseSub: RateMatrix): DenseRateMatrix {
    if (rho === undefined) return buildF81PoissonQ(pi, baseSub);
    return buildGtrRateMatrix(rho, pi, baseSub.getRepresentativeDense(), true);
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

/** Read the SHARED CAT-GTR exchangeability vector ρ (CAT-Poisson ⇒ slot absent ⇒ `undefined`). */
export function readRho(extra: Map<string, StateSlot>): Real[] | undefined {
    const v = extra.get(CAT_RHO_SLOT)?.value as number[] | undefined;
    return v && v.length > 0 ? v : undefined;
}

/** ρ/Σρ — the identifiable (scale-free) normalisation of the shared exchangeabilities. */
export function normaliseSimplex(v: Real[]): Real[] {
    let s = 0;
    for (const x of v) s += x;
    return v.map((x) => x / s);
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
    /** DATA-INFORMED per-class profile move (`\secref{cat-datainformed-profile}`): the
     *  uniformization/expected-count Dirichlet proposal metropolized against the true CAT
     *  likelihood (reverse-E-step firewall).  Weight default 0 (OFF ⇒ bit-identical to the
     *  shipped CAT); its Dirichlet base concentration δ defaults to the base measure a_π. */
    profileInformedWeight?: Real;
    profileInformedConc?: Real;
    /** CAT-GTR (`\secref{cat-gtr}`): share ONE sampled GTR exchangeability vector ρ across the DP
     *  classes (each class keeps its own π).  Default false ⇒ CAT-Poisson (uniform exchangeabilities,
     *  bit-identical to the shipped path). */
    gtr?: boolean;
    /** With `gtr`: symmetric Dirichlet base-measure concentration a_ρ on the shared ρ (default 1). */
    rhoConc?: Real;
    /** With `gtr`: shared-ρ Dirichlet-RW move weight (default 1) + proposal concentration κ_ρ
     *  (default 500). */
    rhoWeight?: Real;
    rhoKappa?: Real;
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
    // CAT-GTR (\secref{cat-gtr}): a SHARED exchangeability vector ρ over the DP classes.
    const gtr = !!opts.gtr;
    const aRho = opts.rhoConc ?? 1;
    const nExch = (A * (A - 1)) / 2;

    const readAlphaZ = (extra: Map<string, StateSlot>): Real =>
        (extra.get(CAT_ALPHA_SLOT)?.value as number[] | undefined)?.[0] ?? alphaZ0;

    // 'substitution-felsenstein' override: Σ_columns ColumnLogProb(col | Q^(class(col))),
    // one prefels per OCCUPIED class (built lazily, reused across that class's columns —
    // the MixDom per-class-prefels amortisation).  UNTEMPERED (runner applies 1/T_sub).
    const subOverride: LikelihoodFactorOverride = async (history, _params, extra) => {
        const ctx = buildClusterContext(history);
        const catClass = readCatClass(extra);
        const profiles = readProfiles(extra);
        const rho = readRho(extra);   // CAT-GTR shared exchangeabilities (undefined ⇒ F81/Poisson)
        const prefelsByClass = new Map<number, PrecomputedFelsensteinParams>();
        let sum = 0;
        for (const col of ctx.msa) {
            const cid = catClass.get(ctx.colHash.get(col)!) ?? 0;
            let pf = prefelsByClass.get(cid);
            if (pf === undefined) {
                const pi = profiles[cid] ?? baseEqm;   // guard a not-yet-materialised class
                const Qc = buildCatClassQ(pi, rho, base.sub);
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
        // CANONICAL order (ledger reproducibility): crpLogDensity is a symmetric function of the block-size
        // multiset (sort ascending fixes its f64 summation order); the per-class Dirichlet sum runs over
        // occupied class-ids in ascending order (content-derived), not Set-iteration order.
        let lp = crpLogDensity([...catBlockSizes(catClass, ctx)].sort((a, b) => a - b), alphaZ);
        const aVec = new Array(A).fill(aPi);
        for (const cid of [...occupiedClasses(catClass, ctx)].sort((a, b) => a - b)) {
            lp += logDirichletDensity(profiles[cid] ?? baseEqm, aVec);
        }
        lp += logGammaDensity(alphaZ, alphaPrior);
        // CAT-GTR (\secref{cat-gtr}): the shared ρ carries a symmetric Dirichlet(a_ρ) prior on its
        // NORMALISED simplex (ρ is scale-free — Q is unit-rate-rescaled per class — so the identifiable
        // quantity is ρ/Σρ; the seed ρ=[1,…] normalises to the uniform simplex, consistent post-move
        // where the slide stores a simplex directly).
        const rho = readRho(state.extra);
        if (rho !== undefined) lp += logDirichletDensity(normaliseSimplex(rho), new Array(nExch).fill(aRho));
        return lp;
    };

    return {
        name: 'catPoissonPrior',
        stateSchema: [
            { slotName: CAT_CLASS_SLOT, kind: 'StringMap' },
            { slotName: CAT_PROFILES_SLOT, kind: 'RealArray' },
            { slotName: CAT_ALPHA_SLOT, kind: 'RealArray' },
            ...(gtr ? [{ slotName: CAT_RHO_SLOT, kind: 'RealArray' as const }] : []),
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
            // Data-informed profile resample (\secref{cat-datainformed-profile}): opt-in (default weight 0),
            // so registering it is a NO-OP unless requested ⇒ the shipped CAT path stays bit-identical.
            ...((opts.profileInformedWeight ?? 0) > 0
                ? [catProfileInformedOperator(base, { priorConc: opts.profileInformedConc ?? aPi, weight: opts.profileInformedWeight })]
                : []),
            // CAT-GTR (\secref{cat-gtr}): the shared-ρ Dirichlet-RW MH (only when gtr is on).
            ...(gtr ? [catRhoSlideOperator(opts.rhoKappa ?? 500, opts.rhoWeight ?? 1)] : []),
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
            // CAT-GTR: seed the shared ρ at UNIFORM exchangeabilities (all 1) ⇒ the initial state is
            // BIT-IDENTICAL to CAT-Poisson (buildCatClassQ routes ρ=[1,…] to the same buildGtrRateMatrix
            // call as buildF81PoissonQ).  ρ is scale-free (unit-rate normalised per class); the Dirichlet
            // prior/proposal act on its normalisation.
            if (gtr) m.set(CAT_RHO_SLOT, { kind: 'RealArray', value: new Array(nExch).fill(1) });
            return m;
        },
    };
}
