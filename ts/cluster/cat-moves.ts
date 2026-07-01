/**
 * CAT (F2.5) MCMC operators — Increment 2 (`\secref{cat-inference}`).
 *
 *   - {@link catReassignGibbsOperator}: the Dirichlet-process site-reassignment
 *     Gibbs sweep via Neal's Algorithm 8 (`\cite{Neal2000}`).  Non-conjugate (the
 *     Felsenstein column likelihood is not conjugate to the Dirichlet base measure),
 *     so a fresh class is proposed by `m` auxiliary profiles drawn from `G_0`; when
 *     the column being moved is a singleton, one auxiliary reuses its current
 *     equilibrium so the augmented sweep is an exact Gibbs step (`kind:'gibbs'`).
 *   - {@link catAlphaSliceOperator}: the concentration α_c slice sampler
 *     (`\cite{Neal2003}`), the CAT-slot analogue of `cluster.alphaZSlice`.
 *
 * Both read/write only the CAT slots (`column.catClass`, `cat.profiles`,
 * `cat.alphaZ`); the reassignment sweep scores columns with the SAME F81 Q and
 * `ColumnLogProb` the term's `'substitution-felsenstein'` override uses, so the
 * Gibbs targets the model's own conditional.
 */
import { Real, RandomNumberGenerator, logSumExp } from '../mathutil';
import { TKF92Params } from '../tkf';
import { Operator, ChainState, StateSlot, EffectClass } from '../priors';
import { precomputeFelsensteinParams, ColumnLogProb, PrecomputedFelsensteinParams } from '../felsenstein';
import { ColumnResidues } from '../msa';
import { buildClusterContext } from './cluster-likelihood';
import { crpLogDensity } from './cap2-crp';
import { sampleDirichlet, logDirichletDensity } from '../substmodels/gtr';
import { sliceSample } from '../slice';
import {
    buildF81PoissonQ, readCatClass, readProfiles, writeProfiles, catBlockSizes,
    CAT_CLASS_SLOT, CAT_PROFILES_SLOT, CAT_ALPHA_SLOT,
} from './cat';

/** Draw index i with probability ∝ exp(logW[i]) (subtractive cumulative, logSumExp-normalised). */
function drawCategoricalLog(logW: Real[], rng: RandomNumberGenerator): number {
    const Z = logSumExp(logW);
    let u = rng();
    for (let i = 0; i < logW.length; i++) { u -= Math.exp(logW[i] - Z); if (u <= 0) return i; }
    return logW.length - 1;
}

export interface CatReassignConfig {
    /** Symmetric Dirichlet base-measure concentration a_π (default 1). */
    dirichletConc?: Real;
    /** Neal Algorithm-8 auxiliary count m (default 3). */
    auxClasses?: number;
    /** Fraction of columns swept per call (default 1.0 = a full systematic scan,
     *  exactly π-invariant; lower for cheaper cost under a static alignment). */
    subsampleFraction?: number;
    /** Move-selection weight (default 1). */
    weight?: Real;
    /** Initial α_c fallback when the slot is absent (default 1). */
    alphaZ?: Real;
}

/**
 * The CAT site-reassignment Gibbs sweep (Neal Algorithm 8).  `kind:'gibbs'` —
 * every single-column update is an exact draw from its full conditional, so the
 * runner accepts deterministically.
 */
export function catReassignGibbsOperator(base: TKF92Params, cfg: CatReassignConfig = {}): Operator {
    const aPi = cfg.dirichletConc ?? 1;
    const m = cfg.auxClasses ?? 3;
    const subsample = cfg.subsampleFraction ?? 1.0;
    const alphaZ0 = cfg.alphaZ ?? 1;
    const A = base.sub.getRepresentativeDense().getSize();

    return {
        name: 'cat.reassignGibbs',
        constraints: { preserves: [] },
        effectClass: ['partition'] as EffectClass[],
        kind: 'gibbs',
        weight: cfg.weight ?? 1,
        propose: (state: ChainState, rng: RandomNumberGenerator): { proposed: ChainState; logHR: Real } => {
            const ctx = buildClusterContext(state.history);
            const { root } = ctx;
            const alphaZ = (state.extra.get(CAT_ALPHA_SLOT)?.value as number[] | undefined)?.[0] ?? alphaZ0;

            // Working state: assignment (coord-key → class-id) + profiles (class-id → π).
            // Class-ids are arbitrary integers here (a monotonic counter); the final slot
            // renumbers occupied classes to a contiguous 0..K-1.
            const assign = readCatClass(state.extra);               // coord-key → class-id
            const profArr = readProfiles(state.extra);              // index = class-id 0..K-1
            const profiles = new Map<number, Real[]>();
            profArr.forEach((p, c) => profiles.set(c, p));
            // Any column whose class-id is missing a profile (should not happen) or is
            // class 0 with no profiles at all: seed class 0 = base equilibrium.
            if (profiles.size === 0) profiles.set(0, [...base.sub.getRepresentativeDense().getEqmProbs()]);

            // Running occupancy + a prefels cache (rebuilt when a class's π changes; π's
            // are static across this sweep, so each occupied class is precomputed once).
            const occ = new Map<number, number>();
            for (const col of ctx.msa) {
                const c = assign.get(ctx.colHash.get(col)!) ?? 0;
                occ.set(c, (occ.get(c) ?? 0) + 1);
            }
            const prefelsCache = new Map<number, PrecomputedFelsensteinParams>();
            const prefelsFor = (c: number): PrecomputedFelsensteinParams => {
                let pf = prefelsCache.get(c);
                if (pf === undefined) {
                    const Qc = buildF81PoissonQ(profiles.get(c)!, base.sub);
                    pf = precomputeFelsensteinParams(Qc, state.history.branchLength, state.history.tree, root);
                    prefelsCache.set(c, pf);
                }
                return pf;
            };
            const colLL = (col: typeof ctx.msa[number], pf: PrecomputedFelsensteinParams): Real =>
                ColumnLogProb(ColumnResidues(col, state.history.seqs), col, state.history.tree, pf, root);

            let nextId = Math.max(0, ...profiles.keys()) + 1;

            // Draw the sweep set first (only rng before the per-column resamples).
            const sweep = ctx.msa.filter(() => subsample >= 1 || rng() < subsample);

            for (const colI of sweep) {
                const hI = ctx.colHash.get(colI)!;
                const ci = assign.get(hI) ?? 0;
                // Remove column i from its class.
                const remaining = (occ.get(ci) ?? 1) - 1;
                occ.set(ci, remaining);
                const wasSingleton = remaining === 0;

                // Candidate weights: existing occupied classes + m Algorithm-8 auxiliaries.
                const logW: Real[] = [];
                const candId: (number | null)[] = [];   // existing class-id, or null = fresh
                const candPi: Real[][] = [];
                for (const [c, n] of occ) {
                    if (n <= 0) continue;                // ci may now be 0-occupancy (skip)
                    logW.push(Math.log(n) + colLL(colI, prefelsFor(c)));
                    candId.push(c); candPi.push(profiles.get(c)!);
                }
                // Auxiliaries: if i was a singleton, reuse its π as auxiliary 1 (Neal Alg 8),
                // else all m fresh from G_0 = Dirichlet(a_π·1).
                const aVec = new Array(A).fill(aPi);
                const auxPis: Real[][] = [];
                if (wasSingleton) auxPis.push(profiles.get(ci)!);
                while (auxPis.length < m) auxPis.push(sampleDirichlet(aVec, rng));
                for (const pi of auxPis) {
                    const Qa = buildF81PoissonQ(pi, base.sub);
                    const pf = precomputeFelsensteinParams(Qa, state.history.branchLength, state.history.tree, root);
                    logW.push(Math.log(alphaZ / m) + colLL(colI, pf));
                    candId.push(null); candPi.push(pi);
                }

                // Draw + commit.
                const k = drawCategoricalLog(logW, rng);
                // The vacated singleton class ci is gone regardless of the draw (a chosen
                // reused-aux is re-instantiated as a fresh class below — an id relabel only).
                if (wasSingleton) { occ.delete(ci); profiles.delete(ci); prefelsCache.delete(ci); }

                if (candId[k] !== null) {
                    const c = candId[k] as number;
                    assign.set(hI, c); occ.set(c, (occ.get(c) ?? 0) + 1);
                } else {
                    const newId = nextId++;
                    profiles.set(newId, candPi[k]); occ.set(newId, 1); assign.set(hI, newId);
                    // (prefelsCache for newId is filled lazily by prefelsFor if it is revisited.)
                }
            }

            // Renumber occupied classes to contiguous 0..K-1 and serialize.
            const occupied = [...occ.entries()].filter(([, n]) => n > 0).map(([c]) => c);
            const relabel = new Map<number, number>();
            occupied.forEach((c, idx) => relabel.set(c, idx));
            const newAssign = new Map<string, string>();
            for (const col of ctx.msa) {
                const c = assign.get(ctx.colHash.get(col)!) ?? 0;
                newAssign.set(ctx.colHash.get(col)!, String(relabel.get(c)!));
            }
            const newProfiles: Real[][] = occupied.map((c) => profiles.get(c)!);

            const newExtra = new Map(state.extra);
            newExtra.set(CAT_CLASS_SLOT, { kind: 'StringMap', value: newAssign });
            newExtra.set(CAT_PROFILES_SLOT, writeProfiles(newProfiles));
            return { proposed: { history: state.history, extra: newExtra }, logHR: 0 };
        },
    };
}

/**
 * The per-class profile resample (`\secref{cat-inference}`) — a per-class Dirichlet
 * random-walk Metropolis move on one occupied class's equilibrium `π^(c)`.
 *
 * `kind:'mh'`: the operator returns ONLY the proposal Hastings ratio
 * `log q(π|π') − log q(π'|π)`; the runner adds the target-likelihood delta (the
 * `'substitution-felsenstein'` override re-scores under the proposed `π^(c)` via
 * `bindExtra`) and the prior delta (the term's `logProb` carries the `Dirichlet(a_π)`
 * base-measure prior on each `π^(c)`).  Proposal `π' ~ Dirichlet(κ·π)`; a larger κ ⇒
 * smaller steps.  This is the DB-exact but un-data-informed profile move; the
 * uniformization-Dirichlet data-informed form of `\secref{subparamgibbsmix}` (which
 * needs a column-restricted Holmes–Rubin E-step) is a later perf increment.
 */
export function catProfileSlideOperator(kappa = 500, weight = 1): Operator {
    return {
        name: 'cat.profileSlide',
        constraints: { preserves: [] },
        effectClass: ['param'] as EffectClass[],
        kind: 'mh',
        weight,
        propose: (state: ChainState, rng: RandomNumberGenerator): { proposed: ChainState; logHR: Real } => {
            const ctx = buildClusterContext(state.history);
            const profiles = readProfiles(state.extra);
            const occupied = [...new Set(ctx.msa.map(col => (readCatClass(state.extra).get(ctx.colHash.get(col)!) ?? 0)))];
            if (occupied.length === 0 || profiles.length === 0) return { proposed: state, logHR: 0 };
            // Pick one occupied class uniformly.
            const c = occupied[Math.min(occupied.length - 1, Math.floor(rng() * occupied.length))];
            const piOld = profiles[c];
            const alphaFwd = piOld.map(p => kappa * p);
            const piNew = sampleDirichlet(alphaFwd, rng);
            const alphaRev = piNew.map(p => kappa * p);
            // Hastings ratio for the Dirichlet-RW proposal: q(old|new)/q(new|old).
            const logHR = logDirichletDensity(piOld, alphaRev) - logDirichletDensity(piNew, alphaFwd);

            const newProfiles = profiles.map((p, i) => i === c ? piNew : p);
            const extra = new Map(state.extra);
            extra.set(CAT_PROFILES_SLOT, writeProfiles(newProfiles));
            return { proposed: { history: state.history, extra }, logHR };
        },
    };
}

/**
 * The CAT concentration α_c slice sampler (`\cite{Neal2003}`) — the CAT-slot analogue
 * of `cluster.alphaZSlice`.  Slices `log α_c` against the Ewens density over the class
 * occupancies + a `Gamma(shape, rate)` prior (+ the log-Jacobian).  `kind:'gibbs'`.
 */
export function catAlphaSliceOperator(priorShape: Real, priorRate: Real, sliceWidth: Real, weight: Real): Operator {
    return {
        name: 'cat.alphaZSlice',
        constraints: { preserves: [] },
        effectClass: ['param'] as EffectClass[],
        kind: 'gibbs',
        weight,
        propose: (state: ChainState, rng: RandomNumberGenerator): { proposed: ChainState; logHR: Real } => {
            const slot = state.extra.get(CAT_ALPHA_SLOT);
            if (!slot) throw new Error('cat.alphaZSlice: cat.alphaZ slot absent');
            const alphaZ = (slot.value as Real[])[0];
            const ctx = buildClusterContext(state.history);
            const blockSizes = catBlockSizes(readCatClass(state.extra), ctx);
            const logDensity = (t: Real): Real => {
                const al = Math.exp(t);
                return crpLogDensity(blockSizes, al) + (priorShape - 1) * t - priorRate * al + t;
            };
            const tNew = sliceSample({ logDensity }, Math.log(alphaZ), sliceWidth, 50, rng);
            const extra = new Map(state.extra);
            extra.set(CAT_ALPHA_SLOT, { kind: 'RealArray', value: [Math.exp(tNew)] });
            return { proposed: { history: state.history, extra }, logHR: 0 };
        },
    };
}
