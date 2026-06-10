/**
 * F5.10 Tabulated likelihood approximator (combined Q + α/β/γ
 * tabulation over a shared time grid).
 *
 * The chain state stays continuous — branches are real-valued,
 * BranchSliding / TreeScaling work unmodified — but the time-dependent
 * factors of the data likelihood (the substitution `exp(Q·t)` AND the
 * indel α(t), β(t), γ(t)) are replaced with tabulated approximations
 * over a fixed branch-length grid.  The chain targets a piecewise-
 * constant (or piecewise-linear) approximation of the posterior; the
 * bias is the tabulation error and converges to zero as the grid
 * densifies.
 *
 * Critically: BOTH halves of the time-dependent likelihood use the
 * SAME grid.  Without this, substitution-side cache hits would be
 * undone by the continuous indel-side ComputeTKFProbs evaluations.
 * The shared grid means cache keys built via `gridTreeHash` (which
 * quantises branch lengths to grid indices) produce real cross-
 * iteration hits regardless of which side of the eval the call passes
 * through.
 *
 * Architecture: this term's `paramsOverlay` returns a fresh
 * `TKF92Params` whose `.sub` is a `TabulatedRateMatrix(baseSub, gridSpec)`
 * AND whose `.tkfProbsTabulation` is the parallel tabulation of
 * `ComputeTKFProbs` at the same grid.  The Felsenstein code is
 * unaware (it just calls `rateMatrix.exp(length)` on the tabulated
 * matrix); the pair-HMM code is unaware (it just calls
 * `ComputeTKFProbs(params, length)` which short-circuits to the
 * tabulation when present).
 */
import { Integer, Real } from '../mathutil';
import { LogTargetTerm, StateSlot } from '../priors';
import { GridSpec, makeGeometricGrid } from '../submat';

export interface TabulatedLikelihoodOpts {
    /** Branch-length grid points.  Either pass this directly OR pass
     *  `{ cMin, ratio, K }` to construct a geometric grid via
     *  `makeGeometricGrid`. */
    gridPoints?: Real[];
    /** Smallest grid point (used by the geometric-grid constructor). */
    cMin?: Real;
    /** Ratio between adjacent geometric-grid points. */
    ratio?: Real;
    /** Number of geometric-grid points. */
    K?: Integer;
    /** Lookup mode for both the substitution-side `TabulatedRateMatrix`
     *  and the indel-side `TKFProbsTabulation`.  Default
     *  `'piecewise-constant'` — gives cross-iteration cache hits
     *  whenever bls stay in the same cell.  `'piecewise-linear'` gives
     *  per-cell variation, so cache hits require bls to coincide
     *  bit-exactly (defeats the cache-benefit motivation; use only
     *  when gradient-aware MCMC is the goal). */
    mode?: GridSpec['mode'];
}

/**
 * Build a `LogTargetTerm` that wraps both halves of the time-dependent
 * TKF92 likelihood with a shared-grid tabulation.  The term carries no
 * sampled state — the grid is a hyperparameter baked into the closure.
 * `logProb` returns 0 (the tabulation introduces no prior contribution;
 * it's a function-approximator on the likelihood, not a prior
 * modification on the state space).
 *
 * Slot ownership: this term owns NO canonical slots.  It does its work
 * entirely via `paramsOverlay`, which is permitted because no other
 * term currently overlays both `.sub` and `.tkfProbsTabulation`.
 */
export function tabulatedLikelihoodApproximator(opts: TabulatedLikelihoodOpts): LogTargetTerm {
    const mode = opts.mode ?? 'piecewise-constant';
    let gridPoints: Real[];
    if (opts.gridPoints) {
        gridPoints = [...opts.gridPoints];
    } else {
        if (opts.cMin === undefined || opts.ratio === undefined || opts.K === undefined) {
            throw new Error(
                'tabulatedLikelihoodApproximator: either gridPoints or (cMin, ratio, K) must be provided',
            );
        }
        gridPoints = makeGeometricGrid(opts.cMin, opts.ratio, opts.K);
    }
    if (gridPoints.length < 2) {
        throw new Error('tabulatedLikelihoodApproximator: grid must have ≥ 2 points');
    }
    const modeFloat = mode === 'piecewise-constant' ? 0 : 1;
    return {
        name: 'tabulatedLikelihoodApproximator',
        stateSchema: [
            { slotName: 'time.gridPoints', kind: 'RealArray' },
            { slotName: 'time.gridMode',   kind: 'RealArray' },
        ],
        requiredConstraints: {},
        operators: [],
        sampleInitial: () => {
            const m = new Map<string, StateSlot>();
            m.set('time.gridPoints', { kind: 'RealArray', value: [...gridPoints] });
            m.set('time.gridMode',   { kind: 'RealArray', value: [modeFloat] });
            return m;
        },
        logProb: () => 0,
    };
}
