/**
 * F2.8 — a concrete pooled-Gibbs {@link CollectionOperator} for the SHARED GTR
 * frequencies, fitted jointly across families (the `~/tkf-dp` pooled-corpus
 * regime).  The single-family GTR block-Gibbs (`gtr-blockgibbs.ts`) has only a
 * Gibbs/data-informed move (no single-`ChainState` MH slide), so sharing it
 * across families needs the collection-operator path.
 *
 * The Holmes-Rubin E-step (`holmesRubinEStepAuto`) returns sufficient statistics
 * (Nij / Ti / rootOcc) that are ADDITIVE over independent data, so the pooled
 * conditional is obtained by SUMMING the per-family stats and drawing once — this
 * is the only genuinely new step; the block-Dirichlet draw + logHR are reused
 * verbatim from the (DB-validated) `FreqBlockOperator`.  The proposal is accepted
 * by the multi-family runner's `globalMetropolisStep` (Σ_f M-H, shared prior once),
 * so DB-correctness is inherited.
 */
import { TKF92Params, tkf92ParamsFromState } from '../tkf';
import { CollectionOperator, StateSlot } from '../priors';
import { Real } from '../mathutil';
import { History } from '../history';
import { holmesRubinEStepAuto } from '../wasm/holmes-rubin-wasm';
import { HolmesRubinStats } from './holmes-rubin';
import { pickBlock, uniformizationAlpha, proposeFreqSubSimplex, freqSubSimplexLogQ } from './block-gibbs';

/**
 * Sum the Holmes-Rubin E-step over a collection of family histories under one
 * SHARED substitution model — the pooled sufficient statistics.  Nij / Ti /
 * rootOcc / logL are all sums over (columns × branches) of independent
 * per-family quantities, so the corpus statistic is the elementwise sum. */
export async function pooledHolmesRubinStats(
    histories: History[],
    // eslint-disable-next-line @typescript-eslint/no-explicit-any -- DenseRateMatrix, kept loose as in gtr-blockgibbs
    sub: any,
): Promise<HolmesRubinStats> {
    if (histories.length === 0) throw new Error('pooledHolmesRubinStats: no families');
    const A = (sub.getEqmProbs() as Real[]).length;
    const Nij = Array.from({ length: A }, () => new Array<Real>(A).fill(0));
    const Ti = new Array<Real>(A).fill(0);
    const rootOcc = new Array<Real>(A).fill(0);
    let logL = 0;
    for (const h of histories) {
        const s = await holmesRubinEStepAuto(h, sub);
        logL += s.logL;
        for (let i = 0; i < A; i++) {
            Ti[i] += s.Ti[i];
            rootOcc[i] += s.rootOcc[i];
            for (let j = 0; j < A; j++) Nij[i][j] += s.Nij[i][j];
        }
    }
    return { logL, Nij, Ti, rootOcc };
}

export interface GtrPooledFreqOpts {
    aPi?: Real;          // Dirichlet prior pseudocount on frequencies (default 1)
    freqBlockSize?: number; // K frequencies resampled per move (default 4)
    freqConc?: Real;     // within-block Dirichlet concentration S (default 80)
    weight?: Real;       // selection weight in the global sweep (default 1)
}

/**
 * Pooled GTR-FREQUENCY block-Gibbs collection operator.  Mirrors
 * `FreqBlockOperator` (the uniformization sub-simplex Dirichlet move,
 * `\secref{subparamgibbs}`) but (i) reads/writes the SHARED `gtr.frequencies`
 * slot in `globalExtra`, and (ii) builds its conditional from the POOLED E-step
 * over all families.  K/S are fixed (no adapt hook on collection ops yet). */
export function gtrPooledFreqCollectionOperator(base: TKF92Params, opts: GtrPooledFreqOpts = {}): CollectionOperator {
    const aPi = opts.aPi ?? 1;
    const K = Math.max(2, Math.round(opts.freqBlockSize ?? 4));
    const S = Math.max(2, opts.freqConc ?? 80);
    return {
        name: 'gtrPooledFreq',
        effectClass: ['param'],
        weight: opts.weight ?? 1,
        async proposeCollection(families, globalExtra, rng) {
            const frSlot = globalExtra.get('gtr.frequencies');
            if (!frSlot) return null; // frequencies not shared globally ⇒ nothing to do
            const piCur = (frSlot.value as Real[]).slice();
            const A = piCur.length;
            const histories = families.map((f) => f.history);
            // Current pooled stats under the shared GTR (folded from globalExtra).
            const subCur = tkf92ParamsFromState(globalExtra, base).sub as never as { getMatrix(): { get(ij: [number, number]): number } };
            const stCur = await pooledHolmesRubinStats(histories, subCur);
            const B = pickBlock(A, Math.min(K, A), rng);
            const Mcur = subCur.getMatrix();
            const alphaFwd = uniformizationAlpha(A, aPi, stCur, (i, j) => Mcur.get([i, j]), piCur);
            const { piNew, qCur, qNew } = proposeFreqSubSimplex(piCur, B, S, alphaFwd, rng);
            const proposed = new Map(globalExtra);
            proposed.set('gtr.frequencies', { kind: 'RealArray', value: piNew } as StateSlot);
            // Reverse pooled stats under the proposed shared GTR.
            const subNew = tkf92ParamsFromState(proposed, base).sub as never as { getMatrix(): { get(ij: [number, number]): number } };
            const stNew = await pooledHolmesRubinStats(histories, subNew);
            const Mnew = subNew.getMatrix();
            const alphaRev = uniformizationAlpha(A, aPi, stNew, (i, j) => Mnew.get([i, j]), piNew);
            const logHR = freqSubSimplexLogQ(qCur, B, S, alphaRev) - freqSubSimplexLogQ(qNew, B, S, alphaFwd);
            return { proposed, logHR: Number.isFinite(logHR) ? logHR : -Infinity };
        },
    };
}
