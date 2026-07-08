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
import { CollectionOperator, StateSlot, EffectClass } from '../priors';
import { type MoveDescriptor } from '../moves/move-descriptor';
import { Real } from '../mathutil';
import { History } from '../history';
import { ForkedRng } from '../rng';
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
 * over all families.  K/S are fixed (no adapt hook on collection ops yet).
 *
 * A CLASS (not a factory closure) so the captured config becomes inspectable
 * `private readonly` fields + a self-describing {@link MoveDescriptor}, closing the
 * closure-opacity hazard.  This is a {@link CollectionOperator} (pooled
 * `proposeCollection`, not a single-`ChainState` `propose`), so it cannot
 * `implements Move` (whose Operator base needs `propose`); it carries the same
 * descriptor metadata directly.  No mutable/adaptation state ⇒ no serializeState.
 * The propose math is byte-identical to the prior closure form. */
export class GtrPooledFreqCollectionOperator implements CollectionOperator {
    readonly name = 'gtrPooledFreq';
    readonly effectClass: EffectClass[] = ['param'];
    readonly weight: Real;
    readonly descriptor: MoveDescriptor = {
        name: 'gtrPooledFreq', cliFlag: '--weight-gtr-pooled-freq', weightKey: 'weight',
        label: 'Pooled shared-GTR frequency block-Gibbs', tier: 'plugin', owner: 'gtr',
        summary: 'Uniformization sub-simplex Dirichlet block resample of the shared GTR frequencies, pooled across all families.',
        samples: ['param'], preserves: [], kind: 'mh',
        policy: 'pooled-corpus uniformization-Dirichlet sub-simplex block move (Metropolis-Hastings)',
        cost: { total: 'N·L·A', span: 'log N', memory: 'N·L', class: 'moderate' },
        gpuKernel: false, batchable: false,
        db: 'db-validated', adapts: false, specRef: '\\secref{subparamgibbs}',
        modes: ['free-branch-lengths', 'dated-time-tree'],
        chainTypes: ['multi-family'], compat: [],
        whenToEnable: 'multi-family fits with shared GTR frequencies across the corpus',
        fixes: 'resamples the shared-across-families GTR equilibrium frequencies', defaultOn: true, defaultWeight: 1,
    };
    private readonly aPi: Real;
    private readonly K: number;
    private readonly S: number;
    constructor(private readonly base: TKF92Params, opts: GtrPooledFreqOpts = {}) {
        this.aPi = opts.aPi ?? 1;
        this.K = Math.max(2, Math.round(opts.freqBlockSize ?? 4));
        this.S = Math.max(2, opts.freqConc ?? 80);
        this.weight = opts.weight ?? 1;
    }
    async proposeCollection(
        families: { history: History; extra: Map<string, StateSlot> }[],
        globalExtra: Map<string, StateSlot>,
        rng: ForkedRng,
    ): Promise<{ proposed: Map<string, StateSlot>; logHR: Real } | null> {
        const frSlot = globalExtra.get('gtr.frequencies');
        if (!frSlot) return null; // frequencies not shared globally ⇒ nothing to do
        const piCur = (frSlot.value as Real[]).slice();
        const A = piCur.length;
        const histories = families.map((f) => f.history);
        // Current pooled stats under the shared GTR (folded from globalExtra).
        const subCur = tkf92ParamsFromState(globalExtra, this.base).sub as never as { getMatrix(): { get(ij: [number, number]): number } };
        const stCur = await pooledHolmesRubinStats(histories, subCur);
        const B = pickBlock(A, Math.min(this.K, A), rng);
        const Mcur = subCur.getMatrix();
        const alphaFwd = uniformizationAlpha(A, this.aPi, stCur, (i, j) => Mcur.get([i, j]), piCur);
        const { piNew, qCur, qNew } = proposeFreqSubSimplex(piCur, B, this.S, alphaFwd, rng);
        const proposed = new Map(globalExtra);
        proposed.set('gtr.frequencies', { kind: 'RealArray', value: piNew } as StateSlot);
        // Reverse pooled stats under the proposed shared GTR.
        const subNew = tkf92ParamsFromState(proposed, this.base).sub as never as { getMatrix(): { get(ij: [number, number]): number } };
        const stNew = await pooledHolmesRubinStats(histories, subNew);
        const Mnew = subNew.getMatrix();
        const alphaRev = uniformizationAlpha(A, this.aPi, stNew, (i, j) => Mnew.get([i, j]), piNew);
        const logHR = freqSubSimplexLogQ(qCur, B, this.S, alphaRev) - freqSubSimplexLogQ(qNew, B, this.S, alphaFwd);
        return { proposed, logHR: Number.isFinite(logHR) ? logHR : -Infinity };
    }
}

/** Factory wrapper preserving the original call sites (bit-identical to the prior closure form). */
export function gtrPooledFreqCollectionOperator(base: TKF92Params, opts: GtrPooledFreqOpts = {}): CollectionOperator {
    return new GtrPooledFreqCollectionOperator(base, opts);
}
