/**
 * F2.6 partitioned relative rates (`\secref{partitionrate}`) — detailed-balance /
 * correct-posterior gate.
 *
 * The correctness risk lives in the MOVE: the `partition.rateSlide` Dirichlet random-walk
 * proposal's Hastings ratio and the M-H accept accounting.  The LIKELIHOOD is validated
 * separately (`partition-rate.test.ts` pins the K=1 / all-rates-1 reduction bit-exactly vs
 * `computeLogSub`).  So this gate isolates the move: with K=2 the sampled rate mass `q` is a
 * point on the 1-simplex (a single free coordinate `q_0 ∈ (0,1)`), so the marginal posterior
 * is 1-D and can be precomputed ONCE on a fine grid; the ACTUAL plugin operator is then driven
 * with the runner's exact accept rule against a linear interpolant of that grid (the
 * `_stat_goldman_yang_omega_db` methodology).  A correct move must reproduce the grid's mean,
 * median, spread and quartiles within Monte-Carlo tolerance.  The indel factor is
 * rate-independent, so it cancels from every acceptance ratio and is omitted.
 *
 * SMOKE-tunable via PARTITION_DB_ITERS (default 20000; the parent runs it full).
 */
import {
    parsePartition, categoryProportions, partitionedLogSub, partitionRateSlideOperator,
    PARTITION_RATE_SLOT,
} from '../substmodels/partition-rate';
import { parseTreeAndMSA } from '../history';
import { TKF92Params, buildGtrRateMatrix } from '../tkf';
import { DenseRateMatrix, denseRateMatrixFromJSON } from '../submat';
import { chainStateFromHistory, ChainState } from '../priors';
import { logDirichletDensity } from '../substmodels/gtr';
import { mersenneTwisterRNG } from '../rng';

const DNA = ['a', 'c', 'g', 't'];
const DELTA = 1;                        // symmetric Dirichlet(1) on q
const KAPPA = 300;                      // Dirichlet-RW proposal concentration

function hkyParams(): TKF92Params {
    const rep = denseRateMatrixFromJSON({
        alphabet: 'acgt',
        rootprob: { a: 0.3, c: 0.2, g: 0.2, t: 0.3 },
        subrate: { a: { c: 1, g: 1, t: 1 }, c: { a: 1, g: 1, t: 1 }, g: { a: 1, c: 1, t: 1 }, t: { a: 1, c: 1, g: 1 } },
    });
    // A mildly non-uniform GTR so the two partitions carry real signal.
    const pi = [0.3, 0.2, 0.2, 0.3];
    const exch = [1, 3, 1, 1, 3, 1];    // ts/tv-ish
    const sub: DenseRateMatrix = buildGtrRateMatrix(exch, pi, rep, true);
    return { sub, indel: { lambda: 0.02, mu: 0.025, r: 0.5 } };
}

// A DNA fixture whose two halves evolved at DIFFERENT rates: columns 1-4 conserved
// (few changes ⇒ slow), columns 5-8 divergent (many changes ⇒ fast).  Internal '*'
// placeholders let the pruning propagate.
function partitionedHistory() {
    const rows = new Map<string, string>([
        ['A', 'acgtacgt'],
        ['B', 'acgttgac'],   // cols 5-8 differ a lot from A
        ['C', 'acgtgtca'],
        ['D', 'acgtcagt'],
        ['P', '********'],
        ['Q', '********'],
        ['R', '********'],
    ]);
    return parseTreeAndMSA('(((A:0.3,B:0.35)P:0.2,C:0.4)Q:0.15,D:0.5)R;', rows, DNA).history;
}

const LABELS = parsePartition('1-4:slow,5-8:fast', 8).labels;   // [0,0,0,0,1,1,1,1]
const P = categoryProportions(LABELS, 2);                        // [0.5, 0.5]

/** Unnormalised log posterior over q_0 (q_1 = 1 − q_0), indel cancels. */
function logPost(history: ReturnType<typeof partitionedHistory>, base: TKF92Params, q0: number): number {
    const q = [q0, 1 - q0];
    const rates = q.map((qk, k) => qk / P[k]);
    return partitionedLogSub(history, base.sub, LABELS, rates) + logDirichletDensity(q, [DELTA, DELTA]);
}

// Full simplex support; evaluate boundary densities at their limiting interior
// points because logDirichletDensity is defined only on the open simplex.
const GRID_N = 4000;
function precomputeGrid(history: ReturnType<typeof partitionedHistory>, base: TKF92Params, n = GRID_N) {
    const x = Array.from({ length: n + 1 }, (_, i) => i / n);
    const logp = x.map(q => logPost(history, base, Math.max(1e-10, Math.min(1 - 1e-10, q))));
    const peak = Math.max(...logp);
    return { x, density: logp.map(lp => Math.exp(lp - peak)) };
}
type Grid = ReturnType<typeof precomputeGrid>;

/** Piecewise-linear DENSITY: the same interpolant is integrated and sampled. */
function makeInterp(grid: Grid) {
    const n = grid.x.length - 1;
    return (q0: number): number => {
        if (q0 <= 0 || q0 >= 1) return -Infinity;
        const t = q0 * n, k = Math.min(n - 1, Math.floor(t)), f = t - k;
        return Math.log(grid.density[k] * (1 - f) + grid.density[k + 1] * f);
    };
}

function gridSummary(grid: Grid) {
    let norm = 0, first = 0, second = 0;
    const mass: number[] = [];
    for (let i = 0; i < grid.x.length - 1; i++) {
        const a = grid.x[i], w = grid.x[i + 1] - a;
        const f = grid.density[i], g = grid.density[i + 1];
        const z = w * (f + g) / 2;  // exact trapezoid for this density
        mass.push(z); norm += z;
        first += a * z + w * w * (f / 6 + g / 3);
        second += a * a * z + 2 * a * w * w * (f / 6 + g / 3) + w ** 3 * (f / 12 + g / 4);
    }
    const mean = first / norm, std = Math.sqrt(second / norm - mean * mean);
    const quant = (p: number) => {
        let cumulative = 0;
        for (let i = 0; i < mass.length; i++) {
            if (cumulative + mass[i] >= p * norm) {
                const w = grid.x[i + 1] - grid.x[i], f = grid.density[i], g = grid.density[i + 1];
                let lo = 0, hi = 1;
                for (let k = 0; k < 45; k++) {
                    const t = (lo + hi) / 2;
                    if (cumulative + w * (f * t + (g - f) * t * t / 2) < p * norm) lo = t;
                    else hi = t;
                }
                return grid.x[i] + w * (lo + hi) / 2;
            }
            cumulative += mass[i];
        }
        return 1;
    };
    return { mean, std, q25: quant(.25), q50: quant(.5), q75: quant(.75) };
}

/** Drive the ACTUAL plugin rateSlide operator with the runner's exact accept rule. */
function sampleQ0(interp: (q0: number) => number, iters: number, burnIn: number) {
    const op = partitionRateSlideOperator(P, KAPPA, 1);
    const rng = mersenneTwisterRNG(20260710);
    // Seed at q = p = [0.5, 0.5] (all rates 1).
    let state: ChainState = { history: null as any, extra: new Map([[PARTITION_RATE_SLOT, { kind: 'RealArray', value: [0.5, 0.5] }]]) } as ChainState;
    let curLP = interp(0.5);
    const samples: number[] = [];
    for (let it = 0; it < iters; it++) {
        const { proposed, logHR } = op.propose(state, rng);
        const q0New = (proposed.extra.get(PARTITION_RATE_SLOT)!.value as number[])[0];
        const propLP = interp(q0New);
        if (Math.log(rng()) < logHR + (propLP - curLP)) { state = proposed; curLP = propLP; }
        if (it >= burnIn) samples.push((state.extra.get(PARTITION_RATE_SLOT)!.value as number[])[0]);
    }
    samples.sort((a, b) => a - b);
    const mean = samples.reduce((s, x) => s + x, 0) / samples.length;
    const m2 = samples.reduce((s, x) => s + x * x, 0) / samples.length;
    const std = Math.sqrt(m2 - mean * mean);
    const quant = (t: number) => samples[Math.min(samples.length - 1, Math.floor(t * samples.length))];
    return { mean, std, q25: quant(0.25), q50: quant(0.5), q75: quant(0.75), n: samples.length };
}

describe('partition relative-rate sampler — posterior correctness (grid vs MCMC)', () => {
    jest.setTimeout(600_000);

    test('partition.rateSlide reproduces the fine-grid rate-mass posterior', () => {
        const base = hkyParams();
        const h = partitionedHistory();
        const grid = precomputeGrid(h, base);
        const ref = gridSummary(grid);
        const coarse = gridSummary(precomputeGrid(h, base, GRID_N / 2));
        for (const key of ['mean', 'std', 'q25', 'q50', 'q75'] as const) {
            expect(Math.abs(ref[key] - coarse[key])).toBeLessThan(1e-5);
        }
        const interp = makeInterp(grid);
        const iters = parseInt(process.env.PARTITION_DB_ITERS ?? '20000', 10);
        const mc = sampleQ0(interp, iters, Math.floor(iters * 0.1));

        // Conserved slow-category columns put the mode at the boundary. Keep that
        // mass in the target; do not require an unsupported interior mode/mean.
        expect(ref.std).toBeGreaterThan(0.02);
        expect(ref.mean).toBeGreaterThan(0);
        expect(ref.mean).toBeLessThan(0.5);
        expect(ref.q25).toBeLessThan(0.02);  // substantial formerly-excluded boundary mass
        expect(mc.n).toBeGreaterThan(1000);

        // The move's marginal must match the reference within Monte-Carlo tolerance.
        expect(Math.abs(mc.mean - ref.mean)).toBeLessThan(0.12 * ref.std + 0.01);
        expect(Math.abs(mc.q50 - ref.q50)).toBeLessThan(0.15 * ref.std + 0.01);
        expect(Math.abs(mc.q25 - ref.q25)).toBeLessThan(0.18 * ref.std + 0.01);
        expect(Math.abs(mc.q75 - ref.q75)).toBeLessThan(0.18 * ref.std + 0.01);
        expect(Math.abs(mc.std - ref.std)).toBeLessThan(0.18 * ref.std + 0.01);
    });
});
