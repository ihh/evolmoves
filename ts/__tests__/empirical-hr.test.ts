/**
 * Tier 2.5(b) — empirical per-move Hastings-ratio consistency.
 *
 * For a stochastic move kernel, the empirical proposal frequency of
 * each output should match the kernel's reported `logProb` for that
 * draw to within Monte Carlo error.  Catches subtle proposal-density
 * bugs that the per-call analytical pin (`statistical.test.ts`) can't,
 * because the analytical pin only verifies the math is internally
 * consistent with one specific code path — both sides could be wrong
 * in the same direction.
 *
 * Target: `AlignNodes`.  It is the simplest genuinely-stochastic move
 * exposed in the API: Forward + traceback on the joint pair HMM,
 * returning `(statePath, history, logProb)`.  Each call samples a
 * statePath; `logProb` is the proposal density of THAT specific path
 * (not a marginal over canonical alignments).  So we can bin by
 * statePath, expect identical `logProb` across calls in a bin, and
 * compare empirical bin frequency to `exp(logProb)`.
 *
 * Why this matters as a kernel-wide test: `AlignNodes` is the building
 * block that `AlignSubtree`, `SplitAndAlign`, and `PruneGraftAlign`
 * all stand on.  If `AlignNodes` samples in a way consistent with its
 * own reported `logProb`, the entire move-kernel stack inherits that
 * guarantee.
 *
 * Path diversity: we deliberately pick a problem where many paths
 * have non-trivial probability — short asymmetric DNA leaves with no
 * guaranteed-match column, longish branch, moderate indel rates,
 * `r != 0.5`.  This avoids the "one match-only path absorbs all mass"
 * degenerate case.
 */
import { History, parseTreeAndMSA, DeleteBranch } from '../history';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { AlignNodes } from '../mcmc';
import { TKF92Params, TKF92IndelParams } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { mersenneTwisterRNG } from '../rng';

const dnaAlphabet: Alphabet = ['A', 'C', 'G', 'T'];

function dnaParams(opts: Partial<TKF92IndelParams> = {}): TKF92Params {
    const mapping = createDummyAlphabetMapping(dnaAlphabet);
    const matrix = new DenseRateMatrix(mapping);
    for (let i = 0; i < 4; i++) {
        for (let j = 0; j < 4; j++) {
            if (i !== j) matrix.setRate(i, j, 0.15);
        }
    }
    matrix.setNegativeDiagonal();
    return {
        sub: matrix,
        indel: {
            lambda: opts.lambda ?? 0.15,
            mu:     opts.mu     ?? 0.18,
            r:      opts.r      ?? 0.4,
        },
    };
}

interface EmpiricalCase {
    name: string;
    seq_a: string;
    seq_b: string;
    branch_a: number;
    branch_b: number;
    indel: Partial<TKF92IndelParams>;
    seed: number;
}

const CASES: EmpiricalCase[] = [
    {
        // Asymmetric indel rates with non-overlapping leaves.  Match-only
        // path takes ~94% mass; remaining ~6% spread over ~10 indel
        // permutations including longer "insert + delete" paths.
        name: 'asymmetric AC/GT, lambda=0.15 mu=0.18 r=0.4',
        seq_a: 'AC', seq_b: 'GT',
        branch_a: 0.8, branch_b: 0.6,
        indel: { lambda: 0.15, mu: 0.18, r: 0.4 },
        seed: 424242,
    },
    {
        // Higher-r companion (longer fragments make I-runs and D-runs
        // more probable), shorter branches.  Different cell topology
        // for the empirical histogram, exercising distinct transition
        // weights from the first case.
        name: 'high-r AGT/CT, lambda=0.10 mu=0.13 r=0.7',
        seq_a: 'AGT', seq_b: 'CT',
        branch_a: 0.4, branch_b: 0.5,
        indel: { lambda: 0.10, mu: 0.13, r: 0.7 },
        seed: 19191,
    },
];

describe('AlignNodes empirical proposal density', () => {
    test.each(CASES)('per-path empirical freq matches logProb to MC error: $name', (c: EmpiricalCase) => {
        const params = dnaParams(c.indel);
        // Build a left-aligned MSA: each leaf row pads its sequence with
        // trailing gaps to the max length; the root row is all `*`.  This
        // is just the *initial* alignment that constructs `history`; the
        // empirical test repeatedly resamples a new path via AlignNodes
        // from the same root- and leaf-sequence inputs, so the precise
        // initial alignment doesn't affect the test's distribution.
        const L = Math.max(c.seq_a.length, c.seq_b.length);
        const padA = c.seq_a + '-'.repeat(L - c.seq_a.length);
        const padB = c.seq_b + '-'.repeat(L - c.seq_b.length);
        const history = parseTreeAndMSA(
            `(a:${c.branch_a},b:${c.branch_b})r;`,
            new Map([
                ['a', padA],
                ['b', padB],
                ['r', '*'.repeat(L)],
            ]),
            dnaAlphabet,
        ).history;
        const r = history.nodeName.nameToNode.get('r')!;
        const a = history.nodeName.nameToNode.get('a')!;
        const [hist_r, hist_a, l_ra, a_ra] = DeleteBranch(r, a, history);

        const N = 20000;
        const rng = mersenneTwisterRNG(c.seed);
        const VERBOSE = process.env.EMPIRICAL_HR_VERBOSE === '1';

        // Bin samples by canonical state-path string; record the reported
        // logProb (must be identical across all draws of the same path).
        const counts = new Map<string, number>();
        const logProbs = new Map<string, number>();
        for (let i = 0; i < N; i++) {
            const [phi, , logProb] = AlignNodes(
                rng, r, a, hist_r, hist_a, l_ra, a_ra, Infinity, null, params,
            );
            const key = phi.join(',');
            counts.set(key, (counts.get(key) ?? 0) + 1);
            const prev = logProbs.get(key);
            if (prev === undefined) {
                logProbs.set(key, logProb);
            } else {
                // Sanity: same path -> same reported logProb.  If this
                // ever fires, AlignNodes is reporting a path-dependent
                // log-prob inconsistently across draws of the same path.
                expect(logProb).toBeCloseTo(prev, 10);
            }
        }

        // Sanity: enough path diversity for the test to be meaningful.
        // If only one or two cells are populated the comparison is
        // degenerate.  Five is a soft floor; for these params we
        // typically see ~6-12 distinct paths.
        expect(counts.size).toBeGreaterThanOrEqual(5);

        // Sanity: probabilities sum to ~1.  We've enumerated by sampling,
        // so this only catches cells we never visited; cells with
        // expected p << 1/N are fine to miss.  But the visited cells
        // should account for >= 99% of mass.
        const totalReportedMass = Array.from(logProbs.values())
            .reduce((s, lp) => s + Math.exp(lp), 0);
        expect(totalReportedMass).toBeGreaterThan(0.99);
        expect(totalReportedMass).toBeLessThan(1.0001);

        // Per-cell Bonferroni-corrected Z-test.  For each cell with at
        // least a few expected counts, the binomial test statistic
        //   Z_i = (K_i - N p_i) / sqrt(N p_i (1 - p_i))
        // should be in (-z*, z*) where z* corresponds to α/numCells.
        // α = 0.01, numCells <= ~20: z* ~ 3.5.  We use 4.5 as a safe
        // ceiling that accommodates rare excursions; the test fails
        // hard if a cell drifts >4.5σ from its predicted frequency.
        const Z_THRESHOLD = 4.5;
        let testedCells = 0;
        for (const [key, K] of counts) {
            const p = Math.exp(logProbs.get(key)!);
            const expected = N * p;
            // Skip cells with expected count < 5 — Z-approximation
            // breaks down in that regime; one-cell-low won't flag a
            // bug in the move kernel anyway.
            if (expected < 5) continue;
            const sd = Math.sqrt(N * p * (1 - p));
            const Z = (K - expected) / sd;
            if (Math.abs(Z) >= Z_THRESHOLD) {
                throw new Error(
                    `cell ${JSON.stringify(key)}: |Z|=${Math.abs(Z).toFixed(2)} ` +
                    `(K=${K}, expected=${expected.toFixed(1)}, ` +
                    `p=${p.toFixed(5)}, sd=${sd.toFixed(2)}, threshold=${Z_THRESHOLD})`
                );
            }
            testedCells++;
        }
        // At least 3 cells in the Z-testable regime — otherwise the
        // assertion isn't meaningful even if every individual one passes.
        expect(testedCells).toBeGreaterThanOrEqual(3);

        if (VERBOSE) {
            const rows = Array.from(counts.entries()).map(([k, K]) => {
                const p = Math.exp(logProbs.get(k)!);
                const expected = N * p;
                const sd = Math.sqrt(N * p * (1 - p));
                const Z = (K - expected) / sd;
                return { path: k, K, p, expected, Z };
            }).sort((x, y) => y.K - x.K);
            console.log(`N=${N}, cells=${counts.size}, tested=${testedCells}, totalP=${totalReportedMass}`);
            for (const r of rows) {
                console.log(
                    `  K=${String(r.K).padStart(5)} p=${r.p.toFixed(5)} ` +
                    `Np=${r.expected.toFixed(1).padStart(7)} Z=${r.Z.toFixed(2).padStart(6)} ` +
                    `path=${r.path}`,
                );
            }
        }
    });
});
