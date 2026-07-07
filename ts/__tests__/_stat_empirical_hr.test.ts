/**
 * Tier 2.5(b) — analytical per-move proposal-density check for `AlignNodes`.
 *
 * For a 2-leaf joint pair HMM (TKF92 SMIDE) at branch length `t`, every
 * total-order alignment between the leaves corresponds to exactly one
 * SMIDE state path.  So we can:
 *
 *   1.  ENUMERATE every alignment (the boss-phylo `per_alignment` list
 *       on each marginal fixture is exhaustive — it lists every
 *       column-token sequence consistent with the leaves; we just need
 *       its set of alignments, not its boss-derived log_p values,
 *       which use a different root distribution and don't directly
 *       apply to the SMIDE joint).
 *   2.  For each alignment, convert to a SMIDE state path and compute
 *       the analytical proposal density
 *           Q_analytical(path | leaves) = exp(
 *               logPathProb(jointHMM, path, seqA_pswm, seqB_pswm)
 *               - SmideForwardMatrix.getLogForward())
 *       This uses `logPathProb` (transition × emission weights, in
 *       absolute form) and `SmideForwardMatrix.getLogForward` (marginal
 *       Z) — a code path completely independent of `AlignNodes` and
 *       `logAlignNodesProb`, both of which use the odds-ratio
 *       formulation.  Catches bugs that would be invisible to
 *       AlignNodes-vs-logAlignNodesProb internal-consistency checks.
 *
 *   3.  Verify Σ Q_analytical ≈ 1 (the proposal density is a proper
 *       probability distribution over SMIDE state paths).
 *
 *   4.  Sample N times via `AlignNodes`, bin by canonical state path,
 *       check empirical frequency ≈ Q_analytical per cell (Bonferroni
 *       Z-test, E[count]>=5 filter).
 *
 *   5.  For each unique path AlignNodes samples, verify its reported
 *       `logProb` ≈ log Q_analytical (the per-call analytical pin
 *       previously in `statistical.test.ts` covers this against
 *       `logAlignNodesProb`, which uses the same odds-ratio form;
 *       this re-asserts it against the absolute-form `logPathProb`).
 *
 * Slow-tight mode: `EMPIRICAL_HR_N_SAMPLES=200000` re-runs at higher N
 * to shrink MC noise.  The analytical sum-to-1 and per-call logProb
 * checks are unaffected by N.
 */
import * as fs from 'fs';
import * as path from 'path';
import { parseTreeAndMSA, DeleteBranch } from '../history';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { AlignNodes } from '../mcmc';
import { TKF92Params, TKF92JointPairHMM } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { mersenneTwisterRNG, forkRng } from '../rng';
import { PairwiseAlignment } from '../pairalign';
import {
    SmideStatePath, SmideStateIndex, SmideForwardMatrix,
} from '../smide';
import { FullEnvelope } from '../envelope';
import { logPathProb } from '../hmm';
import { logHistoryRootPSWM } from '../felsenstein';

const FIXTURE_ROOT = path.join(
    __dirname, '..', '..', 'experiments', 'oracle', 'fixtures',
);

const ALPHABETS: Record<string, Alphabet> = {
    binary: ['0', '1'],
    dna:    ['A', 'C', 'G', 'T'],
};

interface MarginalCase {
    name: string;
    newick: string;
    params: Record<string, number>;
    leaf_alphabet: 'binary' | 'dna';
    seq_A: string;
    seq_B: string;
    log_z: number;
    log_z_exact: number;
    per_alignment: Array<{ alignment: string[]; log_p: number }>;
}

function paramsFor(
    alphabetName: 'binary' | 'dna',
    lambda: number, mu: number, r: number,
): TKF92Params {
    const alph = ALPHABETS[alphabetName];
    const k = alph.length;
    const mapping = createDummyAlphabetMapping(alph);
    const eqm = new Array(k).fill(1 / k);
    const Q = new DenseRateMatrix(mapping, eqm);
    const off = 1 / k;
    for (let i = 0; i < k; i++) {
        for (let j = 0; j < k; j++) {
            if (i !== j) Q.setRate(i, j, off);
        }
    }
    Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda, mu, r } };
}

/**
 * Convert a column-token alignment (boss legacy format `<a>:<b>`) into
 * the canonical SMIDE state path for that alignment, in the same
 * orientation used by `AlignNodes` (m as ancestor / X-axis, x as
 * descendant / Y-axis):
 *   `a:b` (both)   -> M
 *   `a:`  (A only) -> D   (X emits, Y doesn't)
 *   `:b`  (B only) -> I   (Y emits, X doesn't)
 * Plus implicit S at start and E at end.
 */
function alignmentToSmidePath(tokens: string[]): SmideStatePath {
    const path: SmideStatePath = [SmideStateIndex.SmideStateS];
    for (const tok of tokens) {
        const ci = tok.indexOf(':');
        const a = tok.substring(0, ci);
        const b = tok.substring(ci + 1);
        if (a !== '' && b !== '') path.push(SmideStateIndex.SmideStateM);
        else if (a !== '') path.push(SmideStateIndex.SmideStateD);
        else path.push(SmideStateIndex.SmideStateI);
    }
    path.push(SmideStateIndex.SmideStateE);
    return path;
}

describe('AlignNodes proposal density vs analytical (SMIDE-joint, two TS code paths)', () => {
    const fixtures = [
        // 2-leaf binary length-2 (13 alignments).  Identical and
        // divergent leaves cover the peaked + spread posterior cases.
        'marginal_binary_lam010_mu012_r050_tA030_tB040_01v01.json',
        'marginal_binary_lam010_mu012_r050_tA030_tB040_01v10.json',
        // 2-leaf binary length-4 (321 alignments).  Stresses the
        // analytical machinery on a wider posterior; ~25 cells pass
        // the E[count]>=5 filter at the default N=20000.
        'marginal_binary_lam008_mu013_r037_tA025_tB055_0011v1010.json',
        'marginal_binary_lam010_mu012_r050_tA030_tB040_0011v1100.json',
        // 2-leaf DNA length-4 (321 alignments).  Same width as the
        // binary length-4 cases but with σ=4 emission alphabet, so
        // the per-cell match probabilities are smaller and the test
        // runs over a different region of parameter space.
        'marginal_dna_lam005_mu006_r050_tA020_tB030_ACGTvTGCA.json',
        'marginal_dna_lam008_mu013_r037_tA025_tB055_ACGTvGTAC.json',
    ];

    test.each(fixtures)('analytical vs empirical for %s', async (fixtureName: string) => {
        const c = JSON.parse(fs.readFileSync(
            path.join(FIXTURE_ROOT, 'cases', fixtureName), 'utf8',
        )) as MarginalCase;

        // ---- Build evolmoves history matching the fixture. ----
        const m = c.newick.match(/^\(A:([0-9.eE+-]+),B:([0-9.eE+-]+)\);$/);
        if (!m) throw new Error(`unexpected newick: ${c.newick}`);
        const tA = parseFloat(m[1]);
        const tB = parseFloat(m[2]);
        const lambda = c.params['insRate'];
        const mu = c.params['delRate'];
        const r = c.params['r'];
        const alphabetName = c.leaf_alphabet;
        const params = paramsFor(alphabetName, lambda, mu, r);
        const alphabet = ALPHABETS[alphabetName];

        const L = Math.max(c.seq_A.length, c.seq_B.length);
        const padA = c.seq_A + '-'.repeat(L - c.seq_A.length);
        const padB = c.seq_B + '-'.repeat(L - c.seq_B.length);
        const history = parseTreeAndMSA(
            `(a:${tA},b:${tB})r;`,
            new Map([
                ['a', padA],
                ['b', padB],
                ['r', '*'.repeat(L)],
            ]),
            alphabet,
        ).history;
        const r_node = history.nodeName.nameToNode.get('r')!;
        const a_node = history.nodeName.nameToNode.get('a')!;
        const b_node = history.nodeName.nameToNode.get('b')!;
        const [hist_r1, hist_a, l_ra,] = DeleteBranch(r_node, a_node, history);
        const [, hist_b, l_rb,] = DeleteBranch(r_node, b_node, hist_r1);
        const lmx = l_ra + l_rb;
        const emptyGuide = new PairwiseAlignment(
            [], c.seq_A.length, c.seq_B.length);

        // ---- Build SMIDE-joint Forward independently (the analytical
        //      reference for AlignNodes' proposal density). ----
        const seqA_pswm = logHistoryRootPSWM(hist_a, a_node, params.sub);
        const seqB_pswm = logHistoryRootPSWM(hist_b, b_node, params.sub);
        const jointHMM = new TKF92JointPairHMM(params, lmx);
        const env = FullEnvelope(seqA_pswm.length, seqB_pswm.length, 5);
        const fwd = new SmideForwardMatrix(jointHMM, seqA_pswm, seqB_pswm, env);
        const logZ_smide = fwd.getLogForward();
        expect(Number.isFinite(logZ_smide)).toBe(true);

        // ---- Enumerate analytical Q for every alignment in fixture. ----
        const analytical = new Map<string, number>();      // path-key -> Q
        const analyticalLog = new Map<string, number>();   // path-key -> log Q
        for (const entry of c.per_alignment) {
            const phi = alignmentToSmidePath(entry.alignment);
            const key = phi.join(',');
            const lpAbs = logPathProb(jointHMM, phi, seqA_pswm, seqB_pswm);
            const logQ = lpAbs - logZ_smide;
            analytical.set(key, Math.exp(logQ));
            analyticalLog.set(key, logQ);
        }

        // ---- (3) Sum-to-1 sanity: Q is a proper probability distribution.
        const refSum = Array.from(analytical.values())
            .reduce((s, p) => s + p, 0);
        expect(refSum).toBeCloseTo(1, 12);

        // ---- (4) Empirical sampling check. ----
        const N = parseInt(
            process.env.EMPIRICAL_HR_N_SAMPLES ?? '20000', 10);
        const rng = mersenneTwisterRNG(
            424242 + fixtureName.split('').reduce(
                (s, ch) => (s * 31 + ch.charCodeAt(0)) | 0, 1));
        const counts = new Map<string, number>();
        const reportedLog = new Map<string, number>();
        for (let i = 0; i < N; i++) {
            const [phi, , logProb] = await AlignNodes(
                forkRng(rng), a_node, b_node, hist_a, hist_b, lmx,
                emptyGuide, Infinity, null, params,
            );
            const key = phi.join(',');
            counts.set(key, (counts.get(key) ?? 0) + 1);
            if (!reportedLog.has(key)) {
                reportedLog.set(key, logProb);
                // ---- (5) Per-path analytical pin: AlignNodes' reported
                //      logProb (odds-ratio path) == analytical logQ
                //      (absolute-form path).
                const expectedLogQ = analyticalLog.get(key);
                if (expectedLogQ === undefined) {
                    throw new Error(
                        `AlignNodes returned a path not in fixture's ` +
                        `enumeration: ${key}`);
                }
                // Floor: floating-point summation-order rounding only.
                // Both are exact-LSE in TS (different formulations of
                // the same scalar quantity).  10 decimals (5e-11) holds.
                expect(logProb).toBeCloseTo(expectedLogQ, 10);
            }
        }

        // ---- Per-cell Bonferroni-corrected Z-test, with E[count] >= 5
        //      rare-event filter.
        const numCellsTotal = analytical.size;
        let testedCells = 0;
        let maxZ = 0;
        for (const [key, p] of analytical) {
            const expected = N * p;
            if (expected < 5) continue;
            const K = counts.get(key) ?? 0;
            const sd = Math.sqrt(N * p * (1 - p));
            const Z = Math.abs((K - expected) / sd);
            if (Z > maxZ) maxZ = Z;
            testedCells++;
        }
        const Z_THRESHOLD = testedCells > 0
            ? Math.sqrt(2) * inverseErfApprox(1 - 0.01 / testedCells)
            : 4;

        // Expected-TV under exact iid sampling, ×3 for ~3σ envelope.
        // Same derivation as oracle-stationarity.test.ts.
        let expectedTv = 0;
        for (const p of analytical.values()) {
            if (p > 0 && p < 1) {
                expectedTv += Math.sqrt(2 / Math.PI) *
                              Math.sqrt(p * (1 - p) / N);
            }
        }
        expectedTv *= 0.5;
        let l1 = 0;
        for (const [key, p] of analytical) {
            const phat = (counts.get(key) ?? 0) / N;
            l1 += Math.abs(phat - p);
        }
        const tv = l1 / 2;

        if (process.env.EMPIRICAL_HR_VERBOSE === '1') {
            console.log(
                `${fixtureName}: ` +
                `cells_total=${numCellsTotal}, tested=${testedCells}, ` +
                `maxZ=${maxZ.toFixed(2)} / cutoff ${Z_THRESHOLD.toFixed(2)}, ` +
                `tv=${tv.toFixed(4)} / threshold ${(3 * expectedTv).toFixed(4)}`,
            );
        }

        expect(testedCells).toBeGreaterThanOrEqual(3);
        expect(maxZ).toBeLessThan(Z_THRESHOLD);
        expect(tv).toBeLessThan(3 * expectedTv);
    });
});

/** Approximate inverse erf (Winitzki 2008). */
function inverseErfApprox(x: number): number {
    const a = 0.147;
    const ln = Math.log(1 - x * x);
    const t1 = 2 / (Math.PI * a) + ln / 2;
    const t2 = ln / a;
    return Math.sign(x) * Math.sqrt(Math.sqrt(t1 * t1 - t2) - t1);
}
