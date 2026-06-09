/**
 * Tests for the multi-leaf constrained Forward DP
 * (`experiments/oracle/boss-dp.ts:constrainedForwardMultiLeaf`).
 *
 * For each 3-leaf binary fixture under
 * `experiments/oracle/fixtures/cases/marginal_3leaf_*.json`, group
 * the per-alignment list by their multi-leaf partial-order key
 * (multi-leaf-subset matches with per-leaf positions; single-leaf
 * inserts and silent columns are dropped).  The constrained DP run
 * with the same match list should give the same numerical answer as
 * the brute-force bucketed sum.
 *
 * The fixtures use deliberately asymmetric branch lengths and
 * non-uniform r to expose any per-axis bugs that uniform/symmetric
 * params would mask.
 */
import * as fs from 'fs';
import * as path from 'path';
import {
    parseBossMachine,
    constrainedForward,
    constrainedForwardMultiLeaf,
    parseColumnToken,
    tokensToMultiLeafPartialOrder,
    multiLeafMatchKey,
    TreeShape,
    MultiLeafMatch,
} from '../../experiments/oracle/boss-dp';

const FIXTURE_ROOT = path.join(
    __dirname, '..', '..', 'experiments', 'oracle', 'fixtures',
);

interface MultiLeafCase {
    name: string;
    newick: string;
    tree_shape: string;
    params: Record<string, number>;
    leaves: string[];
    leaf_alphabet: 'binary';
    seq_A: string;
    seq_B: string;
    seq_C: string;
    leaf_lengths: { A: number; B: number; C: number };
    log_z: number;
    log_z_exact?: number;
    per_alignment: Array<{ alignment: string[]; log_p: number }>;
}

// Tree shape ((A,B)P, C)R: pair(pair(leaf 0, leaf 1), leaf 2).
const ABC_TREE_SHAPE: TreeShape = {
    kind: 'pair',
    left: {
        kind: 'pair',
        left: { kind: 'leaf', leaf: 0 },
        right: { kind: 'leaf', leaf: 1 },
    },
    right: { kind: 'leaf', leaf: 2 },
};

function logSumExp(xs: number[]): number {
    const finite = xs.filter(x => Number.isFinite(x));
    if (finite.length === 0) return -Infinity;
    const m = Math.max(...finite);
    return m + Math.log(finite.reduce((s, x) => s + Math.exp(x - m), 0));
}

function parseMatchKey(key: string): MultiLeafMatch[] {
    if (key === '') return [];
    return key.split('|').map(seg => {
        const entries = seg.split(',').map(e => {
            const [d, p] = e.split('@').map(Number);
            return { d, p };
        });
        return {
            leaves: entries.map(x => x.d),
            positions: entries.map(x => x.p),
        };
    });
}

describe('multi-leaf constrained Forward DP', () => {
    // (1,1,1), (2,1,1), (2,2,1) above; (2,2,2) below.  Bumping every
    // axis to length 2 expands the alignment space from 101 to 409
    // total-orders, and the partial-order lattice from ~20 to ~70-90
    // cells (the constrained-DP test bins by partial order; the
    // (2,2,2) cells are what get checked against the codegen marginal
    // log Z and against the boss --loglike per-bucket sums).
    const fixtures = [
        'marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_0v1v0.json',
        'marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_01v0v1.json',
        'marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_01v10v1.json',
        'marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_01v01v01.json',
        'marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_01v10v01.json',
    ];

    test.each(fixtures)('matches partial-order bucketing for %s', (
        fixtureName: string,
    ) => {
        const c = JSON.parse(fs.readFileSync(
            path.join(FIXTURE_ROOT, 'cases', fixtureName), 'utf8',
        )) as MultiLeafCase;
        const machineJson = JSON.parse(fs.readFileSync(
            path.join(FIXTURE_ROOT, 'raw', 'tree_ABC_binary_jc.json'),
            'utf8',
        ));
        const machine = parseBossMachine(machineJson, c.params);
        const sequences = [c.seq_A, c.seq_B, c.seq_C];

        // Bucket by multi-leaf partial-order key.
        const buckets = new Map<string, number[]>();
        for (const entry of c.per_alignment) {
            const matches = tokensToMultiLeafPartialOrder(
                entry.alignment, ABC_TREE_SHAPE,
            );
            const key = multiLeafMatchKey(matches);
            if (!buckets.has(key)) buckets.set(key, []);
            buckets.get(key)!.push(entry.log_p);
        }

        // Verify constrained DP matches each bucket.
        for (const [key, logPs] of buckets) {
            const matches = parseMatchKey(key);
            const dpLogP = constrainedForwardMultiLeaf(
                machine, ABC_TREE_SHAPE, sequences, matches,
            );
            const bucketLogP = logSumExp(logPs);
            // Both sides exact-LSE now: TS constrained-multileaf DP
            // and the Python phylo-ref (per-alignment summed by
            // bucket).  Floor is pure floating-point ulp noise
            // (~7e-15 worst observed); precision 13 (5e-14) holds.
            expect(dpLogP).toBeCloseTo(bucketLogP, 13);
        }

        // Sanity: constrained DPs sum to the marginal log Z.  Use the
        // exact-LSE codegen oracle (`log_z_exact`) when available;
        // bypasses the lookup-table-LSE noise of `boss --loglike`.
        const allDpLogPs: number[] = [];
        for (const key of buckets.keys()) {
            const matches = parseMatchKey(key);
            allDpLogPs.push(constrainedForwardMultiLeaf(
                machine, ABC_TREE_SHAPE, sequences, matches,
            ));
        }
        const totalDpLogZ = logSumExp(allDpLogPs);
        if (c.log_z_exact !== undefined) {
            expect(totalDpLogZ).toBeCloseTo(c.log_z_exact, 7);
        } else {
            expect(totalDpLogZ).toBeCloseTo(c.log_z, 3);
        }
    });
});

describe('multi-leaf DP at N=2 reduces to the 2-leaf constrainedForward', () => {
    // The N-leaf code path's correctness is also exercised at N=2:
    // for a 2-leaf TreeShape and the same partial-order alignment,
    // constrainedForwardMultiLeaf should agree with the dedicated
    // 2-leaf constrainedForward to within sum-order rounding noise.
    const TWO_LEAF_AB_SHAPE: TreeShape = {
        kind: 'pair',
        left: { kind: 'leaf', leaf: 0 },
        right: { kind: 'leaf', leaf: 1 },
    };

    test('2-leaf binary 01v10 with one match at (0,0)', async () => {
        const c = JSON.parse(fs.readFileSync(
            path.join(
                FIXTURE_ROOT, 'cases',
                'marginal_binary_lam010_mu012_r050_tA030_tB040_01v10.json',
            ),
            'utf8',
        ));
        const machineJson = JSON.parse(fs.readFileSync(
            path.join(FIXTURE_ROOT, 'raw', 'tree_AB_binary_jc.json'),
            'utf8',
        ));
        const machine = parseBossMachine(machineJson, c.params);

        // No-match case (empty partial-order).
        {
            const dp2 = constrainedForward(
                machine, c.seq_A, c.seq_B, new Set<string>(),
            );
            const dpN = constrainedForwardMultiLeaf(
                machine, TWO_LEAF_AB_SHAPE, [c.seq_A, c.seq_B], [],
            );
            expect(dpN).toBeCloseTo(dp2, 7);
        }
        // Single match at (0, 0).
        {
            const matchSet = new Set<string>(['0,0']);
            const dp2 = constrainedForward(
                machine, c.seq_A, c.seq_B, matchSet,
            );
            const dpN = constrainedForwardMultiLeaf(
                machine, TWO_LEAF_AB_SHAPE,
                [c.seq_A, c.seq_B],
                [{ leaves: [0, 1], positions: [0, 0] }],
            );
            expect(dpN).toBeCloseTo(dp2, 7);
        }
        // Two matches at (0, 0) and (1, 1).
        {
            const matchSet = new Set<string>(['0,0', '1,1']);
            const dp2 = constrainedForward(
                machine, c.seq_A, c.seq_B, matchSet,
            );
            const dpN = constrainedForwardMultiLeaf(
                machine, TWO_LEAF_AB_SHAPE,
                [c.seq_A, c.seq_B],
                [
                    { leaves: [0, 1], positions: [0, 0] },
                    { leaves: [0, 1], positions: [1, 1] },
                ],
            );
            expect(dpN).toBeCloseTo(dp2, 7);
        }
    });
});

describe('multi-leaf token parser', () => {
    test('parses 3-leaf tokens for the ((A,B), C) tree shape', async () => {
        const cases: Array<[string, Record<number, string>]> = [
            ['{0:1}:0', { 0: '0', 1: '1', 2: '0' }],
            ['{0:}:',   { 0: '0' }],
            ['{:1}:',   { 1: '1' }],
            ['{0:1}:',  { 0: '0', 1: '1' }],
            ['{0:}:0',  { 0: '0', 2: '0' }],
            ['{:1}:0',  { 1: '1', 2: '0' }],
            [':0',      { 2: '0' }],
        ];
        for (const [token, expected] of cases) {
            const got = parseColumnToken(token, ABC_TREE_SHAPE);
            const gotObj: Record<number, string> = {};
            for (const [k, v] of got) gotObj[k] = v;
            expect(gotObj).toEqual(expected);
        }
    });
});
