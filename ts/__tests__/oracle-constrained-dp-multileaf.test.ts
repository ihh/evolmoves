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
    const fixtures = [
        'marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_0v1v0.json',
        'marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_01v0v1.json',
        'marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_01v10v1.json',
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
            // Floor: 101-alignment fixtures show sum-order rounding
            // noise around 1e-4 (boss --loglike runs a Forward DP per
            // alignment, our DP runs one big constrained Forward;
            // both compute the same number in different orders).
            expect(dpLogP).toBeCloseTo(bucketLogP, 3);
        }

        // Sanity: constrained DPs sum to the marginal log Z.
        const allDpLogPs: number[] = [];
        for (const key of buckets.keys()) {
            const matches = parseMatchKey(key);
            allDpLogPs.push(constrainedForwardMultiLeaf(
                machine, ABC_TREE_SHAPE, sequences, matches,
            ));
        }
        expect(logSumExp(allDpLogPs)).toBeCloseTo(c.log_z, 3);
    });
});

describe('multi-leaf token parser', () => {
    test('parses 3-leaf tokens for the ((A,B), C) tree shape', () => {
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
