/**
 * MCMC vs oracle exact posterior, no tempering.
 *
 * Task #25: compare AlignSubtree's empirical marginal posterior over
 * alignments to the exact marginal computed by the Rust phylo-HMM
 * oracle (bucketed per_alignment entries from the fixtures).
 *
 * Setup: a 3-leaf binary tree ((A,B)P, C)R with short sequences,
 * giving a tractable alignment space.  Run MCMC starting from a valid
 * history, project each thinned sample to its multi-leaf partial-order
 * key, compare the empirical frequency distribution to the reference
 * (per_alignment bucketed by partial-order key, normalized by log_z).
 *
 * Goal: confirm that the AlignSubtree kernel (post H-R fix) samples
 * the correct posterior WITHOUT any tempering machinery.  If TV
 * distance is small (<0.05), tempering can be removed cleanly.
 */
import * as fs from 'fs';
import * as path from 'path';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { History, BuildMSA, parseTreeAndMSA } from '../history';
import { degree, GetTreeNodes } from '../tree';
import { runMCMC } from '../mcmc-runner';
import {
    tokensToMultiLeafPartialOrder,
    multiLeafMatchKey,
    TreeShape,
} from '../../experiments/oracle/boss-dp';

const FIXTURE_ROOT = path.join(
    __dirname, '..', '..', 'experiments', 'oracle', 'fixtures', 'cases',
);

const ABC_TREE_SHAPE: TreeShape = {
    kind: 'pair',
    left: {
        kind: 'pair',
        left: { kind: 'leaf', leaf: 0 },
        right: { kind: 'leaf', leaf: 1 },
    },
    right: { kind: 'leaf', leaf: 2 },
};

interface ThreeLeafCase {
    name: string;
    newick: string;
    params: Record<string, number>;
    leaves: string[];
    seq_A: string;
    seq_B: string;
    seq_C: string;
    log_z: number;
    log_z_exact?: number;
    per_alignment: Array<{ alignment: string[]; log_p: number }>;
}

function dnaParams(lambda: number, mu: number, r: number, alphabet: Alphabet): TKF92Params {
    const mapping = createDummyAlphabetMapping(alphabet);
    const k = alphabet.length;
    const Q = new DenseRateMatrix(mapping);
    const off = 1 / k;
    for (let i = 0; i < k; i++) {
        for (let j = 0; j < k; j++) {
            if (i !== j) Q.setRate(i, j, off);
        }
    }
    Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda, mu, r } };
}

function logSumExp(xs: number[]): number {
    const finite = xs.filter(x => Number.isFinite(x));
    if (finite.length === 0) return -Infinity;
    const m = Math.max(...finite);
    return m + Math.log(finite.reduce((s, x) => s + Math.exp(x - m), 0));
}

/** Project a History to its multi-leaf partial-order key by walking
 *  the implied MSA columns and recording which leaves participate. */
function historyToPartialOrderKey(h: History, leafMap: Map<string, number>): string {
    const msa = BuildMSA(h);
    const N = leafMap.size;  // 3 for our 3-leaf case
    const cursor = new Array(N).fill(0);
    const matches: { leaves: number[]; positions: number[] }[] = [];
    for (const col of msa) {
        // col is a Map from Node → SeqPos; leaves with a residue have an entry.
        const leafSubset: number[] = [];
        for (const [leafName, leafIdx] of leafMap.entries()) {
            const node = h.nodeName.nameToNode.get(leafName);
            if (node === undefined) continue;
            if (col.has(node)) leafSubset.push(leafIdx);
        }
        leafSubset.sort((a, b) => a - b);
        if (leafSubset.length >= 2) {
            matches.push({
                leaves: leafSubset,
                positions: leafSubset.map(d => cursor[d]),
            });
        }
        for (const d of leafSubset) cursor[d] += 1;
    }
    return multiLeafMatchKey(matches);
}

/** Build the reference distribution by bucketing fixture per_alignment
 *  entries by their multi-leaf partial-order key. */
function buildReference(c: ThreeLeafCase): Map<string, number> {
    const buckets = new Map<string, number[]>();
    for (const entry of c.per_alignment) {
        const matches = tokensToMultiLeafPartialOrder(
            entry.alignment, ABC_TREE_SHAPE,
        );
        const key = multiLeafMatchKey(matches);
        if (!buckets.has(key)) buckets.set(key, []);
        buckets.get(key)!.push(entry.log_p);
    }
    const logZ = c.log_z_exact ?? c.log_z;
    const ref = new Map<string, number>();
    for (const [key, logPs] of buckets) {
        ref.set(key, Math.exp(logSumExp(logPs) - logZ));
    }
    return ref;
}

describe('MCMC vs oracle: AlignSubtree empirical marginal posterior', () => {
    const fixtures = [
        // 3-leaf binary, asymmetric → spread posterior (24 cells).
        'marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_01v10v1.json',
    ];

    test.each(fixtures)('fixture %s', (fixtureName: string) => {
        const c = JSON.parse(fs.readFileSync(
            path.join(FIXTURE_ROOT, fixtureName), 'utf8',
        )) as ThreeLeafCase;

        const alphabet: Alphabet = ['0', '1'];
        const params = dnaParams(
            c.params['insRate'], c.params['delRate'], c.params['r'], alphabet,
        );

        // ---- Build evolmoves history matching the fixture. ----
        // Tree: ((A:tA, B:tB)P:tP, C:tC)R.
        // For parseTreeAndMSA we need an initial MSA; pick a simple
        // all-aligned MSA where each leaf-position column has all leaves.
        // Pad shorter sequences with gaps.
        const L = Math.max(c.seq_A.length, c.seq_B.length, c.seq_C.length);
        const padA = c.seq_A + '-'.repeat(L - c.seq_A.length);
        const padB = c.seq_B + '-'.repeat(L - c.seq_B.length);
        const padC = c.seq_C + '-'.repeat(L - c.seq_C.length);
        const newick = `((A:${c.params['t[A]']},B:${c.params['t[B]']})P:${c.params['t[P]']},C:${c.params['t[C]']})R;`;
        const history = parseTreeAndMSA(
            newick,
            new Map([
                ['A', padA],
                ['B', padB],
                ['C', padC],
                ['P', '*'.repeat(L)],
                ['R', '*'.repeat(L)],
            ]),
            alphabet,
        ).history;

        // Map of leaf name → axis index for the partial-order key.
        const leafMap = new Map([
            ['A', 0], ['B', 1], ['C', 2],
        ]);

        // ---- Reference posterior. ----
        const reference = buildReference(c);
        const refSum = Array.from(reference.values())
            .reduce((a, b) => a + b, 0);
        expect(refSum).toBeCloseTo(1, 4);

        // ---- Run MCMC. ----
        // alignSubtree only — exactly what task #25 asks us to validate.
        // No tempering, no replica, no other moves.
        const seed = 20260520 + fixtureName.split('').reduce(
            (s, ch) => (s * 31 + ch.charCodeAt(0)) | 0, 1);
        const result = runMCMC(history, {
            seed,
            numIterations: 100000,
            params,
            moveWeights: {
                alignSubtree: 1.0,
                pruneGraftAlign: 0,
                pruneGraft: 0,
                treeScale: 0,
                branchSlide: 0,
            },
            subtreeExpansionProb: 0.6,
            bandWidth: 12,
            thinning: 10,
            burnIn: 5000,
            logScaleBound: 0.0,
        });

        // ---- Tally empirical frequencies. ----
        const samples = result.trace.sampledHistories;
        const empirical = new Map<string, number>();
        for (const h of samples) {
            const key = historyToPartialOrderKey(h, leafMap);
            empirical.set(key, (empirical.get(key) ?? 0) + 1);
        }
        for (const k of empirical.keys()) {
            empirical.set(k, empirical.get(k)! / samples.length);
        }

        // ---- Compare. ----
        const allKeys = new Set<string>();
        for (const k of reference.keys()) allKeys.add(k);
        for (const k of empirical.keys()) allKeys.add(k);
        let tv = 0;
        let maxAbsErr = 0;
        const offending: Array<{ key: string; ref: number; emp: number; diff: number }> = [];
        for (const k of allKeys) {
            const refP = reference.get(k) ?? 0;
            const empP = empirical.get(k) ?? 0;
            const diff = empP - refP;
            tv += Math.abs(diff);
            if (Math.abs(diff) > maxAbsErr) maxAbsErr = Math.abs(diff);
            offending.push({ key: k, ref: refP, emp: empP, diff });
        }
        tv /= 2;
        offending.sort((a, b) => Math.abs(b.diff) - Math.abs(a.diff));

        const acc = result.trace.acceptanceRates.get('alignSubtree')!;
        // eslint-disable-next-line no-console
        console.log(`\nFixture: ${c.name}`);
        // eslint-disable-next-line no-console
        console.log(`  AlignSubtree acceptance: ${acc.accepted}/${acc.proposed} = ${(acc.accepted * 100 / Math.max(1, acc.proposed)).toFixed(1)}%`);
        // eslint-disable-next-line no-console
        console.log(`  Reference cells: ${reference.size}, empirical cells: ${empirical.size}, union: ${allKeys.size}`);
        // eslint-disable-next-line no-console
        console.log(`  Total-variation distance: ${tv.toFixed(4)}`);
        // eslint-disable-next-line no-console
        console.log(`  Max per-cell abs error: ${maxAbsErr.toFixed(4)}`);
        // eslint-disable-next-line no-console
        console.log(`  Top 5 deviations (|emp − ref|):`);
        for (const o of offending.slice(0, 5)) {
            // eslint-disable-next-line no-console
            console.log(`    "${o.key.slice(0, 60)}" ref=${o.ref.toFixed(4)} emp=${o.emp.toFixed(4)} Δ=${o.diff.toFixed(4)}`);
        }

        // Sanity-only: don't fail hard yet; report and inspect.
        expect(tv).toBeLessThan(0.5);  // very loose; tighten once mixing confirmed
    }, 600000);
});
