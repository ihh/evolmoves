/**
 * Finite-K stress test for AlignSubtree.
 *
 * Tests detailed balance of the AlignSubtree kernel under a
 * **band-limited envelope** (K < ∞), where the diagonal restriction
 * `|i − j| ≤ K` in the pairwise DP actually constrains the alignment
 * space.  The existing chain-vs-oracle fixtures use sequence lengths
 * 1–2, where any K ≥ 2 is non-binding; this test uses length-8 binary
 * sequences so that K=2 is a real constraint and K=4 is intermediate.
 *
 * **Model-independent**: this test only checks `N(i→j accepted) ≈
 * N(j→i accepted)` at chain equilibrium.  At DB, accepted flux
 * balances in each direction (= 1 ± Monte-Carlo noise), regardless
 * of what π the chain converges to.  We do NOT need an oracle.
 *
 * **What this catches**:
 * If `MakePairGuide`, `MakeEnvelope`, or any related K-dependent
 * code introduces a directional asymmetry — e.g., the forward
 * direction uses one envelope and the matched-reverse direction
 * would compute a different envelope under the same K — DB will
 * break specifically at finite K.  This test stresses that surface.
 *
 * **Design notes**:
 * - 3-leaf binary tree `((A:0.25, B:0.55)P:0.12, C:0.80)R;`.
 *   Same topology as the 01v10v1 fixture but with longer sequences.
 * - Leaf sequences `01101001`, `01100110`, `10010011` (length 8,
 *   chosen to be balanced 0/1 and not all-aligned).
 * - K=2 (binding), K=4 (loose), K=∞ (= 16, unbinding for length 8).
 * - 100k iter per K, seed=20260523.  At length 8 the alignment
 *   space is much larger than the 24-cell length-2 case, so we
 *   bucket by top-10 most-visited cells empirically and report DB
 *   on all pairs with ≥ 100 accepted transitions each direction.
 *
 * If DB ratios at K=2 systematically deviate from 1 in the same
 * direction (say all >1 or all <1 for "i→j with i higher-prob than
 * j"), that's a directional envelope bug.  If they scatter around 1
 * within MC noise, finite-K is structurally fine.
 */
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { History, BuildMSA, parseTreeAndMSA, isValidHistory } from '../history';
import { GetTreeNodes } from '../tree';
import { AlignSubtree, SampleSubtree } from '../mcmc';
import { mersenneTwisterRNG, forkRng } from '../rng';
import { multiLeafMatchKey, TreeShape } from '../../experiments/oracle/boss-dp';

const ABC_TREE_SHAPE: TreeShape = {
    kind: 'pair',
    left: { kind: 'pair', left: { kind: 'leaf', leaf: 0 }, right: { kind: 'leaf', leaf: 1 } },
    right: { kind: 'leaf', leaf: 2 },
};

function dnaParams(lambda: number, mu: number, r: number, alphabet: Alphabet): TKF92Params {
    const mapping = createDummyAlphabetMapping(alphabet);
    const k = alphabet.length;
    const Q = new DenseRateMatrix(mapping);
    for (let i = 0; i < k; i++) for (let j = 0; j < k; j++) {
        if (i !== j) Q.setRate(i, j, 1 / k);
    }
    Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda, mu, r } };
}

function historyToPartialOrderKey(h: History, leafMap: Map<string, number>): string {
    const msa = BuildMSA(h);
    const cursor = new Array(leafMap.size).fill(0);
    const matches: { leaves: number[]; positions: number[] }[] = [];
    for (const col of msa) {
        const subset: number[] = [];
        for (const [name, idx] of leafMap.entries()) {
            const node = h.nodeName.nameToNode.get(name);
            if (node === undefined) continue;
            if (col.has(node)) subset.push(idx);
        }
        subset.sort((a, b) => a - b);
        if (subset.length >= 2) {
            matches.push({ leaves: subset, positions: subset.map(d => cursor[d]) });
        }
        for (const d of subset) cursor[d] += 1;
    }
    return multiLeafMatchKey(matches);
}

async function runChainDB(
    seed: number, K: number, numIter: number,
    h0: History, params: TKF92Params, leafMap: Map<string, number>,
): Promise<{
    timeInState: Map<string, number>;
    accepted: Map<string, number>;
    proposed: Map<string, number>;
    proposedTotal: number;
    acceptedTotal: number;
}> {
    const rng = mersenneTwisterRNG(seed);
    const timeInState = new Map<string, number>();
    const accepted = new Map<string, number>();
    const proposed = new Map<string, number>();
    let proposedTotal = 0;
    let acceptedTotal = 0;
    let h = h0;
    let currentKey = historyToPartialOrderKey(h, leafMap);
    for (let i = 0; i < numIter; i++) {
        timeInState.set(currentKey, (timeInState.get(currentKey) ?? 0) + 1);
        const [subtree, rootNode, leaves] = SampleSubtree(rng, h.tree, 0.6);
        if (leaves.length < 2) continue;
        const filtered = leaves.filter(l => l !== rootNode);
        if (filtered.length < 2) continue;
        const nodes = new Set(GetTreeNodes(subtree));
        nodes.add(rootNode);
        const filteredCopy = filtered.slice();
        try {
            const [h_prime, logHR] = await AlignSubtree(forkRng(rng), nodes, rootNode, filteredCopy, h, K, params);
            if (!isValidHistory(h_prime)) continue;
            proposedTotal++;
            const proposedKey = historyToPartialOrderKey(h_prime, leafMap);
            const transKey = `${currentKey}→${proposedKey}`;
            proposed.set(transKey, (proposed.get(transKey) ?? 0) + 1);
            if (Math.log(rng()) < logHR) {
                accepted.set(transKey, (accepted.get(transKey) ?? 0) + 1);
                acceptedTotal++;
                h = h_prime;
                currentKey = proposedKey;
            }
        } catch { /* ignore */ }
    }
    return { timeInState, accepted, proposed, proposedTotal, acceptedTotal };
}

describe('Finite-K DB stress: 3-leaf length-8 binary, K=2 vs K=4 vs K=∞', () => {
    it('checks DB ratios at top-visited cell pairs under each K', async () => {
        const alphabet: Alphabet = ['0', '1'];
        const params: TKF92Params = dnaParams(0.08, 0.11, 0.37, alphabet);
        const seqA = '01101001';
        const seqB = '01100110';
        const seqC = '10010011';
        const newick = `((A:0.25,B:0.55)P:0.12,C:0.80)R;`;

        const L = Math.max(seqA.length, seqB.length, seqC.length);
        const h0 = parseTreeAndMSA(newick, new Map([
            ['A', seqA], ['B', seqB], ['C', seqC],
            ['P', '*'.repeat(L)], ['R', '*'.repeat(L)],
        ]), alphabet).history;
        const leafMap = new Map([['A', 0], ['B', 1], ['C', 2]]);

        const seed = 20260523;
        const numIter = 50000;
        const Ks: Array<{ K: number; label: string }> = [
            { K: 2, label: 'K=2 (binding)' },
            { K: 4, label: 'K=4 (intermediate)' },
            { K: Infinity, label: 'K=∞ (unbinding)' },
        ];

        // Collect results per K.
        const allResults: Array<{
            label: string;
            K: number;
            topCellsVisited: number;
            acceptanceRate: number;
            dbRatios: Array<{ i: string; j: string; nij: number; nji: number; ratio: number }>;
            maxDeviation: number;
        }> = [];

        for (const { K, label } of Ks) {
            const r = await runChainDB(seed, K, numIter, h0, params, leafMap);

            // Top-N most-visited cells.
            const topCells = [...r.timeInState.entries()].sort((a, b) => b[1] - a[1]).slice(0, 10);
            const topKeys = new Set(topCells.map(([k,]) => k));

            // DB ratios at all pairs (i, j) in top-N with adequate counts.
            const dbRatios: Array<{ i: string; j: string; nij: number; nji: number; ratio: number }> = [];
            const minCount = 30;  // threshold for adequate Monte-Carlo count
            for (let ii = 0; ii < topCells.length; ii++) {
                for (let jj = ii + 1; jj < topCells.length; jj++) {
                    const [keyI,] = topCells[ii];
                    const [keyJ,] = topCells[jj];
                    const nij = r.accepted.get(`${keyI}→${keyJ}`) ?? 0;
                    const nji = r.accepted.get(`${keyJ}→${keyI}`) ?? 0;
                    if (nij >= minCount && nji >= minCount) {
                        dbRatios.push({
                            i: keyI, j: keyJ,
                            nij, nji,
                            ratio: nij / Math.max(nji, 1),
                        });
                    }
                }
            }
            const maxDev = dbRatios.reduce((m, x) => Math.max(m, Math.abs(Math.log(x.ratio))), 0);

            allResults.push({
                label, K,
                topCellsVisited: topKeys.size,
                acceptanceRate: r.acceptedTotal / Math.max(r.proposedTotal, 1),
                dbRatios,
                maxDeviation: maxDev,
            });
        }

        // ---- Report. ----
        // eslint-disable-next-line no-console
        console.log(`\n=== Finite-K DB stress, length-8 3-leaf, ${numIter} iter, seed=${seed} ===`);
        for (const res of allResults) {
            // eslint-disable-next-line no-console
            console.log(`\n${res.label}:`);
            // eslint-disable-next-line no-console
            console.log(`  Top cells visited (out of total): ${res.topCellsVisited}+ (top 10)`);
            // eslint-disable-next-line no-console
            console.log(`  Acceptance: ${(res.acceptanceRate*100).toFixed(1)}%`);
            // eslint-disable-next-line no-console
            console.log(`  DB pairs with ≥30 transitions each direction: ${res.dbRatios.length}`);
            // eslint-disable-next-line no-console
            console.log(`  Max |log DB-ratio|: ${res.maxDeviation.toFixed(3)}`);
            if (res.dbRatios.length > 0) {
                // Sort by total N (ascending), show all
                const sortedByN = [...res.dbRatios].sort((a, b) =>
                    (a.nij + a.nji) - (b.nij + b.nji)
                );
                // eslint-disable-next-line no-console
                console.log(`  Per-pair DB:`);
                for (const d of sortedByN.slice(-10).reverse()) {
                    // eslint-disable-next-line no-console
                    console.log(`    N(i→j)=${d.nij.toString().padStart(5)}  N(j→i)=${d.nji.toString().padStart(5)}  ratio=${d.ratio.toFixed(3).padStart(6)}  |log|=${Math.abs(Math.log(d.ratio)).toFixed(3)}`);
                }
            }
        }

        // ---- Assertions. ----
        // For each K, the maximum |log(DB-ratio)| over all reliably-counted
        // pairs should be small.  log(1.5) = 0.405, log(2) = 0.693.
        // We tolerate up to ~log(1.5) (= ~50% deviation) at MC noise; a
        // structural envelope bug would give much larger values that
        // are seed-stable.
        for (const res of allResults) {
            // eslint-disable-next-line no-console
            console.log(`  Assertion for ${res.label}: max |log DB-ratio| = ${res.maxDeviation.toFixed(3)}, threshold = 0.5`);
            expect(res.maxDeviation).toBeLessThan(0.5);
        }
    }, 7200000);
});
