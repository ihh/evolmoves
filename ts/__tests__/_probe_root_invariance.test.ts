/**
 * Probe: does `allNodes[length-1]` (the rootNode heuristic used by
 * `tryPruneGraftMove` and `makeTKFLogLikelihood`) actually stay
 * invariant across topology-changing moves?
 *
 * If it changes, the implicit "rootNode" varies between iterations,
 * which would break DB if the convention "i closer to rootNode than j"
 * is sensitive to which node is rootNode.
 *
 * For a 3-leaf fixture, run runMCMC for a small number of iterations
 * and log per-iter the rootNode (= allNodes[length-1]) along with
 * the topology fingerprint.  Cross-check against Math.max(...nodes).
 */
import * as fs from 'fs';
import * as path from 'path';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { History, BuildMSA, parseTreeAndMSA } from '../history';
import { GetTreeNodes, parseBranch } from '../tree';
import { runMCMC } from '../mcmc-runner';

const FIXTURE_ROOT = path.join(
    __dirname, '..', '..', 'experiments', 'oracle', 'fixtures', 'cases',
);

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

describe('Probe: rootNode-as-last-of-array stability', () => {
    it('compares Math.max vs allNodes[length-1] across topology changes', () => {
        const c = JSON.parse(fs.readFileSync(
            path.join(FIXTURE_ROOT,
                'marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_01v10v1_target.json'),
            'utf8',
        ));
        const alphabet: Alphabet = ['0', '1'];
        const params = dnaParams(c.params['insRate'], c.params['delRate'], c.params['r'], alphabet);

        const L = Math.max(c.seq_A.length, c.seq_B.length, c.seq_C.length);
        const padA = c.seq_A + '-'.repeat(L - c.seq_A.length);
        const padB = c.seq_B + '-'.repeat(L - c.seq_B.length);
        const padC = c.seq_C + '-'.repeat(L - c.seq_C.length);
        const newick = `((A:${c.params['t[A]']},B:${c.params['t[B]']})P:${c.params['t[P]']},C:${c.params['t[C]']})R;`;
        const h0 = parseTreeAndMSA(newick, new Map([
            ['A', padA], ['B', padB], ['C', padC],
            ['P', '*'.repeat(L)], ['R', '*'.repeat(L)],
        ]), alphabet).history;

        // Inspect initial state.
        const nodes0 = Array.from(GetTreeNodes(h0.tree));
        const max0 = Math.max(...nodes0);
        const last0 = nodes0[nodes0.length - 1];
        // eslint-disable-next-line no-console
        console.log(`\n=== Initial ===`);
        // eslint-disable-next-line no-console
        console.log(`  GetTreeNodes order: ${nodes0.join(',')}`);
        // eslint-disable-next-line no-console
        console.log(`  Math.max: ${max0} | allNodes[last]: ${last0}  ${max0 === last0 ? 'EQUAL' : 'DIFFER'}`);
        // eslint-disable-next-line no-console
        console.log(`  Tree branches (insertion order): ${[...h0.tree].join(' | ')}`);
        // eslint-disable-next-line no-console
        console.log(`  Node names (initial): ${[...h0.nodeName.nodeToName.entries()].map(([n,name]) => `${n}=${name}`).join(',')}`);

        // Run a short chain and dump per-iter rootNode.
        const seed = 20260523;
        const numIter = 200;
        const result = runMCMC(h0, {
            seed,
            numIterations: numIter,
            params,
            moveWeights: {
                alignSubtree:    0.0,
                pruneGraftAlign: 1.0,
                pruneGraft:      0.5,
                treeScale:       0.0,
                branchSlide:     0.0,
            },
            subtreeExpansionProb: 0.6,
            bandWidth: Infinity,
            thinning: 1,
            burnIn: 0,
            logScaleBound: 0.0,
        });

        // Walk through sampledHistories, comparing Math.max vs last-of-array.
        const mismatches: number[] = [];
        const distinctRootNodes = new Set<number>();
        const distinctMaxNodes = new Set<number>();
        for (let i = 0; i < result.trace.sampledHistories.length; i++) {
            const h = result.trace.sampledHistories[i];
            const nodes = Array.from(GetTreeNodes(h.tree));
            const mx = Math.max(...nodes);
            const last = nodes[nodes.length - 1];
            distinctRootNodes.add(last);
            distinctMaxNodes.add(mx);
            if (mx !== last) mismatches.push(i);
        }

        // eslint-disable-next-line no-console
        console.log(`\n=== Post-chain (200 iter, PGA+PG only) ===`);
        // eslint-disable-next-line no-console
        console.log(`  Samples: ${result.trace.sampledHistories.length}`);
        // eslint-disable-next-line no-console
        console.log(`  Distinct rootNode (last-of-array) values: ${[...distinctRootNodes].sort().join(',')}`);
        // eslint-disable-next-line no-console
        console.log(`  Distinct Math.max values: ${[...distinctMaxNodes].sort().join(',')}`);
        // eslint-disable-next-line no-console
        console.log(`  Iter indices where Math.max != last-of-array: ${mismatches.length} of ${result.trace.sampledHistories.length}`);
        if (mismatches.length > 0 && mismatches.length < 20) {
            // eslint-disable-next-line no-console
            console.log(`    indices: ${mismatches.join(',')}`);
            // Show details of first few mismatches.
            for (const idx of mismatches.slice(0, 3)) {
                const h = result.trace.sampledHistories[idx];
                const nodes = Array.from(GetTreeNodes(h.tree));
                // eslint-disable-next-line no-console
                console.log(`    iter ${idx}: nodes=${nodes.join(',')}  last=${nodes[nodes.length-1]}  max=${Math.max(...nodes)}`);
            }
        }
        // Also log: did rootNode-as-last change at all across the chain?
        // eslint-disable-next-line no-console
        console.log(`  rootNode varied? ${distinctRootNodes.size > 1 ? 'YES' : 'NO'}`);

        expect(result.trace.sampledHistories.length).toBeGreaterThan(0);
    });
});
