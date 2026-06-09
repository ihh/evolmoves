/**
 * Tier 1.4 ergodicity test: a 4-leaf MCMC chain visits all 3
 * unrooted-tree topologies under each of `pruneGraft`-only,
 * `pruneGraftAlign`-only, and a mixed move cocktail.
 *
 * For 4 leaves there are 3 unrooted topologies:
 *   {AB|CD}, {AC|BD}, {AD|BC}.
 * The non-trivial bipartition uniquely identifies the topology and is
 * computed via `diagnostics.bipartitions`.  We initialise three chains
 * pinned at each topology and run for `N_ITERS` steps; the test passes
 * if every chain visits every topology.
 *
 * This is a coarse mixing check ("topology is reachable"), not a
 * stationarity check.  See `doc/plans/experimental-plan.md §2.4`.
 */
import { parseTreeAndMSA } from '../history';
import { TKF92Params, TKF92IndelParams } from '../tkf';
import { DenseRateMatrix } from '../submat';
import {
    Alphabet, createDummyAlphabetMapping,
} from '../sequence';
import { runMCMC, MCMCConfig, MCMCMoveWeights } from '../mcmc-runner';
import { bipartitions } from '../diagnostics';

const dnaAlphabet: Alphabet = ['A', 'C', 'G', 'T'];

function dnaTKFParams(): TKF92Params {
    const mapping = createDummyAlphabetMapping(dnaAlphabet);
    const matrix = new DenseRateMatrix(mapping);
    for (let i = 0; i < 4; i++) {
        for (let j = 0; j < 4; j++) {
            if (i !== j) matrix.setRate(i, j, 0.1);
        }
    }
    matrix.setNegativeDiagonal();
    const indel: TKF92IndelParams = { lambda: 0.01, mu: 0.011, r: 0.5 };
    return { sub: matrix, indel };
}

/**
 * Canonicalise the unrooted topology of a tree as a single string by
 * extracting the (unique, for 4-leaf trees) non-trivial bipartition.
 */
function topologyHash(history: ReturnType<typeof startingHistory>): string {
    const root = history.history.nodeName.nameToNode.get('R')!;
    const bps = bipartitions(
        history.history.tree, root, history.history.nodeName.nodeToName,
    );
    // For 4 leaves, expect exactly one non-trivial bipartition.
    const sorted = Array.from(bps).sort();
    return sorted.join(';');
}

function startingHistory(topology: 'AB|CD' | 'AC|BD' | 'AD|BC') {
    const newick = ({
        'AB|CD': '((a:1,b:1)P:1,(c:1,d:1)Q:1)R;',
        'AC|BD': '((a:1,c:1)P:1,(b:1,d:1)Q:1)R;',
        'AD|BC': '((a:1,d:1)P:1,(b:1,c:1)Q:1)R;',
    } as const)[topology];
    // Identical short sequences keep the leaf-likelihood landscape
    // flat across topologies, so any topology can be acceptable to
    // the MCMC kernel.  This is what we want for an ergodicity test:
    // not high-likelihood pinning, just that the moves can reach
    // every topology in finite time.
    return parseTreeAndMSA(
        newick,
        new Map([
            ['a', 'AC'], ['b', 'AC'], ['c', 'AC'], ['d', 'AC'],
            ['P', '**'], ['Q', '**'], ['R', '**'],
        ]),
        dnaAlphabet,
    );
}

const MOVE_MODES: Record<string, Partial<MCMCMoveWeights>> = {
    'pruneGraft-only':       { pruneGraft: 1 },
    'pruneGraftAlign-only':  { pruneGraftAlign: 1 },
    'mixed':                 { pruneGraft: 1, pruneGraftAlign: 1, alignSubtree: 1 },
};

function defaultWeights(): MCMCMoveWeights {
    return {
        alignSubtree: 0,
        pruneGraftAlign: 0,
        pruneGraft: 0,
        treeScale: 0,
        branchSlide: 0,
    };
}

function makeConfig(
    seed: number, numIterations: number,
    weightsOverride: Partial<MCMCMoveWeights>,
): MCMCConfig {
    return {
        seed,
        numIterations,
        params: dnaTKFParams(),
        moveWeights: { ...defaultWeights(), ...weightsOverride },
        subtreeExpansionProb: 0.5,
        bandWidth: Infinity,
        thinning: 1,
        logScaleBound: 0.1,
    };
}

describe('Tier 1.4 ergodicity: 4-leaf chain visits all 3 topologies', () => {
    const TOPOLOGIES: Array<'AB|CD' | 'AC|BD' | 'AD|BC'> = [
        'AB|CD', 'AC|BD', 'AD|BC',
    ];
    // Iteration budget chosen to keep the test under ~30s per case
    // while still giving each mode comfortable time to bridge between
    // topologies on this small problem.  Each test does N_ITERS
    // sampled histories; thinning is held at 1.
    const N_ITERS = 300;

    test.each(
        Object.entries(MOVE_MODES).flatMap(
            ([mode, w]) => TOPOLOGIES.map(top => [`${mode} from ${top}`, w, top] as const),
        ),
    )('%s visits all 3 topologies', async (
        label: string,
        weights: Partial<MCMCMoveWeights>,
        startTopo: 'AB|CD' | 'AC|BD' | 'AD|BC',
    ) => {
        const start = startingHistory(startTopo);
        const config = makeConfig(
            // Distinct seeds per (mode, start-topology) so test outcomes
            // are deterministic but independent.
            label.split('').reduce(
                (s, c) => (s * 31 + c.charCodeAt(0)) | 0, 1,
            ),
            N_ITERS,
            weights,
        );
        const result = await runMCMC(start.history, config);

        // Topology trace: hash each sampled history's bipartition set.
        const visited = new Set<string>();
        const startKey = topologyHash(start);
        visited.add(startKey);
        for (const h of result.trace.sampledHistories) {
            const root = h.nodeName.nameToNode.get('R')!;
            const bps = bipartitions(h.tree, root, h.nodeName.nodeToName);
            visited.add(Array.from(bps).sort().join(';'));
        }

        // Expect all 3 distinct unrooted topologies to be visited.
        expect(visited.size).toBeGreaterThanOrEqual(3);
    }, 60000);
});
