/**
 * Smoke test: GibbsSPR dispatches through runMCMC and produces valid histories.
 * (Correctness of the move itself is the DB test `_stat_db_gibbsspr`; this only
 *  checks the runner wiring — selection, dispatch, acceptance tally.)
 */
import { runMCMC } from '../mcmc-runner';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { parseTreeAndMSA, isValidHistory } from '../history';

function dnaParams(lambda: number, mu: number, r: number, alphabet: Alphabet): TKF92Params {
    const mapping = createDummyAlphabetMapping(alphabet);
    const k = alphabet.length;
    const Q = new DenseRateMatrix(mapping);
    for (let i = 0; i < k; i++) for (let j = 0; j < k; j++) if (i !== j) Q.setRate(i, j, 1 / k);
    Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda, mu, r } };
}

describe('GibbsSPR runner wiring', () => {
    it('dispatches via runMCMC and yields valid histories', async () => {
        const alphabet: Alphabet = ['0', '1'];
        const params = dnaParams(0.08, 0.11, 0.37, alphabet);
        const newick = `((A:0.4,B:0.4)P:0.3,(C:0.4,D:0.4)Q:0.3)R;`;
        const h0 = parseTreeAndMSA(newick, new Map([
            ['A', '010'], ['B', '011'], ['C', '110'], ['D', '100'],
            ['P', '***'], ['Q', '***'], ['R', '***'],
        ]), alphabet).history;

        const result = await runMCMC(h0, {
            seed: 20260616, numIterations: 400, params,
            moveWeights: {
                alignSubtree: 0, pruneGraftAlign: 0, pruneGraft: 0, gibbsSpr: 1,
            },
            bandWidth: Infinity,
            skipSampledHistoriesStorage: true,
        });

        // The move was selected and tallied, and the chain stayed valid.
        const gspr = result.acceptanceCounts.gibbsSPR;
        // eslint-disable-next-line no-console
        console.log(`gibbsSPR proposed=${gspr.proposed} accepted=${gspr.accepted}`);
        expect(gspr.proposed).toBeGreaterThan(0);
        expect(gspr.accepted).toBeGreaterThan(0);
        expect(isValidHistory(result.finalHistory)).toBe(true);
    }, 120000);
});
