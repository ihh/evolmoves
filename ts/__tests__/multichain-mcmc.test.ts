/**
 * Tests for the multi-chain ASDSF hands-free stop (#72).
 *
 * Covers: the >=2-chain guard; convergence-stop firing when the chains agree on
 * topology (ASDSF < threshold → stoppedReason 'asdsf'); the max-iterations
 * fallback when ASDSF can never trigger; and that the synthesised primary
 * result pools post-burn-in samples and sums acceptance counts across chains.
 */
import { runMultiChainMCMC } from '../multichain-mcmc';
import { parseTreeAndMSA } from '../history';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { DenseRateMatrix } from '../submat';
import { TKF92Params } from '../tkf';

const dnaAlphabet: Alphabet = ['A', 'C', 'G', 'T'];

function dnaTKFParams(): TKF92Params {
    const mapping = createDummyAlphabetMapping(dnaAlphabet);
    const matrix = new DenseRateMatrix(mapping);
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) matrix.setRate(i, j, 0.1);
    matrix.setNegativeDiagonal();
    return { sub: matrix, indel: { lambda: 0.01, mu: 0.011, r: 0.5 } };
}

function makeTestHistory() {
    return parseTreeAndMSA(
        '((a:1,b:1)e:1,(c:1,d:1)f:1)g;',
        new Map([
            ['a', 'AC-'], ['b', 'AC-'], ['c', '-AC'], ['d', '-AC'],
            ['e', '**-'], ['f', '-**'], ['g', '***'],
        ]),
        dnaAlphabet,
    ).history;
}

// alignSubtree-only keeps the topology fixed, so two independent chains hold the
// same single 4-leaf split → split frequencies agree → ASDSF = 0.  That is the
// (trivially) converged case and is what we use to exercise the stop firing.
const baseCfg = {
    params: dnaTKFParams(),
    moveWeights: { alignSubtree: 1, pruneGraftAlign: 0, pruneGraft: 0, treeScale: 0, branchSlide: 0 },
    subtreeExpansionProb: 0.5,
    bandWidth: Infinity,
    thinning: 1,
};

describe('runMultiChainMCMC (ASDSF stop)', () => {
    it('requires >= 2 chains', async () => {
        await expect(runMultiChainMCMC(makeTestHistory(), {
            ...baseCfg, seed: 1, numIterations: 20, numChains: 1,
        })).rejects.toThrow(/numChains must be >= 2/);
    });

    it('stops on ASDSF convergence when chains agree on topology', async () => {
        const mc = await runMultiChainMCMC(makeTestHistory(), {
            ...baseCfg, seed: 1, numIterations: 400, numChains: 2,
            asdsfThreshold: 0.1, asdsfCheckEverySamples: 10, asdsfMinPostBurnInSamples: 5,
            maxWallClockSeconds: 60,
        });
        expect(mc.numChains).toBe(2);
        expect(mc.converged).toBe(true);
        expect(mc.stoppedReason).toBe('asdsf');
        expect(mc.asdsf).toBeLessThan(0.1);
        expect(mc.primary.stoppedReason).toBe('asdsf');
        // It stopped before exhausting the iteration budget.
        expect(mc.iterationsPerChain).toBeLessThan(400);
    }, 60000);

    it('falls back to the iteration cap when ASDSF can never trigger', async () => {
        const mc = await runMultiChainMCMC(makeTestHistory(), {
            ...baseCfg, seed: 2, numIterations: 60, numChains: 2,
            asdsfThreshold: 0.1, asdsfCheckEverySamples: 10,
            asdsfMinPostBurnInSamples: 100000,   // never enough → no ASDSF check ever fires
            maxWallClockSeconds: 60,
        });
        expect(mc.converged).toBe(false);
        expect(mc.stoppedReason).toBe('iterations');
        expect(mc.iterationsPerChain).toBe(60);
    }, 60000);

    it('pools post-burn-in samples and sums acceptance counts across chains', async () => {
        const mc = await runMultiChainMCMC(makeTestHistory(), {
            ...baseCfg, seed: 3, numIterations: 60, numChains: 2,
            asdsfThreshold: 0.1, asdsfCheckEverySamples: 10,
            asdsfMinPostBurnInSamples: 100000, maxWallClockSeconds: 60,
        });
        const pooled = mc.postBurnInPerChain.reduce((a, b) => a + b, 0);
        expect(mc.primary.sampledHistories.length).toBe(pooled);
        expect(mc.primary.logLikelihoodThinned.length).toBe(pooled);
        // Summed across both chains → strictly positive proposals.
        expect(mc.primary.acceptanceCounts.alignSubtree.proposed).toBeGreaterThan(0);
        expect(mc.finalHistories).toHaveLength(2);
    }, 60000);
});
