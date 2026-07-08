/**
 * BMTR (\secref{batchreattach}) Increment 8 — runMCMC integration + strictMoves smoke.
 *
 * Drives batchReattachMTM through the production runner via `--weight-batch-reattach`
 * (moveWeights.batchReattach), under strictMoves (any kernel throw re-raised) — the
 * end-to-end wiring gate: MoveType union, selector, dispatch, acceptance counters.
 *  - strictMoves chain never throws; batchReattach proposals are recorded + some accept.
 *  - moveWeights.batchReattach:0 ⇒ the move never fires (default-off contract).
 *  - Mixed with alignment/other topology moves runs clean (no cross-move corruption).
 */
import { runMCMC } from '../mcmc-runner';
import { parseTreeAndMSA, History } from '../history';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { DenseRateMatrix } from '../submat';
import { TKF92Params } from '../tkf';

const dna: Alphabet = ['A', 'C', 'G', 'T'];
function params(): TKF92Params {
    const m = new DenseRateMatrix(createDummyAlphabetMapping(dna));
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) m.setRate(i, j, 0.1);
    m.setNegativeDiagonal();
    return { sub: m, indel: { lambda: 0.01, mu: 0.011, r: 0.5 } };
}
function h0(): History {
    return parseTreeAndMSA('(((a:1,b:1)h:1,c:1)i:1,((d:1,e:1)j:1,f:1)k:1)g;', new Map([
        ['a', 'ACG'], ['b', 'ACG'], ['c', 'A-G'], ['d', 'ACG'], ['e', '-CG'], ['f', 'AC-'],
        ['h', '***'], ['i', '***'], ['j', '***'], ['k', '***'], ['g', '***'],
    ]), dna).history;
}

const baseCfg = {
    params: params(),
    priorTerms: [] as any[],
    bandWidth: Infinity,
    subtreeExpansionProb: 0.5,
    thinning: 1,
    burnIn: 0,
    logScaleBound: 0.1,
    skipSampledHistoriesStorage: true,
    strictMoves: true,
    bmtrCandidates: 1000,   // exhaustive on this small tree
    bmtrExternal: 'carried' as const,
    reattachAttachBeta: 0.1,
};

describe('BMTR runMCMC integration (Increment 8, strictMoves)', () => {
    test('batchReattach fires, accepts, and never throws under strictMoves', async () => {
        const res = await runMCMC(h0(), {
            seed: 20260707, numIterations: 300,
            moveWeights: { batchReattach: 1, alignBranch: 1 } as any,
            ...baseCfg,
        } as any);
        const bc = res.acceptanceCounts.batchReattach;
        expect(bc.proposed).toBeGreaterThan(20);
        expect(bc.accepted).toBeGreaterThan(0);
    });

    test('subsampled carried (N=2) + mixed align moves runs clean', async () => {
        const res = await runMCMC(h0(), {
            seed: 424242, numIterations: 300,
            moveWeights: { batchReattach: 2, alignBranch: 1, pruneGraftAlign: 1 } as any,
            ...baseCfg, bmtrCandidates: 2,
        } as any);
        expect(res.acceptanceCounts.batchReattach.proposed).toBeGreaterThan(20);
    });

    test('weight 0 ⇒ the move never fires (default-off contract)', async () => {
        const res = await runMCMC(h0(), {
            seed: 7, numIterations: 200,
            moveWeights: { alignBranch: 1 } as any,   // batchReattach omitted ⇒ 0
            ...baseCfg,
        } as any);
        expect(res.acceptanceCounts.batchReattach.proposed).toBe(0);
    });
});
