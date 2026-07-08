/**
 * M3b deferred-pendant MOVE (\secref{deferredpendant}) — reduction + smoke.
 *
 *  (1) REDUCTION: on a fully UNGAPPED fixture every pendant alignment is single-state-path, so the
 *      pendant MARGINAL `deferredWeight` equals the sampled-pendant estimate `logLHPrime − logProbAlignFwd`
 *      (the ungapped anchor, 1.4e-14).  The deferred move (`deferPendant:true`) and plain BMTR
 *      (`deferPendant:false`), driven from the SAME rng, therefore select the same candidate and propose
 *      the same h', with `logA` agreeing to float summation order.
 *
 *  (2) SMOKE: on a GAPPY fixture (multi-state-path pendants, where the two weights genuinely differ) the
 *      deferred move runs a live chain without throwing, proposes valid histories, and accepts a
 *      non-trivial fraction.
 *
 * The DB flux gate is the separate `_stat_db_deferred_reattach`.
 */
import { batchReattachMTM, BmtrOpts } from '../mcmc-runner';
import { forkRng } from '../rng';
import { parseTreeAndMSA, History, isValidHistory } from '../history';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { DenseRateMatrix } from '../submat';
import { TKF92Params } from '../tkf';

const dna: Alphabet = ['A', 'C', 'G', 'T'];
function params(): TKF92Params {
    const m = new DenseRateMatrix(createDummyAlphabetMapping(dna));
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) m.setRate(i, j, 0.1);
    m.setNegativeDiagonal();
    return { sub: m, indel: { lambda: 0.02, mu: 0.022, r: 0.4 } };
}
function ungapped(): History {
    return parseTreeAndMSA('(((a:1,b:1)h:1,c:1)i:1,((d:1,e:1)j:1,f:1)k:1)g;', new Map([
        ['a', 'ACG'], ['b', 'ACG'], ['c', 'AGG'], ['d', 'ACG'], ['e', 'TCG'], ['f', 'ACC'],
        ['h', '***'], ['i', '***'], ['j', '***'], ['k', '***'], ['g', '***'],
    ]), dna).history;
}
function gappy(): History {
    return parseTreeAndMSA('(((a:1,b:1)h:1,c:1)i:1,((d:1,e:1)j:1,f:1)k:1)g;', new Map([
        ['a', 'AC-GTA'], ['b', 'A-CGTA'], ['c', 'ACG-TA'], ['d', 'A-CGAT'], ['e', 'AC-GAT'], ['f', 'ACGT-A'],
        ['h', '******'], ['i', '******'], ['j', '******'], ['k', '******'], ['g', '******'],
    ]), dna).history;
}
function mkLCG(seed: number): () => number { let s = (seed >>> 0) || 1; return () => { s = (1103515245 * s + 12345) >>> 0; return s / 0x100000000; }; }
const expPrior = (h: History): number => { let s = 0; for (const l of h.branchLength.values()) s += -l; return s; };
const BAND = Infinity, MAXLEN = 500;
const blKey = (h: History) => [...h.branchLength.entries()].sort((a, b) => a[0] - b[0]).map(([b, l]) => `${b}:${l}`).join(',');

describe('M3b deferred-pendant move', () => {
    test('REDUCTION: ungapped ⇒ deferPendant matches plain BMTR (same h\', logA ~float)', async () => {
        const p = params(), h0 = ungapped();
        const base: BmtrOpts = { realign: true, N: 1000, pendant: 'inherited', external: 'uniform' };
        let compared = 0, proposedSeen = 0, maxLogADelta = 0;
        for (let seed = 1; seed <= 40; seed++) {
            const plain = await batchReattachMTM(forkRng(mkLCG(seed * 2654435761)), h0, p, BAND, expPrior, MAXLEN, { ...base, deferPendant: false });
            const defer = await batchReattachMTM(forkRng(mkLCG(seed * 2654435761)), h0, p, BAND, expPrior, MAXLEN, { ...base, deferPendant: true });
            expect(defer.proposed === undefined).toBe(plain.proposed === undefined);
            if (defer.proposed && plain.proposed) {
                expect([...defer.proposed.tree].sort()).toEqual([...plain.proposed.tree].sort());
                expect(blKey(defer.proposed)).toBe(blKey(plain.proposed));   // same candidate selected
                proposedSeen++;
            }
            if (plain.logHR !== undefined && defer.logHR !== undefined) {
                maxLogADelta = Math.max(maxLogADelta, Math.abs((plain.logHR as number) - (defer.logHR as number)));
            }
            compared++;
        }
        // eslint-disable-next-line no-console
        console.log(`REDUCTION: compared=${compared} proposedSeen=${proposedSeen} maxLogADelta=${maxLogADelta.toExponential(2)}`);
        expect(compared).toBe(40);
        expect(proposedSeen).toBeGreaterThan(5);
        expect(maxLogADelta).toBeLessThan(1e-9);
    });

    test('SMOKE: gappy live chain never throws, valid histories, some accepts', async () => {
        const p = params(); let h = gappy();
        const opts: BmtrOpts = { realign: true, N: 1000, pendant: 'inherited', external: 'uniform', deferPendant: true };
        const rng = forkRng(mkLCG(999));
        let accepts = 0, proposed = 0;
        for (let it = 0; it < 100; it++) {
            const out = await batchReattachMTM(rng, h, p, BAND, expPrior, MAXLEN, opts);
            expect(Number.isNaN(out.logHR as number)).toBe(false);
            if (out.proposed) proposed++;
            if (out.accepted) { expect(isValidHistory(out.h_prime)).toBe(true); h = out.h_prime; accepts++; }
        }
        // eslint-disable-next-line no-console
        console.log(`SMOKE: proposed=${proposed} accepts=${accepts}`);
        expect(proposed).toBeGreaterThan(10);
        expect(accepts).toBeGreaterThan(0);
    });
});
