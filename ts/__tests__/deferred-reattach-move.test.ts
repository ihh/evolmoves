/**
 * M3b deferred-pendant MOVE (\secref{deferredpendant}) — reduction + smoke.
 *
 *  (1) ACCEPTANCE PARITY: the deferred move (Phase A: the midpoint-only scoring forward samples NO
 *      per-candidate pendant, so it does NOT share plain BMTR's rng stream — DB-equivalent, not
 *      bit-identical) targets the same π, so on a live chain its acceptance rate is comparable to plain
 *      BMTR's.  (The exact per-candidate WEIGHT identity is the separate deferred-reattach-weight-identity
 *      test, 1.4e-14; the correctness proof is the flux-DB gate _stat_db_deferred_reattach.)
 *
 *  (2) SMOKE: on a GAPPY fixture (multi-state-path pendants) the deferred move runs a live chain without
 *      throwing, proposes valid histories, and accepts a non-trivial fraction.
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
    async function acceptRate(deferP: boolean, seed: number, iters: number): Promise<number> {
        const p = params(); let h = ungapped();
        const opts: BmtrOpts = { realign: true, N: 1000, pendant: 'inherited', external: 'uniform', deferPendant: deferP };
        const rng = forkRng(mkLCG(seed)); let acc = 0;
        for (let it = 0; it < iters; it++) {
            const out = await batchReattachMTM(rng, h, p, BAND, expPrior, MAXLEN, opts);
            if (out.accepted) { h = out.h_prime; acc++; }
        }
        return acc / iters;
    }
    test('ACCEPTANCE PARITY: deferred vs plain BMTR comparable rate (same π)', async () => {
        const plainRate = await acceptRate(false, 111, 150);
        const deferRate = await acceptRate(true, 111, 150);
        // eslint-disable-next-line no-console
        console.log(`PARITY: plain=${(plainRate*100).toFixed(1)}% defer=${(deferRate*100).toFixed(1)}%`);
        expect(plainRate).toBeGreaterThan(0.1);
        expect(deferRate).toBeGreaterThan(0.1);
        // Both target π; rates are comparable (loose band — different rng streams, finite chain).
        expect(Math.abs(plainRate - deferRate)).toBeLessThan(0.25);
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
