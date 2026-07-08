/**
 * BMTR (\secref{batchreattach}) Increment 7 — Mode-2 (dated) reduction anchors.
 *
 * The dated BMTR is the batched generalisation of the time-valid subtree-slide
 * (reattachMTM dated).  Two reductions pin it (both driven from the SAME rng stream):
 *  (1) N=1, external:'uniform'  ⇒ reduces to reattachMTM({K:1, dated, attach:'uniform'})
 *      = timeValidSlide.  Proposed h' BIT-identical; logA algebra-identical to float
 *      summation order (~1e-15; the |fwdSet|/|revSet| count Hastings that reattachMTM
 *      adds as logAttach is, in BMTR, the g≡1 normaliser fold −log|C| on each side).
 *  (2) A live dated chain (exhaustive uniform + subsampled carried) never throws and
 *      accepts — the wiring smoke for the dated candidate set + clock-rate wrapper.
 *
 * Fast-suite.  The dated flux DB gate is the separate _stat_db_batch_reattach_dated.
 */
import { reattachMTM, batchReattachMTM, BmtrOpts, ReattachOpts } from '../mcmc-runner';
import { forkRng } from '../rng';
import { parseTreeAndMSA, History } from '../history';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { DenseRateMatrix } from '../submat';
import { TKF92Params } from '../tkf';
import { Node, BranchKey } from '../tree';
import { StateSlot } from '../priors';
import { nodeTimesStateSlot, clockRatesStateSlot, rootStateSlot, deriveBranchLengths } from '../tree-state';
import { constantCoalescentTermFixedNe } from '../timetree/coalescent';
import { uclnClockTerm } from '../timetree/clocks';
import { isValidHistory } from '../history';

const dna: Alphabet = ['0', '1'];
function params(): TKF92Params {
    const m = new DenseRateMatrix(createDummyAlphabetMapping(dna));
    for (let i = 0; i < 2; i++) for (let j = 0; j < 2; j++) if (i !== j) m.setRate(i, j, 0.5);
    m.setNegativeDiagonal();
    return { sub: m, indel: { lambda: 0.08, mu: 0.11, r: 0.37 } };
}
const M = 0.0, sigma = 0.4;
function mode2Fixture(): { h0: History; extra: Map<string, StateSlot>; terms: any[] } {
    const hp = parseTreeAndMSA('((A:0.5,B:0.5)Pp:0.4,(C:0.5,D:0.5)Qq:0.4)Rr;', new Map([
        ['A', '010'], ['B', '011'], ['C', '110'], ['D', '100'], ['Pp', '***'], ['Qq', '***'], ['Rr', '***'],
    ]), dna).history;
    const id = (n: string): Node => hp.nodeName.nameToNode.get(n)!;
    const [A, B, C, D, P, Q, R] = ['A', 'B', 'C', 'D', 'Pp', 'Qq', 'Rr'].map(id);
    const terms = [constantCoalescentTermFixedNe(0.8), uclnClockTerm({ logMean: M, logSd: sigma })];
    const nt = new Map<Node, number>([[A, 0], [B, 0], [C, 0], [D, 0], [P, 0.5], [Q, 0.6], [R, 1.0]]);
    const cr = new Map<BranchKey, number>(); for (const bk of hp.tree) cr.set(bk, 1.0);
    const extra = new Map<string, StateSlot>([
        ['tree.nodeTimes', nodeTimesStateSlot(nt)], ['tree.clockRates', clockRatesStateSlot(cr)], ['tree.root', rootStateSlot(R)],
    ]);
    const h0: History = { ...hp, branchLength: deriveBranchLengths(extra, hp.tree) };
    return { h0, extra, terms };
}
function mkLCG(seed: number): () => number { let s = (seed >>> 0) || 1; return () => { s = (1103515245 * s + 12345) >>> 0; return s / 0x100000000; }; }
function blHex(h: History): string {
    const f = (x: number): string => { const b = new ArrayBuffer(8); new Float64Array(b)[0] = x; const u = new Uint8Array(b); let s = ''; for (let i = 0; i < 8; i++) s += u[i].toString(16).padStart(2, '0'); return s; };
    return [...h.branchLength.entries()].sort((a, b) => a[0] - b[0]).map(([b, l]) => `${b}:${f(l)}`).join(',');
}

const DATED = { ucln: { logMean: M, logSd: sigma }, reach: Infinity };

describe('BMTR dated N=1 uniform reduces to reattachMTM dated (timeValidSlide)', () => {
    test('proposed h\' bit-identical; logA algebra-identical (~1e-15)', async () => {
        const p = params(); const { h0, extra, terms } = mode2Fixture();
        const rmOpts: ReattachOpts = { realign: true, K: 1, pendant: 'inherited', attach: 'uniform', dated: DATED };
        const bmOpts: BmtrOpts = { realign: true, N: 1, pendant: 'inherited', external: 'uniform', dated: DATED };
        let proposedSeen = 0, maxLogADelta = 0;
        for (let seed = 1; seed <= 40; seed++) {
            const rm = await reattachMTM(forkRng(mkLCG(seed * 2654435761)), h0, p, Infinity, () => 0, Infinity, rmOpts, extra, terms);
            const bm = await batchReattachMTM(forkRng(mkLCG(seed * 2654435761)), h0, p, Infinity, () => 0, Infinity, bmOpts, extra, terms);
            expect(bm.proposed === undefined).toBe(rm.proposed === undefined);
            if (bm.proposed && rm.proposed) { expect(blHex(bm.proposed)).toBe(blHex(rm.proposed)); proposedSeen++; }
            if (rm.logHR !== undefined && bm.logHR !== undefined) {
                maxLogADelta = Math.max(maxLogADelta, Math.abs((rm.logHR as number) - (bm.logHR as number)));
            }
        }
        expect(proposedSeen).toBeGreaterThan(10);
        expect(maxLogADelta).toBeLessThan(1e-11);
    });
});

describe('BMTR dated smoke — live chain never throws', () => {
    test('exhaustive uniform + subsampled carried run clean and accept', async () => {
        const p = params(); let { h0, extra, terms } = mode2Fixture();
        const configs: BmtrOpts[] = [
            { realign: true, N: 1000, pendant: 'inherited', external: 'uniform', dated: DATED },
            { realign: true, N: 2, pendant: 'inherited', external: 'carried', beta: 0.1, dated: DATED },
        ];
        for (const opts of configs) {
            let h = h0, ex = extra, accepts = 0;
            const rng = forkRng(mkLCG(777));
            for (let it = 0; it < 120; it++) {
                const out = await batchReattachMTM(rng, h, p, Infinity, () => 0, Infinity, opts, ex, terms);
                expect(Number.isNaN(out.logHR ?? 0)).toBe(false);
                if (out.accepted) { accepts++; expect(isValidHistory(out.h_prime)).toBe(true); h = out.h_prime; ex = out.proposedExtra!; }
            }
            expect(accepts).toBeGreaterThan(0);
        }
    });
});
