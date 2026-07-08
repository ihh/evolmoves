/**
 * Detailed-balance gates for batchReattachMTM (BMTR, \secref{batchreattach}) — Mode 2 (dated).
 *
 * The dated flux-balance methodology of _stat_db_timevalid_slide: lump states into
 * (topology, alignment) cells, verify N(i→j) ≈ N(j→i) for accepted between-cell transitions
 * under the genuine Mode-2 target (fixed-Ne coalescent × UCLN clock).  BMTR dated is the
 * batched product-space generalisation of the time-valid slide; these gates isolate its new
 * bookkeeping (the multi-edge trial set + the external-proposal g-normaliser fold).
 *
 * Gate 1 — EXHAUSTIVE uniform (N≫|B_valid|): the pure product-space dated MTM, g inert.
 * Gate 2 — SUBSAMPLED carried (N=2, β=0.1): the importance path — g folded into logQ over
 *   the time-valid edge set.
 *
 * The N=1→timeValidSlide + N=1-carried reductions are pinned fast in
 * batch-reattach-dated-reduction.test.ts.
 */
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { History, BuildMSA, parseTreeAndMSA } from '../history';
import { parseBranch, Node, BranchKey } from '../tree';
import { StateSlot } from '../priors';
import { nodeTimesStateSlot, clockRatesStateSlot, rootStateSlot, deriveBranchLengths } from '../tree-state';
import { batchReattachMTM, BmtrOpts } from '../mcmc-runner';
import { constantCoalescentTermFixedNe } from '../timetree/coalescent';
import { uclnClockTerm } from '../timetree/clocks';
import { mersenneTwisterRNG, forkRng } from '../rng';

function dnaParams(lambda: number, mu: number, r: number, alphabet: Alphabet): TKF92Params {
    const mapping = createDummyAlphabetMapping(alphabet);
    const k = alphabet.length;
    const Q = new DenseRateMatrix(mapping);
    for (let i = 0; i < k; i++) for (let j = 0; j < k; j++) if (i !== j) Q.setRate(i, j, 1 / k);
    Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda, mu, r } };
}
function collectLeavesViaDFS(h: History, start: number, blocked: number, leafSet: Set<number>): Set<number> {
    const result = new Set<number>(); const visited = new Set<number>([blocked]); const stack = [start];
    while (stack.length > 0) {
        const node = stack.pop()!; if (visited.has(node)) continue; visited.add(node);
        if (leafSet.has(node)) result.add(node);
        for (const bk of h.tree) { const [a, b] = parseBranch(bk);
            if (a === node && !visited.has(b)) stack.push(b); if (b === node && !visited.has(a)) stack.push(a); }
    }
    return result;
}
function topologyKey(h: History, leafSet: Set<number>): string {
    const bips: string[] = [];
    for (const bk of h.tree) { const [a, b] = parseBranch(bk);
        const la = [...collectLeavesViaDFS(h, a, b, leafSet)].sort((p, q) => p - q).join(',');
        const lb = [...collectLeavesViaDFS(h, b, a, leafSet)].sort((p, q) => p - q).join(',');
        bips.push(la < lb ? `${la}|${lb}` : `${lb}|${la}`); }
    bips.sort(); return bips.join(';');
}
function alignmentKey(h: History, leafSet: Set<number>): string {
    const msa = BuildMSA(h); const cols: string[] = [];
    for (const col of msa) {
        const present = [...col].filter(([node]) => leafSet.has(node)).map(([node]) => node).sort((p, q) => p - q);
        if (present.length > 0) cols.push(present.join(','));
    }
    return cols.join(';');
}

const alphabet: Alphabet = ['0', '1'];
const params = dnaParams(0.08, 0.11, 0.37, alphabet);
const M = 0.0, sigma = 0.4;
function makeFixture() {
    const hp = parseTreeAndMSA('((A:0.5,B:0.5)P:0.4,(C:0.5,D:0.5)Q:0.4)R;', new Map([
        ['A', '010'], ['B', '011'], ['C', '110'], ['D', '100'], ['P', '***'], ['Q', '***'], ['R', '***'],
    ]), alphabet).history;
    const id = (nm: string): Node => hp.nodeName.nameToNode.get(nm)!;
    const [A, B, C, D, P, Q, R] = ['A', 'B', 'C', 'D', 'P', 'Q', 'R'].map(id);
    const leafSet = new Set<number>([A, B, C, D]);
    const terms = [constantCoalescentTermFixedNe(0.8), uclnClockTerm({ logMean: M, logSd: sigma })];
    const nt = new Map<Node, number>([[A, 0], [B, 0], [C, 0], [D, 0], [P, 0.5], [Q, 0.6], [R, 1.0]]);
    const cr = new Map<BranchKey, number>(); for (const bk of hp.tree) cr.set(bk, 1.0);
    const extra0 = new Map<string, StateSlot>([
        ['tree.nodeTimes', nodeTimesStateSlot(nt)], ['tree.clockRates', clockRatesStateSlot(cr)], ['tree.root', rootStateSlot(R)],
    ]);
    const h0: History = { ...hp, branchLength: deriveBranchLengths(extra0, hp.tree) };
    return { h0, extra0, leafSet, terms };
}

async function runDB(opts: BmtrOpts, seed: number, numIter: number) {
    const { h0, extra0, leafSet, terms } = makeFixture();
    const rng = mersenneTwisterRNG(seed);
    const timeInState = new Map<string, number>();
    const accepted = new Map<string, number>();
    let attempted = 0, acceptedTotal = 0;
    let h = h0, extra = extra0;
    const cellKey = (hh: History): string => `${topologyKey(hh, leafSet)}::${alignmentKey(hh, leafSet)}`;
    let currentKey = cellKey(h);
    for (let iter = 0; iter < numIter; iter++) {
        timeInState.set(currentKey, (timeInState.get(currentKey) ?? 0) + 1);
        attempted++;
        const out = await batchReattachMTM(forkRng(rng), h, params, Infinity, () => 0, Infinity, opts, extra, terms);
        if (out.accepted) {
            const proposedKey = cellKey(out.h_prime);
            if (proposedKey !== currentKey) accepted.set(`${currentKey}→${proposedKey}`, (accepted.get(`${currentKey}→${proposedKey}`) ?? 0) + 1);
            h = out.h_prime; extra = out.proposedExtra!; currentKey = proposedKey; acceptedTotal++;
        }
    }
    const top = [...timeInState.entries()].sort((a, b) => b[1] - a[1]).slice(0, 14).map(([k]) => k);
    const dbRatios: { nij: number; nji: number }[] = [];
    for (let ii = 0; ii < top.length; ii++) for (let jj = ii + 1; jj < top.length; jj++) {
        const nij = accepted.get(`${top[ii]}→${top[jj]}`) ?? 0;
        const nji = accepted.get(`${top[jj]}→${top[ii]}`) ?? 0;
        if (nij >= 25 && nji >= 25) dbRatios.push({ nij, nji });
    }
    const maxDev = dbRatios.reduce((m, d) => Math.max(m, Math.abs(Math.log(d.nij / d.nji))), 0);
    return { attempted, acceptedTotal, distinctStates: timeInState.size, dbPairs: dbRatios.length, maxDev };
}

describe('batchReattachMTM dated detailed-balance gates (BMTR Mode-2)', () => {
    const seed = Number(process.env.BMTR_DATED_DB_SEED) || 20260707;
    const numIter = Number(process.env.BMTR_DATED_DB_ITERS) || 120000;
    const DATED = { ucln: { logMean: M, logSd: sigma }, reach: Infinity };

    it('Gate 1 — EXHAUSTIVE uniform (pure product-space dated MTM)', async () => {
        const opts: BmtrOpts = { realign: true, N: 1000, pendant: 'inherited', external: 'uniform', dated: DATED };
        const res = await runDB(opts, seed, numIter);
        // eslint-disable-next-line no-console
        console.log(`\n=== BMTR dated exhaustive uniform: accept ${(res.acceptedTotal*100/Math.max(res.attempted,1)).toFixed(1)}% states=${res.distinctStates} pairs=${res.dbPairs} maxDev=${res.maxDev.toFixed(3)} ===`);
        expect(res.acceptedTotal).toBeGreaterThan(100);
        expect(res.dbPairs).toBeGreaterThan(0);
        expect(res.maxDev).toBeLessThan(0.5);
    }, 3600000);

    it('Gate 2 — SUBSAMPLED carried (N=2, β=0.1, g-normaliser fold over B_valid)', async () => {
        const opts: BmtrOpts = { realign: true, N: 2, pendant: 'inherited', external: 'carried', beta: 0.1, dated: DATED };
        const res = await runDB(opts, seed, numIter);
        // eslint-disable-next-line no-console
        console.log(`\n=== BMTR dated subsampled carried: accept ${(res.acceptedTotal*100/Math.max(res.attempted,1)).toFixed(1)}% states=${res.distinctStates} pairs=${res.dbPairs} maxDev=${res.maxDev.toFixed(3)} ===`);
        expect(res.acceptedTotal).toBeGreaterThan(100);
        expect(res.dbPairs).toBeGreaterThan(0);
        expect(res.maxDev).toBeLessThan(0.5);
    }, 3600000);
});
