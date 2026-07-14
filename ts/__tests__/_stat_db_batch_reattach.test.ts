/**
 * Detailed-balance gates for batchReattachMTM (BMTR, \secref{batchreattach}) — Mode 1.
 *
 * Same model-independent flux check as _stat_db_reattach_mtm (flux(i→j) ≈ flux(j→i) at
 * stationarity, on the lumped (topology, alignment) state), same NON-DEGENERATE fixture
 * (divergent length-5 sequences, high indel ⇒ path-lifts frequently < 1, the regime that
 * exercises the w_z augmented-target product-lift).  BMTR reuses reattachMTM's per-candidate
 * weight, so these gates isolate the NEW bookkeeping: the product-space trial set + the
 * external-proposal g-normaliser fold in the subsampled regime.
 *
 * Gate 1 — EXHAUSTIVE uniform (N≫|C|): the pure product-space MTM, g inert (the
 *   g-uniform-exhaustive reduction).  Flat prior, inherited pendant.
 * Gate 2 — SUBSAMPLED carried (N=2<|C|, β=0.1): the importance path — g folded into logQ,
 *   the DB-critical Z_g(H')/Z_g(H) bookkeeping.  Flat prior, inherited pendant.
 * Gate 3 — SUBSAMPLED carried, proper Exp prior + resampled pendant: the full weight path.
 * Gate 4 — SUBSAMPLED uniform (N=2): g≡1, so the normaliser fold is log|C| on each side —
 *   a non-trivial cancellation that must still be flux-balanced.
 *
 * Flux DB is REVERSIBILITY (blind to a selection-potential reweight, memory
 * flux-db-blind-to-selection-potential); the β>0 SELECTION correctness is inherited from
 * the N=1→reattachMTM(likelihood) reduction (batch-reattach-reduction.test.ts) + the shared
 * scoreG code, and the exact-posterior topology calibration.
 */
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { History, BuildMSA, parseTreeAndMSA } from '../history';
import { parseBranch } from '../tree';
import { batchReattachMTM, BmtrOpts } from '../mcmc-runner';
import { mersenneTwisterRNG, forkRng } from '../rng';
import { multiLeafMatchKey } from '../../experiments/oracle/boss-dp';

function dnaParams(lambda: number, mu: number, r: number, alphabet: Alphabet): TKF92Params {
    const mapping = createDummyAlphabetMapping(alphabet);
    const kk = alphabet.length;
    const Q = new DenseRateMatrix(mapping);
    for (let a = 0; a < kk; a++) for (let b = 0; b < kk; b++) if (a !== b) Q.setRate(a, b, 1 / kk);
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
function alignmentKey(h: History, leafMap: Map<string, number>): string {
    const msa = BuildMSA(h); const cursor = new Array(leafMap.size).fill(0);
    const matches: { leaves: number[]; positions: number[] }[] = [];
    for (const col of msa) { const subset: number[] = [];
        for (const [name, idx] of leafMap.entries()) { const node = h.nodeName.nameToNode.get(name);
            if (node !== undefined && col.has(node)) subset.push(idx); }
        subset.sort((a, b) => a - b);
        if (subset.length >= 2) matches.push({ leaves: subset, positions: subset.map(d => cursor[d]) });
        for (const d of subset) cursor[d] += 1; }
    return multiLeafMatchKey(matches);
}
function stateKey(h: History, leafMap: Map<string, number>, leafSet: Set<number>): string {
    return `${topologyKey(h, leafSet)}::${alignmentKey(h, leafMap)}`;
}

const alphabet: Alphabet = ['0', '1'];
const params = dnaParams(0.25, 0.30, 0.5, alphabet);
function makeH0(): History {
    return parseTreeAndMSA('((A:0.4,B:0.4)P:0.3,(C:0.4,D:0.4)Q:0.3)R;', new Map([
        ['A', '01010'], ['B', '10101'], ['C', '00110'], ['D', '11001'],
        ['P', '*****'], ['Q', '*****'], ['R', '*****'],
    ]), alphabet).history;
}
const leafMap = new Map([['A', 0], ['B', 1], ['C', 2], ['D', 3]]);

async function runDB(opts: BmtrOpts, prior: (h: History) => number, seed: number, numIter: number) {
    const h0 = makeH0();
    const leafSet = new Set<number>();
    for (const name of ['A', 'B', 'C', 'D']) leafSet.add(h0.nodeName.nameToNode.get(name)!);
    const rng = mersenneTwisterRNG(seed);
    const timeInState = new Map<string, number>();
    const accepted = new Map<string, number>();
    let attempted = 0, acceptedTotal = 0;
    let h = h0; let currentKey = stateKey(h, leafMap, leafSet);
    for (let iter = 0; iter < numIter; iter++) {
        timeInState.set(currentKey, (timeInState.get(currentKey) ?? 0) + 1);
        attempted++;
        const out = await batchReattachMTM(forkRng(rng), h, params, Infinity, prior, Infinity, opts);
        if (out.accepted) {
            const proposedKey = stateKey(out.h_prime, leafMap, leafSet);
            accepted.set(`${currentKey}→${proposedKey}`, (accepted.get(`${currentKey}→${proposedKey}`) ?? 0) + 1);
            h = out.h_prime; currentKey = proposedKey; acceptedTotal++;
        }
    }
    timeInState.set(currentKey, (timeInState.get(currentKey) ?? 0) + 1);
    const top = [...timeInState.entries()].sort((a, b) => b[1] - a[1]).slice(0, 12).map(([key]) => key);
    const dbRatios: { nij: number; nji: number; ratio: number }[] = [];
    for (let ii = 0; ii < top.length; ii++) for (let jj = ii + 1; jj < top.length; jj++) {
        const nij = accepted.get(`${top[ii]}→${top[jj]}`) ?? 0;
        const nji = accepted.get(`${top[jj]}→${top[ii]}`) ?? 0;
        if (nij >= 30 && nji >= 30) dbRatios.push({ nij, nji, ratio: nij / Math.max(nji, 1) });
    }
    const maxDev = dbRatios.reduce((m, d) => Math.max(m, Math.abs(Math.log(d.ratio))), 0);
    return { attempted, acceptedTotal, distinctStates: timeInState.size, dbPairs: dbRatios.length, maxDev };
}

describe('batchReattachMTM detailed-balance gates (BMTR, w_z weight, \\pgamtm)', () => {
    const seed = Number(process.env.BMTR_DB_SEED) || 20260707;
    const numIter = Number(process.env.BMTR_DB_ITERS) || 80000;

    it('Gate 1 — EXHAUSTIVE uniform (pure product-space MTM), flat prior', async () => {
        const opts: BmtrOpts = { realign: true, N: 1000, pendant: 'inherited', external: 'uniform' };
        const res = await runDB(opts, () => 0, seed, numIter);
        // eslint-disable-next-line no-console
        console.log(`\n=== BMTR exhaustive uniform: accept ${(res.acceptedTotal*100/Math.max(res.attempted,1)).toFixed(1)}% states=${res.distinctStates} pairs=${res.dbPairs} maxDev=${res.maxDev.toFixed(3)} ===`);
        expect(res.acceptedTotal).toBeGreaterThan(100);
        if (res.dbPairs > 0) expect(res.maxDev).toBeLessThan(0.5);
    }, 3600000);

    it('Gate 2 — SUBSAMPLED carried (N=2, β=0.1, g-normaliser fold), flat prior', async () => {
        const opts: BmtrOpts = { realign: true, N: 2, pendant: 'inherited', external: 'carried', beta: 0.1 };
        const res = await runDB(opts, () => 0, seed, numIter);
        // eslint-disable-next-line no-console
        console.log(`\n=== BMTR subsampled carried β0.1: accept ${(res.acceptedTotal*100/Math.max(res.attempted,1)).toFixed(1)}% states=${res.distinctStates} pairs=${res.dbPairs} maxDev=${res.maxDev.toFixed(3)} ===`);
        expect(res.acceptedTotal).toBeGreaterThan(100);
        if (res.dbPairs > 0) expect(res.maxDev).toBeLessThan(0.5);
    }, 3600000);

    it('Gate 3 — SUBSAMPLED carried, proper Exp prior + resampled pendant', async () => {
        const priorRate = 2.0;
        const prior = (h: History): number => {
            let s = 0; for (const bk of h.tree) s += Math.log(priorRate) - priorRate * h.branchLength.get(bk)!;
            return s;
        };
        const opts: BmtrOpts = { realign: true, N: 2, pendant: { sigma: 1.0 }, external: 'carried', beta: 0.1 };
        const res = await runDB(opts, prior, seed, numIter);
        // eslint-disable-next-line no-console
        console.log(`\n=== BMTR subsampled carried resample: accept ${(res.acceptedTotal*100/Math.max(res.attempted,1)).toFixed(1)}% states=${res.distinctStates} pairs=${res.dbPairs} maxDev=${res.maxDev.toFixed(3)} ===`);
        expect(res.acceptedTotal).toBeGreaterThan(100);
        if (res.dbPairs > 0) expect(res.maxDev).toBeLessThan(0.5);
    }, 3600000);

    it('Gate 4 — SUBSAMPLED uniform (N=2, g≡1 normaliser fold), flat prior', async () => {
        const opts: BmtrOpts = { realign: true, N: 2, pendant: 'inherited', external: 'uniform' };
        const res = await runDB(opts, () => 0, seed, numIter);
        // eslint-disable-next-line no-console
        console.log(`\n=== BMTR subsampled uniform: accept ${(res.acceptedTotal*100/Math.max(res.attempted,1)).toFixed(1)}% states=${res.distinctStates} pairs=${res.dbPairs} maxDev=${res.maxDev.toFixed(3)} ===`);
        expect(res.acceptedTotal).toBeGreaterThan(100);
        if (res.dbPairs > 0) expect(res.maxDev).toBeLessThan(0.5);
    }, 3600000);
});
