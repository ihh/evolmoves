/**
 * Detailed-balance diagnostic for SlicedSlideNode (\secref{slidenode}, #94).
 *
 * SlicedSlideNode is the FIXED-MSA, sliced (Gibbs) SlideNode: prune pendant x at
 * node m, then jointly slice-sample (branch of T', offset δ) from the conditional
 * via sliceSampleMulti — one sheet per branch of T' (reach = ∞, so the sheet set
 * is a function of T' alone → DB-exact, no Hastings term).  The scorer is the
 * carried-MSA rescore (no Forward).
 *
 * It is pure Gibbs (every iteration resamples x's attachment), so it changes the
 * tree but NOT the alignment columns → key on topology.  At stationarity the
 * topology flux must balance: N(i→j) ≈ N(j→i).  A bug in the fixed-MSA graft
 * (wrong projection, home-branch alignment, or offset geometry) would skew the
 * topology dwell times.  4-leaf fixture (≥2 candidate branches → real flips).
 *
 * Env: SLICED_DB_SEED, SLICED_DB_ITERS, SLICED_DB_NSAMP.
 */
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { History, parseTreeAndMSA } from '../history';
import { parseBranch } from '../tree';
import { slicedSlideNodeMove } from '../mcmc-runner';
import { mersenneTwisterRNG } from '../rng';

function dnaParams(lambda: number, mu: number, r: number, alphabet: Alphabet): TKF92Params {
    const mapping = createDummyAlphabetMapping(alphabet);
    const k = alphabet.length;
    const Q = new DenseRateMatrix(mapping);
    for (let i = 0; i < k; i++) for (let j = 0; j < k; j++) if (i !== j) Q.setRate(i, j, 1 / k);
    Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda, mu, r } };
}

function collectLeavesViaDFS(h: History, start: number, blocked: number, leafSet: Set<number>): Set<number> {
    const result = new Set<number>();
    const visited = new Set<number>([blocked]);
    const stack = [start];
    while (stack.length > 0) {
        const node = stack.pop()!;
        if (visited.has(node)) continue;
        visited.add(node);
        if (leafSet.has(node)) result.add(node);
        for (const bk of h.tree) {
            const [a, b] = parseBranch(bk);
            if (a === node && !visited.has(b)) stack.push(b);
            if (b === node && !visited.has(a)) stack.push(a);
        }
    }
    return result;
}

function topologyKey(h: History, leafSet: Set<number>): string {
    const bips: string[] = [];
    for (const bk of h.tree) {
        const [a, b] = parseBranch(bk);
        const la = [...collectLeavesViaDFS(h, a, b, leafSet)].sort((p, q) => p - q).join(',');
        const lb = [...collectLeavesViaDFS(h, b, a, leafSet)].sort((p, q) => p - q).join(',');
        bips.push(la < lb ? `${la}|${lb}` : `${lb}|${la}`);
    }
    bips.sort();
    return bips.join(';');
}

describe('DB diagnostic for SlicedSlideNode on a 4-leaf fixture', () => {
    it('SlicedSlideNode-only Gibbs chain satisfies topology detailed balance', () => {
        const alphabet: Alphabet = ['0', '1'];
        const params = dnaParams(0.08, 0.11, 0.37, alphabet);
        const newick = `((A:0.5,B:0.5)P:0.4,(C:0.5,D:0.5)Q:0.4)R;`;
        const msa = new Map([
            ['A', '010'], ['B', '011'], ['C', '110'], ['D', '100'],
            ['P', '***'], ['Q', '***'], ['R', '***'],
        ]);
        const h0 = parseTreeAndMSA(newick, msa, alphabet).history;
        const leafSet = new Set<number>();
        for (const name of ['A', 'B', 'C', 'D']) leafSet.add(h0.nodeName.nameToNode.get(name)!);

        const seed = Number(process.env.SLICED_DB_SEED) || 20260616;
        const numIter = Number(process.env.SLICED_DB_ITERS) || 30000;
        const nsamp = Number(process.env.SLICED_DB_NSAMP) || 128;
        const rng = mersenneTwisterRNG(seed);
        const flatPrior = () => 0;

        const timeInState = new Map<string, number>();
        const trans = new Map<string, number>();
        let h = h0;
        let currentKey = topologyKey(h, leafSet);
        let moves = 0;

        for (let iter = 0; iter < numIter; iter++) {
            timeInState.set(currentKey, (timeInState.get(currentKey) ?? 0) + 1);
            const out = slicedSlideNodeMove(rng, h, params, flatPrior, 0.5, 10, nsamp);
            if (!out.accepted) continue;
            const proposedKey = topologyKey(out.h_prime, leafSet);
            if (proposedKey !== currentKey) {
                trans.set(`${currentKey}→${proposedKey}`, (trans.get(`${currentKey}→${proposedKey}`) ?? 0) + 1);
                moves++;
            }
            h = out.h_prime;
            currentKey = proposedKey;
        }
        timeInState.set(currentKey, (timeInState.get(currentKey) ?? 0) + 1);

        // eslint-disable-next-line no-console
        console.log(`\n=== DB for SlicedSlideNode, ${numIter} iter, seed=${seed}, nsamp=${nsamp} ===`);
        // eslint-disable-next-line no-console
        console.log(`Topology-changing moves: ${moves}; distinct topologies: ${timeInState.size}`);
        const top = [...timeInState.entries()].sort((a, b) => b[1] - a[1]).slice(0, 8);
        const names = new Map<string, string>();
        let idx = 0;
        for (const [k, n] of top) {
            names.set(k, `s${idx++}`);
            // eslint-disable-next-line no-console
            console.log(`  s${idx - 1} (visit ${n}, π=${(n / numIter).toFixed(3)}): ${k.slice(0, 50)}`);
        }

        const minCount = 25;
        const topKeys = top.map(([k]) => k);
        let maxDev = 0, pairs = 0;
        for (let ii = 0; ii < topKeys.length; ii++) {
            for (let jj = ii + 1; jj < topKeys.length; jj++) {
                const nij = trans.get(`${topKeys[ii]}→${topKeys[jj]}`) ?? 0;
                const nji = trans.get(`${topKeys[jj]}→${topKeys[ii]}`) ?? 0;
                if (nij >= minCount && nji >= minCount) {
                    const dev = Math.abs(Math.log(nij / nji));
                    maxDev = Math.max(maxDev, dev);
                    pairs++;
                    // eslint-disable-next-line no-console
                    console.log(`  ${names.get(topKeys[ii])} ↔ ${names.get(topKeys[jj])}: N=${nij}/${nji}, |log|=${dev.toFixed(3)}`);
                }
            }
        }
        // eslint-disable-next-line no-console
        console.log(`Reliable pairs: ${pairs}, max |log DB-ratio|: ${maxDev.toFixed(3)}`);

        expect(moves).toBeGreaterThan(100);
        if (pairs > 0) expect(maxDev).toBeLessThan(0.5);
    }, 3600000);
});
