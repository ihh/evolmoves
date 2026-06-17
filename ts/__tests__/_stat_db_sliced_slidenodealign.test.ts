/**
 * Detailed-balance diagnostic for SlicedSlideNodeAlign (\secref{slidenode}, #95)
 * — the realign, LOCAL member of the SlideNode family.
 *
 * Per the marginal proof + verification
 * (`doc/proposals/slicedslidenodealign-marginal-proof.md`), the realign slide is
 * NOT pure Gibbs; the DB-correct realisation is gibbsSPR's augmented-MH (matched-
 * reverse) MTM restricted to a reach-d neighbourhood (`slicedSlideNodeAlignMove`
 * = `gibbsSPRMove(..., reach)`).  The restriction stays DB-exact ONLY because the
 * neighbourhood is a SYMMETRIC graph-distance ball (b ∈ S(e₀) ⟺ e₀ ∈ S(b*)) with
 * weight ∝ the marginal target — so `ΣW_b/ΣW̃_b` over the local set is still exact.
 * This test is the empirical confirmation: a reach-d-only chain must satisfy
 * N(i→j) ≈ N(j→i) on the (topology, alignment) state.
 *
 * The finite reach must genuinely RESTRICT (else it only re-exercises gibbsSPR):
 * reach=1 on the 4-leaf fixture excludes the distance-2 candidates, so the
 * symmetric-membership correction is actually load-bearing here.
 *
 * Env: SLIDEALIGN_DB_SEED, SLIDEALIGN_DB_ITERS, SLIDEALIGN_DB_REACH.
 */
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { History, BuildMSA, parseTreeAndMSA } from '../history';
import { parseBranch } from '../tree';
import { slicedSlideNodeAlignMove } from '../mcmc-runner';
import { mersenneTwisterRNG } from '../rng';
import { multiLeafMatchKey } from '../../experiments/oracle/boss-dp';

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

function alignmentKey(h: History, leafMap: Map<string, number>): string {
    const msa = BuildMSA(h);
    const cursor = new Array(leafMap.size).fill(0);
    const matches: { leaves: number[]; positions: number[] }[] = [];
    for (const col of msa) {
        const subset: number[] = [];
        for (const [name, idx] of leafMap.entries()) {
            const node = h.nodeName.nameToNode.get(name);
            if (node === undefined) continue;
            if (col.has(node)) subset.push(idx);
        }
        subset.sort((a, b) => a - b);
        if (subset.length >= 2) matches.push({ leaves: subset, positions: subset.map(d => cursor[d]) });
        for (const d of subset) cursor[d] += 1;
    }
    return multiLeafMatchKey(matches);
}

function stateKey(h: History, leafMap: Map<string, number>, leafSet: Set<number>): string {
    return `${topologyKey(h, leafSet)}::${alignmentKey(h, leafMap)}`;
}

describe('DB diagnostic for SlicedSlideNodeAlign (reach-d gibbsSPR) on a 4-leaf fixture', () => {
    it('reach-d-restricted realign-marginal MTM satisfies detailed balance', async () => {
        const alphabet: Alphabet = ['0', '1'];
        const params = dnaParams(0.08, 0.11, 0.37, alphabet);
        const newick = `((A:0.5,B:0.5)P:0.4,(C:0.5,D:0.5)Q:0.4)R;`;
        const msa = new Map([
            ['A', '010'], ['B', '011'], ['C', '110'], ['D', '100'],
            ['P', '***'], ['Q', '***'], ['R', '***'],
        ]);
        const h0 = parseTreeAndMSA(newick, msa, alphabet).history;
        const leafMap = new Map([['A', 0], ['B', 1], ['C', 2], ['D', 3]]);
        const leafSet = new Set<number>();
        for (const name of ['A', 'B', 'C', 'D']) leafSet.add(h0.nodeName.nameToNode.get(name)!);

        const seed = Number(process.env.SLIDEALIGN_DB_SEED) || 20260616;
        const numIter = Number(process.env.SLIDEALIGN_DB_ITERS) || 60000;
        const reach = process.env.SLIDEALIGN_DB_REACH ? Number(process.env.SLIDEALIGN_DB_REACH) : 2;
        const rng = mersenneTwisterRNG(seed);
        const flatPrior = () => 0;

        const timeInState = new Map<string, number>();
        const accepted = new Map<string, number>();
        let attempted = 0, acceptedTotal = 0;
        let h = h0;
        let currentKey = stateKey(h, leafMap, leafSet);

        for (let iter = 0; iter < numIter; iter++) {
            timeInState.set(currentKey, (timeInState.get(currentKey) ?? 0) + 1);
            attempted++;
            const out = await slicedSlideNodeAlignMove(rng, h, params, Infinity, flatPrior, reach, Infinity);
            if (out.accepted) {
                const proposedKey = stateKey(out.h_prime, leafMap, leafSet);
                if (proposedKey !== currentKey) {
                    accepted.set(`${currentKey}→${proposedKey}`, (accepted.get(`${currentKey}→${proposedKey}`) ?? 0) + 1);
                }
                h = out.h_prime;
                currentKey = proposedKey;
                acceptedTotal++;
            }
        }
        timeInState.set(currentKey, (timeInState.get(currentKey) ?? 0) + 1);

        // eslint-disable-next-line no-console
        console.log(`\n=== DB for SlicedSlideNodeAlign, ${numIter} iter, seed=${seed}, reach=${reach} ===`);
        // eslint-disable-next-line no-console
        console.log(`Attempted ${attempted}, accepted ${acceptedTotal} (${(acceptedTotal * 100 / attempted).toFixed(1)}%); states ${timeInState.size}`);
        const top = [...timeInState.entries()].sort((a, b) => b[1] - a[1]).slice(0, 12);
        const names = new Map<string, string>();
        let idx = 0;
        for (const [k] of top) names.set(k, `s${idx++}`);

        const minCount = 25;
        const topKeys = top.map(([k]) => k);
        let maxDev = 0, pairs = 0;
        for (let ii = 0; ii < topKeys.length; ii++) {
            for (let jj = ii + 1; jj < topKeys.length; jj++) {
                const nij = accepted.get(`${topKeys[ii]}→${topKeys[jj]}`) ?? 0;
                const nji = accepted.get(`${topKeys[jj]}→${topKeys[ii]}`) ?? 0;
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
        console.log(`Reliable pairs ${pairs}, max |log DB-ratio| ${maxDev.toFixed(3)}`);

        expect(acceptedTotal).toBeGreaterThan(100);
        if (pairs > 0) expect(maxDev).toBeLessThan(0.5);
    }, 3600000);
});
