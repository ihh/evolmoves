/**
 * Detailed-balance (MTM-exactness) diagnostic for GibbsSPR (\secref{gibbsspr}).
 *
 * GibbsSPR is a multiple-try Metropolis prune-and-regraft: prune subtree x at j,
 * score reattachment to every branch of the reduced tree, sample the destination
 * ∝ posterior weight, accept with A = min(1, ΣW_b / ΣW̃_b) against a reference set
 * (home branch = the present state).  The weight is the committed PGA forward
 * half-weight, which the keystone diagnostic showed is the EXACT alignment-marginal.
 *
 * Model-independent DB check at stationarity:  N(i→j accepted) ≈ N(j→i accepted)
 * for any state pair (i, j), where a state = (tree topology, MSA alignment cell).
 *
 * Uses a 4-leaf fixture so the reduced tree has ≥2 candidate branches — i.e. real
 * topology moves (the 3-leaf fixture would give |B'|=1, a degenerate single-candidate
 * MTM).  Flat prior (matching `_stat_db_prunegraftalign`); the target is the TKF92
 * likelihood and DB is checked on the (topology, alignment) marginal.
 */
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { History, BuildMSA, parseTreeAndMSA } from '../history';
import { parseBranch } from '../tree';
import { gibbsSPRMove } from '../mcmc-runner';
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
    // GIBBS_DB_TOPO_ONLY: key on topology ALONE (small state space → reliable pairs even
    // on the alignment-ambiguous fixture).  A systematic error in the home stay weight
    // biases topology dwell times, so topology-marginal DB still detects it.
    if (process.env.GIBBS_DB_TOPO_ONLY === '1') return topologyKey(h, leafSet);
    return `${topologyKey(h, leafSet)}::${alignmentKey(h, leafMap)}`;
}

describe('DB diagnostic for GibbsSPR on a 4-leaf fixture', () => {
    it('GibbsSPR-only chain satisfies detailed balance at top transition pairs', async () => {
        const alphabet: Alphabet = ['0', '1'];
        // GIBBS_DB_AMBIG: an alignment-AMBIGUOUS fixture — varied leaf lengths + high
        // indel rate + low fragment-extension → the per-branch alignments around j are
        // genuinely uncertain, so the home stay weight's SplitAndAlignProb term (h_2 in
        // gibbsHomeWeight) is materially non-zero.  The default length-3, near-identical
        // fixture leaves that term ~0, so it does NOT discriminate whether the term
        // belongs; this one does.
        const ambig = process.env.GIBBS_DB_AMBIG === '1';
        const params = ambig ? dnaParams(0.25, 0.30, 0.1, alphabet) : dnaParams(0.08, 0.11, 0.37, alphabet);
        const newick = `((A:0.5,B:0.5)P:0.4,(C:0.5,D:0.5)Q:0.4)R;`;
        const msa = ambig
            ? new Map([['A', '01101'], ['B', '0-101'], ['C', '011-0'], ['D', '0--01'],
                       ['P', '*****'], ['Q', '*****'], ['R', '*****']])
            : new Map([['A', '010'], ['B', '011'], ['C', '110'], ['D', '100'],
                       ['P', '***'], ['Q', '***'], ['R', '***']]);
        const h0 = parseTreeAndMSA(newick, msa, alphabet).history;
        const leafMap = new Map([['A', 0], ['B', 1], ['C', 2], ['D', 3]]);
        const leafSet = new Set<number>();
        for (const name of ['A', 'B', 'C', 'D']) leafSet.add(h0.nodeName.nameToNode.get(name)!);

        const seed = Number(process.env.GIBBS_DB_SEED) || 20260616;
        const numIter = Number(process.env.GIBBS_DB_ITERS) || 60000;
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
            const outcome = await gibbsSPRMove(rng, h, params, Infinity, flatPrior, Infinity);
            if (outcome.accepted) {
                const proposedKey = stateKey(outcome.h_prime, leafMap, leafSet);
                const transKey = `${currentKey}→${proposedKey}`;
                accepted.set(transKey, (accepted.get(transKey) ?? 0) + 1);
                h = outcome.h_prime;
                currentKey = proposedKey;
                acceptedTotal++;
            }
        }
        timeInState.set(currentKey, (timeInState.get(currentKey) ?? 0) + 1);

        // eslint-disable-next-line no-console
        console.log(`\n=== DB diagnostic for GibbsSPR, ${numIter} iter, seed=${seed} ===`);
        // eslint-disable-next-line no-console
        console.log(`Attempted: ${attempted}, accepted: ${acceptedTotal} (${(acceptedTotal * 100 / Math.max(attempted, 1)).toFixed(1)}%)`);
        // eslint-disable-next-line no-console
        console.log(`Distinct (topology, alignment) states visited: ${timeInState.size}`);

        const top = [...timeInState.entries()].sort((a, b) => b[1] - a[1]).slice(0, 12);
        const stateNames = new Map<string, string>();
        let idx = 0;
        for (const [key, n] of top) {
            const name = `s${idx++}`;
            stateNames.set(key, name);
            const topo = key.split('::')[0];
            // eslint-disable-next-line no-console
            console.log(`  ${name} (visit ${n}, π_emp=${(n / numIter).toFixed(4)}): topo=${topo.slice(0, 50)}`);
        }

        const minCount = 25;
        const dbRatios: Array<{ i: string; j: string; nij: number; nji: number; ratio: number }> = [];
        const topKeys = top.map(([k]) => k);
        for (let ii = 0; ii < topKeys.length; ii++) {
            for (let jj = ii + 1; jj < topKeys.length; jj++) {
                const nij = accepted.get(`${topKeys[ii]}→${topKeys[jj]}`) ?? 0;
                const nji = accepted.get(`${topKeys[jj]}→${topKeys[ii]}`) ?? 0;
                if (nij >= minCount && nji >= minCount) {
                    dbRatios.push({
                        i: stateNames.get(topKeys[ii])!, j: stateNames.get(topKeys[jj])!,
                        nij, nji, ratio: nij / Math.max(nji, 1),
                    });
                }
            }
        }
        // eslint-disable-next-line no-console
        console.log(`\nReliable DB pairs (≥${minCount} each direction): ${dbRatios.length}`);
        for (const d of dbRatios.sort((a, b) => (b.nij + b.nji) - (a.nij + a.nji))) {
            // eslint-disable-next-line no-console
            console.log(`  ${d.i} ↔ ${d.j}: N(i→j)=${d.nij}, N(j→i)=${d.nji}, ratio=${d.ratio.toFixed(3)}, |log|=${Math.abs(Math.log(d.ratio)).toFixed(3)}`);
        }
        const maxDev = dbRatios.reduce((m, x) => Math.max(m, Math.abs(Math.log(x.ratio))), 0);
        // eslint-disable-next-line no-console
        console.log(`  Max |log DB-ratio| across reliable pairs: ${maxDev.toFixed(3)}`);

        expect(acceptedTotal).toBeGreaterThan(100);
        if (dbRatios.length > 0) expect(maxDev).toBeLessThan(0.5);
    }, 3600000);
});
