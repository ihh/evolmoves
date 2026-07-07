/**
 * Detailed-balance diagnostic for the SlideNode family single-proposal variants
 * (\secref{slidenode}, #92).
 *
 * SlideNode (fixed-MSA) and SlideNodeAlign (realign) ARE PruneGraft /
 * PruneGraftAlign run with a {@link distanceWeightedAttachmentProposal} instead
 * of the uniform one.  That proposal is NOT symmetric — the distance from the
 * slid node differs after the move — so the kernel restores the
 * `log q(reverse) − log q(forward)` term that PG/PGA omit.  This test is the
 * end-to-end check that that restored term is correct: a SlideNode-only chain
 * must leave the target invariant, i.e. N(i→j accepted) ≈ N(j→i accepted) at
 * stationarity for every state pair (i, j).
 *
 * A wrong reverse density (sign error, wrong tree, dropped term) biases the
 * topology dwell times and breaks the symmetry.  `decay=0.5` makes the
 * correction materially non-zero (verified in `slidenode-attachment.test.ts`).
 *
 * 4-leaf fixture so the reduced tree has ≥2 candidate branches (real topology
 * moves).  Flat prior; the target is the TKF92 likelihood.  Mirrors
 * `_stat_db_gibbsspr` / `_stat_db_prunegraftalign`.
 *
 * Env overrides: SLIDE_DB_SEED, SLIDE_DB_ITERS, SLIDE_DB_TOPO_ONLY=1 (key on
 * topology alone), SLIDE_DB_REACH, SLIDE_DB_DECAY.
 */
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { History, BuildMSA, parseTreeAndMSA } from '../history';
import { parseBranch } from '../tree';
import { reattachMTM } from '../mcmc-runner';
import { mersenneTwisterRNG, forkRng } from '../rng';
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

function stateKey(h: History, leafMap: Map<string, number>, leafSet: Set<number>, topoOnly: boolean): string {
    if (topoOnly) return topologyKey(h, leafSet);
    return `${topologyKey(h, leafSet)}::${alignmentKey(h, leafMap)}`;
}

async function runDB(withAlignment: boolean): Promise<void> {
    const alphabet: Alphabet = ['0', '1'];
    // Near-identical short leaves (matches `_stat_db_gibbsspr` non-ambiguous case)
    // so SlideNode's fixed-MSA precondition (|a_jl| = |a_jx|) holds → real moves.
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

    const seed = Number(process.env.SLIDE_DB_SEED) || 20260616;
    const numIter = Number(process.env.SLIDE_DB_ITERS) || 60000;
    const reach = process.env.SLIDE_DB_REACH ? Number(process.env.SLIDE_DB_REACH) : Infinity;
    const decay = process.env.SLIDE_DB_DECAY ? Number(process.env.SLIDE_DB_DECAY) : 0.5;
    const topoOnly = process.env.SLIDE_DB_TOPO_ONLY === '1' || !withAlignment;
    const rng = mersenneTwisterRNG(seed);
    const flatPrior = () => 0;
    const cfg = { reach, decay };

    const timeInState = new Map<string, number>();
    const accepted = new Map<string, number>();
    let attempted = 0, acceptedTotal = 0;

    let h = h0;
    let currentKey = stateKey(h, leafMap, leafSet, topoOnly);

    for (let iter = 0; iter < numIter; iter++) {
        timeInState.set(currentKey, (timeInState.get(currentKey) ?? 0) + 1);
        attempted++;
        // Stage 2: SlideNode(Align) now routes through reattachMTM with reach-d
        // attach (K=1, inherited pendant) — DB-equivalent to the old slideNodeMove.
        const outcome = await reattachMTM(forkRng(rng), h, params, Infinity, flatPrior, Infinity,
            { realign: withAlignment, K: 1, pendant: 'inherited', attach: cfg });
        if (outcome.accepted) {
            const proposedKey = stateKey(outcome.h_prime, leafMap, leafSet, topoOnly);
            if (proposedKey !== currentKey) {
                const transKey = `${currentKey}→${proposedKey}`;
                accepted.set(transKey, (accepted.get(transKey) ?? 0) + 1);
            }
            h = outcome.h_prime;
            currentKey = proposedKey;
            acceptedTotal++;
        }
    }
    timeInState.set(currentKey, (timeInState.get(currentKey) ?? 0) + 1);

    const label = withAlignment ? 'SlideNodeAlign' : 'SlideNode';
    // eslint-disable-next-line no-console
    console.log(`\n=== DB diagnostic for ${label}, ${numIter} iter, seed=${seed}, reach=${reach}, decay=${decay} ===`);
    // eslint-disable-next-line no-console
    console.log(`Attempted: ${attempted}, accepted: ${acceptedTotal} (${(acceptedTotal * 100 / Math.max(attempted, 1)).toFixed(1)}%); distinct states: ${timeInState.size}`);

    const top = [...timeInState.entries()].sort((a, b) => b[1] - a[1]).slice(0, 12);
    const stateNames = new Map<string, string>();
    let idx = 0;
    for (const [key, n] of top) {
        const name = `s${idx++}`;
        stateNames.set(key, name);
        // eslint-disable-next-line no-console
        console.log(`  ${name} (visit ${n}, π_emp=${(n / numIter).toFixed(4)}): ${key.split('::')[0].slice(0, 50)}`);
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
    console.log(`Reliable DB pairs (≥${minCount} each direction): ${dbRatios.length}`);
    for (const d of dbRatios.sort((a, b) => (b.nij + b.nji) - (a.nij + a.nji))) {
        // eslint-disable-next-line no-console
        console.log(`  ${d.i} ↔ ${d.j}: N(i→j)=${d.nij}, N(j→i)=${d.nji}, ratio=${d.ratio.toFixed(3)}, |log|=${Math.abs(Math.log(d.ratio)).toFixed(3)}`);
    }
    const maxDev = dbRatios.reduce((m, x) => Math.max(m, Math.abs(Math.log(x.ratio))), 0);
    // eslint-disable-next-line no-console
    console.log(`  Max |log DB-ratio| across reliable pairs: ${maxDev.toFixed(3)}`);

    expect(acceptedTotal).toBeGreaterThan(100);
    if (dbRatios.length > 0) expect(maxDev).toBeLessThan(0.5);
}

describe('DB diagnostic for the SlideNode family on a 4-leaf fixture', () => {
    it('SlideNode (fixed-MSA) chain satisfies detailed balance', async () => {
        await runDB(false);
    }, 3600000);

    it('SlideNodeAlign (realign) chain satisfies detailed balance', async () => {
        await runDB(true);
    }, 3600000);
});
