/**
 * Detailed-balance diagnostic for the symmetric NNI / NNIA move (Stage 3 reattach
 * rewire, \secref{attachpolicy}).
 *
 * NNI / NNIA are `reattachMTM` under the symmetric nearest-neighbour-interchange
 * attach policy (`attach:'nn'`, {@link nnAttachmentProposal}): the move is drawn
 * uniformly over the 2(n-3) interchanges (each a SINGLE prune-and-graft onto a
 * neighbour branch).  Because an interchange leaves the interchange count
 * invariant, the selection ratio is 1 by construction — this test confirms the
 * resulting chain leaves the target invariant, i.e. N(i→j accepted) ≈
 * N(j→i accepted) at stationarity for every reliable state pair.
 *
 * NB the per-state flux test validates REVERSIBILITY; it is blind to a missing
 * selection-weighting (memory `flux-db-blind-to-selection-potential`) — the
 * selection symmetry rests on the by-construction 2(n-3) argument, with
 * SBC-with-topology (#75) as the definitive target check.
 *
 * 6-leaf SUPPRESSED (unrooted, all-internal-degree-3) fixture — the 4-leaf is
 * degenerate (no internal edge with both endpoints degree ≥ 3, so 0 interchanges;
 * see memory `mode1-degree2-suppression`).  Flat prior; target is the TKF92
 * likelihood.  Mirrors `_stat_db_slidenode`.
 *
 * Env overrides: NNI_DB_SEED, NNI_DB_ITERS.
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
    const params = dnaParams(0.08, 0.11, 0.37, alphabet);
    // 6-leaf SUPPRESSED fixture: R is degree-3 (trifurcating) → no degree-2 node,
    // 3 internal edges → 2(n-3)=6 interchanges.  Within-pair-identical leaves
    // (A=B, C=D, E=F) PEAK the posterior on the three cherry-resolutions of the
    // (AB)(CD)(EF) trifurcation, so the chain dwells on a handful of topologies
    // with frequent cross-transitions (a flat posterior spreads over all 105
    // unrooted 6-leaf trees → no reliable DB pairs).  The interchanges accept
    // (fixed-MSA precondition) → real topology moves.
    const newick = `((A:0.5,B:0.5)P:0.4,(C:0.5,D:0.5)Q:0.4,(E:0.5,F:0.5)S:0.4)R;`;
    const msa = new Map([
        ['A', '0110'], ['B', '0110'], ['C', '1010'], ['D', '1010'], ['E', '0011'], ['F', '0011'],
        ['P', '****'], ['Q', '****'], ['S', '****'], ['R', '****'],
    ]);
    const h0 = parseTreeAndMSA(newick, msa, alphabet).history;
    const leafMap = new Map([['A', 0], ['B', 1], ['C', 2], ['D', 3], ['E', 4], ['F', 5]]);
    const leafSet = new Set<number>();
    for (const name of ['A', 'B', 'C', 'D', 'E', 'F']) leafSet.add(h0.nodeName.nameToNode.get(name)!);

    const seed = Number(process.env.NNI_DB_SEED) || 20260620;
    const numIter = Number(process.env.NNI_DB_ITERS) || 60000;
    const topoOnly = !withAlignment;
    const rng = mersenneTwisterRNG(seed);
    const flatPrior = () => 0;

    const timeInState = new Map<string, number>();
    const accepted = new Map<string, number>();
    let attempted = 0, acceptedTotal = 0;
    let h = h0;
    let currentKey = stateKey(h, leafMap, leafSet, topoOnly);

    for (let iter = 0; iter < numIter; iter++) {
        timeInState.set(currentKey, (timeInState.get(currentKey) ?? 0) + 1);
        attempted++;
        // NNI / NNIA = reattachMTM under the symmetric 'nn' attach policy (K=1).
        const outcome = await reattachMTM(forkRng(rng), h, params, Infinity, flatPrior, Infinity,
            { realign: withAlignment, K: 1, pendant: 'inherited', attach: 'nn' });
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

    const label = withAlignment ? 'NNIA' : 'NNI';
    // eslint-disable-next-line no-console
    console.log(`\n=== DB diagnostic for ${label}, ${numIter} iter, seed=${seed} ===`);
    // eslint-disable-next-line no-console
    console.log(`Attempted: ${attempted}, accepted: ${acceptedTotal} (${(acceptedTotal * 100 / Math.max(attempted, 1)).toFixed(1)}%); distinct states: ${timeInState.size}`);

    const top = [...timeInState.entries()].sort((a, b) => b[1] - a[1]).slice(0, 12);
    const topKeys = top.map(([k]) => k);
    const minCount = 25;
    const dbRatios: Array<{ nij: number; nji: number; ratio: number }> = [];
    for (let ii = 0; ii < topKeys.length; ii++) {
        for (let jj = ii + 1; jj < topKeys.length; jj++) {
            const nij = accepted.get(`${topKeys[ii]}→${topKeys[jj]}`) ?? 0;
            const nji = accepted.get(`${topKeys[jj]}→${topKeys[ii]}`) ?? 0;
            if (nij >= minCount && nji >= minCount) dbRatios.push({ nij, nji, ratio: nij / Math.max(nji, 1) });
        }
    }
    const maxDev = dbRatios.reduce((m, x) => Math.max(m, Math.abs(Math.log(x.ratio))), 0);
    // eslint-disable-next-line no-console
    console.log(`Reliable DB pairs (≥${minCount} each direction): ${dbRatios.length}; Max |log DB-ratio|: ${maxDev.toFixed(3)}`);

    expect(acceptedTotal).toBeGreaterThan(100);
    expect(dbRatios.length).toBeGreaterThan(0);          // the move must actually mix topologies
    if (dbRatios.length > 0) expect(maxDev).toBeLessThan(0.5);
}

describe('DB diagnostic for the symmetric NNI move on a suppressed 6-leaf fixture', () => {
    it('NNI (fixed-MSA) chain satisfies detailed balance', async () => {
        await runDB(false);
    }, 3600000);

    it('NNIA (realign) chain satisfies detailed balance', async () => {
        await runDB(true);
    }, 3600000);
});
