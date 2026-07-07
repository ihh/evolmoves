/**
 * Per-move FINITE-K detailed-balance isolation gates (item B of the envelope work).
 *
 * WHY: the existing finite-K DB coverage (`_ultrastat_db_3leaf_finiteK`) exercises
 * AlignSubtree ONLY.  The four production realign moves that run at the configured
 * `--band-width` —
 *   - `alignBranch` (Holmes-Bruno single-branch): a GIBBS move at full envelope
 *     (100% accept), but at a BINDING finite K the band truncates the conditional,
 *     so it becomes an MH move whose Q-ratio must be banded-symmetric;
 *   - `alignNode`   (Redelings-Suchard 3-star): MH at any K;
 *   - `pruneGraftAlign` (SPRA = reattachMTM, attach uniform, realign): MH at any K;
 *   - `nniAlign`        (NNIA = reattachMTM, attach 'nn', realign): MH at any K;
 * were only ever DB-checked at K=∞ in ISOLATION (finite-K only aggregate-tested via
 * SBC@12 / replica@12).  This file adds the missing per-move, finite-K, isolated
 * flux-DB gates.
 *
 * METHOD (model-independent reversibility, no oracle): run each move ALONE at a
 * binding band width and confirm `N(i→j accepted) ≈ N(j→i accepted)` at stationarity
 * for every reliably-counted state pair.  At DB the accepted flux balances in each
 * direction regardless of which π the chain converges to.  A direction-dependent
 * banded envelope (the `local-envelope-alignsubtree-db-broken` ~30× footgun class,
 * but for the BAND rather than the local box) would break specifically at finite K.
 *
 * `alignBranch`/`alignNode` are driven through `runMCMC` with an isolated move weight
 * so the EXACT production dispatch threads `config.bandWidth` to the kernel (those
 * kernels are not directly exported).  `nniAlign`/`pruneGraftAlign` call the exported
 * `reattachMTM` directly with the band arg (mirrors `_stat_db_nni`).
 *
 * Fixtures: a 3-leaf length-8 binary tree (alignment-only flux; single unrooted
 * topology) for the two realign moves, and a 6-leaf within-pair-identical length-8
 * tree (topology+alignment flux; peaked on the cherry resolutions) for the two
 * topology moves.  At length 8, K=2 is a real constraint and K=4 is intermediate.
 *
 * Env overrides: FINITEK_DB_SEED, FINITEK_DB_ITERS (alignment), FINITEK_DB_ITERS_TOPO.
 */
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { History, BuildMSA, parseTreeAndMSA } from '../history';
import { parseBranch } from '../tree';
import { runMCMC } from '../mcmc-runner';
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

/** Shared DB assertion over a per-transition accepted-flux map + a dwell map.  Bins
 *  the top-N most-visited states and asserts max |log N(i→j)/N(j→i)| < threshold over
 *  every pair with >= minCount accepted transitions in each direction. */
function assertFluxDB(
    label: string,
    timeInState: Map<string, number>,
    accepted: Map<string, number>,
    acceptedTotal: number,
    opts: { minCount?: number; threshold?: number; topN?: number } = {},
): void {
    const minCount = opts.minCount ?? 25;
    const threshold = opts.threshold ?? 0.5;
    const topN = opts.topN ?? 12;
    const top = [...timeInState.entries()].sort((a, b) => b[1] - a[1]).slice(0, topN);
    const topKeys = top.map(([k]) => k);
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
    console.log(`  ${label}: accepted=${acceptedTotal}, distinct states=${timeInState.size}, reliable DB pairs=${dbRatios.length}, max|log ratio|=${maxDev.toFixed(3)} (thr ${threshold})`);
    expect(acceptedTotal).toBeGreaterThan(100);
    expect(dbRatios.length).toBeGreaterThan(0);        // the move must actually MIX at this K
    expect(maxDev).toBeLessThan(threshold);
}

// ── alignBranch / alignNode via runMCMC isolation (3-leaf length-8, alignment flux) ──

function build3LeafFixture(): { h0: History; params: TKF92Params; leafMap: Map<string, number>; leafSet: Set<number> } {
    const alphabet: Alphabet = ['0', '1'];
    const params = dnaParams(0.08, 0.11, 0.37, alphabet);
    // Length 6: the unconstrained pairwise alignment spans diagonal offset up to 6, so K=2
    // (|i−j|≤2) genuinely cuts the corners (binding) while keeping the alignment-flux state
    // space small enough to accumulate reliable per-pair counts in a stat-suite iteration budget.
    const seqA = '011010', seqB = '011001', seqC = '100100';
    const L = 6;
    const newick = `((A:0.25,B:0.55)P:0.12,C:0.80)R;`;
    const h0 = parseTreeAndMSA(newick, new Map([
        ['A', seqA], ['B', seqB], ['C', seqC],
        ['P', '*'.repeat(L)], ['R', '*'.repeat(L)],
    ]), alphabet).history;
    const leafMap = new Map([['A', 0], ['B', 1], ['C', 2]]);
    const leafSet = new Set<number>(['A', 'B', 'C'].map(n => h0.nodeName.nameToNode.get(n)!));
    return { h0, params, leafMap, leafSet };
}

async function runRealignMoveDB(moveType: 'alignBranch' | 'alignNode', K: number): Promise<void> {
    const { h0, params, leafMap, leafSet } = build3LeafFixture();
    const seed = Number(process.env.FINITEK_DB_SEED) || 20260630;
    const numIter = Number(process.env.FINITEK_DB_ITERS) || 40000;
    const result = await runMCMC(h0, {
        seed, numIterations: numIter, params,
        moveWeights: { [moveType]: 1.0 } as never,
        bandWidth: K,
        thinning: 1,
        burnIn: 2000,
        logScaleBound: 0.0,
    } as never);
    const samples = result.trace.sampledHistories;
    const timeInState = new Map<string, number>();
    const accepted = new Map<string, number>();
    let prevKey: string | null = null;
    let acceptedTotal = 0;
    for (const h of samples) {
        const key = stateKey(h, leafMap, leafSet, false);
        timeInState.set(key, (timeInState.get(key) ?? 0) + 1);
        if (prevKey !== null && prevKey !== key) {
            accepted.set(`${prevKey}→${key}`, (accepted.get(`${prevKey}→${key}`) ?? 0) + 1);
            acceptedTotal++;
        }
        prevKey = key;
    }
    assertFluxDB(`${moveType} K=${K}`, timeInState, accepted, acceptedTotal);
}

// ── nniAlign / pruneGraftAlign via direct reattachMTM (4-leaf length-6, topo+align flux) ──

function build4LeafFixture(): { h0: History; params: TKF92Params; leafMap: Map<string, number>; leafSet: Set<number> } {
    const alphabet: Alphabet = ['0', '1'];
    const params = dnaParams(0.08, 0.11, 0.37, alphabet);
    // SUPPRESSED 4-leaf: TRIFURCATING root R (children A, B, Q=(C,D)) ⇒ ONE internal edge R-Q
    // with both endpoints degree 3 ⇒ 2(n-3)=2 interchanges ⇒ the 3 unrooted topologies
    // (AB|CD),(AC|BD),(AD|BC).  (A rooted `((A,B)P,(C,D)Q)R` would be degenerate — R degree-2,
    // 0 interchanges; see `_stat_db_nni`.)  MODERATELY peaked: A=B and C=D (favours grouping the
    // identical pairs) but A,C differ in only 2 positions so the alternative topologies stay
    // visited ⇒ frequent cross-transitions.  Length 6 ⇒ K=2 binds on the realign, and the
    // 3-topology × small-alignment joint state space concentrates flux into reliable pairs.
    const newick = `(A:0.5,B:0.5,(C:0.5,D:0.5)Q:0.4)R;`;
    const msa = new Map([
        ['A', '011010'], ['B', '011010'], ['C', '010110'], ['D', '010110'],
        ['Q', '******'], ['R', '******'],
    ]);
    const h0 = parseTreeAndMSA(newick, msa, alphabet).history;
    const leafMap = new Map([['A', 0], ['B', 1], ['C', 2], ['D', 3]]);
    const leafSet = new Set<number>(['A', 'B', 'C', 'D'].map(n => h0.nodeName.nameToNode.get(n)!));
    return { h0, params, leafMap, leafSet };
}

async function runTopoMoveDB(label: string, attach: 'nn' | 'uniform', K: number): Promise<void> {
    const { h0, params, leafMap, leafSet } = build4LeafFixture();
    const seed = Number(process.env.FINITEK_DB_SEED) || 20260630;
    const numIter = Number(process.env.FINITEK_DB_ITERS_TOPO) || 50000;
    const rng = mersenneTwisterRNG(seed);
    const flatPrior = () => 0;
    const timeInState = new Map<string, number>();
    const accepted = new Map<string, number>();
    let acceptedTotal = 0;
    let h = h0;
    let currentKey = stateKey(h, leafMap, leafSet, false);
    for (let iter = 0; iter < numIter; iter++) {
        timeInState.set(currentKey, (timeInState.get(currentKey) ?? 0) + 1);
        // NNIA = reattachMTM attach 'nn'; PGA (SPRA) = attach 'uniform'.  Both realign=true, K=1.
        const outcome = await reattachMTM(forkRng(rng), h, params, K, flatPrior, Infinity,
            { realign: true, K: 1, pendant: 'inherited', attach });
        if (outcome.accepted) {
            const proposedKey = stateKey(outcome.h_prime, leafMap, leafSet, false);
            if (proposedKey !== currentKey) {
                accepted.set(`${currentKey}→${proposedKey}`, (accepted.get(`${currentKey}→${proposedKey}`) ?? 0) + 1);
                acceptedTotal++;
            }
            h = outcome.h_prime;
            currentKey = proposedKey;
        }
    }
    timeInState.set(currentKey, (timeInState.get(currentKey) ?? 0) + 1);
    assertFluxDB(`${label} K=${K}`, timeInState, accepted, acceptedTotal);
}

describe('Per-move finite-K detailed-balance isolation gates', () => {
    describe('alignBranch (Holmes-Bruno) — Gibbs at K=∞, MH at binding K', () => {
        it('satisfies DB at K=2 (binding)', async () => { await runRealignMoveDB('alignBranch', 2); }, 3600000);
        it('satisfies DB at K=4 (intermediate)', async () => { await runRealignMoveDB('alignBranch', 4); }, 3600000);
    });
    describe('alignNode (Redelings-Suchard 3-star)', () => {
        it('satisfies DB at K=2 (binding)', async () => { await runRealignMoveDB('alignNode', 2); }, 3600000);
        it('satisfies DB at K=4 (intermediate)', async () => { await runRealignMoveDB('alignNode', 4); }, 3600000);
    });
    describe('pruneGraftAlign (SPRA) — topology+alignment flux', () => {
        it('satisfies DB at K=2 (binding)', async () => { await runTopoMoveDB('pruneGraftAlign', 'uniform', 2); }, 3600000);
        it('satisfies DB at K=4 (intermediate)', async () => { await runTopoMoveDB('pruneGraftAlign', 'uniform', 4); }, 3600000);
    });
    describe('nniAlign (NNIA) — topology+alignment flux', () => {
        it('satisfies DB at K=2 (binding)', async () => { await runTopoMoveDB('nniAlign', 'nn', 2); }, 3600000);
        it('satisfies DB at K=4 (intermediate)', async () => { await runTopoMoveDB('nniAlign', 'nn', 4); }, 3600000);
    });
});
