/**
 * Envelope-constrained MCMC consistency check.
 *
 * Background: virtually every existing `_stat_*` test runs the chain
 * at `bandWidth: Infinity` (full DP, no envelope), with the lone
 * exception of `_stat_db_3leaf_finiteK.test.ts` which checks DB at
 * K=2/4/∞ for AlignSubtree-only manually (not via runMCMC).  The
 * envelope code path through `runMCMC → tryAlignSubtree → AlignNodes
 * → MakeEnvelope → AlignmentBandedEnvelope` is therefore barely
 * exercised end-to-end.
 *
 * This driver runs two AlignSubtree-only chains on the same length-8
 * 3-leaf binary fixture: one at `bandWidth: ∞` (no envelope) and one
 * at `bandWidth: 4` (binding at length 8 — the band excludes alignment
 * cells that require shifting one sequence past the other by more
 * than 4 positions relative to the diagonal of the guide).
 *
 * Consistency claim (what we test): for any alignment cell c that
 * the K=4 chain can reach (= visits with positive probability), the
 * conditional posterior π(c | reachable_K=4) should be the same under
 * both chains.  Equivalently: π_4(c) ≈ π_∞(c) / Σ_{c' reachable} π_∞(c').
 *
 * If the envelope mechanism is correct, the two chains produce the
 * same conditional distribution on the reachable cells.  If the
 * envelope introduces directional bias (e.g., the proposal density
 * under K=4 doesn't match what the M-H accept step expects), this
 * test will catch it as a TV deviation on the conditional.
 *
 * Reports both:
 *   - tvFull:        TV(π_4, π_∞) over all cells — bounded below by
 *                    the truncation mass excluded from K=4.
 *   - tvConditional: TV(π_4, π_∞|reachable_K=4) — should approach 0
 *                    under correct envelope semantics.
 *
 * Emits the final result on stdout: `---STAT-RESULT--- {...json...}`.
 */
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { History, BuildMSA, parseTreeAndMSA } from '../history';
import { runMCMC, MoveType } from '../mcmc-runner';
import { multiLeafMatchKey } from '../../experiments/oracle/boss-dp';
import { watchParent } from './parent-watchdog';

watchParent();

function dnaParams(lambda: number, mu: number, r: number, alphabet: Alphabet): TKF92Params {
    const mapping = createDummyAlphabetMapping(alphabet);
    const k = alphabet.length;
    const Q = new DenseRateMatrix(mapping);
    for (let i = 0; i < k; i++) for (let j = 0; j < k; j++) {
        if (i !== j) Q.setRate(i, j, 1 / k);
    }
    Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda, mu, r } };
}

function historyToKey(h: History, leafMap: Map<string, number>): string {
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
        if (subset.length >= 2) {
            matches.push({ leaves: subset, positions: subset.map(d => cursor[d]) });
        }
        for (const d of subset) cursor[d] += 1;
    }
    return multiLeafMatchKey(matches);
}

async function runChain(
    h0: History,
    params: TKF92Params,
    bandWidth: number,
    leafMap: Map<string, number>,
    numIter: number,
    burnIn: number,
    thinning: number,
    seed: number,
    label: string,
): Promise<Map<string, number>> {
    const empirical = new Map<string, number>();
    let acceptCount = 0;
    const startMs = Date.now();
    let lastReport = startMs;

    const onSample = (h: History, iter: number, _moveType: MoveType, accepted: boolean) => {
        if (accepted) acceptCount++;
        if (iter < burnIn) return;
        if ((iter - burnIn) % thinning !== 0) return;
        const key = historyToKey(h, leafMap);
        empirical.set(key, (empirical.get(key) ?? 0) + 1);
        if ((iter + 1) % 10000 === 0) {
            const now = Date.now();
            const since = now - lastReport;
            lastReport = now;
            const ips = 10000 / (since / 1000);
            process.stderr.write(`  [${label}] iter ${iter+1}/${numIter}: ${ips.toFixed(0)} iter/s, |cells|=${empirical.size}, elapsed ${((now-startMs)/1000).toFixed(0)}s\n`);
        }
    };

    await runMCMC(h0, {
        seed,
        numIterations: numIter,
        params,
        moveWeights: { alignSubtree: 1.0, pruneGraftAlign: 0, pruneGraft: 0, treeScale: 0, branchSlide: 0 },
        subtreeExpansionProb: 0.6,
        bandWidth,
        thinning: 1,
        burnIn: 0,
        logScaleBound: 0.5,
        onSample,
        skipSampledHistoriesStorage: true,
    });

    const totalMs = Date.now() - startMs;
    process.stderr.write(`  [${label}] done: ${totalMs} ms, accept rate ${(acceptCount*100/numIter).toFixed(1)}%\n`);
    return empirical;
}

function normalise(emp: Map<string, number>): Map<string, number> {
    let total = 0;
    for (const n of emp.values()) total += n;
    const out = new Map<string, number>();
    for (const [k, n] of emp) out.set(k, n / total);
    return out;
}

function tvOver(a: Map<string, number>, b: Map<string, number>): number {
    const keys = new Set([...a.keys(), ...b.keys()]);
    let tv = 0;
    for (const k of keys) tv += Math.abs((a.get(k) ?? 0) - (b.get(k) ?? 0));
    return tv / 2;
}

async function main() {
    const NUM_ITER = parseInt(process.env.STAT_NUM_ITER ?? '100000', 10);
    const BURN_IN = parseInt(process.env.STAT_BURN_IN ?? '5000', 10);
    const THINNING = parseInt(process.env.STAT_THINNING ?? '10', 10);
    const SEED_INF = parseInt(process.env.STAT_SEED_INF ?? '20260524', 10);
    const SEED_K = parseInt(process.env.STAT_SEED_K ?? '20260525', 10);
    const K_FINITE = parseInt(process.env.STAT_K ?? '4', 10);

    const alphabet: Alphabet = ['0', '1'];
    const params = dnaParams(0.08, 0.11, 0.37, alphabet);

    // Same length-8 sequences as _stat_db_3leaf_finiteK.
    const seqA = '01101001';
    const seqB = '01100110';
    const seqC = '10010011';
    const L = Math.max(seqA.length, seqB.length, seqC.length);
    const padA = seqA + '-'.repeat(L - seqA.length);
    const padB = seqB + '-'.repeat(L - seqB.length);
    const padC = seqC + '-'.repeat(L - seqC.length);
    const newick = '((A:0.25,B:0.55)P:0.12,C:0.80)R;';
    const h0 = parseTreeAndMSA(newick, new Map([
        ['A', padA], ['B', padB], ['C', padC],
        ['P', '*'.repeat(L)], ['R', '*'.repeat(L)],
    ]), alphabet).history;
    const leafMap = new Map([['A', 0], ['B', 1], ['C', 2]]);

    process.stderr.write(`AlignSubtree envelope consistency on length-${L} 3-leaf binary:\n`);
    process.stderr.write(`  ${NUM_ITER} iter, burnIn=${BURN_IN}, thin=${THINNING}, K_finite=${K_FINITE}\n`);

    // Two chains.  Different seeds so we get two independent samples
    // of the chain process (not just two different histograms of the
    // same MC noise pattern).
    const empInf = await runChain(h0, params, Infinity, leafMap, NUM_ITER, BURN_IN, THINNING, SEED_INF, 'K=inf');
    const empK = await runChain(h0, params, K_FINITE, leafMap, NUM_ITER, BURN_IN, THINNING, SEED_K, `K=${K_FINITE}`);

    const piInf = normalise(empInf);
    const piK = normalise(empK);

    // tvFull: distance over union of cells.  Bounded below by truncation
    // mass π_∞ assigns to cells unreachable by K_FINITE.
    const tvFull = tvOver(piInf, piK);

    // tvConditional: restrict π_∞ to cells reachable by K_FINITE chain,
    // renormalise, compare to π_K.  Under correct envelope, → 0.
    const reachable = new Set(piK.keys());
    let zInf = 0;
    for (const c of reachable) zInf += piInf.get(c) ?? 0;
    const piInfRestricted = new Map<string, number>();
    for (const c of reachable) {
        const m = piInf.get(c) ?? 0;
        if (m > 0) piInfRestricted.set(c, m / zInf);
    }
    const tvConditional = tvOver(piInfRestricted, piK);

    // Truncation mass = 1 - zInf (mass π_∞ puts on unreachable cells).
    const truncation = 1 - zInf;

    process.stderr.write(`\nResults:\n`);
    process.stderr.write(`  Cells visited (K=∞):       ${piInf.size}\n`);
    process.stderr.write(`  Cells visited (K=${K_FINITE}):       ${piK.size}\n`);
    process.stderr.write(`  Cells reachable from K=${K_FINITE}: ${reachable.size}\n`);
    process.stderr.write(`  Truncation mass (π_∞ on unreachable):  ${truncation.toFixed(4)}\n`);
    process.stderr.write(`  TV(π_∞, π_${K_FINITE}) full:               ${tvFull.toFixed(4)}\n`);
    process.stderr.write(`  TV(π_∞ | reachable, π_${K_FINITE}):       ${tvConditional.toFixed(4)}\n`);

    // Top-10 cells by K=∞ mass; show side by side.
    process.stderr.write(`\nTop 10 cells under K=∞:\n`);
    const top = [...piInf.entries()].sort((a, b) => b[1] - a[1]).slice(0, 10);
    for (const [k, vinf] of top) {
        const vk = piK.get(k) ?? 0;
        const vinfRes = piInfRestricted.get(k) ?? 0;
        process.stderr.write(`  ${k.slice(0,50).padEnd(50)} π_∞=${vinf.toFixed(4)}  π_K=${vk.toFixed(4)}  π_∞|R=${vinfRes.toFixed(4)}\n`);
    }

    const result = {
        numIter: NUM_ITER,
        K_finite: K_FINITE,
        cellsInf: piInf.size,
        cellsK: piK.size,
        cellsReachable: reachable.size,
        truncation,
        tvFull,
        tvConditional,
    };
    process.stdout.write('---STAT-RESULT--- ' + JSON.stringify(result) + '\n');
}

void main();
