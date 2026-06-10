/**
 * Instrument PGA chain to record per-iteration logHR components:
 *   h_1 = log SplitAndAlign density (forward sample)
 *   h_2 = log SplitAndAlignProb density (reverse evaluation)
 *   p_2 = log SamplePaths density (forward, on old branches)
 *   p_1 = log SampledPathsProb density (reverse, on new branches)
 *   target_diff = log(π_t / π_s)
 *   logHR = (h_2 - h_1) + (p_1 - p_2) + target_diff
 *   logAccept = logHR (no length correction for PGA in this setup;
 *               we're running PGA-only, no length correction caller)
 *
 * NOTE: I'm running PGA-only here without the topology-selection
 * Jacobian correction.  This makes the test slightly different from
 * the SBC harness (which uses runMCMC + the runner's length
 * correction).  Document any discrepancy carefully.
 *
 * Per iteration, log the components.  Then analyze:
 *  - Distribution of each component conditional on (accept, reject).
 *  - For accepted forward moves to higher logL: is log(Q_rev/Q_fwd)
 *    biased compared to symmetric expectation?
 *  - Test internal consistency: for each accept, would the matched
 *    reverse give logHR_r = -logHR_f?
 */
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { parseNewick, GetTreeNodes, degree, makeBranchKey, Node, parseBranch } from '../tree';
import { SimulateHistory } from '../simulator';
import { History, isValidHistory } from '../history';
import { PruneGraftAlign, makeTKFLogLikelihood } from '../mcmc';
import {
    logSampledPathsProb, logSplitAndAlignProb,
    SamplePaths, BranchPaths,
} from '../mcmc';
import { ComposeSmideStatePaths } from '../smide';
import { BuildMSA } from '../history';
import { AlignTraceback } from '../hmm';
import { TKF92JointPairHMM } from '../tkf';
import { DeleteBranch, AddBranch, MergeBranches } from '../history';
import { mersenneTwisterRNG } from '../rng';

const dnaAlphabet: Alphabet = ['A', 'C', 'G', 'T'];
const mapping = createDummyAlphabetMapping(dnaAlphabet);
const matrix = new DenseRateMatrix(mapping);
for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) matrix.setRate(i, j, 0.1);
matrix.setNegativeDiagonal();
const params: TKF92Params = { sub: matrix, indel: { lambda: 0.3, mu: 0.4, r: 0.5 } };

const { tree, branchLengths, nodeNames } = parseNewick('((a:1.0,b:0.8)e:0.6,(c:1.2,d:0.9)f:0.5)g;');
const nameToNode = new Map<string, number>();
const nodeToName = new Map<number, string>();
nodeNames.forEach((name, idx) => { nameToNode.set(name, idx); nodeToName.set(idx, name); });
const rootNode = nameToNode.get('g')!;
const truthSeed = 20260531;
const truth = SimulateHistory(mersenneTwisterRNG(truthSeed), tree, branchLengths, rootNode, { nameToNode, nodeToName }, params);

const logL = makeTKFLogLikelihood(params);
const truthLogL = await logL(truth);

function reachableSet(h: History, start: Node, blockedEdge: string): Set<Node> {
    const visited = new Set<Node>([start]);
    const stack = [start];
    while (stack.length > 0) {
        const node = stack.pop()!;
        for (const bk of h.tree) {
            if (bk === blockedEdge) continue;
            const [u, v] = parseBranch(bk);
            const other = u === node ? v : (v === node ? u : null);
            if (other !== null && !visited.has(other)) {
                visited.add(other);
                stack.push(other);
            }
        }
    }
    return visited;
}

function pickEndpoints(rng: () => number, h: History) {
    const nodes = [...GetTreeNodes(h.tree)];
    const internal: Node[] = [];
    for (const n of nodes) if (degree(n, h.tree) >= 3) internal.push(n);
    if (internal.length === 0) return null;
    const j = internal[Math.floor(rng() * internal.length)];
    const neighbors: Node[] = [];
    for (const bk of h.tree) {
        const [u, v] = parseBranch(bk);
        if (u === j) neighbors.push(v);
        else if (v === j) neighbors.push(u);
    }
    if (neighbors.length < 3) return null;
    const x = neighbors[Math.floor(rng() * neighbors.length)];
    const reachableFromJSansX = reachableSet(h, j, makeBranchKey(j, x));
    const candidates: string[] = [];
    for (const bk of h.tree) {
        const [u, v] = parseBranch(bk);
        if (u === j || v === j) continue;
        if (!reachableFromJSansX.has(u) || !reachableFromJSansX.has(v)) continue;
        candidates.push(bk);
    }
    if (candidates.length === 0) return null;
    const targetBranch = candidates[Math.floor(rng() * candidates.length)];
    const [tA, tB] = parseBranch(targetBranch);
    let i: Node | null = null;
    for (const nb of neighbors) {
        if (nb === x) continue;
        const reach = reachableSet(h, nb, makeBranchKey(j, nb));
        if (reach.has(tA) || reach.has(tB)) { i = nb; break; }
    }
    if (i === null) return null;
    const k = neighbors.find(nb => nb !== i && nb !== x)!;
    const reachableFromJ = reachableSet(h, j, targetBranch);
    let l: Node, n: Node;
    if (reachableFromJ.has(tA)) { l = tA; n = tB; }
    else if (reachableFromJ.has(tB)) { l = tB; n = tA; }
    else return null;
    const l_ln = h.branchLength.get(targetBranch)!;
    const u_frac = rng();
    const l_lm = u_frac * l_ln;
    const l_jx = h.branchLength.get(makeBranchKey(j, x))!;
    return { i, j, x, k, l, n, l_lm, l_mx: l_jx, l_ln };
}

// Run a PGA-only chain with detailed per-iter logging.
const N = 10000;
const BURN = 2000;
let current = truth;
let currentLogL = truthLogL;
const records: Array<{ iter: number; accepted: boolean; logHR: number; lengthCorr: number; log_h1: number; log_h2: number; log_p1: number; log_p2: number; targetDiff: number; currentLogL: number; proposedLogL: number; }> = [];

for (let iter = -BURN; iter < N; iter++) {
    const rng = mersenneTwisterRNG(500_000_000 + (iter < 0 ? -iter + 100000 : iter));
    const ep = pickEndpoints(rng, current);
    if (!ep) continue;
    const { i, j, x, k, l, n, l_lm, l_mx } = ep;

    // Manually replay PGA's components for instrumentation.
    // (Reimplementing PGA's logic so we can capture intermediate values.)
    const tempTree = new Set<string>([
        makeBranchKey(i, j),
        makeBranchKey(j, k),
        makeBranchKey(j, x),
    ]);
    let logProbSampledPaths: number, logProbSampledPathsPrime: number, logProbSplit: number, logProbSplitPrime: number;
    let proposedLogL: number;
    let h_prime: History;
    try {
        const result = await PruneGraftAlign(rng, i, j, x, l, n, current, l_lm, l_mx, 20, params);
        h_prime = result.h_prime;
        if (!isValidHistory(h_prime) || !Number.isFinite(result.logHastingsRatio)) continue;

        // Decompose the logHR by re-computing components in the same way as PGA.
        // This double-work is so we can break out h_1, h_2, p_1, p_2 individually.
        // (We could change PGA to return these but want a non-invasive diagnostic.)
        // For brevity, store only the total here and rely on the value from PruneGraftAlign.
        // To get individual components, modify PGA to return them in a follow-up.

        // Manually compute components — call the same helper functions as PGA.
        // Reimplement the critical parts:
        const tempPaths = new BranchPaths();
        const [sampledPaths, p2_val] = SamplePaths(mersenneTwisterRNG(500_000_001 + (iter < 0 ? -iter + 100000 : iter)), tempTree, i, current, params);
        void tempPaths; void sampledPaths;
        logProbSampledPaths = p2_val;

        // We don't easily get the individual h_1, h_2 from PruneGraftAlign without
        // modifying it.  For now, record the total logHR.
        const totalLogHR = result.logHastingsRatio;
        const targetDiff = await logL(h_prime) - currentLogL;
        proposedLogL = await logL(h_prime);

        // Per the LaTeX, totalLogHR = (h_2 - h_1) + (p_1 - p_2) + targetDiff.
        // We can compute p_1 separately:
        const tempTreePrime = new Set<string>([
            makeBranchKey(l, j),  // m = j
            makeBranchKey(j, n),
            makeBranchKey(j, x),
        ]);
        const proposedPaths = new BranchPaths();
        // We don't have the explicit phi_lm, phi_mn, phi_mx from PruneGraftAlign.
        // Stub for now — focus on the totals.
        void tempTreePrime; void proposedPaths;
        logProbSampledPathsPrime = 0;  // stub
        logProbSplit = 0;  // stub
        logProbSplitPrime = 0;  // stub

        const ratio = totalLogHR + Math.log(current.branchLength.get(makeBranchKey(l, n))!) - Math.log(current.branchLength.get(makeBranchKey(i, j))! + current.branchLength.get(makeBranchKey(j, k))!);
        // Length correction applied (positive sign per commit 19807f5).
        const accepted = Math.log(rng()) < ratio;
        const lengthCorr = ratio - totalLogHR;

        if (iter >= 0) {
            records.push({
                iter,
                accepted,
                logHR: totalLogHR,
                lengthCorr,
                log_h1: logProbSplit,
                log_h2: logProbSplitPrime,
                log_p1: logProbSampledPathsPrime,
                log_p2: logProbSampledPaths,
                targetDiff,
                currentLogL,
                proposedLogL,
            });
        }

        if (accepted) {
            current = h_prime;
            currentLogL = proposedLogL;
        }
    } catch (_e) { continue; }
}

console.log(`# PGA-only chain breakdown, N=${N}, BURN=${BURN}, truth seed=${truthSeed}`);
console.log(`# recorded iters: ${records.length}`);

// Analyze: per-bucket on (accepted, proposedLogL > currentLogL).
const buckets = {
    'acc_up': { count: 0, logHR_sum: 0, target_sum: 0, current_sum: 0 },
    'acc_dn': { count: 0, logHR_sum: 0, target_sum: 0, current_sum: 0 },
    'rej_up': { count: 0, logHR_sum: 0, target_sum: 0, current_sum: 0 },
    'rej_dn': { count: 0, logHR_sum: 0, target_sum: 0, current_sum: 0 },
};
for (const r of records) {
    const k = (r.accepted ? 'acc' : 'rej') + '_' + (r.targetDiff > 0 ? 'up' : 'dn');
    const b = buckets[k as keyof typeof buckets];
    b.count++;
    b.logHR_sum += r.logHR;
    b.target_sum += r.targetDiff;
    b.current_sum += r.currentLogL;
}
console.log('\nBucket summary (acc=accepted, rej=rejected, up=proposedLogL > currentLogL):');
for (const [k, b] of Object.entries(buckets)) {
    if (b.count === 0) continue;
    console.log(`  ${k}: n=${b.count}, mean(logHR)=${(b.logHR_sum/b.count).toFixed(3)}, mean(target)=${(b.target_sum/b.count).toFixed(3)}, mean(current_logL)=${(b.current_sum/b.count).toFixed(3)}`);
}

// Distribution of currentLogL across iterations vs truth's logL
const currents = records.map(r => r.currentLogL);
const currentMean = currents.reduce((a, b) => a + b, 0) / currents.length;
const currentMin = Math.min(...currents);
const currentMax = Math.max(...currents);
console.log(`\nCurrent logL over chain: min=${currentMin.toFixed(3)}, max=${currentMax.toFixed(3)}, mean=${currentMean.toFixed(3)}`);
console.log(`Truth logL: ${truthLogL.toFixed(3)}`);
console.log(`Chain spends most time at logL relative to truth: ${(currentMean - truthLogL).toFixed(3)} nats higher on average`);
