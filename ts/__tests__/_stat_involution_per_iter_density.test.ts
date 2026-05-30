/**
 * Involution / per-iter density verification.
 *
 * Claim (from the LaTeX `\alignsubtreerewind`): at iter i, the code's
 * `log_h_2` (evaluated at `splits[i].history_0` with `ψ`-chunks) equals
 * the density that the **matched reverse direction** would assign to
 * sampling those ψ-chunks at this iter.  Specifically, the reverse
 * rewind would have to start from `historyFlat`, sample
 * `(ψ_lm, ψ_mn, ψ_mx)` (std iter) or `ψ_mx` (deg iter) from the matched
 * inputs, and produce the matched state.
 *
 * The test:
 *
 * 1.  Set up h_A from the 3-leaf 01v10v1 fixture.
 * 2.  Sample ψ via SamplePaths, run AlignSubtreeRecordSplits, run
 *     AlignSubtreeRewindSplits (instrumented to capture log_h_1, log_h_2,
 *     and the history passed to log_h_2).
 * 3.  Manually replay the matched reverse-direction rewind: starting
 *     from `historyFlat` and using ψ-chunks at each iter, construct
 *     the matched intermediate state.
 * 4.  At each iter, ALSO compute log_h_2_manual by calling
 *     logSplitAndAlignProb (or logAlignNodesProb) at the matched state.
 * 5.  Compare:
 *       (a)  Structural: matched-state-at-end-of-iter == splits[i].history_0?
 *       (b)  Numerical: log_h_2_manual == code's log_h_2?
 *
 * If (a) holds, the code's input is the right state and (b) should
 * tautologically hold.  If (a) fails, we've localised the bug.
 *
 * Diagnostic only — no asserts on the chain dynamics.
 */
import * as fs from 'fs';
import * as path from 'path';
import {
    TKF92Params, TKF92JointPairHMM, TKF92CondPairHMM,
} from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import {
    History, BuildMSA, parseTreeAndMSA, isValidHistory,
    AddBranch, SplitBranch, DeleteBranch,
} from '../history';
import {
    parseBranch, GetTreeNodes, makeBranchKey, SubtreeBranches,
} from '../tree';
import {
    SmideStatePath, SmideStateIndex, ComposeSmideStatePaths,
} from '../smide';
import { StatePathToPairAlign, DescendantLength } from '../hmm';
import {
    SamplePaths, AlignSubtreeRecordSplits, AlignSubtreeRewindSplits,
    AlignSubtreeSplitEntry,
    SplitAndAlign, logSplitAndAlignProb,
    AlignNodes, logAlignNodesProb,
} from '../mcmc';
import { mersenneTwisterRNG } from '../rng';

const FIXTURE_ROOT = path.join(
    __dirname, '..', '..', 'experiments', 'oracle', 'fixtures', 'cases',
);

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

/**
 * Apply matched aux for a STD iter: starting from `h_ln` (state with
 * branch (l,n) present), insert midpoint m and attach x using the
 * provided state paths (= ψ-chunks).  Returns the resulting state with
 * (l,m), (m,n), (m,x) branches.
 *
 * Mimics SampleMidpoint + AlignNodes deterministically using given paths.
 */
function applyMatchedSplitAndAlign(
    l: number, m: number, n: number, x: number,
    h_ln: History, h_x: History,
    phi_lm: SmideStatePath,
    phi_mn: SmideStatePath,
    phi_mx: SmideStatePath,
    t_lm: number, t_mx: number,
    params: TKF92Params,
): History {
    const t_ln = h_ln.branchLength.get(makeBranchKey(l, n))!;
    const t_mn = t_ln - t_lm;

    const joint_lm = new TKF92JointPairHMM(params, t_lm);
    const cond_mn = new TKF92CondPairHMM(params, t_mn);

    const a_lm = StatePathToPairAlign(joint_lm, phi_lm);
    const a_mn = StatePathToPairAlign(cond_mn, phi_mn);
    const seqLen_m = DescendantLength(joint_lm, phi_lm);

    const h_m = SplitBranch(l, m, n, h_ln, t_lm, t_mn, seqLen_m, a_lm, a_mn);

    const joint_mx = new TKF92JointPairHMM(params, t_mx);
    const a_mx = StatePathToPairAlign(joint_mx, phi_mx);
    return AddBranch(m, x, h_m, h_x, t_mx, a_mx);
}

function applyMatchedAlignNodes(
    m: number, x: number,
    h_m: History, h_x: History,
    phi_mx: SmideStatePath,
    t_mx: number,
    params: TKF92Params,
): History {
    const joint_mx = new TKF92JointPairHMM(params, t_mx);
    const a_mx = StatePathToPairAlign(joint_mx, phi_mx);
    return AddBranch(m, x, h_m, h_x, t_mx, a_mx);
}

/**
 * Hash a history by tree structure + per-branch pairwise alignments +
 * seqLens (for structural comparison).
 */
function structHash(h: History): string {
    const branches = Array.from(h.tree).sort();
    const pairs = branches.map(b => {
        const a = h.pairwise.get(parseBranch(b)[0], parseBranch(b)[1]);
        return a ? a.getPairs().map(([i, j]) => `${i}-${j}`).sort().join(',') : 'undef';
    });
    const seqLenEntries: [number, number][] = [];
    for (const [n, l] of h.seqLen) seqLenEntries.push([n, l]);
    seqLenEntries.sort((a, b) => a[0] - b[0]);
    return JSON.stringify({
        tree: branches,
        pairwise: pairs,
        seqLen: seqLenEntries,
    });
}

describe('Involution: matched reverse direction reproduces forward H^0', () => {
    it('explicitly constructs matched reverse rewind state, compares to history_0 and log_h_2', () => {
        const fixturePath = path.join(FIXTURE_ROOT,
            'marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_01v10v1.json');
        const c = JSON.parse(fs.readFileSync(fixturePath, 'utf8'));
        const alphabet: Alphabet = ['0', '1'];
        const params = dnaParams(c.params['insRate'], c.params['delRate'], c.params['r'], alphabet);

        const L = Math.max(c.seq_A.length, c.seq_B.length, c.seq_C.length);
        const padA = c.seq_A + '-'.repeat(L - c.seq_A.length);
        const padB = c.seq_B + '-'.repeat(L - c.seq_B.length);
        const padC = c.seq_C + '-'.repeat(L - c.seq_C.length);
        const newick = `((A:${c.params['t[A]']},B:${c.params['t[B]']})P:${c.params['t[P]']},C:${c.params['t[C]']})R;`;
        const h_A = parseTreeAndMSA(newick, new Map([
            ['A', padA], ['B', padB], ['C', padC],
            ['P', '*'.repeat(L)], ['R', '*'.repeat(L)],
        ]), alphabet).history;

        // Use the SAME subtree-realignment structure as the chain hits in
        // the worst-bias case: full subtree.
        const A_node = h_A.nodeName.nameToNode.get('A')!;
        const nodesToRealign = new Set(GetTreeNodes(h_A.tree));
        const rootNode = A_node;
        const leaves = ['B', 'C'].map(name => h_A.nodeName.nameToNode.get(name)!);

        const rng = mersenneTwisterRNG(20260603);
        const subtreeToRealign = SubtreeBranches(nodesToRealign, h_A.tree);

        // FORWARD direction: ψ.
        const [sampledPaths, logFwdQ] = SamplePaths(rng, subtreeToRealign, rootNode, h_A, params);

        const [splits, historyFlat] = AlignSubtreeRecordSplits(
            nodesToRealign,
            leaves.slice(),
            rootNode,
            h_A,
            sampledPaths,
        );

        // FORWARD direction: rewind.  Record log_h_1 and log_h_2 per iter.
        // Re-implement the rewind locally to capture per-iter info.
        let history_prime = historyFlat;
        const perIter: Array<{
            iterIdx: number;
            type: 'std' | 'deg';
            history_0: History;
            history_prime_pre: History;
            log_h1: number;
            log_h2_code: number;
        }> = [];

        const guideMSA = BuildMSA(h_A);
        for (let i = splits.length - 1; i >= 0; i--) {
            const [l, m, n, x, history_0, history_x, l_lm, l_mx, a_mx] = splits[i];
            const history_prime_pre = history_prime;
            if (n !== -1) {
                const [phi_lm, phi_mn, phi_mx, h_mx, log_h1] = SplitAndAlign(
                    rng, l, m, n, x,
                    history_prime, history_x, sampledPaths.get(l, n)!,
                    l_lm, l_mx,
                    guideMSA, Infinity, null, params,
                );
                const log_h2 = logSplitAndAlignProb(
                    l, m, n, x,
                    history_0, sampledPaths.get(l, n)!,
                    sampledPaths.get(l, m)!,
                    sampledPaths.get(m, n)!,
                    sampledPaths.get(m, x)!,
                    BuildMSA(history_prime), Infinity, null, params,
                );
                perIter.push({
                    iterIdx: i,
                    type: 'std',
                    history_0,
                    history_prime_pre,
                    log_h1,
                    log_h2_code: log_h2,
                });
                history_prime = h_mx;
            } else {
                const [phi_mx, history_prime_new, log_h1] = AlignNodes(
                    rng, m, x,
                    history_prime, history_x,
                    l_mx, a_mx,
                    Infinity, null, params,
                );
                const jointHMM_mx = new TKF92JointPairHMM(params, l_mx);
                const guidepair_rev = StatePathToPairAlign(jointHMM_mx, phi_mx);
                const log_h2 = logAlignNodesProb(
                    m, x,
                    history_0,
                    sampledPaths.get(m, x)!,
                    guidepair_rev,
                    Infinity, null, params,
                );
                perIter.push({
                    iterIdx: i,
                    type: 'deg',
                    history_0,
                    history_prime_pre,
                    log_h1,
                    log_h2_code: log_h2,
                });
                history_prime = history_prime_new;
            }
        }

        // -----------------------------------------------------------------
        // MATCHED reverse direction: rebuild from historyFlat using ψ-chunks.
        // The matched reverse rewind processes iters in the same order as the
        // forward rewind (= reverse of peel order = reverse of splits index).
        //
        // For each iter, we APPLY ψ-chunks (= original ψ paths) instead of
        // sampling fresh.  After applying, we get the "matched state" — which
        // (by my analysis) should equal splits[i-1].history_0 (the next iter's
        // pre-peel state).  The LAST iter's output should equal h_A.
        // -----------------------------------------------------------------

        let matched = historyFlat;
        const matchedAfterIter: History[] = [];  // matched state after each iter in rewind order
        for (let i = splits.length - 1; i >= 0; i--) {
            const [l, m, n, x, , history_x, l_lm, l_mx, ] = splits[i];
            if (n !== -1) {
                matched = applyMatchedSplitAndAlign(
                    l, m, n, x,
                    matched, history_x,
                    sampledPaths.get(l, m)!,
                    sampledPaths.get(m, n)!,
                    sampledPaths.get(m, x)!,
                    l_lm, l_mx,
                    params,
                );
            } else {
                matched = applyMatchedAlignNodes(
                    m, x,
                    matched, history_x,
                    sampledPaths.get(m, x)!,
                    l_mx,
                    params,
                );
            }
            matchedAfterIter.push(matched);
        }

        // The "matched state after iter at rewindOrder r" corresponds to the
        // forward direction's "history_0 at iter (K-1-r)+1" = splits[K-2-r].history_0,
        // OR to h_A for the last iter.
        //
        // Specifically, after rewindOrder r reverse iters, the matched state
        // matches the forward direction's pre-peel state at the *next* peel
        // (= splits[K-2-r].history_0).  After all r=K-1 iters, the matched
        // state = h_A.
        //
        // Equivalently: matchedAfterIter[r] should equal splits[(K-1-r)-1].history_0
        // (when (K-1-r)-1 >= 0), else h_A.

        const K = splits.length;
        // eslint-disable-next-line no-console
        console.log(`\n=== Involution test: matched reverse rewind vs splits[].history_0 ===`);
        // eslint-disable-next-line no-console
        console.log(`Number of iters K=${K}`);

        for (let r = 0; r < K; r++) {
            // rewindOrder r processes splits[K-1-r] in the forward rewind.
            // Reverse iter at rewindOrder r ALSO processes splits[K-1-r] semantically.
            const forwardIterIdx = K - 1 - r;
            // For r < K-1, the matched state after iter r should equal the next iter's pre-peel state.
            // i.e., the iter at forwardIterIdx-1 (in forward indexing), if it exists.
            const expectedNextIterIdx = forwardIterIdx - 1;
            const matchedState = matchedAfterIter[r];
            const expectedState = expectedNextIterIdx >= 0
                ? splits[expectedNextIterIdx][4]  // history_0 from splits entry
                : h_A;
            const matchedHash = structHash(matchedState);
            const expectedHash = structHash(expectedState);
            const equal = matchedHash === expectedHash;
            // eslint-disable-next-line no-console
            console.log(`  rewindOrder ${r} (processes splits[${forwardIterIdx}]):`);
            // eslint-disable-next-line no-console
            console.log(`    matched-after-iter == ${expectedNextIterIdx >= 0 ? `splits[${expectedNextIterIdx}].history_0` : 'h_A'}? ${equal ? 'YES' : 'NO'}`);
            if (!equal) {
                // eslint-disable-next-line no-console
                console.log(`    matched   hash: ${matchedHash.slice(0, 120)}`);
                // eslint-disable-next-line no-console
                console.log(`    expected  hash: ${expectedHash.slice(0, 120)}`);
            }
        }

        // -----------------------------------------------------------------
        // Now compute log_h_2_manual for each iter using the matched state.
        // The matched state passed to logSplitAndAlignProb should be the
        // state AFTER applying matched aux at this iter (= state with (l,m), (m,n), (m,x)
        // attached via ψ-paths).
        //
        // matchedAfterIter[r] holds this state after the rth reverse iter.
        // -----------------------------------------------------------------

        // eslint-disable-next-line no-console
        console.log(`\n=== Per-iter log_h_2 comparison: code (uses splits[i].history_0) vs manual (uses matched) ===`);
        for (let pIdx = 0; pIdx < perIter.length; pIdx++) {
            const p = perIter[pIdx];
            // p.iterIdx = i (forward index). rewindOrder r = K-1-i. matchedAfterIter[r] is the matched state AFTER this iter.
            const r = K - 1 - p.iterIdx;
            const matchedState = matchedAfterIter[r];
            const [l, m, n, x, , , l_lm, l_mx, a_mx] = splits[p.iterIdx];
            let log_h2_manual: number;
            if (p.type === 'std') {
                log_h2_manual = logSplitAndAlignProb(
                    l, m, n, x,
                    matchedState, sampledPaths.get(l, n)!,
                    sampledPaths.get(l, m)!,
                    sampledPaths.get(m, n)!,
                    sampledPaths.get(m, x)!,
                    BuildMSA(matchedState), Infinity, null, params,
                );
            } else {
                const jointHMM_mx = new TKF92JointPairHMM(params, l_mx);
                const guidepair_rev = StatePathToPairAlign(jointHMM_mx, sampledPaths.get(m, x)!);
                log_h2_manual = logAlignNodesProb(
                    m, x,
                    matchedState,
                    sampledPaths.get(m, x)!,
                    guidepair_rev,
                    Infinity, null, params,
                );
            }
            const delta = log_h2_manual - p.log_h2_code;
            // eslint-disable-next-line no-console
            console.log(`  iter rewindOrder=${r} (splits[${p.iterIdx}], ${p.type}):`);
            // eslint-disable-next-line no-console
            console.log(`    log_h_2 (code, history_0):  ${p.log_h2_code.toFixed(6)}`);
            // eslint-disable-next-line no-console
            console.log(`    log_h_2 (manual, matched):  ${log_h2_manual.toFixed(6)}`);
            // eslint-disable-next-line no-console
            console.log(`    Δ:                           ${delta.toExponential(3)}`);
        }

        expect(true).toBe(true);
    });
});
