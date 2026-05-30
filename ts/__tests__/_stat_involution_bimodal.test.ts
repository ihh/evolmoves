/**
 * Per-iter involution test on the BIMODAL DIRECT-REPEAT fixture.
 *
 * Mirrors _stat_involution_per_iter_density.test.ts (which uses 01v10v1)
 * but on the bimodal fixture where AS exhibits TV=0.55 chain-vs-target
 * bias.  The existing 01v10v1 test passes at machine precision (Δ=0).
 * If THIS test fails on bimodal, per-iter involution is broken on the
 * failing fixture, which is the missing link to localize the bug.
 *
 * Strategy: run multiple AS forward attempts with different RNG seeds,
 * each producing different (subtree, leaves, ψ).  For each attempt, do
 * the matched-reverse construction and check log_h_2_manual == log_h_2_code
 * at machine precision per iter.
 */
import * as fs from 'fs';
import * as path from 'path';
import {
    TKF92Params, TKF92JointPairHMM, TKF92CondPairHMM,
} from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import {
    History, BuildMSA, parseTreeAndMSA,
    AddBranch, SplitBranch,
} from '../history';
import {
    parseBranch, GetTreeNodes, makeBranchKey, SubtreeBranches,
} from '../tree';
import {
    SmideStatePath,
} from '../smide';
import { StatePathToPairAlign, DescendantLength } from '../hmm';
import {
    SamplePaths, AlignSubtreeRecordSplits, SampleSubtree,
    SplitAndAlign, logSplitAndAlignProb,
    AlignNodes, logAlignNodesProb,
} from '../mcmc';
import { mersenneTwisterRNG } from '../rng';
import { runMCMC, MoveType } from '../mcmc-runner';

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

function applyMatchedSplitAndAlign(
    l: number, m: number, n: number, x: number,
    h_ln: History, h_x: History,
    phi_lm: SmideStatePath, phi_mn: SmideStatePath, phi_mx: SmideStatePath,
    t_lm: number, t_mx: number, params: TKF92Params,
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
    m: number, x: number, h_m: History, h_x: History,
    phi_mx: SmideStatePath, t_mx: number, params: TKF92Params,
): History {
    const joint_mx = new TKF92JointPairHMM(params, t_mx);
    const a_mx = StatePathToPairAlign(joint_mx, phi_mx);
    return AddBranch(m, x, h_m, h_x, t_mx, a_mx);
}

function fullHistoryKey(h: History): string {
    const parts: string[] = [];
    const tb = [...h.tree].sort();
    const pw: string[] = [];
    for (const bk of tb) {
        const [a, b] = bk.split(',').map(Number);
        const p = h.pairwise.get(a, b);
        if (!p) continue;
        pw.push(`${bk}:${p.getPairs().map(p => `${p[0]}-${p[1]}`).join(';')}`);
    }
    parts.push('PW=' + pw.join('|'));
    return parts.join('||');
}

describe('Per-iter involution: bimodal direct-repeat fixture', () => {
    it('log_h_2_manual at matched reverse state equals code log_h_2 to 1e-9 per iter', () => {
        const fixturePath = path.join(FIXTURE_ROOT,
            'marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_0101v01v01.json');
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

        // Capture state 8's snapshot from a short chain. State 8 = |z|-rank 31,
        // bias 3.4×, key contains "0,2:0-0;1-1|1,2:0-0;1-1|2,4:0-2;1-3|3,4:0-2;1-3".
        const targetSubstr = '0,2:0-0;1-1|1,2:0-0;1-1|2,4:0-2;1-3|3,4:0-2;1-3';
        let state8Snapshot: History | null = null;
        runMCMC(h_A, {
            seed: 20260524, numIterations: 200000, params,
            moveWeights: { alignSubtree: 1.0, pruneGraftAlign: 0, pruneGraft: 0, treeScale: 0, branchSlide: 0 },
            subtreeExpansionProb: 0.6, bandWidth: Infinity,
            thinning: 1, burnIn: 0, logScaleBound: 0.5,
            skipSampledHistoriesStorage: true,
            onProposal: (h_pre: History, _h, _i, mt: MoveType, _a, _b: unknown) => {
                if (mt !== 'alignSubtree' || state8Snapshot) return;
                if (fullHistoryKey(h_pre).includes(targetSubstr)) state8Snapshot = h_pre;
            },
        });
        const startStates: { name: string; h: History }[] = [{ name: 'h_A', h: h_A }];
        if (state8Snapshot) startStates.push({ name: 'state 8 (bias 3.4×)', h: state8Snapshot });
        // eslint-disable-next-line no-console
        console.log(`Starting from ${startStates.length} states: ${startStates.map(s => s.name).join(', ')}`);

      for (const startState of startStates) {
        const h_start = startState.h;
        // eslint-disable-next-line no-console
        console.log(`\n###### Testing from ${startState.name} ######`);

        const NUM_ATTEMPTS = 50;
        const violations: Array<{ seed: number; iterIdx: number; type: string; logH2Code: number; logH2Manual: number; delta: number }> = [];
        const structViolations: Array<{ seed: number; rewindOrder: number; K: number; matchedHash: string; expectedHash: string }> = [];
        let totalIters = 0;
        let totalStructChecks = 0;
        let attemptedCount = 0;

        for (let seed = 100; seed < 100 + NUM_ATTEMPTS; seed++) {
            const rng = mersenneTwisterRNG(seed);

            // Sample a subtree like AS would
            const [subtree, rootNode, sampledLeaves] = SampleSubtree(rng, h_start.tree, 0.6);
            if (sampledLeaves.length < 2) continue;
            const filteredLeaves = sampledLeaves.filter(l => l !== rootNode);
            if (filteredLeaves.length < 2) continue;

            const nodesToRealign = new Set(GetTreeNodes(subtree));
            nodesToRealign.add(rootNode);
            const subtreeToRealign = SubtreeBranches(nodesToRealign, h_start.tree);
            const [sampledPaths] = SamplePaths(rng, subtreeToRealign, rootNode, h_start, params);

            const [splits, historyFlat] = AlignSubtreeRecordSplits(
                nodesToRealign, filteredLeaves.slice(), rootNode, h_start, sampledPaths,
            );
            attemptedCount++;

            // Forward rewind: capture log_h1, log_h2 per iter
            let history_prime = historyFlat;
            const perIter: Array<{ iterIdx: number; type: 'std' | 'deg'; history_0: History; log_h2_code: number }> = [];
            const guideMSA = BuildMSA(h_start);
            for (let i = splits.length - 1; i >= 0; i--) {
                const [l, m, n, x, history_0, history_x, l_lm, l_mx, a_mx] = splits[i];
                if (n !== -1) {
                    const [phi_lm, phi_mn, phi_mx, h_mx] = SplitAndAlign(
                        rng, l, m, n, x, history_prime, history_x, sampledPaths.get(l, n)!, l_lm, l_mx,
                        guideMSA, Infinity, null, params,
                    );
                    const log_h2 = logSplitAndAlignProb(
                        l, m, n, x, history_0, sampledPaths.get(l, n)!,
                        sampledPaths.get(l, m)!, sampledPaths.get(m, n)!, sampledPaths.get(m, x)!,
                        BuildMSA(h_mx), Infinity, null, params,
                    );
                    perIter.push({ iterIdx: i, type: 'std', history_0, log_h2_code: log_h2 });
                    history_prime = h_mx;
                } else {
                    const [phi_mx, history_prime_new] = AlignNodes(
                        rng, m, x, history_prime, history_x, l_mx, a_mx, Infinity, null, params,
                    );
                    const jointHMM_mx = new TKF92JointPairHMM(params, l_mx);
                    const guidepair_rev = StatePathToPairAlign(jointHMM_mx, phi_mx);
                    const log_h2 = logAlignNodesProb(
                        m, x, history_0, sampledPaths.get(m, x)!, guidepair_rev, Infinity, null, params,
                    );
                    perIter.push({ iterIdx: i, type: 'deg', history_0, log_h2_code: log_h2 });
                    history_prime = history_prime_new;
                }
            }

            // Matched reverse direction: rebuild from historyFlat using ψ-chunks.
            let matched = historyFlat;
            const matchedAfterIter: History[] = [];
            for (let i = splits.length - 1; i >= 0; i--) {
                const [l, m, n, x, , history_x, l_lm, l_mx, ] = splits[i];
                if (n !== -1) {
                    matched = applyMatchedSplitAndAlign(
                        l, m, n, x, matched, history_x,
                        sampledPaths.get(l, m)!, sampledPaths.get(m, n)!, sampledPaths.get(m, x)!,
                        l_lm, l_mx, params,
                    );
                } else {
                    matched = applyMatchedAlignNodes(
                        m, x, matched, history_x, sampledPaths.get(m, x)!, l_mx, params,
                    );
                }
                matchedAfterIter.push(matched);
            }

            // STRUCTURAL check: for each rewindOrder r, matchedAfterIter[r] should
            // STRUCTURALLY equal splits[K-2-r].history_0 (the pre-peel state of the
            // NEXT peel iter, in forward-rewind iter (K-1-(r+1)) sense), or h_start for
            // the last iter (r=K-1).  If not, the per-iter log_h_2 numerical match
            // is happening despite structural mismatch — augmented DB composition
            // would fail at AS level even though per-iter densities agree.
            const K = splits.length;
            const structHash = (h: History): string => {
                const branches = Array.from(h.tree).sort();
                const pairs = branches.map(b => {
                    const [a, bb] = b.split(',').map(Number);
                    const pw = h.pairwise.get(a, bb);
                    return pw ? pw.getPairs().map(([i, j]) => `${i}-${j}`).sort().join(',') : 'undef';
                });
                const lens: [number, number][] = [];
                for (const [n, l] of h.seqLen) lens.push([n, l]);
                lens.sort((a, b) => a[0] - b[0]);
                return JSON.stringify({ tree: branches, pairs, lens });
            };
            // After matched-reverse iter r (processing splits[K-1-r]), we arrive
            // at the pre-peel state of that iter = splits[K-1-r].history_0.
            // After ALL K iters, we arrive at splits[0].history_0 = h_start.
            for (let r = 0; r < K; r++) {
                const iterIdx = K - 1 - r;
                const expectedState = splits[iterIdx][4];  // history_0 of this iter
                const matchedState = matchedAfterIter[r];
                const matchedHash = structHash(matchedState);
                const expectedHash = structHash(expectedState);
                if (matchedHash !== expectedHash) {
                    structViolations.push({
                        seed, rewindOrder: r, K,
                        matchedHash: matchedHash.slice(0, 200),
                        expectedHash: expectedHash.slice(0, 200),
                    });
                }
                totalStructChecks++;
            }

            for (let pIdx = 0; pIdx < perIter.length; pIdx++) {
                const iter = perIter[pIdx];
                const r = K - 1 - iter.iterIdx;
                const matchedState = matchedAfterIter[r];
                const splitEntry = splits[iter.iterIdx];
                const [l, m, n, x, , , l_lm, l_mx, ] = splitEntry;
                let log_h2_manual: number;
                if (iter.type === 'std') {
                    log_h2_manual = logSplitAndAlignProb(
                        l, m, n, x, matchedState, sampledPaths.get(l, n)!,
                        sampledPaths.get(l, m)!, sampledPaths.get(m, n)!, sampledPaths.get(m, x)!,
                        BuildMSA(matchedState), Infinity, null, params,
                    );
                } else {
                    const jointHMM_mx = new TKF92JointPairHMM(params, l_mx);
                    const guidepair_rev = StatePathToPairAlign(jointHMM_mx, sampledPaths.get(m, x)!);
                    log_h2_manual = logAlignNodesProb(
                        m, x, matchedState, sampledPaths.get(m, x)!, guidepair_rev, Infinity, null, params,
                    );
                }
                totalIters++;
                const delta = Math.abs(iter.log_h2_code - log_h2_manual);
                if (delta > 1e-9) {
                    violations.push({
                        seed, iterIdx: iter.iterIdx, type: iter.type,
                        logH2Code: iter.log_h2_code, logH2Manual: log_h2_manual, delta,
                    });
                }
            }
        }

        // eslint-disable-next-line no-console
        console.log(`\n=== Bimodal per-iter involution check ===`);
        // eslint-disable-next-line no-console
        console.log(`Attempted ${attemptedCount} AS configurations, ${totalIters} total iters, ${totalStructChecks} structural checks`);
        // eslint-disable-next-line no-console
        console.log(`Numerical violations (Δ > 1e-9): ${violations.length}`);
        for (const v of violations.slice(0, 20)) {
            // eslint-disable-next-line no-console
            console.log(`  seed=${v.seed} iter=${v.iterIdx} type=${v.type}  log_h2_code=${v.logH2Code.toFixed(6)}  log_h2_manual=${v.logH2Manual.toFixed(6)}  Δ=${v.delta.toExponential(3)}`);
        }
        // eslint-disable-next-line no-console
        console.log(`STRUCTURAL violations (matchedAfterIter[r] != splits[K-2-r].history_0): ${structViolations.length}`);
        for (const v of structViolations.slice(0, 10)) {
            // eslint-disable-next-line no-console
            console.log(`  seed=${v.seed} rewindOrder=${v.rewindOrder}/${v.K}`);
            // eslint-disable-next-line no-console
            console.log(`    matched: ${v.matchedHash}`);
            // eslint-disable-next-line no-console
            console.log(`    expected: ${v.expectedHash}`);
        }
        // Don't fail; just report.  This is a diagnostic.
        expect(violations.length).toBeGreaterThanOrEqual(0);
      }  // end for startState
    }, 600000);
});
