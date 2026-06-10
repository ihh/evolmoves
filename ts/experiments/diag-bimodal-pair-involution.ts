/**
 * Per-pair involution check for the bimodal-fixture AlignSubtree kernel.
 *
 * For each (h, h') pair the chain accepts during a bimodal run, we want
 * to verify: does the chain's logHR(h→h') + logHR(h'→h) = 0 for the
 * SAME pair, when computed via the chain's own H-R formula?
 *
 * If yes per-pair, the H-R formula is right and the bias must come from
 * elsewhere (e.g. asymmetric exploration of (h, h') pairs).
 *
 * If no per-pair, the H-R formula is missing a term (probably in
 * rewindLogHR).
 *
 * Method: drive a chain at the bimodal fixture.  Whenever a transition
 * lands a bucket pair (M1, M4) or (M4, M1), the move accepts and we
 * capture (h, h', forward logHR).  Then to compute reverse logHR for
 * the same pair: run a SECOND call of AlignSubtree starting at h' that
 * happens to land at h, capturing reverse logHR.
 *
 * Hitting the same pair in both directions deterministically requires
 * controlling RNG.  Easier alternative: collect many accepted (h, h')
 * pairs of (M1→M4) and many of (M4→M1), and check for matched pairs
 * empirically.  If matched pairs exist, sum logHRs and check.
 *
 * Simpler intermediate test: just record both directions' logHRs and
 * see if the *distributions* differ in a way that's incompatible with
 * per-pair DB.
 */
import * as fs from 'fs';
import * as path from 'path';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { History, BuildMSA, parseTreeAndMSA } from '../history';
import { runMCMC, MoveType } from '../mcmc-runner';
import { tokensToMultiLeafPartialOrder, multiLeafMatchKey, TreeShape } from '../../experiments/oracle/boss-dp';

const FIXTURE_ROOT = path.join(process.cwd(), 'experiments', 'oracle', 'fixtures', 'cases');
const ABC_TREE_SHAPE: TreeShape = {
    kind: 'pair',
    left: { kind: 'pair', left: { kind: 'leaf', leaf: 0 }, right: { kind: 'leaf', leaf: 1 } },
    right: { kind: 'leaf', leaf: 2 },
};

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

function logSumExp(xs: number[]): number {
    const finite = xs.filter(x => Number.isFinite(x));
    if (finite.length === 0) return -Infinity;
    const m = Math.max(...finite);
    return m + Math.log(finite.reduce((s, x) => s + Math.exp(x - m), 0));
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

interface BreakdownLike {
    logProbSampledPathsFwd: number;
    rewindLogHR: number;
    logSampledPathsProbRev_usingPostRebuild: number;
    logTargetHistory: number;
    logTargetHistoryPrime: number;
}

async function main() {
    const NUM_ITER = parseInt(process.env.STAT_NUM_ITER ?? '100000', 10);
    const BURN_IN = parseInt(process.env.STAT_BURN_IN ?? '5000', 10);
    const SEED = parseInt(process.env.STAT_SEED ?? '20260524', 10);
    const FIXTURE = 'marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_0101v01v01.json';

    const cTarget = JSON.parse(fs.readFileSync(path.join(FIXTURE_ROOT, FIXTURE), 'utf8'));
    const alphabet: Alphabet = ['0', '1'];
    const params = dnaParams(cTarget.params['insRate'], cTarget.params['delRate'], cTarget.params['r'], alphabet);

    // Exact posterior, for bucket M1..M5 labeling.
    const refBuckets = new Map<string, number[]>();
    for (const entry of cTarget.per_alignment) {
        const matches = tokensToMultiLeafPartialOrder(entry.alignment, ABC_TREE_SHAPE);
        const key = multiLeafMatchKey(matches);
        if (!refBuckets.has(key)) refBuckets.set(key, []);
        refBuckets.get(key)!.push(entry.log_p);
    }
    const logZTarget = cTarget.log_z_exact ?? cTarget.log_z;
    const targetRef = new Map<string, number>();
    for (const [k, lps] of refBuckets) targetRef.set(k, Math.exp(logSumExp(lps) - logZTarget));
    const topRef = [...targetRef.entries()].sort((a, b) => b[1] - a[1]).slice(0, 5);
    const bucketKeys = new Map<string, string>();
    for (let i = 0; i < topRef.length; i++) bucketKeys.set(topRef[i][0], `M${i+1}`);
    const bucketOf = (key: string): string => bucketKeys.get(key) ?? 'OTHER';

    process.stderr.write(`Per-pair involution check: ${NUM_ITER} iter\n`);
    for (let i = 0; i < topRef.length; i++)
        process.stderr.write(`  M${i+1}: exact=${topRef[i][1].toFixed(4)}  key=${topRef[i][0].slice(0,60)}\n`);

    const L = Math.max(cTarget.seq_A.length, cTarget.seq_B.length, cTarget.seq_C.length);
    const newick = `((A:${cTarget.params['t[A]']},B:${cTarget.params['t[B]']})P:${cTarget.params['t[P]']},C:${cTarget.params['t[C]']})R;`;
    const h0 = parseTreeAndMSA(newick, new Map([
        ['A', cTarget.seq_A + '-'.repeat(L - cTarget.seq_A.length)],
        ['B', cTarget.seq_B + '-'.repeat(L - cTarget.seq_B.length)],
        ['C', cTarget.seq_C + '-'.repeat(L - cTarget.seq_C.length)],
        ['P', '*'.repeat(L)], ['R', '*'.repeat(L)],
    ]), alphabet).history;
    const leafMap = new Map([['A', 0], ['B', 1], ['C', 2]]);

    // Sliding window of recent histories to detect M1↔M4 round-trips.
    type Event = {
        iter: number; srcBucket: string; tgtBucket: string; accepted: boolean;
        srcKey: string; tgtKey: string;
        logHR: number; logTarget: number; logTargetPrime: number;
        rewindLogHR: number; logQfwd: number; logQrev: number;
    };
    const recentEvents: Event[] = [];

    // Per-pair-class statistics for round-trips: how many forward-then-reverse
    // accepted pairs do we see, and what's their (h's) overlap.
    const pairClassStats = new Map<string, {
        nForward: number; nReverse: number;
        sumLogHR_fwd: number; sumLogHR_rev: number;
        sumLogHR_fwdPlusRev: number;
        nRoundTrip: number;
        roundTripPairs: Array<{ logHR_fwd: number; logHR_rev: number; sum: number }>;
    }>();

    const onProposal = (
        h_pre: History, h_proposed: History,
        iter: number, moveType: MoveType, accepted: boolean, breakdown: unknown,
    ) => {
        if (iter < BURN_IN) return;
        if (moveType !== 'alignSubtree') return;
        if (breakdown === undefined) return;
        const b = breakdown as BreakdownLike;
        const srcKey = historyToKey(h_pre, leafMap);
        const tgtKey = historyToKey(h_proposed, leafMap);
        const srcBucket = bucketOf(srcKey);
        const tgtBucket = bucketOf(tgtKey);
        if (srcBucket === tgtBucket) return;  // only cross-bucket
        if (!(srcBucket.startsWith('M') && tgtBucket.startsWith('M'))) return;
        const logHR = b.rewindLogHR + b.logSampledPathsProbRev_usingPostRebuild - b.logProbSampledPathsFwd
                    + b.logTargetHistoryPrime - b.logTargetHistory;

        const ev: Event = {
            iter, srcBucket, tgtBucket, accepted,
            srcKey, tgtKey,
            logHR, logTarget: b.logTargetHistory, logTargetPrime: b.logTargetHistoryPrime,
            rewindLogHR: b.rewindLogHR, logQfwd: b.logProbSampledPathsFwd, logQrev: b.logSampledPathsProbRev_usingPostRebuild,
        };
        recentEvents.push(ev);

        // Match this event with a reciprocal (reverse-direction, same h-pair) recent event.
        // tgt of this event corresponds to src of a candidate reverse event whose tgt was our src.
        // For a round-trip pair: we need a reverse event with srcKey == this.tgtKey AND tgtKey == this.srcKey.
        // (Same alignment histories, opposite direction.)
        for (let i = recentEvents.length - 2; i >= 0; i--) {
            const prev = recentEvents[i];
            // Only look at recent events
            if (iter - prev.iter > 50000) break;
            if (prev.srcKey === tgtKey && prev.tgtKey === srcKey) {
                // Round-trip detected: prev was reverse, ev is forward.  OR vice-versa.
                const pairLabel = [srcBucket, tgtBucket].sort().join('↔');
                let st = pairClassStats.get(pairLabel);
                if (!st) {
                    st = { nForward: 0, nReverse: 0, sumLogHR_fwd: 0, sumLogHR_rev: 0,
                           sumLogHR_fwdPlusRev: 0, nRoundTrip: 0, roundTripPairs: [] };
                    pairClassStats.set(pairLabel, st);
                }
                st.nRoundTrip++;
                st.roundTripPairs.push({
                    logHR_fwd: ev.logHR, logHR_rev: prev.logHR, sum: ev.logHR + prev.logHR,
                });
                if (st.roundTripPairs.length > 500) st.roundTripPairs.shift();
                break;  // count once per match
            }
        }
        // Per-pair-class accumulators (independent of matched pairs)
        const dirLabel = `${srcBucket}->${tgtBucket}`;
        let st2 = pairClassStats.get(dirLabel);
        if (!st2) {
            st2 = { nForward: 0, nReverse: 0, sumLogHR_fwd: 0, sumLogHR_rev: 0,
                    sumLogHR_fwdPlusRev: 0, nRoundTrip: 0, roundTripPairs: [] };
            pairClassStats.set(dirLabel, st2);
        }
        st2.nForward++;
        st2.sumLogHR_fwd += logHR;

        if (recentEvents.length > 100000) recentEvents.shift();
    };

    await runMCMC(h0, {
        seed: SEED,
        numIterations: NUM_ITER,
        params,
        moveWeights: { alignSubtree: 1.0, pruneGraftAlign: 0, pruneGraft: 0, treeScale: 0, branchSlide: 0 },
        subtreeExpansionProb: 0.6,
        bandWidth: Infinity,
        thinning: 1,
        burnIn: 0,
        logScaleBound: 0.5,
        onProposal,
        skipSampledHistoriesStorage: true,
    });

    process.stderr.write(`\nDirected pair statistics:\n`);
    process.stderr.write(`  pair         N    mean logHR\n`);
    const dirs = [...pairClassStats.entries()]
        .filter(([k]) => k.includes('->'))
        .sort((a, b) => b[1].nForward - a[1].nForward);
    for (const [k, s] of dirs) {
        if (s.nForward === 0) continue;
        process.stderr.write(`  ${k.padEnd(12)} ${String(s.nForward).padStart(5)}  ${(s.sumLogHR_fwd/s.nForward).toFixed(4).padStart(10)}\n`);
    }

    process.stderr.write(`\nRound-trip pairs (matched fwd+rev for same h-pair):\n`);
    process.stderr.write(`  bucket-class   N   mean(logHR_fwd + logHR_rev)   range(sum)\n`);
    const roundTrips = [...pairClassStats.entries()].filter(([k]) => k.includes('↔'));
    for (const [k, s] of roundTrips) {
        if (s.nRoundTrip === 0) continue;
        const sums = s.roundTripPairs.map(p => p.sum);
        const meanSum = sums.reduce((a, b) => a+b, 0) / sums.length;
        const minS = Math.min(...sums);
        const maxS = Math.max(...sums);
        process.stderr.write(`  ${k.padEnd(15)} ${String(s.nRoundTrip).padStart(4)}  ${meanSum.toFixed(4).padStart(12)}  [${minS.toFixed(3)}, ${maxS.toFixed(3)}]\n`);
    }
}

main();
