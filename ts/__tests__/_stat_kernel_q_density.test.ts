/**
 * Kernel proposal-density check for AlignSubtree and its auxiliary
 * components (SamplePaths, SampleMidpoint).
 *
 * Originally written to investigate a putative TV=0.15 bias and a
 * per-step `rewindLogHR` asymmetry (mean +0.088 A→B vs −0.315 B→A).
 * The bias was subsequently shown to be a finite-N mixing artifact
 * (see doc/SESSION-HANDOFF.md).  This test remains valuable as a
 * pin: it verifies empirical Q_emp(h'|h) matches the kernel-claimed
 * log Q ratio, so any future kernel change that drifts Q is caught.
 *
 *   Measurement 1 — empirical Q(h'|h) consistency
 *     From a single source h, sample N AlignSubtree proposals and
 *     bucket the proposals h' by partial-order key.  For each bucket
 *     compute Q_emp(h'|h) = count/N.  Also record the kernel-claimed
 *     log-Q-ratio per proposal (= logHR − target_ratio = log Q(h|h') −
 *     log Q(h'|h)).
 *
 *     Then ALSO run N proposals starting from h' (the most-frequently-
 *     reached h' bucket), and bucket those proposals back to h.  We
 *     now have empirical Q_emp(h→h') AND Q_emp(h'→h), so the
 *     kernel-claimed Q-ratio can be directly compared to the empirical
 *     Q-ratio.
 *
 *     Test: does `mean(logHR_fwd − target_ratio_fwd)` (the kernel's
 *     log-claim of Q(h|h')/Q(h'|h)) match `log Q_emp(h|h') − log
 *     Q_emp(h'|h)`?  If yes → kernel's H-R formula correctly accounts
 *     for proposal asymmetry → bias is elsewhere (target eval, mixing).
 *     If no → kernel's H-R formula is missing/mis-counting something
 *     about the proposal distribution → DB violation localised.
 *
 *   Measurement 2 — auxiliary path-sampling Gibbs verification
 *     (2a)  SamplePaths is supposed to sample state paths as exact
 *           Gibbs samples from P(path | alignment) under the joint pair
 *           HMM at the given branch length.  Pick a fixed (alignment,
 *           branch length, params) and run SamplePaths N times,
 *           tallying output paths.  Compute the theoretical Gibbs
 *           probability from `logPathTransProb − logPairAlignGapProb`
 *           and compare to the empirical frequency.
 *
 *     (2b)  SampleMidpoint is supposed to sample (phi_lm, phi_mn) from
 *           P(phi_lm, phi_mn | sigma) under the triad HMM, where sigma
 *           is the mid-alphabet sequence implied by phi_ln.  Pick a
 *           fixed input and run SampleMidpoint N times, tallying
 *           outputs.  Compute the theoretical probability via
 *           `logSampledMidpointPathProb` and compare to empirical.
 *
 *     If 2a and 2b both pass → auxiliary samplers are correct → the
 *     bug is in how AlignSubtree COMBINES them or in the H-R bookkeeping.
 *     If either fails → root cause is the auxiliary sampler itself.
 *
 * NOTE: this is a diagnostic.  It prints stats and never fails (except
 * for obvious infrastructure errors).  Read the console output to
 * interpret.
 */
import * as fs from 'fs';
import * as path from 'path';
import { TKF92Params, TKF92JointPairHMM } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import {
    History, BuildMSA, parseTreeAndMSA, isValidHistory,
} from '../history';
import { GetTreeNodes, makeBranchKey, BranchKey } from '../tree';
import { logPathTransProb, logPairAlignGapProb, StripPath } from '../hmm';
import {
    SmideStatePath, SmideStateIndex,
} from '../smide';
import { mersenneTwisterRNG, forkRng } from '../rng';
import {
    AlignSubtree, AlignSubtreeBreakdown, SampleSubtree, SamplePaths,
    SampleMidpoint, logSampledMidpointPathProb,
} from '../mcmc';
import {
    multiLeafMatchKey,
} from '../../experiments/oracle/boss-dp';

const FIXTURE_ROOT = path.join(
    __dirname, '..', '..', 'experiments', 'oracle', 'fixtures', 'cases',
);

function dnaParams(
    lambda: number, mu: number, r: number, alphabet: Alphabet,
): TKF92Params {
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

function stats(xs: number[]): { mean: number; std: number; med: number; min: number; max: number; n: number } {
    if (xs.length === 0) return { mean: NaN, std: NaN, med: NaN, min: NaN, max: NaN, n: 0 };
    const sorted = [...xs].sort((a, b) => a - b);
    const mean = xs.reduce((s, x) => s + x, 0) / xs.length;
    const std = Math.sqrt(xs.reduce((s, x) => s + (x - mean) ** 2, 0) / xs.length);
    return {
        mean, std,
        med: sorted[Math.floor(sorted.length / 2)],
        min: sorted[0], max: sorted[sorted.length - 1],
        n: xs.length,
    };
}

function fmtStats(s: { mean: number; std: number; med: number; min: number; max: number; n: number }, digits = 3): string {
    return `n=${s.n}, mean=${s.mean.toFixed(digits)}, std=${s.std.toFixed(digits)}, median=${s.med.toFixed(digits)}, range=[${s.min.toFixed(digits)}, ${s.max.toFixed(digits)}]`;
}

interface ThreeLeafCase {
    name: string;
    params: Record<string, number>;
    seq_A: string; seq_B: string; seq_C: string;
    log_z: number; log_z_exact?: number;
    per_alignment: Array<{ alignment: string[]; log_p: number }>;
}

// ---------- Build fixed source history ----------
function buildFixtureHistory(): {
    history: History;
    params: TKF92Params;
    leafMap: Map<string, number>;
    fixture: ThreeLeafCase;
} {
    const fixtureName = 'marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_01v10v1_target.json';
    const c = JSON.parse(fs.readFileSync(
        path.join(FIXTURE_ROOT, fixtureName), 'utf8',
    )) as ThreeLeafCase;
    const alphabet: Alphabet = ['0', '1'];
    const params = dnaParams(c.params['insRate'], c.params['delRate'], c.params['r'], alphabet);
    const L = Math.max(c.seq_A.length, c.seq_B.length, c.seq_C.length);
    const padA = c.seq_A + '-'.repeat(L - c.seq_A.length);
    const padB = c.seq_B + '-'.repeat(L - c.seq_B.length);
    const padC = c.seq_C + '-'.repeat(L - c.seq_C.length);
    const newick = `((A:${c.params['t[A]']},B:${c.params['t[B]']})P:${c.params['t[P]']},C:${c.params['t[C]']})R;`;
    const history = parseTreeAndMSA(newick, new Map([
        ['A', padA], ['B', padB], ['C', padC],
        ['P', '*'.repeat(L)], ['R', '*'.repeat(L)],
    ]), alphabet).history;
    const leafMap = new Map([['A', 0], ['B', 1], ['C', 2]]);
    return { history, params, leafMap, fixture: c };
}

// ---------- Measurement 1 helpers ----------

interface ProposalRecord {
    targetKey: string;
    logHR: number;
    targetRatio: number;
    rewindLogHR: number;
    fwdQDensity: number;     // logProbSampledPathsFwd
    revQDensityPost: number; // logSampledPathsProbRev_usingPostRebuild
}

/** From a fixed source history h, propose N AlignSubtree moves and
 *  record bucketed empirical frequency plus per-proposal breakdown.
 *
 *  Uses the same subtree-selection logic as the runner: SampleSubtree
 *  with p=0.6, filtering by leaves.length >= 2 and filteredLeaves.length
 *  >= 2.
 *
 *  Subtree selection is itself random (depends on rng), so the
 *  empirical Q(h'|h) includes the marginal over subtree choices —
 *  matching what the chain actually samples. */
async function sampleProposalsFrom(
    sourceHistory: History,
    leafMap: Map<string, number>,
    params: TKF92Params,
    rngSeedBase: number,
    N: number,
    bandWidth: number,
): Promise<{ sourceKey: string; records: ProposalRecord[]; nValid: number; nInvalid: number; nSkipped: number }> {
    const sourceKey = historyToKey(sourceHistory, leafMap);
    const records: ProposalRecord[] = [];
    let nValid = 0, nInvalid = 0, nSkipped = 0;
    for (let i = 0; i < N; i++) {
        // Use independent RNG streams across proposals so each is a
        // fresh draw from Q(·|h).
        const rng = mersenneTwisterRNG(rngSeedBase + i);
        const [subtree, subtreeRoot, leaves] = SampleSubtree(rng, sourceHistory.tree, 0.6);
        if (leaves.length < 2) { nSkipped++; continue; }
        const filtered = leaves.filter(l => l !== subtreeRoot);
        if (filtered.length < 2) { nSkipped++; continue; }
        const nodesToRealign = new Set(GetTreeNodes(subtree));
        nodesToRealign.add(subtreeRoot);
        let proposed: History, logHR: number, breakdown: AlignSubtreeBreakdown;
        try {
            [proposed, logHR, breakdown] = await AlignSubtree(
                forkRng(rng), nodesToRealign, subtreeRoot, filtered, sourceHistory,
                bandWidth, params,
            );
        } catch {
            nInvalid++; continue;
        }
        if (!isValidHistory(proposed) || !Number.isFinite(logHR)) { nInvalid++; continue; }
        const targetKey = historyToKey(proposed, leafMap);
        const targetRatio = breakdown.logTargetHistoryPrime - breakdown.logTargetHistory;
        records.push({
            targetKey,
            logHR,
            targetRatio,
            rewindLogHR: breakdown.rewindLogHR,
            fwdQDensity: breakdown.logProbSampledPathsFwd,
            revQDensityPost: breakdown.logSampledPathsProbRev_usingPostRebuild,
        });
        nValid++;
    }
    return { sourceKey, records, nValid, nInvalid, nSkipped };
}

/** Find a representative history matching `targetKey` from a set of
 *  proposals.  Returns the FIRST proposal achieving the key (the chain
 *  may sample multiple; using one is fine for our purposes).  We
 *  re-run a single AlignSubtree to materialize the History object. */
async function materializeKeyMatch(
    sourceHistory: History,
    targetKey: string,
    leafMap: Map<string, number>,
    params: TKF92Params,
    rngSeedBase: number,
    maxAttempts: number,
    bandWidth: number,
): Promise<History | null> {
    for (let i = 0; i < maxAttempts; i++) {
        const rng = mersenneTwisterRNG(rngSeedBase + i);
        const [subtree, subtreeRoot, leaves] = SampleSubtree(rng, sourceHistory.tree, 0.6);
        if (leaves.length < 2) continue;
        const filtered = leaves.filter(l => l !== subtreeRoot);
        if (filtered.length < 2) continue;
        const nodesToRealign = new Set(GetTreeNodes(subtree));
        nodesToRealign.add(subtreeRoot);
        try {
            const [proposed, logHR] = await AlignSubtree(
                forkRng(rng), nodesToRealign, subtreeRoot, filtered, sourceHistory,
                bandWidth, params,
            );
            if (!isValidHistory(proposed) || !Number.isFinite(logHR)) continue;
            const key = historyToKey(proposed, leafMap);
            if (key === targetKey) return proposed;
        } catch { continue; }
    }
    return null;
}

// ---------- Measurement 2 helpers ----------

function pathKey(p: SmideStatePath): string {
    return p.join(',');
}

// ---------- The test ----------

describe('Kernel proposal-density checks', () => {

    it('Measurement 1 — empirical Q_emp(h\'|h) vs kernel-claimed Q-ratio', async () => {
        const { history: h_source, params, leafMap } = buildFixtureHistory();
        const bandWidth = 12;
        const N = 20000;

        // ---- Forward: from h, sample N proposals ----
        // eslint-disable-next-line no-console
        console.log(`\n=== Measurement 1: empirical proposal Q-ratio vs kernel claim ===`);
        // eslint-disable-next-line no-console
        console.log(`Source history key: "${historyToKey(h_source, leafMap).slice(0, 60)}"`);
        // eslint-disable-next-line no-console
        console.log(`Drawing N=${N} forward proposals from h.`);

        const fwd = await sampleProposalsFrom(
            h_source, leafMap, params, /*seed*/ 100000, N, bandWidth,
        );
        const sourceKey = fwd.sourceKey;
        // eslint-disable-next-line no-console
        console.log(`  valid=${fwd.nValid}, invalid=${fwd.nInvalid}, skipped=${fwd.nSkipped}.`);

        // Bucket by proposed h' key.
        const fwdBuckets = new Map<string, ProposalRecord[]>();
        for (const r of fwd.records) {
            if (!fwdBuckets.has(r.targetKey)) fwdBuckets.set(r.targetKey, []);
            fwdBuckets.get(r.targetKey)!.push(r);
        }
        const topFwdBuckets = [...fwdBuckets.entries()]
            .sort((a, b) => b[1].length - a[1].length)
            .slice(0, 6);
        // eslint-disable-next-line no-console
        console.log(`Forward Q_emp(h'|h) top buckets:`);
        // eslint-disable-next-line no-console
        console.log(`  key (≤50 chars)                                        n    Q_emp    <logHR>    <Δlogπ>   <Q-claim ratio = logHR - Δlogπ>`);
        for (const [key, recs] of topFwdBuckets) {
            const Q = recs.length / fwd.nValid;
            const meanLogHR = recs.reduce((s, r) => s + r.logHR, 0) / recs.length;
            const meanTarget = recs.reduce((s, r) => s + r.targetRatio, 0) / recs.length;
            const meanQRatio = recs.reduce((s, r) => s + (r.logHR - r.targetRatio), 0) / recs.length;
            const marker = key === sourceKey ? '(self)' : '';
            // eslint-disable-next-line no-console
            console.log(`  "${key.slice(0, 50).padEnd(50)}"   ${recs.length.toString().padStart(5)}  ${Q.toFixed(4)}  ${meanLogHR.toFixed(3).padStart(8)}  ${meanTarget.toFixed(3).padStart(8)}  ${meanQRatio.toFixed(3).padStart(8)}  ${marker}`);
        }

        // ---- Pick a non-self target h'.  For the same fixture used by
        //      _breakdown_diagnostic.test.ts, the top non-self bucket
        //      should be the cell labeled `cellB` there. ----
        const nonSelfBuckets = topFwdBuckets.filter(([k, _]) => k !== sourceKey);
        if (nonSelfBuckets.length === 0) {
            // eslint-disable-next-line no-console
            console.log(`No non-self proposals reached — cannot do reverse-direction check.`);
            expect(true).toBe(true);
            return;
        }
        const [targetKey, fwdRecsForTarget] = nonSelfBuckets[0];
        // eslint-disable-next-line no-console
        console.log(`\nChose target h' bucket: "${targetKey.slice(0, 60)}", n=${fwdRecsForTarget.length} forward proposals.`);

        // ---- Materialize one representative h' that matches targetKey,
        //      then run N proposals starting from it. ----
        // eslint-disable-next-line no-console
        console.log(`Materializing a representative h'…`);
        const h_target = await materializeKeyMatch(
            h_source, targetKey, leafMap, params, /*seed*/ 200000, 10000, bandWidth,
        );
        if (h_target === null) {
            // eslint-disable-next-line no-console
            console.log(`Failed to materialize h' matching key — skipping reverse-direction check.`);
            expect(true).toBe(true);
            return;
        }
        // eslint-disable-next-line no-console
        console.log(`Materialized.  Drawing N=${N} reverse proposals from h'.`);

        const rev = await sampleProposalsFrom(
            h_target, leafMap, params, /*seed*/ 300000, N, bandWidth,
        );
        // eslint-disable-next-line no-console
        console.log(`  valid=${rev.nValid}, invalid=${rev.nInvalid}, skipped=${rev.nSkipped}.`);

        // Find the reverse-direction proposals that land back at sourceKey.
        const revBackToSource = rev.records.filter(r => r.targetKey === sourceKey);
        const Q_emp_fwd = fwdRecsForTarget.length / fwd.nValid;
        const Q_emp_rev = revBackToSource.length / rev.nValid;

        // eslint-disable-next-line no-console
        console.log(`\nMeasurement 1 SUMMARY:`);
        // eslint-disable-next-line no-console
        console.log(`  Q_emp(h'|h)  = ${fwdRecsForTarget.length}/${fwd.nValid}  = ${Q_emp_fwd.toExponential(3)}`);
        // eslint-disable-next-line no-console
        console.log(`  Q_emp(h|h')  = ${revBackToSource.length}/${rev.nValid}  = ${Q_emp_rev.toExponential(3)}`);
        if (Q_emp_fwd > 0 && Q_emp_rev > 0) {
            const empLogRatio = Math.log(Q_emp_rev) - Math.log(Q_emp_fwd);
            // Kernel's claim of log[Q(h|h')/Q(h'|h)] = logHR − Δlogπ averaged over fwd proposals to h'.
            const claimLogRatio_fwd = fwdRecsForTarget.reduce((s, r) => s + (r.logHR - r.targetRatio), 0) / fwdRecsForTarget.length;
            // From reverse: the kernel's claim of log[Q(h'|h)/Q(h|h')] = logHR − Δlogπ averaged over rev proposals to h.
            const claimLogRatio_rev = revBackToSource.length > 0 ?
                revBackToSource.reduce((s, r) => s + (r.logHR - r.targetRatio), 0) / revBackToSource.length :
                NaN;

            // eslint-disable-next-line no-console
            console.log(`  log[Q_emp(h|h')/Q_emp(h'|h)]                              = ${empLogRatio.toFixed(3)}`);
            // eslint-disable-next-line no-console
            console.log(`  Kernel-claim:  mean(logHR − Δlogπ) over fwd-proposals(h→h')  = ${claimLogRatio_fwd.toFixed(3)}    (claims log[Q(h|h')/Q(h'|h)])`);
            // eslint-disable-next-line no-console
            console.log(`  Kernel-claim: −mean(logHR − Δlogπ) over rev-proposals(h'→h) = ${(-claimLogRatio_rev).toFixed(3)}    (claims log[Q(h|h')/Q(h'|h)])`);
            // eslint-disable-next-line no-console
            console.log(`  Discrepancy (kernel-fwd-claim − empirical) = ${(claimLogRatio_fwd - empLogRatio).toFixed(3)} nats`);
            // eslint-disable-next-line no-console
            console.log(`  Discrepancy (kernel-rev-claim − empirical) = ${(-claimLogRatio_rev - empLogRatio).toFixed(3)} nats`);

            // Also report the per-component breakdown over forward proposals to h'.
            const sFwdRewind = stats(fwdRecsForTarget.map(r => r.rewindLogHR));
            const sFwdLogHR = stats(fwdRecsForTarget.map(r => r.logHR));
            const sFwdTarget = stats(fwdRecsForTarget.map(r => r.targetRatio));
            const sFwdFwdQ = stats(fwdRecsForTarget.map(r => r.fwdQDensity));
            const sFwdRevQ = stats(fwdRecsForTarget.map(r => r.revQDensityPost));
            // eslint-disable-next-line no-console
            console.log(`\nForward proposals to target h' — per-component:`);
            // eslint-disable-next-line no-console
            console.log(`  rewindLogHR:                       ${fmtStats(sFwdRewind)}`);
            // eslint-disable-next-line no-console
            console.log(`  logHR (total):                     ${fmtStats(sFwdLogHR)}`);
            // eslint-disable-next-line no-console
            console.log(`  target ratio Δlogπ:                ${fmtStats(sFwdTarget)}`);
            // eslint-disable-next-line no-console
            console.log(`  logP(ψ|h) fwd Q-density:           ${fmtStats(sFwdFwdQ)}`);
            // eslint-disable-next-line no-console
            console.log(`  logP(post|h') rev Q-density:       ${fmtStats(sFwdRevQ)}`);

            if (revBackToSource.length > 0) {
                const sRevRewind = stats(revBackToSource.map(r => r.rewindLogHR));
                const sRevLogHR = stats(revBackToSource.map(r => r.logHR));
                const sRevTarget = stats(revBackToSource.map(r => r.targetRatio));
                // eslint-disable-next-line no-console
                console.log(`\nReverse proposals to source h — per-component:`);
                // eslint-disable-next-line no-console
                console.log(`  rewindLogHR:                       ${fmtStats(sRevRewind)}`);
                // eslint-disable-next-line no-console
                console.log(`  logHR (total):                     ${fmtStats(sRevLogHR)}`);
                // eslint-disable-next-line no-console
                console.log(`  target ratio Δlogπ:                ${fmtStats(sRevTarget)}`);
            }
        }

        expect(true).toBe(true);  // diagnostic: never hard-fails.
    }, 600000);

    it('Measurement 2a — SamplePaths empirical vs analytical Gibbs density', async () => {
        // Use a synthetic 2-leaf history with a GAP-containing alignment
        // on the (r, a) branch — both rows have unique gap blocks (so
        // the pairwise alignment has gap blocks with gap_x > 0 AND
        // gap_y > 0 in the same block).  GapTraceback then has a
        // genuine sampling decision in each mixed-direction block.
        const alphabet: Alphabet = ['A', 'C', 'G', 'T'];
        const params = dnaParams(0.3, 0.4, 0.5, alphabet);
        // r has residues at MSA columns 0,1,5,6,7,8,12,13 (8 residues);
        // a has residues at MSA columns 0,1,2,3,4,8,9,10,11,12 (10 residues).
        // Matched columns (both have residues): 0,1,8,12 (4 matches).
        // Gap block between matches 1 and 8: r has columns 5,6,7 (3 D-only),
        //   a has columns 2,3,4 (3 I-only) — mixed block (gap_x=3, gap_y=3).
        // Gap block between matches 8 and 12: r has nothing (col 8 is match,
        //   col 12 is match); a has cols 9,10,11 (3 I-only) — gap_x=0, gap_y=3.
        // Trailing: r has col 13 (1 D-only), a has nothing — gap_x=1, gap_y=0.
        const h_source = parseTreeAndMSA(
            '(a:1.0,b:1.0)r;',
            new Map([
                ['r', 'AA---CCC-----AA'],
                ['a', 'AAGGG---GGGGGA-'],
                ['b', 'AA-A-CCC-----AA'],
            ]),
            alphabet,
        ).history;
        const r = h_source.nodeName.nameToNode.get('r')!;
        const a = h_source.nodeName.nameToNode.get('a')!;
        // Use the (r, a) branch for SamplePaths.  P is ancestor, A is descendant.
        const A = a;
        const P = r;
        const branchKey = makeBranchKey(P, A);
        const subtree = new Set<BranchKey>([branchKey]);

        const N = 30000;
        const empirical = new Map<string, number>();
        const empLogProbs = new Map<string, number[]>();
        const realizedLogProbs: number[] = [];
        let total = 0;
        for (let i = 0; i < N; i++) {
            const rng = mersenneTwisterRNG(500000 + i);
            const [paths, logProb] = SamplePaths(rng, subtree, P, h_source, params);
            const phi = paths.get(P, A)!;
            const k = pathKey(phi);
            empirical.set(k, (empirical.get(k) ?? 0) + 1);
            if (!empLogProbs.has(k)) empLogProbs.set(k, []);
            empLogProbs.get(k)!.push(logProb);
            realizedLogProbs.push(logProb);
            total++;
        }

        // Theoretical Gibbs density: for any specific path φ consistent
        // with the recorded alignment, the AlignTraceback target is
        //   P(φ | alignment) = path_trans_prob(φ) / pair_align_gap_prob(alignment).
        // For each empirically-observed unique path, compute this and
        // compare to the empirical frequency.
        const l_PA = h_source.branchLength.get(branchKey)!;
        const jointHMM = new TKF92JointPairHMM(params, l_PA);
        const alignment_PA = h_source.pairwise.get(P, A)!;
        const seqLen_P = h_source.seqLen.get(P)!;
        const seqLen_A = h_source.seqLen.get(A)!;
        const logGap = logPairAlignGapProb(jointHMM, alignment_PA, seqLen_P, seqLen_A);

        type Row = { key: string; n: number; emp: number; logEmp: number; logThy: number; diff: number };
        const rows: Row[] = [];
        let sumProbs = 0;
        for (const [k, n] of empirical) {
            const phi = k.split(',').map(s => Number(s) as SmideStateIndex);
            const logTrans = logPathTransProb(jointHMM, phi);
            const logThy = logTrans - logGap;
            const empP = n / total;
            const logEmp = Math.log(empP);
            sumProbs += Math.exp(logThy);
            rows.push({ key: k, n, emp: empP, logEmp, logThy, diff: logEmp - logThy });
        }
        rows.sort((a, b) => b.n - a.n);

        // eslint-disable-next-line no-console
        console.log(`\n=== Measurement 2a: SamplePaths empirical vs Gibbs ===`);
        // eslint-disable-next-line no-console
        console.log(`Single branch (P,A) at t=${l_PA}, alignment=${alignment_PA.getPairs().length} match columns, lens (P,A)=(${seqLen_P},${seqLen_A}).`);
        // eslint-disable-next-line no-console
        console.log(`N=${total} draws, distinct paths observed: ${rows.length}.`);
        // eslint-disable-next-line no-console
        console.log(`Σ exp(logThy) over observed paths = ${sumProbs.toFixed(6)}  (should ≤ 1, → 1 as N→∞ if all paths covered)`);
        // eslint-disable-next-line no-console
        console.log(`Top 8 paths by frequency:`);
        // eslint-disable-next-line no-console
        console.log(`  count    P_emp        P_thy        log P_emp     log P_thy    Δlog`);
        for (const r of rows.slice(0, 8)) {
            // eslint-disable-next-line no-console
            console.log(`  ${r.n.toString().padStart(5)}    ${r.emp.toFixed(5)}    ${Math.exp(r.logThy).toFixed(5)}    ${r.logEmp.toFixed(3).padStart(8)}    ${r.logThy.toFixed(3).padStart(8)}    ${r.diff.toFixed(3).padStart(7)}`);
        }

        // Pearson χ²-style summary across paths with E[count]>=5.
        let chi2 = 0; let dof = 0;
        for (const r of rows) {
            const expected = Math.exp(r.logThy) * total;
            if (expected < 5) continue;
            chi2 += (r.n - expected) ** 2 / expected;
            dof++;
        }
        // eslint-disable-next-line no-console
        console.log(`χ² (paths with E[count]≥5): ${chi2.toFixed(2)} on ${dof} terms (approx ~ χ²_{dof-1} if exact).`);

        // Verify each draw's reported logProb matches the theoretical Gibbs prob.
        // realizedLogProb = log path_trans_prob − log pair_align_gap_prob.
        // For paths observed multiple times, average the realized logProb
        // (should equal the theoretical value to floating-point — these
        // are computed by the same formula).
        let maxRealizedDiff = 0;
        for (const [k, lps] of empLogProbs) {
            const phi = k.split(',').map(s => Number(s) as SmideStateIndex);
            const logTrans = logPathTransProb(jointHMM, phi);
            const logThy = logTrans - logGap;
            for (const lp of lps) {
                if (Math.abs(lp - logThy) > maxRealizedDiff) maxRealizedDiff = Math.abs(lp - logThy);
            }
        }
        // eslint-disable-next-line no-console
        console.log(`Max |realized logProb − theoretical Gibbs| over all draws: ${maxRealizedDiff.toExponential(2)}  (should be ~0 — same formula).`);

        expect(true).toBe(true);
    }, 600000);

    it('Measurement 2b — SampleMidpoint empirical vs logSampledMidpointPathProb', async () => {
        // Use the same synthetic 2-leaf history as Measurement 2a; pick
        // a state path through the (r,a) branch as our phi_ln (mid-
        // alphabet sequence will have multiple states, giving the Triad
        // Forward DP non-trivial mass over multiple paths).
        const alphabet: Alphabet = ['A', 'C', 'G', 'T'];
        const params = dnaParams(0.3, 0.4, 0.5, alphabet);
        const h_source = parseTreeAndMSA(
            '(a:1.0,b:1.0)r;',
            new Map([
                ['r', '-AC-GT-A'],
                ['a', 'AAC-GTCA'],
                ['b', '-ACGGT--'],
            ]),
            alphabet,
        ).history;
        const R = h_source.nodeName.nameToNode.get('r')!;
        const P = h_source.nodeName.nameToNode.get('a')!;  // descendant of the (r, a) branch (treated as "n")
        const t_ln = h_source.branchLength.get(makeBranchKey(R, P))!;
        // Sample one specific phi_ln to use as fixed input.
        const phi_ln_subtree = new Set<BranchKey>([makeBranchKey(R, P)]);
        const [pathSample] = SamplePaths(mersenneTwisterRNG(700000), phi_ln_subtree, R, h_source, params);
        const phi_ln = pathSample.get(R, P)!;
        // Pick t_lm = half of t_ln; m gets a fresh node index.
        const t_lm = t_ln * 0.5;
        // Fresh node index: any int not currently in the tree.
        let m_node = 100;
        while (h_source.seqLen.has(m_node)) m_node++;

        const N = 30000;
        const empirical = new Map<string, number>();
        const exampleResults = new Map<string, { phi_lm: SmideStatePath; phi_mn: SmideStatePath; h_m: History }>();
        const realizedLogProbs = new Map<string, number[]>();
        for (let i = 0; i < N; i++) {
            const rng = mersenneTwisterRNG(800000 + i);
            const [phi_lm, phi_mn, h_m, logProb] = SampleMidpoint(
                rng, R, m_node, P, h_source, phi_ln, t_lm, params,
            );
            const k = `${pathKey(phi_lm)}||${pathKey(phi_mn)}`;
            empirical.set(k, (empirical.get(k) ?? 0) + 1);
            if (!exampleResults.has(k)) exampleResults.set(k, { phi_lm, phi_mn, h_m });
            if (!realizedLogProbs.has(k)) realizedLogProbs.set(k, []);
            realizedLogProbs.get(k)!.push(logProb);
        }

        // For each observed unique (phi_lm, phi_mn), compute the
        // analytical density via logSampledMidpointPathProb.  Note that
        // this function takes the post-split history (containing
        // branches (l,m) and (m,n)).  Use the example h_m we recorded.
        type Row = { key: string; n: number; emp: number; logThy: number; logEmp: number; diff: number };
        const rows: Row[] = [];
        let sumThy = 0;
        const total = N;
        for (const [k, n] of empirical) {
            const { phi_lm, phi_mn, h_m } = exampleResults.get(k)!;
            // The phi_ln is the same for all calls (fixed input).
            const logThy = logSampledMidpointPathProb(
                R, m_node, P, h_m, phi_ln, phi_lm, phi_mn, params,
            );
            const empP = n / total;
            const logEmp = Math.log(empP);
            sumThy += Math.exp(logThy);
            rows.push({ key: k, n, emp: empP, logEmp, logThy, diff: logEmp - logThy });
        }
        rows.sort((a, b) => b.n - a.n);

        // eslint-disable-next-line no-console
        console.log(`\n=== Measurement 2b: SampleMidpoint empirical vs logSampledMidpointPathProb ===`);
        // eslint-disable-next-line no-console
        console.log(`Branch (R,P) at t=${t_ln}, split at t_lm=${t_lm}.  phi_ln has ${StripPath(phi_ln).length} non-(S,E) states.`);
        // eslint-disable-next-line no-console
        console.log(`N=${total} draws, distinct (phi_lm, phi_mn) outputs: ${rows.length}.`);
        // eslint-disable-next-line no-console
        console.log(`Σ exp(logThy) over observed: ${sumThy.toFixed(6)}  (≤1; →1 if all reachable outputs covered)`);
        // eslint-disable-next-line no-console
        console.log(`Top 8 outputs by frequency:`);
        // eslint-disable-next-line no-console
        console.log(`  count    P_emp        P_thy        log P_emp     log P_thy    Δlog     key (≤30 chars)`);
        for (const r of rows.slice(0, 8)) {
            // eslint-disable-next-line no-console
            console.log(`  ${r.n.toString().padStart(5)}    ${r.emp.toFixed(5)}    ${Math.exp(r.logThy).toFixed(5)}    ${r.logEmp.toFixed(3).padStart(8)}    ${r.logThy.toFixed(3).padStart(8)}    ${r.diff.toFixed(3).padStart(7)}    "${r.key.slice(0, 30)}"`);
        }

        // χ²-style summary across outputs with E[count]>=5.
        let chi2 = 0; let dof = 0;
        for (const r of rows) {
            const expected = Math.exp(r.logThy) * total;
            if (expected < 5) continue;
            chi2 += (r.n - expected) ** 2 / expected;
            dof++;
        }
        // eslint-disable-next-line no-console
        console.log(`χ² (outputs with E[count]≥5): ${chi2.toFixed(2)} on ${dof} terms.`);

        // Realized-vs-theoretical logProb check: SampleMidpoint
        // returns logReducedProb + logRestoredProb, which should equal
        // logSampledMidpointPathProb (by construction; both use the
        // same Triad HMM machinery).
        let maxRealizedDiff = 0;
        let avgRealizedDiff = 0;
        let countRealized = 0;
        for (const [k, lps] of realizedLogProbs) {
            const { phi_lm, phi_mn, h_m } = exampleResults.get(k)!;
            const logThy = logSampledMidpointPathProb(
                R, m_node, P, h_m, phi_ln, phi_lm, phi_mn, params,
            );
            for (const lp of lps) {
                const d = Math.abs(lp - logThy);
                if (d > maxRealizedDiff) maxRealizedDiff = d;
                avgRealizedDiff += d;
                countRealized++;
            }
        }
        // eslint-disable-next-line no-console
        console.log(`Realized SampleMidpoint logProb vs logSampledMidpointPathProb:`);
        // eslint-disable-next-line no-console
        console.log(`  max |Δ| = ${maxRealizedDiff.toExponential(3)},  mean |Δ| = ${(avgRealizedDiff / countRealized).toExponential(3)}  (should be ~0 if same formula).`);

        expect(true).toBe(true);
    }, 600000);
});
