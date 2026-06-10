/**
 * Phase 4 of the MCMC diagnostic protocol: per-(src, tgt) asymmetry
 * for the TOP-BIAS high-deviation histories.
 *
 * Uses the verified-injective history key (pairwise + seqs + seqLen).
 * Auto-identifies the highest-bias histories AFTER the chain finishes,
 * then dumps per-(src, tgt) incoming/outgoing stats with per-component
 * breakdown for each.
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
    for (let i = 0; i < k; i++) for (let j = 0; j < k; j++) if (i !== j) Q.setRate(i, j, 1/k);
    Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda, mu, r } };
}

/** Full history key: PW + SEQS + LENS.  Verified injective vs logπ. */
function fullHistoryKey(h: History): string {
    const nodes = [...h.nodeName.nodeToName.keys()].sort((a, b) => a - b);
    const parts: string[] = [];
    const treeBranches = [...h.tree].sort();
    const pwKeys: string[] = [];
    for (const bk of treeBranches) {
        const [a, b] = bk.split(',').map(Number);
        const pw = h.pairwise.get(a, b);
        if (!pw) continue;
        const pairs = pw.getPairs();
        pwKeys.push(`${bk}:${pairs.map(p => `${p[0]}-${p[1]}`).join(';')}`);
    }
    parts.push('PW=' + pwKeys.join('|'));
    const seqEntries: string[] = [];
    for (const n of nodes) {
        const s = h.seqs.get(n);
        seqEntries.push(`${n}=${s ?? '?'}`);
    }
    parts.push('SEQS=' + seqEntries.join(','));
    const lenEntries: string[] = [];
    for (const n of nodes) {
        const l = h.seqLen.get(n);
        lenEntries.push(`${n}=${l ?? '?'}`);
    }
    parts.push('LENS=' + lenEntries.join(','));
    return parts.join('||');
}

function matchKey(h: History, leafMap: Map<string, number>): string {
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

interface BD {
    logProbSampledPathsFwd: number;
    rewindLogHR: number;
    logSampledPathsProbRev_usingPostRebuild: number;
    logTargetHistory: number;
    logTargetHistoryPrime: number;
}

interface PairStats {
    nProp: number; nAcc: number;
    sumLogHR: number; sumAlphaPred: number;
    sumLogRewind: number; sumLogSPFwd: number; sumLogSPRev: number;
    sumLogTarget: number; sumLogTargetPrime: number;
}
function newStats(): PairStats { return {
    nProp: 0, nAcc: 0, sumLogHR: 0, sumAlphaPred: 0,
    sumLogRewind: 0, sumLogSPFwd: 0, sumLogSPRev: 0,
    sumLogTarget: 0, sumLogTargetPrime: 0,
}; }

async function main() {
    const NUM_ITER = parseInt(process.env.STAT_NUM_ITER ?? '500000', 10);
    const SEED = parseInt(process.env.STAT_SEED ?? '20260524', 10);
    const TOP_K = parseInt(process.env.STAT_TOP_K ?? '5', 10);
    const FIXTURE = 'marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_0101v01v01.json';

    const cTarget = JSON.parse(fs.readFileSync(path.join(FIXTURE_ROOT, FIXTURE), 'utf8'));
    const alphabet: Alphabet = ['0', '1'];
    const params = dnaParams(cTarget.params['insRate'], cTarget.params['delRate'], cTarget.params['r'], alphabet);

    const L = Math.max(cTarget.seq_A.length, cTarget.seq_B.length, cTarget.seq_C.length);
    const padA = cTarget.seq_A + '-'.repeat(L - cTarget.seq_A.length);
    const padB = cTarget.seq_B + '-'.repeat(L - cTarget.seq_B.length);
    const padC = cTarget.seq_C + '-'.repeat(L - cTarget.seq_C.length);
    const newick = `((A:${cTarget.params['t[A]']},B:${cTarget.params['t[B]']})P:${cTarget.params['t[P]']},C:${cTarget.params['t[C]']})R;`;
    const h0 = parseTreeAndMSA(newick, new Map([
        ['A', padA], ['B', padB], ['C', padC],
        ['P', '*'.repeat(L)], ['R', '*'.repeat(L)],
    ]), alphabet).history;
    const leafMap = new Map([['A', 0], ['B', 1], ['C', 2]]);

    const visits = new Map<string, number>();
    const logPi = new Map<string, number>();
    const bucket = new Map<string, string>();
    // Per-(src, tgt) stats for ALL transitions.
    const pairStats = new Map<string, PairStats>();

    const onProposal = (
        h_pre: History, h_proposed: History,
        iter: number, moveType: MoveType, accepted: boolean, breakdown: unknown,
    ) => {
        if (moveType !== 'alignSubtree') return;
        if (breakdown === undefined) return;
        const b = breakdown as BD;
        const srcKey = fullHistoryKey(h_pre);
        const tgtKey = fullHistoryKey(h_proposed);
        visits.set(srcKey, (visits.get(srcKey) ?? 0) + 1);
        if (!logPi.has(srcKey)) {
            logPi.set(srcKey, b.logTargetHistory);
            bucket.set(srcKey, matchKey(h_pre, leafMap));
        }
        if (!logPi.has(tgtKey)) {
            logPi.set(tgtKey, b.logTargetHistoryPrime);
            bucket.set(tgtKey, matchKey(h_proposed, leafMap));
        }
        const logHR = b.rewindLogHR + b.logSampledPathsProbRev_usingPostRebuild - b.logProbSampledPathsFwd + b.logTargetHistoryPrime - b.logTargetHistory;
        const alphaPred = Math.min(1, Math.exp(logHR));
        const pairKey = `${srcKey}||->||${tgtKey}`;
        let s = pairStats.get(pairKey);
        if (!s) { s = newStats(); pairStats.set(pairKey, s); }
        s.nProp++; if (accepted) s.nAcc++;
        s.sumLogHR += logHR; s.sumAlphaPred += alphaPred;
        s.sumLogRewind += b.rewindLogHR;
        s.sumLogSPFwd += b.logProbSampledPathsFwd;
        s.sumLogSPRev += b.logSampledPathsProbRev_usingPostRebuild;
        s.sumLogTarget += b.logTargetHistory;
        s.sumLogTargetPrime += b.logTargetHistoryPrime;
    };

    process.stderr.write(`Running ${NUM_ITER} AS-only iter on bimodal fixture (seed=${SEED})\n`);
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

    process.stderr.write(`\nTotal distinct histories: ${visits.size}\n`);

    // Compute per-history bias = (visit / exp(logπ)) / (median dominant ratio).
    // Use the median of top-10-most-visited as a reference for "expected" ratio.
    const histArr = [...visits.entries()].map(([k, v]) => ({ k, v, lp: logPi.get(k) ?? NaN, b: bucket.get(k) ?? '?', ratio: v / Math.exp(logPi.get(k) ?? -Infinity) }))
        .filter(h => Number.isFinite(h.ratio));
    histArr.sort((a, b) => b.v - a.v);
    const top10 = histArr.slice(0, 10);
    const refRatio = top10.length > 0 ? top10.map(h => h.ratio).sort((a, b) => a - b)[Math.floor(top10.length / 2)] : 1;
    const biased = histArr.map(h => ({ ...h, bias: h.ratio / refRatio })).filter(h => h.v >= 5).sort((a, b) => b.bias - a.bias);
    process.stderr.write(`Median visit/exp(logπ) over top-10-visited: ${refRatio.toExponential(3)}\n`);

    process.stderr.write(`\nTop ${TOP_K} highest-bias histories (with N≥5):\n`);
    process.stderr.write(`  rank  bucket  visits  logπ      visit/exp(logπ)  bias    key (≤60 chars)\n`);
    for (let i = 0; i < Math.min(TOP_K, biased.length); i++) {
        const h = biased[i];
        process.stderr.write(`  ${String(i+1).padStart(4)}  ${h.b.padEnd(6)}  ${String(h.v).padStart(6)}  ${h.lp.toFixed(3).padStart(8)}  ${h.ratio.toExponential(3).padStart(10)}  ${h.bias.toFixed(2).padStart(6)}×  ${h.k.slice(0, 60)}\n`);
    }

    // Phase 4: per-(src, tgt) drilldown for each top-bias history.
    for (let rank = 0; rank < Math.min(TOP_K, biased.length); rank++) {
        const tgt = biased[rank];
        process.stderr.write(`\n========== Drilldown #${rank+1}: bias=${tgt.bias.toFixed(2)}× bucket=${tgt.b} visits=${tgt.v} logπ=${tgt.lp.toFixed(3)} ==========\n`);
        process.stderr.write(`KEY: ${tgt.k}\n`);

        // Incoming: all (src → tgt) pairs
        const incoming: Array<{ srcKey: string; srcVisits: number; srcLogPi: number; srcBucket: string; stats: PairStats }> = [];
        for (const [pkey, stats] of pairStats) {
            const [sk, tk] = pkey.split('||->||');
            if (tk !== tgt.k) continue;
            if (sk === tgt.k) continue;
            incoming.push({ srcKey: sk, srcVisits: visits.get(sk) ?? 0, srcLogPi: logPi.get(sk) ?? NaN, srcBucket: bucket.get(sk) ?? '?', stats });
        }
        incoming.sort((a, b) => b.stats.nAcc - a.stats.nAcc);

        process.stderr.write(`\nINCOMING (src → tgt), top by N_acc:\n`);
        process.stderr.write(`  src_bucket  src_visits  src_logπ  N_prop  N_acc  α_emp  α_pred  emp/pred  mean_logHR  ΔlogPi  src_key (≤40)\n`);
        for (const i of incoming.slice(0, 8)) {
            const n = i.stats.nProp;
            const alpha_emp = n > 0 ? i.stats.nAcc / n : 0;
            const alpha_pred = n > 0 ? i.stats.sumAlphaPred / n : 0;
            const mLogHR = n > 0 ? i.stats.sumLogHR / n : NaN;
            const dLogPi = tgt.lp - i.srcLogPi;
            process.stderr.write(
                `  ${i.srcBucket.padEnd(8)}  ${String(i.srcVisits).padStart(10)}  ${i.srcLogPi.toFixed(2).padStart(7)}  ` +
                `${String(i.stats.nProp).padStart(6)}  ${String(i.stats.nAcc).padStart(5)}  ` +
                `${alpha_emp.toFixed(3)}  ${alpha_pred.toFixed(3)}  ${(alpha_emp/Math.max(alpha_pred, 1e-12)).toFixed(3).padStart(8)}  ` +
                `${mLogHR.toFixed(3).padStart(10)}  ${dLogPi.toFixed(3).padStart(7)}  ${i.srcKey.slice(0, 40)}\n`
            );
        }

        // Outgoing: all (tgt → tgt') pairs
        const outgoing: Array<{ tgtKey: string; tgtVisits: number; tgtLogPi: number; tgtBucket: string; stats: PairStats }> = [];
        for (const [pkey, stats] of pairStats) {
            const [sk, tk] = pkey.split('||->||');
            if (sk !== tgt.k) continue;
            if (tk === tgt.k) continue;
            outgoing.push({ tgtKey: tk, tgtVisits: visits.get(tk) ?? 0, tgtLogPi: logPi.get(tk) ?? NaN, tgtBucket: bucket.get(tk) ?? '?', stats });
        }
        outgoing.sort((a, b) => b.stats.nAcc - a.stats.nAcc);

        process.stderr.write(`\nOUTGOING (tgt → tgt'), top by N_acc:\n`);
        process.stderr.write(`  tgt_bucket  tgt_visits  tgt_logπ  N_prop  N_acc  α_emp  α_pred  emp/pred  mean_logHR  ΔlogPi  tgt_key (≤40)\n`);
        for (const o of outgoing.slice(0, 8)) {
            const n = o.stats.nProp;
            const alpha_emp = n > 0 ? o.stats.nAcc / n : 0;
            const alpha_pred = n > 0 ? o.stats.sumAlphaPred / n : 0;
            const mLogHR = n > 0 ? o.stats.sumLogHR / n : NaN;
            const dLogPi = o.tgtLogPi - tgt.lp;
            process.stderr.write(
                `  ${o.tgtBucket.padEnd(8)}  ${String(o.tgtVisits).padStart(10)}  ${o.tgtLogPi.toFixed(2).padStart(7)}  ` +
                `${String(o.stats.nProp).padStart(6)}  ${String(o.stats.nAcc).padStart(5)}  ` +
                `${alpha_emp.toFixed(3)}  ${alpha_pred.toFixed(3)}  ${(alpha_emp/Math.max(alpha_pred, 1e-12)).toFixed(3).padStart(8)}  ` +
                `${mLogHR.toFixed(3).padStart(10)}  ${dLogPi.toFixed(3).padStart(7)}  ${o.tgtKey.slice(0, 40)}\n`
            );
        }

        // For each reciprocal (src ↔ tgt) pair with both directions, dump:
        // - mean logHR per direction
        // - per-component breakdown
        // - sum (should ≈ 0 for DB at chain target)
        process.stderr.write(`\nReciprocal-pair component breakdown (only pairs with both directions ≥ 2 proposals):\n`);
        for (const i of incoming) {
            const out = pairStats.get(`${tgt.k}||->||${i.srcKey}`);
            if (!out) continue;
            if (i.stats.nProp < 2 || out.nProp < 2) continue;
            const fwd = i.stats;  // src → tgt
            const rev = out;       // tgt → src
            const dLogPi = tgt.lp - i.srcLogPi;
            const mLogTarget_fwd = fwd.sumLogTarget / fwd.nProp;
            const mLogTargetP_fwd = fwd.sumLogTargetPrime / fwd.nProp;
            const mLogTarget_rev = rev.sumLogTarget / rev.nProp;
            const mLogTargetP_rev = rev.sumLogTargetPrime / rev.nProp;
            const mLogRewind_fwd = fwd.sumLogRewind / fwd.nProp;
            const mLogRewind_rev = rev.sumLogRewind / rev.nProp;
            const mLogSPFwd_fwd = fwd.sumLogSPFwd / fwd.nProp;
            const mLogSPRev_fwd = fwd.sumLogSPRev / fwd.nProp;
            const mLogSPFwd_rev = rev.sumLogSPFwd / rev.nProp;
            const mLogSPRev_rev = rev.sumLogSPRev / rev.nProp;
            const mLogHR_fwd = fwd.sumLogHR / fwd.nProp;
            const mLogHR_rev = rev.sumLogHR / rev.nProp;
            process.stderr.write(`\n  src=${i.srcBucket} (vis=${i.srcVisits}, logπ=${i.srcLogPi.toFixed(2)}), ΔlogPi(tgt-src)=${dLogPi.toFixed(3)}\n`);
            process.stderr.write(`    direction  Nprop  Nacc  mlogTarget  mlogTargetPrime  mRewind  mSPFwd  mSPRev  mlogHR\n`);
            process.stderr.write(`    fwd(s→t):  ${String(fwd.nProp).padStart(5)}  ${String(fwd.nAcc).padStart(4)}  ${mLogTarget_fwd.toFixed(3).padStart(10)}  ${mLogTargetP_fwd.toFixed(3).padStart(15)}  ${mLogRewind_fwd.toFixed(3).padStart(7)}  ${mLogSPFwd_fwd.toFixed(3).padStart(7)}  ${mLogSPRev_fwd.toFixed(3).padStart(7)}  ${mLogHR_fwd.toFixed(3).padStart(7)}\n`);
            process.stderr.write(`    rev(t→s):  ${String(rev.nProp).padStart(5)}  ${String(rev.nAcc).padStart(4)}  ${mLogTarget_rev.toFixed(3).padStart(10)}  ${mLogTargetP_rev.toFixed(3).padStart(15)}  ${mLogRewind_rev.toFixed(3).padStart(7)}  ${mLogSPFwd_rev.toFixed(3).padStart(7)}  ${mLogSPRev_rev.toFixed(3).padStart(7)}  ${mLogHR_rev.toFixed(3).padStart(7)}\n`);
            process.stderr.write(`    Sums (should each ≈ 0 for symmetric per-direction averages):\n`);
            process.stderr.write(`      logHR(fwd)+logHR(rev) = ${(mLogHR_fwd + mLogHR_rev).toFixed(3)}\n`);
            process.stderr.write(`      ΔlogPi(fwd)+ΔlogPi(rev) = ${(mLogTargetP_fwd-mLogTarget_fwd + mLogTargetP_rev-mLogTarget_rev).toFixed(3)}\n`);
            process.stderr.write(`      mRewind(fwd)+mRewind(rev) = ${(mLogRewind_fwd + mLogRewind_rev).toFixed(3)}\n`);
            process.stderr.write(`      (SPRev-SPFwd)(fwd) + (SPRev-SPFwd)(rev) = ${((mLogSPRev_fwd - mLogSPFwd_fwd) + (mLogSPRev_rev - mLogSPFwd_rev)).toFixed(3)}\n`);
        }
    }
}

main();
