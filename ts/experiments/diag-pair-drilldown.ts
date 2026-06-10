/**
 * Per-pair Q & α drilldown for the specific high-bias pair:
 *   dom_M1   (logπ=-15.51, 25× over-visited)  ←→  minor_M1 (logπ=-25.28, 26× over-visited)
 *
 * Run AS chain on bimodal fixture; track every proposal between these two
 * specific histories.  For each direction report:
 *   - empirical Q (N_prop / N_visits)
 *   - empirical α (N_acc / N_prop)
 *   - kernel's claimed mean logHR
 *   - kernel's claimed Q-ratio = mean logHR - Δlogπ
 *
 * If kernel's claimed Q-ratio (for h_dom → h_minor) is INCONSISTENT with
 * the empirical Q-ratio at this pair, the per-history Q-density is buggy.
 *
 * Run: STAT_NUM_ITER=300000 npx tsx ts/experiments/diag-pair-drilldown.ts
 */
import * as fs from 'fs';
import * as path from 'path';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { History, BuildMSA, parseTreeAndMSA } from '../history';
import { runMCMC, MoveType } from '../mcmc-runner';

const FIXTURE_ROOT = path.join(process.cwd(), 'experiments', 'oracle', 'fixtures', 'cases');

function dnaParams(lambda: number, mu: number, r: number, alphabet: Alphabet): TKF92Params {
    const mapping = createDummyAlphabetMapping(alphabet);
    const k = alphabet.length;
    const Q = new DenseRateMatrix(mapping);
    for (let i = 0; i < k; i++) for (let j = 0; j < k; j++) if (i !== j) Q.setRate(i, j, 1/k);
    Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda, mu, r } };
}

function fullHistoryKey(h: History): string {
    const msa = BuildMSA(h);
    const nodes = [...h.nodeName.nodeToName.keys()].sort((a, b) => a - b);
    const cursor = new Map<number, number>(nodes.map(n => [n, 0]));
    const cols: string[] = [];
    for (const col of msa) {
        const entries: string[] = [];
        for (const n of nodes) {
            if (col.has(n)) {
                entries.push(`${n}@${cursor.get(n)!}`);
                cursor.set(n, cursor.get(n)! + 1);
            }
        }
        cols.push(entries.join(','));
    }
    return cols.join('|');
}

interface BD {
    logProbSampledPathsFwd: number;
    rewindLogHR: number;
    logSampledPathsProbRev_usingPostRebuild: number;
    logTargetHistory: number;
    logTargetHistoryPrime: number;
}

async function main() {
    const NUM_ITER = parseInt(process.env.STAT_NUM_ITER ?? '500000', 10);
    const BURN_IN = parseInt(process.env.STAT_BURN_IN ?? '5000', 10);
    const SEED = parseInt(process.env.STAT_SEED ?? '20260524', 10);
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

    // The two states of interest.
    const KEY_DOM = '0@0,4@0|0@1,4@1|0@2,1@0,3@0,4@2|0@3,1@1,3@1,4@3';
    const KEY_MIN = '0@0,4@0|0@1|4@1|0@2,1@0,3@0,4@2|0@3,1@1,3@1,4@3';

    // Generic pair-drilldown state.
    interface PairStats { nProp: number; nAcc: number; sumLogHR: number; sumAlphaPred: number; sumLogRewind: number; sumLogSPfwd: number; sumLogSPrev: number; sumLogTarget: number; sumLogTargetPrime: number; sumLogHRNonInf: number; nLogHRNonInf: number; nInfLogHR: number; nNaNLogHR: number }
    function newStats(): PairStats { return { nProp: 0, nAcc: 0, sumLogHR: 0, sumAlphaPred: 0, sumLogRewind: 0, sumLogSPfwd: 0, sumLogSPrev: 0, sumLogTarget: 0, sumLogTargetPrime: 0, sumLogHRNonInf: 0, nLogHRNonInf: 0, nInfLogHR: 0, nNaNLogHR: 0 }; }

    const stats = new Map<string, PairStats>();  // pairKey → stats
    const visitCounts = new Map<string, number>();
    const logPiPerHistory = new Map<string, number>();

    function recordTransition(srcKey: string, tgtKey: string, accepted: boolean, b: BD) {
        const pairKey = `${srcKey}->${tgtKey}`;
        let s = stats.get(pairKey);
        if (!s) { s = newStats(); stats.set(pairKey, s); }
        s.nProp++;
        if (accepted) s.nAcc++;
        const logHR = b.rewindLogHR + b.logSampledPathsProbRev_usingPostRebuild - b.logProbSampledPathsFwd + b.logTargetHistoryPrime - b.logTargetHistory;
        s.sumLogHR += logHR;
        s.sumAlphaPred += Math.min(1, Math.exp(logHR));
        s.sumLogRewind += b.rewindLogHR;
        s.sumLogSPfwd += b.logProbSampledPathsFwd;
        s.sumLogSPrev += b.logSampledPathsProbRev_usingPostRebuild;
        s.sumLogTarget += b.logTargetHistory;
        s.sumLogTargetPrime += b.logTargetHistoryPrime;
        if (Number.isNaN(logHR)) s.nNaNLogHR++;
        else if (!Number.isFinite(logHR)) s.nInfLogHR++;
        else { s.sumLogHRNonInf += logHR; s.nLogHRNonInf++; }
    }

    const onProposal = (
        h_pre: History, h_proposed: History,
        iter: number, moveType: MoveType, accepted: boolean, breakdown: unknown,
    ) => {
        if (iter < BURN_IN) return;
        if (moveType !== 'alignSubtree') return;
        if (breakdown === undefined) return;
        const b = breakdown as BD;
        const srcKey = fullHistoryKey(h_pre);
        const tgtKey = fullHistoryKey(h_proposed);
        visitCounts.set(srcKey, (visitCounts.get(srcKey) ?? 0) + 1);
        if (!logPiPerHistory.has(srcKey)) logPiPerHistory.set(srcKey, b.logTargetHistory);
        if (!logPiPerHistory.has(tgtKey)) logPiPerHistory.set(tgtKey, b.logTargetHistoryPrime);
        recordTransition(srcKey, tgtKey, accepted, b);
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

    // Report on the specific pair.
    const Nv_dom = visitCounts.get(KEY_DOM) ?? 0;
    const Nv_min = visitCounts.get(KEY_MIN) ?? 0;
    const logPi_dom = logPiPerHistory.get(KEY_DOM) ?? NaN;
    const logPi_min = logPiPerHistory.get(KEY_MIN) ?? NaN;
    process.stderr.write(`\nSource states:\n`);
    process.stderr.write(`  DOM:   visits=${Nv_dom}, logπ=${logPi_dom.toFixed(3)}, key=${KEY_DOM}\n`);
    process.stderr.write(`  MINOR: visits=${Nv_min}, logπ=${logPi_min.toFixed(3)}, key=${KEY_MIN}\n`);
    process.stderr.write(`  Δlogπ (min - dom) = ${(logPi_min - logPi_dom).toFixed(3)}\n`);
    process.stderr.write(`  visit ratio (dom/min) = ${(Nv_dom/Math.max(Nv_min, 1)).toFixed(2)}, target ratio = ${Math.exp(logPi_dom - logPi_min).toFixed(2)}, bias = ${((Nv_dom/Math.max(Nv_min, 1)) / Math.exp(logPi_dom - logPi_min)).toFixed(3)}\n`);

    function showPair(srcKey: string, tgtKey: string, srcLabel: string, tgtLabel: string) {
        const fwd = stats.get(`${srcKey}->${tgtKey}`);
        if (!fwd) { process.stderr.write(`  ${srcLabel} → ${tgtLabel}: no proposals\n`); return; }
        const Nv = visitCounts.get(srcKey) ?? 1;
        const Q_emp = fwd.nProp / Nv;
        const alpha_emp = fwd.nProp > 0 ? fwd.nAcc / fwd.nProp : 0;
        const alpha_pred = fwd.nProp > 0 ? fwd.sumAlphaPred / fwd.nProp : 0;
        const meanLogHR = fwd.nProp > 0 ? fwd.sumLogHR / fwd.nProp : NaN;
        const meanLogHR_nonInf = fwd.nLogHRNonInf > 0 ? fwd.sumLogHRNonInf / fwd.nLogHRNonInf : NaN;
        const meanLogRewind = fwd.sumLogRewind / Math.max(fwd.nProp, 1);
        const meanLogSPfwd = fwd.sumLogSPfwd / Math.max(fwd.nProp, 1);
        const meanLogSPrev = fwd.sumLogSPrev / Math.max(fwd.nProp, 1);
        process.stderr.write(`  ${srcLabel} → ${tgtLabel}:\n`);
        process.stderr.write(`     N_prop=${fwd.nProp}  N_acc=${fwd.nAcc}  N_inf_logHR=${fwd.nInfLogHR}  N_nan_logHR=${fwd.nNaNLogHR}\n`);
        process.stderr.write(`     Q_emp = N_prop/N_visits = ${fwd.nProp}/${Nv} = ${Q_emp.toExponential(3)}\n`);
        process.stderr.write(`     α_emp = N_acc/N_prop = ${alpha_emp.toFixed(4)}    α_pred (mean min(1, exp(logHR_i))) = ${alpha_pred.toFixed(4)}    ratio=${(alpha_emp/Math.max(alpha_pred, 1e-12)).toFixed(3)}\n`);
        process.stderr.write(`     mean logHR (all) = ${meanLogHR.toFixed(3)},  mean logHR (finite only) = ${meanLogHR_nonInf.toFixed(3)} (n=${fwd.nLogHRNonInf})\n`);
        process.stderr.write(`     Components: mean rewindLogHR=${meanLogRewind.toFixed(3)}  meanLogSPfwd=${meanLogSPfwd.toFixed(3)}  meanLogSPrev=${meanLogSPrev.toFixed(3)}\n`);
        process.stderr.write(`     Claimed log[Q(${srcLabel}|${tgtLabel}) / Q(${tgtLabel}|${srcLabel})] = mean(logHR_finite) - Δlogπ_finite\n`);
    }

    process.stderr.write(`\n=== Specific pair drilldown: DOM ↔ MINOR ===\n`);
    showPair(KEY_DOM, KEY_MIN, 'DOM', 'MINOR');
    showPair(KEY_MIN, KEY_DOM, 'MINOR', 'DOM');

    // Empirical Q-ratio from chain.
    const fwd = stats.get(`${KEY_DOM}->${KEY_MIN}`);
    const rev = stats.get(`${KEY_MIN}->${KEY_DOM}`);
    if (fwd && rev) {
        const Q_emp_dom_to_min = fwd.nProp / Nv_dom;
        const Q_emp_min_to_dom = rev.nProp / Nv_min;
        const emp_log_Q_ratio = Math.log(Q_emp_dom_to_min / Q_emp_min_to_dom);
        // Claimed Q-ratio = mean(logHR - Δlogπ) per pair.
        // For DOM → MIN: log[Q(DOM|MIN)/Q(MIN|DOM)] = mean(logHR(DOM→MIN)) - (logπ(MIN) - logπ(DOM))
        // For MIN → DOM (reciprocal): log[Q(MIN|DOM)/Q(DOM|MIN)] = mean(logHR(MIN→DOM)) - (logπ(DOM) - logπ(MIN))
        const mLogHR_fwd_finite = fwd.nLogHRNonInf > 0 ? fwd.sumLogHRNonInf / fwd.nLogHRNonInf : NaN;
        const mLogHR_rev_finite = rev.nLogHRNonInf > 0 ? rev.sumLogHRNonInf / rev.nLogHRNonInf : NaN;
        const dLogPi = logPi_min - logPi_dom;
        const claim_log_Q_DOMover_MIN_fwd = mLogHR_fwd_finite - dLogPi;       // claims log[Q(DOM|MIN)/Q(MIN|DOM)]
        const claim_log_Q_DOMover_MIN_rev = -(mLogHR_rev_finite + dLogPi);    // -log[Q(MIN|DOM)/Q(DOM|MIN)] = log[Q(DOM|MIN)/Q(MIN|DOM)]
        // Empirical Q ratio: log[Q_emp(MIN|DOM)/Q_emp(DOM|MIN)] = emp_log_Q_ratio.
        // For DB at chain target to hold, we'd need empirical Q ratio to match claimed.
        const empClaimsConsistent_fwd = claim_log_Q_DOMover_MIN_fwd + emp_log_Q_ratio; // should be 0 if claimed == empirical (sign convention: claim is Q(DOM|MIN)/Q(MIN|DOM), emp_log_Q_ratio is log[Q(MIN|DOM)/Q(DOM|MIN)] = -log[Q(DOM|MIN)/Q(MIN|DOM)])
        process.stderr.write(`\n=== Q-ratio comparison ===\n`);
        process.stderr.write(`  Empirical:  Q_emp(MIN|DOM) = ${Q_emp_dom_to_min.toExponential(3)}, Q_emp(DOM|MIN) = ${Q_emp_min_to_dom.toExponential(3)}\n`);
        process.stderr.write(`             log[Q_emp(MIN|DOM) / Q_emp(DOM|MIN)] = ${emp_log_Q_ratio.toFixed(3)}\n`);
        process.stderr.write(`             -emp_log_ratio = log[Q_emp(DOM|MIN)/Q_emp(MIN|DOM)] = ${(-emp_log_Q_ratio).toFixed(3)}\n`);
        process.stderr.write(`  Kernel claim from FWD (DOM→MIN) (finite): log[Q(DOM|MIN)/Q(MIN|DOM)] = ${claim_log_Q_DOMover_MIN_fwd.toFixed(3)}\n`);
        process.stderr.write(`  Kernel claim from REV (MIN→DOM) (finite): log[Q(DOM|MIN)/Q(MIN|DOM)] = ${claim_log_Q_DOMover_MIN_rev.toFixed(3)}\n`);
        process.stderr.write(`  Discrepancy claim_fwd vs empirical: ${(claim_log_Q_DOMover_MIN_fwd - (-emp_log_Q_ratio)).toFixed(3)} nats\n`);
        process.stderr.write(`  Discrepancy claim_rev vs empirical: ${(claim_log_Q_DOMover_MIN_rev - (-emp_log_Q_ratio)).toFixed(3)} nats\n`);
    }
}

await main();
