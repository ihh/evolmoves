/**
 * Comprehensive bias-table diagnostic. For the bimodal direct-repeat
 * fixture, run an AS-only chain for N iters. Then produce:
 *
 *   1. PER-STATE: visits, logπ, expected visits, z-score, bias factor.
 *   2. PER-(SRC, TGT) PAIR: proposed/accepted counts in both directions,
 *      mean logHR per direction, marginal flux (= α·Q·π).
 *   3. FLUX BALANCE: per pair, is forward flux equal to reverse flux
 *      (DB at chain stationary)? If not, list pairs by |flux imbalance|.
 *
 * Distinguishes "biased state" (wrong occupancy vs π) from "biased
 * transition" (Hastings ratio doesn't balance flow), addressing the
 * point that wrong HR on one transition perturbs both endpoint states.
 */
import * as fs from 'fs';
import * as path from 'path';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { History, parseTreeAndMSA } from '../history';
import { runMCMC, MoveType } from '../mcmc-runner';
import { mersenneTwisterRNG } from '../rng';

const FIXTURE_ROOT = path.join(process.cwd(), 'experiments', 'oracle', 'fixtures', 'cases');

function dnaParams(lambda: number, mu: number, r: number, alphabet: Alphabet): TKF92Params {
    const mapping = createDummyAlphabetMapping(alphabet);
    const k = alphabet.length;
    const Q = new DenseRateMatrix(mapping);
    for (let i = 0; i < k; i++) for (let j = 0; j < k; j++) if (i !== j) Q.setRate(i, j, 1 / k);
    Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda, mu, r } };
}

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
    return parts.join('||');
}

interface PairStat {
    nProposed: number;
    nAccepted: number;
    sumLogHR: number;
    sumAlphaPred: number;
    minLogHR: number;
    maxLogHR: number;
}
function newPairStat(): PairStat {
    return { nProposed: 0, nAccepted: 0, sumLogHR: 0, sumAlphaPred: 0, minLogHR: Infinity, maxLogHR: -Infinity };
}

async function main() {
    const N_CHAIN = parseInt(process.env.STAT_N_CHAIN ?? '200000', 10);
    const SEED = parseInt(process.env.STAT_SEED ?? '20260524', 10);
    const TOP_K = parseInt(process.env.STAT_TOP_K ?? '20', 10);
    const FIXTURE = 'marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_0101v01v01.json';

    const c = JSON.parse(fs.readFileSync(path.join(FIXTURE_ROOT, FIXTURE), 'utf8'));
    const alphabet: Alphabet = ['0', '1'];
    const params = dnaParams(c.params['insRate'], c.params['delRate'], c.params['r'], alphabet);

    const L = Math.max(c.seq_A.length, c.seq_B.length, c.seq_C.length);
    const padA = c.seq_A + '-'.repeat(L - c.seq_A.length);
    const padB = c.seq_B + '-'.repeat(L - c.seq_B.length);
    const padC = c.seq_C + '-'.repeat(L - c.seq_C.length);
    const newick = `((A:${c.params['t[A]']},B:${c.params['t[B]']})P:${c.params['t[P]']},C:${c.params['t[C]']})R;`;
    const h0 = parseTreeAndMSA(newick, new Map([
        ['A', padA], ['B', padB], ['C', padC],
        ['P', '*'.repeat(L)], ['R', '*'.repeat(L)],
    ]), alphabet).history;

    // PER-STATE: visits + logπ
    const visits = new Map<string, number>();
    const logPi = new Map<string, number>();
    // PER-PAIR (src, tgt): proposed/accepted counts + HR stats
    const pairFwd = new Map<string, Map<string, PairStat>>();  // src → tgt → stat

    interface BD {
        logTargetHistory: number;
        logTargetHistoryPrime: number;
        rewindLogHR: number;
        logProbSampledPathsFwd: number;
        logSampledPathsProbRev_usingPostRebuild: number;
    }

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
        if (!logPi.has(srcKey)) logPi.set(srcKey, b.logTargetHistory);
        if (!logPi.has(tgtKey)) logPi.set(tgtKey, b.logTargetHistoryPrime);
        // Reconstruct logHR from breakdown components.
        const logHR = b.rewindLogHR
                    + (b.logSampledPathsProbRev_usingPostRebuild - b.logProbSampledPathsFwd)
                    + (b.logTargetHistoryPrime - b.logTargetHistory);
        const alphaPred = Math.min(1, Math.exp(logHR));
        // Record proposed transition
        let row = pairFwd.get(srcKey);
        if (!row) { row = new Map(); pairFwd.set(srcKey, row); }
        let s = row.get(tgtKey);
        if (!s) { s = newPairStat(); row.set(tgtKey, s); }
        s.nProposed++;
        if (accepted) s.nAccepted++;
        s.sumLogHR += logHR;
        s.sumAlphaPred += alphaPred;
        if (logHR < s.minLogHR) s.minLogHR = logHR;
        if (logHR > s.maxLogHR) s.maxLogHR = logHR;
    };

    process.stderr.write(`Running chain ${N_CHAIN} iter (seed=${SEED})...\n`);
    await runMCMC(h0, {
        seed: SEED, numIterations: N_CHAIN, params,
        moveWeights: { alignSubtree: 1.0, pruneGraftAlign: 0, pruneGraft: 0, treeScale: 0, branchSlide: 0 },
        subtreeExpansionProb: 0.6, bandWidth: Infinity,
        thinning: 1, burnIn: 0, logScaleBound: 0.5,
        onProposal, skipSampledHistoriesStorage: true,
    });
    process.stderr.write(`Done. ${visits.size} distinct visited states.\n`);

    // Build bias table: for each visited state, compute z-score vs π
    // Normalize visits to a probability (since we don't know π's Z).
    // Use ratio = visits / exp(logπ) — should be constant under DB.
    const sumExpLogPi = [...logPi.values()].reduce((acc, lp) => acc + Math.exp(lp), 0);
    // We have only a SUBSET of states (those visited). For a proper expected
    // count, we'd need the full state space. Approximate: refRatio = median
    // of top-10-visited's ratio, treat as the "true" common multiplier.
    const rows: Array<{ key: string; visits: number; lp: number; ratio: number; bias: number; z: number }> = [];
    for (const [k, v] of visits) {
        const lp = logPi.get(k)!;
        const ratio = v / Math.exp(lp);
        rows.push({ key: k, visits: v, lp, ratio, bias: 1, z: 0 });
    }
    rows.sort((a, b) => b.visits - a.visits);
    const top10 = rows.slice(0, 10);
    const refRatio = top10.length > 0
        ? top10.map(h => h.ratio).sort((a, b) => a - b)[Math.floor(top10.length/2)]
        : 1;
    for (const r of rows) {
        r.bias = r.ratio / refRatio;
        const expected = Math.exp(r.lp) * refRatio;
        const sigma = Math.sqrt(expected);
        r.z = sigma > 0 ? (r.visits - expected) / sigma : 0;
    }
    rows.sort((a, b) => Math.abs(b.z) - Math.abs(a.z));

    process.stderr.write(`\n=== Bias table — top ${TOP_K} states by |z| (ref ratio = median of top-10-visited = ${refRatio.toExponential(3)}) ===\n`);
    process.stderr.write(`${'rank'.padStart(4)}  ${'visits'.padStart(7)}  ${'logπ'.padStart(10)}  ${'expected'.padStart(10)}  ${'z'.padStart(8)}  ${'bias×'.padStart(9)}  key(≤60)\n`);
    const biasedStates = rows.filter(r => Math.abs(r.z) > 3 && r.visits >= 3);
    for (let i = 0; i < Math.min(TOP_K, biasedStates.length); i++) {
        const r = biasedStates[i];
        const expected = Math.exp(r.lp) * refRatio;
        process.stderr.write(
            `${String(i+1).padStart(4)}  ${String(r.visits).padStart(7)}  ${r.lp.toFixed(3).padStart(10)}  ${expected.toFixed(2).padStart(10)}  ${r.z.toFixed(2).padStart(8)}  ${r.bias.toFixed(2).padStart(9)}  ${r.key.slice(0, 60)}\n`
        );
    }
    process.stderr.write(`Total biased states (|z|>3, n≥3): ${biasedStates.length}\n`);

    // For every (src, tgt) pair where ≥1 is biased AND nProp_F ≥ 5, check:
    //  - Q correctness: Q_emp ratio vs claimed log Q-ratio (= meanLogHR_F - ΔlogPi).
    //  - α correctness: α_emp vs predicted α (= mean min(1, exp(logHR))).
    //  - Direction-pair logHR(F) + logHR(R).
    //  - Stationary flux: nAcc(F) vs nAcc(R).
    const biasedKeySet = new Set(biasedStates.map(r => r.key));
    const allRowsForCategory: Array<{
        srcRank: number; tgtRank: number;
        srcWrong: boolean; tgtWrong: boolean;
        nPropF: number; nAccF: number; nPropR: number; nAccR: number;
        Q_emp_F: number; Q_emp_R: number;
        empLogQRatio: number; claimLogQRatio_F: number; claimLogQRatio_R: number;
        α_emp_F: number; α_pred_F: number;
        meanLogHR_F: number; meanLogHR_R: number;
        flux_diff: number; lpS: number; lpT: number;
        srcVisits: number; tgtVisits: number;
        srcKey: string; tgtKey: string;
    }> = [];
    const rankOf = new Map<string, number>();
    for (let i = 0; i < rows.length; i++) rankOf.set(rows[i].key, i + 1);

    for (const [srcKey, fwdRow] of pairFwd) {
        const srcVisits = visits.get(srcKey)!;
        const srcLp = logPi.get(srcKey)!;
        const srcWrong = biasedKeySet.has(srcKey);
        for (const [tgtKey, sFwd] of fwdRow) {
            if (srcKey === tgtKey) continue;
            if (sFwd.nProposed < 5) continue;
            const tgtWrong = biasedKeySet.has(tgtKey);
            if (!srcWrong && !tgtWrong) continue;  // skip pairs with both states OK
            const tgtVisits = visits.get(tgtKey) ?? 0;
            const tgtLp = logPi.get(tgtKey) ?? NaN;
            const sRev = pairFwd.get(tgtKey)?.get(srcKey);
            const nPropR = sRev?.nProposed ?? 0;
            const nAccR = sRev?.nAccepted ?? 0;
            const meanLogHR_R = sRev && sRev.nProposed > 0 ? sRev.sumLogHR / sRev.nProposed : NaN;
            const meanLogHR_F = sFwd.sumLogHR / sFwd.nProposed;
            const Q_emp_F = sFwd.nProposed / srcVisits;
            const Q_emp_R = tgtVisits > 0 ? nPropR / tgtVisits : 0;
            const empLogQRatio = (Q_emp_R > 0 && Q_emp_F > 0) ? Math.log(Q_emp_R / Q_emp_F) : NaN;
            const dLogPi = tgtLp - srcLp;
            const claimLogQRatio_F = meanLogHR_F - dLogPi;  // log[Q(src|tgt)/Q(tgt|src)] from F direction
            const claimLogQRatio_R = isNaN(meanLogHR_R) ? NaN : -(meanLogHR_R - (-dLogPi));
            const α_emp_F = sFwd.nProposed > 0 ? sFwd.nAccepted / sFwd.nProposed : 0;
            const α_pred_F = sFwd.nProposed > 0 ? sFwd.sumAlphaPred / sFwd.nProposed : 0;
            allRowsForCategory.push({
                srcRank: rankOf.get(srcKey) ?? -1,
                tgtRank: rankOf.get(tgtKey) ?? -1,
                srcWrong, tgtWrong,
                nPropF: sFwd.nProposed, nAccF: sFwd.nAccepted, nPropR, nAccR,
                Q_emp_F, Q_emp_R, empLogQRatio, claimLogQRatio_F, claimLogQRatio_R,
                α_emp_F, α_pred_F, meanLogHR_F, meanLogHR_R,
                flux_diff: sFwd.nAccepted - nAccR,
                lpS: srcLp, lpT: tgtLp, srcVisits, tgtVisits, srcKey, tgtKey,
            });
        }
    }

    // CATEGORY A: WRONG-WRONG with anomalous flux (|flux_diff| > 3·sqrt(nAcc_F+nAcc_R))
    process.stderr.write(`\n=== Category A: WRONG-WRONG pairs with anomalous flux ===\n`);
    const catA = allRowsForCategory.filter(r => r.srcWrong && r.tgtWrong)
        .map(r => ({ ...r, fluxZ: r.flux_diff / Math.sqrt(Math.max(1, r.nAccF + r.nAccR)) }))
        .filter(r => Math.abs(r.fluxZ) > 2)
        .sort((a, b) => Math.abs(b.fluxZ) - Math.abs(a.fluxZ));
    process.stderr.write(`srcR  tgtR  nProp_F  nAcc_F  nProp_R  nAcc_R  fluxZ  Q_emp_F  Q_emp_R  meanlogHR_F  meanlogHR_R  ΔlogPi  logπ(src)  logπ(tgt)\n`);
    for (const r of catA.slice(0, 30)) {
        process.stderr.write(`${String(r.srcRank).padStart(4)}  ${String(r.tgtRank).padStart(4)}  ${String(r.nPropF).padStart(7)}  ${String(r.nAccF).padStart(6)}  ${String(r.nPropR).padStart(7)}  ${String(r.nAccR).padStart(6)}  ${r.fluxZ.toFixed(2).padStart(5)}  ${r.Q_emp_F.toExponential(2)}  ${r.Q_emp_R.toExponential(2)}  ${r.meanLogHR_F.toFixed(3).padStart(11)}  ${isNaN(r.meanLogHR_R)?'NA':r.meanLogHR_R.toFixed(3).padStart(11)}  ${(r.lpT-r.lpS).toFixed(3).padStart(6)}  ${r.lpS.toFixed(3).padStart(9)}  ${r.lpT.toFixed(3).padStart(9)}\n`);
    }
    process.stderr.write(`Total Category A: ${catA.length}\n`);

    // CATEGORY B: WRONG state—any state, claimed Q-ratio disagrees with empirical Q-ratio
    process.stderr.write(`\n=== Category B: pairs with claimed Q-ratio ≠ empirical (|Δ|>0.5 nat) ===\n`);
    const catB = allRowsForCategory.filter(r => !isNaN(r.empLogQRatio) && Math.abs(r.empLogQRatio - r.claimLogQRatio_F) > 0.5)
        .sort((a, b) => Math.abs(b.empLogQRatio - b.claimLogQRatio_F) - Math.abs(a.empLogQRatio - a.claimLogQRatio_F));
    process.stderr.write(`srcR  tgtR  srcW  tgtW  nProp_F  nProp_R  empLogQratio  claimLogQratio_F  ΔF  claimLogQratio_R  ΔR\n`);
    for (const r of catB.slice(0, 30)) {
        const dF = r.empLogQRatio - r.claimLogQRatio_F;
        const dR = isNaN(r.claimLogQRatio_R) ? NaN : r.empLogQRatio - r.claimLogQRatio_R;
        process.stderr.write(`${String(r.srcRank).padStart(4)}  ${String(r.tgtRank).padStart(4)}  ${(r.srcWrong?'W':'-').padStart(4)}  ${(r.tgtWrong?'W':'-').padStart(4)}  ${String(r.nPropF).padStart(7)}  ${String(r.nPropR).padStart(7)}  ${r.empLogQRatio.toFixed(3).padStart(12)}  ${r.claimLogQRatio_F.toFixed(3).padStart(16)}  ${dF.toFixed(3).padStart(5)}  ${isNaN(r.claimLogQRatio_R)?'NA':r.claimLogQRatio_R.toFixed(3).padStart(16)}  ${isNaN(dR)?'NA':dR.toFixed(3).padStart(5)}\n`);
    }
    process.stderr.write(`Total Category B: ${catB.length}\n`);

    // CATEGORY C: claimed α disagrees with empirical α (|Δ|>0.05)
    process.stderr.write(`\n=== Category C: pairs with α_emp ≠ α_pred (|Δ|>0.05) ===\n`);
    const catC = allRowsForCategory.filter(r => r.nPropF >= 20 && Math.abs(r.α_emp_F - r.α_pred_F) > 0.05)
        .sort((a, b) => Math.abs(b.α_emp_F - b.α_pred_F) - Math.abs(a.α_emp_F - a.α_pred_F));
    process.stderr.write(`srcR  tgtR  srcW  tgtW  nProp_F  α_emp_F  α_pred_F  Δ_α  meanlogHR_F\n`);
    for (const r of catC.slice(0, 30)) {
        process.stderr.write(`${String(r.srcRank).padStart(4)}  ${String(r.tgtRank).padStart(4)}  ${(r.srcWrong?'W':'-').padStart(4)}  ${(r.tgtWrong?'W':'-').padStart(4)}  ${String(r.nPropF).padStart(7)}  ${r.α_emp_F.toFixed(4).padStart(7)}  ${r.α_pred_F.toFixed(4).padStart(8)}  ${(r.α_emp_F-r.α_pred_F).toFixed(4).padStart(5)}  ${r.meanLogHR_F.toFixed(3).padStart(11)}\n`);
    }
    process.stderr.write(`Total Category C: ${catC.length}\n`);

    // CATEGORY D: WRONG state passages where neither Q nor α nor flux looks anomalous
    process.stderr.write(`\n=== Category D: WRONG-involving pairs not flagged in A/B/C ===\n`);
    const flagged = new Set<string>();
    for (const r of catA) flagged.add(`${r.srcKey}|${r.tgtKey}`);
    for (const r of catB) flagged.add(`${r.srcKey}|${r.tgtKey}`);
    for (const r of catC) flagged.add(`${r.srcKey}|${r.tgtKey}`);
    const catD = allRowsForCategory.filter(r => !flagged.has(`${r.srcKey}|${r.tgtKey}`));
    process.stderr.write(`Total Category D: ${catD.length} (pairs involving wrong state but not categorized above)\n`);

    // Summary: print top biased state keys (truncated) for reference
    process.stderr.write(`\n=== Key reference (first 100 chars of each biased state key, ranked) ===\n`);
    for (let i = 0; i < Math.min(20, biasedStates.length); i++) {
        process.stderr.write(`  #${i+1}  visits=${biasedStates[i].visits}  logπ=${biasedStates[i].lp.toFixed(2)}  bias=${biasedStates[i].bias.toFixed(2)}×  ${biasedStates[i].key.slice(0, 100)}\n`);
    }

    // === Per-state full audit: for the top WRONG states, show ALL outgoing
    //     AND incoming passages with full claim + empirical info.
    // Sort biased states by visits (descending) to prioritize statistical power.
    const biasedByVisits = [...biasedStates].sort((a, b) => b.visits - a.visits);
    process.stderr.write(`\n=== Per-WRONG-state audit (top 20 by visits, |z|>3) ===\n`);
    for (let w = 0; w < Math.min(20, biasedByVisits.length); w++) {
        const W = biasedByVisits[w];
        const wRankByZ = rankOf.get(W.key)!;
        process.stderr.write(`\n--- WRONG state ${w+1} (|z|-rank ${wRankByZ}): visits=${W.visits}  logπ=${W.lp.toFixed(3)}  expected=${(Math.exp(W.lp)*refRatio).toFixed(3)}  bias=${W.bias.toFixed(2)}×  z=${W.z.toFixed(2)}\n`);
        process.stderr.write(`  key: ${W.key}\n`);

        // OUTGOING (W → X) — show ALL with nProp ≥ 1
        const fwdRow = pairFwd.get(W.key);
        if (fwdRow) {
            process.stderr.write(`  OUTGOING:  X-rank  Xwrong  nProp  nAcc  α_emp  α_pred  Q_emp(X|W)  meanlogHR  logπ(X)  ΔlogPi(X-W)\n`);
            const outs = [...fwdRow.entries()]
                .filter(([_, s]) => s.nProposed >= 1)
                .sort((a, b) => b[1].nProposed - a[1].nProposed);
            for (const [tgtKey, s] of outs.slice(0, 15)) {
                const tgtRank = rankOf.get(tgtKey) ?? -1;
                const tgtBiased = biasedKeySet.has(tgtKey);
                const tgtLp = logPi.get(tgtKey)!;
                const Q_emp = s.nProposed / W.visits;
                const meanLogHR = s.sumLogHR / s.nProposed;
                const alphaPred = s.sumAlphaPred / s.nProposed;
                const alphaEmp = s.nAccepted / s.nProposed;
                process.stderr.write(`              ${String(tgtRank).padStart(6)}  ${(tgtBiased?'W':'-').padStart(6)}  ${String(s.nProposed).padStart(5)}  ${String(s.nAccepted).padStart(4)}  ${alphaEmp.toFixed(3).padStart(6)}  ${alphaPred.toFixed(3).padStart(6)}  ${Q_emp.toExponential(2)}  ${meanLogHR.toFixed(3).padStart(10)}  ${tgtLp.toFixed(2).padStart(7)}  ${(tgtLp-W.lp).toFixed(2).padStart(11)}\n`);
            }
        } else {
            process.stderr.write(`  OUTGOING:  (no outgoing proposals)\n`);
        }

        // INCOMING (X → W) — show ALL with nProp ≥ 1
        const incoming: Array<{ srcKey: string; s: PairStat; srcRank: number; srcWrong: boolean; srcLp: number; srcVisits: number }> = [];
        for (const [srcKey, fr] of pairFwd) {
            const s = fr.get(W.key);
            if (!s || s.nProposed < 1) continue;
            incoming.push({
                srcKey, s,
                srcRank: rankOf.get(srcKey) ?? -1,
                srcWrong: biasedKeySet.has(srcKey),
                srcLp: logPi.get(srcKey)!,
                srcVisits: visits.get(srcKey)!,
            });
        }
        incoming.sort((a, b) => b.s.nProposed - a.s.nProposed);
        process.stderr.write(`  INCOMING:  X-rank  Xwrong  nProp  nAcc  α_emp  α_pred  Q_emp(W|X)  meanlogHR  logπ(X)  ΔlogPi(W-X)\n`);
        for (const inc of incoming.slice(0, 15)) {
            const Q_emp = inc.s.nProposed / inc.srcVisits;
            const meanLogHR = inc.s.sumLogHR / inc.s.nProposed;
            const alphaPred = inc.s.sumAlphaPred / inc.s.nProposed;
            const alphaEmp = inc.s.nAccepted / inc.s.nProposed;
            process.stderr.write(`              ${String(inc.srcRank).padStart(6)}  ${(inc.srcWrong?'W':'-').padStart(6)}  ${String(inc.s.nProposed).padStart(5)}  ${String(inc.s.nAccepted).padStart(4)}  ${alphaEmp.toFixed(3).padStart(6)}  ${alphaPred.toFixed(3).padStart(6)}  ${Q_emp.toExponential(2)}  ${meanLogHR.toFixed(3).padStart(10)}  ${inc.srcLp.toFixed(2).padStart(7)}  ${(W.lp-inc.srcLp).toFixed(2).padStart(11)}\n`);
        }
    }
}

await main();
