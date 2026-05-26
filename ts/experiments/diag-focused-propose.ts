/**
 * Focused per-state probe.  Two phases:
 *   Phase 1: chain for N_chain iters; identify top-bias states; capture
 *            h_pre snapshot at first visit of each.
 *   Phase 2: for each captured source state, run AlignSubtree N_focus
 *            times directly.  Tally proposed targets, accept rates, and
 *            kernel logHR components per (source, target) pair.
 *
 * Phase 2 gives orders-of-magnitude more statistical power per target
 * pair than waiting for the chain to revisit rare states.
 */
import * as fs from 'fs';
import * as path from 'path';
import { TKF92Params, CondPairStateIndex } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { History, BuildMSA, parseTreeAndMSA, MakePairGuide, EnvelopeCoordinates } from '../history';
import { runMCMC, MoveType } from '../mcmc-runner';
import { SampleSubtree, AlignSubtree, AlignSubtreeBreakdown } from '../mcmc';
import { GetTreeNodes } from '../tree';
import { mersenneTwisterRNG } from '../rng';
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

interface IterRec {
    type: 'std' | 'deg';
    l: number; m: number; n: number; x: number;
    phi_lm?: number[];
    phi_mn?: number[];
    phi_mx: number[];
    log_h1_mid?: number;
    log_h1_align: number;
    log_h2_mid?: number;
    log_h2_align: number;
}

interface BD {
    logProbSampledPathsFwd: number;
    rewindLogHR: number;
    logSampledPathsProbRev_usingPostRebuild: number;
    logTargetHistory: number;
    logTargetHistoryPrime: number;
    // Per-direction rewind density components (task #47).
    sumLog_h_1?: number;
    sumLog_h_2?: number;
    sumLog_h_1_mid?: number;
    sumLog_h_2_mid?: number;
    sumLog_h_1_align?: number;
    sumLog_h_2_align?: number;
    // Per-iter sub-move auxiliaries (task #48).
    iterRecords?: IterRec[];
    subtreeBranches?: string[];
    orderedLeaves?: number[];
    nStdIters?: number;
    nDegIters?: number;
    initialSampledPaths?: Array<[string, number[]]>;
}

interface PairStats {
    nProp: number; nAcc: number;
    sumLogHR: number; sumAlphaPred: number;
    sumLogRewind: number; sumLogSPFwd: number; sumLogSPRev: number;
    sumLog_h_1: number; sumLog_h_2: number;
    sumLog_h_1_mid: number; sumLog_h_2_mid: number;
    sumLog_h_1_align: number; sumLog_h_2_align: number;
    sumNStd: number; sumNDeg: number;
    minLogHR: number; maxLogHR: number;
    tgtLogPi: number;
}
function newStats(tgtLogPi: number): PairStats { return {
    nProp: 0, nAcc: 0, sumLogHR: 0, sumAlphaPred: 0,
    sumLogRewind: 0, sumLogSPFwd: 0, sumLogSPRev: 0,
    sumLog_h_1: 0, sumLog_h_2: 0,
    sumLog_h_1_mid: 0, sumLog_h_2_mid: 0,
    sumLog_h_1_align: 0, sumLog_h_2_align: 0,
    sumNStd: 0, sumNDeg: 0,
    minLogHR: Infinity, maxLogHR: -Infinity,
    tgtLogPi,
}; }

/** Build a compact structural signature for an AS call, keyed by what
 *  determines the conditioning context of each sub-move: subtree branches,
 *  leaf order, initial ψ paths, and per-iter type + sampled phi tuples. */
function structSig(b: BD): string {
    const sb = (b.subtreeBranches ?? []).join('|');
    const lo = (b.orderedLeaves ?? []).join(',');
    const psi = (b.initialSampledPaths ?? []).map(([bk, p]) => `${bk}:${p.join(',')}`).join('|');
    const iters = (b.iterRecords ?? []).map(r => {
        if (r.type === 'std') {
            return `S(${r.l},${r.m},${r.n},${r.x};lm=${r.phi_lm?.join(',') ?? ''};mn=${r.phi_mn?.join(',') ?? ''};mx=${r.phi_mx.join(',')})`;
        } else {
            return `D(${r.m},${r.x};mx=${r.phi_mx.join(',')})`;
        }
    }).join('|');
    return `subtree=[${sb}]|leaves=[${lo}]|psi=[${psi}]|iters=[${iters}]`;
}

/** Pre-iter context (without the sampled phis at this iter or later).
 *  Two AS calls share this context iff they make identical pre-rewind
 *  choices (subtree, leaves, ψ_init) AND have identical sampled outcomes
 *  in iters BEFORE iter `i`.  Any per-iter sub-move conditional density
 *  for iter i is evaluated under this exact context. */
function iterContextKey(b: BD, iterIdx: number): string {
    const sb = (b.subtreeBranches ?? []).join('|');
    const lo = (b.orderedLeaves ?? []).join(',');
    const psi = (b.initialSampledPaths ?? []).map(([bk, p]) => `${bk}:${p.join(',')}`).join('|');
    const itersBefore = (b.iterRecords ?? []).slice(0, iterIdx).map(r => {
        if (r.type === 'std') {
            return `S(${r.l},${r.m},${r.n},${r.x};lm=${r.phi_lm?.join(',') ?? ''};mn=${r.phi_mn?.join(',') ?? ''};mx=${r.phi_mx.join(',')})`;
        } else {
            return `D(${r.m},${r.x};mx=${r.phi_mx.join(',')})`;
        }
    }).join('|');
    return `subtree=[${sb}]|leaves=[${lo}]|psi=[${psi}]|prev=[${itersBefore}]`;
}

/** Pick a subset of leaves to realign, mirroring tryAlignSubtree's behavior. */
function runFocusedAS(
    rng: () => number,
    h: History,
    params: TKF92Params,
    expansionProb: number,
    bandWidth: number,
): { proposed: History | null; logHR: number; breakdown: AlignSubtreeBreakdown | null } {
    const [subtree, rootNode, leaves] = SampleSubtree(rng, h.tree, expansionProb);
    if (leaves.length < 2) return { proposed: null, logHR: 0, breakdown: null };
    const filteredLeaves = leaves.filter(l => l !== rootNode);
    if (filteredLeaves.length < 2) return { proposed: null, logHR: 0, breakdown: null };
    const nodes = new Set(GetTreeNodes(subtree));
    nodes.add(rootNode);
    const [proposed, logHR, breakdown] = AlignSubtree(
        rng, nodes, rootNode, filteredLeaves, h, bandWidth, params,
    );
    return { proposed, logHR, breakdown };
}

function main() {
    const N_CHAIN = parseInt(process.env.STAT_N_CHAIN ?? '200000', 10);
    const N_FOCUS = parseInt(process.env.STAT_N_FOCUS ?? '20000', 10);
    const TOP_K = parseInt(process.env.STAT_TOP_K ?? '5', 10);
    const SEED = parseInt(process.env.STAT_SEED ?? '20260524', 10);
    const FOCUS_SEED = parseInt(process.env.STAT_FOCUS_SEED ?? '20260601', 10);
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

    // === Phase 1: chain to identify top-bias states ===
    const visits = new Map<string, number>();
    const logPi = new Map<string, number>();
    const snapshots = new Map<string, History>();   // first h_pre instance for each key
    let chainIter = 0;

    const onProposal = (
        h_pre: History, _h_proposed: History,
        iter: number, moveType: MoveType, _accepted: boolean, breakdown: unknown,
    ) => {
        if (moveType !== 'alignSubtree') return;
        if (breakdown === undefined) return;
        const b = breakdown as BD;
        const srcKey = fullHistoryKey(h_pre);
        visits.set(srcKey, (visits.get(srcKey) ?? 0) + 1);
        if (!logPi.has(srcKey)) logPi.set(srcKey, b.logTargetHistory);
        if (!snapshots.has(srcKey)) snapshots.set(srcKey, h_pre);
        chainIter = iter;
    };

    process.stderr.write(`Phase 1: chain ${N_CHAIN} iter (seed=${SEED}) to identify top-bias states\n`);
    runMCMC(h0, {
        seed: SEED, numIterations: N_CHAIN, params,
        moveWeights: { alignSubtree: 1.0, pruneGraftAlign: 0, pruneGraft: 0, treeScale: 0, branchSlide: 0 },
        subtreeExpansionProb: 0.6, bandWidth: Infinity,
        thinning: 1, burnIn: 0, logScaleBound: 0.5,
        onProposal, skipSampledHistoriesStorage: true,
    });
    process.stderr.write(`  Final iter: ${chainIter}, distinct states: ${visits.size}\n`);

    const histArr = [...visits.entries()].map(([k, v]) => ({ k, v, lp: logPi.get(k) ?? NaN, ratio: v / Math.exp(logPi.get(k) ?? -Infinity) }))
        .filter(h => Number.isFinite(h.ratio));
    histArr.sort((a, b) => b.v - a.v);
    const top10 = histArr.slice(0, 10);
    const refRatio = top10.length > 0 ? top10.map(h => h.ratio).sort((a, b) => a - b)[Math.floor(top10.length/2)] : 1;
    const biased = histArr.map(h => ({ ...h, bias: h.ratio / refRatio }))
        .filter(h => h.v >= 5).sort((a, b) => b.bias - a.bias);
    process.stderr.write(`  Reference ratio (median of top-10-visited): ${refRatio.toExponential(3)}\n`);

    process.stderr.write(`\nTop ${TOP_K} bias states (visits ≥ 5):\n`);
    for (let i = 0; i < Math.min(TOP_K, biased.length); i++) {
        const h = biased[i];
        process.stderr.write(`  #${i+1}  visits=${h.v}  logπ=${h.lp.toFixed(3)}  bias=${h.bias.toFixed(2)}×  key=${h.k.slice(0, 70)}\n`);
    }

    // === Phase 2: for each top-bias state, run AlignSubtree N_focus times ===
    for (let rank = 0; rank < Math.min(TOP_K, biased.length); rank++) {
        const src = biased[rank];
        const h_src = snapshots.get(src.k);
        if (!h_src) { process.stderr.write(`\n#${rank+1}: no snapshot captured (chain didn't visit)\n`); continue; }

        process.stderr.write(`\n========== Focused #${rank+1}  bias=${src.bias.toFixed(2)}×  logπ=${src.lp.toFixed(3)}  visits=${src.v} ==========\n`);
        process.stderr.write(`source key (≤80): ${src.k.slice(0, 80)}\n`);

        const focusedRng = mersenneTwisterRNG(FOCUS_SEED + rank);
        let nSkipped = 0, nInvalid = 0, nProposed = 0;
        const perTgt = new Map<string, PairStats>();
        let sumAcceptanceProb = 0;
        // Full per-call records, for later JSONL dump on the bidirectional pair.
        const fwdCalls: Array<{ tgtKey: string; logHR: number; breakdown: BD; accepted: boolean }> = [];
        // Dump ALL fwd calls (not filtered) to JSONL for unconditional empirical-vs-claim analysis.
        const dumpDirAll = process.env.STAT_DUMP_DIR ?? '/tmp';
        const allDumpPath = `${dumpDirAll}/focused_rank${rank+1}_all_fwd.jsonl`;
        const allOut = fs.openSync(allDumpPath, 'w');

        for (let i = 0; i < N_FOCUS; i++) {
            const { proposed, logHR, breakdown } = runFocusedAS(focusedRng, h_src, params, 0.6, Infinity);
            if (proposed === null) { nSkipped++; continue; }
            nProposed++;
            if (breakdown === null) continue;
            const b = breakdown;
            const tgtKey = fullHistoryKey(proposed);
            const alphaPred = Math.min(1, Math.exp(logHR));
            sumAcceptanceProb += alphaPred;
            // simulate MH accept
            const accepted = Math.log(focusedRng()) < logHR;
            let s = perTgt.get(tgtKey);
            if (!s) { s = newStats(b.logTargetHistoryPrime); perTgt.set(tgtKey, s); }
            s.nProp++; if (accepted) s.nAcc++;
            s.sumLogHR += logHR; s.sumAlphaPred += alphaPred;
            s.sumLogRewind += b.rewindLogHR;
            s.sumLogSPFwd += b.logProbSampledPathsFwd;
            s.sumLogSPRev += b.logSampledPathsProbRev_usingPostRebuild;
            s.sumLog_h_1 += b.sumLog_h_1 ?? 0;
            s.sumLog_h_2 += b.sumLog_h_2 ?? 0;
            s.sumLog_h_1_mid += b.sumLog_h_1_mid ?? 0;
            s.sumLog_h_2_mid += b.sumLog_h_2_mid ?? 0;
            s.sumLog_h_1_align += b.sumLog_h_1_align ?? 0;
            s.sumLog_h_2_align += b.sumLog_h_2_align ?? 0;
            s.sumNStd += b.nStdIters ?? 0;
            s.sumNDeg += b.nDegIters ?? 0;
            if (logHR < s.minLogHR) s.minLogHR = logHR;
            if (logHR > s.maxLogHR) s.maxLogHR = logHR;
            // Capture per-call breakdown for top bidirectional pairs (filled
            // in later pass after we know which outs are bidirectional).
            fwdCalls.push({
                tgtKey,
                logHR,
                breakdown: b,
                accepted,
            });
            // ALSO dump to all-calls JSONL for unconditional empirical-vs-claim:
            fs.writeSync(allOut, JSON.stringify({
                dir: 'fwd', rank: rank+1, callIdx: i,
                src_logpi: src.lp, tgt_key_short: tgtKey.slice(0, 80),
                logHR, accepted,
                rewindLogHR: b.rewindLogHR,
                sumLog_h_1_mid: b.sumLog_h_1_mid,
                sumLog_h_2_mid: b.sumLog_h_2_mid,
                sumLog_h_1_align: b.sumLog_h_1_align,
                sumLog_h_2_align: b.sumLog_h_2_align,
                subtree: b.subtreeBranches,
                psi: b.initialSampledPaths,
                iters: b.iterRecords,
            }) + '\n');
        }
        fs.closeSync(allOut);
        process.stderr.write(`  All fwd calls JSONL: ${allDumpPath} (${nProposed} records)\n`);

        process.stderr.write(`  ${N_FOCUS} AS calls: nProposed=${nProposed} nSkipped=${nSkipped} nInvalid=${nInvalid}\n`);
        process.stderr.write(`  Distinct targets reached: ${perTgt.size}\n`);
        process.stderr.write(`  Expected α (avg over draws): ${(sumAcceptanceProb/nProposed).toFixed(4)}\n`);
        process.stderr.write(`  Total acceptance prob (mean min(1, exp(logHR))): ${(sumAcceptanceProb/N_FOCUS).toFixed(4)}\n`);

        // Sort outgoing by N_prop descending.
        const outs = [...perTgt.entries()].map(([k, s]) => ({ k, s }))
            .sort((a, b) => b.s.nProp - a.s.nProp);
        process.stderr.write(`\n  Top 12 outgoing targets:\n`);
        process.stderr.write(`    rank  N_prop  N_acc  α_emp  α_pred  emp/pred  mean_logHR  min_logHR  max_logHR  ΔlogPi(tgt-src)  Q_emp  tgt_key (≤30)\n`);
        for (let i = 0; i < Math.min(12, outs.length); i++) {
            const { k, s } = outs[i];
            const alpha_emp = s.nProp > 0 ? s.nAcc / s.nProp : 0;
            const alpha_pred = s.nProp > 0 ? s.sumAlphaPred / s.nProp : 0;
            const mLogHR = s.nProp > 0 ? s.sumLogHR / s.nProp : NaN;
            const dLogPi = s.tgtLogPi - src.lp;
            const Q_emp = s.nProp / nProposed;
            process.stderr.write(
                `    ${String(i+1).padStart(4)}  ${String(s.nProp).padStart(6)}  ${String(s.nAcc).padStart(5)}  ` +
                `${alpha_emp.toFixed(3)}  ${alpha_pred.toFixed(3)}  ${(alpha_emp/Math.max(alpha_pred, 1e-12)).toFixed(3).padStart(8)}  ` +
                `${mLogHR.toFixed(3).padStart(10)}  ${s.minLogHR.toFixed(2).padStart(9)}  ${s.maxLogHR.toFixed(2).padStart(9)}  ` +
                `${dLogPi.toFixed(3).padStart(7)}  ${Q_emp.toExponential(2)}  ${k.slice(0, 30)}\n`
            );
        }

        // Self-loops (where proposed == source key after AS construction).
        // Subset of perTgt where tgtKey === src.k.
        const selfLoop = perTgt.get(src.k);
        if (selfLoop) {
            const Qself = selfLoop.nProp / nProposed;
            process.stderr.write(`\n  Self-loop (proposed = source): N_prop=${selfLoop.nProp} (${(Qself*100).toFixed(1)}%), N_acc=${selfLoop.nAcc}, mean_logHR=${(selfLoop.sumLogHR/selfLoop.nProp).toFixed(3)}\n`);
        }

        // === Phase 5: BIDIRECTIONAL probe ===
        // For the top-N outgoing targets, if we captured the target's
        // snapshot during the chain phase, run focused probe FROM the
        // target and compare Q_emp(src|tgt) to Q_emp(tgt|src).
        process.stderr.write(`\n  === Bidirectional probe (top outgoing targets with captured snapshot) ===\n`);
        process.stderr.write(`  Compares Q_emp ratio to kernel's claimed log Q-ratio per ψ direction.\n`);
        process.stderr.write(`  If kernel's formula is right, claimed log[Q(src|tgt)/Q(tgt|src)] should approximate log[Q_emp(src|tgt)/Q_emp(tgt|src)].\n\n`);

        for (let ti = 0; ti < Math.min(5, outs.length); ti++) {
            const { k: tgtKey, s: tgtStats } = outs[ti];
            if (tgtKey === src.k) continue;
            const h_tgt = snapshots.get(tgtKey);
            if (!h_tgt) {
                process.stderr.write(`  outgoing rank ${ti+1}: tgt snapshot NOT captured (chain never visited as source); skipping\n`);
                continue;
            }
            // Run focused probe from tgt
            const revRng = mersenneTwisterRNG(FOCUS_SEED + rank * 1000 + ti + 100000);
            let revNProp = 0, revNToSrc = 0;
            let revSumLogHR = 0, revSumLogRewind = 0, revSumLogSPFwd = 0, revSumLogSPRev = 0;
            let revSumLogTarget = 0, revSumLogTargetPrime = 0;
            let revSumLog_h_1 = 0, revSumLog_h_2 = 0;
            let revSumLog_h_1_mid = 0, revSumLog_h_2_mid = 0;
            let revSumLog_h_1_align = 0, revSumLog_h_2_align = 0;
            let revSumNStd = 0, revSumNDeg = 0;
            // Capture full per-call records (only those landing on src) for JSONL dump.
            const revCallsToSrc: Array<{ logHR: number; breakdown: BD }> = [];
            for (let i = 0; i < N_FOCUS; i++) {
                const r = runFocusedAS(revRng, h_tgt, params, 0.6, Infinity);
                if (r.proposed === null) continue;
                revNProp++;
                if (r.breakdown === null) continue;
                const tk = fullHistoryKey(r.proposed);
                if (tk === src.k) {
                    revNToSrc++;
                    revSumLogHR += r.logHR;
                    revSumLogRewind += r.breakdown.rewindLogHR;
                    revSumLogSPFwd += r.breakdown.logProbSampledPathsFwd;
                    revSumLogSPRev += r.breakdown.logSampledPathsProbRev_usingPostRebuild;
                    revSumLogTarget += r.breakdown.logTargetHistory;
                    revSumLogTargetPrime += r.breakdown.logTargetHistoryPrime;
                    revSumLog_h_1 += r.breakdown.sumLog_h_1 ?? 0;
                    revSumLog_h_2 += r.breakdown.sumLog_h_2 ?? 0;
                    revSumLog_h_1_mid += r.breakdown.sumLog_h_1_mid ?? 0;
                    revSumLog_h_2_mid += r.breakdown.sumLog_h_2_mid ?? 0;
                    revSumLog_h_1_align += r.breakdown.sumLog_h_1_align ?? 0;
                    revSumLog_h_2_align += r.breakdown.sumLog_h_2_align ?? 0;
                    revSumNStd += r.breakdown.nStdIters ?? 0;
                    revSumNDeg += r.breakdown.nDegIters ?? 0;
                    revCallsToSrc.push({ logHR: r.logHR, breakdown: r.breakdown as BD });
                }
            }
            const revLogHRsToSrc = revNToSrc > 0 ? [revSumLogHR / revNToSrc] : [];
            const Q_fwd = tgtStats.nProp / nProposed;
            const Q_rev = revNToSrc / Math.max(revNProp, 1);
            const empLogRatio_srcOverTgt = Math.log(Q_rev / Math.max(Q_fwd, 1e-30));   // log[Q_emp(src|tgt)/Q_emp(tgt|src)]
            // Kernel claim per fwd direction:
            // logHR_fwd = ΔlogPi(tgt-src) + log[Q(src|tgt)/Q(tgt|src)] (per ψ)
            // Mean over draws: mean_logHR_fwd ≈ ΔlogPi + claimed_log_Q_ratio_fwd
            const meanLogHR_fwd = tgtStats.sumLogHR / tgtStats.nProp;
            const dLogPi_fwd = tgtStats.tgtLogPi - src.lp;
            const claimedLogRatio_fwd = meanLogHR_fwd - dLogPi_fwd;   // log[Q(src|tgt)/Q(tgt|src)]
            // Kernel claim per rev direction:
            const meanLogHR_rev = revLogHRsToSrc.length > 0
                ? revLogHRsToSrc.reduce((a, b) => a + b, 0) / revLogHRsToSrc.length : NaN;
            const dLogPi_rev = src.lp - tgtStats.tgtLogPi;
            // log[Q(tgt|src)/Q(src|tgt)] = mean_logHR_rev - dLogPi_rev
            const claimedLogRatio_rev_neg = meanLogHR_rev - dLogPi_rev;
            const claimedLogRatio_rev = -claimedLogRatio_rev_neg;   // log[Q(src|tgt)/Q(tgt|src)] from rev direction
            process.stderr.write(`  outgoing rank ${ti+1}:  ΔlogPi(tgt-src)=${dLogPi_fwd.toFixed(3)}\n`);
            process.stderr.write(`    Q_emp(tgt|src) = ${tgtStats.nProp}/${nProposed} = ${Q_fwd.toExponential(3)}\n`);
            process.stderr.write(`    Q_emp(src|tgt) = ${revNToSrc}/${revNProp} = ${Q_rev.toExponential(3)}\n`);
            process.stderr.write(`    EMPIRICAL log[Q(src|tgt)/Q(tgt|src)]    = ${empLogRatio_srcOverTgt.toFixed(3)}\n`);
            process.stderr.write(`    KERNEL claim from FWD (mean per ψ)     = ${claimedLogRatio_fwd.toFixed(3)}\n`);
            process.stderr.write(`    KERNEL claim from REV (-mean per ψ)    = ${claimedLogRatio_rev.toFixed(3)}\n`);
            const discrepancyFwd = claimedLogRatio_fwd - empLogRatio_srcOverTgt;
            const discrepancyRev = claimedLogRatio_rev - empLogRatio_srcOverTgt;
            process.stderr.write(`    discrepancy fwd vs empirical:  ${discrepancyFwd.toFixed(3)} nat\n`);
            process.stderr.write(`    discrepancy rev vs empirical:  ${discrepancyRev.toFixed(3)} nat\n`);
            // Per-component breakdown for both directions.
            if (revNToSrc > 0) {
                const n_fwd = tgtStats.nProp;
                const n_rev = revNToSrc;
                const m_R_fwd = tgtStats.sumLogRewind / n_fwd;
                const m_SPFwd_fwd = tgtStats.sumLogSPFwd / n_fwd;
                const m_SPRev_fwd = tgtStats.sumLogSPRev / n_fwd;
                const m_h1_fwd = tgtStats.sumLog_h_1 / n_fwd;   // forward-iter density mean (fwd direction)
                const m_h2_fwd = tgtStats.sumLog_h_2 / n_fwd;   // reverse-iter density mean (fwd direction)
                const m_h1m_fwd = tgtStats.sumLog_h_1_mid / n_fwd;
                const m_h2m_fwd = tgtStats.sumLog_h_2_mid / n_fwd;
                const m_h1a_fwd = tgtStats.sumLog_h_1_align / n_fwd;
                const m_h2a_fwd = tgtStats.sumLog_h_2_align / n_fwd;
                const m_nStd_fwd = tgtStats.sumNStd / n_fwd;
                const m_nDeg_fwd = tgtStats.sumNDeg / n_fwd;
                const m_R_rev = revSumLogRewind / n_rev;
                const m_SPFwd_rev = revSumLogSPFwd / n_rev;
                const m_SPRev_rev = revSumLogSPRev / n_rev;
                const m_h1_rev = revSumLog_h_1 / n_rev;
                const m_h2_rev = revSumLog_h_2 / n_rev;
                const m_h1m_rev = revSumLog_h_1_mid / n_rev;
                const m_h2m_rev = revSumLog_h_2_mid / n_rev;
                const m_h1a_rev = revSumLog_h_1_align / n_rev;
                const m_h2a_rev = revSumLog_h_2_align / n_rev;
                const m_nStd_rev = revSumNStd / n_rev;
                const m_nDeg_rev = revSumNDeg / n_rev;
                process.stderr.write(`    components (mean per direction):\n`);
                process.stderr.write(`      fwd(n=${n_fwd}):  rewindLogHR=${m_R_fwd.toFixed(3)}  logSPFwd=${m_SPFwd_fwd.toFixed(3)}  logSPRev=${m_SPRev_fwd.toFixed(3)}\n`);
                process.stderr.write(`      rev(n=${n_rev}):  rewindLogHR=${m_R_rev.toFixed(3)}  logSPFwd=${m_SPFwd_rev.toFixed(3)}  logSPRev=${m_SPRev_rev.toFixed(3)}\n`);
                // Separate forward (h_1) / reverse (h_2) rewind densities per direction.
                // Under involution, per-iter log_h_2(fwd) ↔ log_h_1(matched-rev iter).
                // So if the kernel's forward sampling is internally consistent across
                // directions, m_h2_fwd should approximate m_h1_rev (and vice versa)
                // up to the ψ-distribution mismatch between independent direction draws.
                process.stderr.write(`    rewind densities split (forward h_1, reverse h_2):\n`);
                process.stderr.write(`      fwd:  sumLog_h_1=${m_h1_fwd.toFixed(3)}  sumLog_h_2=${m_h2_fwd.toFixed(3)}  (h_2-h_1=${(m_h2_fwd-m_h1_fwd).toFixed(3)})\n`);
                process.stderr.write(`      rev:  sumLog_h_1=${m_h1_rev.toFixed(3)}  sumLog_h_2=${m_h2_rev.toFixed(3)}  (h_2-h_1=${(m_h2_rev-m_h1_rev).toFixed(3)})\n`);
                process.stderr.write(`      cross-direction:  m_h2_fwd vs m_h1_rev: Δ=${(m_h2_fwd-m_h1_rev).toFixed(3)} | m_h1_fwd vs m_h2_rev: Δ=${(m_h1_fwd-m_h2_rev).toFixed(3)}\n`);
                process.stderr.write(`    sums (should ≈ 0 for symmetric per-direction averages):\n`);
                process.stderr.write(`      rewindLogHR(fwd) + rewindLogHR(rev) = ${(m_R_fwd + m_R_rev).toFixed(3)}\n`);
                process.stderr.write(`      logSPRev(fwd) - logSPFwd(fwd) + logSPRev(rev) - logSPFwd(rev) = ${((m_SPRev_fwd - m_SPFwd_fwd) + (m_SPRev_rev - m_SPFwd_rev)).toFixed(3)}\n`);
                process.stderr.write(`      logHR(fwd) + logHR(rev) = ${(meanLogHR_fwd + meanLogHR_rev).toFixed(3)}\n`);
                // Sub-step density decomposition (mid step + align step).
                // Each iter contributes (h_2_mid - h_1_mid) + (h_2_align - h_1_align)
                // to rewindLogHR.  Decomposing the mean lets us spot which
                // sub-step has the wrong claimed density.
                process.stderr.write(`    sub-step density decomposition (means per direction):\n`);
                process.stderr.write(`      fwd: nStd=${m_nStd_fwd.toFixed(2)} nDeg=${m_nDeg_fwd.toFixed(2)}\n`);
                process.stderr.write(`           mid:    h1=${m_h1m_fwd.toFixed(3)} h2=${m_h2m_fwd.toFixed(3)} (h2-h1=${(m_h2m_fwd-m_h1m_fwd).toFixed(3)})\n`);
                process.stderr.write(`           align:  h1=${m_h1a_fwd.toFixed(3)} h2=${m_h2a_fwd.toFixed(3)} (h2-h1=${(m_h2a_fwd-m_h1a_fwd).toFixed(3)})\n`);
                process.stderr.write(`      rev: nStd=${m_nStd_rev.toFixed(2)} nDeg=${m_nDeg_rev.toFixed(2)}\n`);
                process.stderr.write(`           mid:    h1=${m_h1m_rev.toFixed(3)} h2=${m_h2m_rev.toFixed(3)} (h2-h1=${(m_h2m_rev-m_h1m_rev).toFixed(3)})\n`);
                process.stderr.write(`           align:  h1=${m_h1a_rev.toFixed(3)} h2=${m_h2a_rev.toFixed(3)} (h2-h1=${(m_h2a_rev-m_h1a_rev).toFixed(3)})\n`);
                process.stderr.write(`      cross: mid h2_fwd vs h1_rev: Δ=${(m_h2m_fwd-m_h1m_rev).toFixed(3)}  |  mid h1_fwd vs h2_rev: Δ=${(m_h1m_fwd-m_h2m_rev).toFixed(3)}\n`);
                process.stderr.write(`             align h2_fwd vs h1_rev: Δ=${(m_h2a_fwd-m_h1a_rev).toFixed(3)}  |  align h1_fwd vs h2_rev: Δ=${(m_h1a_fwd-m_h2a_rev).toFixed(3)}\n`);

                // Structural signature distribution per direction.
                const fwdSigCounts = new Map<string, number>();
                const fwdCallsToTgt = fwdCalls.filter(c => c.tgtKey === tgtKey);
                for (const c of fwdCallsToTgt) {
                    const sig = structSig(c.breakdown);
                    fwdSigCounts.set(sig, (fwdSigCounts.get(sig) ?? 0) + 1);
                }
                const revSigCounts = new Map<string, number>();
                for (const c of revCallsToSrc) {
                    const sig = structSig(c.breakdown);
                    revSigCounts.set(sig, (revSigCounts.get(sig) ?? 0) + 1);
                }
                process.stderr.write(`    structural signatures (subtree+leaves+ψ+iter sub-moves):\n`);
                process.stderr.write(`      fwd: ${fwdSigCounts.size} distinct sigs over ${fwdCallsToTgt.length} calls\n`);
                process.stderr.write(`      rev: ${revSigCounts.size} distinct sigs over ${revCallsToSrc.length} calls\n`);
                const fwdSigSorted = [...fwdSigCounts.entries()].sort((a, b) => b[1] - a[1]).slice(0, 5);
                const revSigSorted = [...revSigCounts.entries()].sort((a, b) => b[1] - a[1]).slice(0, 5);
                for (let s = 0; s < fwdSigSorted.length; s++) {
                    process.stderr.write(`        fwd#${s+1} n=${fwdSigSorted[s][1]}: ${fwdSigSorted[s][0].slice(0, 150)}\n`);
                }
                for (let s = 0; s < revSigSorted.length; s++) {
                    process.stderr.write(`        rev#${s+1} n=${revSigSorted[s][1]}: ${revSigSorted[s][0].slice(0, 150)}\n`);
                }

                // Dump JSONL of per-call full records for offline analysis.
                const dumpDir = process.env.STAT_DUMP_DIR ?? '/tmp';
                const fwdDumpPath = `${dumpDir}/focused_rank${rank+1}_ti${ti+1}_fwd.jsonl`;
                const revDumpPath = `${dumpDir}/focused_rank${rank+1}_ti${ti+1}_rev.jsonl`;
                const fwdOut = fs.openSync(fwdDumpPath, 'w');
                for (const c of fwdCallsToTgt) {
                    fs.writeSync(fwdOut, JSON.stringify({
                        dir: 'fwd', rank: rank+1, ti: ti+1,
                        src_logpi: src.lp, tgt_logpi: tgtStats.tgtLogPi,
                        logHR: c.logHR, accepted: c.accepted,
                        rewindLogHR: c.breakdown.rewindLogHR,
                        logSPFwd: c.breakdown.logProbSampledPathsFwd,
                        logSPRev: c.breakdown.logSampledPathsProbRev_usingPostRebuild,
                        sumLog_h_1_mid: c.breakdown.sumLog_h_1_mid,
                        sumLog_h_2_mid: c.breakdown.sumLog_h_2_mid,
                        sumLog_h_1_align: c.breakdown.sumLog_h_1_align,
                        sumLog_h_2_align: c.breakdown.sumLog_h_2_align,
                        nStd: c.breakdown.nStdIters,
                        nDeg: c.breakdown.nDegIters,
                        subtree: c.breakdown.subtreeBranches,
                        leaves: c.breakdown.orderedLeaves,
                        psi: c.breakdown.initialSampledPaths,
                        iters: c.breakdown.iterRecords,
                    }) + '\n');
                }
                fs.closeSync(fwdOut);
                const revOut = fs.openSync(revDumpPath, 'w');
                for (const c of revCallsToSrc) {
                    fs.writeSync(revOut, JSON.stringify({
                        dir: 'rev', rank: rank+1, ti: ti+1,
                        src_logpi: tgtStats.tgtLogPi, tgt_logpi: src.lp,
                        logHR: c.logHR,
                        rewindLogHR: c.breakdown.rewindLogHR,
                        logSPFwd: c.breakdown.logProbSampledPathsFwd,
                        logSPRev: c.breakdown.logSampledPathsProbRev_usingPostRebuild,
                        sumLog_h_1_mid: c.breakdown.sumLog_h_1_mid,
                        sumLog_h_2_mid: c.breakdown.sumLog_h_2_mid,
                        sumLog_h_1_align: c.breakdown.sumLog_h_1_align,
                        sumLog_h_2_align: c.breakdown.sumLog_h_2_align,
                        nStd: c.breakdown.nStdIters,
                        nDeg: c.breakdown.nDegIters,
                        subtree: c.breakdown.subtreeBranches,
                        leaves: c.breakdown.orderedLeaves,
                        psi: c.breakdown.initialSampledPaths,
                        iters: c.breakdown.iterRecords,
                    }) + '\n');
                }
                fs.closeSync(revOut);
                process.stderr.write(`    JSONL dumps: ${fwdDumpPath} (${fwdCallsToTgt.length} fwd) | ${revDumpPath} (${revCallsToSrc.length} rev)\n`);
            }
        }
    }
}

main();
