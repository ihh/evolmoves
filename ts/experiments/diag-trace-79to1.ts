/**
 * Re-run the bimodal chain (seed=20260524) and capture FULL breakdown for
 * the specific 79 → 1 transition (state 79 logπ=-22.056, alignment
 * `0,2:0-0;1-1;2-2;3-3|1,2:1-0|2,4:0-0;1-1;2-2;3-3|3,4:0-0;1-3`;
 *  state 1 logπ=-35.110, alignment
 * `0,2:0-0;1-1;2-2;3-3|1,2:1-0|2,4:0-0;2-1;3-2;4-3|3,4:0-0;1-2`).
 *
 * For that specific call, dump:
 *   - iteration index in chain
 *   - subtree branches selected, rootNode, orderedLeaves
 *   - ψ_init (all paths sampled)
 *   - per rewind iter: type, l/m/n/x, branch lengths, sampled state paths,
 *     log_h1_mid, log_h1_align, log_h2_mid, log_h2_align
 *   - logHR breakdown: rewindLogHR, logSPFwd, logSPRev, logTarget, logTargetPrime
 *   - Reconstructed logHR vs the runner's α(rng).
 */
import * as fs from 'fs';
import * as path from 'path';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { History, parseTreeAndMSA } from '../history';
import { runMCMC, MoveType } from '../mcmc-runner';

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
    const tb = [...h.tree].sort();
    const pw: string[] = [];
    for (const bk of tb) {
        const [a, b] = bk.split(',').map(Number);
        const p = h.pairwise.get(a, b);
        if (!p) continue;
        pw.push(`${bk}:${p.getPairs().map(p => `${p[0]}-${p[1]}`).join(';')}`);
    }
    parts.push('PW=' + pw.join('|'));
    const se: string[] = [];
    for (const n of nodes) { const s = h.seqs.get(n); se.push(`${n}=${s ?? '?'}`); }
    parts.push('SEQS=' + se.join(','));
    const le: string[] = [];
    for (const n of nodes) { const l = h.seqLen.get(n); le.push(`${n}=${l ?? '?'}`); }
    parts.push('LENS=' + le.join(','));
    return parts.join('||');
}

async function main() {
    const STATE_79_PW = '0,2:0-0;1-1;2-2;3-3|1,2:1-0|2,4:0-0;1-1;2-2;3-3|3,4:0-0;1-3';
    const STATE_1_PW = '0,2:0-0;1-1;2-2;3-3|1,2:1-0|2,4:0-0;2-1;3-2;4-3|3,4:0-0;1-2';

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

    let foundCount = 0;

    await runMCMC(h0, {
        seed: 20260524, numIterations: 200000, params,
        moveWeights: { alignSubtree: 1.0, pruneGraftAlign: 0, pruneGraft: 0, treeScale: 0, branchSlide: 0 },
        subtreeExpansionProb: 0.6, bandWidth: Infinity,
        thinning: 1, burnIn: 0, logScaleBound: 0.5,
        skipSampledHistoriesStorage: true,
        onProposal: (h_pre: History, h_proposed: History, iter: number, mt: MoveType, accepted: boolean, breakdown: unknown) => {
            if (mt !== 'alignSubtree' || breakdown === undefined) return;
            const srcKey = fullHistoryKey(h_pre);
            const tgtKey = fullHistoryKey(h_proposed);
            if (!srcKey.includes(STATE_79_PW)) return;
            if (!tgtKey.includes(STATE_1_PW)) return;
            foundCount++;
            const b = breakdown as any;
            console.log(`\n=============================================`);
            console.log(`Iter ${iter}: State 79 → State 1  (accepted=${accepted})`);
            console.log(`=============================================`);
            console.log(`\nSource (State 79) key:\n  ${srcKey}`);
            console.log(`\nTarget (State 1) key:\n  ${tgtKey}`);

            console.log(`\n--- AS-call auxiliaries ---`);
            console.log(`subtreeBranches: ${(b.subtreeBranches ?? []).join(', ')}`);
            console.log(`rootNode: ${b.rootNode ?? '(not in breakdown)'}`);
            console.log(`orderedLeaves (peel order, last-popped-first): ${JSON.stringify(b.orderedLeaves)}`);
            console.log(`nStdIters: ${b.nStdIters}, nDegIters: ${b.nDegIters}`);

            console.log(`\n--- Initial ψ paths ---`);
            for (const [bk, p] of (b.initialSampledPaths ?? [])) {
                console.log(`  ${bk}: [${p.join(',')}]   (SMIDE indices: S=0, M=1, I=2, D=3, E=4)`);
            }

            console.log(`\n--- Per-iter rewind records (in REWIND order, = reverse of peel order) ---`);
            for (let idx = 0; idx < (b.iterRecords?.length ?? 0); idx++) {
                const it = b.iterRecords[idx];
                console.log(`\n  Iter ${idx} (${it.type.toUpperCase()}): l=${it.l}, m=${it.m}, n=${it.n}, x=${it.x}`);
                if (it.type === 'std') {
                    console.log(`    phi_lm: [${it.phi_lm.join(',')}]`);
                    console.log(`    phi_mn: [${it.phi_mn.join(',')}]`);
                    console.log(`    phi_mx: [${it.phi_mx.join(',')}]`);
                    console.log(`    log_h1_mid:   ${it.log_h1_mid?.toFixed(6)}`);
                    console.log(`    log_h2_mid:   ${it.log_h2_mid?.toFixed(6)}  →  Δmid = ${(it.log_h2_mid - it.log_h1_mid).toFixed(6)}`);
                    console.log(`    log_h1_align: ${it.log_h1_align?.toFixed(6)}`);
                    console.log(`    log_h2_align: ${it.log_h2_align?.toFixed(6)}  →  Δalign = ${(it.log_h2_align - it.log_h1_align).toFixed(6)}`);
                } else {
                    console.log(`    phi_mx: [${it.phi_mx.join(',')}]`);
                    console.log(`    log_h1_align: ${it.log_h1_align?.toFixed(6)}`);
                    console.log(`    log_h2_align: ${it.log_h2_align?.toFixed(6)}  →  Δalign = ${(it.log_h2_align - it.log_h1_align).toFixed(6)}`);
                }
            }

            console.log(`\n--- AS-level logHR breakdown ---`);
            console.log(`logTargetHistory(79):       ${b.logTargetHistory.toFixed(6)}`);
            console.log(`logTargetHistoryPrime(1):   ${b.logTargetHistoryPrime.toFixed(6)}`);
            console.log(`ΔlogPi (target - source):   ${(b.logTargetHistoryPrime - b.logTargetHistory).toFixed(6)}`);
            console.log(`logProbSampledPathsFwd:     ${b.logProbSampledPathsFwd.toFixed(6)}`);
            console.log(`logSampledPathsProbRev_usingPostRebuild: ${b.logSampledPathsProbRev_usingPostRebuild.toFixed(6)}`);
            console.log(`(logSPRev - logSPFwd):      ${(b.logSampledPathsProbRev_usingPostRebuild - b.logProbSampledPathsFwd).toFixed(6)}`);
            console.log(`rewindLogHR:                ${b.rewindLogHR.toFixed(6)}`);
            console.log(`  rewindLogHR_mid:          ${b.rewindLogHR_mid?.toFixed(6)}`);
            console.log(`  rewindLogHR_align:        ${b.rewindLogHR_align?.toFixed(6)}`);
            console.log(`  sumLog_h_1:               ${b.sumLog_h_1?.toFixed(6)}`);
            console.log(`  sumLog_h_2:               ${b.sumLog_h_2?.toFixed(6)}`);
            const reconLogHR = b.rewindLogHR + (b.logSampledPathsProbRev_usingPostRebuild - b.logProbSampledPathsFwd) + (b.logTargetHistoryPrime - b.logTargetHistory);
            console.log(`\nlogHR (reconstructed):      ${reconLogHR.toFixed(6)}`);
            console.log(`α (= min(1, exp(logHR))):   ${Math.min(1, Math.exp(reconLogHR)).toFixed(6)}`);
        },
    });

    console.log(`\nTotal 79 → 1 transitions found: ${foundCount}`);
}

await main();
