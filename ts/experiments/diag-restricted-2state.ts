/**
 * Restricted 2-state MCMC on (S1, S3): only transitions into S1 or S3 are
 * accepted; any other proposal is rejected.  Asks: what ratio does this
 * restricted chain converge to — target π(S3)/π(S1), or the unrestricted
 * chain's biased ratio, or something else?
 *
 * If the restricted chain converges to the target ratio, the kernel's H-R
 * is correctly calibrated on the (S1, S3) channel; the unrestricted chain's
 * bias comes from some OTHER channel.  If it converges to the unrestricted
 * chain's biased ratio (~400 instead of target ~1572), the H-R formula on
 * the (S1, S3) channel itself is mis-claiming one of its Q-density components.
 *
 * S3 = canonical state with logπ = -15.6 (high-π).
 * S1 = shifted state with logπ = -22.96 (low-π, over-visited by 3.93x in unrestricted chain).
 */

import * as fs from 'fs';
import * as path from 'path';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { History, parseTreeAndMSA, isValidHistory } from '../history';
import { AlignSubtree } from '../mcmc';
import { SampleSubtree } from '../mcmc';
import { GetTreeNodes } from '../tree';
import { seededRNG } from '../rng';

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
    const lenEntries: string[] = [];
    for (const n of nodes) {
        const l = h.seqLen.get(n);
        lenEntries.push(`${n}=${l ?? '?'}`);
    }
    parts.push('LENS=' + lenEntries.join(','));
    return parts.join('||');
}

async function main() {
    const FIXTURE = 'marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_0101v01v01.json';
    const c = JSON.parse(fs.readFileSync(path.join(FIXTURE_ROOT, FIXTURE), 'utf8'));
    const alphabet: Alphabet = ['0', '1'];
    const params = dnaParams(c.params['insRate'], c.params['delRate'], c.params['r'], alphabet);
    const L = Math.max(c.seq_A.length, c.seq_B.length, c.seq_C.length);
    const padA = c.seq_A + '-'.repeat(L - c.seq_A.length);
    const padB = c.seq_B + '-'.repeat(L - c.seq_B.length);
    const padC = c.seq_C + '-'.repeat(L - c.seq_C.length);
    const newick = `((A:${c.params['t[A]']},B:${c.params['t[B]']})P:${c.params['t[P]']},C:${c.params['t[C]']})R;`;

    // Use the JSON chain dump to find the exact S1 and S3 keys.  Pick the
    // top-visit state at logπ ≈ -15.60 (canonical) and the top-bias state at
    // logπ ≈ -22.96 (shifted, bias 3.93x).
    const chainPath = '/tmp/long-chain-postrefactor/db-report-seed-20260601.json';
    const chainData = JSON.parse(fs.readFileSync(chainPath, 'utf8'));
    const candidates: Array<{ key: string, visits: number, lp: number }> = [];
    for (const [k, v] of Object.entries(chainData.visits)) {
        const lp = chainData.logPi[k];
        if (lp === undefined || !Number.isFinite(lp)) continue;
        candidates.push({ key: k, visits: v as number, lp });
    }
    // S3: highest-visit state at logπ ≈ -15.6.
    candidates.sort((a, b) => -(a.visits - b.visits));
    const S3 = candidates.find(c => Math.abs(c.lp - (-15.604)) < 0.05 && c.visits > 100000);
    // S1: state with logπ ≈ -22.96 and high visits AND bias > 3 (canonical 3.93x bias state).
    const S1 = candidates.find(c => Math.abs(c.lp - (-22.963)) < 0.05 && c.visits > 300);
    if (!S3 || !S1) {
        process.stderr.write(`Failed to find S1/S3 in chain data. Found: S3=${!!S3}, S1=${!!S1}\n`);
        return;
    }
    process.stderr.write(`S1: logπ=${S1.lp.toFixed(4)} chain_visits=${S1.visits}\n`);
    process.stderr.write(`  key: ${S1.key}\n`);
    process.stderr.write(`S3: logπ=${S3.lp.toFixed(4)} chain_visits=${S3.visits}\n`);
    process.stderr.write(`  key: ${S3.key}\n`);
    process.stderr.write(`\nUnrestricted chain ratio S3/S1 = ${(S3.visits/S1.visits).toFixed(2)}\n`);
    process.stderr.write(`Target ratio S3/S1 = exp(${S3.lp} - (${S1.lp})) = ${Math.exp(S3.lp - S1.lp).toFixed(2)}\n`);
    process.stderr.write(`Chain bias factor = ${(Math.exp(S3.lp - S1.lp) / (S3.visits/S1.visits)).toFixed(2)}\n\n`);

    // Capture History snapshots by replaying the chain from seed 20260601 until
    // we see each suspect at h_pre OR h_proposed.
    // For simplicity: construct them directly from MSAs that match the keys.
    // S3 canonical:  PW=0,2:0-0;1-1;2-2;3-3|1,2:0-2;1-3|2,4:0-0;1-1;2-2;3-3|3,4:0-2;1-3
    // S1 shifted:   PW=0,2:2-0;3-1|1,2:0-0;1-1|2,4:0-2;1-3|3,4:0-0;1-1
    //
    // Decoding S3 PW alignments:
    //   0,2 (A-P): 0-0;1-1;2-2;3-3 → A 4-long aligned position-for-position to P 4-long.
    //   1,2 (B-P): 0-2;1-3        → B (length 2) aligns to P's positions 2,3.
    //   2,4 (P-R): 0-0;1-1;2-2;3-3 → P 4-long aligned to R 4-long pos-for-pos.
    //   3,4 (C-R): 0-2;1-3        → C aligns to R's positions 2,3.
    //
    // Decoding S1 PW alignments:
    //   0,2 (A-P): 2-0;3-1        → A's positions 2,3 align to P's 0,1.  P is length 2.
    //   1,2 (B-P): 0-0;1-1        → B aligned to P pos-for-pos.  P length 2.
    //   2,4 (P-R): 0-2;1-3        → P's 2 positions align to R's positions 2,3.  R length 4?
    //   3,4 (C-R): 0-0;1-1        → C aligned to R pos-for-pos.
    //
    // Synthesize MSAs that produce these alignments.
    // S3 (canonical, 4 MSA cols): A and P aligned pos-for-pos; B aligned to P[2,3];
    // C aligned to R[0,1].  P, R sequences unknown (placeholder '*').
    const S3_msa = parseTreeAndMSA(newick, new Map([
        ['A', '0101'],
        ['B', '--01'],
        ['C', '01--'],
        ['P', '****'],
        ['R', '****'],
    ]), alphabet).history;

    // S1 (shifted, 6 MSA cols): A's first 2 residues occupy their own MSA cols;
    // A's last 2 aligned to P[0,1]; P aligned to R[2,3]; C aligned to R[0,1];
    // B aligned to P pos-for-pos (so B residues at MSA cols 5, 6 — same as P).
    const S1_msa = parseTreeAndMSA(newick, new Map([
        ['A', '01--01'],
        ['B', '----01'],
        ['C', '--01--'],
        ['P', '----**'],
        ['R', '--****'],
    ]), alphabet).history;

    const S3_keyConstructed = fullHistoryKey(S3_msa);
    const S1_keyConstructed = fullHistoryKey(S1_msa);
    process.stderr.write(`Constructed S3 key matches chain S3? ${S3_keyConstructed === S3.key}\n`);
    process.stderr.write(`Constructed S1 key matches chain S1? ${S1_keyConstructed === S1.key}\n`);
    if (S3_keyConstructed !== S3.key) {
        process.stderr.write(`  constructed S3: ${S3_keyConstructed}\n`);
        process.stderr.write(`  chain S3:        ${S3.key}\n`);
    }
    if (S1_keyConstructed !== S1.key) {
        process.stderr.write(`  constructed S1: ${S1_keyConstructed}\n`);
        process.stderr.write(`  chain S1:        ${S1.key}\n`);
    }

    const N_RESTRICTED = parseInt(process.env.STAT_N ?? '200000', 10);
    const SEED = parseInt(process.env.STAT_SEED ?? '20260601', 10);
    const expansionProb = 0.6;
    const bandWidth = Infinity;

    // Restricted chain: from current state (S3 initially), propose via AlignSubtree,
    // accept iff (tgt ∈ {S1, S3}) AND (Math.log(rng) < logHR).
    let h_cur: History = S3_msa;
    let cur_label = 'S3';
    const rng = seededRNG(SEED);

    let v1 = 0, v3 = 0;
    let n_propose_S1 = 0, n_propose_S3 = 0, n_propose_other = 0;
    let n_accept_S1 = 0, n_accept_S3 = 0;
    let n_propose_S1_from_S1 = 0, n_propose_S1_from_S3 = 0;
    let n_propose_S3_from_S1 = 0, n_propose_S3_from_S3 = 0;
    let n_accept_S1_from_S3 = 0, n_accept_S3_from_S1 = 0;

    process.stderr.write(`\nRunning restricted chain: N=${N_RESTRICTED}, seed=${SEED}\n`);
    const t0 = Date.now();

    for (let iter = 0; iter < N_RESTRICTED; iter++) {
        // Tally current state visit
        if (cur_label === 'S1') v1++;
        else if (cur_label === 'S3') v3++;

        // SampleSubtree + AlignSubtree
        const [subtree, rootNode, leaves] = SampleSubtree(rng, h_cur.tree, expansionProb);
        if (leaves.length < 2) continue;
        const filteredLeaves = leaves.filter(l => l !== rootNode);
        if (filteredLeaves.length < 2) continue;

        const nodes = new Set(GetTreeNodes(subtree));
        nodes.add(rootNode);

        let proposed: History;
        let logHR: number;
        try {
            const [_proposed, _logHR] = await AlignSubtree(
                rng, nodes, rootNode, filteredLeaves, h_cur, bandWidth, params,
            );
            proposed = _proposed;
            logHR = _logHR;
        } catch (e) {
            // Bad proposal (NaN, invalid history, etc.) — reject
            continue;
        }
        if (!isValidHistory(proposed)) continue;
        if (Number.isNaN(logHR)) continue;

        const tgtKey = fullHistoryKey(proposed);
        let tgt_label: string | null = null;
        if (tgtKey === S1.key) { tgt_label = 'S1'; n_propose_S1++; }
        else if (tgtKey === S3.key) { tgt_label = 'S3'; n_propose_S3++; }
        else { n_propose_other++; continue; }  // off-channel: silent reject

        // Per-channel counters
        if (tgt_label === 'S1' && cur_label === 'S1') n_propose_S1_from_S1++;
        if (tgt_label === 'S1' && cur_label === 'S3') n_propose_S1_from_S3++;
        if (tgt_label === 'S3' && cur_label === 'S1') n_propose_S3_from_S1++;
        if (tgt_label === 'S3' && cur_label === 'S3') n_propose_S3_from_S3++;

        if (Math.log(rng()) < logHR) {
            // Accept
            h_cur = proposed;
            const prev_label = cur_label;
            cur_label = tgt_label!;
            if (tgt_label === 'S1') {
                n_accept_S1++;
                if (prev_label === 'S3') n_accept_S1_from_S3++;
            } else {
                n_accept_S3++;
                if (prev_label === 'S1') n_accept_S3_from_S1++;
            }
        }

        // Progress every 10K iters
        if ((iter + 1) % 10000 === 0) {
            const ratio = v1 > 0 ? v3 / v1 : Infinity;
            const elapsed = (Date.now() - t0) / 1000;
            process.stderr.write(
                `  iter=${iter+1}  v1=${v1} v3=${v3} ratio=${ratio.toFixed(2)} `
                + `propS1=${n_propose_S1} propS3=${n_propose_S3} propOff=${n_propose_other}  `
                + `${elapsed.toFixed(0)}s\n`
            );
        }
    }

    const ratio = v1 > 0 ? v3 / v1 : Infinity;
    const target_ratio = Math.exp(S3.lp - S1.lp);
    const unrestricted_ratio = S3.visits / S1.visits;

    process.stderr.write(`\n=== FINAL ===\n`);
    process.stderr.write(`Iterations: ${N_RESTRICTED}\n`);
    process.stderr.write(`Visits S1: ${v1}\n`);
    process.stderr.write(`Visits S3: ${v3}\n`);
    process.stderr.write(`Restricted ratio v3/v1: ${ratio.toFixed(3)}\n`);
    process.stderr.write(`Unrestricted (chain) ratio S3/S1: ${unrestricted_ratio.toFixed(3)}\n`);
    process.stderr.write(`Target ratio exp(logπ(S3) - logπ(S1)): ${target_ratio.toFixed(3)}\n`);
    process.stderr.write(`Bias factor (restricted vs target): ${(target_ratio / ratio).toFixed(3)}\n`);
    process.stderr.write(`Bias factor (unrestricted vs target): ${(target_ratio / unrestricted_ratio).toFixed(3)}\n`);
    process.stderr.write(`\nFlux statistics:\n`);
    process.stderr.write(`  S1 → S1 proposed: ${n_propose_S1_from_S1}\n`);
    process.stderr.write(`  S1 → S3 proposed: ${n_propose_S3_from_S1}, accepted: ${n_accept_S3_from_S1}\n`);
    process.stderr.write(`  S3 → S1 proposed: ${n_propose_S1_from_S3}, accepted: ${n_accept_S1_from_S3}\n`);
    process.stderr.write(`  S3 → S3 proposed: ${n_propose_S3_from_S3}\n`);
    process.stderr.write(`  off-channel proposed: ${n_propose_other}\n`);
}

await main();
