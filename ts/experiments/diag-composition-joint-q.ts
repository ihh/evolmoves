/**
 * Composition-bug diagnostic, part 2: measure joint forward Q empirically.
 *
 * Goal: given the S3→S1 proposal captured by diag-composition-bug-localize.ts,
 * call AlignSubtree with the SAME (nodes, leaves) inputs from a fresh RNG
 * N times, and count how often it produces S1.  Compare empirical joint Q
 * to exp(sumLog_h_1).
 *
 * If they agree → kernel's sumLog_h_1 is calibrated → bug is somewhere else
 * (composition vs reverse direction).
 * If they disagree → bug is in how per-iter log_h_1 terms sum to give the
 * joint forward Q.
 *
 * Also compute the empirical REVERSE joint Q: from S1, call AlignSubtree
 * with same (nodes, leaves) N times, count S3 outcomes.  Compare to
 * exp(sumLog_h_2) from the captured forward proposal.
 *
 * Detailed balance says:
 *   π(S3) · Q_fwd(S3→S1) · α(S3→S1) = π(S1) · Q_rev(S1→S3) · α(S1→S3)
 *
 * For augmented MH:
 *   α(i→j) = min(1, [π(j) · Q_rev(j-aux | i-aux)] / [π(i) · Q_fwd(i-aux | j-aux)])
 *
 * Channel chain ratio: visits(S3)/visits(S1) = π(S3)·α(S1→S3)·Q(...)/[π(S1)·α(S3→S1)·Q(...)]
 * (relations of accept/reject etc., bottom line: if the kernel is right, the
 * restricted chain converges to π(S3)/π(S1).  If sumLog_h_1 under-claims the
 * joint Q by factor C at S1, then α at S1→S3 is over-claimed by C, so the
 * chain over-visits S3 by C; equivalently under-visits S1.)
 *
 * The chain bias is FACTOR 5.04 (= 1.617 nats over-shoot in logHR).
 */

import * as fs from 'fs';
import * as path from 'path';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { History, parseTreeAndMSA, isValidHistory } from '../history';
import { AlignSubtree } from '../mcmc';
import { GetTreeNodes } from '../tree';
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
    const newick = `((A:${c.params['t[A]']},B:${c.params['t[B]']})P:${c.params['t[P]']},C:${c.params['t[C]']})R;`;

    const S3_msa = parseTreeAndMSA(newick, new Map([
        ['A', '0101'],
        ['B', '--01'],
        ['C', '01--'],
        ['P', '****'],
        ['R', '****'],
    ]), alphabet).history;
    const S1_msa = parseTreeAndMSA(newick, new Map([
        ['A', '01--01'],
        ['B', '----01'],
        ['C', '--01--'],
        ['P', '----**'],
        ['R', '--****'],
    ]), alphabet).history;

    const S3_key = fullHistoryKey(S3_msa);
    const S1_key = fullHistoryKey(S1_msa);
    process.stderr.write(`S3 key: ${S3_key}\n`);
    process.stderr.write(`S1 key: ${S1_key}\n\n`);

    const bandWidth = Infinity;
    // From the captured proposal: subtreeBranches = ["0,2","1,2","2,4","3,4"]
    // orderedLeaves = [3, 0].  Hence nodes = {0,1,2,3,4}, rootNode = ?
    // Look at the chain — the rootNode is the node that the leaves orient around.
    // SampleSubtree returns (subtree, rootNode, leaves).  Need to figure out rootNode.
    // Since orderedLeaves=[3,0] and leaves are popped: x=0 first means pop() returns 0.
    // Then x=3.  AlignSubtreeRecordSplits processes them as: x=0 → m=parent(0)=2,
    // sibs={1}, so std iter (l=parent(2)=4, m=2, n=1, x=0).  Wait but we got
    // iter 0 = DEG (m=4,x=3), iter 1 = STD (l=1,m=2,n=4,x=0).
    // Iter records are in REVERSE peel order (since rewind iterates reverse).
    // So peel order was: x=0 first (std), then x=3 (deg). orderedLeaves is [3,0],
    // pop returns 0 (last), then 3. OK. So rootNode is the node such that
    // peeling x=0 gives parent(0)=2, sibs={1} (filtered to subtree nodes = all),
    // and peeling x=3 gives parent(3)=4, sibs={} (because by then we've merged
    // 1-2-4 into 1-4, so node 2 is gone; m=4 has only one child).
    // OK so I'll just use SampleSubtree results.  Actually let me pass nodes/leaves directly.
    //
    // Looking at SampleSubtree: returns (tree, root, leaves). The leaves are in the
    // order they should be peeled (popped).  orderedLeavesOfRealignedSubtree=[3,0]
    // means pop returns 0 first.  So we need leaves=[3,0] (with pop ordering).
    //
    // We need to find what rootNode produces this peel pattern.  Probably rootNode=4
    // (the original root), and the subtree is the full tree.  Let's just use the
    // full tree with the right root.
    //
    // From the orderedLeaves output [3,0] and iter records, we can infer:
    //  - Pop order: x=0 (std), then x=3 (deg).
    //  - First pop: x=0, m=parent(0,tree,root)=2, parent(2,tree,root)=4, so l=4, n=1.
    //    Wait but iter 1 has l=1, m=2, n=4 — that means l=1, n=4.  So parent(2)=1 in tree,
    //    Children(2,tree,root)\{0}={4}.  So root must be 1.  Hmm.  Actually let me trust the
    //    iter records: STD has (l=1, m=2, n=4, x=0).  l is parent(m), n is sibling.
    //    So with root=1, parent(2)=1, Children(2)={0,4}, OK that fits.
    //
    //    But the original tree is ((A:t,B:t)P:t,C:t)R where A=0, B=1, C=3, P=2, R=4.
    //    The tree edges are: {0,2}, {1,2}, {2,4}, {3,4}.  Rooting at node 1 (B):
    //    - parent(0)=2 (since {0,2}), parent(2)=1 (since {1,2}), parent(1)=null (root).
    //    But {3,4} and {2,4} are also edges.  parent(4)=2 (since the path from 4 to root=1
    //    goes 4→2→1).  And parent(3)=4.
    //    So when we pop x=0: m=parent(0)=2.  Children(2, tree, root=1) = neighbors of 2 minus parent.
    //    Neighbors of 2 = {0,1,4}.  parent(2)=1.  So Children(2) = {0,4}.  Sibs of 0 = {4}.
    //    OK so l = parent(m=2) = 1, n = 4.  Matches iter records.
    //    After merge: tree has new edge 1-4 (l-n), with edges {1,4},{3,4} remaining.
    //    SampledPaths has phi_ln = phi_lm o phi_mn = phi_{1,2} o phi_{2,4}.
    //    Then we pop x=3: m=parent(3)=4.  Children(4, tree') = {1,3}\parent(4)?
    //    parent(4) is now 1 (since 1-4 edge).  So Children(4) = {3}.  Sibs of 3 = {}.
    //    DEG iter: m=4, x=3.  ✓
    //
    // So rootNode = 1.

    const rootNode = 1;
    const nodes = new Set([0, 1, 2, 3, 4]);
    const filteredLeaves_pop = [3, 0];  // pop order: pop returns 0 first (last in array)

    // === Test 1: empirical forward joint Q from S3 ===
    process.stderr.write(`=== Test 1: empirical forward joint Q from S3 ===\n`);
    process.stderr.write(`nodes=${[...nodes]}, rootNode=${rootNode}, orderedLeaves=${filteredLeaves_pop}\n\n`);

    const N = 100000;
    let nS1 = 0, nS3 = 0, nOther = 0, nError = 0;
    const t0 = Date.now();
    let sumLogHR = 0;
    let sumLogHR_S3_to_S1 = 0;
    let sumLogHR_S3_to_S3 = 0;
    for (let k = 0; k < N; k++) {
        const rng = mersenneTwisterRNG(1000000 + k);
        try {
            const [proposed, logHR] = await AlignSubtree(
                rng, nodes, rootNode, [...filteredLeaves_pop],  // make copy because pop mutates
                S3_msa, bandWidth, params,
            );
            if (!isValidHistory(proposed) || Number.isNaN(logHR)) { nError++; continue; }
            const tgtKey = fullHistoryKey(proposed);
            sumLogHR += logHR;
            if (tgtKey === S1_key) { nS1++; sumLogHR_S3_to_S1 += logHR; }
            else if (tgtKey === S3_key) { nS3++; sumLogHR_S3_to_S3 += logHR; }
            else { nOther++; }
        } catch (e) { nError++; continue; }
    }
    const t1 = Date.now();
    process.stderr.write(`N=${N}, nS1=${nS1}, nS3=${nS3}, nOther=${nOther}, nError=${nError}, time=${((t1-t0)/1000).toFixed(1)}s\n`);
    const p_S1 = nS1 / N;
    process.stderr.write(`Empirical P(S3→S1) = ${nS1}/${N} = ${p_S1.toExponential(4)}, log = ${Math.log(p_S1).toFixed(4)}\n`);
    process.stderr.write(`Empirical P(S3→S3) = ${nS3}/${N} = ${(nS3/N).toExponential(4)}\n`);
    process.stderr.write(`Mean logHR (S3→S1): ${(sumLogHR_S3_to_S1/Math.max(nS1,1)).toFixed(4)}\n`);
    process.stderr.write(`Mean logHR (S3→S3): ${(sumLogHR_S3_to_S3/Math.max(nS3,1)).toFixed(4)}\n`);

    // The kernel's sumLog_h_1 captured earlier was -3.283.
    // sumLog_h_1 is the forward density of THIS SPECIFIC outcome sequence; if there are
    // multiple paths leading to S1 from S3 (different iter outcomes that yield the same S1),
    // empirical P(S3→S1) ≥ exp(sumLog_h_1) of any one path.

    // === Test 2: empirical reverse joint Q from S1 ===
    process.stderr.write(`\n=== Test 2: empirical reverse joint Q from S1 ===\n`);
    let nS1r = 0, nS3r = 0, nOtherR = 0, nErrorR = 0;
    let sumLogHR_S1_to_S3 = 0;
    let sumLogHR_S1_to_S1 = 0;
    const t2 = Date.now();
    for (let k = 0; k < N; k++) {
        const rng = mersenneTwisterRNG(2000000 + k);
        try {
            const [proposed, logHR] = await AlignSubtree(
                rng, nodes, rootNode, [...filteredLeaves_pop],
                S1_msa, bandWidth, params,
            );
            if (!isValidHistory(proposed) || Number.isNaN(logHR)) { nErrorR++; continue; }
            const tgtKey = fullHistoryKey(proposed);
            if (tgtKey === S1_key) { nS1r++; sumLogHR_S1_to_S1 += logHR; }
            else if (tgtKey === S3_key) { nS3r++; sumLogHR_S1_to_S3 += logHR; }
            else { nOtherR++; }
        } catch (e) { nErrorR++; continue; }
    }
    const t3 = Date.now();
    process.stderr.write(`N=${N}, nS1=${nS1r}, nS3=${nS3r}, nOther=${nOtherR}, nError=${nErrorR}, time=${((t3-t2)/1000).toFixed(1)}s\n`);
    const p_S1_to_S3 = nS3r / N;
    process.stderr.write(`Empirical P(S1→S3) = ${nS3r}/${N} = ${p_S1_to_S3.toExponential(4)}, log = ${Math.log(p_S1_to_S3).toFixed(4)}\n`);
    process.stderr.write(`Empirical P(S1→S1) = ${nS1r}/${N} = ${(nS1r/N).toExponential(4)}\n`);
    process.stderr.write(`Mean logHR (S1→S3): ${(sumLogHR_S1_to_S3/Math.max(nS3r,1)).toFixed(4)}\n`);
    process.stderr.write(`Mean logHR (S1→S1): ${(sumLogHR_S1_to_S1/Math.max(nS1r,1)).toFixed(4)}\n`);

    // === Test 3: DB check ===
    process.stderr.write(`\n=== Detailed-balance check ===\n`);
    // The chain visit ratio v(S3)/v(S1) under restricted chain = π(S3)·κ(S3,S1)/[π(S1)·κ(S1,S3)]
    // For augmented MH with acceptance prob clipped to 1, the dominant correction is the
    // expected acceptance rate, but for THIS specific channel (we know the kernel logHR
    // values), DB says:  N_acc(S3→S1) = N_acc(S1→S3) which means
    //   p(S3→S1) · min(1, exp(logHR_S3→S1)) · π(S3) = p(S1→S3) · min(1, exp(logHR_S1→S3)) · π(S1)
    // where p(i→j) = empirical propose prob.  Equivalently:
    //   N(S3) · p(S3→S1) · acc(S3→S1) = N(S1) · p(S1→S3) · acc(S1→S3)
    // Where N(state) ~ exp(logπ(state)) = exp target measure.

    const logPi_S3 = -15.604, logPi_S1 = -22.963;
    const log_p_S3_to_S1 = Math.log(Math.max(nS1, 1) / N);
    const log_p_S1_to_S3 = Math.log(Math.max(nS3r, 1) / N);
    const logHR_S3_to_S1 = sumLogHR_S3_to_S1 / Math.max(nS1, 1);
    const logHR_S1_to_S3 = sumLogHR_S1_to_S3 / Math.max(nS3r, 1);

    // Acceptance ratio: min(1, exp(logHR)).  At equilibrium, DB requires:
    //   logπ_i + log_p(i→j) + min(0, logHR_{i→j}) = logπ_j + log_p(j→i) + min(0, logHR_{j→i})
    // ASSUMING the kernel's logHR is correct.  Compute residual:
    const lhs = logPi_S3 + log_p_S3_to_S1 + Math.min(0, logHR_S3_to_S1);
    const rhs = logPi_S1 + log_p_S1_to_S3 + Math.min(0, logHR_S1_to_S3);
    process.stderr.write(`logπ(S3) + log p(S3→S1) + min(0, logHR_S3→S1) = ${logPi_S3} + ${log_p_S3_to_S1.toFixed(4)} + ${Math.min(0, logHR_S3_to_S1).toFixed(4)} = ${lhs.toFixed(4)}\n`);
    process.stderr.write(`logπ(S1) + log p(S1→S3) + min(0, logHR_S1→S3) = ${logPi_S1} + ${log_p_S1_to_S3.toFixed(4)} + ${Math.min(0, logHR_S1_to_S3).toFixed(4)} = ${rhs.toFixed(4)}\n`);
    process.stderr.write(`DB residual (LHS - RHS) = ${(lhs - rhs).toFixed(4)} nats\n`);
    process.stderr.write(`Expected bias from chain measurement: +1.617 nats\n`);

    // What this means:
    //   If LHS - RHS = +1.617:  the chain stays at S3 1.617 nats more than it "should" → S3 over-visited
    //   If LHS - RHS = 0:        kernel is calibrated on this channel (so the chain bias is from
    //                            OTHER channels in the restricted chain).
    //
    // Decomposition: which factor is off?
    //   - log p(i→j) is empirical, from kernel itself
    //   - logHR is from kernel itself
    //   - logπ is target distribution
    // So the DB residual IS the bias.  If we have logHR_S3→S1 = -4.9 and logHR_S1→S3 should = +4.9
    // by involution, but actually the kernel reports something else for S1→S3, we'll see it here.
}

await main();
