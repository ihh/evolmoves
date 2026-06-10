/**
 * Matched-reverse aux involution check.
 *
 * Capture a forward S3→S1 proposal with aux A = (ψ_S3, π_1_fwd, π_2_fwd).
 * The forward produces final state h' = S1, with σ_at_S1 = postRebuildPaths,
 * and σ_i = ψ-chunks-from-S3.
 *
 * The matched-reverse aux at S1 is A^-1 = (σ_at_S1, σ_1_fwd, σ_2_fwd).
 * Apply the reverse kernel with this forced aux — verify it lands at S3
 * with logHR = -forward's logHR.
 *
 * The reverse kernel's forward density of π_i^rev = σ_i_fwd needs to be
 * computed AT THE SAME context that the FORWARD direction used for log_h_2_fwd.
 * If they differ, that's the bug.
 */

import * as fs from 'fs';
import * as path from 'path';
import { TKF92Params, TKF92JointPairHMM } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { History, parseTreeAndMSA, isValidHistory, BuildMSA } from '../history';
import {
    AlignSubtree, AlignSubtreeBreakdown,
    AlignSubtreeRecordSplits,
    SamplePaths, SplitAndAlign, AlignNodes,
    logSplitAndAlignProbDecomposed, logAlignNodesProb,
} from '../mcmc';
import { mersenneTwisterRNG } from '../rng';
import { SmideStatePath, SmideStateIndex } from '../smide';
import { StatePathToPairAlign } from '../hmm';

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
    return parts.join('||');
}

async function findProposal(
    src: History, tgtKey: string, nodes: Set<number>, rootNode: number,
    leavesPop: number[], bandWidth: number, params: TKF92Params,
    seedStart: number, maxAttempts: number,
): Promise<{ seed: number, logHR: number, breakdown: AlignSubtreeBreakdown, proposed: History } | null> {
    for (let k = 0; k < maxAttempts; k++) {
        const seed = seedStart + k;
        const rng = mersenneTwisterRNG(seed);
        try {
            const [proposed, logHR, breakdown] = await AlignSubtree(
                rng, nodes, rootNode, [...leavesPop], src, bandWidth, params,
            );
            if (!isValidHistory(proposed) || Number.isNaN(logHR)) continue;
            const propKey = fullHistoryKey(proposed).substring(0, 200);
            if (propKey === tgtKey.substring(0, 200)) return { seed, logHR, breakdown, proposed };
        } catch (e) { continue; }
    }
    return null;
}

function pathSummary(p: SmideStatePath | undefined): string {
    if (!p) return '<undefined>';
    return `[${p.map(s => SmideStateIndex[s] ?? s).join(',')}]`;
}

async function main() {
    const FIXTURE = 'marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_0101v01v01.json';
    const c = JSON.parse(fs.readFileSync(path.join(FIXTURE_ROOT, FIXTURE), 'utf8'));
    const alphabet: Alphabet = ['0', '1'];
    const params = dnaParams(c.params['insRate'], c.params['delRate'], c.params['r'], alphabet);
    const newick = `((A:${c.params['t[A]']},B:${c.params['t[B]']})P:${c.params['t[P]']},C:${c.params['t[C]']})R;`;

    const S3_msa = parseTreeAndMSA(newick, new Map([
        ['A', '0101'], ['B', '--01'], ['C', '01--'], ['P', '****'], ['R', '****'],
    ]), alphabet).history;
    const S1_msa = parseTreeAndMSA(newick, new Map([
        ['A', '01--01'], ['B', '----01'], ['C', '--01--'], ['P', '----**'], ['R', '--****'],
    ]), alphabet).history;

    const S3_key = fullHistoryKey(S3_msa);
    const S1_key = fullHistoryKey(S1_msa);

    const bandWidth = Infinity;
    const rootNode = 3;
    const nodes = new Set([0, 1, 2, 3, 4]);
    const leaves = [1, 0];

    process.stderr.write(`Probing the violating tuple: root=${rootNode}, leaves=${leaves}\n\n`);

    // Capture forward S3→S1.
    const fwd = await findProposal(S3_msa, S1_key, nodes, rootNode, leaves, bandWidth, params, 1, 50000);
    if (!fwd) { process.stderr.write(`No S3→S1 proposal.\n`); return; }
    process.stderr.write(`Found S3→S1 at seed=${fwd.seed}, logHR=${fwd.logHR.toFixed(4)}\n`);

    // Construct the matched-reverse aux at S1.
    // σ_at_S1 = forward's postRebuildPaths.
    // σ_i = forward's ψ-chunks (= sampledPaths restricted to branches iter i creates).
    //
    // To compute logHR for matched-reverse at S1, we need:
    //   logHR_rev = log π(S3) - log π(S1) + log P(σ_S1 over S1's subtree | S1)
    //              - log P(σ_S3 over S1's subtree-in-reverse-direction | S1)   [hmm: this gets weird]
    //              + Σ log P(π_i_fwd | rev_i_at_S1 evaluated at h^0_rev) -- the matched-reverse iter's reverse density
    //              - Σ log P(σ_i | fwd_i_at_S1 evaluated at h'_prime_pre_iter_rev) -- the matched-reverse iter's forward density
    //
    // The matched-rev aux corresponds to running AS at S1 with:
    //   ψ' = σ_at_S1 (postRebuildPaths of forward)
    //   π_i^rev = σ_i = ψ-chunks of forward's ψ_at_S3 paths
    //
    // The reverse direction's iter outputs π_i^rev = σ_i should match what AlignSubtree would
    // produce.  At each iter, the reverse direction's "matched-reverse" iter outcomes π_i^rev
    // are the ψ-chunks of σ_at_S3.
    //
    // But the algorithm in TS doesn't allow forcing iter outcomes.  Instead, we use the
    // captured breakdown to GET the relevant densities.

    // The forward breakdown has all the components we need.
    // Forward direction's:
    //   - logProbSampledPathsFwd = log P(ψ_S3 | S3)
    //   - logSampledPathsProbRev_usingPostRebuild = log P(σ_at_S1 | S1) — the reverse direction's
    //     "ψ_init" sample density when ψ' = σ_at_S1.
    //   - Σ log_h_1 = Σ log P(π_i_fwd | fwd_i_at_S3, etc.)
    //   - Σ log_h_2 = Σ log P(σ_i | rev_i_at_S3 — but evaluated at h^0_fwd, the FORWARD direction's pre-peel snapshot)
    //
    // For matched-reverse at S1:
    //   - log P(ψ' = σ_at_S1 | S1) = forward's logSampledPathsProbRev_usingPostRebuild  ✓ (already known)
    //   - log P(σ_i_S3 (the "ψ-chunks" used in fwd as σ) | fwd_i_at_S1) = ???  (we need to compute this from S1's perspective)
    //
    // The crucial test: if the kernel were a true involution, the forward and matched-reverse
    // log_h values would line up.

    // To get the "matched-reverse forward density" log P(σ_i_fwd | fwd_i_at_S1):
    // We re-run AlignSubtree at S1 with the SAME (subtree, leaves) but ALSO force the initial
    // ψ' to be σ_at_S1.  Then the iter's forward sampler call (SplitAndAlign / AlignNodes) at S1
    // would generate something — we don't care about what it produces, we just want the DENSITY
    // of the specific outcome σ_i_fwd at S1's iter context.

    // The cleanest way: use logSplitAndAlignProbDecomposed and logAlignNodesProb directly with
    // S1-side inputs to evaluate density of σ_i_fwd (= ψ-chunks of S3) at the S1-side iter.
    //
    // But the contexts in S1's iter would be:
    //   - For iter 0 (DEG, m=4, x=1): h_prime_pre_iter_S1 = h^_flat^_S1 = state after both
    //     peels in REVERSE direction starting from S1 with ψ' = σ_at_S1.
    //   - But peeling at S1 with ψ' = σ_at_S1 ≠ peeling at S1 with naturally-sampled ψ_S1.
    //
    // Wait — is the peel deterministic given (h, ψ)?  Looking at AlignSubtreeRecordSplits, yes:
    // the peel is deterministic given (history, sampledPaths).  The ψ is used to (a) merge
    // branches (the merge alignment is determined by ψ_lm ∘ ψ_mn) and (b) record h^0 / h^(x) /
    // a_mx / etc.
    //
    // For matched-reverse at S1 with ψ' = σ_at_S1:
    // The peel would: pop x=0, m=parent(0,tree,root=3)=2, sibs={1}, std case.
    // ψ_lm = σ_{4,2} = transpose(σ_{2,4} = postRebuildPaths.get(2,4)).
    // ψ_mn = σ_{2,1} = transpose(σ_{1,2} = postRebuildPaths.get(1,2)).
    // Merge: phi_ln = ψ_lm ∘ ψ_mn.  Result: a (l=4, n=1) branch with composed alignment.
    //
    // We can call AlignSubtreeRecordSplits explicitly with S1 and σ_at_S1.

    // Use the captured breakdown to find σ_at_S1 = fwd's postRebuildPaths.
    process.stderr.write(`\nForward postRebuildPaths (= σ_at_S1):\n`);
    for (const [bk, p] of fwd.breakdown.postRebuildPaths.entries()) {
        process.stderr.write(`  ${bk}: ${pathSummary(p)}\n`);
    }

    // Now run AlignSubtreeRecordSplits on S1 with this σ_at_S1.
    // Note: we need to make a copy of the BranchPaths so the function doesn't mutate the
    // breakdown.
    const sigma_at_S1 = new (fwd.breakdown.postRebuildPaths.constructor as new () => typeof fwd.breakdown.postRebuildPaths)();
    for (const [bk, p] of fwd.breakdown.postRebuildPaths.entries()) {
        const [a, b] = bk.split(',').map(Number);
        sigma_at_S1.set(a, b, p);
    }

    const [splitsRev, h_flat_rev] = AlignSubtreeRecordSplits(
        nodes, [...leaves], rootNode, S1_msa, sigma_at_S1,
    );

    process.stderr.write(`\nReverse-direction h_flat (peel S1 with ψ' = σ_at_S1): ${fullHistoryKey(h_flat_rev).substring(0,200)}\n`);

    // Display the splits from this peel.
    process.stderr.write(`\nReverse splits (in record order):\n`);
    for (let i = 0; i < splitsRev.length; i++) {
        const [l, m, n, x, h0, hx, l_lm, l_mx, phi_ln, a_mx] = splitsRev[i];
        process.stderr.write(`  Split ${i}: l=${l} m=${m} n=${n} x=${x}\n`);
        process.stderr.write(`    l_lm=${l_lm} l_mx=${l_mx}\n`);
        process.stderr.write(`    phi_ln = ${pathSummary(phi_ln)}\n`);
        process.stderr.write(`    h^0: ${fullHistoryKey(h0).substring(0,200)}\n`);
    }

    // Now manually compute the matched-reverse logHR.
    // We need each iter's forward density of σ_i (= ψ-chunks from forward's ψ_at_S3).
    //
    // Forward's ψ_at_S3 entries (from initialSampledPaths of fwd.breakdown):
    process.stderr.write(`\nForward's ψ_at_S3 entries (= σ_i_forward used in matched-rev):\n`);
    const psi_S3 = new Map<string, SmideStatePath>();
    for (const [bk, p] of fwd.breakdown.initialSampledPaths!) {
        psi_S3.set(bk, p);
        process.stderr.write(`  ${bk}: ${pathSummary(p)}\n`);
    }

    // Match the iter records to the σ_i values.
    // fwd.breakdown.iterRecords are in rewind order (= reverse of splits order).
    // splits are in peel record order; rewind iterates them in reverse.
    // So splits[0] corresponds to iter K-1 of rewind, splits[K-1] to iter 0.

    process.stderr.write(`\nForward iter records (in rewind order):\n`);
    for (let i = 0; i < fwd.breakdown.iterRecords!.length; i++) {
        const r = fwd.breakdown.iterRecords![i];
        process.stderr.write(`  Iter ${i}: type=${r.type} l=${r.l} m=${r.m} n=${r.n} x=${r.x}\n`);
        if (r.phi_lm) process.stderr.write(`    phi_lm = ${pathSummary(r.phi_lm)}\n`);
        if (r.phi_mn) process.stderr.write(`    phi_mn = ${pathSummary(r.phi_mn)}\n`);
        process.stderr.write(`    phi_mx = ${pathSummary(r.phi_mx)}\n`);
        process.stderr.write(`    log_h1 mid=${r.log_h1_mid?.toFixed(4) ?? 'n/a'} align=${r.log_h1_align.toFixed(4)}\n`);
        process.stderr.write(`    log_h2 mid=${r.log_h2_mid?.toFixed(4) ?? 'n/a'} align=${r.log_h2_align.toFixed(4)}\n`);
    }
}

await main();
