/**
 * RNG-replay diagnostic: capture a specific bimodal AS call that triggers the
 * deg case, then replay it deterministically and inspect EXACT internal
 * state at the deg iter:
 *   - what is history_prime when AlignNodes is called?
 *   - what is h^0 when logAlignNodesProb is called?
 *   - what PSWMs at m and x do each see?
 *   - what is l_mx in each?
 *   - what is guidepair (at K=Infinity, should be inert but let's confirm)
 *
 * If they ARE identical, then logAlignNodesProb returns the same value as
 * AlignNodes' sampler density, contradicting the matched-rev test's finding.
 * That would mean the bug is in the matched-rev mapping itself (rev's
 * h^0_R differs from what forward's logAlignNodesProb sees).
 *
 * If they DIFFER, that pinpoints which input causes the divergence.
 */
import * as fs from 'fs';
import * as path from 'path';
import { parseTreeAndMSA } from '../history';
import { runMCMC } from '../mcmc-runner';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { withCallCount, fastForwardRNG } from '../rng';
import { SampleSubtree, AlignSubtree, logAlignNodesProb, AlignNodes } from '../mcmc';
import { GetTreeNodes, makeBranchKey, parseBranch } from '../tree';
import { logHistoryRootPSWM } from '../felsenstein';

function dnaParams(lambda: number, mu: number, r: number, alphabet: Alphabet): TKF92Params {
    const mapping = createDummyAlphabetMapping(alphabet);
    const k = alphabet.length;
    const Q = new DenseRateMatrix(mapping);
    for (let i = 0; i < k; i++) for (let j = 0; j < k; j++) if (i !== j) Q.setRate(i, j, 1 / k);
    Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda, mu, r } };
}

type Weights = { alignSubtree: number; pruneGraftAlign: number; pruneGraft: number; treeScale: number; branchSlide: number };
function selectMove(rng: any, w: Weights): string {
    const r = rng() * (w.alignSubtree + w.pruneGraftAlign + w.pruneGraft + w.treeScale + w.branchSlide);
    let cum = w.alignSubtree;       if (r < cum) return 'alignSubtree';
    cum += w.pruneGraftAlign;       if (r < cum) return 'pruneGraftAlign';
    cum += w.pruneGraft;            if (r < cum) return 'pruneGraft';
    cum += w.treeScale;             if (r < cum) return 'treeScale';
    return 'branchSlide';
}

describe('Deg-iter context-replay diagnostic', () => {
    test('capture a deg-iter AS call, replay, inspect log_h1 vs log_h2 inputs', async () => {
        const fixPath = path.join(__dirname, '..', '..', 'experiments', 'oracle', 'fixtures', 'cases',
            'marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_0101v01v01.json');
        const c = JSON.parse(fs.readFileSync(fixPath, 'utf8'));
        const alphabet: Alphabet = ['0', '1'];
        const L = Math.max(c.seq_A.length, c.seq_B.length, c.seq_C.length);
        const padA = c.seq_A + '-'.repeat(L - c.seq_A.length);
        const padB = c.seq_B + '-'.repeat(L - c.seq_B.length);
        const padC = c.seq_C + '-'.repeat(L - c.seq_C.length);
        const newick = `((A:${c.params['t[A]']},B:${c.params['t[B]']})P:${c.params['t[P]']},C:${c.params['t[C]']})R;`;
        const h0 = parseTreeAndMSA(newick, new Map([['A', padA], ['B', padB], ['C', padC], ['P', '*'.repeat(L)], ['R', '*'.repeat(L)]] as any), alphabet).history;
        const params = dnaParams(c.params['insRate'], c.params['delRate'], c.params['r'], alphabet);

        const SEED = 20260524;
        const moveWeights: Weights = { alignSubtree: 1.0, pruneGraftAlign: 0, pruneGraft: 0, treeScale: 0, branchSlide: 0 };

        // Pass 1: find a forward AS call with nDeg=1 and large rewindLogHR_F.
        let target: any = null;
        await runMCMC(h0, {
            seed: SEED, numIterations: 500, params,
            moveWeights, subtreeExpansionProb: 0.6, bandWidth: Infinity,
            thinning: 1, burnIn: 0, logScaleBound: 0.5,
            skipSampledHistoriesStorage: true,
            onProposal: (h_pre: any, h_proposed: any, iter: number, mt: string, _: boolean, bd: any, rngCallCountBefore?: number) => {
                if (target || !bd || mt !== 'alignSubtree') return;
                // Target a deg-iter case where rev pairing IS type-matched: leaves contain 3 (C).
                if (bd.nDegIters === 1 && bd.nStdIters === 1 && (bd.orderedLeaves || []).includes(3)
                    && Math.abs(bd.sumLog_h_2 - bd.sumLog_h_1) > 0.3) {
                    target = { iter, rngCallCountBefore, h_pre, breakdown: bd };
                }
            },
        } as any);
        expect(target).not.toBeNull();
        console.log(`Captured AS call at iter=${target.iter}, callCount=${target.rngCallCountBefore}`);
        console.log(`  subtreeBranches=${target.breakdown.subtreeBranches.join(',')}`);
        console.log(`  orderedLeaves=${target.breakdown.orderedLeaves.join(',')}`);
        console.log(`  iters: ${target.breakdown.iterRecords.map((it: any) => `${it.type}(x=${it.x},m=${it.m})`).join(' ')}`);

        // Replay: fresh RNG → fast forward → execute selectMove + SampleSubtree + AlignSubtree.
        const rng2 = withCallCount(fastForwardRNG(SEED, target.rngCallCountBefore));
        const replayedMove = selectMove(rng2 as any, moveWeights);
        expect(replayedMove).toBe('alignSubtree');
        const [subtree, rootNode, leaves] = SampleSubtree(rng2 as any, target.h_pre.tree, 0.6);
        const filteredLeaves = leaves.filter((l: number) => l !== rootNode);
        const nodes = new Set(GetTreeNodes(subtree)); nodes.add(rootNode);
        console.log(`  replayed: rootNode=${rootNode}, leaves=[${filteredLeaves.join(',')}]`);

        // Now run AlignSubtree and capture the deg iter context.  We'll need to
        // hook into the internals.  Easiest: run AS, capture h_mx via the
        // returned history.  We can re-derive internal contexts by re-doing
        // the peel/rewind manually.

        // Step 1: peel
        const { AlignSubtreeRecordSplits, AlignSubtreeRewindSplits, SamplePaths } = require('../mcmc');
        const SubtreeBranches = require('../tree').SubtreeBranches;
        const subtreeBranches = SubtreeBranches(nodes, target.h_pre.tree);
        const [sampledPaths, _logProbSP] = SamplePaths(rng2 as any, subtreeBranches, rootNode, target.h_pre, params);
        const orderedLeavesCopy = [...filteredLeaves];
        const [splits, historyFlat] = AlignSubtreeRecordSplits(nodes, orderedLeavesCopy, rootNode, target.h_pre, sampledPaths);

        console.log(`\nSplits (peel order):`);
        for (let i = 0; i < splits.length; i++) {
            const [l, m, n, x, history_0] = splits[i];
            const tree_h0 = [...history_0.tree].sort();
            console.log(`  [${i}] x=${x}, m=${m}, l=${l}, n=${n}, history_0.tree=[${tree_h0.join(' ')}]`);
        }
        console.log(`  historyFlat.tree=[${[...historyFlat.tree].sort().join(' ')}]`);

        // Now manually walk the rewind to capture context at the deg iter.
        // CRITICAL FIX: actually run each std iter to UPDATE history_prime, so
        // that when we reach the deg iter, history_prime reflects the
        // post-std-iter state (not just the initial historyFlat).
        let history_prime: any = historyFlat;
        const { SplitAndAlign } = require('../mcmc');
        const { BuildMSA } = require('../history');
        for (let i = splits.length - 1; i >= 0; i--) {
            const [l, m, n, x, history_0, history_x, l_lm, l_mx] = splits[i];
            const isDeg = n === -1;
            console.log(`\nRewind iter (splits[${i}]):  ${isDeg ? 'DEG' : 'STD'}  m=${m} x=${x}`);
            console.log(`  history_prime.tree=[${[...history_prime.tree].sort().join(' ')}]`);
            console.log(`  history_0.tree=[${[...history_0.tree].sort().join(' ')}]`);
            // For deg case: print PSWMs at m and x in both contexts.
            if (isDeg) {
                const seqm_sampler = logHistoryRootPSWM(history_prime, m, params.sub);
                const seqx_sampler = logHistoryRootPSWM(history_x, x, params.sub);
                // logAlignNodesProb internally DeleteBranch(m, x, h^0) to get its hm, hx.
                const { DeleteBranch } = require('../history');
                const [hm_eval, hx_eval, l_mx_eval] = DeleteBranch(m, x, history_0);
                const seqm_eval = logHistoryRootPSWM(hm_eval, m, params.sub);
                const seqx_eval = logHistoryRootPSWM(hx_eval, x, params.sub);
                console.log(`  l_mx (sampler input): ${l_mx}`);
                console.log(`  l_mx (eval from DeleteBranch): ${l_mx_eval}`);
                console.log(`  seqm (sampler)  shape ${seqm_sampler.length}x${seqm_sampler[0]?.length}`);
                console.log(`  seqm (eval)     shape ${seqm_eval.length}x${seqm_eval[0]?.length}`);
                console.log(`  seqx (sampler)  shape ${seqx_sampler.length}x${seqx_sampler[0]?.length}`);
                console.log(`  seqx (eval)     shape ${seqx_eval.length}x${seqx_eval[0]?.length}`);
                // Compare seqm element-wise
                let maxDelta_m = 0, maxDelta_x = 0;
                for (let p = 0; p < Math.min(seqm_sampler.length, seqm_eval.length); p++) {
                    for (let k = 0; k < seqm_sampler[p].length; k++) {
                        maxDelta_m = Math.max(maxDelta_m, Math.abs(seqm_sampler[p][k] - seqm_eval[p][k]));
                    }
                }
                for (let p = 0; p < Math.min(seqx_sampler.length, seqx_eval.length); p++) {
                    for (let k = 0; k < seqx_sampler[p].length; k++) {
                        maxDelta_x = Math.max(maxDelta_x, Math.abs(seqx_sampler[p][k] - seqx_eval[p][k]));
                    }
                }
                console.log(`  max |seqm_sampler - seqm_eval| = ${maxDelta_m.toExponential(3)}`);
                console.log(`  max |seqx_sampler - seqx_eval| = ${maxDelta_x.toExponential(3)}`);
                console.log(`  sampler seqm[0]=${JSON.stringify(seqm_sampler[0])}`);
                console.log(`  eval    seqm[0]=${JSON.stringify(seqm_eval[0])}`);
                if (seqm_sampler.length > 1) {
                    console.log(`  sampler seqm[1]=${JSON.stringify(seqm_sampler[1])}`);
                    console.log(`  eval    seqm[1]=${JSON.stringify(seqm_eval[1])}`);
                }
                console.log(`\n  -- seqx values (entry where the NaN appeared):`);
                for (let p = 0; p < seqx_sampler.length; p++) {
                    console.log(`  sampler seqx[${p}]=${JSON.stringify(seqx_sampler[p])}`);
                    console.log(`  eval    seqx[${p}]=${JSON.stringify(seqx_eval[p])}`);
                }
                // Also print sequences and tree at history_x to understand:
                console.log(`\n  -- history_x (passed to sampler):`);
                console.log(`     tree=[${[...history_x.tree].sort().join(' ')}]`);
                console.log(`     seqLen=${JSON.stringify([...history_x.seqLen.entries()])}`);
                console.log(`     seqs=${JSON.stringify([...history_x.seqs.entries()])}`);
                console.log(`  -- hx_eval (from DeleteBranch in evaluator):`);
                console.log(`     tree=[${[...hx_eval.tree].sort().join(' ')}]`);
                console.log(`     seqLen=${JSON.stringify([...hx_eval.seqLen.entries()])}`);
                console.log(`     seqs=${JSON.stringify([...hx_eval.seqs.entries()])}`);
            }
            if (isDeg) break;
            // Run the std iter to update history_prime for the next iter.
            // (We need the guideMSA: use BuildMSA of target.h_pre as a stand-in;
            // at K=Infinity the envelope is inert.)
            const guideMSA = BuildMSA(target.h_pre);
            const [, , , h_mx_iter] = await SplitAndAlign(
                rng2 as any, l, m, n, x,
                history_prime, history_x, sampledPaths.get(l, n)!,
                l_lm, l_mx, guideMSA, Infinity, null, params,
            );
            history_prime = h_mx_iter;
            console.log(`  --- After std iter: history_prime.tree=[${[...history_prime.tree].sort().join(' ')}]`);
        }

        // ===== Now compare FORWARD context to MATCHED-REV context =====
        // For matched-rev: start at h' (= target.proposed?), use REVERSED leaves.
        // Actually we don't have h_prime stored.  Re-run forward AS to get it.
        const rng3 = withCallCount(fastForwardRNG(SEED, target.rngCallCountBefore));
        selectMove(rng3 as any, moveWeights);
        const [subtree3, root3, leaves3] = SampleSubtree(rng3 as any, target.h_pre.tree, 0.6);
        const fLeaves3 = leaves3.filter((l: number) => l !== root3);
        console.log(`SampleSubtree replay: subtree.size=${subtree3.size}, root3=${root3}, leaves3=[${leaves3.join(',')}], fLeaves3=[${fLeaves3.join(',')}]`);
        console.log(`  vs target.breakdown.orderedLeaves=${target.breakdown.orderedLeaves.join(',')}, expected rootNode (peripheral not in orderedLeaves)`);
        const nodes3 = new Set(GetTreeNodes(subtree3)); nodes3.add(root3);
        const fLeaves3_copy = [...fLeaves3];  // AlignSubtree mutates the leaf array
        const [h_prime, , ] = await AlignSubtree(rng3 as any, nodes3, root3, fLeaves3_copy, target.h_pre, Infinity, params);

        // Now peel h_prime with reversed leaves and find its deg iter's h^0_R.
        const revLeaves = [...fLeaves3].reverse();
        const subtreeBranchesR = SubtreeBranches(nodes3, h_prime.tree);
        // SamplePaths for matched-rev: would use ψ' from forward; here we just use any to get splits.
        // The splits' history_0 is determined by tree structure + alignment, independent of ψ paths used in SamplePaths.
        // Use h_prime's existing alignments — we don't need a SamplePaths call to compute h^0_R.
        const orderedLeavesR_copy = [...revLeaves];
        // Need to pass sampledPaths to AlignSubtreeRecordSplits (it stores phi_ln in splits).
        // Use any RNG-sampled paths.
        const rng_aux = withCallCount(fastForwardRNG(SEED + 999, 0));
        const [sampledPathsR, ] = SamplePaths(rng_aux as any, subtreeBranchesR, root3, h_prime, params);
        console.log(`Rev setup: h_prime.tree=[${[...h_prime.tree].sort().join(' ')}], subtreeBranchesR.size=${subtreeBranchesR.size}, fLeaves3=[${fLeaves3.join(',')}], revLeaves=[${revLeaves.join(',')}], root3=${root3}`);
        const [splitsR, ] = AlignSubtreeRecordSplits(nodes3, orderedLeavesR_copy, root3, h_prime, sampledPathsR);
        console.log(`Rev splits.length=${splitsR.length}`);
        console.log(`\nREV-direction splits at h_prime with revLeaves:`);
        for (let i = 0; i < splitsR.length; i++) {
            const [l, m, n, x, history_0, ,] = splitsR[i];
            console.log(`  [${i}] x=${x}, m=${m}, l=${l}, n=${n}, history_0.tree=[${[...history_0.tree].sort().join(' ')}]`);
        }

        // Pair: forward splits[i] x=X (where deg) ↔ rev splits[j] x=X.
        const fwdDegIdx = splits.findIndex((s: any) => s[2] === -1);
        const revDegIdx = splitsR.findIndex((s: any) => s[2] === -1);
        if (fwdDegIdx < 0 || revDegIdx < 0) {
            console.log(`Forward deg idx=${fwdDegIdx}, rev deg idx=${revDegIdx}; can't pair.`);
            return;
        }
        const [fwdL, fwdM, fwdN, fwdX, fwdH0] = splits[fwdDegIdx];
        const [revL, revM, revN, revX, revH0] = splitsR[revDegIdx];
        console.log(`\nPaired deg iters: forward x=${fwdX}, m=${fwdM}; rev x=${revX}, m=${revM}`);

        if (fwdX !== revX) console.log(`!!! deg iter leaves differ: fwd=${fwdX} vs rev=${revX}`);
        if (fwdM !== revM) console.log(`!!! deg iter m differs: fwd=${fwdM} vs rev=${revM}`);

        // Forward log_h1 is at history_prime_F (NOT at h^0_F).  history_prime_F is the rewind state right before the deg iter.
        // For our case (deg is the FIRST rewind iter), history_prime_F = historyFlat (forward).
        const { DeleteBranch } = require('../history');
        const [hmF_eval, hxF_eval, lmxF_eval] = DeleteBranch(fwdM, fwdX, fwdH0);
        const seqmF_eval = logHistoryRootPSWM(hmF_eval, fwdM, params.sub);

        // Forward sampler context: history_prime_F (= historyFlat for first rewind iter).
        // To get this: pop the LAST split (deg), simulate the std iter to update history_prime.
        // But for deg-as-first-rewind, history_prime = historyFlat.  Get it from the splits.
        // splits returns historyFlat as the second element — but we already have it: const [splits, historyFlat] = ...
        const hmF_sampler = historyFlat;  // forward's deg iter's sampler hm
        const seqmF_sampler = logHistoryRootPSWM(hmF_sampler, fwdM, params.sub);

        // Rev evaluator context: h^0_R via DeleteBranch.
        const [hmR_eval, hxR_eval, lmxR_eval] = DeleteBranch(revM, revX, revH0);
        const seqmR_eval = logHistoryRootPSWM(hmR_eval, revM, params.sub);

        console.log(`\nPSWM at m=R comparison:`);
        console.log(`  Forward sampler (history_prime_F): ${JSON.stringify(seqmF_sampler[0])}`);
        console.log(`  Forward evaluator (h^0_F):         ${JSON.stringify(seqmF_eval[0])}`);
        console.log(`  Rev evaluator (h^0_R):             ${JSON.stringify(seqmR_eval[0])}`);

        // Trees at the contexts
        console.log(`\nTrees:`);
        console.log(`  Forward sampler hm:   [${[...hmF_sampler.tree].sort().join(' ')}]`);
        console.log(`  Forward evaluator hm: [${[...hmF_eval.tree].sort().join(' ')}]`);
        console.log(`  Rev evaluator hm:     [${[...hmR_eval.tree].sort().join(' ')}]`);

        // Alignments at branches.  Compare e.g. the (B, R) merged branch if it exists.
        console.log(`\nAlignments (at any shared branch like 2,4 or 1,4):`);
        const branches = new Set([...hmF_sampler.tree, ...hmF_eval.tree, ...hmR_eval.tree]);
        for (const bk of branches) {
            const [a, b] = parseBranch(bk);
            const pwF_samp = hmF_sampler.pairwise.get(a, b);
            const pwF_eval = hmF_eval.pairwise.get(a, b);
            const pwR_eval = hmR_eval.pairwise.get(a, b);
            const fmt = (pw: any) => pw ? pw.getPairs().map((p: any) => `${p[0]}-${p[1]}`).join(';') : 'NA';
            console.log(`  ${bk}: fwd_samp=${fmt(pwF_samp)}, fwd_eval=${fmt(pwF_eval)}, rev_eval=${fmt(pwR_eval)}`);
        }

        // ===== KEY TEST: matched-rev identity check =====
        // The kernel computes log_h2 = logAlignNodesProb at h^0_F of FORWARD'S INITIAL ψ_mx.
        // For matched-rev DB, log_h2_F should equal log_h1_R (rev's actual sampler density of forward's ψ_mx
        // at rev's history_prime_R at the deg iter time).
        //
        // What's rev's history_prime at the deg iter?  For our case, rev's deg is rewind iter 0 (FIRST).
        // So rev's history_prime = rev's historyFlat (= just A-R direct branch, P merged out).
        // To call logAlignNodesProb on this, I need the (m,x) branch in it.  Add it manually OR
        // construct it from h_prime (forward's tgt) by peeling rev's std iter only.
        const psi_mx_init = sampledPaths.get(fwdM, fwdX)!;  // forward's INITIAL ψ_mx
        console.log(`\n===== MATCHED-REV IDENTITY CHECK =====`);
        console.log(`  forward's initial ψ_mx = [${psi_mx_init.join(',')}]`);

        const { StatePathToPairAlign } = require('../hmm');
        const { TKF92JointPairHMM: JJH } = require('../tkf');
        const jhmm = new JJH(params, fwdH0.branchLength.get(makeBranchKey(fwdM, fwdX))!);
        const guidepair_h2 = StatePathToPairAlign(jhmm, psi_mx_init);

        // (a) log_h2_F = density at h^0_F (the kernel's current formula):
        const log_h2_F = await logAlignNodesProb(
            fwdM, fwdX, fwdH0, psi_mx_init, guidepair_h2, Infinity, null, params,
        );
        console.log(`  log_h2_F = logAlignNodesProb at fwd h^0    = ${log_h2_F.toFixed(6)}`);
        console.log(`  Reported log_h2 from breakdown            = ${target.breakdown.iterRecords.find((it: any) => it.type === 'deg').log_h2_align.toFixed(6)}`);

        // (b) What rev's sampler would give: density at rev's history_prime + (R, C) of the same path.
        // For our case, rev's history_prime at deg iter = rev's historyFlat.  Add (R, C) so DeleteBranch
        // can find it.  rev's historyFlat is essentially h_prime with peels applied; reconstruct by
        // applying rev's std peel to h_prime.
        // For simplicity: use a separately-peeled version.
        // The simpler check: compute density at REV's h^0_R (the matched-rev call would also evaluate at h^0_R,
        // so log_h2_R = logAlignNodesProb at h^0_R of rev's initial ψ_mx_R = forward's POSTREBUILD ψ_mx_F = phi_mx).
        // But we want log_h1_R (rev's SAMPLER density).
        //
        // Rev's sampler at deg iter sees (hm=rev's history_prime, hx=history_x_for_C).
        // For our case rev's history_prime at deg iter (iter 0 in rev rewind) = rev's historyFlat (no std iter has run yet).
        //
        // To get rev's historyFlat: peel h_prime with rev leaves.  This is what splitsR's `historyFlat` is.
        // historyFlat was returned by AlignSubtreeRecordSplits earlier as the 2nd element.
        // Actually I named it `splitsR` but threw away the historyFlat.  Let me re-peel.
        const orderedLeavesR_copy2 = [...revLeaves];
        const [, historyFlatR] = AlignSubtreeRecordSplits(nodes3, orderedLeavesR_copy2, root3, h_prime, sampledPathsR);
        console.log(`  rev's historyFlat = [${[...historyFlatR.tree].sort().join(' ')}]`);
        // rev's deg iter sees hm=historyFlatR (which lacks the (R,C) branch).  To use logAlignNodesProb,
        // we need a state WITH (R,C).  Use AddBranch to attach C.
        // ACTUALLY for the matched-rev identity, we want the density that REV's SAMPLER (AlignNodes) computes.
        // AlignNodes doesn't call DeleteBranch; it takes hm and hx separately.
        // logAlignNodesProb takes the full history (WITH (m,x)) and DeleteBranch's inside.
        // For apples-to-apples: construct h' = historyFlatR + (m,x) branch (using the original (R,C) alignment).
        const { AddBranch } = require('../history');
        // history_x for C: just C as a singleton history.  Use the one from forward's deg split.
        const { DeleteBranch: DB } = require('../history');
        const [_a, history_x_C, _b, a_RC_orig] = DB(fwdM, fwdX, fwdH0);  // get the (R,C) alignment from h^0_F
        const lmx_RC = fwdH0.branchLength.get(makeBranchKey(fwdM, fwdX));
        // BUT for rev, we'd want (R,C) alignment from h_prime (= rev's source) NOT forward source.
        // Just use h_prime's (R,C) alignment directly.
        const a_RC_hprime = h_prime.pairwise.get(fwdM, fwdX)!;
        // Add (R, C) branch with rev's alignment to historyFlatR.
        const historyFlatR_with_RC = AddBranch(fwdM, fwdX, historyFlatR, history_x_C, lmx_RC, a_RC_hprime);
        console.log(`  historyFlatR with (R,C) tree=[${[...historyFlatR_with_RC.tree].sort().join(' ')}]`);

        const log_h1_R_eq = await logAlignNodesProb(
            fwdM, fwdX, historyFlatR_with_RC, psi_mx_init, guidepair_h2, Infinity, null, params,
        );
        console.log(`  log_h1_R (density at rev's historyFlat+RC) = ${log_h1_R_eq.toFixed(6)}`);
        console.log(`  Δ (log_h2_F − log_h1_R)                    = ${(log_h2_F - log_h1_R_eq).toFixed(6)} nats`);
        console.log(`  ↑ THIS is the matched-rev identity violation magnitude per iter.`);

        // ===== CANDIDATE FIX: use forward's historyFlat + (m,x) instead of h^0_F =====
        // Forward's historyFlat at deg iter = the FULLY-PEELED state.  For our [1,3] case,
        // historyFlat = [0,4] (2-branch).  Adding (R, C) gives [0,4 3,4], SAME topology as
        // rev's historyFlat + (R,C) which we used above.
        // The alignment for (R, C) in this constructed state doesn't matter (DeleteBranch removes it).
        const historyFlatF_with_RC = AddBranch(fwdM, fwdX, historyFlat, history_x_C, lmx_RC, a_RC_orig);
        const log_h2_F_proposed_fix = await logAlignNodesProb(
            fwdM, fwdX, historyFlatF_with_RC, psi_mx_init, guidepair_h2, Infinity, null, params,
        );
        console.log(`\n  CANDIDATE FIX: log_h2_F using historyFlat+RC instead of h^0 = ${log_h2_F_proposed_fix.toFixed(6)}`);
        console.log(`  Δ to log_h1_R: ${(log_h2_F_proposed_fix - log_h1_R_eq).toFixed(6)} nats`);
        console.log(`  ↑ If ≈ 0, the fix works.`);
    });
});
