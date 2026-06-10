/**
 * From long-internal h0, run AlignSubtree-only chain.  Track:
 *   - All distinct seqLen signatures visited (and visit counts)
 *   - First-time-visit iteration for each new signature
 *   - For each AlignSubtree move that CHANGES the seqLen sig, log
 *     (iter, nodesToRealign, src→dst, accepted)
 *
 * Question from user: "If the subtree involves all branches that touch
 * an internal sequence, AlignSubtree should have an opportunity to
 * change it.  Why can't it?"
 *
 * Outcomes to distinguish:
 *   - AS NEVER proposes short-P-R configurations (subtree-sampling
 *     issue, or proposal density = 0)
 *   - AS proposes but rejects them (acceptance-rate issue)
 *   - AS proposes and accepts them rarely (slow mixing, given enough
 *     iter would converge)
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
    for (let i = 0; i < k; i++) for (let j = 0; j < k; j++) {
        if (i !== j) Q.setRate(i, j, 1 / k);
    }
    Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda, mu, r } };
}

function seqLensSig(h: History): string {
    const entries = Array.from(h.seqLen.entries()).sort((a, b) => a[0] - b[0]);
    return entries.map(([n, l]) => `${n}:${l}`).join(',');
}

async function main() {
    const NUM_ITER = parseInt(process.env.STAT_NUM_ITER ?? '100000', 10);
    const SEED = parseInt(process.env.STAT_SEED ?? '20260524', 10);
    const FIXTURE = 'marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_0101v01v01.json';
    const cTarget = JSON.parse(fs.readFileSync(path.join(FIXTURE_ROOT, FIXTURE), 'utf8'));
    const alphabet: Alphabet = ['0', '1'];
    const params = dnaParams(cTarget.params['insRate'], cTarget.params['delRate'], cTarget.params['r'], alphabet);

    const L = Math.max(cTarget.seq_A.length, cTarget.seq_B.length, cTarget.seq_C.length);
    const newick = `((A:${cTarget.params['t[A]']},B:${cTarget.params['t[B]']})P:${cTarget.params['t[P]']},C:${cTarget.params['t[C]']})R;`;
    const h0 = parseTreeAndMSA(newick, new Map([
        ['A', cTarget.seq_A + '-'.repeat(L - cTarget.seq_A.length)],
        ['B', cTarget.seq_B + '-'.repeat(L - cTarget.seq_B.length)],
        ['C', cTarget.seq_C + '-'.repeat(L - cTarget.seq_C.length)],
        ['P', '*'.repeat(L)], ['R', '*'.repeat(L)],
    ]), alphabet).history;
    const initSig = seqLensSig(h0);
    process.stderr.write(`Init seqLens: ${initSig}\n`);

    const sigCounts = new Map<string, number>();
    const sigFirstVisit = new Map<string, number>();
    const sigChangeStats = new Map<string, { nProposed: number; nAccepted: number }>();
    let lastSig = initSig;
    let totalProposed = 0;
    let totalAccepted = 0;

    const onProposal = (h_pre: History, h_proposed: History, iter: number, moveType: MoveType, accepted: boolean) => {
        if (moveType !== 'alignSubtree') return;
        const preSig = seqLensSig(h_pre);
        const proposedSig = seqLensSig(h_proposed);
        totalProposed++;
        if (accepted) totalAccepted++;
        if (preSig !== proposedSig) {
            const key = `${preSig} → ${proposedSig}`;
            let s = sigChangeStats.get(key);
            if (!s) { s = { nProposed: 0, nAccepted: 0 }; sigChangeStats.set(key, s); }
            s.nProposed++;
            if (accepted) s.nAccepted++;
        }
    };

    const onSample = (h: History, iter: number, _moveType: MoveType, _accepted: boolean) => {
        const sig = seqLensSig(h);
        sigCounts.set(sig, (sigCounts.get(sig) ?? 0) + 1);
        if (!sigFirstVisit.has(sig)) sigFirstVisit.set(sig, iter);
        lastSig = sig;
    };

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
        onSample,
        skipSampledHistoriesStorage: true,
    });

    process.stderr.write(`\nTotal AS proposals: ${totalProposed}, accepted: ${totalAccepted} (rate=${(totalAccepted/totalProposed).toFixed(3)})\n`);

    process.stderr.write(`\nAll visited seqLen sigs (sorted by visit count):\n`);
    const sortedSigs = [...sigCounts.entries()].sort((a, b) => b[1] - a[1]);
    for (const [sig, count] of sortedSigs) {
        const firstIter = sigFirstVisit.get(sig);
        process.stderr.write(`  ${sig}  visits=${count}  first-iter=${firstIter}\n`);
    }

    process.stderr.write(`\nSeqLen-changing AS moves (sig→sig'):\n`);
    process.stderr.write(`  src                            dst                            #prop  #acc  rate\n`);
    const sortedChanges = [...sigChangeStats.entries()].sort((a, b) => b[1].nProposed - a[1].nProposed);
    for (const [transition, st] of sortedChanges.slice(0, 30)) {
        const [src, dst] = transition.split(' → ');
        const rate = st.nProposed > 0 ? st.nAccepted / st.nProposed : 0;
        process.stderr.write(`  ${src.padEnd(30)} ${dst.padEnd(30)} ${String(st.nProposed).padStart(5)}  ${String(st.nAccepted).padStart(4)}  ${rate.toFixed(3)}\n`);
    }

    // Check: did the chain ever PROPOSE the compact-internal sig (2:2,4:2)?
    let compactProposed = 0, compactAccepted = 0;
    for (const [tr, st] of sigChangeStats.entries()) {
        const [, dst] = tr.split(' → ');
        // Compact: P=2, R=2 → 2:2 and 4:2 in the comma-separated form
        if (dst.includes('2:2') && dst.includes('4:2')) {
            compactProposed += st.nProposed;
            compactAccepted += st.nAccepted;
        }
    }
    process.stderr.write(`\nProposals TO compact P=2,R=2 sig: ${compactProposed} proposed, ${compactAccepted} accepted\n`);
}

main();
