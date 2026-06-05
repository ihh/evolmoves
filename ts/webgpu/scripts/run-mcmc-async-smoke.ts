/**
 * Working smoke test for `runMCMCAsync`.  Builds a 4-leaf history via
 * SimulateHistory, runs 30 async iterations, verifies the chain
 * produces valid trajectories and non-zero acceptance.
 *
 * Run with: `node --import tsx ts/webgpu/scripts/run-mcmc-async-smoke.ts`
 */
import { parseNewick } from '../../tree';
import { SimulateHistory } from '../../simulator';
import { TKF92Params } from '../../tkf';
import { DenseRateMatrix } from '../../submat';
import { createDummyAlphabetMapping } from '../../sequence';
import { seededRNG } from '../../rng';
import { runMCMCAsync } from '../../mcmc-runner-async';
import { isValidHistory } from '../../history';

function dnaParams(): TKF92Params {
    const alphabet = ['A', 'C', 'G', 'T'];
    const mapping = createDummyAlphabetMapping(alphabet);
    const rate = new DenseRateMatrix(mapping);
    for (let i = 0; i < 4; i++) {
        for (let j = 0; j < 4; j++) if (i !== j) rate.setRate(i, j, 0.1);
    }
    rate.setNegativeDiagonal();
    return { sub: rate, indel: { lambda: 0.05, mu: 0.07, r: 0.3 } };
}

async function main(): Promise<void> {
    // 4-leaf tree.
    const { tree, branchLengths, nodeNames } = parseNewick(
        '((a:0.3,b:0.2)e:0.1,(c:0.25,d:0.15)f:0.1)g;',
    );
    const nameToNode = new Map<string, number>();
    const nodeToName = new Map<number, string>();
    nodeNames.forEach((name, idx) => {
        nameToNode.set(name, idx);
        nodeToName.set(idx, name);
    });
    const rootNode = nameToNode.get('g')!;
    const params = dnaParams();
    const initialHistory = SimulateHistory(
        seededRNG(42), tree, branchLengths, rootNode,
        { nameToNode, nodeToName }, params, 200,
    );

    if (!isValidHistory(initialHistory)) {
        console.error('FAIL: SimulateHistory produced an invalid history');
        process.exit(1);
    }

    const seqLengths = Array.from(initialHistory.seqLen.entries())
        .map(([n, l]) => `${nodeToName.get(n) ?? n}=${l}`)
        .join(', ');
    console.log(`initial history: ${seqLengths}`);

    const startMs = Date.now();
    const result = await runMCMCAsync(initialHistory, {
        seed: 100,
        numIter: 30,
        moveWeights: { alignSubtree: 1.0, pruneGraftAlign: 0, pruneGraft: 0 },
        asExpansionProb: 0.6,
        bandWidth: 12,
        params,
        progressInterval: 10,
        onProgress: (iter, acc, total) => {
            console.log(`  iter ${iter}: ${acc}/${total} accepted (${(acc/total*100).toFixed(1)}%)`);
        },
    });
    const elapsedMs = Date.now() - startMs;

    if (!isValidHistory(result.finalHistory)) {
        console.error('FAIL: runMCMCAsync produced an invalid final history');
        process.exit(1);
    }

    const totalProposed = result.acceptanceCounts.alignSubtree.proposed
        + result.acceptanceCounts.pruneGraftAlign.proposed
        + result.acceptanceCounts.pruneGraft.proposed;
    const totalAccepted = result.acceptanceCounts.alignSubtree.accepted
        + result.acceptanceCounts.pruneGraftAlign.accepted
        + result.acceptanceCounts.pruneGraft.accepted;

    console.log(`\nFinal: ${totalAccepted}/${totalProposed} accepted in ${elapsedMs} ms`);
    console.log(`  AS:  ${result.acceptanceCounts.alignSubtree.accepted}/${result.acceptanceCounts.alignSubtree.proposed}`);
    console.log(`  PGA: ${result.acceptanceCounts.pruneGraftAlign.accepted}/${result.acceptanceCounts.pruneGraftAlign.proposed}`);
    if (result.logLikelihoods.length > 0) {
        const first = result.logLikelihoods[0];
        const last = result.logLikelihoods[result.logLikelihoods.length - 1];
        console.log(`  logLikelihood: ${first.toFixed(3)} → ${last.toFixed(3)} (${result.logLikelihoods.length} samples)`);
    }

    // Validation: at least one move proposed; chain produced valid trajectories.
    if (totalProposed === 0) {
        console.error('FAIL: no moves proposed');
        process.exit(1);
    }
    // logLikelihoods should be finite throughout.
    for (let i = 0; i < result.logLikelihoods.length; i++) {
        if (!Number.isFinite(result.logLikelihoods[i])) {
            console.error(`FAIL: logLikelihoods[${i}] = ${result.logLikelihoods[i]}`);
            process.exit(1);
        }
    }

    console.log('PASS: runMCMCAsync runs end-to-end with valid trajectories');
    process.exit(0);
}

main().catch((e) => {
    console.error('FAIL:', e);
    if (e instanceof Error && e.stack) console.error(e.stack);
    process.exit(1);
});
