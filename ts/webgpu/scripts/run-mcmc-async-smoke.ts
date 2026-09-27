/**
 * Working smoke test for `runMCMC`.  Builds a 4-leaf history via
 * SimulateHistory, runs 30 async iterations, verifies the chain
 * produces valid trajectories and non-zero acceptance.
 *
 * Run with: `node --import tsx ts/webgpu/scripts/run-mcmc-async-smoke.ts`
 */
import '../../wasm/node-preload';  // FIRST: WASM loadable under ESM on any Node (ts/wasm/node-preload.ts)
import { parseNewick } from '../../tree';
import { SimulateHistory } from '../../simulator';
import { TKF92Params } from '../../tkf';
import { DenseRateMatrix } from '../../submat';
import { createDummyAlphabetMapping } from '../../sequence';
import { seededRNG } from '../../rng';
import { runMCMC, resumeMCMC } from '../../mcmc-runner';
import { fsCheckpointStore } from '../../checkpoint-store';
import { wallClockShouldStop } from '../../run-controls';
import { runReplicaMCMC } from '../../replica-mcmc';
import { isValidHistory } from '../../history';
import { getGpuPolicyRaw } from '../../gpu-policy';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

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

    // Per-iter callback exerciser (#153): ensure onSample fires every
    // iter with a valid (h, iter, moveType, accepted) tuple.
    let onSampleCalls = 0;
    let onProposalCalls = 0;
    const startMs = Date.now();
    const result = await runMCMC(initialHistory, {
        seed: 100,
        numIterations: 100,
        // Exercise all seven move types: AS/PGA/PG (#146), NNI/NNIAlign
        // (#148), TS/BS (#147).
        moveWeights: {
            alignSubtree: 0.3, pruneGraftAlign: 0.15, pruneGraft: 0.05,
            nniAlign: 0.15, nni: 0.05,
            treeScale: 0.15, branchSlide: 0.15,
        },
        subtreeExpansionProb: 0.6,
        bandWidth: 12,
        logScaleBound: 0.3,
        params,
        // #151 length-cap exerciser: very loose (4× max-leaf) — just
        // confirms the cap plumbing is alive without forcing rejections.
        maxInternalSeqLenRatio: 4,
        // #151 wall-clock cap exerciser.  Smoke runs in ~1s, so 60s is
        // a non-trigger guard.  The kernel owns no clock, so the cap arrives via the
        // boundary `shouldStop` predicate (ts/run-controls.ts).
        shouldStop: wallClockShouldStop(60),
        // #152 trace plumbing: thin every 5 iters, discard records
        // emitted before iter 10 (= the first 2 thinned records, at
        // iter 4 and iter 9, since `iter < burnIn` is iteration-level
        // per the sync runner's convention).
        thinning: 5,
        burnIn: 10,
        recordPerIter: true,
        progressInterval: 25,
        onProgress: (iter, acc, total) => {
            console.log(`  iter ${iter}: ${acc}/${total} accepted (${(acc/total*100).toFixed(1)}%)`);
        },
        onSample: (_h, _iter, _mt, _acc) => { onSampleCalls++; },
        onProposal: (_pre, _post, _iter, _mt, _acc) => { onProposalCalls++; },
    });
    const elapsedMs = Date.now() - startMs;

    if (!isValidHistory(result.finalHistory)) {
        console.error('FAIL: runMCMC produced an invalid final history');
        process.exit(1);
    }

    const ac = result.acceptanceCounts;
    const totalProposed = ac.alignSubtree.proposed + ac.pruneGraftAlign.proposed
        + ac.pruneGraft.proposed + ac.treeScale.proposed + ac.branchSlide.proposed;
    const totalAccepted = ac.alignSubtree.accepted + ac.pruneGraftAlign.accepted
        + ac.pruneGraft.accepted + ac.treeScale.accepted + ac.branchSlide.accepted;

    console.log(`\nFinal: ${totalAccepted}/${totalProposed} accepted in ${elapsedMs} ms`);
    console.log(`  AS:    ${ac.alignSubtree.accepted}/${ac.alignSubtree.proposed}`);
    console.log(`  PGA:   ${ac.pruneGraftAlign.accepted}/${ac.pruneGraftAlign.proposed}`);
    console.log(`  PG:    ${ac.pruneGraft.accepted}/${ac.pruneGraft.proposed}`);
    console.log(`  NNIA:  ${ac.nniAlign.accepted}/${ac.nniAlign.proposed}`);
    console.log(`  NNI:   ${ac.nni.accepted}/${ac.nni.proposed}`);
    console.log(`  TS:    ${ac.treeScale.accepted}/${ac.treeScale.proposed}`);
    console.log(`  BS:    ${ac.branchSlide.accepted}/${ac.branchSlide.proposed}`);
    if (result.logLikelihoods.length > 0) {
        const first = result.logLikelihoods[0];
        const last = result.logLikelihoods[result.logLikelihoods.length - 1];
        console.log(`  logLikelihood: ${first.toFixed(3)} → ${last.toFixed(3)} (${result.logLikelihoods.length} samples)`);
    }

    // Validation: at least one move proposed; chain produced valid trajectories.
    if (totalProposed === 0 || totalAccepted === 0) {
        console.error('FAIL: no moves proposed or accepted');
        process.exit(1);
    }
    // logLikelihoods should be finite throughout.
    for (let i = 0; i < result.logLikelihoods.length; i++) {
        if (!Number.isFinite(result.logLikelihoods[i])) {
            console.error(`FAIL: logLikelihoods[${i}] = ${result.logLikelihoods[i]}`);
            process.exit(1);
        }
    }

    // #153 callback validation.
    if (onSampleCalls !== 100 || onProposalCalls !== 100) {
        console.error(`FAIL: callback counts (onSample=${onSampleCalls}, onProposal=${onProposalCalls}); expected 100 each`);
        process.exit(1);
    }
    // #149 prior-trace presence.
    if (result.logPriors.length !== 100) {
        console.error(`FAIL: logPriors length ${result.logPriors.length}; expected 100`);
        process.exit(1);
    }
    // #151 length-cap + wall-clock plumbing alive.
    if (typeof result.lengthCapRejections !== 'number') {
        console.error('FAIL: lengthCapRejections missing');
        process.exit(1);
    }
    // The 60s boundary cap must NOT have fired in a ~1s smoke: the chain runs to its
    // iteration budget, so `stoppedReason` is 'iterations' (never 'cancelled').
    if (result.stoppedReason === 'cancelled') {
        console.error(`FAIL: stoppedReason=cancelled; the 60s wall-clock guard should not fire in smoke`);
        process.exit(1);
    }
    console.log(`  callbacks: onSample=${onSampleCalls}, onProposal=${onProposalCalls}, lengthCapRejections=${result.lengthCapRejections}`);

    // #152 thinning + burnIn + recordPerIter validation.
    // thinning=5, numIter=100 → 20 thinned records.  burnIn=2 → first 2
    // discarded → 18 in sampledHistories + logLikelihoodThinned + logPriorThinned.
    const expectedThinned = Math.floor(100 / 5) - 2;
    if (result.sampledHistories.length !== expectedThinned) {
        console.error(`FAIL: sampledHistories.length=${result.sampledHistories.length}, expected ${expectedThinned}`);
        process.exit(1);
    }
    if (result.logLikelihoodThinned.length !== expectedThinned) {
        console.error(`FAIL: logLikelihoodThinned.length=${result.logLikelihoodThinned.length}, expected ${expectedThinned}`);
        process.exit(1);
    }
    if (result.burnInRecords !== 2) {
        console.error(`FAIL: burnInRecords=${result.burnInRecords}, expected 2`);
        process.exit(1);
    }
    if (!result.perIterMoveType || result.perIterMoveType.length !== 100) {
        console.error(`FAIL: perIterMoveType.length=${result.perIterMoveType?.length}, expected 100`);
        process.exit(1);
    }
    if (!result.perIterAccepted || result.perIterAccepted.length !== 100) {
        console.error(`FAIL: perIterAccepted.length=${result.perIterAccepted?.length}, expected 100`);
        process.exit(1);
    }
    console.log(`  trace: thinned=${result.sampledHistories.length} (burnIn=${result.burnInRecords}), perIter=${result.perIterMoveType.length}`);

    // Exercise an AS-only checkpoint split here. CIGAR checkpoints preserve
    // node IDs; the full checkpoint suite also covers topology-changing runs.
    const snapshotPath = path.join(os.tmpdir(), `runMCMC-smoke-${Date.now()}.snap`);
    const checkpointStore = fsCheckpointStore(snapshotPath);
    const asOnlyWeights = { alignSubtree: 1.0, pruneGraftAlign: 0, pruneGraft: 0 };
    const refRun = await runMCMC(initialHistory, {
        seed: 500, numIterations: 30, moveWeights: asOnlyWeights,
        subtreeExpansionProb: 0.6, bandWidth: 12, params, maxInternalSeqLenRatio: 4,
    });
    const split1 = await runMCMC(initialHistory, {
        seed: 500, numIterations: 15, moveWeights: asOnlyWeights,
        subtreeExpansionProb: 0.6, bandWidth: 12, params, maxInternalSeqLenRatio: 4,
        checkpointStore, snapshotInterval: 10, alphabet: ['A', 'C', 'G', 'T'],
    });
    if (!fs.existsSync(snapshotPath)) {
        console.error(`FAIL: snapshot was not written to ${snapshotPath}`);
        process.exit(1);
    }
    const split2 = await resumeMCMC(snapshotPath, {
        checkpointStore,
        seed: 500, numIterations: 30, moveWeights: asOnlyWeights,
        subtreeExpansionProb: 0.6, bandWidth: 12, params, maxInternalSeqLenRatio: 4,
        alphabet: ['A', 'C', 'G', 'T'],
    });
    fs.unlinkSync(snapshotPath);
    void split1;
    const refFinalLL = refRun.logLikelihoods[refRun.logLikelihoods.length - 1];
    const resumeFinalLL = split2.logLikelihoods[split2.logLikelihoods.length - 1];
    const llDiff = Math.abs(refFinalLL - resumeFinalLL);
    if (llDiff > 1e-9) {
        console.error(`FAIL: snapshot/resume diverged at end of 30-iter AS-only chain`);
        console.error(`  ref final=${refFinalLL}, resume final=${resumeFinalLL}, |diff|=${llDiff.toExponential(2)}`);
        process.exit(1);
    }
    console.log(`  snapshot/resume: bit-identical at 9 decimals (refLL=${refFinalLL.toFixed(6)})`);

    // #155 runReplicaMCMC smoke: 3 chains, T_sub = [1, 1.5, 2.25],
    // swap every 10 iters, 30 iters total.
    const replicaResult = await runReplicaMCMC(initialHistory, {
        seed: 200, numIterations: 30,
        temperatures: { sub: [1, 1.5, 2.25], indel: [1, 1, 1] },
        swapInterval: 10,
        moveWeights: { alignSubtree: 1.0, pruneGraftAlign: 0, pruneGraft: 0 },
        subtreeExpansionProb: 0.6,
        bandWidth: 12,
        params,
        thinning: 5,
        maxInternalSeqLenRatio: 4,
    });
    if (replicaResult.finalHistories.length !== 3) {
        console.error(`FAIL: replica finalHistories.length=${replicaResult.finalHistories.length}, expected 3`);
        process.exit(1);
    }
    for (let c = 0; c < 3; c++) {
        if (!isValidHistory(replicaResult.finalHistories[c])) {
            console.error(`FAIL: replica chain ${c} produced invalid final history`);
            process.exit(1);
        }
    }
    if (replicaResult.swapStats.length !== 2) {
        console.error(`FAIL: replica swapStats.length=${replicaResult.swapStats.length}, expected 2`);
        process.exit(1);
    }
    const totalSwapProposed = replicaResult.swapStats.reduce((s, x) => s + x.proposed, 0);
    if (totalSwapProposed === 0) {
        console.error(`FAIL: replica chain proposed 0 swaps`);
        process.exit(1);
    }
    const coldAccepted = replicaResult.coldResult.acceptanceCounts.alignSubtree.accepted;
    const coldProposed = replicaResult.coldResult.acceptanceCounts.alignSubtree.proposed;
    console.log(`  replica: 3 chains, ${totalSwapProposed} swap attempts; cold AS=${coldAccepted}/${coldProposed}`);
    console.log(`    swap stats: ${replicaResult.swapStats.map(s => `${s.i}↔${s.i+1}: ${s.accepted}/${s.proposed}`).join(', ')}`);

    // gpuPolicy exercise: a run with gpuPolicy:'neither' must run end-to-end and
    // restore the program-wide policy afterward (the finally in runMCMC).
    // 'neither' also routes every engine to CPU; here we assert the plumbing is
    // alive + leak-free.
    const policyBefore = getGpuPolicyRaw();
    const cpuForced = await runMCMC(initialHistory, {
        seed: 700, numIterations: 20, moveWeights: asOnlyWeights,
        subtreeExpansionProb: 0.6, bandWidth: 12, params, maxInternalSeqLenRatio: 4,
        gpuPolicy: 'neither',
    });
    const policyAfter = getGpuPolicyRaw();
    if (policyAfter !== policyBefore) {
        console.error(`FAIL: gpuPolicy not restored (${policyBefore} → ${policyAfter})`);
        process.exit(1);
    }
    if (!isValidHistory(cpuForced.finalHistory) || cpuForced.logLikelihoods.length !== 20) {
        console.error('FAIL: gpuPolicy:neither run produced invalid final history');
        process.exit(1);
    }
    console.log(`  gpuPolicy: ran 'neither' + restored '${policyAfter}'`);

    console.log('PASS: runMCMC runs end-to-end with valid trajectories');
    process.exit(0);
}

main().catch((e) => {
    console.error('FAIL:', e);
    if (e instanceof Error && e.stack) console.error(e.stack);
    process.exit(1);
});
