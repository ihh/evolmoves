/**
 * Worker entry for `recovery.ts` chain parallelization.  One invocation
 * = one MCMC chain (or one replica-MC³ stack of chains, if temperatures
 * are set on the config).
 *
 * Reads its job spec as a single JSON argument: { config, replicateIdx,
 * chainIdx, outputPath }.  Regenerates truth deterministically from
 * `config.seedBase + 100 * replicateIdx` (matches the in-process parent
 * logic in recovery.ts so no truth-data IPC is needed).  Writes
 * aggregated per-chain metrics to `outputPath` as JSON; the parent
 * runs cross-chain post-processing (R̂, pooled pTopo, etc.) on those.
 */
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { watchParent } from '../parent-watchdog';
import { seededRNG } from '../../rng';
import { sampleUniformSimplex } from '../../mathutil';
import { BranchLengthMap, BranchKey } from '../../tree';
import { History, BuildMSA } from '../../history';
import { MSAColumn } from '../../msa';
import { AsyncMCMCConfig, runMCMCAsync, resumeMCMCAsync } from '../../mcmc-runner-async';
import { ReplicaMCMCAsyncConfig, runReplicaMCMCAsync, resumeReplicaMCMCAsync } from '../../replica-mcmc-async';
import { SimulateHistory } from '../../simulator';
import { robinsonFouldsDistance, effectiveSampleSize } from '../../diagnostics';
import { makeTKFLogLikelihood } from '../../mcmc';
import {
    RecoveryConfig, buildDnaTkfParams, buildProteinTkfParams, randomBifurcatingTree, displaceHistory,
} from './recovery';

watchParent();

const DNA_ALPHABET = ['A', 'C', 'G', 'T'];
const PROTEIN_ALPHABET = 'arndcqeghilkmfpstwyv'.split('');

interface JobSpec {
    config: RecoveryConfig;
    replicateIdx: number;
    chainIdx: number;
    outputPath: string;
}

function leafBitvecKey(col: MSAColumn, leafSet: Set<number>): string {
    const bits: string[] = [];
    for (const leaf of [...leafSet].sort((a, b) => a - b)) {
        bits.push(col.has(leaf) ? '1' : '0');
    }
    return bits.join('');
}

async function main(): Promise<void> {
    const job: JobSpec = JSON.parse(process.argv[2]);
    const { config, replicateIdx: r, chainIdx: c, outputPath } = job;

    const params = config.alphabet === 'protein'
        ? buildProteinTkfParams(config.lambda, config.mu, config.r)
        : buildDnaTkfParams(config.lambda, config.mu, config.r);
    const ALPHABET = config.alphabet === 'protein' ? PROTEIN_ALPHABET : DNA_ALPHABET;
    const logL = makeTKFLogLikelihood(params);

    // Regenerate truth deterministically (same code as parent).
    const truthSeed = config.seedBase + 100 * r;
    const truthRng = seededRNG(truthSeed);
    const { tree, nodeName, rootNode } = randomBifurcatingTree(truthRng, config.nLeaves);
    const branchKeys = Array.from(tree);
    const blDraw = sampleUniformSimplex(truthRng, branchKeys.length, config.treeHeight);
    const branchLength: BranchLengthMap = new Map();
    for (let i = 0; i < branchKeys.length; i++) branchLength.set(branchKeys[i], blDraw[i]);
    const truthHistory = SimulateHistory(
        truthRng, tree, branchLength, rootNode, nodeName, params,
    );

    const leafSet = new Set<number>();
    for (let i = 0; i < config.nLeaves; i++) leafSet.add(i);
    const truthBranches = [...tree];

    const numChains = config.numChains ?? 1;
    const initPerturbMoves = config.initPerturbationMoves ?? 0;
    const numDisplacedChains = config.numDisplacedChains ?? (initPerturbMoves > 0 ? numChains : 0);
    const isDisplacedChain = c >= numChains - numDisplacedChains;
    let chainInit = truthHistory;
    if (isDisplacedChain && initPerturbMoves > 0) {
        const perturbRng = seededRNG(config.seedBase + 100 * r + 50 + c);
        chainInit = displaceHistory(
            perturbRng, truthHistory, initPerturbMoves, params, config.bandWidth,
        );
    }

    const mcmcSeed = config.seedBase + 100 * r + 1 + c;
    const progressLabel = `r=${r} c=${c}${isDisplacedChain ? ' D' : ' T'}`;
    const progressInterval = Math.max(1, Math.floor(config.numIterations / 20));
    // Per-chain checkpoint: periodic snapshot + on-error snapshot under
    // /tmp/recovery-ckpt-{config.name}/.  If a worker is killed mid-chain,
    // `resumeMCMC` against the snapshot resumes from the most recent
    // checkpoint instead of restarting.  On exception, the error snapshot
    // captures the failing iteration's state for post-mortem inspection.
    const ckptDir = path.join(os.tmpdir(), `recovery-ckpt-${config.name}`);
    fs.mkdirSync(ckptDir, { recursive: true });
    const snapshotPath = path.join(ckptDir, `r${r}-c${c}.ckpt.json`);
    const errorSnapshotPath = path.join(ckptDir, `r${r}-c${c}.err.json`);
    const snapshotInterval = Math.max(1, Math.floor(config.numIterations / 10));
    const hasCheckpoint = fs.existsSync(snapshotPath);
    process.stderr.write(`[${progressLabel}] ${hasCheckpoint ? 'resuming from' : 'starting'} (iter=0/${config.numIterations}, ckpt=${snapshotPath})\n`);
    const chainT0 = Date.now();
    let samples: History[];
    // Detect replica mode: either legacy number[] of length > 1, or the
    // separable { sub, indel } form (assumed to be non-trivial when set).
    const tempsField = config.temperatures;
    const useReplica = !!tempsField && (
        Array.isArray(tempsField) ? tempsField.length > 1 : tempsField.sub.length > 1
    );
    if (useReplica) {
        if (config.swapInterval === undefined || config.swapInterval <= 0) {
            throw new Error('temperatures requires swapInterval > 0');
        }
        const replicaConfig: ReplicaMCMCAsyncConfig = {
            seed: mcmcSeed,
            numIter: config.numIterations,
            params,
            moveWeights: config.moveWeights,
            asExpansionProb: config.subtreeExpansionProb,
            bandWidth: config.bandWidth,
            thinning: config.thinning,
            logScaleBound: config.logScaleBound,
            burnIn: config.burnIn,
            temperatures: tempsField!,
            swapInterval: config.swapInterval,
            snapshotPath,
            snapshotInterval,
            alphabet: ALPHABET,
            maxInternalSeqLenRatio: config.maxInternalSeqLenRatio,
            maxBranchLength: config.maxBranchLength,
            forwardMemoryBudget: config.forwardMemoryBudget,
            gpuPolicy: config.gpuPolicy,
            maxWallClockSeconds: 7200,
        };
        const result = hasCheckpoint
            ? await resumeReplicaMCMCAsync(snapshotPath, replicaConfig)
            : await runReplicaMCMCAsync(chainInit, replicaConfig);
        samples = result.coldResult.sampledHistories;
    } else {
        const mcmcConfig: AsyncMCMCConfig = {
            seed: mcmcSeed,
            numIter: config.numIterations,
            params,
            moveWeights: config.moveWeights,
            asExpansionProb: config.subtreeExpansionProb,
            bandWidth: config.bandWidth,
            thinning: config.thinning,
            logScaleBound: config.logScaleBound,
            burnIn: config.burnIn,
            progressInterval,
            onProgress: (iter, accepted, total) => {
                process.stderr.write(
                    `[${progressLabel}] iter=${iter}/${config.numIterations}` +
                    ` accept=${total > 0 ? (accepted / total).toFixed(3) : '0'}\n`);
            },
            snapshotPath,
            snapshotInterval,
            errorSnapshotPath,
            alphabet: ALPHABET,
            maxInternalSeqLenRatio: config.maxInternalSeqLenRatio,
            maxBranchLength: config.maxBranchLength,
            forwardMemoryBudget: config.forwardMemoryBudget,
            gpuPolicy: config.gpuPolicy,
            maxWallClockSeconds: 7200,
        };
        const result = hasCheckpoint
            ? await resumeMCMCAsync(snapshotPath, mcmcConfig)
            : await runMCMCAsync(chainInit, mcmcConfig);
        samples = result.sampledHistories;
    }
    const chainSec = ((Date.now() - chainT0) / 1000).toFixed(1);
    process.stderr.write(`[${progressLabel}] done (${chainSec}s)\n`);

    // Per-chain aggregated metrics.
    const llTrace = samples.map(h => logL(h));
    const topoIndicator = samples.map(h => robinsonFouldsDistance(
        tree, rootNode, nodeName.nodeToName,
        h.tree, rootNode, h.nodeName.nodeToName,
    ) === 0 ? 1 : 0);
    const ess = effectiveSampleSize(llTrace);

    // Per-branch length samples *at truth topology only* (matches parent's
    // existing filtering convention).
    const branchSamplesAtTruthTopology: Record<BranchKey, number[]> = {};
    for (const bk of truthBranches) branchSamplesAtTruthTopology[bk] = [];
    for (let i = 0; i < samples.length; i++) {
        if (topoIndicator[i] !== 1) continue;
        for (const bk of truthBranches) {
            const ell = samples[i].branchLength.get(bk);
            if (ell !== undefined) branchSamplesAtTruthTopology[bk].push(ell);
        }
    }

    // Set of leaf-bitvec keys observed across this chain's MSA columns.
    const columnKeySet = new Set<string>();
    for (const h of samples) {
        const msa = BuildMSA(h);
        for (const col of msa) columnKeySet.add(leafBitvecKey(col, leafSet));
    }
    const columnKeys = [...columnKeySet];

    const output = {
        replicateIdx: r,
        chainIdx: c,
        isDisplacedChain,
        nSamples: samples.length,
        llTrace,
        topoIndicator,
        ess,
        branchSamplesAtTruthTopology,
        columnKeys,
    };
    fs.writeFileSync(outputPath, JSON.stringify(output));
}

main().catch(err => {
    process.stderr.write(`worker error: ${err?.stack ?? err}\n`);
    process.exit(1);
});
