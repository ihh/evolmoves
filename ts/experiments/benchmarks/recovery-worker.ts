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
import { BranchLengthMap, BranchKey, parseBranch } from '../../tree';
import { History, BuildMSA } from '../../history';
import { MSAColumn } from '../../msa';
import { MCMCConfig, runMCMC, resumeMCMC } from '../../mcmc-runner';
import { summarizeTierUsage } from '../../tier-usage';
import { ReplicaMCMCAsyncConfig, runReplicaMCMC, resumeReplicaMCMC } from '../../replica-mcmc';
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
        chainInit = await displaceHistory(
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
    let swapStatsOut: { pair: number; T_sub_lo: number; T_sub_hi: number; accepted: number; proposed: number; rate: number }[] = [];
    let perRungOut: { rung: number; T_sub: number; T_indel: number; meanMaxBranch: number; maxMaxBranch: number; meanInternalSeqLen: number; maxInternalSeqLen: number }[] = [];
    if (useReplica) {
        if (config.swapInterval === undefined || config.swapInterval <= 0) {
            throw new Error('temperatures requires swapInterval > 0');
        }
        if (!Number.isFinite(config.maxBranchLength ?? Infinity)) {
            // Already finite — fine
        }
        if (config.maxBranchLength === undefined) {
            throw new Error(
                'Replica configs (temperatures set) require an explicit `maxBranchLength` '
                + '— without it, the hot rung at high T_sub flattens the substitution target '
                + 'and TreeScaling drives branch lengths to numerically pathological values. '
                + 'Set maxBranchLength to ~10× treeHeight (generous but bounded).');
        }
        const replicaConfig: ReplicaMCMCAsyncConfig = {
            seed: mcmcSeed,
            numIterations: config.numIterations,
            params,
            moveWeights: config.moveWeights,
            subtreeExpansionProb: config.subtreeExpansionProb,
            bandWidth: config.bandWidth,
            thinning: config.thinning,
            logScaleBound: config.logScaleBound,
            burnIn: config.burnIn,
            temperatures: tempsField!,
            swapInterval: config.swapInterval,
            indelTemperFraction: config.indelTemperFraction,
            adaptLadder: config.adaptLadder,
            ladderAdaptInterval: config.ladderAdaptInterval,
            ladderAdaptGain: config.ladderAdaptGain,
            ladderAdaptGainFloor: config.ladderAdaptGainFloor,
            adaptMoveWeights: config.adaptMoveWeights,
            moveWeightAdaptGain: config.moveWeightAdaptGain,
            snapshotPath,
            snapshotInterval,
            alphabet: ALPHABET,
            maxInternalSeqLenRatio: config.maxInternalSeqLenRatio,
            maxBranchLength: config.maxBranchLength,
            slideReach: config.slideReach,
            slideDecay: config.slideDecay,
            sliceWidth: config.sliceWidth,
            sliceSteps: config.sliceSteps,
            numSliceSamples: config.numSliceSamples,
            forwardMemoryBudget: config.forwardMemoryBudget,
            gpuPolicy: config.gpuPolicy,
            maxWallClockSeconds: config.maxWallClockSeconds ?? 7200,
        };
        const result = hasCheckpoint
            ? await resumeReplicaMCMC(snapshotPath, replicaConfig)
            : await runReplicaMCMC(chainInit, replicaConfig);
        samples = result.coldResult.sampledHistories;
        // Surface per-pair swap acceptance + per-rung length stats so the
        // F-phase can verify the ladder is actually working as intended.
        const Tsub_ = Array.isArray(tempsField) ? tempsField : tempsField!.sub;
        const Tind_ = Array.isArray(tempsField) ? tempsField : tempsField!.indel;
        swapStatsOut = result.swapStats.map((s, idx) => ({
            pair: s.i,
            T_sub_lo: Tsub_[s.i],
            T_sub_hi: Tsub_[s.i + 1],
            accepted: s.accepted,
            proposed: s.proposed,
            rate: s.proposed > 0 ? s.accepted / s.proposed : NaN,
        }));
        perRungOut = result.allResults.map((acc, idx) => {
            const hists = acc.sampledHistories;
            // Per-iteration: max internal branch + max internal seq length.
            const maxBrPerIter: number[] = [];
            const maxIntLenPerIter: number[] = [];
            for (const h of hists) {
                let mb = 0; for (const t of h.branchLength.values()) if (t > mb) mb = t;
                maxBrPerIter.push(mb);
                let mil = 0;
                for (const [n, L] of h.seqLen.entries()) {
                    // internals have degree >= 2 (tree-internal); leaves degree 1
                    let deg = 0;
                    for (const bk of h.tree) {
                        const [u, v] = parseBranch(bk);
                        if (u === n || v === n) deg++;
                    }
                    if (deg >= 2 && L > mil) mil = L;
                }
                maxIntLenPerIter.push(mil);
            }
            const meanOf = (xs: number[]) => xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : NaN;
            const maxOf  = (xs: number[]) => xs.length ? Math.max(...xs) : NaN;
            return {
                rung: idx,
                T_sub: Tsub_[idx],
                T_indel: Tind_[idx],
                meanMaxBranch: meanOf(maxBrPerIter),
                maxMaxBranch:  maxOf(maxBrPerIter),
                meanInternalSeqLen: meanOf(maxIntLenPerIter),
                maxInternalSeqLen:  maxOf(maxIntLenPerIter),
            };
        });
    } else {
        const mcmcConfig: MCMCConfig = {
            seed: mcmcSeed,
            numIterations: config.numIterations,
            params,
            moveWeights: config.moveWeights,
            adaptMoveWeights: config.adaptMoveWeights,
            moveWeightAdaptGain: config.moveWeightAdaptGain,
            subtreeExpansionProb: config.subtreeExpansionProb,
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
            slideReach: config.slideReach,
            slideDecay: config.slideDecay,
            sliceWidth: config.sliceWidth,
            sliceSteps: config.sliceSteps,
            numSliceSamples: config.numSliceSamples,
            forwardMemoryBudget: config.forwardMemoryBudget,
            gpuPolicy: config.gpuPolicy,
            maxWallClockSeconds: config.maxWallClockSeconds ?? 7200,
        };
        const result = hasCheckpoint
            ? await resumeMCMC(snapshotPath, mcmcConfig)
            : await runMCMC(chainInit, mcmcConfig);
        samples = result.sampledHistories;
        if (result.tierUsage) process.stderr.write(`[${progressLabel}] tiers: ${summarizeTierUsage(result.tierUsage)}\n`);
    }
    const chainSec = ((Date.now() - chainT0) / 1000).toFixed(1);
    process.stderr.write(`[${progressLabel}] done (${chainSec}s)\n`);

    // Per-chain aggregated metrics.  logL is async (async rollup) — without the
    // await/Promise.all this mapped to Promises, so ESS/rHat below were NaN garbage
    // and every recovery/M3 metric was silently corrupted.
    const llTrace = await Promise.all(samples.map(h => logL(h)));
    const topoIndicator = samples.map(h => robinsonFouldsDistance(
        tree, rootNode, nodeName.nodeToName,
        h.tree, rootNode, h.nodeName.nodeToName,
    ) === 0 ? 1 : 0);
    const ess = effectiveSampleSize(llTrace);

    // Recovery-FREE topology-exploration metrics: RF distance between CONSECUTIVE
    // samples, independent of whether the chain ever reaches truth — so they do
    // NOT floor when recovery is rare (the n≥16 regime where pTopoDisp is useless).
    // `topoChangeRate` = fraction of consecutive recorded samples whose unrooted
    // topology differs; `meanRFstep` = mean RF distance traveled per sample step.
    let topoChanges = 0, rfStepSum = 0;
    for (let i = 1; i < samples.length; i++) {
        const rf = robinsonFouldsDistance(
            samples[i - 1].tree, rootNode, samples[i - 1].nodeName.nodeToName,
            samples[i].tree, rootNode, samples[i].nodeName.nodeToName,
        );
        if (rf > 0) topoChanges++;
        rfStepSum += rf;
    }
    const topoChangeRate = samples.length > 1 ? topoChanges / (samples.length - 1) : 0;
    const meanRFstep = samples.length > 1 ? rfStepSum / (samples.length - 1) : 0;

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
        topoChangeRate,
        meanRFstep,
        ess,
        branchSamplesAtTruthTopology,
        columnKeys,
        // Replica-only diagnostics: empty arrays for single-chain runs.
        swapStats: swapStatsOut,
        perRung: perRungOut,
    };
    fs.writeFileSync(outputPath, JSON.stringify(output));
}

main().catch(err => {
    process.stderr.write(`worker error: ${err?.stack ?? err}\n`);
    process.exit(1);
});
