/**
 * End-to-end chain-throughput A/B across gpuPolicy.  Runs the same short
 * displaced-start chain at a given gpuPolicy with NO per-sample tracking,
 * reports iters/sec + the tier-usage breakdown (how many Felsenstein /
 * Forward dispatches actually landed on gpu vs wasm vs ts).  This reveals
 * whether the chain already uses GPU Felsenstein when the policy is flipped,
 * or whether the runner's sync trace-eval keeps it all on WASM.
 *
 *   node-gpu --import tsx diag-chain-throughput.ts <gpuPolicy> [numIter] [D]
 */
import { sampleUniformSimplex } from '../../../mathutil';
import { BranchLengthMap } from '../../../tree';
import { SimulateHistory } from '../../../simulator';
import { seededRNG } from '../../../rng';
import { runMCMCAsync, AsyncMCMCConfig } from '../../../mcmc-runner-async';
import { GpuPolicy } from '../../../gpu-policy';

const PROTEIN = 'arndcqeghilkmfpstwyv'.split('');
type W = AsyncMCMCConfig['moveWeights'];
const NNI: W = { alignSubtree: 0.5, pruneGraftAlign: 0.5, pruneGraft: 0.5, nniAlign: 2, nni: 2, treeScale: 1.0, branchSlide: 0.5 };

async function main() {
    const policy = (process.argv[2] ?? 'neither') as GpuPolicy;
    const numIter = Number(process.argv[3] ?? 1000);
    const D = Number(process.argv[4] ?? 1);
    const useAsyncLikelihood = (process.argv[5] ?? '0') === '1';
    const nLeaves = 12, truthSeed = 20260611, BAND = 24;

    const { buildProteinTkfParams, randomBifurcatingTree, displaceHistory } = await import('../recovery');
    const params = buildProteinTkfParams(0.475, 0.5, 0.90);
    const truthRng = seededRNG(truthSeed);
    const { tree, nodeName, rootNode } = randomBifurcatingTree(truthRng, nLeaves);
    const bk = Array.from(tree); const bl: BranchLengthMap = new Map();
    const dd = sampleUniformSimplex(truthRng, bk.length, 1.0); bk.forEach((k, i) => bl.set(k, dd[i]));
    const truth = SimulateHistory(truthRng, tree, bl, rootNode, nodeName, params);
    const start = D === 0 ? truth : displaceHistory(seededRNG(truthSeed + 52), truth, D, params, BAND);

    const cfg: AsyncMCMCConfig = {
        seed: 77, numIter, params, moveWeights: NNI, asExpansionProb: 0.2,
        bandWidth: BAND, logScaleBound: 0.5, burnIn: 0, thinning: 1,
        alphabet: PROTEIN, maxBranchLength: 10, gpuPolicy: policy, maxWallClockSeconds: 3600,
        recordSampledHistories: false, useAsyncLikelihood,
    };
    const t0 = Date.now();
    const res = await runMCMCAsync(start, cfg);
    const sec = (Date.now() - t0) / 1000;
    console.log(`policy=${policy} numIter=${numIter} D=${D}: ${sec.toFixed(1)}s = ${(res.logLikelihoods.length / sec).toFixed(1)} iters/sec`);
    console.log(`  tierUsage=${JSON.stringify(res.tierUsage)}`);
}

main().then(() => process.exit(0)).catch(e => { console.error(e); process.exit(1); });
