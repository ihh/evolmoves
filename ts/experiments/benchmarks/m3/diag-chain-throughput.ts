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
import { BranchLengthMap, degree } from '../../../tree';
import { BuildMSA } from '../../../history';
import { SimulateHistory } from '../../../simulator';
import { seededRNG } from '../../../rng';
import { runMCMC, MCMCConfig } from '../../../mcmc-runner';
import { GpuPolicy } from '../../../gpu-policy';

const PROTEIN = 'arndcqeghilkmfpstwyv'.split('');
type W = MCMCConfig['moveWeights'];
const MIXES: Record<string, W> = {
    // High column/topology churn → low cache-hit rate (stresses exp(Q·t)+column reuse).
    nni: { alignSubtree: 0.5, pruneGraftAlign: 0.5, pruneGraft: 0.5, nniAlign: 2, nni: 2, treeScale: 1.0, branchSlide: 0.5 },
    // alignBranchFull workhorse (the B-screen candidate): heavy unbanded Gibbs +
    // light treeScale.  Alignment-only moves leave branch lengths fixed → exp(Q·t)
    // prefels-cache should hit; few columns change/iter → column-cache should hit.
    branchFull: { alignSubtree: 0, alignBranchFull: 4, pruneGraftAlign: 0.25, pruneGraft: 0, nniAlign: 1, nni: 1, treeScale: 1.0, branchSlide: 0.5 },
};

async function main() {
    const policy = (process.argv[2] ?? 'neither') as GpuPolicy;
    const numIterations = Number(process.argv[3] ?? 1000);
    const D = Number(process.argv[4] ?? 1);
    const nLeaves = Number(process.argv[5] ?? 12);
    const mixName = process.argv[6] ?? 'nni';
    const weights = MIXES[mixName] ?? MIXES.nni;
    // Mean substitutions/site per branch.  Total tree length = perBranch × nBranches,
    // so per-branch divergence is leaf-count-INDEPENDENT — unlike the recovery harness's
    // sum-preserving draw (total = treeHeight), which shortens branches as the tree grows
    // and over-conserves big trees.  Default 0.2 keeps 4-leaf at its old totalBL≈1.0.
    const perBranch = Number(process.argv[7] ?? 0.2);
    const truthSeed = 20260611, BAND = 24;

    const { buildProteinTkfParams, randomBifurcatingTree, displaceHistory } = await import('../recovery');
    const params = buildProteinTkfParams(0.475, 0.5, 0.90);
    const truthRng = seededRNG(truthSeed);
    const { tree, nodeName, rootNode } = randomBifurcatingTree(truthRng, nLeaves);
    const bk = Array.from(tree); const bl: BranchLengthMap = new Map();
    const dd = sampleUniformSimplex(truthRng, bk.length, perBranch * bk.length); bk.forEach((k, i) => bl.set(k, dd[i]));
    const truth = SimulateHistory(truthRng, tree, bl, rootNode, nodeName, params);
    const start = D === 0 ? truth : await displaceHistory(seededRNG(truthSeed + 52), truth, D, params, BAND);

    const leafLens = [...truth.seqLen.entries()].filter(([n]) => degree(n, truth.tree) === 1).map(([, L]) => L);
    const meanLeafLen = leafLens.reduce((a, b) => a + b, 0) / Math.max(1, leafLens.length);
    const totalBL = [...truth.branchLength.values()].reduce((a, b) => a + b, 0);
    const nCols = BuildMSA(truth).length;

    const cfg: MCMCConfig = {
        seed: 77, numIterations, params, moveWeights: weights, subtreeExpansionProb: 0.2,
        bandWidth: BAND, logScaleBound: 0.5, burnIn: 0, thinning: 1,
        alphabet: PROTEIN, maxBranchLength: 10, gpuPolicy: policy, maxWallClockSeconds: 3600,
        recordSampledHistories: false,
    };
    const t0 = Date.now();
    const res = await runMCMC(start, cfg);
    const sec = (Date.now() - t0) / 1000;
    const colCache = process.env.EVOLMOVES_DISABLE_COLUMN_CACHE === '1' ? 'OFF' : 'on';
    const preCache = process.env.EVOLMOVES_DISABLE_PREFELS_CACHE === '1' ? 'OFF' : 'on';
    console.log(`policy=${policy} leaves=${nLeaves} mix=${mixName} meanLeafLen=${meanLeafLen.toFixed(0)} cols=${nCols} totalBL=${totalBL.toFixed(2)} colCache=${colCache} prefels=${preCache} numIter=${numIterations} D=${D}: ${sec.toFixed(1)}s = ${(res.logLikelihoods.length / sec).toFixed(2)} iters/sec`);
    console.log(`  tierUsage=${JSON.stringify(res.tierUsage)}`);
}

main().then(() => process.exit(0)).catch(e => { console.error(e); process.exit(1); });
