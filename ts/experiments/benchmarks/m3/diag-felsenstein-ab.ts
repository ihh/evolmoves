/**
 * A/B micro-benchmark: per-eval cost of the full-history TKF92 log-likelihood
 * via the sync (WASM) Felsenstein path vs the async (GPU) path, on the 12-leaf
 * protein truth.  Confirms whether GPU Felsenstein engages (tierUsage) and
 * whether it's actually faster for THIS workload before changing the runner.
 *
 *   npx tsx diag-felsenstein-ab.ts [nLeaves] [nEvals]
 */
import { sampleUniformSimplex } from '../../../mathutil';
import { BranchLengthMap } from '../../../tree';
import { SimulateHistory } from '../../../simulator';
import { seededRNG } from '../../../rng';
import { makeTKFLogLikelihood } from '../../../mcmc';
import { setGpuPolicy, GpuPolicy } from '../../../gpu-policy';
import { resetTierUsage, getTierUsage } from '../../../tier-usage';

async function timeIt(label: string, n: number, fn: () => Promise<number> | number) {
    // warm-up (JIT + pipeline cache + WASM init)
    await fn();
    resetTierUsage();
    const t0 = Date.now();
    let last = 0;
    for (let i = 0; i < n; i++) last = await fn();
    const ms = (Date.now() - t0) / n;
    console.log(`${label.padEnd(28)} ${ms.toFixed(1)} ms/eval  logL=${last.toFixed(1)}  tier=${JSON.stringify(getTierUsage())}`);
    return ms;
}

async function main() {
    const nLeaves = Number(process.argv[2] ?? 12);
    const nEvals = Number(process.argv[3] ?? 30);
    const truthSeed = 20260611;
    const { buildProteinTkfParams, randomBifurcatingTree } = await import('../recovery');
    const params = buildProteinTkfParams(0.475, 0.5, 0.90);
    const truthRng = seededRNG(truthSeed);
    const { tree, nodeName, rootNode } = randomBifurcatingTree(truthRng, nLeaves);
    const bk = Array.from(tree); const bl: BranchLengthMap = new Map();
    const dd = sampleUniformSimplex(truthRng, bk.length, 1.0); bk.forEach((k, i) => bl.set(k, dd[i]));
    const truth = SimulateHistory(truthRng, tree, bl, rootNode, nodeName, params);

    // Post sync/async-unification: there's a single async factory that routes
    // CPU/WASM/GPU via the program-wide `gpuPolicy`.  The A/B here is policy,
    // not factory.
    const ll = makeTKFLogLikelihood(params);
    console.log(`# ${nLeaves}-leaf protein truth, ${nEvals} evals/condition`);

    setGpuPolicy('neither' as GpuPolicy);
    await timeIt("policy=neither (CPU/WASM)", nEvals, () => ll(truth));
    setGpuPolicy('felsenstein' as GpuPolicy);
    await timeIt("policy=felsenstein (GPU)", nEvals, () => ll(truth));
    setGpuPolicy('both' as GpuPolicy);
    await timeIt("policy=both (GPU)", nEvals, () => ll(truth));
}

main().then(() => process.exit(0)).catch(e => { console.error(e); process.exit(1); });
