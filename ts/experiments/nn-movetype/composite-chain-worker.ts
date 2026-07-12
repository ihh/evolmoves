/**
 * Worker-thread body for the shared {@link ChainPool}: one CPU core = one job at a time.  A single MCMC chain is
 * inherently sequential, so parallelism is ACROSS chains — the pool routes independent jobs (training grad-chains
 * AND eval-chains, from any rep) to whichever worker is free.
 *
 * Node is single-threaded for CPU-bound JS, so a pool of these workers is how the harness actually uses multiple
 * cores (not `Promise.all`, which only interleaves at await points on ONE core).  Each worker owns its own
 * wasm-mamba + kernel module instances and CACHES each rep's (deterministically reconstructed) fixture by seed —
 * the cfg itself is NOT cloneable (RateMatrix + prior closures), so only primitives cross the boundary.
 *
 * Job protocol — message { id, kind, fixtureSeed, flatBuffer|null, seed, t?, iters? }:
 *   kind 'grad' → run one logged chain under `flatBuffer` weights, accumulate the partial REINFORCE gradient →
 *                 post { id, gradBuffer, used }.
 *   kind 'eval' → run one ESS measurement (baseline if flatBuffer is null, else deploy those weights) →
 *                 post { id, topo, aln, mixed, n }.
 *
 * The GPU is forced OFF (setGpuPolicy('neither')): this is the CPU multi-core path; per-worker GPU probing would
 * only add overhead.
 */
import { parentPort } from 'worker_threads';
import { setGpuPolicy } from '../../gpu-policy';
import { BidirMambaConfig } from '../../wasm/mamba-wasm';
import {
    CompositeLoopConfig, proteinFixture, variedProteinFixture, blockConfig, chainPartialGradient, measureESS,
    deployComposite, fixedChainGradient, deployFixed, mlpChainGradient, deployMlp,
} from './composite-train-loop';
import type { FeatureStandardizer } from '../../nn/movetype/mlp-head';

setGpuPolicy('neither');

// Per-fixture cache: reconstructing the fixture (SimulateHistory + PGA displacement) is deterministic in
// `fixtureSeed`, so a worker that serves several reps rebuilds each rep's cfg once and reuses it.  The build is
// now async (displaceHistory), so cache the PROMISE — concurrent jobs for the same seed share one build.
const fixtures = new Map<number, Promise<{ cfg: CompositeLoopConfig; cfgBlk: BidirMambaConfig }>>();
function fixture(fixtureSeed: number): Promise<{ cfg: CompositeLoopConfig; cfgBlk: BidirMambaConfig }> {
    let f = fixtures.get(fixtureSeed);
    if (!f) {
        const build = process.env.MT_VARIED === '1' ? variedProteinFixture : proteinFixture;
        f = build(fixtureSeed).then(cfg => ({ cfg, cfgBlk: blockConfig(cfg) }));
        fixtures.set(fixtureSeed, f);
    }
    return f;
}

interface Job {
    id: number; kind: 'grad' | 'eval' | 'fixedgrad' | 'fixedeval' | 'mlpgrad' | 'mlpeval'; fixtureSeed: number;
    flatBuffer: ArrayBuffer | null; fixedLogits?: number[] | null; mlpFlat?: number[] | null;
    scMean?: number[]; scStd?: number[]; seed: number; iters?: number;
}

parentPort!.on('message', async (job: Job) => {
    const { cfg, cfgBlk } = await fixture(job.fixtureSeed);
    const sc = (): FeatureStandardizer => ({ mean: Float64Array.from(job.scMean!), std: Float64Array.from(job.scStd!) });
    if (job.kind === 'grad') {
        const flat = new Float32Array(job.flatBuffer!);
        const { grad, used } = await chainPartialGradient(cfg, flat, cfgBlk, job.seed);
        const gradBuffer = grad.buffer;                     // its own ArrayBuffer ⇒ transferable
        parentPort!.postMessage({ id: job.id, gradBuffer, used }, [gradBuffer]);
    } else if (job.kind === 'fixedgrad') {
        const { grad, used } = await fixedChainGradient(cfg, Float32Array.from(job.fixedLogits!), job.seed);
        parentPort!.postMessage({ id: job.id, grad: Array.from(grad), used });
    } else if (job.kind === 'fixedeval') {
        const policy = job.fixedLogits ? deployFixed(cfg, Float32Array.from(job.fixedLogits)) : undefined;
        const ess = await measureESS(cfg, policy, job.seed, job.iters!);
        parentPort!.postMessage({ id: job.id, ...ess });
    } else if (job.kind === 'mlpgrad') {
        const { grad, used } = await mlpChainGradient(cfg, Float64Array.from(job.mlpFlat!), sc(), job.seed);
        parentPort!.postMessage({ id: job.id, grad: Array.from(grad), used });
    } else if (job.kind === 'mlpeval') {
        const policy = job.mlpFlat ? deployMlp(cfg, Float64Array.from(job.mlpFlat), sc()) : undefined;
        const ess = await measureESS(cfg, policy, job.seed, job.iters!);
        parentPort!.postMessage({ id: job.id, ...ess });
    } else {
        const policy = job.flatBuffer ? deployComposite(cfg, new Float32Array(job.flatBuffer)) : undefined;
        const ess = await measureESS(cfg, policy, job.seed, job.iters!);
        parentPort!.postMessage({ id: job.id, ...ess });
    }
});
