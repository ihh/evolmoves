// @ts-nocheck — see the FOOTGUN GUARD `throw new Error(...)` below.  This
// one-off diagnostic predates the async unification and is intentionally
// NOT migrated; it throws at module-load to fail loud rather than silently
// producing garbage from un-awaited Promises.  Once revived (await runMCMC /
// runReplicaMCMC / logL, BranchKey→number, MCMCConfig.numIterations etc.),
// remove this directive and the throw together.
/**
 * One-off diagnostic: does replica-tempered MCMC (MC³) help bridge the
 * truth-init vs displaced-init basins on the K80 + high-κ recovery
 * fixture where the plain kernel gives R̂(logL) ≈ 4.4-4.8?
 *
 * Two cells per replicate:
 *   (a) Plain runMCMC: 4 truth-init + 4 displaced-init chains, 5000 iter.
 *       This is the baseline (matches mixed-init-highkappa.json).
 *   (b) Replica MCMC: same wall-clock budget but split across temperature
 *       ladder [1, 2, 4, 8].  numIterations is chosen so the cold-chain
 *       iteration count matches (a).  Each truth-init "chain" is now a
 *       replica with N=4 temperatures; each displaced "chain" likewise.
 *       8 total cold traces per replicate (4 T-init + 4 D-init).
 *
 * The metric of interest is R̂(logL) across the 8 cold traces.  If RE
 * brings R̂ down to ~1.1 while plain MCMC leaves it at ~4.5, RE has
 * bridged the basins.  Cost of RE vs plain is roughly the ladder length
 * (~4× wall-clock per cold sample); we keep cold-iter equal here to
 * isolate the per-cold-sample effect.
 */
import {
    randomBifurcatingTree, displaceHistory, buildDnaTkfParams,
} from './recovery';
import { sampleUniformSimplex } from '../../mathutil';
import { BranchLengthMap } from '../../tree';
import { History, BuildMSA } from '../../history';
import { MCMCConfig, MCMCMoveWeights, runMCMC } from '../../mcmc-runner';
import { runReplicaMCMC } from '../../replica-mcmc';
import { SimulateHistory } from '../../simulator';
import { makeTKFLogLikelihood } from '../../mcmc';
import { effectiveSampleSize, rHat } from '../../diagnostics';
import { seededRNG } from '../../rng';

const params = buildDnaTkfParams(0.49, 0.5, 0.5);  // K80 + κ=0.98
const logL = makeTKFLogLikelihood({ ...params, temperature: 1 });

const R = 1;                  // replicates (one-off diagnostic; keep small)
const NLEAVES = 4;
const TREE_HEIGHT = 1.0;
const NUM_ITER = 5000;
const BURN_IN = 1000;
const THINNING = 50;
const N_CHAINS_PER_INIT = 2;  // 2T + 2D = 4 cold traces; cuts replica wall-time 2×
const INIT_PERTURB_MOVES = 5;
const BAND_WIDTH = 20;
const SUBTREE_EXP_PROB = 0.6;
const SEED_BASE = 20260601;
const TEMPERATURES = [1, 2, 4, 8];
const SWAP_INTERVAL = 50;

const moveWeights: MCMCMoveWeights = {
    alignSubtree: 1.0, pruneGraftAlign: 1.0, pruneGraft: 1.0,
    treeScale: 0.0, branchSlide: 0.0,
};

function runOne(initialHistory: History, seed: number, useReplica: boolean) {
    const mcmcConfig: MCMCConfig = {
        seed,
        numIterations: NUM_ITER,
        params,
        moveWeights,
        subtreeExpansionProb: SUBTREE_EXP_PROB,
        bandWidth: BAND_WIDTH,
        thinning: THINNING,
        logScaleBound: 0.0,
        burnIn: BURN_IN,
    };
    if (useReplica) {
        const result = runReplicaMCMC(initialHistory, {
            ...mcmcConfig,
            temperatures: TEMPERATURES,
            swapInterval: SWAP_INTERVAL,
        });
        return { coldSamples: result.coldTrace.sampledHistories, elapsedMs: result.elapsedMs, swapStats: result.swapStats };
    } else {
        const result = runMCMC(initialHistory, mcmcConfig);
        return { coldSamples: result.trace.sampledHistories, elapsedMs: result.elapsedMs };
    }
}

interface CellResult {
    truthMeanSeqLen: number;
    truthLogLikelihood: number;
    perChainPTopo: number[];
    rHatLogL: number;
    rHatTopo: number;
    essLogL: number;       // mean
    elapsedMs: number;
    swapStats?: unknown;
}

function metricsFor(samples: History[][], truthTree: Set<string>): CellResult {
    // p_truth_topology per chain
    const truthBranches = new Set([...truthTree]);
    const perChainPTopo: number[] = [];
    const llTraces: number[][] = [];
    const topoTraces: number[][] = [];
    for (const chainSamples of samples) {
        let match = 0;
        const ll: number[] = [];
        const topo: number[] = [];
        for (const h of chainSamples) {
            const hBranches = new Set([...h.tree]);
            let same = hBranches.size === truthBranches.size;
            for (const bk of hBranches) if (!truthBranches.has(bk)) { same = false; break; }
            ll.push(logL(h));
            topo.push(same ? 1 : 0);
            if (same) match++;
        }
        perChainPTopo.push(chainSamples.length > 0 ? match / chainSamples.length : NaN);
        llTraces.push(ll);
        topoTraces.push(topo);
    }
    const rHatLL = llTraces.length >= 2 ? rHat(llTraces) : NaN;
    const rHatTopo = topoTraces.length >= 2 ? rHat(topoTraces) : NaN;
    const essVals = llTraces.map(t => effectiveSampleSize(t));
    const essLL = essVals.reduce((s, v) => s + v, 0) / essVals.length;
    return {
        truthMeanSeqLen: NaN,  // set later
        truthLogLikelihood: NaN,
        perChainPTopo, rHatLogL: rHatLL, rHatTopo, essLogL: essLL,
        elapsedMs: 0,
    };
}

function makeTruth(r: number) {
    const truthSeed = SEED_BASE + 100 * r;
    const truthRng = seededRNG(truthSeed);
    const { tree, nodeName, rootNode } = randomBifurcatingTree(truthRng, NLEAVES);
    const branchKeys = Array.from(tree);
    const blDraw = sampleUniformSimplex(truthRng, branchKeys.length, TREE_HEIGHT);
    const branchLength: BranchLengthMap = new Map();
    for (let i = 0; i < branchKeys.length; i++) branchLength.set(branchKeys[i], blDraw[i]);
    const truthHistory = SimulateHistory(truthRng, tree, branchLength, rootNode, nodeName, params);
    const leaves: number[] = [];
    for (let i = 0; i < NLEAVES; i++) leaves.push(i);
    const seqLens = leaves.map(l => truthHistory.seqLen.get(l) ?? 0);
    const meanSeqLen = seqLens.reduce((s, v) => s + v, 0) / seqLens.length;
    return { tree, rootNode, nodeName, branchLength, truthHistory, meanSeqLen };
}

// FOOTGUN GUARD (async-rollup debt).  This one-off diagnostic predates the async
// migration and is NOT migrated: makeTKFLogLikelihood, runMCMC and runReplicaMCMC
// are all async now, but `logL` is called synchronously (lines 106, 151) and
// `runOne` uses runMCMC/runReplicaMCMC synchronously (lines 69, 76).  Run as-is it
// would silently poison every chain with Promises (NaN logL, `Promise.toFixed`
// crash) rather than failing.  Fail LOUD instead of producing garbage.
//   To revive: await logL throughout (make `metricsFor` async + await it), make
//   `runOne` async (await runMCMC / runReplicaMCMC), and await runOne in the loop.
throw new Error(
    'diag-recovery-replica.ts is not async-migrated (async-rollup debt). ' +
    'See the guard comment above for the exact revive steps before removing this throw.',
);

console.log('# Replica-MCMC vs plain runMCMC on K80 + high-κ recovery fixture');
console.log(`# R=${R}, nLeaves=${NLEAVES}, treeHeight=${TREE_HEIGHT}, λ=0.49 μ=0.5 r=0.5 (K80, κ_TS/TV=3)`);
console.log(`# numIter=${NUM_ITER} burnIn=${BURN_IN} thinning=${THINNING}`);
console.log(`# Plain: ${N_CHAINS_PER_INIT * 2} chains/rep (${N_CHAINS_PER_INIT}T + ${N_CHAINS_PER_INIT}D)`);
console.log(`# Replica: temperatures=${JSON.stringify(TEMPERATURES)}, swapInterval=${SWAP_INTERVAL}`);
console.log('');

for (let r = 0; r < R; r++) {
    const { tree, truthHistory, meanSeqLen } = makeTruth(r);
    const truthLL = logL(truthHistory);
    console.log(`# Rep ${r}: mean_seq_len=${meanSeqLen.toFixed(1)} truth_logL=${truthLL.toFixed(2)}`);

    // Build chain inits.
    const chainInits: History[] = [];
    for (let c = 0; c < N_CHAINS_PER_INIT; c++) chainInits.push(truthHistory);  // truth-init
    for (let c = 0; c < N_CHAINS_PER_INIT; c++) {
        const perturbRng = seededRNG(SEED_BASE + 100 * r + 50 + c);
        chainInits.push(await displaceHistory(perturbRng, truthHistory, INIT_PERTURB_MOVES, params, BAND_WIDTH));
    }

    for (const useReplica of [false, true] as const) {
        const tag = useReplica ? 'replica' : 'plain';
        const t0 = Date.now();
        const allSamples: History[][] = [];
        let swapStatsAll: unknown[] = [];
        for (let c = 0; c < chainInits.length; c++) {
            const seed = SEED_BASE + 100 * r + 1 + c + (useReplica ? 100000 : 0);
            const out = runOne(chainInits[c], seed, useReplica);
            allSamples.push(out.coldSamples);
            if (useReplica && 'swapStats' in out) swapStatsAll.push(out.swapStats);
        }
        const m = metricsFor(allSamples, tree);
        m.truthMeanSeqLen = meanSeqLen;
        m.truthLogLikelihood = truthLL;
        m.elapsedMs = Date.now() - t0;

        console.log(`  ${tag}: elapsed=${(m.elapsedMs/1000).toFixed(1)}s`);
        console.log(`    per-chain p_topo: [${m.perChainPTopo.map(x => x.toFixed(3)).join(', ')}]`);
        const pTopoT = m.perChainPTopo.slice(0, N_CHAINS_PER_INIT).reduce((s, v) => s + v, 0) / N_CHAINS_PER_INIT;
        const pTopoD = m.perChainPTopo.slice(N_CHAINS_PER_INIT).reduce((s, v) => s + v, 0) / N_CHAINS_PER_INIT;
        console.log(`    p_topo (T-init mean): ${pTopoT.toFixed(3)}`);
        console.log(`    p_topo (D-init mean): ${pTopoD.toFixed(3)}`);
        console.log(`    R̂(logL)=${m.rHatLogL.toFixed(2)} R̂(topo)=${m.rHatTopo.toFixed(2)} ESS(logL)=${m.essLogL.toFixed(1)}`);
        if (useReplica && swapStatsAll.length > 0) {
            console.log(`    swap stats (first chain): ${JSON.stringify(swapStatsAll[0])}`);
        }
        // Eslint-quiet shim
        void BuildMSA;
    }
    console.log('');
}
