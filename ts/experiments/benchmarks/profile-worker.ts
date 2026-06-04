/**
 * In-process MCMC chain runner with V8 CPU profiling via the inspector
 * module.  Runs `runMCMC` directly (no child-process spawning), so the
 * profile captures the actual hot loops.
 *
 * Writes a .cpuprofile to the path given by env var `PROFILE_OUT`
 * (default `/tmp/mcmc.cpuprofile`).
 *
 * Args: <nLeaves> <treeHeight> <lambda> <mu> <r> <numIterations> [seedBase]
 * Example: 4 1.0 0.49 0.5 0.5 2000 20260604
 */
import * as fs from 'fs';
import { Session } from 'inspector';
import { seededRNG } from '../../rng';
import { sampleUniformSimplex } from '../../mathutil';
import { BranchLengthMap, BranchKey, makeBranchKey } from '../../tree';
import { BuildMSA } from '../../history';
import { MCMCConfig, runMCMC } from '../../mcmc-runner';
import { SimulateHistory } from '../../simulator';
import { makeTKFLogLikelihood } from '../../mcmc';
import {
    buildDnaTkfParams, randomBifurcatingTree,
} from './recovery';

async function main() {
    const [nLeavesS, treeHeightS, lambdaS, muS, rS, niterS, seedBaseS] = process.argv.slice(2);
    const nLeaves     = parseInt(nLeavesS    || '4', 10);
    const treeHeight  = parseFloat(treeHeightS || '1.0');
    const lambda      = parseFloat(lambdaS   || '0.49');
    const mu          = parseFloat(muS       || '0.5');
    const r           = parseFloat(rS        || '0.5');
    const numIter     = parseInt(niterS      || '2000', 10);
    const seedBase    = parseInt(seedBaseS   || '20260604', 10);
    const profileOut  = process.env.PROFILE_OUT || '/tmp/mcmc.cpuprofile';

    // Build a random tree + branch lengths drawn from the uniform simplex
    // and scaled to the requested total tree height.
    const rng = seededRNG(seedBase);
    const { tree, nodeName, rootNode } = randomBifurcatingTree(rng, nLeaves);
    const branchKeys = [...tree];
    const bls = sampleUniformSimplex(rng, branchKeys.length, treeHeight);
    const branchScaled: BranchLengthMap = new Map();
    bls.forEach((p, i) => branchScaled.set(branchKeys[i], p));

    const params = buildDnaTkfParams(lambda, mu, r);
    const logL = makeTKFLogLikelihood(params);

    const truth = SimulateHistory(rng, tree, branchScaled, rootNode, nodeName, params);

    const meanLen = (() => {
        const lens = [...truth.seqLen.values()];
        return lens.reduce((a, b) => a + b, 0) / lens.length;
    })();
    process.stderr.write(`[profile] nLeaves=${nLeaves} mean_len=${meanLen.toFixed(1)} numIter=${numIter}\n`);

    const mcmcConfig: MCMCConfig = {
        numIterations: numIter,
        burnIn: Math.floor(numIter / 4),
        thinning: 50,
        rng: seededRNG(seedBase + 1),
        moveWeights: {
            alignSubtree: 1.0,
            pruneGraftAlign: 1.0,
            pruneGraft: 1.0,
            nniAlign: 0.0,
            nni: 0.0,
            treeScale: 0.5,
            branchSlide: 0.5,
        },
        params,
        subtreeExpansionProb: 0.6,
        bandWidth: 20,
        logScaleBound: 0.5,
        logLikelihood: logL,
        strictMoves: false,
        respectLengthCap: true,
        maxInternalSeqLenRatio: 4,
    };

    // Start profiler.
    const session = new Session();
    session.connect();
    const post = (method: string, params?: object): Promise<any> =>
        new Promise((resolve, reject) =>
            session.post(method, params || {}, (err: Error | null, result: any) =>
                err ? reject(err) : resolve(result)));
    await post('Profiler.enable');
    await post('Profiler.setSamplingInterval', { interval: 100 });  // µs
    await post('Profiler.start');
    const t0 = Date.now();

    runMCMC(truth, mcmcConfig);

    const elapsed = (Date.now() - t0) / 1000;
    const { profile } = await post('Profiler.stop') as any;
    fs.writeFileSync(profileOut, JSON.stringify(profile));
    process.stderr.write(`[profile] elapsed=${elapsed.toFixed(1)}s, wrote ${profileOut}\n`);
    session.disconnect();
}

main().catch(e => { console.error(e); process.exit(1); });
