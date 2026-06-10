/**
 * Recovery-trajectory tracker — scouts the SHAPE of recovery from a
 * D-PGA-displaced start, with the topology / alignment / substitution
 * clocks tracked SEPARATELY (review P0-2: don't AND timescales).
 *
 * Burn-in is 0 (review P2: the transient IS the relaxation signal).  Every
 * `track` iterations it appends one line to the output file:
 *
 *   iter  elapsedSec  RF  alnDist  dLogL  dIndel  dSub  curLogL
 *
 * where d* = current − truth (negative = below truth).  This lets us SEE,
 * for a single chain, whether RF recovers fast while the substitution gap
 * lags (the "reaches truth topology, stuck at bad alignment" pattern), and
 * roughly how many steps each clock takes — before committing to the
 * K-chain ensemble relaxation-time fit.
 *
 *   npx tsx diag-recover-trajectory.ts <nLeaves> <D> <dispSeed> <mix> <numIter> <maxWallSec> <chainSeed> <outFile>
 *     mix ∈ { nni, lean, nniHeavy, nniAnneal }
 */
import { sampleUniformSimplex } from '../../../mathutil';
import { BranchLengthMap, degree } from '../../../tree';
import { History } from '../../../history';
import { SimulateHistory } from '../../../simulator';
import { seededRNG } from '../../../rng';
import { robinsonFouldsDistance, alignmentDistance, effectiveSampleSize } from '../../../diagnostics';
import { runMCMC, MCMCConfig } from '../../../mcmc-runner';
import { makeTKFLogLikelihoodComponents } from '../../../mcmc';
import * as fs from 'fs';

const PROTEIN = 'arndcqeghilkmfpstwyv'.split('');
type W = MCMCConfig['moveWeights'];
const LEAN: W = { alignSubtree: 0.5, pruneGraftAlign: 0.5, pruneGraft: 0.5, treeScale: 1.0, branchSlide: 0.5 };
const MIXES: Record<string, W> = {
    lean: LEAN,
    nni: { ...LEAN, nniAlign: 2, nni: 2 },
    nniHeavy: { ...LEAN, nniAlign: 4, nni: 4, alignSubtree: 2 },
    alignHeavy: { ...LEAN, alignSubtree: 6, nniAlign: 2, nni: 2 },
    // Canonical Holmes-Bruno single-branch + Redelings-Suchard 3-branch moves,
    // isolated (no random-subtree alignSubtree, no SPR).
    branch: { alignSubtree: 0, alignBranch: 4, pruneGraftAlign: 0, pruneGraft: 0, treeScale: 1, branchSlide: 0.5 },
    node:   { alignSubtree: 0, alignNode: 4, pruneGraftAlign: 0, pruneGraft: 0, treeScale: 1, branchSlide: 0.5 },
    branchNode: { alignSubtree: 0, alignBranch: 2, alignNode: 2, pruneGraftAlign: 0, pruneGraft: 0, nniAlign: 2, nni: 2, treeScale: 1, branchSlide: 0.5 },
    // Unbanded (full-envelope) variants — force Infinity envelope regardless of band.
    branchFull: { alignSubtree: 0, alignBranchFull: 4, pruneGraftAlign: 0, pruneGraft: 0, treeScale: 1, branchSlide: 0.5 },
    nodeFull:   { alignSubtree: 0, alignNodeFull: 4, pruneGraftAlign: 0, pruneGraft: 0, treeScale: 1, branchSlide: 0.5 },
};

async function main() {
    const nLeaves = Number(process.argv[2] ?? 12);
    const D = Number(process.argv[3] ?? 1);
    const dispSeed = Number(process.argv[4] ?? 52);
    const mixName = process.argv[5] ?? 'nni';
    const numIter = Number(process.argv[6] ?? 20000);
    const maxWallSec = Number(process.argv[7] ?? 1800);
    const chainSeed = Number(process.argv[8] ?? 77);
    const outFile = process.argv[9] ?? `/tmp/recover-traj-D${D}-${mixName}.tsv`;
    const bandArg = process.argv[10] ?? '24';                 // 'Infinity' for full
    const gpuPolicy = (process.argv[11] ?? 'neither') as 'neither' | 'felsenstein' | 'both';
    const subExp = Number(process.argv[12] ?? 0.2);
    const truthSeed = 20260611;
    const ROOT = 2 * nLeaves - 2;
    const BAND = bandArg === 'Infinity' || bandArg === 'inf' ? Infinity : Number(bandArg);
    const track = 25;
    const weights = MIXES[mixName];
    if (!weights) { console.error(`unknown mix '${mixName}'`); process.exit(1); }

    const { buildProteinTkfParams, randomBifurcatingTree, displaceHistory } = await import('../recovery');
    const params = buildProteinTkfParams(0.475, 0.5, 0.90);
    // logL is async now; this scout only needs the (sync) untempered component
    // sum logIndel+logSub (= logL at T=1), so use makeTKFLogLikelihoodComponents.
    const comp = makeTKFLogLikelihoodComponents(params);

    const truthRng = seededRNG(truthSeed);
    const { tree, nodeName, rootNode } = randomBifurcatingTree(truthRng, nLeaves);
    const bk = Array.from(tree); const bl: BranchLengthMap = new Map();
    const dd = sampleUniformSimplex(truthRng, bk.length, 1.0); bk.forEach((k, i) => bl.set(k, dd[i]));
    const truth = SimulateHistory(truthRng, tree, bl, rootNode, nodeName, params);
    const truthC = comp(truth);
    const truthLL = truthC.logIndel + truthC.logSub;

    const rfTo = (a: History) =>
        robinsonFouldsDistance(a.tree, ROOT, a.nodeName.nodeToName, truth.tree, ROOT, truth.nodeName.nodeToName);

    const dispRng = seededRNG(truthSeed + dispSeed);
    const start = D === 0 ? truth : await displaceHistory(dispRng, truth, D, params, BAND);
    const startRF = rfTo(start), startAln = alignmentDistance(start, truth);
    const startC = comp(start);

    const header = `# ${nLeaves}-leaf D=${D} dispSeed=${dispSeed} mix=${mixName} band=${BAND} gpu=${gpuPolicy} subExp=${subExp} numIter=${numIter} maxWall=${maxWallSec}s chainSeed=${chainSeed}\n`
        + `# truth logL=${truthLL.toFixed(1)} (indel=${truthC.logIndel.toFixed(1)} sub=${truthC.logSub.toFixed(1)})\n`
        + `# start RF=${startRF} alnDist=${startAln.toFixed(3)} dLogL=${((startC.logIndel + startC.logSub) - truthLL).toFixed(1)} dIndel=${(startC.logIndel - truthC.logIndel).toFixed(1)} dSub=${(startC.logSub - truthC.logSub).toFixed(1)}\n`
        + `iter\telapsedSec\tRF\talnDist\tdLogL\tdIndel\tdSub\tcurLogL\n`;
    fs.writeFileSync(outFile, header);
    process.stdout.write(header);

    const t0 = Date.now();
    const cfg: MCMCConfig = {
        seed: chainSeed, numIterations: numIter, params, moveWeights: weights, subtreeExpansionProb: subExp,
        bandWidth: BAND, logScaleBound: 0.5, burnIn: 0, thinning: 1,
        alphabet: PROTEIN, maxBranchLength: 10, gpuPolicy, maxWallClockSeconds: maxWallSec,
        recordSampledHistories: false,
        onSample: (h, iter) => {
            if ((iter + 1) % track !== 0) return;
            const c = comp(h);
            const ll = c.logIndel + c.logSub; // = untempered logL components sum (≈ logL at T=1)
            const line = `${iter + 1}\t${((Date.now() - t0) / 1000).toFixed(0)}\t${rfTo(h)}\t${alignmentDistance(h, truth).toFixed(3)}`
                + `\t${(ll - truthLL).toFixed(1)}\t${(c.logIndel - truthC.logIndel).toFixed(1)}\t${(c.logSub - truthC.logSub).toFixed(1)}\t${ll.toFixed(1)}\n`;
            fs.appendFileSync(outFile, line);
        },
    };
    const res = await runMCMC(start, cfg);
    const acc = res.acceptanceCounts;
    const rate = (m: string) => (acc as any)[m]?.proposed ? `${((acc as any)[m].accepted / (acc as any)[m].proposed).toFixed(3)}(${(acc as any)[m].accepted}/${(acc as any)[m].proposed})` : '—';
    const elapsedSec = (Date.now() - t0) / 1000;
    const ess = effectiveSampleSize(res.logLikelihoods);
    const summary = `# DONE iters=${res.logLikelihoods.length} ESS=${ess.toFixed(1)} ESS/sec=${(ess / Math.max(elapsedSec, 1e-9)).toFixed(3)} wallHit=${res.wallClockHit} elapsed=${elapsedSec.toFixed(0)}s\n`
        + `# acc: ${['alignSubtree', 'alignBranch', 'alignNode', 'alignBranchFull', 'alignNodeFull', 'pruneGraftAlign', 'pruneGraft', 'nniAlign', 'nni', 'treeScale', 'branchSlide'].map(m => `${m}=${rate(m)}`).join(' ')}\n`
        + `# tierUsage: ${JSON.stringify(res.tierUsage)}\n`;
    fs.appendFileSync(outFile, summary);
    process.stdout.write(summary);
}

main().then(() => process.exit(0)).catch(e => { console.error(e); process.exit(1); });
