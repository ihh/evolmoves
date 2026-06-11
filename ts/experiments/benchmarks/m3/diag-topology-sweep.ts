/**
 * Parameterized topology-mixing sweep.  Runs ONE named experiment (a move mix
 * +/- a temperature ladder) on the 5-PGA-displaced 12-leaf F-holdout instance
 * and reports per-move acceptance + RF-to-truth recovery + distinct topologies.
 * These are mixing diagnostics (not timing), so many run concurrently.
 *
 *   npx tsx ts/experiments/benchmarks/m3/diag-topology-sweep.ts <expName> [numIter]
 */
import { sampleUniformSimplex } from '../../../mathutil';
import { BranchLengthMap } from '../../../tree';
import { History } from '../../../history';
import { SimulateHistory } from '../../../simulator';
import { seededRNG } from '../../../rng';
import { robinsonFouldsDistance } from '../../../diagnostics';
import { runMCMC, MCMCConfig } from '../../../mcmc-runner';
import { runReplicaMCMC, ReplicaMCMCAsyncConfig } from '../../../replica-mcmc';
import { makeTKFLogLikelihoodComponents } from '../../../mcmc';

const PROTEIN = 'arndcqeghilkmfpstwyv'.split('');
const ROOT = 2 * 12 - 2;
const DENSE = [1, 1.25, 1.5, 1.75, 2.0];
type W = MCMCConfig['moveWeights'];
const LEAN: W = { alignSubtree: 0.5, pruneGraftAlign: 0.5, pruneGraft: 0.5, treeScale: 1.0, branchSlide: 0.5 };

interface Exp {
    weights: W; subExp: number;
    init?: 'truth' | 'displaced';
    initMoves?: number;       // # force-accepted PGA moves for the displaced start (default 5)
    bandWidth?: number;
    temperatures?: { sub: number[]; indel: number[] }; swapInterval?: number;
    rungConcurrency?: number; maxIntLenRatio?: number;
}
const EXPERIMENTS: Record<string, Exp> = {
    baseline:     { weights: LEAN, subExp: 0.2 },
    nni:          { weights: { ...LEAN, nniAlign: 2, nni: 2 }, subExp: 0.2 },
    // Production config (this work): B's alignBranchFull alignment workhorse + the validated NNI
    // topology fix + SPR.  The combined-config 12-leaf topology-recovery confirmation.
    prod:         { weights: { alignSubtree: 0, alignBranch: 0, alignBranchFull: 4, alignNode: 0.5, pruneGraftAlign: 1, pruneGraft: 1, nniAlign: 2, nni: 2, treeScale: 1, branchSlide: 0.5 }, subExp: 0.2 },
    nniInstead:   { weights: { alignSubtree: 0.5, pruneGraftAlign: 0, pruneGraft: 0, nniAlign: 2, nni: 2, treeScale: 1.0, branchSlide: 0.5 }, subExp: 0.2 },
    singleBranch: { weights: { ...LEAN, alignSubtree: 3 }, subExp: 0.0 },
    mildSubTemper:  { weights: LEAN, subExp: 0.2, temperatures: { sub: DENSE, indel: DENSE.map(() => 1) }, swapInterval: 50, rungConcurrency: 5 },
    mildModelwide:  { weights: LEAN, subExp: 0.2, temperatures: { sub: DENSE, indel: DENSE }, swapInterval: 50, rungConcurrency: 5, maxIntLenRatio: 1.5 },
    nniTemper:      { weights: { ...LEAN, nniAlign: 2, nni: 2 }, subExp: 0.2, temperatures: { sub: DENSE, indel: DENSE.map(() => 1) }, swapInterval: 50, rungConcurrency: 5 },
    // Batch 2: confirm + strengthen NNI
    nniHeavy:     { weights: { ...LEAN, nniAlign: 6, nni: 6 }, subExp: 0.2 },
    nniTruth:     { weights: { ...LEAN, nniAlign: 2, nni: 2 }, subExp: 0.2, init: 'truth' },
    baselineTruth:{ weights: LEAN, subExp: 0.2, init: 'truth' },
    // Batch 3: NNI-weight optimum (nni=weight 2 is the reference)
    nniW1:        { weights: { ...LEAN, nniAlign: 1, nni: 1 }, subExp: 0.2 },
    nniW3:        { weights: { ...LEAN, nniAlign: 3, nni: 3 }, subExp: 0.2 },
    nniW4:        { weights: { ...LEAN, nniAlign: 4, nni: 4 }, subExp: 0.2 },
    // Batch 5: is alignment recovery the blocker? heavy realignment + NNI
    alignHeavyNni:{ weights: { ...LEAN, alignSubtree: 6, nniAlign: 2, nni: 2 }, subExp: 0.2 },
    // higher subExp (bigger realignment subtrees) — does a less-local realign climb the 790-nat gap?
    bigSubNni:    { weights: { ...LEAN, alignSubtree: 4, nniAlign: 2, nni: 2 }, subExp: 0.7 },
    // Batch 6: BAND WIDTH — is the narrow band=24 the alignment-recovery trap?
    nniBand64:    { weights: { ...LEAN, nniAlign: 2, nni: 2 }, subExp: 0.2, bandWidth: 64 },
    nniBand128:   { weights: { ...LEAN, nniAlign: 2, nni: 2 }, subExp: 0.2, bandWidth: 128 },
    nniFull:      { weights: { ...LEAN, nniAlign: 2, nni: 2 }, subExp: 0.2, bandWidth: Infinity },
    // Batch 7: displacement severity — is the harsh 5-PGA start the artifact?
    nniDisp1:     { weights: { ...LEAN, nniAlign: 2, nni: 2 }, subExp: 0.2, initMoves: 1 },
    nniDisp2:     { weights: { ...LEAN, nniAlign: 2, nni: 2 }, subExp: 0.2, initMoves: 2 },
    nniDisp3:     { weights: { ...LEAN, nniAlign: 2, nni: 2 }, subExp: 0.2, initMoves: 3 },
};

function rfTo(a: History, b: History): number {
    return robinsonFouldsDistance(a.tree, ROOT, a.nodeName.nodeToName, b.tree, ROOT, b.nodeName.nodeToName);
}

async function main() {
    const name = process.argv[2];
    const numIter = Number(process.argv[3] ?? 5000);
    const exp = EXPERIMENTS[name];
    if (!exp) { console.error(`unknown exp '${name}'. known: ${Object.keys(EXPERIMENTS).join(', ')}`); process.exit(1); }

    const { buildProteinTkfParams, randomBifurcatingTree, displaceHistory } = await import('../recovery');
    const params = buildProteinTkfParams(0.475, 0.5, 0.90);
    const truthRng = seededRNG(20260611);
    const { tree, nodeName, rootNode } = randomBifurcatingTree(truthRng, 12);
    const bk = Array.from(tree); const bl: BranchLengthMap = new Map();
    const d = sampleUniformSimplex(truthRng, bk.length, 1.0); bk.forEach((k, i) => bl.set(k, d[i]));
    const truth = SimulateHistory(truthRng, tree, bl, rootNode, nodeName, params);
    const dispRng = seededRNG(20260611 + 52);
    const displaced = await displaceHistory(dispRng, truth, exp.initMoves ?? 5, params, 24);
    const start = exp.init === 'truth' ? truth : displaced;
    const initRF = rfTo(start, truth);
    console.log(`# EXP ${name}: weights=${JSON.stringify(exp.weights)} subExp=${exp.subExp} init=${exp.init ?? 'displaced'}${exp.temperatures ? ` T_sub=[${exp.temperatures.sub}] T_indel=[${exp.temperatures.indel}]` : ''}`);
    console.log(`# 12-leaf init RF-to-truth=${initRF}, numIter=${numIter}`);

    const common = {
        seed: 20260611 + (Number(process.argv[4]) || 77), numIterations: numIter, params, moveWeights: exp.weights, subtreeExpansionProb: exp.subExp,
        bandWidth: exp.bandWidth ?? 24, logScaleBound: 0.5, burnIn: Math.floor(numIter * 0.2), thinning: 25,
        alphabet: PROTEIN, maxBranchLength: 10, gpuPolicy: 'neither' as const, maxWallClockSeconds: 3600,
    };

    let samples: History[]; let acc: any;
    if (exp.temperatures) {
        const cfg: ReplicaMCMCAsyncConfig = {
            ...common, temperatures: exp.temperatures, swapInterval: exp.swapInterval!,
            rungConcurrency: exp.rungConcurrency, maxInternalSeqLenRatio: exp.maxIntLenRatio,
        };
        const res = await runReplicaMCMC(start, cfg);
        samples = res.coldResult.sampledHistories; acc = res.coldResult.acceptanceCounts;
        console.log(`# swap accept: ${res.swapStats.map((s: any) => `${s.accepted ?? '?'}/${s.proposed ?? '?'}`).join(' ')}`);
    } else {
        const res = await runMCMC(start, common as MCMCConfig);
        samples = res.sampledHistories; acc = res.acceptanceCounts;
    }

    // Per-move acceptance.
    const rate = (m: string) => acc[m] && acc[m].proposed ? `${(acc[m].accepted / acc[m].proposed).toFixed(3)} (${acc[m].accepted}/${acc[m].proposed})` : '—';
    console.log('## acceptance:', ['alignSubtree', 'pruneGraftAlign', 'pruneGraft', 'nniAlign', 'nni', 'treeScale', 'branchSlide'].map(m => `${m}=${rate(m)}`).join('  '));

    // Topology recovery.
    const reps: History[] = []; let atTruth = 0, near = 0; const rfs: number[] = [];
    for (const s of samples) {
        const r = rfTo(s, truth); rfs.push(r); if (r === 0) atTruth++; if (r <= 2) near++;
        if (!reps.some(rep => rfTo(s, rep) === 0)) reps.push(s);
    }
    const mean = rfs.reduce((a, b) => a + b, 0) / Math.max(1, rfs.length);
    console.log(`## RECOVERY  initRF=${initRF}  min=${Math.min(...rfs)}  mean=${mean.toFixed(1)}  final=${rfs[rfs.length - 1]}  frac@truth=${(atTruth / samples.length).toFixed(3)}  frac@RF<=2=${(near / samples.length).toFixed(3)}  distinctTopos=${reps.length}/${samples.length}`);

    // Is the generating truth actually the posterior mode?  If the sampled
    // histories have HIGHER logL than the truth, "frac@truth" is the wrong
    // yardstick — the chain is correctly leaving a sub-optimal truth.
    // makeTKFLogLikelihood is async; use the sync component sum logIndel+logSub
    // (= logL at T=1) so these scalar comparisons stay synchronous.
    const comp = makeTKFLogLikelihoodComponents(params);
    const llOf = (h: History) => { const c = comp(h); return c.logIndel + c.logSub; };
    const truthLL = llOf(truth);
    const lls = samples.map(s => llOf(s));
    const meanLL = lls.reduce((a, b) => a + b, 0) / lls.length;
    const fracAbove = lls.filter(l => l > truthLL).length / lls.length;
    // logL among the post-burn-in samples AT the truth topology (rf==0), if any:
    const atTruthLLs = samples.filter(s => rfTo(s, truth) === 0).map(s => llOf(s));
    const truthTopoMeanLL = atTruthLLs.length ? (atTruthLLs.reduce((a, b) => a + b, 0) / atTruthLLs.length) : NaN;
    console.log(`## LOGL  truth(init)=${truthLL.toFixed(1)}  samples: mean=${meanLL.toFixed(1)} min=${Math.min(...lls).toFixed(1)} max=${Math.max(...lls).toFixed(1)}  frac(sample logL > truth logL)=${fracAbove.toFixed(3)}  meanLL@truth-topo=${truthTopoMeanLL.toFixed(1)}`);
}

main().then(() => process.exit(0)).catch(e => { console.error(e); process.exit(1); });
