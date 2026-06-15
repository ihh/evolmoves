/**
 * #2: does ESJD auto-adjusting move-mix weights improve SINGLE-CHAIN topology
 * mixing?  Single chain only → no replica/tempering → no length runaway.
 *
 * single (fixed mix) vs single+adaptWeights, R replicate truths, equal wall.
 * Usage: tsx topo-mixing-adaptw.ts [fixture] [maxSec] [nChains] [seedBase] [R]
 */
import { runRecovery, RecoveryConfig } from './recovery';
import { FIXTURES } from './m3/design';
import { MCMCMoveWeights } from '../../mcmc-runner';

const fixtureName = process.argv[2] ?? 'F-big';
const maxSec = parseFloat(process.argv[3] ?? '75');
const nChains = parseInt(process.argv[4] ?? '2', 10);
const seedBase = parseInt(process.argv[5] ?? '20260612', 10);
const R = parseInt(process.argv[6] ?? '5', 10);
const fx = FIXTURES[fixtureName];
if (!fx) { console.error(`unknown fixture ${fixtureName}`); process.exit(1); }

const moveWeights: MCMCMoveWeights = {
    alignSubtree: 5, alignBranch: 3, alignNode: 3,
    pruneGraftAlign: 1, pruneGraft: 1, nniAlign: 2, nni: 2, treeScale: 2, branchSlide: 3,
};

function base(): RecoveryConfig {
    return {
        name: '', R, nLeaves: fx.nLeaves, treeHeight: fx.treeHeight,
        lambda: fx.lambda, mu: fx.mu, r: fx.r, alphabet: 'protein',
        numIterations: 5_000_000, burnIn: 200, thinning: 10,
        moveWeights, subtreeExpansionProb: 0.5, bandWidth: 24, logScaleBound: 0.1,
        seedBase, numChains: nChains, numDisplacedChains: nChains, initPerturbationMoves: 6,
        maxBranchLength: Math.min(fx.maxBranchLength, 5), maxInternalSeqLenRatio: 1.3,
        maxWallClockSeconds: maxSec, gpuPolicy: 'neither',
    };
}

const configs: { label: string; cfg: RecoveryConfig }[] = [
    { label: 'single (fixed mix)', cfg: { ...base(), name: 'single' } },
    { label: 'single + adaptWeights', cfg: { ...base(), name: 'singleAW', adaptMoveWeights: true } },
];

(async () => {
    console.log(`# single-chain adaptive-weights — fixture ${fixtureName} (n=${fx.nLeaves}), ` +
        `equal wall ${maxSec}s/chain, ${nChains} displaced chains, R=${R}`);
    const rows: string[] = [['config', 'pTopoDisp', 'rHatTopo', 'essLL', 'samp/chain'].join('\t')];
    for (const { label, cfg } of configs) {
        process.stderr.write(`\n=== running ${label} ===\n`);
        try {
            const reps = (await runRecovery(cfg)).replicates;
            const meanOf = (xs: number[]) => { const v = xs.filter(Number.isFinite); return v.length ? v.reduce((a, b) => a + b, 0) / v.length : NaN; };
            const fmt = (x: number) => Number.isFinite(x) ? x.toFixed(3) : 'n/a';
            const pTopoAll = reps.map(r => r.pTruthTopologyDisplaced);
            rows.push([
                label,
                `${fmt(meanOf(pTopoAll))} [${pTopoAll.map(x => (x ?? NaN).toFixed(2)).join(',')}]`,
                fmt(meanOf(reps.map(r => r.rHatTruthTopoIndicator))),
                meanOf(reps.map(r => r.essLogLikelihood)).toFixed(1),
                meanOf(reps.map(r => r.nPostBurnInSamplesPerChain ?? NaN)).toFixed(0),
            ].join('\t'));
        } catch (e) {
            rows.push([label, 'ERR', (e as Error).message.slice(0, 60)].join('\t'));
        }
    }
    console.log('\n' + rows.join('\n'));
})();
