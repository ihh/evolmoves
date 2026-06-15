/**
 * Diverse-init multi-start vs one long chain, at EQUAL total compute.
 *
 * The move-free alternative to per-chain topology mixing: instead of one chain
 * that must traverse topology space, run K independent chains from diverse
 * starting topologies and POOL them.  Each displaced chain is seeded
 * independently (recovery-worker.ts: perturbRng = seedBase+100r+50+c), and the
 * perturbation is force-accepted PGA moves (displaceHistory) that change the
 * TOPOLOGY — so high initPerturbationMoves => K diverse starting trees.
 *
 * Equal total compute: numChains * maxWallClockSeconds is held constant.
 *   single        : 1 chain  * totalSec
 *   multistart-K  : K chains * (totalSec / K)   (K workers run concurrently)
 *
 * Metrics:
 *   pTopoDisp(pooled) — fraction of pooled displaced samples at the TRUE topology.
 *   P(find truth)     — fraction of replicates where the pool contains the truth
 *                       at all (pTopoDisp > 0); the recovery-reliability metric
 *                       that actually distinguishes multi-start (breadth) from a
 *                       single long chain (depth).
 *
 * The init-displacement sweep is the crux: too LOW => all K chains sit in the
 * same (warm-init-like) basin, no diversity gain; too HIGH => starts scatter so
 * far that none lands in the truth basin and each chain must mix back anyway
 * (the original problem).  If neither low nor high multi-start beats single,
 * parallel restarts do NOT fix topology freezing — it is intrinsic to the moves.
 *
 * Usage: tsx topo-multistart-compare.ts [fixture] [totalSec] [K] [seedBase] [R]
 */
import { runRecovery, RecoveryConfig } from './recovery';
import { FIXTURES } from './m3/design';
import { MCMCMoveWeights } from '../../mcmc-runner';

const fixtureName = process.argv[2] ?? 'F-holdout';
const totalSec = parseFloat(process.argv[3] ?? '1800');
const K = parseInt(process.argv[4] ?? '6', 10);
const seedBase = parseInt(process.argv[5] ?? '20260709', 10);
const R = parseInt(process.argv[6] ?? '5', 10);
const fx = FIXTURES[fixtureName];
if (!fx) { console.error(`unknown fixture ${fixtureName}; have ${Object.keys(FIXTURES).join(', ')}`); process.exit(1); }

const moveWeights: MCMCMoveWeights = {
    alignSubtree: 5, alignBranch: 3, alignNode: 3,
    pruneGraftAlign: 1, pruneGraft: 1, nniAlign: 2, nni: 2, treeScale: 2, branchSlide: 3,
};

function base(initPerturb: number): RecoveryConfig {
    return {
        name: '', R, nLeaves: fx.nLeaves, treeHeight: fx.treeHeight,
        lambda: fx.lambda, mu: fx.mu, r: fx.r, alphabet: 'protein',
        numIterations: 5_000_000, burnIn: 100, thinning: 10,
        moveWeights, subtreeExpansionProb: 0.5, bandWidth: 24, logScaleBound: 0.1,
        seedBase, initPerturbationMoves: initPerturb,
        maxBranchLength: Math.min(fx.maxBranchLength, 5), maxInternalSeqLenRatio: 1.3,
        gpuPolicy: 'neither',
    };
}

// Equal total compute = numChains * maxWallClockSeconds = totalSec.
// single uses a moderate displacement (6, the recovery default); the multistart
// arms sweep init-displacement low->high to find whether a diverse-coverage
// regime exists that beats a single long chain.
const perChain = Math.round(totalSec / K);
const configs: { label: string; cfg: RecoveryConfig }[] = [
    { label: `single (1 x ${totalSec}s, disp6)`,
      cfg: { ...base(6),  name: 'single',  numChains: 1, numDisplacedChains: 1, maxWallClockSeconds: totalSec } },
    { label: `multistart-${K} (disp6,  ${K} x ${perChain}s)`,
      cfg: { ...base(6),  name: 'ms6',  numChains: K, numDisplacedChains: K, maxWallClockSeconds: perChain } },
    { label: `multistart-${K} (disp15, ${K} x ${perChain}s)`,
      cfg: { ...base(15), name: 'ms15', numChains: K, numDisplacedChains: K, maxWallClockSeconds: perChain } },
    { label: `multistart-${K} (disp30, ${K} x ${perChain}s)`,
      cfg: { ...base(30), name: 'ms30', numChains: K, numDisplacedChains: K, maxWallClockSeconds: perChain } },
];

(async () => {
    console.log(`# diverse-init multi-start vs single — ${fixtureName} (n=${fx.nLeaves}, treeHeight ${fx.treeHeight}, L~${fx.meanLeafLen}), ` +
        `equal total compute ${totalSec}s, K=${K}, R=${R}, seed ${seedBase}`);
    const rows: string[] = [];
    rows.push(['config', 'pTopoDisp(pooled)', 'P(findTruth)', 'essLL', 'samp/chain', 'chains'].join('\t'));
    for (const { label, cfg } of configs) {
        process.stderr.write(`\n=== running ${label} ===\n`);
        try {
            const res = await runRecovery(cfg);
            const reps = res.replicates;
            const meanOf = (xs: number[]) => { const v = xs.filter(Number.isFinite); return v.length ? v.reduce((a, b) => a + b, 0) / v.length : NaN; };
            const dispVals = reps.map(r => r.pTruthTopologyDisplaced);
            const pTopo = meanOf(dispVals);
            const finite = dispVals.filter(Number.isFinite);
            const pFind = finite.length ? finite.filter(v => v > 0).length / finite.length : NaN;
            const ess = meanOf(reps.map(r => r.essLogLikelihood));
            const samp = meanOf(reps.map(r => r.nPostBurnInSamplesPerChain ?? NaN));
            const fmt = (x: number) => Number.isFinite(x) ? x.toFixed(3) : 'n/a';
            rows.push([label, fmt(pTopo), fmt(pFind), ess.toFixed(1), samp.toFixed(0), String(cfg.numChains)].join('\t'));
        } catch (e) {
            rows.push([label, 'ERR', (e as Error).message.slice(0, 50)].join('\t'));
        }
    }
    console.log('\n' + rows.join('\n'));
})();
