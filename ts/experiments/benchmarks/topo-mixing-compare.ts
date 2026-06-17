/**
 * Topology-mixing comparison: single chain vs replica vs replica+adaptive ladder
 * vs replica+adaptive ladder+adaptive move weights, at EQUAL WALL-CLOCK, on a
 * hard displaced-init fixture.
 *
 * Reuses the recovery harness (manifold-correct: branch lengths drawn from the
 * sum-preserving uniform simplex), which forwards the adaptive knobs to
 * runReplicaMCMC.  Metric of interest: pTruthTopologyDisplaced (does a chain
 * displaced from the truth find its way back to the true topology) +
 * rHatTruthTopoIndicator (do independent chains agree) + swap acceptance.
 *
 * Usage: tsx topo-mixing-compare.ts [fixture] [maxSec] [hotTemp] [nChains] [seedBase]
 */
import { runRecovery, RecoveryConfig } from './recovery';
import { FIXTURES } from './m3/design';
import { MCMCMoveWeights } from '../../mcmc-runner';

const fixtureName = process.argv[2] ?? 'F-holdout';
const maxSec = parseFloat(process.argv[3] ?? '120');
const hotTemp = parseFloat(process.argv[4] ?? '4');
const nChains = parseInt(process.argv[5] ?? '2', 10);
const seedBase = parseInt(process.argv[6] ?? '20260614', 10);
const R = parseInt(process.argv[7] ?? '1', 10);   // replicates (truths) — R=1 is a NOISY probe; use R≥5 for signal
const nRungs = parseInt(process.argv[8] ?? '6', 10);   // ladder rung count — protein-scale needs >3 for ~25% swaps
const nConfigs = parseInt(process.argv[9] ?? '99', 10);   // limit to first N configs (1 = single-chain only probe)
// 0a — when set, floor the ladder-adaptation gain on the adaptLadder configs so
// the ladder keeps tracking the EQUILIBRIUM swap rate (fixes swap collapse).
const ladderGainFloor = process.env.LADDER_GAIN_FLOOR ? parseFloat(process.env.LADDER_GAIN_FLOOR) : undefined;
const fx = FIXTURES[fixtureName];
if (!fx) { console.error(`unknown fixture ${fixtureName}; have ${Object.keys(FIXTURES).join(', ')}`); process.exit(1); }

// CLI default move mix (NNI on — the topology-mixing fix).
const moveWeights: MCMCMoveWeights = {
    alignSubtree: 5, alignBranch: 3, alignNode: 3,
    pruneGraftAlign: 1, pruneGraft: 1, nniAlign: 2, nni: 2, treeScale: 2, branchSlide: 3,
};
// model-wide geometric ladder 1..hotTemp over nRungs points (Real[] form,
// required by adaptLadder).  Denser than the old 3-rung [1,√T,T]: at protein
// scale the adjacent-rung LL gaps need >3 rungs to reach ~25% swap acceptance
// (the 3-rung 1→4 ladder swapped only 0-9%, hottest swap 0% = decoupled rung).
const ladder = Array.from({ length: nRungs }, (_, i) => Math.pow(hotTemp, i / (nRungs - 1)));

function base(): RecoveryConfig {
    return {
        name: '', R, nLeaves: fx.nLeaves, treeHeight: fx.treeHeight,
        lambda: fx.lambda, mu: fx.mu, r: fx.r, alphabet: 'protein',
        // burnIn 100 (was 200): a 6-rung ladder does ~6x the work/iter, so a
        // large fixed burn-in starves the recorded portion of an equal-wall-clock
        // replica run (the 60s/6-rung probe recorded ZERO post-burn-in samples).
        // 100 keeps every config above the non-NaN threshold; same for all configs.
        numIterations: 5_000_000, burnIn: 100, thinning: 10,
        moveWeights, subtreeExpansionProb: 0.5, bandWidth: 24, logScaleBound: 0.1,
        seedBase, numChains: nChains, numDisplacedChains: nChains, initPerturbationMoves: 6,
        // TIGHT internal-length cap bounds the per-block DP so model-wide
        // tempering can't run sequence lengths away (which would let a single
        // hot-rung block blow past the wall cap).
        maxBranchLength: Math.min(fx.maxBranchLength, 5), maxInternalSeqLenRatio: 1.3,
        maxWallClockSeconds: maxSec, gpuPolicy: 'neither',
    };
}
// sub-only ladder ({sub, indel}) — tempers substitution only, NO indel/length
// runaway (the M3-validated safe form).  Model-wide [Real[]] is required by
// adaptLadder; we pair it with the tight length cap above.
const subOnly = { sub: [...ladder], indel: ladder.map(() => 1) };

// gibbsSPR move mixes (single chain).  `gSPRadd` keeps the baseline topology moves
// and ADDS gibbsSPR; `gSPRtopo` makes gibbsSPR the SOLE topology mover (drops the
// single-shot SPRA/SPR/NNIA/NNI it is meant to replace).  Alignment + branch-length
// moves are unchanged so the comparison isolates the topology kernel.
const mwGibbsAdd: MCMCMoveWeights = { ...moveWeights, gibbsSpr: 2 };
const mwGibbsTopo: MCMCMoveWeights = {
    alignSubtree: 5, alignBranch: 3, alignNode: 3,
    pruneGraftAlign: 0, pruneGraft: 0, nniAlign: 0, nni: 0,
    gibbsSpr: 2, treeScale: 2, branchSlide: 3,
};

// SlideNode-family move mixes (\secref{slidenode}).  `*Add` keeps the baseline
// topology moves and ADDS the new local mover; `*Topo` makes the new mover the
// SOLE topology mover (drops the single-shot SPRA/SPR/NNIA/NNI).  Alignment +
// branch-length moves are unchanged so the comparison isolates the topology kernel.
const mwSlideNodeAlignAdd: MCMCMoveWeights = { ...moveWeights, slideNodeAlign: 2 };
const mwSlicedSlideAlignAdd: MCMCMoveWeights = { ...moveWeights, slicedSlideNodeAlign: 2 };
const mwSlicedSlideAlignTopo: MCMCMoveWeights = {
    alignSubtree: 5, alignBranch: 3, alignNode: 3,
    pruneGraftAlign: 0, pruneGraft: 0, nniAlign: 0, nni: 0,
    slicedSlideNodeAlign: 2, treeScale: 2, branchSlide: 3,
};
const mwSlicedSlideAdd: MCMCMoveWeights = { ...moveWeights, slicedSlideNode: 2 };
// reach-d locality for the SlideNode family (12-leaf T' has ~21 branches; reach 3
// is a genuine local ball, vs reach=∞ which makes slicedSlideNodeAlign == gibbsSPR).
const localReach = { slideReach: 3, slideDecay: 0.5 };

const configs: { label: string; cfg: RecoveryConfig }[] = [
    { label: 'single', cfg: { ...base(), name: 'single' } },
    { label: 'single+gibbsSPR(added)', cfg: { ...base(), name: 'gSPRadd', moveWeights: mwGibbsAdd } },
    { label: 'single+gibbsSPR(sole topo mover)', cfg: { ...base(), name: 'gSPRtopo', moveWeights: mwGibbsTopo } },
    { label: 'single+slideNodeAlign(local,added)', cfg: { ...base(), ...localReach, name: 'slideNAadd', moveWeights: mwSlideNodeAlignAdd } },
    { label: 'single+slicedSlideNodeAlign(reach3,added)', cfg: { ...base(), ...localReach, name: 'sSlideNAadd', moveWeights: mwSlicedSlideAlignAdd } },
    { label: 'single+slicedSlideNodeAlign(reach3,sole topo)', cfg: { ...base(), ...localReach, name: 'sSlideNAtopo', moveWeights: mwSlicedSlideAlignTopo } },
    { label: 'single+slicedSlideNode(fixed-MSA,added)', cfg: { ...base(), ...localReach, name: 'sSlideNadd', moveWeights: mwSlicedSlideAdd } },
    { label: 'replica(sub-only)', cfg: { ...base(), name: 'replicaSO', temperatures: subOnly, swapInterval: 20 } },
    { label: 'replica+adaptLadder(model-wide,indel0.3)', cfg: { ...base(), name: 'replicaAL', temperatures: [...ladder], swapInterval: 20, adaptLadder: true, ladderAdaptInterval: 4, indelTemperFraction: 0.3, ladderAdaptGainFloor: ladderGainFloor } },
    { label: 'replica+adaptLadder+adaptWeights', cfg: { ...base(), name: 'replicaALW', temperatures: [...ladder], swapInterval: 20, adaptLadder: true, ladderAdaptInterval: 4, adaptMoveWeights: true, indelTemperFraction: 0.3 } },
];

(async () => {
    console.log(`# topology-mixing comparison — fixture ${fixtureName} (n=${fx.nLeaves}, treeHeight ${fx.treeHeight}, L~${fx.meanLeafLen}), ` +
        `equal wall ${maxSec}s/chain, ${nChains} displaced chains, ladder [${ladder.map(t => t.toFixed(2)).join(', ')}]`);
    const rows: string[] = [];
    rows.push(['config', 'pTopoDisp', 'topoChg', 'rfStep', 'rHatTopo', 'essLL', 'samp/chain', 'swapAcc'].join('\t'));
    // CONFIGS env (comma-sep cfg.name, e.g. "single,replicaAL") selects a subset;
    // else first nConfigs.  Names: single, replicaSO, replicaAL, replicaALW.
    const selectedConfigs = process.env.CONFIGS
        ? process.env.CONFIGS.split(',').map(s => s.trim()).flatMap(nm => configs.filter(c => c.cfg.name === nm))
        : configs.slice(0, nConfigs);
    for (const { label, cfg } of selectedConfigs) {
        process.stderr.write(`\n=== running ${label} ===\n`);
        try {
            const res = await runRecovery(cfg);
            const reps = res.replicates;
            const meanOf = (xs: number[]) => { const v = xs.filter(Number.isFinite); return v.length ? v.reduce((a, b) => a + b, 0) / v.length : NaN; };
            const fmt = (x: number) => Number.isFinite(x) ? x.toFixed(3) : 'n/a';
            const pTopo = meanOf(reps.map(r => r.pTruthTopologyDisplaced));
            const tcr = meanOf(reps.map(r => r.topoChangeRate));
            const rfStep = meanOf(reps.map(r => r.meanRFstep));
            const rHat = meanOf(reps.map(r => r.rHatTruthTopoIndicator));
            const ess = meanOf(reps.map(r => r.essLogLikelihood));
            const samp = meanOf(reps.map(r => r.nPostBurnInSamplesPerChain ?? NaN));
            const last = reps[reps.length - 1];
            const swap = (last.swapStatsAvg && last.swapStatsAvg.length > 0)
                ? last.swapStatsAvg.map(s => `${s.pair}↔${s.pair + 1}:${(100 * s.meanRate).toFixed(0)}%`).join(' ')
                : '-';
            rows.push([label, fmt(pTopo), fmt(tcr), fmt(rfStep), fmt(rHat), ess.toFixed(1), samp.toFixed(0), swap].join('\t'));
        } catch (e) {
            rows.push([label, 'ERR', (e as Error).message.slice(0, 50)].join('\t'));
        }
    }
    console.log('\n' + rows.join('\n'));
})();
