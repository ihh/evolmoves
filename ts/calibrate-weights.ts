/**
 * Move-weight calibration — tune a FIXED (state-independent) move-class weighting by TOPOLOGY ESS
 * (long-term mixing).
 *
 * Motivation.  A state-INDEPENDENT policy that tunes the move-class mixture IS adaptive operator
 * weighting, and on the move-type axis it matches the best learned (neural) policy we could train
 * (see `doc/findings/nn-movetype-kernel-2026-07-11.md`).  This module productizes that result: it
 * runs pilot chains over a grid of the cross-class TOPOLOGY weight (`w_i = C_class · m_i`; the
 * topology-vs-alignment share is the lever the built-in `--adapt-weights` leaves fixed) and picks
 * the value that maximizes TOPOLOGY TRACE-ESS.
 *
 * Why ESS and not ESJD.  ESJD (expected squared jumped distance) is a LOCAL, one-step quantity and
 * is the right objective for tuning a STEP SIZE (bigger steps trade off against acceptance ⇒ an
 * interior optimum — the optimal-acceptance-rate theory behind BEAST's step-size auto-tuning).  It
 * is the WRONG objective for tuning a WEIGHT/frequency: raising the topology weight raises the raw
 * RF churn almost linearly until alignment is starved, so maximizing topology ESJD ≈ "propose
 * topology as often as possible" — not long-term mixing (Run-5 of the findings: ESJD rose
 * monotonically while topo-ESS stayed flat).  ESS is the GLOBAL quantity you care about (it
 * integrates autocorrelation over all lags) and it is SELF-BALANCING for weights: over-weighting
 * topology starves alignment ⇒ realignment-dependent topology moves reject ⇒ the RF trace stops
 * decorrelating ⇒ topology-ESS DROPS.  So topology-ESS has a genuine interior optimum in the
 * cross-class weight, and it already encodes "topology can't mix without alignment mixing".  ESS is
 * a post-hoc trace statistic (never an ONLINE target), so this is an OFFLINE calibrator; pilots must
 * be long enough that topo-ESS is resolvable (~50+), not the ~5–12 of a 1000-iter chain.  ESJD and
 * acceptance are reported as diagnostics.
 *
 * Two fixture sources, both reduced to a warm-start (BioNJ) starting {@link History} so topology has
 * genuine room to move (starting AT the truth/mode freezes topology — the setup bug the findings
 * caught): a REFERENCE alignment ({@link referenceFixture}) or a forward-simulated one
 * ({@link simulateFixture}, random tree → {@link SimulateHistory} → BioNJ warm-start of the simulated
 * leaves).
 */
import { History, BuildMSA } from './history';
import { NodeNameMap } from './msa';
import { TKF92Params } from './tkf';
import { Alphabet } from './sequence';
import { Real, Integer, RandomNumberGenerator, Util } from './mathutil';
import { Tree, Node, BranchKey, BranchLengthMap, makeBranchKey, GetTreeNodes } from './tree';
import { runMCMC, MCMCConfig, MCMCMoveWeights, TOPOLOGY_MOVES } from './mcmc-runner';
import { MoveClass } from './moves/move-descriptor';
import { computeWindowedMSD } from './nn-reward';
import { topologyTraceESSGuarded } from './diagnostics';
import { SimulateHistory } from './simulator';
import { bionjHistoryFromAlignedMSA } from './fsa/bionj-history';
import { mersenneTwisterRNG } from './rng';

/** A ready-to-run calibration fixture: a warm-start start state + its model. */
export interface CalibFixture {
    name: string;
    h0: History;
    params: TKF92Params;
    alphabet: Alphabet;
}

/** The within-class move mix used by the pilot chains.  A protein-realistic default set that
 *  populates ALL three movable classes (alignment / topology / branchLength) so the cross-class
 *  topology lever is meaningful.  Overridable so the CLI can calibrate the SAME mix the user runs. */
export const DEFAULT_PILOT_MOVE_WEIGHTS: MCMCMoveWeights = {
    alignSubtree: 1,
    alignBranch: 3,
    alignNode: 3,
    pruneGraftAlign: 1,
    pruneGraft: 0,
    nni: 1,
    branchSlide: 1,
    treeScale: 1,
};

export interface CalibrateOptions {
    /** Cross-class TOPOLOGY weights (`C_topology`) to try; default `[1, 1.5, 2, 3, 4, 6]`.
     *  Widen if the optimum lands at the top edge (a warning is emitted). */
    topologyGrid?: number[];
    /** Base within-class mix `m_i`; default {@link DEFAULT_PILOT_MOVE_WEIGHTS}. */
    moveWeights?: MCMCMoveWeights;
    /** Pilot chain length (iterations); default 20000 — long enough for topo-ESS to be resolvable
     *  (~50+), not the ~5–12 of a 1000-iter chain. */
    iterations?: Integer;
    /** Fraction of iterations discarded as burn-in; default 0.2. */
    burnInFrac?: number;
    /** Thinning of retained samples; default 1. */
    thinning?: Integer;
    /** Paired-seed replicate chains per fixture (variance reduction); default 3. */
    reps?: Integer;
    /** Backward window for the ESJD DIAGNOSTIC's squared-displacement average; default 8. */
    window?: Integer;
    /** Base seed (paired ACROSS grid points for a given fixture+rep); default 20260712. */
    seed?: Integer;
    /** Alignment envelope band; default Infinity (no band — divergent topology moves stay reachable). */
    bandWidth?: number;
    /** Progress sink; default no-op. */
    log?: (msg: string) => void;
}

/** One grid point's averaged pilot outcome. */
export interface CalibGridPoint {
    /** The cross-class topology weight tried. */
    topologyWeight: number;
    /** The OBJECTIVE: mean topology trace-ESS (RF-distance ESS), averaged over fixtures × reps. */
    topoESS: number;
    /** Diagnostic: mean windowed squared RF jump (topology ESJD). */
    topoESJD: number;
    /** Diagnostic: fraction of topology-class proposals accepted. */
    topoAccept: number;
    /** Diagnostic: mean fraction of pilot chains whose topology was frozen (≤1 distinct tree). A high
     *  value means topo-ESS is unreliable here (nothing moved) — widen divergence / lengthen pilots. */
    frozenFrac: number;
}

export interface CalibrationResult {
    /** Grid points, best objective first. */
    ranked: CalibGridPoint[];
    /** The topology-ESS-maximizing grid point. */
    best: CalibGridPoint;
    /** The calibrated cross-class weights (`{ topology: best.topologyWeight }`). */
    classWeights: Partial<Record<MoveClass, number>>;
    /** The within-class mix the pilots used (echoed for the emitted artifact). */
    moveWeights: MCMCMoveWeights;
    /** Whether the optimum sat at the top edge of the grid (⇒ widen and re-run). */
    optimumAtEdge: boolean;
    fixtures: string[];
    iterations: Integer;
    reps: Integer;
}

/** Sum accepted / proposed over every TOPOLOGY-class move present in the acceptance counts. */
function topologyAcceptance(counts: Record<string, { accepted: number; proposed: number }>): { accepted: number; proposed: number } {
    let accepted = 0, proposed = 0;
    for (const mt of TOPOLOGY_MOVES) {
        const c = (counts as Record<string, { accepted: number; proposed: number }>)[mt];
        if (c) { accepted += c.accepted; proposed += c.proposed; }
    }
    return { accepted, proposed };
}

/**
 * Calibrate the cross-class topology weight by topology ESJD across a set of fixtures.
 * Pure w.r.t. its inputs (deterministic in `seed`); GPU-agnostic (ESJD is wall-clock-free).
 */
export async function calibrateWeights(
    fixtures: CalibFixture[], opts: CalibrateOptions = {},
): Promise<CalibrationResult> {
    if (fixtures.length === 0) throw new Error('calibrateWeights: need at least one fixture');
    const grid = opts.topologyGrid ?? [1, 1.5, 2, 3, 4, 6];
    if (grid.length === 0) throw new Error('calibrateWeights: topologyGrid is empty');
    const moveWeights = opts.moveWeights ?? DEFAULT_PILOT_MOVE_WEIGHTS;
    const iterations = opts.iterations ?? 20000;
    const burnIn = Math.floor(iterations * (opts.burnInFrac ?? 0.2));
    const thinning = opts.thinning ?? 1;
    const reps = opts.reps ?? 3;
    const window = opts.window ?? 8;
    const seed0 = opts.seed ?? 20260712;
    const bandWidth = opts.bandWidth ?? Infinity;
    const log = opts.log ?? (() => { });

    const ranked: CalibGridPoint[] = [];
    for (const g of grid) {
        let esjdSum = 0, essSum = 0, accAcc = 0, accProp = 0, frozenSum = 0, n = 0;
        for (let fi = 0; fi < fixtures.length; fi++) {
            const f = fixtures[fi];
            for (let rep = 0; rep < reps; rep++) {
                // Seed is PAIRED across grid points (same fixture+rep ⇒ same seed) so the grid
                // comparison is variance-reduced.
                const seed = seed0 + fi * 100000 + rep * 1000;
                const config: MCMCConfig = {
                    seed, numIterations: iterations,
                    params: f.params,
                    priorTerms: [],
                    moveWeights,
                    classWeights: { topology: g },
                    bandWidth: bandWidth as unknown as Integer,
                    subtreeExpansionProb: 0.6,
                    thinning, burnIn,
                    logScaleBound: 0.1,
                    recordSampledHistories: true,
                };
                const result = await runMCMC(f.h0, config);
                const samples = result.sampledHistories;
                const rfSq = samples.length >= 2 ? computeWindowedMSD(samples, { weights: [1, 0, 0], window }).rfSq : [];
                const esjd = rfSq.length ? rfSq.reduce((a, b) => a + b, 0) / rfSq.length : 0;
                const { ess, frozen } = topologyTraceESSGuarded(samples);
                // A FROZEN trace (≤1 distinct topology) has a spuriously HIGH trace-ESS (constant
                // RF ⇒ no autocorrelation signal); its true effective topology-sample count is ~0
                // (it never moved).  Score it 0 so a stuck grid point can never win the objective.
                const essVal = frozen ? 0 : ess;
                const acc = topologyAcceptance(result.acceptanceCounts as unknown as Record<string, { accepted: number; proposed: number }>);
                esjdSum += esjd; essSum += essVal; frozenSum += frozen ? 1 : 0;
                accAcc += acc.accepted; accProp += acc.proposed; n++;
            }
        }
        const point: CalibGridPoint = {
            topologyWeight: g,
            topoESS: essSum / n,
            topoESJD: esjdSum / n,
            topoAccept: accProp > 0 ? accAcc / accProp : 0,
            frozenFrac: frozenSum / n,
        };
        ranked.push(point);
        log(`  C_topology=${g.toFixed(2)}  topoESS=${point.topoESS.toFixed(1)}  (esjd=${point.topoESJD.toFixed(3)}  accept=${(point.topoAccept * 100).toFixed(1)}%  frozen=${(point.frozenFrac * 100).toFixed(0)}%)\n`);
    }

    // Objective = topology trace-ESS (long-term mixing).  ESJD/accept are diagnostics only.
    ranked.sort((a, b) => b.topoESS - a.topoESS);
    const best = ranked[0];
    const gridMax = Math.max(...grid);
    const optimumAtEdge = best.topologyWeight === gridMax && grid.length > 1;
    if (optimumAtEdge) log(`  [warn] optimum at grid edge (C_topology=${gridMax}); widen --grid to confirm the peak.\n`);
    return {
        ranked, best,
        classWeights: { topology: best.topologyWeight },
        moveWeights,
        optimumAtEdge,
        fixtures: fixtures.map(f => f.name),
        iterations, reps,
    };
}

// ---------------------------------------------------------------------------------------------
// Fixture builders
// ---------------------------------------------------------------------------------------------

/** Extract `Qsub` (dense matrix as `number[][]`) + `pi` (equilibrium) from a model's substitution
 *  matrix — the shape {@link bionjHistoryFromAlignedMSA}'s distance step consumes. */
function subMatrixAndEqm(params: TKF92Params): { Qsub: Real[][]; pi: Real[] } {
    const dense = params.sub.getRepresentativeDense();
    const A = dense.getSize();
    const m = dense.getMatrix();
    const Qsub: Real[][] = Array.from({ length: A }, (_, i) =>
        Array.from({ length: A }, (_, j) => m.get([i, j]) as Real));
    return { Qsub, pi: dense.getEqmProbs() };
}

/** Encode aligned rows (name → gapped string) into the (sequences, colAssignments, nCols) triple. */
function encodeAlignedRows(
    rows: Map<string, string>, alphabet: Alphabet, gapChar = '-',
): { names: string[]; sequences: number[][]; colAssignments: number[][]; nCols: Integer } {
    const symToIdx = new Map<string, number>();
    for (let i = 0; i < alphabet.length; i++) symToIdx.set(alphabet[i], i);
    const names: string[] = [];
    const sequences: number[][] = [];
    const colAssignments: number[][] = [];
    let nCols = 0;
    for (const [name, row] of rows) {
        if (row.length > nCols) nCols = row.length;
        const residues: number[] = [];
        const cols: number[] = [];
        for (let k = 0; k < row.length; k++) {
            const c = row[k];
            if (c === gapChar || c === '.') continue;
            const idx = symToIdx.get(c);
            if (idx === undefined) continue;   // skip unknown / ambiguity chars (X, *) in the guide
            residues.push(idx);
            cols.push(k);
        }
        names.push(name);
        sequences.push(residues);
        colAssignments.push(cols);
    }
    return { names, sequences, colAssignments, nCols };
}

/** Build a calibration fixture from an ALREADY-ALIGNED reference (name → gapped row) via BioNJ
 *  warm-start — the same guide-tree pipeline `model-finder` uses.  The warm-start topology is
 *  generally NOT the posterior mode, so topology moves have genuine work. */
export function referenceFixture(
    name: string, rows: Map<string, string>, params: TKF92Params, alphabet: Alphabet, gapChar = '-',
): CalibFixture {
    const { names, sequences, colAssignments, nCols } = encodeAlignedRows(rows, alphabet, gapChar);
    if (names.length < 3) throw new Error(`referenceFixture(${name}): need >= 3 sequences for a non-trivial topology`);
    const { Qsub, pi } = subMatrixAndEqm(params);
    const h0 = bionjHistoryFromAlignedMSA({
        sequences, colAssignments, nCols, names,
        lambda: params.indel.lambda, mu: params.indel.mu, r: params.indel.r, Qsub, pi,
    });
    return { name, h0, params, alphabet };
}

/** A random unrooted bifurcating tree on `nLeaves` leaves (leaves 0..n-1, internals n..2n-2, root
 *  = 2n-2).  Inlined (the experiments' `randomBifurcatingTree`) to keep this production module free
 *  of an `experiments/` import. */
function randomBifurcatingTree(rng: () => Real, nLeaves: Integer): { tree: Tree; nodeName: NodeNameMap; rootNode: Node } {
    if (nLeaves < 2) throw new Error(`nLeaves must be >= 2; got ${nLeaves}`);
    const tree: Tree = new Set<BranchKey>();
    const active: Node[] = [];
    for (let i = 0; i < nLeaves; i++) active.push(i);
    let nextInternal = nLeaves;
    while (active.length > 1) {
        const i = Math.floor(rng() * active.length); const ni = active[i]; active.splice(i, 1);
        const j = Math.floor(rng() * active.length); const nj = active[j]; active.splice(j, 1);
        const parent = nextInternal++;
        tree.add(makeBranchKey(ni, parent));
        tree.add(makeBranchKey(nj, parent));
        active.push(parent);
    }
    const rootNode = active[0];
    const nameToNode = new Map<string, number>();
    const nodeToName = new Map<number, string>();
    for (let i = 0; i < nLeaves; i++) { nameToNode.set(`L${i}`, i); nodeToName.set(i, `L${i}`); }
    for (let i = nLeaves; i < nextInternal; i++) { nameToNode.set(`I${i - nLeaves}`, i); nodeToName.set(i, `I${i - nLeaves}`); }
    return { tree, nodeName: { nameToNode, nodeToName }, rootNode };
}

/**
 * Build a calibration fixture by FORWARD-SIMULATING from the model, then BioNJ-warm-starting the
 * simulated leaves.  A random tree + i.i.d. Exp(1/branchScale) branch lengths → {@link SimulateHistory}
 * gives a truth; its leaf sequences + true alignment are handed to the same warm-start pipeline as
 * {@link referenceFixture}, so the pilot starts from a BioNJ estimate (generally ≠ the true tree),
 * giving topology moves genuine work.
 */
export function simulateFixture(
    name: string, nLeaves: Integer, params: TKF92Params, alphabet: Alphabet, rng: RandomNumberGenerator,
    opts: { branchScale?: number; maxSeqLength?: Integer } = {},
): CalibFixture {
    if (nLeaves < 3) throw new Error(`simulateFixture(${name}): need >= 3 leaves`);
    const branchScale = opts.branchScale ?? 0.4;
    const maxSeqLength = opts.maxSeqLength ?? 2000;
    const { tree, nodeName, rootNode } = randomBifurcatingTree(rng, nLeaves);
    const branchLength: BranchLengthMap = new Map<BranchKey, Real>();
    for (const bk of tree) branchLength.set(bk, -branchScale * Util.log(1 - rng()));   // Exp(1/branchScale)
    const truth = SimulateHistory(rng, tree, branchLength, rootNode, nodeName, params, maxSeqLength);

    // Extract the simulated leaves' aligned rows from the truth, then warm-start like a reference.
    const rows = leafRowsFromHistory(truth, alphabet);
    return referenceFixture(name, rows, params, alphabet);
}

/** Recover the aligned (gapped) leaf rows from a simulated {@link History} — enough for BioNJ
 *  warm-start. */
function leafRowsFromHistory(h: History, alphabet: Alphabet): Map<string, string> {
    const msa = BuildMSA(h);
    const leaves: Node[] = [];
    for (const node of GetTreeNodes(h.tree)) {
        // A leaf is degree-1; but simpler: the History stores sequences only for leaves.
        if (h.seqs.has(node)) leaves.push(node);
    }
    leaves.sort((a, b) => a - b);
    const rows = new Map<string, string>();
    for (const leaf of leaves) {
        const name = h.nodeName.nodeToName.get(leaf) ?? `L${leaf}`;
        const seq = h.seqs.get(leaf)!;
        let cursor = 0;
        let out = '';
        for (let col = 0; col < msa.length; col++) {
            const present = msa[col].has(leaf);   // an MSAColumn maps present nodes → their seq position
            out += present ? alphabet[seq[cursor++]] : '-';
        }
        rows.set(name, out);
    }
    return rows;
}

/** Convenience: a set of forward-simulated fixtures at varied leaf counts (anti-overspecialization). */
export function simulatedFixtureSet(
    params: TKF92Params, alphabet: Alphabet,
    opts: { leafCounts?: Integer[]; perCount?: Integer; seed?: Integer; branchScale?: number; maxSeqLength?: Integer } = {},
): CalibFixture[] {
    const leafCounts = opts.leafCounts ?? [8, 12, 16];
    const perCount = opts.perCount ?? 1;
    const rng = mersenneTwisterRNG(opts.seed ?? 12345);
    const out: CalibFixture[] = [];
    for (const nl of leafCounts) {
        for (let k = 0; k < perCount; k++) {
            out.push(simulateFixture(`sim-n${nl}-${k}`, nl, params, alphabet, rng,
                { branchScale: opts.branchScale, maxSeqLength: opts.maxSeqLength }));
        }
    }
    return out;
}

/** Serialisable calibrated-weights artifact (written by the CLI, loadable via `--weights`). */
export interface CalibratedWeightsFile {
    classWeights: Partial<Record<MoveClass, number>>;
    moveWeights: MCMCMoveWeights;
    objective: 'topology-ess';
    note: string;
}

/** Package a {@link CalibrationResult} into the on-disk artifact. */
export function calibratedWeightsArtifact(res: CalibrationResult): CalibratedWeightsFile {
    return {
        classWeights: res.classWeights,
        moveWeights: res.moveWeights,
        objective: 'topology-ess',
        note: `Calibrated by topology trace-ESS over ${res.fixtures.length} fixture(s), ${res.iterations} iters × ${res.reps} reps. `
            + `Best C_topology=${res.best.topologyWeight} (topoESS ${res.best.topoESS.toFixed(1)}, esjd ${res.best.topoESJD.toFixed(3)}).`
            + (res.optimumAtEdge ? ' WARNING: optimum at grid edge — widen the grid.' : ''),
    };
}
