/**
 * M3 hyperparameter screen — design module.
 *
 * Shared by the Stage-1 coarse screen (Plackett-Burman) and the Stage-2/3
 * grid sweeps.  Defines:
 *   - the 7 screen factors (4 free move-weight dims relative to a fixed
 *     branchSlide pivot + subtreeExpansionProb + bandWidth + logScaleBound),
 *   - the Plackett-Burman 12-run design matrix,
 *   - the simulated-control fixtures (calibrated regimes; see M3a probe),
 *   - `buildRecoveryConfig`, which materializes a `RecoveryConfig` (the
 *     unmodified Tier-2.1 recovery harness's config) from a fixture + a
 *     setting of the 7 factors + run sizing.
 *
 * IMPORTANT: this module does NOT modify the shared recovery harness
 * (recovery.ts / recovery-worker.ts).  It only imports `RecoveryConfig` and
 * `MCMCMoveWeights` and constructs configs.  The harness is being used
 * concurrently by Ada (M2); M3 stays purely additive.
 */
import { RecoveryConfig } from '../recovery';
import { MCMCMoveWeights } from '../../../mcmc-runner';
import { GpuPolicy } from '../../../gpu-policy';

// ----------------------------------------------------------------------------
// Factors
// ----------------------------------------------------------------------------

/** One screen axis with its low/high settings.  `kind` says where the value
 *  goes in the RecoveryConfig.  Move-weight factors set one entry of
 *  `moveWeights`; the un-screened `branchSlide` weight is the fixed pivot
 *  (BRANCH_SLIDE_PIVOT) that resolves the move-weight normalization
 *  redundancy (5 weights → 4 free dims). */
export interface Factor {
    /** Short axis name used in tables and effect reports. */
    name: string;
    /** Human-readable description. */
    desc: string;
    /** Low (−1) level value. */
    low: number;
    /** High (+1) level value. */
    high: number;
    /** Which config field this factor drives. */
    kind: 'weight' | 'subtreeExpansionProb' | 'bandWidth' | 'logScaleBound';
    /** For kind==='weight', which move's weight. */
    weightOf?: keyof MCMCMoveWeights;
}

/** The fixed branchSlide weight (pivot move).  All move-weight factors are
 *  "free relative to" this value, so a setting of the other four weights spans
 *  the normalized move-mix simplex. */
export const BRANCH_SLIDE_PIVOT = 0.5;

/**
 * The 7 screen factors, in canonical order (column assignment for the PB
 * design).  Levels chosen for the F-std protein regime (mean leaf L ~150,
 * treeHeight 1.0):
 *   - move weights: low/high span ~8x dynamic range around the pivot 0.5;
 *   - subtreeExpansionProb: 0.3 (small subtrees) vs 0.8 (large subtrees) —
 *     the tree-size-interaction axis (question 7);
 *   - bandWidth: 24 vs 64 — both safe at L~150 (M2 ran banded=20 cleanly);
 *     the band follows the current alignment, so this bounds per-step
 *     alignment excursion, the canonical speed/mixing lever;
 *   - logScaleBound: 0.25 vs 1.0 — treeScale step size (acceptance vs reach).
 */
export const FACTORS: Factor[] = [
    { name: 'wAlign',  desc: 'alignSubtree weight',         low: 0.5,  high: 4.0, kind: 'weight', weightOf: 'alignSubtree' },
    { name: 'wBranchFull', desc: 'alignBranchFull weight (unbanded HB Gibbs)', low: 0.5, high: 4.0, kind: 'weight', weightOf: 'alignBranchFull' },
    { name: 'wNode',   desc: 'alignNode weight (R-S)',      low: 0.5,  high: 4.0, kind: 'weight', weightOf: 'alignNode' },
    { name: 'wPGA',    desc: 'pruneGraftAlign weight',      low: 0.25, high: 2.0, kind: 'weight', weightOf: 'pruneGraftAlign' },
    { name: 'wPG',     desc: 'pruneGraft weight',           low: 0.25, high: 2.0, kind: 'weight', weightOf: 'pruneGraft' },
    { name: 'wTS',     desc: 'treeScale weight',            low: 0.25, high: 2.0, kind: 'weight', weightOf: 'treeScale' },
    { name: 'subExp',  desc: 'subtreeExpansionProb',        low: 0.2,  high: 0.8, kind: 'subtreeExpansionProb' },
    { name: 'band',    desc: 'bandWidth',                   low: 24,   high: 64,  kind: 'bandWidth' },
    { name: 'logScl',  desc: 'logScaleBound (treeScale A)', low: 0.25, high: 1.0, kind: 'logScaleBound' },
];

// ----------------------------------------------------------------------------
// Plackett-Burman 12-run design
// ----------------------------------------------------------------------------

/**
 * Plackett-Burman N=12 design (Plackett & Burman 1946).  12 runs × 11
 * orthogonal ±1 columns; we assign the 7 real factors to columns 0..6 and
 * leave columns 7..10 as PHANTOM (unassigned) columns whose computed "effects"
 * estimate the noise floor of an inert axis.
 *
 * Generator (cyclic) vector, length 11:
 *   + + − + + + − − − + −
 * Run r (0..10): column c = g[(c − r + 11) mod 11].  Run 11: all −1.
 * Each column is balanced (six +1, six −1); every pair of columns is
 * orthogonal (the defining PB property).
 */
const PB12_GENERATOR = [+1, +1, -1, +1, +1, +1, -1, -1, -1, +1, -1];

/** The 12×11 PB design as ±1.  `pb12Design()[run][col]`. */
export function pb12Design(): number[][] {
    const rows: number[][] = [];
    for (let r = 0; r < 11; r++) {
        const row: number[] = [];
        for (let c = 0; c < 11; c++) row.push(PB12_GENERATOR[(c - r + 11) % 11]);
        rows.push(row);
    }
    rows.push(new Array(11).fill(-1)); // 12th run: all low
    return rows;
}

/** A single screen design point: the ±1 level of each of the 7 factors. */
export type DesignPoint = number[]; // length 7, each ±1

/** The 12 PB design points (first 7 columns of the PB-12 matrix). */
export function pb12DesignPoints(): DesignPoint[] {
    return pb12Design().map(row => row.slice(0, FACTORS.length));
}

// ----------------------------------------------------------------------------
// Fixtures
// ----------------------------------------------------------------------------

/** A simulated-control fixture: a protein LG regime + tree size whose mean
 *  leaf length is calibrated to a target (see M3a probe / fixture-calibration
 *  finding).  `maxBranchLength` is the hard-support branch-length prior
 *  (= 10×treeHeight, a strict superset of the simulator's per-branch support,
 *  so it never biases recovery but blocks treeScale-driven runaway NaNs). */
export interface Fixture {
    label: string;
    lambda: number;
    mu: number;
    r: number;
    treeHeight: number;
    nLeaves: number;
    maxBranchLength: number;
    /** Documented mean leaf length from the M3a calibration probe. */
    meanLeafLen: number;
}

/**
 * The five M3 fixtures.  r values are set from the M3a calibration probe to
 * hit the plan's mean-leaf-L targets (F-easy~80, F-std~150, F-hard~250); the
 * 8/12-leaf fixtures reuse the F-std length regime (length is ~independent of
 * tree size) at larger nLeaves.  FILLED FROM CALIBRATION — see
 * doc/findings/m3-fixture-calibration.md.
 */
export const FIXTURES: Record<string, Fixture> = {
    'F-easy':    { label: 'F-easy',    lambda: 0.475, mu: 0.5, r: 0.80, treeHeight: 0.5, nLeaves: 4,  maxBranchLength: 5,  meanLeafLen: 101 },
    'F-std':     { label: 'F-std',     lambda: 0.475, mu: 0.5, r: 0.90, treeHeight: 1.0, nLeaves: 4,  maxBranchLength: 10, meanLeafLen: 174 },
    'F-hard':    { label: 'F-hard',    lambda: 0.475, mu: 0.5, r: 0.92, treeHeight: 2.0, nLeaves: 4,  maxBranchLength: 20, meanLeafLen: 249 },
    'F-big':     { label: 'F-big',     lambda: 0.475, mu: 0.5, r: 0.90, treeHeight: 1.0, nLeaves: 8,  maxBranchLength: 10, meanLeafLen: 174 },
    'F-holdout': { label: 'F-holdout', lambda: 0.475, mu: 0.5, r: 0.90, treeHeight: 1.0, nLeaves: 12, maxBranchLength: 10, meanLeafLen: 174 },
    // Larger-n extensions of F-holdout (same treeHeight-1.0 calibration as F-std/
    // F-big/F-holdout — meanLeafLen is treeHeight-driven, so unchanged by nLeaves;
    // more leaves = more branches, where reach-d local SPR's cost edge over full
    // gibbsSPR should widen).  doc/findings/slidenode-mixing-2026-06-16.md.
    'F-holdout16': { label: 'F-holdout16', lambda: 0.475, mu: 0.5, r: 0.90, treeHeight: 1.0, nLeaves: 16, maxBranchLength: 10, meanLeafLen: 174 },
    'F-holdout20': { label: 'F-holdout20', lambda: 0.475, mu: 0.5, r: 0.90, treeHeight: 1.0, nLeaves: 20, maxBranchLength: 10, meanLeafLen: 174 },
};

// ----------------------------------------------------------------------------
// Config materialization
// ----------------------------------------------------------------------------

/** Run-sizing knobs that vary by stage (Stage 1 short, Stage 2/3 longer). */
export interface Sizing {
    R: number;                 // replicates (truths)
    numChains: number;
    numIterations: number;
    burnIn: number;
    thinning: number;
    seedBase: number;
    gpuPolicy: GpuPolicy;
    /** Optional displaced-init chains (recovery-from-wrong-start). 0 = all
     *  truth-init (pure stationarity/mixing test, the Stage-1 default). */
    numDisplacedChains?: number;
    initPerturbationMoves?: number;
}

/** Resolve a factor's value at a ±1 level. */
function levelValue(f: Factor, level: number): number {
    return level > 0 ? f.high : f.low;
}

/** A factor → explicit value assignment (factor `name` → value).  Unspecified
 *  factors fall back to the screen baseline (pivot weights, subExp 0.6, band 32,
 *  logScaleBound 0.5).  Used by the Stage-2/3 grid sweeps, which set explicit
 *  values on the surviving axes rather than ±1 levels. */
export type FactorValueMap = Partial<Record<string, number>>;

const FACTOR_BY_NAME: Record<string, Factor> = Object.fromEntries(FACTORS.map(f => [f.name, f]));

/** Build a RecoveryConfig from an explicit factor→value map (the general path).
 *  Move-weight factors set one entry of `moveWeights` (branchSlide stays the
 *  pivot); the other three factors set subtreeExpansionProb / bandWidth /
 *  logScaleBound.  Unspecified factors keep the baseline. */
export function buildConfigFromValues(
    name: string, fixture: Fixture, values: FactorValueMap, sizing: Sizing,
): RecoveryConfig {
    const moveWeights: MCMCMoveWeights = {
        alignSubtree: BRANCH_SLIDE_PIVOT,
        alignBranch: 0,                       // banded branch off — superseded by alignBranchFull (the 15x-ESS/sec workhorse)
        alignBranchFull: BRANCH_SLIDE_PIVOT,  // alignment workhorse, driven by the wBranchFull factor
        alignNode: BRANCH_SLIDE_PIVOT,
        pruneGraftAlign: BRANCH_SLIDE_PIVOT,
        pruneGraft: BRANCH_SLIDE_PIVOT,
        nniAlign: 2, nni: 2,                  // NNI topology moves — the validated 12-leaf topology-mixing fix; fixed (not a screened axis), so topology can actually move at scale
        treeScale: BRANCH_SLIDE_PIVOT,
        branchSlide: BRANCH_SLIDE_PIVOT,
    };
    let subtreeExpansionProb = 0.6;
    let bandWidth = 32;
    let logScaleBound = 0.5;

    for (const [fname, v] of Object.entries(values)) {
        if (v === undefined) continue;
        const f = FACTOR_BY_NAME[fname];
        if (!f) throw new Error(`unknown factor '${fname}'`);
        switch (f.kind) {
            case 'weight': moveWeights[f.weightOf!] = v; break;
            case 'subtreeExpansionProb': subtreeExpansionProb = v; break;
            case 'bandWidth': bandWidth = v; break;
            case 'logScaleBound': logScaleBound = v; break;
        }
    }

    return {
        name,
        description: `M3 sweep point on ${fixture.label}`,
        R: sizing.R,
        nLeaves: fixture.nLeaves,
        treeHeight: fixture.treeHeight,
        lambda: fixture.lambda,
        mu: fixture.mu,
        r: fixture.r,
        numIterations: sizing.numIterations,
        burnIn: sizing.burnIn,
        thinning: sizing.thinning,
        moveWeights,
        subtreeExpansionProb,
        bandWidth,
        logScaleBound,
        seedBase: sizing.seedBase,
        numChains: sizing.numChains,
        numDisplacedChains: sizing.numDisplacedChains ?? 0,
        initPerturbationMoves: sizing.initPerturbationMoves ?? 0,
        alphabet: 'protein',
        maxBranchLength: fixture.maxBranchLength,
        gpuPolicy: sizing.gpuPolicy,
    };
}

/** Per-factor grid levels for the Stage-2 focused sweep (used for whichever
 *  axes survive Stage 1).  Each spans the Stage-1 low→high range in ~4-5 steps. */
export const GRID_LEVELS: Record<string, number[]> = {
    wAlign: [0.5, 1.0, 2.0, 4.0],
    wBranch: [0.5, 1.0, 2.0, 4.0],
    wNode:  [0.5, 1.0, 2.0, 4.0],
    wPGA:   [0.25, 0.5, 1.0, 2.0],
    wPG:    [0.25, 0.5, 1.0, 2.0],
    wTS:    [0.25, 0.5, 1.0, 2.0],
    subExp: [0.2, 0.4, 0.6, 0.8],
    band:   [16, 24, 32, 48, 64],
    logScl: [0.25, 0.5, 0.75, 1.0],
};

/** Full-factorial grid over the named axes, each crossed with `held` (the
 *  baseline values for non-swept axes, e.g. Stage-1 winners).  Returns one
 *  FactorValueMap per grid cell. */
export function gridValueMaps(axisNames: string[], held: FactorValueMap = {}): FactorValueMap[] {
    let combos: FactorValueMap[] = [{ ...held }];
    for (const name of axisNames) {
        const levels = GRID_LEVELS[name];
        if (!levels) throw new Error(`no GRID_LEVELS for factor '${name}'`);
        const next: FactorValueMap[] = [];
        for (const c of combos) for (const lv of levels) next.push({ ...c, [name]: lv });
        combos = next;
    }
    return combos;
}

/** Build a RecoveryConfig for one (fixture, ±1 design point, sizing) — the
 *  Stage-1 Plackett-Burman path.  Thin wrapper over `buildConfigFromValues`. */
export function buildRecoveryConfig(
    name: string, fixture: Fixture, point: DesignPoint, sizing: Sizing,
): RecoveryConfig {
    const values: FactorValueMap = {};
    FACTORS.forEach((f, i) => { values[f.name] = levelValue(f, point[i]); });
    return buildConfigFromValues(name, fixture, values, sizing);
}

/** Pretty one-line summary of a design point's factor levels. */
export function describePoint(point: DesignPoint): string {
    return FACTORS.map((f, i) => `${f.name}=${levelValue(f, point[i])}`).join(' ');
}
