/**
 * EvolBrew 0D — offline reward for the neural attachment proposal.
 *
 * A backward-windowed mean-squared-displacement (MSD) "how much did the chain move"
 * signal the future net maximises.  For a sample at index `t`, the reward looks BACK over
 * a window and measures the structural displacement from the samples that preceded it,
 * across three axes:
 *
 *   • topology  — Robinson–Foulds split symmetric difference (squared),
 *   • branch    — L2 branch-length distance (squared),
 *   • alignment — sum-of-pairs alignment distance (squared).
 *
 * Each axis is standardised (z-scored, or EMA-standardised in the streaming variant) so
 * the three enter with EQUAL weight (the v1 default — the reward defines what "mixing" the
 * net is trained to increase; the equal-weight choice is deliberate and frozen for v1).
 *
 * This is OFFLINE reward design, NOT a correctness gate — it never touches the MH ratio.
 * Two semantic caveats are surfaced (not hidden):
 *   1. The topology + alignment axes reuse {@link buildStructureSignatures} — the SAME
 *      signature construction the windowed-ESS diagnostic uses — so the metrics match
 *      `robinsonFouldsDistance` / `alignmentDistance` exactly.
 *   2. The branch-length axis uses {@link branchLengthDistance}, which matches branches by
 *      canonical BranchKey and treats a missing key as length 0.  Across a TOPOLOGY change
 *      the node ids (hence BranchKeys) shift, so blL2 then reflects the topology move, not
 *      pure branch-length movement.  v1 keeps the raw union-of-keys metric (documented);
 *      a topology-aware split-length metric is a named future refinement.
 */
import { History } from '../../history';
import {
    branchLengthDistance,
    buildStructureSignatures,
} from '../../diagnostics';

/** Options for {@link computeWindowedMSD}. */
export interface WindowedMSDOptions {
    /** How many preceding samples to average the displacement over (default 8). */
    window?: number;
    /** Per-axis weights AFTER z-scoring.  Default equal `[1,1,1]` (topology, branch,
     *  alignment) — the v1 frozen choice. */
    weights?: [number, number, number];
}

/** Per-sample reward decomposition (before + after standardisation). */
export interface WindowedMSDResult {
    /** The combined, z-scored, weighted reward per sample (index-aligned with the input). */
    reward: number[];
    /** Raw squared topology displacement per sample (backward-windowed mean). */
    rfSq: number[];
    /** Raw squared branch-length displacement per sample. */
    blSq: number[];
    /** Raw squared alignment displacement per sample. */
    alnSq: number[];
}

/** RF (split symmetric-difference) distance between two precomputed split-signature sets. */
function rfFromSig(a: Set<string>, b: Set<string>): number {
    let d = 0;
    for (const s of a) if (!b.has(s)) d++;
    for (const s of b) if (!a.has(s)) d++;
    return d;
}

/** Alignment displacement from precomputed aligned-pair signatures: the Jaccard symmetric
 *  difference (== {@link import('../../diagnostics').alignmentDistance}). */
function alnDistFromSig(a: Set<string>, b: Set<string>): number {
    if (a.size === 0 && b.size === 0) return 0;
    let inter = 0;
    const [small, big] = a.size <= b.size ? [a, b] : [b, a];
    for (const x of small) if (big.has(x)) inter++;
    const uni = a.size + b.size - inter;
    return uni === 0 ? 0 : (uni - inter) / uni;
}

/** z-score a series in place-returning form; a constant (or ≤1-length) series ⇒ all zeros
 *  (no displacement information ⇒ no reward signal from that axis). */
function zscore(xs: number[]): number[] {
    const n = xs.length;
    if (n <= 1) return xs.map(() => 0);
    let mean = 0;
    for (const x of xs) mean += x;
    mean /= n;
    let v = 0;
    for (const x of xs) v += (x - mean) * (x - mean);
    v /= n;
    const sd = Math.sqrt(v);
    if (sd === 0) return xs.map(() => 0);
    return xs.map((x) => (x - mean) / sd);
}

/**
 * Backward-windowed MSD reward across a thinned sample sequence.
 *
 * For each sample `t`, averages the SQUARED displacement to each of the up-to-`window`
 * preceding samples, per axis (RF², blL2², alignSP²), then z-scores each axis over the
 * whole sequence and combines with `weights` (default equal).  The first sample has no
 * predecessors ⇒ zero raw displacement ⇒ (after z-scoring) a below-mean reward, which is
 * correct: nothing moved yet.
 */
export function computeWindowedMSD(
    samples: History[],
    opts: WindowedMSDOptions = {},
): WindowedMSDResult {
    const window = Math.max(1, Math.floor(opts.window ?? 8));
    const [wTopo, wBranch, wAln] = opts.weights ?? [1, 1, 1];
    const N = samples.length;

    // Precompute the shared topology + alignment signatures ONCE per sample (the reused
    // buildStructureSignatures extraction — the same split/aligned-pair sets the
    // windowed-ESS diagnostic uses).
    const { topoSig, alnSig } = buildStructureSignatures(samples);

    const rfSq: number[] = new Array(N).fill(0);
    const blSq: number[] = new Array(N).fill(0);
    const alnSq: number[] = new Array(N).fill(0);

    // RF over signatures (split symmetric difference) — the split-set symdiff IS the
    // Robinson–Foulds distance (matches robinsonFouldsDistance), reusing the precomputed
    // split sets to avoid O(window) re-bipartitioning.
    const rfFromSig = (a: Set<string>, b: Set<string>): number => {
        let d = 0;
        for (const s of a) if (!b.has(s)) d++;
        for (const s of b) if (!a.has(s)) d++;
        return d;
    };

    for (let t = 0; t < N; t++) {
        const lo = Math.max(0, t - window);
        let cRF = 0, cBL = 0, cAL = 0, cnt = 0;
        for (let s = lo; s < t; s++) {
            const rf = rfFromSig(topoSig[t], topoSig[s]);
            const bl = branchLengthDistance(samples[t], samples[s]);
            const al = alnDistFromSig(alnSig[t], alnSig[s]);
            cRF += rf * rf;
            cBL += bl * bl;
            cAL += al * al;
            cnt++;
        }
        if (cnt > 0) {
            rfSq[t] = cRF / cnt;
            blSq[t] = cBL / cnt;
            alnSq[t] = cAL / cnt;
        }
    }

    const zRF = zscore(rfSq);
    const zBL = zscore(blSq);
    const zAL = zscore(alnSq);
    const reward = new Array<number>(N);
    for (let t = 0; t < N; t++) reward[t] = wTopo * zRF[t] + wBranch * zBL[t] + wAln * zAL[t];

    return { reward, rfSq, blSq, alnSq };
}

/** Options for {@link computeDiscountedRewardToGo}. */
export interface RewardToGoOptions {
    /** Discount γ ∈ [0,1).  0 ⇒ the sharp per-move ESJD (only the immediate one-step displacement);
     *  →1 ⇒ undiscounted forward sum.  Default 0.9. */
    gamma?: number;
    /** Per-axis weights after z-scoring (topology, branch, alignment).  Default equal `[1,1,1]`. */
    weights?: [number, number, number];
}

/**
 * FORWARD discounted reward-to-go — proper temporal credit assignment, the fix for the backward-window's
 * mis-credit (findings 2026-07-04).  For each sample `t`, the ONE-STEP displacement `r_t = d(s_t, s_{t+1})²`
 * per axis; the return `G_t = r_t + γ·G_{t+1}` (backward recursion) is the discounted sum of the movement
 * that FOLLOWS `t`.  A move (credited with `G` at its next sample) is thus rewarded for the displacement it
 * causes going forward, not the window of prior moves' displacement.  Axes z-scored + weighted like the
 * windowed reward.  Same {@link WindowedMSDResult} shape (rfSq/blSq/alnSq hold the per-axis returns).
 */
export function computeDiscountedRewardToGo(samples: History[], opts: RewardToGoOptions = {}): WindowedMSDResult {
    const gamma = Math.min(0.9999, Math.max(0, opts.gamma ?? 0.9));
    const [wTopo, wBranch, wAln] = opts.weights ?? [1, 1, 1];
    const N = samples.length;
    const { topoSig, alnSig } = buildStructureSignatures(samples);

    // one-step FORWARD displacements r_t = d(s_t, s_{t+1})² per axis.
    const rStepRF = new Array(N).fill(0), rStepBL = new Array(N).fill(0), rStepAL = new Array(N).fill(0);
    for (let t = 0; t < N - 1; t++) {
        const rf = rfFromSig(topoSig[t], topoSig[t + 1]);
        const bl = branchLengthDistance(samples[t], samples[t + 1]);
        const al = alnDistFromSig(alnSig[t], alnSig[t + 1]);
        rStepRF[t] = rf * rf; rStepBL[t] = bl * bl; rStepAL[t] = al * al;
    }
    // discounted reward-to-go G_t = r_t + γ·G_{t+1} (backward recursion from the tail).
    const gRF = new Array(N).fill(0), gBL = new Array(N).fill(0), gAL = new Array(N).fill(0);
    for (let t = N - 2; t >= 0; t--) {
        gRF[t] = rStepRF[t] + gamma * gRF[t + 1];
        gBL[t] = rStepBL[t] + gamma * gBL[t + 1];
        gAL[t] = rStepAL[t] + gamma * gAL[t + 1];
    }
    const zRF = zscore(gRF), zBL = zscore(gBL), zAL = zscore(gAL);
    const reward = new Array<number>(N);
    for (let t = 0; t < N; t++) reward[t] = wTopo * zRF[t] + wBranch * zBL[t] + wAln * zAL[t];
    return { reward, rfSq: gRF, blSq: gBL, alnSq: gAL };
}
