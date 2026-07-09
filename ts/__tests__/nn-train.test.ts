/**
 * Offline REINFORCE trainer (`ts/nn-train.ts`) — the P2 half of the neural-proposal kernel.
 *
 * These are OFFLINE, correctness-neutral gates (the trainer never touches the sampler): the
 * exactness of the policy gradient (finite-difference), the base-policy-preserving zero-init, that
 * REINFORCE actually LEARNS a planted reward signal, and the reward-join mapping. Correctness of the
 * sampled chain rests elsewhere (the MH firewall + the featurizer-invariance gate).
 */
import { seededRNG } from '../rng';
import {
    residualLogits, softmax, standardizeAdvantages, policyGradient, trainReinforce,
    examplesFromRows, perMoveRewards, TrainingExample,
} from '../nn/attach/train';
import type { TrajectoryRow } from '../nn/shared/trajectory-logger';

/** The scalar objective the gradient ascends: Σ_e advantage_e · log π_θ(chosen_e). */
function objective(examples: TrainingExample[], advantages: number[], w: Float64Array): number {
    let obj = 0;
    for (let e = 0; e < examples.length; e++) {
        const ex = examples[e];
        if (ex.features.length < 2) continue;
        const p = softmax(residualLogits(ex.features, ex.baseLogits, w));
        obj += advantages[e] * Math.log(p[ex.chosenIdx]);
    }
    return obj;
}

/** A deterministic synthetic dataset: `M` moves × `K` candidates × `D` features in [0,1),
 *  behaviour policy = softmax(baseLogits), reward = the chosen candidate's feature `rewardDim`. */
function syntheticDataset(M: number, K: number, D: number, rewardDim: number, seed: number): TrainingExample[] {
    const rng = seededRNG(seed);
    const examples: TrainingExample[] = [];
    for (let m = 0; m < M; m++) {
        const features: number[][] = [];
        const baseLogits: number[] = [];
        for (let i = 0; i < K; i++) {
            const f: number[] = [];
            for (let d = 0; d < D; d++) f.push(rng());
            features.push(f);
            baseLogits.push((rng() - 0.5) * 0.2);   // mild, non-degenerate behaviour logits
        }
        // Draw the chosen candidate from the behaviour policy softmax(baseLogits).
        const p = softmax(baseLogits);
        let u = rng(), chosenIdx = 0, acc = 0;
        for (let i = 0; i < K; i++) { acc += p[i]; if (u <= acc) { chosenIdx = i; break; } chosenIdx = i; }
        examples.push({ features, baseLogits, chosenIdx, reward: features[chosenIdx][rewardDim] });
    }
    return examples;
}

describe('nn-train — offline REINFORCE trainer', () => {
    test('policyGradient matches a finite-difference of the objective (exact score function)', () => {
        const examples = syntheticDataset(40, 4, 3, 0, 7);
        const advantages = standardizeAdvantages(examples.map((e) => e.reward));
        const w = new Float64Array([0.3, -0.2, 0.1]);   // an arbitrary non-zero point
        const g = policyGradient(examples, advantages, w);
        const eps = 1e-6;
        for (let d = 0; d < w.length; d++) {
            const wp = Float64Array.from(w); wp[d] += eps;
            const wm = Float64Array.from(w); wm[d] -= eps;
            const fd = (objective(examples, advantages, wp) - objective(examples, advantages, wm)) / (2 * eps);
            expect(Math.abs(g[d] - fd)).toBeLessThan(1e-4);
        }
    });

    test('zero-init residual reproduces the base policy exactly', () => {
        const examples = syntheticDataset(5, 3, 3, 0, 11);
        const w0 = new Float64Array(3);
        for (const ex of examples) {
            const logits = residualLogits(ex.features, ex.baseLogits, w0);
            expect(logits).toEqual(ex.baseLogits);                 // base logits unchanged
            const p = softmax(logits), pBase = softmax(ex.baseLogits);
            for (let i = 0; i < p.length; i++) expect(p[i]).toBe(pBase[i]);
        }
    });

    test('standardizeAdvantages centres to mean 0 / unit variance; constant ⇒ zeros', () => {
        const a = standardizeAdvantages([1, 2, 3, 4]);
        const mean = a.reduce((s, x) => s + x, 0) / a.length;
        const varr = a.reduce((s, x) => s + x * x, 0) / a.length;
        expect(Math.abs(mean)).toBeLessThan(1e-12);
        expect(Math.abs(varr - 1)).toBeLessThan(1e-12);
        expect(standardizeAdvantages([5, 5, 5])).toEqual([0, 0, 0]);
    });

    test('REINFORCE learns a planted reward signal (weights the predictive feature, lifts reward)', () => {
        const D = 3, rewardDim = 0;
        const examples = syntheticDataset(600, 3, D, rewardDim, 2026);
        const { w } = trainReinforce(examples, { lr: 0.2, epochs: 400 });
        // The predictive feature gets a clearly positive weight, larger than the noise features.
        expect(w[rewardDim]).toBeGreaterThan(0.2);
        expect(w[rewardDim]).toBeGreaterThan(Math.abs(w[1]));
        expect(w[rewardDim]).toBeGreaterThan(Math.abs(w[2]));
        // Expected reward under the trained policy exceeds the base (uniform-ish) policy.
        const expReward = (weights: Float64Array): number => {
            let tot = 0;
            for (const ex of examples) {
                const p = softmax(residualLogits(ex.features, ex.baseLogits, weights));
                for (let i = 0; i < p.length; i++) tot += p[i] * ex.features[i][rewardDim];
            }
            return tot / examples.length;
        };
        expect(expReward(w)).toBeGreaterThan(expReward(new Float64Array(D)) + 0.02);
    });

    test('L2 shrinks the residual toward the base policy (keeps f_θ a gentle residual)', () => {
        // Same planted dataset; strong L2 must pull the fitted residual weight back toward 0
        // (vs the unregularised fit), i.e. the residual stays gentle / closer to the base policy.
        const examples = syntheticDataset(600, 3, 3, 0, 2026);
        const { w: wFree } = trainReinforce(examples, { lr: 0.2, epochs: 400, l2: 0 });
        const { w: wReg } = trainReinforce(examples, { lr: 0.2, epochs: 400, l2: 2.0 });
        expect(Math.abs(wReg[0])).toBeLessThan(Math.abs(wFree[0]));
        expect(Math.abs(wReg[0])).toBeGreaterThan(0);   // still learns SOME signal, just gentler
    });

    test('perMoveRewards credits each move the return G_{lo-1} that INCLUDES its own induced jump (2026-07-04 fix)', () => {
        // sampleIters (raw loop-iters): [10,20,30]; per-sample FORWARD returns G: [1,2,3].  A move at iter
        // `it` is bracketed by samples[lo-1]..samples[lo] (lo = first sample-iter >= it) and credited with
        // G_{lo-1} — the return whose first per-step term is the move's OWN block displacement (audit item 2b).
        const sampleIters = [10, 20, 30];
        const sampleRewards = [1, 2, 3];
        const moveIters = [1, 10, 11, 25, 30, 35];
        //  it=1→lo0→G_0=1 ; it=10→lo0→1 ; it=11→lo1→G_0=1 ; it=25→lo2→G_1=2 ; it=30→lo2→G_1=2 ; it=35→lo3→G_2=3
        expect(perMoveRewards(moveIters, sampleRewards, sampleIters))
            .toEqual([1, 1, 1, 2, 2, 3]);
        // No samples ⇒ all-zero (no reward signal).
        expect(perMoveRewards([1, 2], [], [])).toEqual([0, 0]);
    });

    test('examplesFromRows adapts v2 rows + rewards into training examples', () => {
        const row: TrajectoryRow = {
            v: 2, featureSchema: 1, iter: 3, moveType: 'pruneGraftAlign', accepted: true, logHR: -0.1,
            j: 5, x: 2, candBranches: [1, 2], features: [[0.1, 0.2], [0.3, 0.4]], logWs: [-0.5, 0.5], chosenIdx: 1,
        };
        const [ex] = examplesFromRows([row], [0.7]);
        expect(ex.features).toBe(row.features);
        expect(ex.baseLogits).toBe(row.logWs);
        expect(ex.chosenIdx).toBe(1);
        expect(ex.reward).toBe(0.7);
    });
});
