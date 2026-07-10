/**
 * M-A3 class-head REINFORCE trainer — correctness gates (no MCMC; pure policy-gradient math).
 *
 * (a) FD GRADIENT: `classPolicyGradient` matches a finite difference of the surrogate `Σ A·log π_w(chosen)`
 *     per class / per feature — proving the softmax score function is exact.
 * (b) BASE@w=0: `softmax(log p)` (the logged classLogProbs as base logits) reproduces the logged policy `p`.
 * (c) LEARNS A PLANTED SIGNAL: on a batch where the reward is correlated with choosing `topology`, one step
 *     raises `π_w(topology)` on the states that chose it — the head learns to allocate toward the rewarded class.
 */
import type { MoveClass } from '../moves/move-descriptor';
import {
    classLogits, classSoftmax, classPolicyGradient, standardizeAdvantages,
    trainClassHeadReinforce, ClassTrainingExample,
} from '../nn/movetype/train';
import { MOVETYPE_STATE_FEATURE_DIM } from '../nn/movetype/features';

const CLASSES: MoveClass[] = ['alignment', 'topology', 'branchLength'];

/** A base-logit map for a uniform-ish behaviour policy over the 3 classes (as log-probs, Σp=1). */
function baseLogProbs(): Map<MoveClass, number> {
    const p = new Map<MoveClass, number>([['alignment', 0.5], ['topology', 0.3], ['branchLength', 0.2]]);
    return new Map([...p].map(([c, pr]) => [c, Math.log(pr)]));
}

function randFeatures(seed: number): Float32Array {
    // deterministic pseudo-features (bias + varied scalars)
    const f = new Float32Array(MOVETYPE_STATE_FEATURE_DIM);
    f[0] = 1;
    for (let i = 1; i < f.length; i++) f[i] = ((seed * 1103515245 + i * 12345) % 1000) / 500 - 1;
    return f;
}

describe('nn/movetype — class-head REINFORCE (M-A3)', () => {
    it('(a) gradient matches finite-difference of the surrogate; (b) softmax(log p)==p; (c) learns a planted signal', () => {
        // Build a small batch: each example chooses a class, with a reward correlated to choosing `topology`.
        const examples: ClassTrainingExample[] = [];
        for (let e = 0; e < 24; e++) {
            const chosen = CLASSES[e % 3];
            examples.push({
                features: randFeatures(e + 1),
                chosenClass: chosen,
                baseLogits: baseLogProbs(),
                reward: chosen === 'topology' ? 1.0 : 0.0,   // reward choosing topology
            });
        }
        const adv = standardizeAdvantages(examples.map(x => x.reward));
        const dim = MOVETYPE_STATE_FEATURE_DIM;

        // (b) at w=0, softmax(baseLogits) == the logged prob p.
        const p0 = classSoftmax(baseLogProbs());
        expect(p0.get('alignment')!).toBeCloseTo(0.5, 12);
        expect(p0.get('topology')!).toBeCloseTo(0.3, 12);

        // (a) FD-check the analytic gradient at a nonzero w.
        const w = new Map<MoveClass, Float64Array>();
        for (const c of CLASSES) { const a = new Float64Array(dim); for (let d = 0; d < dim; d++) a[d] = 0.1 * (d + 1) * (c === 'topology' ? 1 : -1) / dim; w.set(c, a); }
        const surrogate = (ww: Map<MoveClass, Float64Array>): number => {
            let s = 0;
            for (let e = 0; e < examples.length; e++) {
                const pp = classSoftmax(classLogits(examples[e].features, examples[e].baseLogits, ww));
                s += adv[e] * Math.log(pp.get(examples[e].chosenClass)!);
            }
            return s;
        };
        const grad = classPolicyGradient(examples, adv, w, dim);
        const eps = 1e-6;
        let maxErr = 0;
        for (const c of CLASSES) {
            for (let d = 0; d < dim; d++) {
                const wp = new Map([...w].map(([cc, a]) => [cc, Float64Array.from(a)] as const));
                wp.get(c)![d] += eps;
                const wm = new Map([...w].map(([cc, a]) => [cc, Float64Array.from(a)] as const));
                wm.get(c)![d] -= eps;
                const fd = (surrogate(wp) - surrogate(wm)) / (2 * eps);
                maxErr = Math.max(maxErr, Math.abs(fd - grad.get(c)![d]));
            }
        }
        expect(maxErr).toBeLessThan(1e-4);

        // (c) one on-policy step raises π_w(topology) on the topology-choosing states.
        const before = examples.filter(x => x.chosenClass === 'topology')
            .map(x => classSoftmax(classLogits(x.features, x.baseLogits, new Map())).get('topology')!);
        const { weights, surrogate: surr } = trainClassHeadReinforce(examples, { lr: 0.3, epochs: 1 });
        const after = examples.filter(x => x.chosenClass === 'topology')
            .map(x => classSoftmax(classLogits(x.features, x.baseLogits, weights)).get('topology')!);
        const mean = (xs: number[]) => xs.reduce((s, x) => s + x, 0) / xs.length;
        expect(mean(after)).toBeGreaterThan(mean(before));
        expect(surr.length).toBe(1);
    });
});
