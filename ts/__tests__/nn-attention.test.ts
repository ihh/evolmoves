/**
 * nn-attention — the cross-attention residual + its REINFORCE gradient.  The FD-gradient check is the
 * correctness gate: the analytic bilinear score-function gradient must match a finite difference of the
 * advantage-weighted log-prob objective, for both WQ and WK.
 */
import {
    initAttentionParams, attentionResidualLogits, attentionPolicyGradient, attentionObjective,
    trainAttention, AttnExample, AttentionParams,
} from '../nn/attach/attention';
import { seededRNG } from '../rng';

const D = 3, DCTX = 2, DCAND = 4;

function randParams(rng: () => number): AttentionParams {
    const p = initAttentionParams(D, DCTX, DCAND);
    for (let i = 0; i < p.WQ.length; i++) p.WQ[i] = (rng() - 0.5) * 0.4;
    for (let i = 0; i < p.WK.length; i++) p.WK[i] = (rng() - 0.5) * 0.4;
    return p;
}

function makeBatch(rng: () => number): { examples: AttnExample[]; advantages: number[] } {
    const examples: AttnExample[] = [], advantages: number[] = [];
    for (let e = 0; e < 5; e++) {
        const K = 3 + Math.floor(rng() * 3);
        const candFeatures = Array.from({ length: K }, () => Array.from({ length: DCAND }, () => rng() - 0.5));
        const baseLogits = Array.from({ length: K }, () => rng() - 0.5);
        const context = Array.from({ length: DCTX }, () => rng() - 0.5);
        examples.push({ candFeatures, context, baseLogits, chosenIdx: Math.floor(rng() * K) });
        advantages.push(rng() - 0.5);
    }
    return { examples, advantages };
}

describe('nn-attention — cross-attention residual + REINFORCE gradient', () => {
    test('zero params ⇒ residual identically 0 (base policy)', () => {
        const p = initAttentionParams(D, DCTX, DCAND);
        const { examples } = makeBatch(seededRNG(1));
        for (const x of attentionResidualLogits(examples[0].candFeatures, examples[0].context, p)) expect(x).toBe(0);
    });

    test('analytic gradient matches finite difference (WK and WQ)', () => {
        const rng = seededRNG(7);
        const { examples, advantages } = makeBatch(rng);
        const p = randParams(rng);
        const { gWQ, gWK } = attentionPolicyGradient(examples, advantages, p);
        const eps = 1e-5;
        const fd = (which: 'WQ' | 'WK', i: number): number => {
            const save = p[which][i];
            p[which][i] = save + eps; const op = attentionObjective(examples, advantages, p);
            p[which][i] = save - eps; const om = attentionObjective(examples, advantages, p);
            p[which][i] = save;
            return (op - om) / (2 * eps);
        };
        for (let i = 0; i < p.WK.length; i++) expect(gWK[i]).toBeCloseTo(fd('WK', i), 4);
        for (let i = 0; i < p.WQ.length; i++) expect(gWQ[i]).toBeCloseTo(fd('WQ', i), 4);
    });

    test('trainAttention ascends the advantage-weighted objective (from small-random init, not the zero saddle)', () => {
        const { examples, advantages } = makeBatch(seededRNG(3));
        // same seed ⇒ same init; `before` is the init objective, `after` is post-ascent.
        const p0 = trainAttention(examples, advantages, { d: D, Dctx: DCTX, Dcand: DCAND, epochs: 0, seed: 5 });
        const before = attentionObjective(examples, advantages, p0);
        const p = trainAttention(examples, advantages, { d: D, Dctx: DCTX, Dcand: DCAND, lr: 0.05, epochs: 150, seed: 5 });
        expect(attentionObjective(examples, advantages, p)).toBeGreaterThan(before);
    });

    test('an unscorable candidate (−Infinity feature 0) does not poison the residual or gradient', () => {
        const rng = seededRNG(9);
        const { examples, advantages } = makeBatch(rng);
        examples[0].candFeatures[1][0] = -Infinity;   // mark candidate 1 unscorable
        examples[0].baseLogits[1] = -Infinity;        // its base logit is −∞ too (prob 0)
        const p = randParams(rng);
        for (const x of attentionResidualLogits(examples[0].candFeatures, examples[0].context, p)) expect(Number.isNaN(x)).toBe(false);
        const { gWQ, gWK } = attentionPolicyGradient(examples, advantages, p);
        for (const x of gWK) expect(Number.isFinite(x)).toBe(true);
        for (const x of gWQ) expect(Number.isFinite(x)).toBe(true);
    });
});
