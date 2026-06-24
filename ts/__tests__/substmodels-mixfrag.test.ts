/**
 * MixFrag indel-scoring reduce-checks (LaTeX Appendix `\secref{mixfrag}`).
 *
 * The load-bearing correctness gates for the MixFrag port:
 *   1. F=1 transition matrix ≡ TKF92 (`\jointpairmatrix`) bit-for-bit.
 *   2. F=1 gap probability ≡ `logPairAlignGapProb` (DP vs `₂F₁`) to f64 round-off.
 *   3. F=1 marginal length ≡ `tkf92RootLengthLogProb`.
 *   4. F=2 with `exts=[r,r]` ≡ TKF92(r) — a mixture of identical geometrics is
 *      that geometric, so this MUST match TKF92(r); it exercises the real F>1
 *      machinery (2F-state gap forward, F×F matrix-chain, phase-type length).
 *   5. F=2 generic sanity: stochastic rows, normalised length distribution.
 */

import {
  TKF92Params,
  TKF92IndelParams,
  ComputeTKFProbs,
  TKF92JointPairHMM,
  tkf92RootLengthLogProb,
} from '../tkf';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping } from '../sequence';
import { logPairAlignGapProb } from '../hmm';
import { PairwiseAlignment } from '../pairalign';
import { logSumExp } from '../mathutil';
import {
  mixfragPairTransLog,
  logMixFragPairGapProb,
  mixfragMarginalLengthLogProb,
  mixfragPairIndex,
  validateMixFragMixture,
  mixfragIndelTarget,
  clearMixfragCache,
} from '../substmodels/mixfrag';
import { makeTargetLogLikelihoodComponents } from '../mcmc';
import {
  collectLikelihoodFactorOverrides, validateLikelihoodOverrideOwnership,
  collectMoveWeightOverrides, validateMoveWeightOverrideOwnership,
  isFactorOverriding, isMoveWeighting, isStateful, isDecomposable,
} from '../priors';
import { indelRatesPrior } from '../substmodels/indel-rates';
import { assertCloneableTermSpec, buildTerm } from '../term-codec';
import { SimulateHistory } from '../simulator';
import { parseNewick } from '../tree';
import { mersenneTwisterRNG } from '../rng';
import { History } from '../history';

describe('MixFrag indel scoring', () => {
  // A simple DNA-ish substitution model (only its alphabet matters for the
  // indel/transitions-only path; emissions are never read here).
  const rateMatrix = new DenseRateMatrix(createDummyAlphabetMapping(['A', 'C', 'G', 'T']));
  rateMatrix.setRate(0, 1, 0.1); rateMatrix.setRate(0, 2, 0.2); rateMatrix.setRate(0, 3, 0.3);
  rateMatrix.setRate(1, 0, 0.1); rateMatrix.setRate(1, 2, 0.4); rateMatrix.setRate(1, 3, 0.2);
  rateMatrix.setRate(2, 0, 0.2); rateMatrix.setRate(2, 1, 0.4); rateMatrix.setRate(2, 3, 0.1);
  rateMatrix.setRate(3, 0, 0.3); rateMatrix.setRate(3, 1, 0.2); rateMatrix.setRate(3, 2, 0.1);
  rateMatrix.setNegativeDiagonal();

  const mkParams = (lambda: number, mu: number, r: number): TKF92Params => ({
    sub: rateMatrix,
    indel: { lambda, mu, r } as TKF92IndelParams,
  });

  const LAMBDA = 0.1, MU = 0.2, R = 0.5, T = 0.7;

  // Fixtures spanning the gap structures the DP must marginalise.
  const fixtures: Array<{ name: string; align: PairwiseAlignment; lenX: number; lenY: number }> = [
    { name: 'match-only', align: new PairwiseAlignment([[0, 0], [1, 1], [2, 2]], 3, 3), lenX: 3, lenY: 3 },
    { name: 'single insert', align: new PairwiseAlignment([[0, 0], [1, 2], [2, 3]], 3, 4), lenX: 3, lenY: 4 },
    { name: 'single delete', align: new PairwiseAlignment([[0, 0], [2, 1], [3, 2]], 4, 3), lenX: 4, lenY: 3 },
    // Gap between match0 and match1 has BOTH 2 deletes and 1 insert (i=2,j=1):
    // the case where the 2D ordering marginalisation actually matters.
    { name: 'adjacent ins+del', align: new PairwiseAlignment([[0, 0], [3, 2], [4, 3]], 5, 4), lenX: 5, lenY: 4 },
    // Leading + trailing gaps, no interior match coupling.
    { name: 'flanking gaps', align: new PairwiseAlignment([[1, 2], [2, 3]], 4, 5), lenX: 4, lenY: 5 },
    { name: 'no matches (K=0)', align: new PairwiseAlignment([], 2, 3), lenX: 2, lenY: 3 },
  ];

  describe('reduce to TKF92 at F=1', () => {
    it('transition matrix is bit-for-bit identical to TKF92', () => {
      const params = mkParams(LAMBDA, MU, R);
      const tkf = new TKF92JointPairHMM(params, T, true).getLogTransitionMatrix();
      const probs = ComputeTKFProbs(params, T, true);
      const mix = mixfragPairTransLog(probs, { exts: [R], weights: [1] });
      // At F=1 the MixFrag indices (0,1,2,3,4) coincide with SMIDE.
      expect(mix.length).toBe(5);
      for (let i = 0; i < 5; i++) {
        for (let j = 0; j < 5; j++) {
          expect(mix[i][j]).toBe(tkf[i][j]); // exact (same logAddExp / log1p path)
        }
      }
    });

    it('gap probability equals logPairAlignGapProb (DP vs ₂F₁)', () => {
      const params = mkParams(LAMBDA, MU, R);
      const hmm = new TKF92JointPairHMM(params, T, true);
      const mix = mixfragPairTransLog(ComputeTKFProbs(params, T, true), { exts: [R], weights: [1] });
      for (const fx of fixtures) {
        const ref = logPairAlignGapProb(hmm, fx.align, fx.lenX, fx.lenY);
        const got = logMixFragPairGapProb(mix, fx.align, fx.lenX, fx.lenY);
        expect(got).toBeCloseTo(ref, 10);
      }
    });

    it('marginal length equals tkf92RootLengthLogProb', () => {
      const indel: TKF92IndelParams = { lambda: LAMBDA, mu: MU, r: R };
      for (const L of [0, 1, 2, 3, 5, 10, 25]) {
        const ref = tkf92RootLengthLogProb(L, indel);
        const got = mixfragMarginalLengthLogProb(L, LAMBDA, MU, { exts: [R], weights: [1] });
        expect(got).toBeCloseTo(ref, 12);
      }
    });
  });

  describe('F=2 with identical extensions reduces to TKF92(r)', () => {
    // exts=[r,r]: a mixture of identical geometrics is that geometric, so every
    // marginalised indel score must equal TKF92(r), regardless of weights. This
    // runs the genuine F>1 paths (2F=4 indel states, 2×2 matrix-chain).
    const weights = [0.3, 0.7];

    it('gap probability matches TKF92(r)', () => {
      const params = mkParams(LAMBDA, MU, R);
      const hmm = new TKF92JointPairHMM(params, T, true);
      const mix = mixfragPairTransLog(ComputeTKFProbs(params, T, true), { exts: [R, R], weights });
      expect(mix.length).toBe(3 * 2 + 2); // 8 states
      for (const fx of fixtures) {
        const ref = logPairAlignGapProb(hmm, fx.align, fx.lenX, fx.lenY);
        const got = logMixFragPairGapProb(mix, fx.align, fx.lenX, fx.lenY);
        expect(got).toBeCloseTo(ref, 9);
      }
    });

    it('marginal length matches TKF92(r)', () => {
      const indel: TKF92IndelParams = { lambda: LAMBDA, mu: MU, r: R };
      for (const L of [0, 1, 2, 5, 12]) {
        const ref = tkf92RootLengthLogProb(L, indel);
        const got = mixfragMarginalLengthLogProb(L, LAMBDA, MU, { exts: [R, R], weights });
        expect(got).toBeCloseTo(ref, 10);
      }
    });
  });

  describe('F=2 generic sanity', () => {
    const mixture = { exts: [0.4139631, 0.8603085], weights: [0.7008607, 0.2991393] }; // trained F=2

    it('every emitting row of the transition matrix is stochastic', () => {
      const probs = ComputeTKFProbs(mkParams(LAMBDA, MU, R), T, true);
      const mix = mixfragPairTransLog(probs, mixture);
      const { E } = mixfragPairIndex(2);
      for (let i = 0; i < mix.length; i++) {
        if (i === E) continue; // E is absorbing (all −∞)
        const rowSum = Math.exp(logSumExp(mix[i]));
        expect(rowSum).toBeCloseTo(1, 9);
      }
    });

    it('the equilibrium length distribution normalises to 1', () => {
      const terms: number[] = [];
      for (let L = 0; L <= 400; L++) terms.push(mixfragMarginalLengthLogProb(L, LAMBDA, MU, mixture));
      expect(Math.exp(logSumExp(terms))).toBeCloseTo(1, 6);
    });

    it('gap probabilities are finite log-probabilities (≤ 0)', () => {
      const mix = mixfragPairTransLog(ComputeTKFProbs(mkParams(LAMBDA, MU, R), T, true), mixture);
      for (const fx of fixtures) {
        const lp = logMixFragPairGapProb(mix, fx.align, fx.lenX, fx.lenY);
        expect(Number.isFinite(lp)).toBe(true);
        expect(lp).toBeLessThanOrEqual(1e-9);
      }
    });

    it('validateMixFragMixture rejects malformed mixtures', () => {
      expect(() => validateMixFragMixture({ exts: [0.5], weights: [0.5, 0.5] })).toThrow();
      expect(() => validateMixFragMixture({ exts: [1.0], weights: [1] })).toThrow(); // r=1 invalid
      expect(() => validateMixFragMixture({ exts: [0.5, 0.5], weights: [0.3, 0.3] })).toThrow(); // Σw≠1
      expect(() => validateMixFragMixture({ exts: [0.4, 0.8], weights: [0.3, 0.7] })).not.toThrow();
    });
  });
});

describe('MixFrag plugin term (end-to-end)', () => {
  function dnaParams(lambda = 0.1, mu = 0.13, r = 0.6): TKF92Params {
    const rate = new DenseRateMatrix(createDummyAlphabetMapping(['A', 'C', 'G', 'T']));
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) rate.setRate(i, j, 0.25);
    rate.setNegativeDiagonal();
    return { sub: rate, indel: { lambda, mu, r } };
  }
  function gappyHistory(params: TKF92Params, seed = 9): History {
    const { tree, branchLengths, nodeNames } = parseNewick('((A:0.5,B:0.5):0.3,(C:0.5,D:0.5):0.3)R:0;');
    const nameToNode = new Map<string, number>(), nodeToName = new Map<number, string>();
    nodeNames.forEach((nm, i) => { nameToNode.set(nm, i); nodeToName.set(i, nm); });
    return SimulateHistory(mersenneTwisterRNG(seed), tree, branchLengths, nameToNode.get('R')!, { nameToNode, nodeToName }, params, 200);
  }
  const indelOf = (params: TKF92Params, h: History, overrides?: Map<string, never>) =>
    makeTargetLogLikelihoodComponents(params, overrides ? { factorOverrides: overrides } : undefined)(h);

  it('F=1 MixFrag term reproduces the base TKF92 indel factor (substitution untouched)', async () => {
    const params = dnaParams();
    const h = gappyHistory(params);
    const base = await indelOf(params, h);
    const fo = collectLikelihoodFactorOverrides([mixfragIndelTarget({ mixture: { exts: [params.indel.r], weights: [1] } })])!;
    const mix = await indelOf(params, h, fo as Map<string, never>);
    expect(mix.logIndel).toBeCloseTo(base.logIndel, 8); // DP vs ₂F₁ over the whole history
    expect(mix.logSub).toBe(base.logSub);               // substitution factor unchanged
  });

  it('F=2 with identical extensions reproduces the base TKF92 indel factor', async () => {
    const params = dnaParams();
    const h = gappyHistory(params);
    const base = await indelOf(params, h);
    const mixture = { exts: [params.indel.r, params.indel.r], weights: [0.3, 0.7] };
    const fo = collectLikelihoodFactorOverrides([mixfragIndelTarget({ mixture })])!;
    const mix = await indelOf(params, h, fo as Map<string, never>);
    expect(mix.logIndel).toBeCloseTo(base.logIndel, 7);
    expect(mix.logSub).toBe(base.logSub);
  });

  it('the term spec round-trips through the worker codec', () => {
    const spec = { type: 'mixfrag' as const, opts: { mixture: { exts: [0.41, 0.86], weights: [0.7, 0.3] } } };
    expect(() => assertCloneableTermSpec(spec)).not.toThrow();
    const term = buildTerm(spec);
    expect(term.name).toBe('mixfrag-indel');
    expect(term.likelihoodFactorOverrides?.has('indel-pairhmm')).toBe(true);
    expect(() => validateLikelihoodOverrideOwnership([term])).not.toThrow();
  });

  it('the per-branch cache is bit-identical to cache-off (and deterministic on re-eval)', async () => {
    const params = dnaParams();
    const h = gappyHistory(params);
    const fo = collectLikelihoodFactorOverrides([
      mixfragIndelTarget({ mixture: { exts: [0.41, 0.86], weights: [0.7, 0.3] } }),
    ])! as Map<string, never>;
    clearMixfragCache();
    const cold = await indelOf(params, h, fo); // cache miss → populate
    const warm = await indelOf(params, h, fo); // every branch a cache hit
    process.env.EVOLMOVES_DISABLE_MIXFRAG_CACHE = '1';
    const off = await indelOf(params, h, fo); // cache bypassed
    delete process.env.EVOLMOVES_DISABLE_MIXFRAG_CACHE;
    expect(warm.logIndel).toBe(cold.logIndel); // memo is deterministic
    expect(off.logIndel).toBe(cold.logIndel); // and bit-identical to recompute
  });

  it('declares a move-weight override that zeroes the inert indel-r move', () => {
    const mix = mixfragIndelTarget({ mixture: { exts: [0.4, 0.8], weights: [0.5, 0.5] } });
    expect(mix.moveWeightOverrides?.get('indelRSlide')).toBe(0); // r is inert under MixFrag
    const indel = indelRatesPrior({ init: { lambda: 0.1, mu: 0.2, r: 0.5 } }); // owns the indelRSlide operator
    expect(collectMoveWeightOverrides([mix, indel])?.get('indelRSlide')).toBe(0);
    expect(() => validateMoveWeightOverrideOwnership([mix, indel])).not.toThrow();
    // two terms overriding the same operator ⇒ throws
    expect(() => validateMoveWeightOverrideOwnership([mix, { ...mix, name: 'mix2' }])).toThrow();
  });

  it('satisfies the FactorOverriding + MoveWeighting capability facets (R3)', () => {
    const t = mixfragIndelTarget({ mixture: { exts: [0.4, 0.8], weights: [0.5, 0.5] } });
    expect(isFactorOverriding(t)).toBe(true);
    expect(isMoveWeighting(t)).toBe(true);
    expect(isStateful(t)).toBe(false); // fixed mixture ⇒ no own sampled state
    expect(isDecomposable(t)).toBe(false);
    // a stateful param-sampling term is the complementary shape
    const ind = indelRatesPrior({ init: { lambda: 0.1, mu: 0.2, r: 0.5 } });
    expect(isStateful(ind)).toBe(true);
    expect(isFactorOverriding(ind)).toBe(false);
  });
});
