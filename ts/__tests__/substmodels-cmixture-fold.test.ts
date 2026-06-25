/**
 * HR-P2b — the site-class mixture state fold: the `mix.*` canonical slots, the
 * shared `mixtureRateMatrixFromSlots` builder, and the `mixtureParamsFromRateMatrix`
 * seed decomposition (LaTeX `\secref{subparamgibbsmix}`).
 *
 * Validates that seeding a chain from a profile-mixture model and folding the
 * `mix.*` slots back reproduces that model exactly (the round-trip property that
 * makes seeding from LG+C faithful), plus the mutual-exclusion guards against the
 * `gtr.*` / `rates.*` sub-model slots.
 */
import { parseTreeAndMSA } from '../history';
import { TKF92Params, tkf92ParamsFromState, buildGtrRateMatrix, mixtureRateMatrixFromSlots } from '../tkf';
import { DenseRateMatrix, BlockyRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { StateSlot } from '../priors';
import { makeTargetLogLikelihoodComponents } from '../mcmc';
import { mixtureParamsFromRateMatrix } from '../substmodels/cmixture';

const dna: Alphabet = ['A', 'C', 'G', 'T'];
const mapping = createDummyAlphabetMapping(dna);
const baseDense = new DenseRateMatrix(mapping);   // alphabet-mapping carrier for the builder

// A shared-exchangeability 2-class profile mixture (LG+C structure), each class
// unit-rate-normalised — the form the fold reconstructs.
const exch = [1.0, 2.5, 0.6, 0.9, 1.1, 0.7];     // 6 shared exchangeabilities (i<j)
const piA = [0.15, 0.30, 0.35, 0.20];
const piB = [0.40, 0.20, 0.25, 0.15];
const weights = [0.4, 0.6];
const classA = buildGtrRateMatrix(exch, piA, baseDense, true);
const classB = buildGtrRateMatrix(exch, piB, baseDense, true);
const blocky = new BlockyRateMatrix([classA, classB], weights);

const L = 16;
const seqs = new Map<string, string>([
  ['A', 'ACGTACGTACGTACGT'], ['B', 'ACGTACGTACGAACGT'],
  ['C', 'ACGTTCGTACGTACGT'], ['D', 'ACGTACGAACGTAGGT'],
  ['X', '*'.repeat(L)], ['Y', '*'.repeat(L)], ['Z', '*'.repeat(L)],
]);
const history = parseTreeAndMSA('((A:0.2,B:0.3)X:0.15,(C:0.25,D:0.35)Y:0.2)Z;', seqs as never, dna).history;

describe('mixture fold: mix.* slots → BlockyRateMatrix', () => {
  test('mixtureParamsFromRateMatrix decomposes weights / per-class π / shared exch', () => {
    const got = mixtureParamsFromRateMatrix(blocky);
    expect(got.weights[0]).toBeCloseTo(0.4, 10);
    expect(got.weights[1]).toBeCloseTo(0.6, 10);
    for (let i = 0; i < 4; i++) {
      expect(got.frequencies[i]).toBeCloseTo(piA[i], 10);          // class 0 block
      expect(got.frequencies[4 + i]).toBeCloseTo(piB[i], 10);      // class 1 block
    }
    // shared exch simplex-normalised (∝ original)
    const Z = exch.reduce((a, b) => a + b, 0);
    for (let e = 0; e < 6; e++) expect(got.exchangeabilities[e]).toBeCloseTo(exch[e] / Z, 10);
  });

  test('the fold rebuilds a C-class BlockyRateMatrix with matching weights + per-class π', () => {
    const got = mixtureParamsFromRateMatrix(blocky);
    const extra = new Map<string, StateSlot>([
      ['mix.weights', { kind: 'RealArray', value: got.weights }],
      ['mix.frequencies', { kind: 'RealArray', value: got.frequencies }],
      ['mix.exchangeabilities', { kind: 'RealArray', value: got.exchangeabilities }],
    ]);
    const base: TKF92Params = { sub: blocky, indel: { lambda: 0.01, mu: 0.011, r: 0.5 } } as never;
    const folded = tkf92ParamsFromState(extra, base).sub as BlockyRateMatrix;
    expect(folded).toBeInstanceOf(BlockyRateMatrix);
    expect(folded.getNumClasses()).toBe(2);
    expect(folded.getClassWeight(0)).toBeCloseTo(0.4, 10);
    expect(folded.getClassWeight(1)).toBeCloseTo(0.6, 10);
    for (let i = 0; i < 4; i++) {
      expect(folded.getClassDense(0).getEqmProbs()[i]).toBeCloseTo(piA[i], 10);
      expect(folded.getClassDense(1).getEqmProbs()[i]).toBeCloseTo(piB[i], 10);
    }
  });

  test('round-trip reproduces the model: folded substitution logL == original (seed faithfulness)', async () => {
    const got = mixtureParamsFromRateMatrix(blocky);
    const extra = new Map<string, StateSlot>([
      ['mix.weights', { kind: 'RealArray', value: got.weights }],
      ['mix.frequencies', { kind: 'RealArray', value: got.frequencies }],
      ['mix.exchangeabilities', { kind: 'RealArray', value: got.exchangeabilities }],
    ]);
    const base: TKF92Params = { sub: blocky, indel: { lambda: 0.01, mu: 0.011, r: 0.5 } } as never;
    const folded = tkf92ParamsFromState(extra, base);
    const origL = (await makeTargetLogLikelihoodComponents(base)(history)).logSub;
    const foldL = (await makeTargetLogLikelihoodComponents(folded)(history)).logSub;
    expect(foldL).toBeCloseTo(origL, 8);
  });

  test('mix.normalize default-on: each folded class Q_c has unit expected rate', () => {
    const got = mixtureParamsFromRateMatrix(blocky);
    const extra = new Map<string, StateSlot>([
      ['mix.weights', { kind: 'RealArray', value: got.weights }],
      ['mix.frequencies', { kind: 'RealArray', value: got.frequencies }],
      ['mix.exchangeabilities', { kind: 'RealArray', value: got.exchangeabilities }],
    ]);
    const base: TKF92Params = { sub: blocky, indel: { lambda: 0.01, mu: 0.011, r: 0.5 } } as never;
    const folded = tkf92ParamsFromState(extra, base).sub as BlockyRateMatrix;
    for (let c = 0; c < 2; c++) {
      const Q = folded.getClassDense(c).getMatrix(), pi = folded.getClassDense(c).getEqmProbs();
      let rate = 0; for (let i = 0; i < 4; i++) rate -= pi[i] * (Q.get([i, i]) as number);
      expect(rate).toBeCloseTo(1, 9);
    }
  });

  test('mixtureRateMatrixFromSlots throws on a C·k frequency-length mismatch', () => {
    expect(() => mixtureRateMatrixFromSlots([0.5, 0.5], [0.25, 0.25, 0.25, 0.25] /* only 1 class */, exch, baseDense)).toThrow(/C·k/);
  });
});

describe('mixture fold: mutual exclusion + partial-slot guards', () => {
  const got = mixtureParamsFromRateMatrix(blocky);
  const base: TKF92Params = { sub: blocky, indel: { lambda: 0.01, mu: 0.011, r: 0.5 } } as never;
  const mkMix = () => new Map<string, StateSlot>([
    ['mix.weights', { kind: 'RealArray', value: got.weights }],
    ['mix.frequencies', { kind: 'RealArray', value: got.frequencies }],
    ['mix.exchangeabilities', { kind: 'RealArray', value: got.exchangeabilities }],
  ]);

  test('a mix.* slot present without its mates throws', () => {
    const extra = new Map<string, StateSlot>([['mix.weights', { kind: 'RealArray', value: got.weights }]]);
    expect(() => tkf92ParamsFromState(extra, base)).toThrow(/must all be present together/);
  });

  test('mix.* together with gtr.* throws (mutually exclusive sub-models)', () => {
    const extra = mkMix();
    extra.set('gtr.exchangeabilities', { kind: 'RealArray', value: [0.1, 0.2, 0.1, 0.2, 0.3, 0.1] });
    extra.set('gtr.frequencies', { kind: 'RealArray', value: [0.25, 0.25, 0.25, 0.25] });
    expect(() => tkf92ParamsFromState(extra, base)).toThrow(/mutually exclusive with the `gtr/);
  });

  test('mix.* together with rates.* (+Γ/+I) throws', () => {
    const extra = mkMix();
    extra.set('rates.invariantFraction', { kind: 'RealArray', value: [0.2] });
    expect(() => tkf92ParamsFromState(extra, base)).toThrow(/mutually exclusive with the `rates/);
  });
});
