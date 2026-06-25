/**
 * HR-P2c — the three C-mixture block-Gibbs operators (`cMixtureBlockGibbsPrior`,
 * LaTeX `\secref{subparamgibbsmix}`): mixing weights (full Dirichlet), per-class
 * profiles (uniformization-Dirichlet sub-simplex block), shared exchangeabilities
 * (pooled Gamma block).  Unit-level: term wiring + each operator proposes valid,
 * in-bounds state with a finite proposal ratio and leaves the slots it does not
 * own untouched.  Detailed-balance is validated separately (the DB harness).
 */
import { parseTreeAndMSA } from '../history';
import { TKF92Params, buildGtrRateMatrix } from '../tkf';
import { DenseRateMatrix, BlockyRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { StateSlot } from '../priors';
import { cMixtureBlockGibbsPrior, mixtureParamsFromRateMatrix } from '../substmodels/cmixture';

const dna: Alphabet = ['A', 'C', 'G', 'T'];
const baseDense = new DenseRateMatrix(createDummyAlphabetMapping(dna));
const exch = [1.0, 2.5, 0.6, 0.9, 1.1, 0.7];
const piA = [0.15, 0.30, 0.35, 0.20];
const piB = [0.40, 0.20, 0.25, 0.15];
const blocky = new BlockyRateMatrix(
  [buildGtrRateMatrix(exch, piA, baseDense, true), buildGtrRateMatrix(exch, piB, baseDense, true)],
  [0.4, 0.6],
);
const base: TKF92Params = { sub: blocky, indel: { lambda: 0.01, mu: 0.011, r: 0.5 } } as never;

const L = 16;
const history = parseTreeAndMSA('((A:0.2,B:0.3)X:0.15,(C:0.25,D:0.35)Y:0.2)Z;', new Map([
  ['A', 'ACGTACGTACGTACGT'], ['B', 'ACGTACGTACGAACGT'], ['C', 'ACGTTCGTACGTACGT'],
  ['D', 'ACGTACGAACGTAGGT'], ['X', '*'.repeat(L)], ['Y', '*'.repeat(L)], ['Z', '*'.repeat(L)],
]) as never, dna).history;
const mkRng = (s0: number) => { let s = s0; return () => { s = (s * 1103515245 + 12345) & 0x7fffffff; return s / 0x7fffffff; }; };

const blockSum = (v: number[], c: number, A: number) => v.slice(c * A, c * A + A).reduce((a, b) => a + b, 0);

describe('cMixtureBlockGibbsPrior: term wiring', () => {
  test('requires a BlockyRateMatrix base', () => {
    expect(() => cMixtureBlockGibbsPrior({ sub: baseDense, indel: base.indel } as never)).toThrow(/BlockyRateMatrix/);
  });

  test('sampleInitial seeds mix.* from the base mixture (weights/freqs/exch/normalize)', () => {
    const term = cMixtureBlockGibbsPrior(base);
    const slots = term.sampleInitial!(mkRng(1), { history, extra: new Map<string, StateSlot>() });
    expect((slots.get('mix.weights')!.value as number[]).length).toBe(2);
    expect((slots.get('mix.weights')!.value as number[]).reduce((a, b) => a + b, 0)).toBeCloseTo(1, 10);
    expect((slots.get('mix.frequencies')!.value as number[]).length).toBe(8);
    expect((slots.get('mix.exchangeabilities')!.value as number[]).length).toBe(6);
    expect((slots.get('mix.normalize')!.value as number[])[0]).toBe(1);
  });

  test('three operators with the documented default weights (1 / 1 / 0)', () => {
    const ops = cMixtureBlockGibbsPrior(base).operators!;
    expect(ops.map(o => o.name).sort()).toEqual(['mixExchGibbs', 'mixProfileGibbs', 'mixWeightGibbs']);
    expect(ops.find(o => o.name === 'mixWeightGibbs')!.weight).toBe(1);
    expect(ops.find(o => o.name === 'mixProfileGibbs')!.weight).toBe(1);
    expect(ops.find(o => o.name === 'mixExchGibbs')!.weight).toBe(0);
    expect(cMixtureBlockGibbsPrior(base, { weightExch: 3 }).operators!.find(o => o.name === 'mixExchGibbs')!.weight).toBe(3);
  });

  test('logProb sums Dirichlet(weights) + Σ_c Dirichlet(π_c) + Σ Gamma(exch) (finite); 0 when absent', () => {
    const term = cMixtureBlockGibbsPrior(base);
    const seed = mixtureParamsFromRateMatrix(blocky);
    const extra = new Map<string, StateSlot>([
      ['mix.weights', { kind: 'RealArray', value: seed.weights }],
      ['mix.frequencies', { kind: 'RealArray', value: seed.frequencies }],
      ['mix.exchangeabilities', { kind: 'RealArray', value: seed.exchangeabilities }],
    ]);
    expect(Number.isFinite(term.logProb!({ history, extra }))).toBe(true);
    expect(term.logProb!({ history, extra: new Map() })).toBe(0);
  });
});

describe('cMixtureBlockGibbsPrior: each operator proposes valid in-bounds state', () => {
  const term = cMixtureBlockGibbsPrior(base, { weightExch: 1, profileBlockSize: 3, exchBlockSize: 3 });

  function runOp(opName: string, seed: number) {
    const rng = mkRng(seed);
    const extra = term.sampleInitial!(rng, { history, extra: new Map<string, StateSlot>() });
    const op = term.operators!.find(o => o.name === opName)!;
    const { proposed, logHR } = op.propose({ history, extra }, rng);
    return { before: extra, after: proposed.extra, logHR };
  }

  test('mixWeightGibbs: weights stay a simplex; frequencies + exch untouched; finite logHR', () => {
    const { before, after, logHR } = runOp('mixWeightGibbs', 11);
    expect(Number.isFinite(logHR)).toBe(true);
    const w = after.get('mix.weights')!.value as number[];
    expect(w.length).toBe(2);
    for (const v of w) expect(v).toBeGreaterThan(0);
    expect(w.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 10);
    expect(after.get('mix.frequencies')).toBe(before.get('mix.frequencies'));   // slot object untouched
    expect(after.get('mix.exchangeabilities')).toBe(before.get('mix.exchangeabilities'));
  });

  test('mixProfileGibbs: each class block stays a simplex; weights + exch untouched; finite logHR', () => {
    const { before, after, logHR } = runOp('mixProfileGibbs', 23);
    expect(Number.isFinite(logHR)).toBe(true);
    const f = after.get('mix.frequencies')!.value as number[];
    expect(f.length).toBe(8);
    for (const v of f) expect(v).toBeGreaterThan(0);
    expect(blockSum(f, 0, 4)).toBeCloseTo(1, 9);          // class-0 block still a simplex
    expect(blockSum(f, 1, 4)).toBeCloseTo(1, 9);          // class-1 block still a simplex
    expect(after.get('mix.weights')).toBe(before.get('mix.weights'));
    expect(after.get('mix.exchangeabilities')).toBe(before.get('mix.exchangeabilities'));
  });

  test('mixExchGibbs: exch stay positive; weights + frequencies untouched; finite logHR', () => {
    const { before, after, logHR } = runOp('mixExchGibbs', 37);
    expect(Number.isFinite(logHR)).toBe(true);
    const e = after.get('mix.exchangeabilities')!.value as number[];
    expect(e.length).toBe(6);
    for (const v of e) expect(v).toBeGreaterThan(0);
    expect(after.get('mix.weights')).toBe(before.get('mix.weights'));
    expect(after.get('mix.frequencies')).toBe(before.get('mix.frequencies'));
  });

  test('adapt hooks move K/S without throwing (profile + exch)', () => {
    const ops = cMixtureBlockGibbsPrior(base, { weightExch: 1 }).operators!;
    for (const op of ops) op.adapt?.({ acceptanceRate: 0.6, iter: 100, isBurnIn: true });
    for (const op of ops) op.adapt?.({ acceptanceRate: 0.1, iter: 200, isBurnIn: true });
    expect(true).toBe(true);   // no throw; K/S are private, exercised by the DB run
  });
});
