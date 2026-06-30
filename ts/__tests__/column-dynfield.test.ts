/**
 * Dynfield column-clustering term (ts/cluster/column-dynfield.ts) — smoke + composition.
 * The term wires the moment-matching latent-field ELBO + the n-ary partition reseat +
 * the site-class Gibbs into a LogTargetTerm.  Validates it composes and its operators
 * run end-to-end (partition + site-classes evolve, logProb + override stay finite,
 * coupling a block moves the substitution factor).
 */
import { columnDynfieldPrior } from '../cluster/column-dynfield';
import { DynfieldParams, SITE_CLASS_SLOT } from '../cluster/dynfield-moves';
import { buildClusterContext, blockClusterId } from '../cluster/cluster-likelihood';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { parseTreeAndMSA } from '../history';
import { ChainState, StateSlot } from '../priors';
import { seededRNG } from '../rng';

const A4 = 4, KC = 2, L = 2;
const ALPH4 = '0123'.split('') as Alphabet;

function dynfieldParams(): DynfieldParams {
  const piField: number[][][] = [];
  for (let c = 0; c < KC; c++) {
    piField.push([]);
    for (let th = 0; th < L; th++) {
      const raw = Array.from({ length: A4 }, (_, a) => 1 + ((c * 53 + th * 17 + a * 7) % 11));
      const s = raw.reduce((u, v) => u + v, 0);
      piField[c].push(raw.map((v) => v / s));
    }
  }
  const S: number[][] = Array.from({ length: A4 }, () => new Array<number>(A4).fill(0));
  for (let i = 0; i < A4; i++) for (let j = 0; j < A4; j++) if (i !== j) { const mn = Math.min(i, j), mx = Math.max(i, j); S[i][j] = 1 + ((mn * 31 + mx * 13) % 17) * 0.2; }
  return { rho: [0.55, 0.45], piField, S, piClass: [0.6, 0.4], eta: 1, rhoChain: 0.7 };
}

function sub4(): DenseRateMatrix {
  const pi = new Array(A4).fill(1 / A4);
  const Q = new DenseRateMatrix(createDummyAlphabetMapping(ALPH4), pi);
  for (let i = 0; i < A4; i++) for (let j = 0; j < A4; j++) if (i !== j) Q.setRate(i, j, pi[j]);
  Q.setNegativeDiagonal();
  return Q;
}

const base: TKF92Params = { sub: sub4(), indel: { lambda: 0.05, mu: 0.06, r: 0.3 } };
const { history } = parseTreeAndMSA('((B:0.22,C:0.30)I:0.18,A:0.25)R;', new Map(Object.entries({ A: '013', B: '123', C: '203', I: '***', R: '***' })) as never, ALPH4);

describe('columnDynfieldPrior — composition + operators run end-to-end', () => {
  const params = dynfieldParams();

  test('the term builds with the right slots + a substitution-felsenstein override', () => {
    const term = columnDynfieldPrior(base, params);
    expect(term.name).toBe('columnDynfieldPrior');
    expect(term.stateSchema!.map((s) => s.slotName).sort()).toEqual(
      ['cluster.alphaZ', 'column.partition', 'column.siteClass',
       'dynfield.S', 'dynfield.eta', 'dynfield.piClass', 'dynfield.piField', 'dynfield.rhoBetas', 'dynfield.rhoChain']);
    expect(term.likelihoodFactorOverrides!.has('substitution-felsenstein')).toBe(true);
    expect(term.operators!.map((o) => o.name)).toContain('dynfield.siteClassGibbs');
    expect(term.operators!.map((o) => o.name)).toContain('cluster.reassignColumns');
  });

  test('override + logProb are finite at the initial (all-singleton, class-0) state', async () => {
    const term = columnDynfieldPrior(base, params);
    const extra = term.sampleInitial!(seededRNG(1), { history, extra: new Map() });
    const state: ChainState = { history, extra };
    const ov = term.likelihoodFactorOverrides!.get('substitution-felsenstein')!;
    const sub = await ov(history, base, extra);
    expect(Number.isFinite(sub)).toBe(true);
    expect(Number.isFinite(term.logProb(state))).toBe(true);
  });

  test('coupling a block + setting site-classes moves the substitution factor (sensitivity)', async () => {
    const term = columnDynfieldPrior(base, params);
    const ctx = buildClusterContext(history);
    const hashes = ctx.msa.map((c) => ctx.colHash.get(c)!);
    const ov = term.likelihoodFactorOverrides!.get('substitution-felsenstein')!;

    const singletonExtra = term.sampleInitial!(seededRNG(1), { history, extra: new Map() });
    const baseSub = await ov(history, base, singletonExtra);

    // pair {col0,col1} as one block, with site-classes [1,0,...].
    const coupledExtra = new Map<string, StateSlot>(singletonExtra);
    const cid = blockClusterId([hashes[0], hashes[1]]);
    coupledExtra.set('column.partition', { kind: 'StringMap', value: new Map([[hashes[0], cid], [hashes[1], cid]]) });
    coupledExtra.set(SITE_CLASS_SLOT, { kind: 'StringMap', value: new Map([[hashes[0], '1']]) });   // col0 → class 1
    const coupledSub = await ov(history, base, coupledExtra);
    expect(Number.isFinite(coupledSub)).toBe(true);
    expect(coupledSub).not.toBeCloseTo(baseSub, 6);   // pairing + class change moved the factor
  });

  test('reassign + site-class Gibbs sweeps run, evolve the state, keep logProb finite', () => {
    const term = columnDynfieldPrior(base, params, { reassignSubsample: 1, siteClassSubsample: 1 });
    const reassign = term.operators!.find((o) => o.name === 'cluster.reassignColumns')!;
    const classGibbs = term.operators!.find((o) => o.name === 'dynfield.siteClassGibbs')!;
    let state: ChainState = { history, extra: term.sampleInitial!(seededRNG(7), { history, extra: new Map() }) };
    const rng = seededRNG(20260630);
    let sawBlock = false, sawNonzeroClass = false;
    for (let s = 0; s < 8; s++) {
      state = reassign.propose(state, rng).proposed;       // gibbs: accept deterministically
      state = classGibbs.propose(state, rng).proposed;
      expect(Number.isFinite(term.logProb(state))).toBe(true);
      const part = state.extra.get('column.partition')!.value as Map<string, string>;
      if ([...part.values()].some((v) => v.includes(':'))) sawBlock = true;
      const sc = state.extra.get(SITE_CLASS_SLOT)!.value as Map<string, string>;
      if (sc.size > 0) sawNonzeroClass = true;
    }
    expect(sawBlock).toBe(true);            // the partition sampler formed at least one block
    expect(sawNonzeroClass).toBe(true);     // the site-class sampler moved a column off class 0
  });
});
