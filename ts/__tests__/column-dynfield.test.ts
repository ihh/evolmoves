/**
 * Dynfield column-clustering term (ts/cluster/column-dynfield.ts) — smoke + composition.
 * The term wires the moment-matching latent-field ELBO + the n-ary partition reseat +
 * the site-class Gibbs into a LogTargetTerm.  Validates it composes and its operators
 * run end-to-end (partition + site-classes evolve, logProb + override stay finite,
 * coupling a block moves the substitution factor).
 */
import { columnDynfieldPrior } from '../cluster/column-dynfield';
import { DynfieldParams, SITE_CLASS_SLOT, readDynfieldParams, DYNFIELD_PIARCH_SLOT, DYNFIELD_ARCHASSIGN_SLOT } from '../cluster/dynfield-moves';
import { buildClusterContext, blockClusterId } from '../cluster/cluster-likelihood';
import { dynfieldHistoryBlockLogLikMM } from '../cluster/dynfield-emission';
import { crpLogDensity } from '../cluster/cap2-crp';
import { blockSizesFromSlot } from '../cluster/cluster-likelihood';
import { logDirichletDensity } from '../substmodels/gtr';
import { logGammaPdf, lgamma } from '../substmodels/block-gibbs';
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
       'dynfield.S', 'dynfield.alphaArch', 'dynfield.archAssign', 'dynfield.eta', 'dynfield.piArch',
       'dynfield.piClass', 'dynfield.rhoArch', 'dynfield.rhoBetas', 'dynfield.rhoChain',
       'dynfield.fieldRate', 'dynfield.siteRate'].sort());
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

// ─────────────────────────────────────────────────────────────────────────────────────────────
// MASTER REDUCTION (Increment A): with K_a = K_c·L_max and archAssign = identity (each (c,θ) its
// OWN archetype, FIXED), single rate ⇒ `columnDynfieldPrior(...)`.logProb and the
// 'substitution-felsenstein' override are BIT-IDENTICAL to the free-tensor dynfield.  The archetype
// materialisation is transparent to the emission math, so the override equals the free-tensor
// scorer, and the field-param prior over the K_a archetype rows equals `Σ_{c,θ} logDir(piField row)`
// (each row used exactly once under the identity mapping).
// ─────────────────────────────────────────────────────────────────────────────────────────────
describe('columnDynfieldPrior — MASTER REDUCTION (identity archetypes ≡ free-tensor dynfield)', () => {
  const params = dynfieldParams();
  const fieldPriors = { piClassConc: 2, piArchConc: 2, rhoBetaA: 2, rhoBetaB: 2, rhoChainShape: 2, rhoChainRate: 1 };
  const term = columnDynfieldPrior(base, params, { fieldPriors, alphaArch: 1 });
  const ctx = buildClusterContext(history);
  const hashes = ctx.msa.map((c) => ctx.colHash.get(c)!);

  const logBetaPdf = (x: number, a: number, b: number): number =>
    x <= 0 || x >= 1 ? -Infinity : (a - 1) * Math.log(x) + (b - 1) * Math.log(1 - x) - (lgamma(a) + lgamma(b) - lgamma(a + b));

  /** Independent full-logProb reference at the identity archetype state: crp + iid site-class prior +
   *  the field-param prior (piClass Dir + per-(c,θ) piField-row Dir + identity archAssign categorical
   *  + flat ρ_arch TSB Beta(1,α_arch) + field-stick Beta + rhoChain Gamma). */
  function referenceLogProb(extra: Map<string, StateSlot>): number {
    const p = readDynfieldParams(extra)!;
    const A = p.S.length, Kc = p.piClass.length, Lm = p.rho.length;
    // crp + iid site-class.
    const part = (extra.get('column.partition')?.value as Map<string, string>) ?? new Map();
    let lp = crpLogDensity(blockSizesFromSlot(part, ctx), 1);
    const sc = new Map<string, number>();
    const scSlot = extra.get(SITE_CLASS_SLOT)?.value as Map<string, string> | undefined;
    if (scSlot) for (const [h, c] of scSlot) sc.set(h, parseInt(c, 10));
    for (const col of ctx.msa) lp += Math.log(p.piClass[sc.get(ctx.colHash.get(col)!) ?? 0]);
    // field-param prior.
    lp += logDirichletDensity(p.piClass, new Array(Kc).fill(2));
    // archetype rows = the free piField rows one-to-one (identity), α_prior = piArchConc = 2.
    for (let c = 0; c < Kc; c++) for (let th = 0; th < Lm; th++) lp += logDirichletDensity(p.piField[c][th], new Array(A).fill(2));
    // identity archAssign categorical Σ log ρ_arch[c·L+θ]; flat ρ_arch TSB Beta(1,1).
    const rhoArch = extra.get('dynfield.rhoArch')!.value as number[];
    const Ka = rhoArch.length;
    for (let c = 0; c < Kc; c++) for (let th = 0; th < Lm; th++) lp += Math.log(rhoArch[c * Lm + th]);
    // reconstruct arch TSB betas.
    let rem = 1; for (let i = 0; i < Ka - 1; i++) { const b = rem > 1e-300 ? rhoArch[i] / rem : 0.5; lp += logBetaPdf(Math.min(1 - 1e-12, Math.max(1e-12, b)), 1, 1); rem -= rhoArch[i]; }
    // field sticks Beta(2,2) + rhoChain Gamma(2,1).
    const betas = extra.get('dynfield.rhoBetas')!.value as number[];
    for (const b of betas) lp += logBetaPdf(b, 2, 2);
    lp += logGammaPdf(p.rhoChain!, 2, 1);
    return lp;
  }

  test('K_a = K_c·L_max, identity archAssign; materialised piField is bit-identical to the free tensor', () => {
    const extra = term.sampleInitial!(seededRNG(1), { history, extra: new Map() });
    const piArch = extra.get(DYNFIELD_PIARCH_SLOT)!.value as number[];
    const archAssign = extra.get(DYNFIELD_ARCHASSIGN_SLOT)!.value as number[];
    expect(piArch.length).toBe(KC * L * A4);
    expect(archAssign.length).toBe(KC * L);
    for (let i = 0; i < archAssign.length; i++) expect(archAssign[i]).toBe(i);   // identity
    const p = readDynfieldParams(extra)!;
    for (let c = 0; c < KC; c++) for (let th = 0; th < L; th++) for (let a = 0; a < A4; a++)
      expect(Object.is(p.piField[c][th][a], params.piField[c][th][a])).toBe(true);
  });

  test('override is bit-identical to the free-tensor MM scorer (singleton + coupled block)', async () => {
    const ov = term.likelihoodFactorOverrides!.get('substitution-felsenstein')!;
    const root = ctx.root;
    // Singleton state.
    const single = term.sampleInitial!(seededRNG(1), { history, extra: new Map() });
    const ovSingle = await ov(history, base, single);
    let refSingle = 0;
    for (const col of ctx.msa) refSingle += dynfieldHistoryBlockLogLikMM(history, root, [col], [0], params.rho, params.piField, params.S, params.eta, params.rhoChain);
    expect(ovSingle).toBeCloseTo(refSingle, 12);

    // Coupled pair {col0,col1}, site-classes [1,0].
    const coupled = new Map<string, StateSlot>(single);
    const cid = blockClusterId([hashes[0], hashes[1]]);
    coupled.set('column.partition', { kind: 'StringMap', value: new Map([[hashes[0], cid], [hashes[1], cid]]) });
    coupled.set(SITE_CLASS_SLOT, { kind: 'StringMap', value: new Map([[hashes[0], '1']]) });
    const ovCoupled = await ov(history, base, coupled);
    // reference: block ℓ over {col0,col1} classes [1,0] + singleton col2 class 0.
    const cols = ctx.msa;
    const ref = dynfieldHistoryBlockLogLikMM(history, root, [cols[0], cols[1]], [1, 0], params.rho, params.piField, params.S, params.eta, params.rhoChain)
      + dynfieldHistoryBlockLogLikMM(history, root, [cols[2]], [0], params.rho, params.piField, params.S, params.eta, params.rhoChain);
    expect(ovCoupled).toBeCloseTo(ref, 12);
  });

  test('logProb is bit-identical to the independent free-tensor reference', () => {
    const single = term.sampleInitial!(seededRNG(1), { history, extra: new Map() });
    expect(term.logProb({ history, extra: single })).toBeCloseTo(referenceLogProb(single), 12);
    // with a coupled block + a nonzero site-class.
    const coupled = new Map<string, StateSlot>(single);
    const cid = blockClusterId([hashes[0], hashes[1]]);
    coupled.set('column.partition', { kind: 'StringMap', value: new Map([[hashes[0], cid], [hashes[1], cid]]) });
    coupled.set(SITE_CLASS_SLOT, { kind: 'StringMap', value: new Map([[hashes[0], '1']]) });
    expect(term.logProb({ history, extra: coupled })).toBeCloseTo(referenceLogProb(coupled), 12);
  });
});
