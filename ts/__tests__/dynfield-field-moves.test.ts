/**
 * Dynfield FIELD-PARAMETER moves (ts/cluster/dynfield-field-moves.ts) — FAST gates (Increment A).
 *
 *  (A) `piClassGibbs` is the EXACT conjugate full conditional `Dirichlet(α + counts)` (mean+spread).
 *  (B) the archetype/field-param operators preserve slot validity (piArch rows stay simplices,
 *      archAssign stays integer, ρ_arch/ρ_chain positive, β∈(0,1)).
 *  (C) each Gibbs op (piClass, archReassign, rhoArchTsb) runs + evolves its slot.
 *
 * The heavy DETAILED-BALANCE gates are `_stat_dynfield_piarch_db` (the tempered block HR-Gibbs on
 * π^(k)) and `_stat_dynfield_rhochain_db` (the metropolized ρ_chain proposal), both excluded here.
 */
import { columnDynfieldPrior } from '../cluster/column-dynfield';
import {
  DynfieldParams, readDynfieldParams, readArchState,
  DYNFIELD_PICLASS_SLOT, DYNFIELD_PIARCH_SLOT, DYNFIELD_ARCHASSIGN_SLOT, DYNFIELD_RHOARCH_SLOT,
  DYNFIELD_RHOBETAS_SLOT, DYNFIELD_RHOCHAIN_SLOT, DYNFIELD_S_SLOT,
} from '../cluster/dynfield-moves';
import {
  piClassGibbsOperator, PiArchBlockGibbsOperator, RhoChainSlideOperator, RhoBetaSlideOperator,
  rhoChainGibbsOperator, archReassignGibbsOperator, rhoArchTsbGibbsOperator,
} from '../cluster/dynfield-field-moves';
import { buildClusterContext, blockClusterId } from '../cluster/cluster-likelihood';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { parseTreeAndMSA } from '../history';
import { seededRNG } from '../rng';
import { ChainState, StateSlot } from '../priors';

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
const ctx = buildClusterContext(history);
const hashes = ctx.msa.map((c) => ctx.colHash.get(c)!);

describe('dynfield field-parameter moves (fast, archetype-DP)', () => {
  const params = dynfieldParams();
  const term = columnDynfieldPrior(base, params, { piClassWeight: 1, piArchWeight: 1, rhoWeight: 1, rhoChainGibbsWeight: 1 });
  // Seed with a COUPLED block so the HR E-step has bridge information (a singleton block has ≥2
  // observed leaves too, but a coupled block exercises the multi-column path).
  const init0 = term.sampleInitial!(seededRNG(3), { history, extra: new Map() });
  const cid = blockClusterId(hashes);
  const init = new Map(init0);
  init.set('column.partition', { kind: 'StringMap', value: new Map(hashes.map((h) => [h, cid])) });

  test('(A) piClassGibbs draws the exact conjugate Dirichlet(α + counts)', () => {
    const extra = term.sampleInitial!(seededRNG(1), { history, extra: new Map() });
    extra.set('column.siteClass', { kind: 'StringMap', value: new Map([[hashes[1], '1'], [hashes[2], '1']]) });
    const op = piClassGibbsOperator({ weight: 1 });
    const rng = seededRNG(7);
    let m0 = 0, m0sq = 0; const N = 30000;
    for (let i = 0; i < N; i++) {
      const out = op.propose({ history, extra }, rng);
      const pc = out.proposed.extra.get(DYNFIELD_PICLASS_SLOT)!.value as number[];
      m0 += pc[0]; m0sq += pc[0] * pc[0];
      expect(Math.abs(pc[0] + pc[1] - 1)).toBeLessThan(1e-9);
    }
    const mean = m0 / N, varEmp = m0sq / N - mean * mean;
    expect(Math.abs(mean - 0.4)).toBeLessThan(0.01);       // Dir([2,3]) E[x0]=0.4
    expect(Math.abs(varEmp - 0.04)).toBeLessThan(0.006);
  });

  test('(B) piArchBlockGibbs + rhoChain MH + rhoBeta MH preserve slot validity', () => {
    const rng = seededRNG(5);
    let extra = new Map(init);
    const ops = [new PiArchBlockGibbsOperator(A4, 1, 4, 40, 1), new RhoChainSlideOperator(0.4, 1), new RhoBetaSlideOperator(0.4, 1), rhoChainGibbsOperator({ weight: 1 })];
    for (let i = 0; i < 200; i++) {
      const op = ops[i % ops.length];
      const { proposed, logHR } = op.propose({ history, extra }, rng);
      expect(Number.isFinite(logHR)).toBe(true);
      extra = proposed.extra;   // accept unconditionally — just exercising validity
      const arch = readArchState(extra)!;
      const Ka = Math.round(arch.piArchFlat.length / A4);
      for (let k = 0; k < Ka; k++) { let s = 0; for (let a = 0; a < A4; a++) { const v = arch.piArchFlat[k * A4 + a]; expect(v).toBeGreaterThan(0); s += v; } expect(Math.abs(s - 1)).toBeLessThan(1e-9); }
      for (const b of extra.get(DYNFIELD_RHOBETAS_SLOT)!.value as number[]) { expect(b).toBeGreaterThan(0); expect(b).toBeLessThan(1); }
      expect((extra.get(DYNFIELD_RHOCHAIN_SLOT)!.value as number[])[0]).toBeGreaterThan(0);
    }
  });

  test('(C) archReassign + rhoArchTsb Gibbs run and keep the archetype state valid', () => {
    const rng = seededRNG(11);
    let extra = new Map(init);
    const reassign = archReassignGibbsOperator({ weight: 1 });
    const rhoArchG = rhoArchTsbGibbsOperator({ weight: 1 });
    for (let i = 0; i < 40; i++) {
      extra = reassign.propose({ history, extra }, rng).proposed.extra;
      extra = rhoArchG.propose({ history, extra }, rng).proposed.extra;
      const arch = readArchState(extra)!;
      const Ka = Math.round(arch.piArchFlat.length / A4);
      for (const k of extra.get(DYNFIELD_ARCHASSIGN_SLOT)!.value as number[]) { expect(Number.isInteger(k)).toBe(true); expect(k).toBeGreaterThanOrEqual(0); expect(k).toBeLessThan(Ka); }
      const ra = extra.get(DYNFIELD_RHOARCH_SLOT)!.value as number[];
      expect(Math.abs(ra.reduce((a, b) => a + b, 0) - 1)).toBeLessThan(1e-9);
      for (const v of ra) expect(v).toBeGreaterThanOrEqual(0);
    }
  });

  test('field-param slots round-trip (shape recovery from slot lengths)', () => {
    const p = readDynfieldParams(init)!;
    expect(p.S.length).toBe(A4);
    expect(p.S[0].length).toBe(A4);
    expect((init.get(DYNFIELD_S_SLOT)!.value as number[]).length).toBe(A4 * A4);
    expect(p.piClass.length).toBe(KC);
    expect(p.rho.length).toBe(L);
    expect((init.get(DYNFIELD_PIARCH_SLOT)!.value as number[]).length).toBe(KC * L * A4);   // K_a = K_c·L
  });
});
