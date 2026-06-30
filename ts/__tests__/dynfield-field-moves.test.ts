/**
 * Dynfield FIELD-PARAMETER moves (ts/cluster/dynfield-field-moves.ts) — FAST gates.
 *
 *  (A) `piClassGibbs` is the EXACT conjugate full conditional: with the site-classes held fixed,
 *      its draws are `Dirichlet(α + counts)` (mean + spread match).
 *  (C) every op preserves slot validity (simplex rows stay simplices, β∈(0,1), ρ_chain>0).
 *
 * The chain-vs-IS-from-prior DETAILED-BALANCE gate for the three MH moves is the heavier
 * `_stat_dynfield_field_db.test.ts` (excluded from the fast suite).
 */
import { columnDynfieldPrior } from '../cluster/column-dynfield';
import {
  DynfieldParams, readDynfieldParams,
  DYNFIELD_PICLASS_SLOT, DYNFIELD_PIFIELD_SLOT, DYNFIELD_RHOBETAS_SLOT, DYNFIELD_RHOCHAIN_SLOT, DYNFIELD_S_SLOT,
} from '../cluster/dynfield-moves';
import { piClassGibbsOperator, RhoChainSlideOperator, RhoBetaSlideOperator, PiFieldSlideOperator } from '../cluster/dynfield-field-moves';
import { buildClusterContext } from '../cluster/cluster-likelihood';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { parseTreeAndMSA } from '../history';
import { seededRNG } from '../rng';
import { ChainState, StateSlot, Operator } from '../priors';
import { logDirichletDensity } from '../substmodels/gtr';
import { logGammaPdf, lgamma } from '../substmodels/block-gibbs';

const logBetaPdf = (x: number, a: number, b: number): number =>
  x <= 0 || x >= 1 ? -Infinity : (a - 1) * Math.log(x) + (b - 1) * Math.log(1 - x) - (lgamma(a) + lgamma(b) - lgamma(a + b));

/** Drive `op` against an ANALYTIC log-target (no ELBO): a correct MH acceptance
 *  (logHR = proposal log-ratio incl. Jacobian) leaves ANY target invariant, so the
 *  sampled mean of `readX` must match the target's analytic mean — an exact, fast
 *  detailed-balance check of the move's Hastings ratio (cf. `_stat_cluster_moves`). */
function dbMean(op: Operator, hist: ChainState['history'], init: Map<string, StateSlot>,
                logTarget: (e: Map<string, StateSlot>) => number, readX: (e: Map<string, StateSlot>) => number,
                N: number, seed: number): number {
  let extra = new Map(init);
  let cur = logTarget(extra);
  const rng = seededRNG(seed);
  let sum = 0, cnt = 0; const burn = Math.floor(N / 6);
  for (let i = 0; i < N; i++) {
    const { proposed, logHR } = op.propose({ history: hist, extra }, rng);
    const nt = logTarget(proposed.extra);
    if (Math.log(rng()) < logHR + (nt - cur)) { extra = proposed.extra; cur = nt; }
    if (i >= burn) { sum += readX(extra); cnt++; }
  }
  return sum / cnt;
}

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

describe('dynfield field-parameter moves (fast)', () => {
  const params = dynfieldParams();
  const term = columnDynfieldPrior(base, params, { piClassWeight: 1, piFieldWeight: 1, rhoWeight: 1, rhoChainWeight: 1 });
  const init = term.sampleInitial!(seededRNG(3), { history, extra: new Map() });

  test('(A) piClassGibbs draws the exact conjugate Dirichlet(α + counts)', () => {
    // Fix site-classes: cols [0,1,2] → classes [0,1,1] ⇒ counts [1,2] ⇒ Dir(1+[1,2]) = Dir([2,3]).
    const extra = term.sampleInitial!(seededRNG(1), { history, extra: new Map() });
    extra.set('column.siteClass', { kind: 'StringMap', value: new Map([[hashes[1], '1'], [hashes[2], '1']]) });
    const op = piClassGibbsOperator({ weight: 1 });
    const rng = seededRNG(7);
    let m0 = 0, m0sq = 0; const N = 30000;
    for (let i = 0; i < N; i++) {
      const out = op.propose({ history, extra }, rng);
      const pc = out.proposed.extra.get(DYNFIELD_PICLASS_SLOT)!.value as number[];
      m0 += pc[0]; m0sq += pc[0] * pc[0];
      expect(Math.abs(pc[0] + pc[1] - 1)).toBeLessThan(1e-9);   // simplex
    }
    const mean = m0 / N, varEmp = m0sq / N - mean * mean;
    // Dir([2,3]): E[x0]=2/5=0.4, Var[x0]=2·3/(5²·6)=0.04.
    expect(Math.abs(mean - 0.4)).toBeLessThan(0.01);
    expect(Math.abs(varEmp - 0.04)).toBeLessThan(0.006);
  });

  test('(C) each MH op preserves slot validity', () => {
    const rng = seededRNG(5);
    let extra = new Map(init);
    const ops = [new PiFieldSlideOperator(200, 1), new RhoBetaSlideOperator(0.4, 1), new RhoChainSlideOperator(0.4, 1)];
    for (let i = 0; i < 300; i++) {
      const op = ops[i % ops.length];
      const { proposed, logHR } = op.propose({ history, extra }, rng);
      expect(Number.isFinite(logHR)).toBe(true);
      extra = proposed.extra;   // accept unconditionally — just exercising validity
      const p = readDynfieldParams(extra)!;
      for (let c = 0; c < p.piClass.length; c++) for (let th = 0; th < p.rho.length; th++) {
        const row = p.piField[c][th];
        expect(Math.abs(row.reduce((a, b) => a + b, 0) - 1)).toBeLessThan(1e-9);
        for (const v of row) expect(v).toBeGreaterThan(0);
      }
      for (const b of extra.get(DYNFIELD_RHOBETAS_SLOT)!.value as number[]) { expect(b).toBeGreaterThan(0); expect(b).toBeLessThan(1); }
      expect((extra.get(DYNFIELD_RHOCHAIN_SLOT)!.value as number[])[0]).toBeGreaterThan(0);
    }
  });

  test('field-param slots round-trip (shape recovery from slot lengths)', () => {
    const p = readDynfieldParams(init)!;
    expect(p.S.length).toBe(A4);
    expect(p.S[0].length).toBe(A4);
    expect((init.get(DYNFIELD_S_SLOT)!.value as number[]).length).toBe(A4 * A4);
    expect(p.piClass.length).toBe(KC);
    expect(p.rho.length).toBe(L);
  });

  // (D) DETAILED BALANCE: each MH move leaves an ANALYTIC target invariant (no ELBO) — the exact,
  // fast Hastings-ratio check.  A wrong Jacobian shifts the sampled mean off the analytic mean.
  test('(D) rhoChainSlide leaves Gamma(3,2) invariant (mean → 1.5)', () => {
    const op = new RhoChainSlideOperator(0.5, 1);
    const m = dbMean(op, history, init,
      (e) => logGammaPdf((e.get(DYNFIELD_RHOCHAIN_SLOT)!.value as number[])[0], 3, 2),
      (e) => (e.get(DYNFIELD_RHOCHAIN_SLOT)!.value as number[])[0], 80000, 101);
    expect(Math.abs(m - 1.5)).toBeLessThan(0.03);   // E[Gamma(3,2)] = 3/2
  });
  test('(D) rhoBetaSlide leaves Beta(2,3) invariant (mean → 0.4)', () => {
    const op = new RhoBetaSlideOperator(0.6, 1);
    const m = dbMean(op, history, init,
      (e) => logBetaPdf((e.get(DYNFIELD_RHOBETAS_SLOT)!.value as number[])[0], 2, 3),
      (e) => (e.get(DYNFIELD_RHOBETAS_SLOT)!.value as number[])[0], 80000, 202);
    expect(Math.abs(m - 0.4)).toBeLessThan(0.012);  // E[Beta(2,3)] = 2/5
  });
  test('(D) piFieldSlide leaves Dirichlet([2,3,4,5]) invariant on row 0 (mean[0] → 2/14)', () => {
    const op = new PiFieldSlideOperator(40, 1);
    const alpha = [2, 3, 4, 5];
    const row0 = (e: Map<string, StateSlot>) => (e.get(DYNFIELD_PIFIELD_SLOT)!.value as number[]).slice(0, A4);
    const m = dbMean(op, history, init,
      (e) => logDirichletDensity(row0(e), alpha),
      (e) => row0(e)[0], 120000, 303);
    expect(Math.abs(m - 2 / 14)).toBeLessThan(0.012);   // E[Dir(α)]_0 = 2/14
  });
});
