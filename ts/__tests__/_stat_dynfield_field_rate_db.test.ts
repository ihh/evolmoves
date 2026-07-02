/**
 * Dynfield Increment B — per-cluster field-flip-rate Γ+I hyperparameter moves — grid-vs-MCMC
 * DETAILED-BALANCE gate (heavy; `_stat_`).  The RASER-ν / ρ_chain-DB analog for the field-rate
 * mixture's `α_γ` (Γ shape) and `p_inv` (invariant-atom mass).
 *
 * B is a discrete MARGINALISATION in the block likelihood, so DB reduces to the standard scalar-RW-MH
 * argument: the α_γ move is a multiplicative log-RW, the p_inv move a logit-RW, both metropolized
 * with the target's ΔLL (from the field-rate-MARGINALISED scorer) + Δprior (the Γ(α_γ) / Beta(p_inv)
 * priors).  No augmentation.  We isolate each scalar (the other fixed, all HR/archetype moves off, the
 * B-1 fork resolution) and check the sampled 1-D posterior (mean + median) against a fine grid.
 *
 * The scorer is EXACT on a depth-1 cherry, so the exact 1-D target
 *   `∝ [Σ_b w_b(θ)·blockLL(ρ_chain·m_b(θ))] · prior(θ)`   (θ = α_γ or p_inv)
 * is precomputed ONCE on a fine grid; the chain then runs many iterations against a linear interpolant
 * (the RASER-ν trick — the marginalised scorer's K_r+1 cost is paid ~grid times, not per iteration).
 */
import { columnDynfieldPrior } from '../cluster/column-dynfield';
import { DynfieldParams, dynfieldBlockLogLikMarginalised } from '../cluster/dynfield-moves';
import { fieldRateBins, RateBins } from '../cluster/dynfield-field-rate';
import { buildClusterContext, blockClusterId } from '../cluster/cluster-likelihood';
import { logGammaPdf, lgamma } from '../substmodels/block-gibbs';
import { parseTreeAndMSA } from '../history';
import { GetTreeNodes } from '../tree';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { ChainState, StateSlot, Operator } from '../priors';
import { mersenneTwisterRNG } from '../rng';

const A = 3;
const ALPH: Alphabet = '012'.split('') as Alphabet;
const S: number[][] = [[0, 2.4, 0.6], [2.4, 0, 1.5], [0.6, 1.5, 0]];
const PIFIELD: number[][][] = [[[0.7, 0.2, 0.1], [0.1, 0.3, 0.6]]];   // off-F81 field-varying π
const RHO = [0.55, 0.45];
const RHO_CHAIN = 1.4, ETA = 1;
const KR = 4;

const ALPHA_SHAPE = 2, ALPHA_RATE = 1;
const PINV_A = 2, PINV_B = 2;
const SINGLE: RateBins = { rates: [1], logW: [0] };   // C off

function sub3(): DenseRateMatrix {
  const pi = new Array(A).fill(1 / A);
  const Q = new DenseRateMatrix(createDummyAlphabetMapping(ALPH), pi);
  for (let i = 0; i < A; i++) for (let j = 0; j < A; j++) if (i !== j) Q.setRate(i, j, pi[j]);
  Q.setNegativeDiagonal();
  return Q;
}
const base: TKF92Params = { sub: sub3(), indel: { lambda: 0.05, mu: 0.06, r: 0.3 } };
const NEWICK = '(X:0.35,Y:0.45)R;';
const rows = new Map(Object.entries({ X: '01', Y: '12', R: '**' }));
const { history } = parseTreeAndMSA(NEWICK, rows as never, ALPH);
const ctx = buildClusterContext(history);
const cols = ctx.msa;
const root = Array.from(GetTreeNodes(history.tree)).slice(-1)[0];

function baseParams(): DynfieldParams {
  return { rho: RHO, piField: PIFIELD, S, piClass: [1], eta: ETA, rhoChain: RHO_CHAIN };
}
const logBetaPdf = (x: number, a: number, b: number): number =>
  x <= 0 || x >= 1 ? -Infinity : (a - 1) * Math.log(x) + (b - 1) * Math.log(1 - x) - (lgamma(a) + lgamma(b) - lgamma(a + b));

/** The field-rate-marginalised block ll at (α_γ, p_inv) — EXACT at depth-1.  C off. */
function blockLL(alpha: number, pInv: number): number {
  const fr = fieldRateBins(KR, alpha, pInv);
  return dynfieldBlockLogLikMarginalised(history, root, cols, [0, 0], RHO, PIFIELD, S, ETA, RHO_CHAIN, fr, SINGLE);
}

function gridSummary(grid: number[], logw: number[]) {
  const mx = Math.max(...logw); let Z = 0; for (const w of logw) Z += Math.exp(w - mx);
  const p = logw.map((w) => Math.exp(w - mx) / Z);
  const mean = grid.reduce((s, v, i) => s + v * p[i], 0);
  let acc = 0, med = grid[grid.length - 1];
  for (let i = 0; i < grid.length; i++) { acc += p[i]; if (acc >= 0.5) { med = grid[i]; break; } }
  return { mean, med };
}

/** Linear interpolant over an equispaced grid `[lo, hi]` of the precomputed log-target. */
function makeInterp(lo: number, hi: number, logp: number[]): (v: number) => number {
  const N = logp.length - 1, dw = (hi - lo) / N;
  return (v: number): number => {
    if (v <= lo || v >= hi) return -Infinity;
    const t = (v - lo) / dw, k = Math.min(N - 1, Math.max(0, Math.floor(t))), frac = t - k;
    return logp[k] * (1 - frac) + logp[k + 1] * frac;
  };
}

function makeTerm(alphaW: number, pinvW: number): { term: ReturnType<typeof columnDynfieldPrior>; seed: Map<string, StateSlot> } {
  const term = columnDynfieldPrior(base, { ...baseParams(), fieldRateK: KR, fieldRateAlpha: 1.5, fieldRatePinv: 0.3 }, {
    reassignWeight: 0, siteClassWeight: 0, piClassWeight: 0, alphaZWeight: 0,
    piArchWeight: 0, rhoWeight: 0, rhoChainGibbsWeight: 0, rhoChainWeight: 0,
    archReassignWeight: 0, rhoArchWeight: 0,
    fieldRateAlphaWeight: alphaW, fieldRatePinvWeight: pinvW,
    fieldPriors: { fieldRateAlphaShape: ALPHA_SHAPE, fieldRateAlphaRate: ALPHA_RATE, fieldRatePinvA: PINV_A, fieldRatePinvB: PINV_B },
  });
  const hashes = ctx.msa.map((c) => ctx.colHash.get(c)!);
  const seed = term.sampleInitial!(mersenneTwisterRNG(1), { history, extra: new Map<string, StateSlot>() });
  seed.set('column.partition', { kind: 'StringMap', value: new Map(hashes.map((h) => [h, blockClusterId(hashes)])) });
  return { term, seed };
}

/** Metropolis chain over the dynfield.fieldRate slot scalar against an interpolated target. */
function runChain(op: Operator, seed: Map<string, StateSlot>, interp: (v: number) => number, idx: number, N: number, BURN: number): number[] {
  const rng = mersenneTwisterRNG(20260702);
  let state: ChainState = { history, extra: new Map(seed) };
  let cur = interp((state.extra.get('dynfield.fieldRate')!.value as number[])[idx]);
  const draws: number[] = [];
  for (let it = 0; it < N; it++) {
    const { proposed, logHR } = op.propose(state, rng);
    const nt = interp((proposed.extra.get('dynfield.fieldRate')!.value as number[])[idx]);
    if (Math.log(rng()) < logHR + (nt - cur)) { state = proposed; cur = nt; }
    if (it >= BURN) draws.push((state.extra.get('dynfield.fieldRate')!.value as number[])[idx]);
  }
  return draws;
}

describe('dynfield field-rate (Increment B) α_γ / p_inv RW-MH — grid-vs-MCMC DB', () => {
  jest.setTimeout(600_000);

  test('α_γ move (p_inv fixed) reproduces the fine-grid α_γ posterior', () => {
    const PINV0 = 0.3, LO = 0.02, HI = 8, NG = 400;
    const grid: number[] = [], logp: number[] = [];
    for (let i = 0; i <= NG; i++) { const a = LO + ((HI - LO) * i) / NG; grid.push(a); logp.push(blockLL(a, PINV0) + logGammaPdf(a, ALPHA_SHAPE, ALPHA_RATE)); }
    const ref = gridSummary(grid, logp);
    const interp = makeInterp(LO, HI, logp);

    const { term, seed } = makeTerm(1, 0);
    (seed.get('dynfield.fieldRate')!.value as number[])[2] = PINV0;
    const op = term.operators!.find((o) => o.name === 'dynfield.fieldRateAlphaSlide')! as Operator;
    const draws = runChain(op, seed, interp, 1, 40000, 4000);
    const mean = draws.reduce((a, b) => a + b, 0) / draws.length;
    draws.sort((a, b) => a - b); const med = draws[Math.floor(draws.length / 2)];
    // eslint-disable-next-line no-console
    console.log(`B α_γ DB: chain mean=${mean.toFixed(4)} med=${med.toFixed(4)}; grid mean=${ref.mean.toFixed(4)} med=${ref.med.toFixed(4)}`);
    expect(Math.abs(mean - ref.mean) / ref.mean).toBeLessThan(0.05);
    expect(Math.abs(med - ref.med) / ref.med).toBeLessThan(0.06);
  });

  test('p_inv move (α_γ fixed) reproduces the fine-grid p_inv posterior', () => {
    const ALPHA0 = 1.5, LO = 0.001, HI = 0.999, NG = 500;
    const grid: number[] = [], logp: number[] = [];
    for (let i = 0; i <= NG; i++) { const p = LO + ((HI - LO) * i) / NG; grid.push(p); logp.push(blockLL(ALPHA0, p) + logBetaPdf(p, PINV_A, PINV_B)); }
    const ref = gridSummary(grid, logp);
    const interp = makeInterp(LO, HI, logp);

    const { term, seed } = makeTerm(0, 1);
    (seed.get('dynfield.fieldRate')!.value as number[])[1] = ALPHA0;
    const op = term.operators!.find((o) => o.name === 'dynfield.fieldRatePinvSlide')! as Operator;
    const draws = runChain(op, seed, interp, 2, 40000, 4000);
    const mean = draws.reduce((a, b) => a + b, 0) / draws.length;
    draws.sort((a, b) => a - b); const med = draws[Math.floor(draws.length / 2)];
    // eslint-disable-next-line no-console
    console.log(`B p_inv DB: chain mean=${mean.toFixed(4)} med=${med.toFixed(4)}; grid mean=${ref.mean.toFixed(4)} med=${ref.med.toFixed(4)}`);
    expect(Math.abs(mean - ref.mean)).toBeLessThan(0.04);
    expect(Math.abs(med - ref.med)).toBeLessThan(0.05);
  });
});
