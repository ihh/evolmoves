/**
 * MixFrag v2-D — detailed balance + SBC of the fragtype-mixture sampling moves
 * (`mixfragSamplingTarget`, LaTeX `\secref{mixfragsample}`): the per-fragtype
 * extension slide `r_f` and the weight slide `w`.
 *
 * The target is the MixFrag indel score summed over a few simulated cherries
 * ({@link simulateMixFragCherry}) plus the term's prior (r_f~U(0,1), w~Dir(1)) —
 * the indel-only posterior over the mixture (substitution is constant w.r.t. it,
 * so the chain runs purely on the indel factor + prior).
 *
 * MixFrag fragtypes are LABEL-EXCHANGEABLE (swapping (r_1,w_1)↔(r_2,w_2) is the
 * same mixture), so — exactly as for the C-mixture profiles — a raw per-fragtype
 * statistic is not detailed-balance / SBC valid; both tests compare the
 * LABEL-INVARIANT canonicalisation (sort the two fragtypes by r ascending).
 * Long-running ⇒ `_stat_`.
 */
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { StateSlot, ChainState, LogTargetTerm } from '../priors';
import { History } from '../history';
import { mixfragSamplingTarget } from '../substmodels/mixfrag';
import { simulateMixFragCherry } from '../substmodels/mixfrag-sim';
import { seededRNG } from '../rng';

const dna: Alphabet = ['A', 'C', 'G', 'T'];
function mkParams(lambda: number, mu: number): TKF92Params {
  const Q = new DenseRateMatrix(createDummyAlphabetMapping(dna), [0.25, 0.25, 0.25, 0.25]);
  for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) Q.setRate(i, j, 0.25);
  Q.setNegativeDiagonal();
  return { sub: Q, indel: { lambda, mu, r: 0.5 } };
}
const PARAMS = mkParams(0.09, 0.11);     // κ=0.818, frequent indels for signal
const T = 1.4;

const logit = (p: number) => Math.log(p / (1 - p));
const expit = (x: number) => 1 / (1 + Math.exp(-x));
const normal = (rng: () => number) => { const u = Math.max(1e-300, rng()); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rng()); };

/** Sort the two fragtypes by r ascending → label-invariant [rLo, rHi, wLo, wHi]. */
function canon2(v: number[]): number[] {
  return v[0] <= v[1] ? [v[0], v[1], v[2], v[3]] : [v[1], v[0], v[3], v[2]];
}

type ProposeFn = (extra: Map<string, StateSlot>, rng: () => number) => { extra: Map<string, StateSlot>; logHR: number };

/** Run an M-H chain on the mixture slot; `proposeFn` plugs the production ops or a
 *  reference RW.  Returns the post-burn-in slot samples (each [exts..., weights...]). */
async function chain(
  histories: History[], term: LogTargetTerm, start: Map<string, StateSlot>, propose: ProposeFn,
  iters: number, burn: number, thin: number, rng: () => number,
): Promise<number[][]> {
  const SLOT = term.stateSchema[0].slotName;
  const override = term.likelihoodFactorOverrides!.get('indel-pairhmm')!;
  const targetLogP = async (extra: Map<string, StateSlot>): Promise<number> => {
    const lp = term.logProb!({ history: histories[0], extra } as ChainState);
    if (!Number.isFinite(lp)) return -Infinity;
    let s = lp;
    for (const h of histories) s += await override(h, PARAMS, extra as never);
    return s;
  };
  let extra = start, curT = await targetLogP(extra);
  const samples: number[][] = [];
  for (let it = 0; it < iters; it++) {
    const { extra: prop, logHR } = propose(extra, rng);
    const newT = await targetLogP(prop);
    if (Math.log(rng()) < logHR + (newT - curT)) { extra = prop; curT = newT; }
    if (it >= burn && (it - burn) % thin === 0) samples.push((extra.get(SLOT)!.value as number[]).slice());
  }
  return samples;
}

const F = 2;
function makeTerm(): LogTargetTerm { return mixfragSamplingTarget({ mixture: { exts: [0.4, 0.4], weights: [0.5, 0.5] }, extWeight: 1, weightWeight: 1 }); }
function startSlot(term: LogTargetTerm, mix: { exts: number[]; weights: number[] }): Map<string, StateSlot> {
  const SLOT = term.stateSchema[0].slotName;
  return new Map<string, StateSlot>([[SLOT, { kind: 'RealArray', value: [...mix.exts, ...mix.weights] }]]);
}
function simCherries(mix: { exts: number[]; weights: number[] }, K: number, rng: () => number): History[] {
  return Array.from({ length: K }, () => simulateMixFragCherry(rng, PARAMS, mix, T).history);
}

describe('_stat_ MixFrag fragtype-mixture moves', () => {
  const prodPropose = (term: LogTargetTerm, hist0: History): ProposeFn => {
    const ops = term.operators!;
    return (extra, rng) => { const op = ops[Math.floor(rng() * ops.length)]; const r = op.propose({ history: hist0, extra } as ChainState, rng); return { extra: r.proposed.extra, logHR: r.logHR }; };
  };
  const refPropose = (SLOT: string): ProposeFn => (extra, rng) => {
    const v = (extra.get(SLOT)!.value as number[]).slice();   // [r0,r1,w0,w1]
    const which = Math.floor(rng() * 3);
    const i = which < 2 ? which : 2;
    const x = v[i]; const xn = expit(logit(x) + 0.3 * normal(rng));
    v[i] = xn; if (which === 2) v[3] = 1 - xn;
    const logHR = Math.log((xn * (1 - xn)) / (x * (1 - x)));
    const ex = new Map(extra); ex.set(SLOT, { kind: 'RealArray', value: v });
    return { extra: ex, logHR: Number.isFinite(logHR) ? logHR : -Infinity };
  };

  test('detailed balance: production slides sample the same mixture posterior as a logit-RW reference', async () => {
    const truth = { exts: [0.25, 0.7], weights: [0.4, 0.6] };
    const histories = simCherries(truth, 6, seededRNG(31415));   // fixed dataset
    const term = makeTerm();
    const SLOT = term.stateSchema[0].slotName;
    const start = startSlot(term, truth);
    const block = await chain(histories, term, start, prodPropose(term, histories[0]), 14000, 2000, 3, seededRNG(11));
    const ref = await chain(histories, term, start, refPropose(SLOT), 22000, 3000, 3, seededRNG(22));
    const mean = (S: number[][]) => { const c = S.map(canon2); return [0, 1, 2, 3].map((k) => c.reduce((a, r) => a + r[k], 0) / c.length); };
    const mB = mean(block), mR = mean(ref);
    let maxDev = 0; for (let k = 0; k < 4; k++) maxDev = Math.max(maxDev, Math.abs(mB[k] - mR[k]));
    // eslint-disable-next-line no-console
    console.log(`mixfrag mixture DB (canonical rLo,rHi,wLo,wHi): max|block−rw| = ${maxDev.toFixed(4)}; block=[${mB.map((m) => m.toFixed(3))}] rw=[${mR.map((m) => m.toFixed(3))}]`);
    expect(maxDev).toBeLessThan(0.03);
  }, 600000);

  test('SBC: canonical (rLo,rHi,wLo) ranks are uniform over replicates', async () => {
    const R = 80, K = 3, ITERS = 2200, BURN = 400, THIN = 4;
    const drawRng = seededRNG(2718);
    const ranks: number[][] = [[], [], []];                     // rLo, rHi, wLo
    for (let r = 0; r < R; r++) {
      const exts = [drawRng(), drawRng()];                      // r_f ~ U(0,1)
      const a = drawRng(); const weights = [a, 1 - a];          // w ~ Dir(1) (F=2 ⇒ Uniform)
      const truth = { exts, weights };
      const cTruth = canon2([...exts, ...weights]);
      const histories = simCherries(truth, K, seededRNG(5000 + 7 * r));
      const term = makeTerm();
      // start from an independent prior draw (forget the truth)
      const s0e = [drawRng(), drawRng()]; const s0a = drawRng();
      const start = startSlot(term, { exts: s0e, weights: [s0a, 1 - s0a] });
      const samples = await chain(histories, term, start, prodPropose(term, histories[0]), ITERS, BURN, THIN, seededRNG(9000 + 13 * r));
      const cs = samples.map(canon2);
      // rank of the truth among samples for rLo (idx0), rHi (idx1), wLo (idx2)
      [0, 1, 2].forEach((k) => ranks[k].push(cs.filter((s) => s[k] < cTruth[k]).length));
      if (r % 20 === 0) { /* progress checkpoint */ }
    }
    // χ² uniformity of each component's ranks (8 bins over [0, #samples]).
    const nSamp = Math.floor((2200 - 400) / 4) + 1;
    const B = 8, expected = R / B;
    const names = ['rLo', 'rHi', 'wLo'];
    let worst = 0;
    for (let k = 0; k < 3; k++) {
      const bins = new Array(B).fill(0);
      for (const rk of ranks[k]) bins[Math.min(B - 1, Math.floor((rk / (nSamp + 1)) * B))]++;
      let chi2 = 0; for (const b of bins) chi2 += (b - expected) ** 2 / expected;
      worst = Math.max(worst, chi2);
      // eslint-disable-next-line no-console
      console.log(`mixfrag SBC ${names[k]}: χ²(7) = ${chi2.toFixed(2)} bins=[${bins}]`);
    }
    expect(worst).toBeLessThan(24);          // χ²_{0.999,7} ≈ 24.3 — generous, catches gross miscalibration
  }, 900000);
});
