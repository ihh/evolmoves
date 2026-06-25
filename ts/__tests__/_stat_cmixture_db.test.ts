/**
 * HR-P2d — detailed-balance validation of the three site-class mixture block-Gibbs
 * moves (`cMixtureBlockGibbsPrior`, LaTeX `\secref{subparamgibbsmix}`): mixing
 * weights, per-class profiles, shared exchangeabilities.  Each data-informed move
 * must sample the SAME posterior as an independent reference random-walk on the same
 * target (mixture substitution LL + the term's prior) — match ⇒ detailed-balance-exact.
 *
 * The target's substitution LL is the mixture Holmes–Rubin E-step's logL (validated
 * == the production mixture Felsenstein in HR-P1).  All chains start at the truth.
 * normalize:false, so each class Q_c = ρ·π_c reproduces the fixture's generating
 * matrices exactly.  Long-running ⇒ `_stat_`.
 */
import { parseTreeAndMSA } from '../history';
import { DenseRateMatrix, BlockyRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { TKF92Params, tkf92ParamsFromState, buildGtrRateMatrix } from '../tkf';
import { StateSlot, ChainState } from '../priors';
import { holmesRubinMixtureEStep } from '../substmodels/holmes-rubin';
import { sampleDirichlet, logDirichletDensity } from '../substmodels/gtr';
import { cMixtureBlockGibbsPrior } from '../substmodels/cmixture';
import { seededRNG } from '../rng';

const dna: Alphabet = ['A', 'C', 'G', 'T'];
const A = 4;

// shared exchangeabilities (upper-tri AC,AG,AT,CG,CT,GT) + two class profiles + weights
const rhoUT = [2.5, 0.6, 0.9, 1.1, 4.0, 0.7];
const rhoMx = [[0, 2.5, 0.6, 0.9], [2.5, 0, 1.1, 4.0], [0.6, 1.1, 0, 0.7], [0.9, 4.0, 0.7, 0]];
const piA = [0.15, 0.30, 0.35, 0.20];
const piB = [0.40, 0.18, 0.22, 0.20];
const wStar = [0.45, 0.55];

const buildQarr = (rho: number[][], pi: number[]) => { const Q = Array.from({ length: A }, () => new Array(A).fill(0)); for (let i = 0; i < A; i++) { let s = 0; for (let j = 0; j < A; j++) if (j !== i) { Q[i][j] = rho[i][j] * pi[j]; s += Q[i][j]; } Q[i][i] = -s; } return Q; };
const expmRow = (Q: number[][], a: number, t: number) => { const n = 60, dt = t / n; let row = new Array(A).fill(0); row[a] = 1; for (let s = 0; s < n; s++) { const nr = row.slice(); for (let i = 0; i < A; i++) for (let j = 0; j < A; j++) nr[j] += row[i] * Q[i][j] * dt; row = nr; } return row; };

function buildFixture(seed: number, L: number) {
  const rng = seededRNG(seed);
  const tree = { A: 0.2, B: 0.3, C: 0.25, D: 0.35, X: 0.15, Y: 0.2 };
  const newick = `((A:${tree.A},B:${tree.B})X:${tree.X},(C:${tree.C},D:${tree.D})Y:${tree.Y})Z;`;
  const Q = [buildQarr(rhoMx, piA), buildQarr(rhoMx, piB)];
  const pis = [piA, piB];
  const seqs: Record<string, string> = { A: '', B: '', C: '', D: '' };
  for (let col = 0; col < L; col++) {
    const cls = rng() < wStar[0] ? 0 : 1;             // class assignment
    let u = rng(), z = 0; for (let a = 0; a < A; a++) { u -= pis[cls][a]; if (u <= 0) { z = a; break; } }
    const draw = (p: number, t: number) => { const row = expmRow(Q[cls], p, t); let uu = rng(), s = 0; for (let b = 0; b < A; b++) { s += row[b]; if (uu <= s) return b; } return A - 1; };
    const x = draw(z, tree.X), y = draw(z, tree.Y);
    seqs.A += dna[draw(x, tree.A)]; seqs.B += dna[draw(x, tree.B)]; seqs.C += dna[draw(y, tree.C)]; seqs.D += dna[draw(y, tree.D)];
  }
  return parseTreeAndMSA(newick, new Map([['A', seqs.A], ['B', seqs.B], ['C', seqs.C], ['D', seqs.D], ['X', '*'.repeat(L)], ['Y', '*'.repeat(L)], ['Z', '*'.repeat(L)]] as never), dna).history;
}

function makeBaseAndTerm() {
  const baseDense = new DenseRateMatrix(createDummyAlphabetMapping(dna));
  const blocky = new BlockyRateMatrix(
    [buildGtrRateMatrix(rhoUT, piA, baseDense, false), buildGtrRateMatrix(rhoUT, piB, baseDense, false)],
    wStar,
  );
  const base: TKF92Params = { sub: blocky, indel: { lambda: 0.01, mu: 0.011, r: 0.5 } } as never;
  const term = cMixtureBlockGibbsPrior(base, {
    normalize: false, weightExch: 1, profileBlockSize: 3, exchBlockSize: 3,
    init: { weights: [...wStar], frequencies: [...piA, ...piB], exchangeabilities: [...rhoUT] },
  });
  return { base, term };
}

describe('_stat_ HR site-class mixture detailed balance', () => {
  const normal = (rng: () => number) => { const u1 = Math.max(1e-300, rng()); return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * rng()); };

  // Run a chain: `propose` returns {extra, opLogHR}; the harness adds the target ratio.
  function chain(history: any, base: TKF92Params, term: any, rng: () => number,
    propose: (extra: Map<string, StateSlot>) => { extra: Map<string, StateSlot>; opLogHR: number },
    read: (extra: Map<string, StateSlot>) => number[], iters: number, burn: number): number[][] {
    const subLL = (e: Map<string, StateSlot>) => holmesRubinMixtureEStep(history, tkf92ParamsFromState(e, base).sub as BlockyRateMatrix).logL;
    const prior = (e: Map<string, StateSlot>) => term.logProb!({ history, extra: e } as ChainState);
    let extra = term.sampleInitial!(rng, { history, extra: new Map<string, StateSlot>() } as ChainState);
    let curLL = subLL(extra), curPr = prior(extra);
    let acc: number[][] | null = null;
    for (let it = 0; it < iters; it++) {
      const { extra: prop, opLogHR } = propose(extra);
      const newLL = subLL(prop), newPr = prior(prop);
      if (Math.log(rng()) < opLogHR + (newLL - curLL) + (newPr - curPr)) { extra = prop; curLL = newLL; curPr = newPr; }
      if (it >= burn) { const v = read(extra); if (!acc) acc = v.map(() => []); v.forEach((x, k) => acc![k].push(x)); }
    }
    return acc!;
  }
  const mean = (S: number[][]) => S.map(col => col.reduce((a, b) => a + b, 0) / col.length);
  const maxDev = (a: number[], b: number[]) => { let m = 0; for (let k = 0; k < a.length; k++) m = Math.max(m, Math.abs(a[k] - b[k])); return m; };

  test('mixWeightGibbs samples the same weight posterior as a Dirichlet-RW reference', () => {
    const history = buildFixture(717171, 160);
    const { base, term } = makeBaseAndTerm();
    const wOp = term.operators!.find((o: any) => o.name === 'mixWeightGibbs')!;
    const rngA = seededRNG(101), rngB = seededRNG(202);
    const readW = (e: Map<string, StateSlot>) => e.get('mix.weights')!.value as number[];
    const block = chain(history, base, term, rngA, (extra) => { const r = wOp.propose({ history, extra } as ChainState, rngA); return { extra: r.proposed.extra, opLogHR: r.logHR }; }, readW, 9000, 1500);
    // reference: Dirichlet-RW centred at w with concentration `conc`.
    const conc = 120;
    const ref = chain(history, base, term, rngB, (extra) => {
      const w = (extra.get('mix.weights')!.value as number[]).slice();
      const wn = sampleDirichlet(w.map(x => conc * x), rngB);
      const opLogHR = logDirichletDensity(w, wn.map(x => conc * x)) - logDirichletDensity(wn, w.map(x => conc * x));
      const ex = new Map(extra); ex.set('mix.weights', { kind: 'RealArray', value: wn }); return { extra: ex, opLogHR };
    }, readW, 14000, 2000);
    const mB = mean(block), mR = mean(ref);
    // eslint-disable-next-line no-console
    console.log(`mixWeight DB: max|block−rw| = ${maxDev(mB, mR).toFixed(4)} (truth w=[${wStar}]); block=[${mB.map(m => m.toFixed(3))}] rw=[${mR.map(m => m.toFixed(3))}]`);
    expect(maxDev(mB, mR)).toBeLessThan(0.02);
  }, 600000);

  test('mixProfileGibbs samples the same per-class π posterior as a logit-RW reference', () => {
    const history = buildFixture(818181, 160);
    const { base, term } = makeBaseAndTerm();
    const pOp = term.operators!.find((o: any) => o.name === 'mixProfileGibbs')!;
    const rngA = seededRNG(303), rngB = seededRNG(404);
    // Mixture label-switching: the two label-permuted posterior modes are
    // near-degenerate (weights [0.45,0.55]), so a RAW per-class mean is not a
    // detailed-balance statistic — a sampler that mixes between the modes collapses
    // both classes to the global average.  Compare a LABEL-INVARIANT statistic:
    // canonicalise each sample so the class with larger π[0] is first (truth-A[0]=0.15
    // vs truth-B[0]=0.40 separate cleanly).  Both samplers, relabelled, target the
    // same posterior ⇒ means match.
    const readF = (e: Map<string, StateSlot>) => {
      const f = e.get('mix.frequencies')!.value as number[];
      const c0 = f.slice(0, A), c1 = f.slice(A, 2 * A);
      return c0[0] >= c1[0] ? [...c0, ...c1] : [...c1, ...c0];
    };
    const block = chain(history, base, term, rngA, (extra) => { const r = pOp.propose({ history, extra } as ChainState, rngA); return { extra: r.proposed.extra, opLogHR: r.logHR }; }, readF, 11000, 2000);
    // reference: pick a class uniformly, logit-RW on one of its frequency components.
    const ref = chain(history, base, term, rngB, (extra) => {
      const f = (extra.get('mix.frequencies')!.value as number[]).slice();
      const c = Math.min(1, Math.floor(rngB() * 2)); const i = Math.floor(rngB() * A); const off = c * A;
      const x = f.slice(off, off + A); const s = 0.3 * normal(rngB); const xn = x[i] * Math.exp(s);
      if (!(xn < 1)) return { extra, opLogHR: -Infinity };
      const g = (1 - xn) / (1 - x[i]); const xv = x.map((v, j) => j === i ? xn : v * g);
      for (let j = 0; j < A; j++) f[off + j] = xv[j];
      const opLogHR = s + (A - 2) * (Math.log(1 - xn) - Math.log(1 - x[i]));
      const ex = new Map(extra); ex.set('mix.frequencies', { kind: 'RealArray', value: f }); return { extra: ex, opLogHR };
    }, readF, 20000, 3000);
    const mB = mean(block), mR = mean(ref);
    // eslint-disable-next-line no-console
    console.log(`mixProfile DB (label-invariant, canonical π[0]-desc): max|block−rw| = ${maxDev(mB, mR).toFixed(4)}; block=[${mB.map(m => m.toFixed(3))}] rw=[${mR.map(m => m.toFixed(3))}] (canonical truth first≈B=[${piB}] second≈A=[${piA}])`);
    expect(maxDev(mB, mR)).toBeLessThan(0.025);
  }, 600000);

  test('mixExchGibbs samples the same shared-ρ posterior as a log-RW reference', () => {
    const history = buildFixture(919191, 220);
    const { base, term } = makeBaseAndTerm();
    const eOp = term.operators!.find((o: any) => o.name === 'mixExchGibbs')!;
    const rngA = seededRNG(505), rngB = seededRNG(606);
    const readE = (e: Map<string, StateSlot>) => e.get('mix.exchangeabilities')!.value as number[];
    const block = chain(history, base, term, rngA, (extra) => { const r = eOp.propose({ history, extra } as ChainState, rngA); return { extra: r.proposed.extra, opLogHR: r.logHR }; }, readE, 11000, 2000);
    // reference: log-RW on one shared exchangeability component (log-normal Jacobian = s).
    const ref = chain(history, base, term, rngB, (extra) => {
      const e = (extra.get('mix.exchangeabilities')!.value as number[]).slice();
      const i = Math.floor(rngB() * e.length); const s = 0.3 * normal(rngB); e[i] = e[i] * Math.exp(s);
      const ex = new Map(extra); ex.set('mix.exchangeabilities', { kind: 'RealArray', value: e }); return { extra: ex, opLogHR: s };
    }, readE, 18000, 3000);
    const mB = mean(block), mR = mean(ref);
    // relative deviation (exch are O(1) with normalize:false and a wider posterior than π).
    let relDev = 0; for (let k = 0; k < mB.length; k++) relDev = Math.max(relDev, Math.abs(mB[k] - mR[k]) / (0.5 * (mB[k] + mR[k])));
    // eslint-disable-next-line no-console
    console.log(`mixExch DB: max-rel|block−rw| = ${relDev.toFixed(4)}; block=[${mB.map(m => m.toFixed(3))}] rw=[${mR.map(m => m.toFixed(3))}] (truth ρ=[${rhoUT}])`);
    expect(relDev).toBeLessThan(0.08);
  }, 600000);
});
