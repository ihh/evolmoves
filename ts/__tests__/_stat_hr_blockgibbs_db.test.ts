/**
 * #161 — detailed-balance validation of the Holmes-Rubin block-Gibbs GTR move
 * (`\secref{subparamgibbs}`).  The production block operator (gtr-blockgibbs.ts) must
 * sample the SAME exchangeability posterior as an independent reference sampler
 * (single-component log-RW) on the same target (substitution LL + Gamma(1,1) prior on
 * un-normalised exch).  Both chains start at the truth (equilibrium regime); K=1
 * isolates the per-component conditional + Hastings.  Match ⇒ detailed-balance-exact.
 *
 * Long-running (two reference chains with E-steps) ⇒ `_stat_` (excluded from the fast
 * suite; runs under `npm run test:stat`).  Graduated from ts/experiments/diag-hr-db.ts.
 */
import { parseTreeAndMSA } from '../history';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { TKF92Params, tkf92ParamsFromState } from '../tkf';
import { StateSlot, ChainState } from '../priors';
import { holmesRubinEStep } from '../substmodels/holmes-rubin';
import { gtrBlockGibbsPrior } from '../substmodels/gtr-blockgibbs';
import { seededRNG } from '../rng';

describe('_stat_ HR block-Gibbs detailed balance', () => {
  test('block-Gibbs samples the same exch posterior as a reference log-RW', () => {
    const dna: Alphabet = ['A', 'C', 'G', 'T'];
    const A = 4;
    const rng = seededRNG(424242);
    const piStar = [0.15, 0.30, 0.35, 0.20];
    const rhoStar = [[0, 2.5, 0.6, 0.9], [2.5, 0, 1.1, 4.0], [0.6, 1.1, 0, 0.7], [0.9, 4.0, 0.7, 0]];
    const buildQarr = (rho: number[][], pi: number[]) => { const Q = Array.from({ length: A }, () => new Array(A).fill(0)); for (let i = 0; i < A; i++) { let s = 0; for (let j = 0; j < A; j++) if (j !== i) { Q[i][j] = rho[i][j] * pi[j]; s += Q[i][j]; } Q[i][i] = -s; } return Q; };
    const expmRow = (Q: number[][], a: number, t: number) => { const n = 60, dt = t / n; let row = new Array(A).fill(0); row[a] = 1; for (let s = 0; s < n; s++) { const nr = row.slice(); for (let i = 0; i < A; i++) for (let j = 0; j < A; j++) nr[j] += row[i] * Q[i][j] * dt; row = nr; } return row; };
    const L = 150;
    const tree = { A: 0.2, B: 0.3, C: 0.25, D: 0.35, X: 0.15, Y: 0.2 };
    const newick = `((A:${tree.A},B:${tree.B})X:${tree.X},(C:${tree.C},D:${tree.D})Y:${tree.Y})Z;`;
    const Qs = buildQarr(rhoStar, piStar);
    const seqs: Record<string, string> = { A: '', B: '', C: '', D: '' };
    for (let c = 0; c < L; c++) {
      let u = rng(), z = 0; for (let a = 0; a < A; a++) { u -= piStar[a]; if (u <= 0) { z = a; break; } }
      const draw = (p: number, t: number) => { const row = expmRow(Qs, p, t); let uu = rng(), s = 0; for (let b = 0; b < A; b++) { s += row[b]; if (uu <= s) return b; } return A - 1; };
      const x = draw(z, tree.X), y = draw(z, tree.Y);
      seqs.A += dna[draw(x, tree.A)]; seqs.B += dna[draw(x, tree.B)]; seqs.C += dna[draw(y, tree.C)]; seqs.D += dna[draw(y, tree.D)];
    }
    const history = parseTreeAndMSA(newick, new Map([['A', seqs.A], ['B', seqs.B], ['C', seqs.C], ['D', seqs.D], ['X', '*'.repeat(L)], ['Y', '*'.repeat(L)], ['Z', '*'.repeat(L)]] as any), dna).history;

    const Qbase = new DenseRateMatrix(createDummyAlphabetMapping(dna), piStar);
    for (let i = 0; i < A; i++) for (let j = 0; j < A; j++) if (i !== j) Qbase.setRate(i, j, piStar[j]); Qbase.setNegativeDiagonal();
    const base: TKF92Params = { sub: Qbase, indel: { lambda: 0.01, mu: 0.011, r: 0.5 } } as any;
    const term = gtrBlockGibbsPrior(base, { normalize: false, init: { exchangeabilities: [2.5, 0.6, 0.9, 1.1, 4.0, 0.7], frequencies: piStar }, blockSize: 1 });
    const exchOp = term.operators![0];
    const subLL = (e: Map<string, StateSlot>) => holmesRubinEStep(history, tkf92ParamsFromState(e, base).sub as any).logL;
    const prior = (e: Map<string, StateSlot>) => term.logProb!({ history, extra: e } as ChainState);

    const run = (kind: 'block' | 'rw', iters: number, burn: number): number[][] => {
      let extra = term.sampleInitial!(rng, { history, extra: new Map<string, StateSlot>() } as ChainState); let curLL = subLL(extra), curPr = prior(extra);
      const samples: number[][] = [[], [], [], [], [], []];
      for (let it = 0; it < iters; it++) {
        let proposed: Map<string, StateSlot>, opLogHR: number;
        if (kind === 'block') { const r = exchOp.propose({ history, extra } as ChainState, rng); proposed = r.proposed.extra; opLogHR = r.logHR; }
        else { const x = (extra.get('gtr.exchangeabilities')!.value as number[]).slice(); const e = Math.floor(rng() * 6); const z = Math.sqrt(-2 * Math.log(rng())) * Math.cos(2 * Math.PI * rng()); const xn = x[e] * Math.exp(0.4 * z); const xo = x[e]; x[e] = xn; proposed = new Map(extra); proposed.set('gtr.exchangeabilities', { kind: 'RealArray', value: x }); opLogHR = Math.log(xn) - Math.log(xo); }
        const newLL = subLL(proposed), newPr = prior(proposed);
        if (Math.log(rng()) < opLogHR + (newLL - curLL) + (newPr - curPr)) { extra = proposed; curLL = newLL; curPr = newPr; }
        if (it >= burn) { const x = extra.get('gtr.exchangeabilities')!.value as number[]; for (let e = 0; e < 6; e++) samples[e].push(x[e]); }
      }
      return samples;
    };
    const dir = (S: number[][]) => { const n = S[0].length; const out = [0, 0, 0, 0, 0, 0]; for (let t = 0; t < n; t++) { let z = 0; for (let e = 0; e < 6; e++) z += S[e][t]; for (let e = 0; e < 6; e++) out[e] += S[e][t] / z; } return out.map(x => x / n); };
    const dB = dir(run('block', 18000, 3000)), dR = dir(run('rw', 30000, 5000));
    let maxDev = 0; for (let e = 0; e < 6; e++) maxDev = Math.max(maxDev, Math.abs(dB[e] - dR[e]));
    // eslint-disable-next-line no-console
    console.log(`HR block-Gibbs DB: max |block-dir − rw-dir| = ${maxDev.toFixed(4)} (MC noise floor ~0.005)`);
    expect(maxDev).toBeLessThan(0.02);
  }, 600000);
});
