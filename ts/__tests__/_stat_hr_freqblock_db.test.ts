/**
 * #174 — detailed-balance validation of the data-informed frequency block-Gibbs move
 * (`freqBlockGibbs`, uniformization conditional + sub-simplex block, LaTeX
 * `\secref{subparamgibbs}`).  The production operator must sample the SAME frequency
 * posterior as an independent reference sampler — a single-component log-Gaussian
 * simplex move — on the same target (substitution LL + Dirichlet(1) prior on the
 * frequencies; exchangeabilities held fixed).  Match ⇒ detailed-balance-exact.
 *
 * `freqBlockSize: 2` exercises the sub-simplex block path (K < A): the within-block
 * proportions are resampled with the block total + complement preserved.  Both chains
 * start at the truth (equilibrium regime).  Long-running ⇒ `_stat_`.
 */
import { parseTreeAndMSA } from '../history';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { TKF92Params, tkf92ParamsFromState } from '../tkf';
import { StateSlot, ChainState } from '../priors';
import { holmesRubinEStepAuto } from '../wasm/holmes-rubin-wasm';
import { gtrBlockGibbsPrior } from '../substmodels/gtr-blockgibbs';
import { seededRNG } from '../rng';

describe('_stat_ HR frequency block-Gibbs detailed balance', () => {
  test('freqBlockGibbs samples the same π posterior as a reference logit-RW', () => {
    const dna: Alphabet = ['A', 'C', 'G', 'T'];
    const A = 4;
    const rng = seededRNG(515151);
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
    const term = gtrBlockGibbsPrior(base, { normalize: false, init: { exchangeabilities: [2.5, 0.6, 0.9, 1.1, 4.0, 0.7], frequencies: piStar }, freqBlockSize: 2 });
    const freqOp = term.operators![1];   // [exchBlockGibbs, freqBlockGibbs]
    const subLL = (e: Map<string, StateSlot>) => holmesRubinEStepAuto(history, tkf92ParamsFromState(e, base).sub as any).logL;
    const prior = (e: Map<string, StateSlot>) => term.logProb!({ history, extra: e } as ChainState);
    const normal = () => { const u1 = Math.max(1e-300, rng()); return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * rng()); };

    const run = (kind: 'block' | 'rw', iters: number, burn: number): number[][] => {
      let extra = term.sampleInitial!(rng, { history, extra: new Map<string, StateSlot>() } as ChainState); let curLL = subLL(extra), curPr = prior(extra);
      const samples: number[][] = [[], [], [], []];
      for (let it = 0; it < iters; it++) {
        let proposed: Map<string, StateSlot>, opLogHR: number;
        if (kind === 'block') { const r = freqOp.propose({ history, extra } as ChainState, rng); proposed = r.proposed.extra; opLogHR = r.logHR; }
        else {
          const x = (extra.get('gtr.frequencies')!.value as number[]).slice(); const i = Math.floor(rng() * A); const s = 0.3 * normal(); const xn = x[i] * Math.exp(s);
          if (!(xn < 1)) { proposed = extra; opLogHR = -Infinity; }
          else { const g = (1 - xn) / (1 - x[i]); for (let j = 0; j < A; j++) x[j] = j === i ? xn : x[j] * g; proposed = new Map(extra); proposed.set('gtr.frequencies', { kind: 'RealArray', value: x }); opLogHR = s + (A - 2) * (Math.log(1 - xn) - Math.log(1 - (extra.get('gtr.frequencies')!.value as number[])[i])); }
        }
        const newLL = subLL(proposed), newPr = prior(proposed);
        if (Math.log(rng()) < opLogHR + (newLL - curLL) + (newPr - curPr)) { extra = proposed; curLL = newLL; curPr = newPr; }
        if (it >= burn) { const x = extra.get('gtr.frequencies')!.value as number[]; for (let k = 0; k < A; k++) samples[k].push(x[k]); }
      }
      return samples;
    };
    const mean = (S: number[][]) => S.map(col => col.reduce((a, b) => a + b, 0) / col.length);
    const mB = mean(run('block', 18000, 3000)), mR = mean(run('rw', 30000, 5000));
    let maxDev = 0; for (let k = 0; k < A; k++) maxDev = Math.max(maxDev, Math.abs(mB[k] - mR[k]));
    // eslint-disable-next-line no-console
    console.log(`freq block-Gibbs DB: max |block-mean − rw-mean| = ${maxDev.toFixed(4)} (truth π=[${piStar.join(',')}]); block=[${mB.map(m => m.toFixed(3)).join(',')}] rw=[${mR.map(m => m.toFixed(3)).join(',')}]`);
    expect(maxDev).toBeLessThan(0.02);
  }, 600000);
});
