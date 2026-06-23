// #161 Phase 1a: validate the Holmes-Rubin endpoint-conditioned expectations
//   E[N_ij | X(0)=a, X(t)=b]  and  E[T_i | X(0)=a, X(t)=b]
// (eigenbasis J-integral) against a Gillespie CTMC-bridge Monte Carlo.
import * as math from 'mathjs';
import { seededRNG } from '../rng';

const A = 4;
const pi = [0.1, 0.2, 0.3, 0.4];
// symmetric exchangeabilities ρ (i<j), then Q_ij = ρ_ij π_j
const rho: number[][] = [[0, 1, 2, 0.5], [1, 0, 1.5, 3], [2, 1.5, 0, 0.8], [0.5, 3, 0.8, 0]];
const Q: number[][] = Array.from({ length: A }, () => new Array(A).fill(0));
for (let i = 0; i < A; i++) { let s = 0; for (let j = 0; j < A; j++) if (j !== i) { Q[i][j] = rho[i][j] * pi[j]; s += Q[i][j]; } Q[i][i] = -s; }

// --- eigendecomposition of symmetrized S = D^½ Q D^-½ (mirrors submat.ts) ---
const sq = pi.map(Math.sqrt);
const S: number[][] = Array.from({ length: A }, (_, i) => Array.from({ length: A }, (_, j) => sq[i] * Q[i][j] / sq[j]));
for (let i = 0; i < A; i++) for (let j = i + 1; j < A; j++) { const m = 0.5 * (S[i][j] + S[j][i]); S[i][j] = m; S[j][i] = m; }
const decomp: any = math.eigs(S);
const evs = decomp.eigenvectors;
const lam: number[] = new Array(A);
const U: number[][] = Array.from({ length: A }, () => new Array(A).fill(0));
for (let k = 0; k < A; k++) { lam[k] = typeof evs[k].value === 'number' ? evs[k].value : evs[k].value.re; const vec = Array.isArray(evs[k].vector) ? evs[k].vector : evs[k].vector.toArray(); for (let i = 0; i < A; i++) U[i][k] = typeof vec[i] === 'number' ? vec[i] : vec[i].re; }

const Pab = (a: number, b: number, t: number): number => { let s = 0; for (let k = 0; k < A; k++) s += U[a][k] * U[b][k] * Math.exp(lam[k] * t); return Math.sqrt(pi[b] / pi[a]) * s; };
const Jkl = (k: number, l: number, t: number): number => Math.abs(lam[k] - lam[l]) < 1e-9 ? t * Math.exp(lam[k] * t) : (Math.exp(lam[k] * t) - Math.exp(lam[l] * t)) / (lam[k] - lam[l]);
// I_ij^{ab}(t) = (√π_i √π_b)/(√π_a √π_j) Σ_kl U_ak U_ik U_jl U_bl J^{kl}(t)
const Iijab = (i: number, j: number, a: number, b: number, t: number): number => {
  let s = 0;
  for (let k = 0; k < A; k++) for (let l = 0; l < A; l++) s += U[a][k] * U[i][k] * U[j][l] * U[b][l] * Jkl(k, l, t);
  return (sq[i] * sq[b]) / (sq[a] * sq[j]) * s;
};

(async () => {
  const tests: [number, number, number][] = [[0, 3, 0.5], [1, 1, 0.5], [2, 0, 0.8]];
  const rng = seededRNG(20260623);
  const N = 4_000_000;
  for (const [a, b, t] of tests) {
    // analytic
    const p = Pab(a, b, t);
    const T_an = Array.from({ length: A }, (_, i) => Iijab(i, i, a, b, t) / p);
    const Nn_an: number[][] = Array.from({ length: A }, (_, i) => Array.from({ length: A }, (_, j) => i === j ? 0 : Q[i][j] * Iijab(i, j, a, b, t) / p));
    // Monte Carlo bridge (Gillespie from a, accept if ends at b)
    const T_mc = new Array(A).fill(0), accepted = { n: 0 };
    const Nn_mc: number[][] = Array.from({ length: A }, () => new Array(A).fill(0));
    const Tloc = new Array(A).fill(0); const Nloc: number[][] = Array.from({ length: A }, () => new Array(A).fill(0));
    for (let s = 0; s < N; s++) {
      let st = a, tt = 0; Tloc.fill(0); for (const r of Nloc) r.fill(0);
      for (;;) {
        const rate = -Q[st][st];
        const dt = -Math.log(rng()) / rate;
        if (tt + dt >= t) { Tloc[st] += t - tt; break; }
        Tloc[st] += dt; tt += dt;
        // jump
        let u = rng() * rate, nj = st;
        for (let j = 0; j < A; j++) if (j !== st) { u -= Q[st][j]; if (u <= 0) { nj = j; break; } }
        Nloc[st][nj] += 1; st = nj;
      }
      if (st === b) { accepted.n++; for (let i = 0; i < A; i++) { T_mc[i] += Tloc[i]; for (let j = 0; j < A; j++) Nn_mc[i][j] += Nloc[i][j]; } }
    }
    const acc = accepted.n;
    console.log(`\n(a=${a}, b=${b}, t=${t})  P_ab=${p.toFixed(4)}  MC accepted ${acc}/${N} (${(100 * acc / N).toFixed(1)}%)`);
    console.log(`  dwell T_i   analytic [${T_an.map(x => x.toFixed(4)).join(', ')}]  Σ=${T_an.reduce((a, b) => a + b, 0).toFixed(4)} (should=${t})`);
    console.log(`  dwell T_i   MC       [${T_mc.map(x => (x / acc).toFixed(4)).join(', ')}]`);
    // a couple of representative N_ij
    for (const [i, j] of [[a, b], [b, a], [0, 1], [2, 3]] as [number, number][]) {
      if (i !== j) console.log(`  N_${i}${j}  analytic ${Nn_an[i][j].toFixed(4)}   MC ${(Nn_mc[i][j] / acc).toFixed(4)}`);
    }
  }
})();
