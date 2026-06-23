// #161 Phase 1b: tree inside-outside E-step → expected counts N_ij + dwell T_i,
// validated against conditioned (rejection) Monte Carlo on a small 3-leaf fixture.
// Key identity: with branch joint J(a,b) ∝ outInto(a)·P_ab(t)·inside(b)/Z, the P_ab
// in the HR expectation cancels, so
//   w_i  = (1/Z) Σ_ab outInto(a) inside(b) I_ii^{ab}(t)
//   u_ij = (Q_ij/Z) Σ_ab outInto(a) inside(b) I_ij^{ab}(t)
import * as math from 'mathjs';
import { seededRNG } from '../rng';

const Aa = 4;
const pi = [0.1, 0.2, 0.3, 0.4];
const rho: number[][] = [[0, 1, 2, 0.5], [1, 0, 1.5, 3], [2, 1.5, 0, 0.8], [0.5, 3, 0.8, 0]];
const Q: number[][] = Array.from({ length: Aa }, () => new Array(Aa).fill(0));
for (let i = 0; i < Aa; i++) { let s = 0; for (let j = 0; j < Aa; j++) if (j !== i) { Q[i][j] = rho[i][j] * pi[j]; s += Q[i][j]; } Q[i][i] = -s; }
const sq = pi.map(Math.sqrt);
const S: number[][] = Array.from({ length: Aa }, (_, i) => Array.from({ length: Aa }, (_, j) => sq[i] * Q[i][j] / sq[j]));
for (let i = 0; i < Aa; i++) for (let j = i + 1; j < Aa; j++) { const m = 0.5 * (S[i][j] + S[j][i]); S[i][j] = m; S[j][i] = m; }
const ev: any = math.eigs(S).eigenvectors;
const lam: number[] = new Array(Aa); const U: number[][] = Array.from({ length: Aa }, () => new Array(Aa).fill(0));
for (let k = 0; k < Aa; k++) { lam[k] = typeof ev[k].value === 'number' ? ev[k].value : ev[k].value.re; const v = Array.isArray(ev[k].vector) ? ev[k].vector : ev[k].vector.toArray(); for (let i = 0; i < Aa; i++) U[i][k] = typeof v[i] === 'number' ? v[i] : v[i].re; }
const Pmat = (t: number): number[][] => Array.from({ length: Aa }, (_, a) => Array.from({ length: Aa }, (_, b) => { let s = 0; for (let k = 0; k < Aa; k++) s += U[a][k] * U[b][k] * Math.exp(lam[k] * t); return Math.sqrt(pi[b] / pi[a]) * s; }));
const Jkl = (k: number, l: number, t: number) => Math.abs(lam[k] - lam[l]) < 1e-9 ? t * Math.exp(lam[k] * t) : (Math.exp(lam[k] * t) - Math.exp(lam[l] * t)) / (lam[k] - lam[l]);
const Iijab = (i: number, j: number, a: number, b: number, t: number) => { let s = 0; for (let k = 0; k < Aa; k++) for (let l = 0; l < Aa; l++) s += U[a][k] * U[i][k] * U[j][l] * U[b][l] * Jkl(k, l, t); return (sq[i] * sq[b]) / (sq[a] * sq[j]) * s; };

// rooted tree: 0=root → [1,2], 1 → [3,4]; leaves 2,3,4
const children: Record<number, number[]> = { 0: [1, 2], 1: [3, 4], 2: [], 3: [], 4: [] };
const blen: Record<number, number> = { 1: 0.4, 2: 0.3, 3: 0.6, 4: 0.5 };  // branch len to that child
const leafObs: Record<number, number> = { 2: 0, 3: 3, 4: 1 };
const branches = [1, 2, 3, 4];  // each child node identifies its branch
const P: Record<number, number[][]> = {}; for (const c of branches) P[c] = Pmat(blen[c]);

// inside
const inVec: Record<number, number[]> = {};
const msg: Record<number, number[]> = {};  // msg_c(a) = Σ_b P_c_{ab} inVec[c][b]
function inside(n: number): void {
  if (children[n].length === 0) { inVec[n] = Array.from({ length: Aa }, (_, a) => a === leafObs[n] ? 1 : 0); return; }
  for (const c of children[n]) inside(c);
  for (const c of children[n]) msg[c] = Array.from({ length: Aa }, (_, a) => { let s = 0; for (let b = 0; b < Aa; b++) s += P[c][a][b] * inVec[c][b]; return s; });
  inVec[n] = Array.from({ length: Aa }, (_, a) => children[n].reduce((p, c) => p * msg[c][a], 1));
}
inside(0);
const Z = pi.reduce((s, p, a) => s + p * inVec[0][a], 0);

// outside: outInto_c(a) = outVec[parent][a] × Π_{siblings c'} msg_{c'}(a)
const outVec: Record<number, number[]> = { 0: [...pi] };
const outInto: Record<number, number[]> = {};
function outside(n: number): void {
  for (const c of children[n]) {
    outInto[c] = Array.from({ length: Aa }, (_, a) => outVec[n][a] * children[n].filter(x => x !== c).reduce((p, s) => p * msg[s][a], 1));
    outVec[c] = Array.from({ length: Aa }, (_, b) => { let s = 0; for (let a = 0; a < Aa; a++) s += outInto[c][a] * P[c][a][b]; return s; });
  }
  for (const c of children[n]) outside(c);
}
outside(0);

// accumulate HR expectations over branches (one column)
const Nij: number[][] = Array.from({ length: Aa }, () => new Array(Aa).fill(0));
const Ti: number[] = new Array(Aa).fill(0);
for (const c of branches) {
  const t = blen[c], o = outInto[c], inn = inVec[c];
  for (let i = 0; i < Aa; i++) {
    let wsum = 0; for (let a = 0; a < Aa; a++) for (let b = 0; b < Aa; b++) wsum += o[a] * inn[b] * Iijab(i, i, a, b, t);
    Ti[i] += wsum / Z;
    for (let j = 0; j < Aa; j++) if (j !== i) { let u = 0; for (let a = 0; a < Aa; a++) for (let b = 0; b < Aa; b++) u += o[a] * inn[b] * Iijab(i, j, a, b, t); Nij[i][j] += Q[i][j] * u / Z; }
  }
}

// conditioned Monte Carlo
const rng = seededRNG(11);
const M = 6_000_000;
let acc = 0; const TiMC = new Array(Aa).fill(0); const NijMC: number[][] = Array.from({ length: Aa }, () => new Array(Aa).fill(0));
function simBranch(a: number, t: number, dwell: number[], cnt: number[][]): number {
  let st = a, tt = 0;
  for (;;) { const rate = -Q[st][st]; const dt = -Math.log(rng()) / rate; if (tt + dt >= t) { dwell[st] += t - tt; return st; } dwell[st] += dt; tt += dt; let u = rng() * rate, nj = st; for (let j = 0; j < Aa; j++) if (j !== st) { u -= Q[st][j]; if (u <= 0) { nj = j; break; } } cnt[st][nj]++; st = nj; }
}
for (let s = 0; s < M; s++) {
  const dwell = new Array(Aa).fill(0); const cnt: number[][] = Array.from({ length: Aa }, () => new Array(Aa).fill(0));
  // draw root ~ π
  let u = rng(), r0 = 0; for (let a = 0; a < Aa; a++) { u -= pi[a]; if (u <= 0) { r0 = a; break; } }
  const st: Record<number, number> = { 0: r0 };
  st[1] = simBranch(r0, blen[1], dwell, cnt);
  st[2] = simBranch(r0, blen[2], dwell, cnt);
  st[3] = simBranch(st[1], blen[3], dwell, cnt);
  st[4] = simBranch(st[1], blen[4], dwell, cnt);
  if (st[2] === leafObs[2] && st[3] === leafObs[3] && st[4] === leafObs[4]) { acc++; for (let i = 0; i < Aa; i++) { TiMC[i] += dwell[i]; for (let j = 0; j < Aa; j++) NijMC[i][j] += cnt[i][j]; } }
}
console.log(`column likelihood Z=${Z.toExponential(4)}   MC accepted ${acc}/${M} (${(100 * acc / M).toFixed(2)}%)`);
console.log(`\n  dwell T_i  analytic [${Ti.map(x => x.toFixed(4)).join(', ')}]   Σ=${Ti.reduce((a, b) => a + b, 0).toFixed(4)} (should=Σ branch len=${branches.reduce((s, c) => s + blen[c], 0)})`);
console.log(`  dwell T_i  MC       [${TiMC.map(x => (x / acc).toFixed(4)).join(', ')}]`);
console.log(`\n  expected substitution counts N_ij (analytic vs MC):`);
for (let i = 0; i < Aa; i++) for (let j = 0; j < Aa; j++) if (i !== j && (Nij[i][j] > 0.01 || NijMC[i][j] / acc > 0.01)) console.log(`    N_${i}${j}  analytic ${Nij[i][j].toFixed(4)}   MC ${(NijMC[i][j] / acc).toFixed(4)}`);
