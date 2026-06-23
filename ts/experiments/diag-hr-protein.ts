// #161 protein scale: does the HR JOINT move survive A=20 (190 exchangeabilities +
// 20 frequencies in ONE proposal)? Truth = LG. Full alignment, equilibrium regime.
import * as math from 'mathjs';
import * as fs from 'fs';
import { seededRNG } from '../rng';
import { denseRateMatrixFromJSON } from '../submat';
import { sampleDirichlet, logDirichletDensity } from '../substmodels/gtr';

const lg = JSON.parse(fs.readFileSync('/home/yam/evolmoves/ts/__tests__/__data__/lg.json', 'utf-8'));
const A = (lg.alphabet as string).length;            // 20
const sub = denseRateMatrixFromJSON(lg);
const M = sub.getMatrix(); const piStar = sub.getEqmProbs();
// symmetric exch S_ij = Q_ij/π_j (= ρ_ij), truth
const rhoStar: number[][] = Array.from({ length: A }, () => new Array(A).fill(0));
for (let i = 0; i < A; i++) for (let j = 0; j < A; j++) if (i !== j) rhoStar[i][j] = (M.get([i, j]) as number) / piStar[j];
const rng = seededRNG(99);

function buildQ(rho: number[][], pi: number[]): number[][] { const Q = Array.from({ length: A }, () => new Array(A).fill(0)); for (let i = 0; i < A; i++) { let s = 0; for (let j = 0; j < A; j++) if (j !== i) { Q[i][j] = rho[i][j] * pi[j]; s += Q[i][j]; } Q[i][i] = -s; } return Q; }
function eig(Q: number[][], pi: number[]) { const sq = pi.map(Math.sqrt); const S = Array.from({ length: A }, (_, i) => Array.from({ length: A }, (_, j) => sq[i] * Q[i][j] / sq[j])); for (let i = 0; i < A; i++) for (let j = i + 1; j < A; j++) { const m = 0.5 * (S[i][j] + S[j][i]); S[i][j] = m; S[j][i] = m; } const e: any = math.eigs(S).eigenvectors; const lam = new Array(A); const U = Array.from({ length: A }, () => new Array(A).fill(0)); for (let k = 0; k < A; k++) { lam[k] = typeof e[k].value === 'number' ? e[k].value : e[k].value.re; const v = Array.isArray(e[k].vector) ? e[k].vector : e[k].vector.toArray(); for (let i = 0; i < A; i++) U[i][k] = typeof v[i] === 'number' ? v[i] : v[i].re; } return { lam, U, sq }; }
const Pmat = (lam: number[], U: number[][], pi: number[], t: number) => Array.from({ length: A }, (_, a) => Array.from({ length: A }, (_, b) => { let s = 0; for (let k = 0; k < A; k++) s += U[a][k] * U[b][k] * Math.exp(lam[k] * t); return Math.sqrt(pi[b] / pi[a]) * s; }));

// 6-leaf balanced tree for more signal
const children: Record<number, number[]> = { 0: [1, 2], 1: [3, 4], 2: [5, 6], 3: [7, 8], 4: [], 5: [9, 10], 6: [], 7: [], 8: [], 9: [], 10: [] };
const parent: Record<number, number> = {}; for (const p in children) for (const c of children[+p]) parent[c] = +p;
const blen: Record<number, number> = {}; for (const c of Object.keys(parent)) blen[+c] = 0.15 + 0.25 * ((+c % 4) / 3);
const leaves = Object.keys(children).filter(n => children[+n].length === 0).map(Number);
const branchNodes = Object.keys(parent).map(Number);
const postorder = [...branchNodes].filter(n => children[n].length > 0).reverse().concat([0]);
const post = [...leaves, ...[...new Set(branchNodes.filter(n => children[n].length > 0))].sort((a, b) => b - a), 0];
const pre = [0, ...[...branchNodes].sort((a, b) => a - b)];

const L = 400;
const cols: number[][] = [];
{ const Q = buildQ(rhoStar, piStar); const { lam, U } = eig(Q, piStar); const Pb: Record<number, number[][]> = {}; for (const c of branchNodes) Pb[c] = Pmat(lam, U, piStar, blen[c]);
  for (let ci = 0; ci < L; ci++) { const st: Record<number, number> = {}; let u = rng(), r = 0; for (let a = 0; a < A; a++) { u -= piStar[a]; if (u <= 0) { r = a; break; } } st[0] = r; for (const n of pre.slice(1)) { const row = Pb[n][st[parent[n]]]; let uu = rng(), s = 0; st[n] = A - 1; for (let b = 0; b < A; b++) { s += row[b]; if (uu <= s) { st[n] = b; break; } } } cols.push(leaves.map(l => st[l])); } }

function eStep(rho: number[][], pi: number[]) {
  const Q = buildQ(rho, pi); const { lam, U, sq } = eig(Q, pi);
  const Pb: Record<number, number[][]> = {}, Jb: Record<number, number[][]> = {};
  for (const c of branchNodes) { Pb[c] = Pmat(lam, U, pi, blen[c]); Jb[c] = Array.from({ length: A }, (_, k) => Array.from({ length: A }, (_, l) => Math.abs(lam[k] - lam[l]) < 1e-9 ? blen[c] * Math.exp(lam[k] * blen[c]) : (Math.exp(lam[k] * blen[c]) - Math.exp(lam[l] * blen[c])) / (lam[k] - lam[l]))); }
  const Gtot = Array.from({ length: A }, () => new Array(A).fill(0)); const rootOcc = new Array(A).fill(0); let logL = 0;
  for (let ci = 0; ci < L; ci++) {
    const obs: Record<number, number> = {}; leaves.forEach((l, i) => obs[l] = cols[ci][i]);
    const inV: Record<number, number[]> = {}; const msg: Record<number, number[]> = {};
    for (const n of post) { if (children[n].length === 0) { inV[n] = Array.from({ length: A }, (_, a) => a === obs[n] ? 1 : 0); continue; } for (const c of children[n]) msg[c] = Array.from({ length: A }, (_, a) => { let s = 0; for (let b = 0; b < A; b++) s += Pb[c][a][b] * inV[c][b]; return s; }); inV[n] = Array.from({ length: A }, (_, a) => children[n].reduce((p, c) => p * msg[c][a], 1)); }
    let Z = 0; for (let a = 0; a < A; a++) Z += pi[a] * inV[0][a]; logL += Math.log(Z);
    for (let a = 0; a < A; a++) rootOcc[a] += pi[a] * inV[0][a] / Z;
    const outV: Record<number, number[]> = { 0: [...pi] }; const outInto: Record<number, number[]> = {};
    for (const n of pre) for (const c of children[n]) { outInto[c] = Array.from({ length: A }, (_, a) => outV[n][a] * children[n].filter(x => x !== c).reduce((p, s) => p * msg[s][a], 1)); outV[c] = Array.from({ length: A }, (_, b) => { let s = 0; for (let a = 0; a < A; a++) s += outInto[c][a] * Pb[c][a][b]; return s; }); }
    for (const c of branchNodes) { const o = outInto[c], inn = inV[c]; const Ot = new Array(A).fill(0), It = new Array(A).fill(0); for (let k = 0; k < A; k++) { let so = 0, si = 0; for (let a = 0; a < A; a++) { so += o[a] * U[a][k] / sq[a]; si += inn[a] * U[a][k] * sq[a]; } Ot[k] = so; It[k] = si; } for (let k = 0; k < A; k++) for (let l = 0; l < A; l++) Gtot[k][l] += Jb[c][k][l] * Ot[k] * It[l] / Z; }
  }
  const VGV = Array.from({ length: A }, (_, i) => Array.from({ length: A }, (_, j) => { let s = 0; for (let k = 0; k < A; k++) for (let l = 0; l < A; l++) s += U[i][k] * U[j][l] * Gtot[k][l]; return s; }));
  const Ti = Array.from({ length: A }, (_, i) => VGV[i][i]);
  const Nij = Array.from({ length: A }, (_, i) => Array.from({ length: A }, (_, j) => i === j ? 0 : Q[i][j] * (sq[i] / sq[j]) * VGV[i][j]));
  return { logL, Ti, Nij, rootOcc };
}
function sampleGamma(shape: number, rate: number): number { if (shape < 1) { const u = rng(); return sampleGamma(shape + 1, rate) * Math.pow(u, 1 / shape); } const d = shape - 1 / 3, c = 1 / Math.sqrt(9 * d); for (;;) { let x, v; do { const u1 = rng(), u2 = rng(); x = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2); v = 1 + c * x; } while (v <= 0); v = v * v * v; const u = rng(); if (u < 1 - 0.0331 * x * x * x * x) return d * v / rate; if (Math.log(u) < 0.5 * x * x + d * (1 - v + Math.log(v))) return d * v / rate; } }
function lgamma(z: number): number { const g = 7, c = [0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7]; if (z < 0.5) return Math.log(Math.PI / Math.sin(Math.PI * z)) - lgamma(1 - z); z -= 1; let x = c[0]; for (let i = 1; i < g + 2; i++) x += c[i] / (z + i); const t = z + g + 0.5; return 0.5 * Math.log(2 * Math.PI) + (z + 0.5) * Math.log(t) - t + Math.log(x); }
const logGammaPdf = (x: number, sh: number, rt: number) => sh * Math.log(rt) - lgamma(sh) + (sh - 1) * Math.log(x) - rt * x;
const EXCH: [number, number][] = []; for (let i = 0; i < A; i++) for (let j = i + 1; j < A; j++) EXCH.push([i, j]);
const aRho = 1, bRho = 1, aPi = 1;

(async () => {
  const totT = eStep(rhoStar.map(r => r.map(() => 1)), [...piStar]).Ti.reduce((a, b) => a + b, 0);
  console.log(`A=${A} (protein, LG truth)  ${EXCH.length} exch + ${A} freq;  ${leaves.length} leaves, ${L} cols`);
  console.log(`E-step Σ T_i=${totT.toFixed(2)} vs Σ(branch)·L=${(branchNodes.reduce((s, c) => s + blen[c], 0) * L).toFixed(2)} (match ⇒ ok)\n`);

  // (B) HR BLOCK exch — propose K randomly-chosen exch from their conditionals
  // (hold the rest). Sweep K. Throughput ∝ K·accept (cost ≈ 1 E-step/move ∀ K).
  console.log(`(B) HR BLOCK exch (K of ${EXCH.length} per move), equilibrium regime:`);
  const IT = 150;
  for (const K of [1, 3, 6, 12, 25, 50, 190]) {
    let rho = rhoStar.map(r => [...r]); let stats = eStep(rho, piStar); let acc = 0, prop = 0;
    for (let it = 0; it < IT; it++) {
      // pick K distinct exch indices
      const idx = [...EXCH.keys()]; for (let s = 0; s < K; s++) { const r = s + Math.floor(rng() * (idx.length - s)); [idx[s], idx[r]] = [idx[r], idx[s]]; }
      const blk = idx.slice(0, K);
      const rhoNew = rho.map(r => [...r]); const xnew: Record<number, number> = {};
      for (const e of blk) { const [i, j] = EXCH[e]; const sh = stats.Nij[i][j] + stats.Nij[j][i] + aRho, rt = stats.Ti[i] * piStar[j] + stats.Ti[j] * piStar[i] + bRho; const x = sampleGamma(sh, rt); rhoNew[i][j] = x; rhoNew[j][i] = x; xnew[e] = x; }
      const statsNew = eStep(rhoNew, piStar);
      let lqF = 0, lqR = 0, pr = 0;
      for (const e of blk) { const [i, j] = EXCH[e]; const xc = rho[i][j]; const shF = stats.Nij[i][j] + stats.Nij[j][i] + aRho, rtF = stats.Ti[i] * piStar[j] + stats.Ti[j] * piStar[i] + bRho; const shR = statsNew.Nij[i][j] + statsNew.Nij[j][i] + aRho, rtR = statsNew.Ti[i] * piStar[j] + statsNew.Ti[j] * piStar[i] + bRho; lqF += logGammaPdf(xnew[e], shF, rtF); lqR += logGammaPdf(xc, shR, rtR); pr += xc - xnew[e]; }
      const logHR = (lqR - lqF) + (statsNew.logL - stats.logL) + pr; prop++;
      if (Math.log(rng()) < logHR) { rho = rhoNew; stats = statsNew; acc++; }
    }
    const a = acc / prop;
    console.log(`   K=${String(K).padStart(3)}  accept ${(100 * a).toFixed(1)}%   throughput K·accept=${(K * a).toFixed(1)} params/move`);
  }

  // (C) HR JOINT freq — all 20 in ONE move
  let pi = new Array(A).fill(1 / A); let st2 = eStep(rhoStar, pi); let a2 = 0, p2 = 0;
  for (let it = 0; it < IT; it++) {
    const aF = st2.rootOcc.map(o => aPi + o); const piNew = sampleDirichlet(aF, rng); const st2n = eStep(rhoStar, piNew); const aR = st2n.rootOcc.map(o => aPi + o);
    const logHR = (logDirichletDensity(pi, aR) - logDirichletDensity(piNew, aF)) + (st2n.logL - st2.logL); p2++;
    if (Math.log(rng()) < logHR) { pi = piNew; st2 = st2n; a2++; }
  }
  console.log(`(C) HR JOINT freq (ALL ${A} at once)    accept ${a2}/${p2} (${(100 * a2 / p2).toFixed(1)}%)   final π L1 to truth=${pi.reduce((s, x, i) => s + Math.abs(x - piStar[i]), 0).toFixed(3)}`);
})();
