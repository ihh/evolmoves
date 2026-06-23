// #161 Phase 2: does the Holmes-Rubin conditional proposal achieve near-Gibbs
// acceptance? Clean synthetic DNA fixture (full alignment, no indels). Compares:
//   (A) baseline single-component log-Gaussian (current production style)
//   (B) HR JOINT exch move:  ρ'_ij ~ Gamma(N_ij+N_ji+a, T_iπ_j+T_jπ_i+b)  (all at once)
//   (C) HR JOINT freq move:  π' ~ Dirichlet(a + rootOccupancy)            (all at once)
// E-step (eigenbasis inside-outside) also returns the substitution LL (Σ log Z),
// so the chain is self-contained.  Hastings ratios recompute stats at the proposal.
import * as math from 'mathjs';
import { seededRNG } from '../rng';
import { sampleDirichlet, logDirichletDensity } from '../substmodels/gtr';

const A = 4;                       // DNA
const piStar = [0.15, 0.30, 0.35, 0.20];
const rhoStar: number[][] = [[0, 2.5, 0.6, 0.9], [2.5, 0, 1.1, 4.0], [0.6, 1.1, 0, 0.7], [0.9, 4.0, 0.7, 0]];
const rng = seededRNG(2026);

function buildQ(rho: number[][], pi: number[]): number[][] {
  const Q = Array.from({ length: A }, () => new Array(A).fill(0));
  for (let i = 0; i < A; i++) { let s = 0; for (let j = 0; j < A; j++) if (j !== i) { Q[i][j] = rho[i][j] * pi[j]; s += Q[i][j]; } Q[i][i] = -s; }
  return Q;
}
function eig(Q: number[][], pi: number[]) {
  const sq = pi.map(Math.sqrt);
  const S = Array.from({ length: A }, (_, i) => Array.from({ length: A }, (_, j) => sq[i] * Q[i][j] / sq[j]));
  for (let i = 0; i < A; i++) for (let j = i + 1; j < A; j++) { const m = 0.5 * (S[i][j] + S[j][i]); S[i][j] = m; S[j][i] = m; }
  const e: any = math.eigs(S).eigenvectors;
  const lam = new Array(A); const U = Array.from({ length: A }, () => new Array(A).fill(0));
  for (let k = 0; k < A; k++) { lam[k] = typeof e[k].value === 'number' ? e[k].value : e[k].value.re; const v = Array.isArray(e[k].vector) ? e[k].vector : e[k].vector.toArray(); for (let i = 0; i < A; i++) U[i][k] = typeof v[i] === 'number' ? v[i] : v[i].re; }
  return { lam, U, sq };
}
const Pmat = (lam: number[], U: number[][], pi: number[], t: number) => Array.from({ length: A }, (_, a) => Array.from({ length: A }, (_, b) => { let s = 0; for (let k = 0; k < A; k++) s += U[a][k] * U[b][k] * Math.exp(lam[k] * t); return Math.sqrt(pi[b] / pi[a]) * s; }));

// rooted 4-leaf tree
const children: Record<number, number[]> = { 0: [1, 2], 1: [3, 4], 2: [5, 6], 3: [], 4: [], 5: [], 6: [] };
const blen: Record<number, number> = { 1: 0.15, 2: 0.20, 3: 0.35, 4: 0.30, 5: 0.25, 6: 0.40 };
const leaves = [3, 4, 5, 6];
const branchNodes = [1, 2, 3, 4, 5, 6];

// simulate full alignment of L columns under (rhoStar, piStar)
const L = 300;
const cols: number[][] = [];   // cols[c][leaf] = state
{
  const Q = buildQ(rhoStar, piStar); const { lam, U } = eig(Q, piStar);
  const Pb: Record<number, number[][]> = {}; for (const c of branchNodes) Pb[c] = Pmat(lam, U, piStar, blen[c]);
  for (let c = 0; c < L; c++) {
    const st: Record<number, number> = {};
    let u = rng(), r = 0; for (let a = 0; a < A; a++) { u -= piStar[a]; if (u <= 0) { r = a; break; } } st[0] = r;
    const order = [1, 2, 3, 4, 5, 6]; const parent: Record<number, number> = { 1: 0, 2: 0, 3: 1, 4: 1, 5: 2, 6: 2 };
    for (const n of order) { const row = Pb[n][st[parent[n]]]; let uu = rng(), s = 0; for (let b = 0; b < A; b++) { s += row[b]; if (uu <= s) { st[n] = b; break; } if (b === A - 1) st[n] = A - 1; } }
    cols.push(leaves.map(l => st[l]));
  }
}

// E-step + LL: inside-outside per column (full alignment), eigenbasis accumulation.
function eStep(rho: number[][], pi: number[]) {
  const Q = buildQ(rho, pi); const { lam, U, sq } = eig(Q, pi);
  const Pb: Record<number, number[][]> = {}; for (const c of branchNodes) Pb[c] = Pmat(lam, U, pi, blen[c]);
  const Jb: Record<number, number[][]> = {};
  for (const c of branchNodes) Jb[c] = Array.from({ length: A }, (_, k) => Array.from({ length: A }, (_, l) => Math.abs(lam[k] - lam[l]) < 1e-9 ? blen[c] * Math.exp(lam[k] * blen[c]) : (Math.exp(lam[k] * blen[c]) - Math.exp(lam[l] * blen[c])) / (lam[k] - lam[l])));
  const Gtot = Array.from({ length: A }, () => new Array(A).fill(0));
  const rootOcc = new Array(A).fill(0);
  let logL = 0;
  const parent: Record<number, number> = { 1: 0, 2: 0, 3: 1, 4: 1, 5: 2, 6: 2 };
  for (let ci = 0; ci < L; ci++) {
    const obs: Record<number, number> = {}; leaves.forEach((l, i) => obs[l] = cols[ci][i]);
    // inside
    const inV: Record<number, number[]> = {}; const msg: Record<number, number[]> = {};
    const post = [3, 4, 5, 6, 1, 2, 0];
    for (const n of post) {
      if (children[n].length === 0) { inV[n] = Array.from({ length: A }, (_, a) => a === obs[n] ? 1 : 0); continue; }
      for (const c of children[n]) msg[c] = Array.from({ length: A }, (_, a) => { let s = 0; for (let b = 0; b < A; b++) s += Pb[c][a][b] * inV[c][b]; return s; });
      inV[n] = Array.from({ length: A }, (_, a) => children[n].reduce((p, c) => p * msg[c][a], 1));
    }
    const Z = pi.reduce((s, p, a) => s + p * inV[0][a], 0);
    logL += Math.log(Z);
    for (let a = 0; a < A; a++) rootOcc[a] += pi[a] * inV[0][a] / Z;
    // outside
    const outV: Record<number, number[]> = { 0: [...pi] }; const outInto: Record<number, number[]> = {};
    const pre = [0, 1, 2, 3, 4, 5, 6];
    for (const n of pre) for (const c of children[n]) {
      outInto[c] = Array.from({ length: A }, (_, a) => outV[n][a] * children[n].filter(x => x !== c).reduce((p, s) => p * msg[s][a], 1));
      outV[c] = Array.from({ length: A }, (_, b) => { let s = 0; for (let a = 0; a < A; a++) s += outInto[c][a] * Pb[c][a][b]; return s; });
    }
    // accumulate eigenbasis G
    for (const c of branchNodes) {
      const o = outInto[c], inn = inV[c];
      const Ot = new Array(A).fill(0), It = new Array(A).fill(0);
      for (let k = 0; k < A; k++) { let so = 0, si = 0; for (let a = 0; a < A; a++) { so += o[a] * U[a][k] / sq[a]; si += inn[a] * U[a][k] * sq[a]; } Ot[k] = so; It[k] = si; }
      for (let k = 0; k < A; k++) for (let l = 0; l < A; l++) Gtot[k][l] += Jb[c][k][l] * Ot[k] * It[l] / Z;
    }
  }
  // back-transform: VGV_ij = Σ_kl U_ik U_jl Gtot_kl ; T_i = VGV_ii, N_ij = Q_ij (√π_i/√π_j) VGV_ij
  const VGV = Array.from({ length: A }, (_, i) => Array.from({ length: A }, (_, j) => { let s = 0; for (let k = 0; k < A; k++) for (let l = 0; l < A; l++) s += U[i][k] * U[j][l] * Gtot[k][l]; return s; }));
  const Ti = Array.from({ length: A }, (_, i) => VGV[i][i]);
  const Nij = Array.from({ length: A }, (_, i) => Array.from({ length: A }, (_, j) => i === j ? 0 : Q[i][j] * (sq[i] / sq[j]) * VGV[i][j]));
  return { logL, Ti, Nij, rootOcc, Q };
}

// ---- proposals ----
function sampleGamma(shape: number, rate: number): number { // Marsaglia-Tsang, rate param
  if (shape < 1) { const u = rng(); return sampleGamma(shape + 1, rate) * Math.pow(u, 1 / shape); }
  const d = shape - 1 / 3, c = 1 / Math.sqrt(9 * d);
  for (;;) { let x, v; do { const u1 = rng(), u2 = rng(); x = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2); v = 1 + c * x; } while (v <= 0); v = v * v * v; const u = rng(); if (u < 1 - 0.0331 * x * x * x * x) return d * v / rate; if (Math.log(u) < 0.5 * x * x + d * (1 - v + Math.log(v))) return d * v / rate; }
}
function logGammaPdf(x: number, shape: number, rate: number): number { return shape * Math.log(rate) - lgamma(shape) + (shape - 1) * Math.log(x) - rate * x; }
function lgamma(z: number): number { const g = 7, c = [0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7]; if (z < 0.5) return Math.log(Math.PI / Math.sin(Math.PI * z)) - lgamma(1 - z); z -= 1; let x = c[0]; for (let i = 1; i < g + 2; i++) x += c[i] / (z + i); const t = z + g + 0.5; return 0.5 * Math.log(2 * Math.PI) + (z + 0.5) * Math.log(t) - t + Math.log(x); }

const EXCH = [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]];   // upper-tri exch index
const aRho = 1, bRho = 1, aPi = 1;

// joint exch Gamma move: returns {rhoNew, logHR_proposal-only} (target ratio added by caller)
function exchGammaPropose(rho: number[][], pi: number[], stats: { Ti: number[]; Nij: number[][] }) {
  const rhoNew = rho.map(r => [...r]);
  const fwdShape: number[] = [], fwdRate: number[] = [], xnew: number[] = [];
  EXCH.forEach(([i, j], e) => {
    const sh = stats.Nij[i][j] + stats.Nij[j][i] + aRho, rt = stats.Ti[i] * pi[j] + stats.Ti[j] * pi[i] + bRho;
    const x = sampleGamma(sh, rt); rhoNew[i][j] = x; rhoNew[j][i] = x; fwdShape.push(sh); fwdRate.push(rt); xnew.push(x);
  });
  return { rhoNew, fwdShape, fwdRate, xnew };
}
function exchGammaLogQ(rhoFrom: number[][], pi: number[], stats: { Ti: number[]; Nij: number[][] }, xTarget: number[]) {
  // log q(• → xTarget) using stats from `rhoFrom` state
  let lq = 0;
  EXCH.forEach(([i, j], e) => { const sh = stats.Nij[i][j] + stats.Nij[j][i] + aRho, rt = stats.Ti[i] * pi[j] + stats.Ti[j] * pi[i] + bRho; lq += logGammaPdf(xTarget[e], sh, rt); });
  return lq;
}

(async () => {
  const rho0 = rhoStar.map(r => r.map(() => 1));   // start exch at uniform (worst case)
  const pi0 = [0.25, 0.25, 0.25, 0.25];

  // sanity: E-step LL + Σ T_i invariant
  const s0 = eStep(rho0, pi0);
  const totT = s0.Ti.reduce((a, b) => a + b, 0), expT = branchNodes.reduce((s, c) => s + blen[c], 0) * L;
  console.log(`E-step sanity: LL=${s0.logL.toFixed(2)}  Σ T_i=${totT.toFixed(3)} vs Σ(branch len)·L=${expT.toFixed(3)}  (match ⇒ E-step ok)\n`);

  // ---- (B) HR JOINT exch move — sweep concentration κ (tighten around conditional mean) ----
  // κ scales shape+rate by κ: same mean, variance/κ ⇒ higher accept, smaller steps.
  console.log(`(B) HR JOINT exch (all 6 exchangeabilities in ONE move), equilibrium regime:`);
  for (const kappa of [1, 2, 4, 8, 16]) {
    let rho = rhoStar.map(r => [...r]); let stats = eStep(rho, pi0);
    let acc = 0, prop = 0; let stepSum = 0; const ITERS = 300;
    const sampled: number[][] = EXCH.map(() => []);
    for (let it = 0; it < ITERS; it++) {
      // forward propose with κ-tightened Gamma
      const rhoNew = rho.map(r => [...r]); const xnew: number[] = [];
      EXCH.forEach(([i, j]) => { const sh = kappa * (stats.Nij[i][j] + stats.Nij[j][i] + aRho), rt = kappa * (stats.Ti[i] * pi0[j] + stats.Ti[j] * pi0[i] + bRho); const x = sampleGamma(sh, rt); rhoNew[i][j] = x; rhoNew[j][i] = x; xnew.push(x); });
      const statsNew = eStep(rhoNew, pi0);
      const xcur = EXCH.map(([i, j]) => rho[i][j]);
      let logQfwd = 0, logQrev = 0;
      EXCH.forEach(([i, j], e) => {
        const shF = kappa * (stats.Nij[i][j] + stats.Nij[j][i] + aRho), rtF = kappa * (stats.Ti[i] * pi0[j] + stats.Ti[j] * pi0[i] + bRho);
        const shR = kappa * (statsNew.Nij[i][j] + statsNew.Nij[j][i] + aRho), rtR = kappa * (statsNew.Ti[i] * pi0[j] + statsNew.Ti[j] * pi0[i] + bRho);
        logQfwd += logGammaPdf(xnew[e], shF, rtF); logQrev += logGammaPdf(xcur[e], shR, rtR);
      });
      const priorRatio = EXCH.reduce((s, _, e) => s + (xcur[e] - xnew[e]), 0);
      const logHR = (logQrev - logQfwd) + (statsNew.logL - stats.logL) + priorRatio;
      prop++;
      if (Math.log(rng()) < logHR) { stepSum += EXCH.reduce((s, _, e) => s + Math.abs(xnew[e] - xcur[e]), 0) / EXCH.length; rho = rhoNew; stats = statsNew; acc++; }
      EXCH.forEach(([i, j], e) => sampled[e].push(rho[i][j]));
    }
    const std = sampled.map(a => { const m = a.reduce((s, x) => s + x, 0) / a.length; return Math.sqrt(a.reduce((s, x) => s + (x - m) ** 2, 0) / a.length); });
    console.log(`   κ=${String(kappa).padStart(2)}  accept ${(100 * acc / prop).toFixed(1)}%  mean|Δρ|/accept=${(stepSum / Math.max(1, acc)).toFixed(3)}  posterior-σ(exch)≈${(std.reduce((s, x) => s + x, 0) / std.length).toFixed(3)}`);
  }

  // ---- (C) HR JOINT freq move acceptance (exch held at truth to isolate) ----
  const ITERS = 400;
  let pi = [...pi0]; let st2 = eStep(rhoStar, pi); let a2 = 0, p2 = 0;
  for (let it = 0; it < ITERS; it++) {
    const aFwd = st2.rootOcc.map(o => aPi + o);
    const piNew = sampleDirichlet(aFwd, rng);
    const st2n = eStep(rhoStar, piNew);
    const aRev = st2n.rootOcc.map(o => aPi + o);
    const logHR = (logDirichletDensity(pi, aRev) - logDirichletDensity(piNew, aFwd)) + (st2n.logL - st2.logL);
    p2++;
    if (Math.log(rng()) < logHR) { pi = piNew; st2 = st2n; a2++; }
  }
  console.log(`(C) HR JOINT freq (all 4 at once)   accept ${a2}/${p2} (${(100 * a2 / p2).toFixed(1)}%)   final π=[${pi.map(x => x.toFixed(3)).join(',')}] (true=[${piStar.join(',')}])`);
})();
