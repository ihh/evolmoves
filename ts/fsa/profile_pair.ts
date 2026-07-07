/**
 * Profile-capable pairwise TKF92 alignment for warm-start variant 3 (profile-NJ).
 *
 * A "profile column" is a log-CLV over the alphabet (conditional likelihood of the
 * column's sub-tree given the ancestral residue).  A raw residue is the one-hot
 * profile (0 at the residue, −∞ elsewhere).  Match emission generalises the
 * sequence pair HMM exactly:
 *     emitM(cX, cY) = Σ_a π_a · e^{cX[a]} · ( Σ_b P_ab(τ) · e^{cY[b]} )
 * which collapses to π_{x}·P_{x,y}(τ) when cX, cY are one-hot.  Insert/delete use the
 * column's π-weighted marginal.  Forward–Backward yields the expected counts the same
 * Newton step (`newtonOnLogTau`) consumes for t_ML; Viterbi yields the column path.
 */
import { Real , Util } from '../mathutil';
import { logSumExp } from '../mathutil';
import { PairHMMParams } from './pair_fb';
import { PairCol } from './viterbi_sl';

const S = 0, M = 1, I = 2, D = 3, E = 4;
const NEG = -Infinity;

export type ProfileCol = Real[];   // log-CLV over the alphabet

function lse2(a: Real, b: Real): Real { if (a === NEG) return b; if (b === NEG) return a; const m = Math.max(a, b); return m + Util.log(Util.exp(a - m) + Util.exp(b - m)); }

/** Log-emission tables for the profile pair HMM at the given params. */
function emissions(X: ProfileCol[], Y: ProfileCol[], params: PairHMMParams) {
  const A = params.pi.length;
  const logPi = params.pi.map(p => Util.log(p));
  const logP = params.P.map(row => row.map(v => v > 0 ? Util.log(v) : NEG));
  // msgY[j][a] = log Σ_b P_ab e^{cY[j][b]} (pull Y-col j up to ancestor state a).
  const msgY = Y.map(cy => { const out = new Array<Real>(A); for (let a = 0; a < A; a++) { const t: Real[] = []; for (let b = 0; b < A; b++) t.push(logP[a][b] + cy[b]); out[a] = logSumExp(t); } return out; });
  const logEmitD = X.map(cx => { const t: Real[] = []; for (let a = 0; a < A; a++) t.push(logPi[a] + cx[a]); return logSumExp(t); });
  const logEmitI = Y.map(cy => { const t: Real[] = []; for (let b = 0; b < A; b++) t.push(logPi[b] + cy[b]); return logSumExp(t); });
  const logEmitM = X.map(cx => msgY.map(my => { const t: Real[] = []; for (let a = 0; a < A; a++) t.push(logPi[a] + cx[a] + my[a]); return logSumExp(t); }));
  return { logEmitM, logEmitI, logEmitD, logPi, logP };
}

export interface ProfileFBResult { logZ: Real; N: Real[][]; W: Real[][]; }

/** Forward–Backward on the profile pair HMM → expected transition counts N (5×5) and
 *  emission counts W (A×A, [ancestor][descendant]) for the Newton t_ML step. */
export function pairFBProfile(X: ProfileCol[], Y: ProfileCol[], params: PairHMMParams): ProfileFBResult {
  const Lx = X.length, Ly = Y.length, A = params.pi.length;
  const { logEmitM, logEmitI, logEmitD, logPi, logP } = emissions(X, Y, params);
  const logChi = params.chi.map(row => row.map(v => v > 0 ? Util.log(v) : NEG));

  const F: Real[][][] = Array.from({ length: Lx + 1 }, () => Array.from({ length: Ly + 1 }, () => Array<Real>(5).fill(NEG)));
  F[0][0][S] = 0;
  for (let i = 0; i <= Lx; i++) for (let j = 0; j <= Ly; j++) {
    if (i === 0 && j === 0) continue;
    if (i >= 1 && j >= 1) { const inc: Real[] = []; for (let t = 0; t < 5; t++) inc.push(F[i - 1][j - 1][t] + logChi[t][M]); F[i][j][M] = logSumExp(inc) + logEmitM[i - 1][j - 1]; }
    if (j >= 1) { const inc: Real[] = []; for (let t = 0; t < 5; t++) inc.push(F[i][j - 1][t] + logChi[t][I]); F[i][j][I] = logSumExp(inc) + logEmitI[j - 1]; }
    if (i >= 1) { const inc: Real[] = []; for (let t = 0; t < 5; t++) inc.push(F[i - 1][j][t] + logChi[t][D]); F[i][j][D] = logSumExp(inc) + logEmitD[i - 1]; }
  }
  const logZ = (() => { const inc: Real[] = []; for (let t = 0; t < 5; t++) inc.push(F[Lx][Ly][t] + logChi[t][E]); return logSumExp(inc); })();

  const B: Real[][][] = Array.from({ length: Lx + 1 }, () => Array.from({ length: Ly + 1 }, () => Array<Real>(5).fill(NEG)));
  for (let t = 0; t < 5; t++) B[Lx][Ly][t] = logChi[t][E];
  for (let i = Lx; i >= 0; i--) for (let j = Ly; j >= 0; j--) {
    if (i === Lx && j === Ly) continue;
    for (let t = 0; t < 5; t++) {
      const opts: Real[] = [];
      if (i + 1 <= Lx && j + 1 <= Ly) opts.push(logChi[t][M] + logEmitM[i][j] + B[i + 1][j + 1][M]);
      if (j + 1 <= Ly) opts.push(logChi[t][I] + logEmitI[j] + B[i][j + 1][I]);
      if (i + 1 <= Lx) opts.push(logChi[t][D] + logEmitD[i] + B[i + 1][j][D]);
      B[i][j][t] = opts.length ? logSumExp(opts) : NEG;
    }
  }
  // Expected counts.
  const N: Real[][] = Array.from({ length: 5 }, () => Array<Real>(5).fill(0));
  const W: Real[][] = Array.from({ length: A }, () => Array<Real>(A).fill(0));
  const Nlog: Real[][] = Array.from({ length: 5 }, () => Array<Real>(5).fill(NEG));
  const acc = (from: number, to: number, lp: Real) => { Nlog[from][to] = lse2(Nlog[from][to], lp); };
  for (let i = 0; i <= Lx; i++) for (let j = 0; j <= Ly; j++) for (let t = 0; t < 5; t++) {
    if (F[i][j][t] === NEG) continue;
    if (i + 1 <= Lx && j + 1 <= Ly) acc(t, M, F[i][j][t] + logChi[t][M] + logEmitM[i][j] + B[i + 1][j + 1][M] - logZ);
    if (j + 1 <= Ly) acc(t, I, F[i][j][t] + logChi[t][I] + logEmitI[j] + B[i][j + 1][I] - logZ);
    if (i + 1 <= Lx) acc(t, D, F[i][j][t] + logChi[t][D] + logEmitD[i] + B[i + 1][j][D] - logZ);
  }
  for (let t = 0; t < 5; t++) acc(t, E, F[Lx][Ly][t] + logChi[t][E] - logZ);
  for (let a = 0; a < 5; a++) for (let b = 0; b < 5; b++) N[a][b] = Nlog[a][b] === NEG ? 0 : Util.exp(Nlog[a][b]);
  // Emission counts W[a][b] = Σ_{match cells} P(match here) · P(anc=a,desc=b | cell).
  for (let i = 1; i <= Lx; i++) for (let j = 1; j <= Ly; j++) {
    const post = F[i][j][M] + B[i][j][M] - logZ;                // log P(M at i,j)
    if (post === NEG || !Number.isFinite(post)) continue;
    const cx = X[i - 1], cy = Y[j - 1]; const em = logEmitM[i - 1][j - 1];
    for (let a = 0; a < A; a++) { const mb = logPi[a] + cx[a]; if (mb === NEG) continue; for (let b = 0; b < A; b++) { const lp = post + mb + logP[a][b] + cy[b] - em; if (lp > -40) W[a][b] += Util.exp(lp); } }
  }
  return { logZ, N, W };
}

/** Viterbi on the profile pair HMM → ordered alignment columns + path log-prob. */
export function pairViterbiProfile(X: ProfileCol[], Y: ProfileCol[], params: PairHMMParams): { columns: PairCol[]; logJoint: Real } {
  const Lx = X.length, Ly = Y.length;
  const { logEmitM, logEmitI, logEmitD } = emissions(X, Y, params);
  const logChi = params.chi.map(row => row.map(v => v > 0 ? Util.log(v) : NEG));
  const V: Real[][][] = Array.from({ length: Lx + 1 }, () => Array.from({ length: Ly + 1 }, () => Array<Real>(5).fill(NEG)));
  const bp: number[][][] = Array.from({ length: Lx + 1 }, () => Array.from({ length: Ly + 1 }, () => Array<number>(5).fill(-1)));
  V[0][0][S] = 0;
  for (let i = 0; i <= Lx; i++) for (let j = 0; j <= Ly; j++) {
    if (i === 0 && j === 0) continue;
    if (i >= 1 && j >= 1) { let bt = -1, bv = NEG; for (let t = 0; t < 5; t++) { const v = V[i - 1][j - 1][t] + logChi[t][M]; if (v > bv) { bv = v; bt = t; } } V[i][j][M] = bv + logEmitM[i - 1][j - 1]; bp[i][j][M] = bt; }
    if (j >= 1) { let bt = -1, bv = NEG; for (let t = 0; t < 5; t++) { const v = V[i][j - 1][t] + logChi[t][I]; if (v > bv) { bv = v; bt = t; } } V[i][j][I] = bv + logEmitI[j - 1]; bp[i][j][I] = bt; }
    if (i >= 1) { let bt = -1, bv = NEG; for (let t = 0; t < 5; t++) { const v = V[i - 1][j][t] + logChi[t][D]; if (v > bv) { bv = v; bt = t; } } V[i][j][D] = bv + logEmitD[i - 1]; bp[i][j][D] = bt; }
  }
  let endState = -1, logJoint = NEG;
  for (let t = 0; t < 5; t++) { const v = V[Lx][Ly][t] + logChi[t][E]; if (v > logJoint) { logJoint = v; endState = t; } }
  const cols: PairCol[] = [];
  let i = Lx, j = Ly, s = endState;
  while (!(i === 0 && j === 0 && s === S)) {
    if (s === M) { cols.push({ a: i - 1, b: j - 1 }); const t = bp[i][j][M]; i--; j--; s = t; }
    else if (s === I) { cols.push({ b: j - 1 }); const t = bp[i][j][I]; j--; s = t; }
    else if (s === D) { cols.push({ a: i - 1 }); const t = bp[i][j][D]; i--; s = t; }
    else break;
  }
  cols.reverse();
  return { columns: cols, logJoint };
}
