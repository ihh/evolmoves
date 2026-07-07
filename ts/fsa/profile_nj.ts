/**
 * Warm-start variant 3 — profile neighbour-joining progressive alignment.
 *
 * Online NJ over the t_ML distance matrix: each round picks the min-Q-criterion pair
 * (i,j), places ancestor w with the NJ branch-length formula (δ_iw, δ_jw), aligns the
 * two by profile Viterbi, Felsenstein-peels their column CLVs to w's PSWM, merges
 * their sub-MSAs, and re-estimates (by alignment, steps 1–2) the distance from w's
 * PSWM to every remaining item.  Repeats while >1 item remains.  The final item's
 * accumulated sub-MSA is the alignment; the online NJ guide tree is discarded (steps
 * 5–6 rebuild the tree with BioNJ).  All-TS, like {@link viterbiSingleLinkageMSA}.
 */
import { Real, logSumExp , Util } from '../mathutil';
import { buildPairHMMParams } from './pair_fb';
import { newtonOnLogTau } from './newton';
import { ProfileCol, pairFBProfile, pairViterbiProfile } from './profile_pair';
import { ViterbiSLInput, MSAResult } from './viterbi_sl';

const NEG = -Infinity;
const MIN_BL = 1e-3;

interface Profile { clv: ProfileCol[]; sub: Array<Map<number, number>>; }   // sub[col] = origSeq→residue

/** out[a] = log Σ_b P_ab e^{clv[b]} — Felsenstein message of a child CLV over a branch. */
function pull(clv: ProfileCol, logP: Real[][], A: number): ProfileCol {
  const out = new Array<Real>(A);
  for (let a = 0; a < A; a++) { const t: Real[] = []; const row = logP[a]; for (let b = 0; b < A; b++) t.push(row[b] + clv[b]); out[a] = logSumExp(t); }
  return out;
}
const logMat = (P: Real[][]): Real[][] => P.map(row => row.map(v => v > 0 ? Util.log(v) : NEG));

export function profileNJMSA(inp: ViterbiSLInput): MSAResult {
  const n = inp.sequences.length;
  const A = inp.pi.length;
  const tauInit = inp.tauInit ?? 1.0, nIters = inp.nNewtonIters ?? 5;
  const oneHot = (res: number): ProfileCol => { const c = new Array<Real>(A).fill(NEG); c[res] = 0; return c; };
  const pij = (tau: number) => buildPairHMMParams({ lambda: inp.lambda, mu: inp.mu, r: inp.r, tau, Qsub: inp.Qsub, pi: inp.pi });

  // t_ML between two profiles (steps 1–2 generalised): FB → Newton on log τ.
  const tML = (X: ProfileCol[], Y: ProfileCol[]): number => {
    const fb = pairFBProfile(X, Y, pij(tauInit));
    return newtonOnLogTau({ lambda: inp.lambda, mu: inp.mu, r: inp.r, tauInit, Qsub: inp.Qsub, N: fb.N, W: fb.W, nIters }).tau;
  };

  // Active profiles (one per sequence initially) + full t_ML distance matrix.
  const profiles: Array<Profile | null> = inp.sequences.map((seq, i) => ({
    clv: seq.map(oneHot), sub: seq.map((_, k) => new Map<number, number>([[i, k]])),
  }));
  const active = new Set<number>(profiles.map((_, i) => i));
  const d = new Map<string, number>();
  const dk = (a: number, b: number) => a < b ? `${a},${b}` : `${b},${a}`;
  const act = [...active];
  for (let a = 0; a < act.length; a++) for (let b = a + 1; b < act.length; b++) d.set(dk(act[a], act[b]), tML(profiles[act[a]]!.clv, profiles[act[b]]!.clv));

  while (active.size > 1) {
    const ids = [...active];
    const m = ids.length;
    const rsum = new Map<number, number>();
    for (const u of ids) { let s = 0; for (const k of ids) if (k !== u) s += d.get(dk(u, k))!; rsum.set(u, s); }
    // Min-Q pair (NJ distance correction); for m=2 just join the two.
    let bi = ids[0], bj = ids[1], bestQ = Infinity;
    if (m > 2) {
      for (let a = 0; a < m; a++) for (let b = a + 1; b < m; b++) {
        const u = ids[a], v = ids[b];
        const Q = (m - 2) * d.get(dk(u, v))! - rsum.get(u)! - rsum.get(v)!;
        if (Q < bestQ) { bestQ = Q; bi = u; bj = v; }
      }
    }
    const duv = d.get(dk(bi, bj))!;
    let dIw: number, dJw: number;
    if (m > 2) { dIw = 0.5 * duv + (rsum.get(bi)! - rsum.get(bj)!) / (2 * (m - 2)); dJw = duv - dIw; }
    else { dIw = dJw = duv / 2; }
    dIw = Math.max(MIN_BL, dIw); dJw = Math.max(MIN_BL, dJw);

    // Profile Viterbi align (i,j) at τ = d(i,j); Felsenstein-peel to w's PSWM; merge sub-MSAs.
    const U = profiles[bi]!, Vp = profiles[bj]!;
    const aln = pairViterbiProfile(U.clv, Vp.clv, pij(duv));
    const logPu = logMat(pij(dIw).P), logPv = logMat(pij(dJw).P);
    const wClv: ProfileCol[] = [], wSub: Array<Map<number, number>> = [];
    for (const c of aln.columns) {
      const col = new Map<number, number>();
      let clv: ProfileCol;
      if (c.a !== undefined && c.b !== undefined) {
        for (const [s, x] of U.sub[c.a]) col.set(s, x); for (const [s, y] of Vp.sub[c.b]) col.set(s, y);
        const mu = pull(U.clv[c.a], logPu, A), mv = pull(Vp.clv[c.b], logPv, A);
        clv = mu.map((z, a) => z + mv[a]);
      } else if (c.a !== undefined) {
        for (const [s, x] of U.sub[c.a]) col.set(s, x); clv = pull(U.clv[c.a], logPu, A);
      } else {
        for (const [s, y] of Vp.sub[c.b!]) col.set(s, y); clv = pull(Vp.clv[c.b!], logPv, A);
      }
      wClv.push(clv); wSub.push(col);
    }
    const w = profiles.length;
    profiles.push({ clv: wClv, sub: wSub });
    active.delete(bi); active.delete(bj);
    for (const k of active) d.set(dk(w, k), tML(wClv, profiles[k]!.clv));
    active.add(w);
    profiles[bi] = null; profiles[bj] = null;
  }

  // The surviving profile's sub-MSA is the alignment.
  const rootId = [...active][0];
  const root = profiles[rootId]!;
  const colAssignments: number[][] = inp.sequences.map(s => new Array(s.length).fill(-1));
  for (let c = 0; c < root.sub.length; c++) for (const [seq, res] of root.sub[c]) colAssignments[seq][res] = c;
  return { colAssignments, nCols: root.sub.length };
}
