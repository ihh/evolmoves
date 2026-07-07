/**
 * Warm-start variant 2 — Viterbi + single-linkage progressive alignment.
 *
 * Replaces the FSA/AMAP step (3–4) of the initial-alignment pipeline: instead of
 * Forward–Backward residue posteriors fed to a consistency annealer, each pair X,Y
 * is aligned by **Viterbi** (max-probability path) at its ML divergence time t_ML
 * (steps 1–2, reused), and the MSA is grown by **single-linkage** (Prim's MST under
 * the alignment log-odds): seed with the best-scoring pair, then repeatedly admit the
 * sequence with the highest-odds link to the current MSA, threading it in via that
 * pair's Viterbi alignment.  Steps 5–6 (BioNJ + Fitch) proceed on the resulting MSA.
 *
 * All-TypeScript so the warm-start A/B can run every method on one DP backend.
 */
import { Real , Util } from '../mathutil';
import { forwardBackward, buildPairHMMParams, PairHMMParams } from './pair_fb';
import { newtonOnLogTau } from './newton';

const S = 0, M = 1, I = 2, D = 3, E = 4;
const NEG = -Infinity;

/** One column of a pairwise alignment: which residue (if any) of A and of B it holds. */
export interface PairCol { a?: number; b?: number; }
export interface ViterbiResult { columns: PairCol[]; logJoint: Real; }

/** Viterbi (max-plus) on the TKF92 pair HMM — same emissions/transitions as
 *  {@link forwardBackward}, with `max`+argmax traceback.  Returns the alignment as an
 *  ordered column list (preserving the D/I interleaving) and the path log-probability. */
export function pairViterbi(X: number[], Y: number[], params: PairHMMParams): ViterbiResult {
  const Lx = X.length, Ly = Y.length;
  const logEmitI = Y.map(y => Util.log(params.pi[y]));
  const logEmitD = X.map(x => Util.log(params.pi[x]));
  const logEmitM = X.map(x => Y.map(y => Util.log(params.pi[x] * params.P[x][y])));
  const logChi = params.chi.map(row => row.map(v => v > 0 ? Util.log(v) : NEG));

  const V: Real[][][] = Array.from({ length: Lx + 1 }, () => Array.from({ length: Ly + 1 }, () => Array<Real>(5).fill(NEG)));
  const bp: number[][][] = Array.from({ length: Lx + 1 }, () => Array.from({ length: Ly + 1 }, () => Array<number>(5).fill(-1)));
  V[0][0][S] = 0;
  for (let i = 0; i <= Lx; i++) {
    for (let j = 0; j <= Ly; j++) {
      if (i === 0 && j === 0) continue;
      if (i >= 1 && j >= 1) {
        let bt = -1, bv = NEG;
        for (let t = 0; t < 5; t++) { const v = V[i - 1][j - 1][t] + logChi[t][M]; if (v > bv) { bv = v; bt = t; } }
        V[i][j][M] = bv + logEmitM[i - 1][j - 1]; bp[i][j][M] = bt;
      }
      if (j >= 1) {
        let bt = -1, bv = NEG;
        for (let t = 0; t < 5; t++) { const v = V[i][j - 1][t] + logChi[t][I]; if (v > bv) { bv = v; bt = t; } }
        V[i][j][I] = bv + logEmitI[j - 1]; bp[i][j][I] = bt;
      }
      if (i >= 1) {
        let bt = -1, bv = NEG;
        for (let t = 0; t < 5; t++) { const v = V[i - 1][j][t] + logChi[t][D]; if (v > bv) { bv = v; bt = t; } }
        V[i][j][D] = bv + logEmitD[i - 1]; bp[i][j][D] = bt;
      }
    }
  }
  // Terminate into E from (Lx,Ly).
  let endState = -1, logJoint = NEG;
  for (let t = 0; t < 5; t++) { const v = V[Lx][Ly][t] + logChi[t][E]; if (v > logJoint) { logJoint = v; endState = t; } }
  // Traceback.
  const cols: PairCol[] = [];
  let i = Lx, j = Ly, s = endState;
  while (!(i === 0 && j === 0 && s === S)) {
    if (s === M) { cols.push({ a: i - 1, b: j - 1 }); const t = bp[i][j][M]; i--; j--; s = t; }
    else if (s === I) { cols.push({ b: j - 1 }); const t = bp[i][j][I]; j--; s = t; }
    else if (s === D) { cols.push({ a: i - 1 }); const t = bp[i][j][D]; i--; s = t; }
    else break; // S reached
  }
  cols.reverse();
  return { columns: cols, logJoint };
}

export interface ViterbiSLInput {
  sequences: number[][];
  pairs: Array<[number, number]>;          // candidate links (full or thinned)
  lambda: Real; mu: Real; r: Real; Qsub: Real[][]; pi: Real[];
  tauInit?: Real; nNewtonIters?: Real;
  /** Optional accelerated Viterbi (e.g. the WASM port injected by the pipeline
   *  backend).  Defaults to the in-process TS {@link pairViterbi}. */
  pairViterbiFn?: (X: number[], Y: number[], params: PairHMMParams) => ViterbiResult;
}
export interface MSAResult { colAssignments: number[][]; nCols: number; }

interface Link { a: number; b: number; odds: Real; viterbi: ViterbiResult; }

/** t_ML for a pair (steps 1–2): FB at τ_init → counts → Newton on log τ. */
function estimateTML(X: number[], Y: number[], inp: ViterbiSLInput): Real {
  const p1 = buildPairHMMParams({ lambda: inp.lambda, mu: inp.mu, r: inp.r, tau: inp.tauInit ?? 1.0, Qsub: inp.Qsub, pi: inp.pi });
  const fb = forwardBackward(X, Y, p1, 2.0 /* skip matchPost */);
  return newtonOnLogTau({ lambda: inp.lambda, mu: inp.mu, r: inp.r, tauInit: inp.tauInit ?? 1.0, Qsub: inp.Qsub, N: fb.N, W: fb.W, nIters: inp.nNewtonIters ?? 5 }).tau;
}

export function viterbiSingleLinkageMSA(inp: ViterbiSLInput): MSAResult {
  const n = inp.sequences.length;
  const viterbiFn = inp.pairViterbiFn ?? pairViterbi;
  // Score every candidate link: t_ML, Viterbi alignment, log-odds vs the π·π null.
  const links: Link[] = [];
  for (const [a, b] of inp.pairs) {
    const X = inp.sequences[a], Y = inp.sequences[b];
    const tau = estimateTML(X, Y, inp);
    const params = buildPairHMMParams({ lambda: inp.lambda, mu: inp.mu, r: inp.r, tau, Qsub: inp.Qsub, pi: inp.pi });
    const vit = viterbiFn(X, Y, params);
    const nullLL = X.reduce((s, x) => s + Util.log(inp.pi[x]), 0) + Y.reduce((s, y) => s + Util.log(inp.pi[y]), 0);
    links.push({ a, b, odds: vit.logJoint - nullLL, viterbi: vit });
  }
  links.sort((p, q) => q.odds - p.odds);

  // Growing MSA as ordered column objects; locate[seq][res] -> its column object.
  const columns: Array<Map<number, number>> = [];
  const locate: Array<Array<Map<number, number> | undefined>> = inp.sequences.map(s => new Array(s.length).fill(undefined));
  const inMSA = new Set<number>();
  const idxOf = (col: Map<number, number>): number => columns.indexOf(col);

  const seedPair = (lk: Link): void => {
    for (const c of lk.viterbi.columns) {
      const col = new Map<number, number>();
      if (c.a !== undefined) { col.set(lk.a, c.a); locate[lk.a][c.a] = col; }
      if (c.b !== undefined) { col.set(lk.b, c.b); locate[lk.b][c.b] = col; }
      columns.push(col);
    }
    inMSA.add(lk.a); inMSA.add(lk.b);
  };
  // Attach new sequence z (= b if a in MSA, else a) via the link's Viterbi alignment.
  const attach = (lk: Link): void => {
    const pInMSA = inMSA.has(lk.a);
    const P = pInMSA ? lk.a : lk.b, Z = pInMSA ? lk.b : lk.a;
    // Orient columns so .p is the in-MSA partner, .z the new one.
    const colsPZ = lk.viterbi.columns.map(c => pInMSA ? { p: c.a, z: c.b } : { p: c.b, z: c.a });
    let afterIdx = -1;                              // insert z-insertions right after this column index
    for (const c of colsPZ) {
      if (c.p !== undefined && c.z !== undefined) {  // match: z joins P's residue column
        const col = locate[P][c.p]!; col.set(Z, c.z); locate[Z][c.z] = col; afterIdx = idxOf(col);
      } else if (c.p !== undefined) {                // P-only (z gap): advance the cursor
        afterIdx = idxOf(locate[P][c.p]!);
      } else if (c.z !== undefined) {                // z insertion: new column after the cursor
        const col = new Map<number, number>([[Z, c.z]]); locate[Z][c.z] = col;
        columns.splice(afterIdx + 1, 0, col); afterIdx += 1;
      }
    }
    inMSA.add(Z);
  };

  // Prim's single-linkage over the link graph; seed components by descending odds.
  let progressed = true;
  while (inMSA.size < n && progressed) {
    progressed = false;
    if (inMSA.size === 0) { if (links.length) { seedPair(links[0]); progressed = true; } else break; continue; }
    // best cross-edge (one endpoint in MSA, one out)
    let bestLk: Link | undefined;
    for (const lk of links) {
      const ain = inMSA.has(lk.a), bin = inMSA.has(lk.b);
      if (ain !== bin) { bestLk = lk; break; }       // links sorted desc by odds → first cross-edge is best
    }
    if (bestLk) { attach(bestLk); progressed = true; }
    else {
      // disconnected: seed a new component with the best edge wholly outside the MSA
      const seed = links.find(lk => !inMSA.has(lk.a) && !inMSA.has(lk.b));
      if (seed) { seedPair(seed); progressed = true; }
    }
  }
  // Any sequence with no scored link at all → append as its own (all-gap-elsewhere) columns.
  for (let s = 0; s < n; s++) if (!inMSA.has(s)) {
    for (let res = 0; res < inp.sequences[s].length; res++) { const col = new Map<number, number>([[s, res]]); locate[s][res] = col; columns.push(col); }
    inMSA.add(s);
  }

  // Materialise colAssignments.
  const colAssignments: number[][] = inp.sequences.map(s => new Array(s.length).fill(-1));
  for (let c = 0; c < columns.length; c++) for (const [seq, res] of columns[c]) colAssignments[seq][res] = c;
  return { colAssignments, nCols: columns.length };
}
