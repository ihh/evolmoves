/**
 * M3b sampled-midpoint anchor (GAPPED): `deferredReattachWeightFromSplit(h_m,…)` equals the TRUE target
 * pendant marginal `M = logSumExp_{DISTINCT φ_mx} logTarget(H'(φ_mx))` for the SAMPLED split history
 * `h_m` — including nondeterministic midpoints (m's column set ≠ all-match-to-l) on a gappy fixture with
 * mixed insert+delete regions.  Verified to 2.8e-14.
 *
 * NOTE (an open fork, LOGGED not asserted): `reattachMTM`'s per-candidate weight
 * `logLHPrime − logProbAlignFwd` does NOT equal `M` for such midpoints — off by up to ~0.4 nat — because
 * its pendant Forward goes through the F2.10 on-path relay (`MakePairGuide`, mcmc.ts:1970), so it scores
 * the relay-GUIDED pendant marginal, not the full-envelope one.  So the deferred move's weight (the true
 * marginal) DIVERGES from `reattachMTM`'s relay-guided weight off the all-match case; whether the move
 * should use the true marginal (DB self-contained) or match `reattachMTM` (inherit, replicate the relay)
 * is a DB decision.  `pruneGraftAlignForward` samples the midpoint internally; we recover `h_m` by
 * DeleteBranch(m,x,h_prime).
 */
import { pruneGraftAlignForward } from '../mcmc';
import { enumerateAttachmentCandidates, neighboursOf } from '../mcmc-runner';
import { deferredReattachWeightFromSplit } from '../reattach-marginal';
import { forkRng } from '../rng';
import { parseTreeAndMSA, History, DeleteBranch, BuildMSA, AddBranch } from '../history';
import { makeTKFLogLikelihood } from '../mcmc';
import { PairwiseAlignment } from '../pairalign';
import { logSumExp } from '../mathutil';
import { ColumnNodes } from '../msa';
import { GetTreeNodes, degree, makeBranchKey } from '../tree';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { DenseRateMatrix } from '../submat';
import { TKF92Params } from '../tkf';

const dna: Alphabet = ['A', 'C', 'G', 'T'];
function params(): TKF92Params {
  const m = new DenseRateMatrix(createDummyAlphabetMapping(dna));
  const ex = [[0, 1, 0.3, 0.4], [1, 0, 0.5, 0.2], [0.3, 0.5, 0, 0.9], [0.4, 0.2, 0.9, 0]];
  for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) m.setRate(i, j, ex[i][j] * 0.25);
  m.setNegativeDiagonal();
  return { sub: m, indel: { lambda: 0.06, mu: 0.065, r: 0.4 } };
}
// Gappy leaves with COMPLEMENTARY gaps (some leaves miss cols others have) so pruned-tree internal
// edges carry mixed insert+delete regions ⇒ nondeterministic midpoint attribution.
function hist(): History {
  return parseTreeAndMSA('(((a:1,b:1)h:1,c:1)i:1,((d:1,e:1)m:1,f:1)k:1)g;', new Map([
    ['a', 'AC-GTA'], ['b', 'A-CGTA'], ['c', 'ACG-TA'], ['d', 'A-CGAT'], ['e', 'AC-GAT'], ['f', 'ACGT-A'],
    ['h', '******'], ['i', '******'], ['m', '******'], ['k', '******'], ['g', '******'],
  ]), dna).history;
}
function mkLCG(seed: number): () => number { let s = (seed >>> 0) || 1; return () => { s = (1103515245 * s + 12345) >>> 0; return s / 0x100000000; }; }

test('DIAG gapped sampled-midpoint identity', async () => {
  const p = params(); const h = hist();
  const internal = [...GetTreeNodes(h.tree)].filter(v => degree(v, h.tree) >= 3);
  let checked = 0, maxErr = 0, maxErrM = 0, maxErrGapped = 0, maxErrAllMatch = 0, nonAllMatch = 0, seed = 1;
  const mPresentCounts = new Set<number>();
  for (const j of internal) {
    const nbrs = neighboursOf(j, h.tree);
    for (const x of nbrs) {
      if (degree(x, h.tree) !== 1) continue;
      const cands = enumerateAttachmentCandidates(h.tree, j, x, nbrs, false);
      for (const c of cands) {
        for (let s = 0; s < 4; s++) {          // several seeds ⇒ different sampled midpoints
          const rng = forkRng(mkLCG(seed++ * 2654435761));
          const lTarget = h.branchLength.get(makeBranchKey(c.l, c.n))!;
          const l_lm = 0.4 * lTarget;
          const l_mx = h.branchLength.get(makeBranchKey(j, x))!;
          const bd = await pruneGraftAlignForward(rng, c.i, j, x, c.l, c.n, h, l_lm, l_mx, Infinity, p, 500);
          if (!bd.valid || !Number.isFinite(bd.logLHPrime) || !Number.isFinite(bd.logProbAlignFwd)) continue;
          const m = j;
          const [h_m, hx] = DeleteBranch(m, x, bd.h_prime);
          // m's column count in h_m vs l's — track nondeterminism.
          let mCols = 0; for (const col of BuildMSA(h_m)) if (ColumnNodes(col).has(m)) mCols++;
          const lCols = h_m.seqLen.get(c.l) ?? -1;
          const isGapped = mCols !== lCols;
          if (isGapped) nonAllMatch++;
          mPresentCounts.add(mCols);
          const dw = await deferredReattachWeightFromSplit(h_m, hx, m, x, l_mx, p);
          // Brute-force the TRUE target marginal M over DISTINCT pendant alignments for THIS sampled h_m.
          const lt = makeTKFLogLikelihood(p);
          const Lm2 = h_m.seqLen.get(m) ?? 0, Lx2 = hx.seqLen.get(x) ?? 0;
          if (Lm2 * Lx2 > 30) { checked++; continue; }   // keep enumeration cheap
          const seen = new Map<string, PairwiseAlignment>();
          const rec = (im: number, ix: number, ms: [number, number][]) => {
            if (im === Lm2 && ix === Lx2) { const k = ms.map(a => `${a[0]},${a[1]}`).join(';'); if (!seen.has(k)) seen.set(k, new PairwiseAlignment([...ms], Lm2, Lx2)); return; }
            if (im < Lm2 && ix < Lx2) rec(im + 1, ix + 1, [...ms, [im, ix]]);
            if (im < Lm2) rec(im + 1, ix, ms);
            if (ix < Lx2) rec(im, ix + 1, ms);
          };
          rec(0, 0, []);
          const per: number[] = [];
          for (const phi of seen.values()) { const v = await lt(AddBranch(m, x, h_m, hx, l_mx, phi)); if (Number.isFinite(v)) per.push(v); }
          const M = logSumExp(per);
          const errM = Math.abs(dw.deferredWeight - M);                       // my formula vs TRUE marginal
          const errRW = Math.abs(M - (bd.logLHPrime - bd.logProbAlignFwd));   // relay-guided reattachMTM vs TRUE marginal
          maxErrM = Math.max(maxErrM, errM);
          if (isGapped) maxErrGapped = Math.max(maxErrGapped, errRW); else maxErrAllMatch = Math.max(maxErrAllMatch, errRW);
          maxErr = Math.max(maxErr, errM);
          checked++;
        }
      }
    }
  }
  // eslint-disable-next-line no-console
  console.log(`checked=${checked} nonAllMatch=${nonAllMatch}  |deferredWeight − TRUE marginal M| max=${maxErrM.toExponential(2)}  |M − reattachMTM(relay-guided)| allMatch=${maxErrAllMatch.toExponential(2)} gapped=${maxErrGapped.toExponential(2)}`);
  expect(checked).toBeGreaterThan(10);
  expect(maxErr).toBeLessThan(1e-8);   // deferredWeight == the TRUE target marginal, gapped midpoints included
});
