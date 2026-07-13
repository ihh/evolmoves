/**
 * #19 CROSS-ALPHABET / CROSS-SCALE validation of the pendant-alignment MARGINAL used by the deferred BMTR
 * move — the PROTEIN companion of `deferred-reattach-weight-gapped.test.ts` (which is DNA-only).  Together
 * they make a premature "deferredWeight is correct" claim structurally impossible: exact agreement is pinned
 * on BOTH alphabets, gapped AND ungapped sampled midpoints, plus an upper-bound tooth at a scale where exact
 * enumeration is infeasible.
 *
 * `deferredReattachWeightFromSplit(h_m,…).deferredWeight` claims to equal the EXACT target pendant marginal
 *     M = logSumExp_{DISTINCT φ_mx} logTarget(H'(φ_mx))
 * for a SAMPLED split history `h_m` (the SampleMidpoint output; m's column set may be all-match-to-l OR
 * gapped).  We check it three ways:
 *
 *   1 EXACT (small protein): brute-force enumerate distinct pendant alignments, require |deferredWeight − M|
 *     < 1e-8 over ≥50 probes including gapped midpoints — the decisive check (definitionally-correct M).
 *   2 UPPER BOUND (medium protein, exact infeasible): sample pendant alignments from the (m,x) pair-HMM
 *     Forward by stochastic traceback; a true marginal upper-bounds ANY finite subset ⇒ require
 *     deferredWeight ≥ logSumExp(distinct samples) − 1e-6 (an inflated-but-not-a-marginal value could pass,
 *     but a too-SMALL value fails — the complement of tooth 1's direction).
 *
 * The algebraic derivation of `deferredWeight = getLogForward + mInvisibleSub + logIndelRest −
 * tkf92RootLengthLogProb(Lm)` lives in `reattach-marginal.ts`; this is its adversarial numeric check.
 */
import { pruneGraftAlignForward, makeTKFLogLikelihood } from '../mcmc';
import { enumerateAttachmentCandidates, neighboursOf } from '../mcmc-runner';
import { deferredReattachWeightFromSplit } from '../reattach-marginal';
import { logHistoryRootPSWM } from '../felsenstein';
import { SmideForwardMatrix } from '../smide';
import { StatePathToPairAlign } from '../hmm';
import { FullEnvelope } from '../envelope';
import { parseTreeAndMSA, History, DeleteBranch, BuildMSA, AddBranch } from '../history';
import { PairwiseAlignment } from '../pairalign';
import { denseRateMatrixFromJSON } from '../submat';
import { TKF92Params, TKF92JointPairHMM } from '../tkf';
import { GetTreeNodes, degree, makeBranchKey, Node } from '../tree';
import { ColumnNodes } from '../msa';
import { extendedObservedAlphabet, decodeResidue } from '../iupac';
import { forkRng, seededRNG } from '../rng';
import { logSumExp } from '../mathutil';
import * as fs from 'fs';
import * as path from 'path';

const lg = JSON.parse(fs.readFileSync(path.join(__dirname, '__data__/lg.json'), 'utf8'));
const params: TKF92Params = { sub: denseRateMatrixFromJSON(lg), indel: { lambda: 0.02, mu: 0.021, r: 0.5 } };
const ext = extendedObservedAlphabet((lg.alphabet as string).split(''));
const dc = (c: string) => decodeResidue(c, ext, 'lenient');
const mkLCG = (seed: number) => { let s = (seed >>> 0) || 1; return () => { s = (1103515245 * s + 12345) >>> 0; return s / 0x100000000; }; };

// Small protein: 5 taxa, short seqs with COMPLEMENTARY gaps ⇒ pruned internal edges carry mixed
// insert+delete regions ⇒ nondeterministic (gapped) midpoint attribution.
function smallProt(): History {
  return parseTreeAndMSA('(((a:1,b:1)f:1,c:1)g:1,(d:1,e:1)k:1)r;', new Map([
    ['a', 'MK-LTA'], ['b', 'M-KLTA'], ['c', 'MKL-TA'], ['d', 'M-KLSA'], ['e', 'MK-LSA'],
    ['f', '******'], ['g', '******'], ['k', '******'], ['r', '******'],
  ]), ext.alphabet, '-', dc).history;
}
// Medium protein: 6 taxa, ~12-residue seqs ⇒ Lm·Lx well past brute-force, exercises the upper-bound tooth.
function medProt(): History {
  return parseTreeAndMSA('(((a:1,b:1)g:1,c:1)h:1,((d:1,e:1)m:1,f:1)k:1)r;', new Map([
    ['a', 'MKLTAVSGDR-EW'], ['b', 'MK-TAVSGDRHEW'], ['c', 'MKLTA-SGDRHEW'], ['d', 'MKLTAVSG-RHEW'], ['e', 'M-LTAVSGDRHEW'], ['f', 'MKLTAVSGDRHE-'],
    ['g', '*************'], ['h', '*************'], ['m', '*************'], ['k', '*************'], ['r', '*************'],
  ]), ext.alphabet, '-', dc).history;
}

function enumDistinct(Lm: number, Lx: number): PairwiseAlignment[] {
  const seen = new Map<string, PairwiseAlignment>();
  const rec = (im: number, ix: number, ms: [number, number][]) => {
    if (im === Lm && ix === Lx) { const k = ms.map(a => `${a[0]},${a[1]}`).join(';'); if (!seen.has(k)) seen.set(k, new PairwiseAlignment([...ms], Lm, Lx)); return; }
    if (im < Lm && ix < Lx) rec(im + 1, ix + 1, [...ms, [im, ix]]);
    if (im < Lm) rec(im + 1, ix, ms);
    if (ix < Lx) rec(im, ix + 1, ms);
  };
  rec(0, 0, []); return [...seen.values()];
}

test('deferredWeight == exact pendant marginal on PROTEIN (gapped + ungapped midpoints)', async () => {
  const h = smallProt(); const lt = makeTKFLogLikelihood(params);
  const internal = [...GetTreeNodes(h.tree)].filter(v => degree(v, h.tree) >= 3);
  let checked = 0, gapped = 0, maxErr = 0, seed = 1;
  for (const j of internal) {
    const nbrs = neighboursOf(j, h.tree);
    for (const x of nbrs) {
      if (degree(x, h.tree) !== 1) continue;
      for (const c of enumerateAttachmentCandidates(h.tree, j, x, nbrs, false)) {
        for (let s = 0; s < 4; s++) {
          const rng = forkRng(mkLCG(seed++ * 2654435761));
          const lLn = h.branchLength.get(makeBranchKey(c.l, c.n))!, lJx = h.branchLength.get(makeBranchKey(j, x))!;
          const bd = await pruneGraftAlignForward(rng, c.i, j, x, c.l, c.n, h, 0.4 * lLn, lJx, Infinity, params, 500);
          if (!bd.valid || !Number.isFinite(bd.logLHPrime)) continue;
          const [h_m, hx] = DeleteBranch(j, x, bd.h_prime);   // m = j
          const Lm = h_m.seqLen.get(j) ?? 0, Lx = hx.seqLen.get(x) ?? 0;
          if (Lm * Lx > 42 || Lm === 0 || Lx === 0) continue;
          let mCols = 0; for (const col of BuildMSA(h_m)) if (ColumnNodes(col).has(j)) mCols++;
          if (mCols !== (h_m.seqLen.get(c.l) ?? -1)) gapped++;
          const dw = (await deferredReattachWeightFromSplit(h_m, hx, j, x, lJx, params)).deferredWeight;
          const per: number[] = [];
          for (const phi of enumDistinct(Lm, Lx)) { const v = await lt(AddBranch(j, x, h_m, hx, lJx, phi)); if (Number.isFinite(v)) per.push(v); }
          if (!per.length) continue;
          maxErr = Math.max(maxErr, Math.abs(dw - logSumExp(per))); checked++;
        }
      }
    }
  }
  // eslint-disable-next-line no-console
  console.log(`protein-exact: checked=${checked} gapped=${gapped}  max|deferredWeight − M|=${maxErr.toExponential(3)}`);
  expect(checked).toBeGreaterThan(50);
  expect(gapped).toBeGreaterThan(5);            // genuinely exercises the gapped-midpoint path
  expect(maxErr).toBeLessThan(1e-8);
});

test('deferredWeight upper-bounds any finite pendant-alignment sample (medium protein, exact infeasible)', async () => {
  const h = medProt();
  const internal = [...GetTreeNodes(h.tree)].filter(v => degree(v, h.tree) >= 3);
  let checked = 0, violations = 0, seed = 5;
  for (const j of internal) {
    const nbrs = neighboursOf(j, h.tree);
    for (const x of nbrs) {
      if (degree(x, h.tree) !== 1) continue;
      for (const c of enumerateAttachmentCandidates(h.tree, j, x, nbrs, false)) {
        if (checked >= 8) break;
        const lLn = h.branchLength.get(makeBranchKey(c.l, c.n))!, lJx = h.branchLength.get(makeBranchKey(j, x))!;
        const bd = await pruneGraftAlignForward(forkRng(mkLCG(seed++ * 40503)), c.i, j, x, c.l, c.n, h, 0.4 * lLn, lJx, Infinity, params, 500);
        if (!bd.valid || !Number.isFinite(bd.logLHPrime)) continue;
        const [h_m, hx] = DeleteBranch(j, x, bd.h_prime);
        const Lm = h_m.seqLen.get(j) ?? 0, Lx = hx.seqLen.get(x) ?? 0;
        if (Lm * Lx <= 42 || Lm === 0 || Lx === 0) continue;     // ensure exact is INfeasible ⇒ this tooth matters
        const dw = (await deferredReattachWeightFromSplit(h_m, hx, j, x, lJx, params)).deferredWeight;
        // Sample distinct pendant alignments from the (m,x) pair-HMM Forward by stochastic traceback.
        const seqm = logHistoryRootPSWM(h_m, j, params.sub), seqx = logHistoryRootPSWM(hx, x, params.sub);
        const hmm = new TKF92JointPairHMM(params, lJx); const nStates = hmm.getLogTransitionMatrix().length;
        const fwd = new SmideForwardMatrix(hmm, seqm, seqx, FullEnvelope(seqm.length, seqx.length, nStates));
        const lt = makeTKFLogLikelihood(params); const rngT = forkRng(mkLCG((seed + 3) * 22695477));
        const seen = new Map<string, PairwiseAlignment>();
        for (let k = 0; k < 80; k++) { try { const { path: pth } = fwd.traceback(rngT); const a = StatePathToPairAlign(hmm, pth); seen.set(a.getPairs().map(pp => `${pp[0]},${pp[1]}`).join(';'), a); } catch { /* no path */ } }
        const per: number[] = [];
        for (const phi of seen.values()) { const v = await lt(AddBranch(j, x, h_m, hx, lJx, phi)); if (Number.isFinite(v)) per.push(v); }
        if (!per.length) continue;
        if (dw < logSumExp(per) - 1e-6) violations++;
        checked++;
      }
    }
  }
  // eslint-disable-next-line no-console
  console.log(`protein-upperbound: checked=${checked}  violations=${violations}`);
  expect(checked).toBeGreaterThan(3);
  expect(violations).toBe(0);
});
