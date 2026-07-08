/**
 * DIAG (M3b grounding). Three findings, all with the MIDPOINT held FIXED (one split history h_m):
 *
 * (1) FLATNESS: `logLHPrime(φ) − logP_pendant(φ)` is constant across ALL pendant alignments φ_mx (to
 *     3.6e-14) ⇒ the pendant pair-HMM path prob is proportional to the full target given a fixed
 *     midpoint, so the pendant is exactly Rao-Blackwellisable inside reattachMTM's sampled-midpoint
 *     structure.  (Contrast _diag_pendant_phi_independence, which resampled BOTH → 5.3-nat spread.)
 *
 * (2) `G = tkf92RootLengthLogProb(Lm)`: the offset between the ALIGNMENT marginal
 *     (`logSumExp_φ logPairAlignProb`, ₂F₁, indel-orderings summed) and the recipe pieces is exactly
 *     m's TKF92 length prior (equilibrium divided out by the odds emissions).
 *
 * (3) THE STATE-PATH AUGMENTATION (why the move does NOT subtract G): `SmideForwardMatrix.getLogForward`
 *     (sums SMIDE STATE PATHS) ≠ `logSumExp_φ logPairAlignProb` (sums ALIGNMENTS, ₂F₁-marginalising
 *     orderings) — a ~0.05-nat, φ-independent state-path augmentation term.  reattachMTM's augmented
 *     w_z weight runs on the STATE-PATH-augmented getLogForward (via `bd.logAlignMarginalFwd`), NOT the
 *     alignment marginal.  So the deferred move uses `W` (getLogForward-based) directly and inherits
 *     reattachMTM's DB; the G/alignment-marginal (findings 1–2) is a DIFFERENT object, not the weight.
 */
import { parseTreeAndMSA, History, BuildMSA, SplitBranch, AddBranch } from '../history';
import { GetPair } from '../msa';
import { makeTKFLogLikelihood } from '../mcmc';
import { PairwiseAlignment, PairwiseAlignmentMap } from '../pairalign';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { DenseRateMatrix } from '../submat';
import { makeBranchKey, GetTreeNodes, Node } from '../tree';
import { TKF92Params, TKF92JointPairHMM, tkf92RootLengthLogProb } from '../tkf';
import { logHistoryRootPSWM } from '../felsenstein';
import { logPairAlignProb } from '../hmm';
import { logSumExp } from '../mathutil';
import { SmideForwardMatrix } from '../smide';
import { FullEnvelope } from '../envelope';
import { marginalReattachWeightsForEdge } from '../reattach-marginal';

const dna: Alphabet = ['A', 'C', 'G', 'T'];
function params(): TKF92Params {
  const m = new DenseRateMatrix(createDummyAlphabetMapping(dna));
  const ex = [[0, 1, 0.3, 0.4], [1, 0, 0.5, 0.2], [0.3, 0.5, 0, 0.9], [0.4, 0.2, 0.9, 0]];
  for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) m.setRate(i, j, ex[i][j] * 0.25);
  m.setNegativeDiagonal();
  return { sub: m, indel: { lambda: 0.03, mu: 0.032, r: 0.4 } };
}
function contracted(): History {
  return parseTreeAndMSA('((A:0.4,B:0.7)P:0.5,(C:0.3,D:0.6)Q:0.35)R;', new Map([
    ['A', 'ACGTA'], ['B', 'AC-TC'], ['C', 'AGGTA'], ['D', 'ACT-A'],
    ['P', 'ACGTA'], ['Q', 'ACGTA'], ['R', 'ACGTA'],
  ]), dna).history;
}
function leafHx(x: Node, seq: string): History {
  const parsed = parseTreeAndMSA(`(X:0.5,__d:0.5)__r;`, new Map([['X', seq], ['__d', seq], ['__r', seq]]), dna);
  const oX = parsed.history.nodeName.nameToNode.get('X')!;
  return { tree: new Set(), branchLength: new Map(), seqLen: new Map([[x, seq.length]]),
    pairwise: new PairwiseAlignmentMap(), seqs: new Map([[x, parsed.history.seqs.get(oX)!]]),
    nodeName: { nameToNode: new Map([['X', x]]), nodeToName: new Map([[x, 'X']]) } };
}
function splitHm(c: History, l: Node, n: Node, u: number) {
  const ell = c.branchLength.get(makeBranchKey(l, n))!;
  const aLN = GetPair(BuildMSA(c), l, n);
  const Ll = c.seqLen.get(l) ?? 0;
  const aLM = new PairwiseAlignment(Array.from({ length: Ll }, (_, p) => [p, p] as [number, number]), Ll, Ll);
  const m = Math.max(...GetTreeNodes(c.tree)) + 1;
  return { hm: SplitBranch(l, m, n, c, u * ell, (1 - u) * ell, Ll, aLM, aLN, `m${m}`), m };
}
function enumPW(Lm: number, Lx: number): PairwiseAlignment[] {
  const out: PairwiseAlignment[] = [];
  const rec = (im: number, ix: number, ms: [number, number][]) => {
    if (im === Lm && ix === Lx) { out.push(new PairwiseAlignment([...ms], Lm, Lx)); return; }
    if (im < Lm && ix < Lx) rec(im + 1, ix + 1, [...ms, [im, ix]]);
    if (im < Lm) rec(im + 1, ix, ms);
    if (ix < Lx) rec(im, ix + 1, ms);
  };
  rec(0, 0, []); return out;
}

test('DIAG fixed-midpoint: logLHPrime(φ) − logP_pendant(φ) is FLAT across pendant alignments', async () => {
  const p = params(); const c = contracted();
  const lt = makeTKFLogLikelihood(p);
  const l_mx = 0.45;
  const cases: Array<[string, string, number]> = [['P', 'R', 0.5], ['A', 'P', 0.35], ['B', 'P', 0.5], ['C', 'Q', 0.6], ['D', 'Q', 0.4]];
  let worstSpread = 0, worstG = 0;
  for (const [ls, ns, u] of cases) {
    const l = c.nodeName.nameToNode.get(ls)!, n = c.nodeName.nameToNode.get(ns)!;
    const x = Math.max(...GetTreeNodes(c.tree)) + 2;
    const hx = leafHx(x, 'AGT');
    const { hm, m } = splitHm(c, l, n, u);       // FIXED midpoint (all-match to l)
    const Lm = hm.seqLen.get(m)!, Lx = hx.seqLen.get(x)!;
    const seqm = logHistoryRootPSWM(hm, m, p.sub);
    const seqx = logHistoryRootPSWM(hx, x, p.sub);
    const pendantHMM = new TKF92JointPairHMM(p, l_mx);
    const diffs: number[] = []; const pends: number[] = [];
    for (const phi of enumPW(Lm, Lx)) {
      const lhp = await lt(AddBranch(m, x, hm, hx, l_mx, phi));
      if (!Number.isFinite(lhp)) continue;
      const pend = logPairAlignProb(pendantHMM, phi, seqm, seqx);   // pendant HMM path prob
      if (!Number.isFinite(pend)) continue;
      diffs.push(lhp - pend); pends.push(pend);
    }
    const spread = Math.max(...diffs) - Math.min(...diffs);
    worstSpread = Math.max(worstSpread, spread);
    // Direct check: does SmideForwardMatrix.getLogForward == logSumExp_φ logPairAlignProb?
    const nStates = pendantHMM.getLogTransitionMatrix().length;
    const gLFfwd = new SmideForwardMatrix(pendantHMM, seqm, seqx, FullEnvelope(seqm.length, seqx.length, nStates)).getLogForward();
    const gLFsum = logSumExp(pends);
    // eslint-disable-next-line no-console
    console.log(`  getLogForward(SmideForward)=${gLFfwd.toFixed(6)}  logSumExp_φ logPairAlignProb=${gLFsum.toFixed(6)}  Δ=${(gLFfwd - gLFsum).toExponential(3)}`);
    // C1 = the flat value = logLHPrime − logP_pendant.  G_true = (m-inv + non-pendant-indel) − C1.
    const C1 = diffs[0];
    const [{ mInvisibleSub, logIndelRest }] = await marginalReattachWeightsForEdge(c, hx, l, n, x, [{ u, l_mx }], p);
    const Gtrue = (mInvisibleSub + logIndelRest) - C1;
    const Ghyp = tkf92RootLengthLogProb(Lm, p.indel);
    // eslint-disable-next-line no-console
    console.log(`(${ls},${ns})@${u}: spread=${spread.toExponential(2)}  Lm=${Lm}  G_true=${Gtrue.toFixed(6)}  rootLenProb(Lm)=${Ghyp.toFixed(6)}  Δ=${(Gtrue - Ghyp).toExponential(2)}`);
    worstG = Math.max(worstG, Math.abs(Gtrue - Ghyp));
  }
  // eslint-disable-next-line no-console
  console.log(`WORST flatness spread = ${worstSpread.toExponential(3)};  WORST |G_true − rootLenProb(Lm)| = ${worstG.toExponential(3)}`);
  expect(worstSpread).toBeLessThan(1e-9);
  expect(worstG).toBeLessThan(1e-9);   // G = m's length prior alone (equilibrium divided out by odds)
});
