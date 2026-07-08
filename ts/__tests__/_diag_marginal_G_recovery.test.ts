/**
 * DIAG (M3b, the RB grounding): with the MIDPOINT held FIXED (one split history h_m), is the pendant
 * pair-HMM path probability proportional to the full target across ALL pendant alignments φ_mx?  I.e.
 *
 *     logLHPrime(φ) − logP_pendant(φ)  =  const   (independent of φ)
 *
 * If flat, the pendant Forward is the EXACT conditional π(φ_mx | h_m, rest of tree) given a fixed
 * midpoint — so the pendant may be Rao-Blackwellised (scored by its marginal getLogForward, sampled
 * only for the winner) inside reattachMTM's sampled-midpoint structure.  This is the per-φ claim, which
 * is STRONGER than the sums-match (M = getLogForward + const) the M3a oracle showed.
 *
 * Contrast: _diag_pendant_phi_independence varied the SEED (resampling BOTH midpoint and pendant) and
 * saw a 5.3-nat spread — that conflated the midpoint.  Here the midpoint is fixed; only φ_mx varies.
 */
import { parseTreeAndMSA, History, BuildMSA, SplitBranch, AddBranch } from '../history';
import { GetPair } from '../msa';
import { makeTKFLogLikelihood } from '../mcmc';
import { PairwiseAlignment, PairwiseAlignmentMap } from '../pairalign';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { DenseRateMatrix } from '../submat';
import { makeBranchKey, GetTreeNodes, Node } from '../tree';
import { TKF92Params, TKF92JointPairHMM } from '../tkf';
import { logHistoryRootPSWM } from '../felsenstein';
import { logPairAlignProb } from '../hmm';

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
  let worstSpread = 0;
  for (const [ls, ns, u] of cases) {
    const l = c.nodeName.nameToNode.get(ls)!, n = c.nodeName.nameToNode.get(ns)!;
    const x = Math.max(...GetTreeNodes(c.tree)) + 2;
    const hx = leafHx(x, 'AGT');
    const { hm, m } = splitHm(c, l, n, u);       // FIXED midpoint (all-match to l)
    const Lm = hm.seqLen.get(m)!, Lx = hx.seqLen.get(x)!;
    const seqm = logHistoryRootPSWM(hm, m, p.sub);
    const seqx = logHistoryRootPSWM(hx, x, p.sub);
    const pendantHMM = new TKF92JointPairHMM(p, l_mx);
    const diffs: number[] = [];
    for (const phi of enumPW(Lm, Lx)) {
      const lhp = await lt(AddBranch(m, x, hm, hx, l_mx, phi));
      if (!Number.isFinite(lhp)) continue;
      const pend = logPairAlignProb(pendantHMM, phi, seqm, seqx);   // pendant HMM path prob
      if (!Number.isFinite(pend)) continue;
      diffs.push(lhp - pend);
    }
    const spread = Math.max(...diffs) - Math.min(...diffs);
    worstSpread = Math.max(worstSpread, spread);
    // eslint-disable-next-line no-console
    console.log(`(${ls},${ns})@${u}: nφ=${diffs.length}  spread of [logLHPrime − logP_pendant] = ${spread.toExponential(3)}`);
  }
  // eslint-disable-next-line no-console
  console.log(`WORST spread = ${worstSpread.toExponential(3)}  (flat ⇒ pendant Forward is the exact φ-conditional given a fixed midpoint)`);
  expect(worstSpread).toBeLessThan(1e-9);
});
