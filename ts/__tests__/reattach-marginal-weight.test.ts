/**
 * M3 marginal-vs-marginal ORACLE for the deferred-pendant reattachment weight (a PROPOSAL weight).
 *
 * Reference (nothing shared with the weight's peel machinery): the TRUE marginal
 *
 *     M(l,n) = logSumExp_{φ_mx} logTarget( H'(l,n, φ_mx) )
 *
 * — the whole-history log-density of grafting the pruned leaf x onto edge (l,n) at split u, summed
 * over EVERY pendant alignment φ_mx (brute force: all pairwise alignments of m's Lm columns to x's
 * Lx residues, rebuilt with allMatchSplit → AddBranch, summed via makeTKFLogLikelihood).
 *
 * The weight tracks M up to a BASELINE OFFSET (getLogForward uses the TKF92 JOINT pendant HMM, which
 * includes an m-from-equilibrium term that cancels in AlignNodes' H-R but survives as a near-constant
 * baseline here — see marginalReattachWeight's doc).  Since a Liu–Liang–Wong MTM is invariant under
 * ANY per-candidate weight applied consistently fwd/rev ([[prunegraftalign-mtm-wz-db-exact]]), the
 * SELECTION-relevant property is that `M − W` is near-CONSTANT across candidates — NOT `M == W`.  This
 * oracle pins that (spread ≪ 1 nat over diverse grafts) and that the m-invisible substitution term
 * keeps candidates whose columns are m-absent in line (without it they blow out by several nats).
 */
import { parseTreeAndMSA, History, BuildMSA, SplitBranch, AddBranch } from '../history';
import { GetPair } from '../msa';
import { TKF92Params } from '../tkf';
import { makeTKFLogLikelihood } from '../mcmc';
import { PairwiseAlignment, PairwiseAlignmentMap } from '../pairalign';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { DenseRateMatrix } from '../submat';
import { makeBranchKey, GetTreeNodes, Node } from '../tree';
import { logSumExp } from '../mathutil';
import { marginalReattachWeight } from '../reattach-marginal';

const dna: Alphabet = ['A', 'C', 'G', 'T'];
function params(): TKF92Params {
  const m = new DenseRateMatrix(createDummyAlphabetMapping(dna));
  const ex = [[0, 1, 0.3, 0.4], [1, 0, 0.5, 0.2], [0.3, 0.5, 0, 0.9], [0.4, 0.2, 0.9, 0]];
  for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) m.setRate(i, j, ex[i][j] * 0.25);
  m.setNegativeDiagonal();
  return { sub: m, indel: { lambda: 0.03, mu: 0.032, r: 0.4 } };
}

/** The contracted tree (x already pruned): a 4-leaf history with a gap so some columns are
 *  present/absent at different internal nodes (exercises the m-invisible term). */
function contractedHistory(): History {
  return parseTreeAndMSA('((A:0.4,B:0.7)P:0.5,(C:0.3,D:0.6)Q:0.35)R;', new Map([
    ['A', 'ACGTA'], ['B', 'AC-TC'], ['C', 'AGGTA'], ['D', 'ACT-A'],
    ['P', 'ACGTA'], ['Q', 'ACGTA'], ['R', 'ACGTA'],
  ]), dna).history;
}

/** A single-leaf history for the pruned subtree x (residues `seq`) with a caller-chosen fresh
 *  node id (must not collide with the contracted tree or the inserted midpoint m). */
function leafHistory(name: string, seq: string, x: Node): { hx: History } {
  const parsed = parseTreeAndMSA(`(${name}:0.5,__d:0.5)__r;`, new Map([[name, seq], ['__d', seq], ['__r', seq]]), dna);
  const origX = parsed.history.nodeName.nameToNode.get(name)!;
  const hx: History = {
    tree: new Set(),
    branchLength: new Map(),
    seqLen: new Map([[x, seq.length]]),
    pairwise: new PairwiseAlignmentMap(),
    seqs: new Map([[x, parsed.history.seqs.get(origX)!]]),
    nodeName: { nameToNode: new Map([[name, x]]), nodeToName: new Map([[x, name]]) },
  };
  return { hx };
}

/** Enumerate every pairwise alignment (match/insert/delete DFS) between lengths Lm and Lx. */
function enumeratePairwise(Lm: number, Lx: number): PairwiseAlignment[] {
  const out: PairwiseAlignment[] = [];
  const rec = (im: number, ix: number, matches: [number, number][]) => {
    if (im === Lm && ix === Lx) { out.push(new PairwiseAlignment([...matches], Lm, Lx)); return; }
    if (im < Lm && ix < Lx) rec(im + 1, ix + 1, [...matches, [im, ix]]); // match
    if (im < Lm) rec(im + 1, ix, matches);                                // delete (m only)
    if (ix < Lx) rec(im, ix + 1, matches);                                // insert (x only)
  };
  rec(0, 0, []);
  return out;
}

function allMatchSplitH(contracted: History, l: Node, n: Node, u: number): { hm: History; m: Node } {
  const ell = contracted.branchLength.get(makeBranchKey(l, n))!;
  const msa = BuildMSA(contracted);
  const aLN = GetPair(msa, l, n);
  const seqLenL = contracted.seqLen.get(l) ?? 0;
  const idPairs: [number, number][] = [];
  for (let p = 0; p < seqLenL; p++) idPairs.push([p, p]);
  const aLM = new PairwiseAlignment(idPairs, seqLenL, seqLenL);
  const m = Math.max(...GetTreeNodes(contracted.tree)) + 1;
  const hm = SplitBranch(l, m, n, contracted, u * ell, (1 - u) * ell, seqLenL, aLM, aLN, `m${m}`);
  return { hm, m };
}

describe('M3 — deferred-pendant marginal weight tracks the brute-force marginal (near-constant offset)', () => {
  const p = params();
  const logTarget = makeTKFLogLikelihood(p);
  const l_mx = 0.45;

  // A diverse candidate set: internal & leaf endpoints, several split fractions, and — crucially —
  // grafts on edges rooted at B/D (whose gap columns make some H' columns m-ABSENT, exercising the
  // m-invisible substitution term).
  const cases: Array<{ ls: string; ns: string; u: number }> = [
    { ls: 'P', ns: 'R', u: 0.5 }, { ls: 'A', ns: 'P', u: 0.35 }, { ls: 'Q', ns: 'R', u: 0.6 },
    { ls: 'C', ns: 'Q', u: 0.5 }, { ls: 'P', ns: 'R', u: 0.2 }, { ls: 'B', ns: 'P', u: 0.5 },
    { ls: 'D', ns: 'Q', u: 0.4 },
  ];

  async function offsetOf(ls: string, ns: string, u: number): Promise<{ offset: number; mInv: number; nphi: number }> {
    const contracted = contractedHistory();
    const id = (nm: string): Node => contracted.nodeName.nameToNode.get(nm)!;
    const l = id(ls), n = id(ns);
    const x = Math.max(...GetTreeNodes(contracted.tree)) + 2;
    const { hx } = leafHistory('X', 'AGT', x);
    const { hm } = allMatchSplitH(contracted, l, n, u);
    const m = Math.max(...GetTreeNodes(hm.tree));
    const Lm = hm.seqLen.get(m) ?? 0, Lx = hx.seqLen.get(x) ?? 0;
    const perPhi: number[] = [];
    for (const phi of enumeratePairwise(Lm, Lx)) {
      const lt = await logTarget(AddBranch(m, x, hm, hx, l_mx, phi));
      if (Number.isFinite(lt)) perPhi.push(lt);
    }
    const M = logSumExp(perPhi);
    const w = await marginalReattachWeight(contracted, hx, l, n, x, u, l_mx, p);
    expect(Number.isFinite(M) && Number.isFinite(w.logW)).toBe(true);
    return { offset: M - w.logW, mInv: w.mInvisibleSub, nphi: perPhi.length };
  }

  test('M − W is near-constant across diverse grafts (selection-relevant invariant)', async () => {
    const offsets: number[] = [];
    let anyMInvisible = false;
    for (const { ls, ns, u } of cases) {
      const { offset, mInv, nphi } = await offsetOf(ls, ns, u);
      offsets.push(offset);
      if (mInv !== 0) anyMInvisible = true;
      // eslint-disable-next-line no-console
      console.log(`(${ls},${ns})@${u}: offset M−W=${offset.toFixed(4)}  mInvSub=${mInv.toFixed(4)}  nφ=${nphi}`);
    }
    const spread = Math.max(...offsets) - Math.min(...offsets);
    // eslint-disable-next-line no-console
    console.log(`offset spread = ${spread.toFixed(4)} over ${offsets.length} candidates`);
    // The offset varies only ~0.1 nat (weakly with Lm); a real per-candidate relative-weight error
    // of a few % — fine for a proposal.  Without the m-invisible term the B/D grafts would blow the
    // spread out by several nats, so this gate also guards that term.
    expect(spread).toBeLessThan(0.25);
    expect(anyMInvisible).toBe(true);   // the B/D grafts must actually exercise the m-invisible term
  });
});
