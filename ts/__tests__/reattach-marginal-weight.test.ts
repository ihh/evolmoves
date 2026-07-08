/**
 * M3 marginal-vs-marginal ORACLE for the deferred-pendant reattachment weight.
 *
 * Reference (nothing shared with the weight's peel machinery): the TRUE pendant marginal
 *
 *     M(l,n) = logSumExp_{DISTINCT alignments φ_mx} logTarget( H'(l,n, φ_mx) )
 *
 * — the whole-history log-density of grafting the pruned leaf x onto edge (l,n) at split u, summed
 * over every DISTINCT pendant alignment (deduped by match-set; NOT state paths — summing per-path
 * would double-count the indel orderings logTarget already ₂F₁-sums).
 *
 * With the correct (deduped) enumeration, M equals the deferred weight EXACTLY:
 *   M == deferredWeight == getLogForward + m-inv-sub + non-pendant-indel − tkf92RootLengthLogProb(Lm)
 * (the `G` = m's length prior is the joint pendant HMM's m-generation; there is NO further offset —
 * the earlier "near-constant offset" was purely an alignment double-counting bug in this enumeration).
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

/** Enumerate DISTINCT alignments (match-SETS) between lengths Lm and Lx — deduped, NOT state paths.
 *  A gap region with both deletes and inserts has several interleavings (paths) but is ONE alignment;
 *  logTarget already sums those orderings (₂F₁), so summing per-path would double-count. */
function enumeratePairwise(Lm: number, Lx: number): PairwiseAlignment[] {
  const seen = new Map<string, PairwiseAlignment>();
  const rec = (im: number, ix: number, matches: [number, number][]) => {
    if (im === Lm && ix === Lx) {
      const key = matches.map(m => `${m[0]},${m[1]}`).join(';');
      if (!seen.has(key)) seen.set(key, new PairwiseAlignment([...matches], Lm, Lx));
      return;
    }
    if (im < Lm && ix < Lx) rec(im + 1, ix + 1, [...matches, [im, ix]]); // match
    if (im < Lm) rec(im + 1, ix, matches);                                // delete (m only)
    if (ix < Lx) rec(im, ix + 1, matches);                                // insert (x only)
  };
  rec(0, 0, []);
  return [...seen.values()];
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

describe('M3 — deferred-pendant weight == brute-force marginal over distinct alignments', () => {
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

  async function offsetOf(ls: string, ns: string, u: number): Promise<{ err: number; mInv: number; nphi: number }> {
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
    expect(Number.isFinite(M) && Number.isFinite(w.deferredWeight)).toBe(true);
    return { err: Math.abs(M - w.deferredWeight), mInv: w.mInvisibleSub, nphi: perPhi.length };
  }

  test('deferredWeight == brute-force marginal over DISTINCT alignments (machine precision)', async () => {
    let worstErr = 0, anyMInvisible = false;
    for (const { ls, ns, u } of cases) {
      const { err, mInv, nphi } = await offsetOf(ls, ns, u);
      worstErr = Math.max(worstErr, err);
      if (mInv !== 0) anyMInvisible = true;
      // eslint-disable-next-line no-console
      console.log(`(${ls},${ns})@${u}: |M − deferredWeight|=${err.toExponential(2)}  mInvSub=${mInv.toFixed(4)}  nφ=${nphi}`);
    }
    // eslint-disable-next-line no-console
    console.log(`worst |M − deferredWeight| = ${worstErr.toExponential(3)}`);
    expect(worstErr).toBeLessThan(1e-9);
    expect(anyMInvisible).toBe(true);   // the B/D grafts must actually exercise the m-invisible term
  });
});
