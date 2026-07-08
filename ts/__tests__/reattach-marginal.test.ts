/**
 * P2 parity: the midpoint PSWM from ONE peel of the contracted tree equals a per-candidate
 * re-peel of the actually-split history — `logHistoryRootPSWM(splitHistory, m)` — bit-for-bit
 * (~1e-9), for the all-match midpoint stub, across several split fractions u and edges.
 *
 * The split is built exactly as buildCarriedHPrime does (all-match stub to l), minus the
 * pendant: SplitBranch(l, m, n, history, u·ℓ, (1−u)·ℓ, seqLen_l, allMatch(l), a_ln).
 */
import { parseTreeAndMSA, History, BuildMSA, SplitBranch } from '../history';
import { GetPair } from '../msa';
import { PairwiseAlignment } from '../pairalign';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { DenseRateMatrix } from '../submat';
import { logHistoryRootPSWM } from '../felsenstein';
import { makeBranchKey, GetTreeNodes, Node } from '../tree';
import { midpointColumnPSWM } from '../reattach-marginal';

const dna: Alphabet = ['A', 'C', 'G', 'T'];
function gtr(): DenseRateMatrix {
  const m = new DenseRateMatrix(createDummyAlphabetMapping(dna));
  // A mildly non-uniform reversible-by-construction (symmetric exchange × uniform π) matrix.
  const ex = [[0, 1, 0.3, 0.4], [1, 0, 0.5, 0.2], [0.3, 0.5, 0, 0.9], [0.4, 0.2, 0.9, 0]];
  for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) m.setRate(i, j, ex[i][j] * 0.25);
  m.setNegativeDiagonal();
  return m;
}

/** Build the all-match split of edge (l,n) at fraction u from l, inserting a fresh node m. */
function allMatchSplit(history: History, l: Node, n: Node, u: number): { split: History; m: Node } {
  const ell = history.branchLength.get(makeBranchKey(l, n))!;
  const msa = BuildMSA(history);
  const aLN = GetPair(msa, l, n);                       // m → n inherits l → n (m all-match to l)
  const seqLenL = history.seqLen.get(l) ?? 0;
  const idPairs: [number, number][] = [];
  for (let p = 0; p < seqLenL; p++) idPairs.push([p, p]);
  const aLM = new PairwiseAlignment(idPairs, seqLenL, seqLenL);   // l → m all-match
  const m = Math.max(...GetTreeNodes(history.tree)) + 1;          // fresh node id
  const split = SplitBranch(l, m, n, history, u * ell, (1 - u) * ell, seqLenL, aLM, aLN, `m${m}`);
  return { split, m };
}

/** A fully-present (ungapped) fixture — every node in every column — so m is present everywhere. */
function ungappedHistory(): History {
  return parseTreeAndMSA('((A:0.4,B:0.7)P:0.5,(C:0.3,D:0.6)Q:0.35)R;', new Map([
    ['A', 'ACGTA'], ['B', 'ACGTC'], ['C', 'AGGTA'], ['D', 'ACTTA'],
    ['P', 'ACGTA'], ['Q', 'ACGTA'], ['R', 'ACGTA'],
  ]), dna).history;
}

describe('P2 — midpoint PSWM from one peel matches the per-candidate re-peel', () => {
  const rate = gtr();
  const h = ungappedHistory();
  const id = (nm: string): Node => h.nodeName.nameToNode.get(nm)!;

  // Edges to test (both orientations of the endpoint pair + internal/leaf endpoints).
  const edges: Array<[string, string]> = [['P', 'R'], ['A', 'P'], ['Q', 'R'], ['C', 'Q']];
  const us = [0.5, 0.2, 0.8, 0.35];

  for (const [ls, ns] of edges) for (const u of us) {
    test(`edge (${ls},${ns}) at u=${u}: peel PSWM == logHistoryRootPSWM(split,m)`, () => {
      const l = id(ls), n = id(ns);
      const { split, m } = allMatchSplit(h, l, n, u);
      const ref = logHistoryRootPSWM(split, m, rate);          // ground truth (re-peel)
      const got = midpointColumnPSWM(h, l, n, u, rate);        // one peel + propagation

      expect(got.length).toBe(ref.length);
      let maxAbs = 0;
      for (let c = 0; c < ref.length; c++) {
        expect(got[c].length).toBe(ref[c].length);
        for (let s = 0; s < ref[c].length; s++) {
          const a = got[c][s], b = ref[c][s];
          if (a === -Infinity && b === -Infinity) continue;
          maxAbs = Math.max(maxAbs, Math.abs(a - b));
        }
      }
      expect(maxAbs).toBeLessThan(1e-9);
    });
  }
});
