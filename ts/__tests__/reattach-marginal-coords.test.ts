/**
 * M4 — the external coordinate-proposal seam.  `marginalReattachWeightsForEdge` evaluates an
 * EXTERNALLY-supplied list of (u, l_mx) tries on one edge from ONE reused peel; it must return
 * bit-identical `logW`s to calling `marginalReattachWeight` per try (which re-peels each time).
 * That pins that the peel-reuse changes nothing but cost, and that the coordinate list is a plain
 * input the kernel does not bake in.
 */
import { parseTreeAndMSA, History } from '../history';
import { PairwiseAlignment, PairwiseAlignmentMap } from '../pairalign';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { DenseRateMatrix } from '../submat';
import { GetTreeNodes, Node } from '../tree';
import { TKF92Params } from '../tkf';
import { marginalReattachWeight, marginalReattachWeightsForEdge, peelEdge, midpointPSWMFromPeel, midpointColumnPSWM, CoordinateTry } from '../reattach-marginal';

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

describe('M4 — external coordinate list via one reused peel', () => {
  const p = params();

  test('midpointPSWMFromPeel(peelEdge, u) == midpointColumnPSWM(u) for several u', () => {
    const c = contracted();
    const l = c.nodeName.nameToNode.get('P')!, n = c.nodeName.nameToNode.get('R')!;
    const peel = peelEdge(c, l, n, p.sub);
    for (const u of [0.5, 0.2, 0.8, 0.37]) {
      const a = midpointPSWMFromPeel(peel, u, p.sub);
      const b = midpointColumnPSWM(c, l, n, u, p.sub);
      expect(a.length).toBe(b.length);
      let maxAbs = 0;
      for (let col = 0; col < a.length; col++) for (let s = 0; s < a[col].length; s++)
        if (a[col][s] !== -Infinity || b[col][s] !== -Infinity) maxAbs = Math.max(maxAbs, Math.abs(a[col][s] - b[col][s]));
      expect(maxAbs).toBeLessThan(1e-12);
    }
  });

  test('marginalReattachWeightsForEdge(coords) == per-try marginalReattachWeight', async () => {
    const c = contracted();
    const l = c.nodeName.nameToNode.get('P')!, n = c.nodeName.nameToNode.get('R')!;
    const x = Math.max(...GetTreeNodes(c.tree)) + 2;
    const hx = leafHx(x, 'AGT');
    // An arbitrary externally-supplied coordinate list (varied u AND pendant length).
    const coords: CoordinateTry[] = [
      { u: 0.5, l_mx: 0.45 }, { u: 0.2, l_mx: 0.7 }, { u: 0.8, l_mx: 0.2 }, { u: 0.37, l_mx: 0.9 },
    ];
    const batched = await marginalReattachWeightsForEdge(c, hx, l, n, x, coords, p);
    expect(batched.length).toBe(coords.length);
    for (let i = 0; i < coords.length; i++) {
      const single = await marginalReattachWeight(c, hx, l, n, x, coords[i].u, coords[i].l_mx, p);
      expect(batched[i].logW).toBeCloseTo(single.logW, 12);
      expect(batched[i].getLogForward).toBeCloseTo(single.getLogForward, 12);
      expect(batched[i].logIndelRest).toBeCloseTo(single.logIndelRest, 12);
      expect(batched[i].mInvisibleSub).toBeCloseTo(single.mInvisibleSub, 12);
    }
  });
});
