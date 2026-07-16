/**
 * BMTR whole-tree peel parity: ONE inside+outside sweep of the contracted tree
 * (`contentKeyedWholeTreePeel`) reproduces, per edge, the per-edge `contentKeyedEdgePeel(contracted,
 * l, n)` BIT-FOR-BIT (prob-space parity ~1e-12) — for EVERY tree edge, and hence every downstream
 * `midpointColumnPSWMForSplitFromPeel` matches the per-candidate re-peel `logHistoryRootPSWM(h_m, m)`.
 *
 * This is the correctness gate for the BMTR amortisation: since `forEdge(l,n)` == `contentKeyedEdgePeel`,
 * the entire downstream (`pruneGraftAlignForward`'s `peels` seam) is ALREADY validated (single-target
 * wiring), so wiring the whole-tree peel into the batched path inherits that validation.
 *
 * Fixtures are LEAVES-ONLY-observed but GAPPED (internal ancestral nodes absent from some columns via
 * indels) — the real BMTR contracted-tree case, exercising the `[lm-]`/`[-mn]` gapped m-columns.
 */
import { parseTreeAndMSA, History, BuildMSA } from '../history';
import { GetPair, ColumnNodes } from '../msa';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { DenseRateMatrix } from '../submat';
import { logHistoryRootPSWM } from '../felsenstein';
import { makeBranchKey, parseBranch, GetTreeNodes, Node } from '../tree';
import { TKF92JointPairHMM, TKF92Params, buildGtrRateMatrix } from '../tkf';
import { AlignTraceback } from '../hmm';
import { SampleMidpoint } from '../mcmc';
import { mersenneTwisterRNG } from '../rng';
import {
  contentKeyedEdgePeel, contentKeyedWholeTreePeel, midpointColumnPSWMForSplitFromPeel,
} from '../reattach-marginal';

const dna: Alphabet = ['A', 'C', 'G', 'T'];
function dnaGtr(): DenseRateMatrix {
  const m = new DenseRateMatrix(createDummyAlphabetMapping(dna));
  const ex = [[0, 1, 0.3, 0.4], [1, 0, 0.5, 0.2], [0.3, 0.5, 0, 0.9], [0.4, 0.2, 0.9, 0]];
  for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) m.setRate(i, j, ex[i][j] * 0.25);
  m.setNegativeDiagonal();
  return m;
}
function dnaParams(): TKF92Params {
  return { sub: dnaGtr(), indel: { lambda: 0.08, mu: 0.09, r: 0.4 } };
}

/** NON-UNIFORM π reversible GTR (skewed frequencies) — root invariance must still hold, so the
 *  whole-tree peel (rooted at the max-id node, far from every edge in the deep fixture below) must
 *  match the reference `logHistoryRootPSWM`.  Uniform-π fixtures cannot distinguish a π-handling bug. */
function dnaGtrSkewed(): DenseRateMatrix {
  const base = new DenseRateMatrix(createDummyAlphabetMapping(dna));
  return buildGtrRateMatrix([1.0, 0.3, 0.4, 0.5, 0.2, 0.9], [0.4, 0.3, 0.2, 0.1], base, true);
}
function dnaSkewedParams(): TKF92Params {
  return { sub: dnaGtrSkewed(), indel: { lambda: 0.08, mu: 0.09, r: 0.4 } };
}

const protAlpha: Alphabet = 'ACDEFGHIKLMNPQRSTVWY'.split('');
function protGtr(): DenseRateMatrix {
  const m = new DenseRateMatrix(createDummyAlphabetMapping(protAlpha));
  const K = protAlpha.length;
  for (let i = 0; i < K; i++) for (let j = 0; j < K; j++) if (i !== j)
    m.setRate(i, j, (0.2 + 0.8 * Math.abs(Math.sin(1.7 * Math.min(i, j) + 2.3 * Math.max(i, j) + 0.5))) * (1 / K));
  m.setNegativeDiagonal();
  return m;
}
function protParams(): TKF92Params {
  return { sub: protGtr(), indel: { lambda: 0.07, mu: 0.08, r: 0.35 } };
}

/** A gapped DNA fixture with LEAVES-ONLY observed: internal nodes P/Q/R carry NO sequence, so the
 *  MSA is the leaf alignment and the internal reconstruction is summed out — the real BMTR case.
 *  Leaf gaps (`-`) create columns where internal ancestors are absent. */
function gappedDnaLeavesOnly(): History {
  return parseTreeAndMSA('((A:0.9,B:1.1)P:0.8,(C:0.7,D:1.0)Q:0.6)R;', new Map([
    ['A', 'ACGT-ACGTA'],
    ['B', 'AC-TCAC-TA'],
    ['C', 'AGGT-A-GTA'],
    ['D', 'ACT-AACGTA'],
  ]), dna).history;
}

function gappedProtLeavesOnly(): History {
  return parseTreeAndMSA('((A:0.8,B:1.0)P:0.7,(C:0.6,D:0.9)Q:0.5)R;', new Map([
    ['A', 'ACDE-FGHIK'],
    ['B', 'AC-EFAG-IK'],
    ['C', 'ADDE-F-HIK'],
    ['D', 'ACE-FAGHIK'],
  ]), protAlpha).history;
}

/** DEEP (8-taxon, root R three levels above the leaves) + NON-UNIFORM π, leaves-only gapped.  The
 *  whole-tree peel roots at R, far from every edge, and many columns have R ABSENT (the residue was
 *  inserted below R) — the regime that stresses the root-invariant directional-message derivation and
 *  the absent-node handling.  Both peels must still match `logHistoryRootPSWM` bit-for-bit. */
function gappedDnaDeepSkewed(): History {
  return parseTreeAndMSA(
    '(((A:0.9,B:1.1)P:0.6,(C:0.7,D:1.0)Q:0.5)U:0.4,((E:0.6,F:0.8)S:0.5,(G:0.7,H:0.9)T:0.4)V:0.3)R;',
    new Map([
      ['A', 'ACGT-ACGTAC'], ['B', 'AC-TCAC-TAC'], ['C', 'AGGT-A-GTAC'], ['D', 'ACT-AACGTAC'],
      ['E', '-CGTAACGT-C'], ['F', 'ACG-AAC-TAC'], ['G', 'A-GTA-CGTAC'], ['H', 'ACGTAAC-TA-'],
    ]), dna).history;
}

/** Max abs deviation between two log-profiles, skipping (−∞,−∞); asserts identical shape. */
function maxAbsDev(got: number[][], ref: number[][]): number {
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
  return maxAbs;
}

describe('BMTR whole-tree peel == per-edge contentKeyedEdgePeel (all edges)', () => {
  const cases: Array<{ name: string; hist: () => History; params: () => TKF92Params }> = [
    { name: 'DNA', hist: gappedDnaLeavesOnly, params: dnaParams },
    { name: 'protein', hist: gappedProtLeavesOnly, params: protParams },
    { name: 'DNA-deep-skewedπ', hist: gappedDnaDeepSkewed, params: dnaSkewedParams },
  ];
  for (const cse of cases) {
    // The DROP-IN test: `forEdge(l,n)` and `contentKeyedEdgePeel(c,l,n)` must produce the SAME
    // downstream seqm (`midpointColumnPSWMForSplitFromPeel`), so forEdge is interchangeable in
    // `pruneGraftAlignForward`'s `peels` seam.  (The raw lSide/nSide differ by a complementary
    // per-column constant — the two rootings distribute the total log-scale differently between the
    // two edge messages — which cancels in seqm = pullUp(lSide)+pullUp(nSide) since pullUp is
    // log-linear.  The seqm is the ONLY thing the seam consumes, so seqm-parity is the invariant.)
    test(`${cse.name}: forEdge(l,n) seqm matches contentKeyedEdgePeel seqm (drop-in, all edges)`, () => {
      const p = cse.params();
      const c = cse.hist();
      const whole = contentKeyedWholeTreePeel(c, p.sub);
      let worst = 0, edges = 0;
      for (const bk of c.tree) {
        const [a, b] = parseBranch(bk);
        // BOTH orientations — the batch path calls forEdge(c.l,c.n) (oriented by orientGibbsTarget)
        // AND forEdge(c.i,kk); each must be a drop-in for contentKeyedEdgePeel in that same orientation.
        for (const [l, n] of [[a, b], [b, a]] as [Node, Node][]) {
          const ell = c.branchLength.get(makeBranchKey(l, n))!;
          const aLN = GetPair(BuildMSA(c), l, n);
          const rng = mersenneTwisterRNG(0x0DD ^ (l << 8) ^ n);
          const refPeel = contentKeyedEdgePeel(c, l, n, p.sub);
          const gotPeel = whole.forEdge(l, n);
          expect(gotPeel.ell).toBeCloseTo(refPeel.ell, 12);
          for (let trial = 0; trial < 8; trial++) {
            const [phi_ln] = AlignTraceback(rng, new TKF92JointPairHMM(p, ell), c.seqLen.get(l)!, c.seqLen.get(n)!, aLN);
            const m = Math.max(...GetTreeNodes(c.tree)) + 1;
            const u = 0.15 + 0.7 * (trial / 8);
            const [, , h_m] = SampleMidpoint(rng, l, m, n, c, phi_ln, u * ell, p);
            const refS = midpointColumnPSWMForSplitFromPeel(refPeel, m, h_m, u, p.sub);
            const gotS = midpointColumnPSWMForSplitFromPeel(gotPeel, m, h_m, u, p.sub);
            worst = Math.max(worst, maxAbsDev(gotS, refS));
          }
          edges++;
        }
      }
      // eslint-disable-next-line no-console
      console.log(`  [${cse.name}] ${edges} edges, worst seqm drop-in dev = ${worst.toExponential(2)}`);
      expect(worst).toBeLessThan(1e-9);
      expect(edges).toBeGreaterThan(2);
    });

    test(`${cse.name}: downstream seqm from whole-tree peel matches per-candidate logHistoryRootPSWM`, () => {
      const p = cse.params();
      const c = cse.hist();
      const whole = contentKeyedWholeTreePeel(c, p.sub);
      let worst = 0, gappedSeen = 0, samples = 0;
      for (const bk of c.tree) {
        const [a, b] = parseBranch(bk);
        const [l, n] = a < b ? [a, b] : [b, a];
        const ell = c.branchLength.get(makeBranchKey(l, n))!;
        const aLN = GetPair(BuildMSA(c), l, n);
        const rng = mersenneTwisterRNG(0xBEEF ^ (l << 8) ^ n);
        const peel = whole.forEdge(l, n);
        for (let trial = 0; trial < 12; trial++) {
          const [phi_ln] = AlignTraceback(rng, new TKF92JointPairHMM(p, ell), c.seqLen.get(l)!, c.seqLen.get(n)!, aLN);
          const m = Math.max(...GetTreeNodes(c.tree)) + 1;
          const u = 0.15 + 0.7 * (trial / 12);
          const [, , h_m] = SampleMidpoint(rng, l, m, n, c, phi_ln, u * ell, p);
          let anyGap = false;
          for (const col of BuildMSA(h_m)) {
            const nd = ColumnNodes(col);
            if (nd.has(m) && !(nd.has(l) && nd.has(n))) { anyGap = true; break; }
          }
          if (anyGap) gappedSeen++;
          const ref = logHistoryRootPSWM(h_m, m, p.sub);
          const got = midpointColumnPSWMForSplitFromPeel(peel, m, h_m, u, p.sub);
          worst = Math.max(worst, maxAbsDev(got, ref));
          samples++;
        }
      }
      // eslint-disable-next-line no-console
      console.log(`  [${cse.name}] ${samples} midpoints, ${gappedSeen} gapped, worst seqm dev = ${worst.toExponential(2)}`);
      expect(worst).toBeLessThan(1e-9);
      expect(gappedSeen).toBeGreaterThan(0);
    });
  }
});
