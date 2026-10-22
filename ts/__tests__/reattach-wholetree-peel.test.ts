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
import { parseTreeAndMSA, History, BuildMSA, MergeBranches } from '../history';
import { GetPair, ColumnNodes } from '../msa';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { DenseRateMatrix } from '../submat';
import { logHistoryRootPSWM } from '../felsenstein';
import { makeBranchKey, parseBranch, GetTreeNodes, Node, BranchKey } from '../tree';
import { TKF92JointPairHMM, TKF92Params } from '../tkf';
import { AlignTraceback } from '../hmm';
import { SampleMidpoint, __ALIGN_PSWM_DBG } from '../mcmc';
import { runMCMC } from '../mcmc-runner';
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

/**
 * #115 root-invariance guard: `contentKeyedWholeTreePeel.forEdge` must match the exact
 * `logHistoryRootPSWM` even on a contracted tree whose MAX-id node is an observed LEAF.
 *
 * The parse fixtures above always number the (internal) root highest, so Test 2 never reached this
 * geometry (4-leaf balanced binary, max internal degree 3 — a degree-3 cap too, so no high-degree hub).
 * The bug only arises in a BMTR CONTRACTED tree where a prune leaves a leaf as the highest surviving id:
 * `contentKeyedWholeTreePeel` then rooted the outside sweep at that leaf and seeded `aOut[root]=all-ones`,
 * DROPPING the leaf's observation from every non-incident edge ⇒ `forEdge` seqm diverged ~1.5 nats from
 * the exact peel.  The fix roots at the max-id DEGREE≥2 (internal, unobserved) node.
 *
 * This guard runs the exact BMTR chain the canary came from (protein, degree-6 hub, gapped) and asserts
 * the BMTR forward's m-profile (`seqm`, from the fixed `contentKeyedWholeTreePeel`) equals the exact
 * `logHistoryRootPSWM` for EVERY midpoint the chain visits — AND that it actually reaches the bug geometry
 * (a contracted tree whose max-id node is an observed leaf).  Pre-fix this failed with worst ≈ 1.5e+0.
 */
describe('#115: forEdge seqm == exact logHistoryRootPSWM even when max-id is an observed leaf', () => {
  test('protein BMTR chain (degree-6 hub, gapped) — leaf-max-id contracted trees stay exact', async () => {
    const p: TKF92Params = { sub: protGtr(), indel: { lambda: 0.05, mu: 0.06, r: 0.4 } };
    const h0 = parseTreeAndMSA(
      '((A:1.0,B:1.1,C:0.9,D:1.2,(E:0.8,F:1.0)Q:0.7)H:0.9,(G:0.8,I:1.0)K:0.9)R;',
      new Map([
        ['A', 'ACDEFG'], ['B', 'AC-EFG'], ['C', 'A-DEFG'], ['D', 'ACDE-G'],
        ['E', 'ACDEF-'], ['F', 'A-DEFG'], ['G', '--DEF-'], ['I', '---EFG'],
      ]), protAlpha).history;
    const nbrs = (v: Node, tree: Set<BranchKey>): Node[] => {
      const o: Node[] = [];
      for (const bk of tree) { const [a, b] = parseBranch(bk); if (a === v) o.push(b); else if (b === v) o.push(a); }
      return o;
    };
    let worst = 0, samples = 0, leafMaxIdSeen = 0;
    __ALIGN_PSWM_DBG.on = true;
    __ALIGN_PSWM_DBG.onSeqm = (hm: History, m: Node, seqm: number[][]) => {
      const ref = logHistoryRootPSWM(hm, m, p.sub);
      worst = Math.max(worst, maxAbsDev(seqm, ref));
      samples++;
      // Did this midpoint's contracted tree have a LEAF as its max-id node (the bug geometry)?
      const mN = nbrs(m, hm.tree);
      if (mN.length === 2) {
        const [l, n] = mN;
        const contracted = MergeBranches(l, m, n, hm)[0];
        let cMax = -1; for (const v of GetTreeNodes(contracted.tree)) if (v > cMax) cMax = v;
        if (contracted.seqs.has(cMax)) leafMaxIdSeen++;
      }
    };
    try {
      await runMCMC(h0, {
        seed: 31337, numIterations: 200,
        moveWeights: { batchReattach: 2, alignBranch: 1, alignNode: 1, pruneGraft: 1 },
        params: p, priorTerms: [], bandWidth: Infinity, subtreeExpansionProb: 0.5,
        thinning: 1, burnIn: 0, logScaleBound: 0.1, skipSampledHistoriesStorage: true, strictMoves: true,
        bmtrCandidates: 1000, bmtrExternal: 'carried', reattachAttachBeta: 0.1,
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
      } as any);
    } finally {
      __ALIGN_PSWM_DBG.on = false;
      __ALIGN_PSWM_DBG.onSeqm = undefined;
    }
    // eslint-disable-next-line no-console
    console.log(`  [#115] ${samples} BMTR midpoints, ${leafMaxIdSeen} leaf-max-id contracted trees, worst seqm dev = ${worst.toExponential(2)}`);
    expect(samples).toBeGreaterThan(0);
    expect(leafMaxIdSeen).toBeGreaterThan(0);   // the chain MUST reach the bug geometry, else the guard is vacuous
    expect(worst).toBeLessThan(1e-9);           // pre-fix: ≈ 1.5e+0
  });
});
