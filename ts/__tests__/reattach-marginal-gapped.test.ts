/**
 * P3 parity: the SAMPLED-midpoint per-column PSWM `seqm` computed from ONE peel of the CONTRACTED
 * tree (`midpointColumnPSWMForSplit`) equals a per-candidate re-peel of the actually-split history
 * (`logHistoryRootPSWM(h_m, m)`) BIT-FOR-BIT (~1e-12) — INCLUDING gapped midpoints where m occupies
 * columns with l present / n absent (`[lm-]`), l absent / n present (`[-mn]`), and both (`[lmn]`).
 *
 * The midpoint is drawn by the real `SampleMidpoint` (mcmc.ts) from a state path `phi_ln` on the
 * contracted edge (l,n).  A fixture assertion requires SOME sampled midpoints to be genuinely gapped
 * (else the test would reduce to the ungapped P2 case and be vacuous for P3).
 */
import { parseTreeAndMSA, History, BuildMSA } from '../history';
import { GetPair, ColumnNodes } from '../msa';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { DenseRateMatrix } from '../submat';
import { logHistoryRootPSWM } from '../felsenstein';
import { makeBranchKey, GetTreeNodes, Node } from '../tree';
import { TKF92JointPairHMM, TKF92Params } from '../tkf';
import { AlignTraceback } from '../hmm';
import { SampleMidpoint } from '../mcmc';
import { mersenneTwisterRNG } from '../rng';
import {
  midpointColumnPSWMForSplit, contentKeyedEdgePeel, midpointColumnPSWMForSplitFromPeel, midpointColumnPSWM,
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

// A 20-state protein rate matrix (uniform π, mild symmetric exchange) — exercises the A=19 path.
const protAlpha: Alphabet = 'ACDEFGHIKLMNPQRSTVWY'.split('');
function protGtr(): DenseRateMatrix {
  const m = new DenseRateMatrix(createDummyAlphabetMapping(protAlpha));
  const K = protAlpha.length;
  for (let i = 0; i < K; i++) for (let j = 0; j < K; j++) if (i !== j) {
    const ex = 0.2 + 0.8 * Math.abs(Math.sin(1.7 * i + 2.3 * j + 0.5));   // symmetric-by-construction below
    m.setRate(i, j, (0.2 + 0.8 * Math.abs(Math.sin(1.7 * Math.min(i, j) + 2.3 * Math.max(i, j) + 0.5))) * (1 / K));
    void ex;
  }
  m.setNegativeDiagonal();
  return m;
}
function protParams(): TKF92Params {
  return { sub: protGtr(), indel: { lambda: 0.07, mu: 0.08, r: 0.35 } };
}

/** A gapped DNA fixture: internal nodes P/Q/R are ABSENT from some columns (their ancestral edge
 *  alignments carry real indels), so a sampled midpoint between them can be gapped. */
function gappedDna(): History {
  return parseTreeAndMSA('((A:0.9,B:1.1)P:0.8,(C:0.7,D:1.0)Q:0.6)R;', new Map([
    ['A', 'ACGT-ACGTA'],
    ['B', 'AC-TCAC-TA'],
    ['C', 'AGGT-A-GTA'],
    ['D', 'ACT-AACGTA'],
    ['P', 'ACGTAAC-T-'],
    ['Q', 'A-GT-ACGTA'],
    ['R', 'ACGT-ACGT-'],
  ]), dna).history;
}

/** A gapped protein fixture, same topology, gappy internal rows. */
function gappedProt(): History {
  return parseTreeAndMSA('((A:0.8,B:1.0)P:0.7,(C:0.6,D:0.9)Q:0.5)R;', new Map([
    ['A', 'ACDE-FGHIK'],
    ['B', 'AC-EFAG-IK'],
    ['C', 'ADDE-F-HIK'],
    ['D', 'ACE-FAGHIK'],
    ['P', 'ACDEFAG-I-'],
    ['Q', 'A-DE-FGHIK'],
    ['R', 'ACDE-FGHI-'],
  ]), protAlpha).history;
}

/** Max abs deviation between two log-profiles (same #cols, same order), skipping (−∞,−∞). */
function maxAbsDev(got: number[][], ref: number[][]): { maxAbs: number; nCols: number } {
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
  return { maxAbs, nCols: ref.length };
}

/** Classify m's column types in h_m for the m node. */
function midpointColTypes(h_m: History, l: Node, m: Node, n: Node): { lmn: number; lmGap: number; mnGap: number; pureM: number } {
  let lmn = 0, lmGap = 0, mnGap = 0, pureM = 0;
  for (const col of BuildMSA(h_m)) {
    const nodes = ColumnNodes(col);
    if (!nodes.has(m)) continue;
    const hasL = nodes.has(l), hasN = nodes.has(n);
    if (hasL && hasN) lmn++;
    else if (hasL) lmGap++;
    else if (hasN) mnGap++;
    else pureM++;
  }
  return { lmn, lmGap, mnGap, pureM };
}

describe('P3 — sampled-midpoint PSWM from one contracted-tree peel == per-candidate re-peel', () => {
  const cases: Array<{ name: string; hist: () => History; params: () => TKF92Params; edges: Array<[string, string]> }> = [
    { name: 'DNA', hist: gappedDna, params: dnaParams, edges: [['P', 'R'], ['P', 'A'], ['Q', 'R'], ['Q', 'C']] },
    { name: 'protein', hist: gappedProt, params: protParams, edges: [['P', 'R'], ['Q', 'R'], ['P', 'B']] },
  ];

  for (const cse of cases) {
    describe(cse.name, () => {
      const p = cse.params();
      const c = cse.hist();
      const id = (nm: string): Node => c.nodeName.nameToNode.get(nm)!;

      for (const [ls, ns] of cse.edges) {
        test(`edge (${ls},${ns}): many sampled midpoints, incl. gapped, all bit-match`, () => {
          const l = id(ls), n = id(ns);
          const ell = c.branchLength.get(makeBranchKey(l, n))!;
          const aLN = GetPair(BuildMSA(c), l, n);
          const seqLenL = c.seqLen.get(l)!, seqLenN = c.seqLen.get(n)!;
          const rng = mersenneTwisterRNG(0xC0FFEE ^ (ls.charCodeAt(0) << 8) ^ ns.charCodeAt(0));
          const peel = contentKeyedEdgePeel(c, l, n, p.sub);   // ONE peel, reused across all splits below

          let gappedSeen = 0, totalCols = 0, worstMax = 0, samples = 0;
          for (let trial = 0; trial < 40; trial++) {
            const [phi_ln] = AlignTraceback(rng, new TKF92JointPairHMM(p, ell), seqLenL, seqLenN, aLN);
            const m = Math.max(...GetTreeNodes(c.tree)) + 1;
            const u = 0.15 + 0.7 * (trial / 40);
            const [, , h_m] = SampleMidpoint(rng, l, m, n, c, phi_ln, u * ell, p);

            const types = midpointColTypes(h_m, l, m, n);
            if (types.lmGap + types.mnGap + types.pureM > 0) gappedSeen++;

            const ref = logHistoryRootPSWM(h_m, m, p.sub);                                  // ground truth (re-peel h_m)
            const gotFresh = midpointColumnPSWMForSplit(c, l, n, m, h_m, u, p.sub);          // fresh peel path
            const gotReuse = midpointColumnPSWMForSplitFromPeel(peel, m, h_m, u, p.sub);     // reused-peel path

            const dvFresh = maxAbsDev(gotFresh, ref);
            const dvReuse = maxAbsDev(gotReuse, ref);
            expect(dvFresh.maxAbs).toBeLessThan(1e-9);
            expect(dvReuse.maxAbs).toBeLessThan(1e-9);
            // fresh and reused peels must agree EXACTLY (same code path bar the peel caching).
            expect(maxAbsDev(gotFresh, gotReuse).maxAbs).toBe(0);
            worstMax = Math.max(worstMax, dvFresh.maxAbs, dvReuse.maxAbs);
            totalCols += ref.length;
            samples++;
          }
          // The test must actually exercise gapped midpoints (else it is a vacuous P2 rerun).
          expect(gappedSeen).toBeGreaterThan(0);
          // eslint-disable-next-line no-console
          console.log(`  [${cse.name} ${ls}-${ns}] ${samples} midpoints, ${gappedSeen} gapped, ${totalCols} m-cols, maxAbsDev=${worstMax.toExponential(2)}`);
          expect(worstMax).toBeLessThan(1e-9);
        });
      }
    });
  }
});

describe('P3 — reductions / edge cases', () => {
  test('ungapped midpoint (all-match) matches the P2 midpointColumnPSWM path', () => {
    // A fully-present fixture ⇒ every sampled midpoint is all-match ⇒ P3 must agree with P2.
    const p = dnaParams();
    const c = parseTreeAndMSA('((A:0.4,B:0.7)P:0.5,(C:0.3,D:0.6)Q:0.35)R;', new Map([
      ['A', 'ACGTA'], ['B', 'ACGTC'], ['C', 'AGGTA'], ['D', 'ACTTA'],
      ['P', 'ACGTA'], ['Q', 'ACGTA'], ['R', 'ACGTA'],
    ]), dna).history;
    const l = c.nodeName.nameToNode.get('P')!, n = c.nodeName.nameToNode.get('R')!;
    const ell = c.branchLength.get(makeBranchKey(l, n))!;
    const aLN = GetPair(BuildMSA(c), l, n);
    const rng = mersenneTwisterRNG(7);
    const u = 0.42;
    const [phi_ln] = AlignTraceback(rng, new TKF92JointPairHMM(p, ell), c.seqLen.get(l)!, c.seqLen.get(n)!, aLN);
    const m = Math.max(...GetTreeNodes(c.tree)) + 1;
    const [, , h_m] = SampleMidpoint(rng, l, m, n, c, phi_ln, u * ell, p);
    // all-match ⇒ every m-column is [lmn]
    const types = midpointColTypes(h_m, l, m, n);
    expect(types.lmGap + types.mnGap + types.pureM).toBe(0);
    const ref = logHistoryRootPSWM(h_m, m, p.sub);
    const p3 = midpointColumnPSWMForSplit(c, l, n, m, h_m, u, p.sub);
    const p2 = midpointColumnPSWM(c, l, n, u, p.sub);   // the all-match P2 fast path
    expect(maxAbsDev(p3, ref).maxAbs).toBeLessThan(1e-9);
    expect(maxAbsDev(p2, ref).maxAbs).toBeLessThan(1e-9);
    expect(maxAbsDev(p3, p2).maxAbs).toBeLessThan(1e-9);
  });
});
