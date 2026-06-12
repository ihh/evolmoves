/**
 * IUPAC degenerate leaf observations in Felsenstein pruning.
 *
 * A degenerate tip lights up a multi-one-hot leaf vector (the set of base states
 * it might be).  Because the column likelihood is LINEAR in each leaf's
 * observation vector, the column log-prob of a degenerate observation must equal
 * the log-sum-exp of the column log-probs of its constituent one-hot bases.
 * This pins the new `buildObservationMap` degenerate extension against the exact
 * marginalisation it is supposed to implement.
 */
import { precomputeFelsensteinParams, ColumnLogProb } from '../felsenstein';
import { DenseRateMatrix } from '../submat';
import { makeBranchKey, BranchLengthMap, Tree } from '../tree';
import { createDummyAlphabetMapping, NodeSymMap } from '../sequence';
import { MSAColumn } from '../msa';
import { logSumExp } from '../mathutil';
import { extendedObservedAlphabet } from '../iupac';

function dnaRateMatrix(): DenseRateMatrix {
  const m = new DenseRateMatrix(createDummyAlphabetMapping(['A', 'C', 'G', 'T']));
  // Non-symmetric off-diagonal rates so the test is not trivially uniform.
  const r = [
    [0, 0.3, 1.0, 0.4],
    [0.5, 0, 0.2, 1.1],
    [0.9, 0.25, 0, 0.35],
    [0.45, 1.2, 0.3, 0],
  ];
  for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) m.setRate(i, j, r[i][j]);
  m.setNegativeDiagonal();
  m.setProbs([0.15, 0.30, 0.35, 0.20]);   // non-uniform π
  return m;
}

// 2-leaf tree: leaves 0,1 under root 2.
const tree: Tree = new Set([makeBranchKey(2, 0), makeBranchKey(2, 1)]);
const branchLengths: BranchLengthMap = new Map([
  [makeBranchKey(2, 0), 0.4],
  [makeBranchKey(2, 1), 0.7],
]);
const ROOT = 2;
const msaColumn: MSAColumn = new Map([[0, 0], [1, 0], [2, 0]]);
const ext = extendedObservedAlphabet(['A', 'C', 'G', 'T']);

function colLP(obs0: number, obs1: number): number {
  const params = precomputeFelsensteinParams(dnaRateMatrix(), branchLengths, tree, ROOT);
  const colResidues: NodeSymMap = new Map([[0, obs0], [1, obs1]]);
  return ColumnLogProb(colResidues, msaColumn, tree, params, ROOT);
}

const TOL = 1e-9;

describe('degenerate leaf observations marginalise correctly', () => {
  test("'N' (all bases) == logSumExp over A,C,G,T", () => {
    const nIdx = ext.wildcardIndex;
    const degen = colLP(nIdx, 1 /* C at leaf 1 */);
    const marg = logSumExp([colLP(0, 1), colLP(1, 1), colLP(2, 1), colLP(3, 1)]);
    expect(Math.abs(degen - marg)).toBeLessThan(TOL);
  });

  test("'R' (A or G) == logSumExp over A,G", () => {
    const rIdx = ext.alphabet.indexOf('R');
    const degen = colLP(rIdx, 2 /* G at leaf 1 */);
    const marg = logSumExp([colLP(0, 2), colLP(2, 2)]);
    expect(Math.abs(degen - marg)).toBeLessThan(TOL);
  });

  test("singleton degenerate 'U' == the base it aliases (T)", () => {
    const uIdx = ext.alphabet.indexOf('U');
    expect(Math.abs(colLP(uIdx, 0) - colLP(3, 0))).toBeLessThan(TOL);  // U -> T
  });

  test("a degenerate tip is uninformative-uniform: 'N' on leaf 0 == leaf 0 contributing all-ones", () => {
    // With 'N' the leaf->parent message is all-ones, so the column LP equals
    // that of a column where leaf 0 is absent (only leaf 1 informative).
    const nIdx = ext.wildcardIndex;
    const both = colLP(nIdx, 1);
    const params = precomputeFelsensteinParams(dnaRateMatrix(), branchLengths, tree, ROOT);
    const onlyLeaf1 = ColumnLogProb(new Map([[1, 1]]), new Map([[1, 0], [2, 0]]), tree, params, ROOT);
    expect(Math.abs(both - onlyLeaf1)).toBeLessThan(TOL);
  });
});
