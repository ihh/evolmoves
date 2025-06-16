import { precomputeFelsensteinParams, computeFelsensteinMatrix } from '../felsenstein';
import { DenseRateMatrix } from '../submat';
import { BranchLengths, canonicalBranch, Tree } from '../tree';
import { createDummyAlphabetMapping, NodeSymMap } from '../sequence';
import { MSAColumn } from '../msa';
import * as math from 'mathjs';

test('precomputeFelsensteinParams computes log matrix exponentials and inverted observation map', () => {
  const alphabet = ['A', 'B'];
  const alphabetMapping = createDummyAlphabetMapping(alphabet);

  const rateMatrix = new DenseRateMatrix(alphabetMapping);
  rateMatrix.setRate(0, 1, 0.2);
  rateMatrix.setRate(1, 0, 0.3);
  rateMatrix.setNegativeDiagonal();

  const branchLengths: BranchLengths = new Map([
    [canonicalBranch(1, 2), 0.5],
    [canonicalBranch(2, 3), 1.0],
  ]);

  const tree = new Set(['1,2', '2,3']);

  const { branchMatrixLogExponentials, invertedObservationMap, postorderNodes } = precomputeFelsensteinParams(
    rateMatrix,
    branchLengths,
    tree,
    1
  );

  expect(branchMatrixLogExponentials.get(canonicalBranch(1, 2))?.toArray()).toEqual([
    [Math.log(0.9115203132285624), Math.log(0.08847968677143812)],
    [Math.log(0.13271953015715715), Math.log(0.8672804698428437)],
  ]);
  expect(branchMatrixLogExponentials.get(canonicalBranch(2, 3))?.toArray()).toEqual([
    [Math.log(0.8426122638850542), Math.log(0.15738773611494686)],
    [Math.log(0.23608160417242025), Math.log(0.7639183958275815)],
  ]);

  expect(invertedObservationMap.get(0)).toEqual([0]);
  expect(invertedObservationMap.get(1)).toEqual([1]);

  expect(postorderNodes.map(node => node.toString())).toEqual(['3', '2', '1']);
});

test('precomputeFelsensteinParams computes maxNode and maxSymIndex', () => {
  const alphabet = ['A', 'B'];
  const alphabetMapping = createDummyAlphabetMapping(alphabet);

  const rateMatrix = new DenseRateMatrix(alphabetMapping);
  rateMatrix.setRate(0, 1, 0.2);
  rateMatrix.setRate(1, 0, 0.3);
  rateMatrix.setNegativeDiagonal();

  const branchLengths: BranchLengths = new Map([
    [canonicalBranch(1, 2), 0.5],
    [canonicalBranch(2, 3), 1.0],
  ]);

  const tree = new Set(['1,2', '2,3']);

  const { maxNode, maxSymIndex } = precomputeFelsensteinParams(rateMatrix, branchLengths, tree, 1);

  expect(maxNode).toBe(3);
  expect(maxSymIndex).toBe(1);
});

test('precomputeFelsensteinParams computes parent-to-children map', () => {
  const alphabet = ['A', 'B'];
  const alphabetMapping = createDummyAlphabetMapping(alphabet);

  const rateMatrix = new DenseRateMatrix(alphabetMapping);
  rateMatrix.setRate(0, 1, 0.2);
  rateMatrix.setRate(1, 0, 0.3);
  rateMatrix.setNegativeDiagonal();

  const branchLengths: BranchLengths = new Map([
    [canonicalBranch(1, 2), 0.5],
    [canonicalBranch(2, 3), 1.0],
    [canonicalBranch(2, 4), 1.0],
  ]);

  const tree: Tree = new Set(['1,2', '2,3', '2,4']);

  const { parentToChildrenMap } = precomputeFelsensteinParams(rateMatrix, branchLengths, tree, 1);

  expect(parentToChildrenMap.get(1)).toEqual([2]);
  expect(parentToChildrenMap.get(2)).toEqual([3,4]);
  expect(parentToChildrenMap.get(3)).toEqual([]);
});

test('computeFelsensteinMatrix for a simple rooted tree with Jukes-Cantor rate matrix', () => {
  const alphabet = ['A', 'C', 'G', 'T'];
  const alphabetMapping = createDummyAlphabetMapping(alphabet);

  const rateMatrix = new DenseRateMatrix(alphabetMapping);
  const mutationRate = 1 / 3;
  for (let i = 0; i < alphabet.length; i++) {
    for (let j = 0; j < alphabet.length; j++) {
      rateMatrix.setRate(i, j, i === j ? 0 : mutationRate);
    }
  }
  rateMatrix.setNegativeDiagonal();

  const tree: Tree = new Set([
    canonicalBranch(5, 1),
    canonicalBranch(5, 2),
    canonicalBranch(6, 3),
    canonicalBranch(6, 4),
    canonicalBranch(7, 5),
    canonicalBranch(7, 6),
  ]);

  const branchLengths: BranchLengths = new Map([
    [canonicalBranch(5, 1), 0.1],
    [canonicalBranch(5, 2), 0.2],
    [canonicalBranch(6, 3), 0.05],
    [canonicalBranch(6, 4), 0.15],
    [canonicalBranch(7, 5), 0.3],
    [canonicalBranch(7, 6), 0.25],
  ]);

  const nodeSymMap: NodeSymMap = new Map([
    [1, 0], // A
    [2, 1], // C
    [3, 2], // G
    [4, 3], // T
  ]);

  const msaColumn: MSAColumn = new Map([[1,0],[2,0],[3,0],[4,0],[5,0],[6,0],[7,0]]); // All nodes have nominal sequence position 0

  const params = precomputeFelsensteinParams(rateMatrix, branchLengths, tree, 7);
  const felsensteinMatrix = computeFelsensteinMatrix(params, msaColumn, nodeSymMap);

  expect(felsensteinMatrix[7][0]).toBeCloseTo(-9.01, 2); // Example log-likelihood for root node and symbol 'A'
  expect(felsensteinMatrix[7][1]).toBeCloseTo(-9.73, 2); // Example log-likelihood for root node and symbol 'C'
  expect(felsensteinMatrix[7][2]).toBeCloseTo(-8.82, 2); // Example log-likelihood for root node and symbol 'G'
  expect(felsensteinMatrix[7][3]).toBeCloseTo(-9.95, 2); // Example log-likelihood for root node and symbol 'T'
});

test('precomputeFelsensteinParams logPi matches log equilibrium probabilities', () => {
  const alphabet = ['A', 'B', 'C'];
  const alphabetMapping = createDummyAlphabetMapping(alphabet);

  // Set up a non-uniform equilibrium distribution
  const rateMatrix = new DenseRateMatrix(alphabetMapping);
  rateMatrix.setRate(0, 1, 0.2);
  rateMatrix.setRate(0, 2, 0.1);
  rateMatrix.setRate(1, 0, 0.3);
  rateMatrix.setRate(1, 2, 0.4);
  rateMatrix.setRate(2, 0, 0.5);
  rateMatrix.setRate(2, 1, 0.2);
  rateMatrix.setNegativeDiagonal();
  // Set explicit equilibrium probabilities
  rateMatrix.setProbs([0.5, 0.3, 0.2]);

  const branchLengths: BranchLengths = new Map([
    [canonicalBranch(1, 2), 0.5],
    [canonicalBranch(2, 3), 1.0],
  ]);
  const tree = new Set(['1,2', '2,3']);

  const params = precomputeFelsensteinParams(rateMatrix, branchLengths, tree, 1);
  const eqmProbs = rateMatrix.getEqmProbs();
  const expectedLogPi = eqmProbs.map(Math.log);
  expect(params.logPi).toEqual(expectedLogPi);
});

test('DenseRateMatrix setProb sets equilibrium probabilities correctly', () => {
  const alphabet = ['A', 'B', 'C'];
  const alphabetMapping = createDummyAlphabetMapping(alphabet);
  const rateMatrix = new DenseRateMatrix(alphabetMapping);

  // Set equilibrium probabilities individually
  rateMatrix.setProb(0, 0.2);
  rateMatrix.setProb(1, 0.3);
  rateMatrix.setProb(2, 0.5);

  // getEqmProbs should return the set values
  expect(rateMatrix.getEqmProbs()).toEqual([0.2, 0.3, 0.5]);
});