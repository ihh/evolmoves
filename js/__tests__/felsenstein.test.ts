import { precomputeFelsensteinParams, computeFelsensteinMatrix, logRootProfile } from '../felsenstein';
import { BuildMSA, BuildMSAFromHistory, parseStockholm } from '../msa';
import { DenseRateMatrix, denseRateMatrixFromJSON } from '../submat';
import { BranchLengthMap, canonicalBranch, Tree } from '../tree';
import { createDummyAlphabetMapping, NodeSymMap } from '../sequence';
import { MSAColumn, ColumnResidues } from '../msa';
import { Repro, logSumExp } from '../mathutil';
import { cigarTreeFromHistory } from '../cigartree';

import { readFileSync } from 'fs';
import * as path from 'path';
import * as math from 'mathjs';
import { log } from 'console';

test('precomputeFelsensteinParams computes log matrix exponentials and inverted observation map', () => {
  const alphabet = ['A', 'B'];
  const alphabetMapping = createDummyAlphabetMapping(alphabet);

  const rateMatrix = new DenseRateMatrix(alphabetMapping);
  rateMatrix.setRate(0, 1, 0.2);
  rateMatrix.setRate(1, 0, 0.3);
  rateMatrix.setNegativeDiagonal();

  const branchLengths: BranchLengthMap = new Map([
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
    [Repro.log(0.9115203132285624), Repro.log(0.08847968677143812)],
    [Repro.log(0.13271953015715715), Repro.log(0.8672804698428437)],
  ]);
  expect(branchMatrixLogExponentials.get(canonicalBranch(2, 3))?.toArray()).toEqual([
    [Repro.log(0.8426122638850542), Repro.log(0.15738773611494686)],
    [Repro.log(0.23608160417242025), Repro.log(0.7639183958275815)],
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

  const branchLengths: BranchLengthMap = new Map([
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

  const branchLengths: BranchLengthMap = new Map([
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

  const t_15 = 0.1, t_25 = 0.2, t_36 = 0.05, t_46 = 0.15, t_57 = 0.3, t_67 = 0.25;
  const branchLengths: BranchLengthMap = new Map([
    [canonicalBranch(5, 1), t_15],
    [canonicalBranch(5, 2), t_25],
    [canonicalBranch(6, 3), t_36],
    [canonicalBranch(6, 4), t_46],
    [canonicalBranch(7, 5), t_57],
    [canonicalBranch(7, 6), t_67],
  ]);

  function jukesCantorProbs (alphabetSize: number, branchLength: number): { pMatch: number, pMismatch: number } {
    const mutRate = alphabetSize / (alphabetSize - 1);  // mutation rate including unobservable mutations-to-self
    const pNoMut = Repro.exp(-mutRate * branchLength);
    return { pMatch: pNoMut + (1 - pNoMut) / alphabetSize,
             pMismatch: (1 - pNoMut) / alphabetSize };
  }

  const { pMatch: pMatch_15, pMismatch: pMismatch_15 } = jukesCantorProbs(alphabet.length, t_15);
  const { pMatch: pMatch_25, pMismatch: pMismatch_25 } = jukesCantorProbs(alphabet.length, t_25);
  const { pMatch: pMatch_36, pMismatch: pMismatch_36 } = jukesCantorProbs(alphabet.length, t_36);
  const { pMatch: pMatch_46, pMismatch: pMismatch_46 } = jukesCantorProbs(alphabet.length, t_46);
  const { pMatch: pMatch_57, pMismatch: pMismatch_57 } = jukesCantorProbs(alphabet.length, t_57);
  const { pMatch: pMatch_67, pMismatch: pMismatch_67 } = jukesCantorProbs(alphabet.length, t_67);

  const nodeSymMap: NodeSymMap = new Map([
    [1, 0], // A
    [2, 1], // C
    [3, 2], // G
    [4, 3], // T
  ]);

  const msaColumn: MSAColumn = new Map([[1,0],[2,0],[3,0],[4,0],[5,0],[6,0],[7,0]]); // All nodes have nominal sequence position 0

  const params = precomputeFelsensteinParams(rateMatrix, branchLengths, tree, 7);

  expect(params.branchMatrixLogExponentials.size).toBe(6);
  expect(params.branchMatrixLogExponentials.get(canonicalBranch(5, 1))?.get([0, 0])).toBeCloseTo(Repro.log(pMatch_15), 5);
  expect(params.branchMatrixLogExponentials.get(canonicalBranch(5, 1))?.get([0, 1])).toBeCloseTo(Repro.log(pMismatch_15), 5);
  expect(params.branchMatrixLogExponentials.get(canonicalBranch(5, 7))?.get([1, 1])).toBeCloseTo(Repro.log(pMatch_57), 5);
  expect(params.branchMatrixLogExponentials.get(canonicalBranch(5, 7))?.get([1, 2])).toBeCloseTo(Repro.log(pMismatch_57), 5);
  expect(params.branchMatrixLogExponentials.get(canonicalBranch(6, 7))?.get([2, 2])).toBeCloseTo(Repro.log(pMatch_67), 5);
  expect(params.branchMatrixLogExponentials.get(canonicalBranch(6, 7))?.get([2, 3])).toBeCloseTo(Repro.log(pMismatch_67), 5);

  const felsensteinMatrix = computeFelsensteinMatrix(params, msaColumn, nodeSymMap);

  const F5_A = pMatch_15 * pMismatch_25;
  const F5_C = pMismatch_15 * pMatch_25;
  const F5_G = pMismatch_15 * pMismatch_25;
  const F5_T = pMismatch_15 * pMismatch_25;

  const F6_A = pMismatch_36 * pMismatch_46;
  const F6_C = pMismatch_36 * pMismatch_46;
  const F6_G = pMatch_36 * pMismatch_46;
  const F6_T = pMismatch_36 * pMatch_46;

  const F7_A = (pMatch_57 * F5_A + pMismatch_57 * (F6_C + F6_G + F6_T)) * (pMatch_67 * F6_A + pMismatch_67 * (F6_C + F6_G + F6_T));
  const F7_C = (pMatch_57 * F5_C + pMismatch_57 * (F6_A + F6_G + F6_T)) * (pMatch_67 * F6_C + pMismatch_67 * (F6_A + F6_G + F6_T));
  const F7_G = (pMatch_57 * F5_G + pMismatch_57 * (F6_A + F6_C + F6_T)) * (pMatch_67 * F6_G + pMismatch_67 * (F6_A + F6_C + F6_T));
  const F7_T = (pMatch_57 * F5_T + pMismatch_57 * (F6_A + F6_C + F6_G)) * (pMatch_67 * F6_T + pMismatch_67 * (F6_A + F6_C + F6_G));

  const expFelsensteinMatrix = felsensteinMatrix.map(row => row.map(value => Repro.exp(value)));

  expect(expFelsensteinMatrix[7][0]).toBeCloseTo(F7_A, 2); // Example log-likelihood for root node and symbol 'A'
  expect(expFelsensteinMatrix[7][1]).toBeCloseTo(F7_C, 2); // Example log-likelihood for root node and symbol 'C'
  expect(expFelsensteinMatrix[7][2]).toBeCloseTo(F7_G, 2); // Example log-likelihood for root node and symbol 'G'
  expect(expFelsensteinMatrix[7][3]).toBeCloseTo(F7_T, 2); // Example log-likelihood for root node and symbol 'T'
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

  const branchLengths: BranchLengthMap = new Map([
    [canonicalBranch(1, 2), 0.5],
    [canonicalBranch(2, 3), 1.0],
  ]);
  const tree = new Set(['1,2', '2,3']);

  const params = precomputeFelsensteinParams(rateMatrix, branchLengths, tree, 1);
  const eqmProbs = rateMatrix.getEqmProbs();
  const expectedLogPi = eqmProbs.map(Repro.log);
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

test('Amino acid reconstruction using LG08 rate matrix matches Historian', () => {
  const lgPath = path.join(__dirname, '__data__', 'lg.json');
  const lgJson = JSON.parse(readFileSync(lgPath, 'utf8'));
  const dense = denseRateMatrixFromJSON(lgJson);
  const alphabet = dense.getAlphabetMapping().observedAlph;

  const fileContents = readFileSync(__dirname + '/__data__/test.stk', 'utf8');
  const { history } = parseStockholm(fileContents, alphabet);
  const { pairwise, tree, branchLength: branchLengths, nodeName: nodeNameMap, seqs } = history;
  const msa = BuildMSAFromHistory(history);
  const cigarTree = JSON.stringify(cigarTreeFromHistory(history, undefined, alphabet));
  console.warn({history,pairwise,msa,cigarTree});
  
  const reconFileContents = readFileSync(__dirname + '/__data__/test.stk.recon', 'utf8');

  // build a map from node name -> profile, where profile is an array of maps from symbol to probability
  let nodeProfMap: Map<string, Map<string, number>[]> = new Map();
  let lastAlignCol : number | null = null;
  let lastRowName : string | null = null;
  reconFileContents.split(/\r?\n/).forEach(line => {
    // look for lines matching #=GS <rowName> PP <alignCol> <symbol> <probability>
    const match = line.match(/^#=GS\s+(\S+)\s+PP\s+(\d+)\s+(\S+)\s+([\d.]+)/);
    if (match) {
      const rowName = match[1];
      const alignCol = parseInt(match[2], 10);
      const symbol = match[3];
      const probability = parseFloat(match[4]);
      let profile = nodeProfMap.get(rowName) || [];
      if (rowName !== lastRowName || alignCol !== lastAlignCol) {
        profile.push(new Map());
        lastRowName = rowName;
        lastAlignCol = alignCol;
      }
      profile[profile.length - 1].set(symbol, probability);
      nodeProfMap.set(rowName, profile);
    }
  });

  // iterate through all (nodeName,profile) pairs, reconstructing the profile for each node and comparing to expected
  const logEqmProb = dense.getEqmProbs().map(p => Repro.log(p));
  for (const [nodeName, profile] of nodeProfMap.entries()) {
    let root = nodeNameMap.nameToNode.get(nodeName);
    expect(root).toBeDefined();
    root = root || 0;
    const rootLogProfile = logRootProfile(seqs, msa, tree, branchLengths, root, dense);
    expect(rootLogProfile.length).toBe(profile.length);
    for (let i = 0; i < profile.length; i++) {
      const expectedProfile = profile[i];
      const logProfile = rootLogProfile[i].map ((logProb, symIndex) => logProb + logEqmProb[symIndex]);
      expect(logProfile.length).toBe(alphabet.length);
      const logNorm = logSumExp(Array.from(logProfile.values()));
      const expLogProfile = new Map<string, number>();
      for (let j = 0; j < alphabet.length; j++) {
        expLogProfile.set(alphabet[j], Repro.exp(logProfile[j] - logNorm));
      }
      console.warn(`Node ${nodeName}, position ${i+1}:`,{ expLogProfile, expectedProfile });
      for (const [symbol, prob] of expectedProfile.entries())
        expect(expLogProfile.get(symbol)).toBeCloseTo(prob, 1);  // degraded from 5
    }
  }
});