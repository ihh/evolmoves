import { Integer, Real, Repro } from './mathutil';
import { BranchKey, BranchLengthMap, Tree, Node, Children, postorderTraversal, SubtreeRoot, canonicalBranch, GetTreeNodes } from './tree';
import { SymIndex, NodeSymMap, NodeSeqMap, AugmentedSymMap, invertObservedSym, SymDistribution, SymLogDistribution } from './sequence';
import { RateMatrix } from './submat';
import { History, BuildMSA, MSAColumn, ColumnNodes, ColumnResidues } from './msa';
import { logSumExp } from './mathutil';
import * as math from 'mathjs';

export type BranchMatrixExponentials = Map<BranchKey, math.Matrix>;
export type BranchMatrixLogExponentials = Map<BranchKey, math.Matrix>;

export type PrecomputedFelsensteinParams = {
  branchMatrixLogExponentials: BranchMatrixLogExponentials; // Store elementwise logs of matrix exponentials
  invertedObservationMap: AugmentedSymMap;
  postorderNodes: Node[];
  maxNode: Node;
  maxSymIndex: SymIndex;
  parentToChildrenMap: Map<Node, Node[]>; // Map from parent Node to list of child Nodes
  logPi: Real[]; // Log equilibrium probabilities
};

/**
 * Precompute matrix exponentials for all branches of a tree using a given RateMatrix and BranchLengths.
 * Also compute the inverted observation map using the AlphabetMapping from the RateMatrix.
 * Additionally, compute the list of nodes in postorder traversal, maxNode, maxSymIndex, and parent-to-children map.
 * Store the elementwise logs of the branch matrix exponentials.
 * Compute logPi as the log of the equilibrium probabilities from the rateMatrix.
 */
export function precomputeFelsensteinParams(
  rateMatrix: RateMatrix,
  branchLengths: BranchLengthMap,
  tree: Tree,
  root: Node
): PrecomputedFelsensteinParams {
  const branchMatrixLogExponentials = new Map<BranchKey, math.Matrix>();

  for (const [branchKey, length] of branchLengths.entries()) {
    const matrix = rateMatrix.exp(length);
    const logMatrix = math.map(matrix, (value) => Repro.log(value)) as math.Matrix;
    branchMatrixLogExponentials.set(branchKey, logMatrix);
  }

  const alphabetMapping = rateMatrix.getAlphabetMapping();
  const invertedObservationMap: AugmentedSymMap = invertObservedSym(
    alphabetMapping.observedSym,
    alphabetMapping.augmentedAlph.length
  );

  const postorderNodes = postorderTraversal(tree, root);
  const maxNode = Math.max(...postorderNodes);
  const maxSymIndex = rateMatrix.getSize() - 1;

  const parentToChildrenMap = new Map<Node, Node[]>();
  for (const node of postorderNodes) {
    parentToChildrenMap.set(node, Children(node, tree, root));
  }

  // Compute logPi from equilibrium probabilities
  const eqmProbs = rateMatrix.getEqmProbs();
  const logPi = eqmProbs.map(p => Repro.log(p));

  return {
    branchMatrixLogExponentials,
    invertedObservationMap,
    postorderNodes,
    maxNode,
    maxSymIndex,
    parentToChildrenMap,
    logPi,
  };
}

export type FelsensteinMatrix = Real[][]; // 2D array of log-likelihoods indexed by node and symbol index

/**
 * Compute the FelsensteinMatrix for a given tree and input data.
 * @param params PrecomputedFelsensteinParams containing precomputed data.
 * @param msaColumn MSA column data (object of type MSAColumn).
 * @param colResidues Map of leaf nodes to observed symbols.
 * @returns FelsensteinMatrix
 */
export function computeFelsensteinMatrix(
  params: PrecomputedFelsensteinParams,
  msaColumn: MSAColumn,
  colResidues: NodeSymMap
): FelsensteinMatrix {
  const { maxNode, maxSymIndex, invertedObservationMap, postorderNodes, parentToChildrenMap, branchMatrixLogExponentials } = params;

  // Initialize the FelsensteinMatrix with dimensions [maxNode+1][maxSymIndex+1] and fill with -Infinity
  const felsensteinMatrix: FelsensteinMatrix = Array.from({ length: maxNode + 1 }, (_, node) =>
    Array(maxSymIndex + 1).fill(colResidues.has(node) ? -Infinity : 0)
  );

  // Set entries for leaf nodes based on observed symbols
  for (const [leafNode, observedSym] of colResidues.entries()) {
    const augmentedSymbols = invertedObservationMap.get(observedSym) || [];
    for (const augmentedSym of augmentedSymbols) {
      felsensteinMatrix[leafNode][augmentedSym] = 0; // Log-likelihood of 0
    }
  }

  // Iterate over nodes in postorder
  for (const node of postorderNodes) {
    if (!msaColumn.has(node)) continue; // Skip nodes not in msaColumn
    const children = parentToChildrenMap.get(node) || [];
    if (children.length === 0) continue; // Skip leaf nodes

    for (let symIndex = 0; symIndex <= maxSymIndex; symIndex++) {
      let logLikelihood = 0;

      for (const child of children) {
        const branchKey = canonicalBranch(node, child);
        const logTransitionMatrix = branchMatrixLogExponentials.get(branchKey);

        if (!logTransitionMatrix) continue;

        let childLogLikelihoods: Real[] = [];
        for (let childSymIndex = 0; childSymIndex <= maxSymIndex; childSymIndex++) {
          const logTransitionProb = logTransitionMatrix.get([symIndex, childSymIndex]) || -Infinity;
          const cll = felsensteinMatrix[child][childSymIndex] + logTransitionProb;
          childLogLikelihoods.push(cll);
        }

        logLikelihood += logSumExp(childLogLikelihoods);
      }

      felsensteinMatrix[node][symIndex] += logLikelihood;
    }
  }

  return felsensteinMatrix;
}

/**
 * Compute the log-likelihood profile for a column.
 * @param colResidues Map of leaf nodes to observed symbols.
 * @param msaColumn MSA column data.
 * @param tree Tree structure.
 * @param params Precomputed Felsenstein parameters.
 * @param root Root node of the tree.
 * @returns SymLogDistribution for the subtree root.
 */
export function ColumnLogProfile(
  colResidues: NodeSymMap,
  msaColumn: MSAColumn,
  tree: Tree,
  params: PrecomputedFelsensteinParams,
  root: Node
): SymLogDistribution {
  const felsensteinMatrix = computeFelsensteinMatrix(params, msaColumn, colResidues);
  const subtreeRoot = SubtreeRoot(ColumnNodes(msaColumn), root, tree);
  return felsensteinMatrix[subtreeRoot];
}

/**
 * Compute the log probability for a column.
 * @param colResidues Map of leaf nodes to observed symbols.
 * @param msaColumn MSA column data.
 * @param tree Tree structure.
 * @param params Precomputed Felsenstein parameters.
 * @param root Root node of the tree.
 * @param logPi Prior log probabilities for each symbol.
 * @returns Log probability for the column.
 */
export function ColumnLogProb(
  colResidues: NodeSymMap,
  msaColumn: MSAColumn,
  tree: Tree,
  params: PrecomputedFelsensteinParams,
  root: Node
): Real {
  const rootLogProfile = ColumnLogProfile(colResidues, msaColumn, tree, params, root);
  return logSumExp(
    params.logPi.map((logPrior, symIndex) => logPrior + rootLogProfile[symIndex])
  );
}

export type LogProfile = Real[][]; // 2D array of log-likelihoods indexed by column and symbol index

/**
 * Compute the log-likelihood profile for the root across all columns in the MSA.
 * @param nodeSeqMap Map of nodes to sequences.
 * @param msa Multiple sequence alignment.
 * @param tree Tree structure.
 * @param branchLengths Branch lengths for the tree.
 * @param root Root node of the tree.
 * @param rateMatrix Rate matrix for the tree.
 * @returns L*A array of log-likelihoods, where L is the number of MSA columns and A is the size of the alphabet.
 */
export function logRootProfile(
  nodeSeqMap: NodeSeqMap,
  msa: MSAColumn[],
  tree: Tree,
  branchLengths: BranchLengthMap,
  root: Node,
  rateMatrix: RateMatrix
): LogProfile {
  const params = precomputeFelsensteinParams(rateMatrix, branchLengths, tree, root);
  const logProf: LogProfile = [];

  for (const msaColumn of msa) {
    if (!ColumnNodes(msaColumn).has(root)) continue; // Skip columns without the root node
    const colResidues = ColumnResidues(msaColumn, nodeSeqMap);
    const rootLogProfile = ColumnLogProfile(colResidues, msaColumn, tree, params, root);
    logProf.push(rootLogProfile);
  }

  return logProf;
}

/**
 * Compute the log-likelihood profile for the root across all columns in the MSA,
 * wrapping the logRootProfile function with a BuildMSA step.
 * @param history History object containing sequence data.
 * @param root Root node of the tree.
 * @param rateMatrix Rate matrix for the tree.
 * @returns L*A array of log-likelihoods, where L is the number of MSA columns and A is the size of the alphabet.
 */
export function logHistoryRootPSWM(
  history: History,
  root: Node,
  rateMatrix: RateMatrix
): LogProfile {
  const msa = BuildMSA (Array.from(GetTreeNodes(history.tree)), history.tree, history.seqLen, history.pairwise);
  return logRootProfile(history.seqs, msa, history.tree, history.branchLength, root, rateMatrix)
}
