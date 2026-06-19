import { Real, Util } from './mathutil';
import { BranchKey, BranchLengthMap, Tree, Node, Children, postorderTraversal, SubtreeRoot, makeBranchKey } from './tree';
import { SymIndex, NodeSymMap, NodeSeqMap, AugmentedSymMap, invertObservedSym, SymLogDistribution, AlphabetMapping } from './sequence';
import { extendedObservedAlphabet } from './iupac';

/**
 * Build the observed→augmented map for the Felsenstein leaf encoding, extended
 * with IUPAC degenerate-symbol keys.  The base part is the usual
 * `invertObservedSym` (each observed base symbol → the augmented states that
 * project to it — e.g. the C rate-category copies for +Γ).  We then append a
 * key for every degenerate / wildcard observed index (≥ baseSize), whose value
 * is the UNION of its constituent base symbols' augmented states.  A degenerate
 * tip thus lights up a multi-one-hot leaf vector — the textbook ambiguity
 * treatment — with no change to the pruning loop.
 *
 * Degenerate keys are only ever hit when a leaf actually stores a degenerate
 * index (i.e. the input carried an IUPAC code, parsed against the extended
 * observed alphabet); for all-canonical inputs the map is identical to the old
 * `invertObservedSym` output, so behaviour is bit-identical there.
 */
export function buildObservationMap(alphabetMapping: AlphabetMapping): AugmentedSymMap {
  const map = invertObservedSym(alphabetMapping.observedSym, alphabetMapping.augmentedAlph.length);
  const ext = extendedObservedAlphabet(alphabetMapping.observedAlph);
  for (const [extIdx, baseIdxs] of ext.expansion) {
    if (extIdx < ext.baseSize) continue;          // base symbols already present
    const aug: SymIndex[] = [];
    for (const b of baseIdxs) {
      const a = map.get(b);
      if (a) aug.push(...a);
    }
    map.set(extIdx, aug);
  }
  return map;
}
import { RateMatrix } from './submat';
import { MSAColumn, ColumnNodes, ColumnResidues } from './msa';
import { History, BuildMSA, DeleteBranch } from './history';
import { logSumExp } from './mathutil';
import * as math from 'mathjs';
import { createRequire } from 'module';

// Lazy ESM-compatible require for the WASM shim (avoids the static-import
// circular dependency: ts/wasm/felsenstein-wasm.ts imports types from
// this file, but logRootProfile below wants to dispatch through it).
const _localRequire = createRequire(import.meta.url);

/**
 * Maps branches to their corresponding matrix exponentials.
 */
export type BranchMatrixExponentials = Map<BranchKey, math.Matrix>;

/**
 * Maps branches to their corresponding log matrix exponentials.
 */
export type BranchMatrixLogExponentials = Map<BranchKey, math.Matrix>;

/**
 * Precomputed parameters for efficient Felsenstein algorithm execution.
 * 
 * Contains all the data structures needed for the Felsenstein pruning algorithm,
 * precomputed to avoid redundant calculations across multiple likelihood evaluations.
 */
export type PrecomputedFelsensteinParams = {
  branchMatrixLogExponentials: BranchMatrixLogExponentials; // Store elementwise logs of matrix exponentials
  invertedObservationMap: AugmentedSymMap;
  postorderNodes: Node[];
  maxNode: Node;
  maxSymIndex: SymIndex;
  parentToChildrenMap: Map<Node, Node[]>; // Map from parent Node to list of child Nodes
  logPi: Real[]; // Log equilibrium probabilities
  // Block-diagonal pruning support (site-class mixtures): blockMembers[s] is the
  // set of child states reachable from source state s — i.e. the connected
  // component (substitution block) containing s.  For a single-class
  // (irreducible) matrix this is all states; for a C-block mixture it is the
  // A states of s's class, making the pruning O(C·A²) instead of O((C·A)²).
  // Cross-block transitions are -∞ so restricting to the block is exact.
  blockMembers: SymIndex[][];
};

/**
 * Cache of elementwise-log branch matrix-exponentials `log exp(Q·ℓ)`, keyed by
 * branch LENGTH ℓ.  `exp(Q·ℓ)` is a pure function of `(ℓ, Q)`, so for a fixed
 * rate matrix `Q` the length alone is a complete, node-id-free key — invariant
 * to node relabelling, rotation, and the traversal root.  The caller owns one
 * cache per `Q` (e.g. one per `makeTKFLogLikelihood` closure); sharing a cache
 * across different rate matrices would be a correctness bug.
 *
 * Contract: this relies on `Q` being immutable after first use — see the
 * "Immutability contract" note on {@link RateMatrix} in submat.ts.  A persistent
 * cache instead keys explicitly on `paramsHash(Q)` (outer) → length (inner), so
 * its correctness comes from the key rather than from the closure scope.
 */
export type BranchExpCache = Map<number, math.Matrix>;

/**
 * Precomputes matrix exponentials and other data structures for the Felsenstein algorithm.
 *
 * This function performs the expensive computations that can be reused across multiple
 * likelihood calculations, including matrix exponentiation for all branches and
 * various tree traversal orderings.
 *
 * @param rateMatrix The substitution rate matrix
 * @param branchLengths Map from branches to their lengths
 * @param tree The phylogenetic tree
 * @param root The root node
 * @param branchExpCache Optional length-keyed cache of `log exp(Q·ℓ)` (see
 *   {@link BranchExpCache}).  When supplied, per-branch exponentials are reused
 *   across calls that share the same `Q` — the O(A^3) cost that dominates this
 *   function.  The remaining scaffolding (postorder, parent/child maps) is
 *   always rebuilt from `tree`/`root`, so the result tracks the live node ids.
 * @returns Precomputed parameters for the Felsenstein algorithm
 */
export function precomputeFelsensteinParams(
  rateMatrix: RateMatrix,
  branchLengths: BranchLengthMap,
  tree: Tree,
  root: Node,
  branchExpCache?: BranchExpCache,
): PrecomputedFelsensteinParams {
  const branchMatrixLogExponentials = new Map<BranchKey, math.Matrix>();

  for (const [branchKey, length] of branchLengths.entries()) {
    let logMatrix = branchExpCache?.get(length);
    if (logMatrix === undefined) {
      const matrix = rateMatrix.exp(length);
      logMatrix = math.map(matrix, (value) => Util.log(value)) as math.Matrix;
      branchExpCache?.set(length, logMatrix);
    }
    branchMatrixLogExponentials.set(branchKey, logMatrix);
  }

  const alphabetMapping = rateMatrix.getAlphabetMapping();
  const invertedObservationMap: AugmentedSymMap = buildObservationMap(alphabetMapping);

  const postorderNodes = postorderTraversal(tree, root);
  const maxNode = Math.max(...postorderNodes);
  const maxSymIndex = rateMatrix.getSize() - 1;

  const parentToChildrenMap = new Map<Node, Node[]>();
  for (const node of postorderNodes) {
    parentToChildrenMap.set(node, Children(node, tree, root));
  }

  // Compute logPi from equilibrium probabilities
  const eqmProbs = rateMatrix.getEqmProbs();
  const logPi = eqmProbs.map(p => Util.log(p));

  // Block-diagonal pruning map: each state's reachable child states are confined
  // to its connected component (substitution block).  getConnectedComponents()
  // returns one component (all states) for a dense/irreducible matrix and one
  // per class for a BlockyRateMatrix mixture.
  const components = rateMatrix.getConnectedComponents();
  const blockMembers: SymIndex[][] = Array.from({ length: maxSymIndex + 1 }, () => []);
  for (const comp of components) {
    for (const s of comp) blockMembers[s] = comp;
  }

  return {
    branchMatrixLogExponentials,
    invertedObservationMap,
    postorderNodes,
    maxNode,
    maxSymIndex,
    parentToChildrenMap,
    logPi,
    blockMembers,
  };
}

/**
 * Represents the Felsenstein matrix used in the pruning algorithm.
 * 
 * This is a 2D array where element [i][j] contains the log-likelihood
 * at node i for character state j. The matrix is computed bottom-up
 * from the leaves to the root of the tree.
 */
export type FelsensteinMatrix = Real[][]; // 2D array of log-likelihoods indexed by node and symbol index

/**
 * Computes the Felsenstein matrix for a given MSA column.
 * 
 * This function implements the classic Felsenstein pruning algorithm for
 * computing the likelihood of a single column in a multiple sequence alignment.
 * It processes nodes in postorder, computing conditional likelihoods bottom-up.
 * 
 * @param params Precomputed parameters for the Felsenstein algorithm
 * @param msaColumn MSA column data
 * @param colResidues Map of leaf nodes to observed symbols in this column
 * @returns The Felsenstein matrix containing conditional likelihoods
 */
export function computeFelsensteinMatrix(
  params: PrecomputedFelsensteinParams,
  msaColumn: MSAColumn,
  colResidues: NodeSymMap
): FelsensteinMatrix {
  const { maxNode, maxSymIndex, invertedObservationMap, postorderNodes, parentToChildrenMap, branchMatrixLogExponentials, blockMembers } = params;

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
        const branchKey = makeBranchKey(node, child);
        const logTransitionMatrix = branchMatrixLogExponentials.get(branchKey);

        if (!logTransitionMatrix) continue;

        // Site-class blocks are independent: only child states in the SAME
        // block as `symIndex` can have finite transition probability, so we
        // restrict the inner sum to that block — O(C·A²) over the whole DP
        // rather than O((C·A)²).  Exact (cross-block transitions are -∞).
        let childLogLikelihoods: Real[] = [];
        for (const childSymIndex of blockMembers[symIndex]) {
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
  // WASM-accelerated batch when available; bit-equivalent TS fallback.
  // Opt out by setting EVOLMOVES_DISABLE_WASM=1.
  if (typeof process === 'undefined' || process.env.EVOLMOVES_DISABLE_WASM !== '1') {
    // Lazy ESM-compatible require — the WASM shim has a value
    // dependency on this file (`ColumnLogProb`), so a static import
    // here would form a runtime circular dependency.
    const { felsensteinMSALogProfile, wasmAvailable } = _localRequire('./wasm/felsenstein-wasm');
    if (wasmAvailable()) {
      const fakeHistory = { tree, branchLength: branchLengths, seqs: nodeSeqMap } as any;
      return felsensteinMSALogProfile(fakeHistory, rateMatrix, root, msa, params);
    }
  }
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
  // Handle single-node histories (e.g. a leaf after DeleteBranch):
  // BuildMSA returns empty when there are no branches, so construct
  // the profile directly from the observed sequence.
  if (history.tree.size === 0 && history.seqs.has(root)) {
    const seq = history.seqs.get(root)!;
    const alphabetSize = rateMatrix.getSize();
    // Encode each observed residue as a MULTI-one-hot over every augmented state
    // that observes it (the K rate-category copies for +Γ, etc.), mirroring the
    // leaf encoding in computeFelsensteinMatrix.  The previous `row[symIdx]=0`
    // set only the rate-0 copy and dropped the other K-1 categories: a one-hot
    // that silently diverged from the real Felsenstein on any augmented (K>1)
    // alphabet, breaking the alignBranch/AlignNodes proposal vs. target identity.
    const inverted = buildObservationMap(rateMatrix.getAlphabetMapping());
    return seq.map(symIdx => {
      const row = Array(alphabetSize).fill(-Infinity);
      for (const aug of inverted.get(symIdx) ?? [symIdx]) row[aug] = 0;  // log(1)
      return row;
    });
  }
  const msa = BuildMSA (history);
  return logRootProfile(history.seqs, msa, history.tree, history.branchLength, root, rateMatrix)
}

/**
 * Peeled three-branch substitution likelihood (`\secref{timevalidreattach}`).
 *
 * A re-score specialised for moves that change ONLY the three branch lengths
 * incident to one degree-3 node `m`, with the topology and MSA held fixed — the
 * reattachment-parameter multiple-try slide (`tryTimeValidSlideReattachMTM`)
 * samples the moved-subtree alignment once, then multiple-tries
 * `θ = (t_m, ρ_{mn}, ρ_{mx})`, so across its K candidates only `ℓ_{lm}`,
 * `ℓ_{mn}`, `ℓ_{mx}` vary.
 *
 * `makeTKFLogLikelihoodComponents` re-runs the WHOLE pruning per candidate —
 * `O(M·N·A²)` each, `K` times.  This does ONE pruning pass up front, then
 * `O(M_dyn·A²)` per candidate:
 *
 *  - **Static column** (m absent from the column's present-node set): a branch
 *    incident to `m` has one absent endpoint, so its Felsenstein factor is the
 *    transition row-sum `= 1` (`log 0`), independent of the branch length.  The
 *    column's `ColumnLogProb` is thus identical across candidates; it is summed
 *    ONCE, rooted at `rootNode` exactly as the full re-score does
 *    (bit-identical contribution).
 *  - **Dynamic column** (m present): a column's present nodes form a connected
 *    subtree, so the column is rooted AT `m`.  The conditional likelihood
 *    vectors (CLVs) at m's three neighbours, looking away from `m`, use only the
 *    unchanged subtree branches and are precomputed ONCE.  Per candidate we redo
 *    only m's combine — propagate each neighbour CLV through that candidate's
 *    branch matrix and reduce against `logPi` — in the SAME child order and with
 *    the SAME block-restricted `logSumExp` as `computeFelsensteinMatrix`.
 *
 * For a reversible `Q` the m-rooted dynamic-column value equals the R-rooted
 * value the full re-score computes, up to root-invariance round-off (~1e-13 per
 * column).  The total therefore agrees with
 * `makeTKFLogLikelihoodComponents(hk).logSub` to f64 round-off — pinned by
 * `peeled-logsub-bit-identical.test.ts`.  The MTM uses this scorer for BOTH its
 * forward and reverse weights, so detailed balance is preserved to exactly the
 * tolerance the full-rescore kernel already carries.
 *
 * Pre-condition: `m`'s only tree neighbours are `l, n, x` (degree exactly 3).
 * Branch matrices are built via `rateMatrix.exp` + elementwise `Util.log`, the
 * identical path `precomputeFelsensteinParams` uses, so a candidate's matrices
 * are bit-identical to the full re-score's at the same length.
 */
export interface PeeledLogSub {
  /** logSub for a candidate whose three m-incident branches have these lengths. */
  evaluate(lmLength: Real, mnLength: Real, mxLength: Real): Real;
  /** m-present columns handled by the peeled combine (diagnostics / benchmarking). */
  readonly dynamicColumns: number;
  /** m-absent columns summed once up front (diagnostics / benchmarking). */
  readonly staticColumns: number;
}

export function makePeeledLogSub(
  hPrime: History,
  sub: RateMatrix,
  m: Node, l: Node, n: Node, x: Node,
  rootNode: Node,
): PeeledLogSub {
  const tree = hPrime.tree;
  // (1) Neighbour subtree profiles via the existing fast (WASM/WebGPU) root-PSWM
  //     code — the "root PSWM profiles for the l, n, x subtrees with the branch
  //     to m removed".  DeleteBranch peels each side; logHistoryRootPSWM is the
  //     same machinery AlignNodes/SplitAndAlign use for seqm/seqx.  W_c is indexed
  //     by c's residue position (the joint column's col.get(c)); it equals the
  //     Felsenstein CLV at c looking away from m, and is constant across candidates
  //     (the c-subtree branches never change).
  const [, lSide] = DeleteBranch(m, l, hPrime);
  const [, nSide] = DeleteBranch(m, n, hPrime);
  const [, xSide] = DeleteBranch(m, x, hPrime);
  const Wl = logHistoryRootPSWM(lSide, l, sub);
  const Wn = logHistoryRootPSWM(nSide, n, sub);
  const Wx = logHistoryRootPSWM(xSide, x, sub);
  // logPi / blockMembers / observed-symbol map — a sub-only precompute (root
  // choice is irrelevant for these fields).
  const fels = precomputeFelsensteinParams(sub, hPrime.branchLength, tree, m);
  const { logPi, blockMembers, maxSymIndex, invertedObservationMap } = fels;

  // (2) Split columns.  m-absent ("static") columns cannot depend on any branch
  //     incident to m → their ColumnLogProb is summed ONCE via the fast WASM
  //     likelihood kernel, rooted at the SAME rootNode the full re-score uses
  //     (bit-identical contribution).  m-present ("dynamic") columns keep the
  //     neighbour residue indices for the per-candidate combine.
  const msa = BuildMSA(hPrime);
  const staticCols: MSAColumn[] = [];
  type Dyn = { initM: Real[]; pl: number; pn: number; px: number };  // residue index, -1 = absent
  const dyn: Dyn[] = [];
  for (const col of msa) {
    const nodes = ColumnNodes(col);
    if (!nodes.has(m)) { staticCols.push(col); continue; }
    const colResidues = ColumnResidues(col, hPrime.seqs);
    // m's own felsenstein init (mirrors computeFelsensteinMatrix 199-209 for m):
    // 0 everywhere unless m carries an observed ancestral residue this column.
    const initM: Real[] = new Array(maxSymIndex + 1).fill(colResidues.has(m) ? -Infinity : 0);
    if (colResidues.has(m)) for (const aug of invertedObservationMap.get(colResidues.get(m)!) ?? []) initM[aug] = 0;
    dyn.push({
      initM,
      pl: nodes.has(l) ? col.get(l)! : -1,
      pn: nodes.has(n) ? col.get(n)! : -1,
      px: nodes.has(x) ? col.get(x)! : -1,
    });
  }
  let staticSum = 0;
  if (staticCols.length > 0) {
    const prefelsR = precomputeFelsensteinParams(sub, hPrime.branchLength, tree, rootNode);
    const { felsensteinMSALogLikelihood } = _localRequire('./wasm/felsenstein-wasm');
    staticSum = felsensteinMSALogLikelihood(hPrime, sub, rootNode, staticCols, prefelsR);
  }

  // (3) Per-candidate combine: propagate each neighbour profile through that
  //     candidate's branch matrix and reduce with logPi (+ m's init).  This is
  //     the only "three-branch" code; everything heavy above is the fast path.
  const logExpArr = (length: Real): number[][] =>
    (math.map(sub.exp(length), (v) => Util.log(v)) as math.Matrix).toArray() as number[][];
  const addProp = (acc: Real[], P: number[][], W: Real[][], p: number): void => {
    if (p < 0) return;                       // neighbour absent → contributes log 1 = 0
    const clv = W[p];
    for (let a = 0; a <= maxSymIndex; a++) {
      const Pa = P[a];
      const terms: Real[] = [];
      for (const b of blockMembers[a]) terms.push(Pa[b] + clv[b]);
      acc[a] += logSumExp(terms);
    }
  };

  return {
    dynamicColumns: dyn.length,
    staticColumns: staticCols.length,
    evaluate(lmLength: Real, mnLength: Real, mxLength: Real): Real {
      const Plm = logExpArr(lmLength), Pmn = logExpArr(mnLength), Pmx = logExpArr(mxLength);
      let total = staticSum;
      for (const d of dyn) {
        const acc = new Array<Real>(maxSymIndex + 1);
        for (let a = 0; a <= maxSymIndex; a++) acc[a] = logPi[a] + d.initM[a];
        addProp(acc, Plm, Wl, d.pl);
        addProp(acc, Pmn, Wn, d.pn);
        addProp(acc, Pmx, Wx, d.px);
        total += logSumExp(acc);
      }
      return total;
    },
  };
}
