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
import { timedSync } from './perf-counters';
import { History, BuildMSA, DeleteBranch } from './history';
import { logSumExp } from './mathutil';
import * as math from 'mathjs';
import { isBrowser } from './wasm/wasm-loader';
import { getBackend } from './backend-policy';
// Rescaled probability-space column pruning — the production CPU kernel for `ColumnLogProb`
// (log→prob consolidation).  felsenstein-probspace.ts back-references ONLY the
// `PrecomputedFelsensteinParams` TYPE from this file (`import type`), so this is not a runtime cycle.
import { columnLogProbRescaled } from './felsenstein-probspace';

// Shim type: the subset of `ts/wasm/felsenstein-wasm.ts` this file dispatches to.
export type FelsWasmShim = {
    felsensteinMSALogProfile: (...args: unknown[]) => LogProfile;
    felsensteinMSALogLikelihood: (...args: unknown[]) => Real;
    wasmAvailable: () => boolean;
};

// Lazily resolve the WASM shim WITHOUT a static import — the shim has a runtime
// value dependency on this file (`ColumnLogProb`), so a static import here would
// form a circular value import (load-order hazard / tree-shaking ordering).  In
// Node we `createRequire` the shim on first use (constructed lazily INSIDE this
// guarded body, so no `module` import fires at module-evaluation time — which
// would break a browser bundle).  In the browser we return `null` so these two
// SECONDARY dispatch sites (logRootProfile / carried-CLV static columns) take
// their bit-equivalent TS fallback; the PRIMARY likelihood path (mcmc.ts →
// `felsensteinMSALogLikelihoodAsync`) statically imports the shim and stays
// WASM-accelerated in both hosts.
let _felsWasmShim: FelsWasmShim | null | undefined;
let _injectedShim: FelsWasmShim | null = null;
/** Dependency-injection seam: `felsenstein-wasm.ts` calls this at module load to register the WASM shim,
 *  so the browser's SECONDARY Felsenstein sites (logRootProfile — run by every alignment move) go through
 *  WASM too, NOT the slow TS mathjs pruning.  felsenstein.ts cannot statically import felsenstein-wasm
 *  (that module imports `ColumnLogProb` from here — a value cycle), and the browser has no `createRequire`,
 *  so the shim is pushed IN rather than pulled.  Bit-equivalent: WASM ≡ TS Felsenstein (WASM-parity tests). */
export function setFelsWasmShim(shim: FelsWasmShim): void { _injectedShim = shim; }
function felsWasmShim(): FelsWasmShim | null {
    if (_injectedShim) return _injectedShim;
    if (_felsWasmShim !== undefined) return _felsWasmShim;
    if (isBrowser()) { _felsWasmShim = null; return null; }
    try {
        // eslint-disable-next-line @typescript-eslint/no-var-requires, @typescript-eslint/no-require-imports
        const { createRequire } = require('module') as typeof import('module');
        const localRequire = createRequire(import.meta.url);
        _felsWasmShim = localRequire('./wasm/felsenstein-wasm') as FelsWasmShim;
    } catch {
        _felsWasmShim = null;
    }
    return _felsWasmShim;
}

/**
 * Maps branches to their corresponding matrix exponentials.
 */
export type BranchMatrixExponentials = Map<BranchKey, math.Matrix>;

/**
 * Maps branches to their corresponding log matrix exponentials, stored PER
 * BLOCK: the value is one `blockSize × blockSize` log-matrix per substitution
 * block (connected component), in block order.  A single-class matrix yields a
 * length-1 array (`[log exp(Q·ℓ)]`); a `BlockyRateMatrix` site-class mixture
 * yields its `C` per-block log-exponentials and NEVER the dense `(C·A)×(C·A)`
 * augmented matrix — that block-diagonal matrix is all `-∞` off the diagonal
 * blocks, so storing/marshalling it densely is the bug this representation
 * fixes (O(C·A²) instead of O((C·A)²)).
 */
export type BranchMatrixLogExponentials = Map<BranchKey, math.Matrix[]>;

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
  // Substitution block size: `maxSymIndex+1` for a single class, `A` for a
  // C-block mixture (augmented alphabet = C contiguous blocks of `blockSize`).
  // Used to index the per-block branch log-exponentials by global symbol index.
  blockSize: SymIndex;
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
 *
 * The cached value is the PER-BLOCK log-exponential array (see
 * {@link BranchMatrixLogExponentials}): one `blockSize × blockSize` log-matrix
 * per substitution block, never the dense augmented matrix.
 */
export type BranchExpCache = Map<number, math.Matrix[]>;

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
  const branchMatrixLogExponentials = new Map<BranchKey, math.Matrix[]>();

  for (const [branchKey, length] of branchLengths.entries()) {
    let logBlocks = branchExpCache?.get(length);
    if (logBlocks === undefined) {
      // Per-block LOG-transition matrices `ln(max(exp(Q·t), 0))` — never assembles
      // the (C·A)×(C·A) augmented matrix.  Single-class: one block = the whole A×A
      // matrix.  The `max(value,0)` clamp: at an extreme branch length the eigen
      // reconstruction of a true-zero transition entry can round to a tiny NEGATIVE,
      // where log(neg)=NaN would poison the Felsenstein logSumExp — clamp to 0 ⇒
      // log(0)=−∞ (the intended structural zero); positive entries are unchanged.
      //
      // `logExpBlocks` (when the RateMatrix implements it) computes the element-wise
      // log inside the reversible-Q WASM kernel in ONE boundary crossing (bit-identical
      // — same exp bytes, same wasm libm ln, same clamp), skipping the blockSize² scalar
      // `det_ln` calls + the mathjs `map` allocation the inline fallback pays.
      logBlocks = rateMatrix.logExpBlocks
        ? rateMatrix.logExpBlocks(length)
        : rateMatrix.expBlocks(length).map((b) => math.map(b, (value) => Util.log(Math.max(value, 0))) as math.Matrix);
      branchExpCache?.set(length, logBlocks);
    }
    branchMatrixLogExponentials.set(branchKey, logBlocks);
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
  const blockSize = (maxSymIndex + 1) / components.length;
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
    blockSize,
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

// Flatten a `blockSize × blockSize` mathjs log-exponential block to a row-major Float64Array ONCE,
// cached by matrix IDENTITY (the length-keyed `branchExpCache` reuses the same Matrix objects across
// moves, so the flat copy persists too).  The pruning inner loop then indexes a typed array instead of
// calling mathjs `Matrix.get([i,j])` per cell — the latter is ~100-1000x slower (bounds-check + generic
// dispatch + boxing) and was the dominant cost of the TS Felsenstein path the browser takes for its
// secondary sites (logHistoryRootPSWM, run by every alignment move).  Values (incl. -∞ for structural
// zeros) are byte-preserved, so the result is bit-identical to the old `.get()` path.
const _flatLogExpCache = new WeakMap<math.Matrix, Float64Array>();
function flatLogExp(m: math.Matrix, blockSize: number): Float64Array {
  let f = _flatLogExpCache.get(m);
  if (f === undefined) {
    const arr = m.toArray() as number[][];
    f = new Float64Array(blockSize * blockSize);
    for (let i = 0; i < blockSize; i++) {
      const ri = arr[i];
      for (let j = 0; j < blockSize; j++) f[i * blockSize + j] = ri[j];
    }
    _flatLogExpCache.set(m, f);
  }
  return f;
}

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
  const { maxNode, maxSymIndex, invertedObservationMap, postorderNodes, parentToChildrenMap, branchMatrixLogExponentials, blockMembers, blockSize } = params;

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
      // Locate `symIndex` within its substitution block: which block, and the
      // local (within-block) row.  Single-class ⇒ blk=0, sLocal=symIndex.
      const blk = Math.floor(symIndex / blockSize);
      const blkStart = blk * blockSize;
      const sLocal = symIndex - blkStart;
      let logLikelihood = 0;

      for (const child of children) {
        // Absent child (subtree all-gap) ⇒ exact factor 1 (log 0): SKIP.  Do NOT add its
        // `logSumExp` over the block (which is `log(row-sum) ≈ 0` but ≈±1 ULP for a numerically
        // non-exact stochastic row) to the parent.  Mirrors the engine's log-space
        // `column_log_profile_into` (`if !column_set.contains(&child) { continue; }`,
        // rust/src/kernels/felsenstein.rs) EXACTLY, keeping the log-space + probspace TS peels consistent.
        if (!msaColumn.has(child)) continue;
        const branchKey = makeBranchKey(node, child);
        const logBlocks = branchMatrixLogExponentials.get(branchKey);

        if (!logBlocks) continue;
        // The branch's log-exponential for symIndex's block — a blockSize×blockSize
        // matrix, never the dense (C·A)×(C·A) augmented matrix.  Flattened to a typed
        // array once (cached) so the per-cell read below is a plain index, not mathjs.
        const flatMat = flatLogExp(logBlocks[blk], blockSize);
        const rowBase = sLocal * blockSize;

        // Site-class blocks are independent: only child states in the SAME
        // block as `symIndex` can have finite transition probability, so we
        // restrict the inner sum to that block — O(C·A²) over the whole DP
        // rather than O((C·A)²).  Exact (cross-block transitions are -∞).
        let childLogLikelihoods: Real[] = [];
        for (const childSymIndex of blockMembers[symIndex]) {
          // `?? -Infinity` (NOT `|| -Infinity`): a legitimate log-transition of EXACTLY 0 (= log 1, a
          // CERTAIN transition — the rate-0 invariant class's identity-matrix diagonal, or any zero-length
          // branch) must be KEPT.  `0 || -Infinity === -Infinity` silently zeroed it, killing the invariant
          // class as it propagated through the first empty internal node (prob-space `columnProbspaceRootCLV`
          // never had this — identity diagonal = prob 1, multiplied straight through).  Out-of-bounds reads
          // still yield `undefined ?? -Infinity === -Infinity`.
          const logTransitionProb = flatMat[rowBase + (childSymIndex - blkStart)] ?? -Infinity;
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
  // The column log-likelihood is computed by the rescaled probability-space pruning
  // (`columnLogProbRescaled`) — the production CPU kernel as of the log→prob consolidation
  // (doc/findings/probspace-conversion-2026-07-13.md).  It runs the SAME pruning recurrence in
  // linear probability space (per-node CLV mul-add + a per-node rescale, ZERO per-cell
  // transcendentals) and matches the old log-space `logSumExp(logPi + ColumnLogProfile)` to ~1e-12
  // (parity-gated in felsenstein-probspace.test.ts).  `ColumnLogProfile` is retained for the
  // per-symbol PSWM/root-profile path (`logRootProfile`), which still runs in log space.
  return columnLogProbRescaled(colResidues, msaColumn, tree, params, root);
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
  // Opt out via setBackend('ts') (backend-policy).
  if (getBackend() !== 'ts') {
    // Lazily resolved WASM shim (see felsWasmShim above) — null in the browser,
    // where this secondary path falls through to the TS profile below.
    const shim = felsWasmShim();
    if (shim && shim.wasmAvailable()) {
      const fakeHistory = { tree, branchLength: branchLengths, seqs: nodeSeqMap } as any;
      return shim.felsensteinMSALogProfile(fakeHistory, rateMatrix, root, msa, params);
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
  return timedSync('fels-secondary', () => logHistoryRootPSWMImpl(history, root, rateMatrix));
}
function logHistoryRootPSWMImpl(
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
 * Peeled single-branch substitution likelihood (`\secref{slicesample}`).
 *
 * A re-score specialised for a move that changes ONLY the length of one branch
 * `b = (u,v)`, with the topology and MSA held fixed — the slice sampler
 * `\slicebranch`, which evaluates the substitution likelihood at many trial
 * lengths along $t=\log\ell_b$ per step (step-out + shrink).
 *
 * `makeTKFLogLikelihoodComponents` re-runs the WHOLE pruning per evaluation —
 * `O(M·N·A²)` each.  This does ONE pruning pass up front, then `O(M_dyn·A²)`
 * per length:
 *
 *  - **Static column** (u or v absent from the column's present-node set): the
 *    branch `(u,v)` is then not an internal edge of the column's induced
 *    subtree, so its Felsenstein factor is the transition row-sum `= 1`
 *    (`log 0`), independent of `ℓ_b`.  The column's `ColumnLogProb` is identical
 *    across lengths; summed ONCE, rooted at `rootNode` exactly as the full
 *    re-score does (bit-identical contribution, via the fast WASM kernel).
 *  - **Dynamic column** (both u and v present): root the column AT `u`.  The
 *    conditional likelihood vectors looking away from the branch — `W_u` over
 *    u's side, `W_v` over v's side — use only the unchanged off-branch subtrees
 *    and are precomputed ONCE via `logHistoryRootPSWM` (the same machinery
 *    AlignNodes/SplitAndAlign use for seqm/seqx).  `W_u` already subsumes u's
 *    own emission and every off-branch subtree, so the per-length column value
 *    is `logSumExp_a [logπ_a + W_u[a] + logSumExp_{c∈block(a)}(logP_b[a][c] +
 *    W_v[c])]`, with `P_b = exp(Q·ℓ_b)` — the SAME block-restricted `logSumExp`
 *    as `computeFelsensteinMatrix`.
 *
 * For a reversible `Q` the u-rooted dynamic-column value equals the R-rooted
 * value the full re-score computes, up to root-invariance round-off (~1e-13 per
 * column), so the total agrees with `makeTKFLogLikelihoodComponents(h_b).logSub`
 * to f64 round-off (pinned by `peeled-branch-logsub-bit-identical.test.ts`).
 * The indel side is left to `logPairAlignGapProb` on the single varying branch
 * (the hypergeometric $_2F_1$ form, summed over indel orderings); its O(L)→O(1)
 * saving is negligible against this O(cols·A²) substitution cost.
 *
 * Branch matrices are built via `rateMatrix.exp` + elementwise `Util.log`, the
 * identical path `precomputeFelsensteinParams` uses, so a length's matrix is
 * bit-identical to the full re-score's at the same length.
 */
export interface PeeledLogSub {
  /** logSub for a candidate where the branch (u,v) has this length. */
  evaluate(branchLength: Real): Real;
  /** columns handled by the peeled combine (diagnostics / benchmarking). */
  readonly dynamicColumns: number;
  /** columns summed once up front (diagnostics / benchmarking). */
  readonly staticColumns: number;
}

export function makePeeledLogSub(
  history: History,
  sub: RateMatrix,
  u: Node, v: Node,
  rootNode: Node,
): PeeledLogSub {
  const tree = history.tree;
  // (1) Endpoint profiles with branch (u,v) removed — W_u is the Felsenstein CLV
  //     at u over u's side (looking away from v), W_v likewise at v; both are
  //     constant across candidate lengths (the off-branch subtrees never change).
  //     W_c is indexed by c's residue position in the joint column (col.get(c)).
  const [, uSide] = DeleteBranch(v, u, history);
  const [, vSide] = DeleteBranch(u, v, history);
  const Wu = logHistoryRootPSWM(uSide, u, sub);
  const Wv = logHistoryRootPSWM(vSide, v, sub);
  // logPi / blockMembers / maxSymIndex — a sub-only precompute (root choice is
  // irrelevant for these fields; u is as good as any).
  const { logPi, blockMembers, maxSymIndex } = precomputeFelsensteinParams(sub, history.branchLength, tree, u);

  // (2) Split columns.  A column whose induced subtree excludes the (u,v) edge
  //     (i.e. u or v absent) cannot depend on ℓ_b → summed ONCE via the fast
  //     WASM kernel, rooted at the SAME rootNode the full re-score uses.  Columns
  //     with both endpoints present keep the two residue indices for the combine.
  const msa = BuildMSA(history);
  const staticCols: MSAColumn[] = [];
  const dyn: Array<{ pu: number; pv: number }> = [];
  for (const col of msa) {
    const nodes = ColumnNodes(col);
    if (!nodes.has(u) || !nodes.has(v)) { staticCols.push(col); continue; }
    dyn.push({ pu: col.get(u)!, pv: col.get(v)! });
  }
  let staticSum = 0;
  if (staticCols.length > 0) {
    const prefelsR = precomputeFelsensteinParams(sub, history.branchLength, tree, rootNode);
    const shim = felsWasmShim();
    if (shim) {
      // Node: dispatch through the shim (WASM-accelerated batch, TS fallback inside).
      staticSum = shim.felsensteinMSALogLikelihood(history, sub, rootNode, staticCols, prefelsR);
    } else {
      // Browser: the shim isn't reachable synchronously here (value cycle); the
      // per-column TS path is bit-equivalent to the shim's own TS fallback.
      for (const col of staticCols) {
        staticSum += ColumnLogProb(ColumnResidues(col, history.seqs), col, history.tree, prefelsR, rootNode);
      }
    }
  }

  // (3) Per-length combine: couple W_v through the candidate branch matrix and
  //     reduce against logPi + W_u.  This is the only length-dependent work.
  //     `Util.log(Math.max(val, 0))` (NOT a bare `Util.log(val)`): a reversible-eigensolve
  //     `exp(Q·t)` off-diagonal can round slightly negative (~1e-15) for a large alphabet at a
  //     TINY branch length (a 61-codon Q at t~1e-5 has ~744 such entries), and `Util.log` of a
  //     negative is NaN — which the slice sampler (`sliceBranch`, which step-outs/shrinks to tiny
  //     ℓ_b) would propagate into a NaN per-length logSub and H-R.  Clamping the rounding artifact
  //     to 0 ⇒ `log(0) = −∞` is the correct limit (a near-impossible transition).  Bit-identical for
  //     positive val (`max(v,0)=v`).  Mirrors the sibling `carried-clv.ts:logExpMatrixBlocks`.
  const logExpArr = (length: Real): number[][] =>
    (math.map(sub.exp(length), (val) => Util.log(Math.max(val, 0))) as math.Matrix).toArray() as number[][];

  return {
    dynamicColumns: dyn.length,
    staticColumns: staticCols.length,
    evaluate(branchLength: Real): Real {
      const P = logExpArr(branchLength);
      let total = staticSum;
      for (const d of dyn) {
        const clvU = Wu[d.pu], clvV = Wv[d.pv];
        const acc = new Array<Real>(maxSymIndex + 1);
        for (let a = 0; a <= maxSymIndex; a++) {
          const Pa = P[a];
          const terms: Real[] = [];
          for (const c of blockMembers[a]) terms.push(Pa[c] + clvV[c]);
          acc[a] = logPi[a] + clvU[a] + logSumExp(terms);
        }
        total += logSumExp(acc);
      }
      return total;
    },
  };
}
