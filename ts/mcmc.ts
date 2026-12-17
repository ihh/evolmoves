import { Integer, Real, RandomNumberGenerator, fisherYatesShuffle, logSumExp, safeLogSub, Util } from "./mathutil";
import { ForkedRng } from "./rng";
import { PairwiseAlignment } from "./pairalign";
import { Node, Tree, BranchKey, parseBranch, Parent, Children, SubtreeBranches, BranchLength, BranchLengthMap, GetTreeNodes, canonicalRootOf, makeBranchKey, serializeBranchKey, degree  } from "./tree";
import { AlignTraceback, logPathTransProb, logPairAlignGapProb, StripPath, StatePathToPairAlign, DescendantLength } from "./hmm";
import { MSA, MSAColumn, ColumnResidues, GetPair } from "./msa";
import {
  columnMemoInner, columnMemoContextHashFor,
  recordColumnMemoHit, recordColumnMemoMiss, boundColumnMemo,
} from "./cache/column-memo";
import { columnLeafKeyPacked } from "./cache/canonical-hash";
import { History, BuildMSA, AddBranch, DeleteBranch, SplitBranch, MergeBranches, MakeEnvelope, MakePairGuide, EnvelopeCoordinates, PairwiseEnvelopeCoordinates, GetPairwiseEnvelopeCoordinates, observedInternalNodes } from "./history";
import { TKF92Params, TKF92JointPairHMM, TriadHMM, TriadElim, TriadForwardMatrix, TriadRestoreNullState, SplitTriadPath, ComposeTriadPath, TriadStateIndex, MidAlphabetSymIndex, tkf92MarginalLengthLogProb, getTempSub, getTempIndel, getTempCoup, temperSubLogL } from "./tkf";
import { ComposeSmideStatePaths, SmideStatePath, TransposeSmideStatePath, SmideStateIndex } from "./smide";
import { BranchExpCache, ColumnLogProb, logHistoryRootPSWM, precomputeFelsensteinParams } from "./felsenstein";
import type { RateMatrix } from "./submat";
import { branchExpInner, boundBranchExp, memoParamsKey } from "./cache/felsenstein-cache";
import { felsensteinMSALogLikelihoodAsync } from "./wasm/felsenstein-wasm";
import { makeSmideForwardAsync } from "./wasm/smide-wasm";
import { AlignmentAuxiliaryForwardCache } from "./alignment-auxiliary";
import type { ChainState, StateSlot, Operator, TreeConstraints } from "./priors";
import { getBackend } from "./backend-policy";
import { midpointColumnPSWMForSplitFromPeel, type ContentKeyedEdgePeel } from "./reattach-marginal";

/** DIAGNOSTIC (task #36): per-AlignNodes-call hook to compare seqm/seqx (the logHistoryRootPSWM node
 *  profiles) against the engine on the ACTUAL transient midpoint history — gated OFF (zero cost). */
export const __ALIGN_PSWM_DBG: { on: boolean; onSeqm?: (hm: History, m: Node, seqm: Real[][], hx: History, x: Node, seqx: Real[][]) => void } = { on: false };

/**
 * Samples a random subtree from a given tree using a stochastic expansion process.
 * 
 * This function implements the subtree sampling algorithm described in the MCMC
 * phylogenetic alignment literature. It starts with a randomly selected branch
 * and expands the subtree by probabilistically including neighboring branches.
 * 
 * @param rng Random number generator
 * @param tree The phylogenetic tree
 * @param p Probability of expanding to include a neighboring branch
 * @returns Tuple containing [subtree, root_node, leaf_nodes]
 */
export function SampleSubtree(
  rng: RandomNumberGenerator,
  tree: Tree,
  p: Real
): [Tree, Node, Node[]] {
  // Sample a random branch uniformly from the tree.  Enumerate in CANONICAL
  // (sorted-by-branch-key) order so the proposal is a pure function of the
  // tree's logical content, not of Set insertion order: a History and its
  // snapshot/cigartree round trip have the same branches but different Map/Set
  // iteration order, and without this the same rng would pick a different
  // branch after a resume (breaking bit-exact replay).  The selection stays
  // uniform over branches; only the rng→branch labelling is pinned.
  const branches = Array.from(tree).sort((a, b) => a - b);
  const randomBranch = branches[Math.floor(rng() * branches.length)];
  const [i, j] = parseBranch(randomBranch);

  // Initialize sets
  const sampledNodes = new Set<Node>([i, j]);
  const peripheralNodes = new Set<Node>([i, j]);
  const unvisitedNodes = new Set<Node>([i, j]);

  // Expand the subtree
  while (unvisitedNodes.size > 0) {
    // sample a random unvisited node (canonical sorted order; see the branch
    // selection above — same bit-replay reasoning).
    const currentNode = Array.from(unvisitedNodes).sort((a, b) => a - b)[Math.floor(rng() * unvisitedNodes.size)];

    if (rng() < p) {
      const neighbors = Array.from(tree)
        .map ((branchKey) => parseBranch(branchKey))
        .filter((branch) => {
          const [u, v] = branch;
          return (u === currentNode || v === currentNode) && !sampledNodes.has(u === currentNode ? v : u);
        })
        .map((branch) => (branch[0] === currentNode ? branch[1] : branch[0]))
        // Canonical order so the set-insertion order below (which feeds the
        // peripheral shuffle's rng draws) is content-determined, not Map-order.
        .sort((a, b) => a - b);

      for (const neighbor of neighbors) {
        sampledNodes.add(neighbor);
        unvisitedNodes.add(neighbor);
        peripheralNodes.add(neighbor);
      }
      if (neighbors.length > 0)
        peripheralNodes.delete(currentNode);
    }
    unvisitedNodes.delete(currentNode);
  }

  // Extract the subtree
  const subtree = new Set<BranchKey>();
  for (const branch of tree.keys()) {
    const [u, v] = parseBranch(branch);
    if (sampledNodes.has(u) && sampledNodes.has(v)) {
      subtree.add(branch);
    }
  }

  // Randomly permute the root and leaf order (shuffle a canonically-ordered
  // array so the rng→permutation map is content-determined, not Set-order).
  const peripheralArray = fisherYatesShuffle (rng, Array.from(peripheralNodes).sort((a, b) => a - b));
  const rootNode = peripheralArray[0];
  const leafSet =  peripheralArray.slice(1);

  return [subtree, rootNode, leafSet];
}

/**
 * Class representing state paths for all branches in a subtree.
 * 
 * This class manages a map from branch keys to their corresponding SMIDE state paths,
 * automatically handling ancestor/descendant label flipping when necessary.
 * When getting or setting a branch (i,j) with i>j, the class will automatically
 * flip the ancestor/descendant labels and reverse the state path accordingly.
 */
export class BranchPaths {
  private paths: Map<BranchKey, SmideStatePath>;

  constructor() {
    this.paths = new Map<BranchKey, SmideStatePath>();
  }

  /**
   * Get the state path for a branch, handling label flipping if necessary.
   * 
   * @param ancestor - The ancestor node
   * @param descendant - The descendant node
   * @returns The state path for the branch, or undefined if not found
   */
  get(ancestor: Node, descendant: Node): SmideStatePath | undefined {
    const key = makeBranchKey(ancestor, descendant);
    const storedPath = this.paths.get(key);
    
    if (storedPath === undefined) {
      return undefined;
    }
    
    // Paths are always stored in canonical direction (smaller node → larger node).
    // If we're requesting the path in the canonical direction, return as-is.
    // If we're requesting in the reverse direction, return the reversed path.
    if (ancestor < descendant) {
      // Requesting canonical direction (smaller → larger)
      return storedPath;
    } else {
      // Requesting reverse direction (larger → smaller)
      return TransposeSmideStatePath(storedPath);
    }
  }

  /**
   * Set the state path for a branch, handling label flipping if necessary.
   * 
   * @param ancestor - The ancestor node
   * @param descendant - The descendant node
   * @param path - The state path to set
   */
  set(ancestor: Node, descendant: Node, path: SmideStatePath): void {
    const key = makeBranchKey(ancestor, descendant);
    
    // Always store paths in canonical direction (smaller node → larger node).
    // If the path is provided in canonical direction, store as-is.
    // If the path is provided in reverse direction, reverse it before storing.
    if (ancestor < descendant) {
      // Path provided in canonical direction (smaller → larger)
      this.paths.set(key, path);
    } else {
      // Path provided in reverse direction (larger → smaller), so reverse it
      this.paths.set(key, TransposeSmideStatePath(path));
    }
  }

  /**
   * Check if a branch has a state path.
   * 
   * @param ancestor - The ancestor node
   * @param descendant - The descendant node
   * @returns True if the branch has a state path
   */
  has(ancestor: Node, descendant: Node): boolean {
    const key = makeBranchKey(ancestor, descendant);
    return this.paths.has(key);
  }

  /**
   * Delete a branch's state path.
   * 
   * @param ancestor - The ancestor node
   * @param descendant - The descendant node
   * @returns True if the branch was deleted
   */
  delete(ancestor: Node, descendant: Node): boolean {
    const key = makeBranchKey(ancestor, descendant);
    return this.paths.delete(key);
  }

  /** Iterate `(branchKey, path)` pairs.  Used to initialize a rebuilt
   *  path set from a previously-sampled one. */
  *entries(): IterableIterator<[BranchKey, SmideStatePath]> {
    for (const e of this.paths.entries()) yield e;
  }

  /**
   * Get the number of branches.
   * 
   * @returns The number of branches with state paths
   */
  get size(): number {
    return this.paths.size;
  }

  /**
   * Clear all state paths.
   */
  clear(): void {
    this.paths.clear();
  }
}


/**
 * Validates that BranchPaths state paths are consistent with sequence lengths.
 * 
 * This function checks that for each branch in the tree, the state path matches the 
 * expected sequence lengths based on counting M/D states for ancestor and M/I states for descendant.
 * 
 * @param branchPaths - The BranchPaths object to validate
 * @param tree - The tree containing the branches to check
 * @param seqLen - Map from node to sequence length
 * @returns True if all paths are consistent with sequence lengths, false otherwise
 */
export function isBranchPathsConsistentWithSeqLen(branchPaths: BranchPaths, tree: Tree, seqLen: Map<Node, number>): boolean {
  try {
    // Check each branch in the tree
    for (const branchKey of tree.keys()) {
      const [ancestor, descendant] = parseBranch(branchKey);
      
      // Get the path for this branch
      const path = branchPaths.get(ancestor, descendant);
      if (path !== undefined) {
        // Count M/D states for ancestor length, M/I states for descendant length
        let ancestorCount = 0;
        let descendantCount = 0;
        
        for (const state of path) {
          if (state === SmideStateIndex.SmideStateM || state === SmideStateIndex.SmideStateD) {
            ancestorCount++;
          }
          if (state === SmideStateIndex.SmideStateM || state === SmideStateIndex.SmideStateI) {
            descendantCount++;
          }
        }
        
        const expectedAncestorLength = seqLen.get(ancestor);
        const expectedDescendantLength = seqLen.get(descendant);
        
        if (expectedAncestorLength === undefined || expectedDescendantLength === undefined) {
          return false; // Missing sequence length
        }
        
        if (ancestorCount !== expectedAncestorLength || descendantCount !== expectedDescendantLength) {
          return false; // Length mismatch
        }
      }
    }
    
    return true;
  } catch (error) {
    return false; // Any error means invalid
  }
}

/**
 * Samples state paths for all branches in a subtree.
 * 
 * This function performs traceback sampling on each branch in the subtree,
 * sampling state paths conditional on the pairwise alignment according to the TKF92 evolutionary model.
 * Each branch is processed independently using its pairwise alignment and branch length.
 * 
 * This is a key component of the MCMC sampling algorithm, providing the
 * stochastic foundation for evolutionary history reconstruction.
 * 
 * @param rng Random number generator
 * @param subtree Tree containing the branches to sample
 * @param rootNode Root node of the subtree
 * @param history Current evolutionary history
 * @param params TKF92 model parameters
 * @returns Tuple containing [branch_paths_map, total_log_probability]
 */
/**
 * Identify the (ancestor, descendant) ordering of a branch given a chosen
 * rootNode, per LaTeX `\samplepaths` line 2363: `(m,n) ← (anc(m,n), desc(m,n))`.
 *
 * The branch (m, n) sits in the tree rooted at `rootNode`.  Of {m, n}, one
 * is the parent of the other in that rooted tree; that is the ancestor.
 *
 * Earlier code used a heuristic `ancestor = m === rootNode ? m : n` which
 * gave the larger-index node as ancestor for non-root-incident branches
 * regardless of tree topology — diverging from the LaTeX spec.  See task
 * #50.
 */
export function branchAncDesc(m: Node, n: Node, tree: Tree, rootNode: Node): [Node, Node] {
  if (m === rootNode) return [m, n];
  if (n === rootNode) return [n, m];
  const parentOfM = Parent(m, tree, rootNode);
  if (parentOfM === n) return [n, m];
  return [m, n];
}

export function SamplePaths(
  rng: RandomNumberGenerator,
  subtree: Tree,
  rootNode: Node,
  history: History,
  params: TKF92Params
): [BranchPaths, Real] {
  const branchPaths: BranchPaths = new BranchPaths();
  let logProb: Real = 0;

  // NOTE: iterate in the caller-provided `subtree` order.  Callers that need a resume-stable / cross-tier
  // canonical rng→branch assignment (AlignSubtree) pass an ALREADY-sorted branch list; other callers
  // (single-branch alignBranch, the pruneGraft region) pass their own order which the Rust engine matches.
  for (const branch of subtree) {
    const [m, n] = parseBranch(branch);
    const [ancestor, descendant] = branchAncDesc(m, n, history.tree, rootNode);

    const branchLength = history.branchLength.get(makeBranchKey(ancestor, descendant))!;
    const jointHMM = new TKF92JointPairHMM(params, branchLength);

    const alignment = history.pairwise.get(ancestor, descendant)!;
    const seqLenAncestor = history.seqLen.get(ancestor)!;
    const seqLenDescendant = history.seqLen.get(descendant)!;;
    const [statePath, branchLogProb] = AlignTraceback(rng, jointHMM, seqLenAncestor, seqLenDescendant, alignment);

    branchPaths.set(ancestor, descendant, statePath);
    logProb += branchLogProb;
  }

  return [branchPaths, logProb];
}

/**
 * Computes the log probability of sampled state paths.
 * 
 * This function calculates the probability of a set of state paths under
 * the TKF92 model, accounting for both the transition probabilities and
 * the gap structure implied by the pairwise alignments.
 * 
 * @param subtree Tree containing the branches
 * @param rootNode Root node of the subtree
 * @param history Current evolutionary history
 * @param statePaths Map from branches to their state paths
 * @param params TKF92 model parameters
 * @returns Log probability of the state paths
 */
export function logSampledPathsProb(
  subtree: Tree,
  rootNode: Node,
  history: History,
  statePaths: BranchPaths,
  params: TKF92Params
): Real {
  let logProb: Real = 0;

  // Iterate in the caller-provided `subtree` order (see {@link SamplePaths}).  The density is a sum
  // (order-invariant in exact arithmetic); callers needing cross-tier / resume-stable bit-identity pass a
  // canonical (sorted) branch list, which the Rust engine's `canonical_sorted_branches` matches.
  for (const branch of subtree) {
    const [m, n] = parseBranch(branch);
    const [ancestor, descendant] = branchAncDesc(m, n, history.tree, rootNode);

    const branchLength = history.branchLength.get(makeBranchKey(ancestor, descendant))!;
    const jointHMM = new TKF92JointPairHMM(params, branchLength);

    const statePath = statePaths.get(ancestor, descendant)!;
    const alignment = history.pairwise.get(ancestor, descendant)!;
    const seqLenAncestor = history.seqLen.get(ancestor)!;
    const seqLenDescendant = history.seqLen.get(descendant)!;

    // safeLogSub: a path/alignment whose probabilities both underflow to log -inf
    // (very large/small branch lengths) yields -inf (zero-prob -> M-H rejects),
    // not (-inf)-(-inf)=NaN.  A genuine NaN summand still propagates to the guard.
    logProb += safeLogSub(logPathTransProb(jointHMM, statePath),
                          logPairAlignGapProb(jointHMM, alignment, seqLenAncestor, seqLenDescendant));
  }

  if (Number.isNaN(logProb)) {
    throw new Error(`logSampledPathsProb returned NaN; ${[...subtree].length} branches in subtree`);
  }
  return logProb;
}

/**
 * Samples a midpoint node and its associated state paths.
 * 
 * This function implements the midpoint sampling algorithm for phylogenetic
 * MCMC. Given a branch (l,n) and a proposed branch length from l to the new midpoint node m,
 * it samples the state paths for (l,m) and (m,n) along with the history
 * containing the new midpoint node m.
 * 
 * The algorithm uses a triad HMM to coordinate the sampling of the two
 * state paths while maintaining consistency with the original (l,n) path.
 * 
 * @param rng Random number generator
 * @param l First terminal node
 * @param m Midpoint node to insert
 * @param n Second terminal node
 * @param h_ln History containing the original (l,n) branch
 * @param phi_ln Original state path for branch (l,n)
 * @param t_lm Proposed branch length from l to m
 * @param params TKF92 model parameters
 * @returns Tuple containing [phi_lm, phi_mn, history_m, log_probability]
 */
export function SampleMidpoint(
  rng: RandomNumberGenerator,
  l: Node,
  m: Node,
  n: Node,
  h_ln: History,
  phi_ln: SmideStatePath,
  t_lm: BranchLength,
  params: TKF92Params,
  nameForM?: string,
  /** F3 Mode-2 (\secref{timevalidspr}): the (m,n) sub-branch length.  In Mode 1
   *  the inserted node m splits the edge (l,n) at constant rate, so
   *  `t_mn = t_ln − t_lm` (the default).  In Mode 2 the two halves get
   *  INDEPENDENT clock rates, so `t_mn = clockRate_mn·(t_m − t_n)` is supplied
   *  explicitly and need not equal `t_ln − t_lm`.  Omitting it preserves the
   *  Mode-1 path bit-for-bit. */
  t_mnOverride?: BranchLength,
): [SmideStatePath, SmideStatePath, History, Real] {
  const t_ln = h_ln.branchLength.get(makeBranchKey(l, n))!;
  const t_mn = t_mnOverride ?? (t_ln - t_lm);

  const triadHMM = new TriadHMM(params, t_lm, t_mn);
  const elimHMM = TriadElim(triadHMM);
  // Joint pair HMM is constructed here only to provide a state-type function
  // for StatePathToPairAlign and a length-extracter for DescendantLength.
  // Either of the two branch lengths works (the state-type fn is branch-
  // length-independent for the 5-state SMIDE alphabet).
  const joint = new TKF92JointPairHMM(params, t_lm);

  const stripped = StripPath(phi_ln);
  const fwd = new TriadForwardMatrix(elimHMM, stripped);
  const { path: reducedTrace, logProb: logReducedProb } = fwd.traceback(rng);
  const { path: restoredTrace, logProb: logRestoredProb } = TriadRestoreNullState (triadHMM, reducedTrace, rng);
  const [phi_lm, phi_mn] = SplitTriadPath(restoredTrace);
  // After the strip-J refactor SplitTriadPath returns both axes in the
  // 5-state SMIDE alphabet; we can pass them straight to
  // StatePathToPairAlign via any 5-state pair HMM's state-type function.
  const a_lm = StatePathToPairAlign(joint, phi_lm);
  const a_mn = StatePathToPairAlign(joint, phi_mn);

  const seqLen_m = DescendantLength (joint, phi_lm);
  const h_m = SplitBranch(l,m,n,h_ln,t_lm,t_mn,seqLen_m,a_lm,a_mn,nameForM);

  const logProb = logReducedProb + logRestoredProb; // p_1 * p_2 in the original algorithm

  return [phi_lm, phi_mn, h_m, logProb];
}

/**
 * Maps a triad state to the mid-symbol it emits on entry.
 *
 * Returns null for SS, EE, ID (no observable mid-symbol).
 */
function triadMidSymbol(s: TriadStateIndex): MidAlphabetSymIndex | null {
  switch (s) {
    case TriadStateIndex.MM:
      return MidAlphabetSymIndex.M;
    case TriadStateIndex.sI:
    case TriadStateIndex.mI:
    case TriadStateIndex.IM:
    case TriadStateIndex.iI:
      return MidAlphabetSymIndex.I;
    case TriadStateIndex.MD:
    case TriadStateIndex.Ds:
    case TriadStateIndex.Dm:
    case TriadStateIndex.Di:
    case TriadStateIndex.Dd:
      return MidAlphabetSymIndex.D;
    case TriadStateIndex.SS:
    case TriadStateIndex.EE:
    case TriadStateIndex.ID:
      return null;
    default:
      throw new Error(`Unknown triad state: ${s}`);
  }
}

/**
 * Computes the log probability that SampleMidpoint would split the given
 * (l-to-n) state path into the (l-to-m, m-to-n) state paths recorded in
 * the history, by inverting SampleMidpoint's construction.
 *
 * Computes p_1 p_2 in the same form as SampleMidpoint:
 *   - p_2 = pathprob(phi_2, sigma, M_2) / forwardLikelihood(F)
 *     where phi_2 is the ID-stripped composed triad path, sigma is the
 *     mid-symbol sequence emitted by phi_2, and M_2 is the ID-eliminated
 *     triad HMM.
 *   - p_1 = pathtransprob(phi_1, M_1) / pathtransprob(phi_2, M_2)
 *     where phi_1 is the full composed triad path and M_1 is the original
 *     triad HMM.
 *
 * This formulation matches SampleMidpoint's construction exactly and is
 * not subject to the TKF92 composability gap that the previous (joint-pair-
 * HMM-based) formulation suffered from.
 *
 * @see SampleMidpoint
 *
 * @param l First terminal node
 * @param m Midpoint node
 * @param n Second terminal node
 * @param history History containing the split branches (l, m) and (m, n)
 * @param phi_ln Unused; retained for backward-compatible signature
 * @param phi_lm State path for branch (l, m)
 * @param phi_mn State path for branch (m, n)
 * @param params TKF92 model parameters
 * @returns Log probability of the midpoint state path split
 */
// `smideToCondPair` helper was removed in the strip-J refactor: the
// 5-to-6-state lifting it performed (assigning J to pre-immortal-link
// inserts) is no longer needed because the conditional WFST is itself
// 5-state in the boundary-preserving TKF92 triad construction.

export function logSampledMidpointPathProb(
  l: Node,
  m: Node,
  n: Node,
  history: History,
  phi_ln: SmideStatePath,
  phi_lm: SmideStatePath,
  phi_mn: SmideStatePath,
  params: TKF92Params
): Real {
  void phi_ln; // not needed in the new formulation; retained for signature compatibility
  const t_lm = history.branchLength.get(makeBranchKey(l, m))!;
  const t_mn = history.branchLength.get(makeBranchKey(m, n))!;

  const triadHMM = new TriadHMM(params, t_lm, t_mn);
  const elimHMM = TriadElim(triadHMM);

  // ComposeTriadPath now takes two SmideStatePath arrays (post strip-J
  // refactor) and returns the triad path directly.
  const phi_1: TriadStateIndex[] = ComposeTriadPath(phi_lm, phi_mn);
  // phi_2: phi_1 with all ID states removed (the eliminated reduction)
  const phi_2: TriadStateIndex[] = phi_1.filter(s => s !== TriadStateIndex.ID);

  // sigma: the mid-symbol sequence emitted by phi_1 (= emitted by phi_2,
  // since ID emits nothing)
  const sigma: MidAlphabetSymIndex[] = [];
  for (const s of phi_1) {
    const sym = triadMidSymbol(s);
    if (sym !== null) sigma.push(sym);
  }

  // Forward DP over M_2 with input sigma; gives the marginal likelihood
  // sum over all paths in M_2 producing sigma.
  const fwd = new TriadForwardMatrix(elimHMM, sigma);
  const logForwardLikelihood = fwd.logF[fwd.pathLength][TriadStateIndex.EE];

  // Path-transition probabilities (emissions are deterministic for the triad,
  // so pathprob = pathtransprob for paths consistent with sigma).
  const logPathProb_1 = logPathTransProb(triadHMM, phi_1);
  const logPathProb_2 = logPathTransProb(elimHMM, phi_2);

  // Algebraically, the decomposition `(logPathProb_1 − logPathProb_2)
  // + (logPathProb_2 − logForwardLikelihood)` collapses to
  // `logPathProb_1 − logForwardLikelihood`.  The two-term form was
  // useful for debugging the p_1 / p_2 split, but it introduces a
  // numerical-robustness hazard: when logPathProb_1 = logPathProb_2
  // = −∞ (a legitimate outcome — the path's transition matrix entries
  // have underflowed to 0, e.g. at very large or very small branch
  // lengths), `−∞ − (−∞) = NaN` poisons the result.  Using the direct
  // formula avoids the degeneracy: a path with zero transition
  // probability returns −∞, which the M-H accept test correctly
  // auto-rejects.
  const result = safeLogSub(logPathProb_1, logForwardLikelihood);
  // Diagnostic-only intermediates (kept around for the NaN-path error
  // dump below in case `result` is NaN from logForwardLikelihood being
  // NaN — which IS a kernel bug worth reporting).
  const logP2 = logPathProb_2 - logForwardLikelihood;
  const logP1 = logPathProb_1 - logPathProb_2;
  if (Number.isNaN(result)) {
    // Walk the path transitions to identify the first zero-probability
    // transition in each HMM.  If a transition matrix entry is exactly 0,
    // it's either a structural zero (the HMM doesn't allow this transition,
    // suggesting a kernel bug in path composition) or a float-collapse from
    // a near-singular branch length.  The matrix entry's value distinguishes
    // these cases: 0 vs e.g. 1e-309 (sub-normal float).
    function findFirstZeroTrans(
        pathName: string, path: number[], hmm: { getLogTransitionMatrix(): Real[][] },
    ): string {
        const logT = hmm.getLogTransitionMatrix();
        for (let i = 0; i < path.length - 1; i++) {
            const a = path[i], b = path[i + 1];
            const lp = logT[a][b];
            if (!Number.isFinite(lp)) {
                return `  ${pathName} first zero/negative trans at step ${i}: ` +
                       `state ${a} → ${b}, logT[${a}][${b}] = ${lp}`;
            }
        }
        return `  ${pathName}: no zero/negative transitions (logPathTransProb may have other sources)`;
    }
    const diag1 = findFirstZeroTrans('phi_1', phi_1, triadHMM);
    const diag2 = findFirstZeroTrans('phi_2', phi_2, elimHMM);
    throw new Error(
      `logSampledMidpointPathProb returned NaN.  ` +
      `l=${l} m=${m} n=${n}, t_lm=${t_lm}, t_mn=${t_mn}\n` +
      `  phi_ln (len=${phi_ln.length}): [${phi_ln.join(',')}]\n` +
      `  phi_lm (len=${phi_lm.length}): [${phi_lm.join(',')}]\n` +
      `  phi_mn (len=${phi_mn.length}): [${phi_mn.join(',')}]\n` +
      `  phi_1 (len=${phi_1.length}): [${phi_1.join(',')}]\n` +
      `  phi_2 (len=${phi_2.length}): [${phi_2.join(',')}]\n` +
      `  sigma (len=${sigma.length}): [${sigma.join(',')}]\n` +
      `  logForwardLikelihood=${logForwardLikelihood}, logPathProb_1=${logPathProb_1}, logPathProb_2=${logPathProb_2}\n` +
      `  logP1=${logP1}, logP2=${logP2}\n` +
      diag1 + '\n' +
      diag2
    );
  }
  return result;
}

/** `AlignNodes` that uses `makeSmideForwardAsync` —
 *  the WGSL > WASM > TS selector.  Identical semantics; the only
 *  difference is the SMIDE Forward DP may run on the GPU when the
 *  workload-size heuristic permits.  Stochastic traceback stays in TS.
 *
 *  Callers in async MCMC runners use this; sync callers use `AlignNodes`. */
export async function AlignNodes(
  rng: ForkedRng,
  m: Node,
  x: Node,
  hm: History,
  hx: History,
  lmx: BranchLength,
  guidepair: PairwiseAlignment,
  K: Integer,
  envcoords: PairwiseEnvelopeCoordinates,
  params: TKF92Params,
  edgePeel?: ContentKeyedEdgePeel,
  splitU?: number
): Promise<[SmideStatePath, History, Real, Real]> {
  const seqm = (edgePeel !== undefined && splitU !== undefined)
    ? midpointColumnPSWMForSplitFromPeel(edgePeel, m, hm, splitU, params.sub)
    : logHistoryRootPSWM(hm, m, params.sub);
  const seqx = logHistoryRootPSWM(hx, x, params.sub);
  if (__ALIGN_PSWM_DBG.on) __ALIGN_PSWM_DBG.onSeqm?.(hm, m, seqm, hx, x, seqx); // task #36 PSWM isolation
  const jointHMM = new TKF92JointPairHMM(params, lmx);
  const forwardMatrix = await makeSmideForwardAsync(jointHMM, seqm, seqx, guidepair, K, envcoords);
  // #22: on the GPU linear-space backing the true sampler is async (it awaits GPU
  // strip read-backs); prefer it so the proposal density pairs bit-for-bit with
  // logAlignNodesProb's scoreAsync (DB-exact).  Other backings use the sync
  // traceback (full-matrix or CPU linear-space).
  const { path: statePath, logProb } = forwardMatrix.sampleAsync
    ? await forwardMatrix.sampleAsync(rng)
    : forwardMatrix.traceback(rng);
  // #gibbsspr — the alignment-MARGINAL likelihood of x's attachment to m (the
  // Forward total, summed over all m–x alignments), read before the matrix is
  // freed.  Threaded out as the 4th return value so the marginal GibbsSPR scorer
  // (\secref{gibbsspr}) can weight reattachment candidates by the marginal rather
  // than a sampled-alignment estimate.  Unused by every other caller (which bind
  // it as `_logFwdMarginal`).
  const logFwdMarginal = forwardMatrix.getLogForward();
  forwardMatrix.free?.();  // release WASM matrix promptly (hot loop) — see SmideForwardLike.free
  const alignment = StatePathToPairAlign(jointHMM, statePath);
  const updatedHistory = AddBranch(m, x, hm, hx, lmx, alignment);
  return [statePath, updatedHistory, logProb, logFwdMarginal];
}

/** `logAlignNodesProb` — see `AlignNodes` for the
 *  rationale.  Identical semantics; awaits the Forward DP build. */
export async function logAlignNodesProb(
  m: Node,
  x: Node,
  history: History,
  phi_mx: SmideStatePath,
  guidepair: PairwiseAlignment,
  K: Integer,
  envcoords: PairwiseEnvelopeCoordinates,
  params: TKF92Params,
  edgePeel?: ContentKeyedEdgePeel,
  splitU?: number
): Promise<Real> {
  const [history_m, history_x, l_mx, _a] = DeleteBranch(m, x, history);
  void _a;
  const seqm = (edgePeel !== undefined && splitU !== undefined)
    ? midpointColumnPSWMForSplitFromPeel(edgePeel, m, history_m, splitU, params.sub)
    : logHistoryRootPSWM(history_m, m, params.sub);
  const seqx = logHistoryRootPSWM(history_x, x, params.sub);
  const jointHMM = new TKF92JointPairHMM(params, l_mx);
  // Envelope-membership guard.  The spec (\secref{fwdtrace} / main.tex L1775-1777)
  // requires the scored density to be 0 for "a path the sampler cannot produce" —
  // i.e. a path that leaves the envelope $V$.  This algorithm is written as the bare
  // $\pathprob/\forwardlikelihood$ (\alignnodesprob, L2955-2957), which silently
  // ASSUMES $\statepath \in V$; for a matched-reverse path that exits a *confining*
  // envelope (local env-coords OR finite band) it instead returns weight > Z_box (a
  // positive, over-stated log-density — probability > 1), breaking detailed balance.
  // Returning $-\infty$ (density 0) makes the whole-matrix scorer meet the spec and
  // match the linear-space cut-replay (L1770-1788), which yields 0 naturally on a
  // zero-mass cell.  No-op for the full envelope (every path is in-box), so every
  // realign move that routes its reverse density through this function is covered.
  if (envcoords !== null || K !== Infinity) {
    const Venv = MakeEnvelope(seqm.length, seqx.length, jointHMM, guidepair, K, envcoords);
    let gx = 0, gy = 0;
    for (const st of phi_mx) {
      if (st === SmideStateIndex.SmideStateM) { gx++; gy++; }
      else if (st === SmideStateIndex.SmideStateI) { gy++; }
      else if (st === SmideStateIndex.SmideStateD) { gx++; }
      else continue;  // S / E sentinels carry no cell
      if (!Venv.visits(gx, gy, st)) return -Infinity;
    }
  }
  // scalarOnly: this function reads ONLY getLogF(Lx,Ly,E) (the normaliser),
  // never an interior cell or a traceback — so the WGSL path can skip the
  // multi-MB full-matrix readback and fetch just the 3-float final cell.
  const forwardMatrix = await makeSmideForwardAsync(jointHMM, seqm, seqx, guidepair, K, envcoords, undefined /* memoryBudget default */, true /* scalarOnly */);
  // #22: on the GPU linear-space backing, score via the reverse-cut replay over
  // the SAME f32 strips the sampler used — scoreAsync(π) === the sampler's logProb
  // for π to the last bit (Q_used == Q_actual), so the MH proposal stays
  // detailed-balance-exact.  The f64 full-matrix formula below would be a
  // DIFFERENT number (f32-vs-f64) and silently break DB on the GPU path.
  if (forwardMatrix.scoreAsync) {
    const result = await forwardMatrix.scoreAsync(phi_mx);
    forwardMatrix.free?.();
    if (Number.isNaN(result)) {
      throw new Error(`logAlignNodesProb (GPU linspace) returned NaN; ${m}->${x}, l_mx=${l_mx}`);
    }
    return result;
  }
  const logTransProb = logPathTransProb(jointHMM, phi_mx);
  const alphabetSize = jointHMM.getAlphabet().length;
  const logEmit = jointHMM.getLogEmissionFunction();
  const logSub: Real[][] = Array.from({ length: alphabetSize }, (_, i) =>
    Array.from({ length: alphabetSize }, (_, j) => logEmit(SmideStateIndex.SmideStateM, i, j)));
  const logDel: Real[] = Array.from({ length: alphabetSize }, (_, i) => logEmit(SmideStateIndex.SmideStateD, i, null));
  const logIns: Real[] = Array.from({ length: alphabetSize }, (_, j) => logEmit(SmideStateIndex.SmideStateI, null, j));
  // Profile-level odds (premultiply by substitution matrix; per-cell E_D/E_I);
  // mirrors SmideForwardMatrix and the sync logAlignNodesProb exactly.
  const indices = Array.from({ length: alphabetSize }, (_, i) => i);
  const xOdds = seqm.map((xi) => indices.map((j) =>
    logSumExp(indices.map((k) => xi[k] + logSub[k][j]))));
  const logExD = seqm.map((xi) => logSumExp(xi.map((xik, k) => xik + logDel[k])));
  const logEyI = seqx.map((yj) => logSumExp(yj.map((yjk, k) => yjk + logIns[k])));
  let logOddsEmit = 0;
  let ix = 0, iy = 0;
  for (const state of phi_mx) {
    if (state === SmideStateIndex.SmideStateM) {
      logOddsEmit += logSumExp(indices.map((k) => xOdds[ix][k] + seqx[iy][k])) - logExD[ix] - logEyI[iy];
      ix++; iy++;
    } else if (state === SmideStateIndex.SmideStateI) {
      iy++;
    } else if (state === SmideStateIndex.SmideStateD) {
      ix++;
    }
  }
  const internalLogForward = forwardMatrix.getLogF(seqm.length, seqx.length, SmideStateIndex.SmideStateE);
  forwardMatrix.free?.();  // release WASM matrix promptly (hot loop) — see SmideForwardLike.free
  // safeLogSub (as in logSampledPathsProb): a degenerate hot-rung alignment whose path
  // density AND the internal Forward both underflow to log −∞ yields −∞ (clean M-H
  // reject), not (−∞)−(−∞)=NaN; a genuine NaN summand still surfaces at the guard below.
  const result = safeLogSub(logTransProb + logOddsEmit, internalLogForward);
  if (Number.isNaN(result)) {
    throw new Error(`logAlignNodesProb returned NaN; ${m}->${x}, l_mx=${l_mx}`);
  }
  return result;
}

/**
 * Type definition for target log-likelihood functions.
 * 
 * This type represents a function that computes the log-likelihood of
 * an evolutionary history under a specific model. It's used as the target
 * distribution for MCMC sampling.
 */
export type TargetLogLikelihood = (history: History) => Promise<Real>;

/**
 * A pluggable FINAL-TARGET likelihood (#145B).  The MCMC PROPOSAL always uses
 * the cheap base TKF92 model; the accept/reject uses the pluggable target, so
 * every move's Hastings ratio carries the extra (π* / π_base) factor
 * automatically (no separate multiplier — the kernels evaluate π* directly).
 *
 * Default = NONE ⇒ the target IS plain TKF92 (`makeTargetLogLikelihood`
 * delegates to the TKF computation, bit-identical to the legacy
 * `makeTKFLogLikelihood`).  Future targets include phylo-HMM models (e.g.
 * mixdom): some rescore only substitutions (column-cacheable), some rescore
 * substitutions AND indels (not cacheable), and not all are point-substitution.
 *
 * **Entry-point guidance (R1).** For a NEW target-likelihood plugin, prefer a
 * {@link import('./priors').LogTargetTerm} carrying `likelihoodFactorOverrides`
 * — build one with {@link import('./priors').factorOverrideTerm} (fixed-param
 * case) or declare `stateSchema`/`operators` if it also samples its own
 * parameters.  That is the blessed surface; it composes with prior terms, owned
 * state, and operators uniformly.  `PluggableFinalTarget` is a higher-level
 * convenience that *compiles to* such a term (via
 * {@link finalTargetToFactorOverrides}); reach for it when you want its
 * `columnLogProb` + `perColumnCacheable` column-loop helper (the #35 per-column
 * memo), which the bare factor-override path lacks.  (The pluggable path is fully
 * wired as of #146/#157 — the earlier "throws until Stage 3" note is obsolete.)
 */
export interface PluggableFinalTarget {
  /** Stable id for logs / cache namespacing / errors. */
  readonly name: string;

  // ---- Substitution-side override (OPTIONAL; omit ⇒ base TKF92 substitution) ----
  /** Untempered substitution-side log-L.  Provide this, OR (`columnLogProb` +
   *  `perColumnCacheable`).  Same `(history, params, extra)` shape as the F5.5
   *  'substitution-felsenstein' override; the caller applies 1/T_sub outside. */
  substitutionLogL?(history: History, params: TKF92Params, extra: Map<string, any>): Promise<Real>;
  /** Untempered PER-COLUMN substitution log-prob.  REQUIRED iff
   *  `perColumnCacheable`; the runner drives the column loop + the #35 cross-eval
   *  memo (namespaced by `name`; keyed by sub-model + tree + branches + the
   *  column's leaf-residue pattern), calling this only on cache misses.  MUST be
   *  PURE in (sub-model, tree, branches, leaf-residue pattern) — in particular it
   *  must NOT depend on any owned mutable slot (the memo key omits `extra`, so a
   *  state-dependent `columnLogProb` would serve stale values; use the wholesale
   *  `substitutionLogL` instead in that case). */
  columnLogProb?(history: History, params: TKF92Params, col: MSAColumn): Real;
  /** True ⇒ the substitution override is column-factorizable (point-substitution)
   *  so the #35 per-column memo wraps `columnLogProb`.  Requires `columnLogProb`. */
  readonly perColumnCacheable?: boolean;

  // ---- Indel-side override (OPTIONAL, INDEPENDENT of the substitution half) ----
  /** Untempered indel-side log-L.  Present ⇒ the ENTIRE base indel block (per-branch
   *  `logPairAlignGapProb` + the degree-correction marginal-length terms) is
   *  bypassed and this value is used instead (×1/T_indel applied outside).  The
   *  plugin has FULL control: it may run its own pair-HMM (any number of states),
   *  walk the MSA gaps directly, etc. — it is NOT fed into the 2F1 / SMIDE path.
   *  It is also fully RESPONSIBLE for any normalisation / length terms its model
   *  needs to be a proper likelihood over histories. */
  indelLogL?(history: History, params: TKF92Params, extra: Map<string, any>): Promise<Real>;

  // ---- Optional OWNED STATE + operators + prior (F5.5 LogTargetTerm payload) ----
  // When present, these are forwarded verbatim into the synthetic LogTargetTerm
  // that realises this target (see `finalTargetTerm` in mcmc-runner.ts), so the
  // runner initialises the slots, sums the prior, and dispatches the operators —
  // and the live `extra` is threaded into `substitutionLogL`/`indelLogL` (via
  // `TargetConfig.boundExtra`) so the override can READ its owned slots.
  /** Canonical/private slots this target owns. */
  readonly stateSchema?: { slotName: string; kind: string }[];
  /** Initial values for the owned slots (drawn from the target's own prior). */
  sampleInitial?(rng: RandomNumberGenerator, partial: ChainState): Map<string, StateSlot>;
  /** Moves on the owned slots (each carries its own `weight` + optional `adapt`). */
  operators?: Operator[];
  /** Prior log-density over the owned slots (added to the target).  Default 0. */
  logProb?(state: ChainState): Real;
  /** Tree-constraints the target requires (rarely needed).  Default none. */
  readonly requiredConstraints?: Partial<TreeConstraints>;
}

/**
 * Per-chain TARGET configuration for {@link makeTargetLogLikelihood}.  Built
 * ONCE at chain start and threaded to every move (unlike `params`, which is
 * rebound per iteration by `tkf92ParamsFromState`).  Undefined / empty ⇒ plain
 * TKF92.
 */
export interface TargetConfig {
  /** Pluggable final target; absent ⇒ the target is base TKF92. */
  finalTarget?: PluggableFinalTarget;
  /** F5.5 likelihood-factor overrides ('substitution-felsenstein' / 'indel-pairhmm'). */
  factorOverrides?: Map<string, (h: History, p: unknown, extra: Map<string, any>) => Promise<Real>>;
  /** #157: the live chain `ChainState.extra` to pass to the factor overrides, so a
   *  target that owns extra state can READ its slots when scoring a history.  The
   *  runner BINDS this per iteration — `currentExtra` for the current-state /
   *  history-move evaluations (owned state constant within those moves), and the
   *  PROPOSED extra for an owned-state operator's proposed evaluation.  Absent ⇒
   *  the overrides receive an empty Map (back-compat; base TKF92 ignores it). */
  boundExtra?: Map<string, StateSlot>;
}

/** #145B Stage 3b: a column-memoised substitution override for a
 *  `substitutionOnly && perColumnCacheable` target.  Drives the per-column loop
 *  against the #35 cross-eval memo (ts/cache/column-memo), namespaced by the
 *  target name so its values never collide with the base TKF column memo, and
 *  keyed by (sub-model, tree, branches, column residue pattern) — so an
 *  alignment move at fixed tree reuses every unchanged column.  The memo is a
 *  validated pure memoization, so it is always on. */
function makeColumnCachedSubOverride(
  t: PluggableFinalTarget,
): (h: History, p: unknown, extra: Map<string, any>) => Promise<Real> {
  const columnLogProb = t.columnLogProb!;
  return async (history: History, p: unknown, _extra: Map<string, any>): Promise<Real> => {
    const params = p as TKF92Params;
    const msa = BuildMSA(history);
    const nodes = Array.from(GetTreeNodes(history.tree));
    const root = canonicalRootOf(nodes);   // stable content-determined root (resume-safe)
    let maxNode = 0;
    for (const n of nodes) if (n > maxNode) maxNode = n;
    const ctx = `ft:${t.name}|` + columnMemoContextHashFor(params.sub, history.tree, history.branchLength, root);
    const memo = columnMemoInner(ctx);
    const scratch = new Uint8Array(maxNode + 1);
    let sum = 0;
    for (const col of msa) {
      const key = columnLeafKeyPacked(col, history.seqs, scratch);
      let v = memo.get(key);
      if (v === undefined) {
        v = columnLogProb(history, params, col);
        memo.set(key, v);
        recordColumnMemoMiss();
      } else {
        recordColumnMemoHit();
      }
      sum += v;
    }
    boundColumnMemo(memo);
    return sum;
  };
}

/** #145B/#157: realise a {@link PluggableFinalTarget} as the F5.5 likelihood-factor
 *  override map that {@link makeTargetLogLikelihood} already consumes.  The
 *  substitution and indel halves are INDEPENDENT: each is overridden iff the
 *  target supplies it.  Substitution ⇒ wholesale `substitutionLogL`, or
 *  column-memoised `columnLogProb` when `perColumnCacheable`.  Indel ⇒ wholesale
 *  `indelLogL` (replaces the entire base indel block).  At least one half must be
 *  overridden (else the target is a no-op — express a pure prior/operator add-on
 *  as a `priorTerm`, not a `finalTarget`). */
export function finalTargetToFactorOverrides(
  t: PluggableFinalTarget,
): Map<string, (h: History, p: unknown, extra: Map<string, any>) => Promise<Real>> {
  const m = new Map<string, (h: History, p: unknown, extra: Map<string, any>) => Promise<Real>>();
  // --- substitution half (optional, independent) ---
  if (t.perColumnCacheable) {
    if (t.columnLogProb === undefined) {
      throw new Error(`PluggableFinalTarget '${t.name}': perColumnCacheable requires a columnLogProb.`);
    }
    m.set('substitution-felsenstein', makeColumnCachedSubOverride(t));
  } else if (t.substitutionLogL !== undefined) {
    const subLogL = t.substitutionLogL;
    m.set('substitution-felsenstein', (h, p, extra) => subLogL(h, p as TKF92Params, extra));
  } else if (t.columnLogProb !== undefined) {
    // columnLogProb supplied without perColumnCacheable ⇒ wholesale sum, no memo.
    const columnLogProb = t.columnLogProb;
    m.set('substitution-felsenstein', async (h, p, _extra) => {
      const params = p as TKF92Params;
      let s = 0;
      for (const col of BuildMSA(h)) s += columnLogProb(h, params, col);
      return s;
    });
  }
  // --- indel half (optional, independent) ---
  if (t.indelLogL !== undefined) {
    const indelLogL = t.indelLogL;
    m.set('indel-pairhmm', (h, p, extra) => indelLogL(h, p as TKF92Params, extra));
  }
  // --- a finalTarget must override at least one likelihood factor ---
  if (m.size === 0) {
    throw new Error(`PluggableFinalTarget '${t.name}': must override at least one of the substitution `
      + `(substitutionLogL / columnLogProb) or indel (indelLogL) factors.`);
  }
  return m;
}

/**
 * `makeTargetLogLikelihood(params, config?)` — the project's single target-
 * likelihood factory.  Delegates to TKF92 by default (`config` absent or
 * carrying no `finalTarget`); a `config.finalTarget` selects a pluggable target
 * (#145B, Stage 3).  Routes the Felsenstein column-sum step through
 * `felsensteinMSALogLikelihoodAsync` (WASM today, WGSL in a future
 * `ts/webgpu/dispatchers/felsenstein.ts`).  Pair-HMM and degree-correction terms
 * stay on the CPU (cheap relative to the Felsenstein sum).
 *
 * Factory (not a per-chain singleton) because the target depends on `params`,
 * which vary per iteration (parameter-sampling moves rebind via
 * `tkf92ParamsFromState`); re-creation is O(1) (memoised cache-key lookups over
 * module-scoped caches).  `config` is the per-chain-fixed half.
 */
/** The likelihood-factor names {@link makeTargetLogLikelihood} actually CONSUMES.
 *  A term may override exactly these; an override registered for any other name is
 *  silently dead and is rejected by `validateLikelihoodOverrideOwnership`.  Keep
 *  in sync with the factor lookups in this file (substitution-felsenstein /
 *  indel-pairhmm / coupling-excess / trait-ctmc).
 *
 *  `trait-ctmc` (F3.6) is an ADDITIVE data-likelihood factor (the Lemey discrete-trait
 *  phylogeography factor), summed into the likelihood and tempered on its own `'trait'` axis
 *  (falling back to the model-wide `temperature`), so under MC³ it is tempered like the rest of the
 *  data rather than treated as an untempered prior — unlike the tree prior, which is genuinely a
 *  prior and uses the additive-`logProb` + `ownsTreePrior` seam, NOT this registry. */
export const KNOWN_LIKELIHOOD_FACTORS: ReadonlySet<string> = new Set([
    'substitution-felsenstein', 'indel-pairhmm', 'coupling-excess', 'trait-ctmc',
]);

export function makeTargetLogLikelihood(
  params: TKF92Params,
  config?: TargetConfig,
): TargetLogLikelihood {
  // #145B: a pluggable finalTarget is realised as F5.5 likelihood-factor
  // overrides ('substitution-felsenstein' [+ 'indel-pairhmm']); everything else
  // in the TKF computation is unchanged, so the per-move Hastings ratio carries
  // exactly the π*/π_base correction.  No finalTarget ⇒ config.factorOverrides
  // (or none) ⇒ base TKF92, bit-identical.
  const factorOverrides = config?.finalTarget
    ? finalTargetToFactorOverrides(config.finalTarget)
    : config?.factorOverrides;
  // F5.10 v2.3 persistent branch-exponential cache.  The branch-matrix
  // exponentials `exp(Q·ℓ_b)` dominate per-eval cost for protein/codon-sized
  // alphabets — measured 222ms / 8 calls on protein L=16, vs ~37ms for the
  // Felsenstein column kernel itself.
  //
  // Keyed two-level: paramsHash(Q) OUTER → branch LENGTH ℓ INNER.  `exp(Q·ℓ)` is
  // a pure function of `(Q, ℓ)`; paramsHash folds in the rate matrix AND π, and
  // a length carries no node ids — so the key is complete, node-id-free, and
  // root-free.  The cache lives in module scope (ts/cache/felsenstein-cache.ts)
  // so it SURVIVES the runner's fresh-per-eval closures (mcmc-runner.ts
  // evalLL).  `params` is fixed for this closure, so we resolve the outer key
  // ONCE here and hand the per-branch loop its inner length→matrix map directly.
  //
  // This supersedes the v2.1 cache that keyed the WHOLE prefels object by a
  // canonical tree hash: that value is node-id-keyed and root-ORIENTED, so
  // same-tree/different-root collisions reused a mis-oriented scaffold →
  // silently wrong likelihoods (it even corrupted the branch-length-migration
  // golden trace; see ts/__tests__/prefels-cache-consistency.test.ts and
  // ts/__tests__/branch-length-migration-bit-identical.test.ts).  Here only the
  // ID-free exponentials are cached and the cheap O(N) ID-keyed scaffolding is
  // rebuilt every call, so there is no node-id-bearing value to mis-retrieve and
  // no validate-on-hit.  This exp cache is a validated pure memoization (a hit
  // returns the identical value a miss would compute), so it is always on.
  const branchExpCache: BranchExpCache | undefined = branchExpInner(memoParamsKey(params.sub));
  return async (history: History): Promise<Real> => {
    // logSub / logIndel / logTrait are accumulated in SEPARATE canonical-order sums and combined
    // as `logSub + logIndel + logTrait` at the very end.  This is BIT-IDENTICAL to
    // `computeLogSub + computeLogIndel` (which the Rust engine's `engine_likelihood` matches) at
    // T=1.  A single INTERLEAVED accumulator (the pre-2026-09-26 form) mixed indel and substitution
    // terms into one running total whose summation ASSOCIATION differed from `computeLogSub +
    // computeLogIndel` by ~1e-14 on evolved histories — the align/topology/treeScale chain-logHR
    // floor (all move targets flow through this evalLL).  Separating the two sums removes it AND
    // the within-TS inconsistency (evalLL had disagreed with computeLogSub+computeLogIndel).
    let logIndel = 0;
    // #145B: indel side.  A pluggable target with scope substitution+indel
    // overrides the whole pair-HMM + marginal-length block; it returns the
    // UNTEMPERED indel log-L and we apply 1/T_indel outside (same convention as
    // the substitution override below).  Otherwise the base TKF92 indel terms.
    //
    // ⚠ TEMPERING DIVERGENCE (intentional; documented; do NOT "fix" by unifying).
    // An indel-pairhmm OVERRIDE is tempered RESULT-LEVEL here: `(1/T_indel)·logP`,
    // i.e. the power posterior `P_indel^{1/T}`.  The BASE TKF92 path (the else
    // branch below) instead tempers the pair-HMM PER TRANSITION (each τ_ij^{1/T}
    // inside `TKF92JointPairHMM`, summed over paths — NOT a clean power of the gap
    // probability) and its marginal-length term result-level.  The two AGREE
    // exactly at T=1 (the cold/target rung); they differ only in the SHAPE of hot
    // replica rungs.  Result-level is the standard power posterior and is what the
    // MC³ swap criterion assumes (untempered energies × Δβ), so override-based
    // indel factors (e.g. MixFrag, `ts/substmodels/mixfrag.ts`) are the
    // swap-consistent ones; base TKF92's per-transition scheme is the bespoke
    // EvolMoves choice (diffuses alignments on hot rungs, at the cost of the
    // length-inflation runaway that needed length caps).  See
    // `memory/mixfrag-indel-scoring.md` and CLAUDE.md "Conventions".
    // F1.7 Electric Monk (the "take-the-alignment-on-faith" fixed-alignment profile):
    // its `electricMonkIndelTarget` registers an `indel-pairhmm` override returning a
    // CONSTANT 0, so it flows through the override branch below — the base TKF92
    // per-branch `TKF92JointPairHMM` + gap + marginal-length block is never BUILT (its
    // cost vanishes) and the target reduces to the pure substitution factor.
    {
      const indelOverride = factorOverrides?.get('indel-pairhmm');
      if (indelOverride !== undefined) {
        const T_ind = getTempIndel(params);
        const invT_indel = T_ind === 1 ? 1 : 1 / T_ind;
        logIndel += invT_indel * await indelOverride(history, params, config?.boundExtra ?? new Map());
        if (Number.isNaN(logIndel)) {
          throw new Error(`makeTargetLogLikelihood indel-pairhmm override returned NaN for a history with ${[...history.tree].length} branches`);
        }
      } else {
        // CANONICAL branch-key order (content-derived, resume-safe, tier-matched) — the SAME sort as
        // computeLogIndel; NOT the `pairwise` Map's insertion order (build-history-dependent, and it
        // diverges from the Rust engine's canonical order).
        const branchesSorted = [...history.pairwise.keys()].sort((a, b) => a - b);
        for (const branch of branchesSorted) {
          const [m, n] = parseBranch(branch);
          const alignment = history.pairwise.get(m, n)!;
          // transitionsOnly: logPairAlignGapProb reads only the transition matrix
          // (gap probs); skip the substitution emission build (exp_Qt → logMatch),
          // the per-branch bottleneck for site-class mixtures (C60: ~30 ms/branch).
          const jointHMM = new TKF92JointPairHMM(params, history.branchLength.get(branch)!, true);
          const seqLen_m = history.seqLen.get(m)!;
          const seqLen_n = history.seqLen.get(n)!;
          logIndel += logPairAlignGapProb(jointHMM, alignment, seqLen_m, seqLen_n);
        }
        const T_indel = getTempIndel(params);
        // CANONICAL node-id order (same rationale) for the marginal-length correction sum.
        const nodesSorted = [...GetTreeNodes(history.tree)].sort((a, b) => a - b);
        for (const n of nodesSorted) {
          const deg = degree(n, history.tree);
          if (deg <= 1) continue;
          logIndel -= (deg - 1) * tkf92MarginalLengthLogProb(
            history.seqLen.get(n)!, params.indel, T_indel,
          );
        }
      }
    }
    // Substitution + trait accumulate in their OWN sums; combined with logIndel at the end.
    let logSub = 0;
    let logTrait = 0;
    const msa = BuildMSA(history);
    const nodes = Array.from(GetTreeNodes(history.tree));
    const rootNode = canonicalRootOf(nodes);   // stable content-determined root (was Set-order-dependent nodes[last] — resume-unsafe)
    // Always rebuild the (cheap, ID-keyed) scaffolding against the live tree;
    // the (expensive, ID-free) branch exponentials come from the persistent
    // length-keyed `branchExpCache` resolved above.  Bit-identical to cache-off.
    const prefels = precomputeFelsensteinParams(
      params.sub, history.branchLength, history.tree, rootNode, branchExpCache,
    );
    if (branchExpCache !== undefined) {
      boundBranchExp(branchExpCache, params.sub.getSize(), params.sub.getConnectedComponents().length);
    }
    const T_sub = getTempSub(params);
    const invT_sub = T_sub === 1 ? 1 : 1 / T_sub;
    // ⛔ `invT_sub === 0` (i.e. `T_sub = ∞`, reachable from `betaPower = 0`) must NOT be applied as
    //    a multiply: `0 · (−∞)` is NaN, and a substitution log-likelihood CAN be −∞ (a column the
    //    model gives zero mass).  `p_sub^0 = 1 ⇒ log = 0` is the value wanted, for every p_sub
    //    including 0 — and it is exactly what the old `betaPower === 0 ⇒ 0` branch produced, so
    //    this preserves that behaviour for the substitution half while leaving the indel half live.
    // F3.6: the discrete-trait phylogeography factor (Lemey trait CTMC).  An ADDITIVE data factor,
    // independent of substitution/indel, so add it up front (it is then included in BOTH the
    // override early-return below and the default path).  Tempered on the `'trait'` axis, falling
    // back to the model-wide `temperature` ⇒ tempered like the rest of the data under MC³.  The
    // override returns the UNTEMPERED trait log-likelihood; 1/T is applied here.
    const traitOverride = factorOverrides?.get('trait-ctmc');
    if (traitOverride !== undefined) {
      const T_trait = params.temperatures?.get('trait') ?? params.temperature ?? 1;
      const invT_trait = T_trait === 1 ? 1 : 1 / T_trait;
      logTrait += invT_trait * await traitOverride(history, params, config?.boundExtra ?? new Map());
    }
    // F5.5 framework extension C (likelihood-factor override registry):
    // if a term has registered an override for the substitution
    // Felsenstein factor, call it instead of the default per-column
    // sum.  The override receives `(history, params, extra)` and must
    // return the UNTEMPERED substitution-side log-likelihood; we apply
    // `invT_sub` here on the outside, same as the default paths below.
    // #157: the live chain `extra` is threaded in via `config.boundExtra` (the
    // runner binds it per iteration — current vs proposed), so an override owning
    // extra state can read its slots; absent ⇒ an empty Map (back-compat).
    // F2.5b DP-7: the coupling-side temperature.  The 'substitution-felsenstein'
    // override returns the FULL coupling-aware value (f_sub + Σ Δ_coup), tempered
    // by 1/T_sub.  When a 'coupling-excess' override (= Σ Δ_coup) is also present,
    // we apply the CORRECTION (1/T_coup − 1/T_sub)·Σ Δ_coup so the net is
    // f_sub/T_sub + Σ Δ_coup/T_coup (`\secref{tkfdp-tempering}`).  At T_coup = T_sub
    // (and in particular T_coup = 1 = T_sub, the cold chain) the correction is 0,
    // so this is bit-identical to the pre-DP-7 path.  The CRP partition prior is
    // UNTEMPERED (Amendment 3): it sits on the prior path's 'default' axis (T=1) and
    // is NOT part of f_coup, so neither here nor there is anything about it tempered.
    const coupOverride = factorOverrides?.get('coupling-excess');
    const subOverride = factorOverrides?.get('substitution-felsenstein');
    if (subOverride !== undefined || coupOverride !== undefined) {
      const extraArg = config?.boundExtra ?? new Map();
      if (subOverride !== undefined) {
        logSub += temperSubLogL(invT_sub, await subOverride(history, params, extraArg));
      } else {
        // Defensive: a coupling-excess override without a sub override would mean
        // the base substitution factor was not overridden — score it the default way.
        logSub += temperSubLogL(invT_sub, await felsensteinMSALogLikelihoodAsync(history, params.sub, rootNode, msa, prefels));
      }
      if (coupOverride !== undefined) {
        const T_coup = getTempCoup(params);
        const invT_coup = T_coup === 1 ? 1 : 1 / T_coup;
        if (invT_coup !== invT_sub) {
          logSub += (invT_coup - invT_sub) * await coupOverride(history, params, extraArg);
        }
      }
      const total = logSub + logIndel + logTrait;
      if (Number.isNaN(total)) {
        throw new Error(`makeTKFLogLikelihood substitution-felsenstein/coupling-excess override returned NaN for a history with ${[...history.tree].length} branches`);
      }
      return total;
    }
    // FBD sampled ancestors (`\secref{fbdsa}`): a degree-2 observed-internal node
    // is peeled as `(observed emission) × (peel from descendant)`.  The TS
    // `ColumnLogProb` path keys "observed" off `seqs` membership (via
    // `ColumnResidues`), so it handles it generically; the WASM/WGSL kernel is
    // not validated for observed-internal nodes, so route SA-carrying histories
    // to TS (WASM parity is preserved for every ordinary — no-SA — history, where
    // `observedInternalNodes` is empty and this condition is byte-identical).
    const hasObservedInternal = observedInternalNodes(history).size > 0;
    if (getBackend() === 'ts' || hasObservedInternal) {
      // F5.10 v1 intra-eval column cache (TS path).  Two columns with the
      // same residue + coordinate pattern produce identical Felsenstein
      // column logProbs (tree + params are fixed within a single evalLL
      // call), so a content-addressed lookup avoids the per-column DP
      // cost for duplicates.  Useful on conserved-region-rich alignments.
      // Cross-evaluation caching (across iterations) is the v2 follow-on
      // gated by MCMCConfig.useColumnCache.  This cache is validated pure
      // memoization (a hit returns the identical value a miss would compute),
      // so it is always on.
      const { ColumnCache } = await import('./cache/column-cache');
      const { columnLeafKeyPacked } = await import('./cache/canonical-hash');
      const colCache = new ColumnCache<Real>(msa.length);
      // Cache key is the cheap lossless packing (#98) of the column's
      // (present-node set, residues): column POSITION in the MSA is irrelevant
      // to the Felsenstein column likelihood, but the present-node set is NOT
      // (ColumnLogProb peels over it), so the key encodes both — two columns hit
      // the cache only when their ColumnLogProb is provably bit-identical (same
      // residues AND same present-node set), the typical regime for conserved
      // sites.  (A residues-only key wrongly deduped same-residue columns with
      // different present-node sets to a ~1-ULP-different value — the Class-A
      // DNA-4 target-logSub residual; rust-port-residual-elimination-2026-09-27.md.)
      // ColumnResidues is built only on a miss (the DP needs it; the key does not).
      const scratch = new Uint8Array(prefels.maxNode + 1);
      for (const col of msa) {
        const key = columnLeafKeyPacked(col, history.seqs, scratch);
        let v = colCache.lookup(key);
        if (v === undefined) {
          v = ColumnLogProb(ColumnResidues(col, history.seqs), col, history.tree, prefels, rootNode);
          colCache.store(key, v);
        }
        logSub += temperSubLogL(invT_sub, v);
      }
    } else {
      logSub += temperSubLogL(invT_sub, await felsensteinMSALogLikelihoodAsync(history, params.sub, rootNode, msa, prefels));
    }
    // Combine the SEPARATE sums as (logSub + logIndel + logTrait).  At T=1, no override, no trait
    // this is EXACTLY computeLogSub + computeLogIndel (same canonical orders, same 2-term association)
    // ⇒ bit-identical to the Rust engine's engine_likelihood.
    const total = logSub + logIndel + logTrait;
    if (Number.isNaN(total)) {
      throw new Error(`makeTKFLogLikelihood returned NaN for a history with ${[...history.tree].length} branches`);
    }
    return total;
  };
}

/**
 * @deprecated Use {@link makeTargetLogLikelihood}.  Retained as a thin alias so
 * the ~200 existing call sites (incl. experiment scripts not in CI) keep working
 * during the #145B rename; new code should call `makeTargetLogLikelihood`.  The
 * old optional second arg was a bare `factorOverrides` Map; pass it as
 * `{ factorOverrides }` to the new signature instead.
 */
export const makeTKFLogLikelihood = makeTargetLogLikelihood;

/**
 * Decomposes the TKF92 log-likelihood into its untempered indel and
 * substitution components, evaluated at history `h`.
 *
 *   logIndel = Σ_branches log P(alignment_b | branch, indel params)
 *            − Σ_nodes (degree(n) − 1) · log marginalLength(L_n)
 *   logSub   = Σ_columns log ColumnProb(column | tree, branches, Q)
 *
 * Both are evaluated at T_sub = T_indel = 1 regardless of `params.temperature*`;
 * the caller (e.g. replica-MC³ swap criterion) is expected to combine them
 * with per-chain temperatures explicitly.
 *
 * Per LaTeX §"Tempered MCMC and replica exchange", the two components
 * are conditionally independent given the alignment, which justifies
 * separable tempering and a two-term swap criterion.
 */
/**
 * The TKF92 indel-likelihood component at T_indel = 1 (`\secref{likelihood}`):
 *
 *   logIndel = Σ_branches log P(alignment_b | branch, indel params)
 *            − Σ_nodes (degree(n) − 1) · log marginalLength(L_n)
 *
 * The indel half of {@link makeTKFLogLikelihoodComponents}, factored out so it
 * can be evaluated on its own.  `untempered` MUST already have its three
 * temperatures pinned to 1.
 */
export function computeLogIndel(history: History, untempered: TKF92Params): Real {
  let logIndel = 0;
  // CANONICAL branch-key order (content-derived, resume-safe, tier-matched) — NOT the
  // `pairwise` Map's insertion order, which is build-history-dependent (a latent
  // resume-safety defect) and differs from the Rust engine's FxHashMap iteration order,
  // making the order-dependent `logIndel` sum diverge by ~f64 round-off between tiers.
  // Sorting the packed BranchKey integers is deterministic + identical on both sides.
  const branches = [...history.pairwise.keys()].sort((a, b) => a - b);
  for (const branch of branches) {
    const [m, n] = parseBranch(branch);
    const alignment = history.pairwise.get(m, n)!;
    // transitionsOnly: gap probs need only the transition matrix (see the
    // matching note in makeTKFLogLikelihood) — skip the emission build.
    const jointHMM = new TKF92JointPairHMM(untempered, history.branchLength.get(branch)!, true);
    const seqLen_m = history.seqLen.get(m)!;
    const seqLen_n = history.seqLen.get(n)!;
    logIndel += logPairAlignGapProb(jointHMM, alignment, seqLen_m, seqLen_n);
  }
  // CANONICAL node-id order (same rationale) for the marginal-length correction sum.
  const nodes = [...GetTreeNodes(history.tree)].sort((a, b) => a - b);
  for (const n of nodes) {
    const deg = degree(n, history.tree);
    if (deg <= 1) continue;
    logIndel -= (deg - 1) * tkf92MarginalLengthLogProb(
      history.seqLen.get(n)!, untempered.indel, 1,
    );
  }
  return logIndel;
}

export function makeTKFLogLikelihoodComponents(
  params: TKF92Params,
): (history: History) => { logIndel: Real, logSub: Real } {
  // Force both temperatures to 1 for component evaluation.
  const untempered: TKF92Params = {
    ...params,
    temperature: 1,
    temperatureSub: 1,
    temperatureIndel: 1,
  };
  return (history: History): { logIndel: Real, logSub: Real } => {
    const logIndel = computeLogIndel(history, untempered);
    const logSub = computeLogSub(history, untempered.sub);
    return { logIndel, logSub };
  };
}

/**
 * The substitution-side log-likelihood at T_sub = 1 for an arbitrary rate matrix:
 *
 *   logSub = Σ_columns log ColumnProb(column | tree, branches, Q)
 *
 * Factored out of {@link makeTKFLogLikelihoodComponents} so a plugin substitution
 * factor override that rebuilds `Q` from its own parameters (e.g. the Goldman–Yang
 * codon model, `ts/substmodels/goldman-yang.ts`, which rebuilds a 61-codon Q from
 * ω/κ) scores the SAME per-column Felsenstein sum the base target uses — one
 * implementation, no divergence.  For a REVERSIBLE `Q` the column likelihood is
 * root-independent (Felsenstein's pulley principle), so the root convention used
 * here does not affect the result.
 */
export function computeLogSub(history: History, sub: RateMatrix): Real {
  const msa = BuildMSA(history);
  const nodes = Array.from(GetTreeNodes(history.tree));
  const rootNode = canonicalRootOf(nodes);   // stable content-determined root (was Set-order-dependent nodes[last] — resume-unsafe)
  const prefels = precomputeFelsensteinParams(sub, history.branchLength, history.tree, rootNode);
  let logSub = 0;
  for (const col of msa)
    logSub += ColumnLogProb(ColumnResidues(col, history.seqs), col, history.tree, prefels, rootNode);
  return logSub;
}

/**
 * #145B/#147: the pluggable-target-aware analogue of
 * {@link makeTKFLogLikelihoodComponents}.  Returns the UNTEMPERED
 * `{ logIndel, logSub }` evaluated under the SAME final target the chain
 * actually samples (base TKF92 when `config` carries no override), so the
 * replica-MC³ swap criterion scores rungs against the distribution they sample
 * rather than against base TKF92.
 *
 * Override convention matches {@link makeTargetLogLikelihood}: a
 * `'substitution-felsenstein'` override supplies the substitution factor; an
 * `'indel-pairhmm'` override supplies `logIndel`; an absent override falls back to
 * the base TKF92 component (so a `substitutionOnly` target keeps the base indel
 * side, and the default config reproduces `makeTKFLogLikelihoodComponents` exactly).
 *
 * **F2.5b DP-7 (`\secref{tkfdp-tempering}`) — the THIRD component `logCoup`.**  The
 * cap-2 TKF-DP target separates the substitution-side override into f_sub (the
 * partition-independent class-marginal singleton-Felsenstein, \eqref{eq:tkfdp-fsub})
 * plus the coupling factor f_coup = Σ Δ_coup, the data-driven coupling excess
 * (\eqref{eq:tkfdp-fcoup}).  A `'coupling-excess'` override returns Σ Δ_coup; when
 * present this function reports
 *   - `logSub  = subOverride − coupExcess`  (= f_sub, the production substitution factor), and
 *   - `logCoup = coupExcess`                (= f_coup = Σ Δ_coup).
 * The CRP partition prior is NOT part of f_coup — Amendment 3 leaves it UNTEMPERED
 * (the term's `logProb`, on the swap's `'default'` axis), so it cancels from the swap.
 * Absent a coupling-excess override (base TKF92, MixFrag, HR, …) `logCoup = 0` and
 * `logSub` is the override/base value unchanged — bit-identical to the pre-DP-7 path.
 *
 * The overrides return UNTEMPERED values by contract and are temperature-independent,
 * so passing the T=1 params and reading the raw return is correct; the caller
 * (swap criterion) applies the per-rung temperatures itself.  Async because an
 * override may dispatch to WASM/GPU.
 */
export function makeTargetLogLikelihoodComponents(
  params: TKF92Params,
  config?: TargetConfig,
): (history: History) => Promise<{ logIndel: Real, logSub: Real, logCoup: Real }> {
  const untempered: TKF92Params = {
    ...params,
    temperature: 1,
    temperatureSub: 1,
    temperatureIndel: 1,
    temperatureCoup: 1,
  };
  const factorOverrides = config?.finalTarget
    ? finalTargetToFactorOverrides(config.finalTarget)
    : config?.factorOverrides;
  const indelOverride = factorOverrides?.get('indel-pairhmm');
  const subOverride = factorOverrides?.get('substitution-felsenstein');
  const coupOverride = factorOverrides?.get('coupling-excess');
  return async (history: History): Promise<{ logIndel: Real, logSub: Real, logCoup: Real }> => {
    const extraArg = config?.boundExtra ?? new Map();
    // F1.7 Electric Monk: the fixed-alignment/indel-off profile registers an
    // `indel-pairhmm` override returning 0, so `logIndel = 0` flows through the override
    // branch here (matching makeTargetLogLikelihood) with no bespoke config field.
    const logIndel = indelOverride !== undefined
      ? await indelOverride(history, untempered, extraArg)
      : computeLogIndel(history, untempered);
    let logSub: Real;
    if (subOverride !== undefined) {
      logSub = await subOverride(history, untempered, extraArg);
    } else {
      const msa = BuildMSA(history);
      const nodes = Array.from(GetTreeNodes(history.tree));
      const rootNode = canonicalRootOf(nodes);   // stable content-determined root (was Set-order-dependent nodes[last] — resume-unsafe)
      const prefels = precomputeFelsensteinParams(untempered.sub, history.branchLength, history.tree, rootNode);
      logSub = 0;
      for (const col of msa)
        logSub += ColumnLogProb(ColumnResidues(col, history.seqs), col, history.tree, prefels, rootNode);
    }
    // DP-7: peel the coupling excess out of `logSub` so it reports f_sub, and return
    // it separately as `logCoup` (= f_coup = Σ Δ_coup; Amendment 3: the CRP partition
    // prior is untempered and is NOT part of f_coup).
    let logCoup = 0;
    if (coupOverride !== undefined) {
      logCoup = await coupOverride(history, untempered, extraArg);
      logSub -= logCoup;
    }
    return { logIndel, logSub, logCoup };
  };
}

/**
 * Service B — the **summed-out-MSA** target `P(ancestral_seqs, leaf_seqs, tree)`:
 * the TKF92 likelihood with the MSA SUMMED OUT (the OPPOSITE marginalization
 * from the regular Felsenstein model, which sums out the ancestral residues and
 * keeps the MSA).  For a history with EXPLICIT residues at every node,
 *
 *   summedOutMSATarget(h)
 *     = Σ_branches  logForward(x_parent, x_child, t_branch)
 *       − Σ_nodes   (deg(n) − 1) · [ marginalLength(L_n) + Σ_res log π(res) ]
 *
 * where each branch factor is the pairwise pair-HMM Forward over the two EXPLICIT
 * residue sequences (= `P(x_parent, x_child | TKF92, t)`, the O(L²) sum over all
 * alignments of that branch — {@link import('./alignment-auxiliary').tkf92PairForward}),
 * and the per-node `−(deg−1)·[marginalLength + composition]` is the SAME
 * single-sequence-marginal normalization the base explicit-residue history
 * likelihood uses.  It divides out the over-counting of each internal node's own
 * equilibrium SEQUENCE probability `P_eqm(x_n) = marginalLength(L_n) + Σ_res log
 * π(res)` — BOTH its length AND its composition — which the joint pair-HMM emits
 * once per incident branch (the match emission is `log[π(parent)·P(child|parent)]`,
 * i.e. the FULL joint, so it already carries `π(parent)` composition + length).
 * The composition term is the fix: the tree-MRF factorization of the
 * explicit-residue history is `P(root) · ∏_branches P(child, a | parent) =
 * ∏_branches joint_b − Σ_nodes (deg−1)·P_eqm(x_n)` (each node is a "parent" for
 * `deg−1` of its incident branches; the root's extra `P_eqm` and its `deg` joint
 * factors collapse to the same `−(deg−1)` coefficient, making the form
 * root-independent).  Omitting composition under-counts by `Σ_nodes
 * (deg−1)·Σ_res log π(res)` and makes `Σ_anc exp(B) ≠ makeTKFLogLikelihood`.
 * Branches are iterated in CANONICAL `(lo, hi)` orientation, matching
 * {@link makeTargetLogLikelihood} and
 * {@link import('./alignment-auxiliary').tkf92AlignmentAuxTotal}.
 *
 * This is realised as a {@link PluggableFinalTarget}:
 *   - `indelLogL`        = `− Σ_nodes (deg−1)·marginalLength(L_n)`  (the node
 *                          LENGTH normalization; REPLACES the entire base indel
 *                          block, which would otherwise score the now-summed-out
 *                          MSA's per-branch gap structure);
 *   - `substitutionLogL` = `Σ_branches logForward(x_parent, x_child, t)
 *                          − Σ_nodes (deg−1)·Σ_res log π(res)`  (the per-branch
 *                          pairwise marginal MINUS the node COMPOSITION
 *                          normalization; REPLACES the Felsenstein column sum,
 *                          which is the wrong marginalization here).
 * The split between the two hooks is immaterial to the value (their SUM is B);
 * this assignment keeps the length-normalization with the indel block and the
 * composition-normalization (a `π`-composition, hence substitution-side) with the
 * substitution block, matching the base indel/sub component split.  Both hooks
 * share ONE per-`params.sub` {@link AlignmentAuxiliaryForwardCache} (the SAME
 * cache Service A uses), so an alignment-only move that does not touch residues or
 * branch lengths is a cache HIT and a `params.sub` change rebuilds it.
 *
 * The cap-2 caller convention: `makeTargetLogLikelihood` applies `1/T_sub` and
 * `1/T_indel` OUTSIDE each hook; both halves return UNTEMPERED values, so at the
 * cold rung (T=1) the result is exactly B(h).
 */
/** The `P(seqs)_tkf92` value split into its `{ indel, sub }` halves — the SYNC core
 *  shared by {@link summedOutMSATarget} (async `PluggableFinalTarget` hooks) and the
 *  `withAncestralSeqs` TKF92-identity example (`SeqLogLik`, which must be sync).
 *   - `indel` = `− Σ_nodes (deg−1)·marginalLength(L_n)` (the node LENGTH normalization);
 *   - `sub`   = `Σ_branches logForward(x_parent, x_child, t) − Σ_nodes (deg−1)·Σ_res log π(res)`
 *              (per-branch pairwise marginal MINUS the node COMPOSITION normalization).
 *  Their SUM is `P(seqs)_tkf92`, the summed-out-MSA marginal over node sequences (each
 *  per-branch Forward integrates that branch's alignments; the node divisions de-over-count
 *  each internal node in the undirected-pair product).  Reads EXPLICIT residues from
 *  `history.seqs` at every node (leaves + internals). */
export function tkf92SummedOutParts(
  history: History, params: TKF92Params, cache: AlignmentAuxiliaryForwardCache,
): { indel: Real; sub: Real } {
  let indel = 0;
  for (const n of GetTreeNodes(history.tree)) {
    const deg = degree(n, history.tree);
    if (deg <= 1) continue;
    indel -= (deg - 1) * tkf92MarginalLengthLogProb(history.seqLen.get(n)!, params.indel, 1);
  }
  let sub = 0;
  // CANONICAL ascending-BranchKey order (ledger reproducibility) — NOT `pairwise` Map insertion
  // order, which is build-history-dependent; f64 addition is non-associative, so an insertion-order
  // sum is not reproducible across builds/resume/platform.  (Same fix as computeLogIndel.)
  for (const branch of [...history.pairwise.keys()].sort((a, b) => a - b)) {
    const [m, n] = parseBranch(branch);
    sub += cache.forward(history.seqs.get(m)!, history.seqs.get(n)!, history.branchLength.get(branch)!);
  }
  const logPi = params.sub.getEqmProbs().map((p) => (p > 0 ? Util.log(p) : -Infinity));
  for (const node of GetTreeNodes(history.tree)) {
    const deg = degree(node, history.tree);
    if (deg <= 1) continue;
    let comp = 0;
    for (const res of history.seqs.get(node)!) comp += logPi[res];
    sub -= (deg - 1) * comp;
  }
  return { indel, sub };
}

/** `P(seqs)_tkf92` — the TKF92 summed-out-MSA marginal over node sequences (sum of both
 *  {@link tkf92SummedOutParts} halves).  Sync; builds a cache if none is supplied. */
export function tkf92SummedOutSeqLogL(
  history: History, params: TKF92Params, cache?: AlignmentAuxiliaryForwardCache,
): Real {
  const c = cache ?? new AlignmentAuxiliaryForwardCache(params);
  const { indel, sub } = tkf92SummedOutParts(history, params, c);
  return indel + sub;
}

/**
 * `P(seqs)_tkf92` ("Service B") as a {@link PluggableFinalTarget} — **primarily a
 * TESTING / REFERENCE method, NOT a production sampling target.**
 *
 * Its purpose is to (a) validate the summed-out identity and the `finalTarget` plumbing
 * (the `summedOut_B + Service_A == base_explicit` gate, `ts/__tests__/alignment-auxiliary.test.ts`,
 * scores it through `makeTargetLogLikelihood({finalTarget})`), and (b) stand as the
 * canonical definition of the TKF92 summed-out marginal.  It computes `P(seqs)` via the
 * per-branch pairwise pair-HMM Forward (O(L²) per branch), which is INEFFICIENT relative
 * to the alternatives — and, for a mixture substitution model, only a per-branch
 * approximation.  **Prefer:**
 *   - to compute the `P(seqs)_tkf92` VALUE: {@link tkf92SummedOutSeqLogL} (the sync,
 *     single-pass core; this method's two async hooks each recompute the shared
 *     {@link tkf92SummedOutParts}, so it is the slower way to obtain the same number);
 *   - to SAMPLE the TKF92 posterior: the ordinary Felsenstein-marginal likelihood
 *     ({@link makeTKFLogLikelihood} / {@link makeTargetLogLikelihood} with no finalTarget) —
 *     the identity golden proves it samples the SAME distribution, far more cheaply;
 *   - to SAMPLE a summed-out NON-TKF92 sequence target: `withAncestralSeqs`
 *     (`ts/ancestral-target.ts`), passing your `P_seq` as `seqLogLik` (the TKF92 case is
 *     just the identity reference — {@link import('./summed-out-examples').tkf92IdentitySeqLogLik}).
 *
 * The `{indel, sub}` split (delegated to {@link tkf92SummedOutParts}) keeps the
 * length-normalization on the indel factor and the composition-normalization on the
 * substitution factor, so each half is tempered by the matching `1/T`; at `T=1` (any
 * single chain) the sum is `P(seqs)_tkf92`.
 */
export function summedOutMSATarget(): PluggableFinalTarget {
  // One cache per `params.sub` identity (a parameter move ⇒ fresh cache; an
  // alignment/residue-stable evaluation reuses the per-branch Forwards).
  const caches = new Map<string, AlignmentAuxiliaryForwardCache>();
  const cacheFor = (params: TKF92Params): AlignmentAuxiliaryForwardCache => {
    const key = memoParamsKey(params.sub);
    let c = caches.get(key);
    if (c === undefined) { c = new AlignmentAuxiliaryForwardCache(params); caches.set(key, c); }
    return c;
  };
  return {
    name: 'summed-out-msa',
    indelLogL: async (history: History, params: TKF92Params, _extra: Map<string, any>): Promise<Real> =>
      tkf92SummedOutParts(history, params, cacheFor(params)).indel,
    substitutionLogL: async (history: History, params: TKF92Params, _extra: Map<string, any>): Promise<Real> =>
      tkf92SummedOutParts(history, params, cacheFor(params)).sub,
  };
}

/**
 * Performs subtree realignment using MCMC sampling.
 * 
 * This function implements the core subtree realignment algorithm for
 * phylogenetic MCMC. It selects a subset of nodes for realignment,
 * samples new state paths, and rebuilds the alignments using guide
 * MSA and envelope constraints.
 * 
 * The algorithm follows these steps:
 * 1. Sample state paths for the subtree to be realigned
 * 2. Build a guide MSA from the current history
 * 3. Propose envelope coordinates (if specified)
 * 4. Perform split-and-align operations for each leaf
 * 5. Compute the Hastings ratio for the proposal
 * 
 * @param rng Random number generator
 * @param nodesToRealign Set of nodes to include in the realignment
 * @param rootNode Root node of the subtree
 * @param orderedLeavesOfRealignedSubtree Leaves in the order they should be processed
 * @param history Current evolutionary history
 * @param bandWidth Band width for envelope constraints
 * @param params TKF92 model parameters
 * @param proposeEnvCoords Optional function to propose envelope coordinates
 * @param logEnvCoordsProposalProb Optional function to compute envelope proposal probability
 * @returns Tuple containing [proposed_history, log_hastings_ratio]
 */
/** Diagnostic breakdown of `AlignSubtree`'s Hastings-ratio computation,
 *  exposed as the third tuple element of `AlignSubtree`'s return so that
 *  tests can compare the kernel's actual ratio against alternative
 *  formulations (e.g., the LaTeX-spec ratio).  Production callers
 *  destructure `[h', logHR]` and ignore this. */
/** Per-iteration record of the AS rewind.  An AS proposal involves
 *  multiple sub-moves (sample-midpoint + align-nodes for STD iters;
 *  align-nodes only for DEG iters).  Each sub-move has its own
 *  state-path auxiliary AND its own forward/reverse density factor in
 *  the proposal Q ratio.  This record exposes ALL of them so diagnostics
 *  can verify each sub-move's density and aux match the kernel's claim.
 *
 *  STD iter (n !== BOT): mid step samples (phi_lm, phi_mn) for the new
 *  midpoint m; align step samples phi_mx for the leaf-to-midpoint
 *  alignment.  Both contribute mid/align densities.
 *
 *  DEG iter (n === BOT): no midpoint sample; only the align step
 *  samples phi_mx.  log_h1_mid / log_h2_mid are undefined. */
export interface AlignSubtreeIterRecord {
  type: 'std' | 'deg';
  l: Node; m: Node; n: Node; x: Node;
  phi_lm?: SmideStatePath;   // STD only — sampled midpoint state path l→m
  phi_mn?: SmideStatePath;   // STD only — sampled midpoint state path m→n
  phi_mx: SmideStatePath;    // always — sampled alignment path m→x
  log_h1_mid?: Real;          // STD only — forward density of mid step
  log_h1_align: Real;         // always — forward density of align step
  log_h2_mid?: Real;          // STD only — reverse density of mid step
  log_h2_align: Real;         // always — reverse density of align step
  // WIP-INSTRUMENTATION (composition-bug diagnosis 2026-05-29).
  // Per-iter inputs captured for downstream recompute.  Optional — only
  // populated when the `captureInputs` parameter is passed, so
  // production overhead is zero.
  _capturedInputs?: {
    history_prime_pre_iter?: History;   // history at start of this iter (h')
    history_0?: History;                 // pre-peel snapshot for reverse density
    history_x?: History;                 // the x-side subtree handed in (h_x)
    l_lm?: BranchLength;                 // STD only
    l_mx?: BranchLength;                 // both
    a_mx?: PairwiseAlignment;            // STD: peel-stored a_mx; DEG: same
    phi_ln_for_split?: SmideStatePath;   // STD only — postRebuildPaths.get(l, n) (= LaTeX \statepath_{ln} fed to SplitAndAlign)
    psi_ln?: SmideStatePath;             // STD only — sampledPaths.get(l, n) (= LaTeX \psi_{ln} fed to splitandalignprob)
    psi_lm?: SmideStatePath;             // STD only — sampledPaths.get(l, m)
    psi_mn?: SmideStatePath;             // STD only — sampledPaths.get(m, n)
    psi_mx?: SmideStatePath;             // both — sampledPaths.get(m, x)
    h_mx_built_msa?: MSA;                // STD only — BuildMSA(h_mx)
    h_mx_post?: History;                 // post-iter history
    guidepair_rev?: PairwiseAlignment;   // DEG only — the matched-rev guide
    envcoords_mx?: PairwiseEnvelopeCoordinates;  // DEG only
    rngCallCountStart?: number;          // RNG call count at start of iter
    rngCallCountEnd?: number;            // RNG call count at end of iter
  };
}

export type PruneGraftAlignBreakdown = {
  /** `log p_2` — forward `\samplepaths` density on the old subtree
   *  branches `{(i,j), (j,k), (j,x)}`. */
  logProbSampledPathsFwd: Real;
  /** `log p_1` — reverse `\sampledpathsprob` density on the new
   *  subtree branches `{(l,m), (m,n), (m,x)}`. */
  logProbSampledPathsRev: Real;
  /** `log h_1` — forward `\splitandalign` density. */
  logProbSplit: Real;
  /** `log h_2` — reverse `\splitandalignprob` density. */
  logProbSplitPrime: Real;
  /** `log \targetdistribution(history)`. */
  logTargetHistory: Real;
  /** `log \targetdistribution(history')`. */
  logTargetHistoryPrime: Real;
};

export type PruneGraftBreakdown = {
  /** `log h_1` — forward `\samplemidpointalignprob` evaluated at h'. */
  logProb_h1: Real;
  /** `log h_2` — reverse `\samplemidpointalignprob` evaluated at h. */
  logProb_h2: Real;
  /** `log \targetdistribution(history)`. */
  logTargetHistory: Real;
  /** `log \targetdistribution(history')`. */
  logTargetHistoryPrime: Real;
};

export type AlignSubtreeBreakdown = {
  /** `log P(ψ | history)` for the initial `SamplePaths` call.  This is
   *  the forward-direction Q-density factor `p_2` in the LaTeX spec
   *  (line 2680).  Currently UNUSED in the kernel's reported logHR — a
   *  suspected omission; the diagnostic test checks this. */
  logProbSampledPathsFwd: Real;
  /** The path set produced by the rewind.  Each iteration adds back
   *  paths for the branches it creates (l-m, m-n, m-x).  This is the
   *  `\statepath` argument the LaTeX wants passed to `sampledpathsprob`
   *  on h' for the reverse-direction Q-density. */
  postRebuildPaths: BranchPaths;
  /** Proposal-density log H-R from the rewind: sum over splits of
   *  `log_h2 − log_h1` plus optional envelope-proposal correction. */
  rewindLogHR: Real;
  /** `log P(ψ | history')` — the kernel's actual reverse-direction
   *  Q-density (uses ψ, not the post-rebuild paths). */
  logSampledPathsProbRev_usingPsi: Real;
  /** `log P(\statepath | history')` — the LaTeX-spec reverse-direction
   *  Q-density (uses the post-rebuild path set). */
  logSampledPathsProbRev_usingPostRebuild: Real;
  /** `log targetdistribution(history)`. */
  logTargetHistory: Real;
  /** `log targetdistribution(history')`. */
  logTargetHistoryPrime: Real;
  /** Diagnostic decomposition of `rewindLogHR` into mid- and align-
   *  components: sum over rewind iterations of (log_h2_mid - log_h1_mid)
   *  and (log_h2_align - log_h1_align) respectively. */
  rewindLogHR_mid?: Real;
  rewindLogHR_align?: Real;
  /** Per-direction sums of the rewind's forward and reverse iter
   *  densities, exposed separately rather than only as the ratio
   *  `rewindLogHR = sumLog_h_2 - sumLog_h_1`.  Lets a diagnostic
   *  compare mean(sumLog_h_1) and mean(sumLog_h_2) per kernel-call
   *  direction without backing them out via algebra on the combined
   *  ratio.  See task #47 — added for the focused-probe bidirectional
   *  Q-density diagnostic on the bimodal direct-repeat fixture. */
  sumLog_h_1?: Real;
  sumLog_h_2?: Real;
  sumLog_h_1_mid?: Real;
  sumLog_h_2_mid?: Real;
  sumLog_h_1_align?: Real;
  sumLog_h_2_align?: Real;
  /** Per-iteration records of the rewind, exposing all sub-move state
   *  paths and per-step forward/reverse densities.  See
   *  `AlignSubtreeIterRecord` doc.  Task #48 — added so the focused-probe
   *  diagnostic can verify every sub-move's density and aux, not just
   *  the aggregated sums. */
  iterRecords?: AlignSubtreeIterRecord[];
  /** Auxiliaries of the AS call as a whole. */
  subtreeBranches?: string[];     // sorted "min,max" branch keys
  orderedLeaves?: Node[];         // leaf order used for the peel
  nStdIters?: Integer;            // count of STD iters (n !== BOT)
  nDegIters?: Integer;            // count of DEG iters (n === BOT)
  /** The initial ψ paths sampled in the forward step (one per branch
   *  in the subtree).  Stored as sorted [branchKey, path] pairs so the
   *  diagnostic can serialize them. */
  initialSampledPaths?: Array<[string, SmideStatePath]>;
};

// Sentinel for the degenerate (|sibs|=0) case in a splits-list entry: the
// standard case stores a Node here, but when m had x as its sole child
// we have no `l` / `n` to merge with, so we mark those slots `BOT`.
// Node = number with non-negative valid indices, so -1 is safe.
const BOT: Node = -1;

/**
 * A per-leaf record produced by `AlignSubtreeRecordSplits`.  Standard
 * entries (`|sibs|=1` at peel time) carry the merged grandparent `l`,
 * the popped-leaf parent `m`, m's surviving sibling `n`, the popped
 * leaf `x`, the pre-peel history and x-side history snapshots, the two
 * branch lengths needed to reconstitute the split, and the x-side
 * alignment.  Degenerate entries (`|sibs|=0`) carry `BOT` in the `l`,
 * `n`, and `l_lm` slots and rely on the stored `a_mx` for the
 * `AlignNodes` replay.
 *
 * The composed `\psi_{ln}` path for merged branches lives in
 * `sampledPaths` (= LaTeX's `\psi`), updated during the peel.  The
 * rewind reads from `sampledPaths` for the matched-reverse density
 * (`\psi_{ln}`) and from the accumulating `postRebuildPaths` (= LaTeX's
 * `\statepath_{ln}`) for the forward `SplitAndAlign` call's state-path
 * argument.
 */
export type AlignSubtreeSplitEntry = [
  Node, Node, Node, Node,
  History, History,
  BranchLength, BranchLength,
  PairwiseAlignment,
];

/**
 * Peel `orderedLeavesOfRealignedSubtree` off `history`, recording the
 * deletion (and optional `l`-`m`-`n` merge) of each leaf into a splits
 * list.  Updates `sampledPaths` with the composed `\psi_{ln}` for each
 * merged branch.  Returns `(splits, fullyPeeledHistory)`.
 *
 * The loop pops uniformly; the LaTeX-spec post-loop "last leaf" case
 * falls out naturally as a final iteration that is almost always
 * `|sibs|=0` (degenerate) but can be `|sibs|=1` for some tree shapes.
 */
export function AlignSubtreeRecordSplits(
  nodesToRealign: Set<Node>,
  orderedLeaves: Node[],
  rootNode: Node,
  history: History,
  sampledPaths: BranchPaths,
): [AlignSubtreeSplitEntry[], History] {
  const splits: AlignSubtreeSplitEntry[] = [];

  while (orderedLeaves.length >= 1) {
    const x = orderedLeaves.pop()!;
    const m = Parent(x, history.tree, rootNode);
    if (m === null) throw new Error(`AlignSubtreeRecordSplits: Parent(x=${x}, root=${rootNode}) is null`);
    // Restrict siblings to the subtree node set: `m` may have neighbours
    // in `history.tree \ T'` (the full tree minus the subtree) which are
    // not "siblings" for the purpose of this peel.
    const sibsArr = Children(m, history.tree, rootNode).filter(c => c !== x && nodesToRealign.has(c));

    const [history_post_delete, history_x, l_mx, a_mx] = DeleteBranch(m, x, history);

    if (sibsArr.length === 1) {
      // |sibs|=1: collapse l-m-n into l-n.
      const n = sibsArr[0];
      const l = Parent(m, history.tree, rootNode);
      if (l === null) throw new Error(`AlignSubtreeRecordSplits: |sibs|=1 but l = Parent(m=${m}, root=${rootNode}) is null (m is the realign root with 2 in-subtree children — a non-peripheral root, which the AlignSubtree entry guard should reject; internal-rooted realign is unsupported)`);
      const [history_ln, l_lm, _history_m] = MergeBranches(l, m, n, history_post_delete);

      const phi_ln = ComposeSmideStatePaths(
        sampledPaths.get(l, m)!,
        sampledPaths.get(m, n)!,
      );
      sampledPaths.set(l, n, phi_ln);

      splits.push([l, m, n, x, history, history_x, l_lm, l_mx, a_mx]);
      history = history_ln;
    } else if (sibsArr.length === 0) {
      // |sibs|=0: m persists as a dangling internal node; x will be
      // reconnected to m via AlignNodes during the rewind.
      splits.push([BOT, m, BOT, x, history, history_x, 0 as BranchLength, l_mx, a_mx]);
      history = history_post_delete;
    } else {
      throw new Error(
        `AlignSubtreeRecordSplits: m=${m} has ${sibsArr.length} siblings for x=${x}; ` +
        `expected exactly 1 (binary tree).  This indicates a non-peripheral realign ` +
        `root (the AlignSubtree entry guard should have rejected it); internal-rooted ` +
        `realignment (3-star at the root) is unsupported.`
      );
    }
  }

  return [splits, history];
}

/**
 * Replay `splits` in REVERSE order against `historyFlat` to rebuild the
 * full history.  Standard entries drive `SplitAndAlign`; degenerate
 * entries drive `AlignNodes`.  Returns the rebuilt history, the
 * final-step state path (for `logSampledPathsProb`), and the
 * proposal-density log-Hastings ratio.
 *
 * Reverse order matters: the most-recently peeled leaf must be rebuilt
 * first so that earlier-peeled standard splits find their merged l-n
 * branch still present in the rebuilt history.
 */
/**
 * Performs alignment-free prune-and-regraft move.
 * 
 * This function implements a simpler version of the prune-and-regraft
 * move that doesn't require full alignment resampling. It can only be
 * applied when the alignment constraints allow for a direct transfer
 * of alignment information.
 * 
 * The algorithm checks if the alignment conditions are met (same number
 * of aligned residues) and if so, performs the tree rearrangement without
 * expensive alignment resampling.

 * Specifically, suppose that ((x,k)j)i is a subtree of the original tree,
 * where j is the parent of siblings x and k, and i is the parent of j.
 * Further suppose that l-n is a branch in the original tree.
 * 
 * The algorithm:
 * 1. Prunes node x from its current position (child of j)
 * 2. Deletes node j and merges the branches (i,j) and (j,k) into (i,k)
 * 3. Inserts a new midpoint m on branch (l,n) (we re-use the index of j)
 * 4. Regrafts x to its new position (child of new node m, in between l and n)
 * 5. Computes the Hastings ratio for the move
 * 
 * No realignment is needed iff every residue of X_j (the sequence at node j)
 * that is aligned to a residue of X_x is also aligned to a residue of X_m.
 *  
 * @param rng Random number generator
 * @param i Parent of node j in the original tree
 * @param j Original parent of node x
 * @param x Node to be pruned and regrafted
 * @param l First node of the target branch
 * @param n Second node of the target branch
 * @param history Current evolutionary history
 * @param l_lm Branch length from l to new midpoint m
 * @param l_mx Branch length from new midpoint m to x
 * @param params TKF92 model parameters
 * @returns Object containing the proposed history and log Hastings ratio
 */
export async function PruneGraft(
  rng: ForkedRng,
  i: Node,
  j: Node,
  x: Node,
  l: Node,
  n: Node,
  history: History,
  l_lm: BranchLength,
  l_mx: BranchLength,
  params: TKF92Params,
  /** #145B: per-chain target config; absent ⇒ base TKF92 (bit-identical). */
  config?: TargetConfig,
): Promise<{ h_prime: History; logHastingsRatio: Real; breakdown: PruneGraftBreakdown }> {
  // Default to a null move (rejection-by-Hastings-ratio).  Per LaTeX
  // §3.10.4 algorithm `\prunegraft`, when the alignment-free preconditions
  // (`|a_{jl}| = |a_{jx}|` and `|a_{mj}| = |a_{jx}|`) are not met, the move
  // sets `h ← 0` — i.e. log-space `logHastingsRatio = -Infinity`.  Returning
  // h_prime = history with logHR = -Infinity ensures the M-H step rejects
  // (since log u < -Inf is impossible) without otherwise side-effecting the
  // chain.
  let h_prime = history;
  let logHastingsRatio: Real = -Infinity;
  let breakdown: PruneGraftBreakdown = {
    logProb_h1: 0,
    logProb_h2: 0,
    logTargetHistory: 0,
    logTargetHistoryPrime: 0,
  };

  // Extract components of the history
  const { tree } = history;

  // Find sibling of x
  const k = Children(j, tree, i).find((child) => child !== x);
  if (k === undefined) throw new Error("Sibling node k not found");

  // Reuse the index of the deleted node j for the new midpoint m
  const m = j;

  // Build the MSA from the history
  const msa = BuildMSA(history);

  // Get the pairwise alignment between j and l
  const a_jl = GetPair(msa, j, l);

  // Forward auxiliary paths on the source branches, sampled BEFORE the
  // delete/merge (while (i,j) and (j,k) still exist).  SamplePaths books
  // their lifts — including the (l,n) target lift — into logProbSampledPaths
  // (the forward p_2); see the \prunegraft Hastings-ratio derivation.
  const tempTree = new Set<BranchKey>([
    makeBranchKey(i, j), makeBranchKey(j, k), makeBranchKey(l, n),
  ]);
  const [sampledPaths, logProbSampledPaths] = SamplePaths(rng, tempTree, i, history, params);

  // Delete the branch (j, x) from the history
  const [history_j, history_x, , a_jx] = DeleteBranch(j, x, history);

  // Check if the number of aligned j-l residues is the same as the number of aligned j-x residues
  // If so, we can proceed with an alignment-free prune-and-regraft move
  if (a_jl.size() === a_jx.size()) {
    // Merge branches (i, j) and (j, k) into (i, k)
    const [history_ik] = MergeBranches(i, j, k, history_j);

    // Sample the midpoint state paths and history (using the (l,n) path from
    // SamplePaths above).  Pass m's name from the pre-merge history so the new
    // midpoint preserves the j (= m) node's name in the resulting nodeName.
    const nameForM_pg = history.nodeName.nodeToName.get(m);
    const [phi_lm, phi_mn, h_m, logProbMid] = SampleMidpoint(
      rng, l, m, n, history_ik, sampledPaths.get(l, n)!, l_lm, params, nameForM_pg,
    );

    // Convert the state path to a pairwise alignment
    const a_lm = StatePathToPairAlign(new TKF92JointPairHMM(params, l_lm), phi_lm);

    // Compose the alignments
    const a_mj = a_jl.compose(a_lm).transpose();

    // Check if the number of aligned residues is the same for j-m and j-x
    if (a_mj.size() === a_jx.size()) {
      const a_mx = a_mj.compose(a_jx);

      // Add the branch (m, x) to the history
      h_prime = AddBranch(m, x, h_m, history_x, l_mx, a_mx);

      // Augmented path-form Hastings ratio (the exact, O(1) path-density
      // form; superseded the buggy align-marginal approach).  h_1 =
      // P(phi_lm,phi_mn | phi_ln) from
      // SampleMidpoint; h_2 = P(phi_ij,phi_jk | phi_ik) the reverse split;
      // p_2/p_1 are the forward/reverse path-set lift densities (incl. the
      // (l,n) and (i,k) target-branch lifts).  See the \prunegraft derivation.
      const phi_ik = ComposeSmideStatePaths(sampledPaths.get(i, j)!, sampledPaths.get(j, k)!);
      const log_h1 = logProbMid;
      const log_h2 = logSampledMidpointPathProb(
        i, j, k, history, phi_ik, sampledPaths.get(i, j)!, sampledPaths.get(j, k)!, params,
      );
      const tempTreePrime = new Set<BranchKey>([
        makeBranchKey(l, m), makeBranchKey(m, n), makeBranchKey(i, k),
      ]);
      const proposedPaths = new BranchPaths();
      proposedPaths.set(l, m, phi_lm);
      proposedPaths.set(m, n, phi_mn);
      proposedPaths.set(i, k, phi_ik);
      const logProbSampledPathsPrime = logSampledPathsProb(tempTreePrime, l, h_prime, proposedPaths, params);

      const logTarget = makeTargetLogLikelihood(params, config);
      const logTargetHistory = await logTarget(history);
      const logTargetHistoryPrime = await logTarget(h_prime);
      // Forward-density underflow guard.  PruneGraft inserts a FRESH random
      // midpoint (l_lm = u*l_ln, u from rng); when u lands ~0/1 the split sub-
      // branch is near-zero and the triad-HMM path density underflows to log
      // -Infinity (the same mode documented in logSampledMidpointPathProb).  A
      // forward proposal with numerically-zero density is degenerate (measure-
      // ~0), so reject it (logHR = -Infinity).  The guard is targeted at the
      // FORWARD components (log_h1 = midpoint density, logProbSampledPaths =
      // source path-set lift) so a NaN originating in the TARGET likelihood
      // still surfaces loudly as a real kernel bug rather than being masked.
      if (!Number.isFinite(log_h1) || !Number.isFinite(logProbSampledPaths)) {
        logHastingsRatio = -Infinity;
      } else {
        logHastingsRatio =
          (log_h2 - log_h1)
          + (logProbSampledPathsPrime - logProbSampledPaths)
          + (logTargetHistoryPrime - logTargetHistory);
      }
      breakdown = {
        logProb_h1: log_h1,
        logProb_h2: log_h2,
        logTargetHistory,
        logTargetHistoryPrime,
      };
    }
  }

  // Roadmap F5.5: the `onHistoryProposed` hook for state-expanding terms
  // (e.g. relaxed clock) is wired at the RUNNER level in
  // `mcmc-runner.ts::reattachMTM`, not here — the kernel only proposes
  // the structural change, and the augmented-MH accept-ratio is the
  // runner's responsibility.  Stage-1 wire-up discards extra-state patches;
  // Stage-2 (F3.4 prerequisite) adds extra-state tracking + checkpoint/resume.
  return { h_prime, logHastingsRatio, breakdown };
}

// ====================================================================
// Async hot-path variants (Phase 4 stage 2b).
//
// Mirror of the sync functions above, with `await` threaded through to
// AlignNodes / logAlignNodesProb.  Used by runMCMC.
// Sync API above stays unchanged.
// ====================================================================

/** `SplitAndAlign`.  Identical semantics. */
export async function SplitAndAlign(
  rng: ForkedRng,
  l: Node, m: Node, n: Node, x: Node,
  h_ln: History, h_x: History,
  phi_ln: SmideStatePath,
  l_lm: BranchLength, l_mx: BranchLength,
  guideMSA: MSA,
  K: Integer,
  envcoords: EnvelopeCoordinates,
  params: TKF92Params,
  nameForM?: string,
  /** F3 Mode-2 (\secref{timevalidspr}): independent (m,n) sub-branch length;
   *  see {@link SampleMidpoint}.  Omitted ⇒ Mode-1 split `t_ln − l_lm`. */
  t_mnOverride?: BranchLength,
  /** F2.10 (\makepairguide): the on-path relay endpoint of (l,n) w.r.t. x — the caller
   *  computes `nearFarEndpoints(pre-split tree, x, l, n)[0]` (pre-split tree has the (l,n)
   *  edge + x).  Threaded to MakePairGuide; absent ⇒ legacy branch-length relay. */
  relayK?: Node,
  /** BMTR single-target amortized-peel seam: the pre-computed content-keyed peel of the
   *  FORWARD target edge (l,n) + the split fraction u (l_lm/ℓ_ln).  When both provided,
   *  m's `seqm` profile is read from the peel instead of a per-candidate re-peel; omitted
   *  ⇒ BIT-IDENTICAL re-peel fall-through. */
  edgePeel?: ContentKeyedEdgePeel,
  splitU?: number,
): Promise<[SmideStatePath, SmideStatePath, SmideStatePath, History, Real, Real, Real, Real]> {
  const [phi_lm, phi_mn, h_m, logProbMid] = SampleMidpoint(rng, l, m, n, h_ln, phi_ln, l_lm, params, nameForM, t_mnOverride);
  const [guidepair, envcoords_mx] = MakePairGuide(l, m, n, x, h_m, guideMSA, envcoords, relayK);
  // #gibbsspr — 4th return `logAlignMarginal` is the x→m alignment-marginal
  // (Forward total); threaded out as SplitAndAlign's 8th return for the marginal
  // GibbsSPR scorer (\secref{gibbsspr}).  Other callers `_`-bind it.
  const [phi_mx, h_mx, logProbAlign, logAlignMarginal] = await AlignNodes(rng, m, x, h_m, h_x, l_mx, guidepair, K, envcoords_mx, params, edgePeel, splitU);
  const logProb = logProbMid + logProbAlign;
  return [phi_lm, phi_mn, phi_mx, h_mx, logProb, logProbMid, logProbAlign, logAlignMarginal];
}

/** `logSplitAndAlignProb`. */
export async function logSplitAndAlignProb(
  l: Node, m: Node, n: Node, x: Node,
  history: History,
  phi_ln: SmideStatePath,
  phi_lm: SmideStatePath, phi_mn: SmideStatePath, phi_mx: SmideStatePath,
  guideMSA: MSA, K: Integer, envcoords: EnvelopeCoordinates, params: TKF92Params,
): Promise<Real> {
  const [guidepair, envcoords_mx] = MakePairGuide(l, m, n, x, history, guideMSA, envcoords);
  const logProbMid = logSampledMidpointPathProb(l, m, n, history, phi_ln, phi_lm, phi_mn, params);
  const logProbAlign = await logAlignNodesProb(m, x, history, phi_mx, guidepair, K, envcoords_mx, params);
  return logProbMid + logProbAlign;
}

/** `logSplitAndAlignProbDecomposed`. */
export async function logSplitAndAlignProbDecomposed(
  l: Node, m: Node, n: Node, x: Node,
  history: History,
  phi_ln: SmideStatePath,
  phi_lm: SmideStatePath, phi_mn: SmideStatePath, phi_mx: SmideStatePath,
  guideMSA: MSA, K: Integer, envcoords: EnvelopeCoordinates, params: TKF92Params,
  /** F2.10 on-path relay (reverse direction): `nearFarEndpoints(post-move tree h', x, l, n)[0]`
   *  — the caller computes it on the frame where the reverse split-edge is present + x is
   *  present.  Absent ⇒ legacy branch-length relay. */
  relayK?: Node,
  /** BMTR single-target amortized-peel seam (reverse direction): the pre-computed content-keyed
   *  peel of the REVERSE re-split edge (i,k) + the split fraction u; omitted ⇒ BIT-IDENTICAL. */
  edgePeel?: ContentKeyedEdgePeel,
  splitU?: number,
): Promise<[Real, Real, Real]> {
  const [guidepair, envcoords_mx] = MakePairGuide(l, m, n, x, history, guideMSA, envcoords, relayK);
  const logProbMid = logSampledMidpointPathProb(l, m, n, history, phi_ln, phi_lm, phi_mn, params);
  const logProbAlign = await logAlignNodesProb(m, x, history, phi_mx, guidepair, K, envcoords_mx, params, edgePeel, splitU);
  return [logProbMid + logProbAlign, logProbMid, logProbAlign];
}

async function rewindIterStd(
  rng: ForkedRng,
  l: Node, m: Node, n: Node, x: Node,
  history_0: History, history_x: History,
  history_prime: History,
  l_lm: BranchLength, l_mx: BranchLength,
  guideMSA: MSA, bandWidth: Integer, envcoords: EnvelopeCoordinates,
  params: TKF92Params,
  phi_ln_accumulating: SmideStatePath,
  sampledPaths: BranchPaths,
): Promise<{
  phi_lm: SmideStatePath; phi_mn: SmideStatePath; phi_mx: SmideStatePath; h_mx: History;
  log_h1: Real; log_h1_mid: Real; log_h1_align: Real;
  log_h2: Real; log_h2_mid: Real; log_h2_align: Real;
}> {
  const nameForM = history_0.nodeName.nodeToName.get(m);
  const [phi_lm, phi_mn, phi_mx, h_mx, log_h1, log_h1_mid, log_h1_align, _splitAlignMarginal] = await SplitAndAlign(
    rng, l, m, n, x, history_prime, history_x, phi_ln_accumulating,
    l_lm, l_mx, guideMSA, bandWidth, envcoords, params, nameForM,
  );
  const [log_h2, log_h2_mid, log_h2_align] = await logSplitAndAlignProbDecomposed(
    l, m, n, x, history_0, sampledPaths.get(l, n)!,
    sampledPaths.get(l, m)!, sampledPaths.get(m, n)!, sampledPaths.get(m, x)!,
    BuildMSA(h_mx), bandWidth, envcoords, params,
  );
  return { phi_lm, phi_mn, phi_mx, h_mx,
           log_h1, log_h1_mid, log_h1_align,
           log_h2, log_h2_mid, log_h2_align };
}

async function rewindIterDeg(
  rng: ForkedRng,
  m: Node, x: Node,
  history_0: History, history_x: History,
  history_prime: History,
  l_mx: BranchLength, a_mx: PairwiseAlignment,
  bandWidth: Integer, envcoords: EnvelopeCoordinates,
  params: TKF92Params,
  sampledPaths: BranchPaths,
): Promise<{
  phi_mx: SmideStatePath; h_mx: History; guidepair_rev: PairwiseAlignment;
  log_h1: Real; log_h2: Real;
}> {
  const envcoords_mx = GetPairwiseEnvelopeCoordinates(m, x, envcoords);
  const [phi_mx, h_mx, log_h1, _logAlignMarginal] = await AlignNodes(
    rng, m, x, history_prime, history_x, l_mx, a_mx, bandWidth, envcoords_mx, params,
  );
  const jointHMM_mx = new TKF92JointPairHMM(params, l_mx);
  const guidepair_rev = StatePathToPairAlign(jointHMM_mx, phi_mx);
  const log_h2 = await logAlignNodesProb(
    m, x, history_0, sampledPaths.get(m, x)!, guidepair_rev, bandWidth, envcoords_mx, params,
  );
  return { phi_mx, h_mx, guidepair_rev, log_h1, log_h2 };
}

/** `AlignSubtreeRewindSplits`.  Replays the peel splits in reverse to
 *  rebuild the realigned history, returning the rebuilt history, the last
 *  sampled state path, the proposal-density log-H-R, the accumulated
 *  `postRebuildPaths`, the mid/align decomposition of that H-R, the six
 *  per-direction density sums, and the per-iter `iterRecords` used by the
 *  diagnostic harnesses (`_rng_replay`, `_alignnodes_context_replay`, the
 *  `_stat_kernel_q_density*` probes).  The per-iter `_capturedInputs` are
 *  populated only when the `captureInputs` parameter is passed,
 *  so production overhead is zero. */
export async function AlignSubtreeRewindSplits(
  rng: ForkedRng,
  splits: AlignSubtreeSplitEntry[],
  historyFlat: History,
  sampledPaths: BranchPaths,
  guideMSA: MSA,
  bandWidth: Integer,
  envcoords: EnvelopeCoordinates,
  params: TKF92Params,
  captureInputs = false,
): Promise<[History, SmideStatePath, Real, BranchPaths, Real, Real,
            Real, Real, Real, Real, Real, Real, AlignSubtreeIterRecord[]]> {
  let history_prime = historyFlat;
  let lastStatePath: SmideStatePath = [];
  const postRebuildPaths = new BranchPaths();
  for (const [bk, path] of sampledPaths.entries()) {
    const [a, b] = parseBranch(bk);
    postRebuildPaths.set(a, b, path);
  }
  let logHR: Real = 0;
  let logHR_mid: Real = 0;
  let logHR_align: Real = 0;

  // --- Diagnostic instrumentation (off the hot path). ---
  // Per-direction sums and per-iter capture for the diagnostic harnesses.
  // The `_capturedInputs` branch is a no-op unless the `captureInputs`
  // parameter is passed (drivable from a diagnostic test); the algorithm body
  // is unaffected either way.
  const iterRecords: AlignSubtreeIterRecord[] = [];
  let sumLog_h_1: Real = 0, sumLog_h_2: Real = 0;
  let sumLog_h_1_mid: Real = 0, sumLog_h_2_mid: Real = 0;
  let sumLog_h_1_align: Real = 0, sumLog_h_2_align: Real = 0;
  const tryGetCallCount = (r: RandomNumberGenerator): number | undefined => {
    const fn = r as unknown as { getCallCount?: () => number };
    return typeof fn.getCallCount === 'function' ? fn.getCallCount() : undefined;
  };

  for (let i = splits.length - 1; i >= 0; i--) {
    const [l, m, n, x, history_0, history_x, l_lm, l_mx, a_mx] = splits[i];
    const history_prime_pre = captureInputs ? history_prime : undefined;
    const rngCount_pre = captureInputs ? tryGetCallCount(rng) : undefined;

    if (n !== BOT) {
      const it = await rewindIterStd(
        rng, l, m, n, x, history_0, history_x, history_prime,
        l_lm, l_mx, guideMSA, bandWidth, envcoords, params,
        postRebuildPaths.get(l, n)!, sampledPaths,
      );
      logHR       += it.log_h2       - it.log_h1;
      logHR_mid   += it.log_h2_mid   - it.log_h1_mid;
      logHR_align += it.log_h2_align - it.log_h1_align;
      history_prime = it.h_mx;
      lastStatePath = it.phi_mx;
      postRebuildPaths.set(l, m, it.phi_lm);
      postRebuildPaths.set(m, n, it.phi_mn);
      postRebuildPaths.set(m, x, it.phi_mx);

      sumLog_h_1 += it.log_h1; sumLog_h_2 += it.log_h2;
      sumLog_h_1_mid += it.log_h1_mid; sumLog_h_2_mid += it.log_h2_mid;
      sumLog_h_1_align += it.log_h1_align; sumLog_h_2_align += it.log_h2_align;
      iterRecords.push({
        type: 'std', l, m, n, x,
        phi_lm: [...it.phi_lm], phi_mn: [...it.phi_mn], phi_mx: [...it.phi_mx],
        log_h1_mid: it.log_h1_mid, log_h1_align: it.log_h1_align,
        log_h2_mid: it.log_h2_mid, log_h2_align: it.log_h2_align,
        _capturedInputs: captureInputs ? {
          history_prime_pre_iter: history_prime_pre,
          history_0, history_x, l_lm, l_mx, a_mx,
          phi_ln_for_split: postRebuildPaths.get(l, n) ? [...postRebuildPaths.get(l, n)!] : undefined,
          psi_ln: sampledPaths.get(l, n) ? [...sampledPaths.get(l, n)!] : undefined,
          psi_lm: sampledPaths.get(l, m) ? [...sampledPaths.get(l, m)!] : undefined,
          psi_mn: sampledPaths.get(m, n) ? [...sampledPaths.get(m, n)!] : undefined,
          psi_mx: sampledPaths.get(m, x) ? [...sampledPaths.get(m, x)!] : undefined,
          h_mx_built_msa: BuildMSA(it.h_mx),
          h_mx_post: it.h_mx,
          rngCallCountStart: rngCount_pre,
          rngCallCountEnd: tryGetCallCount(rng),
        } : undefined,
      });
    } else {
      const it = await rewindIterDeg(
        rng, m, x, history_0, history_x, history_prime,
        l_mx, a_mx, bandWidth, envcoords, params, sampledPaths,
      );
      logHR       += it.log_h2 - it.log_h1;
      logHR_align += it.log_h2 - it.log_h1;   // deg case has no midpoint term
      history_prime = it.h_mx;
      lastStatePath = it.phi_mx;
      postRebuildPaths.set(m, x, it.phi_mx);

      sumLog_h_1 += it.log_h1; sumLog_h_2 += it.log_h2;
      sumLog_h_1_align += it.log_h1; sumLog_h_2_align += it.log_h2;
      iterRecords.push({
        type: 'deg', l: BOT, m, n: BOT, x,
        phi_mx: [...it.phi_mx],
        log_h1_align: it.log_h1, log_h2_align: it.log_h2,
        _capturedInputs: captureInputs ? {
          history_prime_pre_iter: history_prime_pre,
          history_0, history_x, l_mx, a_mx,
          psi_mx: sampledPaths.get(m, x) ? [...sampledPaths.get(m, x)!] : undefined,
          h_mx_post: it.h_mx,
          guidepair_rev: it.guidepair_rev,
          envcoords_mx: GetPairwiseEnvelopeCoordinates(m, x, envcoords),
          rngCallCountStart: rngCount_pre,
          rngCallCountEnd: tryGetCallCount(rng),
        } : undefined,
      });
    }
  }

  return [history_prime, lastStatePath, logHR, postRebuildPaths, logHR_mid, logHR_align,
          sumLog_h_1, sumLog_h_2, sumLog_h_1_mid, sumLog_h_2_mid, sumLog_h_1_align, sumLog_h_2_align,
          iterRecords];
}

/** Realign a subtree (\alignsubtree).  Returns [history, logHR].  The M-H
 *  target ratio is evaluated through `makeTKFLogLikelihood`, whose Felsenstein
 *  column-sum runs on the GPU (f32) or CPU/WASM (f64) per the program-wide
 *  `gpuPolicy`.  Detailed-balance note: GPU Felsenstein is f32 vs WASM f64, so a
 *  chain runs end-to-end under one policy (the sampler and scorer share a tier).
 *
 *  CONTRACT: `rootNode` must be PERIPHERAL within `nodesToRealign` (exactly one
 *  in-realign neighbour), as `SampleSubtree` always returns.  An internal-rooted
 *  realign (root with ≥2 in-realign neighbours) is unsupported — it would need a
 *  3-star AlignNodes at the root — and is rejected by an entry guard below. */
/** #76 — max proposed node sequence length implied by a sampled SMIDE path set
 *  (ancestor = M+D count, descendant = M+I count, per branch).  Lets a
 *  realignment kernel early-reject an over-length proposal BEFORE the O(L²)
 *  rewind/likelihood DP — DB-identical to the runner's post-acceptance length-
 *  cap reversion (an over-cap accept would be reverted anyway), but it bounds
 *  per-iteration cost so a hot (tempered) rung can't generate a runaway-length
 *  proposal whose scoring DP hangs. */
function maxProposedNodeLen(paths: BranchPaths): number {
  let maxLen = 0;
  for (const [, path] of paths.entries()) {
    let anc = 0, desc = 0;
    for (const s of path) {
      if (s === SmideStateIndex.SmideStateM) { anc++; desc++; }
      else if (s === SmideStateIndex.SmideStateD) anc++;
      else if (s === SmideStateIndex.SmideStateI) desc++;
    }
    if (anc > maxLen) maxLen = anc;
    if (desc > maxLen) maxLen = desc;
  }
  return maxLen;
}

export async function AlignSubtree(
  rng: ForkedRng,
  nodesToRealign: Set<Node>,
  rootNode: Node,
  orderedLeavesOfRealignedSubtree: Node[],
  history: History,
  bandWidth: Integer,
  params: TKF92Params,
  proposeEnvCoords?: (_rng: RandomNumberGenerator, msa: MSA, nodeset: Set<Node>) => EnvelopeCoordinates,
  logEnvCoordsProposalProb?: (msa: MSA, nodeset: Set<Node>, envCoords: EnvelopeCoordinates) => Real,
  /** #76 — reject (logHR = −∞) before the expensive rewind/likelihood if the
   *  sampled paths imply any node sequence longer than this.  Default Infinity
   *  (off).  DB-identical to the runner's post-acceptance length-cap reversion. */
  maxProposalSeqLen: number = Infinity,
  /** #145B: per-chain target config; absent ⇒ base TKF92 (bit-identical). */
  config?: TargetConfig,
): Promise<[History, Real, AlignSubtreeBreakdown]> {
  // Peel invariant (entry guard): `rootNode` MUST be peripheral within the realign
  // set — at most one neighbour in `nodesToRealign`.  The peel
  // (`AlignSubtreeRecordSplits`) roots Parent/Children at `rootNode`; a node with
  // ≥2 in-realign neighbours at the root presents ≥2 children there (no parent to
  // collapse into), so the peel would throw deep inside on either `|sibs|≥2` or
  // `|sibs|=1 but Parent(root)=null`.  `SampleSubtree` always returns a peripheral
  // (degree-1-in-subtree) root, so this never fires for the production callers; it
  // is a contract guard for an internal-rooted realign, which is NOT supported (it
  // would need a 3-star AlignNodes at the root — deferred).  Fail fast + clear here
  // rather than with a cryptic message mid-peel.
  let rootRealignDegree = 0;
  for (const bk of history.tree) {
    const [u, v] = parseBranch(bk);
    if (u === rootNode && nodesToRealign.has(v)) rootRealignDegree++;
    else if (v === rootNode && nodesToRealign.has(u)) rootRealignDegree++;
  }
  if (rootRealignDegree >= 2) {
    throw new Error(
      `AlignSubtree: rootNode=${rootNode} is not peripheral (it has ${rootRealignDegree} ` +
      `neighbours inside nodesToRealign; a peripheral realign root has exactly 1).  ` +
      `Internal-rooted realignment (a 3-star at the root) is not supported; pass a ` +
      `peripheral leaf of the subtree as rootNode (as SampleSubtree does).`
    );
  }

  // Snapshot orderedLeavesOfRealignedSubtree BEFORE AlignSubtreeRecordSplits
  // mutates it (the peel loop does `orderedLeaves.pop()`).  Used to populate
  // the breakdown's `orderedLeaves` field.
  const orderedLeavesSnapshot = [...orderedLeavesOfRealignedSubtree];

  // CANONICAL (sorted) branch order for SamplePaths/logSampledPathsProb.  SamplePaths assigns the rng-draw
  // stream to branches in ITERATION order, so a Set-insertion order (an artifact of how SubtreeBranches
  // built the set) makes the sampled ψ depend on build history — a cigartree round-trip on resume rebuilds
  // the same branches in a different Set order and the same rng would then produce a different ψ (breaking
  // bit-exact replay; the [[checkpoint-resume-safety-class]] / canonical-enumeration invariant that the
  // other rng-indexed enumerations were already fixed for — SamplePaths in AlignSubtree was missed).
  // Sorting pins rng→branch (uniform-in-distribution ⇒ DB-preserving) and makes the Rust engine's
  // `sample_paths(canonical_sorted_branches)` bit-identical here.
  const subtreeToRealign = new Set([...SubtreeBranches(nodesToRealign, history.tree)].sort((a, b) => a - b));
  const [sampledPaths, logProbSampledPathsFwd] = SamplePaths(rng, subtreeToRealign, rootNode, history, params);
  // #76 — early-reject an over-length proposal before the O(L²) rewind +
  // likelihood (the runner's post-acceptance cap would revert it anyway).
  if (Number.isFinite(maxProposalSeqLen) && maxProposedNodeLen(sampledPaths) > maxProposalSeqLen) {
    return [history, -Infinity, {
      logProbSampledPathsFwd, postRebuildPaths: new BranchPaths(), rewindLogHR: -Infinity,
      logSampledPathsProbRev_usingPsi: -Infinity, logSampledPathsProbRev_usingPostRebuild: -Infinity,
      logTargetHistory: 0, logTargetHistoryPrime: -Infinity,
    }];
  }
  const guideMSA = BuildMSA(history);
  let envcoords: EnvelopeCoordinates = null;
  const shouldProposeEnvCoords = proposeEnvCoords && logEnvCoordsProposalProb;
  if (shouldProposeEnvCoords) envcoords = proposeEnvCoords(rng, guideMSA, nodesToRealign);
  const [splits, historyFlat] = AlignSubtreeRecordSplits(
    nodesToRealign, orderedLeavesOfRealignedSubtree, rootNode, history, sampledPaths,
  );
  const [history_prime, lastStatePath, logProposalRatio, postRebuildPaths,
         rewindLogHR_mid, rewindLogHR_align,
         sumLog_h_1, sumLog_h_2, sumLog_h_1_mid, sumLog_h_2_mid, sumLog_h_1_align, sumLog_h_2_align,
         iterRecords] = await AlignSubtreeRewindSplits(
    rng, splits, historyFlat, sampledPaths, guideMSA, bandWidth, envcoords, params,
  );

  let logHastingsRatio = logProposalRatio;
  let rewindLogHR = logProposalRatio;
  if (shouldProposeEnvCoords) {
    const logEnvCoordsProposal = logEnvCoordsProposalProb(BuildMSA(history_prime), nodesToRealign, envcoords);
    const logEnvCoordsProposalPrime = logEnvCoordsProposalProb(guideMSA, nodesToRealign, envcoords);
    logHastingsRatio += logEnvCoordsProposal - logEnvCoordsProposalPrime;
    rewindLogHR = logHastingsRatio;
  }

  // The returned Hastings ratio is the FULL M-H acceptance log-ratio,
  //   logHR = log Q(h | h') + log P(h') - log Q(h' | h) - log P(h),
  // matching the LaTeX `\alignsubtree` algorithm.  The runner accepts
  // directly via `log(u) < logHR` and must NOT add a target-likelihood
  // ratio on top.  Per the LaTeX:
  //   p_2 = P(ψ | history)          — forward Q-density (SamplePaths step)
  //   p_1 = P(statepath | history') — reverse Q-density (post-rebuild paths)
  //   h *= p_1 / p_2 * π(h') / π(h)
  // `usingPsi` keeps the old (buggy) reverse density populated for the
  // diagnostic; the kernel uses `usingPostRebuild`.
  const logTarget = makeTargetLogLikelihood(params, config);
  const logTargetHistory = await logTarget(history);
  const logTargetHistoryPrime = await logTarget(history_prime);
  const logSampledPathsProbRev_usingPsi =
    logSampledPathsProb(subtreeToRealign, rootNode, history_prime, sampledPaths, params);
  const logSampledPathsProbRev_usingPostRebuild =
    logSampledPathsProb(subtreeToRealign, rootNode, history_prime, postRebuildPaths, params);
  logHastingsRatio += logSampledPathsProbRev_usingPostRebuild
                        - logProbSampledPathsFwd
                        + logTargetHistoryPrime
                        - logTargetHistory;

  // Forward-density underflow guard (defense-in-depth, matching PruneGraft /
  // PruneGraftAlign).  The rewind's SplitAndAlign calls sample triad-HMM midpoint
  // splits; these underflow to log -Infinity when a split sub-branch is near-zero
  // -- here not from a fresh random midpoint (AlignSubtree re-splits at the
  // recorded ell_lm) but from a genuinely short real branch (BranchSlide /
  // TreeScale) re-split against a freshly-rebuilt path that forces an indel onto
  // it.  If the FORWARD proposal density is non-finite -- any rewind iteration's
  // h_1 (=> sumLog_h_1) or the forward SamplePaths lift -- the proposal is
  // degenerate (measure-~0) and is rejected (logHR = -Infinity).  A NaN from the
  // TARGET likelihood is deliberately NOT caught here so it still surfaces loudly.
  if (!Number.isFinite(sumLog_h_1) || !Number.isFinite(logProbSampledPathsFwd)) {
    logHastingsRatio = -Infinity;
  }

  // Auxiliary records for the diagnostic: subtree choice + leaf ordering +
  // initial ψ paths + per-iter sub-move records.
  const subtreeBranchesArr = [...subtreeToRealign].sort((a, b) => a - b).map(serializeBranchKey);
  const initialSampledPathsArr: Array<[string, SmideStatePath]> = [];
  for (const [bk, path] of sampledPaths.entries()) {
    initialSampledPathsArr.push([serializeBranchKey(bk), [...path]]);
  }
  initialSampledPathsArr.sort((a, b) => a[0].localeCompare(b[0]));
  let nStdIters = 0, nDegIters = 0;
  for (const r of iterRecords) {
    if (r.type === 'std') nStdIters++;
    else nDegIters++;
  }
  const breakdown: AlignSubtreeBreakdown = {
    logProbSampledPathsFwd,
    postRebuildPaths,
    rewindLogHR,
    logSampledPathsProbRev_usingPsi,
    logSampledPathsProbRev_usingPostRebuild,
    logTargetHistory,
    logTargetHistoryPrime,
    rewindLogHR_mid,
    rewindLogHR_align,
    sumLog_h_1,
    sumLog_h_2,
    sumLog_h_1_mid,
    sumLog_h_2_mid,
    sumLog_h_1_align,
    sumLog_h_2_align,
    iterRecords,
    subtreeBranches: subtreeBranchesArr,
    orderedLeaves: orderedLeavesSnapshot,
    nStdIters,
    nDegIters,
    initialSampledPaths: initialSampledPathsArr,
  };

  void lastStatePath;
  return [history_prime, logHastingsRatio, breakdown];
}

/** Subtree prune-and-regraft with realignment (\prunegraftalign).  The M-H
 *  target ratio is evaluated through `makeTKFLogLikelihood`, whose Felsenstein
 *  column-sum runs on GPU (f32) or CPU/WASM (f64) per the program-wide
 *  `gpuPolicy`; a chain runs end-to-end under one tier (sampler == scorer). */
/** #gibbsspr — per-candidate breakdown of a PruneGraftAlign FORWARD construction,
 *  exposed so {@link GibbsSPR} can form importance weights `W = π(H')/q^F` without
 *  re-deriving the augmented proposal densities.  The forward augmented proposal
 *  density is `q^F = exp(logProbSampledPaths + logProbSplit)` and the reverse is
 *  `q^R = exp(logProbSampledPathsPrime + logProbSplitPrime)` (see the
 *  `\prunegraftalign` Hastings derivation).  `valid` is false when the #76 length
 *  cap fired (then `h_prime === history`) or the forward density underflowed
 *  (then `h_prime` is the computed candidate but logHR collapses to −∞). */
export interface PGAForwardBreakdown {
  h_prime: History;
  logProbSampledPaths: Real;
  logProbSplit: Real;
  logProbSampledPathsPrime: Real;
  logProbSplitPrime: Real;
  logLHPrime: Real;     // logTarget(h_prime)
  logLHistory: Real;    // logTarget(history)
  valid: boolean;
  // ---- w_z (PGAMTM, \secref{prunegraftalign}) augmented-target decomposition ----
  // SplitAndAlign's midpoint + pendant-align densities (fwd) and the reverse
  // SplitAndAlignProb's (rev); the destination/source path-lift SUMS with the
  // single pendant lift removed (destLiftSum = p_1 − L_mx, srcLiftSum = p_2 − L_jx);
  // and the two offset-Jacobian lengths.  These assemble the augmented-target weight
  //   W      = (logLHPrime − logProbAlignFwd) + destLiftSum + log(lenLn) − logProbMidFwd
  //   W_home = (logLHistory − logProbAlignRev) + srcLiftSum + log(lenIk) − logProbMidRev
  // validated DB-exact by _stat_db_pga_mtm_wz.  PruneGraftAlign ignores these.
  logProbMidFwd: Real;
  logProbAlignFwd: Real;
  logProbMidRev: Real;
  logProbAlignRev: Real;
  destLiftSum: Real;
  srcLiftSum: Real;
  lenLn: Real;
  lenIk: Real;
  /** The pendant AlignNodes Forward marginal `getLogForward()` (the m→x realign-marginal),
   *  formerly discarded.  MEASURED relationship (pga-forward-marginal-equivalence.test.ts):
   *
   *    getLogForward  =  logSub(h')  +  indel(m,x branch)          -- whole-tree substitution
   *                                                                   + the PENDANT branch's own indel
   *    logLHPrime     =  getLogForward  +  indel(non-m,x branches) -- the rest of the tree's indel
   *
   *  So it is NOT equal to `logLHPrime − logProbAlignFwd` (that also carries every OTHER branch's
   *  indel; the sampled φ_mx cancels, leaving getLogForward + the non-pendant indel).  It is the
   *  pendant contribution only — obtainable WITHOUT sampling the pendant alignment or building h'
   *  (a linear-space scalar Forward).  The BMTR deferred-pendant / batched-Forward path (P3) reads
   *  THIS and ADDS the non-pendant indel (both pendant-independent) to recover the target term;
   *  it does NOT get the whole weight from getLogForward alone.  `\pgmtm` (non-realign) sets it 0. */
  logAlignMarginalFwd: Real;
}

/** The forward construction of PruneGraftAlign (\algoref{prunegraftalign} lines
 *  1–13) plus the two target likelihoods, returned as a breakdown.  Factored out
 *  of {@link PruneGraftAlign} so both that wrapper and {@link GibbsSPR} share one
 *  implementation; the wrapper reassembles the exact same logHR float expression. */
export async function pruneGraftAlignForward(
  rng: ForkedRng,
  i: Node, j: Node, x: Node,
  l: Node, n: Node,
  history: History,
  l_lm: BranchLength, l_mx: BranchLength,
  bandWidth: Integer,
  params: TKF92Params,
  maxProposalSeqLen: number = Infinity,
  /** F3 Mode-2 (\secref{timevalidspr}): when set, the inserted node m's (m,n)
   *  sub-branch and the merged (i,k) edge take DERIVED lengths from
   *  clockRate·duration instead of the Mode-1 split (`t_ln − l_lm`) and sum
   *  (`l_ij + l_jk`).  The caller passes `l_lm`, `l_mx` derived too.  These feed
   *  the path-lift densities and the likelihood consistently.  Omitted ⇒ Mode 1
   *  bit-for-bit. */
  mode2?: { l_mn: BranchLength; l_ik: BranchLength },
  /** #145B: per-chain target config; absent ⇒ base TKF92 (bit-identical). */
  config?: TargetConfig,
  /** F2.10 minimal realign envelope (\secref{minimalrealignenvelope}): a BUILDER for the
   *  MSA-level pin set (INVARIANT anchor columns) as a pure function of THIS call's base
   *  `history` + invariant attachment `{i,j,k,l,n,x}` (the runner injects
   *  `crossTopologyPersistentPinColumns`; it lives in mcmc-runner.ts, hence the callback —
   *  avoids the circular import).  Built ONCE here and threaded IDENTICALLY into BOTH the
   *  forward `SplitAndAlign` and the reverse `logSplitAndAlignProbDecomposed`, so the per-frame
   *  relay resolution is direction-symmetric (the DB requirement).  Because the builder keys
   *  off THIS call's (base, attachment), the reverse-home weight (evaluated on `h'` with the
   *  reverse attachment) builds its OWN correct env — never the forward's.  Absent ⇒
   *  `envcoords=null` exactly as before ⇒ BIT-IDENTICAL (default OFF). */
  buildMinimalEnv?: (history: History, att: { i: Node; j: Node; k: Node; l: Node; n: Node; x: Node }) => EnvelopeCoordinates,
  /** Perf: the target log-likelihood of `history` (the base).  It is INDEPENDENT of this
   *  candidate's length tuple — the same value for every length-try on the same base — so a
   *  multiple-try caller (reattachMTM) computes it ONCE per stratum and passes it here to avoid the
   *  redundant full-tree re-evaluation per candidate.  BIT-IDENTICAL: it must equal
   *  `makeTargetLogLikelihood(params, config)(history)` (same params/config/history), so the only
   *  effect is skipping the recompute.  Omitted ⇒ computed here as before. */
  precomputedLogLHistory?: Real,
  /** BMTR single-target amortized-peel seam: pre-computed content-keyed peels of the FORWARD target
   *  edge (l,n) and the REVERSE re-split edge (i,k), both over the SAME contracted tree.  When
   *  present, m's `seqm` profile is read from the peel (via the split-fraction u) in both the forward
   *  `SplitAndAlign` and reverse `logSplitAndAlignProbDecomposed` instead of a per-candidate re-peel.
   *  Omitted ⇒ everything falls through to `logHistoryRootPSWM` ⇒ BIT-IDENTICAL (so all
   *  non-reattachMTM callers are unaffected). */
  peels?: { fwdPeel: ContentKeyedEdgePeel; revPeel: ContentKeyedEdgePeel },
  /** Phase 1 (doc/proposals/incremental-subst-clv.md) — the up-down-accelerated substitution `logSub(h_prime)` for
   *  the realigned h′ (`carried-clv.ts:scoreExternalHPrime`).  When present, `logLHPrime` is
   *  `computeLogIndel(h_prime) + substLogSubFast(h_prime, m, l, n)` instead of the full-peel
   *  `logTarget(h_prime)`.  The CALLER supplies it ONLY for the plain-Q, untempered, no-factor-override
   *  base case (where `logTarget = logIndel + logSub` and `logSub = computeLogSub`), so the fast path is
   *  bit-parity (~1e-12) with the full peel.  Omitted ⇒ full `logTarget` ⇒ BIT-IDENTICAL. */
  substLogSubFast?: (hp: History, m: Node, l: Node, n: Node) => Real,
): Promise<PGAForwardBreakdown> {
  const { tree } = history;
  const guideMSA = BuildMSA(history);
  const k = Children(j, tree, i).find((c) => c !== x);
  if (k === undefined) throw new Error('Sibling node k not found');
  // Forward auxiliary paths. (l,n) is included so SamplePaths returns the
  // source target-branch lift P(phi_ln | a_ln) into logProbSampledPaths
  // (the forward p_2); see \prunegraftalign Hastings-ratio derivation.
  const tempTree = new Set<BranchKey>([
    makeBranchKey(i, j), makeBranchKey(j, k), makeBranchKey(j, x), makeBranchKey(l, n),
  ]);
  const [sampledPaths, logProbSampledPaths] = SamplePaths(rng, tempTree, i, history, params);
  // #76 — early-reject an over-length proposal before the O(L²) realignment
  // (the runner's post-acceptance cap would revert it anyway).
  if (Number.isFinite(maxProposalSeqLen) && maxProposedNodeLen(sampledPaths) > maxProposalSeqLen) {
    return {
      h_prime: history, logProbSampledPaths, logProbSplit: -Infinity,
      logProbSampledPathsPrime: -Infinity, logProbSplitPrime: -Infinity,
      logLHPrime: NaN, logLHistory: NaN, valid: false,
      logProbMidFwd: -Infinity, logProbAlignFwd: -Infinity,
      logProbMidRev: -Infinity, logProbAlignRev: -Infinity,
      destLiftSum: -Infinity, srcLiftSum: -Infinity, lenLn: NaN, lenIk: NaN, logAlignMarginalFwd: 0,
    };
  }
  const [history_j, history_x, _l_jx, _a_jx] = DeleteBranch(j, x, history);
  const [history_ik, _l_ij, _history_j_merged] = MergeBranches(i, j, k, history_j);
  void _l_jx; void _a_jx; void _l_ij; void _history_j_merged;
  // F3 Mode-2: override the merged (i,k) length with the DERIVED clockRate·dur
  // (MergeBranches set the Mode-1 sum l_ij+l_jk).  Both the reverse path-lift
  // p_1 (logProbSampledPathsPrime, which lifts φ_ik) and logLHPrime read this
  // length off h_prime, so it must be corrected BEFORE those evaluations — i.e.
  // here, since SplitAndAlign carries history_ik's branch lengths into h_prime
  // unchanged on the untouched (i,k) edge.
  if (mode2 !== undefined) {
    history_ik.branchLength.set(makeBranchKey(i, k), mode2.l_ik);
  }
  const m = j;
  // Preserve m's original name across SplitBranch so nodeName stays consistent
  // (matches the sync PruneGraftAlign at line ~2300 and rewindIterStd
  // at line ~2432; without this, isValidHistory occasionally rejects h_prime
  // because the post-PGA nodeName ends up size-mismatched after the AddBranch
  // merges in SplitBranch).
  const nameForM_pg = history.nodeName.nodeToName.get(m);
  // phi_ln now comes from SamplePaths (which placed it in sampledPaths and
  // booked its density into logProbSampledPaths above), replacing the old
  // standalone AlignTraceback whose density was discarded.
  const phi_ln = sampledPaths.get(l, n)!;
  /* ⛔⛔ BUG — FIXED IN RUST, NOT HERE (2026-12-13; deliberate tier divergence, the TS is being
   * retired).  Rust: `prune_graft_align_forward` builds a SECOND set, `pin_cols_rev`, from `h_prime`.
   * Spec: \secref{minimalrealignenvelope} (amended 2026-12-12) + \algoref{pincolumns}.
   *
   * ONE pin set is built here and threaded into BOTH the forward SplitAndAlign and the reverse
   * logSplitAndAlignProbDecomposed.  That is wrong: the realign RE-SAMPLES a_mx, so H' can carry an
   * (m,x) match that H does not, and the reverse kernel sited at H' would PIN that match and be
   * unable to un-make it — q(H'->H) = 0 — while this code scores a FINITE reverse density.  The pin
   * set is a function of the state the direction being scored proposes FROM, not of the invariant
   * attachment, so the forward must use P(H) and the reverse P(H').
   *
   * ⚠ Scoring the reverse under the FORWARD set cannot even fail loudly: P(H) is a subset of the
   * existing matches of a_jx(H), which the old path satisfies BY CONSTRUCTION, so
   * logAlignNodesProb's membership guard can never fire on it.
   *
   * ⛔ The pin PREDICATE in `crossTopologyPersistentPinColumns` is independently wrong too — see the
   * banner on that function.  Built from THIS call's (history, {i,j,k,l,n,x}); absent ⇒ null ⇒
   * bit-identical to the pre-F2.10 realign. */
  const envcoords: EnvelopeCoordinates = buildMinimalEnv ? buildMinimalEnv(history, { i, j, k, l, n, x }) : null;
  // F2.10 on-path relay (\makepairguide): forward uses the endpoint of (l,n) on x's side
  // computed on the ORIGINAL tree (where (l,n) is an edge and x is present).
  const relayFwd = nearFarEndpoints(history.tree, x, l, n)[0];
  // BMTR amortized-peel split fractions (only used when `peels` supplied).  Forward: the FORWARD
  // target edge is (l,n) on the contracted `history_ik`, m spliced at fraction l_lm/ℓ_ln from l.
  // Reverse: the reverse re-split edge is (i,k) on the base `history`, m at l_ij/(l_ij+l_jk) from i.
  let uFwd: number | undefined, uRev: number | undefined;
  if (peels !== undefined) {
    const ell_ln = history_ik.branchLength.get(makeBranchKey(l, n))!;
    uFwd = l_lm / ell_ln;
    const l_ij = history.branchLength.get(makeBranchKey(i, j))!;
    const l_jk = history.branchLength.get(makeBranchKey(j, k))!;
    uRev = l_ij / (l_ij + l_jk);
  }
  const [phi_lm, phi_mn, phi_mx, h_prime, logProbSplit, logProbMidFwd, logProbAlignFwd, logAlignMarginalFwd] = await SplitAndAlign(
    rng, l, m, n, x, history_ik, history_x, phi_ln, l_lm, l_mx,
    guideMSA, bandWidth, envcoords, params, nameForM_pg, mode2?.l_mn, relayFwd,
    peels?.fwdPeel, uFwd,
  );
  const phi_ik = ComposeSmideStatePaths(sampledPaths.get(i, j)!, sampledPaths.get(j, k)!);
  // Reverse uses the endpoint of the merged (i,k) edge on x's side computed on h_prime
  // (where (i,k) is an edge and x is present at m).
  const relayRev = nearFarEndpoints(h_prime.tree, x, i, k)[0];
  const [logProbSplitPrime, logProbMidRev, logProbAlignRev] = await logSplitAndAlignProbDecomposed(
    i, j, k, x, history, phi_ik,
    sampledPaths.get(i, j)!, sampledPaths.get(j, k)!, sampledPaths.get(j, x)!,
    BuildMSA(h_prime), bandWidth, envcoords, params, relayRev,
    peels?.revPeel, uRev,
  );
  // Reverse auxiliary paths. (i,k) is included — with its path the composite
  // phi_ik = phi_ij ∘ phi_jk — so logSampledPathsProb returns the destination
  // merged-branch lift P(phi_ik | a_ik) into the reverse p_1; see the
  // \prunegraftalign Hastings-ratio derivation.
  const tempTreePrime = new Set<BranchKey>([
    makeBranchKey(l, m), makeBranchKey(m, n), makeBranchKey(m, x), makeBranchKey(i, k),
  ]);
  const proposedPaths = new BranchPaths();
  proposedPaths.set(l, m, phi_lm);
  proposedPaths.set(m, n, phi_mn);
  proposedPaths.set(m, x, phi_mx);
  proposedPaths.set(i, k, phi_ik);
  const logProbSampledPathsPrime = logSampledPathsProb(tempTreePrime, l, h_prime, proposedPaths, params);
  const logTarget = makeTargetLogLikelihood(params, config);
  // Phase 1: the fast substitution `logSub(h_prime)` via the up-down scorer + the base indel, in place
  // of the full-tree `logTarget(h_prime)` re-peel — supplied by the caller ONLY when the target is the
  // plain-Q, untempered, no-override base case (so `logTarget = computeLogIndel + computeLogSub`).
  const logLHPrime = substLogSubFast !== undefined
    ? computeLogIndel(h_prime, { ...params, temperature: 1, temperatureSub: 1, temperatureIndel: 1 })
        + substLogSubFast(h_prime, m, l, n)
    : await logTarget(h_prime);
  // `logLHistory` is the base's likelihood — the SAME for every length-try on this base, so a
  // multiple-try caller supplies it precomputed (see the param doc) to skip the redundant recompute.
  const logLHistory = precomputedLogLHistory !== undefined ? precomputedLogLHistory : await logTarget(history);
  const valid = Number.isFinite(logProbSplit) && Number.isFinite(logProbSampledPaths);
  // w_z decomposition: strip the single pendant lift from each path-lift sum so the
  // destination/source SUMS are the augmented-target factors of the PGAMTM weight.
  // L_mx scored with root l (matching p_1's orientation); L_jx with root i (p_2's).
  const L_mx = logSampledPathsProb(new Set<BranchKey>([makeBranchKey(m, x)]), l, h_prime, proposedPaths, params);
  const L_jx = logSampledPathsProb(new Set<BranchKey>([makeBranchKey(j, x)]), i, history, sampledPaths, params);
  const destLiftSum = logProbSampledPathsPrime - L_mx;   // L_lm + L_mn + L_ik
  const srcLiftSum = logProbSampledPaths - L_jx;          // L_ij + L_jk + L_ln
  const lenLn = history.branchLength.get(makeBranchKey(l, n))!;
  const lenIk = mode2 !== undefined
    ? mode2.l_ik
    : history.branchLength.get(makeBranchKey(i, j))! + history.branchLength.get(makeBranchKey(j, k))!;
  return {
    h_prime, logProbSampledPaths, logProbSplit,
    logProbSampledPathsPrime, logProbSplitPrime,
    logLHPrime, logLHistory, valid,
    logProbMidFwd, logProbAlignFwd, logProbMidRev, logProbAlignRev,
    destLiftSum, srcLiftSum, lenLn, lenIk, logAlignMarginalFwd,
  };
}

/**
 * M3b deferred-pendant SCORING forward (\secref{deferredpendant}, Phase A): the perf-optimal
 * per-candidate forward for the deferred move — samples ONLY the midpoint (no per-candidate
 * pendant `AlignNodes` traceback, no `logLHPrime` Felsenstein), so the caller scores the candidate
 * by the pendant MARGINAL (`deferredReattachWeightFromSplit`) and samples the pendant for the WINNER
 * alone.  Same SamplePaths/prune/mid/lift machinery as {@link pruneGraftAlignForward}; the ONLY
 * differences are: (1) `SampleMidpoint` in place of `SplitAndAlign` (the pendant is deferred), (2) a
 * placeholder no-match pendant so `h_prime` is a valid full history for the branch-length prior (it is
 * REPLACED by the winner's sampled pendant post-selection), (3) the lifts exclude the pendant path
 * (`destLiftSum` = `L_lm+L_mn+L_ik`, no `L_mx` to strip), (4) `logLHPrime/logLHistory/logProbAlign*`
 * unused (the deferred weight is pendant-marginal).  DB-equivalent to the correctness-first deferred
 * move (validated by `deferred-reattach-move` + `_stat_db_deferred_reattach`).
 */
export async function pruneGraftDeferredForward(
  rng: ForkedRng,
  i: Node, j: Node, x: Node, l: Node, n: Node,
  history: History, l_lm: BranchLength, l_mx: BranchLength,
  params: TKF92Params, maxProposalSeqLen: number = Infinity,
  mode2?: { l_mn: BranchLength; l_ik: BranchLength },
): Promise<PGAForwardBreakdown> {
  const { tree } = history;
  const k = Children(j, tree, i).find((c) => c !== x);
  if (k === undefined) throw new Error('Sibling node k not found');
  const invalid = (): PGAForwardBreakdown => ({
    h_prime: history, logProbSampledPaths: -Infinity, logProbSplit: -Infinity,
    logProbSampledPathsPrime: -Infinity, logProbSplitPrime: -Infinity,
    logLHPrime: NaN, logLHistory: NaN, valid: false,
    logProbMidFwd: -Infinity, logProbAlignFwd: 0, logProbMidRev: -Infinity, logProbAlignRev: 0,
    destLiftSum: -Infinity, srcLiftSum: -Infinity, lenLn: NaN, lenIk: NaN, logAlignMarginalFwd: 0,
  });
  const tempTree = new Set<BranchKey>([
    makeBranchKey(i, j), makeBranchKey(j, k), makeBranchKey(j, x), makeBranchKey(l, n),
  ]);
  const [sampledPaths, logProbSampledPaths] = SamplePaths(rng, tempTree, i, history, params);
  if (Number.isFinite(maxProposalSeqLen) && maxProposedNodeLen(sampledPaths) > maxProposalSeqLen) return invalid();
  const [history_j, history_x] = DeleteBranch(j, x, history);
  const [history_ik] = MergeBranches(i, j, k, history_j);
  if (mode2 !== undefined) history_ik.branchLength.set(makeBranchKey(i, k), mode2.l_ik);
  const m = j;
  const nameForM_pg = history.nodeName.nodeToName.get(m);
  const phi_ln = sampledPaths.get(l, n)!;
  // (1) sample the midpoint ONLY (no AlignNodes) — the pendant is deferred to the winner.
  const [phi_lm, phi_mn, h_m, logProbMidFwd] = SampleMidpoint(
    rng, l, m, n, history_ik, phi_ln, l_lm, params, nameForM_pg, mode2?.l_mn);
  // (2) placeholder no-match pendant ⇒ h_prime is a valid full history (prior includes l_mx).
  const Lm = h_m.seqLen.get(m) ?? 0, Lx = history_x.seqLen.get(x) ?? 0;
  const emptyMx = new PairwiseAlignment([], Lm, Lx);
  const h_prime = AddBranch(m, x, h_m, history_x, l_mx, emptyMx);
  const phi_ik = ComposeSmideStatePaths(sampledPaths.get(i, j)!, sampledPaths.get(j, k)!);
  const logProbMidRev = logSampledMidpointPathProb(i, j, k, history, phi_ik, sampledPaths.get(i, j)!, sampledPaths.get(j, k)!, params);
  // (3) lifts EXCLUDE the pendant path (destLiftSum = L_lm+L_mn+L_ik directly).
  const tempTreePrime = new Set<BranchKey>([makeBranchKey(l, m), makeBranchKey(m, n), makeBranchKey(i, k)]);
  const proposedPaths = new BranchPaths();
  proposedPaths.set(l, m, phi_lm); proposedPaths.set(m, n, phi_mn); proposedPaths.set(i, k, phi_ik);
  const destLiftSum = logSampledPathsProb(tempTreePrime, l, h_prime, proposedPaths, params);
  const L_jx = logSampledPathsProb(new Set<BranchKey>([makeBranchKey(j, x)]), i, history, sampledPaths, params);
  const srcLiftSum = logProbSampledPaths - L_jx;   // L_ij + L_jk + L_ln
  const lenLn = history.branchLength.get(makeBranchKey(l, n))!;
  const lenIk = mode2 !== undefined ? mode2.l_ik
    : history.branchLength.get(makeBranchKey(i, j))! + history.branchLength.get(makeBranchKey(j, k))!;
  const valid = Number.isFinite(logProbMidFwd) && Number.isFinite(logProbSampledPaths);
  return {
    h_prime, logProbSampledPaths, logProbSplit: logProbMidFwd,
    logProbSampledPathsPrime: destLiftSum, logProbSplitPrime: logProbMidRev,
    logLHPrime: NaN, logLHistory: NaN, valid,
    logProbMidFwd, logProbAlignFwd: 0, logProbMidRev, logProbAlignRev: 0,
    destLiftSum, srcLiftSum, lenLn, lenIk, logAlignMarginalFwd: 0,
  };
}

/**
 * M3b: sample the WINNER's pendant against its OWN sampled midpoint (\secref{deferredpendant}, Phase A).
 * `hPrimePlaceholder` is the winner's `pruneGraftDeferredForward` output (h_m + placeholder no-match
 * pendant).  Strip the placeholder, and draw the real `(m,x)` pendant from `AlignNodes`' Forward — the
 * EXACT conditional `π(φ_mx | m)` given the winner's midpoint (the RB-firewall Gibbs draw: it does NOT
 * enter the MTM acceptance, which uses the pendant-marginal weight).  Same guide/envelope as
 * {@link SplitAndAlign}'s pendant step, so the resulting `h'` is exactly a sampled reattachment.
 */
export async function sampleDeferredWinnerPendant(
  rng: ForkedRng, j: Node, x: Node, l: Node, n: Node,
  originalHistory: History, hPrimePlaceholder: History, bandWidth: Integer, params: TKF92Params,
): Promise<History> {
  const m = j;
  const [h_m, h_x, l_mx] = DeleteBranch(m, x, hPrimePlaceholder);
  const guideMSA = BuildMSA(originalHistory);
  const relayFwd = nearFarEndpoints(originalHistory.tree, x, l, n)[0];
  const [guidepair, envcoords_mx] = MakePairGuide(l, m, n, x, h_m, guideMSA, null, relayFwd);
  const [, realHPrime] = await AlignNodes(rng, m, x, h_m, h_x, l_mx, guidepair, bandWidth, envcoords_mx, params);
  return realHPrime;
}

/** Non-realigning forward construction (\prunegraft / \pgmtm): carries the pendant
 *  alignment through (`a_mx = a_mj∘a_jx`, with the two size-equality guards) and
 *  uses {@link SampleMidpoint} (no AlignNodes / Forward).  Returns a
 *  {@link PGAForwardBreakdown} with `logProbAlignFwd/Rev = 0` and
 *  `destLiftSum`/`srcLiftSum` the bare path-lift sums (no pendant path), so
 *  {@link reattachMTM}'s w_z weight formulas give the PGMTM weight (plain target,
 *  no pendant marginal).  `valid=false` when a carry-through guard fails. */
export async function pruneGraftForward(
  rng: ForkedRng,
  i: Node, j: Node, x: Node, l: Node, n: Node,
  history: History, l_lm: BranchLength, l_mx: BranchLength,
  params: TKF92Params, maxProposalSeqLen: number = Infinity,
  /** #145B: per-chain target config; absent ⇒ base TKF92 (bit-identical). */
  config?: TargetConfig,
): Promise<PGAForwardBreakdown> {
  const { tree } = history;
  const k = Children(j, tree, i).find((c) => c !== x);
  if (k === undefined) throw new Error('Sibling node k not found');
  const m = j;
  const msa = BuildMSA(history);
  const a_jl = GetPair(msa, j, l);
  const tempTree = new Set<BranchKey>([makeBranchKey(i, j), makeBranchKey(j, k), makeBranchKey(l, n)]);
  const [sampledPaths, logProbSampledPaths] = SamplePaths(rng, tempTree, i, history, params);
  const invalid = (): PGAForwardBreakdown => ({
    h_prime: history, logProbSampledPaths, logProbSplit: -Infinity,
    logProbSampledPathsPrime: -Infinity, logProbSplitPrime: -Infinity,
    logLHPrime: NaN, logLHistory: NaN, valid: false,
    logProbMidFwd: -Infinity, logProbAlignFwd: 0, logProbMidRev: -Infinity, logProbAlignRev: 0,
    destLiftSum: -Infinity, srcLiftSum: -Infinity, lenLn: NaN, lenIk: NaN, logAlignMarginalFwd: 0,
  });
  if (Number.isFinite(maxProposalSeqLen) && maxProposedNodeLen(sampledPaths) > maxProposalSeqLen) return invalid();
  const [history_j, history_x, _l_jx, a_jx] = DeleteBranch(j, x, history);
  void _l_jx;
  if (a_jl.size() !== a_jx.size()) return invalid();           // guard 1: j-l matches j-x
  const [history_ik] = MergeBranches(i, j, k, history_j);
  const nameForM = history.nodeName.nodeToName.get(m);
  const [phi_lm, phi_mn, h_m, logProbMid] = SampleMidpoint(rng, l, m, n, history_ik, sampledPaths.get(l, n)!, l_lm, params, nameForM);
  const a_lm = StatePathToPairAlign(new TKF92JointPairHMM(params, l_lm), phi_lm);
  const a_mj = a_jl.compose(a_lm).transpose();
  if (a_mj.size() !== a_jx.size()) return invalid();           // guard 2: m-j matches j-x
  const a_mx = a_mj.compose(a_jx);
  const h_prime = AddBranch(m, x, h_m, history_x, l_mx, a_mx);
  const phi_ik = ComposeSmideStatePaths(sampledPaths.get(i, j)!, sampledPaths.get(j, k)!);
  const log_h2 = logSampledMidpointPathProb(i, j, k, history, phi_ik, sampledPaths.get(i, j)!, sampledPaths.get(j, k)!, params);
  const tempTreePrime = new Set<BranchKey>([makeBranchKey(l, m), makeBranchKey(m, n), makeBranchKey(i, k)]);
  const proposedPaths = new BranchPaths();
  proposedPaths.set(l, m, phi_lm); proposedPaths.set(m, n, phi_mn); proposedPaths.set(i, k, phi_ik);
  const logProbSampledPathsPrime = logSampledPathsProb(tempTreePrime, l, h_prime, proposedPaths, params);
  const logTarget = makeTargetLogLikelihood(params, config);
  const logLHPrime = await logTarget(h_prime);
  const logLHistory = await logTarget(history);
  const valid = Number.isFinite(logProbMid) && Number.isFinite(logProbSampledPaths);
  const lenLn = history.branchLength.get(makeBranchKey(l, n))!;
  const lenIk = history.branchLength.get(makeBranchKey(i, j))! + history.branchLength.get(makeBranchKey(j, k))!;
  return {
    h_prime, logProbSampledPaths, logProbSplit: logProbMid,
    logProbSampledPathsPrime, logProbSplitPrime: log_h2,
    logLHPrime, logLHistory, valid,
    logProbMidFwd: logProbMid, logProbAlignFwd: 0, logProbMidRev: log_h2, logProbAlignRev: 0,
    destLiftSum: logProbSampledPathsPrime, srcLiftSum: logProbSampledPaths,
    lenLn, lenIk, logAlignMarginalFwd: 0,
  };
}

/**
 * Near endpoint of candidate edge `(l,n)` for a prune of `x`: the endpoint on `x`'s
 * side when `(l,n)` is cut — equivalently the one reached FIRST walking out from `x`
 * (the shorter of the two `x→·` paths, since `l` and `n` differ by exactly the
 * `(l,n)` edge).  Returns `[near, far]`.  The candidate's `l`/`n` labelling cannot be
 * trusted: when `(l,n)` lies on the path from the prune toward the root, `n` is the
 * near one.
 */
export function nearFarEndpoints(tree: Tree, x: Node, l: Node, n: Node): [Node, Node] {
  const blocked = makeBranchKey(l, n);
  const seen = new Set<Node>([x]);
  const stack: Node[] = [x];
  while (stack.length) {
    const v = stack.pop()!;
    for (const bk of tree) {
      if (bk === blocked) continue;                 // never cross the (l,n) edge
      const [a, b] = parseBranch(bk);
      let w = -1;
      if (a === v) w = b; else if (b === v) w = a; else continue;
      if (w === l) return [l, n];
      if (w === n) return [n, l];
      if (!seen.has(w)) { seen.add(w); stack.push(w); }
    }
  }
  return [l, n];                                     // fallback (x disconnected — shouldn't happen)
}

/**
 * Construct the carried-homology regraft history `h'` for pruning `(j,x)` and
 * reattaching `x` at the MIDPOINT `m` of edge `(l,n)` — the deterministic
 * attachment-score construction (\secref{attachpolicy}).  No RNG: the proposal
 * distribution must not contain one.
 *
 * `m` sits at the geometric midpoint (`ℓ_em = ℓ_mf = ½ℓ_ef`, `f` the far endpoint),
 * and `x`'s matches CARRY THROUGH the NEAR endpoint `e` to `m`: `m` duplicates `e`
 * (all-match `a_em`), so the pendant `a_mx = a_xe` is the transitive homology of `x`
 * to `e` (its matches to the nearest endpoint, with the final `e→m` stub all-match),
 * and the far endpoint keeps `a_mf = a_ef`.  `a_xe` is a projection of the current
 * MSA onto `{x,e}` — always defined, no reversibility/size guard (that guard is the
 * correct invariant for the \prunegraft MOVE, not for a proposal score).
 *
 * Shared by {@link pruneGraftCarriedLogSub} (the reference scorer) and the optimized
 * {@link makeCarriedCLVScorer} so both peel the IDENTICAL history.  Returns the
 * regraft plus the pieces the optimized scorer reuses (`history_ik` = contracted
 * tree T′, `history_x` = pendant subtree X, `m` = attachment node id), or `null` if
 * the surgery is impossible (no sibling `k`, or the edge has no length).
 */
export function buildCarriedHPrime(
  i: Node, j: Node, x: Node, l: Node, n: Node,
  history: History, l_em: BranchLength, l_mx: BranchLength,
): { h_prime: History, history_ik: History, history_x: History, m: Node } | null {
  const { tree } = history;
  const k = Children(j, tree, i).find((c) => c !== x);
  if (k === undefined) return null;
  const l_ef = history.branchLength.get(makeBranchKey(l, n));
  if (l_ef === undefined) return null;
  const m = j;
  const [e, f] = nearFarEndpoints(tree, x, l, n);    // carry x's matches through the NEAR endpoint e
  const msa = BuildMSA(history);
  const a_ex = GetPair(msa, e, x);                   // m → x   (m duplicates e)
  const a_ef = GetPair(msa, e, f);                   // m → f
  const seqLen_e = history.seqLen.get(e) ?? 0;
  const idPairs: [number, number][] = [];
  for (let p = 0; p < seqLen_e; p++) idPairs.push([p, p]);
  const a_em = new PairwiseAlignment(idPairs, seqLen_e, seqLen_e);   // e → m all-match (the final stub)
  const [history_j, history_x] = DeleteBranch(j, x, history);
  const [history_ik] = MergeBranches(i, j, k, history_j);
  const nameForM = history.nodeName.nodeToName.get(m);
  // geometric midpoint: t_em = l_em (= ½ℓ_ef passed in), t_mf = ℓ_ef − l_em.
  const h_m = SplitBranch(e, m, f, history_ik, l_em, l_ef - l_em, seqLen_e, a_em, a_ef, nameForM);
  const h_prime = AddBranch(m, x, h_m, history_x, l_mx, a_ex);
  return { h_prime, history_ik, history_x, m };
}

/**
 * Carried-homology regraft SUBSTITUTION score for the likelihood-weighted attachment
 * proposal (\secref{attachpolicy}): the substitution (Felsenstein) log-likelihood of
 * the deterministic carried regraft {@link buildCarriedHPrime} (bali-phy's
 * `heated_likelihood` with `preserve_homology`), or −∞ if it cannot be built.  A pure
 * deterministic function of `(i,j,x,l,n,history,…)` — NO rng — so the selection
 * density at sample time and the Hastings normalisers recomputed at accept time are
 * the same arithmetic on the same inputs and agree exactly.
 */
export async function pruneGraftCarriedLogSub(
  i: Node, j: Node, x: Node, l: Node, n: Node,
  history: History, l_em: BranchLength, l_mx: BranchLength,
  params: TKF92Params,
): Promise<Real> {
  try {
    const built = buildCarriedHPrime(i, j, x, l, n, history, l_em, l_mx);
    if (built === null) return -Infinity;
    const { logSub } = makeTKFLogLikelihoodComponents(params)(built.h_prime);
    return Number.isFinite(logSub) ? logSub : -Infinity;
  } catch {
    return -Infinity;
  }
}

export async function PruneGraftAlign(
  rng: ForkedRng,
  i: Node, j: Node, x: Node,
  l: Node, n: Node,
  history: History,
  l_lm: BranchLength, l_mx: BranchLength,
  bandWidth: Integer,
  params: TKF92Params,
  /** #76 — reject (logHR = −∞) before the expensive realignment if the sampled
   *  paths imply any node sequence longer than this.  Default Infinity (off).
   *  DB-identical to the runner's post-acceptance length-cap reversion. */
  maxProposalSeqLen: number = Infinity,
): Promise<[History, Real]> {
  const bd = await pruneGraftAlignForward(
    rng, i, j, x, l, n, history, l_lm, l_mx, bandWidth, params, maxProposalSeqLen,
  );
  // Forward-density underflow guard (see PruneGraft): PGA inserts the same
  // fresh random midpoint (l_lm = u*l_ln) via SplitAndAlign, so logProbSplit
  // (the forward midpoint + AlignNodes density) can underflow to log -Infinity
  // at a near-zero split sub-branch.  Reject the degenerate forward proposal;
  // a NaN from the target likelihood still surfaces loudly.  (The #76 length-cap
  // path returns valid=false with h_prime===history, reproducing the old
  // `return [history, -Infinity]`.)  Float expression preserved EXACTLY so the
  // branch-length-migration bit-identical golden still holds.
  const logHastingsRatio = !bd.valid
    ? -Infinity
    : (bd.logProbSplitPrime - bd.logProbSplit)
      + (bd.logProbSampledPathsPrime - bd.logProbSampledPaths)
      + (bd.logLHPrime - bd.logLHistory);
  return [bd.h_prime, logHastingsRatio];
}

// ============================================================
// Tree-length moves (branch-length proposals).  Moved here from the runner so
// all MCMC moves live in one module.  These return only the proposal-density
// Q-ratio; the runner adds the target log-likelihood ratio.
// ============================================================

/**
 * Tree-scaling move: multiply every branch length by α = exp(U(−A, A)).
 * Kernel-side Hastings ratio is n·logα (n = #branches); the runner adds the
 * target ratio.  See LaTeX §"Tree scaling".
 *
 * F3.2 migration Stage B: returns the new branch lengths via
 * `proposedBranchLengths` rather than mutating `h_prime.branchLength`.
 * The runner assembles `h_prime` by wrapping the map in an extraPatch
 * and reading via `branchLengthsFromState`.  `h_prime.branchLength` IS
 * also populated (set to `proposedBranchLengths`) for backward compat
 * with downstream code that hasn't migrated yet (Felsenstein +
 * Pair-HMM read `history.branchLength.get(b)` directly).
 */
export function TreeScaling(
    rng: RandomNumberGenerator,
    history: History,
    logScaleBound: number
): { h_prime: History; proposedBranchLengths: BranchLengthMap; logHastingsRatio: Real } {
    const logAlpha = (rng() * 2 - 1) * logScaleBound;
    const alpha = Util.exp(logAlpha);

    const newBranchLengths = new Map(history.branchLength);
    for (const [bk, len] of newBranchLengths) {
        newBranchLengths.set(bk, len * alpha);
    }

    const h_prime: History = {
        ...history,
        branchLength: newBranchLengths
    };

    const nBranches = history.tree.size;
    const logHastingsRatio = nBranches * logAlpha;

    return { h_prime, proposedBranchLengths: newBranchLengths, logHastingsRatio };
}

/**
 * Branch-sliding move: redistribute length between two adjacent branches sharing
 * an internal node.  Samples internal node j, two neighbours i,k, and u~U(0,1),
 * then B'_{ij}=u·(B_{ij}+B_{jk}), B'_{jk}=(1−u)·(B_{ij}+B_{jk}).  Symmetric, so
 * the proposal Hastings ratio is 0.  Node/neighbour enumeration is canonical
 * (sorted by id) so the proposal is invariant to Set insertion order — required
 * for bit-exact snapshot/resume (see SampleSubtree).
 */
export function BranchSliding(
    rng: RandomNumberGenerator,
    history: History
): { h_prime: History; proposedBranchLengths: BranchLengthMap; logHastingsRatio: Real } | null {
    const nodes = GetTreeNodes(history.tree);
    const internalNodes: Node[] = [];
    for (const n of nodes) {
        if (degree(n, history.tree) >= 2) {
            internalNodes.push(n);
        }
    }
    if (internalNodes.length === 0) return null;
    internalNodes.sort((a, b) => a - b);

    const j = internalNodes[Math.floor(rng() * internalNodes.length)];

    const neighbors: Node[] = [];
    for (const bk of history.tree) {
        const [u, v] = parseBranch(bk);
        if (u === j) neighbors.push(v);
        else if (v === j) neighbors.push(u);
    }
    if (neighbors.length < 2) return null;
    neighbors.sort((a, b) => a - b);

    const idx1 = Math.floor(rng() * neighbors.length);
    let idx2 = Math.floor(rng() * (neighbors.length - 1));
    if (idx2 >= idx1) idx2++;
    const i = neighbors[idx1];
    const k = neighbors[idx2];

    const bk_ij = makeBranchKey(i, j);
    const bk_jk = makeBranchKey(j, k);
    const l_ij = history.branchLength.get(bk_ij);
    const l_jk = history.branchLength.get(bk_jk);
    if (l_ij === undefined || l_jk === undefined) return null;

    const totalLen = l_ij + l_jk;
    const u = rng();

    const newBranchLengths = new Map(history.branchLength);
    newBranchLengths.set(bk_ij, u * totalLen);
    newBranchLengths.set(bk_jk, (1 - u) * totalLen);

    const h_prime: History = {
        ...history,
        branchLength: newBranchLengths
    };

    return { h_prime, proposedBranchLengths: newBranchLengths, logHastingsRatio: 0 };
}
