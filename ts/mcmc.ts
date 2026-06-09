import { Integer, Real, RandomNumberGenerator, fisherYatesShuffle, logSumExp, Util } from "./mathutil";
import { PairwiseAlignment } from "./pairalign";
import { Node, Tree, BranchKey, parseBranch, Parent, Children, SubtreeBranches, BranchLength, GetTreeNodes, makeBranchKey, serializeBranchKey, degree  } from "./tree";
import { AlignTraceback, logPathTransProb, logPairAlignGapProb, StripPath, StatePathToPairAlign, DescendantLength } from "./hmm";
import { MSA, ColumnResidues, GetPair } from "./msa";
import { History, BuildMSA, AddBranch, DeleteBranch, SplitBranch, MergeBranches, MakeEnvelope, MakePairGuide, EnvelopeCoordinates, PairwiseEnvelopeCoordinates, GetPairwiseEnvelopeCoordinates } from "./history";
import { TKF92Params, TKF92JointPairHMM, TriadHMM, TriadElim, TriadForwardMatrix, TriadRestoreNullState, SplitTriadPath, ComposeTriadPath, TriadStateIndex, TriadGapBlockMatrix, buildTriadGapHMM, MidAlphabetSymIndex, tkf92MarginalLengthLogProb, getTempSub, getTempIndel } from "./tkf";
import { ComposeSmideStatePaths, SmideForwardMatrix, SmideStatePath, TransposeSmideStatePath, SmideStateIndex } from "./smide";
import { ColumnLogProb, logHistoryRootPSWM, precomputeFelsensteinParams } from "./felsenstein";
import { felsensteinMSALogLikelihood, felsensteinMSALogLikelihoodAsync } from "./wasm/felsenstein-wasm";
import { makeSmideForward, makeSmideForwardAsync } from "./wasm/smide-wasm";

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

  const nodes = GetTreeNodes(tree);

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
function branchAncDesc(m: Node, n: Node, tree: Tree, rootNode: Node): [Node, Node] {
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

  for (const branch of subtree) {
    const [m, n] = parseBranch(branch);
    const [ancestor, descendant] = branchAncDesc(m, n, history.tree, rootNode);

    const branchLength = history.branchLength.get(makeBranchKey(ancestor, descendant))!;
    const jointHMM = new TKF92JointPairHMM(params, branchLength);

    const statePath = statePaths.get(ancestor, descendant)!;
    const alignment = history.pairwise.get(ancestor, descendant)!;
    const seqLenAncestor = history.seqLen.get(ancestor)!;
    const seqLenDescendant = history.seqLen.get(descendant)!;

    logProb += logPathTransProb(jointHMM, statePath) - logPairAlignGapProb(jointHMM, alignment, seqLenAncestor, seqLenDescendant);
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
): [SmideStatePath, SmideStatePath, History, Real] {
  const t_ln = h_ln.branchLength.get(makeBranchKey(l, n))!;
  const t_mn = t_ln - t_lm;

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
 * @see TriadGapBlockMatrix (for the alignment-level analogue)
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
  const result = logPathProb_1 - logForwardLikelihood;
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


/**
 * One entry of the anchor walk: the triad anchor state at this position
 * and the (d, s) gap-block size in the alignment segment leading up to it.
 */
export type AnchorBlock = {
  anchor: TriadStateIndex;
  d: Integer; // # l-only columns of pairwise_lm in the preceding gap block
  s: Integer; // # n-only columns of pairwise_mn in the preceding gap block
};


/**
 * Walks pairwise_lm and pairwise_mn jointly to produce the triad anchor
 * sequence implied by the two alignments.
 *
 * Each m-residue contributes one anchor (in m-position order):
 *   - MM: matched in both pairwise_lm and pairwise_mn
 *   - MD: matched in pairwise_lm, m-only (D-column) in pairwise_mn
 *   - IM: m-only (I-column) in pairwise_lm, matched in pairwise_mn
 *   - ID: m-only in both (a phantom m-residue)
 *
 * The (d, s) counts attached to each entry are the l-only / n-only column
 * counts in the segment leading up to that anchor (since the previous m-
 * residue, or the start of the alignment for the first m-residue). A trailing
 * EE entry captures the l-only / n-only counts after the last m-residue.
 *
 * Convention: l-only D-columns are attached to the next M_lm anchor (and to
 * the trailing EE if no M_lm anchor follows). Similarly for n-only I-columns
 * with respect to M_mn anchors. Per-block (d, s) are zero for I_lm anchors
 * (no l-residue consumed) and zero for D_mn anchors (no n-residue consumed).
 *
 * @see anchorWalkLN for the simpler walk used by the denominator
 */
export function anchorWalkLM(
  pairwise_lm: PairwiseAlignment,
  pairwise_mn: PairwiseAlignment,
  seqLen_l: Integer,
  seqLen_m: Integer,
  seqLen_n: Integer
): AnchorBlock[] {
  const blocks: AnchorBlock[] = [];
  // Pairs use 0-indexed positions (0..seqLen-1); cursor starts at -1 so
  // that the first match pushes a gap of (li, ni) (0 if li or ni equal 0).
  let l_cursor = -1;
  let n_cursor = -1;

  for (let mi = 0; mi < seqLen_m; mi++) {
    const li_lm = pairwise_lm.get_x_for_y(mi); // l-position matched to m-position mi (or null = I_lm)
    const ni_mn = pairwise_mn.get_y_for_x(mi); // n-position matched to m-position mi (or null = D_mn)

    const d_block = li_lm !== null ? (li_lm - l_cursor - 1) : 0;
    const s_block = ni_mn !== null ? (ni_mn - n_cursor - 1) : 0;

    let anchor: TriadStateIndex;
    if (li_lm !== null && ni_mn !== null) anchor = TriadStateIndex.MM;
    else if (li_lm !== null && ni_mn === null) anchor = TriadStateIndex.MD;
    else if (li_lm === null && ni_mn !== null) anchor = TriadStateIndex.IM;
    else anchor = TriadStateIndex.ID;

    blocks.push({ anchor, d: d_block, s: s_block });

    if (li_lm !== null) l_cursor = li_lm;
    if (ni_mn !== null) n_cursor = ni_mn;
  }

  // Trailing block to EE: any unconsumed l- and n-residues after the last m-residue
  blocks.push({
    anchor: TriadStateIndex.EE,
    d: seqLen_l - l_cursor - 1,
    s: seqLen_n - n_cursor - 1,
  });
  return blocks;
}


/**
 * Walks an l-to-n pairwise alignment to produce the triad MM-anchor
 * sequence implied by the matched columns.
 *
 * Each matched column contributes one MM anchor, with (d, s) = the
 * counts of l-only and n-only columns in the segment immediately before
 * it. A trailing EE entry captures the residues after the last match.
 *
 * @see anchorWalkLM for the more involved numerator walk
 */
export function anchorWalkLN(
  pairwise_ln: PairwiseAlignment,
  seqLen_l: Integer,
  seqLen_n: Integer
): AnchorBlock[] {
  const blocks: AnchorBlock[] = [];
  // Pairs use 0-indexed positions; cursor starts at -1 so that the first
  // match pushes a gap of (li, ni) (zero if li or ni equal 0).
  let l_cursor = -1;
  let n_cursor = -1;
  for (const [li, ni] of pairwise_ln.getPairs()) {
    blocks.push({
      anchor: TriadStateIndex.MM,
      d: li - l_cursor - 1,
      s: ni - n_cursor - 1,
    });
    l_cursor = li;
    n_cursor = ni;
  }
  blocks.push({
    anchor: TriadStateIndex.EE,
    d: seqLen_l - l_cursor - 1,
    s: seqLen_n - n_cursor - 1,
  });
  return blocks;
}


/**
 * Anchor sets used by logSampledMidpointAlignProb.
 *
 * - Numerator anchor set pins every m-residue (one anchor per m-residue),
 *   so gap blocks contain only l-only and n-only emissions.
 * - Denominator anchor set pins only l-n match columns (m-residues are
 *   unobserved in pairwise_ln), so gap blocks contain a strictly larger
 *   set of states (including the demoted MD, IM, and the m-only emitters).
 */
const ANCHOR_SET_NUM: ReadonlySet<TriadStateIndex> = new Set([
  TriadStateIndex.MM,
  TriadStateIndex.MD,
  TriadStateIndex.IM,
  TriadStateIndex.ID,
]);
const ANCHOR_SET_DEN: ReadonlySet<TriadStateIndex> = new Set([
  TriadStateIndex.MM,
]);


/**
 * Computes log Pr(pairwise_lm, pairwise_mn | pairwise_ln) under the triad
 * HMM at branch lengths (t_lm, t_mn), where pairwise_ln = pairwise_lm
 * composed with pairwise_mn.
 *
 * Numerator: anchor set {MM, MD, IM, ID} pins every m-residue. Walk
 * (pairwise_lm, pairwise_mn) jointly via anchorWalkLM and multiply per-
 * block TriadGapBlockProb's.
 *
 * Denominator: anchor set {MM} pins only l-n match columns. Walk
 * pairwise_ln via anchorWalkLN and multiply per-block TriadGapBlockProb's.
 *
 * For efficiency, gap-block DP matrices are cached per (X, Y) anchor pair:
 * a single matrix is filled once over the maximum (d, s) seen in that
 * (X, Y) bucket, and per-block lookups are O(1). For numerator anchor set
 * (4 anchors plus SS/EE), at most ~25 distinct (X, Y) pairs occur; for
 * denominator (1 anchor plus SS/EE), at most 4.
 *
 * @see TriadGapBlockMatrix
 * @see anchorWalkLM, anchorWalkLN
 */
export function logSampledMidpointAlignProb(
  l: Node,
  m: Node,
  n: Node,
  history: History,
  params: TKF92Params
): Real {
  const t_lm = history.branchLength.get(makeBranchKey(l, m))!;
  const t_mn = history.branchLength.get(makeBranchKey(m, n))!;

  const triadHMM = new TriadHMM(params, t_lm, t_mn);

  const pairwise_lm = history.pairwise.get(l, m)!;
  const pairwise_mn = history.pairwise.get(m, n)!;
  const pairwise_ln = pairwise_lm.compose(pairwise_mn);

  const seqLen_l = history.seqLen.get(l)!;
  const seqLen_m = history.seqLen.get(m)!;
  const seqLen_n = history.seqLen.get(n)!;

  const blocksNum = anchorWalkLM(pairwise_lm, pairwise_mn, seqLen_l, seqLen_m, seqLen_n);
  const blocksDen = anchorWalkLN(pairwise_ln, seqLen_l, seqLen_n);

  const result = sumGapBlockProbs(triadHMM, ANCHOR_SET_NUM, blocksNum)
               - sumGapBlockProbs(triadHMM, ANCHOR_SET_DEN, blocksDen);
  if (Number.isNaN(result)) {
    throw new Error(`logSampledMidpointAlignProb returned NaN; l=${l} m=${m} n=${n}`);
  }
  return result;
}


/**
 * Sums log gap-block probabilities along an anchor walk. Caches the gap-
 * block DP matrix per (X, Y) anchor pair, sized to the maximum (d, s) seen
 * in that bucket so that all blocks with the same (X, Y) share one fill.
 */
function sumGapBlockProbs(
  triadHMM: TriadHMM,
  anchorSet: ReadonlySet<TriadStateIndex>,
  blocks: AnchorBlock[]
): Real {
  // Precompute max (d, s) per (X, Y) bucket
  const maxByPair = new Map<string, { dMax: Integer, sMax: Integer }>();
  let prev: TriadStateIndex = TriadStateIndex.SS;
  for (const block of blocks) {
    const key = `${prev},${block.anchor}`;
    const cur = maxByPair.get(key);
    if (cur === undefined) {
      maxByPair.set(key, { dMax: block.d, sMax: block.s });
    } else {
      if (block.d > cur.dMax) cur.dMax = block.d;
      if (block.s > cur.sMax) cur.sMax = block.s;
    }
    prev = block.anchor;
  }

  // Permanent safeguard: negative dMax or sMax indicates an upstream
  // bug producing an out-of-range pairwise alignment.  Pre-fix this
  // happened when SampleMidpoint fed a SmideStateIndex path to a
  // 6-state CondPairHMM, causing index reinterpretation and y-positions
  // exceeding seqLen_n (see commit message for the iter-16629 / dMax<0
  // fix, 2026-05-24).  Keep this throw so any future regression
  // surfaces cleanly rather than crashing inside TriadGapBlockMatrix's
  // empty-array indexing.
  for (const [key, { dMax, sMax }] of maxByPair) {
    if (dMax < 0 || sMax < 0) {
      const offending = blocks.map(b => `(d=${b.d},s=${b.s},anchor=${b.anchor})`).join(', ');
      throw new Error(
        `sumGapBlockProbs: negative dMax/sMax for bucket ${key}: dMax=${dMax}, sMax=${sMax}. ` +
        `All blocks: [${offending}]`
      );
    }
  }

  // Build matrices once per bucket
  const matrices = new Map<string, TriadGapBlockMatrix>();
  for (const [key, { dMax, sMax }] of maxByPair) {
    const [Xs, Ys] = key.split(",");
    const X = Number(Xs) as TriadStateIndex;
    const Y = Number(Ys) as TriadStateIndex;
    const hmm = buildTriadGapHMM(triadHMM, anchorSet, X, Y);
    matrices.set(key, new TriadGapBlockMatrix(hmm, dMax, sMax));
  }

  // Sum per-block log probabilities
  let logSum = 0;
  prev = TriadStateIndex.SS;
  for (const block of blocks) {
    const key = `${prev},${block.anchor}`;
    const mat = matrices.get(key)!;
    logSum += mat.getLogProb(block.d, block.s);
    prev = block.anchor;
  }
  return logSum;
}

/**
 * Aligns two nodes using a TKF92 Pair HMM with envelope constraints.
 * 
 * This function performs pairwise alignment between two nodes using their
 * root position-specific weight matrices (PSWMs). It employs the Forward
 * algorithm with stochastic traceback for Pair HMMs, with optional envelope
 * constraints to limit the search space.
 * 
 * The function extracts PSWMs from the evolutionary histories, creates
 * an alignment envelope, and performs stochastic traceback to sample
 * an alignment and its probability.
 * 
 * @param rng Random number generator
 * @param m First node
 * @param x Second node
 * @param hm History containing node m
 * @param hx History containing node x
 * @param lmx Branch length between m and x
 * @param guidepair Guide pairwise alignment
 * @param K Band width for envelope (use Infinity for full envelope)
 * @param envcoords Pairwise envelope coordinates
 * @param params TKF92 model parameters
 * @returns Tuple containing [state_path, updated_history, log_probability]
 */
export function AlignNodes(
  rng: RandomNumberGenerator,
  m: Node,
  x: Node,
  hm: History,
  hx: History,
  lmx: BranchLength,
  guidepair: PairwiseAlignment,
  K: Integer,
  envcoords: PairwiseEnvelopeCoordinates,
  params: TKF92Params
): [SmideStatePath, History, Real] {
  // Extract root position-specific weight matrices (PSWMs) for nodes m and x
  const seqm = logHistoryRootPSWM(hm,m,params.sub);
  const seqx = logHistoryRootPSWM(hx,x,params.sub);
  // Create a joint pair HMM for the branch
  const jointHMM = new TKF92JointPairHMM(params, lmx);

  // Forward DP: WASM-accelerated when available (full/banded/local
  // envelopes all covered), bit-equivalent TS fallback otherwise.
  // Opt out by setting EVOLMOVES_DISABLE_WASM=1.
  const forwardMatrix = makeSmideForward(jointHMM, seqm, seqx, guidepair, K, envcoords);

  // Traceback to get the state path and its probability.  Always
  // executed in TS (preserves RNG bit-equivalence with any prior chains).
  const { path: statePath, logProb } = forwardMatrix.traceback(rng);
  forwardMatrix.free?.();  // release WASM matrix promptly (hot loop) — see SmideForwardLike.free

  // Convert the state path to a pairwise alignment
  const alignment = StatePathToPairAlign(jointHMM, statePath);

  // Add the branch to the history
  const updatedHistory = AddBranch(m, x, hm, hx, lmx, alignment);

  return [statePath, updatedHistory, logProb];
}

/** Async variant of `AlignNodes` that uses `makeSmideForwardAsync` —
 *  the WGSL > WASM > TS selector.  Identical semantics; the only
 *  difference is the SMIDE Forward DP may run on the GPU when the
 *  workload-size heuristic permits.  Stochastic traceback stays in TS.
 *
 *  Callers in async MCMC runners use this; sync callers use `AlignNodes`. */
export async function AlignNodesAsync(
  rng: RandomNumberGenerator,
  m: Node,
  x: Node,
  hm: History,
  hx: History,
  lmx: BranchLength,
  guidepair: PairwiseAlignment,
  K: Integer,
  envcoords: PairwiseEnvelopeCoordinates,
  params: TKF92Params
): Promise<[SmideStatePath, History, Real]> {
  const seqm = logHistoryRootPSWM(hm, m, params.sub);
  const seqx = logHistoryRootPSWM(hx, x, params.sub);
  const jointHMM = new TKF92JointPairHMM(params, lmx);
  const forwardMatrix = await makeSmideForwardAsync(jointHMM, seqm, seqx, guidepair, K, envcoords);
  // #22: on the GPU linear-space backing the true sampler is async (it awaits GPU
  // strip read-backs); prefer it so the proposal density pairs bit-for-bit with
  // logAlignNodesProbAsync's scoreAsync (DB-exact).  Other backings use the sync
  // traceback (full-matrix or CPU linear-space).
  const { path: statePath, logProb } = forwardMatrix.sampleAsync
    ? await forwardMatrix.sampleAsync(rng)
    : forwardMatrix.traceback(rng);
  forwardMatrix.free?.();  // release WASM matrix promptly (hot loop) — see SmideForwardLike.free
  const alignment = StatePathToPairAlign(jointHMM, statePath);
  const updatedHistory = AddBranch(m, x, hm, hx, lmx, alignment);
  return [statePath, updatedHistory, logProb];
}

/**
 * Computes the log probability of an alignment between two nodes.
 * 
 * This function calculates the probability of sampling a specific state path
 * when aligning two nodes, given envelope constraints.
 * It's used in computing Hastings ratios for MCMC moves.
 * 
 * @param m First node
 * @param x Second node
 * @param history History containing both nodes
 * @param phi_mx State path for the alignment between m and x
 * @param guidepair Guide pairwise alignment
 * @param K Band width for envelope
 * @param envcoords Pairwise envelope coordinates
 * @param params TKF92 model parameters
 * @returns Log probability of the alignment
 */
export function logAlignNodesProb(
  m: Node,
  x: Node,
  history: History,
  phi_mx: SmideStatePath,
  guidepair: PairwiseAlignment,
  K: Integer,
  envcoords: PairwiseEnvelopeCoordinates,
  params: TKF92Params
): Real {
  // Remove the branch (m, x) from the history
  const [history_m, history_x, l_mx, a] = DeleteBranch(m, x, history);

  // Extract root position-specific weight matrices (PSWMs) for nodes m and x
  const seqm = logHistoryRootPSWM (history_m, m, params.sub);
  const seqx = logHistoryRootPSWM (history_x, x, params.sub);

  // Create a joint pair HMM for the branch
  const jointHMM = new TKF92JointPairHMM(params, l_mx);

  // Forward DP: WASM-accelerated when available, TS fallback otherwise.
  const forwardMatrix = makeSmideForward(jointHMM, seqm, seqx, guidepair, K, envcoords);

  // Compute the transition probability for the path
  const logTransProb = logPathTransProb(jointHMM, phi_mx);

  // Compute odds-ratio match emissions, matching the SmideForwardMatrix convention.
  // The forward matrix uses an odds-ratio factorization where match emissions are
  // emit_M(i,j) / (emit_D(i) * emit_I(j)), and insert/delete states have no emission.
  // We must use this same convention to get the exact traceback probability.
  const alphabetSize = jointHMM.getAlphabet().length;
  const logEmit = jointHMM.getLogEmissionFunction();
  const logSub: Real[][] = Array.from({ length: alphabetSize }, (_, i) =>
    Array.from({ length: alphabetSize }, (_, j) => logEmit(SmideStateIndex.SmideStateM, i, j)));
  const logDel: Real[] = Array.from({ length: alphabetSize }, (_, i) => logEmit(SmideStateIndex.SmideStateD, i, null));
  const logIns: Real[] = Array.from({ length: alphabetSize }, (_, j) => logEmit(SmideStateIndex.SmideStateI, null, j));
  // Premultiply the ancestral profile by the substitution matrix and use the
  // PROFILE-level odds E_M/(E_D·E_I); mirrors SmideForwardMatrix exactly so the
  // reverse density matches the forward sampler's (detailed balance).
  const indices = Array.from({ length: alphabetSize }, (_, i) => i);
  const xOdds = seqm.map((xi) => indices.map((j) =>
    logSumExp(indices.map((k) => xi[k] + logSub[k][j]))));
  const logExD = seqm.map((xi) => logSumExp(xi.map((xik, k) => xik + logDel[k])));
  const logEyI = seqx.map((yj) => logSumExp(yj.map((yjk, k) => yjk + logIns[k])));

  // Walk the state path and accumulate profile-level odds match emissions
  let logOddsEmit = 0;
  let ix = 0, iy = 0;
  for (const state of phi_mx) {
    if (state === SmideStateIndex.SmideStateM) {
      logOddsEmit += logSumExp(indices.map((k) => xOdds[ix][k] + seqx[iy][k])) - logExD[ix] - logEyI[iy];
      ix++;
      iy++;
    } else if (state === SmideStateIndex.SmideStateI) {
      iy++;
    } else if (state === SmideStateIndex.SmideStateD) {
      ix++;
    }
    // S and E don't advance positions
  }

  // Get the internal forward normalizer (this.logForward, without logDelTotal/logInsTotal)
  const internalLogForward = forwardMatrix.getLogF(seqm.length, seqx.length, SmideStateIndex.SmideStateE);
  forwardMatrix.free?.();  // release WASM matrix promptly (hot loop) — see SmideForwardLike.free

  // Return traceback probability: P(path | forward) = internal_weight / internal_forward
  const result = logTransProb + logOddsEmit - internalLogForward;
  // NaN indicates a real kernel bug.  -Infinity is legitimate when emissions
  // along the path have zero probability (e.g., when a branch length is so
  // small that exp(Qt) for a substitution underflows); the M-H accept test
  // auto-rejects on -Inf.
  if (Number.isNaN(result)) {
    throw new Error(
      `logAlignNodesProb returned NaN.  ` +
      `m=${m} x=${x}, l_mx=${l_mx}, K=${K}\n` +
      `  phi_mx (len=${phi_mx.length}): [${phi_mx.join(',')}]\n` +
      `  seqm.length=${seqm.length}, seqx.length=${seqx.length}\n` +
      `  logTransProb=${logTransProb}, logOddsEmit=${logOddsEmit}, internalLogForward=${internalLogForward}`
    );
  }
  return result;
}

/** Async variant of `logAlignNodesProb` — see `AlignNodesAsync` for the
 *  rationale.  Identical semantics; awaits the Forward DP build. */
export async function logAlignNodesProbAsync(
  m: Node,
  x: Node,
  history: History,
  phi_mx: SmideStatePath,
  guidepair: PairwiseAlignment,
  K: Integer,
  envcoords: PairwiseEnvelopeCoordinates,
  params: TKF92Params
): Promise<Real> {
  const [history_m, history_x, l_mx, _a] = DeleteBranch(m, x, history);
  void _a;
  const seqm = logHistoryRootPSWM(history_m, m, params.sub);
  const seqx = logHistoryRootPSWM(history_x, x, params.sub);
  const jointHMM = new TKF92JointPairHMM(params, l_mx);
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
      throw new Error(`logAlignNodesProbAsync (GPU linspace) returned NaN; ${m}->${x}, l_mx=${l_mx}`);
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
  const result = logTransProb + logOddsEmit - internalLogForward;
  if (Number.isNaN(result)) {
    throw new Error(`logAlignNodesProbAsync returned NaN; ${m}->${x}, l_mx=${l_mx}`);
  }
  return result;
}

/**
 * Performs split-and-align operation for phylogenetic MCMC.
 * 
 * This function combines midpoint sampling with node alignment in a single
 * operation. It first samples a midpoint m on branch (l,n), then aligns
 * the midpoint with node x (the root of a separate subtree)
 * using a guide MSA and envelope constraints.
 * It returns the new history (plus state paths for branches lm, mn, mx)
 * and the log of the probability of sampling this configuration.
 * 
 * This is a fundamental operation in phylogenetic MCMC, allowing the
 * algorithm to propose changes to both tree topology and alignments
 * simultaneously.
 * 
 * @param rng Random number generator
 * @param l First terminal node
 * @param m Midpoint node to insert
 * @param n Second terminal node
 * @param x Node to align with the midpoint
 * @param h_ln History containing the original (l,n) branch
 * @param h_x History containing node x
 * @param phi_ln Original state path for branch (l,n)
 * @param l_lm Branch length from l to m
 * @param l_mx Branch length from m to x
 * @param guideMSA Guide multiple sequence alignment
 * @param K Band width for envelope constraints
 * @param envcoords MSA envelope coordinates
 * @param params TKF92 model parameters
 * @returns Tuple containing [phi_lm, phi_mn, phi_mx, updated_history, log_probability]
 */
export function SplitAndAlign(
  rng: RandomNumberGenerator,
  l: Node,
  m: Node,
  n: Node,
  x: Node,
  h_ln: History,
  h_x: History,
  phi_ln: SmideStatePath,
  l_lm: BranchLength,
  l_mx: BranchLength,
  guideMSA: MSA,
  K: Integer,
  envcoords: EnvelopeCoordinates,
  params: TKF92Params,
  nameForM?: string,
): [SmideStatePath, SmideStatePath, SmideStatePath, History, Real, Real, Real] {
  // Sample the midpoint state paths and history
  const [phi_lm, phi_mn, h_m, logProbMid] = SampleMidpoint(rng, l, m, n, h_ln, phi_ln, l_lm, params, nameForM);

  // Generate guide pair alignment and envelope coordinates for (m, x)
  const [guidepair, envcoords_mx] = MakePairGuide(l, m, n, x, h_m, guideMSA, envcoords);

  // Align nodes (m, x) and update history
  const [phi_mx, h_mx, logProbAlign] = AlignNodes(rng, m, x, h_m, h_x, l_mx, guidepair, K, envcoords_mx, params);

  // Compute the combined log probability.  We also return the
  // mid/align decomposition for diagnostic purposes (callers that only
  // need the total destructure the first 5 elements).
  const logProb = logProbMid + logProbAlign;

  return [phi_lm, phi_mn, phi_mx, h_mx, logProb, logProbMid, logProbAlign];
}

/**
 * Computes the log probability of a split-and-align operation.
 * 
 * This function calculates the probability of a specific split-and-align
 * configuration, combining the probabilities of midpoint sampling and
 * node alignment. It's used in computing Hastings ratios for MCMC moves.
 * 
 * @param l First terminal node
 * @param m Midpoint node
 * @param n Second terminal node
 * @param x Node aligned with the midpoint
 * @param history History containing the split-and-align configuration
 * @param phi_ln Original state path for branch (l,n)
 * @param phi_lm State path for branch (l,m)
 * @param phi_mn State path for branch (m,n)
 * @param phi_mx State path for branch (m,x)
 * @param guideMSA Guide multiple sequence alignment
 * @param K Band width for envelope constraints
 * @param envcoords MSA envelope coordinates
 * @param params TKF92 model parameters
 * @returns Log probability of the split-and-align configuration
 */
export function logSplitAndAlignProb(
  l: Node,
  m: Node,
  n: Node,
  x: Node,
  history: History,
  phi_ln: SmideStatePath,
  phi_lm: SmideStatePath,
  phi_mn: SmideStatePath,
  phi_mx: SmideStatePath,
  guideMSA: MSA,
  K: Integer,
  envcoords: EnvelopeCoordinates,
  params: TKF92Params
): Real {
  // Generate guide pair alignment and envelope coordinates for (m, x)
  const [guidepair, envcoords_mx] = MakePairGuide(l, m, n, x, history, guideMSA, envcoords);

  // Compute the probability of the midpoint sampling
  const logProbMid = logSampledMidpointPathProb(l, m, n, history, phi_ln, phi_lm, phi_mn, params);

  // Compute the probability of the alignment for (m, x)
  const logProbAlign = logAlignNodesProb(m, x, history, phi_mx, guidepair, K, envcoords_mx, params);

  // Combine the probabilities
  return logProbMid + logProbAlign;
}

/** Decomposed version: returns [total, mid, align].  Used for
 *  diagnostic decomposition of rewindLogHR into mid/align components. */
export function logSplitAndAlignProbDecomposed(
  l: Node,
  m: Node,
  n: Node,
  x: Node,
  history: History,
  phi_ln: SmideStatePath,
  phi_lm: SmideStatePath,
  phi_mn: SmideStatePath,
  phi_mx: SmideStatePath,
  guideMSA: MSA,
  K: Integer,
  envcoords: EnvelopeCoordinates,
  params: TKF92Params
): [Real, Real, Real] {
  const [guidepair, envcoords_mx] = MakePairGuide(l, m, n, x, history, guideMSA, envcoords);
  const logProbMid = logSampledMidpointPathProb(l, m, n, history, phi_ln, phi_lm, phi_mn, params);
  const logProbAlign = logAlignNodesProb(m, x, history, phi_mx, guidepair, K, envcoords_mx, params);
  return [logProbMid + logProbAlign, logProbMid, logProbAlign];
}

/**
 * Type definition for target log-likelihood functions.
 * 
 * This type represents a function that computes the log-likelihood of
 * an evolutionary history under a specific model. It's used as the target
 * distribution for MCMC sampling.
 */
export type TargetLogLikelihood = (history: History) => Real;

/**
 * Creates a TKF92 log-likelihood function for MCMC sampling.
 * 
 * This function returns a target log-likelihood function that evaluates
 * evolutionary histories under the TKF92 model. The likelihood combines
 * alignment probabilities for all branches with column probabilities
 * computed using the Felsenstein algorithm.
 * 
 * @param params TKF92 model parameters
 * @returns Target log-likelihood function for MCMC sampling
 */
export function makeTKFLogLikelihood(params: TKF92Params): TargetLogLikelihood {
  return (history: History): Real => {
    let logLikelihood = 0;
    for (const [branch, alignment] of history.pairwise) {
      const [m, n] = parseBranch(branch);
      const jointHMM = new TKF92JointPairHMM(params, history.branchLength.get(branch)!);
      const seqLen_m = history.seqLen.get(m)!;
      const seqLen_n = history.seqLen.get(n)!;
      logLikelihood += logPairAlignGapProb(jointHMM, alignment, seqLen_m, seqLen_n);
    }
    // Per-branch joint pair HMM walks each contribute one factor of
    // MarginalLengthProb(L_anc); summed over an undirected tree, node n
    // is counted degree(n) times.  Subtract (degree(n) - 1) factors per
    // node so exactly one factor remains across the tree (the
    // single root-prior contribution).  By TKF92 reversibility this is
    // root-independent.  See LaTeX `\marginallengthprob` /
    // `\historycorrection` in §"The likelihood function".
    // Marginal-length contribution lives on the indel side of the
    // likelihood; temper with T_indel (per LaTeX §"Tempered MCMC and
    // replica exchange").
    const T_indel = getTempIndel(params);
    for (const n of GetTreeNodes(history.tree)) {
      const deg = degree(n, history.tree);
      if (deg <= 1) continue;
      logLikelihood -= (deg - 1) * tkf92MarginalLengthLogProb(
        history.seqLen.get(n)!, params.indel, T_indel,
      );
    }
    const msa = BuildMSA(history);
    const nodes = Array.from(GetTreeNodes(history.tree));
    const rootNode = nodes[nodes.length - 1]; // Assuming the last node is the root
    const prefels = precomputeFelsensteinParams(params.sub, history.branchLength, history.tree, rootNode);
    // Substitution-side tempering on the Felsenstein column-prob factor:
    // scale each column's log-prob by 1/T_sub (per LaTeX).  Tempering of
    // the joint pair HMM emissions is handled in tkf.ts:TKF92JointPairHMM.
    const T_sub = getTempSub(params);
    const invT_sub = T_sub === 1 ? 1 : 1 / T_sub;
    // Substitution side: WASM-accelerated batch over MSA columns when
    // rust/pkg/evolmoves.js is present; bit-identical TS per-column
    // loop as fallback.  The WASM path passes SubtreeRoot per column
    // (matching TS ColumnLogProfile semantics for columns where the
    // chain's nominal root is not present).
    // Opt out by setting EVOLMOVES_DISABLE_WASM=1 (forces TS).
    if (typeof process !== 'undefined' && process.env.EVOLMOVES_DISABLE_WASM === '1') {
        for (const col of msa)
            logLikelihood += invT_sub * ColumnLogProb(ColumnResidues(col,history.seqs), col, history.tree, prefels, rootNode);
    } else {
        logLikelihood += invT_sub * felsensteinMSALogLikelihood(history, params.sub, rootNode, msa, prefels);
    }
    if (Number.isNaN(logLikelihood)) {
      throw new Error(`makeTKFLogLikelihood returned NaN for a history with ${[...history.tree].length} branches`);
    }
    return logLikelihood;
  };
}

/** Async-aware target log-likelihood (#156). */
export type TargetLogLikelihoodAsync = (history: History) => Promise<Real>;

/**
 * Async variant of `makeTKFLogLikelihood`.  Routes the Felsenstein
 * column-sum step through `felsensteinMSALogLikelihoodAsync` (which
 * forwards to WASM today and will dispatch to WGSL in a future
 * `ts/webgpu/dispatchers/felsenstein.ts`, gated by the workload-size
 * heuristic — see #160).  Pair-HMM and degree-correction terms stay
 * on the CPU because they're cheap relative to the Felsenstein sum.
 */
export function makeTKFLogLikelihoodAsync(params: TKF92Params): TargetLogLikelihoodAsync {
  return async (history: History): Promise<Real> => {
    let logLikelihood = 0;
    for (const [branch, alignment] of history.pairwise) {
      const [m, n] = parseBranch(branch);
      const jointHMM = new TKF92JointPairHMM(params, history.branchLength.get(branch)!);
      const seqLen_m = history.seqLen.get(m)!;
      const seqLen_n = history.seqLen.get(n)!;
      logLikelihood += logPairAlignGapProb(jointHMM, alignment, seqLen_m, seqLen_n);
    }
    const T_indel = getTempIndel(params);
    for (const n of GetTreeNodes(history.tree)) {
      const deg = degree(n, history.tree);
      if (deg <= 1) continue;
      logLikelihood -= (deg - 1) * tkf92MarginalLengthLogProb(
        history.seqLen.get(n)!, params.indel, T_indel,
      );
    }
    const msa = BuildMSA(history);
    const nodes = Array.from(GetTreeNodes(history.tree));
    const rootNode = nodes[nodes.length - 1];
    const prefels = precomputeFelsensteinParams(params.sub, history.branchLength, history.tree, rootNode);
    const T_sub = getTempSub(params);
    const invT_sub = T_sub === 1 ? 1 : 1 / T_sub;
    if (typeof process !== 'undefined' && process.env.EVOLMOVES_DISABLE_WASM === '1') {
      for (const col of msa)
        logLikelihood += invT_sub * ColumnLogProb(ColumnResidues(col, history.seqs), col, history.tree, prefels, rootNode);
    } else {
      logLikelihood += invT_sub * await felsensteinMSALogLikelihoodAsync(history, params.sub, rootNode, msa, prefels);
    }
    if (Number.isNaN(logLikelihood)) {
      throw new Error(`makeTKFLogLikelihoodAsync returned NaN for a history with ${[...history.tree].length} branches`);
    }
    return logLikelihood;
  };
}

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
    let logIndel = 0;
    for (const [branch, alignment] of history.pairwise) {
      const [m, n] = parseBranch(branch);
      const jointHMM = new TKF92JointPairHMM(untempered, history.branchLength.get(branch)!);
      const seqLen_m = history.seqLen.get(m)!;
      const seqLen_n = history.seqLen.get(n)!;
      logIndel += logPairAlignGapProb(jointHMM, alignment, seqLen_m, seqLen_n);
    }
    for (const n of GetTreeNodes(history.tree)) {
      const deg = degree(n, history.tree);
      if (deg <= 1) continue;
      logIndel -= (deg - 1) * tkf92MarginalLengthLogProb(
        history.seqLen.get(n)!, untempered.indel, 1,
      );
    }
    const msa = BuildMSA(history);
    const nodes = Array.from(GetTreeNodes(history.tree));
    const rootNode = nodes[nodes.length - 1];
    const prefels = precomputeFelsensteinParams(untempered.sub, history.branchLength, history.tree, rootNode);
    let logSub = 0;
    for (const col of msa)
      logSub += ColumnLogProb(ColumnResidues(col, history.seqs), col, history.tree, prefels, rootNode);
    return { logIndel, logSub };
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
  // populated when ALIGNSUBTREE_DIAG_CAPTURE_INPUTS env-var is set, so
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

export function AlignSubtree(
  rng: RandomNumberGenerator,
  nodesToRealign: Set<Node>,
  rootNode: Node,
  orderedLeavesOfRealignedSubtree: Node[],
  history: History,
  bandWidth: Integer,
  params: TKF92Params,
  proposeEnvCoords?: (_rng: RandomNumberGenerator, msa: MSA, nodeset: Set<Node>) => EnvelopeCoordinates,
  logEnvCoordsProposalProb?: (msa: MSA, nodeset: Set<Node>, envCoords: EnvelopeCoordinates) => Real
): [History, Real, AlignSubtreeBreakdown] {

  // Snapshot orderedLeavesOfRealignedSubtree BEFORE AlignSubtreeRecordSplits
  // mutates it (the peel loop does `orderedLeaves.pop()`).  Used to populate
  // the breakdown's `orderedLeaves` field.
  const orderedLeavesSnapshot = [...orderedLeavesOfRealignedSubtree];

  // Sample state paths for the subtree
  const subtreeToRealign = SubtreeBranches(nodesToRealign, history.tree);
  const [sampledPaths, logProbSampledPathsFwd] = SamplePaths(rng, subtreeToRealign, rootNode, history, params);

  // Build a guide MSA from the history
  const guideMSA = BuildMSA(history);

  // Default to using global envelopes
  let envcoords: EnvelopeCoordinates = null;

  // Check if a proposal function for envelope coordinates is provided
  const shouldProposeEnvCoords = proposeEnvCoords && logEnvCoordsProposalProb;
  if (shouldProposeEnvCoords) {
    envcoords = proposeEnvCoords(rng, guideMSA, nodesToRealign);
  }

  // Peel phase: record each leaf's deletion + (optional) merge into a
  // splits list, returning the fully-peeled history.
  const [splits, historyFlat] = AlignSubtreeRecordSplits(
    nodesToRealign,
    orderedLeavesOfRealignedSubtree,
    rootNode,
    history,
    sampledPaths,
  );

  // Rewind phase: replay splits in REVERSE to rebuild the history.
  // Reverse order matters: a |sibs|=0 peel deletes a branch that an
  // earlier-peeled standard split's replay expects to find.  Iterating
  // in reverse guarantees the deleted branch is re-attached (by the
  // later-peeled degenerate replay) before the earlier-peeled replay
  // tries to split it.
  const [history_prime, lastStatePath, logProposalRatio, postRebuildPaths, rewindLogHR_mid, rewindLogHR_align,
         sumLog_h_1, sumLog_h_2, sumLog_h_1_mid, sumLog_h_2_mid, sumLog_h_1_align, sumLog_h_2_align,
         iterRecords] = AlignSubtreeRewindSplits(
    rng,
    splits,
    historyFlat,
    sampledPaths,
    guideMSA,
    bandWidth,
    envcoords,
    params,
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
  // ratio on top.
  const logTarget = makeTKFLogLikelihood(params);
  const logTargetHistory = logTarget(history);
  const logTargetHistoryPrime = logTarget(history_prime);
  // Per the LaTeX `\alignsubtree` (doc/tex/main.tex):
  //   p_2 = P(ψ | history)         — forward Q-density on the SamplePaths step
  //   p_1 = P(statepath | history')— reverse Q-density on the SamplePaths step
  //   h *= p_1 / p_2 * π(h') / π(h)
  // where `statepath` is the multi-branch path set produced by the
  // rewind (the `postRebuildPaths` accumulated in
  // `AlignSubtreeRewindSplits`).  Earlier code used ψ in place of
  // `statepath` for the reverse density and discarded the forward
  // density entirely — both bugs.  See `_alignsubtree_hr_consistency.test.ts`
  // for the empirical evidence that pinned this down.
  // Keep the old (buggy) `usingPsi` value populated for the diagnostic
  // breakdown — it lets the consistency test verify the old behavior
  // is gone — but the kernel's logHastingsRatio uses the correct one.
  // postRebuildPaths is guaranteed to cover every subtree branch:
  // either the rewind populated it, or it was carried over from ψ
  // (for unchanged branches where the alignment didn't change between
  // h and h_prime).
  const logSampledPathsProbRev_usingPsi =
    logSampledPathsProb(subtreeToRealign, rootNode, history_prime, sampledPaths, params);
  const logSampledPathsProbRev_usingPostRebuild =
    logSampledPathsProb(subtreeToRealign, rootNode, history_prime, postRebuildPaths, params);
  logHastingsRatio += logSampledPathsProbRev_usingPostRebuild
                        - logProbSampledPathsFwd
                        + logTargetHistoryPrime
                        - logTargetHistory;

  // Auxiliary records for the diagnostic: subtree choice + leaf
  // ordering + initial ψ paths + per-iter sub-move records.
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

  return [history_prime, logHastingsRatio, breakdown];
}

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
      if (l === null) throw new Error(`AlignSubtreeRecordSplits: |sibs|=1 but l = Parent(m=${m}, root=${rootNode}) is null`);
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
        `expected exactly 1 (binary tree).`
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
 * Per-iter density bundle produced by the std / deg rewind helpers.
 * Returned by the inner kernels and consumed by the outer accumulator.
 */
interface StdRewindIter {
  phi_lm: SmideStatePath;
  phi_mn: SmideStatePath;
  phi_mx: SmideStatePath;
  h_mx: History;
  log_h1: Real; log_h1_mid: Real; log_h1_align: Real;
  log_h2: Real; log_h2_mid: Real; log_h2_align: Real;
}
interface DegRewindIter {
  phi_mx: SmideStatePath;
  h_mx: History;
  guidepair_rev: PairwiseAlignment;
  log_h1: Real;
  log_h2: Real;
}

/**
 * Single iter of \alignsubtreerewind in the standard (n ≠ BOT) case.
 * Matches LaTeX algorithm 2988 lines 2870-2875 line-by-line.  No
 * diagnostic instrumentation; that's added by the outer caller.
 */
function rewindIterStd(
  rng: RandomNumberGenerator,
  l: Node, m: Node, n: Node, x: Node,
  history_0: History, history_x: History,
  history_prime: History,
  l_lm: BranchLength, l_mx: BranchLength,
  guideMSA: MSA, bandWidth: Integer, envcoords: EnvelopeCoordinates,
  params: TKF92Params,
  /** Accumulating \statepath_{ln} from the prior iter (postRebuildPaths). */
  phi_ln_accumulating: SmideStatePath,
  /** ψ — the peel-time path set, used by the matched-reverse density. */
  sampledPaths: BranchPaths,
): StdRewindIter {
  // Preserve m's original name across SplitBranch so nodeName stays consistent.
  const nameForM = history_0.nodeName.nodeToName.get(m);
  // Forward step: sample (φ_{lm}, φ_{mn}, φ_{mx}, h'') and log_h1.
  // Per LaTeX line 2873, SplitAndAlign consumes the accumulating \statepath_{ln}.
  const [phi_lm, phi_mn, phi_mx, h_mx, log_h1, log_h1_mid, log_h1_align] = SplitAndAlign(
    rng, l, m, n, x,
    history_prime, history_x, phi_ln_accumulating,
    l_lm, l_mx,
    guideMSA, bandWidth, envcoords, params,
    nameForM,
  );
  // Matched-reverse density: log_h2 = splitandalignprob over the ψ-paths
  // (peel-time, not accumulating).  Per LaTeX line 2843, uses BuildMSA(h_mx).
  const [log_h2, log_h2_mid, log_h2_align] = logSplitAndAlignProbDecomposed(
    l, m, n, x,
    history_0, sampledPaths.get(l, n)!,
    sampledPaths.get(l, m)!, sampledPaths.get(m, n)!, sampledPaths.get(m, x)!,
    BuildMSA(h_mx), bandWidth, envcoords, params,
  );
  return { phi_lm, phi_mn, phi_mx, h_mx,
           log_h1, log_h1_mid, log_h1_align,
           log_h2, log_h2_mid, log_h2_align };
}

/**
 * Single iter of \alignsubtreerewind in the degenerate (n = BOT, |sibs| = 0)
 * case.  Matches LaTeX algorithm 2988 lines 2750-2755 line-by-line.  No
 * diagnostic instrumentation; that's added by the outer caller.
 */
function rewindIterDeg(
  rng: RandomNumberGenerator,
  m: Node, x: Node,
  history_0: History, history_x: History,
  history_prime: History,
  l_mx: BranchLength, a_mx: PairwiseAlignment,
  bandWidth: Integer, envcoords: EnvelopeCoordinates,
  params: TKF92Params,
  sampledPaths: BranchPaths,
): DegRewindIter {
  const envcoords_mx = GetPairwiseEnvelopeCoordinates(m, x, envcoords);
  // Forward step: sample φ_{mx} via AlignNodes and density log_h1.
  const [phi_mx, h_mx, log_h1] = AlignNodes(
    rng, m, x, history_prime, history_x, l_mx, a_mx,
    bandWidth, envcoords_mx, params,
  );
  // Matched-reverse density: per LaTeX line 2752, the alignnodesprob guidepair
  // is statepathtopairalign(φ_{mx}), NOT the peel-stored a_mx.
  const jointHMM_mx = new TKF92JointPairHMM(params, l_mx);
  const guidepair_rev = StatePathToPairAlign(jointHMM_mx, phi_mx);
  const log_h2 = logAlignNodesProb(
    m, x, history_0, sampledPaths.get(m, x)!, guidepair_rev,
    bandWidth, envcoords_mx, params,
  );
  return { phi_mx, h_mx, guidepair_rev, log_h1, log_h2 };
}

export function AlignSubtreeRewindSplits(
  rng: RandomNumberGenerator,
  splits: AlignSubtreeSplitEntry[],
  historyFlat: History,
  sampledPaths: BranchPaths,
  guideMSA: MSA,
  bandWidth: Integer,
  envcoords: EnvelopeCoordinates,
  params: TKF92Params,
): [History, SmideStatePath, Real, BranchPaths, Real, Real, Real, Real, Real, Real, Real, Real, AlignSubtreeIterRecord[]] {
  // --- Algorithm state (LaTeX \alignsubtreerewind) ---
  // postRebuildPaths is \statepath as it accumulates through the rewind.
  // Initialise with ψ; iterations overwrite for branches they touch.  Branches
  // the rewind doesn't touch (e.g., (l,m) when a degenerate peel only deletes
  // (m,x)) have identical alignments in h and h', so their ψ entries are valid
  // reverse-direction paths.
  let history_prime = historyFlat;
  let lastStatePath: SmideStatePath = [];
  const postRebuildPaths = new BranchPaths();
  for (const [bk, path] of sampledPaths.entries()) {
    const [a, b] = parseBranch(bk);
    postRebuildPaths.set(a, b, path);
  }
  // H-R accumulators (LaTeX: rewindLogHR = Σ_i (log_h_2 - log_h_1)_i).
  let logHR: Real = 0;
  let logHR_mid: Real = 0;
  let logHR_align: Real = 0;

  // --- Diagnostic instrumentation (off the hot path). ---
  // Per-direction sums and per-iter capture for the diagnostic harnesses in
  // ts/experiments/diag-*.ts.  Enabled by the ALIGNSUBTREE_DIAG_CAPTURE_INPUTS
  // env var; otherwise the captureInputs branch is a no-op.  The algorithm
  // body above is unaffected.
  const iterRecords: AlignSubtreeIterRecord[] = [];
  let sumLog_h_1: Real = 0, sumLog_h_2: Real = 0;
  let sumLog_h_1_mid: Real = 0, sumLog_h_2_mid: Real = 0;
  let sumLog_h_1_align: Real = 0, sumLog_h_2_align: Real = 0;
  const captureInputs = process.env.ALIGNSUBTREE_DIAG_CAPTURE_INPUTS === '1';
  const tryGetCallCount = (r: RandomNumberGenerator): number | undefined => {
    const fn = r as unknown as { getCallCount?: () => number };
    return typeof fn.getCallCount === 'function' ? fn.getCallCount() : undefined;
  };

  // --- Main loop (matches LaTeX \alignsubtreerewind body). ---
  for (let i = splits.length - 1; i >= 0; i--) {
    const [l, m, n, x, history_0, history_x, l_lm, l_mx, a_mx] = splits[i];
    const history_prime_pre = captureInputs ? history_prime : undefined;
    const rngCount_pre = captureInputs ? tryGetCallCount(rng) : undefined;

    if (n !== BOT) {
      const it = rewindIterStd(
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
      const it = rewindIterDeg(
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

/**
 * Performs prune-and-regraft with alignment (SPRA) move.
 * 
 * This function implements the Subtree Prune and Regraft with Alignment
 * (SPRA) move, which is a sophisticated MCMC operation that combines
 * tree rearrangement with alignment resampling.
 * 
 * Specifically, suppose that ((x,k)j)i is a subtree of the original tree,
 * where j is the parent of siblings x and k, and i is the parent of j.
 * Further suppose that l-n is a branch in the original tree.
 * 
 * The algorithm:
 * 1. Prunes node x from its current position (child of j)
 * 2. Deletes node j and merges the branches (i,j) and (j,k) into (i,k)
 * 3. Inserts a new midpoint m on branch (l,n) (we re-use the index of j)
 * 4. Regrafts x to its new position (child of new node m, in between l and n)
 * 5. Realigns the affected sequences using split-and-align
 * 6. Computes the Hastings ratio for the move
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
 * @param bandWidth Band width for envelope constraints
 * @param params TKF92 model parameters
 * @returns Object containing the proposed history and log Hastings ratio
 */
export function PruneGraftAlign(
  rng: RandomNumberGenerator,
  i: Node,
  j: Node,
  x: Node,
  l: Node,
  n: Node,
  history: History,
  l_lm: BranchLength,
  l_mx: BranchLength,
  bandWidth: Integer,
  params: TKF92Params
): { h_prime: History; logHastingsRatio: Real; breakdown: PruneGraftAlignBreakdown } {
  // Extract components of the history
  const { branchLength, pairwise, seqLen, tree } = history;

  // Build a guide MSA from the history
  const guideMSA = BuildMSA(history);

  // Find sibling of x
  const k = Children(j, tree, i).find((child) => child !== x);
  if (k === undefined) throw new Error("Sibling node k not found");

  // Create a temporary subtree for sampling
  const tempTree = new Set<BranchKey>([
    makeBranchKey(i, j),
    makeBranchKey(j, k),
    makeBranchKey(j, x),
  ]);

  // Sample state paths for the temporary subtree
  const [sampledPaths, logProbSampledPaths] = SamplePaths(rng, tempTree, i, history, params);

  // Delete the branch (j, x) from the history
  const [history_j, history_x, l_jx, a_jx] = DeleteBranch(j, x, history);

  // Merge branches (i, j) and (j, k) into (i, k)
  const [history_ik, l_ij, history_j_merged] = MergeBranches(i, j, k, history_j);

  // Reuse the index of the deleted node j for the new midpoint m
  const m = j;

  // Extract the alignment for (l, n)
  const jointHMM_ln = new TKF92JointPairHMM(params, branchLength.get(makeBranchKey(l, n))!);
  const alignment_ln = pairwise.get(l, n)!;
  const seqLen_l = seqLen.get(l)!;;
  const seqLen_n = seqLen.get(n)!;
  const [phi_ln, logProb_ln] = AlignTraceback(rng, jointHMM_ln, seqLen_l, seqLen_n, alignment_ln);

  // Use global envelope coordinates for SPRA moves
  const envcoords = null;

  // Perform split-and-align for the new branches
  const [phi_lm, phi_mn, phi_mx, h_prime, logProbSplit] = SplitAndAlign(
    rng,
    l,
    m,
    n,
    x,
    history_ik,
    history_x,
    phi_ln,
    l_lm,
    l_mx,
    guideMSA,
    bandWidth,
    envcoords,
    params
  );

  // Build the updated MSA from the new history
  const msa_prime = BuildMSA(h_prime);

  // Compute the reverse-move probability using original sampled paths
  const phi_ik = ComposeSmideStatePaths(sampledPaths.get(i, j)!, sampledPaths.get(j, k)!);
  const logProbSplitPrime = logSplitAndAlignProb(
    i,
    j,
    k,
    x,
    history,
    phi_ik,
    sampledPaths.get(i, j)!,
    sampledPaths.get(j, k)!,
    sampledPaths.get(j, x)!,
    BuildMSA(h_prime),
    bandWidth,
    envcoords,
    params
  );

  // Create a new temporary subtree for the updated history
  const tempTreePrime = new Set<BranchKey>([
    makeBranchKey(l, m),
    makeBranchKey(m, n),
    makeBranchKey(m, x),
  ]);

  // Compute the probability of the sampled paths for the updated history
  // Use the newly proposed state paths (not the original sampledPaths which are for different branches)
  const proposedPaths = new BranchPaths();
  proposedPaths.set(l, m, phi_lm);
  proposedPaths.set(m, n, phi_mn);
  proposedPaths.set(m, x, phi_mx);
  const logProbSampledPathsPrime = logSampledPathsProb(tempTreePrime, l, h_prime, proposedPaths, params);

  // Returns the FULL M-H acceptance log-ratio (proposal Q-ratio +
  // target log-likelihood ratio), matching the LaTeX
  // `\prunegraftalign` algorithm.  The runner does not add a further
  // target-ratio on top.
  const logTarget = makeTKFLogLikelihood(params);
  const logTargetHistory = logTarget(history);
  const logTargetHistoryPrime = logTarget(h_prime);
  const logHastingsRatio =
    (logProbSplitPrime - logProbSplit) +
    (logProbSampledPathsPrime - logProbSampledPaths) +
    (logTargetHistoryPrime - logTargetHistory);

  const breakdown: PruneGraftAlignBreakdown = {
    logProbSampledPathsFwd: logProbSampledPaths,
    logProbSampledPathsRev: logProbSampledPathsPrime,
    logProbSplit,
    logProbSplitPrime,
    logTargetHistory,
    logTargetHistoryPrime,
  };

  // FORWARD-COMPAT INJECTION POINT (roadmap F5.5, not yet wired): topology
  // changes here too, so a state-expanding term (relaxed clock, …) will patch
  // its slots + add a Hastings term via `applyHistoryProposedHooks` once this
  // move threads a `ChainState`.  No-op until a term defines `onHistoryProposed`;
  // see ts/priors.ts.
  return { h_prime, logHastingsRatio, breakdown };
}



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
export function PruneGraft(
  rng: RandomNumberGenerator,
  i: Node,
  j: Node,
  x: Node,
  l: Node,
  n: Node,
  history: History,
  l_lm: BranchLength,
  l_mx: BranchLength,
  params: TKF92Params
): { h_prime: History; logHastingsRatio: Real; breakdown: PruneGraftBreakdown } {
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
  const { tree, pairwise } = history;

  // Find sibling of x
  const k = Children(j, tree, i).find((child) => child !== x);
  if (k === undefined) throw new Error("Sibling node k not found");

  // Reuse the index of the deleted node j for the new midpoint m
  const m = j;

  // Build the MSA from the history
  const msa = BuildMSA(history);

  // Get the pairwise alignment between j and l
  const a_jl = GetPair(msa, j, l);

  // Delete the branch (j, x) from the history
  const [history_j, history_x, l_jx, a_jx] = DeleteBranch(j, x, history);

  // Check if the number of aligned j-l residues is the same as the number of aligned j-x residues
  // If so, we can proceed with an alignment-free prune-and-regraft move
  if (a_jl.size() === a_jx.size()) {
    // Merge branches (i, j) and (j, k) into (i, k)
    const [history_ik] = MergeBranches(i, j, k, history_j);

    // Sample state paths for the branch (l, n)
    const [sampledPaths, logProbSampledPaths] = SamplePaths(
      rng,
      new Set<BranchKey>([makeBranchKey(l, n)]),
      l,
      history_ik,
      params
    );

    // Sample the midpoint state paths and history.  Pass m's name from
    // the pre-merge history so the new midpoint preserves the j (= m)
    // node's name in the resulting history's nodeName.
    const nameForM_pg = history.nodeName.nodeToName.get(m);
    const [phi_lm, phi_mn, h_m, logProbMid] = SampleMidpoint(
      rng,
      l,
      m,
      n,
      history_ik,
      sampledPaths.get(l, n)!,
      l_lm,
      params,
      nameForM_pg,
    );

    // Convert the state path to a pairwise alignment
    const a_lm = StatePathToPairAlign(
      new TKF92JointPairHMM(params, l_lm),
      phi_lm
    );

    // Compose the alignments
    const a_mj = a_jl.compose(a_lm).transpose();

    // Check if the number of aligned residues is the same for j-m and j-x
    if (a_mj.size() === a_jx.size()) {
      const a_mx = a_mj.compose(a_jx);

      // Add the branch (m, x) to the history
      h_prime = AddBranch(m, x, h_m, history_x, l_mx, a_mx);

      // Compute the proposal probabilities
      const log_h1 = logSampledMidpointAlignProb(l, m, n, h_prime, params);
      const log_h2 = logSampledMidpointAlignProb(i, j, k, history, params);

      // Returns the FULL M-H acceptance log-ratio, matching the LaTeX
      // `\prunegraft` algorithm.
      const logTarget = makeTKFLogLikelihood(params);
      const logTargetHistory = logTarget(history);
      const logTargetHistoryPrime = logTarget(h_prime);
      logHastingsRatio =
        (log_h2 - log_h1) + (logTargetHistoryPrime - logTargetHistory);
      breakdown = {
        logProb_h1: log_h1,
        logProb_h2: log_h2,
        logTargetHistory,
        logTargetHistoryPrime,
      };
    }
  }

  // FORWARD-COMPAT INJECTION POINT (roadmap F5.5, not yet wired): this move
  // changes the topology (introduces/removes branches), so once it threads a
  // `ChainState`, a state-expanding term (e.g. relaxed clock) must patch its
  // per-branch slots and add a Hastings term here via
  // `applyHistoryProposedHooks(terms, oldState, h_prime.<history>, rng)` —
  // folding that `logHR` into `logHastingsRatio`.  No-op until a term defines
  // `onHistoryProposed`; see ts/priors.ts.
  return { h_prime, logHastingsRatio, breakdown };
}

// ====================================================================
// Async hot-path variants (Phase 4 stage 2b).
//
// Mirror of the sync functions above, with `await` threaded through to
// AlignNodesAsync / logAlignNodesProbAsync.  Used by runMCMCAsync.
// Sync API above stays unchanged.
// ====================================================================

/** Async variant of `SplitAndAlign`.  Identical semantics. */
export async function SplitAndAlignAsync(
  rng: RandomNumberGenerator,
  l: Node, m: Node, n: Node, x: Node,
  h_ln: History, h_x: History,
  phi_ln: SmideStatePath,
  l_lm: BranchLength, l_mx: BranchLength,
  guideMSA: MSA,
  K: Integer,
  envcoords: EnvelopeCoordinates,
  params: TKF92Params,
  nameForM?: string,
): Promise<[SmideStatePath, SmideStatePath, SmideStatePath, History, Real, Real, Real]> {
  const [phi_lm, phi_mn, h_m, logProbMid] = SampleMidpoint(rng, l, m, n, h_ln, phi_ln, l_lm, params, nameForM);
  const [guidepair, envcoords_mx] = MakePairGuide(l, m, n, x, h_m, guideMSA, envcoords);
  const [phi_mx, h_mx, logProbAlign] = await AlignNodesAsync(rng, m, x, h_m, h_x, l_mx, guidepair, K, envcoords_mx, params);
  const logProb = logProbMid + logProbAlign;
  return [phi_lm, phi_mn, phi_mx, h_mx, logProb, logProbMid, logProbAlign];
}

/** Async variant of `logSplitAndAlignProb`. */
export async function logSplitAndAlignProbAsync(
  l: Node, m: Node, n: Node, x: Node,
  history: History,
  phi_ln: SmideStatePath,
  phi_lm: SmideStatePath, phi_mn: SmideStatePath, phi_mx: SmideStatePath,
  guideMSA: MSA, K: Integer, envcoords: EnvelopeCoordinates, params: TKF92Params,
): Promise<Real> {
  const [guidepair, envcoords_mx] = MakePairGuide(l, m, n, x, history, guideMSA, envcoords);
  const logProbMid = logSampledMidpointPathProb(l, m, n, history, phi_ln, phi_lm, phi_mn, params);
  const logProbAlign = await logAlignNodesProbAsync(m, x, history, phi_mx, guidepair, K, envcoords_mx, params);
  return logProbMid + logProbAlign;
}

/** Async variant of `logSplitAndAlignProbDecomposed`. */
export async function logSplitAndAlignProbDecomposedAsync(
  l: Node, m: Node, n: Node, x: Node,
  history: History,
  phi_ln: SmideStatePath,
  phi_lm: SmideStatePath, phi_mn: SmideStatePath, phi_mx: SmideStatePath,
  guideMSA: MSA, K: Integer, envcoords: EnvelopeCoordinates, params: TKF92Params,
): Promise<[Real, Real, Real]> {
  const [guidepair, envcoords_mx] = MakePairGuide(l, m, n, x, history, guideMSA, envcoords);
  const logProbMid = logSampledMidpointPathProb(l, m, n, history, phi_ln, phi_lm, phi_mn, params);
  const logProbAlign = await logAlignNodesProbAsync(m, x, history, phi_mx, guidepair, K, envcoords_mx, params);
  return [logProbMid + logProbAlign, logProbMid, logProbAlign];
}

async function rewindIterStdAsync(
  rng: RandomNumberGenerator,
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
  const [phi_lm, phi_mn, phi_mx, h_mx, log_h1, log_h1_mid, log_h1_align] = await SplitAndAlignAsync(
    rng, l, m, n, x, history_prime, history_x, phi_ln_accumulating,
    l_lm, l_mx, guideMSA, bandWidth, envcoords, params, nameForM,
  );
  const [log_h2, log_h2_mid, log_h2_align] = await logSplitAndAlignProbDecomposedAsync(
    l, m, n, x, history_0, sampledPaths.get(l, n)!,
    sampledPaths.get(l, m)!, sampledPaths.get(m, n)!, sampledPaths.get(m, x)!,
    BuildMSA(h_mx), bandWidth, envcoords, params,
  );
  return { phi_lm, phi_mn, phi_mx, h_mx,
           log_h1, log_h1_mid, log_h1_align,
           log_h2, log_h2_mid, log_h2_align };
}

async function rewindIterDegAsync(
  rng: RandomNumberGenerator,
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
  const [phi_mx, h_mx, log_h1] = await AlignNodesAsync(
    rng, m, x, history_prime, history_x, l_mx, a_mx, bandWidth, envcoords_mx, params,
  );
  const jointHMM_mx = new TKF92JointPairHMM(params, l_mx);
  const guidepair_rev = StatePathToPairAlign(jointHMM_mx, phi_mx);
  const log_h2 = await logAlignNodesProbAsync(
    m, x, history_0, sampledPaths.get(m, x)!, guidepair_rev, bandWidth, envcoords_mx, params,
  );
  return { phi_mx, h_mx, guidepair_rev, log_h1, log_h2 };
}

/** Async variant of `AlignSubtreeRewindSplits`.  Diagnostic
 *  instrumentation omitted — the async runner doesn't currently feed
 *  the diag-* harnesses. */
export async function AlignSubtreeRewindSplitsAsync(
  rng: RandomNumberGenerator,
  splits: AlignSubtreeSplitEntry[],
  historyFlat: History,
  sampledPaths: BranchPaths,
  guideMSA: MSA,
  bandWidth: Integer,
  envcoords: EnvelopeCoordinates,
  params: TKF92Params,
): Promise<[History, SmideStatePath, Real, BranchPaths, Real, Real]> {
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
  for (let i = splits.length - 1; i >= 0; i--) {
    const [l, m, n, x, history_0, history_x, l_lm, l_mx, a_mx] = splits[i];
    if (n !== BOT) {
      const it = await rewindIterStdAsync(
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
    } else {
      const it = await rewindIterDegAsync(
        rng, m, x, history_0, history_x, history_prime,
        l_mx, a_mx, bandWidth, envcoords, params, sampledPaths,
      );
      logHR       += it.log_h2 - it.log_h1;
      logHR_align += it.log_h2 - it.log_h1;
      history_prime = it.h_mx;
      lastStatePath = it.phi_mx;
      postRebuildPaths.set(m, x, it.phi_mx);
    }
  }
  return [history_prime, lastStatePath, logHR, postRebuildPaths, logHR_mid, logHR_align];
}

/** Async variant of `AlignSubtree`. Returns [history, logHR].
 *
 *  `useAsyncLikelihood` (default false → byte-for-byte identical to the
 *  prior behaviour, using the sync f64 `makeTKFLogLikelihood` for the
 *  M-H target ratio).  When true, the target ratio is evaluated through
 *  `makeTKFLogLikelihoodAsync`, whose Felsenstein column-sum can run on
 *  the GPU (f32) when `gpuPolicy` enables it.  Detailed-balance note:
 *  GPU Felsenstein is f32 vs WASM f64, so the flag must be set
 *  CONSISTENTLY across every likelihood-eval site in a chain — see
 *  `AsyncMCMCConfig.useAsyncLikelihood`. */
export async function AlignSubtreeAsync(
  rng: RandomNumberGenerator,
  nodesToRealign: Set<Node>,
  rootNode: Node,
  orderedLeavesOfRealignedSubtree: Node[],
  history: History,
  bandWidth: Integer,
  params: TKF92Params,
  proposeEnvCoords?: (_rng: RandomNumberGenerator, msa: MSA, nodeset: Set<Node>) => EnvelopeCoordinates,
  logEnvCoordsProposalProb?: (msa: MSA, nodeset: Set<Node>, envCoords: EnvelopeCoordinates) => Real,
  useAsyncLikelihood: boolean = false,
): Promise<[History, Real]> {
  const subtreeToRealign = SubtreeBranches(nodesToRealign, history.tree);
  const [sampledPaths, logProbSampledPathsFwd] = SamplePaths(rng, subtreeToRealign, rootNode, history, params);
  const guideMSA = BuildMSA(history);
  let envcoords: EnvelopeCoordinates = null;
  const shouldProposeEnvCoords = proposeEnvCoords && logEnvCoordsProposalProb;
  if (shouldProposeEnvCoords) envcoords = proposeEnvCoords(rng, guideMSA, nodesToRealign);
  const [splits, historyFlat] = AlignSubtreeRecordSplits(
    nodesToRealign, orderedLeavesOfRealignedSubtree, rootNode, history, sampledPaths,
  );
  const [history_prime, lastStatePath, logProposalRatio, postRebuildPaths] = await AlignSubtreeRewindSplitsAsync(
    rng, splits, historyFlat, sampledPaths, guideMSA, bandWidth, envcoords, params,
  );
  let logHastingsRatio = logProposalRatio;
  if (shouldProposeEnvCoords) {
    const logEnvCoordsProposal = logEnvCoordsProposalProb(BuildMSA(history_prime), nodesToRealign, envcoords);
    const logEnvCoordsProposalPrime = logEnvCoordsProposalProb(guideMSA, nodesToRealign, envcoords);
    logHastingsRatio += logEnvCoordsProposalPrime - logEnvCoordsProposal;
  }
  const logProbSampledPathsRev = logSampledPathsProb(subtreeToRealign, rootNode, history_prime, postRebuildPaths, params);
  logHastingsRatio += logProbSampledPathsRev - logProbSampledPathsFwd;
  if (useAsyncLikelihood) {
    const logTargetAsync = makeTKFLogLikelihoodAsync(params);
    logHastingsRatio += (await logTargetAsync(history_prime)) - (await logTargetAsync(history));
  } else {
    const logTarget = makeTKFLogLikelihood(params);
    logHastingsRatio += logTarget(history_prime) - logTarget(history);
  }
  void lastStatePath;
  return [history_prime, logHastingsRatio];
}

/** Async variant of `PruneGraftAlign`.
 *
 *  `useAsyncLikelihood` (default false → byte-for-byte identical to the
 *  prior behaviour, sync f64 target ratio).  When true, the M-H target
 *  ratio is evaluated through `makeTKFLogLikelihoodAsync` (GPU-capable
 *  Felsenstein).  Same f32/f64 detailed-balance caveat as
 *  `AlignSubtreeAsync` — set the flag consistently chain-wide. */
export async function PruneGraftAlignAsync(
  rng: RandomNumberGenerator,
  i: Node, j: Node, x: Node,
  l: Node, n: Node,
  history: History,
  l_lm: BranchLength, l_mx: BranchLength,
  bandWidth: Integer,
  params: TKF92Params,
  useAsyncLikelihood: boolean = false,
): Promise<[History, Real]> {
  const { branchLength, pairwise, seqLen, tree } = history;
  const guideMSA = BuildMSA(history);
  const k = Children(j, tree, i).find((c) => c !== x);
  if (k === undefined) throw new Error('Sibling node k not found');
  const tempTree = new Set<BranchKey>([
    makeBranchKey(i, j), makeBranchKey(j, k), makeBranchKey(j, x),
  ]);
  const [sampledPaths, logProbSampledPaths] = SamplePaths(rng, tempTree, i, history, params);
  const [history_j, history_x, _l_jx, _a_jx] = DeleteBranch(j, x, history);
  const [history_ik, _l_ij, _history_j_merged] = MergeBranches(i, j, k, history_j);
  void _l_jx; void _a_jx; void _l_ij; void _history_j_merged;
  const m = j;
  // Preserve m's original name across SplitBranch so nodeName stays consistent
  // (matches the sync PruneGraftAlign at line ~2300 and rewindIterStdAsync
  // at line ~2432; without this, isValidHistory occasionally rejects h_prime
  // because the post-PGA nodeName ends up size-mismatched after the AddBranch
  // merges in SplitBranch).
  const nameForM_pg = history.nodeName.nodeToName.get(m);
  const jointHMM_ln = new TKF92JointPairHMM(params, branchLength.get(makeBranchKey(l, n))!);
  const alignment_ln = pairwise.get(l, n)!;
  const seqLen_l = seqLen.get(l)!;
  const seqLen_n = seqLen.get(n)!;
  const [phi_ln, _logProb_ln] = AlignTraceback(rng, jointHMM_ln, seqLen_l, seqLen_n, alignment_ln);
  void _logProb_ln;
  const envcoords = null;
  const [phi_lm, phi_mn, phi_mx, h_prime, logProbSplit] = await SplitAndAlignAsync(
    rng, l, m, n, x, history_ik, history_x, phi_ln, l_lm, l_mx,
    guideMSA, bandWidth, envcoords, params, nameForM_pg,
  );
  const phi_ik = ComposeSmideStatePaths(sampledPaths.get(i, j)!, sampledPaths.get(j, k)!);
  const logProbSplitPrime = await logSplitAndAlignProbAsync(
    i, j, k, x, history, phi_ik,
    sampledPaths.get(i, j)!, sampledPaths.get(j, k)!, sampledPaths.get(j, x)!,
    BuildMSA(h_prime), bandWidth, envcoords, params,
  );
  const tempTreePrime = new Set<BranchKey>([
    makeBranchKey(l, m), makeBranchKey(m, n), makeBranchKey(m, x),
  ]);
  const proposedPaths = new BranchPaths();
  proposedPaths.set(l, m, phi_lm);
  proposedPaths.set(m, n, phi_mn);
  proposedPaths.set(m, x, phi_mx);
  const logProbSampledPathsPrime = logSampledPathsProb(tempTreePrime, l, h_prime, proposedPaths, params);
  let logTargetRatio: Real;
  if (useAsyncLikelihood) {
    const logTargetAsync = makeTKFLogLikelihoodAsync(params);
    logTargetRatio = (await logTargetAsync(h_prime)) - (await logTargetAsync(history));
  } else {
    const logTarget = makeTKFLogLikelihood(params);
    logTargetRatio = logTarget(h_prime) - logTarget(history);
  }
  const logHastingsRatio =
    (logProbSplitPrime - logProbSplit)
    + (logProbSampledPathsPrime - logProbSampledPaths)
    + logTargetRatio;
  return [h_prime, logHastingsRatio];
}
