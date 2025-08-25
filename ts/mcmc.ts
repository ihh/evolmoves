import { Integer, Real, RandomNumberGenerator, fisherYatesShuffle } from "./mathutil";
import { PairwiseAlignment, GetPairwiseAlignment } from "./pairalign";
import { Node, Tree, BranchKey, parseBranch, Parent, Children, SubtreeBranches, BranchLength, GetTreeNodes, makeBranchKey  } from "./tree";
import { AlignTraceback, logPathTransProb, logPairAlignGapProb, StripPath, StatePathToPairAlign, DescendantLength } from "./hmm";
import { MSA, ColumnResidues, GetPair, NodeNameMap } from "./msa";
import { History, BuildMSA, AddBranch, DeleteBranch, SplitBranch, MergeBranches, MakeEnvelope, MakePairGuide, EnvelopeCoordinates, PairwiseEnvelopeCoordinates, GetPairwiseEnvelopeCoordinates } from "./history";
import { TKF92Params, TKF92JointPairHMM, TKF92CondPairHMM, TriadHMM, TriadElim, TriadForwardMatrix, TriadRestoreNullState, SplitTriadPath } from "./tkf";
import { ComposeSmideStatePaths, SmideForwardMatrix, SmideStatePath, ReverseSmideStatePath, SmideStateIndex } from "./smide";
import { ColumnLogProb, logHistoryRootPSWM, precomputeFelsensteinParams } from "./felsenstein";
import { SeqLenMap } from "./sequence";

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
  // Sample a random branch uniformly from the tree
  const branches = Array.from(tree);
  const randomBranch = branches[Math.floor(rng() * branches.length)];
  const [i, j] = parseBranch(randomBranch);

  const nodes = GetTreeNodes(tree);

  // Initialize sets
  const sampledNodes = new Set<Node>([i, j]);
  const peripheralNodes = new Set<Node>([i, j]);
  const unvisitedNodes = new Set<Node>([i, j]);

  // Expand the subtree
  while (unvisitedNodes.size > 0) {
    // sample a random unvisited node
    const currentNode = Array.from(unvisitedNodes)[Math.floor(rng() * unvisitedNodes.size)];

    if (rng() < p) {
      const neighbors = Array.from(tree)
        .map ((branchKey) => parseBranch(branchKey))
        .filter((branch) => {
          const [u, v] = branch;
          return (u === currentNode || v === currentNode) && !sampledNodes.has(u === currentNode ? v : u);
        })
        .map((branch) => (branch[0] === currentNode ? branch[1] : branch[0]));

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

  // Randomly permute the root and leaf order
  const peripheralArray = fisherYatesShuffle (rng, Array.from(peripheralNodes));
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
      return ReverseSmideStatePath(storedPath);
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
      this.paths.set(key, ReverseSmideStatePath(path));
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
    const ancestor = m === rootNode ? m : n;
    const descendant = m === rootNode ? n : m;

    const branchLength = history.branchLength.get(makeBranchKey(ancestor, descendant))!;
    const jointHMM = new TKF92JointPairHMM(params, branchLength);

    const alignment = GetPairwiseAlignment (history.pairwise, ancestor, descendant)!;
    const seqLenAncestor = history.seqLen.get(ancestor)!;
    const seqLenDescendant = history.seqLen.get(descendant)!;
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
    const ancestor = m === rootNode ? m : n;
    const descendant = m === rootNode ? n : m;

    const branchLength = history.branchLength.get(makeBranchKey(ancestor, descendant))!;
    const jointHMM = new TKF92JointPairHMM(params, branchLength);

    const statePath = statePaths.get(ancestor, descendant)!;
    const alignment = GetPairwiseAlignment (history.pairwise, ancestor, descendant)!;
    const seqLenAncestor = history.seqLen.get(ancestor)!;
    const seqLenDescendant = history.seqLen.get(descendant)!;

    logProb += logPathTransProb(jointHMM, statePath) - logPairAlignGapProb(jointHMM, alignment, seqLenAncestor, seqLenDescendant);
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
  params: TKF92Params
): [SmideStatePath, SmideStatePath, History, Real] {
  const t_ln = h_ln.branchLength.get(makeBranchKey(l, n))!;
  const t_mn = t_ln - t_lm;

  const joint = new TKF92JointPairHMM(params, t_lm);
  const cond = new TKF92CondPairHMM(params, t_mn);
  const triadHMM = new TriadHMM (joint, cond);
  const elimHMM = TriadElim(triadHMM);

  const stripped = StripPath(phi_ln);
  const fwd = new TriadForwardMatrix(elimHMM, stripped);
  const { path: reducedTrace, logProb: logReducedProb } = fwd.traceback(rng);
  const { path: restoredTrace, logProb: logRestoredProb } = TriadRestoreNullState (triadHMM, reducedTrace, rng);
  const [phi_lm, phi_mn] = SplitTriadPath(restoredTrace);
  const a_lm = StatePathToPairAlign (joint, phi_lm);
  const a_mn = StatePathToPairAlign (cond, phi_mn);

  const seqLen_m = DescendantLength (joint, phi_lm);
  const h_m = SplitBranch(l,m,n,h_ln,t_lm,t_mn,seqLen_m,a_lm,a_mn);

  const a_ln = h_ln.pairwise.get(makeBranchKey(l,n))!;
  console.warn({l,m,n,phi_lm,phi_mn,a_lm,a_lm_pairs:a_lm.getPairs(),a_mn,a_mn_pairs:a_mn.getPairs(),a_ln,a_ln_pairs:a_ln.getPairs(),phi_ln,
    seqLen_m});

  const logProb = logReducedProb + logRestoredProb; // p_1 * p_2 in the original algorithm

  return [phi_lm, phi_mn, h_m, logProb];
}

/**
 * Computes the log probability of a sampled midpoint configuration.
 * 
 * This function calculates the probability of splitting a branch (l,n) with a given state path
 * at a new midpoint m, yielding the given state paths for the resulting branches (l,m) and (m,n).
 * It accounts for the difference in probability between the original single
 * branch and the split configuration.
 * 
 * @param l First terminal node
 * @param m Midpoint node
 * @param n Second terminal node
 * @param h_ln History containing the original (l,n) branch
 * @param phi_ln Original state path for branch (l,n)
 * @param phi_lm State path for branch (l,m)
 * @param phi_mn State path for branch (m,n)
 * @param params TKF92 model parameters
 * @returns Log probability of the midpoint configuration
 */
export function logSampledMidpointProb(
  l: Node,
  m: Node,
  n: Node,
  h_ln: History,
  phi_ln: SmideStatePath,
  phi_lm: SmideStatePath,
  phi_mn: SmideStatePath,
  params: TKF92Params
): Real {
  const t_lm = h_ln.branchLength.get(makeBranchKey(l, m))!;
  const t_mn = h_ln.branchLength.get(makeBranchKey(m, n))!;
  const t_ln = t_lm + t_mn;

  const jointHMM_ln = new TKF92JointPairHMM(params, t_ln);
  const jointHMM_lm = new TKF92JointPairHMM(params, t_lm);
  const condHMM_mn = new TKF92CondPairHMM(params, t_mn);

  const logProb_lm = logPathTransProb(jointHMM_lm, phi_lm);
  const logProb_mn = logPathTransProb(condHMM_mn, phi_mn);
  // const logProb_ln = logPathTransProb(jointHMM_ln, phi_ln);

  const combinedPath = ComposeSmideStatePaths (phi_lm, phi_mn);
  const logProb_combined = logPathTransProb(jointHMM_ln, combinedPath);

  return logProb_lm + logProb_mn - logProb_combined;
}

/**
 * Computes the log probability of a sampled midpoint alignment pair.
 * 
 * This function calculates the probability of the pairwise alignments
 * resulting from splitting a branch at a midpoint, considering only
 * the alignment structure (not the state paths).
 * 
 * @param l First terminal node
 * @param m Midpoint node
 * @param n Second terminal node
 * @param history History containing the split branch configuration
 * @param params TKF92 model parameters
 * @returns Log probability of the midpoint alignment pair
 */
export function logSampledMidpairProb(
  l: Node,
  m: Node,
  n: Node,
  history: History,
  params: TKF92Params
): Real {
  const l_lm = history.branchLength.get(makeBranchKey(l, m))!;
  const l_mn = history.branchLength.get(makeBranchKey(m, n))!;
  const l_ln = l_lm + l_mn;

  const jointHMM_lm = new TKF92JointPairHMM(params, l_lm);
  const condHMM_mn = new TKF92CondPairHMM(params, l_mn);
  const jointHMM_ln = new TKF92JointPairHMM(params, l_ln);

  const pairwise_lm = GetPairwiseAlignment (history.pairwise, l, m)!;
  const pairwise_mn = GetPairwiseAlignment (history.pairwise, m, n)!;
  const pairwise_ln = GetPairwiseAlignment (history.pairwise, l, n)!;

  const seqLen_l = history.seqLen.get(l)!;
  const seqLen_m = history.seqLen.get(m)!;
  const seqLen_n = history.seqLen.get(n)!;

  const logProb_lm = logPairAlignGapProb(jointHMM_lm, pairwise_lm, seqLen_l, seqLen_m);
  const logProb_mn = logPairAlignGapProb(condHMM_mn, pairwise_mn, seqLen_m, seqLen_n);
  const logProb_ln = logPairAlignGapProb(jointHMM_ln, pairwise_ln, seqLen_l, seqLen_n);

  return logProb_lm + logProb_mn - logProb_ln;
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

  // Create an alignment envelope
  const envelope = MakeEnvelope(seqm.length, seqx.length, jointHMM, guidepair, K, envcoords);

  // Perform forward matrix computation
  const forwardMatrix = new SmideForwardMatrix(jointHMM, seqm, seqx, envelope);

  // Traceback to get the state path and its probability
  const { path: statePath, logProb } = forwardMatrix.traceback(rng);

  // Convert the state path to a pairwise alignment
  const alignment = StatePathToPairAlign(jointHMM, statePath);

  // Add the branch to the history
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

  // Create an alignment envelope
  const envelope = MakeEnvelope(seqm.length, seqx.length, jointHMM, guidepair, K, envcoords);

  // Perform forward matrix computation
  const forwardMatrix = new SmideForwardMatrix(jointHMM, seqm, seqx, envelope);

  // Compute the probability of the state path
  const logPathProb = logPathTransProb(jointHMM, phi_mx);

  // Compute the forward probability
  const logForwardProb = forwardMatrix.getLogForward();

  // Return the probability of the state path given the alignment
  return logPathProb - logForwardProb;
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
  params: TKF92Params
): [SmideStatePath, SmideStatePath, SmideStatePath, History, Real] {
  // Sample the midpoint state paths and history
  const [phi_lm, phi_mn, h_m, logProbMid] = SampleMidpoint(rng, l, m, n, h_ln, phi_ln, l_lm, params);

  // Generate guide pair alignment and envelope coordinates for (m, x)
  const [guidepair, envcoords_mx] = MakePairGuide(l, m, n, x, h_m, guideMSA, envcoords);

  // Align nodes (m, x) and update history
  const [phi_mx, h_mx, logProbAlign] = AlignNodes(rng, m, x, h_m, h_x, l_mx, guidepair, K, envcoords_mx, params);

  // Compute the combined log probability
  const logProb = logProbMid + logProbAlign;

  return [phi_lm, phi_mn, phi_mx, h_mx, logProb];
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
  const logProbMid = logSampledMidpointProb(l, m, n, history, phi_ln, phi_lm, phi_mn, params);

  // Compute the probability of the alignment for (m, x)
  const logProbAlign = logAlignNodesProb(m, x, history, phi_mx, guidepair, K, envcoords_mx, params);

  // Combine the probabilities
  return logProbMid + logProbAlign;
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
    const msa = BuildMSA(history);
    const nodes = Array.from(GetTreeNodes(history.tree));
    const rootNode = nodes[nodes.length - 1]; // Assuming the last node is the root
    const prefels = precomputeFelsensteinParams(params.sub, history.branchLength, history.tree, rootNode);
    for (const col of msa)
      logLikelihood += ColumnLogProb(ColumnResidues(col,history.seqs), col, history.tree, prefels, rootNode); 
    return logLikelihood;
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
): [History, Real] {

  // Extract components of the history
  const { branchLength, pairwise, seqLen, tree : origTree } = history;

  // Sample state paths for the subtree
  const subtreeToRealign = SubtreeBranches (nodesToRealign, origTree);
  const [sampledPaths, logProbSampledPaths] = SamplePaths(rng, subtreeToRealign, rootNode, history, params);

  // Build a guide MSA from the history
  const guideMSA = BuildMSA(history);

  // Default to using global envelopes
  let envcoords: EnvelopeCoordinates = null;

  // Check if a proposal function for envelope coordinates is provided
  const shouldProposeEnvCoords = proposeEnvCoords && logEnvCoordsProposalProb;
  if (shouldProposeEnvCoords) {
    envcoords = proposeEnvCoords(rng, guideMSA, nodesToRealign);
  }
  
  const splits: Array<[Node, Node, Node, Node, History, History, BranchLength, BranchLength]> = [];

  while (orderedLeavesOfRealignedSubtree.length > 1) {
    const x = orderedLeavesOfRealignedSubtree.pop()!;
    const m = Parent (x, history.tree, rootNode);
    if (!m) throw new Error ("m not found");
    const l = Parent (m, history.tree, rootNode);
    if (!l) throw new Error ("l not found");
    const n_arr = Children (m, history.tree, rootNode).filter ((c) => c != x);
    if (n_arr.length !== 1) // Ensure n_arr is an array of length 1
      throw new Error ("Unique sibling not found");
    const n = n_arr[0];

    const [history_m_orig, history_x, l_mx, a_mx] = DeleteBranch(m, x, history);
    const [history_ln, l_lm, history_m] = MergeBranches(l, m, n, history_m_orig);

    const phi_ln = ComposeSmideStatePaths(
      sampledPaths.get(l, m)!,
      sampledPaths.get(m, n)!
    );

    splits.push([l, m, n, x, history, history_x, l_lm, l_mx]);
    history = history_ln;
  }

  const x = orderedLeavesOfRealignedSubtree.pop()!;
  const m = Parent(x, history.tree, rootNode);
  if (!m) throw new Error("Parent node m not found");
  const l = Parent(m, history.tree, rootNode);
  if (!l) throw new Error("Parent node l not found");

  const [history_m, history_x, l_mx, a_mx] = DeleteBranch(m, x, history);

  // Initialize an empty state path
  const phi = new BranchPaths();

  // Map envelope coordinates to (m,x)
  const envcoords_mx = GetPairwiseEnvelopeCoordinates(m, x, envcoords);

  // Align nodes (m, x) and update history
  let [phi_mx, history_prime, log_h1] = AlignNodes(
    rng,
    m,
    x,
    history_m,
    history_x,
    l_mx,
    a_mx,
    bandWidth,
    envcoords_mx,
    params
  );
  phi.set(m, x, phi_mx);

  // Compute the probability of the alignment for (m, x)
  const log_h2 = logAlignNodesProb(
    m,
    x,
    history,
    phi_mx,
    a_mx,
    bandWidth,
    envcoords_mx,
    params
  );

  // Compute the Hastings ratio
  let logHastingsRatio = log_h2 - log_h1;

  for (const [l, m, n, x, history_0, history_x, l_lm, l_mx] of splits) {
    const phi_ln = phi.get(l, n)!;
    // Perform split-and-align for the current split
    const [phi_lm, phi_mn, phi_mx, h_mx, log_split_h1] = SplitAndAlign(
      rng,
      l,
      m,
      n,
      x,
      history_prime,
      history_x,
      phi_ln,
      l_lm,
      l_mx,
      guideMSA,
      bandWidth,
      envcoords,
      params
    );

    // Compute the probability of the split-and-align move
    const log_split_h2 = logSplitAndAlignProb(
      l,
      m,
      n,
      x,
      history_0,
      phi_ln,
      phi_lm,
      phi_mn,
      phi_mx,
      guideMSA,
      bandWidth,
      envcoords,
      params
    );

    // Update the Hastings ratio
    logHastingsRatio += log_split_h2 - log_split_h1;

    // Update the history
    history_prime = h_mx;
  }

  if (shouldProposeEnvCoords) {
    const logEnvCoordsProposal = logEnvCoordsProposalProb(BuildMSA(history_prime), nodesToRealign, envcoords);
    const logEnvCoordsProposalPrime = logEnvCoordsProposalProb(guideMSA, nodesToRealign, envcoords);
    logHastingsRatio += logEnvCoordsProposal - logEnvCoordsProposalPrime;
  }

  const logTarget = makeTKFLogLikelihood(params);
  logHastingsRatio += logSampledPathsProb(subtreeToRealign, rootNode, history_prime, sampledPaths, params)
                        + logTarget(history_prime)
                        - logTarget(history);

  // \Return $\history', h$
  return [history_prime, logHastingsRatio];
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
): { h_prime: History; logHastingsRatio: Real } {
  // Extract components of the history
  const { branchLength, pairwise, seqLen, tree } = history;

  // Build a guide MSA from the history
  const guideMSA = BuildMSA(history);

  // Find sibling of x
  const k = Children(j, tree, i).find((child) => child !== x);
  if (!k) throw new Error("Sibling node k not found");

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
  const alignment_ln = GetPairwiseAlignment (pairwise, l, n)!;
  const seqLen_l = seqLen.get(l)!;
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

  // Compute the probability of the split-and-align move
  const logProbSplitPrime = logSplitAndAlignProb(
    i,
    j,
    k,
    x,
    history,
    sampledPaths.get(l, n)!,
    phi_lm,
    phi_mn,
    phi_mx,
    guideMSA,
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
  const logProbSampledPathsPrime = logSampledPathsProb(tempTreePrime, l, h_prime, sampledPaths, params);

  // Compute the Hastings ratio
  const logTarget = makeTKFLogLikelihood(params);
  const logHastingsRatio =
    (logProbSplitPrime - logProbSplit) +
    (logProbSampledPathsPrime - logProbSampledPaths) +
    (logTarget(h_prime) - logTarget(history));

  return { h_prime, logHastingsRatio };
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
): { h_prime: History; logHastingsRatio: Real } {
  // Default to a null move
  let h_prime = history;
  let logHastingsRatio: Real = 0;

  // Extract components of the history
  const { tree, pairwise } = history;

  // Find sibling of x
  const k = Children(j, tree, i).find((child) => child !== x);
  if (!k) throw new Error("Sibling node k not found");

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

    // Sample the midpoint state paths and history
    const [phi_lm, phi_mn, h_m, logProbMid] = SampleMidpoint(
      rng,
      l,
      m,
      n,
      history_ik,
      sampledPaths.get(l, n)!,
      l_lm,
      params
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
      const log_h1 = logSampledMidpairProb(l, m, n, h_prime, params);
      const log_h2 = logSampledMidpairProb(i, j, k, history, params);

      // Compute the Hastings ratio
      const logTarget = makeTKFLogLikelihood(params);
      logHastingsRatio =
        (log_h2 - log_h1) + (logTarget(h_prime) - logTarget(history));
    }
  }

  return { h_prime, logHastingsRatio };
}

/**
 * Validates that a NodeNameMap object is well-formed and consistent.
 * 
 * This function checks that the nodeToName and nameToNode maps are consistent
 * and have the same number of entries, forming a proper bidirectional mapping.
 * 
 * @param nodeName - The NodeNameMap object to validate
 * @returns True if the NodeNameMap is valid, false otherwise
 */
export function isValidNodeNameMap(nodeName: NodeNameMap): boolean {
  try {
    const { nodeToName, nameToNode } = nodeName;
    
    // Check that both maps have the same size
    if (nodeToName.size !== nameToNode.size) {
      return false;
    }
    
    // Check that the mappings are consistent
    for (const [node, name] of nodeToName.entries()) {
      if (nameToNode.get(name) !== node) {
        return false; // Inconsistent mapping
      }
    }
    
    for (const [name, node] of nameToNode.entries()) {
      if (nodeToName.get(node) !== name) {
        return false; // Inconsistent mapping
      }
    }
    
    return true;
  } catch (error) {
    return false; // Any error means invalid
  }
}

/**
 * Validates that a History object is well-formed.
 * 
 * This function checks that all components of a History are consistent:
 * - 'tree' is a rooted binary tree
 * - 'branchLength' has a non-negative numerical value for every branch in 'tree' (and no extra values)
 * - either 'nodeName' is empty, or it represents a one-to-one mapping between leaf node indices and unique names
 * - 'seqs' has an entry for every leaf node (and no other entries)
 * - 'seqLen' has an entry for every node
 * - 'pairwise' has a pairwise alignment for every branch in 'tree', and for every match (i,j) between sequences of lengths L,M, the coords are all consistent with the lengths, i.e. 1<=i<=L and 1<=j<=M
 * 
 * @param history - The History object to validate
 * @returns True if the History is valid, false otherwise
 */
export function isValidHistory(history: History): boolean {
  try {
    const { tree, branchLength, nodeName, seqs, seqLen, pairwise } = history;
    
    // Get all nodes from the tree
    const allNodes = GetTreeNodes(tree);
    if (allNodes.size === 0) {
      return false; // Empty tree
    }
    
    // Check that tree is rooted binary tree
    // Every internal node should have exactly 2 children, leaf nodes should have 0 children
    const leafNodes = new Set<Node>();
    const internalNodes = new Set<Node>();
    const root = Math.max(...allNodes); // Choose root as max node
    
    for (const node of allNodes) {
      const children = Children(node, tree, root);
      if (children.length === 0) {
        leafNodes.add(node);
      } else if (children.length === 2) {
        internalNodes.add(node);
      } else {
        return false; // Not a binary tree
      }
    }
    
    // Check that there is exactly one root (node with no parent)
    let rootCount = 0;
    for (const node of allNodes) {
      const parent = Parent(node, tree, root);
      if (!parent) {
        rootCount++;
      }
    }
    if (rootCount !== 1) {
      return false; // Not rooted or multiple roots
    }
    
    // Check branchLength has non-negative value for every branch and no extras
    const treeBranches = new Set(tree.keys());
    const branchLengthKeys = new Set(branchLength.keys());
    
    if (treeBranches.size !== branchLengthKeys.size) {
      return false; // Mismatch in number of branches
    }
    
    for (const branch of treeBranches) {
      if (!branchLengthKeys.has(branch)) {
        return false; // Missing branch length
      }
      const length = branchLength.get(branch)!;
      if (typeof length !== 'number' || length < 0) {
        return false; // Invalid branch length
      }
    }
    
    // Check nodeName mapping using the dedicated validator
    if (!isValidNodeNameMap(nodeName)) {
      return false; // Invalid node name mapping
    }
    
    // Check that all nodes referenced in nodeName actually exist in the tree
    for (const node of nodeName.nodeToName.keys()) {
      if (!allNodes.has(node)) {
        return false; // Node name references non-existent node
      }
    }
    
    // Check seqs has entry for every leaf node and no other entries
    const seqsKeys = new Set(seqs.keys());
    if (seqsKeys.size !== leafNodes.size) {
      return false; // Mismatch in sequence count
    }
    
    for (const node of leafNodes) {
      if (!seqsKeys.has(node)) {
        return false; // Missing sequence for leaf node
      }
    }
    
    for (const node of seqsKeys) {
      if (!leafNodes.has(node)) {
        return false; // Sequence for non-leaf node
      }
    }
    
    // Check seqLen has entry for every node
    const seqLenKeys = new Set(seqLen.keys());
    if (seqLenKeys.size !== allNodes.size) {
      return false; // Mismatch in sequence length count
    }
    
    for (const node of allNodes) {
      if (!seqLenKeys.has(node)) {
        return false; // Missing sequence length
      }
      const length = seqLen.get(node)!;
      if (typeof length !== 'number' || length < 0) {
        return false; // Invalid sequence length
      }
    }
    
    // Check pairwise alignments
    const pairwiseKeys = new Set(pairwise.keys());
    if (pairwiseKeys.size !== treeBranches.size) {
      return false; // Mismatch in pairwise alignment count
    }
    
    for (const branch of treeBranches) {
      if (!pairwiseKeys.has(branch)) {
        return false; // Missing pairwise alignment
      }
      
      const [ancestor, descendant] = parseBranch(branch);
      const alignment = pairwise.get(branch)!;
      const ancestorLength = seqLen.get(ancestor)!;
      const descendantLength = seqLen.get(descendant)!;
      
      // Check alignment coordinates are valid
      for (const [i, j] of alignment.getPairs()) {
        if (i < 0 || i >= ancestorLength || j < 0 || j >= descendantLength) {
          return false; // Invalid alignment coordinates
        }
      }
    }
    
    return true;
  } catch (error) {
    return false; // Any error means invalid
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