import { Integer, Real, logSumExp, RandomNumberGenerator, fisherYatesShuffle } from "./mathutil";
import { SeqLen, Alphabet, NodeSeqMap, NodeSymMap, SeqLenMap, SeqPos } from "./sequence";
import { PairwiseAlignment, PairwiseAlignmentMap } from "./pairalign";
import { Node, Tree, BranchKey, parseBranch, Parent, Children, Descendants, SubtreeBranches, BranchLength, BranchLengthMap, GetTreeNodes, canonicalBranch  } from "./tree";
import { PairHMM, StateIndex, StatePath, AlignTraceback, logPathTransProb, logPairAlignGapProb, StripPath, StatePathToPairAlign, DescendantLength } from "./hmm";
import { MSA, History, ColumnResidues, GetPair, AlignedPos, BuildMSAFromHistory as BuildMSA, MSAColumn, BuildMSAFromHistory } from "./msa";
import { FullEnvelope, AlignmentEnvelope, LocalAlignmentEnvelope, AlignmentBandedEnvelope } from "./envelope";
import { AddBranch, DeleteBranch, SplitBranch, MergeBranches, MakeEnvelope, MakePairGuide, MakeSubtree, EnvelopeCoordinates, PairwiseEnvelopeCoordinates, GetPairwiseEnvelopeCoordinates } from "./history";
import { TKF92Params, TKF92JointPairHMM, TKF92CondPairHMM, TriadHMM, TriadElim, TriadForwardMatrix, TriadRestoreNullState, SplitTriadPath, ComposeTriadPath } from "./tkf";
import { ComposeSmideStatePaths, SmideForwardMatrix } from "./smide";
import { ColumnLogProb, logHistoryRootPSWM, precomputeFelsensteinParams } from "./felsenstein";
import { log } from "mathjs";

// SampleSubtree: (RandomNumberGenerator, Set<Node>, Tree, p:Real) => [Set<Node>, Tree, Node, Set<Node>]
/*

\begin{algorithm}
\caption{$\samplesubtree(\nodeset,\tree,p)$}
\alglabel{samplesubtree}
\algrequire{A binary tree $(\nodeset,\tree)$ and a subtree extension probability $p$}
\algensure{A randomly sampled subtree, with random root and leaf order}
\begin{algorithmic}
\State Sample a random branch $(i,j)$ uniformly from $\tree$
\State $\nodeset' \gets \{ i, j \}$  \Comment{Sampled nodes}
\State $E \gets \{ i, j \}$  \Comment{Peripheral nodes}
\State $U \gets \{ i, j \}$  \Comment{Unvisited peripheral nodes}
\State \While{$U \neq \emptyset$}
\State Pick any $j \in U$
\State \If{Bernoulli$(p)$}
\State $C \gets \{i: \canonical{ij} \in \tree, i \notin \nodeset' \}$ \Comment{Previously unsampled neighbors of $j$}
\State $\nodeset' \gets \nodeset' \cup C$
\State $U \gets U \cup C$
\State $E \gets \left( E \cup C \right) \setminus \{j\}$
\EndIf
\State $U \gets U \setminus \{j\}$
\EndWhile
\\
\State $\tree' \gets \subtreeBranches(\nodeset',\tree)$
\State $[\rootnode] + \leafset' \gets$ random permutation of $E$
\\
\Return $\nodeset', \tree', \rootnode, \leafset'$
\end{algorithmic}
\end{algorithm}
*/
export function SampleSubtree(
  rng: RandomNumberGenerator,
  nodeset: Set<Node>,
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

// SamplePaths: (RandomNumberGenerator, Tree, Node, History, TKF92Params) => [StatePath, Real]
/*

\begin{algorithm}
\caption{$\samplepaths(\tree',\rootnode,\history,\params)$}
\alglabel{samplepaths}
\index{\samplepaths}
\algrequire{A history $\history=(\nodeset,\tree,\ldots)$, a subset of branches $\tree'$ rooted at $\rootnode$, and parameters}
\algensure{State paths for the branches in $\tree'$, sampled conditioned on the alignments in $\history$}
\begin{algorithmic}
\State $\nodeset,\tree,\branch,\len,\pairwise \gets \history$
\State $\psi \gets \emptyset$
\State $p \gets 1$
\State \For{$(m,n) \in \tree$}
\State $(m,n) \gets (\anc(m,n),\desc(m,n))$
\State $M^{(mn)} \gets \jointpairhmm(\insrate,\delrate,\fragext,\submat,\eqm,\branch_{\canonical{mn}})$
\State $\psi_{mn}, p^{(mn)} \gets \aligntrace(M^{(mn)},\len_m,\len_n,\pairwise_{mn})$
\State $p \gets p \times p^{(mn)}$
\EndFor
\\
\Return $\psi, p$  \Comment{$p = \prob{\psi|\history}$}
\end{algorithmic}
\end{algorithm}
*/
export type BranchPaths = Map<BranchKey,StatePath>;
export function SamplePaths(
  rng: RandomNumberGenerator,
  subtree: Tree,
  rootNode: Node,
  history: History,
  params: TKF92Params
): [BranchPaths, Real] {
  const branchPaths: BranchPaths = new Map();
  let logProb: Real = 0;

  for (const branch of subtree) {
    const [m, n] = parseBranch(branch);
    const ancestor = m === rootNode ? m : n;
    const descendant = m === rootNode ? n : m;

    const branchLength = history.branchLength.get(canonicalBranch(ancestor, descendant))!;
    const jointHMM = new TKF92JointPairHMM(params, branchLength);

    const alignment = history.pairwise.get(canonicalBranch(ancestor, descendant))!;
    const seqLenAncestor = history.seqLen.get(ancestor)!;
    const seqLenDescendant = history.seqLen.get(descendant)!;
    const [statePath, branchLogProb] = AlignTraceback(rng, jointHMM, seqLenAncestor, seqLenDescendant, alignment);

    branchPaths.set(canonicalBranch(ancestor, descendant), statePath);
    logProb += branchLogProb;
  }

  return [branchPaths, logProb];
}

// logSampledPathsProb: (Tree, Node, History, StatePath, TKF92Params) => Real
/*

\begin{algorithm}
\caption{$\samplepathsprob(\tree',\rootnode,\history,\statepath,\params)$}
\alglabel{samplepathsprob}
\index{\samplepathsprob}
\algrequire{A history $\history=(\nodeset,\tree,\ldots)$, a subset of branches $\tree'$ rooted at $\rootnode$, state paths for the branches, and parameters}
\algensure{Posterior probability of the state paths, conditioned on $\history$}
\begin{algorithmic}
\State $\nodeset,\tree,\branch,\len,\pairwise \gets \history$
\State $p \gets 1$
\State \For{$(m,n) \in \tree$}
\State $(m,n) \gets (\anc(m),\desc(m))$
\State $M^{(mn)} \gets \jointpairhmm(\insrate,\delrate,\fragext,\submat,\eqm,\branch_{\canonical{mn}})$
\State $p_1 \gets \pathtransprob(\statepath_{mn},M^{(mn)})$
\State $p_2 \gets \pairgapprob(\pairwise_{mn},\len_m,\len_n,M^{(mn)})$
\State $p \gets p \times p_1\ /\ p_2$
\EndFor
\\
\Return $p$  \Comment{$p = \prob{\statepath|\history}$}
\end{algorithmic}
\end{algorithm}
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

    const branchLength = history.branchLength.get(canonicalBranch(ancestor, descendant))!;
    const jointHMM = new TKF92JointPairHMM(params, branchLength);

    const statePath = statePaths.get(canonicalBranch(ancestor, descendant))!;
    const alignment = history.pairwise.get(canonicalBranch(ancestor, descendant))!;
    const seqLenAncestor = history.seqLen.get(ancestor)!;
    const seqLenDescendant = history.seqLen.get(descendant)!;

    logProb += logPathTransProb(jointHMM, statePath) - logPairAlignGapProb(jointHMM, alignment, seqLenAncestor, seqLenDescendant);
  }

  return logProb;
}

// SampleMidpoint: (RandomNumberGenerator, l:Node, m:Node, n:Node, hln:History, phi_ln:StatePath, llm:BranchLength, TKF92Params) => [phi_lm:StatePath, phi_mn:StatePath, hm:History, p:Real]
/*

\begin{algorithm}
\caption{$\samplemid(l,m,n,\history^{(ln)},\statepath^{(ln)},\ell_{lm},\params)$}
\alglabel{samplemid}
\index{\samplemid}
\algrequire{A history, the location of a branch's midpoint to sample, a state path on that branch, and related parameters}
\algensure{State paths and posterior probability}
\begin{algorithmic}
\State $\ell_{ln} \gets \branch^{(ln)}_{\canonical{ln}}$
\State $\ell_{mn} \gets \ell_{ln} - \ell_{lm}$
\State $M_1 \gets \triadhmm(\insrate,\delrate,\fragext,\submat,\eqm,\ell_{lm},\ell_{mn})$
\State $M_2 \gets \elimstates(M_1,\{\insdel\})$
\State $\statepath_2, p_2 \gets \singleseqtraceback(\strippath(\statepath^{(ln)}),M_2)$
\State $\statepath_1, p_1 \gets \restorestates(M_1,\{\insdel\},\statepath_2)$
\State $\statepath^{(lm)}, \statepath^{(mn)} \gets \splitpath(\statepath_1)$
\State $a_{lm} \gets \statetoalign(\statepath^{(lm)})$
\State $a_{mn} \gets \statetoalign(\statepath^{(mn)})$
\State $\history^{(m)} \gets \splitbranch(l,m,n,\history^{(ln)},\ell_{lm},\ell_{mn},\desclen(\statepath^{(lm)}),a_{lm},a_{mn})$
\State $p \gets p_1 p_2$ \Comment{$\prob{\statepath^{(lm)},\statepath^{(mn)}|\statepath^{(ln)}}$}
\\
\Return $\statepath^{(lm)}$, $\statepath^{(mn)}$, $\history^{(m)}$, $p$
\end{algorithmic}
\end{algorithm}
*/
export function SampleMidpoint(
  rng: RandomNumberGenerator,
  l: Node,
  m: Node,
  n: Node,
  h_ln: History,
  phi_ln: StatePath,
  l_lm: BranchLength,
  params: TKF92Params
): [StatePath, StatePath, History, Real] {
  const l_ln = h_ln.branchLength.get(canonicalBranch(l, n))!;
  const l_mn = l_ln - l_lm;

  const joint = new TKF92JointPairHMM(params, l_lm);
  const cond = new TKF92CondPairHMM(params, l_mn);
  const triadHMM = new TriadHMM (joint, cond);
  const elimHMM = TriadElim(triadHMM);

  const stripped = StripPath(phi_ln);
  const fwd = new TriadForwardMatrix(elimHMM, stripped);
  const { path: reducedTrace, logProb: logReducedProb } = fwd.traceback(rng);
  const { path: restoredTrace, logProb: logRestoredProb } = TriadRestoreNullState (triadHMM, reducedTrace, rng);
  const [phi_lm, phi_mn] = SplitTriadPath(restoredTrace);
  const a_lm = StatePathToPairAlign (joint, phi_lm);
  const a_mn = StatePathToPairAlign (cond, phi_mn);

  const seqLen_lm = DescendantLength (joint, phi_lm);
  const h_m = SplitBranch(l,m,n,h_ln,l_lm,l_mn,seqLen_lm,a_lm,a_mn);

  const logProb = logReducedProb + logRestoredProb; // p_1 * p_2 in the original algorithm

  return [phi_lm, phi_mn, h_m, logProb];
}

// logSampledMidpointProb: (l:Node, m:Node, n:Node, hln:History, phi_ln:StatePath, phi_lm:StatePath, phi_mn:StatePath, TKF92Params) => Real
/*

\begin{algorithm}
\caption{$\samplemidprob(l,m,n,\history,\statepath,\params)$}
\alglabel{samplemidprob}
\index{\samplemidprob}
\algrequire{A state path-labeled history, with two adjacent branches specified}
\algensure{The probability of their state path split}
\begin{algorithmic}
\State $\nodeset,\tree,\branch,\len,\pairwise \gets \history$
\State $\ell_{lm} \gets \branch_{\canonical{lm}}$
\State $\ell_{mn} \gets \branch_{\canonical{mn}}$
\State $\ell_{ln} \gets \ell_{lm} + \ell_{mn}$
\State $M_{lm} \gets \jointpairhmm(\insrate,\delrate,\fragext,\submat,\eqm,\ell_{lm})$
\State $M_{mn} \gets \condpairhmm(\insrate,\delrate,\fragext,\submat,\eqm,\ell_{mn})$
\State $M_{ln} \gets \jointpairhmm(\insrate,\delrate,\fragext,\submat,\eqm,\ell_{ln})$
\State $h_1 \gets \pathprob(\statepath_{lm},M_{lm})$
\State $h_2 \gets \pathprob(\statepath_{mn},M_{mn})$
\State $h_3 \gets \pathprob(\statepath_{lm} \compose \statepath_{ln},M_{ln})$
\State $h \gets h_1 h_2 / h_3$ \Comment{$\prob{\statepath_{lm},\statepath_{mn}|\statepath_{ln}}$}
\\
\Return $h$
\end{algorithmic}
\end{algorithm}
*/
export function logSampledMidpointProb(
  l: Node,
  m: Node,
  n: Node,
  h_ln: History,
  phi_ln: StatePath,
  phi_lm: StatePath,
  phi_mn: StatePath,
  params: TKF92Params
): Real {
  const l_lm = h_ln.branchLength.get(canonicalBranch(l, m))!;
  const l_mn = h_ln.branchLength.get(canonicalBranch(m, n))!;
  const l_ln = l_lm + l_mn;

  const jointHMM_ln = new TKF92JointPairHMM(params, l_ln);
  const jointHMM_lm = new TKF92JointPairHMM(params, l_lm);
  const condHMM_mn = new TKF92CondPairHMM(params, l_mn);

  const logProb_lm = logPathTransProb(jointHMM_lm, phi_lm);
  const logProb_mn = logPathTransProb(condHMM_mn, phi_mn);
  const logProb_ln = logPathTransProb(jointHMM_ln, phi_ln);

  const combinedPath = ComposeSmideStatePaths (phi_lm, phi_mn); // phi_lm.concat(phi_mn);
  const logProb_combined = logPathTransProb(jointHMM_ln, combinedPath);

  return logProb_lm + logProb_mn - logProb_combined;
}

// logSampledMidpairProb: (l:Node, m:Node, n:Node, h:History, TKF92Params) => Real
/*
\begin{algorithm}
\caption{$\samplemidpairprob(l,m,n,\history,\params)$}
\alglabel{samplemidpairprob}
\index{\samplemidpairprob}
\algrequire{A history, with two adjacent branches specified}
\algensure{The probability of their pairwise alignment split}
\begin{algorithmic}
\State $\nodeset,\tree,\branch,\len,\pairwise \gets \history$
\State $\ell_{lm} \gets \branch_{\canonical{lm}}$
\State $\ell_{mn} \gets \branch_{\canonical{mn}}$
\State $\ell_{ln} \gets \ell_{lm} + \ell_{mn}$
\State $M_{lm} \gets \jointpairhmm(\insrate,\delrate,\fragext,\submat,\eqm,\ell_{lm})$
\State $M_{mn} \gets \condpairhmm(\insrate,\delrate,\fragext,\submat,\eqm,\ell_{mn})$
\State $M_{ln} \gets \jointpairhmm(\insrate,\delrate,\fragext,\submat,\eqm,\ell_{ln})$
\State $h_1 \gets \pairprob(\pairwise_{lm},\len_l,\len_m,M_{lm})$
\State $h_2 \gets \pathprob(\pairwise_{mn},\len_m,\len_n,M_{mn})$
\State $h_3 \gets \pathprob(\pairwise_{lm} \compose \pairwise_{ln},M_{ln})$
\State $h \gets h_1 h_2 / h_3$ \Comment{$\prob{\pairwise_{lm},\pairwise_{mn}|\pairwise_{ln}}$}
\\
\Return $h$
\end{algorithmic}
\end{algorithm}
*/
export function logSampledMidpairProb(
  l: Node,
  m: Node,
  n: Node,
  history: History,
  params: TKF92Params
): Real {
  const l_lm = history.branchLength.get(canonicalBranch(l, m))!;
  const l_mn = history.branchLength.get(canonicalBranch(m, n))!;
  const l_ln = l_lm + l_mn;

  const jointHMM_lm = new TKF92JointPairHMM(params, l_lm);
  const condHMM_mn = new TKF92CondPairHMM(params, l_mn);
  const jointHMM_ln = new TKF92JointPairHMM(params, l_ln);

  const pairwise_lm = history.pairwise.get(canonicalBranch(l, m))!;
  const pairwise_mn = history.pairwise.get(canonicalBranch(m, n))!;
  const pairwise_ln = history.pairwise.get(canonicalBranch(l, n))!;

  const seqLen_l = history.seqLen.get(l)!;
  const seqLen_m = history.seqLen.get(m)!;
  const seqLen_n = history.seqLen.get(n)!;

  const logProb_lm = logPairAlignGapProb(jointHMM_lm, pairwise_lm, seqLen_l, seqLen_m);
  const logProb_mn = logPairAlignGapProb(condHMM_mn, pairwise_mn, seqLen_m, seqLen_n);
  const logProb_ln = logPairAlignGapProb(jointHMM_ln, pairwise_ln, seqLen_l, seqLen_n);

  return logProb_lm + logProb_mn - logProb_ln;
}

// AlignNodes: (m:Node, x:Node, hm:History, hx:History, lmx:BranchLength, amx:PairwiseAlignment, guidepair:PairwiseAlignment, K:Integer, envcoords:[SeqPos, SeqPos], TKF92Params) => [StatePath, History, Real]
/*

\begin{algorithm}
\caption{$\alignnodes(m,x,\history^{(m)},\history^{(x)},\ell,\guidepair,K,\envcoords,\params)$}
\index{\alignnodes}
\alglabel{alignnodes}
\algrequire{Two history subtrees to be aligned, plus a pairwise guide alignment and related parameters}
\algensure{New history, state path, and posterior probability of new history}
\begin{algorithmic}
\State $\seqm \gets \rootpswm(\history^{(m)},m,\submat)$
\State $\seqx \gets \rootpswm(\history^{(x)},x,\submat)$
\State $V \gets \makeenvelope(\len^{(m)}_m,\len^{(x)}_x,\guidepair,K,\envcoords)$
\State $M \gets \jointpairhmm(\insrate,\delrate,\fragext,\submat,\eqm,\ell)$
\State $F \gets \fwdmatrix(\seqm,\seqx,V,M)$
\State $\statepath, h \gets \fwdtrace(M,F)$
  \Comment{$h = \prob{\statepath|\ancseq_m,\ancseq_x}$}
\State $a \gets \statetoalign(\statepath)$
\State $\history^{(mx)} \gets \addbranch(m, x, \history^{(m)}, \history^{(x)}, \ell, a)$
\\
\Return $\statepath$, $\history^{(mx)}$, $h$
\end{algorithmic}
\end{algorithm}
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
): [StatePath, History, Real] {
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

// logAlignNodesProb: (m:Node, x:Node, hm:History, hx:History, phi_mx:StatePath, guidepair:PairwiseAlignment, K:Integer, envcoords:[SeqPos, SeqPos], TKF92Params) => Real
/*

\begin{algorithm}
\caption{$\alignnodesprob(m,x,\history,\statepath^{(mx)},\guidepair,K,\envcoords,\params)$}
\alglabel{alignnodesprob}
\index{\alignnodesprob}
\algrequire{A history, a designated branch, a state path, a pairwise guide alignment and related parameters}
\algensure{Probability of proposing the state path on the designated branch}
\begin{algorithmic}
\State $\history^{(m)}, \history^{(x)}, \ell, a \gets \deletebranch(m,x,\history)$
\State $\nodeset^{(m)},\tree^{(m)},\branch^{(m)},\len^{(m)},\pairwise^{(m)} \gets \history^{(m)}$
\State $\nodeset^{(x)},\tree^{(x)},\branch^{(x)},\len^{(x)},\pairwise^{(x)} \gets \history^{(x)}$
\State $\seqm \gets \rootpswm(\history^{(m)},m,\submat)$
\State $\seqx \gets \rootpswm(\history^{(x)},x,\submat)$
\State $V \gets \makeenvelope(\len^{(m)}_m,\len^{(x)}_x,\guidepair,K,\envcoords)$
\State $M \gets \jointpairhmm(\insrate,\delrate,\fragext,\submat,\eqm,\ell)$
\State $F \gets \fwdmatrix(\seqm,\seqx,V,M)$
\State $h_1 \gets \pathprob(\statepath^{(mx)},\seqm,\seqx,M)$
\State $h_2 \gets \fwdprob(F)$
\State $h \gets h_1 / h_2$ \Comment{$\prob{\statepath^{(mx)}|\ancseq_m,\ancseq_x}$}
\\
\Return $h$
\end{algorithmic}
\end{algorithm}
*/
export function logAlignNodesProb(
  m: Node,
  x: Node,
  history: History,
  phi_mx: StatePath,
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

// SplitAndAlign: (l:Node, m:Node, n:Node, hln:History, phi_ln:StatePath, llm:BranchLength, lmn:BranchLength, lm:BranchLength, amn:PairwiseAlignment, amx:PairwiseAlignment, guidepair:PairwiseAlignment, K:Integer, envcoords:[SeqPos, SeqPos], TKF92Params) => [phi_lm:StatePath, phi_mn:StatePath, hm:History, p:Real]
/*

\begin{algorithm}
\caption{$\splitalign(l,m,n,x,\history^{(ln)},\history^{(x)},\statepath^{(ln)},\ell_{lm},\ell_{mx},\guidemsa,K,\envcoords,\params)$}
\alglabel{splitalign}
\index{\splitalign}
\algrequire{Two histories to be attached, plus a guide MSA and related parameters}
\algensure{Joined history, state paths, and Hastings ratio-like term}
\begin{algorithmic}
\State $\statepath^{(lm)}, \statepath^{(mn)}, \history^{(m)}, h_1 \gets \samplemid(l,m,n,\history^{(ln)},\statepath^{(ln)},\ell_{lm},\params)$
\State $\guidepair, \envcoords^{(mx)} \gets \makepairguide(l,m,n,x,\history^{(m)},\guidemsa,\envcoords)$
\State $\statepath^{(mx)}, \history^{(mx)}, h_2 \gets \alignnodes(m,x,\history^{(m)},\history^{(x)},\ell_{mx},\guidepair,K,\envcoords^{(mx)},\params)$
\State $h \gets h_1 h_2$ \Comment{$\prob{\statepath^{(lm)},\statepath^{(mn)},\statepath^{(mx)}|\ancseq_l,\ancseq_n,\ancseq_x,\statepath^{(ln)}}$}
\\
\Return $\statepath^{(lm)}$, $\statepath^{(mn)}$, $\statepath^{(mx)}$, $\history^{(mx)}$, $h$
\end{algorithmic}
\end{algorithm}

*/
export function SplitAndAlign(
  rng: RandomNumberGenerator,
  l: Node,
  m: Node,
  n: Node,
  x: Node,
  h_ln: History,
  h_x: History,
  phi_ln: StatePath,
  l_lm: BranchLength,
  l_mx: BranchLength,
  guideMSA: MSA,
  K: Integer,
  envcoords: EnvelopeCoordinates,
  params: TKF92Params
): [StatePath, StatePath, StatePath, History, Real] {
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

// logSplitAndAlignProb: (l:Node, m:Node, n:Node, hln:History, phi_ln:StatePath, phi_lm:StatePath, phi_mn:StatePath, amn:PairwiseAlignment, amx:PairwiseAlignment, guidepair:PairwiseAlignment, K:Integer, envcoords:[SeqPos, SeqPos], TKF92Params) => Real
/*

\begin{algorithm}
\caption{$\splitalignprob(l,m,n,x,\history,\statepath,\guidemsa,K,\envcoords,\params)$}
\alglabel{splitalignprob}
\index{\splitalignprob}
\algrequire{A history, and the specification of a split-and-align move which might have been used to resample part of it}
\algensure{The probability of the split-and-align move}
\begin{algorithmic}
\State $\nodeset,\tree,\branch,\len,\pairwise \gets \history$
\State $\guidepair, \envcoords^{(mx)} \gets \makepairguide(l,m,n,x,\history,\guidemsa,\envcoords)$
\State $h_1 \gets \samplemidprob(l,m,n,\history,\statepath,\params)$
\State $h_2 \gets \alignnodesprob(m,x,\history,\statepath_{mx},\guidepair,K,\envcoords^{(mx)},\params)$
\State $h \gets h_1 h_2$ \Comment{$\prob{\statepath_{lm},\statepath_{mn},\statepath_{mx}|\ancseq_l,\ancseq_n,\ancseq_x,\statepath_{ln}}$}
\\
\Return $h$
\end{algorithmic}
\end{algorithm}
*/
export function logSplitAndAlignProb(
  l: Node,
  m: Node,
  n: Node,
  x: Node,
  history: History,
  phi_ln: StatePath,
  phi_lm: StatePath,
  phi_mn: StatePath,
  phi_mx: StatePath,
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

export type TargetLogLikelihood = (history: History) => Real;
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
    const msa = BuildMSAFromHistory(history);
    const nodes = Array.from(GetTreeNodes(history.tree));
    const rootNode = nodes[nodes.length - 1]; // Assuming the last node is the root
    const prefels = precomputeFelsensteinParams(params.sub, history.branchLength, history.tree, rootNode);
    for (const col of msa)
      logLikelihood += ColumnLogProb(ColumnResidues(col,history.seqs), col, history.tree, prefels, rootNode); 
    return logLikelihood;
  };
}

// AlignSubtree: (RandomNumberGenerator, Set<Node>, Node, Node[], History, Integer, TKF92Params) => [History, Real]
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
  // \If{$\proposal_\envcoords$ was supplied} \Comment{Sample local envelope coords; fall back to global}
  // $\envcoords \gets \envcoords' \sim \proposal_\envcoords(\envcoords'|\guidemsa,\nodeset')$
  // \EndIf
  // $\splits \gets []$

  // \While{$|\leafset'| > 1$}
  // $x \gets \pop(\leafset')$
  // $m \gets \parent(x,\tree)$
  // $l \gets \parent(m,\tree)$
  // $\{n\} \gets \children(m,\tree) \setminus \{x\}$
  // $\history^{(m)}, \history^{(x)}, \ell_{mx}, a \gets \deletebranch(m,x,\history)$
  // $\history^{(ln)}, \ell_{lm}, \history^{(m)} \gets \mergebranches(l,m,n,\history^{(m)})$
  // $\psi_{ln} \gets \psi_{lm} \compose \psi_{mn}$
  // $\splits \gets \splits + [(l,m,n,x,\history,\history^{(x)},\ell_{lm},\ell_{mx})]$
  // $\history \gets \history^{(ln)}$
  // \EndWhile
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
      sampledPaths.get(canonicalBranch(l, m))!,
      sampledPaths.get(canonicalBranch(m, n))!
    );

    splits.push([l, m, n, x, history, history_x, l_lm, l_mx]);
    history = history_ln;
  }

  // $x \gets \pop(\leafset')$
  // $\history^{(m)}, \history^{(x)}, \ell, a \gets \deletebranch(m,x,\history)$
  // $\statepath \gets \emptyset$
  // $\statepath_{mx}, \history', h_1 \gets \alignnodes(m,x,\history^{(m)},\history^{(x)}, \ell, a, K, \envcoords, \params)$
  // $h_2 \gets \alignnodesprob(m,x,\history,\psi_{mx},\statetoalign(\statepath),K,\envcoords,\params)$
  // $h \gets h_2 / h_1$
  const x = orderedLeavesOfRealignedSubtree.pop()!;
  const m = Parent(x, history.tree, rootNode);
  if (!m) throw new Error("Parent node m not found");
  const l = Parent(m, history.tree, rootNode);
  if (!l) throw new Error("Parent node l not found");

  const [history_m, history_x, l_mx, a_mx] = DeleteBranch(m, x, history);

  // Initialize an empty state path
  const phi = new Map<BranchKey, StatePath>();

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
  phi.set(canonicalBranch(m, x), phi_mx);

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

  // \For{$(l,m,n,x,\history^0,\history^{(x)},\ell_{lm},\ell_{mx})$ in $\splits$}
  // $\statepath_{lm}, \statepath_{mn}, \statepath_{mx}, \history'', h_1 \gets \splitalign(l,m,n,x,\history',\history^{(x)},\statepath_{ln},\ell_{lm},\ell_{mx},\guidemsa,K,\envcoords,\params)$
  // $h_2 \gets \splitalignprob(l,m,n,x,\history^0,\psi,\buildmsa(\history''),K,\envcoords,\params)$
  // $h \gets h \times h_2 / h_1$
  // $\history' \gets \history''$
  // \EndFor
  for (const [l, m, n, x, history_0, history_x, l_lm, l_mx] of splits) {
    const phi_ln =  phi.get(canonicalBranch(l, n))!;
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
    const logEnvCoordsProposal = logEnvCoordsProposalProb(BuildMSAFromHistory(history_prime), nodesToRealign, envcoords);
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


/*
/*
\begin{algorithm}
\caption{$\prunegraftalign(i,j,x,l,n,\history,\ell_{lm},\ell_{mx},K,\params)$}
\alglabel{prunegraftalign}
\index{\prunegraftalign}
\algrequire{A binary-tree history, prune and regraft locations, and realignment parameters}
\algensure{The modified history, and a Hastings ratio}
\begin{algorithmic}
\State $\nodeset,\tree,\branch,\len,\pairwise \gets \history$
\State $\guidemsa \gets \buildmsa(\history)$
\State $\{k\} \gets \childrenvia{i}(j,\tree) \setminus \{x\}$  \Comment{Sibling of $x$}
\State $\tree' \gets \{(i,j), (j,k), (j,x)\}$
\State $\psi, p_2 \gets \samplepaths(\tree',i,\history,\params)$  \Comment{$p_2 \gets \prob{\psi|\history}$}
\State $\history^{(j)}, \history^{(x)}, \ell_{jx}, a \gets \deletebranch(j,x,\history)$
\State $\history^{(ik)}, \ell_{ij}, \history^{(j)} \gets \mergebranches(i,j,k,\history^{(j)})$
\State $m \gets j$ \Comment{Re-use index of deleted node}
\State $M_{ln} \gets \jointpairhmm(\insrate,\delrate,\fragext,\submat,\eqm,\branch_{ln})$
\State $\statepath^{(ln)}, p^{(ln)} \gets \aligntrace(M_{ln},\len_l,\len_n,\pairwise_{ln})$
\State $\envcoords \gets \epsilon$  \Comment{Can't use local envelopes for SPRA moves; must do full alignment}
\State $\statepath^{(lm)}, \statepath^{(mn)}, \statepath^{(mx)}, \history', h_1 \gets \splitalign(l,m,n,x,\history^{(ik)},\history^{(x)},\statepath^{(ln)},\ell_{lm},\ell_{mx},\guidemsa,K,\envcoords,\params)$
\State $\msa' \gets \buildmsa(\history')$
\State $h_2 \gets \splitalignprob(i,j,k,x,\history,\psi,\msa',K,\envcoords,\params)$
\State $\tree'' \gets \{(l,m), (m,n), (n,x)\}$
\State $p_1 \gets \samplepathsprob(\tree'',l,\history',\statepath,\params)$ \Comment{$\prob{\statepath|\history'}$}
\State $p_1 \gets p_1 \times \targetdist(\history')$  \Comment{$\prob{\history',\statepath}$}
\State $p_2 \gets p_2 \times \targetdist(\history)$  \Comment{$\prob{\history,\psi}$}
\State $h \gets (h_2 / h_1) \times (p_1 / p_2)$ \Comment{$\proposal(\history,\psi|\history') \prob{\history',\statepath} / (\proposal(\history',\statepath|\history)\prob{\history,\psi})$}
\\
\Return $\history', h$
\end{algorithmic}
\end{algorithm}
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
    canonicalBranch(i, j),
    canonicalBranch(j, k),
    canonicalBranch(j, x),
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
  const jointHMM_ln = new TKF92JointPairHMM(params, branchLength.get(canonicalBranch(l, n))!);
  const alignment_ln = pairwise.get(canonicalBranch(l, n))!;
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
  const msa_prime = BuildMSAFromHistory(h_prime);

  // Compute the probability of the split-and-align move
  const logProbSplitPrime = logSplitAndAlignProb(
    i,
    j,
    k,
    x,
    history,
    sampledPaths.get(canonicalBranch(l, n))!,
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
    canonicalBranch(l, m),
    canonicalBranch(m, n),
    canonicalBranch(m, x),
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



// PruneGraft
/*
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
  ...
}
  */
/*
\subsubsection{Subtree prune and regraft without alignment (SPR)}
\seclabel{prunegraft}
\index{\prunegraft}

Under certain conditions, it is possible to perform a prune-and-regraft move
without doing any realignment.
Specifically, this can take place when every residue of $\ancseq_j$ that is aligned to
a residue of $\ancseq_x$ is also aligned to a residue of $\ancseq_m$.
This requires at a minimum that every such residue of $\ancseq_j$ is aligned to
a residue of $\ancseq_l$ (where $l$ is the closest node to $m$ on the path between $j$ and $m$).
If every such residue is also aligned to a residue of $\ancseq_n$
(where $n$ is the other neighbor of node $m$), then the move
is guaranteed to be possible (since the sequence at the midpoint between $l$ and $n$ must
have an aligned residue at every position where its adjacent sequences are aligned).
If, on the other hand, some of the $\ancseq_x-\ancseq_j-\ancseq_l$ aligned residues
are {\em not} aligned to $\ancseq_n$, then we cannot know whether
the move is possible until after we sample the alignment from $l$ to the midpoint $m$.
(We have to sample this midpoint anyway, so we don't even bother checking whether
$\ancseq_n$'s alignment implies that this test will succeed, because we don't
save any time by doing so.)

The pseudocode for this is shown in \algoref{prunegraft}.

\begin{algorithm}
\caption{$\prunegraft(i,j,x,l,n,\history,\ell_{lm},\ell_{mx},\params)$}
\alglabel{prunegraft}
\index{\prunegraft}
\algrequire{A binary-tree history with prune and regraft locations, and parameters}
\algensure{The modified history, and a Hastings ratio}
\begin{algorithmic}
\State $\history' \gets \history$  \Comment{By default, reject the move, leaving history unchanged}
\State $h \gets 0$  \Comment{Also signify rejection by Hastings ratio of zero}
\State $\nodeset,\tree,\branch,\len,\pairwise \gets \history$
\State $\{k\} \gets \childrenvia{i}(j,\tree) \setminus \{x\}$  \Comment{Sibling of $x$}
\State $m \gets j$ \Comment{Re-use index of deleted node for new midpoint}
\State $\msa \gets \buildmsa(\history)$
\State $a_{jl} \gets \getpair_{jl}(\msa)$
\State $\history^{(j)}, \history^{(x)}, \ell_{jx}, a_{jx} \gets \deletebranch(j,x,\history)$
\State \If{$|a_{jl}| = |a_{jx}|$}
\State $\history^{(ik)} \gets \mergebranches(i,j,k,\history^{(j)})$
\State $\statepath, q_1 \gets \samplepaths(\{(l,n)\},l,\history^{(ik)},\params)$
\State $\statepath^{(lm)}, \statepath^{(mn)}, \history^{(m)}, q_2 \gets \samplemid(l,m,n,\history^{(ik)},\statepath_{ln},\ell_{lm},\params)$
\State $a_{lm} \gets \statetoalign(\statepath^{(lm)})$
\State $a_{mj} \gets \left( a_{jl} \compose a_{lm} \right)^T$
\State \If{$|a_{mj}| = |a_{jx}|$}
\State $a_{mx} \gets a_{mj} \compose a_{jx}$
\State $\history' \gets \addbranch(m,x,\history^{(m)},\history^{(x)},\ell_{mx},a_{mx})$
\State $h_1 \gets \samplemidpairprob(l,m,n,\history',\params)$ \Comment{$\proposal(\history'|\history)$}
\State $h_2 \gets \samplemidpairprob(i,j,k,\history,\params)$ \Comment{$\proposal(\history|\history')$}
\State $p_1 \gets \targetdist(\history')$  \Comment{$\prob{\history'}$}
\State $p_2 \gets \targetdist(\history)$  \Comment{$\prob{\history}$}
\State $h \gets (h_2 / h_1) \times (p_1 / p_2)$ \Comment{$\proposal(\history|\history') \prob{\history'} / (\proposal(\history'|\history)\prob{\history})$}
\EndIf
\EndIf
\\
\Return $\history', h$
\end{algorithmic}
\end{algorithm}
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
      new Set<BranchKey>([canonicalBranch(l, n)]),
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
      sampledPaths.get(canonicalBranch(l, n))!,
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