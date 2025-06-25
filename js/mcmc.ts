import { Integer, Real, logSumExp, RandomNumberGenerator, fisherYatesShuffle } from "./mathutil";
import { SeqLen, Alphabet, NodeSeqMap, NodeSymMap, SeqLenMap, SeqPos } from "./sequence";
import { PairwiseAlignment, PairwiseAlignmentMap } from "./pairalign";
import { Node, Tree, BranchKey, parseBranch, Descendants, BranchLength, BranchLengthMap, GetTreeNodes, canonicalBranch  } from "./tree";
import { PairHMM, StateIndex, StatePath, AlignTraceback, logPathTransProb, logPairAlignGapProb, StripPath, StatePathToPairAlign, DescendantLength } from "./hmm";
import { MSA, History, GetPair, AlignedPos, BuildMSAFromHistory as BuildMSA, MSAColumn } from "./msa";
import { FullEnvelope, AlignmentEnvelope, LocalAlignmentEnvelope, AlignmentBandedEnvelope } from "./envelope";
import { AddBranch, DeleteBranch, SplitBranch, MergeBranches, MakeEnvelope, MakePairGuide, MakeSubtree } from "./history";
import { TKF92Params, TKF92JointPairHMM, TKF92CondPairHMM, TriadHMM, TriadElim, TriadForwardMatrix, TriadRestoreNullState, SplitTriadPath } from "./tkf";
import { SmideForwardMatrix } from "./smide";

// To be implemented:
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

// AlignSubtree: (RandomNumberGenerator, Set<Node>, Tree, Real, History, TKF92Params) => [StatePath, History, Real]
/*

\begin{algorithm}
\caption{$\alignsubtree(\nodeset',\tree',\rootnode,\leafset',\history,K,\params)$}
\alglabel{alignsubtree}
\index{\alignsubtree}
\algrequire{A binary-tree history $\history=(\nodeset,\tree,\ldots)$, a subtree $(\nodeset',\tree')$ rooted at $\rootnode$, an ordered list $\leafset'$ of the leaves of $\tree'$ (which aren't necessarily leaves of $\tree$) excluding $\rootnode$, and realignment parameters. For local envelopes, provide a proposal distribution $\proposal_\envcoords(\envcoords|\msa,\nodeset')$ for subsequence coordinates $\envcoords \in \{\epsilon\} \cup \{[a_1,a_2]: \exists r_1,r_2 \supseteq \nodeset': (r_1,a_1), (r_2,a_2) \in \msa, (r_1,a_1)<(r_2,a_2)$\}, along with a way to sample from this distribution}
\algensure{The realigned history, and a Hastings ratio}
\begin{algorithmic}
\State $\nodeset,\tree,\branch,\len,\pairwise \gets \history$
\State $\psi, p_2 \gets \samplepaths(\tree',\rootnode,\history,\params)$  \Comment{$p_2 \gets \prob{\psi|\history}$}
\State $\guidemsa \gets \buildmsa(\history)$
\State $\envcoords \gets \epsilon$  \Comment{Default to using global envelopes: $\epsilon\equiv[]$ is the empty list}
\State \If{$\proposal_\envcoords$ was supplied}
\Comment{Sample local envelope coords; fall back to global}
\State $\envcoords \gets \envcoords' \sim \proposal_\envcoords(\envcoords'|\guidemsa,\nodeset')$
\EndIf
\State $\splits \gets []$
\While{$|\leafset'| > 1$}
\State $x \gets \pop(\leafset')$
\State $m \gets \parent(x,\tree)$
\State $l \gets \parent(m,\tree)$
\State $\{n\} \gets \children(m,\tree) \setminus \{x\}$
\State $\history^{(m)}, \history^{(x)}, \ell_{mx}, a \gets \deletebranch(m,x,\history)$
\State $\history^{(ln)}, \ell_{lm}, \history^{(m)} \gets \mergebranches(l,m,n,\history^{(m)})$
\State $\psi_{ln} \gets \psi_{lm} \compose \psi_{mn}$
\State $\splits \gets \splits + [(l,m,n,x,\history,\history^{(x)},\ell_{lm},\ell_{mx})]$
\State $\history \gets \history^{(ln)}$
\EndWhile
\State $x \gets \pop(\leafset')$
\State $\history^{(m)}, \history^{(x)}, \ell, a \gets \deletebranch(m,x,\history)$
\State $\statepath \gets \emptyset$
\State $\statepath_{mx}, \history', h_1 \gets \alignnodes(m,x,\history^{(m)},\history^{(x)}, \ell, a, K, \envcoords, \params)$
\State $h_2 \gets \alignnodesprob(m,x,\history,\psi_{mx},\statetoalign(\statepath),K,\envcoords,\params)$
\State $h \gets h_2 / h_1$
\State \For{$(l,m,n,x,\history^0,\history^{(x)},\ell_{lm},\ell_{mx})$ in $\splits$}
\State $\statepath_{lm}, \statepath_{mn}, \statepath_{mx}, \history'', h_1 \gets \splitalign(l,m,n,x,\history',\history^{(x)},\statepath_{ln},\ell_{lm},\ell_{mx},\guidemsa,K,\envcoords,\params)$
\State $h_2 \gets \splitalignprob(l,m,n,x,\history^0,\psi,\buildmsa(\history''),K,\envcoords,\params)$
\State $h \gets h \times h_2 / h_1$
\State $\history' \gets \history''$
\EndFor
\State \If{$\proposal_\envcoords$ was supplied}
\State $h \gets h \times \proposal_\envcoords(\envcoords|\buildmsa(\history'),\nodeset')\ /\  \proposal_\envcoords(\envcoords|\guidemsa,\nodeset')$
\EndIf
\State $p_1 \gets \samplepathsprob(\tree',\rootnode,\history',\statepath,\params)$ \Comment{$\prob{\statepath|\history'}$}
\State $p_1 \gets p_1 \times \targetdist(\history')$  \Comment{$\prob{\history',\statepath}$}
\State $p_2 \gets p_2 \times \targetdist(\history)$  \Comment{$\prob{\history,\psi}$}
\State $h \gets h \times p_1\ /\ p_2$ \Comment{$\proposal(\history,\psi|\history') \prob{\history',\statepath} / (\proposal(\history',\statepath|\history)\prob{\history,\psi)})$}
\\
\Return $\history', h$
\end{algorithmic}
\end{algorithm}
*/


// PruneGraftAlign: (RandomNumberGenerator, Set<Node>, Tree, Real, History, TKF92Params) => [StatePath, History, Real]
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

// PruneGraft: (RandomNumberGenerator, Set<Node>, Tree, Real, History, TKF92Params) => [StatePath, History, Real]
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