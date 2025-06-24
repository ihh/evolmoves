// To be implemented:
// SampleSubtree: (RandomNumberGenerator, Set<Node>, Tree, Real) => [Set<Node>, Tree, Node, Set<Node>]
// SamplePaths: (RandomNumberGenerator, Tree, Node, History, Parameters) => [StatePath, Real]
// logSampledPathsProb: (Tree, Node, History, StatePath, Parameters) => Real
// SampleMidpoint: (RandomNumberGenerator, l:Node, m:Node, n:Node, hln:History, phi_ln:StatePath, llm:BranchLength, Parameters) => [phi_lm:StatePath, phi_mn:StatePath, hm:History, p:Real]
// logSampledMidpointProb: (l:Node, m:Node, n:Node, hln:History, phi_ln:StatePath, phi_lm:StatePath, phi_mn:StatePath, Parameters) => Real
// AlignNodes: (m:Node, x:Node, hm:History, hx:History, lmx:BranchLength, amx:PairwiseAlignment, guidepair:PairwiseAlignment, K:Integer, envcoords:[SeqPos, SeqPos], Parameters) => [StatePath, History, Real]
// logAlignNodesProb: (m:Node, x:Node, hm:History, hx:History, phi_mx:StatePath, guidepair:PairwiseAlignment, K:Integer, envcoords:[SeqPos, SeqPos], Parameters) => Real
// SplitAndAlign: (l:Node, m:Node, n:Node, hln:History, phi_ln:StatePath, llm:BranchLength, lmn:BranchLength, lm:BranchLength, amn:PairwiseAlignment, amx:PairwiseAlignment, guidepair:PairwiseAlignment, K:Integer, envcoords:[SeqPos, SeqPos], Parameters) => [phi_lm:StatePath, phi_mn:StatePath, hm:History, p:Real]
// logSplitAndAlignProb: (l:Node, m:Node, n:Node, hln:History, phi_ln:StatePath, phi_lm:StatePath, phi_mn:StatePath, amn:PairwiseAlignment, amx:PairwiseAlignment, guidepair:PairwiseAlignment, K:Integer, envcoords:[SeqPos, SeqPos], Parameters) => Real
// AlignSubtree: (RandomNumberGenerator, Set<Node>, Tree, Real, History, Parameters) => [StatePath, History, Real]
// PruneGraftAlign: (RandomNumberGenerator, Set<Node>, Tree, Real, History, Parameters) => [StatePath, History, Real]
// PruneGraft: (RandomNumberGenerator, Set<Node>, Tree, Real, History, Parameters) => [StatePath, History, Real]

// Use the following pseudocode to implement the algorithms
// (return log-probabilities rather than probabilities for return values as appropriate)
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


\subsubsection{Proposals and probabilities}
\index{\samplepaths}
\index{\samplepathsprob}
\index{\samplemid}
\index{\samplemidprob}
\index{\samplemidpairprob}
\index{\samplepaths}
\index{\alignnodes}
\index{\alignnodesprob}
\index{\splitalign}
\index{\splitalignprob}

The following algorithms come in pairs; one to propose (part of) a move,
the other to calculate the probability of the proposed move.

\begin{itemize}
    \item \algoref{samplepaths}, \algoref{samplepathsprob}: given pairwise alignments along a set of branches, sample the corresponding state paths
    \item \algoref{samplemid}, \algoref{samplemidprob}: given a state path along a branch, sample a midpoint
\end{itemize}

Relatedly, \algoref{samplemidpairprob} gives the probability that sampling state paths conditional on pairwise alignments (\algoref{samplepaths}) then sampling the split of those paths (\algoref{samplemid}) will yield a particular pair of pairwise alignments.

Some of the MCMC moves themselves fall into this paired proposal/probability category too:

\begin{itemize}
    \item \algoref{alignnodes}, \algoref{alignnodesprob}: align two nodes on opposite ends of a branch
    \item \algoref{splitalign}, \algoref{splitalignprob}: add a midpoint on a branch, and join a new subtree by aligning its root to the midpoint
\end{itemize}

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


\subsection{MCMC components}

\subsubsection{Align node to node}
\seclabel{alignnodes}
\index{\alignnodes}
\index{\alignnodesprob}

We are given the following:
\begin{itemize}
    \item two histories, consisting of trees rooted (respectively) at node $m$ and node $x$,
    each labeled with branch lengths, sequence lengths at each node, and pairwise alignments on each branch:
    $\history^{(m)} = (\nodeset^{(m)},\tree^{(m)},\branch^{(m)},\len^{(m)},\pairwise^{(m)})$
    and
    $\history^{(x)} = (\nodeset^{(x)},\tree^{(x)},\branch^{(x)},\len^{(x)},\pairwise^{(x)})$
    \item the length $\ell$ of the new branch $\canonical{mx}$;
    \item $\guidepair \in \allpairwise\left(\len^{(m)}_m,\len^{(x)}_x\right)$, a pairwise guide alignment for constructing an alignment envelope;
    \item $K$, the band width for the alignment envelope;
    \item $\envcoords = [c_1,c_2]$ where $c_1,c_2 \in \naturals \times \naturals$ are the start and end coordinates for the local alignment envelope (if an empty list is passed in here, then \makeenvelope\ will use a global rather than a local envelope);
    \item the model parameters $\params$.
\end{itemize}
Our goal is to attach nodes $m$ and $x$, creating a new branch $(m,x)$
with an associated pairwise alignment $a$ and state path $\statepath$.
The newly joined tree will (for our purposes) be rooted at $m$.

We return the new labeled tree and state path, and a Hastings ratio.

The pseudocode is shown in \algoref{alignnodes}.
A separate subroutine for calculating the proposal likelihood is given in \algoref{alignnodesprob}.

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



\subsubsection{Align node to midpoint of branch}
\seclabel{splitalign}
\index{\splitalign}
\index{\splitalignprob}

We are given the following:
\begin{itemize}
    \item two histories, rooted (respectively) at node $l$ and node $x$,
    each labeled with branch lengths, sequence lengths at each node, and pairwise alignments on each branch:
    $\history^{(ln)} = (\nodeset^{(ln)},\tree^{(ln)},\branch^{(ln)},\len^{(ln)},\pairwise^{(ln)})$
    and
    $\history^{(x)} = (\nodeset^{(x)},\tree^{(x)},\branch^{(x)},\len^{(x)},\pairwise^{(x)})$
    \item a designated node $n \in \nodeset^{(ln)}$ that is a direct child of $l$;
    \item a state path $\statepath^{(ln)} \in \smide^+$ associated with branch $(l,n)$, which is required to be a sample from $\prob{\statepath^{(ln)}|\pairwise^{(ln)}}$ (we could sample this directly, using \algoref{PairwiseTraceback} from \secref{PairwiseTraceback}, but in all situations where this subroutine is called, we will already have such a state path, so we may as well re-use it);
    \item a node $m \notin \nodeset^{(ln)} \cup \nodeset^{(x)}$ to be inserted between $l$ and $n$;
    \item the new branch lengths $\ell_{lm}$ (which must be $\leq \branch^{(ln)}_{\canonical{ln}}$) and $\ell_{mx}$;
    \item $\guidemsa$, a guide MSA for constructing an alignment envelope;
    \item $\envcoords = [a_1,a_2]$ where $a_1,a_2$ are node-to-coordinate maps of the form $a:\nodeset \to \naturals$. These are the optional coordinates for the local alignment envelope; if an empty list is passed in place of $\envcoords$, then a global alignment envelope will be used instead of a local one;
    \item the model parameters $\params$.
\end{itemize}
Our goal is to split branch $\canonical{ln}$ by inserting a midpoint node $m$
(thus replacing $\canonical{ln}$ with $\canonical{lm} + \canonical{mn}$),
split $\statepath^{(ln)}$ into $\statepath^{(lm)} \cdot \statepath^{(mn)}$
(thereby inferring a sequence length $\len_m$ and probability profile for node $m$),
and then attach the new node $m$ to node $x$, creating a new branch $(m,x)$
with an associated state path $\statepath$ and pairwise alignment $a$
(this latter step uses the node-to-node-alignment of \secref{alignnodes}).
The newly joined tree will (for our purposes) be rooted at $l$.

In constructing the banded alignment envelope for the pairwise alignment,
we face the complication that node $m$ may not exist
in the guide MSA, or may have a different length than it currently does. To deal with this, we pick
the closest node to $x$ in $\{l,n\}$,
use this node to deduce an implicit alignment between $x$ and $n$, and hence construct an alignment envelope.

We return the new pairwise alignments, the new state paths, and a Hastings ratio-like term.

The pseudocode is shown in \algoref{splitalign}.
A separate subroutine for calculating the proposal likelihood is given in \algoref{splitalignprob}.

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

\subsection{MCMC moves}

\subsubsection{Realign subtree}
\seclabel{alignsubtree}
\index{\alignsubtree}
\index{\samplesubtree}

A subtree-aligning move joins a collection of subtrees
via a branch-aligning move followed (optionally) by a series of branch-splitting moves.
The list of subtrees to be joined is constructed by working backwards from the target tree,
successively deleting and merging branches.
Although in principle the target tree could be any tree,
in the MCMC kernels we're using it will just be the same tree that we started with;
so the move as a whole doesn't actually rearrange the tree topology,
just the alignment.

The pseudocode to realign the subtree is in \algoref{alignsubtree},
and an algorithm to generate a subtree to realign is in \algoref{samplesubtree}.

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


\subsubsection{Subtree prune and regraft with alignment (SPRA)}
\seclabel{prunegraftalign}
\index{\prunegraftalign}

\includegraphics{SPR.pdf}

The generalized subtree-prune-regraft-align (SPRA) move
involves deleting a branch $x-j$,
removing the node $j$ (which now has degree 2) so that $i-j-k$ becomes $i-k$,
and attaching node $x$ to a new node $m$
that has been inserted as a midpoint into branch $l-n$ (forming $l-m-n$).
Branch $l-n$ can be any branch in the $i-k$ subtree, although
if $\canonical{ik}=\canonical{ln}$ then we are just reattaching to the same branch,
so the proposal distribution should generally try to avoid that.
The attachment of $x$ to $m$ first involves a traceback through a pairwise alignment (\secref{PairwiseTraceback})
to obtain a state path for branch $l-n$,
followed by a branch-splitting move (\secref{splitalign})
to create node $m$ and attach node $x$ to it.

The pseudocode for this move is shown in \algoref{prunegraftalign}.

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