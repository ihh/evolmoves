// Utility functions for History manipulation

// TODO: move definition of History, along with parsers, into this file
// For now, we import it from msa.ts
import { History } from "./msa";

// To be implemented:
// EnvelopeCoordinates: [Node, Node][] // List of pairs of nodes representing start and end coordinates for local envelopes
// AddBranch: (m:Node,x:Node,hm:History,hx:History,lmx:BranchLength,amx:PairwiseAlignment) => History
// DeleteBranch: (m:Node,x:Node,History) => [m:History, x:History, lmx:BranchLength, amx:PairwiseAlignment]
// SplitBranch: (l:Node,m:Node,n:Node,History,llm:BranchLength,lmn:BranchLength,lm:BranchLength,amn:PairwiseAlignment,PairwiseAlignment) => History
// MergeBranches: (l:Node,m:Node,n:Node,History) => [hln:History, llm:BranchLength, hm:History]
// MakeSubtree: (Set<Node>, History) => History
// MakePairGuide: (l:Node,m:Node,n:Node,x:Node,History,MSA,EnvelopeCoordinates) => [PairwiseAlignment, EnvelopeCoordinates]
// MakeEnvelope: (Lx:SeqLen,Ly:Seqlen,a:PairwiseAlignment,K:Integer,EnvelopeCoordinates) => PairwiseAlignment

// Use the following pseudocode to implement the algorithms
/*
\subsubsection{History manipulations}
\index{\addbranch}
\index{\deletebranch}
\index{\splitbranch}
\index{\mergebranches}
\index{\makesubtree}

The following bookkeeping algorithms involve combining or splitting histories
in various ways:
\begin{itemize}
    \item \algoref{addbranch}: join two histories by adding a branch
    \item \algoref{deletebranch}: split a history in two by deleting a branch
    \item \algoref{splitbranch}: add a midpoint node to a branch
    \item \algoref{mergebranches}: remove a midpoint node from a branch
    \item \algoref{makesubtree}: form a sub-history from a designated set of nodes
\end{itemize}

\begin{algorithm}
\caption{$\addbranch(m,x,\history^{(m)},\history^{(x)},\ell,a)$}
\alglabel{addbranch}
\index{\addbranch}
\algrequire{Two histories to be joined by a new branch}
\algensure{Joined tree}
\begin{algorithmic}
\State $\nodeset^{(mx)} \gets \nodeset^{(m)} \cup \nodeset^{(x)}$
\State $\tree^{(mx)} \gets \tree^{(m)} \cup \tree^{(x)} \cup \left\{ \canonical{mx} \right\}$
\State $\branch^{(mx)} \gets \branch^{(m)} \cup \branch^{(x)} \cup \left\{ (\canonical{mx},\ell) \right\}$
\State $\len^{(mx)} \gets \len^{(m)} \cup \len^{(x)}$
\State $\pairwise^{(mx)} \gets \pairwise^{(m)} \cup \pairwise^{(x)} \cup \left\{ (\canonical{mx},a) \right\}$
\State $\history^{(mx)} \gets \left( \nodeset^{(mx)}, \tree^{(mx)}, \branch^{(mx)}, \len^{(mx)}, \pairwise^{(mx)} \right)$
\\
\Return $\history^{(mx)}$
\end{algorithmic}
\end{algorithm}

\begin{algorithm}
\caption{$\deletebranch(m,x,\history)$}
\alglabel{deletebranch}
\index{\deletebranch}
\algrequire{A history, and a designated branch to be deleted}
\algensure{Two sub-histories, plus length and alignment of deleted branch}
\begin{algorithmic}
\State $\nodeset, \tree, \branch, \len, \pairwise \gets \history$
\State $\nodeset^{(m)} \gets \descendants{x}\left(m,\nodeset\right)$
\State $\nodeset^{(x)} \gets \descendants{m}\left(x,\nodeset\right)$
\State $\history^{(m)} \gets \makesubtree \left( \nodeset^{(m)}, \history^{(m)} \right)$
\State $\history^{(x)} \gets \makesubtree \left( \nodeset^{(x)}, \history^{(x)} \right)$
\\
\Return $\history^{(m)}, \history^{(x)}, \branch_{mx}, \pairwise_{mx}$
\end{algorithmic}
\end{algorithm}

\begin{algorithm}
\caption{$\splitbranch(l,m,n,\history,\ell_{lm},\ell_{mn},\len_m,a_{lm},a_{mn})$}
\alglabel{splitbranch}
\index{\splitbranch}
\algrequire{A history, and a designated branch to split in two}
\algensure{The modified tree}
\begin{algorithmic}
\State $\history^{(l)},\history^{(n)},\ell',a' \gets \deletebranch(l,n,\history)$
\State $\history^{(m)} \gets (\{m\},\emptyset,\emptyset,\{(m,\len_m\}),\emptyset)$
\State $\history^{(lm)} \gets \addbranch(l,m,\history^{(l)},\history^{(m)},\ell_{lm},a_{lm})$
\State $\history^{(lmn)} \gets \addbranch(m,n,\history^{(lmn)},\history^{(n)},\ell_{mn},a_{mn})$
\\
\Return $\history^{(lmn)}$
\end{algorithmic}
\end{algorithm}

\begin{algorithm}
\caption{$\mergebranches(l,m,n,\history)$}
\alglabel{mergebranches}
\index{\mergebranches}
\algrequire{A history, and two designated adjacent branches to merge}
\algensure{The modified history, and the sub-history for the midpoint node}
\begin{algorithmic}
\State $\history^{(lm)},\history^{(n)},\ell_{mn},a_{mn} \gets \deletebranch(m,n,\history)$
\State $\history^{(l)},\history^{(m)},\ell_{lm},a_{lm} \gets \deletebranch(l,m,\history^{(lm)})$
\State $\history^{(ln)} \gets \addbranch(l,n,\history^{(l)},\history^{(n)},\ell_{lm}+\ell_{mn},a_{lm}\compose a_{mn})$
\\
\Return $\history^{(ln)}$, $\ell_{lm}$, $\history^{(m)}$  \Comment{As long as $\nodedegree(m,\tree)=2$, $\history^{(m)}$ is just $m$}
\end{algorithmic}
\end{algorithm}

\begin{algorithm}
\caption{$\makesubtree(\nodeset',\history)$}
\alglabel{makesubtree}
\index{\makesubtree}
\algrequire{A history, and a subset of nodes to select}
\algensure{The selected sub-history}
\begin{algorithmic}
\State $\nodeset, \tree, \branch, \len, \pairwise \gets \history$
\State $\tree' \gets \subtreeBranches(\tree,\nodeset')$
\State $\branch' \gets \keysubset(\branch,\nodeset')$
\State $\len' \gets \keysubset(\len,\nodeset')$
\State $\pairwise' \gets \keysubset(\pairwise,\nodeset')$
\State $\history' \gets \left( \nodeset', \tree', \branch', \len', \pairwise' \right)$
\\
\Return $\history'$
\end{algorithmic}
\end{algorithm}

\subsubsection{Helpers for MCMC moves}
\seclabel{mcmchelpers}
\index{\samplesubtree}
\index{\makepairguide}
\index{\makeenvelope}

The following algorithms are used by MCMC moves to perform various tasks.
\begin{itemize}
    \item \algoref{makepairguide} - form a guide alignment by triangulating from known nodes and branches
    \item \algoref{makeenvelope} - a wrapper that dispatches to \fullenvelope, \alignband\ or \localalignband, depending on the envelope parameters
    \item \algoref{samplesubtree} - sample a subtree of a tree, by recursive probabilistic expansion of nodes
\end{itemize}

\begin{algorithm}
\caption{$\makepairguide(l,m,n,x,\history,\guidemsa,\envcoords)$}
\alglabel{makepairguide}
\index{Local envelope coordinates ($\envcoords$)}
\algrequire{A tree $\tree=(\nodeset,\ldots)$ to be attached by node $m \in \nodeset$ to $x \notin \nodeset$, and a guide MSA that is stale with respect to $m$ (but not w.r.t. $l,n \in \nodeset$ or $x$); also, optionally, local envelope start and end coordinates (node-to-position mappings) $\envcoords=[a_1,a_2]$ where each $a:\nodeset \to \naturals$ is a node-to-coordinate map for an alignment column from $\guidemsa$ that must include coordinates for nodes $l$, $n$, and $x$}
\algensure{A pairwise alignment $\alpha^{(mx)}$ that can be used for the $m$-to-$x$ envelope, along with (if $\envcoords$ was supplied) a list $\envcoords^{(mx)}$ containing two ($m$-position,$x$-position) coordinate-pairs for the start and end positions of the local envelope}
\begin{algorithmic}
\State $\nodeset,\tree,\branch,\len,\pairwise \gets \history$
\State $\ell_{lm} \gets \branch_{\canonical{ln}}$
\State $\ell_{mn} \gets \branch_{\canonical{mn}}$
\State $\msa \gets \buildmsa(\history)$
\State \If{$\ell_{lm} < \ell_{mn}$}
  \State $k \gets l$
  \Else
  \State $k \gets n$
  \EndIf
\State $\alpha^{(mx)} \gets \getpair_{mk}(\msa) \compose \getpair_{kx}(\guidemsa)$
\State \If{$\envcoords$ is nonempty}
  \State $a_1, a_2 \gets \envcoords$
  \State $c_1 \gets (\alignedpos_{km}(a_1(k),\msa),a_1(x))$
  \State $c_2 \gets (\alignedpos_{km}(a_2(k),\msa),a_2(x))$
  \State $\envcoords^{(mx)} \gets [c_1, c_2]$
\Else
  \State $\envcoords^{(mx)} \gets []$
\EndIf
\\
\Return $\alpha^{(mx)}, \envcoords^{(mx)}$
\end{algorithmic}
\end{algorithm}

\begin{algorithm}
\caption{$\makeenvelope(\len_x,\len_y,a,K,\envcoords)$}
\alglabel{makeenvelope}
\algrequire{Two sequence lengths, a pairwise alignment, a band width $K$ (set this to $\infty$ to bypass envelopes), and (optionally) envelope coordinates $\envcoords = [c_1,c_2]$ where $c_1,c_2 \in \naturals \times \naturals$ (set this to the empty list to use global rather than local envelopes)}
\algensure{A pairwise alignment that can be used for the $m$-to-$x$ envelope}
\begin{algorithmic}
\State \If{$\envcoords$ is nonempty}
  \State $c_1, c_2 \gets \envcoords$
  \State $V \gets \localalignband(\len_x,\len_y,a,K,c_1,c_2)$
\ElsIf{$K \neq \infty$}
  \State $V \gets \alignband(\len_x,\len_y,a,K)$
\Else
  \State $V \gets \fullenvelope(\len_x,\len_y)$
\EndIf
\\
\Return $V$
\end{algorithmic}
\end{algorithm}
*/