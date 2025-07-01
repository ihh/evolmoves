import { Integer, Real, logSumExp } from "./mathutil";
import { SeqLen, Alphabet, NodeSeqMap, NodeSymMap, SeqLenMap, SeqPos } from "./sequence";
import { PairwiseAlignment, PairwiseAlignmentMap, GetPairwiseAlignment } from "./pairalign";
import { Anc, Desc, parseNewick, Tree, Node, Children, BranchKey, GetTreeNodes, postorderTraversal, parseBranch, Descendants, BranchLength, BranchLengthMap, canonicalBranch, treeToNewick  } from "./tree";
import { PairHMM, StateIndex } from "./hmm";
import { MSA, MSALengths, parseMSA, NodeNameMap, GetPair, AlignedPos, MSAColumn, ColumnResidues } from "./msa";
import { FullEnvelope, AlignmentEnvelope, LocalAlignmentEnvelope, AlignmentBandedEnvelope } from "./envelope";
import { SmideStateIndex, MostProbableStatePath } from './smide';

// Utility functions for History manipulation

// History structure representing MSA + unrooted tree
export type History = {
  pairwise: PairwiseAlignmentMap;
  tree: Tree;
  branchLength: BranchLengthMap;
  nodeName: NodeNameMap;  // optional output key used by some formats to tie tree & alignment
  seqs: NodeSeqMap;
  seqLen: SeqLenMap; // Lengths of sequences for each Node
};

// Build an MSA from essential component members of a history object (tree, lengths, pairwise map)
/*
\begin{algorithm}
\caption{$\buildmsa(\history)$}
\alglabel{buildmsa}
\index{\buildmsa}
\algrequire{A history $\history$}
\algensure{A partial-order multiple alignment $\msa$ (although, in fact, the choice of root node does impose a total ordering on the columns)}
\begin{algorithmic}
\State $\nodeset, \tree, \branch, \len, \pairwise \gets \history$
\State $\rootnode \gets$ any choice of root node; e.g. Jordan center, first leaf, caller's choice, etc.
\State $\postordernodes \gets$ any postorder sort of $\nodeset$, ending with $\rootnode$
\State $\statepath^{(\rootnode)} \gets [\sta] + ([\ins] \times \len_\rootnode) + [\fin]$  \Comment{State path for fictional branch above root node}
\State $\statepath \gets \{ (\rootnode,\statepath^{(\rootnode)}) \}$ \Comment{Dictionary from nodes to state paths above them}
\State \For{branches $b \in \tree$}
\State $m \gets \anc(b)$
\State $n \gets \desc(b)$
\State $\statepath_n \gets \mostprobablepath(\pairwise_{mn})$
\Comment{State path for branch above $n$}
\EndFor
\State $j \gets \{ (n,1): n \in \nodeset \}$  \Comment{Sequence cursors}
\State $k \gets \{ (n,1): n \in \nodeset \}$  \Comment{State path cursors}
\State $\msa \gets \emptyset$
\State \While{$\statepath_{\rootnode,k_\rootnode} \neq \fin$}
\State $m \gets \rootnode$
\State \For{$n \in \postordernodes$}
\State \If{$\statepath_{n,k_n+1} = \ins$}
\State $m \gets n$
\State \algforbreak
\EndIf
\EndFor
\State $a \gets \emptyset$  \Comment{Column coords: $a \in \dicts(\nodeset,\naturals)$}
\State $U \gets [m]$  \Comment{Unexpanded nodes}
\State \While{$|U| > 0$}
\State $m \gets \pop(U)$
\State $k_m \gets k_m + 1$
\State $i \gets \statepath_{m,k_m}$
\State \If{$i \in \{\mat,\ins\}$}
\State $a_m \gets j_m$
\State $j_m \gets j_m + 1$
\EndIf
\State \If{$i \neq \del$}
\State \For{$n \in \children(m,\tree)$}
\State $U \gets U + [n]$
\EndFor
\EndIf
\EndWhile
\State \If{$a \neq \emptyset$}
\State $r \gets \keys(a)$
\State $\msa \gets \msa \cup \{ (r,a) \}$
\EndIf
\EndWhile
\\
\Return $\msa$
\end{algorithmic}
\end{algorithm}
*/
export function BuildMSA(history: History): MSA {
  const { tree, seqLen, pairwise } = history;

  if (tree.size === 0)
    return []; // Empty tree, return empty MSA

  // Choose a root node (e.g., the last node in the tree)
  const allNodes = GetTreeNodes(tree);
  const rootNode = Math.max (...allNodes);

  // Perform a postorder traversal of the tree
  const postorderNodes = postorderTraversal(tree, rootNode);

  // Initialize state paths
  const statePath: Map<Node, SmideStateIndex[]> = new Map();
  statePath.set(rootNode, [SmideStateIndex.SmideStateS,
                           ...Array(seqLen.get(rootNode)!).fill(SmideStateIndex.SmideStateI),
                           SmideStateIndex.SmideStateE]);

  for (const branchKey of tree) {
    const branch = parseBranch(branchKey);
    const m = Anc(branch,rootNode,tree);
    const n = Desc(branch,rootNode,tree);
    const alignment = GetPairwiseAlignment(history.pairwise, m, n);
    if (!alignment) throw new Error(`No pairwise alignment found for branch ${branch}`);
    statePath.set(n, MostProbableStatePath(alignment, seqLen.get(m)!, seqLen.get(n)!));
  }

  // Initialize cursors and MSA
  const j: Map<Node, SeqPos> = new Map();
  const k: Map<Node, SeqPos> = new Map();
  allNodes.forEach(node => {
    j.set(node, 0);
    k.set(node, 0);
  });
  const msa: MSA = [];

  while (statePath.get(rootNode)![k.get(rootNode)!] !== SmideStateIndex.SmideStateE) {
    let m = rootNode;

    for (const n of postorderNodes) {
      if (statePath.get(n)![k.get(n)! + 1] === SmideStateIndex.SmideStateI) {
        m = n;
        break;
      }
    }

    const column: MSAColumn = new Map();
    const unexpandedNodes: Node[] = [m];

    while (unexpandedNodes.length > 0) {
      const currentNode = unexpandedNodes.pop()!;
      k.set(currentNode, k.get(currentNode)! + 1);

      const state = statePath.get(currentNode)![k.get(currentNode)!];
      if (state === SmideStateIndex.SmideStateM || state === SmideStateIndex.SmideStateI) {
        column.set(currentNode, j.get(currentNode)!);
        j.set(currentNode, j.get(currentNode)! + 1);
      }

      if (state !== SmideStateIndex.SmideStateD) {
        for (const child of Children(currentNode, tree, rootNode))
          unexpandedNodes.push(child);
      }
    }

    if (column.size > 0) {
      msa.push(column);
    }
  }

  return msa;
}


// Parse a tree alignment from a Newick tree file and gapped FASTA file
export function parseNewickAndFasta(
  newickFormatString: string,
  fastaFormatString: string,
  alphabet: Alphabet,
  gapChar: string = '-'
): { history: History, msa: MSA } {
  // Parse the FASTA file into a map of Node names to alignment rows
  const rowMap = new Map<string, string>();
  const lines = fastaFormatString.split(/\r?\n/);
  let currentName = '';
  for (const line of lines) {
    if (line.startsWith('>')) {
      currentName = line.slice(1).trim();
    } else if (currentName) {
      rowMap.set(currentName, (rowMap.get(currentName) || '') + line.trim());
    }
  }
  return parseTreeAndMSA(newickFormatString, rowMap, alphabet, gapChar);
}

export function GetPairwiseAlignmentMap (msa: MSA, tree: Tree): PairwiseAlignmentMap {
  const pairwise: PairwiseAlignmentMap = new Map<BranchKey, PairwiseAlignment>();
  for (const b of tree) {
      const [i, j] = parseBranch(b);
      const alignment = GetPair(msa, i, j);
      pairwise.set(b, alignment);
  }
  return pairwise;
}
// Parse a Newick tree and MSA from a Newick string and a map of Node names to alignment rows
export function parseTreeAndMSA(
  newick: string,
  rowMap: Map<string, string>,
  alphabet: Alphabet,
  gapChar: string = '-'
): { history: History, msa: MSA } {
  // Parse the Newick tree
  const { tree, branchLengths, nodeNames } = parseNewick(newick);
  // Build NodeNameMap
  const nodeToName = new Map<Node, string>();
  const nameToNode = new Map<string, Node>();
  nodeNames.forEach((name, idx) => {
    nodeToName.set(idx, name);
    nameToNode.set(name, idx);
  });
  const nodeNameMap: NodeNameMap = { nodeToName, nameToNode };
  // Map from Node to row string using nameToNode
  const nodeRows = new Map<Node, string>();
  for (const [name, row] of rowMap.entries()) {
    if (nameToNode.has(name)) {
      nodeRows.set(nameToNode.get(name)!, row);
    }
  }
  // Parse MSA and sequences
  const { msa, seqs } = parseMSA(nodeRows, alphabet, gapChar);
  // Build pairwise map for all branches in the tree
  const pairwise = GetPairwiseAlignmentMap(msa, tree);
  const seqLen = MSALengths(msa);
  const history = { pairwise, tree, branchLength: branchLengths, nodeName: nodeNameMap, seqs, seqLen };
  return { history, msa };
}


// Parse a tree and alignment from a Stockholm file
export function parseStockholm(
  stockholmFormatString: string,
  alphabet: Alphabet,
  gapChar: string = '-'
): { history: History, msa: MSA } {
  // Extract the tree and alignment parts from the Stockholm file
  // First the tree
  const lines = stockholmFormatString.split(/\r?\n/);
  let newick = '';
  // Parse #=GF NH line for Newick tree
  for (const line of lines) {
    if (/^#=GF\s+NH/.test(line)) {
      newick = line.replace(/^#=GF\s+NH\s+/, '').replace(/;?$/, ';');
      break;
    }
  }
  if (!newick) throw new Error('No #=GF NH line found');
  // Now parse alignment rows, concatenating multi-line rows
  const rowMap = new Map<string, string>();
  for (const line of lines) {
    if (/^\s*#/ .test(line) || /^\s*$/.test(line) || line.startsWith('//')) continue;
    const m = line.match(/^(\S+)\s+([A-Za-z*-]+)/);
    if (m) {
      const name = m[1];
      const seq = m[2];
      rowMap.set(name, (rowMap.get(name) || '') + seq);
    }
  }
  return parseTreeAndMSA(newick, rowMap, alphabet, gapChar);
}

export function historyToStockholm (
  history: History,
  alphabet: Alphabet,
  gapChar: string = '-',
  wildChar: string = '*'
): string {
  // Convert the history to a Stockholm format string
  const lines: string[] = [];
  // Add the header
  lines.push('# STOCKHOLM 1.0');
  const allNodes = GetTreeNodes(history.tree);
  const rootNode = Math.max (...allNodes);
  const nodeNameArray = Array.from({ length: rootNode + 1 }, (_, i) => `Node${i}`);
  for (const [node, name] of history.nodeName.nodeToName.entries()) {
    if (node < nodeNameArray.length) {
      nodeNameArray[node] = name;
    }
  }
  lines.push('#=GF NH ' + treeToNewick(history.tree, history.branchLength, nodeNameArray, rootNode));
  // Add the MSA
  const msa = BuildMSA(history);
  const rows = new Map<Node, string>();
  for (const col of msa) {
    const colStrs = new Map<Node, string>();
    allNodes.forEach(node => colStrs.set(node, gapChar));
    const residues = ColumnResidues(col, history.seqs);
    for (const [node, _pos] of col.entries()) {
      if (residues.has(node)) {
        const sym = residues.get(node)!;
        if (sym < 0 || sym >= alphabet.length) {
          throw new Error(`Invalid symbol index ${sym} for node ${node} in column ${col}`);
        }
        colStrs.set(node, alphabet[sym]);
      } else {
        // If the node is not present in the column, use the wildcard character
        colStrs.set(node, wildChar);
      }
    }
    for (const [node, c] of colStrs.entries()) {
      const seq = rows.get(node) || '';
      rows.set(node, seq + c);
    }
  }
  for (const [node, row] of rows.entries()) {
    const name = history.nodeName.nodeToName.get(node) || nodeNameArray[node] || `Node${node}`;
    lines.push(`${name} ${row}`);
  }
  // Add the footer
  lines.push('//');
  return lines.join('\n') + '\n';
}


// EnvelopeCoordinates: [MSAColumn, MSAColumn][] // List of MSAColumn-pairs representing start and end coordinates for local envelopes
export type EnvelopeCoordinates = [MSAColumn, MSAColumn] | null;

// PairwiseEnvelopeCoordinates: [[SeqPos, SeqPos], [SeqPos, SeqPos]] | null // List of pairs of SeqPos representing start and end coordinates for local envelopes
export type PairwiseEnvelopeCoordinates = [SeqPos, SeqPos][] | null;

/*
The following bookkeeping algorithms involve combining or splitting histories
in various ways:
\begin{itemize}
    \item \algoref{addbranch}: join two histories by adding a branch
    \item \algoref{deletebranch}: split a history in two by deleting a branch
    \item \algoref{splitbranch}: add a midpoint node to a branch
    \item \algoref{mergebranches}: remove a midpoint node from a branch
    \item \algoref{makesubtree}: form a sub-history from a designated set of nodes
\end{itemize}
*/

// AddBranch: (m:Node,x:Node,hm:History,hx:History,lmx:BranchLength,amx:PairwiseAlignment) => History
/*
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
*/
export function AddBranch(
  m: Node,
  x: Node,
  hm: History,
  hx: History,
  tmx: BranchLength,
  amx: PairwiseAlignment
): History {
  const bmx = canonicalBranch(m,x);
  const amx_canon = m < x ? amx : amx.transpose();
  const tree = new Set([...hm.tree, ...hx.tree, bmx]);
  const branchLength = new Map([...hm.branchLength, ...hx.branchLength, [bmx, tmx]]);
  const seqLen = new Map([...hm.seqLen, ...hx.seqLen]);
  const seqs = new Map([...hm.seqs, ...hx.seqs]);
  const nodeName = { nameToNode: new Map([...hm.nodeName.nameToNode, ...hx.nodeName.nameToNode]),
                     nodeToName: new Map([...hm.nodeName.nodeToName, ...hx.nodeName.nodeToName]) };
  const pairwise = new Map([...hm.pairwise, ...hx.pairwise, [bmx, amx_canon]]);

  return {
    tree,
    branchLength,
    seqLen,
    pairwise,
    seqs,
    nodeName
  };
}

// DeleteBranch: (m:Node,x:Node,History) => [m:History, x:History, lmx:BranchLength, amx:PairwiseAlignment]
/*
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
\State $\history^{(m)} \gets \makesubtree \left( \nodeset^{(m)}, \history \right)$
\State $\history^{(x)} \gets \makesubtree \left( \nodeset^{(x)}, \history \right)$
\\
\Return $\history^{(m)}, \history^{(x)}, \branch_{mx}, \pairwise_{mx}$
\end{algorithmic}
\end{algorithm}
*/
export function DeleteBranch(
  m: Node,
  x: Node,
  history: History
): [History, History, BranchLength, PairwiseAlignment] {
  const bmx = canonicalBranch(m, x);

  if (!history.tree.has(bmx)) {
    throw new Error("Branch does not exist in the history");
  }

  const nodesetM = Descendants(m, history.tree, x);
  const nodesetX = Descendants(x, history.tree, m);

  const historyM = MakeSubtree(nodesetM, history);
  const historyX = MakeSubtree(nodesetX, history);

  const lmx = history.branchLength.get(bmx)!;
  const amx = GetPairwiseAlignment (history.pairwise, m, x)!;

  return [historyM, historyX, lmx, amx];
}

// SplitBranch: (l:Node,m:Node,n:Node,History,llm:BranchLength,lmn:BranchLength,lm:SeqLen,alm:PairwiseAlignment,amn:PairwiseAlignment) => History
/*

\begin{algorithm}
\caption{$\splitbranch(l,m,n,\history,\ell_{lm},\ell_{mn},\len_m,a_{lm},a_{mn})$}
\alglabel{splitbranch}
\index{\splitbranch}
\algrequire{A history, a designated branch (l-n) to split by adding an intermediate node (m), and data on the split}
\algensure{The modified history}
\begin{algorithmic}
\State $\history^{(l)},\history^{(n)},\ell',a' \gets \deletebranch(l,n,\history)$
\State $\history^{(m)} \gets (\{m\},\emptyset,\emptyset,\{(m,\len_m\}),\emptyset)$
\State $\history^{(lm)} \gets \addbranch(l,m,\history^{(l)},\history^{(m)},\ell_{lm},a_{lm})$
\State $\history^{(lmn)} \gets \addbranch(m,n,\history^{(lmn)},\history^{(n)},\ell_{mn},a_{mn})$
\\
\Return $\history^{(lmn)}$
\end{algorithmic}
\end{algorithm}
*/
export function SplitBranch(
  l: Node,
  m: Node,
  n: Node,
  history: History,
  tlm: BranchLength,
  tmn: BranchLength,
  lm: SeqLen,
  alm: PairwiseAlignment,
  amn: PairwiseAlignment
): History {
  const [historyL, historyN, ,] = DeleteBranch(l, n, history);

  const historyM: History = {
    tree: new Set(),
    branchLength: new Map(),
    seqLen: new Map([[m, lm]]),
    pairwise: new Map(),
    seqs: new Map(),
    nodeName: {
      nameToNode: new Map(),
      nodeToName: new Map(),
    },
  };

  const historyLM = AddBranch(l, m, historyL, historyM, tlm, alm);
  const historyLMN = AddBranch(m, n, historyLM, historyN, tmn, amn);

  return historyLMN;
}

// MergeBranches: (l:Node,m:Node,n:Node,History) => [hln:History, llm:BranchLength, hm:History]
/*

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
*/
export function MergeBranches(
  l: Node,
  m: Node,
  n: Node,
  history: History
): [History, BranchLength, History] {
  const [historyLM, historyN, lmn, amn] = DeleteBranch(m, n, history);
  const [historyL, historyM, llm, alm] = DeleteBranch(l, m, historyLM);

  const combinedBranchLength = llm + lmn;
  const combinedAlignment = alm.compose(amn);

  const historyLN = AddBranch(l, n, historyL, historyN, combinedBranchLength, combinedAlignment);

  return [historyLN, llm, historyM];
}

// MakeSubtree: (Set<Node>, History) => History
/*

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
*/
export function MakeSubtree(nodeset: Set<Node>, history: History): History {
  const subtreeBranches = new Set(
    Array.from(history.tree).map(parseBranch)
    .filter(([parent, child]) => nodeset.has(parent) && nodeset.has(child))
    .map(([parent, child]) => canonicalBranch(parent, child))
  );

  const branchLength = new Map(
    Array.from(history.branchLength).filter(([branch]) => subtreeBranches.has(branch))
  );

  const pairwise = new Map(
    Array.from(history.pairwise).filter(([branch]) => subtreeBranches.has(branch))
  );

  const seqLen = new Map(
    Array.from(history.seqLen).filter(([node]) => nodeset.has(node))
  );

  const seqs = new Map(
    Array.from(history.seqs).filter(([node]) => nodeset.has(node))
  );

  const nodeName = {
    nameToNode: new Map(
      Array.from(history.nodeName.nameToNode).filter(([name, node]) => nodeset.has(node))
    ),
    nodeToName: new Map(
      Array.from(history.nodeName.nodeToName).filter(([node]) => nodeset.has(node))
    ),
  };

  return {
    tree: subtreeBranches,
    branchLength,
    seqLen,
    pairwise,
    seqs,
    nodeName,
  };
}

/*
The following algorithms are used by MCMC moves to perform various tasks.
\begin{itemize}
    \item \algoref{makepairguide} - form a guide alignment by triangulating from known nodes and branches
    \item \algoref{makeenvelope} - a wrapper that dispatches to \fullenvelope, \alignband\ or \localalignband, depending on the envelope parameters
    \item \algoref{samplesubtree} - sample a subtree of a tree, by recursive probabilistic expansion of nodes
\end{itemize}

*/
// MakePairGuide: (l:Node,m:Node,n:Node,x:Node,History,MSA,EnvelopeCoordinates) => [PairwiseAlignment, EnvelopeCoordinates]
/*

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
*/
export function MakePairGuide(
  l: Node,
  m: Node,
  n: Node,
  x: Node,
  history: History,
  guideMSA: MSA,
  envCoords: EnvelopeCoordinates
): [PairwiseAlignment, PairwiseEnvelopeCoordinates] {
  const bLM = canonicalBranch(l, m);
  const bMN = canonicalBranch(m, n);

  const lenLM = history.branchLength.get(bLM)!;
  const lenMN = history.branchLength.get(bMN)!;

  const msa = BuildMSA(history);

  const k = lenLM < lenMN ? l : n;

  const alphaMX = GetPairwiseAlignment (history.pairwise, m, k)!.compose(
    GetPair (guideMSA, k, x)!
  );

  let envCoordsMX: PairwiseEnvelopeCoordinates = null;
  if (envCoords !== null && envCoords.length === 2) {
    const [a1, a2] = envCoords;
    const c1 = [AlignedPos(msa, k, m, a1.get(k)!), a1.get(x)!] as [SeqPos, SeqPos];
    const c2 = [AlignedPos(msa, k, m, a2.get(k)!), a2.get(x)!] as [SeqPos, SeqPos];
    envCoordsMX = [c1, c2];
  }

  return [alphaMX, envCoordsMX];
}

// GetPairwiseEnvelopeCoordinates: (x:Node,y:Node,EnvelopeCoordinates) => PairwiseEnvelopeCoordinates
export function GetPairwiseEnvelopeCoordinates(
  x: Node,
  y: Node,
  envCoords: EnvelopeCoordinates
): PairwiseEnvelopeCoordinates {
  if (envCoords === null || envCoords.length !== 2) {
    return null;
  }
  
  const [c1, c2] = envCoords;
  
  const xPos = c1.get(x);
  const yPos = c1.get(y);
  
  if (xPos === undefined || yPos === undefined) {
    return null;
  }
  
  const xEnd = c2.get(x);
  const yEnd = c2.get(y);
  
  if (xEnd === undefined || yEnd === undefined) {
    return null;
  }
  
  return [[xPos, yPos], [xEnd, yEnd]];
} 

// MakeEnvelope: (Lx:SeqLen,Ly:Seqlen,a:PairwiseAlignment,K:Integer,EnvelopeCoordinates) => PairwiseAlignment
/*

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
export function MakeEnvelope(
  Lx: SeqLen,
  Ly: SeqLen,
  hmm: PairHMM,
  a: PairwiseAlignment,
  K: Integer,  // Band width, set to Infinity for full envelope
  envCoords: PairwiseEnvelopeCoordinates
): AlignmentEnvelope {
  if (envCoords !== null) {
    const [c1, c2] = envCoords;
    return LocalAlignmentEnvelope(hmm, Lx, Ly, hmm.getNumStates(), hmm.getStateTypeFunction(), a, K, c1[0], c1[1], c2[0], c2[1]);
  } else if (K !== Infinity) {
    return AlignmentBandedEnvelope(Lx, Ly, hmm.getNumStates(), hmm.getStateTypeFunction(), a, K);
  } else {
    return FullEnvelope(Lx, Ly, hmm.getNumStates());
  }
}
