// msa.ts
// Types and functions for partial order multiple sequence alignment (MSA)

import { Integer, Real } from './mathutil';
import { PairwiseAlignment, PairwiseAlignmentMap, GetPairwiseAlignment } from './pairalign';
import { Anc, Desc, parseNewick, Tree, Children, BranchLengthMap, Node, BranchKey, parseBranch, GetTreeNodes, postorderTraversal } from './tree';
import { NodeSeqMap, NodeSymMap, SeqLenMap, SeqPos, Alphabet, Sequence, SymIndex } from './sequence';
import { SmideStateIndex, MostProbableStatePath } from './smide';
import { parse } from 'mathjs';

// History structure representing MSA + unrooted tree
export type History = {
  pairwise: PairwiseAlignmentMap;
  tree: Tree;
  branchLength: BranchLengthMap;
  nodeName: NodeNameMap;  // optional output key used by some formats to tie tree & alignment
  seqs: NodeSeqMap;
  seqLen: SeqLenMap; // Lengths of sequences for each Node
};

// Write history as CIGAR tree

// An MSAColumn is now just a Map<Node, SeqPos>
export type MSAColumn = Map<Node, SeqPos>;

// The MSA: an array of columns
export type MSA = MSAColumn[];

// Get the set of nodes in a column
export function ColumnNodes(col: MSAColumn): Set<Node> {
  return new Set(col.keys());
}

export function MSALengths(msa: MSA): SeqLenMap {
    const lengths: SeqLenMap = new Map();
    for (const col of msa) {
        for (const [node, pos] of col.entries()) {
            const prev = lengths.get(node) ?? 0;
            if (pos + 1 > prev) {
                lengths.set(node, pos + 1);
            }
        }
    }
    return lengths;
}

// Get the pairwise alignment for a branch from an MSA
// Returns a list of (i_m, i_n) pairs for all columns where both m and n are present
export function GetPair(msa: MSA, m: Node, n: Node): PairwiseAlignment {
  const pairs: [SeqPos, SeqPos][] = [];
  const lengths = MSALengths(msa);
  for (const col of msa) {
    if (col.has(m) && col.has(n)) {
      pairs.push([col.get(m)!, col.get(n)!]);
    }
  }
  return new PairwiseAlignment(pairs, lengths.get(m) || 0, lengths.get(n) || 0);
}

// Find the position in n aligned to i_m in m
// Returns i_n if there is a column where m is at i_m and n is present, else null
export function AlignedPos(msa: MSA, m: Node, n: Node, i_m: SeqPos): SeqPos | null {
  for (const col of msa) {
    if (col.has(m) && col.has(n) && col.get(m) === i_m) {
      return col.get(n)!;
    }
  }
  return null;
}

// Get the residues in a column, given a sequence map
export function ColumnResidues(col: MSAColumn, seq: NodeSeqMap): NodeSymMap {
  const residues: NodeSymMap = new Map();
  for (const n of col.keys()) {
    const s = seq.get(n);
    if (s && col.get(n)! < s.length) {
      residues.set(n, s[col.get(n)!]);
    }
  }
  return residues;
}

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

// Parse an MSA from a map of Node to string (alignment rows) and an Alphabet
// Returns { msa, seqs } where msa is the MSA and seqs is the NodeSeqMap of valid sequences
export function parseMSA(
    rows: Map<Node, string>,
    alphabet: Alphabet,
    gapChar: string = '-'
): { msa: MSA, seqs: NodeSeqMap, seqLen: SeqLenMap } {
    const seqs: NodeSeqMap = new Map();
    const nodeToSeq: Map<Node, Sequence> = new Map();
    const seqLen: SeqLenMap = new Map();
    // First, filter and convert valid rows to Sequence
    let alnLen;
    for (const [node, row] of rows.entries()) {
        if (alnLen === undefined) {
            alnLen = row.length; // Set alignment length from the first row
        } else if (row.length !== alnLen) {
            throw new Error(`Row length mismatch for node ${node}: expected ${alnLen}, got ${row.length}`);
        }
        const seq: Sequence = [];
        let valid = true;
        for (const c of row) {
            if (c === gapChar) {
                seq.push(-1); // Use -1 for gap
            } else {
                const idx = alphabet.indexOf(c);
                if (idx === -1) {
                    valid = false;
                    break;
                }
                seq.push(idx);
            }
        }
        if (valid) {
            // Remove gaps for NodeSeqMap (biological sequence)
            const ungapped: Sequence = seq.filter(x => x !== -1);
            seqs.set(node, ungapped);
            nodeToSeq.set(node, seq);
            seqLen.set(node, ungapped.length);
        }
    }
    // Build MSA columns
    const msa: MSA = [];
    const nodes = Array.from(rows.keys());
    const seqPos = new Map<Node, SeqPos>();
    for (const node of nodes) {
        seqPos.set(node, 0);
    }
    for (let col = 0; col < (alnLen || 0); col++) {
        const msaCol: MSAColumn = new Map();
        for (const node of nodes) {
            const c = rows.get(node)?.charAt(col);
            if (c !== gapChar) {
                msaCol.set(node, seqPos.get(node)!);
                seqPos.set(node, seqPos.get(node)! + 1);
            }
        }
        if (msaCol.size > 0) msa.push(msaCol);
    }
    return { msa, seqs, seqLen };
}

// Parsers
// NodeNameMap: maps Node index to name and name to Node
export type NodeNameMap = { nodeToName: Map<Node, string>, nameToNode: Map<string, Node> };

export function MSAToRows(msa: MSA, seq: NodeSeqMap): Map<Node, SymIndex[]> {
  const rows: Map<Node, SymIndex[]> = new Map();
  const nCols = msa.length;
  let nCol = 0;
  for (const col of msa) {
    for (const [node, pos] of col.entries()) {
       // Store residue; gaps are -1, wildcards -2
      if (!rows.has(node)) rows.set(node, new Array(nCols).fill(-1));
      rows.get(node)![nCol] = seq.has(node) ? seq.get(node)![pos] : -2;
    }
    ++nCol;
  }
  return rows;
}

export function MSAToGappedFasta(msa: MSA, seq: NodeSeqMap, nodeName: NodeNameMap, alphabet: Alphabet, gapChar: string = '-', wildcardChar: string = '*'): string {
  const rows = MSAToRows(msa,seq);
  let fasta = '';
  for (const [node, seq] of rows.entries()) {
    fasta += `>${nodeName.nodeToName.get(node)}\n`;
    fasta += seq.map(idx => (idx === -1 ? gapChar : (idx == -2 ? wildcardChar : alphabet[idx]))).join('') + '\n';
  }
  return fasta;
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
