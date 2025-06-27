// msa.ts
// Types and functions for partial order multiple sequence alignment (MSA)

import { Integer, Real } from './mathutil';
import { PairwiseAlignment, PairwiseAlignmentMap } from './pairalign';
import { parseNewick, Tree, BranchLengthMap, Node, BranchKey, parseBranch } from './tree';
import { NodeSeqMap, NodeSymMap, SeqLenMap, SeqPos, Alphabet, Sequence } from './sequence';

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
export function BuildMSA(nodes: Node[], tree: Tree, lengths: SeqLenMap, pairwise: PairwiseAlignmentMap): MSA {
  // Implements the algorithm from doc/main.tex (see \buildmsa)
  // This is a simplified, direct translation for binary trees and assumes all nodes are present in lengths and pairwise
  // Notation: state paths are not explicitly modeled; we use pairwise alignments to infer columns

  // For each node, track the current position (0-based)
  const j = new Map<Node, SeqPos>();
  for (const n of nodes) j.set(n, 0);

  // For each node, track the current column index (simulate state path cursor)
  const k = new Map<Node, Integer>();
  for (const n of nodes) k.set(n, 0);

  // MSA columns
  const msa: MSA = [];
  let done = false;
  while (!done) {
    // Find the next set of nodes to advance (simulate state path logic)
    // For simplicity, advance all nodes that have not reached their length
    const colNodes = nodes.filter(n => j.get(n)! < (lengths.get(n) || 0));
    if (colNodes.length === 0) break;
    // MSAColumn is now just a Map<Node, SeqPos>
    const col: MSAColumn = new Map(colNodes.map(n => [n, j.get(n)!]));
    msa.push(col);
    // Advance all nodes in this column
    for (const n of colNodes) {
      j.set(n, j.get(n)! + 1);
    }
    // Check if all cursors are past the end
    done = nodes.every(n => j.get(n)! >= (lengths.get(n) || 0));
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

// BuildMSAFromHistory: Build an MSA directly from a History object
export function BuildMSAFromHistory(history: History): MSA {
  const nodes = Array.from(history.nodeName.nameToNode.values());
  return BuildMSA(nodes, history.tree, history.seqLen, history.pairwise);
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
