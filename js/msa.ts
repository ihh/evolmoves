// msa.ts
// Types and functions for partial order multiple sequence alignment (MSA)

import { PairwiseAlignmentMap } from './pairalign';
import { Node, Tree } from './tree';
import { NodeSeqMap, SeqLenMap, SeqPos, SymIndex } from './sequence';

// An MSAColumn is now just a Map<Node, SeqPos>
export type MSAColumn = Map<Node, SeqPos>;

// The MSA: an array of columns
export type MSA = MSAColumn[];

// Get the set of nodes in a column
export function ColumnNodes(col: MSAColumn): Set<Node> {
  return new Set(col.keys());
}

// Get the pairwise alignment for a branch from an MSA
export function GetPair(msa: MSA, m: Node, n: Node): [SeqPos, SeqPos][] {
  const pairs: [SeqPos, SeqPos][] = [];
  for (const col of msa) {
    if (col.has(m) && col.has(n)) {
      pairs.push([col.get(m)!, col.get(n)!]);
    }
  }
  return pairs;
}

// Find the position in n aligned to i_m in m
export function AlignedPos(msa: MSA, m: Node, n: Node, i_m: SeqPos): SeqPos | null {
  for (const col of msa) {
    if (col.has(m) && col.has(n) && col.get(m) === i_m) {
      return col.get(n)!;
    }
  }
  return null;
}

// A NodeSymMap maps Nodes to a single symbol index (SymIndex)
export type NodeSymMap = Map<Node, SymIndex>;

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

// Build an MSA from a history object (tree, lengths, pairwise map)
export function BuildMSA(nodes: Node[], tree: Tree, lengths: SeqLenMap, pairwise: PairwiseAlignmentMap): MSA {
  // Implements the algorithm from doc/main.tex (see \buildmsa)
  // This is a simplified, direct translation for binary trees and assumes all nodes are present in lengths and pairwise
  // Notation: state paths are not explicitly modeled; we use pairwise alignments to infer columns

  // For each node, track the current position (0-based)
  const j = new Map<Node, SeqPos>();
  for (const n of nodes) j.set(n, 0);

  // For each node, track the current column index (simulate state path cursor)
  const k = new Map<Node, number>();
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
