// msa.ts
// Types and functions for partial order multiple sequence alignment (MSA)

import { Integer, Real } from './mathutil';
import { PairwiseAlignment, PairwiseAlignmentMap, GetPairwiseAlignment } from './pairalign';
import { Anc, Desc, parseNewick, Tree, Children, BranchLengthMap, Node, BranchKey, parseBranch, GetTreeNodes, postorderTraversal } from './tree';
import { NodeSeqMap, NodeSymMap, SeqLenMap, SeqPos, Alphabet, Sequence, SymIndex } from './sequence';
import { parse } from 'mathjs';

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
