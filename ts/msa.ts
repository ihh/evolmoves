// msa.ts
// Types and functions for partial order multiple sequence alignment (MSA)

import { PairwiseAlignment } from './pairalign';
import { Node } from './tree';
import { NodeSeqMap, NodeSymMap, SeqLenMap, SeqPos, Alphabet, Sequence, SymIndex, indexOfResidue } from './sequence';

/**
 * Represents a column in a multiple sequence alignment.
 * 
 * Maps nodes to their sequence positions in this alignment column.
 * Not all nodes need to be present in every column (partial order alignment).
 */
export type MSAColumn = Map<Node, SeqPos>;

/**
 * Represents a complete multiple sequence alignment as an array of columns.
 */
export type MSA = MSAColumn[];

/**
 * Returns the set of nodes present in an MSA column.
 * 
 * @param col The MSA column
 * @returns Set of nodes present in the column
 */
export function ColumnNodes(col: MSAColumn): Set<Node> {
  return new Set(col.keys());
}

/**
 * Computes the sequence lengths for all nodes in an MSA.
 * 
 * The length of a sequence is determined by the maximum position
 * that appears for that node across all columns.
 * 
 * @param msa The multiple sequence alignment
 * @returns Map from nodes to their sequence lengths
 */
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

/**
 * Extracts a pairwise alignment between two nodes from an MSA.
 * 
 * This function finds all columns where both nodes are present and
 * creates a pairwise alignment from their position pairs.
 * 
 * @param msa The multiple sequence alignment
 * @param m First node
 * @param n Second node
 * @returns Pairwise alignment between the two nodes
 */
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

/**
 * Finds the position in sequence n that aligns with position i_m in sequence m.
 * 
 * Searches through all MSA columns to find one where node m is at position i_m
 * and node n is also present, returning n's position in that column.
 * 
 * @param msa The multiple sequence alignment
 * @param m Source node
 * @param n Target node
 * @param i_m Position in sequence m
 * @returns Position in sequence n aligned with i_m, or null if not found
 */
export function AlignedPos(msa: MSA, m: Node, n: Node, i_m: SeqPos): SeqPos | null {
  for (const col of msa) {
    if (col.has(m) && col.has(n) && col.get(m) === i_m) {
      return col.get(n)!;
    }
  }
  return null;
}

/**
 * Extracts the residues (symbols) present in an MSA column.
 * 
 * For each node in the column, looks up the corresponding symbol
 * in the node's sequence at the column's position.
 * 
 * @param col The MSA column
 * @param seq Map from nodes to their sequences
 * @returns Map from nodes to their symbols in this column
 */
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

/**
 * Parses an MSA from a map of node names to alignment strings.
 * 
 * Converts string-based alignment rows into the internal MSA representation,
 * handling gap characters and validating symbols against the alphabet.
 * 
 * @param rows Map from nodes to their alignment strings
 * @param alphabet The sequence alphabet
 * @param gapChar Character representing gaps (default: '-')
 * @returns Object containing the parsed MSA, sequences, and sequence lengths
 */
export function parseMSA(
    rows: Map<Node, string>,
    alphabet: Alphabet,
    gapChar: string = '-',
    /** Tolerant decoder (ts/iupac.ts `decodeResidue`): maps a character to a
     *  symbol index, returning -1 for any gap character ('-', '.', '~'), a
     *  base/degenerate index for a residue, throwing (strict) or returning the
     *  wildcard index (lenient) for unknowns.  When provided it replaces the
     *  default single-gap-char + drop-invalid-row behaviour, so no row is ever
     *  silently dropped.  Omit for the legacy behaviour (existing callers). */
    decodeChar?: (c: string) => number,
    /** Row → column-token splitter (F2.3 multi-char-token alphabets, e.g.
     *  codons).  Splits an aligned row string into an array of per-COLUMN token
     *  strings (each a residue token or a gap token) so a column can span >1
     *  character (a codon = 3 nucleotides).  DEFAULT is one-char-per-column
     *  (`Array.from(row)`), which makes the single-char path BYTE-IDENTICAL to the
     *  legacy behaviour — every existing caller is unaffected.  When supplied, the
     *  `decodeChar`/gap tests and the column scan operate on these tokens, not raw
     *  characters, and `alnLen` counts COLUMNS (tokens) not characters. */
    tokenizeRow?: (row: string) => string[],
): { msa: MSA, seqs: NodeSeqMap, seqLen: SeqLenMap } {
    const seqs: NodeSeqMap = new Map();
    const nodeToSeq: Map<Node, Sequence> = new Map();
    const seqLen: SeqLenMap = new Map();
    // Default splitter = one character per column (byte-identical legacy path).
    const splitRow = tokenizeRow ?? ((row: string) => Array.from(row));
    // Pre-tokenize every row into per-column token arrays, so both the sequence
    // scan and the column scan below iterate COLUMNS (tokens), not characters.
    const rowTokens = new Map<Node, string[]>();
    for (const [node, row] of rows.entries()) rowTokens.set(node, splitRow(row));
    // The internal-node placeholder is column-present but never a gap; short-
    // circuit it so strict-mode decoders don't throw on it in the column scan.
    // A single-char alphabet writes it as '*'; a multi-char-token (codon)
    // alphabet writes a whole placeholder column as a width-W run of '*' (e.g.
    // '***'), so recognise any all-'*' token as the placeholder.
    const isPlaceholder = (c: string) => c.length > 0 && /^\*+$/.test(c);
    const isGap = decodeChar ? (c: string) => !isPlaceholder(c) && decodeChar(c) === -1 : (c: string) => c === gapChar;
    // First, filter and convert valid rows to Sequence
    let alnLen;
    for (const [node, tokens] of rowTokens.entries()) {
        if (alnLen === undefined) {
            alnLen = tokens.length; // Set alignment length (in COLUMNS) from the first row
        } else if (tokens.length !== alnLen) {
            throw new Error(`Row length mismatch for node ${node}: expected ${alnLen}, got ${tokens.length}`);
        }
        const seq: Sequence = [];
        let valid = true;
        for (const c of tokens) {
            if (decodeChar) {
                // The internal-node placeholder ('*', or a width-W run '***' in a
                // multi-char-token codon column) written by historyToStockholm
                // (node present in the column but with no observed residue). Such
                // rows are NOT observations: drop them from `seqs` (matching the
                // legacy parser) while still counting as column-present via `isGap`
                // below.  Only genuinely unknown residues become wildcards in `seqs`.
                if (isPlaceholder(c)) { valid = false; break; }
                seq.push(decodeChar(c)); // -1 gap, >=0 symbol (wildcard or throw on unknown)
            } else if (c === gapChar) {
                seq.push(-1); // Use -1 for gap
            } else {
                // Case-insensitive so uppercase FASTA/Stockholm (e.g. BAliBASE)
                // reads against the project's lowercase alphabets.
                const idx = indexOfResidue(alphabet, c);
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
            const c = rowTokens.get(node)?.[col];
            if (c !== undefined && c !== '' && !isGap(c)) {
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
  for (const [node, seq] of [...rows.entries()].sort(([k1], [k2]) => k1 - k2)) {
    fasta += `>${nodeName.nodeToName.get(node)}\n`;
    fasta += seq.map(idx => (idx === -1 ? gapChar : (idx == -2 ? wildcardChar : alphabet[idx]))).join('') + '\n';
  }
  return fasta;
}
