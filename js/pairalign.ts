import { Integer } from './mathutil';
import { canonicalBranch, BranchKey, Node } from './tree';
import { SeqPos, SeqLen } from './sequence';

/**
 * Represents a pairwise alignment between two sequences.
 * 
 * This class implements the mathematical concept of a pairwise alignment as described
 * in the phylogenetic alignment literature. It maintains a set of aligned position pairs
 * and provides efficient lookup operations for converting between sequence positions.
 * 
 * The alignment is represented as a collection of (x,y) coordinate pairs where x is a
 * position in the first sequence and y is a position in the second sequence.
 */
export class PairwiseAlignment {
  private pairs: [SeqPos, SeqPos][];
  private xToY: (SeqPos | null)[];
  private yToX: (SeqPos | null)[];

  /**
   * Creates a new pairwise alignment from a set of aligned position pairs.
   * 
   * @param alignment Array of [x,y] pairs representing aligned positions
   * @param Lx Length of the first sequence
   * @param Ly Length of the second sequence
   * @throws Error if the alignment contains duplicate x or y values
   */
  constructor(alignment: [SeqPos, SeqPos][], private Lx: SeqLen, private Ly: SeqLen) {
    this.pairs = [...alignment].sort((a, b) => a[0] - b[0]);
    this.xToY = Array(Lx + 1).fill(null);
    this.yToX = Array(Ly + 1).fill(null);
    
    for (const [x, y] of this.pairs) {
      if (this.xToY[x] !== null || this.yToX[y] !== null) {
        throw new Error('Invalid alignment: duplicate x or y value');
      }
      this.xToY[x] = y;
      this.yToX[y] = x;
    }
  }

  /**
   * Returns the number of aligned position pairs in this alignment.
   * 
   * @returns The size of the alignment (number of aligned pairs)
   */
  size(): Integer {
    return this.pairs.length;
  }

  /**
   * Returns a copy of all aligned position pairs.
   * 
   * @returns Array of [x,y] pairs representing the alignment
   */
  getPairs(): [SeqPos, SeqPos][] {
    return this.pairs;
  }

  /**
   * Returns the nth aligned position pair (1-indexed).
   * 
   * @param n The index of the pair to retrieve (1-based)
   * @returns The nth aligned position pair
   * @throws Error if n is out of bounds
   */
  get_nth(n: Integer): [SeqPos, SeqPos] {
    if (n < 1 || n > this.pairs.length) {
      throw new Error('Index out of bounds');
    }
    return this.pairs[n - 1];
  }

  /**
   * Returns the y-coordinate (second sequence position) aligned with the given x-coordinate.
   * 
   * @param x Position in the first sequence
   * @returns Position in the second sequence aligned with x, or null if x is not aligned
   */
  get_y_for_x(x: SeqPos): SeqPos | null {
    return this.xToY[x] ?? null;
  }

  /**
   * Returns the x-coordinate (first sequence position) aligned with the given y-coordinate.
   * 
   * @param y Position in the second sequence
   * @returns Position in the first sequence aligned with y, or null if y is not aligned
   */
  get_x_for_y(y: SeqPos): SeqPos | null {
    return this.yToX[y] ?? null;
  }

  /**
   * Inserts a new aligned position pair into the alignment.
   * 
   * This method maintains the sorted order of aligned pairs and updates the lookup tables.
   * It enforces the constraint that each position can only be aligned once.
   * 
   * @param pair The [x,y] pair to insert
   * @throws Error if either position is already aligned or if insertion would violate ordering
   */
  insert(pair: [SeqPos, SeqPos]): void {
    const [x, y] = pair;
    if (this.xToY[x] !== null || this.yToX[y] !== null) {
      throw new Error('Insertion violates alignment constraints');
    }
    
    let i = this.pairs.findIndex(([px]) => px > x);
    if (i === -1) i = this.pairs.length;
    
    if (
      (i > 0 && (this.pairs[i - 1][0] >= x || this.pairs[i - 1][1] >= y)) ||
      (i < this.pairs.length && (this.pairs[i][0] <= x || this.pairs[i][1] <= y))
    ) {
      throw new Error('Insertion violates ordering constraints');
    }
    
    this.pairs.splice(i, 0, pair);
    this.xToY[x] = y;
    this.yToX[y] = x;
  }

  /**
   * Creates a transposed version of this alignment by swapping x and y coordinates.
   * 
   * This operation reflects the alignment, converting A(x,y) to A(y,x).
   * 
   * @returns A new PairwiseAlignment with x and y coordinates swapped
   */
  transpose(): PairwiseAlignment {
    return new PairwiseAlignment(this.pairs.map(([x, y]) => [y, x]), this.Ly, this.Lx);
  }

  /**
   * Composes this alignment with another alignment using transitivity.
   * 
   * Given alignments A: X→Y and B: Y→Z, computes the composed alignment A∘B: X→Z.
   * Only includes pairs (x,z) where there exists a y such that (x,y) ∈ A and (y,z) ∈ B.
   * 
   * @param other The alignment to compose with (Y→Z)
   * @returns A new PairwiseAlignment representing the composition (X→Z)
   */
  compose(other: PairwiseAlignment): PairwiseAlignment {
    const newPairs: [SeqPos, SeqPos][] = [];
    
    for (const [x, y] of this.pairs) {
      const z = other.get_y_for_x(y);
      if (z !== null) {
        newPairs.push([x, z]);
      }
    }
    
    return new PairwiseAlignment(newPairs, this.Lx, other.Ly);
  }
}

/**
 * Maps phylogenetic tree branches to their corresponding pairwise alignments.
 * Uses canonical branch representation as keys.
 */
export type PairwiseAlignmentMap = Map<BranchKey, PairwiseAlignment>; // key: canonical branch string

/**
 * Sets a pairwise alignment for a branch in the alignment map.
 * 
 * Ensures the alignment is stored in canonical form (smaller node index first).
 * If m > n, the alignment is transposed before storage.
 * 
 * @param pairwise The alignment map to update
 * @param m First node of the branch
 * @param n Second node of the branch
 * @param a_mn The pairwise alignment between sequences at nodes m and n
 */
export function SetPairwiseAlignment (pairwise: PairwiseAlignmentMap, m: Node, n: Node, a_mn: PairwiseAlignment) {
    const key = canonicalBranch(m,n);
    pairwise.set(key, m < n ? a_mn : a_mn.transpose());
}

/**
 * Retrieves a pairwise alignment for a branch from the alignment map.
 * 
 * Returns the alignment in the requested orientation (m→n), transposing if necessary
 * to match the canonical storage format.
 * 
 * @param pairwise The alignment map to query
 * @param m First node of the branch
 * @param n Second node of the branch
 * @returns The pairwise alignment between sequences at nodes m and n, or undefined if not found
 */
export function GetPairwiseAlignment (pairwise: PairwiseAlignmentMap, m: Node, n: Node) : PairwiseAlignment | undefined {
    const key = canonicalBranch(m,n);
    const a_mn = pairwise.get(key);
    if (!a_mn) return undefined;
    return m < n ? a_mn : a_mn.transpose();
}

/**
 * Retrieves a pairwise alignment for a directed branch (m→n).
 * 
 * This is equivalent to GetPairwiseAlignment but with a more explicit name
 * indicating the directional nature of the alignment retrieval.
 * 
 * @param pairwise The alignment map to query
 * @param m Source node (ancestor)
 * @param n Target node (descendant)
 * @returns The pairwise alignment from m to n, or undefined if not found
 */
export function DirectedPair(pairwise: PairwiseAlignmentMap, m: Node, n: Node): PairwiseAlignment | undefined {
  const key = canonicalBranch(m, n);
  const pa = pairwise.get(key);
  if (!pa) return undefined;
  return m < n ? pa : pa.transpose();
}
