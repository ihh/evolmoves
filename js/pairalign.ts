import { Integer } from './mathutil';
import { canonicalBranch, BranchKey, Node } from './tree';
import { SeqPos, SeqLen } from './sequence';

export class PairwiseAlignment {
  private pairs: [SeqPos, SeqPos][];
  private xToY: (SeqPos | null)[];
  private yToX: (SeqPos | null)[];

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

  size(): Integer {
    return this.pairs.length;
  }

  getPairs(): [SeqPos, SeqPos][] {
    return this.pairs;
  }

  get_nth(n: Integer): [SeqPos, SeqPos] {
    if (n < 1 || n > this.pairs.length) {
      throw new Error('Index out of bounds');
    }
    return this.pairs[n - 1];
  }

  get_y_for_x(x: SeqPos): SeqPos | null {
    return this.xToY[x] ?? null;
  }

  get_x_for_y(y: SeqPos): SeqPos | null {
    return this.yToX[y] ?? null;
  }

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

  transpose(): PairwiseAlignment {
    return new PairwiseAlignment(this.pairs.map(([x, y]) => [y, x]), this.Ly, this.Lx);
  }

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

// A branch->pairwise alignment map
export type PairwiseAlignmentMap = Map<BranchKey, PairwiseAlignment>; // key: canonical branch string
export function SetPairwiseAlignment (pairwise: PairwiseAlignmentMap, m: Node, n: Node, a_mn: PairwiseAlignment) {
    const key = canonicalBranch(m,n);
    pairwise.set(key, m < n ? a_mn : a_mn.transpose());
}
export function GetPairwiseAlignment (pairwise: PairwiseAlignmentMap, m: Node, n: Node) : PairwiseAlignment | undefined {
    const key = canonicalBranch(m,n);
    const a_mn = pairwise.get(key);
    if (!a_mn) return undefined;
    return m < n ? a_mn : a_mn.transpose();
}

// DirectedPair: get the pairwise alignment for a directed branch (m,n)
export function DirectedPair(pairwise: PairwiseAlignmentMap, m: Node, n: Node): PairwiseAlignment | undefined {
  const key = canonicalBranch(m, n);
  const pa = pairwise.get(key);
  if (!pa) return undefined;
  return m < n ? pa : pa.transpose();
}
