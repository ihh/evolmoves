/**
 * AMAP sequence annealing — TKF92-aware DAG column-merging MSA.
 *
 * Bradley et al. 2009, *Fast Statistical Alignment*, PLoS Comp Biol 5(5):e1000392.
 *
 * Each residue starts in its own column.  Candidate column merges are weighted
 * by the TGF (Transformed Gap Factor) score: 2·Σ pmatch / Σ pgap.  Merges are
 * processed in descending-weight order using a priority queue with dynamic
 * weight recalculation: on pop, recompute against the current column state,
 * and if the new weight is smaller than the next-best edge, re-push and try
 * again.  Cycle detection uses Pearce-Kelly online topological ordering.
 *
 * Reference: `_amap_align` in `~/tkf-mixdom/python/tkfmixdom/jax/tree/fsa_anneal.py`
 * lines 1589–1986, itself a port of DART's `MultiSequenceDag::AlignDag`.
 */

import { Real } from '../mathutil';

/**
 * Pair posteriors for one (i, j) pair of sequences.  Lengths are 0-indexed
 * here; the sparse `matches` map's keys are 1-indexed strings `"a,b"` matching
 * the output of `pairPosteriors` in `pair_posteriors.ts`.
 */
export interface PairPosterior {
  Li: number;
  Lj: number;
  matches: Map<string, Real>;
}

export interface AnnealingResult {
  /** colAssignments[i][k] = column index assigned to residue k (0-indexed) of sequence i. */
  colAssignments: number[][];
  /** Total number of columns in the MSA. */
  nCols: number;
}

// ===== minimal binary min-heap on tuples =====

interface HeapEntry { weightNeg: Real; tie: number; c1: number; c2: number; }

class MinHeap {
  private heap: HeapEntry[] = [];
  push(e: HeapEntry): void {
    this.heap.push(e);
    this.siftUp(this.heap.length - 1);
  }
  pop(): HeapEntry | undefined {
    if (this.heap.length === 0) return undefined;
    const top = this.heap[0];
    const last = this.heap.pop()!;
    if (this.heap.length > 0) {
      this.heap[0] = last;
      this.siftDown(0);
    }
    return top;
  }
  peek(): HeapEntry | undefined { return this.heap[0]; }
  size(): number { return this.heap.length; }
  private siftUp(i: number): void {
    while (i > 0) {
      const parent = (i - 1) >> 1;
      if (this.lt(this.heap[i], this.heap[parent])) {
        [this.heap[i], this.heap[parent]] = [this.heap[parent], this.heap[i]];
        i = parent;
      } else break;
    }
  }
  private siftDown(i: number): void {
    const n = this.heap.length;
    while (true) {
      const l = 2 * i + 1, r = 2 * i + 2;
      let smallest = i;
      if (l < n && this.lt(this.heap[l], this.heap[smallest])) smallest = l;
      if (r < n && this.lt(this.heap[r], this.heap[smallest])) smallest = r;
      if (smallest !== i) {
        [this.heap[i], this.heap[smallest]] = [this.heap[smallest], this.heap[i]];
        i = smallest;
      } else break;
    }
  }
  private lt(a: HeapEntry, b: HeapEntry): boolean {
    if (a.weightNeg !== b.weightNeg) return a.weightNeg < b.weightNeg;
    return a.tie < b.tie;
  }
}

// ===== AMAP main =====

const INVALID = -1e10;

export function sequenceAnnealing(args: {
  seqLengths: number[];
  /** Map keyed `"i,j"` with i<j (sequence indices); value is the dense-or-sparse pair posterior. */
  pairPosteriors: Map<string, PairPosterior>;
  /** TGF gap factor.  1.0 = AMA accuracy.  Higher values yield fewer gaps. */
  gapFactor?: Real;
  edgeWeightThreshold?: Real;
  /** Minimum match posterior for a residue pair to be considered as a merge
   *  candidate (default 0.01, matching the JAX reference).  Lowering it admits
   *  weak matches the AMA-accuracy default discards — useful for warm-starts on
   *  divergent / sparsely-paired families where the default collapses to a
   *  near-diagonal MSA. */
  matchProbThreshold?: Real;
}): AnnealingResult {
  const nSeqs = args.seqLengths.length;
  const gapFactor = args.gapFactor ?? 1.0;
  const edgeWeightThreshold = args.edgeWeightThreshold ?? 0.0;
  const matchProbThreshold = args.matchProbThreshold ?? 0.01;
  const totalResidues = args.seqLengths.reduce((a, b) => a + b, 0);

  if (totalResidues === 0) {
    return { colAssignments: Array.from({ length: nSeqs }, () => []), nCols: 0 };
  }

  // ----- look up a posterior, handling (i, j) or (j, i) keys -----
  // Returns null if no posterior is defined for this pair.
  const lookupPair = (si: number, sj: number): { post: PairPosterior; flipped: boolean } | null => {
    const lo = Math.min(si, sj), hi = Math.max(si, sj);
    const key = `${lo},${hi}`;
    const p = args.pairPosteriors.get(key);
    if (!p) return null;
    return { post: p, flipped: si > sj };
  };

  const getMatchProb = (si: number, posI: number, sj: number, posJ: number): Real => {
    const pi = lookupPair(si, sj);
    if (!pi) return 0;
    const { post, flipped } = pi;
    const a = flipped ? posJ : posI;
    const b = flipped ? posI : posJ;
    return post.matches.get(`${a},${b}`) ?? 0;
  };

  // ----- gap posteriors per (i, j) pair -----
  // gapPostFor(si, posI, sj) = 1 - sum over rj of P(X_si[posI] ~ X_sj[rj])
  // Computed from the sparse `matches` map by accumulating row/column sums.
  const rowSums = new Map<string, Real[]>();  // keyed "si,sj" with si<sj; arr length = Li
  const colSums = new Map<string, Real[]>();  // same keys; arr length = Lj
  for (const [key, post] of args.pairPosteriors) {
    const rs = Array<Real>(post.Li + 1).fill(0);
    const cs = Array<Real>(post.Lj + 1).fill(0);
    for (const [k, p] of post.matches) {
      const [aStr, bStr] = k.split(',');
      const a = +aStr, b = +bStr;
      rs[a] += p;
      cs[b] += p;
    }
    rowSums.set(key, rs);
    colSums.set(key, cs);
  }

  const gapPost = (si: number, posI: number, sj: number): Real => {
    const lo = Math.min(si, sj), hi = Math.max(si, sj);
    const key = `${lo},${hi}`;
    const post = args.pairPosteriors.get(key);
    if (!post) return 1.0;
    const sums = si < sj ? rowSums.get(key)! : colSums.get(key)!;
    return Math.max(1e-4, 1.0 - sums[posI]);
  };

  // ----- column data structures (1-indexed positions like the JAX reference) -----
  // col_seqs[c] = Map<seqIdx, pos1based>
  const colSeqs = new Map<number, Map<number, number>>();
  // seqpos_to_col[(seq, pos)] = col_id
  const seqposToCol = new Map<string, number>();
  // col_index[c] = topological order index
  const colIndex = new Map<number, number>();
  // merged_into[c] = c   (union-find)
  const mergedInto = new Map<number, number>();
  const liveCols = new Set<number>();

  let colId = 0;
  let topoIdx = 0;
  for (let si = 0; si < nSeqs; si++) {
    for (let k = 0; k < args.seqLengths[si]; k++) {
      const pos = k + 1;  // 1-based
      colSeqs.set(colId, new Map([[si, pos]]));
      seqposToCol.set(`${si},${pos}`, colId);
      colIndex.set(colId, topoIdx);
      mergedInto.set(colId, colId);
      liveCols.add(colId);
      colId++;
      topoIdx++;
    }
  }

  // ----- union-find with path compression -----
  const findCol = (c: number): number => {
    while (mergedInto.get(c)! !== c) {
      const p = mergedInto.get(c)!;
      mergedInto.set(c, mergedInto.get(p)!);  // path compression
      c = mergedInto.get(c)!;
    }
    return c;
  };

  // ----- TGF edge weight -----
  const calcTgfWeight = (srcCol: number, tgtCol: number): { weight: Real; delta: Real } => {
    const c1 = findCol(srcCol);
    const c2 = findCol(tgtCol);
    if (c1 === c2) return { weight: INVALID, delta: INVALID };
    const c1pos = colSeqs.get(c1)!;
    const c2pos = colSeqs.get(c2)!;
    let sumPmatch = 0, sumPgap = 0;
    for (const [si, posI] of c1pos) {
      for (const [sj, posJ] of c2pos) {
        if (si === sj) return { weight: INVALID, delta: INVALID };
        const pm = getMatchProb(si, posI, sj, posJ);
        const gi = gapPost(si, posI, sj);
        const gj = gapPost(sj, posJ, si);
        sumPmatch += 2 * pm;
        sumPgap += gi + gj;
      }
    }
    if (sumPgap < 1e-10) {
      if (sumPmatch > 0) return { weight: 1e10, delta: sumPmatch };
      return { weight: INVALID, delta: INVALID };
    }
    return { weight: sumPmatch / sumPgap, delta: sumPmatch - sumPgap };
  };

  // ----- Pearce-Kelly cycle detection + reorder -----
  let nodeVisited = new Set<number>();

  const dfsForward = (node: number, upperBound: number, rForward: number[]): boolean => {
    // Returns true if a cycle would be created.
    const stack: number[] = [node];
    while (stack.length) {
      const v = stack.pop()!;
      if (nodeVisited.has(v)) continue;
      nodeVisited.add(v);
      rForward.push(v);
      const positions = colSeqs.get(v);
      if (!positions) continue;
      for (const [seq, pos] of positions) {
        const nextKey = `${seq},${pos + 1}`;
        if (!seqposToCol.has(nextKey)) continue;
        const w = findCol(seqposToCol.get(nextKey)!);
        if (!liveCols.has(w) || w === v) continue;
        const idxW = colIndex.get(w)!;
        const idxUB = colIndex.get(upperBound)!;
        if (idxW === idxUB) return true;  // cycle
        if (!nodeVisited.has(w) && idxW < idxUB) {
          stack.push(w);
        }
      }
    }
    return false;
  };

  const dfsBackward = (node: number, lowerBound: number, rBackward: number[]): void => {
    const stack: number[] = [node];
    while (stack.length) {
      const v = stack.pop()!;
      if (nodeVisited.has(v)) continue;
      nodeVisited.add(v);
      rBackward.push(v);
      const positions = colSeqs.get(v);
      if (!positions) continue;
      for (const [seq, pos] of positions) {
        const prevKey = `${seq},${pos - 1}`;
        if (!seqposToCol.has(prevKey)) continue;
        const w = findCol(seqposToCol.get(prevKey)!);
        if (!liveCols.has(w) || w === v) continue;
        const idxW = colIndex.get(w)!;
        if (!nodeVisited.has(w) && colIndex.get(lowerBound)! < idxW) {
          stack.push(w);
        }
      }
    }
  };

  const reorder = (rForward: number[], rBackward: number[]): void => {
    // Collect indices, sort, redistribute: backward gets lower, forward higher.
    const indices = ([] as number[])
      .concat(rBackward.map(c => colIndex.get(c)!))
      .concat(rForward.map(c => colIndex.get(c)!))
      .sort((a, b) => a - b);
    rBackward.sort((a, b) => colIndex.get(a)! - colIndex.get(b)!);
    rForward.sort((a, b) => colIndex.get(a)! - colIndex.get(b)!);
    let k = 0;
    for (const c of rBackward) colIndex.set(c, indices[k++]);
    for (const c of rForward) colIndex.set(c, indices[k++]);
  };

  // ----- try_add_edge -----
  const tryAddEdge = (a: number, b: number): number => {
    let c1 = findCol(a);
    let c2 = findCol(b);
    if (c1 === c2) return 0;
    // Same-sequence conflict
    const c1pos = colSeqs.get(c1)!;
    const c2pos = colSeqs.get(c2)!;
    for (const seq of c1pos.keys()) if (c2pos.has(seq)) return 1;
    let lBound: number, uBound: number;
    if (colIndex.get(c1)! < colIndex.get(c2)!) {
      lBound = c1; uBound = c2;
    } else {
      lBound = c2; uBound = c1;
    }
    nodeVisited = new Set<number>();
    const rForward: number[] = [];
    if (dfsForward(lBound, uBound, rForward)) return 2;  // cycle
    nodeVisited = new Set<number>();
    const rBackward: number[] = [];
    dfsBackward(uBound, lBound, rBackward);
    if (rForward.length === 1) {
      // l_bound has no forward deps in range, merge into u_bound
      c1 = uBound; c2 = lBound;
    } else if (rBackward.length === 1) {
      c1 = lBound; c2 = uBound;
    } else {
      reorder(rForward, rBackward);
      c1 = lBound; c2 = uBound;
    }
    // Merge c2 into c1
    for (const [seq, pos] of colSeqs.get(c2)!) {
      colSeqs.get(c1)!.set(seq, pos);
      seqposToCol.set(`${seq},${pos}`, c1);
    }
    mergedInto.set(c2, c1);
    liveCols.delete(c2);
    colSeqs.delete(c2);
    return 0;
  };

  // ----- initial candidate edges -----
  const heap = new MinHeap();
  let edgeCounter = 0;
  for (let si = 0; si < nSeqs; si++) {
    for (let sj = si + 1; sj < nSeqs; sj++) {
      const key = `${si},${sj}`;
      const post = args.pairPosteriors.get(key);
      if (!post) continue;
      for (const [matchKey, pm] of post.matches) {
        if (pm < matchProbThreshold) continue;
        const [riStr, rjStr] = matchKey.split(',');
        const ri = +riStr, rj = +rjStr;
        const gi = gapPost(si, ri, sj);
        const gj = gapPost(sj, rj, si);
        const denom = gi + gj;
        const w = denom < 1e-10 ? (pm > 0 ? 1e10 : 0) : (2 * pm) / denom;
        if (w < edgeWeightThreshold || w < gapFactor) continue;
        const colI = seqposToCol.get(`${si},${ri}`)!;
        const colJ = seqposToCol.get(`${sj},${rj}`)!;
        heap.push({ weightNeg: -w, tie: edgeCounter++, c1: colI, c2: colJ });
      }
    }
  }

  // ----- main merge loop -----
  while (heap.size() > 0) {
    const entry = heap.pop()!;
    const { c1: eC1, c2: eC2 } = entry;
    const c1 = findCol(eC1), c2 = findCol(eC2);
    if (c1 === c2) continue;
    if (!liveCols.has(c1) || !liveCols.has(c2)) continue;
    const { weight: newW } = calcTgfWeight(c1, c2);
    if (newW <= -1e9) continue;
    if (newW < edgeWeightThreshold || newW < gapFactor) continue;
    // Re-push if weight dropped below next-in-queue.
    const top = heap.peek();
    if (top && newW < -top.weightNeg) {
      heap.push({ weightNeg: -newW, tie: edgeCounter++, c1, c2 });
      continue;
    }
    tryAddEdge(c1, c2);
  }

  // ----- topological sort of remaining columns -----
  const adj = new Map<number, Set<number>>();
  const inDegree = new Map<number, number>();
  for (const c of liveCols) {
    adj.set(c, new Set());
    inDegree.set(c, 0);
  }
  for (const c of liveCols) {
    for (const [seq, pos] of colSeqs.get(c)!) {
      const nextKey = `${seq},${pos + 1}`;
      if (!seqposToCol.has(nextKey)) continue;
      const succ = findCol(seqposToCol.get(nextKey)!);
      if (succ === c || !liveCols.has(succ)) continue;
      if (!adj.get(c)!.has(succ)) {
        adj.get(c)!.add(succ);
        inDegree.set(succ, inDegree.get(succ)! + 1);
      }
    }
  }
  // Kahn's algorithm tie-broken by colIndex.
  type TopoItem = { idx: number; col: number };
  const topoQueue: TopoItem[] = [];
  for (const c of liveCols) {
    if (inDegree.get(c) === 0) topoQueue.push({ idx: colIndex.get(c)!, col: c });
  }
  topoQueue.sort((a, b) => a.idx - b.idx);
  const topoOrder: number[] = [];
  while (topoQueue.length) {
    const item = topoQueue.shift()!;
    topoOrder.push(item.col);
    for (const succ of adj.get(item.col)!) {
      const d = inDegree.get(succ)! - 1;
      inDegree.set(succ, d);
      if (d === 0) {
        // Insert in sorted position by colIndex (small queue, OK).
        const idx = colIndex.get(succ)!;
        let ins = 0;
        while (ins < topoQueue.length && topoQueue[ins].idx < idx) ins++;
        topoQueue.splice(ins, 0, { idx, col: succ });
      }
    }
  }
  let usedOrder = topoOrder;
  if (topoOrder.length !== liveCols.size) {
    // Fallback: sort all live columns by colIndex.
    usedOrder = Array.from(liveCols).sort((a, b) => colIndex.get(a)! - colIndex.get(b)!);
  }

  const colRemap = new Map<number, number>();
  for (let i = 0; i < usedOrder.length; i++) colRemap.set(usedOrder[i], i);

  const colAssignments: number[][] = [];
  for (let si = 0; si < nSeqs; si++) {
    const ca: number[] = [];
    for (let k = 0; k < args.seqLengths[si]; k++) {
      const pos = k + 1;
      const live = findCol(seqposToCol.get(`${si},${pos}`)!);
      ca.push(colRemap.get(live)!);
    }
    colAssignments.push(ca);
  }
  return { colAssignments, nCols: usedOrder.length };
}
