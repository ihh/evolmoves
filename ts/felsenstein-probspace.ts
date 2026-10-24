/**
 * Rescaled probability-space Felsenstein pruning — the fast counterpart of the log-space
 * per-column {@link ColumnLogProb} / {@link computeFelsensteinMatrix}.  The log-space pruning
 * spends a per-internal-node, per-symbol `logSumExp` over the substitution block for EVERY child
 * (the block reduction), so a single column pays `O(N·A²)` transcendentals — the dominant cost of a
 * substitution re-score.  This runs the SAME pruning recurrence in LINEAR probability space: the
 * per-branch log-exponentials `log exp(Q·ℓ)` are exponentiated back to probabilities ONCE (reusing
 * the existing prefels precompute — no new matrix exponentials), so the per-node CLV combine is a
 * plain mul-add block reduction with ZERO per-cell transcendentals.  Numerical range is held by a
 * per-node RESCALE by the CLV max with a running `logScale` (the {@link rust/src/models/dynfield.rs}
 * `mm_rescale` pattern: factor the max into `logScale`, keep the axes normalised), and the log is
 * taken only ONCE at the root: `log(Σ π·clv_root) + logScaleRoot`.  Matches `ColumnLogProb` to ~1e-12.
 *
 * Gaps / missing residues are fully ambiguous and contribute EXACTLY a factor of 1: a node absent
 * from the column (a gap) is SKIPPED by the pruning — both at the node level (`!msaColumn.has(node)`)
 * AND, crucially, as a CHILD of a present node (`!msaColumn.has(child)`).  We do NOT multiply a present
 * parent's CLV by an absent child's transition row-sum: that row-sum is 1 mathematically but ≈1±1 ULP
 * numerically, so including it injected ULP noise on gapped alignments.  This matches the Rust engine's
 * `prune_column_probspace_into` (`if !in_col[child] { continue; }`) bit-for-bit, and the log-space
 * {@link computeFelsensteinMatrix} (which skips absent children the same way).
 *
 * The prefels (`branchMatrixLogExponentials`, `blockMembers`, `blockSize`, `logPi`, tree postorder)
 * is IDENTICAL to the log-space path — call {@link precomputeFelsensteinParams} exactly as the
 * log-space code does and pass the result in.  Only the CLV combine recurrence differs.
 */
import { Real, Util } from './mathutil';
import * as math from 'mathjs';
import { Node, Tree, SubtreeRoot, makeBranchKey } from './tree';
import { NodeSymMap, NodeSeqMap } from './sequence';
import { MSAColumn, ColumnNodes, ColumnResidues } from './msa';
import type { PrecomputedFelsensteinParams } from './felsenstein';

/**
 * Flatten a `blockSize × blockSize` mathjs log-exponential block to a row-major PROBABILITY-space
 * Float64Array ONCE, cached by matrix IDENTITY.  The length-keyed `branchExpCache` reuses the same
 * `math.Matrix` objects across moves, so the exponentiated flat copy persists too.  `exp(log P)`
 * recovers the transition probabilities the log-space DP re-derives with a `logSumExp`; a structural
 * `-Infinity` (log 0) maps to `0` (an exact zero factor), matching the log-space `+ -Infinity`.
 */
const _flatProbExpCache = new WeakMap<math.Matrix, Float64Array>();
function flatProbExp(m: math.Matrix, blockSize: number): Float64Array {
  let f = _flatProbExpCache.get(m);
  if (f === undefined) {
    const arr = m.toArray() as number[][];
    f = new Float64Array(blockSize * blockSize);
    for (let i = 0; i < blockSize; i++) {
      const ri = arr[i];
      for (let j = 0; j < blockSize; j++) f[i * blockSize + j] = Util.exp(ri[j]);
    }
    _flatProbExpCache.set(m, f);
  }
  return f;
}

/**
 * Rescaled linear-space Felsenstein pruning for one MSA column, returning
 * `(clv, logScale)` at the column's subtree root: `clv[a]` is the per-symbol
 * conditional likelihood NORMALISED by the accumulated per-node max divisors, and the log of those
 * divisors is folded into `logScale`.  The true root CLV is `clv[a] · exp(logScale)`.  This mirrors
 * {@link computeFelsensteinMatrix} node-for-node but combines children by elementwise product in
 * probability space with a per-node rescale, rather than `logSumExp` in log space.
 */
function columnProbspaceRootCLV(
  params: PrecomputedFelsensteinParams,
  msaColumn: MSAColumn,
  colResidues: NodeSymMap,
  subtreeRoot: Node,
): { clv: Float64Array; logScale: Real } {
  const { maxNode, maxSymIndex, invertedObservationMap, postorderNodes, parentToChildrenMap, branchMatrixLogExponentials, blockMembers, blockSize } = params;
  const A = maxSymIndex + 1;

  // Per-node CLV (linear probability space) + its running logScale.  A node absent from the column
  // (a gap) keeps its default all-ones CLV (fully ambiguous), never rescaled ⇒ logScale 0.  A leaf
  // (present in colResidues) starts all-zeros and lights up its observed augmented states to 1.
  const clv: Float64Array[] = new Array(maxNode + 1);
  const logScale = new Float64Array(maxNode + 1);   // 0 by default
  for (let n = 0; n <= maxNode; n++) {
    clv[n] = new Float64Array(A).fill(colResidues.has(n) ? 0 : 1);
  }
  for (const [leafNode, observedSym] of colResidues.entries()) {
    const augmentedSymbols = invertedObservationMap.get(observedSym) || [];
    const cl = clv[leafNode];
    for (const augmentedSym of augmentedSymbols) cl[augmentedSym] = 1; // prob 1
  }

  for (const node of postorderNodes) {
    if (!msaColumn.has(node)) continue;                 // gap: skip (all-ones CLV, no factor)
    const children = parentToChildrenMap.get(node) || [];
    if (children.length === 0) continue;                // leaf: CLV already set

    const nodeClv = clv[node];                          // starts all-ones (present internal node)
    let childLogScaleSum = 0;
    for (const child of children) {
      // A child ABSENT from the column (its whole subtree is a gap) contributes EXACTLY a factor of 1
      // (fully ambiguous, marginalised).  Skip it — do NOT multiply the node CLV by the child's
      // transition row-sum (which is 1 mathematically but ≈1±1 ULP numerically) and do NOT fold its
      // (zero) log-scale in.  Mirrors the engine's `if !in_col[child] { continue; }`
      // (rust/src/kernels/felsenstein_probspace.rs `prune_column_probspace_into`) EXACTLY, so the two tiers are
      // bit-identical on gapped alignments (was a spurious ×row-sum≈1 ULP-noise multiply here).
      if (!msaColumn.has(child)) continue;
      const branchKey = makeBranchKey(node, child);
      const logBlocks = branchMatrixLogExponentials.get(branchKey);
      if (!logBlocks) continue;
      const childClv = clv[child];
      childLogScaleSum += logScale[child];              // pull the child's accumulated scale up

      // For each parent symbol a, the child's pulled-up message is the block-restricted mul-add
      // reduction  Σ_{c ∈ block(a)} P[a][c] · childClv[c]  — the linear-space image of the log-space
      // `logSumExp_c (logP[a][c] + childLogLikelihood[c])`.  Multiply it into the parent CLV.
      for (let a = 0; a <= maxSymIndex; a++) {
        const blk = Math.floor(a / blockSize);
        const blkStart = blk * blockSize;
        const flatMat = flatProbExp(logBlocks[blk], blockSize);
        const rowBase = (a - blkStart) * blockSize;
        let msg = 0;
        const members = blockMembers[a];
        for (let m = 0; m < members.length; m++) {
          const c = members[m];
          msg += flatMat[rowBase + (c - blkStart)] * childClv[c];
        }
        nodeClv[a] *= msg;
      }
    }

    // Felsenstein rescale (dynfield mm_rescale): factor the CLV max into logScale, keep the axes
    // normalised.  logScale[node] = Σ children's logScale + log(max).  A zero max (structural −∞
    // column) leaves logScale at the children's sum with the all-zero CLV ⇒ final log = −Infinity.
    let mx = 0;
    for (let a = 0; a <= maxSymIndex; a++) if (nodeClv[a] > mx) mx = nodeClv[a];
    if (mx > 0 && Number.isFinite(mx)) {
      const inv = 1 / mx;
      for (let a = 0; a <= maxSymIndex; a++) nodeClv[a] *= inv;
      logScale[node] = childLogScaleSum + Util.log(mx);
    } else {
      logScale[node] = childLogScaleSum;
    }
  }

  return { clv: clv[subtreeRoot], logScale: logScale[subtreeRoot] };
}

/**
 * Rescaled probability-space equivalent of {@link ColumnLogProb}: the log-likelihood of one MSA
 * column, `log Σ_a π_a · clv_root[a] + logScaleRoot`.  Bit-for-bit the same inputs as the log-space
 * `ColumnLogProb` (same prefels, same column, same colResidues, same root); matches its value to
 * ~1e-12.
 */
export function columnLogProbRescaled(
  colResidues: NodeSymMap,
  msaColumn: MSAColumn,
  tree: Tree,
  params: PrecomputedFelsensteinParams,
  root: Node,
): Real {
  const subtreeRoot = SubtreeRoot(ColumnNodes(msaColumn), root, tree);
  const { clv, logScale } = columnProbspaceRootCLV(params, msaColumn, colResidues, subtreeRoot);
  const logPi = params.logPi;
  // Σ_a π_a · clv[a] in probability space (π_a = exp(logPi[a])), then log + the accumulated scale.
  let sum = 0;
  for (let a = 0; a < clv.length; a++) {
    const pi = Util.exp(logPi[a]);
    sum += pi * clv[a];
  }
  return sum > 0 ? Util.log(sum) + logScale : -Infinity;
}

/**
 * Whole-MSA log-likelihood via the rescaled probspace column pruning — the sum of
 * {@link columnLogProbRescaled} over every column whose induced subtree contains `root`.  The
 * probspace analogue of summing {@link ColumnLogProb} across the MSA (as `felsensteinMSALogLikelihood`
 * does in log space).
 */
export function felsensteinMSALogLikelihoodRescaled(
  seqs: NodeSeqMap,
  msa: MSAColumn[],
  tree: Tree,
  params: PrecomputedFelsensteinParams,
  root: Node,
): Real {
  let total = 0;
  for (const col of msa) {
    if (!ColumnNodes(col).has(root)) continue;   // skip columns without the root (match logRootProfile)
    const colResidues = ColumnResidues(col, seqs);
    total += columnLogProbRescaled(colResidues, col, tree, params, root);
  }
  return total;
}
