/**
 * F2.9 — Ancestral sequence sampling: draw the internal-node residues of a `History`
 * from their EXACT joint posterior given the leaf observations, tree, and substitution
 * model (Felsenstein peeling + downward stochastic traceback — the standard
 * sum-product sampler, Nielsen 2002 "mapping mutations on phylogenies").
 *
 * For each MSA column: the upward Felsenstein matrix gives the inside CLV
 * `fels[node][s] = log P(subtree obs | node = s)`; we sample the column's subtree root
 * from `∝ π(s)·inside[root][s]`, then sweep PRE-order sampling each child from
 * `∝ P_branch(parent→child)·inside[child]` — which composes to an exact draw from the
 * joint ancestral posterior.  Under a {@link BlockyRateMatrix} mixture the augmented
 * symbol carries `(site-class, residue)`; the block-diagonal transitions keep the class
 * constant down a column, so a draw also yields a per-column site-class as a by-product.
 */
import { Real, RandomNumberGenerator } from './mathutil';
import { Node, Tree, SubtreeRoot, makeBranchKey } from './tree';
import { History, BuildMSA } from './history';
import { MSAColumn, ColumnNodes, ColumnResidues } from './msa';
import { NodeSymMap, NodeSeqMap } from './sequence';
import { RateMatrix } from './submat';
import { precomputeFelsensteinParams, computeFelsensteinMatrix, PrecomputedFelsensteinParams } from './felsenstein';

/** Draw an index from unnormalised log-weights (subtractive cumulative). */
function drawCatLog(logW: Real[], rng: RandomNumberGenerator): number {
  let mx = -Infinity; for (const w of logW) if (w > mx) mx = w;
  let Z = 0; for (const w of logW) Z += Math.exp(w - mx);
  let u = rng() * Z;
  for (let i = 0; i < logW.length; i++) { u -= Math.exp(logW[i] - mx); if (u <= 0) return i; }
  return logW.length - 1;
}

/** Decode the residue index from an augmented symbol (`residue = augSym mod blockSize`). */
export function augSymToResidue(augSym: number, blockSize: number): number { return augSym % blockSize; }
/** Decode the site-class index from an augmented symbol (`class = floor(augSym / blockSize)`). */
export function augSymToClass(augSym: number, blockSize: number): number { return Math.floor(augSym / blockSize); }

/**
 * Sample the augmented symbol at every node present in `msaColumn`, from the exact
 * joint posterior given the column's observations.  Returns `node → augmented symbol`
 * (decode with {@link augSymToResidue} / {@link augSymToClass}).  Observed leaves are
 * resampled too (their residue is pinned; only the latent class, if any, is drawn).
 */
export function sampleAncestralColumn(
  params: PrecomputedFelsensteinParams, msaColumn: MSAColumn, colResidues: NodeSymMap,
  tree: Tree, root: Node, rng: RandomNumberGenerator,
): Map<Node, number> {
  const fels = computeFelsensteinMatrix(params, msaColumn, colResidues);
  const { logPi, parentToChildrenMap, branchMatrixLogExponentials, blockMembers, blockSize, maxSymIndex } = params;
  const present = ColumnNodes(msaColumn);
  const subtreeRoot = SubtreeRoot(present, root, tree);
  const sampled = new Map<Node, number>();

  // Root of the column's subtree: ∝ π(s)·inside[root][s].
  const rootW: Real[] = [];
  for (let s = 0; s <= maxSymIndex; s++) rootW.push(logPi[s] + fels[subtreeRoot][s]);
  sampled.set(subtreeRoot, drawCatLog(rootW, rng));

  // Pre-order downward: sample each child ∝ P_branch(parent→child)·inside[child], within
  // the parent's block (block-diagonal transitions ⇒ same class).
  const stack = [subtreeRoot];
  while (stack.length) {
    const node = stack.pop()!;
    const parentSym = sampled.get(node)!;
    const blk = Math.floor(parentSym / blockSize), pLocal = parentSym - blk * blockSize;
    for (const child of (parentToChildrenMap.get(node) ?? [])) {
      if (!present.has(child)) continue;
      const logBlock = branchMatrixLogExponentials.get(makeBranchKey(node, child))![blk];
      const cands = blockMembers[parentSym];                     // same-block augSyms
      const w: Real[] = [];
      for (const cs of cands) w.push((logBlock.get([pLocal, cs - blk * blockSize]) as number) + fels[child][cs]);
      const cs = cands[drawCatLog(w, rng)];
      sampled.set(child, cs);
      stack.push(child);
    }
  }
  return sampled;
}

/**
 * Sample ancestral residues for every internal node across all MSA columns of a
 * `History`.  Returns `node → residue-sequence` for the internal (non-leaf) nodes
 * (leaf sequences are the observed `history.seqs`).  `rateMatrix` is the substitution
 * model; the per-column site-class draw (mixture models) is available via
 * {@link sampleAncestralColumn} directly if needed.
 */
export function sampleAncestralSequences(
  history: History, rateMatrix: RateMatrix, root: Node, rng: RandomNumberGenerator,
): NodeSeqMap {
  const params = precomputeFelsensteinParams(rateMatrix, history.branchLength, history.tree, root);
  const msa: MSAColumn[] = BuildMSA(history);
  const leafSet = new Set<Node>(history.seqs.keys());
  // Internal nodes = present nodes that are not leaves; collect their per-column residues.
  const cols = new Map<Node, number[]>();
  for (const col of msa) {
    const res = ColumnResidues(col, history.seqs);
    const drawn = sampleAncestralColumn(params, col, res, history.tree, root, rng);
    for (const [node, augSym] of drawn) {
      if (leafSet.has(node)) continue;                          // leaf residue is observed
      if (!cols.has(node)) cols.set(node, []);
      cols.get(node)!.push(augSymToResidue(augSym, params.blockSize));
    }
  }
  return cols;
}
