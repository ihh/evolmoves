/**
 * BioNJ starting-tree assembly for an ALREADY-aligned MSA that carries no tree.
 *
 * This is the tree-less-input companion to {@link initialAlignmentPipeline}
 * (`ts/fsa/pipeline.ts`): the pipeline's steps B (distances) + C (BioNJ) + D
 * (Fitch presence) + History assembly, extracted as a standalone helper that
 * runs on the SAME `distancesFromMSA` / `bionj` / `fitchPresence` code with the
 * SAME settings the warm-start uses.  Because a valid MSA is already supplied
 * (leaf `sequences` + per-residue `colAssignments`), step A (sequence
 * annealing) is not needed and NO RNG is consumed — steps B/C/D are fully
 * deterministic.  The result is byte-for-byte the tree the CLI's pre-aligned
 * `init` path (`ts/cli/evolmoves.ts`, no `--newick`) would build from the same
 * MSA + model params.
 *
 * Pure + fs-free + WASM-free: it imports only `./distance`, `./bionj`,
 * `./fitch`, and the pure kernel data-structure modules, so it runs in the
 * browser (EvolBrew data-entry) as well as under Node.  It reproduces, and does
 * NOT re-implement, the pipeline's BioNJ + distance code.
 */

import { Real } from '../mathutil';
import { Tree, Node, BranchLengthMap, GetTreeNodes, Children } from '../tree';
import { NodeNameMap, MSA, MSALengths } from '../msa';
import { NodeSeqMap, SeqLenMap, Sequence } from '../sequence';
import { History, GetPairwiseAlignmentMap } from '../history';
import { distancesFromMSA } from './distance';
import { bionj } from './bionj';
import { fitchPresence } from './fitch';

/** Minimum branch length for a BioNJ-built warm-start tree (subs/site).  Below
 *  this, an implied indel gives an −∞ initial likelihood; a 0-length branch is a
 *  degenerate MCMC start.  IDENTICAL to `MIN_WARMSTART_BRANCH_LENGTH` in
 *  `ts/fsa/pipeline.ts` (BioNJ clips negative estimates to exactly 0 on
 *  near-identical taxa; flooring to ε ≪ the branch scale guarantees a
 *  finite-likelihood start). */
const MIN_WARMSTART_BRANCH_LENGTH = 1e-3;

/**
 * Postorder traversal collecting INTERNAL nodes (children before parents).
 * IDENTICAL to the `postorderInternal` used inside `initialAlignmentPipeline`.
 */
function postorderInternal(tree: Tree, root: Node, leaves: Set<Node>): Node[] {
  const order: Node[] = [];
  const visited = new Set<Node>();
  const dfs = (n: Node) => {
    if (visited.has(n)) return;
    visited.add(n);
    for (const c of Children(n, tree, root)) dfs(c as Node);
    if (!leaves.has(n)) order.push(n);
  };
  dfs(root);
  return order;
}

/**
 * Turn `colAssignments` + Fitch-imputed internal-node presence into an `MSA`.
 * IDENTICAL to the `buildMSAFromColAssignments` used inside
 * `initialAlignmentPipeline`.
 */
function buildMSAFromColAssignments(
  colAssignments: number[][],
  nCols: number,
  internalNodes: Node[],
  internalPresence?: boolean[][],
): MSA {
  const msa: MSA = Array.from({ length: nCols }, () => new Map<Node, number>());
  for (let si = 0; si < colAssignments.length; si++) {
    for (let k = 0; k < colAssignments[si].length; k++) {
      msa[colAssignments[si][k]].set(si as Node, k);
    }
  }
  if (internalPresence) {
    const internalPos = new Array<number>(internalNodes.length).fill(0);
    for (let col = 0; col < nCols; col++) {
      for (let ni = 0; ni < internalNodes.length; ni++) {
        if (internalPresence[col][internalNodes[ni]]) {
          msa[col].set(internalNodes[ni], internalPos[ni]);
          internalPos[ni]++;
        }
      }
    }
  }
  return msa;
}

export interface BioNJHistoryInput {
  /** Leaf sequences as alphabet-index arrays (`sequences[i][k]` = residue k of leaf i). */
  sequences: number[][];
  /** `colAssignments[i][k]` = the MSA column of residue k of leaf i (0-indexed). */
  colAssignments: number[][];
  /** Total number of alignment columns. */
  nCols: number;
  /** Leaf names, same length + order as `sequences`. */
  names: string[];
  /** TKF92 indel + substitution model params (the distances step reads all of these). */
  lambda: Real;
  mu: Real;
  r: Real;
  Qsub: Real[][];
  pi: Real[];
}

/**
 * Build a complete {@link History} from an already-aligned MSA that has NO tree,
 * by running the warm-start pipeline's distances → BioNJ → Fitch steps.
 *
 * Steps (mirroring `initialAlignmentPipeline`, no-tree branch):
 *   B) `distancesFromMSA` — ML τ distance matrix from the alignment-implied
 *      pair counts (Newton-Raphson; pipeline defaults tauInit=1.0, nNewtonIters=5).
 *   C) `bionj` — BioNJ topology + branch lengths, then floor branch lengths to
 *      {@link MIN_WARMSTART_BRANCH_LENGTH} (the pipeline's finite-likelihood floor).
 *   D) `fitchPresence` — parsimony imputation of ancestral column presence.
 * Then assemble the History exactly as the pipeline does: leaf `seqs` only
 * (internal sequences are sampled by MCMC), `seqLen` with a 0 fill for any
 * Fitch-absent ancestor, and `pairwise` from `GetPairwiseAlignmentMap`.
 */
export function bionjHistoryFromAlignedMSA(input: BioNJHistoryInput): History {
  const { sequences, colAssignments, nCols, names, lambda, mu, r, Qsub, pi } = input;
  const nSeqs = sequences.length;
  if (nSeqs !== names.length) {
    throw new Error('bionjHistoryFromAlignedMSA: sequences and names must be same length');
  }
  if (nSeqs < 2) {
    throw new Error('bionjHistoryFromAlignedMSA: need at least 2 sequences to build a tree');
  }

  // ----- Step B: distances (same defaults the pipeline leaves unset: τ0=1.0, 5 NR iters) -----
  const dist = distancesFromMSA({ sequences, colAssignments, nCols, lambda, mu, r, Qsub, pi });

  // ----- Step C: BioNJ + branch-length floor -----
  const built = bionj({ distances: dist.d, taxonNames: names });
  const tree: Tree = built.tree;
  const branchLength: BranchLengthMap = new Map(built.branchLengths);
  for (const [bk, bl] of branchLength) {
    if (Number(bl) < MIN_WARMSTART_BRANCH_LENGTH) branchLength.set(bk, MIN_WARMSTART_BRANCH_LENGTH);
  }
  const nodeName: NodeNameMap = built.nodeNames;

  // ----- Step D: Fitch parsimony for internal-node presence -----
  const allNodes = GetTreeNodes(tree);
  const leafNodes: Node[] = Array.from({ length: nSeqs }, (_, i) => i as Node);
  const leafSet = new Set(leafNodes);
  const root = Math.max(...Array.from(allNodes)) as Node;   // project convention: root = max node id
  const internalOrder = postorderInternal(tree, root, leafSet);

  const leafPresence: boolean[][] = Array.from({ length: nCols }, () => new Array(nSeqs).fill(false));
  for (let si = 0; si < nSeqs; si++) {
    for (const col of colAssignments[si]) leafPresence[col][si] = true;
  }
  const fitchResult = fitchPresence({ leafPresence, leafNodes, internalNodes: internalOrder, tree, root });

  // ----- Assemble History -----
  const msa: MSA = buildMSAFromColAssignments(
    colAssignments,
    nCols,
    [...internalOrder, root],
    fitchResult.presence,
  );

  const seqs: NodeSeqMap = new Map();
  for (let si = 0; si < nSeqs; si++) seqs.set(si as Node, sequences[si] as Sequence);

  const seqLen: SeqLenMap = MSALengths(msa);
  // A Fitch-absent internal node appears in no MSA column — record it as a valid
  // zero-length ancestor (the pipeline's convention) instead of leaving it
  // undefined, which would NaN the gap-probability likelihood downstream.
  for (const n of allNodes) if (!seqLen.has(n)) seqLen.set(n, 0);
  const pairwise = GetPairwiseAlignmentMap(msa, tree);

  return { pairwise, tree, branchLength, nodeName, seqs, seqLen };
}
