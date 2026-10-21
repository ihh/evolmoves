/**
 * Top-level initial-alignment pipeline.
 *
 * Given a set of input sequences (and optionally an MSA and/or a tree), this
 * module produces a complete `History` suitable for MCMC initialization.
 *
 * The pipeline has four steps, executed conditionally:
 *   A) Sequence annealing → MSA           (skipped if user supplies an MSA)
 *   B) Distance estimation from the MSA   (skipped if user supplies a tree)
 *   C) BioNJ → tree topology + branch lengths
 *   D) Fitch parsimony → presence/absence of ancestral residues per MSA column
 * Steps B, C, D are gated by whether the user supplied an MSA, a tree, and/or
 * ancestral-presence information.  Step A always runs unless an MSA is given.
 *
 * Reference: `doc/archive/isolated-roadmap-improvements.txt`.
 *
 * The output `History` has:
 *   - `tree`             — from BioNJ (or user)
 *   - `branchLength`     — from BioNJ (or user)
 *   - `nodeName`         — synthesised from input `names` + internal anc IDs
 *   - `seqs`             — leaf sequences from input; internal nodes get empty
 *                          sequences (MCMC samples them).  Internal-node
 *                          presence is encoded in the pairwise alignments and
 *                          the MSA columns.
 *   - `seqLen`           — from sequences and Fitch-inferred internal lengths
 *   - `pairwise`         — derived from the MSA via `GetPairwiseAlignmentMap`,
 *                          which projects the MSA onto every branch of the tree
 */

import { Real, RandomNumberGenerator } from '../mathutil';
import { Tree, Node, BranchLengthMap, GetTreeNodes, Children, parseBranch, makeBranchKey } from '../tree';
import { NodeNameMap, MSA, MSAColumn, MSALengths } from '../msa';
import { NodeSeqMap, SeqLenMap, Sequence } from '../sequence';
import { History, GetPairwiseAlignmentMap } from '../history';
import {
  PairPosterior, sequenceAnnealing as tsSequenceAnnealing, AnnealingResult,
} from './amap';
import { pairPosteriors as tsPairPosteriors, PairPosteriorsResult } from './pair_posteriors';
import { selectPairs } from './pair_selection';
import { viterbiSingleLinkageMSA, ViterbiResult } from './viterbi_sl';
import { profileNJMSA } from './profile_nj';
import { PairHMMParams } from './pair_fb';
import { distancesFromMSA as tsDistancesFromMSA, DistanceMatrix } from './distance';
import { bionj as tsBionj, BioNJResult } from './bionj';
import { fitchPresence as tsFitchPresence } from './fitch';

export interface FSAModelParams {
  lambda: Real;
  mu: Real;
  r: Real;
  Qsub: Real[][];
  pi: Real[];
}

/**
 * Pluggable backend for the warm-start pipeline.  Each function has a
 * default TypeScript implementation; the WASM-accelerated wrappers in
 * `ts/wasm/fsa-wasm.ts` swap in Rust ports via `wasmFsaBackend`.
 *
 * Both backends produce bit-equivalent results when the WASM build is
 * present (the Rust ports are f64-strict mirrors of the TS reference).
 */
export interface FSAPipelineBackend {
  pairPosteriors: typeof tsPairPosteriors;
  sequenceAnnealing: typeof tsSequenceAnnealing;
  distancesFromMSA: typeof tsDistancesFromMSA;
  bionj: typeof tsBionj;
  fitchPresence: typeof tsFitchPresence;
  /** Optional accelerated pairwise Viterbi for the `'viterbi-sl'` aligner.
   *  `wasmFsaBackend` provides the Rust/WASM port; absent ⇒ the TS reference. */
  pairViterbi?: (X: number[], Y: number[], params: PairHMMParams) => ViterbiResult;
}

export const defaultFsaBackend: FSAPipelineBackend = {
  pairPosteriors: tsPairPosteriors,
  sequenceAnnealing: tsSequenceAnnealing,
  distancesFromMSA: tsDistancesFromMSA,
  bionj: tsBionj,
  fitchPresence: tsFitchPresence,
};

export interface FSAPipelineInput {
  /** Leaf sequences as alphabet-index arrays. */
  sequences: number[][];
  /** Leaf names (same length as `sequences`). */
  names: string[];
  /** TKF92 + substitution model parameters. */
  params: FSAModelParams;
  /** Optional: skip AMAP if provided.  Encoded as colAssignments (column index per residue). */
  msa?: { colAssignments: number[][]; nCols: number };
  /** Optional: skip BioNJ if provided. */
  tree?: { tree: Tree; branchLength: BranchLengthMap; nodeName: NodeNameMap };
  /** Optional FSA controls. */
  tauInit?: Real;
  posteriorThreshold?: Real;
  nNewtonIters?: Real;
  pairStrategy?: 'full' | 'erdos_renyi' | 'auto';
  gapFactor?: Real;
  /** Keep the top ceil(topKFactor·L·lnL) match posteriors per pair instead of a
   *  fixed posterior threshold.  Adaptive to each pair, so divergent / sparsely-
   *  paired families (where a fixed threshold keeps nothing and the annealed MSA
   *  collapses to ≈1 residue/column) retain their strongest candidates.  When set,
   *  pair `matchProbThreshold:0` + a low `gapFactor` so the annealer does not
   *  re-discard them. */
  topKFactor?: Real;
  /** Min match posterior for an annealer merge candidate (default 0.01). */
  matchProbThreshold?: Real;
  rng?: RandomNumberGenerator;
  /** Defaults to the pure-TS backend. */
  backend?: FSAPipelineBackend;
  /** Step-3/4 aligner (warm start).  All produce `colAssignments`/`nCols` and feed the
   *  same BioNJ + Fitch (steps 5–6).  Default `'viterbi-sl'` (Viterbi at t_ML + single-
   *  linkage progressive MSA): on a PFam+BAliBASE benchmark it gives the highest initial
   *  TKF92 likelihood (PFam 10/10, BAliBASE 8/10 vs FSA; mean +33/+99 nats) and is the
   *  fastest on the TS backend — see `doc/findings/warmstart-alternatives.md`.  `'fsa'` =
   *  the AMAP consistency aligner (the only one with a WASM port today; pick it if warm-
   *  start wall-time matters more than start quality).  `'profile-nj'` = profile
   *  neighbour-joining progressive alignment (cleanest MSA, ~3× slower).  All-TS except
   *  FSA, so a warm-start A/B can be run on one DP backend. */
  aligner?: 'fsa' | 'viterbi-sl' | 'profile-nj';
}

export interface FSAPipelineOutput {
  history: History;
  /** MSA (column representation) produced by AMAP, or the user-supplied one. */
  msa: MSA;
  /** Per-pair τ from FSA if AMAP was run. */
  taus?: Map<string, Real>;
  /** Distance matrix from step B, if it was run. */
  distances?: Real[][];
}

/**
 * Convert AMAP `colAssignments` + leaf sequences (and an optional internal-
 * node presence boolean[col][node]) into an `MSA` of the project's
 * `MSAColumn[]` shape.  Nodes 0..nLeaves-1 are leaves; internal nodes are
 * nLeaves..nLeaves+nInternals-1.  Leaf `i` carries residue `k` (0-indexed)
 * in any column it's present at according to `colAssignments[i]`.  Internal
 * nodes are added per `internalPresence` (if provided); their per-column
 * residue indices are derived from the cumulative count of present columns
 * (so the implied internal-node sequence runs 0, 1, 2, …).
 */
function buildMSAFromColAssignments(
  colAssignments: number[][],
  nCols: number,
  internalNodes: Node[],
  internalPresence?: boolean[][],   // [col][nodeIdx] — nodeIdx indexes into internalNodes
): MSA {
  const msa: MSA = Array.from({ length: nCols }, () => new Map<Node, number>());
  // Leaves
  for (let si = 0; si < colAssignments.length; si++) {
    for (let k = 0; k < colAssignments[si].length; k++) {
      const col = colAssignments[si][k];
      msa[col].set(si as Node, k);
    }
  }
  // Internal nodes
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

/**
 * Postorder traversal of a tree rooted at `root` using `Children`.
 * Returns nodes with children before parents.  Internal nodes only.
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

/** Minimum branch length for a BioNJ-built warm-start tree (subs/site).  Below
 *  this, an implied indel gives an −∞ initial likelihood; see the floor applied
 *  in step C.  Matches `MIN_BL` used inside the profile-NJ aligner. */
const MIN_WARMSTART_BRANCH_LENGTH = 1e-3;

/**
 * Relabel a user-supplied tree (e.g. from `parseNewick`, whose node ids follow
 * parse order) into the node-numbering {@link initialAlignmentPipeline} assumes:
 * the leaf named `names[i]` becomes node `i`, internal nodes follow in their
 * original id order, and the root (the max original id — the last group closed
 * by `parseNewick`) stays the max id.  Throws with a clear message if the input
 * names are duplicated, if a tree leaf is not an input name (or vice versa), or
 * if a non-root node has a single child (what a duplicated Newick leaf name
 * produces, since `parseNewick` merges same-named nodes).
 */
export function relabelTreeToInputOrder(
  parsed: { tree: Tree; branchLengths: BranchLengthMap; nodeNames: string[] },
  names: string[],
): { tree: Tree; branchLength: BranchLengthMap; nodeName: NodeNameMap } {
  const seen = new Set<string>();
  const dupInput = new Set<string>();
  for (const nm of names) { if (seen.has(nm)) dupInput.add(nm); seen.add(nm); }
  if (dupInput.size > 0) {
    throw new Error(`Duplicate sequence name(s) in input: ${[...dupInput].join(', ')}`);
  }
  const degree = new Map<Node, number>();
  for (const b of parsed.tree) {
    const [i, j] = parseBranch(b);
    degree.set(i, (degree.get(i) ?? 0) + 1);
    degree.set(j, (degree.get(j) ?? 0) + 1);
  }
  const oldNodes = Array.from(degree.keys()).sort((a, b) => a - b);
  const root = oldNodes[oldNodes.length - 1];
  const leafName = new Map<Node, string>();
  for (const n of oldNodes) {
    const d = degree.get(n)!;
    if (n !== root && d === 1) leafName.set(n, parsed.nodeNames[n]);
    else if (n === root ? d < 2 : d < 3) {
      throw new Error(
        `Tree node "${parsed.nodeNames[n]}" has a single child; the tree must not ` +
        `contain unary nodes (a duplicated leaf name in the Newick produces one).`);
    }
  }
  const leafNames = new Set(leafName.values());
  const missing = names.filter(nm => !leafNames.has(nm));
  const extra = [...leafNames].filter(nm => !seen.has(nm));
  if (missing.length > 0 || extra.length > 0) {
    const parts: string[] = [];
    if (missing.length > 0) parts.push(`input sequence(s) not tree leaves: ${missing.join(', ')}`);
    if (extra.length > 0) parts.push(`tree leaves with no input sequence: ${extra.join(', ')}`);
    throw new Error(`Tree leaf names do not match the input sequence names (${parts.join('; ')})`);
  }
  const nameIndex = new Map(names.map((nm, i) => [nm, i] as const));
  const newId = new Map<Node, Node>();
  let next = names.length;
  for (const n of oldNodes) {
    newId.set(n, leafName.has(n) ? nameIndex.get(leafName.get(n)!)! as Node : next++ as Node);
  }
  const tree: Tree = new Set();
  const branchLength: BranchLengthMap = new Map();
  for (const b of parsed.tree) {
    const [i, j] = parseBranch(b);
    const nb = makeBranchKey(newId.get(i)!, newId.get(j)!);
    tree.add(nb);
    const len = parsed.branchLengths.get(b);
    if (len !== undefined) branchLength.set(nb, len);
  }
  const nodeToName = new Map<Node, string>();
  const nameToNode = new Map<string, Node>();
  for (const n of oldNodes) {
    nodeToName.set(newId.get(n)!, parsed.nodeNames[n]);
    nameToNode.set(parsed.nodeNames[n], newId.get(n)!);
  }
  return { tree, branchLength, nodeName: { nodeToName, nameToNode } };
}

export function initialAlignmentPipeline(input: FSAPipelineInput): FSAPipelineOutput {
  const backend = input.backend ?? defaultFsaBackend;
  const nSeqs = input.sequences.length;
  if (nSeqs !== input.names.length) {
    throw new Error('initialAlignmentPipeline: sequences and names must be same length');
  }

  // ----- Step A: AMAP (unless MSA supplied) -----
  let colAssignments: number[][];
  let nCols: number;
  let taus: Map<string, Real> | undefined;

  if (input.msa) {
    colAssignments = input.msa.colAssignments;
    nCols = input.msa.nCols;
  } else {
    const rng = input.rng ?? (() => Math.random());
    const pairs = selectPairs({
      nSeqs,
      rng,
      strategy: input.pairStrategy ?? 'auto',
    });
    const aligner = input.aligner ?? 'viterbi-sl';
    const { lambda, mu, r, Qsub, pi } = input.params;
    if (aligner === 'viterbi-sl' || aligner === 'profile-nj') {
      // Alternative warm starts: same selected pairs → colAssignments/nCols.
      // viterbi-sl uses the backend's accelerated Viterbi when present
      // (`wasmFsaBackend.pairViterbi`), else the in-process TS reference.
      const common = { sequences: input.sequences, pairs, lambda, mu, r, Qsub, pi, tauInit: input.tauInit, nNewtonIters: input.nNewtonIters, pairViterbiFn: backend.pairViterbi };
      const res = aligner === 'viterbi-sl' ? viterbiSingleLinkageMSA(common) : profileNJMSA(common);
      colAssignments = res.colAssignments;
      nCols = res.nCols;
    } else {
      const pairPosteriorMap = new Map<string, PairPosterior>();
      taus = new Map();
      for (const [i, j] of pairs) {
        const pp = backend.pairPosteriors({
          X: input.sequences[i],
          Y: input.sequences[j],
          lambda, mu, r, Qsub, pi,
          tauInit: input.tauInit,
          threshold: input.posteriorThreshold ?? 1e-2,
          topKFactor: input.topKFactor,
          nNewtonIters: input.nNewtonIters,
        });
        pairPosteriorMap.set(`${i},${j}`, {
          Li: input.sequences[i].length,
          Lj: input.sequences[j].length,
          matches: pp.matchPost,
        });
        taus.set(`${i},${j}`, pp.tauStar);
      }
      const annealed = backend.sequenceAnnealing({
        seqLengths: input.sequences.map(s => s.length),
        pairPosteriors: pairPosteriorMap,
        gapFactor: input.gapFactor ?? 1.0,
        matchProbThreshold: input.matchProbThreshold,
      });
      colAssignments = annealed.colAssignments;
      nCols = annealed.nCols;
    }
  }

  // ----- Step B + C: distances + BioNJ (unless tree supplied) -----
  let tree: Tree;
  let branchLength: BranchLengthMap;
  let nodeName: NodeNameMap;
  let distances: Real[][] | undefined;

  if (input.tree) {
    // Leaves must be nodes 0..nSeqs-1 in input order (see relabelTreeToInputOrder).
    for (let si = 0; si < nSeqs; si++) {
      if (input.tree.nodeName.nameToNode.get(input.names[si]) !== si) {
        throw new Error(
          `initialAlignmentPipeline: supplied tree must label the leaf named ` +
          `"${input.names[si]}" as node ${si} (use relabelTreeToInputOrder)`);
      }
    }
    tree = input.tree.tree;
    branchLength = input.tree.branchLength;
    nodeName = input.tree.nodeName;
  } else {
    const dist = backend.distancesFromMSA({
      sequences: input.sequences,
      colAssignments,
      nCols,
      lambda: input.params.lambda,
      mu: input.params.mu,
      r: input.params.r,
      Qsub: input.params.Qsub,
      pi: input.params.pi,
      tauInit: input.tauInit,
      nNewtonIters: input.nNewtonIters,
    });
    distances = dist.d;
    const built = backend.bionj({ distances: dist.d, taxonNames: input.names });
    tree = built.tree;
    // Floor the BioNJ branch lengths to a small positive value.  BioNJ clips
    // negative length estimates to exactly 0 (the classic NJ artifact on
    // near-identical taxa); a 0-length branch is a degenerate MCMC start —
    // any indel implied across it has probability 0, so the initial TKF92
    // log-likelihood is −∞ and the chain cannot begin.  Flooring to ε ≪ the
    // typical branch scale (~1 subs/site here) is a negligible perturbation
    // that guarantees a finite-likelihood warm start regardless of which
    // step-3/4 aligner produced the MSA.  (profile-NJ already floors its own
    // intermediate NJ to the same MIN_BL; this is the final-tree analogue.)
    branchLength = new Map(built.branchLengths);
    for (const [bk, bl] of branchLength) if (Number(bl) < MIN_WARMSTART_BRANCH_LENGTH) branchLength.set(bk, MIN_WARMSTART_BRANCH_LENGTH);
    nodeName = built.nodeNames;
  }

  // ----- Step D: Fitch parsimony for internal-node presence -----
  // Determine internal nodes from the tree.
  const allNodes = GetTreeNodes(tree);
  const leafNodes: Node[] = Array.from({ length: nSeqs }, (_, i) => i as Node);
  const leafSet = new Set(leafNodes);
  // Root: by project convention, the max node ID.
  const root = Math.max(...Array.from(allNodes)) as Node;
  const internalOrder = postorderInternal(tree, root, leafSet);

  // Leaf presence per column: true iff leaf has a residue at that column.
  const leafPresence: boolean[][] = Array.from({ length: nCols }, () => new Array(nSeqs).fill(false));
  for (let si = 0; si < nSeqs; si++) {
    for (const col of colAssignments[si]) leafPresence[col][si] = true;
  }
  const fitchResult = backend.fitchPresence({
    leafPresence,
    leafNodes,
    internalNodes: internalOrder,
    tree,
    root,
  });

  // ----- Assemble History -----
  // Build the MSA with leaves + internal-node presence
  const msa: MSA = buildMSAFromColAssignments(
    colAssignments,
    nCols,
    [...internalOrder, root],          // include the root
    fitchResult.presence,
  );

  // Leaf sequences as Sequence (= number[]).  Internal-node sequences are
  // intentionally NOT stored here per the project's History convention
  // (isValidHistory requires `seqs` to be exactly the leaf set; internal-node
  // sequences are sampled by MCMC).
  const seqs: NodeSeqMap = new Map();
  for (let si = 0; si < nSeqs; si++) {
    seqs.set(si as Node, input.sequences[si] as Sequence);
  }

  const seqLen: SeqLenMap = MSALengths(msa);
  // A Fitch-absent internal node appears in no MSA column, so MSALengths omits it.
  // It is a valid *zero-length* ancestor (Fitch decided it carries no residue in
  // any column) — record 0 rather than leaving the entry undefined, which would
  // otherwise crash the gap-probability likelihood downstream with a NaN.  This
  // honours Fitch's presence/absence decision instead of discarding it.
  for (const n of allNodes) if (!seqLen.has(n)) seqLen.set(n, 0);
  const pairwise = GetPairwiseAlignmentMap(msa, tree);

  const history: History = {
    pairwise,
    tree,
    branchLength,
    nodeName,
    seqs,
    seqLen,
  };

  return { history, msa, taus, distances };
}
