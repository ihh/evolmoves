/**
 * WASM backend for the cap-2 TKF-DP paired-column Felsenstein log-probability
 * (`P_pair`), the protein-scale accelerator for `ts/felsenstein-paired.ts`.
 *
 * The TS reference builds a k²×k² `Q_pair` and exponentiates it with mathjs
 * (~3.4 s per 400×400 eigendecomposition at protein-C10), which makes the cap-2
 * reassign sweep — C² of these per cold sweep — impractical.  The Rust kernel
 * (`rust/src/felsenstein_paired.rs`) builds `Q_pair`, diagonalises it ONCE
 * (reversible symmetric eigendecomposition) and recombines per branch, then
 * prunes — all in compiled nalgebra.  TS stays the bit-identical reference; this
 * path is an OPT-IN accelerator validated to ~1e-9 against it (see
 * `felsenstein-paired-wasm-parity.test.ts`).  The chain only needs WASM to be
 * CORRECT (it computes the same deterministic likelihood), so it is used for
 * production protein runs while bit-identical golden tests stay on TS.
 */
import * as fs from 'fs';
import * as path from 'path';
import { createRequire } from 'module';
import { History } from '../history';
import { Node, makeBranchKey, GetTreeNodes, Children, Parent, postorderTraversal, SubtreeRoot } from '../tree';
import { MSAColumn, ColumnNodes, ColumnResidues } from '../msa';
import { DenseRateMatrix } from '../submat';

const nodeRequire = createRequire(import.meta.url);

interface PairWasmModule {
  pair_column_log_prob_wasm(
    q1: Float64Array, pi1: Float64Array, q2: Float64Array, pi2: Float64Array, h: Float64Array,
    postorder: Uint32Array, n_children: Uint32Array, children_flat: Uint32Array,
    branch_lengths: Float64Array, column_nodes: Uint32Array,
    leaf_residue_nodes: Uint32Array, leaf_joint_states: Uint32Array,
    root: number, k: number, n_nodes: number,
  ): number;
}

let mod: PairWasmModule | null = null;
let tried = false;
let disabled = false;
function load(): PairWasmModule | null {
  if (tried) return disabled ? null : mod;
  tried = true;
  try {
    const here = path.dirname(new URL(import.meta.url).pathname);
    const pkg = path.resolve(here, '../../rust/pkg/evolmoves.js');
    if (!fs.existsSync(pkg)) return null;
    const m = nodeRequire(pkg) as PairWasmModule;
    mod = typeof m.pair_column_log_prob_wasm === 'function' ? m : null;
  } catch {
    mod = null;
  }
  return mod;
}

/** Test/benchmark escape hatch: force the TS fallback even when WASM is present. */
export function setPairWasmDisabled(v: boolean): void { disabled = v; }
/** True when the WASM pair kernel is loadable (and not disabled). */
export function pairWasmAvailable(): boolean { return !disabled && load() !== null; }

/** Per-`History` tree marshalling (postorder + children CSR + per-node branch
 *  length to parent).  Memoised by History identity: the reassign sweep scores
 *  many pairs under one fixed tree, so this is built once per sweep. */
interface MarshalledTree {
  nNodes: number;
  postorder: Uint32Array;
  nChildren: Uint32Array;
  childrenFlat: Uint32Array;
  branchLengths: Float64Array;
  root: Node;
}
const treeCache = new WeakMap<History, Map<Node, MarshalledTree>>();
function marshalTree(history: History, root: Node): MarshalledTree {
  let byRoot = treeCache.get(history);
  if (byRoot) { const hit = byRoot.get(root); if (hit) return hit; }
  else { byRoot = new Map(); treeCache.set(history, byRoot); }

  const nodes = GetTreeNodes(history.tree);
  let maxNode = root;
  for (const n of nodes) if (n > maxNode) maxNode = n;
  const nNodes = maxNode + 1;
  const postorder = Uint32Array.from(postorderTraversal(history.tree, root));
  const nChildren = new Uint32Array(nNodes);
  const branchLengths = new Float64Array(nNodes);
  const childrenFlatArr: number[] = [];
  for (let n = 0; n < nNodes; n++) {
    if (!nodes.has(n)) continue;
    const kids = Children(n, history.tree, root);
    nChildren[n] = kids.length;
    for (const c of kids) childrenFlatArr.push(c);
    const parent = Parent(n, history.tree, root);
    branchLengths[n] = parent === null ? 0 : (history.branchLength.get(makeBranchKey(n, parent)) ?? 0);
  }
  const out: MarshalledTree = { nNodes, postorder, nChildren, childrenFlat: Uint32Array.from(childrenFlatArr), branchLengths, root };
  byRoot.set(root, out);
  return out;
}

/** Flat (matrix, equilibrium) for a per-class single-site rate matrix. */
function denseFlat(q: DenseRateMatrix): { mat: Float64Array; pi: Float64Array } {
  const k = q.getSize();
  const m = q.getMatrix();
  const mat = new Float64Array(k * k);
  for (let i = 0; i < k; i++) for (let j = 0; j < k; j++) mat[i * k + j] = m.get([i, j]) as number;
  return { mat, pi: Float64Array.from(q.getEqmProbs()) };
}

/**
 * `P_pair(c_i, c_j | history, Q_pair(Q1,Q2,H))` via the Rust/WASM kernel.
 * `q1`/`q2` are the two per-class single-site `DenseRateMatrix`es, `H` the k×k
 * Potts coupling.  Returns `null` if the WASM kernel is unavailable (caller
 * falls back to the TS `pairColumnLogProb`).  Mirrors that function's joint
 * observation: every present node carries the joint residue `res_i·k + res_j`
 * (the history is fully labelled), and the column-present set is `ColumnNodes`.
 */
export function pairColumnLogProbWasm(
  history: History, root: Node, colI: MSAColumn, colJ: MSAColumn,
  q1: DenseRateMatrix, q2: DenseRateMatrix, H: number[][], k: number,
): number | null {
  const m = load();
  if (!m) return null;

  const tree = marshalTree(history, root);
  const { mat: q1f, pi: pi1 } = denseFlat(q1);
  const { mat: q2f, pi: pi2 } = denseFlat(q2);
  const hFlat = new Float64Array(k * k);
  for (let a = 0; a < k; a++) for (let b = 0; b < k; b++) hFlat[a * k + b] = H[a][b];

  // The Rust kernel only implements the SAME-presence joint pair Felsenstein (one
  // Q_pair over a single present-node subtree).  Cross-presence pairs — where the
  // two columns are present at DIFFERENT node sets, so the coupling acts only on the
  // doubly-present branches and each column evolves as a singleton elsewhere
  // (`\secref{tkfdp-pair-ctmc}` "Partial presence") — must return null so the caller
  // routes them to the TS `pairColumnLogProbPartial`.  The test MUST be symmetric: a
  // mere "is every colI node also a colJ node" check (the residue loop below) MISSES
  // the case colI ⊊ colJ — then the kernel would silently score the pair over colI's
  // smaller subtree, dropping colJ's extra nodes and returning a wrong likelihood
  // (the TKF-DP reassign-sweep DB bug: cross pairs over-weighted by the dropped mass).
  const present = ColumnNodes(colI);
  const presentJ = ColumnNodes(colJ);
  if (present.size !== presentJ.size) return null;
  for (const n of present) if (!presentJ.has(n)) return null;
  const columnNodes = Uint32Array.from(present);
  const resI = ColumnResidues(colI, history.seqs), resJ = ColumnResidues(colJ, history.seqs);
  const leafNodesArr: number[] = [];
  const leafStatesArr: number[] = [];
  for (const [node, ri] of resI) {
    const rj = resJ.get(node);
    if (rj === undefined) return null;   // observed-leaf mismatch (defensive; same present set ⇒ unreachable)
    leafNodesArr.push(node);
    leafStatesArr.push(ri * k + rj);
  }

  // The kernel reads the final prior-weighted sum at the node it is GIVEN as
  // `root` (it does not search for the subtree root itself).  The TS reference
  // `pairColumnLogProb`→`ColumnLogProfile` reads at `SubtreeRoot(ColumnNodes,…)`,
  // NOT the chain's nominal root — necessary for a partial-presence (gapped)
  // column whose present-node set excludes the chain root (then a global-root read
  // gives the trivial `log Σ π = 0`).  So pass the per-column subtree root, exactly
  // as the single-column batched path does (`felsenstein-wasm.ts` colSubtreeRoots).
  const subtreeRoot = SubtreeRoot(present, root, history.tree);

  return m.pair_column_log_prob_wasm(
    q1f, pi1, q2f, pi2, hFlat,
    tree.postorder, tree.nChildren, tree.childrenFlat, tree.branchLengths,
    columnNodes, Uint32Array.from(leafNodesArr), Uint32Array.from(leafStatesArr),
    subtreeRoot, k, tree.nNodes,
  );
}
