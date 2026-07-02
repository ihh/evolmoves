/**
 * Dynfield archetype HR accumulator: extract per-block CHERRY observations from a `History` +
 * partition, and run the closed-form HR E-step (`dynfield-hr.ts`) to produce the sufficient
 * statistics the DB-exact tempered block move / conjugate ρ_chain Gibbs / archetype reassign consume
 * (`\secref{tkfdp-dynfield}`, Increment A).
 *
 * A "block cherry" is the depth-1 regime the moment-matching scorer is EXACT on (the training +
 * DB-gate regime): a block of `m` coupled columns observed at TWO leaves connected through the tree
 * (X_obs at leaf 1, Y_obs at leaf 2, branch length t = the leaf-to-leaf tree distance).  By the
 * reversibility of the compound (field × residue) CTMC w.r.t. `π(θ,x)=ρ_θ·π^k(x)`, an internally
 * rooted cherry (root field ~ ρ, evolving to two leaves) has the SAME joint as a single branch of
 * the cherry diameter rooted at one leaf (θ_X ~ ρ) — which is exactly `hr_cluster_stats`' form.
 *
 * Partial presence: a block column present at only one leaf is dropped from that cherry (it carries
 * no bridge information for the block-move counts).  Blocks with ≠ 2 observed leaves fall outside the
 * exact cherry regime; the accumulator decomposes them into leaf-PAIRS (a documented approximation —
 * the DB gates + SBC all use exact 2-leaf cherries, so this path never bites the load-bearing tests).
 */
import { Real } from '../mathutil';
import { History } from '../history';
import { Node, GetTreeNodes, parseBranch, makeBranchKey, Parent } from '../tree';
import { ColumnResidues, MSAColumn } from '../msa';
import { ChainState, StateSlot } from '../priors';
import { buildClusterContext, blockMembersOf } from './cluster-likelihood';
import { hrClusterStats, ClusterHrStats } from './dynfield-hr';

/** One block cherry: the per-column site-classes + the two leaves' residues + the branch length. */
export interface BlockCherry {
  /** length-`m` per-column site-class. */
  classes: number[];
  /** length-`m` residues at leaf 1 (X_obs). */
  Xobs: number[];
  /** length-`m` residues at leaf 2 (Y_obs). */
  Yobs: number[];
  /** leaf-to-leaf tree distance (the cherry diameter). */
  t: Real;
}

/** Tree distance (sum of branch lengths on the path) between two nodes, via their paths to the root. */
function treeDistance(history: History, root: Node, u: Node, v: Node): Real {
  const pathUp = (n: Node): Node[] => { const p: Node[] = [n]; let x = n; while (x !== root) { x = Parent(x, history.tree, root)!; p.push(x); } return p; };
  const pu = pathUp(u), pv = pathUp(v);
  const idxV = new Map<Node, number>(); pv.forEach((n, i) => idxV.set(n, i));
  // Find the LCA: the first node on u's path that is also on v's path.
  let lcaU = -1, lcaVidx = -1;
  for (let i = 0; i < pu.length; i++) { const j = idxV.get(pu[i]); if (j !== undefined) { lcaU = i; lcaVidx = j; break; } }
  let d = 0;
  for (let i = 0; i < lcaU; i++) d += history.branchLength.get(makeBranchKey(pu[i], pu[i + 1]))!;
  for (let j = 0; j < lcaVidx; j++) d += history.branchLength.get(makeBranchKey(pv[j], pv[j + 1]))!;
  return d;
}

/**
 * Collect the block cherries from a chain state's partition + site-classes.  Every block (INCLUDING
 * singletons — the covarion-like latent-field singleton casts its π-vote) becomes one cherry over the
 * two observed leaves.  A block whose columns are not all present at exactly two shared leaves is
 * decomposed into leaf-pairs (the approximation path; the exact cherry fixtures hit the fast path).
 */
export function collectBlockCherries(state: ChainState): BlockCherry[] {
  const ctx = buildClusterContext(state.history);
  const root = ctx.root;
  const partition = (state.extra.get('column.partition')?.value as Map<string, string> | undefined) ?? new Map<string, string>();
  const scSlot = (state.extra.get('column.siteClass')?.value as Map<string, string> | undefined) ?? new Map<string, string>();
  const siteClass = new Map<string, number>();
  for (const [h, c] of scSlot) siteClass.set(h, parseInt(c, 10));

  const cherries: BlockCherry[] = [];
  const done = new Set<string>();
  for (const col of ctx.msa) {
    const h = ctx.colHash.get(col)!;
    if (done.has(h)) continue;
    const members = blockMembersOf(partition.get(h) ?? h);
    const blockCols: MSAColumn[] = [];
    for (const mh of members) { const mc = ctx.hashToCol.get(mh); if (mc) blockCols.push(mc); done.add(mh); }
    if (blockCols.length === 0) continue;
    // Observed leaves shared by the block's columns: intersect the present-node sets, keep LEAVES.
    const leafSet = new Map<Node, number>();   // leaf → count of block columns present there
    for (const bc of blockCols) { const res = ColumnResidues(bc, state.history.seqs); for (const n of res.keys()) leafSet.set(n, (leafSet.get(n) ?? 0) + 1); }
    const leaves = [...leafSet.keys()].filter((n) => isLeaf(state.history, n)).sort((a, b) => a - b);
    if (leaves.length < 2) continue;   // no bridge information (a single-leaf block)
    // Fast path: exactly two observed leaves (the exact cherry regime).
    const leafPairs: [Node, Node][] = [];
    if (leaves.length === 2) leafPairs.push([leaves[0], leaves[1]]);
    else for (let i = 0; i < leaves.length; i++) for (let j = i + 1; j < leaves.length; j++) leafPairs.push([leaves[i], leaves[j]]);
    for (const [l1, l2] of leafPairs) {
      const classes: number[] = [], Xobs: number[] = [], Yobs: number[] = [];
      for (const bc of blockCols) {
        const res = ColumnResidues(bc, state.history.seqs);
        const x = res.get(l1), y = res.get(l2);
        if (x === undefined || y === undefined || x < 0 || y < 0) continue;   // partial presence
        classes.push(siteClass.get(ctx.colHash.get(bc)!) ?? 0); Xobs.push(x); Yobs.push(y);
      }
      if (classes.length === 0) continue;
      cherries.push({ classes, Xobs, Yobs, t: treeDistance(state.history, root, l1, l2) });
    }
  }
  return cherries;
}

/** A node is a leaf ⟺ degree 1 (root-independent; leaf-is-degree1-root-arbitrary). */
function isLeaf(history: History, n: Node): boolean {
  let deg = 0;
  for (const bk of history.tree) { const [a, b] = parseBranch(bk); if (a === n || b === n) deg++; }
  return deg === 1;
}

/** Run the closed-form HR E-step for ONE block cherry. */
export function blockClusterCherry(
  ch: BlockCherry, rho: Real[], rhoChain: Real, piArch: Real[][], archAssign: number[][], S: Real[][],
): ClusterHrStats {
  return hrClusterStats(rho, rhoChain, piArch, archAssign, ch.classes, ch.Xobs, ch.Yobs, ch.t, S);
}

/** Run the HR E-step for one cherry and split the state-entry counts by the (c,θ) that generated
 *  them (for the archetype reassign move's per-(c,θ) conditional).  Returns `{ N[c][θ][a], Pobs }`.
 *
 *  The HR stats are per-ARCHETYPE k; a (c,θ) with `archAssign[c][θ]=k` OWNS the fraction of N^(k)
 *  proportional to how many block columns of class c contributed to θ.  Since the closed-form
 *  attribution is per-(c,θ,archetype) already (each site n's class c_n and each field θ pick a
 *  specific archetype), we re-run the accumulation keyed by (c,θ) directly by re-deriving from V/U:
 *  N^(k) pooled over the (c,θ) that map to k; we split it evenly by the count of columns of each (c,θ)
 *  that alias to k.  For the identity master reduction (one (c,θ) per k) this is exact. */
export function blockClusterCherryPerCth(
  ch: BlockCherry, rho: Real[], rhoChain: Real, piArch: Real[][], archAssign: number[][], S: Real[][], Kc: number, L: number,
): { N: Real[][][]; Pobs: Real } {
  const st = hrClusterStats(rho, rhoChain, piArch, archAssign, ch.classes, ch.Xobs, ch.Yobs, ch.t, S);
  const A = S.length;
  const N: Real[][][] = Array.from({ length: Kc }, () => Array.from({ length: L }, () => new Array<Real>(A).fill(0)));
  if (!(st.Pobs > 0)) return { N, Pobs: 0 };
  // Which (c,θ) alias to each archetype k, weighted by how many block columns of class c are present.
  const classCount = new Array<number>(Kc).fill(0);
  for (const c of ch.classes) classCount[c]++;
  const aliasWeight = new Map<number, number>();   // archetype k → total weight
  const aliasList = new Map<number, [number, number, number][]>();   // k → [(c,θ,weight)]
  for (let c = 0; c < Kc; c++) for (let th = 0; th < L; th++) {
    const w = classCount[c];   // columns of class c see this (c,θ)
    if (w === 0) continue;
    const k = archAssign[c][th];
    aliasWeight.set(k, (aliasWeight.get(k) ?? 0) + w);
    if (!aliasList.has(k)) aliasList.set(k, []);
    aliasList.get(k)!.push([c, th, w]);
  }
  const stateEntry = (k: number): Real[] => { const row = new Array<Real>(A).fill(0); for (let a = 0; a < A; a++) { let colIn = 0; for (let i = 0; i < A; i++) colIn += st.U[k][i][a]; row[a] = st.V[k][a] + colIn; } return row; };
  for (const [k, list] of aliasList) {
    const Nk = stateEntry(k);
    const wTot = aliasWeight.get(k)!;
    for (const [c, th, w] of list) for (let a = 0; a < A; a++) N[c][th][a] += Nk[a] * (w / wTot);
  }
  return { N, Pobs: st.Pobs };
}
