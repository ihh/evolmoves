/**
 * Warm-start ROOT NORMALISATION for `requiresBinaryTree` tree priors (Layer 1 of the
 * tree-arity plugin-compatibility enforcement — see `PluginDescriptor.requiresBinaryTree`).
 *
 * BioNJ (and any unrooted-binary warm start) returns a tree in which EVERY internal node has
 * degree 3 — there is NO degree-2 node to serve as a rooted-binary root.  The Mode-2 setup then
 * merely *designates* the smallest-index degree-3 node as the "root", which leaves it with THREE
 * children.  The interval/age-based tree priors (plain coalescent, Yule, birth-death, BDSKY, …)
 * tolerate that (they never inspect per-node arity), but the pairwise structured coalescents
 * (MASCO / SEIR-PhyDyn) and BDMM walk the tree with a per-node `Children()` message-passing
 * recursion that is only defined for a BINARY coalescence — a degree-3 root is out of support.
 *
 * `insertBinaryRoot` fixes the warm start by inserting a genuine binary root: it splits one edge
 * (root, x) incident to the degree-3 node with a fresh node ρ that is an IDENTITY COPY of x
 * (`a(root,ρ)=a(root,x)`, `a(ρ,x)=identity`, `L_ρ=L_x`) — the alignment splits losslessly (the
 * same "copy a node onto an edge" trick the FBD sampled-ancestor reinsertion uses).  ρ (degree 2)
 * becomes the root; the former degree-3 node keeps its other two neighbours as children and is now
 * binary.  The (ρ,x) branch carries length 0 (ρ sits at x), so the substitution likelihood over it
 * is the identity — consistent with the identity alignment; the node ages are re-derived downstream
 * from the tree, so ρ automatically becomes the oldest (root) node.
 */
import { History, SplitBranch } from '../history';
import { Node, degree, Children, GetTreeNodes, makeBranchKey } from '../tree';
import { PairwiseAlignment } from '../pairalign';

/** An all-match (identity) pairwise alignment between two length-`L` sequences. */
function identityAlignment(L: number): PairwiseAlignment {
    const pairs: [number, number][] = [];
    for (let i = 0; i < L; i++) pairs.push([i, i]);
    return new PairwiseAlignment(pairs, L, L);
}

/**
 * Ensure `history` is a ROOTED-BINARY tree with a degree-2 root by inserting a binary root when the
 * designated `root` is a degree-3 (unrooted) node.  Returns the (possibly new) history and its root.
 * A no-op (same history, same root) when `root` already has degree ≤ 2.
 */
export function insertBinaryRoot(history: History, root: Node): { history: History; root: Node } {
    if (degree(root, history.tree) <= 2) return { history, root };
    // The current "root" is unrooted (degree 3): all its neighbours are children.  Split the edge to
    // the first neighbour with a fresh identity-copy node ρ, which becomes the true binary root.
    const nbrs = Children(root, history.tree, root);
    const x = nbrs[0];
    const rho = Math.max(...GetTreeNodes(history.tree)) + 1;
    const Lx = history.seqLen.get(x) ?? 0;
    const aRootX = history.pairwise.get(root, x);
    if (aRootX === undefined) throw new Error(`insertBinaryRoot: no alignment on edge (${root},${x})`);
    const B = history.branchLength.get(makeBranchKey(root, x)) ?? 1;
    // SplitBranch(l=root, m=ρ, n=x): edge (root,x) → (root,ρ)+(ρ,x); ρ ≡ x (identity split).
    // BOTH new branches must carry STRICTLY POSITIVE length: the Mode-2 node ages are derived by
    // depth (t_ρ = max over children of t_child + B_child), so a zero-length branch would let ρ
    // coincide in age with a child ⇒ a zero-duration branch ⇒ clockRate = 0/0 = NaN in the warm-start
    // (and NaN Jacobians in the node-height / up-down moves).  Split the original length in half with a
    // small floor; the alignment split stays lossless (a(root,ρ)=a(root,x), a(ρ,x)=identity).
    const half = Math.max(B / 2, 1e-3);
    const newHistory = SplitBranch(root, rho, x, history, half, half, Lx, aRootX, identityAlignment(Lx), `Root${rho}`);
    return { history: newHistory, root: rho };
}
