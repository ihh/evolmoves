/**
 * F3 time-valid attachment density (\secref{timevalidspr}) — the novel Mode-2
 * piece of the time-valid subtree-slide (Wilson–Balding).
 *
 * GROUNDWORK for F3 increment 6.  The full move is exactly \prunegraftalign
 * (\secref{prunegraftalign}) run under a TIME-VALID attachment proposal in place
 * of the Mode-1 uniform-offset attachment: all of PGA's auxiliary path sampling,
 * realignment, and path-lift Hastings terms (h1,h2,p1,p2) are reused verbatim;
 * only the attachment sub-proposal — and the one factor it contributes to the
 * acceptance ratio — changes.  This module provides that attachment density as a
 * pure, independently-tested function; wiring it into the augmented-MH kernel is
 * tracked in `doc/archive/f3-increment6-timevalid-spr-handoff.md`.
 *
 * Given the CONTRACTED tree T' (after pruning the subtree rooted at x at its
 * parent j and contracting i–j–k to i–k) with node ages {t_n}, a new parent m
 * for x is inserted on an edge (l,n) of T' (l the parent/older, n the child).
 * The age of m must lie ABOVE both its children (x and n) and BELOW its parent l,
 * so the window is (max(t_x, t_n), t_l), non-empty iff t_l > max(t_x, t_n).  The
 * set of such edges is B_valid; the proposal draws an edge uniformly from
 * B_valid, then t_m uniformly from its window — joint density
 *   1 / (|B_valid| · (t_l − max(t_x, t_n))).
 *
 * The Wilson–Balding root case (attach above the current root, unbounded age
 * drawn from an exponential) is intentionally NOT handled here — see the handoff
 * note for the matched forward/reverse treatment it needs.
 */
import { Tree, BranchKey, Node, makeBranchKey, GetTreeNodes, Parent } from '../tree';
import { Real , Util } from '../mathutil';

/** A valid attachment edge of the contracted tree, with the age window for the
 *  inserted node m. */
export interface TimeValidEdge {
    /** Canonical key of the (parent, child) edge. */
    edge: BranchKey;
    /** Parent (older) endpoint l. */
    parent: Node;
    /** Child (younger) endpoint n. */
    child: Node;
    /** Lower bound of the age window: max(xAge, t_child). */
    windowLo: Real;
    /** Upper bound of the age window: t_parent. */
    windowHi: Real;
    /** Window width windowHi − windowLo (strictly > 0 for valid edges). */
    width: Real;
}

/**
 * Enumerate the time-valid attachment edges of `tree` for a pruned subtree whose
 * root has age `xAge`: every non-root edge (parent l, child n) with
 * `t_l > max(xAge, t_n)` (a non-empty insertion window).
 *
 * @param tree       the contracted tree T' (after the prune).
 * @param nodeTimes  node ages of T'.
 * @param root       root of T'.
 * @param xAge       age of the pruned subtree's root x.
 */
export function timeValidEdges(
    tree: Tree, nodeTimes: Map<Node, Real>, root: Node, xAge: Real,
): TimeValidEdge[] {
    const out: TimeValidEdge[] = [];
    for (const n of GetTreeNodes(tree)) {
        if (n === root) continue;
        const p = Parent(n, tree, root);
        if (p === null) continue;
        const tP = nodeTimes.get(p);
        const tN = nodeTimes.get(n);
        if (tP === undefined || tN === undefined) {
            throw new Error(`timeValidEdges: missing age for edge (${p},${n})`);
        }
        const lo = Math.max(xAge, tN);
        if (tP > lo) {
            out.push({ edge: makeBranchKey(p, n), parent: p, child: n, windowLo: lo, windowHi: tP, width: tP - lo });
        }
    }
    // CANONICAL (sorted-edge) order: the dated reattach/slide moves rng-index this list
    // (`fwdSet[floor(rng·len)]` / `pickProportionalLog`), so its order must be a pure function
    // of tree CONTENT, not `GetTreeNodes` (Set) iteration order — otherwise a reconstruction of
    // the same tree in a different insertion order selects a different edge (2026-07-14 class).
    out.sort((a, b) => a.edge - b.edge);
    return out;
}

/**
 * Log-density of the time-valid attachment proposal having drawn the edge
 * `chosen` (and any age in its window): `−log(|edges| · chosen.width)`.  This is
 * the joint density of (edge, age) since the age is uniform on the window.  Used
 * for BOTH the forward draw and the reverse-move density (the Hastings
 * attachment factor is `reverseLogDensity − forwardLogDensity`).
 */
export function timeValidAttachmentLogDensity(edges: TimeValidEdge[], chosen: TimeValidEdge): Real {
    if (edges.length === 0 || !(chosen.width > 0)) return -Infinity;
    return -Util.log(edges.length) - Util.log(chosen.width);
}

/**
 * Sample a time-valid attachment: an edge uniformly from `edges`, then an age
 * uniformly from that edge's window.  Returns the chosen edge, the sampled age,
 * and the joint log-density.  Caller draws the created-branch rates from the
 * clock prior separately (the cancellation principle, \secref{timetreemoves}).
 */
export function sampleTimeValidAttachment(
    rng: () => Real, edges: TimeValidEdge[],
): { edge: TimeValidEdge; age: Real; logDensity: Real } {
    if (edges.length === 0) throw new Error('sampleTimeValidAttachment: empty valid-edge set');
    const e = edges[Math.floor(rng() * edges.length)];
    const age = e.windowLo + rng() * e.width;
    return { edge: e, age, logDensity: -Util.log(edges.length) - Util.log(e.width) };
}
