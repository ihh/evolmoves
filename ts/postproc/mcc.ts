/**
 * F4.1 — Maximum-clade-credibility (MCC) tree post-processing.
 *
 * TreeAnnotator-equivalent.  Given a posterior sample of trees, find
 * the single sampled tree that maximises the product (equivalently:
 * sum of logs) of its clade posterior probabilities.  Annotate each
 * internal clade with its posterior support, then emit a Newick string
 * with BEAST `[&prob=…]` metadata that FigTree and TreeAnnotator
 * recognise.
 *
 * Algorithm (Drummond & Rambaut 2007, "BEAST: Bayesian evolutionary
 * analysis by sampling trees", BMC Evol. Biol. 7:214):
 *
 *   1. For each sampled tree, extract its set of bipartitions (clades).
 *      A clade is the descendant-leaf set of an internal node,
 *      canonicalised to its smaller side (so a clade equals its complement).
 *   2. Across the posterior, count occurrences of each clade.  Divide by
 *      sample size N to get cladeProb[clade] ∈ [0, 1].
 *   3. For each sampled tree, score = Σ_{clade ∈ tree} log(cladeProb[clade]).
 *      The MCC tree is the one maximising this score.  (We score in
 *      log-space to avoid product underflow on large trees.)
 *   4. Emit the chosen tree as Newick, attaching `[&prob=…]` after each
 *      internal node label.
 *
 * This deliberately does not interpolate between sampled trees —
 * TreeAnnotator's default is the same.  An alternative (the
 * "majority-rule" tree built from > 50% posterior clades, possibly
 * not a sampled tree) is left to a future implementation.
 */

import { Util } from '../mathutil';
import { Tree, Node, BranchLengthMap, parseBranch, treeToNewick } from '../tree';
import { bipartitions } from '../diagnostics';

/** Restrict bipartitions to non-trivial internal clades (size ≥ 2 and
 *  ≤ totalLeaves − 2).  The shared `bipartitions` helper in
 *  `diagnostics.ts` retains trivial leaf clades (size 1) and their
 *  complements (size N−1); those are useless for MCC scoring because
 *  every tree contains them, so they trivially count as posterior 1.0
 *  and would dominate the cladeProbs map. */
function nonTrivialBipartitions(t: Tree, root: Node, names: Map<Node, string>): Set<string> {
    const raw = bipartitions(t, root, names);
    const out = new Set<string>();
    for (const c of raw) {
        const size = c.split('|').length;
        if (size <= 1) continue;
        out.add(c);
    }
    return out;
}

export interface PosteriorTree {
    tree: Tree;
    branchLengths: BranchLengthMap;
    /** Map from internal-node id to (e.g.) `anc_3`.  Leaf names must be the
     *  same string across samples (they identify leaves across trees). */
    nodeNames: Map<Node, string>;
}

export interface MCCResult {
    /** The chosen tree (one of the samples). */
    tree: Tree;
    branchLengths: BranchLengthMap;
    nodeNames: Map<Node, string>;
    /** Index of the chosen tree in the input array. */
    sampleIndex: number;
    /** Log-product of clade posterior probabilities for the chosen tree. */
    logScore: number;
    /** Posterior probability of each clade, keyed by canonical clade string. */
    cladeProbs: Map<string, number>;
    /** Per-node posterior probability (for internal nodes of the chosen tree). */
    nodeProbs: Map<Node, number>;
}

/** Find the rooted-tree root via the project convention: the node with
 *  the largest id (matches `Math.max(...nodeIds)`). */
function findRoot(tree: Tree): Node {
    let root = -1;
    for (const b of tree) {
        const [lo, hi] = parseBranch(b);
        if (lo > root) root = lo;
        if (hi > root) root = hi;
    }
    return root as Node;
}

/** Extract, for each *internal* (non-root, non-leaf) node, its descendant-leaf
 *  set canonicalised the same way as `bipartitions` does (so node→clade map
 *  is consistent with the across-tree clade frequency counts). */
function cladesByNode(t: Tree, root: Node, names: Map<Node, string>): Map<Node, string> {
    // We need both the node→clade label AND the canonical string used by
    // the cross-tree counter (= the smaller side of the bipartition).
    // We reuse the same logic as `bipartitions` to ensure consistency.
    const allLeaves = new Set<Node>();
    const childrenMap = new Map<Node, Node[]>();
    const visited = new Set<Node>([root]);
    childrenMap.set(root, []);
    const queue: Node[] = [root];
    const nodes = new Set<Node>([root]);
    while (queue.length > 0) {
        const n = queue.shift()!;
        const nbrs: Node[] = [];
        for (const b of t) {
            const [lo, hi] = parseBranch(b);
            if (lo === n) nbrs.push(hi as Node);
            else if (hi === n) nbrs.push(lo as Node);
        }
        for (const nbr of nbrs) {
            if (!visited.has(nbr)) {
                visited.add(nbr);
                childrenMap.set(nbr, []);
                childrenMap.get(n)!.push(nbr);
                nodes.add(nbr);
                queue.push(nbr);
            }
        }
    }
    // Identify leaves (no children)
    for (const n of nodes) if ((childrenMap.get(n) || []).length === 0) allLeaves.add(n);
    // Postorder: descendant leaf names per node
    const desc = new Map<Node, Set<string>>();
    function go(n: Node): Set<string> {
        const ch = childrenMap.get(n) || [];
        if (ch.length === 0) {
            const s = new Set<string>([names.get(n) || String(n)]);
            desc.set(n, s);
            return s;
        }
        const s = new Set<string>();
        for (const c of ch) for (const x of go(c)) s.add(x);
        desc.set(n, s);
        return s;
    }
    go(root);
    const allLeafNames = Array.from(allLeaves)
        .map(n => names.get(n) || String(n))
        .sort();
    const out = new Map<Node, string>();
    for (const n of nodes) {
        if (n === root) continue;
        const dl = desc.get(n);
        if (!dl || dl.size === 0 || dl.size === allLeafNames.length) continue;
        if (dl.size === 1) continue;   // leaf-only clades are uninformative
        const side = dl.size <= allLeafNames.length / 2
            ? Array.from(dl).sort()
            : allLeafNames.filter(name => !dl.has(name));
        out.set(n, side.join('|'));
    }
    return out;
}

/**
 * Compute the maximum-clade-credibility tree from a list of posterior
 * samples.  All samples must share the same leaf-name set; internal-node
 * ids may differ across samples (each tree's internal nodes get their
 * own integer ids).
 */
export function maximumCladeCredibility(samples: PosteriorTree[]): MCCResult {
    if (samples.length === 0) {
        throw new Error('maximumCladeCredibility: empty sample list');
    }
    // 1. Count clade occurrences across the posterior.
    const cladeCounts = new Map<string, number>();
    for (const s of samples) {
        const root = findRoot(s.tree);
        const clades = nonTrivialBipartitions(s.tree, root, s.nodeNames);
        for (const c of clades) {
            cladeCounts.set(c, (cladeCounts.get(c) || 0) + 1);
        }
    }
    const N = samples.length;
    const cladeProbs = new Map<string, number>();
    for (const [c, n] of cladeCounts) cladeProbs.set(c, n / N);

    // 2. Score each sampled tree.
    let bestIdx = 0;
    let bestScore = -Infinity;
    for (let i = 0; i < samples.length; i++) {
        const root = findRoot(samples[i].tree);
        const clades = bipartitions(samples[i].tree, root, samples[i].nodeNames);
        let score = 0;
        for (const c of clades) {
            const p = cladeProbs.get(c) ?? 0;
            if (p <= 0) { score = -Infinity; break; }
            score += Util.log(p);
        }
        if (score > bestScore) {
            bestScore = score;
            bestIdx = i;
        }
    }

    // 3. Per-node posteriors for the chosen tree (for `[&prob=…]` annotation).
    const chosen = samples[bestIdx];
    const root = findRoot(chosen.tree);
    const nodeToClade = cladesByNode(chosen.tree, root, chosen.nodeNames);
    const nodeProbs = new Map<Node, number>();
    for (const [n, c] of nodeToClade) {
        nodeProbs.set(n, cladeProbs.get(c) ?? 0);
    }

    return {
        tree: chosen.tree,
        branchLengths: chosen.branchLengths,
        nodeNames: chosen.nodeNames,
        sampleIndex: bestIdx,
        logScore: bestScore,
        cladeProbs,
        nodeProbs,
    };
}

/**
 * Render an MCC result as a Newick string with BEAST `[&prob=…]`
 * metadata after each internal node label.  FigTree and TreeAnnotator
 * recognise this annotation.
 */
export function mccToNewick(mcc: MCCResult): string {
    const root = findRoot(mcc.tree);
    // Build a name array indexed by node id; for internal nodes that have
    // posterior support, append `[&prob=…]` to the name so treeToNewick's
    // output carries the metadata.
    let maxId = root;
    for (const b of mcc.tree) {
        const [lo, hi] = parseBranch(b);
        if (lo > maxId) maxId = lo;
        if (hi > maxId) maxId = hi;
    }
    const nameArr: string[] = [];
    for (let n = 0; n <= maxId; n++) {
        const base = mcc.nodeNames.get(n) || `Node${n}`;
        const prob = mcc.nodeProbs.get(n);
        nameArr[n] = (prob === undefined)
            ? base
            : `${base}[&prob=${prob.toFixed(4)}]`;
    }
    return treeToNewick(mcc.tree, mcc.branchLengths, nameArr, root);
}
