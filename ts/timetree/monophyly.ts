/**
 * F3.3 monophyly constraint (Extension I, `\secref{pluggableattach}` / `\eqref{eq:monophyly}`).
 *
 * A constraint names a taxon (leaf) set and requires it to remain a clade.  Two enforcement
 * seams, both correct; used together:
 *
 *  1. **Support restriction (the `\secref{pluggableattach}` mechanism, good mixing):** an
 *     `attachmentPolicy.candidateFilter` threaded into the DB-exact regraft kernel
 *     (`reattachMTM`) that drops any regraft candidate whose graft would break a required
 *     clade.  Applied IDENTICALLY to the forward and reverse candidate sets, so detailed
 *     balance is preserved automatically (the support-restriction lemma) — the constraint
 *     never enters a finite Hastings ratio.
 *  2. **Accept-step backstop (correctness for any other topology path + a startup guard):**
 *     `isValidHistory` force-rejects a proposed history that breaks a clade.
 *
 * The candidate filter's predicate {@link graftKeepsClades} is correct BY CONSTRUCTION: it
 * builds the (collapsed) candidate tree — the contracted tree with the pruned subtree grafted
 * back as a single super-leaf carrying its leaf set — and tests {@link isMonophyletic}
 * directly, rather than a laminar shortcut that is easy to get subtly (and silently) wrong.
 */
import { Tree, Node, BranchKey, makeBranchKey, degree, GetTreeNodes, Descendants, isMonophyletic } from '../tree';
import { History } from '../history';
import { ChainState, StateSlot, LogTargetTerm } from '../priors';
import { Real, RandomNumberGenerator } from '../mathutil';

/** A user-specified clade constraint: a set of taxon (leaf) NAMES required monophyletic. */
export interface CladeConstraint {
    name?: string;
    taxa: string[];
}

/** Resolve taxon names → leaf Node ids against a history's name map (leaf ids are fixed for
 *  a run, so the caller may cache).  Throws if a named taxon is not a leaf of the tree. */
export function resolveClades(clades: CladeConstraint[], history: History): Set<Node>[] {
    const nameToNode = history.nodeName?.nameToNode;
    if (nameToNode === undefined) throw new Error('monophyly: history has no node-name map');
    return clades.map((c) => {
        const s = new Set<Node>();
        for (const t of c.taxa) {
            const nd = nameToNode.get(t);
            if (nd === undefined) throw new Error(`monophyly: taxon '${t}' not found in tree (constraint '${c.name ?? '?'}')`);
            if (degree(nd, history.tree) !== 1) throw new Error(`monophyly: taxon '${t}' is not a leaf`);
            s.add(nd);
        }
        return s;
    });
}

/** All required clades are monophyletic in `history` (rooted at `root`). */
export function allCladesMonophyletic(cladeNodeSets: Set<Node>[], tree: Tree, root: Node): boolean {
    for (const c of cladeNodeSets) if (!isMonophyletic(c, tree, root)) return false;
    return true;
}

/**
 * Would grafting the pruned subtree (rooted at `x`, carrying leaf set `xLeaves`) onto the
 * candidate `edge` of the contracted tree keep EVERY required clade monophyletic?
 *
 * Correct by construction: builds the collapsed candidate tree (the contracted tree + the
 * grafted-back single super-leaf `x`) and tests each clade with `x`'s members collapsed to the
 * single node `x`.  Valid because a required clade `C` and the pruned leaf set `X` are laminar
 * (`C⊆X`, `X⊆C`, or disjoint — both are clades of the current valid state): `C⊆X` collapses to
 * the singleton `{x}` (always a clade ⇒ always feasible, correct since a sub-clade of the moved
 * subtree is preserved); the other cases test exactly whether `C` is reconstituted as a clade.
 *
 * @param contracted  the contracted tree (pruned subtree + attachment node removed).
 * @param root        the tree root (present in `contracted`).
 * @param x           the pruned subtree root (grafted as a single super-leaf).
 * @param xLeaves     the leaves of the pruned subtree.
 * @param edge        `{ parent, child }` — the candidate attachment edge of `contracted`.
 * @param cladeNodeSets  required clades as leaf-node sets.
 */
export function graftKeepsClades(
    contracted: Tree, root: Node, x: Node, xLeaves: Set<Node>,
    edge: { parent: Node; child: Node }, cladeNodeSets: Set<Node>[],
): boolean {
    if (cladeNodeSets.length === 0) return true;
    const { parent: l, child: n } = edge;
    // Collapsed candidate tree: split (l,n) with the attachment node — reuse `x`'s parent slot
    // by introducing a fresh node id above max, call it `j`; attach `x` (a super-leaf) to it.
    let maxId = x;
    for (const nd of GetTreeNodes(contracted)) if (nd > maxId) maxId = nd;
    const j = maxId + 1;
    const cand: Tree = new Set<BranchKey>(contracted);
    cand.delete(makeBranchKey(l, n));
    cand.add(makeBranchKey(l, j));
    cand.add(makeBranchKey(j, n));
    cand.add(makeBranchKey(j, x));   // x is a degree-1 super-leaf in `cand`
    for (const C of cladeNodeSets) {
        // Collapse C's members that lie in the pruned subtree to the single super-leaf x.
        let anyInX = false, allInX = true;
        const Ccollapsed = new Set<Node>();
        for (const m of C) {
            if (xLeaves.has(m)) { anyInX = true; }
            else { Ccollapsed.add(m); allInX = false; }
        }
        if (allInX) continue;                       // C ⊆ X: preserved inside the moved subtree ⇒ feasible
        if (anyInX) Ccollapsed.add(x);              // X ⊂ C: x stands in for C's pruned members
        if (!isMonophyletic(Ccollapsed, cand, root)) return false;
    }
    return true;
}

/** The leaves of the subtree rooted at `x` when the branch `(anc, x)` is cut (x's side). */
export function prunedLeafSet(x: Node, anc: Node, tree: Tree): Set<Node> {
    const out = new Set<Node>();
    for (const d of Descendants(x, tree, anc)) if (degree(d, tree) === 1) out.add(d);
    return out;
}

/**
 * A monophyly-constraint term (F3.3).  Density-free (`logProb → 0`); enforces the clades via
 * the `attachmentPolicy.candidateFilter` support restriction + the `isValidHistory` backstop.
 * Not a genealogy-prior owner.  `providesTimeCalibration` is left false (a bare monophyly
 * constraint does not fix the time scale; a node-age calibration on the same clade — a later
 * F3.3 increment — does).
 */
export function monophylyConstraintTerm(opts: { clades: CladeConstraint[] }): LogTargetTerm {
    if (opts.clades.length === 0) throw new Error('monophylyConstraintTerm: no clades given');
    // Resolution is cached on first use (leaf ids are fixed for a run).
    let resolved: Set<Node>[] | null = null;
    const resolveOn = (history: History): Set<Node>[] => (resolved ??= resolveClades(opts.clades, history));

    const rootOf = (history: History): Node => {
        // A monophyly predicate is rooted; use the deterministic max-id root (matching the
        // rest of the kernel's Mode-1 rooting) unless a dated root is available in extra.
        let mx = -1;
        for (const nd of GetTreeNodes(history.tree)) if (nd > mx) mx = nd;
        return mx;
    };

    return {
        name: 'monophyly',
        stateSchema: [],
        requiredConstraints: {},
        operators: [],
        sampleInitial: (_rng: RandomNumberGenerator): Map<string, StateSlot> => new Map<string, StateSlot>(),
        logProb: (_state: ChainState): Real => 0,
        isValidHistory: (history: History): { ok: boolean; reason?: string } => {
            const clades = resolveOn(history);
            const root = rootOf(history);
            for (const c of clades) {
                if (!isMonophyletic(c, history.tree, root)) {
                    return { ok: false, reason: 'monophyly constraint violated' };
                }
            }
            return { ok: true };
        },
        // Support-restriction hook consumed by reattachMTM (Extension I): drop regraft
        // candidates that would break a required clade.  See graftKeepsClades.
        attachmentPolicy: {
            requiredClades: () => resolved ?? opts.clades.map(() => new Set<Node>()),
            resolveClades: resolveOn,
            graftKeepsClades,
            prunedLeafSet,
        },
    } as LogTargetTerm;
}
