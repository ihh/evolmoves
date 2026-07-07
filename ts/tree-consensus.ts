/**
 * Posterior tree summary: the maximum-clade-credibility (MCC) tree.
 *
 * Postprocessing of an MCMC posterior sample of histories into a single
 * reportable tree with per-branch confidence — the back-end counterpart of the
 * MEA alignment consensus in `consensus.ts`.  See `doc/tex/main.tex`
 * §"Summarising the posterior sample".
 *
 * The MCC tree is the *sampled* topology maximising the product of its clades'
 * marginal posterior probabilities (= sum of their log-supports); it is a real
 * draw from the chain (fully resolved, internally consistent), not a synthetic
 * consensus that can contain unsupported resolutions.  Cite Heled & Bouckaert
 * (2013) for the summary-tree objective and Margush & McMorris (1981) for the
 * clade-support (majority-rule) construction.
 *
 * Clades are ROOTED (the leaf-set descended from each node), rooted at the
 * maximum node id — the same convention as `diagnostics.historySplits` — which
 * is the TKF92 ancestral root under the project's node numbering.  Support is
 * the fraction of sampled trees containing the clade.
 */
import { Util } from './mathutil';
import { History } from './history';
import { Node, Tree, GetTreeNodes, parseBranch, makeBranchKey } from './tree';

/** Posterior summary of one internal clade in the reported tree. */
export interface CladeStats {
    /** Posterior probability of the clade (per-branch support), in [0, 1]. */
    support: number;
    /** Posterior mean of the subtending branch length, over samples containing the clade. */
    blMean: number;
    /** Posterior median subtending branch length. */
    blMedian: number;
    /** 2.5 percentile of the subtending branch length (lower 95% CI). */
    blLo: number;
    /** 97.5 percentile of the subtending branch length (upper 95% CI). */
    blHi: number;
    /** Number of samples containing the clade. */
    count: number;
}

/** Result of MCC decoding. */
export interface ConsensusTreeResult {
    /** The selected sampled history (the MCC tree). */
    best: History;
    /** Σ log P(clade) over the internal clades of `best` (the clade-credibility score). */
    score: number;
    /** Every internal clade observed in the sample → posterior probability. */
    cladeSupport: Map<string, number>;
    /** Internal node of `best` → its support + branch-length posterior summary. */
    bestCladeStats: Map<Node, CladeStats>;
    /** Rooted Newick of `best` with `[&prob=…,length_mean=…]` clade annotations
     *  (FigTree/TreeAnnotator extended-Newick form). */
    rootedNewick: string;
}

/** Rooted decomposition of one history's tree (parent/children, descendant
 *  leaf-set per node, canonical clade key, and subtending branch length). */
interface Rooted {
    root: Node;
    children: Map<Node, Node[]>;
    cladeKey: Map<Node, string>;   // node → canonical clade string (sorted leaf names, '|'-joined)
    isLeaf: Map<Node, boolean>;
    branchAbove: Map<Node, number>; // node → length of edge (parent, node); root absent
    name: (n: Node) => string;
}

function buildRooted(h: History): Rooted {
    const nodes = Array.from(GetTreeNodes(h.tree));
    if (nodes.length === 0) throw new Error('buildRooted: empty tree');
    const root = Math.max(...nodes); // same root convention as diagnostics.historySplits
    const name = (n: Node) => h.nodeName.nodeToName.get(n) ?? String(n);

    const adj = new Map<Node, Node[]>();
    for (const n of nodes) adj.set(n, []);
    for (const bk of h.tree) { const [u, v] = parseBranch(bk); adj.get(u)!.push(v); adj.get(v)!.push(u); }

    const children = new Map<Node, Node[]>();
    const parent = new Map<Node, Node>();
    for (const n of nodes) children.set(n, []);
    const seen = new Set<Node>([root]);
    const queue: Node[] = [root];
    while (queue.length > 0) {
        const n = queue.shift()!;
        for (const m of adj.get(n)!) if (!seen.has(m)) { seen.add(m); parent.set(m, n); children.get(n)!.push(m); queue.push(m); }
    }

    const cladeKey = new Map<Node, string>();
    const isLeaf = new Map<Node, boolean>();
    function post(n: Node): string[] {
        const ch = children.get(n)!;
        if (ch.length === 0) { isLeaf.set(n, true); const s = [name(n)]; cladeKey.set(n, s[0]); return s; }
        isLeaf.set(n, false);
        const acc: string[] = [];
        for (const c of ch) acc.push(...post(c));
        acc.sort();
        cladeKey.set(n, acc.join('|'));
        return acc;
    }
    post(root);

    const branchAbove = new Map<Node, number>();
    for (const n of nodes) {
        if (n === root) continue;
        const p = parent.get(n)!;
        branchAbove.set(n, h.branchLength.get(makeBranchKey(p, n)) ?? 0);
    }
    return { root, children, cladeKey, isLeaf, branchAbove, name };
}

/** Internal (non-root, non-leaf) clades of one rooted decomposition. */
function* internalClades(r: Rooted): Generator<Node> {
    for (const [n, leaf] of r.isLeaf) if (!leaf && n !== r.root) yield n;
}

/** Posterior probability of each internal clade across the sample set.
 *  Clade → fraction of trees that contain it. */
export function cladePosteriors(samples: History[]): Map<string, number> {
    if (samples.length === 0) return new Map();
    const counts = new Map<string, number>();
    for (const h of samples) {
        const r = buildRooted(h);
        for (const n of internalClades(r)) {
            const k = r.cladeKey.get(n)!;
            counts.set(k, (counts.get(k) ?? 0) + 1); // a clade occurs at most once per tree
        }
    }
    const freq = new Map<string, number>();
    for (const [k, c] of counts) freq.set(k, c / samples.length);
    return freq;
}

function summarizeSorted(xs: number[]): { mean: number; median: number; lo: number; hi: number } {
    const n = xs.length;
    if (n === 0) return { mean: 0, median: 0, lo: 0, hi: 0 };
    const mean = xs.reduce((a, b) => a + b, 0) / n;
    const q = (p: number) => xs[Math.min(n - 1, Math.max(0, Math.floor(p * (n - 1) + 0.5)))];
    return { mean, median: q(0.5), lo: q(0.025), hi: q(0.975) };
}

/** Rooted Newick of `best` with `[&prob,length_mean]` annotations on internal clades. */
function annotatedNewick(r: Rooted, stats: Map<Node, CladeStats>): string {
    const fmt = (x: number) => Number(x.toFixed(6)).toString();
    function emit(n: Node): string {
        const ch = r.children.get(n)!;
        let s: string;
        if (ch.length === 0) {
            s = r.name(n);
        } else {
            s = '(' + ch.map(emit).join(',') + ')';
            const st = stats.get(n);
            if (st) s += `[&prob=${Number(st.support.toFixed(4))},length_mean=${fmt(st.blMean)}]`;
        }
        if (n !== r.root) s += `:${fmt(r.branchAbove.get(n)!)}`;
        return s;
    }
    return emit(r.root) + ';';
}

/**
 * Maximum-clade-credibility tree of a posterior sample.
 *
 * @param samples Thinned posterior histories (assumed to share a leaf set).
 * @returns the MCC history + per-clade support + branch-length summaries +
 *          an annotated rooted Newick.
 */
export function maxCladeCredibilityTree(samples: History[]): ConsensusTreeResult {
    if (samples.length === 0) throw new Error('maxCladeCredibilityTree: empty sample');
    const rooted = samples.map(buildRooted);

    // Clade support + per-clade branch-length pools, in one pass.
    const counts = new Map<string, number>();
    const blByClade = new Map<string, number[]>();
    for (const r of rooted) {
        for (const n of internalClades(r)) {
            const k = r.cladeKey.get(n)!;
            counts.set(k, (counts.get(k) ?? 0) + 1);
            (blByClade.get(k) ?? blByClade.set(k, []).get(k)!).push(r.branchAbove.get(n)!);
        }
    }
    const N = samples.length;
    const support = new Map<string, number>();
    for (const [k, c] of counts) support.set(k, c / N);

    // Score each sampled topology by Σ log P(clade); a clade of a sampled tree is
    // always present in that tree, so its support ≥ 1/N > 0 (log finite).
    let bestI = 0, bestScore = -Infinity;
    for (let i = 0; i < rooted.length; i++) {
        let s = 0;
        for (const n of internalClades(rooted[i])) s += Util.log(support.get(rooted[i].cladeKey.get(n)!)!);
        if (s > bestScore) { bestScore = s; bestI = i; }
    }
    const bestR = rooted[bestI];

    const bestCladeStats = new Map<Node, CladeStats>();
    for (const n of internalClades(bestR)) {
        const k = bestR.cladeKey.get(n)!;
        const bls = (blByClade.get(k) ?? []).slice().sort((a, b) => a - b);
        const { mean, median, lo, hi } = summarizeSorted(bls);
        bestCladeStats.set(n, { support: support.get(k)!, blMean: mean, blMedian: median, blLo: lo, blHi: hi, count: bls.length });
    }

    return {
        best: samples[bestI],
        score: bestScore,
        cladeSupport: support,
        bestCladeStats,
        rootedNewick: annotatedNewick(bestR, bestCladeStats),
    };
}

/** A clade-support TSV (one row per internal clade of the MCC tree), sorted by
 *  descending support.  Columns: support, n, blMean, blMedian, bl95Lo, bl95Hi, leaves. */
export function cladeSupportTSV(result: ConsensusTreeResult): string {
    const r = buildRooted(result.best);
    const rows: { support: number; line: string }[] = [];
    for (const [n, st] of result.bestCladeStats) {
        const leaves = r.cladeKey.get(n)!.split('|').join(',');
        rows.push({
            support: st.support,
            line: [st.support.toFixed(4), st.count, st.blMean.toFixed(6), st.blMedian.toFixed(6),
                st.blLo.toFixed(6), st.blHi.toFixed(6), leaves].join('\t'),
        });
    }
    rows.sort((a, b) => b.support - a.support);
    return 'support\tn\tblMean\tblMedian\tbl95Lo\tbl95Hi\tleaves\n' + rows.map(r => r.line).join('\n') + '\n';
}
