/**
 * Distance measures and MCMC diagnostics for mixing analysis.
 *
 * Distance/divergence measures:
 *   - Robinson-Foulds distance between tree topologies
 *   - Normalized alignment distance (sum-of-pairs)
 *   - Branch length distance (L2 norm)
 *   - Ancestral accuracy (fraction of matching ancestral residues)
 *
 * MCMC diagnostics:
 *   - Effective sample size (ESS) via initial positive sequence estimator
 *   - Gelman-Rubin R-hat for convergence across chains
 *   - Autocorrelation function
 */

import { Node, Tree, BranchKey, BranchLengthMap, GetTreeNodes, Leaves, parseBranch, makeBranchKey, postorderTraversal } from './tree';
import { History, BuildMSA } from './history';
import { NodeNameMap } from './msa';
import { Real } from './mathutil';
import { MSAColumn } from './msa';

// ============================================================
// Tree distance: Robinson-Foulds
// ============================================================

/**
 * Compute the bipartition set for a tree rooted at `root`.
 *
 * Each internal branch induces a bipartition of the leaf set.
 * We represent each partition as a sorted string of the smaller side's leaf names.
 */
export function bipartitions(tree: Tree, root: Node, nodeToName: Map<Node, string>): Set<string> {
    const nodes = GetTreeNodes(tree);
    const allLeaves = new Set<Node>();
    for (const n of nodes) {
        let deg = 0;
        for (const bk of tree) {
            const [u, v] = parseBranch(bk);
            if (u === n || v === n) deg++;
        }
        if (deg <= 1) allLeaves.add(n);
    }

    // Build adjacency and orient as parent->children from root via BFS
    const adj = new Map<Node, Node[]>();
    for (const n of nodes) adj.set(n, []);
    for (const bk of tree) {
        const [u, v] = parseBranch(bk);
        adj.get(u)!.push(v);
        adj.get(v)!.push(u);
    }
    const childrenMap = new Map<Node, Node[]>();
    for (const n of nodes) childrenMap.set(n, []);
    const visited = new Set<Node>();
    const queue: Node[] = [root];
    visited.add(root);
    while (queue.length > 0) {
        const n = queue.shift()!;
        for (const nbr of adj.get(n) || []) {
            if (!visited.has(nbr)) {
                visited.add(nbr);
                childrenMap.get(n)!.push(nbr);
                queue.push(nbr);
            }
        }
    }

    // Postorder to compute descendant leaf names
    const descLeafNames = new Map<Node, Set<string>>();
    function postorder(n: Node): Set<string> {
        const ch = childrenMap.get(n) || [];
        if (ch.length === 0) {
            const name = nodeToName.get(n) || String(n);
            const s = new Set<string>([name]);
            descLeafNames.set(n, s);
            return s;
        }
        const s = new Set<string>();
        for (const c of ch) {
            for (const name of postorder(c)) s.add(name);
        }
        descLeafNames.set(n, s);
        return s;
    }
    postorder(root);

    const allLeafNames = Array.from(allLeaves)
        .map(n => nodeToName.get(n) || String(n))
        .sort();
    const totalLeaves = allLeafNames.length;

    const result = new Set<string>();
    for (const n of nodes) {
        if (n === root) continue;
        const dl = descLeafNames.get(n);
        if (!dl || dl.size === 0 || dl.size === totalLeaves) continue;
        // Canonical representation: the smaller side, with a deterministic
        // lexicographic tie-break for BALANCED splits (size == totalLeaves/2).
        // Without the tie-break, a balanced split {a,b}|{c,d} is stored as the
        // clade's own side — so one child yields "a|b" and its sibling yields
        // "c|d" for the SAME unrooted split, making the split-set rooting-
        // dependent.  That silently broke RF distance / split frequencies /
        // ASDSF on even-leaf trees (the same unrooted topology got different
        // keys under different rootings).  Tie-break by lex-min side fixes it.
        const own = Array.from(dl).sort();
        const half = totalLeaves - dl.size;
        let side: string[];
        if (dl.size < half) side = own;
        else if (dl.size > half) side = allLeafNames.filter(name => !dl.has(name));
        else {
            const comp = allLeafNames.filter(name => !dl.has(name));
            side = own.join('|') <= comp.join('|') ? own : comp;
        }
        result.add(side.join('|'));
    }

    return result;
}

/**
 * Robinson-Foulds distance: symmetric difference of bipartition sets.
 *
 * Uses node names (from History.nodeName) to match leaves across trees.
 *
 * @param t1 First tree
 * @param root1 Root of first tree
 * @param names1 Node-to-name mapping for first tree
 * @param t2 Second tree
 * @param root2 Root of second tree
 * @param names2 Node-to-name mapping for second tree
 * @returns Number of bipartitions in one tree but not the other
 */
export function robinsonFouldsDistance(
    t1: Tree, root1: Node, names1: Map<Node, string>,
    t2: Tree, root2: Node, names2: Map<Node, string>
): number {
    const bp1 = bipartitions(t1, root1, names1);
    const bp2 = bipartitions(t2, root2, names2);
    let diff = 0;
    for (const b of bp1) if (!bp2.has(b)) diff++;
    for (const b of bp2) if (!bp1.has(b)) diff++;
    return diff;
}

/**
 * Normalized alignment distance between two histories.
 *
 * Computes sum-of-pairs distance: for each pair of leaf sequences,
 * counts positions where aligned/unaligned status differs, normalized
 * by the total number of alignment positions.
 *
 * @param h1 First history
 * @param h2 Second history
 * @returns Distance in [0, 1]
 */
export function alignmentDistance(h1: History, h2: History): number {
    const msa1 = BuildMSA(h1);
    const msa2 = BuildMSA(h2);

    // Get leaf nodes (nodes with sequences)
    const leaves = Array.from(h1.seqs.keys()).sort((a, b) => a - b);
    if (leaves.length < 2) return 0;

    // For each pair of leaves, extract their pairwise alignment from the MSA
    // as a set of aligned position pairs
    let totalPairs = 0;
    let diffPairs = 0;

    for (let i = 0; i < leaves.length; i++) {
        for (let j = i + 1; j < leaves.length; j++) {
            const a = leaves[i];
            const b = leaves[j];

            // Extract aligned pairs from MSA1
            const pairs1 = extractAlignedPairs(msa1, a, b);
            // Extract aligned pairs from MSA2
            const pairs2 = extractAlignedPairs(msa2, a, b);

            // Symmetric difference
            const union = new Set([...pairs1, ...pairs2]);
            const intersection = new Set([...pairs1].filter(p => pairs2.has(p)));
            totalPairs += union.size;
            diffPairs += union.size - intersection.size;
        }
    }

    return totalPairs === 0 ? 0 : diffPairs / totalPairs;
}

/** Extract set of aligned position pairs (1-indexed) for two nodes from an MSA */
function extractAlignedPairs(
    msa: ReturnType<typeof BuildMSA>,
    a: Node, b: Node
): Set<string> {
    const pairs = new Set<string>();
    let posA = 0, posB = 0;
    for (const col of msa) {
        const hasA = col.has(a);
        const hasB = col.has(b);
        if (hasA) posA++;
        if (hasB) posB++;
        if (hasA && hasB) {
            pairs.add(`${posA},${posB}`);
        }
    }
    return pairs;
}

/**
 * Branch length distance: L2 norm of branch-length differences.
 *
 * Compares corresponding branches (matched by their canonical key).
 * Branches present in only one tree contribute their full length squared.
 *
 * @param h1 First history
 * @param h2 Second history
 * @returns L2 distance
 */
export function branchLengthDistance(h1: History, h2: History): number {
    const allBranches = new Set<BranchKey>();
    for (const bk of h1.branchLength.keys()) allBranches.add(bk);
    for (const bk of h2.branchLength.keys()) allBranches.add(bk);

    let sumSq = 0;
    for (const bk of allBranches) {
        const l1 = h1.branchLength.get(bk) || 0;
        const l2 = h2.branchLength.get(bk) || 0;
        sumSq += (l1 - l2) * (l1 - l2);
    }
    return Math.sqrt(sumSq);
}

/**
 * Ancestral accuracy: fraction of matching ancestral residues.
 *
 * Compares sequences at internal (non-leaf) nodes that exist in both histories.
 * Each position is scored as match (1) or mismatch (0).
 *
 * @param h1 First history (reference)
 * @param h2 Second history (prediction)
 * @returns Accuracy in [0, 1], or 1 if no comparable positions exist
 */
export function ancestralAccuracy(h1: History, h2: History): number {
    const leaves1 = new Set(h1.seqs.keys());
    let matches = 0;
    let total = 0;

    for (const [node, len1] of h1.seqLen.entries()) {
        if (leaves1.has(node)) continue; // Skip leaf nodes
        const len2 = h2.seqLen.get(node);
        if (len2 === undefined) continue; // Node doesn't exist in h2
        // Compare sequence lengths (ancestral sequences may not be stored)
        const seq1 = h1.seqs.get(node);
        const seq2 = h2.seqs.get(node);
        if (!seq1 || !seq2) continue;
        const minLen = Math.min(seq1.length, seq2.length);
        for (let i = 0; i < minLen; i++) {
            if (seq1[i] === seq2[i]) matches++;
            total++;
        }
        // Count length differences as mismatches
        total += Math.abs(seq1.length - seq2.length);
    }

    return total === 0 ? 1 : matches / total;
}

// ============================================================
// MCMC diagnostics
// ============================================================

/**
 * Compute autocorrelation function for a time series.
 *
 * @param samples Array of scalar samples
 * @param maxLag Maximum lag to compute (default: samples.length - 1)
 * @returns Array of autocorrelation values for lags 0..maxLag
 */
export function autocorrelation(samples: number[], maxLag?: number): number[] {
    const n = samples.length;
    if (n < 2) return [1];

    const effectiveMaxLag = maxLag !== undefined ? Math.min(maxLag, n - 1) : n - 1;
    const mean = samples.reduce((s, x) => s + x, 0) / n;
    const variance = samples.reduce((s, x) => s + (x - mean) * (x - mean), 0) / n;

    if (variance === 0) return Array(effectiveMaxLag + 1).fill(1);

    const result: number[] = [];
    for (let lag = 0; lag <= effectiveMaxLag; lag++) {
        let sum = 0;
        for (let i = 0; i < n - lag; i++) {
            sum += (samples[i] - mean) * (samples[i + lag] - mean);
        }
        result.push(sum / (n * variance));
    }
    return result;
}

/**
 * Effective sample size via initial positive sequence estimator.
 *
 * Uses the method from Geyer (1992): sum consecutive pairs of autocorrelations
 * while their sum remains positive.
 *
 * @param samples Array of scalar samples
 * @returns Estimated effective sample size
 */
export function effectiveSampleSize(samples: number[]): number {
    const n = samples.length;
    if (n < 4) return n;

    const acf = autocorrelation(samples, Math.floor(n / 2));

    // Initial positive sequence estimator (Geyer 1992)
    // Sum pairs of consecutive autocorrelations: (rho_2k + rho_{2k+1})
    // Stop when the sum becomes negative
    let tau = -1 + 2 * acf[0]; // Start with -1 + 2*rho(0) = -1 + 2 = 1
    for (let k = 1; k + 1 < acf.length; k += 2) {
        const pairSum = acf[k] + acf[k + 1];
        if (pairSum <= 0) break;
        tau += 2 * pairSum;
    }

    return Math.max(1, n / tau);
}

/**
 * Gelman-Rubin R-hat convergence diagnostic.
 *
 * Compares within-chain and between-chain variance. Values near 1 indicate
 * convergence; values >> 1 indicate the chains haven't mixed.
 *
 * @param chains Array of chains, each an array of scalar samples
 * @returns R-hat value (should be close to 1 for converged chains)
 */
export function rHat(chains: number[][]): number {
    const m = chains.length;
    if (m < 2) return NaN;

    const n = Math.min(...chains.map(c => c.length));
    if (n < 2) return NaN;

    // Truncate all chains to the same length
    const truncated = chains.map(c => c.slice(0, n));

    // Chain means
    const chainMeans = truncated.map(c => c.reduce((s, x) => s + x, 0) / n);
    // Overall mean
    const overallMean = chainMeans.reduce((s, x) => s + x, 0) / m;

    // Between-chain variance B
    const B = (n / (m - 1)) * chainMeans.reduce((s, mu) =>
        s + (mu - overallMean) * (mu - overallMean), 0);

    // Within-chain variance W
    const chainVars = truncated.map((c, i) => {
        const mu = chainMeans[i];
        return c.reduce((s, x) => s + (x - mu) * (x - mu), 0) / (n - 1);
    });
    const W = chainVars.reduce((s, v) => s + v, 0) / m;

    if (W === 0) return 1; // All chains are constant

    // Pooled variance estimate
    const varHat = ((n - 1) / n) * W + (1 / n) * B;

    return Math.sqrt(varHat / W);
}

// ============================================================
// Split-frequency diagnostics
// ============================================================

/**
 * Extract the bipartition set from a history as a Set of canonical split strings.
 * Exported so it can be used to build per-sample split indicators.
 */
export function historySplits(history: History): Set<string> {
    const root = Math.max(...Array.from(GetTreeNodes(history.tree)));
    return bipartitions(history.tree, root, history.nodeName.nodeToName);
}

/**
 * Compute per-split frequencies across a set of sampled histories.
 *
 * @param samples Array of histories (e.g. thinned MCMC samples)
 * @returns Map from canonical split string to frequency in [0, 1]
 */
export function splitFrequencies(samples: History[]): Map<string, number> {
    const counts = new Map<string, number>();
    for (const h of samples) {
        for (const split of historySplits(h)) {
            counts.set(split, (counts.get(split) || 0) + 1);
        }
    }
    const freq = new Map<string, number>();
    for (const [split, count] of counts) {
        freq.set(split, count / samples.length);
    }
    return freq;
}

/**
 * Average Standard Deviation of Split Frequencies (ASDSF) across chains.
 *
 * For each bipartition observed in any chain, computes its frequency per chain,
 * then the standard deviation across chains. Returns the average of these
 * standard deviations. Values < 0.01 indicate good convergence (MrBayes convention).
 *
 * @param chains Array of chains, each an array of sampled histories
 * @returns ASDSF value (lower is better)
 */
export function averageStdDevSplitFrequencies(chains: History[][]): number {
    if (chains.length < 2) return NaN;

    // Compute per-chain split frequencies
    const chainFreqs = chains.map(c => splitFrequencies(c));

    // Collect all observed splits
    const allSplits = new Set<string>();
    for (const freq of chainFreqs) {
        for (const split of freq.keys()) allSplits.add(split);
    }

    if (allSplits.size === 0) return 0;

    // For each split, compute standard deviation across chains
    let totalStdDev = 0;
    for (const split of allSplits) {
        const freqs = chainFreqs.map(f => f.get(split) || 0);
        const mean = freqs.reduce((s, v) => s + v, 0) / freqs.length;
        const variance = freqs.reduce((s, v) => s + (v - mean) * (v - mean), 0) / freqs.length;
        totalStdDev += Math.sqrt(variance);
    }

    return totalStdDev / allSplits.size;
}

// ============================================================
// Per-parameter summary statistics
// ============================================================

/**
 * Extract tree height (sum of branch lengths on longest root-to-tip path)
 * from a history.
 */
export function treeHeight(history: History): number {
    const nodes = GetTreeNodes(history.tree);
    if (nodes.size === 0) return 0;
    const root = Math.max(...Array.from(nodes));

    // BFS from root, tracking cumulative distance
    const adj = new Map<Node, Array<{ neighbor: Node; length: number }>>();
    for (const n of nodes) adj.set(n, []);
    for (const bk of history.tree) {
        const [u, v] = parseBranch(bk);
        const len = history.branchLength.get(bk) || 0;
        adj.get(u)!.push({ neighbor: v, length: len });
        adj.get(v)!.push({ neighbor: u, length: len });
    }

    let maxDist = 0;
    const visited = new Set<Node>();
    const queue: Array<{ node: Node; dist: number }> = [{ node: root, dist: 0 }];
    visited.add(root);
    while (queue.length > 0) {
        const { node, dist } = queue.shift()!;
        maxDist = Math.max(maxDist, dist);
        for (const { neighbor, length } of adj.get(node) || []) {
            if (!visited.has(neighbor)) {
                visited.add(neighbor);
                queue.push({ node: neighbor, dist: dist + length });
            }
        }
    }
    return maxDist;
}

/**
 * Extract total tree length (sum of all branch lengths) from a history.
 */
export function totalTreeLength(history: History): number {
    // Sum in canonical (sorted BranchKey) order so the value depends only on the tree's CONTENT,
    // not on the Map's insertion order (which differs after a checkpoint round-trip, #39).
    let total = 0;
    const keys = Array.from(history.branchLength.keys()).sort((a, b) => a - b);
    for (const k of keys) total += history.branchLength.get(k)!;
    return total;
}

/**
 * Extract total alignment length (number of columns in the MSA) from a history.
 */
export function totalAlignmentLength(history: History): number {
    return BuildMSA(history).length;
}

/**
 * Compute ESS for multiple named summary statistics from a chain of histories.
 *
 * @param samples Array of sampled histories
 * @returns Map from statistic name to its ESS value
 */
export function perParameterESS(samples: History[]): Map<string, number> {
    if (samples.length < 4) {
        return new Map([
            ['treeHeight', samples.length],
            ['totalTreeLength', samples.length],
            ['alignmentLength', samples.length],
        ]);
    }

    const heights = samples.map(treeHeight);
    const lengths = samples.map(totalTreeLength);
    const alignLens = samples.map(totalAlignmentLength);

    const result = new Map<string, number>();
    result.set('treeHeight', effectiveSampleSize(heights));
    result.set('totalTreeLength', effectiveSampleSize(lengths));
    result.set('alignmentLength', effectiveSampleSize(alignLens));

    // Per-branch ESS: for branches that appear in all samples
    if (samples.length > 0) {
        const commonBranches = new Set(samples[0].branchLength.keys());
        for (const h of samples) {
            for (const bk of commonBranches) {
                if (!h.branchLength.has(bk)) commonBranches.delete(bk);
            }
        }
        for (const bk of commonBranches) {
            const branchTrace = samples.map(h => h.branchLength.get(bk)!);
            result.set(`branch_${bk}`, effectiveSampleSize(branchTrace));
        }
    }

    return result;
}

// ============================================================
// M1: upgraded convergence diagnostics
//   - Vats & Knudson 2021 R̂_L (lugsail batch means; single-chain-capable)
//   - Geweke 1992 sliding-window stationarity test
//   - auto burn-in detection
//   - distance-trace (alignment / topology) ESS
// Ref: Vats & Knudson, "Revisiting the Gelman–Rubin Diagnostic",
//      Statistical Science 36(4), 2021.  Geweke, "Evaluating the accuracy of
//      sampling-based approaches…", Bayesian Statistics 4, 1992.
// ============================================================

/**
 * Lugsail batch-means estimate of the asymptotic variance τ̂²_L of the sample
 * mean (the spectral density at frequency 0), pooled across `chains`.
 *
 * Vats & Knudson 2021 eq (5): τ̂²_L = 2·τ̂²_b − τ̂²_{b/3}, with the replicated
 * batch-means base τ̂²_b = (b / (a·m − 1)) · Σ_i Σ_k (Ȳ_ik − μ̂)²  (a batches of
 * size b per chain, Ȳ_ik the k-th batch mean of chain i, μ̂ the grand mean).
 * The lugsail combination of two batch sizes reduces the downward bias of plain
 * batch means.  `batchSize` defaults to ⌊√n⌋ (n = min chain length).  Works on a
 * single chain (m = 1).  Falls back to plain τ̂²_b if the lugsail value is
 * non-positive (can happen at small n).
 */
export function lugsailBatchMeansVariance(chains: number[][], batchSize?: number): number {
    const m = chains.length;
    if (m === 0) return NaN;
    const n = Math.min(...chains.map(c => c.length));
    if (n < 4) return NaN;
    const trunc = chains.map(c => c.slice(0, n));

    let grand = 0;
    for (const c of trunc) for (const x of c) grand += x;
    const muHat = grand / (m * n);

    // τ̂²_b for a given batch size b.
    const tauB = (b: number): number => {
        if (b < 1) return NaN;
        const a = Math.floor(n / b); // batches per chain
        if (a < 1) return NaN;
        let ss = 0;
        for (const c of trunc) {
            for (let k = 0; k < a; k++) {
                let bs = 0;
                for (let t = 0; t < b; t++) bs += c[k * b + t];
                const ybar = bs / b;
                ss += (ybar - muHat) * (ybar - muHat);
            }
        }
        const denom = a * m - 1;
        if (denom <= 0) return NaN;
        return (b / denom) * ss;
    };

    const b1 = Math.max(1, batchSize ?? Math.floor(Math.sqrt(n)));
    const b2 = Math.max(1, Math.floor(b1 / 3));
    const t1 = tauB(b1);
    const t2 = tauB(b2);
    const lug = 2 * t1 - t2;
    return Number.isFinite(lug) && lug > 0 ? lug : t1;
}

/** Within-chain sample variance averaged over chains (the classical W / s²). */
function pooledWithinVariance(chains: number[][], n: number): number {
    const m = chains.length;
    let W = 0;
    for (const c of chains) {
        const cc = c.slice(0, n);
        const mu = cc.reduce((s, x) => s + x, 0) / n;
        W += cc.reduce((s, x) => s + (x - mu) * (x - mu), 0) / (n - 1);
    }
    return W / m;
}

/**
 * Improved (Vats & Knudson 2021) Gelman–Rubin R̂_L.  Eq (7):
 *   R̂_L = √(σ̂²_L / s²),   σ̂²_L = ((n−1)/n)·s² + τ̂²_L / n
 *        = √( (n−1)/n + τ̂²_L / (n·s²) ),
 * where s² is the average within-chain sample variance and τ̂²_L the lugsail
 * batch-means asymptotic variance.  Unlike the classical {@link rHat} this (a)
 * accounts for within-chain autocorrelation and (b) is usable on a SINGLE chain.
 * Converged ⇒ ≈1; the paper's principled threshold is ≈1.01 (much tighter than
 * the classical 1.1).
 */
export function vatsKnudsonRHat(chains: number[][], batchSize?: number): number {
    const m = chains.length;
    if (m < 1) return NaN;
    const n = Math.min(...chains.map(c => c.length));
    if (n < 4) return NaN;
    const trunc = chains.map(c => c.slice(0, n));
    const s2 = pooledWithinVariance(trunc, n);
    if (s2 === 0) return 1;
    const tauL = lugsailBatchMeansVariance(trunc, batchSize);
    if (!Number.isFinite(tauL)) return NaN;
    return Math.sqrt(Math.max((n - 1) / n + tauL / (n * s2), 0));
}

/**
 * Effective sample size via the lugsail batch-means estimator (Vats & Knudson
 * 2021, from eq (12) R̂² ≈ 1 + m/ESS): ESS = m·n·s² / τ̂²_L.  Single-chain-capable
 * and autocorrelation-aware; complements the Geyer-1992 {@link effectiveSampleSize}.
 */
export function lugsailESS(chains: number[][], batchSize?: number): number {
    const m = chains.length;
    if (m < 1) return NaN;
    const n = Math.min(...chains.map(c => c.length));
    if (n < 4) return n * m;
    const trunc = chains.map(c => c.slice(0, n));
    const s2 = pooledWithinVariance(trunc, n);
    if (s2 === 0) return m * n;
    const tauL = lugsailBatchMeansVariance(trunc, batchSize);
    if (!Number.isFinite(tauL) || tauL <= 0) return m * n;
    return Math.max(1, (m * n * s2) / tauL);
}

/**
 * Geweke (1992) sliding-window stationarity z-statistic.  Compares the mean of
 * the first `fracA` of the trace (window A) to the mean of the last `fracB`
 * (window B), standardised by each window's spectral density at 0 (estimated by
 * the lugsail batch-means τ̂²):
 *   z = (x̄_A − x̄_B) / √( τ̂²_A/n_A + τ̂²_B/n_B ).
 * Under stationarity z ~ N(0,1); |z| > 2 flags the trace as not-yet-stationary.
 * Default windows are the first 10% vs the last 50% (Geweke's recommendation).
 */
export function geweke(samples: number[], fracA = 0.1, fracB = 0.5): { z: number; stationary: boolean } {
    const n = samples.length;
    const nA = Math.max(2, Math.floor(n * fracA));
    const nB = Math.max(2, Math.floor(n * fracB));
    if (n < 8 || nA + nB > n) return { z: NaN, stationary: true };
    const A = samples.slice(0, nA);
    const B = samples.slice(n - nB);
    const meanA = A.reduce((s, x) => s + x, 0) / nA;
    const meanB = B.reduce((s, x) => s + x, 0) / nB;
    const sA = lugsailBatchMeansVariance([A]);
    const sB = lugsailBatchMeansVariance([B]);
    const varA = Number.isFinite(sA) ? sA : 0;
    const varB = Number.isFinite(sB) ? sB : 0;
    const se = Math.sqrt(varA / nA + varB / nB);
    if (se === 0) return { z: 0, stationary: true };
    const z = (meanA - meanB) / se;
    return { z, stationary: Math.abs(z) < 2 };
}

/**
 * Auto burn-in: the smallest prefix to drop so the remaining trace passes the
 * Geweke stationarity test.  Scans candidate fractions 0, `step`, 2·`step`, …,
 * `maxFrac`; returns the first cut whose suffix is Geweke-stationary, else the
 * "drop first 10%" fallback (BEAST-style).  Opt-in at the runner via
 * `--auto-burn-in`.
 */
export function autoBurnIn(samples: number[], maxFrac = 0.5, step = 0.05):
    { burnIn: number; stationary: boolean; z: number } {
    const n = samples.length;
    for (let f = 0; f <= maxFrac + 1e-9; f += step) {
        const cut = Math.floor(n * f);
        const g = geweke(samples.slice(cut));
        if (g.stationary) return { burnIn: cut, stationary: true, z: g.z };
    }
    const fallback = Math.floor(n * 0.1);
    return { burnIn: fallback, stationary: false, z: geweke(samples.slice(fallback)).z };
}

/**
 * ESS of a trace under a symmetric-difference distance metric — the alignment-
 * or topology-trace ESS that scalar summaries can't capture for joint inference.
 * The lag-t autocorrelation is recovered from mean pairwise distances:
 *   ρ(t) = 1 − d̄(t) / d̄_∞,
 * where d̄(t) is the mean distance between samples t apart and d̄_∞ ≈ E[d(X,X')]
 * for independent X,X'.  (For a squared-error distance this is exactly the scalar
 * autocorrelation; for a discrete symmetric-difference metric it is the standard
 * tree/alignment-ESS estimator.)  d̄_∞ is estimated from the LARGE-LAG TAIL of
 * d̄(t) — where the autocorrelation has decayed so d̄(t)→d̄_∞ — which is
 * self-consistent with the numerator's sampling (a separate ½-trace-apart
 * estimate biased every ρ(t) and over-accumulated).  ESS = N/(1 + 2·Σ_{t≥1} ρ(t))
 * with the Geyer initial-positive-sequence truncation; costs bounded by `maxLag`
 * and a per-lag averaging `cap`.
 */
export function distanceTraceESS<T>(
    samples: T[],
    dist: (a: T, b: T) => number,
    opts?: { maxLag?: number; cap?: number },
): number {
    const N = samples.length;
    if (N < 8) return N;
    const maxLag = Math.max(2, Math.min(opts?.maxLag ?? Math.floor(N / 3), Math.floor(N / 2)));
    const cap = opts?.cap ?? 1000;

    // d̄(t): mean distance between samples t apart (strided to bound cost).
    const dt: number[] = new Array(maxLag + 1).fill(0);
    for (let t = 1; t <= maxLag; t++) {
        const stride = Math.max(1, Math.floor((N - t) / cap));
        let s = 0, c = 0;
        for (let i = 0; i + t < N; i += stride) { s += dist(samples[i], samples[i + t]); c++; }
        dt[t] = c > 0 ? s / c : 0;
    }
    // d̄_∞: mean of d̄(t) over the large-lag tail (autocorrelation ≈ decayed there).
    const tailStart = Math.max(1, Math.floor(maxLag * 0.5));
    let dInf = 0, dInfN = 0;
    for (let t = tailStart; t <= maxLag; t++) { dInf += dt[t]; dInfN++; }
    dInf = dInfN > 0 ? dInf / dInfN : dt[maxLag];
    if (dInf <= 0) return N; // no detectable variation

    // ρ(t) = 1 − d̄(t)/d̄_∞; Geyer initial positive sequence.
    let sumRho = 0;
    for (let k = 1; k + 1 <= maxLag; k += 2) {
        const pair = (1 - dt[k] / dInf) + (1 - dt[k + 1] / dInf);
        if (pair <= 0) break;
        sumRho += pair;
    }
    return Math.max(1, Math.min(N, N / (1 + 2 * sumRho)));
}

/** Alignment-trace ESS — {@link distanceTraceESS} under {@link alignmentDistance}. */
export function alignmentTraceESS(samples: History[], opts?: { maxLag?: number; cap?: number }): number {
    return distanceTraceESS(samples, alignmentDistance, opts);
}

/** Robinson–Foulds (symmetric bipartition difference) between two histories' trees. */
function rfDistance(h1: History, h2: History): number {
    const s1 = historySplits(h1), s2 = historySplits(h2);
    let d = 0;
    for (const b of s1) if (!s2.has(b)) d++;
    for (const b of s2) if (!s1.has(b)) d++;
    return d;
}

/** Topology-trace ESS — {@link distanceTraceESS} under the Robinson–Foulds metric. */
export function topologyTraceESS(samples: History[], opts?: { maxLag?: number; cap?: number }): number {
    return distanceTraceESS(samples, rfDistance, opts);
}

/** Number of DISTINCT unrooted topologies in a sample set, deduped by the
 *  canonical Robinson–Foulds split set.  `1` ⇒ the topology never moved. */
export function distinctTopologyCount(samples: History[]): number {
    const keys = new Set<string>();
    for (const h of samples) keys.add(Array.from(historySplits(h)).sort().join(';'));
    return keys.size;
}

/** Degeneracy-guarded topology-trace ESS.
 *
 *  A chain that visits a SINGLE topology has a constant RF-distance trace
 *  (zero variance), for which {@link distanceTraceESS} returns `N` — so a
 *  *frozen* tree masquerades as "perfectly converged" (`ess === nSamples`).
 *  This wrapper surfaces that: `frozen` is true when ≤1 distinct topology was
 *  visited, and then the numeric `ess` is **meaningless** (the topology
 *  carried no information; it did not mix — the high value is an artifact, not
 *  convergence).  When `frozen` is false the topology genuinely varied and
 *  `ess` is the real effective sample size of the RF trace.
 *
 *  Use this — NOT the bare {@link topologyTraceESS} — wherever a human reads a
 *  "topology converged" signal.  Measured on the 10× BAliBASE traces, per-
 *  family topology mixing was bimodal: either single-digit ESS (genuine slow
 *  mixing) or `ess === nSamples` (frozen) — never healthily mixing; see
 *  `doc/findings/balibase-5method-10x-2026-06-14.md`. */
export function topologyTraceESSGuarded(
    samples: History[], opts?: { maxLag?: number; cap?: number },
): { ess: number; distinct: number; frozen: boolean } {
    const distinct = distinctTopologyCount(samples);
    return { ess: topologyTraceESS(samples, opts), distinct, frozen: distinct <= 1 };
}

/** Number of DISTINCT alignments in a sample set, deduped by the full homology
 *  structure (the set of aligned residue pairs over all leaf pairs — the identity
 *  {@link alignmentDistance} measures).  `1` ⇒ the alignment never moved (e.g. an
 *  ungapped family), for which {@link alignmentTraceESS} returns the
 *  zero-variation artifact `N`, not convergence. */
export function distinctAlignmentCount(samples: History[]): number {
    const keys = new Set<string>();
    for (const h of samples) {
        const msa = BuildMSA(h);
        const leaves = Array.from(h.seqs.keys()).sort((a, b) => a - b);
        const parts: string[] = [];
        for (let i = 0; i < leaves.length; i++)
            for (let j = i + 1; j < leaves.length; j++)
                parts.push(`${leaves[i]},${leaves[j]}:`
                    + Array.from(extractAlignedPairs(msa, leaves[i], leaves[j])).sort().join('|'));
        keys.add(parts.join(';'));
    }
    return keys.size;
}

/** Cheap windowed alignment + topology trace-ESS for the #71-mixed adapter's
 *  bottleneck group multiplier.  Returns trace-ESS values IDENTICAL to
 *  {@link alignmentTraceESS} / {@link topologyTraceESS} (same per-pair distances,
 *  same {@link distanceTraceESS} estimator) — but each history's structure
 *  SIGNATURE is precomputed ONCE, O(W) `BuildMSA`/`historySplits`, instead of
 *  rebuilt inside every one of the O(W·maxLag) pairwise distance evaluations the
 *  naive path pays (measured ≈ 8 s/call on a 200-window at protein scale, which
 *  dominated the mixed-objective run wall-time).  Each distance over signatures is
 *  then a set symmetric-difference: the alignment metric matches
 *  {@link alignmentDistance} exactly (per-leaf-pair `"a,b:posA,posB"` keys keep
 *  the global Jaccard ratio decomposed per pair) and the topology metric matches
 *  the Robinson–Foulds split symmetric difference.
 *
 *  Each ESS is `+Infinity` when its quantity is FROZEN in the window (≤1 distinct
 *  signature — a strong-mode topology OR a static/ungapped alignment), so the
 *  caller's `1/ESS` bottleneck weight is 0 there (don't chase an immovable mode). */
/** Per-history STRUCTURE signatures for a window: the topology bipartition set (the
 *  {@link historySplits} split strings) and the alignment aligned-pair set (per-leaf-pair
 *  `"a,b:posA,posB"` keys, whose Jaccard symmetric difference equals
 *  {@link alignmentDistance}).  Extracted from {@link windowedStructureESS} so the neural
 *  reward path ({@link import('./nn-reward')}) reuses the IDENTICAL signature construction;
 *  the ESS path's outputs are bit-preserved (pinned by a golden windowedStructureESS test).
 *  Note this covers 2 of the reward's 3 components — the branch-length term is NOT a set
 *  signature and is computed separately in nn-reward.ts (`branchLengthDistance`). */
export function buildStructureSignatures(win: History[]): { topoSig: Set<string>[]; alnSig: Set<string>[] } {
    const topoSig: Set<string>[] = win.map(historySplits);
    const alnSig: Set<string>[] = win.map((h) => {
        const msa = BuildMSA(h);
        const leaves = Array.from(h.seqs.keys()).sort((a, b) => a - b);
        const s = new Set<string>();
        for (let i = 0; i < leaves.length; i++)
            for (let j = i + 1; j < leaves.length; j++)
                for (const p of extractAlignedPairs(msa, leaves[i], leaves[j]))
                    s.add(`${leaves[i]},${leaves[j]}:${p}`);
        return s;
    });
    return { topoSig, alnSig };
}

export function windowedStructureESS(
    win: History[],
    opts?: { maxLag?: number; cap?: number },
): { alignESS: number; topoESS: number } {
    if (win.length < 8) return { alignESS: Infinity, topoESS: Infinity };
    const { topoSig, alnSig } = buildStructureSignatures(win);
    const distinct = (sigs: Set<string>[]) => {
        const keys = new Set<string>();
        for (const s of sigs) keys.add(Array.from(s).sort().join(';'));
        return keys.size;
    };
    const inter = (a: Set<string>, b: Set<string>) => {
        const [small, big] = a.size <= b.size ? [a, b] : [b, a];
        let c = 0; for (const x of small) if (big.has(x)) c++; return c;
    };
    // Jaccard symmetric difference (== alignmentDistance) and RF split symdiff.
    const alnDist = (a: Set<string>, b: Set<string>) => {
        const it = inter(a, b); const uni = a.size + b.size - it;
        return uni === 0 ? 0 : (uni - it) / uni;
    };
    const topoDist = (a: Set<string>, b: Set<string>) => a.size + b.size - 2 * inter(a, b);
    return {
        alignESS: distinct(alnSig) <= 1 ? Infinity : distanceTraceESS(alnSig, alnDist, opts),
        topoESS: distinct(topoSig) <= 1 ? Infinity : distanceTraceESS(topoSig, topoDist, opts),
    };
}

/** Mixed alignment+topology trace ESS for a hands-free stop that is robust to
 *  EITHER quantity being frozen (a strong-mode topology, or an ungapped/static
 *  alignment): the MIN of the per-quantity trace ESSs, taken ONLY over the
 *  quantities that actually VARIED (≥2 distinct values).  A frozen quantity is
 *  EXCLUDED — its constant trace would otherwise report the artifact value `N`
 *  (see {@link distanceTraceESS}, the `dInf<=0` branch) and falsely satisfy a
 *  target.  So neither degenerate regime can hang the stop, while a chain that
 *  mixes both waits for the slower of the two.  Returns `NaN` when BOTH are
 *  frozen (no mixing to certify ⇒ the run stops on iterations/wall instead). */
export function mixedTraceESS(samples: History[], opts?: { maxLag?: number; cap?: number }): number {
    if (samples.length < 8) return samples.length;
    const parts: number[] = [];
    if (distinctAlignmentCount(samples) > 1) parts.push(alignmentTraceESS(samples, opts));
    if (distinctTopologyCount(samples) > 1) parts.push(topologyTraceESS(samples, opts));
    return parts.length ? Math.min(...parts) : NaN;
}

/** The ESS metric a hands-free `targetESS` stop tracks. */
export type ESSMetric = 'logL' | 'alignment' | 'topology' | 'mixed';

/** Outcome of {@link traceStopESS} — the quantities a hands-free ESS stop reads. */
export interface TraceStopESS {
    /** lugsail ESS of the post-burn-in logL trace (0 if too few records). */
    essLL: number;
    /** alignment-trace ESS of the post-burn-in histories (NaN if not computed). */
    essAlignment: number;
    /** topology-trace ESS of the post-burn-in histories (NaN if not computed). */
    essTopology: number;
    /** The ESS the chosen `metric` tracks for the stop decision.  NaN ⇒ not yet
     *  certifiable (too few records, no recorded histories, or — for 'topology' —
     *  a frozen single-topology trace whose RF-ESS is the zero-variance artifact). */
    essTarget: number;
    /** Vats–Knudson R̂ of the post-burn-in logL trace (NaN if too few). */
    rHatLL: number;
    /** Record-index burn-in cut from {@link autoBurnIn} (bounded to leave ≥8 records). */
    burnIn: number;
    /** Number of post-burn-in logL records. */
    postBurnIn: number;
}

/**
 * Compute the ESS-stop decision quantities for a thinned trace, exactly as the
 * single-chain hands-free stop does.  Factored out of `runMCMC` so the replica
 * runner's cold-chain stop uses identical logic (auto-burn-in cut, lugsail logL
 * ESS, maxLag-bounded alignment/topology trace ESS, and the frozen-topology
 * guard).
 *
 * `logLThinned` is the thinned log-likelihood trace; `sampledHistories` are the
 * thinned histories parallel to it (empty/undefined when histories were not
 * recorded — then alignment/topology/mixed ESS stay NaN and only 'logL' can
 * certify a stop).  `alsoComputeAlignment` forces the alignment ESS even when the
 * metric does not track it (the single-chain path computes it for the live
 * diagnostic display).
 */
export function traceStopESS(
    logLThinned: number[],
    sampledHistories: History[] | undefined,
    metric: ESSMetric,
    opts?: { maxLag?: number; alsoComputeAlignment?: boolean },
): TraceStopESS {
    const maxLag = opts?.maxLag ?? 200;
    const ab = autoBurnIn(logLThinned);
    const cut = Math.min(ab.burnIn, Math.max(0, logLThinned.length - 8));
    const post = logLThinned.slice(cut);
    const essLL = post.length >= 8 ? lugsailESS([post]) : 0;
    const rHatLL = post.length >= 8 ? vatsKnudsonRHat([post]) : NaN;
    const histPost = sampledHistories ? sampledHistories.slice(cut) : [];
    const enough = histPost.length >= 8;
    // Alignment ESS is the established cost; topology ESS is O(N²) RF-distance, so
    // only pay it when the stop actually tracks it (topology/mixed).
    const needAln = metric === 'alignment' || metric === 'mixed' || !!opts?.alsoComputeAlignment;
    const needTopo = metric === 'topology' || metric === 'mixed';
    let essAlignment = NaN, essTopology = NaN;
    if (needAln && enough) essAlignment = alignmentTraceESS(histPost, { maxLag });
    if (needTopo && enough) essTopology = topologyTraceESS(histPost, { maxLag });
    let essTarget: number;
    if (metric === 'alignment') essTarget = essAlignment;
    else if (metric === 'topology') {
        // A frozen single-topology trace has a constant RF trace whose ESS is the
        // artifact value N — NOT convergence — so it must NOT satisfy the target.
        essTarget = (enough && distinctTopologyCount(histPost) <= 1) ? NaN : essTopology;
    } else if (metric === 'mixed') {
        essTarget = enough ? mixedTraceESS(histPost, { maxLag }) : NaN;
    } else essTarget = essLL;
    return { essLL, essAlignment, essTopology, essTarget, rHatLL, burnIn: cut, postBurnIn: post.length };
}

/** Per-scalar convergence summary (the "R̂ + ESS in the trace header" of M1). */
export interface ScalarConvergence {
    n: number;            // samples per chain (min across chains)
    chains: number;
    rHatClassical: number; // Gelman–Rubin 1992 (NaN for a single chain)
    rHatVK: number;        // Vats & Knudson 2021 (single-chain-capable)
    essGeyer: number;      // Geyer 1992, summed over chains
    essLugsail: number;    // Vats & Knudson 2021, combined
    geweke: { z: number; stationary: boolean };  // first chain
    autoBurnIn: number;    // suggested burn-in (first chain)
}

/**
 * Per-scalar convergence report for an MCMC trace — one entry per scalar, each a
 * set of per-chain traces.  Aggregates the classical + Vats–Knudson R̂, the Geyer
 * + lugsail ESS, and the first chain's Geweke / auto-burn-in.  Pure over the
 * trace (no runner coupling); a runner / CLI / experiment harness calls it on the
 * scalar traces it already collects (e.g. `{ logLikelihood: [...chains] }`) and
 * prints the result, and M3 reads ESS for its ESS_LL/sec figure of merit.
 */
export function convergenceReport(
    chainsByScalar: Record<string, number[][]>,
): Record<string, ScalarConvergence> {
    const out: Record<string, ScalarConvergence> = {};
    for (const [name, chains] of Object.entries(chainsByScalar)) {
        if (chains.length === 0 || chains[0].length === 0) continue;
        out[name] = {
            n: Math.min(...chains.map(c => c.length)),
            chains: chains.length,
            rHatClassical: chains.length >= 2 ? rHat(chains) : NaN,
            rHatVK: vatsKnudsonRHat(chains),
            essGeyer: chains.reduce((s, c) => s + effectiveSampleSize(c), 0),
            essLugsail: lugsailESS(chains),
            geweke: geweke(chains[0]),
            autoBurnIn: autoBurnIn(chains[0]).burnIn,
        };
    }
    return out;
}
