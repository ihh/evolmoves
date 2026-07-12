/**
 * Axis-A move-type policy — ALPHABET-INDEPENDENT hand-crafted state features (the MLP alternative to the Mamba
 * MSA-embedding).  Every feature is a function of the history `x` ONLY (canonical ⇒ DB-clean), and independent of
 * the residue alphabet, so a policy trained on one protein family/tree transfers to others.
 *
 * Two feature kinds (Ian, 2026-07-11):
 *  - SCALAR — one number for the whole history (raw count / MSA-wide stat).
 *  - DISTRIBUTIONAL — one number PER element of an ensemble (leaves / internals / columns / branches / node×col),
 *    summarised by FOUR moments: mean, variance, skewness (3rd standardised), excess kurtosis (4th standardised − 3).
 *
 * The four "expected events per branch" rates (substitutions, indel events, fragment extensions, fragment
 * terminations) are DIVIDED by branch length (⇒ per-unit-time rate, removing the trivial length dependence).
 * Endpoint identity is a [0,1] fraction and is NOT scaled.
 *
 * See `doc/plans/nn-movetype-policy.md`.  This module owns the extraction; the MLP head consumes the flat vector.
 */

/** The four central-moment summary of an ensemble: [mean, variance, skewness, excess kurtosis].  Guards: an
 *  empty ensemble ⇒ all zero; zero variance (or n<3 / n<4) ⇒ skew / excess-kurt = 0 (no shape information). */
export function fourMoments(xs: ArrayLike<number>): [number, number, number, number] {
    const n = xs.length;
    if (n === 0) return [0, 0, 0, 0];
    let mean = 0;
    for (let i = 0; i < n; i++) mean += xs[i];
    mean /= n;
    let m2 = 0, m3 = 0, m4 = 0;
    for (let i = 0; i < n; i++) {
        const d = xs[i] - mean;
        const d2 = d * d;
        m2 += d2; m3 += d2 * d; m4 += d2 * d2;
    }
    m2 /= n; m3 /= n; m4 /= n; // central moments
    const variance = m2;
    if (m2 <= 0 || n < 3) return [mean, variance, 0, 0];
    const sd = Math.sqrt(m2);
    const skew = m3 / (sd * sd * sd);
    const exKurt = n < 4 ? 0 : m4 / (m2 * m2) - 3;
    return [mean, variance, skew, exKurt];
}

/** Push the 4 moments of `xs` into `out` (the flat feature vector), in registry order. */
export function pushMoments(out: number[], xs: ArrayLike<number>): void {
    const [a, b, c, d] = fourMoments(xs);
    out.push(a, b, c, d);
}

// ---- pure tree-shape statistics (alphabet- and history-content-independent) ----

/** Colless imbalance index: `Σ_internal |L−R|` over internal nodes, where L/R are the leaf counts of the two
 *  child subtrees.  A shape statistic (0 = perfectly balanced); computed from an adjacency + a chosen root by a
 *  post-order leaf-count accumulation.  Unrooted trees: use the same deterministic max-id root the kernel uses. */
export function collessIndex(adj: Map<number, number[]>, root: number): number {
    let colless = 0;
    const leafCount = (node: number, parent: number): number => {
        const kids = (adj.get(node) ?? []).filter(c => c !== parent);
        if (kids.length === 0) return 1; // leaf
        const counts = kids.map(c => leafCount(c, node));
        if (counts.length === 2) colless += Math.abs(counts[0] - counts[1]);
        return counts.reduce((s, x) => s + x, 0);
    };
    leafCount(root, -1);
    return colless;
}

// ---- the 63-feature extractor -------------------------------------------------------------------

/** The ordered feature registry (documentation of the flat-vector layout).  56 distributional (×4 moments) + 7
 *  scalar = 63.  ⟨E⟩ marks features that need a Felsenstein/ancestral or Fitch pass (filled by the E-step layer). */
export const STATE_FEATURE_LAYOUT = [
    'D1 leaf-seqlen', 'D2 internal-seqlen', 'D3 ungapped-per-col', 'D4 branch-length',
    'D5⟨E⟩ ancestral-entropy', 'D6⟨E⟩ subs-per-branch/len', 'D7⟨E⟩ endpoint-identity', 'D8⟨E⟩ homoplasy-per-col',
    'D9 leaf-comp-entropy', 'D10⟨E⟩ logodds-per-col', 'D11 indel-events/len', 'D12 frag-ext/len', 'D13 frag-term/len',
    'D14⟨E⟩ subs-per-col',
    'S1 n-rows', 'S2 n-cols', 'S3⟨E⟩ n-invariant', 'S4⟨E⟩ n-informative', 'S5⟨E⟩ n-singleton', 'S6 tree-length', 'S7 colless',
] as const;
export const N_STATE_FEATURES = 63;

import type { History } from '../../history';
import { BuildMSA } from '../../history';
import { ColumnNodes, ColumnResidues } from '../../msa';
import { parseBranch, Children } from '../../tree';
import { TKF92Params, ComputeTKFProbs, buildTKF91CondMatrix } from '../../tkf';
import { precomputeFelsensteinParams, ColumnLogProb } from '../../felsenstein';
import { computeColumnNodeMarginals } from '../../felsenstein-marginals';

/**
 * Per-column Fitch small-parsimony pass (alphabet-independent, substitution-model-FREE): returns each column's
 * homoplasy (Fitch steps − (#distinct states − 1), the "extra" convergent/reversal events) plus the column-pattern
 * classification (invariant / parsimony-informative / singleton).  Absent leaves (gaps) carry the full state set
 * (missing data ⇒ no constraint); homoplasy/patterns are read off the PRESENT leaves.
 */
function fitchColumnStats(history: History, msa: ReturnType<typeof BuildMSA>, root: number): {
    homoplasy: number[]; nInvariant: number; nInformative: number; nSingleton: number;
} {
    // postorder over the tree from `root`.
    const post: number[] = []; const seen = new Set<number>();
    const dfs = (n: number, parent: number) => {
        seen.add(n);
        for (const c of Children(n, history.tree, root)) if (c !== parent) dfs(c, n);
        post.push(n);
    };
    dfs(root, -1);
    const isLeaf = (n: number) => Children(n, history.tree, root).length === 0;

    const homoplasy: number[] = []; let nInvariant = 0, nInformative = 0, nSingleton = 0;
    for (const col of msa) {
        const res = ColumnResidues(col, history.seqs); // Map<Node, SymIndex> for PRESENT nodes
        // Fitch state sets (as Sets of SymIndex); leaves = {residue} or full-set (absent); the "full set" is
        // represented as null (universal) so intersection with anything is that thing.
        const setOf = new Map<number, Set<number> | null>();
        let steps = 0;
        const distinct = new Set<number>(); const freq = new Map<number, number>();
        for (const [node, r] of res) { distinct.add(r); freq.set(r, (freq.get(r) ?? 0) + 1); }
        for (const n of post) {
            if (isLeaf(n)) { const r = res.get(n); setOf.set(n, r === undefined ? null : new Set([r])); continue; }
            const kids = Children(n, history.tree, root);
            let acc: Set<number> | null = null; let started = false;
            for (const c of kids) {
                const cs = setOf.get(c) ?? null;
                if (cs === null) continue;                 // missing ⇒ no constraint
                if (!started) { acc = new Set(cs); started = true; continue; }
                const inter = new Set<number>(); for (const x of acc!) if (cs.has(x)) inter.add(x);
                if (inter.size > 0) { acc = inter; } else { for (const x of cs) acc!.add(x); steps++; } // union ⇒ +1 step
            }
            setOf.set(n, started ? acc : null);
        }
        const nStates = distinct.size;
        homoplasy.push(Math.max(0, steps - Math.max(0, nStates - 1)));
        // pattern classification over present leaves.
        if (nStates <= 1) nInvariant++;
        else {
            let informative = 0; for (const c of freq.values()) if (c >= 2) informative++;
            if (informative >= 2) nInformative++; else nSingleton++;
        }
    }
    return { homoplasy, nInvariant, nInformative, nSingleton };
}

/** Shannon entropy (nats) of a residue count vector. */
function seqCompositionEntropy(seq: number[] | undefined): number {
    if (!seq || seq.length === 0) return 0;
    const counts = new Map<number, number>();
    for (const s of seq) counts.set(s, (counts.get(s) ?? 0) + 1);
    const n = seq.length; let h = 0;
    for (const c of counts.values()) { const p = c / n; h -= p * Math.log(p); }
    return h;
}

/**
 * Per-branch indel posterior expectations from the FIXED alignment path (no Forward–Backward needed):
 * walk the parent↔child pairwise state path, count self-loops `n'_aa` and total emitting transitions, then apply
 * the TKF92 closed forms (`body-tkf92.tex`):  `F_a = n'_aa·r/(r+(1−r)τ_aa)`, `F=Σ F_a`, `E = Σn'_ab − F`,
 * indel events = new I/D links = `Σ_a (n_{a,I}+n_{a,D})` with `n_ab = n'_ab − δ_ab F_a`.
 * `τ_aa` from the TKF91 conditional matrix at branch length `t`.  Returns rates (÷ t).
 */
function branchIndelRates(pairs: [number, number][], Lx: number, Ly: number, t: number, params: TKF92Params): { events: number; ext: number; term: number } {
    // Reconstruct the canonical M/I/D state sequence: matched pairs (sorted by x) = M; unmatched ancestor
    // positions = D, unmatched descendant positions = I; within a gap, deletions (D) before insertions (I).
    const path: number[] = []; // 1=M, 2=I, 3=D
    let ai = 0, dj = 0; // next unconsumed ancestor / descendant position
    const sorted = [...pairs].sort((p, q) => p[0] - q[0]);
    for (const [x, y] of sorted) {
        while (ai < x) { path.push(3); ai++; }       // ancestor-only ⇒ D
        while (dj < y) { path.push(2); dj++; }       // descendant-only ⇒ I
        path.push(1); ai = x + 1; dj = y + 1;         // matched ⇒ M
    }
    while (ai < Lx) { path.push(3); ai++; }
    while (dj < Ly) { path.push(2); dj++; }

    // Transition counts n'_ab over emitting states {M=1,I=2,D=3}.
    const nn = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]; // index by state−1
    for (let i = 1; i < path.length; i++) nn[path[i - 1] - 1][path[i] - 1]++;
    const nSelf = [nn[0][0], nn[1][1], nn[2][2]]; // n'_MM, n'_II, n'_DD

    const probs = ComputeTKFProbs(params, Math.max(t, 1e-9));
    const cond = buildTKF91CondMatrix(probs); // states [S,M,I,D,E]
    const tau = [cond[1][1], cond[2][2], cond[3][3]]; // τ_MM, τ_II, τ_DD
    const r = params.indel.r;
    let F = 0; const Fa = [0, 0, 0];
    for (let a = 0; a < 3; a++) { const denom = r + (1 - r) * tau[a]; Fa[a] = denom > 0 ? nSelf[a] * r / denom : 0; F += Fa[a]; }
    let totalTrans = 0; for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) totalTrans += nn[a][b];
    const E = totalTrans - F; // fragment terminations
    // indel events = new I/D links: Σ_a n_{a,I} + n_{a,D}, with self-loops de-extended.
    let events = 0;
    for (let a = 0; a < 3; a++) {
        const nI = nn[a][1] - (a === 1 ? Fa[1] : 0);
        const nD = nn[a][2] - (a === 2 ? Fa[2] : 0);
        events += nI + nD;
    }
    const tt = Math.max(t, 1e-9);
    return { events: events / tt, ext: F / tt, term: E / tt };
}

/**
 * Extract the full 63-feature vector (cheap + indel + Fitch + Felsenstein) for a history under `params`.  Every
 * feature is alphabet-independent and a canonical function of the history.  The Felsenstein pass (D5/6/7/10/14)
 * dominates cost (~a marginals pass); the rest is ~free.  Layout = {@link STATE_FEATURE_LAYOUT}.
 */
export function extractStateFeatures(history: History, params: TKF92Params): Float32Array {
    const nodes = new Set<number>();
    const deg = new Map<number, number>();
    for (const bk of history.tree) { const [a, b] = parseBranch(bk); nodes.add(a); nodes.add(b); deg.set(a, (deg.get(a) ?? 0) + 1); deg.set(b, (deg.get(b) ?? 0) + 1); }
    const isLeaf = (n: number) => (deg.get(n) ?? 0) === 1;

    // D1/D2: leaf vs internal sequence lengths.
    const leafLen: number[] = [], intLen: number[] = [];
    for (const n of nodes) { const L = history.seqLen.get(n) ?? 0; (isLeaf(n) ? leafLen : intLen).push(L); }

    // D3: ungapped rows per column; S2: n-cols.
    const msa = BuildMSA(history);
    const ungapped = msa.map(col => ColumnNodes(col).size);

    // D4: branch lengths; S6: total tree length.
    const brLen: number[] = [...history.branchLength.values()];
    const treeLen = brLen.reduce((s, x) => s + x, 0);

    // D9: per-leaf compositional entropy.
    const compEnt: number[] = [];
    for (const n of nodes) if (isLeaf(n)) compEnt.push(seqCompositionEntropy(history.seqs.get(n)));

    // D11/D12/D13: indel rates per branch.  Iterate the pairwise map directly (canonical min-node-first
    // orientation ⇒ x=pos-in-min-node, y=pos-in-max-node; a root-independent, deterministic path).
    const events: number[] = [], ext: number[] = [], term: number[] = [];
    for (const [bk, pa] of history.pairwise) {
        const [lo, hi] = parseBranch(bk);
        const t = history.branchLength.get(bk) ?? 0;
        const Lx = history.seqLen.get(lo) ?? 0, Ly = history.seqLen.get(hi) ?? 0;
        const rates = branchIndelRates(pa.getPairs(), Lx, Ly, t, params);
        events.push(rates.events); ext.push(rates.ext); term.push(rates.term);
    }

    // S7: Colless (adjacency + max-id root).
    const adj = new Map<number, number[]>();
    let root = -1;
    for (const bk of history.tree) { const [a, b] = parseBranch(bk); (adj.get(a) ?? adj.set(a, []).get(a)!).push(b); (adj.get(b) ?? adj.set(b, []).get(b)!).push(a); root = Math.max(root, a, b); }
    const colless = collessIndex(adj, root);

    // D8 + S3/S4/S5: Fitch parsimony (homoplasy per column + column-pattern counts).
    const fitch = fitchColumnStats(history, msa, root);

    // ---- Felsenstein pass (D5 ancestral entropy, D6 subs/branch, D7 endpoint identity, D10 log-odds, D14
    // subs/col).  ONE marginals pass: γ_v (log node-marginals) per column, normalised to p_v(x)=exp(γ_v[x]−Z)
    // via Z=ColumnLogProb.  Identity/substitutions use the product-of-marginals proxy Σ_x p_v(x)p_w(x) (ignores
    // the endpoint joint correlation — a fine alphabet-independent signal, not a likelihood).  Null model for the
    // log-odds = each present LEAF residue i.i.d. from the stationary π (prefels.logPi). ----
    const A = params.sub.getSize() - 1;
    const prefels = precomputeFelsensteinParams(params.sub, history.branchLength, history.tree, root);
    const logPi = prefels.logPi;
    const ancEntropy: number[] = [];                                   // D5, over (internal node × column)
    const logOdds: number[] = [];                                     // D10, over columns
    const subsPerCol: number[] = [];                                  // D14, over columns
    const brIdentSum = new Map<number, { s: number; n: number }>();   // per branch: Σ identity, #matched cols
    const brSubsSum = new Map<number, number>();                      // per branch: Σ (1−identity)
    for (const bk of history.tree) { brIdentSum.set(bk, { s: 0, n: 0 }); brSubsSum.set(bk, 0); }
    for (const col of msa) {
        const res = ColumnResidues(col, history.seqs);
        const Z = ColumnLogProb(res, col, history.tree, prefels, root);
        // null: iid stationary over present leaves.
        let nullLL = 0; let nUngap = 0;
        for (const [node, r] of res) { if (isLeaf(node)) { nullLL += logPi[r] ?? -20; nUngap++; } }
        if (nUngap > 0) logOdds.push((Z - nullLL) / nUngap);
        const gamma = computeColumnNodeMarginals(prefels, col, res, root, A);
        // normalised residue distributions p_v(x) for present nodes.
        const dist = new Map<number, number[]>();
        for (const [v, g] of gamma) { const p = new Array(A); for (let x = 0; x < A; x++) p[x] = Math.exp(g[x] - Z); dist.set(v, p); }
        // D5: ancestral entropy at each PRESENT internal node.
        for (const [v, p] of dist) { if (!isLeaf(v)) { let h = 0; for (let x = 0; x < A; x++) if (p[x] > 0) h -= p[x] * Math.log(p[x]); ancEntropy.push(h); } }
        // per-branch identity (both endpoints present) — product-of-marginals proxy.
        let colSubs = 0;
        for (const bk of history.tree) {
            const [u, w] = parseBranch(bk);
            const pu = dist.get(u), pw = dist.get(w);
            if (!pu || !pw) continue;
            let id = 0; for (let x = 0; x < A; x++) id += pu[x] * pw[x];
            const acc = brIdentSum.get(bk)!; acc.s += id; acc.n++;
            brSubsSum.set(bk, brSubsSum.get(bk)! + (1 - id)); colSubs += (1 - id);
        }
        subsPerCol.push(colSubs);
    }
    const endpointIdent: number[] = [];   // D7, over branches
    const subsPerBranch: number[] = [];   // D6, over branches (÷ length)
    for (const bk of history.tree) {
        const acc = brIdentSum.get(bk)!;
        endpointIdent.push(acc.n > 0 ? acc.s / acc.n : 0);
        const t = Math.max(history.branchLength.get(bk) ?? 0, 1e-9);
        subsPerBranch.push(brSubsSum.get(bk)! / t);
    }

    const out: number[] = [];
    pushMoments(out, leafLen);          // D1
    pushMoments(out, intLen);           // D2
    pushMoments(out, ungapped);         // D3
    pushMoments(out, brLen);            // D4
    pushMoments(out, ancEntropy);       // D5 ancestral entropy
    pushMoments(out, subsPerBranch);    // D6 subs/branch ÷ len
    pushMoments(out, endpointIdent);    // D7 endpoint identity
    pushMoments(out, fitch.homoplasy);  // D8 homoplasy
    pushMoments(out, compEnt);          // D9
    pushMoments(out, logOdds);          // D10 log-odds/ungapped
    pushMoments(out, events);           // D11
    pushMoments(out, ext);              // D12
    pushMoments(out, term);             // D13
    pushMoments(out, subsPerCol);       // D14 subs/col
    out.push(nodes.size);               // S1 n-rows
    out.push(msa.length);               // S2 n-cols
    out.push(fitch.nInvariant);         // S3 n-invariant
    out.push(fitch.nInformative);       // S4 n-informative
    out.push(fitch.nSingleton);         // S5 n-singleton
    out.push(treeLen);                  // S6
    out.push(colless);                  // S7
    return Float32Array.from(out);
}
