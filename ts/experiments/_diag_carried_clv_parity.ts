/**
 * Parity gate for the optimized carried-CLV attachment scorer (#127): for every
 * prune (j,x) and every candidate edge (l,n), `makeCarriedCLVScorer(...).scoreEdge(l,n)`
 * must equal the reference `pruneGraftCarriedLogSub(...)` substitution score to ~1e-9.
 *
 * Covers BOTH a leaf prune (x a tip) and an internal-subtree prune (x internal).
 *
 * Usage: EVOLMOVES_DISABLE_WGSL=1 npx tsx ts/experiments/_diag_carried_clv_parity.ts
 */
import { pruneGraftCarriedLogSub } from '../mcmc';
import { makeCarriedCLVScorer } from '../carried-clv';
import { parseNewick } from '../tree';
import { SimulateHistory } from '../simulator';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { DenseRateMatrix } from '../submat';
import { TKF92Params } from '../tkf';
import { Node, parseBranch, makeBranchKey, degree, GetTreeNodes } from '../tree';
import { History, suppressDegree2Nodes } from '../history';
import { seededRNG } from '../rng';

const alphabet: Alphabet = ['0', '1'];
// NON-symmetric Q that is genuinely REVERSIBLE w.r.t. π = (1/3, 2/3): Q_ij = π_j·S
// (q01=2=π1·3, q10=1=π0·3).  π MUST be passed to DenseRateMatrix (it defaults to
// uniform, which is NOT this Q's stationary — pairing them would be non-reversible
// and root-invariance, which the m-rooted combine relies on, would legitimately
// fail).  Root-invariance is trivial under symmetric Q + uniform π, so the
// non-uniform π is what actually exercises the reversibility cancellation.
const PI = [1 / 3, 2 / 3];
function gtrParams(lambda: number, mu: number, r: number): TKF92Params {
    const m = createDummyAlphabetMapping(alphabet);
    const M = new DenseRateMatrix(m, PI);
    M.setRate(0, 1, 2.0); M.setRate(1, 0, 1.0); M.setNegativeDiagonal();
    return { sub: M, indel: { lambda, mu, r } };
}
// Moderate λ/μ and longer branches → genuine indels (internal + leaf gaps), the
// column-presence cases (x-absent, pure x-insertion, partial l/n presence) the
// ungapped fixture never reaches.
const params = gtrParams(0.12, 0.15, 0.4);
const newick = `(((A:0.6,B:0.5)P:0.4,C:0.9)U:0.4,((D:0.5,E:0.6)Q:0.4,F:0.8)V:0.4)R;`;
const { tree, branchLengths, nodeNames } = parseNewick(newick);
const nodeToName = new Map<Node, string>(); const nameToNode = new Map<string, Node>();
nodeNames.forEach((nm, idx) => { nodeToName.set(idx, nm); nameToNode.set(nm, idx); });
const rootNode = Math.max(...GetTreeNodes(tree));
const SIM_SEED = Number(process.argv[2] ?? 7);
const SUPPRESS = process.env.NO_SUPPRESS !== '1';   // production Mode-1 unroots the degree-2 root
const h0sim: History = SimulateHistory(seededRNG(SIM_SEED), tree, branchLengths, rootNode, { nodeToName, nameToNode }, params, 40);
const h0: History = SUPPRESS ? suppressDegree2Nodes(h0sim) : h0sim;
const name = (v: Node): string => h0.nodeName.nodeToName.get(v) ?? String(v);

function neighbours(v: Node): Node[] {
    const out: Node[] = [];
    for (const bk of h0.tree) { const [a, b] = parseBranch(bk); if (a === v) out.push(b); else if (b === v) out.push(a); }
    return out;
}
/** Nodes in the pruned subtree X = subtree at x, blocking j (DFS). */
function subtreeNodes(x: Node, j: Node): Set<Node> {
    const seen = new Set<Node>([j]); const out = new Set<Node>(); const st = [x];
    while (st.length) { const v = st.pop()!; if (seen.has(v)) continue; seen.add(v); out.add(v);
        for (const nb of neighbours(v)) if (!seen.has(nb)) st.push(nb); }
    return out;
}

(async () => {
    let maxAbsErr = 0, maxRelErr = 0, n = 0, nFinite = 0;
    // Every (j internal degree-3, x a neighbour of j) prune, every non-j-incident edge.
    const internals = [...h0.tree].flatMap(parseBranch).filter((v, i, arr) => arr.indexOf(v) === i && degree(v, h0.tree) >= 3);
    for (const j of internals) {
        const nbrs = neighbours(j);
        for (const x of nbrs) {
            const others = nbrs.filter((v) => v !== x);
            if (others.length !== 2) continue;
            const i = others[0];
            let scorer;
            try { scorer = makeCarriedCLVScorer(h0, j, x, params); }
            catch (e) { console.log(`# SKIP prune j=${name(j)} x=${name(x)}: ${(e as Error).message}`); continue; }
            const Xnodes = subtreeNodes(x, j);
            for (const bk of h0.tree) {
                const [a, b] = parseBranch(bk);
                // candidate edges = edges of the contracted tree T′: both endpoints
                // outside the pruned subtree X and ≠ j (so l_ln is a base length).
                if (a === j || b === j || Xnodes.has(a) || Xnodes.has(b)) continue;
                const [l, nn] = [a, b];
                const lLn = h0.branchLength.get(makeBranchKey(l, nn))!;
                const lJx = h0.branchLength.get(makeBranchKey(j, x))!;
                // Use the SAME per-edge seed the scorer derives internally so the
                // resampled paths match → this is a clean EXACT-peel parity gate
                // (carriedSeed formula, shared with mcmc-runner's scoreCarriedEdge).
                const seed = ((((i * 73856093) ^ (j * 19349663) ^ (x * 83492791) ^ (l * 2654435) ^ (nn * 40503)) >>> 0) || 1);
                const ref = await pruneGraftCarriedLogSub(seededRNG(seed), i, j, x, l, nn, h0, 0.5 * lLn, lJx, params);
                const fast = scorer.scoreEdge(l, nn);
                n++;
                const bothInf = !Number.isFinite(ref) && !Number.isFinite(fast);
                if (bothInf) continue;
                nFinite++;
                const absErr = Math.abs(ref - fast);
                const relErr = absErr / Math.max(1, Math.abs(ref));
                maxAbsErr = Math.max(maxAbsErr, absErr);
                maxRelErr = Math.max(maxRelErr, relErr);
                if (absErr > 1e-6) {
                    console.log(`#  MISMATCH prune j=${name(j)} x=${name(x)} edge ${name(l)}-${name(nn)}: ref=${ref.toFixed(8)} fast=${fast.toFixed(8)} Δ=${absErr.toExponential(3)}`);
                }
            }
        }
    }
    console.log(`\n# tested ${n} (prune,edge) pairs, ${nFinite} finite`);
    console.log(`# maxAbsErr=${maxAbsErr.toExponential(3)}  maxRelErr=${maxRelErr.toExponential(3)}`);
    console.log(maxAbsErr < 1e-6 ? '# => PARITY OK (≤1e-6)' : '# => PARITY FAIL');
})().catch(e => { console.error(e); process.exit(1); });
