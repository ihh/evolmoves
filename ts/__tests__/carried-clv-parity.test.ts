/**
 * Parity gate for the optimized carried-CLV attachment scorer (#127,
 * `ts/carried-clv.ts`): `makeCarriedCLVScorer(...).scoreEdge(l,n)` must equal the
 * reference `pruneGraftCarriedLogSub(...)` substitution score (the bali-phy
 * carried-homology edge score) to machine precision, over genuinely GAPPED
 * histories (internal + leaf indels from the TKF92 simulator), a NON-uniform
 * reversible Q (root-invariance is trivial under symmetric Q + uniform π, so the
 * non-uniform π exercises the reversibility cancellation that lets the peel root
 * each x-present column at the attachment node m), degree-2-suppressed (production
 * Mode-1) trees, and BOTH leaf prunes and internal-subtree prunes.
 *
 * The scorer reuses the up–down directional CLVs (T′) + pre-peeled X across the
 * whole candidate scan; the reference re-peels the whole regraft per edge.  Same
 * per-edge seed (the `carriedSeed` formula shared with mcmc-runner's
 * scoreCarriedEdge) → the resampled paths match → this is an EXACT-peel gate.
 */
import { pruneGraftCarriedLogSub } from '../mcmc';
import { makeCarriedCLVScorer } from '../carried-clv';
import { parseNewick, Node, parseBranch, makeBranchKey, degree, GetTreeNodes } from '../tree';
import { SimulateHistory } from '../simulator';
import { suppressDegree2Nodes, History } from '../history';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { DenseRateMatrix } from '../submat';
import { TKF92Params } from '../tkf';
import { seededRNG } from '../rng';

const alphabet: Alphabet = ['0', '1'];
const PI = [1 / 3, 2 / 3];   // q01=2=π1·3, q10=1=π0·3 → reversible w.r.t. this π
function gtrParams(): TKF92Params {
    const m = createDummyAlphabetMapping(alphabet);
    const M = new DenseRateMatrix(m, PI);
    M.setRate(0, 1, 2.0); M.setRate(1, 0, 1.0); M.setNegativeDiagonal();
    return { sub: M, indel: { lambda: 0.12, mu: 0.15, r: 0.4 } };
}
const params = gtrParams();
const newick = `(((A:0.6,B:0.5)P:0.4,C:0.9)U:0.4,((D:0.5,E:0.6)Q:0.4,F:0.8)V:0.4)R;`;

function neighbours(h: History, v: Node): Node[] {
    const o: Node[] = [];
    for (const bk of h.tree) { const [a, b] = parseBranch(bk); if (a === v) o.push(b); else if (b === v) o.push(a); }
    return o;
}
function subtreeNodes(h: History, x: Node, j: Node): Set<Node> {
    const seen = new Set<Node>([j]); const out = new Set<Node>(); const st = [x];
    while (st.length) { const v = st.pop()!; if (seen.has(v)) continue; seen.add(v); out.add(v); for (const nb of neighbours(h, v)) if (!seen.has(nb)) st.push(nb); }
    return out;
}
const carriedSeed = (i: Node, j: Node, x: Node, l: Node, n: Node): number =>
    ((((i * 73856093) ^ (j * 19349663) ^ (x * 83492791) ^ (l * 2654435) ^ (n * 40503)) >>> 0) || 1);

describe('carried-CLV scorer parity vs pruneGraftCarriedLogSub (#127)', () => {
    const { tree, branchLengths, nodeNames } = parseNewick(newick);
    const nodeToName = new Map<Node, string>(); const nameToNode = new Map<string, Node>();
    nodeNames.forEach((nm, idx) => { nodeToName.set(idx, nm); nameToNode.set(nm, idx); });
    const rootNode = Math.max(...GetTreeNodes(tree));

    for (const simSeed of [7, 11, 23, 42]) {
        it(`exact peel parity on a gapped simulated history (seed ${simSeed})`, async () => {
            const h0: History = suppressDegree2Nodes(
                SimulateHistory(seededRNG(simSeed), tree, branchLengths, rootNode, { nodeToName, nameToNode }, params, 40));
            let maxAbsErr = 0, nFinite = 0;
            const internals = [...GetTreeNodes(h0.tree)].filter((v) => degree(v, h0.tree) >= 3);
            for (const j of internals) {
                const nbrs = neighbours(h0, j);
                for (const x of nbrs) {
                    const others = nbrs.filter((v) => v !== x);
                    if (others.length !== 2) continue;
                    const i = others[0];
                    const X = subtreeNodes(h0, x, j);
                    const scorer = makeCarriedCLVScorer(h0, j, x, params);
                    for (const bk of h0.tree) {
                        const [a, b] = parseBranch(bk);
                        if (a === j || b === j || X.has(a) || X.has(b)) continue;     // T′ candidate edges only
                        const lLn = h0.branchLength.get(makeBranchKey(a, b))!;
                        const lJx = h0.branchLength.get(makeBranchKey(j, x))!;
                        const ref = await pruneGraftCarriedLogSub(seededRNG(carriedSeed(i, j, x, a, b)), i, j, x, a, b, h0, 0.5 * lLn, lJx, params);
                        const fast = scorer.scoreEdge(a, b);
                        if (!Number.isFinite(ref) && !Number.isFinite(fast)) continue;
                        nFinite++;
                        maxAbsErr = Math.max(maxAbsErr, Math.abs(ref - fast));
                    }
                }
            }
            expect(nFinite).toBeGreaterThan(10);         // the fixture really exercises the scorer
            expect(maxAbsErr).toBeLessThan(1e-9);        // exact peel (machine precision)
        });
    }
});
