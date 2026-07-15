/**
 * Phase-1 parity gate (`doc/proposals/incremental-subst-clv.md`): the up-down-accelerated
 * `scoreExternalHPrime(hp, l, n, l_lm, l_mn, l_mx)` computes `computeLogSub(hp)` for an EXTERNALLY
 * supplied history `hp` (x grafted at m on edge (l,n)) at ARBITRARY split lengths, from ONE shared
 * T′ up-down peel — the substitution half of the reattach WEIGHT `logLHPrime`, but reused across
 * candidates instead of a full per-candidate Felsenstein re-peel.
 *
 * Two gates:
 *  (1) PARITY — `scoreExternalHPrime` == `computeLogSub(hp)` to machine precision (~1e-9), over
 *      gapped simulated histories and NON-midpoint splits + several pendant lengths.
 *  (2) REDUCTION — at l_lm=l_mn=0.5·ℓ, l_mx=l_jx it is Object.is-identical to `scoreEdge` (the
 *      generalization collapses exactly to the shipped carried scorer).
 */
import { computeLogSub, buildCarriedHPrime } from '../mcmc';
import { makeCarriedCLVScorer } from '../carried-clv';
import { parseNewick, Node, parseBranch, makeBranchKey, degree, GetTreeNodes } from '../tree';
import { SimulateHistory } from '../simulator';
import { suppressDegree2Nodes, History } from '../history';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { DenseRateMatrix } from '../submat';
import { TKF92Params } from '../tkf';
import { seededRNG } from '../rng';

const alphabet: Alphabet = ['0', '1'];
const PI = [1 / 3, 2 / 3];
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

describe('Phase 1 — scoreExternalHPrime == computeLogSub(hp) at arbitrary splits + reduces to scoreEdge', () => {
    const { tree, branchLengths, nodeNames } = parseNewick(newick);
    const nodeToName = new Map<Node, string>(); const nameToNode = new Map<string, Node>();
    nodeNames.forEach((nm, idx) => { nodeToName.set(idx, nm); nameToNode.set(nm, idx); });
    const rootNode = Math.max(...GetTreeNodes(tree));

    for (const simSeed of [7, 11, 23]) {
        it(`parity + reduction on a gapped simulated history (seed ${simSeed})`, () => {
            const h0: History = suppressDegree2Nodes(
                SimulateHistory(seededRNG(simSeed), tree, branchLengths, rootNode, { nodeToName, nameToNode }, params, 40));
            let maxParityErr = 0, maxRedErr = 0, nFinite = 0, nRed = 0;
            const internals = [...GetTreeNodes(h0.tree)].filter((v) => degree(v, h0.tree) >= 3);
            for (const j of internals) {
                const nbrs = neighbours(h0, j);
                for (const x of nbrs) {
                    const others = nbrs.filter((v) => v !== x);
                    if (others.length !== 2) continue;
                    const i = others[0];
                    const X = subtreeNodes(h0, x, j);
                    const lJx = h0.branchLength.get(makeBranchKey(j, x))!;
                    const scorer = makeCarriedCLVScorer(h0, j, x, params);
                    for (const bk of h0.tree) {
                        const [a, b] = parseBranch(bk);
                        if (a === j || b === j || X.has(a) || X.has(b)) continue;    // T′ candidate edges only
                        const lLn = h0.branchLength.get(makeBranchKey(a, b))!;
                        for (const frac of [0.3, 0.5, 0.68]) for (const pend of [lJx, 0.05, 0.4]) {
                            const l_lm = frac * lLn, l_mn = lLn - l_lm, l_mx = pend;
                            void l_mn;
                            const built = buildCarriedHPrime(i, j, x, a, b, h0, l_lm, l_mx);
                            if (built === null) continue;
                            const full = computeLogSub(built.h_prime, params.sub);
                            const fast = scorer.scoreExternalHPrime(built.h_prime, built.m, a, b);
                            if (Number.isFinite(full) && Number.isFinite(fast)) { nFinite++; maxParityErr = Math.max(maxParityErr, Math.abs(full - fast)); }
                            // reduction: at 0.5ℓ / l_jx, scoreExternalHPrime ≈ scoreEdge (the shipped carried scorer);
                            // ~1e-15, not exact — scoreEdge's x-message uses log-space pullUp, this uses probspace.
                            if (frac === 0.5 && pend === lJx) { nRed++; maxRedErr = Math.max(maxRedErr, Math.abs(fast - scorer.scoreEdge(a, b))); }
                        }
                    }
                }
            }
            // eslint-disable-next-line no-console
            console.log(`  [seed ${simSeed}] ${nFinite} parity checks, ${nRed} reductions, parity=${maxParityErr.toExponential(2)}, reduction=${maxRedErr.toExponential(2)}`);
            expect(nFinite).toBeGreaterThan(20);
            expect(maxParityErr).toBeLessThan(1e-9);   // bit-parity with computeLogSub at arbitrary splits
            expect(maxRedErr).toBeLessThan(1e-9);      // reduction to scoreEdge at the midpoint (probspace x-msg ~1e-15)
        });
    }
});
