/**
 * Phase-1 WIRING bit-parity gate: `pruneGraftAlignForward`'s reattach-weight `logLHPrime` is
 * bit-parity (~1e-9) whether computed by the full-tree `logTarget(h_prime)` re-peel or the up-down
 * fast path (`computeLogIndel(h') + scorer.scoreExternalHPrime(h')`).  Same FORKED rng ⇒ identical
 * `h_prime`, so the ONLY difference is the `logLHPrime` computation — this isolates the wiring.
 *
 * If this holds, the Phase-1 acceleration is DB-neutral (the reattach weight uses `logLHPrime`, and a
 * ~1e-12 probspace shift is the pluggable-attach firewall's "arbitrary weight" regime), so the DB gate
 * + goldens must be preserved (verified separately).
 */
import { pruneGraftAlignForward } from '../mcmc';
import { makeCarriedCLVScorer } from '../carried-clv';
import { parseNewick, Node, parseBranch, makeBranchKey, degree, GetTreeNodes, Children } from '../tree';
import { SimulateHistory } from '../simulator';
import { suppressDegree2Nodes, History } from '../history';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { DenseRateMatrix } from '../submat';
import { TKF92Params } from '../tkf';
import { seededRNG, forkRng } from '../rng';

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

describe('Phase 1 wiring — pruneGraftAlignForward logLHPrime: fast up-down == full re-peel', () => {
    const { tree, branchLengths, nodeNames } = parseNewick(newick);
    const nodeToName = new Map<Node, string>(); const nameToNode = new Map<string, Node>();
    nodeNames.forEach((nm, idx) => { nodeToName.set(idx, nm); nameToNode.set(nm, idx); });
    const rootNode = Math.max(...GetTreeNodes(tree));

    for (const simSeed of [7, 11, 23]) {
        it(`bit-parity of logLHPrime on a gapped simulated history (seed ${simSeed})`, async () => {
            const h0: History = suppressDegree2Nodes(
                SimulateHistory(seededRNG(simSeed), tree, branchLengths, rootNode, { nodeToName, nameToNode }, params, 40));
            let maxErr = 0, nChecked = 0;
            const internals = [...GetTreeNodes(h0.tree)].filter((v) => degree(v, h0.tree) >= 3);
            for (const j of internals) {
                const nbrs = neighbours(h0, j);
                for (const x of nbrs) {
                    const others = nbrs.filter((v) => v !== x);
                    if (others.length !== 2) continue;
                    const i = others[0];
                    if (Children(j, h0.tree, i).find((c) => c !== x) === undefined) continue;
                    const X = subtreeNodes(h0, x, j);
                    const scorer = makeCarriedCLVScorer(h0, j, x, params);
                    const fast = (hp: History, m: Node, l: Node, nn: Node): number => scorer.scoreExternalHPrime(hp, m, l, nn);
                    for (const bk of h0.tree) {
                        const [a, b] = parseBranch(bk);
                        if (a === j || b === j || X.has(a) || X.has(b)) continue;
                        const lLn = h0.branchLength.get(makeBranchKey(a, b))!;
                        const seed = 0xAB ^ (j << 12) ^ (x << 6) ^ a ^ (b << 3);
                        // FULL path (no fast scorer)
                        const bdFull = await pruneGraftAlignForward(forkRng(seededRNG(seed)), i, j, x, a, b, h0,
                            0.4 * lLn, 0.2, Infinity, params, Infinity);
                        // FAST path (same rng ⇒ same h_prime) — only logLHPrime differs
                        const bdFast = await pruneGraftAlignForward(forkRng(seededRNG(seed)), i, j, x, a, b, h0,
                            0.4 * lLn, 0.2, Infinity, params, Infinity, undefined, undefined, undefined, undefined, undefined, fast);
                        if (!bdFull.valid || !bdFast.valid) continue;
                        if (!Number.isFinite(bdFull.logLHPrime) || !Number.isFinite(bdFast.logLHPrime)) continue;
                        nChecked++;
                        maxErr = Math.max(maxErr, Math.abs(bdFull.logLHPrime - bdFast.logLHPrime));
                    }
                }
            }
            // eslint-disable-next-line no-console
            console.log(`  [seed ${simSeed}] ${nChecked} logLHPrime checks, max|Δ|=${maxErr.toExponential(2)}`);
            expect(nChecked).toBeGreaterThan(10);
            expect(maxErr).toBeLessThan(1e-9);
        });
    }
});
