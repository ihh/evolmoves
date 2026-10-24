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
import { contentKeyedEdgePeel } from '../reattach-marginal';
import { parseNewick, Node, parseBranch, makeBranchKey, degree, GetTreeNodes, Children } from '../tree';
import { SimulateHistory } from '../simulator';
import { suppressDegree2Nodes, History, MergeBranches, DeleteBranch } from '../history';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { DenseRateMatrix } from '../submat';
import { tkf92ParamsFromState, TKF92Params } from '../tkf';
import { StateSlot } from '../priors';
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

// O3a-perf Part 2 DB-safety gate: the reattach-WEIGHT fast paths must equal the exact full re-peel
// ON A MIXTURE (+I / +Γ), the regime the `subIsSingleClass` weight gate used to carve out.  Both weight
// fast paths are exercised DIRECTLY (bypassing the mcmc-runner gate): useFastLogSub via the `fast`
// scorer arg, and usePeel via the `peels` arg (contentKeyedEdgePeel, the ACTIVE path for a K>=kStar
// realign reattach).  A cross-tier gate (TS==engine) cannot catch a both-tiers-wrong weight — THIS
// fast-vs-EXACT check can.  Pre-O3A-fix the +I invariant class was ~4 nats off (the `||` bug via the
// carried peelX); post-fix both paths match the full re-peel to the log-vs-prob floor.
describe('O3a-perf Part 2 — reattach-weight fast paths == full re-peel UNDER A MIXTURE (usePeel + useFastLogSub)', () => {
    const { tree, branchLengths, nodeNames } = parseNewick(newick);
    const nodeToName = new Map<Node, string>(); const nameToNode = new Map<string, Node>();
    nodeNames.forEach((nm, idx) => { nodeToName.set(idx, nm); nameToNode.set(nm, idx); });
    const rootNode = Math.max(...GetTreeNodes(tree));
    const mixtures: Array<[string, TKF92Params]> = [
        ['+I(0.3)', (() => { const e = new Map<string, StateSlot>([['rates.invariantFraction', { kind: 'RealArray', value: [0.3] }]]); return tkf92ParamsFromState(e, params); })()],
        ['+Γ(K4,α0.5)', (() => { const e = new Map<string, StateSlot>([['rates.gammaAlpha', { kind: 'RealArray', value: [0.5] }], ['rates.gammaK', { kind: 'RealArray', value: [4] }]]); return tkf92ParamsFromState(e, params); })()],
        ['+I+Γ(0.3,K4,α0.5)', (() => { const e = new Map<string, StateSlot>([['rates.invariantFraction', { kind: 'RealArray', value: [0.3] }], ['rates.gammaAlpha', { kind: 'RealArray', value: [0.5] }], ['rates.gammaK', { kind: 'RealArray', value: [4] }]]); return tkf92ParamsFromState(e, params); })()],
    ];
    for (const [tag, mparams] of mixtures) {
        it(`${tag}: usePeel + useFastLogSub logLHPrime == full re-peel`, async () => {
            // Simulate under the BASE single-class generator (the mixture is a SCORING model); long enough for degenerate columns.
            const h0: History = suppressDegree2Nodes(
                SimulateHistory(seededRNG(31), tree, branchLengths, rootNode, { nodeToName, nameToNode }, params, 40));
            let maxPeel = 0, maxFast = 0, nChecked = 0;
            const internals = [...GetTreeNodes(h0.tree)].filter((v) => degree(v, h0.tree) >= 3);
            for (const j of internals) {
                const nbrs = neighbours(h0, j);
                for (const x of nbrs) {
                    const others = nbrs.filter((v) => v !== x);
                    if (others.length !== 2) continue;
                    const i = others[0];
                    const kk = Children(j, h0.tree, i).find((c) => c !== x);
                    if (kk === undefined) continue;
                    const X = subtreeNodes(h0, x, j);
                    const scorer = makeCarriedCLVScorer(h0, j, x, mparams);
                    const fast = (hp: History, m: Node, l: Node, nn: Node): number => scorer.scoreExternalHPrime(hp, m, l, nn);
                    // usePeel peels for THIS base (mirrors mcmc-runner peelsFor): peel the merged (i,k) contracted tree.
                    const history_ik = MergeBranches(i, j, kk, DeleteBranch(j, x, h0)[0])[0];
                    for (const bk of h0.tree) {
                        const [a, b] = parseBranch(bk);
                        if (a === j || b === j || X.has(a) || X.has(b)) continue;
                        const lLn = h0.branchLength.get(makeBranchKey(a, b))!;
                        const seed = 0xCD ^ (j << 12) ^ (x << 6) ^ a ^ (b << 3);
                        const full = await pruneGraftAlignForward(forkRng(seededRNG(seed)), i, j, x, a, b, h0, 0.4 * lLn, 0.2, Infinity, mparams, Infinity);
                        if (!full.valid || !Number.isFinite(full.logLHPrime)) continue;
                        const fastBd = await pruneGraftAlignForward(forkRng(seededRNG(seed)), i, j, x, a, b, h0, 0.4 * lLn, 0.2, Infinity, mparams, Infinity, undefined, undefined, undefined, undefined, undefined, fast);
                        let peels; try { peels = { fwdPeel: contentKeyedEdgePeel(history_ik, a, b, mparams.sub), revPeel: contentKeyedEdgePeel(history_ik, i, kk, mparams.sub) }; } catch { peels = undefined; }
                        const peelBd = peels ? await pruneGraftAlignForward(forkRng(seededRNG(seed)), i, j, x, a, b, h0, 0.4 * lLn, 0.2, Infinity, mparams, Infinity, undefined, undefined, undefined, undefined, peels) : undefined;
                        if (fastBd.valid && Number.isFinite(fastBd.logLHPrime)) { maxFast = Math.max(maxFast, Math.abs(full.logLHPrime - fastBd.logLHPrime)); }
                        if (peelBd && peelBd.valid && Number.isFinite(peelBd.logLHPrime)) { maxPeel = Math.max(maxPeel, Math.abs(full.logLHPrime - peelBd.logLHPrime)); }
                        nChecked++;
                    }
                }
            }
            // eslint-disable-next-line no-console
            console.log(`  [${tag}] ${nChecked} checks — usePeel max|Δ|=${maxPeel.toExponential(2)}, useFastLogSub max|Δ|=${maxFast.toExponential(2)}`);
            expect(nChecked).toBeGreaterThan(10);
            expect(maxPeel).toBeLessThan(1e-9);
            expect(maxFast).toBeLessThan(1e-9);
        });
    }
});
