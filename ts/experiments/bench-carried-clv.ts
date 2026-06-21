/**
 * Benchmark the optimized carried-CLV attachment scorer (#127) vs the reference
 * per-edge `pruneGraftCarriedLogSub`.  Scores EVERY candidate edge for a series of
 * prunes on a simulated history and reports wall-clock + speedup (and re-confirms
 * parity).  Usage: EVOLMOVES_DISABLE_WGSL=1 npx tsx ts/experiments/bench-carried-clv.ts [nLeaves] [seed]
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

const N = Number(process.argv[2] ?? 12);
const SEED = Number(process.argv[3] ?? 7);
// 4-state reversible (DNA-like) Q w.r.t. non-uniform π.
const alphabet: Alphabet = ['A', 'C', 'G', 'T'];
const PI = [0.15, 0.25, 0.3, 0.3];
const m = createDummyAlphabetMapping(alphabet);
const Q = new DenseRateMatrix(m, PI);
for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) Q.setRate(i, j, PI[j]);
Q.setNegativeDiagonal();
const params: TKF92Params = { sub: Q, indel: { lambda: 0.09, mu: 0.11, r: 0.4 } };

// balanced-ish random tree on N leaves
function randomTree(n: number): string {
    let clades = Array.from({ length: n }, (_, i) => `L${i}:0.5`);
    const rng = seededRNG(1234);
    let next = n;
    while (clades.length > 2) {
        const i = Math.floor(rng() * clades.length); const a = clades.splice(i, 1)[0];
        const k = Math.floor(rng() * clades.length); const b = clades.splice(k, 1)[0];
        clades.push(`(${a},${b})I${next++}:0.5`);
    }
    return `(${clades[0]},${clades[1]})R;`;
}
const newick = randomTree(N);
const { tree, branchLengths, nodeNames } = parseNewick(newick);
const nodeToName = new Map<Node, string>(); const nameToNode = new Map<string, Node>();
nodeNames.forEach((nm, idx) => { nodeToName.set(idx, nm); nameToNode.set(nm, idx); });
const h0: History = suppressDegree2Nodes(SimulateHistory(seededRNG(SEED), tree, branchLengths, Math.max(...GetTreeNodes(tree)), { nodeToName, nameToNode }, params, 80));
const nb = (v: Node): Node[] => { const o: Node[] = []; for (const bk of h0.tree) { const [a, b] = parseBranch(bk); if (a === v) o.push(b); else if (b === v) o.push(a); } return o; };
const subtree = (x: Node, j: Node): Set<Node> => { const seen = new Set<Node>([j]); const o = new Set<Node>(); const st = [x]; while (st.length) { const v = st.pop()!; if (seen.has(v)) continue; seen.add(v); o.add(v); for (const w of nb(v)) if (!seen.has(w)) st.push(w); } return o; };

(async () => {
    const internals = [...GetTreeNodes(h0.tree)].filter(v => degree(v, h0.tree) >= 3);
    const cols = [...new Set([...h0.tree].flatMap(parseBranch))].length;
    let refTime = 0, fastTime = 0, nScored = 0, maxErr = 0, nPrunes = 0;
    for (const j of internals) {
        for (const x of nb(j)) {
            const others = nb(j).filter(v => v !== x);
            if (others.length !== 2) continue;
            const i = others[0];
            const X = subtree(x, j);
            const edges = [...h0.tree].map(parseBranch).filter(([a, b]) => a !== j && b !== j && !X.has(a) && !X.has(b));
            if (edges.length === 0) continue;
            nPrunes++;
            // reference
            let t0 = process.hrtime.bigint();
            const refScores: number[] = [];
            for (const [l, n] of edges) {
                const lLn = h0.branchLength.get(makeBranchKey(l, n))!, lJx = h0.branchLength.get(makeBranchKey(j, x))!;
                const seed = ((((i * 73856093) ^ (j * 19349663) ^ (x * 83492791) ^ (l * 2654435) ^ (n * 40503)) >>> 0) || 1);
                refScores.push(await pruneGraftCarriedLogSub(seededRNG(seed), i, j, x, l, n, h0, 0.5 * lLn, lJx, params));
            }
            refTime += Number(process.hrtime.bigint() - t0) / 1e6;
            // fast (one scorer per prune, amortised across edges)
            t0 = process.hrtime.bigint();
            const scorer = makeCarriedCLVScorer(h0, j, x, params);
            const fastScores = edges.map(([l, n]) => scorer.scoreEdge(l, n));
            fastTime += Number(process.hrtime.bigint() - t0) / 1e6;
            for (let e = 0; e < edges.length; e++) { nScored++; if (Number.isFinite(refScores[e])) maxErr = Math.max(maxErr, Math.abs(refScores[e] - fastScores[e])); }
        }
    }
    console.log(`# bench carried-CLV scorer: ${N} leaves, ${internals.length} internal nodes, ~${cols} tree-nodes, seed ${SEED}`);
    console.log(`# ${nPrunes} prunes, ${nScored} (prune,edge) scores total`);
    console.log(`# reference  : ${refTime.toFixed(0)} ms  (${(refTime / nScored).toFixed(2)} ms/score)`);
    console.log(`# fast scorer: ${fastTime.toFixed(0)} ms  (${(fastTime / nScored).toFixed(2)} ms/score)`);
    console.log(`# speedup    : ${(refTime / fastTime).toFixed(2)}x   maxAbsErr=${maxErr.toExponential(2)}`);
})().catch(e => { console.error(e); process.exit(1); });
