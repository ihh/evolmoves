/**
 * Micro-benchmark: peeled single-branch logSub vs full Felsenstein re-score, at
 * protein scale (20 states, A²=400), simulating the per-slice-step cost
 * `\slicebranch` pays.  Run: `npx tsx ts/experiments/bench-peeled-branch-logsub.ts`.
 */
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { History, parseTreeAndMSA, BuildMSA } from '../history';
import { GetTreeNodes, parseBranch, makeBranchKey, Node } from '../tree';
import { SimulateHistory } from '../simulator';
import { makeTKFLogLikelihoodComponents } from '../mcmc';
import { makePeeledLogSub } from '../felsenstein';
import { mersenneTwisterRNG } from '../rng';

const AA = 'ACDEFGHIKLMNPQRSTVWY'.split('') as Alphabet;
const NEWICK = '(((A:0.3,B:0.3)E:0.2,(C:0.3,D:0.3)F:0.2)I:0.2,((G:0.3,H:0.3)J:0.2,(K:0.3,L:0.3)M:0.2)N:0.2)R;';
const LEAVES = ['A', 'B', 'C', 'D', 'G', 'H', 'K', 'L'];
const INDEL = { lambda: 0.495, mu: 0.5, r: 0.5 };  // equilibrium length ≈ 99

function protein(): TKF92Params {
    const Q = new DenseRateMatrix(createDummyAlphabetMapping(AA));
    for (let a = 0; a < 20; a++) for (let b = 0; b < 20; b++) if (a !== b) Q.setRate(a, b, 0.02 + 0.01 * ((a + b) % 5));
    Q.setNegativeDiagonal();
    return { sub: Q, indel: INDEL };
}

function main(): void {
    const params = protein();
    const dummy = new Map(LEAVES.map((nm) => [nm, 'A'] as [string, string]));
    const parsed = parseTreeAndMSA(NEWICK, dummy, AA).history;
    const simRoot = parsed.nodeName.nameToNode.get('R')!;
    // Seed-scan for a non-degenerate (long) draw — the heavy-tailed TKF length
    // dist can produce tiny sequences; we want a realistic protein scale.
    let h0: History | null = null;
    for (let s = 1; s <= 80; s++) {
        const cand = SimulateHistory(mersenneTwisterRNG(20260620 + s), parsed.tree, parsed.branchLength, simRoot, parsed.nodeName, protein(), 600);
        if (BuildMSA(cand).length >= 120) { h0 = cand; break; }
    }
    if (!h0) throw new Error('no long-enough draw');
    const nodes = Array.from(GetTreeNodes(h0.tree));
    const rootNode = nodes[nodes.length - 1];
    const msa = BuildMSA(h0);

    // Pick an internal branch present in some-but-not-all columns.
    let u = -1, v = -1;
    for (const bk of h0.tree) {
        const [a, b] = parseBranch(bk);
        const both = msa.reduce((s, col) => { const cn = new Set(col.keys()); return s + (cn.has(a) && cn.has(b) ? 1 : 0); }, 0);
        if (both > 0 && both < msa.length) { u = a; v = b; break; }
    }
    const uvKey = makeBranchKey(u, v);
    const components = makeTKFLogLikelihoodComponents(params);
    const rng = mersenneTwisterRNG(1);
    const lens = Array.from({ length: 400 }, () => 0.02 + 3 * rng());

    // Warm up WASM / JIT so the precompute timing isn't cold-start dominated.
    {
        const wp = makePeeledLogSub(h0, params.sub, u as Node, v as Node, rootNode); wp.evaluate(0.5);
        const bl = new Map(h0.branchLength); bl.set(uvKey, 0.5); components({ ...h0, branchLength: bl }).logSub;
    }
    // Peel: ONE precompute, then per-length evaluate.
    const tP0 = process.hrtime.bigint();
    const peel = makePeeledLogSub(h0, params.sub, u as Node, v as Node, rootNode);
    const tP1 = process.hrtime.bigint();
    let accP = 0;
    const tP2 = process.hrtime.bigint();
    for (const L of lens) accP += peel.evaluate(L);
    const tP3 = process.hrtime.bigint();

    // Full: a fresh whole-tree prune per length (what the move did before).
    let accF = 0;
    const tF0 = process.hrtime.bigint();
    for (const L of lens) {
        const bl = new Map(h0.branchLength); bl.set(uvKey, L);
        accF += components({ ...h0, branchLength: bl }).logSub;
    }
    const tF1 = process.hrtime.bigint();

    const ms = (a: bigint, b: bigint): number => Number(b - a) / 1e6;
    const cols = msa.length, L = Math.max(...LEAVES.map((nm) => h0.seqs.get(parsed.nodeName.nameToNode.get(nm)!)?.length ?? 0));
    console.log(`# protein 8-leaf, ${cols} cols, maxLeafLen ${L}, branch (${u},${v}): static=${peel.staticColumns} dyn=${peel.dynamicColumns}`);
    console.log(`# sanity: peel acc ${accP.toFixed(4)} vs full acc ${accF.toFixed(4)} (bit-identical sum over the same lengths)`);
    console.log(`peel:  precompute ${ms(tP0, tP1).toFixed(1)} ms ; ${lens.length} evals ${ms(tP2, tP3).toFixed(1)} ms  (${(ms(tP2, tP3) / lens.length).toFixed(3)} ms/eval)`);
    console.log(`full:  ${lens.length} re-prunes ${ms(tF0, tF1).toFixed(1)} ms  (${(ms(tF0, tF1) / lens.length).toFixed(3)} ms/eval)`);
    const perStepSpeedup = ms(tF0, tF1) / ms(tP2, tP3);
    const amortized10 = ms(tF0, tF1) / lens.length * 10 / (ms(tP0, tP1) + ms(tP2, tP3) / lens.length * 10);
    console.log(`per-eval speedup: ${perStepSpeedup.toFixed(1)}× ; amortized over a 10-step slice (incl. 1 precompute): ${amortized10.toFixed(1)}×`);
}

main();
