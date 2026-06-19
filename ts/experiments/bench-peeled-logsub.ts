/**
 * Micro-benchmark: peeled three-branch logSub vs full Felsenstein re-score, at
 * BB12029-ish scale (12 leaves, 20-state protein, simulated indels).  Times the
 * per-candidate cost the reattachment-parameter MTM pays K times forward + K
 * reverse.  Run: `npx tsx ts/experiments/bench-peeled-logsub.ts`.
 */
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { History, parseTreeAndMSA, BuildMSA } from '../history';
import { GetTreeNodes, degree, parseBranch, makeBranchKey, Node } from '../tree';
import { ColumnNodes } from '../msa';
import { SimulateHistory } from '../simulator';
import { makeTKFLogLikelihoodComponents, makePeeledLogIndel } from '../mcmc';
import { makePeeledLogSub } from '../felsenstein';
import { mersenneTwisterRNG } from '../rng';

const AA: Alphabet = 'ACDEFGHIKLMNPQRSTVWY'.split('');
const NEWICK =
    '((((A:0.3,B:0.3)n1:0.2,(C:0.3,D:0.3)n2:0.2)n3:0.2,((E:0.3,F:0.3)n4:0.2,(G:0.3,H:0.3)n5:0.2)n6:0.2)n7:0.2,' +
    '((I:0.3,J:0.3)n8:0.2,(K:0.3,L:0.3)n9:0.2)n10:0.3)R;';
const LEAVES = 'ABCDEFGHIJKL'.split('');

function proteinParams(): TKF92Params {
    const Q = new DenseRateMatrix(createDummyAlphabetMapping(AA));
    for (let a = 0; a < 20; a++) for (let b = 0; b < 20; b++) if (a !== b) Q.setRate(a, b, 0.04 + 0.002 * ((a * 7 + b) % 5));
    Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda: 0.45, mu: 0.47, r: 0.5 } };
}

function now(): number { return Number(process.hrtime.bigint()) / 1e6; }

function main(): void {
    const params = proteinParams();
    const dummy = new Map(LEAVES.map((nm) => [nm, 'A'] as [string, string]));
    const parsed = parseTreeAndMSA(NEWICK, dummy, AA).history;
    const treeNodes = Array.from(GetTreeNodes(parsed.tree));
    const simRoot = parsed.nodeName.nameToNode.get('R')!;
    const h0: History = SimulateHistory(mersenneTwisterRNG(20260618), parsed.tree, parsed.branchLength, simRoot, parsed.nodeName, params, 250);
    const msa = BuildMSA(h0);
    const rootNode = treeNodes[treeNodes.length - 1];

    const presentCount = (v: Node) => msa.reduce((s, c) => s + (ColumnNodes(c).has(v) ? 1 : 0), 0);
    let m = -1;
    for (const v of treeNodes) { if (v === rootNode || degree(v, h0.tree) !== 3) continue; const pc = presentCount(v); if (pc > 0 && pc < msa.length) { m = v; break; } }
    const neigh: Node[] = [];
    for (const bk of h0.tree) { const [a, b] = parseBranch(bk); if (a === m) neigh.push(b); if (b === m) neigh.push(a); }
    const [l, n, x] = neigh;
    const lmKey = makeBranchKey(m, l), mnKey = makeBranchKey(m, n), mxKey = makeBranchKey(m, x);

    const components = makeTKFLogLikelihoodComponents(params);
    const K = 8, REPEAT = 40;
    const lens = Array.from({ length: K }, (_, c) => [0.05 + 0.4 * c / K, 0.6 - 0.05 * c, 0.1 + 0.3 * c / K] as [number, number, number]);

    console.log(`fixture: ${LEAVES.length} leaves, |A|=${AA.length}, columns=${msa.length}, m=${m} nbrs=(${l},${n},${x})`);
    const peel0 = now();
    const peel = makePeeledLogSub(h0, params.sub, m, l, n, x, rootNode);
    const peelBuildMs = now() - peel0;
    console.log(`peel precompute: ${peelBuildMs.toFixed(1)} ms  (static=${peel.staticColumns} dyn=${peel.dynamicColumns})`);

    // Full re-score path: K candidates × REPEAT.
    let sink = 0;
    const tFull0 = now();
    for (let r = 0; r < REPEAT; r++) for (const [lm, mn, mx] of lens) {
        const bl = new Map(h0.branchLength); bl.set(lmKey, lm); bl.set(mnKey, mn); bl.set(mxKey, mx);
        sink += components({ ...h0, branchLength: bl }).logSub;
    }
    const fullMs = now() - tFull0;

    const peelIndel0 = makePeeledLogIndel(h0, params, m, l, n, x);
    // Peeled path: build once + K candidates × REPEAT (build amortised per move).
    const tPeel0 = now();
    for (let r = 0; r < REPEAT; r++) {
        const p = makePeeledLogSub(h0, params.sub, m, l, n, x, rootNode);
        const pi = makePeeledLogIndel(h0, params, m, l, n, x);
        for (const [lm, mn, mx] of lens) sink += p.evaluate(lm, mn, mx) + pi.evaluate(lm, mn, mx);
    }
    const peelMs = now() - tPeel0;

    // Peeled evaluate-only (build excluded — the per-candidate hot cost: sub + indel).
    const tEval0 = now();
    for (let r = 0; r < REPEAT; r++) for (const [lm, mn, mx] of lens) sink += peel.evaluate(lm, mn, mx) + peelIndel0.evaluate(lm, mn, mx);
    const evalMs = now() - tEval0;

    const perMoveFull = fullMs / REPEAT, perMovePeel = peelMs / REPEAT;
    console.log(`\nPer move (K=${K} candidates):`);
    console.log(`  full re-score:        ${perMoveFull.toFixed(2)} ms`);
    console.log(`  peeled (build+eval):  ${perMovePeel.toFixed(2)} ms   speedup ${(perMoveFull / perMovePeel).toFixed(2)}×`);
    console.log(`  peeled eval-only:     ${(evalMs / REPEAT).toFixed(2)} ms/K  (${(evalMs / REPEAT / K).toFixed(3)} ms/candidate)`);
    console.log(`  full per-candidate:   ${(fullMs / REPEAT / K).toFixed(3)} ms/candidate   →  ${(fullMs / evalMs).toFixed(1)}× per-candidate`);
    console.log(`(sink=${sink.toFixed(3)})`);
}

main();
