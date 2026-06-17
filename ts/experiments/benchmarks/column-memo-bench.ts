/**
 * #35 — cross-eval column memo micro-benchmark.
 *
 * Measures the per-evaluation substitution-likelihood speedup the memo gives in
 * the two regimes it targets, at a FIXED tree (= an alignment move):
 *   - warm "0% changed": re-evaluating the same state (the `logTarget(history)`
 *     that every proposal recomputes today) — all columns reused.
 *   - "k% changed": evaluating a proposed state that differs from the cached one
 *     in k% of columns (a realignment) — only changed columns hit the kernel.
 *
 * A "changed" column is produced by mutating one leaf residue (changes that
 * column's residue key ⇒ a memo miss), holding tree + branch lengths fixed.
 * Baseline is the same eval with the memo OFF (full recompute, == today).
 *
 * Usage: npx tsx ts/experiments/benchmarks/column-memo-bench.ts
 */
import { BuildMSA, History } from '../../history';
import { precomputeFelsensteinParams } from '../../felsenstein';
import { felsensteinMSALogLikelihoodAsync } from '../../wasm/felsenstein-wasm';
import { resetColumnMemo } from '../../cache/column-memo';
import { SimulateHistory } from '../../simulator';
import { seededRNG } from '../../rng';
import { sampleUniformSimplex } from '../../mathutil';
import { BranchLengthMap, Node, GetTreeNodes } from '../../tree';
import { TKF92Params } from '../../tkf';
import { Sequence } from '../../sequence';
import { buildProteinTkfParams, randomBifurcatingTree } from './recovery';

function build(nLeaves: number, treeHeight: number, seed: number): { h: History; p: TKF92Params; root: Node } {
    const p = buildProteinTkfParams(0.475, 0.5, 0.90);
    const rng = seededRNG(seed);
    const { tree, nodeName, rootNode } = randomBifurcatingTree(rng, nLeaves);
    const bks = Array.from(tree);
    const bl: BranchLengthMap = new Map();
    const draw = sampleUniformSimplex(rng, bks.length, treeHeight);
    for (let i = 0; i < bks.length; i++) bl.set(bks[i], draw[i]);
    const h = SimulateHistory(rng, tree, bl, rootNode, nodeName, p);
    return { h, p, root: Array.from(GetTreeNodes(h.tree)).slice(-1)[0] };
}

/** Copy a history, mutating `k` distinct leaf residues (⇒ k changed columns). */
function mutateK(h: History, k: number, alphSize: number): History {
    const seqs = new Map<Node, Sequence>();
    for (const [n, s] of h.seqs) seqs.set(n, [...s]);
    const leaves = [...seqs.keys()];
    let mutated = 0, salt = 1;
    // walk columns deterministically; bump one leaf residue per target column
    outer: for (const leaf of leaves) {
        const s = seqs.get(leaf)!;
        for (let i = 0; i < s.length && mutated < k; i++) {
            s[i] = (s[i] + 1 + (salt++ % (alphSize - 1))) % alphSize;
            mutated++;
            if (mutated >= k) break outer;
        }
    }
    return { ...h, seqs };
}

async function timeEval(h: History, p: TKF92Params, root: Node, reps: number): Promise<number> {
    const prefels = precomputeFelsensteinParams(p.sub, h.branchLength, h.tree, root);
    const msa = BuildMSA(h);
    for (let i = 0; i < 2; i++) await felsensteinMSALogLikelihoodAsync(h, p.sub, root, msa, prefels); // warm
    const t0 = process.hrtime.bigint();
    for (let i = 0; i < reps; i++) await felsensteinMSALogLikelihoodAsync(h, p.sub, root, msa, prefels);
    return Number(process.hrtime.bigint() - t0) / 1e6 / reps;
}

(async () => {
    process.env.EVOLMOVES_DISABLE_WGSL = '1';
    console.log('# column-memo micro-benchmark (#35) — LG protein, F-holdout, WASM path\n');
    const alphSize = 20;
    const reps = 300;
    for (const sc of [{ n: 12, th: 1.0, seed: 20260617 }, { n: 16, th: 1.0, seed: 20260618 }, { n: 20, th: 1.0, seed: 20260619 }]) {
        const { h, p, root } = build(sc.n, sc.th, sc.seed);
        const cols = BuildMSA(h).length;

        // Baseline: memo OFF (full recompute every eval = today's behaviour).
        process.env.EVOLMOVES_DISABLE_COLUMN_MEMO = '1';
        resetColumnMemo();
        const baseMs = await timeEval(h, p, root, reps);
        delete process.env.EVOLMOVES_DISABLE_COLUMN_MEMO;

        // Memo ON, warm (0% changed) — the current-state re-eval every proposal does.
        resetColumnMemo();
        const warmMs = await timeEval(h, p, root, reps);

        // Memo ON, k% changed (a realignment touching that fraction of columns).
        // Each rep re-primes the memo to BASE-ONLY (untimed), then times the
        // proposed eval — so it measures "base warm + k changed columns cold",
        // exactly the per-proposal cost of an alignment move.
        const basePre = precomputeFelsensteinParams(p.sub, h.branchLength, h.tree, root);
        const baseMsa = BuildMSA(h);
        const propReps = 60;
        const rows: string[] = [];
        for (const frac of [0.05, 0.10, 0.25]) {
            const k = Math.max(1, Math.round(frac * cols));
            const hP = mutateK(h, k, alphSize);
            const propPre = precomputeFelsensteinParams(p.sub, hP.branchLength, hP.tree, root);
            const propMsa = BuildMSA(hP);
            let totalNs = 0;
            for (let i = 0; i < propReps; i++) {
                resetColumnMemo();
                await felsensteinMSALogLikelihoodAsync(h, p.sub, root, baseMsa, basePre); // prime base (untimed)
                const t0 = process.hrtime.bigint();
                await felsensteinMSALogLikelihoodAsync(hP, p.sub, root, propMsa, propPre); // timed
                totalNs += Number(process.hrtime.bigint() - t0);
            }
            const ms = totalNs / 1e6 / propReps;
            rows.push(`${(frac * 100).toFixed(0)}%→${(100 * (1 - ms / baseMs)).toFixed(0)}% (${ms.toFixed(2)}ms)`);
        }

        console.log(`## n=${sc.n}  cols=${cols}`);
        console.log(`   full eval (memo off): ${baseMs.toFixed(3)} ms`);
        console.log(`   warm re-eval (0% changed): ${warmMs.toFixed(3)} ms  → ${(100 * (1 - warmMs / baseMs)).toFixed(0)}% faster (${(baseMs / warmMs).toFixed(1)}×)`);
        console.log(`   proposed eval, %cols changed → eval-speedup vs full: ${rows.join('  ')}`);
        console.log('');
    }
    console.log('# DONE');
})().catch(e => { console.error('BENCH ERROR:', e); process.exit(2); });
