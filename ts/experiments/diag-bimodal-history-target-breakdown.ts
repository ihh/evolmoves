/**
 * Drill-down: compare `makeTKFLogLikelihood` to the explicit
 * product-of-pair-HMMs / product-of-singleton-HMMs^(deg-1) formula
 * for ONE history in M1 bucket and ONE in M5 bucket.
 *
 * Per the LaTeX `\targetdistribution` (= what `makeTKFLogLikelihood`
 * computes), for a history h on tree T:
 *
 *     log π(h) = Σ_{(m,n) ∈ branches} log P_pair(α_{mn}; t_{mn})
 *              − Σ_{n ∈ nodes} (deg(n) − 1) · log P_singleton(L_n)
 *              + log P_Felsenstein(leaves | alignment, tree, sub)
 *
 * Procedure:
 *   1. Run an AlignSubtree chain on the bimodal fixture; capture one
 *      history per bucket (M1 .. M5).
 *   2. For each, evaluate (a) `makeTKFLogLikelihood(h)` as a single
 *      number; (b) the breakdown: per-branch logPairAlignGapProb,
 *      per-node singleton-correction, per-column Felsenstein.
 *   3. Verify (a) == sum of (b) terms — i.e., the in-code formula
 *      matches the user's stated formula.
 *   4. Compare the chain's `log π_chain(h_M1)` and `log π_chain(h_M5)`
 *      and quote each component side by side.  Where the 3-nat gap
 *      to boss's marginal lives in the per-history breakdown should
 *      pinpoint which term is undercounting (or whether the per-
 *      history value is correct and the bucket-summation is the issue).
 *
 * Emits JSON: `---DIAG-RESULT--- {...}`.
 */
import * as fs from 'fs';
import * as path from 'path';
import { TKF92Params, TKF92JointPairHMM, tkf92MarginalLengthLogProb } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { History, BuildMSA, parseTreeAndMSA } from '../history';
import { runMCMC, MoveType } from '../mcmc-runner';
import { tokensToMultiLeafPartialOrder, multiLeafMatchKey, TreeShape } from '../../experiments/oracle/boss-dp';
import { logPairAlignGapProb } from '../hmm';
import { parseBranch, GetTreeNodes, degree } from '../tree';
import { precomputeFelsensteinParams, ColumnLogProb } from '../felsenstein';
import { ColumnResidues } from '../msa';
import { makeTKFLogLikelihood } from '../mcmc';

const FIXTURE_ROOT = path.join(process.cwd(), 'experiments', 'oracle', 'fixtures', 'cases');

const ABC_TREE_SHAPE: TreeShape = {
    kind: 'pair',
    left: { kind: 'pair', left: { kind: 'leaf', leaf: 0 }, right: { kind: 'leaf', leaf: 1 } },
    right: { kind: 'leaf', leaf: 2 },
};

function dnaParams(lambda: number, mu: number, r: number, alphabet: Alphabet): TKF92Params {
    const mapping = createDummyAlphabetMapping(alphabet);
    const k = alphabet.length;
    const Q = new DenseRateMatrix(mapping);
    for (let i = 0; i < k; i++) for (let j = 0; j < k; j++) {
        if (i !== j) Q.setRate(i, j, 1 / k);
    }
    Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda, mu, r } };
}

function logSumExp(xs: number[]): number {
    const finite = xs.filter(x => Number.isFinite(x));
    if (finite.length === 0) return -Infinity;
    const m = Math.max(...finite);
    return m + Math.log(finite.reduce((s, x) => s + Math.exp(x - m), 0));
}

function historyToKey(h: History, leafMap: Map<string, number>): string {
    const msa = BuildMSA(h);
    const cursor = new Array(leafMap.size).fill(0);
    const matches: { leaves: number[]; positions: number[] }[] = [];
    for (const col of msa) {
        const subset: number[] = [];
        for (const [name, idx] of leafMap.entries()) {
            const node = h.nodeName.nameToNode.get(name);
            if (node === undefined) continue;
            if (col.has(node)) subset.push(idx);
        }
        subset.sort((a, b) => a - b);
        if (subset.length >= 2) {
            matches.push({ leaves: subset, positions: subset.map(d => cursor[d]) });
        }
        for (const d of subset) cursor[d] += 1;
    }
    return multiLeafMatchKey(matches);
}

function explicitTargetBreakdown(h: History, params: TKF92Params) {
    // Per-branch joint pair HMM.
    const perBranch: Array<{ branch: string; tBranch: number; lenAnc: number; lenDesc: number; logProb: number }> = [];
    let sumLogPairs = 0;
    for (const [branch, alignment] of h.pairwise) {
        const [m, n] = parseBranch(branch);
        const t = h.branchLength.get(branch)!;
        const jointHMM = new TKF92JointPairHMM(params, t);
        const lenAnc = h.seqLen.get(m)!;
        const lenDesc = h.seqLen.get(n)!;
        const logProb = logPairAlignGapProb(jointHMM, alignment, lenAnc, lenDesc);
        sumLogPairs += logProb;
        perBranch.push({ branch, tBranch: t, lenAnc, lenDesc, logProb });
    }

    // Per-node singleton correction.
    const perNode: Array<{ node: number; deg: number; len: number; singletonLogProb: number; contribution: number }> = [];
    let sumSingletonCorrection = 0;
    for (const n of GetTreeNodes(h.tree)) {
        const deg = degree(n, h.tree);
        const len = h.seqLen.get(n)!;
        const singletonLogProb = tkf92MarginalLengthLogProb(len, params.indel);
        const contribution = -(deg - 1) * singletonLogProb;
        if (deg > 1) sumSingletonCorrection += contribution;
        perNode.push({ node: n, deg, len, singletonLogProb, contribution });
    }

    // Per-column Felsenstein (substitution).
    const msa = BuildMSA(h);
    const nodes = Array.from(GetTreeNodes(h.tree));
    const rootNode = nodes[nodes.length - 1];
    const prefels = precomputeFelsensteinParams(params.sub, h.branchLength, h.tree, rootNode);
    const perColumn: Array<{ colSize: number; logProb: number }> = [];
    let sumFelsenstein = 0;
    for (const col of msa) {
        const lp = ColumnLogProb(ColumnResidues(col, h.seqs), col, h.tree, prefels, rootNode);
        sumFelsenstein += lp;
        perColumn.push({ colSize: col.size, logProb: lp });
    }

    return {
        sumLogPairs,
        sumSingletonCorrection,
        sumFelsenstein,
        total: sumLogPairs + sumSingletonCorrection + sumFelsenstein,
        perBranch,
        perNode,
        perColumn,
    };
}

async function main() {
    const NUM_ITER = parseInt(process.env.STAT_NUM_ITER ?? '30000', 10);
    const SEED = parseInt(process.env.STAT_SEED ?? '20260524', 10);
    const FIXTURE = 'marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_0101v01v01.json';

    const cTarget = JSON.parse(fs.readFileSync(path.join(FIXTURE_ROOT, FIXTURE), 'utf8'));
    const alphabet: Alphabet = ['0', '1'];
    const params = dnaParams(cTarget.params['insRate'], cTarget.params['delRate'], cTarget.params['r'], alphabet);

    // Exact posterior.
    const refBuckets = new Map<string, number[]>();
    for (const entry of cTarget.per_alignment) {
        const matches = tokensToMultiLeafPartialOrder(entry.alignment, ABC_TREE_SHAPE);
        const key = multiLeafMatchKey(matches);
        if (!refBuckets.has(key)) refBuckets.set(key, []);
        refBuckets.get(key)!.push(entry.log_p);
    }
    const logZTarget = cTarget.log_z_exact ?? cTarget.log_z;
    const targetRef = new Map<string, number>();
    for (const [k, lps] of refBuckets) targetRef.set(k, Math.exp(logSumExp(lps) - logZTarget));
    const topRef = [...targetRef.entries()].sort((a, b) => b[1] - a[1]).slice(0, 5);
    const bucketKeys = new Map<string, string>();
    for (let i = 0; i < topRef.length; i++) bucketKeys.set(topRef[i][0], `M${i+1}`);

    const L = Math.max(cTarget.seq_A.length, cTarget.seq_B.length, cTarget.seq_C.length);
    const newick = `((A:${cTarget.params['t[A]']},B:${cTarget.params['t[B]']})P:${cTarget.params['t[P]']},C:${cTarget.params['t[C]']})R;`;
    const h0 = parseTreeAndMSA(newick, new Map([
        ['A', cTarget.seq_A + '-'.repeat(L - cTarget.seq_A.length)],
        ['B', cTarget.seq_B + '-'.repeat(L - cTarget.seq_B.length)],
        ['C', cTarget.seq_C + '-'.repeat(L - cTarget.seq_C.length)],
        ['P', '*'.repeat(L)], ['R', '*'.repeat(L)],
    ]), alphabet).history;
    const leafMap = new Map([['A', 0], ['B', 1], ['C', 2]]);

    // Capture: first history we see per bucket.
    const captured = new Map<string, History>();
    const onSample = (h: History, _iter: number, _moveType: MoveType, _accepted: boolean) => {
        if (captured.size >= 5) return;
        const key = historyToKey(h, leafMap);
        const bucket = bucketKeys.get(key);
        if (bucket && !captured.has(bucket)) {
            // Deep-clone via JSON … actually History has Maps/Sets so we
            // can't trivially JSON-roundtrip.  Just hold the reference;
            // the runner is given current as h_prime on accepted moves,
            // and on rejection current stays the same.  By NOT updating
            // it via onProposal we keep the existing reference until the
            // next accepted move that produces a different bucket — but
            // since the chain only generates new History objects on
            // accept (via AlignSubtree's return value), the captured h
            // remains valid for our purposes (it was the *current* h
            // at this iter).  We just need to snapshot fields we care
            // about; for the diagnostic, the History object passed in
            // is the immutable post-iter snapshot, so just keep it.
            captured.set(bucket, h);
        }
    };

    await runMCMC(h0, {
        seed: SEED,
        numIterations: NUM_ITER,
        params,
        moveWeights: { alignSubtree: 1.0, pruneGraftAlign: 0, pruneGraft: 0, treeScale: 0, branchSlide: 0 },
        subtreeExpansionProb: 0.6,
        bandWidth: Infinity,
        thinning: 1,
        burnIn: 0,
        logScaleBound: 0.5,
        onSample,
        skipSampledHistoriesStorage: true,
    });

    process.stderr.write(`\nCaptured histories per bucket: ${[...captured.keys()].sort().join(', ')}\n\n`);

    const logTarget = makeTKFLogLikelihood(params);
    const breakdowns: Record<string, unknown> = {};
    for (const [bucket, h] of [...captured.entries()].sort((a, b) => a[0].localeCompare(b[0]))) {
        const bkd = explicitTargetBreakdown(h, params);
        const fromMake = await logTarget(h);
        const bossExact = topRef.find(([k]) => bucketKeys.get(k) === bucket)?.[1];
        const bossLogP = bossExact !== undefined ? Math.log(bossExact) : NaN;

        process.stderr.write(`=== ${bucket} ===\n`);
        process.stderr.write(`  seqLens:   ${[...h.seqLen.entries()].map(([n,l])=>`${n}=${l}`).join(' ')}\n`);
        process.stderr.write(`  branches:  ${[...h.tree].join('  ')}\n`);
        process.stderr.write(`  sum_log_pair_HMMs:           ${bkd.sumLogPairs.toFixed(4)}\n`);
        process.stderr.write(`  sum_singleton_correction:    ${bkd.sumSingletonCorrection.toFixed(4)} = -Σ_{deg>1} (deg-1)·log P_singleton(L)\n`);
        process.stderr.write(`  sum_Felsenstein:             ${bkd.sumFelsenstein.toFixed(4)}\n`);
        process.stderr.write(`  ---\n`);
        process.stderr.write(`  total (explicit formula):    ${bkd.total.toFixed(4)}\n`);
        process.stderr.write(`  makeTKFLogLikelihood(h):     ${fromMake.toFixed(4)}\n`);
        process.stderr.write(`  agreement:                   Δ = ${(fromMake - bkd.total).toFixed(6)}\n`);
        process.stderr.write(`  ---\n`);
        process.stderr.write(`  per-branch:\n`);
        for (const b of bkd.perBranch)
            process.stderr.write(`    ${b.branch} (t=${b.tBranch.toFixed(3)}, ${b.lenAnc}→${b.lenDesc}): logProb=${b.logProb.toFixed(4)}\n`);
        process.stderr.write(`  per-node singleton correction:\n`);
        for (const n of bkd.perNode)
            process.stderr.write(`    node ${n.node} (deg=${n.deg}, L=${n.len}): log P_sng=${n.singletonLogProb.toFixed(4)}, contrib=${n.contribution.toFixed(4)}\n`);
        process.stderr.write(`  ---\n`);
        process.stderr.write(`  boss exact bucket marginal log P: ${bossLogP.toFixed(4)} (= log ${bossExact})\n`);
        process.stderr.write(`  chain vs boss diff:               ${(fromMake - bossLogP).toFixed(4)}\n\n`);

        breakdowns[bucket] = {
            seqLens: Object.fromEntries(h.seqLen),
            branches: [...h.tree],
            explicit: bkd,
            makeTKFLogLikelihood: fromMake,
            agreement: fromMake - bkd.total,
            bossBucketLogP: bossLogP,
            bossBucketExactP: bossExact,
            chainTargetMinusBossLogP: fromMake - bossLogP,
        };
    }

    // Cross-bucket comparison: which component carries the M1 vs M5 difference?
    if (captured.has('M1') && captured.has('M5')) {
        const m1 = (breakdowns['M1'] as { explicit: ReturnType<typeof explicitTargetBreakdown>; makeTKFLogLikelihood: number });
        const m5 = (breakdowns['M5'] as { explicit: ReturnType<typeof explicitTargetBreakdown>; makeTKFLogLikelihood: number });
        process.stderr.write(`=== M1 vs M5 component-wise comparison ===\n`);
        process.stderr.write(`  sum_log_pair_HMMs:           M1=${m1.explicit.sumLogPairs.toFixed(4)}  M5=${m5.explicit.sumLogPairs.toFixed(4)}  Δ(M5-M1)=${(m5.explicit.sumLogPairs - m1.explicit.sumLogPairs).toFixed(4)}\n`);
        process.stderr.write(`  sum_singleton_correction:    M1=${m1.explicit.sumSingletonCorrection.toFixed(4)}  M5=${m5.explicit.sumSingletonCorrection.toFixed(4)}  Δ(M5-M1)=${(m5.explicit.sumSingletonCorrection - m1.explicit.sumSingletonCorrection).toFixed(4)}\n`);
        process.stderr.write(`  sum_Felsenstein:             M1=${m1.explicit.sumFelsenstein.toFixed(4)}  M5=${m5.explicit.sumFelsenstein.toFixed(4)}  Δ(M5-M1)=${(m5.explicit.sumFelsenstein - m1.explicit.sumFelsenstein).toFixed(4)}\n`);
        process.stderr.write(`  total:                       M1=${m1.makeTKFLogLikelihood.toFixed(4)}  M5=${m5.makeTKFLogLikelihood.toFixed(4)}  Δ(M5-M1)=${(m5.makeTKFLogLikelihood - m1.makeTKFLogLikelihood).toFixed(4)}\n`);
        process.stderr.write(`  boss exact log P:            M1=${Math.log(0.3547).toFixed(4)}  M5=${Math.log(0.0165).toFixed(4)}  Δ(M5-M1)=${(Math.log(0.0165) - Math.log(0.3547)).toFixed(4)}\n`);
    }

    process.stdout.write('---DIAG-RESULT--- ' + JSON.stringify(breakdowns) + '\n');
}

await main();
