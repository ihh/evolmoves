/**
 * Audit pure PGA on bimodal (AB)C h0 (unbalanced siblings |A|=4, |B|=2).
 *
 * Track per (src, tgt) bucket-pair proposal+accept counts.  At chain
 * equilibrium, forward and reverse accepted-flux should be balanced:
 *   N_acc(src → tgt) ≈ N_acc(tgt → src)
 *
 * For DB-correctness w.r.t. π: chain converges to π → f_emp ≈ π.
 * If TV = |f_emp − π| is small AND per-(src, tgt) accept-fluxes are
 * balanced at f_emp = π, kernel is approximately DB-correct.
 *
 * If TV doesn't shrink with more iter AND flux-balance pairs show
 * systematic asymmetries, kernel has a bias.
 *
 * Bucket = (tree topology, multiLeafMatchKey).  Distinguishes
 * topological state PGA can SPR between.
 */
import * as fs from 'fs';
import * as path from 'path';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { History, BuildMSA, parseTreeAndMSA } from '../history';
import { runMCMC, MoveType } from '../mcmc-runner';
import { tokensToMultiLeafPartialOrder, multiLeafMatchKey, TreeShape } from '../../experiments/oracle/boss-dp';

const FIXTURE_ROOT = path.join(process.cwd(), 'experiments', 'oracle', 'fixtures', 'cases');
const ABC: TreeShape = { kind: 'pair', left: { kind: 'pair', left: { kind: 'leaf', leaf: 0 }, right: { kind: 'leaf', leaf: 1 } }, right: { kind: 'leaf', leaf: 2 } };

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
    const f = xs.filter(x => Number.isFinite(x));
    if (!f.length) return -Infinity;
    const m = Math.max(...f);
    return m + Math.log(f.reduce((s, x) => s + Math.exp(x - m), 0));
}

function bucket(h: History, leafMap: Map<string, number>, bucketKeys: Map<string, string>): string {
    const msa = BuildMSA(h);
    const cursor = new Array(leafMap.size).fill(0);
    const matches: { leaves: number[]; positions: number[] }[] = [];
    for (const col of msa) {
        const subset: number[] = [];
        for (const [name, i] of leafMap.entries()) {
            const node = h.nodeName.nameToNode.get(name);
            if (node === undefined) continue;
            if (col.has(node)) subset.push(i);
        }
        subset.sort((a, b) => a - b);
        if (subset.length >= 2) matches.push({ leaves: subset, positions: subset.map(d => cursor[d]) });
        for (const d of subset) cursor[d] += 1;
    }
    const mLabel = bucketKeys.get(multiLeafMatchKey(matches)) ?? 'OTHER';
    const topo = Array.from(h.tree).sort().join(';');
    return `${topo}|${mLabel}`;
}

async function main() {
    const NUM_ITER = parseInt(process.env.STAT_NUM_ITER ?? '200000', 10);
    const SEED = parseInt(process.env.STAT_SEED ?? '20260524', 10);
    const FIXTURE = 'marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_0101v01v01.json';
    const cTarget = JSON.parse(fs.readFileSync(path.join(FIXTURE_ROOT, FIXTURE), 'utf8'));
    const alphabet: Alphabet = ['0', '1'];
    const params = dnaParams(cTarget.params['insRate'], cTarget.params['delRate'], cTarget.params['r'], alphabet);

    const refBuckets = new Map<string, number[]>();
    for (const entry of cTarget.per_alignment) {
        const matches = tokensToMultiLeafPartialOrder(entry.alignment, ABC);
        const key = multiLeafMatchKey(matches);
        if (!refBuckets.has(key)) refBuckets.set(key, []);
        refBuckets.get(key)!.push(entry.log_p);
    }
    const logZTarget = cTarget.log_z_exact ?? cTarget.log_z;
    const targetRef = new Map<string, number>();
    for (const [k, lps] of refBuckets) targetRef.set(k, Math.exp(logSumExp(lps) - logZTarget));
    const topRef = [...targetRef.entries()].sort((a, b) => b[1] - a[1]).slice(0, 5);
    const bucketKeys = new Map<string, string>();
    for (let i = 0; i < topRef.length; i++) bucketKeys.set(topRef[i][0], `M${i + 1}`);

    const L = Math.max(cTarget.seq_A.length, cTarget.seq_B.length, cTarget.seq_C.length);
    const newick = `((A:${cTarget.params['t[A]']},B:${cTarget.params['t[B]']})P:${cTarget.params['t[P]']},C:${cTarget.params['t[C]']})R;`;
    const h0 = parseTreeAndMSA(newick, new Map([
        ['A', cTarget.seq_A + '-'.repeat(L - cTarget.seq_A.length)],
        ['B', cTarget.seq_B + '-'.repeat(L - cTarget.seq_B.length)],
        ['C', cTarget.seq_C + '-'.repeat(L - cTarget.seq_C.length)],
        ['P', '*'.repeat(L)], ['R', '*'.repeat(L)],
    ]), alphabet).history;
    const leafMap = new Map([['A', 0], ['B', 1], ['C', 2]]);

    const transStats = new Map<string, { nProp: number; nAcc: number }>();
    const visitCounts = new Map<string, number>();
    let samples = 0;

    const onProposal = (h_pre: History, h_prop: History, iter: number, moveType: MoveType, accepted: boolean) => {
        if (iter < 5000) return;
        const src = bucket(h_pre, leafMap, bucketKeys);
        const dst = bucket(h_prop, leafMap, bucketKeys);
        if (src === dst) return;
        const key = `${src} → ${dst}`;
        let s = transStats.get(key);
        if (!s) { s = { nProp: 0, nAcc: 0 }; transStats.set(key, s); }
        s.nProp++;
        if (accepted) s.nAcc++;
    };

    const onSample = (h: History, it: number) => {
        if (it < 5000) return;
        samples++;
        const b = bucket(h, leafMap, bucketKeys);
        visitCounts.set(b, (visitCounts.get(b) ?? 0) + 1);
        if ((it + 1) % 40000 === 0) {
            process.stderr.write(`  iter ${it + 1}: |buckets|=${visitCounts.size}, samples=${samples}\n`);
        }
    };

    await runMCMC(h0, {
        seed: SEED, numIterations: NUM_ITER, params,
        moveWeights: { alignSubtree: 0, pruneGraftAlign: 1.0, pruneGraft: 0, treeScale: 0, branchSlide: 0 },
        subtreeExpansionProb: 0.6, bandWidth: Infinity, thinning: 1, burnIn: 0, logScaleBound: 0.5,
        onProposal, onSample, skipSampledHistoriesStorage: true,
    });

    process.stderr.write(`\nTotal samples: ${samples}\n`);
    process.stderr.write(`Distinct buckets: ${visitCounts.size}\n\n`);
    process.stderr.write(`Top-12 buckets (visit count):\n`);
    for (const [b, c] of [...visitCounts.entries()].sort((a, b) => b[1] - a[1]).slice(0, 12)) {
        process.stderr.write(`  ${b}  visits=${c}  freq=${(c / samples).toFixed(4)}\n`);
    }

    // For each reciprocal pair, compute accept-flux ratio
    const seenPairs = new Set<string>();
    type PairRow = { fwdKey: string; revKey: string; fwdAcc: number; revAcc: number; fwdProp: number; revProp: number };
    const pairs: PairRow[] = [];
    for (const [key, fwd] of transStats) {
        if (seenPairs.has(key)) continue;
        const [src, dst] = key.split(' → ');
        const revKey = `${dst} → ${src}`;
        const rev = transStats.get(revKey);
        seenPairs.add(key); seenPairs.add(revKey);
        if (!rev) continue;
        pairs.push({ fwdKey: key, revKey, fwdAcc: fwd.nAcc, revAcc: rev.nAcc, fwdProp: fwd.nProp, revProp: rev.nProp });
    }
    pairs.sort((a, b) => Math.abs(b.fwdAcc - b.revAcc) - Math.abs(a.fwdAcc - a.revAcc));

    process.stderr.write(`\nTop-15 reciprocal pairs sorted by |fwdAcc - revAcc|:\n`);
    process.stderr.write(`  fwdAcc/revAcc   absDiff  fwdRate  revRate   src → dst\n`);
    for (const p of pairs.slice(0, 15)) {
        const fwdRate = p.fwdProp > 0 ? p.fwdAcc / p.fwdProp : 0;
        const revRate = p.revProp > 0 ? p.revAcc / p.revProp : 0;
        const diff = Math.abs(p.fwdAcc - p.revAcc);
        const short = p.fwdKey.replace(/0,2;1,2;2,4;3,4/, 'T1').replace(/0,2;1,4;2,3;2,4/, 'T2').replace(/0,4;1,2;2,3;2,4/, 'T3').slice(0, 80);
        process.stderr.write(`  ${String(p.fwdAcc).padStart(5)}/${String(p.revAcc).padStart(5)}   ${String(diff).padStart(5)}  ${fwdRate.toFixed(3)}  ${revRate.toFixed(3)}    ${short}\n`);
    }

    // Compare visit count (= f_emp) ratios with expected ratios from boss π
    // Only valid for buckets within ONE topology (the boss fixture is on (AB)C).
    // The (AB)C topology has tree edges 0,2;1,2;2,4;3,4 (T1).
    process.stderr.write(`\nBucket visit counts within (AB)C topology (T1):\n`);
    for (const [b, c] of [...visitCounts.entries()].filter(([k]) => k.startsWith('0,2;1,2;2,4;3,4|')).sort((a, b) => b[1] - a[1])) {
        const label = b.split('|')[1];
        const targetMass = label.startsWith('M') ? topRef[parseInt(label.substring(1)) - 1]?.[1] : null;
        process.stderr.write(`  ${b}  visits=${c}  freq=${(c / samples).toFixed(4)}  target_within_(AB)C=${targetMass ?? '-'}\n`);
    }

    // Within-T1 reciprocal pair imbalances (where we have ground truth π)
    process.stderr.write(`\nWithin-T1 reciprocal pairs (where boss target applies):\n`);
    process.stderr.write(`  fwdAcc/revAcc   |Δ|   fwdRate revRate   src → dst\n`);
    const t1Pairs = pairs.filter(p => p.fwdKey.startsWith('0,2;1,2;2,4;3,4|') && p.fwdKey.includes(' → 0,2;1,2;2,4;3,4|'));
    t1Pairs.sort((a, b) => Math.abs(b.fwdAcc - b.revAcc) - Math.abs(a.fwdAcc - a.revAcc));
    for (const p of t1Pairs.slice(0, 20)) {
        const fwdRate = p.fwdProp > 0 ? p.fwdAcc / p.fwdProp : 0;
        const revRate = p.revProp > 0 ? p.revAcc / p.revProp : 0;
        const diff = Math.abs(p.fwdAcc - p.revAcc);
        const short = p.fwdKey.replace(/0,2;1,2;2,4;3,4\|/g, 'T1|');
        process.stderr.write(`  ${String(p.fwdAcc).padStart(5)}/${String(p.revAcc).padStart(5)}   ${String(diff).padStart(4)}  ${fwdRate.toFixed(3)}  ${revRate.toFixed(3)}   ${short}\n`);
    }

    // For each within-T1 pair, also report expected accept-ratio from boss
    process.stderr.write(`\nWithin-T1 pair accept-ratio vs boss-π expectation:\n`);
    process.stderr.write(`  src → dst                                       fwdAcc revAcc   π(dst)/π(src)   emp_ratio\n`);
    for (const p of t1Pairs.slice(0, 12)) {
        const srcLabel = p.fwdKey.split(' → ')[0].split('|')[1];
        const dstLabel = p.fwdKey.split(' → ')[1].split('|')[1];
        // π(M_i) from boss for buckets within (AB)C
        const massSrc = srcLabel.startsWith('M') ? (topRef[parseInt(srcLabel.substring(1)) - 1]?.[1] ?? 0) : null;
        const massDst = dstLabel.startsWith('M') ? (topRef[parseInt(dstLabel.substring(1)) - 1]?.[1] ?? 0) : null;
        const piRatio = (massSrc !== null && massDst !== null && massSrc > 0) ? (massDst / massSrc) : null;
        const empRatio = p.revAcc > 0 ? (p.fwdAcc / p.revAcc) : null;
        const piRatioStr = piRatio !== null ? piRatio.toFixed(3) : '-';
        const empRatioStr = empRatio !== null ? empRatio.toFixed(3) : '-';
        process.stderr.write(`  ${(srcLabel + ' → ' + dstLabel).padEnd(45)} ${String(p.fwdAcc).padStart(5)}  ${String(p.revAcc).padStart(5)}    ${piRatioStr.padStart(8)}     ${empRatioStr}\n`);
    }
}

await main();
