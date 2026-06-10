/**
 * Full-history DB diagnostic for pure PGA on bimodal fixture.
 *
 * Bucket = canonical History hash: (seqLens, all per-branch
 * pairwise-alignment-pair-sets).  This is essentially "one bucket per
 * distinct history" — the finest possible bucketing that still
 * collapses physically-equivalent MSAs.
 *
 * Track per (src, dst) bucket-pair: N_proposed, N_accepted by PGA.
 * At chain equilibrium under correct π, accepted-flux should be
 * balanced: N_acc(src → dst) ≈ N_acc(dst → src) for any pair.
 *
 * If PGA biases toward shorter P (or any specific transition class),
 * we'll see specific reciprocal pairs with strong asymmetry.
 */
import * as fs from 'fs';
import * as path from 'path';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { History, parseTreeAndMSA } from '../history';
import { runMCMC, MoveType } from '../mcmc-runner';

const FIXTURE_ROOT = path.join(process.cwd(), 'experiments', 'oracle', 'fixtures', 'cases');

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

/** Coarser hash for DB diagnostic: tree topology + seqLens.  Drops alignments
 *  and branch lengths.  This is finer than "leaf-MSA-bucket" but coarser than
 *  full-history; enough granularity to see the P-shortening drift. */
function historyHash(h: History): string {
    const parts: string[] = [];
    const treeBranches = Array.from(h.tree).sort();
    parts.push('T=[' + treeBranches.join(';') + ']');
    const seqLenEntries: [number, number][] = [];
    for (const [node, len] of h.seqLen) seqLenEntries.push([node, len]);
    seqLenEntries.sort((a, b) => a[0] - b[0]);
    parts.push('L=' + seqLenEntries.map(([n, l]) => `${n}:${l}`).join(','));
    return parts.join('|');
}

async function main() {
    const NUM_ITER = parseInt(process.env.STAT_NUM_ITER ?? '50000', 10);
    const SEED = parseInt(process.env.STAT_SEED ?? '20260524', 10);
    const FIXTURE = 'marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_0101v01v01.json';
    const cTarget = JSON.parse(fs.readFileSync(path.join(FIXTURE_ROOT, FIXTURE), 'utf8'));
    const alphabet: Alphabet = ['0', '1'];
    const params = dnaParams(cTarget.params['insRate'], cTarget.params['delRate'], cTarget.params['r'], alphabet);

    const L = Math.max(cTarget.seq_A.length, cTarget.seq_B.length, cTarget.seq_C.length);
    const newick = `((A:${cTarget.params['t[A]']},B:${cTarget.params['t[B]']})P:${cTarget.params['t[P]']},C:${cTarget.params['t[C]']})R;`;
    const h0 = parseTreeAndMSA(newick, new Map([
        ['A', cTarget.seq_A + '-'.repeat(L - cTarget.seq_A.length)],
        ['B', cTarget.seq_B + '-'.repeat(L - cTarget.seq_B.length)],
        ['C', cTarget.seq_C + '-'.repeat(L - cTarget.seq_C.length)],
        ['P', '*'.repeat(L)], ['R', '*'.repeat(L)],
    ]), alphabet).history;

    // Per (src, dst) hash-pair stats from PGA proposals
    const transStats = new Map<string, { nProp: number; nAcc: number; lastLogHR: number }>();
    const visitCounts = new Map<string, number>();

    const onProposal = (h_pre: History, h_proposed: History, iter: number, moveType: MoveType, accepted: boolean, breakdown: unknown) => {
        if (iter < 2000) return;
        const src = historyHash(h_pre);
        const dst = historyHash(h_proposed);
        if (src === dst) return;
        const key = `${src} | ${dst}`;
        let s = transStats.get(key);
        if (!s) { s = { nProp: 0, nAcc: 0, lastLogHR: NaN }; transStats.set(key, s); }
        s.nProp++;
        if (accepted) s.nAcc++;
        const b = breakdown as { logHR?: number } | undefined;
        if (b?.logHR !== undefined) s.lastLogHR = b.logHR;
    };

    const onSample = (h: History, iter: number) => {
        if (iter < 2000) return;
        const k = historyHash(h);
        visitCounts.set(k, (visitCounts.get(k) ?? 0) + 1);
    };

    await runMCMC(h0, {
        seed: SEED, numIterations: NUM_ITER, params,
        moveWeights: { alignSubtree: 0, pruneGraftAlign: 1.0, pruneGraft: 0, treeScale: 0, branchSlide: 0 },
        subtreeExpansionProb: 0.6, bandWidth: Infinity, thinning: 1, burnIn: 0, logScaleBound: 0.5,
        onProposal, onSample, skipSampledHistoriesStorage: true,
    });

    process.stderr.write(`\nDistinct histories visited: ${visitCounts.size}\n`);
    process.stderr.write(`Distinct reciprocal-or-not transition pairs: ${transStats.size}\n`);

    // For each forward transition, find reciprocal, compute asymmetry
    const seenPairs = new Set<string>();
    type PairRow = {
        fwdKey: string; revKey: string;
        fwdAcc: number; revAcc: number;
        fwdProp: number; revProp: number;
        fwdLogHR: number; revLogHR: number;
        absDiff: number; sumAcc: number;
    };
    const pairs: PairRow[] = [];
    for (const [key, fwd] of transStats) {
        if (seenPairs.has(key)) continue;
        const [src, dst] = key.split(' | ');
        const revKey = `${dst} | ${src}`;
        const rev = transStats.get(revKey);
        seenPairs.add(key); seenPairs.add(revKey);
        if (!rev) continue;
        pairs.push({
            fwdKey: key, revKey,
            fwdAcc: fwd.nAcc, revAcc: rev.nAcc,
            fwdProp: fwd.nProp, revProp: rev.nProp,
            fwdLogHR: fwd.lastLogHR, revLogHR: rev.lastLogHR,
            absDiff: Math.abs(fwd.nAcc - rev.nAcc),
            sumAcc: fwd.nAcc + rev.nAcc,
        });
    }
    pairs.sort((a, b) => b.sumAcc - a.sumAcc);

    process.stderr.write(`\nReciprocal pairs by total accept-count (top 25):\n`);
    process.stderr.write(`  fwdAcc/revAcc | absDiff | src → dst (history hashes truncated)\n`);
    for (const p of pairs.slice(0, 25)) {
        const fwdShort = p.fwdKey.replace(/a=\[[^\]]+\]/, 'a=…').slice(0, 100);
        process.stderr.write(`  ${String(p.fwdAcc).padStart(4)}/${String(p.revAcc).padStart(4)} | ${String(p.absDiff).padStart(4)} | ${fwdShort}\n`);
    }

    process.stderr.write(`\nPairs sorted by |fwdAcc - revAcc| (most-imbalanced, top 15):\n`);
    pairs.sort((a, b) => b.absDiff - a.absDiff);
    for (const p of pairs.slice(0, 15)) {
        const fwdShort = p.fwdKey.replace(/a=\[[^\]]+\]/, 'a=…').slice(0, 100);
        process.stderr.write(`  ${String(p.fwdAcc).padStart(4)}/${String(p.revAcc).padStart(4)} | absDiff=${String(p.absDiff).padStart(4)} | ${fwdShort}\n`);
    }

    // For most-imbalanced pair: show full hashes
    if (pairs.length > 0) {
        const p = pairs[0];
        process.stderr.write(`\nMost-imbalanced pair full info:\n`);
        process.stderr.write(`  src=${p.fwdKey.split(' | ')[0]}\n`);
        process.stderr.write(`  dst=${p.fwdKey.split(' | ')[1]}\n`);
        process.stderr.write(`  fwd: ${p.fwdAcc}/${p.fwdProp} accepted, lastLogHR=${p.fwdLogHR}\n`);
        process.stderr.write(`  rev: ${p.revAcc}/${p.revProp} accepted, lastLogHR=${p.revLogHR}\n`);
    }
}

main();
