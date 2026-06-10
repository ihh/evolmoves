/**
 * Find source of NaN in AS logHR.
 * Run AS chain on bimodal fixture; log every proposal whose breakdown has any NaN component.
 */
import * as fs from 'fs';
import * as path from 'path';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { History, BuildMSA, parseTreeAndMSA } from '../history';
import { runMCMC, MoveType } from '../mcmc-runner';

const FIXTURE_ROOT = path.join(process.cwd(), 'experiments', 'oracle', 'fixtures', 'cases');

function dnaParams(lambda: number, mu: number, r: number, alphabet: Alphabet): TKF92Params {
    const mapping = createDummyAlphabetMapping(alphabet);
    const k = alphabet.length;
    const Q = new DenseRateMatrix(mapping);
    for (let i = 0; i < k; i++) for (let j = 0; j < k; j++) if (i !== j) Q.setRate(i, j, 1/k);
    Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda, mu, r } };
}

function fullHistoryKey(h: History): string {
    const msa = BuildMSA(h);
    const nodes = [...h.nodeName.nodeToName.keys()].sort((a, b) => a - b);
    const cursor = new Map<number, number>(nodes.map(n => [n, 0]));
    const cols: string[] = [];
    for (const col of msa) {
        const entries: string[] = [];
        for (const n of nodes) {
            if (col.has(n)) {
                entries.push(`${n}@${cursor.get(n)!}`);
                cursor.set(n, cursor.get(n)! + 1);
            }
        }
        cols.push(entries.join(','));
    }
    return cols.join('|');
}

interface BD {
    logProbSampledPathsFwd: number;
    rewindLogHR: number;
    logSampledPathsProbRev_usingPostRebuild: number;
    logSampledPathsProbRev_usingPsi: number;
    logTargetHistory: number;
    logTargetHistoryPrime: number;
    rewindLogHR_mid?: number;
    rewindLogHR_align?: number;
}

async function main() {
    const NUM_ITER = parseInt(process.env.STAT_NUM_ITER ?? '500000', 10);
    const SEED = parseInt(process.env.STAT_SEED ?? '20260524', 10);
    const FIXTURE = 'marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_0101v01v01.json';

    const cTarget = JSON.parse(fs.readFileSync(path.join(FIXTURE_ROOT, FIXTURE), 'utf8'));
    const alphabet: Alphabet = ['0', '1'];
    const params = dnaParams(cTarget.params['insRate'], cTarget.params['delRate'], cTarget.params['r'], alphabet);

    const L = Math.max(cTarget.seq_A.length, cTarget.seq_B.length, cTarget.seq_C.length);
    const padA = cTarget.seq_A + '-'.repeat(L - cTarget.seq_A.length);
    const padB = cTarget.seq_B + '-'.repeat(L - cTarget.seq_B.length);
    const padC = cTarget.seq_C + '-'.repeat(L - cTarget.seq_C.length);
    const newick = `((A:${cTarget.params['t[A]']},B:${cTarget.params['t[B]']})P:${cTarget.params['t[P]']},C:${cTarget.params['t[C]']})R;`;
    const h0 = parseTreeAndMSA(newick, new Map([
        ['A', padA], ['B', padB], ['C', padC],
        ['P', '*'.repeat(L)], ['R', '*'.repeat(L)],
    ]), alphabet).history;

    let nanCount = 0;
    const nanExamples: Array<{ srcKey: string; tgtKey: string; b: BD; iter: number }> = [];
    const nanComponentCounts = new Map<string, number>();

    const onProposal = (
        h_pre: History, h_proposed: History,
        iter: number, moveType: MoveType, accepted: boolean, breakdown: unknown,
    ) => {
        if (moveType !== 'alignSubtree') return;
        if (breakdown === undefined) return;
        const b = breakdown as BD;
        // Check each component for NaN.
        const components: Array<[string, number]> = [
            ['logProbSampledPathsFwd', b.logProbSampledPathsFwd],
            ['rewindLogHR', b.rewindLogHR],
            ['logSampledPathsProbRev_usingPostRebuild', b.logSampledPathsProbRev_usingPostRebuild],
            ['logTargetHistory', b.logTargetHistory],
            ['logTargetHistoryPrime', b.logTargetHistoryPrime],
        ];
        if (b.rewindLogHR_mid !== undefined) components.push(['rewindLogHR_mid', b.rewindLogHR_mid]);
        if (b.rewindLogHR_align !== undefined) components.push(['rewindLogHR_align', b.rewindLogHR_align]);
        let hasNaN = false;
        for (const [name, v] of components) {
            if (Number.isNaN(v)) {
                hasNaN = true;
                nanComponentCounts.set(name, (nanComponentCounts.get(name) ?? 0) + 1);
            }
        }
        if (hasNaN) {
            nanCount++;
            if (nanExamples.length < 5) {
                const srcKey = fullHistoryKey(h_pre);
                const tgtKey = fullHistoryKey(h_proposed);
                nanExamples.push({ srcKey, tgtKey, b, iter });
            }
        }
    };

    process.stderr.write(`Running ${NUM_ITER} AS-only iter, watching for NaN in breakdown components\n`);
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
        onProposal,
        skipSampledHistoriesStorage: true,
    });

    process.stderr.write(`\nTotal NaN proposals: ${nanCount} / ${NUM_ITER}\n`);
    process.stderr.write(`Components that hit NaN:\n`);
    for (const [name, n] of nanComponentCounts) {
        process.stderr.write(`  ${name}: ${n} times\n`);
    }
    process.stderr.write(`\nFirst NaN examples:\n`);
    for (const ex of nanExamples) {
        process.stderr.write(`  iter=${ex.iter}\n`);
        process.stderr.write(`    src=${ex.srcKey}\n`);
        process.stderr.write(`    tgt=${ex.tgtKey}\n`);
        process.stderr.write(`    rewindLogHR=${ex.b.rewindLogHR}\n`);
        process.stderr.write(`    logProbSampledPathsFwd=${ex.b.logProbSampledPathsFwd}\n`);
        process.stderr.write(`    logSampledPathsProbRev_usingPostRebuild=${ex.b.logSampledPathsProbRev_usingPostRebuild}\n`);
        process.stderr.write(`    logTargetHistory=${ex.b.logTargetHistory}\n`);
        process.stderr.write(`    logTargetHistoryPrime=${ex.b.logTargetHistoryPrime}\n`);
        if (ex.b.rewindLogHR_mid !== undefined) process.stderr.write(`    rewindLogHR_mid=${ex.b.rewindLogHR_mid}\n`);
        if (ex.b.rewindLogHR_align !== undefined) process.stderr.write(`    rewindLogHR_align=${ex.b.rewindLogHR_align}\n`);
    }
}

await main();
