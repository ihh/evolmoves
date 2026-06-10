/**
 * Cheap check: does fullHistoryKey uniquely identify a history (modulo
 * makeTKFLogLikelihood value)?  If two distinct histories share the same
 * fullHistoryKey but have different logπ, my diagnostic is collapsing
 * them — a fundamental bug in the key function that must be fixed before
 * any per-state DB measurement.
 *
 * Run a SHORT chain.  For each (key, logπ) pair observed, store the
 * first logπ.  If a later observation of the same key gives a different
 * logπ (beyond 1e-9 tolerance), report the collision.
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

/** Full history key: serializes pairwise alignments + seqs + seqLen.
 *  These are the ONLY fields makeTKFLogLikelihood reads (besides fixed
 *  tree and branchLength).  Two histories with the same key MUST have
 *  the same logπ. */
function fullHistoryKey(h: History): string {
    const nodes = [...h.nodeName.nodeToName.keys()].sort((a, b) => a - b);
    const parts: string[] = [];
    // Pairwise per branch (canonical iteration order from tree)
    const treeBranches = [...h.tree].sort();
    const pwKeys: string[] = [];
    for (const bk of treeBranches) {
        const [a, b] = bk.split(',').map(Number);
        const pw = h.pairwise.get(a, b);
        if (!pw) continue;
        const pairs = pw.getPairs();
        pwKeys.push(`${bk}:${pairs.map(p => `${p[0]}-${p[1]}`).join(';')}`);
    }
    parts.push('PW=' + pwKeys.join('|'));
    // seqs per node (string content; internal sequences may be '*' wildcards)
    const seqEntries: string[] = [];
    for (const n of nodes) {
        const s = h.seqs.get(n);
        seqEntries.push(`${n}=${s ?? '?'}`);
    }
    parts.push('SEQS=' + seqEntries.join(','));
    // seqLen per node
    const lenEntries: string[] = [];
    for (const n of nodes) {
        const l = h.seqLen.get(n);
        lenEntries.push(`${n}=${l ?? '?'}`);
    }
    parts.push('LENS=' + lenEntries.join(','));
    return parts.join('||');
}

interface BD { logTargetHistory: number; logTargetHistoryPrime: number; }

async function main() {
    const NUM_ITER = parseInt(process.env.STAT_NUM_ITER ?? '10000', 10);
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

    // Map: key → {firstLogPi, firstSeenIter, distinctLogPis: number[]}
    const seen = new Map<string, { firstLogPi: number; firstIter: number; observations: { logPi: number; iter: number }[] }>();
    let collisions = 0;

    const onProposal = (
        h_pre: History, h_proposed: History,
        iter: number, moveType: MoveType, _accepted: boolean, breakdown: unknown,
    ) => {
        if (moveType !== 'alignSubtree') return;
        if (breakdown === undefined) return;
        const b = breakdown as BD;

        // Check src key vs logTargetHistory
        const srcKey = fullHistoryKey(h_pre);
        let s = seen.get(srcKey);
        if (!s) {
            s = { firstLogPi: b.logTargetHistory, firstIter: iter, observations: [{ logPi: b.logTargetHistory, iter }] };
            seen.set(srcKey, s);
        } else {
            if (Math.abs(b.logTargetHistory - s.firstLogPi) > 1e-9) {
                if (!s.observations.some(o => Math.abs(o.logPi - b.logTargetHistory) < 1e-9)) {
                    s.observations.push({ logPi: b.logTargetHistory, iter });
                    collisions++;
                }
            }
        }

        // Check tgt key vs logTargetHistoryPrime
        const tgtKey = fullHistoryKey(h_proposed);
        let t = seen.get(tgtKey);
        if (!t) {
            t = { firstLogPi: b.logTargetHistoryPrime, firstIter: iter, observations: [{ logPi: b.logTargetHistoryPrime, iter }] };
            seen.set(tgtKey, t);
        } else {
            if (Math.abs(b.logTargetHistoryPrime - t.firstLogPi) > 1e-9) {
                if (!t.observations.some(o => Math.abs(o.logPi - b.logTargetHistoryPrime) < 1e-9)) {
                    t.observations.push({ logPi: b.logTargetHistoryPrime, iter });
                    collisions++;
                }
            }
        }
    };

    process.stderr.write(`Running ${NUM_ITER} AS-only iter, checking fullHistoryKey uniqueness vs logπ\n`);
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

    process.stderr.write(`\nTotal distinct keys: ${seen.size}\n`);
    process.stderr.write(`Total collisions (same key, different logπ): ${collisions}\n`);

    if (collisions > 0) {
        process.stderr.write(`\nCOLLISION EXAMPLES (key → distinct logπ values observed):\n`);
        let n = 0;
        for (const [k, s] of seen) {
            if (s.observations.length <= 1) continue;
            if (n++ >= 10) break;
            process.stderr.write(`  KEY: ${k.slice(0, 80)}\n`);
            for (const o of s.observations) {
                process.stderr.write(`    iter=${o.iter}  logPi=${o.logPi.toFixed(6)}\n`);
            }
        }
    } else {
        process.stderr.write(`No collisions found — fullHistoryKey is uniquely identifying.\n`);
    }
}

await main();
