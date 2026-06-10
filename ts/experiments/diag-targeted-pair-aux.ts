/**
 * Targeted per-pair augmented-DB diagnostic.
 *
 * Picks the top-3 biased states from the bimodal fixture and logs FULL
 * auxiliary data (ψ, ψ', subtree, leaves, iters, logHR breakdown components)
 * for every AS call where src OR tgt is in the target set.  Runs over
 * multiple seeds with high iter count to accumulate enough hits at
 * granularity 4 to test the augmented-DB identity:
 *
 *   logHR_F + logHR_R = 0     for matched-reverse channel pairs.
 *
 * Output: /tmp/targeted-pair-aux-seed-{seed}.json per seed.
 *
 * Run via:
 *   STAT_N_CHAIN=2000000 STAT_N_SEEDS=4 npx tsx ts/experiments/diag-targeted-pair-aux.ts
 */
import * as fs from 'fs';
import * as path from 'path';
import * as os from 'os';
import { spawn } from 'child_process';
import { fileURLToPath } from 'url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
import { parseTreeAndMSA } from '../history';
import { runMCMC } from '../mcmc-runner';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { History } from '../history';

function dnaParams(lambda: number, mu: number, r: number, alphabet: Alphabet): TKF92Params {
    const mapping = createDummyAlphabetMapping(alphabet);
    const k = alphabet.length;
    const Q = new DenseRateMatrix(mapping);
    for (let i = 0; i < k; i++) for (let j = 0; j < k; j++) if (i !== j) Q.setRate(i, j, 1 / k);
    Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda, mu, r } };
}

function fullHistoryKey(h: any): string {
    const nodes = [...h.nodeName.nodeToName.keys()].sort((a: number, b: number) => a - b);
    const parts: string[] = [];
    const treeBranches = [...h.tree].sort();
    const pwKeys: string[] = [];
    for (const bk of treeBranches) {
        const [a, b] = bk.split(',').map(Number);
        const pw = h.pairwise.get(a, b);
        if (!pw) continue;
        pwKeys.push(`${bk}:${pw.getPairs().map((p: any) => `${p[0]}-${p[1]}`).join(';')}`);
    }
    parts.push('PW=' + pwKeys.join('|'));
    const seqEntries: string[] = [];
    for (const n of nodes) seqEntries.push(`${n}=${h.seqs.get(n) ?? '?'}`);
    parts.push('SEQS=' + seqEntries.join(','));
    const lenEntries: string[] = [];
    for (const n of nodes) lenEntries.push(`${n}=${h.seqLen.get(n) ?? '?'}`);
    parts.push('LENS=' + lenEntries.join(','));
    return parts.join('||');
}

function serializePaths(bp: any): any {
    if (!bp) return null;
    if (Array.isArray(bp)) return bp.map(([bk, p]: any) => [bk, [...p]]);
    if (bp.paths) {
        const out: any[] = [];
        for (const [bk, path] of bp.paths.entries()) out.push([bk, [...path]]);
        return out;
    }
    return null;
}

// Target states: any state with PW starting with these prefixes is "biased"
// (matches the top-3 entries of the multi-seed report).
const TARGET_PREFIXES = [
    'PW=0,2:0-0;1-1|1,2:0-0;1-1|2,4:0-0;1-1|3,4:0-0;1-1',  // multiple state-1-like
    'PW=0,2:0-0;1-1|1,2:0-0;1-1|2,4:0-2;1-3|3,4:0-0;1-1',  // state 1 specifically
    'PW=0,2:0-0;1-1|1,2:0-0;1-1|2,4:1-2;3-3|3,4:0-0;1-1',
    'PW=0,2:2-0;3-1|1,2:0-0;1-1',                          // state-1-like other peak
];

function matchesTargetSet(key: string): boolean {
    for (const p of TARGET_PREFIXES) {
        if (key.startsWith(p)) return true;
    }
    return false;
}

async function runOneSeed(seed: number, outPath: string, nChain: number) {
    const fixPath = path.join(__dirname, '..', '..', 'experiments', 'oracle', 'fixtures', 'cases',
        'marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_0101v01v01.json');
    const c = JSON.parse(fs.readFileSync(fixPath, 'utf8'));
    const alphabet: Alphabet = ['0', '1'];
    const L = Math.max(c.seq_A.length, c.seq_B.length, c.seq_C.length);
    const padA = c.seq_A + '-'.repeat(L - c.seq_A.length);
    const padB = c.seq_B + '-'.repeat(L - c.seq_B.length);
    const padC = c.seq_C + '-'.repeat(L - c.seq_C.length);
    const newick = `((A:${c.params['t[A]']},B:${c.params['t[B]']})P:${c.params['t[P]']},C:${c.params['t[C]']})R;`;
    const h0 = parseTreeAndMSA(newick, new Map([['A', padA], ['B', padB], ['C', padC], ['P', '*'.repeat(L)], ['R', '*'.repeat(L)]] as any), alphabet).history;
    const params = dnaParams(c.params['insRate'], c.params['delRate'], c.params['r'], alphabet);

    const dumps: any[] = [];
    let nHit = 0, nTotal = 0;
    await runMCMC(h0, {
        seed, numIterations: nChain, params,
        moveWeights: { alignSubtree: 1.0, pruneGraftAlign: 0, pruneGraft: 0, treeScale: 0, branchSlide: 0 },
        subtreeExpansionProb: 0.6, bandWidth: Infinity,
        thinning: 1, burnIn: 0, logScaleBound: 0.5,
        skipSampledHistoriesStorage: true,
        onProposal: (h_pre: any, h_proposed: any, iter: number, moveType: string, accepted: boolean, breakdown: any, rngCallCountBefore?: number) => {
            if (moveType !== 'alignSubtree' || !breakdown) return;
            nTotal++;
            const src = fullHistoryKey(h_pre);
            const tgt = fullHistoryKey(h_proposed);
            if (!matchesTargetSet(src) && !matchesTargetSet(tgt)) return;
            nHit++;
            dumps.push({
                iter, accepted,
                rngCallCount: rngCallCountBefore,
                src, tgt,
                src_logpi: breakdown.logTargetHistory,
                tgt_logpi: breakdown.logTargetHistoryPrime,
                rewindLogHR: breakdown.rewindLogHR,
                logSPFwd: breakdown.logProbSampledPathsFwd,
                logSPRev_pRb: breakdown.logSampledPathsProbRev_usingPostRebuild,
                logSPRev_psi: breakdown.logSampledPathsProbRev_usingPsi,
                sumLog_h_1: breakdown.sumLog_h_1, sumLog_h_2: breakdown.sumLog_h_2,
                sumLog_h_1_mid: breakdown.sumLog_h_1_mid, sumLog_h_2_mid: breakdown.sumLog_h_2_mid,
                sumLog_h_1_align: breakdown.sumLog_h_1_align, sumLog_h_2_align: breakdown.sumLog_h_2_align,
                nStd: breakdown.nStdIters, nDeg: breakdown.nDegIters,
                subtreeBranches: breakdown.subtreeBranches,
                orderedLeaves: breakdown.orderedLeaves,
                psi: serializePaths(breakdown.initialSampledPaths),
                psi_prime: serializePaths(breakdown.postRebuildPaths),
                iters: breakdown.iterRecords,
            });
        },
    } as any);
    fs.writeFileSync(outPath, JSON.stringify({ seed, nChain, nTotal, nHit, dumps }));
    process.stderr.write(`seed=${seed}: ${nHit}/${nTotal} AS calls touched target; ${dumps.length} dumps → ${outPath}\n`);
}

async function main() {
    if (process.env.STAT_SEED) {
        // Worker mode: run single seed
        const seed = parseInt(process.env.STAT_SEED, 10);
        const nChain = parseInt(process.env.STAT_N_CHAIN ?? '2000000', 10);
        const outPath = process.env.STAT_JSON_PATH!;
        await runOneSeed(seed, outPath, nChain);
        return;
    }

    const N_CHAIN = parseInt(process.env.STAT_N_CHAIN ?? '2000000', 10);
    const N_SEEDS = parseInt(process.env.STAT_N_SEEDS ?? '4', 10);
    const BASE_SEED = parseInt(process.env.STAT_BASE_SEED ?? '20260524', 10);
    const TMP_DIR = process.env.STAT_TMP_DIR ?? '/tmp';

    const numCores = os.cpus().length;
    const concurrency = Math.min(N_SEEDS, Math.max(1, numCores - 1));
    process.stderr.write(`Spawning ${N_SEEDS} chains × ${N_CHAIN} iter (concurrency=${concurrency})\n`);

    const seeds = Array.from({ length: N_SEEDS }, (_, i) => BASE_SEED + i);
    const t0 = Date.now();

    const spawnWorker = (seed: number, outPath: string): Promise<void> => {
        return new Promise<void>((resolve, reject) => {
            const env: Record<string, string> = { ...process.env } as any;
            env.STAT_SEED = String(seed);
            env.STAT_JSON_PATH = outPath;
            env.STAT_N_CHAIN = String(N_CHAIN);
            const child = spawn('npx', ['tsx', __filename], { env, stdio: ['ignore', 'pipe', 'pipe'] });
            let stderr = '';
            child.stderr.on('data', (data) => { stderr += String(data); });
            child.on('error', reject);
            child.on('exit', (code) => {
                if (code === 0) resolve();
                else reject(new Error(`Worker (seed=${seed}) exited ${code}\nstderr: ${stderr.slice(-500)}`));
            });
        });
    };

    let completed = 0;
    let nextJob = 0;
    const jobs = seeds.map(s => ({ seed: s, outPath: path.join(TMP_DIR, `targeted-pair-aux-seed-${s}.json`) }));

    const slot = async () => {
        while (true) {
            const myIdx = nextJob++;
            if (myIdx >= jobs.length) return;
            const { seed, outPath } = jobs[myIdx];
            await spawnWorker(seed, outPath);
            completed++;
            const elapsed = ((Date.now() - t0) / 1000).toFixed(1);
            process.stderr.write(`  seed=${seed} done (${completed}/${N_SEEDS}, ${elapsed}s)\n`);
        }
    };
    await Promise.all(Array.from({ length: concurrency }, () => slot()));
    process.stderr.write(`All ${N_SEEDS} chains complete in ${((Date.now() - t0) / 1000).toFixed(1)}s\n`);
}

main().catch(e => { console.error(e); process.exit(1); });
