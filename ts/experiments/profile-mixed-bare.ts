/**
 * BARE chain — same config as profile-mixed-chain but the onSample
 * callback only counts iters and emits a heartbeat. No key
 * computation. If THIS stalls, the chain itself is the bottleneck;
 * if it runs cleanly, the bottleneck is in the diagnostic callback
 * (alignmentKey / BuildMSA / topology DFS).
 */
import * as fs from 'fs';
import * as path from 'path';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { History, parseTreeAndMSA } from '../history';
import { runMCMC, MoveType } from '../mcmc-runner';

const FIXTURE_ROOT = path.join(
    process.cwd(), 'experiments', 'oracle', 'fixtures', 'cases',
);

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

function main() {
    const NUM_ITER = parseInt(process.env.NUM_ITER ?? '20000', 10);
    const SEED = parseInt(process.env.SEED ?? '20260523', 10);
    const PROGRESS_LOG = process.env.PROGRESS_LOG ?? '/tmp/bare-progress.log';

    console.log(`Bare-mixed-chain: ${NUM_ITER} iter, seed=${SEED}`);

    const c = JSON.parse(fs.readFileSync(
        path.join(FIXTURE_ROOT,
            'marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_01v10v1_target.json'),
        'utf8',
    ));
    const alphabet: Alphabet = ['0', '1'];
    const params = dnaParams(c.params['insRate'], c.params['delRate'], c.params['r'], alphabet);

    const L = Math.max(c.seq_A.length, c.seq_B.length, c.seq_C.length);
    const padA = c.seq_A + '-'.repeat(L - c.seq_A.length);
    const padB = c.seq_B + '-'.repeat(L - c.seq_B.length);
    const padC = c.seq_C + '-'.repeat(L - c.seq_C.length);
    const newick = `((A:${c.params['t[A]']},B:${c.params['t[B]']})P:${c.params['t[P]']},C:${c.params['t[C]']})R;`;
    const h0 = parseTreeAndMSA(newick, new Map([
        ['A', padA], ['B', padB], ['C', padC],
        ['P', '*'.repeat(L)], ['R', '*'.repeat(L)],
    ]), alphabet).history;

    fs.writeFileSync(PROGRESS_LOG, `Started ${new Date().toISOString()}: ${NUM_ITER} iter (bare)\n`);

    let lastReportMs = Date.now();
    const startMs = Date.now();
    const moveCounts: Record<string, number> = {
        alignSubtree: 0, pruneGraftAlign: 0, pruneGraft: 0, treeScale: 0, branchSlide: 0,
    };

    // Per-iter elapsed ms in a fixed array (sliding) for slow-iter detection.
    const RECENT = 1000;
    const recentMs: number[] = new Array(RECENT).fill(0);
    let recentIdx = 0;
    let lastIterMs = Date.now();
    let slowIterCount = 0;
    const SLOW_MS = 100;

    // Pre-iter callback: log every iter that's about to start. The hung
    // process's last logged line names the culprit move + iter index.
    const TRACE_LOG = process.env.TRACE_LOG ?? '/tmp/bare-trace.log';
    fs.writeFileSync(TRACE_LOG, '');
    let iterStartMs = Date.now();
    const onIterStart = (iter: number, moveType: MoveType, h: History) => {
        iterStartMs = Date.now();
        const allSeqLens: number[] = [];
        for (const [, len] of h.seqLen) allSeqLens.push(len);
        allSeqLens.sort((a, b) => b - a);
        // Newline-delimited JSON for easy parsing post-mortem.
        const treeBranches: string[] = [];
        for (const bk of h.tree) treeBranches.push(bk);
        fs.appendFileSync(TRACE_LOG, JSON.stringify({
            iter, moveType, seqLens: allSeqLens, branches: treeBranches,
        }) + '\n');
    };

    const onSample = (h: History, iter: number, moveType: MoveType, accepted: boolean) => {
        const now = Date.now();
        const dt = now - iterStartMs;
        lastIterMs = now;
        recentMs[recentIdx] = dt;
        recentIdx = (recentIdx + 1) % RECENT;
        if (dt >= SLOW_MS) {
            slowIterCount++;
            // Compute current seq lengths (all nodes) for context.
            const allSeqLens: number[] = [];
            for (const [, len] of h.seqLen) allSeqLens.push(len);
            allSeqLens.sort((a, b) => b - a);
            const slowLine = `  SLOW iter ${iter}: ${dt} ms, move=${moveType}, accepted=${accepted}, seqLens=[${allSeqLens.join(',')}]`;
            fs.appendFileSync(PROGRESS_LOG, slowLine + '\n');
        }
        moveCounts[moveType]++;

        if ((iter + 1) % 2000 === 0) {
            const elapsedMs = now - startMs;
            const sinceLast = now - lastReportMs;
            lastReportMs = now;
            const iterPerSec = 2000 / (sinceLast / 1000);
            const remainingIter = NUM_ITER - iter - 1;
            const remainingSec = remainingIter / iterPerSec;
            // Distribution of recent iter latencies
            const recent = [...recentMs].filter(x => x > 0).sort((a, b) => a - b);
            const p50 = recent[Math.floor(recent.length * 0.5)] ?? 0;
            const p95 = recent[Math.floor(recent.length * 0.95)] ?? 0;
            const p99 = recent[Math.floor(recent.length * 0.99)] ?? 0;
            const max = recent[recent.length - 1] ?? 0;
            const allSeqLens: number[] = [];
            for (const [, len] of h.seqLen) allSeqLens.push(len);
            allSeqLens.sort((a, b) => b - a);
            const line = `  iter ${iter+1}/${NUM_ITER}: ${iterPerSec.toFixed(0)} iter/s, ETA ${remainingSec.toFixed(0)}s, elapsed ${(elapsedMs/1000).toFixed(0)}s, p50/p95/p99/max ms=${p50}/${p95}/${p99}/${max}, slowIters=${slowIterCount}, seqLens=[${allSeqLens.join(',')}]`;
            console.log(line);
            fs.appendFileSync(PROGRESS_LOG, line + '\n');
        }
    };

    const t0 = Date.now();
    const result = runMCMC(h0, {
        seed: SEED,
        numIterations: NUM_ITER,
        params,
        moveWeights: {
            alignSubtree:    1.0,
            pruneGraftAlign: 0.5,
            pruneGraft:      0.5,
            treeScale:       0.5,
            branchSlide:     0.5,
        },
        subtreeExpansionProb: 0.6,
        bandWidth: Infinity,
        thinning: 1,
        burnIn: 0,
        logScaleBound: 0.5,
        // strictMoves intentionally false: the chain silently rejects on
        // any move-kernel throw (matching the original chain behaviour).
        // The bounded-loop diagnostic in TriadRestoreNullState dumps to
        // /tmp/triad-restore-stall.log BEFORE its throw, so we capture
        // the stall info even when it's then swallowed by the runner.
        strictMoves: false,
        onIterStart,
        onSample,
        skipSampledHistoriesStorage: true,
    });
    const t1 = Date.now();
    console.log(`\nDone: ${t1 - t0} ms total, ${NUM_ITER} iter`);
    console.log(`Move counts: ${JSON.stringify(moveCounts)}`);
    console.log(`slowIters (>= ${SLOW_MS}ms): ${slowIterCount}`);
    fs.appendFileSync(PROGRESS_LOG, `Done: ${t1 - t0} ms total, slowIters=${slowIterCount}\n`);

    // Dump alignmentLength trajectory in chunks so we can see if MSA
    // columns blew up at any point.
    const al = result.trace.alignmentLength;
    if (al.length > 0) {
        const CHUNK = 1000;
        console.log(`\nMSA column count (alignmentLength) trajectory (chunks of ${CHUNK}):`);
        for (let start = 0; start < al.length; start += CHUNK) {
            const end = Math.min(start + CHUNK, al.length);
            const chunk = al.slice(start, end);
            const min = Math.min(...chunk);
            const max = Math.max(...chunk);
            const avg = chunk.reduce((a,b)=>a+b,0) / chunk.length;
            console.log(`  iter ${start}-${end-1}: min=${min}, max=${max}, avg=${avg.toFixed(1)}`);
        }
    }
}

main();
