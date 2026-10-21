/**
 * #21 determinism + perf check for the parallel replica ladder.
 *
 * Asserts that `runReplicaMCMC` with `rungConcurrency = N` (persistent
 * worker pool, model (b)) produces a cold-chain trace BIT-IDENTICAL to the
 * serial path (`rungConcurrency = 1`).
 *
 * The subtlety (documented in doc/archive/replica-ladder-parallelization.md): the
 * workers receive their initial state via cigar and their params via the codec,
 * so to compare like-for-like the SERIAL reference is run on the SAME
 * round-tripped inputs the workers hold:
 *   - initial state: cigarTreeToHistory(historyToCigarTree(initial))
 *   - params:        deserializeTKF92Params(serializeTKF92Params(params))
 * The worker independently recomputes those same round-trips, so serial and
 * parallel then evolve byte-for-byte identically (same positional seeds, same
 * state, same CPU forward).  We compare the cold chain's SCALAR trace (logL /
 * logHR / thinned series + acceptance counts + swap stats), which is what
 * inference consumes; the transported History objects differ only by node-ID
 * relabeling (a cigar round-trip), whose summaries are relabel-invariant.
 *
 * Both runs force CPU forward (workers always do; the GPU can't serve N rungs).
 * Run by scripts/test-gpu.sh (under tsx; the GPU sits idle).  Judge by the
 * printed PASS/FAIL sentinel.
 */
import '../../wasm/node-preload';  // FIRST: WASM loadable under ESM on any Node (ts/wasm/node-preload.ts)
import { seededRNG } from '../../rng';
import { sampleUniformSimplex, Real } from '../../mathutil';
import { BranchLengthMap } from '../../tree';
import { History } from '../../history';
import { historyToCigarTree, cigarTreeToHistory } from '../../cigartree';
import { serializeTKF92Params, deserializeTKF92Params } from '../../tkf-params-codec';
import {
    runReplicaMCMC, ReplicaMCMCAsyncConfig, AccumulatedAsyncResult, ReplicaSwapStats,
} from '../../replica-mcmc';
import { buildDnaTkfParams, randomBifurcatingTree } from '../../experiments/benchmarks/recovery';
import { SimulateHistory } from '../../simulator';

const DNA_ALPHABET = ['A', 'C', 'G', 'T'];

/** Bit-identical comparison of two number arrays (handles ±Infinity, NaN). */
function arraysIdentical(a: Real[], b: Real[], label: string): string | null {
    if (a.length !== b.length) return `${label}: length ${a.length} != ${b.length}`;
    for (let i = 0; i < a.length; i++) {
        if (a[i] !== b[i] && !(Number.isNaN(a[i]) && Number.isNaN(b[i]))) {
            return `${label}[${i}]: ${a[i]} != ${b[i]} (Δ=${a[i] - b[i]})`;
        }
    }
    return null;
}

function acceptanceIdentical(
    a: AccumulatedAsyncResult['acceptanceCounts'],
    b: AccumulatedAsyncResult['acceptanceCounts'],
): string | null {
    for (const k of Object.keys(a) as Array<keyof typeof a>) {
        if (a[k].accepted !== b[k].accepted || a[k].proposed !== b[k].proposed) {
            return `acceptanceCounts.${String(k)}: {${a[k].accepted}/${a[k].proposed}} != {${b[k].accepted}/${b[k].proposed}}`;
        }
    }
    return null;
}

function swapStatsIdentical(a: ReplicaSwapStats[], b: ReplicaSwapStats[]): string | null {
    if (a.length !== b.length) return `swapStats length ${a.length} != ${b.length}`;
    for (let i = 0; i < a.length; i++) {
        if (a[i].accepted !== b[i].accepted || a[i].proposed !== b[i].proposed) {
            return `swapStats[${i}]: {${a[i].accepted}/${a[i].proposed}} != {${b[i].accepted}/${b[i].proposed}}`;
        }
    }
    return null;
}

/** Sum of branch lengths — a node-ID-relabel-invariant history summary. */
function totalBranchLength(h: History): Real {
    let s = 0;
    for (const v of h.branchLength.values()) s += v;
    return s;
}

/** Compare two number arrays within an absolute tolerance.  Used for summaries
 *  of the TRANSPORTED (cigar round-tripped) histories, which carry ULP-level FP
 *  rounding from the encode/decode — distinct from the in-worker scalar trace,
 *  which is bit-identical. */
function arraysClose(a: Real[], b: Real[], atol: Real, label: string): string | null {
    if (a.length !== b.length) return `${label}: length ${a.length} != ${b.length}`;
    for (let i = 0; i < a.length; i++) {
        if (Math.abs(a[i] - b[i]) > atol) {
            return `${label}[${i}]: ${a[i]} vs ${b[i]} (Δ=${a[i] - b[i]}, atol=${atol})`;
        }
    }
    return null;
}

interface Scenario {
    name: string;
    nLeaves: number;
    treeHeight: number;
    temperatures: { sub: Real[]; indel: Real[] };
    moveWeights: ReplicaMCMCAsyncConfig['moveWeights'];
    seed: number;
    truthSeed: number;
    numIterations: number;
    swapInterval: number;
    thinning: number;
}

/** Run one scenario serial-vs-parallel and return the list of mismatches. */
async function runScenario(sc: Scenario): Promise<string[]> {
    const params = buildDnaTkfParams(0.03, 0.035, 0.6);
    const truthRng = seededRNG(sc.truthSeed);
    const { tree, nodeName, rootNode } = randomBifurcatingTree(truthRng, sc.nLeaves);
    const branchKeys = Array.from(tree);
    const blDraw = sampleUniformSimplex(truthRng, branchKeys.length, sc.treeHeight);
    const branchLength: BranchLengthMap = new Map();
    for (let i = 0; i < branchKeys.length; i++) branchLength.set(branchKeys[i], blDraw[i]);
    const initialHistory = SimulateHistory(truthRng, tree, branchLength, rootNode, nodeName, params);

    const N = sc.temperatures.sub.length;
    const baseConfig: ReplicaMCMCAsyncConfig = {
        seed: sc.seed,
        numIterations: sc.numIterations,
        params,
        moveWeights: sc.moveWeights,
        subtreeExpansionProb: 0.5,
        bandWidth: Infinity,
        thinning: sc.thinning,
        temperatures: sc.temperatures,
        swapInterval: sc.swapInterval,
        alphabet: DNA_ALPHABET,
        gpuPolicy: 'neither',
        maxInternalSeqLenRatio: 3,
    };

    // Round-trip the serial reference's inputs to match what the workers hold
    // (workers decode the initial state from cigar and rebuild params from the
    // codec; matching that makes the two runs evolve byte-for-byte identically).
    const rtInitial = cigarTreeToHistory(
        historyToCigarTree(initialHistory, undefined, DNA_ALPHABET), DNA_ALPHABET);
    const rtParams = deserializeTKF92Params(serializeTKF92Params(params));

    const tSerial0 = Date.now();
    const serial = await runReplicaMCMC(rtInitial, {
        ...baseConfig, params: rtParams, rungConcurrency: 1,
    });
    const serialMs = Date.now() - tSerial0;

    const tPar0 = Date.now();
    const parallel = await runReplicaMCMC(initialHistory, {
        ...baseConfig, rungConcurrency: N,
    });
    const parMs = Date.now() - tPar0;

    const s = serial.coldResult, p = parallel.coldResult;
    const checks: Array<string | null> = [
        arraysIdentical(s.logLikelihoods, p.logLikelihoods, 'cold logLikelihoods'),
        arraysIdentical(s.logHRs, p.logHRs, 'cold logHRs'),
        arraysIdentical(s.logPriors, p.logPriors, 'cold logPriors'),
        arraysIdentical(s.logLikelihoodThinned, p.logLikelihoodThinned, 'cold logLikelihoodThinned'),
        arraysIdentical(s.logPriorThinned, p.logPriorThinned, 'cold logPriorThinned'),
        acceptanceIdentical(s.acceptanceCounts, p.acceptanceCounts),
        swapStatsIdentical(serial.swapStats, parallel.swapStats),
        // Transported-history equivalence (atol): the workers' sampled histories
        // are cigar round-tripped on the way back, so their branch-length sums
        // carry ULP-level FP rounding vs serial's in-memory histories — equal up
        // to tolerance, NOT bit-identical (the bit-identical guarantee is on the
        // in-worker scalar trace above).
        arraysClose(
            s.sampledHistories.map(totalBranchLength),
            p.sampledHistories.map(totalBranchLength),
            1e-9, 'cold sample totalBranchLength'),
    ];
    for (let c = 0; c < N; c++) {
        checks.push(arraysIdentical(
            serial.allResults[c].logLikelihoodThinned,
            parallel.allResults[c].logLikelihoodThinned,
            `rung ${c} logLikelihoodThinned`));
    }
    for (const [label, run] of [['serial', serial], ['parallel', parallel]] as const) {
        const cold = run.coldResult;
        const proposed = Object.values(cold.acceptanceCounts).reduce((sum, c) => sum + c.proposed, 0);
        // The runner emits thinning records within each swap block, restarting
        // that block's counter; include the final partial block explicitly.
        const expected = Math.floor(sc.numIterations / sc.swapInterval) * Math.floor(sc.swapInterval / sc.thinning)
            + Math.floor((sc.numIterations % sc.swapInterval) / sc.thinning);
        if (cold.logLikelihoodThinned.length !== expected || cold.sampledHistories.length !== expected
            || !cold.logLikelihoodThinned.every(Number.isFinite) || proposed !== sc.numIterations
            || run.swapStats.reduce((sum, c) => sum + c.proposed, 0) === 0) {
            checks.push(`${label}: incomplete workload (samples=${cold.sampledHistories.length}/${expected}, proposals=${proposed}/${sc.numIterations})`);
        }
    }
    const failures = checks.filter((x): x is string => x !== null);

    const accepted = s.acceptanceCounts.alignSubtree.accepted
        + s.acceptanceCounts.pruneGraftAlign.accepted + s.acceptanceCounts.pruneGraft.accepted
        + s.acceptanceCounts.nniAlign.accepted + s.acceptanceCounts.nni.accepted;
    console.log(`[${sc.name}] N=${N} numIter=${sc.numIterations} swap=${sc.swapInterval} | `
        + `serial ${serialMs}ms parallel ${parMs}ms | thinned=${s.logLikelihoodThinned.length} `
        + `accepted=${accepted} swaps=${serial.swapStats.reduce((a, x) => a + x.accepted, 0)} | `
        + (failures.length === 0 ? 'match' : `MISMATCH(${failures.length})`));
    return failures;
}

async function main(): Promise<void> {
    // Several seeds/ladders; the PG-heavy scenario stresses topology-changing
    // moves (node-ID relabeling), the crux of why model (b) is required.
    const scenarios: Scenario[] = [
        {
            name: 'AS-heavy N=4', nLeaves: 5, treeHeight: 1.2,
            temperatures: { sub: [1, 1.4, 2.0, 3.0], indel: [1, 1.4, 2.0, 3.0] },
            moveWeights: { alignSubtree: 3, pruneGraftAlign: 1, pruneGraft: 1 },
            seed: 90210, truthSeed: 424242, numIterations: 240, swapInterval: 30, thinning: 10,
        },
        {
            name: 'PG-heavy N=3', nLeaves: 6, treeHeight: 1.6,
            temperatures: { sub: [1, 1.8, 3.2], indel: [1, 1.8, 3.2] },
            moveWeights: { alignSubtree: 1, pruneGraftAlign: 2, pruneGraft: 2, nni: 1 },
            seed: 13579, truthSeed: 271828, numIterations: 200, swapInterval: 25, thinning: 10,
        },
    ];

    let allFailures = 0;
    for (const sc of scenarios) {
        const f = await runScenario(sc);
        allFailures += f.length;
        if (f.length > 0) {
            console.log(`  [${sc.name}] mismatches:`);
            for (const m of f.slice(0, 8)) console.log('     ', m);
        }
    }

    if (allFailures === 0) {
        console.log('PASS: parallel replica ladder (rungConcurrency=N) is BIT-IDENTICAL to serial '
            + 'across all scenarios on the cold-chain scalar trace (logL/logHR/logPrior + thinned '
            + 'series) + per-rung thinned logL + acceptance counts + swap stats; transported '
            + 'histories equal to tolerance (cigar round-trip ULP). Short-run wall-clock is '
            + 'worker-startup-dominated; parallel wins on long/deep ladders.');
    } else {
        console.log(`FAIL: ${allFailures} parallel-vs-serial mismatches across scenarios`);
        process.exitCode = 1;
    }
}

main().catch((e) => { console.error('FAIL: unhandled exception:', e); process.exit(1); });
