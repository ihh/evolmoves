/**
 * #22 end-to-end: the GPU (f32) linear-space Forward wired INTO the MCMC
 * proposal kernels (AlignNodesAsync = sample, logAlignNodesProbAsync = score).
 *
 * The full-matrix path scores a path with the f64 formula
 * `logTransProb + logOddsEmit − getLogF(E)`.  Under a finite forwardMemoryBudget
 * on a full envelope with WGSL live, makeSmideForwardAsync now returns the GPU
 * linear-space backing, whose async sampleAsync/scoreAsync pair is what the
 * kernels consume — so the sample's reported proposal density and the score of
 * that same path agree to f32 tolerance (Q_used == Q_actual, detailed-balance
 * exact).  This is the proposal-path analog of run-smide-linspace-parity, which
 * checks the dispatcher functions directly; here we drive the actual kernels.
 *
 * Checks:
 *   (A) routing — with a finite budget + full envelope + GPU host,
 *       makeSmideForwardAsync returns a backing exposing sampleAsync/scoreAsync;
 *       with Infinity it does NOT (full-matrix path).
 *   (B) DB-pairing — AlignNodesAsync's sampled logProb === logAlignNodesProbAsync
 *       of that path, to f32 tolerance, over several branches/seeds.
 *   (C) end-to-end — a short AS-only runMCMCAsync with a finite budget + full
 *       envelope completes with valid histories and finite log-likelihoods
 *       (the kernels' GPU sample+score actually drive a chain).
 *
 * Run: node-gpu --import tsx ts/webgpu/scripts/run-linspace-proposal-parity.ts
 */
import { tryGetHost } from '../host';
import { parseNewick, parseBranch } from '../../tree';
import { SimulateHistory } from '../../simulator';
import { TKF92Params, TKF92JointPairHMM } from '../../tkf';
import { DenseRateMatrix } from '../../submat';
import { createDummyAlphabetMapping } from '../../sequence';
import { seededRNG } from '../../rng';
import { AlignNodesAsync, logAlignNodesProbAsync } from '../../mcmc';
import { logHistoryRootPSWM } from '../../felsenstein';
import { DeleteBranch, isValidHistory, History } from '../../history';
import { runMCMCAsync } from '../../mcmc-runner-async';
import {
    makeSmideForwardAsync, setForwardMemoryBudget, getForwardMemoryBudget,
} from '../../wasm/smide-wasm';
import { setForwardThresholds, getForwardThresholds } from '../../forward-thresholds';
import { setGpuPolicy, getGpuPolicyRaw } from '../../gpu-policy';

const DNA = ['A', 'C', 'G', 'T'];

function dnaParams(): TKF92Params {
    const rate = new DenseRateMatrix(createDummyAlphabetMapping(DNA));
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) rate.setRate(i, j, 0.1);
    rate.setNegativeDiagonal();
    return { sub: rate, indel: { lambda: 0.05, mu: 0.07, r: 0.3 } };
}

/** First internal-incident branch of the tree, as [m, x]. */
function pickBranch(history: History): [number, number] {
    for (const bk of history.tree) { const [m, x] = parseBranch(bk); return [m, x]; }
    throw new Error('no branch in history');
}

async function main(): Promise<void> {
    const host = await tryGetHost();
    if (!host) { console.log('SKIP: no WebGPU adapter'); return; }

    const { tree, branchLengths, nodeNames } = parseNewick('((a:0.3,b:0.2)e:0.1,(c:0.25,d:0.15)f:0.1)g;');
    const nameToNode = new Map<string, number>(), nodeToName = new Map<number, string>();
    nodeNames.forEach((name, idx) => { nameToNode.set(name, idx); nodeToName.set(idx, name); });
    const params = dnaParams();
    const initialHistory = SimulateHistory(
        seededRNG(42), tree, branchLengths, nameToNode.get('g')!,
        { nameToNode, nodeToName }, params, 200);

    const prevBudget = getForwardMemoryBudget();
    const prevThresh = getForwardThresholds().gpuMinGeoMean;
    const prevPolicy = getGpuPolicyRaw();
    let ok = true;
    try {
        // Force the GPU Forward path regardless of the test's small (~100) seqs:
        // policy 'both' enables the Forward on GPU, gpuMinGeoMean 0 drops the
        // length gate so these short fixtures still exercise the GPU linspace
        // backing (the post-refactor useGpu = isFull && forwardGpuEnabled() &&
        // geoMean ≥ gpuMinGeoMean now honours that gate on the linspace path too).
        setGpuPolicy('both');
        setForwardThresholds({ gpuMinGeoMean: 0 });

        const BUDGET = 256;  // < Lx·Ly for the ~100-length nodes ⇒ GPU strips cut

        // (A) routing: finite budget + full envelope ⇒ GPU linspace backing.
        {
            const [m, x] = pickBranch(initialHistory);
            const [hm, hx, l_mx, a] = DeleteBranch(m, x, initialHistory);
            const seqm = logHistoryRootPSWM(hm, m, params.sub);
            const seqx = logHistoryRootPSWM(hx, x, params.sub);
            const jointHMM = new TKF92JointPairHMM(params, l_mx);

            setForwardMemoryBudget(BUDGET);
            const fmBudget = await makeSmideForwardAsync(jointHMM, seqm, seqx, a, Infinity, null);
            const hasAsync = typeof fmBudget.sampleAsync === 'function'
                && typeof fmBudget.scoreAsync === 'function';

            setForwardMemoryBudget(Infinity);
            const fmFull = await makeSmideForwardAsync(jointHMM, seqm, seqx, a, Infinity, null);
            const fullHasAsync = typeof fmFull.sampleAsync === 'function';

            const pass = hasAsync && !fullHasAsync;
            console.log(`  (A) routing: finite-budget backing async=${hasAsync}, full-matrix async=${fullHasAsync} `
                + `→ ${pass ? 'OK' : 'WRONG'}`);
            ok = pass && ok;
        }

        // (B) DB-pairing through the kernels: sampled logProb === score(path).
        {
            setForwardMemoryBudget(BUDGET);
            const [m, x] = pickBranch(initialHistory);
            const [hm, hx, l_mx, a] = DeleteBranch(m, x, initialHistory);
            let maxDiff = 0, n = 0;
            for (let seed = 1; seed <= 6; seed++) {
                const rng = seededRNG(1000 + seed);
                const [path, updated, logProbSample] =
                    await AlignNodesAsync(rng, m, x, hm, hx, l_mx, a, Infinity, null, params);
                if (!isValidHistory(updated)) { console.log('  (B) FAIL: AlignNodesAsync invalid history'); ok = false; break; }
                const logProbScore = await logAlignNodesProbAsync(m, x, updated, path, a, Infinity, null, params);
                const d = Math.abs(logProbSample - logProbScore);
                if (Number.isFinite(d)) { maxDiff = Math.max(maxDiff, d); n++; }
            }
            const pass = n >= 4 && maxDiff < 1e-3;
            console.log(`  (B) DB-pairing AlignNodesAsync.logProb == logAlignNodesProbAsync: `
                + `${pass ? 'OK' : 'MISMATCH'} (n=${n}, maxDiff=${maxDiff.toExponential(2)}, f32)`);
            ok = pass && ok;
        }

        // (C) end-to-end: AS-only chain on the GPU linear-space proposal path.
        {
            const result = await runMCMCAsync(initialHistory, {
                seed: 314, numIter: 25,
                moveWeights: { alignSubtree: 1.0, pruneGraftAlign: 0, pruneGraft: 0 },
                asExpansionProb: 0.6,
                bandWidth: Infinity,           // full envelope ⇒ GPU-eligible
                params,
                maxInternalSeqLenRatio: 4,
                forwardMemoryBudget: BUDGET,   // ⇒ GPU linear-space proposal path
            });
            const finiteLL = result.logLikelihoods.every(Number.isFinite);
            const pass = isValidHistory(result.finalHistory) && finiteLL && result.logLikelihoods.length === 25;
            const acc = result.acceptanceCounts.alignSubtree;
            console.log(`  (C) end-to-end AS-only (budget=${BUDGET}, full env): `
                + `${pass ? 'OK' : 'FAIL'} (AS ${acc.accepted}/${acc.proposed}, ${result.logLikelihoods.length} LL, all finite=${finiteLL})`);
            ok = pass && ok;
        }
    } finally {
        setForwardMemoryBudget(prevBudget);
        setForwardThresholds({ gpuMinGeoMean: prevThresh });
        setGpuPolicy(prevPolicy);
    }

    if (ok) {
        console.log('PASS: GPU linear-space Forward is wired into the proposal kernels '
            + '(AlignNodesAsync sample / logAlignNodesProbAsync score) and is detailed-balance self-consistent');
    } else {
        console.log('FAIL: GPU linear-space proposal-path wiring mismatch');
        process.exitCode = 1;
    }
}

main().then(() => process.exit(process.exitCode ?? 0)).catch((e) => { console.error('FAIL:', e); process.exit(1); });
