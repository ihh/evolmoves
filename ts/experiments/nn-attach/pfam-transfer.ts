/**
 * Cross-family TRANSFER experiment (one fold per invocation) — does a residual trained on some Pfam
 * families improve topology mixing on a family it NEVER saw?
 *
 * One fold = { held-out family Fj, train families = the rest }:
 *   1. Train ONE residual across the TRAIN families — on-policy, cycling one train-family fixture per
 *      gradient round (stochastic minibatch SGD over families).  The residual sees only train families.
 *   2. FREEZE it, and deploy ZERO-SHOT on the held-out family Fj across several subsamples (biological
 *      replicates): BASE (no residual) vs TRAINED (frozen w), paired seed.
 *   3. Emit one JSON row per held-out (family, subsample) with the same counts/mixing schema as the sweep.
 *
 * No leakage: Fj is absent from training; w is frozen for the test A/B.  The statistical unit is a held-out
 * (family, subsample); pooled across folds it speaks to VIABILITY of a transferable learned proposal.
 *
 * Divergence is FIXED (--target-identity) so the axis under test is FAMILY, not divergence.  Run one process
 * per held-out family via scripts/nn-pfam-transfer-sweep.sh; aggregate with nn-pfam-transfer-aggregate.ts.
 *
 * Usage (one fold):
 *   EVOLMOVES_DISABLE_WGSL=1 npx tsx ts/experiments/nn-pfam-transfer.ts \
 *     --held-out PF00046 --families "PF00013 PF00046 PF00014 PF00076 PF00018 PF13499" \
 *     --target-identity 0.30 --subsample 12 --rounds 30 --test-subsamples 3 --ab-iters 2000 --out-json f.jsonl
 */
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { buildPfamFixture, collectTrainingData, trainResidual, runArm, Fixture, ArmMetrics, NnMeasureOpts } from './measure';
import { makeLinearResidualScorer } from '../../nn/attach/train';
import { FEATURE_DIM_V1, FEATURE_NAMES_V1 } from '../../nn/attach/features';
import { isEntryModule } from '../entry-guard';

const f = (x: number, d = 3): string => (Number.isFinite(x) ? x.toFixed(d) : 'n/a');
const fin = (x: number): number | null => (Number.isFinite(x) ? x : null);

/** Minimal NnMeasureOpts sufficient for buildPfamFixture (it reads only pfamFile/subsample/nLeaves/
 *  targetIdentity/lambda-mu-r/seedBase/quiet); the rest are dummy but present to satisfy the type. */
function fixtureOpts(pfamDir: string, family: string, seedBase: number, targetId: number, K: number): NnMeasureOpts {
    return {
        mode: 'pfam', pfamFile: path.join(pfamDir, `${family}.sto`), subsample: K, targetIdentity: targetId,
        nLeaves: K, treeHeight: 1, protein: true, nReplicates: 1, trainIters: 0, abIters: 0, thinning: 5,
        burnIn: 0, window: 8, nDisplace: 0, seedBase, verdictThresholdPct: 10, quiet: true,
    };
}

/** Train ONE residual across a SET of fixtures by cycling one fixture per on-policy round (SGD over
 *  families).  Each round collects a fresh on-policy trajectory from the round's fixture and takes one
 *  gradient step; over rounds ≫ |fixtures| every family is revisited.  Returns the accumulated w. */
export async function trainAcrossFixtures(fixtures: Fixture[], opts: {
    rounds: number; trainIters: number; epochsPerRound: number; thinning: number; window: number;
    lr: number; l2: number; rewardWeights?: [number, number, number]; freezeFeatureIndices?: number[]; gamma?: number; tmpDir: string; seedBase: number; quiet?: boolean;
}): Promise<{ weights: number[]; rounds: { fixture: number; rows: number; reward: number; wInf: number }[] }> {
    const D = FEATURE_DIM_V1;
    const w = new Float64Array(D);
    const trace: { fixture: number; rows: number; reward: number; wInf: number }[] = [];
    for (let r = 0; r < opts.rounds; r++) {
        const k = r % fixtures.length;
        const scorer = makeLinearResidualScorer(Array.from(w));   // r<|fix| first pass includes the base (w=0)
        const data = await collectTrainingData(fixtures[k], {
            seed: opts.seedBase - 1 - r, numIterations: opts.trainIters, thinning: opts.thinning, burnIn: 0,
            tmpDir: opts.tmpDir, residual: scorer,
        });
        if (data.rows.length === 0) { trace.push({ fixture: k, rows: 0, reward: NaN, wInf: Math.max(0, ...Array.from(w, Math.abs)) }); continue; }
        const res = trainResidual(data, { window: opts.window, lr: opts.lr, epochs: opts.epochsPerRound, l2: opts.l2, rewardWeights: opts.rewardWeights, freezeFeatureIndices: opts.freezeFeatureIndices, gamma: opts.gamma });
        for (let d = 0; d < D; d++) w[d] += res.weights[d] ?? 0;
        const wInf = Math.max(0, ...Array.from(w, Math.abs));
        trace.push({ fixture: k, rows: data.rows.length, reward: res.rewardMean, wInf });
        if (!opts.quiet) console.error(`[transfer]   round ${r + 1}/${opts.rounds} trainfam#${k} rows=${data.rows.length} reward=${f(res.rewardMean, 4)} ‖w‖∞=${f(wInf, 3)}`);
    }
    return { weights: Array.from(w), rounds: trace };
}

export interface TransferFoldOpts {
    pfamDir: string; heldOut: string; families: string[]; targetId: number; K: number;
    rounds: number; trainIters: number; epochsPerRound: number; abIters: number; thinning: number;
    window: number; lr: number; l2: number; rewardWeights?: [number, number, number]; freezeAnchor?: boolean; gamma?: number; warmupIters: number;
    testSubsamples: number; seedBase: number; outJson?: string; cellId?: string; quiet?: boolean;
}

export async function runTransferFold(o: TransferFoldOpts): Promise<void> {
    const trainFamilies = o.families.filter((fam) => fam !== o.heldOut);
    if (trainFamilies.length < 2) throw new Error(`need ≥2 train families; got ${trainFamilies.length} (held-out ${o.heldOut})`);
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'nn-transfer-'));
    try {
        // 1. build one training fixture per train family (each a DIFFERENT subsample seed) at the fixed divergence.
        const trainFixtures: Fixture[] = [];
        for (let i = 0; i < trainFamilies.length; i++) {
            const fx = await buildPfamFixture(fixtureOpts(o.pfamDir, trainFamilies[i], o.seedBase + 100 + i, o.targetId, o.K));
            trainFixtures.push(fx);
        }
        if (!o.quiet) console.error(`[transfer] held-out ${o.heldOut}; train on ${trainFamilies.join(',')} (${trainFixtures.map((x) => (x.meanPercentId ?? 0).toFixed(0) + '%').join(',')})`);

        // 2. train ONE residual across the train families (cycling SGD), then FREEZE.
        const trained = await trainAcrossFixtures(trainFixtures, {
            rounds: o.rounds, trainIters: o.trainIters, epochsPerRound: o.epochsPerRound, thinning: o.thinning,
            window: o.window, lr: o.lr, l2: o.l2, rewardWeights: o.rewardWeights,
            freezeFeatureIndices: o.freezeAnchor ? [0] : undefined, gamma: o.gamma, tmpDir, seedBase: o.seedBase, quiet: o.quiet,
        });
        const w = trained.weights;
        const scorer = makeLinearResidualScorer(w);
        if (!o.quiet) console.error(`[transfer] frozen w = { ${FEATURE_NAMES_V1.map((nm, d) => `${nm}: ${f(w[d] ?? 0, 3)}`).join(', ')} }`);

        // 3. deploy ZERO-SHOT on the held-out family across subsamples (biological replicates): BASE vs TRAINED.
        for (let s = 0; s < o.testSubsamples; s++) {
            const testFx = await buildPfamFixture(fixtureOpts(o.pfamDir, o.heldOut, o.seedBase + 5000 + s, o.targetId, o.K));
            const common = { numIterations: o.abIters, thinning: o.thinning, burnIn: 0, window: o.window, warmupIters: o.warmupIters };
            const abSeed = o.seedBase + 9000 + s;
            const base = await runArm(testFx, { label: 'BASE', seed: abSeed, residual: undefined, ...common });
            const trainedArm = await runArm(testFx, { label: 'TRAINED', seed: abSeed, residual: scorer, ...common });
            const bAcc = base.reattachAcc, bProp = base.reattachProp, tAcc = trainedArm.reattachAcc, tProp = trainedArm.reattachProp;
            if (!o.quiet) console.error(`[transfer] held-out ${o.heldOut} sub ${s} (${(testFx.meanPercentId ?? 0).toFixed(1)}%): ` +
                `BASE ${bAcc}/${bProp} vs TRAINED ${tAcc}/${tProp}`);
            if (o.outJson) {
                const armCounts = (a: ArmMetrics) => ({ reattachAcc: a.reattachAcc, reattachProp: a.reattachProp });
                const armMixing = (a: ArmMetrics) => ({ topoESS: fin(a.topoESS), topoDistinct: a.topoDistinct, topoFrozen: a.topoFrozen, alignESS: fin(a.alignESS), logLESS: fin(a.logLESS), meanRfSq: a.meanRfSq, nSamples: a.nSamples });
                const row = {
                    cellId: o.cellId ? `${o.cellId}_s${s}` : null, valid: bProp > 0 && tProp > 0,
                    heldOut: o.heldOut, trainFamilies, testSub: s, targetIdentity: o.targetId,
                    meanPercentId: testFx.meanPercentId ?? null, K: o.K, abIters: o.abIters,
                    base: armCounts(base), trained: armCounts(trainedArm),
                    baseMixing: armMixing(base), trainedMixing: armMixing(trainedArm), weights: w,
                };
                fs.appendFileSync(o.outJson, JSON.stringify(row) + '\n');   // atomic O_APPEND ⇒ concurrency-safe
            }
        }
    } finally {
        try { fs.rmSync(tmpDir, { recursive: true, force: true }); } catch { /* best-effort */ }
    }
}

if (isEntryModule(import.meta.url)) {
    const flag = (n: string, d: string): string => { const i = process.argv.indexOf(`--${n}`); return i >= 0 && process.argv[i + 1] ? process.argv[i + 1] : d; };
    const rw = (() => { const v = flag('reward-weights', '1,0,0').split(',').map(Number); return v.length === 3 ? [v[0], v[1], v[2]] as [number, number, number] : undefined; })();
    runTransferFold({
        pfamDir: flag('pfam-dir', `${os.homedir()}/bio-datasets/data/pfam-seed`),
        heldOut: flag('held-out', ''),
        // accept comma- OR whitespace-separated (comma is quoting-proof through the driver's xargs→bash-c nesting).
        families: flag('families', 'PF00013,PF00046,PF00014,PF00076,PF00018,PF13499').split(/[\s,]+/).filter(Boolean),
        targetId: Number(flag('target-identity', '0.30')), K: Number(flag('subsample', '12')),
        rounds: Number(flag('rounds', '30')), trainIters: Number(flag('train-iters', '100')),
        epochsPerRound: Number(flag('epochs-per-round', '1')), abIters: Number(flag('ab-iters', '2000')),
        thinning: Number(flag('thin', '5')), window: Number(flag('window', '8')),
        lr: Number(flag('lr', '0.02')), l2: Number(flag('l2', '0')), rewardWeights: rw,
        freezeAnchor: process.argv.includes('--freeze-anchor'),   // freeze sSubst (raw-scale anchor) ⇒ residual is purely scale-invariant structural
        gamma: process.argv.includes('--gamma') ? Number(flag('gamma', '0.9')) : undefined,   // forward reward-to-go horizon (default 0.9)

        warmupIters: Number(flag('warmup', '100')), testSubsamples: Number(flag('test-subsamples', '3')),
        seedBase: Number(flag('seed', '1000')), outJson: flag('out-json', '') || undefined,
        cellId: flag('cell-id', '') || undefined, quiet: process.argv.includes('--quiet'),
    }).then(() => process.exit(0)).catch((e) => { console.error(e); process.exit(1); });
}
