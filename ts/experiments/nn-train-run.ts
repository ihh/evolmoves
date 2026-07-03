/**
 * EvolBrew 0D / P2 — offline training HARNESS: fit the attachment residual from SAVED files.
 *
 * Turns a logged run into deployable weights, entirely offline (never touches the sampler):
 *   1. read the v2 trajectory JSONL (`--nn-log-trajectories`) — self-sufficient per-candidate features;
 *   2. read the `--samples` multi-record Stockholm (the sampled state sequence);
 *   3. assemble the backward-windowed-MSD reward over the samples + join it onto the moves;
 *   4. REINFORCE-fit the linear residual and write `weights.json` (a `{featureSchema, weights}` the
 *      deploy side loads via `nn-train.makeLinearResidualScorer`).
 *
 * The `--samples` records carry no iteration index, so the sample iterations are RECONSTRUCTED from the
 * run's `--thinning`/`--burn-in` (`iter_k = burnIn + (k+1)·thinning`, the same formula the CLI trace uses).
 *
 * This is a tsx SCRIPT (not the CLI): `npx tsx ts/experiments/nn-train-run.ts <traj.jsonl> <samples.stk>
 * <model.json> [--out weights.json] [--thinning N] [--burn-in N] [--window W] [--lr R] [--epochs E]`.
 */
import * as fs from 'fs';
import { History, parseStockholm } from '../history';
import { Alphabet } from '../sequence';
import { alphabetFromModelJSON } from '../submat';
import { computeWindowedMSD } from '../nn-reward';
import { readTrajectory } from './nn-replay';
import { examplesFromRows, perMoveRewards, trainReinforce, TrainOpts } from '../nn-train';
import { FEATURE_SCHEMA_VERSION } from '../nn-features';
import { isEntryModule } from './entry-guard';

/** Split a multi-record Stockholm trace (one `# STOCKHOLM 1.0` block per sample, `//`-terminated) into
 *  histories — mirrors the CLI consensus reader.  Only the tree + alignment structure is used downstream
 *  (the windowed-MSD reward), so residue-decode fidelity is not load-bearing. */
export function readHistoryTrace(traceText: string, alphabet: Alphabet, decodeChar?: (c: string) => number): History[] {
    return traceText
        .split(/^\/\/\s*$/m)
        .map((r) => r.trim())
        .filter((r) => r.length > 0)
        .map((r) => parseStockholm(r + '\n//\n', alphabet, '-', decodeChar).history);
}

/** Reconstruct the (unrecorded) sample iterations from the run's thinning + burn-in.  Sample `k`
 *  (0-indexed) was recorded at MCMC iteration `burnIn + (k+1)·thinning` (the CLI trace-row convention). */
export function reconstructSampleIters(count: number, thinning: number, burnIn: number): number[] {
    const iters: number[] = [];
    for (let k = 0; k < count; k++) iters.push(burnIn + (k + 1) * thinning);
    return iters;
}

/** Result of {@link trainFromFiles} — the fitted weights + a small provenance summary. */
export interface HarnessResult {
    featureSchema: number;
    weights: number[];
    numMoves: number;
    numSamples: number;
    rewardMean: number;
    objectiveTrace: number[];
}

/** The full offline join+train over a (trajectory rows, sampled histories, sample iters) triple. */
export function trainFromData(
    rows: ReturnType<typeof readTrajectory>,
    samples: History[],
    sampleIters: number[],
    opts: { window?: number; rewardWeights?: [number, number, number] } & TrainOpts = {},
): HarnessResult {
    // `rewardWeights` [topology, branch, alignment] reshapes what the reward credits.  Default equal;
    // for the ATTACHMENT head (a topology move) use [1,0,0] so it is rewarded for topology displacement,
    // not the alignment-dominated composite (findings 2026-07-03).
    const { reward } = computeWindowedMSD(samples, { window: opts.window ?? 8, weights: opts.rewardWeights });
    const rowRewards = perMoveRewards(rows.map((r) => r.iter), reward, sampleIters);
    const examples = examplesFromRows(rows, rowRewards);
    const { w, rewardMean, objectiveTrace } = trainReinforce(examples, opts);
    // Refuse to silently emit a schema-mismatched model: the rows' feature schema must match the
    // featurizer the deploy side (`makeLinearResidualScorer` + `extractCandidateFeatures`) will use.
    const schema = rows.length > 0 ? rows[0].featureSchema : FEATURE_SCHEMA_VERSION;
    if (rows.some((r) => r.featureSchema !== schema)) {
        throw new Error('nn-train-run: trajectory rows mix feature-schema versions; re-log with one featurizer.');
    }
    return { featureSchema: schema, weights: Array.from(w), numMoves: rows.length, numSamples: samples.length, rewardMean, objectiveTrace };
}

/** Read the three input files + train.  `thinning`/`burnIn` reconstruct the sample iterations. */
export function trainFromFiles(
    trajPath: string, samplesPath: string, alphabet: Alphabet,
    opts: { thinning: number; burnIn: number; window?: number } & TrainOpts,
): HarnessResult {
    const rows = readTrajectory(trajPath);
    const samples = readHistoryTrace(fs.readFileSync(samplesPath, 'utf-8'), alphabet);
    const sampleIters = reconstructSampleIters(samples.length, opts.thinning, opts.burnIn);
    return trainFromData(rows, samples, sampleIters, opts);
}

// --- CLI-ish entry (tsx script; NOT the evolmoves CLI command surface). ---
if (isEntryModule(import.meta.url)) {
    const args = process.argv.slice(2);
    const positional = args.filter((a) => !a.startsWith('--'));
    const flag = (name: string, def?: string): string | undefined => {
        const i = args.indexOf(`--${name}`);
        return i >= 0 && i + 1 < args.length ? args[i + 1] : def;
    };
    if (positional.length < 3) {
        console.error('usage: nn-train-run.ts <traj.jsonl> <samples.stk> <model.json> [--out weights.json] [--thinning N] [--burn-in N] [--window W] [--lr R] [--epochs E]');
        process.exit(2);
    }
    const [trajPath, samplesPath, modelPath] = positional;
    const model = JSON.parse(fs.readFileSync(modelPath, 'utf-8'));
    const alphabet = alphabetFromModelJSON(model.alphabet);
    const res = trainFromFiles(trajPath, samplesPath, alphabet, {
        thinning: Number(flag('thinning', '10')), burnIn: Number(flag('burn-in', '0')),
        window: Number(flag('window', '8')), lr: Number(flag('lr', '0.05')), epochs: Number(flag('epochs', '200')),
    });
    const out = flag('out', 'weights.json')!;
    fs.writeFileSync(out, JSON.stringify({ featureSchema: res.featureSchema, weights: res.weights }, null, 2) + '\n');
    console.error(`nn-train-run: ${res.numMoves} moves, ${res.numSamples} samples → ${out} ` +
        `(schema ${res.featureSchema}, reward mean ${res.rewardMean.toFixed(4)})`);
}
