/**
 * CI / benchmark driver: load a JSON config, simulate a synthetic
 * 4-leaf history from the prior, run `runMixingExperiment`, dump
 * machine-readable results.
 *
 * Usage:
 *   npx ts-node ts/experiments/run-config.ts \
 *     --config ts/experiments/configs/ci-smoke.json \
 *     --out results.json
 *
 * The simulated "ground truth" is a 4-leaf binary tree
 * `((A:0.5,B:0.5)P:0.5,(C:0.5,D:0.5)Q:0.5)R;` (height ≈ 0.5,
 * uniform branch lengths) with sequences drawn from a JC DNA TKF92
 * prior (λ=0.02, μ=0.025, r=0.5).  This sits at the bottom-left
 * corner of the §3.1 sweep grid: small enough to run in CI in tens
 * of seconds, large enough to exercise all five MCMC moves.
 */
import * as fs from 'fs';
import * as path from 'path';
import {
    runMixingExperiment, MixingExperimentConfig,
} from './mixing-experiment';
import { History } from '../history';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { parseNewick } from '../tree';
import { SimulateHistory } from '../simulator';
import { seededRNG } from '../rng';
import { isValidHistory } from '../history';

const dnaAlphabet: Alphabet = ['A', 'C', 'G', 'T'];

function dnaTKFParams(): TKF92Params {
    const mapping = createDummyAlphabetMapping(dnaAlphabet);
    const matrix = new DenseRateMatrix(mapping);
    for (let i = 0; i < 4; i++) {
        for (let j = 0; j < 4; j++) {
            if (i !== j) matrix.setRate(i, j, 0.1);
        }
    }
    matrix.setNegativeDiagonal();
    return { sub: matrix, indel: { lambda: 0.02, mu: 0.025, r: 0.5 } };
}

function buildSyntheticHistory(seed: number): History {
    const newick = '((A:0.5,B:0.5)P:0.5,(C:0.5,D:0.5)Q:0.5)R;';
    const { tree, branchLengths, nodeNames } = parseNewick(newick);
    const nodeToName = new Map<number, string>();
    const nameToNode = new Map<string, number>();
    nodeNames.forEach((name, idx) => {
        nodeToName.set(idx, name);
        nameToNode.set(name, idx);
    });
    const rng = seededRNG(seed);
    const params = dnaTKFParams();
    const root = nameToNode.get('R')!;
    const history = SimulateHistory(
        rng, tree, branchLengths, root,
        { nodeToName, nameToNode }, params,
    );
    if (!isValidHistory(history)) {
        throw new Error('synthetic history failed isValidHistory');
    }
    return history;
}

interface ConfigJson {
    name: string;
    description: string;
    numChains: number;
    numIterations: number;
    seeds: number[];
    thinning: number;
    bandWidth: number;
    subtreeExpansionProb: number;
    logScaleBound: number;
    weightConfigs: Array<{
        name: string;
        weights: {
            alignSubtree: number;
            pruneGraftAlign: number;
            pruneGraft: number;
            treeScale: number;
            branchSlide: number;
        };
    }>;
}

function parseArgs(): { configPath: string; outPath: string } {
    const args = process.argv.slice(2);
    let configPath = '';
    let outPath = '';
    for (let i = 0; i < args.length; i++) {
        if (args[i] === '--config') configPath = args[++i];
        else if (args[i] === '--out') outPath = args[++i];
    }
    if (!configPath || !outPath) {
        // eslint-disable-next-line no-console
        console.error(
            'Usage: ts-node ts/experiments/run-config.ts '
            + '--config <path> --out <path>',
        );
        process.exit(2);
    }
    return { configPath, outPath };
}

async function main(): Promise<void> {
    const { configPath, outPath } = parseArgs();
    const cfgJson = JSON.parse(
        fs.readFileSync(configPath, 'utf8'),
    ) as ConfigJson;
    // eslint-disable-next-line no-console
    console.log(`Running config '${cfgJson.name}': ${cfgJson.description}`);
    const params = dnaTKFParams();
    const history = buildSyntheticHistory(20260507);
    const expConfig: MixingExperimentConfig = {
        ...cfgJson,
        params,
        bandWidth: cfgJson.bandWidth === -1 ? Infinity : cfgJson.bandWidth,
    };
    const result = await runMixingExperiment(history, expConfig);

    // Strip large arrays before serialising — the trace's
    // sampledHistories blow up the JSON; the diagnostics already
    // summarise what we want.
    const summary = {
        configName: cfgJson.name,
        configDescription: cfgJson.description,
        runName: result.name,
        runDescription: result.description,
        weightConfigResults: result.weightConfigResults.map(wc => ({
            name: wc.name,
            weights: wc.weights,
            essLogLikelihood: wc.essLogLikelihood,
            rHatLogLikelihood: wc.rHatLogLikelihood,
            essPerSecond: wc.essPerSecond,
            asdsf: wc.asdsf,
            essPerParameter: Object.fromEntries(wc.essPerParameter),
            acceptanceRates: Object.fromEntries(
                Array.from(wc.acceptanceRates.entries()).map(
                    ([m, s]) => [m, {
                        accepted: s.accepted,
                        proposed: s.proposed,
                        rate: s.proposed > 0 ? s.accepted / s.proposed : 0,
                    }],
                ),
            ),
            chainSummary: wc.chains.map(c => ({
                seed: c.seed,
                elapsedMs: c.elapsedMs,
                logLikelihoodFinal:
                    c.trace.logLikelihood[c.trace.logLikelihood.length - 1],
                logLikelihoodMean:
                    c.trace.logLikelihood.reduce((s, v) => s + v, 0)
                    / Math.max(1, c.trace.logLikelihood.length),
                burnInRecords: c.trace.burnInRecords,
            })),
        })),
        timestamp: new Date().toISOString(),
    };
    fs.mkdirSync(path.dirname(outPath), { recursive: true });
    fs.writeFileSync(outPath, JSON.stringify(summary, null, 2));
    // eslint-disable-next-line no-console
    console.log(`Wrote ${outPath}`);
}

void main();
