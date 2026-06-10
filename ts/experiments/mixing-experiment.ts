/**
 * Systematic mixing analysis framework.
 *
 * Runs multiple MCMC chains with different weight configurations
 * and computes diagnostics (ESS, R-hat, acceptance rates).
 */

import { History } from '../history';
import { Alphabet } from '../sequence';
import { TKF92Params } from '../tkf';
import { MCMCMoveWeights, MCMCConfig, MCMCResult, runMCMC } from '../mcmc-runner';
import { effectiveSampleSize, rHat, averageStdDevSplitFrequencies, perParameterESS } from '../diagnostics';

// ============================================================
// Types
// ============================================================

export type WeightConfig = {
    name: string;
    weights: MCMCMoveWeights;
};

export type MixingExperimentConfig = {
    name: string;
    description: string;
    params: TKF92Params;
    weightConfigs: WeightConfig[];
    numChains: number;
    numIterations: number;
    seeds: number[];
    thinning: number;
    bandWidth: number;
    subtreeExpansionProb: number;
    logScaleBound: number;
};

export type ChainResult = {
    seed: number;
    trace: MCMCResult['trace'];
    elapsedMs: number;
};

export type WeightConfigResult = {
    name: string;
    weights: MCMCMoveWeights;
    chains: ChainResult[];
    essLogLikelihood: number;
    rHatLogLikelihood: number;
    essPerSecond: number;
    asdsf: number;
    essPerParameter: Map<string, number>;
    acceptanceRates: Map<string, { accepted: number; proposed: number }>;
};

export type MixingExperimentResult = {
    name: string;
    description: string;
    weightConfigResults: WeightConfigResult[];
};

// ============================================================
// Runner
// ============================================================

/**
 * Run a mixing experiment: for each weight configuration, run multiple
 * independent chains and compute ESS and R-hat.
 *
 * @param initialHistory Starting history for all chains
 * @param config Experiment configuration
 * @returns Structured results with diagnostics
 */
export async function runMixingExperiment(
    initialHistory: History,
    config: MixingExperimentConfig
): Promise<MixingExperimentResult> {
    const weightConfigResults: WeightConfigResult[] = [];

    for (const wc of config.weightConfigs) {
        const chains: ChainResult[] = [];

        for (let c = 0; c < config.numChains; c++) {
            const seed = config.seeds[c % config.seeds.length];
            const mcmcConfig: MCMCConfig = {
                seed,
                numIterations: config.numIterations,
                params: config.params,
                moveWeights: wc.weights,
                subtreeExpansionProb: config.subtreeExpansionProb,
                bandWidth: config.bandWidth,
                thinning: config.thinning,
                logScaleBound: config.logScaleBound,
            };

            const result = await runMCMC(initialHistory, mcmcConfig);
            chains.push({
                seed,
                trace: result.trace,
                elapsedMs: result.elapsedMs,
            });
        }

        // Compute ESS for log-likelihood (average across chains)
        const llTraces = chains.map(c => c.trace.logLikelihood);
        const essValues = llTraces.map(t => effectiveSampleSize(t));
        const avgESS = essValues.reduce((s, v) => s + v, 0) / essValues.length;

        // Compute R-hat across chains
        const rHatLL = chains.length >= 2 ? rHat(llTraces) : NaN;

        // Compute ESS per second (average)
        const totalMs = chains.reduce((s, c) => s + c.elapsedMs, 0);
        const totalESS = essValues.reduce((s, v) => s + v, 0);
        const essPerSec = totalMs > 0 ? (totalESS / (totalMs / 1000)) : 0;

        // ASDSF across chains (using sampled histories)
        const chainHistories = chains.map(c => c.trace.sampledHistories);
        const asdsf = chainHistories.length >= 2
            ? averageStdDevSplitFrequencies(chainHistories)
            : NaN;

        // Per-parameter ESS (average across chains)
        const allParamESS = chains.map(c => perParameterESS(c.trace.sampledHistories));
        const mergedParamESS = new Map<string, number>();
        if (allParamESS.length > 0) {
            const allKeys = new Set<string>();
            for (const pe of allParamESS) for (const k of pe.keys()) allKeys.add(k);
            for (const k of allKeys) {
                const vals = allParamESS.map(pe => pe.get(k) || 0);
                mergedParamESS.set(k, vals.reduce((s, v) => s + v, 0) / vals.length);
            }
        }

        // Aggregate acceptance rates across chains
        const aggregatedRates = new Map<string, { accepted: number; proposed: number }>();
        for (const chain of chains) {
            for (const [move, stats] of chain.trace.acceptanceRates) {
                const existing = aggregatedRates.get(move) || { accepted: 0, proposed: 0 };
                existing.accepted += stats.accepted;
                existing.proposed += stats.proposed;
                aggregatedRates.set(move, existing);
            }
        }

        weightConfigResults.push({
            name: wc.name,
            weights: wc.weights,
            chains,
            essLogLikelihood: avgESS,
            rHatLogLikelihood: rHatLL,
            essPerSecond: essPerSec,
            asdsf,
            essPerParameter: mergedParamESS,
            acceptanceRates: aggregatedRates,
        });
    }

    return {
        name: config.name,
        description: config.description,
        weightConfigResults,
    };
}
