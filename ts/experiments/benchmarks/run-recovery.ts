/**
 * CLI driver for the Tier 2.1 recovery harness.
 *
 * Usage:
 *   npx tsx ts/experiments/benchmarks/run-recovery.ts <config.json>
 *
 * Prints a per-replicate table and aggregate statistics (mean ± SE
 * over replicates) for the three recovery metrics.
 */
import * as fs from 'fs';
import * as path from 'path';
import { runRecovery, RecoveryConfig } from './recovery';

function meanSE(xs: number[]): { mean: number; se: number; n: number } {
    const valid = xs.filter(x => Number.isFinite(x));
    const n = valid.length;
    if (n === 0) return { mean: NaN, se: NaN, n: 0 };
    const mean = valid.reduce((s, v) => s + v, 0) / n;
    if (n < 2) return { mean, se: NaN, n };
    const variance = valid.reduce((s, v) => s + (v - mean) ** 2, 0) / (n - 1);
    return { mean, se: Math.sqrt(variance / n), n };
}

function main() {
    const configPath = process.argv[2];
    if (!configPath) {
        console.error('Usage: run-recovery.ts <config.json>');
        process.exit(1);
    }
    const config: RecoveryConfig = JSON.parse(
        fs.readFileSync(path.resolve(configPath), 'utf-8'),
    );
    console.log(`# Recovery experiment: ${config.name}`);
    if (config.description) console.log(`# ${config.description}`);
    console.log(`# nLeaves=${config.nLeaves} treeHeight=${config.treeHeight} λ=${config.lambda} μ=${config.mu} r=${config.r}`);
    console.log(`# R=${config.R} numIter=${config.numIterations} burnIn=${config.burnIn} thin=${config.thinning}`);
    console.log('');

    const t0 = Date.now();
    const result = runRecovery(config);
    const elapsed = (Date.now() - t0) / 1000;

    console.log(`# Elapsed: ${elapsed.toFixed(1)} s`);
    console.log('');
    console.log('Rep | mean_len | chains | n/chain | p_topo | p_bl_CI | p_col | rHat_LL | rHat_topo | ESS_LL | logL_truth');
    console.log('----|----------|--------|---------|--------|---------|-------|---------|-----------|--------|------------');
    for (const r of result.replicates) {
        console.log(
            ` ${r.replicate.toString().padStart(2)} | ` +
            `${r.truthMeanSeqLen.toFixed(1).padStart(8)} | ` +
            `${r.nChains.toString().padStart(6)} | ` +
            `${r.nPostBurnInSamplesPerChain.toString().padStart(7)} | ` +
            `${r.pTruthTopology.toFixed(3).padStart(6)} | ` +
            `${r.pBranchLenCI.toFixed(3).padStart(7)} | ` +
            `${r.pAlignColumn.toFixed(3).padStart(5)} | ` +
            `${r.rHatLogLikelihood.toFixed(2).padStart(7)} | ` +
            `${r.rHatTruthTopoIndicator.toFixed(2).padStart(9)} | ` +
            `${r.essLogLikelihood.toFixed(1).padStart(6)} | ` +
            `${r.truthLogLikelihood.toFixed(2).padStart(9)}`,
        );
    }
    console.log('');

    const pTopo = meanSE(result.replicates.map(x => x.pTruthTopology));
    const pBl = meanSE(result.replicates.map(x => x.pBranchLenCI));
    const pCol = meanSE(result.replicates.map(x => x.pAlignColumn));
    const rhLL = meanSE(result.replicates.map(x => x.rHatLogLikelihood));
    const rhTopo = meanSE(result.replicates.map(x => x.rHatTruthTopoIndicator));
    const essLL = meanSE(result.replicates.map(x => x.essLogLikelihood));
    console.log('Aggregate (mean ± SE over replicates):');
    console.log(`  p_truth_topology     = ${pTopo.mean.toFixed(3)} ± ${pTopo.se.toFixed(3)} (n=${pTopo.n})`);
    console.log(`  p_bl_CI              = ${pBl.mean.toFixed(3)} ± ${pBl.se.toFixed(3)} (n=${pBl.n})`);
    console.log(`  p_align_column       = ${pCol.mean.toFixed(3)} ± ${pCol.se.toFixed(3)} (n=${pCol.n})`);
    console.log(`  R̂(logL)             = ${rhLL.mean.toFixed(3)} ± ${rhLL.se.toFixed(3)} (n=${rhLL.n})`);
    console.log(`  R̂(truth_topo_ind)   = ${rhTopo.mean.toFixed(3)} ± ${rhTopo.se.toFixed(3)} (n=${rhTopo.n})`);
    console.log(`  ESS(logL) per chain  = ${essLL.mean.toFixed(1)} ± ${essLL.se.toFixed(1)} (n=${essLL.n})`);
}

main();
