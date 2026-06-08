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

async function main() {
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
    const result = await runRecovery(config);
    const elapsed = (Date.now() - t0) / 1000;

    console.log(`# Elapsed: ${elapsed.toFixed(1)} s`);
    console.log('');
    console.log('Rep | mean_len | T/D chains | n/chain | p_topo | p_topo_T | p_topo_D | p_bl_CI | p_col | rHat_LL | rHat_topo | ESS_LL');
    console.log('----|----------|------------|---------|--------|----------|----------|---------|-------|---------|-----------|-------');
    for (const r of result.replicates) {
        const nTruth = r.nChains - r.nDisplacedChains;
        const pTopoT = Number.isFinite(r.pTruthTopologyTruthInit)
            ? r.pTruthTopologyTruthInit.toFixed(3).padStart(8) : '     N/A';
        const pTopoD = Number.isFinite(r.pTruthTopologyDisplaced)
            ? r.pTruthTopologyDisplaced.toFixed(3).padStart(8) : '     N/A';
        console.log(
            ` ${r.replicate.toString().padStart(2)} | ` +
            `${r.truthMeanSeqLen.toFixed(1).padStart(8)} | ` +
            `${nTruth.toString().padStart(3)}/${r.nDisplacedChains.toString().padStart(3)}    | ` +
            `${r.nPostBurnInSamplesPerChain.toString().padStart(7)} | ` +
            `${r.pTruthTopology.toFixed(3).padStart(6)} | ` +
            `${pTopoT} | ` +
            `${pTopoD} | ` +
            `${r.pBranchLenCI.toFixed(3).padStart(7)} | ` +
            `${r.pAlignColumn.toFixed(3).padStart(5)} | ` +
            `${r.rHatLogLikelihood.toFixed(2).padStart(7)} | ` +
            `${r.rHatTruthTopoIndicator.toFixed(2).padStart(9)} | ` +
            `${r.essLogLikelihood.toFixed(1).padStart(6)}`,
        );
    }
    console.log('');

    const pTopo = meanSE(result.replicates.map(x => x.pTruthTopology));
    const pBl = meanSE(result.replicates.map(x => x.pBranchLenCI));
    const pCol = meanSE(result.replicates.map(x => x.pAlignColumn));
    const rhLL = meanSE(result.replicates.map(x => x.rHatLogLikelihood));
    const rhTopo = meanSE(result.replicates.map(x => x.rHatTruthTopoIndicator));
    const essLL = meanSE(result.replicates.map(x => x.essLogLikelihood));
    const pTopoT = meanSE(result.replicates.map(x => x.pTruthTopologyTruthInit));
    const pTopoD = meanSE(result.replicates.map(x => x.pTruthTopologyDisplaced));
    console.log('Aggregate over all replicates (mean ± SE):');
    console.log(`  p_truth_topology     = ${pTopo.mean.toFixed(3)} ± ${pTopo.se.toFixed(3)} (n=${pTopo.n})`);
    console.log(`  p_topo (truth-init)  = ${pTopoT.mean.toFixed(3)} ± ${pTopoT.se.toFixed(3)} (n=${pTopoT.n})`);
    console.log(`  p_topo (displaced)   = ${pTopoD.mean.toFixed(3)} ± ${pTopoD.se.toFixed(3)} (n=${pTopoD.n})`);
    console.log(`  p_bl_CI              = ${pBl.mean.toFixed(3)} ± ${pBl.se.toFixed(3)} (n=${pBl.n})`);
    console.log(`  p_align_column       = ${pCol.mean.toFixed(3)} ± ${pCol.se.toFixed(3)} (n=${pCol.n})`);
    console.log(`  R̂(logL)             = ${rhLL.mean.toFixed(3)} ± ${rhLL.se.toFixed(3)} (n=${rhLL.n})`);
    console.log(`  R̂(truth_topo_ind)   = ${rhTopo.mean.toFixed(3)} ± ${rhTopo.se.toFixed(3)} (n=${rhTopo.n})`);
    console.log(`  ESS(logL) per chain  = ${essLL.mean.toFixed(1)} ± ${essLL.se.toFixed(1)} (n=${essLL.n})`);

    // Stratify by signal level: low_signal := mean_seq_len < SIGNAL_THRESHOLD.
    // Below this, the data carries < ~2 bits and topology recovery is
    // dominated by the prior + chain stickiness, not the kernel.
    const SIGNAL_THRESHOLD = 15;
    const hasSignal = result.replicates.filter(x => x.truthMeanSeqLen >= SIGNAL_THRESHOLD);
    const lowSignal = result.replicates.filter(x => x.truthMeanSeqLen < SIGNAL_THRESHOLD);
    function group(name: string, reps: typeof result.replicates) {
        if (reps.length === 0) {
            console.log(`  ${name}: 0 replicates`);
            return;
        }
        const t = meanSE(reps.map(x => x.pTruthTopology));
        const tT = meanSE(reps.map(x => x.pTruthTopologyTruthInit));
        const tD = meanSE(reps.map(x => x.pTruthTopologyDisplaced));
        const rh = meanSE(reps.map(x => x.rHatLogLikelihood));
        console.log(`  ${name} (n=${reps.length}, mean_len range ${Math.min(...reps.map(r => r.truthMeanSeqLen)).toFixed(1)}-${Math.max(...reps.map(r => r.truthMeanSeqLen)).toFixed(1)}):`);
        console.log(`    p_topo           = ${t.mean.toFixed(3)} ± ${t.se.toFixed(3)}`);
        console.log(`    p_topo (T-init)  = ${tT.mean.toFixed(3)} ± ${tT.se.toFixed(3)}`);
        console.log(`    p_topo (D-init)  = ${tD.mean.toFixed(3)} ± ${tD.se.toFixed(3)}`);
        console.log(`    R̂(logL)         = ${rh.mean.toFixed(3)} ± ${rh.se.toFixed(3)}`);
    }
    console.log('');
    console.log(`Stratified by signal (threshold mean_seq_len ≥ ${SIGNAL_THRESHOLD}):`);
    group('has_signal', hasSignal);
    group('low_signal', lowSignal);

    // Replica diagnostics, when present.  These come per-chain (each chain runs
    // a full ladder); the aggregation here averages over replicates and chains.
    const firstWithReplica = result.replicates.find(r => r.swapStatsAvg.length > 0);
    if (firstWithReplica) {
        console.log('');
        console.log('Replica diagnostics — averaged over chains × replicates:');
        // Swap acceptance per pair.
        const nPairs = firstWithReplica.swapStatsAvg.length;
        console.log('  Swap acceptance per adjacent rung pair:');
        for (let p = 0; p < nPairs; p++) {
            const rates = result.replicates
                .filter(r => r.swapStatsAvg.length > p)
                .map(r => r.swapStatsAvg[p].meanRate)
                .filter(x => Number.isFinite(x));
            const m = meanSE(rates);
            const Tlo = firstWithReplica.swapStatsAvg[p].T_sub_lo;
            const Thi = firstWithReplica.swapStatsAvg[p].T_sub_hi;
            const targetHit = m.mean >= 0.15 && m.mean <= 0.35 ? '  [in 15-35% target]' : '';
            console.log(`    pair ${p} (T_sub ${Tlo} ↔ ${Thi}): ${(m.mean * 100).toFixed(1)}% ± ${(m.se * 100).toFixed(1)}% ` +
                        `(n=${m.n})${targetHit}`);
        }
        // Per-rung length diagnostics.
        const nRungs = firstWithReplica.perRungAvg.length;
        console.log('  Per-rung max-branch & max-internal-seq-len (mean of per-iter max, max overall):');
        for (let ri = 0; ri < nRungs; ri++) {
            const T = firstWithReplica.perRungAvg[ri];
            const mmb = meanSE(result.replicates.map(r => r.perRungAvg[ri]?.meanMaxBranch).filter(x => Number.isFinite(x)));
            const mxb = meanSE(result.replicates.map(r => r.perRungAvg[ri]?.maxMaxBranch).filter(x => Number.isFinite(x)));
            const mil = meanSE(result.replicates.map(r => r.perRungAvg[ri]?.meanInternalSeqLen).filter(x => Number.isFinite(x)));
            console.log(`    rung ${ri} (T_sub=${T.T_sub}, T_ind=${T.T_indel}): ` +
                        `meanMaxBr=${mmb.mean.toFixed(2)}±${mmb.se.toFixed(2)} ` +
                        `maxMaxBr=${mxb.mean.toFixed(2)}±${mxb.se.toFixed(2)} ` +
                        `meanIntLen=${mil.mean.toFixed(0)}±${mil.se.toFixed(0)}`);
        }
    }
}

main().catch(e => { console.error(e); process.exit(1); });
