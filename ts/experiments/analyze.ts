/**
 * Analysis script for mixing experiment results.
 *
 * Reads a MixingExperimentResult and outputs a summary table.
 *
 * Usage: npx ts-node ts/experiments/analyze.ts <results.json>
 */

import { MixingExperimentResult } from './mixing-experiment';
import * as fs from 'fs';

function formatRate(accepted: number, proposed: number): string {
    if (proposed === 0) return '  -  ';
    return `${(100 * accepted / proposed).toFixed(1)}%`;
}

function analyzeResult(result: MixingExperimentResult): void {
    console.log(`\n=== ${result.name} ===`);
    console.log(result.description);
    console.log('');

    // Summary table
    const header = [
        'Config'.padEnd(20),
        'ESS(LL)'.padStart(8),
        'ESS/s'.padStart(10),
        'R-hat'.padStart(8),
        'ASDSF'.padStart(8),
        'Align%'.padStart(8),
        'SPRA%'.padStart(8),
        'SPR%'.padStart(8),
        'Scale%'.padStart(8),
        'Slide%'.padStart(8),
    ].join(' ');
    console.log(header);
    console.log('-'.repeat(header.length));

    let bestConfig = '';
    let bestESSPerSec = -Infinity;

    for (const wcr of result.weightConfigResults) {
        const rates = wcr.acceptanceRates;
        const getRate = (move: string) => {
            const s = rates.get(move);
            return s ? formatRate(s.accepted, s.proposed) : '  -  ';
        };

        const row = [
            wcr.name.padEnd(20),
            wcr.essLogLikelihood.toFixed(1).padStart(8),
            wcr.essPerSecond.toFixed(1).padStart(10),
            (isNaN(wcr.rHatLogLikelihood) ? 'N/A' : wcr.rHatLogLikelihood.toFixed(3)).padStart(8),
            (isNaN(wcr.asdsf) ? 'N/A' : wcr.asdsf.toFixed(4)).padStart(8),
            getRate('alignSubtree').padStart(8),
            getRate('pruneGraftAlign').padStart(8),
            getRate('pruneGraft').padStart(8),
            getRate('treeScale').padStart(8),
            getRate('branchSlide').padStart(8),
        ].join(' ');
        console.log(row);

        if (wcr.essPerSecond > bestESSPerSec) {
            bestESSPerSec = wcr.essPerSecond;
            bestConfig = wcr.name;
        }
    }

    console.log('');
    console.log(`Best mixing (by ESS/s): ${bestConfig} (${bestESSPerSec.toFixed(1)} ESS/s)`);

    // Per-parameter ESS breakdown
    for (const wcr of result.weightConfigResults) {
        if (wcr.essPerParameter && wcr.essPerParameter.size > 0) {
            console.log(`\nPer-parameter ESS for "${wcr.name}":`);
            for (const [param, ess] of wcr.essPerParameter) {
                console.log(`  ${param.padEnd(25)} ${ess.toFixed(1)}`);
            }
        }
    }
}

// Main
if (process.argv.length >= 3) {
    const filePath = process.argv[2];
    const data = JSON.parse(fs.readFileSync(filePath, 'utf-8'));
    // Restore Map types from JSON
    for (const wcr of data.weightConfigResults) {
        if (!(wcr.acceptanceRates instanceof Map)) {
            wcr.acceptanceRates = new Map(Object.entries(wcr.acceptanceRates));
        }
        if (wcr.essPerParameter && !(wcr.essPerParameter instanceof Map)) {
            wcr.essPerParameter = new Map(Object.entries(wcr.essPerParameter));
        }
        for (const chain of wcr.chains) {
            if (!(chain.trace.acceptanceRates instanceof Map)) {
                chain.trace.acceptanceRates = new Map(Object.entries(chain.trace.acceptanceRates));
            }
        }
    }
    analyzeResult(data as MixingExperimentResult);
} else {
    console.log('Usage: npx ts-node ts/experiments/analyze.ts <results.json>');
}

export { analyzeResult };
