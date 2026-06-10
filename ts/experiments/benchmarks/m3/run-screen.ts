/**
 * M3 hyperparameter screen — Stage-1 driver (Plackett-Burman coarse screen).
 *
 * Runs the 12-point PB design (design.ts) on a single fixture (default F-std),
 * collecting the figure of merit ESS_LL/sec per design point, then computes the
 * marginal effect of each of the 7 factors and ranks them against a noise floor
 * estimated from the PB design's 4 unassigned (phantom) columns.
 *
 *   ESS_LL/sec(replicate) = essLogLikelihood / (elapsedMs/1000)
 *   metric(design point)  = mean over replicates
 *   effect(factor)        = mean(metric | factor high) − mean(metric | factor low)
 *   noise floor           = RMS of the 4 phantom-column "effects"
 *   survivor              = |effect| / noise floor above threshold
 *
 * Design points run SEQUENTIALLY (one runRecovery at a time) so each has the
 * box to itself and the wall-clock denominator is clean; chains within a point
 * run in parallel (the harness's existing per-chain worker pool).  A fixed
 * seedBase is shared across all design points so every setting is scored on the
 * SAME truths/seeds (common-random-numbers variance reduction).
 *
 * Reuses the unmodified recovery harness via `runRecovery`.
 *
 * Run:
 *   npx tsx ts/experiments/benchmarks/m3/run-screen.ts <stage> [outDir] [fixture]
 *     stage   = stage1 | smoke
 *     outDir  = /tmp/evolmoves-m3/<stage>   (default)
 *     fixture = F-std (default) | F-easy | F-hard | F-big | F-holdout
 *
 * Results are written incrementally to <outDir>/results.json (resume skips
 * design points already present); analysis to <outDir>/summary.md.
 */
import * as fs from 'fs';
import * as path from 'path';
import { runRecovery, RecoveryResult } from '../recovery';
import {
    FACTORS, FIXTURES, Fixture, Sizing, pb12Design, pb12DesignPoints,
    buildRecoveryConfig, describePoint, DesignPoint,
} from './design';

interface PointResult {
    runIndex: number;
    name: string;
    levels: DesignPoint;
    factorValues: Record<string, number>;
    // per-replicate arrays
    essPerSec: number[];
    pTopo: number[];
    rHatLL: number[];
    essLL: number[];
    elapsedSec: number[];
    meanSeqLen: number[];
    // aggregates
    meanEssPerSec: number;
    seEssPerSec: number;
    meanPTopo: number;
    meanRHatLL: number;
    failed: boolean;
    error?: string;
}

function mean(xs: number[]): number {
    const v = xs.filter(Number.isFinite);
    return v.length ? v.reduce((s, x) => s + x, 0) / v.length : NaN;
}
function se(xs: number[]): number {
    const v = xs.filter(Number.isFinite);
    if (v.length < 2) return NaN;
    const m = mean(v);
    return Math.sqrt(v.reduce((s, x) => s + (x - m) ** 2, 0) / (v.length - 1) / v.length);
}

const SIZINGS: Record<string, Sizing> = {
    // Stage 1: short coarse screen.  numChains=2 (R̂ + 2 ESS values), R=2 truths
    // (common across all 12 points), 2000 iter.  All-CPU ('neither') for the
    // cleanest per-setting cost timing — the screen ranks settings, and CPU
    // captures real per-iter cost differences (e.g. bandWidth) without Dawn
    // overhead.  Truth-init only (pure mixing-rate measurement).
    stage1: {
        // numChains=4 (vs the plan's "2"): at 4 ≪ 20 cores the chains still run
        // fully parallel, so wall-clock per point is unchanged, but the mean ESS
        // is averaged over 4 chains and R̂ is far more reliable — free precision.
        R: 2, numChains: 4, numIterations: 2000, burnIn: 500, thinning: 10,
        seedBase: 20260609, gpuPolicy: 'neither', numDisplacedChains: 0,
    },
    // Smoke: tiny end-to-end pipeline check (~minutes).
    smoke: {
        R: 1, numChains: 2, numIterations: 200, burnIn: 50, thinning: 5,
        seedBase: 20260609, gpuPolicy: 'neither', numDisplacedChains: 0,
    },
};

async function runPoint(
    stage: string, fixture: Fixture, point: DesignPoint, runIndex: number, sizing: Sizing, outDir: string,
): Promise<PointResult> {
    // Stage in the name so per-chain checkpoint dirs (/tmp/recovery-ckpt-<name>)
    // never collide across stages/fixtures (a smoke 200-iter ckpt must not be
    // resumed into a 2000-iter stage1 run).
    const name = `m3-${stage}-${fixture.label}-pb${runIndex.toString().padStart(2, '0')}`;
    const config = buildRecoveryConfig(name, fixture, point, sizing);
    const factorValues: Record<string, number> = {};
    FACTORS.forEach((f, i) => { factorValues[f.name] = point[i] > 0 ? f.high : f.low; });

    process.stderr.write(`\n[point ${runIndex + 1}/12] ${name}  ${describePoint(point)}\n`);
    let result: RecoveryResult | null = null;
    let failed = false, error: string | undefined;
    const t0 = Date.now();
    try {
        result = await runRecovery(config);
    } catch (e) {
        failed = true;
        error = (e as Error)?.stack ?? String(e);
        process.stderr.write(`[point ${runIndex + 1}/12] FAILED: ${error.slice(0, 300)}\n`);
    }
    const wallSec = ((Date.now() - t0) / 1000).toFixed(1);

    const essPerSec: number[] = [], pTopo: number[] = [], rHatLL: number[] = [];
    const essLL: number[] = [], elapsedSec: number[] = [], meanSeqLen: number[] = [];
    if (result) {
        for (const rep of result.replicates) {
            const sec = rep.elapsedMs / 1000;
            essPerSec.push(sec > 0 ? rep.essLogLikelihood / sec : NaN);
            pTopo.push(rep.pTruthTopology);
            rHatLL.push(rep.rHatLogLikelihood);
            essLL.push(rep.essLogLikelihood);
            elapsedSec.push(sec);
            meanSeqLen.push(rep.truthMeanSeqLen);
        }
        // Persist the raw RecoveryResult for this point.
        fs.writeFileSync(path.join(outDir, `${name}.result.json`), JSON.stringify(result, null, 1));
    }
    const pr: PointResult = {
        runIndex, name, levels: point, factorValues,
        essPerSec, pTopo, rHatLL, essLL, elapsedSec, meanSeqLen,
        meanEssPerSec: mean(essPerSec), seEssPerSec: se(essPerSec),
        meanPTopo: mean(pTopo), meanRHatLL: mean(rHatLL),
        failed, error,
    };
    process.stderr.write(
        `[point ${runIndex + 1}/12] done in ${wallSec}s  ` +
        `ESS/sec=${pr.meanEssPerSec.toFixed(3)}±${pr.seEssPerSec.toFixed(3)} ` +
        `pTopo=${pr.meanPTopo.toFixed(3)} rHat=${pr.meanRHatLL.toFixed(2)}` +
        `${failed ? ' [FAILED]' : ''}\n`);
    return pr;
}

/** Marginal effect of each PB column on a per-point metric. */
function columnEffects(pb: number[][], metricByRun: number[]): number[] {
    const nCols = pb[0].length;
    const eff: number[] = [];
    for (let c = 0; c < nCols; c++) {
        const plus: number[] = [], minus: number[] = [];
        for (let run = 0; run < pb.length; run++) {
            const v = metricByRun[run];
            if (!Number.isFinite(v)) continue;
            (pb[run][c] > 0 ? plus : minus).push(v);
        }
        eff.push(mean(plus) - mean(minus));
    }
    return eff;
}

function analyze(points: PointResult[], outDir: string, fixture: Fixture, sizing: Sizing): string {
    const pb = pb12Design();                       // 12 × 11
    const byRun = [...points].sort((a, b) => a.runIndex - b.runIndex);
    const essMetric = byRun.map(p => p.meanEssPerSec);
    const logEssMetric = byRun.map(p => Math.log(Math.max(p.meanEssPerSec, 1e-9)));
    const pTopoMetric = byRun.map(p => p.meanPTopo);

    const effEss = columnEffects(pb, essMetric);
    const effLogEss = columnEffects(pb, logEssMetric);
    const effPTopo = columnEffects(pb, pTopoMetric);

    // Noise floor = RMS of phantom-column (7..10) ESS/sec effects.
    const phantom = effEss.slice(FACTORS.length);
    const noiseRMS = Math.sqrt(mean(phantom.map(x => x * x)));
    const phantomMaxAbs = Math.max(...phantom.map(Math.abs));

    // Rank real factors (cols 0..6) by |effect|/noise.
    const ranked = FACTORS.map((f, c) => ({
        name: f.name, desc: f.desc, low: f.low, high: f.high,
        effEss: effEss[c], effLogEss: effLogEss[c], effPTopo: effPTopo[c],
        snr: Math.abs(effEss[c]) / (noiseRMS || NaN),
    })).sort((a, b) => b.snr - a.snr);

    // Markdown report.
    const L: string[] = [];
    L.push(`# M3 Stage 1 — Plackett-Burman coarse screen (${fixture.label})`);
    L.push('');
    L.push(`Fixture **${fixture.label}**: protein LG, λ=${fixture.lambda} μ=${fixture.mu} r=${fixture.r}, ` +
        `treeHeight=${fixture.treeHeight}, nLeaves=${fixture.nLeaves}, mean leaf L≈${fixture.meanLeafLen}, ` +
        `maxBranchLength=${fixture.maxBranchLength}.`);
    L.push('');
    L.push(`Sizing: R=${sizing.R} truths × numChains=${sizing.numChains} × ${sizing.numIterations} iter ` +
        `(burnIn ${sizing.burnIn}, thin ${sizing.thinning}), gpuPolicy=${sizing.gpuPolicy}, ` +
        `seedBase=${sizing.seedBase} (shared across all 12 points → common random numbers).`);
    L.push('');
    L.push('Figure of merit: **ESS_LL/sec** = ESS(logL) / wall-clock-sec, per replicate, mean over replicates.');
    L.push('');

    // Per-point table.
    L.push('## Design points');
    L.push('');
    L.push('| run | ' + FACTORS.map(f => f.name).join(' | ') + ' | ESS/sec | ±SE | pTopo | R̂_LL | meanL | fail |');
    L.push('|--|' + FACTORS.map(() => '--').join('|') + '|--|--|--|--|--|--|');
    for (const p of byRun) {
        const lv = p.levels.map(x => (x > 0 ? '+' : '−')).join(' | ');
        L.push(`| ${p.runIndex} | ${lv} | ${p.meanEssPerSec.toFixed(3)} | ${p.seEssPerSec.toFixed(3)} | ` +
            `${p.meanPTopo.toFixed(3)} | ${p.meanRHatLL.toFixed(2)} | ${mean(p.meanSeqLen ? p.meanSeqLen : [NaN]).toFixed(0)} | ${p.failed ? 'Y' : ''} |`);
    }
    L.push('');

    // Effect table.
    L.push('## Marginal effects on ESS_LL/sec (ranked by |effect| / noise)');
    L.push('');
    L.push(`Noise floor (RMS of ${11 - FACTORS.length} phantom-column effects) = **${noiseRMS.toFixed(4)}**; ` +
        `max |phantom| = ${phantomMaxAbs.toFixed(4)}.`);
    L.push('');
    L.push('| factor | low→high | Δ ESS/sec | Δ log ESS/sec | Δ pTopo | \\|Δ\\|/noise | survives? |');
    L.push('|--|--|--|--|--|--|--|');
    for (const r of ranked) {
        const survives = r.snr >= 1.5 ? '**yes**' : (r.snr >= 1.0 ? 'maybe' : 'no');
        L.push(`| ${r.name} (${r.desc}) | ${r.low}→${r.high} | ${r.effEss.toFixed(4)} | ` +
            `${r.effLogEss.toFixed(3)} | ${r.effPTopo.toFixed(4)} | ${r.snr.toFixed(2)} | ${survives} |`);
    }
    L.push('');
    L.push('Phantom-column effects (inert axes, for reference): ' +
        phantom.map((x, i) => `c${FACTORS.length + i}=${x.toFixed(4)}`).join(', '));
    L.push('');
    const survivors = ranked.filter(r => r.snr >= 1.5).map(r => r.name);
    const maybe = ranked.filter(r => r.snr >= 1.0 && r.snr < 1.5).map(r => r.name);
    L.push(`**Survivors (|effect|/noise ≥ 1.5): ${survivors.length ? survivors.join(', ') : '(none)'}**` +
        (maybe.length ? `  ·  borderline (≥1.0): ${maybe.join(', ')}` : ''));
    L.push('');
    L.push('_Note: with R=2 truths the phantom noise floor is coarse; borderline axes carry into Stage 2 ' +
        'rather than being dropped, per the plan\'s "reduce 7 → 2-3" guidance._');

    const md = L.join('\n');
    fs.writeFileSync(path.join(outDir, 'summary.md'), md);
    fs.writeFileSync(path.join(outDir, 'effects.json'), JSON.stringify({
        fixture, sizing, effEss, effLogEss, effPTopo, noiseRMS, phantomMaxAbs, ranked,
    }, null, 1));
    return md;
}

async function main() {
    const stage = process.argv[2] ?? 'stage1';
    const outDir = process.argv[3] ?? `/tmp/evolmoves-m3/${stage}`;
    const fixtureName = process.argv[4] ?? 'F-std';
    const sizing = SIZINGS[stage];
    if (!sizing) { console.error(`unknown stage '${stage}' (stage1|smoke)`); process.exit(1); }
    const fixture = FIXTURES[fixtureName];
    if (!fixture) { console.error(`unknown fixture '${fixtureName}'`); process.exit(1); }

    fs.mkdirSync(outDir, { recursive: true });
    const resultsPath = path.join(outDir, 'results.json');
    let points: PointResult[] = fs.existsSync(resultsPath)
        ? JSON.parse(fs.readFileSync(resultsPath, 'utf-8'))
        : [];
    const doneRuns = new Set(points.map(p => p.runIndex));

    const designPoints = pb12DesignPoints();
    console.log(`# M3 ${stage} screen on ${fixture.label}: ${designPoints.length} PB design points`);
    console.log(`# outDir=${outDir}  (resuming: ${doneRuns.size} points already done)`);

    const t0 = Date.now();
    for (let i = 0; i < designPoints.length; i++) {
        if (doneRuns.has(i)) { process.stderr.write(`[point ${i + 1}/12] skip (already done)\n`); continue; }
        const pr = await runPoint(stage, fixture, designPoints[i], i, sizing, outDir);
        points.push(pr);
        points.sort((a, b) => a.runIndex - b.runIndex);
        fs.writeFileSync(resultsPath, JSON.stringify(points, null, 1));
    }
    const totalMin = ((Date.now() - t0) / 60000).toFixed(1);
    console.log(`# all points done in ${totalMin} min`);

    const md = analyze(points, outDir, fixture, sizing);
    console.log('');
    console.log(md);
}

main().catch(e => { console.error(e); process.exit(1); });
