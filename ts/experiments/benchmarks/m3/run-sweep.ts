/**
 * M3 hyperparameter screen — Stage-2 focused sweep / Stage-3 robustness.
 *
 * After Stage 1 (run-screen.ts) reduces the 7 axes to the 2-3 that move
 * ESS_LL/sec, this runs a full-factorial grid over the surviving axes (with the
 * non-surviving axes held at their Stage-1 winners) across multiple fixtures,
 * then ranks grid points on the joint (ESS_LL/sec, pTopo) Pareto frontier.
 *
 * Stage 3 is the same machinery pointed at the single F-holdout (12-leaf)
 * fixture with only the top-3 grid points (set SWEEP.onlyPoints).
 *
 * The sweep is parameterized by the `SWEEP` constant below, which is filled in
 * from the Stage-1 result.  Grid points run SEQUENTIALLY (clean per-point
 * timing); chains within a point run in parallel.  A fixed seedBase is shared
 * (common random numbers).
 *
 * Run:
 *   npx tsx ts/experiments/benchmarks/m3/run-sweep.ts stage2 [outDir]
 *   npx tsx ts/experiments/benchmarks/m3/run-sweep.ts stage3 [outDir]
 *
 * Results written incrementally to <outDir>/results.json (resume skips done
 * cells); analysis to <outDir>/summary.md + pareto.json.
 */
import * as fs from 'fs';
import * as path from 'path';
import { runRecovery, RecoveryResult } from '../recovery';
import {
    FIXTURES, Fixture, Sizing, FactorValueMap, gridValueMaps, buildConfigFromValues,
} from './design';

// ----------------------------------------------------------------------------
// Sweep specification — EDIT after Stage 1 (axes/held) and Stage 2 (top points).
// ----------------------------------------------------------------------------

interface SweepSpec {
    /** Surviving axes to grid over (names from design.FACTORS). */
    axes: string[];
    /** Held values for the non-swept axes (Stage-1 winners). */
    held: FactorValueMap;
    /** Fixtures to evaluate each grid point on. */
    fixtures: string[];
    /** Run sizing. */
    sizing: Sizing;
    /** Stage-3: restrict to these explicit grid points (each a full value map);
     *  when set, `axes`/`held` are ignored for point generation. */
    onlyPoints?: FactorValueMap[];
}

// Stage-2 sizing.  numChains=4 = 2 truth-init + 2 displaced-init (5 forced PGA
// moves off truth).  Displaced chains make pTopo a genuine topology-MIXING test
// (recover truth from a wrong start) rather than a "sit still" reward.  5000 iter
// is the plan's Stage-2 length; gpuPolicy='neither' keeps per-setting cost timing
// clean (the ESS/sec denominator).
const STAGE2_SIZING: Sizing = {
    // seedBase 20260612: rep-0 truths all non-degenerate AND near target
    // (F-easy 175, F-std 196, F-hard 129, F-big 89 mean leaf L) — medium signal,
    // the sweet spot for displaced-pTopo discrimination.  Picked via pick-seed.ts
    // because the TKF92 length distribution is heavy-tailed, so a careless seed
    // draws a degenerate L≈10 truth (20260610 did — caught at first-cell check).
    R: 1, numChains: 4, numIterations: 5000, burnIn: 1000, thinning: 25,
    seedBase: 20260612, gpuPolicy: 'neither',
    numDisplacedChains: 2, initPerturbationMoves: 5,
};

// Stage-1 survivors (|effect|/noise ≥ 1.5): wAlign, subExp, wPGA — all NEGATIVE
// on ESS/sec (expensive alignment moves).  wTS borderline (+, helps).  band,
// logScl, wPG below noise.  Stage 2 grids the top two (wAlign × subExp, 4×4 from
// GRID_LEVELS); wPGA held at the pivot 0.5; wTS held at 1.0 (its + effect);
// band at the cheaper 24 (no effect at F-std); logScl/wPG at 0.5.  All 4 fixtures
// so the subExp × tree-size interaction (F-big, plan question 7) is captured.
const SWEEPS: Record<string, SweepSpec> = {
    stage2: {
        axes: ['wAlign', 'subExp'],
        held: { wPGA: 0.5, wTS: 1.0, wPG: 0.5, band: 24, logScl: 0.5 },
        // F-hard first: hardest topology recovery ⇒ the fixture most likely to
        // make displaced-pTopo discriminate across settings; surface that early
        // (cells 0-3 sweep wAlign at subExp=0.2). Run is fully resumable, so if
        // pTopo saturates I stop, strengthen the displacement, and relaunch.
        fixtures: ['F-hard', 'F-std', 'F-big', 'F-easy'],
        sizing: STAGE2_SIZING,
    },
    stage3: {
        // F-holdout (12-leaf) robustness: the Stage-2 top-3 by joint
        // (ESS/sec, displaced-pTopo) rank-sum.  onlyPoints bypasses the grid +
        // held-merge, so each is a COMPLETE 7-factor map (held values inlined).
        // seedBase 20260611 is a FRESH instance (F-holdout mean leaf L≈307,
        // non-degenerate) ⇒ a genuine cross-instance check, not the Stage-2 seed.
        axes: [],
        held: {},
        fixtures: ['F-holdout'],
        sizing: { ...STAGE2_SIZING, seedBase: 20260611 },
        onlyPoints: [
            { wAlign: 0.5, subExp: 0.2, wPGA: 0.5, wTS: 1.0, wPG: 0.5, band: 24, logScl: 0.5 }, // pt0 winner
            { wAlign: 1.0, subExp: 0.4, wPGA: 0.5, wTS: 1.0, wPG: 0.5, band: 24, logScl: 0.5 }, // pt5 balanced
            { wAlign: 2.0, subExp: 0.2, wPGA: 0.5, wTS: 1.0, wPG: 0.5, band: 24, logScl: 0.5 }, // pt8 higher-align
        ],
    },
    // Tiny end-to-end validation of the sweep path (grid gen + displaced-pTopo
    // collection + Pareto + markdown).  ~1 min.
    smoke2: {
        axes: ['wAlign'],
        held: { subExp: 0.6, wPGA: 0.5, wTS: 1.0, wPG: 0.5, band: 24, logScl: 0.5 },
        fixtures: ['F-std'],
        sizing: {
            R: 1, numChains: 2, numIterations: 200, burnIn: 50, thinning: 5,
            seedBase: 20260699, gpuPolicy: 'neither', numDisplacedChains: 1, initPerturbationMoves: 3,
        },
    },
};

// ----------------------------------------------------------------------------

interface CellResult {
    fixture: string;
    pointIndex: number;
    values: FactorValueMap;
    essPerSec: number;       // mean over replicates
    pTopo: number;           // pooled (all chains)
    pTopoDisplaced: number;  // displaced-init chains: the topology-MIXING signal
    pTopoTruth: number;      // truth-init chains: sanity (should stay high)
    rHatLL: number;
    essLL: number;
    elapsedSec: number;
    meanSeqLen: number;
    failed: boolean;
    error?: string;
}

function mean(xs: number[]): number {
    const v = xs.filter(Number.isFinite);
    return v.length ? v.reduce((s, x) => s + x, 0) / v.length : NaN;
}

/** Stable key for a value map (sorted factor=value), for resume + grouping. */
function pointKey(v: FactorValueMap): string {
    return Object.keys(v).sort().map(k => `${k}=${v[k]}`).join(',');
}

async function runCell(
    stage: string, fixture: Fixture, values: FactorValueMap, pointIndex: number,
    sizing: Sizing, outDir: string,
): Promise<CellResult> {
    const name = `m3-${stage}-${fixture.label}-p${pointIndex.toString().padStart(3, '0')}`;
    const config = buildConfigFromValues(name, fixture, values, sizing);
    process.stderr.write(`\n[${fixture.label} p${pointIndex}] ${pointKey(values)}\n`);
    let result: RecoveryResult | null = null;
    let failed = false, error: string | undefined;
    const t0 = Date.now();
    try {
        result = await runRecovery(config);
    } catch (e) {
        failed = true; error = (e as Error)?.stack ?? String(e);
        process.stderr.write(`[${fixture.label} p${pointIndex}] FAILED: ${error.slice(0, 300)}\n`);
    }
    const wallSec = ((Date.now() - t0) / 1000).toFixed(1);

    const essPerSec: number[] = [], pTopo: number[] = [], rHatLL: number[] = [];
    const pTopoDisp: number[] = [], pTopoTruth: number[] = [];
    const essLL: number[] = [], elapsedSec: number[] = [], meanSeqLen: number[] = [];
    if (result) {
        for (const rep of result.replicates) {
            const sec = rep.elapsedMs / 1000;
            essPerSec.push(sec > 0 ? rep.essLogLikelihood / sec : NaN);
            pTopo.push(rep.pTruthTopology);
            pTopoDisp.push(rep.pTruthTopologyDisplaced);
            pTopoTruth.push(rep.pTruthTopologyTruthInit);
            rHatLL.push(rep.rHatLogLikelihood);
            essLL.push(rep.essLogLikelihood);
            elapsedSec.push(sec);
            meanSeqLen.push(rep.truthMeanSeqLen);
        }
        fs.writeFileSync(path.join(outDir, `${name}.result.json`), JSON.stringify(result, null, 1));
    }
    const cr: CellResult = {
        fixture: fixture.label, pointIndex, values,
        essPerSec: mean(essPerSec), pTopo: mean(pTopo),
        pTopoDisplaced: mean(pTopoDisp), pTopoTruth: mean(pTopoTruth), rHatLL: mean(rHatLL),
        essLL: mean(essLL), elapsedSec: mean(elapsedSec), meanSeqLen: mean(meanSeqLen),
        failed, error,
    };
    process.stderr.write(
        `[${fixture.label} p${pointIndex}] done in ${wallSec}s  ` +
        `ESS/sec=${cr.essPerSec.toFixed(3)} pTopoD=${cr.pTopoDisplaced.toFixed(3)} ` +
        `pTopoT=${cr.pTopoTruth.toFixed(3)} rHat=${cr.rHatLL.toFixed(2)}` +
        `${failed ? ' [FAILED]' : ''}\n`);
    return cr;
}

/** Non-dominated (Pareto) subset maximizing both x and y. */
function paretoFrontier<T>(items: T[], x: (t: T) => number, y: (t: T) => number): T[] {
    return items.filter(a =>
        !items.some(b => b !== a && x(b) >= x(a) && y(b) >= y(a) && (x(b) > x(a) || y(b) > y(a))));
}

interface AggPoint {
    pointIndex: number;
    values: FactorValueMap;
    meanEssPerSec: number;     // across fixtures
    minEssPerSec: number;
    meanPTopoDisp: number;     // displaced-init topology recovery (the mixing signal)
    minPTopoDisp: number;
    meanPTopoTruth: number;    // truth-init sanity (should stay high)
    perFixture: Record<string, { essPerSec: number; pTopoDisp: number; pTopoTruth: number; rHatLL: number }>;
}

function analyze(cells: CellResult[], outDir: string, spec: SweepSpec): string {
    // Group by grid point (pointIndex), aggregate across fixtures.
    const byPoint = new Map<number, CellResult[]>();
    for (const c of cells) {
        if (!byPoint.has(c.pointIndex)) byPoint.set(c.pointIndex, []);
        byPoint.get(c.pointIndex)!.push(c);
    }
    const agg: AggPoint[] = [];
    for (const [pi, cs] of byPoint) {
        const perFixture: AggPoint['perFixture'] = {};
        for (const c of cs) perFixture[c.fixture] = {
            essPerSec: c.essPerSec, pTopoDisp: c.pTopoDisplaced, pTopoTruth: c.pTopoTruth, rHatLL: c.rHatLL,
        };
        const ess = cs.map(c => c.essPerSec);
        const topD = cs.map(c => c.pTopoDisplaced);
        const topT = cs.map(c => c.pTopoTruth);
        const finite = (xs: number[]) => xs.filter(Number.isFinite);
        agg.push({
            pointIndex: pi, values: cs[0].values,
            meanEssPerSec: mean(ess), minEssPerSec: Math.min(...finite(ess)),
            meanPTopoDisp: mean(topD), minPTopoDisp: finite(topD).length ? Math.min(...finite(topD)) : NaN,
            meanPTopoTruth: mean(topT),
            perFixture,
        });
    }
    // Joint Pareto frontier on (mean ESS/sec, mean DISPLACED pTopo).  Displaced
    // pTopo is the real topology-mixing signal: truth-init pTopo just rewards a
    // chain that never proposes a topology change (degenerate), so the ESS-only
    // optimum of "starve the alignment moves" would win on truth-init pTopo but
    // is correctly penalized on displaced pTopo (it can't recover truth).
    const frontier = paretoFrontier(agg, p => p.meanEssPerSec, p => p.meanPTopoDisp)
        .sort((a, b) => b.meanEssPerSec - a.meanEssPerSec);
    const byEss = [...agg].sort((a, b) => b.meanEssPerSec - a.meanEssPerSec);
    const byTopo = [...agg].sort((a, b) => b.meanPTopoDisp - a.meanPTopoDisp);
    const rank = (p: AggPoint) => byEss.indexOf(p) + byTopo.indexOf(p);
    // Top-3 by joint (ESS/sec, displaced-pTopo) rank-sum over ALL grid points —
    // NOT restricted to the strict Pareto frontier, which can collapse to a
    // single dominating point (it did in Stage 2).  The frontier is still ★'d in
    // the per-point table above.
    const top3 = [...agg].sort((a, b) => rank(a) - rank(b)).slice(0, 3);

    const L: string[] = [];
    L.push(`# M3 sweep — focused grid (${spec.fixtures.join(', ')})`);
    L.push('');
    L.push(`Axes: ${spec.axes.join(', ') || '(explicit points)'}; held: ${JSON.stringify(spec.held)}.`);
    L.push(`Sizing: R=${spec.sizing.R} × numChains=${spec.sizing.numChains} ` +
        `(${spec.sizing.numDisplacedChains ?? 0} displaced) × ${spec.sizing.numIterations} iter, ` +
        `gpuPolicy=${spec.sizing.gpuPolicy}, seedBase=${spec.sizing.seedBase}.`);
    L.push('');
    L.push('Pareto on (mean **ESS_LL/sec**, mean **displaced-init pTopo**). Displaced pTopo = ' +
        'topology recovery from a wrong start = topology-mixing power; truth-init pTopo (pTopoT) is a ' +
        'sanity column that should stay high.');
    L.push('');
    L.push('## Per grid point (aggregated across fixtures)');
    L.push('');
    L.push('| pt | values | mean ESS/sec | min ESS/sec | mean pTopoD | min pTopoD | mean pTopoT | Pareto |');
    L.push('|--|--|--|--|--|--|--|--|');
    const frontierSet = new Set(frontier.map(p => p.pointIndex));
    for (const p of [...agg].sort((a, b) => b.meanEssPerSec - a.meanEssPerSec)) {
        L.push(`| ${p.pointIndex} | ${pointKey(p.values)} | ${p.meanEssPerSec.toFixed(3)} | ` +
            `${p.minEssPerSec.toFixed(3)} | ${p.meanPTopoDisp.toFixed(3)} | ${p.minPTopoDisp.toFixed(3)} | ` +
            `${p.meanPTopoTruth.toFixed(3)} | ${frontierSet.has(p.pointIndex) ? '★' : ''} |`);
    }
    L.push('');
    L.push('## Top-3 (joint Pareto frontier, ranked by ESS/sec + displaced-pTopo rank-sum)');
    L.push('');
    top3.forEach((p, i) => {
        L.push(`${i + 1}. **${pointKey(p.values)}** — mean ESS/sec ${p.meanEssPerSec.toFixed(3)} ` +
            `(min ${p.minEssPerSec.toFixed(3)}), mean pTopoD ${p.meanPTopoDisp.toFixed(3)} ` +
            `(min ${p.minPTopoDisp.toFixed(3)}), mean pTopoT ${p.meanPTopoTruth.toFixed(3)}`);
        for (const [fx, m] of Object.entries(p.perFixture)) {
            L.push(`   - ${fx}: ESS/sec ${m.essPerSec.toFixed(3)}, pTopoD ${m.pTopoDisp.toFixed(3)}, ` +
                `pTopoT ${m.pTopoTruth.toFixed(3)}, R̂ ${m.rHatLL.toFixed(2)}`);
        }
    });
    const md = L.join('\n');
    fs.writeFileSync(path.join(outDir, 'summary.md'), md);
    fs.writeFileSync(path.join(outDir, 'pareto.json'), JSON.stringify({ frontier, top3, agg }, null, 1));
    return md;
}

async function main() {
    const stage = process.argv[2] ?? 'stage2';
    const outDir = process.argv[3] ?? `/tmp/evolmoves-m3/${stage}`;
    const spec = SWEEPS[stage];
    if (!spec) { console.error(`unknown stage '${stage}' (stage2|stage3)`); process.exit(1); }
    const points = spec.onlyPoints && spec.onlyPoints.length
        ? spec.onlyPoints
        : gridValueMaps(spec.axes, spec.held);
    if (points.length === 0) { console.error('empty sweep — fill SWEEP.axes/onlyPoints from prior stage'); process.exit(1); }

    fs.mkdirSync(outDir, { recursive: true });
    const resultsPath = path.join(outDir, 'results.json');
    let cells: CellResult[] = fs.existsSync(resultsPath)
        ? JSON.parse(fs.readFileSync(resultsPath, 'utf-8')) : [];
    const done = new Set(cells.map(c => `${c.fixture}#${c.pointIndex}`));

    console.log(`# M3 ${stage}: ${points.length} grid points × ${spec.fixtures.length} fixtures ` +
        `= ${points.length * spec.fixtures.length} runs (resuming ${done.size})`);

    const t0 = Date.now();
    for (const fxName of spec.fixtures) {
        const fixture = FIXTURES[fxName];
        for (let pi = 0; pi < points.length; pi++) {
            if (done.has(`${fxName}#${pi}`)) { process.stderr.write(`[${fxName} p${pi}] skip\n`); continue; }
            const cr = await runCell(stage, fixture, points[pi], pi, spec.sizing, outDir);
            cells.push(cr);
            fs.writeFileSync(resultsPath, JSON.stringify(cells, null, 1));
        }
    }
    console.log(`# done in ${((Date.now() - t0) / 60000).toFixed(1)} min`);
    console.log('');
    console.log(analyze(cells, outDir, spec));
}

main().catch(e => { console.error(e); process.exit(1); });
