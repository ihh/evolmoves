/**
 * Multi-seed parallel DB Report orchestrator.
 *
 * Spawns N_SEEDS parallel child processes (each running diag-db-report.ts
 * with a different STAT_SEED), then aggregates results to compute per-state
 * mean visits and SAMPLE STDERR ACROSS SEEDS (instead of the naive Poisson
 * sigma, which ignores MCMC autocorrelation and inflates significance).
 *
 * Concurrency: limited by min(STAT_N_SEEDS, os.cpus()) to saturate cores.
 *
 * Run with: STAT_N_CHAIN=200000 STAT_N_SEEDS=10 npx tsx ts/experiments/diag-db-report-multi.ts
 *
 * Output:
 *   - ./db-report.md (markdown, aggregated)
 *   - /tmp/db-report-seed-{seed}.json (per-seed raw JSON, intermediate)
 */
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { spawn } from 'child_process';
import { watchParent } from './parent-watchdog';

watchParent();

interface PerSeedDump {
    seed: number;
    iterations: number;
    fixture: string;
    visits: Record<string, number>;
    logPi: Record<string, number>;
    pairs: Record<string, Record<string, { nProposed: number; nAccepted: number }>>;
}

interface PerStateAgg {
    visitsPerSeed: number[];     // visits in each seed (0 if state never visited)
    logPi: number;
    meanVisits: number;
    stdErrVisits: number;        // sample stderr of mean (= sd / sqrt(N))
}

interface PerPairAgg {
    nProposedTotal: number;      // sum across seeds
    nAcceptedTotal: number;
    nProposedPerSeed: number[];
    nAcceptedPerSeed: number[];
}

function spawnWorker(seed: number, baseEnv: NodeJS.ProcessEnv, scriptPath: string, jsonPath: string): Promise<void> {
    return new Promise<void>((resolve, reject) => {
        const env: Record<string, string> = {};
        for (const [k, v] of Object.entries(baseEnv)) if (v !== undefined) env[k] = v as string;
        env.STAT_SEED = String(seed);
        env.STAT_JSON_PATH = jsonPath;
        delete env.STAT_REPORT_PATH;
        const child = spawn('npx', ['tsx', scriptPath], { env, stdio: ['ignore', 'pipe', 'pipe'] });
        let stderr = '';
        child.stderr.on('data', (data) => { stderr += String(data); });
        child.on('error', reject);
        child.on('exit', (code) => {
            if (code === 0) resolve();
            else reject(new Error(`Worker (seed=${seed}) exited ${code}\nstderr: ${stderr.slice(-500)}`));
        });
    });
}

async function main() {
    const N_CHAIN = parseInt(process.env.STAT_N_CHAIN ?? '200000', 10);
    const N_SEEDS = parseInt(process.env.STAT_N_SEEDS ?? '10', 10);
    const BASE_SEED = parseInt(process.env.STAT_BASE_SEED ?? '20260524', 10);
    const REPORT_PATH = process.env.STAT_REPORT_PATH ?? './db-report.md';
    const BIAS_THRESHOLD = parseFloat(process.env.STAT_BIAS_Z ?? '3');
    const MIN_VISITS = parseInt(process.env.STAT_MIN_VISITS ?? '3', 10);
    const TMP_DIR = process.env.STAT_TMP_DIR ?? '/tmp';
    const FIXTURE = process.env.STAT_FIXTURE ?? 'marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_0101v01v01.json';

    const numCores = os.cpus().length;
    const concurrency = Math.min(N_SEEDS, Math.max(1, numCores - 1));
    process.stderr.write(`Spawning ${N_SEEDS} chains (concurrency=${concurrency}, cores=${numCores}, N_CHAIN=${N_CHAIN})\n`);

    const seeds = Array.from({ length: N_SEEDS }, (_, i) => BASE_SEED + i);
    const jsonPaths = seeds.map(s => path.join(TMP_DIR, `db-report-seed-${s}.json`));
    // Worker script path is relative to cwd (assumes invocation from repo root).
    const workerScript = path.join(process.cwd(), 'ts', 'experiments', 'diag-db-report.ts');

    // Run workers via a fixed-size pool: each worker slot picks the next job from the queue
    const t0 = Date.now();
    const baseEnv: NodeJS.ProcessEnv = {
        ...process.env, STAT_N_CHAIN: String(N_CHAIN), STAT_FIXTURE: FIXTURE,
    };
    let completed = 0;
    const jobs = seeds.map((s, i) => ({ seed: s, jsonPath: jsonPaths[i] }));
    let nextJob = 0;
    const slot = async () => {
        while (true) {
            const myIdx = nextJob++;
            if (myIdx >= jobs.length) return;
            const { seed, jsonPath } = jobs[myIdx];
            await spawnWorker(seed, baseEnv, workerScript, jsonPath);
            completed++;
            const elapsed = ((Date.now() - t0) / 1000).toFixed(1);
            process.stderr.write(`  Worker seed=${seed} done (${completed}/${N_SEEDS}, elapsed ${elapsed}s)\n`);
        }
    };
    await Promise.all(Array.from({ length: concurrency }, () => slot()));
    process.stderr.write(`All ${N_SEEDS} chains complete in ${((Date.now() - t0) / 1000).toFixed(1)}s\n`);

    // Read all dumps
    const dumps: PerSeedDump[] = jsonPaths.map(p => JSON.parse(fs.readFileSync(p, 'utf8')));

    // Aggregate per-state across seeds
    const allKeys = new Set<string>();
    for (const d of dumps) for (const k of Object.keys(d.visits)) allKeys.add(k);

    const perState = new Map<string, PerStateAgg>();
    for (const k of allKeys) {
        const visitsPerSeed = dumps.map(d => d.visits[k] ?? 0);
        const meanVisits = visitsPerSeed.reduce((a, b) => a + b, 0) / N_SEEDS;
        const variance = visitsPerSeed.reduce((a, v) => a + (v - meanVisits) ** 2, 0) / (N_SEEDS - 1);
        const stdErrVisits = Math.sqrt(variance / N_SEEDS);
        let logPi = NaN;
        for (const d of dumps) {
            if (d.logPi[k] !== undefined) { logPi = d.logPi[k]; break; }
        }
        perState.set(k, { visitsPerSeed, logPi, meanVisits, stdErrVisits });
    }

    // Aggregate per-pair (totals across seeds)
    const perPair = new Map<string, Map<string, PerPairAgg>>();
    for (let s = 0; s < dumps.length; s++) {
        const d = dumps[s];
        for (const [src, row] of Object.entries(d.pairs)) {
            for (const [tgt, st] of Object.entries(row)) {
                if (!perPair.has(src)) perPair.set(src, new Map());
                const srcMap = perPair.get(src)!;
                if (!srcMap.has(tgt)) {
                    srcMap.set(tgt, {
                        nProposedTotal: 0, nAcceptedTotal: 0,
                        nProposedPerSeed: new Array(N_SEEDS).fill(0),
                        nAcceptedPerSeed: new Array(N_SEEDS).fill(0),
                    });
                }
                const pa = srcMap.get(tgt)!;
                pa.nProposedTotal += st.nProposed;
                pa.nAcceptedTotal += st.nAccepted;
                pa.nProposedPerSeed[s] = st.nProposed;
                pa.nAcceptedPerSeed[s] = st.nAccepted;
            }
        }
    }

    // Compute refRatio = median of top-10-meanVisits / exp(logπ)
    const rows = [...perState.entries()].map(([k, ps]) => ({ k, ...ps }));
    rows.sort((a, b) => b.meanVisits - a.meanVisits);
    const top10 = rows.slice(0, 10);
    const refRatio = top10.length > 0
        ? top10.map(r => r.meanVisits / Math.exp(r.logPi)).sort((a, b) => a - b)[Math.floor(top10.length / 2)]
        : 1;

    // Compute z for each state using SAMPLE STDERR (proper) AND naive Poisson sigma (for comparison)
    interface RankedRow { k: string; meanVisits: number; logPi: number; expected: number;
        stdErrVisits: number; zReal: number; zNaivePoisson: number; bias: number; visitsPerSeed: number[]; }
    const ranked: RankedRow[] = rows.map(r => {
        const expected = Math.exp(r.logPi) * refRatio;
        const zReal = r.stdErrVisits > 0 ? (r.meanVisits - expected) / r.stdErrVisits : 0;
        const sigmaPoisson = Math.sqrt(expected);
        const zNaivePoisson = sigmaPoisson > 0 ? (r.meanVisits - expected) / sigmaPoisson : 0;
        const bias = (r.meanVisits / Math.exp(r.logPi)) / refRatio;
        return { k: r.k, meanVisits: r.meanVisits, logPi: r.logPi, expected, stdErrVisits: r.stdErrVisits, zReal, zNaivePoisson, bias, visitsPerSeed: r.visitsPerSeed };
    });
    ranked.sort((a, b) => Math.abs(b.zReal) - Math.abs(a.zReal));

    const biased = ranked.filter(r => Math.abs(r.zReal) > BIAS_THRESHOLD && r.meanVisits >= MIN_VISITS);
    const stateIdByKey = new Map<string, number>();
    biased.forEach((r, i) => stateIdByKey.set(r.k, i + 1));

    // === Write the markdown ===
    const md: string[] = [];
    md.push(`# Detailed Balance Report (multi-seed)`);
    md.push('');
    md.push(`Generated: ${new Date().toISOString()}`);
    md.push(`Fixture: ${FIXTURE}`);
    md.push(`N_SEEDS: ${N_SEEDS}, seeds: ${seeds.join(',')}, N_CHAIN per seed: ${N_CHAIN}`);
    md.push(`Total chain steps: ${N_SEEDS * N_CHAIN}`);
    md.push(`Ref ratio: ${refRatio.toExponential(3)}`);
    md.push(`Total distinct states visited: ${allKeys.size}`);
    md.push(`Biased states (|z_real|>${BIAS_THRESHOLD}, mean visits ≥ ${MIN_VISITS}): **${biased.length}**`);
    md.push('');
    md.push(`### Note on z-scores`);
    md.push('');
    md.push(`- \`z_real\` uses SAMPLE STDERR across seeds: \`(mean − expected) / (sd_across_seeds / sqrt(N_SEEDS))\`. Accounts for MCMC autocorrelation properly.`);
    md.push(`- \`z_naive_poisson\` uses \`(mean − expected) / sqrt(expected)\`, treating visits as iid Poisson. **Always over-estimates significance** by factor ~sqrt(τ_int) where τ_int is the integrated autocorrelation time.`);
    md.push(`- The ratio \`z_naive / z_real\` ≈ \`sqrt(τ_int)\` for each state.`);
    md.push('');
    md.push(`## State catalog (sorted by |z_real|)`);
    md.push('');
    md.push(`| ID | mean visits | logπ | expected | stderr | z_real | z_naive | bias | per-seed visits | key (≤60) |`);
    md.push(`|---|---|---|---|---|---|---|---|---|---|`);
    for (const b of biased) {
        const id = stateIdByKey.get(b.k)!;
        const keyShort = b.k.match(/PW=([^|]+)/)?.[1].slice(0, 60) ?? b.k.slice(0, 60);
        md.push(`| ${id} | ${b.meanVisits.toFixed(1)} | ${b.logPi.toFixed(3)} | ${b.expected.toFixed(2)} | ${b.stdErrVisits.toFixed(2)} | ${b.zReal.toFixed(2)} | ${b.zNaivePoisson.toFixed(2)} | ${b.bias.toFixed(2)}× | [${b.visitsPerSeed.join(',')}] | \`${keyShort}\` |`);
    }
    md.push('');
    md.push(`## Detailed Balance pair-counts (totals across all seeds)`);
    md.push('');
    md.push(`Pairs where at least one endpoint is in the biased-state catalog. Each row aggregates over all ${N_SEEDS} seeds.`);
    md.push('');
    md.push(`| A → B | logπ(A) | logπ(B) | ΔlogPi(B-A) | Σ nProp(A→B) | Σ nAcc(A→B) | Σ nProp(B→A) | Σ nAcc(B→A) | flux diff | α_emp F | α_emp R |`);
    md.push(`|---|---|---|---|---|---|---|---|---|---|---|`);

    interface PairRow { aId: string; bId: string; aLp: number; bLp: number;
        nF: number; nAF: number; nR: number; nAR: number; }
    const pairRows: PairRow[] = [];
    // logπ for ALL keys seen (visit or pair endpoint), pulled from any dump that has it.
    const logPiOf = new Map<string, number>(rows.map(r => [r.k, r.logPi]));
    for (const d of dumps) {
        for (const [k, lp] of Object.entries(d.logPi)) {
            if (!logPiOf.has(k)) logPiOf.set(k, lp);
        }
    }
    for (const A of biased) {
        const fwdRow = perPair.get(A.k);
        if (!fwdRow) continue;
        for (const [tgt, pa] of fwdRow) {
            if (tgt === A.k) continue;
            const tgtId = stateIdByKey.get(tgt);
            const tgtLp = logPiOf.get(tgt) ?? NaN;
            const revRow = perPair.get(tgt);
            const sRev = revRow?.get(A.k);
            pairRows.push({
                aId: String(stateIdByKey.get(A.k)!),
                bId: tgtId !== undefined ? String(tgtId) : `(unbiased)`,
                aLp: A.logPi, bLp: tgtLp,
                nF: pa.nProposedTotal, nAF: pa.nAcceptedTotal,
                nR: sRev?.nProposedTotal ?? 0, nAR: sRev?.nAcceptedTotal ?? 0,
            });
        }
    }
    pairRows.sort((a, b) => (b.nF + b.nR) - (a.nF + a.nR));
    const f2 = (x: number) => Number.isFinite(x) ? x.toFixed(2) : 'NaN';
    for (const r of pairRows) {
        const fluxDiff = r.nAF - r.nAR;
        const aEmp = r.nF > 0 ? (r.nAF / r.nF).toFixed(3) : '-';
        const bEmp = r.nR > 0 ? (r.nAR / r.nR).toFixed(3) : '-';
        md.push(`| ${r.aId} → ${r.bId} | ${f2(r.aLp)} | ${f2(r.bLp)} | ${f2(r.bLp - r.aLp)} | ${r.nF} | ${r.nAF} | ${r.nR} | ${r.nAR} | ${fluxDiff} | ${aEmp} | ${bEmp} |`);
    }

    fs.writeFileSync(REPORT_PATH, md.join('\n'));
    process.stderr.write(`\nMulti-seed report written to ${REPORT_PATH}\n`);
}

main().catch((err) => { console.error(err); process.exit(1); });
