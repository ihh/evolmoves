/**
 * WebGPU parity for the SMIDE linear-space traceback + reverse-cut-replay
 * density (#172 part 3), the f32 realisation of detailed-balance option (A).
 *
 * Validates three properties of the GPU (f32) sampler/scorer that together
 * make it a detailed-balance-exact MH proposal (LaTeX §linspace, "Scoring a
 * path: reverse-cut replay"):
 *   1. score(π) === the sampler's reported logProb for a freshly drawn π
 *      (the telescoping identity; bit-identical because the strips are
 *      deterministic) — the property that makes Q_used == Q_actual.
 *   2. Σ_π exp(score(π)) === 1 over the full path support (a proper density),
 *      at f32 tolerance.
 *   3. the f32 GPU sampler draws the SAME path distribution as the f64 CPU
 *      linear-space sampler (two-sample χ²).
 *
 * Run: node-gpu --import tsx ts/webgpu/scripts/run-smide-linspace-parity.ts
 */
import '../../wasm/node-preload';  // FIRST: WASM loadable under ESM on any Node (ts/wasm/node-preload.ts)
import { tryGetHost } from '../host';
import { SmidePairHMM, SmideStateIndex, SmideStatePath, smideForwardTracebackLinearSpace } from '../../smide';
import { smideForwardTracebackLinearSpaceWebGPU, smideLinearSpaceScoreWebGPU } from '../dispatchers/smide-linspace';
import { FullEnvelope } from '../../envelope';
import { LogProfile } from '../../felsenstein';
import { mersenneTwisterRNG, forkRng } from '../../rng';

function makeHMM(): SmidePairHMM {
    const h = new SmidePairHMM(['A', 'C', 'G', 'T']);
    const lp = (p: number) => (p > 0 ? Math.log(p) : -Infinity);
    const set = (f: SmideStateIndex, t: SmideStateIndex, p: number) => h.setLogTransitionMatrixEntry(f, t, lp(p));
    const S = SmideStateIndex.SmideStateS, M = SmideStateIndex.SmideStateM, I = SmideStateIndex.SmideStateI, D = SmideStateIndex.SmideStateD, E = SmideStateIndex.SmideStateE;
    const tp = 0.05, st = 1 - 3 * tp;
    set(S, M, st); set(S, I, tp); set(S, D, tp); set(S, E, tp);
    set(M, M, st); set(M, I, tp); set(M, D, tp); set(M, E, tp);
    set(I, M, tp); set(I, I, st); set(I, D, tp); set(I, E, tp);
    set(D, M, tp); set(D, I, 0); set(D, D, st + tp); set(D, E, tp);
    h.setLogSubstitutionMatrix([
        [0.1, 0.0, 0.15, 0.0], [0.0, 0.175, 0.0, 0.075], [0.15, 0.0, 0.1, 0.0], [0.0, 0.075, 0.0, 0.175],
    ].map((r) => r.map(lp)));
    h.setLogInsertionProbabilities([0.25, 0.25, 0.25, 0.25].map(lp));
    h.setLogDeletionProbabilities([0.25, 0.25, 0.25, 0.25].map(lp));
    return h;
}

function deltaProfile(syms: number[]): LogProfile {
    return syms.map((s) => { const r = new Array(4).fill(-Infinity); r[s] = 0; return r; });
}

const S = SmideStateIndex.SmideStateS, M = SmideStateIndex.SmideStateM, I = SmideStateIndex.SmideStateI, D = SmideStateIndex.SmideStateD, E = SmideStateIndex.SmideStateE;

function enumeratePaths(Lx: number, Ly: number): SmideStatePath[] {
    const out: SmideStatePath[] = [];
    const walk = (i: number, j: number, acc: SmideStateIndex[]) => {
        if (i === Lx && j === Ly) { out.push([S, ...acc, E]); return; }
        if (i < Lx && j < Ly) walk(i + 1, j + 1, [...acc, M]);
        if (j < Ly) walk(i, j + 1, [...acc, I]);
        if (i < Lx) walk(i + 1, j, [...acc, D]);
    };
    walk(0, 0, []);
    return out;
}

async function main() {
    const host = await tryGetHost();
    if (!host) { console.log('SKIP: no WebGPU adapter'); return; }
    const h = makeHMM();
    let ok = true;

    // (1) score(π) === sampler logProb, for fresh GPU samples (every budget).
    {
        const x = deltaProfile([0, 2, 1, 3]), y = deltaProfile([3, 0, 1]);   // 4×3
        const env = FullEnvelope(x.length, y.length, h.getNumStates());
        let maxDiff = 0;
        for (const budget of [Infinity, 1]) {
            const rng = mersenneTwisterRNG(7);
            for (let n = 0; n < 120; n++) {
                const s = await smideForwardTracebackLinearSpaceWebGPU(host, h, x, y, env, forkRng(rng), budget);
                const scored = await smideLinearSpaceScoreWebGPU(host, h, x, y, env, s.path as SmideStatePath, budget);
                const d = Math.abs(scored - s.logProb);
                if (d > maxDiff) maxDiff = d;
            }
        }
        const pass = maxDiff < 1e-4;
        console.log(`  score(sample)==logProb: ${pass ? 'OK' : 'MISMATCH'} (maxDiff=${maxDiff.toExponential(2)})`);
        ok = pass && ok;
    }

    // (2) Σ exp(score(π)) === 1 over the full support (f32 tolerance).
    {
        const x = deltaProfile([0, 2, 1]), y = deltaProfile([3, 0]);   // 3×2, enumerable
        const env = FullEnvelope(x.length, y.length, h.getNumStates());
        const paths = enumeratePaths(x.length, y.length);
        let worst = 0;
        for (const budget of [Infinity, 1]) {
            let total = 0;
            for (const p of paths) {
                const lp = await smideLinearSpaceScoreWebGPU(host, h, x, y, env, p, budget);
                if (lp > -Infinity) total += Math.exp(lp);
            }
            worst = Math.max(worst, Math.abs(total - 1));
        }
        const pass = worst < 2e-2;
        console.log(`  Σ exp(score)==1: ${pass ? 'OK' : 'MISMATCH'} (worst|Σ-1|=${worst.toExponential(2)})`);
        ok = pass && ok;
    }

    // (3) f32 GPU sampler distribution == f64 CPU linear-space sampler (χ²).
    {
        const x = deltaProfile([0, 2, 1]), y = deltaProfile([3, 0, 1]);   // 3×3
        const env = FullEnvelope(x.length, y.length, h.getNumStates());
        const N = 1200;
        const cpu = new Map<string, number>(), gpu = new Map<string, number>();
        // ⚠ `rngG` is minted through `forkRng` so it carries the `ForkedRng` brand the awaited GPU
        //    sampler requires.  That brand means "a stream DEDICATED to this consumer", which this
        //    already was — CPU and GPU deliberately use separate seeds here because the check is a χ²
        //    over 1200 sampled paths, not a trajectory comparison, so any dedicated stream is valid.
        const rngC = mersenneTwisterRNG(101), rngG = forkRng(mersenneTwisterRNG(202));
        for (let n = 0; n < N; n++) {
            const c = smideForwardTracebackLinearSpace(h, x, y, env, rngC, 1);
            cpu.set(c.path.join(''), (cpu.get(c.path.join('')) ?? 0) + 1);
            const g = await smideForwardTracebackLinearSpaceWebGPU(host, h, x, y, env, rngG, 1);
            const key = (g.path as SmideStatePath).join('');
            gpu.set(key, (gpu.get(key) ?? 0) + 1);
        }
        const keys = new Set([...cpu.keys(), ...gpu.keys()]);
        let chi2 = 0, dof = 0;
        for (const key of keys) {
            const a = cpu.get(key) ?? 0, b = gpu.get(key) ?? 0;
            if (a + b < 25) continue;
            chi2 += (a - b) * (a - b) / (a + b);
            dof++;
        }
        const ratio = dof > 0 ? chi2 / dof : 0;
        const pass = dof > 2 && ratio < 3;
        console.log(`  GPU(f32) vs CPU(f64) distribution: ${pass ? 'OK' : 'MISMATCH'} (χ²/dof=${ratio.toFixed(2)}, dof=${dof})`);
        ok = pass && ok;
    }

    // (4) NO Ly CAP end-to-end: both sequences > 255 so the recursion's strips
    // must chunk-sweep the column axis.  score(sample)==logProb proves the
    // chunked f32 strips compose deterministically through the recursion.
    {
        const x = deltaProfile(Array.from({ length: 280 }, (_, k) => k % 4));
        const y = deltaProfile(Array.from({ length: 300 }, (_, k) => (k * 3) % 4));
        const env = FullEnvelope(x.length, y.length, h.getNumStates());
        const budget = 280 * 160;   // forces ≥1 cut (big chunked strips) then CPU base cases
        const rng = mersenneTwisterRNG(5);
        let maxDiff = 0;
        for (let n = 0; n < 8; n++) {
            const s = await smideForwardTracebackLinearSpaceWebGPU(host, h, x, y, env, forkRng(rng), budget);
            const scored = await smideLinearSpaceScoreWebGPU(host, h, x, y, env, s.path as SmideStatePath, budget);
            maxDiff = Math.max(maxDiff, Math.abs(scored - s.logProb));
        }
        const pass = maxDiff < 1e-3;
        console.log(`  no-cap end-to-end 280×300 (chunk-swept strips): ${pass ? 'OK' : 'MISMATCH'} (maxDiff=${maxDiff.toExponential(2)})`);
        ok = pass && ok;
    }

    if (ok) console.log('PASS: WebGPU SMIDE linear-space sample/score is detailed-balance self-consistent and matches the f64 reference');
    else { console.log('FAIL: WebGPU SMIDE linear-space parity mismatch'); process.exitCode = 1; }
}

main().then(() => process.exit(process.exitCode ?? 0)).catch((e) => { console.error('FAIL:', e); process.exit(1); });
