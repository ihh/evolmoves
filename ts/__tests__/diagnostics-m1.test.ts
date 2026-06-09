/**
 * M1 convergence-diagnostic upgrades (Vats & Knudson R̂_L, lugsail ESS, Geweke,
 * auto-burn-in, distance-trace ESS) — validated on synthetic traces with known
 * properties.  Fixture-based validation (converged DNA κ=0.98 vs non-converged
 * bimodal) is a separate, longer check; this pins the estimators' behaviour.
 */
import { seededRNG } from '../rng';
import {
    vatsKnudsonRHat, lugsailESS, lugsailBatchMeansVariance,
    geweke, autoBurnIn, effectiveSampleSize, distanceTraceESS, convergenceReport,
} from '../diagnostics';

/** Box–Muller standard normal from a [0,1) RNG. */
function gaussianStream(rng: () => number): () => number {
    return () => {
        const u1 = Math.max(rng(), 1e-12), u2 = rng();
        return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
    };
}
function whiteNoise(n: number, seed: number, mean = 0): number[] {
    const g = gaussianStream(seededRNG(seed));
    return Array.from({ length: n }, () => mean + g());
}
/** Stationary AR(1): x_t = ρ x_{t-1} + √(1−ρ²) ε_t (unit marginal variance). */
function ar1(n: number, rho: number, seed: number): number[] {
    const g = gaussianStream(seededRNG(seed));
    const out: number[] = []; let x = g();
    const s = Math.sqrt(1 - rho * rho);
    for (let i = 0; i < n; i++) { x = rho * x + s * g(); out.push(x); }
    return out;
}

const N = 2000;

describe('M1 diagnostics: Vats–Knudson R̂_L + lugsail ESS', () => {
    it('white noise: R̂ ≈ 1 (multi-chain and single-chain)', async () => {
        const a = whiteNoise(N, 1), b = whiteNoise(N, 2);
        expect(vatsKnudsonRHat([a, b])).toBeGreaterThan(0.95);
        expect(vatsKnudsonRHat([a, b])).toBeLessThan(1.06);
        expect(vatsKnudsonRHat([a])).toBeLessThan(1.06);       // single-chain capable
    });

    it('white noise: lugsail ESS ≈ N (iid ⇒ τ̂²_L ≈ s²)', async () => {
        const ess = lugsailESS([whiteNoise(N, 3)]);
        expect(ess).toBeGreaterThan(0.4 * N);
        expect(ess).toBeLessThan(3.0 * N);   // lugsail is a noisy ESS estimator for iid
    });

    it('AR(1) ρ=0.9: ESS ≪ N and consistent with Geyer ESS', async () => {
        const x = ar1(N, 0.9, 4);
        const essLug = lugsailESS([x]);
        const essGeyer = effectiveSampleSize(x);
        expect(essLug).toBeLessThan(0.3 * N);                  // IACT≈19 ⇒ ESS≈100
        // same order of magnitude as the independent Geyer estimator
        expect(essLug).toBeGreaterThan(0.2 * essGeyer);
        expect(essLug).toBeLessThan(5 * essGeyer);
        // two independent stationary AR(1) chains still calibrate (R̂≈1)
        expect(vatsKnudsonRHat([x, ar1(N, 0.9, 5)])).toBeLessThan(1.1);
    });

    it('two non-mixed modes: flagged at the VK threshold (≈1.01), ESS tiny', async () => {
        const a = whiteNoise(N, 6, 0), b = whiteNoise(N, 7, 5);  // means 0 vs 5
        // R̂_L ≈ √(1 + m/ESS): with m=2 and a tiny ESS this is only ≈1.1, NOT >1.5
        // — but the VK termination threshold is ≈1.01, so 1.1 IS "non-converged".
        expect(vatsKnudsonRHat([a, b])).toBeGreaterThan(1.05);
        expect(lugsailESS([a, b])).toBeLessThan(0.05 * N);       // chains barely inform the target
    });

    it('lugsail variance is finite and positive on a real trace', async () => {
        const v = lugsailBatchMeansVariance([ar1(N, 0.7, 8)]);
        expect(Number.isFinite(v)).toBe(true);
        expect(v).toBeGreaterThan(0);
    });
});

describe('M1 diagnostics: Geweke + auto-burn-in', () => {
    it('stationary trace: Geweke does not flag', async () => {
        expect(geweke(whiteNoise(N, 9)).stationary).toBe(true);
    });

    it('trending trace: Geweke flags non-stationarity', async () => {
        const drift = whiteNoise(N, 10).map((x, i) => x + (5 * i) / N); // linear drift 0→5
        const g = geweke(drift);
        expect(g.stationary).toBe(false);
        expect(Math.abs(g.z)).toBeGreaterThan(2);
    });

    it('auto-burn-in: finds a cut for a burn-in-then-stationary trace', async () => {
        // first 30% ramps 5→0, then stationary white noise around 0
        const burn = Math.floor(N * 0.3);
        const tail = whiteNoise(N - burn, 11, 0);
        const ramp = Array.from({ length: burn }, (_, i) => 5 * (1 - i / burn) + 0.3 * Math.cos(i));
        const trace = [...ramp, ...tail];
        const r = autoBurnIn(trace);
        expect(r.stationary).toBe(true);
        expect(r.burnIn).toBeGreaterThan(0);
        expect(r.burnIn).toBeLessThan(N * 0.55);
        // the chosen suffix is itself Geweke-stationary
        expect(geweke(trace.slice(r.burnIn)).stationary).toBe(true);
    });

    it('auto-burn-in: burn-in 0 for an already-stationary trace', async () => {
        expect(autoBurnIn(whiteNoise(N, 12)).burnIn).toBe(0);
    });
});

describe('M1 diagnostics: distance-trace ESS', () => {
    it('squared-error distance recovers the scalar ESS (white noise)', async () => {
        const x = whiteNoise(N, 13);
        const dESS = distanceTraceESS(x, (a, b) => (a - b) * (a - b));
        const sESS = effectiveSampleSize(x);
        expect(dESS).toBeGreaterThan(0.5 * sESS);   // same ballpark as the scalar estimator
        expect(dESS).toBeLessThan(2.0 * sESS);
    });

    it('autocorrelated trace ⇒ distance ESS ≪ N (and tracks AR(1) IACT)', async () => {
        const x = ar1(N, 0.9, 14);
        const dESS = distanceTraceESS(x, (a, b) => (a - b) * (a - b));
        expect(dESS).toBeLessThan(0.2 * N);          // IACT≈19 ⇒ ESS≈105
        expect(dESS).toBeGreaterThan(0.01 * N);
    });

    it('discrete (0/1) symmetric-difference metric: white ⇒ high ESS, sticky ⇒ low', async () => {
        const g = seededRNG(15);
        const flips = Array.from({ length: N }, () => (g() < 0.5 ? 0 : 1));            // iid bits
        const sticky: number[] = []; let s = 0;                                        // flips rarely
        const g2 = seededRNG(16);
        for (let i = 0; i < N; i++) { if (g2() < 0.02) s = 1 - s; sticky.push(s); }
        const d = (a: number, b: number) => (a === b ? 0 : 1);
        expect(distanceTraceESS(flips, d)).toBeGreaterThan(0.3 * N);
        expect(distanceTraceESS(sticky, d)).toBeLessThan(0.1 * N);
    });
});

describe('M1 diagnostics: convergenceReport', () => {
    it('well-mixed scalar: R̂≈1, high ESS, stationary', async () => {
        const r = convergenceReport({ logL: [whiteNoise(N, 20), whiteNoise(N, 21)] });
        expect(r.logL.rHatVK).toBeLessThan(1.05);
        expect(r.logL.rHatClassical).toBeLessThan(1.1);
        expect(r.logL.essLugsail).toBeGreaterThan(0.3 * N);
        // Geweke has a ~5% |z|>2 false-positive rate on a single random chain, so
        // assert a robust bound (|z|<3.5 fails ~0.05%) rather than strict stationarity.
        expect(Math.abs(r.logL.geweke.z)).toBeLessThan(3.5);
    });

    it('non-mixed scalar: R̂ above the VK threshold, ESS tiny', async () => {
        const r = convergenceReport({ logL: [whiteNoise(N, 22, 0), whiteNoise(N, 23, 5)] });
        expect(r.logL.rHatVK).toBeGreaterThan(1.05);
        expect(r.logL.essLugsail).toBeLessThan(0.05 * N);
    });

    it('single chain: classical R̂ is NaN; VK R̂ + ESS still computed', () => {
        const r = convergenceReport({ logL: [ar1(N, 0.8, 24)] });
        expect(Number.isNaN(r.logL.rHatClassical)).toBe(true);
        expect(Number.isFinite(r.logL.rHatVK)).toBe(true);
        expect(r.logL.essLugsail).toBeLessThan(N);   // autocorrelated ⇒ < N
        expect(r.logL.chains).toBe(1);
    });
});
