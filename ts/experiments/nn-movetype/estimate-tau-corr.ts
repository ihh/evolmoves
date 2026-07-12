/**
 * Estimate the empirical TOPOLOGY correlation time τ_corr under a fixed policy, to set the reward
 * window for the resumed move-type experiment (the window-8 reward was likely far shorter than τ_corr;
 * see `doc/findings/nn-movetype-kernel-2026-07-11.md`).
 *
 * Method — the topology analog of "the lag where the MSD saturates":
 *   d̄(t) = mean RF distance between samples t apart (split symmetric difference).
 *   d̄_∞  = tail mean of d̄(t) (autocorrelation decayed).
 *   ρ(t)  = 1 − d̄(t)/d̄_∞      (the mean-pairwise-distance autocorrelation, as in distanceTraceESS).
 * Report three τ_corr estimates that should agree in magnitude:
 *   (a) IAT  = 1 + 2·Σρ(t)      (Geyer initial-positive-sequence integrated autocorrelation time)
 *   (b) τ_e  = first lag where ρ(t) ≤ 1/e   (the exponential correlation time)
 *   (c) N/ESS via topologyTraceESS         (cross-check; IAT ≈ N/ESS)
 * The recommended reward window ≈ τ_corr (spanning it, not a fraction of it).
 *
 * Run: EVOLMOVES_DISABLE_WGSL=1 npx tsx ts/experiments/nn-movetype/estimate-tau-corr.ts
 */
import { variedProteinFixture, deployFixed } from './composite-train-loop';
import { runMCMC } from '../../mcmc-runner';
import { historySplits, topologyTraceESSGuarded } from '../../diagnostics';
import { setGpuPolicy } from '../../gpu-policy';
import type { History } from '../../history';
import type { MoveClass } from '../../moves/move-descriptor';

setGpuPolicy('neither');

/** RF distance from precomputed split sets (symmetric difference). */
function rfFromSplits(a: Set<string>, b: Set<string>): number {
    let d = 0;
    for (const s of a) if (!b.has(s)) d++;
    for (const s of b) if (!a.has(s)) d++;
    return d;
}

/** τ_corr diagnostics from a topology (History) trace. */
function tauCorr(samples: History[], maxLagFrac = 0.34): { iat: number; tauE: number; nOverEss: number; ess: number; dInf: number; rho: number[] } {
    const N = samples.length;
    const splits = samples.map(historySplits);
    const maxLag = Math.max(4, Math.floor(N * maxLagFrac));
    const dt: number[] = new Array(maxLag + 1).fill(0);
    for (let t = 1; t <= maxLag; t++) {
        let s = 0, c = 0;
        for (let i = 0; i + t < N; i++) { s += rfFromSplits(splits[i], splits[i + t]); c++; }
        dt[t] = c > 0 ? s / c : 0;
    }
    const tailStart = Math.max(1, Math.floor(maxLag * 0.5));
    let dInf = 0, dn = 0;
    for (let t = tailStart; t <= maxLag; t++) { dInf += dt[t]; dn++; }
    dInf = dn > 0 ? dInf / dn : dt[maxLag];

    const rho: number[] = new Array(maxLag + 1).fill(0);
    for (let t = 1; t <= maxLag; t++) rho[t] = dInf > 0 ? 1 - dt[t] / dInf : 0;

    // (a) IAT via Geyer initial-positive-sequence (sum consecutive-pair ρ until a pair goes ≤ 0).
    let sumRho = 0;
    for (let k = 1; k + 1 <= maxLag; k += 2) {
        const pair = rho[k] + rho[k + 1];
        if (pair <= 0) break;
        sumRho += pair;
    }
    const iat = 1 + 2 * sumRho;
    // (b) exponential correlation time: first lag where ρ ≤ 1/e.
    let tauE = maxLag;
    for (let t = 1; t <= maxLag; t++) if (rho[t] <= 1 / Math.E) { tauE = t; break; }
    // (c) N/ESS cross-check.
    const { ess } = topologyTraceESSGuarded(samples);
    return { iat, tauE, nOverEss: N / Math.max(ess, 1e-9), ess, dInf, rho };
}

(async () => {
    /* eslint-disable no-console */
    const ITERS = Number(process.env.TC_ITERS ?? 15000);
    const REPS = Number(process.env.TC_REPS ?? 3);
    const seed0 = Number(process.env.TC_SEED ?? 20260712);
    const Ctopo = Number(process.env.TC_CTOPO ?? 3);   // the calibrated default topology up-weight
    console.log(`[tau-corr] fixed policy C_topology=${Ctopo}, ${ITERS} iters × ${REPS} reps (protein, varied)`);

    const iats: number[] = [], tauEs: number[] = [], nEss: number[] = [];
    for (let r = 0; r < REPS; r++) {
        const cfg = await variedProteinFixture(seed0 + r * 1000);
        // Fixed class policy: topology logit = ln(C_topology), others 0 (robust to classOrder).
        const logits = new Float32Array(cfg.classOrder.length);
        const ti = cfg.classOrder.indexOf('topology' as MoveClass);
        if (ti >= 0) logits[ti] = Math.log(Ctopo);
        const policy = deployFixed(cfg, logits);
        const result = await runMCMC(cfg.h0, {
            seed: 4242, numIterations: ITERS, params: cfg.params, moveWeights: cfg.moveWeights,
            moveTypePolicy: policy, subtreeExpansionProb: 0.6, bandWidth: Infinity as unknown as number,
            priorTerms: cfg.priorTerms, recordSampledHistories: true, burnIn: Math.floor(ITERS * 0.2), thinning: 1,
        } as Parameters<typeof runMCMC>[1]);
        const samples = result.trace.sampledHistories;
        const tc = tauCorr(samples);
        iats.push(tc.iat); tauEs.push(tc.tauE); nEss.push(tc.nOverEss);
        console.log(`  rep ${r}: N=${samples.length}  IAT=${tc.iat.toFixed(1)}  τ_e(ρ<1/e)=${tc.tauE}  N/ESS=${tc.nOverEss.toFixed(1)} (ESS=${tc.ess.toFixed(1)})  d̄_∞=${tc.dInf.toFixed(2)}`);
    }
    const mean = (xs: number[]) => xs.reduce((a, b) => a + b, 0) / xs.length;
    const iat = mean(iats), tauE = mean(tauEs), noe = mean(nEss);
    console.log(`\n[tau-corr] mean IAT=${iat.toFixed(1)}  τ_e=${tauE.toFixed(1)}  N/ESS=${noe.toFixed(1)}`);
    const tau = Math.max(iat, tauE);   // be conservative: window should SPAN the correlation time
    console.log(`[tau-corr] τ_corr ≈ ${tau.toFixed(0)} thinned samples.  Current reward window = 8 (${(tau / 8).toFixed(1)}× too short).`);
    console.log(`[tau-corr] recommended reward window ≈ ${Math.round(tau)} (round to e.g. ${Math.round(tau / 5) * 5}).`);
    /* eslint-enable no-console */
})().catch(e => { console.error('THREW:', e); process.exit(1); });
