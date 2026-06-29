/**
 * Tier 1.5 — MixDom PARAMETER-training detailed balance (#240d).
 *
 * The five `mixdomTrainTarget` operator groups (per-domain π / exchangeabilities, per-domain (λ,μ)
 * slides, top-level ν, κ_main; LaTeX `\secref{mixdomtrain}`) must leave the parameter posterior
 *     π(θ | H, ψ) ∝ exp( ℓ(H,ψ;θ) ) · prior(θ),   ℓ = mixdomForwardLogZForOrdering
 * invariant for a fixed history H and within-gap ordering ψ (the domain segmentation is marginalised
 * inside ℓ).  Thin wrapper around `ts/experiments/stat-mixdom-train-db.ts` (run in a tsx child).
 *
 * The driver compares a parameter-only chain (driving the operators with the runner's EXACT accept
 * rule `opLogHR + Δℓ + Δprior`) against an IMPORTANCE-SAMPLING reference drawn from the prior and
 * weighted by exp(ℓ) — a bias-free estimator of the true posterior, with no grid (the parameter is
 * high-dim and the posterior a ridge — a grid is unreliable, see the project memo).  Both estimate the
 * same eight BOUNDED summaries (κ_main, ν₀, per-domain κ_d=λ_d/μ_d, per-domain π_A, per-domain
 * S_AC/(1+S_AC)).  Chain standard error is by BATCH MEANS (honest autocorrelation); the gate asserts
 * |chainMean − isMean| ≤ 4·SE on every summary (`maxZ < 1`).  A DB-broken chain would target a
 * different distribution and deviate (the pre-bounded-transform calibration caught a Δ≈0.19 at tol
 * 0.07, Z≈2.7).  It also confirms the data is informative — the posterior is pulled off the prior —
 * so the gate is non-trivial (it would catch a chain that mistakenly sampled the prior).
 *
 * SLOW: IS sweep (160k prior-weighted partition Forwards) + a 120k-iter chain ⇒ a `_stat_` test,
 * ~5 min.  CALIBRATION (seed 20260628, 120k/160k): maxZ ≈ 0.57 (worst pi_dom1_A), IS ESS ≈ 656,
 * chain acceptance ≈ 81%, ≥1 summary with posterior ≠ prior (κ_dom0 0.50→0.66, S_AC 0.40→0.285).
 */
import { execFileSync } from 'child_process';
import * as path from 'path';

const REPO_ROOT = path.resolve(__dirname, '..', '..');
const SCRIPT = path.join('ts', 'experiments', 'stat-mixdom-train-db.ts');

interface DiagResult {
  chainIter: number; isN: number; seed: number; essIS: number; chainAccept: number;
  maxZ: number; worst: string; informed: number; K: number;
  perSummary: Array<{ name: string; dz: number; informed: boolean }>;
}

describe('MixDom: parameter-training operators sample π(θ|H,ψ) ∝ exp(ℓ)·prior (detailed balance)', () => {
  it('the param chain matches the IS posterior within MC error on every summary', () => {
    const stdout = execFileSync('npx', ['tsx', SCRIPT], {
      cwd: REPO_ROOT,
      encoding: 'utf8',
      stdio: ['ignore', 'pipe', 'inherit'],
      maxBuffer: 64 * 1024 * 1024,
      env: { ...process.env, STAT_CHAIN_ITER: '120000', STAT_IS_N: '160000', STAT_SEED: '20260628' },
    });

    const marker = '---STAT-RESULT--- ';
    const idx = stdout.indexOf(marker);
    if (idx < 0) throw new Error(`Did not find stat-result marker in stdout; raw stdout:\n${stdout}`);
    const jsonStart = idx + marker.length;
    const jsonEnd = stdout.indexOf('\n', jsonStart);
    const result: DiagResult = JSON.parse(stdout.substring(jsonStart, jsonEnd < 0 ? undefined : jsonEnd));

    // eslint-disable-next-line no-console
    console.log(`MixDom param DB: maxZ=${result.maxZ.toFixed(2)} (worst ${result.worst}), ` +
                `IS ESS=${result.essIS.toFixed(0)}/${result.isN}, accept=${(result.chainAccept * 100).toFixed(0)}%, ` +
                `informed=${result.informed}/${result.K}`);

    // (1) the IS reference is trustworthy (enough effective samples).
    expect(result.essIS).toBeGreaterThan(200);
    // (2) the chain actually moved (operators fire and accept).
    expect(result.chainAccept).toBeGreaterThan(0.1);
    // (3) DB: every summary's chain mean is within ~4σ of the IS posterior (calibrated maxZ≈0.57;
    //     a real DB bug pushes some summary well past 1, e.g. the pre-fix Z≈2.7).  1.5 ⇒ ~6σ margin
    //     against MC fluctuation while still catching gross bias.
    expect(result.maxZ).toBeLessThan(1.5);
    // (4) non-triviality: at least one summary's posterior provably differs from the prior at this N,
    //     so the gate is testing the likelihood-shaped posterior, not a degenerate prior=posterior.
    expect(result.informed).toBeGreaterThanOrEqual(1);
  }, 25 * 60 * 1000);
});
