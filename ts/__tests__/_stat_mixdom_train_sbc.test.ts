/**
 * Tier 1.5 — MixDom parameter SBC (simulation-based calibration; #240d).
 *
 * The gold-standard end-to-end check that the {@link import('../substmodels/mixdom-train').mixdomTrainTarget}
 * operators, their priors, and the generative model agree: draw θ~prior, simulate data~mixdom(θ),
 * infer θ|data, and verify the rank of the true θ among the posterior draws is UNIFORM (Talts 2018).
 * Thin wrapper around `ts/experiments/stat-mixdom-train-sbc.ts` (run in a tsx child).
 *
 * The driver (see its header) uses the recon-matching simulator ({@link simulateMixDom}: vanishing
 * top-level rates so the domain count is fixed = the recon limit; reject empty domains) and conditions
 * each replicate's inference on its OWN simulated (H, generative ψ), running the param-only chain (the
 * operators with the runner's exact accept rule).  Per-domain κ_d∈[0.6,0.85] keeps domains long so the
 * reject-empty residual ∏(1−P_empty)≈1.  Eight bounded summaries, 8 rank bins, χ²(7) uniformity.
 *
 * SLOW: R replicates × a per-replicate simulate + param chain ⇒ a `_stat_` (long-suite) test (~18 min
 * at R=40).  Gated at R=40 (≈5 ranks/bin) for practical runtime; raise STAT_SBC_R for more power.
 *
 * CALIBRATION (seed 20260628): an early R=160/chain=1500 run with NO freq step-size adaptation showed
 * the two per-domain π_A summaries central-peaked (χ²≈61) — the under-mixing artifact of the
 * high-concentration uniformization-Dirichlet freq move in a short chain (the chain starts at truth and
 * π barely moves), NOT a bug (`_stat_mixdom_train_db` proves the same freq op targets the correct
 * conditional).  With the driver's per-op burn-in adaptation + a lower initial freq concentration
 * (freqConc 8), the R=40 run calibrates ALL 8 summaries: max χ²(7) = 14.4 < 24.3 (99.9% crit), π de-
 * peaked (pi_dom0_A 60.6→14.4, pi_dom1_A 60.6→6.8).  A faster E-step (the runtime is E-step-bound;
 * the GTR WASM Holmes-Rubin E-step could be wired in) would let R rise for tighter calibration.
 */
import { execFileSync } from 'child_process';
import * as path from 'path';

const REPO_ROOT = path.resolve(__dirname, '..', '..');
const SCRIPT = path.join('ts', 'experiments', 'stat-mixdom-train-sbc.ts');

interface DiagResult {
  R: number; used: number; chainIter: number; seed: number; kLo: number; kHi: number;
  nbins: number; maxChi: number; worst: string;
  perSummary: Array<{ name: string; chi2: number }>;
}

describe('MixDom: parameter-training SBC — rank of the true θ is uniform (calibration)', () => {
  it('every parameter summary has a rank histogram consistent with uniform', () => {
    const stdout = execFileSync('npx', ['tsx', SCRIPT], {
      cwd: REPO_ROOT,
      encoding: 'utf8',
      stdio: ['ignore', 'pipe', 'inherit'],
      maxBuffer: 64 * 1024 * 1024,
      env: { ...process.env, STAT_SBC_R: '40', STAT_SBC_CHAIN: '1500', STAT_SEED: '20260628' },
    });

    const marker = '---STAT-RESULT--- ';
    const idx = stdout.indexOf(marker);
    if (idx < 0) throw new Error(`Did not find stat-result marker in stdout; raw stdout:\n${stdout}`);
    const jsonStart = idx + marker.length;
    const jsonEnd = stdout.indexOf('\n', jsonStart);
    const result: DiagResult = JSON.parse(stdout.substring(jsonStart, jsonEnd < 0 ? undefined : jsonEnd));

    // eslint-disable-next-line no-console
    console.log(`MixDom param SBC: used=${result.used}/${result.R}, max χ²(7)=${result.maxChi.toFixed(1)} (worst ${result.worst}); ` +
                result.perSummary.map((s) => `${s.name}=${s.chi2.toFixed(0)}`).join(' '));

    // most replicates landed (a few may be skipped for a degenerate sim / non-finite seed ℓ).
    expect(result.used).toBeGreaterThan(34);
    // χ²(7) critical: 99% = 18.48, 99.9% = 24.32.  CRIT leaves margin over the calibrated max (14.4)
    // while still catching gross miscalibration (the under-mixing failure mode gave χ²≈61; a DB-broken
    // sampler gives χ² in the dozens-to-hundreds).
    expect(result.maxChi).toBeLessThan(CHI2_MAX);
  }, 35 * 60 * 1000);
});

// χ²(7) threshold — margin above the R=40 calibrated max (14.4); the failure modes sit at ≥61.
const CHI2_MAX = 32;
