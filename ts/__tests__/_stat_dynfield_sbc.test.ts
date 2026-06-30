/**
 * Tier 1.5 — dynfield (cap>2 latent-dynamic-field) parameter SBC (simulation-based calibration).
 *
 * The gold-standard end-to-end check that the dynfield field-parameter moves
 * ({@link import('../cluster/dynfield-field-moves')}: piClassGibbs, piFieldSlide, rhoBetaSlide,
 * rhoChainSlide), the site-class Gibbs sweep, their priors, and the moment-matching ELBO scorer all
 * agree: draw θ~prior, simulate data~dynfield(θ), infer θ|data, and verify the rank of the true θ
 * among the posterior draws is UNIFORM (Talts et al. 2018).  Thin wrapper around
 * `ts/experiments/stat-dynfield-sbc.ts` (run in a tsx child).
 *
 * The driver (see its header) uses the recon-matching generative simulator
 * ({@link import('../cluster/dynfield-simulator').simulateDynfieldBlock}: the EXACT augmented
 * (θ, residue) F81-on-DP forward process) and conditions each replicate's inference on its OWN
 * simulated single coupled block over a 2-leaf CHERRY, running the param-only chain (the field moves +
 * site-class Gibbs with the runner's exact accept rule, partition + alignment fixed).
 *
 * CRITICAL — DEPTH-1 EXACTNESS.  The production scorer is the moment-matching ELBO, EXACT only at
 * depth-1.  A 2-leaf CHERRY is depth-1: `dynfieldHistoryBlockLogLikMM == dynfieldHistoryBlockLogLik`
 * (the exact A^m oracle) to ~1e-15 nat.  The driver VERIFIES this per replicate (`maxDepth1Dev`,
 * asserted < 1e-9 below) — a star/deeper tree would conflate the ELBO's approximation error with
 * sampler bias and invalidate the SBC (a star is ~0.03 nat off).
 *
 * SLOW: R replicates × a per-replicate simulate + param chain ⇒ a `_stat_` (long-suite) test.  Gated
 * at R=60 (~7.5 ranks/bin), chain=3500 for practical runtime (~25-30 min); raise STAT_SBC_R for power.
 *
 * CALIBRATION (seed 20260630): eight rank bins, χ²(7) uniformity.  Two corrections during bring-up:
 *  (1) the driver accepts `kind:'gibbs'` ops DETERMINISTICALLY (exactly the runner's rule); running the
 *      piClass/site-class Gibbs draws through the MH test would wrongly reject them and bias the chain.
 *  (2) an early chain=2500 run flagged the piField freq move under-mixing (piField_c0_t0_A rank
 *      histogram right-edge-peaked, χ²≈21 — the classic Dirichlet-proposal-in-a-short-chain artifact,
 *      the same mode the mixdom π SBC hit, NOT a sampler bug: the field-move DB gate
 *      `dynfield-field-moves.test.ts (D)` proves each MH move targets the correct conditional).  Fixed
 *      by a longer chain (3500) + a lower initial piField proposal concentration (κ=30 ⇒ bigger π
 *      steps) + the driver's per-op burn-in step adaptation; piField χ² fell 21→3.
 * With both fixes EVERY summary calibrates: max χ²(7) = 9.3 at this seed (rho_0), 9.6 at an independent
 * seed (777001) — flat rank histograms throughout, well under the 24.32 (99.9%) critical value.
 */
import { execFileSync } from 'child_process';
import * as path from 'path';

const REPO_ROOT = path.resolve(__dirname, '..', '..');
const SCRIPT = path.join('ts', 'experiments', 'stat-dynfield-sbc.ts');

interface DiagResult {
  R: number; used: number; chainIter: number; seed: number; m: number;
  nbins: number; maxChi: number; worst: string; maxDepth1Dev: number;
  perSummary: Array<{ name: string; chi2: number }>;
}

describe('dynfield: parameter SBC — rank of the true θ is uniform (calibration)', () => {
  it('every field-parameter summary has a rank histogram consistent with uniform', () => {
    const stdout = execFileSync('npx', ['tsx', SCRIPT], {
      cwd: REPO_ROOT,
      encoding: 'utf8',
      stdio: ['ignore', 'pipe', 'inherit'],
      maxBuffer: 64 * 1024 * 1024,
      // Calibrated gate config; each knob is overridable from the environment for a quick smoke
      // (e.g. `STAT_SBC_R=4 STAT_SBC_CHAIN=500`), defaulting to the committed R=60/chain=3500.
      env: {
        ...process.env,
        STAT_SBC_R: process.env.STAT_SBC_R ?? '60',
        STAT_SBC_CHAIN: process.env.STAT_SBC_CHAIN ?? '3500',
        STAT_SBC_M: process.env.STAT_SBC_M ?? '12',
        STAT_SEED: process.env.STAT_SEED ?? '20260630',
      },
    });

    const marker = '---STAT-RESULT--- ';
    const idx = stdout.indexOf(marker);
    if (idx < 0) throw new Error(`Did not find stat-result marker in stdout; raw stdout:\n${stdout}`);
    const jsonStart = idx + marker.length;
    const jsonEnd = stdout.indexOf('\n', jsonStart);
    const result: DiagResult = JSON.parse(stdout.substring(jsonStart, jsonEnd < 0 ? undefined : jsonEnd));

    // eslint-disable-next-line no-console
    console.log(`dynfield param SBC: used=${result.used}/${result.R}, depth1Dev=${result.maxDepth1Dev.toExponential(2)}, ` +
                `max χ²(7)=${result.maxChi.toFixed(1)} (worst ${result.worst}); ` +
                result.perSummary.map((s) => `${s.name}=${s.chi2.toFixed(0)}`).join(' '));

    // most replicates landed (none should be skipped on a clean fixture).
    expect(result.used).toBeGreaterThan(54);
    // DEPTH-1 EXACTNESS: the MM scorer must equal the exact A^m oracle on the cherry, or the SBC would
    // validate a mismatched (approximate) model.  ~1e-15 in practice; 1e-9 leaves float-noise margin.
    expect(result.maxDepth1Dev).toBeLessThan(1e-9);
    // χ²(7) critical: 99% = 18.48, 99.9% = 24.32.  CRIT leaves margin over the calibrated max while
    // still catching gross miscalibration (a DB-broken sampler gives χ² in the dozens-to-hundreds).
    expect(result.maxChi).toBeLessThan(CHI2_MAX);
  }, 45 * 60 * 1000);
});

// χ²(7) threshold — the 99.9% critical value (24.32), with healthy margin over the calibrated max
// (~9.3-9.6 across two seeds) yet far below the failure modes (DB-broken / under-mixing sit at ≥21).
const CHI2_MAX = 24.32;
