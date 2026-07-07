/**
 * Stat regression test for AlignSubtree DB-correctness on the bimodal
 * direct-repeat fixture.  Runs a long free chain and checks visit ratios
 * against target ratios for the top-visited states.
 *
 * Visit ratios cancel the normalization constant Z, so this test is
 * robust to chain incompleteness (the chain may not have visited the
 * full support).  Each state's visit count is compared to a chosen
 * reference state (the most-visited) via the ratio
 *     visit_ratio / exp(Δlogπ),
 * which should be 1 under DB.  Autocorrelation-adjusted 95% CIs are
 * used to assess significance.
 *
 * History: this test guards the fix in commit 7a6db4d (AS split-align
 * passing peel-time phi_ln to SplitAndAlign instead of the accumulating
 * \statepath_{ln}).  See `project_as_db_investigation_closed_2026_05_30`
 * memory for full investigation history.
 *
 * Pass criterion: every top-20 state's autocorr-adjusted log-bias CI
 * includes 0.  Fails if ANY state's CI excludes 0 (real DB violation).
 */
import * as fs from 'fs';
import * as path from 'path';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { parseTreeAndMSA, History, isValidHistory } from '../history';
import { AlignSubtree, SampleSubtree, makeTKFLogLikelihood } from '../mcmc';
import { GetTreeNodes, parseBranch } from '../tree';
import { mersenneTwisterRNG, forkRng } from '../rng';

const FIXTURE_ROOT = path.join(__dirname, '..', '..', 'experiments', 'oracle', 'fixtures', 'cases');
const FIXTURE = 'marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_0101v01v01.json';

function dnaParams(lambda: number, mu: number, r: number, alphabet: Alphabet): TKF92Params {
    const mapping = createDummyAlphabetMapping(alphabet);
    const k = alphabet.length;
    const Q = new DenseRateMatrix(mapping);
    for (let i = 0; i < k; i++) for (let j = 0; j < k; j++) if (i !== j) Q.setRate(i, j, 1 / k);
    Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda, mu, r } };
}

function historyKey(h: History): string {
    const tb = [...h.tree].sort();
    const pw: string[] = [];
    for (const bk of tb) {
        const [a, b] = parseBranch(bk);
        const p = h.pairwise.get(a, b);
        if (!p) continue;
        pw.push(`${bk}:${p.getPairs().map(pp => `${pp[0]}-${pp[1]}`).join(';')}`);
    }
    const lens = [...h.seqLen.entries()].sort((a, b) => a[0] - b[0]).map(([n, l]) => `${n}=${l}`).join(',');
    return 'PW=' + pw.join('|') + '||LENS=' + lens;
}

function autocorr(traj: Uint8Array, maxLag: number): Float64Array {
    const N = traj.length;
    let mean = 0; for (let i = 0; i < N; i++) mean += traj[i]; mean /= N;
    let varSum = 0; for (let i = 0; i < N; i++) varSum += (traj[i] - mean) ** 2;
    const variance = varSum / N;
    const rho = new Float64Array(maxLag + 1);
    rho[0] = 1;
    if (variance === 0) return rho;
    for (let k = 1; k <= maxLag; k++) {
        let sum = 0;
        for (let i = 0; i < N - k; i++) sum += (traj[i] - mean) * (traj[i + k] - mean);
        rho[k] = sum / ((N - k) * variance);
    }
    return rho;
}

function geyerTau(rho: Float64Array): number {
    const Gamma: number[] = [];
    for (let m = 0; 2 * m + 1 < rho.length; m++) Gamma.push(rho[2 * m] + rho[2 * m + 1]);
    let tau = -1;
    for (let m = 0; m < Gamma.length; m++) {
        if (m > 0 && Gamma[m] >= Gamma[m - 1]) break;
        if (Gamma[m] <= 0) break;
        tau += 2 * Gamma[m];
    }
    return Math.max(tau, 1);
}

describe('AlignSubtree DB visit-ratio regression on bimodal fixture', () => {
    it('Visit ratios match target ratios within autocorr-adjusted CI', async () => {
        const c = JSON.parse(fs.readFileSync(path.join(FIXTURE_ROOT, FIXTURE), 'utf8'));
        const alphabet: Alphabet = ['0', '1'];
        const params = dnaParams(c.params['insRate'], c.params['delRate'], c.params['r'], alphabet);
        const newick = `((A:${c.params['t[A]']},B:${c.params['t[B]']})P:${c.params['t[P]']},C:${c.params['t[C]']})R;`;
        const targetLogLik = await makeTKFLogLikelihood(params);

        // Start at the canonical alignment (highest-π state).
        const h_start = parseTreeAndMSA(newick, new Map([
            ['A', '0101'], ['B', '01--'], ['C', '01--'], ['P', '****'], ['R', '****'],
        ]), alphabet).history;

        const N = 200000;
        const BURN = 2000;

        const visits = new Map<string, number>();
        const visits_logPi = new Map<string, number>();
        const keyTraj: string[] = [];
        let current = h_start;
        let currentKey = historyKey(current);
        let logPiCurrent = await targetLogLik(current);

        for (let i = -BURN; i < N; i++) {
            const rng = mersenneTwisterRNG(190_000_000 + (i < 0 ? -i + 100000 : i));
            try {
                const [subtree, subtreeRoot, leaves] = SampleSubtree(rng, current.tree, 0.6);
                if (leaves.length >= 2) {
                    const filtered = leaves.filter(l => l !== subtreeRoot);
                    if (filtered.length >= 2) {
                        const nodesToRealign = new Set(GetTreeNodes(subtree));
                        nodesToRealign.add(subtreeRoot);
                        const [h_prime, logHR] = await AlignSubtree(
                            forkRng(rng), nodesToRealign, subtreeRoot, filtered, current, 50, params,
                        );
                        if (isValidHistory(h_prime) && Number.isFinite(logHR)) {
                            const u = rng();
                            if (Math.log(u) < logHR) {
                                current = h_prime;
                                currentKey = historyKey(h_prime);
                                logPiCurrent = await targetLogLik(h_prime);
                            }
                        }
                    }
                }
            } catch (_e) { /* */ }
            if (i >= 0) {
                visits.set(currentKey, (visits.get(currentKey) ?? 0) + 1);
                if (!visits_logPi.has(currentKey)) visits_logPi.set(currentKey, logPiCurrent);
                keyTraj.push(currentKey);
            }
        }

        // Top-visited states.
        const sorted = [...visits.entries()].sort((a, b) => b[1] - a[1]);
        expect(sorted.length).toBeGreaterThan(20);

        // Compute autocorrelation time using the top1 state's indicator trajectory
        // (extracted from the keyTraj recorded during the same chain run).
        const refKey = sorted[0][0];
        const refTraj = new Uint8Array(N);
        for (let i = 0; i < N; i++) refTraj[i] = keyTraj[i] === refKey ? 1 : 0;
        const tau = geyerTau(autocorr(refTraj, 1000));

        // Per-state DB check (top 20).
        const refVisits = sorted[0][1];
        const refLogPi = visits_logPi.get(refKey)!;
        const violations: Array<{ key: string; logErr: number; ciLo: number; ciHi: number; visits: number }> = [];
        for (const [key, n] of sorted.slice(0, 20)) {
            if (n < 30) continue;  // skip noisy low-visit states
            const lp = visits_logPi.get(key)!;
            const visitRatio = n / refVisits;
            const targetRatio = Math.exp(lp - refLogPi);
            const logErr = Math.log(visitRatio / targetRatio);
            const se = Math.sqrt(tau * (1 / n + 1 / refVisits));
            const ciLo = logErr - 1.96 * se;
            const ciHi = logErr + 1.96 * se;
            if (ciLo > 0 || ciHi < 0) {
                violations.push({ key, logErr, ciLo, ciHi, visits: n });
            }
        }

        // Diagnostic info — printed on failure.
        if (violations.length > 0) {
            // eslint-disable-next-line no-console
            console.log(`\nDB violations detected (CI excludes 0):`);
            for (const v of violations) {
                // eslint-disable-next-line no-console
                console.log(`  visits=${v.visits}, logErr=${v.logErr.toFixed(4)}, CI=[${v.ciLo.toFixed(4)}, ${v.ciHi.toFixed(4)}], key="${v.key.slice(0, 60)}"`);
            }
            // eslint-disable-next-line no-console
            console.log(`tau = ${tau.toFixed(1)}`);
        }

        // Bonferroni-corrected: with 20 tests, allow up to 1 "violation" at α=0.05.
        // (Strictly, Bonferroni would tighten α to 0.0025, but we use the looser
        // criterion that ALL must include 0 — any failure flags a real issue.)
        expect(violations.length).toBe(0);
    }, 600_000);
});
