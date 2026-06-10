/**
 * Restricted (S3, T1) chain with autocorrelation analysis.
 * Logs full state trajectory, computes:
 *  - autocorrelation function ρ_k for k=0..K
 *  - integrated autocorrelation time τ_int = 1 + 2 Σ ρ_k (Geyer's initial monotone sequence)
 *  - effective sample size ESS = N / τ_int
 *  - proper standard error on visit count = sqrt(target_count × τ_int)
 *  - 95% CI on µ(T1)/µ(S3) ratio
 */
import * as fs from 'fs';
import * as path from 'path';
import { fileURLToPath } from 'url';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { parseTreeAndMSA, History } from '../history';
import { AlignSubtree, SampleSubtree, makeTKFLogLikelihood } from '../mcmc';
import { GetTreeNodes } from '../tree';
import { mersenneTwisterRNG } from '../rng';
import { isValidHistory } from '../history';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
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

const c = JSON.parse(fs.readFileSync(path.join(FIXTURE_ROOT, FIXTURE), 'utf8'));
const alphabet: Alphabet = ['0', '1'];
const params = dnaParams(c.params['insRate'], c.params['delRate'], c.params['r'], alphabet);
const newick = `((A:${c.params['t[A]']},B:${c.params['t[B]']})P:${c.params['t[P]']},C:${c.params['t[C]']})R;`;

const h_S3 = parseTreeAndMSA(newick, new Map([
    ['A', '0101'], ['B', '--01'], ['C', '01--'], ['P', '****'], ['R', '****'],
]), alphabet).history;
const h_T1 = parseTreeAndMSA(newick, new Map([
    ['A', '0101'], ['B', '-0-1'], ['C', '01--'], ['P', '****'], ['R', '****'],
]), alphabet).history;

const targetLogLik = makeTKFLogLikelihood(params);
const logPi_S3 = await targetLogLik(h_S3);
const logPi_T1 = await targetLogLik(h_T1);
const logPiRatio = logPi_T1 - logPi_S3;
console.log(`logπ(S3) = ${logPi_S3.toFixed(4)},  logπ(T1) = ${logPi_T1.toFixed(4)},  Δπ = ${logPiRatio.toFixed(4)}`);
console.log(`Target µ(T1)/(µ(T1)+µ(S3)) = ${(Math.exp(logPi_T1)/(Math.exp(logPi_S3)+Math.exp(logPi_T1))).toExponential(4)}\n`);

function historyKey(h: History): string {
    const tb = [...h.tree].sort();
    const pw: string[] = [];
    for (const bk of tb) {
        const [a, b] = bk.split(',').map(Number);
        const p = h.pairwise.get(a, b);
        if (!p) continue;
        pw.push(`${bk}:${p.getPairs().map(pp => `${pp[0]}-${pp[1]}`).join(';')}`);
    }
    const lens = [...h.seqLen.entries()].sort((a, b) => a[0] - b[0]).map(([n, l]) => `${n}=${l}`).join(',');
    return 'PW=' + pw.join('|') + '||LENS=' + lens;
}
const k_S3 = historyKey(h_S3);
const k_T1 = historyKey(h_T1);

async function runRestrictedChain(N: number, seedBase: number, startAt: History): Promise<Int8Array> {
    // trajectory[t] = 0 (S3), 1 (T1)
    const traj = new Int8Array(N);
    let current = startAt;
    let currentKey = historyKey(current);
    for (let i = 0; i < N; i++) {
        const rng = mersenneTwisterRNG(seedBase + i);
        try {
            const [subtree, subtreeRoot, leaves] = SampleSubtree(rng, current.tree, 0.6);
            if (leaves.length < 2) {
                traj[i] = currentKey === k_T1 ? 1 : 0;
                continue;
            }
            const filtered = leaves.filter(l => l !== subtreeRoot);
            if (filtered.length < 2) {
                traj[i] = currentKey === k_T1 ? 1 : 0;
                continue;
            }
            const nodesToRealign = new Set(GetTreeNodes(subtree));
            nodesToRealign.add(subtreeRoot);
            const [h_prime, logHR] = await AlignSubtree(
                rng, nodesToRealign, subtreeRoot, filtered, current, 50, params,
            );
            if (!isValidHistory(h_prime) || !Number.isFinite(logHR)) {
                traj[i] = currentKey === k_T1 ? 1 : 0;
                continue;
            }
            const newKey = historyKey(h_prime);
            // Restrict: only accept if h_prime is S3 or T1 (or stays at current).
            if (newKey !== k_S3 && newKey !== k_T1) {
                traj[i] = currentKey === k_T1 ? 1 : 0;
                continue;
            }
            // M-H accept/reject.
            const u = rng();
            if (Math.log(u) < logHR) {
                current = h_prime;
                currentKey = newKey;
            }
        } catch (_e) { /* */ }
        traj[i] = currentKey === k_T1 ? 1 : 0;
    }
    return traj;
}

function autocorr(traj: Int8Array, maxLag: number): { rho: Float64Array; meanX: number; varX: number } {
    const N = traj.length;
    let mean = 0;
    for (let i = 0; i < N; i++) mean += traj[i];
    mean /= N;
    let varSum = 0;
    for (let i = 0; i < N; i++) varSum += (traj[i] - mean) ** 2;
    const variance = varSum / N;
    const rho = new Float64Array(maxLag + 1);
    rho[0] = 1;
    for (let k = 1; k <= maxLag; k++) {
        let sum = 0;
        for (let i = 0; i < N - k; i++) sum += (traj[i] - mean) * (traj[i + k] - mean);
        rho[k] = sum / ((N - k) * variance);
    }
    return { rho, meanX: mean, varX: variance };
}

function integratedAutocorr(rho: Float64Array, method: 'geyer' | 'simple' = 'geyer'): number {
    if (method === 'simple') {
        let tau = 1;
        for (let k = 1; k < rho.length; k++) {
            if (rho[k] <= 0) break;
            tau += 2 * rho[k];
        }
        return tau;
    }
    // Geyer's initial monotone sequence (IMSE): pair consecutive lags into sums Γ_m = ρ_{2m} + ρ_{2m+1},
    // accept Γ_m while strictly decreasing and positive.
    const Gamma: number[] = [];
    for (let m = 0; 2 * m + 1 < rho.length; m++) {
        Gamma.push(rho[2 * m] + rho[2 * m + 1]);
    }
    let tau = -1;  // because Γ_0 = ρ_0 + ρ_1 = 1 + ρ_1, and we want 1 + 2 Σ_{k>0} ρ_k
    for (let m = 0; m < Gamma.length; m++) {
        if (m > 0 && Gamma[m] >= Gamma[m - 1]) break;
        if (Gamma[m] <= 0) break;
        tau += 2 * Gamma[m];
    }
    return tau;
}

const N = 100000;
console.log(`Running restricted (S3, T1) chain, N=${N} iterations, starting at S3.`);
const traj = await runRestrictedChain(N, 50_000_000, h_S3);
let nT1 = 0;
for (let i = 0; i < N; i++) if (traj[i] === 1) nT1++;
const nS3 = N - nT1;
console.log(`Visits: S3=${nS3}, T1=${nT1}.  T1 frac = ${(nT1/N).toExponential(4)}`);
console.log(`Target T1 frac = ${(Math.exp(logPi_T1)/(Math.exp(logPi_S3)+Math.exp(logPi_T1))).toExponential(4)}\n`);

console.log(`Computing autocorrelation up to lag 1000...`);
const { rho, meanX, varX } = autocorr(traj, 1000);
console.log(`mean = ${meanX.toExponential(4)},  var = ${varX.toExponential(4)}`);
console.log(`ρ_1 = ${rho[1].toFixed(4)},  ρ_5 = ${rho[5].toFixed(4)},  ρ_10 = ${rho[10].toFixed(4)},  ρ_50 = ${rho[50].toFixed(4)},  ρ_100 = ${rho[100].toFixed(4)},  ρ_500 = ${rho[500].toFixed(4)}\n`);

const tau_geyer = integratedAutocorr(rho, 'geyer');
const tau_simple = integratedAutocorr(rho, 'simple');
const ESS_geyer = N / tau_geyer;
const ESS_simple = N / tau_simple;
console.log(`τ (Geyer IMSE)  = ${tau_geyer.toFixed(2)},  ESS = ${ESS_geyer.toFixed(0)}`);
console.log(`τ (simple sum)  = ${tau_simple.toFixed(2)},  ESS = ${ESS_simple.toFixed(0)}\n`);

// SE on T1 fraction = sqrt(p(1-p) × τ / N).
const p = nT1 / N;
const p_target = Math.exp(logPi_T1) / (Math.exp(logPi_S3) + Math.exp(logPi_T1));
const se_geyer = Math.sqrt(p * (1 - p) * tau_geyer / N);
const se_simple = Math.sqrt(p * (1 - p) * tau_simple / N);
const ci95_geyer = [p - 1.96 * se_geyer, p + 1.96 * se_geyer];
const ci95_simple = [p - 1.96 * se_simple, p + 1.96 * se_simple];
console.log(`T1 fraction:  observed = ${p.toExponential(4)},  target = ${p_target.toExponential(4)}`);
console.log(`  Bias (obs/target) = ${(p/p_target).toFixed(4)}  =  ${(Math.log(p/p_target)).toFixed(4)} nat`);
console.log(`  95% CI (Geyer):  [${ci95_geyer[0].toExponential(4)}, ${ci95_geyer[1].toExponential(4)}]`);
console.log(`    in nat:  [${Math.log(ci95_geyer[0]/p_target).toFixed(4)}, ${Math.log(ci95_geyer[1]/p_target).toFixed(4)}]`);
console.log(`  95% CI (simple): [${ci95_simple[0].toExponential(4)}, ${ci95_simple[1].toExponential(4)}]`);
console.log(`    in nat:  [${Math.log(ci95_simple[0]/p_target).toFixed(4)}, ${Math.log(ci95_simple[1]/p_target).toFixed(4)}]`);

console.log(`\nIf 95% CI on (bias in nat) includes 0, the chain is consistent with DB.`);
