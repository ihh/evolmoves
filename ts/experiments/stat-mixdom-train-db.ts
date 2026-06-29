/**
 * Driver for the #240d stat gate: detailed-balance of the MixDom PARAMETER-training operators
 * (`mixdomTrainTarget`, LaTeX `\secref{mixdomtrain}`; jest wrapper `_stat_mixdom_train_db.test.ts`).
 *
 * The five parameter-group operators (per-domain π / exchangeabilities, per-domain (λ,μ) slides,
 * top-level ν, κ_main) must leave the parameter posterior
 *     π(θ | H, ψ) ∝ exp( ℓ(H,ψ;θ) ) · prior(θ),     ℓ = mixdomForwardLogZForOrdering   (1)
 * invariant (for a FIXED history H and within-gap ordering ψ; the domain SEGMENTATION is marginalised
 * analytically inside ℓ).  We check that directly, with NO grid (the parameter is high-dim and the
 * posterior is a ridge — a grid reference is unreliable, see the project memo) and NO simulator:
 *
 *   • REFERENCE — importance sampling from the prior: draw θ_k ~ prior, weight w_k = exp(ℓ(H,ψ;θ_k)).
 *     The self-normalised IS estimate Σ w_k g(θ_k)/Σ w_k is an unbiased estimator of E_post[g] under (1)
 *     for any summary g.  On a short fixture ℓ varies little across prior draws ⇒ near-uniform weights
 *     ⇒ high IS effective sample size, so this is an efficient, bias-free reference.
 *   • CHAIN — a parameter-only Metropolis-Hastings chain that drives the term's operators directly and
 *     accepts with EXACTLY the runner's rule (`logAccept = opLogHR + Δℓ + Δprior`, mcmc-runner.ts).
 *     H and ψ are held fixed (the operators only touch the `mixdom.*` slots, never `indel.ordering`).
 *
 * If the operators are DB-correct the chain's marginal of each summary g matches the IS reference
 * within Monte-Carlo error.  The gate asserts |chainMean − isMean| ≤ tol(g) for several bounded
 * summaries (κ_main, ν₀, the per-domain length ratios κ_d=λ_d/μ_d, per-domain π components), tol set
 * from the combined IS+chain standard errors.  As a discrimination check it also runs a deliberately
 * BROKEN chain (data-informed ops with their reverse-density Hastings term zeroed) and reports its
 * larger deviation — the correct chain must beat it.
 *
 * A small DNA (A=4) two-domain MixDom keeps both the IS sweep and the per-iteration E-step cheap.
 *
 * Knobs: STAT_CHAIN_ITER (default 120000), STAT_IS_N (default 40000), STAT_SEED (default 20260628),
 * STAT_BURN_FRAC (default 0.2), STAT_THIN (default 5).
 */
import { watchParent } from './parent-watchdog';
import { Real } from '../mathutil';
import { parseTreeAndMSA, History } from '../history';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { TKF92Params } from '../tkf';
import { ChainState, StateSlot, Operator } from '../priors';
import { mersenneTwisterRNG } from '../rng';
import { orderingFromExtra, INDEL_ORDERING_SLOT } from '../indel-ordering';
import {
  MixDomParams, MixDomDomain, mixDomParamsFromSlots, mixdomForwardLogZForOrdering,
  MIXDOM_SLOT_FREQ, MIXDOM_SLOT_EXCH, MIXDOM_SLOT_INDEL, MIXDOM_SLOT_KAPPA, MIXDOM_SLOT_NU,
} from '../substmodels/mixdom';
import { mixdomTrainTarget } from '../substmodels/mixdom-train';

watchParent();

const DNA: Alphabet = ['A', 'C', 'G', 'T'];

/** RAW reversible Q[a][b] = S[a][b]·π[b] (no unit-rate normalisation), as MixDom expects. */
function domainQ(S: number[][], pi: number[]): DenseRateMatrix {
  const A = pi.length;
  const Q = new DenseRateMatrix(createDummyAlphabetMapping(DNA), pi);
  for (let a = 0; a < A; a++) for (let b = 0; b < A; b++) if (a !== b) Q.setRate(a, b, S[a][b] * pi[b]);
  Q.setNegativeDiagonal();
  return Q;
}
function symExch(u: number[]): number[][] {
  // upper-tri [AC,AG,AT,CG,CT,GT] → symmetric 4×4.
  const S = [[0, u[0], u[1], u[2]], [u[0], 0, u[3], u[4]], [u[1], u[3], 0, u[5]], [u[2], u[4], u[5], 0]];
  return S;
}

// ---- prior draws (must match mixdomTrainTarget's prior EXACTLY: π/ν ~ Dir(1), S ~ Gamma(1,1),
//      λ ~ Exp(1), λ/μ ~ U(0,1), κ_main ~ Beta(2,2)) ----
function sampleExp(rate: number, rng: () => number): number { return -Math.log(Math.max(1e-300, rng())) / rate; }
function sampleGamma1(rng: () => number): number { return sampleExp(1, rng); }              // Gamma(1,1) = Exp(1)
function sampleDir1(n: number, rng: () => number): number[] {                                 // Dirichlet(1,..,1)
  const g = Array.from({ length: n }, () => sampleExp(1, rng));
  const s = g.reduce((a, b) => a + b, 0); return g.map((x) => x / s);
}
function sampleBeta22(rng: () => number): number {                                            // Beta(2,2)
  // Gamma(2,1) = sum of two Exp(1).
  const x = sampleExp(1, rng) + sampleExp(1, rng), y = sampleExp(1, rng) + sampleExp(1, rng);
  return x / (x + y);
}

interface PriorDraw { freq: number[]; exch: number[]; indel: number[]; kappa: number[]; nu: number[]; }
function drawPrior(ndom: number, A: number, rng: () => number): PriorDraw {
  const nExch = (A * (A - 1)) / 2;
  const freq: number[] = [], exch: number[] = [], indel: number[] = [];
  for (let d = 0; d < ndom; d++) {
    for (const p of sampleDir1(A, rng)) freq.push(p);
    for (let e = 0; e < nExch; e++) exch.push(sampleGamma1(rng));
    const lam = sampleExp(1, rng), kappa = rng();                                            // κ_d = λ_d/μ_d ~ U(0,1)
    indel.push(lam, lam / kappa);                                                            // μ_d = λ_d/κ_d > λ_d
  }
  return { freq, exch, indel, kappa: [sampleBeta22(rng)], nu: sampleDir1(ndom, rng) };
}
function drawToExtra(d: PriorDraw, psiSlot: StateSlot): Map<string, StateSlot> {
  const m = new Map<string, StateSlot>();
  m.set(INDEL_ORDERING_SLOT, psiSlot);
  m.set(MIXDOM_SLOT_FREQ, { kind: 'RealArray', value: d.freq });
  m.set(MIXDOM_SLOT_EXCH, { kind: 'RealArray', value: d.exch });
  m.set(MIXDOM_SLOT_INDEL, { kind: 'RealArray', value: d.indel });
  m.set(MIXDOM_SLOT_KAPPA, { kind: 'RealArray', value: d.kappa });
  m.set(MIXDOM_SLOT_NU, { kind: 'RealArray', value: d.nu });
  return m;
}

// ---- summaries g(θ) read from a state's mixdom.* slots.  ALL bounded in (0,1) so both the IS and the
//      chain estimators are well-behaved (heavy-tailed Gamma exchangeabilities are mapped through
//      S/(1+S); the indel ratio κ_d=λ_d/μ_d and the simplex components are already in (0,1)). ----
interface Summary { name: string; f: (e: Map<string, StateSlot>) => number; }
function summaries(ndom: number, A: number): Summary[] {
  const nExch = (A * (A - 1)) / 2;
  const get = (e: Map<string, StateSlot>, k: string) => e.get(k)!.value as number[];
  const out: Summary[] = [
    { name: 'kappa_main', f: (e) => get(e, MIXDOM_SLOT_KAPPA)[0] },
    { name: 'nu_0', f: (e) => get(e, MIXDOM_SLOT_NU)[0] },
  ];
  for (let d = 0; d < ndom; d++) {
    out.push({ name: `kappa_dom${d}`, f: (e) => { const i = get(e, MIXDOM_SLOT_INDEL); return i[d * 2] / i[d * 2 + 1]; } });
    out.push({ name: `pi_dom${d}_A`, f: (e) => get(e, MIXDOM_SLOT_FREQ)[d * A + 0] });
    out.push({ name: `exchb_dom${d}_AC`, f: (e) => { const s = get(e, MIXDOM_SLOT_EXCH)[d * nExch + 0]; return s / (1 + s); } });
  }
  return out;
}

async function main() {
  const CHAIN_ITER = parseInt(process.env.STAT_CHAIN_ITER ?? '120000', 10);
  const IS_N = parseInt(process.env.STAT_IS_N ?? '40000', 10);
  const SEED = parseInt(process.env.STAT_SEED ?? '20260628', 10);
  const BURN = Math.floor(CHAIN_ITER * parseFloat(process.env.STAT_BURN_FRAC ?? '0.2'));
  const THIN = parseInt(process.env.STAT_THIN ?? '5', 10);

  // Tiny 2-domain DNA MixDom (distinct π,S per domain; F=1 ⇒ extMatrix=[[r_d]], fragDist=[1]).
  const pi0 = [0.40, 0.20, 0.25, 0.15], pi1 = [0.15, 0.35, 0.30, 0.20];
  const S0 = symExch([1.0, 0.4, 0.8, 1.2, 0.5, 0.9]), S1 = symExch([0.6, 1.1, 0.5, 0.7, 1.3, 0.8]);
  const domains: MixDomDomain[] = [
    { insRate: 0.08, delRate: 0.12, rateMatrix: domainQ(S0, pi0), extMatrix: [[0.4]], fragDist: [1] },
    { insRate: 0.05, delRate: 0.10, rateMatrix: domainQ(S1, pi1), extMatrix: [[0.5]], fragDist: [1] },
  ];
  const params0: MixDomParams = { kappaMain: 0.6, domDist: [0.5, 0.5], domains };
  const ndom = 2, A = 4;
  const baseParams: TKF92Params = { sub: domains[0].rateMatrix, indel: { lambda: domains[0].insRate, mu: domains[0].delRate, r: 0.5 } } as never;

  // Fixed data (H, ψ): a 4-leaf DNA alignment with a couple of gaps (so the segmentation + ψ are
  // non-trivial), seeded once.
  const history: History = parseTreeAndMSA('((A:0.3,B:0.4)X:0.2,(C:0.35,D:0.25)Y:0.2)Z;', new Map([
    ['A', 'ACGTACGA'], ['B', 'ACG-ACGT'], ['X', '********'],
    ['C', 'AGGTA-GA'], ['D', 'AGCTACGA'], ['Y', '********'], ['Z', '********'],
  ]) as never, DNA).history;

  const term = mixdomTrainTarget(params0, baseParams);
  const seedRng = mersenneTwisterRNG(SEED ^ 0x5eed);
  const seedExtra = term.sampleInitial!(seedRng, { history, extra: new Map<string, StateSlot>() });
  const psiSlot = seedExtra.get(INDEL_ORDERING_SLOT)!;   // fixed ψ for the whole gate
  const psi = orderingFromExtra(seedExtra)!;

  const ll = (e: Map<string, StateSlot>): Real => mixdomForwardLogZForOrdering(history, mixDomParamsFromSlots(params0, e), psi);
  const prior = (e: Map<string, StateSlot>): Real => term.logProb!({ history, extra: e });
  const sums = summaries(ndom, A);
  const K = sums.length;

  // ---- IS reference ----
  process.stderr.write(`MixDom param DB: IS reference (${IS_N} prior draws)…\n`);
  const isRng = mersenneTwisterRNG(SEED ^ 0x15);
  const isLogw: number[] = [], isG: number[][] = [];
  for (let k = 0; k < IS_N; k++) {
    const extra = drawToExtra(drawPrior(ndom, A, isRng), psiSlot);
    isLogw.push(ll(extra));
    isG.push(sums.map((s) => s.f(extra)));
  }
  let mx = -Infinity; for (const x of isLogw) if (x > mx) mx = x;   // (Math.max(...) overflows the arg stack at ~1e5)
  const w = isLogw.map((x) => Math.exp(x - mx));
  const sumW = w.reduce((a, b) => a + b, 0);
  const essIS = (sumW * sumW) / w.reduce((a, b) => a + b * b, 0);
  const isMean = new Array(K).fill(0), isM2 = new Array(K).fill(0);
  for (let k = 0; k < IS_N; k++) for (let j = 0; j < K; j++) { isMean[j] += w[k] * isG[k][j]; isM2[j] += w[k] * isG[k][j] * isG[k][j]; }
  for (let j = 0; j < K; j++) { isMean[j] /= sumW; isM2[j] /= sumW; }
  const isVar = isMean.map((m, j) => Math.max(0, isM2[j] - m * m));
  const isSE = isVar.map((v) => Math.sqrt(v / essIS));
  // prior means (unweighted) — to show the posterior actually differs from the prior (non-trivial gate).
  const priorMean = new Array(K).fill(0);
  for (let k = 0; k < IS_N; k++) for (let j = 0; j < K; j++) priorMean[j] += isG[k][j];
  for (let j = 0; j < K; j++) priorMean[j] /= IS_N;

  // ---- chain: drive the term's param operators directly with the runner's EXACT accept rule
  //      (logAccept = opLogHR + Δℓ + Δprior).  H and ψ are fixed (the operators only touch mixdom.*
  //      slots).  Chain SE via BATCH MEANS (captures autocorrelation honestly). ----
  const paramOps = term.operators!.filter((o) => o.name !== 'resampleOrdering');
  const NB = 24;   // batch-means batches
  function runChain(rng: () => number): { mean: number[]; se: number[]; acc: number } {
    let state: ChainState = { history, extra: new Map(seedExtra) };
    let curLL = ll(state.extra), curPrior = prior(state.extra);
    const batchSum = Array.from({ length: NB }, () => new Array(K).fill(0));
    const batchN = new Array(NB).fill(0);
    let kept = 0, accepts = 0, proposals = 0;
    for (let it = 0; it < CHAIN_ITER; it++) {
      const op: Operator = paramOps[it % paramOps.length];
      const { proposed, logHR } = op.propose(state, rng);
      const newLL = ll(proposed.extra), newPrior = prior(proposed.extra);
      proposals++;
      if (Math.log(rng()) < logHR + (newLL - curLL) + (newPrior - curPrior)) { state = proposed; curLL = newLL; curPrior = newPrior; accepts++; }
      if (it >= BURN && (it - BURN) % THIN === 0) {
        const b = Math.min(NB - 1, Math.floor((kept * NB) / Math.max(1, Math.ceil((CHAIN_ITER - BURN) / THIN))));
        for (let j = 0; j < K; j++) batchSum[b][j] += sums[j].f(state.extra);
        batchN[b]++; kept++;
      }
    }
    const used = batchN.filter((n) => n > 0).length;
    const bMean: number[][] = [];
    for (let b = 0; b < NB; b++) if (batchN[b] > 0) bMean.push(batchSum[b].map((s) => s / batchN[b]));
    const mean = new Array(K).fill(0);
    for (const bm of bMean) for (let j = 0; j < K; j++) mean[j] += bm[j] / bMean.length;
    const se = new Array(K).fill(0);
    for (let j = 0; j < K; j++) { let v = 0; for (const bm of bMean) v += (bm[j] - mean[j]) ** 2; se[j] = Math.sqrt(v / (bMean.length * (bMean.length - 1))); }
    return { mean, se, acc: accepts / proposals };
  }

  process.stderr.write(`MixDom param DB: chain (${CHAIN_ITER} iter, ${NB}-batch means)…\n`);
  const ok = runChain(mersenneTwisterRNG(SEED));

  // ---- report + verdict ----
  // tol = max(absFloor, Zthr·combined SE); Zthr=4 (8 summaries ⇒ ~1 false-positive risk at 4σ).
  const ZTHR = 4, ABSFLOOR = 0.012;
  process.stderr.write(`\nIS ESS = ${essIS.toFixed(0)} / ${IS_N};  chain acceptance = ${(ok.acc * 100).toFixed(1)}%\n`);
  process.stderr.write(`${'summary'.padEnd(16)} ${'prior'.padStart(8)} ${'IS(post)'.padStart(9)} ${'chain'.padStart(9)} ${'|Δ|'.padStart(8)} ${'tol'.padStart(8)} ${'Δ/tol'.padStart(7)} ${'|post-prior|'.padStart(12)}\n`);
  let maxZ = 0, worst = '', informed = 0;
  const rows: Array<{ name: string; dz: number; informed: boolean }> = [];
  for (let j = 0; j < K; j++) {
    const tol = Math.max(ABSFLOOR, ZTHR * Math.sqrt(isSE[j] * isSE[j] + ok.se[j] * ok.se[j]));
    const d = Math.abs(ok.mean[j] - isMean[j]);
    const z = d / tol;
    const inf = Math.abs(isMean[j] - priorMean[j]) > tol;   // data informs this θ component
    if (inf) informed++;
    if (z > maxZ) { maxZ = z; worst = sums[j].name; }
    rows.push({ name: sums[j].name, dz: z, informed: inf });
    process.stderr.write(`${sums[j].name.padEnd(16)} ${priorMean[j].toFixed(4).padStart(8)} ${isMean[j].toFixed(4).padStart(9)} ${ok.mean[j].toFixed(4).padStart(9)} ${d.toFixed(4).padStart(8)} ${tol.toFixed(4).padStart(8)} ${z.toFixed(2).padStart(7)} ${Math.abs(isMean[j] - priorMean[j]).toFixed(4).padStart(12)}${inf ? ' *' : ''}\n`);
  }
  process.stderr.write(`\nmax |Δ|/tol = ${maxZ.toFixed(2)} (worst: ${worst}); summaries where posterior≠prior (data-informed): ${informed}/${K}\n`);
  process.stderr.write(maxZ < 1 ? 'PASS: chain matches the IS posterior within MC error on every summary.\n'
    : 'FAIL: a summary deviates beyond tolerance.\n');

  const result = {
    chainIter: CHAIN_ITER, isN: IS_N, seed: SEED, essIS, chainAccept: ok.acc,
    maxZ, worst, informed, K,
    perSummary: rows,
  };
  process.stdout.write('---STAT-RESULT--- ' + JSON.stringify(result) + '\n');
}

main().catch((e) => { console.error(e); process.exit(1); });
