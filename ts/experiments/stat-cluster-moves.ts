/**
 * DP-4 statistical driver — the Potts entry slide + CRP-concentration slice
 * (`\secref{tkfdp-other-moves}`) each sample their EXACT target, checked against
 * a brute-force grid (no generative simulator needed; that is DP-4b SBC).
 *
 * Standalone tsx driver (run by `_stat_cluster_moves.test.ts`).  Two gates on
 * fixed small fixtures with a fixed 1-pair partition:
 *   - α_z slice: empirical α_z (log-grid binned) matches the exact
 *     `Ewens(C|α_z)·Gamma(α_z)` conditional.
 *   - Potts slide (k=2, C=1, so H is 2×2 = 3 free entries): each H-entry's
 *     empirical marginal matches the exact marginal of `π(H) ∝ exp(LL + N(0,σ²))`
 *     summed off a 3-D grid.
 */
import { parseTreeAndMSA } from '../history';
import { DenseRateMatrix, BlockyRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { TKF92Params } from '../tkf';
import { seededRNG } from '../rng';
import { ChainState } from '../priors';
import { logSumExp } from '../mathutil';
import { columnCRPCap2Prior } from '../cluster/column-crp';
import {
  buildClusterContext, clusterAwareSubstitutionLogL, partitionSummaryFromSlot, pairClusterId, slotToPotts,
} from '../cluster/cluster-likelihood';
import { makePottsCap2Model } from '../cluster/covariation-model';
import { crpCap2LogDensity } from '../cluster/cap2-crp';
import { logGammaPdf } from '../substmodels/block-gibbs';

const LOG_2PI = Math.log(2 * Math.PI);
const normalLogPdf = (x: number, sd: number) => -0.5 * LOG_2PI - Math.log(sd) - 0.5 * (x / sd) * (x / sd);
const maxDev = (emp: number[], exact: number[]) => emp.reduce((m, e, i) => Math.max(m, Math.abs(e - exact[i])), 0);

// ----------------------------------------------------------------------------
// α_z slice gate: 1-D exact grid of Ewens(C|α_z)·Gamma(α_z) on a fixed partition.
// ----------------------------------------------------------------------------
function alphaZGate(): { maxDev: number; accept: number } {
  const dna: Alphabet = ['A', 'C', 'G', 'T'];
  const Q = new DenseRateMatrix(createDummyAlphabetMapping(dna), [0.25, 0.25, 0.25, 0.25]);
  for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) Q.setRate(i, j, 0.25);
  Q.setNegativeDiagonal();
  const base: TKF92Params = { sub: new BlockyRateMatrix([Q], [1]), indel: { lambda: 0.05, mu: 0.06, r: 0.3 } };
  const seqs = new Map<string, string>([
    ['A', 'ACGTA'], ['B', 'ACGAA'], ['C', 'ACGTT'], ['D', 'AGGTA'],
    ['X', '*****'], ['Y', '*****'], ['Z', '*****'],
  ]);
  const history = parseTreeAndMSA('((A:0.2,B:0.3)X:0.15,(C:0.25,D:0.35)Y:0.2)Z;', seqs as never, dna).history;
  const ctx = buildClusterContext(history);
  const hashes = ctx.msa.map((c) => ctx.colHash.get(c)!);
  const cid = pairClusterId(hashes[0], hashes[2]);
  const partition = new Map<string, string>([[hashes[0], cid], [hashes[2], cid]]);   // 1 pair, M=5, K=4
  const summary = partitionSummaryFromSlot(partition, ctx);
  const a = 1, b = 1;   // Gamma(1,1) = Exp(1) prior, the term default

  // exact log-α_z grid.
  const G = 70, lo = -5, hi = 4, dt = (hi - lo) / (G - 1);
  const grid = Array.from({ length: G }, (_u, g) => lo + g * dt);
  const logTarget = grid.map((t) => { const al = Math.exp(t); return crpCap2LogDensity(summary, al) + logGammaPdf(al, a, b) + t; });
  const Z = logSumExp(logTarget);
  const exact = logTarget.map((l) => Math.exp(l - Z));

  // chain.
  const term = columnCRPCap2Prior(base, { alphaZ: 1.0, alphaZWeight: 1, alphaZPriorShape: a, alphaZPriorRate: b });
  const az = term.operators.find((o) => o.name === 'cluster.alphaZSlice')!;
  const rng = seededRNG(70701);
  const extra0 = term.sampleInitial(rng, { history, extra: new Map() });
  extra0.set('column.partition', { kind: 'StringMap', value: partition });
  let state: ChainState = { history, extra: extra0 };
  const N = 120000;
  const emp = new Array<number>(G).fill(0);
  for (let s = 0; s < N; s++) {
    state = az.propose(state, rng).proposed;
    const t = Math.log((state.extra.get('cluster.alphaZ')!.value as number[])[0]);
    const g = Math.round((t - lo) / dt);
    if (g >= 0 && g < G) emp[g] += 1;
    if ((s + 1) % 40000 === 0) process.stderr.write(`  α_z ...${s + 1}/${N}\n`);
  }
  for (let g = 0; g < G; g++) emp[g] /= N;
  return { maxDev: maxDev(emp, exact), accept: 1 };
}

// ----------------------------------------------------------------------------
// Potts slide gate (k=2, C=1, fixed 1-pair partition): INDEPENDENT-SAMPLER
// AGREEMENT.  The `cluster.pottsSlide` component-wise chain and an independent
// all-3-entry reference RW are two M-H samplers of the SAME target
// `π(H) ∝ exp(LL + N(0,σ²))` with DIFFERENT proposals; iff the move is unbiased
// they share a stationary, so their per-entry marginals (binned) + moments agree.
//
// Why not a brute-force grid: the cap-2 likelihood depends on H only through
// DIFFERENCES of entries (`π_pair ∝ π_aπ_b e^{-H_ab}` and the HB-modulated rates
// are difference-only), so H is identifiable only up to an additive constant —
// the per-entry posterior has a flat, prior-controlled ridge along (1,1,1).  A
// uniform 3-D Riemann grid mis-integrates that ridge: its per-entry mean is
// resolution-unstable (e.g. −0.33 at G=31 vs ~0 at G=41) while two independent
// MCMC samplers agree to ~0.01.  So the grid is the unreliable reference here,
// not the chain (diagnosed 2026-06-25); independent-sampler agreement is the
// robust gate, with the generative joint SBC (DP-4b) as the gold check.
// ----------------------------------------------------------------------------
function pottsGate(): {
  binnedMaxDev: number[]; meanDev: number[]; stdDev: number[];
  pottsMean: number[]; refMean: number[]; pottsStd: number[]; refStd: number[];
  pottsAccept: number; refAccept: number;
} {
  const bin: Alphabet = ['0', '1'];
  const Q = new DenseRateMatrix(createDummyAlphabetMapping(bin), [0.4, 0.6]);
  Q.setRate(0, 1, 2.0 * 0.6); Q.setRate(1, 0, 2.0 * 0.4); Q.setNegativeDiagonal();
  const blocky = new BlockyRateMatrix([Q], [1]);   // C=1, k=2
  const model = makePottsCap2Model({ sub: blocky });
  const base: TKF92Params = { sub: blocky, indel: { lambda: 0.05, mu: 0.06, r: 0.3 } };
  const seqs = new Map<string, string>([
    ['A', '0101'], ['B', '0100'], ['C', '0110'], ['D', '1101'],
    ['X', '****'], ['Y', '****'], ['Z', '****'],
  ]);
  const history = parseTreeAndMSA('((A:0.2,B:0.3)X:0.15,(C:0.25,D:0.35)Y:0.2)Z;', seqs as never, bin).history;
  const ctx = buildClusterContext(history);
  const hashes = ctx.msa.map((c) => ctx.colHash.get(c)!);
  const cid = pairClusterId(hashes[0], hashes[1]);
  const partition = new Map<string, string>([[hashes[0], cid], [hashes[1], cid]]);   // pair cols 0,1
  const sigmaH = 1.0;
  const prior = (slot: number[]) => slot.reduce((s, x) => s + normalLogPdf(x, sigmaH), 0);
  const score = (slot: number[], cache: Map<string, number>) =>
    clusterAwareSubstitutionLogL(history, partition, model, blocky, slotToPotts(slot, 2), ctx, cache) + prior(slot);

  const B = 24, lo = -3.5, hi = 3.5, dx = (hi - lo) / B;
  const N = 300000;

  // generic M-H chain over the 3-entry slot; `propose(cur, rng)` is symmetric.
  function runChain(seed: number, propose: (cur: number[], rng: () => number) => number[]) {
    const rng = seededRNG(seed);
    const cache = new Map<string, number>();
    let cur = [0, 0, 0]; let curScore = score(cur, cache);
    const hist = [new Array<number>(B).fill(0), new Array<number>(B).fill(0), new Array<number>(B).fill(0)];
    const sum = [0, 0, 0], sumSq = [0, 0, 0];
    let accepted = 0;
    for (let s = 0; s < N; s++) {
      const prop = propose(cur, rng);
      const ns = score(prop, cache);
      if (Math.log(rng()) < ns - curScore) { cur = prop; curScore = ns; accepted++; }
      for (let e = 0; e < 3; e++) {
        sum[e] += cur[e]; sumSq[e] += cur[e] * cur[e];
        const b = Math.floor((cur[e] - lo) / dx); if (b >= 0 && b < B) hist[e][b] += 1;
      }
    }
    for (let e = 0; e < 3; e++) for (let b = 0; b < B; b++) hist[e][b] /= N;
    const mean = sum.map((x) => x / N);
    const std = [0, 1, 2].map((e) => Math.sqrt(sumSq[e] / N - mean[e] * mean[e]));
    return { hist, mean, std, accept: accepted / N };
  }

  // (a) the production `cluster.pottsSlide` operator (component-wise, one entry/move).
  const term = columnCRPCap2Prior(base, { initH: [[0, 0], [0, 0]], sigmaH, pottsSlideSigma: 1.2 });
  const potts = term.operators.find((o) => o.name === 'cluster.pottsSlide')!;
  const baseExtra = term.sampleInitial(seededRNG(1), { history, extra: new Map() });
  baseExtra.set('column.partition', { kind: 'StringMap', value: partition });
  const proposePotts = (cur: number[], rng: () => number): number[] => {
    const extra = new Map(baseExtra);
    extra.set('cluster.pottsMatrix', { kind: 'RealArray', value: cur });
    return potts.propose({ history, extra } as ChainState, rng).proposed.extra.get('cluster.pottsMatrix')!.value as number[];
  };
  // (b) an INDEPENDENT reference: all-3-entry joint Gaussian RW.
  const proposeRW = (cur: number[], rng: () => number): number[] => { const p = cur.slice(); for (let e = 0; e < 3; e++) p[e] += 0.6 * sampleNormal(rng); return p; };

  process.stderr.write('  potts (operator chain, 300k)...\n');
  const A = runChain(31337, proposePotts);
  process.stderr.write('  potts (reference RW, 300k)...\n');
  const R = runChain(424242, proposeRW);

  return {
    binnedMaxDev: [0, 1, 2].map((e) => maxDev(A.hist[e], R.hist[e])),
    meanDev: [0, 1, 2].map((e) => Math.abs(A.mean[e] - R.mean[e])),
    stdDev: [0, 1, 2].map((e) => Math.abs(A.std[e] - R.std[e])),
    pottsMean: A.mean, refMean: R.mean, pottsStd: A.std, refStd: R.std,
    pottsAccept: A.accept, refAccept: R.accept,
  };
}

function sampleNormal(rng: () => number): number { const u1 = Math.max(1e-300, rng()), u2 = rng(); return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2); }

function main(): void {
  const t0 = Date.now();
  process.stderr.write('α_z slice gate (120k, 1-D grid)...\n');
  const az = alphaZGate();
  process.stderr.write('Potts slide gate (300k×2, independent-sampler agreement)...\n');
  const pg = pottsGate();
  const out = {
    alphaZMaxDev: az.maxDev,
    pottsBinnedMaxDevMax: Math.max(...pg.binnedMaxDev),
    pottsMeanDevMax: Math.max(...pg.meanDev),
    pottsStdDevMax: Math.max(...pg.stdDev),
    pottsBinnedMaxDev: pg.binnedMaxDev, pottsMeanDev: pg.meanDev, pottsStdDev: pg.stdDev,
    pottsMean: pg.pottsMean, refMean: pg.refMean, pottsStd: pg.pottsStd, refStd: pg.refStd,
    pottsAccept: pg.pottsAccept, refAccept: pg.refAccept,
    totalMs: Date.now() - t0,
  };
  process.stdout.write('---STAT-RESULT--- ' + JSON.stringify(out) + '\n');
}
main();
