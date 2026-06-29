/**
 * Driver for the #240d MixDom parameter SBC (simulation-based calibration; jest wrapper
 * `_stat_mixdom_train_sbc.test.ts`).  The gold-standard end-to-end check that the
 * {@link import('../substmodels/mixdom-train').mixdomTrainTarget} operators + their priors + the
 * generative model agree: draw θ~prior, simulate data~mixdom(θ), infer θ|data, and verify the rank of
 * the true θ among the posterior draws is UNIFORM (Talts et al. 2018).
 *
 * Generative model = the recon-matching simulator ({@link simulateMixDom}, vanishing-top-level limit +
 * reject-empty-domains; see that file).  To keep the simulator/inference EXACT match clean we condition
 * on each replicate's OWN simulated (H, ψ): the data is (H, ψ, leaf residues) and we infer θ | (H,ψ) ∝
 * exp(ℓ(H,ψ;θ))·prior(θ) by the param-only chain (the operators with the runner's accept rule, ψ and H
 * fixed — exactly the DB gate's chain).  Since (H,ψ) is itself a draw from mixdom(θ) (we recover the
 * GENERATIVE ψ by walking the chain-order MSA), this is a valid parameter SBC.
 *
 * REGIME: the per-domain prior on κ_d=λ_d/μ_d is clipped to [kLo,kHi] (high) so domains are long and
 * P_empty≈0 — making the reject-empty conditioning's residual ∏(1−P_empty) negligible (else the
 * raw-G forward and the conditioned generative model differ; see mixdom-simulator.ts).  This mirrors the
 * indelRatesPrior SBC's kappaRange clip for the κ→1 length tail.
 *
 * Knobs: STAT_SBC_R (replicates), STAT_SBC_CHAIN (per-rep iters), STAT_SBC_BURN_FRAC, STAT_SBC_THIN,
 * STAT_SEED, STAT_SBC_KLO/KHI.
 *
 * STATUS (#240d, R=160/chain=1500 calibration, seed 20260628, 72 min wall): 6 of 8 summaries calibrate
 * (flat rank histograms, χ²(7) ≤ 22.6 < 24.3 crit): κ_main, ν₀, the per-domain κ_d, and the per-domain
 * exchangeabilities — validating the indel slides, ν Dirichlet, κ_main Beta, and the conjugate Gamma
 * exch move end-to-end (simulator+prior+chain consistent).  The two per-domain π_A summaries showed a
 * CENTRAL-PEAK rank histogram (e.g. [26,13,6,42,33,10,7,23], χ²≈61) — the classic UNDER-MIXING artifact
 * of the high-concentration uniformization-Dirichlet frequency move in a short chain (the chain starts
 * at the truth and the freq move barely moves π in 1500 iters), NOT a sampler bug: the DB gate
 * (`_stat_mixdom_train_db`) proved the SAME freq operator targets the correct conditional π(θ|H,ψ) on a
 * long fixed-data chain.  This driver now (a) adapts every operator's step size during a burn-in window
 * and (b) starts the freq move at a lower concentration (bigger steps) to fix the π mixing; a fully
 * π-calibrated _stat gate additionally needs longer chains AND a faster E-step (the 72-min runtime is
 * E-step-bound) — flagged as remaining work, not yet a committed jest gate.
 */
import { watchParent } from './parent-watchdog';
import { Real } from '../mathutil';
import { parseTreeAndMSA, History } from '../history';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { GetTreeNodes, parseBranch, Anc, Desc, BranchLengthMap } from '../tree';
import { ChainState, StateSlot, Operator } from '../priors';
import { mersenneTwisterRNG } from '../rng';
import { BranchPaths, isBranchPathsConsistentWithSeqLen } from '../mcmc';
import { TKF92Params } from '../tkf';
import { orderingFromExtra, INDEL_ORDERING_SLOT } from '../indel-ordering';
import {
  MixDomParams, MixDomDomain, mixDomParamsFromSlots, mixdomForwardLogZForOrdering,
  MIXDOM_SLOT_FREQ, MIXDOM_SLOT_EXCH, MIXDOM_SLOT_INDEL, MIXDOM_SLOT_KAPPA, MIXDOM_SLOT_NU,
} from '../substmodels/mixdom';
import { mixdomTrainTarget } from '../substmodels/mixdom-train';
import { simulateMixDom, MixDomSimData } from '../substmodels/mixdom-simulator';

watchParent();

const DNA: Alphabet = ['A', 'C', 'G', 'T'];
const GAP = -1;
const S = 0, M = 1, I = 2, D = 3, E = 4;   // SMIDE

function domainQ(Sx: number[][], pi: number[]): DenseRateMatrix {
  const A = pi.length;
  const Q = new DenseRateMatrix(createDummyAlphabetMapping(DNA), pi);
  for (let a = 0; a < A; a++) for (let b = 0; b < A; b++) if (a !== b) Q.setRate(a, b, Sx[a][b] * pi[b]);
  Q.setNegativeDiagonal();
  return Q;
}
function symExch(u: number[]): number[][] {
  return [[0, u[0], u[1], u[2]], [u[0], 0, u[3], u[4]], [u[1], u[3], 0, u[5]], [u[2], u[4], u[5], 0]];
}
function sampleExp(rate: number, rng: () => number): number { return -Math.log(Math.max(1e-300, rng())) / rate; }
function sampleDir1(n: number, rng: () => number): number[] { const g = Array.from({ length: n }, () => sampleExp(1, rng)); const s = g.reduce((a, b) => a + b, 0); return g.map((x) => x / s); }
function sampleBeta22(rng: () => number): number { const x = sampleExp(1, rng) + sampleExp(1, rng), y = sampleExp(1, rng) + sampleExp(1, rng); return x / (x + y); }

const NDOM = 2, A = 4, NEXCH = 6;
// Per-domain fragment extension r_d is a FIXED model constant (not sampled; d3f1 F=1).
const EXT = [0.4, 0.5];

/** Draw a θ from the (κ-clipped) prior and assemble it into MixDomParams. */
function drawParams(rng: () => number, kLo: number, kHi: number): { params: MixDomParams; slots: Map<string, StateSlot> } {
  const domains: MixDomDomain[] = [];
  const freq: number[] = [], exch: number[] = [], indel: number[] = [];
  for (let d = 0; d < NDOM; d++) {
    const pi = sampleDir1(A, rng);
    const Sx: number[] = []; for (let e = 0; e < NEXCH; e++) Sx.push(sampleExp(1, rng));   // Gamma(1,1)
    const lam = sampleExp(1, rng);
    const kappa = kLo + (kHi - kLo) * rng();                                                // κ_d clipped high
    const mu = lam / kappa;
    domains.push({ insRate: lam, delRate: mu, rateMatrix: domainQ(symExch(Sx), pi), extMatrix: [[EXT[d]]], fragDist: [1] });
    freq.push(...pi); exch.push(...Sx); indel.push(lam, mu);
  }
  const kappaMain = sampleBeta22(rng);
  const nu = sampleDir1(NDOM, rng);
  const params: MixDomParams = { kappaMain, domDist: nu, domains };
  const slots = new Map<string, StateSlot>([
    [MIXDOM_SLOT_FREQ, { kind: 'RealArray', value: freq }],
    [MIXDOM_SLOT_EXCH, { kind: 'RealArray', value: exch }],
    [MIXDOM_SLOT_INDEL, { kind: 'RealArray', value: indel }],
    [MIXDOM_SLOT_KAPPA, { kind: 'RealArray', value: [kappaMain] }],
    [MIXDOM_SLOT_NU, { kind: 'RealArray', value: nu }],
  ]);
  return { params, slots };
}

interface Summary { name: string; f: (e: Map<string, StateSlot>) => number; }
function summaries(): Summary[] {
  const get = (e: Map<string, StateSlot>, k: string) => e.get(k)!.value as number[];
  const out: Summary[] = [
    { name: 'kappa_main', f: (e) => get(e, MIXDOM_SLOT_KAPPA)[0] },
    { name: 'nu_0', f: (e) => get(e, MIXDOM_SLOT_NU)[0] },
  ];
  for (let d = 0; d < NDOM; d++) {
    out.push({ name: `kappa_dom${d}`, f: (e) => { const i = get(e, MIXDOM_SLOT_INDEL); return i[d * 2] / i[d * 2 + 1]; } });
    out.push({ name: `pi_dom${d}_A`, f: (e) => get(e, MIXDOM_SLOT_FREQ)[d * A + 0] });
    out.push({ name: `exchb_dom${d}_AC`, f: (e) => { const s = get(e, MIXDOM_SLOT_EXCH)[d * NEXCH + 0]; return s / (1 + s); } });
  }
  return out;
}

/** Build a History from a sim dataset (leaf residues + internal presence, chain order). */
function historyFromSim(newick: string, sim: MixDomSimData): History {
  const rows = new Map<string, string>();
  for (const [nm, seq] of sim.leafSeqs) rows.set(nm, seq.map((r) => (r === GAP ? '-' : DNA[r])).join(''));
  for (const [nm, pres] of sim.presence) rows.set(nm, pres.map((x) => (x === 1 ? '*' : '-')).join(''));
  return parseTreeAndMSA(newick, rows as never, DNA).history;
}
/** Recover the generative ψ by walking the chain-order MSA per branch (M/I/D; both-absent skipped). */
function orderingFromSim(history: History, sim: MixDomSimData): BranchPaths {
  const root = Math.max(...GetTreeNodes(history.tree));
  const name = (n: number) => history.nodeName.nodeToName.get(n)!;
  const present = (nm: string, j: number) => (sim.leafSeqs.has(nm) ? sim.leafSeqs.get(nm)![j] !== GAP : sim.presence.get(nm)![j] === 1);
  const bp = new BranchPaths();
  for (const key of history.tree) {
    const br = parseBranch(key);
    const u = Anc(br, root, history.tree), w = Desc(br, root, history.tree);
    const un = name(u), wn = name(w);
    const pathArr: number[] = [S];
    for (let j = 0; j < sim.L; j++) {
      const pu = present(un, j), pw = present(wn, j);
      if (pu && pw) pathArr.push(M); else if (pu && !pw) pathArr.push(D); else if (!pu && pw) pathArr.push(I);
    }
    pathArr.push(E);
    bp.set(u, w, pathArr);
  }
  return bp;
}

async function main() {
  const R = parseInt(process.env.STAT_SBC_R ?? '160', 10);
  const CHAIN = parseInt(process.env.STAT_SBC_CHAIN ?? '1500', 10);
  const BURN = Math.floor(CHAIN * parseFloat(process.env.STAT_SBC_BURN_FRAC ?? '0.25'));
  const THIN = parseInt(process.env.STAT_SBC_THIN ?? '3', 10);
  const SEED = parseInt(process.env.STAT_SEED ?? '20260628', 10);
  const kLo = parseFloat(process.env.STAT_SBC_KLO ?? '0.6'), kHi = parseFloat(process.env.STAT_SBC_KHI ?? '0.85');

  // 3-leaf DNA tree, short branches: keeps the per-domain column count (hence the O(L²) E-step + the
  // forward) small for SBC throughput, while κ_d∈[0.6,0.85] keeps domains long enough that P_empty is
  // small (the reject-empty residual ∏(1−P_empty) ≈ 1).
  const newick = '((A:0.3,B:0.35)X:0.2,C:0.4)R;';
  const scaffold = parseTreeAndMSA(newick, dummyRows(newick), DNA).history;   // tree/branchLength/nodeName
  const tree = scaffold.tree, branchLength = scaffold.branchLength, nodeName = scaffold.nodeName;
  const root = Math.max(...GetTreeNodes(tree));
  const sums = summaries();
  const K = sums.length;
  const NBINS = 8;
  const bins = Array.from({ length: K }, () => new Array<number>(NBINS).fill(0));
  let used = 0;

  process.stderr.write(`MixDom param SBC: R=${R}, chain=${CHAIN}, κ_d∈[${kLo},${kHi}]\n`);
  for (let rep = 0; rep < R; rep++) {
    const repRng = mersenneTwisterRNG(SEED * 7919 + rep * 104729 + 1);
    const { params: truth } = drawParams(repRng, kLo, kHi);
    // Simulate (H, ψ, residues) ~ mixdom(truth).
    let sim: MixDomSimData;
    try {
      sim = simulateMixDom(repRng, tree, branchLength, root, nodeName, truth, { maxColsPerDomain: 120 });
    } catch { continue; }
    if (sim.L < 1) continue;
    const history = historyFromSim(newick, sim);
    const psi = orderingFromSim(history, sim);
    if (!isBranchPathsConsistentWithSeqLen(psi, history.tree, history.seqLen)) continue;

    const baseParams: TKF92Params = { sub: truth.domains[0].rateMatrix, indel: { lambda: truth.domains[0].insRate, mu: truth.domains[0].delRate, r: 0.5 } } as never;
    // Lower the freq-block concentration (bigger π steps) so the uniformization-Dirichlet move mixes
    // in a short chain; step sizes additionally self-tune during the burn-in window (op.adapt below).
    const term = mixdomTrainTarget(truth, baseParams, { freqConc: 8 });
    // Seed at truth (sampleInitial seeds the mixdom.* slots from `truth`) + the recovered generative ψ.
    const seed = term.sampleInitial!(repRng, { history, extra: new Map<string, StateSlot>() });
    seed.set(INDEL_ORDERING_SLOT, { kind: 'BranchPaths', value: psi } as StateSlot);
    const ll = (e: Map<string, StateSlot>): Real => mixdomForwardLogZForOrdering(history, mixDomParamsFromSlots(truth, e), psi);
    if (!Number.isFinite(ll(seed))) continue;

    // Param-only chain (runner's exact accept rule; H,ψ fixed).
    const paramOps: Operator[] = term.operators!.filter((o) => o.name !== 'resampleOrdering');
    const prior = (e: Map<string, StateSlot>): Real => term.logProb!({ history, extra: e });
    let state: ChainState = { history, extra: new Map(seed) };
    let curLL = ll(state.extra), curPrior = prior(state.extra);
    const post: number[][] = sums.map(() => []);
    // Per-op step-size adaptation during burn-in (mirrors the runner's F5.5 adapt cadence) so the
    // high-concentration freq move self-tunes; frozen after burn-in to preserve the target.
    const opWin = paramOps.map(() => ({ acc: 0, prop: 0 }));
    const ADAPT_EVERY = 100;
    for (let it = 0; it < CHAIN; it++) {
      const oi = it % paramOps.length;
      const op = paramOps[oi];
      const { proposed, logHR } = op.propose(state, repRng);
      const nLL = ll(proposed.extra), nPrior = prior(proposed.extra);
      const acc = Math.log(repRng()) < logHR + (nLL - curLL) + (nPrior - curPrior);
      if (acc) { state = proposed; curLL = nLL; curPrior = nPrior; }
      opWin[oi].prop++; if (acc) opWin[oi].acc++;
      if (it < BURN && (it + 1) % ADAPT_EVERY === 0) {
        for (let k = 0; k < paramOps.length; k++) {
          if (opWin[k].prop > 0) paramOps[k].adapt?.({ acceptanceRate: opWin[k].acc / opWin[k].prop, iter: it, isBurnIn: true });
          opWin[k].acc = 0; opWin[k].prop = 0;
        }
      }
      if (it >= BURN && (it - BURN) % THIN === 0) for (let j = 0; j < K; j++) post[j].push(sums[j].f(state.extra));
    }
    // Rank of truth among posterior draws (random tie-break via a tiny jitter from repRng).
    for (let j = 0; j < K; j++) {
      const t = sums[j].f(seed);   // truth value (seed slots == truth)
      let rank = 0; for (const v of post[j]) if (v < t || (v === t && repRng() < 0.5)) rank++;
      const N = post[j].length;
      const bin = Math.min(NBINS - 1, Math.floor((rank / (N + 1)) * NBINS));
      bins[j][bin]++;
    }
    used++;
  }

  // χ² rank-uniformity per summary.
  const expected = used / NBINS;
  let maxChi = 0, worst = '';
  const rows: Array<{ name: string; chi2: number }> = [];
  process.stderr.write(`\nused ${used}/${R} replicates; ${NBINS} rank bins, expected ${expected.toFixed(1)}/bin\n`);
  process.stderr.write(`${'summary'.padEnd(16)} ${'χ²(7)'.padStart(8)}  bins\n`);
  for (let j = 0; j < K; j++) {
    let chi = 0; for (let b = 0; b < NBINS; b++) chi += (bins[j][b] - expected) ** 2 / expected;
    if (chi > maxChi) { maxChi = chi; worst = sums[j].name; }
    rows.push({ name: sums[j].name, chi2: chi });
    process.stderr.write(`${sums[j].name.padEnd(16)} ${chi.toFixed(2).padStart(8)}  [${bins[j].join(',')}]\n`);
  }
  // χ²(7) critical values: 99% = 18.48, 99.9% = 24.32.
  process.stderr.write(`\nmax χ²(7) = ${maxChi.toFixed(2)} (worst: ${worst});  99.9% crit = 24.32\n`);
  process.stderr.write(maxChi < 24.32 ? 'PASS: rank histograms consistent with uniform.\n' : 'FAIL: a summary rank is non-uniform.\n');

  const result = { R, used, chainIter: CHAIN, seed: SEED, kLo, kHi, nbins: NBINS, maxChi, worst, perSummary: rows };
  process.stdout.write('---STAT-RESULT--- ' + JSON.stringify(result) + '\n');
}

/** One-residue rows for every named node so parseTreeAndMSA builds the tree scaffold. */
function dummyRows(newick: string): never {
  // one-residue rows for every named node so parseTreeAndMSA builds the tree (presence irrelevant here).
  const names = newick.match(/[A-Za-z]\w*/g) ?? [];
  const m = new Map<string, string>();
  for (const nm of names) m.set(nm, /^[A-D]$/.test(nm) ? 'A' : '*');
  return m as never;
}

main().catch((e) => { console.error(e); process.exit(1); });
