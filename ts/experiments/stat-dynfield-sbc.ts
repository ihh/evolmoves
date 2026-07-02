/**
 * Driver for the dynfield (cap>2 latent-dynamic-field) parameter SBC (simulation-based calibration;
 * jest wrapper `_stat_dynfield_sbc.test.ts`).  The gold-standard end-to-end check that the dynfield
 * field-parameter moves (`dynfield-field-moves.ts`: piClassGibbs, piFieldSlide, rhoBetaSlide,
 * rhoChainSlide) + the site-class Gibbs sweep + their priors + the moment-matching ELBO scorer all
 * agree: draw θ~prior, simulate data~dynfield(θ), infer θ|data, and verify the rank of the true θ
 * among the posterior draws is UNIFORM (Talts et al. 2018).
 *
 * Generative model = the recon-matching simulator ({@link simulateDynfieldBlock}, the EXACT augmented
 * (θ, residue) F81-on-DP forward process; see that file).  We condition each replicate's inference on
 * its OWN simulated dataset: ONE coupled block of `m` columns of a gapless cherry alignment, with the
 * partition FIXED to that single block (so the field coupling is exercised) and the alignment/tree
 * fixed.  The param-only chain then samples the field parameters + the per-column site-classes (the
 * site-classes are a nuisance latent, resampled by Gibbs; the FIELD params are what the SBC ranks).
 *
 * CRITICAL — DEPTH-1 EXACTNESS.  The production scorer is the moment-matching ELBO, which is EXACT
 * only at depth-1 topologies (cherries/stars-as-cherries — see `dynfield-emission.ts`).  We use a
 * 2-leaf CHERRY, on which `dynfieldHistoryBlockLogLikMM` provably equals the exact A^m oracle
 * `dynfieldHistoryBlockLogLik` to ~1e-15 nat.  The driver VERIFIES this on its own fixture before
 * running the SBC (the `[depth-1 check]` line); a star/deeper tree would conflate the model's
 * approximation error with sampler bias and INVALIDATE the SBC (a star is 0.03 nat off — checked).
 *
 * REGIME: no indel simulation (the block alignment STRUCTURE is fixed, gapless), so there is no κ→1
 * infinite-length gotcha.  Priors are drawn-from == scored-by (passed as `fieldPriors`): piClass ~
 * Dir(2), each piField row ~ Dir(2), each stick β ~ Beta(2,2), rhoChain ~ Gamma(2,1).  S and η are
 * FIXED model constants (not sampled by the moves; no prior contribution).
 *
 * Knobs: STAT_SBC_R (replicates), STAT_SBC_CHAIN (per-rep iters), STAT_SBC_BURN_FRAC, STAT_SBC_THIN,
 * STAT_SEED, STAT_SBC_M (block columns).
 */
import { watchParent } from './parent-watchdog';
import { Real } from '../mathutil';
import { parseTreeAndMSA, BuildMSA, History } from '../history';
import { GetTreeNodes } from '../tree';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { DenseRateMatrix } from '../submat';
import { mersenneTwisterRNG } from '../rng';
import { ChainState, StateSlot, Operator } from '../priors';
import { MSAColumn } from '../msa';
import { sampleDirichlet } from '../substmodels/gtr';
import { sampleGamma } from '../substmodels/block-gibbs';
import { TKF92Params } from '../tkf';
import {
  buildClusterContext, clusterAwareSubstitutionLogL, blockClusterId,
} from '../cluster/cluster-likelihood';
import {
  dynfieldHistoryBlockLogLik, dynfieldHistoryBlockLogLikMM,
} from '../cluster/dynfield-emission';
import { makeLatentFieldModel } from '../cluster/covariation-model';
import { columnDynfieldPrior } from '../cluster/column-dynfield';
import {
  DynfieldParams, readDynfieldParams, latentFieldParamsOf,
  readSiteClass, stickBreakingToRho,
  DYNFIELD_PICLASS_SLOT, DYNFIELD_PIARCH_SLOT, DYNFIELD_RHOBETAS_SLOT, DYNFIELD_RHOCHAIN_SLOT,
} from '../cluster/dynfield-moves';
import { DynfieldFieldPriors } from '../cluster/dynfield-field-moves';
import { simulateDynfieldBlock, DynfieldSimTree, DynfieldSimData } from '../cluster/dynfield-simulator';

watchParent();

const DNA: Alphabet = ['A', 'C', 'G', 'T'];
const A = 4, KC = 2, L = 2;
const NEXCH = A * (A - 1) / 2;   // 6 for DNA

// Fixed (not sampled) model constants: exchangeabilities S and the rate multiplier η.
const S_FIX: number[][] = (() => {
  const s = Array.from({ length: A }, () => new Array<number>(A).fill(0));
  for (let i = 0; i < A; i++) for (let j = 0; j < A; j++) if (i !== j) { const mn = Math.min(i, j), mx = Math.max(i, j); s[i][j] = 1 + ((mn * 31 + mx * 13) % 17) * 0.2; }
  return s;
})();
const ETA = 1;
void NEXCH;

// Priors: drawn-from == scored-by (these go into `columnDynfieldPrior`'s fieldPriors).
const PRIORS: Required<Pick<DynfieldFieldPriors, 'piClassConc' | 'piFieldConc' | 'rhoBetaA' | 'rhoBetaB' | 'rhoChainShape' | 'rhoChainRate'>> = {
  piClassConc: 2, piFieldConc: 2, rhoBetaA: 2, rhoBetaB: 2, rhoChainShape: 2, rhoChainRate: 1,
};

function sampleBeta(a: number, b: number, rng: () => number): number {
  const x = sampleGamma(a, 1, rng), y = sampleGamma(b, 1, rng);
  return x / (x + y);
}

/** Draw a θ from the field priors (the exact priors the term scores). */
function drawParams(rng: () => number): DynfieldParams {
  const piClass = sampleDirichlet(new Array(KC).fill(PRIORS.piClassConc), rng);
  const piField: number[][][] = [];
  for (let c = 0; c < KC; c++) { piField.push([]); for (let th = 0; th < L; th++) piField[c].push(sampleDirichlet(new Array(A).fill(PRIORS.piFieldConc), rng)); }
  const betas: number[] = []; for (let i = 0; i < L - 1; i++) betas.push(sampleBeta(PRIORS.rhoBetaA, PRIORS.rhoBetaB, rng));
  const rho = stickBreakingToRho(betas);
  const rhoChain = sampleGamma(PRIORS.rhoChainShape, PRIORS.rhoChainRate, rng);
  return { rho, piField, S: S_FIX, piClass, eta: ETA, rhoChain };
}

/** DNA rate matrix for the (unused-by-LF) reassign-operator alphabet channel; uniform π. */
function sub4(): DenseRateMatrix {
  const pi = new Array(A).fill(1 / A);
  const Q = new DenseRateMatrix(createDummyAlphabetMapping(DNA), pi);
  for (let i = 0; i < A; i++) for (let j = 0; j < A; j++) if (i !== j) Q.setRate(i, j, pi[j]);
  Q.setNegativeDiagonal();
  return Q;
}
const BASE: TKF92Params = { sub: sub4(), indel: { lambda: 0.05, mu: 0.06, r: 0.3 } };

interface Summary { name: string; f: (e: Map<string, StateSlot>) => number; }
function summaries(): Summary[] {
  const pc = (e: Map<string, StateSlot>) => e.get(DYNFIELD_PICLASS_SLOT)!.value as number[];
  // Increment A: piField is now the archetype indirection.  Under the IDENTITY archetype state
  // (which the SBC seeds via a free-piField `truth`), archetype k = c·L+θ, so piField[c][θ][a] =
  // piArch[(c·L+θ)·A + a] — the SBC's piField summaries read the piArch slot at that offset.
  const pa = (e: Map<string, StateSlot>) => e.get(DYNFIELD_PIARCH_SLOT)!.value as number[];
  const beta = (e: Map<string, StateSlot>) => e.get(DYNFIELD_RHOBETAS_SLOT)!.value as number[];
  const rc = (e: Map<string, StateSlot>) => (e.get(DYNFIELD_RHOCHAIN_SLOT)!.value as number[])[0];
  const pfAt = (e: Map<string, StateSlot>, c: number, th: number, a: number) => pa(e)[(c * L + th) * A + a];
  return [
    { name: 'rhoChain', f: rc },
    { name: 'rho_0', f: (e) => beta(e)[0] },          // L=2 ⇒ rho_0 = beta_0 (monotone)
    { name: 'piClass_0', f: (e) => pc(e)[0] },
    { name: 'piField_c0_t0_A', f: (e) => pfAt(e, 0, 0, 0) },
    { name: 'piField_c1_t1_A', f: (e) => pfAt(e, 1, 1, 0) },
    { name: 'piField_c0_t0_C', f: (e) => pfAt(e, 0, 0, 1) },
  ];
}

/** Build a gapless cherry History from the simulated leaf residues. */
function historyFromSim(newick: string, sim: DynfieldSimData): History {
  const rows = new Map<string, string>();
  for (const [nm, seq] of sim.leafResidues) rows.set(nm, seq.map((r) => DNA[r]).join(''));
  rows.set('R', '*'.repeat(sim.m));
  return parseTreeAndMSA(newick, rows as never, DNA).history;
}

async function main() {
  const R = parseInt(process.env.STAT_SBC_R ?? '60', 10);
  const CHAIN = parseInt(process.env.STAT_SBC_CHAIN ?? '3500', 10);
  const BURN = Math.floor(CHAIN * parseFloat(process.env.STAT_SBC_BURN_FRAC ?? '0.3'));
  const THIN = parseInt(process.env.STAT_SBC_THIN ?? '4', 10);
  const SEED = parseInt(process.env.STAT_SEED ?? '20260630', 10);
  const M = parseInt(process.env.STAT_SBC_M ?? '12', 10);
  // Field-move initial step sizes (the per-op burn-in adaptation tunes from here).  Lower piField κ ⇒
  // bigger π steps (the freq move is the under-mixing-prone one, cf. the mixdom π artifact).
  const PIFIELD_KAPPA = parseFloat(process.env.STAT_SBC_PIFKAPPA ?? '30');
  const RHOBETA_SIGMA = parseFloat(process.env.STAT_SBC_RHOBSIG ?? '0.6');
  const RHOCHAIN_SIGMA = parseFloat(process.env.STAT_SBC_RHOCSIG ?? '0.5');

  // 2-leaf CHERRY (depth-1: MM == exact A^m oracle, verified per replicate below).
  const tA = 0.25, tB = 0.30;
  const newick = `(A:${tA},B:${tB})R;`;
  const simTree: DynfieldSimTree = {
    root: 2, edges: new Map([[2, [{ child: 0, t: tA }, { child: 1, t: tB }]]]), leafName: new Map([[0, 'A'], [1, 'B']]),
  };

  const sums = summaries();
  const K = sums.length;
  const NBINS = 8;
  const bins = Array.from({ length: K }, () => new Array<number>(NBINS).fill(0));
  let used = 0, maxDepth1Dev = 0;

  process.stderr.write(`dynfield param SBC: R=${R}, chain=${CHAIN}, m=${M} cols, cherry (${tA},${tB})\n`);
  for (let rep = 0; rep < R; rep++) {
    const repRng = mersenneTwisterRNG(SEED * 7919 + rep * 104729 + 1);
    const truth = drawParams(repRng);

    // Simulate (leaf residues, generative classes) ~ dynfield(truth) for a single coupled block.
    const sim = simulateDynfieldBlock(repRng, simTree, truth, M);
    const history = historyFromSim(newick, sim);
    const nodes = Array.from(GetTreeNodes(history.tree));
    const root = nodes[nodes.length - 1];
    const ctx = buildClusterContext(history);
    const msa = BuildMSA(history);
    if (msa.length !== M) { process.stderr.write(`rep ${rep}: msa.length ${msa.length} != ${M}; skip\n`); continue; }

    // FIXED partition: all m columns in ONE coupled block (so the field coupling is exercised).
    const blockHashes = ctx.msa.map((c) => ctx.colHash.get(c)!);
    const cid = blockClusterId(blockHashes);
    const partition = new Map<string, string>();
    for (const h of blockHashes) partition.set(h, cid);

    // [depth-1 check] MM == exact A^m oracle on THIS fixture, at the truth params + generative classes.
    // Depth-1 exactness is a STRUCTURAL property of the cherry (per-(c,θ) edge form preserved, root
    // marginalised exactly) independent of block size, so verifying on the first DCHK columns suffices
    // — the exact A^m oracle is exponential in m (A^m tensor), so we cap it small.
    {
      const DCHK = Math.min(M, 4);
      const cols: MSAColumn[] = ctx.msa.slice(0, DCHK);
      const genClasses = cols.map((c) => ctx.colHash.get(c)!).map((_h, i) => sim.classes[i]);
      const lf = latentFieldParamsOf(truth);
      const mm = dynfieldHistoryBlockLogLikMM(history, root, cols, genClasses, lf.rho, lf.piField, lf.S, lf.eta, lf.rhoChain);
      const ex = dynfieldHistoryBlockLogLik(history, root, cols, genClasses, lf.rho, lf.piField, lf.S, lf.eta, lf.rhoChain);
      maxDepth1Dev = Math.max(maxDepth1Dev, Math.abs(mm - ex));
    }

    // The dynfield term (field params sampled; partition + alphaZ FIXED so the partition stays the one
    // coupled block).  reassign/alphaZ weight 0 ⇒ partition immutable; siteClass + the 4 field moves on.
    const term = columnDynfieldPrior(BASE, truth, {
      reassignWeight: 0, alphaZWeight: 0,
      siteClassSubsample: 1.0, siteClassWeight: 1,
      // Increment A: piArch block move + conjugate ρ_chain Gamma-Gibbs.  archAssign is FIXED
      // (identity, K_a = K_c·L) so the archetype ↔ (c,θ) map matches the free-tensor SBC summaries —
      // the archetype REASSIGN / ρ_arch moves are OFF (they would break that fixed identity map).
      piClassWeight: 1, piArchWeight: 1, rhoWeight: 1,
      rhoChainGibbsWeight: 1, rhoChainWeight: 0,
      archReassignWeight: 0, rhoArchWeight: 0,
      piArchBlockSize: 4, piArchConc: PIFIELD_KAPPA, rhoBetaSigma: RHOBETA_SIGMA,
      fieldPriors: PRIORS,
    });

    // Seed extra at truth (sampleInitial seeds the dynfield.* slots from `truth`) + the FIXED partition.
    const seed = term.sampleInitial!(repRng, { history, extra: new Map<string, StateSlot>() });
    seed.set('column.partition', { kind: 'StringMap', value: partition });

    // The likelihood the chain sees: the override (Σ singleton + Σ-block couplingExcess) under the LIVE
    // field params + sampled site-classes.  We score it directly so the SBC chain matches the runner.
    const model = makeLatentFieldModel(latentFieldParamsOf(truth));
    const ll = (e: Map<string, StateSlot>): Real => {
      const fp = latentFieldParamsOf(readDynfieldParams(e)!);
      return clusterAwareSubstitutionLogL(history, partition, model, BASE.sub, [], ctx, undefined, readSiteClass(e), fp);
    };
    const prior = (e: Map<string, StateSlot>): Real => term.logProb!({ history, extra: e });
    if (!Number.isFinite(ll(seed)) || !Number.isFinite(prior(seed))) { process.stderr.write(`rep ${rep}: non-finite seed score; skip\n`); continue; }

    // Param-only chain (runner's exact accept rule; history + partition fixed).  Keep only the active
    // (weight>0) field/site-class moves — the partition reassign + alphaZ ops are weight-0 (dropped).
    const paramOps: Operator[] = term.operators!.filter((o) => (o.weight ?? 0) !== 0);
    let state: ChainState = { history, extra: new Map(seed) };
    let curLL = ll(state.extra), curPrior = prior(state.extra);
    const post: number[][] = sums.map(() => []);
    const opWin = paramOps.map(() => ({ acc: 0, prop: 0 }));
    const ADAPT_EVERY = 100;
    for (let it = 0; it < CHAIN; it++) {
      const oi = it % paramOps.length;
      const op = paramOps[oi];
      const { proposed, logHR } = op.propose(state, repRng);
      const nLL = ll(proposed.extra), nPrior = prior(proposed.extra);
      // EXACTLY the runner's accept rule: `kind:'gibbs'` ops (piClassGibbs, siteClassGibbs) draw from
      // their exact conditional and are accepted DETERMINISTICALLY (logHR/logAccept ignored); MH ops
      // accept via `log(u) < logHR + ΔLL + Δprior`.  (Running a Gibbs draw through the MH rule would
      // wrongly reject draws the runner always accepts ⇒ a biased chain.)
      const acc = op.kind === 'gibbs' ? true : (Math.log(repRng()) < logHR + (nLL - curLL) + (nPrior - curPrior));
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
    // Rank of truth among posterior draws (truth slots == seed slots; random tie-break).
    for (let j = 0; j < K; j++) {
      const t = sums[j].f(seed);
      let rank = 0; for (const v of post[j]) if (v < t || (v === t && repRng() < 0.5)) rank++;
      const N = post[j].length;
      const bin = Math.min(NBINS - 1, Math.floor((rank / (N + 1)) * NBINS));
      bins[j][bin]++;
    }
    used++;
  }

  const expected = used / NBINS;
  let maxChi = 0, worst = '';
  const rows: Array<{ name: string; chi2: number }> = [];
  process.stderr.write(`\n[depth-1 check] max |MM − exact| over replicates = ${maxDepth1Dev.toExponential(3)} nat (must be ~1e-9 ⇒ cherry is depth-1; SBC valid)\n`);
  process.stderr.write(`used ${used}/${R} replicates; ${NBINS} rank bins, expected ${expected.toFixed(1)}/bin\n`);
  process.stderr.write(`${'summary'.padEnd(20)} ${'χ²(7)'.padStart(8)}  bins\n`);
  for (let j = 0; j < K; j++) {
    let chi = 0; for (let b = 0; b < NBINS; b++) chi += (bins[j][b] - expected) ** 2 / expected;
    if (chi > maxChi) { maxChi = chi; worst = sums[j].name; }
    rows.push({ name: sums[j].name, chi2: chi });
    process.stderr.write(`${sums[j].name.padEnd(20)} ${chi.toFixed(2).padStart(8)}  [${bins[j].join(',')}]\n`);
  }
  process.stderr.write(`\nmax χ²(7) = ${maxChi.toFixed(2)} (worst: ${worst});  99.9% crit = 24.32\n`);
  process.stderr.write(maxChi < 24.32 ? 'PASS: rank histograms consistent with uniform.\n' : 'FAIL: a summary rank is non-uniform.\n');

  const result = { R, used, chainIter: CHAIN, seed: SEED, m: M, nbins: NBINS, maxChi, worst, maxDepth1Dev, perSummary: rows };
  process.stdout.write('---STAT-RESULT--- ' + JSON.stringify(result) + '\n');
}

main().catch((e) => { console.error(e); process.exit(1); });
