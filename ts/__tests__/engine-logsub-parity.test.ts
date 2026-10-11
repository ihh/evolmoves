/**
 * P2 slice 1a-i (doc/plans/rust-port.md §5): the ENGINE's substitution log-likelihood `logSub`
 * computed ENTIRELY in Rust — `engine_log_sub` does `BuildMSA` + the rescaled probability-space
 * Felsenstein over a whole History inside the crate — must match the TS reference `computeLogSub`
 * to ~1e-9.  This is the first step of moving the engine (not just the leaf kernels) into Rust so a
 * whole likelihood/move crosses the WASM boundary once.  Requires the WASM kernel.
 */
import { parseTreeAndMSA, History, BuildMSA } from '../history';
import { ColumnResidues } from '../msa';
import { parseBranch, GetTreeNodes, makeBranchKey, degree, canonicalRoot, Children, isMonophyletic } from '../tree';
import { monophylyConstraintTerm } from '../timetree/monophyly';
import { makeCarriedCLVScorer } from '../carried-clv';
import { logHistoryRootPSWM } from '../felsenstein';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { DenseRateMatrix } from '../submat';
import { TKF92Params, TKF92IndelParams, tkf92ParamsFromState } from '../tkf';
import { computeLogSub, computeLogIndel, BranchSliding, AlignNodes, logAlignNodesProb, SamplePaths, logSampledPathsProb, branchAncDesc, BranchPaths, pruneGraftForward, pruneGraftAlignForward } from '../mcmc';
import { DeleteBranch } from '../history';
import { TriadHMM, TriadElim, TriadForwardMatrix, TriadRestoreNullState } from '../tkf';
import { MostProbableStatePath } from '../smide';
import { SampleMidpoint, logSampledMidpointPathProb, SampleSubtree } from '../mcmc';
import { uniformAdmissibleProposeEnvCoords, uniformAdmissibleLogEnvCoordsProposalProb } from '../envelope';
import { runMCMC, proposeAttachmentPoint } from '../mcmc-runner';
import { exponentialBranchLengthPrior } from '../priors';
import { indelRatesPrior } from '../substmodels/indel-rates';
import { invariableSitesPrior } from '../substmodels/invariable';
import { electricMonkIndelTarget } from '../substmodels/electric-monk';
import { mixfragIndelTarget, MIXFRAG_F2_PFAM } from '../substmodels/mixfrag';
import { raserPrior } from '../substmodels/raser';
import { mutSelPrior, buildMutSelRateMatrix, buildMutSelRateMatrixCodon, AA_ORDER, N_AMINO_ACIDS } from '../substmodels/mutsel';
import { mutSelSitesPrior, SITE_MUTSEL_CLASS_SLOT, SITE_MUTSEL_WEIGHT_SLOT, SITE_MUTSEL_FITNESS_SLOT } from '../substmodels/mutsel-sites';
import { catPoissonPrior, buildF81PoissonQ, writeProfiles, readProfiles as readCatProfiles, CAT_CLASS_SLOT, CAT_PROFILES_SLOT, CAT_ALPHA_SLOT, CAT_RHO_SLOT } from '../cluster/cat';
import { parsePartition, categoryProportions, partitionRatePrior, partitionedLogSub, partitionedUnlinkedLogSub, relativeRatesFromMass, PARTITION_RATE_SLOT, PARTITION_FREQ_SLOT, PARTITION_EXCH_SLOT } from '../substmodels/partition-rate';
import { gtrParamsFromRateMatrix } from '../substmodels/gtr';
import { mixtureRateMatrixFromSlots } from '../tkf';
import { cMixtureBlockGibbsPrior } from '../substmodels/cmixture';
import { mixdomForwardLogZ, mixdomForwardLogZForOrdering, mixdomOrderedTarget, mixdomPrecompute, mixdomSegmentPosteriors, MixDomParams, MixDomDomain, MIXDOM_SLOT_FREQ, MIXDOM_SLOT_EXCH, MIXDOM_SLOT_INDEL, MIXDOM_SLOT_KAPPA, MIXDOM_SLOT_NU } from '../substmodels/mixdom';
import { mixdomTrainTarget } from '../substmodels/mixdom-train';
import { mixdomColumnOrder } from '../substmodels/mixdom-colorder';
import { orderingFromExtra } from '../indel-ordering';
import { holmesRubinMixtureEStep, holmesRubinMixDomEStep } from '../substmodels/holmes-rubin';
import { buildClusterContext } from '../cluster/cluster-likelihood';
import { buildRate4SiteConfig, rate4SitePosterior } from '../substmodels/rate4site';
import { ancestralSequencesTerm, ANCESTRAL_SEQS_SLOT, ANCESTRAL_SEQS_KIND, drawAncestralSeqs } from '../ancestral-sampling';
import { columnCRPCap2Prior } from '../cluster/column-crp';
import { buildClusterContext, pairClusterId, pottsToSlot } from '../cluster/cluster-likelihood';
import { codonSiteOmegaPrior, defaultOmegaGrid, SITE_OMEGA_CLASS_SLOT, SITE_OMEGA_WEIGHT_SLOT } from '../substmodels/codon-site-omega';
import { branchOmegaPrior, computeLogSubBranchwise, foregroundBranchSet, BRANCH_SUB_CLASS_PARAMS_SLOT } from '../substmodels/branch-omega';
import { branchSiteOmegaPrior, BRANCH_SITE_OMEGA_CLASS_SLOT, BRANCH_SITE_OMEGA_WEIGHT_SLOT, BRANCH_SITE_OMEGA_PARAMS_SLOT } from '../substmodels/branch-site-omega';
import { resolveClades } from '../timetree/monophyly';
import { gammaIidRateMixture } from '../substmodels/gamma';
import { StateSlot } from '../priors';
import { buildGtrRateMatrix } from '../tkf';
import { sampleDirichlet } from '../substmodels/gtr';
import { sampleGamma } from '../substmodels/block-gibbs';
import { holmesRubinEStepAuto } from '../wasm/holmes-rubin-wasm';
import { gtrBlockGibbsPrior } from '../substmodels/gtr-blockgibbs';
import { buildGY94RateMatrix, goldmanYangKaKsPrior, N_SENSE_CODONS } from '../substmodels/goldman-yang';
import { codonAlphabet, tokenizeCodonRow } from '../substmodels/codon';
import { mersenneTwisterRNG, seededRNG } from '../rng';
import { SimulateHistory } from '../simulator';
import { parseNewick } from '../tree';
import { Util } from '../mathutil';
import { getWasmModuleSync } from '../wasm/wasm-loader';
import { LogTargetTerm } from '../priors';
import { nodeTimesStateSlot, clockRatesStateSlot, rootStateSlot, nodeTimesFromState, clockRatesFromState } from '../tree-state';
import { constantCoalescentTerm, constantCoalescentTermFixedNe, coalescentRootAgeMarginalProvider, coalescentMonophyleticCladeAgeMarginalProvider } from '../timetree/coalescent';
import { yuleTerm } from '../timetree/yule';
import { growthCoalescentExpTerm, growthCoalescentLogisticTerm } from '../timetree/growth-coalescent';
import { birthDeathTerm } from '../timetree/birth-death';
import { fbdTerm } from '../timetree/fbd';
import { bdskyTerm } from '../timetree/bdsky';
import { bdsirTerm, bdsirTermFixed } from '../timetree/bdsir';
import { phydynTerm, phydynTermFixed } from '../timetree/phydyn';
import { epiinfTerm, epiinfTermFixed } from '../timetree/epiinf';
import { bdmmTerm } from '../timetree/bdmm';
import { leafDemes, mascotTerm } from '../phylogeo/mascot';
import { traitCTMCTerm, traitLogLikelihood } from '../phylogeo/trait-ctmc';
import { seirPhydynTerm } from '../timetree/seir-phydyn';
import { tipDatePriorTerm } from '../timetree/tip-dates';
import { nodeAgeCalibrationTerm } from '../timetree/calibration';
import { strictClockTerm, uclnClockTerm } from '../timetree/clocks';
import { nodeHeightSlideOp, timesScalingOp, rootHeightSlideOp, upDownOp, clockRateSlideOp, clockRateSwapOp } from '../timetree/moves';
import { extendedObservedAlphabet, decodeResidue } from '../iupac';
import { obsExpansionTableCSR } from '../wasm/felsenstein-wasm';

const INDEL: TKF92IndelParams = { lambda: 0.08, mu: 0.1, r: 0.4 };

function dnaGtr(): DenseRateMatrix {
  const m = new DenseRateMatrix(createDummyAlphabetMapping(['A', 'C', 'G', 'T']), [0.3, 0.2, 0.25, 0.25]);
  const r: [number, number, number][] = [
    [0, 1, 0.30], [0, 2, 0.50], [0, 3, 0.20], [1, 2, 0.25], [1, 3, 0.45], [2, 3, 0.35],
  ];
  // reversible w.r.t. pi: set Q_ij = exch_ij * pi_j, Q_ji = exch_ij * pi_i.
  const pi = [0.3, 0.2, 0.25, 0.25];
  for (const [i, j, e] of r) { m.setRate(i, j, e * pi[j]); m.setRate(j, i, e * pi[i]); }
  m.setNegativeDiagonal();
  return m;
}

const protAlpha: Alphabet = 'ACDEFGHIKLMNPQRSTVWY'.split('');
function protGtr(): DenseRateMatrix {
  const m = new DenseRateMatrix(createDummyAlphabetMapping(protAlpha)); // uniform pi
  for (let i = 0; i < 20; i++) for (let j = i + 1; j < 20; j++) {
    const v = 0.02 + ((i * 31 + j * 17) % 50) / 100;
    m.setRate(i, j, v); m.setRate(j, i, v);   // symmetric ⇒ reversible w.r.t. uniform pi
  }
  m.setNegativeDiagonal();
  return m;
}

function gappedDna(): History {
  return parseTreeAndMSA('((A:0.9,B:1.1)P:0.8,(C:0.7,D:1.0)Q:0.6)R;', new Map([
    ['A', 'ACG-TAC'], ['B', 'A-GTTAC'], ['C', 'ACGT-AC'], ['D', '-CGTAAC'],
  ]), ['A', 'C', 'G', 'T']).history;
}
function gappedProt(): History {
  return parseTreeAndMSA('(((A:0.6,B:0.5)P:0.4,C:0.9)U:0.4,((D:0.5,E:0.6)Q:0.4,F:0.8)V:0.4)R;', new Map([
    ['A', 'MKV-LSTIC'], ['B', 'M-VALSTIC'], ['C', 'MKVALST-C'], ['D', 'MKVAL-TIC'],
    ['E', '-KVALSTIC'], ['F', 'MKVA-STIC'],
  ]), protAlpha).history;
}

/** Serialize a History into the Rust `engine::HistoryData` JSON shape.  `pairwise`
 *  is CANONICAL (keyed by `(lo, hi)`, `lo < hi`, `pairs = [[loPos, hiPos]]`) — the
 *  same orientation `PairwiseAlignmentMap` stores + `computeLogIndel` consumes. */
function serializeHistory(h: History): string {
  const edges: number[][] = [];
  const branchLength: [number, number, number][] = [];
  const pairwise: { lo: number; hi: number; pairs: number[][] }[] = [];
  for (const bk of h.tree) {
    const [lo, hi] = parseBranch(bk);   // parseBranch → [min, max]
    edges.push([lo, hi]);
    branchLength.push([lo, hi, h.branchLength.get(bk)!]);
    const al = h.pairwise.get(lo, hi);  // lo < hi ⇒ canonical stored alignment (x=lo, y=hi)
    pairwise.push({ lo, hi, pairs: al ? al.getPairs().map(([x, y]) => [x, y]) : [] });
  }
  const seqLen: [number, number][] = [];
  for (const [n, l] of h.seqLen) seqLen.push([n, l]);
  const seqs: [number, number[]][] = [];
  for (const [n, s] of h.seqs) seqs.push([n, [...s]]);
  return JSON.stringify({ edges, branch_length: branchLength, seq_len: seqLen, seqs, pairwise });
}

function qFlatAndPi(m: DenseRateMatrix): { q: Float64Array; pi: Float64Array } {
  const A = m.getSize();
  const arr = m.getMatrix().toArray() as number[][];
  const q = new Float64Array(A * A);
  for (let i = 0; i < A; i++) for (let j = 0; j < A; j++) q[i * A + j] = arr[i][j];
  return { q, pi: Float64Array.from(m.getEqmProbs()) };
}

/** §P3 inc1 — the native-runner acceptance aggregation (`MoveChainOut.acceptance` =
 *  `crate::runner::summarize_acceptance`) must reproduce TS `runMCMC` `result.{iterations,
 *  acceptanceCounts (per builtin), acceptanceCounts.termOperator (lumped)}` EXACTLY.  Validates the
 *  engine move-code → TS MoveType-name mapping + the builtin/term-op split (the per-move `log_hr` /
 *  trajectory is already §A0-proven bit-identical, so any miss here is a mapping bug, not numeric). */
function assertAcceptanceParity(
  acc: { iterations: number; builtin: Record<string, [number, number]>; term_operator: [number, number] },
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  result: any,
  label: string,
): void {
  // eslint-disable-next-line no-console
  console.log(`[runner-acc ${label}] iters=${acc.iterations} builtin=${JSON.stringify(acc.builtin)} termOp=${JSON.stringify(acc.term_operator)}`);
  expect(acc.iterations).toBe(result.iterations);
  // Every engine builtin count equals TS acceptanceCounts[name].
  for (const [name, [a, p]] of Object.entries(acc.builtin)) {
    expect(result.acceptanceCounts[name]).toBeDefined();
    expect(result.acceptanceCounts[name].accepted).toBe(a);
    expect(result.acceptanceCounts[name].proposed).toBe(p);
  }
  // Every TS builtin key that actually fired (proposed>0, not the lumped termOperator) must be present
  // in the engine map with matching counts — so no fired builtin is silently missed/misclassified.
  for (const [name, c] of Object.entries(result.acceptanceCounts) as [string, { accepted: number; proposed: number }][]) {
    if (name === 'termOperator') continue;
    if (c.proposed > 0) {
      expect(acc.builtin[name]).toBeDefined();
      expect(acc.builtin[name][0]).toBe(c.accepted);
      expect(acc.builtin[name][1]).toBe(c.proposed);
    }
  }
  // Lumped term-operator bucket.
  const tsTermOp = result.acceptanceCounts.termOperator ?? { accepted: 0, proposed: 0 };
  expect(acc.term_operator[0]).toBe(tsTermOp.accepted);
  expect(acc.term_operator[1]).toBe(tsTermOp.proposed);
}

/** §P3 inc2 — the native-runner per-iteration series (`MoveChainOut.log_likelihoods` = carried `cur_ll`
 *  post-step; `.log_priors` = `EngineState::log_prior_full`, the full absolute prior) must reproduce TS
 *  `runMCMC` `result.logLikelihoods[]`/`logPriors[]` (pushed EVERY iteration) bit-identically (Object.is /
 *  Δ=0.00e+0). logLikelihoods is the carried LL (= TS currentLL, §A0-proven); logPriors validates the
 *  full-prior assembly + its summation order against TS `sumPrior` (the canary: exact 0). */
function assertSeriesParity(engLL: number[], engLP: number[], result: { logLikelihoods: number[]; logPriors: number[] }, label: string): void {
  const tsLL = result.logLikelihoods, tsLP = result.logPriors;
  expect(engLL.length).toBe(tsLL.length);
  expect(engLP.length).toBe(tsLP.length);
  let maxLL = 0, maxLP = 0, firstLL = -1, firstLP = -1;
  for (let i = 0; i < tsLL.length; i++) {
    const dl = Math.abs(engLL[i] - tsLL[i]); if (dl > 0) { maxLL = Math.max(maxLL, dl); if (firstLL < 0) firstLL = i; }
    const dp = Math.abs(engLP[i] - tsLP[i]); if (dp > 0) { maxLP = Math.max(maxLP, dp); if (firstLP < 0) firstLP = i; }
  }
  // eslint-disable-next-line no-console
  console.log(`[runner-series ${label}] n=${tsLL.length} maxLLΔ=${maxLL.toExponential(2)}(@${firstLL}) maxLPΔ=${maxLP.toExponential(2)}(@${firstLP})`);
  expect(maxLL).toBe(0); // logLikelihoods = carried cur_ll = TS currentLL, bit-identical
  expect(maxLP).toBe(0); // logPriors = full absolute prior, bit-identical (canary: exact 0)
}

const CASES: Array<{ name: string; hist: () => History; rm: () => DenseRateMatrix }> = [
  { name: 'gapped DNA (non-uniform pi)', hist: gappedDna, rm: dnaGtr },
  { name: 'gapped protein (uniform pi)', hist: gappedProt, rm: protGtr },
  // 8-taxon protein — the fixture-MATRIX third rung (per the review-gate discipline: a move is
  // validated on ≥4/6/8-taxon, not a single convenient fixture; this catches size-dependent breaks
  // + non-vacuity that 4/6-taxon can hide).  (`gappedProt8` is a hoisted fn declaration below.)
  { name: 'gapped protein (8-taxon)', hist: gappedProt8, rm: protGtr },
];

interface EngineWasm {
  engine_log_sub?: (j: string, q: Float64Array, pi: Float64Array, obsOff: Uint32Array, obsFlat: Uint32Array) => number;
  engine_log_indel?: (j: string, lambda: number, mu: number, r: number) => number;
}

describe('P2 — Rust engine target log-likelihood == TS (computeLogSub + computeLogIndel)', () => {
  const mod = getWasmModuleSync() as unknown as EngineWasm | null;
  if (!mod || typeof mod.engine_log_sub !== 'function' || typeof mod.engine_log_indel !== 'function') {
    test.skip('WASM engine_* unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  for (const cse of CASES) {
    test(`${cse.name}: full-history logSub + logIndel + logTarget match to ~1e-9`, () => {
      const h = cse.hist();
      const rm = cse.rm();
      const params: TKF92Params = { sub: rm, indel: INDEL };
      const json = serializeHistory(h);

      // logSub
      const tsLogSub = computeLogSub(h, rm);
      const { q, pi } = qFlatAndPi(rm);
      const rustLogSub = mod.engine_log_sub!(json, q, pi, new Uint32Array(0), new Uint32Array(0));

      // logIndel (computeLogIndel forces T=1 internally via makeTKFLogLikelihoodComponents;
      // it reads params.indel + the TKF92 joint transition — pass the untempered params).
      const tsLogIndel = computeLogIndel(h, params);
      const rustLogIndel = mod.engine_log_indel!(json, INDEL.lambda, INDEL.mu, INDEL.r);

      const dSub = Math.abs(tsLogSub - rustLogSub);
      const dIndel = Math.abs(tsLogIndel - rustLogIndel);
      const dTarget = Math.abs((tsLogSub + tsLogIndel) - (rustLogSub + rustLogIndel));
      // eslint-disable-next-line no-console
      console.log(`[engine ${cse.name}] logSub Δ=${dSub.toExponential(2)} (TS=${tsLogSub.toFixed(6)}) ` +
        `logIndel Δ=${dIndel.toExponential(2)} (TS=${tsLogIndel.toFixed(6)}) logTarget Δ=${dTarget.toExponential(2)}`);
      expect(Number.isFinite(rustLogSub)).toBe(true);
      expect(Number.isFinite(rustLogIndel)).toBe(true);
      expect(dSub).toBeLessThan(1e-9);
      expect(dIndel).toBeLessThan(1e-9);
      expect(dTarget).toBeLessThan(1e-9);
    });
  }
});

// P2 slice 1b — the Rust engine runs an N-iteration branch-length-slide chain
// (MT19937 + the move + the full target logL + the accept), all in Rust, the whole
// chain crossing the WASM boundary ONCE.  It must reproduce the trajectory of a TS
// harness mirroring the runner's `branchSlide` execute path exactly (BranchSliding's
// 4 rng draws + `Util.log(rng())` accept; prior held 0 — the move-selection draw +
// tree prior are runner/P3 concerns, not this move).
describe('P2 slice 1b — Rust engine branch-slide chain == TS branchSlide trajectory', () => {
  const mod = getWasmModuleSync() as unknown as {
    engine_branch_slide_chain?: (j: string, q: Float64Array, pi: Float64Array, l: number, m: number, r: number, seed: number, n: number) => string;
  } | null;
  if (!mod || typeof mod.engine_branch_slide_chain !== 'function') {
    test.skip('WASM engine_branch_slide_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const SEED = 12345;
  const N = 40;
  for (const cse of CASES) {
    test(`${cse.name}: ${N}-iter branch-slide trajectory (logHR + accept + final lengths) matches`, () => {
      const h0 = cse.hist();
      const rm = cse.rm();
      const params: TKF92Params = { sub: rm, indel: INDEL };

      // TS reference harness — mirrors ts/moves/core-moves.ts branchSlide execute (prior=0).
      const rng = mersenneTwisterRNG(SEED);
      let h = h0;
      let curLL = computeLogSub(h, rm) + computeLogIndel(h, params);
      const tsTrace: { logHR: number; accepted: boolean }[] = [];
      for (let i = 0; i < N; i++) {
        const bs = BranchSliding(rng, h);
        if (!bs) throw new Error('BranchSliding returned null');
        const newLL = computeLogSub(bs.h_prime, rm) + computeLogIndel(bs.h_prime, params);
        const logAccept = bs.logHastingsRatio + (newLL - curLL);
        const acceptDraw = Util.log(rng());
        const accepted = acceptDraw < logAccept;
        if (accepted) { h = bs.h_prime; curLL = newLL; }
        tsTrace.push({ logHR: logAccept, accepted });
      }
      const tsFinal = [...h.tree]
        .map((bk) => { const [a, b] = parseBranch(bk); return [a, b, h.branchLength.get(bk)!] as [number, number, number]; })
        .sort((x, y) => (x[0] - y[0]) || (x[1] - y[1]));

      // Rust engine chain from the SAME initial history + seed.
      const { q, pi } = qFlatAndPi(rm);
      const outJson = mod.engine_branch_slide_chain!(serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N);
      const out = JSON.parse(outJson) as { trace: { log_hr: number; accepted: boolean }[]; final_branch_lengths: [number, number, number][] };

      expect(out.trace.length).toBe(N);
      let maxHR = 0, acceptMismatch = 0, nAccepted = 0;
      for (let i = 0; i < N; i++) {
        maxHR = Math.max(maxHR, Math.abs(tsTrace[i].logHR - out.trace[i].log_hr));
        if (tsTrace[i].accepted !== out.trace[i].accepted) acceptMismatch++;
        if (tsTrace[i].accepted) nAccepted++;
      }
      let maxBL = 0;
      expect(out.final_branch_lengths.length).toBe(tsFinal.length);
      for (let i = 0; i < tsFinal.length; i++) {
        expect(out.final_branch_lengths[i][0]).toBe(tsFinal[i][0]);
        expect(out.final_branch_lengths[i][1]).toBe(tsFinal[i][1]);
        maxBL = Math.max(maxBL, Math.abs(out.final_branch_lengths[i][2] - tsFinal[i][2]));
      }
      // eslint-disable-next-line no-console
      console.log(`[engine-chain ${cse.name}] N=${N} accepted=${nAccepted} maxHRΔ=${maxHR.toExponential(2)} acceptMismatch=${acceptMismatch} maxBLΔ=${maxBL.toExponential(2)}`);
      expect(acceptMismatch).toBe(0);          // every accept decision matches
      expect(maxHR).toBeLessThan(1e-9);        // logHR matches to machine precision
      expect(maxBL).toBeLessThan(1e-9);        // resulting state matches
      expect(nAccepted).toBeGreaterThan(0);    // the chain actually moves
      expect(nAccepted).toBeLessThan(N);       // and actually rejects too (real trajectory)
    });
  }
});

// P2 slice 2 — the Rust engine multi-move chain (treeScale + branchSlide, with the
// runner's move-SELECTION draw) must reproduce the REAL runMCMC trajectory.  The base
// Mode-1 tree prior is `() => 0`, so the runner's accept reduces to hr + (newLL−curLL) —
// exactly what the Rust chain computes.  This closes slice 1b's "no selection / prior 0"
// gap by matching the ACTUAL production runner (not a hand harness).
describe('P2 slice 2 — Rust engine move-chain == real runMCMC (treeScale + branchSlide)', () => {
  const mod = getWasmModuleSync() as unknown as {
    engine_move_chain?: (j: string, q: Float64Array, pi: Float64Array, l: number, m: number, r: number, seed: number, n: number, wts: number, wbs: number, bound: number, blPrior: number, indelH: number, wKappa: number, wRate: number, wR: number, wAlignBranch: number, wAlignNode: number, wAlignSubtree: number, subtreeExpansionProb: number, wPruneGraft: number, maxRatio: number, maxSeqLen: number, maxBranchLen: number, wReattach: number, reattachK: number, pendantSigma: number, attachBeta: number, wNni: number, wNnia: number, realignOnlyWhenNecessary: boolean, subModelJson: string, gtrModelJson: string, gy94ModelJson: string, obsOff: Uint32Array, obsFlat: Uint32Array, mode2Json: string, indelOff: boolean, mixfragJson: string, raserJson: string, mutselJson: string, siteOmegaJson: string, branchOmegaJson: string, branchSiteOmegaJson: string, mutselSitesJson: string, catJson: string, partitionJson: string, cmixtureJson: string, mixdomJson: string, bandWidth: number, minimalRealignEnvelope: boolean, minimalEnvFlankErode: number, localEnvelope: boolean, adaptJson: string, x5Json: string, traitJson: string) => string;
  } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const SEED = 777;
  const N = 60;
  for (const cse of CASES) {
    test(`${cse.name}: ${N}-iter treeScale+branchSlide trajectory matches runMCMC`, async () => {
      const h0 = cse.hist();
      const rm = cse.rm();
      const params: TKF92Params = { sub: rm, indel: INDEL };

      const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
      let finalH: History = h0;
      await runMCMC(h0, {
        seed: SEED,
        numIterations: N,
        params,
        moveWeights: { treeScale: 1, branchSlide: 1 },
        thinning: 1,
        burnIn: 0,
        logScaleBound: 0.1,
        skipSampledHistoriesStorage: true,
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        onProposal: (_a: any, _b: any, _iter: number, moveType: string, accepted: boolean, _c: any, _d: any, logHR?: number) => {
          rec.push({ moveType, logHR: logHR ?? -Infinity, accepted });
        },
        onSample: (h: History) => { finalH = h; },
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
      } as any);
      expect(rec.length).toBe(N);

      const { q, pi } = qFlatAndPi(rm);
      const out = JSON.parse(mod.engine_move_chain!(serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N, 1, 1, 0.1, 0, 0, 0, 0, 0, 0, 0, 0, 0.5, 0, 2, Infinity, Infinity, 0, 4, 1, 0, 0, 0, true, '', '', '', new Uint32Array(0), new Uint32Array(0), '', false, '', '', '', '', '', '', '', '', '', '', '', Infinity, false, 0, false, '', '', '')) as {
        trace: { move_type: number; log_hr: number; accepted: boolean }[];
        final_branch_lengths: [number, number, number][];
      };
      expect(out.trace.length).toBe(N);

      const mtName = (t: number) => (t === 0 ? 'treeScale' : 'branchSlide');
      let maxHR = 0, mtMismatch = 0, accMismatch = 0, nTS = 0, nBS = 0, nAcc = 0;
      for (let i = 0; i < N; i++) {
        if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
        if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
        maxHR = Math.max(maxHR, Math.abs(out.trace[i].log_hr - rec[i].logHR));
        if (out.trace[i].move_type === 0) nTS++; else nBS++;
        if (out.trace[i].accepted) nAcc++;
      }
      // final branch lengths (runner state after the last iter) vs Rust.
      const tsFinal = [...finalH.tree]
        .map((bk) => { const [a, b] = parseBranch(bk); return [a, b, finalH.branchLength.get(bk)!] as [number, number, number]; })
        .sort((x, y) => (x[0] - y[0]) || (x[1] - y[1]));
      let maxBL = 0;
      for (let i = 0; i < tsFinal.length; i++) maxBL = Math.max(maxBL, Math.abs(out.final_branch_lengths[i][2] - tsFinal[i][2]));

      // eslint-disable-next-line no-console
      console.log(`[engine-movechain ${cse.name}] N=${N} treeScale=${nTS} branchSlide=${nBS} accepted=${nAcc} mtMismatch=${mtMismatch} accMismatch=${accMismatch} maxHRΔ=${maxHR.toExponential(2)} maxBLΔ=${maxBL.toExponential(2)}`);
      expect(mtMismatch).toBe(0);        // move SELECTION matches the runner exactly
      expect(accMismatch).toBe(0);       // every accept decision matches
      expect(maxHR).toBeLessThan(1e-9);  // logHR (incl. the Jacobian) matches
      expect(maxBL).toBeLessThan(1e-9);  // final state matches
      expect(nTS).toBeGreaterThan(0);    // both move types actually fired
      expect(nBS).toBeGreaterThan(0);
      expect(nAcc).toBeGreaterThan(0);   // NON-VACUITY (B2): accepts happen, so accMismatch/maxBL
                                         // aren't trivially satisfied by both sides rejecting all.
    });
  }
});

// P2 handle — the RESIDENT EngineHandle (History + RNG + logL kept in Rust across calls,
// TS driving move-by-move via step()) must produce a trajectory bit-identical to the batch
// engine_move_chain (same EngineState core, same seed) — and hence, transitively, to the
// real runMCMC.  This is the plan's `move(handle, rng)` API: one boundary crossing per move,
// History never re-serialized.
describe('P2 handle — EngineHandle step-by-step == engine_move_chain (resident state)', () => {
  const mod = getWasmModuleSync() as unknown as {
    engine_move_chain?: (j: string, q: Float64Array, pi: Float64Array, l: number, m: number, r: number, seed: number, n: number, wts: number, wbs: number, bound: number, blPrior: number, indelH: number, wKappa: number, wRate: number, wR: number, wAlignBranch: number, wAlignNode: number, wAlignSubtree: number, subtreeExpansionProb: number, wPruneGraft: number, maxRatio: number, maxSeqLen: number, maxBranchLen: number, wReattach: number, reattachK: number, pendantSigma: number, attachBeta: number, wNni: number, wNnia: number, realignOnlyWhenNecessary: boolean, subModelJson: string, gtrModelJson: string, gy94ModelJson: string, obsOff: Uint32Array, obsFlat: Uint32Array, mode2Json: string, indelOff: boolean, mixfragJson: string, raserJson: string, mutselJson: string, siteOmegaJson: string, branchOmegaJson: string, branchSiteOmegaJson: string, mutselSitesJson: string, catJson: string, partitionJson: string, cmixtureJson: string, mixdomJson: string, bandWidth: number, minimalRealignEnvelope: boolean, minimalEnvFlankErode: number, localEnvelope: boolean, adaptJson: string, x5Json: string, traitJson: string) => string;
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    engine_handle_new?: (j: string, q: Float64Array, pi: Float64Array, l: number, m: number, r: number, seed: number, bound: number, wts: number, wbs: number, blPrior: number, indelH: number, wKappa: number, wRate: number, wR: number, wAlignBranch: number, wAlignNode: number, wAlignSubtree: number, subtreeExpansionProb: number, wPruneGraft: number, maxRatio: number, maxSeqLen: number, maxBranchLen: number, wReattach: number, reattachK: number, pendantSigma: number, attachBeta: number, wNni: number, wNnia: number, realignOnlyWhenNecessary: boolean, subModelJson: string, gtrModelJson: string, gy94ModelJson: string, obsOff: Uint32Array, obsFlat: Uint32Array, mode2Json: string, indelOff: boolean, mixfragJson: string, raserJson: string, mutselJson: string, siteOmegaJson: string, branchOmegaJson: string, branchSiteOmegaJson: string, mutselSitesJson: string, catJson: string, partitionJson: string, cmixtureJson: string, mixdomJson: string, bandWidth: number, minimalRealignEnvelope: boolean, minimalEnvFlankErode: number, localEnvelope: boolean, adaptJson: string, x5Json: string, traitJson: string) => any;
  } | null;
  if (!mod || typeof mod.engine_handle_new !== 'function' || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM EngineHandle unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const SEED = 4242, N = 50, WTS = 1, WBS = 1, BOUND = 0.1;
  for (const cse of CASES) {
    test(`${cse.name}: handle-driven chain is bit-identical to the batch chain`, () => {
      const rm = cse.rm();
      const { q, pi } = qFlatAndPi(rm);
      const json = serializeHistory(cse.hist());
      const batch = JSON.parse(mod.engine_move_chain!(json, q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N, WTS, WBS, BOUND, 0, 0, 0, 0, 0, 0, 0, 0, 0.5, 0, 2, Infinity, Infinity, 0, 4, 1, 0, 0, 0, true, '', '', '', new Uint32Array(0), new Uint32Array(0), '', false, '', '', '', '', '', '', '', '', '', '', '', Infinity, false, 0, false, '', '', '')) as {
        trace: { move_type: number; log_hr: number; accepted: boolean }[];
        final_branch_lengths: [number, number, number][];
      };

      const handle = mod.engine_handle_new!(json, q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, BOUND, WTS, WBS, 0, 0, 0, 0, 0, 0, 0, 0, 0.5, 0, 2, Infinity, Infinity, 0, 4, 1, 0, 0, 0, true, '', '', '', new Uint32Array(0), new Uint32Array(0), '', false, '', '', '', '', '', '', '', '', '', '', '', Infinity, false, 0, false, '', '', '');
      expect(handle).toBeTruthy();
      for (let i = 0; i < N; i++) {
        const s = handle.step() as Float64Array; // [move_type, log_hr, accepted]
        expect(s[0]).toBe(batch.trace[i].move_type);
        expect(s[1]).toBe(batch.trace[i].log_hr);         // bit-identical (Object.is-level)
        expect(s[2] === 1).toBe(batch.trace[i].accepted);
      }
      const hbl = JSON.parse(handle.branch_lengths_json()) as [number, number, number][];
      expect(hbl.length).toBe(batch.final_branch_lengths.length);
      for (let i = 0; i < hbl.length; i++) {
        expect(hbl[i][0]).toBe(batch.final_branch_lengths[i][0]);
        expect(hbl[i][1]).toBe(batch.final_branch_lengths[i][1]);
        expect(hbl[i][2]).toBe(batch.final_branch_lengths[i][2]);
      }
      // the resident cached logL is exposed (updated on accept) — sanity: finite.
      expect(Number.isFinite(handle.current_log_target())).toBe(true);
      if (typeof handle.free === 'function') handle.free();
    });
  }
});

// P2 slice 3 — the Rust engine folds a REAL prior term into the accept.  With an iid
// Exp(rate) per-branch length prior (`exponentialBranchLengthPrior` / `--bl-prior-rate`)
// the runner adds `newPrior − curPrior` to every branch-length move's accept.  The prior
// term has no operators + no slots, so it draws no rng ⇒ move SELECTION and proposal draws
// are unchanged; only the accept THRESHOLD shifts.  The Rust chain (bl_prior_rate > 0) must
// reproduce the runMCMC-with-priorTerm trajectory exactly — AND that trajectory must differ
// from the no-prior one (else the test would be vacuous).
describe('P2 slice 3 — Rust engine move-chain with Exp(rate) bl-prior == real runMCMC', () => {
  const mod = getWasmModuleSync() as unknown as {
    engine_move_chain?: (j: string, q: Float64Array, pi: Float64Array, l: number, m: number, r: number, seed: number, n: number, wts: number, wbs: number, bound: number, blPrior: number, indelH: number, wKappa: number, wRate: number, wR: number, wAlignBranch: number, wAlignNode: number, wAlignSubtree: number, subtreeExpansionProb: number, wPruneGraft: number, maxRatio: number, maxSeqLen: number, maxBranchLen: number, wReattach: number, reattachK: number, pendantSigma: number, attachBeta: number, wNni: number, wNnia: number, realignOnlyWhenNecessary: boolean, subModelJson: string, gtrModelJson: string, gy94ModelJson: string, obsOff: Uint32Array, obsFlat: Uint32Array, mode2Json: string, indelOff: boolean, mixfragJson: string, raserJson: string, mutselJson: string, siteOmegaJson: string, branchOmegaJson: string, branchSiteOmegaJson: string, mutselSitesJson: string, catJson: string, partitionJson: string, cmixtureJson: string, mixdomJson: string, bandWidth: number, minimalRealignEnvelope: boolean, minimalEnvFlankErode: number, localEnvelope: boolean, adaptJson: string, x5Json: string, traitJson: string) => string;
  } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const SEED = 1234;
  const N = 60;
  const RATE = 10; // a strong Exp(10) prior ⇒ it materially changes the accept path
  for (const cse of CASES) {
    test(`${cse.name}: ${N}-iter chain with Exp(${RATE}) bl-prior matches runMCMC`, async () => {
      const h0 = cse.hist();
      const rm = cse.rm();
      const params: TKF92Params = { sub: rm, indel: INDEL };

      const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
      let finalH: History = h0;
      await runMCMC(h0, {
        seed: SEED,
        numIterations: N,
        params,
        moveWeights: { treeScale: 1, branchSlide: 1 },
        priorTerms: [exponentialBranchLengthPrior(RATE)],
        thinning: 1,
        burnIn: 0,
        logScaleBound: 0.1,
        skipSampledHistoriesStorage: true,
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        onProposal: (_a: any, _b: any, _iter: number, moveType: string, accepted: boolean, _c: any, _d: any, logHR?: number) => {
          rec.push({ moveType, logHR: logHR ?? -Infinity, accepted });
        },
        onSample: (h: History) => { finalH = h; },
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
      } as any);
      expect(rec.length).toBe(N);

      const { q, pi } = qFlatAndPi(rm);
      const out = JSON.parse(mod.engine_move_chain!(serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N, 1, 1, 0.1, RATE, 0, 0, 0, 0, 0, 0, 0, 0.5, 0, 2, Infinity, Infinity, 0, 4, 1, 0, 0, 0, true, '', '', '', new Uint32Array(0), new Uint32Array(0), '', false, '', '', '', '', '', '', '', '', '', '', '', Infinity, false, 0, false, '', '', '')) as {
        trace: { move_type: number; log_hr: number; accepted: boolean }[];
        final_branch_lengths: [number, number, number][];
      };
      // The no-prior chain (same seed) — the trajectory the prior must DIVERGE from.
      const noPrior = JSON.parse(mod.engine_move_chain!(serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N, 1, 1, 0.1, 0, 0, 0, 0, 0, 0, 0, 0, 0.5, 0, 2, Infinity, Infinity, 0, 4, 1, 0, 0, 0, true, '', '', '', new Uint32Array(0), new Uint32Array(0), '', false, '', '', '', '', '', '', '', '', '', '', '', Infinity, false, 0, false, '', '', '')) as {
        trace: { move_type: number; log_hr: number; accepted: boolean }[];
      };
      expect(out.trace.length).toBe(N);

      const mtName = (t: number) => (t === 0 ? 'treeScale' : 'branchSlide');
      let maxHR = 0, mtMismatch = 0, accMismatch = 0, priorEffect = 0, nAcc = 0;
      for (let i = 0; i < N; i++) {
        if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
        if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
        maxHR = Math.max(maxHR, Math.abs(out.trace[i].log_hr - rec[i].logHR));
        if (out.trace[i].accepted !== noPrior.trace[i].accepted) priorEffect++;
        if (out.trace[i].accepted) nAcc++;   // accepts on the WITH-prior trajectory (B3)
      }
      const tsFinal = [...finalH.tree]
        .map((bk) => { const [a, b] = parseBranch(bk); return [a, b, finalH.branchLength.get(bk)!] as [number, number, number]; })
        .sort((x, y) => (x[0] - y[0]) || (x[1] - y[1]));
      let maxBL = 0;
      for (let i = 0; i < tsFinal.length; i++) maxBL = Math.max(maxBL, Math.abs(out.final_branch_lengths[i][2] - tsFinal[i][2]));

      // eslint-disable-next-line no-console
      console.log(`[engine-blprior ${cse.name}] N=${N} rate=${RATE} mtMismatch=${mtMismatch} accMismatch=${accMismatch} priorChangedAccepts=${priorEffect} maxHRΔ=${maxHR.toExponential(2)} maxBLΔ=${maxBL.toExponential(2)}`);
      expect(mtMismatch).toBe(0);        // prior draws no rng ⇒ selection unchanged
      expect(accMismatch).toBe(0);       // Rust folds the prior exactly like the runner
      expect(maxHR).toBeLessThan(1e-9);
      expect(maxBL).toBeLessThan(1e-9);
      expect(priorEffect).toBeGreaterThan(0); // the prior actually changed the trajectory
      expect(nAcc).toBeGreaterThan(0);        // NON-VACUITY (B3): the WITH-prior chain actually accepts
                                              // (priorEffect>0 alone can hold via the no-prior chain).
    });
  }
});

// P2 slice 4 — the Rust engine SAMPLES the TKF92 indel parameters (`--sample-indel`).
// Three scalar Metropolis slides on [λ,μ,r] (κ=λ/μ holding μ; scale λ,μ; r) join the
// selection as TERM operators AFTER the core moves, in declaration order (κ, rate, r).
// Each is one `sampleNormal` draw (2 rng) + the accept draw, so the rng stream stays
// synchronized with the runner ⇒ the move SELECTION is bit-identical.  With burnIn=0 the
// TS slide widths stay 0.3 (no adaptation), which the Rust port matches.  The proposal
// transcendentals (cos/exp/ln) are the SAME wasm libm `detmath` binds to ⇒ bit-identical.
// The Rust chain must reproduce runMCMC (treeScale + branchSlide + the 3 indel slides)
// with a fixed-init indelRatesPrior — AND actually move [λ,μ,r] off the start.
describe('P2 slice 4 — Rust engine indel-rate sampling == real runMCMC (--sample-indel)', () => {
  const mod = getWasmModuleSync() as unknown as {
    engine_move_chain?: (j: string, q: Float64Array, pi: Float64Array, l: number, m: number, r: number, seed: number, n: number, wts: number, wbs: number, bound: number, blPrior: number, indelH: number, wKappa: number, wRate: number, wR: number, wAlignBranch: number, wAlignNode: number, wAlignSubtree: number, subtreeExpansionProb: number, wPruneGraft: number, maxRatio: number, maxSeqLen: number, maxBranchLen: number, wReattach: number, reattachK: number, pendantSigma: number, attachBeta: number, wNni: number, wNnia: number, realignOnlyWhenNecessary: boolean, subModelJson: string, gtrModelJson: string, gy94ModelJson: string, obsOff: Uint32Array, obsFlat: Uint32Array, mode2Json: string, indelOff: boolean, mixfragJson: string, raserJson: string, mutselJson: string, siteOmegaJson: string, branchOmegaJson: string, branchSiteOmegaJson: string, mutselSitesJson: string, catJson: string, partitionJson: string, cmixtureJson: string, mixdomJson: string, bandWidth: number, minimalRealignEnvelope: boolean, minimalEnvFlankErode: number, localEnvelope: boolean, adaptJson: string, x5Json: string, traitJson: string) => string;
  } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const SEED = 2718;
  // N > 99 so the indel-slide σ ADAPTATION fires (the runner's one isFirstPostBurnIn finalise at iter 99,
  // even at burnIn=0 — ts/mcmc-runner.ts:4746) is exercised in isolation: each axis's σ is adapted
  // `σ·exp(accepted/proposed − 0.44)` at 99, so the slides at 100+ use the adapted width.  (At N≤99 the
  // adaptation never fires — the earlier N=80 masked the missing-adaptation bug the mixed chain caught.)
  const N = 130;
  const H = 1; // λ-prior rate (indelRatesPrior default lambdaPriorRate = 1)
  for (const cse of CASES) {
    test(`${cse.name}: ${N}-iter treeScale+branchSlide+3×indel-slide trajectory matches runMCMC (incl. σ adaptation at iter 99)`, async () => {
      const h0 = cse.hist();
      const rm = cse.rm();
      const params: TKF92Params = { sub: rm, indel: INDEL };

      const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
      const result = await runMCMC(h0, {
        seed: SEED,
        numIterations: N,
        params,
        moveWeights: { treeScale: 1, branchSlide: 1 },
        // init fixes the starting [λ,μ,r] = INDEL (κ=0.8 ∈ (0,1)); h=1; kappaRange default [0,1].
        priorTerms: [indelRatesPrior({ init: { lambda: INDEL.lambda, mu: INDEL.mu, r: INDEL.r }, lambdaPriorRate: H })],
        thinning: 1,
        burnIn: 0, // the runner still fires ONE σ adaptation at iter 99 (isFirstPostBurnIn) — ported
        logScaleBound: 0.1,
        skipSampledHistoriesStorage: true,
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        onProposal: (_a: any, _b: any, _iter: number, moveType: string, accepted: boolean, _c: any, _d: any, logHR?: number) => {
          rec.push({ moveType, logHR: logHR ?? -Infinity, accepted });
        },
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
      } as any);
      expect(rec.length).toBe(N);

      const { q, pi } = qFlatAndPi(rm);
      const out = JSON.parse(mod.engine_move_chain!(serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N, 1, 1, 0.1, 0, H, 1, 1, 1, 0, 0, 0, 0.5, 0, 2, Infinity, Infinity, 0, 4, 1, 0, 0, 0, true, '', '', '', new Uint32Array(0), new Uint32Array(0), '', false, '', '', '', '', '', '', '', '', '', '', '', Infinity, false, 0, false, '', '', '')) as {
        trace: { move_type: number; log_hr: number; accepted: boolean }[];
        final_branch_lengths: [number, number, number][];
        final_indel_rates: [number, number, number];
      };
      expect(out.trace.length).toBe(N);

      // move_type 0→treeScale, 1→branchSlide, 2/3/4→'termOperator' (the runner lumps term-ops).
      const mtName = (t: number) => (t === 0 ? 'treeScale' : t === 1 ? 'branchSlide' : 'termOperator');
      let maxHR = 0, mtMismatch = 0, accMismatch = 0, nTS = 0, nBS = 0, nIndel = 0, nAcc = 0;
      for (let i = 0; i < N; i++) {
        if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
        if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
        maxHR = Math.max(maxHR, Math.abs(out.trace[i].log_hr - rec[i].logHR));
        if (out.trace[i].move_type === 0) nTS++; else if (out.trace[i].move_type === 1) nBS++; else nIndel++;
        if (out.trace[i].accepted) nAcc++;
      }
      // final [λ,μ,r] vs the runner's final indel.rates slot.
      const tsRates = result.finalExtra.get('indel.rates')!.value as number[];
      const maxRate = Math.max(
        Math.abs(out.final_indel_rates[0] - tsRates[0]),
        Math.abs(out.final_indel_rates[1] - tsRates[1]),
        Math.abs(out.final_indel_rates[2] - tsRates[2]),
      );

      // eslint-disable-next-line no-console
      console.log(`[engine-indel ${cse.name}] N=${N} treeScale=${nTS} branchSlide=${nBS} indel=${nIndel} accepted=${nAcc} ` +
        `mtMismatch=${mtMismatch} accMismatch=${accMismatch} maxHRΔ=${maxHR.toExponential(2)} maxRateΔ=${maxRate.toExponential(2)} ` +
        `TS[λ,μ,r]=[${tsRates.map((x) => x.toFixed(4)).join(',')}]`);
      expect(mtMismatch).toBe(0);        // the rng stream stays synced ⇒ selection is bit-identical
      expect(accMismatch).toBe(0);       // every accept decision matches the runner
      expect(maxHR).toBeLessThan(1e-9);  // per-move logHR (incl. the slide Jacobian) matches
      expect(maxRate).toBeLessThan(1e-9);// final sampled [λ,μ,r] matches
      expect(nIndel).toBeGreaterThan(0); // the indel slides actually fired
      expect(nTS).toBeGreaterThan(0);
      expect(nBS).toBeGreaterThan(0);
      // the sampler actually moved the params off the fixed start (not a vacuous match).
      const moved = Math.abs(tsRates[0] - INDEL.lambda) + Math.abs(tsRates[1] - INDEL.mu) + Math.abs(tsRates[2] - INDEL.r);
      expect(moved).toBeGreaterThan(1e-6);
    });
  }
});

// P2 1b/2b — the Rust engine SAMPLES the +I invariant fraction (`pInvSlide`) AND the +Γ shape α
// (`alphaSlide`).  Both are TERM operators (like the indel slides): one `sampleNormal` draw (2 rng) +
// the accept draw, joining the selection AFTER the core moves in term-declaration (pool) order —
// pInvSlide (from invariableSitesPrior) then alphaSlide (from gammaIidRateMixture).  Each changes the
// rate-MIXTURE state, so its accept recomputes the augmented (+I+Γ) `logSub` (increment 1a/2a) + the
// folded term prior (Beta for p_inv, Exp for α).  The engine's mixture STATE is seeded as INPUT (P2
// pins init); the TS runner is given the SAME init via `resumeExtra`, so its `sampleInitial` is SKIPPED
// (all slots present ⇒ no RNG) ⇒ the rng streams stay synced.  The Rust chain must reproduce runMCMC
// (treeScale + branchSlide + pInvSlide + alphaSlide) AND move (p_inv, α) off the fixed start.
describe('P2 1b/2b — Rust engine +I/+Γ param sampling == real runMCMC (pInvSlide + alphaSlide)', () => {
  const mod = getWasmModuleSync() as unknown as {
    engine_move_chain?: (j: string, q: Float64Array, pi: Float64Array, l: number, m: number, r: number, seed: number, n: number, wts: number, wbs: number, bound: number, blPrior: number, indelH: number, wKappa: number, wRate: number, wR: number, wAlignBranch: number, wAlignNode: number, wAlignSubtree: number, subtreeExpansionProb: number, wPruneGraft: number, maxRatio: number, maxSeqLen: number, maxBranchLen: number, wReattach: number, reattachK: number, pendantSigma: number, attachBeta: number, wNni: number, wNnia: number, realignOnlyWhenNecessary: boolean, subModelJson: string, gtrModelJson: string, gy94ModelJson: string, obsOff: Uint32Array, obsFlat: Uint32Array, mode2Json: string, indelOff: boolean, mixfragJson: string, raserJson: string, mutselJson: string, siteOmegaJson: string, branchOmegaJson: string, branchSiteOmegaJson: string, mutselSitesJson: string, catJson: string, partitionJson: string, cmixtureJson: string, mixdomJson: string, bandWidth: number, minimalRealignEnvelope: boolean, minimalEnvFlankErode: number, localEnvelope: boolean, adaptJson: string, x5Json: string, traitJson: string) => string;
  } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const SEED = 9091;
  const N = 80;
  const P_INV = 0.2;   // fixed initial invariant fraction ∈ (0,1)
  const ALPHA = 0.5;   // fixed initial Γ shape
  const K = 4;         // Γ categories (fixed for the run)
  const P_SIGMA = 0.5; // pInvSlide logit-RW σ (invariableSitesPrior default)
  const A_SIGMA = 0.3; // alphaSlide log-RW σ (gammaIidRateMixture default)
  // The sub-model wire config the Rust engine consumes (initial mixture state + move config + the
  // Beta(1,1)/Exp(1) priors + term-presence flags, matching the two TS terms' defaults).
  const subModelJson = JSON.stringify({
    p_inv: P_INV, gamma_alpha: ALPHA, gamma_k: K,
    has_invariable: true, w_pinv: 1, p_inv_sigma: P_SIGMA, beta_a: 1, beta_b: 1,
    has_gamma: true, w_alpha: 1, alpha_sigma: A_SIGMA, alpha_prior_rate: 1,
  });
  for (const cse of CASES) {
    test(`${cse.name}: ${N}-iter treeScale+branchSlide+pInvSlide+alphaSlide matches runMCMC`, async () => {
      const h0 = cse.hist();
      const rm = cse.rm();
      const params: TKF92Params = { sub: rm, indel: INDEL };

      // Seed the mixture slots via resumeExtra ⇒ both terms' sampleInitial is SKIPPED (no RNG) ⇒
      // the TS rng stream matches the engine (which takes the init as input, drawing no rng).
      const resumeExtra = new Map<string, StateSlot>([
        ['rates.invariantFraction', { kind: 'RealArray', value: [P_INV] }],
        ['rates.gammaAlpha', { kind: 'RealArray', value: [ALPHA] }],
        ['rates.gammaK', { kind: 'RealArray', value: [K] }],
      ]);

      const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
      const result = await runMCMC(h0, {
        seed: SEED,
        numIterations: N,
        params,
        moveWeights: { treeScale: 1, branchSlide: 1 },
        // CLI registration order (run-analysis.ts): gamma(595) BEFORE invariable(600) ⇒ TS term-op pool is
        // [alphaSlide, pInvSlide].  (Was written [invariable, gamma] = engine pool order, which MASKED the
        // selectMove-pool reversal bug #87 by testing engine-against-engine-order; now CLI-faithful.)
        priorTerms: [gammaIidRateMixture({ K, alphaSlideSigma: A_SIGMA }), invariableSitesPrior({ pInvSlideSigma: P_SIGMA })],
        resumeExtra,
        thinning: 1,
        burnIn: 0,
        logScaleBound: 0.1,
        skipSampledHistoriesStorage: true,
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        onProposal: (_a: any, _b: any, _iter: number, moveType: string, accepted: boolean, _c: any, _d: any, logHR?: number) => {
          rec.push({ moveType, logHR: logHR ?? -Infinity, accepted });
        },
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
      } as any);
      expect(rec.length).toBe(N);

      const { q, pi } = qFlatAndPi(rm);
      const out = JSON.parse(mod.engine_move_chain!(serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N, 1, 1, 0.1, 0, 0, 0, 0, 0, 0, 0, 0, 0.5, 0, 2, Infinity, Infinity, 0, 4, 1, 0, 0, 0, true, subModelJson, '', '', new Uint32Array(0), new Uint32Array(0), '', false, '', '', '', '', '', '', '', '', '', '', '', Infinity, false, 0, false, '', '', '')) as {
        trace: { move_type: number; log_hr: number; accepted: boolean }[];
        final_branch_lengths: [number, number, number][];
        final_sub_mix: [number, number];
      };
      expect(out.trace.length).toBe(N);

      // move_type 0→treeScale, 1→branchSlide, 12/13→'termOperator' (the runner lumps term-ops).
      const mtName = (t: number) => (t === 0 ? 'treeScale' : t === 1 ? 'branchSlide' : 'termOperator');
      let maxHR = 0, mtMismatch = 0, accMismatch = 0, nTS = 0, nBS = 0, nPInv = 0, nAlpha = 0, nAcc = 0;
      for (let i = 0; i < N; i++) {
        if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
        if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
        maxHR = Math.max(maxHR, Math.abs(out.trace[i].log_hr - rec[i].logHR));
        if (out.trace[i].move_type === 0) nTS++;
        else if (out.trace[i].move_type === 1) nBS++;
        else if (out.trace[i].move_type === 12) nPInv++;
        else if (out.trace[i].move_type === 13) nAlpha++;
        if (out.trace[i].accepted) nAcc++;
      }
      // final (p_inv, α) vs the runner's rates.invariantFraction / rates.gammaAlpha slots.
      const tsPInv = (result.finalExtra.get('rates.invariantFraction')!.value as number[])[0];
      const tsAlpha = (result.finalExtra.get('rates.gammaAlpha')!.value as number[])[0];
      const maxMix = Math.max(Math.abs(out.final_sub_mix[0] - tsPInv), Math.abs(out.final_sub_mix[1] - tsAlpha));
      // final branch lengths vs the runner.
      const tsFinalBL = [...result.finalHistory.tree]
        .map((bk) => { const [a, b] = parseBranch(bk); return [a, b, result.finalHistory.branchLength.get(bk)!] as [number, number, number]; })
        .sort((x, y) => (x[0] - y[0]) || (x[1] - y[1]));
      let maxBL = 0;
      for (let i = 0; i < tsFinalBL.length; i++) maxBL = Math.max(maxBL, Math.abs(out.final_branch_lengths[i][2] - tsFinalBL[i][2]));

      // eslint-disable-next-line no-console
      console.log(`[engine-subparam ${cse.name}] N=${N} treeScale=${nTS} branchSlide=${nBS} pInv=${nPInv} alpha=${nAlpha} accepted=${nAcc} ` +
        `mtMismatch=${mtMismatch} accMismatch=${accMismatch} maxHRΔ=${maxHR.toExponential(2)} maxMixΔ=${maxMix.toExponential(2)} maxBLΔ=${maxBL.toExponential(2)} ` +
        `TS[p_inv,α]=[${tsPInv.toFixed(4)},${tsAlpha.toFixed(4)}]`);
      expect(mtMismatch).toBe(0);         // the rng stream stays synced ⇒ selection is bit-identical
      expect(accMismatch).toBe(0);        // every accept decision matches the runner
      expect(maxHR).toBeLessThan(1e-9);   // per-move logHR (Jacobian + mixture-logSub + prior delta) matches
      expect(maxMix).toBeLessThan(1e-9);  // final sampled (p_inv, α) matches
      expect(maxBL).toBeLessThan(1e-9);   // final branch lengths match
      expect(nPInv).toBeGreaterThan(0);   // pInvSlide fired
      expect(nAlpha).toBeGreaterThan(0);  // alphaSlide fired
      expect(nTS).toBeGreaterThan(0);
      expect(nBS).toBeGreaterThan(0);
      // the sampler actually moved (p_inv, α) off the fixed start (not a vacuous match).
      const moved = Math.abs(tsPInv - P_INV) + Math.abs(tsAlpha - ALPHA);
      expect(moved).toBeGreaterThan(1e-6);
    });
  }
});

// §87 AUDIT-FIX — the selectMove term-op POOL order must be the CLI priorTerms registration order
// (gtr → gamma → invariable → indel), NOT the historical port order (indel → pInv → alpha → gtr).  These
// gates co-activate a substitution-parameter family {gtr | +Γ | +I} WITH indel — the reorder moved all
// three BEFORE indel, which §1b/2b (gamma-vs-invariable only) does not exercise.  Pre-reorder these
// diverged (different op selected per RNG draw ⇒ full chain divergence); post-reorder 0.00e+0.
describe('§87 audit-fix — GTR freqBlockGibbs + --sample-indel (CLI order [gtr, indel]) == runMCMC', () => {
  const mod = getWasmModuleSync() as unknown as { engine_move_chain?: (...a: unknown[]) => string } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const SEED = 44441, N = 120, H = 1, FREQ_K = 4, FREQ_S = 8, EXCH_K = 4, A_PI = 1, A_RHO = 1, B_RHO = 1;
  for (const cse of CASES) {
    test(`${cse.name}: GTR freq + indel chain (treeScale+branchSlide+freqBlockGibbs+indel κ/rate/r) matches runMCMC`, async () => {
      const h0 = cse.hist();
      const rm = cse.rm();
      const k = rm.getSize();
      const nexch = (k * (k - 1)) / 2;
      const exch = Array.from({ length: nexch }, (_, i) => 1 + ((i * 5) % 9) * 0.3);
      const raw = Array.from({ length: k }, (_, i) => 1 + ((i * 3) % 7) * 0.4);
      const fs = raw.reduce((a, b) => a + b, 0);
      const freq = raw.map((v) => v / fs);
      const base: TKF92Params = { sub: rm, indel: INDEL };
      const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
      const result = await runMCMC(h0, {
        seed: SEED, numIterations: N, params: base,
        moveWeights: { treeScale: 1, branchSlide: 1 },
        // CLI order: gtr(589) BEFORE indel(624).
        priorTerms: [
          gtrBlockGibbsPrior(base, { init: { exchangeabilities: exch, frequencies: freq }, normalize: true, freqWeight: 1, exchWeight: 0, aPi: A_PI, aRho: A_RHO, bRho: B_RHO, freqBlockSize: FREQ_K, freqConc: FREQ_S, blockSize: EXCH_K }),
          indelRatesPrior({ init: { lambda: INDEL.lambda, mu: INDEL.mu, r: INDEL.r }, lambdaPriorRate: H }),
        ],
        thinning: 1, burnIn: 0, logScaleBound: 0.1, skipSampledHistoriesStorage: true,
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        onProposal: (_a: any, _b: any, _i: number, mt: string, acc: boolean, _c: any, _d: any, logHR?: number) => { rec.push({ moveType: mt, logHR: logHR ?? -Infinity, accepted: acc }); },
      } as any);
      expect(rec.length).toBe(N);
      const gtrModelJson = JSON.stringify({ exch, freq, normalize: true, w_freq: 1, freq_k: FREQ_K, freq_s: FREQ_S, a_pi: A_PI, w_exch: 0, exch_k: EXCH_K, a_rho: A_RHO, b_rho: B_RHO });
      const { q, pi } = qFlatAndPi(rm);
      // gtrModelJson is the 2nd model JSON; indelH=H, wKappa=wRate=wR=1 (indel sampling ON).
      const out = JSON.parse(mod.engine_move_chain!(serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N, 1, 1, 0.1, 0, H, 1, 1, 1, 0, 0, 0, 0.5, 0, 2, Infinity, Infinity, 0, 4, 1, 0, 0, 0, true, '', gtrModelJson, '', new Uint32Array(0), new Uint32Array(0), '', false, '', '', '', '', '', '', '', '', '', '', '', Infinity, false, 0, false, '', '', '')) as {
        trace: { move_type: number; log_hr: number; accepted: boolean }[];
        final_branch_lengths: [number, number, number][];
        final_gtr: [number[], number[]] | null;
        final_indel_rates: [number, number, number];
      };
      const mtName = (t: number) => (t === 0 ? 'treeScale' : t === 1 ? 'branchSlide' : 'termOperator');
      let maxHR = 0, mtMismatch = 0, accMismatch = 0, nFreq = 0, nIndel = 0;
      for (let i = 0; i < N; i++) {
        if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
        if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
        maxHR = Math.max(maxHR, Math.abs(out.trace[i].log_hr - rec[i].logHR));
        const mt = out.trace[i].move_type;
        if (mt === 15) nFreq++; else if (mt >= 2 && mt <= 4) nIndel++;
      }
      const tsFreq = result.finalExtra.get('gtr.frequencies')!.value as number[];
      let maxFreq = 0; for (let i = 0; i < k; i++) maxFreq = Math.max(maxFreq, Math.abs(out.final_gtr![1][i] - tsFreq[i]));
      const tsRates = result.finalExtra.get('indel.rates')!.value as number[];
      const maxIndel = Math.max(Math.abs(out.final_indel_rates[0] - tsRates[0]), Math.abs(out.final_indel_rates[1] - tsRates[1]), Math.abs(out.final_indel_rates[2] - tsRates[2]));
      // eslint-disable-next-line no-console
      console.log(`[gtr+indel ${cse.name}] N=${N} freq=${nFreq} indel=${nIndel} mtMis=${mtMismatch} accMis=${accMismatch} maxHRΔ=${maxHR.toExponential(2)} maxFreqΔ=${maxFreq.toExponential(2)} maxIndelΔ=${maxIndel.toExponential(2)}`);
      expect(mtMismatch).toBe(0);
      expect(accMismatch).toBe(0);
      expect(maxHR).toBe(0);     // gtr-before-indel selection order now matches CLI
      expect(maxFreq).toBe(0);
      expect(maxIndel).toBe(0);
      expect(nFreq).toBeGreaterThan(0); expect(nIndel).toBeGreaterThan(0);
    });
  }
});

describe('§87 audit-fix — +I+Γ (αSlide + pInvSlide) + --sample-indel (CLI order [gamma, invariable, indel]) == runMCMC', () => {
  const mod = getWasmModuleSync() as unknown as { engine_move_chain?: (...a: unknown[]) => string } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const SEED = 55551, N = 120, H = 1, P_INV = 0.2, ALPHA = 0.5, K = 4, P_SIGMA = 0.5, A_SIGMA = 0.3;
  const subModelJson = JSON.stringify({
    p_inv: P_INV, gamma_alpha: ALPHA, gamma_k: K,
    has_invariable: true, w_pinv: 1, p_inv_sigma: P_SIGMA, beta_a: 1, beta_b: 1,
    has_gamma: true, w_alpha: 1, alpha_sigma: A_SIGMA, alpha_prior_rate: 1,
  });
  for (const cse of CASES) {
    test(`${cse.name}: +I+Γ + indel chain (treeScale+branchSlide+alphaSlide+pInvSlide+indel) matches runMCMC`, async () => {
      const h0 = cse.hist();
      const rm = cse.rm();
      const params: TKF92Params = { sub: rm, indel: INDEL };
      const resumeExtra = new Map<string, StateSlot>([
        ['rates.invariantFraction', { kind: 'RealArray', value: [P_INV] }],
        ['rates.gammaAlpha', { kind: 'RealArray', value: [ALPHA] }],
        ['rates.gammaK', { kind: 'RealArray', value: [K] }],
      ]);
      const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
      const result = await runMCMC(h0, {
        seed: SEED, numIterations: N, params,
        moveWeights: { treeScale: 1, branchSlide: 1 },
        // CLI order: gamma(595) → invariable(600) → indel(624).
        priorTerms: [
          gammaIidRateMixture({ K, alphaSlideSigma: A_SIGMA }),
          invariableSitesPrior({ pInvSlideSigma: P_SIGMA }),
          indelRatesPrior({ init: { lambda: INDEL.lambda, mu: INDEL.mu, r: INDEL.r }, lambdaPriorRate: H }),
        ],
        resumeExtra, thinning: 1, burnIn: 0, logScaleBound: 0.1, skipSampledHistoriesStorage: true,
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        onProposal: (_a: any, _b: any, _i: number, mt: string, acc: boolean, _c: any, _d: any, logHR?: number) => { rec.push({ moveType: mt, logHR: logHR ?? -Infinity, accepted: acc }); },
      } as any);
      expect(rec.length).toBe(N);
      const { q, pi } = qFlatAndPi(rm);
      // subModelJson is the 1st model JSON; indelH=H, wKappa=wRate=wR=1.
      const out = JSON.parse(mod.engine_move_chain!(serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N, 1, 1, 0.1, 0, H, 1, 1, 1, 0, 0, 0, 0.5, 0, 2, Infinity, Infinity, 0, 4, 1, 0, 0, 0, true, subModelJson, '', '', new Uint32Array(0), new Uint32Array(0), '', false, '', '', '', '', '', '', '', '', '', '', '', Infinity, false, 0, false, '', '', '')) as {
        trace: { move_type: number; log_hr: number; accepted: boolean }[];
        final_branch_lengths: [number, number, number][];
        final_sub_mix: [number, number];
        final_indel_rates: [number, number, number];
      };
      const mtName = (t: number) => (t === 0 ? 'treeScale' : t === 1 ? 'branchSlide' : 'termOperator');
      let maxHR = 0, mtMismatch = 0, accMismatch = 0, nAlpha = 0, nPinv = 0, nIndel = 0;
      for (let i = 0; i < N; i++) {
        if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
        if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
        maxHR = Math.max(maxHR, Math.abs(out.trace[i].log_hr - rec[i].logHR));
        const mt = out.trace[i].move_type;
        if (mt === 13) nAlpha++; else if (mt === 12) nPinv++; else if (mt >= 2 && mt <= 4) nIndel++;
      }
      const tsPinv = (result.finalExtra.get('rates.invariantFraction')!.value as number[])[0];
      const tsAlpha = (result.finalExtra.get('rates.gammaAlpha')!.value as number[])[0];
      const maxMix = Math.max(Math.abs(out.final_sub_mix[0] - tsPinv), Math.abs(out.final_sub_mix[1] - tsAlpha));
      const tsRates = result.finalExtra.get('indel.rates')!.value as number[];
      const maxIndel = Math.max(Math.abs(out.final_indel_rates[0] - tsRates[0]), Math.abs(out.final_indel_rates[1] - tsRates[1]), Math.abs(out.final_indel_rates[2] - tsRates[2]));
      // eslint-disable-next-line no-console
      console.log(`[+I+Γ+indel ${cse.name}] N=${N} alpha=${nAlpha} pInv=${nPinv} indel=${nIndel} mtMis=${mtMismatch} accMis=${accMismatch} maxHRΔ=${maxHR.toExponential(2)} maxMixΔ=${maxMix.toExponential(2)} maxIndelΔ=${maxIndel.toExponential(2)}`);
      expect(mtMismatch).toBe(0);
      expect(accMismatch).toBe(0);
      expect(maxHR).toBe(0);     // gamma→invariable→indel selection order matches CLI (3-family boundary)
      expect(maxMix).toBe(0);
      expect(maxIndel).toBe(0);
      expect(nAlpha).toBeGreaterThan(0); expect(nPinv).toBeGreaterThan(0); expect(nIndel).toBeGreaterThan(0);
    });
  }
});

// P2 (GTR foundation) — the three net-new numeric pieces the Holmes-Rubin GTR block-Gibbs move
// is built from, each validated in ISOLATION vs its TS reference (the de-risking pattern used for
// the +I/+Γ likelihood before wiring the move): (1) `build_gtr_q` (the GTR generator from
// exch+freq), (2) `sample_dirichlet` (the Marsaglia-Tsang→Dirichlet draw the frequency move draws
// through — the exact MT19937 rng convention), (3) the engine-side Holmes-Rubin E-step packing
// (the expected sufficient stats the block conditionals read).
describe('P2 (GTR foundation) — build_gtr_q / sample_dirichlet / Holmes-Rubin E-step == TS', () => {
  const mod = getWasmModuleSync() as unknown as {
    engine_build_gtr_q?: (exch: Float64Array, freq: Float64Array, normalize: boolean) => Float64Array;
    engine_sample_dirichlet?: (alpha: Float64Array, seed: number) => Float64Array;
    engine_sample_gamma_block?: (shape: number, rate: number, seed: number, n: number) => Float64Array;
    engine_holmes_rubin_estep_flat?: (j: string, q: Float64Array, pi: Float64Array) => Float64Array;
  } | null;
  if (!mod || typeof mod.engine_build_gtr_q !== 'function' || typeof mod.engine_holmes_rubin_estep_flat !== 'function') {
    test.skip('WASM GTR-foundation exports unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  // A deterministic exchangeability vector (length k(k-1)/2) + frequency simplex for a fixture.
  const gtrParams = (rm: DenseRateMatrix) => {
    const k = rm.getSize();
    const numExch = (k * (k - 1)) / 2;
    const exch = Array.from({ length: numExch }, (_, i) => 0.4 + ((i * 7) % 11) * 0.21); // varied, all > 0
    // a valid simplex: perturb the base eqm, renormalise.
    const base = rm.getEqmProbs();
    const raw = base.map((p, i) => Math.max(1e-6, p * (0.7 + ((i * 3) % 5) * 0.15)));
    const s = raw.reduce((a, b) => a + b, 0);
    const freq = raw.map((v) => v / s);
    return { k, exch, freq };
  };

  for (const cse of CASES) {
    test(`${cse.name}: build_gtr_q matches TS buildGtrRateMatrix (normalize on+off)`, () => {
      const rm = cse.rm();
      const { exch, freq } = gtrParams(rm);
      for (const normalize of [false, true]) {
        const engineQ = Array.from(mod.engine_build_gtr_q!(Float64Array.from(exch), Float64Array.from(freq), normalize));
        const tsQ = buildGtrRateMatrix(exch, freq, rm, normalize).getMatrix();
        const k = freq.length;
        let maxD = 0;
        for (let i = 0; i < k; i++) for (let j = 0; j < k; j++) maxD = Math.max(maxD, Math.abs(engineQ[i * k + j] - (tsQ.get([i, j]) as number)));
        // eslint-disable-next-line no-console
        console.log(`[gtr-buildq ${cse.name}] normalize=${normalize} maxΔ=${maxD.toExponential(2)}`);
        expect(maxD).toBe(0); // byte-identical (deterministic construction)
      }
    });
  }

  test('sample_dirichlet matches TS sampleDirichlet (exact MT19937 draw, boost path α<1)', () => {
    if (typeof mod.engine_sample_dirichlet !== 'function') { expect(true).toBe(true); return; }
    // α mixes >1 and <1 components to exercise the Marsaglia-Tsang boost branch (shape<1 recursion).
    const alpha = [2.5, 1.0, 0.5, 3.0, 0.8];
    for (const seed of [1, 12345, 987654]) {
      const engineDraw = Array.from(mod.engine_sample_dirichlet!(Float64Array.from(alpha), seed));
      const tsDraw = sampleDirichlet(alpha, mersenneTwisterRNG(seed));
      let maxD = 0;
      for (let i = 0; i < alpha.length; i++) maxD = Math.max(maxD, Math.abs(engineDraw[i] - tsDraw[i]));
      // eslint-disable-next-line no-console
      console.log(`[gtr-dirichlet seed=${seed}] maxΔ=${maxD.toExponential(2)} sum=${engineDraw.reduce((a, b) => a + b, 0).toFixed(6)}`);
      expect(maxD).toBe(0); // byte-identical (same MT19937 + same libm transcendentals)
    }
  });

  test('sample_gamma_block matches TS block-gibbs sampleGamma (unclamped; exch move sampler)', () => {
    if (typeof mod.engine_sample_gamma_block !== 'function') { expect(true).toBe(true); return; }
    // (shape, rate) pairs incl. the shape<1 boost branch; the exch conditional has shape ≥ a_ρ ≥ 1
    // but validate the boost path too for completeness.
    for (const [sh, rt] of [[2.5, 1.0], [0.7, 2.0], [5.0, 0.3], [1.0, 1.0], [0.4, 3.5]] as [number, number][]) {
      for (const seed of [1, 777, 424242]) {
        const engineDraws = Array.from(mod.engine_sample_gamma_block!(sh, rt, seed, 20));
        const rng = mersenneTwisterRNG(seed);
        let maxD = 0;
        for (let i = 0; i < 20; i++) maxD = Math.max(maxD, Math.abs(engineDraws[i] - sampleGamma(sh, rt, rng)));
        // eslint-disable-next-line no-console
        console.log(`[gtr-gamma-block sh=${sh} rt=${rt} seed=${seed}] maxΔ=${maxD.toExponential(2)}`);
        expect(maxD).toBe(0); // byte-identical
      }
    }
  });

  for (const cse of CASES) {
    test(`${cse.name}: Holmes-Rubin E-step (Ti/rootOcc/Nij) matches TS holmesRubinEStepAuto`, () => {
      const h = cse.hist();
      const rm = cse.rm();
      const { k, exch, freq } = gtrParams(rm);
      const Q = buildGtrRateMatrix(exch, freq, rm, true);   // unit-normalised GTR generator
      const q = new Float64Array(k * k);
      const M = Q.getMatrix();
      for (let i = 0; i < k; i++) for (let j = 0; j < k; j++) q[i * k + j] = M.get([i, j]) as number;
      const pi = Float64Array.from(Q.getEqmProbs());
      const flat = Array.from(mod.engine_holmes_rubin_estep_flat!(serializeHistory(h), q, pi));
      const ts = holmesRubinEStepAuto(h, Q);
      // flat = [Ti(k) ‖ rootOcc(k) ‖ Nij(k*k)].
      let maxTi = 0, maxRoot = 0, maxNij = 0;
      for (let i = 0; i < k; i++) maxTi = Math.max(maxTi, Math.abs(flat[i] - ts.Ti[i]));
      for (let i = 0; i < k; i++) maxRoot = Math.max(maxRoot, Math.abs(flat[k + i] - ts.rootOcc[i]));
      for (let i = 0; i < k; i++) for (let j = 0; j < k; j++) maxNij = Math.max(maxNij, Math.abs(flat[2 * k + i * k + j] - ts.Nij[i][j]));
      // eslint-disable-next-line no-console
      console.log(`[gtr-estep ${cse.name}] maxTiΔ=${maxTi.toExponential(2)} maxRootΔ=${maxRoot.toExponential(2)} maxNijΔ=${maxNij.toExponential(2)}`);
      expect(maxTi).toBe(0);   // same wasm holmes_rubin_estep + identical CSR packing ⇒ byte-identical
      expect(maxRoot).toBe(0);
      expect(maxNij).toBe(0);
    });
  }
});

// P2 (GTR freqBlockGibbs) — the Rust engine SAMPLES the GTR equilibrium frequencies (the CLI-default
// GTR move, weight 1).  A TERM operator (from gtrBlockGibbsPrior): the uniformization sub-simplex
// Dirichlet block resample, whose accept recomputes the augmented logSub under the REBUILT generator
// Q' = buildGtrRateMatrix(exch, freq', normalize) + the Dirichlet(a_π) freq prior, with the
// reverse-E-step-firewall Hastings.  A GTR chain OWNS the generator (the resident q/pi are DERIVED
// from exch/freq, rebuilt on accept).  N=120 > 99 ⇒ the freq S/K burn-in adaptation FIRES once at iter
// 99 (the isFirstPostBurnIn finalise, burnIn=0) — the S-target-acceptance adapt is exercised, so this
// also validates the ported adaptation (like the indel σ).  The Rust chain must reproduce runMCMC
// (treeScale+branchSlide+freqBlockGibbs) AND move the frequencies off the fixed start.
describe('P2 (GTR freqBlockGibbs) — Rust engine GTR frequency sampling == real runMCMC', () => {
  const mod = getWasmModuleSync() as unknown as {
    engine_move_chain?: (j: string, q: Float64Array, pi: Float64Array, l: number, m: number, r: number, seed: number, n: number, wts: number, wbs: number, bound: number, blPrior: number, indelH: number, wKappa: number, wRate: number, wR: number, wAlignBranch: number, wAlignNode: number, wAlignSubtree: number, subtreeExpansionProb: number, wPruneGraft: number, maxRatio: number, maxSeqLen: number, maxBranchLen: number, wReattach: number, reattachK: number, pendantSigma: number, attachBeta: number, wNni: number, wNnia: number, realignOnlyWhenNecessary: boolean, subModelJson: string, gtrModelJson: string, gy94ModelJson: string, obsOff: Uint32Array, obsFlat: Uint32Array, mode2Json: string, indelOff: boolean, mixfragJson: string, raserJson: string, mutselJson: string, siteOmegaJson: string, branchOmegaJson: string, branchSiteOmegaJson: string, mutselSitesJson: string, catJson: string, partitionJson: string, cmixtureJson: string, mixdomJson: string, bandWidth: number, minimalRealignEnvelope: boolean, minimalEnvFlankErode: number, localEnvelope: boolean, adaptJson: string, x5Json: string, traitJson: string) => string;
  } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const SEED = 5150;
  const N = 120; // > 99 ⇒ the freq S/K adaptation fires once at iter 99 (validated by bit-identity)
  const A_PI = 1, A_RHO = 1, B_RHO = 1;
  // FREQ_S is the WITHIN-block Dirichlet concentration.  The runner's default init (80) is designed to
  // be ADAPTED DOWN toward ~30% accept during burn-in; 80 is too tight and the move rejects ~100%
  // (bit-identical, but VACUOUS).  Use a looser 4 so the move actually accepts + moves the frequencies
  // — a non-vacuous parity check.  (The S adaptation at iter 99 still fires + is validated by parity.)
  const FREQ_K = 4, FREQ_S = 4, EXCH_K = 8;
  // deterministic exch (i<j lex) + a frequency simplex distinct from the start's likelihood optimum.
  const gtrInit = (rm: DenseRateMatrix) => {
    const k = rm.getSize();
    const numExch = (k * (k - 1)) / 2;
    const exch = Array.from({ length: numExch }, (_, i) => 0.5 + ((i * 5) % 9) * 0.2);
    const raw = Array.from({ length: k }, (_, i) => 1 + ((i * 3) % 7) * 0.4);
    const s = raw.reduce((a, b) => a + b, 0);
    const freq = raw.map((v) => v / s);
    return { k, exch, freq };
  };
  for (const cse of CASES) {
    test(`${cse.name}: ${N}-iter treeScale+branchSlide+freqBlockGibbs matches runMCMC`, async () => {
      const h0 = cse.hist();
      const rm = cse.rm();
      const { k, exch, freq } = gtrInit(rm);
      const base: TKF92Params = { sub: rm, indel: INDEL };

      const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
      const result = await runMCMC(h0, {
        seed: SEED,
        numIterations: N,
        params: base,
        moveWeights: { treeScale: 1, branchSlide: 1 },
        // gtr term: freq weight 1 (default), exch weight 0 (default); init sets the slots (no rng).
        priorTerms: [gtrBlockGibbsPrior(base, {
          init: { exchangeabilities: exch, frequencies: freq },
          normalize: true, freqWeight: 1, exchWeight: 0,
          aPi: A_PI, aRho: A_RHO, bRho: B_RHO, freqBlockSize: FREQ_K, freqConc: FREQ_S, blockSize: EXCH_K,
        })],
        thinning: 1,
        burnIn: 0,
        logScaleBound: 0.1,
        skipSampledHistoriesStorage: true,
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        onProposal: (_a: any, _b: any, _iter: number, moveType: string, accepted: boolean, _c: any, _d: any, logHR?: number) => {
          rec.push({ moveType, logHR: logHR ?? -Infinity, accepted });
        },
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
      } as any);
      expect(rec.length).toBe(N);

      const gtrModelJson = JSON.stringify({
        exch, freq, normalize: true,
        w_freq: 1, freq_k: FREQ_K, freq_s: FREQ_S, a_pi: A_PI,
        w_exch: 0, exch_k: EXCH_K, a_rho: A_RHO, b_rho: B_RHO,
      });
      const { q, pi } = qFlatAndPi(rm); // ignored by the engine under GTR (q/pi derived from exch/freq)
      const out = JSON.parse(mod.engine_move_chain!(serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N, 1, 1, 0.1, 0, 0, 0, 0, 0, 0, 0, 0, 0.5, 0, 2, Infinity, Infinity, 0, 4, 1, 0, 0, 0, true, '', gtrModelJson, '', new Uint32Array(0), new Uint32Array(0), '', false, '', '', '', '', '', '', '', '', '', '', '', Infinity, false, 0, false, '', '', '')) as {
        trace: { move_type: number; log_hr: number; accepted: boolean }[];
        final_branch_lengths: [number, number, number][];
        final_gtr: [number[], number[]] | null;
      };
      expect(out.trace.length).toBe(N);

      // move_type 0→treeScale, 1→branchSlide, 14/15→'termOperator' (exch/freq lumped).
      const mtName = (t: number) => (t === 0 ? 'treeScale' : t === 1 ? 'branchSlide' : 'termOperator');
      let maxHR = 0, mtMismatch = 0, accMismatch = 0, nTS = 0, nBS = 0, nFreq = 0, nAcc = 0;
      for (let i = 0; i < N; i++) {
        if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
        if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
        maxHR = Math.max(maxHR, Math.abs(out.trace[i].log_hr - rec[i].logHR));
        if (out.trace[i].move_type === 0) nTS++;
        else if (out.trace[i].move_type === 1) nBS++;
        else if (out.trace[i].move_type === 15) nFreq++;
        if (out.trace[i].accepted) nAcc++;
      }
      // final GTR frequencies vs the runner's gtr.frequencies slot.
      const tsFreq = result.finalExtra.get('gtr.frequencies')!.value as number[];
      let maxFreq = 0;
      for (let i = 0; i < k; i++) maxFreq = Math.max(maxFreq, Math.abs(out.final_gtr![1][i] - tsFreq[i]));
      const tsFinalBL = [...result.finalHistory.tree]
        .map((bk) => { const [a, b] = parseBranch(bk); return [a, b, result.finalHistory.branchLength.get(bk)!] as [number, number, number]; })
        .sort((x, y) => (x[0] - y[0]) || (x[1] - y[1]));
      let maxBL = 0;
      for (let i = 0; i < tsFinalBL.length; i++) maxBL = Math.max(maxBL, Math.abs(out.final_branch_lengths[i][2] - tsFinalBL[i][2]));

      // eslint-disable-next-line no-console
      console.log(`[engine-gtr-freq ${cse.name}] N=${N} treeScale=${nTS} branchSlide=${nBS} freq=${nFreq} accepted=${nAcc} ` +
        `mtMismatch=${mtMismatch} accMismatch=${accMismatch} maxHRΔ=${maxHR.toExponential(2)} maxFreqΔ=${maxFreq.toExponential(2)} maxBLΔ=${maxBL.toExponential(2)}`);
      expect(mtMismatch).toBe(0);         // the rng stream stays synced ⇒ selection is bit-identical
      expect(accMismatch).toBe(0);        // every accept decision matches the runner
      expect(maxHR).toBeLessThan(1e-9);   // per-move logHR (reverse-E-step firewall) matches
      expect(maxFreq).toBeLessThan(1e-9); // final sampled frequencies match
      expect(maxBL).toBeLessThan(1e-9);   // final branch lengths match
      expect(nFreq).toBeGreaterThan(0);   // freqBlockGibbs actually fired
      expect(nTS).toBeGreaterThan(0);
      expect(nBS).toBeGreaterThan(0);
      // the sampler actually moved the frequencies off the fixed start (not a vacuous match).
      let moved = 0;
      for (let i = 0; i < k; i++) moved += Math.abs(tsFreq[i] - freq[i]);
      expect(moved).toBeGreaterThan(1e-6);
    });
  }

  // GTR × alignBranch CO-SAMPLING — the review's scope-note: a GTR chain OWNS a SINGLE-class generator,
  // so an align move's emission profile (from the resident GTR Q) is the correct current generator (the
  // +I/+Γ mixture-augmented-profile gap does NOT apply to GTR).  Validate it — a real CLI combo
  // (`--gtr` with alignBranch on): the freq move rebuilds Q, a subsequent alignBranch uses the new Q.
  for (const cse of CASES) {
    test(`${cse.name}: ${N}-iter freqBlockGibbs + alignBranch co-sampling matches runMCMC (final MSA bit-identical)`, async () => {
      const h0 = cse.hist();
      const rm = cse.rm();
      const { exch, freq } = gtrInit(rm);
      const base: TKF92Params = { sub: rm, indel: INDEL };
      const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
      const result = await runMCMC(h0, {
        seed: SEED,
        numIterations: N,
        params: base,
        moveWeights: { treeScale: 1, branchSlide: 1, alignBranch: 1 },
        priorTerms: [gtrBlockGibbsPrior(base, {
          init: { exchangeabilities: exch, frequencies: freq },
          normalize: true, freqWeight: 1, exchWeight: 0,
          aPi: A_PI, aRho: A_RHO, bRho: B_RHO, freqBlockSize: FREQ_K, freqConc: FREQ_S, blockSize: EXCH_K,
        })],
        thinning: 1, burnIn: 0, logScaleBound: 0.1, skipSampledHistoriesStorage: true,
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        onProposal: (_a: any, _b: any, _iter: number, moveType: string, accepted: boolean, _c: any, _d: any, logHR?: number) => {
          rec.push({ moveType, logHR: logHR ?? -Infinity, accepted });
        },
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
      } as any);
      expect(rec.length).toBe(N);
      const gtrModelJson = JSON.stringify({ exch, freq, normalize: true, w_freq: 1, freq_k: FREQ_K, freq_s: FREQ_S, a_pi: A_PI, w_exch: 0, exch_k: EXCH_K, a_rho: A_RHO, b_rho: B_RHO });
      const { q, pi } = qFlatAndPi(rm);
      const out = JSON.parse(mod.engine_move_chain!(serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N, 1, 1, 0.1, 0, 0, 0, 0, 0, 1, 0, 0, 0.5, 0, 2, Infinity, Infinity, 0, 4, 1, 0, 0, 0, true, '', gtrModelJson, '', new Uint32Array(0), new Uint32Array(0), '', false, '', '', '', '', '', '', '', '', '', '', '', Infinity, false, 0, false, '', '', '')) as {
        trace: { move_type: number; log_hr: number; accepted: boolean }[];
        final_pairwise: [number, number, number[][]][];
        final_gtr: [number[], number[]] | null;
      };
      // move_type 0→treeScale, 1→branchSlide, 5→alignBranch, 15→termOperator(freq).
      const mtName = (t: number) => (t === 0 ? 'treeScale' : t === 1 ? 'branchSlide' : t === 5 ? 'alignBranch' : 'termOperator');
      let maxHR = 0, mtMismatch = 0, accMismatch = 0, nAB = 0, nFreq = 0, nAcc = 0;
      for (let i = 0; i < N; i++) {
        if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
        if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
        maxHR = Math.max(maxHR, Math.abs(out.trace[i].log_hr - rec[i].logHR));
        if (out.trace[i].move_type === 5) nAB++;
        else if (out.trace[i].move_type === 15) nFreq++;
        if (out.trace[i].accepted) nAcc++;
      }
      // final MSA (every branch's pairwise) vs the runner.
      let pwMismatch = 0;
      for (const [lo, hi, pairs] of out.final_pairwise) {
        const al = result.finalHistory.pairwise.get(lo, hi);
        const tsPairs = al ? al.getPairs() : [];
        if (tsPairs.length !== pairs.length || pairs.some((p, i) => p[0] !== tsPairs[i][0] || p[1] !== tsPairs[i][1])) pwMismatch++;
      }
      const tsFreq = result.finalExtra.get('gtr.frequencies')!.value as number[];
      let maxFreq = 0;
      for (let i = 0; i < freq.length; i++) maxFreq = Math.max(maxFreq, Math.abs(out.final_gtr![1][i] - tsFreq[i]));
      // eslint-disable-next-line no-console
      console.log(`[engine-gtr-align ${cse.name}] N=${N} alignBranch=${nAB} freq=${nFreq} accepted=${nAcc} mtMismatch=${mtMismatch} accMismatch=${accMismatch} maxHRΔ=${maxHR.toExponential(2)} pwMismatch=${pwMismatch} maxFreqΔ=${maxFreq.toExponential(2)}`);
      expect(mtMismatch).toBe(0);
      expect(accMismatch).toBe(0);
      expect(maxHR).toBeLessThan(1e-9);
      expect(pwMismatch).toBe(0);         // final MSA bit-identical (GTR Q drives the align profile correctly)
      expect(maxFreq).toBeLessThan(1e-9);
      expect(nAB).toBeGreaterThan(0);     // alignBranch fired
      expect(nFreq).toBeGreaterThan(0);   // freqBlockGibbs fired
    });
  }
});

// P2 (GTR exchBlockGibbs) — the Rust engine SAMPLES the GTR exchangeabilities (the opt-in GTR move,
// default weight 0).  A TERM operator (from gtrBlockGibbsPrior): the Gamma-conditional block resample
// `ρ_ij ~ Gamma(a_ρ+N_ij+N_ji, b_ρ+T_i π_j+T_j π_i)` (the UNCLAMPED Marsaglia-Tsang sampler), whose
// accept recomputes the logSub under Q' = buildGtrRateMatrix(exch', freq, normalize) + the Gamma(a_ρ,b_ρ)
// prior, reverse-E-step firewall.  N=120 > 99 ⇒ the exch K adaptation fires once at iter 99.  The Rust
// chain must reproduce runMCMC AND move the exchangeabilities off the fixed start.
describe('P2 (GTR exchBlockGibbs) — Rust engine GTR exchangeability sampling == real runMCMC', () => {
  const mod = getWasmModuleSync() as unknown as {
    engine_move_chain?: (j: string, q: Float64Array, pi: Float64Array, l: number, m: number, r: number, seed: number, n: number, wts: number, wbs: number, bound: number, blPrior: number, indelH: number, wKappa: number, wRate: number, wR: number, wAlignBranch: number, wAlignNode: number, wAlignSubtree: number, subtreeExpansionProb: number, wPruneGraft: number, maxRatio: number, maxSeqLen: number, maxBranchLen: number, wReattach: number, reattachK: number, pendantSigma: number, attachBeta: number, wNni: number, wNnia: number, realignOnlyWhenNecessary: boolean, subModelJson: string, gtrModelJson: string, gy94ModelJson: string, obsOff: Uint32Array, obsFlat: Uint32Array, mode2Json: string, indelOff: boolean, mixfragJson: string, raserJson: string, mutselJson: string, siteOmegaJson: string, branchOmegaJson: string, branchSiteOmegaJson: string, mutselSitesJson: string, catJson: string, partitionJson: string, cmixtureJson: string, mixdomJson: string, bandWidth: number, minimalRealignEnvelope: boolean, minimalEnvFlankErode: number, localEnvelope: boolean, adaptJson: string, x5Json: string, traitJson: string) => string;
  } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const SEED = 24601;
  const N = 120;
  const A_PI = 1, A_RHO = 1, B_RHO = 1;
  const FREQ_K = 4, FREQ_S = 4, EXCH_K = 8;
  const gtrInit = (rm: DenseRateMatrix) => {
    const k = rm.getSize();
    const numExch = (k * (k - 1)) / 2;
    const exch = Array.from({ length: numExch }, (_, i) => 0.5 + ((i * 5) % 9) * 0.2);
    const raw = Array.from({ length: k }, (_, i) => 1 + ((i * 3) % 7) * 0.4);
    const s = raw.reduce((a, b) => a + b, 0);
    const freq = raw.map((v) => v / s);
    return { k, numExch, exch, freq };
  };
  for (const cse of CASES) {
    test(`${cse.name}: ${N}-iter treeScale+branchSlide+exchBlockGibbs matches runMCMC`, async () => {
      const h0 = cse.hist();
      const rm = cse.rm();
      const { numExch, exch, freq } = gtrInit(rm);
      const base: TKF92Params = { sub: rm, indel: INDEL };

      const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
      const result = await runMCMC(h0, {
        seed: SEED,
        numIterations: N,
        params: base,
        moveWeights: { treeScale: 1, branchSlide: 1 },
        priorTerms: [gtrBlockGibbsPrior(base, {
          init: { exchangeabilities: exch, frequencies: freq },
          normalize: true, freqWeight: 0, exchWeight: 1,
          aPi: A_PI, aRho: A_RHO, bRho: B_RHO, freqBlockSize: FREQ_K, freqConc: FREQ_S, blockSize: EXCH_K,
        })],
        thinning: 1,
        burnIn: 0,
        logScaleBound: 0.1,
        skipSampledHistoriesStorage: true,
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        onProposal: (_a: any, _b: any, _iter: number, moveType: string, accepted: boolean, _c: any, _d: any, logHR?: number) => {
          rec.push({ moveType, logHR: logHR ?? -Infinity, accepted });
        },
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
      } as any);
      expect(rec.length).toBe(N);

      const gtrModelJson = JSON.stringify({
        exch, freq, normalize: true,
        w_freq: 0, freq_k: FREQ_K, freq_s: FREQ_S, a_pi: A_PI,
        w_exch: 1, exch_k: EXCH_K, a_rho: A_RHO, b_rho: B_RHO,
      });
      const { q, pi } = qFlatAndPi(rm);
      const out = JSON.parse(mod.engine_move_chain!(serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N, 1, 1, 0.1, 0, 0, 0, 0, 0, 0, 0, 0, 0.5, 0, 2, Infinity, Infinity, 0, 4, 1, 0, 0, 0, true, '', gtrModelJson, '', new Uint32Array(0), new Uint32Array(0), '', false, '', '', '', '', '', '', '', '', '', '', '', Infinity, false, 0, false, '', '', '')) as {
        trace: { move_type: number; log_hr: number; accepted: boolean }[];
        final_branch_lengths: [number, number, number][];
        final_gtr: [number[], number[]] | null;
      };
      expect(out.trace.length).toBe(N);

      const mtName = (t: number) => (t === 0 ? 'treeScale' : t === 1 ? 'branchSlide' : 'termOperator');
      let maxHR = 0, mtMismatch = 0, accMismatch = 0, nExch = 0, nAcc = 0;
      for (let i = 0; i < N; i++) {
        if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
        if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
        maxHR = Math.max(maxHR, Math.abs(out.trace[i].log_hr - rec[i].logHR));
        if (out.trace[i].move_type === 14) nExch++;
        if (out.trace[i].accepted) nAcc++;
      }
      const tsExch = result.finalExtra.get('gtr.exchangeabilities')!.value as number[];
      let maxExch = 0;
      for (let i = 0; i < numExch; i++) maxExch = Math.max(maxExch, Math.abs(out.final_gtr![0][i] - tsExch[i]));
      const tsFinalBL = [...result.finalHistory.tree]
        .map((bk) => { const [a, b] = parseBranch(bk); return [a, b, result.finalHistory.branchLength.get(bk)!] as [number, number, number]; })
        .sort((x, y) => (x[0] - y[0]) || (x[1] - y[1]));
      let maxBL = 0;
      for (let i = 0; i < tsFinalBL.length; i++) maxBL = Math.max(maxBL, Math.abs(out.final_branch_lengths[i][2] - tsFinalBL[i][2]));

      // eslint-disable-next-line no-console
      console.log(`[engine-gtr-exch ${cse.name}] N=${N} exch=${nExch} accepted=${nAcc} mtMismatch=${mtMismatch} accMismatch=${accMismatch} ` +
        `maxHRΔ=${maxHR.toExponential(2)} maxExchΔ=${maxExch.toExponential(2)} maxBLΔ=${maxBL.toExponential(2)}`);
      expect(mtMismatch).toBe(0);
      expect(accMismatch).toBe(0);
      expect(maxHR).toBeLessThan(1e-9);
      expect(maxExch).toBeLessThan(1e-9);
      expect(maxBL).toBeLessThan(1e-9);
      expect(nExch).toBeGreaterThan(0);
      // exchangeabilities moved off the fixed start (non-vacuous).
      let moved = 0;
      for (let i = 0; i < numExch; i++) moved += Math.abs(tsExch[i] - exch[i]);
      expect(moved).toBeGreaterThan(1e-6);
    });
  }
});

// P2 (GTR × +Γ/+I+Γ mixture) — the GTR block-Gibbs freq + exch moves under a rate MIXTURE
// (\secref{gtrmixgibbs}).  A GTR generator composed with +Γ/+I folds into a BLOCKY params.sub; the
// Holmes–Rubin E-step must POOL the per-class stats (N summed, T̃ rate-weighted, r summed) and the
// conditionals read the BASE Q/π.  Engine: hr_estep_gated → engine_holmes_rubin_estep_gtrmix when
// sub.mix is non-trivial.  Mixture FIXED (pInv/alpha weight 0) to isolate the GTR-mixture E-step;
// mix slots seeded via resumeExtra (no rng), gtr slots via the term's init (no rng) ⇒ streams synced.
// §89C AUDIT-FIX — the selectMove `total` NORMALIZER must EQUAL TS `totalWeight` bit-for-bit.  TS computes
// `totalWeight = <builtins left-fold> + wTermOps`, where `wTermOps = termOps.reduce((s,{weight}) => s+w, 0)`
// is a SEPARATE flat fold from 0 (mcmc-runner.ts:4205/4209).  The engine summed `total` by folding the
// term-ops INLINE into the builtin fold (`((B + t0) + t1) + …`) — a DIFFERENT f64 value than `B + (0 + t0 +
// t1 + …)` under FRACTIONAL effective weights (--class-weight-* / calibrate-weights) — plus a `w_bo * c_bo`
// branch-ω multiply where TS uses repeated adds, plus `(if cond {a+b})` sub-groupings TS's flat reduce lacks.
// Fix (#89C): build the `term_axes` pool FIRST, then `total = <builtins> + term_axes.sum()` (fold from 0.0)
// ⇒ structurally IDENTICAL to TS.  The divergence is a <1-ULP `total` mismatch ⇒ a ~1e-16-per-draw selection
// FLIP (`rng*total` landing in the ULP gap vs TS's `rng*totalWeight`) — real for exact ledger reproducibility
// over long runs, but a 120-draw chain cannot empirically trigger it, so this gate is a STRUCTURAL GUARD:
// it confirms fractional-weight bit-neutrality + pins the pool-sum structure against regression (the fix
// itself is correct-by-construction, `total` now == TS `totalWeight` by reading both).  5 fractional term-ops
// (gtr exch+freq, indel κ/rate/r); integer weights are grouping-invariant so every integer gate was silent.
describe('§89C audit-fix — fractional move weights × {gtr freq+exch, indel κ/rate/r} == runMCMC (total normalizer order)', () => {
  const mod = getWasmModuleSync() as unknown as { engine_move_chain?: (...a: unknown[]) => string } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const SEED = 626262, N = 120, FREQ_K = 4, FREQ_S = 8, EXCH_K = 4, A_PI = 1, A_RHO = 1, B_RHO = 1, H = 1;
  // FRACTIONAL weights: treeScale/branchSlide + gtr exch/freq + indel κ/rate/r — 5 fractional term-ops ⇒ the
  // left-associative `total` sum is order-sensitive (gtr-before-indel [CLI] vs indel-before-gtr [old]).
  const WTS = 2.5, WBS = 1.1, WFREQ = 1.5, WEXCH = 0.9, WK = 0.7, WRATE = 0.3, WR = 1.1;
  for (const cse of CASES) {
    test(`${cse.name}: fractional gtr+indel chain matches runMCMC (final exch/freq/indel + BL bit-identical)`, async () => {
      const h0 = cse.hist();
      const rm = cse.rm();
      const k = rm.getSize();
      const nexch = (k * (k - 1)) / 2;
      const exch = Array.from({ length: nexch }, (_, i) => 1 + ((i * 5) % 9) * 0.3);
      const raw = Array.from({ length: k }, (_, i) => 1 + ((i * 3) % 7) * 0.4);
      const fs = raw.reduce((a, b) => a + b, 0);
      const freq = raw.map((v) => v / fs);
      const base: TKF92Params = { sub: rm, indel: INDEL };
      const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
      const result = await runMCMC(h0, {
        seed: SEED, numIterations: N, params: base,
        moveWeights: { treeScale: WTS, branchSlide: WBS },
        // CLI order: gtr(589) BEFORE indel(624).  Fractional op weights on both families.
        priorTerms: [
          gtrBlockGibbsPrior(base, { init: { exchangeabilities: exch, frequencies: freq }, normalize: true, freqWeight: WFREQ, exchWeight: WEXCH, aPi: A_PI, aRho: A_RHO, bRho: B_RHO, freqBlockSize: FREQ_K, freqConc: FREQ_S, blockSize: EXCH_K }),
          indelRatesPrior({ init: { lambda: INDEL.lambda, mu: INDEL.mu, r: INDEL.r }, lambdaPriorRate: H, kappaWeight: WK, rateWeight: WRATE, rWeight: WR }),
        ],
        thinning: 1, burnIn: 0, logScaleBound: 0.1, skipSampledHistoriesStorage: true,
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        onProposal: (_a: any, _b: any, _i: number, mt: string, acc: boolean, _c: any, _d: any, logHR?: number) => { rec.push({ moveType: mt, logHR: logHR ?? -Infinity, accepted: acc }); },
      } as any);
      expect(rec.length).toBe(N);
      const gtrModelJson = JSON.stringify({ exch, freq, normalize: true, w_freq: WFREQ, freq_k: FREQ_K, freq_s: FREQ_S, a_pi: A_PI, w_exch: WEXCH, exch_k: EXCH_K, a_rho: A_RHO, b_rho: B_RHO });
      const { q, pi } = qFlatAndPi(rm);
      // wts=WTS, wbs=WBS, indelH=H, wKappa=WK, wRate=WRATE, wR=WR (all fractional); gtrModelJson 2nd model JSON.
      const out = JSON.parse(mod.engine_move_chain!(serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N, WTS, WBS, 0.1, 0, H, WK, WRATE, WR, 0, 0, 0, 0.5, 0, 2, Infinity, Infinity, 0, 4, 1, 0, 0, 0, true, '', gtrModelJson, '', new Uint32Array(0), new Uint32Array(0), '', false, '', '', '', '', '', '', '', '', '', '', '', Infinity, false, 0, false, '', '', '')) as {
        trace: { move_type: number; log_hr: number; accepted: boolean }[];
        final_branch_lengths: [number, number, number][];
        final_gtr: [number[], number[]] | null;
        final_indel_rates: [number, number, number];
      };
      const mtName = (t: number) => (t === 0 ? 'treeScale' : t === 1 ? 'branchSlide' : 'termOperator');
      let maxHR = 0, mtMismatch = 0, accMismatch = 0, nTS = 0, nFreq = 0, nIndel = 0;
      for (let i = 0; i < N; i++) {
        if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
        if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
        maxHR = Math.max(maxHR, Math.abs(out.trace[i].log_hr - rec[i].logHR));
        const mt = out.trace[i].move_type;
        if (mt === 0) nTS++; else if (mt === 15) nFreq++; else if (mt >= 2 && mt <= 4) nIndel++;
      }
      const tsFreq = result.finalExtra.get('gtr.frequencies')!.value as number[];
      let maxGtr = 0; for (let i = 0; i < k; i++) maxGtr = Math.max(maxGtr, Math.abs(out.final_gtr![1][i] - tsFreq[i]));
      const tsRates = result.finalExtra.get('indel.rates')!.value as number[];
      const maxIndel = Math.max(Math.abs(out.final_indel_rates[0] - tsRates[0]), Math.abs(out.final_indel_rates[1] - tsRates[1]), Math.abs(out.final_indel_rates[2] - tsRates[2]));
      const tsFinalBL = [...result.finalHistory.tree].map((bk) => { const [a, b] = parseBranch(bk); return [a, b, result.finalHistory.branchLength.get(bk)!] as [number, number, number]; }).sort((x, y) => (x[0] - y[0]) || (x[1] - y[1]));
      let maxBL = 0; const engBL = new Map(out.final_branch_lengths.map(([a, b, l]) => [makeBranchKey(a, b), l]));
      for (const [a, b, len] of tsFinalBL) { const e = engBL.get(makeBranchKey(a, b)); if (e !== undefined) maxBL = Math.max(maxBL, Math.abs(e - len)); }
      // eslint-disable-next-line no-console
      console.log(`[frac-wt ${cse.name}] N=${N} tS=${nTS} freq=${nFreq} indel=${nIndel} mtMis=${mtMismatch} accMis=${accMismatch} maxHRΔ=${maxHR.toExponential(2)} maxGtrΔ=${maxGtr.toExponential(2)} maxIndelΔ=${maxIndel.toExponential(2)} maxBLΔ=${maxBL.toExponential(2)}`);
      expect(mtMismatch).toBe(0);
      expect(accMismatch).toBe(0);
      expect(maxHR).toBe(0);     // total == TS totalWeight (builtins + term_axes.sum()) ⇒ fractional-weight chain bit-identical
      expect(maxGtr).toBe(0);
      expect(maxIndel).toBe(0);
      expect(maxBL).toBe(0);
      expect(nTS).toBeGreaterThan(0); expect(nFreq + nIndel).toBeGreaterThan(0);
    });
  }
});

// §89B AUDIT-FIX — the GTR exch/freq prior must be folded into the reattach/pruneGraft/nni K-trial WEIGHT.
// reattach_weight ADDS prior_prime/prior_hist into w/w_home; the (constant) GTR prior cancels in the ∝W
// SELECTION (logSumExp max-subtraction) but NOT in the accept log-ratio (gtr+a)−(gtr+b) ⇒ a ULP under --gtr
// (the prior-sum class of #83/#88). The 3 movers passed gtr=None to engine_prior; fixed by threading ga.
// GTR + reattachMtm is the production default — this is the first GTR×topology gate. Expects 0.00e+0.
describe('§89B audit-fix — GTR freq+exch block-Gibbs × topology {reattachMtm, pruneGraft, nni} == runMCMC (reattach-weight GTR prior)', () => {
  const mod = getWasmModuleSync() as unknown as { engine_move_chain?: (...a: unknown[]) => string } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const SEED = 303030, N = 100, FREQ_K = 4, FREQ_S = 8, EXCH_K = 4, A_PI = 1, A_RHO = 1, B_RHO = 1, STAR = 2;
  const VARIANTS: Array<{ label: string; topo: 'reattachMtm' | 'pruneGraft' | 'nni'; beta: number }> = [
    { label: 'reattachMtm uniform', topo: 'reattachMtm', beta: 0 },
    { label: 'reattachMtm likelihood β=1', topo: 'reattachMtm', beta: 1 },
    { label: 'pruneGraft', topo: 'pruneGraft', beta: 0 },
    { label: 'nni', topo: 'nni', beta: 0 },
  ];
  for (const V of VARIANTS) {
    for (const cse of CASES) {
      test(`${cse.name} [${V.label}]: GTR freq+exch + ${V.topo} chain matches runMCMC (final exch/freq + BL bit-identical)`, async () => {
        const h0 = cse.hist();
        const rm = cse.rm();
        const k = rm.getSize();
        const nexch = (k * (k - 1)) / 2;
        const exch = Array.from({ length: nexch }, (_, i) => 1 + ((i * 5) % 9) * 0.3);
        const raw = Array.from({ length: k }, (_, i) => 1 + ((i * 3) % 7) * 0.4);
        const fs = raw.reduce((a, b) => a + b, 0);
        const freq = raw.map((v) => v / fs);
        const base: TKF92Params = { sub: rm, indel: INDEL };
        const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
        const result = await runMCMC(h0, {
          seed: SEED, numIterations: N, params: base,
          moveWeights: { treeScale: 1, branchSlide: 1, [V.topo]: STAR } as Record<string, number>,
          reattachAttach: V.beta > 0 ? 'likelihood' : 'uniform',
          reattachAttachBeta: V.beta > 0 ? V.beta : undefined,
          priorTerms: [gtrBlockGibbsPrior(base, { init: { exchangeabilities: exch, frequencies: freq }, normalize: true, freqWeight: 1, exchWeight: 1, aPi: A_PI, aRho: A_RHO, bRho: B_RHO, freqBlockSize: FREQ_K, freqConc: FREQ_S, blockSize: EXCH_K })],
          bandWidth: Infinity, maxInternalSeqLenRatio: 2,
          thinning: 1, burnIn: 0, logScaleBound: 0.1, skipSampledHistoriesStorage: true,
          // eslint-disable-next-line @typescript-eslint/no-explicit-any
          onProposal: (_a: any, _b: any, _i: number, mt: string, acc: boolean, _c: any, _d: any, logHR?: number) => { rec.push({ moveType: mt, logHR: logHR ?? -Infinity, accepted: acc }); },
        } as any);
        expect(rec.length).toBe(N);
        const gtrModelJson = JSON.stringify({ exch, freq, normalize: true, w_freq: 1, freq_k: FREQ_K, freq_s: FREQ_S, a_pi: A_PI, w_exch: 1, exch_k: EXCH_K, a_rho: A_RHO, b_rho: B_RHO });
        const { q, pi } = qFlatAndPi(rm);
        const wPruneGraft = V.topo === 'pruneGraft' ? STAR : 0;
        const wReattach = V.topo === 'reattachMtm' ? STAR : 0;
        const wNni = V.topo === 'nni' ? STAR : 0;
        const out = JSON.parse(mod.engine_move_chain!(serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N,
          1, 1, 0.1, 0, 0, 0, 0, 0, 0, 0, 0, 0.5, wPruneGraft, 2, Infinity, Infinity, wReattach, 4, 1, V.beta, wNni, 0, true,
          '', gtrModelJson, '', new Uint32Array(0), new Uint32Array(0), '', false, '', '', '', '', '', '', '', '', '', '', '', Infinity, false, 0, false, '', '', '')) as {
          trace: { move_type: number; log_hr: number; accepted: boolean }[];
          final_branch_lengths: [number, number, number][];
          final_gtr: [number[], number[]] | null;
        };
        const code = V.topo === 'reattachMtm' ? 9 : V.topo === 'pruneGraft' ? 8 : 10;
        const mtName = (t: number) => (t === 0 ? 'treeScale' : t === 1 ? 'branchSlide' : t === code ? V.topo : 'termOperator');
        let maxHR = 0, mtMismatch = 0, accMismatch = 0, nTopo = 0, nTopoAcc = 0;
        for (let i = 0; i < N; i++) {
          if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
          if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
          if (Number.isFinite(out.trace[i].log_hr) && Number.isFinite(rec[i].logHR)) maxHR = Math.max(maxHR, Math.abs(out.trace[i].log_hr - rec[i].logHR));
          else if (Number.isFinite(out.trace[i].log_hr) !== Number.isFinite(rec[i].logHR)) accMismatch++;
          if (out.trace[i].move_type === code) { nTopo++; if (out.trace[i].accepted) nTopoAcc++; }
        }
        const tsFreq = result.finalExtra.get('gtr.frequencies')!.value as number[];
        const tsExch = result.finalExtra.get('gtr.exchangeabilities')!.value as number[];
        let maxGtr = 0;
        for (let i = 0; i < k; i++) maxGtr = Math.max(maxGtr, Math.abs(out.final_gtr![1][i] - tsFreq[i]));
        for (let i = 0; i < nexch; i++) maxGtr = Math.max(maxGtr, Math.abs(out.final_gtr![0][i] - tsExch[i]));
        const tsFinalBL = [...result.finalHistory.tree].map((bk) => { const [a, b] = parseBranch(bk); return [a, b, result.finalHistory.branchLength.get(bk)!] as [number, number, number]; }).sort((x, y) => (x[0] - y[0]) || (x[1] - y[1]));
        let maxBL = 0;
        const engBL = new Map(out.final_branch_lengths.map(([a, b, l]) => [makeBranchKey(a, b), l]));
        for (const [a, b, len] of tsFinalBL) { const e = engBL.get(makeBranchKey(a, b)); if (e !== undefined) maxBL = Math.max(maxBL, Math.abs(e - len)); }
        // eslint-disable-next-line no-console
        console.log(`[gtr×topo ${cse.name} ${V.label}] N=${N} ${V.topo}=${nTopo}/${nTopoAcc} mtMis=${mtMismatch} accMis=${accMismatch} maxHRΔ=${maxHR.toExponential(2)} maxGtrΔ=${maxGtr.toExponential(2)} maxBLΔ=${maxBL.toExponential(2)}`);
        expect(mtMismatch).toBe(0);
        expect(accMismatch).toBe(0);
        expect(maxHR).toBe(0);     // reattach weight now folds the GTR prior ⇒ accept bit-identical
        expect(maxGtr).toBe(0);
        expect(maxBL).toBe(0);
        expect(nTopo).toBeGreaterThan(0);
      });
    }
  }
});

describe('P2 (GTR × mixture) — GTR freq+exch block-Gibbs under +Γ / +I+Γ == real runMCMC', () => {
  const mod = getWasmModuleSync() as unknown as { engine_move_chain?: (...a: unknown[]) => string } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const SEED = 33127, N = 120, ALPHA = 0.5, K = 4, P_INV = 0.2;
  const A_PI = 1, A_RHO = 1, B_RHO = 1, FREQ_K = 4, FREQ_S = 4, EXCH_K = 8;
  const gtrInit = (rm: DenseRateMatrix) => {
    const k = rm.getSize();
    const numExch = (k * (k - 1)) / 2;
    const exch = Array.from({ length: numExch }, (_, i) => 0.5 + ((i * 5) % 9) * 0.2);
    const raw = Array.from({ length: k }, (_, i) => 1 + ((i * 3) % 7) * 0.4);
    const s = raw.reduce((a, b) => a + b, 0);
    return { k, exch, freq: raw.map((v) => v / s) };
  };
  const MIXES: Array<{ tag: string; pInv: number }> = [{ tag: '+Γ', pInv: 0 }, { tag: '+I+Γ', pInv: P_INV }];
  for (const mix of MIXES) {
    for (const cse of CASES) {
      test(`${cse.name} × ${mix.tag}: ${N}-iter treeScale+branchSlide+exch+freq block-Gibbs matches runMCMC`, async () => {
        const h0 = cse.hist();
        const rm = cse.rm();
        const { k, exch, freq } = gtrInit(rm);
        const base: TKF92Params = { sub: rm, indel: INDEL };
        const resumeExtra = new Map<string, StateSlot>([
          ['rates.gammaAlpha', { kind: 'RealArray', value: [ALPHA] }],
          ['rates.gammaK', { kind: 'RealArray', value: [K] }],
        ]);
        if (mix.pInv > 0) resumeExtra.set('rates.invariantFraction', { kind: 'RealArray', value: [mix.pInv] });
        // priorTerms in the CLI `priorTerms` REGISTRATION order (run-analysis.ts: gtr → gamma(α) →
        // invariable(β)), matching the engine's CLI-ordered `engine_prior` fold (task #83).  This is
        // the GTR+I+G 3-substitution-family case where the sum GROUPING is bit-visible: engine (gtr+α)+β
        // must equal TS's sumPrior left-fold over [gtr, gamma, invariable].  (An earlier revision ordered
        // these [inv, gamma, gtr] to match the engine's OLD (β+α)+gtr grouping — that was engine-against-
        // engine, NOT CLI-faithful, and masked the ~1e-15 divergence inc2's absolute logPriors exposes.)
        // The mixture slides are weight 0 (fixed) ⇒ no active term-ops from gamma/invariable ⇒ reordering
        // them does not change move selection, only the sumPrior fold order.
        const priorTerms = mix.pInv > 0
          ? [gtrBlockGibbsPrior(base, { init: { exchangeabilities: exch, frequencies: freq }, normalize: true, freqWeight: 1, exchWeight: 1, aPi: A_PI, aRho: A_RHO, bRho: B_RHO, freqBlockSize: FREQ_K, freqConc: FREQ_S, blockSize: EXCH_K }), gammaIidRateMixture({ K, alphaOpWeight: 0 }), invariableSitesPrior({ pInvOpWeight: 0 })]
          : [gtrBlockGibbsPrior(base, { init: { exchangeabilities: exch, frequencies: freq }, normalize: true, freqWeight: 1, exchWeight: 1, aPi: A_PI, aRho: A_RHO, bRho: B_RHO, freqBlockSize: FREQ_K, freqConc: FREQ_S, blockSize: EXCH_K }), gammaIidRateMixture({ K, alphaOpWeight: 0 })];
        const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
        const result = await runMCMC(h0, {
          seed: SEED, numIterations: N, params: base,
          moveWeights: { treeScale: 1, branchSlide: 1 },
          priorTerms, resumeExtra,
          thinning: 1, burnIn: 0, logScaleBound: 0.1, skipSampledHistoriesStorage: true,
          // eslint-disable-next-line @typescript-eslint/no-explicit-any
          onProposal: (_a: any, _b: any, _iter: number, moveType: string, accepted: boolean, _c: any, _d: any, logHR?: number) => {
            rec.push({ moveType, logHR: logHR ?? -Infinity, accepted });
          },
          // eslint-disable-next-line @typescript-eslint/no-explicit-any
        } as any);
        expect(rec.length).toBe(N);
        const subModelJson = JSON.stringify({
          p_inv: mix.pInv, gamma_alpha: ALPHA, gamma_k: K,
          has_invariable: mix.pInv > 0, w_pinv: 0, p_inv_sigma: 0.5, beta_a: 1, beta_b: 1,
          has_gamma: true, w_alpha: 0, alpha_sigma: 0.3, alpha_prior_rate: 1,
        });
        const gtrModelJson = JSON.stringify({
          exch, freq, normalize: true,
          w_freq: 1, freq_k: FREQ_K, freq_s: FREQ_S, a_pi: A_PI,
          w_exch: 1, exch_k: EXCH_K, a_rho: A_RHO, b_rho: B_RHO,
        });
        const { q, pi } = qFlatAndPi(rm);
        const out = JSON.parse(mod.engine_move_chain!(serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N, 1, 1, 0.1, 0, 0, 0, 0, 0, 0, 0, 0, 0.5, 0, 2, Infinity, Infinity, 0, 4, 1, 0, 0, 0, true, subModelJson, gtrModelJson, '', new Uint32Array(0), new Uint32Array(0), '', false, '', '', '', '', '', '', '', '', '', '', '', Infinity, false, 0, false, '', '', '')) as {
          trace: { move_type: number; log_hr: number; accepted: boolean }[];
          final_branch_lengths: [number, number, number][];
          final_gtr: [number[], number[]] | null;
          log_likelihoods: number[];
          log_priors: number[];
        };
        expect(out.trace.length).toBe(N);
        const mtName = (t: number) => (t === 0 ? 'treeScale' : t === 1 ? 'branchSlide' : 'termOperator');
        let maxHR = 0, mtMismatch = 0, accMismatch = 0, nExch = 0, nFreq = 0, nAcc = 0;
        for (let i = 0; i < N; i++) {
          if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
          if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
          if (Number.isFinite(out.trace[i].log_hr) && Number.isFinite(rec[i].logHR)) maxHR = Math.max(maxHR, Math.abs(out.trace[i].log_hr - rec[i].logHR));
          else if (Number.isFinite(out.trace[i].log_hr) !== Number.isFinite(rec[i].logHR)) accMismatch++;
          if (out.trace[i].move_type === 14) nExch++;
          else if (out.trace[i].move_type === 15) nFreq++;
          if (out.trace[i].accepted) nAcc++;
        }
        const tsExch = result.finalExtra.get('gtr.exchangeabilities')!.value as number[];
        const tsFreq = result.finalExtra.get('gtr.frequencies')!.value as number[];
        let maxExch = 0, maxFreq = 0;
        for (let i = 0; i < exch.length; i++) maxExch = Math.max(maxExch, Math.abs(out.final_gtr![0][i] - tsExch[i]));
        for (let i = 0; i < k; i++) maxFreq = Math.max(maxFreq, Math.abs(out.final_gtr![1][i] - tsFreq[i]));
        const rustBL = new Map<string, number>();
        for (const [a, b, val] of out.final_branch_lengths) rustBL.set(`${a},${b}`, val);
        let maxBL = 0;
        for (const bk of result.finalHistory.tree) { const [a, b] = parseBranch(bk); maxBL = Math.max(maxBL, Math.abs((rustBL.get(`${a},${b}`) ?? NaN) - result.finalHistory.branchLength.get(bk)!)); }
        // eslint-disable-next-line no-console
        console.log(`[engine-gtr-mix ${mix.tag} ${cse.name}] N=${N} exch=${nExch} freq=${nFreq} accepted=${nAcc} mtMismatch=${mtMismatch} accMismatch=${accMismatch} maxHRΔ=${maxHR.toExponential(2)} maxExchΔ=${maxExch.toExponential(2)} maxFreqΔ=${maxFreq.toExponential(2)} maxBLΔ=${maxBL.toExponential(2)}`);
        expect(mtMismatch).toBe(0);
        expect(accMismatch).toBe(0);
        expect(maxHR).toBe(0);   // per-move logHR EXACTLY 0.00e+0 (pooled mixture E-step class_w = getClassWeight sum)
        expect(maxExch).toBe(0); // final sampled exchangeabilities bit-identical
        expect(maxFreq).toBe(0); // final sampled frequencies bit-identical
        expect(maxBL).toBe(0);
        expect(nExch).toBeGreaterThan(0);
        expect(nFreq).toBeGreaterThan(0);
        // non-vacuity: the sampler moved the GTR params off the fixed start under the mixture.
        let moved = 0;
        for (let i = 0; i < k; i++) moved += Math.abs(tsFreq[i] - freq[i]);
        for (let i = 0; i < exch.length; i++) moved += Math.abs(tsExch[i] - exch[i]);
        expect(moved).toBeGreaterThan(1e-6);
        // inc2 (task #83): the ABSOLUTE per-iteration logPriors series.  Under +I+Γ this is the
        // 3-substitution-family (gtr, α, β) grouping whose CLI-order fold the engine must match
        // bit-for-bit; under +Γ it is the 2-family (gtr, α) commutative-safe case.  maxLPΔ must be 0.
        assertSeriesParity(out.log_likelihoods, out.log_priors, result, `engine-gtr-mix ${mix.tag} ${cse.name}`);
      });
    }
  }
});

// P2 (mixture × align/topology) — every align + topology move's PROPOSAL scoring under an ACTIVE +Γ
// mixture, on a MIXED chain (treeScale + branchSlide + the move) reaching EVOLVED histories.  The
// emission profile (logHistoryRootPSWM) + emission tables run over the C·A AUGMENTED alphabet (matching
// TS's BlockyRateMatrix), via the block-diagonal `new_blocky` Forward + the block-confined odds
// decomposition in log_align_nodes_prob (the DB firewall: scorer density == sampler density); and the
// MTM/SPR weight likelihood (`logLHPrime` in prune_graft{,_align}_forward) is mixture-aware
// (`log_sub_history_mix`, not single-class — the reattachMtm/pruneGraft/nni fix).  Every align move
// funnels through the align_nodes/split_and_align chokepoint; every topology move through
// prune_graft{,_align}_forward.  Mixture FIXED (alphaSlide weight 0) to isolate the path; init via
// resumeExtra (no rng).
//
// ★ This gate also PINS the two config knobs whose omission produced the (retracted) "realign −∞
// divergence" finding: `bandWidth: Infinity` (the production full envelope — the engine's hardcoded
// FullEnvelope; a finite/undefined band makes TS's logAlignNodesProb envelope-membership guard reject
// out-of-band reverse paths with −∞) and `subtreeExpansionProb` (a REQUIRED field — omitting it ⇒
// `rng() < undefined` ⇒ TS never grows the subtree ⇒ every alignSubtree structurally rejects while the
// engine grows).  See doc/findings/rust-port-realign-loghr-inf-divergence-2026-09-25.md.
describe('P2 (mixture × align/topology) — every align+topology move under +Γ / +I+Γ == real runMCMC', () => {
  const mod = getWasmModuleSync() as unknown as { engine_move_chain?: (...a: unknown[]) => string } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const SEED = 7777, N = 60, ALPHA = 0.5, K = 4;
  // Two FIXED mixtures (no param moves ⇒ the mixture stays pinned at its seed): +Γ alone, and +I+Γ
  // (an INVARIANT class present).  The +I+Γ regime is the REGRESSION for the reattachMtm/pruneGraft/nni
  // weight-likelihood bug: the TS `logLHPrime` peeled/up-down fast-path (usePeel/usePeelBatch/
  // useFastLogSub in reattachMTMProposal) was valid ONLY for a single reversible class, but a mixture is
  // folded into a BLOCKY `params.sub` (not a factorOverride), so the fast-path silently ran and
  // mis-scored the invariant block (a DB-breaking `logLHPrime` under +I).  The `subIsSingleClass` gate
  // (mcmc-runner.ts) now forces the exact full peel under any mixture; this gate proves all 7
  // align+topology moves are bit-identical to runMCMC under BOTH mixtures.
  const P_INV = 0.2;
  const MIXES: Array<{ tag: string; pInv: number }> = [
    { tag: '+Γ', pInv: 0 },
    { tag: '+I+Γ', pInv: P_INV },
  ];
  const subModelJsonFor = (pInv: number) => JSON.stringify({
    p_inv: pInv, gamma_alpha: ALPHA, gamma_k: K,
    has_invariable: pInv > 0, w_pinv: 0, p_inv_sigma: 0.5, beta_a: 1, beta_b: 1,
    has_gamma: true, w_alpha: 0, alpha_sigma: 0.3, alpha_prior_rate: 1,
  });
  const resumeExtraFor = (pInv: number) => {
    const e = new Map<string, StateSlot>([
      ['rates.gammaAlpha', { kind: 'RealArray', value: [ALPHA] }],
      ['rates.gammaK', { kind: 'RealArray', value: [K] }],
    ]);
    if (pInv > 0) e.set('rates.invariantFraction', { kind: 'RealArray', value: [pInv] });
    return e;
  };
  const priorTermsFor = (pInv: number) => (pInv > 0
    ? [invariableSitesPrior({ pInvOpWeight: 0 }), gammaIidRateMixture({ K, alphaOpWeight: 0 })] // both slides OFF ⇒ mixture fixed
    : [gammaIidRateMixture({ K, alphaOpWeight: 0 })]);
  // per move: TS moveWeights, engine flat weights (wAB/wAN/wAS/wSPM + subtreeExp), and the move_type code.
  // ALL FOUR realign moves are gated: they funnel through the align_nodes / split_and_align chokepoint,
  // and the block-diagonal `new_blocky` Forward + block-confined odds decomposition + the mixture-aware
  // profile (`logHistoryRootPSWM` over the C·A augmented alphabet) make each one bit-identical under +Γ.
  // (An earlier revision gated only alignBranch and DEFERRED the split_and_align-based moves — that
  // deferral was a REPRO ARTIFACT: the divergence traced to `bandWidth` being omitted from this gate's
  // runMCMC config [defaulting to a CONFINING envelope], NOT to any mixture-profile-at-arbitrary-nodes
  // kernel gap.  With the production default `bandWidth: Infinity` [full envelope — the engine's
  // hardcoded FullEnvelope], every realign move is bit-identical single-class AND under +Γ.  alignBranch
  // was insensitive [its reverse path stays in-envelope]; alignNode/alignSubtree/reattachMtm exit the
  // confining envelope, so TS scored their reverse density −∞ where the engine [FullEnvelope] stayed
  // finite.  See rust-port.md §15 + doc/findings/rust-port-realign-loghr-inf-divergence-2026-09-25.md.)
  // wSPM/wPG/wNni/wNnia default 0 when a field is omitted (`?? 0` in the args below).  reattachMtm +
  // pruneGraft score their MTM weight via prune_graft_align_forward / prune_graft_forward (both now
  // mixture-aware — the `log_sub_history_mix` fix); nni / nniAlign hit the SAME two functions via the
  // 'nn' attach, so all four topology movers exercise the fixed weight-likelihood under +Γ.
  // reattachMtm-L / pruneGraft-L use the CLI-DEFAULT likelihood-weighted attach (β>0): the attach
  // SELECTION reads makeCarriedCLVScorer/score_edge.  TS's scorer uses `params.sub` DIRECTLY — the
  // single-class rm here (the +Γ mixture lives in the gammaIidRateMixture PRIOR-TERM factor override,
  // applied only at LIKELIHOOD time, NOT folded into params.sub) — so the scorer BYPASSES the mixture,
  // matching the engine's single-class CarriedClvScorer.  These cases prove the D3 attach heuristic is
  // bit-identical to runMCMC under +Γ despite being single-class (the mixture cancels out of BOTH sides).
  const BETA = 0.1;
  const MOVES: Array<{ name: string; tsW: Record<string, number>; tsExtra?: Record<string, unknown>; wAB: number; wAN: number; wAS: number; exp: number; wSPM?: number; wPG?: number; wNni?: number; wNnia?: number; attachBeta?: number; mt: number }> = [
    { name: 'alignBranch',    tsW: { alignBranch: 1 },  wAB: 1, wAN: 0, wAS: 0, exp: 0,   wSPM: 0, mt: 5 },
    { name: 'alignNode',      tsW: { alignNode: 1 },    wAB: 0, wAN: 1, wAS: 0, exp: 0,   wSPM: 0, mt: 6 },
    { name: 'alignSubtree',   tsW: { alignSubtree: 1 }, wAB: 0, wAN: 0, wAS: 1, exp: 0.5, wSPM: 0, mt: 7 },
    { name: 'reattachMtm',    tsW: { reattachMtm: 1 },  tsExtra: { reattachAttach: 'uniform', maxInternalSeqLenRatio: 2 }, wAB: 0, wAN: 0, wAS: 0, exp: 0, wSPM: 1, mt: 9 },
    { name: 'reattachMtm-L',  tsW: { reattachMtm: 1 },  tsExtra: { reattachAttach: 'likelihood', reattachAttachBeta: BETA, maxInternalSeqLenRatio: 2 }, wAB: 0, wAN: 0, wAS: 0, exp: 0, wSPM: 1, attachBeta: BETA, mt: 9 },
    { name: 'pruneGraft',     tsW: { pruneGraft: 1 },   tsExtra: { reattachAttach: 'uniform', maxInternalSeqLenRatio: 2 }, wAB: 0, wAN: 0, wAS: 0, exp: 0, wPG: 1, mt: 8 },
    { name: 'pruneGraft-L',   tsW: { pruneGraft: 1 },   tsExtra: { reattachAttach: 'likelihood', reattachAttachBeta: BETA, maxInternalSeqLenRatio: 2 }, wAB: 0, wAN: 0, wAS: 0, exp: 0, wPG: 1, attachBeta: BETA, mt: 8 },
    { name: 'nni',            tsW: { nni: 1 },          tsExtra: { maxInternalSeqLenRatio: 2 }, wAB: 0, wAN: 0, wAS: 0, exp: 0, wNni: 1, mt: 10 },
    { name: 'nniAlign',       tsW: { nniAlign: 1 },     tsExtra: { maxInternalSeqLenRatio: 2, realignOnlyWhenNecessary: true }, wAB: 0, wAN: 0, wAS: 0, exp: 0, wNnia: 1, mt: 11 },
  ];
  for (const mix of MIXES) {
  for (const mv of MOVES) {
    for (const cse of CASES) {
      test(`${mv.name} × ${mix.tag}: ${cse.name} matches runMCMC (final MSA bit-identical)`, async () => {
        const h0 = cse.hist();
        const rm = cse.rm();
        const params: TKF92Params = { sub: rm, indel: INDEL };
        const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
        const result = await runMCMC(h0, {
          seed: SEED,
          numIterations: N,
          params,
          moveWeights: { treeScale: 1, branchSlide: 1, ...mv.tsW },
          priorTerms: priorTermsFor(mix.pInv), // pInvSlide/alphaSlide OFF ⇒ mixture fixed
          resumeExtra: resumeExtraFor(mix.pInv),
          bandWidth: Infinity,          // ★ production default (full envelope) — the engine's hardcoded FullEnvelope
          subtreeExpansionProb: mv.exp, // ★ MUST match the engine's subtree_expansion_prob (alignSubtree grows the region);
                                        //   omitting it ⇒ undefined ⇒ `rng() < undefined` always false ⇒ TS never grows ⇒ nLeaves=1 ⇒ every alignSubtree rejects
          ...(mv.tsExtra ?? {}),        // reattachMtm: reattachAttach uniform + cap ratio 2
          thinning: 1, burnIn: 0, logScaleBound: 0.1, skipSampledHistoriesStorage: true,
          // eslint-disable-next-line @typescript-eslint/no-explicit-any
          onProposal: (_a: any, _b: any, _iter: number, moveType: string, accepted: boolean, _c: any, _d: any, logHR?: number) => {
            rec.push({ moveType, logHR: logHR ?? -Infinity, accepted });
          },
          // eslint-disable-next-line @typescript-eslint/no-explicit-any
        } as any);
        expect(rec.length).toBe(N);
        const { q, pi } = qFlatAndPi(rm);
        const args = [serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N,
          1, 1, 0.1, 0, 0, 0, 0, 0,                          // wts,wbs,bound,blPrior,indelH,wKappa,wRate,wR
          mv.wAB, mv.wAN, mv.wAS, mv.exp,                    // wAlignBranch,wAlignNode,wAlignSubtree,subtreeExp
          mv.wPG ?? 0, 2, Infinity, Infinity,                // wPruneGraft,maxRatio,maxSeqLen,maxBranchLen
          mv.wSPM ?? 0, 4, 1, mv.attachBeta ?? 0,            // wReattach,reattachK,pendantSigma,attachBeta (>0 ⇒ likelihood attach)
          mv.wNni ?? 0, mv.wNnia ?? 0, true,                 // wNni,wNnia,realignOnly
          subModelJsonFor(mix.pInv), '', ''];                // subModelJson, gtrModelJson, gy94ModelJson
        const out = JSON.parse(mod.engine_move_chain!(...args, new Uint32Array(0), new Uint32Array(0), '', false, '', '', '', '', '', '', '', '', '', '', '', Infinity, false, 0, false, '', '', '')) as {
          trace: { move_type: number; log_hr: number; accepted: boolean }[];
          final_pairwise: [number, number, number[][]][];
          acceptance: { iterations: number; builtin: Record<string, [number, number]>; term_operator: [number, number] };
          log_likelihoods: number[];
          log_priors: number[];
        };
        expect(out.trace.length).toBe(N);
        const mtName = (t: number) => (t === 0 ? 'treeScale' : t === 1 ? 'branchSlide'
          : t === 5 ? 'alignBranch' : t === 6 ? 'alignNode' : t === 7 ? 'alignSubtree'
          : t === 8 ? 'pruneGraft' : t === 9 ? 'reattachMtm' : t === 10 ? 'nni' : t === 11 ? 'nniAlign' : 'termOperator');
        let maxHR = 0, mtMismatch = 0, accMismatch = 0, nMove = 0, nAcc = 0;
        for (let i = 0; i < N; i++) {
          if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
          if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
          // Finite-guarded logHR compare (the MIXED gate's convention): a structural reject reports
          // logHR −∞ on both sides (the engine's −∞ serializes to JSON `null`), so compare only where
          // BOTH are finite; a finite-vs-infinite split is a genuine mismatch (counted as an accMismatch).
          if (Number.isFinite(out.trace[i].log_hr) && Number.isFinite(rec[i].logHR)) maxHR = Math.max(maxHR, Math.abs(out.trace[i].log_hr - rec[i].logHR));
          else if (Number.isFinite(out.trace[i].log_hr) !== Number.isFinite(rec[i].logHR)) accMismatch++;
          if (out.trace[i].move_type === mv.mt) nMove++;
          if (out.trace[i].accepted) nAcc++;
        }
        // final MSA (every branch's pairwise) vs the runner.
        let pwMismatch = 0;
        for (const [lo, hi, pairs] of out.final_pairwise) {
          const al = result.finalHistory.pairwise.get(lo, hi);
          const tsPairs = al ? al.getPairs() : [];
          if (tsPairs.length !== pairs.length || pairs.some((p, i) => p[0] !== tsPairs[i][0] || p[1] !== tsPairs[i][1])) pwMismatch++;
        }
        // eslint-disable-next-line no-console
        console.log(`[mix-align ${mv.name} ${mix.tag} ${cse.name}] N=${N} ${mv.name}=${nMove} accepted=${nAcc} mtMismatch=${mtMismatch} accMismatch=${accMismatch} maxHRΔ=${maxHR.toExponential(2)} pwMismatch=${pwMismatch}`);
        expect(mtMismatch).toBe(0);        // rng stream synced ⇒ selection bit-identical
        expect(accMismatch).toBe(0);       // every accept decision matches (mixture-aware proposal)
        expect(maxHR).toBeLessThan(1e-9);  // per-move logHR (block-confined odds firewall) matches
        expect(pwMismatch).toBe(0);        // final MSA bit-identical under the mixture
        expect(nMove).toBeGreaterThan(0);  // the realign move actually fired
        // §P3 inc1 — acceptance aggregation parity (validates the builtin move-code→name map; this gate
        // fires treeScale/branchSlide + the align/topology move ⇒ across its sub-tests every builtin
        // code 0/1/5/6/7/8/9/10/11; no term-op fires here ⇒ termOperator must be [0,0]).
        assertAcceptanceParity(out.acceptance, result, `mix-align ${mv.name} ${mix.tag} ${cse.name}`);
        // §P3 inc2 — per-iteration logLikelihoods/logPriors series (full-prior assembly under the +Γ/+I+Γ
        // mixture prior term).
        assertSeriesParity(out.log_likelihoods, out.log_priors, result, `mix-align ${mv.name} ${mix.tag} ${cse.name}`);
      });
    }
  }
  }
});

// §X1 (banded envelope, task #92) — every REALIGN move under a FINITE bandWidth == real runMCMC.
// CLI default is bandWidth=Infinity (FullEnvelope), which the pre-§X1 engine hardcoded; §X1 threads a
// `band_width` (the LAST engine_move_chain arg) so a finite `--band-width K` builds the SAME
// AlignmentBandedEnvelope TS's runMCMC builds (TS's finite-K realign routes through
// smide_probspace_forward_banded_wasm ⇒ the SAME build_probspace_forward_matrix_enveloped the engine now
// calls).  This validates the per-move GUIDE PAIR (band center) + the reverse membership guard that are
// INERT at Infinity (hence invisible to every other gate).  K=8 is a genuinely CONFINING band for these
// ~10-20-residue fixtures (non-vacuous: some reverse paths exit the band ⇒ the −∞ guard fires ⇒ structural
// rejects that TS makes too).  reattachMtm/nniAlign realign via prune_graft_align_forward (the STD
// MakePairGuide relay = nearFarEndpoints); alignBranch/alignNode DEG use the in-scope pairwise; alignSubtree
// exercises both.  Single-class (the band is model-independent; mixture×band is a later concern).
describe('§X1 (banded envelope) — every realign move at finite bandWidth == real runMCMC', () => {
  const mod = getWasmModuleSync() as unknown as { engine_move_chain?: (...a: unknown[]) => string } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const SEED = 5151, N = 60, BAND = 8;
  const BETA = 0.1;
  const MOVES: Array<{ name: string; tsW: Record<string, number>; tsExtra?: Record<string, unknown>; wAB: number; wAN: number; wAS: number; exp: number; wSPM?: number; wNnia?: number; attachBeta?: number; mt: number }> = [
    { name: 'alignBranch',   tsW: { alignBranch: 1 },  wAB: 1, wAN: 0, wAS: 0, exp: 0,   mt: 5 },
    { name: 'alignNode',     tsW: { alignNode: 1 },    wAB: 0, wAN: 1, wAS: 0, exp: 0,   mt: 6 },
    { name: 'alignSubtree',  tsW: { alignSubtree: 1 }, wAB: 0, wAN: 0, wAS: 1, exp: 0.5, mt: 7 },
    { name: 'reattachMtm',   tsW: { reattachMtm: 1 },  tsExtra: { reattachAttach: 'uniform', maxInternalSeqLenRatio: 2 }, wAB: 0, wAN: 0, wAS: 0, exp: 0, wSPM: 1, mt: 9 },
    { name: 'reattachMtm-L', tsW: { reattachMtm: 1 },  tsExtra: { reattachAttach: 'likelihood', reattachAttachBeta: BETA, maxInternalSeqLenRatio: 2 }, wAB: 0, wAN: 0, wAS: 0, exp: 0, wSPM: 1, attachBeta: BETA, mt: 9 },
    { name: 'nniAlign',      tsW: { nniAlign: 1 },     tsExtra: { maxInternalSeqLenRatio: 2, realignOnlyWhenNecessary: false }, wAB: 0, wAN: 0, wAS: 0, exp: 0, wNnia: 1, mt: 11 },
  ];
  // MIXTURE × band (closes adversarial-review finding #2): the band is model-independent
  // (build_probspace_forward_matrix_enveloped handles block_size identically to the full builder), so +Γ
  // × finite-band must ALSO be bit-identical.  single-class ⇒ subJson='' (byte-identical); +Γ ⇒ the fixed
  // K=4 α=0.5 mixture (slide OFF so it stays pinned), folded via the gammaIidRateMixture prior-term factor.
  const G_ALPHA = 0.5, G_K = 4;
  const MIXES: Array<{ tag: string; subJson: string; priorTerms: unknown[]; resumeExtra?: Map<string, StateSlot> }> = [
    { tag: '1cls', subJson: '', priorTerms: [] },
    { tag: '+Γ', subJson: JSON.stringify({ p_inv: 0, gamma_alpha: G_ALPHA, gamma_k: G_K, has_invariable: false, w_pinv: 0, p_inv_sigma: 0.5, beta_a: 1, beta_b: 1, has_gamma: true, w_alpha: 0, alpha_sigma: 0.3, alpha_prior_rate: 1 }),
      priorTerms: [gammaIidRateMixture({ K: G_K, alphaOpWeight: 0 })],
      resumeExtra: new Map<string, StateSlot>([['rates.gammaAlpha', { kind: 'RealArray', value: [G_ALPHA] }], ['rates.gammaK', { kind: 'RealArray', value: [G_K] }]]) },
  ];
  for (const mix of MIXES) {
  for (const mv of MOVES) {
    for (const cse of CASES) {
      test(`${mv.name} @ bandWidth=${BAND} × ${mix.tag}: ${cse.name} matches runMCMC (final MSA bit-identical)`, async () => {
        const h0 = cse.hist();
        const rm = cse.rm();
        const params: TKF92Params = { sub: rm, indel: INDEL };
        const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
        const result = await runMCMC(h0, {
          seed: SEED, numIterations: N, params,
          moveWeights: { treeScale: 1, branchSlide: 1, ...mv.tsW },
          // eslint-disable-next-line @typescript-eslint/no-explicit-any
          priorTerms: mix.priorTerms as any,
          resumeExtra: mix.resumeExtra,
          bandWidth: BAND,              // ★ FINITE band — the §X1 target (vs the Infinity default)
          subtreeExpansionProb: mv.exp,
          realignOnlyWhenNecessary: (mv.tsExtra?.realignOnlyWhenNecessary as boolean) ?? true,
          minimalRealignEnvelope: false, // CLI default (the #91 discipline — don't let the dispatch `?? true` pin)
          ...(mv.tsExtra ?? {}),
          thinning: 1, burnIn: 0, logScaleBound: 0.1, skipSampledHistoriesStorage: true,
          // eslint-disable-next-line @typescript-eslint/no-explicit-any
          onProposal: (_a: any, _b: any, _iter: number, moveType: string, accepted: boolean, _c: any, _d: any, logHR?: number) => {
            rec.push({ moveType, logHR: logHR ?? -Infinity, accepted });
          },
          // eslint-disable-next-line @typescript-eslint/no-explicit-any
        } as any);
        expect(rec.length).toBe(N);
        const { q, pi } = qFlatAndPi(rm);
        const args = [serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N,
          1, 1, 0.1, 0, 0, 0, 0, 0,
          mv.wAB, mv.wAN, mv.wAS, mv.exp,
          0, 2, Infinity, Infinity,                           // wPruneGraft,maxRatio,maxSeqLen,maxBranchLen
          mv.wSPM ?? 0, 4, 1, mv.attachBeta ?? 0,             // wReattach,reattachK,pendantSigma,attachBeta
          0, mv.wNnia ?? 0, (mv.tsExtra?.realignOnlyWhenNecessary as boolean) ?? true, // wNni,wNnia,realignOnly
          mix.subJson, '', ''];                                // subModelJson(+Γ),gtrModelJson,gy94ModelJson
        const out = JSON.parse(mod.engine_move_chain!(...args, new Uint32Array(0), new Uint32Array(0), '', false, '', '', '', '', '', '', '', '', '', '', '', BAND, false, 0, false, '', '', '')) as {
          trace: { move_type: number; log_hr: number; accepted: boolean }[];
          final_pairwise: [number, number, number[][]][];
        };
        expect(out.trace.length).toBe(N);
        const mtName = (t: number) => (t === 0 ? 'treeScale' : t === 1 ? 'branchSlide'
          : t === 5 ? 'alignBranch' : t === 6 ? 'alignNode' : t === 7 ? 'alignSubtree'
          : t === 8 ? 'pruneGraft' : t === 9 ? 'reattachMtm' : t === 10 ? 'nni' : t === 11 ? 'nniAlign' : 'termOperator');
        let maxHR = 0, mtMismatch = 0, accMismatch = 0, nMove = 0, nAcc = 0;
        for (let i = 0; i < N; i++) {
          if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
          if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
          if (Number.isFinite(out.trace[i].log_hr) && Number.isFinite(rec[i].logHR)) maxHR = Math.max(maxHR, Math.abs(out.trace[i].log_hr - rec[i].logHR));
          else if (Number.isFinite(out.trace[i].log_hr) !== Number.isFinite(rec[i].logHR)) accMismatch++;
          if (out.trace[i].move_type === mv.mt) nMove++;
          if (out.trace[i].accepted) nAcc++;
        }
        let pwMismatch = 0;
        for (const [lo, hi, pairs] of out.final_pairwise) {
          const al = result.finalHistory.pairwise.get(lo, hi);
          const tsPairs = al ? al.getPairs() : [];
          if (tsPairs.length !== pairs.length || pairs.some((p, i) => p[0] !== tsPairs[i][0] || p[1] !== tsPairs[i][1])) pwMismatch++;
        }
        // eslint-disable-next-line no-console
        console.log(`[X1-band ${mv.name} K=${BAND} ${cse.name}] N=${N} ${mv.name}=${nMove} accepted=${nAcc} mtMismatch=${mtMismatch} accMismatch=${accMismatch} maxHRΔ=${maxHR.toExponential(2)} pwMismatch=${pwMismatch}`);
        expect(mtMismatch).toBe(0);
        expect(accMismatch).toBe(0);
        expect(maxHR).toBe(0);           // §X1 band: SAME AlignmentBandedEnvelope both tiers ⇒ exact 0 (canary if not)
        expect(pwMismatch).toBe(0);
        expect(nMove).toBeGreaterThan(0);
      });
    }
  }
  }
});

// §X2 (minimal-realign envelope, task #93) — the F2.10 pin machinery (crossTopologyPersistentPinColumns +
// the minimal-pins envelope) under the production FULL band (bandWidth=Infinity).  This is the DEFAULT
// topology mover's OPT-IN (`--minimal-realign-envelope`): when a prune-regraft-with-realign move realigns,
// PIN the aligned columns whose homology the move cannot change and resample only the disturbed span.
// Reached by reattachMtm (core-moves.ts:259 `?? false`) + nniAlign (:329 `?? true`) + SPRA (:187, §X5).
// §X2 threads `minimal_realign_envelope` (2nd-to-last engine arg) + `minimal_env_flank_erode` (last arg —
// the discriminating-pin knob; TS threads it ONLY for reattachMtm:260, NEVER nniAlign/SPRA, so the engine
// hardcodes flankErode=0 inside nni_move_impl).  Pins resolve PER FRAME (fwd on h_m, rev on the base
// history) off the INVARIANT attachment ⇒ symmetric ⇒ DB-preserving.  Single-class EXERCISES THE DECOUPLING
// (the realign-proposal edge-peel is OFF under minimal env — mcmc-runner.ts:3068 — while the WEIGHT
// carried-CLV fast path stays ON — :3141; the engine's `use_edge_peel = single_enough && !minimal` vs
// `use_fast_logsub = single_enough && …` split); +Γ folds the mixture through the full computeLogSub.  TS's
// minimal-env realign routes through the SAME build_probspace_forward_matrix_enveloped the engine calls ⇒
// exact 0 (canary if not).
describe('§X2 (minimal-realign envelope) — reattachMtm + nniAlign at minimalRealignEnvelope=true == real runMCMC', () => {
  const mod = getWasmModuleSync() as unknown as { engine_move_chain?: (...a: unknown[]) => string } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const SEED = 5151, N = 60, BETA = 0.1;
  type Mv = { name: string; tsW: Record<string, number>; tsExtra?: Record<string, unknown>; wAB: number; wAN: number; wAS: number; exp: number; wSPM?: number; wNnia?: number; attachBeta?: number; mt: number };
  const MOVES: Mv[] = [
    { name: 'reattachMtm',   tsW: { reattachMtm: 1 }, tsExtra: { reattachAttach: 'uniform', maxInternalSeqLenRatio: 2 }, wAB: 0, wAN: 0, wAS: 0, exp: 0, wSPM: 1, mt: 9 },
    { name: 'reattachMtm-L', tsW: { reattachMtm: 1 }, tsExtra: { reattachAttach: 'likelihood', reattachAttachBeta: BETA, maxInternalSeqLenRatio: 2 }, wAB: 0, wAN: 0, wAS: 0, exp: 0, wSPM: 1, attachBeta: BETA, mt: 9 },
    // nniAlign: force the realign (realignOnlyWhenNecessary:false) so the pin machinery is exercised (else the
    // F2.10 Part-1 downgrade to non-realigning NNI would skip the minimal env ⇒ vacuous).
    { name: 'nniAlign',      tsW: { nniAlign: 1 },    tsExtra: { maxInternalSeqLenRatio: 2, realignOnlyWhenNecessary: false }, wAB: 0, wAN: 0, wAS: 0, exp: 0, wNnia: 1, mt: 11 },
  ];
  const G_ALPHA = 0.5, G_K = 4, P_INV = 0.2;
  // 1cls EXERCISES THE DECOUPLING (use_fast_logsub ON, use_edge_peel OFF).  +Γ and +I+Γ set
  // sub.mix NON-trivial ⇒ both fast paths OFF ⇒ the exact-peel + minimal-pins path under a mixture; +I+Γ
  // adds the INVARIANT class specifically — "where the fast-path bugs lived" (the #90 invariant-class
  // mis-scoring).  Slides OFF (w_pinv/w_alpha = 0) so the mixture stays pinned across the chain.
  const MIXES: Array<{ tag: string; subJson: string; priorTerms: unknown[]; resumeExtra?: Map<string, StateSlot> }> = [
    { tag: '1cls', subJson: '', priorTerms: [] },
    { tag: '+Γ', subJson: JSON.stringify({ p_inv: 0, gamma_alpha: G_ALPHA, gamma_k: G_K, has_invariable: false, w_pinv: 0, p_inv_sigma: 0.5, beta_a: 1, beta_b: 1, has_gamma: true, w_alpha: 0, alpha_sigma: 0.3, alpha_prior_rate: 1 }),
      priorTerms: [gammaIidRateMixture({ K: G_K, alphaOpWeight: 0 })],
      resumeExtra: new Map<string, StateSlot>([['rates.gammaAlpha', { kind: 'RealArray', value: [G_ALPHA] }], ['rates.gammaK', { kind: 'RealArray', value: [G_K] }]]) },
    { tag: '+I+Γ', subJson: JSON.stringify({ p_inv: P_INV, gamma_alpha: G_ALPHA, gamma_k: G_K, has_invariable: true, w_pinv: 0, p_inv_sigma: 0.5, beta_a: 1, beta_b: 1, has_gamma: true, w_alpha: 0, alpha_sigma: 0.3, alpha_prior_rate: 1 }),
      priorTerms: [invariableSitesPrior({ pInvOpWeight: 0 }), gammaIidRateMixture({ K: G_K, alphaOpWeight: 0 })],
      resumeExtra: new Map<string, StateSlot>([['rates.gammaAlpha', { kind: 'RealArray', value: [G_ALPHA] }], ['rates.gammaK', { kind: 'RealArray', value: [G_K] }], ['rates.invariantFraction', { kind: 'RealArray', value: [P_INV] }]]) },
  ];
  // ONE engine-vs-runMCMC comparison at a given (minimalRealignEnvelope, flankErode).  Returns the parity
  // stats PLUS a trace signature (move_type:accepted:logHR per step) for the DIFFER checks (B/C).
  async function runCompare(mv: Mv, cse: typeof CASES[number], mix: typeof MIXES[number], minimalEnv: boolean, flankErode: number, band: number = Infinity) {
    const h0 = cse.hist();
    const rm = cse.rm();
    const params: TKF92Params = { sub: rm, indel: INDEL };
    const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
    const result = await runMCMC(h0, {
      seed: SEED, numIterations: N, params,
      moveWeights: { treeScale: 1, branchSlide: 1, ...mv.tsW },
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      priorTerms: mix.priorTerms as any,
      resumeExtra: mix.resumeExtra,
      bandWidth: band,                       // ★ default Infinity (minimal env is its OWN envelope); finite ⇒ the minimalRealignBand Pass-1 bands the free rows around the pin centerline
      minimalRealignEnvelope: minimalEnv,    // ★ §X2 target (true) / anchor (false)
      minimalEnvFlankErode: flankErode,      // discriminating-pin knob (TS threads it only for reattachMtm)
      subtreeExpansionProb: mv.exp,
      realignOnlyWhenNecessary: (mv.tsExtra?.realignOnlyWhenNecessary as boolean) ?? true,
      ...(mv.tsExtra ?? {}),
      thinning: 1, burnIn: 0, logScaleBound: 0.1, skipSampledHistoriesStorage: true,
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      onProposal: (_a: any, _b: any, _iter: number, moveType: string, accepted: boolean, _c: any, _d: any, logHR?: number) => {
        rec.push({ moveType, logHR: logHR ?? -Infinity, accepted });
      },
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
    } as any);
    const { q, pi } = qFlatAndPi(rm);
    const args = [serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N,
      1, 1, 0.1, 0, 0, 0, 0, 0,
      mv.wAB, mv.wAN, mv.wAS, mv.exp,
      0, 2, Infinity, Infinity,
      mv.wSPM ?? 0, 4, 1, mv.attachBeta ?? 0,
      0, mv.wNnia ?? 0, (mv.tsExtra?.realignOnlyWhenNecessary as boolean) ?? true,
      mix.subJson, '', ''];
    const out = JSON.parse(mod!.engine_move_chain!(...args, new Uint32Array(0), new Uint32Array(0), '', false, '', '', '', '', '', '', '', '', '', '', '', band, minimalEnv, flankErode, false, '', '', '')) as {
      trace: { move_type: number; log_hr: number; accepted: boolean }[];
      final_pairwise: [number, number, number[][]][];
    };
    const mtName = (t: number) => (t === 0 ? 'treeScale' : t === 1 ? 'branchSlide'
      : t === 5 ? 'alignBranch' : t === 6 ? 'alignNode' : t === 7 ? 'alignSubtree'
      : t === 8 ? 'pruneGraft' : t === 9 ? 'reattachMtm' : t === 10 ? 'nni' : t === 11 ? 'nniAlign' : 'termOperator');
    let maxHR = 0, mtMismatch = 0, accMismatch = 0, nMove = 0, nAcc = 0;
    for (let i = 0; i < N; i++) {
      if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
      if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
      if (Number.isFinite(out.trace[i].log_hr) && Number.isFinite(rec[i].logHR)) maxHR = Math.max(maxHR, Math.abs(out.trace[i].log_hr - rec[i].logHR));
      else if (Number.isFinite(out.trace[i].log_hr) !== Number.isFinite(rec[i].logHR)) accMismatch++;
      if (out.trace[i].move_type === mv.mt) nMove++;
      if (out.trace[i].accepted) nAcc++;
    }
    let pwMismatch = 0;
    for (const [lo, hi, pairs] of out.final_pairwise) {
      const al = result.finalHistory.pairwise.get(lo, hi);
      const tsPairs = al ? al.getPairs() : [];
      if (tsPairs.length !== pairs.length || pairs.some((p, i) => p[0] !== tsPairs[i][0] || p[1] !== tsPairs[i][1])) pwMismatch++;
    }
    const sig = out.trace.map((t) => `${t.move_type}:${t.accepted ? 1 : 0}:${t.log_hr}`).join('|');
    return { maxHR, mtMismatch, accMismatch, pwMismatch, nMove, nAcc, sig };
  }

  // (A) PARITY + (D) OFF-ANCHOR implicit + (E) decoupling: every move × fixture × mixture at
  // minimalRealignEnvelope=true, flankErode=0, bandWidth=Infinity == real runMCMC to 0.00e+0.
  for (const mix of MIXES) {
    for (const mv of MOVES) {
      for (const cse of CASES) {
        test(`${mv.name} minimalRealignEnvelope=true × ${mix.tag}: ${cse.name} matches runMCMC (final MSA bit-identical)`, async () => {
          const s = await runCompare(mv, cse, mix, true, 0);
          // eslint-disable-next-line no-console
          console.log(`[X2-minimal ${mv.name} ${mix.tag} ${cse.name}] N=${N} ${mv.name}=${s.nMove} acc=${s.nAcc} mtMismatch=${s.mtMismatch} accMismatch=${s.accMismatch} maxHRΔ=${s.maxHR.toExponential(2)} pwMismatch=${s.pwMismatch}`);
          expect(s.mtMismatch).toBe(0);
          expect(s.accMismatch).toBe(0);
          expect(s.maxHR).toBe(0);           // SAME minimal-pin CoordEnvelope both tiers ⇒ exact 0 (canary)
          expect(s.pwMismatch).toBe(0);
          expect(s.nMove).toBeGreaterThan(0);
        });
      }
    }
  }

  // (A2) FINITE bandWidth × minimalRealignEnvelope (closes the independent-review coverage gap): a real
  // reachable combo (`--band-width 8 --minimal-realign-envelope`) — TS MakeEnvelope dispatches minimal-pins
  // to minimalRealignBand(K=bandWidth,pins), whose Pass-1 bands the FREE rows around the pin centerline
  // (ts/envelope.ts:290-298; the engine ports it, make_minimal_realign_band Pass-1 half_bw=band/2).  Must
  // stay 0.00e+0 (the pins + the finite-K free-row band together).
  for (const mv of [MOVES[0], MOVES[2]]) { // reattachMtm(uniform) + nniAlign — the two minimal-pin movers
    for (const cse of CASES) {
      test(`${mv.name} minimalRealignEnvelope=true × bandWidth=8: ${cse.name} matches runMCMC`, async () => {
        const s = await runCompare(mv, cse, MIXES[0], true, 0, 8);
        // eslint-disable-next-line no-console
        console.log(`[X2-minband ${mv.name} K=8 ${cse.name}] N=${N} ${mv.name}=${s.nMove} acc=${s.nAcc} mtMismatch=${s.mtMismatch} accMismatch=${s.accMismatch} maxHRΔ=${s.maxHR.toExponential(2)} pwMismatch=${s.pwMismatch}`);
        expect(s.mtMismatch).toBe(0);
        expect(s.accMismatch).toBe(0);
        expect(s.maxHR).toBe(0);
        expect(s.pwMismatch).toBe(0);
        expect(s.nMove).toBeGreaterThan(0);
      });
    }
  }

  // (C) NON-VACUITY: minimalRealignEnvelope=true DIFFERS from false on the SAME seed (⇒ the pins actually
  // reshape the proposal) — on reattachMtm (single-class, the decoupling path).  Loop fixtures; at least one
  // must differ (not every tiny fixture has a pinnable + disturbed column), AND both runs stay 0.00e+0.
  test('NON-VACUITY: minimalRealignEnvelope true vs false differs (and both match runMCMC)', async () => {
    const mv = MOVES[0]; // reattachMtm uniform
    const mix = MIXES[0]; // single-class
    let nDiff = 0;
    for (const cse of CASES) {
      const on = await runCompare(mv, cse, mix, true, 0);
      const off = await runCompare(mv, cse, mix, false, 0);
      expect(on.maxHR).toBe(0); expect(on.mtMismatch).toBe(0); expect(on.accMismatch).toBe(0); expect(on.pwMismatch).toBe(0);
      expect(off.maxHR).toBe(0); expect(off.mtMismatch).toBe(0); expect(off.accMismatch).toBe(0); expect(off.pwMismatch).toBe(0);
      if (on.sig !== off.sig) nDiff++;
      // eslint-disable-next-line no-console
      console.log(`[X2-nonvac ${cse.name}] minimal on/off differ=${on.sig !== off.sig}`);
    }
    expect(nDiff).toBeGreaterThan(0);     // the minimal env is NOT inert — it changes ≥1 fixture's chain
  });

  // (B) FLANK-ERODE non-triviality: flankErode=0 vs >0 DIFFERS on reattachMtm (the only mover that threads it)
  // — ⇒ the discriminating-pin knob is live — AND both match runMCMC.  (Also an anti-leak check that the
  // engine's flankErode reaches the pins.)  Loop fixtures; at least one must differ.
  test('FLANK-ERODE: flankErode 0 vs 2 differs on reattachMtm (and both match runMCMC)', async () => {
    const mv = MOVES[0]; // reattachMtm uniform
    const mix = MIXES[0];
    let nDiff = 0;
    for (const cse of CASES) {
      const e0 = await runCompare(mv, cse, mix, true, 0);
      const e2 = await runCompare(mv, cse, mix, true, 2);
      expect(e0.maxHR).toBe(0); expect(e0.mtMismatch).toBe(0); expect(e0.accMismatch).toBe(0); expect(e0.pwMismatch).toBe(0);
      expect(e2.maxHR).toBe(0); expect(e2.mtMismatch).toBe(0); expect(e2.accMismatch).toBe(0); expect(e2.pwMismatch).toBe(0);
      if (e0.sig !== e2.sig) nDiff++;
      // eslint-disable-next-line no-console
      console.log(`[X2-flank ${cse.name}] flank 0 vs 2 differ=${e0.sig !== e2.sig}`);
    }
    expect(nDiff).toBeGreaterThan(0);     // flank-erode is NOT inert — it releases ≥1 pin on ≥1 fixture
  });

  // FAITHFULNESS (nniAlign flankErode=0): the engine hardcodes flankErode=0 inside nni_move_impl (TS
  // nniAlign:329 never threads minimalEnvFlankErode).  So passing flankErode=2 to the engine with nniAlign
  // must be IDENTICAL to flankErode=0 (and both match runMCMC, which always uses 0 for nniAlign).
  test('FAITHFULNESS: nniAlign ignores engine flankErode (==0 always, matches runMCMC)', async () => {
    const mv = MOVES[2]; // nniAlign
    const mix = MIXES[0];
    for (const cse of CASES) {
      const e0 = await runCompare(mv, cse, mix, true, 0);
      const e2 = await runCompare(mv, cse, mix, true, 2);
      expect(e0.maxHR).toBe(0); expect(e2.maxHR).toBe(0);
      expect(e0.accMismatch).toBe(0); expect(e2.accMismatch).toBe(0);
      expect(e2.sig).toBe(e0.sig);        // nniAlign: engine flankErode has NO effect (TS parity ⇒ 0)
    }
  });
});

// §X3 (local envelope, task #94) — alignSubtree under `--local-envelope` == real runMCMC.  CLI default is
// localEnvelope=false (realign the whole subtree); §X3 threads a `local_envelope` bool (the LAST
// engine_move_chain arg) so the engine draws the SAME uniform 2-anchor env-coord box TS's
// uniformAdmissibleProposeEnvCoords draws + folds the SAME `log q(env)` Hastings
// (uniformAdmissibleLogEnvCoordsProposalProb).  bandWidth stays Infinity (the default --local-envelope
// combo): the inner band is free, confinement is the OUTER StatePathEnvelope(MPSP), so this validates the
// LocalAlignmentEnvelope + the conditional single-rng anchor draw + the per-frame STD (MakePairGuide relay)
// and frame-independent DEG (GetPairwiseEnvelopeCoordinates) box resolution + the env-coord Hastings — all
// INERT at localEnvelope=false (invisible to the §X1/§X2 gates).  alignSubtree is the ONLY move with the
// proposeEnvCoords seam (reattach/nniAlign use buildMinimalEnv = §X2; alignBranch/alignNode have no envcoords).
// Single-class AND +Γ (the box is model-independent — build_probspace_forward_matrix_enveloped block_size is
// identical to the full builder).  PINS bandWidth:Infinity + subtreeExpansionProb (per
// [[engine-parity-required-config-fields]] — omitting either fakes an engine bug).
describe('§X3 (local envelope) — alignSubtree at localEnvelope=true == real runMCMC', () => {
  const mod = getWasmModuleSync() as unknown as { engine_move_chain?: (...a: unknown[]) => string } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const SEED = 7373, N = 60, EXP = 0.5;
  const G_ALPHA = 0.5, G_K = 4;
  const MIXES: Array<{ tag: string; subJson: string; priorTerms: unknown[]; resumeExtra?: Map<string, StateSlot> }> = [
    { tag: '1cls', subJson: '', priorTerms: [] },
    { tag: '+Γ', subJson: JSON.stringify({ p_inv: 0, gamma_alpha: G_ALPHA, gamma_k: G_K, has_invariable: false, w_pinv: 0, p_inv_sigma: 0.5, beta_a: 1, beta_b: 1, has_gamma: true, w_alpha: 0, alpha_sigma: 0.3, alpha_prior_rate: 1 }),
      priorTerms: [gammaIidRateMixture({ K: G_K, alphaOpWeight: 0 })],
      resumeExtra: new Map<string, StateSlot>([['rates.gammaAlpha', { kind: 'RealArray', value: [G_ALPHA] }], ['rates.gammaK', { kind: 'RealArray', value: [G_K] }]]) },
  ];
  // ONE engine-vs-runMCMC alignSubtree comparison at a given localEnvelope.  Returns the parity stats +
  // a decision signature (move-type / accepted / final MSA) for the non-vacuity on-vs-off check.
  async function runOne(cse: typeof CASES[number], mix: typeof MIXES[number], localEnv: boolean, seed: number = SEED) {
    const h0 = cse.hist();
    const rm = cse.rm();
    const params: TKF92Params = { sub: rm, indel: INDEL };
    const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
    const result = await runMCMC(h0, {
      seed, numIterations: N, params,
      moveWeights: { treeScale: 1, branchSlide: 1, alignSubtree: 1 },
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      priorTerms: mix.priorTerms as any,
      resumeExtra: mix.resumeExtra,
      bandWidth: Infinity,             // ★ REQUIRED pin (default; the local box confines via the MPSP, not a band)
      subtreeExpansionProb: EXP,       // ★ REQUIRED pin (alignSubtree grows the region)
      minimalRealignEnvelope: false,
      realignOnlyWhenNecessary: true,
      // ★ §X3 target: the CLI-default `--local-envelope` proposer pair (run-analysis.ts cfg.localEnvelope).
      proposeEnvCoords: localEnv ? uniformAdmissibleProposeEnvCoords : undefined,
      logEnvCoordsProposalProb: localEnv ? uniformAdmissibleLogEnvCoordsProposalProb : undefined,
      thinning: 1, burnIn: 0, logScaleBound: 0.1, skipSampledHistoriesStorage: true,
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      onProposal: (_a: any, _b: any, _iter: number, moveType: string, accepted: boolean, _c: any, _d: any, logHR?: number) => {
        rec.push({ moveType, logHR: logHR ?? -Infinity, accepted });
      },
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
    } as any);
    expect(rec.length).toBe(N);
    const { q, pi } = qFlatAndPi(rm);
    const args = [serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, seed, N,
      1, 1, 0.1, 0, 0, 0, 0, 0,
      0, 0, 1, EXP,                                       // wAlignBranch,wAlignNode,wAlignSubtree,subtreeExpansionProb
      0, 2, Infinity, Infinity,                           // wPruneGraft,maxRatio,maxSeqLen,maxBranchLen
      0, 4, 1, 0,                                         // wReattach,reattachK,pendantSigma,attachBeta
      0, 0, true,                                         // wNni,wNnia,realignOnly
      mix.subJson, '', ''];                                // subModelJson(+Γ),gtrModelJson,gy94ModelJson
    const out = JSON.parse(mod!.engine_move_chain!(...args, new Uint32Array(0), new Uint32Array(0), '', false, '', '', '', '', '', '', '', '', '', '', '', Infinity, false, 0, localEnv, '', '', '')) as {
      trace: { move_type: number; log_hr: number; accepted: boolean }[];
      final_pairwise: [number, number, number[][]][];
    };
    expect(out.trace.length).toBe(N);
    const mtName = (t: number) => (t === 0 ? 'treeScale' : t === 1 ? 'branchSlide' : t === 7 ? 'alignSubtree' : 'termOperator');
    let maxHR = 0, mtMismatch = 0, accMismatch = 0, nAS = 0, nAcc = 0;
    for (let i = 0; i < N; i++) {
      if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
      if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
      if (Number.isFinite(out.trace[i].log_hr) && Number.isFinite(rec[i].logHR)) maxHR = Math.max(maxHR, Math.abs(out.trace[i].log_hr - rec[i].logHR));
      else if (Number.isFinite(out.trace[i].log_hr) !== Number.isFinite(rec[i].logHR)) accMismatch++;
      if (out.trace[i].move_type === 7) nAS++;
      if (out.trace[i].accepted) nAcc++;
    }
    let pwMismatch = 0;
    for (const [lo, hi, pairs] of out.final_pairwise) {
      const al = result.finalHistory.pairwise.get(lo, hi);
      const tsPairs = al ? al.getPairs() : [];
      if (tsPairs.length !== pairs.length || pairs.some((p, i) => p[0] !== tsPairs[i][0] || p[1] !== tsPairs[i][1])) pwMismatch++;
    }
    const sig = JSON.stringify([out.trace.map((t) => [t.move_type, t.accepted]), out.final_pairwise]);
    return { maxHR, mtMismatch, accMismatch, pwMismatch, nAS, nAcc, sig };
  }
  for (const mix of MIXES) {
    for (const cse of CASES) {
      test(`alignSubtree localEnvelope=true × ${mix.tag}: ${cse.name} matches runMCMC (final MSA bit-identical)`, async () => {
        const r = await runOne(cse, mix, true);
        // eslint-disable-next-line no-console
        console.log(`[X3-local ${mix.tag} ${cse.name}] N=${N} alignSubtree=${r.nAS} accepted=${r.nAcc} mtMismatch=${r.mtMismatch} accMismatch=${r.accMismatch} maxHRΔ=${r.maxHR.toExponential(2)} pwMismatch=${r.pwMismatch}`);
        expect(r.mtMismatch).toBe(0);
        expect(r.accMismatch).toBe(0);
        expect(r.maxHR).toBe(0);         // §X3 local box: SAME LocalAlignmentEnvelope + env Hastings both tiers ⇒ exact 0 (canary if not)
        expect(r.pwMismatch).toBe(0);
        expect(r.nAS).toBeGreaterThan(0);
      });
    }
  }
  // NON-VACUITY: the anchor draw only FIRES (N≥2) when ≥2 guide-MSA columns contain EVERY node of
  // nodesToRealign — INCLUDING the realigned subtree's INTERNAL nodes.  A TKF92 history from
  // parseTreeAndMSA has EMPTY internal sequences (a pure-insertion history: internals appear in 0 columns),
  // so admissibleColumns ≡ 0 and the box is DB-correct-but-vacuous on the CASES fixtures above (the 6 parity
  // tests still exercise the proposeEnvCoords→null→Hastings path bit-identically).  To exercise the BOX
  // itself we need POPULATED internals aligned through a conserved core, i.e. a SIMULATED history
  // (SimulateHistory evolves sequences down the tree, so internals carry residues present in shared columns).
  // On it the box fires, confines the realign, and consumes an extra rng draw ⇒ localEnvelope=true DIFFERS
  // from false — and BOTH still match runMCMC bit-for-bit.  (A no-gap parseTreeAndMSA would NOT help — it
  // yields the same empty-internal staircase.)
  const SIM: typeof CASES[number] = {
    name: 'simulated protein-6 (populated internals)',
    hist: () => {
      const base = parseTreeAndMSA('(((A:0.3,B:0.3)P:0.2,C:0.4)U:0.2,((D:0.3,E:0.3)Q:0.2,F:0.4)V:0.2)R;',
        new Map([['A', 'MKVALSTICE'], ['B', 'MKVALSTICE'], ['C', 'MKVALSTICE'], ['D', 'MKVALSTICE'], ['E', 'MKVALSTICE'], ['F', 'MKVALSTICE']]),
        'ACDEFGHIKLMNPQRSTVWY'.split('')).history;
      const root = canonicalRoot(base.tree);
      // Conserved-core indel rates (λ≈μ, r moderate) ⇒ long sequences with internals matched through
      // shared columns.  maxSeqLength cap 40 keeps the draw deterministic + bounded.
      const simParams: TKF92Params = { sub: protGtr(), indel: { lambda: 0.15, mu: 0.16, r: 0.5 } };
      return SimulateHistory(mersenneTwisterRNG(13), base.tree, base.branchLength, root, base.nodeName, simParams, 40);
    },
    rm: protGtr,
  };
  test('NON-VACUITY: localEnvelope true vs false differs on a populated-internal history (both match runMCMC)', async () => {
    // Chain seed 123 is sweep-confirmed to BOTH fire the box (N≥2) AND hit ≥1 iter where the admissible-column
    // count differs between the guide MSA and the proposed history h' (⇒ the env-coord Hastings term
    // `E = logEnvRev − logEnvFwd ≠ 0`).  That is the iter the Hastings-fold REASSOCIATION canary needs: with
    // the env fold in the wrong order (after the target instead of before, TS ts/mcmc.ts:2377) `E ≠ 0` iters
    // diverge by ~1 ULP ⇒ maxHRΔ ≠ 0.  So this seed makes `maxHR === 0` a genuine test of the fold order.
    const SEED_NV = 123;
    const on = await runOne(SIM, MIXES[0], true, SEED_NV);
    const off = await runOne(SIM, MIXES[0], false, SEED_NV);
    // eslint-disable-next-line no-console
    console.log(`[X3-nonvac sim] on: AS=${on.nAS} acc=${on.nAcc} maxHRΔ=${on.maxHR.toExponential(2)} pwMismatch=${on.pwMismatch} | off: acc=${off.nAcc} | sigDiffer=${on.sig !== off.sig}`);
    expect(on.maxHR).toBe(0); expect(off.maxHR).toBe(0);
    expect(on.mtMismatch).toBe(0); expect(off.mtMismatch).toBe(0);
    expect(on.accMismatch).toBe(0); expect(off.accMismatch).toBe(0);
    expect(on.pwMismatch).toBe(0); expect(off.pwMismatch).toBe(0);
    expect(on.nAcc).toBeGreaterThan(0);
    expect(on.sig).not.toBe(off.sig); // the local envelope actually fired + changed the sampled trajectory
  });
});

// §X4a (adaptive move weights, objective:'esjd', task #95) — a mixed-move chain under `--adapt-weights`
// == real runMCMC.  CLI default is adaptMoveWeights=false (fixed selectMove weights); §X4a threads a
// `adapt_json` (empty ⇒ byte-identical) so the engine runs the SAME diminishing-adaptation controller:
// per-move windowed ESJD = `(cur_ll + full prior)` jump² accumulated per proposal (dt=0 on reject), and at
// `(iter+1)%interval==0` boundaries the within-class mix is retuned by `reweightMovesByESJD`
// (`gain=gain0/(1+0.1·count)`, floor+renormalise to the FIXED per-class total ⇒ C_class untouched).  No rng
// consumed ⇒ the retuned weights are deterministic; a ULP in any weight flips a `sel<acc_w` ⇒ selection
// desync, so the whole-chain bit-identity IS the test that the adapted weights match TS.  Move set spans 3
// classes with ≥2 members each (alignment {alignSubtree,alignBranch,alignNode}, topology {reattachMtm,nni},
// branchLength {treeScale,branchSlide}) so the within-class re-mix is non-trivial.  N=120 > 5 intervals (and
// >99 so the σ-hundred-boundary also fires — cross-checking the two adapters stay decoupled).  PINS
// bandWidth:Infinity + subtreeExpansionProb + maxInternalSeqLenRatio (per [[engine-parity-required-config-fields]]).
// objective:'mixed' (§X4b) + Mode-2 dated-move adaptation + classWeights≠1 (§X4c) are DEFERRED-BY-NAME.
describe('§X4a (adaptive move weights, objective:esjd) — mixed-move chain == real runMCMC', () => {
  const mod = getWasmModuleSync() as unknown as { engine_move_chain?: (...a: unknown[]) => string } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const SEED = 8282, N = 120, INTERVAL = 20, GAIN = 0.4, EXP = 0.5;
  const ADAPT_JSON = JSON.stringify({ objective: 'esjd', interval: INTERVAL, gain0: GAIN, count0: 0 });
  // engine move-code → TS move name (the adapt-tracked builtins in this gate).
  const CODE_NAME: Record<number, string> = { 0: 'treeScale', 1: 'branchSlide', 5: 'alignBranch', 6: 'alignNode', 7: 'alignSubtree', 9: 'reattachMtm', 10: 'nni' };
  async function runOne(cse: typeof CASES[number], adapt: boolean) {
    const h0 = cse.hist();
    const rm = cse.rm();
    const params: TKF92Params = { sub: rm, indel: INDEL };
    const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
    const result = await runMCMC(h0, {
      seed: SEED, numIterations: N, params,
      moveWeights: { treeScale: 1, branchSlide: 1, alignSubtree: 1, alignBranch: 1, alignNode: 1, reattachMtm: 1, nni: 1 },
      reattachAttach: 'uniform',
      subtreeExpansionProb: EXP,
      bandWidth: Infinity, minimalRealignEnvelope: false, realignOnlyWhenNecessary: true, maxInternalSeqLenRatio: 2,
      adaptMoveWeights: adapt, moveWeightAdaptObjective: 'esjd', moveWeightAdaptInterval: INTERVAL, moveWeightAdaptGain: GAIN, moveWeightAdaptCount0: 0,
      thinning: 1, burnIn: 0, logScaleBound: 0.1, skipSampledHistoriesStorage: true,
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      onProposal: (_a: any, _b: any, _iter: number, moveType: string, accepted: boolean, _c: any, _d: any, logHR?: number) => {
        rec.push({ moveType, logHR: logHR ?? -Infinity, accepted });
      },
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
    } as any);
    expect(rec.length).toBe(N);
    const { q, pi } = qFlatAndPi(rm);
    const args = [serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N,
      1, 1, 0.1, 0, 0, 0, 0, 0,                           // wts,wbs,bound,blPrior,indelH,wKappa,wRate,wR
      1, 1, 1, EXP,                                       // wAlignBranch,wAlignNode,wAlignSubtree,subtreeExpansionProb
      0, 2, Infinity, Infinity,                           // wPruneGraft,maxRatio,maxSeqLen,maxBranchLen
      1, 4, 1, 0,                                         // wReattach(uniform),reattachK,pendantSigma,attachBeta
      1, 0, true,                                         // wNni,wNnia,realignOnly
      '', '', ''];                                         // subModelJson,gtrModelJson,gy94ModelJson
    const out = JSON.parse(mod!.engine_move_chain!(...args, new Uint32Array(0), new Uint32Array(0), '', false, '', '', '', '', '', '', '', '', '', '', '', Infinity, false, 0, false, adapt ? ADAPT_JSON : '', '', '')) as {
      trace: { move_type: number; log_hr: number; accepted: boolean }[];
      final_pairwise: [number, number, number[][]][];
      final_move_weights?: [number, number][];
      move_weight_adapt_count?: number;
    };
    expect(out.trace.length).toBe(N);
    const mtName = (t: number) => CODE_NAME[t] ?? 'termOperator';
    let maxHR = 0, mtMismatch = 0, accMismatch = 0, nAcc = 0;
    const counts: Record<string, number> = {};
    for (let i = 0; i < N; i++) {
      const nm = mtName(out.trace[i].move_type);
      if (nm !== rec[i].moveType) mtMismatch++;
      if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
      if (Number.isFinite(out.trace[i].log_hr) && Number.isFinite(rec[i].logHR)) maxHR = Math.max(maxHR, Math.abs(out.trace[i].log_hr - rec[i].logHR));
      else if (Number.isFinite(out.trace[i].log_hr) !== Number.isFinite(rec[i].logHR)) accMismatch++;
      counts[nm] = (counts[nm] ?? 0) + 1;
      if (out.trace[i].accepted) nAcc++;
    }
    let pwMismatch = 0;
    for (const [lo, hi, pairs] of out.final_pairwise) {
      const al = result.finalHistory.pairwise.get(lo, hi);
      const tsPairs = al ? al.getPairs() : [];
      if (tsPairs.length !== pairs.length || pairs.some((p, i) => p[0] !== tsPairs[i][0] || p[1] !== tsPairs[i][1])) pwMismatch++;
    }
    return { maxHR, mtMismatch, accMismatch, pwMismatch, nAcc, counts, result, out };
  }
  for (const cse of CASES) {
    test(`adaptMoveWeights=true (esjd): ${cse.name} matches runMCMC (final MSA + adapted weights bit-identical)`, async () => {
      const r = await runOne(cse, true);
      const adaptCount = r.out.move_weight_adapt_count ?? -1;
      // eslint-disable-next-line no-console
      console.log(`[X4a-esjd ${cse.name}] N=${N} acc=${r.nAcc} mtMismatch=${r.mtMismatch} accMismatch=${r.accMismatch} maxHRΔ=${r.maxHR.toExponential(2)} pwMismatch=${r.pwMismatch} adaptCount=${adaptCount} tsAdaptCount=${r.result.moveWeightAdaptCount}`);
      expect(r.mtMismatch).toBe(0);
      expect(r.accMismatch).toBe(0);
      expect(r.maxHR).toBe(0);          // §X4a: the adapted weights match TS bit-for-bit ⇒ selection never desyncs (canary if not)
      expect(r.pwMismatch).toBe(0);
      // adaptation fired the same number of times ...
      expect(adaptCount).toBe(r.result.moveWeightAdaptCount);
      // ... and produced bit-identical final within-class weights (mwCur).
      const tsW = r.result.finalMoveWeights as Map<string, number> | undefined;
      expect(tsW).toBeDefined();
      for (const [code, w] of r.out.final_move_weights ?? []) {
        const nm = CODE_NAME[code];
        expect(tsW!.get(nm)).toBe(w);    // bit-exact
      }
    });
  }
  // NON-VACUITY: adaptMoveWeights=true DIFFERS from false on the SAME seed (the retuned weights reshape the
  // move-selection distribution) AND adaptation actually fired (count>0) AND the final weights left the
  // all-equal start — so the controller is exercised, not a dead branch.  Both runs match runMCMC.
  test('NON-VACUITY: adaptMoveWeights true vs false reshapes selection (and both match runMCMC)', async () => {
    const cse = CASES[2]; // protein-8
    const on = await runOne(cse, true);
    const off = await runOne(cse, false);
    const adaptCount = on.out.move_weight_adapt_count ?? 0;
    const sigOn = JSON.stringify(on.counts), sigOff = JSON.stringify(off.counts);
    const weightsMoved = (on.out.final_move_weights ?? []).some(([, w]) => Math.abs(w - 1) > 1e-9);
    // eslint-disable-next-line no-console
    console.log(`[X4a-nonvac protein-8] adaptCount=${adaptCount} countsOn=${sigOn} countsOff=${sigOff} weightsMoved=${weightsMoved}`);
    expect(on.maxHR).toBe(0); expect(off.maxHR).toBe(0);
    expect(on.mtMismatch).toBe(0); expect(off.mtMismatch).toBe(0);
    expect(on.accMismatch).toBe(0); expect(off.accMismatch).toBe(0);
    expect(adaptCount).toBeGreaterThan(0);      // adaptation fired
    expect(weightsMoved).toBe(true);            // the within-class mix actually moved off the all-equal start
    expect(sigOn).not.toBe(sigOff);             // the adapted weights reshaped the move-selection distribution
  });
});

// §X4b (adaptive move weights, objective:'mixed', task #95) — the SAME mixed-move chain under
// `--adapt-objective mixed` == real runMCMC.  Unlike esjd (log-target jump² only — alignment-dominated),
// mixed credits TOPOLOGY moves by their RF² tree-jump and scales each axis by 1/ESS (the windowed trace-ESS
// bottleneck multiplier).  This exercises the whole §X4b diagnostics stack ported into the engine: leaf-id
// bipartitions + robinson_foulds (per accepted topology move), build_msa aligned-pair + split signatures
// (pushed to a 200-entry ring every iter), the Geyer distance_trace_ess, windowed_structure_ess, and
// mixed_adapt_scores.  Every piece is pure f64/integer (no transcendentals), so a bit-identical chain PROVES
// the diagnostics port (any ESS/RF ULP ⇒ different weights ⇒ selection desync).  PINS as §X4a; N=120 so the
// ring fills past the 8-entry floor and ≥5 boundaries fire with a live (non-∞) ESS.
describe('§X4b (adaptive move weights, objective:mixed) — mixed-move chain == real runMCMC', () => {
  const mod = getWasmModuleSync() as unknown as { engine_move_chain?: (...a: unknown[]) => string } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const SEED = 8282, N = 120, INTERVAL = 20, GAIN = 0.4, EXP = 0.5;
  const CODE_NAME: Record<number, string> = { 0: 'treeScale', 1: 'branchSlide', 5: 'alignBranch', 6: 'alignNode', 7: 'alignSubtree', 9: 'reattachMtm', 10: 'nni' };
  async function runOne(cse: typeof CASES[number], objective: 'esjd' | 'mixed' | null) {
    const h0 = cse.hist();
    const rm = cse.rm();
    const params: TKF92Params = { sub: rm, indel: INDEL };
    const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
    const result = await runMCMC(h0, {
      seed: SEED, numIterations: N, params,
      moveWeights: { treeScale: 1, branchSlide: 1, alignSubtree: 1, alignBranch: 1, alignNode: 1, reattachMtm: 1, nni: 1 },
      reattachAttach: 'uniform',
      subtreeExpansionProb: EXP,
      bandWidth: Infinity, minimalRealignEnvelope: false, realignOnlyWhenNecessary: true, maxInternalSeqLenRatio: 2,
      adaptMoveWeights: objective !== null, moveWeightAdaptObjective: objective ?? 'esjd', moveWeightAdaptInterval: INTERVAL, moveWeightAdaptGain: GAIN, moveWeightAdaptCount0: 0,
      thinning: 1, burnIn: 0, logScaleBound: 0.1, skipSampledHistoriesStorage: true,
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      onProposal: (_a: any, _b: any, _iter: number, moveType: string, accepted: boolean, _c: any, _d: any, logHR?: number) => {
        rec.push({ moveType, logHR: logHR ?? -Infinity, accepted });
      },
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
    } as any);
    expect(rec.length).toBe(N);
    const { q, pi } = qFlatAndPi(rm);
    const adaptJson = objective === null ? '' : JSON.stringify({ objective, interval: INTERVAL, gain0: GAIN, count0: 0 });
    const args = [serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N,
      1, 1, 0.1, 0, 0, 0, 0, 0,
      1, 1, 1, EXP,
      0, 2, Infinity, Infinity,
      1, 4, 1, 0,
      1, 0, true,
      '', '', ''];
    const out = JSON.parse(mod!.engine_move_chain!(...args, new Uint32Array(0), new Uint32Array(0), '', false, '', '', '', '', '', '', '', '', '', '', '', Infinity, false, 0, false, adaptJson, '', '')) as {
      trace: { move_type: number; log_hr: number; accepted: boolean }[];
      final_pairwise: [number, number, number[][]][];
      final_move_weights?: [number, number][];
      move_weight_adapt_count?: number;
    };
    expect(out.trace.length).toBe(N);
    const mtName = (t: number) => CODE_NAME[t] ?? 'termOperator';
    let maxHR = 0, mtMismatch = 0, accMismatch = 0, nAcc = 0;
    const counts: Record<string, number> = {};
    for (let i = 0; i < N; i++) {
      const nm = mtName(out.trace[i].move_type);
      if (nm !== rec[i].moveType) mtMismatch++;
      if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
      if (Number.isFinite(out.trace[i].log_hr) && Number.isFinite(rec[i].logHR)) maxHR = Math.max(maxHR, Math.abs(out.trace[i].log_hr - rec[i].logHR));
      else if (Number.isFinite(out.trace[i].log_hr) !== Number.isFinite(rec[i].logHR)) accMismatch++;
      counts[nm] = (counts[nm] ?? 0) + 1;
      if (out.trace[i].accepted) nAcc++;
    }
    let pwMismatch = 0;
    for (const [lo, hi, pairs] of out.final_pairwise) {
      const al = result.finalHistory.pairwise.get(lo, hi);
      const tsPairs = al ? al.getPairs() : [];
      if (tsPairs.length !== pairs.length || pairs.some((p, i) => p[0] !== tsPairs[i][0] || p[1] !== tsPairs[i][1])) pwMismatch++;
    }
    const fw = JSON.stringify((out.final_move_weights ?? []).map(([c, w]) => [CODE_NAME[c], w]));
    return { maxHR, mtMismatch, accMismatch, pwMismatch, nAcc, counts, fw, result, out };
  }
  for (const cse of CASES) {
    test(`adaptMoveWeights=true (mixed): ${cse.name} matches runMCMC (diagnostics + adapted weights bit-identical)`, async () => {
      const r = await runOne(cse, 'mixed');
      const adaptCount = r.out.move_weight_adapt_count ?? -1;
      // eslint-disable-next-line no-console
      console.log(`[X4b-mixed ${cse.name}] N=${N} acc=${r.nAcc} mtMismatch=${r.mtMismatch} accMismatch=${r.accMismatch} maxHRΔ=${r.maxHR.toExponential(2)} pwMismatch=${r.pwMismatch} adaptCount=${adaptCount} tsAdaptCount=${r.result.moveWeightAdaptCount}`);
      expect(r.mtMismatch).toBe(0);
      expect(r.accMismatch).toBe(0);
      expect(r.maxHR).toBe(0);          // §X4b: the engine's RF/ESS/mixed-score diagnostics match TS bit-for-bit (canary if not)
      expect(r.pwMismatch).toBe(0);
      expect(adaptCount).toBe(r.result.moveWeightAdaptCount);
      const tsW = r.result.finalMoveWeights as Map<string, number> | undefined;
      expect(tsW).toBeDefined();
      for (const [code, w] of r.out.final_move_weights ?? []) {
        expect(tsW!.get(CODE_NAME[code])).toBe(w);   // bit-exact adapted mwCur
      }
    });
  }
  // NON-VACUITY: 'mixed' DIFFERS from 'esjd' on the SAME seed/fixture (the RF²/ESS credit reshapes the
  // within-class mix differently than the log-target ESJD) — so the §X4b diagnostics path is actually
  // exercised, not a dead branch that collapses to esjd.  BOTH objectives match runMCMC bit-for-bit, and
  // adaptation fired for both.
  test('NON-VACUITY: objective mixed differs from esjd (and both match runMCMC)', async () => {
    const cse = CASES[2]; // protein-8 (topology moves accept + change the tree ⇒ RF² fires)
    const mixed = await runOne(cse, 'mixed');
    const esjd = await runOne(cse, 'esjd');
    const mAdapt = mixed.out.move_weight_adapt_count ?? 0, eAdapt = esjd.out.move_weight_adapt_count ?? 0;
    // eslint-disable-next-line no-console
    console.log(`[X4b-nonvac protein-8] mixedAdapt=${mAdapt} esjdAdapt=${eAdapt} mixedW=${mixed.fw} esjdW=${esjd.fw} weightsDiffer=${mixed.fw !== esjd.fw}`);
    expect(mixed.maxHR).toBe(0); expect(esjd.maxHR).toBe(0);
    expect(mixed.mtMismatch).toBe(0); expect(esjd.mtMismatch).toBe(0);
    expect(mixed.accMismatch).toBe(0); expect(esjd.accMismatch).toBe(0);
    expect(mAdapt).toBeGreaterThan(0); expect(eAdapt).toBeGreaterThan(0);
    expect(mixed.fw).not.toBe(esjd.fw); // the mixed RF²/ESS objective produced a different within-class mix
  });
});

// P2 (align-move groundwork) — the per-position log-profile (PSWM) at a node, the
// emission profile AlignNodes/SplitAndAlign feed to the SMIDE Forward.  gap B in the
// port plan: the whole-sequence endpoint-profile assembly (logHistoryRootPSWM) — no Rust
// equivalent existed.  The Rust `engine_log_history_root_pswm` must match TS
// `logHistoryRootPSWM` (which routes through the WASM probspace `felsenstein_batch_columns_log_profile`)
// per position, per symbol, INCLUDING the −∞ entries.  Tested at EVERY node (leaf + internal
// + root) of each fixture — the general BuildMSA + per-column probspace-profile path.
describe('P2 — Rust engine_log_history_root_pswm == TS logHistoryRootPSWM (per node)', () => {
  const mod = getWasmModuleSync() as unknown as {
    engine_log_history_root_pswm?: (j: string, root: number, q: Float64Array, pi: Float64Array) => string;
  } | null;
  if (!mod || typeof mod.engine_log_history_root_pswm !== 'function') {
    test.skip('WASM engine_log_history_root_pswm unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  for (const cse of CASES) {
    test(`${cse.name}: per-node PSWM matches to ~1e-9 (incl. −∞ entries)`, () => {
      const h = cse.hist();
      const rm = cse.rm();
      const { q, pi } = qFlatAndPi(rm);
      const json = serializeHistory(h);
      const nodes = [...GetTreeNodes(h.tree)].sort((a, b) => a - b);
      let maxDelta = 0, checkedNodes = 0, checkedRows = 0;
      for (const node of nodes) {
        const tsProf = logHistoryRootPSWM(h, node, rm) as number[][];
        // JSON has no ±Infinity ⇒ serde emits `null` for the structural-zero (−∞) entries.
        const rustProf = (JSON.parse(mod.engine_log_history_root_pswm!(json, node, q, pi)) as (number | null)[][])
          .map((row) => row.map((v) => (v === null ? -Infinity : v)));
        expect(rustProf.length).toBe(tsProf.length); // one row per node-present column (node's seq order)
        checkedNodes++;
        for (let p = 0; p < tsProf.length; p++) {
          expect(rustProf[p].length).toBe(tsProf[p].length);
          checkedRows++;
          for (let a = 0; a < tsProf[p].length; a++) {
            const t = tsProf[p][a], r = rustProf[p][a];
            if (t === -Infinity || r === -Infinity) {
              // −∞ must appear in BOTH (a structural zero of the profile).
              expect(r).toBe(t);
            } else {
              maxDelta = Math.max(maxDelta, Math.abs(t - r));
            }
          }
        }
      }
      // eslint-disable-next-line no-console
      console.log(`[engine-pswm ${cse.name}] nodes=${checkedNodes} rows=${checkedRows} maxΔ=${maxDelta.toExponential(2)}`);
      expect(checkedNodes).toBeGreaterThan(0);
      expect(checkedRows).toBeGreaterThan(0);
      expect(maxDelta).toBeLessThan(1e-9);
    });
  }
});

// P2 (align-move) — AlignNodes isolation golden: the SMIDE Forward + stochastic traceback
// atom of every realign move.  Rust `engine_align_nodes` (build gap-B endpoint profiles →
// TKF92 joint transition + emission tables → SMIDE Forward → smideTraceback) must reproduce
// TS `AlignNodes` (CPU/WASM full-matrix tier: makeSmideForwardAsync → traceback = the
// full-matrix smideTraceback) BIT-for-bit given the SAME MT19937 stream: identical sampled
// state path, identical logProb (sampler density), identical logFwdMarginal.  Exercised at
// EVERY branch of the gapped fixtures, BOTH orientations (m→x and x→m) — internal branches
// (both endpoints multi-node) AND leaf branches (x a single-node history, the DeleteBranch
// leaf case).  This validates the whole chain: gap-B profiles + emission tables + Forward +
// the ported traceback rng convention ([M,I,D,S] order, feasibility filter, r<=acc).
describe('P2 — Rust engine_align_nodes == TS AlignNodes (per branch, both orientations)', () => {
  const mod = getWasmModuleSync() as unknown as {
    engine_align_nodes?: (hmJ: string, m: number, hxJ: string, x: number, ell: number, q: Float64Array, pi: Float64Array, l: number, mu: number, r: number, seed: number) => string;
    engine_log_align_nodes_prob?: (hmJ: string, m: number, hxJ: string, x: number, ell: number, phi: Uint8Array, q: Float64Array, pi: Float64Array, l: number, mu: number, r: number) => number;
  } | null;
  if (!mod || typeof mod.engine_align_nodes !== 'function' || typeof mod.engine_log_align_nodes_prob !== 'function') {
    test.skip('WASM engine_align_nodes unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const SEED = 90210;
  for (const cse of CASES) {
    test(`${cse.name}: per-branch AlignNodes path + logProb + logFwd bit-identical (+ reverse density)`, async () => {
      const rm = cse.rm();
      const { q, pi } = qFlatAndPi(rm);
      const params: TKF92Params = { sub: rm, indel: INDEL };
      const h = cse.hist();
      // Every branch, both orientations (m,x): m keeps hm's side, x keeps hx's side.
      const orientations: Array<[number, number]> = [];
      for (const bk of h.tree) {
        const [lo, hi] = parseBranch(bk);
        orientations.push([lo, hi], [hi, lo]);
      }
      let checked = 0, pathMismatch = 0, maxProbΔ = 0, maxFwdΔ = 0, maxRevΔ = 0, maxSelfΔ = 0;
      for (const [m, x] of orientations) {
        const [hm, hx, lMx, aMx] = DeleteBranch(m, x, h); // aMx = the original pairwise = the guide
        const hmJ = serializeHistory(hm), hxJ = serializeHistory(hx);
        // TS AlignNodes (full envelope: K=Infinity, envcoords=null ⇒ no membership guard).
        const rng = mersenneTwisterRNG(SEED);
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        const [tsPath, , tsLogProb, tsLogFwd] = await AlignNodes(rng as any, m, x, hm, hx, lMx, aMx, Infinity, null as any, params);
        // Rust engine_align_nodes with the same seed (forward sampler).
        const out = JSON.parse(mod.engine_align_nodes!(hmJ, m, hxJ, x, lMx, q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED)) as {
          path: number[]; logProb: number; logFwdMarginal: number;
        };
        checked++;
        if (out.path.length !== tsPath.length || out.path.some((v, i) => v !== tsPath[i])) pathMismatch++;
        maxProbΔ = Math.max(maxProbΔ, Math.abs(out.logProb - tsLogProb));
        maxFwdΔ = Math.max(maxFwdΔ, Math.abs(out.logFwdMarginal - tsLogFwd));
        // Reverse density on the sampled path: Rust vs TS logAlignNodesProb (parity), and vs the
        // sampler's own logProb (the DB firewall: reverse density == sampler density at that path).
        const phi = Uint8Array.from(out.path);
        const rustRev = mod.engine_log_align_nodes_prob!(hmJ, m, hxJ, x, lMx, phi, q, pi, INDEL.lambda, INDEL.mu, INDEL.r);
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        const tsRev = await logAlignNodesProb(m, x, h, tsPath as any, aMx, Infinity, null as any, params);
        maxRevΔ = Math.max(maxRevΔ, Math.abs(rustRev - tsRev));
        maxSelfΔ = Math.max(maxSelfΔ, Math.abs(rustRev - out.logProb));
      }
      // eslint-disable-next-line no-console
      console.log(`[engine-alignnodes ${cse.name}] branches×2=${checked} pathMismatch=${pathMismatch} maxProbΔ=${maxProbΔ.toExponential(2)} maxFwdΔ=${maxFwdΔ.toExponential(2)} revΔ(vsTS)=${maxRevΔ.toExponential(2)} selfΔ(rev==sampler)=${maxSelfΔ.toExponential(2)}`);
      expect(checked).toBeGreaterThan(0);
      expect(pathMismatch).toBe(0);          // identical sampled state path (rng convention matches)
      expect(maxProbΔ).toBeLessThan(1e-9);   // identical sampler density
      expect(maxFwdΔ).toBeLessThan(1e-9);    // identical Forward marginal
      expect(maxRevΔ).toBeLessThan(1e-9);    // reverse density matches TS logAlignNodesProb
      expect(maxSelfΔ).toBeLessThan(1e-9);   // reverse density == sampler density (DB firewall)
    });
  }
});

// P2 (align-move) — SamplePaths parity: the peel-time path sampler that re-samples each
// branch's fixed-alignment I/D interleaving (GapTraceback's OWN rng convention: one draw per
// gap cell even on the deterministic i==0/j==0 legs, strict rng()<pDelete, the exp-then-ln
// transition round-trip).  Rust engine_sample_paths must reproduce TS SamplePaths given the
// SAME MT19937 stream over the SAME canonical-sorted subtree: identical per-branch state paths
// AND identical total log-density; and the reverse density engine_log_sampled_paths_prob must
// match TS logSampledPathsProb AND equal the sampler's own logProb (self-consistency).
describe('P2 — Rust engine_sample_paths == TS SamplePaths (+ reverse density)', () => {
  const mod = getWasmModuleSync() as unknown as {
    engine_sample_paths?: (j: string, root: number, l: number, mu: number, r: number, seed: number) => string;
    engine_log_sampled_paths_prob?: (j: string, root: number, pathsJ: string, l: number, mu: number, r: number) => number;
  } | null;
  if (!mod || typeof mod.engine_sample_paths !== 'function' || typeof mod.engine_log_sampled_paths_prob !== 'function') {
    test.skip('WASM engine_sample_paths unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const SEED = 5566;
  for (const cse of CASES) {
    test(`${cse.name}: per-branch SamplePaths path + logProb + reverse density bit-identical`, () => {
      const h = cse.hist();
      const params: TKF92Params = { sub: cse.rm(), indel: INDEL };
      const root = Math.max(...GetTreeNodes(h.tree));
      // Canonical-sorted subtree (= TS [...tree].sort((a,b)=>a-b)), the rng-stream-stable order.
      const subtree = new Set([...h.tree].sort((a, b) => a - b));

      const rng = mersenneTwisterRNG(SEED);
      const [tsPaths, tsLogProb] = SamplePaths(rng, subtree, root, h, params);
      const out = JSON.parse(mod.engine_sample_paths!(serializeHistory(h), root, INDEL.lambda, INDEL.mu, INDEL.r, SEED)) as {
        paths: { lo: number; hi: number; path: number[] }[]; logProb: number;
      };

      // Per-branch: match the Rust (lo,hi)-keyed path (oriented anc→desc) to the TS BranchPaths.
      let pathMismatch = 0;
      const rustBp = new BranchPaths();
      for (const { lo, hi, path } of out.paths) {
        const [anc, desc] = branchAncDesc(lo, hi, h.tree, root);
        const tsPath = tsPaths.get(anc, desc)!;
        if (!tsPath || tsPath.length !== path.length || path.some((v, i) => v !== tsPath[i])) pathMismatch++;
        rustBp.set(anc, desc, path);
      }
      const logProbΔ = Math.abs(out.logProb - tsLogProb);
      // Reverse density on the Rust paths: Rust vs TS logSampledPathsProb, and vs the sampler's logProb.
      const rustRev = mod.engine_log_sampled_paths_prob!(serializeHistory(h), root, JSON.stringify(out.paths), INDEL.lambda, INDEL.mu, INDEL.r);
      const tsRev = logSampledPathsProb(subtree, root, h, rustBp, params);
      const revΔ = Math.abs(rustRev - tsRev);
      const selfΔ = Math.abs(rustRev - out.logProb);

      // eslint-disable-next-line no-console
      console.log(`[engine-samplepaths ${cse.name}] branches=${out.paths.length} pathMismatch=${pathMismatch} logProbΔ=${logProbΔ.toExponential(2)} revΔ(vsTS)=${revΔ.toExponential(2)} selfΔ=${selfΔ.toExponential(2)}`);
      expect(out.paths.length).toBe(subtree.size);
      expect(pathMismatch).toBe(0);        // identical sampled state paths (GapTraceback rng convention)
      expect(logProbΔ).toBeLessThan(1e-9); // identical total sampler density
      expect(revΔ).toBeLessThan(1e-9);     // reverse density matches TS logSampledPathsProb
      expect(selfΔ).toBeLessThan(1e-9);    // reverse density == sampler density
    });
  }
});

// P2 (align-move) — the alignBranch MOVE end-to-end vs the REAL runMCMC.  The Rust engine's
// alignBranch (fork the move rng, canonical branch pick, SamplePaths forward, DeleteBranch,
// AlignNodes sample, install, the AlignSubtree augmented-MH H-R, accept) must reproduce the
// production runMCMC with moveWeights {alignBranch:1}, full envelope, burnIn:0: same move
// selection, same accept decisions, same per-move logHR, and the SAME final MSA (pairwise).
describe('P2 — Rust engine alignBranch chain == real runMCMC (--weight-branch)', () => {
  const mod = getWasmModuleSync() as unknown as {
    engine_move_chain?: (j: string, q: Float64Array, pi: Float64Array, l: number, m: number, r: number, seed: number, n: number, wts: number, wbs: number, bound: number, blPrior: number, indelH: number, wKappa: number, wRate: number, wR: number, wAlignBranch: number, wAlignNode: number, wAlignSubtree: number, subtreeExpansionProb: number, wPruneGraft: number, maxRatio: number, maxSeqLen: number, maxBranchLen: number, wReattach: number, reattachK: number, pendantSigma: number, attachBeta: number, wNni: number, wNnia: number, realignOnlyWhenNecessary: boolean, subModelJson: string, gtrModelJson: string, gy94ModelJson: string, obsOff: Uint32Array, obsFlat: Uint32Array, mode2Json: string, indelOff: boolean, mixfragJson: string, raserJson: string, mutselJson: string, siteOmegaJson: string, branchOmegaJson: string, branchSiteOmegaJson: string, mutselSitesJson: string, catJson: string, partitionJson: string, cmixtureJson: string, mixdomJson: string, bandWidth: number, minimalRealignEnvelope: boolean, minimalEnvFlankErode: number, localEnvelope: boolean, adaptJson: string, x5Json: string, traitJson: string) => string;
  } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const SEED = 31337;
  const N = 40;
  for (const cse of CASES) {
    test(`${cse.name}: ${N}-iter alignBranch trajectory + final MSA matches runMCMC`, async () => {
      const h0 = cse.hist();
      const rm = cse.rm();
      const params: TKF92Params = { sub: rm, indel: INDEL };
      const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
      let finalH: History = h0;
      await runMCMC(h0, {
        seed: SEED,
        numIterations: N,
        params,
        moveWeights: { alignBranch: 1 },
        bandWidth: Infinity,            // full envelope (no band; the "no band for hard alignments" default)
        thinning: 1,
        burnIn: 0,
        skipSampledHistoriesStorage: true,
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        onProposal: (_a: any, _b: any, _iter: number, moveType: string, accepted: boolean, _c: any, _d: any, logHR?: number) => {
          rec.push({ moveType, logHR: logHR ?? -Infinity, accepted });
        },
        onSample: (h: History) => { finalH = h; },
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
      } as any);
      expect(rec.length).toBe(N);

      const { q, pi } = qFlatAndPi(rm);
      const out = JSON.parse(mod.engine_move_chain!(serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N, 0, 0, 0.1, 0, 0, 0, 0, 0, 1, 0, 0, 0.5, 0, 2, Infinity, Infinity, 0, 4, 1, 0, 0, 0, true, '', '', '', new Uint32Array(0), new Uint32Array(0), '', false, '', '', '', '', '', '', '', '', '', '', '', Infinity, false, 0, false, '', '', '')) as {
        trace: { move_type: number; log_hr: number; accepted: boolean }[];
        final_pairwise: [number, number, number[][]][];
      };
      expect(out.trace.length).toBe(N);

      let mtMismatch = 0, accMismatch = 0, maxHR = 0, nAcc = 0;
      for (let i = 0; i < N; i++) {
        if ((out.trace[i].move_type === 5 ? 'alignBranch' : `?${out.trace[i].move_type}`) !== rec[i].moveType) mtMismatch++;
        if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
        maxHR = Math.max(maxHR, Math.abs(out.trace[i].log_hr - rec[i].logHR));
        if (out.trace[i].accepted) nAcc++;
      }
      // Final MSA: compare the Rust final pairwise to the runner's final history pairwise.
      let pwMismatch = 0;
      for (const [lo, hi, pairs] of out.final_pairwise) {
        const al = finalH.pairwise.get(lo, hi);
        const tsPairs = al ? al.getPairs() : [];
        if (tsPairs.length !== pairs.length || pairs.some((p, i) => p[0] !== tsPairs[i][0] || p[1] !== tsPairs[i][1])) pwMismatch++;
      }
      // eslint-disable-next-line no-console
      console.log(`[engine-alignbranch ${cse.name}] N=${N} accepted=${nAcc} mtMismatch=${mtMismatch} accMismatch=${accMismatch} maxHRΔ=${maxHR.toExponential(2)} pwMismatch=${pwMismatch}`);
      expect(mtMismatch).toBe(0);        // every move is alignBranch (matches the runner)
      expect(accMismatch).toBe(0);       // every accept decision matches
      expect(maxHR).toBeLessThan(1e-9);  // the augmented-MH logHR matches to ULP
      expect(pwMismatch).toBe(0);        // the final MSA (every branch's pairwise) is identical
      expect(nAcc).toBeGreaterThan(0);   // the Gibbs move actually fires + accepts
    });
  }
});

// P2 (triad kernel) — the 13-state Triad Forward pieces that unblock alignNode/SplitAndAlign.
// Rust ports (triad_elim, triad_forward+triad_traceback, triad_restore_null_state) must match TS
// (TriadElim / TriadForwardMatrix.traceback / TriadRestoreNullState) — the eliminated matrix
// cell-exact, and the two DISTINCT stochastic tracebacks bit-identical (same MT19937 seed →
// identical sampled path + logProb). The transition matrix (tkf92_triad_log_transition) is already
// validated; this pins the elimination + the two triad-specific rng conventions.
describe('P2 — Rust triad kernel == TS (TriadElim / Forward-traceback / RestoreNullState)', () => {
  const mod = getWasmModuleSync() as unknown as {
    engine_triad_elim?: (l: number, m: number, r: number, ey: number, ez: number) => Float64Array;
    engine_triad_forward_traceback?: (l: number, m: number, r: number, ey: number, ez: number, out: Uint8Array, seed: number) => string;
    engine_triad_restore?: (l: number, m: number, r: number, ey: number, ez: number, red: Uint8Array, seed: number) => string;
  } | null;
  if (!mod || typeof mod.engine_triad_elim !== 'function') {
    test.skip('WASM triad kernel unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const L = INDEL.lambda, M = INDEL.mu, R = INDEL.r;
  const EY = 0.3, EZ = 0.4;
  const params: TKF92Params = { sub: dnaGtr(), indel: INDEL };

  test('B: triad_elim matches TS TriadElim cell-exact (all 13×13, incl. −∞)', () => {
    const hmm = new TriadHMM(params, EY, EZ);
    const ts = TriadElim(hmm).getLogTransitionMatrix() as number[][];
    const rust = mod.engine_triad_elim!(L, M, R, EY, EZ);
    let maxΔ = 0, infMismatch = 0;
    for (let i = 0; i < 13; i++) {
      for (let j = 0; j < 13; j++) {
        const t = ts[i][j], u = rust[i * 13 + j];
        if (t === -Infinity || u === -Infinity) { if (t !== u) infMismatch++; }
        else maxΔ = Math.max(maxΔ, Math.abs(t - u));
      }
    }
    // eslint-disable-next-line no-console
    console.log(`[triad-elim] maxΔ=${maxΔ.toExponential(2)} infMismatch=${infMismatch}`);
    expect(infMismatch).toBe(0);
    expect(maxΔ).toBeLessThan(1e-12);
  });

  test('C: triad_forward+traceback path + logProb bit-identical to TS (same seed)', () => {
    const SEED = 24680;
    // A phi_ln SMIDE path → strip to the mid-symbol output (M=1,I=2,D=3).
    const phiLn = [0, 1, 1, 2, 3, 1, 4]; // S M M I D M E
    const output = phiLn.slice(1, -1);   // [1,1,2,3,1]
    const elim = TriadElim(new TriadHMM(params, EY, EZ));
    const fwd = new TriadForwardMatrix(elim, output as number[]);
    const rng = mersenneTwisterRNG(SEED);
    const ts = fwd.traceback(rng);
    const rust = JSON.parse(mod.engine_triad_forward_traceback!(L, M, R, EY, EZ, Uint8Array.from(output), SEED)) as { path: number[]; logProb: number };
    // eslint-disable-next-line no-console
    console.log(`[triad-fwd-tb] tsPath=[${ts.path}] rustPath=[${rust.path}] logProbΔ=${Math.abs(ts.logProb - rust.logProb).toExponential(2)}`);
    expect(rust.path).toEqual(ts.path);                       // identical reduced triad path
    expect(Math.abs(rust.logProb - ts.logProb)).toBeLessThan(1e-9);
  });

  test('D: triad_restore_null_state path + logProb bit-identical to TS (same seed)', () => {
    const SEED = 13579;
    // Use a reduced path produced by the forward traceback (a valid reduced triad path).
    const output = [1, 1, 2, 3, 1];
    const elim = TriadElim(new TriadHMM(params, EY, EZ));
    const reduced = new TriadForwardMatrix(elim, output).traceback(mersenneTwisterRNG(24680)).path;
    const hmm = new TriadHMM(params, EY, EZ);
    const ts = TriadRestoreNullState(hmm, reduced, mersenneTwisterRNG(SEED));
    const rust = JSON.parse(mod.engine_triad_restore!(L, M, R, EY, EZ, Uint8Array.from(reduced), SEED)) as { path: number[]; logProb: number };
    // eslint-disable-next-line no-console
    console.log(`[triad-restore] tsLen=${ts.path.length} rustLen=${rust.path.length} logProbΔ=${Math.abs(ts.logProb - rust.logProb).toExponential(2)}`);
    expect(rust.path).toEqual(ts.path);
    expect(Math.abs(rust.logProb - ts.logProb)).toBeLessThan(1e-9);
  });
});

// P2 (triad kernel) — SampleMidpoint stochastic core: the triad-then-restore pipeline that splits
// a branch's SMIDE path at a new midpoint node.  Rust sample_midpoint_core must reproduce TS
// SampleMidpoint bit-for-bit (same MT19937 seed → identical phi_lm, phi_mn, seqLen_m, logProb),
// confirming the EXACT draw ordering (ALL triad_traceback draws, THEN all restore-null draws).
describe('P2 — Rust sample_midpoint_core == TS SampleMidpoint (per branch, + reverse density)', () => {
  const mod = getWasmModuleSync() as unknown as {
    engine_sample_midpoint?: (l: number, m: number, r: number, tln: number, tlm: number, phi: Uint8Array, seed: number) => string;
    engine_log_sampled_midpoint_path_prob?: (l: number, m: number, r: number, tlm: number, tmn: number, phiLm: Uint8Array, phiMn: Uint8Array) => number;
  } | null;
  if (!mod || typeof mod.engine_sample_midpoint !== 'function' || typeof mod.engine_log_sampled_midpoint_path_prob !== 'function') {
    test.skip('WASM engine_sample_midpoint unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const SEED = 8675309;
  for (const cse of CASES) {
    test(`${cse.name}: per-branch SampleMidpoint (phi_lm/phi_mn/seqLen/logProb) bit-identical + reverse`, () => {
      const h = cse.hist();
      const params: TKF92Params = { sub: cse.rm(), indel: INDEL };
      const root = Math.max(...GetTreeNodes(h.tree));
      let branches = 0, phiMismatch = 0, maxLogΔ = 0, seqMismatch = 0, maxRevΔ = 0, maxSelfΔ = 0;
      const m = root + 1; // fresh midpoint id
      for (const bk of h.tree) {
        const [lo, hi] = parseBranch(bk);
        const [l, n] = branchAncDesc(lo, hi, h.tree, root); // l ancestor, n descendant
        const tLn = h.branchLength.get(bk)!;
        const tLm = tLn * 0.4;
        const tMn = tLn - tLm;
        const align = h.pairwise.get(l, n)!;
        const phiLn = MostProbableStatePath(align, h.seqLen.get(l)!, h.seqLen.get(n)!);
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        const [tsPhiLm, tsPhiMn, hM, tsLogProb] = SampleMidpoint(mersenneTwisterRNG(SEED) as any, l, m, n, h, phiLn, tLm, params);
        const rust = JSON.parse(mod.engine_sample_midpoint!(INDEL.lambda, INDEL.mu, INDEL.r, tLn, tLm, Uint8Array.from(phiLn), SEED)) as {
          phiLm: number[]; phiMn: number[]; seqLenM: number; logProb: number;
        };
        branches++;
        if (JSON.stringify(rust.phiLm) !== JSON.stringify(tsPhiLm) || JSON.stringify(rust.phiMn) !== JSON.stringify(tsPhiMn)) phiMismatch++;
        const tsSeqLenM = tsPhiLm.filter((s: number) => s === 1 || s === 2).length;
        if (rust.seqLenM !== tsSeqLenM) seqMismatch++;
        maxLogΔ = Math.max(maxLogΔ, Math.abs(rust.logProb - tsLogProb));
        // Reverse density: Rust vs TS logSampledMidpointPathProb (on the split history h_m), and vs
        // the sampler's own logProb (the algebraic inverse identity).
        const rustRev = mod.engine_log_sampled_midpoint_path_prob!(INDEL.lambda, INDEL.mu, INDEL.r, tLm, tMn, Uint8Array.from(tsPhiLm), Uint8Array.from(tsPhiMn));
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        const tsRev = logSampledMidpointPathProb(l, m, n, hM, phiLn as any, tsPhiLm, tsPhiMn, params);
        maxRevΔ = Math.max(maxRevΔ, Math.abs(rustRev - tsRev));
        maxSelfΔ = Math.max(maxSelfΔ, Math.abs(rustRev - tsLogProb));
      }
      // eslint-disable-next-line no-console
      console.log(`[sample-midpoint ${cse.name}] branches=${branches} phiMismatch=${phiMismatch} seqMismatch=${seqMismatch} maxLogΔ=${maxLogΔ.toExponential(2)} revΔ=${maxRevΔ.toExponential(2)} selfΔ=${maxSelfΔ.toExponential(2)}`);
      expect(branches).toBeGreaterThan(0);
      expect(phiMismatch).toBe(0);       // identical split paths (triad-then-restore draw order matches)
      expect(seqMismatch).toBe(0);
      expect(maxLogΔ).toBeLessThan(1e-9);
      expect(maxRevΔ).toBeLessThan(1e-9); // reverse density matches TS logSampledMidpointPathProb
      expect(maxSelfΔ).toBeLessThan(1e-9);// reverse density == sampler density (inverse identity)
    });
  }
});

// P2 (align-move) — the alignNode MOVE (Redelings-Suchard 3-star) end-to-end vs the REAL runMCMC.
// The heaviest orchestration: pick a degree-3 node, SamplePaths on its 3 branches, peel (1 STD +
// 1 DEG), rewind (AlignNodes for DEG + SplitAndAlign for STD), the AlignSubtree augmented-MH H-R.
// The Rust align_node_move must reproduce runMCMC {alignNode:1}, full envelope, burnIn:0: same
// selection, same accept decisions, same per-move logHR, and the SAME final MSA (pairwise).
describe('P2 — Rust engine alignNode chain == real runMCMC (--weight-node)', () => {
  const mod = getWasmModuleSync() as unknown as {
    engine_move_chain?: (j: string, q: Float64Array, pi: Float64Array, l: number, m: number, r: number, seed: number, n: number, wts: number, wbs: number, bound: number, blPrior: number, indelH: number, wKappa: number, wRate: number, wR: number, wAlignBranch: number, wAlignNode: number, wAlignSubtree: number, subtreeExpansionProb: number, wPruneGraft: number, maxRatio: number, maxSeqLen: number, maxBranchLen: number, wReattach: number, reattachK: number, pendantSigma: number, attachBeta: number, wNni: number, wNnia: number, realignOnlyWhenNecessary: boolean, subModelJson: string, gtrModelJson: string, gy94ModelJson: string, obsOff: Uint32Array, obsFlat: Uint32Array, mode2Json: string, indelOff: boolean, mixfragJson: string, raserJson: string, mutselJson: string, siteOmegaJson: string, branchOmegaJson: string, branchSiteOmegaJson: string, mutselSitesJson: string, catJson: string, partitionJson: string, cmixtureJson: string, mixdomJson: string, bandWidth: number, minimalRealignEnvelope: boolean, minimalEnvFlankErode: number, localEnvelope: boolean, adaptJson: string, x5Json: string, traitJson: string) => string;
  } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const SEED = 271828;
  const N = 40;
  for (const cse of CASES) {
    test(`${cse.name}: ${N}-iter alignNode trajectory + final MSA matches runMCMC`, async () => {
      const h0 = cse.hist();
      const rm = cse.rm();
      const params: TKF92Params = { sub: rm, indel: INDEL };
      const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
      let finalH: History = h0;
      await runMCMC(h0, {
        seed: SEED,
        numIterations: N,
        params,
        moveWeights: { alignNode: 1 },
        bandWidth: Infinity,
        thinning: 1,
        burnIn: 0,
        skipSampledHistoriesStorage: true,
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        onProposal: (_a: any, _b: any, _iter: number, moveType: string, accepted: boolean, _c: any, _d: any, logHR?: number) => {
          rec.push({ moveType, logHR: logHR ?? -Infinity, accepted });
        },
        onSample: (h: History) => { finalH = h; },
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
      } as any);
      expect(rec.length).toBe(N);

      const { q, pi } = qFlatAndPi(rm);
      const out = JSON.parse(mod.engine_move_chain!(serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N, 0, 0, 0.1, 0, 0, 0, 0, 0, 0, 1, 0, 0.5, 0, 2, Infinity, Infinity, 0, 4, 1, 0, 0, 0, true, '', '', '', new Uint32Array(0), new Uint32Array(0), '', false, '', '', '', '', '', '', '', '', '', '', '', Infinity, false, 0, false, '', '', '')) as {
        trace: { move_type: number; log_hr: number; accepted: boolean }[];
        final_pairwise: [number, number, number[][]][];
      };
      expect(out.trace.length).toBe(N);

      const mtName = (t: number) => (t === 6 ? 'alignNode' : `?${t}`);
      let mtMismatch = 0, accMismatch = 0, maxHR = 0, nAcc = 0;
      for (let i = 0; i < N; i++) {
        if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
        if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
        maxHR = Math.max(maxHR, Math.abs(out.trace[i].log_hr - rec[i].logHR));
        if (out.trace[i].accepted) nAcc++;
      }
      let pwMismatch = 0;
      for (const [lo, hi, pairs] of out.final_pairwise) {
        const al = finalH.pairwise.get(lo, hi);
        const tsPairs = al ? al.getPairs() : [];
        if (tsPairs.length !== pairs.length || pairs.some((p, i) => p[0] !== tsPairs[i][0] || p[1] !== tsPairs[i][1])) pwMismatch++;
      }
      // eslint-disable-next-line no-console
      console.log(`[engine-alignnode ${cse.name}] N=${N} accepted=${nAcc} mtMismatch=${mtMismatch} accMismatch=${accMismatch} maxHRΔ=${maxHR.toExponential(2)} pwMismatch=${pwMismatch}`);
      expect(mtMismatch).toBe(0);        // every move is alignNode
      expect(accMismatch).toBe(0);       // every accept decision matches the runner (incl. rejections)
      expect(maxHR).toBeLessThan(1e-9);  // the augmented-MH logHR matches to ULP
      expect(pwMismatch).toBe(0);        // the final MSA (every branch's pairwise) is identical
      // Accepts are a property of the fixture+seed, not the parity: the small DNA fixture rejects
      // all 40 (TS agrees — accMismatch=0), while the protein fixture accepts some — proving the
      // accept path (SplitAndAlign install + rebuild) is exercised bit-identically.
      if (cse.name.includes('protein')) expect(nAcc).toBeGreaterThan(0);
    });
  }
});

// P2 (align-move) — SampleSubtree: the random connected-subtree sampler that alignSubtree uses to
// pick the realign region.  Its rng (branch pick + a variable-length growth loop + a Fisher-Yates
// shuffle) must match TS bit-for-bit so alignSubtree stays synchronized.  Over many seeds × p,
// Rust engine_sample_subtree must reproduce TS SampleSubtree exactly (subtree branches, root, and
// the leaf ORDER — the shuffle is load-bearing).
describe('P2 — Rust sample_subtree == TS SampleSubtree (many seeds)', () => {
  const mod = getWasmModuleSync() as unknown as {
    engine_sample_subtree?: (j: string, p: number, seed: number) => string;
  } | null;
  if (!mod || typeof mod.engine_sample_subtree !== 'function') {
    test.skip('WASM engine_sample_subtree unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  for (const cse of CASES) {
    for (const p of [0.3, 0.6]) {
      test(`${cse.name} p=${p}: sample_subtree matches TS over 30 seeds`, () => {
        const h = cse.hist();
        const json = serializeHistory(h);
        let checked = 0, subtreeMismatch = 0, rootMismatch = 0, leafMismatch = 0;
        for (let seed = 1; seed <= 30; seed++) {
          const [tsSub, tsRoot, tsLeaves] = SampleSubtree(mersenneTwisterRNG(seed), h.tree, p);
          const rust = JSON.parse(mod.engine_sample_subtree!(json, p, seed)) as { subtree: [number, number][]; root: number; leaves: number[] };
          checked++;
          // subtree: compare as sorted (lo,hi) pair sets.
          const tsPairs = [...tsSub].map((bk) => parseBranch(bk)).sort((a, b) => a[0] - b[0] || a[1] - b[1]);
          const rustPairs = [...rust.subtree].sort((a, b) => a[0] - b[0] || a[1] - b[1]);
          if (JSON.stringify(tsPairs) !== JSON.stringify(rustPairs)) subtreeMismatch++;
          if (rust.root !== tsRoot) rootMismatch++;
          if (JSON.stringify(rust.leaves) !== JSON.stringify(tsLeaves)) leafMismatch++;
        }
        // eslint-disable-next-line no-console
        console.log(`[sample-subtree ${cse.name} p=${p}] seeds=${checked} subtreeMismatch=${subtreeMismatch} rootMismatch=${rootMismatch} leafMismatch=${leafMismatch}`);
        expect(subtreeMismatch).toBe(0);
        expect(rootMismatch).toBe(0);
        expect(leafMismatch).toBe(0);
      });
    }
  }
});

// P2 (align-move) — the general alignSubtree MOVE (random-subtree realign) end-to-end vs the REAL
// runMCMC.  Exercises SampleSubtree + the general N-iter peel/rewind.  The Rust align_subtree_move
// must reproduce runMCMC {alignSubtree:1}, full envelope, burnIn:0: same selection, same accept
// decisions (incl. structural rejects when the sampled subtree has <2 leaves), same per-move logHR
// (where finite), and the SAME final MSA.
describe('P2 — Rust engine alignSubtree chain == real runMCMC (--weight-subtree)', () => {
  const mod = getWasmModuleSync() as unknown as {
    engine_move_chain?: (j: string, q: Float64Array, pi: Float64Array, l: number, m: number, r: number, seed: number, n: number, wts: number, wbs: number, bound: number, blPrior: number, indelH: number, wKappa: number, wRate: number, wR: number, wAlignBranch: number, wAlignNode: number, wAlignSubtree: number, subtreeExpansionProb: number, wPruneGraft: number, maxRatio: number, maxSeqLen: number, maxBranchLen: number, wReattach: number, reattachK: number, pendantSigma: number, attachBeta: number, wNni: number, wNnia: number, realignOnlyWhenNecessary: boolean, subModelJson: string, gtrModelJson: string, gy94ModelJson: string, obsOff: Uint32Array, obsFlat: Uint32Array, mode2Json: string, indelOff: boolean, mixfragJson: string, raserJson: string, mutselJson: string, siteOmegaJson: string, branchOmegaJson: string, branchSiteOmegaJson: string, mutselSitesJson: string, catJson: string, partitionJson: string, cmixtureJson: string, mixdomJson: string, bandWidth: number, minimalRealignEnvelope: boolean, minimalEnvFlankErode: number, localEnvelope: boolean, adaptJson: string, x5Json: string, traitJson: string) => string;
  } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const SEED = 161803;
  const N = 40;
  const EXP = 0.5;
  for (const cse of CASES) {
    test(`${cse.name}: ${N}-iter alignSubtree trajectory + final MSA matches runMCMC`, async () => {
      const h0 = cse.hist();
      const rm = cse.rm();
      const params: TKF92Params = { sub: rm, indel: INDEL };
      const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
      let finalH: History = h0;
      await runMCMC(h0, {
        seed: SEED,
        numIterations: N,
        params,
        moveWeights: { alignSubtree: 1 },
        subtreeExpansionProb: EXP,
        bandWidth: Infinity,
        thinning: 1,
        burnIn: 0,
        skipSampledHistoriesStorage: true,
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        onProposal: (_a: any, _b: any, _iter: number, moveType: string, accepted: boolean, _c: any, _d: any, logHR?: number) => {
          rec.push({ moveType, logHR: logHR ?? -Infinity, accepted });
        },
        onSample: (h: History) => { finalH = h; },
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
      } as any);
      expect(rec.length).toBe(N);

      const { q, pi } = qFlatAndPi(rm);
      const out = JSON.parse(mod.engine_move_chain!(serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N, 0, 0, 0.1, 0, 0, 0, 0, 0, 0, 0, 1, EXP, 0, 2, Infinity, Infinity, 0, 4, 1, 0, 0, 0, true, '', '', '', new Uint32Array(0), new Uint32Array(0), '', false, '', '', '', '', '', '', '', '', '', '', '', Infinity, false, 0, false, '', '', '')) as {
        trace: { move_type: number; log_hr: number; accepted: boolean }[];
        final_pairwise: [number, number, number[][]][];
      };
      expect(out.trace.length).toBe(N);

      const mtName = (t: number) => (t === 7 ? 'alignSubtree' : `?${t}`);
      let mtMismatch = 0, accMismatch = 0, maxHR = 0, nAcc = 0, finiteHR = 0;
      for (let i = 0; i < N; i++) {
        if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
        if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
        // logHR may be −∞ on structural rejects (subtree with <2 leaves) — compare only finite pairs.
        if (Number.isFinite(out.trace[i].log_hr) && Number.isFinite(rec[i].logHR)) {
          maxHR = Math.max(maxHR, Math.abs(out.trace[i].log_hr - rec[i].logHR));
          finiteHR++;
        } else {
          // both must be non-finite (structural or degenerate reject) — agree on that
          expect(Number.isFinite(out.trace[i].log_hr)).toBe(Number.isFinite(rec[i].logHR));
        }
        if (out.trace[i].accepted) nAcc++;
      }
      let pwMismatch = 0;
      for (const [lo, hi, pairs] of out.final_pairwise) {
        const al = finalH.pairwise.get(lo, hi);
        const tsPairs = al ? al.getPairs() : [];
        if (tsPairs.length !== pairs.length || pairs.some((p, i) => p[0] !== tsPairs[i][0] || p[1] !== tsPairs[i][1])) pwMismatch++;
      }
      // eslint-disable-next-line no-console
      console.log(`[engine-alignsubtree ${cse.name}] N=${N} accepted=${nAcc} mtMismatch=${mtMismatch} accMismatch=${accMismatch} finiteHR=${finiteHR} maxHRΔ=${maxHR.toExponential(2)} pwMismatch=${pwMismatch}`);
      expect(mtMismatch).toBe(0);
      expect(accMismatch).toBe(0);
      expect(maxHR).toBeLessThan(1e-9);
      expect(pwMismatch).toBe(0);
      expect(nAcc).toBeGreaterThan(0);   // NON-VACUITY guard: the move must actually ACCEPT (else
                                         // accMismatch=0 is trivially met by both sides rejecting).
    });
  }
});

// An 8-taxon protein fixture — richer internal-node / candidate structure to stress the
// attachment enumeration + orientation (Increment A of the pruneGraft topology-move port).
function gappedProt8(): History {
  return parseTreeAndMSA(
    '(((A:0.6,B:0.5)P:0.4,(C:0.9,D:0.3)Q:0.3)U:0.4,((E:0.5,F:0.6)R2:0.4,(G:0.8,H:0.7)S2:0.3)V:0.4)W;',
    new Map([
      ['A', 'MKV-LSTIC'], ['B', 'M-VALSTIC'], ['C', 'MKVALST-C'], ['D', 'MKVAL-TIC'],
      ['E', '-KVALSTIC'], ['F', 'MKVA-STIC'], ['G', 'MKVALSTI-'], ['H', 'MK-ALSTIC'],
    ]), protAlpha).history;
}

describe('P2 — Rust engine_propose_attachment_point == TS proposeAttachmentPoint (uniform)', () => {
  const mod = getWasmModuleSync() as unknown as {
    engine_propose_attachment_point?: (j: string, seed: number) => string;
  } | null;
  if (!mod || typeof mod.engine_propose_attachment_point !== 'function') {
    test.skip('WASM engine_propose_attachment_point unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const attCases: Array<{ name: string; hist: () => History }> = [
    { name: 'gapped DNA', hist: gappedDna },
    { name: 'gapped protein (6-taxon)', hist: gappedProt },
    { name: 'gapped protein (8-taxon)', hist: gappedProt8 },
  ];
  for (const cse of attCases) {
    test(`${cse.name}: (j,x,i,k,l,n) bit-identical over many seeds`, () => {
      const h = cse.hist();
      const N = 200;
      let nNull = 0, mismatch = 0, nProposed = 0;
      for (let s = 1; s <= N; s++) {
        const seed = s * 2654435761 >>> 0;   // spread seeds over the u32 range
        const ts = proposeAttachmentPoint(mersenneTwisterRNG(seed), h, false);
        const rustStr = mod.engine_propose_attachment_point!(serializeHistory(h), seed);
        const rust = rustStr === 'null' ? null : JSON.parse(rustStr) as
          { j: number; x: number; i: number; k: number; l: number; n: number };
        if (ts === null) {
          nNull++;
          if (rust !== null) mismatch++;   // TS None but Rust Some
          continue;
        }
        nProposed++;
        if (rust === null) { mismatch++; continue; }
        if (rust.j !== ts.j || rust.x !== ts.x || rust.i !== ts.i
            || rust.k !== ts.k || rust.l !== ts.l || rust.n !== ts.n) {
          mismatch++;
        }
      }
      // eslint-disable-next-line no-console
      console.log(`[engine-attach ${cse.name}] N=${N} proposed=${nProposed} null=${nNull} mismatch=${mismatch}`);
      expect(mismatch).toBe(0);
      expect(nProposed).toBeGreaterThan(0);   // the enumeration actually produces candidates
    });
  }
});

describe('P2 — Rust prune_graft_forward == TS pruneGraftForward (SPR breakdown + h′)', () => {
  const mod = getWasmModuleSync() as unknown as {
    engine_prune_graft_forward?: (
      j: string, i: number, jn: number, x: number, l: number, n: number,
      lLm: number, lMx: number, q: Float64Array, pi: Float64Array,
      lambda: number, mu: number, r: number, seed: number,
    ) => string;
    engine_propose_attachment_point?: (j: string, seed: number) => string;
  } | null;
  if (!mod || typeof mod.engine_prune_graft_forward !== 'function') {
    test.skip('WASM engine_prune_graft_forward unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const pgCases: Array<{ name: string; hist: () => History; rm: () => DenseRateMatrix }> = [
    { name: 'gapped DNA (4-taxon)', hist: gappedDna, rm: dnaGtr },
    { name: 'gapped protein (6-taxon)', hist: gappedProt, rm: protGtr },
    { name: 'gapped protein (8-taxon)', hist: gappedProt8, rm: protGtr },
  ];
  for (const cse of pgCases) {
    test(`${cse.name}: forward breakdown + h′ bit-identical over many seeds`, async () => {
      const h = cse.hist();
      const rm = cse.rm();
      const params: TKF92Params = { sub: rm, indel: INDEL };
      const { q, pi } = qFlatAndPi(rm);
      const N = 60;
      let nValid = 0, nInvalid = 0, mismatch = 0;
      let maxDensityD = 0, maxLLD = 0, maxLenD = 0, pwMismatch = 0, branchMismatch = 0;
      for (let s = 1; s <= N; s++) {
        const attSeed = (s * 2246822519) >>> 0;
        const att = proposeAttachmentPoint(mersenneTwisterRNG(attSeed), h, false);
        if (att === null) continue;
        const { i, j, x, l, n } = att;
        const lenLn = h.branchLength.get(makeBranchKey(l, n))!;
        const lenJx = h.branchLength.get(makeBranchKey(j, x))!;
        const l_lm = 0.37 * lenLn;
        const l_mx = lenJx;                 // inherited pendant (deterministic, no rng)
        const fwdSeed = (s * 40503 + 12345) >>> 0;
        const ts = await pruneGraftForward(mersenneTwisterRNG(fwdSeed) as any, i, j, x, l, n, h, l_lm, l_mx, params);
        const rustStr = mod.engine_prune_graft_forward!(serializeHistory(h), i, j, x, l, n, l_lm, l_mx, q, pi, INDEL.lambda, INDEL.mu, INDEL.r, fwdSeed);
        const rust = JSON.parse(rustStr) as {
          logProbSampledPaths: number; logProbSampledPathsPrime: number;
          logProbMidFwd: number; logProbMidRev: number;
          logLHPrime: number | null; logLHistory: number | null; valid: boolean;
          lenLn: number; lenIk: number;
          branches: [number, number, number][];
          pairwise: { lo: number; hi: number; pairs: number[][] }[];
        };
        if (ts.valid !== rust.valid) { mismatch++; continue; }
        if (!ts.valid) { nInvalid++; continue; }
        nValid++;
        // Density fields (tkf92 transitions + hypergeom) are bit-identical via detmath.
        maxDensityD = Math.max(maxDensityD,
          Math.abs(ts.logProbSampledPaths - rust.logProbSampledPaths),
          Math.abs(ts.destLiftSum - rust.logProbSampledPathsPrime),
          Math.abs(ts.logProbMidFwd - rust.logProbMidFwd),
          Math.abs(ts.logProbMidRev - rust.logProbMidRev));
        // Target logL (probspace Felsenstein) is machine-precise (~1e-9), not bit-identical.
        maxLLD = Math.max(maxLLD,
          Math.abs((ts.logLHPrime as number) - (rust.logLHPrime as number)),
          Math.abs((ts.logLHistory as number) - (rust.logLHistory as number)));
        maxLenD = Math.max(maxLenD, Math.abs(ts.lenLn - rust.lenLn), Math.abs(ts.lenIk - rust.lenIk));
        // h′ topology + branch lengths.
        const tsBr = new Map<string, number>();
        for (const bk of ts.h_prime.tree) { const [lo, hi] = parseBranch(bk); tsBr.set(`${lo},${hi}`, ts.h_prime.branchLength.get(bk)!); }
        const ruBr = new Map<string, number>();
        for (const [lo, hi, len] of rust.branches) ruBr.set(`${lo},${hi}`, len);
        if (tsBr.size !== ruBr.size) branchMismatch++;
        else for (const [key, len] of tsBr) {
          if (!ruBr.has(key) || Math.abs(ruBr.get(key)! - len) > 1e-12) { branchMismatch++; break; }
        }
        // h′ pairwise (canonical).
        const ruPw = new Map<string, number[][]>();
        for (const pw of rust.pairwise) ruPw.set(`${pw.lo},${pw.hi}`, pw.pairs);
        for (const bk of ts.h_prime.tree) {
          const [lo, hi] = parseBranch(bk);
          const al = ts.h_prime.pairwise.get(lo, hi);
          const tsPairs = al ? al.getPairs() : [];
          const ruPairs = ruPw.get(`${lo},${hi}`) ?? [];
          if (tsPairs.length !== ruPairs.length
              || tsPairs.some((p, k) => p[0] !== ruPairs[k][0] || p[1] !== ruPairs[k][1])) { pwMismatch++; break; }
        }
      }
      // eslint-disable-next-line no-console
      console.log(`[engine-pgforward ${cse.name}] valid=${nValid} invalid=${nInvalid} mismatch=${mismatch} maxDensityΔ=${maxDensityD.toExponential(2)} maxLLΔ=${maxLLD.toExponential(2)} maxLenΔ=${maxLenD.toExponential(2)} branchMismatch=${branchMismatch} pwMismatch=${pwMismatch}`);
      expect(mismatch).toBe(0);
      expect(nValid).toBeGreaterThan(0);
      expect(maxDensityD).toBeLessThan(1e-9);
      expect(maxLLD).toBeLessThan(1e-6);
      expect(maxLenD).toBeLessThan(1e-12);
      expect(branchMismatch).toBe(0);
      expect(pwMismatch).toBe(0);
    });
  }
});

describe('P2 — Rust engine pruneGraft chain == real runMCMC (--weight-pg, cap live @ ratio=2)', () => {
  const mod = getWasmModuleSync() as unknown as {
    engine_move_chain?: (j: string, q: Float64Array, pi: Float64Array, l: number, m: number, r: number, seed: number, n: number, wts: number, wbs: number, bound: number, blPrior: number, indelH: number, wKappa: number, wRate: number, wR: number, wAlignBranch: number, wAlignNode: number, wAlignSubtree: number, subtreeExpansionProb: number, wPruneGraft: number, maxRatio: number, maxSeqLen: number, maxBranchLen: number, wReattach: number, reattachK: number, pendantSigma: number, attachBeta: number, wNni: number, wNnia: number, realignOnlyWhenNecessary: boolean, subModelJson: string, gtrModelJson: string, gy94ModelJson: string, obsOff: Uint32Array, obsFlat: Uint32Array, mode2Json: string, indelOff: boolean, mixfragJson: string, raserJson: string, mutselJson: string, siteOmegaJson: string, branchOmegaJson: string, branchSiteOmegaJson: string, mutselSitesJson: string, catJson: string, partitionJson: string, cmixtureJson: string, mixdomJson: string, bandWidth: number, minimalRealignEnvelope: boolean, minimalEnvFlankErode: number, localEnvelope: boolean, adaptJson: string, x5Json: string, traitJson: string) => string;
  } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const SEED = 90210, N = 120, RATE = 10;
  const mtName = (t: number) => (t === 0 ? 'treeScale' : t === 1 ? 'branchSlide' : t === 8 ? 'pruneGraft' : `?${t}`);
  // Include the 8-taxon protein fixture — more internal edges ⇒ pruneGraft actually fires + accepts.
  const pgChainCases: Array<{ name: string; hist: () => History; rm: () => DenseRateMatrix }> = [
    { name: 'gapped DNA (4-taxon)', hist: gappedDna, rm: dnaGtr },   // fixture-matrix rung (B5)
    { name: 'gapped protein (6-taxon)', hist: gappedProt, rm: protGtr },
    { name: 'gapped protein (8-taxon)', hist: gappedProt8, rm: protGtr },
  ];
  for (const cse of pgChainCases) {
    test(`${cse.name}: ${N}-iter pruneGraft+treeScale+branchSlide trajectory + final topology/MSA matches runMCMC`, async () => {
      const h0 = cse.hist();
      const rm = cse.rm();
      const params: TKF92Params = { sub: rm, indel: INDEL };
      const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
      let finalH: History = h0;
      await runMCMC(h0, {
        seed: SEED, numIterations: N, params,
        moveWeights: { pruneGraft: 1, treeScale: 1, branchSlide: 1 },
        priorTerms: [exponentialBranchLengthPrior(RATE)],
        bandWidth: Infinity, thinning: 1, burnIn: 0, logScaleBound: 0.1,
        skipSampledHistoriesStorage: true,
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        onProposal: (_a: any, _b: any, _iter: number, moveType: string, accepted: boolean, _c: any, _d: any, logHR?: number) => {
          rec.push({ moveType, logHR: logHR ?? -Infinity, accepted });
        },
        onSample: (h: History) => { finalH = h; },
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
      } as any);
      expect(rec.length).toBe(N);

      const { q, pi } = qFlatAndPi(rm);
      // wPruneGraft=1, wts=1, wbs=1, bl-prior=10, ratio=2 (runMCMC default), seqLen/branchLen caps off.
      const out = JSON.parse(mod.engine_move_chain!(serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N, 1, 1, 0.1, RATE, 0, 0, 0, 0, 0, 0, 0, 0.5, 1, 2, Infinity, Infinity, 0, 4, 1, 0, 0, 0, true, '', '', '', new Uint32Array(0), new Uint32Array(0), '', false, '', '', '', '', '', '', '', '', '', '', '', Infinity, false, 0, false, '', '', '')) as {
        trace: { move_type: number; log_hr: number; accepted: boolean }[];
        final_branch_lengths: [number, number, number][];
        final_pairwise: [number, number, number[][]][];
      };
      expect(out.trace.length).toBe(N);

      let mtMismatch = 0, accMismatch = 0, maxHR = 0, nAccPG = 0, nPG = 0;
      for (let i = 0; i < N; i++) {
        if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
        if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
        if (Number.isFinite(out.trace[i].log_hr) && Number.isFinite(rec[i].logHR)) {
          maxHR = Math.max(maxHR, Math.abs(out.trace[i].log_hr - rec[i].logHR));
        } else {
          // both must be non-finite (a structural / zero-density reject) — else a real mismatch.
          if (Number.isFinite(out.trace[i].log_hr) !== Number.isFinite(rec[i].logHR)) accMismatch++;
        }
        if (rec[i].moveType === 'pruneGraft') { nPG++; if (rec[i].accepted) nAccPG++; }
      }
      // Final topology (branch-key set) + branch lengths.
      const tsBr = new Map<string, number>();
      for (const bk of finalH.tree) { const [a, b] = parseBranch(bk); tsBr.set(`${a},${b}`, finalH.branchLength.get(bk)!); }
      let branchMismatch = 0, maxBL = 0;
      const ruBr = new Map<string, number>();
      for (const [a, b, len] of out.final_branch_lengths) ruBr.set(`${a},${b}`, len);
      if (tsBr.size !== ruBr.size) branchMismatch++;
      for (const [key, len] of tsBr) {
        if (!ruBr.has(key)) { branchMismatch++; continue; }
        maxBL = Math.max(maxBL, Math.abs(ruBr.get(key)! - len));
      }
      // Final MSA (every branch's pairwise).
      let pwMismatch = 0;
      for (const [lo, hi, pairs] of out.final_pairwise) {
        const al = finalH.pairwise.get(lo, hi);
        const tsPairs = al ? al.getPairs() : [];
        if (tsPairs.length !== pairs.length || pairs.some((p, i) => p[0] !== tsPairs[i][0] || p[1] !== tsPairs[i][1])) pwMismatch++;
      }
      // eslint-disable-next-line no-console
      console.log(`[engine-prunegraft ${cse.name}] N=${N} pg=${nPG} pgAccepted=${nAccPG} mtMismatch=${mtMismatch} accMismatch=${accMismatch} maxHRΔ=${maxHR.toExponential(2)} branchMismatch=${branchMismatch} maxBLΔ=${maxBL.toExponential(2)} pwMismatch=${pwMismatch}`);
      expect(mtMismatch).toBe(0);
      expect(accMismatch).toBe(0);
      expect(maxHR).toBeLessThan(1e-6);          // logSub ~1e-9 propagated through the MTM weights
      expect(branchMismatch).toBe(0);            // final topology (branch-key SET) identical
      expect(maxBL).toBeLessThan(1e-9);
      expect(pwMismatch).toBe(0);                // final MSA identical
      expect(nPG).toBeGreaterThan(0);            // pruneGraft actually fired
      // NON-VACUITY (B1): pruneGraft must actually ACCEPT (else the surgery + final-state parity
      // pass vacuously).  Protein-only — a 4-taxon DNA tree may reject all in N iters (few edges /
      // weak signal), like the alignNode DNA case; the 4-taxon rung still validates selection +
      // the reject-path rng budget + any accepted treeScale/branchSlide.
      if (cse.name.includes('protein')) expect(nAccPG).toBeGreaterThan(0);
    });
  }
});

// §A0 Seam-1b Inc 1 — Electric Monk (--electric-monk): the indel model is OFF ⇒ the resident
// IndelFactor is ConstantZero (logIndel ≡ 0).  The engine chain with indel_off=TRUE (kept moves =
// pruneGraft MT8 + nni MT10 + treeScale + branchSlide; the realigning moves carry weight 0, exactly
// ELECTRIC_MONK_DISABLED_MOVES applied caller-side so selectMove stays in rng lockstep) must match
// runMCMC with the electricMonkIndelTarget() 'indel-pairhmm' override, BIT-FOR-BIT.  This exercises the
// Inc-0 IndelFactor threading through the target re-score AND the prune_graft_forward weight bypass
// (6841/6843, the ACTIVE weight-indel path under EM): both sides score logSub + 0 for the weight.
// TS's pruneGraftForward computes logLHPrime = logTarget(h) with the override ⇒ indel 0, matching
// the engine's indel_factor.log_indel = ConstantZero = 0.
describe('P2 §A0-Inc1 — Rust engine Electric Monk (indel_off) chain == real runMCMC {electricMonkIndelTarget}', () => {
  const mod = getWasmModuleSync() as unknown as {
    engine_move_chain?: (j: string, q: Float64Array, pi: Float64Array, l: number, m: number, r: number, seed: number, n: number, wts: number, wbs: number, bound: number, blPrior: number, indelH: number, wKappa: number, wRate: number, wR: number, wAlignBranch: number, wAlignNode: number, wAlignSubtree: number, subtreeExpansionProb: number, wPruneGraft: number, maxRatio: number, maxSeqLen: number, maxBranchLen: number, wReattach: number, reattachK: number, pendantSigma: number, attachBeta: number, wNni: number, wNnia: number, realignOnlyWhenNecessary: boolean, subModelJson: string, gtrModelJson: string, gy94ModelJson: string, obsOff: Uint32Array, obsFlat: Uint32Array, mode2Json: string, indelOff: boolean, mixfragJson: string, raserJson: string, mutselJson: string, siteOmegaJson: string, branchOmegaJson: string, branchSiteOmegaJson: string, mutselSitesJson: string, catJson: string, partitionJson: string, cmixtureJson: string, mixdomJson: string, bandWidth: number, minimalRealignEnvelope: boolean, minimalEnvFlankErode: number, localEnvelope: boolean, adaptJson: string, x5Json: string, traitJson: string) => string;
  } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const SEED = 71077, N = 120, RATE = 10;
  const mtName = (t: number) => (t === 0 ? 'treeScale' : t === 1 ? 'branchSlide' : t === 8 ? 'pruneGraft' : t === 10 ? 'nni' : `?${t}`);
  const emCases: Array<{ name: string; hist: () => History; rm: () => DenseRateMatrix }> = [
    { name: 'gapped DNA (4-taxon)', hist: gappedDna, rm: dnaGtr },
    { name: 'gapped protein (6-taxon)', hist: gappedProt, rm: protGtr },
    { name: 'gapped protein (8-taxon)', hist: gappedProt8, rm: protGtr },
  ];
  for (const cse of emCases) {
    test(`${cse.name}: ${N}-iter EM (indel-off) pruneGraft+nni+treeScale+branchSlide matches runMCMC`, async () => {
      const h0 = cse.hist();
      const rm = cse.rm();
      const params: TKF92Params = { sub: rm, indel: INDEL };
      const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
      let finalH: History = h0;
      await runMCMC(h0, {
        seed: SEED, numIterations: N, params,
        moveWeights: { pruneGraft: 1, nni: 1, treeScale: 1, branchSlide: 1 },
        priorTerms: [electricMonkIndelTarget(), exponentialBranchLengthPrior(RATE)],
        bandWidth: Infinity, thinning: 1, burnIn: 0, logScaleBound: 0.1,
        skipSampledHistoriesStorage: true,
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        onProposal: (_a: any, _b: any, _iter: number, moveType: string, accepted: boolean, _c: any, _d: any, logHR?: number) => {
          rec.push({ moveType, logHR: logHR ?? -Infinity, accepted });
        },
        onSample: (h: History) => { finalH = h; },
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
      } as any);
      expect(rec.length).toBe(N);

      const { q, pi } = qFlatAndPi(rm);
      // wPruneGraft=1, wNni=1, wts=1, wbs=1, bl-prior=RATE, ratio=2; indelOff=TRUE (the final arg).
      const out = JSON.parse(mod.engine_move_chain!(serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N, 1, 1, 0.1, RATE, 0, 0, 0, 0, 0, 0, 0, 0.5, 1, 2, Infinity, Infinity, 0, 4, 1, 0, 1, 0, true, '', '', '', new Uint32Array(0), new Uint32Array(0), '', true, '', '', '', '', '', '', '', '', '', '', '', Infinity, false, 0, false, '', '', '')) as {
        trace: { move_type: number; log_hr: number; accepted: boolean }[];
        final_branch_lengths: [number, number, number][];
        final_pairwise: [number, number, number[][]][];
      };
      expect(out.trace.length).toBe(N);

      let mtMismatch = 0, accMismatch = 0, maxHR = 0, nAccTopo = 0, nTopo = 0;
      for (let i = 0; i < N; i++) {
        if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
        if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
        if (Number.isFinite(out.trace[i].log_hr) && Number.isFinite(rec[i].logHR)) {
          maxHR = Math.max(maxHR, Math.abs(out.trace[i].log_hr - rec[i].logHR));
        } else if (Number.isFinite(out.trace[i].log_hr) !== Number.isFinite(rec[i].logHR)) {
          accMismatch++;
        }
        if (rec[i].moveType === 'pruneGraft' || rec[i].moveType === 'nni') { nTopo++; if (rec[i].accepted) nAccTopo++; }
      }
      // Final topology (branch-key set) + branch lengths.
      const tsBr = new Map<string, number>();
      for (const bk of finalH.tree) { const [a, b] = parseBranch(bk); tsBr.set(`${a},${b}`, finalH.branchLength.get(bk)!); }
      let branchMismatch = 0, maxBL = 0;
      const ruBr = new Map<string, number>();
      for (const [a, b, len] of out.final_branch_lengths) ruBr.set(`${a},${b}`, len);
      if (tsBr.size !== ruBr.size) branchMismatch++;
      for (const [key, len] of tsBr) {
        if (!ruBr.has(key)) { branchMismatch++; continue; }
        maxBL = Math.max(maxBL, Math.abs(ruBr.get(key)! - len));
      }
      // Final MSA (every branch's pairwise).
      let pwMismatch = 0;
      for (const [lo, hi, pairs] of out.final_pairwise) {
        const al = finalH.pairwise.get(lo, hi);
        const tsPairs = al ? al.getPairs() : [];
        if (tsPairs.length !== pairs.length || pairs.some((p, i) => p[0] !== tsPairs[i][0] || p[1] !== tsPairs[i][1])) pwMismatch++;
      }
      // eslint-disable-next-line no-console
      console.log(`[engine-electric-monk ${cse.name}] N=${N} topo=${nTopo} topoAccepted=${nAccTopo} mtMismatch=${mtMismatch} accMismatch=${accMismatch} maxHRΔ=${maxHR.toExponential(2)} branchMismatch=${branchMismatch} maxBLΔ=${maxBL.toExponential(2)} pwMismatch=${pwMismatch}`);
      expect(mtMismatch).toBe(0);
      expect(accMismatch).toBe(0);
      expect(maxHR).toBe(0);                      // EXACTLY 0.00e+0 — indel ≡ 0 both sides, logSub bit-identical (post Class-A–F residual elimination)
      expect(branchMismatch).toBe(0);
      expect(maxBL).toBe(0);                      // final branch lengths bit-identical
      expect(pwMismatch).toBe(0);
      expect(nTopo).toBeGreaterThan(0);          // pruneGraft/nni actually fired
      if (cse.name.includes('protein')) expect(nAccTopo).toBeGreaterThan(0);  // non-vacuity
    });
  }
});

// §A0 Seam-1b Inc 2a — VALUE gate for the MixFrag IndelOverride kernels (rust/src/mixfrag.rs): the Rust
// engine_mixfrag_indel_score scores any History bit-identically to the TS mixfragIndelScore (the --mixfrag
// 'indel-pairhmm' override).  Validates the 3 ported kernels (mixfragPairTransLog / logMixFragPairGapProb's
// 2D-forward DP / mixfragMarginalLengthLogProb's phase-type DP) + the per-branch/per-node assembly IN
// ISOLATION — no chain, no IndelFactor::Override threading (that's Inc 2b).
describe('P2 §A0-Inc2a — Rust engine_mixfrag_indel_score == TS mixfragIndelScore (--mixfrag override)', () => {
  const mod = getWasmModuleSync() as unknown as {
    engine_mixfrag_indel_score?: (j: string, l: number, m: number, exts: Float64Array, weights: Float64Array) => number;
    engine_log_indel?: (j: string, l: number, m: number, r: number) => number;
  } | null;
  if (!mod || typeof mod.engine_mixfrag_indel_score !== 'function') {
    test.skip('WASM engine_mixfrag_indel_score unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const mfCases: Array<{ name: string; hist: () => History; rm: () => DenseRateMatrix }> = [
    { name: 'gapped DNA (4-taxon)', hist: gappedDna, rm: dnaGtr },
    { name: 'gapped protein (6-taxon)', hist: gappedProt, rm: protGtr },
    { name: 'gapped protein (8-taxon)', hist: gappedProt8, rm: protGtr },
  ];
  const mix = MIXFRAG_F2_PFAM;
  // The production TS path: the mixfragIndelTarget's 'indel-pairhmm' override IS mixfragIndelScore.
  const override = mixfragIndelTarget({ mixture: mix }).likelihoodFactorOverrides!.get('indel-pairhmm')!;
  for (const cse of mfCases) {
    test(`${cse.name}: MixFrag indel score bit-identical (F=2 PFAM mixture)`, async () => {
      const h0 = cse.hist();
      const rm = cse.rm();
      const tsScore = await override(h0, { sub: rm, indel: INDEL } as TKF92Params, new Map());
      const engineScore = mod.engine_mixfrag_indel_score!(serializeHistory(h0), INDEL.lambda, INDEL.mu, new Float64Array(mix.exts), new Float64Array(mix.weights));
      // eslint-disable-next-line no-console
      console.log(`[engine-mixfrag ${cse.name}] engine=${engineScore} ts=${tsScore} Δ=${Math.abs(engineScore - tsScore).toExponential(2)}`);
      expect(Number.isFinite(engineScore)).toBe(true);
      expect(Math.abs(engineScore - tsScore)).toBe(0);   // EXACTLY 0.00e+0 — same detm-libm ops, same order
    });
  }
  // F=1 reduction (secondary, machine-precision): a single-fragtype mixture {[r],[1]} reduces to the base
  // TKF92 logIndel — the DP-vs-2F1 / phase-type-vs-geometric equivalence is machine-precision, not byte.
  if (typeof mod.engine_log_indel === 'function') {
    test('F=1 reduction: MixFrag {[r],[1]} ≈ base TKF92 logIndel (machine precision)', async () => {
      const j = serializeHistory(gappedProt());
      const mixScore = mod.engine_mixfrag_indel_score!(j, INDEL.lambda, INDEL.mu, new Float64Array([INDEL.r]), new Float64Array([1]));
      const baseScore = mod.engine_log_indel!(j, INDEL.lambda, INDEL.mu, INDEL.r);
      // eslint-disable-next-line no-console
      console.log(`[engine-mixfrag F=1] mix=${mixScore} base=${baseScore} Δ=${Math.abs(mixScore - baseScore).toExponential(2)}`);
      expect(Math.abs(mixScore - baseScore)).toBeLessThan(1e-9);
    });
  }
});

// §A0 Seam-1b Inc 2b — MixFrag (--mixfrag) IndelFactor::Override in the CHAIN.  The engine (mixfrag_json set)
// co-sampling alignBranch + alignNode + alignSubtree + reattachMtm + treeScale + branchSlide must match
// runMCMC { priorTerms: [mixfragIndelTarget({mixture})] } bit-for-bit.  MixFrag KEEPS the realigning moves,
// so this exercises the &IndelFactor threading through the align-move TARGET re-score AND the
// prune_graft_align_forward WEIGHT (the reattach logLHPrime) under IndelFactor::Override.  Substitution is
// single-class (indel-only override); λ/μ = INDEL (r inert under MixFrag).  Base TKF92 indel is NOT used.
describe('P2 §A0-Inc2b — Rust engine MixFrag (indel Override) chain == real runMCMC {mixfragIndelTarget}', () => {
  const mod = getWasmModuleSync() as unknown as { engine_move_chain?: (...a: unknown[]) => string } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const SEED = 24680, N = 80;
  const mix = MIXFRAG_F2_PFAM;
  const mixfragJson = JSON.stringify(mix);
  const mtName = (t: number) => (t === 0 ? 'treeScale' : t === 1 ? 'branchSlide'
    : t === 5 ? 'alignBranch' : t === 6 ? 'alignNode' : t === 7 ? 'alignSubtree'
    : t === 9 ? 'reattachMtm' : `?${t}`);
  const mfChainCases: Array<{ name: string; hist: () => History; rm: () => DenseRateMatrix }> = [
    { name: 'gapped DNA (4-taxon)', hist: gappedDna, rm: dnaGtr },
    { name: 'gapped protein (6-taxon)', hist: gappedProt, rm: protGtr },
    { name: 'gapped protein (8-taxon)', hist: gappedProt8, rm: protGtr },
  ];
  for (const cse of mfChainCases) {
    test(`${cse.name}: ${N}-iter MixFrag chain (alignBranch+Node+Subtree+reattachMtm+treeScale+branchSlide) matches runMCMC`, async () => {
      const h0 = cse.hist();
      const rm = cse.rm();
      const params: TKF92Params = { sub: rm, indel: INDEL };
      const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
      let finalH: History = h0;
      await runMCMC(h0, {
        seed: SEED, numIterations: N, params,
        moveWeights: { treeScale: 1, branchSlide: 1, alignBranch: 1, alignNode: 1, alignSubtree: 1, reattachMtm: 1 },
        priorTerms: [mixfragIndelTarget({ mixture: mix })],
        bandWidth: Infinity, subtreeExpansionProb: 0.5, reattachAttach: 'uniform', maxInternalSeqLenRatio: 2,
        thinning: 1, burnIn: 0, logScaleBound: 0.1, skipSampledHistoriesStorage: true,
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        onProposal: (_a: any, _b: any, _iter: number, moveType: string, accepted: boolean, _c: any, _d: any, logHR?: number) => {
          rec.push({ moveType, logHR: logHR ?? -Infinity, accepted });
        },
        onSample: (h: History) => { finalH = h; },
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
      } as any);
      expect(rec.length).toBe(N);
      const { q, pi } = qFlatAndPi(rm);
      const args = [serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N,
        1, 1, 0.1, 0, 0, 0, 0, 0,          // wts,wbs,bound,blPrior,indelH,wKappa,wRate,wR
        1, 1, 1, 0.5,                       // wAlignBranch,wAlignNode,wAlignSubtree,subtreeExp
        0, 2, Infinity, Infinity,           // wPruneGraft,maxRatio,maxSeqLen,maxBranchLen
        1, 4, 1, 0,                         // wReattach,reattachK,pendantSigma,attachBeta
        0, 0, true,                         // wNni,wNnia,realignOnly
        '', '', ''];                        // subModelJson,gtrModelJson,gy94ModelJson
      const out = JSON.parse(mod.engine_move_chain!(...args, new Uint32Array(0), new Uint32Array(0), '', false, mixfragJson, '', '', '', '', '', '', '', '', '', '', Infinity, false, 0, false, '', '', '')) as {
        trace: { move_type: number; log_hr: number; accepted: boolean }[];
        final_branch_lengths: [number, number, number][];
        final_pairwise: [number, number, number[][]][];
      };
      expect(out.trace.length).toBe(N);
      let maxHR = 0, mtMismatch = 0, accMismatch = 0, nMove = 0, nAcc = 0;
      for (let i = 0; i < N; i++) {
        if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
        if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
        if (Number.isFinite(out.trace[i].log_hr) && Number.isFinite(rec[i].logHR)) {
          maxHR = Math.max(maxHR, Math.abs(out.trace[i].log_hr - rec[i].logHR));
        } else if (Number.isFinite(out.trace[i].log_hr) !== Number.isFinite(rec[i].logHR)) {
          accMismatch++;
        }
        if (rec[i].moveType !== 'treeScale' && rec[i].moveType !== 'branchSlide') { nMove++; if (rec[i].accepted) nAcc++; }
      }
      const tsBr = new Map<string, number>();
      for (const bk of finalH.tree) { const [a, b] = parseBranch(bk); tsBr.set(`${a},${b}`, finalH.branchLength.get(bk)!); }
      let branchMismatch = 0, maxBL = 0;
      const ruBr = new Map<string, number>();
      for (const [a, b, len] of out.final_branch_lengths) ruBr.set(`${a},${b}`, len);
      if (tsBr.size !== ruBr.size) branchMismatch++;
      for (const [key, len] of tsBr) { if (!ruBr.has(key)) { branchMismatch++; continue; } maxBL = Math.max(maxBL, Math.abs(ruBr.get(key)! - len)); }
      let pwMismatch = 0;
      for (const [lo, hi, pairs] of out.final_pairwise) {
        const al = finalH.pairwise.get(lo, hi);
        const tsPairs = al ? al.getPairs() : [];
        if (tsPairs.length !== pairs.length || pairs.some((p, i) => p[0] !== tsPairs[i][0] || p[1] !== tsPairs[i][1])) pwMismatch++;
      }
      // eslint-disable-next-line no-console
      console.log(`[engine-mixfrag-chain ${cse.name}] N=${N} moves=${nMove} accepted=${nAcc} mtMismatch=${mtMismatch} accMismatch=${accMismatch} maxHRΔ=${maxHR.toExponential(2)} branchMismatch=${branchMismatch} maxBLΔ=${maxBL.toExponential(2)} pwMismatch=${pwMismatch}`);
      expect(mtMismatch).toBe(0);
      expect(accMismatch).toBe(0);
      expect(maxHR).toBe(0);              // EXACTLY 0.00e+0 — MixFrag indel Override both sides; reattach weight on the EXACT peel (fast path disabled under the indel override, matching TS factorOverrides.size===0)
      expect(branchMismatch).toBe(0);
      expect(maxBL).toBe(0);
      expect(pwMismatch).toBe(0);
      expect(nMove).toBeGreaterThan(0);   // realigning/reattach moves actually fired
      if (cse.name.includes('protein')) expect(nAcc).toBeGreaterThan(0);  // non-vacuity
    });
  }
});

// §A0 Seam-1b Inc 3a — VALUE gate for the RASER-global-ν substitution override (rust/src/raser.rs +
// engine::raser_logsub_from_data): the engine's per-column Felsenstein over the dense m·A compound
// generator scores any History BIT-IDENTICALLY to the TS `raser` subOverride (the --sample-raser
// covarion/SSRV factorOverride) — both build the same compound Q (tensor + setNegativeDiagonal, shared
// yang_gamma_rates) + the same m·A leaf-broadcast CSR + the same reversible WASM eigen-exp, so the
// absolute logSub matches byte-for-byte (as it must for the 3b chain logHR to reach 0.00e+0). The m=1
// byte-reproduce anchor (compound == base) is the raser.rs cargo test. NO chain/slides/wiring (that is 3b).
//
// ★ Non-vacuity: the histories MUST be SIMULATED (`SimulateHistory` gives internal-node sequences ⇒ genuine
// multi-residue HOMOLOGY columns).  A `parseTreeAndMSA` fixture leaves internals EMPTY, so every leaf residue
// is a pure insertion (a single-residue column contributes `log π(x)`, Q-independent) — under which RASER,
// +Γ, and base ALL collapse to `Σ log π` and the gate would pass even if the compound machinery were inert.
// On a simulated history ν genuinely enters (ν→∞ ⇒ base as the rate averages to 1; ν→0 ⇒ the +Γ mixture),
// asserted below (`νSensitive`) so the 0.00e+0 comparison has teeth.
describe('P2 §A0-Inc3a — Rust engine_raser_logsub == TS raser subOverride (--sample-raser)', () => {
  const mod = getWasmModuleSync() as unknown as {
    engine_raser_logsub?: (j: string, baseQ: Float64Array, basePi: Float64Array, m: number, nu: number, alpha: number) => number;
  } | null;
  if (!mod || typeof mod.engine_raser_logsub !== 'function') {
    test.skip('WASM engine_raser_logsub unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  // Simulate a multi-residue history under TKF92 (internal nodes carry sequences ⇒ real homology columns).
  // Deterministically bump the seed until the simulated history has ≥`minMulti` multi-residue HOMOLOGY
  // columns (so the compound peel is genuinely exercised — see the non-vacuity note above); throws if no
  // seed in a bounded window qualifies (a loud failure, never a silent single-residue fallthrough).
  const simHist = (newick: string, rm: DenseRateMatrix, seed0: number, cap: number, minMulti = 2): History => {
    const { tree, branchLengths, nodeNames } = parseNewick(newick);
    const nodeToName = new Map<number, string>(); const nameToNode = new Map<string, number>();
    nodeNames.forEach((n, i) => { nodeToName.set(i, n); nameToNode.set(n, i); });
    const root = nameToNode.get('R')!;
    for (let s = seed0; s < seed0 + 200; s++) {
      const h = SimulateHistory(seededRNG(s), tree, branchLengths, root, { nodeToName, nameToNode }, { sub: rm, indel: INDEL }, cap);
      const cols = BuildMSA(h);
      if (cols.filter((c) => ColumnResidues(c, h.seqs).size > 1).length >= minMulti) return h;
    }
    throw new Error(`simHist: no seed in [${seed0}, ${seed0 + 200}) produced ≥${minMulti} multi-residue columns`);
  };
  const rsCases: Array<{ name: string; hist: () => History; rm: () => DenseRateMatrix }> = [
    { name: 'sim DNA (4-taxon)', hist: () => simHist('((A:0.5,B:0.6)P:0.4,(C:0.45,D:0.55)Q:0.35)R;', dnaGtr(), 42, 30), rm: dnaGtr },
    { name: 'sim protein (6-taxon)', hist: () => simHist('(((A:0.5,B:0.45)P:0.35,C:0.6)U:0.3,((D:0.5,E:0.55)Q:0.35,F:0.6)V:0.3)R;', protGtr(), 7, 40), rm: protGtr },
    { name: 'sim protein (8-taxon)', hist: () => simHist('(((A:0.4,B:0.45)P:0.3,(C:0.5,D:0.4)U:0.3)X:0.3,((E:0.45,F:0.5)Q:0.3,(G:0.4,H:0.5)V:0.3)Y:0.3)R;', protGtr(), 11, 40), rm: protGtr },
  ];
  // (m, ν, α): m=1 reduction + two ν at the SAME α (to isolate ν) + the ν→∞ limit (≈ base).
  const rsParams: Array<{ m: number; nu: number; alpha: number; tag: string }> = [
    { m: 1, nu: 1.0, alpha: 1.0, tag: 'm=1(base)' },
    { m: 4, nu: 0.3, alpha: 0.5, tag: 'ν=0.3' },
    { m: 4, nu: 3.0, alpha: 0.5, tag: 'ν=3' },
    { m: 4, nu: 1.5, alpha: 1.0, tag: 'ν=1.5,α=1' },
  ];
  for (const cse of rsCases) {
    test(`${cse.name}: RASER logSub bit-identical + ν-sensitive`, async () => {
      const h0 = cse.hist();
      const rm = cse.rm();
      const base: TKF92Params = { sub: rm, indel: INDEL };
      // Non-vacuity precondition: the simulated history must have multi-residue homology columns.
      const cols = BuildMSA(h0);
      const multi = cols.filter((c) => ColumnResidues(c, h0.seqs).size > 1).length;
      expect(multi).toBeGreaterThan(0);
      const { q, pi } = qFlatAndPi(rm);
      const vals: Record<string, { eng: number; ts: number }> = {};
      for (const p of rsParams) {
        const term = raserPrior(base, { gammaK: p.m, gammaAlpha: p.alpha });
        const override = term.likelihoodFactorOverrides!.get('substitution-felsenstein')!;
        const extra = new Map<string, StateSlot>([
          ['raser.nu', { kind: 'RealArray', value: [p.nu] }],
          ['raser.gammaAlpha', { kind: 'RealArray', value: [p.alpha] }],
        ]);
        const ts = await override(h0, base, extra);
        const eng = mod.engine_raser_logsub!(serializeHistory(h0), q, pi, p.m, p.nu, p.alpha);
        // eslint-disable-next-line no-console
        console.log(`[engine-raser ${cse.name} ${p.tag}] engine=${eng.toFixed(9)} ts=${ts.toFixed(9)} Δ=${Math.abs(eng - ts).toExponential(3)}`);
        expect(Number.isFinite(eng)).toBe(true);
        expect(Math.abs(eng - ts)).toBe(0);   // EXACTLY 0.00e+0 — same compound Q + CSR + WASM eigen-exp both sides
        vals[p.tag] = { eng, ts };
      }
      // Teeth: ν genuinely enters the compound peel (a switch bug would be washed out by single-residue cols).
      expect(Math.abs(vals['ν=0.3'].ts - vals['ν=3'].ts)).toBeGreaterThan(1e-3);      // ν moves the score
      expect(Math.abs(vals['m=1(base)'].ts - vals['ν=0.3'].ts)).toBeGreaterThan(1e-3); // the 4-class compound ≠ base
    });
  }
});

// ============================================================================
// §A0 Seam-1b Inc 3b — RASER-global-ν ν/α SAMPLING chain == real runMCMC.
// The resident RaserModel (EngineState.raser) derives the m·A compound `q` (rebuilt on an accepted
// ν/α slide; the compound π is ν/α-independent), scored by the ordinary Felsenstein over the m·A
// leaf-broadcast ObsTable; the nuSlide(59)/alphaSlide(60) TERM ops mirror the GY94 ω/κ slides (σ FIXED
// — the raser LogSlideOperator.adapt is burn-in-only ⇒ never fires at burnIn=0).  A treeScale+branchSlide
// +nuSlide[+alphaSlide] chain over a SIMULATED multi-residue history (ν genuinely enters the accept ratio)
// must reproduce the REAL runMCMC {raser} trajectory BIT-for-BIT.
// DEFERRED-BY-NAME (a loud engine guard, not silent): RASER × align/topology moves — those score their
// PROPOSAL emission at the A-alphabet base (a factorOverride, [[align-proposal-base-vs-current-sub]]) while
// the TARGET peels the m·A compound, needing a dual obs-table (rust-port-raser-port-spec §3b).
// ============================================================================
/** The RASER model JSON for the wasm boundary (mirrors raserPrior's defaults). */
function raserModelJsonFor(rm: DenseRateMatrix, m: number, sampleAlpha: boolean, alpha0: number): string {
  const { q, pi } = qFlatAndPi(rm);
  return JSON.stringify({
    base_q: Array.from(q), base_pi: Array.from(pi), m,
    nu: 1.0, alpha: alpha0, sample_alpha: sampleAlpha, sigma: 0.3,
    w_nu: 1.0, w_alpha: sampleAlpha ? 1.0 : 0.0,
    nu_shape: 1.0, nu_rate: 1.0, alpha_shape: 2.0, alpha_rate: 1.0,
  });
}
describe('P2 §A0-Inc3b — RASER ν/α sampling == real runMCMC (treeScale+branchSlide+nuSlide[+alphaSlide])', () => {
  const mod = getWasmModuleSync() as unknown as {
    engine_move_chain?: (...a: unknown[]) => string;
  } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const simHistRaser = (newick: string, rm: DenseRateMatrix, seed0: number, cap: number): History => {
    const { tree, branchLengths, nodeNames } = parseNewick(newick);
    const nodeToName = new Map<number, string>(); const nameToNode = new Map<string, number>();
    nodeNames.forEach((n, i) => { nodeToName.set(i, n); nameToNode.set(n, i); });
    const root = nameToNode.get('R')!;
    for (let s = seed0; s < seed0 + 200; s++) {
      const h = SimulateHistory(seededRNG(s), tree, branchLengths, root, { nodeToName, nameToNode }, { sub: rm, indel: INDEL }, cap);
      if (BuildMSA(h).filter((c) => ColumnResidues(c, h.seqs).size > 1).length >= 2) return h;
    }
    throw new Error(`simHistRaser: no multi-residue seed in [${seed0}, ${seed0 + 200})`);
  };
  const RS_CASES = [
    { name: 'sim DNA (4-taxon)', hist: () => simHistRaser('((A:0.5,B:0.6)P:0.4,(C:0.45,D:0.55)Q:0.35)R;', dnaGtr(), 42, 30), rm: dnaGtr },
    { name: 'sim protein (6-taxon)', hist: () => simHistRaser('(((A:0.5,B:0.45)P:0.35,C:0.6)U:0.3,((D:0.5,E:0.55)Q:0.35,F:0.6)V:0.3)R;', protGtr(), 7, 40), rm: protGtr },
    { name: 'sim protein (8-taxon)', hist: () => simHistRaser('(((A:0.4,B:0.45)P:0.3,(C:0.5,D:0.4)U:0.3)X:0.3,((E:0.45,F:0.5)Q:0.3,(G:0.4,H:0.5)V:0.3)Y:0.3)R;', protGtr(), 11, 40), rm: protGtr },
  ];
  const SEED = 2718, N = 120, M = 4;   // N>99 ⇒ the burn-in-only adapt is reached (but NEVER fires ⇒ σ=0.3)
  for (const cse of RS_CASES) {
    for (const sampleAlpha of [false, true]) {
      test(`${cse.name}: ${N}-iter chain matches runMCMC (sampleAlpha=${sampleAlpha})`, async () => {
        const h0 = cse.hist();
        const rm = cse.rm();
        const alpha0 = 0.5;
        const base: TKF92Params = { sub: rm, indel: INDEL };
        const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
        const result = await runMCMC(h0, {
          seed: SEED, numIterations: N, params: base,
          moveWeights: { treeScale: 1, branchSlide: 1 },
          priorTerms: [raserPrior(base, { gammaK: M, gammaAlpha: alpha0, sampleAlpha, nuWeight: 1, alphaWeight: sampleAlpha ? 1 : 0 })],
          thinning: 1, burnIn: 0, logScaleBound: 0.1, skipSampledHistoriesStorage: true,
          // eslint-disable-next-line @typescript-eslint/no-explicit-any
          onProposal: (_a: any, _b: any, _iter: number, moveType: string, accepted: boolean, _c: any, _d: any, logHR?: number) => {
            rec.push({ moveType, logHR: logHR ?? -Infinity, accepted });
          },
        } as any);
        expect(rec.length).toBe(N);
        const { q, pi } = qFlatAndPi(rm); // ignored for the RASER likelihood (compound derived from raser.base_q)
        const raserJson = raserModelJsonFor(rm, M, sampleAlpha, alpha0);
        const out = JSON.parse(mod.engine_move_chain!(serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N, 1, 1, 0.1, 0, 0, 0, 0, 0, 0, 0, 0, 0.5, 0, 2, Infinity, Infinity, 0, 4, 1, 0, 0, 0, true, '', '', '', new Uint32Array(0), new Uint32Array(0), '', false, '', raserJson, '', '', '', '', '', '', '', '', '', Infinity, false, 0, false, '', '', '')) as {
          trace: { move_type: number; log_hr: number; accepted: boolean }[];
          final_branch_lengths: [number, number, number][];
          final_raser: [number, number] | null;
        };
        expect(out.trace.length).toBe(N);
        // The runner labels every term-op move (the raser ν/α slides included) with the generic moveType
        // 'termOperator' (same as the GY94 ω/κ gate); the specific move is identified by the engine's
        // trace code (59 nuSlide / 60 alphaSlide, counted below for the non-vacuity check).
        const mtName = (t: number) => (t === 0 ? 'treeScale' : t === 1 ? 'branchSlide' : 'termOperator');
        let maxHR = 0, mtMismatch = 0, accMismatch = 0, nTS = 0, nBS = 0, nNu = 0, nAlpha = 0, nAcc = 0;
        for (let i = 0; i < N; i++) {
          if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
          if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
          maxHR = Math.max(maxHR, Math.abs(out.trace[i].log_hr - rec[i].logHR));
          const mt = out.trace[i].move_type;
          if (mt === 0) nTS++; else if (mt === 1) nBS++; else if (mt === 59) nNu++; else if (mt === 60) nAlpha++;
          if (out.trace[i].accepted) nAcc++;
        }
        const tsNu = (result.finalExtra.get('raser.nu')!.value as number[])[0];
        const tsAlpha = sampleAlpha ? (result.finalExtra.get('raser.gammaAlpha')!.value as number[])[0] : alpha0;
        const maxParam = Math.max(Math.abs(out.final_raser![0] - tsNu), sampleAlpha ? Math.abs(out.final_raser![1] - tsAlpha) : 0);
        const tsFinalBL = [...result.finalHistory.tree]
          .map((bk) => { const [a, b] = parseBranch(bk); return [a, b, result.finalHistory.branchLength.get(bk)!] as [number, number, number]; })
          .sort((x, y) => (x[0] - y[0]) || (x[1] - y[1]));
        let maxBL = 0;
        for (let i = 0; i < tsFinalBL.length; i++) maxBL = Math.max(maxBL, Math.abs(out.final_branch_lengths[i][2] - tsFinalBL[i][2]));
        const moved = Math.abs(out.final_raser![0] - 1.0) + (sampleAlpha ? Math.abs(out.final_raser![1] - alpha0) : 0);
        // eslint-disable-next-line no-console
        console.log(`[raser-3b ${cse.name} α=${sampleAlpha}] N=${N} tS=${nTS} bS=${nBS} nu=${nNu} alpha=${nAlpha} acc=${nAcc} mtMis=${mtMismatch} accMis=${accMismatch} maxHRΔ=${maxHR.toExponential(2)} maxParamΔ=${maxParam.toExponential(2)} maxBLΔ=${maxBL.toExponential(2)} (ν,α)=(${out.final_raser![0].toFixed(3)},${out.final_raser![1].toFixed(3)})`);
        expect(mtMismatch).toBe(0);
        expect(accMismatch).toBe(0);
        expect(maxHR).toBe(0);       // EXACTLY 0.00e+0 — same compound + CSR + eigen-exp both tiers
        expect(maxParam).toBe(0);    // final ν (+α) bit-identical
        expect(maxBL).toBe(0);       // final branch lengths bit-identical
        expect(nNu).toBeGreaterThan(0);      // the nuSlide actually fired
        expect(moved).toBeGreaterThan(1e-6); // ν (+α) moved off the start (non-vacuous)
      });
    }
  }
});

// §A0 CROSS-FAMILY (owner ⊗ indel ⊗ bl) — a RASER(owner) + sample-indel + bl-prior chain.  This
// exercises TWO cross-family prior-sum-order residuals the single-family §A0/§29 gates never hit:
//   (1) owner ⊗ indel — the indel slide's accept must carry the (constant) RASER prior as the
//       accumulation SEED (`sumPrior(new) − sumPrior(cur)` is flat over [indel, raser, bl]); the engine
//       indel arm omitted the owner, diverging ~1e-15 for `--sample-raser --sample-indel` (2 features);
//   (2) owner + bl — the CLI registers bl AFTER the substitution owner (indel 624 → raser 860 →
//       exponentialBranchLength 1159), so the fold is `((indel + raser) + bl)`, not the engine's old
//       `((indel + bl) + raser)`.
// priorTerms are in CLI registration order [indelRatesPrior, raserPrior, exponentialBranchLengthPrior].
// Task #83 (completing the cross-family fix beyond engine_prior↔mode2).  Expects maxHRΔ = 0.00e+0.
describe('§A0 cross-family — RASER owner + sample-indel + bl-prior chain == runMCMC (owner⊗indel, owner+bl)', () => {
  const mod = getWasmModuleSync() as unknown as { engine_move_chain?: (...a: unknown[]) => string } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const simH = (newick: string, rm: DenseRateMatrix, seed0: number, cap: number): History => {
    const { tree, branchLengths, nodeNames } = parseNewick(newick);
    const nodeToName = new Map<number, string>(); const nameToNode = new Map<string, number>();
    nodeNames.forEach((n, i) => { nodeToName.set(i, n); nameToNode.set(n, i); });
    const root = nameToNode.get('R')!;
    for (let s = seed0; s < seed0 + 200; s++) {
      const h = SimulateHistory(seededRNG(s), tree, branchLengths, root, { nodeToName, nameToNode }, { sub: rm, indel: INDEL }, cap);
      if (BuildMSA(h).filter((c) => ColumnResidues(c, h.seqs).size > 1).length >= 2) return h;
    }
    throw new Error(`simH: no multi-residue seed in [${seed0}, ${seed0 + 200})`);
  };
  const CASES = [
    { name: 'sim DNA (4-taxon)', hist: () => simH('((A:0.5,B:0.6)P:0.4,(C:0.45,D:0.55)Q:0.35)R;', dnaGtr(), 42, 30), rm: dnaGtr },
    { name: 'sim protein (6-taxon)', hist: () => simH('(((A:0.5,B:0.45)P:0.35,C:0.6)U:0.3,((D:0.5,E:0.55)Q:0.35,F:0.6)V:0.3)R;', protGtr(), 7, 40), rm: protGtr },
    { name: 'sim protein (8-taxon)', hist: () => simH('(((A:0.4,B:0.45)P:0.3,(C:0.5,D:0.4)U:0.3)X:0.3,((E:0.45,F:0.5)Q:0.3,(G:0.4,H:0.5)V:0.3)Y:0.3)R;', protGtr(), 11, 40), rm: protGtr },
  ];
  const SEED = 31337, N = 120, M = 4, ALPHA0 = 0.5, H = 1, RATE = 10; // H = indel λ-prior rate; RATE = bl Exp rate
  for (const cse of CASES) {
    test(`${cse.name}: ${N}-iter treeScale+branchSlide+indel+raser-ν chain (owner⊗indel⊗bl) matches runMCMC`, async () => {
      const h0 = cse.hist();
      const rm = cse.rm();
      const base: TKF92Params = { sub: rm, indel: INDEL };
      const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
      const result = await runMCMC(h0, {
        seed: SEED, numIterations: N, params: base,
        moveWeights: { treeScale: 1, branchSlide: 1 },
        // CLI registration order: indel param term → substitution owner (raser) → branch-length prior.
        priorTerms: [
          indelRatesPrior({ init: { lambda: INDEL.lambda, mu: INDEL.mu, r: INDEL.r }, lambdaPriorRate: H }),
          raserPrior(base, { gammaK: M, gammaAlpha: ALPHA0, sampleAlpha: false, nuWeight: 1, alphaWeight: 0 }),
          exponentialBranchLengthPrior(RATE),
        ],
        thinning: 1, burnIn: 0, logScaleBound: 0.1, skipSampledHistoriesStorage: true,
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        onProposal: (_a: any, _b: any, _iter: number, moveType: string, accepted: boolean, _c: any, _d: any, logHR?: number) => {
          rec.push({ moveType, logHR: logHR ?? -Infinity, accepted });
        },
      } as any);
      expect(rec.length).toBe(N);
      const { q, pi } = qFlatAndPi(rm);
      const raserJson = raserModelJsonFor(rm, M, false, ALPHA0);
      // args: wts=1,wbs=1,bound=0.1,blPrior=RATE,indelH=H,wKappa=1,wRate=1,wR=1 (indel sampling + bl prior ON)
      const out = JSON.parse(mod.engine_move_chain!(serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N, 1, 1, 0.1, RATE, H, 1, 1, 1, 0, 0, 0, 0.5, 0, 2, Infinity, Infinity, 0, 4, 1, 0, 0, 0, true, '', '', '', new Uint32Array(0), new Uint32Array(0), '', false, '', raserJson, '', '', '', '', '', '', '', '', '', Infinity, false, 0, false, '', '', '')) as {
        trace: { move_type: number; log_hr: number; accepted: boolean }[];
        final_branch_lengths: [number, number, number][];
        final_indel_rates: [number, number, number];
        final_raser: [number, number] | null;
      };
      expect(out.trace.length).toBe(N);
      const mtName = (t: number) => (t === 0 ? 'treeScale' : t === 1 ? 'branchSlide' : 'termOperator');
      let maxHR = 0, mtMismatch = 0, accMismatch = 0, nTS = 0, nIndel = 0, nNu = 0, nAcc = 0;
      for (let i = 0; i < N; i++) {
        if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
        if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
        maxHR = Math.max(maxHR, Math.abs(out.trace[i].log_hr - rec[i].logHR));
        const mt = out.trace[i].move_type;
        if (mt === 0) nTS++; else if (mt >= 2 && mt <= 4) nIndel++; else if (mt === 59) nNu++;
        if (out.trace[i].accepted) nAcc++;
      }
      const tsRates = result.finalExtra.get('indel.rates')!.value as number[];
      const tsNu = (result.finalExtra.get('raser.nu')!.value as number[])[0];
      const maxIndel = Math.max(Math.abs(out.final_indel_rates[0] - tsRates[0]), Math.abs(out.final_indel_rates[1] - tsRates[1]), Math.abs(out.final_indel_rates[2] - tsRates[2]));
      const maxNu = Math.abs(out.final_raser![0] - tsNu);
      const tsFinalBL = [...result.finalHistory.tree].map((bk) => { const [a, b] = parseBranch(bk); return [a, b, result.finalHistory.branchLength.get(bk)!] as [number, number, number]; }).sort((x, y) => (x[0] - y[0]) || (x[1] - y[1]));
      let maxBL = 0;
      for (let i = 0; i < tsFinalBL.length; i++) maxBL = Math.max(maxBL, Math.abs(out.final_branch_lengths[i][2] - tsFinalBL[i][2]));
      // eslint-disable-next-line no-console
      console.log(`[owner⊗indel⊗bl ${cse.name}] N=${N} tS=${nTS} indel=${nIndel} nu=${nNu} acc=${nAcc} mtMis=${mtMismatch} accMis=${accMismatch} maxHRΔ=${maxHR.toExponential(2)} maxIndelΔ=${maxIndel.toExponential(2)} maxNuΔ=${maxNu.toExponential(2)} maxBLΔ=${maxBL.toExponential(2)}`);
      expect(mtMismatch).toBe(0);
      expect(accMismatch).toBe(0);
      expect(maxHR).toBe(0);      // owner⊗indel + owner+bl: the accept logHR bit-identical to runMCMC's flat sumPrior
      expect(maxIndel).toBe(0);   // final indel rates bit-identical
      expect(maxNu).toBe(0);      // final raser ν bit-identical
      expect(maxBL).toBe(0);      // final branch lengths bit-identical
      expect(nIndel).toBeGreaterThan(0); expect(nNu).toBeGreaterThan(0);
      // non-vacuous: indel + ν moved off the start under the bl prior.
      expect(Math.abs(tsNu - 1.0) + Math.abs(tsRates[0] - INDEL.lambda) + Math.abs(tsRates[1] - INDEL.mu) + Math.abs(tsRates[2] - INDEL.r)).toBeGreaterThan(1e-6);
    });
  }
});

// B4 (review-gate): a test that drives a length cap to BIND, so the cap machinery's parity is
// exercised (not just value-matched at ratio=2), AND regression-guards A1 (the indel-slide arm's
// post-accept respects_length_cap flip).  maxSeqLength=5 is BELOW the 8-taxon fixture's ungapped
// sequence length (~8) ⇒ respects_length_cap(initial) is FALSE ⇒ TS freezes EVERY accepted move
// (incl. the indel slides — the A1 case).  Without A1 the Rust indel arm would evolve [λ,μ,r] where
// TS freezes them → maxRate>0 catches it.  Both sides must freeze identically + lengthCapRejections>0.
describe('P2 — length cap BINDS: Rust freezes == runMCMC (regression guard for the indel-arm flip A1)', () => {
  const mod = getWasmModuleSync() as unknown as {
    engine_move_chain?: (j: string, q: Float64Array, pi: Float64Array, l: number, m: number, r: number, seed: number, n: number, wts: number, wbs: number, bound: number, blPrior: number, indelH: number, wKappa: number, wRate: number, wR: number, wAlignBranch: number, wAlignNode: number, wAlignSubtree: number, subtreeExpansionProb: number, wPruneGraft: number, maxRatio: number, maxSeqLen: number, maxBranchLen: number, wReattach: number, reattachK: number, pendantSigma: number, attachBeta: number, wNni: number, wNnia: number, realignOnlyWhenNecessary: boolean, subModelJson: string, gtrModelJson: string, gy94ModelJson: string, obsOff: Uint32Array, obsFlat: Uint32Array, mode2Json: string, indelOff: boolean, mixfragJson: string, raserJson: string, mutselJson: string, siteOmegaJson: string, branchOmegaJson: string, branchSiteOmegaJson: string, mutselSitesJson: string, catJson: string, partitionJson: string, cmixtureJson: string, mixdomJson: string, bandWidth: number, minimalRealignEnvelope: boolean, minimalEnvFlankErode: number, localEnvelope: boolean, adaptJson: string, x5Json: string, traitJson: string) => string;
  } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  test('gapped protein (8-taxon), maxSeqLength=5 < seqLen — indel+treeScale+branchSlide all freeze, both sides', async () => {
    const h0 = gappedProt8();
    const rm = protGtr();
    const params: TKF92Params = { sub: rm, indel: INDEL };
    const SEED = 13579, N = 80, H = 1, CAP = 5;
    const rec: { accepted: boolean }[] = [];
    const result = await runMCMC(h0, {
      seed: SEED, numIterations: N, params,
      moveWeights: { treeScale: 1, branchSlide: 1 },
      priorTerms: [indelRatesPrior({ init: { lambda: INDEL.lambda, mu: INDEL.mu, r: INDEL.r }, lambdaPriorRate: H })],
      maxSeqLength: CAP, maxInternalSeqLenRatio: 2,
      thinning: 1, burnIn: 0, logScaleBound: 0.1, skipSampledHistoriesStorage: true,
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      onProposal: (_a: any, _b: any, _i: number, _mt: string, accepted: boolean) => { rec.push({ accepted }); },
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
    } as any) as unknown as { lengthCapRejections: number; finalExtra: Map<string, { value: unknown }> };
    expect(rec.length).toBe(N);
    const { q, pi } = qFlatAndPi(rm);
    // engine: wts=1,wbs=1, indelH=1, w_kappa/rate/r=1, ratio=2, maxSeqLen=CAP, maxBranchLen=Inf.
    const out = JSON.parse(mod.engine_move_chain!(serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N, 1, 1, 0.1, 0, H, 1, 1, 1, 0, 0, 0, 0.5, 0, 2, CAP, Infinity, 0, 4, 1, 0, 0, 0, true, '', '', '', new Uint32Array(0), new Uint32Array(0), '', false, '', '', '', '', '', '', '', '', '', '', '', Infinity, false, 0, false, '', '', '')) as {
      trace: { move_type: number; accepted: boolean }[];
      final_branch_lengths: [number, number, number][];
      final_indel_rates: [number, number, number];
    };
    let accMismatch = 0, nAcc = 0;
    for (let i = 0; i < N; i++) { if (out.trace[i].accepted !== rec[i].accepted) accMismatch++; if (rec[i].accepted) nAcc++; }
    const tsRates = result.finalExtra.get('indel.rates')!.value as number[];
    const maxRate = Math.max(
      Math.abs(out.final_indel_rates[0] - tsRates[0]),
      Math.abs(out.final_indel_rates[1] - tsRates[1]),
      Math.abs(out.final_indel_rates[2] - tsRates[2]));
    // eslint-disable-next-line no-console
    console.log(`[engine-capbind] N=${N} lengthCapRejections=${result.lengthCapRejections} accMismatch=${accMismatch} tsAccepted=${nAcc} maxRateΔ=${maxRate.toExponential(2)} finalRates(rust)=${out.final_indel_rates.map(x=>x.toFixed(4))} (ts)=${tsRates.map(x=>x.toFixed(4))}`);
    expect(result.lengthCapRejections).toBeGreaterThan(0);  // the cap ACTUALLY bound in runMCMC
    expect(accMismatch).toBe(0);                            // Rust freezes the SAME moves (incl. indel — A1)
    expect(maxRate).toBeLessThan(1e-9);                     // A1: [λ,μ,r] frozen on BOTH (not just TS)
  });

  // B4-reattach (review-gate): the SAME binding-cap discipline for reattachMtm specifically — the
  // uncapped D5.3 rung accepts ~16/60 on gappedProt8; maxSeqLength=5 < ~8 makes the reattachMtm
  // FORWARD guard (max_proposed_node_len > proposal_seq_cap) fire on the realign proposals, so the
  // ported cap machinery inside reattach_mtm_move/prune_graft_align_forward is exercised (not just the
  // treeScale/branchSlide/indel arms).  Rust must reject the SAME moves runMCMC does at the binding cap,
  // and the cap must BITE (far fewer accepts than the uncapped 16).
  test('reattachMtm, maxSeqLength=5 < seqLen — forward-guard rejects match runMCMC, cap bites', async () => {
    const h0 = gappedProt8();
    const rm = protGtr();
    const params: TKF92Params = { sub: rm, indel: INDEL };
    const SEED = 271828, N = 60, CAP = 5;
    const rec: { moveType: string; accepted: boolean }[] = [];
    let finalH: History = h0;
    await runMCMC(h0, {
      seed: SEED, numIterations: N, params,
      moveWeights: { reattachMtm: 1 },
      reattachAttach: 'uniform',
      maxSeqLength: CAP, maxInternalSeqLenRatio: 2,
      bandWidth: Infinity, thinning: 1, burnIn: 0, logScaleBound: 0.1, skipSampledHistoriesStorage: true,
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      onProposal: (_p: any, _c: any, _i: number, mt: string, accepted: boolean) => { rec.push({ moveType: mt, accepted }); },
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      onThinnedSample: (h: History) => { finalH = h; },
    } as any);
    expect(rec.length).toBe(N);
    const { q, pi } = qFlatAndPi(rm);
    const out = JSON.parse(mod.engine_move_chain!(serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N, 0, 0, 0.1, 0, 0, 0, 0, 0, 0, 0, 0, 0.5, 0, 2, CAP, Infinity, 1, 4, 1, 0, 0, 0, true, '', '', '', new Uint32Array(0), new Uint32Array(0), '', false, '', '', '', '', '', '', '', '', '', '', '', Infinity, false, 0, false, '', '', '')) as {
      trace: { move_type: number; accepted: boolean }[];
    };
    let accMismatch = 0, nAcc = 0;
    for (let i = 0; i < N; i++) { if (out.trace[i].accepted !== rec[i].accepted) accMismatch++; if (rec[i].accepted) nAcc++; }
    // eslint-disable-next-line no-console
    console.log(`[engine-reattach-capbind] N=${N} CAP=${CAP} accMismatch=${accMismatch} tsAccepted=${nAcc} (uncapped D5.3 accepted ~16)`);
    expect(accMismatch).toBe(0);           // Rust rejects the SAME reattachMtm moves at the binding cap
    expect(nAcc).toBeLessThan(16);         // the cap BITES: fewer accepts than the uncapped D5.3 rung
    expect(finalH).toBeDefined();
  });
});

describe('P2 (D5.2) — Rust prune_graft_align_forward == TS pruneGraftAlignForward (realign w_z breakdown + h′)', () => {
  const mod = getWasmModuleSync() as unknown as {
    engine_prune_graft_align_forward?: (
      j: string, i: number, jn: number, x: number, l: number, n: number,
      lLm: number, lMx: number, q: Float64Array, pi: Float64Array,
      lambda: number, mu: number, r: number, seed: number,
    ) => string;
  } | null;
  if (!mod || typeof mod.engine_prune_graft_align_forward !== 'function') {
    test.skip('WASM engine_prune_graft_align_forward unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const pgaCases: Array<{ name: string; hist: () => History; rm: () => DenseRateMatrix }> = [
    { name: 'gapped DNA (4-taxon)', hist: gappedDna, rm: dnaGtr },
    { name: 'gapped protein (6-taxon)', hist: gappedProt, rm: protGtr },
    { name: 'gapped protein (8-taxon)', hist: gappedProt8, rm: protGtr },
  ];
  for (const cse of pgaCases) {
    test(`${cse.name}: realign forward breakdown + h′ bit-identical over many seeds`, async () => {
      const h = cse.hist();
      const rm = cse.rm();
      const params: TKF92Params = { sub: rm, indel: INDEL };
      const { q, pi } = qFlatAndPi(rm);
      const N = 60;
      let nValid = 0, nInvalid = 0, mismatch = 0;
      let maxDensityD = 0, maxLLD = 0, maxLenD = 0, pwMismatch = 0, branchMismatch = 0;
      for (let s = 1; s <= N; s++) {
        const attSeed = (s * 2246822519) >>> 0;
        const att = proposeAttachmentPoint(mersenneTwisterRNG(attSeed), h, false);
        if (att === null) continue;
        const { i, j, x, l, n } = att;
        const lenLn = h.branchLength.get(makeBranchKey(l, n))!;
        const lenJx = h.branchLength.get(makeBranchKey(j, x))!;
        const l_lm = 0.37 * lenLn;
        const l_mx = lenJx;
        const fwdSeed = (s * 40503 + 12345) >>> 0;
        // TS realign forward (full envelope, no peels/mode2/fast-path — the base case).
        const ts = await pruneGraftAlignForward(mersenneTwisterRNG(fwdSeed) as any, i, j, x, l, n, h, l_lm, l_mx, Infinity, params);
        const rust = JSON.parse(mod.engine_prune_graft_align_forward!(serializeHistory(h), i, j, x, l, n, l_lm, l_mx, q, pi, INDEL.lambda, INDEL.mu, INDEL.r, fwdSeed)) as {
          logProbSampledPaths: number; logProbSampledPathsPrime: number;
          logProbMidFwd: number; logProbMidRev: number; logProbAlignFwd: number; logProbAlignRev: number;
          destLiftSum: number; srcLiftSum: number;
          logLHPrime: number; logLHistory: number; valid: boolean; lenLn: number; lenIk: number;
          branches: [number, number, number][]; pairwise: { lo: number; hi: number; pairs: number[][] }[];
        };
        if (ts.valid !== rust.valid) { mismatch++; continue; }
        if (!ts.valid) { nInvalid++; continue; }
        nValid++;
        // The w_z density fields (tkf92 + SMIDE + hypergeom via detmath) are bit-identical.
        maxDensityD = Math.max(maxDensityD,
          Math.abs(ts.logProbSampledPaths - rust.logProbSampledPaths),
          Math.abs(ts.logProbSampledPathsPrime - rust.logProbSampledPathsPrime),
          Math.abs(ts.logProbMidFwd - rust.logProbMidFwd),
          Math.abs(ts.logProbMidRev - rust.logProbMidRev),
          Math.abs(ts.logProbAlignFwd - rust.logProbAlignFwd),
          Math.abs(ts.logProbAlignRev - rust.logProbAlignRev),
          Math.abs(ts.destLiftSum - rust.destLiftSum),
          Math.abs(ts.srcLiftSum - rust.srcLiftSum));
        maxLLD = Math.max(maxLLD,
          Math.abs(ts.logLHPrime - rust.logLHPrime), Math.abs(ts.logLHistory - rust.logLHistory));
        maxLenD = Math.max(maxLenD, Math.abs(ts.lenLn - rust.lenLn), Math.abs(ts.lenIk - rust.lenIk));
        const tsBr = new Map<string, number>();
        for (const bk of ts.h_prime.tree) { const [lo, hi] = parseBranch(bk); tsBr.set(`${lo},${hi}`, ts.h_prime.branchLength.get(bk)!); }
        const ruBr = new Map<string, number>();
        for (const [lo, hi, len] of rust.branches) ruBr.set(`${lo},${hi}`, len);
        if (tsBr.size !== ruBr.size) branchMismatch++;
        else for (const [key, len] of tsBr) { if (!ruBr.has(key) || Math.abs(ruBr.get(key)! - len) > 1e-12) { branchMismatch++; break; } }
        const ruPw = new Map<string, number[][]>();
        for (const pw of rust.pairwise) ruPw.set(`${pw.lo},${pw.hi}`, pw.pairs);
        for (const bk of ts.h_prime.tree) {
          const [lo, hi] = parseBranch(bk);
          const al = ts.h_prime.pairwise.get(lo, hi);
          const tsPairs = al ? al.getPairs() : [];
          const ruPairs = ruPw.get(`${lo},${hi}`) ?? [];
          if (tsPairs.length !== ruPairs.length || tsPairs.some((p, k) => p[0] !== ruPairs[k][0] || p[1] !== ruPairs[k][1])) { pwMismatch++; break; }
        }
      }
      // eslint-disable-next-line no-console
      console.log(`[engine-pgaforward ${cse.name}] valid=${nValid} invalid=${nInvalid} mismatch=${mismatch} maxDensityΔ=${maxDensityD.toExponential(2)} maxLLΔ=${maxLLD.toExponential(2)} maxLenΔ=${maxLenD.toExponential(2)} branchMismatch=${branchMismatch} pwMismatch=${pwMismatch}`);
      expect(mismatch).toBe(0);
      expect(nValid).toBeGreaterThan(0);
      expect(maxDensityD).toBeLessThan(1e-9);
      expect(maxLLD).toBeLessThan(1e-6);
      expect(maxLenD).toBeLessThan(1e-12);
      expect(branchMismatch).toBe(0);
      expect(pwMismatch).toBe(0);
    });
  }
});

describe('P2 (D5.1) — Rust logNormal-multiplier pendant == TS (reattachMtm resampled pendant)', () => {
  const mod = getWasmModuleSync() as unknown as {
    engine_log_normal_multiplier?: (source: number, sigma: number, target: number, seed: number) => string;
  } | null;
  if (!mod || typeof mod.engine_log_normal_multiplier !== 'function') {
    test.skip('WASM engine_log_normal_multiplier unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  test('sample + reverse density bit-identical over many (source,sigma,target,seed)', async () => {
    // Import lazily to keep the top of the file lean; these are the reattachMtm pendant helpers.
    const { logNormalMultiplierSample, logNormalMultiplierLogDensity } = await import('../mcmc-runner');
    let maxS = 0, maxD = 0, n = 0;
    for (const source of [0.1, 0.8, 1.0, 3.5, 12.0]) {
      for (const sigma of [0.3, 1.0, 2.0]) {
        for (let s = 1; s <= 30; s++) {
          const seed = (s * 2654435761) >>> 0;
          const target = 0.05 + (s % 7) * 0.9;
          const tsSample = logNormalMultiplierSample(mersenneTwisterRNG(seed), source, sigma);
          const tsDensity = logNormalMultiplierLogDensity(target, source, sigma);
          const rust = JSON.parse(mod.engine_log_normal_multiplier!(source, sigma, target, seed)) as { sampled: number; density: number };
          maxS = Math.max(maxS, Math.abs(rust.sampled - tsSample));
          maxD = Math.max(maxD, Math.abs(rust.density - tsDensity));
          n++;
        }
      }
    }
    // eslint-disable-next-line no-console
    console.log(`[engine-lnm] n=${n} maxSampleΔ=${maxS.toExponential(2)} maxDensityΔ=${maxD.toExponential(2)}`);
    expect(maxS).toBeLessThan(1e-12);   // standard_normal (resample loop) + exp via detmath ⇒ bit-identical
    expect(maxD).toBeLessThan(1e-12);
  });
});

// reattachMtm is the default topology MOVE (--weight-spra-pendant-mtm default 4), ported here at its
// UNIFORM-attach corner (K=4, σ=1, realign, full envelope, Mode-1).  NOTE: uniform is the runMCMC
// CONFIG default (reattachAttach unset ⇒ 'uniform'), but the CLI/production default is `likelihood`
// (options-spec `--reattach-attach default:"likelihood"`) — the likelihood attach policy is
// D3-deferred (rust-port.md §15), so this is NOT bit-identity to a default CLI reattachMtm run.  The
// test pins reattachAttach:'uniform' explicitly so it can't silently drift onto the (unported) likelihood path.
describe('P2 (D5.3) — Rust reattachMtm chain == real runMCMC (UNIFORM-attach corner: K=4, σ=1, realign)', () => {
  const mod = getWasmModuleSync() as unknown as {
    engine_move_chain?: (j: string, q: Float64Array, pi: Float64Array, l: number, m: number, r: number, seed: number, n: number, wts: number, wbs: number, bound: number, blPrior: number, indelH: number, wKappa: number, wRate: number, wR: number, wAlignBranch: number, wAlignNode: number, wAlignSubtree: number, subtreeExpansionProb: number, wPruneGraft: number, maxRatio: number, maxSeqLen: number, maxBranchLen: number, wReattach: number, reattachK: number, pendantSigma: number, attachBeta: number, wNni: number, wNnia: number, realignOnlyWhenNecessary: boolean, subModelJson: string, gtrModelJson: string, gy94ModelJson: string, obsOff: Uint32Array, obsFlat: Uint32Array, mode2Json: string, indelOff: boolean, mixfragJson: string, raserJson: string, mutselJson: string, siteOmegaJson: string, branchOmegaJson: string, branchSiteOmegaJson: string, mutselSitesJson: string, catJson: string, partitionJson: string, cmixtureJson: string, mixdomJson: string, bandWidth: number, minimalRealignEnvelope: boolean, minimalEnvFlankErode: number, localEnvelope: boolean, adaptJson: string, x5Json: string, traitJson: string) => string;
  } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const SEED = 271828, N = 60;
  const mtName = (t: number) => (t === 9 ? 'reattachMtm' : `?${t}`);
  // Fixture matrix (≥4/6/8-taxon per the review-gate discipline): DNA-4 exercises the reattachMtm
  // REJECT path heavily (weak signal, few edges); protein-6/8 exercise accepts.
  const rmCases: Array<{ name: string; hist: () => History; rm: () => DenseRateMatrix }> = [
    { name: 'gapped DNA (4-taxon)', hist: gappedDna, rm: dnaGtr },
    { name: 'gapped protein (6-taxon)', hist: gappedProt, rm: protGtr },
    { name: 'gapped protein (8-taxon)', hist: gappedProt8, rm: protGtr },
  ];
  for (const cse of rmCases) {
    test(`${cse.name}: ${N}-iter reattachMtm trajectory + final topology/MSA matches runMCMC`, async () => {
      const h0 = cse.hist();
      const rm = cse.rm();
      const params: TKF92Params = { sub: rm, indel: INDEL };
      const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
      let finalH: History = h0;
      await runMCMC(h0, {
        seed: SEED, numIterations: N, params,
        moveWeights: { reattachMtm: 1 },   // defaults: pendantTries=4, pendantSigma=1, realign=true
        reattachAttach: 'uniform',         // PIN the ported corner (config default is uniform; CLI default is likelihood — D3)
        maxInternalSeqLenRatio: 2,         // PIN the cap ratio (don't rely on the runMCMC `?? 2` default — masking guard)
        bandWidth: Infinity, thinning: 1, burnIn: 0, logScaleBound: 0.1,
        skipSampledHistoriesStorage: true,
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        onProposal: (_a: any, _b: any, _iter: number, moveType: string, accepted: boolean, _c: any, _d: any, logHR?: number) => {
          rec.push({ moveType, logHR: logHR ?? -Infinity, accepted });
        },
        onSample: (h: History) => { finalH = h; },
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
      } as any);
      expect(rec.length).toBe(N);

      const { q, pi } = qFlatAndPi(rm);
      // wReattach=1, reattachK=4, pendantSigma=1; ratio=2 (default); no other move.
      const out = JSON.parse(mod.engine_move_chain!(serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N, 0, 0, 0.1, 0, 0, 0, 0, 0, 0, 0, 0, 0.5, 0, 2, Infinity, Infinity, 1, 4, 1, 0, 0, 0, true, '', '', '', new Uint32Array(0), new Uint32Array(0), '', false, '', '', '', '', '', '', '', '', '', '', '', Infinity, false, 0, false, '', '', '')) as {
        trace: { move_type: number; log_hr: number; accepted: boolean }[];
        final_branch_lengths: [number, number, number][];
        final_pairwise: [number, number, number[][]][];
      };
      expect(out.trace.length).toBe(N);

      let mtMismatch = 0, accMismatch = 0, maxHR = 0, nAcc = 0;
      for (let i = 0; i < N; i++) {
        if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
        if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
        if (Number.isFinite(out.trace[i].log_hr) && Number.isFinite(rec[i].logHR)) {
          maxHR = Math.max(maxHR, Math.abs(out.trace[i].log_hr - rec[i].logHR));
        } else if (Number.isFinite(out.trace[i].log_hr) !== Number.isFinite(rec[i].logHR)) accMismatch++;
        if (rec[i].accepted) nAcc++;
      }
      // final topology (branch-key set) + branch lengths.
      const tsBr = new Map<string, number>();
      for (const bk of finalH.tree) { const [a, b] = parseBranch(bk); tsBr.set(`${a},${b}`, finalH.branchLength.get(bk)!); }
      const ruBr = new Map<string, number>();
      for (const [a, b, len] of out.final_branch_lengths) ruBr.set(`${a},${b}`, len);
      let branchMismatch = 0, maxBL = 0;
      if (tsBr.size !== ruBr.size) branchMismatch++;
      for (const [key, len] of tsBr) { if (!ruBr.has(key)) { branchMismatch++; continue; } maxBL = Math.max(maxBL, Math.abs(ruBr.get(key)! - len)); }
      // final MSA.
      let pwMismatch = 0;
      for (const [lo, hi, pairs] of out.final_pairwise) {
        const al = finalH.pairwise.get(lo, hi);
        const tsPairs = al ? al.getPairs() : [];
        if (tsPairs.length !== pairs.length || pairs.some((p, i) => p[0] !== tsPairs[i][0] || p[1] !== tsPairs[i][1])) pwMismatch++;
      }
      // eslint-disable-next-line no-console
      console.log(`[engine-reattachmtm ${cse.name}] N=${N} accepted=${nAcc} mtMismatch=${mtMismatch} accMismatch=${accMismatch} maxHRΔ=${maxHR.toExponential(2)} branchMismatch=${branchMismatch} maxBLΔ=${maxBL.toExponential(2)} pwMismatch=${pwMismatch}`);
      expect(mtMismatch).toBe(0);
      expect(accMismatch).toBe(0);
      expect(maxHR).toBeLessThan(1e-6);
      expect(branchMismatch).toBe(0);
      expect(maxBL).toBeLessThan(1e-9);
      expect(pwMismatch).toBe(0);
      // NON-VACUITY: protein accepts (>0) AND rejects (<N) both happen ⇒ accMismatch=0 pins BOTH the
      // accept and the reject decision.  DNA-4 rejects heavily (few edges / weak signal) — the reject
      // path is what its rung exercises, so only require the accept guard on protein.
      if (cse.name.includes('protein')) expect(nAcc).toBeGreaterThan(0);
      expect(nAcc).toBeLessThan(N);
    });
  }
});

// P2 (D3) — the carried-CLV attachment SCORE in Rust == TS makeCarriedCLVScorer.scoreEdge.
// This is the score `likelihoodWeightedAttachmentProposal` selects regraft edges by under
// `--reattach-attach likelihood` (the CLI/production default).  Bit-identity here is what makes
// the reattachMtm likelihood-attach chain (D3 integration) bit-identical to runMCMC.  Fixture
// matrix: 4-taxon DNA + 6/8-taxon protein; every internal-node prune × T′ candidate edge.
describe('P2 (D3) — Rust engine_carried_clv_score_edge == TS scoreEdge (likelihood-attach selection score)', () => {
  const mod = getWasmModuleSync() as unknown as {
    engine_carried_clv_score_edge?: (j: string, jn: number, x: number, l: number, n: number, q: Float64Array, pi: Float64Array) => number;
  } | null;
  if (!mod || typeof mod.engine_carried_clv_score_edge !== 'function') {
    test.skip('WASM engine_carried_clv_score_edge unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const neighboursOf = (h: History, v: number): number[] => {
    const o: number[] = [];
    for (const bk of h.tree) { const [a, b] = parseBranch(bk); if (a === v) o.push(b); else if (b === v) o.push(a); }
    return o;
  };
  const subtreeNodes = (h: History, x: number, j: number): Set<number> => {
    const seen = new Set<number>([j]); const out = new Set<number>(); const st = [x];
    while (st.length) { const v = st.pop()!; if (seen.has(v)) continue; seen.add(v); out.add(v); for (const nb of neighboursOf(h, v)) if (!seen.has(nb)) st.push(nb); }
    return out;
  };
  const scoreCases: Array<{ name: string; hist: () => History; rm: () => DenseRateMatrix }> = [
    { name: 'gapped DNA (4-taxon)', hist: gappedDna, rm: dnaGtr },
    { name: 'gapped protein (6-taxon)', hist: gappedProt, rm: protGtr },
    { name: 'gapped protein (8-taxon)', hist: gappedProt8, rm: protGtr },
  ];
  for (const cse of scoreCases) {
    test(`${cse.name}: scoreEdge over every prune × T′ candidate edge matches Rust`, () => {
      const h0 = cse.hist();
      const rm = cse.rm();
      const params: TKF92Params = { sub: rm, indel: INDEL };
      const { q, pi } = qFlatAndPi(rm);
      const hjson = serializeHistory(h0);
      let maxAbsErr = 0, nFinite = 0, nBothInf = 0;
      const internals = [...GetTreeNodes(h0.tree)].filter((v) => degree(v, h0.tree) >= 3);
      for (const j of internals) {
        const nbrs = neighboursOf(h0, j);
        for (const x of nbrs) {
          if (nbrs.filter((v) => v !== x).length !== 2) continue;   // degree-3 j only (batch-path precondition)
          const X = subtreeNodes(h0, x, j);
          const scorer = makeCarriedCLVScorer(h0, j, x, params);
          for (const bk of h0.tree) {
            const [a, b] = parseBranch(bk);
            if (a === j || b === j || X.has(a) || X.has(b)) continue;   // T′ candidate edges only
            const ts = scorer.scoreEdge(a, b);
            const rs = mod.engine_carried_clv_score_edge!(hjson, j, x, a, b, q, pi);
            if (!Number.isFinite(ts) && !Number.isFinite(rs)) { nBothInf++; continue; }
            nFinite++;
            maxAbsErr = Math.max(maxAbsErr, Math.abs(ts - rs));
          }
        }
      }
      // eslint-disable-next-line no-console
      console.log(`[engine-carried-clv ${cse.name}] nFinite=${nFinite} nBothInf=${nBothInf} maxAbsErr=${maxAbsErr.toExponential(2)}`);
      expect(nFinite).toBeGreaterThan(5);      // the fixture actually exercises the scorer
      expect(maxAbsErr).toBeLessThan(1e-9);    // exact peel; 0 where all rooted nodes ≤2 children
    });
  }
});

// P2 (D3 × mixture) — the carried-CLV attachment SCORE under an ACTIVE +Γ mixture: engine
// engine_carried_clv_score_edge_mix == TS makeCarriedCLVScorer.scoreEdge where params.sub is the +Γ
// BlockyRateMatrix (tkf92ParamsFromState folds rates.gammaAlpha/gammaK into a blocky sub, EXACTLY as a
// default `--gtr --gamma` run does).  TS's scorer peels block-aware over the C·A augmented alphabet; the
// engine's CarriedClvScorer now matches via build_felsenstein_params_mixture + block-diagonal pendant/
// half + block-broadcast leaf.  Bit-identity here is what makes the reattachMtm/pruneGraft LIKELIHOOD-
// attach chain bit-identical to runMCMC UNDER +Γ (the mix-align reattachMtm-L / pruneGraft-L cases).
describe('P2 (D3 × mixture) — Rust engine_carried_clv_score_edge_mix == TS scoreEdge under +Γ', () => {
  const mod = getWasmModuleSync() as unknown as {
    engine_carried_clv_score_edge_mix?: (j: string, jn: number, x: number, l: number, n: number, q: Float64Array, pi: Float64Array, pInv: number, gammaAlpha: number, gammaK: number) => number;
  } | null;
  if (!mod || typeof mod.engine_carried_clv_score_edge_mix !== 'function') {
    test.skip('WASM engine_carried_clv_score_edge_mix unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const neighboursOf = (h: History, v: number): number[] => {
    const o: number[] = [];
    for (const bk of h.tree) { const [a, b] = parseBranch(bk); if (a === v) o.push(b); else if (b === v) o.push(a); }
    return o;
  };
  const subtreeNodes = (h: History, x: number, j: number): Set<number> => {
    const seen = new Set<number>([j]); const out = new Set<number>(); const st = [x];
    while (st.length) { const v = st.pop()!; if (seen.has(v)) continue; seen.add(v); out.add(v); for (const nb of neighboursOf(h, v)) if (!seen.has(nb)) st.push(nb); }
    return out;
  };
  // Cover +Γ, +I, AND +I+Γ so the INVARIANT-block path (build_scorer_revs → None, the
  // mixture_logexp_blockdiag None arm, build_felsenstein_params_mixture's identity block) is exercised,
  // not just the all-Scaled +Γ case.
  const mixConfigs: Array<{ label: string; pInv: number; alpha: number; k: number }> = [
    { label: '+Γ',   pInv: 0,   alpha: 0.5, k: 4 },
    { label: '+I',   pInv: 0.2, alpha: 0.5, k: 1 },
    { label: '+I+Γ', pInv: 0.2, alpha: 0.5, k: 4 },
  ];
  const scoreCases: Array<{ name: string; hist: () => History; rm: () => DenseRateMatrix }> = [
    { name: 'gapped DNA (4-taxon)', hist: gappedDna, rm: dnaGtr },
    { name: 'gapped protein (6-taxon)', hist: gappedProt, rm: protGtr },
    { name: 'gapped protein (8-taxon)', hist: gappedProt8, rm: protGtr },
  ];
  for (const mc of mixConfigs) {
    for (const cse of scoreCases) {
      test(`${cse.name} ${mc.label}: scoreEdge over every prune × T′ candidate edge matches Rust`, () => {
        const h0 = cse.hist();
        const rm = cse.rm();
        // TS mixture scorer: fold the mixture into params.sub via tkf92ParamsFromState (the BlockyRateMatrix).
        const extra = new Map<string, StateSlot>();
        if (mc.pInv > 0) extra.set('rates.invariantFraction', { kind: 'RealArray', value: [mc.pInv] });
        if (mc.k > 1) {
          extra.set('rates.gammaAlpha', { kind: 'RealArray', value: [mc.alpha] });
          extra.set('rates.gammaK', { kind: 'RealArray', value: [mc.k] });
        }
        const mixParams = tkf92ParamsFromState(extra, { sub: rm, indel: INDEL } as TKF92Params);
        const { q, pi } = qFlatAndPi(rm);
        const hjson = serializeHistory(h0);
        let maxAbsErr = 0, nFinite = 0, nBothInf = 0;
        const internals = [...GetTreeNodes(h0.tree)].filter((v) => degree(v, h0.tree) >= 3);
        for (const j of internals) {
          const nbrs = neighboursOf(h0, j);
          for (const x of nbrs) {
            if (nbrs.filter((v) => v !== x).length !== 2) continue;
            const X = subtreeNodes(h0, x, j);
            const scorer = makeCarriedCLVScorer(h0, j, x, mixParams);
            for (const bk of h0.tree) {
              const [a, b] = parseBranch(bk);
              if (a === j || b === j || X.has(a) || X.has(b)) continue;
              const ts = scorer.scoreEdge(a, b);
              const rs = mod.engine_carried_clv_score_edge_mix!(hjson, j, x, a, b, q, pi, mc.pInv, mc.alpha, mc.k);
              if (!Number.isFinite(ts) && !Number.isFinite(rs)) { nBothInf++; continue; }
              nFinite++;
              maxAbsErr = Math.max(maxAbsErr, Math.abs(ts - rs));
            }
          }
        }
        // eslint-disable-next-line no-console
        console.log(`[engine-carried-clv-mix ${mc.label} ${cse.name}] nFinite=${nFinite} nBothInf=${nBothInf} maxAbsErr=${maxAbsErr.toExponential(2)}`);
        expect(nFinite).toBeGreaterThan(5);
        expect(maxAbsErr).toBeLessThan(1e-9);    // block-aware carried peel matches TS's blocky scoreEdge
      });
    }
  }
});

// P2 (D3) — Rust reattachMtm chain with LIKELIHOOD attach == real runMCMC (the CLI/production
// default topology mover: reattachAttach='likelihood', β=0.1, K=4, σ=1, realign).  This closes the
// D5 scope gap: D5.3 validated the uniform-attach corner; here the attachment edge is selected
// ∝exp(β·carried-logSub) and logAttach = log q(rev) − log q(fwd), matching a default CLI run.
describe('P2 (D3) — Rust reattachMtm LIKELIHOOD-attach chain == real runMCMC (the CLI default)', () => {
  const mod = getWasmModuleSync() as unknown as {
    engine_move_chain?: (j: string, q: Float64Array, pi: Float64Array, l: number, m: number, r: number, seed: number, n: number, wts: number, wbs: number, bound: number, blPrior: number, indelH: number, wKappa: number, wRate: number, wR: number, wAlignBranch: number, wAlignNode: number, wAlignSubtree: number, subtreeExpansionProb: number, wPruneGraft: number, maxRatio: number, maxSeqLen: number, maxBranchLen: number, wReattach: number, reattachK: number, pendantSigma: number, attachBeta: number, wNni: number, wNnia: number, realignOnlyWhenNecessary: boolean, subModelJson: string, gtrModelJson: string, gy94ModelJson: string, obsOff: Uint32Array, obsFlat: Uint32Array, mode2Json: string, indelOff: boolean, mixfragJson: string, raserJson: string, mutselJson: string, siteOmegaJson: string, branchOmegaJson: string, branchSiteOmegaJson: string, mutselSitesJson: string, catJson: string, partitionJson: string, cmixtureJson: string, mixdomJson: string, bandWidth: number, minimalRealignEnvelope: boolean, minimalEnvFlankErode: number, localEnvelope: boolean, adaptJson: string, x5Json: string, traitJson: string) => string;
  } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const SEED = 314159, N = 60, BETA = 0.1;
  const rmCases: Array<{ name: string; hist: () => History; rm: () => DenseRateMatrix }> = [
    { name: 'gapped DNA (4-taxon)', hist: gappedDna, rm: dnaGtr },
    { name: 'gapped protein (6-taxon)', hist: gappedProt, rm: protGtr },
    { name: 'gapped protein (8-taxon)', hist: gappedProt8, rm: protGtr },
  ];
  for (const cse of rmCases) {
    test(`${cse.name}: ${N}-iter likelihood-attach reattachMtm matches runMCMC (selection + logAttach + final MSA)`, async () => {
      const h0 = cse.hist();
      const rm = cse.rm();
      const params: TKF92Params = { sub: rm, indel: INDEL };
      const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
      let finalH: History = h0;
      await runMCMC(h0, {
        seed: SEED, numIterations: N, params,
        moveWeights: { reattachMtm: 1 },
        reattachAttach: 'likelihood', reattachAttachBeta: BETA,   // the CLI/production default attach policy (D3)
        maxInternalSeqLenRatio: 2,
        bandWidth: Infinity, thinning: 1, burnIn: 0, logScaleBound: 0.1,
        skipSampledHistoriesStorage: true,
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        onProposal: (_a: any, _b: any, _iter: number, mt: string, accepted: boolean, _c: any, _d: any, logHR?: number) => {
          rec.push({ moveType: mt, logHR: logHR ?? -Infinity, accepted });
        },
        onSample: (h: History) => { finalH = h; },
      } as any);
      expect(rec.length).toBe(N);
      const { q, pi } = qFlatAndPi(rm);
      const out = JSON.parse(mod.engine_move_chain!(serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N, 0, 0, 0.1, 0, 0, 0, 0, 0, 0, 0, 0, 0.5, 0, 2, Infinity, Infinity, 1, 4, 1, BETA, 0, 0, true, '', '', '', new Uint32Array(0), new Uint32Array(0), '', false, '', '', '', '', '', '', '', '', '', '', '', Infinity, false, 0, false, '', '', '')) as {
        trace: { move_type: number; log_hr: number; accepted: boolean }[];
        final_branch_lengths: [number, number, number][];
        final_pairwise: [number, number, number[][]][];
      };
      // selection + accept parity + logHR
      let accMismatch = 0, mtMismatch = 0, nAcc = 0, maxHRΔ = 0;
      for (let i = 0; i < N; i++) {
        if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
        if (rec[i].moveType !== 'reattachMtm') mtMismatch++;
        if (rec[i].accepted) nAcc++;
        if (Number.isFinite(out.trace[i].log_hr) && Number.isFinite(rec[i].logHR)) {
          maxHRΔ = Math.max(maxHRΔ, Math.abs(out.trace[i].log_hr - rec[i].logHR));
        } else if (Number.isFinite(out.trace[i].log_hr) !== Number.isFinite(rec[i].logHR)) accMismatch++;   // finite-XOR (D5.3 rigor)
      }
      // final branch-length parity
      const rustBL = new Map<string, number>();
      for (const [a, b, v] of out.final_branch_lengths) rustBL.set(`${a},${b}`, v);
      let branchMismatch = 0, maxBL = 0;
      for (const bk of finalH.tree) { const [a, b] = parseBranch(bk); const rv = rustBL.get(`${a},${b}`); if (rv === undefined) branchMismatch++; else maxBL = Math.max(maxBL, Math.abs(rv - finalH.branchLength.get(bk)!)); }
      // final MSA (every branch's pairwise) parity
      const rustPW = new Map<string, string>();
      for (const [a, b, pairs] of out.final_pairwise) rustPW.set(`${a},${b}`, JSON.stringify(pairs));
      let pwMismatch = 0;
      for (const bk of finalH.tree) {
        const [lo, hi] = parseBranch(bk);
        const al = finalH.pairwise.get(lo, hi);
        const tsPairs = JSON.stringify(al ? al.getPairs().map(([x, y]) => [x, y]) : []);
        if (rustPW.get(`${lo},${hi}`) !== tsPairs) pwMismatch++;
      }
      // eslint-disable-next-line no-console
      console.log(`[engine-reattach-likelihood ${cse.name}] N=${N} β=${BETA} accepted=${nAcc} mtMismatch=${mtMismatch} accMismatch=${accMismatch} maxHRΔ=${maxHRΔ.toExponential(2)} branchMismatch=${branchMismatch} maxBLΔ=${maxBL.toExponential(2)} pwMismatch=${pwMismatch}`);
      expect(mtMismatch).toBe(0);
      expect(accMismatch).toBe(0);       // likelihood SELECTION + accept decision bit-match (incl. finite-XOR)
      expect(maxHRΔ).toBeLessThan(1e-6);  // logHR (selection density + w_z + logAttach) machine-precision, no sub-flip bias
      expect(branchMismatch).toBe(0);
      expect(maxBL).toBeLessThan(1e-9);
      expect(pwMismatch).toBe(0);        // final MSA bit-identical
      if (cse.name.includes('protein')) expect(nAcc).toBeGreaterThan(0);
      expect(nAcc).toBeLessThan(N);
    });
  }
});

// P2 (D3) — Rust pruneGraft chain with LIKELIHOOD attach == real runMCMC.  pruneGraft is the OTHER
// cfgAttach consumer (core-moves.ts:198 `attach: ctx.cfgAttach`), so faithfulness requires it match
// the CLI default too.  Same helpers as reattachMtm (propose_attachment_point_likelihood +
// attach_log_hr_likelihood), K=1, non-realigning.
describe('P2 (D3) — Rust pruneGraft LIKELIHOOD-attach chain == real runMCMC', () => {
  const mod = getWasmModuleSync() as unknown as {
    engine_move_chain?: (j: string, q: Float64Array, pi: Float64Array, l: number, m: number, r: number, seed: number, n: number, wts: number, wbs: number, bound: number, blPrior: number, indelH: number, wKappa: number, wRate: number, wR: number, wAlignBranch: number, wAlignNode: number, wAlignSubtree: number, subtreeExpansionProb: number, wPruneGraft: number, maxRatio: number, maxSeqLen: number, maxBranchLen: number, wReattach: number, reattachK: number, pendantSigma: number, attachBeta: number, wNni: number, wNnia: number, realignOnlyWhenNecessary: boolean, subModelJson: string, gtrModelJson: string, gy94ModelJson: string, obsOff: Uint32Array, obsFlat: Uint32Array, mode2Json: string, indelOff: boolean, mixfragJson: string, raserJson: string, mutselJson: string, siteOmegaJson: string, branchOmegaJson: string, branchSiteOmegaJson: string, mutselSitesJson: string, catJson: string, partitionJson: string, cmixtureJson: string, mixdomJson: string, bandWidth: number, minimalRealignEnvelope: boolean, minimalEnvFlankErode: number, localEnvelope: boolean, adaptJson: string, x5Json: string, traitJson: string) => string;
  } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const SEED = 161803, N = 60, BETA = 0.1;
  const rmCases: Array<{ name: string; hist: () => History; rm: () => DenseRateMatrix }> = [
    { name: 'gapped DNA (4-taxon)', hist: gappedDna, rm: dnaGtr },
    { name: 'gapped protein (6-taxon)', hist: gappedProt, rm: protGtr },
    { name: 'gapped protein (8-taxon)', hist: gappedProt8, rm: protGtr },
  ];
  for (const cse of rmCases) {
    test(`${cse.name}: ${N}-iter likelihood-attach pruneGraft matches runMCMC (selection + logAttach + final MSA)`, async () => {
      const h0 = cse.hist();
      const rm = cse.rm();
      const params: TKF92Params = { sub: rm, indel: INDEL };
      const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
      let finalH: History = h0;
      await runMCMC(h0, {
        seed: SEED, numIterations: N, params,
        moveWeights: { pruneGraft: 1 },
        reattachAttach: 'likelihood', reattachAttachBeta: BETA,
        maxInternalSeqLenRatio: 2,
        bandWidth: Infinity, thinning: 1, burnIn: 0, logScaleBound: 0.1,
        skipSampledHistoriesStorage: true,
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        onProposal: (_a: any, _b: any, _iter: number, mt: string, accepted: boolean, _c: any, _d: any, logHR?: number) => {
          rec.push({ moveType: mt, logHR: logHR ?? -Infinity, accepted });
        },
        onSample: (h: History) => { finalH = h; },
      } as any);
      expect(rec.length).toBe(N);
      const { q, pi } = qFlatAndPi(rm);
      const out = JSON.parse(mod.engine_move_chain!(serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N, 0, 0, 0.1, 0, 0, 0, 0, 0, 0, 0, 0, 0.5, 1, 2, Infinity, Infinity, 0, 4, 1, BETA, 0, 0, true, '', '', '', new Uint32Array(0), new Uint32Array(0), '', false, '', '', '', '', '', '', '', '', '', '', '', Infinity, false, 0, false, '', '', '')) as {
        trace: { move_type: number; log_hr: number; accepted: boolean }[];
        final_branch_lengths: [number, number, number][];
        final_pairwise: [number, number, number[][]][];
      };
      let accMismatch = 0, mtMismatch = 0, nAcc = 0, maxHRΔ = 0;
      for (let i = 0; i < N; i++) {
        if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
        if (rec[i].moveType !== 'pruneGraft') mtMismatch++;
        if (rec[i].accepted) nAcc++;
        if (Number.isFinite(out.trace[i].log_hr) && Number.isFinite(rec[i].logHR)) maxHRΔ = Math.max(maxHRΔ, Math.abs(out.trace[i].log_hr - rec[i].logHR));
        else if (Number.isFinite(out.trace[i].log_hr) !== Number.isFinite(rec[i].logHR)) accMismatch++;   // finite-XOR (D5.3 rigor)
      }
      const rustBL = new Map<string, number>();
      for (const [a, b, v] of out.final_branch_lengths) rustBL.set(`${a},${b}`, v);
      let branchMismatch = 0, maxBL = 0;
      for (const bk of finalH.tree) { const [a, b] = parseBranch(bk); const rv = rustBL.get(`${a},${b}`); if (rv === undefined) branchMismatch++; else maxBL = Math.max(maxBL, Math.abs(rv - finalH.branchLength.get(bk)!)); }
      const rustPW = new Map<string, string>();
      for (const [a, b, pairs] of out.final_pairwise) rustPW.set(`${a},${b}`, JSON.stringify(pairs));
      let pwMismatch = 0;
      for (const bk of finalH.tree) { const [lo, hi] = parseBranch(bk); const al = finalH.pairwise.get(lo, hi); const tsPairs = JSON.stringify(al ? al.getPairs().map(([x, y]) => [x, y]) : []); if (rustPW.get(`${lo},${hi}`) !== tsPairs) pwMismatch++; }
      // eslint-disable-next-line no-console
      console.log(`[engine-pg-likelihood ${cse.name}] N=${N} β=${BETA} accepted=${nAcc} mtMismatch=${mtMismatch} accMismatch=${accMismatch} maxHRΔ=${maxHRΔ.toExponential(2)} branchMismatch=${branchMismatch} maxBLΔ=${maxBL.toExponential(2)} pwMismatch=${pwMismatch}`);
      expect(mtMismatch).toBe(0);
      expect(accMismatch).toBe(0);
      expect(maxHRΔ).toBeLessThan(1e-6);   // logHR machine-precision, no sub-flip bias (D5.3 rigor)
      expect(branchMismatch).toBe(0);
      expect(maxBL).toBeLessThan(1e-9);
      expect(pwMismatch).toBe(0);
      if (cse.name.includes('protein')) expect(nAcc).toBeGreaterThan(0);   // non-vacuity: likelihood PG accepts
      expect(nAcc).toBeLessThan(N);
    });
  }
});

// P2 (NNI) — Rust nni / nniAlign chains == real runMCMC.  NNI = the symmetric nearest-neighbour
// interchange (attach:'nn', K=1, inherited pendant): nni (MT=10) non-realigning, nniAlign (MT=11)
// realigning.  Selection is a ONE-draw pick over the 2(n−3) interchanges; logAttach = 0 (count
// invariant).  DNA-4 (gappedDna has a degree-2 root ⇒ NO both-degree-3 internal edge ⇒ 0 interchanges)
// exercises the empty-set reject path (both reject every iter, in rng lockstep); protein-6/8 have real
// interchanges.  NNIA is validated at the FULL-envelope corner (realignOnlyWhenNecessary=false,
// minimalRealignEnvelope=false — the CLI defaults for those are DEFERRED-BY-NAME, §15).
describe('P2 (NNI) — Rust nni / nniAlign chains == real runMCMC (attach:nn, K=1)', () => {
  const mod = getWasmModuleSync() as unknown as {
    engine_move_chain?: (j: string, q: Float64Array, pi: Float64Array, l: number, m: number, r: number, seed: number, n: number, wts: number, wbs: number, bound: number, blPrior: number, indelH: number, wKappa: number, wRate: number, wR: number, wAlignBranch: number, wAlignNode: number, wAlignSubtree: number, subtreeExpansionProb: number, wPruneGraft: number, maxRatio: number, maxSeqLen: number, maxBranchLen: number, wReattach: number, reattachK: number, pendantSigma: number, attachBeta: number, wNni: number, wNnia: number, realignOnlyWhenNecessary: boolean, subModelJson: string, gtrModelJson: string, gy94ModelJson: string, obsOff: Uint32Array, obsFlat: Uint32Array, mode2Json: string, indelOff: boolean, mixfragJson: string, raserJson: string, mutselJson: string, siteOmegaJson: string, branchOmegaJson: string, branchSiteOmegaJson: string, mutselSitesJson: string, catJson: string, partitionJson: string, cmixtureJson: string, mixdomJson: string, bandWidth: number, minimalRealignEnvelope: boolean, minimalEnvFlankErode: number, localEnvelope: boolean, adaptJson: string, x5Json: string, traitJson: string) => string;
  } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const N = 60;
  const nniCases: Array<{ name: string; hist: () => History; rm: () => DenseRateMatrix }> = [
    { name: 'gapped DNA (4-taxon, 0 interchanges → empty-set reject path)', hist: gappedDna, rm: dnaGtr },
    { name: 'gapped protein (6-taxon)', hist: gappedProt, rm: protGtr },
    { name: 'gapped protein (8-taxon)', hist: gappedProt8, rm: protGtr },
  ];
  // [moveName, moveTypeCode, realign, seed, wNni, wNnia, runMCMC weightKey]
  // realignOnly=true is the NNIA CLI DEFAULT (the F2.10 Part-1 downgrade, now ported); realignOnly=false
  // is the full-envelope corner.  nni (non-realigning) is unaffected by the flag.
  const variants: Array<{ move: string; code: number; seed: number; wNni: number; wNnia: number; realignOnly: boolean; label: string }> = [
    { move: 'nni', code: 10, seed: 141421, wNni: 1, wNnia: 0, realignOnly: true, label: 'nni' },
    { move: 'nniAlign', code: 11, seed: 173205, wNni: 0, wNnia: 1, realignOnly: true, label: 'nniAlign realignOnly=true (CLI default)' },
    { move: 'nniAlign', code: 11, seed: 271828, wNni: 0, wNnia: 1, realignOnly: false, label: 'nniAlign realignOnly=false (full envelope)' },
  ];
  for (const v of variants) {
    for (const cse of nniCases) {
      test(`${v.label}: ${cse.name}: ${N}-iter matches runMCMC (selection + logHR + final MSA)`, async () => {
        const h0 = cse.hist();
        const rm = cse.rm();
        const params: TKF92Params = { sub: rm, indel: INDEL };
        const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
        let finalH: History = h0;
        const cfg: Record<string, unknown> = {
          seed: v.seed, numIterations: N, params,
          moveWeights: v.move === 'nni' ? { nni: 1 } : { nniAlign: 1 },
          maxInternalSeqLenRatio: 2,
          bandWidth: Infinity, thinning: 1, burnIn: 0, logScaleBound: 0.1,
          skipSampledHistoriesStorage: true,
          // eslint-disable-next-line @typescript-eslint/no-explicit-any
          onProposal: (_a: any, _b: any, _iter: number, mt: string, accepted: boolean, _c: any, _d: any, logHR?: number) => {
            rec.push({ moveType: mt, logHR: logHR ?? -Infinity, accepted });
          },
          onSample: (h: History) => { finalH = h; },
        };
        // NNIA: realignOnlyWhenNecessary is now PORTED (F2.10 Part-1); test both true (CLI default) and
        // false (full envelope).  minimalRealignEnvelope (Part-2) stays DEFERRED — its CLI default is false.
        if (v.move === 'nniAlign') { cfg.realignOnlyWhenNecessary = v.realignOnly; cfg.minimalRealignEnvelope = false; }
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        await runMCMC(h0, cfg as any);
        expect(rec.length).toBe(N);
        const { q, pi } = qFlatAndPi(rm);
        const out = JSON.parse(mod.engine_move_chain!(serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, v.seed, N, 0, 0, 0.1, 0, 0, 0, 0, 0, 0, 0, 0, 0.5, 0, 2, Infinity, Infinity, 0, 4, 1, 0, v.wNni, v.wNnia, v.realignOnly, '', '', '', new Uint32Array(0), new Uint32Array(0), '', false, '', '', '', '', '', '', '', '', '', '', '', Infinity, false, 0, false, '', '', '')) as {
          trace: { move_type: number; log_hr: number; accepted: boolean }[];
          final_branch_lengths: [number, number, number][];
          final_pairwise: [number, number, number[][]][];
        };
        let accMismatch = 0, mtMismatch = 0, nAcc = 0, maxHRΔ = 0;
        for (let i = 0; i < N; i++) {
          if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
          if (rec[i].moveType !== v.move || out.trace[i].move_type !== v.code) mtMismatch++;
          if (rec[i].accepted) nAcc++;
          if (Number.isFinite(out.trace[i].log_hr) && Number.isFinite(rec[i].logHR)) maxHRΔ = Math.max(maxHRΔ, Math.abs(out.trace[i].log_hr - rec[i].logHR));
          else if (Number.isFinite(out.trace[i].log_hr) !== Number.isFinite(rec[i].logHR)) accMismatch++;
        }
        const rustBL = new Map<string, number>();
        for (const [a, b, val] of out.final_branch_lengths) rustBL.set(`${a},${b}`, val);
        let branchMismatch = 0, maxBL = 0;
        for (const bk of finalH.tree) { const [a, b] = parseBranch(bk); const rv = rustBL.get(`${a},${b}`); if (rv === undefined) branchMismatch++; else maxBL = Math.max(maxBL, Math.abs(rv - finalH.branchLength.get(bk)!)); }
        const rustPW = new Map<string, string>();
        for (const [a, b, pairs] of out.final_pairwise) rustPW.set(`${a},${b}`, JSON.stringify(pairs));
        let pwMismatch = 0;
        for (const bk of finalH.tree) { const [lo, hi] = parseBranch(bk); const al = finalH.pairwise.get(lo, hi); const tsPairs = JSON.stringify(al ? al.getPairs().map(([x, y]) => [x, y]) : []); if (rustPW.get(`${lo},${hi}`) !== tsPairs) pwMismatch++; }
        // eslint-disable-next-line no-console
        console.log(`[engine-${v.move} ${cse.name}] N=${N} accepted=${nAcc} mtMismatch=${mtMismatch} accMismatch=${accMismatch} maxHRΔ=${maxHRΔ.toExponential(2)} branchMismatch=${branchMismatch} maxBLΔ=${maxBL.toExponential(2)} pwMismatch=${pwMismatch}`);
        expect(mtMismatch).toBe(0);
        expect(accMismatch).toBe(0);
        expect(maxHRΔ).toBeLessThan(1e-6);
        expect(branchMismatch).toBe(0);
        expect(maxBL).toBeLessThan(1e-9);
        expect(pwMismatch).toBe(0);
        if (cse.name.includes('protein')) expect(nAcc).toBeGreaterThan(0);   // real interchanges accept
      });
    }
  }
});

// §X5a (the CLI-flag reattach-family moves) — SPRA (pruneGraftAlign) + slideNode + slideNodeAlign, each
// routed through reattachMTMProposal {K:1, pendant:'inherited'}: SPRA under the SHARED cfgAttach policy
// (uniform / likelihood D3) with realignOnlyWhenNecessary + minimalRealignEnvelope at the CLI default
// (?? true); slideNode (non-realigning) / slideNodeAlign (realigning) under the DISTANCE-WEIGHTED attach
// (reach/decay), which threads NEITHER realign flag (⇒ both off).  Each isolated (moveWeights {oneMove:1},
// like the NNI gate) vs real runMCMC — selection + logHR + final MSA/branch-lengths bit-identical.
describe('§X5a (reattach-family CLI moves) — SPRA / slideNode / slideNodeAlign chains == real runMCMC', () => {
  const mod = getWasmModuleSync() as unknown as {
    engine_move_chain?: (j: string, q: Float64Array, pi: Float64Array, l: number, m: number, r: number, seed: number, n: number, wts: number, wbs: number, bound: number, blPrior: number, indelH: number, wKappa: number, wRate: number, wR: number, wAlignBranch: number, wAlignNode: number, wAlignSubtree: number, subtreeExpansionProb: number, wPruneGraft: number, maxRatio: number, maxSeqLen: number, maxBranchLen: number, wReattach: number, reattachK: number, pendantSigma: number, attachBeta: number, wNni: number, wNnia: number, realignOnlyWhenNecessary: boolean, subModelJson: string, gtrModelJson: string, gy94ModelJson: string, obsOff: Uint32Array, obsFlat: Uint32Array, mode2Json: string, indelOff: boolean, mixfragJson: string, raserJson: string, mutselJson: string, siteOmegaJson: string, branchOmegaJson: string, branchSiteOmegaJson: string, mutselSitesJson: string, catJson: string, partitionJson: string, cmixtureJson: string, mixdomJson: string, bandWidth: number, minimalRealignEnvelope: boolean, minimalEnvFlankErode: number, localEnvelope: boolean, adaptJson: string, x5Json: string, traitJson: string) => string;
  } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const N = 60, BETA = 0.1;
  const x5Cases: Array<{ name: string; hist: () => History; rm: () => DenseRateMatrix }> = [
    { name: 'gapped DNA (4-taxon)', hist: gappedDna, rm: dnaGtr },
    { name: 'gapped protein (6-taxon)', hist: gappedProt, rm: protGtr },
    { name: 'gapped protein (8-taxon)', hist: gappedProt8, rm: protGtr },
  ];
  // Each variant: the TS move key + its engine move-code, the attach policy, the SPRA realign flags (CLI
  // default ?? true), the slide reach/decay, the engine seed, and the engine x5_json config (snake_case to
  // match the Rust X5Cfg serde fields).  `reattachAttach:'likelihood'` ⇒ cfgAttach likelihood (engine
  // attachBeta=BETA); omitted ⇒ uniform (attachBeta=0).
  const variants: Array<{
    label: string; move: string; code: number; seed: number; attachBeta: number;
    likelihood: boolean; spraRealignOnly?: boolean; spraMinimalEnv?: boolean;
    slideReach?: number; slideDecay?: number; x5: Record<string, unknown>;
  }> = [
    { label: 'pruneGraftAlign (likelihood, realignOnly+minimalEnv — CLI default)', move: 'pruneGraftAlign', code: 95, seed: 0x5A1111, attachBeta: BETA, likelihood: true, spraRealignOnly: true, spraMinimalEnv: true, x5: { w_prune_graft_align: 1, spra_realign_only: true, spra_minimal_env: true } },
    { label: 'pruneGraftAlign (uniform, full envelope)', move: 'pruneGraftAlign', code: 95, seed: 0x5A2222, attachBeta: 0, likelihood: false, spraRealignOnly: false, spraMinimalEnv: false, x5: { w_prune_graft_align: 1, spra_realign_only: false, spra_minimal_env: false } },
    { label: 'slideNode (non-realigning, reach=2, decay=0.5)', move: 'slideNode', code: 96, seed: 0x5A3333, attachBeta: 0, likelihood: false, slideReach: 2, slideDecay: 0.5, x5: { w_slide_node: 1, slide_reach: 2, slide_decay: 0.5 } },
    { label: 'slideNodeAlign (realigning, reach=2, decay=0.5)', move: 'slideNodeAlign', code: 97, seed: 0x5A4444, attachBeta: 0, likelihood: false, slideReach: 2, slideDecay: 0.5, x5: { w_slide_node_align: 1, slide_reach: 2, slide_decay: 0.5 } },
  ];
  for (const v of variants) {
    for (const cse of x5Cases) {
      test(`${v.label}: ${cse.name}: ${N}-iter matches runMCMC (selection + logHR + final MSA/BL)`, async () => {
        const h0 = cse.hist();
        const rm = cse.rm();
        const params: TKF92Params = { sub: rm, indel: INDEL };
        const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
        let finalH: History = h0;
        const cfg: Record<string, unknown> = {
          seed: v.seed, numIterations: N, params,
          moveWeights: { [v.move]: 1 },
          maxInternalSeqLenRatio: 2,
          bandWidth: Infinity, thinning: 1, burnIn: 0, logScaleBound: 0.1,
          skipSampledHistoriesStorage: true,
          // eslint-disable-next-line @typescript-eslint/no-explicit-any
          onProposal: (_a: any, _b: any, _iter: number, mt: string, accepted: boolean, _c: any, _d: any, logHR?: number) => {
            rec.push({ moveType: mt, logHR: logHR ?? -Infinity, accepted });
          },
          onSample: (h: History) => { finalH = h; },
        };
        if (v.likelihood) { cfg.reattachAttach = 'likelihood'; cfg.reattachAttachBeta = BETA; }
        // SPRA reads config.realignOnlyWhenNecessary/minimalRealignEnvelope (?? true); set them to the
        // variant's resolved values so the engine's spra_* match.  slideNode/slideNodeAlign ignore them.
        if (v.spraRealignOnly !== undefined) cfg.realignOnlyWhenNecessary = v.spraRealignOnly;
        if (v.spraMinimalEnv !== undefined) cfg.minimalRealignEnvelope = v.spraMinimalEnv;
        if (v.slideReach !== undefined) { cfg.slideReach = v.slideReach; cfg.slideDecay = v.slideDecay; }
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        await runMCMC(h0, cfg as any);
        expect(rec.length).toBe(N);
        const { q, pi } = qFlatAndPi(rm);
        const x5Json = JSON.stringify(v.x5);
        const out = JSON.parse(mod.engine_move_chain!(serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, v.seed, N, 0, 0, 0.1, 0, 0, 0, 0, 0, 0, 0, 0, 0.5, 0, 2, Infinity, Infinity, 0, 4, 1, v.attachBeta, 0, 0, true, '', '', '', new Uint32Array(0), new Uint32Array(0), '', false, '', '', '', '', '', '', '', '', '', '', '', Infinity, false, 0, false, '', x5Json, '')) as {
          trace: { move_type: number; log_hr: number; accepted: boolean }[];
          final_branch_lengths: [number, number, number][];
          final_pairwise: [number, number, number[][]][];
        };
        let accMismatch = 0, mtMismatch = 0, nAcc = 0, maxHRΔ = 0;
        for (let i = 0; i < N; i++) {
          if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
          if (rec[i].moveType !== v.move || out.trace[i].move_type !== v.code) mtMismatch++;
          if (rec[i].accepted) nAcc++;
          if (Number.isFinite(out.trace[i].log_hr) && Number.isFinite(rec[i].logHR)) maxHRΔ = Math.max(maxHRΔ, Math.abs(out.trace[i].log_hr - rec[i].logHR));
          else if (Number.isFinite(out.trace[i].log_hr) !== Number.isFinite(rec[i].logHR)) accMismatch++;
        }
        const rustBL = new Map<string, number>();
        for (const [a, b, val] of out.final_branch_lengths) rustBL.set(`${a},${b}`, val);
        let branchMismatch = 0, maxBL = 0;
        for (const bk of finalH.tree) { const [a, b] = parseBranch(bk); const rv = rustBL.get(`${a},${b}`); if (rv === undefined) branchMismatch++; else maxBL = Math.max(maxBL, Math.abs(rv - finalH.branchLength.get(bk)!)); }
        const rustPW = new Map<string, string>();
        for (const [a, b, pairs] of out.final_pairwise) rustPW.set(`${a},${b}`, JSON.stringify(pairs));
        let pwMismatch = 0;
        for (const bk of finalH.tree) { const [lo, hi] = parseBranch(bk); const al = finalH.pairwise.get(lo, hi); const tsPairs = JSON.stringify(al ? al.getPairs().map(([x, y]) => [x, y]) : []); if (rustPW.get(`${lo},${hi}`) !== tsPairs) pwMismatch++; }
        // eslint-disable-next-line no-console
        console.log(`[engine-${v.move} ${cse.name}] N=${N} accepted=${nAcc} mtMismatch=${mtMismatch} accMismatch=${accMismatch} maxHRΔ=${maxHRΔ.toExponential(2)} branchMismatch=${branchMismatch} maxBLΔ=${maxBL.toExponential(2)} pwMismatch=${pwMismatch}`);
        expect(mtMismatch).toBe(0);
        expect(accMismatch).toBe(0);
        expect(maxHRΔ).toBeLessThan(1e-6);
        expect(branchMismatch).toBe(0);
        expect(maxBL).toBeLessThan(1e-9);
        expect(pwMismatch).toBe(0);
        if (cse.name.includes('protein')) expect(nAcc).toBeGreaterThan(0);   // non-vacuity: the move accepts
      });
    }
  }
});

// §X5a (GTR × SPRA/slideNodeAlign) — the adversarial-review Finding-1 regression gate.  SPRA's
// likelihood-attach selection + logAttach now score at `prop_q` (TS `params.sub` = the CURRENT folded Q
// on a GTR-sampled chain), not the frozen base — so a GTR-sampling chain whose generator has drifted off
// its seed must still match runMCMC bit-for-bit.  Also exercises Finding-2: the SPRA x5_json OMITS
// spra_realign_only/spra_minimal_env so the engine's serde default (TRUE, = TS `config.X ?? true`) is the
// thing under test.  slideNodeAlign's realign emission (prop_q) under GTR is covered too.  The static-matrix
// §X5a gate cannot see Finding-1 (there q==scorer_q==prop_q); only a SAMPLED generator exposes it.
describe('§X5a (GTR × SPRA/slideNodeAlign) — likelihood-attach + realign emission track the SAMPLED generator == runMCMC', () => {
  const mod = getWasmModuleSync() as unknown as { engine_move_chain?: (...a: unknown[]) => string } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const SEED = 515151, N = 100, FREQ_K = 4, FREQ_S = 8, EXCH_K = 4, A_PI = 1, A_RHO = 1, B_RHO = 1, STAR = 2;
  // Variant A isolates Finding-1 (SPRA likelihood attach under GTR, full-envelope so no minimal-env
  // confound); B adds the CLI-default F2.10 flags via the serde default (Finding-2) + minimalEnv×GTR;
  // C is slideNodeAlign's realign emission under GTR.
  const VARIANTS: Array<{ label: string; move: string; code: number; beta: number; x5: Record<string, unknown>; cfgExtra: Record<string, unknown> }> = [
    { label: 'SPRA likelihood β=1, full envelope', move: 'pruneGraftAlign', code: 95, beta: 1, x5: { w_prune_graft_align: STAR, spra_realign_only: false, spra_minimal_env: false }, cfgExtra: { reattachAttach: 'likelihood', reattachAttachBeta: 1, realignOnlyWhenNecessary: false, minimalRealignEnvelope: false } },
    { label: 'SPRA likelihood β=1, CLI default (serde-default F2.10 flags)', move: 'pruneGraftAlign', code: 95, beta: 1, x5: { w_prune_graft_align: STAR }, cfgExtra: { reattachAttach: 'likelihood', reattachAttachBeta: 1 } },
    { label: 'slideNodeAlign reach=2 decay=0.5', move: 'slideNodeAlign', code: 97, beta: 0, x5: { w_slide_node_align: STAR, slide_reach: 2, slide_decay: 0.5 }, cfgExtra: { slideReach: 2, slideDecay: 0.5 } },
  ];
  for (const V of VARIANTS) {
    for (const cse of CASES) {
      test(`${cse.name} [${V.label}]: GTR freq+exch + ${V.move} chain matches runMCMC (final exch/freq + BL bit-identical)`, async () => {
        const h0 = cse.hist();
        const rm = cse.rm();
        const k = rm.getSize();
        const nexch = (k * (k - 1)) / 2;
        const exch = Array.from({ length: nexch }, (_, i) => 1 + ((i * 5) % 9) * 0.3);
        const raw = Array.from({ length: k }, (_, i) => 1 + ((i * 3) % 7) * 0.4);
        const fs = raw.reduce((a, b) => a + b, 0);
        const freq = raw.map((v) => v / fs);
        const base: TKF92Params = { sub: rm, indel: INDEL };
        const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
        const result = await runMCMC(h0, {
          seed: SEED, numIterations: N, params: base,
          moveWeights: { treeScale: 1, branchSlide: 1, [V.move]: STAR } as Record<string, number>,
          ...V.cfgExtra,
          priorTerms: [gtrBlockGibbsPrior(base, { init: { exchangeabilities: exch, frequencies: freq }, normalize: true, freqWeight: 1, exchWeight: 1, aPi: A_PI, aRho: A_RHO, bRho: B_RHO, freqBlockSize: FREQ_K, freqConc: FREQ_S, blockSize: EXCH_K })],
          bandWidth: Infinity, maxInternalSeqLenRatio: 2,
          thinning: 1, burnIn: 0, logScaleBound: 0.1, skipSampledHistoriesStorage: true,
          // eslint-disable-next-line @typescript-eslint/no-explicit-any
          onProposal: (_a: any, _b: any, _i: number, mt: string, acc: boolean, _c: any, _d: any, logHR?: number) => { rec.push({ moveType: mt, logHR: logHR ?? -Infinity, accepted: acc }); },
        } as any);
        expect(rec.length).toBe(N);
        const gtrModelJson = JSON.stringify({ exch, freq, normalize: true, w_freq: 1, freq_k: FREQ_K, freq_s: FREQ_S, a_pi: A_PI, w_exch: 1, exch_k: EXCH_K, a_rho: A_RHO, b_rho: B_RHO });
        const x5Json = JSON.stringify(V.x5);
        const { q, pi } = qFlatAndPi(rm);
        const out = JSON.parse(mod.engine_move_chain!(serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N,
          1, 1, 0.1, 0, 0, 0, 0, 0, 0, 0, 0, 0.5, 0, 2, Infinity, Infinity, 0, 4, 1, V.beta, 0, 0, true,
          '', gtrModelJson, '', new Uint32Array(0), new Uint32Array(0), '', false, '', '', '', '', '', '', '', '', '', '', '', Infinity, false, 0, false, '', x5Json, '')) as {
          trace: { move_type: number; log_hr: number; accepted: boolean }[];
          final_branch_lengths: [number, number, number][];
          final_gtr: [number[], number[]] | null;
        };
        const mtName = (t: number) => (t === 0 ? 'treeScale' : t === 1 ? 'branchSlide' : t === V.code ? V.move : 'termOperator');
        let maxHR = 0, mtMismatch = 0, accMismatch = 0, nTopo = 0, nTopoAcc = 0;
        for (let i = 0; i < N; i++) {
          if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
          if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
          if (Number.isFinite(out.trace[i].log_hr) && Number.isFinite(rec[i].logHR)) maxHR = Math.max(maxHR, Math.abs(out.trace[i].log_hr - rec[i].logHR));
          else if (Number.isFinite(out.trace[i].log_hr) !== Number.isFinite(rec[i].logHR)) accMismatch++;
          if (out.trace[i].move_type === V.code) { nTopo++; if (out.trace[i].accepted) nTopoAcc++; }
        }
        const tsFreq = result.finalExtra.get('gtr.frequencies')!.value as number[];
        const tsExch = result.finalExtra.get('gtr.exchangeabilities')!.value as number[];
        let maxGtr = 0;
        for (let i = 0; i < k; i++) maxGtr = Math.max(maxGtr, Math.abs(out.final_gtr![1][i] - tsFreq[i]));
        for (let i = 0; i < nexch; i++) maxGtr = Math.max(maxGtr, Math.abs(out.final_gtr![0][i] - tsExch[i]));
        const tsFinalBL = [...result.finalHistory.tree].map((bk) => { const [a, b] = parseBranch(bk); return [a, b, result.finalHistory.branchLength.get(bk)!] as [number, number, number]; });
        let maxBL = 0;
        const engBL = new Map(out.final_branch_lengths.map(([a, b, l]) => [makeBranchKey(a, b), l]));
        for (const [a, b, len] of tsFinalBL) { const e = engBL.get(makeBranchKey(a, b)); if (e !== undefined) maxBL = Math.max(maxBL, Math.abs(e - len)); }
        // eslint-disable-next-line no-console
        console.log(`[gtr×${V.move} ${cse.name} ${V.label}] N=${N} ${V.move}=${nTopo}/${nTopoAcc} mtMis=${mtMismatch} accMis=${accMismatch} maxHRΔ=${maxHR.toExponential(2)} maxGtrΔ=${maxGtr.toExponential(2)} maxBLΔ=${maxBL.toExponential(2)}`);
        expect(mtMismatch).toBe(0);
        expect(accMismatch).toBe(0);
        expect(maxHR).toBe(0);     // likelihood attach + realign emission track the SAMPLED Q ⇒ bit-identical
        expect(maxGtr).toBe(0);
        expect(maxBL).toBe(0);
        expect(nTopo).toBeGreaterThan(0);
      });
    }
  }
});

// §X5b (sliceBranch) — the branch-length Gibbs log-slice sampler == real runMCMC.  sliceBranch draws from
// the CHAIN rng directly (like treeScale/branchSlide); it is Gibbs (logHR=0, always accept), so the gate's
// discriminating check is the final BRANCH LENGTHS (the slice-sampled ℓ values) bit-identical to runMCMC.
// g̃(t) = peel.evaluate(eᵗ) + logIndel(hT) + priorLogProb(hT) + t — the peel (make_peeled_log_sub) is the
// single-edge Felsenstein fast path, NOT the full re-score (they differ ~1e-13 per ℓ, which the slice
// sampler's shrink comparisons would see).  Variants: no-prior, Exp(rate) bl-prior (exercises log_bl_prior
// inside g̃), and GTR-sampled (the peel must track the CURRENT folded generator each move).
describe('§X5b (sliceBranch) — branch-length Gibbs log-slice sampler == real runMCMC (final BL bit-identical)', () => {
  const mod = getWasmModuleSync() as unknown as {
    engine_move_chain?: (...a: unknown[]) => string;
  } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const N = 60;
  const x5bCases: Array<{ name: string; hist: () => History; rm: () => DenseRateMatrix }> = [
    { name: 'gapped DNA (4-taxon)', hist: gappedDna, rm: dnaGtr },
    { name: 'gapped protein (6-taxon)', hist: gappedProt, rm: protGtr },
    { name: 'gapped protein (8-taxon)', hist: gappedProt8, rm: protGtr },
  ];
  const variants: Array<{ label: string; seed: number; blPrior: number; gtr: boolean }> = [
    { label: 'no prior', seed: 0x5B1111, blPrior: 0, gtr: false },
    { label: 'Exp(10) bl-prior', seed: 0x5B2222, blPrior: 10, gtr: false },
    { label: 'GTR freq+exch sampled', seed: 0x5B3333, blPrior: 0, gtr: true },
  ];
  const FREQ_K = 4, FREQ_S = 8, EXCH_K = 4, A_PI = 1, A_RHO = 1, B_RHO = 1;
  for (const v of variants) {
    for (const cse of x5bCases) {
      test(`${v.label}: ${cse.name}: ${N}-iter sliceBranch matches runMCMC (moveType + accept + final BL)`, async () => {
        const h0 = cse.hist();
        const rm = cse.rm();
        const params: TKF92Params = { sub: rm, indel: INDEL };
        const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
        let finalH: History = h0;
        const cfg: Record<string, unknown> = {
          seed: v.seed, numIterations: N, params,
          moveWeights: { sliceBranch: 1 },
          maxInternalSeqLenRatio: 2,
          bandWidth: Infinity, thinning: 1, burnIn: 0, logScaleBound: 0.1,
          skipSampledHistoriesStorage: true,
          // eslint-disable-next-line @typescript-eslint/no-explicit-any
          onProposal: (_a: any, _b: any, _iter: number, mt: string, accepted: boolean, _c: any, _d: any, logHR?: number) => {
            rec.push({ moveType: mt, logHR: logHR ?? -Infinity, accepted });
          },
          onSample: (h: History) => { finalH = h; },
        };
        const priorTerms: unknown[] = [];
        if (v.blPrior > 0) priorTerms.push(exponentialBranchLengthPrior(v.blPrior));
        let gtrModelJson = '';
        if (v.gtr) {
          const k = rm.getSize();
          const nexch = (k * (k - 1)) / 2;
          const exch = Array.from({ length: nexch }, (_, i) => 1 + ((i * 5) % 9) * 0.3);
          const raw = Array.from({ length: k }, (_, i) => 1 + ((i * 3) % 7) * 0.4);
          const fs = raw.reduce((a, b) => a + b, 0);
          const freq = raw.map((x) => x / fs);
          priorTerms.push(gtrBlockGibbsPrior(params, { init: { exchangeabilities: exch, frequencies: freq }, normalize: true, freqWeight: 1, exchWeight: 1, aPi: A_PI, aRho: A_RHO, bRho: B_RHO, freqBlockSize: FREQ_K, freqConc: FREQ_S, blockSize: EXCH_K }));
          gtrModelJson = JSON.stringify({ exch, freq, normalize: true, w_freq: 1, freq_k: FREQ_K, freq_s: FREQ_S, a_pi: A_PI, w_exch: 1, exch_k: EXCH_K, a_rho: A_RHO, b_rho: B_RHO });
        }
        if (priorTerms.length > 0) cfg.priorTerms = priorTerms;
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        const result = await runMCMC(h0, cfg as any);
        expect(rec.length).toBe(N);
        const { q, pi } = qFlatAndPi(rm);
        const x5Json = JSON.stringify({ w_slice_branch: 1 });
        const out = JSON.parse(mod.engine_move_chain!(serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, v.seed, N,
          0, 0, 0.1, v.blPrior, 0, 0, 0, 0, 0, 0, 0, 0.5, 0, 2, Infinity, Infinity, 0, 4, 1, 0, 0, 0, true,
          '', gtrModelJson, '', new Uint32Array(0), new Uint32Array(0), '', false, '', '', '', '', '', '', '', '', '', '', '', Infinity, false, 0, false, '', x5Json, '')) as {
          trace: { move_type: number; log_hr: number; accepted: boolean }[];
          final_branch_lengths: [number, number, number][];
          final_gtr: [number[], number[]] | null;
        };
        const mtName = (t: number) => (t === 98 ? 'sliceBranch' : 'termOperator');
        let mtMismatch = 0, accMismatch = 0, nSlice = 0;
        for (let i = 0; i < N; i++) {
          if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
          if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
          if (out.trace[i].move_type === 98) nSlice++;
        }
        // Final branch lengths — sliceBranch's output; the discriminating bit-identity check.
        const rustBL = new Map<string, number>();
        for (const [a, b, val] of out.final_branch_lengths) rustBL.set(`${a},${b}`, val);
        let branchMismatch = 0, maxBL = 0, anyChanged = false;
        for (const bk of finalH.tree) {
          const [a, b] = parseBranch(bk);
          const rv = rustBL.get(`${a},${b}`);
          const tv = finalH.branchLength.get(bk)!;
          if (rv === undefined) branchMismatch++; else maxBL = Math.max(maxBL, Math.abs(rv - tv));
          if (h0.branchLength.get(bk) !== tv) anyChanged = true;
        }
        let maxGtr = 0;
        if (v.gtr) {
          const tsFreq = result.finalExtra.get('gtr.frequencies')!.value as number[];
          const tsExch = result.finalExtra.get('gtr.exchangeabilities')!.value as number[];
          const k = rm.getSize();
          for (let i = 0; i < k; i++) maxGtr = Math.max(maxGtr, Math.abs(out.final_gtr![1][i] - tsFreq[i]));
          for (let i = 0; i < (k * (k - 1)) / 2; i++) maxGtr = Math.max(maxGtr, Math.abs(out.final_gtr![0][i] - tsExch[i]));
        }
        // eslint-disable-next-line no-console
        console.log(`[engine-sliceBranch ${cse.name} ${v.label}] N=${N} slice=${nSlice} mtMis=${mtMismatch} accMis=${accMismatch} branchMismatch=${branchMismatch} maxBLΔ=${maxBL.toExponential(2)} maxGtrΔ=${maxGtr.toExponential(2)} changed=${anyChanged}`);
        expect(mtMismatch).toBe(0);
        expect(accMismatch).toBe(0);
        expect(branchMismatch).toBe(0);
        expect(maxBL).toBe(0);            // ★ slice-sampled branch lengths bit-identical
        if (v.gtr) expect(maxGtr).toBe(0);
        expect(nSlice).toBeGreaterThan(0);
        expect(anyChanged).toBe(true);    // non-vacuity: sliceBranch actually moved a branch length
      });
    }
  }
});

// P2 (MIXED) — the WHOLE ported move set interleaved in ONE chain == real runMCMC.  Every move above is
// validated in ISOLATION (moveWeights {oneMove:1}); this exercises the selectMove CUMULATIVE-ORDER + the
// rng-budget interleaving across move types — a single move-selection draw per iter must pick the SAME
// move in Rust step() as in the runner, and each move's draws must leave the next iter's selection in
// sync.  Mix: alignSubtree/alignBranch/alignNode (align) + pruneGraft/nniAlign/nni/reattachMtm (topology,
// likelihood attach for PG/reattachMtm, nn for NNI) + treeScale/branchSlide (continuous) + the 3 indel
// slides (term-ops).  A single desync would cascade into moveType/accept/MSA mismatches.
describe('P2 (MIXED) — full ported move set interleaved == real runMCMC (selectMove interleaving)', () => {
  const mod = getWasmModuleSync() as unknown as {
    engine_move_chain?: (j: string, q: Float64Array, pi: Float64Array, l: number, m: number, r: number, seed: number, n: number, wts: number, wbs: number, bound: number, blPrior: number, indelH: number, wKappa: number, wRate: number, wR: number, wAlignBranch: number, wAlignNode: number, wAlignSubtree: number, subtreeExpansionProb: number, wPruneGraft: number, maxRatio: number, maxSeqLen: number, maxBranchLen: number, wReattach: number, reattachK: number, pendantSigma: number, attachBeta: number, wNni: number, wNnia: number, realignOnlyWhenNecessary: boolean, subModelJson: string, gtrModelJson: string, gy94ModelJson: string, obsOff: Uint32Array, obsFlat: Uint32Array, mode2Json: string, indelOff: boolean, mixfragJson: string, raserJson: string, mutselJson: string, siteOmegaJson: string, branchOmegaJson: string, branchSiteOmegaJson: string, mutselSitesJson: string, catJson: string, partitionJson: string, cmixtureJson: string, mixdomJson: string, bandWidth: number, minimalRealignEnvelope: boolean, minimalEnvFlankErode: number, localEnvelope: boolean, adaptJson: string, x5Json: string, traitJson: string) => string;
  } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const SEED = 20260925, N = 120, H = 1, BETA = 0.1;
  const mtName = (t: number): string =>
    t === 0 ? 'treeScale' : t === 1 ? 'branchSlide' : (t === 2 || t === 3 || t === 4) ? 'termOperator'
      : t === 5 ? 'alignBranch' : t === 6 ? 'alignNode' : t === 7 ? 'alignSubtree'
        : t === 8 ? 'pruneGraft' : t === 9 ? 'reattachMtm' : t === 10 ? 'nni' : t === 11 ? 'nniAlign' : `?${t}`;
  const mixCases: Array<{ name: string; hist: () => History; rm: () => DenseRateMatrix }> = [
    { name: 'gapped DNA (4-taxon)', hist: gappedDna, rm: dnaGtr },
    { name: 'gapped protein (6-taxon)', hist: gappedProt, rm: protGtr },
    { name: 'gapped protein (8-taxon)', hist: gappedProt8, rm: protGtr },
  ];
  for (const cse of mixCases) {
    test(`${cse.name}: ${N}-iter mixed chain matches runMCMC (moveType + accept + final MSA/BL/rates)`, async () => {
      const h0 = cse.hist();
      const rm = cse.rm();
      const params: TKF92Params = { sub: rm, indel: INDEL };
      const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
      let finalH: History = h0;
      const result = await runMCMC(h0, {
        seed: SEED, numIterations: N, params,
        moveWeights: { alignSubtree: 1, alignBranch: 1, alignNode: 1, pruneGraft: 1, nniAlign: 1, nni: 1, treeScale: 1, branchSlide: 1, reattachMtm: 1 },
        reattachAttach: 'likelihood', reattachAttachBeta: BETA,   // PG + reattachMtm; nni/nniAlign use 'nn'
        realignOnlyWhenNecessary: true, minimalRealignEnvelope: false,   // NNIA CLI default
        subtreeExpansionProb: 0.5,
        priorTerms: [indelRatesPrior({ init: { lambda: INDEL.lambda, mu: INDEL.mu, r: INDEL.r }, lambdaPriorRate: H })],
        maxInternalSeqLenRatio: 2,
        bandWidth: Infinity, thinning: 1, burnIn: 0, logScaleBound: 0.1,
        skipSampledHistoriesStorage: true,
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        onProposal: (_a: any, _b: any, _iter: number, moveType: string, accepted: boolean, _c: any, _d: any, logHR?: number) => {
          rec.push({ moveType, logHR: logHR ?? -Infinity, accepted });
        },
        onSample: (h: History) => { finalH = h; },
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
      } as any);
      expect(rec.length).toBe(N);
      const { q, pi } = qFlatAndPi(rm);
      const out = JSON.parse(mod.engine_move_chain!(serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N, 1, 1, 0.1, 0, H, 1, 1, 1, 1, 1, 1, 0.5, 1, 2, Infinity, Infinity, 1, 4, 1, BETA, 1, 1, true, '', '', '', new Uint32Array(0), new Uint32Array(0), '', false, '', '', '', '', '', '', '', '', '', '', '', Infinity, false, 0, false, '', '', '')) as {
        trace: { move_type: number; log_hr: number; accepted: boolean }[];
        final_branch_lengths: [number, number, number][];
        final_indel_rates: [number, number, number];
        final_pairwise: [number, number, number[][]][];
      };
      expect(out.trace.length).toBe(N);
      let mtMismatch = 0, accMismatch = 0, maxHRΔ = 0, nAcc = 0;
      const seen = new Set<string>();
      let firstDiv = -1, firstDivInfo = '';
      for (let i = 0; i < N; i++) {
        const rustMt = mtName(out.trace[i].move_type);
        seen.add(rustMt);
        if (rustMt !== rec[i].moveType) mtMismatch++;
        if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
        if (Number.isFinite(out.trace[i].log_hr) && Number.isFinite(rec[i].logHR)) maxHRΔ = Math.max(maxHRΔ, Math.abs(out.trace[i].log_hr - rec[i].logHR));
        else if (Number.isFinite(out.trace[i].log_hr) !== Number.isFinite(rec[i].logHR)) accMismatch++;
        if (out.trace[i].accepted) nAcc++;
        if (firstDiv < 0 && Number.isFinite(out.trace[i].log_hr) && Number.isFinite(rec[i].logHR) && Math.abs(out.trace[i].log_hr - rec[i].logHR) > 1e-11) {
          firstDiv = i;
          firstDivInfo = `iter=${i} move=${rustMt}(ts:${rec[i].moveType}) rustHR=${out.trace[i].log_hr.toExponential(9)} tsHR=${rec[i].logHR.toExponential(9)} Δ=${Math.abs(out.trace[i].log_hr - rec[i].logHR).toExponential(3)} rustAcc=${out.trace[i].accepted} tsAcc=${rec[i].accepted}`;
        }
      }
      // eslint-disable-next-line no-console
      if (firstDiv >= 0) console.log(`[engine-mixed ${cse.name}] FIRST DIVERGENCE: ${firstDivInfo}`);
      const rustBL = new Map<string, number>();
      for (const [a, b, val] of out.final_branch_lengths) rustBL.set(`${a},${b}`, val);
      let branchMismatch = 0, maxBL = 0;
      for (const bk of finalH.tree) { const [a, b] = parseBranch(bk); const rv = rustBL.get(`${a},${b}`); if (rv === undefined) branchMismatch++; else maxBL = Math.max(maxBL, Math.abs(rv - finalH.branchLength.get(bk)!)); }
      const rustPW = new Map<string, string>();
      for (const [a, b, pairs] of out.final_pairwise) rustPW.set(`${a},${b}`, JSON.stringify(pairs));
      let pwMismatch = 0;
      for (const bk of finalH.tree) { const [lo, hi] = parseBranch(bk); const al = finalH.pairwise.get(lo, hi); const tsPairs = JSON.stringify(al ? al.getPairs().map(([x, y]) => [x, y]) : []); if (rustPW.get(`${lo},${hi}`) !== tsPairs) pwMismatch++; }
      const tsRates = result.finalExtra.get('indel.rates')!.value as number[];
      const maxRate = Math.max(Math.abs(out.final_indel_rates[0] - tsRates[0]), Math.abs(out.final_indel_rates[1] - tsRates[1]), Math.abs(out.final_indel_rates[2] - tsRates[2]));
      // eslint-disable-next-line no-console
      console.log(`[engine-mixed ${cse.name}] N=${N} accepted=${nAcc} distinctMoves=${seen.size} [${[...seen].sort().join(',')}] mtMismatch=${mtMismatch} accMismatch=${accMismatch} maxHRΔ=${maxHRΔ.toExponential(2)} branchMismatch=${branchMismatch} maxBLΔ=${maxBL.toExponential(2)} maxRateΔ=${maxRate.toExponential(2)} pwMismatch=${pwMismatch}`);
      expect(mtMismatch).toBe(0);        // ★ selectMove interleaving bit-identical: SAME move each iter
      expect(accMismatch).toBe(0);
      expect(maxHRΔ).toBeLessThan(1e-6);
      expect(branchMismatch).toBe(0);
      expect(maxBL).toBeLessThan(1e-9);
      expect(maxRate).toBeLessThan(1e-9); // indel [λ,μ,r] bit-identical (term-ops interleaved)
      expect(pwMismatch).toBe(0);        // final MSA bit-identical
      expect(seen.size).toBeGreaterThanOrEqual(5);   // non-vacuity: many move types actually fired
      expect(nAcc).toBeGreaterThan(0);
    });
  }
});

// P2 (SAMPLED mixture × topology) — the ultimate task-#25 stress test: a chain that SAMPLES the +I+Γ
// mixture (pInvSlide + alphaSlide active) WHILE a topology move (reattachMtm, likelihood attach) uses
// the EVOLVING `params.sub` each iteration.  This is the combination the fixed-mixture mix-align gate and
// the align-free param-sampling gate (1b/2b) each cover only half of: here the reattach WEIGHT logLHPrime
// (subIsSingleClass fix) AND the D3 attach SELECTION scorer (degenerate-history exact fallback) must both
// track a params.sub that CHANGES on every accepted pInvSlide/alphaSlide — the realistic +I+Γ regime.
describe('P2 (sampled +I+Γ × reattachMtm) — sample the mixture WHILE topology uses it == runMCMC', () => {
  const mod = getWasmModuleSync() as unknown as { engine_move_chain?: (...a: unknown[]) => string } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const SEED = 51423, N = 100, P_INV = 0.2, ALPHA = 0.5, K = 4, P_SIGMA = 0.5, A_SIGMA = 0.3, BETA = 0.1;
  const subModelJson = JSON.stringify({
    p_inv: P_INV, gamma_alpha: ALPHA, gamma_k: K,
    has_invariable: true, w_pinv: 1, p_inv_sigma: P_SIGMA, beta_a: 1, beta_b: 1,
    has_gamma: true, w_alpha: 1, alpha_sigma: A_SIGMA, alpha_prior_rate: 1,
  });
  for (const cse of CASES) {
    test(`${cse.name}: ${N}-iter treeScale+branchSlide+reattachMtm(likelihood)+pInvSlide+alphaSlide matches runMCMC`, async () => {
      const h0 = cse.hist();
      const rm = cse.rm();
      const params: TKF92Params = { sub: rm, indel: INDEL };
      const resumeExtra = new Map<string, StateSlot>([
        ['rates.invariantFraction', { kind: 'RealArray', value: [P_INV] }],
        ['rates.gammaAlpha', { kind: 'RealArray', value: [ALPHA] }],
        ['rates.gammaK', { kind: 'RealArray', value: [K] }],
      ]);
      const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
      const result = await runMCMC(h0, {
        seed: SEED, numIterations: N, params,
        moveWeights: { treeScale: 1, branchSlide: 1, reattachMtm: 1 },
        reattachAttach: 'likelihood', reattachAttachBeta: BETA,
        // CLI registration order: gamma(595) BEFORE invariable(600) ⇒ [alphaSlide, pInvSlide] (#87; was
        // [invariable, gamma] = engine pool order, which masked the selectMove-pool reversal).
        priorTerms: [gammaIidRateMixture({ K, alphaSlideSigma: A_SIGMA }), invariableSitesPrior({ pInvSlideSigma: P_SIGMA })],
        resumeExtra, bandWidth: Infinity, maxInternalSeqLenRatio: 2,
        thinning: 1, burnIn: 0, logScaleBound: 0.1, skipSampledHistoriesStorage: true,
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        onProposal: (_a: any, _b: any, _iter: number, moveType: string, accepted: boolean, _c: any, _d: any, logHR?: number) => {
          rec.push({ moveType, logHR: logHR ?? -Infinity, accepted });
        },
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
      } as any);
      expect(rec.length).toBe(N);
      const { q, pi } = qFlatAndPi(rm);
      // wts,wbs,bound,blPrior,indelH,wKappa,wRate,wR, wAB,wAN,wAS,exp, wPG,maxRatio,maxSeqLen,maxBL,
      // wReattach,reattachK,pendantSigma,attachBeta, wNni,wNnia,realignOnly, subModelJson, gtr
      const out = JSON.parse(mod.engine_move_chain!(serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N,
        1, 1, 0.1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, Infinity, Infinity, 1, 4, 1, BETA, 0, 0, true, subModelJson, '', '', new Uint32Array(0), new Uint32Array(0), '', false, '', '', '', '', '', '', '', '', '', '', '', Infinity, false, 0, false, '', '', '')) as {
        trace: { move_type: number; log_hr: number; accepted: boolean }[];
        final_branch_lengths: [number, number, number][];
        final_sub_mix: [number, number];
        final_pairwise: [number, number, number[][]][];
      };
      expect(out.trace.length).toBe(N);
      const mtName = (t: number) => (t === 0 ? 'treeScale' : t === 1 ? 'branchSlide' : t === 9 ? 'reattachMtm' : 'termOperator');
      let maxHR = 0, mtMismatch = 0, accMismatch = 0, nReattach = 0, nPInv = 0, nAlpha = 0, nAcc = 0;
      for (let i = 0; i < N; i++) {
        if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
        if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
        if (Number.isFinite(out.trace[i].log_hr) && Number.isFinite(rec[i].logHR)) maxHR = Math.max(maxHR, Math.abs(out.trace[i].log_hr - rec[i].logHR));
        else if (Number.isFinite(out.trace[i].log_hr) !== Number.isFinite(rec[i].logHR)) accMismatch++;
        if (out.trace[i].move_type === 9) nReattach++;
        else if (out.trace[i].move_type === 12) nPInv++;
        else if (out.trace[i].move_type === 13) nAlpha++;
        if (out.trace[i].accepted) nAcc++;
      }
      const tsPInv = (result.finalExtra.get('rates.invariantFraction')!.value as number[])[0];
      const tsAlpha = (result.finalExtra.get('rates.gammaAlpha')!.value as number[])[0];
      const maxMix = Math.max(Math.abs(out.final_sub_mix[0] - tsPInv), Math.abs(out.final_sub_mix[1] - tsAlpha));
      const rustBL = new Map<string, number>();
      for (const [a, b, val] of out.final_branch_lengths) rustBL.set(`${a},${b}`, val);
      let maxBL = 0;
      for (const bk of result.finalHistory.tree) { const [a, b] = parseBranch(bk); const rv = rustBL.get(`${a},${b}`); maxBL = Math.max(maxBL, Math.abs((rv ?? NaN) - result.finalHistory.branchLength.get(bk)!)); }
      let pwMismatch = 0;
      for (const [lo, hi, pairs] of out.final_pairwise) {
        const al = result.finalHistory.pairwise.get(lo, hi);
        const tsPairs = al ? al.getPairs() : [];
        if (tsPairs.length !== pairs.length || pairs.some((p, i) => p[0] !== tsPairs[i][0] || p[1] !== tsPairs[i][1])) pwMismatch++;
      }
      // eslint-disable-next-line no-console
      console.log(`[engine-sampled-mix-topo ${cse.name}] N=${N} reattach=${nReattach} pInv=${nPInv} alpha=${nAlpha} accepted=${nAcc} mtMismatch=${mtMismatch} accMismatch=${accMismatch} maxHRΔ=${maxHR.toExponential(2)} maxMixΔ=${maxMix.toExponential(2)} maxBLΔ=${maxBL.toExponential(2)} pwMismatch=${pwMismatch} TS[p_inv,α]=[${tsPInv.toFixed(4)},${tsAlpha.toFixed(4)}]`);
      expect(mtMismatch).toBe(0);
      expect(accMismatch).toBe(0);
      expect(maxHR).toBeLessThan(1e-9);
      expect(maxMix).toBeLessThan(1e-9);   // final sampled (p_inv, α) bit-identical
      expect(maxBL).toBeLessThan(1e-9);    // final branch lengths bit-identical
      expect(pwMismatch).toBe(0);          // final MSA bit-identical
      expect(nReattach).toBeGreaterThan(0);
      expect(nPInv).toBeGreaterThan(0);
      expect(nAlpha).toBeGreaterThan(0);
      // non-vacuity: the sampler moved the mixture off its fixed start (so reattachMtm saw a CHANGING params.sub).
      expect(Math.abs(tsPInv - P_INV) + Math.abs(tsAlpha - ALPHA)).toBeGreaterThan(1e-6);
    });
  }
});

// P2 (+I likelihood, increment 1a) — the invariable-sites rate-mixture logSub in Rust ==
// TS computeLogSub over the +I blocky matrix, at a range of FIXED p_inv.  This is the first step of
// the +Γ/+I rate-mixture likelihood extension: engine_log_sub_invariable builds the 2-class augmented
// (2·A) Felsenstein [Invariant(p_inv), Scaled(1/(1−p_inv), 1−p_inv)] and peels it via the (already
// block-aware) column_log_prob_probspace.  The TS reference is the production fold
// (tkf92ParamsFromState with rates.invariantFraction) → BlockyRateMatrix → computeLogSub.  Byte-identity
// hinges on the scale-then-exp discipline (build ReversibleExp on Q·invScale, not base-Q at length
// invScale·t).  p_inv=0 is the single-class anchor (== engine_log_sub).
describe('P2 (+I) — engine_log_sub_invariable == TS computeLogSub with +I (fixed p_inv)', () => {
  const mod = getWasmModuleSync() as unknown as {
    engine_log_sub_invariable?: (j: string, q: Float64Array, pi: Float64Array, pInv: number, obsOff: Uint32Array, obsFlat: Uint32Array) => number;
  } | null;
  if (!mod || typeof mod.engine_log_sub_invariable !== 'function') {
    test.skip('WASM engine_log_sub_invariable unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  for (const cse of CASES) {
    test(`${cse.name}: +I logSub matches TS over p_inv ∈ {0,0.05,0.2,0.5,0.8}`, () => {
      const h0 = cse.hist();
      const rm = cse.rm();
      const { q, pi } = qFlatAndPi(rm);
      const hjson = serializeHistory(h0);
      let maxErr = 0;
      for (const pInv of [0, 0.05, 0.2, 0.5, 0.8]) {
        const extra = new Map<string, { kind: string; value: unknown }>();
        if (pInv > 0) extra.set('rates.invariantFraction', { kind: 'RealArray', value: [pInv] });
        const mix = tkf92ParamsFromState(extra, { sub: rm, indel: INDEL } as TKF92Params);
        const ts = computeLogSub(h0, mix.sub);
        const rs = mod.engine_log_sub_invariable!(hjson, q, pi, pInv, new Uint32Array(0), new Uint32Array(0));
        if (Number.isFinite(ts) && Number.isFinite(rs)) maxErr = Math.max(maxErr, Math.abs(ts - rs));
        else expect(Number.isFinite(ts)).toBe(Number.isFinite(rs));
      }
      // eslint-disable-next-line no-console
      console.log(`[engine-invariable ${cse.name}] maxErr=${maxErr.toExponential(2)}`);
      expect(maxErr).toBeLessThan(1e-9);
    });
  }
});

// P2 (+Γ / +I+G likelihood, increment 2a) — the discretised-Γ rate-mixture logSub in Rust ==
// TS computeLogSub over the +Γ (and +I+G) BlockyRateMatrix, at a range of FIXED (α, K, p_inv).  Reuses
// build_felsenstein_params_mixture (K Scaled(r_k·invScale) blocks, invariant-first if p_inv>0) with the
// Rust-ported yangGammaRates + Lanczos logGamma + NR incomplete-Γ.  Byte-identity hinges on those
// special functions matching TS under wasm libm + the scale-then-exp discipline.
describe('P2 (+Γ) — engine_log_sub_gamma == TS computeLogSub with +Γ / +I+G (fixed α,K,p_inv)', () => {
  const mod = getWasmModuleSync() as unknown as {
    engine_log_sub_gamma?: (j: string, q: Float64Array, pi: Float64Array, alpha: number, k: number, pInv: number, obsOff: Uint32Array, obsFlat: Uint32Array) => number;
  } | null;
  if (!mod || typeof mod.engine_log_sub_gamma !== 'function') {
    test.skip('WASM engine_log_sub_gamma unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  // (α, K, p_inv): +Γ alone (p_inv=0) at K∈{2,4}, α spanning the phylo range; then +I+G (p_inv>0).
  const combos: Array<[number, number, number]> = [
    [0.1, 2, 0], [0.5, 2, 0], [1.0, 4, 0], [2.5, 4, 0], [0.5, 4, 0],
    [0.5, 4, 0.2], [1.0, 4, 0.5], [2.5, 2, 0.3],
  ];
  for (const cse of CASES) {
    test(`${cse.name}: +Γ/+I+G logSub matches TS over (α,K,p_inv) combos`, () => {
      const h0 = cse.hist();
      const rm = cse.rm();
      const { q, pi } = qFlatAndPi(rm);
      const hjson = serializeHistory(h0);
      let maxErr = 0;
      for (const [alpha, K, pInv] of combos) {
        const extra = new Map<string, { kind: string; value: unknown }>();
        extra.set('rates.gammaK', { kind: 'RealArray', value: [K] });
        extra.set('rates.gammaAlpha', { kind: 'RealArray', value: [alpha] });
        if (pInv > 0) extra.set('rates.invariantFraction', { kind: 'RealArray', value: [pInv] });
        const mix = tkf92ParamsFromState(extra, { sub: rm, indel: INDEL } as TKF92Params);
        const ts = computeLogSub(h0, mix.sub);
        const rs = mod.engine_log_sub_gamma!(hjson, q, pi, alpha, K, pInv, new Uint32Array(0), new Uint32Array(0));
        if (Number.isFinite(ts) && Number.isFinite(rs)) maxErr = Math.max(maxErr, Math.abs(ts - rs));
        else expect(Number.isFinite(ts)).toBe(Number.isFinite(rs));
      }
      // eslint-disable-next-line no-console
      console.log(`[engine-gamma ${cse.name}] maxErr=${maxErr.toExponential(2)}`);
      expect(maxErr).toBeLessThan(1e-9);
    });
  }
});

// ============================================================================
// §18.1 — GY94 codon substitution factor (--sample-gy-omega): ω/κ slides + the
// resident codon Q flowing through EVERY move (incl. the fast paths: reattachMtm's
// carried-CLV + edge-peel + realign-forward, alignBranch's SMIDE profile) — all
// bit-identical to runMCMC.  Port of `ts/substmodels/goldman-yang.ts`.
//
// Three gates, per the "test regularly + port the fast path too" discipline:
//   (1) build_gy94_rate_matrix bit-identical to TS buildGY94RateMatrix (isolated).
//   (2) BASIC chain: treeScale + branchSlide + omegaSlide + kappaSlide, N=120 (>99,
//       so the burn-in-only ScalarLogSlideOperator.adapt is exercised — for GY94 it
//       NEVER fires ⇒ σ stays 0.3; the parity would break if the engine wrongly adapted).
//   (3) FAST-PATH chain: reattachMtm (likelihood attach, the CLI/production default) +
//       alignBranch co-sampling ω — the codon 61-state Q drives the carried-CLV scorer,
//       the edge-peel, the realign-forward, AND the align SMIDE profile.
// ============================================================================

// Uniform F61 (goldmanYangKaKsPrior default codonFreqs) — 1/61 each, so the engine's
// build_gy94 freqs match the TS term's exactly (bit-for-bit through the sum/normalise).
const GY94_FREQS = Array(N_SENSE_CODONS).fill(1 / N_SENSE_CODONS);
const GY94_INIT_OMEGA = 0.4, GY94_INIT_KAPPA = 2;
const GY94_OMEGA_PRIOR = { shape: 1, rate: 1 };   // Gamma(1,1) = Exp(1), the term default
const GY94_KAPPA_PRIOR = { shape: 2, rate: 1 };   // Gamma(2,1), the term default
const GY94_SIGMA = 0.3;

/** A GY94 codon history: `newick` + leaf codon rows; internal nodes carry the '***'
 *  present-but-unobserved placeholder (5 codons) so pruning propagates up the tree. */
function codonHist(newick: string, leaves: Record<string, string>): History {
  const rows = new Map<string, string>();
  for (const [k, v] of Object.entries(leaves)) rows.set(k, v);
  // internal node names = the Newick labels not in `leaves` (P/Q/R/S/T/U/V) — fill with '***'×5.
  for (const nm of newick.match(/\)([A-Z]+):/g)?.map((s) => s.slice(1, -1)) ?? []) {
    if (!rows.has(nm)) rows.set(nm, '***************');
  }
  const rootNm = newick.match(/\)([A-Z]+);/)?.[1];
  if (rootNm && !rows.has(rootNm)) rows.set(rootNm, '***************');
  return parseTreeAndMSA(newick, rows, codonAlphabet(), '-', undefined, (r) => tokenizeCodonRow(r)).history;
}
// 4/6/8-taxon codon fixtures (ungapped — the known gapped-codon realign-kernel bug is a
// separate TS issue; ungapped keeps the fast-path realign well-defined).  Each row = 5
// codons carrying synonymous + non-synonymous variation so ω/κ are identified.
function codon4(): History {
  return codonHist('(((A:0.35,B:0.4)P:0.25,C:0.5)Q:0.2,D:0.6)R;', {
    A: 'TTTGGGAAACCCGAT', B: 'TTCGGAAAGCCCGAC', C: 'TTAGGGAATCCGGAT', D: 'CTTGGGAAACCAGAA',
  });
}
function codon6(): History {
  return codonHist('(((A:0.35,B:0.4)P:0.25,C:0.5)Q:0.2,((D:0.45,E:0.5)S:0.2,F:0.55)T:0.3)R;', {
    A: 'TTTGGGAAACCCGAT', B: 'TTCGGAAAGCCCGAC', C: 'TTAGGGAATCCGGAT',
    D: 'CTTGGGAAACCAGAA', E: 'TTGGGCAAGCCCGAT', F: 'TTAGGGAAACCTGAC',
  });
}
function codon8(): History {
  return codonHist('((((A:0.3,B:0.35)P:0.2,C:0.4)Q:0.15,D:0.45)U:0.2,((E:0.3,F:0.35)S:0.2,(G:0.4,H:0.45)V:0.2)T:0.25)R;', {
    A: 'TTTGGGAAACCCGAT', B: 'TTCGGAAAGCCCGAC', C: 'TTAGGGAATCCGGAT', D: 'CTTGGGAAACCAGAA',
    E: 'TTGGGCAAGCCCGAT', F: 'TTAGGGAAACCTGAC', G: 'TTTGGAAAACCCGAG', H: 'CTCGGGAAGCCCGAT',
  });
}
const GY94_CASES: Array<{ name: string; hist: () => History }> = [
  { name: 'codon-4', hist: codon4 },
  { name: 'codon-6', hist: codon6 },
  { name: 'codon-8', hist: codon8 },
];

/** The GY94 model JSON for the wasm boundary (mirrors goldmanYangKaKsPrior's defaults). */
function gy94ModelJsonFor(sampleKappa: boolean, wOmega = 1, wKappa = 1): string {
  return JSON.stringify({
    omega: GY94_INIT_OMEGA, kappa: GY94_INIT_KAPPA, codon_freqs: GY94_FREQS, normalize: true,
    w_omega: wOmega, w_kappa: wKappa, sample_kappa: sampleKappa, sigma: GY94_SIGMA,
    omega_shape: GY94_OMEGA_PRIOR.shape, omega_rate: GY94_OMEGA_PRIOR.rate,
    kappa_shape: GY94_KAPPA_PRIOR.shape, kappa_rate: GY94_KAPPA_PRIOR.rate,
  });
}
/** The goldman-yang priorTerm matching gy94ModelJsonFor. */
function gy94Term(sampleKappa: boolean) {
  return goldmanYangKaKsPrior({
    codonFreqs: GY94_FREQS, initialOmega: GY94_INIT_OMEGA, initialKappa: GY94_INIT_KAPPA,
    sampleKappa, omegaWeight: 1, kappaWeight: 1, initialSigma: GY94_SIGMA,
    omegaPrior: GY94_OMEGA_PRIOR, kappaPrior: GY94_KAPPA_PRIOR, normalize: true,
  });
}

// (1) build_gy94_rate_matrix bit-identity — isolates the codon Q build from the chain.
describe('§18.1 (GY94 matrix) — engine build_gy94_rate_matrix == TS buildGY94RateMatrix', () => {
  const mod = getWasmModuleSync() as unknown as {
    engine_build_gy94_q?: (omega: number, kappa: number, freqs: Float64Array, normalize: boolean) => string;
  } | null;
  if (!mod || typeof mod.engine_build_gy94_q !== 'function') {
    test.skip('WASM engine_build_gy94_q unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  for (const [omega, kappa] of [[0.4, 2], [1.0, 1.0], [1.7, 3.5], [0.05, 5.2]] as [number, number][]) {
    test(`ω=${omega} κ=${kappa}: 61×61 Q + π bit-identical`, () => {
      const Q = buildGY94RateMatrix(omega, kappa, GY94_FREQS, true);
      const arr = Q.getMatrix().toArray() as number[][];
      const tsPi = Q.getEqmProbs();
      const [q, pi] = JSON.parse(mod.engine_build_gy94_q!(omega, kappa, Float64Array.from(GY94_FREQS), true)) as [number[], number[]];
      const A = N_SENSE_CODONS;
      let maxQ = 0, maxPi = 0;
      for (let i = 0; i < A; i++) {
        maxPi = Math.max(maxPi, Math.abs(pi[i] - tsPi[i]));
        for (let j = 0; j < A; j++) maxQ = Math.max(maxQ, Math.abs(q[i * A + j] - arr[i][j]));
      }
      // eslint-disable-next-line no-console
      console.log(`[gy94-matrix ω=${omega} κ=${kappa}] maxQΔ=${maxQ.toExponential(2)} maxPiΔ=${maxPi.toExponential(2)}`);
      expect(maxQ).toBe(0);   // byte-identical (same formula, same summation order, no transcendentals)
      expect(maxPi).toBe(0);
    });
  }
});

// (2) BASIC chain: treeScale + branchSlide + omegaSlide + kappaSlide vs runMCMC, N=120 (>99).
describe('§18.1 (GY94 basic) — engine ω/κ slides == real runMCMC (treeScale+branchSlide+omega+kappa)', () => {
  const mod = getWasmModuleSync() as unknown as {
    engine_move_chain?: (j: string, q: Float64Array, pi: Float64Array, l: number, m: number, r: number, seed: number, n: number, wts: number, wbs: number, bound: number, blPrior: number, indelH: number, wKappa: number, wRate: number, wR: number, wAlignBranch: number, wAlignNode: number, wAlignSubtree: number, subtreeExpansionProb: number, wPruneGraft: number, maxRatio: number, maxSeqLen: number, maxBranchLen: number, wReattach: number, reattachK: number, pendantSigma: number, attachBeta: number, wNni: number, wNnia: number, realignOnlyWhenNecessary: boolean, subModelJson: string, gtrModelJson: string, gy94ModelJson: string, obsOff: Uint32Array, obsFlat: Uint32Array, mode2Json: string, indelOff: boolean, mixfragJson: string, raserJson: string, mutselJson: string, siteOmegaJson: string, branchOmegaJson: string, branchSiteOmegaJson: string, mutselSitesJson: string, catJson: string, partitionJson: string, cmixtureJson: string, mixdomJson: string, bandWidth: number, minimalRealignEnvelope: boolean, minimalEnvFlankErode: number, localEnvelope: boolean, adaptJson: string, x5Json: string, traitJson: string) => string;
  } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const SEED = 1894, N = 120; // >99 ⇒ the burn-in-only ScalarLogSlideOperator.adapt is reached (but NEVER fires ⇒ σ=0.3)
  for (const cse of GY94_CASES) {
    test(`${cse.name}: ${N}-iter treeScale+branchSlide+omegaSlide+kappaSlide matches runMCMC`, async () => {
      const h0 = cse.hist();
      // base.sub = the initial codon Q (from the initial ω/κ) — the override rebuilds it from the sampled ω/κ.
      const Q0 = buildGY94RateMatrix(GY94_INIT_OMEGA, GY94_INIT_KAPPA, GY94_FREQS, true);
      const base: TKF92Params = { sub: Q0, indel: INDEL };
      const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
      const result = await runMCMC(h0, {
        seed: SEED, numIterations: N, params: base,
        moveWeights: { treeScale: 1, branchSlide: 1 },
        priorTerms: [gy94Term(true)],
        thinning: 1, burnIn: 0, logScaleBound: 0.1, skipSampledHistoriesStorage: true,
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        onProposal: (_a: any, _b: any, _iter: number, moveType: string, accepted: boolean, _c: any, _d: any, logHR?: number) => {
          rec.push({ moveType, logHR: logHR ?? -Infinity, accepted });
        },
      } as any);
      expect(rec.length).toBe(N);
      const { q, pi } = qFlatAndPi(Q0); // ignored by the engine under gy94 (q derived from ω/κ)
      const out = JSON.parse(mod.engine_move_chain!(serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N, 1, 1, 0.1, 0, 0, 0, 0, 0, 0, 0, 0, 0.5, 0, 2, Infinity, Infinity, 0, 4, 1, 0, 0, 0, true, '', '', gy94ModelJsonFor(true), new Uint32Array(0), new Uint32Array(0), '', false, '', '', '', '', '', '', '', '', '', '', '', Infinity, false, 0, false, '', '', '')) as {
        trace: { move_type: number; log_hr: number; accepted: boolean }[];
        final_branch_lengths: [number, number, number][];
        final_gy94: [number, number] | null;
      };
      expect(out.trace.length).toBe(N);
      const mtName = (t: number) => (t === 0 ? 'treeScale' : t === 1 ? 'branchSlide' : 'termOperator');
      let maxHR = 0, mtMismatch = 0, accMismatch = 0, nTS = 0, nBS = 0, nOmega = 0, nKappa = 0, nAcc = 0;
      let worst = { i: -1, mt: -1, acc: false, eng: 0, ts: 0, d: 0 };
      let nDiv = 0, firstDiv = -1;
      for (let i = 0; i < N; i++) {
        if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
        if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
        const d = Math.abs(out.trace[i].log_hr - rec[i].logHR);
        if (d > 1e-9) { nDiv++; if (firstDiv < 0) firstDiv = i; }
        if (d > worst.d) worst = { i, mt: out.trace[i].move_type, acc: out.trace[i].accepted, eng: out.trace[i].log_hr, ts: rec[i].logHR, d };
        maxHR = Math.max(maxHR, d);
        if (out.trace[i].move_type === 0) nTS++;
        else if (out.trace[i].move_type === 1) nBS++;
        else if (out.trace[i].move_type === 16) nOmega++;
        else if (out.trace[i].move_type === 17) nKappa++;
        if (out.trace[i].accepted) nAcc++;
      }
      // eslint-disable-next-line no-console
      console.log(`[gy94-basic worst ${cse.name}] nDiv=${nDiv} firstDiv=${firstDiv} worst: i=${worst.i} mt=${worst.mt} acc=${worst.acc} eng=${worst.eng} ts=${worst.ts} Δ=${worst.d.toExponential(3)}`);
      // print the first few divergent moves' types/accept
      const divList = [];
      for (let i = 0; i < N && divList.length < 8; i++) { const d = Math.abs(out.trace[i].log_hr - rec[i].logHR); if (d > 1e-9) divList.push(`i${i}/mt${out.trace[i].move_type}/${out.trace[i].accepted ? 'A' : 'R'}/Δ${d.toExponential(1)}`); }
      // eslint-disable-next-line no-console
      console.log(`[gy94-basic divs ${cse.name}] ${divList.join(' ')}`);
      const tsOmega = (result.finalExtra.get('codon.omega')!.value as number[])[0];
      const tsKappa = (result.finalExtra.get('codon.kappa')!.value as number[])[0];
      const maxParam = Math.max(Math.abs(out.final_gy94![0] - tsOmega), Math.abs(out.final_gy94![1] - tsKappa));
      const tsFinalBL = [...result.finalHistory.tree]
        .map((bk) => { const [a, b] = parseBranch(bk); return [a, b, result.finalHistory.branchLength.get(bk)!] as [number, number, number]; })
        .sort((x, y) => (x[0] - y[0]) || (x[1] - y[1]));
      let maxBL = 0;
      for (let i = 0; i < tsFinalBL.length; i++) maxBL = Math.max(maxBL, Math.abs(out.final_branch_lengths[i][2] - tsFinalBL[i][2]));
      const moved = Math.abs(out.final_gy94![0] - GY94_INIT_OMEGA) + Math.abs(out.final_gy94![1] - GY94_INIT_KAPPA);
      // eslint-disable-next-line no-console
      console.log(`[gy94-basic ${cse.name}] N=${N} treeScale=${nTS} branchSlide=${nBS} omega=${nOmega} kappa=${nKappa} accepted=${nAcc} ` +
        `mtMismatch=${mtMismatch} accMismatch=${accMismatch} maxHRΔ=${maxHR.toExponential(2)} maxParamΔ=${maxParam.toExponential(2)} maxBLΔ=${maxBL.toExponential(2)} (ω,κ)=(${out.final_gy94![0].toFixed(3)},${out.final_gy94![1].toFixed(3)})`);
      expect(mtMismatch).toBe(0);
      expect(accMismatch).toBe(0);
      expect(maxHR).toBeLessThan(1e-9);
      expect(maxParam).toBeLessThan(1e-9);
      expect(maxBL).toBeLessThan(1e-9);
      expect(moved).toBeGreaterThan(1e-6); // ω/κ actually moved off the start (non-vacuous)
    });
  }
});

// (3) FAST-PATH chain: reattachMtm (likelihood attach = CLI default) + alignBranch, co-sampling ω —
// the codon 61-state Q flows through the carried-CLV scorer, the edge-peel, the realign-forward,
// and the align SMIDE profile.  All bit-identical to runMCMC ⇒ NO fast-path was left un-ported.
describe('§18.1 (GY94 fast-path) — reattachMtm(likelihood)+alignBranch co-sampling ω == real runMCMC', () => {
  const mod = getWasmModuleSync() as unknown as {
    engine_move_chain?: (j: string, q: Float64Array, pi: Float64Array, l: number, m: number, r: number, seed: number, n: number, wts: number, wbs: number, bound: number, blPrior: number, indelH: number, wKappa: number, wRate: number, wR: number, wAlignBranch: number, wAlignNode: number, wAlignSubtree: number, subtreeExpansionProb: number, wPruneGraft: number, maxRatio: number, maxSeqLen: number, maxBranchLen: number, wReattach: number, reattachK: number, pendantSigma: number, attachBeta: number, wNni: number, wNnia: number, realignOnlyWhenNecessary: boolean, subModelJson: string, gtrModelJson: string, gy94ModelJson: string, obsOff: Uint32Array, obsFlat: Uint32Array, mode2Json: string, indelOff: boolean, mixfragJson: string, raserJson: string, mutselJson: string, siteOmegaJson: string, branchOmegaJson: string, branchSiteOmegaJson: string, mutselSitesJson: string, catJson: string, partitionJson: string, cmixtureJson: string, mixdomJson: string, bandWidth: number, minimalRealignEnvelope: boolean, minimalEnvFlankErode: number, localEnvelope: boolean, adaptJson: string, x5Json: string, traitJson: string) => string;
  } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const SEED = 7761, N = 40, BETA = 0.1; // BETA = the CLI default reattach-attach β
  for (const cse of GY94_CASES) {
    test(`${cse.name}: ${N}-iter reattachMtm-L + alignBranch + omegaSlide matches runMCMC (final MSA bit-identical)`, async () => {
      const h0 = cse.hist();
      const Q0 = buildGY94RateMatrix(GY94_INIT_OMEGA, GY94_INIT_KAPPA, GY94_FREQS, true);
      const base: TKF92Params = { sub: Q0, indel: INDEL };
      const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
      const result = await runMCMC(h0, {
        seed: SEED, numIterations: N, params: base,
        moveWeights: { treeScale: 1, branchSlide: 1, reattachMtm: 1, alignBranch: 1 },
        priorTerms: [gy94Term(false)], // ω only (κ fixed) — keeps the fast-path focused; ω changes the codon Q mid-chain
        reattachAttach: 'likelihood', reattachAttachBeta: BETA, maxInternalSeqLenRatio: 2,
        bandWidth: Infinity, pendantSigma: 1,
        thinning: 1, burnIn: 0, logScaleBound: 0.1, skipSampledHistoriesStorage: true,
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        onProposal: (_a: any, _b: any, _iter: number, moveType: string, accepted: boolean, _c: any, _d: any, logHR?: number) => {
          rec.push({ moveType, logHR: logHR ?? -Infinity, accepted });
        },
      } as any);
      expect(rec.length).toBe(N);
      const { q, pi } = qFlatAndPi(Q0);
      const out = JSON.parse(mod.engine_move_chain!(serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N,
        1, 1, 0.1, 0, 0, 0, 0, 0,           // wts,wbs,bound,blPrior,indelH,wKappa,wRate,wR
        1, 0, 0, 0.5,                        // wAlignBranch,wAlignNode,wAlignSubtree,subtreeExp
        0, 2, Infinity, Infinity,            // wPruneGraft,maxRatio,maxSeqLen,maxBranchLen
        1, 4, 1, BETA,                       // wReattach,reattachK,pendantSigma,attachBeta
        0, 0, true, '', '', gy94ModelJsonFor(false), new Uint32Array(0), new Uint32Array(0), '', false, '', '', '', '', '', '', '', '', '', '', '', Infinity, false, 0, false, '', '', '')) as {
        trace: { move_type: number; log_hr: number; accepted: boolean }[];
        final_branch_lengths: [number, number, number][];
        final_pairwise: [number, number, number[][]][];
        final_gy94: [number, number] | null;
      };
      expect(out.trace.length).toBe(N);
      const mtName = (t: number) => (t === 0 ? 'treeScale' : t === 1 ? 'branchSlide'
        : t === 5 ? 'alignBranch' : t === 9 ? 'reattachMtm' : 'termOperator');
      let maxHR = 0, mtMismatch = 0, accMismatch = 0, nReattach = 0, nAlign = 0, nOmega = 0, nAcc = 0;
      let worst = { i: -1, mt: -1, acc: false, eng: 0, ts: 0, d: 0 };
      for (let i = 0; i < N; i++) {
        if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
        if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
        if (Number.isFinite(out.trace[i].log_hr) && Number.isFinite(rec[i].logHR)) { const d = Math.abs(out.trace[i].log_hr - rec[i].logHR); if (d > worst.d) worst = { i, mt: out.trace[i].move_type, acc: out.trace[i].accepted, eng: out.trace[i].log_hr, ts: rec[i].logHR, d }; maxHR = Math.max(maxHR, d); }
        else if (Number.isFinite(out.trace[i].log_hr) !== Number.isFinite(rec[i].logHR)) accMismatch++;
        if (out.trace[i].move_type === 9) nReattach++;
        else if (out.trace[i].move_type === 5) nAlign++;
        else if (out.trace[i].move_type === 16) nOmega++;
        if (out.trace[i].accepted) nAcc++;
      }
      // eslint-disable-next-line no-console
      console.log(`[gy94-fastpath worst ${cse.name}] i=${worst.i} mt=${worst.mt} acc=${worst.acc} eng=${worst.eng} ts=${worst.ts} Δ=${worst.d.toExponential(3)}`);
      let pwMismatch = 0;
      for (const [lo, hi, pairs] of out.final_pairwise) {
        const al = result.finalHistory.pairwise.get(lo, hi);
        const tsPairs = al ? al.getPairs() : [];
        if (tsPairs.length !== pairs.length || pairs.some((p, i) => p[0] !== tsPairs[i][0] || p[1] !== tsPairs[i][1])) pwMismatch++;
      }
      const tsOmega = (result.finalExtra.get('codon.omega')!.value as number[])[0];
      const maxOmega = Math.abs(out.final_gy94![0] - tsOmega);
      const tsFinalBL = [...result.finalHistory.tree]
        .map((bk) => { const [a, b] = parseBranch(bk); return [a, b, result.finalHistory.branchLength.get(bk)!] as [number, number, number]; })
        .sort((x, y) => (x[0] - y[0]) || (x[1] - y[1]));
      let maxBL = 0;
      for (let i = 0; i < tsFinalBL.length; i++) {
        const eng = out.final_branch_lengths.find((e) => e[0] === tsFinalBL[i][0] && e[1] === tsFinalBL[i][1]);
        if (!eng) { maxBL = Infinity; break; }
        maxBL = Math.max(maxBL, Math.abs(eng[2] - tsFinalBL[i][2]));
      }
      // eslint-disable-next-line no-console
      console.log(`[gy94-fastpath ${cse.name}] N=${N} reattach=${nReattach} alignBranch=${nAlign} omega=${nOmega} accepted=${nAcc} ` +
        `mtMismatch=${mtMismatch} accMismatch=${accMismatch} maxHRΔ=${maxHR.toExponential(2)} pwMismatch=${pwMismatch} maxOmegaΔ=${maxOmega.toExponential(2)} maxBLΔ=${maxBL.toExponential(2)}`);
      expect(mtMismatch).toBe(0);        // rng synced ⇒ selection bit-identical (carried-CLV attach scorer uses the codon Q)
      expect(accMismatch).toBe(0);       // every accept matches (edge-peel + realign-forward under the codon Q)
      expect(maxHR).toBeLessThan(1e-9);  // per-move logHR bit-identical
      expect(pwMismatch).toBe(0);        // final MSA bit-identical (codon Q drives the align profile)
      expect(maxBL).toBeLessThan(1e-9);
      expect(maxOmega).toBeLessThan(1e-9);
      expect(nReattach).toBeGreaterThan(0);
    });
  }
});

// §X2 (GY94 × minimal env) — closes the adversarial-review coverage gap: reattachMtm under the F2.10
// minimal-realign envelope with a CODON (GY94) factor-override.  This is the DISTINCT decoupling branch the
// DNA/protein §X2 gate can't reach: GY94 ⇒ `use_fast_logsub=false` (factor override), AND minimal ⇒
// `use_edge_peel=false` — so BOTH fast paths are off and the realign scores via the EXACT full peel over the
// codon proposal-Q under the minimal-pin envelope (vs §18.1's edge-peel path).  The pin machinery is
// alphabet-agnostic (tree-node column membership, not residues), so this must stay bit-identical to runMCMC.
// alignBranch co-samples (a DEG move, unaffected by minimal env).  ω changes the codon Q mid-chain.
describe('§X2 (GY94 × minimal env) — reattachMtm(likelihood)+alignBranch co-sampling ω, minimalRealignEnvelope=true == real runMCMC', () => {
  const mod = getWasmModuleSync() as unknown as {
    engine_move_chain?: (...a: unknown[]) => string;
  } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const SEED = 7761, N = 40, BETA = 0.1;
  for (const cse of GY94_CASES) {
    test(`${cse.name}: ${N}-iter reattachMtm-L + alignBranch + ω under minimal env matches runMCMC`, async () => {
      const h0 = cse.hist();
      const Q0 = buildGY94RateMatrix(GY94_INIT_OMEGA, GY94_INIT_KAPPA, GY94_FREQS, true);
      const base: TKF92Params = { sub: Q0, indel: INDEL };
      const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
      const result = await runMCMC(h0, {
        seed: SEED, numIterations: N, params: base,
        moveWeights: { treeScale: 1, branchSlide: 1, reattachMtm: 1, alignBranch: 1 },
        priorTerms: [gy94Term(false)],
        reattachAttach: 'likelihood', reattachAttachBeta: BETA, maxInternalSeqLenRatio: 2,
        bandWidth: Infinity, pendantSigma: 1,
        minimalRealignEnvelope: true,           // ★ the §X2 target — pin + exact peel under a codon override
        thinning: 1, burnIn: 0, logScaleBound: 0.1, skipSampledHistoriesStorage: true,
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        onProposal: (_a: any, _b: any, _iter: number, moveType: string, accepted: boolean, _c: any, _d: any, logHR?: number) => {
          rec.push({ moveType, logHR: logHR ?? -Infinity, accepted });
        },
      } as any);
      expect(rec.length).toBe(N);
      const { q, pi } = qFlatAndPi(Q0);
      const out = JSON.parse(mod.engine_move_chain!(serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N,
        1, 1, 0.1, 0, 0, 0, 0, 0,
        1, 0, 0, 0.5,
        0, 2, Infinity, Infinity,
        1, 4, 1, BETA,
        0, 0, true, '', '', gy94ModelJsonFor(false), new Uint32Array(0), new Uint32Array(0), '', false, '', '', '', '', '', '', '', '', '', '', '', Infinity, true, 0, false, '', '', '')) as {
        trace: { move_type: number; log_hr: number; accepted: boolean }[];
        final_branch_lengths: [number, number, number][];
        final_pairwise: [number, number, number[][]][];
        final_gy94: [number, number] | null;
      };
      expect(out.trace.length).toBe(N);
      const mtName = (t: number) => (t === 0 ? 'treeScale' : t === 1 ? 'branchSlide'
        : t === 5 ? 'alignBranch' : t === 9 ? 'reattachMtm' : 'termOperator');
      let maxHR = 0, mtMismatch = 0, accMismatch = 0, nReattach = 0, nAlign = 0, nAcc = 0;
      for (let i = 0; i < N; i++) {
        if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
        if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
        if (Number.isFinite(out.trace[i].log_hr) && Number.isFinite(rec[i].logHR)) maxHR = Math.max(maxHR, Math.abs(out.trace[i].log_hr - rec[i].logHR));
        else if (Number.isFinite(out.trace[i].log_hr) !== Number.isFinite(rec[i].logHR)) accMismatch++;
        if (out.trace[i].move_type === 9) nReattach++;
        else if (out.trace[i].move_type === 5) nAlign++;
        if (out.trace[i].accepted) nAcc++;
      }
      let pwMismatch = 0;
      for (const [lo, hi, pairs] of out.final_pairwise) {
        const al = result.finalHistory.pairwise.get(lo, hi);
        const tsPairs = al ? al.getPairs() : [];
        if (tsPairs.length !== pairs.length || pairs.some((p, i) => p[0] !== tsPairs[i][0] || p[1] !== tsPairs[i][1])) pwMismatch++;
      }
      const tsOmega = (result.finalExtra.get('codon.omega')!.value as number[])[0];
      const maxOmega = Math.abs(out.final_gy94![0] - tsOmega);
      // eslint-disable-next-line no-console
      console.log(`[X2-gy94-minimal ${cse.name}] N=${N} reattach=${nReattach} alignBranch=${nAlign} accepted=${nAcc} mtMismatch=${mtMismatch} accMismatch=${accMismatch} maxHRΔ=${maxHR.toExponential(2)} pwMismatch=${pwMismatch} maxOmegaΔ=${maxOmega.toExponential(2)}`);
      expect(mtMismatch).toBe(0);
      expect(accMismatch).toBe(0);
      expect(maxHR).toBe(0);               // both fast paths OFF ⇒ exact peel; codon+minimal must be exact 0 (canary)
      expect(pwMismatch).toBe(0);
      expect(maxOmega).toBeLessThan(1e-9);
      expect(nReattach).toBeGreaterThan(0);
    });
  }
});

// ============================================================================
// §27 (codon-blocky) — the "+Γ/+I rate mixture over a CODON (A=61) generator" IS the existing
// blocky path at a larger block_size, NOT a new capability.  This gate PROVES it: a real codon
// BlockyRateMatrix (GY94 base Q × +Γ / +I / +I+Γ, folded by tkf92ParamsFromState) peeled by the
// engine's build_felsenstein_params_mixture (block_size=61) == TS computeLogSub, bit-identically.
// (Closes the stale "codon-blocky out of scope" contract text; the genuinely-unsupported blocky is
// the mix.* C-mixture / CAT-GTR where the C blocks are DIFFERENT generators — future step 10.)
// ============================================================================
describe('§27 (codon-blocky) — engine_log_sub_gamma/_invariable == TS computeLogSub over a codon (A=61) +Γ/+I mixture', () => {
  const mod = getWasmModuleSync() as unknown as {
    engine_log_sub_gamma?: (j: string, q: Float64Array, pi: Float64Array, alpha: number, k: number, pInv: number, obsOff: Uint32Array, obsFlat: Uint32Array) => number;
    engine_log_sub_invariable?: (j: string, q: Float64Array, pi: Float64Array, pInv: number, obsOff: Uint32Array, obsFlat: Uint32Array) => number;
  } | null;
  if (!mod || typeof mod.engine_log_sub_gamma !== 'function' || typeof mod.engine_log_sub_invariable !== 'function') {
    test.skip('WASM engine_log_sub_gamma/_invariable unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  // A codon base Q that is a valid reversible 61-state DenseRateMatrix (GY94, uniform F61).
  const codonQ = () => buildGY94RateMatrix(0.4, 2, GY94_FREQS, true);
  const gammaCombos: Array<[number, number, number]> = [
    [0.1, 2, 0], [0.5, 4, 0], [1.0, 4, 0], [2.5, 4, 0], [0.5, 4, 0.2], [1.0, 4, 0.5],
  ];
  for (const cse of GY94_CASES) {
    test(`${cse.name}: codon +Γ/+I+G blocky logSub matches TS (A=61)`, () => {
      const h0 = cse.hist();
      const rm = codonQ();
      const { q, pi } = qFlatAndPi(rm);
      const hjson = serializeHistory(h0);
      let maxErrG = 0, maxErrI = 0;
      // +Γ / +I+G (blocky = K rate-scaled 61-state copies [+ invariant block]).
      for (const [alpha, K, pInv] of gammaCombos) {
        const extra = new Map<string, { kind: string; value: unknown }>();
        extra.set('rates.gammaK', { kind: 'RealArray', value: [K] });
        extra.set('rates.gammaAlpha', { kind: 'RealArray', value: [alpha] });
        if (pInv > 0) extra.set('rates.invariantFraction', { kind: 'RealArray', value: [pInv] });
        const mix = tkf92ParamsFromState(extra, { sub: rm, indel: INDEL } as TKF92Params);
        const ts = computeLogSub(h0, mix.sub);
        const rs = mod.engine_log_sub_gamma!(hjson, q, pi, alpha, K, pInv, new Uint32Array(0), new Uint32Array(0));
        if (Number.isFinite(ts) && Number.isFinite(rs)) maxErrG = Math.max(maxErrG, Math.abs(ts - rs));
        else expect(Number.isFinite(ts)).toBe(Number.isFinite(rs));
      }
      // +I alone (2-class blocky: invariant + scaled), the other codon-blocky form.
      for (const pInv of [0.2, 0.5]) {
        const extra = new Map<string, { kind: string; value: unknown }>();
        extra.set('rates.invariantFraction', { kind: 'RealArray', value: [pInv] });
        const mix = tkf92ParamsFromState(extra, { sub: rm, indel: INDEL } as TKF92Params);
        const ts = computeLogSub(h0, mix.sub);
        const rs = mod.engine_log_sub_invariable!(hjson, q, pi, pInv, new Uint32Array(0), new Uint32Array(0));
        if (Number.isFinite(ts) && Number.isFinite(rs)) maxErrI = Math.max(maxErrI, Math.abs(ts - rs));
        else expect(Number.isFinite(ts)).toBe(Number.isFinite(rs));
      }
      // eslint-disable-next-line no-console
      console.log(`[codon-blocky ${cse.name}] +Γ/+I+G maxErr=${maxErrG.toExponential(2)}  +I maxErr=${maxErrI.toExponential(2)}`);
      expect(maxErrG).toBe(0);   // A=61 blocky is bit-identical (structural expansion, not float noise)
      expect(maxErrI).toBe(0);
    });
  }
});

// ============================================================================
// §27 (IUPAC single-class) — the observed→augmented CSR expansion table wired across the wasm
// boundary.  A leaf residue that is an IUPAC ambiguity code (N/R/Y/…) lights up the SET of its
// constituent bases in the Felsenstein peel (a soft/summed observation), NOT a single state.  The
// engine's `light_up` (felsenstein.rs / engine.rs) consumes the SAME CSR that TS `computeLogSub`
// derives internally via `buildObservationMap` — here built by the shared `obsExpansionTableCSR`
// (the single source of truth).  EMPTY CSR ⇒ the legacy per-block broadcast (canonical residues);
// a real CSR is required whenever a leaf carries a degenerate symbol.  Single-class (A=block_size)
// so the expansion is unambiguous (one block); the mixture (C·A) variant is a separate gate.
describe('§27 (IUPAC single-class) — engine_log_sub with the real CSR == TS computeLogSub over ambiguity codes', () => {
  const mod = getWasmModuleSync() as unknown as {
    engine_log_sub?: (j: string, q: Float64Array, pi: Float64Array, obsOff: Uint32Array, obsFlat: Uint32Array) => number;
  } | null;
  if (!mod || typeof mod.engine_log_sub !== 'function') {
    test.skip('WASM engine_log_sub unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  // DNA base Q (reversible 4-state) + the IUPAC-aware decoder for the leaf rows.  `decodeResidue`
  // maps 'R'→{A,G}, 'Y'→{C,T}, 'N'→all — encoded as extended-alphabet indices (≥ baseSize=4),
  // exactly the keys `buildObservationMap`/`obsExpansionTableCSR` produce.
  const ext = extendedObservedAlphabet(['A', 'C', 'G', 'T']);
  const decode = (c: string) => decodeResidue(c, ext, 'lenient');

  // Rectangular (gap-free) DNA MSA with ambiguity codes scattered across leaves + columns, so the
  // peel spans the whole tree at every column and every degenerate expansion is exercised.
  const iupacCases: Array<{ name: string; newick: string; rows: Record<string, string> }> = [
    {
      name: 'DNA-4 (N/R/Y)',
      newick: '((A:0.9,B:1.1)P:0.8,(C:0.7,D:1.0)Q:0.6)R;',
      rows: { A: 'ACGRTAC', B: 'ANGYTAC', C: 'ACGTRAC', D: 'YCGTAAN' },
    },
    {
      name: 'DNA-4 (all-wildcard column + mixed codes)',
      newick: '((A:0.5,B:0.7)P:0.4,(C:0.6,D:0.8)Q:0.5)R;',
      rows: { A: 'NNRYSWK', B: 'ACGTMBD', C: 'RYSWKHV', D: 'NACGTNN' },
    },
  ];

  for (const cse of iupacCases) {
    test(`${cse.name}: single-class IUPAC logSub matches TS bit-for-bit`, () => {
      const rm = dnaGtr();
      const h = parseTreeAndMSA(cse.newick, new Map(Object.entries(cse.rows)), ['A', 'C', 'G', 'T'], '-', decode).history;
      const json = serializeHistory(h);
      const { q, pi } = qFlatAndPi(rm);
      const csr = obsExpansionTableCSR(rm);
      const ts = computeLogSub(h, rm);
      const rs = mod.engine_log_sub!(json, q, pi, csr.offsets, csr.flat);
      // Sanity: the CSR is genuinely non-trivial (degenerate keys beyond the 4 base symbols).
      expect(csr.offsets.length).toBeGreaterThan(5);
      // eslint-disable-next-line no-console
      console.log(`[IUPAC ${cse.name}] ts=${ts.toFixed(6)} rust=${rs.toFixed(6)} err=${Math.abs(ts - rs).toExponential(2)}`);
      expect(Number.isFinite(ts)).toBe(true);
      expect(rs).toBe(ts);   // structural expansion (not float noise) ⇒ bit-identical
    });
  }

  // Control: on FULLY-RESOLVED (no-ambiguity) data the empty CSR is the correct legacy per-block
  // broadcast, so it stays bit-identical to TS — confirming the two paths coincide exactly where the
  // observation is canonical, and that the real CSR (needed above) is the ONLY thing the degenerate
  // case adds.  (The empty-CSR path on a degenerate index is out-of-range by construction — the
  // legacy broadcast has no notion of a summed observation — so it is not a meaningful comparand;
  // the load-bearingness of the CSR is shown by the real-CSR gate passing on data the base alphabet
  // cannot represent, plus the non-trivial `csr.offsets.length` assertion above.)
  test('control: empty CSR == TS on fully-resolved data (legacy broadcast coincides)', () => {
    const rm = dnaGtr();
    const { q, pi } = qFlatAndPi(rm);
    const empty = new Uint32Array(0);
    const hRes = parseTreeAndMSA('((A:0.9,B:1.1)P:0.8,(C:0.7,D:1.0)Q:0.6)R;',
      new Map([['A', 'ACGTTAC'], ['B', 'AAGTTAC'], ['C', 'ACGTAAC'], ['D', 'ACGTAAC']]),
      ['A', 'C', 'G', 'T'], '-', decode).history;
    expect(mod.engine_log_sub!(serializeHistory(hRes), q, pi, empty, empty)).toBe(computeLogSub(hRes, rm));
    // and the SAME resolved data with the real CSR is also bit-identical (real CSR is a superset that
    // reduces to the broadcast for canonical residues).
    const csr = obsExpansionTableCSR(rm);
    expect(mod.engine_log_sub!(serializeHistory(hRes), q, pi, csr.offsets, csr.flat)).toBe(computeLogSub(hRes, rm));
  });
});

// ============================================================================
// §27 (IUPAC × rate mixture) — the CSR expansion under a +Γ / +I / +I+G mixture.  The engine builds
// the C-block augmented generator INTERNALLY (from the single-class base q/pi + MixtureCfg); the CSR
// must therefore encode the FULL C·A expansion (a degenerate base lights up its constituent states in
// EVERY rate class) — `light_up` iterates a non-empty table verbatim (no per-block broadcast).  That
// C·A CSR is exactly what `obsExpansionTableCSR(mix.sub)` produces on the blocky matrix from
// `tkf92ParamsFromState` (observed base → {constituent states} × all C blocks), and the engine's block
// layout matches `tkf92ParamsFromState` bit-for-bit (the +Γ/+I gates above pass at 0.00e+0).
describe('§27 (IUPAC × mixture) — engine_log_sub_gamma/_invariable with the C·A CSR == TS computeLogSub', () => {
  const mod = getWasmModuleSync() as unknown as {
    engine_log_sub_gamma?: (j: string, q: Float64Array, pi: Float64Array, alpha: number, k: number, pInv: number, obsOff: Uint32Array, obsFlat: Uint32Array) => number;
    engine_log_sub_invariable?: (j: string, q: Float64Array, pi: Float64Array, pInv: number, obsOff: Uint32Array, obsFlat: Uint32Array) => number;
  } | null;
  if (!mod || typeof mod.engine_log_sub_gamma !== 'function' || typeof mod.engine_log_sub_invariable !== 'function') {
    test.skip('WASM engine_log_sub_gamma/_invariable unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const ext = extendedObservedAlphabet(['A', 'C', 'G', 'T']);
  const decode = (c: string) => decodeResidue(c, ext, 'lenient');
  const iupacHist = () => parseTreeAndMSA('((A:0.9,B:1.1)P:0.8,(C:0.7,D:1.0)Q:0.6)R;',
    new Map([['A', 'ACGRTAC'], ['B', 'ANGYTAC'], ['C', 'RCGTSAC'], ['D', 'YCGWAAN']]),
    ['A', 'C', 'G', 'T'], '-', decode).history;
  const gammaCombos: Array<[number, number, number]> = [
    [0.5, 4, 0], [1.0, 4, 0], [2.5, 4, 0], [0.5, 4, 0.2], [1.0, 4, 0.5],
  ];

  test('IUPAC × +Γ / +I+G: C·A blocky logSub matches TS bit-for-bit', () => {
    const rm = dnaGtr();
    const h = iupacHist();
    const { q, pi } = qFlatAndPi(rm);
    const hjson = serializeHistory(h);
    let maxErr = 0;
    for (const [alpha, K, pInv] of gammaCombos) {
      const extra = new Map<string, { kind: string; value: unknown }>();
      extra.set('rates.gammaK', { kind: 'RealArray', value: [K] });
      extra.set('rates.gammaAlpha', { kind: 'RealArray', value: [alpha] });
      if (pInv > 0) extra.set('rates.invariantFraction', { kind: 'RealArray', value: [pInv] });
      const mix = tkf92ParamsFromState(extra, { sub: rm, indel: INDEL } as TKF92Params);
      const csr = obsExpansionTableCSR(mix.sub);   // C·A expansion off the blocky matrix
      const ts = computeLogSub(h, mix.sub);
      const rs = mod.engine_log_sub_gamma!(hjson, q, pi, alpha, K, pInv, csr.offsets, csr.flat);
      expect(Number.isFinite(ts)).toBe(true);
      if (Number.isFinite(ts) && Number.isFinite(rs)) maxErr = Math.max(maxErr, Math.abs(ts - rs));
      expect(rs).toBe(ts);
    }
    // eslint-disable-next-line no-console
    console.log(`[IUPAC×+Γ] maxErr=${maxErr.toExponential(2)}`);
    expect(maxErr).toBe(0);
  });

  test('IUPAC × +I: 2-class blocky logSub matches TS bit-for-bit', () => {
    const rm = dnaGtr();
    const h = iupacHist();
    const { q, pi } = qFlatAndPi(rm);
    const hjson = serializeHistory(h);
    let maxErr = 0;
    for (const pInv of [0.2, 0.5]) {
      const extra = new Map<string, { kind: string; value: unknown }>();
      extra.set('rates.invariantFraction', { kind: 'RealArray', value: [pInv] });
      const mix = tkf92ParamsFromState(extra, { sub: rm, indel: INDEL } as TKF92Params);
      const csr = obsExpansionTableCSR(mix.sub);
      const ts = computeLogSub(h, mix.sub);
      const rs = mod.engine_log_sub_invariable!(hjson, q, pi, pInv, csr.offsets, csr.flat);
      expect(Number.isFinite(ts)).toBe(true);
      if (Number.isFinite(ts) && Number.isFinite(rs)) maxErr = Math.max(maxErr, Math.abs(ts - rs));
      expect(rs).toBe(ts);
    }
    // eslint-disable-next-line no-console
    console.log(`[IUPAC×+I] maxErr=${maxErr.toExponential(2)}`);
    expect(maxErr).toBe(0);
  });
});

// ============================================================================
// §27 (IUPAC chain) — a REAL move chain over IUPAC DNA vs runMCMC, with the real CSR threaded
// through `engine_move_chain` (→ EngineState.obs_table → every peel the moves run).  This is the
// end-to-end faithfulness gate for the MOVE-specific `light_up` sites that the log_sub probes do
// NOT exercise: the reattach edge-peel mask + the D3 carried-CLV `peel_x` (reattachMtm likelihood
// attach) and the single-node PSWM emission profile (alignBranch).  An EMPTY obs_table on a
// degenerate leaf symbol would index out-of-range in the chain — so a faithful IUPAC chain REQUIRES
// the real CSR.  Single-class (dnaGtr); the mixture leaf peel is the probe gate above.
// ============================================================================
describe('§27 (IUPAC chain) — reattachMtm(likelihood) / alignBranch on IUPAC DNA == real runMCMC (real CSR)', () => {
  const mod = getWasmModuleSync() as unknown as { engine_move_chain?: (...a: unknown[]) => string } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const ext = extendedObservedAlphabet(['A', 'C', 'G', 'T']);
  const decode = (c: string) => decodeResidue(c, ext, 'lenient');
  const SEED = 4242, N = 40, BETA = 0.1;
  const NEWICK = '((A:0.9,B:1.1)P:0.8,(C:0.7,D:1.0)Q:0.6)R;';
  const ROWS: Record<string, string> = { A: 'ACGRTAC', B: 'ANGYTAC', C: 'RCGTSAC', D: 'YCGWAAN' };
  // Each move on its own (matches the proven single-move mix-align pattern): alignBranch exercises
  // the align-proposal PSWM + full-tree accept peel; reattachMtm-L (likelihood attach) exercises the
  // reattach edge-peel mask + the carried-CLV scorer's peel_x + the full-tree accept peel.
  const MOVES: Array<{ name: string; tsW: Record<string, number>; tsExtra?: Record<string, unknown>; wAB: number; wSPM: number; attachBeta: number; mt: number }> = [
    { name: 'alignBranch',   tsW: { alignBranch: 1 }, wAB: 1, wSPM: 0, attachBeta: 0, mt: 5 },
    { name: 'reattachMtm-L', tsW: { reattachMtm: 1 }, tsExtra: { reattachAttach: 'likelihood', reattachAttachBeta: BETA, maxInternalSeqLenRatio: 2 }, wAB: 0, wSPM: 1, attachBeta: BETA, mt: 9 },
  ];
  for (const mv of MOVES) {
    test(`${mv.name}: ${N}-iter treeScale+branchSlide+${mv.name} on IUPAC DNA matches runMCMC (final MSA bit-identical)`, async () => {
      const rm = dnaGtr();
      const h0 = parseTreeAndMSA(NEWICK, new Map(Object.entries(ROWS)), ['A', 'C', 'G', 'T'], '-', decode).history;
      const params: TKF92Params = { sub: rm, indel: INDEL };
      const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
      const result = await runMCMC(h0, {
        seed: SEED,
        numIterations: N,
        params,
        moveWeights: { treeScale: 1, branchSlide: 1, ...mv.tsW },
        bandWidth: Infinity,
        thinning: 1, burnIn: 0, logScaleBound: 0.1, skipSampledHistoriesStorage: true,
        ...(mv.tsExtra ?? {}),
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        onProposal: (_a: any, _b: any, _iter: number, moveType: string, accepted: boolean, _c: any, _d: any, logHR?: number) => {
          rec.push({ moveType, logHR: logHR ?? -Infinity, accepted });
        },
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
      } as any);
      expect(rec.length).toBe(N);
      const { q, pi } = qFlatAndPi(rm);
      const csr = obsExpansionTableCSR(rm);
      expect(csr.offsets.length).toBeGreaterThan(5);   // real (degenerate) CSR, not a broadcast stand-in
      const args = [serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N,
        1, 1, 0.1, 0, 0, 0, 0, 0,                       // wts,wbs,bound,blPrior,indelH,wKappa,wRate,wR
        mv.wAB, 0, 0, 0,                                 // wAlignBranch,wAlignNode,wAlignSubtree,subtreeExp
        0, 2, Infinity, Infinity,                       // wPruneGraft,maxRatio,maxSeqLen,maxBranchLen
        mv.wSPM, 4, 1, mv.attachBeta,                   // wReattach,reattachK,pendantSigma,attachBeta
        0, 0, true,                                     // wNni,wNnia,realignOnly
        '', '', ''];                                    // sub,gtr,gy94
      const out = JSON.parse(mod.engine_move_chain!(...args, csr.offsets, csr.flat, '', false, '', '', '', '', '', '', '', '', '', '', '', Infinity, false, 0, false, '', '', '')) as {
        trace: { move_type: number; log_hr: number; accepted: boolean }[];
        final_pairwise: [number, number, number[][]][];
      };
      expect(out.trace.length).toBe(N);
      const mtName = (t: number) => (t === 0 ? 'treeScale' : t === 1 ? 'branchSlide'
        : t === 5 ? 'alignBranch' : t === 9 ? 'reattachMtm' : 'other');
      let maxHR = 0, mtMismatch = 0, accMismatch = 0, nMove = 0, nAcc = 0;
      for (let i = 0; i < N; i++) {
        if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
        if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
        if (Number.isFinite(out.trace[i].log_hr) && Number.isFinite(rec[i].logHR)) maxHR = Math.max(maxHR, Math.abs(out.trace[i].log_hr - rec[i].logHR));
        else if (Number.isFinite(out.trace[i].log_hr) !== Number.isFinite(rec[i].logHR)) accMismatch++;
        if (out.trace[i].move_type === mv.mt) nMove++;
        if (out.trace[i].accepted) nAcc++;
      }
      let pwMismatch = 0;
      for (const [lo, hi, pairs] of out.final_pairwise) {
        const al = result.finalHistory.pairwise.get(lo, hi);
        const tsPairs = al ? al.getPairs() : [];
        if (tsPairs.length !== pairs.length || pairs.some((p, i) => p[0] !== tsPairs[i][0] || p[1] !== tsPairs[i][1])) pwMismatch++;
      }
      // eslint-disable-next-line no-console
      console.log(`[IUPAC-chain ${mv.name}] N=${N} ${mv.name}=${nMove} accepted=${nAcc} mtMismatch=${mtMismatch} accMismatch=${accMismatch} maxHRΔ=${maxHR.toExponential(2)} pwMismatch=${pwMismatch}`);
      expect(mtMismatch).toBe(0);
      expect(accMismatch).toBe(0);
      expect(maxHR).toBeLessThan(1e-9);
      expect(pwMismatch).toBe(0);
      expect(nMove).toBeGreaterThan(0);
    });
  }
});

// ============================================================================
// §29 (Mode-2 dated time-tree — FOUNDATION) — a REAL dated coalescent × strict-clock chain vs
// runMCMC.  The engine holds node ages + per-edge clock rates + root, DERIVES branch lengths
// (B_n = ρ_n·(t_parent − t_n)), and runs the dated term-ops nodeHeightSlide / timesScaling /
// upDown(strict) + the coalescent Ne-Gibbs — the tree prior (coalescent) + strict-clock lognormal
// folding into the term-op accept (newPrior − curPrior).  betaPower:1 (full likelihood).  The
// LOAD-BEARING pins: B_n derivation, the strict up-down κ↓=1 Jacobian (s^(N−2)), the event-ordered
// coalescent S, the Erlang Ne-Gibbs draw.  All the Mode-2 moves are TERM-OPS (after every builtin);
// builtins are all weight-0 (Mode-1 moves are invalid under derived lengths).
// ============================================================================
describe('§29 (Mode-2 foundation) — coalescent×strict-clock dated chain == runMCMC (nodeHeightSlide+timesScaling+upDown+neGibbs)', () => {
  const mod = getWasmModuleSync() as unknown as { engine_move_chain?: (...a: unknown[]) => string } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const SEED = 909090, N = 40, NE0 = 1.0, M = 0.2, SIGMA = 0.5, D = 0.7, NE_RATE = 1.0;
  const INDEL2: TKF92IndelParams = { lambda: 0.08, mu: 0.11, r: 0.37 };
  const alphabet: Alphabet = ['0', '1'];
  const mapping = createDummyAlphabetMapping(alphabet);
  const rm = new DenseRateMatrix(mapping);
  rm.setRate(0, 1, 0.5); rm.setRate(1, 0, 0.5); rm.setNegativeDiagonal();

  test('dated combined chain matches runMCMC (final node ages / clock rates / Ne + branch lengths bit-identical)', async () => {
    const h0: History = parseTreeAndMSA(
      '((A:0.1,B:0.1)P:0.1,C:0.1)R;',
      new Map<string, string>([['A', '01'], ['B', '01'], ['C', '01'], ['P', '**'], ['R', '**']]),
      alphabet,
    ).history;
    const id = (name: string): number => h0.nodeName.nameToNode.get(name)!;
    const P = id('P'), R = id('R');
    const shared = Math.exp(M); // strict clock: all per-edge rates EQUAL at start
    const nodeTimes = new Map<number, number>([...h0.nodeName.nodeToName.keys()].map(n => [n, n === P ? 0.3 : n === R ? 1.0 : 0]));
    const clockRates = new Map([...h0.tree].map(bk => [bk, shared] as const));
    const slots = new Map<string, StateSlot>([
      ['tree.nodeTimes', nodeTimesStateSlot(nodeTimes)],
      ['tree.clockRates', clockRatesStateSlot(clockRates)],
      ['tree.root', rootStateSlot(R)],
      ['coalescent.Ne', { kind: 'RealArray', value: [NE0] }], // PRE-SEED ⇒ no sampleInitial rng at start
    ]);
    const moves: LogTargetTerm = {
      name: 'm2moves', stateSchema: [], requiredConstraints: {}, logProb: () => 0,
      operators: [nodeHeightSlideOp(), timesScalingOp({ logScaleBound: D }), upDownOp({ logScaleBound: D, strict: true })],
      sampleInitial: () => new Map<string, StateSlot>(),
    };
    const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
    const result = await runMCMC(h0, {
      seed: SEED, numIterations: N, params: { sub: rm, indel: INDEL2 },
      betaPower: 1, bandWidth: Infinity, thinning: 1, burnIn: 0, skipSampledHistoriesStorage: true,
      // Every builtin explicitly 0 ⇒ only the Mode-2 term-ops run (Mode-1 moves write branch lengths
      // directly and are invalid under the derived-length regime).
      moveWeights: {
        treeScale: 0, branchSlide: 0, alignSubtree: 0, alignBranch: 0, alignNode: 0, pruneGraft: 0,
        pruneGraftAlign: 0, nni: 0, nniAlign: 0, reattachMtm: 0, sliceBranch: 0, slideNode: 0,
      } as Record<string, number>,
      resumeExtra: slots,
      priorTerms: [constantCoalescentTerm({ neHyperRate: NE_RATE }), strictClockTerm({ logMean: M, logSd: SIGMA }), moves],
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      onProposal: (_a: any, _b: any, _iter: number, moveType: string, accepted: boolean, _c: any, _d: any, logHR?: number) => {
        rec.push({ moveType, logHR: logHR ?? -Infinity, accepted });
      },
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
    } as any);
    expect(rec.length).toBe(N);

    const { q, pi } = qFlatAndPi(rm);
    const ntArr = [...nodeTimes.entries()].map(([n, t]) => [n, t]);
    const crArr = [...clockRates.entries()].map(([bk, r]) => { const [lo, hi] = parseBranch(bk); return [lo, hi, r]; });
    const mode2Json = JSON.stringify({
      root: R, node_times: ntArr, clock_rates: crArr, ne: NE0, sample_ne: true, ne_hyper_rate: NE_RATE,
      clock_log_mean: M, clock_log_sd: SIGMA,
      w_node_height: 1, w_times_scaling: 1, w_root_height: 0, w_up_down: 1, w_ne_gibbs: 1,
      time_log_scale_bound: D, ud_log_scale_bound: D,
    });
    const args = [serializeHistory(h0), q, pi, INDEL2.lambda, INDEL2.mu, INDEL2.r, SEED, N,
      0, 0, 0.1, 0, 0, 0, 0, 0,          // wts,wbs,bound,blPrior,indelH,wKappa,wRate,wR  (all builtin/indel 0)
      0, 0, 0, 0.5,                      // wAlignBranch,wAlignNode,wAlignSubtree,subtreeExp
      0, 2, Infinity, Infinity,          // wPruneGraft,maxRatio,maxSeqLen,maxBranchLen
      0, 4, 1, 0,                        // wReattach,reattachK,pendantSigma,attachBeta
      0, 0, true,                        // wNni,wNnia,realignOnly
      '', '', '',                        // sub,gtr,gy94
      new Uint32Array(0), new Uint32Array(0), // obsOff,obsFlat (canonical)
      mode2Json];
    const out = JSON.parse(mod.engine_move_chain!(...args, false, '', '', '', '', '', '', '', '', '', '', '', Infinity, false, 0, false, '', '', '')) as {
      trace: { move_type: number; log_hr: number; accepted: boolean }[];
      final_branch_lengths: [number, number, number][];
      final_node_times: [number, number][] | null;
      final_clock_rates: [number, number, number][] | null;
      final_ne: number | null;
    };
    expect(out.trace.length).toBe(N);
    // All Mode-2 moves are term-ops ⇒ the runner reports moveType 'termOperator' for every one; the
    // engine reports the specific code (18 neGibbs / 19 nodeHeight / 20 timesScaling / 22 upDown), all
    // mapped to 'termOperator'.  Selection correctness is caught transitively (a mis-selected op
    // consumes different rng ⇒ accept/logHR/final-state diverge).
    const mtName = (t: number) => (t === 0 ? 'treeScale' : t === 1 ? 'branchSlide' : 'termOperator');
    let maxHR = 0, mtMismatch = 0, accMismatch = 0, nAcc = 0;
    const codeCounts: Record<number, number> = {};
    for (let i = 0; i < N; i++) {
      codeCounts[out.trace[i].move_type] = (codeCounts[out.trace[i].move_type] ?? 0) + 1;
      if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
      if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
      if (Number.isFinite(out.trace[i].log_hr) && Number.isFinite(rec[i].logHR)) maxHR = Math.max(maxHR, Math.abs(out.trace[i].log_hr - rec[i].logHR));
      else if (Number.isFinite(out.trace[i].log_hr) !== Number.isFinite(rec[i].logHR)) accMismatch++;
      if (out.trace[i].accepted) nAcc++;
    }
    // final node ages / clock rates / Ne vs the runner's finalExtra.
    const tsNodeTimes = nodeTimesFromState(result.finalExtra)!;
    const tsClockRates = clockRatesFromState(result.finalExtra)!;
    const tsNe = (result.finalExtra.get('coalescent.Ne') as { value: number[] }).value[0];
    let ntMismatch = 0;
    for (const [n, t] of out.final_node_times!) if (tsNodeTimes.get(n) !== t) ntMismatch++;
    let crMismatch = 0;
    for (const [lo, hi, r] of out.final_clock_rates!) if (tsClockRates.get(makeBranchKey(lo, hi)) !== r) crMismatch++;
    const neMismatch = out.final_ne !== tsNe ? 1 : 0;
    // final branch lengths (derived) vs the runner.
    let blMismatch = 0;
    for (const [lo, hi, len] of out.final_branch_lengths) {
      if (result.finalHistory.branchLength.get(makeBranchKey(lo, hi)) !== len) blMismatch++;
    }
    // eslint-disable-next-line no-console
    console.log(`[Mode2 chain] N=${N} accepted=${nAcc} codes=${JSON.stringify(codeCounts)} mtMismatch=${mtMismatch} accMismatch=${accMismatch} maxHRΔ=${maxHR.toExponential(2)} ntMismatch=${ntMismatch} crMismatch=${crMismatch} neMismatch=${neMismatch} blMismatch=${blMismatch} tsNe=${tsNe.toFixed(6)} rustNe=${out.final_ne!.toFixed(6)}`);
    expect(mtMismatch).toBe(0);      // all term-ops ⇒ 'termOperator'
    expect(accMismatch).toBe(0);     // every accept decision matches (selection synced transitively)
    expect(maxHR).toBeLessThan(1e-9);
    expect(ntMismatch).toBe(0);      // final node ages bit-identical
    expect(crMismatch).toBe(0);      // final clock rates bit-identical
    expect(neMismatch).toBe(0);      // final Ne bit-identical (the Erlang neGibbs draw)
    expect(blMismatch).toBe(0);      // final derived branch lengths bit-identical
    expect(nAcc).toBeGreaterThan(0); // moves actually accept
  });
});

// ============================================================================
// §29 (Mode-2 × indel CROSS-BLOCK) — a dated coalescent×strict-clock chain that ALSO samples the TKF92
// indel rates (`--time-tree --sample-indel`), so TWO prior families are simultaneously nonzero:
// engine_prior(indel) AND mode2(coalescent+clock).  This is the CROSS-BLOCK case the single-block §29 +
// §A0 gates never exercised.  TS `sumPrior` folds FLAT in CLI registration order [indelRatesPrior,
// coalescent, clock] = `((indel + coalescent) + clock)`, so EVERY move's accept logHR + the absolute
// per-iteration logPriors must match that grouping bit-for-bit.  f64 addition is non-associative, so an
// accept arm that scores ONLY its own block (mode2 arm omits engine_prior(indel); indel arm omits mode2)
// yields a `block(new) − block(cur)` delta that differs ~1e-15 from TS's `full(new) − full(cur)` whenever
// the OTHER block is non-zero — the trajectory can then diverge.  Task #83 PART B (the carried-current /
// full-prior accept assembly).  Expects maxHRΔ = maxLPΔ = 0; indel rates + node ages bit-identical.
// ============================================================================
describe('§29 (Mode-2 × indel cross-block) — dated coalescent×strict-clock + indel sampling == runMCMC', () => {
  const mod = getWasmModuleSync() as unknown as { engine_move_chain?: (...a: unknown[]) => string } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const SEED = 424242, N = 40, NE0 = 1.0, M = 0.2, SIGMA = 0.5, D = 0.7, NE_RATE = 1.0, H = 1.0;
  const INDEL2: TKF92IndelParams = { lambda: 0.08, mu: 0.11, r: 0.37 };
  const alphabet: Alphabet = ['0', '1'];
  const mapping = createDummyAlphabetMapping(alphabet);
  const rm = new DenseRateMatrix(mapping);
  rm.setRate(0, 1, 0.5); rm.setRate(1, 0, 0.5); rm.setNegativeDiagonal();

  test('dated + indel-sampling chain matches runMCMC (cross-block prior order: logHR + logPriors + final state)', async () => {
    const h0: History = parseTreeAndMSA(
      '((A:0.1,B:0.1)P:0.1,C:0.1)R;',
      new Map<string, string>([['A', '01'], ['B', '01'], ['C', '01'], ['P', '**'], ['R', '**']]),
      alphabet,
    ).history;
    const id = (name: string): number => h0.nodeName.nameToNode.get(name)!;
    const P = id('P'), R = id('R');
    const shared = Math.exp(M);
    const nodeTimes = new Map<number, number>([...h0.nodeName.nodeToName.keys()].map(n => [n, n === P ? 0.3 : n === R ? 1.0 : 0]));
    const clockRates = new Map([...h0.tree].map(bk => [bk, shared] as const));
    const slots = new Map<string, StateSlot>([
      ['tree.nodeTimes', nodeTimesStateSlot(nodeTimes)],
      ['tree.clockRates', clockRatesStateSlot(clockRates)],
      ['tree.root', rootStateSlot(R)],
      ['coalescent.Ne', { kind: 'RealArray', value: [NE0] }],
    ]);
    const moves: LogTargetTerm = {
      name: 'm2moves', stateSchema: [], requiredConstraints: {}, logProb: () => 0,
      operators: [nodeHeightSlideOp(), timesScalingOp({ logScaleBound: D }), upDownOp({ logScaleBound: D, strict: true })],
      sampleInitial: () => new Map<string, StateSlot>(),
    };
    const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
    const result = await runMCMC(h0, {
      seed: SEED, numIterations: N, params: { sub: rm, indel: INDEL2 },
      betaPower: 1, bandWidth: Infinity, thinning: 1, burnIn: 0, skipSampledHistoriesStorage: true,
      moveWeights: {
        treeScale: 0, branchSlide: 0, alignSubtree: 0, alignBranch: 0, alignNode: 0, pruneGraft: 0,
        pruneGraftAlign: 0, nni: 0, nniAlign: 0, reattachMtm: 0, sliceBranch: 0, slideNode: 0,
      } as Record<string, number>,
      resumeExtra: slots,
      // CLI registration order (run-analysis.ts): the indel param term is registered BEFORE the dated
      // tree-prior + clock terms.  So TS sumPrior = ((indel + coalescent) + clock) — the engine must fold
      // to the SAME grouping in both the per-move accept and the absolute logPriors.
      priorTerms: [indelRatesPrior({ init: { lambda: INDEL2.lambda, mu: INDEL2.mu, r: INDEL2.r }, lambdaPriorRate: H }), constantCoalescentTerm({ neHyperRate: NE_RATE }), strictClockTerm({ logMean: M, logSd: SIGMA }), moves],
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      onProposal: (_a: any, _b: any, _iter: number, moveType: string, accepted: boolean, _c: any, _d: any, logHR?: number) => {
        rec.push({ moveType, logHR: logHR ?? -Infinity, accepted });
      },
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
    } as any);
    expect(rec.length).toBe(N);
    const { q, pi } = qFlatAndPi(rm);
    const ntArr = [...nodeTimes.entries()].map(([n, t]) => [n, t]);
    const crArr = [...clockRates.entries()].map(([bk, r]) => { const [lo, hi] = parseBranch(bk); return [lo, hi, r]; });
    const mode2Json = JSON.stringify({
      root: R, node_times: ntArr, clock_rates: crArr, ne: NE0, sample_ne: true, ne_hyper_rate: NE_RATE,
      clock_log_mean: M, clock_log_sd: SIGMA,
      w_node_height: 1, w_times_scaling: 1, w_root_height: 0, w_up_down: 1, w_ne_gibbs: 1,
      time_log_scale_bound: D, ud_log_scale_bound: D,
    });
    // indelH=H, wKappa/wRate/wR=1 (indel sampling ON — the SECOND nonzero prior block).
    const args = [serializeHistory(h0), q, pi, INDEL2.lambda, INDEL2.mu, INDEL2.r, SEED, N,
      0, 0, 0.1, 0, H, 1, 1, 1,          // wts,wbs,bound,blPrior,indelH,wKappa,wRate,wR
      0, 0, 0, 0.5,                      // wAlignBranch,wAlignNode,wAlignSubtree,subtreeExp
      0, 2, Infinity, Infinity,          // wPruneGraft,maxRatio,maxSeqLen,maxBranchLen
      0, 4, 1, 0,                        // wReattach,reattachK,pendantSigma,attachBeta
      0, 0, true,                        // wNni,wNnia,realignOnly
      '', '', '',                        // sub,gtr,gy94
      new Uint32Array(0), new Uint32Array(0),
      mode2Json];
    const out = JSON.parse(mod.engine_move_chain!(...args, false, '', '', '', '', '', '', '', '', '', '', '', Infinity, false, 0, false, '', '', '')) as {
      trace: { move_type: number; log_hr: number; accepted: boolean }[];
      final_branch_lengths: [number, number, number][];
      final_node_times: [number, number][] | null;
      final_indel_rates: [number, number, number];
      log_likelihoods: number[];
      log_priors: number[];
    };
    expect(out.trace.length).toBe(N);
    const mtName = (t: number) => (t === 0 ? 'treeScale' : t === 1 ? 'branchSlide' : 'termOperator');
    let maxHR = 0, mtMismatch = 0, accMismatch = 0, nAcc = 0;
    const codeCounts: Record<number, number> = {};
    const perCodeMaxHR: Record<number, number> = {};
    for (let i = 0; i < N; i++) {
      codeCounts[out.trace[i].move_type] = (codeCounts[out.trace[i].move_type] ?? 0) + 1;
      if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
      if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
      if (Number.isFinite(out.trace[i].log_hr) && Number.isFinite(rec[i].logHR)) {
        const d = Math.abs(out.trace[i].log_hr - rec[i].logHR);
        maxHR = Math.max(maxHR, d);
        perCodeMaxHR[out.trace[i].move_type] = Math.max(perCodeMaxHR[out.trace[i].move_type] ?? 0, d);
      } else if (Number.isFinite(out.trace[i].log_hr) !== Number.isFinite(rec[i].logHR)) accMismatch++;
      if (out.trace[i].accepted) nAcc++;
    }
    // eslint-disable-next-line no-console
    console.log(`[Mode2×indel PER-CODE maxHRΔ] ${Object.entries(perCodeMaxHR).map(([c, d]) => `${c}:${(d as number).toExponential(2)}`).join(' ')}`);
    const [lam, mu, r] = out.final_indel_rates;
    const tsRates = result.finalExtra.get('indel.rates')!.value as number[];
    const [tsLam, tsMu, tsR] = tsRates;
    const indelMismatch = (lam !== tsLam ? 1 : 0) + (mu !== tsMu ? 1 : 0) + (r !== tsR ? 1 : 0);
    const tsNodeTimes = nodeTimesFromState(result.finalExtra)!;
    let ntMismatch = 0;
    for (const [n, t] of out.final_node_times!) if (tsNodeTimes.get(n) !== t) ntMismatch++;
    // eslint-disable-next-line no-console
    console.log(`[Mode2×indel cross-block] N=${N} accepted=${nAcc} codes=${JSON.stringify(codeCounts)} mtMismatch=${mtMismatch} accMismatch=${accMismatch} maxHRΔ=${maxHR.toExponential(2)} indelMismatch=${indelMismatch} ntMismatch=${ntMismatch} tsIndel=[${tsLam.toFixed(5)},${tsMu.toFixed(5)},${tsR.toFixed(5)}]`);
    assertSeriesParity(out.log_likelihoods, out.log_priors, result, 'Mode2×indel cross-block');
    expect(mtMismatch).toBe(0);
    expect(accMismatch).toBe(0);
    expect(maxHR).toBe(0);           // per-move accept logHR bit-identical (CROSS-BLOCK: indel ⊕ mode2)
    expect(indelMismatch).toBe(0);   // final sampled indel rates bit-identical
    expect(ntMismatch).toBe(0);      // final node ages bit-identical
    expect(nAcc).toBeGreaterThan(0);
    // non-vacuity: the indel rates moved off the fixed start.
    expect(Math.abs(tsLam - INDEL2.lambda) + Math.abs(tsMu - INDEL2.mu) + Math.abs(tsR - INDEL2.r)).toBeGreaterThan(1e-9);
  });
});

// ============================================================================
// §29 (Mode-2 × bl-prior) — a dated coalescent×strict-clock chain that ALSO carries an iid-Exp
// branch-length prior (`--bl-prior-rate`).  In Mode-2 the branch lengths are DERIVED from node ages ×
// clock rates, so every dated move (nodeHeightSlide/timesScaling/upDown) CHANGES the derived lengths ⇒
// `exponentialBranchLengthPrior` (which reads `history.branchLength`) changes, and its contribution to the
// accept must track the NEW derived lengths.  Regression guard for a stale-bl bug: the engine's
// `param_prior_resident` baked `log_bl_prior` on the PRE-move history and reused it for both cur AND new,
// so the bl-prior delta was 0 (stale) where TS's flat `sumPrior` sees the fresh derived lengths.  CLI
// registration order puts `exponentialBranchLength` (1159) BEFORE the dated tree-prior/clock (1188+), so
// priorTerms = [exponentialBranchLengthPrior, coalescent, strictClock, moves].  Expects maxHRΔ = 0.00e+0.
// ============================================================================
describe('§29 (Mode-2 × bl-prior) — dated coalescent×strict-clock + exponential bl-prior == runMCMC (fresh derived-bl prior)', () => {
  const mod = getWasmModuleSync() as unknown as { engine_move_chain?: (...a: unknown[]) => string } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const SEED = 515151, N = 60, NE0 = 1.0, M = 0.2, SIGMA = 0.5, D = 0.7, NE_RATE = 1.0, BL_RATE = 10;
  const INDEL2: TKF92IndelParams = { lambda: 0.08, mu: 0.11, r: 0.37 };
  const alphabet: Alphabet = ['0', '1'];
  const mapping = createDummyAlphabetMapping(alphabet);
  const rm = new DenseRateMatrix(mapping);
  rm.setRate(0, 1, 0.5); rm.setRate(1, 0, 0.5); rm.setNegativeDiagonal();

  test('dated chain + bl-prior matches runMCMC (derived-bl prior fresh at each dated move; node ages + bl bit-identical)', async () => {
    const h0: History = parseTreeAndMSA(
      '((A:0.1,B:0.1)P:0.1,C:0.1)R;',
      new Map<string, string>([['A', '01'], ['B', '01'], ['C', '01'], ['P', '**'], ['R', '**']]),
      alphabet,
    ).history;
    const id = (name: string): number => h0.nodeName.nameToNode.get(name)!;
    const P = id('P'), R = id('R');
    const shared = Math.exp(M);
    const nodeTimes = new Map<number, number>([...h0.nodeName.nodeToName.keys()].map(n => [n, n === P ? 0.3 : n === R ? 1.0 : 0]));
    const clockRates = new Map([...h0.tree].map(bk => [bk, shared] as const));
    const slots = new Map<string, StateSlot>([
      ['tree.nodeTimes', nodeTimesStateSlot(nodeTimes)],
      ['tree.clockRates', clockRatesStateSlot(clockRates)],
      ['tree.root', rootStateSlot(R)],
      ['coalescent.Ne', { kind: 'RealArray', value: [NE0] }],
    ]);
    const moves: LogTargetTerm = {
      name: 'm2moves', stateSchema: [], requiredConstraints: {}, logProb: () => 0,
      operators: [nodeHeightSlideOp(), timesScalingOp({ logScaleBound: D }), upDownOp({ logScaleBound: D, strict: true })],
      sampleInitial: () => new Map<string, StateSlot>(),
    };
    const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
    const result = await runMCMC(h0, {
      seed: SEED, numIterations: N, params: { sub: rm, indel: INDEL2 },
      betaPower: 1, bandWidth: Infinity, thinning: 1, burnIn: 0, skipSampledHistoriesStorage: true,
      moveWeights: {
        treeScale: 0, branchSlide: 0, alignSubtree: 0, alignBranch: 0, alignNode: 0, pruneGraft: 0,
        pruneGraftAlign: 0, nni: 0, nniAlign: 0, reattachMtm: 0, sliceBranch: 0, slideNode: 0,
      } as Record<string, number>,
      resumeExtra: slots,
      // CLI order: the branch-length prior is registered BEFORE the dated tree-prior + clock terms.
      priorTerms: [exponentialBranchLengthPrior(BL_RATE), constantCoalescentTerm({ neHyperRate: NE_RATE }), strictClockTerm({ logMean: M, logSd: SIGMA }), moves],
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      onProposal: (_a: any, _b: any, _iter: number, moveType: string, accepted: boolean, _c: any, _d: any, logHR?: number) => {
        rec.push({ moveType, logHR: logHR ?? -Infinity, accepted });
      },
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
    } as any);
    expect(rec.length).toBe(N);
    const { q, pi } = qFlatAndPi(rm);
    const ntArr = [...nodeTimes.entries()].map(([n, t]) => [n, t]);
    const crArr = [...clockRates.entries()].map(([bk, r]) => { const [lo, hi] = parseBranch(bk); return [lo, hi, r]; });
    const mode2Json = JSON.stringify({
      root: R, node_times: ntArr, clock_rates: crArr, ne: NE0, sample_ne: true, ne_hyper_rate: NE_RATE,
      clock_log_mean: M, clock_log_sd: SIGMA,
      w_node_height: 1, w_times_scaling: 1, w_root_height: 0, w_up_down: 1, w_ne_gibbs: 1,
      time_log_scale_bound: D, ud_log_scale_bound: D,
    });
    // blPrior=BL_RATE (the iid-Exp branch-length prior ON — the stale-bl regression lever).
    const args = [serializeHistory(h0), q, pi, INDEL2.lambda, INDEL2.mu, INDEL2.r, SEED, N,
      0, 0, 0.1, BL_RATE, 0, 0, 0, 0,    // wts,wbs,bound,blPrior,indelH,wKappa,wRate,wR
      0, 0, 0, 0.5,                      // wAlignBranch,wAlignNode,wAlignSubtree,subtreeExp
      0, 2, Infinity, Infinity,          // wPruneGraft,maxRatio,maxSeqLen,maxBranchLen
      0, 4, 1, 0,                        // wReattach,reattachK,pendantSigma,attachBeta
      0, 0, true,                        // wNni,wNnia,realignOnly
      '', '', '',                        // sub,gtr,gy94
      new Uint32Array(0), new Uint32Array(0),
      mode2Json];
    const out = JSON.parse(mod.engine_move_chain!(...args, false, '', '', '', '', '', '', '', '', '', '', '', Infinity, false, 0, false, '', '', '')) as {
      trace: { move_type: number; log_hr: number; accepted: boolean }[];
      final_branch_lengths: [number, number, number][];
      final_node_times: [number, number][] | null;
    };
    expect(out.trace.length).toBe(N);
    const mtName = (t: number) => (t === 0 ? 'treeScale' : t === 1 ? 'branchSlide' : 'termOperator');
    let maxHR = 0, mtMismatch = 0, accMismatch = 0, nAcc = 0;
    const codeCounts: Record<number, number> = {};
    for (let i = 0; i < N; i++) {
      codeCounts[out.trace[i].move_type] = (codeCounts[out.trace[i].move_type] ?? 0) + 1;
      if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
      if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
      if (Number.isFinite(out.trace[i].log_hr) && Number.isFinite(rec[i].logHR)) maxHR = Math.max(maxHR, Math.abs(out.trace[i].log_hr - rec[i].logHR));
      else if (Number.isFinite(out.trace[i].log_hr) !== Number.isFinite(rec[i].logHR)) accMismatch++;
      if (out.trace[i].accepted) nAcc++;
    }
    const tsNodeTimes = nodeTimesFromState(result.finalExtra)!;
    let ntMismatch = 0;
    for (const [n, t] of out.final_node_times!) if (tsNodeTimes.get(n) !== t) ntMismatch++;
    let blMismatch = 0;
    for (const [lo, hi, len] of out.final_branch_lengths) {
      if (result.finalHistory.branchLength.get(makeBranchKey(lo, hi)) !== len) blMismatch++;
    }
    // eslint-disable-next-line no-console
    console.log(`[Mode2×bl-prior] N=${N} accepted=${nAcc} codes=${JSON.stringify(codeCounts)} mtMismatch=${mtMismatch} accMismatch=${accMismatch} maxHRΔ=${maxHR.toExponential(2)} ntMismatch=${ntMismatch} blMismatch=${blMismatch}`);
    expect(mtMismatch).toBe(0);
    expect(accMismatch).toBe(0);
    expect(maxHR).toBe(0);           // dated-move accept bit-identical (bl-prior fresh on derived lengths)
    expect(ntMismatch).toBe(0);      // final node ages bit-identical
    expect(blMismatch).toBe(0);      // final derived branch lengths bit-identical
    expect(nAcc).toBeGreaterThan(0);
  });
});

// ============================================================================
// §29 (Mode-2 × fixture matrix) — the same dated coalescent×strict-clock chain as the foundation gate,
// but over the 4/6/8-taxon × DNA/protein CASES fixtures (per the review-gate discipline).  The dated
// moves are topology/alphabet-agnostic, so this exercises the SAME engine paths with multi-candidate
// nodeHeightSlide (>1 internal node), the protein alphabet (A=20), gapped alignments, and larger trees.
// Node ages are assigned ultrametrically (leaf=0, internal = max(child)+GAP ⇒ t_parent > t_child valid);
// clock rates strict (all = exp(M)).  betaPower:1 (full likelihood).
// ============================================================================
describe('§29 (Mode-2 × fixture matrix) — dated coalescent×strict-clock chain over 4/6/8-taxon × DNA/protein == runMCMC', () => {
  const mod = getWasmModuleSync() as unknown as { engine_move_chain?: (...a: unknown[]) => string } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const SEED = 515151, N = 40, NE0 = 1.0, M = 0.15, SIGMA = 0.6, D = 0.6, NE_RATE = 1.0, GAP = 0.3;
  // Ultrametric node ages + strict (uniform) clock rates for a fixed-topology history.
  function datedSlots(h: History): { root: number; times: Map<number, number>; rates: Map<import('../tree').BranchKey, number> } {
    const root = canonicalRoot(h.tree);
    const shared = Math.exp(M);
    const times = new Map<number, number>();
    const assign = (n: number): number => {
      const cached = times.get(n);
      if (cached !== undefined) return cached;
      if (degree(n, h.tree) <= 1) { times.set(n, 0); return 0; }
      let mx = 0;
      for (const c of Children(n, h.tree, root)) mx = Math.max(mx, assign(c));
      const t = mx + GAP; times.set(n, t); return t;
    };
    assign(root);
    for (const n of GetTreeNodes(h.tree)) if (!times.has(n)) times.set(n, 0);
    const rates = new Map([...h.tree].map(bk => [bk, shared] as const));
    return { root, times, rates };
  }

  for (const cse of CASES) {
    test(`${cse.name}: dated combined chain matches runMCMC (final ages/rates/Ne + branch lengths bit-identical)`, async () => {
      const h0 = cse.hist();
      const rm = cse.rm();
      const { root, times, rates } = datedSlots(h0);
      // nodeHeightSlide needs a non-root internal node to be a non-vacuous mover.
      const nInternal = [...GetTreeNodes(h0.tree)].filter(n => n !== root && degree(n, h0.tree) > 1).length;
      const slots = new Map<string, StateSlot>([
        ['tree.nodeTimes', nodeTimesStateSlot(times)],
        ['tree.clockRates', clockRatesStateSlot(rates)],
        ['tree.root', rootStateSlot(root)],
        ['coalescent.Ne', { kind: 'RealArray', value: [NE0] }],
      ]);
      const moves: LogTargetTerm = {
        name: 'm2moves', stateSchema: [], requiredConstraints: {}, logProb: () => 0,
        operators: [nodeHeightSlideOp(), timesScalingOp({ logScaleBound: D }), upDownOp({ logScaleBound: D, strict: true })],
        sampleInitial: () => new Map<string, StateSlot>(),
      };
      const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
      const result = await runMCMC(h0, {
        seed: SEED, numIterations: N, params: { sub: rm, indel: INDEL },
        betaPower: 1, bandWidth: Infinity, thinning: 1, burnIn: 0, skipSampledHistoriesStorage: true,
        moveWeights: {
          treeScale: 0, branchSlide: 0, alignSubtree: 0, alignBranch: 0, alignNode: 0, pruneGraft: 0,
          pruneGraftAlign: 0, nni: 0, nniAlign: 0, reattachMtm: 0, sliceBranch: 0, slideNode: 0,
        } as Record<string, number>,
        resumeExtra: slots,
        priorTerms: [constantCoalescentTerm({ neHyperRate: NE_RATE }), strictClockTerm({ logMean: M, logSd: SIGMA }), moves],
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        onProposal: (_a: any, _b: any, _iter: number, moveType: string, accepted: boolean, _c: any, _d: any, logHR?: number) => {
          rec.push({ moveType, logHR: logHR ?? -Infinity, accepted });
        },
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
      } as any);
      expect(rec.length).toBe(N);

      const { q, pi } = qFlatAndPi(rm);
      const ntArr = [...times.entries()].map(([n, t]) => [n, t]);
      const crArr = [...rates.entries()].map(([bk, r]) => { const [lo, hi] = parseBranch(bk); return [lo, hi, r]; });
      const mode2Json = JSON.stringify({
        root, node_times: ntArr, clock_rates: crArr, ne: NE0, sample_ne: true, ne_hyper_rate: NE_RATE,
        clock_log_mean: M, clock_log_sd: SIGMA,
        w_node_height: 1, w_times_scaling: 1, w_root_height: 0, w_up_down: 1, w_ne_gibbs: 1,
        time_log_scale_bound: D, ud_log_scale_bound: D,
      });
      const args = [serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N,
        0, 0, 0.1, 0, 0, 0, 0, 0, 0, 0, 0, 0.5, 0, 2, Infinity, Infinity, 0, 4, 1, 0, 0, 0, true, '', '', '',
        new Uint32Array(0), new Uint32Array(0), mode2Json];
      const out = JSON.parse(mod.engine_move_chain!(...args, false, '', '', '', '', '', '', '', '', '', '', '', Infinity, false, 0, false, '', '', '')) as {
        trace: { move_type: number; log_hr: number; accepted: boolean }[];
        final_branch_lengths: [number, number, number][];
        final_node_times: [number, number][] | null;
        final_clock_rates: [number, number, number][] | null;
        final_ne: number | null;
      };
      expect(out.trace.length).toBe(N);
      const mtName = (t: number) => (t === 0 ? 'treeScale' : t === 1 ? 'branchSlide' : 'termOperator');
      let maxHR = 0, mtMismatch = 0, accMismatch = 0, nAcc = 0, nNodeHeight = 0;
      for (let i = 0; i < N; i++) {
        if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
        if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
        if (Number.isFinite(out.trace[i].log_hr) && Number.isFinite(rec[i].logHR)) maxHR = Math.max(maxHR, Math.abs(out.trace[i].log_hr - rec[i].logHR));
        else if (Number.isFinite(out.trace[i].log_hr) !== Number.isFinite(rec[i].logHR)) accMismatch++;
        if (out.trace[i].move_type === 19) nNodeHeight++;
        if (out.trace[i].accepted) nAcc++;
      }
      const tsNodeTimes = nodeTimesFromState(result.finalExtra)!;
      const tsClockRates = clockRatesFromState(result.finalExtra)!;
      const tsNe = (result.finalExtra.get('coalescent.Ne') as { value: number[] }).value[0];
      let ntMismatch = 0;
      for (const [n, t] of out.final_node_times!) if (tsNodeTimes.get(n) !== t) ntMismatch++;
      let crMismatch = 0;
      for (const [lo, hi, r] of out.final_clock_rates!) if (tsClockRates.get(makeBranchKey(lo, hi)) !== r) crMismatch++;
      const neMismatch = out.final_ne !== tsNe ? 1 : 0;
      let blMismatch = 0;
      for (const [lo, hi, len] of out.final_branch_lengths) {
        if (result.finalHistory.branchLength.get(makeBranchKey(lo, hi)) !== len) blMismatch++;
      }
      // eslint-disable-next-line no-console
      console.log(`[Mode2 matrix ${cse.name}] N=${N} internal=${nInternal} accepted=${nAcc} nodeHeight=${nNodeHeight} mtMismatch=${mtMismatch} accMismatch=${accMismatch} maxHRΔ=${maxHR.toExponential(2)} ntMismatch=${ntMismatch} crMismatch=${crMismatch} neMismatch=${neMismatch} blMismatch=${blMismatch}`);
      expect(mtMismatch).toBe(0);
      expect(accMismatch).toBe(0);
      expect(maxHR).toBeLessThan(1e-9);
      expect(ntMismatch).toBe(0);
      expect(crMismatch).toBe(0);
      expect(neMismatch).toBe(0);
      expect(blMismatch).toBe(0);
      expect(nAcc).toBeGreaterThan(0);
    });
  }
});

// ============================================================================
// §29 (Mode-2 × UCLN relaxed clock) — the per-branch (uncorrelated lognormal) clock: the clock prior
// SUMS per-branch lognormal(ρ_n, M, σ) (ascending BranchKey), the up-down uses κ↓=nRates (not the strict
// κ↓=1), and clockRateSlide / clockRateSwap sample the per-branch rates.  Same dated coalescent×clock
// chain vs runMCMC over the 4/6/8-taxon × DNA/protein CASES fixtures.  betaPower:1.
// ============================================================================
describe('§29 (Mode-2 × UCLN) — dated coalescent×UCLN-clock chain (nodeHeight/timesScaling/rootHeight/upDown/clockRateSlide/Swap/neGibbs) == runMCMC', () => {
  const mod = getWasmModuleSync() as unknown as { engine_move_chain?: (...a: unknown[]) => string } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const SEED = 717171, N = 50, NE0 = 1.0, M = 0.15, SIGMA = 0.6, D = 0.5, NE_RATE = 1.0, GAP = 0.3;
  function datedSlots(h: History): { root: number; times: Map<number, number>; rates: Map<import('../tree').BranchKey, number> } {
    const root = canonicalRoot(h.tree);
    const shared = Math.exp(M);
    const times = new Map<number, number>();
    const assign = (n: number): number => {
      const cached = times.get(n);
      if (cached !== undefined) return cached;
      if (degree(n, h.tree) <= 1) { times.set(n, 0); return 0; }
      let mx = 0;
      for (const c of Children(n, h.tree, root)) mx = Math.max(mx, assign(c));
      const t = mx + GAP; times.set(n, t); return t;
    };
    assign(root);
    for (const n of GetTreeNodes(h.tree)) if (!times.has(n)) times.set(n, 0);
    const rates = new Map([...h.tree].map(bk => [bk, shared] as const));
    return { root, times, rates };
  }

  for (const cse of CASES) {
    test(`${cse.name}: dated UCLN chain matches runMCMC (final ages/rates/Ne + branch lengths bit-identical)`, async () => {
      const h0 = cse.hist();
      const rm = cse.rm();
      const { root, times, rates } = datedSlots(h0);
      const slots = new Map<string, StateSlot>([
        ['tree.nodeTimes', nodeTimesStateSlot(times)],
        ['tree.clockRates', clockRatesStateSlot(rates)],
        ['tree.root', rootStateSlot(root)],
        ['coalescent.Ne', { kind: 'RealArray', value: [NE0] }],
      ]);
      const timeMoves: LogTargetTerm = {
        name: 'timeMoves', stateSchema: [], requiredConstraints: {}, logProb: () => 0,
        operators: [nodeHeightSlideOp(), timesScalingOp({ logScaleBound: D }), rootHeightSlideOp({ logScaleBound: D })],
        sampleInitial: () => new Map<string, StateSlot>(),
      };
      const rateMoves: LogTargetTerm = {
        name: 'rateMoves', stateSchema: [], requiredConstraints: {}, logProb: () => 0,
        operators: [upDownOp({ logScaleBound: D, strict: false }), clockRateSlideOp({ logScaleBound: D }), clockRateSwapOp()],
        sampleInitial: () => new Map<string, StateSlot>(),
      };
      const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
      const result = await runMCMC(h0, {
        seed: SEED, numIterations: N, params: { sub: rm, indel: INDEL },
        betaPower: 1, bandWidth: Infinity, thinning: 1, burnIn: 0, skipSampledHistoriesStorage: true,
        moveWeights: {
          treeScale: 0, branchSlide: 0, alignSubtree: 0, alignBranch: 0, alignNode: 0, pruneGraft: 0,
          pruneGraftAlign: 0, nni: 0, nniAlign: 0, reattachMtm: 0, sliceBranch: 0, slideNode: 0,
        } as Record<string, number>,
        resumeExtra: slots,
        priorTerms: [constantCoalescentTerm({ neHyperRate: NE_RATE }), uclnClockTerm({ logMean: M, logSd: SIGMA }), timeMoves, rateMoves],
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        onProposal: (_a: any, _b: any, _iter: number, moveType: string, accepted: boolean, _c: any, _d: any, logHR?: number) => {
          rec.push({ moveType, logHR: logHR ?? -Infinity, accepted });
        },
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
      } as any);
      expect(rec.length).toBe(N);

      const { q, pi } = qFlatAndPi(rm);
      const ntArr = [...times.entries()].map(([n, t]) => [n, t]);
      const crArr = [...rates.entries()].map(([bk, r]) => { const [lo, hi] = parseBranch(bk); return [lo, hi, r]; });
      const mode2Json = JSON.stringify({
        root, node_times: ntArr, clock_rates: crArr, ne: NE0, sample_ne: true, ne_hyper_rate: NE_RATE,
        clock_log_mean: M, clock_log_sd: SIGMA,
        w_node_height: 1, w_times_scaling: 1, w_root_height: 1, w_up_down: 1, w_ne_gibbs: 1,
        time_log_scale_bound: D, ud_log_scale_bound: D,
        ucln: true, clock_rate_log_scale_bound: D, w_clock_rate_slide: 1, w_clock_rate_swap: 1,
      });
      const args = [serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N,
        0, 0, 0.1, 0, 0, 0, 0, 0, 0, 0, 0, 0.5, 0, 2, Infinity, Infinity, 0, 4, 1, 0, 0, 0, true, '', '', '',
        new Uint32Array(0), new Uint32Array(0), mode2Json];
      const out = JSON.parse(mod.engine_move_chain!(...args, false, '', '', '', '', '', '', '', '', '', '', '', Infinity, false, 0, false, '', '', '')) as {
        trace: { move_type: number; log_hr: number; accepted: boolean }[];
        final_branch_lengths: [number, number, number][];
        final_node_times: [number, number][] | null;
        final_clock_rates: [number, number, number][] | null;
        final_ne: number | null;
      };
      expect(out.trace.length).toBe(N);
      const mtName = (t: number) => (t === 0 ? 'treeScale' : t === 1 ? 'branchSlide' : 'termOperator');
      let maxHR = 0, mtMismatch = 0, accMismatch = 0, nAcc = 0;
      const codeCounts: Record<number, number> = {};
      for (let i = 0; i < N; i++) {
        codeCounts[out.trace[i].move_type] = (codeCounts[out.trace[i].move_type] ?? 0) + 1;
        if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
        if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
        if (Number.isFinite(out.trace[i].log_hr) && Number.isFinite(rec[i].logHR)) maxHR = Math.max(maxHR, Math.abs(out.trace[i].log_hr - rec[i].logHR));
        else if (Number.isFinite(out.trace[i].log_hr) !== Number.isFinite(rec[i].logHR)) accMismatch++;
        if (out.trace[i].accepted) nAcc++;
      }
      const tsNodeTimes = nodeTimesFromState(result.finalExtra)!;
      const tsClockRates = clockRatesFromState(result.finalExtra)!;
      const tsNe = (result.finalExtra.get('coalescent.Ne') as { value: number[] }).value[0];
      let ntMismatch = 0;
      for (const [n, t] of out.final_node_times!) if (tsNodeTimes.get(n) !== t) ntMismatch++;
      let crMismatch = 0, crVaried = 0;
      const rateVals = new Set<number>();
      for (const [lo, hi, r] of out.final_clock_rates!) { if (tsClockRates.get(makeBranchKey(lo, hi)) !== r) crMismatch++; rateVals.add(r); }
      crVaried = rateVals.size; // UCLN should DIVERGE the rates (non-vacuous) — >1 distinct value
      const neMismatch = out.final_ne !== tsNe ? 1 : 0;
      let blMismatch = 0;
      for (const [lo, hi, len] of out.final_branch_lengths) {
        if (result.finalHistory.branchLength.get(makeBranchKey(lo, hi)) !== len) blMismatch++;
      }
      // eslint-disable-next-line no-console
      console.log(`[Mode2 UCLN ${cse.name}] N=${N} accepted=${nAcc} codes=${JSON.stringify(codeCounts)} mtMismatch=${mtMismatch} accMismatch=${accMismatch} maxHRΔ=${maxHR.toExponential(2)} ntMismatch=${ntMismatch} crMismatch=${crMismatch} distinctRates=${crVaried} neMismatch=${neMismatch} blMismatch=${blMismatch}`);
      expect(mtMismatch).toBe(0);
      expect(accMismatch).toBe(0);
      expect(maxHR).toBeLessThan(1e-9);
      expect(ntMismatch).toBe(0);
      expect(crMismatch).toBe(0);
      expect(neMismatch).toBe(0);
      expect(blMismatch).toBe(0);
      expect(nAcc).toBeGreaterThan(0);
      expect(crVaried).toBeGreaterThan(1); // the per-branch rates actually diverged (UCLN non-vacuous)
    });
  }
});

// ============================================================================
// §29 (Mode-2 × dated-topology timeValidSlide / timeValidSlideMtm) — Inc 16.  The DATED branch of
// reattachMTMProposal (\secref{timevalidspr}): prune a canonical degree-3 internal node j, enumerate
// the TIME-VALID target edges B_valid(τ) (endpoint ages bracket the pruned age t_x), K age+rate tries
// via the DATED wrapper (t_m uniform in the valid window + ρ_mn/ρ_mx drawn from the UCLN marginal),
// MTM-select ∝ W, and the reverse-reachability guard ((i,k) ∈ B_valid(τ'')).  timeValidSlideMtm =
// K=pendantTries, reach=slideReach; timeValidSlide = K=1, reach=∞.  Both share reattachAttach ('uniform'
// count-ratio, or 'likelihood' β carried-CLV importance selection).  These are the FIRST Mode-2
// topology moves — the chain also runs the proven UCLN node-time/clock-rate/Ne moves (the exact config
// of the §29 UCLN gate above), so an mtMismatch would flag either the new move OR its interleaving with
// the shared dated moves.  betaPower:1; N=120 (>99; confirms no spurious adaptation crept into the mix).
// ============================================================================
// §89A AUDIT-FIX — GY94 (factor-override sub) × Mode-2 timeValidSlideMtm.  The dated topology mover
// time_valid_slide_move scored its realign PROPOSAL (SplitAndAlign + log_split_and_align_prob) and its
// dated attach (score_dated_edge_exact) at the resident `q` — the ω-FOLDED GY94 generator — where TS scores
// the proposal emission at BASE params.sub ([[align-proposal-base-vs-current-sub]]; a factor-override's ω is
// NOT folded into the proposal).  The Mode-1 movers thread prop_q (=base for gy94); the DATED mover did not
// (#89A2a).  Fix: thread scorer_q/scorer_pi (= prop_q) into time_valid_slide_move's scorer positions.  A
// gy94 + dated coalescent×UCLN + timeValidSlideMtm chain vs runMCMC — nats pre-fix, 0.00e+0 after.
describe('§89A audit-fix — GY94 × Mode-2 timeValidSlideMtm == runMCMC (dated-topology proposal uses base sub)', () => {
  const mod = getWasmModuleSync() as unknown as { engine_move_chain?: (...a: unknown[]) => string } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const SEED = 171717, N = 120, NE0 = 1.0, M = 0.15, SIGMA = 0.6, D = 0.5, NE_RATE = 1.0, GAP = 0.3, STAR = 2;
  function datedSlots(h: History): { root: number; times: Map<number, number>; rates: Map<import('../tree').BranchKey, number> } {
    const root = canonicalRoot(h.tree);
    const shared = Math.exp(M);
    const times = new Map<number, number>();
    const assign = (n: number): number => {
      const cached = times.get(n);
      if (cached !== undefined) return cached;
      if (degree(n, h.tree) <= 1) { times.set(n, 0); return 0; }
      let mx = 0;
      for (const c of Children(n, h.tree, root)) mx = Math.max(mx, assign(c));
      const t = mx + GAP; times.set(n, t); return t;
    };
    assign(root);
    for (const n of GetTreeNodes(h.tree)) if (!times.has(n)) times.set(n, 0);
    const rates = new Map([...h.tree].map(bk => [bk, shared] as const));
    return { root, times, rates };
  }
  for (const cse of GY94_CASES) {
    test(`${cse.name}: GY94 + dated UCLN + timeValidSlideMtm chain matches runMCMC (final ω/κ + ages/rates + MSA bit-identical)`, async () => {
      const h0 = cse.hist();
      const Q0 = buildGY94RateMatrix(GY94_INIT_OMEGA, GY94_INIT_KAPPA, GY94_FREQS, true);
      const base: TKF92Params = { sub: Q0, indel: INDEL };
      const { root, times, rates } = datedSlots(h0);
      const slots = new Map<string, StateSlot>([
        ['tree.nodeTimes', nodeTimesStateSlot(times)],
        ['tree.clockRates', clockRatesStateSlot(rates)],
        ['tree.root', rootStateSlot(root)],
        ['coalescent.Ne', { kind: 'RealArray', value: [NE0] }],
      ]);
      const timeMoves: LogTargetTerm = {
        name: 'timeMoves', stateSchema: [], requiredConstraints: {}, logProb: () => 0,
        operators: [nodeHeightSlideOp(), timesScalingOp({ logScaleBound: D }), rootHeightSlideOp({ logScaleBound: D })],
        sampleInitial: () => new Map<string, StateSlot>(),
      };
      const rateMoves: LogTargetTerm = {
        name: 'rateMoves', stateSchema: [], requiredConstraints: {}, logProb: () => 0,
        operators: [upDownOp({ logScaleBound: D, strict: false }), clockRateSlideOp({ logScaleBound: D }), clockRateSwapOp()],
        sampleInitial: () => new Map<string, StateSlot>(),
      };
      const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
      const result = await runMCMC(h0, {
        seed: SEED, numIterations: N, params: base,
        betaPower: 1, bandWidth: Infinity, thinning: 1, burnIn: 0, skipSampledHistoriesStorage: true,
        moveWeights: {
          treeScale: 0, branchSlide: 0, alignSubtree: 0, alignBranch: 0, alignNode: 0, pruneGraft: 0,
          pruneGraftAlign: 0, nni: 0, nniAlign: 0, reattachMtm: 0, sliceBranch: 0, slideNode: 0,
          timeValidSlideMtm: STAR,
        } as Record<string, number>,
        slideReach: Infinity, pendantTries: 2,
        resumeExtra: slots,
        // CLI order: substitution OWNER (gy94) before the dated tree-prior (coalescent) + UCLN clock.
        priorTerms: [gy94Term(true), constantCoalescentTerm({ neHyperRate: NE_RATE }), uclnClockTerm({ logMean: M, logSd: SIGMA }), timeMoves, rateMoves],
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        onProposal: (_a: any, _b: any, _i: number, mt: string, acc: boolean, _c: any, _d: any, logHR?: number) => { rec.push({ moveType: mt, logHR: logHR ?? -Infinity, accepted: acc }); },
      } as any);
      expect(rec.length).toBe(N);
      const { q, pi } = qFlatAndPi(Q0);
      const ntArr = [...times.entries()].map(([n, t]) => [n, t]);
      const crArr = [...rates.entries()].map(([bk, r]) => { const [lo, hi] = parseBranch(bk); return [lo, hi, r]; });
      const mode2Json = JSON.stringify({
        root, node_times: ntArr, clock_rates: crArr, ne: NE0, sample_ne: true, ne_hyper_rate: NE_RATE,
        clock_log_mean: M, clock_log_sd: SIGMA,
        w_node_height: 1, w_times_scaling: 1, w_root_height: 1, w_up_down: 1, w_ne_gibbs: 1,
        time_log_scale_bound: D, ud_log_scale_bound: D,
        ucln: true, clock_rate_log_scale_bound: D, w_clock_rate_slide: 1, w_clock_rate_swap: 1,
        w_time_valid_slide_mtm: STAR, w_time_valid_slide: 0, pendant_tries: 2,
      });
      const out = JSON.parse(mod.engine_move_chain!(serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N,
        0, 0, 0.1, 0, 0, 0, 0, 0, 0, 0, 0, 0.5, 0, 2, Infinity, Infinity, 0, 4, 1, 0, 0, 0, true,
        '', '', gy94ModelJsonFor(true), new Uint32Array(0), new Uint32Array(0), mode2Json, false, '', '', '', '', '', '', '', '', '', '', '', Infinity, false, 0, false, '', '', '')) as {
        trace: { move_type: number; log_hr: number; accepted: boolean }[];
        final_branch_lengths: [number, number, number][];
        final_node_times: [number, number][] | null;
        final_clock_rates: [number, number, number][] | null;
        final_gy94: [number, number] | null;
      };
      const mtName = (t: number) => (t === 54 ? 'timeValidSlideMtm' : 'termOperator');
      let maxHR = 0, mtMismatch = 0, accMismatch = 0, nTvs = 0, nTvsAcc = 0;
      for (let i = 0; i < N; i++) {
        if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
        if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
        if (Number.isFinite(out.trace[i].log_hr) && Number.isFinite(rec[i].logHR)) maxHR = Math.max(maxHR, Math.abs(out.trace[i].log_hr - rec[i].logHR));
        else if (Number.isFinite(out.trace[i].log_hr) !== Number.isFinite(rec[i].logHR)) accMismatch++;
        if (out.trace[i].move_type === 54) { nTvs++; if (out.trace[i].accepted) nTvsAcc++; }
      }
      const tsNodeTimes = nodeTimesFromState(result.finalExtra)!;
      const tsClockRates = clockRatesFromState(result.finalExtra)!;
      const tsOmega = (result.finalExtra.get('codon.omega')!.value as number[])[0];
      let ntMismatch = 0; for (const [n, t] of out.final_node_times!) if (tsNodeTimes.get(n) !== t) ntMismatch++;
      let crMismatch = 0; for (const [lo, hi, r] of out.final_clock_rates!) if (tsClockRates.get(makeBranchKey(lo, hi)) !== r) crMismatch++;
      const maxOmega = Math.abs(out.final_gy94![0] - tsOmega);
      let blMismatch = 0;
      const engBL = new Map(out.final_branch_lengths.map(([a, b, l]) => [makeBranchKey(a, b), l]));
      for (const bk of result.finalHistory.tree) { const [a, b] = parseBranch(bk); const e = engBL.get(makeBranchKey(a, b)); if (e !== result.finalHistory.branchLength.get(bk)) blMismatch++; }
      const tsBK = new Set([...result.finalHistory.tree]);
      let topoMismatch = tsBK.size !== engBL.size ? 1 : 0;
      for (const bk of engBL.keys()) if (!tsBK.has(bk)) topoMismatch++;
      // eslint-disable-next-line no-console
      console.log(`[gy94×tvs ${cse.name}] N=${N} tvs=${nTvs}/${nTvsAcc} mtMis=${mtMismatch} accMis=${accMismatch} maxHRΔ=${maxHR.toExponential(2)} maxΩΔ=${maxOmega.toExponential(2)} ntMis=${ntMismatch} crMis=${crMismatch} blMis=${blMismatch} topoMis=${topoMismatch}`);
      expect(mtMismatch).toBe(0);
      expect(accMismatch).toBe(0);
      expect(maxHR).toBe(0);      // dated-topology proposal now scored at BASE sub (prop_q), matching TS
      expect(ntMismatch).toBe(0);
      expect(crMismatch).toBe(0);
      expect(maxOmega).toBe(0);
      expect(blMismatch).toBe(0);
      expect(topoMismatch).toBe(0);
      expect(nTvs).toBeGreaterThan(0);
    });
  }
});

describe('§29 (Mode-2 × timeValidSlide/-Mtm) — dated-topology slide over UCLN chain vs runMCMC (uniform + likelihood attach, K=1/2/3, reach ∞/finite)', () => {
  const mod = getWasmModuleSync() as unknown as { engine_move_chain?: (...a: unknown[]) => string } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const SEED = 828282, N = 120, NE0 = 1.0, M = 0.15, SIGMA = 0.6, D = 0.5, NE_RATE = 1.0, GAP = 0.3, STAR = 2, BL_RATE = 10;
  function datedSlots(h: History): { root: number; times: Map<number, number>; rates: Map<import('../tree').BranchKey, number> } {
    const root = canonicalRoot(h.tree);
    const shared = Math.exp(M);
    const times = new Map<number, number>();
    const assign = (n: number): number => {
      const cached = times.get(n);
      if (cached !== undefined) return cached;
      if (degree(n, h.tree) <= 1) { times.set(n, 0); return 0; }
      let mx = 0;
      for (const c of Children(n, h.tree, root)) mx = Math.max(mx, assign(c));
      const t = mx + GAP; times.set(n, t); return t;
    };
    assign(root);
    for (const n of GetTreeNodes(h.tree)) if (!times.has(n)) times.set(n, 0);
    const rates = new Map([...h.tree].map(bk => [bk, shared] as const));
    return { root, times, rates };
  }
  // VARIANTS: MTM (K>1) + single-try (K=1), uniform + likelihood attach, ∞ + finite reach.
  const VARIANTS: Array<{ label: string; mtm: boolean; K: number; reach: number; beta: number; bl?: boolean }> = [
    { label: 'timeValidSlideMtm K=2 uniform (reach ∞)', mtm: true, K: 2, reach: Infinity, beta: 0 },
    { label: 'timeValidSlide K=1 uniform (reach ∞)', mtm: false, K: 1, reach: Infinity, beta: 0 },
    { label: 'timeValidSlideMtm K=2 likelihood β=1 (reach ∞)', mtm: true, K: 2, reach: Infinity, beta: 1 },
    { label: 'timeValidSlideMtm K=3 uniform (reach=2 — finite reach filter)', mtm: true, K: 3, reach: 2, beta: 0 },
    // Review-gate additions: likelihood attach × a FINITE-reach-pruned candidate set (the reach-restricted
    // score/selection alignment — distinct from both the reach=∞ likelihood path and the finite-reach uniform
    // path); and timeValidSlide (K=1) × likelihood attach (both production-reachable via reattachAttach:'likelihood').
    { label: 'timeValidSlideMtm K=3 likelihood β=1 (reach=2 — likelihood × finite reach)', mtm: true, K: 3, reach: 2, beta: 1 },
    { label: 'timeValidSlide K=1 likelihood β=1 (reach ∞)', mtm: false, K: 1, reach: Infinity, beta: 1 },
    // bl-prior VARIANT (task #83 stale-bl helper fix): the dated-topology MTM slide + an iid-Exp
    // branch-length prior.  Each MTM candidate (fwd + reverse) carries DIFFERENT derived branch lengths, so
    // `time_valid_slide_move` must fold the bl-prior FRESH on each candidate's own history — a baked
    // pre-move bl-prior would be stale PER CANDIDATE (the helper analogue of the common-dated-slide bug).
    { label: 'timeValidSlideMtm K=2 uniform + bl-prior (fresh per-candidate derived bl)', mtm: true, K: 2, reach: Infinity, beta: 0, bl: true },
    { label: 'timeValidSlideMtm K=3 likelihood β=1 + bl-prior (fresh per-candidate derived bl)', mtm: true, K: 3, reach: Infinity, beta: 1, bl: true },
  ];

  for (const V of VARIANTS) {
    for (const cse of CASES) {
      test(`${cse.name} [${V.label}]: dated slide chain matches runMCMC (final ages/rates/Ne + branch lengths bit-identical)`, async () => {
        const h0 = cse.hist();
        const rm = cse.rm();
        const { root, times, rates } = datedSlots(h0);
        const slots = new Map<string, StateSlot>([
          ['tree.nodeTimes', nodeTimesStateSlot(times)],
          ['tree.clockRates', clockRatesStateSlot(rates)],
          ['tree.root', rootStateSlot(root)],
          ['coalescent.Ne', { kind: 'RealArray', value: [NE0] }],
        ]);
        const timeMoves: LogTargetTerm = {
          name: 'timeMoves', stateSchema: [], requiredConstraints: {}, logProb: () => 0,
          operators: [nodeHeightSlideOp(), timesScalingOp({ logScaleBound: D }), rootHeightSlideOp({ logScaleBound: D })],
          sampleInitial: () => new Map<string, StateSlot>(),
        };
        const rateMoves: LogTargetTerm = {
          name: 'rateMoves', stateSchema: [], requiredConstraints: {}, logProb: () => 0,
          operators: [upDownOp({ logScaleBound: D, strict: false }), clockRateSlideOp({ logScaleBound: D }), clockRateSwapOp()],
          sampleInitial: () => new Map<string, StateSlot>(),
        };
        const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
        const result = await runMCMC(h0, {
          seed: SEED, numIterations: N, params: { sub: rm, indel: INDEL },
          betaPower: 1, bandWidth: Infinity, thinning: 1, burnIn: 0, skipSampledHistoriesStorage: true,
          moveWeights: {
            treeScale: 0, branchSlide: 0, alignSubtree: 0, alignBranch: 0, alignNode: 0, pruneGraft: 0,
            pruneGraftAlign: 0, nni: 0, nniAlign: 0, reattachMtm: 0, sliceBranch: 0, slideNode: 0,
            timeValidSlideMtm: V.mtm ? STAR : 0, timeValidSlide: V.mtm ? 0 : STAR,
          } as Record<string, number>,
          slideReach: V.reach, pendantTries: V.K,
          reattachAttach: V.beta > 0 ? 'likelihood' : 'uniform',
          reattachAttachBeta: V.beta > 0 ? V.beta : undefined,
          resumeExtra: slots,
          // CLI order: exponentialBranchLength (bl) registers BEFORE the dated tree-prior/clock (task #83).
          priorTerms: [...(V.bl ? [exponentialBranchLengthPrior(BL_RATE)] : []), constantCoalescentTerm({ neHyperRate: NE_RATE }), uclnClockTerm({ logMean: M, logSd: SIGMA }), timeMoves, rateMoves],
          // eslint-disable-next-line @typescript-eslint/no-explicit-any
          onProposal: (_a: any, _b: any, _iter: number, moveType: string, accepted: boolean, _c: any, _d: any, logHR?: number) => {
            rec.push({ moveType, logHR: logHR ?? -Infinity, accepted });
          },
          // eslint-disable-next-line @typescript-eslint/no-explicit-any
        } as any);
        expect(rec.length).toBe(N);

        const { q, pi } = qFlatAndPi(rm);
        const ntArr = [...times.entries()].map(([n, t]) => [n, t]);
        const crArr = [...rates.entries()].map(([bk, r]) => { const [lo, hi] = parseBranch(bk); return [lo, hi, r]; });
        const mode2Obj: Record<string, unknown> = {
          root, node_times: ntArr, clock_rates: crArr, ne: NE0, sample_ne: true, ne_hyper_rate: NE_RATE,
          clock_log_mean: M, clock_log_sd: SIGMA,
          w_node_height: 1, w_times_scaling: 1, w_root_height: 1, w_up_down: 1, w_ne_gibbs: 1,
          time_log_scale_bound: D, ud_log_scale_bound: D,
          ucln: true, clock_rate_log_scale_bound: D, w_clock_rate_slide: 1, w_clock_rate_swap: 1,
          w_time_valid_slide_mtm: V.mtm ? STAR : 0, w_time_valid_slide: V.mtm ? 0 : STAR,
          pendant_tries: V.K,
        };
        // JSON can't represent Infinity (→ null → serde f64 error) — OMIT slide_reach for ∞ (serde default = ∞).
        if (Number.isFinite(V.reach)) mode2Obj.slide_reach = V.reach;
        const mode2Json = JSON.stringify(mode2Obj);
        const attachBeta = V.beta;
        // Positional layout (37 args): …, wReattach(25)=0, reattachK(26)=4, pendantSigma(27)=1,
        // attachBeta(28)=V.beta, wNni(29)=0, wNnia(30)=0, realignOnly(31)=true, then the 3 model JSONs.
        const args = [serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N,
          0, 0, 0.1, (V.bl ? BL_RATE : 0), 0, 0, 0, 0, 0, 0, 0, 0.5, 0, 2, Infinity, Infinity, 0, 4, 1, attachBeta, 0, 0, true, '', '', '',
          new Uint32Array(0), new Uint32Array(0), mode2Json];
        const out = JSON.parse(mod.engine_move_chain!(...args, false, '', '', '', '', '', '', '', '', '', '', '', Infinity, false, 0, false, '', '', '')) as {
          trace: { move_type: number; log_hr: number; accepted: boolean }[];
          final_branch_lengths: [number, number, number][];
          final_node_times: [number, number][] | null;
          final_clock_rates: [number, number, number][] | null;
          final_ne: number | null;
          acceptance: { iterations: number; builtin: Record<string, [number, number]>; term_operator: [number, number] };
          log_likelihoods: number[];
          log_priors: number[];
        };
        expect(out.trace.length).toBe(N);
        const mtName = (t: number) => (t === 0 ? 'treeScale' : t === 1 ? 'branchSlide' : t === 54 ? 'timeValidSlideMtm' : t === 55 ? 'timeValidSlide' : 'termOperator');
        const starCode = V.mtm ? 54 : 55, starName = V.mtm ? 'timeValidSlideMtm' : 'timeValidSlide';
        let maxHR = 0, mtMismatch = 0, accMismatch = 0, nAcc = 0, tvSel = 0, tvAcc = 0;
        const codeCounts: Record<number, number> = {};
        for (let i = 0; i < N; i++) {
          codeCounts[out.trace[i].move_type] = (codeCounts[out.trace[i].move_type] ?? 0) + 1;
          if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
          if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
          if (Number.isFinite(out.trace[i].log_hr) && Number.isFinite(rec[i].logHR)) maxHR = Math.max(maxHR, Math.abs(out.trace[i].log_hr - rec[i].logHR));
          else if (Number.isFinite(out.trace[i].log_hr) !== Number.isFinite(rec[i].logHR)) accMismatch++;
          if (out.trace[i].accepted) nAcc++;
          if (out.trace[i].move_type === starCode) { tvSel++; if (out.trace[i].accepted) tvAcc++; }
        }
        const tsNodeTimes = nodeTimesFromState(result.finalExtra)!;
        const tsClockRates = clockRatesFromState(result.finalExtra)!;
        const tsNe = (result.finalExtra.get('coalescent.Ne') as { value: number[] }).value[0];
        let ntMismatch = 0;
        for (const [n, t] of out.final_node_times!) if (tsNodeTimes.get(n) !== t) ntMismatch++;
        let crMismatch = 0;
        for (const [lo, hi, r] of out.final_clock_rates!) if (tsClockRates.get(makeBranchKey(lo, hi)) !== r) crMismatch++;
        const neMismatch = out.final_ne !== tsNe ? 1 : 0;
        let blMismatch = 0;
        for (const [lo, hi, len] of out.final_branch_lengths) {
          if (result.finalHistory.branchLength.get(makeBranchKey(lo, hi)) !== len) blMismatch++;
        }
        // Also assert the FINAL topology matches (a dated topology move — the branch-key SET must agree).
        const tsBK = new Set([...result.finalHistory.tree]);
        const rustBK = new Set(out.final_branch_lengths.map(([lo, hi]) => makeBranchKey(lo, hi)));
        let topoMismatch = tsBK.size !== rustBK.size ? 1 : 0;
        for (const bk of rustBK) if (!tsBK.has(bk)) topoMismatch++;
        // eslint-disable-next-line no-console
        console.log(`[Mode2 ${starName} ${cse.name} K=${V.K} reach=${V.reach} β=${V.beta}] N=${N} accepted=${nAcc} codes=${JSON.stringify(codeCounts)} tvSel=${tvSel} tvAcc=${tvAcc} mtMismatch=${mtMismatch} accMismatch=${accMismatch} maxHRΔ=${maxHR.toExponential(2)} ntMismatch=${ntMismatch} crMismatch=${crMismatch} neMismatch=${neMismatch} blMismatch=${blMismatch} topoMismatch=${topoMismatch}`);
        expect(mtMismatch).toBe(0);
        expect(accMismatch).toBe(0);
        expect(maxHR).toBe(0); // EXACT — the canary directive: no residual, even if harmless
        expect(ntMismatch).toBe(0);
        expect(crMismatch).toBe(0);
        expect(neMismatch).toBe(0);
        expect(blMismatch).toBe(0);
        expect(topoMismatch).toBe(0);
        expect(tvSel).toBeGreaterThan(0); // the dated topology move was actually exercised (non-vacuous)
        // §P3 inc1 — acceptance parity: validates the DATED builtin codes 54 (timeValidSlideMtm) / 55
        // (timeValidSlide) against TS acceptanceCounts (not covered by the Mode-1 gates), AND the Mode-2
        // tree-prior/clock term-ops (node-height/times-scaling/rootHeight/upDown/clockRate/neGibbs, codes
        // 18-34) as the lumped termOperator.
        assertAcceptanceParity(out.acceptance, result, `Mode2 ${starName} ${cse.name} K=${V.K} β=${V.beta}`);
        // §P3 inc2 — per-iter series: logPriors here validates the Mode-2 mode2_log_prior path (coalescent
        // + UCLN clock) of log_prior_full.
        assertSeriesParity(out.log_likelihoods, out.log_priors, result, `Mode2 ${starName} ${cse.name} K=${V.K} β=${V.beta}`);
      }, 300000);
    }
  }

  // §P3 inc2 (COMBINED-family prior sum order — the Q2 hole): a genuinely combined `--time-tree
  // --sample-indel` chain, where the indel-rates prior (an engine_prior family) AND the Mode-2
  // coalescent+UCLN-clock prior are BOTH nonzero AND moving.  TS `sumPrior` is a SINGLE flat
  // left-associative accumulation over priorTerms in CLI REGISTRATION order, and `ts/run-analysis.ts`
  // pushes the indel-rates term (~l.627) BEFORE the Mode-2 tree prior (l.1326); so TS records
  // `logPriors = ((indelPrior + coalescent) + clock)`, which — by f64 non-associativity — is NOT equal to
  // `indelPrior + (coalescent + clock)`.  `log_prior_full` must therefore FOLD the mode2 terms onto the
  // running param-prior sum (`mode2_log_prior_onto(p, …)`), NOT add a fresh (coalescent+clock) subtotal.
  // The §29 / mix-align / MixDom-B gates each exercise only ONE prior family in isolation (grouping is
  // vacuous at acc==0), so this is the first gate with ≥2 families simultaneously nonzero.  Also exercises
  // the indel-slide (codes 2/3/4) × dated-move (54) × mode2-term-op (18-34) selectMove interleaving.
  // (CLI-reachable: no guard refuses --sample-indel with --time-tree.)  N=120 (>99 ⇒ the indel-σ
  // adaptation at iter 99 fires in the combined chain too).
  const H_IND = 1; // indelRatesPrior lambdaPriorRate (default)
  for (const cse of CASES) {
    test(`combined Mode-2 coalescent×UCLN + sample-indel — logPriors ((indel+coal)+clock) bit-identical to runMCMC [${cse.name}]`, async () => {
      const h0 = cse.hist();
      const rm = cse.rm();
      const { root, times, rates } = datedSlots(h0);
      const slots = new Map<string, StateSlot>([
        ['tree.nodeTimes', nodeTimesStateSlot(times)],
        ['tree.clockRates', clockRatesStateSlot(rates)],
        ['tree.root', rootStateSlot(root)],
        ['coalescent.Ne', { kind: 'RealArray', value: [NE0] }],
      ]);
      const timeMoves: LogTargetTerm = {
        name: 'timeMoves', stateSchema: [], requiredConstraints: {}, logProb: () => 0,
        operators: [nodeHeightSlideOp(), timesScalingOp({ logScaleBound: D }), rootHeightSlideOp({ logScaleBound: D })],
        sampleInitial: () => new Map<string, StateSlot>(),
      };
      const rateMoves: LogTargetTerm = {
        name: 'rateMoves', stateSchema: [], requiredConstraints: {}, logProb: () => 0,
        operators: [upDownOp({ logScaleBound: D, strict: false }), clockRateSlideOp({ logScaleBound: D }), clockRateSwapOp()],
        sampleInitial: () => new Map<string, StateSlot>(),
      };
      const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
      const result = await runMCMC(h0, {
        seed: SEED, numIterations: N, params: { sub: rm, indel: INDEL },
        betaPower: 1, bandWidth: Infinity, thinning: 1, burnIn: 0, skipSampledHistoriesStorage: true,
        logScaleBound: 0.1,
        moveWeights: {
          treeScale: 0, branchSlide: 0, alignSubtree: 0, alignBranch: 0, alignNode: 0, pruneGraft: 0,
          pruneGraftAlign: 0, nni: 0, nniAlign: 0, reattachMtm: 0, sliceBranch: 0, slideNode: 0,
          timeValidSlideMtm: STAR, timeValidSlide: 0,
        } as Record<string, number>,
        slideReach: Infinity, pendantTries: 2,
        reattachAttach: 'uniform',
        resumeExtra: slots,
        // CLI-FAITHFUL registration order: the indel-rates prior (engine_prior family) is pushed BEFORE the
        // Mode-2 tree prior + clock (run-analysis.ts order) — so TS folds the coalescent/clock onto the
        // indel-prior-seeded running sum.
        priorTerms: [
          indelRatesPrior({ init: { lambda: INDEL.lambda, mu: INDEL.mu, r: INDEL.r }, lambdaPriorRate: H_IND }),
          constantCoalescentTerm({ neHyperRate: NE_RATE }), uclnClockTerm({ logMean: M, logSd: SIGMA }),
          timeMoves, rateMoves,
        ],
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        onProposal: (_a: any, _b: any, _iter: number, moveType: string, accepted: boolean, _c: any, _d: any, logHR?: number) => {
          rec.push({ moveType, logHR: logHR ?? -Infinity, accepted });
        },
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
      } as any);
      expect(rec.length).toBe(N);

      const { q, pi } = qFlatAndPi(rm);
      const ntArr = [...times.entries()].map(([n, t]) => [n, t]);
      const crArr = [...rates.entries()].map(([bk, r]) => { const [lo, hi] = parseBranch(bk); return [lo, hi, r]; });
      const mode2Json = JSON.stringify({
        root, node_times: ntArr, clock_rates: crArr, ne: NE0, sample_ne: true, ne_hyper_rate: NE_RATE,
        clock_log_mean: M, clock_log_sd: SIGMA,
        w_node_height: 1, w_times_scaling: 1, w_root_height: 1, w_up_down: 1, w_ne_gibbs: 1,
        time_log_scale_bound: D, ud_log_scale_bound: D,
        ucln: true, clock_rate_log_scale_bound: D, w_clock_rate_slide: 1, w_clock_rate_swap: 1,
        w_time_valid_slide_mtm: STAR, w_time_valid_slide: 0,
        pendant_tries: 2,
      });
      // Positional layout: indelH(12)=H_IND, wKappa(13)=wRate(14)=wR(15)=1 (indel slides ON), rest = the §29
      // K=2 uniform dated variant (wReattach(24)=0, reattachK(25)=2, pendantSigma(26)=1, attachBeta(27)=0).
      const args = [serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N,
        0, 0, 0.1, 0, H_IND, 1, 1, 1, 0, 0, 0, 0.5, 0, 2, Infinity, Infinity, 0, 2, 1, 0, 0, 0, true, '', '', '',
        new Uint32Array(0), new Uint32Array(0), mode2Json];
      const out = JSON.parse(mod.engine_move_chain!(...args, false, '', '', '', '', '', '', '', '', '', '', '', Infinity, false, 0, false, '', '', '')) as {
        trace: { move_type: number; log_hr: number; accepted: boolean }[];
        final_branch_lengths: [number, number, number][];
        final_node_times: [number, number][] | null;
        final_clock_rates: [number, number, number][] | null;
        final_ne: number | null;
        final_indel_rates: [number, number, number];
        acceptance: { iterations: number; builtin: Record<string, [number, number]>; term_operator: [number, number] };
        log_likelihoods: number[];
        log_priors: number[];
      };
      expect(out.trace.length).toBe(N);
      const mtName = (t: number) => (t === 0 ? 'treeScale' : t === 1 ? 'branchSlide' : t === 54 ? 'timeValidSlideMtm' : t === 55 ? 'timeValidSlide' : 'termOperator');
      let maxHR = 0, mtMismatch = 0, accMismatch = 0, nAcc = 0, tvSel = 0, nIndel = 0;
      const codeCounts: Record<number, number> = {};
      for (let i = 0; i < N; i++) {
        codeCounts[out.trace[i].move_type] = (codeCounts[out.trace[i].move_type] ?? 0) + 1;
        if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
        if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
        if (Number.isFinite(out.trace[i].log_hr) && Number.isFinite(rec[i].logHR)) maxHR = Math.max(maxHR, Math.abs(out.trace[i].log_hr - rec[i].logHR));
        else if (Number.isFinite(out.trace[i].log_hr) !== Number.isFinite(rec[i].logHR)) accMismatch++;
        if (out.trace[i].accepted) nAcc++;
        if (out.trace[i].move_type === 54) tvSel++;
        if (out.trace[i].move_type === 2 || out.trace[i].move_type === 3 || out.trace[i].move_type === 4) nIndel++;
      }
      const tsNodeTimes = nodeTimesFromState(result.finalExtra)!;
      const tsClockRates = clockRatesFromState(result.finalExtra)!;
      const tsNe = (result.finalExtra.get('coalescent.Ne') as { value: number[] }).value[0];
      const tsIndel = result.finalExtra.get('indel.rates')!.value as number[];
      let ntMismatch = 0;
      for (const [n, t] of out.final_node_times!) if (tsNodeTimes.get(n) !== t) ntMismatch++;
      let crMismatch = 0;
      for (const [lo, hi, r] of out.final_clock_rates!) if (tsClockRates.get(makeBranchKey(lo, hi)) !== r) crMismatch++;
      const neMismatch = out.final_ne !== tsNe ? 1 : 0;
      const indelMismatch = (out.final_indel_rates[0] !== tsIndel[0] || out.final_indel_rates[1] !== tsIndel[1] || out.final_indel_rates[2] !== tsIndel[2]) ? 1 : 0;
      let blMismatch = 0;
      for (const [lo, hi, len] of out.final_branch_lengths) {
        if (result.finalHistory.branchLength.get(makeBranchKey(lo, hi)) !== len) blMismatch++;
      }
      // eslint-disable-next-line no-console
      console.log(`[Mode2+indel ${cse.name}] N=${N} accepted=${nAcc} codes=${JSON.stringify(codeCounts)} nIndel=${nIndel} tvSel=${tvSel} mtMismatch=${mtMismatch} accMismatch=${accMismatch} maxHRΔ=${maxHR.toExponential(2)} ntMismatch=${ntMismatch} crMismatch=${crMismatch} neMismatch=${neMismatch} indelMismatch=${indelMismatch} blMismatch=${blMismatch} TS[λ,μ,r]=[${tsIndel.map((x) => x.toFixed(4)).join(',')}]`);
      expect(mtMismatch).toBe(0);
      expect(accMismatch).toBe(0);
      expect(maxHR).toBe(0);
      expect(ntMismatch).toBe(0);
      expect(crMismatch).toBe(0);
      expect(neMismatch).toBe(0);
      expect(indelMismatch).toBe(0);
      expect(blMismatch).toBe(0);
      expect(tvSel).toBeGreaterThan(0);   // dated topology move exercised
      expect(nIndel).toBeGreaterThan(0);  // indel slides exercised (engine_prior family is MOVING)
      // Non-vacuity: the indel rates actually moved off the fixed start (so engine_prior ≠ its init value).
      const moved = Math.abs(tsIndel[0] - INDEL.lambda) + Math.abs(tsIndel[1] - INDEL.mu) + Math.abs(tsIndel[2] - INDEL.r);
      expect(moved).toBeGreaterThan(1e-6);
      // Non-vacuity: the recorded prior is a genuine COMBINED sum (finite, and NOT trivially 0 — both the
      // indel-rates prior and the coalescent+clock prior contribute), so the grouping genuinely matters.
      expect(out.log_priors.every((x) => Number.isFinite(x))).toBe(true);
      expect(out.log_priors.some((x) => x !== 0)).toBe(true);
      // §P3 inc1/2 — acceptance (indel + mode2 ops lumped) + the combined-family logPriors series.
      assertAcceptanceParity(out.acceptance, result, `Mode2+indel ${cse.name}`);
      // THE Q2 TARGET: logPriors = ((indelPrior + coalescent) + clock + …) bit-identical (the mode2 fold).
      assertSeriesParity(out.log_likelihoods, out.log_priors, result, `Mode2+indel ${cse.name}`);
    }, 300000);
  }

  // Faithful-port reject-parity: TS runMCMC THROWS when a timeValidSlide/-Mtm weight is set without a UCLN
  // clock (only uclnClockTerm carries clockHyper); the engine must REFUSE the same config (panic at
  // parse_mode2_json), not silently zero the weight and run a differently-weighted chain.  Unreachable via
  // the CLI (which refuses it) but a faithful-port guard (the §27c non-reversible-Q release-gate pattern).
  test('strict-clock (ucln:false) + a timeValidSlide weight is REFUSED (matches TS runMCMC throw)', () => {
    const cse = CASES[0];
    const h0 = cse.hist();
    const { root, times, rates } = datedSlots(h0);
    const { q, pi } = qFlatAndPi(cse.rm());
    const ntArr = [...times.entries()].map(([n, t]) => [n, t]);
    const crArr = [...rates.entries()].map(([bk, r]) => { const [lo, hi] = parseBranch(bk); return [lo, hi, r]; });
    const strictMode2 = JSON.stringify({
      root, node_times: ntArr, clock_rates: crArr, ne: NE0, sample_ne: true, ne_hyper_rate: NE_RATE,
      clock_log_mean: M, clock_log_sd: SIGMA, w_up_down: 1,
      ucln: false,                    // STRICT clock ⇒ TS has no clockHyper ⇒ runMCMC throws for a dated-topology weight
      w_time_valid_slide_mtm: STAR,   // …yet a dated-topology weight is set
    });
    const args = [serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, 10,
      0, 0, 0.1, 0, 0, 0, 0, 0, 0, 0, 0, 0.5, 0, 2, Infinity, Infinity, 0, 4, 1, 0, 0, 0, true, '', '', '',
      new Uint32Array(0), new Uint32Array(0), strictMode2];
    expect(() => mod.engine_move_chain!(...args, false, '', '', '', '', '', '', '', '', '', '', '', Infinity, false, 0, false, '', '', '')).toThrow();
  });
});

// ============================================================================
// §29 (Mode-2 × substitution OWNER) — the FIRST gate running a substitution-generator owner (RASER) in a
// DATED chain.  Every existing owner gate is Mode-1, so the owner↔mode2 prior fold + the owner-op vs
// dated-op selectMove interleaving were previously unexercised end-to-end (the coverage item from #83).
// A RASER owner (global ν-slide) + sampled indel + dated coalescent×strict-clock chain vs runMCMC exercises:
//   (a) owner ⊗ mode2:  the raser ν arm folds the (constant) coalescent+clock dated prior onto its param
//       subtotal via full_prior_from_param (owner-agnostic fold);
//   (b) owner ⊗ indel ⊗ mode2:  the indel slides carry owner_prior AND the dated fold;
//   (c) the dated moves (nodeHeight/timesScaling/upDown/neGibbs) carry the (constant) owner in
//       param_prior_const;
//   (d) the full 5-family selectMove interleaving [indel 2/3/4, raser-ν 59, neGibbs 18, dated 19/20/22].
// CLI registration order: indel(624) → raser owner(~720) → coalescent(1326) → strict-clock(1329).
// betaPower:1, N=120 (>99 so raser-ν's adaptation fires).  Expects maxHRΔ = 0.00e+0 across 4/6/8-taxon.
// ============================================================================
describe('§29 (Mode-2 × substitution owner) — RASER owner + indel + dated coalescent×strict-clock == runMCMC (owner×mode2 fold + owner-op interleaving)', () => {
  const mod = getWasmModuleSync() as unknown as { engine_move_chain?: (...a: unknown[]) => string } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const SEED = 646464, N = 120, NE0 = 1.0, M = 0.15, SIGMA = 0.6, D = 0.5, NE_RATE = 1.0, GAP = 0.3, H = 1, GK = 4, ALPHA0 = 0.5;
  function datedSlots(h: History): { root: number; times: Map<number, number>; rates: Map<import('../tree').BranchKey, number> } {
    const root = canonicalRoot(h.tree);
    const shared = Math.exp(M);
    const times = new Map<number, number>();
    const assign = (n: number): number => {
      const cached = times.get(n);
      if (cached !== undefined) return cached;
      if (degree(n, h.tree) <= 1) { times.set(n, 0); return 0; }
      let mx = 0;
      for (const c of Children(n, h.tree, root)) mx = Math.max(mx, assign(c));
      const t = mx + GAP; times.set(n, t); return t;
    };
    assign(root);
    for (const n of GetTreeNodes(h.tree)) if (!times.has(n)) times.set(n, 0);
    const rates = new Map([...h.tree].map(bk => [bk, shared] as const));
    return { root, times, rates };
  }
  for (const cse of CASES) {
    test(`${cse.name}: dated RASER+indel chain (owner×mode2) matches runMCMC (final ν/indel/ages/rates/Ne/bl bit-identical)`, async () => {
      const h0 = cse.hist();
      const rm = cse.rm();
      const base: TKF92Params = { sub: rm, indel: INDEL };
      const { root, times, rates } = datedSlots(h0);
      const slots = new Map<string, StateSlot>([
        ['tree.nodeTimes', nodeTimesStateSlot(times)],
        ['tree.clockRates', clockRatesStateSlot(rates)],
        ['tree.root', rootStateSlot(root)],
        ['coalescent.Ne', { kind: 'RealArray', value: [NE0] }],
      ]);
      const moves: LogTargetTerm = {
        name: 'm2moves', stateSchema: [], requiredConstraints: {}, logProb: () => 0,
        operators: [nodeHeightSlideOp(), timesScalingOp({ logScaleBound: D }), upDownOp({ logScaleBound: D, strict: true })],
        sampleInitial: () => new Map<string, StateSlot>(),
      };
      const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
      const result = await runMCMC(h0, {
        seed: SEED, numIterations: N, params: base,
        betaPower: 1, bandWidth: Infinity, thinning: 1, burnIn: 0, skipSampledHistoriesStorage: true,
        moveWeights: {
          treeScale: 0, branchSlide: 0, alignSubtree: 0, alignBranch: 0, alignNode: 0, pruneGraft: 0,
          pruneGraftAlign: 0, nni: 0, nniAlign: 0, reattachMtm: 0, sliceBranch: 0, slideNode: 0,
        } as Record<string, number>,
        resumeExtra: slots,
        // CLI order: indel param → substitution OWNER (raser) → dated tree-prior (coalescent) → strict-clock → moves.
        priorTerms: [
          indelRatesPrior({ init: { lambda: INDEL.lambda, mu: INDEL.mu, r: INDEL.r }, lambdaPriorRate: H }),
          raserPrior(base, { gammaK: GK, gammaAlpha: ALPHA0, sampleAlpha: false, nuWeight: 1, alphaWeight: 0 }),
          constantCoalescentTerm({ neHyperRate: NE_RATE }),
          strictClockTerm({ logMean: M, logSd: SIGMA }),
          moves,
        ],
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        onProposal: (_a: any, _b: any, _iter: number, moveType: string, accepted: boolean, _c: any, _d: any, logHR?: number) => {
          rec.push({ moveType, logHR: logHR ?? -Infinity, accepted });
        },
      } as any);
      expect(rec.length).toBe(N);
      const { q, pi } = qFlatAndPi(rm);
      const raserJson = raserModelJsonFor(rm, GK, false, ALPHA0);
      const ntArr = [...times.entries()].map(([n, t]) => [n, t]);
      const crArr = [...rates.entries()].map(([bk, r]) => { const [lo, hi] = parseBranch(bk); return [lo, hi, r]; });
      const mode2Json = JSON.stringify({
        root, node_times: ntArr, clock_rates: crArr, ne: NE0, sample_ne: true, ne_hyper_rate: NE_RATE,
        clock_log_mean: M, clock_log_sd: SIGMA,
        w_node_height: 1, w_times_scaling: 1, w_root_height: 0, w_up_down: 1, w_ne_gibbs: 1,
        time_log_scale_bound: D, ud_log_scale_bound: D,
      });
      // args: wts=0,wbs=0 (Mode-2), blPrior=0, indelH=H, wKappa=wRate=wR=1 (indel ON); raserJson is the 2nd plugin JSON.
      const args = [serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N,
        0, 0, 0.1, 0, H, 1, 1, 1, 0, 0, 0, 0.5, 0, 2, Infinity, Infinity, 0, 4, 1, 0, 0, 0, true,
        '', '', '', new Uint32Array(0), new Uint32Array(0), mode2Json];
      const out = JSON.parse(mod.engine_move_chain!(...args, false, '', raserJson, '', '', '', '', '', '', '', '', '', Infinity, false, 0, false, '', '', '')) as {
        trace: { move_type: number; log_hr: number; accepted: boolean }[];
        final_branch_lengths: [number, number, number][];
        final_node_times: [number, number][] | null;
        final_clock_rates: [number, number, number][] | null;
        final_ne: number | null;
        final_indel_rates: [number, number, number];
        final_raser: [number, number] | null;
      };
      expect(out.trace.length).toBe(N);
      const mtName = (t: number) => (t === 0 ? 'treeScale' : t === 1 ? 'branchSlide' : 'termOperator');
      let maxHR = 0, mtMismatch = 0, accMismatch = 0, nAcc = 0, nNu = 0, nIndel = 0, nMode2 = 0;
      const codeCounts: Record<number, number> = {};
      for (let i = 0; i < N; i++) {
        codeCounts[out.trace[i].move_type] = (codeCounts[out.trace[i].move_type] ?? 0) + 1;
        if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
        if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
        if (Number.isFinite(out.trace[i].log_hr) && Number.isFinite(rec[i].logHR)) maxHR = Math.max(maxHR, Math.abs(out.trace[i].log_hr - rec[i].logHR));
        else if (Number.isFinite(out.trace[i].log_hr) !== Number.isFinite(rec[i].logHR)) accMismatch++;
        const mt = out.trace[i].move_type;
        if (mt === 59) nNu++; else if (mt >= 2 && mt <= 4) nIndel++; else if (mt === 18 || mt === 19 || mt === 20 || mt === 22) nMode2++;
        if (out.trace[i].accepted) nAcc++;
      }
      const tsNodeTimes = nodeTimesFromState(result.finalExtra)!;
      const tsClockRates = clockRatesFromState(result.finalExtra)!;
      const tsNe = (result.finalExtra.get('coalescent.Ne') as { value: number[] }).value[0];
      const tsNu = (result.finalExtra.get('raser.nu')!.value as number[])[0];
      const tsRates = result.finalExtra.get('indel.rates')!.value as number[];
      let ntMismatch = 0;
      for (const [n, t] of out.final_node_times!) if (tsNodeTimes.get(n) !== t) ntMismatch++;
      let crMismatch = 0;
      for (const [lo, hi, r] of out.final_clock_rates!) if (tsClockRates.get(makeBranchKey(lo, hi)) !== r) crMismatch++;
      const neMismatch = out.final_ne !== tsNe ? 1 : 0;
      const maxNu = Math.abs(out.final_raser![0] - tsNu);
      const maxIndel = Math.max(Math.abs(out.final_indel_rates[0] - tsRates[0]), Math.abs(out.final_indel_rates[1] - tsRates[1]), Math.abs(out.final_indel_rates[2] - tsRates[2]));
      let blMismatch = 0;
      for (const [lo, hi, len] of out.final_branch_lengths) {
        if (result.finalHistory.branchLength.get(makeBranchKey(lo, hi)) !== len) blMismatch++;
      }
      // eslint-disable-next-line no-console
      console.log(`[Mode2×owner(raser) ${cse.name}] N=${N} acc=${nAcc} codes=${JSON.stringify(codeCounts)} nu=${nNu} indel=${nIndel} mode2=${nMode2} mtMis=${mtMismatch} accMis=${accMismatch} maxHRΔ=${maxHR.toExponential(2)} maxNuΔ=${maxNu.toExponential(2)} maxIndelΔ=${maxIndel.toExponential(2)} ntMis=${ntMismatch} crMis=${crMismatch} neMis=${neMismatch} blMis=${blMismatch}`);
      expect(mtMismatch).toBe(0);
      expect(accMismatch).toBe(0);
      expect(maxHR).toBe(0);        // owner×mode2 fold + owner-op interleaving: accept bit-identical
      expect(ntMismatch).toBe(0);
      expect(crMismatch).toBe(0);
      expect(neMismatch).toBe(0);
      expect(maxNu).toBe(0);        // final raser ν bit-identical
      expect(maxIndel).toBe(0);     // final indel rates bit-identical
      expect(blMismatch).toBe(0);   // final derived branch lengths bit-identical
      // non-vacuous: all three term families fired, and the owner (ν) + indel moved off the start.
      expect(nNu).toBeGreaterThan(0); expect(nIndel).toBeGreaterThan(0); expect(nMode2).toBeGreaterThan(0);
    });
  }
});

// ============================================================================
// §29 (Mode-2 × monophyly constraint) — Inc 17.  The pluggable attachment-candidate policy (Extension I):
// a monophyly constraint's candidateFilter (graftKeepsClades) is applied SYMMETRICALLY to the dated move's
// forward AND reverse time-valid candidate sets (DB-preserving by the support-restriction lemma), plus the
// term's logProb INDICATOR (−∞ if any constrained clade is not monophyletic under the dated root) folds
// into the prior.  A dated timeValidSlideMtm chain WITH a cherry-clade monophyly constraint vs runMCMC.
// betaPower:1; N=120.  Non-vacuous: the constrained trajectory DIFFERS from the unconstrained one (the
// filter actually prunes grafts that would break the cherry), and the final tree keeps the clade.
// ============================================================================
describe('§29 (Mode-2 × monophyly constraint) — dated timeValidSlideMtm + a cherry-clade candidateFilter vs runMCMC', () => {
  const mod = getWasmModuleSync() as unknown as { engine_move_chain?: (...a: unknown[]) => string } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const SEED = 929292, N = 120, NE0 = 1.0, M = 0.15, SIGMA = 0.6, D = 0.5, NE_RATE = 1.0, GAP = 0.3, STAR = 2;
  function datedSlots(h: History): { root: number; times: Map<number, number>; rates: Map<import('../tree').BranchKey, number> } {
    const root = canonicalRoot(h.tree);
    const shared = Math.exp(M);
    const times = new Map<number, number>();
    const assign = (n: number): number => {
      const cached = times.get(n);
      if (cached !== undefined) return cached;
      if (degree(n, h.tree) <= 1) { times.set(n, 0); return 0; }
      let mx = 0;
      for (const c of Children(n, h.tree, root)) mx = Math.max(mx, assign(c));
      const t = mx + GAP; times.set(n, t); return t;
    };
    assign(root);
    for (const n of GetTreeNodes(h.tree)) if (!times.has(n)) times.set(n, 0);
    const rates = new Map([...h.tree].map(bk => [bk, shared] as const));
    return { root, times, rates };
  }

  for (const cse of CASES) {
    test(`${cse.name}: dated timeValidSlideMtm + monophyly constraint matches runMCMC (cherry uniform+likelihood, size≥3 clade; bit-identical, constraint held, non-vacuous)`, async () => {
      const h0 = cse.hist();
      const rm = cse.rm();
      const { root, times, rates } = datedSlots(h0);
      const nLeaves = [...GetTreeNodes(h0.tree)].filter(n => degree(n, h0.tree) <= 1).length;
      // Subtree-leaf set of an internal node (a monophyletic clade in the initial tree, root-rooted).
      const subtreeLeaves = (node: number): number[] => {
        const out: number[] = [];
        const walk = (v: number) => { if (degree(v, h0.tree) <= 1) { out.push(v); return; } for (const c of Children(v, h0.tree, root)) walk(c); };
        walk(node);
        return out.sort((a, b) => a - b);
      };
      // A cherry (two leaves sharing a parent) ⇒ a monophyletic size-2 clade, satisfied by the initial tree.
      let cherry: number[] | null = null;
      // A size≥3 monophyletic clade (a proper internal subtree, 3 ≤ size < nLeaves) — root-SENSITIVE, so it
      // exercises the indicator's directed_topology(tree, m2.root) + graft_keeps_clades's collapse logic for
      // a non-cherry clade (a cherry is monophyletic under ANY rooting; a size≥3 clade is not).
      let bigClade: number[] | null = null;
      for (const nd of [...GetTreeNodes(h0.tree)].sort((a, b) => a - b)) {
        if (degree(nd, h0.tree) <= 1 || nd === root) continue;
        const kids = Children(nd, h0.tree, root).filter(c => degree(c, h0.tree) <= 1);
        if (!cherry && kids.length >= 2) cherry = kids.slice(0, 2).sort((a, b) => a - b);
        const leaves = subtreeLeaves(nd);
        if (!bigClade && leaves.length >= 3 && leaves.length < nLeaves) bigClade = leaves;
      }
      if (!cherry) throw new Error('no cherry found');

      const mkSlots = () => new Map<string, StateSlot>([
        ['tree.nodeTimes', nodeTimesStateSlot(times)],
        ['tree.clockRates', clockRatesStateSlot(rates)],
        ['tree.root', rootStateSlot(root)],
        ['coalescent.Ne', { kind: 'RealArray', value: [NE0] }],
      ]);
      const timeMoves: LogTargetTerm = {
        name: 'timeMoves', stateSchema: [], requiredConstraints: {}, logProb: () => 0,
        operators: [nodeHeightSlideOp(), timesScalingOp({ logScaleBound: D }), rootHeightSlideOp({ logScaleBound: D })],
        sampleInitial: () => new Map<string, StateSlot>(),
      };
      const rateMoves: LogTargetTerm = {
        name: 'rateMoves', stateSchema: [], requiredConstraints: {}, logProb: () => 0,
        operators: [upDownOp({ logScaleBound: D, strict: false }), clockRateSlideOp({ logScaleBound: D }), clockRateSwapOp()],
        sampleInitial: () => new Map<string, StateSlot>(),
      };
      // clades: leaf node-id sets (null ⇒ unconstrained); beta>0 ⇒ likelihood-weighted attach.
      const runTs = async (clades: number[][] | null, beta: number) => {
        const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
        const priorTerms: LogTargetTerm[] = [constantCoalescentTerm({ neHyperRate: NE_RATE }), uclnClockTerm({ logMean: M, logSd: SIGMA }), timeMoves, rateMoves];
        if (clades) priorTerms.push(monophylyConstraintTerm({ clades: clades.map(c => ({ taxa: c.map(n => h0.nodeName!.nodeToName.get(n)!) })) }));
        const result = await runMCMC(h0, {
          seed: SEED, numIterations: N, params: { sub: rm, indel: INDEL },
          betaPower: 1, bandWidth: Infinity, thinning: 1, burnIn: 0, skipSampledHistoriesStorage: true,
          moveWeights: {
            treeScale: 0, branchSlide: 0, alignSubtree: 0, alignBranch: 0, alignNode: 0, pruneGraft: 0,
            pruneGraftAlign: 0, nni: 0, nniAlign: 0, reattachMtm: 0, sliceBranch: 0, slideNode: 0,
            timeValidSlideMtm: STAR,
          } as Record<string, number>,
          slideReach: Infinity, pendantTries: 2,
          reattachAttach: beta > 0 ? 'likelihood' : 'uniform', reattachAttachBeta: beta > 0 ? beta : undefined,
          resumeExtra: mkSlots(), priorTerms,
          // eslint-disable-next-line @typescript-eslint/no-explicit-any
          onProposal: (_a: any, _b: any, _iter: number, moveType: string, accepted: boolean, _c: any, _d: any, logHR?: number) => { rec.push({ moveType, logHR: logHR ?? -Infinity, accepted }); },
          // eslint-disable-next-line @typescript-eslint/no-explicit-any
        } as any);
        return { rec, result };
      };
      const { q, pi } = qFlatAndPi(rm);
      const ntArr = [...times.entries()].map(([n, t]) => [n, t]);
      const crArr = [...rates.entries()].map(([bk, r]) => { const [lo, hi] = parseBranch(bk); return [lo, hi, r]; });
      const runEngine = (clades: number[][], beta: number) => {
        const mode2Json = JSON.stringify({
          root, node_times: ntArr, clock_rates: crArr, ne: NE0, sample_ne: true, ne_hyper_rate: NE_RATE,
          clock_log_mean: M, clock_log_sd: SIGMA,
          w_node_height: 1, w_times_scaling: 1, w_root_height: 1, w_up_down: 1, w_ne_gibbs: 1,
          time_log_scale_bound: D, ud_log_scale_bound: D,
          ucln: true, clock_rate_log_scale_bound: D, w_clock_rate_slide: 1, w_clock_rate_swap: 1,
          w_time_valid_slide_mtm: STAR, pendant_tries: 2,
          monophyly_clades: clades,  // resolved leaf node-id sets — the same clades the TS term resolves the names to
        });
        const args = [serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N,
          0, 0, 0.1, 0, 0, 0, 0, 0, 0, 0, 0, 0.5, 0, 2, Infinity, Infinity, 0, 4, 1, beta, 0, 0, true, '', '', '',
          new Uint32Array(0), new Uint32Array(0), mode2Json];
        return JSON.parse(mod.engine_move_chain!(...args, false, '', '', '', '', '', '', '', '', '', '', '', Infinity, false, 0, false, '', '', '')) as {
          trace: { move_type: number; log_hr: number; accepted: boolean }[];
          final_branch_lengths: [number, number, number][];
          final_node_times: [number, number][] | null;
          final_clock_rates: [number, number, number][] | null;
        };
      };
      const mtName = (t: number) => (t === 0 ? 'treeScale' : t === 1 ? 'branchSlide' : t === 54 ? 'timeValidSlideMtm' : 'termOperator');
      // One constrained variant: engine vs TS bit-identical, constraint held, non-vacuous vs unconstrained.
      const checkVariant = async (label: string, clades: number[][], beta: number, checkNonVacuity: boolean) => {
        const { rec, result } = await runTs(clades, beta);
        expect(rec.length).toBe(N);
        const out = runEngine(clades, beta);
        expect(out.trace.length).toBe(N);
        let maxHR = 0, mtMismatch = 0, accMismatch = 0, tvSel = 0, tvAcc = 0;
        for (let i = 0; i < N; i++) {
          if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
          if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
          if (Number.isFinite(out.trace[i].log_hr) && Number.isFinite(rec[i].logHR)) maxHR = Math.max(maxHR, Math.abs(out.trace[i].log_hr - rec[i].logHR));
          else if (Number.isFinite(out.trace[i].log_hr) !== Number.isFinite(rec[i].logHR)) accMismatch++;
          if (out.trace[i].move_type === 54) { tvSel++; if (out.trace[i].accepted) tvAcc++; }
        }
        const tsNodeTimes = nodeTimesFromState(result.finalExtra)!;
        const tsClockRates = clockRatesFromState(result.finalExtra)!;
        let ntMismatch = 0; for (const [n, t] of out.final_node_times!) if (tsNodeTimes.get(n) !== t) ntMismatch++;
        let crMismatch = 0; for (const [lo, hi, r] of out.final_clock_rates!) if (tsClockRates.get(makeBranchKey(lo, hi)) !== r) crMismatch++;
        let blMismatch = 0; for (const [lo, hi, len] of out.final_branch_lengths) if (result.finalHistory.branchLength.get(makeBranchKey(lo, hi)) !== len) blMismatch++;
        const tsBK = new Set([...result.finalHistory.tree]);
        const rustBK = new Set(out.final_branch_lengths.map(([lo, hi]) => makeBranchKey(lo, hi)));
        let topoMismatch = tsBK.size !== rustBK.size ? 1 : 0;
        for (const bk of rustBK) if (!tsBK.has(bk)) topoMismatch++;
        const cladeHeld = clades.every(c => isMonophyletic(new Set(c), result.finalHistory.tree, root));
        let trajDiffers = false, unconCladeHeld = true;
        if (checkNonVacuity) {
          const { rec: recU, result: resU } = await runTs(null, beta);
          for (let i = 0; i < N; i++) if (rec[i].accepted !== recU[i].accepted || Math.abs((rec[i].logHR ?? 0) - (recU[i].logHR ?? 0)) > 1e-9) { trajDiffers = true; break; }
          unconCladeHeld = clades.every(c => isMonophyletic(new Set(c), resU.finalHistory.tree, root));
        }
        // eslint-disable-next-line no-console
        console.log(`[Mode2 monophyly ${cse.name} | ${label}] clades=${JSON.stringify(clades)} tvSel=${tvSel} tvAcc=${tvAcc} mtMismatch=${mtMismatch} accMismatch=${accMismatch} maxHRΔ=${maxHR.toExponential(2)} nt/cr/bl/topo=${ntMismatch}/${crMismatch}/${blMismatch}/${topoMismatch} cladeHeld=${cladeHeld} trajDiffers=${trajDiffers} unconCladeHeld=${unconCladeHeld}`);
        expect(mtMismatch).toBe(0);
        expect(accMismatch).toBe(0);
        expect(maxHR).toBe(0); // EXACT
        expect(ntMismatch).toBe(0);
        expect(crMismatch).toBe(0);
        expect(blMismatch).toBe(0);
        expect(topoMismatch).toBe(0);
        expect(tvSel).toBeGreaterThan(0);
        expect(cladeHeld).toBe(true); // the constraint HELD throughout the constrained chain
        if (checkNonVacuity) {
          expect(trajDiffers).toBe(true);     // NON-VACUOUS: the candidateFilter actually pruned grafts
          expect(unconCladeHeld).toBe(false); // the constraint does REAL work: the UNCONSTRAINED chain breaks the clade
        }
      };
      await checkVariant('cherry uniform', [cherry], 0, true);   // primary: bit-identical + non-vacuous + necessary
      await checkVariant('cherry likelihood β=1', [cherry], 1, false); // candidateFilter × likelihood attach (score_dated_edge_exact + selection_log_q over the filter-reduced fwd+rev sets)
      if (bigClade) await checkVariant('size≥3 clade uniform', [bigClade], 0, false); // root-SENSITIVE clade: indicator + graft_keeps_clades collapse logic for a non-cherry clade
    }, 420000);
  }
});

// ============================================================================
// §29 (Mode-2 × Yule tree prior) — the pure-birth diversification prior in place of the coalescent:
// tree-prior density = (N−2)logλ − λ·treeLen + λ~Exp(rate) hyperprior + rootAge~Exp(rate) hyperprior
// (ts/timetree/yule.ts yuleTerm), and the conjugate λ-Gibbs (Erlang shape max(1,N−1), rate treeLen+rate,
// NO reciprocal).  Composed with a STRICT clock.  Same dated chain (nodeHeight/timesScaling/rootHeight/
// upDown/yule.lambdaGibbs) vs runMCMC over the 4/6/8-taxon × DNA/protein CASES fixtures.  betaPower:1.
// Exercises the tree-prior SEAM (Inc 2) with a real second prior.
// ============================================================================
describe('§29 (Mode-2 × Yule) — dated Yule×strict-clock chain over 4/6/8-taxon × DNA/protein == runMCMC', () => {
  const mod = getWasmModuleSync() as unknown as { engine_move_chain?: (...a: unknown[]) => string } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const SEED = 373737, N = 50, LAMBDA0 = 1.3, M = 0.15, SIGMA = 0.6, D = 0.6, GAP = 0.3;
  const LRATE = 1.0, RRATE = 1.0; // λ~Exp(1), rootAge~Exp(1) hyperpriors
  function datedSlots(h: History): { root: number; times: Map<number, number>; rates: Map<import('../tree').BranchKey, number> } {
    const root = canonicalRoot(h.tree);
    const shared = Math.exp(M);
    const times = new Map<number, number>();
    const assign = (n: number): number => {
      const cached = times.get(n);
      if (cached !== undefined) return cached;
      if (degree(n, h.tree) <= 1) { times.set(n, 0); return 0; }
      let mx = 0;
      for (const c of Children(n, h.tree, root)) mx = Math.max(mx, assign(c));
      const t = mx + GAP; times.set(n, t); return t;
    };
    assign(root);
    for (const n of GetTreeNodes(h.tree)) if (!times.has(n)) times.set(n, 0);
    const rates = new Map([...h.tree].map(bk => [bk, shared] as const));
    return { root, times, rates };
  }

  for (const cse of CASES) {
    test(`${cse.name}: dated Yule chain matches runMCMC (final ages/rates/λ + branch lengths bit-identical)`, async () => {
      const h0 = cse.hist();
      const rm = cse.rm();
      const { root, times, rates } = datedSlots(h0);
      const slots = new Map<string, StateSlot>([
        ['tree.nodeTimes', nodeTimesStateSlot(times)],
        ['tree.clockRates', clockRatesStateSlot(rates)],
        ['tree.root', rootStateSlot(root)],
        ['yule.lambda', { kind: 'RealArray', value: [LAMBDA0] }], // PRE-SEED ⇒ no sampleInitial rng at start
      ]);
      const moves: LogTargetTerm = {
        name: 'm2moves', stateSchema: [], requiredConstraints: {}, logProb: () => 0,
        operators: [nodeHeightSlideOp(), timesScalingOp({ logScaleBound: D }), rootHeightSlideOp({ logScaleBound: D }), upDownOp({ logScaleBound: D, strict: true })],
        sampleInitial: () => new Map<string, StateSlot>(),
      };
      const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
      const result = await runMCMC(h0, {
        seed: SEED, numIterations: N, params: { sub: rm, indel: INDEL },
        betaPower: 1, bandWidth: Infinity, thinning: 1, burnIn: 0, skipSampledHistoriesStorage: true,
        moveWeights: {
          treeScale: 0, branchSlide: 0, alignSubtree: 0, alignBranch: 0, alignNode: 0, pruneGraft: 0,
          pruneGraftAlign: 0, nni: 0, nniAlign: 0, reattachMtm: 0, sliceBranch: 0, slideNode: 0,
        } as Record<string, number>,
        resumeExtra: slots,
        priorTerms: [yuleTerm({ lambdaPriorRate: LRATE, rootAgePriorRate: RRATE, lambdaWeight: 1 }), strictClockTerm({ logMean: M, logSd: SIGMA }), moves],
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        onProposal: (_a: any, _b: any, _iter: number, moveType: string, accepted: boolean, _c: any, _d: any, logHR?: number) => {
          rec.push({ moveType, logHR: logHR ?? -Infinity, accepted });
        },
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
      } as any);
      expect(rec.length).toBe(N);

      const { q, pi } = qFlatAndPi(rm);
      const ntArr = [...times.entries()].map(([n, t]) => [n, t]);
      const crArr = [...rates.entries()].map(([bk, r]) => { const [lo, hi] = parseBranch(bk); return [lo, hi, r]; });
      const mode2Json = JSON.stringify({
        root, node_times: ntArr, clock_rates: crArr,
        tree_prior_kind: 'yule',
        ne: 1.0, sample_ne: false, ne_hyper_rate: 1.0,
        yule_lambda: LAMBDA0, sample_yule_lambda: true, yule_lambda_prior_rate: LRATE, yule_root_age_prior_rate: RRATE, w_yule_lambda_gibbs: 1,
        clock_log_mean: M, clock_log_sd: SIGMA,
        w_node_height: 1, w_times_scaling: 1, w_root_height: 1, w_up_down: 1, w_ne_gibbs: 0,
        time_log_scale_bound: D, ud_log_scale_bound: D,
        ucln: false,
      });
      const args = [serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N,
        0, 0, 0.1, 0, 0, 0, 0, 0, 0, 0, 0, 0.5, 0, 2, Infinity, Infinity, 0, 4, 1, 0, 0, 0, true, '', '', '',
        new Uint32Array(0), new Uint32Array(0), mode2Json];
      const out = JSON.parse(mod.engine_move_chain!(...args, false, '', '', '', '', '', '', '', '', '', '', '', Infinity, false, 0, false, '', '', '')) as {
        trace: { move_type: number; log_hr: number; accepted: boolean }[];
        final_branch_lengths: [number, number, number][];
        final_node_times: [number, number][] | null;
        final_clock_rates: [number, number, number][] | null;
        final_tree_prior_params: number[];
      };
      expect(out.trace.length).toBe(N);
      const mtName = (t: number) => (t === 0 ? 'treeScale' : t === 1 ? 'branchSlide' : 'termOperator');
      let maxHR = 0, mtMismatch = 0, accMismatch = 0, nAcc = 0;
      const codeCounts: Record<number, number> = {};
      for (let i = 0; i < N; i++) {
        codeCounts[out.trace[i].move_type] = (codeCounts[out.trace[i].move_type] ?? 0) + 1;
        if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
        if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
        if (Number.isFinite(out.trace[i].log_hr) && Number.isFinite(rec[i].logHR)) maxHR = Math.max(maxHR, Math.abs(out.trace[i].log_hr - rec[i].logHR));
        else if (Number.isFinite(out.trace[i].log_hr) !== Number.isFinite(rec[i].logHR)) accMismatch++;
        if (out.trace[i].accepted) nAcc++;
      }
      const tsNodeTimes = nodeTimesFromState(result.finalExtra)!;
      const tsClockRates = clockRatesFromState(result.finalExtra)!;
      const tsLambda = (result.finalExtra.get('yule.lambda') as { value: number[] }).value[0];
      let ntMismatch = 0;
      for (const [n, t] of out.final_node_times!) if (tsNodeTimes.get(n) !== t) ntMismatch++;
      let crMismatch = 0;
      for (const [lo, hi, r] of out.final_clock_rates!) if (tsClockRates.get(makeBranchKey(lo, hi)) !== r) crMismatch++;
      const lambdaMismatch = out.final_tree_prior_params[0] !== tsLambda ? 1 : 0;
      let blMismatch = 0;
      for (const [lo, hi, len] of out.final_branch_lengths) {
        if (result.finalHistory.branchLength.get(makeBranchKey(lo, hi)) !== len) blMismatch++;
      }
      // eslint-disable-next-line no-console
      console.log(`[Mode2 Yule ${cse.name}] N=${N} accepted=${nAcc} codes=${JSON.stringify(codeCounts)} mtMismatch=${mtMismatch} accMismatch=${accMismatch} maxHRΔ=${maxHR.toExponential(2)} ntMismatch=${ntMismatch} crMismatch=${crMismatch} lambdaMismatch=${lambdaMismatch} blMismatch=${blMismatch} tsLambda=${tsLambda.toFixed(6)} rustLambda=${out.final_tree_prior_params[0].toFixed(6)}`);
      expect(mtMismatch).toBe(0);
      expect(accMismatch).toBe(0);
      expect(maxHR).toBeLessThan(1e-9);
      expect(ntMismatch).toBe(0);
      expect(crMismatch).toBe(0);
      expect(lambdaMismatch).toBe(0); // the Erlang λ-Gibbs draw bit-identical
      expect(blMismatch).toBe(0);
      expect(nAcc).toBeGreaterThan(0);
    });
  }
});

// ============================================================================
// §29 (Mode-2 × exponential-growth coalescent) — Ne(t)=Ne0·e^{−g·t} in place of the constant-Ne
// coalescent: density = −B(g)/Ne0 − (N−1)lnNe0 + g·Σ internalAges (B(g)=Σ C(k,2)·(e^{gb}−e^{ga})/g,
// small-g→w) + 1/Ne0~Exp hyperprior + g~Normal(0,σ_g) prior; the conjugate Ne0-Gibbs (Erlang shape N,
// WITH reciprocal, conditioning on B(g)) + the ADDITIVE symmetric g-slide (σ FIXED at exp(ln 0.3) —
// the slide's adapt guards isBurnIn ⇒ never fires at burnIn=0).  N=120 (>99) confirms NO spurious
// adaptation.  G0=0 start exercises the small-g B(0)=S branch (the g→0 anchor); the slide then explores
// general g.  Same dated chain vs runMCMC over 4/6/8-taxon × DNA/protein.  betaPower:1.
// ============================================================================
describe('§29 (Mode-2 × growth-exp) — dated exp-growth-coalescent×strict chain over 4/6/8-taxon × DNA/protein == runMCMC', () => {
  const mod = getWasmModuleSync() as unknown as { engine_move_chain?: (...a: unknown[]) => string } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const SEED = 494949, N = 120, NE0 = 1.0, G0 = 0.0, M = 0.15, SIGMA = 0.6, D = 0.6, GAP = 0.3;
  const NE_RATE = 1.0, G_SD = 1.0, SLIDE_SIGMA = 0.3;
  function datedSlots(h: History): { root: number; times: Map<number, number>; rates: Map<import('../tree').BranchKey, number> } {
    const root = canonicalRoot(h.tree);
    const shared = Math.exp(M);
    const times = new Map<number, number>();
    const assign = (n: number): number => {
      const cached = times.get(n);
      if (cached !== undefined) return cached;
      if (degree(n, h.tree) <= 1) { times.set(n, 0); return 0; }
      let mx = 0;
      for (const c of Children(n, h.tree, root)) mx = Math.max(mx, assign(c));
      const t = mx + GAP; times.set(n, t); return t;
    };
    assign(root);
    for (const n of GetTreeNodes(h.tree)) if (!times.has(n)) times.set(n, 0);
    const rates = new Map([...h.tree].map(bk => [bk, shared] as const));
    return { root, times, rates };
  }

  for (const cse of CASES) {
    test(`${cse.name}: dated growth-exp chain matches runMCMC (final ages/rates/Ne0/g + branch lengths bit-identical)`, async () => {
      const h0 = cse.hist();
      const rm = cse.rm();
      const { root, times, rates } = datedSlots(h0);
      const slots = new Map<string, StateSlot>([
        ['tree.nodeTimes', nodeTimesStateSlot(times)],
        ['tree.clockRates', clockRatesStateSlot(rates)],
        ['tree.root', rootStateSlot(root)],
        ['growth.Ne0', { kind: 'RealArray', value: [NE0] }],
        ['growth.growthRate', { kind: 'RealArray', value: [G0] }],
      ]);
      const moves: LogTargetTerm = {
        name: 'm2moves', stateSchema: [], requiredConstraints: {}, logProb: () => 0,
        operators: [nodeHeightSlideOp(), timesScalingOp({ logScaleBound: D }), rootHeightSlideOp({ logScaleBound: D }), upDownOp({ logScaleBound: D, strict: true })],
        sampleInitial: () => new Map<string, StateSlot>(),
      };
      const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
      const result = await runMCMC(h0, {
        seed: SEED, numIterations: N, params: { sub: rm, indel: INDEL },
        betaPower: 1, bandWidth: Infinity, thinning: 1, burnIn: 0, skipSampledHistoriesStorage: true,
        moveWeights: {
          treeScale: 0, branchSlide: 0, alignSubtree: 0, alignBranch: 0, alignNode: 0, pruneGraft: 0,
          pruneGraftAlign: 0, nni: 0, nniAlign: 0, reattachMtm: 0, sliceBranch: 0, slideNode: 0,
        } as Record<string, number>,
        resumeExtra: slots,
        priorTerms: [growthCoalescentExpTerm({ neHyperRate: NE_RATE, growthRateSd: G_SD, initialNe0: NE0, initialGrowthRate: G0, initialSigma: SLIDE_SIGMA, ne0Weight: 1, growthRateWeight: 1 }), strictClockTerm({ logMean: M, logSd: SIGMA }), moves],
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        onProposal: (_a: any, _b: any, _iter: number, moveType: string, accepted: boolean, _c: any, _d: any, logHR?: number) => {
          rec.push({ moveType, logHR: logHR ?? -Infinity, accepted });
        },
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
      } as any);
      expect(rec.length).toBe(N);

      const { q, pi } = qFlatAndPi(rm);
      const ntArr = [...times.entries()].map(([n, t]) => [n, t]);
      const crArr = [...rates.entries()].map(([bk, r]) => { const [lo, hi] = parseBranch(bk); return [lo, hi, r]; });
      const mode2Json = JSON.stringify({
        root, node_times: ntArr, clock_rates: crArr,
        tree_prior_kind: 'growth_exp',
        ne: 1.0, sample_ne: false, ne_hyper_rate: 1.0,
        growth_ne0: NE0, growth_rate: G0, sample_growth: true, growth_ne_hyper_rate: NE_RATE,
        growth_rate_sd: G_SD, growth_slide_sigma: SLIDE_SIGMA, w_growth_ne0_gibbs: 1, w_growth_rate_slide: 1,
        clock_log_mean: M, clock_log_sd: SIGMA,
        w_node_height: 1, w_times_scaling: 1, w_root_height: 1, w_up_down: 1, w_ne_gibbs: 0,
        time_log_scale_bound: D, ud_log_scale_bound: D,
        ucln: false,
      });
      const args = [serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N,
        0, 0, 0.1, 0, 0, 0, 0, 0, 0, 0, 0, 0.5, 0, 2, Infinity, Infinity, 0, 4, 1, 0, 0, 0, true, '', '', '',
        new Uint32Array(0), new Uint32Array(0), mode2Json];
      const out = JSON.parse(mod.engine_move_chain!(...args, false, '', '', '', '', '', '', '', '', '', '', '', Infinity, false, 0, false, '', '', '')) as {
        trace: { move_type: number; log_hr: number; accepted: boolean }[];
        final_branch_lengths: [number, number, number][];
        final_node_times: [number, number][] | null;
        final_clock_rates: [number, number, number][] | null;
        final_tree_prior_params: number[];
      };
      expect(out.trace.length).toBe(N);
      const mtName = (t: number) => (t === 0 ? 'treeScale' : t === 1 ? 'branchSlide' : 'termOperator');
      let maxHR = 0, mtMismatch = 0, accMismatch = 0, nAcc = 0;
      const codeCounts: Record<number, number> = {};
      for (let i = 0; i < N; i++) {
        codeCounts[out.trace[i].move_type] = (codeCounts[out.trace[i].move_type] ?? 0) + 1;
        if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
        if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
        if (Number.isFinite(out.trace[i].log_hr) && Number.isFinite(rec[i].logHR)) maxHR = Math.max(maxHR, Math.abs(out.trace[i].log_hr - rec[i].logHR));
        else if (Number.isFinite(out.trace[i].log_hr) !== Number.isFinite(rec[i].logHR)) accMismatch++;
        if (out.trace[i].accepted) nAcc++;
      }
      const tsNodeTimes = nodeTimesFromState(result.finalExtra)!;
      const tsClockRates = clockRatesFromState(result.finalExtra)!;
      const tsNe0 = (result.finalExtra.get('growth.Ne0') as { value: number[] }).value[0];
      const tsG = (result.finalExtra.get('growth.growthRate') as { value: number[] }).value[0];
      let ntMismatch = 0;
      for (const [n, t] of out.final_node_times!) if (tsNodeTimes.get(n) !== t) ntMismatch++;
      let crMismatch = 0;
      for (const [lo, hi, r] of out.final_clock_rates!) if (tsClockRates.get(makeBranchKey(lo, hi)) !== r) crMismatch++;
      const ne0Mismatch = out.final_tree_prior_params[0] !== tsNe0 ? 1 : 0;
      const gMismatch = out.final_tree_prior_params[1] !== tsG ? 1 : 0;
      let blMismatch = 0;
      for (const [lo, hi, len] of out.final_branch_lengths) {
        if (result.finalHistory.branchLength.get(makeBranchKey(lo, hi)) !== len) blMismatch++;
      }
      // eslint-disable-next-line no-console
      console.log(`[Mode2 growthExp ${cse.name}] N=${N} accepted=${nAcc} codes=${JSON.stringify(codeCounts)} mtMismatch=${mtMismatch} accMismatch=${accMismatch} maxHRΔ=${maxHR.toExponential(2)} ntMismatch=${ntMismatch} crMismatch=${crMismatch} ne0Mismatch=${ne0Mismatch} gMismatch=${gMismatch} blMismatch=${blMismatch} tsNe0=${tsNe0.toFixed(6)} tsG=${tsG.toFixed(6)}`);
      expect(mtMismatch).toBe(0);
      expect(accMismatch).toBe(0);
      expect(maxHR).toBeLessThan(1e-9);
      expect(ntMismatch).toBe(0);
      expect(crMismatch).toBe(0);
      expect(ne0Mismatch).toBe(0); // the exp-growth Ne0-Gibbs (Erlang, conditions on B(g)) bit-identical
      expect(gMismatch).toBe(0);   // the additive g-slide (fixed-σ Box-Muller) bit-identical
      expect(blMismatch).toBe(0);
      expect(nAcc).toBeGreaterThan(0);
      expect(Math.abs(tsG) > 0).toBe(true); // g actually moved off 0 (general-g branch exercised)
    });
  }
});

// ============================================================================
// §29 (Mode-2 × logistic-growth coalescent) — Ne(t)=K/(1+q·e^{−g·t}), q=(K−N0)/N0: the logistic
// interval integral in the STABLE expm1 form (|g|<1e-8→(b−a)/N0), + 1/N0~Exp + 1/K~Exp + g~Normal
// priors; the two MULTIPLICATIVE N0/K slides (PositiveScalarSlide, Jacobian logHR) + the shared
// additive g-slide.  N=120 (>99).  G0=0 start exercises the small-g (b−a)/N0 branch; the slides then
// explore general g / N0 / K.  Same dated chain vs runMCMC over 4/6/8-taxon × DNA/protein.  betaPower:1.
// ============================================================================
describe('§29 (Mode-2 × growth-logistic) — dated logistic-growth-coalescent×strict chain over 4/6/8-taxon × DNA/protein == runMCMC', () => {
  const mod = getWasmModuleSync() as unknown as { engine_move_chain?: (...a: unknown[]) => string } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const SEED = 606060, N = 120, N0_0 = 1.0, K0 = 2.0, G0 = 0.0, M = 0.15, SIGMA = 0.6, D = 0.6, GAP = 0.3;
  const N0_RATE = 1.0, K_RATE = 1.0, G_SD = 1.0, SLIDE_SIGMA = 0.3;
  function datedSlots(h: History): { root: number; times: Map<number, number>; rates: Map<import('../tree').BranchKey, number> } {
    const root = canonicalRoot(h.tree);
    const shared = Math.exp(M);
    const times = new Map<number, number>();
    const assign = (n: number): number => {
      const cached = times.get(n);
      if (cached !== undefined) return cached;
      if (degree(n, h.tree) <= 1) { times.set(n, 0); return 0; }
      let mx = 0;
      for (const c of Children(n, h.tree, root)) mx = Math.max(mx, assign(c));
      const t = mx + GAP; times.set(n, t); return t;
    };
    assign(root);
    for (const n of GetTreeNodes(h.tree)) if (!times.has(n)) times.set(n, 0);
    const rates = new Map([...h.tree].map(bk => [bk, shared] as const));
    return { root, times, rates };
  }

  for (const cse of CASES) {
    test(`${cse.name}: dated growth-logistic chain matches runMCMC (final ages/rates/N0/K/g + branch lengths bit-identical)`, async () => {
      const h0 = cse.hist();
      const rm = cse.rm();
      const { root, times, rates } = datedSlots(h0);
      const slots = new Map<string, StateSlot>([
        ['tree.nodeTimes', nodeTimesStateSlot(times)],
        ['tree.clockRates', clockRatesStateSlot(rates)],
        ['tree.root', rootStateSlot(root)],
        ['growth.N0', { kind: 'RealArray', value: [N0_0] }],
        ['growth.K', { kind: 'RealArray', value: [K0] }],
        ['growth.growthRate', { kind: 'RealArray', value: [G0] }],
      ]);
      const moves: LogTargetTerm = {
        name: 'm2moves', stateSchema: [], requiredConstraints: {}, logProb: () => 0,
        operators: [nodeHeightSlideOp(), timesScalingOp({ logScaleBound: D }), rootHeightSlideOp({ logScaleBound: D }), upDownOp({ logScaleBound: D, strict: true })],
        sampleInitial: () => new Map<string, StateSlot>(),
      };
      const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
      const result = await runMCMC(h0, {
        seed: SEED, numIterations: N, params: { sub: rm, indel: INDEL },
        betaPower: 1, bandWidth: Infinity, thinning: 1, burnIn: 0, skipSampledHistoriesStorage: true,
        moveWeights: {
          treeScale: 0, branchSlide: 0, alignSubtree: 0, alignBranch: 0, alignNode: 0, pruneGraft: 0,
          pruneGraftAlign: 0, nni: 0, nniAlign: 0, reattachMtm: 0, sliceBranch: 0, slideNode: 0,
        } as Record<string, number>,
        resumeExtra: slots,
        priorTerms: [growthCoalescentLogisticTerm({ n0HyperRate: N0_RATE, kHyperRate: K_RATE, growthRateSd: G_SD, initialN0: N0_0, initialK: K0, initialGrowthRate: G0, initialSigma: SLIDE_SIGMA, n0Weight: 1, kWeight: 1, growthRateWeight: 1 }), strictClockTerm({ logMean: M, logSd: SIGMA }), moves],
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        onProposal: (_a: any, _b: any, _iter: number, moveType: string, accepted: boolean, _c: any, _d: any, logHR?: number) => {
          rec.push({ moveType, logHR: logHR ?? -Infinity, accepted });
        },
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
      } as any);
      expect(rec.length).toBe(N);

      const { q, pi } = qFlatAndPi(rm);
      const ntArr = [...times.entries()].map(([n, t]) => [n, t]);
      const crArr = [...rates.entries()].map(([bk, r]) => { const [lo, hi] = parseBranch(bk); return [lo, hi, r]; });
      const mode2Json = JSON.stringify({
        root, node_times: ntArr, clock_rates: crArr,
        tree_prior_kind: 'growth_logistic',
        ne: 1.0, sample_ne: false, ne_hyper_rate: 1.0,
        growth_n0: N0_0, growth_k: K0, growth_rate: G0, sample_growth: true,
        growth_n0_hyper_rate: N0_RATE, growth_k_hyper_rate: K_RATE, growth_rate_sd: G_SD, growth_slide_sigma: SLIDE_SIGMA,
        w_growth_n0_slide: 1, w_growth_k_slide: 1, w_growth_rate_slide: 1,
        clock_log_mean: M, clock_log_sd: SIGMA,
        w_node_height: 1, w_times_scaling: 1, w_root_height: 1, w_up_down: 1, w_ne_gibbs: 0,
        time_log_scale_bound: D, ud_log_scale_bound: D,
        ucln: false,
      });
      const args = [serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N,
        0, 0, 0.1, 0, 0, 0, 0, 0, 0, 0, 0, 0.5, 0, 2, Infinity, Infinity, 0, 4, 1, 0, 0, 0, true, '', '', '',
        new Uint32Array(0), new Uint32Array(0), mode2Json];
      const out = JSON.parse(mod.engine_move_chain!(...args, false, '', '', '', '', '', '', '', '', '', '', '', Infinity, false, 0, false, '', '', '')) as {
        trace: { move_type: number; log_hr: number; accepted: boolean }[];
        final_branch_lengths: [number, number, number][];
        final_node_times: [number, number][] | null;
        final_clock_rates: [number, number, number][] | null;
        final_tree_prior_params: number[];
      };
      expect(out.trace.length).toBe(N);
      const mtName = (t: number) => (t === 0 ? 'treeScale' : t === 1 ? 'branchSlide' : 'termOperator');
      let maxHR = 0, mtMismatch = 0, accMismatch = 0, nAcc = 0;
      const codeCounts: Record<number, number> = {};
      for (let i = 0; i < N; i++) {
        codeCounts[out.trace[i].move_type] = (codeCounts[out.trace[i].move_type] ?? 0) + 1;
        if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
        if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
        if (Number.isFinite(out.trace[i].log_hr) && Number.isFinite(rec[i].logHR)) maxHR = Math.max(maxHR, Math.abs(out.trace[i].log_hr - rec[i].logHR));
        else if (Number.isFinite(out.trace[i].log_hr) !== Number.isFinite(rec[i].logHR)) accMismatch++;
        if (out.trace[i].accepted) nAcc++;
      }
      const tsNodeTimes = nodeTimesFromState(result.finalExtra)!;
      const tsClockRates = clockRatesFromState(result.finalExtra)!;
      const tsN0 = (result.finalExtra.get('growth.N0') as { value: number[] }).value[0];
      const tsK = (result.finalExtra.get('growth.K') as { value: number[] }).value[0];
      const tsG = (result.finalExtra.get('growth.growthRate') as { value: number[] }).value[0];
      let ntMismatch = 0;
      for (const [n, t] of out.final_node_times!) if (tsNodeTimes.get(n) !== t) ntMismatch++;
      let crMismatch = 0;
      for (const [lo, hi, r] of out.final_clock_rates!) if (tsClockRates.get(makeBranchKey(lo, hi)) !== r) crMismatch++;
      const n0Mismatch = out.final_tree_prior_params[0] !== tsN0 ? 1 : 0;
      const kMismatch = out.final_tree_prior_params[1] !== tsK ? 1 : 0;
      const gMismatch = out.final_tree_prior_params[2] !== tsG ? 1 : 0;
      let blMismatch = 0;
      for (const [lo, hi, len] of out.final_branch_lengths) {
        if (result.finalHistory.branchLength.get(makeBranchKey(lo, hi)) !== len) blMismatch++;
      }
      // eslint-disable-next-line no-console
      console.log(`[Mode2 growthLog ${cse.name}] N=${N} accepted=${nAcc} codes=${JSON.stringify(codeCounts)} mtMismatch=${mtMismatch} accMismatch=${accMismatch} maxHRΔ=${maxHR.toExponential(2)} ntMismatch=${ntMismatch} crMismatch=${crMismatch} n0Mismatch=${n0Mismatch} kMismatch=${kMismatch} gMismatch=${gMismatch} blMismatch=${blMismatch} tsN0=${tsN0.toFixed(6)} tsK=${tsK.toFixed(6)} tsG=${tsG.toFixed(6)}`);
      expect(mtMismatch).toBe(0);
      expect(accMismatch).toBe(0);
      expect(maxHR).toBeLessThan(1e-9);
      expect(ntMismatch).toBe(0);
      expect(crMismatch).toBe(0);
      expect(n0Mismatch).toBe(0); // the N0 multiplicative slide bit-identical
      expect(kMismatch).toBe(0);  // the K multiplicative slide bit-identical
      expect(gMismatch).toBe(0);  // the additive g-slide bit-identical
      expect(blMismatch).toBe(0);
      expect(nAcc).toBeGreaterThan(0);
    });
  }
});

// ============================================================================
// §29 (Mode-2 × constant-rate birth-death) — the crBD tree prior (reparam d=λ−μ, ε=μ/λ): density
// N·lnρ+(N−1)·lnλ+Σ bdLogP1(t)+bdLogP1(rootAge)−2ln(1−p0(rootAge)) + d~Exp + ε~Uniform + rootAge~Exp;
// the MULTIPLICATIVE d-slide + the LOGIT ε-slide (both σ FIXED — adapt guards isBurnIn).  Start ε=0.5
// (μ>0) ⇒ the general crBD density; the slides explore.  N=120.  Same dated chain vs runMCMC over
// 4/6/8-taxon × DNA/protein.  betaPower:1.
// ============================================================================
describe('§29 (Mode-2 × crBD) — dated constant-rate-birth-death×strict chain over 4/6/8-taxon × DNA/protein == runMCMC', () => {
  const mod = getWasmModuleSync() as unknown as { engine_move_chain?: (...a: unknown[]) => string } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const SEED = 717273, N = 120, D0 = 1.0, EPS0 = 0.5, M = 0.15, SIGMA = 0.6, D = 0.6, GAP = 0.3;
  const D_RATE = 1.0, RHO = 1.0, ROOT_RATE = 1.0, SLIDE_SIGMA = 0.3;
  function datedSlots(h: History): { root: number; times: Map<number, number>; rates: Map<import('../tree').BranchKey, number> } {
    const root = canonicalRoot(h.tree);
    const shared = Math.exp(M);
    const times = new Map<number, number>();
    const assign = (n: number): number => {
      const cached = times.get(n);
      if (cached !== undefined) return cached;
      if (degree(n, h.tree) <= 1) { times.set(n, 0); return 0; }
      let mx = 0;
      for (const c of Children(n, h.tree, root)) mx = Math.max(mx, assign(c));
      const t = mx + GAP; times.set(n, t); return t;
    };
    assign(root);
    for (const n of GetTreeNodes(h.tree)) if (!times.has(n)) times.set(n, 0);
    const rates = new Map([...h.tree].map(bk => [bk, shared] as const));
    return { root, times, rates };
  }

  for (const cse of CASES) {
    test(`${cse.name}: dated crBD chain matches runMCMC (final ages/rates/d/ε + branch lengths bit-identical)`, async () => {
      const h0 = cse.hist();
      const rm = cse.rm();
      const { root, times, rates } = datedSlots(h0);
      const slots = new Map<string, StateSlot>([
        ['tree.nodeTimes', nodeTimesStateSlot(times)],
        ['tree.clockRates', clockRatesStateSlot(rates)],
        ['tree.root', rootStateSlot(root)],
        ['bd.diversification', { kind: 'RealArray', value: [D0] }],
        ['bd.turnover', { kind: 'RealArray', value: [EPS0] }],
      ]);
      const moves: LogTargetTerm = {
        name: 'm2moves', stateSchema: [], requiredConstraints: {}, logProb: () => 0,
        operators: [nodeHeightSlideOp(), timesScalingOp({ logScaleBound: D }), rootHeightSlideOp({ logScaleBound: D }), upDownOp({ logScaleBound: D, strict: true })],
        sampleInitial: () => new Map<string, StateSlot>(),
      };
      const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
      const result = await runMCMC(h0, {
        seed: SEED, numIterations: N, params: { sub: rm, indel: INDEL },
        betaPower: 1, bandWidth: Infinity, thinning: 1, burnIn: 0, skipSampledHistoriesStorage: true,
        moveWeights: {
          treeScale: 0, branchSlide: 0, alignSubtree: 0, alignBranch: 0, alignNode: 0, pruneGraft: 0,
          pruneGraftAlign: 0, nni: 0, nniAlign: 0, reattachMtm: 0, sliceBranch: 0, slideNode: 0,
        } as Record<string, number>,
        resumeExtra: slots,
        priorTerms: [birthDeathTerm({ diversificationPriorRate: D_RATE, samplingFraction: RHO, conditionOnSurvival: true, rootAgePriorRate: ROOT_RATE, initialDiversification: D0, initialTurnover: EPS0, initialSigma: SLIDE_SIGMA, diversificationWeight: 1, turnoverWeight: 1 }), strictClockTerm({ logMean: M, logSd: SIGMA }), moves],
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        onProposal: (_a: any, _b: any, _iter: number, moveType: string, accepted: boolean, _c: any, _d: any, logHR?: number) => {
          rec.push({ moveType, logHR: logHR ?? -Infinity, accepted });
        },
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
      } as any);
      expect(rec.length).toBe(N);

      const { q, pi } = qFlatAndPi(rm);
      const ntArr = [...times.entries()].map(([n, t]) => [n, t]);
      const crArr = [...rates.entries()].map(([bk, r]) => { const [lo, hi] = parseBranch(bk); return [lo, hi, r]; });
      const mode2Json = JSON.stringify({
        root, node_times: ntArr, clock_rates: crArr,
        tree_prior_kind: 'birth_death',
        ne: 1.0, sample_ne: false, ne_hyper_rate: 1.0,
        bd_diversification: D0, bd_turnover: EPS0, sample_bd: true,
        bd_diversification_prior_rate: D_RATE, bd_rho: RHO, bd_condition_on_survival: true, bd_root_age_prior_rate: ROOT_RATE,
        bd_slide_sigma: SLIDE_SIGMA, w_bd_diversification_slide: 1, w_bd_turnover_slide: 1,
        clock_log_mean: M, clock_log_sd: SIGMA,
        w_node_height: 1, w_times_scaling: 1, w_root_height: 1, w_up_down: 1, w_ne_gibbs: 0,
        time_log_scale_bound: D, ud_log_scale_bound: D,
        ucln: false,
      });
      const args = [serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N,
        0, 0, 0.1, 0, 0, 0, 0, 0, 0, 0, 0, 0.5, 0, 2, Infinity, Infinity, 0, 4, 1, 0, 0, 0, true, '', '', '',
        new Uint32Array(0), new Uint32Array(0), mode2Json];
      const out = JSON.parse(mod.engine_move_chain!(...args, false, '', '', '', '', '', '', '', '', '', '', '', Infinity, false, 0, false, '', '', '')) as {
        trace: { move_type: number; log_hr: number; accepted: boolean }[];
        final_branch_lengths: [number, number, number][];
        final_node_times: [number, number][] | null;
        final_clock_rates: [number, number, number][] | null;
        final_tree_prior_params: number[];
      };
      expect(out.trace.length).toBe(N);
      const mtName = (t: number) => (t === 0 ? 'treeScale' : t === 1 ? 'branchSlide' : 'termOperator');
      let maxHR = 0, mtMismatch = 0, accMismatch = 0, nAcc = 0;
      const codeCounts: Record<number, number> = {};
      for (let i = 0; i < N; i++) {
        codeCounts[out.trace[i].move_type] = (codeCounts[out.trace[i].move_type] ?? 0) + 1;
        if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
        if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
        if (Number.isFinite(out.trace[i].log_hr) && Number.isFinite(rec[i].logHR)) maxHR = Math.max(maxHR, Math.abs(out.trace[i].log_hr - rec[i].logHR));
        else if (Number.isFinite(out.trace[i].log_hr) !== Number.isFinite(rec[i].logHR)) accMismatch++;
        if (out.trace[i].accepted) nAcc++;
      }
      const tsNodeTimes = nodeTimesFromState(result.finalExtra)!;
      const tsClockRates = clockRatesFromState(result.finalExtra)!;
      const tsD = (result.finalExtra.get('bd.diversification') as { value: number[] }).value[0];
      const tsEps = (result.finalExtra.get('bd.turnover') as { value: number[] }).value[0];
      let ntMismatch = 0;
      for (const [n, t] of out.final_node_times!) if (tsNodeTimes.get(n) !== t) ntMismatch++;
      let crMismatch = 0;
      for (const [lo, hi, r] of out.final_clock_rates!) if (tsClockRates.get(makeBranchKey(lo, hi)) !== r) crMismatch++;
      const dMismatch = out.final_tree_prior_params[0] !== tsD ? 1 : 0;
      const epsMismatch = out.final_tree_prior_params[1] !== tsEps ? 1 : 0;
      let blMismatch = 0;
      for (const [lo, hi, len] of out.final_branch_lengths) {
        if (result.finalHistory.branchLength.get(makeBranchKey(lo, hi)) !== len) blMismatch++;
      }
      // eslint-disable-next-line no-console
      console.log(`[Mode2 crBD ${cse.name}] N=${N} accepted=${nAcc} codes=${JSON.stringify(codeCounts)} mtMismatch=${mtMismatch} accMismatch=${accMismatch} maxHRΔ=${maxHR.toExponential(2)} ntMismatch=${ntMismatch} crMismatch=${crMismatch} dMismatch=${dMismatch} epsMismatch=${epsMismatch} blMismatch=${blMismatch} tsD=${tsD.toFixed(6)} tsEps=${tsEps.toFixed(6)}`);
      expect(mtMismatch).toBe(0);
      expect(accMismatch).toBe(0);
      expect(maxHR).toBeLessThan(1e-9);
      expect(ntMismatch).toBe(0);
      expect(crMismatch).toBe(0);
      expect(dMismatch).toBe(0);   // the multiplicative d-slide bit-identical
      expect(epsMismatch).toBe(0); // the logit ε-slide bit-identical
      expect(blMismatch).toBe(0);
      expect(nAcc).toBeGreaterThan(0);
    });
  }
});

// ============================================================================
// §29 (Mode-2 × FBD) — the fossilised birth-death (serially-sampled, removal r=1) tree prior: crBD's
// (d,ε) reparam + serial sampling rate ψ, with DATED (serial) tips at age>0.  Density via fbdC1C2/E/logQ
// (\eqref{eq:fbddensity}); the two crBD slides (d,ε; reused arms) + the ψ mult-slide.  Uses SERIAL tips
// (odd-indexed leaves at distinct ages < GAP; even-indexed extant at 0) so ψ is non-vacuous, and the
// serial-tip Σ log q(y) sum exercises the node-id-ordered accumulation.  N=120.  Same dated chain vs
// runMCMC over 4/6/8-taxon × DNA/protein.  betaPower:1.  Anchor ψ=0,ρ=1 ⇒ crBD (structural).
// ============================================================================
describe('§29 (Mode-2 × FBD) — dated fossilised-birth-death×strict chain (SERIAL tips) over 4/6/8-taxon × DNA/protein == runMCMC', () => {
  const mod = getWasmModuleSync() as unknown as { engine_move_chain?: (...a: unknown[]) => string } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const SEED = 838485, N = 120, D0 = 1.0, EPS0 = 0.5, PSI0 = 0.5, M = 0.15, SIGMA = 0.6, D = 0.6, GAP = 0.5;
  const D_RATE = 1.0, PSI_RATE = 1.0, RHO = 1.0, ROOT_RATE = 1.0, SLIDE_SIGMA = 0.3;
  // Serial-tip dated slots: leaves sorted by node-id, ODD-indexed serial (distinct ages < GAP), EVEN
  // extant (age 0); internals = max(child)+GAP top-down ⇒ time-valid (parent > every serial tip).
  function datedSlots(h: History): { root: number; times: Map<number, number>; rates: Map<import('../tree').BranchKey, number> } {
    const root = canonicalRoot(h.tree);
    const shared = Math.exp(M);
    const leaves = [...GetTreeNodes(h.tree)].filter(n => degree(n, h.tree) <= 1).sort((a, b) => a - b);
    const leafAge = new Map<number, number>();
    let serialIdx = 0;
    leaves.forEach((n, i) => {
      if (i % 2 === 1) { leafAge.set(n, 0.05 + serialIdx * 0.03); serialIdx++; } // serial (< GAP=0.5)
      else leafAge.set(n, 0);                                                     // extant
    });
    const times = new Map<number, number>();
    const assign = (n: number): number => {
      const cached = times.get(n);
      if (cached !== undefined) return cached;
      if (degree(n, h.tree) <= 1) { const t = leafAge.get(n)!; times.set(n, t); return t; }
      let mx = 0;
      for (const c of Children(n, h.tree, root)) mx = Math.max(mx, assign(c));
      const t = mx + GAP; times.set(n, t); return t;
    };
    assign(root);
    for (const n of GetTreeNodes(h.tree)) if (!times.has(n)) times.set(n, 0);
    const rates = new Map([...h.tree].map(bk => [bk, shared] as const));
    return { root, times, rates };
  }

  for (const cse of CASES) {
    test(`${cse.name}: dated FBD chain matches runMCMC (final ages/rates/d/ε/ψ + branch lengths bit-identical)`, async () => {
      const h0 = cse.hist();
      const rm = cse.rm();
      const { root, times, rates } = datedSlots(h0);
      const slots = new Map<string, StateSlot>([
        ['tree.nodeTimes', nodeTimesStateSlot(times)],
        ['tree.clockRates', clockRatesStateSlot(rates)],
        ['tree.root', rootStateSlot(root)],
        ['bd.diversification', { kind: 'RealArray', value: [D0] }],
        ['bd.turnover', { kind: 'RealArray', value: [EPS0] }],
        ['fbd.serialRate', { kind: 'RealArray', value: [PSI0] }],
      ]);
      const moves: LogTargetTerm = {
        name: 'm2moves', stateSchema: [], requiredConstraints: {}, logProb: () => 0,
        operators: [nodeHeightSlideOp(), timesScalingOp({ logScaleBound: D }), rootHeightSlideOp({ logScaleBound: D }), upDownOp({ logScaleBound: D, strict: true })],
        sampleInitial: () => new Map<string, StateSlot>(),
      };
      const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
      const result = await runMCMC(h0, {
        seed: SEED, numIterations: N, params: { sub: rm, indel: INDEL },
        betaPower: 1, bandWidth: Infinity, thinning: 1, burnIn: 0, skipSampledHistoriesStorage: true,
        moveWeights: {
          treeScale: 0, branchSlide: 0, alignSubtree: 0, alignBranch: 0, alignNode: 0, pruneGraft: 0,
          pruneGraftAlign: 0, nni: 0, nniAlign: 0, reattachMtm: 0, sliceBranch: 0, slideNode: 0,
        } as Record<string, number>,
        resumeExtra: slots,
        priorTerms: [fbdTerm({ diversificationPriorRate: D_RATE, serialRatePriorRate: PSI_RATE, samplingFraction: RHO, conditionOnSampling: true, rootAgePriorRate: ROOT_RATE, initialDiversification: D0, initialTurnover: EPS0, initialSerialRate: PSI0, initialSigma: SLIDE_SIGMA, diversificationWeight: 1, turnoverWeight: 1, serialRateWeight: 1, removalProb: 1 }), strictClockTerm({ logMean: M, logSd: SIGMA }), moves],
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        onProposal: (_a: any, _b: any, _iter: number, moveType: string, accepted: boolean, _c: any, _d: any, logHR?: number) => {
          rec.push({ moveType, logHR: logHR ?? -Infinity, accepted });
        },
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
      } as any);
      expect(rec.length).toBe(N);

      const { q, pi } = qFlatAndPi(rm);
      const ntArr = [...times.entries()].map(([n, t]) => [n, t]);
      const crArr = [...rates.entries()].map(([bk, r]) => { const [lo, hi] = parseBranch(bk); return [lo, hi, r]; });
      const mode2Json = JSON.stringify({
        root, node_times: ntArr, clock_rates: crArr,
        tree_prior_kind: 'fbd',
        ne: 1.0, sample_ne: false, ne_hyper_rate: 1.0,
        bd_diversification: D0, bd_turnover: EPS0, sample_bd: false,
        bd_diversification_prior_rate: D_RATE, bd_rho: RHO, bd_condition_on_survival: false, bd_root_age_prior_rate: ROOT_RATE,
        bd_slide_sigma: SLIDE_SIGMA, w_bd_diversification_slide: 1, w_bd_turnover_slide: 1,
        fbd_serial_rate: PSI0, sample_fbd: true, fbd_serial_rate_prior_rate: PSI_RATE, fbd_condition_on_sampling: true,
        w_fbd_serial_rate_slide: 1,
        clock_log_mean: M, clock_log_sd: SIGMA,
        w_node_height: 1, w_times_scaling: 1, w_root_height: 1, w_up_down: 1, w_ne_gibbs: 0,
        time_log_scale_bound: D, ud_log_scale_bound: D,
        ucln: false,
      });
      const args = [serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N,
        0, 0, 0.1, 0, 0, 0, 0, 0, 0, 0, 0, 0.5, 0, 2, Infinity, Infinity, 0, 4, 1, 0, 0, 0, true, '', '', '',
        new Uint32Array(0), new Uint32Array(0), mode2Json];
      const out = JSON.parse(mod.engine_move_chain!(...args, false, '', '', '', '', '', '', '', '', '', '', '', Infinity, false, 0, false, '', '', '')) as {
        trace: { move_type: number; log_hr: number; accepted: boolean }[];
        final_branch_lengths: [number, number, number][];
        final_node_times: [number, number][] | null;
        final_clock_rates: [number, number, number][] | null;
        final_tree_prior_params: number[];
      };
      expect(out.trace.length).toBe(N);
      const mtName = (t: number) => (t === 0 ? 'treeScale' : t === 1 ? 'branchSlide' : 'termOperator');
      let maxHR = 0, mtMismatch = 0, accMismatch = 0, nAcc = 0;
      const codeCounts: Record<number, number> = {};
      for (let i = 0; i < N; i++) {
        codeCounts[out.trace[i].move_type] = (codeCounts[out.trace[i].move_type] ?? 0) + 1;
        if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
        if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
        if (Number.isFinite(out.trace[i].log_hr) && Number.isFinite(rec[i].logHR)) maxHR = Math.max(maxHR, Math.abs(out.trace[i].log_hr - rec[i].logHR));
        else if (Number.isFinite(out.trace[i].log_hr) !== Number.isFinite(rec[i].logHR)) accMismatch++;
        if (out.trace[i].accepted) nAcc++;
      }
      const tsNodeTimes = nodeTimesFromState(result.finalExtra)!;
      const tsClockRates = clockRatesFromState(result.finalExtra)!;
      const tsD = (result.finalExtra.get('bd.diversification') as { value: number[] }).value[0];
      const tsEps = (result.finalExtra.get('bd.turnover') as { value: number[] }).value[0];
      const tsPsi = (result.finalExtra.get('fbd.serialRate') as { value: number[] }).value[0];
      let ntMismatch = 0;
      for (const [n, t] of out.final_node_times!) if (tsNodeTimes.get(n) !== t) ntMismatch++;
      let crMismatch = 0;
      for (const [lo, hi, r] of out.final_clock_rates!) if (tsClockRates.get(makeBranchKey(lo, hi)) !== r) crMismatch++;
      const dMismatch = out.final_tree_prior_params[0] !== tsD ? 1 : 0;
      const epsMismatch = out.final_tree_prior_params[1] !== tsEps ? 1 : 0;
      const psiMismatch = out.final_tree_prior_params[2] !== tsPsi ? 1 : 0;
      let blMismatch = 0;
      for (const [lo, hi, len] of out.final_branch_lengths) {
        if (result.finalHistory.branchLength.get(makeBranchKey(lo, hi)) !== len) blMismatch++;
      }
      // eslint-disable-next-line no-console
      console.log(`[Mode2 FBD ${cse.name}] N=${N} accepted=${nAcc} codes=${JSON.stringify(codeCounts)} mtMismatch=${mtMismatch} accMismatch=${accMismatch} maxHRΔ=${maxHR.toExponential(2)} ntMismatch=${ntMismatch} crMismatch=${crMismatch} dMismatch=${dMismatch} epsMismatch=${epsMismatch} psiMismatch=${psiMismatch} blMismatch=${blMismatch} tsD=${tsD.toFixed(6)} tsEps=${tsEps.toFixed(6)} tsPsi=${tsPsi.toFixed(6)}`);
      expect(mtMismatch).toBe(0);
      expect(accMismatch).toBe(0);
      expect(maxHR).toBeLessThan(1e-9);
      expect(ntMismatch).toBe(0);
      expect(crMismatch).toBe(0);
      expect(dMismatch).toBe(0);
      expect(epsMismatch).toBe(0);
      expect(psiMismatch).toBe(0); // the ψ mult-slide bit-identical
      expect(blMismatch).toBe(0);
      expect(nAcc).toBeGreaterThan(0);
    });
  }
});

// ============================================================================
// §29 (Mode-2 × FBD sampled ancestors) — Inc 18.  The Gavryushkina removal-prob r<1 SA density
// (fbd_log_density_sa: serial-tip weight ψ(r+(1−r)E), SA weight ψ(1−r)) + the reversible-jump
// SampledAncestorToggle (MT=56) flipping a serial sample between a degree-1 terminal fossil and a
// degree-2 OBSERVED-INTERNAL sampled ancestor (the Rust peel scores it correctly — pinned by
// _diag_fbd_sa_engine_peel).  Uses a UCLN clock (the toggle's rate-1.0 new edges are valid per-edge,
// unlike a strict clock's all-rates-equal invariant).  N=120; betaPower:1.  Non-vacuous: the toggle
// is selected + accepted (leaf↔SA actually flips), and the final SA set is bit-identical to runMCMC.
// ============================================================================
describe('§29 (Mode-2 × FBD-SA) — dated FBD r<1 × UCLN chain with the sampled-ancestor toggle vs runMCMC', () => {
  const mod = getWasmModuleSync() as unknown as { engine_move_chain?: (...a: unknown[]) => string } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const SEED = 616263, N = 120, D0 = 1.0, EPS0 = 0.5, PSI0 = 0.5, M = 0.15, SIGMA = 0.6, D = 0.6, GAP = 0.5;
  const D_RATE = 1.0, PSI_RATE = 1.0, RHO = 1.0, ROOT_RATE = 1.0, SLIDE_SIGMA = 0.3, R_REMOVAL = 0.5;
  function datedSlots(h: History): { root: number; times: Map<number, number>; rates: Map<import('../tree').BranchKey, number> } {
    const root = canonicalRoot(h.tree);
    const shared = Math.exp(M);
    const leaves = [...GetTreeNodes(h.tree)].filter(n => degree(n, h.tree) <= 1).sort((a, b) => a - b);
    const leafAge = new Map<number, number>();
    let serialIdx = 0;
    leaves.forEach((n, i) => { if (i % 2 === 1) { leafAge.set(n, 0.05 + serialIdx * 0.03); serialIdx++; } else leafAge.set(n, 0); });
    const times = new Map<number, number>();
    const assign = (n: number): number => {
      const cached = times.get(n);
      if (cached !== undefined) return cached;
      if (degree(n, h.tree) <= 1) { const t = leafAge.get(n)!; times.set(n, t); return t; }
      let mx = 0;
      for (const c of Children(n, h.tree, root)) mx = Math.max(mx, assign(c));
      const t = mx + GAP; times.set(n, t); return t;
    };
    assign(root);
    for (const n of GetTreeNodes(h.tree)) if (!times.has(n)) times.set(n, 0);
    const rates = new Map([...h.tree].map(bk => [bk, shared] as const));
    return { root, times, rates };
  }

  for (const cse of CASES) {
    test(`${cse.name}: dated FBD-SA (r=0.5) × UCLN + SA toggle matches runMCMC (bit-identical, SA-set parity, non-vacuous)`, async () => {
      const h0 = cse.hist();
      const rm = cse.rm();
      const { root, times, rates } = datedSlots(h0);
      const slots = new Map<string, StateSlot>([
        ['tree.nodeTimes', nodeTimesStateSlot(times)],
        ['tree.clockRates', clockRatesStateSlot(rates)],
        ['tree.root', rootStateSlot(root)],
        ['bd.diversification', { kind: 'RealArray', value: [D0] }],
        ['bd.turnover', { kind: 'RealArray', value: [EPS0] }],
        ['fbd.serialRate', { kind: 'RealArray', value: [PSI0] }],
        ['fbd.sampledAncestors', { kind: 'IntegerArray', value: [] }], // no SAs at start
      ]);
      const timeMoves: LogTargetTerm = {
        name: 'timeMoves', stateSchema: [], requiredConstraints: {}, logProb: () => 0,
        operators: [nodeHeightSlideOp(), timesScalingOp({ logScaleBound: D }), rootHeightSlideOp({ logScaleBound: D })],
        sampleInitial: () => new Map<string, StateSlot>(),
      };
      const rateMoves: LogTargetTerm = {
        name: 'rateMoves', stateSchema: [], requiredConstraints: {}, logProb: () => 0,
        operators: [upDownOp({ logScaleBound: D, strict: false }), clockRateSlideOp({ logScaleBound: D }), clockRateSwapOp()],
        sampleInitial: () => new Map<string, StateSlot>(),
      };
      const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
      const result = await runMCMC(h0, {
        seed: SEED, numIterations: N, params: { sub: rm, indel: INDEL },
        betaPower: 1, bandWidth: Infinity, thinning: 1, burnIn: 0, skipSampledHistoriesStorage: true,
        moveWeights: {
          treeScale: 0, branchSlide: 0, alignSubtree: 0, alignBranch: 0, alignNode: 0, pruneGraft: 0,
          pruneGraftAlign: 0, nni: 0, nniAlign: 0, reattachMtm: 0, sliceBranch: 0, slideNode: 0,
        } as Record<string, number>,
        resumeExtra: slots,
        priorTerms: [fbdTerm({ diversificationPriorRate: D_RATE, serialRatePriorRate: PSI_RATE, samplingFraction: RHO, conditionOnSampling: true, rootAgePriorRate: ROOT_RATE, initialDiversification: D0, initialTurnover: EPS0, initialSerialRate: PSI0, initialSigma: SLIDE_SIGMA, diversificationWeight: 1, turnoverWeight: 1, serialRateWeight: 1, removalProb: R_REMOVAL, sampledAncestorWeight: 3 }), uclnClockTerm({ logMean: M, logSd: SIGMA }), timeMoves, rateMoves],
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        onProposal: (_a: any, _b: any, _iter: number, moveType: string, accepted: boolean, _c: any, _d: any, logHR?: number) => {
          rec.push({ moveType, logHR: logHR ?? -Infinity, accepted });
        },
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
      } as any);
      expect(rec.length).toBe(N);

      const { q, pi } = qFlatAndPi(rm);
      const ntArr = [...times.entries()].map(([n, t]) => [n, t]);
      const crArr = [...rates.entries()].map(([bk, r]) => { const [lo, hi] = parseBranch(bk); return [lo, hi, r]; });
      const mode2Json = JSON.stringify({
        root, node_times: ntArr, clock_rates: crArr,
        tree_prior_kind: 'fbd',
        ne: 1.0, sample_ne: false, ne_hyper_rate: 1.0,
        bd_diversification: D0, bd_turnover: EPS0, sample_bd: false,
        bd_diversification_prior_rate: D_RATE, bd_rho: RHO, bd_condition_on_survival: false, bd_root_age_prior_rate: ROOT_RATE,
        bd_slide_sigma: SLIDE_SIGMA, w_bd_diversification_slide: 1, w_bd_turnover_slide: 1,
        fbd_serial_rate: PSI0, sample_fbd: true, fbd_serial_rate_prior_rate: PSI_RATE, fbd_condition_on_sampling: true,
        w_fbd_serial_rate_slide: 1,
        fbd_removal_prob: R_REMOVAL, w_fbd_sa_toggle: 3, fbd_sampled_ancestors: [],
        clock_log_mean: M, clock_log_sd: SIGMA,
        w_node_height: 1, w_times_scaling: 1, w_root_height: 1, w_up_down: 1, w_ne_gibbs: 0,
        time_log_scale_bound: D, ud_log_scale_bound: D,
        ucln: true, clock_rate_log_scale_bound: D, w_clock_rate_slide: 1, w_clock_rate_swap: 1,
      });
      const args = [serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N,
        0, 0, 0.1, 0, 0, 0, 0, 0, 0, 0, 0, 0.5, 0, 2, Infinity, Infinity, 0, 4, 1, 0, 0, 0, true, '', '', '',
        new Uint32Array(0), new Uint32Array(0), mode2Json];
      const out = JSON.parse(mod.engine_move_chain!(...args, false, '', '', '', '', '', '', '', '', '', '', '', Infinity, false, 0, false, '', '', '')) as {
        trace: { move_type: number; log_hr: number; accepted: boolean }[];
        final_branch_lengths: [number, number, number][];
        final_node_times: [number, number][] | null;
        final_clock_rates: [number, number, number][] | null;
        final_tree_prior_params: number[];
        final_sampled_ancestors?: number[];
        final_seqs: [number, number[]][];
        final_edges: [number, number][];
      };
      expect(out.trace.length).toBe(N);
      const mtName = (t: number) => (t === 0 ? 'treeScale' : t === 1 ? 'branchSlide' : 'termOperator');
      let maxHR = 0, mtMismatch = 0, accMismatch = 0, nAcc = 0, saSel = 0, saAcc = 0;
      const codeCounts: Record<number, number> = {};
      for (let i = 0; i < N; i++) {
        codeCounts[out.trace[i].move_type] = (codeCounts[out.trace[i].move_type] ?? 0) + 1;
        if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
        if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
        if (Number.isFinite(out.trace[i].log_hr) && Number.isFinite(rec[i].logHR)) maxHR = Math.max(maxHR, Math.abs(out.trace[i].log_hr - rec[i].logHR));
        else if (Number.isFinite(out.trace[i].log_hr) !== Number.isFinite(rec[i].logHR)) accMismatch++;
        if (out.trace[i].accepted) nAcc++;
        if (out.trace[i].move_type === 56) { saSel++; if (out.trace[i].accepted) saAcc++; }
      }
      const tsNodeTimes = nodeTimesFromState(result.finalExtra)!;
      const tsClockRates = clockRatesFromState(result.finalExtra)!;
      let ntMismatch = 0; for (const [n, t] of out.final_node_times!) if (tsNodeTimes.get(n) !== t) ntMismatch++;
      let crMismatch = 0; for (const [lo, hi, r] of out.final_clock_rates!) if (tsClockRates.get(makeBranchKey(lo, hi)) !== r) crMismatch++;
      let blMismatch = 0; for (const [lo, hi, len] of out.final_branch_lengths) if (result.finalHistory.branchLength.get(makeBranchKey(lo, hi)) !== len) blMismatch++;
      // Final SA-set parity: engine (ascending) vs the runner's fbd.sampledAncestors slot (ascending).
      const tsSA = ((result.finalExtra.get('fbd.sampledAncestors') as { value: number[] } | undefined)?.value ?? []).slice().sort((a, b) => a - b);
      const rustSA = (out.final_sampled_ancestors ?? []).slice().sort((a, b) => a - b);
      const saMatch = tsSA.length === rustSA.length && tsSA.every((v, i) => v === rustSA[i]);
      // Final topology parity (a topology move — the branch-key SET must agree).
      const tsBK = new Set([...result.finalHistory.tree]);
      const rustBK = new Set(out.final_edges.map(([lo, hi]) => makeBranchKey(lo, hi)));
      let topoMismatch = tsBK.size !== rustBK.size ? 1 : 0;
      for (const bk of rustBK) if (!tsBK.has(bk)) topoMismatch++;
      // eslint-disable-next-line no-console
      console.log(`[Mode2 FBD-SA ${cse.name}] N=${N} accepted=${nAcc} codes=${JSON.stringify(codeCounts)} saSel=${saSel} saAcc=${saAcc} mtMismatch=${mtMismatch} accMismatch=${accMismatch} maxHRΔ=${maxHR.toExponential(2)} nt/cr/bl/topo=${ntMismatch}/${crMismatch}/${blMismatch}/${topoMismatch} saMatch=${saMatch} tsSA=${JSON.stringify(tsSA)} rustSA=${JSON.stringify(rustSA)}`);
      expect(mtMismatch).toBe(0);
      expect(accMismatch).toBe(0);
      expect(maxHR).toBe(0); // EXACT — the canary directive
      expect(ntMismatch).toBe(0);
      expect(crMismatch).toBe(0);
      expect(blMismatch).toBe(0);
      expect(topoMismatch).toBe(0);
      expect(saMatch).toBe(true); // final sampled-ancestor set bit-identical
      // NON-VACUITY: the toggle is SELECTED + PROPOSED (surgery + FBD-SA density + observed-internal
      // likelihood + op_log_hr) bit-identically ≥1×.  On these binary fixtures with arbitrary residues the
      // leaf→SA accept is likelihood-blocked (the observed-internal penalty dominates), so `saAcc` is
      // typically 0 here — the ACCEPT + continue-from-SA path is exercised by the SA-SEEDED test below.
      expect(saSel).toBeGreaterThan(0);
    }, 420000);
  }

  // SA-SEEDED accept-path gate: a small dated fixture that STARTS with a sampled ancestor F (degree-2
  // observed-internal), so sa→leaf is likelihood-FAVOURABLE (removing the observed-internal constraint) ⇒
  // it ACCEPTS, exercising the accept + resident-SA density/likelihood + continue-from-SA path — bit-identical
  // to runMCMC.  Fixture: R(root)→F(SA)→C, R→D (C,D extant), F seeded in fbd.sampledAncestors.
  test('SA-seeded fixture: sa→leaf toggle ACCEPTS + continues, bit-identical to runMCMC (non-vacuous accept path)', async () => {
    const R = 4, F = 1, C = 0, Dn = 2;
    const buildSaHistory = (): History => {
      const tree = new Set<import('../tree').BranchKey>([makeBranchKey(R, F), makeBranchKey(F, C), makeBranchKey(R, Dn)]);
      const seqs = new Map<number, number[]>([[C, [0]], [F, [1]], [Dn, [2]]]);
      const seqLen = new Map<number, number>([[C, 1], [F, 1], [R, 1], [Dn, 1]]);
      const pw = new (require('../pairalign').PairwiseAlignmentMap)();
      const PA = require('../pairalign').PairwiseAlignment;
      pw.set(R, F, new PA([[0, 0]], 1, 1)); pw.set(F, C, new PA([[0, 0]], 1, 1)); pw.set(R, Dn, new PA([[0, 0]], 1, 1));
      const branchLength = new Map<import('../tree').BranchKey, number>([[makeBranchKey(R, F), 0.4], [makeBranchKey(F, C), 0.2], [makeBranchKey(R, Dn), 0.6]]);
      return { tree, seqs, seqLen, branchLength, pairwise: pw, nodeName: { nodeToName: new Map([[C, 'C'], [F, 'F'], [Dn, 'D'], [R, 'R']]), nameToNode: new Map([['C', C], ['F', F], ['D', Dn], ['R', R]]) } } as History;
    };
    const h0 = buildSaHistory();
    const rm = dnaGtr();
    const M = 0.15, SIGMA = 0.6, Db = 0.6, PSI0 = 0.5, D0 = 1.0, EPS0 = 0.5, R_REM = 0.4, SEED2 = 707172, N2 = 120;
    const times = new Map<number, number>([[C, 0], [Dn, 0], [F, 0.2], [R, 0.6]]);
    const rates = new Map([...h0.tree].map(bk => [bk, Math.exp(M)] as const));
    const slots = new Map<string, StateSlot>([
      ['tree.nodeTimes', nodeTimesStateSlot(times)],
      ['tree.clockRates', clockRatesStateSlot(rates)],
      ['tree.root', rootStateSlot(R)],
      ['bd.diversification', { kind: 'RealArray', value: [D0] }],
      ['bd.turnover', { kind: 'RealArray', value: [EPS0] }],
      ['fbd.serialRate', { kind: 'RealArray', value: [PSI0] }],
      ['fbd.sampledAncestors', { kind: 'IntegerArray', value: [F] }], // START with F as an SA
    ]);
    const timeMoves: LogTargetTerm = { name: 'tm', stateSchema: [], requiredConstraints: {}, logProb: () => 0, operators: [nodeHeightSlideOp(), timesScalingOp({ logScaleBound: Db }), rootHeightSlideOp({ logScaleBound: Db })], sampleInitial: () => new Map() };
    const rateMoves: LogTargetTerm = { name: 'rm', stateSchema: [], requiredConstraints: {}, logProb: () => 0, operators: [upDownOp({ logScaleBound: Db, strict: false }), clockRateSlideOp({ logScaleBound: Db }), clockRateSwapOp()], sampleInitial: () => new Map() };
    const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
    const result = await runMCMC(h0, {
      seed: SEED2, numIterations: N2, params: { sub: rm, indel: INDEL }, betaPower: 1, bandWidth: Infinity, thinning: 1, burnIn: 0, skipSampledHistoriesStorage: true,
      moveWeights: { treeScale: 0, branchSlide: 0, alignSubtree: 0, alignBranch: 0, alignNode: 0, pruneGraft: 0, pruneGraftAlign: 0, nni: 0, nniAlign: 0, reattachMtm: 0, sliceBranch: 0, slideNode: 0 } as Record<string, number>,
      resumeExtra: slots,
      priorTerms: [fbdTerm({ diversificationPriorRate: 1, serialRatePriorRate: 1, samplingFraction: 1, conditionOnSampling: true, rootAgePriorRate: 1, initialDiversification: D0, initialTurnover: EPS0, initialSerialRate: PSI0, initialSigma: 0.3, diversificationWeight: 1, turnoverWeight: 1, serialRateWeight: 1, removalProb: R_REM, sampledAncestorWeight: 3 }), uclnClockTerm({ logMean: M, logSd: SIGMA }), timeMoves, rateMoves],
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      onProposal: (_a: any, _b: any, _i: number, moveType: string, accepted: boolean, _c: any, _d: any, logHR?: number) => { rec.push({ moveType, logHR: logHR ?? -Infinity, accepted }); },
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
    } as any);
    const { q, pi } = qFlatAndPi(rm);
    const ntArr = [...times.entries()].map(([n, t]) => [n, t]);
    const crArr = [...rates.entries()].map(([bk, r]) => { const [lo, hi] = parseBranch(bk); return [lo, hi, r]; });
    const mode2Json = JSON.stringify({
      root: R, node_times: ntArr, clock_rates: crArr, tree_prior_kind: 'fbd', ne: 1.0, sample_ne: false, ne_hyper_rate: 1.0,
      bd_diversification: D0, bd_turnover: EPS0, sample_bd: false, bd_diversification_prior_rate: 1, bd_rho: 1, bd_condition_on_survival: false, bd_root_age_prior_rate: 1,
      bd_slide_sigma: 0.3, w_bd_diversification_slide: 1, w_bd_turnover_slide: 1,
      fbd_serial_rate: PSI0, sample_fbd: true, fbd_serial_rate_prior_rate: 1, fbd_condition_on_sampling: true, w_fbd_serial_rate_slide: 1,
      fbd_removal_prob: R_REM, w_fbd_sa_toggle: 3, fbd_sampled_ancestors: [F],
      clock_log_mean: M, clock_log_sd: SIGMA, w_node_height: 1, w_times_scaling: 1, w_root_height: 1, w_up_down: 1, w_ne_gibbs: 0,
      time_log_scale_bound: Db, ud_log_scale_bound: Db, ucln: true, clock_rate_log_scale_bound: Db, w_clock_rate_slide: 1, w_clock_rate_swap: 1,
    });
    const args = [serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED2, N2, 0, 0, 0.1, 0, 0, 0, 0, 0, 0, 0, 0, 0.5, 0, 2, Infinity, Infinity, 0, 4, 1, 0, 0, 0, true, '', '', '', new Uint32Array(0), new Uint32Array(0), mode2Json];
    const out = JSON.parse(mod.engine_move_chain!(...args, false, '', '', '', '', '', '', '', '', '', '', '', Infinity, false, 0, false, '', '', '')) as { trace: { move_type: number; log_hr: number; accepted: boolean }[]; final_branch_lengths: [number, number, number][]; final_node_times: [number, number][] | null; final_clock_rates: [number, number, number][] | null; final_sampled_ancestors?: number[]; final_edges: [number, number][] };
    const mtName = (t: number) => (t === 0 ? 'treeScale' : t === 1 ? 'branchSlide' : 'termOperator');
    let maxHR = 0, mtMismatch = 0, accMismatch = 0, saSel = 0, saAcc = 0;
    for (let i = 0; i < N2; i++) {
      if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
      if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
      if (Number.isFinite(out.trace[i].log_hr) && Number.isFinite(rec[i].logHR)) maxHR = Math.max(maxHR, Math.abs(out.trace[i].log_hr - rec[i].logHR));
      else if (Number.isFinite(out.trace[i].log_hr) !== Number.isFinite(rec[i].logHR)) accMismatch++;
      if (out.trace[i].move_type === 56) { saSel++; if (out.trace[i].accepted) saAcc++; }
    }
    const tsNodeTimes = nodeTimesFromState(result.finalExtra)!;
    let ntMismatch = 0; for (const [n, t] of out.final_node_times!) if (tsNodeTimes.get(n) !== t) ntMismatch++;
    let blMismatch = 0; for (const [lo, hi, len] of out.final_branch_lengths) if (result.finalHistory.branchLength.get(makeBranchKey(lo, hi)) !== len) blMismatch++;
    const tsSA = ((result.finalExtra.get('fbd.sampledAncestors') as { value: number[] } | undefined)?.value ?? []).slice().sort((a, b) => a - b);
    const rustSA = (out.final_sampled_ancestors ?? []).slice().sort((a, b) => a - b);
    const saMatch = tsSA.length === rustSA.length && tsSA.every((v, i) => v === rustSA[i]);
    // eslint-disable-next-line no-console
    console.log(`[Mode2 FBD-SA seeded] saSel=${saSel} saAcc=${saAcc} mtMismatch=${mtMismatch} accMismatch=${accMismatch} maxHRΔ=${maxHR.toExponential(2)} nt/bl=${ntMismatch}/${blMismatch} saMatch=${saMatch} tsSA=${JSON.stringify(tsSA)} rustSA=${JSON.stringify(rustSA)}`);
    expect(mtMismatch).toBe(0);
    expect(accMismatch).toBe(0);
    expect(maxHR).toBe(0);
    expect(ntMismatch).toBe(0);
    expect(blMismatch).toBe(0);
    expect(saMatch).toBe(true);
    expect(saAcc).toBeGreaterThan(0); // NON-VACUOUS: sa→leaf (or leaf→SA back) actually accepted
  }, 300000);

  // EMPTY-FOSSILS path (review-gate remediation): an ALL-EXTANT (contemporaneous) tree with r<1 + the toggle
  // has NO fossils (no serial tips, no SAs) ⇒ every toggle selection hits the 1-draw self-reject (fossil-pick
  // is NOT drawn; only the accept draw is consumed).  This is the toggle's UNIQUELY-accounted RNG path — a
  // wrong draw-count there would desync the CHAIN rng (the toggle is a term-op drawing directly, not a forked
  // child), surfacing as mtMismatch/accMismatch on EVERY subsequent move.  So 0 mismatches over N=120 with the
  // toggle selected repeatedly proves the empty-fossils path consumes exactly 1 draw, matching runMCMC.
  test('empty-fossils self-reject (all-extant tree, r<1): 1-draw path stays bit-identical + in lockstep', async () => {
    const cse = CASES[0]; // DNA-4 suffices for this RNG-accounting check
    const h0 = cse.hist();
    const rm = cse.rm();
    const root = canonicalRoot(h0.tree);
    // ALL leaves EXTANT (age 0) ⇒ no serial tips ⇒ fossils always empty.
    const times = new Map<number, number>();
    const assignAge = (n: number): number => {
      const cached = times.get(n); if (cached !== undefined) return cached;
      if (degree(n, h0.tree) <= 1) { times.set(n, 0); return 0; }
      let mx = 0; for (const c of Children(n, h0.tree, root)) mx = Math.max(mx, assignAge(c));
      const t = mx + 0.5; times.set(n, t); return t;
    };
    assignAge(root);
    for (const n of GetTreeNodes(h0.tree)) if (!times.has(n)) times.set(n, 0);
    const rates = new Map([...h0.tree].map(bk => [bk, Math.exp(0.15)] as const));
    const M = 0.15, SIGMA = 0.6, Db = 0.6, PSI0 = 0.5, D0 = 1.0, EPS0 = 0.5, SEED3 = 313233, N3 = 120;
    const slots = new Map<string, StateSlot>([
      ['tree.nodeTimes', nodeTimesStateSlot(times)], ['tree.clockRates', clockRatesStateSlot(rates)], ['tree.root', rootStateSlot(root)],
      ['bd.diversification', { kind: 'RealArray', value: [D0] }], ['bd.turnover', { kind: 'RealArray', value: [EPS0] }],
      ['fbd.serialRate', { kind: 'RealArray', value: [PSI0] }], ['fbd.sampledAncestors', { kind: 'IntegerArray', value: [] }],
    ]);
    const timeMoves: LogTargetTerm = { name: 'tm', stateSchema: [], requiredConstraints: {}, logProb: () => 0, operators: [nodeHeightSlideOp(), timesScalingOp({ logScaleBound: Db }), rootHeightSlideOp({ logScaleBound: Db })], sampleInitial: () => new Map() };
    const rateMoves: LogTargetTerm = { name: 'rm', stateSchema: [], requiredConstraints: {}, logProb: () => 0, operators: [upDownOp({ logScaleBound: Db, strict: false }), clockRateSlideOp({ logScaleBound: Db }), clockRateSwapOp()], sampleInitial: () => new Map() };
    const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
    const result = await runMCMC(h0, {
      seed: SEED3, numIterations: N3, params: { sub: rm, indel: INDEL }, betaPower: 1, bandWidth: Infinity, thinning: 1, burnIn: 0, skipSampledHistoriesStorage: true,
      moveWeights: { treeScale: 0, branchSlide: 0, alignSubtree: 0, alignBranch: 0, alignNode: 0, pruneGraft: 0, pruneGraftAlign: 0, nni: 0, nniAlign: 0, reattachMtm: 0, sliceBranch: 0, slideNode: 0 } as Record<string, number>,
      resumeExtra: slots,
      priorTerms: [fbdTerm({ diversificationPriorRate: 1, serialRatePriorRate: 1, samplingFraction: 1, conditionOnSampling: true, rootAgePriorRate: 1, initialDiversification: D0, initialTurnover: EPS0, initialSerialRate: PSI0, initialSigma: 0.3, diversificationWeight: 1, turnoverWeight: 1, serialRateWeight: 1, removalProb: 0.5, sampledAncestorWeight: 3 }), uclnClockTerm({ logMean: M, logSd: SIGMA }), timeMoves, rateMoves],
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      onProposal: (_a: any, _b: any, _i: number, moveType: string, accepted: boolean, _c: any, _d: any, logHR?: number) => { rec.push({ moveType, logHR: logHR ?? -Infinity, accepted }); },
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
    } as any);
    const { q, pi } = qFlatAndPi(rm);
    const ntArr = [...times.entries()].map(([n, t]) => [n, t]);
    const crArr = [...rates.entries()].map(([bk, r]) => { const [lo, hi] = parseBranch(bk); return [lo, hi, r]; });
    const mode2Json = JSON.stringify({
      root, node_times: ntArr, clock_rates: crArr, tree_prior_kind: 'fbd', ne: 1.0, sample_ne: false, ne_hyper_rate: 1.0,
      bd_diversification: D0, bd_turnover: EPS0, sample_bd: false, bd_diversification_prior_rate: 1, bd_rho: 1, bd_condition_on_survival: false, bd_root_age_prior_rate: 1,
      bd_slide_sigma: 0.3, w_bd_diversification_slide: 1, w_bd_turnover_slide: 1,
      fbd_serial_rate: PSI0, sample_fbd: true, fbd_serial_rate_prior_rate: 1, fbd_condition_on_sampling: true, w_fbd_serial_rate_slide: 1,
      fbd_removal_prob: 0.5, w_fbd_sa_toggle: 3, fbd_sampled_ancestors: [],
      clock_log_mean: M, clock_log_sd: SIGMA, w_node_height: 1, w_times_scaling: 1, w_root_height: 1, w_up_down: 1, w_ne_gibbs: 0,
      time_log_scale_bound: Db, ud_log_scale_bound: Db, ucln: true, clock_rate_log_scale_bound: Db, w_clock_rate_slide: 1, w_clock_rate_swap: 1,
    });
    const args = [serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED3, N3, 0, 0, 0.1, 0, 0, 0, 0, 0, 0, 0, 0, 0.5, 0, 2, Infinity, Infinity, 0, 4, 1, 0, 0, 0, true, '', '', '', new Uint32Array(0), new Uint32Array(0), mode2Json];
    const out = JSON.parse(mod.engine_move_chain!(...args, false, '', '', '', '', '', '', '', '', '', '', '', Infinity, false, 0, false, '', '', '')) as { trace: { move_type: number; log_hr: number; accepted: boolean }[]; final_sampled_ancestors?: number[] };
    const mtName = (t: number) => (t === 0 ? 'treeScale' : t === 1 ? 'branchSlide' : 'termOperator');
    let maxHR = 0, mtMismatch = 0, accMismatch = 0, saSel = 0;
    for (let i = 0; i < N3; i++) {
      if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
      if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
      if (Number.isFinite(out.trace[i].log_hr) && Number.isFinite(rec[i].logHR)) maxHR = Math.max(maxHR, Math.abs(out.trace[i].log_hr - rec[i].logHR));
      else if (Number.isFinite(out.trace[i].log_hr) !== Number.isFinite(rec[i].logHR)) accMismatch++;
      if (out.trace[i].move_type === 56) saSel++;
    }
    // eslint-disable-next-line no-console
    console.log(`[Mode2 FBD-SA empty-fossils] saSel=${saSel} mtMismatch=${mtMismatch} accMismatch=${accMismatch} maxHRΔ=${maxHR.toExponential(2)} finalSA=${JSON.stringify(out.final_sampled_ancestors ?? [])}`);
    expect(mtMismatch).toBe(0);   // the 1-draw empty-fossils path did NOT desync the chain rng
    expect(accMismatch).toBe(0);
    expect(maxHR).toBe(0);
    expect(saSel).toBeGreaterThan(0); // the toggle was selected (and hit the empty-fossils self-reject)
    expect((out.final_sampled_ancestors ?? []).length).toBe(0); // no SA ever created (no fossils to flip)
  }, 300000);
});

// ============================================================================
// §29 (Mode-2 × tip-date uncertainty) — the ADDITIVE tip-date term composing with the coalescent:
// SOME leaves are uncertain (dated, with a uniform age prior), scored by tipDatePriorTerm + moved by
// the bounded tipDateSlide (t'=t+Uniform(−W,W), tip<parent guard).  The slide changes a LEAF age ⇒
// re-derives the pendant branch length (ΔLL≠0) AND shifts the coalescent serial timeline (Δprior).
// Composes coalescent(sample_ne)×strict clock + node moves + the tipDateSlide (LAST in the pool, matching
// production priorTerms order).  Odd-indexed leaves serial+uncertain, even extant.  Final node ages
// (incl. moved leaf ages) compared bit-identically.  N=120.  Over 4/6/8-taxon × DNA/protein.  betaPower:1.
// ============================================================================
describe('§29 (Mode-2 × tip-date) — dated coalescent×strict + tip-date-uncertainty chain over 4/6/8-taxon × DNA/protein == runMCMC', () => {
  const mod = getWasmModuleSync() as unknown as { engine_move_chain?: (...a: unknown[]) => string } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const SEED = 909192, N = 120, NE0 = 1.0, M = 0.15, SIGMA = 0.6, D = 0.6, GAP = 0.5, NE_RATE = 1.0, HW = 0.03;
  function datedSlots(h: History): {
    root: number; times: Map<number, number>; rates: Map<import('../tree').BranchKey, number>;
    specs: { node: number; lo: number; hi: number }[];
  } {
    const root = canonicalRoot(h.tree);
    const shared = Math.exp(M);
    const leaves = [...GetTreeNodes(h.tree)].filter(n => degree(n, h.tree) <= 1).sort((a, b) => a - b);
    const leafAge = new Map<number, number>();
    const specs: { node: number; lo: number; hi: number }[] = [];
    let k = 0;
    leaves.forEach((n, i) => {
      if (i % 2 === 1) { const a = 0.05 + k * 0.03; leafAge.set(n, a); specs.push({ node: n, lo: a - HW, hi: a + HW }); k++; } // serial + uncertain
      else leafAge.set(n, 0);                                                                                                  // extant, fixed
    });
    const times = new Map<number, number>();
    const assign = (n: number): number => {
      const cached = times.get(n);
      if (cached !== undefined) return cached;
      if (degree(n, h.tree) <= 1) { const t = leafAge.get(n)!; times.set(n, t); return t; }
      let mx = 0;
      for (const c of Children(n, h.tree, root)) mx = Math.max(mx, assign(c));
      const t = mx + GAP; times.set(n, t); return t;
    };
    assign(root);
    for (const n of GetTreeNodes(h.tree)) if (!times.has(n)) times.set(n, 0);
    const rates = new Map([...h.tree].map(bk => [bk, shared] as const));
    return { root, times, rates, specs };
  }

  for (const cse of CASES) {
    test(`${cse.name}: dated coalescent + tip-date chain matches runMCMC (final ages incl. moved leaf ages + rates/Ne + branch lengths bit-identical)`, async () => {
      const h0 = cse.hist();
      const rm = cse.rm();
      const { root, times, rates, specs } = datedSlots(h0);
      const tsSpecs = specs.map(s => ({ node: s.node, family: { kind: 'uniform' as const, lo: s.lo, hi: s.hi } }));
      const slots = new Map<string, StateSlot>([
        ['tree.nodeTimes', nodeTimesStateSlot(times)],
        ['tree.clockRates', clockRatesStateSlot(rates)],
        ['tree.root', rootStateSlot(root)],
        ['coalescent.Ne', { kind: 'RealArray', value: [NE0] }],
      ]);
      const moves: LogTargetTerm = {
        name: 'm2moves', stateSchema: [], requiredConstraints: {}, logProb: () => 0,
        operators: [nodeHeightSlideOp(), timesScalingOp({ logScaleBound: D }), rootHeightSlideOp({ logScaleBound: D }), upDownOp({ logScaleBound: D, strict: true })],
        sampleInitial: () => new Map<string, StateSlot>(),
      };
      const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
      const result = await runMCMC(h0, {
        seed: SEED, numIterations: N, params: { sub: rm, indel: INDEL },
        betaPower: 1, bandWidth: Infinity, thinning: 1, burnIn: 0, skipSampledHistoriesStorage: true,
        moveWeights: {
          treeScale: 0, branchSlide: 0, alignSubtree: 0, alignBranch: 0, alignNode: 0, pruneGraft: 0,
          pruneGraftAlign: 0, nni: 0, nniAlign: 0, reattachMtm: 0, sliceBranch: 0, slideNode: 0,
        } as Record<string, number>,
        resumeExtra: slots,
        priorTerms: [constantCoalescentTerm({ neHyperRate: NE_RATE }), strictClockTerm({ logMean: M, logSd: SIGMA }), moves, tipDatePriorTerm({ specs: tsSpecs, windowScale: 1, weight: 1 })],
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        onProposal: (_a: any, _b: any, _iter: number, moveType: string, accepted: boolean, _c: any, _d: any, logHR?: number) => {
          rec.push({ moveType, logHR: logHR ?? -Infinity, accepted });
        },
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
      } as any);
      expect(rec.length).toBe(N);

      const { q, pi } = qFlatAndPi(rm);
      const ntArr = [...times.entries()].map(([n, t]) => [n, t]);
      const crArr = [...rates.entries()].map(([bk, r]) => { const [lo, hi] = parseBranch(bk); return [lo, hi, r]; });
      const wireSpecs = specs.map(s => ({ node: s.node, kind: 'uniform', lo: s.lo, hi: s.hi }));
      const mode2Json = JSON.stringify({
        root, node_times: ntArr, clock_rates: crArr, ne: NE0, sample_ne: true, ne_hyper_rate: NE_RATE,
        clock_log_mean: M, clock_log_sd: SIGMA,
        w_node_height: 1, w_times_scaling: 1, w_root_height: 1, w_up_down: 1, w_ne_gibbs: 1,
        time_log_scale_bound: D, ud_log_scale_bound: D, ucln: false,
        tip_date_specs: wireSpecs, tip_date_window_scale: 1, w_tip_date_slide: 1,
      });
      const args = [serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N,
        0, 0, 0.1, 0, 0, 0, 0, 0, 0, 0, 0, 0.5, 0, 2, Infinity, Infinity, 0, 4, 1, 0, 0, 0, true, '', '', '',
        new Uint32Array(0), new Uint32Array(0), mode2Json];
      const out = JSON.parse(mod.engine_move_chain!(...args, false, '', '', '', '', '', '', '', '', '', '', '', Infinity, false, 0, false, '', '', '')) as {
        trace: { move_type: number; log_hr: number; accepted: boolean }[];
        final_branch_lengths: [number, number, number][];
        final_node_times: [number, number][] | null;
        final_clock_rates: [number, number, number][] | null;
        final_ne: number | null;
      };
      expect(out.trace.length).toBe(N);
      const mtName = (t: number) => (t === 0 ? 'treeScale' : t === 1 ? 'branchSlide' : 'termOperator');
      let maxHR = 0, mtMismatch = 0, accMismatch = 0, nAcc = 0;
      const codeCounts: Record<number, number> = {};
      for (let i = 0; i < N; i++) {
        codeCounts[out.trace[i].move_type] = (codeCounts[out.trace[i].move_type] ?? 0) + 1;
        if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
        if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
        if (Number.isFinite(out.trace[i].log_hr) && Number.isFinite(rec[i].logHR)) maxHR = Math.max(maxHR, Math.abs(out.trace[i].log_hr - rec[i].logHR));
        else if (Number.isFinite(out.trace[i].log_hr) !== Number.isFinite(rec[i].logHR)) accMismatch++;
        if (out.trace[i].accepted) nAcc++;
      }
      const tsNodeTimes = nodeTimesFromState(result.finalExtra)!;
      const tsClockRates = clockRatesFromState(result.finalExtra)!;
      const tsNe = (result.finalExtra.get('coalescent.Ne') as { value: number[] }).value[0];
      // Verify a leaf age ACTUALLY moved off its init (tip-date slide non-vacuous).
      let leafMoved = false;
      for (const s of specs) if (tsNodeTimes.get(s.node) !== (0.05 + specs.indexOf(s) * 0.03)) { /* moved or reindexed */ }
      const initSerial = new Map(specs.map((s, j) => [s.node, 0.05 + j * 0.03]));
      for (const [n, initA] of initSerial) if (tsNodeTimes.get(n) !== initA) leafMoved = true;
      let ntMismatch = 0;
      for (const [n, t] of out.final_node_times!) if (tsNodeTimes.get(n) !== t) ntMismatch++;
      let crMismatch = 0;
      for (const [lo, hi, r] of out.final_clock_rates!) if (tsClockRates.get(makeBranchKey(lo, hi)) !== r) crMismatch++;
      const neMismatch = out.final_ne !== tsNe ? 1 : 0;
      let blMismatch = 0;
      for (const [lo, hi, len] of out.final_branch_lengths) {
        if (result.finalHistory.branchLength.get(makeBranchKey(lo, hi)) !== len) blMismatch++;
      }
      const tsCode34 = codeCounts[34] ?? 0;
      // eslint-disable-next-line no-console
      console.log(`[Mode2 tipDate ${cse.name}] N=${N} accepted=${nAcc} codes=${JSON.stringify(codeCounts)} mtMismatch=${mtMismatch} accMismatch=${accMismatch} maxHRΔ=${maxHR.toExponential(2)} ntMismatch=${ntMismatch} crMismatch=${crMismatch} neMismatch=${neMismatch} blMismatch=${blMismatch} tipDateFires=${tsCode34} leafMoved=${leafMoved}`);
      expect(mtMismatch).toBe(0);
      expect(accMismatch).toBe(0);
      expect(maxHR).toBeLessThan(1e-9);
      expect(ntMismatch).toBe(0);   // final node ages (incl. moved leaf ages) bit-identical
      expect(crMismatch).toBe(0);
      expect(neMismatch).toBe(0);
      expect(blMismatch).toBe(0);
      expect(nAcc).toBeGreaterThan(0);
      expect(tsCode34).toBeGreaterThan(0); // the tipDateSlide actually fired (non-vacuous)
      expect(leafMoved).toBe(true);        // an uncertain leaf age actually moved
    });
  }
});

// ============================================================================
// §29 (Mode-2 × node-age calibration, NAIVE) — a scoring-only ADDITIVE term (no move): scores t_MRCA(S)
// under an offset+family density (here GAMMA on the root — S = all leaves ⇒ MRCA = root, monophyletic in
// every fixture; the gamma family exercises the shared log_gamma).  No calibration op — it's exercised
// THROUGH the node moves (timesScaling/upDown/rootHeightSlide change the root age ⇒ Δcalibration enters
// their accept).  Composes coalescent(sample_ne)×strict + node moves.  N=120, over 4/6/8×DNA/protein.
// betaPower:1.  Heled-Drummond correction deferred to Inc 10.
// ============================================================================
describe('§29 (Mode-2 × calibration) — dated coalescent×strict + node-age calibration (gamma on root) over 4/6/8-taxon × DNA/protein == runMCMC', () => {
  const mod = getWasmModuleSync() as unknown as { engine_move_chain?: (...a: unknown[]) => string } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const SEED = 939495, N = 120, NE0 = 1.0, M = 0.15, SIGMA = 0.6, D = 0.6, GAP = 0.3, NE_RATE = 1.0;
  const CAL_SHAPE = 2.0, CAL_RATE = 1.5, CAL_OFFSET = 0.0;
  function datedSlots(h: History): { root: number; times: Map<number, number>; rates: Map<import('../tree').BranchKey, number> } {
    const root = canonicalRoot(h.tree);
    const shared = Math.exp(M);
    const times = new Map<number, number>();
    const assign = (n: number): number => {
      const cached = times.get(n);
      if (cached !== undefined) return cached;
      if (degree(n, h.tree) <= 1) { times.set(n, 0); return 0; }
      let mx = 0;
      for (const c of Children(n, h.tree, root)) mx = Math.max(mx, assign(c));
      const t = mx + GAP; times.set(n, t); return t;
    };
    assign(root);
    for (const n of GetTreeNodes(h.tree)) if (!times.has(n)) times.set(n, 0);
    const rates = new Map([...h.tree].map(bk => [bk, shared] as const));
    return { root, times, rates };
  }

  for (const cse of CASES) {
    test(`${cse.name}: dated coalescent + root calibration chain matches runMCMC (final ages/rates/Ne + branch lengths bit-identical)`, async () => {
      const h0 = cse.hist();
      const rm = cse.rm();
      const { root, times, rates } = datedSlots(h0);
      const leafNodes = [...GetTreeNodes(h0.tree)].filter(n => degree(n, h0.tree) <= 1).sort((a, b) => a - b);
      const leafNames = leafNodes.map(n => h0.nodeName.nodeToName.get(n)!);
      const slots = new Map<string, StateSlot>([
        ['tree.nodeTimes', nodeTimesStateSlot(times)],
        ['tree.clockRates', clockRatesStateSlot(rates)],
        ['tree.root', rootStateSlot(root)],
        ['coalescent.Ne', { kind: 'RealArray', value: [NE0] }],
      ]);
      const moves: LogTargetTerm = {
        name: 'm2moves', stateSchema: [], requiredConstraints: {}, logProb: () => 0,
        operators: [nodeHeightSlideOp(), timesScalingOp({ logScaleBound: D }), rootHeightSlideOp({ logScaleBound: D }), upDownOp({ logScaleBound: D, strict: true })],
        sampleInitial: () => new Map<string, StateSlot>(),
      };
      const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
      const result = await runMCMC(h0, {
        seed: SEED, numIterations: N, params: { sub: rm, indel: INDEL },
        betaPower: 1, bandWidth: Infinity, thinning: 1, burnIn: 0, skipSampledHistoriesStorage: true,
        moveWeights: {
          treeScale: 0, branchSlide: 0, alignSubtree: 0, alignBranch: 0, alignNode: 0, pruneGraft: 0,
          pruneGraftAlign: 0, nni: 0, nniAlign: 0, reattachMtm: 0, sliceBranch: 0, slideNode: 0,
        } as Record<string, number>,
        resumeExtra: slots,
        priorTerms: [constantCoalescentTerm({ neHyperRate: NE_RATE }), strictClockTerm({ logMean: M, logSd: SIGMA }), moves,
          nodeAgeCalibrationTerm({ taxa: leafNames, family: { kind: 'gamma', shape: CAL_SHAPE, rate: CAL_RATE }, offset: CAL_OFFSET })],
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        onProposal: (_a: any, _b: any, _iter: number, moveType: string, accepted: boolean, _c: any, _d: any, logHR?: number) => {
          rec.push({ moveType, logHR: logHR ?? -Infinity, accepted });
        },
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
      } as any);
      expect(rec.length).toBe(N);

      const { q, pi } = qFlatAndPi(rm);
      const ntArr = [...times.entries()].map(([n, t]) => [n, t]);
      const crArr = [...rates.entries()].map(([bk, r]) => { const [lo, hi] = parseBranch(bk); return [lo, hi, r]; });
      const wireCal = [{ taxa: leafNodes, offset: CAL_OFFSET, kind: 'gamma', shape: CAL_SHAPE, rate: CAL_RATE }];
      const mode2Json = JSON.stringify({
        root, node_times: ntArr, clock_rates: crArr, ne: NE0, sample_ne: true, ne_hyper_rate: NE_RATE,
        clock_log_mean: M, clock_log_sd: SIGMA,
        w_node_height: 1, w_times_scaling: 1, w_root_height: 1, w_up_down: 1, w_ne_gibbs: 1,
        time_log_scale_bound: D, ud_log_scale_bound: D, ucln: false,
        calibration_specs: wireCal,
      });
      const args = [serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N,
        0, 0, 0.1, 0, 0, 0, 0, 0, 0, 0, 0, 0.5, 0, 2, Infinity, Infinity, 0, 4, 1, 0, 0, 0, true, '', '', '',
        new Uint32Array(0), new Uint32Array(0), mode2Json];
      const out = JSON.parse(mod.engine_move_chain!(...args, false, '', '', '', '', '', '', '', '', '', '', '', Infinity, false, 0, false, '', '', '')) as {
        trace: { move_type: number; log_hr: number; accepted: boolean }[];
        final_branch_lengths: [number, number, number][];
        final_node_times: [number, number][] | null;
        final_clock_rates: [number, number, number][] | null;
        final_ne: number | null;
      };
      expect(out.trace.length).toBe(N);
      const mtName = (t: number) => (t === 0 ? 'treeScale' : t === 1 ? 'branchSlide' : 'termOperator');
      let maxHR = 0, mtMismatch = 0, accMismatch = 0, nAcc = 0;
      const codeCounts: Record<number, number> = {};
      for (let i = 0; i < N; i++) {
        codeCounts[out.trace[i].move_type] = (codeCounts[out.trace[i].move_type] ?? 0) + 1;
        if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
        if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
        if (Number.isFinite(out.trace[i].log_hr) && Number.isFinite(rec[i].logHR)) maxHR = Math.max(maxHR, Math.abs(out.trace[i].log_hr - rec[i].logHR));
        else if (Number.isFinite(out.trace[i].log_hr) !== Number.isFinite(rec[i].logHR)) accMismatch++;
        if (out.trace[i].accepted) nAcc++;
      }
      const tsNodeTimes = nodeTimesFromState(result.finalExtra)!;
      const tsClockRates = clockRatesFromState(result.finalExtra)!;
      const tsNe = (result.finalExtra.get('coalescent.Ne') as { value: number[] }).value[0];
      const rootInit = Math.max(...[...times.values()]);
      const rootFinal = tsNodeTimes.get(root)!;
      let ntMismatch = 0;
      for (const [n, t] of out.final_node_times!) if (tsNodeTimes.get(n) !== t) ntMismatch++;
      let crMismatch = 0;
      for (const [lo, hi, r] of out.final_clock_rates!) if (tsClockRates.get(makeBranchKey(lo, hi)) !== r) crMismatch++;
      const neMismatch = out.final_ne !== tsNe ? 1 : 0;
      let blMismatch = 0;
      for (const [lo, hi, len] of out.final_branch_lengths) {
        if (result.finalHistory.branchLength.get(makeBranchKey(lo, hi)) !== len) blMismatch++;
      }
      // eslint-disable-next-line no-console
      console.log(`[Mode2 calib ${cse.name}] N=${N} accepted=${nAcc} codes=${JSON.stringify(codeCounts)} mtMismatch=${mtMismatch} accMismatch=${accMismatch} maxHRΔ=${maxHR.toExponential(2)} ntMismatch=${ntMismatch} crMismatch=${crMismatch} neMismatch=${neMismatch} blMismatch=${blMismatch} rootMoved=${rootFinal !== rootInit}`);
      expect(mtMismatch).toBe(0);
      expect(accMismatch).toBe(0);
      expect(maxHR).toBeLessThan(1e-9);
      expect(ntMismatch).toBe(0);
      expect(crMismatch).toBe(0);
      expect(neMismatch).toBe(0);
      expect(blMismatch).toBe(0);
      expect(nAcc).toBeGreaterThan(0);
      expect(rootFinal !== rootInit).toBe(true); // the calibrated root age actually moved (calibration non-vacuous)
    });
  }
});

// ============================================================================
// §29 (Mode-2 × Heled-Drummond calibration correction) — the calibration density DIVIDES OUT the
// coalescent's OWN marginal on t_MRCA (calLog − marg).  Two HD-corrected calibrations in ONE chain: a
// ROOT calibration (all leaves ⇒ MRCA=root, GAMMA family, coalescent_root_age_marginal) + a CLADE
// calibration (a cherry ⇒ MRCA=an internal node, LOGNORMAL family, the monophyly-conditioned DP
// coalescent_monophyletic_clade_age_marginal) — exercising BOTH marginals + the multi-term additive sum.
// FIXED-Ne coalescent (HD is only valid there — no neGibbs).  Exercised via the node moves that change
// the root / cherry-MRCA ages.  N=120, 4/6/8×DNA/protein.  betaPower:1.
// ============================================================================
describe('§29 (Mode-2 × HD calibration) — fixed-Ne coalescent×strict + root+clade HD calibrations over 4/6/8-taxon × DNA/protein == runMCMC', () => {
  const mod = getWasmModuleSync() as unknown as { engine_move_chain?: (...a: unknown[]) => string } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const SEED = 969798, N = 120, NE = 0.9, M = 0.15, SIGMA = 0.6, D = 0.6, GAP = 0.3;
  const CAL_SHAPE = 2.0, CAL_RATE = 1.5, CLADE_LOGMEAN = -1.2, CLADE_LOGSD = 0.5;
  function datedSlots(h: History): { root: number; times: Map<number, number>; rates: Map<import('../tree').BranchKey, number> } {
    const root = canonicalRoot(h.tree);
    const shared = Math.exp(M);
    const times = new Map<number, number>();
    const assign = (n: number): number => {
      const cached = times.get(n);
      if (cached !== undefined) return cached;
      if (degree(n, h.tree) <= 1) { times.set(n, 0); return 0; }
      let mx = 0;
      for (const c of Children(n, h.tree, root)) mx = Math.max(mx, assign(c));
      const t = mx + GAP; times.set(n, t); return t;
    };
    assign(root);
    for (const n of GetTreeNodes(h.tree)) if (!times.has(n)) times.set(n, 0);
    const rates = new Map([...h.tree].map(bk => [bk, shared] as const));
    return { root, times, rates };
  }

  for (const cse of CASES) {
    test(`${cse.name}: fixed-Ne coalescent + HD root+clade calibrations match runMCMC (final ages/rates + branch lengths bit-identical)`, async () => {
      const h0 = cse.hist();
      const rm = cse.rm();
      const { root, times, rates } = datedSlots(h0);
      const nodesAsc = [...GetTreeNodes(h0.tree)].sort((a, b) => a - b);
      const leafNodes = nodesAsc.filter(n => degree(n, h0.tree) <= 1);
      const leafNames = leafNodes.map(n => h0.nodeName.nodeToName.get(n)!);
      const Nleaf = leafNodes.length;
      // Find a CHERRY: an internal node whose children are all leaves ⇒ a monophyletic size-2 clade.
      let cherry: number[] | null = null;
      for (const n of nodesAsc) {
        if (degree(n, h0.tree) <= 1) continue;
        const kids = Children(n, h0.tree, root).filter(c => degree(c, h0.tree) <= 1);
        if (kids.length >= 2) { cherry = kids.slice(0, 2).sort((a, b) => a - b); break; }
      }
      if (!cherry) throw new Error('no cherry found');
      const cherryNames = cherry.map(n => h0.nodeName.nodeToName.get(n)!);

      const slots = new Map<string, StateSlot>([
        ['tree.nodeTimes', nodeTimesStateSlot(times)],
        ['tree.clockRates', clockRatesStateSlot(rates)],
        ['tree.root', rootStateSlot(root)],
      ]);
      const moves: LogTargetTerm = {
        name: 'm2moves', stateSchema: [], requiredConstraints: {}, logProb: () => 0,
        operators: [nodeHeightSlideOp(), timesScalingOp({ logScaleBound: D }), rootHeightSlideOp({ logScaleBound: D }), upDownOp({ logScaleBound: D, strict: true })],
        sampleInitial: () => new Map<string, StateSlot>(),
      };
      const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
      const result = await runMCMC(h0, {
        seed: SEED, numIterations: N, params: { sub: rm, indel: INDEL },
        betaPower: 1, bandWidth: Infinity, thinning: 1, burnIn: 0, skipSampledHistoriesStorage: true,
        moveWeights: {
          treeScale: 0, branchSlide: 0, alignSubtree: 0, alignBranch: 0, alignNode: 0, pruneGraft: 0,
          pruneGraftAlign: 0, nni: 0, nniAlign: 0, reattachMtm: 0, sliceBranch: 0, slideNode: 0,
        } as Record<string, number>,
        resumeExtra: slots,
        priorTerms: [
          constantCoalescentTermFixedNe(NE), strictClockTerm({ logMean: M, logSd: SIGMA }), moves,
          nodeAgeCalibrationTerm({ taxa: leafNames, family: { kind: 'gamma', shape: CAL_SHAPE, rate: CAL_RATE }, offset: 0, treePriorMarginalLogDensity: coalescentRootAgeMarginalProvider(Nleaf, NE) }),
          nodeAgeCalibrationTerm({ taxa: cherryNames, family: { kind: 'lognormal', logMean: CLADE_LOGMEAN, logSd: CLADE_LOGSD }, offset: 0, treePriorMarginalLogDensity: coalescentMonophyleticCladeAgeMarginalProvider(Nleaf, 2, NE) }),
        ],
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        onProposal: (_a: any, _b: any, _iter: number, moveType: string, accepted: boolean, _c: any, _d: any, logHR?: number) => {
          rec.push({ moveType, logHR: logHR ?? -Infinity, accepted });
        },
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
      } as any);
      expect(rec.length).toBe(N);

      const { q, pi } = qFlatAndPi(rm);
      const ntArr = [...times.entries()].map(([n, t]) => [n, t]);
      const crArr = [...rates.entries()].map(([bk, r]) => { const [lo, hi] = parseBranch(bk); return [lo, hi, r]; });
      const wireCal = [
        { taxa: leafNodes, offset: 0, kind: 'gamma', shape: CAL_SHAPE, rate: CAL_RATE, hd_correction: true, is_root: true },
        { taxa: cherry, offset: 0, kind: 'lognormal', log_mean: CLADE_LOGMEAN, log_sd: CLADE_LOGSD, hd_correction: true, is_root: false },
      ];
      const mode2Json = JSON.stringify({
        root, node_times: ntArr, clock_rates: crArr, ne: NE, sample_ne: false, ne_hyper_rate: 1.0,
        clock_log_mean: M, clock_log_sd: SIGMA,
        w_node_height: 1, w_times_scaling: 1, w_root_height: 1, w_up_down: 1, w_ne_gibbs: 0,
        time_log_scale_bound: D, ud_log_scale_bound: D, ucln: false,
        calibration_specs: wireCal,
      });
      const args = [serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N,
        0, 0, 0.1, 0, 0, 0, 0, 0, 0, 0, 0, 0.5, 0, 2, Infinity, Infinity, 0, 4, 1, 0, 0, 0, true, '', '', '',
        new Uint32Array(0), new Uint32Array(0), mode2Json];
      const out = JSON.parse(mod.engine_move_chain!(...args, false, '', '', '', '', '', '', '', '', '', '', '', Infinity, false, 0, false, '', '', '')) as {
        trace: { move_type: number; log_hr: number; accepted: boolean }[];
        final_branch_lengths: [number, number, number][];
        final_node_times: [number, number][] | null;
        final_clock_rates: [number, number, number][] | null;
      };
      expect(out.trace.length).toBe(N);
      const mtName = (t: number) => (t === 0 ? 'treeScale' : t === 1 ? 'branchSlide' : 'termOperator');
      let maxHR = 0, mtMismatch = 0, accMismatch = 0, nAcc = 0;
      for (let i = 0; i < N; i++) {
        if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
        if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
        if (Number.isFinite(out.trace[i].log_hr) && Number.isFinite(rec[i].logHR)) maxHR = Math.max(maxHR, Math.abs(out.trace[i].log_hr - rec[i].logHR));
        else if (Number.isFinite(out.trace[i].log_hr) !== Number.isFinite(rec[i].logHR)) accMismatch++;
        if (out.trace[i].accepted) nAcc++;
      }
      const tsNodeTimes = nodeTimesFromState(result.finalExtra)!;
      const tsClockRates = clockRatesFromState(result.finalExtra)!;
      const rootInit = Math.max(...[...times.values()]);
      let ntMismatch = 0;
      for (const [n, t] of out.final_node_times!) if (tsNodeTimes.get(n) !== t) ntMismatch++;
      let crMismatch = 0;
      for (const [lo, hi, r] of out.final_clock_rates!) if (tsClockRates.get(makeBranchKey(lo, hi)) !== r) crMismatch++;
      let blMismatch = 0;
      for (const [lo, hi, len] of out.final_branch_lengths) {
        if (result.finalHistory.branchLength.get(makeBranchKey(lo, hi)) !== len) blMismatch++;
      }
      const rootMoved = tsNodeTimes.get(root)! !== rootInit;
      // eslint-disable-next-line no-console
      console.log(`[Mode2 HDcalib ${cse.name}] N=${N} accepted=${nAcc} cherry=${JSON.stringify(cherryNames)} mtMismatch=${mtMismatch} accMismatch=${accMismatch} maxHRΔ=${maxHR.toExponential(2)} ntMismatch=${ntMismatch} crMismatch=${crMismatch} blMismatch=${blMismatch} rootMoved=${rootMoved}`);
      expect(mtMismatch).toBe(0);
      expect(accMismatch).toBe(0);
      expect(maxHR).toBeLessThan(1e-9);
      expect(ntMismatch).toBe(0);
      expect(crMismatch).toBe(0);
      expect(blMismatch).toBe(0);
      expect(nAcc).toBeGreaterThan(0);
      expect(rootMoved).toBe(true); // the calibrated ages actually moved (HD correction exercised)
    });
  }
});

// ============================================================================
// §29 (Mode-2 × BDSKY) — the birth-death skyline: piecewise-constant per-interval R_e over L intervals
// (shared δ, s, ρ), the continuity-matched E-recursion + interleaved logQ density.  Mixed serial+extant
// tips (ρ=0.5), L=3 (equidistant change-times, recomputed on the LIVE root age each move).  The three
// slides — ReSlide (per-interval, interval-pick draw FIRST), deltaSlide (mult), sSlide (logit) — plus
// the node moves.  N=120.  Same dated chain vs runMCMC over 4/6/8-taxon × DNA/protein.  betaPower:1.
// ============================================================================
describe('§29 (Mode-2 × BDSKY) — dated birth-death-skyline×strict chain (L=3, serial+extant) over 4/6/8-taxon × DNA/protein == runMCMC', () => {
  const mod = getWasmModuleSync() as unknown as { engine_move_chain?: (...a: unknown[]) => string } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const SEED = 315315, N = 120, M = 0.15, SIGMA = 0.6, D = 0.6, GAP = 0.5;
  const RE0 = [1.2, 0.8, 1.5], DELTA0 = 1.0, S0 = 0.4, RHO = 0.5, L = 3;
  const RE_LM = 0.0, RE_LSD = 1.0, DELTA_RATE = 1.0, ROOT_RATE = 1.0, SLIDE_SIGMA = 0.3;
  function datedSlots(h: History): { root: number; times: Map<number, number>; rates: Map<import('../tree').BranchKey, number> } {
    const root = canonicalRoot(h.tree);
    const shared = Math.exp(M);
    const leaves = [...GetTreeNodes(h.tree)].filter(n => degree(n, h.tree) <= 1).sort((a, b) => a - b);
    const leafAge = new Map<number, number>();
    let serialIdx = 0;
    leaves.forEach((n, i) => {
      if (i % 2 === 1) { leafAge.set(n, 0.05 + serialIdx * 0.03); serialIdx++; } // serial (< GAP)
      else leafAge.set(n, 0);                                                     // extant (ρ-sampled)
    });
    const times = new Map<number, number>();
    const assign = (n: number): number => {
      const cached = times.get(n);
      if (cached !== undefined) return cached;
      if (degree(n, h.tree) <= 1) { const t = leafAge.get(n)!; times.set(n, t); return t; }
      let mx = 0;
      for (const c of Children(n, h.tree, root)) mx = Math.max(mx, assign(c));
      const t = mx + GAP; times.set(n, t); return t;
    };
    assign(root);
    for (const n of GetTreeNodes(h.tree)) if (!times.has(n)) times.set(n, 0);
    const rates = new Map([...h.tree].map(bk => [bk, shared] as const));
    return { root, times, rates };
  }

  for (const cse of CASES) {
    test(`${cse.name}: dated BDSKY chain matches runMCMC (final Re[]/δ/s + ages/rates + branch lengths bit-identical)`, async () => {
      const h0 = cse.hist();
      const rm = cse.rm();
      const { root, times, rates } = datedSlots(h0);
      const slots = new Map<string, StateSlot>([
        ['tree.nodeTimes', nodeTimesStateSlot(times)],
        ['tree.clockRates', clockRatesStateSlot(rates)],
        ['tree.root', rootStateSlot(root)],
        ['bdsky.Re', { kind: 'RealArray', value: [...RE0] }],
        ['bdsky.delta', { kind: 'RealArray', value: [DELTA0] }],
        ['bdsky.s', { kind: 'RealArray', value: [S0] }],
      ]);
      const moves: LogTargetTerm = {
        name: 'm2moves', stateSchema: [], requiredConstraints: {}, logProb: () => 0,
        operators: [nodeHeightSlideOp(), timesScalingOp({ logScaleBound: D }), rootHeightSlideOp({ logScaleBound: D }), upDownOp({ logScaleBound: D, strict: true })],
        sampleInitial: () => new Map<string, StateSlot>(),
      };
      const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
      const result = await runMCMC(h0, {
        seed: SEED, numIterations: N, params: { sub: rm, indel: INDEL },
        betaPower: 1, bandWidth: Infinity, thinning: 1, burnIn: 0, skipSampledHistoriesStorage: true,
        moveWeights: {
          treeScale: 0, branchSlide: 0, alignSubtree: 0, alignBranch: 0, alignNode: 0, pruneGraft: 0,
          pruneGraftAlign: 0, nni: 0, nniAlign: 0, reattachMtm: 0, sliceBranch: 0, slideNode: 0,
        } as Record<string, number>,
        resumeExtra: slots,
        priorTerms: [
          bdskyTerm({ intervals: L, samplingFraction: RHO, conditionOnSampling: true, rePriorLogMean: RE_LM, rePriorLogSd: RE_LSD, deltaPriorRate: DELTA_RATE, rootAgePriorRate: ROOT_RATE, initialDelta: DELTA0, initialS: S0, initialSigma: SLIDE_SIGMA, reWeight: 1, deltaWeight: 1, sWeight: 1 }),
          strictClockTerm({ logMean: M, logSd: SIGMA }), moves,
        ],
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        onProposal: (_a: any, _b: any, _iter: number, moveType: string, accepted: boolean, _c: any, _d: any, logHR?: number) => {
          rec.push({ moveType, logHR: logHR ?? -Infinity, accepted });
        },
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
      } as any);
      expect(rec.length).toBe(N);

      const { q, pi } = qFlatAndPi(rm);
      const ntArr = [...times.entries()].map(([n, t]) => [n, t]);
      const crArr = [...rates.entries()].map(([bk, r]) => { const [lo, hi] = parseBranch(bk); return [lo, hi, r]; });
      const mode2Json = JSON.stringify({
        root, node_times: ntArr, clock_rates: crArr, ne: 1.0, sample_ne: false, ne_hyper_rate: 1.0,
        clock_log_mean: M, clock_log_sd: SIGMA,
        w_node_height: 1, w_times_scaling: 1, w_root_height: 1, w_up_down: 1, w_ne_gibbs: 0,
        time_log_scale_bound: D, ud_log_scale_bound: D, ucln: false,
        tree_prior_kind: 'bdsky',
        bdsky_re: [...RE0], bdsky_delta: DELTA0, bdsky_s: S0, sample_bdsky: true, bdsky_rho: RHO,
        bdsky_condition_on_sampling: true, bdsky_change_times: [],
        bdsky_re_log_mean: RE_LM, bdsky_re_log_sd: RE_LSD, bdsky_delta_prior_rate: DELTA_RATE,
        bdsky_root_age_prior_rate: ROOT_RATE, bdsky_slide_sigma: SLIDE_SIGMA,
        w_bdsky_re_slide: 1, w_bdsky_delta_slide: 1, w_bdsky_s_slide: 1,
      });
      const args = [serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N,
        0, 0, 0.1, 0, 0, 0, 0, 0, 0, 0, 0, 0.5, 0, 2, Infinity, Infinity, 0, 4, 1, 0, 0, 0, true, '', '', '',
        new Uint32Array(0), new Uint32Array(0), mode2Json];
      const out = JSON.parse(mod.engine_move_chain!(...args, false, '', '', '', '', '', '', '', '', '', '', '', Infinity, false, 0, false, '', '', '')) as {
        trace: { move_type: number; log_hr: number; accepted: boolean }[];
        final_branch_lengths: [number, number, number][];
        final_node_times: [number, number][] | null;
        final_clock_rates: [number, number, number][] | null;
        final_tree_prior_params: number[];
      };
      expect(out.trace.length).toBe(N);
      const mtName = (t: number) => (t === 0 ? 'treeScale' : t === 1 ? 'branchSlide' : 'termOperator');
      let maxHR = 0, mtMismatch = 0, accMismatch = 0, nAcc = 0;
      const codeCounts: Record<number, number> = {};
      for (let i = 0; i < N; i++) {
        codeCounts[out.trace[i].move_type] = (codeCounts[out.trace[i].move_type] ?? 0) + 1;
        if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
        if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
        if (Number.isFinite(out.trace[i].log_hr) && Number.isFinite(rec[i].logHR)) maxHR = Math.max(maxHR, Math.abs(out.trace[i].log_hr - rec[i].logHR));
        else if (Number.isFinite(out.trace[i].log_hr) !== Number.isFinite(rec[i].logHR)) accMismatch++;
        if (out.trace[i].accepted) nAcc++;
      }
      const tsNodeTimes = nodeTimesFromState(result.finalExtra)!;
      const tsClockRates = clockRatesFromState(result.finalExtra)!;
      const tsRe = (result.finalExtra.get('bdsky.Re') as { value: number[] }).value;
      const tsDelta = (result.finalExtra.get('bdsky.delta') as { value: number[] }).value[0];
      const tsS = (result.finalExtra.get('bdsky.s') as { value: number[] }).value[0];
      let ntMismatch = 0;
      for (const [n, t] of out.final_node_times!) if (tsNodeTimes.get(n) !== t) ntMismatch++;
      let crMismatch = 0;
      for (const [lo, hi, r] of out.final_clock_rates!) if (tsClockRates.get(makeBranchKey(lo, hi)) !== r) crMismatch++;
      // final_tree_prior_params = [Re0,Re1,Re2, δ, s]
      let paramMismatch = 0;
      for (let k = 0; k < L; k++) if (out.final_tree_prior_params[k] !== tsRe[k]) paramMismatch++;
      if (out.final_tree_prior_params[L] !== tsDelta) paramMismatch++;
      if (out.final_tree_prior_params[L + 1] !== tsS) paramMismatch++;
      let blMismatch = 0;
      for (const [lo, hi, len] of out.final_branch_lengths) {
        if (result.finalHistory.branchLength.get(makeBranchKey(lo, hi)) !== len) blMismatch++;
      }
      const reMoved = tsRe.some((v, k) => v !== RE0[k]);
      // eslint-disable-next-line no-console
      console.log(`[Mode2 BDSKY ${cse.name}] N=${N} accepted=${nAcc} codes=${JSON.stringify(codeCounts)} mtMismatch=${mtMismatch} accMismatch=${accMismatch} maxHRΔ=${maxHR.toExponential(2)} ntMismatch=${ntMismatch} crMismatch=${crMismatch} paramMismatch=${paramMismatch} blMismatch=${blMismatch} reMoved=${reMoved} tsRe=${JSON.stringify(tsRe.map(v => +v.toFixed(4)))} tsDelta=${tsDelta.toFixed(4)} tsS=${tsS.toFixed(4)}`);
      expect(mtMismatch).toBe(0);
      expect(accMismatch).toBe(0);
      expect(maxHR).toBeLessThan(1e-9);
      expect(ntMismatch).toBe(0);
      expect(crMismatch).toBe(0);
      expect(paramMismatch).toBe(0); // final Re[]/δ/s bit-identical
      expect(blMismatch).toBe(0);
      expect(nAcc).toBeGreaterThan(0);
      expect(reMoved).toBe(true); // the per-interval R_e slide actually moved (non-vacuous)
    });
  }
});

// ============================================================================
// §29 (Mode-2 × BDSKY ρ=0 pure-serial + EXPLICIT change-times) — coverage-hardening variant closing
// the adversarial-review gaps: ρ=0 (serial epidemic, nExtant·lnρ term vanishes, ALL tips serial incl.
// age-0 tips ⇒ the age-0-serial-tip logQ(0)=0 path), and FIXED explicit change-times (exercises the
// L = bdsky_re.len() vs changeTimes.length+1 seam + the fixed-boundary path).  Same dated chain vs
// runMCMC over 4/6/8-taxon × DNA/protein, N=120.
// ============================================================================
describe('§29 (Mode-2 × BDSKY ρ=0 + explicit-CT) — pure-serial dated BDSKY×strict over 4/6/8-taxon × DNA/protein == runMCMC', () => {
  const mod = getWasmModuleSync() as unknown as { engine_move_chain?: (...a: unknown[]) => string } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const SEED = 424242, N = 120, M = 0.15, SIGMA = 0.6, D = 0.6, GAP = 0.5;
  const RE0 = [1.3, 0.9, 1.6], DELTA0 = 1.1, S0 = 0.5, CT = [0.3, 0.6], SLIDE_SIGMA = 0.3;
  function datedSlots(h: History): { root: number; times: Map<number, number>; rates: Map<import('../tree').BranchKey, number> } {
    const root = canonicalRoot(h.tree);
    const shared = Math.exp(M);
    const leaves = [...GetTreeNodes(h.tree)].filter(n => degree(n, h.tree) <= 1).sort((a, b) => a - b);
    const leafAge = new Map<number, number>();
    let k = 0;
    leaves.forEach((n, i) => { if (i % 2 === 1) { leafAge.set(n, 0.05 + k * 0.03); k++; } else leafAge.set(n, 0); });
    const times = new Map<number, number>();
    const assign = (n: number): number => {
      const c = times.get(n);
      if (c !== undefined) return c;
      if (degree(n, h.tree) <= 1) { const t = leafAge.get(n)!; times.set(n, t); return t; }
      let mx = 0; for (const ch of Children(n, h.tree, root)) mx = Math.max(mx, assign(ch));
      const t = mx + GAP; times.set(n, t); return t;
    };
    assign(root);
    for (const n of GetTreeNodes(h.tree)) if (!times.has(n)) times.set(n, 0);
    const rates = new Map([...h.tree].map(bk => [bk, shared] as const));
    return { root, times, rates };
  }
  for (const cse of CASES) {
    test(`${cse.name}: ρ=0 explicit-CT BDSKY chain matches runMCMC (final Re[]/δ/s + ages/rates bit-identical)`, async () => {
      const h0 = cse.hist();
      const rm = cse.rm();
      const { root, times, rates } = datedSlots(h0);
      const slots = new Map<string, StateSlot>([
        ['tree.nodeTimes', nodeTimesStateSlot(times)],
        ['tree.clockRates', clockRatesStateSlot(rates)],
        ['tree.root', rootStateSlot(root)],
        ['bdsky.Re', { kind: 'RealArray', value: [...RE0] }],
        ['bdsky.delta', { kind: 'RealArray', value: [DELTA0] }],
        ['bdsky.s', { kind: 'RealArray', value: [S0] }],
      ]);
      const moves: LogTargetTerm = {
        name: 'm2moves', stateSchema: [], requiredConstraints: {}, logProb: () => 0,
        operators: [nodeHeightSlideOp(), timesScalingOp({ logScaleBound: D }), rootHeightSlideOp({ logScaleBound: D }), upDownOp({ logScaleBound: D, strict: true })],
        sampleInitial: () => new Map<string, StateSlot>(),
      };
      const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
      const result = await runMCMC(h0, {
        seed: SEED, numIterations: N, params: { sub: rm, indel: INDEL },
        betaPower: 1, bandWidth: Infinity, thinning: 1, burnIn: 0, skipSampledHistoriesStorage: true,
        moveWeights: { treeScale: 0, branchSlide: 0, alignSubtree: 0, alignBranch: 0, alignNode: 0, pruneGraft: 0, pruneGraftAlign: 0, nni: 0, nniAlign: 0, reattachMtm: 0, sliceBranch: 0, slideNode: 0 } as Record<string, number>,
        resumeExtra: slots,
        priorTerms: [
          bdskyTerm({ changeTimes: CT, samplingFraction: 0, conditionOnSampling: true, initialDelta: DELTA0, initialS: S0, initialSigma: SLIDE_SIGMA, reWeight: 1, deltaWeight: 1, sWeight: 1 }),
          strictClockTerm({ logMean: M, logSd: SIGMA }), moves,
        ],
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        onProposal: (_a: any, _b: any, _iter: number, moveType: string, accepted: boolean, _c: any, _d: any, logHR?: number) => { rec.push({ moveType, logHR: logHR ?? -Infinity, accepted }); },
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
      } as any);
      expect(rec.length).toBe(N);
      const { q, pi } = qFlatAndPi(rm);
      const ntArr = [...times.entries()].map(([n, t]) => [n, t]);
      const crArr = [...rates.entries()].map(([bk, r]) => { const [lo, hi] = parseBranch(bk); return [lo, hi, r]; });
      const mode2Json = JSON.stringify({
        root, node_times: ntArr, clock_rates: crArr, ne: 1.0, sample_ne: false, ne_hyper_rate: 1.0,
        clock_log_mean: M, clock_log_sd: SIGMA, w_node_height: 1, w_times_scaling: 1, w_root_height: 1, w_up_down: 1, w_ne_gibbs: 0,
        time_log_scale_bound: D, ud_log_scale_bound: D, ucln: false,
        tree_prior_kind: 'bdsky', bdsky_re: [...RE0], bdsky_delta: DELTA0, bdsky_s: S0, sample_bdsky: true,
        bdsky_rho: 0, bdsky_condition_on_sampling: true, bdsky_change_times: [...CT],
        bdsky_re_log_mean: 0, bdsky_re_log_sd: 1, bdsky_delta_prior_rate: 1, bdsky_root_age_prior_rate: 1,
        bdsky_slide_sigma: SLIDE_SIGMA, w_bdsky_re_slide: 1, w_bdsky_delta_slide: 1, w_bdsky_s_slide: 1,
      });
      const args = [serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N, 0, 0, 0.1, 0, 0, 0, 0, 0, 0, 0, 0, 0.5, 0, 2, Infinity, Infinity, 0, 4, 1, 0, 0, 0, true, '', '', '', new Uint32Array(0), new Uint32Array(0), mode2Json];
      const out = JSON.parse(mod.engine_move_chain!(...args, false, '', '', '', '', '', '', '', '', '', '', '', Infinity, false, 0, false, '', '', '')) as { trace: { move_type: number; log_hr: number; accepted: boolean }[]; final_branch_lengths: [number, number, number][]; final_node_times: [number, number][] | null; final_clock_rates: [number, number, number][] | null; final_tree_prior_params: number[] };
      expect(out.trace.length).toBe(N);
      const mtName = (t: number) => (t === 0 ? 'treeScale' : t === 1 ? 'branchSlide' : 'termOperator');
      let maxHR = 0, mtMismatch = 0, accMismatch = 0, nAcc = 0;
      for (let i = 0; i < N; i++) {
        if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
        if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
        if (Number.isFinite(out.trace[i].log_hr) && Number.isFinite(rec[i].logHR)) maxHR = Math.max(maxHR, Math.abs(out.trace[i].log_hr - rec[i].logHR));
        else if (Number.isFinite(out.trace[i].log_hr) !== Number.isFinite(rec[i].logHR)) accMismatch++;
        if (out.trace[i].accepted) nAcc++;
      }
      const tsNodeTimes = nodeTimesFromState(result.finalExtra)!;
      const tsClockRates = clockRatesFromState(result.finalExtra)!;
      const tsRe = (result.finalExtra.get('bdsky.Re') as { value: number[] }).value;
      const tsDelta = (result.finalExtra.get('bdsky.delta') as { value: number[] }).value[0];
      const tsS = (result.finalExtra.get('bdsky.s') as { value: number[] }).value[0];
      let ntMismatch = 0; for (const [n, t] of out.final_node_times!) if (tsNodeTimes.get(n) !== t) ntMismatch++;
      let crMismatch = 0; for (const [lo, hi, r] of out.final_clock_rates!) if (tsClockRates.get(makeBranchKey(lo, hi)) !== r) crMismatch++;
      let paramMismatch = 0; for (let k2 = 0; k2 < 3; k2++) if (out.final_tree_prior_params[k2] !== tsRe[k2]) paramMismatch++;
      if (out.final_tree_prior_params[3] !== tsDelta) paramMismatch++;
      if (out.final_tree_prior_params[4] !== tsS) paramMismatch++;
      let blMismatch = 0; for (const [lo, hi, len] of out.final_branch_lengths) if (result.finalHistory.branchLength.get(makeBranchKey(lo, hi)) !== len) blMismatch++;
      // eslint-disable-next-line no-console
      console.log(`[Mode2 BDSKY ρ=0 ${cse.name}] N=${N} accepted=${nAcc} mtMismatch=${mtMismatch} accMismatch=${accMismatch} maxHRΔ=${maxHR.toExponential(2)} ntMismatch=${ntMismatch} crMismatch=${crMismatch} paramMismatch=${paramMismatch} blMismatch=${blMismatch}`);
      expect(mtMismatch).toBe(0); expect(accMismatch).toBe(0); expect(maxHR).toBeLessThan(1e-9);
      expect(ntMismatch).toBe(0); expect(crMismatch).toBe(0); expect(paramMismatch).toBe(0); expect(blMismatch).toBe(0);
      expect(nAcc).toBeGreaterThan(0);
    });
  }
});

// ============================================================================
// §29 (Mode-2 × BDSIR) — the birth-death SIR: skyline with per-interval R_e PINNED by a deterministic
// SIR RK4 solve (β=R0·δ, λ_i=β·S(t_i)/N; origin = root age, NOT sampled; I0=1 fixed).  Free scalars
// R0/δ/s (N fixed).  Mixed serial+extant tips (ρ=0.5), L=5.  Slides R0Slide(mult)/deltaSlide(mult)/
// sSlide(logit).  N=120.  Same dated chain vs runMCMC over 4/6/8-taxon × DNA/protein.  betaPower:1.
// ============================================================================
describe('§29 (Mode-2 × BDSIR) — dated birth-death-SIR×strict chain (L=5, RK4-pinned) over 4/6/8-taxon × DNA/protein == runMCMC', () => {
  const mod = getWasmModuleSync() as unknown as { engine_move_chain?: (...a: unknown[]) => string } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const SEED = 626364, N = 120, M = 0.15, SIGMA = 0.6, D = 0.6, GAP = 0.5;
  const R0_0 = 2.0, DELTA0 = 1.0, S0 = 0.4, RHO = 0.5, L = 5, NPOP = 1000;
  const R0_LM = Math.log(2), R0_LSD = 1.0, DELTA_RATE = 1.0, ROOT_RATE = 1.0, SLIDE_SIGMA = 0.3;
  function datedSlots(h: History): { root: number; times: Map<number, number>; rates: Map<import('../tree').BranchKey, number> } {
    const root = canonicalRoot(h.tree);
    const shared = Math.exp(M);
    const leaves = [...GetTreeNodes(h.tree)].filter(n => degree(n, h.tree) <= 1).sort((a, b) => a - b);
    const leafAge = new Map<number, number>();
    let k = 0;
    leaves.forEach((n, i) => { if (i % 2 === 1) { leafAge.set(n, 0.05 + k * 0.03); k++; } else leafAge.set(n, 0); });
    const times = new Map<number, number>();
    const assign = (n: number): number => {
      const c = times.get(n);
      if (c !== undefined) return c;
      if (degree(n, h.tree) <= 1) { const t = leafAge.get(n)!; times.set(n, t); return t; }
      let mx = 0; for (const ch of Children(n, h.tree, root)) mx = Math.max(mx, assign(ch));
      const t = mx + GAP; times.set(n, t); return t;
    };
    assign(root);
    for (const n of GetTreeNodes(h.tree)) if (!times.has(n)) times.set(n, 0);
    const rates = new Map([...h.tree].map(bk => [bk, shared] as const));
    return { root, times, rates };
  }
  // Two variants: (a) the LIVE-default fixed-N path; (b) the SAMPLED-N path (NSlide arm 41 + N~LogNormal
  // density branch + the 4th sampled-param + the derived nLogMean=log(N) default) at a NON-DEFAULT
  // subSteps=800 (a genuine non-200 RK4 grid ⇒ exercises the Some-conversion + h=origin/800), closing the
  // BDSIR review test-gaps (sampled-N + non-default-subSteps parity).  ASSERTS maxHRΔ EXACTLY 0 (not <1e-9)
  // per the canary discipline: the SIR path is bit-identical, so a future ~1e-14 RK4/interp regression must fail.
  const VARIANTS = [
    { label: 'fixed-N', sampleN: false, subSteps: -1, nLogSd: 1, fixed: false },
    { label: 'sampled-N + subSteps=800', sampleN: true, subSteps: 800, nLogSd: 0.7, fixed: false },
    // The UNSAMPLED dispatch branch (bdsirTermFixed-equivalent: density + rootAge-Exp, no R0/δ/N priors),
    // exercised via node/clock moves whose logHR recomputes the fixed-branch density (no BDSIR slides).
    { label: 'fixed-term (unsampled)', sampleN: false, subSteps: -1, nLogSd: 1, fixed: true },
  ];
  for (const V of VARIANTS) {
  for (const cse of CASES) {
    test(`${cse.name} [${V.label}]: dated BDSIR chain matches runMCMC (final R0/δ/s${V.sampleN ? '/N' : ''} + ages/rates + branch lengths bit-identical)`, async () => {
      const h0 = cse.hist();
      const rm = cse.rm();
      const { root, times, rates } = datedSlots(h0);
      const slots = new Map<string, StateSlot>([
        ['tree.nodeTimes', nodeTimesStateSlot(times)],
        ['tree.clockRates', clockRatesStateSlot(rates)],
        ['tree.root', rootStateSlot(root)],
      ]);
      if (!V.fixed) {
        // The SAMPLED term owns bdsir.R0/δ/s slots; the FIXED term takes them as constant args.
        slots.set('bdsir.R0', { kind: 'RealArray', value: [R0_0] });
        slots.set('bdsir.delta', { kind: 'RealArray', value: [DELTA0] });
        slots.set('bdsir.s', { kind: 'RealArray', value: [S0] });
        if (V.sampleN) slots.set('bdsir.N', { kind: 'RealArray', value: [NPOP] });
      }
      const moves: LogTargetTerm = {
        name: 'm2moves', stateSchema: [], requiredConstraints: {}, logProb: () => 0,
        operators: [nodeHeightSlideOp(), timesScalingOp({ logScaleBound: D }), rootHeightSlideOp({ logScaleBound: D }), upDownOp({ logScaleBound: D, strict: true })],
        sampleInitial: () => new Map<string, StateSlot>(),
      };
      const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
      const result = await runMCMC(h0, {
        seed: SEED, numIterations: N, params: { sub: rm, indel: INDEL },
        betaPower: 1, bandWidth: Infinity, thinning: 1, burnIn: 0, skipSampledHistoriesStorage: true,
        moveWeights: { treeScale: 0, branchSlide: 0, alignSubtree: 0, alignBranch: 0, alignNode: 0, pruneGraft: 0, pruneGraftAlign: 0, nni: 0, nniAlign: 0, reattachMtm: 0, sliceBranch: 0, slideNode: 0 } as Record<string, number>,
        resumeExtra: slots,
        priorTerms: [
          // nPriorLogMean OMITTED ⇒ TS derives nLogMean = log(populationSize); the wire passes that derived
          // value explicitly (what a faithful CLI wire-builder computes), so the N-density mean is bit-checked.
          V.fixed
            ? bdsirTermFixed(R0_0, DELTA0, S0, NPOP, { intervals: L, samplingFraction: RHO, conditionOnSampling: true, rootAgePriorRate: ROOT_RATE })
            : bdsirTerm({ intervals: L, samplingFraction: RHO, conditionOnSampling: true, r0PriorLogMean: R0_LM, r0PriorLogSd: R0_LSD, deltaPriorRate: DELTA_RATE, rootAgePriorRate: ROOT_RATE, initialR0: R0_0, initialDelta: DELTA0, initialS: S0, initialSigma: SLIDE_SIGMA, r0Weight: 1, deltaWeight: 1, sWeight: 1, populationSize: NPOP, sampleN: V.sampleN, subSteps: V.subSteps === -1 ? undefined : V.subSteps, ...(V.sampleN ? { nWeight: 1, nPriorLogSd: V.nLogSd } : {}) }),
          strictClockTerm({ logMean: M, logSd: SIGMA }), moves,
        ],
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        onProposal: (_a: any, _b: any, _iter: number, moveType: string, accepted: boolean, _c: any, _d: any, logHR?: number) => { rec.push({ moveType, logHR: logHR ?? -Infinity, accepted }); },
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
      } as any);
      expect(rec.length).toBe(N);
      const { q, pi } = qFlatAndPi(rm);
      const ntArr = [...times.entries()].map(([n, t]) => [n, t]);
      const crArr = [...rates.entries()].map(([bk, r]) => { const [lo, hi] = parseBranch(bk); return [lo, hi, r]; });
      const mode2Json = JSON.stringify({
        root, node_times: ntArr, clock_rates: crArr, ne: 1.0, sample_ne: false, ne_hyper_rate: 1.0,
        clock_log_mean: M, clock_log_sd: SIGMA, w_node_height: 1, w_times_scaling: 1, w_root_height: 1, w_up_down: 1, w_ne_gibbs: 0,
        time_log_scale_bound: D, ud_log_scale_bound: D, ucln: false,
        tree_prior_kind: 'bdsir',
        bdsir_r0: R0_0, bdsir_delta: DELTA0, bdsir_s: S0, bdsir_n: NPOP, sample_bdsir: !V.fixed, sample_bdsir_n: V.sampleN,
        bdsir_intervals: L, bdsir_rho: RHO, bdsir_condition_on_sampling: true, bdsir_substeps: V.subSteps,
        bdsir_r0_log_mean: R0_LM, bdsir_r0_log_sd: R0_LSD, bdsir_delta_prior_rate: DELTA_RATE,
        bdsir_n_log_mean: Math.log(NPOP), bdsir_n_log_sd: V.sampleN ? V.nLogSd : 1, bdsir_root_age_prior_rate: ROOT_RATE, bdsir_slide_sigma: SLIDE_SIGMA,
        w_bdsir_r0_slide: 1, w_bdsir_delta_slide: 1, w_bdsir_s_slide: 1, w_bdsir_n_slide: V.sampleN ? 1 : 0,
      });
      const args = [serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N, 0, 0, 0.1, 0, 0, 0, 0, 0, 0, 0, 0, 0.5, 0, 2, Infinity, Infinity, 0, 4, 1, 0, 0, 0, true, '', '', '', new Uint32Array(0), new Uint32Array(0), mode2Json];
      const out = JSON.parse(mod.engine_move_chain!(...args, false, '', '', '', '', '', '', '', '', '', '', '', Infinity, false, 0, false, '', '', '')) as { trace: { move_type: number; log_hr: number; accepted: boolean }[]; final_branch_lengths: [number, number, number][]; final_node_times: [number, number][] | null; final_clock_rates: [number, number, number][] | null; final_tree_prior_params: number[] };
      expect(out.trace.length).toBe(N);
      const mtName = (t: number) => (t === 0 ? 'treeScale' : t === 1 ? 'branchSlide' : 'termOperator');
      let maxHR = 0, mtMismatch = 0, accMismatch = 0, nAcc = 0;
      const codeCounts: Record<number, number> = {};
      for (let i = 0; i < N; i++) {
        codeCounts[out.trace[i].move_type] = (codeCounts[out.trace[i].move_type] ?? 0) + 1;
        if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
        if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
        if (Number.isFinite(out.trace[i].log_hr) && Number.isFinite(rec[i].logHR)) maxHR = Math.max(maxHR, Math.abs(out.trace[i].log_hr - rec[i].logHR));
        else if (Number.isFinite(out.trace[i].log_hr) !== Number.isFinite(rec[i].logHR)) accMismatch++;
        if (out.trace[i].accepted) nAcc++;
      }
      const tsNodeTimes = nodeTimesFromState(result.finalExtra)!;
      const tsClockRates = clockRatesFromState(result.finalExtra)!;
      // The FIXED term owns no slots — R0/δ/s are constant args, echoed by the engine's readout.
      const tsR0 = V.fixed ? R0_0 : (result.finalExtra.get('bdsir.R0') as { value: number[] }).value[0];
      const tsDelta = V.fixed ? DELTA0 : (result.finalExtra.get('bdsir.delta') as { value: number[] }).value[0];
      const tsS = V.fixed ? S0 : (result.finalExtra.get('bdsir.s') as { value: number[] }).value[0];
      let ntMismatch = 0; for (const [n, t] of out.final_node_times!) if (tsNodeTimes.get(n) !== t) ntMismatch++;
      let crMismatch = 0; for (const [lo, hi, r] of out.final_clock_rates!) if (tsClockRates.get(makeBranchKey(lo, hi)) !== r) crMismatch++;
      let paramMismatch = 0;
      if (out.final_tree_prior_params[0] !== tsR0) paramMismatch++;
      if (out.final_tree_prior_params[1] !== tsDelta) paramMismatch++;
      if (out.final_tree_prior_params[2] !== tsS) paramMismatch++;
      // Sampled-N: the 4th sampled param (arm-41 NSlide output) must be bit-identical; the NSlide op (code 41)
      // must fire in the trace (⇒ its logHR is folded into maxHR); N must move off its start (non-vacuous).
      let tsN = NPOP, nMoved = false; const code41 = (codeCounts[41] ?? 0) > 0;
      if (V.sampleN) {
        tsN = (result.finalExtra.get('bdsir.N') as { value: number[] }).value[0];
        if (out.final_tree_prior_params[3] !== tsN) paramMismatch++;
        nMoved = tsN !== NPOP;
      }
      let blMismatch = 0; for (const [lo, hi, len] of out.final_branch_lengths) if (result.finalHistory.branchLength.get(makeBranchKey(lo, hi)) !== len) blMismatch++;
      const r0Moved = tsR0 !== R0_0;
      // eslint-disable-next-line no-console
      console.log(`[Mode2 BDSIR ${cse.name} ${V.label}] N=${N} accepted=${nAcc} codes=${JSON.stringify(codeCounts)} mtMismatch=${mtMismatch} accMismatch=${accMismatch} maxHRΔ=${maxHR.toExponential(2)} ntMismatch=${ntMismatch} crMismatch=${crMismatch} paramMismatch=${paramMismatch} blMismatch=${blMismatch} r0Moved=${r0Moved}${V.sampleN ? ` code41=${code41} nMoved=${nMoved} tsN=${tsN.toFixed(2)}` : ''} tsR0=${tsR0.toFixed(4)} tsDelta=${tsDelta.toFixed(4)} tsS=${tsS.toFixed(4)}`);
      expect(mtMismatch).toBe(0); expect(accMismatch).toBe(0); expect(maxHR).toBe(0);
      expect(ntMismatch).toBe(0); expect(crMismatch).toBe(0); expect(paramMismatch).toBe(0); expect(blMismatch).toBe(0);
      expect(nAcc).toBeGreaterThan(0);
      if (!V.fixed) expect(r0Moved).toBe(true);
      if (V.sampleN) { expect(code41).toBe(true); expect(nMoved).toBe(true); }
    });
  }
  }
});

// ============================================================================
// §29 (Mode-2 × PhyDyn) — the SIR COALESCENT (Volz): a deterministic SIR (δ≡γ pure recovery, no ψ, no
// sampling s) pins Ne(age)=N·I(origin−age)/(2β·S(origin−age)), evaluated via a route-A hazard accumulator.
// origin is a SAMPLED scalar strictly ABOVE the root.  Contemporaneous coalescent (all leaves age 0).
// Two variants: (a) fixed-N with AUTO substeps (subStepsFor, the CLI default — M varies with origin as
// the origin slide moves it); (b) sampled-N + an explicit non-default subSteps=1500 (a fixed grid).
// Slides R0Slide(42)/gammaSlide(43)/originSlide(44)/[NSlide(45)], all multiplicative log-space, σ FIXED.
// origin pre-seeded valid-by-construction (rootAge·1.5+2 ⇒ origin>rootAge AND I(origin−rootAge)≥#leaves).
// N=120.  Same dated chain vs runMCMC over 4/6/8-taxon × DNA/protein.  ASSERTS maxHRΔ EXACTLY 0.
// ============================================================================
describe('§29 (Mode-2 × PhyDyn) — dated SIR-coalescent×strict chain (RK4-pinned Ne, sampled origin) over 4/6/8-taxon × DNA/protein == runMCMC', () => {
  const mod = getWasmModuleSync() as unknown as { engine_move_chain?: (...a: unknown[]) => string } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const SEED = 727476, N = 120, M = 0.15, SIGMA = 0.6, D = 0.6, GAP = 0.5;
  const R0_0 = 2.5, GAMMA0 = 1.0, NPOP = 1000;
  const R0_LM = Math.log(2), R0_LSD = 0.5, GAMMA_RATE = 1.0, ORIGIN_RATE = 1.0, N_LSD = 1, SLIDE_SIGMA = 0.3;
  function datedSlots(h: History): { root: number; times: Map<number, number>; rates: Map<import('../tree').BranchKey, number> } {
    const root = canonicalRoot(h.tree);
    const shared = Math.exp(M);
    const times = new Map<number, number>();
    const assign = (n: number): number => {
      const c = times.get(n);
      if (c !== undefined) return c;
      if (degree(n, h.tree) <= 1) { times.set(n, 0); return 0; } // contemporaneous coalescent
      let mx = 0; for (const ch of Children(n, h.tree, root)) mx = Math.max(mx, assign(ch));
      const t = mx + GAP; times.set(n, t); return t;
    };
    assign(root);
    for (const n of GetTreeNodes(h.tree)) if (!times.has(n)) times.set(n, 0);
    const rates = new Map([...h.tree].map(bk => [bk, shared] as const));
    return { root, times, rates };
  }
  const VARIANTS = [
    { label: 'fixed-N + auto-substeps', sampleN: false, subSteps: -1, fixed: false },
    { label: 'sampled-N + subSteps=1500', sampleN: true, subSteps: 1500, fixed: false },
    // The UNSAMPLED dispatch branch (phydynTermFixed-equivalent: density + origin-Exp, no R0/γ/N priors),
    // exercised via node/clock moves whose logHR recomputes the fixed-branch density (no PhyDyn slides).
    { label: 'fixed-term (unsampled)', sampleN: false, subSteps: -1, fixed: true },
  ];
  for (const V of VARIANTS) {
  for (const cse of CASES) {
    test(`${cse.name} [${V.label}]: dated PhyDyn chain matches runMCMC (final R0/γ/origin${V.sampleN ? '/N' : ''} + ages/rates + branch lengths bit-identical)`, async () => {
      const h0 = cse.hist();
      const rm = cse.rm();
      const { root, times, rates } = datedSlots(h0);
      const rootAge = Math.max(...[...times.values()]);
      const origin = rootAge * 1.5 + 2.0; // valid-by-construction: origin>rootAge AND I(origin−rootAge)≥#leaves
      const slots = new Map<string, StateSlot>([
        ['tree.nodeTimes', nodeTimesStateSlot(times)],
        ['tree.clockRates', clockRatesStateSlot(rates)],
        ['tree.root', rootStateSlot(root)],
      ]);
      if (!V.fixed) {
        // The SAMPLED term owns phydyn.R0/γ/origin slots; the FIXED term takes them as constant args.
        slots.set('phydyn.R0', { kind: 'RealArray', value: [R0_0] });
        slots.set('phydyn.gamma', { kind: 'RealArray', value: [GAMMA0] });
        slots.set('phydyn.origin', { kind: 'RealArray', value: [origin] });
        if (V.sampleN) slots.set('phydyn.N', { kind: 'RealArray', value: [NPOP] });
      }
      const moves: LogTargetTerm = {
        name: 'm2moves', stateSchema: [], requiredConstraints: {}, logProb: () => 0,
        operators: [nodeHeightSlideOp(), timesScalingOp({ logScaleBound: D }), rootHeightSlideOp({ logScaleBound: D }), upDownOp({ logScaleBound: D, strict: true })],
        sampleInitial: () => new Map<string, StateSlot>(),
      };
      const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
      const result = await runMCMC(h0, {
        seed: SEED, numIterations: N, params: { sub: rm, indel: INDEL },
        betaPower: 1, bandWidth: Infinity, thinning: 1, burnIn: 0, skipSampledHistoriesStorage: true,
        moveWeights: { treeScale: 0, branchSlide: 0, alignSubtree: 0, alignBranch: 0, alignNode: 0, pruneGraft: 0, pruneGraftAlign: 0, nni: 0, nniAlign: 0, reattachMtm: 0, sliceBranch: 0, slideNode: 0 } as Record<string, number>,
        resumeExtra: slots,
        priorTerms: [
          V.fixed
            ? phydynTermFixed(R0_0, GAMMA0, NPOP, origin, { originPriorRate: ORIGIN_RATE })
            : phydynTerm({ initialR0: R0_0, initialGamma: GAMMA0, initialOrigin: origin, populationSize: NPOP, sampleN: V.sampleN, r0PriorLogMean: R0_LM, r0PriorLogSd: R0_LSD, gammaPriorRate: GAMMA_RATE, originPriorRate: ORIGIN_RATE, r0Weight: 1, gammaWeight: 1, originWeight: 1, initialSigma: SLIDE_SIGMA, subSteps: V.subSteps === -1 ? undefined : V.subSteps, ...(V.sampleN ? { nWeight: 1, nPriorLogSd: N_LSD } : {}) }),
          strictClockTerm({ logMean: M, logSd: SIGMA }), moves,
        ],
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        onProposal: (_a: any, _b: any, _iter: number, moveType: string, accepted: boolean, _c: any, _d: any, logHR?: number) => { rec.push({ moveType, logHR: logHR ?? -Infinity, accepted }); },
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
      } as any);
      expect(rec.length).toBe(N);
      const { q, pi } = qFlatAndPi(rm);
      const ntArr = [...times.entries()].map(([n, t]) => [n, t]);
      const crArr = [...rates.entries()].map(([bk, r]) => { const [lo, hi] = parseBranch(bk); return [lo, hi, r]; });
      const mode2Json = JSON.stringify({
        root, node_times: ntArr, clock_rates: crArr, ne: 1.0, sample_ne: false, ne_hyper_rate: 1.0,
        clock_log_mean: M, clock_log_sd: SIGMA, w_node_height: 1, w_times_scaling: 1, w_root_height: 1, w_up_down: 1, w_ne_gibbs: 0,
        time_log_scale_bound: D, ud_log_scale_bound: D, ucln: false,
        tree_prior_kind: 'phydyn',
        phydyn_r0: R0_0, phydyn_gamma: GAMMA0, phydyn_origin: origin, phydyn_n: NPOP,
        sample_phydyn: !V.fixed, sample_phydyn_n: V.sampleN, phydyn_substeps: V.subSteps,
        phydyn_r0_log_mean: R0_LM, phydyn_r0_log_sd: R0_LSD, phydyn_gamma_prior_rate: GAMMA_RATE,
        phydyn_origin_prior_rate: ORIGIN_RATE, phydyn_n_log_mean: Math.log(NPOP), phydyn_n_log_sd: N_LSD, phydyn_slide_sigma: SLIDE_SIGMA,
        w_phydyn_r0_slide: 1, w_phydyn_gamma_slide: 1, w_phydyn_origin_slide: 1, w_phydyn_n_slide: V.sampleN ? 1 : 0,
      });
      const args = [serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N, 0, 0, 0.1, 0, 0, 0, 0, 0, 0, 0, 0, 0.5, 0, 2, Infinity, Infinity, 0, 4, 1, 0, 0, 0, true, '', '', '', new Uint32Array(0), new Uint32Array(0), mode2Json];
      const out = JSON.parse(mod.engine_move_chain!(...args, false, '', '', '', '', '', '', '', '', '', '', '', Infinity, false, 0, false, '', '', '')) as { trace: { move_type: number; log_hr: number; accepted: boolean }[]; final_branch_lengths: [number, number, number][]; final_node_times: [number, number][] | null; final_clock_rates: [number, number, number][] | null; final_tree_prior_params: number[] };
      expect(out.trace.length).toBe(N);
      const mtName = (t: number) => (t === 0 ? 'treeScale' : t === 1 ? 'branchSlide' : 'termOperator');
      let maxHR = 0, mtMismatch = 0, accMismatch = 0, nAcc = 0;
      const codeCounts: Record<number, number> = {};
      for (let i = 0; i < N; i++) {
        codeCounts[out.trace[i].move_type] = (codeCounts[out.trace[i].move_type] ?? 0) + 1;
        if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
        if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
        if (Number.isFinite(out.trace[i].log_hr) && Number.isFinite(rec[i].logHR)) maxHR = Math.max(maxHR, Math.abs(out.trace[i].log_hr - rec[i].logHR));
        else if (Number.isFinite(out.trace[i].log_hr) !== Number.isFinite(rec[i].logHR)) accMismatch++;
        if (out.trace[i].accepted) nAcc++;
      }
      const tsNodeTimes = nodeTimesFromState(result.finalExtra)!;
      const tsClockRates = clockRatesFromState(result.finalExtra)!;
      // The FIXED term owns no slots — R0/γ/origin are constant args, echoed by the engine's readout.
      const tsR0 = V.fixed ? R0_0 : (result.finalExtra.get('phydyn.R0') as { value: number[] }).value[0];
      const tsGamma = V.fixed ? GAMMA0 : (result.finalExtra.get('phydyn.gamma') as { value: number[] }).value[0];
      const tsOrigin = V.fixed ? origin : (result.finalExtra.get('phydyn.origin') as { value: number[] }).value[0];
      let ntMismatch = 0; for (const [n, t] of out.final_node_times!) if (tsNodeTimes.get(n) !== t) ntMismatch++;
      let crMismatch = 0; for (const [lo, hi, r] of out.final_clock_rates!) if (tsClockRates.get(makeBranchKey(lo, hi)) !== r) crMismatch++;
      let paramMismatch = 0;
      if (out.final_tree_prior_params[0] !== tsR0) paramMismatch++;
      if (out.final_tree_prior_params[1] !== tsGamma) paramMismatch++;
      if (out.final_tree_prior_params[2] !== tsOrigin) paramMismatch++;
      let tsN = NPOP, nMoved = false; const code45 = (codeCounts[45] ?? 0) > 0;
      if (V.sampleN) {
        tsN = (result.finalExtra.get('phydyn.N') as { value: number[] }).value[0];
        if (out.final_tree_prior_params[3] !== tsN) paramMismatch++;
        nMoved = tsN !== NPOP;
      }
      let blMismatch = 0; for (const [lo, hi, len] of out.final_branch_lengths) if (result.finalHistory.branchLength.get(makeBranchKey(lo, hi)) !== len) blMismatch++;
      const r0Moved = tsR0 !== R0_0, originMoved = tsOrigin !== origin; const code42 = (codeCounts[42] ?? 0) > 0, code44 = (codeCounts[44] ?? 0) > 0;
      // eslint-disable-next-line no-console
      console.log(`[Mode2 PhyDyn ${cse.name} ${V.label}] N=${N} accepted=${nAcc} codes=${JSON.stringify(codeCounts)} mtMismatch=${mtMismatch} accMismatch=${accMismatch} maxHRΔ=${maxHR.toExponential(2)} ntMismatch=${ntMismatch} crMismatch=${crMismatch} paramMismatch=${paramMismatch} blMismatch=${blMismatch} r0Moved=${r0Moved} originMoved=${originMoved} code42=${code42} code44=${code44}${V.sampleN ? ` code45=${code45} nMoved=${nMoved} tsN=${tsN.toFixed(2)}` : ''} tsR0=${tsR0.toFixed(4)} tsGamma=${tsGamma.toFixed(4)} tsOrigin=${tsOrigin.toFixed(4)}`);
      expect(mtMismatch).toBe(0); expect(accMismatch).toBe(0); expect(maxHR).toBe(0);
      expect(ntMismatch).toBe(0); expect(crMismatch).toBe(0); expect(paramMismatch).toBe(0); expect(blMismatch).toBe(0);
      expect(nAcc).toBeGreaterThan(0);
      if (!V.fixed) { expect(code42).toBe(true); expect(code44).toBe(true); expect(r0Moved).toBe(true); expect(originMoved).toBe(true); }
      if (V.sampleN) { expect(code45).toBe(true); expect(nMoved).toBe(true); }
    });
  }
  }
});

// ============================================================================
// §29 (Mode-2 × EpiInf) — the exact stochastic-epidemic tree density (Vaughan et al. 2019), v1 linear-BD
// limit = the serially-sampled BD density, assembled from a NUMERICAL RK4 integration of the
// master-equation ODEs (E, logQ) rather than the FBD closed form.  Reparam scalar R_e/δ/s; ρ=0 (serial
// epidemic — the most-recent tip is a ψ-sample); origin = root age.  Mixed serial tips (some at age 0 ⇒
// exercises the AGE-0-serial-tip landmine).  Slides ReSlide(46, mult)/deltaSlide(47, mult)/sSlide(48,
// logit).  N=120.  Two variants: sampled + the fixed-term (unsampled) branch.  Same dated chain vs runMCMC
// over 4/6/8-taxon × DNA/protein.  ASSERTS maxHRΔ EXACTLY 0.
// ============================================================================
describe('§29 (Mode-2 × EpiInf) — dated stochastic-epidemic×strict chain (RK4 master-eq, serial ρ=0) over 4/6/8-taxon × DNA/protein == runMCMC', () => {
  const mod = getWasmModuleSync() as unknown as { engine_move_chain?: (...a: unknown[]) => string } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const SEED = 828384, N = 120, M = 0.15, SIGMA = 0.6, D = 0.6, GAP = 0.5;
  const RE0 = 1.5, DELTA0 = 1.0, S0 = 0.35;
  const RE_LM = Math.log(2), RE_LSD = 0.5, DELTA_RATE = 1.0, ROOT_RATE = 1.0, SLIDE_SIGMA = 0.3;
  function datedSlots(h: History): { root: number; times: Map<number, number>; rates: Map<import('../tree').BranchKey, number> } {
    const root = canonicalRoot(h.tree);
    const shared = Math.exp(M);
    const leaves = [...GetTreeNodes(h.tree)].filter(n => degree(n, h.tree) <= 1).sort((a, b) => a - b);
    const leafAge = new Map<number, number>();
    let k = 0;
    leaves.forEach((n, i) => { if (i % 2 === 1) { leafAge.set(n, 0.05 + k * 0.03); k++; } else leafAge.set(n, 0); }); // mixed serial (age-0 + >0)
    const times = new Map<number, number>();
    const assign = (n: number): number => {
      const c = times.get(n);
      if (c !== undefined) return c;
      if (degree(n, h.tree) <= 1) { const t = leafAge.get(n)!; times.set(n, t); return t; }
      let mx = 0; for (const ch of Children(n, h.tree, root)) mx = Math.max(mx, assign(ch));
      const t = mx + GAP; times.set(n, t); return t;
    };
    assign(root);
    for (const n of GetTreeNodes(h.tree)) if (!times.has(n)) times.set(n, 0);
    const rates = new Map([...h.tree].map(bk => [bk, shared] as const));
    return { root, times, rates };
  }
  const VARIANTS = [
    { label: 'sampled', fixed: false, rho: 0, subSteps: -1 },
    // The UNSAMPLED dispatch branch (epiinfTermFixed-equivalent: density + rootAge-Exp, no Re/δ priors),
    // exercised via node/clock moves whose logHR recomputes the fixed-branch density (no EpiInf slides).
    { label: 'fixed-term (unsampled)', fixed: true, rho: 0, subSteps: -1 },
    // ρ∈(0,1) with EXTANT tips (age 0 ⇒ extant when ρ>0) + serial tips: exercises the EpiInf-specific
    // n_extant·ln(ρ) prefactor + E(0)=1−ρ trajectory + survival conditioning, AND a non-default subSteps=50
    // (bit-checked vs TS) — closing the ρ∈(0,1) + non-default-subSteps EpiInf review test-gaps.
    { label: 'ρ=0.4 extant + subSteps=50', fixed: false, rho: 0.4, subSteps: 50 },
  ];
  for (const V of VARIANTS) {
  for (const cse of CASES) {
    test(`${cse.name} [${V.label}]: dated EpiInf chain matches runMCMC (final R_e/δ/s + ages/rates + branch lengths bit-identical)`, async () => {
      const h0 = cse.hist();
      const rm = cse.rm();
      const { root, times, rates } = datedSlots(h0);
      const slots = new Map<string, StateSlot>([
        ['tree.nodeTimes', nodeTimesStateSlot(times)],
        ['tree.clockRates', clockRatesStateSlot(rates)],
        ['tree.root', rootStateSlot(root)],
      ]);
      if (!V.fixed) {
        slots.set('epiinf.Re', { kind: 'RealArray', value: [RE0] });
        slots.set('epiinf.delta', { kind: 'RealArray', value: [DELTA0] });
        slots.set('epiinf.s', { kind: 'RealArray', value: [S0] });
      }
      const moves: LogTargetTerm = {
        name: 'm2moves', stateSchema: [], requiredConstraints: {}, logProb: () => 0,
        operators: [nodeHeightSlideOp(), timesScalingOp({ logScaleBound: D }), rootHeightSlideOp({ logScaleBound: D }), upDownOp({ logScaleBound: D, strict: true })],
        sampleInitial: () => new Map<string, StateSlot>(),
      };
      const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
      const result = await runMCMC(h0, {
        seed: SEED, numIterations: N, params: { sub: rm, indel: INDEL },
        betaPower: 1, bandWidth: Infinity, thinning: 1, burnIn: 0, skipSampledHistoriesStorage: true,
        moveWeights: { treeScale: 0, branchSlide: 0, alignSubtree: 0, alignBranch: 0, alignNode: 0, pruneGraft: 0, pruneGraftAlign: 0, nni: 0, nniAlign: 0, reattachMtm: 0, sliceBranch: 0, slideNode: 0 } as Record<string, number>,
        resumeExtra: slots,
        priorTerms: [
          V.fixed
            ? epiinfTermFixed(RE0, DELTA0, S0, { samplingFraction: V.rho, conditionOnSampling: true, rootAgePriorRate: ROOT_RATE, subSteps: V.subSteps === -1 ? undefined : V.subSteps })
            : epiinfTerm({ samplingFraction: V.rho, conditionOnSampling: true, rePriorLogMean: RE_LM, rePriorLogSd: RE_LSD, deltaPriorRate: DELTA_RATE, rootAgePriorRate: ROOT_RATE, initialRe: RE0, initialDelta: DELTA0, initialS: S0, initialSigma: SLIDE_SIGMA, reWeight: 1, deltaWeight: 1, sWeight: 1, subSteps: V.subSteps === -1 ? undefined : V.subSteps }),
          strictClockTerm({ logMean: M, logSd: SIGMA }), moves,
        ],
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        onProposal: (_a: any, _b: any, _iter: number, moveType: string, accepted: boolean, _c: any, _d: any, logHR?: number) => { rec.push({ moveType, logHR: logHR ?? -Infinity, accepted }); },
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
      } as any);
      expect(rec.length).toBe(N);
      const { q, pi } = qFlatAndPi(rm);
      const ntArr = [...times.entries()].map(([n, t]) => [n, t]);
      const crArr = [...rates.entries()].map(([bk, r]) => { const [lo, hi] = parseBranch(bk); return [lo, hi, r]; });
      const mode2Json = JSON.stringify({
        root, node_times: ntArr, clock_rates: crArr, ne: 1.0, sample_ne: false, ne_hyper_rate: 1.0,
        clock_log_mean: M, clock_log_sd: SIGMA, w_node_height: 1, w_times_scaling: 1, w_root_height: 1, w_up_down: 1, w_ne_gibbs: 0,
        time_log_scale_bound: D, ud_log_scale_bound: D, ucln: false,
        tree_prior_kind: 'epiinf',
        epiinf_re: RE0, epiinf_delta: DELTA0, epiinf_s: S0, sample_epiinf: !V.fixed,
        epiinf_rho: V.rho, epiinf_condition_on_sampling: true, epiinf_substeps: V.subSteps,
        epiinf_re_log_mean: RE_LM, epiinf_re_log_sd: RE_LSD, epiinf_delta_prior_rate: DELTA_RATE,
        epiinf_root_age_prior_rate: ROOT_RATE, epiinf_slide_sigma: SLIDE_SIGMA,
        w_epiinf_re_slide: V.fixed ? 0 : 1, w_epiinf_delta_slide: V.fixed ? 0 : 1, w_epiinf_s_slide: V.fixed ? 0 : 1,
      });
      const args = [serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N, 0, 0, 0.1, 0, 0, 0, 0, 0, 0, 0, 0, 0.5, 0, 2, Infinity, Infinity, 0, 4, 1, 0, 0, 0, true, '', '', '', new Uint32Array(0), new Uint32Array(0), mode2Json];
      const out = JSON.parse(mod.engine_move_chain!(...args, false, '', '', '', '', '', '', '', '', '', '', '', Infinity, false, 0, false, '', '', '')) as { trace: { move_type: number; log_hr: number; accepted: boolean }[]; final_branch_lengths: [number, number, number][]; final_node_times: [number, number][] | null; final_clock_rates: [number, number, number][] | null; final_tree_prior_params: number[] };
      expect(out.trace.length).toBe(N);
      const mtName = (t: number) => (t === 0 ? 'treeScale' : t === 1 ? 'branchSlide' : 'termOperator');
      let maxHR = 0, mtMismatch = 0, accMismatch = 0, nAcc = 0;
      const codeCounts: Record<number, number> = {};
      for (let i = 0; i < N; i++) {
        codeCounts[out.trace[i].move_type] = (codeCounts[out.trace[i].move_type] ?? 0) + 1;
        if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
        if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
        if (Number.isFinite(out.trace[i].log_hr) && Number.isFinite(rec[i].logHR)) maxHR = Math.max(maxHR, Math.abs(out.trace[i].log_hr - rec[i].logHR));
        else if (Number.isFinite(out.trace[i].log_hr) !== Number.isFinite(rec[i].logHR)) accMismatch++;
        if (out.trace[i].accepted) nAcc++;
      }
      const tsNodeTimes = nodeTimesFromState(result.finalExtra)!;
      const tsClockRates = clockRatesFromState(result.finalExtra)!;
      const tsRe = V.fixed ? RE0 : (result.finalExtra.get('epiinf.Re') as { value: number[] }).value[0];
      const tsDelta = V.fixed ? DELTA0 : (result.finalExtra.get('epiinf.delta') as { value: number[] }).value[0];
      const tsS = V.fixed ? S0 : (result.finalExtra.get('epiinf.s') as { value: number[] }).value[0];
      let ntMismatch = 0; for (const [n, t] of out.final_node_times!) if (tsNodeTimes.get(n) !== t) ntMismatch++;
      let crMismatch = 0; for (const [lo, hi, r] of out.final_clock_rates!) if (tsClockRates.get(makeBranchKey(lo, hi)) !== r) crMismatch++;
      let paramMismatch = 0;
      if (out.final_tree_prior_params[0] !== tsRe) paramMismatch++;
      if (out.final_tree_prior_params[1] !== tsDelta) paramMismatch++;
      if (out.final_tree_prior_params[2] !== tsS) paramMismatch++;
      let blMismatch = 0; for (const [lo, hi, len] of out.final_branch_lengths) if (result.finalHistory.branchLength.get(makeBranchKey(lo, hi)) !== len) blMismatch++;
      const reMoved = tsRe !== RE0; const code46 = (codeCounts[46] ?? 0) > 0;
      // eslint-disable-next-line no-console
      console.log(`[Mode2 EpiInf ${cse.name} ${V.label}] N=${N} accepted=${nAcc} codes=${JSON.stringify(codeCounts)} mtMismatch=${mtMismatch} accMismatch=${accMismatch} maxHRΔ=${maxHR.toExponential(2)} ntMismatch=${ntMismatch} crMismatch=${crMismatch} paramMismatch=${paramMismatch} blMismatch=${blMismatch} reMoved=${reMoved} code46=${code46} tsRe=${tsRe.toFixed(4)} tsDelta=${tsDelta.toFixed(4)} tsS=${tsS.toFixed(4)}`);
      expect(mtMismatch).toBe(0); expect(accMismatch).toBe(0); expect(maxHR).toBe(0);
      expect(ntMismatch).toBe(0); expect(crMismatch).toBe(0); expect(paramMismatch).toBe(0); expect(blMismatch).toBe(0);
      expect(nAcc).toBeGreaterThan(0);
      if (!V.fixed) { expect(code46).toBe(true); expect(reMoved).toBe(true); }
    });
  }
  }
});

// ============================================================================
// §29 (Mode-2 × BDMM) — the multi-type / structured birth-death-migration prior: per-type R_e + shared
// δ/s + FORWARD migration, via a coupled E-system + per-lineage g-propagator RK4 (Catmull-Rom E-interp,
// per-step log-rescale on g). K=2 with ASYMMETRIC migration (m01≠m10 — the transpose discriminator);
// per-leaf demes split across the 2 types (phylogeography.deme annotations, resolved via leafDemes and
// wired as bdmm_leaf_types). Slides ReSlide(49)/deltaSlide(50)/sSlide(51)/migSlide(52, PositiveVectorSlide
// — the ONLY adapting slide, iter-99)/originFreqSlide(53, Dirichlet-RW). N=120 (>99 ⇒ the mig-slide
// σ-adaptation fires and is validated). Two variants: base (shared rates) + skyline-mig+origin-freq.
// Same dated chain vs runMCMC over 4/6/8-taxon × DNA/protein. ASSERTS maxHRΔ EXACTLY 0.
// ============================================================================
describe('§29 (Mode-2 × BDMM) — dated multi-type birth-death-migration×strict chain (coupled E+g RK4, K=2 asymmetric) over 4/6/8-taxon × DNA/protein == runMCMC', () => {
  const mod = getWasmModuleSync() as unknown as { engine_move_chain?: (...a: unknown[]) => string } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const SEED = 929496, N = 120, M = 0.15, SIGMA = 0.6, D = 0.6, GAP = 0.5;
  const DELTA0 = 1.0, S0 = 0.35;
  const RE_LM = 0, RE_LSD = 1, DELTA_RATE = 1, MIG_RATE = 1, ROOT_RATE = 1, SLIDE_SIGMA = 0.3, MIG_SIGMA = 0.4;
  function datedSlots(h: History): { root: number; times: Map<number, number>; rates: Map<import('../tree').BranchKey, number>; leaves: number[] } {
    const root = canonicalRoot(h.tree);
    const shared = Math.exp(M);
    const leaves = [...GetTreeNodes(h.tree)].filter(n => degree(n, h.tree) <= 1).sort((a, b) => a - b);
    const leafAge = new Map<number, number>();
    let k = 0;
    leaves.forEach((n, i) => { if (i % 2 === 1) { leafAge.set(n, 0.05 + k * 0.03); k++; } else leafAge.set(n, 0); }); // mixed serial (ρ=0)
    const times = new Map<number, number>();
    const assign = (n: number): number => {
      const c = times.get(n);
      if (c !== undefined) return c;
      if (degree(n, h.tree) <= 1) { const t = leafAge.get(n)!; times.set(n, t); return t; }
      let mx = 0; for (const ch of Children(n, h.tree, root)) mx = Math.max(mx, assign(ch));
      const t = mx + GAP; times.set(n, t); return t;
    };
    assign(root);
    for (const n of GetTreeNodes(h.tree)) if (!times.has(n)) times.set(n, 0);
    const rates = new Map([...h.tree].map(bk => [bk, shared] as const));
    return { root, times, rates, leaves };
  }
  const VARIANTS = [
    { label: 'base K=2 (shared rates)', K: 2, demes: ['A', 'B'], re: [1.2, 0.8], mig: [0.3, 0.1], skyMig: false, skyDelta: false, skyS: false, originFreq: false, alpha: 1 },
    // skyline-δ/s/mig (L=2) exercises delta_of/s_of per-interval indexing + arms 50/51 else-pick, and a
    // NON-uniform origin-freq α=2 (so logDirichlet is non-constant ⇒ the π prior term is exercised).
    { label: 'skyline-all + origin-freq K=2 (L=2, α=2)', K: 2, demes: ['A', 'B'], re: [1.2, 0.8], mig: [0.3, 0.1], skyMig: true, skyDelta: true, skyS: true, originFreq: true, alpha: 2 },
    // K=3 asymmetric migration: the multi-term Σ_{j≠i} migration accumulation + the K(K−1)=6 row-major
    // skip-diag packing (K=2 only has 1 term per row ⇒ can't probe the sum).
    { label: 'K=3 asymmetric migration', K: 3, demes: ['A', 'B', 'C'], re: [1.2, 0.9, 0.7], mig: [0.3, 0.1, 0.15, 0.05, 0.2, 0.08], skyMig: false, skyDelta: false, skyS: false, originFreq: false, alpha: 1 },
  ];
  for (const V of VARIANTS) {
  for (const cse of CASES) {
    test(`${cse.name} [${V.label}]: dated BDMM chain matches runMCMC (final Re[]/δ/s/mig${V.originFreq ? '/π' : ''} + ages/rates + branch lengths bit-identical)`, async () => {
      const K = V.K, DEMES = V.demes;
      const h0base = cse.hist();
      const rm = cse.rm();
      const { root, times, rates, leaves } = datedSlots(h0base);
      // Attach per-leaf demes (split across the K demes; every deme non-empty for ≥K leaves).
      const demeMap = new Map<number, unknown>(leaves.map((n, i) => [n, DEMES[i % K]]));
      const h0: History = { ...h0base, leafAnnotations: new Map([['phylogeography.deme', demeMap]]) };
      const leafTypes = leafDemes(h0, 'phylogeography.deme', DEMES); // Map<Node,number>
      const L = (V.skyMig || V.skyDelta || V.skyS) ? 2 : 1;
      const rootAge = Math.max(...[...times.values()]);
      const changeTimes = L > 1 ? Array.from({ length: L - 1 }, (_, j) => ((j + 1) * rootAge) / L) : [];
      const RE = Array.from({ length: L }, (_, ell) => V.re.map(r => r * (ell === 0 ? 1 : 1.1))).flat(); // L·K interval-major
      const DELTA = V.skyDelta ? [DELTA0, DELTA0 * 1.3] : [DELTA0]; // len L (skyline) or 1
      const S = V.skyS ? [S0, 0.42] : [S0]; // len L or 1; each ∈ (0,1)
      const MIG = V.skyMig ? [...V.mig, ...V.mig] : [...V.mig]; // L·K(K−1) interval-major or K(K−1)
      const PI0 = Array.from({ length: K }, () => 1 / K); // uniform origin-freq init
      const slots = new Map<string, StateSlot>([
        ['tree.nodeTimes', nodeTimesStateSlot(times)],
        ['tree.clockRates', clockRatesStateSlot(rates)],
        ['tree.root', rootStateSlot(root)],
        ['bdmm.Re', { kind: 'RealArray', value: [...RE] }],
        ['bdmm.delta', { kind: 'RealArray', value: [...DELTA] }],
        ['bdmm.s', { kind: 'RealArray', value: [...S] }],
        ['bdmm.migration', { kind: 'RealArray', value: [...MIG] }],
      ]);
      if (V.originFreq) slots.set('bdmm.originFreq', { kind: 'RealArray', value: [...PI0] });
      const moves: LogTargetTerm = {
        name: 'm2moves', stateSchema: [], requiredConstraints: {}, logProb: () => 0,
        operators: [nodeHeightSlideOp(), timesScalingOp({ logScaleBound: D }), rootHeightSlideOp({ logScaleBound: D }), upDownOp({ logScaleBound: D, strict: true })],
        sampleInitial: () => new Map<string, StateSlot>(),
      };
      const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
      const result = await runMCMC(h0, {
        seed: SEED, numIterations: N, params: { sub: rm, indel: INDEL },
        betaPower: 1, bandWidth: Infinity, thinning: 1, burnIn: 0, skipSampledHistoriesStorage: true,
        moveWeights: { treeScale: 0, branchSlide: 0, alignSubtree: 0, alignBranch: 0, alignNode: 0, pruneGraft: 0, pruneGraftAlign: 0, nni: 0, nniAlign: 0, reattachMtm: 0, sliceBranch: 0, slideNode: 0 } as Record<string, number>,
        resumeExtra: slots,
        priorTerms: [
          bdmmTerm({ types: DEMES, intervals: L, changeTimes: L > 1 ? changeTimes : undefined, samplingFraction: Array.from({ length: K }, () => 0), conditionOnSampling: true, rePriorLogMean: RE_LM, rePriorLogSd: RE_LSD, deltaPriorRate: DELTA_RATE, migPriorRate: MIG_RATE, rootAgePriorRate: ROOT_RATE, initialRe: 1, initialDelta: DELTA0, initialS: S0, initialSigma: SLIDE_SIGMA, migSigma: MIG_SIGMA, reWeight: 1, deltaWeight: 1, sWeight: 1, migWeight: 1, skylineDelta: V.skyDelta, skylineS: V.skyS, skylineMig: V.skyMig, sampleOriginFreq: V.originFreq, originFreqPriorAlpha: V.alpha, originFreqConc: 200, originFreqWeight: 1 } as import('../timetree/bdmm').BdmmOpts),
          strictClockTerm({ logMean: M, logSd: SIGMA }), moves,
        ],
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        onProposal: (_a: any, _b: any, _iter: number, moveType: string, accepted: boolean, _c: any, _d: any, logHR?: number) => { rec.push({ moveType, logHR: logHR ?? -Infinity, accepted }); },
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
      } as any);
      expect(rec.length).toBe(N);
      const { q, pi } = qFlatAndPi(rm);
      const ntArr = [...times.entries()].map(([n, t]) => [n, t]);
      const crArr = [...rates.entries()].map(([bk, r]) => { const [lo, hi] = parseBranch(bk); return [lo, hi, r]; });
      const leafTypeArr = [...leafTypes.entries()].map(([n, ty]) => [n, ty]);
      const mode2Json = JSON.stringify({
        root, node_times: ntArr, clock_rates: crArr, ne: 1.0, sample_ne: false, ne_hyper_rate: 1.0,
        clock_log_mean: M, clock_log_sd: SIGMA, w_node_height: 1, w_times_scaling: 1, w_root_height: 1, w_up_down: 1, w_ne_gibbs: 0,
        time_log_scale_bound: D, ud_log_scale_bound: D, ucln: false,
        tree_prior_kind: 'bdmm',
        sample_bdmm: true, bdmm_k: K, bdmm_intervals: L, bdmm_change_times: changeTimes,
        bdmm_re: [...RE], bdmm_delta: [...DELTA], bdmm_s: [...S], bdmm_migration: [...MIG],
        bdmm_origin_freq: V.originFreq ? [...PI0] : [], bdmm_rho: Array.from({ length: K }, () => 0), bdmm_condition_on_sampling: true,
        bdmm_re_log_mean: RE_LM, bdmm_re_log_sd: RE_LSD, bdmm_delta_prior_rate: DELTA_RATE, bdmm_mig_prior_rate: MIG_RATE,
        bdmm_root_age_prior_rate: ROOT_RATE, bdmm_origin_freq_alpha: V.alpha,
        bdmm_skyline_delta: V.skyDelta, bdmm_skyline_s: V.skyS, bdmm_skyline_mig: V.skyMig,
        bdmm_slide_sigma: SLIDE_SIGMA, bdmm_mig_sigma: MIG_SIGMA, bdmm_origin_freq_conc: 200,
        sample_bdmm_origin_freq: V.originFreq, bdmm_leaf_types: leafTypeArr,
        w_bdmm_re_slide: 1, w_bdmm_delta_slide: 1, w_bdmm_s_slide: 1, w_bdmm_mig_slide: 1, w_bdmm_origin_freq_slide: 1,
      });
      const args = [serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N, 0, 0, 0.1, 0, 0, 0, 0, 0, 0, 0, 0, 0.5, 0, 2, Infinity, Infinity, 0, 4, 1, 0, 0, 0, true, '', '', '', new Uint32Array(0), new Uint32Array(0), mode2Json];
      const out = JSON.parse(mod.engine_move_chain!(...args, false, '', '', '', '', '', '', '', '', '', '', '', Infinity, false, 0, false, '', '', '')) as { trace: { move_type: number; log_hr: number; accepted: boolean }[]; final_branch_lengths: [number, number, number][]; final_node_times: [number, number][] | null; final_clock_rates: [number, number, number][] | null; final_tree_prior_params: number[] };
      expect(out.trace.length).toBe(N);
      const mtName = (t: number) => (t === 0 ? 'treeScale' : t === 1 ? 'branchSlide' : 'termOperator');
      let maxHR = 0, mtMismatch = 0, accMismatch = 0, nAcc = 0;
      const codeCounts: Record<number, number> = {};
      for (let i = 0; i < N; i++) {
        codeCounts[out.trace[i].move_type] = (codeCounts[out.trace[i].move_type] ?? 0) + 1;
        if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
        if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
        if (Number.isFinite(out.trace[i].log_hr) && Number.isFinite(rec[i].logHR)) maxHR = Math.max(maxHR, Math.abs(out.trace[i].log_hr - rec[i].logHR));
        else if (Number.isFinite(out.trace[i].log_hr) !== Number.isFinite(rec[i].logHR)) accMismatch++;
        if (out.trace[i].accepted) nAcc++;
      }
      const tsNodeTimes = nodeTimesFromState(result.finalExtra)!;
      const tsClockRates = clockRatesFromState(result.finalExtra)!;
      const tsRe = (result.finalExtra.get('bdmm.Re') as { value: number[] }).value;
      const tsDelta = (result.finalExtra.get('bdmm.delta') as { value: number[] }).value; // len 1 or L
      const tsS = (result.finalExtra.get('bdmm.s') as { value: number[] }).value; // len 1 or L
      const tsMig = (result.finalExtra.get('bdmm.migration') as { value: number[] }).value;
      const tsPi = V.originFreq ? (result.finalExtra.get('bdmm.originFreq') as { value: number[] }).value : [];
      let ntMismatch = 0; for (const [n, t] of out.final_node_times!) if (tsNodeTimes.get(n) !== t) ntMismatch++;
      let crMismatch = 0; for (const [lo, hi, r] of out.final_clock_rates!) if (tsClockRates.get(makeBranchKey(lo, hi)) !== r) crMismatch++;
      // final_tree_prior_params = [Re…, δ…, s…, mig…, (π…)]
      const expected = [...tsRe, ...tsDelta, ...tsS, ...tsMig, ...tsPi];
      let paramMismatch = 0;
      for (let k = 0; k < expected.length; k++) if (out.final_tree_prior_params[k] !== expected[k]) paramMismatch++;
      if (out.final_tree_prior_params.length !== expected.length) paramMismatch++;
      let blMismatch = 0; for (const [lo, hi, len] of out.final_branch_lengths) if (result.finalHistory.branchLength.get(makeBranchKey(lo, hi)) !== len) blMismatch++;
      const reMoved = tsRe.some((v, k) => v !== RE[k]); const migMoved = tsMig.some((v, k) => v !== MIG[k]);
      const code49 = (codeCounts[49] ?? 0) > 0, code52 = (codeCounts[52] ?? 0) > 0, code53 = (codeCounts[53] ?? 0) > 0;
      // eslint-disable-next-line no-console
      console.log(`[Mode2 BDMM ${cse.name} ${V.label}] N=${N} accepted=${nAcc} codes=${JSON.stringify(codeCounts)} mtMismatch=${mtMismatch} accMismatch=${accMismatch} maxHRΔ=${maxHR.toExponential(2)} ntMismatch=${ntMismatch} crMismatch=${crMismatch} paramMismatch=${paramMismatch} blMismatch=${blMismatch} reMoved=${reMoved} migMoved=${migMoved} code49=${code49} code52=${code52}${V.originFreq ? ` code53=${code53}` : ''} tsRe=${JSON.stringify(tsRe.map(v => +v.toFixed(3)))} tsDelta=${JSON.stringify(tsDelta.map(v => +v.toFixed(3)))} tsS=${JSON.stringify(tsS.map(v => +v.toFixed(3)))} tsMig=${JSON.stringify(tsMig.map(v => +v.toFixed(3)))}`);
      expect(mtMismatch).toBe(0); expect(accMismatch).toBe(0); expect(maxHR).toBe(0);
      expect(ntMismatch).toBe(0); expect(crMismatch).toBe(0); expect(paramMismatch).toBe(0); expect(blMismatch).toBe(0);
      expect(nAcc).toBeGreaterThan(0); expect(code49).toBe(true); expect(code52).toBe(true);
      expect(reMoved).toBe(true); expect(migMoved).toBe(true);
      if (V.originFreq) expect(code53).toBe(true);
    });
  }
  }
});

// ============================================================================
// §29 (Mode-2 × MASCO) — Inc 19.  The MASCOT structured coalescent: lineages carry a discrete DEME;
// per-deme Ne (constant OR skyline) + BACKWARD migration; the first-order approximation propagates a
// per-lineage deme-PROBABILITY vector p through exp(Gᵀ·dt) — the SHARED Padé-13 expm (ts/timetree/expm.ts
// ⇄ rust/src/matexp_pade.rs, hex-validated bit-identical in expm-pade-parity.test.ts).  Non-reversible Gᵀ
// ⇒ this bypasses the reversible-eigensolve path entirely.  The density's ONE transcendental is ln(λ) at
// each coalescence; the extant lineages are held in an ORDER-PRESERVING list feeding the pairwise
// no-coalescence penalty (the #1 f64-accumulation canary).  Slides NeSlide(57)/migSlide(58) are
// PositiveVectorSlides that BOTH adapt their σ at iter 99 (clamp max 10) — N=120 (>99) validates it.
// Cover K=1 (Kingman/serial anchor), K=2 asymmetric migration (transpose discriminator), K=3 (the K(K−1)
// row-major skip-diag packing + LU solve non-trivial), skyline L=2 (equidistant recomputed grid), and
// serial + contemporaneous tips.  Composed with a STRICT clock, dated chain vs runMCMC over 4/6/8-taxon ×
// DNA/protein.  ASSERTS maxHRΔ EXACTLY 0.
// ============================================================================
describe('§29 (Mode-2 × MASCO) — dated structured-coalescent×strict chain (shared Padé expm) over 4/6/8-taxon × DNA/protein == runMCMC', () => {
  const mod = getWasmModuleSync() as unknown as { engine_move_chain?: (...a: unknown[]) => string } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const SEED = 751913, N = 120, M = 0.15, SIGMA = 0.6, D = 0.6;
  // Non-default prior rates (≠1) so the ne/mig Exp-prior rate multipliers are genuinely exercised (at
  // rate=1 the −rate·x term is just −x; a wrong rate wiring would be invisible).
  const NE_RATE = 1.3, MIG_RATE = 0.8, NE_SIGMA = 0.4, MIG_SIGMA = 0.4, NSUB = 16;
  function datedSlots(h: History, serial: boolean): { root: number; times: Map<number, number>; rates: Map<import('../tree').BranchKey, number>; leaves: number[] } {
    const root = canonicalRoot(h.tree);
    const shared = Math.exp(M);
    const leaves = [...GetTreeNodes(h.tree)].filter(n => degree(n, h.tree) <= 1).sort((a, b) => a - b);
    const leafAge = new Map<number, number>();
    let k = 0;
    leaves.forEach((n, i) => { if (serial && i % 2 === 1) { leafAge.set(n, 0.05 + k * 0.03); k++; } else leafAge.set(n, 0); });
    const times = new Map<number, number>();
    const GAP = 0.5;
    const assign = (n: number): number => {
      const c = times.get(n);
      if (c !== undefined) return c;
      if (degree(n, h.tree) <= 1) { const t = leafAge.get(n)!; times.set(n, t); return t; }
      let mx = 0; for (const ch of Children(n, h.tree, root)) mx = Math.max(mx, assign(ch));
      const t = mx + GAP; times.set(n, t); return t;
    };
    assign(root);
    for (const n of GetTreeNodes(h.tree)) if (!times.has(n)) times.set(n, 0);
    const rates = new Map([...h.tree].map(bk => [bk, shared] as const));
    return { root, times, rates, leaves };
  }
  const VARIANTS = [
    { label: 'K=1 serial (Kingman anchor)', K: 1, demes: ['A'], ne: [1.2], mig: [], L: 1, serial: true },
    { label: 'K=2 asymmetric migration, serial', K: 2, demes: ['A', 'B'], ne: [1.5, 1.0], mig: [0.3, 0.1], L: 1, serial: true },
    { label: 'K=2 asymmetric migration, contemporaneous', K: 2, demes: ['A', 'B'], ne: [1.5, 1.0], mig: [0.3, 0.1], L: 1, serial: false },
    // K=3 asymmetric: the multi-term Σ_{j≠i} migration accumulation + K(K−1)=6 row-major skip-diag packing
    // (the K×K LU solve in the expm becomes non-trivial); plus the pairwise penalty over 3-deme p vectors.
    { label: 'K=3 asymmetric migration, serial', K: 3, demes: ['A', 'B', 'C'], ne: [1.5, 1.0, 0.8], mig: [0.3, 0.1, 0.15, 0.05, 0.2, 0.08], L: 1, serial: true },
    // Skyline L=2 (equidistant change-times over the LIVE root age, recomputed every logProb): the Ne slot is
    // L·K interval-major; exercises invNeAt(age)'s interval lookup + the recomputed-grid path.
    { label: 'K=2 skyline L=2, serial', K: 2, demes: ['A', 'B'], ne: [1.5, 1.0, 1.8, 1.2], mig: [0.3, 0.1], L: 2, serial: true },
    // Skyline L=3 with EXPLICIT non-equidistant change-times (the alternate branch: L=CT.length+1, boundaries
    // fed straight to intervalOf/bdsky_interval_of rather than the equidistant recompute — a user-facing
    // config via --masco-ne-change-times with no other gate coverage).
    { label: 'K=2 skyline L=3 explicit non-equidistant CT, serial', K: 2, demes: ['A', 'B'], ne: [1.5, 1.0, 1.8, 1.2, 2.1, 0.9], mig: [0.3, 0.1], L: 3, serial: true, explicitCT: [0.3, 0.7] },
  ];
  for (const V of VARIANTS) {
  for (const cse of CASES) {
    test(`${cse.name} [${V.label}]: dated MASCO chain matches runMCMC (final Ne[]${V.K >= 2 ? '/mig' : ''} + ages/rates + branch lengths bit-identical)`, async () => {
      const K = V.K, DEMES = V.demes, L = V.L;
      const explicitCT = (V as { explicitCT?: number[] }).explicitCT; // non-equidistant skyline boundaries, or undefined
      const h0base = cse.hist();
      const rm = cse.rm();
      const { root, times, rates, leaves } = datedSlots(h0base, V.serial);
      const demeMap = new Map<number, unknown>(leaves.map((n, i) => [n, DEMES[i % K]]));
      const h0: History = { ...h0base, leafAnnotations: new Map([['phylogeography.deme', demeMap]]) };
      const leafDemeMap = leafDemes(h0, 'phylogeography.deme', DEMES); // Map<Node,number>
      const NE = [...V.ne]; // length K (L=1) or L·K interval-major (skyline)
      const MIG = [...V.mig]; // K(K−1) row-major off-diagonal
      const moves: LogTargetTerm = {
        name: 'm2moves', stateSchema: [], requiredConstraints: {}, logProb: () => 0,
        operators: [nodeHeightSlideOp(), timesScalingOp({ logScaleBound: D }), rootHeightSlideOp({ logScaleBound: D }), upDownOp({ logScaleBound: D, strict: true })],
        sampleInitial: () => new Map<string, StateSlot>(),
      };
      const slots = new Map<string, StateSlot>([
        ['tree.nodeTimes', nodeTimesStateSlot(times)],
        ['tree.clockRates', clockRatesStateSlot(rates)],
        ['tree.root', rootStateSlot(root)],
        ['mascot.Ne', { kind: 'RealArray', value: [...NE] }],
        ['mascot.migration', { kind: 'RealArray', value: [...MIG] }],
      ]);
      const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
      const result = await runMCMC(h0, {
        seed: SEED, numIterations: N, params: { sub: rm, indel: INDEL },
        betaPower: 1, bandWidth: Infinity, thinning: 1, burnIn: 0, skipSampledHistoriesStorage: true,
        moveWeights: { treeScale: 0, branchSlide: 0, alignSubtree: 0, alignBranch: 0, alignNode: 0, pruneGraft: 0, pruneGraftAlign: 0, nni: 0, nniAlign: 0, reattachMtm: 0, sliceBranch: 0, slideNode: 0 } as Record<string, number>,
        resumeExtra: slots,
        priorTerms: [
          mascotTerm({ demes: DEMES, initNe: [...NE], initMig: [...MIG], neHyperRate: NE_RATE, migPriorRate: MIG_RATE, neIntervals: L, neChangeTimes: explicitCT, nSub: NSUB, neSigma: NE_SIGMA, migSigma: MIG_SIGMA, neWeight: 1, migWeight: 1 }),
          strictClockTerm({ logMean: M, logSd: SIGMA }), moves,
        ],
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        onProposal: (_a: any, _b: any, _iter: number, moveType: string, accepted: boolean, _c: any, _d: any, logHR?: number) => { rec.push({ moveType, logHR: logHR ?? -Infinity, accepted }); },
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
      } as any);
      expect(rec.length).toBe(N);
      const { q, pi } = qFlatAndPi(rm);
      const ntArr = [...times.entries()].map(([n, t]) => [n, t]);
      const crArr = [...rates.entries()].map(([bk, r]) => { const [lo, hi] = parseBranch(bk); return [lo, hi, r]; });
      const leafDemeArr = [...leafDemeMap.entries()].map(([n, d]) => [n, d]);
      const mode2Json = JSON.stringify({
        root, node_times: ntArr, clock_rates: crArr, ne: 1.0, sample_ne: false, ne_hyper_rate: 1.0,
        clock_log_mean: M, clock_log_sd: SIGMA, w_node_height: 1, w_times_scaling: 1, w_root_height: 1, w_up_down: 1, w_ne_gibbs: 0,
        time_log_scale_bound: D, ud_log_scale_bound: D, ucln: false,
        tree_prior_kind: 'masco',
        mascot_k: K, mascot_ne: [...NE], mascot_migration: [...MIG], mascot_intervals: L, mascot_change_times: explicitCT ?? [],
        mascot_leaf_demes: leafDemeArr, mascot_ne_hyper_rate: NE_RATE, mascot_mig_prior_rate: MIG_RATE, mascot_nsub: NSUB,
        mascot_ne_sigma: NE_SIGMA, mascot_mig_sigma: MIG_SIGMA, w_mascot_ne_slide: 1, w_mascot_mig_slide: 1,
      });
      const args = [serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N, 0, 0, 0.1, 0, 0, 0, 0, 0, 0, 0, 0, 0.5, 0, 2, Infinity, Infinity, 0, 4, 1, 0, 0, 0, true, '', '', '', new Uint32Array(0), new Uint32Array(0), mode2Json];
      const out = JSON.parse(mod.engine_move_chain!(...args, false, '', '', '', '', '', '', '', '', '', '', '', Infinity, false, 0, false, '', '', '')) as { trace: { move_type: number; log_hr: number; accepted: boolean }[]; final_branch_lengths: [number, number, number][]; final_node_times: [number, number][] | null; final_clock_rates: [number, number, number][] | null; final_tree_prior_params: number[] };
      expect(out.trace.length).toBe(N);
      const mtName = (t: number) => (t === 0 ? 'treeScale' : t === 1 ? 'branchSlide' : 'termOperator');
      let maxHR = 0, mtMismatch = 0, accMismatch = 0, nAcc = 0;
      const codeCounts: Record<number, number> = {};
      for (let i = 0; i < N; i++) {
        codeCounts[out.trace[i].move_type] = (codeCounts[out.trace[i].move_type] ?? 0) + 1;
        if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
        if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
        if (Number.isFinite(out.trace[i].log_hr) && Number.isFinite(rec[i].logHR)) maxHR = Math.max(maxHR, Math.abs(out.trace[i].log_hr - rec[i].logHR));
        else if (Number.isFinite(out.trace[i].log_hr) !== Number.isFinite(rec[i].logHR)) accMismatch++;
        if (out.trace[i].accepted) nAcc++;
      }
      const tsNodeTimes = nodeTimesFromState(result.finalExtra)!;
      const tsClockRates = clockRatesFromState(result.finalExtra)!;
      const tsNe = (result.finalExtra.get('mascot.Ne') as { value: number[] }).value;
      const tsMig = (result.finalExtra.get('mascot.migration') as { value: number[] }).value;
      let ntMismatch = 0; for (const [n, t] of out.final_node_times!) if (tsNodeTimes.get(n) !== t) ntMismatch++;
      let crMismatch = 0; for (const [lo, hi, r] of out.final_clock_rates!) if (tsClockRates.get(makeBranchKey(lo, hi)) !== r) crMismatch++;
      // final_tree_prior_params = [Ne…, mig…]
      const expected = [...tsNe, ...tsMig];
      let paramMismatch = 0;
      for (let k = 0; k < expected.length; k++) if (out.final_tree_prior_params[k] !== expected[k]) paramMismatch++;
      if (out.final_tree_prior_params.length !== expected.length) paramMismatch++;
      let blMismatch = 0; for (const [lo, hi, len] of out.final_branch_lengths) if (result.finalHistory.branchLength.get(makeBranchKey(lo, hi)) !== len) blMismatch++;
      const neMoved = tsNe.some((v, k) => v !== NE[k]); const migMoved = K >= 2 && tsMig.some((v, k) => v !== MIG[k]);
      const code57 = (codeCounts[57] ?? 0) > 0, code58 = (codeCounts[58] ?? 0) > 0;
      // eslint-disable-next-line no-console
      console.log(`[Mode2 MASCO ${cse.name} ${V.label}] N=${N} accepted=${nAcc} codes=${JSON.stringify(codeCounts)} mtMismatch=${mtMismatch} accMismatch=${accMismatch} maxHRΔ=${maxHR.toExponential(2)} ntMismatch=${ntMismatch} crMismatch=${crMismatch} paramMismatch=${paramMismatch} blMismatch=${blMismatch} neMoved=${neMoved} migMoved=${migMoved} code57=${code57}${K >= 2 ? ` code58=${code58}` : ''} tsNe=${JSON.stringify(tsNe.map(v => +v.toFixed(3)))} tsMig=${JSON.stringify(tsMig.map(v => +v.toFixed(3)))}`);
      expect(mtMismatch).toBe(0); expect(accMismatch).toBe(0); expect(maxHR).toBe(0);
      expect(ntMismatch).toBe(0); expect(crMismatch).toBe(0); expect(paramMismatch).toBe(0); expect(blMismatch).toBe(0);
      expect(nAcc).toBeGreaterThan(0); expect(code57).toBe(true); expect(neMoved).toBe(true);
      if (K >= 2) { expect(code58).toBe(true); expect(migMoved).toBe(true); }
    });
  }
  }
});

describe('§29 (Mode-2 × SEIR-PhyDyn) — dated structured-SIR coalescent×strict chain (per-deme SIR-pinned Ne + backward migration) over 4/6/8-taxon × DNA/protein == runMCMC', () => {
  const mod = getWasmModuleSync() as unknown as { engine_move_chain?: (...a: unknown[]) => string } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const SEED = 913757, N = 120, M = 0.15, SIGMA = 0.6, D = 0.6;
  // SEIR shared config.  γ modest (long-enough infectious period over the tree window so the epidemic
  // does not burn out ⇒ Ne stays finite), N ≫ #leaves, origin computed valid-BY-CONSTRUCTION per fixture
  // (the PhyDyn seed-validity landmine — above rootAge AND prevalence ≥ lineage count).
  const GAMMA = 0.5, NPOP_EACH = 1000, NSUB = 16, INIT_SIGMA = 0.3, MIG_SIGMA = 0.4;
  // Non-default (≠1) prior rates so the Exp/LogNormal prior multipliers are genuinely exercised.
  const R0_LOGMEAN = Math.log(2), R0_LOGSD = 0.5, GAMMA_RATE = 0.7, ORIGIN_RATE = 0.9, MIG_RATE = 0.8, N_LOGSD = 1;
  function datedSlots(h: History, serial: boolean): { root: number; rootAge: number; times: Map<number, number>; rates: Map<import('../tree').BranchKey, number>; leaves: number[] } {
    const root = canonicalRoot(h.tree);
    const shared = Math.exp(M);
    const leaves = [...GetTreeNodes(h.tree)].filter(n => degree(n, h.tree) <= 1).sort((a, b) => a - b);
    const leafAge = new Map<number, number>();
    let k = 0;
    leaves.forEach((n, i) => { if (serial && i % 2 === 1) { leafAge.set(n, 0.05 + k * 0.03); k++; } else leafAge.set(n, 0); });
    const times = new Map<number, number>();
    const GAP = 0.5;
    const assign = (n: number): number => {
      const c = times.get(n);
      if (c !== undefined) return c;
      if (degree(n, h.tree) <= 1) { const t = leafAge.get(n)!; times.set(n, t); return t; }
      let mx = 0; for (const ch of Children(n, h.tree, root)) mx = Math.max(mx, assign(ch));
      const t = mx + GAP; times.set(n, t); return t;
    };
    assign(root);
    for (const n of GetTreeNodes(h.tree)) if (!times.has(n)) times.set(n, 0);
    const rates = new Map([...h.tree].map(bk => [bk, shared] as const));
    return { root, rootAge: times.get(root)!, times, rates, leaves };
  }
  const VARIANTS = [
    { label: 'K=1 serial', K: 1, demes: ['A'], r0: [2.5], mig: [], serial: true },
    { label: 'K=2 asymmetric migration, serial', K: 2, demes: ['A', 'B'], r0: [2.5, 2.2], mig: [0.3, 0.1], serial: true },
    { label: 'K=2 asymmetric migration, contemporaneous', K: 2, demes: ['A', 'B'], r0: [2.5, 2.2], mig: [0.3, 0.1], serial: false },
    // K=3 asymmetric: the Σ_{j≠i} migration accumulation + K(K−1)=6 row-major skip-diag packing + the 3-deme
    // LU solve in the shared-Padé expm + the pairwise penalty over 3-deme p vectors (the MASCO K=3 structure).
    { label: 'K=3 asymmetric migration, serial', K: 3, demes: ['A', 'B', 'C'], r0: [2.5, 2.2, 2.0], mig: [0.3, 0.1, 0.15, 0.05, 0.2, 0.08], serial: true },
    // sampleN + NON-UNIFORM per-deme populationSize: exercises the per-deme N~LogNormal(log N_i, σ) prior (the
    // #99 fix — the prior log-mean must be ln(fixedN[i]) per deme, NOT a single scalar) with the NSlide active
    // (N=120>99 ⇒ its σ adapts).  Non-uniform [800,5000] ⇒ a single-scalar log-mean would diverge here.
    { label: 'K=2 sampleN non-uniform N, serial', K: 2, demes: ['A', 'B'], r0: [2.5, 2.2], mig: [0.3, 0.1], serial: true, sampleN: true, pop: [800, 5000] },
  ] as { label: string; K: number; demes: string[]; r0: number[]; mig: number[]; serial: boolean; sampleN?: boolean; pop?: number[] }[];
  for (const V of VARIANTS) {
  for (const cse of CASES) {
    test(`${cse.name} [${V.label}]: dated SEIR-PhyDyn chain matches runMCMC (final R0[]/γ/origin${V.K >= 2 ? '/mig' : ''} + ages/rates + branch lengths bit-identical)`, async () => {
      const K = V.K, DEMES = V.demes, nOff = K * (K - 1);
      const h0base = cse.hist();
      const rm = cse.rm();
      const { root, rootAge, times, rates, leaves } = datedSlots(h0base, V.serial);
      const demeMap = new Map<number, unknown>(leaves.map((n, i) => [n, DEMES[i % K]]));
      const h0: History = { ...h0base, leafAnnotations: new Map([['phylogeography.deme', demeMap]]) };
      const leafDemeMap = leafDemes(h0, 'phylogeography.deme', DEMES); // Map<Node,number>
      const nLeaves = leaves.length;
      const R0 = [...V.r0]; const MIG = [...V.mig]; const NPOP = V.pop ? [...V.pop] : new Array<number>(K).fill(NPOP_EACH);
      const sampleN = V.sampleN ?? false;
      // Valid-BY-CONSTRUCTION origin (the TS sampleInitial formula, with a safety margin): above rootAge
      // AND large enough that the SIR prevalence ≥ the sampled lineage count across the whole tree window.
      const gMin = GAMMA * (Math.min(...R0) - 1);
      const growthFloor = gMin > 1e-9 ? Math.log(Math.max(2, nLeaves)) / gMin : Math.max(rootAge, 1) * 4;
      const ORIGIN = Math.max(rootAge * 1.8, growthFloor * 1.5) + 2.0;
      const moves: LogTargetTerm = {
        name: 'm2moves', stateSchema: [], requiredConstraints: {}, logProb: () => 0,
        operators: [nodeHeightSlideOp(), timesScalingOp({ logScaleBound: D }), rootHeightSlideOp({ logScaleBound: D }), upDownOp({ logScaleBound: D, strict: true })],
        sampleInitial: () => new Map<string, StateSlot>(),
      };
      // Seed ALL of the term's declared slots so runMCMC skips its (rng-drawing) sampleInitial (line 3872):
      // R0/gamma/origin always, migration when nOff>0 (sampleN is off ⇒ no N slot).
      const slots = new Map<string, StateSlot>([
        ['tree.nodeTimes', nodeTimesStateSlot(times)],
        ['tree.clockRates', clockRatesStateSlot(rates)],
        ['tree.root', rootStateSlot(root)],
        ['seirphydyn.R0', { kind: 'RealArray', value: [...R0] }],
        ['seirphydyn.gamma', { kind: 'RealArray', value: [GAMMA] }],
        ['seirphydyn.origin', { kind: 'RealArray', value: [ORIGIN] }],
      ]);
      if (nOff > 0) slots.set('seirphydyn.migration', { kind: 'RealArray', value: [...MIG] });
      if (sampleN) slots.set('seirphydyn.N', { kind: 'RealArray', value: [...NPOP] });
      const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
      const result = await runMCMC(h0, {
        seed: SEED, numIterations: N, params: { sub: rm, indel: INDEL },
        betaPower: 1, bandWidth: Infinity, thinning: 1, burnIn: 0, skipSampledHistoriesStorage: true,
        moveWeights: { treeScale: 0, branchSlide: 0, alignSubtree: 0, alignBranch: 0, alignNode: 0, pruneGraft: 0, pruneGraftAlign: 0, nni: 0, nniAlign: 0, reattachMtm: 0, sliceBranch: 0, slideNode: 0 } as Record<string, number>,
        resumeExtra: slots,
        priorTerms: [
          seirPhydynTerm({
            demes: DEMES, populationSize: NPOP, sampleN,
            r0PriorLogMean: R0_LOGMEAN, r0PriorLogSd: R0_LOGSD, gammaPriorRate: GAMMA_RATE,
            originPriorRate: ORIGIN_RATE, migPriorRate: MIG_RATE, nPriorLogSd: N_LOGSD,
            initialSigma: INIT_SIGMA, migSigma: MIG_SIGMA, nSub: NSUB,
            r0Weight: 1, gammaWeight: 1, originWeight: 1, migWeight: 1, nWeight: 1,
          }),
          strictClockTerm({ logMean: M, logSd: SIGMA }), moves,
        ],
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        onProposal: (_a: any, _b: any, _iter: number, moveType: string, accepted: boolean, _c: any, _d: any, logHR?: number) => { rec.push({ moveType, logHR: logHR ?? -Infinity, accepted }); },
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
      } as any);
      expect(rec.length).toBe(N);
      const { q, pi } = qFlatAndPi(rm);
      const ntArr = [...times.entries()].map(([n, t]) => [n, t]);
      const crArr = [...rates.entries()].map(([bk, r]) => { const [lo, hi] = parseBranch(bk); return [lo, hi, r]; });
      const leafDemeArr = [...leafDemeMap.entries()].map(([n, d]) => [n, d]);
      const mode2Json = JSON.stringify({
        root, node_times: ntArr, clock_rates: crArr, ne: 1.0, sample_ne: false, ne_hyper_rate: 1.0,
        clock_log_mean: M, clock_log_sd: SIGMA, w_node_height: 1, w_times_scaling: 1, w_root_height: 1, w_up_down: 1, w_ne_gibbs: 0,
        time_log_scale_bound: D, ud_log_scale_bound: D, ucln: false,
        tree_prior_kind: 'seir',
        seir_k: K, seir_r0: [...R0], seir_gamma: GAMMA, seir_origin: ORIGIN, seir_n: [...NPOP], seir_migration: [...MIG],
        seir_leaf_demes: leafDemeArr, seir_i0: 1, seir_substeps: -1, seir_nsub: NSUB,
        sample_seir: true, sample_seir_n: sampleN,
        seir_r0_log_mean: R0_LOGMEAN, seir_r0_log_sd: R0_LOGSD, seir_gamma_prior_rate: GAMMA_RATE,
        seir_origin_prior_rate: ORIGIN_RATE, seir_mig_prior_rate: MIG_RATE,
        // Empty ⇒ engine fills per-deme ln(seir_n[i]) = TS nLogMean(i)=log(fixedN[i]).  The #99 fix.
        seir_n_log_mean: [], seir_n_log_sd: N_LOGSD,
        seir_initial_sigma: INIT_SIGMA, seir_mig_sigma: MIG_SIGMA,
        w_seir_r0_slide: 1, w_seir_gamma_slide: 1, w_seir_origin_slide: 1, w_seir_mig_slide: nOff > 0 ? 1 : 0, w_seir_n_slide: sampleN ? 1 : 0,
      });
      const args = [serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N, 0, 0, 0.1, 0, 0, 0, 0, 0, 0, 0, 0, 0.5, 0, 2, Infinity, Infinity, 0, 4, 1, 0, 0, 0, true, '', '', '', new Uint32Array(0), new Uint32Array(0), mode2Json];
      const out = JSON.parse(mod.engine_move_chain!(...args, false, '', '', '', '', '', '', '', '', '', '', '', Infinity, false, 0, false, '', '', '')) as { trace: { move_type: number; log_hr: number; accepted: boolean }[]; final_branch_lengths: [number, number, number][]; final_node_times: [number, number][] | null; final_clock_rates: [number, number, number][] | null; final_tree_prior_params: number[] };
      expect(out.trace.length).toBe(N);
      const mtName = (t: number) => (t === 0 ? 'treeScale' : t === 1 ? 'branchSlide' : 'termOperator');
      let maxHR = 0, mtMismatch = 0, accMismatch = 0, nAcc = 0;
      const codeCounts: Record<number, number> = {};
      for (let i = 0; i < N; i++) {
        codeCounts[out.trace[i].move_type] = (codeCounts[out.trace[i].move_type] ?? 0) + 1;
        if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
        if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
        if (Number.isFinite(out.trace[i].log_hr) && Number.isFinite(rec[i].logHR)) maxHR = Math.max(maxHR, Math.abs(out.trace[i].log_hr - rec[i].logHR));
        else if (Number.isFinite(out.trace[i].log_hr) !== Number.isFinite(rec[i].logHR)) accMismatch++;
        if (out.trace[i].accepted) nAcc++;
      }
      const tsNodeTimes = nodeTimesFromState(result.finalExtra)!;
      const tsClockRates = clockRatesFromState(result.finalExtra)!;
      const tsR0 = (result.finalExtra.get('seirphydyn.R0') as { value: number[] }).value;
      const tsGamma = (result.finalExtra.get('seirphydyn.gamma') as { value: number[] }).value[0];
      const tsOrigin = (result.finalExtra.get('seirphydyn.origin') as { value: number[] }).value[0];
      const tsMig = nOff > 0 ? (result.finalExtra.get('seirphydyn.migration') as { value: number[] }).value : [];
      const tsN = sampleN ? (result.finalExtra.get('seirphydyn.N') as { value: number[] }).value : [];
      let ntMismatch = 0; for (const [n, t] of out.final_node_times!) if (tsNodeTimes.get(n) !== t) ntMismatch++;
      let crMismatch = 0; for (const [lo, hi, r] of out.final_clock_rates!) if (tsClockRates.get(makeBranchKey(lo, hi)) !== r) crMismatch++;
      // final_tree_prior_params = [R0…, γ, origin, mig…, N…?] (TS operator order; N only when sampled).
      const expected = [...tsR0, tsGamma, tsOrigin, ...tsMig, ...tsN];
      let paramMismatch = 0;
      for (let k = 0; k < expected.length; k++) if (out.final_tree_prior_params[k] !== expected[k]) paramMismatch++;
      if (out.final_tree_prior_params.length !== expected.length) paramMismatch++;
      let blMismatch = 0; for (const [lo, hi, len] of out.final_branch_lengths) if (result.finalHistory.branchLength.get(makeBranchKey(lo, hi)) !== len) blMismatch++;
      const r0Moved = tsR0.some((v, k) => v !== R0[k]); const gammaMoved = tsGamma !== GAMMA; const originMoved = tsOrigin !== ORIGIN;
      const migMoved = nOff > 0 && tsMig.some((v, k) => v !== MIG[k]);
      const nMoved = sampleN && tsN.some((v, k) => v !== NPOP[k]);
      const code99 = (codeCounts[99] ?? 0) > 0, code100 = (codeCounts[100] ?? 0) > 0, code101 = (codeCounts[101] ?? 0) > 0, code102 = (codeCounts[102] ?? 0) > 0, code103 = (codeCounts[103] ?? 0) > 0;
      // eslint-disable-next-line no-console
      console.log(`[Mode2 SEIR ${cse.name} ${V.label}] N=${N} accepted=${nAcc} codes=${JSON.stringify(codeCounts)} mtMismatch=${mtMismatch} accMismatch=${accMismatch} maxHRΔ=${maxHR.toExponential(2)} ntMismatch=${ntMismatch} crMismatch=${crMismatch} paramMismatch=${paramMismatch} blMismatch=${blMismatch} r0Moved=${r0Moved} gammaMoved=${gammaMoved} originMoved=${originMoved}${nOff > 0 ? ` migMoved=${migMoved} code102=${code102}` : ''}${sampleN ? ` nMoved=${nMoved} code103=${code103} tsN=${JSON.stringify(tsN.map(v => +v.toFixed(1)))}` : ''} codes99-101=${code99}/${code100}/${code101} origin=${ORIGIN.toFixed(3)} rootAge=${rootAge.toFixed(3)} tsR0=${JSON.stringify(tsR0.map(v => +v.toFixed(3)))} tsGamma=${tsGamma.toFixed(3)} tsOrigin=${tsOrigin.toFixed(3)} tsMig=${JSON.stringify(tsMig.map(v => +v.toFixed(3)))}`);
      expect(mtMismatch).toBe(0); expect(accMismatch).toBe(0); expect(maxHR).toBe(0);
      expect(ntMismatch).toBe(0); expect(crMismatch).toBe(0); expect(paramMismatch).toBe(0); expect(blMismatch).toBe(0);
      expect(nAcc).toBeGreaterThan(0);
      expect(code99).toBe(true); expect(code100).toBe(true); expect(code101).toBe(true);
      expect(r0Moved || gammaMoved || originMoved).toBe(true);
      if (nOff > 0) { expect(code102).toBe(true); expect(migMoved).toBe(true); }
      if (sampleN) { expect(code103).toBe(true); expect(nMoved).toBe(true); }
    });
  }
  }
});

// ============================================================================
// §A4 (Rate4Site) — VALUE gate: engine_rate4site == TS rate4SitePosterior (--rate4site).
// The per-site empirical-Bayes posterior-mean RELATIVE rate (+ central-95% band) over the discretised-Γ
// grid, computed with BRANCH-LENGTHS scaled by r_k per category (the TS path; distinct from the generator-
// scaling +Γ path — `exp(λ·(t·r_k))` vs `exp((r_k·λ)·t)` round differently).  Matched per column by index
// (both iterate the canonical BuildMSA order).  K=1 ANCHOR (every site r̄=1 exactly, band [1,1]); K=4 at
// α=1.0 AND α=0.5 (recovery: rates spread off 1; α matters).  All three CASES fixtures (DNA-4/protein-6/-8).
// ============================================================================
describe('P2 §A4-Rate4Site — Rust engine_rate4site == TS rate4SitePosterior (--rate4site)', () => {
  const mod = getWasmModuleSync() as unknown as {
    engine_rate4site?: (j: string, q: Float64Array, pi: Float64Array, gammaK: number, gammaAlpha: number, obsOff: Uint32Array, obsFlat: Uint32Array) => string;
  } | null;
  if (!mod || typeof mod.engine_rate4site !== 'function') {
    test.skip('WASM engine_rate4site unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  // The shared bit-identity check: TS `rate4SitePosterior` per column (SAME canonical BuildMSA order the
  // engine returns), matched by index.  Returns the TS triples (for downstream recovery assertions).
  const r4sCheck = (label: string, h0: History, rm: DenseRateMatrix, K: number, alpha: number): [number, number, number][] => {
    const { q, pi } = qFlatAndPi(rm);
    const cfg = buildRate4SiteConfig({ sub: rm, indel: INDEL }, { gammaK: K, gammaAlpha: alpha });
    const post = rate4SitePosterior(cfg, h0, new Map());
    const ctx = buildClusterContext(h0);
    const tsArr: [number, number, number][] = ctx.msa.map((col) => {
      const key = ctx.colHash.get(col)!;
      return [post.rateMean.get(key)!, post.rateLo.get(key)!, post.rateHi.get(key)!];
    });
    const eng = JSON.parse(mod.engine_rate4site!(serializeHistory(h0), q, pi, K, alpha, new Uint32Array(0), new Uint32Array(0))) as [number, number, number][];
    expect(eng.length).toBe(tsArr.length);
    let maxD = 0, mism = 0;
    for (let i = 0; i < tsArr.length; i++) {
      for (let j = 0; j < 3; j++) {
        if (eng[i][j] !== tsArr[i][j]) mism++;
        maxD = Math.max(maxD, Math.abs(eng[i][j] - tsArr[i][j]));
      }
    }
    // eslint-disable-next-line no-console
    console.log(`[rate4site ${label} K=${K} α=${alpha}] cols=${tsArr.length} mism=${mism} maxΔ=${maxD.toExponential(2)} means[0:4]=${JSON.stringify(tsArr.slice(0, 4).map((t) => +t[0].toFixed(3)))}`);
    expect(mism).toBe(0);
    return tsArr;
  };
  // PARITY over the 4/6/8-taxon × DNA/protein matrix (K=1 anchor + K=4 at α=1.0/0.5).  These fixtures have
  // short branches ⇒ rate-uninformative columns (flat posterior ⇒ means ≈ 1); they prove BIT-IDENTITY, not
  // spread (the dedicated informative fixture below exercises the recovery/non-vacuity).
  for (const cse of CASES) {
    test(`${cse.name}: Rate4Site per-site posterior bit-identical (K=1 anchor + K=4 α=1.0/0.5)`, () => {
      const h0 = cse.hist(); const rm = cse.rm();
      const k1 = r4sCheck(cse.name, h0, rm, 1, 1.0);
      for (const t of k1) { expect(t[0]).toBe(1); expect(t[1]).toBe(1); expect(t[2]).toBe(1); } // single grid point
      r4sCheck(cse.name, h0, rm, 4, 1.0);
      r4sCheck(cse.name, h0, rm, 4, 0.5);
    });
  }
  // RECOVERY + the MULTI-RESIDUE parity (the load-bearing per-category branch-scaled peel) on an ALIGNED
  // INFORMATIVE fixture — reuses `ts/__tests__/rate4site.test.ts`'s proven conserved/variable history (the
  // internal-node `'******'` placeholder rows + the `'-'` gap arg make parseTreeAndMSA build a HOMOLOGOUS-
  // column history, unlike the CASES fixtures which are unaligned single-residue columns).  3 conserved cols
  // (all 'A' ⇒ r̄<1) + 3 variable cols ({A,C,G} across leaves ⇒ r̄>1), JC69 (reversible, uniform π).
  test('informative aligned DNA fixture: multi-residue bit-identical + recovers conserved<1<variable + α-sensitive', () => {
    const DNA = ['A', 'C', 'G', 'T'];
    const jc69 = (): DenseRateMatrix => {
      const Q = new DenseRateMatrix(createDummyAlphabetMapping(DNA), [0.25, 0.25, 0.25, 0.25]);
      for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) Q.setRate(i, j, 1 / 3);
      Q.setNegativeDiagonal();
      return Q;
    };
    const h0 = parseTreeAndMSA('((A:0.4,B:0.4)P:0.2,C:0.5)R;', new Map([
      ['A', 'AAAACG'], ['B', 'AAACGA'], ['C', 'AAAGAC'], ['P', '******'], ['R', '******'],
    ]), DNA, '-', undefined).history;
    const rm = jc69();
    const k4a = r4sCheck('informative', h0, rm, 4, 1.0);   // engine==TS (multi-residue peel) asserted inside
    const k4b = r4sCheck('informative', h0, rm, 4, 0.5);
    const means = k4a.map((t) => t[0]);
    const conserved = means.slice(0, 3);   // columns 0..2 (all 'A')
    const variable = means.slice(3, 6);    // columns 3..5 ({A,C,G} across the 3 leaves)
    // eslint-disable-next-line no-console
    console.log(`[rate4site informative] conserved means=${JSON.stringify(conserved.map((m) => +m.toFixed(3)))} variable means=${JSON.stringify(variable.map((m) => +m.toFixed(3)))}`);
    for (const m of conserved) expect(m).toBeLessThan(1);          // slow / conserved
    for (const m of variable) expect(m).toBeGreaterThan(1);        // fast / variable
    expect(Math.max(...conserved)).toBeLessThan(Math.min(...variable)); // full separation
    // α enters: a different Γ grid shifts at least one site's posterior mean (α=1.0 vs α=0.5).
    expect(k4a.some((t, i) => Math.abs(t[0] - k4b[i][0]) > 1e-6)).toBe(true);
  });
});

// ============================================================================
// §A7 (Ancestral sampling) — the `resampleAncestral` Gibbs term (ancestralSequencesTerm) bit-identical to
// runMCMC.  Validates the LOG-space per-node CLV (engine `column_log_profile_into` == TS
// `computeFelsensteinMatrix`) + the downward stochastic traceback with ancestral.ts's `drawCatLog`
// convention (DISTINCT from `draw_categorical_log`).  ISOLATED Gibbs chain (resampleAncestral w=1, all
// builtins 0 ⇒ the history never changes ⇒ no onHistoryProposed): the final `ancestral.sequences` slot +
// the trajectory are bit-identical.  The slot is pre-seeded via resumeExtra — the VALUE is overwritten on
// the iter-0 redraw, but its PRESENCE makes runMCMC SKIP its rng-drawing `sampleInitial`, so the RNG aligns
// from iter 0 (the engine seeds nothing; the first redraw fills the resident).  ALIGNED fixtures (internal
// `'******'` placeholder rows ⇒ internal nodes present in columns ⇒ latent residues drawn; the CASES
// fixtures are unaligned single-residue columns ⇒ no internal nodes).  DEFERRED-BY-NAME: mixed chains
// (onHistoryProposed redraw on align/topology/bl moves), the density `logAncestralSequencesProb` +
// `withAncestralSeqs` aux target, mixtures (+Γ/CAT ancestral), Mode-2.
// ============================================================================
describe('P2 §A7-Ancestral — Rust resampleAncestral == runMCMC {ancestralSequencesTerm} (final ancestral slot bit-identical)', () => {
  const mod = getWasmModuleSync() as unknown as { engine_move_chain?: (...a: unknown[]) => string } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const SEED = 54321, N = 40;
  const DNA = ['A', 'C', 'G', 'T'];
  const dnaJc = (): DenseRateMatrix => {
    const Q = new DenseRateMatrix(createDummyAlphabetMapping(DNA), [0.25, 0.25, 0.25, 0.25]);
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) Q.setRate(i, j, 1 / 3);
    Q.setNegativeDiagonal();
    return Q;
  };
  // ALIGNED fixtures (internal '******' placeholder rows ⇒ latent internal nodes present in columns).
  const FIXTURES: Array<{ name: string; hist: () => History; rm: () => DenseRateMatrix }> = [
    {
      name: 'aligned DNA-4', rm: dnaJc, hist: () => parseTreeAndMSA(
        '((A:0.5,B:0.5)P:0.3,(C:0.6,D:0.6)Q:0.3)R;',
        new Map([['A', 'AAAACGTC'], ['B', 'AAACGTCA'], ['C', 'AAAGTCAG'], ['D', 'AAATCAGT'], ['P', '********'], ['Q', '********'], ['R', '********']]),
        DNA, '-', undefined).history,
    },
    {
      name: 'aligned protein-6', rm: protGtr, hist: () => parseTreeAndMSA(
        '(((A:0.4,B:0.4)P:0.3,C:0.6)U:0.3,((D:0.5,E:0.5)Q:0.3,F:0.7)V:0.3)R;',
        new Map([['A', 'MKVALSTI'], ['B', 'MRVALNTI'], ['C', 'MKIALSTL'], ['D', 'LKVAMSTI'], ['E', 'MKVGLSTV'], ['F', 'MKVALSYI'], ['P', '********'], ['Q', '********'], ['U', '********'], ['V', '********'], ['R', '********']]),
        protAlpha, '-', undefined).history,
    },
  ];
  for (const fx of FIXTURES) {
    test(`${fx.name}: isolated resampleAncestral Gibbs chain — final ancestral slot + trajectory bit-identical`, async () => {
      const h0 = fx.hist(); const rm = fx.rm();
      const { q, pi } = qFlatAndPi(rm);
      const term = ancestralSequencesTerm(rm);
      // Pre-seed the slot (value overwritten iter-0; presence ⇒ runMCMC skips its rng-drawing sampleInitial).
      const slots = new Map<string, StateSlot>([[ANCESTRAL_SEQS_SLOT, { kind: ANCESTRAL_SEQS_KIND, value: drawAncestralSeqs(h0, rm, seededRNG(999)) }]]);
      const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
      const result = await runMCMC(h0, {
        seed: SEED, numIterations: N, params: { sub: rm, indel: INDEL },
        betaPower: 1, bandWidth: Infinity, thinning: 1, burnIn: 0, skipSampledHistoriesStorage: true,
        moveWeights: { treeScale: 0, branchSlide: 0, alignSubtree: 0, alignBranch: 0, alignNode: 0, pruneGraft: 0, nni: 0, nniAlign: 0, reattachMtm: 0 } as Record<string, number>,
        resumeExtra: slots,
        priorTerms: [term],
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        onProposal: (_a: any, _b: any, _iter: number, moveType: string, accepted: boolean, _c: any, _d: any, logHR?: number) => { rec.push({ moveType, logHR: logHR ?? -Infinity, accepted }); },
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
      } as any);
      expect(rec.length).toBe(N);
      const x5Json = JSON.stringify({ w_resample_ancestral: 1 });
      const out = JSON.parse(mod.engine_move_chain!(serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N, 0, 0, 0.1, 0, 0, 0, 0, 0, 0, 0, 0, 0.5, 0, 2, Infinity, Infinity, 0, 4, 1, 0, 0, 0, true, '', '', '', new Uint32Array(0), new Uint32Array(0), '', false, '', '', '', '', '', '', '', '', '', '', '', Infinity, false, 0, false, '', x5Json, '')) as { trace: { move_type: number; log_hr: number; accepted: boolean }[]; final_branch_lengths: [number, number, number][]; final_ancestral: [number, number[]][] | null };
      expect(out.trace.length).toBe(N);
      let mtMism = 0, accMism = 0, maxHR = 0, nAcc = 0;
      for (let i = 0; i < N; i++) {
        const mt = out.trace[i].move_type === 0 ? 'treeScale' : out.trace[i].move_type === 1 ? 'branchSlide' : 'termOperator';
        if (mt !== rec[i].moveType) mtMism++;
        if (out.trace[i].accepted !== rec[i].accepted) accMism++;
        if (Number.isFinite(out.trace[i].log_hr) && Number.isFinite(rec[i].logHR)) maxHR = Math.max(maxHR, Math.abs(out.trace[i].log_hr - rec[i].logHR));
        if (out.trace[i].accepted) nAcc++;
      }
      // Final ancestral slot: TS Map<Node, residue[]> vs engine [[node,[residues]]], both node-sorted.
      const tsAnc = result.finalExtra.get(ANCESTRAL_SEQS_SLOT)!.value as Map<number, number[]>;
      const tsArr: [number, number[]][] = [...tsAnc.entries()].sort((a, b) => a[0] - b[0]);
      const engArr = (out.final_ancestral ?? []).slice().sort((a, b) => a[0] - b[0]);
      expect(engArr.length).toBe(tsArr.length);
      let ancMism = 0, totalRes = 0, changed = 0;
      const seed0 = drawAncestralSeqs(h0, rm, seededRNG(999)); // the pre-seed, to confirm the chain actually moved residues
      for (let i = 0; i < tsArr.length; i++) {
        expect(engArr[i][0]).toBe(tsArr[i][0]);
        expect(engArr[i][1].length).toBe(tsArr[i][1].length);
        const seedSeq = seed0.get(tsArr[i][0]) ?? [];
        for (let j = 0; j < tsArr[i][1].length; j++) {
          totalRes++;
          if (engArr[i][1][j] !== tsArr[i][1][j]) ancMism++;
          if (seedSeq[j] !== tsArr[i][1][j]) changed++;
        }
      }
      let blMism = 0; for (const [lo, hi, len] of out.final_branch_lengths) if (result.finalHistory.branchLength.get(makeBranchKey(lo, hi)) !== len) blMism++;
      // eslint-disable-next-line no-console
      console.log(`[ancestral ${fx.name}] N=${N} acc=${nAcc} mtMism=${mtMism} accMism=${accMism} maxHRΔ=${maxHR.toExponential(2)} internalNodes=${tsArr.length} residues=${totalRes} ancMism=${ancMism} changedVsSeed=${changed} blMism=${blMism}`);
      expect(mtMism).toBe(0); expect(accMism).toBe(0); expect(maxHR).toBe(0);
      expect(ancMism).toBe(0); expect(blMism).toBe(0);
      expect(nAcc).toBe(N);                       // gibbs ⇒ always accept
      expect(tsArr.length).toBeGreaterThan(0);    // non-vacuous: latent internal nodes present
      expect(totalRes).toBeGreaterThan(0);
      expect(changed).toBeGreaterThan(0);         // the chain actually re-sampled residues (live draw)
    });
  }
});

// ============================================================================
// §A1 (TKF-DP cap-2) Inc 1 — VALUE gate: engine_tkfdp_sub_logl == TS clusterAwareSubstitutionLogL AND
// engine_tkfdp_log_prior == TS columnCRPCap2Prior.logProb, both EXACTLY 0.00e+0.  The RNG-free likelihood
// (fSub + fCoupExcess via the union-set partial-presence pair kernel + the C² pPmarg marginal) + the
// crpCap2 + Potts + α_z prior.  C=2 profile-mixture base (shared-ρ, per-class π).  Reduction anchors:
// all-singleton partition ⇒ fSub only; H≡0 ⇒ fCoupExcess≡0 (factorable null).  Non-vacuous: a size-2
// block under H≠0 moves the likelihood off the all-singleton value.  Aligned fixtures (internal '******'
// rows) so columns are present at the internal nodes (coupled peel).  DEFERRED (Inc 2-5): the reassign/
// pottsSlide/alphaZSlice MOVES, SubFactor::TkfDp + engine_move_chain wiring, T_coup, born-repair.
// ============================================================================
describe('P2 §A1-TkfDp-a — Rust engine_tkfdp_sub_logl/log_prior == TS clusterAwareSubstitutionLogL / columnCRPCap2Prior.logProb', () => {
  const mod = getWasmModuleSync() as unknown as {
    engine_tkfdp_sub_logl?: (j: string, cmix: string, tkfdp: string) => number;
    engine_tkfdp_log_prior?: (j: string, tkfdp: string) => number;
  } | null;
  if (!mod || typeof mod.engine_tkfdp_sub_logl !== 'function' || typeof mod.engine_tkfdp_log_prior !== 'function') {
    test.skip('WASM engine_tkfdp_* unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const DNA = ['A', 'C', 'G', 'T'];
  const EXCH = [0.3, 0.5, 0.2, 0.25, 0.45, 0.35]; // A(A-1)/2 = 6 (ac,ag,at,cg,ct,gt)
  const FREQ0 = [0.30, 0.20, 0.25, 0.25];
  const FREQ1 = [0.18, 0.32, 0.28, 0.22];
  const WTS = [0.4, 0.6];
  const ALPHAZ = 1.3, SIGMA_H = 0.9;
  // Non-trivial symmetric 4×4 Potts H.
  const Hmat = [
    [0.2, -0.3, 0.1, 0.0],
    [-0.3, 0.4, -0.1, 0.2],
    [0.1, -0.1, 0.3, -0.2],
    [0.0, 0.2, -0.2, 0.15],
  ];
  const Hzero = [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]];
  const FIXTURES: Array<{ name: string; hist: () => History }> = [
    {
      name: 'aligned DNA-4', hist: () => parseTreeAndMSA(
        '((A:0.5,B:0.5)P:0.3,(C:0.6,D:0.6)Q:0.3)R;',
        new Map([['A', 'ACGTACGT'], ['B', 'ACCTAGGT'], ['C', 'ACGTACGT'], ['D', 'AGGTACTT'], ['P', '********'], ['Q', '********'], ['R', '********']]),
        DNA, '-', undefined).history,
    },
    {
      name: 'aligned DNA-6', hist: () => parseTreeAndMSA(
        '(((A:0.4,B:0.4)P:0.3,C:0.6)U:0.3,((D:0.5,E:0.5)Q:0.3,F:0.7)V:0.3)R;',
        new Map([['A', 'ACGTAC'], ['B', 'ACCTAG'], ['C', 'ACGTAC'], ['D', 'AGGTAC'], ['E', 'ACGTCC'], ['F', 'ACGTAT'], ['P', '******'], ['Q', '******'], ['U', '******'], ['V', '******'], ['R', '******']]),
        DNA, '-', undefined).history,
    },
    {
      // CROSS-PRESENCE pair: cols 0 and 1 have DIFFERENT present-sets (col0 absent C, col1 absent B) ⇒ the
      // paired block exercises the partial kernel's INSERTED/DELETED birth factors + the SubtreeRoot(P_i∪P_j)
      // root (landmines L1/L6), not just the doubly-matched coupled path.  Overlap {A,D}; col0-only {B}; col1-only {C}.
      name: 'gapped cross-presence DNA-4', hist: () => parseTreeAndMSA(
        '((A:0.5,B:0.5)P:0.3,(C:0.6,D:0.6)Q:0.3)R;',
        new Map([['A', 'ACGTAC'], ['B', 'A-GTAC'], ['C', '-CGTAC'], ['D', 'ACGTAC'], ['P', '******'], ['Q', '******'], ['R', '******']]),
        DNA, '-', undefined).history,
    },
  ];
  for (const fx of FIXTURES) {
    test(`${fx.name}: sub_logl + log_prior bit-identical + factorable-null + non-vacuous`, async () => {
      const h0 = fx.hist();
      const dense = new DenseRateMatrix(createDummyAlphabetMapping(DNA), FREQ0);
      const sub = mixtureRateMatrixFromSlots(WTS, [...FREQ0, ...FREQ1], EXCH, dense, true);
      const base: TKF92Params = { sub, indel: INDEL };
      const leafNames: [number, string][] = [...(h0.nodeName?.nodeToName ?? new Map())].map(([n, nm]) => [n as number, nm as string]);
      const cmixJson = JSON.stringify({
        weights: WTS, frequencies: [FREQ0, FREQ1], exchangeabilities: EXCH, normalize: true, a: 4,
        alpha_w: 1, a_pi: 1, a_rho: 1, b_rho: 1, w_weight: 0, w_profile: 0, w_exch: 0, profile_k: 2, profile_s: 2, exch_k: 1,
      });
      const ctx = buildClusterContext(h0);
      const hj = serializeHistory(h0);
      // Build a partition (coord-keys of the first two MSA columns) + its tkfdp_json.
      const h0key = ctx.colHash.get(ctx.msa[0])!, h1key = ctx.colHash.get(ctx.msa[1])!;
      const cid = pairClusterId(h0key, h1key);
      const pairPartition = new Map<string, string>([[h0key, cid], [h1key, cid]]);
      const singletonPartition = new Map<string, string>();
      const mkTkfdp = (partition: Map<string, string>, H: number[][]): string => JSON.stringify({
        partition: [...partition.entries()], potts_slot: pottsToSlot(H), alpha_z: ALPHAZ, sigma_h: SIGMA_H,
        alphaz_weight: 0, alphaz_shape: 1, alphaz_rate: 1, leaf_names: leafNames,
      });
      // TS references.
      const tsExtra = (partition: Map<string, string>, H: number[][]) => new Map<string, StateSlot>([
        ['column.partition', { kind: 'StringMap', value: partition }],
        ['cluster.pottsMatrix', { kind: 'RealArray', value: pottsToSlot(H) }],
        ['cluster.alphaZ', { kind: 'RealArray', value: [ALPHAZ] }],
      ]);
      const term = columnCRPCap2Prior(base, { initH: Hmat, alphaZ: ALPHAZ, sigmaH: SIGMA_H });
      const subOv = term.likelihoodFactorOverrides!.get('substitution-felsenstein')!;
      // MAIN parity: paired, H≠0.
      const tsSub = await subOv(h0, base, tsExtra(pairPartition, Hmat));
      const engSub = mod.engine_tkfdp_sub_logl!(hj, cmixJson, mkTkfdp(pairPartition, Hmat));
      const tsPrior = term.logProb({ history: h0, extra: tsExtra(pairPartition, Hmat) });
      const engPrior = mod.engine_tkfdp_log_prior!(hj, mkTkfdp(pairPartition, Hmat));
      // Reduction anchors (engine).
      const engSingleton = mod.engine_tkfdp_sub_logl!(hj, cmixJson, mkTkfdp(singletonPartition, Hmat));
      const tsSingleton = await subOv(h0, base, tsExtra(singletonPartition, Hmat));
      const engPairH0 = mod.engine_tkfdp_sub_logl!(hj, cmixJson, mkTkfdp(pairPartition, Hzero));
      const tsPairH0 = await subOv(h0, base, tsExtra(pairPartition, Hzero));
      // eslint-disable-next-line no-console
      console.log(`[tkfdp-a ${fx.name}] subΔ=${Math.abs(engSub - tsSub).toExponential(2)} priorΔ=${Math.abs(engPrior - tsPrior).toExponential(2)} singletonΔ=${Math.abs(engSingleton - tsSingleton).toExponential(2)} H0Δ=${Math.abs(engPairH0 - tsPairH0).toExponential(2)} coupling=${(engSub - engSingleton).toExponential(2)} factNull=${Math.abs(engPairH0 - engSingleton).toExponential(2)}`);
      expect(Number.isFinite(engSub)).toBe(true);
      // ENGINE==TS bit-identity (the Inc-1 goal) — EXACTLY 0.00e+0 on every partition/H config:
      expect(Math.abs(engSub - tsSub)).toBe(0);              // paired, H≠0
      expect(Math.abs(engPrior - tsPrior)).toBe(0);          // crp + Potts + α_z prior
      expect(Math.abs(engSingleton - tsSingleton)).toBe(0);  // all-singleton (⇒ fSub only)
      expect(Math.abs(engPairH0 - tsPairH0)).toBe(0);        // paired, H≡0
      // Factorable-null REDUCTION (mathematical, machine-precision — the coupled k²-peel vs the two k-peels
      // differ at ULP; TS exhibits the SAME, so this is NOT an engine-vs-TS residual but a property of the
      // reduction): at H≡0, fCoupExcess → 0.
      expect(Math.abs(engPairH0 - engSingleton)).toBeLessThan(1e-12);
      // Non-vacuous: a size-2 block under H≠0 moves the likelihood off the all-singleton value (real coupling).
      expect(Math.abs(engSub - engSingleton)).toBeGreaterThan(1e-3);
    });
  }
});

// ============================================================================
// §A0 (MutSel) Inc-a — VALUE gate: engine_mutsel_logsub == TS mutSel subOverride.
// The 61-codon MutSel generator (from the AA-level OR codon-level fitness + κ + nuc_freqs) scored by the
// per-column Felsenstein must match TS `mutSelPrior`'s subOverride BIT-for-BIT.  Covers BOTH fitnessMode
// (aa 20-fitness AND codon 61-fitness) × BOTH φ regimes (uniform AND NON-uniform — the live CLI default
// is non-uniform via nucFreqsFromCodonEqm, and only a non-uniform φ exercises target_nuc_idx / the
// nuc_index_acgt ACGT ordering / the ∏φ product in π; under uniform φ those all collapse to constants).
// Non-vacuity asserted: φ, fitness, and κ each move the score.
// ============================================================================
describe('P2 §A0-MutSel-a — Rust engine_mutsel_logsub == TS mutSel subOverride (--sample-mutsel)', () => {
  const mod = getWasmModuleSync() as unknown as {
    engine_mutsel_logsub?: (j: string, fit: Float64Array, kappa: number, nuc: Float64Array, norm: boolean, codonMode: boolean) => number;
  } | null;
  if (!mod || typeof mod.engine_mutsel_logsub !== 'function') {
    test.skip('WASM engine_mutsel_logsub unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const UNIF = [0.25, 0.25, 0.25, 0.25];
  const NONUNIF = [0.35, 0.15, 0.30, 0.20];   // representative of the live nucFreqsFromCodonEqm default
  const fitA20 = Array.from({ length: 20 }, (_, k) => Math.sin(k * 0.3) * 1.5);
  const fitB20 = Array.from({ length: 20 }, (_, k) => Math.cos(k * 0.5) * 1.2);
  const fit61 = Array.from({ length: 61 }, (_, k) => Math.sin(k * 0.2) * 1.3); // synonymous codons DIFFER (FMutSel)
  for (const cse of GY94_CASES) {
    test(`${cse.name}: MutSel logSub bit-identical (aa+codon × uniform+non-uniform φ) + φ/fitness/κ sensitive`, async () => {
      const h0 = cse.hist();
      const check = async (fit: number[], kappa: number, phi: number[], mode: 'aa' | 'codon') => {
        const base: TKF92Params = {
          sub: mode === 'codon' ? buildMutSelRateMatrixCodon(new Array(61).fill(0), 2, phi, true) : buildMutSelRateMatrix(new Array(20).fill(0), 2, phi, true),
          indel: INDEL,
        };
        const term = mutSelPrior({ nucFreqs: phi, initialKappa: 2, fitnessMode: mode });
        const ov = term.likelihoodFactorOverrides!.get('substitution-felsenstein')!;
        const extra = new Map<string, StateSlot>([
          ['mutsel.fitness', { kind: 'RealArray', value: fit }],
          ['mutsel.kappa', { kind: 'RealArray', value: [kappa] }],
        ]);
        const ts = await ov(h0, base, extra);
        const eng = mod.engine_mutsel_logsub!(serializeHistory(h0), Float64Array.from(fit), kappa, Float64Array.from(phi), true, mode === 'codon');
        // eslint-disable-next-line no-console
        console.log(`[mutsel-a ${cse.name} ${mode} φ0=${phi[0]} κ=${kappa}] eng=${eng.toFixed(9)} ts=${ts.toFixed(9)} Δ=${Math.abs(eng - ts).toExponential(3)}`);
        expect(Number.isFinite(eng)).toBe(true);
        expect(Math.abs(eng - ts)).toBe(0);
        return ts;
      };
      const aaUnif = await check(fitA20, 2.0, UNIF, 'aa');
      const aaNon = await check(fitA20, 2.0, NONUNIF, 'aa');
      const aaB = await check(fitB20, 2.0, NONUNIF, 'aa');
      const aaK5 = await check(fitA20, 5.0, NONUNIF, 'aa');
      const coUnif = await check(fit61, 2.0, UNIF, 'codon');
      const coNon = await check(fit61, 2.0, NONUNIF, 'codon');
      expect(Math.abs(aaUnif - aaNon)).toBeGreaterThan(1e-3);  // φ enters (target_nuc_idx / nuc_index_acgt / ∏φ)
      expect(Math.abs(aaNon - aaB)).toBeGreaterThan(1e-3);     // fitness enters
      expect(Math.abs(aaNon - aaK5)).toBeGreaterThan(1e-6);    // κ enters (multi-residue columns)
      expect(Math.abs(coUnif - coNon)).toBeGreaterThan(1e-3);  // φ enters in codon mode too
    });
  }
});

// ============================================================================
// §A0 (MutSel) Inc-b — CHAIN gate: MutSel fitness/κ sampling == real runMCMC, BIT-for-BIT.
// Covers fitnessMode aa (default ref 'A' AND a non-default ref 'M' — exercising the free-index ORDER the
// fitnessSlide's random-index-pick reads) + fitnessMode codon (60-free FMutSel), each with a NON-uniform
// φ so the whole nucleotide structure is live; sampleKappa on where relevant (asserted to fire + move).
// DEFERRED-BY-NAME (loud EngineState::new panic): MutSel × align/topology incl. Mode-2 dated-topology (Inc-c).
// ============================================================================
describe('P2 §A0-MutSel-b — MutSel fitness/κ sampling == real runMCMC (treeScale+branchSlide+fitnessSlide[+kappaSlide])', () => {
  const mod = getWasmModuleSync() as unknown as { engine_move_chain?: (...a: unknown[]) => string } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const SEED = 31415, N = 120;
  const UNIF = [0.25, 0.25, 0.25, 0.25];
  const NONUNIF = [0.35, 0.15, 0.30, 0.20];
  // (aa/default-ref/uniform on all 3 fixtures) + (non-uniform φ, non-default ref, codon mode) on codon-4.
  interface RunCfg { name: string; hist: () => History; mode: 'aa' | 'codon'; phi: number[]; refAA?: string; sampleKappa: boolean; }
  const cfgs: RunCfg[] = [
    ...GY94_CASES.map((c) => ({ name: `${c.name} aa/unif`, hist: c.hist, mode: 'aa' as const, phi: UNIF, sampleKappa: false })),
    ...GY94_CASES.map((c) => ({ name: `${c.name} aa/unif κ`, hist: c.hist, mode: 'aa' as const, phi: UNIF, sampleKappa: true })),
    { name: 'codon-4 aa/NONunif κ', hist: GY94_CASES[0].hist, mode: 'aa', phi: NONUNIF, sampleKappa: true },
    { name: 'codon-4 aa/NONunif/ref=M κ', hist: GY94_CASES[0].hist, mode: 'aa', phi: NONUNIF, refAA: 'M', sampleKappa: true },
    { name: 'codon-4 CODON/NONunif κ', hist: GY94_CASES[0].hist, mode: 'codon', phi: NONUNIF, sampleKappa: true },
  ];
  const AA_ORDER = 'ACDEFGHIKLMNPQRSTVWY';
  for (const cfg of cfgs) {
    test(`${cfg.name}: ${N}-iter chain matches runMCMC`, async () => {
      const h0 = cfg.hist();
      const dim = cfg.mode === 'codon' ? 61 : 20;
      const refIdx = cfg.mode === 'codon' ? 0 : AA_ORDER.indexOf(cfg.refAA ?? 'A');
      const freeIdx = Array.from({ length: dim }, (_, k) => k).filter((k) => k !== refIdx);
      const base: TKF92Params = {
        sub: cfg.mode === 'codon' ? buildMutSelRateMatrixCodon(new Array(61).fill(0), 2, cfg.phi, true) : buildMutSelRateMatrix(new Array(20).fill(0), 2, cfg.phi, true),
        indel: INDEL,
      };
      const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
      const result = await runMCMC(h0, {
        seed: SEED, numIterations: N, params: base,
        moveWeights: { treeScale: 1, branchSlide: 1 },
        priorTerms: [mutSelPrior({ nucFreqs: cfg.phi, initialKappa: 2, sampleKappa: cfg.sampleKappa, fitnessMode: cfg.mode, referenceAA: cfg.mode === 'aa' ? (cfg.refAA ?? 'A') : undefined, fitnessWeight: 1, kappaWeight: cfg.sampleKappa ? 1 : 0 })],
        thinning: 1, burnIn: 0, logScaleBound: 0.1, skipSampledHistoriesStorage: true,
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        onProposal: (_a: any, _b: any, _iter: number, moveType: string, accepted: boolean, _c: any, _d: any, logHR?: number) => {
          rec.push({ moveType, logHR: logHR ?? -Infinity, accepted });
        },
      } as any);
      expect(rec.length).toBe(N);
      const { q, pi } = qFlatAndPi(base.sub);
      const mutselJson = JSON.stringify({
        fitness: new Array(dim).fill(0), free_indices: freeIdx, kappa: 2, nuc_freqs: cfg.phi,
        codon_mode: cfg.mode === 'codon', sample_kappa: cfg.sampleKappa, normalize: true,
        sigma_fitness: 0.5, sigma_kappa: 0.3, w_fitness: 1, w_kappa: cfg.sampleKappa ? 1 : 0,
        fitness_prior_sd: 2, kappa_shape: 2, kappa_rate: 1,
      });
      const out = JSON.parse(mod.engine_move_chain!(serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N, 1, 1, 0.1, 0, 0, 0, 0, 0, 0, 0, 0, 0.5, 0, 2, Infinity, Infinity, 0, 4, 1, 0, 0, 0, true, '', '', '', new Uint32Array(0), new Uint32Array(0), '', false, '', '', mutselJson, '', '', '', '', '', '', '', '', Infinity, false, 0, false, '', '', '')) as {
        trace: { move_type: number; log_hr: number; accepted: boolean }[];
        final_branch_lengths: [number, number, number][];
        final_mutsel: [number[], number] | null;
      };
      expect(out.trace.length).toBe(N);
      const mtName = (t: number) => (t === 0 ? 'treeScale' : t === 1 ? 'branchSlide' : 'termOperator');
      let maxHR = 0, mtMismatch = 0, accMismatch = 0, nFit = 0, nKappa = 0, nKappaAcc = 0, nAcc = 0;
      for (let i = 0; i < N; i++) {
        if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
        if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
        maxHR = Math.max(maxHR, Math.abs(out.trace[i].log_hr - rec[i].logHR));
        const mt = out.trace[i].move_type;
        if (mt === 63) nFit++; else if (mt === 64) { nKappa++; if (out.trace[i].accepted) nKappaAcc++; }
        if (out.trace[i].accepted) nAcc++;
      }
      const tsFit = result.finalExtra.get('mutsel.fitness')!.value as number[];
      const tsKappa = cfg.sampleKappa ? (result.finalExtra.get('mutsel.kappa')!.value as number[])[0] : 2;
      let maxParam = Math.abs(out.final_mutsel![1] - tsKappa);
      for (let k = 0; k < dim; k++) maxParam = Math.max(maxParam, Math.abs(out.final_mutsel![0][k] - tsFit[k]));
      const tsFinalBL = [...result.finalHistory.tree]
        .map((bk) => { const [a, b] = parseBranch(bk); return [a, b, result.finalHistory.branchLength.get(bk)!] as [number, number, number]; })
        .sort((x, y) => (x[0] - y[0]) || (x[1] - y[1]));
      let maxBL = 0;
      for (let i = 0; i < tsFinalBL.length; i++) maxBL = Math.max(maxBL, Math.abs(out.final_branch_lengths[i][2] - tsFinalBL[i][2]));
      let fitnessMoved = 0;
      for (let k = 0; k < dim; k++) fitnessMoved += Math.abs(out.final_mutsel![0][k]);
      const kappaMoved = Math.abs(out.final_mutsel![1] - 2);
      // eslint-disable-next-line no-console
      console.log(`[mutsel-b ${cfg.name}] N=${N} dim=${dim} fit=${nFit} kappa=${nKappa}(acc ${nKappaAcc}) acc=${nAcc} mtMis=${mtMismatch} accMis=${accMismatch} maxHRΔ=${maxHR.toExponential(2)} maxParamΔ=${maxParam.toExponential(2)} maxBLΔ=${maxBL.toExponential(2)} κ=${out.final_mutsel![1].toFixed(3)}`);
      expect(mtMismatch).toBe(0);
      expect(accMismatch).toBe(0);
      expect(maxHR).toBe(0);       // EXACTLY 0.00e+0
      expect(maxParam).toBe(0);    // final fitness vector + κ bit-identical
      expect(maxBL).toBe(0);       // final branch lengths bit-identical
      expect(nFit).toBeGreaterThan(0);            // fitnessSlide fired
      expect(fitnessMoved).toBeGreaterThan(1e-6); // fitness moved off zero
      if (cfg.sampleKappa) {
        expect(nKappa).toBeGreaterThan(0);        // kappaSlide fired
        expect(kappaMoved).toBeGreaterThan(1e-6); // κ moved off the start (non-vacuous)
      }
    });
  }
});

// ============================================================================
// §A0 (codon-site-ω) Inc-A step 3 — coord-key subsystem byte-match (engine_column_coords_keys ==
// TS buildClusterContext columnCoordsKey over BuildMSA, in build_msa ORDER).  The per-column latent
// key the site.omegaClass StringMap is indexed by (and every future per-column-class plugin).  For a
// FULLY-ALIGNED column the key is canonicalization-INVARIANT (all nodes share the seqPos) — so the
// codon fixtures test the format + build_msa order, and a NAME-ORDER≠ID-ORDER single-residue fixture
// (leaves Z,A on `(Z,A)`) is added to non-vacuously prove the name-primary leaf canonicalization.
// ============================================================================
describe('P2 §A0-CodonSiteω-A — Rust engine_column_coords_keys == TS columnCoordsKey (BuildMSA order)', () => {
  const mod = getWasmModuleSync() as unknown as {
    engine_column_coords_keys?: (j: string, leafNamesJson: string) => string;
  } | null;
  if (!mod || typeof mod.engine_column_coords_keys !== 'function') {
    test.skip('WASM engine_column_coords_keys unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const tsKeys = (h: History): string[] => {
    const ctx = buildClusterContext(h);
    return ctx.msa.map((c) => ctx.colHash.get(c)!);
  };
  const leafNamesJson = (h: History): string =>
    JSON.stringify([...(h.nodeName?.nodeToName.entries() ?? [])]);

  // (1) codon fixtures (ungapped, fully-aligned) — format + build_msa-order pin (canonicalization-invariant).
  for (const cse of GY94_CASES) {
    test(`${cse.name}: coord keys byte-match TS (with names)`, () => {
      const h = cse.hist();
      const ts = tsKeys(h);
      const eng = JSON.parse(mod.engine_column_coords_keys!(serializeHistory(h), leafNamesJson(h))) as string[];
      // eslint-disable-next-line no-console
      console.log(`[coordkey ${cse.name}] cols=${eng.length} tsCols=${ts.length} first="${eng[0]}" match=${JSON.stringify(eng) === JSON.stringify(ts)}`);
      expect(eng).toEqual(ts);                       // byte-identical, in build_msa order
      expect(eng.length).toBe(ts.length);
      expect(new Set(eng).size).toBe(eng.length);    // injective (no collision)
    });
  }

  // (2) NAME-ORDER ≠ ID-ORDER discriminator: leaves Z(id0),A(id1); single-residue columns ⇒ the key
  // DEPENDS on the leaf canonical id. TS canonicalizes by NAME ([A,Z]→A=1,Z=2); id-order would give
  // Z=1,A=2. So engine WITH names must match TS, and engine WITHOUT names must DIFFER (proving the path).
  test('name-order≠id-order single-residue: engine(with names)==TS, engine(no names)!=TS', () => {
    const h = parseTreeAndMSA('(Z:1.0,A:1.0)R;', new Map([['Z', 'AC'], ['A', 'GT']]), ['A', 'C', 'G', 'T']).history;
    const ts = tsKeys(h);
    const engNames = JSON.parse(mod.engine_column_coords_keys!(serializeHistory(h), leafNamesJson(h))) as string[];
    const engNoNames = JSON.parse(mod.engine_column_coords_keys!(serializeHistory(h), '')) as string[];
    // eslint-disable-next-line no-console
    console.log(`[coordkey name≠id] ts=${JSON.stringify(ts)} engNames=${JSON.stringify(engNames)} engNoNames=${JSON.stringify(engNoNames)}`);
    expect(engNames).toEqual(ts);                    // name-primary path byte-matches TS
    expect(JSON.stringify(engNoNames)).not.toBe(JSON.stringify(ts)); // id-order genuinely differs ⇒ the test discriminates
  });
});

// ============================================================================
// §A0 (codon-site-ω) Inc-A step 2 — per-column ω-MIXTURE value gate: engine_site_omega_logsub ==
// TS codonSiteOmegaPrior subOverride (EXPLICIT-z `Σ_col ColumnLogProb(col | Q^(z_col))` over the GY94
// ω-grid).  M0 anchor (G=1) == single-Q GY94 computeLogSub.  Score-only (no rng, no moves) — Inc-B/C add
// the Gibbs + chain.  z passed per-column in build_msa order (== ctx.msa order, pinned by Inc-A step 1).
// ============================================================================
describe('P2 §A0-CodonSiteω-A2 — Rust engine_site_omega_logsub == TS subOverride (ω-mixture)', () => {
  const mod = getWasmModuleSync() as unknown as {
    engine_site_omega_logsub?: (j: string, grid: Float64Array, kappa: number, nuc: Float64Array, norm: boolean, z: Uint32Array) => number;
  } | null;
  if (!mod || typeof mod.engine_site_omega_logsub !== 'function') {
    test.skip('WASM engine_site_omega_logsub unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const KAP = GY94_INIT_KAPPA, NUC = GY94_FREQS;
  for (const cse of GY94_CASES) {
    test(`${cse.name}: ω-mixture logSub bit-identical (M0 anchor + hand-z) + z-sensitive`, async () => {
      const h = cse.hist();
      const ctx = buildClusterContext(h);
      const keys = ctx.msa.map((c) => ctx.colHash.get(c)!); // build_msa order
      const nCols = keys.length;
      const scoreEng = (grid: number[], z: number[]) => mod.engine_site_omega_logsub!(serializeHistory(h), Float64Array.from(grid), KAP, Float64Array.from(NUC), true, Uint32Array.from(z));
      const scoreTs = async (grid: number[], z: number[]) => {
        const term = codonSiteOmegaPrior({ omegaGrid: grid, kappa: KAP, codonFreqs: NUC });
        const ov = term.likelihoodFactorOverrides!.get('substitution-felsenstein')!;
        const strMap = new Map<string, string>();
        for (let i = 0; i < nCols; i++) strMap.set(keys[i], String(z[i]));
        const extra = new Map<string, StateSlot>([[SITE_OMEGA_CLASS_SLOT, { kind: 'StringMap', value: strMap }]]);
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        return ov(h, {} as any, extra);
      };
      // M0 anchor: G=1 grid [1.0], all z=0 ⇒ single-Q GY94 codon Felsenstein.
      const z0 = new Array(nCols).fill(0);
      const engM0 = scoreEng([1.0], z0);
      const tsM0 = await scoreTs([1.0], z0);
      const tsSingle = computeLogSub(h, buildGY94RateMatrix(1.0, KAP, NUC, true));
      // eslint-disable-next-line no-console
      console.log(`[site-omega ${cse.name}] M0 eng=${engM0.toFixed(9)} tsSub=${tsM0.toFixed(9)} tsSingle=${tsSingle.toFixed(9)}`);
      expect(Math.abs(engM0 - tsM0)).toBe(0);
      expect(Math.abs(engM0 - tsSingle)).toBe(0);
      // Mixture G=4, hand z = col_index % 4.
      const grid4 = defaultOmegaGrid(4);
      const zMix = Array.from({ length: nCols }, (_, i) => i % 4);
      const engMix = scoreEng(grid4, zMix);
      const tsMix = await scoreTs(grid4, zMix);
      // eslint-disable-next-line no-console
      console.log(`[site-omega ${cse.name}] mix eng=${engMix.toFixed(9)} ts=${tsMix.toFixed(9)} Δ=${Math.abs(engMix - tsMix).toExponential(3)}`);
      expect(Math.abs(engMix - tsMix)).toBe(0);
      // z-sensitivity (non-vacuity): all columns in the ω=2 positive-selection cell ≠ the mixed z.
      const zPos = new Array(nCols).fill(3);
      const engPos = scoreEng(grid4, zPos);
      const tsPos = await scoreTs(grid4, zPos);
      expect(Math.abs(engPos - tsPos)).toBe(0);
      expect(Math.abs(engMix - engPos)).toBeGreaterThan(1e-6); // z genuinely moves the score
    });
  }
});

// ============================================================================
// §A0 (codon-site-ω) Inc-B — resident z-MAP dispatch: engine_site_omega_logsub_map (coord-key→cell map,
// the RESIDENT chain path) == the z-ARRAY value gate (Inc-A/2) == TS subOverride, for a hand z-map.  This
// validates the resident's coord-key lookup (SubFactor::SiteOmega core) before the chain wiring (B/1) +
// the two Gibbs (B/2).  Non-vacuous: a mixed z-map ≠ all-cell-0.
// ============================================================================
describe('P2 §A0-CodonSiteω-B — resident z-map dispatch == z-array == TS subOverride', () => {
  const mod = getWasmModuleSync() as unknown as {
    engine_site_omega_logsub_map?: (j: string, grid: Float64Array, kappa: number, nuc: Float64Array, norm: boolean, zMapJson: string, leafNamesJson: string) => number;
    engine_site_omega_logsub?: (j: string, grid: Float64Array, kappa: number, nuc: Float64Array, norm: boolean, z: Uint32Array) => number;
  } | null;
  if (!mod || typeof mod.engine_site_omega_logsub_map !== 'function' || typeof mod.engine_site_omega_logsub !== 'function') {
    test.skip('WASM engine_site_omega_logsub_map unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const KAP = GY94_INIT_KAPPA, NUC = GY94_FREQS;
  for (const cse of GY94_CASES) {
    test(`${cse.name}: z-map == z-array == TS subOverride`, async () => {
      const h = cse.hist();
      const ctx = buildClusterContext(h);
      const keys = ctx.msa.map((c) => ctx.colHash.get(c)!); // build_msa order
      const nCols = keys.length;
      const grid4 = defaultOmegaGrid(4);
      const z = Array.from({ length: nCols }, (_, i) => i % 4);
      const leafNamesJson = JSON.stringify([...(h.nodeName?.nodeToName.entries() ?? [])]);
      const zMapJson = JSON.stringify(keys.map((k, i) => [k, z[i]]));
      // engine z-map path (resident coord-key lookup):
      const engMap = mod.engine_site_omega_logsub_map!(serializeHistory(h), Float64Array.from(grid4), KAP, Float64Array.from(NUC), true, zMapJson, leafNamesJson);
      // engine z-array path (Inc-A/2):
      const engArr = mod.engine_site_omega_logsub!(serializeHistory(h), Float64Array.from(grid4), KAP, Float64Array.from(NUC), true, Uint32Array.from(z));
      // TS subOverride via extra (site.omegaClass StringMap):
      const term = codonSiteOmegaPrior({ omegaGrid: grid4, kappa: KAP, codonFreqs: NUC });
      const ov = term.likelihoodFactorOverrides!.get('substitution-felsenstein')!;
      const strMap = new Map<string, string>();
      for (let i = 0; i < nCols; i++) strMap.set(keys[i], String(z[i]));
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      const ts = await ov(h, {} as any, new Map<string, StateSlot>([[SITE_OMEGA_CLASS_SLOT, { kind: 'StringMap', value: strMap }]]));
      // all-cell-0 baseline (non-vacuity: mixed z ≠ baseline).
      const engZero = mod.engine_site_omega_logsub_map!(serializeHistory(h), Float64Array.from(grid4), KAP, Float64Array.from(NUC), true, '[]', leafNamesJson);
      // eslint-disable-next-line no-console
      console.log(`[site-omega-B ${cse.name}] map=${engMap.toFixed(9)} arr=${engArr.toFixed(9)} ts=${ts.toFixed(9)} zero=${engZero.toFixed(9)}`);
      expect(Math.abs(engMap - engArr)).toBe(0);   // resident coord-key lookup == the z-array path
      expect(Math.abs(engMap - ts)).toBe(0);       // == TS subOverride (bit-identical)
      expect(Math.abs(engMap - engZero)).toBeGreaterThan(1e-6); // z-map genuinely differs from all-0 (non-vacuous)
    });
  }
});

// ============================================================================
// §A0 (codon-site-ω) Inc-B/1b — the RESIDENT chain: engine_move_chain with a site-ω override
// (SubFactor::SiteOmega) sourcing cur_ll/new_ll through the CORE moves (treeScale + branchSlide) ==
// real runMCMC {codonSiteOmegaPrior}.  The two Gibbs are ZEROED (reassignWeight/weightUpdateWeight 0,
// engine w_reassign/w_weight 0) ⇒ the z-map stays at its EMPTY (all-cell-0) init — so this isolates the
// override ROUTING through treeScale (which rebuilds the per-column LL cache on a branch-length change)
// + branchSlide.  Distinct-z is exercised by the A2/B primitive gates + the Inc-C full-chain gate (the
// Gibbs arms).  maxHRΔ / maxBLΔ must be EXACTLY 0 (the override eval is bit-identical per §A0-CodonSiteω-A2).
// ============================================================================
describe('P2 §A0-CodonSiteω-B/1b — Rust engine chain (treeScale+branchSlide) site-ω override == real runMCMC', () => {
  const mod = getWasmModuleSync() as unknown as {
    engine_move_chain?: (j: string, q: Float64Array, pi: Float64Array, l: number, m: number, r: number, seed: number, n: number, wts: number, wbs: number, bound: number, blPrior: number, indelH: number, wKappa: number, wRate: number, wR: number, wAlignBranch: number, wAlignNode: number, wAlignSubtree: number, subtreeExpansionProb: number, wPruneGraft: number, maxRatio: number, maxSeqLen: number, maxBranchLen: number, wReattach: number, reattachK: number, pendantSigma: number, attachBeta: number, wNni: number, wNnia: number, realignOnlyWhenNecessary: boolean, subModelJson: string, gtrModelJson: string, gy94ModelJson: string, obsOff: Uint32Array, obsFlat: Uint32Array, mode2Json: string, indelOff: boolean, mixfragJson: string, raserJson: string, mutselJson: string, siteOmegaJson: string, branchOmegaJson: string, branchSiteOmegaJson: string, mutselSitesJson: string, catJson: string, partitionJson: string, cmixtureJson: string, mixdomJson: string, bandWidth: number, minimalRealignEnvelope: boolean, minimalEnvFlankErode: number, localEnvelope: boolean, adaptJson: string, x5Json: string, traitJson: string) => string;
  } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const KAP = GY94_INIT_KAPPA, NUC = GY94_FREQS;
  const N = 40, SEED = 909;
  for (const cse of GY94_CASES) {
    test(`${cse.name}: ${N}-iter treeScale+branchSlide with site-ω override matches runMCMC (z frozen empty)`, async () => {
      const h0 = cse.hist();
      const grid4 = defaultOmegaGrid(4);
      const base: TKF92Params = { sub: buildGY94RateMatrix(1.0, KAP, NUC, true), indel: INDEL };

      const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
      const result = await runMCMC(h0, {
        seed: SEED,
        numIterations: N,
        params: base,
        moveWeights: { treeScale: 1, branchSlide: 1 },
        // codon-site-ω term: BOTH Gibbs weights 0 ⇒ z-map frozen empty (all cell 0) ⇒ single-Q GY94(grid[0]).
        priorTerms: [codonSiteOmegaPrior({ omegaGrid: grid4, kappa: KAP, codonFreqs: NUC, reassignWeight: 0, weightUpdateWeight: 0 })],
        thinning: 1,
        burnIn: 0,
        logScaleBound: 0.1,
        skipSampledHistoriesStorage: true,
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        onProposal: (_a: any, _b: any, _iter: number, moveType: string, accepted: boolean, _c: any, _d: any, logHR?: number) => {
          rec.push({ moveType, logHR: logHR ?? -Infinity, accepted });
        },
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
      } as any);
      expect(rec.length).toBe(N);

      const siteOmegaJson = JSON.stringify({
        grid_omegas: grid4, kappa: KAP, codon_freqs: NUC, normalize: true,
        z_map: [], weights: new Array(4).fill(0.25), delta: 1,
        leaf_names: [...(h0.nodeName?.nodeToName.entries() ?? [])],
        w_reassign: 0, w_weight: 0, subsample: 1,
      });
      const { q, pi } = qFlatAndPi(base.sub); // ignored by the engine under site_omega (it builds its own grid Q)
      const out = JSON.parse(mod.engine_move_chain!(serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N, 1, 1, 0.1, 0, 0, 0, 0, 0, 0, 0, 0, 0.5, 0, 2, Infinity, Infinity, 0, 4, 1, 0, 0, 0, true, '', '', '', new Uint32Array(0), new Uint32Array(0), '', false, '', '', '', siteOmegaJson, '', '', '', '', '', '', '', Infinity, false, 0, false, '', '', '')) as {
        trace: { move_type: number; log_hr: number; accepted: boolean }[];
        final_branch_lengths: [number, number, number][];
        final_site_omega: [[string, number][], number[]] | null;
      };
      expect(out.trace.length).toBe(N);

      const mtName = (t: number) => (t === 0 ? 'treeScale' : t === 1 ? 'branchSlide' : 'termOperator');
      let maxHR = 0, mtMismatch = 0, accMismatch = 0, nTS = 0, nBS = 0, nAcc = 0;
      for (let i = 0; i < N; i++) {
        if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
        if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
        maxHR = Math.max(maxHR, Math.abs(out.trace[i].log_hr - rec[i].logHR));
        if (out.trace[i].move_type === 0) nTS++;
        else if (out.trace[i].move_type === 1) nBS++;
        if (out.trace[i].accepted) nAcc++;
      }
      const tsFinalBL = [...result.finalHistory.tree]
        .map((bk) => { const [a, b] = parseBranch(bk); return [a, b, result.finalHistory.branchLength.get(bk)!] as [number, number, number]; })
        .sort((x, y) => (x[0] - y[0]) || (x[1] - y[1]));
      let maxBL = 0;
      for (let i = 0; i < tsFinalBL.length; i++) maxBL = Math.max(maxBL, Math.abs(out.final_branch_lengths[i][2] - tsFinalBL[i][2]));

      // eslint-disable-next-line no-console
      console.log(`[engine-site-omega-B1b ${cse.name}] N=${N} treeScale=${nTS} branchSlide=${nBS} accepted=${nAcc} ` +
        `mtMismatch=${mtMismatch} accMismatch=${accMismatch} maxHRΔ=${maxHR.toExponential(2)} maxBLΔ=${maxBL.toExponential(2)}`);
      expect(mtMismatch).toBe(0);   // the rng stream stays synced ⇒ selection is bit-identical
      expect(accMismatch).toBe(0);  // every accept decision matches the runner
      expect(maxHR).toBe(0);        // per-move logHR bit-identical (site-ω override eval is bit-identical, §A2)
      expect(maxBL).toBe(0);        // final branch lengths bit-identical
      expect(nTS).toBeGreaterThan(0);
      expect(nBS).toBeGreaterThan(0);
      // the z-map stayed empty (no Gibbs) ⇒ the engine's final z-map is empty too.
      expect(out.final_site_omega).not.toBeNull();
      expect(out.final_site_omega![0].length).toBe(0);
    });
  }
});

// ============================================================================
// §A0 (codon-site-ω) Inc-C — the FULL chain: treeScale + branchSlide + reassignGibbs + weightGibbs,
// run entirely in the Rust engine == real runMCMC {codonSiteOmegaPrior}.  Both Gibbs arms report
// `Δll + Δprior` (mcmc-runner.ts:4503 — a term-op gibbs is NOT logHR-0), so this validates: (1) the
// selection order (treeScale, branchSlide, then reassign(65), weight(66) — the term's operator order);
// (2) the reassign sweep's two-phase rng + per-column categorical draw; (3) the conjugate Dirichlet weight
// draw; (4) the site-ω prior (Dirichlet + Σ n_g·ln w_g); (5) the final z-map + weights + branch lengths.
// Non-vacuous: reassign fires (z fully populated with a MIX of grid cells incl. the ω=2 cell), weight
// fires (weights move off uniform).  maxHRΔ = maxBLΔ = 0 EXACTLY (the override eval + prior are bit-identical).
// ============================================================================
describe('P2 §A0-CodonSiteω-C — Rust engine full chain (treeScale+branchSlide+reassign+weight) == real runMCMC', () => {
  const mod = getWasmModuleSync() as unknown as {
    engine_move_chain?: (j: string, q: Float64Array, pi: Float64Array, l: number, m: number, r: number, seed: number, n: number, wts: number, wbs: number, bound: number, blPrior: number, indelH: number, wKappa: number, wRate: number, wR: number, wAlignBranch: number, wAlignNode: number, wAlignSubtree: number, subtreeExpansionProb: number, wPruneGraft: number, maxRatio: number, maxSeqLen: number, maxBranchLen: number, wReattach: number, reattachK: number, pendantSigma: number, attachBeta: number, wNni: number, wNnia: number, realignOnlyWhenNecessary: boolean, subModelJson: string, gtrModelJson: string, gy94ModelJson: string, obsOff: Uint32Array, obsFlat: Uint32Array, mode2Json: string, indelOff: boolean, mixfragJson: string, raserJson: string, mutselJson: string, siteOmegaJson: string, branchOmegaJson: string, branchSiteOmegaJson: string, mutselSitesJson: string, catJson: string, partitionJson: string, cmixtureJson: string, mixdomJson: string, bandWidth: number, minimalRealignEnvelope: boolean, minimalEnvFlankErode: number, localEnvelope: boolean, adaptJson: string, x5Json: string, traitJson: string) => string;
  } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const KAP = GY94_INIT_KAPPA, NUC = GY94_FREQS;
  const N = 40, SEED = 313;
  for (const cse of GY94_CASES) {
    test(`${cse.name}: ${N}-iter treeScale+branchSlide+reassignGibbs+weightGibbs matches runMCMC (final z-map + weights + BL bit-identical)`, async () => {
      const h0 = cse.hist();
      const grid4 = defaultOmegaGrid(4);
      const base: TKF92Params = { sub: buildGY94RateMatrix(1.0, KAP, NUC, true), indel: INDEL };

      const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
      const result = await runMCMC(h0, {
        seed: SEED,
        numIterations: N,
        params: base,
        moveWeights: { treeScale: 1, branchSlide: 1 },
        // codon-site-ω term: BOTH Gibbs weights 1 (default) ⇒ reassign + weight fire, pooled after the core moves.
        priorTerms: [codonSiteOmegaPrior({ omegaGrid: grid4, kappa: KAP, codonFreqs: NUC, reassignWeight: 1, weightUpdateWeight: 1 })],
        thinning: 1,
        burnIn: 0,
        logScaleBound: 0.1,
        skipSampledHistoriesStorage: true,
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        onProposal: (_a: any, _b: any, _iter: number, moveType: string, accepted: boolean, _c: any, _d: any, logHR?: number) => {
          rec.push({ moveType, logHR: logHR ?? -Infinity, accepted });
        },
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
      } as any);
      expect(rec.length).toBe(N);

      const siteOmegaJson = JSON.stringify({
        grid_omegas: grid4, kappa: KAP, codon_freqs: NUC, normalize: true,
        z_map: [], weights: new Array(4).fill(0.25), delta: 1,
        leaf_names: [...(h0.nodeName?.nodeToName.entries() ?? [])],
        w_reassign: 1, w_weight: 1, subsample: 1,
      });
      const { q, pi } = qFlatAndPi(base.sub);
      const out = JSON.parse(mod.engine_move_chain!(serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N, 1, 1, 0.1, 0, 0, 0, 0, 0, 0, 0, 0, 0.5, 0, 2, Infinity, Infinity, 0, 4, 1, 0, 0, 0, true, '', '', '', new Uint32Array(0), new Uint32Array(0), '', false, '', '', '', siteOmegaJson, '', '', '', '', '', '', '', Infinity, false, 0, false, '', '', '')) as {
        trace: { move_type: number; log_hr: number; accepted: boolean }[];
        final_branch_lengths: [number, number, number][];
        final_site_omega: [[string, number][], number[]] | null;
      };
      expect(out.trace.length).toBe(N);

      // move_type 0→treeScale, 1→branchSlide, 65/66→'termOperator' (reassign/weight lumped, as the runner reports).
      const mtName = (t: number) => (t === 0 ? 'treeScale' : t === 1 ? 'branchSlide' : 'termOperator');
      let maxHR = 0, mtMismatch = 0, accMismatch = 0, nTS = 0, nBS = 0, nReassign = 0, nWeight = 0, nAcc = 0;
      for (let i = 0; i < N; i++) {
        if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
        if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
        maxHR = Math.max(maxHR, Math.abs(out.trace[i].log_hr - rec[i].logHR));
        if (out.trace[i].move_type === 0) nTS++;
        else if (out.trace[i].move_type === 1) nBS++;
        else if (out.trace[i].move_type === 65) nReassign++;
        else if (out.trace[i].move_type === 66) nWeight++;
        if (out.trace[i].accepted) nAcc++;
      }
      // final z-map: engine (sorted [key,cell]) vs the runner's site.omegaClass StringMap.
      const tsZ = result.finalExtra.get(SITE_OMEGA_CLASS_SLOT)!.value as Map<string, string>;
      const engZ = new Map<string, number>(out.final_site_omega![0]);
      let zMismatch = 0;
      const allKeys = new Set<string>([...tsZ.keys(), ...engZ.keys()]);
      for (const k of allKeys) {
        const tv = tsZ.has(k) ? parseInt(tsZ.get(k)!, 10) : 0;
        const ev = engZ.has(k) ? engZ.get(k)! : 0;
        if (tv !== ev) zMismatch++;
      }
      // final weights.
      const tsW = result.finalExtra.get(SITE_OMEGA_WEIGHT_SLOT)!.value as number[];
      let maxW = 0;
      for (let i = 0; i < 4; i++) maxW = Math.max(maxW, Math.abs(out.final_site_omega![1][i] - tsW[i]));
      // final branch lengths.
      const tsFinalBL = [...result.finalHistory.tree]
        .map((bk) => { const [a, b] = parseBranch(bk); return [a, b, result.finalHistory.branchLength.get(bk)!] as [number, number, number]; })
        .sort((x, y) => (x[0] - y[0]) || (x[1] - y[1]));
      let maxBL = 0;
      for (let i = 0; i < tsFinalBL.length; i++) maxBL = Math.max(maxBL, Math.abs(out.final_branch_lengths[i][2] - tsFinalBL[i][2]));

      // non-vacuity: the final z uses a MIX of cells (incl. the ω=2 positive-selection cell 3) + weights off uniform.
      const distinctCells = new Set([...engZ.values()]);
      const cell3occupied = [...engZ.values()].some((c) => c === 3);
      let wMoved = 0;
      for (let i = 0; i < 4; i++) wMoved += Math.abs(out.final_site_omega![1][i] - 0.25);

      // eslint-disable-next-line no-console
      console.log(`[engine-site-omega-C ${cse.name}] N=${N} treeScale=${nTS} branchSlide=${nBS} reassign=${nReassign} weight=${nWeight} accepted=${nAcc} ` +
        `mtMismatch=${mtMismatch} accMismatch=${accMismatch} maxHRΔ=${maxHR.toExponential(2)} zMismatch=${zMismatch} maxWΔ=${maxW.toExponential(2)} maxBLΔ=${maxBL.toExponential(2)} distinctCells=${distinctCells.size} cell3=${cell3occupied}`);
      expect(mtMismatch).toBe(0);   // the rng stream stays synced ⇒ selection is bit-identical
      expect(accMismatch).toBe(0);  // every accept decision matches (gibbs always accept; treeScale/branchSlide match)
      expect(maxHR).toBe(0);        // per-move logHR bit-identical (override eval + site-ω prior are bit-identical)
      expect(zMismatch).toBe(0);    // final ω-class assignment (coord-key → cell) bit-identical
      expect(maxW).toBe(0);         // final mixture weights bit-identical
      expect(maxBL).toBe(0);        // final branch lengths bit-identical
      expect(nTS).toBeGreaterThan(0);
      expect(nBS).toBeGreaterThan(0);
      expect(nReassign).toBeGreaterThan(0);  // reassignGibbs fired
      expect(nWeight).toBeGreaterThan(0);    // weightGibbs fired
      // non-vacuity: reassign populated the z-map (empty init → filled) + weight moved the weights off
      // uniform.  (Whether MULTIPLE cells are occupied is data-dependent — a strongly-purifying fixture may
      // concentrate every column in cell 0; codon-4/8 show 2-3 distinct cells in the log, and the A2/B
      // primitive gates explicitly exercise distinct per-column z.  `distinctCells` is logged, not asserted.)
      expect(engZ.size).toBeGreaterThan(0);
      expect(wMoved).toBeGreaterThan(1e-6);
    });
  }

  // subsample < 1 — the reassign sweep's TWO-PHASE rng order (PHASE 1: one filter draw per column over ALL
  // columns in build_msa order [TS `ctx.msa.filter(() => rng() < subsample)`]; PHASE 2: one categorical draw
  // per surviving column).  This path consumes DIFFERENT rng than subsample=1 (which draws no filter rng), so
  // it must be exercised to prove the engine's `swept` collection matches TS's filter bit-for-bit.
  test(`codon-4: reassignSubsample=0.5 (two-phase filter rng) matches runMCMC`, async () => {
    const cse = GY94_CASES[0];
    const h0 = cse.hist();
    const grid4 = defaultOmegaGrid(4);
    const base: TKF92Params = { sub: buildGY94RateMatrix(1.0, KAP, NUC, true), indel: INDEL };
    const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
    const result = await runMCMC(h0, {
      seed: SEED, numIterations: N, params: base,
      moveWeights: { treeScale: 1, branchSlide: 1 },
      priorTerms: [codonSiteOmegaPrior({ omegaGrid: grid4, kappa: KAP, codonFreqs: NUC, reassignWeight: 1, weightUpdateWeight: 1, reassignSubsample: 0.5 })],
      thinning: 1, burnIn: 0, logScaleBound: 0.1, skipSampledHistoriesStorage: true,
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      onProposal: (_a: any, _b: any, _iter: number, moveType: string, accepted: boolean, _c: any, _d: any, logHR?: number) => {
        rec.push({ moveType, logHR: logHR ?? -Infinity, accepted });
      },
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
    } as any);
    const siteOmegaJson = JSON.stringify({
      grid_omegas: grid4, kappa: KAP, codon_freqs: NUC, normalize: true,
      z_map: [], weights: new Array(4).fill(0.25), delta: 1,
      leaf_names: [...(h0.nodeName?.nodeToName.entries() ?? [])],
      w_reassign: 1, w_weight: 1, subsample: 0.5,
    });
    const { q, pi } = qFlatAndPi(base.sub);
    const out = JSON.parse(mod.engine_move_chain!(serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N, 1, 1, 0.1, 0, 0, 0, 0, 0, 0, 0, 0, 0.5, 0, 2, Infinity, Infinity, 0, 4, 1, 0, 0, 0, true, '', '', '', new Uint32Array(0), new Uint32Array(0), '', false, '', '', '', siteOmegaJson, '', '', '', '', '', '', '', Infinity, false, 0, false, '', '', '')) as {
      trace: { move_type: number; log_hr: number; accepted: boolean }[];
      final_branch_lengths: [number, number, number][];
      final_site_omega: [[string, number][], number[]] | null;
    };
    const mtName = (t: number) => (t === 0 ? 'treeScale' : t === 1 ? 'branchSlide' : 'termOperator');
    let maxHR = 0, mtMismatch = 0, accMismatch = 0;
    for (let i = 0; i < N; i++) {
      if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
      if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
      maxHR = Math.max(maxHR, Math.abs(out.trace[i].log_hr - rec[i].logHR));
    }
    const tsZ = result.finalExtra.get(SITE_OMEGA_CLASS_SLOT)!.value as Map<string, string>;
    const engZ = new Map<string, number>(out.final_site_omega![0]);
    let zMismatch = 0;
    for (const k of new Set<string>([...tsZ.keys(), ...engZ.keys()])) {
      const tv = tsZ.has(k) ? parseInt(tsZ.get(k)!, 10) : 0;
      const ev = engZ.has(k) ? engZ.get(k)! : 0;
      if (tv !== ev) zMismatch++;
    }
    // eslint-disable-next-line no-console
    console.log(`[engine-site-omega-C-sub0.5 codon-4] mtMismatch=${mtMismatch} accMismatch=${accMismatch} maxHRΔ=${maxHR.toExponential(2)} zMismatch=${zMismatch}`);
    expect(mtMismatch).toBe(0);
    expect(accMismatch).toBe(0);
    expect(maxHR).toBe(0);       // two-phase filter rng bit-identical
    expect(zMismatch).toBe(0);   // final z-map bit-identical under the subsampled sweep
  });
});

// ============================================================================
// §A0 (branch-ω, PAML two-ratio branch model) — the per-BRANCH generator-dispatch override.  The foreground
// clade (['A','B']) is resolved to a BranchKey set the SAME way branchOmegaPrior does internally
// (foregroundBranchSet against ctx.root) and passed to the engine as [lo,hi] pairs — a fixed-topology run
// constant.  (A) value gate: the masked ω-model log-sub == TS computeLogSubBranchwise, with M0 (C=1, no fg)
// and degenerate-2-class (ω_bg==ω_fg) reductions to single-Q GY94.  (B) chain gate: treeScale+branchSlide+
// the C ω-slides == real runMCMC {branchOmegaPrior}, final ω vector + branch lengths bit-identical.
// ============================================================================
function resolveBranchOmegaFgPairs(h: History, taxa: string[], mode: 'stem' | 'clade'): [number, number][] {
  const ctx = buildClusterContext(h);
  const leafSet = resolveClades([{ taxa }], h)[0];
  const fgSet = foregroundBranchSet(leafSet, h.tree, ctx.root, mode);
  return [...fgSet].map((bk) => parseBranch(bk) as [number, number]);
}

describe('P2 §A0-BranchOmega-A — engine_branch_omega_logsub == TS computeLogSubBranchwise (masked ω-model)', () => {
  const mod = getWasmModuleSync() as unknown as {
    engine_branch_omega_logsub?: (j: string, grid: Float64Array, kappa: number, nuc: Float64Array, norm: boolean, fgFlat: Int32Array) => number;
  } | null;
  if (!mod || typeof mod.engine_branch_omega_logsub !== 'function') {
    test.skip('WASM engine_branch_omega_logsub unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const KAP = GY94_INIT_KAPPA, NUC = GY94_FREQS;
  for (const cse of GY94_CASES) {
    test(`${cse.name}: masked ω-model logSub bit-identical (M0 + degenerate + genuine 2-class)`, () => {
      const h = cse.hist();
      const ctx = buildClusterContext(h);
      const leafSet = resolveClades([{ taxa: ['A', 'B'] }], h)[0];
      const fgSet = foregroundBranchSet(leafSet, h.tree, ctx.root, 'stem');
      const fgPairs = [...fgSet].map((bk) => parseBranch(bk) as [number, number]);
      const fgFlat = Int32Array.from(fgPairs.flat());
      const tsScore = (omegas: number[], fset: Set<number>) => computeLogSubBranchwise(h, (b) => (fset.has(b) ? 1 : 0), omegas.map((w) => buildGY94RateMatrix(w, KAP, NUC, true)));
      const engScore = (omegas: number[], flat: Int32Array) => mod.engine_branch_omega_logsub!(serializeHistory(h), Float64Array.from(omegas), KAP, Float64Array.from(NUC), true, flat);
      const single = computeLogSub(h, buildGY94RateMatrix(0.4, KAP, NUC, true));
      // M0 anchor: C=1, EMPTY foreground ⇒ every branch class 0 ⇒ single-Q GY94 (C=1+fg is a TS-invalid config).
      const engM0 = engScore([0.4], new Int32Array(0));
      const tsM0 = tsScore([0.4], new Set<number>());
      expect(Math.abs(engM0 - tsM0)).toBe(0);
      expect(Math.abs(engM0 - single)).toBe(0);
      // degenerate 2-class (ω_bg == ω_fg) with the real foreground ⇒ == single Q (exercises the fg dispatch).
      const engDeg = engScore([0.4, 0.4], fgFlat);
      const tsDeg = tsScore([0.4, 0.4], fgSet);
      expect(Math.abs(engDeg - tsDeg)).toBe(0);
      expect(Math.abs(engDeg - single)).toBe(0);
      // genuine 2-class: fg ω=2 ≠ background ω=0.4.
      const engGen = engScore([0.4, 2.0], fgFlat);
      const tsGen = tsScore([0.4, 2.0], fgSet);
      // eslint-disable-next-line no-console
      console.log(`[branch-omega-A ${cse.name}] M0Δ=${Math.abs(engM0 - tsM0).toExponential(2)} degΔ=${Math.abs(engDeg - tsDeg).toExponential(2)} genΔ=${Math.abs(engGen - tsGen).toExponential(2)} fgEdges=${fgPairs.length}`);
      expect(Math.abs(engGen - tsGen)).toBe(0);
      expect(Math.abs(engGen - engDeg)).toBeGreaterThan(1e-6); // the foreground ω genuinely moves the score
      expect(fgPairs.length).toBeGreaterThan(0);               // the foreground set is non-empty (non-vacuous)
    });
  }
});

describe('P2 §A0-BranchOmega-B — engine chain (treeScale+branchSlide+ω-slides) == real runMCMC {branchOmegaPrior}', () => {
  const mod = getWasmModuleSync() as unknown as {
    engine_move_chain?: (j: string, q: Float64Array, pi: Float64Array, l: number, m: number, r: number, seed: number, n: number, wts: number, wbs: number, bound: number, blPrior: number, indelH: number, wKappa: number, wRate: number, wR: number, wAlignBranch: number, wAlignNode: number, wAlignSubtree: number, subtreeExpansionProb: number, wPruneGraft: number, maxRatio: number, maxSeqLen: number, maxBranchLen: number, wReattach: number, reattachK: number, pendantSigma: number, attachBeta: number, wNni: number, wNnia: number, realignOnlyWhenNecessary: boolean, subModelJson: string, gtrModelJson: string, gy94ModelJson: string, obsOff: Uint32Array, obsFlat: Uint32Array, mode2Json: string, indelOff: boolean, mixfragJson: string, raserJson: string, mutselJson: string, siteOmegaJson: string, branchOmegaJson: string, branchSiteOmegaJson: string, mutselSitesJson: string, catJson: string, partitionJson: string, cmixtureJson: string, mixdomJson: string, bandWidth: number, minimalRealignEnvelope: boolean, minimalEnvFlankErode: number, localEnvelope: boolean, adaptJson: string, x5Json: string, traitJson: string) => string;
  } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const KAP = GY94_INIT_KAPPA, NUC = GY94_FREQS;
  const N = 40, SEED = 555;
  const INIT_OMEGAS = [0.4, 1.0];
  for (const cse of GY94_CASES) {
    test(`${cse.name}: branch-ω chain matches runMCMC (final ω vector + branch lengths bit-identical)`, async () => {
      const h0 = cse.hist();
      const base: TKF92Params = { sub: buildGY94RateMatrix(1.0, KAP, NUC, true), indel: INDEL };
      const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
      const result = await runMCMC(h0, {
        seed: SEED,
        numIterations: N,
        params: base,
        moveWeights: { treeScale: 1, branchSlide: 1 },
        priorTerms: [branchOmegaPrior({ codonFreqs: NUC, kappa: KAP, foregroundTaxa: ['A', 'B'], mode: 'stem', initialOmegas: INIT_OMEGAS, omegaWeight: 1, initialSigma: 0.3, omegaPrior: { shape: 1, rate: 1 }, normalize: true })],
        thinning: 1,
        burnIn: 0,
        logScaleBound: 0.1,
        skipSampledHistoriesStorage: true,
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        onProposal: (_a: any, _b: any, _iter: number, moveType: string, accepted: boolean, _c: any, _d: any, logHR?: number) => {
          rec.push({ moveType, logHR: logHR ?? -Infinity, accepted });
        },
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
      } as any);
      expect(rec.length).toBe(N);

      const fgPairs = resolveBranchOmegaFgPairs(h0, ['A', 'B'], 'stem');
      const branchOmegaJson = JSON.stringify({
        grid_omegas: INIT_OMEGAS, kappa: KAP, codon_freqs: NUC, normalize: true,
        fg_set: fgPairs, omega_shape: 1, omega_rate: 1, sigma: [0.3, 0.3], w_omega: 1,
      });
      const { q, pi } = qFlatAndPi(base.sub);
      const out = JSON.parse(mod.engine_move_chain!(serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N, 1, 1, 0.1, 0, 0, 0, 0, 0, 0, 0, 0, 0.5, 0, 2, Infinity, Infinity, 0, 4, 1, 0, 0, 0, true, '', '', '', new Uint32Array(0), new Uint32Array(0), '', false, '', '', '', '', branchOmegaJson, '', '', '', '', '', '', Infinity, false, 0, false, '', '', '')) as {
        trace: { move_type: number; log_hr: number; accepted: boolean }[];
        final_branch_lengths: [number, number, number][];
        final_branch_omega: number[] | null;
      };
      expect(out.trace.length).toBe(N);

      const mtName = (t: number) => (t === 0 ? 'treeScale' : t === 1 ? 'branchSlide' : 'termOperator');
      let maxHR = 0, mtMismatch = 0, accMismatch = 0, nTS = 0, nBS = 0, nOmega = 0, nAcc = 0;
      for (let i = 0; i < N; i++) {
        if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
        if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
        maxHR = Math.max(maxHR, Math.abs(out.trace[i].log_hr - rec[i].logHR));
        if (out.trace[i].move_type === 0) nTS++;
        else if (out.trace[i].move_type === 1) nBS++;
        else if (out.trace[i].move_type >= 67) nOmega++;
        if (out.trace[i].accepted) nAcc++;
      }
      const tsOmegas = result.finalExtra.get(BRANCH_SUB_CLASS_PARAMS_SLOT)!.value as number[];
      let maxOmega = 0;
      for (let i = 0; i < INIT_OMEGAS.length; i++) maxOmega = Math.max(maxOmega, Math.abs(out.final_branch_omega![i] - tsOmegas[i]));
      const tsFinalBL = [...result.finalHistory.tree]
        .map((bk) => { const [a, b] = parseBranch(bk); return [a, b, result.finalHistory.branchLength.get(bk)!] as [number, number, number]; })
        .sort((x, y) => (x[0] - y[0]) || (x[1] - y[1]));
      let maxBL = 0;
      for (let i = 0; i < tsFinalBL.length; i++) maxBL = Math.max(maxBL, Math.abs(out.final_branch_lengths[i][2] - tsFinalBL[i][2]));
      let omegaMoved = 0;
      for (let i = 0; i < INIT_OMEGAS.length; i++) omegaMoved += Math.abs(out.final_branch_omega![i] - INIT_OMEGAS[i]);

      // eslint-disable-next-line no-console
      console.log(`[engine-branch-omega-B ${cse.name}] N=${N} treeScale=${nTS} branchSlide=${nBS} omegaSlide=${nOmega} accepted=${nAcc} ` +
        `mtMismatch=${mtMismatch} accMismatch=${accMismatch} maxHRΔ=${maxHR.toExponential(2)} maxOmegaΔ=${maxOmega.toExponential(2)} maxBLΔ=${maxBL.toExponential(2)}`);
      expect(mtMismatch).toBe(0);
      expect(accMismatch).toBe(0);
      expect(maxHR).toBe(0);       // per-move logHR bit-identical (masked peel + Gamma prior)
      expect(maxOmega).toBe(0);    // final per-class ω vector bit-identical
      expect(maxBL).toBe(0);       // final branch lengths bit-identical
      expect(nTS).toBeGreaterThan(0);
      expect(nBS).toBeGreaterThan(0);
      expect(nOmega).toBeGreaterThan(0);        // the ω-slides fired
      expect(omegaMoved).toBeGreaterThan(1e-6); // ω moved off the [0.4, 1.0] start (non-vacuous)
    });
  }

  // branch-ω × bl-prior (adversarial-review Finding 1): with a REAL Exp(rate) branch-length prior term
  // co-registered, the runner's `sumPrior(proposed) − currentPrior` is a difference over BOTH terms, so the
  // bl-prior contribution must NOT be dropped from the ω-slide's Δprior (else `(bl+Σgd_new)−(bl+Σgd_cur)`
  // ≠ `Σgd_new−Σgd_cur` in FP → a ~1e-16 canary).  The engine's ω-slide adds `engine_prior(...)` (the bl/indel
  // prior) to both cur/new so it cancels bit-exactly.  This must be maxHRΔ = EXACTLY 0.
  test(`codon-4: branch-ω + Exp(10) bl-prior chain matches runMCMC (Finding 1)`, async () => {
    const cse = GY94_CASES[0];
    const h0 = cse.hist();
    const RATE = 10;
    const base: TKF92Params = { sub: buildGY94RateMatrix(1.0, KAP, NUC, true), indel: INDEL };
    const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
    const result = await runMCMC(h0, {
      seed: SEED, numIterations: N, params: base,
      moveWeights: { treeScale: 1, branchSlide: 1 },
      priorTerms: [branchOmegaPrior({ codonFreqs: NUC, kappa: KAP, foregroundTaxa: ['A', 'B'], mode: 'stem', initialOmegas: INIT_OMEGAS, omegaWeight: 1, initialSigma: 0.3, omegaPrior: { shape: 1, rate: 1 }, normalize: true }), exponentialBranchLengthPrior(RATE)],
      thinning: 1, burnIn: 0, logScaleBound: 0.1, skipSampledHistoriesStorage: true,
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      onProposal: (_a: any, _b: any, _iter: number, moveType: string, accepted: boolean, _c: any, _d: any, logHR?: number) => {
        rec.push({ moveType, logHR: logHR ?? -Infinity, accepted });
      },
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
    } as any);
    const fgPairs = resolveBranchOmegaFgPairs(h0, ['A', 'B'], 'stem');
    const branchOmegaJson = JSON.stringify({ grid_omegas: INIT_OMEGAS, kappa: KAP, codon_freqs: NUC, normalize: true, fg_set: fgPairs, omega_shape: 1, omega_rate: 1, sigma: [0.3, 0.3], w_omega: 1 });
    const { q, pi } = qFlatAndPi(base.sub);
    // engine blPrior arg (12th, after bound) = RATE.
    const out = JSON.parse(mod.engine_move_chain!(serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N, 1, 1, 0.1, RATE, 0, 0, 0, 0, 0, 0, 0, 0.5, 0, 2, Infinity, Infinity, 0, 4, 1, 0, 0, 0, true, '', '', '', new Uint32Array(0), new Uint32Array(0), '', false, '', '', '', '', branchOmegaJson, '', '', '', '', '', '', Infinity, false, 0, false, '', '', '')) as {
      trace: { move_type: number; log_hr: number; accepted: boolean }[];
      final_branch_omega: number[] | null;
    };
    const mtName = (t: number) => (t === 0 ? 'treeScale' : t === 1 ? 'branchSlide' : 'termOperator');
    let maxHR = 0, mtMismatch = 0, accMismatch = 0, nOmega = 0;
    for (let i = 0; i < N; i++) {
      if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
      if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
      maxHR = Math.max(maxHR, Math.abs(out.trace[i].log_hr - rec[i].logHR));
      if (out.trace[i].move_type >= 67) nOmega++;
    }
    // eslint-disable-next-line no-console
    console.log(`[engine-branch-omega-blprior codon-4] mtMismatch=${mtMismatch} accMismatch=${accMismatch} maxHRΔ=${maxHR.toExponential(2)} omegaSlides=${nOmega}`);
    expect(mtMismatch).toBe(0);
    expect(accMismatch).toBe(0);
    expect(maxHR).toBe(0);   // the ω-slide's Δprior includes the bl-prior term ⇒ bit-identical under co-registration
    expect(nOmega).toBeGreaterThan(0);
  });
});

// ============================================================================
// §A0 Finding-1 systemic (task #74): a co-registered constant prior term (Exp(rate) bl-prior) must NOT be
// dropped from a term-op arm's Δprior — the runner reports `sumPrior(proposed)−currentPrior` over ALL terms,
// so `(bl+own_new)−(bl+own_cur)` (TS) vs `own_new−own_cur` (a buggy own-term-only arm) diverges ~1e-15.  The
// fix prepends `engine_prior(...)` (bl/indel — param-independent ⇒ cancels) to the raser/mutsel/site-ω arms
// (branch-ω + GY94/GTR already route through engine_prior).  These gates prove the SCALAR-slide (mutsel) and
// GIBBS (site-ω) arms under bl-prior ⇒ maxHRΔ = EXACTLY 0.
// ============================================================================
describe('P2 §A0-Finding1 — mutsel fitnessSlide + Exp(10) bl-prior == runMCMC', () => {
  const mod = getWasmModuleSync() as unknown as { engine_move_chain?: (...a: unknown[]) => string } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') { test.skip('WASM unavailable', () => {}); return; }
  const SEED = 31415, N = 60, RATE = 10, UNIF = [0.25, 0.25, 0.25, 0.25];
  test('codon-4 aa/unif fitnessSlide + bl-prior', async () => {
    const h0 = GY94_CASES[0].hist();
    const base: TKF92Params = { sub: buildMutSelRateMatrix(new Array(20).fill(0), 2, UNIF, true), indel: INDEL };
    const freeIdx = Array.from({ length: 19 }, (_, k) => k + 1);
    const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
    const result = await runMCMC(h0, {
      seed: SEED, numIterations: N, params: base, moveWeights: { treeScale: 1, branchSlide: 1 },
      priorTerms: [mutSelPrior({ nucFreqs: UNIF, initialKappa: 2, sampleKappa: false, fitnessMode: 'aa', referenceAA: 'A', fitnessWeight: 1, kappaWeight: 0 }), exponentialBranchLengthPrior(RATE)],
      thinning: 1, burnIn: 0, logScaleBound: 0.1, skipSampledHistoriesStorage: true,
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      onProposal: (_a: any, _b: any, _i: number, mt: string, acc: boolean, _c: any, _d: any, logHR?: number) => { rec.push({ moveType: mt, logHR: logHR ?? -Infinity, accepted: acc }); },
    } as any);
    const { q, pi } = qFlatAndPi(base.sub);
    const mutselJson = JSON.stringify({ fitness: new Array(20).fill(0), free_indices: freeIdx, kappa: 2, nuc_freqs: UNIF, codon_mode: false, sample_kappa: false, normalize: true, sigma_fitness: 0.5, sigma_kappa: 0.3, w_fitness: 1, w_kappa: 0, fitness_prior_sd: 2, kappa_shape: 2, kappa_rate: 1 });
    const out = JSON.parse(mod.engine_move_chain!(serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N, 1, 1, 0.1, RATE, 0, 0, 0, 0, 0, 0, 0, 0.5, 0, 2, Infinity, Infinity, 0, 4, 1, 0, 0, 0, true, '', '', '', new Uint32Array(0), new Uint32Array(0), '', false, '', '', mutselJson, '', '', '', '', '', '', '', '', Infinity, false, 0, false, '', '', '')) as { trace: { move_type: number; log_hr: number; accepted: boolean }[] };
    const mtName = (t: number) => (t === 0 ? 'treeScale' : t === 1 ? 'branchSlide' : 'termOperator');
    let maxHR = 0, mtMismatch = 0, accMismatch = 0, nFit = 0;
    for (let i = 0; i < N; i++) {
      if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
      if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
      maxHR = Math.max(maxHR, Math.abs(out.trace[i].log_hr - rec[i].logHR));
      if (out.trace[i].move_type === 63) nFit++;
    }
    // eslint-disable-next-line no-console
    console.log(`[mutsel-blprior] mtMismatch=${mtMismatch} accMismatch=${accMismatch} maxHRΔ=${maxHR.toExponential(2)} fit=${nFit}`);
    expect(mtMismatch).toBe(0); expect(accMismatch).toBe(0); expect(maxHR).toBe(0); expect(nFit).toBeGreaterThan(0);
  });
});

describe('P2 §A0-Finding1 — site-ω reassign/weight Gibbs + Exp(10) bl-prior == runMCMC', () => {
  const mod = getWasmModuleSync() as unknown as { engine_move_chain?: (...a: unknown[]) => string } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') { test.skip('WASM unavailable', () => {}); return; }
  const KAP = GY94_INIT_KAPPA, NUC = GY94_FREQS, SEED = 313, N = 40, RATE = 10;
  test('codon-4 reassign+weight Gibbs + bl-prior', async () => {
    const h0 = GY94_CASES[0].hist();
    const grid4 = defaultOmegaGrid(4);
    const base: TKF92Params = { sub: buildGY94RateMatrix(1.0, KAP, NUC, true), indel: INDEL };
    const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
    const result = await runMCMC(h0, {
      seed: SEED, numIterations: N, params: base, moveWeights: { treeScale: 1, branchSlide: 1 },
      priorTerms: [codonSiteOmegaPrior({ omegaGrid: grid4, kappa: KAP, codonFreqs: NUC, reassignWeight: 1, weightUpdateWeight: 1 }), exponentialBranchLengthPrior(RATE)],
      thinning: 1, burnIn: 0, logScaleBound: 0.1, skipSampledHistoriesStorage: true,
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      onProposal: (_a: any, _b: any, _i: number, mt: string, acc: boolean, _c: any, _d: any, logHR?: number) => { rec.push({ moveType: mt, logHR: logHR ?? -Infinity, accepted: acc }); },
    } as any);
    const siteOmegaJson = JSON.stringify({ grid_omegas: grid4, kappa: KAP, codon_freqs: NUC, normalize: true, z_map: [], weights: new Array(4).fill(0.25), delta: 1, leaf_names: [...(h0.nodeName?.nodeToName.entries() ?? [])], w_reassign: 1, w_weight: 1, subsample: 1 });
    const { q, pi } = qFlatAndPi(base.sub);
    const out = JSON.parse(mod.engine_move_chain!(serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N, 1, 1, 0.1, RATE, 0, 0, 0, 0, 0, 0, 0, 0.5, 0, 2, Infinity, Infinity, 0, 4, 1, 0, 0, 0, true, '', '', '', new Uint32Array(0), new Uint32Array(0), '', false, '', '', '', siteOmegaJson, '', '', '', '', '', '', '', Infinity, false, 0, false, '', '', '')) as { trace: { move_type: number; log_hr: number; accepted: boolean }[] };
    const mtName = (t: number) => (t === 0 ? 'treeScale' : t === 1 ? 'branchSlide' : 'termOperator');
    let maxHR = 0, mtMismatch = 0, accMismatch = 0, nReassign = 0, nWeight = 0;
    for (let i = 0; i < N; i++) {
      if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
      if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
      maxHR = Math.max(maxHR, Math.abs(out.trace[i].log_hr - rec[i].logHR));
      if (out.trace[i].move_type === 65) nReassign++; else if (out.trace[i].move_type === 66) nWeight++;
    }
    // eslint-disable-next-line no-console
    console.log(`[site-omega-blprior] mtMismatch=${mtMismatch} accMismatch=${accMismatch} maxHRΔ=${maxHR.toExponential(2)} reassign=${nReassign} weight=${nWeight}`);
    expect(mtMismatch).toBe(0); expect(accMismatch).toBe(0); expect(maxHR).toBe(0);
    expect(nReassign).toBeGreaterThan(0); expect(nWeight).toBeGreaterThan(0);
  });
});

// ============================================================================
// §A0 (branch-site-ω, Yang-Nielsen model A) — the FIRST two-plugin composition: a per-COLUMN 4-class
// mixture (codon-site-ω pattern) whose per-class factor is a per-BRANCH masked peel (branch-ω pattern) over
// 3 GY94 generators Q(ω0)/Q(1)/Q(ω2), 4 site-classes via SITE_CLASS_OF (2b bg = Q(1)!).  (B/1) value gate:
// engine_branch_site_omega_logsub == TS branchSiteOmegaPrior subOverride, with all-class-0 == GY94(ω0) and
// all-class-1 == GY94(1) reductions.  The 4 arms + chain land in B/2.
// ============================================================================
describe('P2 §A0-BranchSiteω-A — engine_branch_site_omega_logsub == TS subOverride (assigned-class masked peel)', () => {
  const mod = getWasmModuleSync() as unknown as {
    engine_branch_site_omega_logsub?: (j: string, kappa: number, nuc: Float64Array, norm: boolean, fgFlat: Int32Array, o0: number, o2: number, z: Uint32Array) => number;
  } | null;
  if (!mod || typeof mod.engine_branch_site_omega_logsub !== 'function') {
    test.skip('WASM engine_branch_site_omega_logsub unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const KAP = GY94_INIT_KAPPA, NUC = GY94_FREQS, O0 = 0.4, O2 = 2.0;
  for (const cse of GY94_CASES) {
    test(`${cse.name}: assigned-class logSub bit-identical (class-0/1 reductions + genuine 4-class mix)`, async () => {
      const h = cse.hist();
      const ctx = buildClusterContext(h);
      const keys = ctx.msa.map((c) => ctx.colHash.get(c)!);
      const nCols = keys.length;
      const leafSet = resolveClades([{ taxa: ['A', 'B'] }], h)[0];
      const fgSet = foregroundBranchSet(leafSet, h.tree, ctx.root, 'stem');
      const fgPairs = [...fgSet].map((bk) => parseBranch(bk) as [number, number]);
      const fgFlat = Int32Array.from(fgPairs.flat());
      const engScore = (z: number[]) => mod.engine_branch_site_omega_logsub!(serializeHistory(h), KAP, Float64Array.from(NUC), true, fgFlat, O0, O2, Uint32Array.from(z));
      const tsScore = async (z: number[]) => {
        const term = branchSiteOmegaPrior({ foregroundTaxa: ['A', 'B'], mode: 'stem', codonFreqs: NUC, kappa: KAP, initialOmegas: [O0, O2], normalize: true });
        const ov = term.likelihoodFactorOverrides!.get('substitution-felsenstein')!;
        const strMap = new Map<string, string>();
        for (let i = 0; i < nCols; i++) strMap.set(keys[i], String(z[i]));
        const extra = new Map<string, StateSlot>([
          [BRANCH_SITE_OMEGA_CLASS_SLOT, { kind: 'StringMap', value: strMap }],
          [BRANCH_SITE_OMEGA_PARAMS_SLOT, { kind: 'RealArray', value: [O0, O2] }],
        ]);
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        return ov(h, {} as any, extra);
      };
      // class-0 reduction: every column class 0 ⇒ ω0 on every branch ⇒ single-Q GY94(ω0).
      const z0 = new Array(nCols).fill(0);
      const engC0 = engScore(z0), tsC0 = await tsScore(z0);
      const singleO0 = computeLogSub(h, buildGY94RateMatrix(O0, KAP, NUC, true));
      expect(Math.abs(engC0 - tsC0)).toBe(0);
      expect(Math.abs(engC0 - singleO0)).toBe(0);
      // class-1 reduction: every column class 1 ⇒ ω≡1 everywhere ⇒ single-Q GY94(1).
      const z1 = new Array(nCols).fill(1);
      const engC1 = engScore(z1), tsC1 = await tsScore(z1);
      const singleO1 = computeLogSub(h, buildGY94RateMatrix(1, KAP, NUC, true));
      expect(Math.abs(engC1 - tsC1)).toBe(0);
      expect(Math.abs(engC1 - singleO1)).toBe(0);
      // genuine 4-class mix: z = col % 4 (exercises 2a/2b branch-masks against the foreground).
      const zMix = Array.from({ length: nCols }, (_, i) => i % 4);
      const engMix = engScore(zMix), tsMix = await tsScore(zMix);
      // eslint-disable-next-line no-console
      console.log(`[branch-site-omega-A ${cse.name}] c0Δ=${Math.abs(engC0 - tsC0).toExponential(2)} c1Δ=${Math.abs(engC1 - tsC1).toExponential(2)} mixΔ=${Math.abs(engMix - tsMix).toExponential(2)} fgEdges=${fgPairs.length}`);
      expect(Math.abs(engMix - tsMix)).toBe(0);
      expect(Math.abs(engMix - engC0)).toBeGreaterThan(1e-6); // the site-classes genuinely differ (non-vacuous)
      expect(fgPairs.length).toBeGreaterThan(0);
    });
  }
});

// ============================================================================
// §A0-BranchSiteω-B — the full branch-site-ω chain: treeScale+branchSlide+reassignGibbs+weightGibbs+ω0Slide
// +ω2Slide == real runMCMC {branchSiteOmegaPrior}.  0 sel/accept mismatch, maxHRΔ=0, final z-map + weights +
// [ω0,ω2] + branch lengths bit-identical.  Non-vacuous: all 4 moves fire; z populated; weights + ω's move.
// The ω2≥1 reject (a proposed ω2<1 ⇒ prior −∞ ⇒ auto-reject) is exercised in lockstep (accMismatch=0).
// ============================================================================
describe('P2 §A0-BranchSiteω-B — engine chain (all 4 branch-site moves) == real runMCMC', () => {
  const mod = getWasmModuleSync() as unknown as { engine_move_chain?: (...a: unknown[]) => string } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const KAP = GY94_INIT_KAPPA, NUC = GY94_FREQS, N = 40, SEED = 717, O0 = 0.4, O2 = 2.0;
  for (const cse of GY94_CASES) {
    test(`${cse.name}: branch-site-ω chain matches runMCMC (final z-map + weights + [ω0,ω2] + BL bit-identical)`, async () => {
      const h0 = cse.hist();
      const base: TKF92Params = { sub: buildGY94RateMatrix(1.0, KAP, NUC, true), indel: INDEL };
      const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
      const result = await runMCMC(h0, {
        seed: SEED, numIterations: N, params: base,
        moveWeights: { treeScale: 1, branchSlide: 1 },
        priorTerms: [branchSiteOmegaPrior({ foregroundTaxa: ['A', 'B'], mode: 'stem', codonFreqs: NUC, kappa: KAP, initialOmegas: [O0, O2], normalize: true, reassignWeight: 1, weightUpdateWeight: 1, omega0Weight: 1, omega2Weight: 1, initialSigma: 0.3, omega0Prior: { shape: 1, rate: 1 }, omega2Prior: { shape: 1, rate: 1 }, dirichletConc: 1 })],
        thinning: 1, burnIn: 0, logScaleBound: 0.1, skipSampledHistoriesStorage: true,
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        onProposal: (_a: any, _b: any, _i: number, mt: string, acc: boolean, _c: any, _d: any, logHR?: number) => { rec.push({ moveType: mt, logHR: logHR ?? -Infinity, accepted: acc }); },
      } as any);
      expect(rec.length).toBe(N);
      const fgPairs = resolveBranchOmegaFgPairs(h0, ['A', 'B'], 'stem');
      const branchSiteJson = JSON.stringify({
        kappa: KAP, codon_freqs: NUC, normalize: true, fg_set: fgPairs, omega0: O0, omega2: O2,
        z_map: [], weights: [0.25, 0.25, 0.25, 0.25], delta: 1,
        omega0_shape: 1, omega0_rate: 1, omega2_shape: 1, omega2_rate: 1,
        leaf_names: [...(h0.nodeName?.nodeToName.entries() ?? [])],
        sigma0: 0.3, sigma2: 0.3, w_reassign: 1, w_weight: 1, w_omega0: 1, w_omega2: 1, subsample: 1,
      });
      const { q, pi } = qFlatAndPi(base.sub);
      const out = JSON.parse(mod.engine_move_chain!(serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N, 1, 1, 0.1, 0, 0, 0, 0, 0, 0, 0, 0, 0.5, 0, 2, Infinity, Infinity, 0, 4, 1, 0, 0, 0, true, '', '', '', new Uint32Array(0), new Uint32Array(0), '', false, '', '', '', '', '', branchSiteJson, '', '', '', '', '', Infinity, false, 0, false, '', '', '')) as {
        trace: { move_type: number; log_hr: number; accepted: boolean }[];
        final_branch_lengths: [number, number, number][];
        final_branch_site_omega: [[string, number][], number[], [number, number]] | null;
      };
      expect(out.trace.length).toBe(N);
      const mtName = (t: number) => (t === 0 ? 'treeScale' : t === 1 ? 'branchSlide' : 'termOperator');
      let maxHR = 0, mtMismatch = 0, accMismatch = 0, n71 = 0, n72 = 0, n73 = 0, n74 = 0;
      for (let i = 0; i < N; i++) {
        if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
        if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
        // serde_json serializes the engine's −∞ (an ω2<1 reject: the prior's ω2≥1 constraint) as JSON `null`;
        // map it back to −∞ so `−∞ === −∞` (both reject) compares equal instead of `null − (−∞) = ∞`.  A
        // genuine engine-finite vs TS-(−∞) divergence still shows (ef ≠ t ⇒ |ef − t| = ∞, caught).
        const ef = out.trace[i].log_hr === null ? -Infinity : out.trace[i].log_hr;
        if (ef !== rec[i].logHR) maxHR = Math.max(maxHR, Math.abs(ef - rec[i].logHR));
        const mt = out.trace[i].move_type;
        if (mt === 71) n71++; else if (mt === 72) n72++; else if (mt === 73) n73++; else if (mt === 74) n74++;
      }
      // final z-map.
      const tsZ = result.finalExtra.get(BRANCH_SITE_OMEGA_CLASS_SLOT)!.value as Map<string, string>;
      const engZ = new Map<string, number>(out.final_branch_site_omega![0]);
      let zMismatch = 0;
      for (const k of new Set<string>([...tsZ.keys(), ...engZ.keys()])) {
        const tv = tsZ.has(k) ? parseInt(tsZ.get(k)!, 10) : 0;
        const ev = engZ.has(k) ? engZ.get(k)! : 0;
        if (tv !== ev) zMismatch++;
      }
      const tsW = result.finalExtra.get(BRANCH_SITE_OMEGA_WEIGHT_SLOT)!.value as number[];
      const tsOm = result.finalExtra.get(BRANCH_SITE_OMEGA_PARAMS_SLOT)!.value as number[];
      let maxW = 0; for (let k = 0; k < 4; k++) maxW = Math.max(maxW, Math.abs(out.final_branch_site_omega![1][k] - tsW[k]));
      let maxOmega = Math.max(Math.abs(out.final_branch_site_omega![2][0] - tsOm[0]), Math.abs(out.final_branch_site_omega![2][1] - tsOm[1]));
      const tsFinalBL = [...result.finalHistory.tree]
        .map((bk) => { const [a, b] = parseBranch(bk); return [a, b, result.finalHistory.branchLength.get(bk)!] as [number, number, number]; })
        .sort((x, y) => (x[0] - y[0]) || (x[1] - y[1]));
      let maxBL = 0; for (let i = 0; i < tsFinalBL.length; i++) maxBL = Math.max(maxBL, Math.abs(out.final_branch_lengths[i][2] - tsFinalBL[i][2]));
      const omegaMoved = Math.abs(out.final_branch_site_omega![2][0] - O0) + Math.abs(out.final_branch_site_omega![2][1] - O2);
      // eslint-disable-next-line no-console
      console.log(`[branch-site-omega-B ${cse.name}] N=${N} reassign=${n71} weight=${n72} ω0=${n73} ω2=${n74} mtMis=${mtMismatch} accMis=${accMismatch} maxHRΔ=${maxHR.toExponential(2)} zMis=${zMismatch} maxWΔ=${maxW.toExponential(2)} maxΩΔ=${maxOmega.toExponential(2)} maxBLΔ=${maxBL.toExponential(2)} (ω0,ω2)=(${out.final_branch_site_omega![2][0].toFixed(3)},${out.final_branch_site_omega![2][1].toFixed(3)})`);
      expect(mtMismatch).toBe(0);
      expect(accMismatch).toBe(0);
      expect(maxHR).toBe(0);
      expect(zMismatch).toBe(0);
      expect(maxW).toBe(0);
      expect(maxOmega).toBe(0);
      expect(maxBL).toBe(0);
      expect(n71).toBeGreaterThan(0); expect(n72).toBeGreaterThan(0); expect(n73).toBeGreaterThan(0); expect(n74).toBeGreaterThan(0);
      expect(engZ.size).toBeGreaterThan(0);        // z populated by reassign
      expect(omegaMoved).toBeGreaterThan(1e-6);    // ω's moved off the start (non-vacuous)
    });
  }
});

// ============================================================================
// §A0-BranchSiteω-C — adversarial-review closers: (1) CLADE-mode (fgEdges>1) exercises the multi-branch
// masked merge (the stem-mode gate has fgEdges=1); (2) branch-site + Exp(10) bl-prior locks the Finding-1
// full-sumPrior coverage for the branch-site arms.  Both maxΔ = EXACTLY 0.
// ============================================================================
describe('P2 §A0-BranchSiteω-C — clade-mode + bl-prior closers', () => {
  const mod = getWasmModuleSync() as unknown as {
    engine_branch_site_omega_logsub?: (j: string, kappa: number, nuc: Float64Array, norm: boolean, fgFlat: Int32Array, o0: number, o2: number, z: Uint32Array) => number;
    engine_move_chain?: (...a: unknown[]) => string;
  } | null;
  if (!mod || typeof mod.engine_branch_site_omega_logsub !== 'function' || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM branch-site-ω unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const KAP = GY94_INIT_KAPPA, NUC = GY94_FREQS, O0 = 0.4, O2 = 2.0;

  test('codon-6 CLADE-mode (fgEdges>1): multi-branch masked merge == TS subOverride', async () => {
    const h = GY94_CASES[1].hist(); // codon-6 (deeper tree ⇒ a clade spans several branches)
    const ctx = buildClusterContext(h);
    const keys = ctx.msa.map((c) => ctx.colHash.get(c)!);
    const nCols = keys.length;
    const leafSet = resolveClades([{ taxa: ['D', 'E'] }], h)[0];
    const fgSet = foregroundBranchSet(leafSet, h.tree, ctx.root, 'clade');
    const fgPairs = [...fgSet].map((bk) => parseBranch(bk) as [number, number]);
    expect(fgPairs.length).toBeGreaterThan(1); // clade ⇒ MULTIPLE foreground branches (the merge is non-trivial)
    const fgFlat = Int32Array.from(fgPairs.flat());
    const zMix = Array.from({ length: nCols }, (_, i) => i % 4);
    const eng = mod.engine_branch_site_omega_logsub!(serializeHistory(h), KAP, Float64Array.from(NUC), true, fgFlat, O0, O2, Uint32Array.from(zMix));
    const term = branchSiteOmegaPrior({ foregroundTaxa: ['D', 'E'], mode: 'clade', codonFreqs: NUC, kappa: KAP, initialOmegas: [O0, O2], normalize: true });
    const ov = term.likelihoodFactorOverrides!.get('substitution-felsenstein')!;
    const strMap = new Map<string, string>();
    for (let i = 0; i < nCols; i++) strMap.set(keys[i], String(zMix[i]));
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    const ts = await ov(h, {} as any, new Map<string, StateSlot>([[BRANCH_SITE_OMEGA_CLASS_SLOT, { kind: 'StringMap', value: strMap }], [BRANCH_SITE_OMEGA_PARAMS_SLOT, { kind: 'RealArray', value: [O0, O2] }]]));
    // eslint-disable-next-line no-console
    console.log(`[branch-site-omega-C clade codon-6] fgEdges=${fgPairs.length} Δ=${Math.abs(eng - ts).toExponential(2)}`);
    expect(Math.abs(eng - ts)).toBe(0);
  });

  test('codon-4 branch-site + Exp(10) bl-prior chain matches runMCMC (Finding 1)', async () => {
    const h0 = GY94_CASES[0].hist();
    const N = 40, SEED = 717, RATE = 10;
    const base: TKF92Params = { sub: buildGY94RateMatrix(1.0, KAP, NUC, true), indel: INDEL };
    const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
    const result = await runMCMC(h0, {
      seed: SEED, numIterations: N, params: base, moveWeights: { treeScale: 1, branchSlide: 1 },
      priorTerms: [branchSiteOmegaPrior({ foregroundTaxa: ['A', 'B'], mode: 'stem', codonFreqs: NUC, kappa: KAP, initialOmegas: [O0, O2], normalize: true, reassignWeight: 1, weightUpdateWeight: 1, omega0Weight: 1, omega2Weight: 1, initialSigma: 0.3, omega0Prior: { shape: 1, rate: 1 }, omega2Prior: { shape: 1, rate: 1 }, dirichletConc: 1 }), exponentialBranchLengthPrior(RATE)],
      thinning: 1, burnIn: 0, logScaleBound: 0.1, skipSampledHistoriesStorage: true,
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      onProposal: (_a: any, _b: any, _i: number, mt: string, acc: boolean, _c: any, _d: any, logHR?: number) => { rec.push({ moveType: mt, logHR: logHR ?? -Infinity, accepted: acc }); },
    } as any);
    const fgPairs = resolveBranchOmegaFgPairs(h0, ['A', 'B'], 'stem');
    const branchSiteJson = JSON.stringify({ kappa: KAP, codon_freqs: NUC, normalize: true, fg_set: fgPairs, omega0: O0, omega2: O2, z_map: [], weights: [0.25, 0.25, 0.25, 0.25], delta: 1, omega0_shape: 1, omega0_rate: 1, omega2_shape: 1, omega2_rate: 1, leaf_names: [...(h0.nodeName?.nodeToName.entries() ?? [])], sigma0: 0.3, sigma2: 0.3, w_reassign: 1, w_weight: 1, w_omega0: 1, w_omega2: 1, subsample: 1 });
    const { q, pi } = qFlatAndPi(base.sub);
    const out = JSON.parse(mod.engine_move_chain!(serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N, 1, 1, 0.1, RATE, 0, 0, 0, 0, 0, 0, 0, 0.5, 0, 2, Infinity, Infinity, 0, 4, 1, 0, 0, 0, true, '', '', '', new Uint32Array(0), new Uint32Array(0), '', false, '', '', '', '', '', branchSiteJson, '', '', '', '', '', Infinity, false, 0, false, '', '', '')) as { trace: { move_type: number; log_hr: number; accepted: boolean }[] };
    const mtName = (t: number) => (t === 0 ? 'treeScale' : t === 1 ? 'branchSlide' : 'termOperator');
    let maxHR = 0, mtMismatch = 0, accMismatch = 0, nMoves = 0;
    for (let i = 0; i < N; i++) {
      if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
      if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
      const ef = out.trace[i].log_hr === null ? -Infinity : out.trace[i].log_hr;
      if (ef !== rec[i].logHR) maxHR = Math.max(maxHR, Math.abs(ef - rec[i].logHR));
      if (out.trace[i].move_type >= 71) nMoves++;
    }
    // eslint-disable-next-line no-console
    console.log(`[branch-site-omega-C blprior codon-4] mtMis=${mtMismatch} accMis=${accMismatch} maxHRΔ=${maxHR.toExponential(2)} termMoves=${nMoves}`);
    expect(mtMismatch).toBe(0);
    expect(accMismatch).toBe(0);
    expect(maxHR).toBe(0);
    expect(nMoves).toBeGreaterThan(0);
  });
});

// ============================================================================
// §A0-MutSelSites — the fixed-K MutSel-CAT (`--sample-mutsel-sites`) port: a per-COLUMN K-class mixture of
// SAMPLED amino-acid fitness PROFILES (the codon-site-ω per-column z-map machinery × the MutSel Q-builder ×
// the per-class additive fitness slide).  A: engine_mutsel_sites_logsub == TS subOverride, with the K=1
// reduction == global MutSel(computeLogSub) and a genuine 2-class mix.  B: the full chain (treeScale +
// branchSlide + reassignGibbs[75] + weightGibbs[76] + fitnessSlide[77]) == real runMCMC {mutSelSitesPrior}.
// C: the bl-prior (Finding-1) closer.
// ============================================================================

// Two distinct AA fitness profiles (reference 'A' pinned to 0), for a non-vacuous mixture.
const MSS_REF_IDX = AA_ORDER.indexOf('A');
const MSS_FREE = Array.from({ length: N_AMINO_ACIDS }, (_, k) => k).filter((k) => k !== MSS_REF_IDX);
const MSS_P0 = new Array<number>(N_AMINO_ACIDS).fill(0);
const MSS_P1 = ((): number[] => { const v = new Array<number>(N_AMINO_ACIDS).fill(0); for (const k of MSS_FREE) v[k] = 0.4 * Math.sin(k + 1); return v; })();
const mssToRec = (v: number[]): Record<string, number> => { const r: Record<string, number> = {}; for (let k = 0; k < N_AMINO_ACIDS; k++) r[AA_ORDER[k]] = v[k]; return r; };

describe('P2 §A0-MutSelSites-A — engine_mutsel_sites_logsub == TS subOverride (per-column profile mixture)', () => {
  const mod = getWasmModuleSync() as unknown as {
    engine_mutsel_sites_logsub?: (j: string, profilesFlat: Float64Array, numClasses: number, kappa: number, nuc: Float64Array, norm: boolean, z: Uint32Array) => number;
  } | null;
  if (!mod || typeof mod.engine_mutsel_sites_logsub !== 'function') {
    test.skip('WASM engine_mutsel_sites_logsub unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const KAP = GY94_INIT_KAPPA, NUC = [0.25, 0.25, 0.25, 0.25]; // MutSel nucFreqs are 4 (ACGT), NOT the 61 codon freqs
  for (const cse of GY94_CASES) {
    test(`${cse.name}: profile-mixture logSub bit-identical (K=1 reduction == global MutSel + genuine 2-class mix)`, async () => {
      const h = cse.hist();
      const ctx = buildClusterContext(h);
      const keys = ctx.msa.map((c) => ctx.colHash.get(c)!);
      const nCols = keys.length;
      const flat2 = Float64Array.from([...MSS_P0, ...MSS_P1]);
      const flat1 = Float64Array.from(MSS_P0);
      const engScore = (profilesFlat: Float64Array, K: number, z: number[]) =>
        mod.engine_mutsel_sites_logsub!(serializeHistory(h), profilesFlat, K, KAP, Float64Array.from(NUC), true, Uint32Array.from(z));
      const tsScore = async (K: number, profiles: number[][], z: number[]) => {
        const term = mutSelSitesPrior({ numClasses: K, nucFreqs: NUC, kappa: KAP, initialProfiles: profiles.map(mssToRec), normalize: true });
        const ov = term.likelihoodFactorOverrides!.get('substitution-felsenstein')!;
        const strMap = new Map<string, string>();
        for (let i = 0; i < nCols; i++) strMap.set(keys[i], String(z[i]));
        const extra = new Map<string, StateSlot>([
          [SITE_MUTSEL_CLASS_SLOT, { kind: 'StringMap', value: strMap }],
          [SITE_MUTSEL_FITNESS_SLOT, { kind: 'RealArray', value: profiles.flat() }],
          [SITE_MUTSEL_WEIGHT_SLOT, { kind: 'RealArray', value: new Array(K).fill(1 / K) }],
        ]);
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        return ov(h, {} as any, extra);
      };
      // K=1 reduction: all-class-0 over profile P0 ⇒ single-Q global MutSel(P0).
      const z0 = new Array(nCols).fill(0);
      const engK1 = engScore(flat1, 1, z0), tsK1 = await tsScore(1, [MSS_P0], z0);
      const singleP0 = computeLogSub(h, buildMutSelRateMatrix(MSS_P0, KAP, NUC, true));
      expect(Math.abs(engK1 - tsK1)).toBe(0);
      expect(Math.abs(engK1 - singleP0)).toBe(0);
      // genuine 2-class mix: z = col % 2 (P0 vs the distinct P1).
      const zMix = Array.from({ length: nCols }, (_, i) => i % 2);
      const engMix = engScore(flat2, 2, zMix), tsMix = await tsScore(2, [MSS_P0, MSS_P1], zMix);
      // all-class-1 == single-Q global MutSel(P1) (a second reduction anchor).
      const z1 = new Array(nCols).fill(1);
      const engAll1 = engScore(flat2, 2, z1), tsAll1 = await tsScore(2, [MSS_P0, MSS_P1], z1);
      const singleP1 = computeLogSub(h, buildMutSelRateMatrix(MSS_P1, KAP, NUC, true));
      // eslint-disable-next-line no-console
      console.log(`[mutsel-sites-A ${cse.name}] K1Δ=${Math.abs(engK1 - tsK1).toExponential(2)} mixΔ=${Math.abs(engMix - tsMix).toExponential(2)} all1Δ=${Math.abs(engAll1 - tsAll1).toExponential(2)} all1-singleΔ=${Math.abs(engAll1 - singleP1).toExponential(2)}`);
      expect(Math.abs(engMix - tsMix)).toBe(0);
      expect(Math.abs(engAll1 - tsAll1)).toBe(0);
      expect(Math.abs(engAll1 - singleP1)).toBe(0);
      expect(Math.abs(engMix - engK1)).toBeGreaterThan(1e-6); // the profile classes genuinely differ (non-vacuous)
    });
  }
});

// The MutSel-sites engine wire JSON for the chain gate (a nested K×20 profiles array + free indices + config).
function mssWireJson(h0: History, profiles: number[][], KAP: number, NUC: number[], weights: number[]): string {
  return JSON.stringify({
    profiles, free_indices: MSS_FREE, kappa: KAP, nuc_freqs: NUC, normalize: true,
    z_map: [], weights, delta: 1, fitness_prior_sd: 2,
    leaf_names: [...(h0.nodeName?.nodeToName.entries() ?? [])],
    sigma_fitness: 0.5, w_reassign: 1, w_weight: 1, w_fitness: 1,
  });
}

describe('P2 §A0-MutSelSites-B — engine chain (reassign+weight+fitness) == real runMCMC', () => {
  const mod = getWasmModuleSync() as unknown as { engine_move_chain?: (...a: unknown[]) => string } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const KAP = GY94_INIT_KAPPA, NUC = [0.25, 0.25, 0.25, 0.25], N = 40, SEED = 833; // MutSel nucFreqs are 4 (ACGT)
  for (const cse of GY94_CASES) {
    test(`${cse.name}: MutSel-sites chain matches runMCMC (final z-map + weights + profiles + BL bit-identical)`, async () => {
      const h0 = cse.hist();
      const base: TKF92Params = { sub: buildMutSelRateMatrix(MSS_P0, KAP, NUC, true), indel: INDEL };
      const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
      const result = await runMCMC(h0, {
        seed: SEED, numIterations: N, params: base,
        moveWeights: { treeScale: 1, branchSlide: 1 },
        priorTerms: [mutSelSitesPrior({ numClasses: 2, nucFreqs: NUC, kappa: KAP, initialProfiles: [MSS_P0, MSS_P1].map(mssToRec), normalize: true, reassignWeight: 1, weightUpdateWeight: 1, fitnessWeight: 1, initialSigma: 0.5, fitnessPriorSd: 2, dirichletConc: 1 })],
        thinning: 1, burnIn: 0, logScaleBound: 0.1, skipSampledHistoriesStorage: true,
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        onProposal: (_a: any, _b: any, _i: number, mt: string, acc: boolean, _c: any, _d: any, logHR?: number) => { rec.push({ moveType: mt, logHR: logHR ?? -Infinity, accepted: acc }); },
      } as any);
      expect(rec.length).toBe(N);
      const mssJson = mssWireJson(h0, [MSS_P0, MSS_P1], KAP, NUC, [0.5, 0.5]);
      const { q, pi } = qFlatAndPi(base.sub);
      const out = JSON.parse(mod.engine_move_chain!(serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N, 1, 1, 0.1, 0, 0, 0, 0, 0, 0, 0, 0, 0.5, 0, 2, Infinity, Infinity, 0, 4, 1, 0, 0, 0, true, '', '', '', new Uint32Array(0), new Uint32Array(0), '', false, '', '', '', '', '', '', mssJson, '', '', '', '', Infinity, false, 0, false, '', '', '')) as {
        trace: { move_type: number; log_hr: number; accepted: boolean }[];
        final_branch_lengths: [number, number, number][];
        final_mutsel_sites: [[string, number][], number[], number[]] | null;
      };
      expect(out.trace.length).toBe(N);
      const mtName = (t: number) => (t === 0 ? 'treeScale' : t === 1 ? 'branchSlide' : 'termOperator');
      let maxHR = 0, mtMismatch = 0, accMismatch = 0, n75 = 0, n76 = 0, n77 = 0;
      for (let i = 0; i < N; i++) {
        if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
        if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
        const ef = out.trace[i].log_hr === null ? -Infinity : out.trace[i].log_hr;
        if (ef !== rec[i].logHR) maxHR = Math.max(maxHR, Math.abs(ef - rec[i].logHR));
        const mt = out.trace[i].move_type;
        if (mt === 75) n75++; else if (mt === 76) n76++; else if (mt === 77) n77++;
      }
      // final z-map.
      const tsZ = result.finalExtra.get(SITE_MUTSEL_CLASS_SLOT)!.value as Map<string, string>;
      const engZ = new Map<string, number>(out.final_mutsel_sites![0]);
      let zMismatch = 0;
      for (const k of new Set<string>([...tsZ.keys(), ...engZ.keys()])) {
        const tv = tsZ.has(k) ? parseInt(tsZ.get(k)!, 10) : 0;
        const ev = engZ.has(k) ? engZ.get(k)! : 0;
        if (tv !== ev) zMismatch++;
      }
      const tsW = result.finalExtra.get(SITE_MUTSEL_WEIGHT_SLOT)!.value as number[];
      const tsF = result.finalExtra.get(SITE_MUTSEL_FITNESS_SLOT)!.value as number[];
      let maxW = 0; for (let k = 0; k < 2; k++) maxW = Math.max(maxW, Math.abs(out.final_mutsel_sites![1][k] - tsW[k]));
      let maxF = 0; for (let k = 0; k < tsF.length; k++) maxF = Math.max(maxF, Math.abs(out.final_mutsel_sites![2][k] - tsF[k]));
      const tsFinalBL = [...result.finalHistory.tree]
        .map((bk) => { const [a, b] = parseBranch(bk); return [a, b, result.finalHistory.branchLength.get(bk)!] as [number, number, number]; })
        .sort((x, y) => (x[0] - y[0]) || (x[1] - y[1]));
      let maxBL = 0; for (let i = 0; i < tsFinalBL.length; i++) maxBL = Math.max(maxBL, Math.abs(out.final_branch_lengths[i][2] - tsFinalBL[i][2]));
      const fitnessMoved = out.final_mutsel_sites![2].reduce((s, v, k) => s + Math.abs(v - [...MSS_P0, ...MSS_P1][k]), 0);
      // eslint-disable-next-line no-console
      console.log(`[mutsel-sites-B ${cse.name}] N=${N} reassign=${n75} weight=${n76} fitness=${n77} mtMis=${mtMismatch} accMis=${accMismatch} maxHRΔ=${maxHR.toExponential(2)} zMis=${zMismatch} maxWΔ=${maxW.toExponential(2)} maxFΔ=${maxF.toExponential(2)} maxBLΔ=${maxBL.toExponential(2)}`);
      expect(mtMismatch).toBe(0);
      expect(accMismatch).toBe(0);
      expect(maxHR).toBe(0);
      expect(zMismatch).toBe(0);
      expect(maxW).toBe(0);
      expect(maxF).toBe(0);
      expect(maxBL).toBe(0);
      expect(n75).toBeGreaterThan(0); expect(n76).toBeGreaterThan(0); expect(n77).toBeGreaterThan(0);
      expect(engZ.size).toBeGreaterThan(0);        // z populated by reassign
      expect(new Set(engZ.values()).size).toBeGreaterThan(1); // ≥2 occupied classes ⇒ the Σ n_k·ln w_k allocation prior is genuinely exercised
      expect(fitnessMoved).toBeGreaterThan(1e-6);  // a fitness slide accepted (non-vacuous)
    });
  }
});

describe('P2 §A0-MutSelSites-C — bl-prior (Finding-1) closer', () => {
  const mod = getWasmModuleSync() as unknown as { engine_move_chain?: (...a: unknown[]) => string } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const KAP = GY94_INIT_KAPPA, NUC = [0.25, 0.25, 0.25, 0.25], N = 40, SEED = 851, RATE = 10; // MutSel nucFreqs are 4 (ACGT)
  test('codon-4: MutSel-sites chain + exponentialBranchLengthPrior matches runMCMC (bl-prior does not FP-break)', async () => {
    const h0 = GY94_CASES[0].hist();
    const base: TKF92Params = { sub: buildMutSelRateMatrix(MSS_P0, KAP, NUC, true), indel: INDEL };
    const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
    await runMCMC(h0, {
      seed: SEED, numIterations: N, params: base,
      moveWeights: { treeScale: 1, branchSlide: 1 },
      priorTerms: [mutSelSitesPrior({ numClasses: 2, nucFreqs: NUC, kappa: KAP, initialProfiles: [MSS_P0, MSS_P1].map(mssToRec), normalize: true, reassignWeight: 1, weightUpdateWeight: 1, fitnessWeight: 1, initialSigma: 0.5, fitnessPriorSd: 2, dirichletConc: 1 }), exponentialBranchLengthPrior(RATE)],
      thinning: 1, burnIn: 0, logScaleBound: 0.1, skipSampledHistoriesStorage: true,
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      onProposal: (_a: any, _b: any, _i: number, mt: string, acc: boolean, _c: any, _d: any, logHR?: number) => { rec.push({ moveType: mt, logHR: logHR ?? -Infinity, accepted: acc }); },
    } as any);
    const mssJson = mssWireJson(h0, [MSS_P0, MSS_P1], KAP, NUC, [0.5, 0.5]);
    const { q, pi } = qFlatAndPi(base.sub);
    const out = JSON.parse(mod.engine_move_chain!(serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N, 1, 1, 0.1, RATE, 0, 0, 0, 0, 0, 0, 0, 0.5, 0, 2, Infinity, Infinity, 0, 4, 1, 0, 0, 0, true, '', '', '', new Uint32Array(0), new Uint32Array(0), '', false, '', '', '', '', '', '', mssJson, '', '', '', '', Infinity, false, 0, false, '', '', '')) as { trace: { move_type: number; log_hr: number; accepted: boolean }[] };
    const mtName = (t: number) => (t === 0 ? 'treeScale' : t === 1 ? 'branchSlide' : 'termOperator');
    let maxHR = 0, mtMismatch = 0, accMismatch = 0, nMoves = 0;
    for (let i = 0; i < N; i++) {
      if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
      if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
      const ef = out.trace[i].log_hr === null ? -Infinity : out.trace[i].log_hr;
      if (ef !== rec[i].logHR) maxHR = Math.max(maxHR, Math.abs(ef - rec[i].logHR));
      if (out.trace[i].move_type >= 75) nMoves++;
    }
    // eslint-disable-next-line no-console
    console.log(`[mutsel-sites-C blprior codon-4] mtMis=${mtMismatch} accMis=${accMismatch} maxHRΔ=${maxHR.toExponential(2)} termMoves=${nMoves}`);
    expect(mtMismatch).toBe(0);
    expect(accMismatch).toBe(0);
    expect(maxHR).toBe(0);
    expect(nMoves).toBeGreaterThan(0);
  });
});

// ============================================================================
// §A0-CAT — the PhyloBayes DP site-profile mixture (`--sample-cat`) port.  SLICE 1: the likelihood + prior
// + the branch-length-move integration (the growable-K Neal-Alg-8 reassign / α-slice / profile-slide land
// in later slices).  A: engine_cat_logsub == TS subOverride, with the K=1 base-π reduction == the base F81
// computeLogSub + a genuine 2-class mix.  B/1: a treeScale+branchSlide chain with the CAT moves ZEROED ==
// real runMCMC {catPoissonPrior}, so the CAT subfactor (+ its prior via owner_prior) integrates bit-identically.
// ============================================================================

// Two distinct CAT profiles (P0 = base equilibrium; P1 = a perturbed simplex), for a non-vacuous mixture.
function catPerturbedSimplex(base: number[]): number[] {
  const v = base.map((p, i) => p * (1 + 0.3 * Math.sin(i + 1)));
  const s = v.reduce((a, b) => a + b, 0);
  return v.map((x) => x / s);
}

describe('P2 §A0-CAT-A — engine_cat_logsub == TS subOverride (per-column DP profile mixture)', () => {
  const mod = getWasmModuleSync() as unknown as {
    engine_cat_logsub?: (j: string, profilesFlat: Float64Array, numClasses: number, baseEqm: Float64Array, norm: boolean, z: Uint32Array, rho: Float64Array) => number;
  } | null;
  if (!mod || typeof mod.engine_cat_logsub !== 'function') {
    test.skip('WASM engine_cat_logsub unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  for (const cse of CASES) {
    test(`${cse.name}: DP profile-mixture logSub bit-identical (K=1 base-π == base F81 computeLogSub + genuine 2-class mix)`, async () => {
      const h = cse.hist();
      const base: TKF92Params = { sub: cse.rm(), indel: INDEL };
      const baseEqm = [...cse.rm().getEqmProbs()];
      const P0 = [...baseEqm];
      const P1 = catPerturbedSimplex(baseEqm);
      const ctx = buildClusterContext(h);
      const keys = ctx.msa.map((c) => ctx.colHash.get(c)!);
      const nCols = keys.length;
      const flat1 = Float64Array.from(P0);
      const flat2 = Float64Array.from([...P0, ...P1]);
      const engScore = (profilesFlat: Float64Array, K: number, z: number[]) =>
        mod.engine_cat_logsub!(serializeHistory(h), profilesFlat, K, Float64Array.from(baseEqm), true, Uint32Array.from(z), new Float64Array(0));
      const tsScore = async (profiles: number[][], z: number[]) => {
        const term = catPoissonPrior(base);
        const ov = term.likelihoodFactorOverrides!.get('substitution-felsenstein')!;
        const strMap = new Map<string, string>();
        for (let i = 0; i < nCols; i++) strMap.set(keys[i], String(z[i]));
        const extra = new Map<string, StateSlot>([
          [CAT_CLASS_SLOT, { kind: 'StringMap', value: strMap }],
          [CAT_PROFILES_SLOT, writeProfiles(profiles)],
          [CAT_ALPHA_SLOT, { kind: 'RealArray', value: [1] }],
        ]);
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        return ov(h, {} as any, extra);
      };
      // K=1 reduction: all class 0, profile = base π ⇒ single-Q F81/Poisson over base π.
      const z0 = new Array(nCols).fill(0);
      const engK1 = engScore(flat1, 1, z0), tsK1 = await tsScore([P0], z0);
      const singleF81 = computeLogSub(h, buildF81PoissonQ(baseEqm, cse.rm(), true));
      expect(Math.abs(engK1 - tsK1)).toBe(0);
      expect(Math.abs(engK1 - singleF81)).toBe(0);
      // genuine 2-class mix: z = col % 2 (P0 vs the distinct P1).
      const zMix = Array.from({ length: nCols }, (_, i) => i % 2);
      const engMix = engScore(flat2, 2, zMix), tsMix = await tsScore([P0, P1], zMix);
      // eslint-disable-next-line no-console
      console.log(`[cat-A ${cse.name}] K1Δ=${Math.abs(engK1 - tsK1).toExponential(2)} K1-F81Δ=${Math.abs(engK1 - singleF81).toExponential(2)} mixΔ=${Math.abs(engMix - tsMix).toExponential(2)}`);
      expect(Math.abs(engMix - tsMix)).toBe(0);
      expect(Math.abs(engMix - engK1)).toBeGreaterThan(1e-6); // the profile classes genuinely differ (non-vacuous)
    });
  }
});

describe('P2 §A0-CAT-B/1 — treeScale+branchSlide chain (CAT moves OFF) == real runMCMC', () => {
  const mod = getWasmModuleSync() as unknown as { engine_move_chain?: (...a: unknown[]) => string } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const N = 40, SEED = 971;
  for (const cse of CASES) {
    test(`${cse.name}: CAT-subfactor chain (moves zeroed) matches runMCMC (final BL bit-identical)`, async () => {
      const h0 = cse.hist();
      const base: TKF92Params = { sub: cse.rm(), indel: INDEL };
      const baseEqm = [...cse.rm().getEqmProbs()];
      const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
      const result = await runMCMC(h0, {
        seed: SEED, numIterations: N, params: base,
        moveWeights: { treeScale: 1, branchSlide: 1 },
        // CAT moves zeroed ⇒ only treeScale/branchSlide run; the CAT subfactor (class 0 = base π F81) scores.
        priorTerms: [catPoissonPrior(base, { reassignWeight: 0, alphaWeight: 0, profileWeight: 0 })],
        thinning: 1, burnIn: 0, logScaleBound: 0.1, skipSampledHistoriesStorage: true,
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        onProposal: (_a: any, _b: any, _i: number, mt: string, acc: boolean, _c: any, _d: any, logHR?: number) => { rec.push({ moveType: mt, logHR: logHR ?? -Infinity, accepted: acc }); },
      } as any);
      expect(rec.length).toBe(N);
      const catJson = JSON.stringify({
        z_map: [], profiles: [baseEqm], alpha_z: 1, rho: [], base_eqm: baseEqm,
        a_pi: 1, alpha_shape: 1, alpha_rate: 1, a_rho: 1, normalize: true,
        leaf_names: [...(h0.nodeName?.nodeToName.entries() ?? [])],
        aux_classes: 3, subsample: 1, profile_kappa: 500, rho_kappa: 500, slice_width: 1,
        w_reassign: 0, w_alpha: 0, w_profile: 0, w_rho: 0,
      });
      const { q, pi } = qFlatAndPi(base.sub);
      const out = JSON.parse(mod.engine_move_chain!(serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N, 1, 1, 0.1, 0, 0, 0, 0, 0, 0, 0, 0, 0.5, 0, 2, Infinity, Infinity, 0, 4, 1, 0, 0, 0, true, '', '', '', new Uint32Array(0), new Uint32Array(0), '', false, '', '', '', '', '', '', '', catJson, '', '', '', Infinity, false, 0, false, '', '', '')) as {
        trace: { move_type: number; log_hr: number; accepted: boolean }[];
        final_branch_lengths: [number, number, number][];
        final_cat: [[string, number][], number, number[], number, number[]] | null;
      };
      expect(out.trace.length).toBe(N);
      const mtName = (t: number) => (t === 0 ? 'treeScale' : t === 1 ? 'branchSlide' : 'termOperator');
      let maxHR = 0, mtMismatch = 0, accMismatch = 0;
      for (let i = 0; i < N; i++) {
        if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
        if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
        const ef = out.trace[i].log_hr === null ? -Infinity : out.trace[i].log_hr;
        if (ef !== rec[i].logHR) maxHR = Math.max(maxHR, Math.abs(ef - rec[i].logHR));
      }
      const tsFinalBL = [...result.finalHistory.tree]
        .map((bk) => { const [a, b] = parseBranch(bk); return [a, b, result.finalHistory.branchLength.get(bk)!] as [number, number, number]; })
        .sort((x, y) => (x[0] - y[0]) || (x[1] - y[1]));
      let maxBL = 0; for (let i = 0; i < tsFinalBL.length; i++) maxBL = Math.max(maxBL, Math.abs(out.final_branch_lengths[i][2] - tsFinalBL[i][2]));
      // eslint-disable-next-line no-console
      console.log(`[cat-B/1 ${cse.name}] N=${N} mtMis=${mtMismatch} accMis=${accMismatch} maxHRΔ=${maxHR.toExponential(2)} maxBLΔ=${maxBL.toExponential(2)} K=${out.final_cat?.[1]}`);
      expect(mtMismatch).toBe(0);
      expect(accMismatch).toBe(0);
      expect(maxHR).toBe(0);
      expect(maxBL).toBe(0);
      expect(out.final_cat).not.toBeNull();
      expect(out.final_cat![1]).toBe(1); // K=1 (no reassign ⇒ the single seeded class)
    });
  }
});

// ============================================================================
// §A0-CAT — SLICE 2: the Dirichlet-RW MH moves.  B/2: treeScale+branchSlide+profileSlide(80) (CAT-Poisson,
// reassign/α zeroed) == runMCMC {catPoissonPrior}; the single seeded class's profile slides.  B/3: CAT-GTR
// treeScale+branchSlide+profileSlide+rhoSlide(81) == runMCMC {catPoissonPrior(gtr:true)}; the shared ρ slides.
// ============================================================================
describe('P2 §A0-CAT-B/2 — CAT-Poisson profileSlide chain == real runMCMC', () => {
  const mod = getWasmModuleSync() as unknown as { engine_move_chain?: (...a: unknown[]) => string } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const N = 40, SEED = 613;
  for (const cse of CASES) {
    test(`${cse.name}: CAT profileSlide chain matches runMCMC (final profile + BL bit-identical)`, async () => {
      const h0 = cse.hist();
      const base: TKF92Params = { sub: cse.rm(), indel: INDEL };
      const baseEqm = [...cse.rm().getEqmProbs()];
      const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
      const result = await runMCMC(h0, {
        seed: SEED, numIterations: N, params: base,
        moveWeights: { treeScale: 1, branchSlide: 1 },
        priorTerms: [catPoissonPrior(base, { reassignWeight: 0, alphaWeight: 0, profileWeight: 1, profileKappa: 500 })],
        thinning: 1, burnIn: 0, logScaleBound: 0.1, skipSampledHistoriesStorage: true,
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        onProposal: (_a: any, _b: any, _i: number, mt: string, acc: boolean, _c: any, _d: any, logHR?: number) => { rec.push({ moveType: mt, logHR: logHR ?? -Infinity, accepted: acc }); },
      } as any);
      expect(rec.length).toBe(N);
      const catJson = JSON.stringify({
        z_map: [], profiles: [baseEqm], alpha_z: 1, rho: [], base_eqm: baseEqm,
        a_pi: 1, alpha_shape: 1, alpha_rate: 1, a_rho: 1, normalize: true,
        leaf_names: [...(h0.nodeName?.nodeToName.entries() ?? [])],
        aux_classes: 3, subsample: 1, profile_kappa: 500, rho_kappa: 500, slice_width: 1,
        w_reassign: 0, w_alpha: 0, w_profile: 1, w_rho: 0,
      });
      const { q, pi } = qFlatAndPi(base.sub);
      const out = JSON.parse(mod.engine_move_chain!(serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N, 1, 1, 0.1, 0, 0, 0, 0, 0, 0, 0, 0, 0.5, 0, 2, Infinity, Infinity, 0, 4, 1, 0, 0, 0, true, '', '', '', new Uint32Array(0), new Uint32Array(0), '', false, '', '', '', '', '', '', '', catJson, '', '', '', Infinity, false, 0, false, '', '', '')) as {
        trace: { move_type: number; log_hr: number; accepted: boolean }[];
        final_branch_lengths: [number, number, number][];
        final_cat: [[string, number][], number, number[], number, number[]] | null;
      };
      const mtName = (t: number) => (t === 0 ? 'treeScale' : t === 1 ? 'branchSlide' : 'termOperator');
      let maxHR = 0, mtMismatch = 0, accMismatch = 0, n80 = 0;
      for (let i = 0; i < N; i++) {
        if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
        if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
        const ef = out.trace[i].log_hr === null ? -Infinity : out.trace[i].log_hr;
        if (ef !== rec[i].logHR) maxHR = Math.max(maxHR, Math.abs(ef - rec[i].logHR));
        if (out.trace[i].move_type === 80) n80++;
      }
      const tsProfiles = readCatProfiles(result.finalExtra);
      const engProfiles = out.final_cat![2];
      let maxProf = 0; for (let k = 0; k < engProfiles.length; k++) maxProf = Math.max(maxProf, Math.abs(engProfiles[k] - tsProfiles.flat()[k]));
      const tsFinalBL = [...result.finalHistory.tree]
        .map((bk) => { const [a, b] = parseBranch(bk); return [a, b, result.finalHistory.branchLength.get(bk)!] as [number, number, number]; })
        .sort((x, y) => (x[0] - y[0]) || (x[1] - y[1]));
      let maxBL = 0; for (let i = 0; i < tsFinalBL.length; i++) maxBL = Math.max(maxBL, Math.abs(out.final_branch_lengths[i][2] - tsFinalBL[i][2]));
      const profMoved = engProfiles.reduce((s, v, k) => s + Math.abs(v - [...baseEqm][k % baseEqm.length]), 0);
      // eslint-disable-next-line no-console
      console.log(`[cat-B/2 ${cse.name}] N=${N} profile=${n80} mtMis=${mtMismatch} accMis=${accMismatch} maxHRΔ=${maxHR.toExponential(2)} maxProfΔ=${maxProf.toExponential(2)} maxBLΔ=${maxBL.toExponential(2)}`);
      expect(mtMismatch).toBe(0);
      expect(accMismatch).toBe(0);
      expect(maxHR).toBe(0);
      expect(maxProf).toBe(0);
      expect(maxBL).toBe(0);
      expect(n80).toBeGreaterThan(0);
      expect(profMoved).toBeGreaterThan(1e-6); // the profile moved off base (non-vacuous)
    });
  }
});

// ============================================================================
// §A0 AUDIT-FIX — OVERRIDE owner + --sample-indel (the WRONG-FACTOR likelihood recompute).  The cross-family
// audit (2026-10-03) found the indel-slide arm (run_move codes 2/3/4) recomputed new_ll with a HARDCODED
// SubFactor::Folded{base q}, dropping the override owner's factor.  Correct for RESIDENT-generator owners
// (gtr/gy94/raser/mutsel — their Q is baked into the resident q/pi, so Folded IS their likelihood), but for
// an OVERRIDE owner (cat/cmixture/mutsel_sites/site_omega/branch_omega/branch_site_omega/partition — whose
// factor lives in a SubFactor:: variant via sub_factor_core) it recomputes new_ll on the BASE generator ⇒
// ΔLL carries a spurious (base_logSub − owner_logSub) term (NATS), and on accept sets cur_ll:=new_ll,
// corrupting the carried likelihood.  Masked because the only owner×indel gate used RASER (resident).  An
// indel slide does NOT change the substitution factor ⇒ TS's override subOverride is unchanged ⇒ TS ΔLL =
// logIndel delta only.  Fix: the 3 shared Folded arms (indel 15043, tipDate 16359, dated-core 16922) dispatch
// through sub_factor_core (owner-agnostic: resident ⇒ Folded, byte-identical; override ⇒ the variant).
// CAT is the representative override owner here.  Expects maxHRΔ = 0.00e+0 (FAILS pre-fix, nats).
// ============================================================================
describe('§A0 audit-fix — CAT override owner + --sample-indel == runMCMC (wrong-factor recompute)', () => {
  const mod = getWasmModuleSync() as unknown as { engine_move_chain?: (...a: unknown[]) => string } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const N = 120, SEED = 71717, H = 1;
  for (const cse of CASES) {
    test(`${cse.name}: CAT + indel chain (treeScale+branchSlide+reassign+profile+alpha+indel κ/rate/r) matches runMCMC`, async () => {
      const h0 = cse.hist();
      const base: TKF92Params = { sub: cse.rm(), indel: INDEL };
      const baseEqm = [...cse.rm().getEqmProbs()];
      const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
      const result = await runMCMC(h0, {
        seed: SEED, numIterations: N, params: base,
        moveWeights: { treeScale: 1, branchSlide: 1 },
        // CLI order: indel param term BEFORE the substitution OWNER (catPoisson).
        priorTerms: [
          indelRatesPrior({ init: { lambda: INDEL.lambda, mu: INDEL.mu, r: INDEL.r }, lambdaPriorRate: H }),
          catPoissonPrior(base, { reassignWeight: 1, alphaWeight: 1, profileWeight: 1, profileKappa: 500 }),
        ],
        thinning: 1, burnIn: 0, logScaleBound: 0.1, skipSampledHistoriesStorage: true,
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        onProposal: (_a: any, _b: any, _i: number, mt: string, acc: boolean, _c: any, _d: any, logHR?: number) => { rec.push({ moveType: mt, logHR: logHR ?? -Infinity, accepted: acc }); },
      } as any);
      expect(rec.length).toBe(N);
      const catJson = JSON.stringify({
        z_map: [], profiles: [baseEqm], alpha_z: 1, rho: [], base_eqm: baseEqm,
        a_pi: 1, alpha_shape: 1, alpha_rate: 1, a_rho: 1, normalize: true,
        leaf_names: [...(h0.nodeName?.nodeToName.entries() ?? [])],
        aux_classes: 3, subsample: 1, profile_kappa: 500, rho_kappa: 500, slice_width: 1,
        w_reassign: 1, w_alpha: 1, w_profile: 1, w_rho: 0,
      });
      const { q, pi } = qFlatAndPi(base.sub);
      // args: wts=1,wbs=1,bound=0.1,blPrior=0,indelH=H,wKappa=wRate=wR=1 (indel sampling ON) + catJson.
      const out = JSON.parse(mod.engine_move_chain!(serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N, 1, 1, 0.1, 0, H, 1, 1, 1, 0, 0, 0, 0.5, 0, 2, Infinity, Infinity, 0, 4, 1, 0, 0, 0, true, '', '', '', new Uint32Array(0), new Uint32Array(0), '', false, '', '', '', '', '', '', '', catJson, '', '', '', Infinity, false, 0, false, '', '', '')) as {
        trace: { move_type: number; log_hr: number; accepted: boolean }[];
        final_branch_lengths: [number, number, number][];
        final_cat: [[string, number][], number, number[], number, number[]] | null;
        final_indel_rates: [number, number, number];
      };
      const mtName = (t: number) => (t === 0 ? 'treeScale' : t === 1 ? 'branchSlide' : 'termOperator');
      let maxHR = 0, mtMismatch = 0, accMismatch = 0, nIndel = 0, nCat = 0;
      for (let i = 0; i < N; i++) {
        if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
        if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
        const ef = out.trace[i].log_hr === null ? -Infinity : out.trace[i].log_hr;
        if (Number.isFinite(ef) && Number.isFinite(rec[i].logHR)) maxHR = Math.max(maxHR, Math.abs(ef - rec[i].logHR));
        else if (Number.isFinite(ef) !== Number.isFinite(rec[i].logHR)) accMismatch++;
        const mt = out.trace[i].move_type;
        if (mt >= 2 && mt <= 4) nIndel++; else if (mt === 78 || mt === 79 || mt === 80) nCat++;
      }
      const tsRates = result.finalExtra.get('indel.rates')!.value as number[];
      const maxIndel = Math.max(Math.abs(out.final_indel_rates[0] - tsRates[0]), Math.abs(out.final_indel_rates[1] - tsRates[1]), Math.abs(out.final_indel_rates[2] - tsRates[2]));
      const tsFinalBL = [...result.finalHistory.tree].map((bk) => { const [a, b] = parseBranch(bk); return [a, b, result.finalHistory.branchLength.get(bk)!] as [number, number, number]; }).sort((x, y) => (x[0] - y[0]) || (x[1] - y[1]));
      let maxBL = 0; for (let i = 0; i < tsFinalBL.length; i++) maxBL = Math.max(maxBL, Math.abs(out.final_branch_lengths[i][2] - tsFinalBL[i][2]));
      // eslint-disable-next-line no-console
      console.log(`[cat+indel ${cse.name}] N=${N} indel=${nIndel} cat=${nCat} mtMis=${mtMismatch} accMis=${accMismatch} maxHRΔ=${maxHR.toExponential(2)} maxIndelΔ=${maxIndel.toExponential(2)} maxBLΔ=${maxBL.toExponential(2)}`);
      expect(mtMismatch).toBe(0);
      expect(accMismatch).toBe(0);
      expect(maxHR).toBe(0);       // the wrong-factor bug: nats on every indel slide (pre-fix)
      expect(maxIndel).toBe(0);
      expect(maxBL).toBe(0);
      expect(nIndel).toBeGreaterThan(0); expect(nCat).toBeGreaterThan(0);
    });
  }
});

// §A0 AUDIT-FIX — OVERRIDE owner (CAT) + Mode-2 dated chain (the dated-arm half of the wrong-factor bug,
// run_move sites 16359 tipDate / 16922 dated-core).  A dated move CHANGES the derived branch lengths, so the
// override owner's logSub must be recomputed via sub_factor_core on the NEW bl — the hardcoded Folded{base q}
// scored the BASE generator.  CAT is fixed-alignment (align/topology off) but Mode-2 dated STATE moves
// (nodeHeight/timesScaling/upDown) are allowed.  CLI order: owner(catPoisson) before tree-prior(coalescent)
// before clock.  Expects 0.00e+0 (FAILS pre-fix, nats on every dated move).
describe('§A0 audit-fix — CAT override owner + Mode-2 (dated coalescent×strict-clock) == runMCMC (wrong-factor on derived-bl recompute)', () => {
  const mod = getWasmModuleSync() as unknown as { engine_move_chain?: (...a: unknown[]) => string } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const SEED = 92929, N = 120, NE0 = 1.0, M = 0.15, SIGMA = 0.6, D = 0.5, NE_RATE = 1.0, GAP = 0.3;
  function datedSlots(h: History): { root: number; times: Map<number, number>; rates: Map<import('../tree').BranchKey, number> } {
    const root = canonicalRoot(h.tree);
    const shared = Math.exp(M);
    const times = new Map<number, number>();
    const assign = (n: number): number => {
      const cached = times.get(n);
      if (cached !== undefined) return cached;
      if (degree(n, h.tree) <= 1) { times.set(n, 0); return 0; }
      let mx = 0;
      for (const c of Children(n, h.tree, root)) mx = Math.max(mx, assign(c));
      const t = mx + GAP; times.set(n, t); return t;
    };
    assign(root);
    for (const n of GetTreeNodes(h.tree)) if (!times.has(n)) times.set(n, 0);
    const rates = new Map([...h.tree].map(bk => [bk, shared] as const));
    return { root, times, rates };
  }
  for (const cse of CASES) {
    test(`${cse.name}: CAT + dated chain (nodeHeight/timesScaling/upDown + cat reassign/profile/alpha) matches runMCMC`, async () => {
      const h0 = cse.hist();
      const base: TKF92Params = { sub: cse.rm(), indel: INDEL };
      const baseEqm = [...cse.rm().getEqmProbs()];
      const { root, times, rates } = datedSlots(h0);
      const slots = new Map<string, StateSlot>([
        ['tree.nodeTimes', nodeTimesStateSlot(times)],
        ['tree.clockRates', clockRatesStateSlot(rates)],
        ['tree.root', rootStateSlot(root)],
        ['coalescent.Ne', { kind: 'RealArray', value: [NE0] }],
      ]);
      const moves: LogTargetTerm = {
        name: 'm2moves', stateSchema: [], requiredConstraints: {}, logProb: () => 0,
        operators: [nodeHeightSlideOp(), timesScalingOp({ logScaleBound: D }), upDownOp({ logScaleBound: D, strict: true })],
        sampleInitial: () => new Map<string, StateSlot>(),
      };
      const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
      const result = await runMCMC(h0, {
        seed: SEED, numIterations: N, params: base,
        betaPower: 1, bandWidth: Infinity, thinning: 1, burnIn: 0, skipSampledHistoriesStorage: true,
        moveWeights: {
          treeScale: 0, branchSlide: 0, alignSubtree: 0, alignBranch: 0, alignNode: 0, pruneGraft: 0,
          pruneGraftAlign: 0, nni: 0, nniAlign: 0, reattachMtm: 0, sliceBranch: 0, slideNode: 0,
        } as Record<string, number>,
        resumeExtra: slots,
        // CLI order: substitution OWNER (catPoisson) before the dated tree-prior (coalescent) + clock.
        priorTerms: [
          catPoissonPrior(base, { reassignWeight: 1, alphaWeight: 1, profileWeight: 1, profileKappa: 500 }),
          constantCoalescentTerm({ neHyperRate: NE_RATE }),
          strictClockTerm({ logMean: M, logSd: SIGMA }),
          moves,
        ],
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        onProposal: (_a: any, _b: any, _i: number, mt: string, acc: boolean, _c: any, _d: any, logHR?: number) => { rec.push({ moveType: mt, logHR: logHR ?? -Infinity, accepted: acc }); },
      } as any);
      expect(rec.length).toBe(N);
      const catJson = JSON.stringify({
        z_map: [], profiles: [baseEqm], alpha_z: 1, rho: [], base_eqm: baseEqm,
        a_pi: 1, alpha_shape: 1, alpha_rate: 1, a_rho: 1, normalize: true,
        leaf_names: [...(h0.nodeName?.nodeToName.entries() ?? [])],
        aux_classes: 3, subsample: 1, profile_kappa: 500, rho_kappa: 500, slice_width: 1,
        w_reassign: 1, w_alpha: 1, w_profile: 1, w_rho: 0,
      });
      const { q, pi } = qFlatAndPi(base.sub);
      const ntArr = [...times.entries()].map(([n, t]) => [n, t]);
      const crArr = [...rates.entries()].map(([bk, r]) => { const [lo, hi] = parseBranch(bk); return [lo, hi, r]; });
      const mode2Json = JSON.stringify({
        root, node_times: ntArr, clock_rates: crArr, ne: NE0, sample_ne: true, ne_hyper_rate: NE_RATE,
        clock_log_mean: M, clock_log_sd: SIGMA,
        w_node_height: 1, w_times_scaling: 1, w_root_height: 0, w_up_down: 1, w_ne_gibbs: 1,
        time_log_scale_bound: D, ud_log_scale_bound: D,
      });
      // Mode-2 (wts=wbs=0), no indel (indelH=0), catJson is the 8th plugin JSON, mode2Json set.
      const out = JSON.parse(mod.engine_move_chain!(serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N, 0, 0, 0.1, 0, 0, 0, 0, 0, 0, 0, 0, 0.5, 0, 2, Infinity, Infinity, 0, 4, 1, 0, 0, 0, true, '', '', '', new Uint32Array(0), new Uint32Array(0), mode2Json, false, '', '', '', '', '', '', '', catJson, '', '', '', Infinity, false, 0, false, '', '', '')) as {
        trace: { move_type: number; log_hr: number; accepted: boolean }[];
        final_branch_lengths: [number, number, number][];
        final_node_times: [number, number][] | null;
        final_clock_rates: [number, number, number][] | null;
        final_ne: number | null;
        final_cat: [[string, number][], number, number[], number, number[]] | null;
      };
      const mtName = (t: number) => (t === 0 ? 'treeScale' : t === 1 ? 'branchSlide' : 'termOperator');
      let maxHR = 0, mtMismatch = 0, accMismatch = 0, nCat = 0, nMode2 = 0;
      for (let i = 0; i < N; i++) {
        if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
        if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
        const ef = out.trace[i].log_hr === null ? -Infinity : out.trace[i].log_hr;
        if (Number.isFinite(ef) && Number.isFinite(rec[i].logHR)) maxHR = Math.max(maxHR, Math.abs(ef - rec[i].logHR));
        else if (Number.isFinite(ef) !== Number.isFinite(rec[i].logHR)) accMismatch++;
        const mt = out.trace[i].move_type;
        if (mt === 78 || mt === 79 || mt === 80) nCat++; else if (mt === 18 || mt === 19 || mt === 20 || mt === 22) nMode2++;
      }
      const tsNodeTimes = nodeTimesFromState(result.finalExtra)!;
      const tsClockRates = clockRatesFromState(result.finalExtra)!;
      const tsNe = (result.finalExtra.get('coalescent.Ne') as { value: number[] }).value[0];
      let ntMismatch = 0; for (const [n, t] of out.final_node_times!) if (tsNodeTimes.get(n) !== t) ntMismatch++;
      let crMismatch = 0; for (const [lo, hi, r] of out.final_clock_rates!) if (tsClockRates.get(makeBranchKey(lo, hi)) !== r) crMismatch++;
      const neMismatch = out.final_ne !== tsNe ? 1 : 0;
      const tsProfiles = readCatProfiles(result.finalExtra);
      const engProfiles = out.final_cat![2];
      let maxProf = 0; for (let k = 0; k < engProfiles.length; k++) maxProf = Math.max(maxProf, Math.abs(engProfiles[k] - tsProfiles.flat()[k]));
      let blMismatch = 0; for (const [lo, hi, len] of out.final_branch_lengths) if (result.finalHistory.branchLength.get(makeBranchKey(lo, hi)) !== len) blMismatch++;
      // eslint-disable-next-line no-console
      console.log(`[cat×Mode-2 ${cse.name}] N=${N} cat=${nCat} mode2=${nMode2} mtMis=${mtMismatch} accMis=${accMismatch} maxHRΔ=${maxHR.toExponential(2)} maxProfΔ=${maxProf.toExponential(2)} ntMis=${ntMismatch} crMis=${crMismatch} neMis=${neMismatch} blMis=${blMismatch}`);
      expect(mtMismatch).toBe(0);
      expect(accMismatch).toBe(0);
      expect(maxHR).toBe(0);        // dated move recomputes the CAT logSub (not base) on the new derived bl
      expect(ntMismatch).toBe(0);
      expect(crMismatch).toBe(0);
      expect(neMismatch).toBe(0);
      expect(maxProf).toBe(0);
      expect(blMismatch).toBe(0);
      expect(nCat).toBeGreaterThan(0); expect(nMode2).toBeGreaterThan(0);
    });
  }
});

describe('P2 §A0-CAT-B/3 — CAT-GTR profileSlide + rhoSlide chain == real runMCMC', () => {
  const mod = getWasmModuleSync() as unknown as { engine_move_chain?: (...a: unknown[]) => string } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const N = 40, SEED = 727;
  for (const cse of CASES) {
    test(`${cse.name}: CAT-GTR profile+rho slide chain matches runMCMC (final profile + ρ + BL bit-identical)`, async () => {
      const h0 = cse.hist();
      const base: TKF92Params = { sub: cse.rm(), indel: INDEL };
      const baseEqm = [...cse.rm().getEqmProbs()];
      const A = baseEqm.length;
      const nExch = (A * (A - 1)) / 2;
      const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
      const result = await runMCMC(h0, {
        seed: SEED, numIterations: N, params: base,
        moveWeights: { treeScale: 1, branchSlide: 1 },
        priorTerms: [catPoissonPrior(base, { gtr: true, reassignWeight: 0, alphaWeight: 0, profileWeight: 1, profileKappa: 500, rhoWeight: 1, rhoKappa: 500 })],
        thinning: 1, burnIn: 0, logScaleBound: 0.1, skipSampledHistoriesStorage: true,
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        onProposal: (_a: any, _b: any, _i: number, mt: string, acc: boolean, _c: any, _d: any, logHR?: number) => { rec.push({ moveType: mt, logHR: logHR ?? -Infinity, accepted: acc }); },
      } as any);
      expect(rec.length).toBe(N);
      const catJson = JSON.stringify({
        z_map: [], profiles: [baseEqm], alpha_z: 1, rho: new Array(nExch).fill(1), base_eqm: baseEqm,
        a_pi: 1, alpha_shape: 1, alpha_rate: 1, a_rho: 1, normalize: true,
        leaf_names: [...(h0.nodeName?.nodeToName.entries() ?? [])],
        aux_classes: 3, subsample: 1, profile_kappa: 500, rho_kappa: 500, slice_width: 1,
        w_reassign: 0, w_alpha: 0, w_profile: 1, w_rho: 1,
      });
      const { q, pi } = qFlatAndPi(base.sub);
      const out = JSON.parse(mod.engine_move_chain!(serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N, 1, 1, 0.1, 0, 0, 0, 0, 0, 0, 0, 0, 0.5, 0, 2, Infinity, Infinity, 0, 4, 1, 0, 0, 0, true, '', '', '', new Uint32Array(0), new Uint32Array(0), '', false, '', '', '', '', '', '', '', catJson, '', '', '', Infinity, false, 0, false, '', '', '')) as {
        trace: { move_type: number; log_hr: number; accepted: boolean }[];
        final_branch_lengths: [number, number, number][];
        final_cat: [[string, number][], number, number[], number, number[]] | null;
      };
      const mtName = (t: number) => (t === 0 ? 'treeScale' : t === 1 ? 'branchSlide' : 'termOperator');
      let maxHR = 0, mtMismatch = 0, accMismatch = 0, n80 = 0, n81 = 0;
      for (let i = 0; i < N; i++) {
        if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
        if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
        const ef = out.trace[i].log_hr === null ? -Infinity : out.trace[i].log_hr;
        if (ef !== rec[i].logHR) maxHR = Math.max(maxHR, Math.abs(ef - rec[i].logHR));
        if (out.trace[i].move_type === 80) n80++; else if (out.trace[i].move_type === 81) n81++;
      }
      const tsProfiles = readCatProfiles(result.finalExtra).flat();
      const engProfiles = out.final_cat![2];
      let maxProf = 0; for (let k = 0; k < engProfiles.length; k++) maxProf = Math.max(maxProf, Math.abs(engProfiles[k] - tsProfiles[k]));
      const tsRho = (result.finalExtra.get(CAT_RHO_SLOT)!.value as number[]);
      const engRho = out.final_cat![4];
      let maxRho = 0; for (let k = 0; k < engRho.length; k++) maxRho = Math.max(maxRho, Math.abs(engRho[k] - tsRho[k]));
      const tsFinalBL = [...result.finalHistory.tree]
        .map((bk) => { const [a, b] = parseBranch(bk); return [a, b, result.finalHistory.branchLength.get(bk)!] as [number, number, number]; })
        .sort((x, y) => (x[0] - y[0]) || (x[1] - y[1]));
      let maxBL = 0; for (let i = 0; i < tsFinalBL.length; i++) maxBL = Math.max(maxBL, Math.abs(out.final_branch_lengths[i][2] - tsFinalBL[i][2]));
      const rhoMoved = engRho.reduce((s, v) => s + Math.abs(v - 1 / nExch), 0);
      // eslint-disable-next-line no-console
      console.log(`[cat-B/3 ${cse.name}] N=${N} profile=${n80} rho=${n81} mtMis=${mtMismatch} accMis=${accMismatch} maxHRΔ=${maxHR.toExponential(2)} maxProfΔ=${maxProf.toExponential(2)} maxRhoΔ=${maxRho.toExponential(2)} maxBLΔ=${maxBL.toExponential(2)}`);
      expect(mtMismatch).toBe(0);
      expect(accMismatch).toBe(0);
      expect(maxHR).toBe(0);
      expect(maxProf).toBe(0);
      expect(maxRho).toBe(0);
      expect(maxBL).toBe(0);
      expect(n80).toBeGreaterThan(0); expect(n81).toBeGreaterThan(0);
      expect(rhoMoved).toBeGreaterThan(1e-6); // ρ moved off uniform (non-vacuous)
    });
  }
});

// ============================================================================
// §A0-CAT — SLICE 3: the α_c concentration slice sampler (Neal 2003 stepping-out+shrink).  B/4:
// treeScale+branchSlide+alphaZSlice(79) (reassign/profile zeroed) == runMCMC {catPoissonPrior}; α moves off 1.
// ============================================================================
describe('P2 §A0-CAT-B/4 — α_c slice-sampler chain == real runMCMC', () => {
  const mod = getWasmModuleSync() as unknown as { engine_move_chain?: (...a: unknown[]) => string } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const N = 40, SEED = 1201;
  for (const cse of CASES) {
    test(`${cse.name}: CAT α-slice chain matches runMCMC (final α + BL bit-identical)`, async () => {
      const h0 = cse.hist();
      const base: TKF92Params = { sub: cse.rm(), indel: INDEL };
      const baseEqm = [...cse.rm().getEqmProbs()];
      const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
      const result = await runMCMC(h0, {
        seed: SEED, numIterations: N, params: base,
        moveWeights: { treeScale: 1, branchSlide: 1 },
        priorTerms: [catPoissonPrior(base, { reassignWeight: 0, profileWeight: 0, alphaWeight: 1, alphaSliceWidth: 1 })],
        thinning: 1, burnIn: 0, logScaleBound: 0.1, skipSampledHistoriesStorage: true,
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        onProposal: (_a: any, _b: any, _i: number, mt: string, acc: boolean, _c: any, _d: any, logHR?: number) => { rec.push({ moveType: mt, logHR: logHR ?? -Infinity, accepted: acc }); },
      } as any);
      expect(rec.length).toBe(N);
      const catJson = JSON.stringify({
        z_map: [], profiles: [baseEqm], alpha_z: 1, rho: [], base_eqm: baseEqm,
        a_pi: 1, alpha_shape: 1, alpha_rate: 1, a_rho: 1, normalize: true,
        leaf_names: [...(h0.nodeName?.nodeToName.entries() ?? [])],
        aux_classes: 3, subsample: 1, profile_kappa: 500, rho_kappa: 500, slice_width: 1,
        w_reassign: 0, w_alpha: 1, w_profile: 0, w_rho: 0,
      });
      const { q, pi } = qFlatAndPi(base.sub);
      const out = JSON.parse(mod.engine_move_chain!(serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N, 1, 1, 0.1, 0, 0, 0, 0, 0, 0, 0, 0, 0.5, 0, 2, Infinity, Infinity, 0, 4, 1, 0, 0, 0, true, '', '', '', new Uint32Array(0), new Uint32Array(0), '', false, '', '', '', '', '', '', '', catJson, '', '', '', Infinity, false, 0, false, '', '', '')) as {
        trace: { move_type: number; log_hr: number; accepted: boolean }[];
        final_branch_lengths: [number, number, number][];
        final_cat: [[string, number][], number, number[], number, number[]] | null;
      };
      const mtName = (t: number) => (t === 0 ? 'treeScale' : t === 1 ? 'branchSlide' : 'termOperator');
      let maxHR = 0, mtMismatch = 0, accMismatch = 0, n79 = 0;
      for (let i = 0; i < N; i++) {
        if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
        if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
        const ef = out.trace[i].log_hr === null ? -Infinity : out.trace[i].log_hr;
        if (ef !== rec[i].logHR) maxHR = Math.max(maxHR, Math.abs(ef - rec[i].logHR));
        if (out.trace[i].move_type === 79) n79++;
      }
      const tsAlpha = (result.finalExtra.get(CAT_ALPHA_SLOT)!.value as number[])[0];
      const engAlpha = out.final_cat![3];
      const tsFinalBL = [...result.finalHistory.tree]
        .map((bk) => { const [a, b] = parseBranch(bk); return [a, b, result.finalHistory.branchLength.get(bk)!] as [number, number, number]; })
        .sort((x, y) => (x[0] - y[0]) || (x[1] - y[1]));
      let maxBL = 0; for (let i = 0; i < tsFinalBL.length; i++) maxBL = Math.max(maxBL, Math.abs(out.final_branch_lengths[i][2] - tsFinalBL[i][2]));
      // eslint-disable-next-line no-console
      console.log(`[cat-B/4 ${cse.name}] N=${N} alpha=${n79} mtMis=${mtMismatch} accMis=${accMismatch} maxHRΔ=${maxHR.toExponential(2)} αΔ=${Math.abs(engAlpha - tsAlpha).toExponential(2)} maxBLΔ=${maxBL.toExponential(2)} α=${engAlpha.toFixed(4)}`);
      expect(mtMismatch).toBe(0);
      expect(accMismatch).toBe(0);
      expect(maxHR).toBe(0);
      expect(Math.abs(engAlpha - tsAlpha)).toBe(0);
      expect(maxBL).toBe(0);
      expect(n79).toBeGreaterThan(0);
      expect(Math.abs(engAlpha - 1)).toBeGreaterThan(1e-6); // α moved off the initial 1 (non-vacuous)
    });
  }
});

// ============================================================================
// §A0-CAT — SLICE 4: the Neal Algorithm-8 growable DP reassignment (`cat.reassignGibbs`, code 78).  B/5:
// treeScale+branchSlide+reassignGibbs (α/profile zeroed) == runMCMC {catPoissonPrior} — K grows, the z-map
// + per-class profiles + contiguous relabel all bit-identical.  B/6: the FULL CAT chain (reassign+α+profile
// [+CAT-GTR rho]) == runMCMC — every CAT slot + BL bit-identical.
// ============================================================================
function catZMismatch(engZ: [string, number][], tsZ: Map<string, string>): number {
  const eng = new Map<string, number>(engZ);
  let mis = 0;
  for (const k of new Set<string>([...eng.keys(), ...tsZ.keys()])) {
    const ev = eng.has(k) ? eng.get(k)! : 0;
    const tv = tsZ.has(k) ? parseInt(tsZ.get(k)!, 10) : 0;
    if (ev !== tv) mis++;
  }
  return mis;
}

describe('P2 §A0-CAT-B/5 — Neal-Alg-8 reassignGibbs chain == real runMCMC', () => {
  const mod = getWasmModuleSync() as unknown as { engine_move_chain?: (...a: unknown[]) => string } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const N = 40, SEED = 1487;
  for (const cse of CASES) {
    test(`${cse.name}: CAT reassignGibbs chain matches runMCMC (final z-map + profiles + K + BL bit-identical)`, async () => {
      const h0 = cse.hist();
      const base: TKF92Params = { sub: cse.rm(), indel: INDEL };
      const baseEqm = [...cse.rm().getEqmProbs()];
      const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
      const result = await runMCMC(h0, {
        seed: SEED, numIterations: N, params: base,
        moveWeights: { treeScale: 1, branchSlide: 1 },
        priorTerms: [catPoissonPrior(base, { reassignWeight: 1, alphaWeight: 0, profileWeight: 0, auxClasses: 3, dirichletConc: 1, alphaZ: 1 })],
        thinning: 1, burnIn: 0, logScaleBound: 0.1, skipSampledHistoriesStorage: true,
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        onProposal: (_a: any, _b: any, _i: number, mt: string, acc: boolean, _c: any, _d: any, logHR?: number) => { rec.push({ moveType: mt, logHR: logHR ?? -Infinity, accepted: acc }); },
      } as any);
      expect(rec.length).toBe(N);
      const catJson = JSON.stringify({
        z_map: [], profiles: [baseEqm], alpha_z: 1, rho: [], base_eqm: baseEqm,
        a_pi: 1, alpha_shape: 1, alpha_rate: 1, a_rho: 1, normalize: true,
        leaf_names: [...(h0.nodeName?.nodeToName.entries() ?? [])],
        aux_classes: 3, subsample: 1, profile_kappa: 500, rho_kappa: 500, slice_width: 1,
        w_reassign: 1, w_alpha: 0, w_profile: 0, w_rho: 0,
      });
      const { q, pi } = qFlatAndPi(base.sub);
      const out = JSON.parse(mod.engine_move_chain!(serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N, 1, 1, 0.1, 0, 0, 0, 0, 0, 0, 0, 0, 0.5, 0, 2, Infinity, Infinity, 0, 4, 1, 0, 0, 0, true, '', '', '', new Uint32Array(0), new Uint32Array(0), '', false, '', '', '', '', '', '', '', catJson, '', '', '', Infinity, false, 0, false, '', '', '')) as {
        trace: { move_type: number; log_hr: number; accepted: boolean }[];
        final_branch_lengths: [number, number, number][];
        final_cat: [[string, number][], number, number[], number, number[]] | null;
      };
      const mtName = (t: number) => (t === 0 ? 'treeScale' : t === 1 ? 'branchSlide' : 'termOperator');
      let maxHR = 0, mtMismatch = 0, accMismatch = 0, n78 = 0;
      for (let i = 0; i < N; i++) {
        if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
        if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
        const ef = out.trace[i].log_hr === null ? -Infinity : out.trace[i].log_hr;
        if (ef !== rec[i].logHR) maxHR = Math.max(maxHR, Math.abs(ef - rec[i].logHR));
        if (out.trace[i].move_type === 78) n78++;
      }
      const tsZ = result.finalExtra.get(CAT_CLASS_SLOT)!.value as Map<string, string>;
      const zMis = catZMismatch(out.final_cat![0], tsZ);
      const tsProfiles = readCatProfiles(result.finalExtra).flat();
      const engProfiles = out.final_cat![2];
      let maxProf = 0; for (let k = 0; k < Math.max(engProfiles.length, tsProfiles.length); k++) maxProf = Math.max(maxProf, Math.abs((engProfiles[k] ?? 0) - (tsProfiles[k] ?? 0)));
      const engK = out.final_cat![1], tsK = readCatProfiles(result.finalExtra).length;
      const tsFinalBL = [...result.finalHistory.tree]
        .map((bk) => { const [a, b] = parseBranch(bk); return [a, b, result.finalHistory.branchLength.get(bk)!] as [number, number, number]; })
        .sort((x, y) => (x[0] - y[0]) || (x[1] - y[1]));
      let maxBL = 0; for (let i = 0; i < tsFinalBL.length; i++) maxBL = Math.max(maxBL, Math.abs(out.final_branch_lengths[i][2] - tsFinalBL[i][2]));
      // eslint-disable-next-line no-console
      console.log(`[cat-B/5 ${cse.name}] N=${N} reassign=${n78} mtMis=${mtMismatch} accMis=${accMismatch} maxHRΔ=${maxHR.toExponential(2)} zMis=${zMis} maxProfΔ=${maxProf.toExponential(2)} K(eng/ts)=${engK}/${tsK} maxBLΔ=${maxBL.toExponential(2)}`);
      expect(mtMismatch).toBe(0);
      expect(accMismatch).toBe(0);
      expect(maxHR).toBe(0);
      expect(zMis).toBe(0);
      expect(engK).toBe(tsK);
      expect(maxProf).toBe(0);
      expect(maxBL).toBe(0);
      expect(n78).toBeGreaterThan(0);
      expect(engK).toBeGreaterThan(1); // the DP grew K>1 (non-vacuous)
    });
  }
});

describe('P2 §A0-CAT-B/6 — FULL CAT chain (reassign+α+profile) == real runMCMC', () => {
  const mod = getWasmModuleSync() as unknown as { engine_move_chain?: (...a: unknown[]) => string } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const N = 50, SEED = 1613;
  for (const cse of CASES) {
    test(`${cse.name}: full CAT chain matches runMCMC (z-map + profiles + K + α + BL bit-identical)`, async () => {
      const h0 = cse.hist();
      const base: TKF92Params = { sub: cse.rm(), indel: INDEL };
      const baseEqm = [...cse.rm().getEqmProbs()];
      const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
      const result = await runMCMC(h0, {
        seed: SEED, numIterations: N, params: base,
        moveWeights: { treeScale: 1, branchSlide: 1 },
        priorTerms: [catPoissonPrior(base, { reassignWeight: 1, alphaWeight: 1, profileWeight: 1, auxClasses: 3, dirichletConc: 1, alphaZ: 1, profileKappa: 500, alphaSliceWidth: 1 })],
        thinning: 1, burnIn: 0, logScaleBound: 0.1, skipSampledHistoriesStorage: true,
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        onProposal: (_a: any, _b: any, _i: number, mt: string, acc: boolean, _c: any, _d: any, logHR?: number) => { rec.push({ moveType: mt, logHR: logHR ?? -Infinity, accepted: acc }); },
      } as any);
      expect(rec.length).toBe(N);
      const catJson = JSON.stringify({
        z_map: [], profiles: [baseEqm], alpha_z: 1, rho: [], base_eqm: baseEqm,
        a_pi: 1, alpha_shape: 1, alpha_rate: 1, a_rho: 1, normalize: true,
        leaf_names: [...(h0.nodeName?.nodeToName.entries() ?? [])],
        aux_classes: 3, subsample: 1, profile_kappa: 500, rho_kappa: 500, slice_width: 1,
        w_reassign: 1, w_alpha: 1, w_profile: 1, w_rho: 0,
      });
      const { q, pi } = qFlatAndPi(base.sub);
      const out = JSON.parse(mod.engine_move_chain!(serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N, 1, 1, 0.1, 0, 0, 0, 0, 0, 0, 0, 0, 0.5, 0, 2, Infinity, Infinity, 0, 4, 1, 0, 0, 0, true, '', '', '', new Uint32Array(0), new Uint32Array(0), '', false, '', '', '', '', '', '', '', catJson, '', '', '', Infinity, false, 0, false, '', '', '')) as {
        trace: { move_type: number; log_hr: number; accepted: boolean }[];
        final_branch_lengths: [number, number, number][];
        final_cat: [[string, number][], number, number[], number, number[]] | null;
      };
      const mtName = (t: number) => (t === 0 ? 'treeScale' : t === 1 ? 'branchSlide' : 'termOperator');
      let maxHR = 0, mtMismatch = 0, accMismatch = 0, n78 = 0, n79 = 0, n80 = 0;
      for (let i = 0; i < N; i++) {
        if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
        if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
        const ef = out.trace[i].log_hr === null ? -Infinity : out.trace[i].log_hr;
        if (ef !== rec[i].logHR) maxHR = Math.max(maxHR, Math.abs(ef - rec[i].logHR));
        const mt = out.trace[i].move_type;
        if (mt === 78) n78++; else if (mt === 79) n79++; else if (mt === 80) n80++;
      }
      const tsZ = result.finalExtra.get(CAT_CLASS_SLOT)!.value as Map<string, string>;
      const zMis = catZMismatch(out.final_cat![0], tsZ);
      const tsProfiles = readCatProfiles(result.finalExtra).flat();
      const engProfiles = out.final_cat![2];
      let maxProf = 0; for (let k = 0; k < Math.max(engProfiles.length, tsProfiles.length); k++) maxProf = Math.max(maxProf, Math.abs((engProfiles[k] ?? 0) - (tsProfiles[k] ?? 0)));
      const engK = out.final_cat![1], tsK = readCatProfiles(result.finalExtra).length;
      const tsAlpha = (result.finalExtra.get(CAT_ALPHA_SLOT)!.value as number[])[0];
      const engAlpha = out.final_cat![3];
      const tsFinalBL = [...result.finalHistory.tree]
        .map((bk) => { const [a, b] = parseBranch(bk); return [a, b, result.finalHistory.branchLength.get(bk)!] as [number, number, number]; })
        .sort((x, y) => (x[0] - y[0]) || (x[1] - y[1]));
      let maxBL = 0; for (let i = 0; i < tsFinalBL.length; i++) maxBL = Math.max(maxBL, Math.abs(out.final_branch_lengths[i][2] - tsFinalBL[i][2]));
      // eslint-disable-next-line no-console
      console.log(`[cat-B/6 ${cse.name}] N=${N} reassign=${n78} α=${n79} profile=${n80} mtMis=${mtMismatch} accMis=${accMismatch} maxHRΔ=${maxHR.toExponential(2)} zMis=${zMis} maxProfΔ=${maxProf.toExponential(2)} K=${engK}/${tsK} αΔ=${Math.abs(engAlpha - tsAlpha).toExponential(2)} maxBLΔ=${maxBL.toExponential(2)}`);
      expect(mtMismatch).toBe(0);
      expect(accMismatch).toBe(0);
      expect(maxHR).toBe(0);
      expect(zMis).toBe(0);
      expect(engK).toBe(tsK);
      expect(maxProf).toBe(0);
      expect(Math.abs(engAlpha - tsAlpha)).toBe(0);
      expect(maxBL).toBe(0);
      expect(n78).toBeGreaterThan(0); expect(n79).toBeGreaterThan(0); expect(n80).toBeGreaterThan(0);
    });
  }
});

// ============================================================================
// §A0-CAT-B/7 — CAT-GTR FULL chain (reassign+α+profile+rho) == real runMCMC (adversarial-review note 1:
// exercises cat_reassign_sweep under CAT-GTR — the build_cat_class_q(Some(rho)) aux/candidate Q-builds — which
// B/5 (CAT-Poisson reassign) and B/3 (CAT-GTR slides only) did not jointly cover).
// ============================================================================
describe('P2 §A0-CAT-B/7 — CAT-GTR full chain (reassign+α+profile+rho) == real runMCMC', () => {
  const mod = getWasmModuleSync() as unknown as { engine_move_chain?: (...a: unknown[]) => string } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const N = 50, SEED = 1901;
  for (const cse of CASES) {
    test(`${cse.name}: CAT-GTR full chain matches runMCMC (z-map + profiles + K + α + ρ + BL bit-identical)`, async () => {
      const h0 = cse.hist();
      const base: TKF92Params = { sub: cse.rm(), indel: INDEL };
      const baseEqm = [...cse.rm().getEqmProbs()];
      const A = baseEqm.length;
      const nExch = (A * (A - 1)) / 2;
      const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
      const result = await runMCMC(h0, {
        seed: SEED, numIterations: N, params: base,
        moveWeights: { treeScale: 1, branchSlide: 1 },
        priorTerms: [catPoissonPrior(base, { gtr: true, reassignWeight: 1, alphaWeight: 1, profileWeight: 1, rhoWeight: 1, auxClasses: 3, dirichletConc: 1, alphaZ: 1, profileKappa: 500, rhoKappa: 500, alphaSliceWidth: 1 })],
        thinning: 1, burnIn: 0, logScaleBound: 0.1, skipSampledHistoriesStorage: true,
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        onProposal: (_a: any, _b: any, _i: number, mt: string, acc: boolean, _c: any, _d: any, logHR?: number) => { rec.push({ moveType: mt, logHR: logHR ?? -Infinity, accepted: acc }); },
      } as any);
      expect(rec.length).toBe(N);
      const catJson = JSON.stringify({
        z_map: [], profiles: [baseEqm], alpha_z: 1, rho: new Array(nExch).fill(1), base_eqm: baseEqm,
        a_pi: 1, alpha_shape: 1, alpha_rate: 1, a_rho: 1, normalize: true,
        leaf_names: [...(h0.nodeName?.nodeToName.entries() ?? [])],
        aux_classes: 3, subsample: 1, profile_kappa: 500, rho_kappa: 500, slice_width: 1,
        w_reassign: 1, w_alpha: 1, w_profile: 1, w_rho: 1,
      });
      const { q, pi } = qFlatAndPi(base.sub);
      const out = JSON.parse(mod.engine_move_chain!(serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N, 1, 1, 0.1, 0, 0, 0, 0, 0, 0, 0, 0, 0.5, 0, 2, Infinity, Infinity, 0, 4, 1, 0, 0, 0, true, '', '', '', new Uint32Array(0), new Uint32Array(0), '', false, '', '', '', '', '', '', '', catJson, '', '', '', Infinity, false, 0, false, '', '', '')) as {
        trace: { move_type: number; log_hr: number; accepted: boolean }[];
        final_branch_lengths: [number, number, number][];
        final_cat: [[string, number][], number, number[], number, number[]] | null;
      };
      const mtName = (t: number) => (t === 0 ? 'treeScale' : t === 1 ? 'branchSlide' : 'termOperator');
      let maxHR = 0, mtMismatch = 0, accMismatch = 0, n78 = 0, n79 = 0, n80 = 0, n81 = 0;
      for (let i = 0; i < N; i++) {
        if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
        if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
        const ef = out.trace[i].log_hr === null ? -Infinity : out.trace[i].log_hr;
        if (ef !== rec[i].logHR) maxHR = Math.max(maxHR, Math.abs(ef - rec[i].logHR));
        const mt = out.trace[i].move_type;
        if (mt === 78) n78++; else if (mt === 79) n79++; else if (mt === 80) n80++; else if (mt === 81) n81++;
      }
      const tsZ = result.finalExtra.get(CAT_CLASS_SLOT)!.value as Map<string, string>;
      const zMis = catZMismatch(out.final_cat![0], tsZ);
      const tsProfiles = readCatProfiles(result.finalExtra).flat();
      const engProfiles = out.final_cat![2];
      let maxProf = 0; for (let k = 0; k < Math.max(engProfiles.length, tsProfiles.length); k++) maxProf = Math.max(maxProf, Math.abs((engProfiles[k] ?? 0) - (tsProfiles[k] ?? 0)));
      const engK = out.final_cat![1], tsK = readCatProfiles(result.finalExtra).length;
      const tsAlpha = (result.finalExtra.get(CAT_ALPHA_SLOT)!.value as number[])[0];
      const engAlpha = out.final_cat![3];
      const tsRho = (result.finalExtra.get(CAT_RHO_SLOT)!.value as number[]);
      const engRho = out.final_cat![4];
      let maxRho = 0; for (let k = 0; k < Math.max(engRho.length, tsRho.length); k++) maxRho = Math.max(maxRho, Math.abs((engRho[k] ?? 0) - (tsRho[k] ?? 0)));
      const tsFinalBL = [...result.finalHistory.tree]
        .map((bk) => { const [a, b] = parseBranch(bk); return [a, b, result.finalHistory.branchLength.get(bk)!] as [number, number, number]; })
        .sort((x, y) => (x[0] - y[0]) || (x[1] - y[1]));
      let maxBL = 0; for (let i = 0; i < tsFinalBL.length; i++) maxBL = Math.max(maxBL, Math.abs(out.final_branch_lengths[i][2] - tsFinalBL[i][2]));
      // eslint-disable-next-line no-console
      console.log(`[cat-B/7 ${cse.name}] N=${N} reassign=${n78} α=${n79} profile=${n80} rho=${n81} mtMis=${mtMismatch} accMis=${accMismatch} maxHRΔ=${maxHR.toExponential(2)} zMis=${zMis} maxProfΔ=${maxProf.toExponential(2)} K=${engK}/${tsK} αΔ=${Math.abs(engAlpha - tsAlpha).toExponential(2)} maxRhoΔ=${maxRho.toExponential(2)} maxBLΔ=${maxBL.toExponential(2)}`);
      expect(mtMismatch).toBe(0);
      expect(accMismatch).toBe(0);
      expect(maxHR).toBe(0);
      expect(zMis).toBe(0);
      expect(engK).toBe(tsK);
      expect(maxProf).toBe(0);
      expect(Math.abs(engAlpha - tsAlpha)).toBe(0);
      expect(maxRho).toBe(0);
      expect(maxBL).toBe(0);
      expect(n78).toBeGreaterThan(0); expect(n79).toBeGreaterThan(0); expect(n80).toBeGreaterThan(0); expect(n81).toBeGreaterThan(0);
    });
  }
});

// ============================================================================
// §A0-Partitions — the GIVEN-label per-column category selector (`--partition`).  SLICE 1: the likelihood
// + prior + bl-move (the rate / freq / exch Dirichlet-RW slides land in slice 2).  A: engine_partition_logsub
// == TS partitionedLogSub, with the q=p (r=1) reduction == the base single-Q computeLogSub + a genuine q≠p
// mix.  B/1: a treeScale+branchSlide chain with the partition moves ZEROED == runMCMC {partitionRatePrior}.
// ============================================================================
describe('P2 §A0-Partitions-A — engine_partition_logsub == TS partitionedLogSub (given-label per-column)', () => {
  const mod = getWasmModuleSync() as unknown as {
    engine_partition_logsub?: (j: string, partitionJson: string) => number;
  } | null;
  if (!mod || typeof mod.engine_partition_logsub !== 'function') {
    test.skip('WASM engine_partition_logsub unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  for (const cse of CASES) {
    test(`${cse.name}: partitioned logSub bit-identical (q=p reduction == base computeLogSub + genuine q≠p mix)`, async () => {
      const h = cse.hist();
      const base: TKF92Params = { sub: cse.rm(), indel: INDEL };
      const ctx = buildClusterContext(h);
      const nCols = ctx.msa.length;
      const { labels } = parsePartition('codon', nCols);
      const K = Math.max(...labels) + 1;
      const p = categoryProportions(labels, K);
      const { q: baseQ, pi: basePi } = qFlatAndPi(base.sub);
      const mkJson = (qMass: number[]) => JSON.stringify({
        labels, p, q: qMass, unlinked: false, base_q: Array.from(baseQ), base_pi: Array.from(basePi),
        freqs: [], exch: [], delta: 1, a_freq: 1, a_exch: 1, normalize: true,
        rate_kappa: 500, freq_kappa: 300, exch_kappa: 300, w_rate: 0, w_freq: 0, w_exch: 0,
      });
      // q = p ⇒ every r_k = 1 ⇒ the partition likelihood reduces to the single base-Q computeLogSub.
      const engRed = mod.engine_partition_logsub!(serializeHistory(h), mkJson([...p]));
      const baseLogSub = computeLogSub(h, base.sub);
      expect(Math.abs(engRed - baseLogSub)).toBe(0);
      // genuine q ≠ p: perturb the rate mass EXTREMELY (r_0≈0.2, r_1≈5) so r_k ≠ 1 decisively moves the
      // likelihood, cross-checked against the TS subOverride via partitionRatePrior with the perturbed q.
      const qMix = p.map((pk, k) => pk * (k === 0 ? 0.2 : k === 1 ? 5 : 1));
      const zq = qMix.reduce((a, b) => a + b, 0);
      const qMixN = qMix.map((x) => x / zq);
      const engMix = mod.engine_partition_logsub!(serializeHistory(h), mkJson(qMixN));
      const term = partitionRatePrior(base, { labels });
      const ov = term.likelihoodFactorOverrides!.get('substitution-felsenstein')!;
      const extra = new Map<string, StateSlot>([[PARTITION_RATE_SLOT, { kind: 'RealArray', value: qMixN }]]);
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      const tsMix = await ov(h, {} as any, extra);
      // DIRECT TS rate-sensitivity probe (localises fixture-insensitivity vs an engine no-op): TS
      // partitionedLogSub at r=1 vs the perturbed r.
      const tsR1 = partitionedLogSub(h, base.sub, labels, new Array(K).fill(1));
      const tsRx = partitionedLogSub(h, base.sub, labels, relativeRatesFromMass(qMixN, p));
      // eslint-disable-next-line no-console
      console.log(`[partitions-A ${cse.name}] K=${K} redΔ=${Math.abs(engRed - baseLogSub).toExponential(2)} mixΔ=${Math.abs(engMix - tsMix).toExponential(2)} tsR1=${tsR1.toFixed(5)} tsRx=${tsRx.toFixed(5)}`);
      expect(Math.abs(engMix - tsMix)).toBe(0);
      expect(K).toBeGreaterThan(1);
      // The engine must track whatever TS's partitionedLogSub does (bit-identical both at r=1 and r≠1).
      expect(Math.abs(engRed - tsR1)).toBe(0);
      expect(Math.abs(engMix - tsRx)).toBe(0);
    });
  }
});

describe('P2 §A0-Partitions-B/1 — treeScale+branchSlide chain (partition moves OFF) == real runMCMC', () => {
  const mod = getWasmModuleSync() as unknown as { engine_move_chain?: (...a: unknown[]) => string } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const N = 40, SEED = 2203;
  for (const cse of CASES) {
    test(`${cse.name}: partition-subfactor chain (rate slide zeroed) matches runMCMC (final BL + q bit-identical)`, async () => {
      const h0 = cse.hist();
      const base: TKF92Params = { sub: cse.rm(), indel: INDEL };
      const ctx = buildClusterContext(h0);
      const { labels } = parsePartition('codon', ctx.msa.length);
      const K = Math.max(...labels) + 1;
      const p = categoryProportions(labels, K);
      const { q: baseQ, pi: basePi } = qFlatAndPi(base.sub);
      const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
      const result = await runMCMC(h0, {
        seed: SEED, numIterations: N, params: base,
        moveWeights: { treeScale: 1, branchSlide: 1 },
        priorTerms: [partitionRatePrior(base, { labels, weight: 0 })], // rate slide zeroed
        thinning: 1, burnIn: 0, logScaleBound: 0.1, skipSampledHistoriesStorage: true,
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        onProposal: (_a: any, _b: any, _i: number, mt: string, acc: boolean, _c: any, _d: any, logHR?: number) => { rec.push({ moveType: mt, logHR: logHR ?? -Infinity, accepted: acc }); },
      } as any);
      expect(rec.length).toBe(N);
      const partJson = JSON.stringify({
        labels, p, q: [...p], unlinked: false, base_q: Array.from(baseQ), base_pi: Array.from(basePi),
        freqs: [], exch: [], delta: 1, a_freq: 1, a_exch: 1, normalize: true,
        rate_kappa: 500, freq_kappa: 300, exch_kappa: 300, w_rate: 0, w_freq: 0, w_exch: 0,
      });
      const out = JSON.parse(mod.engine_move_chain!(serializeHistory(h0), baseQ, basePi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N, 1, 1, 0.1, 0, 0, 0, 0, 0, 0, 0, 0, 0.5, 0, 2, Infinity, Infinity, 0, 4, 1, 0, 0, 0, true, '', '', '', new Uint32Array(0), new Uint32Array(0), '', false, '', '', '', '', '', '', '', '', partJson, '', '', Infinity, false, 0, false, '', '', '')) as {
        trace: { move_type: number; log_hr: number; accepted: boolean }[];
        final_branch_lengths: [number, number, number][];
        final_partition: [number[], number[], number[]] | null;
      };
      const mtName = (t: number) => (t === 0 ? 'treeScale' : t === 1 ? 'branchSlide' : 'termOperator');
      let maxHR = 0, mtMismatch = 0, accMismatch = 0;
      for (let i = 0; i < N; i++) {
        if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
        if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
        const ef = out.trace[i].log_hr === null ? -Infinity : out.trace[i].log_hr;
        if (ef !== rec[i].logHR) maxHR = Math.max(maxHR, Math.abs(ef - rec[i].logHR));
      }
      const tsFinalBL = [...result.finalHistory.tree]
        .map((bk) => { const [a, b] = parseBranch(bk); return [a, b, result.finalHistory.branchLength.get(bk)!] as [number, number, number]; })
        .sort((x, y) => (x[0] - y[0]) || (x[1] - y[1]));
      let maxBL = 0; for (let i = 0; i < tsFinalBL.length; i++) maxBL = Math.max(maxBL, Math.abs(out.final_branch_lengths[i][2] - tsFinalBL[i][2]));
      // eslint-disable-next-line no-console
      console.log(`[partitions-B/1 ${cse.name}] N=${N} K=${K} mtMis=${mtMismatch} accMis=${accMismatch} maxHRΔ=${maxHR.toExponential(2)} maxBLΔ=${maxBL.toExponential(2)}`);
      expect(mtMismatch).toBe(0);
      expect(accMismatch).toBe(0);
      expect(maxHR).toBe(0);
      expect(maxBL).toBe(0);
      expect(out.final_partition).not.toBeNull();
    });
  }
});

// §A0-Partitions-A2 — NON-VACUITY: a rate-SENSITIVE ungapped DNA fixture (the gapped CASES fixtures are
// rate-insensitive under codon partition).  Asserts the engine applies the per-category rate (differs from
// the base r=1 likelihood by >1e-6) AND matches TS partitionedLogSub bit-for-bit — so the gate cannot pass
// a no-op engine.  rates [0.3,0.6,2.4] mirror the proven-sensitive TS partition-rate.test.ts:137.
describe('P2 §A0-Partitions-A2 — rate-sensitive fixture: engine applies per-category rate == TS (non-vacuous)', () => {
  const mod = getWasmModuleSync() as unknown as {
    engine_partition_logsub?: (j: string, partitionJson: string) => number;
  } | null;
  if (!mod || typeof mod.engine_partition_logsub !== 'function') {
    test.skip('WASM engine_partition_logsub unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  test('ungapped DNA (9 cols, codon partition): r≠1 differs from base AND engine == TS', async () => {
    // Internal-node `*` placeholder rows (P/Q/R) make parseTreeAndMSA build a PROPERLY-ALIGNED multi-leaf
    // history (all nodes span the same 9 columns) — without them each column is single-leaf (likelihood=π_x,
    // rate-independent), which is why the gapped CASES fixtures are rate-insensitive.  Pattern from dnaHistory().
    const h = parseTreeAndMSA('((A:0.4,B:0.5)P:0.3,(C:0.6,D:0.2)Q:0.35)R;', new Map([
      ['A', 'ACGTACGTA'], ['B', 'ACATTCGAA'], ['C', 'AGGTACGTC'], ['D', 'ACGTTCGTA'],
      ['P', '*********'], ['Q', '*********'], ['R', '*********'],
    ]), ['A', 'C', 'G', 'T']).history;
    const base: TKF92Params = { sub: dnaGtr(), indel: INDEL };
    const ctx = buildClusterContext(h);
    const nCols = ctx.msa.length;
    const { labels } = parsePartition('codon', nCols);
    const K = Math.max(...labels) + 1;
    const p = categoryProportions(labels, K);
    const { q: baseQ, pi: basePi } = qFlatAndPi(base.sub);
    const rates = [0.3, 0.6, 2.4].slice(0, K);
    while (rates.length < K) rates.push(1);
    // engine q = r·p (so engine rates = q/p = r); TS gets r directly.
    const q = rates.map((r, k) => r * p[k]);
    const partJson = JSON.stringify({
      labels, p, q, unlinked: false, base_q: Array.from(baseQ), base_pi: Array.from(basePi),
      freqs: [], exch: [], delta: 1, a_freq: 1, a_exch: 1, normalize: true,
      rate_kappa: 500, freq_kappa: 300, exch_kappa: 300, w_rate: 0, w_freq: 0, w_exch: 0,
    });
    const engR = mod.engine_partition_logsub!(serializeHistory(h), partJson);
    const tsR = partitionedLogSub(h, base.sub, labels, rates);
    const baseLogSub = computeLogSub(h, base.sub);
    // eslint-disable-next-line no-console
    console.log(`[partitions-A2] nCols=${nCols} K=${K} base=${baseLogSub.toFixed(6)} tsR=${tsR.toFixed(6)} engR=${engR.toFixed(6)} rate-vs-base-Δ=${Math.abs(tsR - baseLogSub).toExponential(3)} eng-ts-Δ=${Math.abs(engR - tsR).toExponential(3)}`);
    expect(Math.abs(engR - tsR)).toBe(0);                       // engine == TS bit-for-bit under r≠1
    expect(Math.abs(tsR - baseLogSub)).toBeGreaterThan(1e-6);   // the rate GENUINELY moves the likelihood (non-vacuous)
    expect(Math.abs(engR - baseLogSub)).toBeGreaterThan(1e-6);  // ⇒ the engine is NOT a rate no-op
  });
});

// ============================================================================
// §A0-Partitions — SLICE 2: the Dirichlet-RW slides.  B/2: treeScale+branchSlide+rateSlide(82) (linked-rate)
// == runMCMC {partitionRatePrior}; q moves.  B/3: unlinked-GTR full chain (rate+freq+exch slides 82/83/84) ==
// runMCMC {partitionRatePrior(unlinked-gtr)}; q + per-category π/ρ move.  Uses a RATE-SENSITIVE ungapped
// fixture (internal `*` rows) so the slides explore a non-flat landscape.
// ============================================================================
function partRateSensitiveHistory() {
  // 4-taxon ungapped DNA with internal-node `*` rows ⇒ a properly-aligned multi-leaf (rate-sensitive) history.
  return parseTreeAndMSA('((A:0.4,B:0.5)P:0.3,(C:0.6,D:0.2)Q:0.35)R;', new Map([
    ['A', 'ACGTACGTAACGT'], ['B', 'ACATTCGAACAGT'], ['C', 'AGGTACGTCACGA'], ['D', 'ACGTTCGTAACGT'],
    ['P', '*************'], ['Q', '*************'], ['R', '*************'],
  ]), ['A', 'C', 'G', 'T']).history;
}

describe('P2 §A0-Partitions-B/2 — linked-rate rateSlide chain == real runMCMC', () => {
  const mod = getWasmModuleSync() as unknown as { engine_move_chain?: (...a: unknown[]) => string } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const N = 40, SEED = 3301;
  test('ungapped DNA (rate-sensitive): rateSlide chain matches runMCMC (final q + BL bit-identical, q moves)', async () => {
    const h0 = partRateSensitiveHistory();
    const base: TKF92Params = { sub: dnaGtr(), indel: INDEL };
    const ctx = buildClusterContext(h0);
    const { labels } = parsePartition('codon', ctx.msa.length);
    const K = Math.max(...labels) + 1;
    const p = categoryProportions(labels, K);
    const { q: baseQ, pi: basePi } = qFlatAndPi(base.sub);
    const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
    const result = await runMCMC(h0, {
      seed: SEED, numIterations: N, params: base,
      moveWeights: { treeScale: 1, branchSlide: 1 },
      priorTerms: [partitionRatePrior(base, { labels, weight: 1, proposalKappa: 200 })],
      thinning: 1, burnIn: 0, logScaleBound: 0.1, skipSampledHistoriesStorage: true,
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      onProposal: (_a: any, _b: any, _i: number, mt: string, acc: boolean, _c: any, _d: any, logHR?: number) => { rec.push({ moveType: mt, logHR: logHR ?? -Infinity, accepted: acc }); },
    } as any);
    const partJson = JSON.stringify({
      labels, p, q: [...p], unlinked: false, base_q: Array.from(baseQ), base_pi: Array.from(basePi),
      freqs: [], exch: [], delta: 1, a_freq: 1, a_exch: 1, normalize: true,
      rate_kappa: 200, freq_kappa: 300, exch_kappa: 300, w_rate: 1, w_freq: 0, w_exch: 0,
    });
    const out = JSON.parse(mod.engine_move_chain!(serializeHistory(h0), baseQ, basePi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N, 1, 1, 0.1, 0, 0, 0, 0, 0, 0, 0, 0, 0.5, 0, 2, Infinity, Infinity, 0, 4, 1, 0, 0, 0, true, '', '', '', new Uint32Array(0), new Uint32Array(0), '', false, '', '', '', '', '', '', '', '', partJson, '', '', Infinity, false, 0, false, '', '', '')) as {
      trace: { move_type: number; log_hr: number; accepted: boolean }[];
      final_branch_lengths: [number, number, number][];
      final_partition: [number[], number[], number[]] | null;
    };
    const mtName = (t: number) => (t === 0 ? 'treeScale' : t === 1 ? 'branchSlide' : 'termOperator');
    let maxHR = 0, mtMis = 0, accMis = 0, n82 = 0;
    for (let i = 0; i < N; i++) {
      if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMis++;
      if (out.trace[i].accepted !== rec[i].accepted) accMis++;
      const ef = out.trace[i].log_hr === null ? -Infinity : out.trace[i].log_hr;
      if (ef !== rec[i].logHR) maxHR = Math.max(maxHR, Math.abs(ef - rec[i].logHR));
      if (out.trace[i].move_type === 82) n82++;
    }
    const tsQ = result.finalExtra.get(PARTITION_RATE_SLOT)!.value as number[];
    const engQ = out.final_partition![0];
    let maxQ = 0; for (let k = 0; k < K; k++) maxQ = Math.max(maxQ, Math.abs(engQ[k] - tsQ[k]));
    const tsBL = [...result.finalHistory.tree].map((bk) => { const [a, b] = parseBranch(bk); return [a, b, result.finalHistory.branchLength.get(bk)!] as [number, number, number]; }).sort((x, y) => (x[0] - y[0]) || (x[1] - y[1]));
    let maxBL = 0; for (let i = 0; i < tsBL.length; i++) maxBL = Math.max(maxBL, Math.abs(out.final_branch_lengths[i][2] - tsBL[i][2]));
    const qMoved = engQ.reduce((s, v, k) => s + Math.abs(v - p[k]), 0);
    // eslint-disable-next-line no-console
    console.log(`[partitions-B/2] N=${N} K=${K} rate=${n82} mtMis=${mtMis} accMis=${accMis} maxHRΔ=${maxHR.toExponential(2)} maxQΔ=${maxQ.toExponential(2)} maxBLΔ=${maxBL.toExponential(2)} qMoved=${qMoved.toExponential(2)}`);
    expect(mtMis).toBe(0); expect(accMis).toBe(0); expect(maxHR).toBe(0); expect(maxQ).toBe(0); expect(maxBL).toBe(0);
    expect(n82).toBeGreaterThan(0); expect(qMoved).toBeGreaterThan(1e-6);
  });
});

describe('P2 §A0-Partitions-B/3 — unlinked-GTR full chain (rate+freq+exch) == real runMCMC', () => {
  const mod = getWasmModuleSync() as unknown as { engine_move_chain?: (...a: unknown[]) => string } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const N = 50, SEED = 3407;
  test('ungapped DNA (rate-sensitive): unlinked-GTR chain matches runMCMC (final q + π_k + ρ_k + BL bit-identical)', async () => {
    const h0 = partRateSensitiveHistory();
    const base: TKF92Params = { sub: dnaGtr(), indel: INDEL };
    const ctx = buildClusterContext(h0);
    const { labels } = parsePartition('codon', ctx.msa.length);
    const K = Math.max(...labels) + 1;
    const p = categoryProportions(labels, K);
    const A = base.sub.getRepresentativeDense().getSize();
    const { q: baseQ, pi: basePi } = qFlatAndPi(base.sub);
    const seed = gtrParamsFromRateMatrix(base.sub);
    const seedFreqs = Array.from({ length: K }, () => [...seed.frequencies]);
    const seedExch = Array.from({ length: K }, () => [...seed.exchangeabilities]);
    const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
    const result = await runMCMC(h0, {
      seed: SEED, numIterations: N, params: base,
      moveWeights: { treeScale: 1, branchSlide: 1 },
      priorTerms: [partitionRatePrior(base, { labels, model: 'unlinked-gtr', weight: 1, proposalKappa: 200, freqWeight: 1, exchWeight: 1, freqKappa: 200, exchKappa: 200 })],
      thinning: 1, burnIn: 0, logScaleBound: 0.1, skipSampledHistoriesStorage: true,
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      onProposal: (_a: any, _b: any, _i: number, mt: string, acc: boolean, _c: any, _d: any, logHR?: number) => { rec.push({ moveType: mt, logHR: logHR ?? -Infinity, accepted: acc }); },
    } as any);
    const partJson = JSON.stringify({
      labels, p, q: [...p], unlinked: true, base_q: Array.from(baseQ), base_pi: Array.from(basePi),
      freqs: seedFreqs, exch: seedExch, delta: 1, a_freq: 1, a_exch: 1, normalize: true,
      rate_kappa: 200, freq_kappa: 200, exch_kappa: 200, w_rate: 1, w_freq: 1, w_exch: 1,
    });
    const out = JSON.parse(mod.engine_move_chain!(serializeHistory(h0), baseQ, basePi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N, 1, 1, 0.1, 0, 0, 0, 0, 0, 0, 0, 0, 0.5, 0, 2, Infinity, Infinity, 0, 4, 1, 0, 0, 0, true, '', '', '', new Uint32Array(0), new Uint32Array(0), '', false, '', '', '', '', '', '', '', '', partJson, '', '', Infinity, false, 0, false, '', '', '')) as {
      trace: { move_type: number; log_hr: number; accepted: boolean }[];
      final_branch_lengths: [number, number, number][];
      final_partition: [number[], number[], number[]] | null;
    };
    const mtName = (t: number) => (t === 0 ? 'treeScale' : t === 1 ? 'branchSlide' : 'termOperator');
    let maxHR = 0, mtMis = 0, accMis = 0, n82 = 0, n83 = 0, n84 = 0;
    for (let i = 0; i < N; i++) {
      if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMis++;
      if (out.trace[i].accepted !== rec[i].accepted) accMis++;
      const ef = out.trace[i].log_hr === null ? -Infinity : out.trace[i].log_hr;
      if (ef !== rec[i].logHR) maxHR = Math.max(maxHR, Math.abs(ef - rec[i].logHR));
      const mt = out.trace[i].move_type;
      if (mt === 82) n82++; else if (mt === 83) n83++; else if (mt === 84) n84++;
    }
    const tsQ = result.finalExtra.get(PARTITION_RATE_SLOT)!.value as number[];
    const engQ = out.final_partition![0];
    let maxQ = 0; for (let k = 0; k < K; k++) maxQ = Math.max(maxQ, Math.abs(engQ[k] - tsQ[k]));
    const tsF = (result.finalExtra.get(PARTITION_FREQ_SLOT)!.value as number[]).slice(2); // drop [K,A] header
    const tsE = (result.finalExtra.get(PARTITION_EXCH_SLOT)!.value as number[]).slice(2);
    const engF = out.final_partition![1], engE = out.final_partition![2];
    let maxF = 0; for (let i = 0; i < Math.max(engF.length, tsF.length); i++) maxF = Math.max(maxF, Math.abs((engF[i] ?? 0) - (tsF[i] ?? 0)));
    let maxE = 0; for (let i = 0; i < Math.max(engE.length, tsE.length); i++) maxE = Math.max(maxE, Math.abs((engE[i] ?? 0) - (tsE[i] ?? 0)));
    const tsBL = [...result.finalHistory.tree].map((bk) => { const [a, b] = parseBranch(bk); return [a, b, result.finalHistory.branchLength.get(bk)!] as [number, number, number]; }).sort((x, y) => (x[0] - y[0]) || (x[1] - y[1]));
    let maxBL = 0; for (let i = 0; i < tsBL.length; i++) maxBL = Math.max(maxBL, Math.abs(out.final_branch_lengths[i][2] - tsBL[i][2]));
    void A;
    // eslint-disable-next-line no-console
    console.log(`[partitions-B/3] N=${N} K=${K} rate=${n82} freq=${n83} exch=${n84} mtMis=${mtMis} accMis=${accMis} maxHRΔ=${maxHR.toExponential(2)} maxQΔ=${maxQ.toExponential(2)} maxFΔ=${maxF.toExponential(2)} maxEΔ=${maxE.toExponential(2)} maxBLΔ=${maxBL.toExponential(2)}`);
    expect(mtMis).toBe(0); expect(accMis).toBe(0); expect(maxHR).toBe(0);
    expect(maxQ).toBe(0); expect(maxF).toBe(0); expect(maxE).toBe(0); expect(maxBL).toBe(0);
    expect(n82).toBeGreaterThan(0); expect(n83).toBeGreaterThan(0); expect(n84).toBeGreaterThan(0);
  });
});

// §A0-Partitions-A3 — standalone UNLINKED-GTR value gate (adversarial-review note 1: unlinked-gtr's
// partitionedUnlinkedLogSub / per-category build_gtr_q was only chain-gated in B/3).  Distinct per-category
// (π_k, ρ_k) + r≠1 ⇒ engine_partition_logsub(unlinked) == TS partitionedUnlinkedLogSub, bit-for-bit, AND the
// per-category GTR genuinely moves the likelihood off the shared-base.
describe('P2 §A0-Partitions-A3 — unlinked-GTR value gate: engine == TS partitionedUnlinkedLogSub (non-vacuous)', () => {
  const mod = getWasmModuleSync() as unknown as {
    engine_partition_logsub?: (j: string, partitionJson: string) => number;
  } | null;
  if (!mod || typeof mod.engine_partition_logsub !== 'function') {
    test.skip('WASM engine_partition_logsub unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  test('ungapped DNA: distinct per-category (π_k,ρ_k) + r≠1 — engine == TS AND ≠ shared-base', () => {
    const h = partRateSensitiveHistory();
    const base: TKF92Params = { sub: dnaGtr(), indel: INDEL };
    const ctx = buildClusterContext(h);
    const { labels } = parsePartition('codon', ctx.msa.length);
    const K = Math.max(...labels) + 1;
    const p = categoryProportions(labels, K);
    const A = base.sub.getRepresentativeDense().getSize();
    const nExch = (A * (A - 1)) / 2;
    const { q: baseQ, pi: basePi } = qFlatAndPi(base.sub);
    // Distinct per-category freqs/exch (each renormalised to a simplex) so Q_k genuinely differ.
    const norm = (v: number[]) => { const s = v.reduce((a, b) => a + b, 0); return v.map((x) => x / s); };
    const freqs = Array.from({ length: K }, (_, k) => norm(Array.from({ length: A }, (_, a) => 1 + 0.4 * Math.sin(a + 2 * k + 1))));
    const exch = Array.from({ length: K }, (_, k) => norm(Array.from({ length: nExch }, (_, e) => 1 + 0.5 * Math.cos(e + 3 * k + 1))));
    const rates = [0.5, 1.5, 1.0].slice(0, K);
    while (rates.length < K) rates.push(1);
    const q = rates.map((r, k) => r * p[k]);
    const partJson = JSON.stringify({
      labels, p, q, unlinked: true, base_q: Array.from(baseQ), base_pi: Array.from(basePi),
      freqs, exch, delta: 1, a_freq: 1, a_exch: 1, normalize: true,
      rate_kappa: 200, freq_kappa: 200, exch_kappa: 200, w_rate: 1, w_freq: 1, w_exch: 1,
    });
    const eng = mod.engine_partition_logsub!(serializeHistory(h), partJson);
    const ts = partitionedUnlinkedLogSub(h, base.sub, labels, rates, freqs, exch);
    const baseLogSub = computeLogSub(h, base.sub);
    // eslint-disable-next-line no-console
    console.log(`[partitions-A3] K=${K} eng=${eng.toFixed(6)} ts=${ts.toFixed(6)} eng-ts-Δ=${Math.abs(eng - ts).toExponential(3)} vs-base-Δ=${Math.abs(ts - baseLogSub).toExponential(3)}`);
    expect(Math.abs(eng - ts)).toBe(0);                          // engine == TS unlinked-GTR override bit-for-bit
    expect(Math.abs(ts - baseLogSub)).toBeGreaterThan(1e-6);     // per-category GTR genuinely moves it (non-vacuous)
  });
});

// ============================================================================
// §A0-CMixture — the immutable site-class PROFILE mixture (LG+C, `--sample-cmixture`) port.  SLICE 1: the
// profile-mixture likelihood (per-class Q_c=ρ·π^c, per-class π^c root) + prior + bl-move; the 3 block-Gibbs
// moves land in slice 2.  A: engine_cmixture_logsub == TS computeLogSub(folded blocky), with the C=1 reduction
// == base GTR computeLogSub + a genuine C≥2 mix.  B/1: a treeScale+branchSlide chain (moves OFF) == runMCMC.
// ============================================================================
function cmixMkJson(weights: number[], freqs: number[][], exch: number[], A: number, normalize: boolean): string {
  return JSON.stringify({
    weights, frequencies: freqs, exchangeabilities: exch, normalize, a: A,
    alpha_w: 1, a_pi: 1, a_rho: 1, b_rho: 1,
    w_weight: 0, w_profile: 0, w_exch: 0, profile_k: 4, profile_s: 80, exch_k: 8,
  });
}

describe('P2 §A0-CMixture-A — engine_cmixture_logsub == TS computeLogSub(profile blocky)', () => {
  const mod = getWasmModuleSync() as unknown as {
    engine_cmixture_logsub?: (j: string, cmixtureJson: string) => number;
  } | null;
  if (!mod || typeof mod.engine_cmixture_logsub !== 'function') {
    test.skip('WASM engine_cmixture_logsub unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  for (const cse of CASES) {
    test(`${cse.name}: profile-mixture logSub bit-identical (C=1 == base GTR + genuine C≥2 mix)`, () => {
      const h = cse.hist();
      const dense = cse.rm();
      const A = dense.getSize();
      const nExch = (A * (A - 1)) / 2;
      const { exchangeabilities: baseExch, frequencies: baseFreq } = gtrParamsFromRateMatrix(dense);
      const norm = (v: number[]) => { const s = v.reduce((a, b) => a + b, 0); return v.map((x) => x / s); };
      // C=1 reduction: one class at base freq ⇒ the blocky is a single GTR(baseExch, baseFreq).
      const eng1 = mod.engine_cmixture_logsub!(serializeHistory(h), cmixMkJson([1], [[...baseFreq]], baseExch, A, true));
      const blocky1 = mixtureRateMatrixFromSlots([1], [...baseFreq], baseExch, dense, true);
      const ts1 = computeLogSub(h, blocky1);
      expect(Math.abs(eng1 - ts1)).toBe(0);
      // genuine 2-class mix: distinct per-class freqs (renormalised), shared base exch, weights [0.6,0.4].
      const f0 = norm(baseFreq.map((p, i) => p * (1 + 0.3 * Math.sin(i + 1))));
      const f1 = norm(baseFreq.map((p, i) => p * (1 + 0.3 * Math.cos(i + 2))));
      const wts = [0.6, 0.4];
      const engMix = mod.engine_cmixture_logsub!(serializeHistory(h), cmixMkJson(wts, [f0, f1], baseExch, A, true));
      const blockyMix = mixtureRateMatrixFromSlots(wts, [...f0, ...f1], baseExch, dense, true);
      const tsMix = computeLogSub(h, blockyMix);
      // eslint-disable-next-line no-console
      console.log(`[cmixture-A ${cse.name}] A=${A} nExch=${nExch} C1Δ=${Math.abs(eng1 - ts1).toExponential(2)} mixΔ=${Math.abs(engMix - tsMix).toExponential(2)} eng1=${eng1.toFixed(5)} engMix=${engMix.toFixed(5)}`);
      expect(Math.abs(engMix - tsMix)).toBe(0);
      expect(Math.abs(engMix - eng1)).toBeGreaterThan(1e-6); // the profile mixture genuinely differs (non-vacuous)
    });
  }
});

describe('P2 §A0-CMixture-B/1 — treeScale+branchSlide chain (C-mixture moves OFF) == real runMCMC', () => {
  const mod = getWasmModuleSync() as unknown as { engine_move_chain?: (...a: unknown[]) => string } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const N = 40, SEED = 4201;
  for (const cse of CASES) {
    test(`${cse.name}: C-mixture-subfactor chain (block-Gibbs zeroed) matches runMCMC (final BL bit-identical)`, async () => {
      const h0 = cse.hist();
      const dense = cse.rm();
      const A = dense.getSize();
      const { exchangeabilities: baseExch, frequencies: baseFreq } = gtrParamsFromRateMatrix(dense);
      const norm = (v: number[]) => { const s = v.reduce((a, b) => a + b, 0); return v.map((x) => x / s); };
      const f0 = norm(baseFreq.map((p, i) => p * (1 + 0.3 * Math.sin(i + 1))));
      const f1 = norm(baseFreq.map((p, i) => p * (1 + 0.3 * Math.cos(i + 2))));
      const wts = [0.6, 0.4];
      const blocky = mixtureRateMatrixFromSlots(wts, [...f0, ...f1], baseExch, dense, true);
      const base: TKF92Params = { sub: blocky, indel: INDEL };
      const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
      const result = await runMCMC(h0, {
        seed: SEED, numIterations: N, params: base,
        moveWeights: { treeScale: 1, branchSlide: 1 },
        priorTerms: [cMixtureBlockGibbsPrior(base, { weightWeights: 0, weightProfiles: 0, weightExch: 0 })],
        thinning: 1, burnIn: 0, logScaleBound: 0.1, skipSampledHistoriesStorage: true,
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        onProposal: (_a: any, _b: any, _i: number, mt: string, acc: boolean, _c: any, _d: any, logHR?: number) => { rec.push({ moveType: mt, logHR: logHR ?? -Infinity, accepted: acc }); },
      } as any);
      const cmixJson = cmixMkJson(wts, [f0, f1], baseExch, A, true);
      // The engine's q/pi are unused under SubFactor::CMixture (fall to the input); pass the base GTR's.
      const { q, pi } = qFlatAndPi(dense);
      const out = JSON.parse(mod.engine_move_chain!(serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N, 1, 1, 0.1, 0, 0, 0, 0, 0, 0, 0, 0, 0.5, 0, 2, Infinity, Infinity, 0, 4, 1, 0, 0, 0, true, '', '', '', new Uint32Array(0), new Uint32Array(0), '', false, '', '', '', '', '', '', '', '', '', cmixJson, '', Infinity, false, 0, false, '', '', '')) as {
        trace: { move_type: number; log_hr: number; accepted: boolean }[];
        final_branch_lengths: [number, number, number][];
        final_cmixture: [number[], number[], number[]] | null;
      };
      const mtName = (t: number) => (t === 0 ? 'treeScale' : t === 1 ? 'branchSlide' : 'termOperator');
      let maxHR = 0, mtMis = 0, accMis = 0;
      for (let i = 0; i < N; i++) {
        if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMis++;
        if (out.trace[i].accepted !== rec[i].accepted) accMis++;
        const ef = out.trace[i].log_hr === null ? -Infinity : out.trace[i].log_hr;
        if (ef !== rec[i].logHR) maxHR = Math.max(maxHR, Math.abs(ef - rec[i].logHR));
      }
      const tsBL = [...result.finalHistory.tree].map((bk) => { const [a, b] = parseBranch(bk); return [a, b, result.finalHistory.branchLength.get(bk)!] as [number, number, number]; }).sort((x, y) => (x[0] - y[0]) || (x[1] - y[1]));
      let maxBL = 0; for (let i = 0; i < tsBL.length; i++) maxBL = Math.max(maxBL, Math.abs(out.final_branch_lengths[i][2] - tsBL[i][2]));
      // eslint-disable-next-line no-console
      console.log(`[cmixture-B/1 ${cse.name}] N=${N} mtMis=${mtMis} accMis=${accMis} maxHRΔ=${maxHR.toExponential(2)} maxBLΔ=${maxBL.toExponential(2)}`);
      expect(mtMis).toBe(0); expect(accMis).toBe(0); expect(maxHR).toBe(0); expect(maxBL).toBe(0);
      expect(out.final_cmixture).not.toBeNull();
    });
  }
});

// The 1-ULP mixProfileGibbs residual was eliminated by routing TS `symEig` through the engine's WASM
// nalgebra eigensolve (the last unshared eigensolve; mirrors the reversible-exp fix) — maxHRΔ == 0.00e+0.
// See doc/findings/rust-port-cmixture-estep-eigensolve-1ulp-2026-09-30.md.
describe('P2 §A0-CMixture-B/2 — the 3 block-Gibbs moves (weightGibbs+profileGibbs+exchGibbs) == real runMCMC', () => {
  const mod = getWasmModuleSync() as unknown as { engine_move_chain?: (...a: unknown[]) => string } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const N = 120, SEED = 4287; // N>99 ⇒ the profile K/S + exch K adaptation fires at iter 99
  const PROFILE_K = 4, PROFILE_S = 80, EXCH_K = 8, A_PI = 1.3, A_RHO = 1.1, B_RHO = 0.9, ALPHA_W = 1.2;
  for (const cse of CASES) {
    test(`${cse.name}: C-mixture weight+profile+exch block-Gibbs chain matches runMCMC (final w/π^c/ρ bit-identical)`, async () => {
      const h0 = cse.hist();
      const dense = cse.rm();
      const A = dense.getSize();
      const nExch = (A * (A - 1)) / 2;
      const { exchangeabilities: baseExch, frequencies: baseFreq } = gtrParamsFromRateMatrix(dense);
      const norm = (v: number[]) => { const s = v.reduce((a, b) => a + b, 0); return v.map((x) => x / s); };
      const f0 = norm(baseFreq.map((p, i) => p * (1 + 0.3 * Math.sin(i + 1))));
      const f1 = norm(baseFreq.map((p, i) => p * (1 + 0.3 * Math.cos(i + 2))));
      const wts = [0.6, 0.4];
      const blocky = mixtureRateMatrixFromSlots(wts, [...f0, ...f1], baseExch, dense, true);
      const base: TKF92Params = { sub: blocky, indel: INDEL };
      const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
      const result = await runMCMC(h0, {
        seed: SEED, numIterations: N, params: base,
        moveWeights: { treeScale: 1, branchSlide: 1 },
        priorTerms: [cMixtureBlockGibbsPrior(base, {
          init: { weights: wts, frequencies: [...f0, ...f1], exchangeabilities: baseExch },
          normalize: true, alphaW: ALPHA_W, aPi: A_PI, aRho: A_RHO, bRho: B_RHO,
          weightWeights: 1, weightProfiles: 1, weightExch: 1,
          profileBlockSize: PROFILE_K, profileConc: PROFILE_S, exchBlockSize: EXCH_K,
        })],
        thinning: 1, burnIn: 0, logScaleBound: 0.1, skipSampledHistoriesStorage: true,
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        onProposal: (_a: any, _b: any, _i: number, mt: string, acc: boolean, _c: any, _d: any, logHR?: number) => { rec.push({ moveType: mt, logHR: logHR ?? -Infinity, accepted: acc }); },
      } as any);
      expect(rec.length).toBe(N);
      const cmixJson = JSON.stringify({
        weights: wts, frequencies: [f0, f1], exchangeabilities: baseExch, normalize: true, a: A,
        alpha_w: ALPHA_W, a_pi: A_PI, a_rho: A_RHO, b_rho: B_RHO,
        w_weight: 1, w_profile: 1, w_exch: 1, profile_k: PROFILE_K, profile_s: PROFILE_S, exch_k: EXCH_K,
      });
      const { q, pi } = qFlatAndPi(dense);
      const out = JSON.parse(mod.engine_move_chain!(serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N, 1, 1, 0.1, 0, 0, 0, 0, 0, 0, 0, 0, 0.5, 0, 2, Infinity, Infinity, 0, 4, 1, 0, 0, 0, true, '', '', '', new Uint32Array(0), new Uint32Array(0), '', false, '', '', '', '', '', '', '', '', '', cmixJson, '', Infinity, false, 0, false, '', '', '')) as {
        trace: { move_type: number; log_hr: number; accepted: boolean }[];
        final_branch_lengths: [number, number, number][];
        final_cmixture: [number[], number[], number[]] | null;
      };
      expect(out.trace.length).toBe(N);
      const mtName = (t: number) => (t === 0 ? 'treeScale' : t === 1 ? 'branchSlide' : 'termOperator');
      let maxHR = 0, mtMis = 0, accMis = 0, nTerm = 0, nAcc = 0, argI = -1, argMt = -1, argEf = 0, argTs = 0;
      for (let i = 0; i < N; i++) {
        if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMis++;
        if (out.trace[i].accepted !== rec[i].accepted) accMis++;
        const ef = out.trace[i].log_hr === null ? -Infinity : out.trace[i].log_hr;
        const d = Math.abs(ef - rec[i].logHR);
        if (d > maxHR) { maxHR = d; argI = i; argMt = out.trace[i].move_type; argEf = ef; argTs = rec[i].logHR; }
        if (out.trace[i].move_type >= 85) nTerm++;
        if (out.trace[i].accepted) nAcc++;
      }
      // eslint-disable-next-line no-console
      console.log(`[cmixture-B/2 DIAG ${cse.name}] argmax: iter=${argI} mt=${argMt} eng=${argEf} ts=${argTs} Δ=${(argEf - argTs).toExponential(3)}`);
      const tsW = result.finalExtra.get('mix.weights')!.value as number[];
      const tsF = result.finalExtra.get('mix.frequencies')!.value as number[];
      const tsE = result.finalExtra.get('mix.exchangeabilities')!.value as number[];
      const [engW, engF, engE] = out.final_cmixture!;
      let maxW = 0, maxF = 0, maxE = 0;
      for (let i = 0; i < tsW.length; i++) maxW = Math.max(maxW, Math.abs(engW[i] - tsW[i]));
      for (let i = 0; i < tsF.length; i++) maxF = Math.max(maxF, Math.abs(engF[i] - tsF[i]));
      for (let i = 0; i < tsE.length; i++) maxE = Math.max(maxE, Math.abs(engE[i] - tsE[i]));
      const tsBL = [...result.finalHistory.tree].map((bk) => { const [a, b] = parseBranch(bk); return [a, b, result.finalHistory.branchLength.get(bk)!] as [number, number, number]; }).sort((x, y) => (x[0] - y[0]) || (x[1] - y[1]));
      let maxBL = 0; for (let i = 0; i < tsBL.length; i++) maxBL = Math.max(maxBL, Math.abs(out.final_branch_lengths[i][2] - tsBL[i][2]));
      // eslint-disable-next-line no-console
      console.log(`[cmixture-B/2 ${cse.name}] N=${N} nExch=${nExch} term=${nTerm} acc=${nAcc} mtMis=${mtMis} accMis=${accMis} maxHRΔ=${maxHR.toExponential(2)} maxWΔ=${maxW.toExponential(2)} maxFΔ=${maxF.toExponential(2)} maxEΔ=${maxE.toExponential(2)} maxBLΔ=${maxBL.toExponential(2)}`);
      expect(mtMis).toBe(0); expect(accMis).toBe(0); expect(maxHR).toBe(0);
      expect(maxW).toBe(0); expect(maxF).toBe(0); expect(maxE).toBe(0); expect(maxBL).toBe(0);
      expect(nTerm).toBeGreaterThan(0);
      // non-vacuous: all three groups moved off the fixed start.
      let movedW = 0, movedF = 0, movedE = 0;
      for (let i = 0; i < wts.length; i++) movedW += Math.abs(tsW[i] - wts[i]);
      const f01 = [...f0, ...f1]; for (let i = 0; i < f01.length; i++) movedF += Math.abs(tsF[i] - f01[i]);
      for (let i = 0; i < baseExch.length; i++) movedE += Math.abs(tsE[i] - baseExch[i]);
      expect(movedW + movedF + movedE).toBeGreaterThan(1e-6);
    });
  }
});

// Guards the eigensolve-unification fix: the engine Holmes-Rubin E-step (`ti` + `classMass`) == TS
// `holmesRubinMixtureEStep` BIT-IDENTICALLY over random per-class π, now that both route through the same
// nalgebra eigensolve.  See doc/findings/rust-port-cmixture-estep-eigensolve-1ulp-2026-09-30.md.
describe('P2 §A0-CMixture-DIAG — per-class-π E-step (engine holmes_rubin_mixture_estep) == TS over random π', () => {
  const mod = getWasmModuleSync() as unknown as { engine_cmixture_estep_diag?: (j: string, c: string) => string } | null;
  if (!mod || typeof mod.engine_cmixture_estep_diag !== 'function') {
    test.skip('WASM engine_cmixture_estep_diag unavailable', () => {});
    return;
  }
  for (const cse of CASES) {
    test(`${cse.name}: E-step ti+classMass bit-identical over 30 random 2-class π`, () => {
      const h = cse.hist();
      const dense = cse.rm();
      const A = dense.getSize();
      const { exchangeabilities: baseExch, frequencies: baseFreq } = gtrParamsFromRateMatrix(dense);
      const norm = (v: number[]) => { const s = v.reduce((a, b) => a + b, 0); return v.map((x) => x / s); };
      let worstTi = 0, worstMass = 0, worstSeed = -1, divergeCount = 0;
      // A simple LCG so the draws are reproducible without pulling the chain rng.
      let st = 123456789 >>> 0;
      const rnd = () => { st = (1103515245 * st + 12345) >>> 0; return st / 4294967296; };
      for (let s = 0; s < 30; s++) {
        const f0 = norm(baseFreq.map((p) => p * (0.5 + rnd())));
        const f1 = norm(baseFreq.map((p) => p * (0.5 + rnd())));
        const wts = [0.3 + 0.4 * rnd(), 0]; wts[1] = 1 - wts[0];
        const blocky = mixtureRateMatrixFromSlots(wts, [...f0, ...f1], baseExch, dense, true);
        const st2 = holmesRubinMixtureEStep(h, blocky);
        const tsTi: number[] = []; for (const pc of st2.perClass) for (const t of pc.Ti) tsTi.push(t);
        const tsMass = st2.classMass;
        const cmixJson = JSON.stringify({ weights: wts, frequencies: [f0, f1], exchangeabilities: baseExch, normalize: true, a: A, alpha_w: 1, a_pi: 1, a_rho: 1, b_rho: 1, w_weight: 0, w_profile: 0, w_exch: 0, profile_k: 4, profile_s: 80, exch_k: 8 });
        const diag = JSON.parse(mod.engine_cmixture_estep_diag!(serializeHistory(h), cmixJson)) as { ti: number[]; classMass: number[] };
        let dTi = 0, dMass = 0;
        for (let i = 0; i < tsTi.length; i++) dTi = Math.max(dTi, Math.abs(diag.ti[i] - tsTi[i]));
        for (let i = 0; i < tsMass.length; i++) dMass = Math.max(dMass, Math.abs(diag.classMass[i] - tsMass[i]));
        if (dTi > 0 || dMass > 0) divergeCount++;
        if (dTi > worstTi) { worstTi = dTi; worstSeed = s; }
        worstMass = Math.max(worstMass, dMass);
      }
      // eslint-disable-next-line no-console
      console.log(`[cmixture-DIAG ${cse.name}] A=${A} diverged=${divergeCount}/30 worstTiΔ=${worstTi.toExponential(3)} worstMassΔ=${worstMass.toExponential(3)} worstSeed=${worstSeed}`);
      expect(worstTi).toBe(0);
      expect(worstMass).toBe(0);
      expect(divergeCount).toBe(0);
    });
  }
});

// ============================================================================
// §A0-MixDom — the generalised Phylo-HMM O(L²) partition Forward (`--sample-mixdom`) port.  MixDom owns
// BOTH likelihood factors (the joint on substitution-felsenstein, 0 on indel): contiguous DOMAINS, each
// a per-domain RAW-Q substitution + TKF91 indel, marginalised by a 1-D O(L²) Forward.  SLICE 1: the
// fixed-parameter forward value — engine `mixdom_forward_logz` == TS `mixdomForwardLogZ` bit-identical
// (the pure DP was already ported; this gate validates the newly-ported precompute + the branch-order
// canonicalisation).  F=1 (d3f1); ndom=2 with distinct per-domain freq/exch/indel/ext.
// ============================================================================
describe('P2 §A0-MixDom-A — engine mixdom partition Forward == TS mixdomForwardLogZ', () => {
  const mod = getWasmModuleSync() as unknown as { engine_mixdom_forward_logz?: (h: string, m: string) => number } | null;
  if (!mod || typeof mod.engine_mixdom_forward_logz !== 'function') {
    test.skip('WASM engine_mixdom_forward_logz unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  for (const cse of CASES) {
    test(`${cse.name}: MixDom partition forward bit-identical (ndom=2, F=1)`, () => {
      const h = cse.hist();
      const dense = cse.rm();
      const A = dense.getSize();
      const { exchangeabilities: baseExch, frequencies: baseFreq } = gtrParamsFromRateMatrix(dense);
      const norm = (v: number[]) => { const s = v.reduce((a, b) => a + b, 0); return v.map((x) => x / s); };
      const f0 = norm(baseFreq.map((p, i) => p * (1 + 0.3 * Math.sin(i + 1))));
      const f1 = norm(baseFreq.map((p, i) => p * (1 + 0.3 * Math.cos(i + 2))));
      const e0 = baseExch.map((e, i) => e * (1 + 0.1 * Math.sin(i + 1)));
      const e1 = baseExch.map((e, i) => e * (1 + 0.1 * Math.cos(i + 2)));
      const dom = (exch: number[], freq: number[], ins: number, del: number, ext: number): MixDomDomain => ({
        insRate: ins, delRate: del, rateMatrix: buildGtrRateMatrix(exch, freq, dense, false), extMatrix: [[ext]], fragDist: [1],
      });
      const params: MixDomParams = {
        kappaMain: 0.9, domDist: [0.6, 0.4],
        domains: [dom(e0, f0, 0.08, 0.1, 0.3), dom(e1, f1, 0.05, 0.07, 0.2)],
      };
      const zTs = mixdomForwardLogZ(h, params);
      const wire = JSON.stringify({
        kappa_main: 0.9, dom_dist: [0.6, 0.4],
        domains: [
          { ins_rate: 0.08, del_rate: 0.1, exch: e0, freq: f0, ext: [0.3], frag: [1] },
          { ins_rate: 0.05, del_rate: 0.07, exch: e1, freq: f1, ext: [0.2], frag: [1] },
        ],
      });
      const zEng = mod.engine_mixdom_forward_logz!(serializeHistory(h), wire);
      // eslint-disable-next-line no-console
      console.log(`[mixdom-A ${cse.name}] A=${A} zTs=${zTs.toFixed(6)} zEng=${zEng.toFixed(6)} Δ=${Math.abs(zTs - zEng).toExponential(2)}`);
      expect(Number.isFinite(zTs)).toBe(true);
      expect(Math.abs(zEng - zTs)).toBe(0);
    });
  }
});

// §A0-MixDom-2a — the ψ-ORDERED MixDom forward.  The order-sensitive scorer the joint (H,ψ) sampler uses:
// the partition Forward over the column structure implied by the within-gap ordering ψ (a BranchPaths) —
// `mixdomColumnOrder` orders columns by ψ within gaps + LEAF-LABEL canonical order across branches (NOT
// BuildMSA's all-ins-before-all-del / max-node order).  Engine `mixdom_forward_logz_ordered` == TS
// `mixdomForwardLogZForOrdering` bit-identical.  ψ is sampled once via SamplePaths (fixed seed, base TKF92)
// so every branch has a path; the engine needs leaf NAMES (the base HistoryData wire lacks them) ⇒ passed
// as a separate arg.  F=1 (d3f1); ndom=2 with distinct per-domain freq/exch/indel/ext (same as -A).
// ============================================================================
describe('P2 §A0-MixDom-2a — engine ψ-ordered mixdom forward == TS mixdomForwardLogZForOrdering', () => {
  const mod = getWasmModuleSync() as unknown as {
    engine_mixdom_forward_logz_ordered?: (h: string, m: string, psi: string, names: string) => number;
  } | null;
  if (!mod || typeof mod.engine_mixdom_forward_logz_ordered !== 'function') {
    test.skip('WASM engine_mixdom_forward_logz_ordered unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  for (const cse of CASES) {
    test(`${cse.name}: ψ-ordered MixDom forward bit-identical (ndom=2, F=1)`, () => {
      const h = cse.hist();
      const dense = cse.rm();
      const A = dense.getSize();
      const { exchangeabilities: baseExch, frequencies: baseFreq } = gtrParamsFromRateMatrix(dense);
      const norm = (v: number[]) => { const s = v.reduce((a, b) => a + b, 0); return v.map((x) => x / s); };
      const f0 = norm(baseFreq.map((p, i) => p * (1 + 0.3 * Math.sin(i + 1))));
      const f1 = norm(baseFreq.map((p, i) => p * (1 + 0.3 * Math.cos(i + 2))));
      const e0 = baseExch.map((e, i) => e * (1 + 0.1 * Math.sin(i + 1)));
      const e1 = baseExch.map((e, i) => e * (1 + 0.1 * Math.cos(i + 2)));
      const dom = (exch: number[], freq: number[], ins: number, del: number, ext: number): MixDomDomain => ({
        insRate: ins, delRate: del, rateMatrix: buildGtrRateMatrix(exch, freq, dense, false), extMatrix: [[ext]], fragDist: [1],
      });
      const params: MixDomParams = {
        kappaMain: 0.9, domDist: [0.6, 0.4],
        domains: [dom(e0, f0, 0.08, 0.1, 0.3), dom(e1, f1, 0.05, 0.07, 0.2)],
      };

      // Sample ψ over the whole tree (fixed seed, base TKF92) ⇒ every branch has a path.
      const baseParams: TKF92Params = { sub: dense, indel: INDEL };
      const rng = seededRNG(0x5115d0);
      const [psi] = SamplePaths(rng, h.tree, canonicalRoot(h.tree), h, baseParams);

      const zTs = mixdomForwardLogZForOrdering(h, params, psi);

      // Serialize ψ as [[lo, hi, [states...]]] canonical lo→hi (BranchPaths stores canonical).
      const psiRows: Array<[number, number, number[]]> = [];
      for (const [key, path] of psi.entries()) {
        const [lo, hi] = parseBranch(key);
        psiRows.push([lo, hi, path.slice()]);
      }
      const psiJson = JSON.stringify(psiRows);
      // Serialize leaf names as [[node, name]] (the engine falls back to String(n) for absent entries).
      const names: Array<[number, string]> = [];
      for (const [n, nm] of h.nodeName.nodeToName) names.push([n, nm]);
      const namesJson = JSON.stringify(names);

      const wire = JSON.stringify({
        kappa_main: 0.9, dom_dist: [0.6, 0.4],
        domains: [
          { ins_rate: 0.08, del_rate: 0.1, exch: e0, freq: f0, ext: [0.3], frag: [1] },
          { ins_rate: 0.05, del_rate: 0.07, exch: e1, freq: f1, ext: [0.2], frag: [1] },
        ],
      });
      const zEng = mod.engine_mixdom_forward_logz_ordered!(serializeHistory(h), wire, psiJson, namesJson);
      // eslint-disable-next-line no-console
      console.log(`[mixdom-2a ${cse.name}] A=${A} nψbranch=${psiRows.length} zTs=${zTs.toFixed(6)} zEng=${zEng.toFixed(6)} Δ=${Math.abs(zTs - zEng).toExponential(2)}`);
      expect(Number.isFinite(zTs)).toBe(true);
      expect(Math.abs(zEng - zTs)).toBe(0);
    });
  }

  // DISCRIMINATING case — the standard fixtures' ψ-ordered column order coincides with BuildMSA (their
  // gaps are pure single-residue, no within-gap I+D interleave; sibling inserts land in distinct MSA
  // columns), so above, the ordered scorer and BuildMSA agree.  This fixture forces the two to DIFFER so
  // the engine's leaf-label-postorder + ψ-orientation logic is genuinely exercised (not merely matching
  // build_msa by coincidence): siblings Z,A under P each insert a private residue in a SHARED P-gap, and
  // 'A' < 'Z' alphabetically while 'Z' is FIRST in the Newick ⇒ smaller node id.  So the leaf-label
  // postorder (A before Z) swaps the two insert columns vs BuildMSA's node-id postorder (Z before A),
  // and — with distinct per-domain emissions — the MixDom Z genuinely changes.
  test('discriminating: leaf-label postorder ≠ BuildMSA order ⇒ ψ-ordered Z differs AND engine == TS', () => {
    const h = parseTreeAndMSA('((Z:0.5,A:0.5)P:0.5,(C:0.5,D:0.5)Q:0.5)R;', new Map([
      ['Z', 'ACG-AC'], ['A', 'AC-TAC'], ['C', 'AC--AC'], ['D', 'AC--AC'],
    ]), ['A', 'C', 'G', 'T']).history;
    const dense = dnaGtr();
    const { exchangeabilities: baseExch, frequencies: baseFreq } = gtrParamsFromRateMatrix(dense);
    const norm = (v: number[]) => { const s = v.reduce((a, b) => a + b, 0); return v.map((x) => x / s); };
    const f0 = norm(baseFreq.map((p, i) => p * (1 + 0.3 * Math.sin(i + 1))));
    const f1 = norm(baseFreq.map((p, i) => p * (1 + 0.3 * Math.cos(i + 2))));
    const e0 = baseExch.map((e, i) => e * (1 + 0.1 * Math.sin(i + 1)));
    const e1 = baseExch.map((e, i) => e * (1 + 0.1 * Math.cos(i + 2)));
    const dom = (exch: number[], freq: number[], ins: number, del: number, ext: number): MixDomDomain => ({
      insRate: ins, delRate: del, rateMatrix: buildGtrRateMatrix(exch, freq, dense, false), extMatrix: [[ext]], fragDist: [1],
    });
    const params: MixDomParams = {
      kappaMain: 0.9, domDist: [0.6, 0.4],
      domains: [dom(e0, f0, 0.08, 0.1, 0.3), dom(e1, f1, 0.05, 0.07, 0.2)],
    };
    const baseParams: TKF92Params = { sub: dense, indel: INDEL };
    const rng = seededRNG(0x5115d0);
    const [psi] = SamplePaths(rng, h.tree, canonicalRoot(h.tree), h, baseParams);

    const zBuild = mixdomForwardLogZ(h, params);                 // BuildMSA (ψ-agnostic) order
    const zOrd = mixdomForwardLogZForOrdering(h, params, psi);   // ψ-ordered (leaf-label) order
    // NON-VACUOUS: the ψ-ordered order differs from BuildMSA ⇒ the Z differs (order-sensitive likelihood).
    expect(zBuild).not.toBe(zOrd);

    const psiRows: Array<[number, number, number[]]> = [];
    for (const [key, path] of psi.entries()) { const [lo, hi] = parseBranch(key); psiRows.push([lo, hi, path.slice()]); }
    const names: Array<[number, string]> = [];
    for (const [n, nm] of h.nodeName.nodeToName) names.push([n, nm]);
    const wire = JSON.stringify({
      kappa_main: 0.9, dom_dist: [0.6, 0.4],
      domains: [
        { ins_rate: 0.08, del_rate: 0.1, exch: e0, freq: f0, ext: [0.3], frag: [1] },
        { ins_rate: 0.05, del_rate: 0.07, exch: e1, freq: f1, ext: [0.2], frag: [1] },
      ],
    });
    const zEng = mod.engine_mixdom_forward_logz_ordered!(serializeHistory(h), wire, JSON.stringify(psiRows), JSON.stringify(names));
    // eslint-disable-next-line no-console
    console.log(`[mixdom-2a discriminating] zBuildMSA=${zBuild.toFixed(6)} zOrdered=${zOrd.toFixed(6)} (differ, Δ=${Math.abs(zBuild - zOrd).toExponential(2)}) zEng=${zEng.toFixed(6)} engΔ=${Math.abs(zEng - zOrd).toExponential(2)}`);
    // THE PORT: engine ψ-ordered == TS ψ-ordered bit-identical (and ≠ the BuildMSA value).
    expect(Math.abs(zEng - zOrd)).toBe(0);
  });
});

// §A0-MixDom-B/1 — the JOINT (H, ψ) chain.  MixDom owns BOTH likelihood factors via the withIndelOrdering
// seam: a treeScale+branchSlide+alignBranch+resampleOrdering chain (train moves OFF) must be BIT-IDENTICAL
// to `runMCMC {mixdomOrderedTarget(params, base)}` — same move selection, same accepts, same final MSA +
// ψ + branch lengths.  The engine's resident q/pi/λ/μ/r are the DECOUPLED base (= config.params = base);
// the align move telescopes the base realign against the ordered target (`align_branch_move_mixdom`), ψ is
// seeded at construction (whole-tree SamplePaths, d.edges order = TS Set order) + reconciled on the align
// move + resampled by the resampleOrdering term-op (axis 88).  F=1 (d3f1); ndom=2.
// ============================================================================
describe('P2 §A0-MixDom-B/1 — MixDom (H,ψ) chain == runMCMC {mixdomOrderedTarget}', () => {
  const mod = getWasmModuleSync() as unknown as { engine_move_chain?: (...a: unknown[]) => string } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const SEED = 20260601;
  const N = 60;
  for (const cse of CASES) {
    test(`${cse.name}: MixDom (H,ψ) chain bit-identical (final MSA + ψ + BL)`, async () => {
      const h0 = cse.hist();
      const dense = cse.rm();
      const { exchangeabilities: baseExch, frequencies: baseFreq } = gtrParamsFromRateMatrix(dense);
      const norm = (v: number[]) => { const s = v.reduce((a, b) => a + b, 0); return v.map((x) => x / s); };
      const f0 = norm(baseFreq.map((p, i) => p * (1 + 0.3 * Math.sin(i + 1))));
      const f1 = norm(baseFreq.map((p, i) => p * (1 + 0.3 * Math.cos(i + 2))));
      const e0 = baseExch.map((e, i) => e * (1 + 0.1 * Math.sin(i + 1)));
      const e1 = baseExch.map((e, i) => e * (1 + 0.1 * Math.cos(i + 2)));
      const dom = (exch: number[], freq: number[], ins: number, del: number, ext: number): MixDomDomain => ({
        insRate: ins, delRate: del, rateMatrix: buildGtrRateMatrix(exch, freq, dense, false), extMatrix: [[ext]], fragDist: [1],
      });
      const params: MixDomParams = {
        kappaMain: 0.9, domDist: [0.6, 0.4],
        domains: [dom(e0, f0, 0.08, 0.1, 0.3), dom(e1, f1, 0.05, 0.07, 0.2)],
      };
      const base: TKF92Params = { sub: dense, indel: INDEL };
      const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
      const result = await runMCMC(h0, {
        seed: SEED,
        numIterations: N,
        params: base,
        moveWeights: { treeScale: 1, branchSlide: 1, alignBranch: 1 },
        priorTerms: [mixdomOrderedTarget(params, base)],
        bandWidth: Infinity,
        maxInternalSeqLenRatio: 2,
        thinning: 1, burnIn: 0, logScaleBound: 0.1, skipSampledHistoriesStorage: true,
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        onProposal: (_a: any, _b: any, _iter: number, moveType: string, accepted: boolean, _c: any, _d: any, logHR?: number) => {
          rec.push({ moveType, logHR: logHR ?? -Infinity, accepted });
        },
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
      } as any);
      expect(rec.length).toBe(N);

      const { q, pi } = qFlatAndPi(dense);
      const names: Array<[number, string]> = [];
      for (const [n, nm] of h0.nodeName.nodeToName) names.push([n, nm]);
      const mixdomJson = JSON.stringify({
        kappa_main: 0.9, dom_dist: [0.6, 0.4],
        domains: [
          { ins_rate: 0.08, del_rate: 0.1, exch: e0, freq: f0, ext: [0.3], frag: [1] },
          { ins_rate: 0.05, del_rate: 0.07, exch: e1, freq: f1, ext: [0.2], frag: [1] },
        ],
        leaf_names: names, w_resample: 1,
      });
      const args = [serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N,
        1, 1, 0.1, 0, 0, 0, 0, 0,          // wts,wbs,bound,blPrior,indelH,wKappa,wRate,wR
        1, 0, 0, 0,                        // wAlignBranch,wAlignNode,wAlignSubtree,subtreeExp
        0, 2, Infinity, Infinity,          // wPruneGraft,maxRatio,maxSeqLen,maxBranchLen
        0, 4, 1, 0,                        // wReattach,reattachK,pendantSigma,attachBeta
        0, 0, true,                        // wNni,wNnia,realignOnly
        '', '', '',                        // subModelJson, gtrModelJson, gy94ModelJson
        new Uint32Array(0), new Uint32Array(0), '', false, '', '', '', '', '', '', '', '', '', '', mixdomJson];
      const out = JSON.parse(mod.engine_move_chain!(...args, Infinity, false, 0, false, '', '', '')) as {
        trace: { move_type: number; log_hr: number; accepted: boolean }[];
        final_pairwise: [number, number, number[][]][];
        final_branch_lengths: [number, number, number][];
        final_psi: [number, number, number[]][];
      };
      expect(out.trace.length).toBe(N);
      // move_type 0→treeScale, 1→branchSlide, 5→alignBranch, 88→'termOperator' (the runner lumps term-ops).
      const mtName = (t: number) => (t === 0 ? 'treeScale' : t === 1 ? 'branchSlide' : t === 5 ? 'alignBranch' : 'termOperator');
      let maxHR = 0, mtMismatch = 0, accMismatch = 0, nAB = 0, nRO = 0, nAcc = 0;
      for (let i = 0; i < N; i++) {
        if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
        if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
        if (Number.isFinite(out.trace[i].log_hr) && Number.isFinite(rec[i].logHR)) maxHR = Math.max(maxHR, Math.abs(out.trace[i].log_hr - rec[i].logHR));
        else if (Number.isFinite(out.trace[i].log_hr) !== Number.isFinite(rec[i].logHR)) accMismatch++;
        if (out.trace[i].move_type === 5) nAB++;
        if (out.trace[i].move_type === 88) nRO++;
        if (out.trace[i].accepted) nAcc++;
      }
      // final MSA.
      let pwMismatch = 0;
      for (const [lo, hi, pairs] of out.final_pairwise) {
        const al = result.finalHistory.pairwise.get(lo, hi);
        const tsPairs = al ? al.getPairs() : [];
        if (tsPairs.length !== pairs.length || pairs.some((p, i) => p[0] !== tsPairs[i][0] || p[1] !== tsPairs[i][1])) pwMismatch++;
      }
      // final ψ (indel.ordering): engine canonical path (lo→hi) vs TS BranchPaths.get(lo,hi).
      const tsBP = orderingFromExtra(result.finalExtra)!;
      let psiMismatch = 0;
      for (const [lo, hi, states] of out.final_psi) {
        const tsPath = tsBP.get(lo, hi);
        if (!tsPath || tsPath.length !== states.length || states.some((s, i) => s !== tsPath[i])) psiMismatch++;
      }
      // final branch lengths (hex-exact).
      let maxBL = 0;
      const tsBL = new Map<string, number>();
      for (const bk of result.finalHistory.tree) { const [a, b] = parseBranch(bk); tsBL.set(`${a},${b}`, result.finalHistory.branchLength.get(bk)!); }
      for (const [a, b, l] of out.final_branch_lengths) maxBL = Math.max(maxBL, Math.abs((tsBL.get(`${a},${b}`) ?? NaN) - l));
      // eslint-disable-next-line no-console
      console.log(`[mixdom-B/1 ${cse.name}] N=${N} alignBranch=${nAB} resampleOrdering=${nRO} accepted=${nAcc} mtMismatch=${mtMismatch} accMismatch=${accMismatch} maxHRΔ=${maxHR.toExponential(2)} pwMismatch=${pwMismatch} psiMismatch=${psiMismatch} maxBLΔ=${maxBL.toExponential(2)}`);
      expect(mtMismatch).toBe(0);
      expect(accMismatch).toBe(0);
      expect(maxHR).toBeLessThan(1e-9);
      expect(pwMismatch).toBe(0);
      expect(psiMismatch).toBe(0);
      expect(maxBL).toBe(0);
      expect(nAB).toBeGreaterThan(0);
      expect(nRO).toBeGreaterThan(0);
    });
  }
});

// §A0-MixDom-3 — the training E-step's segmentation forward-backward.  `mixdomSegmentPosteriors` (the
// FB over the block-DP: backward β̄, the per-column-per-class responsibility γ_d(j), E[D], E[n^dom]) is
// the numeric core the slice-4 per-domain block-Gibbs moves weight their sufficient statistics by.  Engine
// `mixdom_segment_posteriors_ordered` == TS `mixdomSegmentPosteriors(mixdomPrecompute(mixdomColumnOrder(h,ψ)))`
// bit-identical (γ/E[D]/E[n^dom]/logZ), over the ψ-ordered columns (the order the train target scores).
// F=1 (d3f1); ndom=2 with distinct per-domain freq/exch/indel/ext (same model as -A/-2a/-B1).
// ============================================================================
describe('P2 §A0-MixDom-3 — engine mixdom segment-posteriors == TS mixdomSegmentPosteriors', () => {
  const mod = getWasmModuleSync() as unknown as {
    engine_mixdom_segment_posteriors_ordered?: (h: string, m: string, psi: string, names: string) => string;
  } | null;
  if (!mod || typeof mod.engine_mixdom_segment_posteriors_ordered !== 'function') {
    test.skip('WASM engine_mixdom_segment_posteriors_ordered unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  for (const cse of CASES) {
    test(`${cse.name}: MixDom segment-posteriors bit-identical (γ/E[D]/E[n^dom]/logZ)`, () => {
      const h = cse.hist();
      const dense = cse.rm();
      const { exchangeabilities: baseExch, frequencies: baseFreq } = gtrParamsFromRateMatrix(dense);
      const norm = (v: number[]) => { const s = v.reduce((a, b) => a + b, 0); return v.map((x) => x / s); };
      const f0 = norm(baseFreq.map((p, i) => p * (1 + 0.3 * Math.sin(i + 1))));
      const f1 = norm(baseFreq.map((p, i) => p * (1 + 0.3 * Math.cos(i + 2))));
      const e0 = baseExch.map((e, i) => e * (1 + 0.1 * Math.sin(i + 1)));
      const e1 = baseExch.map((e, i) => e * (1 + 0.1 * Math.cos(i + 2)));
      const dom = (exch: number[], freq: number[], ins: number, del: number, ext: number): MixDomDomain => ({
        insRate: ins, delRate: del, rateMatrix: buildGtrRateMatrix(exch, freq, dense, false), extMatrix: [[ext]], fragDist: [1],
      });
      const params: MixDomParams = {
        kappaMain: 0.9, domDist: [0.6, 0.4],
        domains: [dom(e0, f0, 0.08, 0.1, 0.3), dom(e1, f1, 0.05, 0.07, 0.2)],
      };
      const ndom = 2;
      const baseParams: TKF92Params = { sub: dense, indel: INDEL };
      const rng = seededRNG(0x5115d0);
      const [psi] = SamplePaths(rng, h.tree, canonicalRoot(h.tree), h, baseParams);
      const cols = mixdomColumnOrder(h, psi);
      const sp = mixdomSegmentPosteriors(mixdomPrecompute(cols, h, params));

      const psiRows: Array<[number, number, number[]]> = [];
      for (const [key, path] of psi.entries()) { const [lo, hi] = parseBranch(key); psiRows.push([lo, hi, path.slice()]); }
      const names: Array<[number, string]> = [];
      for (const [n, nm] of h.nodeName.nodeToName) names.push([n, nm]);
      const wire = JSON.stringify({
        kappa_main: 0.9, dom_dist: [0.6, 0.4],
        domains: [
          { ins_rate: 0.08, del_rate: 0.1, exch: e0, freq: f0, ext: [0.3], frag: [1] },
          { ins_rate: 0.05, del_rate: 0.07, exch: e1, freq: f1, ext: [0.2], frag: [1] },
        ],
      });
      const eng = JSON.parse(mod.engine_mixdom_segment_posteriors_ordered!(serializeHistory(h), wire, JSON.stringify(psiRows), JSON.stringify(names))) as {
        gamma: number[]; e_d: number; en_dom: number[]; log_z: number;
      };
      const L = sp.gamma.length;
      let maxGamma = 0;
      for (let c = 0; c < L; c++) for (let d = 0; d < ndom; d++) maxGamma = Math.max(maxGamma, Math.abs(eng.gamma[c * ndom + d] - sp.gamma[c][d]));
      let maxEnDom = 0;
      for (let d = 0; d < ndom; d++) maxEnDom = Math.max(maxEnDom, Math.abs(eng.en_dom[d] - sp.enDom[d]));
      // eslint-disable-next-line no-console
      console.log(`[mixdom-3 ${cse.name}] L=${L} logZΔ=${Math.abs(eng.log_z - sp.logZ).toExponential(2)} eDΔ=${Math.abs(eng.e_d - sp.eD).toExponential(2)} maxγΔ=${maxGamma.toExponential(2)} maxE[ndom]Δ=${maxEnDom.toExponential(2)} eD=${sp.eD.toFixed(3)}`);
      expect(Number.isFinite(sp.logZ)).toBe(true);
      expect(sp.eD).toBeGreaterThanOrEqual(1);              // non-vacuous: ≥1 domain
      expect(Math.abs(eng.log_z - sp.logZ)).toBe(0);
      expect(Math.abs(eng.e_d - sp.eD)).toBe(0);
      expect(maxGamma).toBe(0);
      expect(maxEnDom).toBe(0);
    });
  }
});

// §A0-MixDom-3b — the training E-step itself.  `holmesRubinMixDomEStep` weights each domain's per-branch
// Holmes-Rubin sufficient statistics (Nij, Ti, rootOcc) by the FB responsibility γ_d(j) — the input the
// slice-4 per-domain freq/exch block-Gibbs moves consume.  DISTINCT from the ported mixture E-step
// (prepClass WEIGHT 1 + external γ + per-domain logZ + NO cross-class logSumExp + induced-children NOT
// sorted [present/column order, unlike the sorted mixture E-step]).  Engine `mixdom_estep_ordered` ==
// TS `holmesRubinMixDomEStep(h, ψ-cols, domainQs, FB.gamma)` bit-identical (Nij/Ti/rootOcc + domainMass).
// ============================================================================
describe('P2 §A0-MixDom-3b — engine mixdom E-step == TS holmesRubinMixDomEStep', () => {
  const mod = getWasmModuleSync() as unknown as {
    engine_mixdom_estep_ordered?: (h: string, m: string, psi: string, names: string) => string;
  } | null;
  if (!mod || typeof mod.engine_mixdom_estep_ordered !== 'function') {
    test.skip('WASM engine_mixdom_estep_ordered unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  for (const cse of CASES) {
    test(`${cse.name}: MixDom E-step bit-identical (Nij/Ti/rootOcc + domainMass)`, () => {
      const h = cse.hist();
      const dense = cse.rm();
      const A = dense.getSize();
      const { exchangeabilities: baseExch, frequencies: baseFreq } = gtrParamsFromRateMatrix(dense);
      const norm = (v: number[]) => { const s = v.reduce((a, b) => a + b, 0); return v.map((x) => x / s); };
      const f0 = norm(baseFreq.map((p, i) => p * (1 + 0.3 * Math.sin(i + 1))));
      const f1 = norm(baseFreq.map((p, i) => p * (1 + 0.3 * Math.cos(i + 2))));
      const e0 = baseExch.map((e, i) => e * (1 + 0.1 * Math.sin(i + 1)));
      const e1 = baseExch.map((e, i) => e * (1 + 0.1 * Math.cos(i + 2)));
      const dom = (exch: number[], freq: number[], ins: number, del: number, ext: number): MixDomDomain => ({
        insRate: ins, delRate: del, rateMatrix: buildGtrRateMatrix(exch, freq, dense, false), extMatrix: [[ext]], fragDist: [1],
      });
      const params: MixDomParams = {
        kappaMain: 0.9, domDist: [0.6, 0.4],
        domains: [dom(e0, f0, 0.08, 0.1, 0.3), dom(e1, f1, 0.05, 0.07, 0.2)],
      };
      const ndom = 2;
      const baseParams: TKF92Params = { sub: dense, indel: INDEL };
      const rng = seededRNG(0x5115d0);
      const [psi] = SamplePaths(rng, h.tree, canonicalRoot(h.tree), h, baseParams);
      const cols = mixdomColumnOrder(h, psi);
      const sp = mixdomSegmentPosteriors(mixdomPrecompute(cols, h, params));
      const ts = holmesRubinMixDomEStep(h, cols, params.domains.map((d) => d.rateMatrix), sp.gamma);

      const psiRows: Array<[number, number, number[]]> = [];
      for (const [key, path] of psi.entries()) { const [lo, hi] = parseBranch(key); psiRows.push([lo, hi, path.slice()]); }
      const names: Array<[number, string]> = [];
      for (const [n, nm] of h.nodeName.nodeToName) names.push([n, nm]);
      const wire = JSON.stringify({
        kappa_main: 0.9, dom_dist: [0.6, 0.4],
        domains: [
          { ins_rate: 0.08, del_rate: 0.1, exch: e0, freq: f0, ext: [0.3], frag: [1] },
          { ins_rate: 0.05, del_rate: 0.07, exch: e1, freq: f1, ext: [0.2], frag: [1] },
        ],
      });
      const eng = JSON.parse(mod.engine_mixdom_estep_ordered!(serializeHistory(h), wire, JSON.stringify(psiRows), JSON.stringify(names))) as {
        per_domain: { nij: number[]; ti: number[]; root_occ: number[] }[]; domain_mass: number[];
      };
      let maxNij = 0, maxTi = 0, maxRoot = 0, maxMass = 0;
      for (let d = 0; d < ndom; d++) {
        for (let i = 0; i < A; i++) {
          maxTi = Math.max(maxTi, Math.abs(eng.per_domain[d].ti[i] - ts.perDomain[d].Ti[i]));
          maxRoot = Math.max(maxRoot, Math.abs(eng.per_domain[d].root_occ[i] - ts.perDomain[d].rootOcc[i]));
          for (let j = 0; j < A; j++) maxNij = Math.max(maxNij, Math.abs(eng.per_domain[d].nij[i * A + j] - ts.perDomain[d].Nij[i][j]));
        }
        maxMass = Math.max(maxMass, Math.abs(eng.domain_mass[d] - ts.domainMass[d]));
      }
      // eslint-disable-next-line no-console
      console.log(`[mixdom-3b ${cse.name}] A=${A} maxNijΔ=${maxNij.toExponential(2)} maxTiΔ=${maxTi.toExponential(2)} maxRootΔ=${maxRoot.toExponential(2)} maxMassΔ=${maxMass.toExponential(2)} mass=[${ts.domainMass.map((m) => m.toFixed(2)).join(',')}]`);
      expect(ts.domainMass[0] + ts.domainMass[1]).toBeGreaterThan(0);   // non-vacuous: γ mass present
      expect(maxNij).toBe(0);
      expect(maxTi).toBe(0);
      expect(maxRoot).toBe(0);
      expect(maxMass).toBe(0);
    });
  }
});

// §88 AUDIT-FIX — MixDom train chain + exponentialBranchLength bl-prior.  The treeScale/branchSlide accept
// (apply_score_accept_mixdom) assembled its prior via engine_prior(…, bl_prior_rate, …) which OMITTED
// mixdom_param_prior, so TS's flat sumPrior fold (0 + paramPrior) + bl was seeded by the (hundreds-of-nats)
// paramPrior where the engine seeded 0 ⇒ ~1e-13 on every accepted bl move (same prior-sum class as #83).
// This is B/2 + exponentialBranchLengthPrior(RATE) in CLI order [mixdomTrain, bl] + engine blPrior=RATE.
// Expects maxHRΔ = 0.00e+0 (FAILS pre-fix ~1e-13).
describe('§88 audit-fix — MixDom train chain + bl-prior == runMCMC (paramPrior fold seed)', () => {
  const mod = getWasmModuleSync() as unknown as { engine_move_chain?: (...a: unknown[]) => string } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const SEED = 20260603, N = 120, RATE = 10;
  for (const cse of CASES) {
    test(`${cse.name}: MixDom train + bl-prior chain matches runMCMC (bl + mixdom.* bit-identical)`, async () => {
      const h0 = cse.hist();
      const dense = cse.rm();
      const { exchangeabilities: baseExch, frequencies: baseFreq } = gtrParamsFromRateMatrix(dense);
      const norm = (v: number[]) => { const s = v.reduce((a, b) => a + b, 0); return v.map((x) => x / s); };
      const f0 = norm(baseFreq.map((p, i) => p * (1 + 0.3 * Math.sin(i + 1))));
      const f1 = norm(baseFreq.map((p, i) => p * (1 + 0.3 * Math.cos(i + 2))));
      const e0 = baseExch.map((e, i) => e * (1 + 0.1 * Math.sin(i + 1)));
      const e1 = baseExch.map((e, i) => e * (1 + 0.1 * Math.cos(i + 2)));
      const dom = (exch: number[], freq: number[], ins: number, del: number, ext: number): MixDomDomain => ({
        insRate: ins, delRate: del, rateMatrix: buildGtrRateMatrix(exch, freq, dense, false), extMatrix: [[ext]], fragDist: [1],
      });
      const params: MixDomParams = { kappaMain: 0.9, domDist: [0.6, 0.4], domains: [dom(e0, f0, 0.08, 0.1, 0.3), dom(e1, f1, 0.05, 0.07, 0.2)] };
      const base: TKF92Params = { sub: dense, indel: INDEL };
      const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
      const result = await runMCMC(h0, {
        seed: SEED, numIterations: N, params: base,
        moveWeights: { treeScale: 1, branchSlide: 1, alignBranch: 1 },
        // CLI order: mixdomTrain (owns the sub factor, ~975) BEFORE exponentialBranchLength (bl, 1159).
        priorTerms: [mixdomTrainTarget(params, base), exponentialBranchLengthPrior(RATE)],
        bandWidth: Infinity, maxInternalSeqLenRatio: 2,
        thinning: 1, burnIn: 0, logScaleBound: 0.1, skipSampledHistoriesStorage: true,
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        onProposal: (_a: any, _b: any, _i: number, mt: string, acc: boolean, _c: any, _d: any, logHR?: number) => { rec.push({ moveType: mt, logHR: logHR ?? -Infinity, accepted: acc }); },
      } as any);
      expect(rec.length).toBe(N);
      const { q, pi } = qFlatAndPi(dense);
      const names: Array<[number, string]> = [];
      for (const [n, nm] of h0.nodeName.nodeToName) names.push([n, nm]);
      const mixdomJson = JSON.stringify({
        kappa_main: 0.9, dom_dist: [0.6, 0.4],
        domains: [
          { ins_rate: 0.08, del_rate: 0.1, exch: e0, freq: f0, ext: [0.3], frag: [1] },
          { ins_rate: 0.05, del_rate: 0.07, exch: e1, freq: f1, ext: [0.2], frag: [1] },
        ],
        leaf_names: names, w_resample: 1,
        w_freq: 1, w_exch: 1, w_indel_kappa: 1, w_indel_rate: 1, w_nu: 1, w_kappa_main: 1,
      });
      const args = [serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N,
        1, 1, 0.1, RATE, 0, 0, 0, 0,       // wts,wbs,bound,blPrior=RATE,indelH,wKappa,wRate,wR
        1, 0, 0, 0,                        // wAlignBranch,wAlignNode,wAlignSubtree,subtreeExp
        0, 2, Infinity, Infinity, 0, 4, 1, 0, 0, 0, true,
        '', '', '', new Uint32Array(0), new Uint32Array(0), '', false, '', '', '', '', '', '', '', '', '', '', mixdomJson];
      const out = JSON.parse(mod.engine_move_chain!(...args, Infinity, false, 0, false, '', '', '')) as {
        trace: { move_type: number; log_hr: number; accepted: boolean }[];
        final_branch_lengths: [number, number, number][];
        final_mixdom: [number[], number[], number[], number[], number];
      };
      const mtName = (t: number) => (t === 0 ? 'treeScale' : t === 1 ? 'branchSlide' : t === 5 ? 'alignBranch' : 'termOperator');
      let maxHR = 0, mtMismatch = 0, accMismatch = 0, nBl = 0;
      for (let i = 0; i < N; i++) {
        if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
        if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
        if (Number.isFinite(out.trace[i].log_hr) && Number.isFinite(rec[i].logHR)) maxHR = Math.max(maxHR, Math.abs(out.trace[i].log_hr - rec[i].logHR));
        else if (Number.isFinite(out.trace[i].log_hr) !== Number.isFinite(rec[i].logHR)) accMismatch++;
        if (out.trace[i].move_type === 0 || out.trace[i].move_type === 1) nBl++;
      }
      const tsFinalBL = [...result.finalHistory.tree].map((bk) => { const [a, b] = parseBranch(bk); return [a, b, result.finalHistory.branchLength.get(bk)!] as [number, number, number]; }).sort((x, y) => (x[0] - y[0]) || (x[1] - y[1]));
      let maxBL = 0; for (let i = 0; i < tsFinalBL.length; i++) maxBL = Math.max(maxBL, Math.abs(out.final_branch_lengths[i][2] - tsFinalBL[i][2]));
      // eslint-disable-next-line no-console
      console.log(`[mixdom+bl ${cse.name}] N=${N} bl=${nBl} mtMis=${mtMismatch} accMis=${accMismatch} maxHRΔ=${maxHR.toExponential(2)} maxBLΔ=${maxBL.toExponential(2)}`);
      expect(mtMismatch).toBe(0);
      expect(accMismatch).toBe(0);
      expect(maxHR).toBe(0);     // bl accept seeds the mixdom paramPrior (CLI order) — no ULP
      expect(maxBL).toBe(0);
      expect(nBl).toBeGreaterThan(0);
    });
  }
});

// §A0-MixDom-B/2 — THE FULL MixDom training chain (closes §A0 for MixDom).  treeScale + branchSlide +
// alignBranch + resampleOrdering + the SIX data-informed parameter-training moves (freq / exch block-Gibbs,
// the two indel slides, ν / κ_main Gibbs) vs runMCMC {mixdomTrainTarget} — the moves resample the per-domain
// π^(d)/S^(d)/[λ,μ]_d, the domain distribution ν and the top-level κ_main from the γ-weighted E-step, each
// data-informed MH with the reverse-E-step firewall.  N=120 > 99 ⇒ the iter-99 adaptation (freq S+K, exch K,
// the two indel σ) fires, so moves at iter ≥100 use the adapted widths.  Final MSA + ψ + branch lengths +
// ALL mixdom.* parameter slots bit-identical.  F=1 (d3f1); ndom=2 with distinct per-domain freq/exch/indel/ext.
// ============================================================================
describe('P2 §A0-MixDom-B/2 — MixDom train chain (6 moves) == runMCMC {mixdomTrainTarget} (N>99 adapt)', () => {
  const mod = getWasmModuleSync() as unknown as { engine_move_chain?: (...a: unknown[]) => string } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const SEED = 20260602;
  const N = 120; // > 99 ⇒ the iter-99 adaptation fires (freq S+K, exch K, the two indel σ)
  for (const cse of CASES) {
    test(`${cse.name}: MixDom train chain bit-identical (MSA + ψ + BL + mixdom.* slots)`, async () => {
      const h0 = cse.hist();
      const dense = cse.rm();
      const A = dense.getSize();
      const { exchangeabilities: baseExch, frequencies: baseFreq } = gtrParamsFromRateMatrix(dense);
      const norm = (v: number[]) => { const s = v.reduce((a, b) => a + b, 0); return v.map((x) => x / s); };
      const f0 = norm(baseFreq.map((p, i) => p * (1 + 0.3 * Math.sin(i + 1))));
      const f1 = norm(baseFreq.map((p, i) => p * (1 + 0.3 * Math.cos(i + 2))));
      const e0 = baseExch.map((e, i) => e * (1 + 0.1 * Math.sin(i + 1)));
      const e1 = baseExch.map((e, i) => e * (1 + 0.1 * Math.cos(i + 2)));
      const dom = (exch: number[], freq: number[], ins: number, del: number, ext: number): MixDomDomain => ({
        insRate: ins, delRate: del, rateMatrix: buildGtrRateMatrix(exch, freq, dense, false), extMatrix: [[ext]], fragDist: [1],
      });
      const params: MixDomParams = {
        kappaMain: 0.9, domDist: [0.6, 0.4],
        domains: [dom(e0, f0, 0.08, 0.1, 0.3), dom(e1, f1, 0.05, 0.07, 0.2)],
      };
      const base: TKF92Params = { sub: dense, indel: INDEL };
      const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
      const result = await runMCMC(h0, {
        seed: SEED,
        numIterations: N,
        params: base,
        moveWeights: { treeScale: 1, branchSlide: 1, alignBranch: 1 },
        priorTerms: [mixdomTrainTarget(params, base)], // all 6 train weights default 1; priors/adapt-inits default
        bandWidth: Infinity,
        maxInternalSeqLenRatio: 2,
        thinning: 1, burnIn: 0, logScaleBound: 0.1, skipSampledHistoriesStorage: true,
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        onProposal: (_a: any, _b: any, _iter: number, moveType: string, accepted: boolean, _c: any, _d: any, logHR?: number) => {
          rec.push({ moveType, logHR: logHR ?? -Infinity, accepted });
        },
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
      } as any);
      expect(rec.length).toBe(N);

      const { q, pi } = qFlatAndPi(dense);
      const names: Array<[number, string]> = [];
      for (const [n, nm] of h0.nodeName.nodeToName) names.push([n, nm]);
      const mixdomJson = JSON.stringify({
        kappa_main: 0.9, dom_dist: [0.6, 0.4],
        domains: [
          { ins_rate: 0.08, del_rate: 0.1, exch: e0, freq: f0, ext: [0.3], frag: [1] },
          { ins_rate: 0.05, del_rate: 0.07, exch: e1, freq: f1, ext: [0.2], frag: [1] },
        ],
        leaf_names: names, w_resample: 1,
        w_freq: 1, w_exch: 1, w_indel_kappa: 1, w_indel_rate: 1, w_nu: 1, w_kappa_main: 1,
      });
      const args = [serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N,
        1, 1, 0.1, 0, 0, 0, 0, 0,          // wts,wbs,bound,blPrior,indelH,wKappa,wRate,wR
        1, 0, 0, 0,                        // wAlignBranch,wAlignNode,wAlignSubtree,subtreeExp
        0, 2, Infinity, Infinity,          // wPruneGraft,maxRatio,maxSeqLen,maxBranchLen
        0, 4, 1, 0,                        // wReattach,reattachK,pendantSigma,attachBeta
        0, 0, true,                        // wNni,wNnia,realignOnly
        '', '', '',                        // subModelJson, gtrModelJson, gy94ModelJson
        new Uint32Array(0), new Uint32Array(0), '', false, '', '', '', '', '', '', '', '', '', '', mixdomJson];
      const out = JSON.parse(mod.engine_move_chain!(...args, Infinity, false, 0, false, '', '', '')) as {
        trace: { move_type: number; log_hr: number; accepted: boolean }[];
        final_pairwise: [number, number, number[][]][];
        final_branch_lengths: [number, number, number][];
        final_psi: [number, number, number[]][];
        final_mixdom: [number[], number[], number[], number[], number];
        acceptance: { iterations: number; builtin: Record<string, [number, number]>; term_operator: [number, number] };
        log_likelihoods: number[];
        log_priors: number[];
      };
      expect(out.trace.length).toBe(N);
      const mtName = (t: number) => (t === 0 ? 'treeScale' : t === 1 ? 'branchSlide' : t === 5 ? 'alignBranch' : 'termOperator');
      let maxHR = 0, mtMismatch = 0, accMismatch = 0, nAcc = 0;
      const moveCount = new Map<number, number>();
      for (let i = 0; i < N; i++) {
        if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
        if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
        if (Number.isFinite(out.trace[i].log_hr) && Number.isFinite(rec[i].logHR)) maxHR = Math.max(maxHR, Math.abs(out.trace[i].log_hr - rec[i].logHR));
        else if (Number.isFinite(out.trace[i].log_hr) !== Number.isFinite(rec[i].logHR)) accMismatch++;
        moveCount.set(out.trace[i].move_type, (moveCount.get(out.trace[i].move_type) ?? 0) + 1);
        if (out.trace[i].accepted) nAcc++;
      }
      // final MSA.
      let pwMismatch = 0;
      for (const [lo, hi, pairs] of out.final_pairwise) {
        const al = result.finalHistory.pairwise.get(lo, hi);
        const tsPairs = al ? al.getPairs() : [];
        if (tsPairs.length !== pairs.length || pairs.some((p, i) => p[0] !== tsPairs[i][0] || p[1] !== tsPairs[i][1])) pwMismatch++;
      }
      // final ψ.
      const tsBP = orderingFromExtra(result.finalExtra)!;
      let psiMismatch = 0;
      for (const [lo, hi, states] of out.final_psi) {
        const tsPath = tsBP.get(lo, hi);
        if (!tsPath || tsPath.length !== states.length || states.some((s, i) => s !== tsPath[i])) psiMismatch++;
      }
      // final branch lengths.
      let maxBL = 0;
      const tsBL = new Map<string, number>();
      for (const bk of result.finalHistory.tree) { const [a, b] = parseBranch(bk); tsBL.set(`${a},${b}`, result.finalHistory.branchLength.get(bk)!); }
      for (const [a, b, l] of out.final_branch_lengths) maxBL = Math.max(maxBL, Math.abs((tsBL.get(`${a},${b}`) ?? NaN) - l));
      // final mixdom.* slots (freq / exch / indel / nu / kappa_main).
      const slot = (k: string) => (result.finalExtra.get(k)?.value as number[]);
      const maxVec = (e: number[], t: number[]) => { let m = 0; for (let i = 0; i < e.length; i++) m = Math.max(m, Math.abs(e[i] - (t[i] ?? NaN))); return m; };
      const maxFreq = maxVec(out.final_mixdom[0], slot(MIXDOM_SLOT_FREQ));
      const maxExch = maxVec(out.final_mixdom[1], slot(MIXDOM_SLOT_EXCH));
      const maxIndel = maxVec(out.final_mixdom[2], slot(MIXDOM_SLOT_INDEL));
      const maxNu = maxVec(out.final_mixdom[3], slot(MIXDOM_SLOT_NU));
      const maxKap = Math.abs(out.final_mixdom[4] - slot(MIXDOM_SLOT_KAPPA)[0]);
      const nTrain = [89, 90, 91, 92, 93, 94].reduce((a, t) => a + (moveCount.get(t) ?? 0), 0);
      // On a regression, print the FIRST divergent move (type + iter + both logHRs) to localise it
      // (silent when bit-identical).  This is what pinned the exch extractExchFlat round-trip residual.
      for (let i = 0; i < N; i++) {
        if (Number.isFinite(out.trace[i].log_hr) && Number.isFinite(rec[i].logHR) && Math.abs(out.trace[i].log_hr - rec[i].logHR) > 1e-16) {
          // eslint-disable-next-line no-console
          console.log(`[mixdom-B/2 ${cse.name}] FIRST-DIVERGE iter=${i} mt=${out.trace[i].move_type} engHR=${out.trace[i].log_hr} tsHR=${rec[i].logHR} Δ=${Math.abs(out.trace[i].log_hr - rec[i].logHR).toExponential(3)}`);
          break;
        }
      }
      // eslint-disable-next-line no-console
      console.log(`[mixdom-B/2 ${cse.name}] N=${N} train=${nTrain} accepted=${nAcc} mtMismatch=${mtMismatch} accMismatch=${accMismatch} maxHRΔ=${maxHR.toExponential(2)} pwMismatch=${pwMismatch} psiMismatch=${psiMismatch} maxBLΔ=${maxBL.toExponential(2)} slotΔ[f=${maxFreq.toExponential(1)} e=${maxExch.toExponential(1)} i=${maxIndel.toExponential(1)} ν=${maxNu.toExponential(1)} κ=${maxKap.toExponential(1)}]`);
      expect(mtMismatch).toBe(0);
      expect(accMismatch).toBe(0);
      expect(maxHR).toBeLessThan(1e-9);
      expect(pwMismatch).toBe(0);
      expect(psiMismatch).toBe(0);
      expect(maxBL).toBe(0);
      expect(maxFreq).toBe(0);
      expect(maxExch).toBe(0);
      expect(maxIndel).toBe(0);
      expect(maxNu).toBe(0);
      expect(maxKap).toBe(0);
      // §P3 inc1 — acceptance aggregation parity; this gate fires treeScale/branchSlide/alignBranch +
      // SIX term-ops (freq/exch/indelKappa/indelRate/nu/kappaMain) ⇒ validates the lumped termOperator
      // bucket (>0) alongside the builtin counts.
      assertAcceptanceParity(out.acceptance, result, `mixdom-B/2 ${cse.name}`);
      // §P3 inc2 — per-iter series: logPriors here validates the MixDom param-prior path of log_prior_full.
      assertSeriesParity(out.log_likelihoods, out.log_priors, result, `mixdom-B/2 ${cse.name}`);
      // non-vacuous: every one of the 6 train moves fired, and SOME parameter actually moved off the seed
      // (else final==seed trivially agrees on both sides — a vacuous slot check).
      for (const t of [89, 90, 91, 92, 93, 94]) expect(moveCount.get(t) ?? 0).toBeGreaterThan(0);
      const seedFreq = f0.concat(f1), seedExch = e0.concat(e1), seedIndel = [0.08, 0.1, 0.05, 0.07], seedNu = [0.6, 0.4];
      const movedOffSeed = Math.max(
        maxVec(out.final_mixdom[0], seedFreq), maxVec(out.final_mixdom[1], seedExch),
        maxVec(out.final_mixdom[2], seedIndel), maxVec(out.final_mixdom[3], seedNu), Math.abs(out.final_mixdom[4] - 0.9),
      );
      expect(movedOffSeed).toBeGreaterThan(0);
    });
  }
});

// §90A AUDIT-3 — nni_move_impl must score the nniAlign realign PROPOSAL emission over the BASE prop_q (the
// loaded codon model), NOT the resident q (the drifted ω).  NNIA was the ONE realign mover #89A left
// un-threaded (reattachMtm + the 3 align movers + timeValidSlide all take prop_q; nni_move_impl took only
// q, pi and passed q,pi,q,pi into prune_graft_align_forward ⇒ scorer_q = q).  For GY94 the resident q is
// rebuilt on an accepted omegaSlide while the proposal should score over the FIXED params.sub (TS
// pruneGraftAlignForward scores the realign under params.sub, mcmc-runner.ts:3160) ⇒ the two Qs DIFFER once
// ω drifts, so the nniAlign realign-proposal density (hence logHR + accept + final MSA/topology) diverges.
// Forcing the realign path (realignOnlyWhenNecessary:false) + a drifting ω (omegaSlide) exposes it.
describe('§90A audit-fix — GY94 × nniAlign realign-proposal uses BASE prop_q == runMCMC', () => {
  const mod = getWasmModuleSync() as unknown as { engine_move_chain?: (...a: unknown[]) => string } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const SEED = 90190, N = 120;
  const mtName = (t: number) => (t === 0 ? 'treeScale' : t === 1 ? 'branchSlide' : t === 10 ? 'nni' : t === 11 ? 'nniAlign' : 'termOperator');
  // RESOLVED (task #91) — the residual was a TEST-CONFIG OMISSION, NOT an engine bug (the
  // retracted-divergence class: bandWidth / subtreeExpansionProb omissions, doc/findings/
  // rust-port-realign-loghr-inf-divergence-2026-09-25.md).  Component instrumentation (AlignNodes
  // forward-input bit-checksums, both tiers) proved EVERY input to `build_probspace_forward_matrix`
  // bit-identical (seqm, seqx, log_trans, log_sub emission, log_ins, log_del, ell) yet logProb/logFwd
  // diverged 3.4e-3 — because TS's realign ran `ProbspaceBackedForward` over a `minimal-pins` envelope
  // [[0,0]..[4,4]] while the engine ran the FULL forward.  Root cause: the nniAlign move dispatch
  // (ts/moves/core-moves.ts) reads `config.minimalRealignEnvelope ?? true`, so a runMCMC config that
  // OMITS the field resolves it to TRUE and pins the persistent columns — but a real CLI run coerces the
  // opt-in default to FALSE (run-analysis.ts), and the engine deferred the F2.10 minimal-env port
  // (CLAUDE.md "Remaining P2").  Pinning `minimalRealignEnvelope: false` (the CLI default) makes TS use the
  // full WASM forward (envcoords=null) ⇒ bit-identical to the engine.  The #90A prop_q fix is still
  // exercised (GY94 base≠current, realignOnlyWhenNecessary:false forces the realign).
  for (const cse of GY94_CASES) {
    test(`${cse.name}: treeScale+branchSlide+omegaSlide+nniAlign(realign) matches runMCMC`, async () => {
      const h0 = cse.hist();
      const Q0 = buildGY94RateMatrix(GY94_INIT_OMEGA, GY94_INIT_KAPPA, GY94_FREQS, true);
      const base: TKF92Params = { sub: Q0, indel: INDEL };
      const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
      let finalH: History = h0;
      const result = await runMCMC(h0, {
        seed: SEED, numIterations: N, params: base,
        moveWeights: { treeScale: 1, branchSlide: 1, nniAlign: 1 },
        priorTerms: [gy94Term(false)],                       // omega-only (κ fixed) — ω drift is the driver
        realignOnlyWhenNecessary: false,                     // FORCE the realign (NNIA) path, never downgrade to NNI
        minimalRealignEnvelope: false,                       // #91: the CLI default (run-analysis coerces the opt-in to false);
                                                             // the nniAlign move dispatch's `?? true` would otherwise pin the
                                                             // persistent columns, which the engine's (deferred) minimal-env port lacks
        bandWidth: Infinity, subtreeExpansionProb: 0.5, reattachAttach: 'uniform', maxInternalSeqLenRatio: 2,
        thinning: 1, burnIn: 0, logScaleBound: 0.1, skipSampledHistoriesStorage: true,
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        onProposal: (_a: any, _b: any, _iter: number, moveType: string, accepted: boolean, _c: any, _d: any, logHR?: number) => { rec.push({ moveType, logHR: logHR ?? -Infinity, accepted }); },
        onSample: (h: History) => { finalH = h; },
      } as any);
      expect(rec.length).toBe(N);
      const { q, pi } = qFlatAndPi(Q0);
      // wNni=0, wNnia=1, realignOnly=FALSE; gy94ModelJsonFor(false) (ω-only).
      const out = JSON.parse(mod.engine_move_chain!(serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N, 1, 1, 0.1, 0, 0, 0, 0, 0, 0, 0, 0, 0.5, 0, 2, Infinity, Infinity, 0, 4, 1, 0, 0, 1, false, '', '', gy94ModelJsonFor(false), new Uint32Array(0), new Uint32Array(0), '', false, '', '', '', '', '', '', '', '', '', '', '', Infinity, false, 0, false, '', '', '')) as {
        trace: { move_type: number; log_hr: number; accepted: boolean }[];
        final_branch_lengths: [number, number, number][];
        final_pairwise: [number, number, number[][]][];
        final_gy94: [number, number] | null;
      };
      expect(out.trace.length).toBe(N);
      let maxHR = 0, mtMismatch = 0, accMismatch = 0, nNnia = 0, nNniaAcc = 0, nOmega = 0;
      const divList: string[] = [];
      for (let i = 0; i < N; i++) {
        if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
        if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
        if (Number.isFinite(out.trace[i].log_hr) && Number.isFinite(rec[i].logHR)) maxHR = Math.max(maxHR, Math.abs(out.trace[i].log_hr - rec[i].logHR));
        else if (Number.isFinite(out.trace[i].log_hr) !== Number.isFinite(rec[i].logHR)) accMismatch++;
        if (out.trace[i].move_type === 11) { nNnia++; if (out.trace[i].accepted) nNniaAcc++; }
        if (out.trace[i].move_type === 16) nOmega++;
        const d = Math.abs(out.trace[i].log_hr - rec[i].logHR);
        if (d > 1e-9 && divList.length < 10) divList.push(`i${i}/mt${out.trace[i].move_type}/${out.trace[i].accepted ? 'A' : 'R'}/eng${out.trace[i].log_hr.toExponential(3)}/ts${rec[i].logHR.toExponential(3)}/Δ${d.toExponential(2)}`);
      }
      // eslint-disable-next-line no-console
      console.log(`[gy94-nniAlign DIVS ${cse.name}] ${divList.join(' ')}`);
      const tsOmega = (result.finalExtra.get('codon.omega')!.value as number[])[0];
      const maxParam = Math.abs(out.final_gy94![0] - tsOmega);
      const tsBr = new Map<string, number>();
      for (const bk of finalH.tree) { const [a, b] = parseBranch(bk); tsBr.set(`${a},${b}`, finalH.branchLength.get(bk)!); }
      let maxBL = 0; const ruBr = new Map<string, number>();
      for (const [a, b, len] of out.final_branch_lengths) ruBr.set(`${a},${b}`, len);
      for (const [key, len] of tsBr) { if (ruBr.has(key)) maxBL = Math.max(maxBL, Math.abs(ruBr.get(key)! - len)); }
      let pwMismatch = 0;
      for (const [lo, hi, pairs] of out.final_pairwise) {
        const al = finalH.pairwise.get(lo, hi); const tsPairs = al ? al.getPairs() : [];
        if (tsPairs.length !== pairs.length || pairs.some((p, i) => p[0] !== tsPairs[i][0] || p[1] !== tsPairs[i][1])) pwMismatch++;
      }
      const moved = Math.abs(out.final_gy94![0] - GY94_INIT_OMEGA);
      // eslint-disable-next-line no-console
      console.log(`[gy94-nniAlign ${cse.name}] N=${N} nniAlign=${nNnia}(acc ${nNniaAcc}) omega=${nOmega} mtMis=${mtMismatch} accMis=${accMismatch} maxHRΔ=${maxHR.toExponential(2)} maxωΔ=${maxParam.toExponential(2)} maxBLΔ=${maxBL.toExponential(2)} pwMis=${pwMismatch} ω=${out.final_gy94![0].toFixed(3)}`);
      expect(mtMismatch).toBe(0);
      expect(accMismatch).toBe(0);
      expect(maxHR).toBe(0);         // prop_q threaded into nni_move_impl ⇒ nniAlign realign proposal bit-identical
      expect(maxParam).toBe(0);
      expect(maxBL).toBe(0);
      expect(pwMismatch).toBe(0);
      expect(nNnia).toBeGreaterThan(0);   // nniAlign actually fired (the realign path)
      expect(moved).toBeGreaterThan(1e-6); // ω drifted off base (so prop_q ≠ q — non-vacuous)
    });
  }
});

// §90D AUDIT-3 — moveWeightOverrides: MixFrag sets {indelRSlide:0} (the base TKF92 `r` is inert under the
// fragment-type mixture).  TS excludes the r-slide from the selection pool (weight 0); the engine kept the
// raw w_r (default 1) ⇒ under `--mixfrag --sample-indel` the engine fires an r-slide TS never selects AND
// carries an extra w_r in `total` ⇒ selection desync from iteration 0.  Fix: zero w_r when mixfrag owns
// the indel factor (push (4, 0.0)).  κ/rate keep their weights.
describe('§90D audit-fix — MixFrag × sample-indel zeroes the r-slide (moveWeightOverrides) == runMCMC', () => {
  const mod = getWasmModuleSync() as unknown as { engine_move_chain?: (...a: unknown[]) => string } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const SEED = 90490, N = 80, H = 1;
  const mix = MIXFRAG_F2_PFAM;
  const mixfragJson = JSON.stringify(mix);
  const mtName = (t: number) => (t === 0 ? 'treeScale' : t === 1 ? 'branchSlide' : 'termOperator');
  const cases: Array<{ name: string; hist: () => History; rm: () => DenseRateMatrix }> = [
    { name: 'gapped DNA (4-taxon)', hist: gappedDna, rm: dnaGtr },
    { name: 'gapped protein (6-taxon)', hist: gappedProt, rm: protGtr },
    { name: 'gapped protein (8-taxon)', hist: gappedProt8, rm: protGtr },
  ];
  for (const cse of cases) {
    test(`${cse.name}: treeScale+branchSlide+indel(κ/rate/r)+MixFrag matches runMCMC (r-slide inert)`, async () => {
      const h0 = cse.hist();
      const rm = cse.rm();
      const base: TKF92Params = { sub: rm, indel: INDEL };
      const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
      const result = await runMCMC(h0, {
        seed: SEED, numIterations: N, params: base,
        moveWeights: { treeScale: 1, branchSlide: 1 },
        // indelRatesPrior (κ/rate/r slides, default weight 1) + MixFrag: the latter's moveWeightOverrides
        // zeroes indelRSlide ⇒ r-slide inert (collectMoveWeightOverrides, mcmc-runner.ts).
        priorTerms: [indelRatesPrior({ init: { lambda: INDEL.lambda, mu: INDEL.mu, r: INDEL.r }, lambdaPriorRate: H }), mixfragIndelTarget({ mixture: mix })],
        thinning: 1, burnIn: 0, logScaleBound: 0.1, skipSampledHistoriesStorage: true,
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        onProposal: (_a: any, _b: any, _i: number, mt: string, acc: boolean, _c: any, _d: any, logHR?: number) => { rec.push({ moveType: mt, logHR: logHR ?? -Infinity, accepted: acc }); },
      } as any);
      expect(rec.length).toBe(N);
      const { q, pi } = qFlatAndPi(rm);
      // indelH=H, wKappa=1, wRate=1, wR=1 (the engine zeroes w_r internally when mixfrag active); mixfragJson set.
      const out = JSON.parse(mod.engine_move_chain!(serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N, 1, 1, 0.1, 0, H, 1, 1, 1, 0, 0, 0, 0.5, 0, 2, Infinity, Infinity, 0, 4, 1, 0, 0, 0, true, '', '', '', new Uint32Array(0), new Uint32Array(0), '', false, mixfragJson, '', '', '', '', '', '', '', '', '', '', Infinity, false, 0, false, '', '', '')) as {
        trace: { move_type: number; log_hr: number; accepted: boolean }[];
        final_branch_lengths: [number, number, number][];
        final_indel_rates: [number, number, number];
      };
      expect(out.trace.length).toBe(N);
      let maxHR = 0, mtMismatch = 0, accMismatch = 0, nR = 0, nKappa = 0, nRate = 0;
      for (let i = 0; i < N; i++) {
        if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
        if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
        maxHR = Math.max(maxHR, Math.abs(out.trace[i].log_hr - rec[i].logHR));
        if (out.trace[i].move_type === 4) nR++;       // r-slide — MUST be 0 (overridden)
        if (out.trace[i].move_type === 2) nKappa++;
        if (out.trace[i].move_type === 3) nRate++;
      }
      // TS samples λ,μ (κ/rate) but r is pinned (r-slide inert) — compare λ,μ; r stays INDEL.r on both.
      const tsRates = result.finalExtra.get('indel.rates')!.value as number[];
      const maxLM = Math.max(Math.abs(out.final_indel_rates[0] - tsRates[0]), Math.abs(out.final_indel_rates[1] - tsRates[1]));
      const tsBr = new Map<string, number>();
      for (const bk of result.finalHistory.tree) { const [a, b] = parseBranch(bk); tsBr.set(`${a},${b}`, result.finalHistory.branchLength.get(bk)!); }
      let maxBL = 0; const ruBr = new Map<string, number>();
      for (const [a, b, len] of out.final_branch_lengths) ruBr.set(`${a},${b}`, len);
      for (const [key, len] of tsBr) { if (ruBr.has(key)) maxBL = Math.max(maxBL, Math.abs(ruBr.get(key)! - len)); }
      // eslint-disable-next-line no-console
      console.log(`[mixfrag-indel ${cse.name}] N=${N} rSlide=${nR} kappa=${nKappa} rate=${nRate} mtMis=${mtMismatch} accMis=${accMismatch} maxHRΔ=${maxHR.toExponential(2)} maxLMΔ=${maxLM.toExponential(2)} maxBLΔ=${maxBL.toExponential(2)}`);
      expect(nR).toBe(0);            // r-slide NEVER selected (moveWeightOverrides indelRSlide=0) — the fix
      expect(mtMismatch).toBe(0);
      expect(accMismatch).toBe(0);
      expect(maxHR).toBe(0);
      expect(maxLM).toBe(0);
      expect(maxBL).toBe(0);
      expect(nKappa + nRate).toBeGreaterThan(0);  // κ/rate slides DO fire (non-vacuous)
      expect(Math.abs(out.final_indel_rates[2] - INDEL.r)).toBe(0);  // r pinned at its init (slide inert)
    });
  }
});

// ============================================================================
// §A5 (trait-CTMC — Lemey discrete-trait phylogeography) — a treeScale + branchSlide + the FOUR trait
// moves (exchMove 104 / freqMove 105 / rateSlide 106 / indicatorFlip 107) chain over 4/6/8-taxon ×
// DNA/protein == runMCMC.  The trait DATA likelihood (a 'trait-ctmc' LikelihoodFactorOverride tempered
// into cur_ll) depends on the branch lengths (scaled by the clock rate), so treeScale/branchSlide move
// it AND the four trait moves resample the exch/freq simplices (Dirichlet-RW, κ-adapted), the clock rate
// (log-RW, σ-adapted), and the BSSVS route indicators (single-bit flip).  N=120 (>99) ⇒ the κ/σ
// adaptation fires once at iter 99 ([[rust-port-adaptation-fires-at-iter99]]).  D=3 ⇒ a bit-flip can keep
// the route graph connected ⇒ indicatorFlip is NON-vacuous (not every proposal disconnects → −∞).  Base
// TKF92 (no gtr/indel-sampling/bl-prior/Mode-2) ⇒ the trait term is the sole param-prior family, so
// `trait_prior` lives only in the term-op arms; co-active-family prior-fold (trait × another sampled
// prior) + the --bl-prior-rate/Mode-2 interaction are DEFERRED-BY-NAME (would need trait_prior folded
// into engine_prior at the CLI registration position).
// ============================================================================
describe('P2 §A5 — Rust engine trait-CTMC (Lemey phylogeography) == real runMCMC (exch/freq/rate/indicator)', () => {
  const mod = getWasmModuleSync() as unknown as { engine_move_chain?: (...a: unknown[]) => string } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const SEED = 7731, N = 120;
  const DEMES = ['A', 'B', 'C'], D = 3, nExch = 3;
  const EXCH0 = [0.5, 0.3, 0.2], FREQ0 = [0.5, 0.3, 0.2], RATE0 = 1.0;
  const EXCH_KAPPA = 100, FREQ_KAPPA = 100, RATE_SIGMA = 0.3, POISSON = D - 1;
  for (const cse of CASES) {
    test(`${cse.name}: ${N}-iter treeScale+branchSlide+trait{exch,freq,rate,indicator} matches runMCMC`, async () => {
      const h0base = cse.hist();
      const rm = cse.rm();
      const leaves = [...GetTreeNodes(h0base.tree)].filter((n) => degree(n, h0base.tree) === 1).sort((a, b) => a - b);
      const demeMap = new Map<number, unknown>(leaves.map((n, i) => [n, DEMES[i % D]]));
      const h0: History = { ...h0base, leafAnnotations: new Map([['phylogeography.deme', demeMap]]) };
      const leafTrait = leafDemes(h0, 'phylogeography.deme', DEMES); // Map<Node,number>
      // Seed the trait slots via resumeExtra ⇒ the term's sampleInitial is SKIPPED (no rng) ⇒ the TS rng
      // stream matches the engine (which takes init as input, draws no rng).
      const resumeExtra = new Map<string, StateSlot>([
        ['trait.exchangeabilities', { kind: 'RealArray', value: [...EXCH0] }],
        ['trait.frequencies', { kind: 'RealArray', value: [...FREQ0] }],
        ['trait.rate', { kind: 'RealArray', value: [RATE0] }],
        ['trait.indicators', { kind: 'IntegerArray', value: new Array<number>(nExch).fill(1) }],
      ]);
      const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
      const result = await runMCMC(h0, {
        seed: SEED, numIterations: N, params: { sub: rm, indel: INDEL },
        moveWeights: { treeScale: 1, branchSlide: 1 },
        priorTerms: [traitCTMCTerm({
          states: DEMES, init: { exchangeabilities: EXCH0, frequencies: FREQ0, rate: RATE0 },
          exchKappa: EXCH_KAPPA, freqKappa: FREQ_KAPPA, rateSigma: RATE_SIGMA,
          bssvs: true, bssvsPoissonMean: POISSON,
        })],
        resumeExtra, thinning: 1, burnIn: 0, logScaleBound: 0.1, skipSampledHistoriesStorage: true,
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        onProposal: (_a: any, _b: any, _iter: number, moveType: string, accepted: boolean, _c: any, _d: any, logHR?: number) => { rec.push({ moveType, logHR: logHR ?? -Infinity, accepted }); },
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
      } as any);
      expect(rec.length).toBe(N);
      const { q, pi } = qFlatAndPi(rm);
      const leafTraitArr = [...leafTrait.entries()].map(([n, d]) => [n, d]);
      const traitJson = JSON.stringify({
        d: D, exch: EXCH0, freq: FREQ0, rate: RATE0, indicators: new Array<number>(nExch).fill(1),
        leaf_trait: leafTraitArr, poisson_mean: POISSON,
        exch_kappa: EXCH_KAPPA, freq_kappa: FREQ_KAPPA, rate_sigma: RATE_SIGMA,
        w_exch: 1, w_freq: 1, w_rate: 1, w_bssvs: 1,
      });
      const out = JSON.parse(mod.engine_move_chain!(serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N, 1, 1, 0.1, 0, 0, 0, 0, 0, 0, 0, 0, 0.5, 0, 2, Infinity, Infinity, 0, 4, 1, 0, 0, 0, true, '', '', '', new Uint32Array(0), new Uint32Array(0), '', false, '', '', '', '', '', '', '', '', '', '', '', Infinity, false, 0, false, '', '', traitJson)) as {
        trace: { move_type: number; log_hr: number; accepted: boolean }[];
        final_branch_lengths: [number, number, number][];
        final_trait: [number[], number[], number, number[] | null];
      };
      expect(out.trace.length).toBe(N);
      const mtName = (t: number) => (t === 0 ? 'treeScale' : t === 1 ? 'branchSlide' : 'termOperator');
      let maxHR = 0, mtMismatch = 0, accMismatch = 0, nAcc = 0;
      const codeCounts: Record<number, number> = {};
      for (let i = 0; i < N; i++) {
        codeCounts[out.trace[i].move_type] = (codeCounts[out.trace[i].move_type] ?? 0) + 1;
        if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
        if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
        if (Number.isFinite(out.trace[i].log_hr) && Number.isFinite(rec[i].logHR)) maxHR = Math.max(maxHR, Math.abs(out.trace[i].log_hr - rec[i].logHR));
        else if (Number.isFinite(out.trace[i].log_hr) !== Number.isFinite(rec[i].logHR)) accMismatch++;
        if (out.trace[i].accepted) nAcc++;
      }
      const tsExch = result.finalExtra.get('trait.exchangeabilities')!.value as number[];
      const tsFreq = result.finalExtra.get('trait.frequencies')!.value as number[];
      const tsRate = (result.finalExtra.get('trait.rate')!.value as number[])[0];
      const tsInd = result.finalExtra.get('trait.indicators')!.value as number[];
      const [eExch, eFreq, eRate, eInd] = out.final_trait;
      let maxParam = Math.abs(eRate - tsRate);
      for (let k = 0; k < D; k++) maxParam = Math.max(maxParam, Math.abs(eFreq[k] - tsFreq[k]));
      for (let k = 0; k < nExch; k++) maxParam = Math.max(maxParam, Math.abs(eExch[k] - tsExch[k]));
      let indMismatch = 0; for (let k = 0; k < nExch; k++) if ((eInd?.[k] ?? -1) !== tsInd[k]) indMismatch++;
      const tsFinalBL = [...result.finalHistory.tree]
        .map((bk) => { const [a, b] = parseBranch(bk); return [a, b, result.finalHistory.branchLength.get(bk)!] as [number, number, number]; })
        .sort((x, y) => (x[0] - y[0]) || (x[1] - y[1]));
      let maxBL = 0; for (let i = 0; i < tsFinalBL.length; i++) maxBL = Math.max(maxBL, Math.abs(out.final_branch_lengths[i][2] - tsFinalBL[i][2]));
      const c104 = (codeCounts[104] ?? 0) > 0, c105 = (codeCounts[105] ?? 0) > 0, c106 = (codeCounts[106] ?? 0) > 0, c107 = (codeCounts[107] ?? 0) > 0;
      const moved = Math.abs(eRate - RATE0) + EXCH0.reduce((s, v, k) => s + Math.abs(tsExch[k] - v), 0) + FREQ0.reduce((s, v, k) => s + Math.abs(tsFreq[k] - v), 0);
      // eslint-disable-next-line no-console
      console.log(`[engine-trait ${cse.name}] N=${N} accepted=${nAcc} codes=${JSON.stringify(codeCounts)} mtMismatch=${mtMismatch} accMismatch=${accMismatch} maxHRΔ=${maxHR.toExponential(2)} maxParamΔ=${maxParam.toExponential(2)} indMismatch=${indMismatch} maxBLΔ=${maxBL.toExponential(2)} moved=${moved.toExponential(2)} tsRate=${tsRate.toFixed(4)} tsInd=${JSON.stringify(tsInd)}`);
      expect(mtMismatch).toBe(0); expect(accMismatch).toBe(0); expect(maxHR).toBe(0);
      expect(maxParam).toBe(0); expect(indMismatch).toBe(0); expect(maxBL).toBe(0);
      expect(nAcc).toBeGreaterThan(0);
      expect(c104).toBe(true); expect(c105).toBe(true); expect(c106).toBe(true); expect(c107).toBe(true);
      expect(moved).toBeGreaterThan(1e-6);
    });
  }
});

// ============================================================================
// §A5b (trait-CTMC × reattachMtm) — closes the adversarial-review M3 coverage gap: the §A5 gate runs only
// treeScale+branchSlide (branch-length moves), so the trait data-LL's dependence on the TREE TOPOLOGY and
// the leaf_trait node-id stability across a regraft were untested.  This adds reattachMtm (K=4, uniform
// attach ⇒ the MTM candidate WEIGHT is substitution-only, bit-identical in both tiers; the trait factor
// enters only the final Δtarget via new_ll/cur_ll, which both include it).  Every reattach move's logHR
// (incl. the trait Δtarget on the PROPOSED changed topology) must match runMCMC, AND the final topology +
// MSA + branch lengths + trait params must be bit-identical.  Still base TKF92 (no bl-prior/gtr/Mode-2) ⇒
// the engine_prior trait-fold deferral (M2) stays inert here (a topology move's engine_prior(h')−engine_
// prior(h) = 0, and the constant trait_prior cancels exactly).
// ============================================================================
describe('P2 §A5b — Rust engine trait-CTMC × reattachMtm == real runMCMC (trait-LL under topology change)', () => {
  const mod = getWasmModuleSync() as unknown as { engine_move_chain?: (...a: unknown[]) => string } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const SEED = 4517, N = 120;
  const DEMES = ['A', 'B', 'C'], D = 3, nExch = 3;
  const EXCH0 = [0.5, 0.3, 0.2], FREQ0 = [0.5, 0.3, 0.2], RATE0 = 1.0;
  const EXCH_KAPPA = 100, FREQ_KAPPA = 100, RATE_SIGMA = 0.3, POISSON = D - 1;
  for (const cse of CASES) {
    test(`${cse.name}: ${N}-iter treeScale+branchSlide+reattachMtm+trait{exch,freq,rate,ind} matches runMCMC`, async () => {
      const h0base = cse.hist();
      const rm = cse.rm();
      const leaves = [...GetTreeNodes(h0base.tree)].filter((n) => degree(n, h0base.tree) === 1).sort((a, b) => a - b);
      const demeMap = new Map<number, unknown>(leaves.map((n, i) => [n, DEMES[i % D]]));
      const h0: History = { ...h0base, leafAnnotations: new Map([['phylogeography.deme', demeMap]]) };
      const leafTrait = leafDemes(h0, 'phylogeography.deme', DEMES);
      const resumeExtra = new Map<string, StateSlot>([
        ['trait.exchangeabilities', { kind: 'RealArray', value: [...EXCH0] }],
        ['trait.frequencies', { kind: 'RealArray', value: [...FREQ0] }],
        ['trait.rate', { kind: 'RealArray', value: [RATE0] }],
        ['trait.indicators', { kind: 'IntegerArray', value: new Array<number>(nExch).fill(1) }],
      ]);
      const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
      const result = await runMCMC(h0, {
        seed: SEED, numIterations: N, params: { sub: rm, indel: INDEL },
        moveWeights: { treeScale: 1, branchSlide: 1, reattachMtm: 1 },
        bandWidth: Infinity, pendantSigma: 1, reattachAttach: 'uniform',
        priorTerms: [traitCTMCTerm({
          states: DEMES, init: { exchangeabilities: EXCH0, frequencies: FREQ0, rate: RATE0 },
          exchKappa: EXCH_KAPPA, freqKappa: FREQ_KAPPA, rateSigma: RATE_SIGMA,
          bssvs: true, bssvsPoissonMean: POISSON,
        })],
        resumeExtra, thinning: 1, burnIn: 0, logScaleBound: 0.1, skipSampledHistoriesStorage: true,
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        onProposal: (_a: any, _b: any, _iter: number, moveType: string, accepted: boolean, _c: any, _d: any, logHR?: number) => { rec.push({ moveType, logHR: logHR ?? -Infinity, accepted }); },
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
      } as any);
      expect(rec.length).toBe(N);
      const { q, pi } = qFlatAndPi(rm);
      const leafTraitArr = [...leafTrait.entries()].map(([n, d]) => [n, d]);
      const traitJson = JSON.stringify({
        d: D, exch: EXCH0, freq: FREQ0, rate: RATE0, indicators: new Array<number>(nExch).fill(1),
        leaf_trait: leafTraitArr, poisson_mean: POISSON,
        exch_kappa: EXCH_KAPPA, freq_kappa: FREQ_KAPPA, rate_sigma: RATE_SIGMA,
        w_exch: 1, w_freq: 1, w_rate: 1, w_bssvs: 1,
      });
      // wReattach (pos 25) = 1, reattachK=4, pendantSigma=1, attachBeta=0 (uniform); everything else as §A5.
      const out = JSON.parse(mod.engine_move_chain!(serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N, 1, 1, 0.1, 0, 0, 0, 0, 0, 0, 0, 0, 0.5, 0, 2, Infinity, Infinity, 1, 4, 1, 0, 0, 0, true, '', '', '', new Uint32Array(0), new Uint32Array(0), '', false, '', '', '', '', '', '', '', '', '', '', '', Infinity, false, 0, false, '', '', traitJson)) as {
        trace: { move_type: number; log_hr: number; accepted: boolean }[];
        final_branch_lengths: [number, number, number][];
        final_pairwise: [number, number, number[][]][];
        final_trait: [number[], number[], number, number[] | null];
      };
      expect(out.trace.length).toBe(N);
      const mtName = (t: number) => (t === 0 ? 'treeScale' : t === 1 ? 'branchSlide' : t === 9 ? 'reattachMtm' : 'termOperator');
      let maxHR = 0, mtMismatch = 0, accMismatch = 0, nAcc = 0, nReattachAcc = 0;
      const codeCounts: Record<number, number> = {};
      for (let i = 0; i < N; i++) {
        codeCounts[out.trace[i].move_type] = (codeCounts[out.trace[i].move_type] ?? 0) + 1;
        if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
        if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
        if (Number.isFinite(out.trace[i].log_hr) && Number.isFinite(rec[i].logHR)) maxHR = Math.max(maxHR, Math.abs(out.trace[i].log_hr - rec[i].logHR));
        else if (Number.isFinite(out.trace[i].log_hr) !== Number.isFinite(rec[i].logHR)) accMismatch++;
        if (out.trace[i].accepted) nAcc++;
        if (out.trace[i].move_type === 9 && out.trace[i].accepted) nReattachAcc++;
      }
      const tsExch = result.finalExtra.get('trait.exchangeabilities')!.value as number[];
      const tsFreq = result.finalExtra.get('trait.frequencies')!.value as number[];
      const tsRate = (result.finalExtra.get('trait.rate')!.value as number[])[0];
      const tsInd = result.finalExtra.get('trait.indicators')!.value as number[];
      const [eExch, eFreq, eRate, eInd] = out.final_trait;
      let maxParam = Math.abs(eRate - tsRate);
      for (let k = 0; k < D; k++) maxParam = Math.max(maxParam, Math.abs(eFreq[k] - tsFreq[k]));
      for (let k = 0; k < nExch; k++) maxParam = Math.max(maxParam, Math.abs(eExch[k] - tsExch[k]));
      let indMismatch = 0; for (let k = 0; k < nExch; k++) if ((eInd?.[k] ?? -1) !== tsInd[k]) indMismatch++;
      // final branch lengths keyed by (lo,hi) — validates topology (key set) + lengths together.
      const tsFinalBL = [...result.finalHistory.tree]
        .map((bk) => { const [a, b] = parseBranch(bk); return [a, b, result.finalHistory.branchLength.get(bk)!] as [number, number, number]; })
        .sort((x, y) => (x[0] - y[0]) || (x[1] - y[1]));
      let maxBL = 0, blKeyMismatch = 0;
      if (out.final_branch_lengths.length !== tsFinalBL.length) blKeyMismatch++;
      for (let i = 0; i < Math.min(out.final_branch_lengths.length, tsFinalBL.length); i++) {
        if (out.final_branch_lengths[i][0] !== tsFinalBL[i][0] || out.final_branch_lengths[i][1] !== tsFinalBL[i][1]) blKeyMismatch++;
        maxBL = Math.max(maxBL, Math.abs(out.final_branch_lengths[i][2] - tsFinalBL[i][2]));
      }
      // final MSA (every branch's pairwise) vs the runner (reattachMtm realigns).
      let pwMismatch = 0;
      for (const [lo, hi, pairs] of out.final_pairwise) {
        const al = result.finalHistory.pairwise.get(lo, hi);
        const tsPairs = al ? al.getPairs() : [];
        if (tsPairs.length !== pairs.length || pairs.some((p, i) => p[0] !== tsPairs[i][0] || p[1] !== tsPairs[i][1])) pwMismatch++;
      }
      const c9 = (codeCounts[9] ?? 0) > 0, c104 = (codeCounts[104] ?? 0) > 0, c105 = (codeCounts[105] ?? 0) > 0, c106 = (codeCounts[106] ?? 0) > 0, c107 = (codeCounts[107] ?? 0) > 0;
      // eslint-disable-next-line no-console
      console.log(`[engine-trait-reattach ${cse.name}] N=${N} accepted=${nAcc} reattachAcc=${nReattachAcc} codes=${JSON.stringify(codeCounts)} mtMismatch=${mtMismatch} accMismatch=${accMismatch} maxHRΔ=${maxHR.toExponential(2)} maxParamΔ=${maxParam.toExponential(2)} indMismatch=${indMismatch} blKeyMismatch=${blKeyMismatch} maxBLΔ=${maxBL.toExponential(2)} pwMismatch=${pwMismatch}`);
      expect(mtMismatch).toBe(0); expect(accMismatch).toBe(0);
      // EXACTLY 0 — the reattach × trait logHR is bit-identical.  (An earlier ~1e-13 residual was NOT a
      // machine-precision floor but two faithful-port gaps, both now fixed to match TS: (1) the trait factor
      // must DISABLE the carried-CLV weight fast-path [TS gates useFastLogSub on factorOverrides.size===0, and
      // the trait override lives in factorOverrides] → both tiers use the full peel; (2) the reattach WEIGHT
      // prior must include trait_prior [TS's weight prior is the full priorLogProb(H'); constant across the
      // reattach but non-cancelling through the K-trial logSumExp — the Class-E pattern].)
      expect(maxHR).toBe(0);
      expect(maxParam).toBe(0); expect(indMismatch).toBe(0); expect(blKeyMismatch).toBe(0); expect(maxBL).toBe(0); expect(pwMismatch).toBe(0);
      expect(nAcc).toBeGreaterThan(0);
      expect(c9).toBe(true); // reattachMtm FIRED (trait-LL scored on proposed/changed topologies)
      expect(c104).toBe(true); expect(c105).toBe(true); expect(c106).toBe(true); expect(c107).toBe(true);
    });
  }
});

// ============================================================================
// §A5c — DIRECT-VALUE diagnostic for the trait peel on a SPLICED (evolved) topology.  §A5/§A5b exercise
// the trait moves (which only ever score the h0 topology, since treeScale/branchSlide/reattachMtm's
// candidates differ but §A5 proved the peel on h0 is exactly 0).  §A5b's reattach-move logHR carried a
// ~1e-13 residual; this gate bisects it: run a short reattachMtm chain to get an EVOLVED (spliced)
// finalHistory, then compare `engine_trait_loglik(finalHistory)` to TS `traitLogLikelihood(finalHistory)`.
// Exactly 0 ⇒ the trait peel is bit-identical on spliced topologies (residual is in the reattach WEIGHT
// fold); nonzero ⇒ the trait peel itself diverges on spliced topologies (the canary to chase).
// ============================================================================
describe('P2 §A5c — Rust engine_trait_loglik == TS traitLogLikelihood on an EVOLVED (spliced) topology', () => {
  const mod = getWasmModuleSync() as unknown as {
    engine_move_chain?: (...a: unknown[]) => string;
    engine_trait_loglik?: (h: string, t: string) => number;
  } | null;
  if (!mod || typeof mod.engine_trait_loglik !== 'function' || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_trait_loglik unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const SEED = 4517, N = 120;
  const DEMES = ['A', 'B', 'C'], D = 3, nExch = 3;
  const EXCH0 = [0.5, 0.3, 0.2], FREQ0 = [0.5, 0.3, 0.2], RATE0 = 1.0;
  const EXCH_KAPPA = 100, FREQ_KAPPA = 100, RATE_SIGMA = 0.3, POISSON = D - 1;
  for (const cse of CASES) {
    test(`${cse.name}: trait-LL on the evolved finalHistory matches TS exactly`, async () => {
      const h0base = cse.hist();
      const rm = cse.rm();
      const leaves = [...GetTreeNodes(h0base.tree)].filter((n) => degree(n, h0base.tree) === 1).sort((a, b) => a - b);
      const demeMap = new Map<number, unknown>(leaves.map((n, i) => [n, DEMES[i % D]]));
      const h0: History = { ...h0base, leafAnnotations: new Map([['phylogeography.deme', demeMap]]) };
      const leafTrait = leafDemes(h0, 'phylogeography.deme', DEMES);
      const resumeExtra = new Map<string, StateSlot>([
        ['trait.exchangeabilities', { kind: 'RealArray', value: [...EXCH0] }],
        ['trait.frequencies', { kind: 'RealArray', value: [...FREQ0] }],
        ['trait.rate', { kind: 'RealArray', value: [RATE0] }],
        ['trait.indicators', { kind: 'IntegerArray', value: new Array<number>(nExch).fill(1) }],
      ]);
      const result = await runMCMC(h0, {
        seed: SEED, numIterations: N, params: { sub: rm, indel: INDEL },
        moveWeights: { treeScale: 1, branchSlide: 1, reattachMtm: 1 },
        bandWidth: Infinity, pendantSigma: 1, reattachAttach: 'uniform',
        priorTerms: [traitCTMCTerm({
          states: DEMES, init: { exchangeabilities: EXCH0, frequencies: FREQ0, rate: RATE0 },
          exchKappa: EXCH_KAPPA, freqKappa: FREQ_KAPPA, rateSigma: RATE_SIGMA, bssvs: true, bssvsPoissonMean: POISSON,
        })],
        resumeExtra, thinning: 1, burnIn: 0, logScaleBound: 0.1, skipSampledHistoriesStorage: true,
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
      } as any);
      const finalHist = result.finalHistory;
      // Re-attach the leaf annotations the cigar round-trip drops (trait-LL reads them).
      const fh: History = finalHist.leafAnnotations ? finalHist : { ...finalHist, leafAnnotations: h0.leafAnnotations };
      const fExch = result.finalExtra.get('trait.exchangeabilities')!.value as number[];
      const fFreq = result.finalExtra.get('trait.frequencies')!.value as number[];
      const fRate = (result.finalExtra.get('trait.rate')!.value as number[])[0];
      const fInd = result.finalExtra.get('trait.indicators')!.value as number[];
      const tsLL = traitLogLikelihood(fh, 'phylogeography.deme', DEMES, fExch, fFreq, fRate, fInd);
      // Engine value: leaf_trait keyed by the final history's leaf node ids (preserved across reattaches).
      const fLeaves = [...GetTreeNodes(fh.tree)].filter((n) => degree(n, fh.tree) === 1);
      const fLeafTrait = [...fLeaves].map((n) => [n, leafTrait.get(n)!]);
      const traitJson = JSON.stringify({ d: D, exch: fExch, freq: fFreq, rate: fRate, indicators: [...fInd], leaf_trait: fLeafTrait, poisson_mean: POISSON });
      const engLL = mod.engine_trait_loglik!(serializeHistory(fh), traitJson);
      const delta = Math.abs(engLL - tsLL);
      // eslint-disable-next-line no-console
      console.log(`[engine-trait-value ${cse.name}] tsLL=${tsLL.toExponential(6)} engLL=${engLL.toExponential(6)} Δ=${delta.toExponential(3)} rate=${fRate.toFixed(4)} ind=${JSON.stringify([...fInd])}`);
      expect(Number.isFinite(tsLL)).toBe(true);
      expect(delta).toBe(0); // trait peel must be bit-identical on spliced topologies (canary)
    });
  }
});

// ============================================================================
// §A5d (trait-CTMC × reattachMtm, LIKELIHOOD-attach) — the CLI PRODUCTION default for reattachMtm is
// `reattachAttach:'likelihood'` (D3), not the uniform corner §A5b uses.  Per faithful-port (validate LIVE
// defaults), this gates trait × the DEFAULT reattach.  The likelihood-attach SELECTION scorer is
// substitution-only (TS `makeCarriedCLVScorer`, byte-identical per D3) and does NOT fold trait, so the
// candidate selection is unaffected by trait; the weight likelihood + weight prior carry trait (the §A5b
// fixes).  Must be EXACTLY 0.00e+0 end-to-end.
// ============================================================================
describe('P2 §A5d — Rust engine trait-CTMC × reattachMtm LIKELIHOOD-attach (CLI default) == real runMCMC', () => {
  const mod = getWasmModuleSync() as unknown as { engine_move_chain?: (...a: unknown[]) => string } | null;
  if (!mod || typeof mod.engine_move_chain !== 'function') {
    test.skip('WASM engine_move_chain unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const SEED = 8820, N = 120, BETA = 0.1;
  const DEMES = ['A', 'B', 'C'], D = 3, nExch = 3;
  const EXCH0 = [0.5, 0.3, 0.2], FREQ0 = [0.5, 0.3, 0.2], RATE0 = 1.0;
  const EXCH_KAPPA = 100, FREQ_KAPPA = 100, RATE_SIGMA = 0.3, POISSON = D - 1;
  for (const cse of CASES) {
    test(`${cse.name}: ${N}-iter treeScale+branchSlide+reattachMtm[likelihood β=${BETA}]+trait matches runMCMC`, async () => {
      const h0base = cse.hist();
      const rm = cse.rm();
      const leaves = [...GetTreeNodes(h0base.tree)].filter((n) => degree(n, h0base.tree) === 1).sort((a, b) => a - b);
      const demeMap = new Map<number, unknown>(leaves.map((n, i) => [n, DEMES[i % D]]));
      const h0: History = { ...h0base, leafAnnotations: new Map([['phylogeography.deme', demeMap]]) };
      const leafTrait = leafDemes(h0, 'phylogeography.deme', DEMES);
      const resumeExtra = new Map<string, StateSlot>([
        ['trait.exchangeabilities', { kind: 'RealArray', value: [...EXCH0] }],
        ['trait.frequencies', { kind: 'RealArray', value: [...FREQ0] }],
        ['trait.rate', { kind: 'RealArray', value: [RATE0] }],
        ['trait.indicators', { kind: 'IntegerArray', value: new Array<number>(nExch).fill(1) }],
      ]);
      const rec: { moveType: string; logHR: number; accepted: boolean }[] = [];
      const result = await runMCMC(h0, {
        seed: SEED, numIterations: N, params: { sub: rm, indel: INDEL },
        moveWeights: { treeScale: 1, branchSlide: 1, reattachMtm: 1 },
        bandWidth: Infinity, pendantSigma: 1, reattachAttach: 'likelihood', reattachAttachBeta: BETA,
        priorTerms: [traitCTMCTerm({
          states: DEMES, init: { exchangeabilities: EXCH0, frequencies: FREQ0, rate: RATE0 },
          exchKappa: EXCH_KAPPA, freqKappa: FREQ_KAPPA, rateSigma: RATE_SIGMA, bssvs: true, bssvsPoissonMean: POISSON,
        })],
        resumeExtra, thinning: 1, burnIn: 0, logScaleBound: 0.1, skipSampledHistoriesStorage: true,
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        onProposal: (_a: any, _b: any, _iter: number, moveType: string, accepted: boolean, _c: any, _d: any, logHR?: number) => { rec.push({ moveType, logHR: logHR ?? -Infinity, accepted }); },
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
      } as any);
      expect(rec.length).toBe(N);
      const { q, pi } = qFlatAndPi(rm);
      const leafTraitArr = [...leafTrait.entries()].map(([n, d]) => [n, d]);
      const traitJson = JSON.stringify({
        d: D, exch: EXCH0, freq: FREQ0, rate: RATE0, indicators: new Array<number>(nExch).fill(1),
        leaf_trait: leafTraitArr, poisson_mean: POISSON, exch_kappa: EXCH_KAPPA, freq_kappa: FREQ_KAPPA, rate_sigma: RATE_SIGMA,
        w_exch: 1, w_freq: 1, w_rate: 1, w_bssvs: 1,
      });
      // wReattach(25)=1, reattachK(26)=4, pendantSigma(27)=1, attachBeta(28)=BETA (likelihood attach).
      const out = JSON.parse(mod.engine_move_chain!(serializeHistory(h0), q, pi, INDEL.lambda, INDEL.mu, INDEL.r, SEED, N, 1, 1, 0.1, 0, 0, 0, 0, 0, 0, 0, 0, 0.5, 0, 2, Infinity, Infinity, 1, 4, 1, BETA, 0, 0, true, '', '', '', new Uint32Array(0), new Uint32Array(0), '', false, '', '', '', '', '', '', '', '', '', '', '', Infinity, false, 0, false, '', '', traitJson)) as {
        trace: { move_type: number; log_hr: number; accepted: boolean }[];
        final_branch_lengths: [number, number, number][];
        final_pairwise: [number, number, number[][]][];
        final_trait: [number[], number[], number, number[] | null];
      };
      expect(out.trace.length).toBe(N);
      const mtName = (t: number) => (t === 0 ? 'treeScale' : t === 1 ? 'branchSlide' : t === 9 ? 'reattachMtm' : 'termOperator');
      let maxHR = 0, mtMismatch = 0, accMismatch = 0, nAcc = 0;
      const codeCounts: Record<number, number> = {};
      for (let i = 0; i < N; i++) {
        codeCounts[out.trace[i].move_type] = (codeCounts[out.trace[i].move_type] ?? 0) + 1;
        if (mtName(out.trace[i].move_type) !== rec[i].moveType) mtMismatch++;
        if (out.trace[i].accepted !== rec[i].accepted) accMismatch++;
        if (Number.isFinite(out.trace[i].log_hr) && Number.isFinite(rec[i].logHR)) maxHR = Math.max(maxHR, Math.abs(out.trace[i].log_hr - rec[i].logHR));
        else if (Number.isFinite(out.trace[i].log_hr) !== Number.isFinite(rec[i].logHR)) accMismatch++;
        if (out.trace[i].accepted) nAcc++;
      }
      const tsExch = result.finalExtra.get('trait.exchangeabilities')!.value as number[];
      const tsFreq = result.finalExtra.get('trait.frequencies')!.value as number[];
      const tsRate = (result.finalExtra.get('trait.rate')!.value as number[])[0];
      const tsInd = result.finalExtra.get('trait.indicators')!.value as number[];
      const [eExch, eFreq, eRate, eInd] = out.final_trait;
      let maxParam = Math.abs(eRate - tsRate);
      for (let k = 0; k < D; k++) maxParam = Math.max(maxParam, Math.abs(eFreq[k] - tsFreq[k]));
      for (let k = 0; k < nExch; k++) maxParam = Math.max(maxParam, Math.abs(eExch[k] - tsExch[k]));
      let indMismatch = 0; for (let k = 0; k < nExch; k++) if ((eInd?.[k] ?? -1) !== tsInd[k]) indMismatch++;
      const tsFinalBL = [...result.finalHistory.tree]
        .map((bk) => { const [a, b] = parseBranch(bk); return [a, b, result.finalHistory.branchLength.get(bk)!] as [number, number, number]; })
        .sort((x, y) => (x[0] - y[0]) || (x[1] - y[1]));
      let maxBL = 0, blKeyMismatch = 0;
      if (out.final_branch_lengths.length !== tsFinalBL.length) blKeyMismatch++;
      for (let i = 0; i < Math.min(out.final_branch_lengths.length, tsFinalBL.length); i++) {
        if (out.final_branch_lengths[i][0] !== tsFinalBL[i][0] || out.final_branch_lengths[i][1] !== tsFinalBL[i][1]) blKeyMismatch++;
        maxBL = Math.max(maxBL, Math.abs(out.final_branch_lengths[i][2] - tsFinalBL[i][2]));
      }
      let pwMismatch = 0;
      for (const [lo, hi, pairs] of out.final_pairwise) {
        const al = result.finalHistory.pairwise.get(lo, hi);
        const tsPairs = al ? al.getPairs() : [];
        if (tsPairs.length !== pairs.length || pairs.some((p, i) => p[0] !== tsPairs[i][0] || p[1] !== tsPairs[i][1])) pwMismatch++;
      }
      const c9 = (codeCounts[9] ?? 0) > 0;
      // eslint-disable-next-line no-console
      console.log(`[engine-trait-reattach-L ${cse.name}] N=${N} accepted=${nAcc} codes=${JSON.stringify(codeCounts)} mtMismatch=${mtMismatch} accMismatch=${accMismatch} maxHRΔ=${maxHR.toExponential(2)} maxParamΔ=${maxParam.toExponential(2)} indMismatch=${indMismatch} blKeyMismatch=${blKeyMismatch} maxBLΔ=${maxBL.toExponential(2)} pwMismatch=${pwMismatch}`);
      expect(mtMismatch).toBe(0); expect(accMismatch).toBe(0); expect(maxHR).toBe(0);
      expect(maxParam).toBe(0); expect(indMismatch).toBe(0); expect(blKeyMismatch).toBe(0); expect(maxBL).toBe(0); expect(pwMismatch).toBe(0);
      expect(nAcc).toBeGreaterThan(0); expect(c9).toBe(true);
    });
  }
});
