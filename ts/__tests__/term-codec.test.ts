/**
 * Phase 0 of the worker-term-serialization refactor: a `LogTargetTermSpec` is
 * plain data (structured-clone-safe), and `buildTerm` reconstructs a term
 * behaviourally identical to the direct factory call.  The worker-boundary
 * guarantee is the clone test: `buildTerm(structuredClone(spec))` must match
 * `buildTerm(spec)` — that is exactly what a worker thread does.
 */
import { buildTerm, assertCloneableTermSpec, LogTargetTermSpec, BuildTermContext } from '../term-codec';
import { gtrBlockGibbsPrior } from '../substmodels/gtr-blockgibbs';
import { cMixtureBlockGibbsPrior } from '../substmodels/cmixture';
import { indelRatesPrior } from '../substmodels/indel-rates';
import { gammaIidRateMixture } from '../substmodels/gamma';
import { invariableSitesPrior } from '../substmodels/invariable';
import { columnCRPCap2Prior } from '../cluster/column-crp';
import { columnDynfieldPrior } from '../cluster/column-dynfield';
import { exponentialBranchLengthPrior } from '../priors';
import { TKF92Params, buildGtrRateMatrix } from '../tkf';
import { DenseRateMatrix, BlockyRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { StateSlot, ChainState } from '../priors';
import { History } from '../history';
import { seededRNG } from '../rng';

const dna: Alphabet = ['A', 'C', 'G', 'T'];

function dnaBase(): TKF92Params {
  const pi = [0.2, 0.3, 0.3, 0.2];
  const Q = new DenseRateMatrix(createDummyAlphabetMapping(dna), pi);
  for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) Q.setRate(i, j, pi[j]);
  Q.setNegativeDiagonal();
  return { sub: Q, indel: { lambda: 0.01, mu: 0.011, r: 0.5 } } as TKF92Params;
}

// A 2-class DNA profile mixture (shared exch, two per-class equilibria) — the
// BlockyRateMatrix base the C-mixture sampler requires.
const CMIX_EXCH = [1.0, 2.5, 0.6, 0.9, 1.1, 0.7];
const CMIX_PIA = [0.15, 0.30, 0.35, 0.20];
const CMIX_PIB = [0.40, 0.18, 0.22, 0.20];
function blockyBase(): TKF92Params {
  const dense = new DenseRateMatrix(createDummyAlphabetMapping(dna));
  const blocky = new BlockyRateMatrix(
    [buildGtrRateMatrix(CMIX_EXCH, CMIX_PIA, dense, false), buildGtrRateMatrix(CMIX_EXCH, CMIX_PIB, dense, false)],
    [0.4, 0.6],
  );
  return { sub: blocky, indel: { lambda: 0.01, mu: 0.011, r: 0.5 } } as TKF92Params;
}

// A history the param terms' logProb never reads (they read only `extra` slots),
// so an empty stand-in suffices for those terms.
const dummyHistory = {} as History;

describe('term-codec: spec → buildTerm round-trip', () => {
  const base = dnaBase();

  // (specFactory, directFactory, ctx) triples whose logProb depends only on the
  // term's OWN slots — so a single sampleInitial draw drives both for comparison.
  const cases: { name: string; spec: LogTargetTermSpec; direct: () => ReturnType<typeof buildTerm>; ctx: BuildTermContext }[] = [
    {
      name: 'gtrBlockGibbs',
      spec: { type: 'gtrBlockGibbs', opts: { freqBlockSize: 3, freqConc: 50, exchWeight: 0.5, normalize: true } },
      direct: () => gtrBlockGibbsPrior(base, { freqBlockSize: 3, freqConc: 50, exchWeight: 0.5, normalize: true }),
      ctx: { base },
    },
    {
      name: 'cMixtureBlockGibbs',
      spec: {
        type: 'cMixtureBlockGibbs',
        opts: { weightExch: 0.5, profileBlockSize: 3, profileConc: 50, normalize: false,
          init: { weights: [0.4, 0.6], frequencies: [...CMIX_PIA, ...CMIX_PIB], exchangeabilities: [...CMIX_EXCH] } },
      },
      direct: () => cMixtureBlockGibbsPrior(blockyBase(), { weightExch: 0.5, profileBlockSize: 3, profileConc: 50, normalize: false,
        init: { weights: [0.4, 0.6], frequencies: [...CMIX_PIA, ...CMIX_PIB], exchangeabilities: [...CMIX_EXCH] } }),
      ctx: { base: blockyBase() },
    },
    {
      name: 'indelRates',
      spec: { type: 'indelRates', opts: { init: { lambda: 0.02, mu: 0.03, r: 0.4 }, lambdaPriorRate: 2 } },
      direct: () => indelRatesPrior({ init: { lambda: 0.02, mu: 0.03, r: 0.4 }, lambdaPriorRate: 2 }),
      ctx: {},
    },
    {
      name: 'gammaIidRateMixture',
      spec: { type: 'gammaIidRateMixture', opts: { K: 4, alphaPrior: { kind: 'exp', rate: 1 } } },
      direct: () => gammaIidRateMixture({ K: 4, alphaPrior: { kind: 'exp', rate: 1 } }),
      ctx: {},
    },
    {
      name: 'invariableSites',
      spec: { type: 'invariableSites', opts: { priorBetaA: 1, priorBetaB: 9 } },
      direct: () => invariableSitesPrior({ priorBetaA: 1, priorBetaB: 9 }),
      ctx: {},
    },
  ];

  for (const c of cases) {
    test(`${c.name}: clone-safe + buildTerm ≡ factory ≡ buildTerm(clone)`, () => {
      // (1) the spec survives structuredClone (the worker-boundary property).
      expect(() => assertCloneableTermSpec(c.spec)).not.toThrow();
      expect(structuredClone(c.spec)).toEqual(c.spec);

      const fromSpec = buildTerm(c.spec, c.ctx);
      const direct = c.direct();
      const fromClone = buildTerm(structuredClone(c.spec), c.ctx);

      // (2) same shape: name, slot schema, operator names + weights.
      expect(fromSpec.name).toBe(direct.name);
      expect(fromSpec.stateSchema).toEqual(direct.stateSchema);
      expect(fromSpec.operators.map(o => o.name)).toEqual(direct.operators.map(o => o.name));
      expect(fromSpec.operators.map(o => o.weight)).toEqual(direct.operators.map(o => o.weight));

      // (3) same logProb on one sampled state (drives both with the SAME extra,
      //     so the comparison is deterministic).
      const extra: Map<string, StateSlot> = fromSpec.sampleInitial(seededRNG(7), { history: dummyHistory, extra: new Map() } as ChainState);
      const st = { history: dummyHistory, extra } as ChainState;
      const lpSpec = fromSpec.logProb(st);
      expect(direct.logProb(st)).toBeCloseTo(lpSpec, 12);
      expect(fromClone.logProb(st)).toBeCloseTo(lpSpec, 12);
      expect(Number.isFinite(lpSpec)).toBe(true);
    });
  }

  test('exponentialBranchLength: builds from spec + clone-safe', () => {
    const spec: LogTargetTermSpec = { type: 'exponentialBranchLength', rate: 10 };
    expect(() => assertCloneableTermSpec(spec)).not.toThrow();
    const fromSpec = buildTerm(spec);
    expect(fromSpec.name).toBe(exponentialBranchLengthPrior(10).name);
    expect(buildTerm(structuredClone(spec)).name).toBe(fromSpec.name);
  });

  // columnCRPCap2 (TKF-DP) logProb reads the History (it builds the column-cluster
  // context), so the shared `cases` loop's dummyHistory won't drive it — round-trip
  // the codec by RECONSTRUCTION SHAPE instead (the logProb is validated on real
  // histories in column-crp.test.ts / the DP-4b SBC).
  test('columnCRPCap2 (TKF-DP): clone-safe + buildTerm ≡ factory shape', () => {
    const b = blockyBase();
    const opts = { sigmaH: 1, alphaZ: 1.4, reassignSubsample: 1.0, pottsSlideSigma: 0.5, alphaZWeight: 1, initH: [[0, 0.3, 0, 0], [0.3, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]] };
    const spec: LogTargetTermSpec = { type: 'columnCRPCap2', opts };
    expect(() => assertCloneableTermSpec(spec)).not.toThrow();
    expect(structuredClone(spec)).toEqual(spec);
    const fromSpec = buildTerm(spec, { base: b });
    const direct = columnCRPCap2Prior(b, opts);
    expect(fromSpec.name).toBe('columnCRPCap2Prior');
    expect(fromSpec.stateSchema).toEqual(direct.stateSchema);
    expect(fromSpec.operators.map(o => o.name)).toEqual(direct.operators.map(o => o.name));
    expect(fromSpec.operators.map(o => o.weight)).toEqual(direct.operators.map(o => o.weight));
    expect(fromSpec.likelihoodFactorOverrides?.has('substitution-felsenstein')).toBe(true);
    expect(buildTerm(structuredClone(spec), { base: b }).operators.map(o => o.name)).toEqual(direct.operators.map(o => o.name));
  });

  test('columnCRPCap2 without ctx.base throws (needs the model params)', () => {
    expect(() => buildTerm({ type: 'columnCRPCap2', opts: {} })).toThrow(/requires ctx\.base/);
  });

  // columnDynfield (cap>2 latent-field) — like columnCRPCap2, its logProb reads the History,
  // so round-trip the codec by RECONSTRUCTION SHAPE.  The DynfieldParams (rho/piField/S/piClass)
  // are plain nested-number arrays, so the spec is structured-clone-safe.
  test('columnDynfield (dynfield): clone-safe + buildTerm ≡ factory shape', () => {
    const b = dnaBase();
    const A = 4, KC = 2, L = 2;
    const piField: number[][][] = [];
    for (let c = 0; c < KC; c++) { piField.push([]); for (let th = 0; th < L; th++) piField[c].push(new Array(A).fill(1 / A)); }
    const S: number[][] = Array.from({ length: A }, () => new Array<number>(A).fill(1));
    const params = { rho: [0.5, 0.5], piField, S, piClass: [0.6, 0.4], eta: 1, rhoChain: 1 };
    const opts = { reassignSubsample: 1.0, siteClassSubsample: 1.0 };
    const spec: LogTargetTermSpec = { type: 'columnDynfield', params, opts };
    expect(() => assertCloneableTermSpec(spec)).not.toThrow();
    expect(structuredClone(spec)).toEqual(spec);
    const fromSpec = buildTerm(spec, { base: b });
    const direct = columnDynfieldPrior(b, params, opts);
    expect(fromSpec.name).toBe('columnDynfieldPrior');
    expect(fromSpec.stateSchema).toEqual(direct.stateSchema);
    expect(fromSpec.operators.map(o => o.name)).toEqual(direct.operators.map(o => o.name));
    expect(fromSpec.likelihoodFactorOverrides?.has('substitution-felsenstein')).toBe(true);
    expect(buildTerm(structuredClone(spec), { base: b }).operators.map(o => o.name)).toEqual(direct.operators.map(o => o.name));
  });

  test('columnDynfield without ctx.base throws (needs the model params)', () => {
    const dummyParams = { rho: [1], piField: [[[1]]], S: [[0]], piClass: [1], eta: 1, rhoChain: 1 };
    expect(() => buildTerm({ type: 'columnDynfield', params: dummyParams, opts: {} })).toThrow(/requires ctx\.base/);
  });

  test('mixdom: clone-safe + buildTerm builds the joint (H,ψ) target (owns both factors)', () => {
    const spec: LogTargetTermSpec = { type: 'mixdom', opts: { model: 'd3f1' } };
    expect(() => assertCloneableTermSpec(spec)).not.toThrow();
    expect(structuredClone(spec)).toEqual(spec);
    const fromSpec = buildTerm(spec, { base });
    expect(fromSpec.name).toBe('mixdom');
    expect([...fromSpec.likelihoodFactorOverrides!.keys()].sort()).toEqual(['indel-pairhmm', 'substitution-felsenstein']);
    expect((fromSpec.realignDecoupledFactors ?? []).slice().sort()).toEqual(['indel-pairhmm', 'substitution-felsenstein']);
    expect(fromSpec.operators.find((o) => o.name === 'resampleOrdering')).toBeDefined();
    // empty opts defaults to the d3f1 model; clone round-trips identically.
    expect(buildTerm({ type: 'mixdom', opts: {} }, { base }).name).toBe('mixdom');
  });

  test('mixdom without ctx.base throws (needs the base TKF92 for the ψ proposal)', () => {
    expect(() => buildTerm({ type: 'mixdom', opts: {} })).toThrow(/requires ctx\.base/);
  });

  test('mixdom unknown model throws', () => {
    expect(() => buildTerm({ type: 'mixdom', opts: { model: 'nope' as 'd3f1' } }, { base })).toThrow(/unknown mixdom model/);
  });

  test('mixdomTrain: clone-safe + buildTerm builds the parameter-training target (owns both factors + param operators)', () => {
    const spec: LogTargetTermSpec = { type: 'mixdomTrain', opts: { model: 'd3f1', weightExch: 0.5 } };
    expect(() => assertCloneableTermSpec(spec)).not.toThrow();
    expect(structuredClone(spec)).toEqual(spec);
    const fromSpec = buildTerm(spec, { base });
    expect(fromSpec.name).toBe('mixdomTrain');
    expect([...fromSpec.likelihoodFactorOverrides!.keys()].sort()).toEqual(['indel-pairhmm', 'substitution-felsenstein']);
    const opNames = fromSpec.operators.map((o) => o.name);
    expect(opNames).toContain('resampleOrdering');
    expect(opNames).toContain('mixdomFreqGibbs');
    expect(opNames).toContain('mixdomKappaMainGibbs');
    expect(fromSpec.operators.find((o) => o.name === 'mixdomExchGibbs')!.weight).toBe(0.5);
  });

  test('mixdomTrain without ctx.base throws (needs the base TKF92 for the ψ proposal)', () => {
    expect(() => buildTerm({ type: 'mixdomTrain', opts: {} })).toThrow(/requires ctx\.base/);
  });

  test('gtrBlockGibbs without ctx.base throws (needs the model params)', () => {
    expect(() => buildTerm({ type: 'gtrBlockGibbs', opts: {} })).toThrow(/requires ctx\.base/);
  });

  test('every spec variant is reachable through buildTerm (exhaustive dispatch)', () => {
    // Time-tree variants build with trivial opts (no time-tree state needed to
    // CONSTRUCT them); this just exercises the dispatch arms so a future variant
    // added to the union without a builder arm fails the type-checker, not silently.
    const specs: LogTargetTermSpec[] = [
      { type: 'goldmanYangKaKs', opts: { codonFreqs: Array(61).fill(1 / 61), sampleKappa: true } },
      { type: 'yule', opts: { lambdaPriorRate: 1, rootAgePriorRate: 1, lambdaWeight: 1 } },
      { type: 'birthDeath', opts: { diversificationPriorRate: 1, samplingFraction: 1, rootAgePriorRate: 1, diversificationWeight: 1, turnoverWeight: 1 } },
      { type: 'tabulatedLikelihood', opts: { cMin: 0.01, ratio: 2, K: 8, mode: 'piecewise-constant' } },
      { type: 'constantCoalescentFixedNe', ne: 1 },
      { type: 'constantCoalescent', opts: { neHyperRate: 1 } },
      { type: 'strictClock', opts: { logMean: 0, logSd: 1 } },
      { type: 'uclnClock', opts: { logMean: 0, logSd: 1 } },
      { type: 'timeTreeMoves', opts: { logScaleBound: 0.5 } },
      { type: 'timeTreeRateMoves', opts: { logScaleBound: 0.5 } },
    ];
    for (const s of specs) {
      expect(() => assertCloneableTermSpec(s)).not.toThrow();
      expect(buildTerm(s).name).toBeTruthy();
    }
  });

  test('catPoisson spec is cloneable and builds the CAT-Poisson term (needs ctx.base)', () => {
    const spec: LogTargetTermSpec = { type: 'catPoisson', opts: { alphaZ: 2, auxClasses: 3, reassignWeight: 1, profileWeight: 1, alphaWeight: 1 } };
    expect(() => assertCloneableTermSpec(spec)).not.toThrow();
    const term = buildTerm(spec, { base: dnaBase() });
    expect(term.name).toBe('catPoissonPrior');
    expect(term.likelihoodFactorOverrides?.has('substitution-felsenstein')).toBe(true);
    expect(term.operators.map(o => o.name).sort()).toEqual(['cat.alphaZSlice', 'cat.profileSlide', 'cat.reassignGibbs']);
    expect(() => buildTerm(spec)).toThrow(/requires ctx.base/);
  });
});
