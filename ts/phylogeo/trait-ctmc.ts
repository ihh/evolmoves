/**
 * F3.6(a) — Lemey discrete-trait phylogeography as a `LogTargetTerm` plugin
 * (Lemey, Rambaut, Drummond, Suchard 2009, "Bayesian phylogeography finds its roots").
 *
 * Each leaf carries an observed discrete trait (geographic location, host, …) in
 * `History.leafAnnotations` (F1.6).  The trait evolves along the EXISTING phylogeny as a
 * reversible CTMC with a `D×D` rate matrix `Λ[i][j] = S[i][j]·π[j]` (unit-rate-normalised, the
 * trait CLOCK lives in a separate `trait.rate` scalar that scales the branch lengths — the
 * \secref{parametric-rate-matrix-unit-normalize} convention).  Ancestral trait states at internal
 * nodes are MARGINALISED by Felsenstein pruning on a single one-column "trait alignment" spanning
 * all leaves — never sampled (cf. the F2.5b class-marginalisation pattern); a posterior ancestral
 * reconstruction, if wanted, is a post-hoc stochastic map (reuse `ts/ancestral.ts`).
 *
 * This is a purely ADDITIVE term: it owns its `trait.*` parameter slots and contributes the trait
 * Felsenstein log-likelihood through `logProb` (so a topology / branch-length move's accept ratio
 * picks it up via `sumPrior`, and the trait's own param moves move it).  It needs NO framework
 * change — it reuses the existing Felsenstein engine over a custom `DenseRateMatrix`, the F1.6 leaf
 * annotations, and GTR-style Dirichlet param moves.
 *
 * STATUS: ships dark — built + tested, not wired into the CLI/runner defaults.  The LaTeX spec for
 * the trait CTMC is a pending proposal (benchmark-then-LaTeX); promote to a `'trait-ctmc'`
 * likelihood-factor override if MC³ tempering of the trait factor is later wanted.
 */
import { Real, RandomNumberGenerator , Util } from '../mathutil';
import { Node, Tree, GetTreeNodes, canonicalRoot, BranchKey, BranchLengthMap } from '../tree';
import { History } from '../history';
import { MSAColumn } from '../msa';
import { NodeSymMap } from '../sequence';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { precomputeFelsensteinParams, ColumnLogProb } from '../felsenstein';
import { sampleAncestralColumn, augSymToResidue } from '../ancestral';
import { ChainState, StateSlot, Operator, EffectClass, LogTargetTerm, LikelihoodFactorOverride } from '../priors';
import { type Move } from '../moves/move';
import { paramSlideDescriptor, type MoveDescriptor } from '../moves/move-descriptor';
import { registerLeafAnnotationKind, LEAF_ANNOTATION_SPECS } from '../leaf-annotations';
import { sampleDirichlet, logDirichletDensity } from '../substmodels/gtr';
import { logGammaPdf, lgamma } from '../substmodels/block-gibbs';

// ── Slots (owned by the term) ──────────────────────────────────────────────────────────────────
export const TRAIT_EXCH_SLOT = 'trait.exchangeabilities';   // (D(D−1)/2,) simplex, upper-tri lex order
export const TRAIT_FREQ_SLOT = 'trait.frequencies';         // (D,) simplex
export const TRAIT_RATE_SLOT = 'trait.rate';                // [r] CTMC clock rate (scales branch lengths)
export const TRAIT_IND_SLOT = 'trait.indicators';           // (D(D−1)/2,) BSSVS δ∈{0,1}, upper-tri lex order

/** The i<j lexicographic (upper-triangular) index ↔ (i,j) for the exch / indicator vectors. */
function exchPairs(D: number): [number, number][] {
  const out: [number, number][] = [];
  for (let i = 0; i < D; i++) for (let j = i + 1; j < D; j++) out.push([i, j]);
  return out;
}
/** Is the trait graph with edges {(i,j): δ_ij=1} connected (⇒ Λ irreducible)?  Union-find over D. */
function indicatorsConnected(indicators: number[], D: number): boolean {
  const parent = Array.from({ length: D }, (_u, i) => i);
  const find = (x: number): number => { while (parent[x] !== x) { parent[x] = parent[parent[x]]; x = parent[x]; } return x; };
  const pairs = exchPairs(D);
  for (let e = 0; e < pairs.length; e++) if (indicators[e] > 0.5) { const [a, b] = pairs[e]; parent[find(a)] = find(b); }
  const r0 = find(0);
  for (let i = 1; i < D; i++) if (find(i) !== r0) return false;
  return true;
}
/** BSSVS log-prior on the indicators: a truncated Poisson on `K = Σδ` (mean `poissonMean`) with the
 *  configuration uniform within each `K` (`−log C(maxK, K)` ⇒ marginal `K ∼ Poisson`), and `−∞` for
 *  any δ that disconnects the trait graph (keeping Λ irreducible).  Constant normaliser dropped. */
export function bssvsLogPrior(indicators: number[], D: number, poissonMean: number): number {
  if (!indicatorsConnected(indicators, D)) return -Infinity;
  const K = indicators.reduce((s, d) => s + (d > 0.5 ? 1 : 0), 0);
  const maxK = (D * (D - 1)) / 2;
  const logPoisson = K * Util.log(poissonMean) - poissonMean - lgamma(K + 1);
  const logChoose = lgamma(maxK + 1) - lgamma(K + 1) - lgamma(maxK - K + 1);
  return logPoisson - logChoose;
}

/** Register the standard phylogeography trait annotation kinds (idempotent — skips any already
 *  registered, so two trait terms in one run don't collide). */
export function registerTraitAnnotationKinds(): void {
  for (const kind of ['phylogeography.deme', 'trait.location', 'trait.host']) {
    if (!(kind in LEAF_ANNOTATION_SPECS)) {
      registerLeafAnnotationKind(kind, { valueType: 'string', doc: `discrete phylogeography trait (${kind})`, requiredPerLeaf: false });
    }
  }
}

/** Build the reversible trait rate matrix `Λ[i][j] = δ_ij·S[i][j]·π[j]`, NORMALISED to unit expected
 *  rate (`Σ_i π_i·(−Λ_ii) = 1`), so the absolute trait-change scale lives entirely in `trait.rate`
 *  × branch lengths.  `exch` is the upper-triangular (i<j lexicographic) symmetric vector.
 *  `indicators` (BSSVS) optionally masks rates: `δ_ij∈{0,1}` (default all-on); the normalisation is
 *  computed AFTER masking, so the on-rates carry the full unit-rate budget. */
export function buildTraitRateMatrix(states: string[], exch: Real[], freq: Real[], indicators?: number[]): DenseRateMatrix {
  const D = states.length;
  const alph = states.map((_s, i) => String.fromCharCode(33 + i)) as Alphabet;   // dummy D-letter alphabet
  const Q = new DenseRateMatrix(createDummyAlphabetMapping(alph), freq);
  // off-diagonal Λ_ij = δ_ij·S_ij·π_j (S symmetric, from the upper-tri vector).
  let k = 0;
  const S: Real[][] = Array.from({ length: D }, () => new Array<Real>(D).fill(0));
  for (let i = 0; i < D; i++) for (let j = i + 1; j < D; j++) { const d = indicators ? (indicators[k] > 0.5 ? 1 : 0) : 1; S[i][j] = S[j][i] = d * exch[k]; k++; }
  // expected rate AFTER masking.
  let rate = 0;
  for (let i = 0; i < D; i++) { let row = 0; for (let j = 0; j < D; j++) if (j !== i) row += S[i][j] * freq[j]; rate += freq[i] * row; }
  const scale = rate > 0 ? 1 / rate : 1;
  for (let i = 0; i < D; i++) for (let j = 0; j < D; j++) if (i !== j) Q.setRate(i, j, S[i][j] * freq[j] * scale);
  Q.setNegativeDiagonal();
  return Q;
}

/** Branch lengths scaled by the trait clock rate (a fresh map; the substitution branch lengths are
 *  untouched). */
function scaledBranchLengths(branchLength: BranchLengthMap, rate: Real): BranchLengthMap {
  const m = new Map<BranchKey, Real>();
  for (const [k, v] of branchLength) m.set(k, v * rate);
  return m;
}

/** The production tree root (`canonicalRoot`, matching the rest of the kernel). */
function treeRoot(tree: Tree): Node { return canonicalRoot(tree); }   // stable content-determined root (resume-safe)

/** The trait "column" (all annotated leaves present, position 0) + per-leaf trait-state indices,
 *  from `history.leafAnnotations[kind]`.  Throws on an unknown trait value (a typo in the input is
 *  a hard error, not a silent drop). */
export function traitColumnAndResidues(history: History, kind: string, states: string[]): { col: MSAColumn; residues: NodeSymMap } {
  const ann = history.leafAnnotations?.get(kind);
  if (!ann) throw new Error(`traitCTMCTerm: no '${kind}' leaf annotations on this history`);
  const index = new Map(states.map((s, i) => [s, i] as const));
  // The trait "column" spans the WHOLE tree: every node present so Felsenstein peels the internal
  // nodes too (`computeFelsensteinMatrix` skips nodes absent from the column), with only the leaves
  // OBSERVED (in `residues`); internals are present-but-unobserved (marginalised).
  const col: MSAColumn = new Map<Node, number>();
  for (const node of GetTreeNodes(history.tree)) col.set(node, 0);
  const residues: NodeSymMap = new Map<Node, number>();
  for (const [node, value] of ann) {
    const v = index.get(String(value));
    if (v === undefined) throw new Error(`traitCTMCTerm: leaf trait value '${String(value)}' not in states [${states.join(',')}]`);
    residues.set(node, v);
  }
  return { col, residues };
}

/** The trait Felsenstein log-likelihood for one (history, params) — marginalises ancestral
 *  trait states.  `indicators` (BSSVS) optionally masks the rates. */
export function traitLogLikelihood(history: History, kind: string, states: string[], exch: Real[], freq: Real[], rate: Real, indicators?: number[]): Real {
  const Q = buildTraitRateMatrix(states, exch, freq, indicators);
  const root = treeRoot(history.tree);
  const params = precomputeFelsensteinParams(Q, scaledBranchLengths(history.branchLength, rate), history.tree, root);
  const { col, residues } = traitColumnAndResidues(history, kind, states);
  return ColumnLogProb(residues, col, history.tree, params, root);
}

/**
 * Reconstruct ancestral trait states at EVERY node (the scientific output of discrete
 * phylogeography) by an exact draw from the joint ancestral posterior given the leaf traits, tree
 * and current Λ — Felsenstein peel + downward stochastic traceback (reuses the validated F2.9
 * {@link sampleAncestralColumn}).  Returns `node → trait-state label`; observed leaves come back at
 * their pinned trait.  (The trait CTMC is single-class, so the augmented symbol IS the trait index.)
 */
export function sampleAncestralTrait(
  history: History, kind: string, states: string[], exch: Real[], freq: Real[], rate: Real, rng: RandomNumberGenerator,
  indicators?: number[],
): Map<Node, string> {
  const Q = buildTraitRateMatrix(states, exch, freq, indicators);
  const root = treeRoot(history.tree);
  const params = precomputeFelsensteinParams(Q, scaledBranchLengths(history.branchLength, rate), history.tree, root);
  const { col, residues } = traitColumnAndResidues(history, kind, states);
  const drawn = sampleAncestralColumn(params, col, residues, history.tree, root, rng);
  const out = new Map<Node, string>();
  for (const [node, sym] of drawn) out.set(node, states[augSymToResidue(sym, params.blockSize)]);
  return out;
}

// ── parameter moves (Dirichlet on the two simplices, log-scale RW on the rate) ───────────────────
function sampleNormal(rng: RandomNumberGenerator): Real { const u1 = Math.max(rng(), 1e-300), u2 = rng(); return Math.sqrt(-2 * Util.log(u1)) * Util.cos(2 * Math.PI * u2); }
const clampStep = (s: Real): Real => Math.min(10, Math.max(1e-3, s));

/** A Dirichlet-proposal MH move over a simplex slot (`π' ~ Dir(κ·π)`); `adapt` tunes κ toward 0.44. */
class SimplexDirichletMove implements Move {
  readonly constraints = { preserves: [] };
  readonly effectClass: EffectClass[] = ['param'];
  readonly kind = 'mh' as const;
  readonly descriptor: MoveDescriptor;
  constructor(readonly name: string, private slot: string, private kappa: Real, readonly weight: Real) {
    this.descriptor = {
      name, cliFlag: `--weight-${name}`, weightKey: `weight_${name}`, label: name, tier: 'plugin',
      summary: `Dirichlet-proposal Metropolis move on the simplex slot '${slot}' (π' ~ Dir(κ·π)).`,
      samples: ['param'], preserves: [], kind: 'mh',
      policy: "Dirichlet-proposal Metropolis (π' ~ Dir(κ·π)), κ adapted toward the 0.44 optimum",
      cost: { total: 'N·L·A', span: 'log N', memory: 'N·L', class: 'moderate' },
      gpuKernel: false, batchable: false, db: 'db-validated', adapts: true,
      modes: ['free-branch-lengths', 'dated-time-tree'],
      chainTypes: ['single', 'replica', 'multi-family'],
      compat: [],
      whenToEnable: 'auto-enabled with the trait-CTMC phylogeography term',
      fixes: `resamples the ${name} simplex parameter`,
      defaultOn: true, defaultWeight: 1,
    };
  }
  /** Explicit adaptation state (the `kappa` proposal concentration) — serialized for bit-exact resume. */
  serializeState(): { kappa: number } { return { kappa: this.kappa }; }
  restoreState(state: unknown): void { this.kappa = (state as { kappa: number }).kappa; }
  propose(state: ChainState, rng: RandomNumberGenerator): { proposed: ChainState; logHR: Real } {
    const cur = state.extra.get(this.slot)?.value as number[] | undefined;
    if (!cur) throw new Error(`${this.name}: ${this.slot} slot absent`);
    const alphaF = cur.map((x) => this.kappa * Math.max(x, 1e-12));
    const next = sampleDirichlet(alphaF, rng);
    const alphaR = next.map((x) => this.kappa * Math.max(x, 1e-12));
    const extra = new Map(state.extra);
    extra.set(this.slot, { kind: 'RealArray', value: next });
    const logHR = logDirichletDensity(cur, alphaR) - logDirichletDensity(next, alphaF);
    return { proposed: { history: state.history, extra }, logHR };
  }
  adapt(a: { acceptanceRate: number }): void { this.kappa = Math.min(1e4, Math.max(1, this.kappa * Util.exp(0.44 - a.acceptanceRate))); }
}

/** log-scale random walk on the positive `trait.rate` scalar (`r' = r·e^{σz}`); logHR = σz. */
class TraitRateSlide implements Move {
  readonly name = 'trait.rateSlide';
  readonly constraints = { preserves: [] };
  readonly effectClass: EffectClass[] = ['param'];
  readonly kind = 'mh' as const;
  readonly descriptor: MoveDescriptor = paramSlideDescriptor({
    name: 'trait.rateSlide', cliFlag: '--weight-trait-rate', weightKey: 'weight_trait.rateSlide', label: 'trait.rateSlide',
    summary: "Multiplicative log-space random-walk Metropolis slide on the trait-CTMC clock rate 'trait.rate'.",
  });
  constructor(private sigma: Real, readonly weight: Real) {}
  /** Explicit adaptation state (the `sigma` step size) — serialized for bit-exact resume. */
  serializeState(): { sigma: number } { return { sigma: this.sigma }; }
  restoreState(state: unknown): void { this.sigma = (state as { sigma: number }).sigma; }
  propose(state: ChainState, rng: RandomNumberGenerator): { proposed: ChainState; logHR: Real } {
    const cur = state.extra.get(TRAIT_RATE_SLOT)?.value as number[] | undefined;
    if (!cur) throw new Error('trait.rateSlide: trait.rate slot absent');
    const z = this.sigma * sampleNormal(rng);
    const extra = new Map(state.extra);
    extra.set(TRAIT_RATE_SLOT, { kind: 'RealArray', value: [cur[0] * Util.exp(z)] });
    return { proposed: { history: state.history, extra }, logHR: z };
  }
  adapt(a: { acceptanceRate: number }): void { this.sigma = clampStep(this.sigma * Util.exp(a.acceptanceRate - 0.44)); }
}

/** BSSVS single-bit-flip MH on `trait.indicators` (symmetric ⇒ logHR 0; the runner adds the trait
 *  likelihood + the `bssvsLogPrior` change, which is `−∞` when the flip disconnects the graph). */
class TraitIndicatorFlip implements Move {
  readonly name = 'trait.indicatorFlip';
  readonly constraints = { preserves: [] };
  readonly effectClass: EffectClass[] = ['param'];
  readonly kind = 'mh' as const;
  // A BSSVS single-bit flip is a STATE-SPACE move (it toggles a discrete indicator), not an
  // adaptive step-size move: it holds NO mutable tuning state, so it is stateless (no adapt() ⇒ no
  // serializeState) and its descriptor declares adapts:false.
  readonly descriptor: MoveDescriptor = {
    name: 'trait.indicatorFlip', cliFlag: '--weight-trait-bssvs', weightKey: 'weight_trait.indicatorFlip',
    label: 'trait.indicatorFlip', tier: 'plugin',
    summary: "BSSVS single-bit-flip Metropolis on the trait-CTMC migration-route indicators 'trait.indicators'.",
    samples: ['param'], preserves: [], kind: 'mh',
    policy: 'symmetric single-bit flip of one BSSVS indicator (logHR 0)',
    cost: { total: 'N·L·A', span: 'log N', memory: 'N·L', class: 'moderate' },
    gpuKernel: false, batchable: false, db: 'db-validated', adapts: false,
    modes: ['free-branch-lengths', 'dated-time-tree'],
    chainTypes: ['single', 'replica', 'multi-family'],
    compat: [],
    whenToEnable: 'auto-enabled with the trait-CTMC term when BSSVS sparse-route selection is on',
    fixes: 'selects the sparse set of active migration routes',
    defaultOn: true, defaultWeight: 1,
  };
  constructor(readonly weight: Real) {}
  propose(state: ChainState, rng: RandomNumberGenerator): { proposed: ChainState; logHR: Real } {
    const cur = state.extra.get(TRAIT_IND_SLOT)?.value as number[] | undefined;
    if (!cur) throw new Error('trait.indicatorFlip: trait.indicators slot absent');
    const i = Math.min(cur.length - 1, Math.floor(rng() * cur.length));
    const next = cur.slice();
    next[i] = next[i] > 0.5 ? 0 : 1;
    const extra = new Map(state.extra);
    extra.set(TRAIT_IND_SLOT, { kind: 'IntegerArray', value: next });
    return { proposed: { history: state.history, extra }, logHR: 0 };
  }
}

/** Options for {@link traitCTMCTerm}. */
export interface TraitCTMCOpts {
  /** Leaf-annotation kind holding the discrete trait (default `'phylogeography.deme'`). */
  annotationKind?: string;
  /** Trait state labels (the deme/location set), in the order the rate matrix indexes them. */
  states: string[];
  /** Initial parameters (defaults: flat exch + freq simplices, rate 1). */
  init?: { exchangeabilities?: Real[]; frequencies?: Real[]; rate?: Real };
  /** Move weights (default 1 each).  Step sizes: `exchKappa`/`freqKappa` (default 100), `rateSigma`
   *  (default 0.3). */
  exchWeight?: Real; freqWeight?: Real; rateWeight?: Real;
  exchKappa?: Real; freqKappa?: Real; rateSigma?: Real;
  /** Priors: `Dir(exchConc)` on exch, `Dir(freqConc)` on freq, `Gamma(rateShape,rateRate)` on rate. */
  exchConc?: Real; freqConc?: Real; rateShape?: Real; rateRate?: Real;
  /** BSSVS: sparse migration-route selection via binary indicators on the exchangeabilities.  When
   *  on, adds the `trait.indicators` slot + a bit-flip move + the truncated-Poisson/connectivity
   *  prior; the effective rate is `δ_ij·S_ij·π_j`.  `bssvsPoissonMean` defaults to `D−1` (the
   *  minimal connected count); `bssvsWeight` the flip move weight (default 1). */
  bssvs?: boolean; bssvsPoissonMean?: Real; bssvsWeight?: Real;
}

/** The Lemey discrete-trait phylogeography term. */
export function traitCTMCTerm(opts: TraitCTMCOpts): LogTargetTerm {
  const kind = opts.annotationKind ?? 'phylogeography.deme';
  const states = opts.states;
  const D = states.length;
  if (D < 2) throw new Error(`traitCTMCTerm: need ≥2 trait states, got ${D}`);
  const nExch = (D * (D - 1)) / 2;
  registerTraitAnnotationKinds();

  const exchConc = opts.exchConc ?? 1, freqConc = opts.freqConc ?? 1;
  const rateShape = opts.rateShape ?? 1, rateRate = opts.rateRate ?? 1;
  const exch0 = opts.init?.exchangeabilities ?? new Array<Real>(nExch).fill(1 / nExch);
  const freq0 = opts.init?.frequencies ?? new Array<Real>(D).fill(1 / D);
  const rate0 = opts.init?.rate ?? 1;
  const bssvs = opts.bssvs ?? false;
  const poissonMean = opts.bssvsPoissonMean ?? (D - 1);

  const readExch = (e: Map<string, StateSlot>) => (e.get(TRAIT_EXCH_SLOT)!.value as number[]);
  const readFreq = (e: Map<string, StateSlot>) => (e.get(TRAIT_FREQ_SLOT)!.value as number[]);
  const readRate = (e: Map<string, StateSlot>) => (e.get(TRAIT_RATE_SLOT)!.value as number[])[0];
  const readInd = (e: Map<string, StateSlot>) => bssvs ? (e.get(TRAIT_IND_SLOT)!.value as number[]) : undefined;

  const filled = (n: number, v: number): Real[] => new Array<Real>(n).fill(v);
  // logProb carries only the PARAMETER PRIORS (Dir on exch/freq, Gamma on rate, BSSVS).  The trait
  // DATA likelihood is the tempered `'trait-ctmc'` likelihood factor (below), so under MC³ it is
  // tempered like the rest of the data rather than treated as an untempered prior.
  const logProb = (state: ChainState): Real => {
    const exch = readExch(state.extra), freq = readFreq(state.extra), rate = readRate(state.extra);
    if (rate <= 0) return -Infinity;
    let prior = logDirichletDensity(exch, filled(nExch, exchConc)) + logDirichletDensity(freq, filled(D, freqConc)) + logGammaPdf(rate, rateShape, rateRate);
    const ind = readInd(state.extra);
    if (ind) { const bp = bssvsLogPrior(ind, D, poissonMean); if (bp === -Infinity) return -Infinity; prior += bp; }
    return prior;
  };
  const traitFactor: LikelihoodFactorOverride = async (history, _params, extra) => {
    const rate = readRate(extra);
    if (rate <= 0) return -Infinity;
    return traitLogLikelihood(history, kind, states, readExch(extra), readFreq(extra), rate, readInd(extra));
  };

  const schema: { slotName: string; kind: string }[] = [
    { slotName: TRAIT_EXCH_SLOT, kind: 'RealArray' },
    { slotName: TRAIT_FREQ_SLOT, kind: 'RealArray' },
    { slotName: TRAIT_RATE_SLOT, kind: 'RealArray' },
  ];
  const operators: Operator[] = [
    new SimplexDirichletMove('trait.exchMove', TRAIT_EXCH_SLOT, opts.exchKappa ?? 100, opts.exchWeight ?? 1),
    new SimplexDirichletMove('trait.freqMove', TRAIT_FREQ_SLOT, opts.freqKappa ?? 100, opts.freqWeight ?? 1),
    new TraitRateSlide(opts.rateSigma ?? 0.3, opts.rateWeight ?? 1),
  ];
  if (bssvs) {
    schema.push({ slotName: TRAIT_IND_SLOT, kind: 'IntegerArray' });
    operators.push(new TraitIndicatorFlip(opts.bssvsWeight ?? 1));
  }

  return {
    name: `traitCTMC[${kind}]`,
    stateSchema: schema,
    requiredConstraints: {},
    logProb,
    logProbDecomposed: (state: ChainState) => new Map<string, Real>([['trait', logProb(state)]]),
    operators,
    sampleInitial: (_rng: RandomNumberGenerator): Map<string, StateSlot> => {
      const m = new Map<string, StateSlot>();
      m.set(TRAIT_EXCH_SLOT, { kind: 'RealArray', value: [...exch0] });
      m.set(TRAIT_FREQ_SLOT, { kind: 'RealArray', value: [...freq0] });
      m.set(TRAIT_RATE_SLOT, { kind: 'RealArray', value: [rate0] });
      if (bssvs) m.set(TRAIT_IND_SLOT, { kind: 'IntegerArray', value: new Array<number>(nExch).fill(1) });   // all routes on
      return m;
    },
    likelihoodFactorOverrides: new Map<string, LikelihoodFactorOverride>([['trait-ctmc', traitFactor]]),
  };
}
