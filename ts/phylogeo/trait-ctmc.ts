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
import { Real, RandomNumberGenerator } from '../mathutil';
import { Node, Tree, GetTreeNodes, BranchKey, BranchLengthMap } from '../tree';
import { History } from '../history';
import { MSAColumn } from '../msa';
import { NodeSymMap } from '../sequence';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { precomputeFelsensteinParams, ColumnLogProb } from '../felsenstein';
import { sampleAncestralColumn, augSymToResidue } from '../ancestral';
import { ChainState, StateSlot, Operator, EffectClass, LogTargetTerm } from '../priors';
import { registerLeafAnnotationKind, LEAF_ANNOTATION_SPECS } from '../leaf-annotations';
import { sampleDirichlet, logDirichletDensity } from '../substmodels/gtr';
import { logGammaPdf } from '../substmodels/block-gibbs';

// ── Slots (owned by the term) ──────────────────────────────────────────────────────────────────
export const TRAIT_EXCH_SLOT = 'trait.exchangeabilities';   // (D(D−1)/2,) simplex, upper-tri lex order
export const TRAIT_FREQ_SLOT = 'trait.frequencies';         // (D,) simplex
export const TRAIT_RATE_SLOT = 'trait.rate';                // [r] CTMC clock rate (scales branch lengths)

/** Register the standard phylogeography trait annotation kinds (idempotent — skips any already
 *  registered, so two trait terms in one run don't collide). */
export function registerTraitAnnotationKinds(): void {
  for (const kind of ['phylogeography.deme', 'trait.location', 'trait.host']) {
    if (!(kind in LEAF_ANNOTATION_SPECS)) {
      registerLeafAnnotationKind(kind, { valueType: 'string', doc: `discrete phylogeography trait (${kind})`, requiredPerLeaf: false });
    }
  }
}

/** Build the reversible trait rate matrix `Λ[i][j] = S[i][j]·π[j]`, NORMALISED to unit expected
 *  rate (`Σ_i π_i·(−Λ_ii) = 1`), so the absolute trait-change scale lives entirely in `trait.rate`
 *  × branch lengths.  `exch` is the upper-triangular (i<j lexicographic) symmetric vector. */
export function buildTraitRateMatrix(states: string[], exch: Real[], freq: Real[]): DenseRateMatrix {
  const D = states.length;
  const alph = states.map((_s, i) => String.fromCharCode(33 + i)) as Alphabet;   // dummy D-letter alphabet
  const Q = new DenseRateMatrix(createDummyAlphabetMapping(alph), freq);
  // off-diagonal Λ_ij = S_ij·π_j (S symmetric, from the upper-tri vector).
  let k = 0;
  const S: Real[][] = Array.from({ length: D }, () => new Array<Real>(D).fill(0));
  for (let i = 0; i < D; i++) for (let j = i + 1; j < D; j++) { S[i][j] = S[j][i] = exch[k++]; }
  // expected rate before normalisation.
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

/** The production tree root (last `GetTreeNodes`, matching the rest of the kernel). */
function treeRoot(tree: Tree): Node { const nodes = [...GetTreeNodes(tree)]; return nodes[nodes.length - 1]; }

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
 *  trait states. */
export function traitLogLikelihood(history: History, kind: string, states: string[], exch: Real[], freq: Real[], rate: Real): Real {
  const Q = buildTraitRateMatrix(states, exch, freq);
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
): Map<Node, string> {
  const Q = buildTraitRateMatrix(states, exch, freq);
  const root = treeRoot(history.tree);
  const params = precomputeFelsensteinParams(Q, scaledBranchLengths(history.branchLength, rate), history.tree, root);
  const { col, residues } = traitColumnAndResidues(history, kind, states);
  const drawn = sampleAncestralColumn(params, col, residues, history.tree, root, rng);
  const out = new Map<Node, string>();
  for (const [node, sym] of drawn) out.set(node, states[augSymToResidue(sym, params.blockSize)]);
  return out;
}

// ── parameter moves (Dirichlet on the two simplices, log-scale RW on the rate) ───────────────────
function sampleNormal(rng: RandomNumberGenerator): Real { const u1 = Math.max(rng(), 1e-300), u2 = rng(); return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2); }
const clampStep = (s: Real): Real => Math.min(10, Math.max(1e-3, s));

/** A Dirichlet-proposal MH move over a simplex slot (`π' ~ Dir(κ·π)`); `adapt` tunes κ toward 0.44. */
class SimplexDirichletMove implements Operator {
  readonly constraints = { preserves: [] };
  readonly effectClass: EffectClass[] = ['param'];
  readonly kind = 'mh' as const;
  constructor(readonly name: string, private slot: string, private kappa: Real, readonly weight: Real) {}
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
  adapt(a: { acceptanceRate: number }): void { this.kappa = Math.min(1e4, Math.max(1, this.kappa * Math.exp(0.44 - a.acceptanceRate))); }
}

/** log-scale random walk on the positive `trait.rate` scalar (`r' = r·e^{σz}`); logHR = σz. */
class TraitRateSlide implements Operator {
  readonly name = 'trait.rateSlide';
  readonly constraints = { preserves: [] };
  readonly effectClass: EffectClass[] = ['param'];
  readonly kind = 'mh' as const;
  constructor(private sigma: Real, readonly weight: Real) {}
  propose(state: ChainState, rng: RandomNumberGenerator): { proposed: ChainState; logHR: Real } {
    const cur = state.extra.get(TRAIT_RATE_SLOT)?.value as number[] | undefined;
    if (!cur) throw new Error('trait.rateSlide: trait.rate slot absent');
    const z = this.sigma * sampleNormal(rng);
    const extra = new Map(state.extra);
    extra.set(TRAIT_RATE_SLOT, { kind: 'RealArray', value: [cur[0] * Math.exp(z)] });
    return { proposed: { history: state.history, extra }, logHR: z };
  }
  adapt(a: { acceptanceRate: number }): void { this.sigma = clampStep(this.sigma * Math.exp(a.acceptanceRate - 0.44)); }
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

  const readExch = (e: Map<string, StateSlot>) => (e.get(TRAIT_EXCH_SLOT)!.value as number[]);
  const readFreq = (e: Map<string, StateSlot>) => (e.get(TRAIT_FREQ_SLOT)!.value as number[]);
  const readRate = (e: Map<string, StateSlot>) => (e.get(TRAIT_RATE_SLOT)!.value as number[])[0];

  const filled = (n: number, v: number): Real[] => new Array<Real>(n).fill(v);
  const logProb = (state: ChainState): Real => {
    const exch = readExch(state.extra), freq = readFreq(state.extra), rate = readRate(state.extra);
    if (rate <= 0) return -Infinity;
    const prior = logDirichletDensity(exch, filled(nExch, exchConc)) + logDirichletDensity(freq, filled(D, freqConc)) + logGammaPdf(rate, rateShape, rateRate);
    return prior + traitLogLikelihood(state.history, kind, states, exch, freq, rate);
  };

  return {
    name: `traitCTMC[${kind}]`,
    stateSchema: [
      { slotName: TRAIT_EXCH_SLOT, kind: 'RealArray' },
      { slotName: TRAIT_FREQ_SLOT, kind: 'RealArray' },
      { slotName: TRAIT_RATE_SLOT, kind: 'RealArray' },
    ],
    requiredConstraints: {},
    logProb,
    logProbDecomposed: (state: ChainState) => new Map<string, Real>([['trait', logProb(state)]]),
    operators: [
      new SimplexDirichletMove('trait.exchMove', TRAIT_EXCH_SLOT, opts.exchKappa ?? 100, opts.exchWeight ?? 1),
      new SimplexDirichletMove('trait.freqMove', TRAIT_FREQ_SLOT, opts.freqKappa ?? 100, opts.freqWeight ?? 1),
      new TraitRateSlide(opts.rateSigma ?? 0.3, opts.rateWeight ?? 1),
    ],
    sampleInitial: (_rng: RandomNumberGenerator): Map<string, StateSlot> => {
      const m = new Map<string, StateSlot>();
      m.set(TRAIT_EXCH_SLOT, { kind: 'RealArray', value: [...exch0] });
      m.set(TRAIT_FREQ_SLOT, { kind: 'RealArray', value: [...freq0] });
      m.set(TRAIT_RATE_SLOT, { kind: 'RealArray', value: [rate0] });
      return m;
    },
  };
}
