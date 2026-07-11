/**
 * MutSel (mutation–selection) codon substitution model — Halpern–Bruno (1998) /
 * Yang–Nielsen (2008, "FMutSel") — the mechanistic decomposition of a codon
 * substitution process into a nucleotide MUTATION matrix × amino-acid SELECTION.
 *
 * LaTeX spec: `\secref{mutsel}` in `doc/tex/substitution.tex`.
 *
 * ## The model
 *
 * A codon substitution `i → j` (single-nucleotide neighbours only, all
 * multi-change instantaneous rates 0) is the product of a MUTATION rate and a
 * mutation-selection fixation term:
 *
 *   Q_ij = μ_ij · S_ij ,   S_ij = (F_j − F_i) / (1 − e^{−(F_j − F_i)})
 *
 * where
 *   - **μ_ij** is the NUCLEOTIDE mutation rate for the single differing position
 *     (an HKY-style nucleotide model): `μ_ij = φ_b · (transition ? κ : 1)`, with
 *     `φ_b` the equilibrium frequency of the target nucleotide `b` and `κ` the
 *     transition/transversion ratio.  The mutation process alone is reversible
 *     w.r.t. the codon composition `π^mut_i ∝ φ_{i1}·φ_{i2}·φ_{i3}`.
 *   - **F_i** is the SCALED fitness of codon `i`.  In this AMINO-ACID-level
 *     MutSel (the swMutSel / Yang–Nielsen "FMutSel0" family) every codon inherits
 *     the fitness of the amino acid it translates to, so synonymous codons share
 *     a fitness and synonymous changes have `F_j = F_i ⇒ S_ij = 1` (they proceed
 *     at the neutral mutation rate).  There are 20 amino-acid fitnesses, of which
 *     19 are free (one amino acid is the fixed reference `F = 0`; only fitness
 *     DIFFERENCES are identifiable).
 *   - **S_ij = (F_j − F_i)/(1 − e^{−(F_j − F_i)})** is the Halpern–Bruno (1998)
 *     mutation-selection balance term (the diffusion fixation-probability ratio),
 *     with the removable singularity `S = 1` at `F_j = F_i`.
 *
 * The process is reversible with respect to the MUTATION–SELECTION stationary
 *
 *   π_i ∝ π^mut_i · e^{F_i}
 *
 * (proof: from the mutation reversibility `π^mut_i μ_ij = π^mut_j μ_ji` and the
 * fixation identity `e^{F_i} S_ij = e^{F_j} S_ji`), so the Felsenstein column
 * likelihood is root-independent (pulley principle) and the parameter-MH slides
 * below are textbook reversible moves.  `Q` is rescaled to unit expected rate by
 * default (branch lengths carry the absolute scale — the #163 convention).
 *
 * ## Reductions
 *   - **Flat fitness** (all F equal) ⇒ every `S_ij = 1` ⇒ `Q = μ` (the pure
 *     nucleotide-mutation codon process) and `π = π^mut`.  Machine-precision pin.
 *   - Non-flat fitness ⇒ genuine selection: synonymous changes stay neutral,
 *     non-synonymous changes are up/down-weighted by the fitness difference.
 *
 * ## Wiring (the `goldmanYangKaKsPrior` "own a factor + resample" pattern)
 *   - The term OWNS `mutsel.fitness` (a length-20 amino-acid fitness vector, the
 *     reference AA pinned to 0) and, when `sampleKappa`, `mutsel.kappa`.
 *   - Its `'substitution-felsenstein'` override reads the slots, rebuilds `Q`,
 *     and scores the shared per-column Felsenstein sum {@link computeLogSub}.
 *   - `fitnessSlide` is a per-AA ADDITIVE random-walk MH (fitness is a real, so
 *     the symmetric additive kernel has `logHR = 0`); `kappaSlide` is the
 *     multiplicative log-space slide (`logHR = log(κ'/κ)`).
 *
 * Used with codon-tokenised input (`ts/substmodels/codon.ts`): the leaf sequences
 * and MSA columns are over the 61-codon alphabet.  FIXED alignment (v1).
 */

import { Real, RandomNumberGenerator, Util } from '../mathutil';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping } from '../sequence';
import { type Move } from '../moves/move';
import { paramSlideDescriptor, type MoveDescriptor } from '../moves/move-descriptor';
import {
    ChainState, StateSlot, LogTargetTerm, Operator, OperatorAdaptArgs, LikelihoodFactorOverride, EffectClass,
} from '../priors';
import { computeLogSub } from '../mcmc';
import { GammaPrior, logGammaDensity } from './goldman-yang';
import { STANDARD_CODON_ORDER, STANDARD_GENETIC_CODE, codonAlphabet } from './codon';

// ---------------------------------------------------------------------------
// Alphabets: nucleotides + the 20 amino acids
// ---------------------------------------------------------------------------

/** Number of sense codons (61 for the standard code). */
export const N_SENSE_CODONS = STANDARD_CODON_ORDER.length;

/** Nucleotide order for the mutation frequency vector `φ` (ACGT). */
export const NUC_ORDER = ['A', 'C', 'G', 'T'] as const;
const NUC_INDEX: Readonly<Record<string, number>> = { A: 0, C: 1, G: 2, T: 3 };

/** The 20 standard amino acids in single-letter alphabetical order — the index
 *  order of the `mutsel.fitness` slot. */
export const AA_ORDER = 'ACDEFGHIKLMNPQRSTVWY';
/** Number of amino acids (20). */
export const N_AMINO_ACIDS = AA_ORDER.length;

function aaIndex(aa: string): number {
    const k = AA_ORDER.indexOf(aa);
    if (k < 0) throw new Error(`mutsel: amino acid '${aa}' is not one of the 20 standard residues (${AA_ORDER}).`);
    return k;
}

/** Codon `i` → the index (into {@link AA_ORDER}) of the amino acid it translates
 *  to.  Precomputed once from the genetic code — synonymous codons map to the
 *  same amino-acid index (so they share a fitness). */
export const CODON_AA_INDEX: readonly number[] = STANDARD_CODON_ORDER.map(c => aaIndex(STANDARD_GENETIC_CODE[c]));

/**
 * Broadcast a length-20 AMINO-ACID fitness vector to the length-61 per-CODON
 * fitness vector (each codon inherits its amino acid's fitness).  This is the map
 * that makes the amino-acid-level MutSel (`\secref{mutsel}`, swMutSel / FMutSel0)
 * the synonymous-constant special case of the general codon-level parameterisation
 * (FMutSel): `buildMutSelRateMatrix(aaFitness)` ≡
 * `buildMutSelRateMatrixCodon(codonFitnessFromAA(aaFitness))` (the load-bearing
 * bit-check reduction).
 */
export function codonFitnessFromAA(aaFitness: Real[]): Real[] {
    if (aaFitness.length !== N_AMINO_ACIDS) {
        throw new Error(`codonFitnessFromAA: expected ${N_AMINO_ACIDS} amino-acid fitnesses, got ${aaFitness.length}.`);
    }
    return CODON_AA_INDEX.map(k => aaFitness[k]);
}

/** A purine↔purine (A,G) or pyrimidine↔pyrimidine (C,T) change is a transition. */
function isTransition(a: string, b: string): boolean {
    const purine = (n: string) => n === 'A' || n === 'G';
    const pyrimidine = (n: string) => n === 'C' || n === 'T';
    return (purine(a) && purine(b)) || (pyrimidine(a) && pyrimidine(b));
}

/** Per-ordered-pair MutSel connectivity: whether codons `i,j` differ at a single
 *  nucleotide, and if so the target nucleotide index `b` (for `φ_b`) and whether
 *  the change is a transition.  Depends only on the codon alphabet, so it is built
 *  once at module load and shared by every `Q` rebuild. */
interface MutSelPairInfo {
    connected: boolean;
    targetNucIdx: number;  // index into φ of the changed target nucleotide b
    transition: boolean;
}

const MUTSEL_CONNECTIVITY: MutSelPairInfo[][] = (() => {
    const codons = STANDARD_CODON_ORDER;
    const n = codons.length;
    const table: MutSelPairInfo[][] = Array.from({ length: n }, () =>
        Array.from({ length: n }, () => ({ connected: false, targetNucIdx: -1, transition: false })));
    for (let i = 0; i < n; i++) {
        const ci = codons[i];
        for (let j = 0; j < n; j++) {
            if (i === j) continue;
            const cj = codons[j];
            let diffCount = 0, diffA = '', diffB = '';
            for (let p = 0; p < 3; p++) {
                if (ci[p] !== cj[p]) { diffCount++; diffA = ci[p]; diffB = cj[p]; }
            }
            if (diffCount === 1) {
                table[i][j] = { connected: true, targetNucIdx: NUC_INDEX[diffB], transition: isTransition(diffA, diffB) };
            }
        }
    }
    return table;
})();

/**
 * Derive nucleotide mutation frequencies φ (length 4, ACGT) from a 61-codon
 * equilibrium distribution by marginalising each codon position (weighted by the
 * codon equilibrium) — the mutation composition implied by the loaded codon
 * model.  A sensible default for `--sample-mutsel` when the user does not supply
 * explicit φ.
 */
export function nucFreqsFromCodonEqm(codonEqm: Real[]): Real[] {
    if (codonEqm.length !== N_SENSE_CODONS) {
        throw new Error(`nucFreqsFromCodonEqm: expected ${N_SENSE_CODONS} codon frequencies, got ${codonEqm.length}.`);
    }
    const counts = [0, 0, 0, 0];
    let tot = 0;
    for (let i = 0; i < N_SENSE_CODONS; i++) {
        const c = STANDARD_CODON_ORDER[i];
        for (let p = 0; p < 3; p++) { counts[NUC_INDEX[c[p]]] += codonEqm[i]; tot += codonEqm[i]; }
    }
    if (!(tot > 0)) throw new Error('nucFreqsFromCodonEqm: codon equilibrium sums to a non-positive value.');
    return counts.map(x => x / tot);
}

// ---------------------------------------------------------------------------
// The mutation-selection fixation term
// ---------------------------------------------------------------------------

/**
 * The Halpern–Bruno mutation-selection fixation term
 *   S(d) = d / (1 − e^{−d}),   d = F_j − F_i,
 * with the removable singularity `S(0) = 1` (a neutral / synonymous change
 * proceeds at the mutation rate).  Numerically stable: exact `1` at `d = 0`, a
 * Taylor branch `1 + d/2` for tiny |d| (avoids the amplified 0/0), and the
 * `expm1` form elsewhere.
 */
export function fixationTerm(d: Real): Real {
    if (d === 0) return 1;
    if (Math.abs(d) < 1e-8) return 1 + d / 2;
    return d / (-Util.expm1(-d));   // −expm1(−d) = 1 − e^{−d}
}

// ---------------------------------------------------------------------------
// The MutSel rate matrix
// ---------------------------------------------------------------------------

/**
 * Build the 61-codon reversible MutSel rate matrix from a length-20 amino-acid
 * fitness vector `fitness` (in {@link AA_ORDER}; codon fitness = its amino
 * acid's), the mutation transition/transversion ratio `kappa`, and the
 * nucleotide mutation frequencies `nucFreqs` (length 4, ACGT order — need not be
 * normalised).
 *
 *   Q_ij = φ_b · (transition ? κ : 1) · S(F_j − F_i)   for single-nt neighbours,
 *
 * reversible w.r.t. `π_i ∝ (∏_p φ_{i,p}) · e^{F_i}` (restricted to the 61 sense
 * codons).  When `normalize` (default true) the off-diagonals are divided by the
 * equilibrium mean rate so `−Σ_i π_i Q_ii = 1`.
 *
 * @returns a fresh reversible {@link DenseRateMatrix} over the 61-codon alphabet
 *   whose stored equilibrium is the MutSel stationary `π`.
 */
export function buildMutSelRateMatrix(
    fitness: Real[],
    kappa: Real,
    nucFreqs: Real[],
    normalize = true,
): DenseRateMatrix {
    if (fitness.length !== N_AMINO_ACIDS) {
        throw new Error(`buildMutSelRateMatrix: expected ${N_AMINO_ACIDS} amino-acid fitnesses, got ${fitness.length}.`);
    }
    // Codon fitness = the fitness of the codon's amino acid ⇒ delegate to the
    // codon-level core (the AA level is the synonymous-constant special case).
    return buildMutSelRateMatrixCodon(codonFitnessFromAA(fitness), kappa, nucFreqs, normalize);
}

/**
 * Build the 61-codon reversible MutSel rate matrix from a per-CODON scaled-fitness
 * vector `codonFitness` (length {@link N_SENSE_CODONS}, in {@link STANDARD_CODON_ORDER};
 * synonymous codons may differ ⇒ codon-usage selection, the Yang–Nielsen FMutSel
 * parameterisation).  Identical rate law / stationary / reversibility to
 * {@link buildMutSelRateMatrix} — only the fitness indexing changes.  See that
 * function's docstring for the model.
 */
export function buildMutSelRateMatrixCodon(
    codonFitness: Real[],
    kappa: Real,
    nucFreqs: Real[],
    normalize = true,
): DenseRateMatrix {
    const n = N_SENSE_CODONS;
    if (codonFitness.length !== N_SENSE_CODONS) {
        throw new Error(`buildMutSelRateMatrixCodon: expected ${N_SENSE_CODONS} codon fitnesses, got ${codonFitness.length}.`);
    }
    if (nucFreqs.length !== 4) {
        throw new Error(`buildMutSelRateMatrixCodon: expected 4 nucleotide frequencies (ACGT), got ${nucFreqs.length}.`);
    }
    if (!(kappa >= 0)) throw new Error(`buildMutSelRateMatrixCodon: kappa must be >= 0 (got ${kappa}).`);
    const nucSum = nucFreqs.reduce((s, f) => s + f, 0);
    if (!(nucSum > 0)) throw new Error('buildMutSelRateMatrixCodon: nucleotide frequencies sum to a non-positive value.');
    const phi = nucFreqs.map(f => f / nucSum);

    const F = codonFitness;

    // Mutation-selection stationary π_i ∝ (∏_p φ_{i,p}) · e^{F_i}.
    const piUn = new Array<Real>(n);
    let piZ = 0;
    for (let i = 0; i < n; i++) {
        const c = STANDARD_CODON_ORDER[i];
        const piMut = phi[NUC_INDEX[c[0]]] * phi[NUC_INDEX[c[1]]] * phi[NUC_INDEX[c[2]]];
        const p = piMut * Util.exp(F[i]);
        piUn[i] = p;
        piZ += p;
    }
    const pi = piUn.map(p => p / piZ);

    const Q = new DenseRateMatrix(createDummyAlphabetMapping(codonAlphabet()), pi);

    let meanRate = 0;
    for (let i = 0; i < n; i++) {
        for (let j = 0; j < n; j++) {
            if (i === j) continue;
            const info = MUTSEL_CONNECTIVITY[i][j];
            if (!info.connected) continue;
            const mu = phi[info.targetNucIdx] * (info.transition ? kappa : 1);
            const rate = mu * fixationTerm(F[j] - F[i]);
            Q.setRate(i, j, rate);
            meanRate += pi[i] * rate;
        }
    }
    if (normalize && meanRate > 0) {
        const inv = 1 / meanRate;
        for (let i = 0; i < n; i++) {
            for (let j = 0; j < n; j++) {
                if (i === j) continue;
                const info = MUTSEL_CONNECTIVITY[i][j];
                if (!info.connected) continue;
                const mu = phi[info.targetNucIdx] * (info.transition ? kappa : 1);
                Q.setRate(i, j, mu * fixationTerm(F[j] - F[i]) * inv);
            }
        }
    }
    Q.setNegativeDiagonal();
    return Q;
}

// ---------------------------------------------------------------------------
// Priors + slot helpers
// ---------------------------------------------------------------------------

const FITNESS_SLOT = 'mutsel.fitness';
const KAPPA_SLOT = 'mutsel.kappa';

/** Read the length-20 fitness vector from state, falling back to `fallback`. */
function readFitness(state: ChainState, fallback: Real[]): Real[] {
    const s = state.extra.get(FITNESS_SLOT);
    return s ? (s.value as Real[]) : fallback;
}
function readScalar(state: ChainState, slot: string, fallback: Real): Real {
    const s = state.extra.get(slot);
    return s ? (s.value as Real[])[0] : fallback;
}

/** log N(x | 0, sd²) density (full normaliser included). */
function logNormalZeroMean(x: Real, sd: Real): Real {
    const v = sd * sd;
    return -0.5 * Util.log(2 * Math.PI * v) - (x * x) / (2 * v);
}

// ---------------------------------------------------------------------------
// Operators
// ---------------------------------------------------------------------------

/**
 * Per-amino-acid ADDITIVE random-walk MH on the fitness vector: on each propose,
 * pick a uniformly random FREE amino-acid index and shift its fitness by
 * `σ·Z, Z ~ N(0,1)`.  The additive Gaussian kernel is symmetric, so the proposal
 * Hastings ratio is `0` (the runner adds the target-LL + prior deltas).  σ adapts
 * toward the 1-D RW optimum (0.44) during burn-in (Extension F).
 */
export class MutSelFitnessSlideOperator implements Move {
    readonly name = 'fitnessSlide';
    readonly constraints = { preserves: [] };
    readonly effectClass: EffectClass[] = ['param'];
    readonly kind = 'mh' as const;
    readonly weight: Real;
    readonly descriptor: MoveDescriptor = paramSlideDescriptor({
        name: 'fitnessSlide', cliFlag: '--weight-mutsel-fitness', weightKey: 'weight_fitnessSlide', label: 'fitnessSlide',
        summary: "Per-amino-acid additive random-walk Metropolis slide on the MutSel scaled-fitness vector 'mutsel.fitness'.",
        owner: 'sampleMutsel', specRef: '\\secref{mutsel}',
    });
    private logSigma: Real;
    constructor(
        private readonly freeIndices: readonly number[],
        private readonly fallback: Real[],
        weight: Real,
        initialSigma: Real,
    ) {
        this.weight = weight;
        this.logSigma = Util.log(initialSigma);
    }
    serializeState(): { logSigma: number } { return { logSigma: this.logSigma }; }
    restoreState(state: unknown): void { this.logSigma = (state as { logSigma: number }).logSigma; }

    propose(state: ChainState, rng: RandomNumberGenerator): { proposed: ChainState; logHR: Real } {
        const cur = readFitness(state, this.fallback);
        const next = [...cur];
        // Pick a uniformly random FREE amino-acid coordinate (symmetric ⇒ no q-factor).
        const k = this.freeIndices[Math.min(this.freeIndices.length - 1, Math.floor(rng() * this.freeIndices.length))];
        const u1 = Math.max(rng(), 1e-300), u2 = rng();
        const z = Math.sqrt(-2 * Util.log(u1)) * Util.cos(2 * Math.PI * u2);
        next[k] = cur[k] + Util.exp(this.logSigma) * z;
        const patched = new Map(state.extra);
        patched.set(FITNESS_SLOT, { kind: 'RealArray', value: next });
        // Additive symmetric proposal ⇒ Hastings ratio 1 (logHR 0).
        return { proposed: { history: state.history, extra: patched }, logHR: 0 };
    }
    adapt(args: OperatorAdaptArgs): void {
        if (!args.isBurnIn) return;
        this.logSigma += (1 / Math.sqrt(args.iter + 1)) * (args.acceptanceRate - 0.44);
    }
}

/** Multiplicative (log-space) random-walk MH on the mutation κ slot — `κ' =
 *  κ·exp(σ·Z)`, proposal Hastings ratio `log(κ'/κ)`.  Mirrors goldman-yang's
 *  `ScalarLogSlideOperator`; the runner adds the target-LL + prior deltas. */
export class MutSelKappaSlideOperator implements Move {
    readonly name = 'kappaSlide';
    readonly constraints = { preserves: [] };
    readonly effectClass: EffectClass[] = ['param'];
    readonly kind = 'mh' as const;
    readonly weight: Real;
    readonly descriptor: MoveDescriptor = paramSlideDescriptor({
        name: 'kappaSlide', cliFlag: '--weight-mutsel-kappa', weightKey: 'weight_kappaSlide', label: 'kappaSlide',
        summary: "Multiplicative log-space random-walk Metropolis slide on the MutSel mutation ts/tv ratio 'mutsel.kappa'.",
        owner: 'sampleMutsel', specRef: '\\secref{mutsel}',
    });
    private logSigma: Real;
    constructor(private readonly fallback: Real, weight: Real, initialSigma: Real) {
        this.weight = weight;
        this.logSigma = Util.log(initialSigma);
    }
    serializeState(): { logSigma: number } { return { logSigma: this.logSigma }; }
    restoreState(state: unknown): void { this.logSigma = (state as { logSigma: number }).logSigma; }
    propose(state: ChainState, rng: RandomNumberGenerator): { proposed: ChainState; logHR: Real } {
        const x = readScalar(state, KAPPA_SLOT, this.fallback);
        const u1 = Math.max(rng(), 1e-300), u2 = rng();
        const z = Math.sqrt(-2 * Util.log(u1)) * Util.cos(2 * Math.PI * u2);
        const xNew = x * Util.exp(Util.exp(this.logSigma) * z);
        const patched = new Map(state.extra);
        patched.set(KAPPA_SLOT, { kind: 'RealArray', value: [xNew] });
        return { proposed: { history: state.history, extra: patched }, logHR: Util.log(xNew) - Util.log(x) };
    }
    adapt(args: OperatorAdaptArgs): void {
        if (!args.isBurnIn) return;
        this.logSigma += (1 / Math.sqrt(args.iter + 1)) * (args.acceptanceRate - 0.44);
    }
}

// ---------------------------------------------------------------------------
// The plugin term
// ---------------------------------------------------------------------------

export interface MutSelOpts {
    /** Nucleotide mutation frequencies φ (length 4, ACGT order).  Default uniform. */
    nucFreqs?: Real[];
    /** Initial mutation κ (ts/tv).  Default 2. */
    initialKappa?: Real;
    /** Also sample the mutation κ (adds `mutsel.kappa` + `kappaSlide`).  Default false. */
    sampleKappa?: boolean;
    /** Prior on κ.  Default Gamma(2,1), mean 2. */
    kappaPrior?: GammaPrior;
    /** SD of the zero-mean Gaussian prior on each free scaled fitness.  Default 2. */
    fitnessPriorSd?: Real;
    /** Initial fitness values, keyed by amino-acid letter (default: all 0).  Any
     *  omitted amino acid starts at 0. */
    initialFitness?: Record<string, Real>;
    /** Which amino acids are FREE (sampled).  Default: all 20 except the reference.
     *  The reference amino acid is always held at fitness 0 (identifiability). */
    freeAAs?: string[];
    /** The reference amino acid, fitness pinned to 0 (default 'A').  Must not be in `freeAAs`. */
    referenceAA?: string;
    /** Move weight for the fitness slide (default 1). */
    fitnessWeight?: Real;
    /** Move weight for the κ slide (default 1). */
    kappaWeight?: Real;
    /** Initial additive-RW step σ for the fitness slide (default 0.5); adapted in burn-in. */
    initialSigma?: Real;
    /** Initial multiplicative-RW step σ for the κ slide (default 0.3); adapted in burn-in. */
    kappaSigma?: Real;
    /** Rescale Q to unit expected rate (default true; #163 convention). */
    normalize?: boolean;
    /** Fitness parameterisation: `'aa'` (default, 20 amino-acid fitnesses, synonymous-neutral —
     *  the swMutSel / FMutSel0 family) or `'codon'` (61 sense-codon fitnesses, so synonymous
     *  codons may differ ⇒ codon-usage selection — the Yang–Nielsen FMutSel family). */
    fitnessMode?: 'aa' | 'codon';
    /** (codon mode) The reference CODON, fitness pinned to 0 (default the first sense codon). */
    referenceCodon?: string;
    /** (codon mode) Which codons are FREE (sampled).  Default: all sense codons except the reference. */
    freeCodons?: string[];
    /** (codon mode) Initial fitness values keyed by codon (default all 0). */
    initialCodonFitness?: Record<string, Real>;
}

/**
 * The MutSel (mutation–selection) codon plugin term.  Owns `mutsel.fitness` (a
 * length-20 amino-acid scaled-fitness vector, reference AA pinned to 0) and, when
 * `sampleKappa`, `mutsel.kappa`; overrides the `'substitution-felsenstein'`
 * factor with a 61-codon MutSel `Q` rebuilt from those slots; and resamples the
 * free fitnesses (additive slide) + κ (multiplicative slide).  See the file
 * header for the model + wiring rationale.
 */
export function mutSelPrior(opts: MutSelOpts = {}): LogTargetTerm {
    const nucFreqs = opts.nucFreqs ?? [0.25, 0.25, 0.25, 0.25];
    if (nucFreqs.length !== 4) {
        throw new Error(`mutSelPrior: nucFreqs must have length 4 (ACGT), got ${nucFreqs.length}.`);
    }
    const initialKappa = opts.initialKappa ?? 2;
    const sampleKappa = opts.sampleKappa ?? false;
    const kappaPrior: GammaPrior = opts.kappaPrior ?? { shape: 2, rate: 1 };
    const fitnessPriorSd = opts.fitnessPriorSd ?? 2;
    const normalize = opts.normalize ?? true;
    const mode = opts.fitnessMode ?? 'aa';

    // The fitness vector's dimension + reference/free indexing + Q builder depend on the
    // parameterisation.  In BOTH cases the term owns a single length-`dim` `mutsel.fitness`
    // RealArray, one coordinate pinned to 0 (identifiability), the rest free.
    let dim = 0;
    let refIdx = 0;
    let freeIndices: number[] = [];
    const initialFitness = (() => {
        if (mode === 'codon') {
            dim = N_SENSE_CODONS;
            const codonIndex = (c: string) => {
                const k = STANDARD_CODON_ORDER.indexOf(c);
                if (k < 0) throw new Error(`mutSelPrior: '${c}' is not one of the ${N_SENSE_CODONS} sense codons.`);
                return k;
            };
            refIdx = codonIndex(opts.referenceCodon ?? STANDARD_CODON_ORDER[0]);
            const freeSet = opts.freeCodons
                ? opts.freeCodons.map(codonIndex)
                : STANDARD_CODON_ORDER.map((_, k) => k);
            freeIndices = freeSet.filter(k => k !== refIdx);
            const f = new Array<Real>(dim).fill(0);
            if (opts.initialCodonFitness) for (const [c, v] of Object.entries(opts.initialCodonFitness)) f[codonIndex(c)] = v;
            f[refIdx] = 0;
            return f;
        }
        dim = N_AMINO_ACIDS;
        refIdx = aaIndex(opts.referenceAA ?? 'A');
        const freeSet = opts.freeAAs
            ? opts.freeAAs.map(aaIndex)
            : AA_ORDER.split('').map((_, k) => k).filter(k => k !== refIdx);
        freeIndices = freeSet.filter(k => k !== refIdx);
        const f = new Array<Real>(dim).fill(0);
        if (opts.initialFitness) for (const [aa, v] of Object.entries(opts.initialFitness)) f[aaIndex(aa)] = v;
        f[refIdx] = 0;
        return f;
    })();
    if (freeIndices.length === 0) {
        throw new Error(`mutSelPrior: no free ${mode === 'codon' ? 'codon' : 'amino-acid'} fitnesses to sample (the reference alone is fixed).`);
    }

    // The mode-appropriate Q builder from a length-`dim` fitness vector.
    const buildQ = (fitness: Real[], kappa: Real) =>
        mode === 'codon'
            ? buildMutSelRateMatrixCodon(fitness, kappa, nucFreqs, normalize)
            : buildMutSelRateMatrix(fitness, kappa, nucFreqs, normalize);

    const stateSchema: { slotName: string; kind: string }[] = [{ slotName: FITNESS_SLOT, kind: 'RealArray' }];
    if (sampleKappa) stateSchema.push({ slotName: KAPPA_SLOT, kind: 'RealArray' });

    const subOverride: LikelihoodFactorOverride = async (history, _params, extra) => {
        const fitness = (extra.get(FITNESS_SLOT)?.value as Real[] | undefined) ?? initialFitness;
        const kappa = (extra.get(KAPPA_SLOT)?.value as Real[] | undefined)?.[0] ?? initialKappa;
        return computeLogSub(history, buildQ(fitness, kappa));
    };

    const operators: Operator[] = [
        new MutSelFitnessSlideOperator(freeIndices, initialFitness, opts.fitnessWeight ?? 1, opts.initialSigma ?? 0.5),
    ];
    if (sampleKappa) {
        operators.push(new MutSelKappaSlideOperator(initialKappa, opts.kappaWeight ?? 1, opts.kappaSigma ?? 0.3));
    }

    return {
        name: 'mutsel',
        stateSchema,
        requiredConstraints: {},
        operators,
        likelihoodFactorOverrides: new Map([['substitution-felsenstein', subOverride]]),
        sampleInitial: (_rng: RandomNumberGenerator) => {
            const m = new Map<string, StateSlot>();
            m.set(FITNESS_SLOT, { kind: 'RealArray', value: [...initialFitness] });
            if (sampleKappa) m.set(KAPPA_SLOT, { kind: 'RealArray', value: [initialKappa] });
            return m;
        },
        logProb: (state: ChainState): Real => {
            const fitness = readFitness(state, initialFitness);
            let lp = 0;
            for (const k of freeIndices) lp += logNormalZeroMean(fitness[k], fitnessPriorSd);
            if (sampleKappa) lp += logGammaDensity(readScalar(state, KAPPA_SLOT, initialKappa), kappaPrior);
            return lp;
        },
    };
}
