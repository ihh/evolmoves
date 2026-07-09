/**
 * Goldman–Yang (1994) codon substitution model — a worked F5.5 plugin example
 * (roadmap F5.5 "Ka/Ks worked plugin example"; no LaTeX-spec section yet — the GY94
 * codon model is a published external model that would be formalised in the house
 * style + `\cite`d by a future proposed `main.tex` amendment, not written here).
 *
 * ## What it demonstrates
 *
 * This is the reference **"own your own substitution factor + resample a scalar
 * parameter"** plugin: the shortest end-to-end path from "I have a substitution
 * model with a free parameter" to "the sampler estimates that parameter's
 * posterior."  It exercises three of the F5.5 extension points — C (a
 * `'substitution-felsenstein'` factor override), plus term operators with the
 * adaptation hook (F) — without needing any new framework machinery.
 *
 * ## The model
 *
 * The Goldman–Yang codon rate matrix over the 61 sense codons (stops excluded):
 * for two codons `i != j` differing at a SINGLE nucleotide position (all
 * multi-change instantaneous rates are 0),
 *
 *   Q_ij = π_j · (transition ? κ : 1) · (synonymous ? 1 : ω)
 *
 * where
 *   - `π_j` is the equilibrium frequency of codon `j` (F61: empirical / supplied);
 *   - `κ` is the transition/transversion rate ratio (a purine↔purine or
 *     pyrimidine↔pyrimidine change is a transition);
 *   - `ω = dN/dS` scales every NON-synonymous change (the codons translate to
 *     different amino acids).  `ω < 1` ⇒ purifying selection, `ω = 1` ⇒ neutral,
 *     `ω > 1` ⇒ positive/diversifying selection.  This is the biological quantity
 *     of interest ("Ka/Ks").
 *
 * `Q_ij = π_j · s_ij` with `s_ij` symmetric (κ, ω, the synonymy flag and the
 * single-change connectivity are all symmetric in `i,j`), so `Q` is REVERSIBLE
 * (`π_i Q_ij = π_j Q_ji`): the Felsenstein column likelihood is root-independent
 * (pulley principle), and the scalar-MH resampling below is a textbook reversible
 * move.  `Q` is rescaled to unit expected substitution rate by default (the #163
 * convention — branch lengths carry the absolute scale, in expected
 * substitutions per codon site).
 *
 * ## How the pieces wire together (mirrors the MixFrag `boundExtra`-read pattern)
 *
 *   - The term OWNS the `codon.omega` (and, when `sampleKappa`, `codon.kappa`)
 *     slots (Extension D `RealArray`, length-1 scalars).
 *   - Its `'substitution-felsenstein'` override READS ω/κ from the bound `extra`,
 *     rebuilds `Q`, and scores the substitution likelihood via the shared
 *     {@link computeLogSub} (the SAME per-column Felsenstein sum the base target
 *     uses — one implementation, no divergence).  This is pattern (2) from
 *     `ts/tkf.ts` (own your factor) rather than the closed built-in slot-fold:
 *     a 61-codon `Q` is not a TKF92 parameter shape.
 *   - The `codon.omegaSlide` / `codon.kappaSlide` operators are multiplicative
 *     (log-space) random-walk MH moves.  They return ONLY the proposal Hastings
 *     ratio `log(x'/x)` (the Jacobian of the multiplicative proposal); the runner
 *     adds `(newLL − currentLL) + (newPrior − currentPrior)` — where `newLL`
 *     re-scores through the override under the proposed slot (via `bindExtra`),
 *     and `newPrior` is this term's `logProb`.  Sum = the full log acceptance ratio.
 *   - `logProb` is the ω/κ prior density (Gamma, in ω/κ space).
 *
 * The plugin is used together with codon-tokenised input (the F2.3 prefix-code
 * codon parser, `ts/substmodels/codon.ts`): the history's leaf sequences and MSA
 * columns are over the 61-codon alphabet.
 */

import { Real, RandomNumberGenerator , Util } from '../mathutil';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping } from '../sequence';
import { type Move } from '../moves/move';
import { paramSlideDescriptor, type MoveDescriptor } from '../moves/move-descriptor';
import {
    ChainState, StateSlot, LogTargetTerm, Operator, OperatorAdaptArgs, LikelihoodFactorOverride, EffectClass,
} from '../priors';
import { computeLogSub } from '../mcmc';
import {
    STANDARD_CODON_ORDER, STANDARD_GENETIC_CODE, codonAlphabet,
} from './codon';

// ---------------------------------------------------------------------------
// Codon connectivity (ω/κ-independent — precomputed once from the genetic code)
// ---------------------------------------------------------------------------

/** A purine↔purine (A,G) or pyrimidine↔pyrimidine (C,T) change is a transition;
 *  everything else is a transversion. */
function isTransition(a: string, b: string): boolean {
    const purine = (n: string) => n === 'A' || n === 'G';
    const pyrimidine = (n: string) => n === 'C' || n === 'T';
    return (purine(a) && purine(b)) || (pyrimidine(a) && pyrimidine(b));
}

/** Per-ordered-pair Goldman–Yang connectivity: whether codons `i,j` differ at a
 *  single nucleotide (instantaneously connected), and if so whether that change
 *  is a transition and whether the substitution is synonymous. */
interface CodonPairInfo {
    connected: boolean;   // differ at exactly one nucleotide position
    transition: boolean;  // the single differing change is a transition
    synonymous: boolean;  // the two codons translate to the same amino acid
}

/** `CODON_CONNECTIVITY[i][j]` for the 61 sense codons in {@link STANDARD_CODON_ORDER}.
 *  Depends only on the genetic code, so it is built once at module load and shared
 *  by every `Q` rebuild (each ω/κ change is then an O(61²) fill of the cached table).
 */
const CODON_CONNECTIVITY: CodonPairInfo[][] = (() => {
    const codons = STANDARD_CODON_ORDER;
    const n = codons.length;
    const table: CodonPairInfo[][] = Array.from({ length: n }, () =>
        Array.from({ length: n }, () => ({ connected: false, transition: false, synonymous: false })));
    for (let i = 0; i < n; i++) {
        const ci = codons[i];
        const aai = STANDARD_GENETIC_CODE[ci];
        for (let j = 0; j < n; j++) {
            if (i === j) continue;
            const cj = codons[j];
            // Positions at which the two codons differ.
            let diffCount = 0;
            let diffA = '', diffB = '';
            for (let p = 0; p < 3; p++) {
                if (ci[p] !== cj[p]) { diffCount++; diffA = ci[p]; diffB = cj[p]; }
            }
            if (diffCount === 1) {
                table[i][j] = {
                    connected: true,
                    transition: isTransition(diffA, diffB),
                    synonymous: aai === STANDARD_GENETIC_CODE[cj],
                };
            }
        }
    }
    return table;
})();

/** Number of sense codons (61 for the standard code). */
export const N_SENSE_CODONS = STANDARD_CODON_ORDER.length;

// ---------------------------------------------------------------------------
// The GY94 rate matrix
// ---------------------------------------------------------------------------

/**
 * Build the Goldman–Yang (1994) codon rate matrix from `ω` (dN/dS), `κ` (ts/tv),
 * and codon equilibrium frequencies `codonFreqs` (length 61, in
 * {@link STANDARD_CODON_ORDER} order; need not be normalised — they are rescaled
 * to sum to 1 here).
 *
 * `Q_ij = π_j · (transition ? κ : 1) · (synonymous ? 1 : ω)` for single-nucleotide
 * neighbours, 0 otherwise; the diagonal is the negative row sum.  When
 * `normalize` (default true) the off-diagonals are divided by the equilibrium
 * mean rate `μ̄ = Σ_{i≠j} π_i Q_ij = Σ_{i≠j} π_i π_j s_ij`, so `−Σ_i π_i Q_ii = 1`
 * and branch lengths are in expected substitutions per codon site.
 *
 * @returns a fresh reversible {@link DenseRateMatrix} over the 61-codon alphabet.
 */
export function buildGY94RateMatrix(
    omega: Real,
    kappa: Real,
    codonFreqs: Real[],
    normalize = true,
): DenseRateMatrix {
    const n = N_SENSE_CODONS;
    if (codonFreqs.length !== n) {
        throw new Error(
            `buildGY94RateMatrix: expected ${n} codon frequencies (one per sense codon), got ${codonFreqs.length}.`);
    }
    if (!(omega >= 0) || !(kappa >= 0)) {
        throw new Error(`buildGY94RateMatrix: omega and kappa must be >= 0 (got omega=${omega}, kappa=${kappa}).`);
    }
    // Normalise the supplied frequencies to a proper simplex.
    const freqSum = codonFreqs.reduce((s, f) => s + f, 0);
    if (!(freqSum > 0)) throw new Error('buildGY94RateMatrix: codon frequencies sum to a non-positive value.');
    const pi = codonFreqs.map(f => f / freqSum);

    const mapping = createDummyAlphabetMapping(codonAlphabet());
    const Q = new DenseRateMatrix(mapping, pi);

    let meanRate = 0;
    for (let i = 0; i < n; i++) {
        for (let j = 0; j < n; j++) {
            if (i === j) continue;
            const info = CODON_CONNECTIVITY[i][j];
            if (!info.connected) continue;
            const s = (info.transition ? kappa : 1) * (info.synonymous ? 1 : omega);
            const rate = pi[j] * s;
            Q.setRate(i, j, rate);
            meanRate += pi[i] * rate;   // π_i Q_ij accumulates the equilibrium flux
        }
    }
    if (normalize && meanRate > 0) {
        const inv = 1 / meanRate;
        for (let i = 0; i < n; i++) {
            for (let j = 0; j < n; j++) {
                if (i === j) continue;
                const info = CODON_CONNECTIVITY[i][j];
                if (!info.connected) continue;
                const s = (info.transition ? kappa : 1) * (info.synonymous ? 1 : omega);
                Q.setRate(i, j, pi[j] * s * inv);
            }
        }
    }
    Q.setNegativeDiagonal();
    return Q;
}

// ---------------------------------------------------------------------------
// Priors + slot helpers
// ---------------------------------------------------------------------------

/** A Gamma(shape, rate) prior specification (mean = shape/rate). */
export interface GammaPrior { shape: Real; rate: Real; }

/** log Gamma(x | shape, rate) density (rate parameterisation), up to the caller's
 *  choice of whether the normaliser matters.  Full normaliser included so a
 *  cross-parameter comparison (or a marginal-likelihood check) is exact. */
export function logGammaDensity(x: Real, p: GammaPrior): Real {
    if (x <= 0) return -Infinity;
    const { shape, rate } = p;
    // log( rate^shape / Γ(shape) · x^{shape-1} · e^{-rate·x} )
    return shape * Util.log(rate) - logGamma(shape) + (shape - 1) * Util.log(x) - rate * x;
}

/** Lanczos log-Γ (g=7, n=9), accurate to ~1e-13 for x>0 — enough for a prior
 *  normaliser.  Local copy to keep the plugin self-contained. */
function logGamma(x: Real): Real {
    const g = 7;
    const c = [
        0.99999999999980993, 676.5203681218851, -1259.1392167224028,
        771.32342877765313, -176.61502916214059, 12.507343278686905,
        -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7,
    ];
    if (x < 0.5) {
        // Reflection: Γ(x)Γ(1−x) = π / sin(πx)
        return Util.log(Math.PI / Util.sin(Math.PI * x)) - logGamma(1 - x);
    }
    x -= 1;
    let a = c[0];
    const t = x + g + 0.5;
    for (let i = 1; i < g + 2; i++) a += c[i] / (x + i);
    return 0.5 * Util.log(2 * Math.PI) + (x + 0.5) * Util.log(t) - t + Util.log(a);
}

const OMEGA_SLOT = 'codon.omega';
const KAPPA_SLOT = 'codon.kappa';

function readScalar(state: ChainState, slot: string, fallback: Real): Real {
    const s = state.extra.get(slot);
    if (!s) return fallback;
    return (s.value as Real[])[0];
}

// ---------------------------------------------------------------------------
// The multiplicative-slide MH operator (shared by ω and κ)
// ---------------------------------------------------------------------------

/** A multiplicative (log-space) random-walk MH operator on a single positive
 *  scalar slot.  Proposal `x' = x·exp(σ·Z)`, `Z ~ N(0,1)`; the returned `logHR`
 *  is the proposal Hastings ratio `log(x'/x)` (the Jacobian of the multiplicative
 *  move — the Gaussian kernel is symmetric in log-space and cancels).  The runner
 *  supplies the target-LL and prior deltas.  Adapts `σ` toward the 1-D RW optimum
 *  (0.44) during burn-in (Extension F). */
export class ScalarLogSlideOperator implements Move {
    readonly name: string;
    readonly constraints = { preserves: [] };
    readonly effectClass: EffectClass[] = ['param'];
    readonly weight: Real;
    readonly kind = 'mh' as const;
    readonly descriptor: MoveDescriptor;
    private logSigma: Real;
    private readonly targetRate = 0.44;

    constructor(
        private readonly slot: string,
        private readonly fallback: Real,
        weight: Real,
        initialSigma: Real,
    ) {
        this.name = slot === OMEGA_SLOT ? 'omegaSlide' : slot === KAPPA_SLOT ? 'kappaSlide' : `${slot}.slide`;
        this.weight = weight;
        this.logSigma = Util.log(initialSigma);
        this.descriptor = paramSlideDescriptor({
            name: this.name, cliFlag: `--weight-${this.name}`, weightKey: `weight_${this.name}`, label: this.name,
            summary: `Multiplicative log-space random-walk Metropolis slide on the '${slot}' scalar.`,
            owner: 'sampleGyOmega', specRef: '\\secref{subparam}',
        });
    }

    /** Explicit adaptation state (the `logSigma` step size) — so it can be serialized into a checkpoint
     *  instead of silently escaping on resume.  This is the whole point of the Move contract. */
    serializeState(): { logSigma: number } { return { logSigma: this.logSigma }; }
    restoreState(state: unknown): void { this.logSigma = (state as { logSigma: number }).logSigma; }

    propose(state: ChainState, rng: RandomNumberGenerator): { proposed: ChainState; logHR: Real } {
        const x = readScalar(state, this.slot, this.fallback);
        const sigma = Util.exp(this.logSigma);
        // Box–Muller standard normal from two uniforms.
        const u1 = Math.max(rng(), 1e-300), u2 = rng();
        const z = Math.sqrt(-2 * Util.log(u1)) * Util.cos(2 * Math.PI * u2);
        const xNew = x * Util.exp(sigma * z);
        const patched = new Map(state.extra);
        patched.set(this.slot, { kind: 'RealArray', value: [xNew] });
        // Proposal Hastings ratio for the multiplicative kernel: q(x|x')/q(x'|x) = x'/x.
        const logHR = Util.log(xNew) - Util.log(x);
        return { proposed: { history: state.history, extra: patched }, logHR };
    }

    adapt(args: OperatorAdaptArgs): void {
        if (!args.isBurnIn) return;
        const lr = 1 / Math.sqrt(args.iter + 1);
        this.logSigma += lr * (args.acceptanceRate - this.targetRate);
    }
}

// ---------------------------------------------------------------------------
// The plugin term
// ---------------------------------------------------------------------------

export interface GoldmanYangOpts {
    /** Codon equilibrium frequencies (length 61, {@link STANDARD_CODON_ORDER}
     *  order).  Default: uniform (1/61 each).  Supply empirical F61 (e.g. the
     *  ECM rootprob, or observed codon counts) for a realistic fit. */
    codonFreqs?: Real[];
    /** Prior on ω = dN/dS.  Default Gamma(1,1) = Exponential(1), mean 1 (neutral). */
    omegaPrior?: GammaPrior;
    /** Prior on κ = ts/tv.  Default Gamma(2,1), mean 2 (typical transition bias). */
    kappaPrior?: GammaPrior;
    /** Initial ω. Default 0.4 (mild purifying selection — a common starting point). */
    initialOmega?: Real;
    /** Initial κ. Default 2. */
    initialKappa?: Real;
    /** Also sample κ (adds the `codon.kappa` slot + `kappaSlide` operator).
     *  When false (default) κ is held at `initialKappa`. */
    sampleKappa?: boolean;
    /** Move weight for the ω slide (default 1). */
    omegaWeight?: Real;
    /** Move weight for the κ slide (default 1). */
    kappaWeight?: Real;
    /** Initial log-space RW step σ (default 0.3); adapted during burn-in. */
    initialSigma?: Real;
    /** Rescale Q to unit expected rate (default true; #163 convention). */
    normalize?: boolean;
}

/**
 * The Goldman–Yang Ka/Ks plugin term.  Owns `codon.omega` (+ `codon.kappa` when
 * `sampleKappa`), overrides the `'substitution-felsenstein'` factor with a GY94
 * codon `Q` rebuilt from those slots, and provides multiplicative-slide MH
 * operators to resample them.  See the file header for the wiring rationale.
 */
export function goldmanYangKaKsPrior(opts: GoldmanYangOpts = {}): LogTargetTerm {
    const codonFreqs = opts.codonFreqs ?? Array(N_SENSE_CODONS).fill(1 / N_SENSE_CODONS);
    if (codonFreqs.length !== N_SENSE_CODONS) {
        throw new Error(
            `goldmanYangKaKsPrior: codonFreqs must have length ${N_SENSE_CODONS}, got ${codonFreqs.length}.`);
    }
    const omegaPrior: GammaPrior = opts.omegaPrior ?? { shape: 1, rate: 1 };
    const kappaPrior: GammaPrior = opts.kappaPrior ?? { shape: 2, rate: 1 };
    const initialOmega = opts.initialOmega ?? 0.4;
    const initialKappa = opts.initialKappa ?? 2;
    const sampleKappa = opts.sampleKappa ?? false;
    const normalize = opts.normalize ?? true;
    const initialSigma = opts.initialSigma ?? 0.3;

    const stateSchema: { slotName: string; kind: string }[] = [
        { slotName: OMEGA_SLOT, kind: 'RealArray' },
    ];
    if (sampleKappa) stateSchema.push({ slotName: KAPPA_SLOT, kind: 'RealArray' });

    // Extension C: the substitution factor override reads ω/κ from the bound
    // extra, rebuilds Q, and scores the shared per-column Felsenstein sum.
    const subOverride: LikelihoodFactorOverride = async (history, _params, extra) => {
        const omega = (extra.get(OMEGA_SLOT)?.value as Real[] | undefined)?.[0] ?? initialOmega;
        const kappa = (extra.get(KAPPA_SLOT)?.value as Real[] | undefined)?.[0] ?? initialKappa;
        const Q = buildGY94RateMatrix(omega, kappa, codonFreqs, normalize);
        return computeLogSub(history, Q);
    };

    const operators: Operator[] = [
        new ScalarLogSlideOperator(OMEGA_SLOT, initialOmega, opts.omegaWeight ?? 1, initialSigma),
    ];
    if (sampleKappa) {
        operators.push(new ScalarLogSlideOperator(KAPPA_SLOT, initialKappa, opts.kappaWeight ?? 1, initialSigma));
    }

    return {
        name: 'goldman-yang-kaks',
        stateSchema,
        requiredConstraints: {},
        operators,
        likelihoodFactorOverrides: new Map([['substitution-felsenstein', subOverride]]),
        sampleInitial: (_rng: RandomNumberGenerator) => {
            const m = new Map<string, StateSlot>();
            m.set(OMEGA_SLOT, { kind: 'RealArray', value: [initialOmega] });
            if (sampleKappa) m.set(KAPPA_SLOT, { kind: 'RealArray', value: [initialKappa] });
            return m;
        },
        logProb: (state: ChainState): Real => {
            const omega = readScalar(state, OMEGA_SLOT, initialOmega);
            let lp = logGammaDensity(omega, omegaPrior);
            if (sampleKappa) {
                const kappa = readScalar(state, KAPPA_SLOT, initialKappa);
                lp += logGammaDensity(kappa, kappaPrior);
            }
            return lp;
        },
    };
}
