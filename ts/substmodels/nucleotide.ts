/**
 * Parametric NUCLEOTIDE substitution models — JC69, K80, HKY85 — over DNA (ACGT) or RNA (ACGU).
 *
 * A thin plugin on the {@link goldmanYangKaKsPrior} pattern (own the `'substitution-felsenstein'`
 * factor + resample a scalar): build a reversible 4×4 `Q` from `(κ, π)` using the
 * transition/transversion classifier, score the shared per-column Felsenstein sum, and resample `κ`
 * via a multiplicative log-space slide.  The alphabet carries DNA-vs-RNA (T ↔ U) — the math is
 * identical — so one plugin serves both.  GTR-DNA/RNA is just the existing {@link gtr} plugin on a
 * 4-symbol alphabet (6 free exchangeabilities), so it is not re-implemented here.
 *
 * The three models are the same `Q_ij = π_j · (transition ? κ : 1)` with:
 *   - **JC69**: κ = 1, uniform π (no free parameters — a fixed substitution override);
 *   - **K80**:  κ free, uniform π (one parameter, the ts/tv ratio);
 *   - **HKY85**: κ free, π supplied/empirical (κ + base composition).
 */

import { Real, RandomNumberGenerator , Util } from '../mathutil';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { type Move } from '../moves/move';
import { paramSlideDescriptor, type MoveDescriptor } from '../moves/move-descriptor';
import {
    ChainState, StateSlot, LogTargetTerm, Operator, OperatorAdaptArgs, LikelihoodFactorOverride, EffectClass,
} from '../priors';
import { computeLogSub } from '../mcmc';
import { GammaPrior, logGammaDensity } from './goldman-yang';

export type NucleotideModel = 'jc69' | 'k80' | 'hky85';

/** A change is a TRANSITION iff both symbols are purines (A, G) or both are pyrimidines (C, T, **or
 *  U** — RNA) — everything else is a transversion.  Handles the DNA and RNA alphabets alike. */
export function isNucleotideTransition(a: string, b: string): boolean {
    const purine = (n: string) => n === 'A' || n === 'G';
    const pyrimidine = (n: string) => n === 'C' || n === 'T' || n === 'U';
    return (purine(a) && purine(b)) || (pyrimidine(a) && pyrimidine(b));
}

/**
 * Build a reversible 4×4 nucleotide rate matrix `Q_ij = π_j · (transition ? κ : 1)` (i ≠ j; the
 * diagonal is the negative row sum).  `alphabet` is the 4-symbol nucleotide alphabet (DNA `ACGT` or
 * RNA `ACGU`); `freqs` the equilibrium π (length 4, rescaled to a simplex here).  Reversible w.r.t. π
 * (`s_ij = s_ji`), so the Felsenstein likelihood is root-independent.  Normalised to unit expected
 * rate by default (branch lengths in expected substitutions/site — the #163 convention).
 */
export function buildNucleotideRateMatrix(kappa: Real, freqs: Real[], alphabet: Alphabet, normalize = true): DenseRateMatrix {
    const n = alphabet.length;
    if (n !== 4) throw new Error(`buildNucleotideRateMatrix: expected a 4-symbol nucleotide alphabet, got ${n}.`);
    if (freqs.length !== 4) throw new Error(`buildNucleotideRateMatrix: expected 4 frequencies, got ${freqs.length}.`);
    if (!(kappa >= 0)) throw new Error(`buildNucleotideRateMatrix: kappa must be >= 0 (got ${kappa}).`);
    const freqSum = freqs.reduce((s, f) => s + f, 0);
    if (!(freqSum > 0)) throw new Error('buildNucleotideRateMatrix: frequencies sum to a non-positive value.');
    const pi = freqs.map((f) => f / freqSum);
    const Q = new DenseRateMatrix(createDummyAlphabetMapping(alphabet), pi);
    const sOf = (i: number, j: number) => (isNucleotideTransition(alphabet[i], alphabet[j]) ? kappa : 1);
    let meanRate = 0;
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
        if (i === j) continue;
        const rate = pi[j] * sOf(i, j);
        Q.setRate(i, j, rate);
        meanRate += pi[i] * rate;
    }
    if (normalize && meanRate > 0) {
        const inv = 1 / meanRate;
        for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
            if (i === j) continue;
            Q.setRate(i, j, pi[j] * sOf(i, j) * inv);
        }
    }
    Q.setNegativeDiagonal();
    return Q;
}

const KAPPA_SLOT = 'nt.kappa';

function readScalar(state: ChainState, slot: string, fallback: Real): Real {
    const s = state.extra.get(slot);
    return s ? (s.value as Real[])[0] : fallback;
}

/** Multiplicative (log-space) random-walk MH on a single positive scalar slot — the κ-slide, mirroring
 *  goldman-yang's `ScalarLogSlideOperator`.  Returns only the proposal Hastings ratio `log(x'/x)`; the
 *  runner adds the target-LL + prior deltas.  Adapts σ toward the 1-D RW optimum (0.44) in burn-in. */
class KappaSlideOperator implements Move {
    readonly name = 'kappaSlide';
    readonly constraints = { preserves: [] };
    readonly effectClass: EffectClass[] = ['param'];
    readonly kind = 'mh' as const;
    readonly weight: Real;
    readonly descriptor: MoveDescriptor = paramSlideDescriptor({
        name: 'kappaSlide', cliFlag: '--weight-kappa', weightKey: 'kappaWeight', label: 'kappaSlide',
        summary: "Multiplicative log-space random-walk Metropolis slide on the HKY85 'codon.kappa' (ts/tv) scalar.",
        owner: 'nucleotide', specRef: '\\secref{subparam}',
    });
    private logSigma: Real;
    constructor(private readonly fallback: Real, weight: Real, initialSigma: Real) {
        this.weight = weight;
        this.logSigma = Util.log(initialSigma);
    }
    /** Explicit adaptation state (the `logSigma` step size) — so it survives a checkpoint instead of
     *  escaping in a closure.  Mirrors goldman-yang's `ScalarLogSlideOperator`. */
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

export interface NucleotideModelOpts {
    /** Which model.  Determines whether κ is free and whether π is uniform or supplied. */
    model: NucleotideModel;
    /** The 4-symbol nucleotide alphabet (DNA `['A','C','G','T']` or RNA `['A','C','G','U']`). */
    alphabet: Alphabet;
    /** Equilibrium π (length 4).  Ignored (forced uniform) for JC69/K80; required for HKY85.
     *  Default uniform (0.25 each). */
    freqs?: Real[];
    /** Prior on κ (HKY85/K80).  Default Gamma(2,1), mean 2. */
    kappaPrior?: GammaPrior;
    /** Initial κ (default 2). */
    initialKappa?: Real;
    /** Move weight for the κ slide (default 1). */
    kappaWeight?: Real;
    /** Initial log-space RW step σ (default 0.3); adapted in burn-in. */
    initialSigma?: Real;
    /** Rescale Q to unit expected rate (default true). */
    normalize?: boolean;
}

/**
 * A parametric nucleotide-model plugin term (JC69 / K80 / HKY85).  Owns `nt.kappa` (K80/HKY85 only),
 * overrides the `'substitution-felsenstein'` factor with a 4×4 nucleotide `Q` rebuilt from κ + π, and
 * resamples κ via a multiplicative slide.  JC69 has no free parameters (a fixed substitution override).
 */
export function nucleotideModelPrior(opts: NucleotideModelOpts): LogTargetTerm {
    const { model, alphabet } = opts;
    if (alphabet.length !== 4) throw new Error(`nucleotideModelPrior: ${model} needs a 4-symbol alphabet, got ${alphabet.length}.`);
    const uniform = [0.25, 0.25, 0.25, 0.25];
    const freqs = model === 'hky85' ? (opts.freqs ?? uniform) : uniform;   // JC69/K80 are uniform-π by definition
    const sampleKappa = model !== 'jc69';                                  // JC69 fixes κ = 1
    const kappaPrior: GammaPrior = opts.kappaPrior ?? { shape: 2, rate: 1 };
    const initialKappa = model === 'jc69' ? 1 : (opts.initialKappa ?? 2);
    const normalize = opts.normalize ?? true;

    const subOverride: LikelihoodFactorOverride = async (history, _params, extra) => {
        const kappa = sampleKappa ? ((extra.get(KAPPA_SLOT)?.value as Real[] | undefined)?.[0] ?? initialKappa) : 1;
        return computeLogSub(history, buildNucleotideRateMatrix(kappa, freqs, alphabet, normalize));
    };

    const operators: Operator[] = sampleKappa
        ? [new KappaSlideOperator(initialKappa, opts.kappaWeight ?? 1, opts.initialSigma ?? 0.3)]
        : [];
    const stateSchema = sampleKappa ? [{ slotName: KAPPA_SLOT, kind: 'RealArray' }] : [];

    return {
        name: `nucleotide-${model}`,
        stateSchema,
        requiredConstraints: {},
        operators,
        likelihoodFactorOverrides: new Map([['substitution-felsenstein', subOverride]]),
        sampleInitial: (_rng: RandomNumberGenerator) => {
            const m = new Map<string, StateSlot>();
            if (sampleKappa) m.set(KAPPA_SLOT, { kind: 'RealArray', value: [initialKappa] });
            return m;
        },
        logProb: (state: ChainState): Real =>
            sampleKappa ? logGammaDensity(readScalar(state, KAPPA_SLOT, initialKappa), kappaPrior) : 0,
    };
}
