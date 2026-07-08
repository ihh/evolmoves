/**
 * S1 covarion / SSRV — a Markov-modulated rate-switch substitution model (`\secref{raser}`), the
 * foundation of RASER (Rate Shift EstimatoR; Penn et al. 2008) and the covarion (Tuffley-Steel
 * 1998; Galtier 2001).  A hidden rate-class process switches ALONG branches at rate ν, tensored
 * with the substitution CTMC, so the compound (rate-class × residue) generator is
 *
 *   Q = Q_switch ⊗ I_A + I_m ⊗ diag(r_1 Q, …, r_m Q),
 *
 * with m Γ-discretised rate multipliers r_k (mean 1) and a Poisson switch `Q_switch = ν(F−I)`,
 * `F[k][l]=w_l` (stationary = the class weights w).  The whole compound Q is reversible w.r.t.
 * `π(k,x)=w_k·π_base(x)`, so Felsenstein pruning on the m·A compound state is root-independent.
 * The tree likelihood is the ORDINARY per-column Felsenstein on the DENSE compound generator
 * (NOT block-diagonal — the switch couples classes, so `BlockyRateMatrix`'s +Γ fast path does not
 * apply; the cost is the m² blow-up — the price of modelling rate shifts).
 *
 * Reductions (workflow + adversarial-verified): at ν=0 the compound Q is block-diagonal and the
 * model collapses to the standard +Γ across-site rate variation (to machine precision — NOT
 * bit-identically, since the dense compound Q loses the block-diagonal fast path); at m=1 the
 * compound Q IS the base generator.  Between them, finite ν is genuine heterotachy.
 *
 * v1 is the GLOBAL-ν covarion (one switching rate for all sites).  PER-SITE ν (the full RASER
 * per-site rate-shift detection + the shift-branch report, reusing the S0 codon-site-ω per-column
 * latent + reassignment pattern) is a named later increment.
 *
 * The compound-generator construction was adversarial-verified: the leaf must broadcast a residue
 * x to all m compound copies {k·A+x}, which requires a mapping whose MATRIX is m·A (so a
 * `LatentAlphabetMapping`/dummy-A mapping — which `DenseRateMatrix` would size A×A — is WRONG); we
 * use a compound mapping with `observedAlph` of size m·A and `observedSym = sym%A`.
 */
import { TKF92Params } from '../tkf';
import { ChainState, StateSlot, LogTargetTerm, Operator, OperatorAdaptArgs, EffectClass, LikelihoodFactorOverride } from '../priors';
import { type Move } from '../moves/move';
import { paramSlideDescriptor, type MoveDescriptor } from '../moves/move-descriptor';
import { precomputeFelsensteinParams, ColumnLogProb, PrecomputedFelsensteinParams } from '../felsenstein';
import { ColumnResidues } from '../msa';
import { buildClusterContext } from '../cluster/cluster-likelihood';
import { DenseRateMatrix } from '../submat';
import { AlphabetMapping, Alphabet, SymIndex } from '../sequence';
import { yangGammaRates } from './gamma';
import { GammaPrior, logGammaDensity } from './goldman-yang';
import { Real, RandomNumberGenerator , Util } from '../mathutil';

const NU_SLOT = 'raser.nu';           // global switching rate ν (>0)
const GAMMA_ALPHA_SLOT = 'raser.gammaAlpha';   // Γ shape α (>0), only when sampled

/**
 * Build the dense m·A compound generator `Q = Q_switch ⊗ I + I ⊗ diag(r_k·baseQ)` with the
 * leaf-broadcast mapping (`observedSym = sym%A` ⇒ residue x lights {k·A+x}).  Reversible w.r.t.
 * `π(k,x)=w_k·π_base(x)`.
 */
export function buildRaserCompoundQ(baseQ: DenseRateMatrix, gammaRates: Real[], nu: Real, switchWeights: Real[]): DenseRateMatrix {
    const A = baseQ.getSize();
    const m = gammaRates.length;
    const mA = m * A;
    const baseM = baseQ.getMatrix();
    const basePi = baseQ.getEqmProbs();
    const compoundAlph: Alphabet = Array.from({ length: mA }, (_, i) => `c${i}`);
    const mapping: AlphabetMapping = {
        observedAlph: compoundAlph,    // size m·A ⇒ the DenseRateMatrix matrix is m·A × m·A
        augmentedAlph: compoundAlph,
        observedSym: (sym: SymIndex) => sym % A,   // broadcast: augmented (k·A+x) → residue x
    };
    const compoundEqm: Real[] = new Array(mA);
    for (let k = 0; k < m; k++) for (let x = 0; x < A; x++) compoundEqm[k * A + x] = switchWeights[k] * basePi[x];
    const Q = new DenseRateMatrix(mapping, compoundEqm);
    // Substitution part (within a class): (k,x)→(k,y) = r_k · baseQ[x][y].
    for (let k = 0; k < m; k++) {
        const r = gammaRates[k];
        for (let x = 0; x < A; x++) for (let y = 0; y < A; y++) {
            if (x === y) continue;
            const rate = r * (baseM.get([x, y]) as number);
            if (rate !== 0) Q.setRate(k * A + x, k * A + y, rate);
        }
    }
    // Switch part (residue-preserving): (k,x)→(l,x) = ν · w_l, k≠l.
    for (let k = 0; k < m; k++) for (let l = 0; l < m; l++) {
        if (k === l) continue;
        const s = nu * switchWeights[l];
        if (s !== 0) for (let x = 0; x < A; x++) Q.setRate(k * A + x, l * A + x, s);
    }
    Q.setNegativeDiagonal();
    return Q;
}

/** A cheap branch-length fingerprint (the compound prefels rebuild only when it changes). */
function branchLengthSignature(branchLength: Map<number, number>): string {
    return [...branchLength.entries()].sort((a, b) => a[0] - b[0]).map(([k, v]) => `${k}:${v}`).join(',');
}

export interface RaserOpts {
    /** Number of Γ rate classes m (default 4). */
    gammaK?: number;
    /** Γ shape α (default 1). */
    gammaAlpha?: Real;
    /** Sample α (else fixed).  Default false. */
    sampleAlpha?: boolean;
    /** Gamma prior on the switching rate ν (default {shape:1, rate:1}, mean 1). */
    nuPrior?: GammaPrior;
    /** Gamma prior on α when sampled (default {shape:2, rate:1}). */
    alphaPrior?: GammaPrior;
    /** Initial ν (default 1). */
    initialNu?: Real;
    /** Move weights. */
    nuWeight?: Real; alphaWeight?: Real;
    /** Initial RW step σ (default 0.3; adapted in burn-in). */
    initialSigma?: Real;
}

function readScalar(extra: Map<string, StateSlot>, slot: string, fallback: Real): Real {
    return (extra.get(slot)?.value as number[] | undefined)?.[0] ?? fallback;
}
function stdNormal(rng: RandomNumberGenerator): Real {
    const u1 = Math.max(rng(), 1e-300), u2 = rng();
    return Math.sqrt(-2 * Util.log(u1)) * Util.cos(2 * Math.PI * u2);
}

/** Multiplicative log-space RW MH on a positive scalar slot (ν or α). */
class LogSlideOperator implements Move {
    readonly constraints = { preserves: [] };
    readonly effectClass: EffectClass[] = ['param'];
    readonly weight: Real;
    readonly kind = 'mh' as const;
    readonly descriptor: MoveDescriptor;
    private logSigma: Real;
    private readonly targetRate = 0.44;
    constructor(readonly name: string, private readonly slot: string, private readonly fallback: Real, weight: Real, initialSigma: Real) {
        this.weight = weight; this.logSigma = Util.log(initialSigma);
        this.descriptor = paramSlideDescriptor({
            name, cliFlag: `--weight-${name}`, weightKey: `weight_${name}`, label: name,
            summary: `Multiplicative log-space random-walk Metropolis slide on the '${slot}' scalar.`,
            owner: 'sampleRaser', specRef: '\\secref{raser}',
        });
    }
    /** Explicit adaptation state (the `logSigma` step size) — checkpoint-serializable, not buried in a closure. */
    serializeState(): { logSigma: number } { return { logSigma: this.logSigma }; }
    restoreState(state: unknown): void { this.logSigma = (state as { logSigma: number }).logSigma; }
    propose(state: ChainState, rng: RandomNumberGenerator): { proposed: ChainState; logHR: Real } {
        const x = readScalar(state.extra, this.slot, this.fallback);
        const xNew = x * Util.exp(Util.exp(this.logSigma) * stdNormal(rng));
        const patched = new Map(state.extra);
        patched.set(this.slot, { kind: 'RealArray', value: [xNew] });
        return { proposed: { history: state.history, extra: patched }, logHR: Util.log(xNew) - Util.log(x) };
    }
    adapt(args: OperatorAdaptArgs): void {
        if (!args.isBurnIn) return;
        this.logSigma += (1 / Math.sqrt(args.iter + 1)) * (args.acceptanceRate - this.targetRate);
    }
}

/** The covarion / SSRV term (`\secref{raser}`, global-ν v1). */
export function raserPrior(base: TKF92Params, opts: RaserOpts = {}): LogTargetTerm {
    const m = opts.gammaK ?? 4;
    const alpha0 = opts.gammaAlpha ?? 1;
    const sampleAlpha = opts.sampleAlpha ?? false;
    const nuPrior: GammaPrior = opts.nuPrior ?? { shape: 1, rate: 1 };
    const alphaPrior: GammaPrior = opts.alphaPrior ?? { shape: 2, rate: 1 };
    const initialNu = opts.initialNu ?? 1;
    const initialSigma = opts.initialSigma ?? 0.3;
    if (!(m >= 1)) throw new Error(`raserPrior: gammaK must be >= 1, got ${m}`);
    if (!(alpha0 > 0)) throw new Error(`raserPrior: gammaAlpha must be positive, got ${alpha0}`);
    const baseQ = base.sub.getRepresentativeDense();
    const switchWeights = new Array<Real>(m).fill(1 / m);   // the Γ categories are equally weighted

    // Cache the compound prefels by (ν, α, branch lengths) — rebuilt only when one changes.
    let cacheSig: string | null = null;
    let cachePrefels: PrecomputedFelsensteinParams | null = null;
    const prefelsFor = (nu: Real, alpha: Real, history: ChainState['history'], root: number): PrecomputedFelsensteinParams => {
        const sig = `${nu}|${alpha}|${branchLengthSignature(history.branchLength)}`;
        if (sig !== cacheSig || cachePrefels === null) {
            const rates = yangGammaRates(m, alpha);
            const Qc = buildRaserCompoundQ(baseQ, rates, nu, switchWeights);
            cachePrefels = precomputeFelsensteinParams(Qc, history.branchLength, history.tree, root);
            cacheSig = sig;
        }
        return cachePrefels;
    };

    const subOverride: LikelihoodFactorOverride = async (history, _params, extra) => {
        const ctx = buildClusterContext(history);
        const nu = readScalar(extra, NU_SLOT, initialNu);
        const alpha = readScalar(extra, GAMMA_ALPHA_SLOT, alpha0);
        if (!(nu > 0) || !(alpha > 0)) return -Infinity;
        const pf = prefelsFor(nu, alpha, history, ctx.root);
        let sum = 0;
        for (const col of ctx.msa) sum += ColumnLogProb(ColumnResidues(col, history.seqs), col, history.tree, pf, ctx.root);
        return sum;
    };

    const schema: { slotName: string; kind: 'RealArray' }[] = [{ slotName: NU_SLOT, kind: 'RealArray' }];
    if (sampleAlpha) schema.push({ slotName: GAMMA_ALPHA_SLOT, kind: 'RealArray' });
    // Operator names carry NO term-name prefix: the runner displays them as `${termName}.${op.name}`
    // (⇒ `raser.nuSlide`), matching the goldman-yang `omegaSlide` convention.
    const operators: Operator[] = [new LogSlideOperator('nuSlide', NU_SLOT, initialNu, opts.nuWeight ?? 1, initialSigma)];
    if (sampleAlpha) operators.push(new LogSlideOperator('alphaSlide', GAMMA_ALPHA_SLOT, alpha0, opts.alphaWeight ?? 1, initialSigma));

    return {
        name: 'raser',
        stateSchema: schema,
        requiredConstraints: {},
        logProb: (state: ChainState): Real => {
            const nu = readScalar(state.extra, NU_SLOT, initialNu);
            const alpha = readScalar(state.extra, GAMMA_ALPHA_SLOT, alpha0);
            if (!(nu > 0) || !Number.isFinite(nu)) return -Infinity;
            if (!(alpha > 0) || !Number.isFinite(alpha)) return -Infinity;
            return logGammaDensity(nu, nuPrior) + (sampleAlpha ? logGammaDensity(alpha, alphaPrior) : 0);
        },
        operators,
        likelihoodFactorOverrides: new Map([['substitution-felsenstein', subOverride]]),
        sampleInitial: (): Map<string, StateSlot> => {
            const mp = new Map<string, StateSlot>([[NU_SLOT, { kind: 'RealArray', value: [initialNu] }]]);
            if (sampleAlpha) mp.set(GAMMA_ALPHA_SLOT, { kind: 'RealArray', value: [alpha0] });
            return mp;
        },
    };
}
