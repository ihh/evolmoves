
import { Integer, Real, Util, logSumExp, log1mexp, logAddExp, expm1MinusX, RandomNumberGenerator } from "./mathutil";
import { RateMatrix, DenseRateMatrix, BlockyRateMatrix, TabulatedRateMatrix } from "./submat";
import { yangGammaRates } from "./substmodels/gamma";
import { PairHMM, PairHMMStateType, StateIndex, EmissionFunction, StateTypeFunction } from './hmm';
import { SmidePairHMM, SmideStateIndex } from "./smide";
import { Alphabet, SymIndex, SeqPos } from "./sequence";

/**
 * Parameters for the TKF92 indel model.
 * 
 * The TKF92 model describes insertions and deletions as a birth-death process on indivisible multi-residue fragments.
 * It approximates the more complex GGI model while remaining computationally tractable.
 */
export type TKF92IndelParams = {
    lambda: Real; // insertion rate
    mu: Real;     // deletion rate
    r: Real;      // probability of match extension
};

/**
 * Combined parameters for the TKF92 model including both substitution
 * and indel components.
 *
 * **Tempering** (see LaTeX §"Tempered MCMC and replica exchange") is
 * controlled by two optional fields:
 *
 *   - `temperatureIndel` scales every per-step probability on the
 *     **indel side** of the likelihood: joint pair HMM transitions,
 *     triad HMM transitions, and the marginal-length
 *     distribution {@link tkf92RootLengthLogProb}.  At `T_ind > 1`,
 *     transitions toward I, D, and short-fragment states become more
 *     probable, so hot chains propose more-diverse alignments — at
 *     the cost of inflated ancestral-sequence lengths (Pair-HMM DP
 *     cost grows as $O(L^2)$ per branch).
 *
 *   - `temperatureSub` scales every per-step probability on the
 *     **substitution side**: the substitution matrix Q (equivalently
 *     the column profiles in Felsenstein) and the per-match
 *     emissions in the joint pair HMM.  At `T_sub > 1`, match
 *     emissions become less peaked, so hot chains tolerate more
 *     divergent substitutions — without inflating sequence lengths.
 *
 * Both default to 1 (untempered).  The legacy `temperature` field, if
 * set, supplies a fallback for either of the above when they are
 * unset — i.e., `temperature: T` is equivalent to
 * `temperatureSub: T, temperatureIndel: T` (the model-wide form).
 *
 * The replica-tempered kernel in `ts/replica-mcmc.ts` runs N chains at
 * independent ladders of `(T_sub^c, T_ind^c)` and swaps adjacent chains'
 * states with a two-term MC³ acceptance criterion computed on the
 * untempered indel and substitution likelihood factors separately.
 */
/** F5.10 Tabulated likelihood — a `TKF92Params` may carry an optional
 *  tabulation of `ComputeTKFProbs(params, t)` at a fixed branch-length
 *  grid.  When present, `ComputeTKFProbs` short-circuits to a
 *  lookup/interpolation against this table instead of evaluating the
 *  α/β/γ formulae on the raw `t`.  Combined with a `TabulatedRateMatrix`
 *  in `sub` over the SAME grid, both sides of the time-dependent
 *  likelihood (substitution exp(Q·t) and indel α/β/γ(t)) use a
 *  consistent discrete-time approximation — so the cache's
 *  `gridTreeHash` (which quantises branch lengths to grid indices)
 *  produces real cross-iteration hits regardless of which side of the
 *  evaluation chain the call passes through. */
export interface TKFProbsTabulation {
    /** Sorted, strictly-increasing grid of branch-length points at
     *  which the table is populated.  Should match the grid used by
     *  the substitution-side `TabulatedRateMatrix` for consistency. */
    gridPoints: Real[];
    /** Lookup semantics: piecewise-constant uses the nearest grid
     *  point; piecewise-linear interpolates between adjacent points. */
    mode: 'piecewise-constant' | 'piecewise-linear';
    /** Precomputed `ComputeTKFProbs(baseParams, gridPoints[k])` results,
     *  one per grid point.  Built once at term/factory construction
     *  via {@link buildTKFProbsTabulation}. */
    table: TKFProbs[];
}

export type TKF92Params = {
    sub: RateMatrix; // substitution rate matrix
    indel: TKF92IndelParams;
    /** F5.10 — optional tabulation of TKF92 indel-side probabilities
     *  at a fixed branch-length grid.  See {@link TKFProbsTabulation}. */
    tkfProbsTabulation?: TKFProbsTabulation;
    /** Substitution-side temperature; scales Q, column profiles, and
     *  Pair-HMM match emissions.  Default 1.  See type-doc above. */
    temperatureSub?: Real;
    /** Indel-side temperature; scales joint pair HMM transitions, triad
     *  HMM transitions, and marginal-length probability.  Default 1.
     *  See type-doc above. */
    temperatureIndel?: Real;
    /** F2.5b DP-7 — coupling-side temperature; the third replica-exchange axis
     *  (`\secref{tkfdp-tempering}`).  Tempers the cap-2 TKF-DP coupling factor
     *  `f_coup = Σ_pairs Δ_coup`, the data-driven coupling excess ALONE
     *  (Amendment 3: the CRP partition prior is UNTEMPERED, not part of f_coup).
     *  Default 1.  At `T_coup = 1` the tempered target is IDENTICAL to the
     *  untempered TKF-DP target (the cold chain).  Resolved via
     *  {@link getTempAxis}(p, 'coup'); a convenience reader is {@link getTempCoup}.
     *  Has NO effect on a chain without the `columnCRPCap2Prior` term (no
     *  `'coupling-excess'` factor). */
    temperatureCoup?: Real;
    /** Legacy "model-wide" temperature — equivalent to setting both
     *  `temperatureSub` and `temperatureIndel` to this value.  Lower
     *  precedence than the dedicated fields (an explicit
     *  `temperatureSub` overrides this). */
    temperature?: Real;
    /** F5.5 framework extension A (named tempering-axes registry):
     *  per-axis temperature surface keyed by axis name.  Built-in axes
     *  are `'sub'` and `'indel'`; plugins may register additional axes
     *  (e.g. F2.5b's `'coup'`, F3.4's `'clock'`).  When set, entries
     *  in this map TAKE PRECEDENCE over the legacy `temperatureSub` /
     *  `temperatureIndel` / `temperature` fields for the matching axes.
     *  See {@link getTempAxis}. */
    temperatures?: Map<string, Real>;
};

// ============================================================================
// F5.5 Phase 3a (refactored) — canonical sampled-parameter slot registry.
//
// `TKF92_SLOT_SPECS` is the public contract: a `LogTargetTerm` whose
// `stateSchema` declares one of these slot names tells `tkf92ParamsFromState`
// (below) how to fold the slot's value into `TKF92Params` at chain-evaluation
// time.  The registry replaces the `paramsOverlay` term-method (deleted) and
// the `assembleParams` reduce-walk: slot-fold logic lives here, not on terms.
//
// Pros over the deleted paramsOverlay:
//   - Slot ownership detectable at chain start (one term per canonical slot).
//   - Kind validation: registry encodes `kind`; mismatched stateSchema
//     declarations are flagged at chain start.
//   - Discoverable for external plugin authors writing terms.
//   - Self-documenting (the `doc` field).
//
// Cost: TKF92 takes responsibility for hardcoding which slot names it
// consumes.  Other data models (future codon, CAT) bring their own
// registries; the runner is model-agnostic, calls whichever model's
// `*ParamsFromState` matches its `evalLL` builder.
//
// WHICH FOLD PATTERN? (R2 — see doc/archive/extension-surface-tidy.md)
//   (1) Retuning a BUILT-IN TKF92 likelihood parameter (the substitution Q, the
//       indel λ/μ/r, the Γ/I rate structure)?  Declare the slot HERE and let
//       `tkf92ParamsFromState` fold it — the GTR / +Γ / +I / indel-rate terms do.
//       This built-in set is intentionally CLOSED (the folds are hardcoded in
//       `tkf92ParamsFromState`); there is deliberately NO `registerSlotFold` —
//       nothing needs it yet (YAGNI), and a model wanting a different param shape
//       brings its own `*ParamsFromState`.
//   (2) Owning your OWN likelihood FACTOR (a `'substitution-felsenstein'` or
//       `'indel-pairhmm'` override — MixFrag, and the planned C-mixture / TKF-DP
//       samplers)?  Then do NOT fold into `TKF92Params`: own a slot, declare it on
//       your `stateSchema`, and READ it from the bound `extra` inside your override
//       (the MixFrag pattern, `ts/substmodels/mixfrag.ts`), computing your factor
//       from your own parameters.  This is the cleaner, model-agnostic path and
//       needs nothing from this registry.
//
// Structural slot bag — equal to `Map<string, StateSlot>` from priors.ts
// (inlined to break the tkf ⇄ priors import cycle).
type SlotBag = Map<string, { kind: string; value: unknown }>;

/** Spec for a canonical TKF92 parameter slot.  `kind` is the StateSlot kind
 *  the term must declare on its `stateSchema`; `doc` is the human-readable
 *  explanation surfaced in the slot-registry. */
export interface TKF92SlotSpec {
    kind: string;
    doc: string;
}

/** The canonical TKF92 parameter slots a `LogTargetTerm` may own.  When a
 *  term lists one of these slot names in its `stateSchema` and the slot is
 *  present in `state.extra`, {@link tkf92ParamsFromState} folds the slot's
 *  value into the assembled `TKF92Params`.  Plug-in term authors should
 *  reference these slot names verbatim (or import the keys via
 *  `keyof typeof TKF92_SLOT_SPECS` for typo safety). */
export const TKF92_SLOT_SPECS = {
    'indel.multiplier': {
        kind: 'RealArray',
        doc: 'Length-1 scalar multiplier on `indel.lambda` and `indel.mu`.  Value `[1]` is the identity.',
    },
    'indel.rates': {
        kind: 'RealArray',
        doc: 'Full TKF92 indel parameters in NATURAL form: `[λ, μ, r]` (insertion rate, deletion rate, fragment-extension probability), length 3.  When present, REPLACES `params.indel` outright (and supersedes any `indel.multiplier`, which is applied first).  Owned by `indelRatesPrior` (LaTeX \\secref{indelparam}); the ratio / rate / fragment-extension moves resample it.',
    },
    'gtr.exchangeabilities': {
        kind: 'RealArray',
        doc: 'GTR symmetric exchangeability rates, flattened upper-triangular for alphabet size k.  Length k(k-1)/2.  MUST be paired with `gtr.frequencies` — present alone throws.',
    },
    'gtr.frequencies': {
        kind: 'RealArray',
        doc: 'GTR equilibrium base frequencies, length k.  Should sum to 1 (not enforced — caller responsibility).  MUST be paired with `gtr.exchangeabilities`.',
    },
    'gtr.normalize': {
        kind: 'RealArray',
        doc: 'GTR scale convention (config, NOT sampled): length-1 RealArray, value 1 ⇒ rescale the GTR Q to UNIT expected substitution rate (−Σ_i π_i Q_ii = 1) so branch lengths are in expected-substitutions-per-site (MrBayes/BAli-Phy convention); absent or 0 ⇒ Q used as constructed (scale fixed by the exchangeability simplex).  Only meaningful with the `gtr.*` slots present; owned by the GTR term (`gtrBlockGibbsPrior`); normalization is default-on, disable via `--no-gtr-normalize`.  The base Q is normalized, so +Γ preserves the unit mean and +I gives unit-rate variable sites.',
    },
    'rates.gammaAlpha': {
        kind: 'RealArray',
        doc: 'IID discretized-Γ rate mixture (Yang 1994): shape parameter α (length-1 RealArray).  When present, the Q matrix is rebuilt as a BlockyRateMatrix of K rate-scaled copies of the base Q (one per Γ category).  MUST be paired with `rates.gammaK`.',
    },
    'rates.gammaK': {
        kind: 'RealArray',
        doc: 'IID discretized-Γ rate mixture: number of rate categories K (length-1 RealArray, integer-valued).  Fixed for the chain.  MUST be paired with `rates.gammaAlpha`.',
    },
    'rates.invariantFraction': {
        kind: 'RealArray',
        doc: 'Fraction of columns that are invariable (zero-rate class): scalar p_inv ∈ [0, 1) (length-1 RealArray).  When present, the Q matrix is augmented with a zero-rate block at weight p_inv; the remaining (1 - p_inv) is distributed across the Γ rate classes if `rates.gammaAlpha` is also set, or assigned to the single standard-rate block otherwise.  This is the +I (invariable-sites) class of standard phylogenetic Bayesian inference; combines cleanly with +Γ as +Γ+I.',
    },
    'mix.weights': {
        kind: 'RealArray',
        doc: 'Site-class mixture mixing weights w_c (length = number of classes C, simplex).  When present (paired with `mix.frequencies` + `mix.exchangeabilities`), tkf92ParamsFromState rebuilds params.sub as a BlockyRateMatrix of C classes Q_c = ρ·π_c (shared exchangeabilities ρ, per-class equilibria π_c).  Owned by the C-mixture sampler `cMixtureBlockGibbsPrior` (LaTeX \\secref{subparamgibbsmix}); the mixing-weight move resamples it from Dirichlet(α_w + n_c).  Mutually exclusive with the `gtr.*` and `rates.*` slots.',
    },
    'mix.frequencies': {
        kind: 'RealArray',
        doc: 'Site-class mixture per-class equilibria, flattened C·k: class c occupies indices [c·k, c·k+k).  Each per-class block is a length-k simplex.  MUST be paired with `mix.weights` + `mix.exchangeabilities`.  The per-class profile move (uniformization-Dirichlet) resamples one class block per move.',
    },
    'mix.exchangeabilities': {
        kind: 'RealArray',
        doc: 'Site-class mixture SHARED exchangeabilities ρ, flattened upper-triangular for alphabet size k, length k(k-1)/2 — one matrix shared across all classes (the LG+C / CAT profile-mixture structure; \\secref{subparamgibbsmix}).  MUST be paired with `mix.weights` + `mix.frequencies`.  The pooled-Gamma exchangeability move (default weight 0, weakly identified) resamples it.',
    },
    'mix.normalize': {
        kind: 'RealArray',
        doc: 'Site-class mixture scale convention (config, NOT sampled): length-1 RealArray, value 1 ⇒ rescale EACH class Q_c to unit expected rate under its own π_c (so branch lengths are expected-substitutions-per-site and the per-class profile move stays in unit-rate coordinates); absent or 0 ⇒ Q_c used as constructed.  Default-on, mirroring `gtr.normalize`.',
    },
    'time.gridPoints': {
        kind: 'RealArray',
        doc: 'F5.10 Tabulated likelihood — branch-length grid points (sorted, strictly increasing, all > 0) at which both the substitution exp(Q·t) AND the indel α/β/γ(t) are tabulated.  When set, paired with `time.gridMode`, tkf92ParamsFromState wraps params.sub in a TabulatedRateMatrix AND populates params.tkfProbsTabulation on the same grid — both halves of the time-dependent likelihood agree on the discretized t.',
    },
    'time.gridMode': {
        kind: 'RealArray',
        doc: 'F5.10 — interpolation mode for the time tabulation: length-1 RealArray with value 0 (piecewise-constant; gives cross-iteration cache hits whenever bls stay in the same cell) or 1 (piecewise-linear; per-cell variation, no cache benefit but constant-derivative for gradient-aware MCMC).  Paired with `time.gridPoints`.',
    },
} as const satisfies Record<string, TKF92SlotSpec>;

/** Type of a canonical TKF92 slot name; useful for term authors who want
 *  `slotName: TKF92SlotName` typo safety. */
export type TKF92SlotName = keyof typeof TKF92_SLOT_SPECS;

/** Build a GTR Q matrix from exchangeabilities (length k(k-1)/2) and
 *  frequencies (length k), inheriting the alphabet mapping from
 *  `baseSub`.  Symmetric: Q[i][j] = exch[(i,j)] * pi[j] for i != j;
 *  diagonal is set by row-sum.  Returns a fresh DenseRateMatrix.
 *
 *  `normalize` (#158, opt-in): when true, rescale the off-diagonals so the
 *  expected substitution rate at equilibrium is 1 (−Σ_i π_i Q_ii = 1), i.e.
 *  branch lengths become expected-substitutions-per-site (MrBayes/BAli-Phy
 *  convention).  The mean rate is μ̄ = Σ_{i≠j} π_i exch_{ij} π_j =
 *  2 Σ_{i<j} exch_{ij} π_i π_j (exch is symmetric).  Default false ⇒ Q is used
 *  as constructed (the simplex constraint on exch fixes the scale), BIT-IDENTICAL
 *  to the pre-#158 behaviour. */
export function buildGtrRateMatrix(
    exchangeabilities: Real[],
    frequencies: Real[],
    baseSub: RateMatrix,
    normalize = false,
): DenseRateMatrix {
    const mapping = baseSub.getAlphabetMapping();
    const k = mapping.observedAlph.length;
    const expectedLen = (k * (k - 1)) / 2;
    if (exchangeabilities.length !== expectedLen) {
        throw new Error(
            `gtr.exchangeabilities: expected length ${expectedLen} for alphabet size ${k}, got ${exchangeabilities.length}`,
        );
    }
    if (frequencies.length !== k) {
        throw new Error(
            `gtr.frequencies: expected length ${k} for alphabet size ${k}, got ${frequencies.length}`,
        );
    }
    const Q = new DenseRateMatrix(mapping, frequencies);
    let idx = 0;
    let meanRate = 0;
    for (let i = 0; i < k; i++) {
        for (let j = i + 1; j < k; j++) {
            const e = exchangeabilities[idx++];
            Q.setRate(i, j, e * frequencies[j]);
            Q.setRate(j, i, e * frequencies[i]);
            meanRate += e * frequencies[i] * frequencies[j];   // ×2 below (i<j ⇒ both directions)
        }
    }
    meanRate *= 2;
    if (normalize && meanRate > 0) {
        const inv = 1 / meanRate;
        idx = 0;
        for (let i = 0; i < k; i++) {
            for (let j = i + 1; j < k; j++) {
                const e = exchangeabilities[idx++];
                Q.setRate(i, j, e * frequencies[j] * inv);
                Q.setRate(j, i, e * frequencies[i] * inv);
            }
        }
    }
    Q.setNegativeDiagonal();
    return Q;
}

/** Build a site-class mixture `BlockyRateMatrix` from the canonical `mix.*`
 *  slots (LaTeX \secref{subparamgibbsmix}): `C` classes sharing one
 *  exchangeability matrix `ρ` (`exchangeabilities`, length `k(k-1)/2`) and
 *  differing only in their equilibria (`frequenciesFlat`, length `C·k`, class
 *  `c` at `[c·k, c·k+k)`), with mixing weights `weights` (length `C`).  Each
 *  class block is `Q_c = buildGtrRateMatrix(ρ, π_c)` — so per-class unit-rate
 *  `normalize` and the alphabet mapping flow through the GTR builder.  Shared by
 *  the `tkf92ParamsFromState` fold and the C-mixture operators (which need the
 *  same blocky to run the mixture E-step), so both build the model identically. */
export function mixtureRateMatrixFromSlots(
    weights: Real[],
    frequenciesFlat: Real[],
    exchangeabilities: Real[],
    baseSub: RateMatrix,
    normalize = true,
): BlockyRateMatrix {
    // Build each class against the SINGLE-CLASS (A-letter) mapping, not the
    // augmented C·A mapping a BlockyRateMatrix base would expose — getRepresentativeDense()
    // is the A×A dense whose mapping is the per-class one (identity for a dense base).
    const dense = baseSub.getRepresentativeDense();
    const k = dense.getAlphabetMapping().observedAlph.length;
    const C = weights.length;
    if (frequenciesFlat.length !== C * k) {
        throw new Error(`mix.frequencies: expected length C·k = ${C}·${k} = ${C * k}, got ${frequenciesFlat.length}`);
    }
    const blocks: DenseRateMatrix[] = [];
    for (let c = 0; c < C; c++) {
        const piC = frequenciesFlat.slice(c * k, c * k + k);
        blocks.push(buildGtrRateMatrix(exchangeabilities, piC, dense, normalize));
    }
    return new BlockyRateMatrix(blocks, weights);
}

/** Build a fresh `DenseRateMatrix` whose off-diagonal rates are
 *  `scale × baseDense`'s, with the diagonal set so each row sums to
 *  zero.  Equilibrium probs and alphabet mapping are inherited.  Used
 *  by the IID-Γ mixture fold to construct K rate-scaled blocks of a
 *  base Q. */
function scaleDenseRateMatrix(baseDense: DenseRateMatrix, scale: Real): DenseRateMatrix {
    const mapping = baseDense.getAlphabetMapping();
    const eqm = baseDense.getEqmProbs();
    const size = baseDense.getSize();
    const baseMatrix = baseDense.getMatrix();
    const scaled = new DenseRateMatrix(mapping, eqm);
    for (let i = 0; i < size; i++) {
        for (let j = 0; j < size; j++) {
            if (i !== j) scaled.setRate(i, j, (baseMatrix.get([i, j]) as Real) * scale);
        }
    }
    scaled.setNegativeDiagonal();
    return scaled;
}

/** Fold canonical TKF92 slots from `extra` into `baseParams`.  Returns
 *  `baseParams` by identity (zero-cost fast path) when no canonical slot is
 *  present — the legacy chain pays no extra cost.  When a canonical slot is
 *  present its value is woven into the returned struct via a fresh object.
 *
 *  Slot semantics (must agree with `TKF92_SLOT_SPECS`):
 *
 *  - `indel.multiplier` (`[m]`): scale `indel.lambda` and `indel.mu` by `m`.
 *    Skipped when `m == 1` for object-identity preservation.
 *
 *  - `indel.rates` (`[λ, μ, r]`): REPLACE the indel params with the sampled
 *    natural triple (owned by `indelRatesPrior`); applied after the multiplier.
 *
 *  - `gtr.exchangeabilities` + `gtr.frequencies` (both required, paired):
 *    rebuild the substitution rate matrix Q as the GTR form
 *    `Q[i][j] = exch[(i,j)] * pi[j]` for i ≠ j, diagonal by row-sum.
 *
 *  Throws if a canonical slot is present with the wrong shape (e.g.
 *  exchangeabilities and frequencies whose lengths disagree with the
 *  alphabet), or if a paired slot is missing its mate. */
export function tkf92ParamsFromState(
    extra: SlotBag,
    baseParams: TKF92Params,
): TKF92Params {
    let p = baseParams;

    const mSlot = extra.get('indel.multiplier');
    if (mSlot) {
        const m = (mSlot.value as Real[])[0];
        if (m !== 1) {
            p = { ...p, indel: { ...p.indel, lambda: p.indel.lambda * m, mu: p.indel.mu * m } };
        }
    }

    // `indel.rates` REPLACES the indel params outright with the sampled natural
    // `[λ, μ, r]` (owned by `indelRatesPrior`, \secref{indelparam}).  Applied AFTER
    // the multiplier so it wins if both are (unusually) set.
    const iSlot = extra.get('indel.rates');
    if (iSlot) {
        const v = iSlot.value as Real[];
        p = { ...p, indel: { lambda: v[0], mu: v[1], r: v[2] } };
    }

    const xchSlot = extra.get('gtr.exchangeabilities');
    const freqSlot = extra.get('gtr.frequencies');
    if (xchSlot && freqSlot) {
        // #163: unit-expected-rate normalization is the DEFAULT (\secref{paramprior}).
        // The config slot carries an explicit choice (1 = normalize, 0 = not); absent
        // (legacy/direct slot use without the term) defaults to normalize, matching
        // the spec — Q is always interpreted in the unit-rate convention.
        const normSlot = extra.get('gtr.normalize');
        const normalize = normSlot ? (normSlot.value as Real[])[0] === 1 : true;
        const Q = buildGtrRateMatrix(
            xchSlot.value as Real[],
            freqSlot.value as Real[],
            baseParams.sub,
            normalize,
        );
        p = { ...p, sub: Q };
    } else if (xchSlot || freqSlot) {
        throw new Error(
            'GTR canonical slot present without its mate: ' +
            (xchSlot ? '`gtr.exchangeabilities` present without `gtr.frequencies`' :
                       '`gtr.frequencies` present without `gtr.exchangeabilities`'),
        );
    }

    // Site-class mixture fold (\secref{subparamgibbsmix}): rebuild params.sub as a
    // BlockyRateMatrix of C classes Q_c = ρ·π_c (shared exchangeabilities ρ,
    // per-class equilibria π_c, mixing weights w_c).  Like the GTR fold this
    // REPLACES the substitution matrix outright; it is a distinct sub-model from
    // GTR (single dense) and the +Γ/+I rate mixture (rate-scaled copies of one
    // dense), so it is mutually exclusive with both.  Owned by the C-mixture
    // sampler `cMixtureBlockGibbsPrior`.
    const mixWSlot = extra.get('mix.weights');
    const mixFSlot = extra.get('mix.frequencies');
    const mixESlot = extra.get('mix.exchangeabilities');
    if (mixWSlot || mixFSlot || mixESlot) {
        if (!(mixWSlot && mixFSlot && mixESlot)) {
            throw new Error(
                'Site-class mixture canonical slots must all be present together ' +
                '(`mix.weights` + `mix.frequencies` + `mix.exchangeabilities`); got ' +
                [mixWSlot && 'mix.weights', mixFSlot && 'mix.frequencies', mixESlot && 'mix.exchangeabilities']
                    .filter(Boolean).join(', '),
            );
        }
        if (xchSlot || freqSlot) {
            throw new Error('`mix.*` site-class mixture slots are mutually exclusive with the `gtr.*` slots');
        }
        if (extra.get('rates.gammaAlpha') || extra.get('rates.invariantFraction')) {
            throw new Error('`mix.*` site-class mixture slots are mutually exclusive with the `rates.*` (+Γ/+I) slots');
        }
        const mixNormSlot = extra.get('mix.normalize');
        const mixNormalize = mixNormSlot ? (mixNormSlot.value as Real[])[0] === 1 : true;
        p = {
            ...p,
            sub: mixtureRateMatrixFromSlots(
                mixWSlot.value as Real[],
                mixFSlot.value as Real[],
                mixESlot.value as Real[],
                baseParams.sub,
                mixNormalize,
            ),
        };
    }

    // Rate-mixture fold: composes +Γ (Yang 1994 IID discretized-Γ) and
    // +I (invariable-sites class) on the (post-GTR) base Q.  When either
    // slot family is present, the resulting Q is a BlockyRateMatrix with
    // one block per rate class:
    //
    //   • +Γ alone: K Γ-quantile blocks with uniform weights 1/K.
    //   • +I alone: invariant block at weight p_inv, single base-rate
    //     block at weight 1 − p_inv.
    //   • +Γ+I: invariant block at p_inv, K Γ-quantile blocks each at
    //     weight (1 − p_inv)/K.
    //   • Neither slot: no-op (returns the post-GTR p by identity for
    //     legacy/non-mixture chains).
    //
    // Invariant block: a zero-rate DenseRateMatrix (no substitutions over
    // any branch length), inheriting the base alphabet mapping and
    // equilibrium freqs.  The Felsenstein column DP under this block
    // gives π_x at the root for the unique residue x shared by all
    // leaves, or −∞ if any leaf differs (the invariant-class likelihood
    // contribution to the marginal column likelihood).
    const gAlphaSlot = extra.get('rates.gammaAlpha');
    const gKSlot = extra.get('rates.gammaK');
    const pInvSlot = extra.get('rates.invariantFraction');
    if ((gAlphaSlot && !gKSlot) || (!gAlphaSlot && gKSlot)) {
        throw new Error(
            'IID Γ rate mixture canonical slot present without its mate: ' +
            (gAlphaSlot ? '`rates.gammaAlpha` present without `rates.gammaK`' :
                          '`rates.gammaK` present without `rates.gammaAlpha`'),
        );
    }
    if (gAlphaSlot || pInvSlot) {
        // Decode +Γ.
        let gammaRates: Real[] = [1.0];
        let K = 1;
        if (gAlphaSlot && gKSlot) {
            const alpha = (gAlphaSlot.value as Real[])[0];
            const Kfloat = (gKSlot.value as Real[])[0];
            K = Math.round(Kfloat);
            if (!(K >= 1) || Math.abs(K - Kfloat) > 1e-9) {
                throw new Error(
                    `rates.gammaK must be a positive integer-valued RealArray of length 1, got ${Kfloat}`,
                );
            }
            if (!(alpha > 0) || !Number.isFinite(alpha)) {
                throw new Error(`rates.gammaAlpha must be positive finite, got ${alpha}`);
            }
            if (K > 1) {
                gammaRates = yangGammaRates(K, alpha);
            }
        }
        // Decode +I.
        let pInv = 0;
        if (pInvSlot) {
            pInv = (pInvSlot.value as Real[])[0];
            if (!(pInv >= 0 && pInv < 1) || !Number.isFinite(pInv)) {
                throw new Error(
                    `rates.invariantFraction must be in [0, 1), got ${pInv}`,
                );
            }
        }
        // Bail out for the degenerate single-rate no-mixture case.
        const isPureGammaK1 = K === 1 && !pInvSlot;
        if (isPureGammaK1) return p;
        // Base Q must be DenseRateMatrix for rate scaling.
        if (!(p.sub instanceof DenseRateMatrix)) {
            throw new Error(
                'Rate mixture (+Γ / +I) requires baseParams.sub (after GTR overlay) to be a DenseRateMatrix; ' +
                'composition over an existing BlockyRateMatrix is not yet supported.',
            );
        }
        const blocks: DenseRateMatrix[] = [];
        const weights: Real[] = [];
        if (pInvSlot) {
            blocks.push(buildZeroRateMatrix(p.sub));
            weights.push(pInv);
        }
        const perGammaWeight = (1 - pInv) / gammaRates.length;
        // #163: MrBayes +I convention (\secref{subparam}).  The variable classes
        // (collective weight 1−pInv) are rescaled by 1/(1−pInv) so the rate averaged
        // over the invariable/variable mixture is 1 for every pInv — keeping branch
        // lengths in expected-substitutions-per-site and stopping pInv from trading
        // off against overall branch length.  No-op when pInv = 0 (so +Γ-only and
        // +I-absent chains are bit-identical).  A deterministic reparameterization
        // inside the target ⇒ no effect on any move's Hastings ratio.
        const invScale = 1 / (1 - pInv);
        for (const r of gammaRates) {
            blocks.push(scaleDenseRateMatrix(p.sub as DenseRateMatrix, r * invScale));
            weights.push(perGammaWeight);
        }
        p = { ...p, sub: new BlockyRateMatrix(blocks, weights) };
    }

    // F5.10 Tabulated likelihood — wraps the FINAL post-mixture sub Q
    // in a TabulatedRateMatrix AND populates tkfProbsTabulation on the
    // same grid.  Must come AFTER the rate-mixture fold so the
    // tabulation captures the mixture's block-diagonal exp(Q·t) too.
    const tGridSlot = extra.get('time.gridPoints');
    const tModeSlot = extra.get('time.gridMode');
    if ((tGridSlot && !tModeSlot) || (!tGridSlot && tModeSlot)) {
        throw new Error(
            'Tabulated-likelihood canonical slot present without its mate: ' +
            (tGridSlot ? '`time.gridPoints` present without `time.gridMode`' :
                         '`time.gridMode` present without `time.gridPoints`'),
        );
    }
    if (tGridSlot && tModeSlot) {
        const gridPoints = tGridSlot.value as Real[];
        const modeFloat = (tModeSlot.value as Real[])[0];
        if (gridPoints.length < 2) {
            throw new Error(`time.gridPoints must have ≥ 2 entries, got ${gridPoints.length}`);
        }
        let mode: 'piecewise-constant' | 'piecewise-linear';
        if (modeFloat === 0) mode = 'piecewise-constant';
        else if (modeFloat === 1) mode = 'piecewise-linear';
        else throw new Error(
            `time.gridMode must be 0 (piecewise-constant) or 1 (piecewise-linear), got ${modeFloat}`,
        );
        const subTab = new TabulatedRateMatrix(p.sub, { points: gridPoints, mode });
        const tkfProbsTabulation = buildTKFProbsTabulation(p, gridPoints, mode);
        p = { ...p, sub: subTab, tkfProbsTabulation };
    }

    return p;
}

/** Build a zero-rate `DenseRateMatrix` (no substitutions over any
 *  branch length) inheriting `baseDense`'s alphabet mapping and
 *  equilibrium frequencies.  Used by the +I (invariable-sites) class
 *  of the rate-mixture fold. */
function buildZeroRateMatrix(baseDense: DenseRateMatrix): DenseRateMatrix {
    const mapping = baseDense.getAlphabetMapping();
    const eqm = baseDense.getEqmProbs();
    // Off-diagonals default to 0 in the constructor; setNegativeDiagonal
    // then makes the diagonal 0 (row sum is already 0).
    const zero = new DenseRateMatrix(mapping, eqm);
    zero.setNegativeDiagonal();
    return zero;
}

/** F5.5 framework extension A (named tempering-axes registry):
 *  resolver for an arbitrary named axis.  Precedence:
 *    1. `p.temperatures?.get(axisName)` if set,
 *    2. for built-in axes, the legacy field (`temperatureSub` /
 *       `temperatureIndel`),
 *    3. the legacy model-wide `temperature` for built-in axes,
 *    4. `1` (no tempering) for unknown axes.
 *  Plugins that register their own axes (e.g. F2.5b `'coup'`) should
 *  set `p.temperatures.set('coup', T)` and call this resolver. */
export function getTempAxis(
    p: {
        temperatures?: Map<string, Real>;
        temperatureSub?: Real;
        temperatureIndel?: Real;
        temperatureCoup?: Real;
        temperature?: Real;
    },
    axisName: string,
): Real {
    const fromMap = p.temperatures?.get(axisName);
    if (fromMap !== undefined) return fromMap;
    if (axisName === 'sub') return p.temperatureSub ?? p.temperature ?? 1;
    if (axisName === 'indel') return p.temperatureIndel ?? p.temperature ?? 1;
    // F2.5b DP-7: the coupling axis has NO model-wide `temperature` fallback —
    // it is opt-in (TKF-DP-only) and defaults to 1 (untempered) unless set
    // explicitly via `temperatureCoup` or the `temperatures` map.
    if (axisName === 'coup') return p.temperatureCoup ?? 1;
    return 1;
}

/** Apply a substitution-side inverse temperature to a substitution log-likelihood.
 *
 *  ⛔ `invT === 0` (i.e. `T_sub = ∞`, reachable from `betaPower = 0`) must NOT be applied as a
 *  multiply: `0 · (−∞)` is NaN, and `logSub` CAN be −∞ (a column the model gives zero mass).  The
 *  value wanted is `log(p_sub^0) = 0` for EVERY `p_sub`, including 0 — which is also exactly what
 *  the retired `betaPower === 0 ⇒ 0` branch produced for the substitution half.
 *
 *  ⚠ `invT === 1` returns `x` BY IDENTITY, performing no multiply at all, so an untempered chain
 *  (every ordinary run) is byte-identical to the code this replaced.
 *
 *  A plain keyed function rather than a captured lambda: the HARD RULE wants params readable at
 *  the call site, and `invT` is the whole configuration here.
 */
export function temperSubLogL(invT: Real, x: Real): Real {
  return invT === 0 ? 0 : invT === 1 ? x : invT * x;
}

/** Resolves the effective substitution-side temperature from a TKF92Params
 *  object: prefers `temperatures.get('sub')`, then `temperatureSub`, falls
 *  back to `temperature`, else 1. */
export function getTempSub(p: { temperatures?: Map<string, Real>; temperatureSub?: Real; temperature?: Real }): Real {
    return getTempAxis(p, 'sub');
}

/** Resolves the effective indel-side temperature from a TKF92Params
 *  object: prefers `temperatures.get('indel')`, then `temperatureIndel`,
 *  falls back to `temperature`, else 1. */
export function getTempIndel(p: { temperatures?: Map<string, Real>; temperatureIndel?: Real; temperature?: Real }): Real {
    return getTempAxis(p, 'indel');
}

/** F2.5b DP-7 — resolves the effective coupling-side temperature (`\secref{tkfdp-tempering}`)
 *  from a TKF92Params object: prefers `temperatures.get('coup')`, then
 *  `temperatureCoup`, else 1.  Unlike sub/indel there is NO model-wide
 *  `temperature` fallback (the axis is opt-in, TKF-DP-only). */
export function getTempCoup(p: { temperatures?: Map<string, Real>; temperatureCoup?: Real }): Real {
    return getTempAxis(p, 'coup');
}

/** Apply model-tempering `p -> p^(1/T)` to a 2D matrix of probabilities.
 *  At `T = 1` (or undefined) returns the input unchanged (no allocation).
 *  Zero probabilities stay zero. */
export function temperWeights(m: Real[][], temperature?: Real): Real[][] {
    if (temperature === undefined || temperature === 1) return m;
    const inv = 1 / temperature;
    return m.map(row => row.map(p => p === 0 ? 0 : Util.pow(p, inv)));
}

/** 1D version of {@link temperWeights}, for I/D emission vectors. */
export function temperWeights1D(v: Real[], temperature?: Real): Real[] {
    if (temperature === undefined || temperature === 1) return v;
    const inv = 1 / temperature;
    return v.map(p => p === 0 ? 0 : Util.pow(p, inv));
}

/**
 * Derived probabilities for the TKF92 model computed from the basic parameters.
 * 
 * These probabilities are used in the transition matrices of the corresponding HMMs.
 */
export type TKFProbs = {
    alpha: Real;
    beta: Real;
    gamma: Real;
    kappa: Real;
    nu: Real;
    /** Direct log-space values for α, 1−α, β, 1−β, γ, 1−γ.  Computed from
     *  the model formulae rather than via `Util.log(realProb)` so that
     *  underflow at extreme branch lengths (e.g. α rounding to 1.0 in
     *  float when μt < machine ε) doesn't poison downstream log-form
     *  constructions like the TKF92 triad transition matrix. */
    logAlpha: Real;
    log1mAlpha: Real;
    logBeta: Real;
    log1mBeta: Real;
    logGamma: Real;
    log1mGamma: Real;
    alphabet: Alphabet;  // observed alphabet
    pi: Real[]; // Insertion probabilities for each symbol
    // Per-block substitution transition: exp_Qt[c][i][j] = P(desc=(c,j)|anc=(c,i))
    // within class c.  Block-diagonal augmented matrix stored as numClasses
    // blocks of subBlockSize² (O(C·A²), never the dense (C·A)²).
    exp_Qt: Real[][][];
};

/**
 * Computes the derived probabilities for the TKF92 model at a given time.
 * 
 * This function transforms the basic TKF92 parameters into the specific probabilities
 * needed for the HMM transition matrices, incorporating the evolutionary time.
 * The derived probabilities include alpha (survival probability), beta (insertion
 * probability), gamma (orphaned insertion probability), and others used in the
 * TKF92 HMM construction.
 * 
 * @param params - The TKF92 model parameters including substitution matrix and indel parameters
 * @param t - The evolutionary time (branch length)
 * @returns The computed probabilities for use in HMM construction
 * 
 * @example
 * ```typescript
 * const params = { sub: rateMatrix, indel: { lambda: 0.1, mu: 0.2, r: 0.5 } };
 * const probs = ComputeTKFProbs(params, 1.0);
 * console.log('Alpha (survival):', probs.alpha);
 * ```
 */
/**
 * `S = d·φ(λt) + λ·φ(−dt)` — the TKF91 γ numerator's cancellation-free kernel
 * (`d = μ−λ`, `φ(x) = eˣ−1−x`; see the derivation at the γ site below).  A sum of
 * two NON-NEGATIVE terms, so it never cancels — but it contains `e^{λt}`, so it
 * OVERFLOWS to `+Infinity` once `λt > ~709.78`.  Callers must pair it with
 * {@link tkfLogGammaS}, which evaluates `log S` in log space and so is finite
 * across that boundary.
 *
 * Mirrored operation-for-operation by `rust/src/kernels/tkf92.rs tkf_gamma_s`.
 */
function tkfGammaS(lambda: Real, muMinusLam: Real, t: Real): Real {
    return muMinusLam * expm1MinusX(lambda * t)
         + lambda * expm1MinusX(-muMinusLam * t);
}

/**
 * `log φ(x) = log(eˣ − 1 − x)`, evaluated WITHOUT EVER FORMING `eˣ`.
 *
 * Two representations of one analytic function, switched at the SAME `|x| = 1`
 * boundary {@link expm1MinusX} already owns — so no new constant is introduced,
 * and each arm is exact on its own side:
 *   - `x ≥ 1` — `log φ(x) = x + log1p(−(1+x)·e^{−x})`.  `eˣ` never appears;
 *     `e^{−x}` decays, so the `log1p` argument is a small negative number
 *     (exactly 0 once `x > ~745`, where the correction is far below `ulp(x)`
 *     anyway).  This is the arm that makes the function total: it is finite for
 *     EVERY finite `x`, including the `x = λt > 709.78` at which `φ(x)` itself
 *     overflows to `+Infinity`.
 *   - `x < 1` — `φ(x)` is itself representable there (`φ(x) ≤ e−2` for
 *     `0 < x < 1`, and `φ(x) = |x| − (1−eˣ) ≤ |x|` for `x ≤ 0`, so no overflow
 *     is possible), so take its log directly off the cancellation-free
 *     {@link expm1MinusX}.
 *
 * Mirrored operation-for-operation by
 * `rust/src/kernels/tkf92.rs log_exp_m1_minus_x`.
 */
function logExpm1MinusX(x: Real): Real {
    if (x >= 1) return x + Util.log1p(-((1 + x) * Util.exp(-x)));
    return Util.log(expm1MinusX(x));
}

/**
 * `log S` — the LOG of {@link tkfGammaS}, read off the same two-term structure in
 * log space: `log S = logsumexp(log d + log φ(λt), log λ + log φ(−dt))`.
 *
 * This is the arm for `λt > ~709.78`, where `φ(λt)` overflows so `S` is not
 * representable even though `log S` (and `log γ`) are perfectly ordinary numbers.
 * Because {@link logExpm1MinusX} never forms `eˣ`, every intermediate here is
 * finite for every finite `(λ, d, t)`, and the result is exact in the sense that
 * matters: a few ULP of the dominant summand `λt`.
 *
 * ⚠ Deliberately NOT used where `S` is representable: there the separated
 * `log α + log S` form is kept bit-for-bit, so this repair cannot re-baseline the
 * ordinary regime (see the γ block below).
 *
 * Mirrored operation-for-operation by
 * `rust/src/kernels/tkf92.rs tkf_log_gamma_s`.
 */
function tkfLogGammaS(lambda: Real, muMinusLam: Real, t: Real): Real {
    return logAddExp(
        Util.log(muMinusLam) + logExpm1MinusX(lambda * t),
        Util.log(lambda) + logExpm1MinusX(-muMinusLam * t),
    );
}

export function ComputeTKFProbs(params: TKF92Params, t: Real, transitionsOnly = false): TKFProbs {
    // A negative branch length is always invalid — no TKF process runs backwards
    // in time.  Without this guard a negative `t` (e.g. a move that proposes an
    // out-of-support offset l_lm > l_ln, so the derived l_mn = l_ln − l_lm < 0)
    // silently produces NaN in α/β/γ, which propagates into the triad transition
    // matrix and surfaces far away as a confusing
    // `TriadRestoreNullState: logT[ID][ID]=NaN`.  Clamp roundoff-scale negatives
    // (|t| ≲ 1e-9, e.g. l_ln·(1−u) losing a bit to subtraction) to exactly 0,
    // which is well-defined; throw LOUDLY on anything genuinely negative so it can
    // never silently mis-score / reject a move.  t === 0 is a valid (degenerate)
    // branch and is handled by the limits below.
    if (t < 0) {
        if (t < -1e-9) {
            throw new Error(
                `ComputeTKFProbs: negative branch length t=${t} is invalid ` +
                `(an out-of-support length proposal — e.g. an attachment offset ` +
                `exceeding its edge). This must surface loudly, not silently reject.`,
            );
        }
        t = 0;
    }
    // F5.10 — tabulated short-circuit.  When `params.tkfProbsTabulation`
    // is populated, the indel-side α/β/γ + exp_Qt are looked up from a
    // precomputed table at the same grid the substitution-side
    // `TabulatedRateMatrix.exp(t)` uses.  Both halves of the time-
    // dependent likelihood agree on the discretized t at any branch,
    // so the cache's `gridTreeHash` produces cross-iteration hits.
    if (params.tkfProbsTabulation) {
        return lookupTKFProbsTabulation(params.tkfProbsTabulation, t);
    }
    const { lambda, mu, r } = params.indel;
    const exp_neg_mu_t = Util.exp(-mu * t);
    const exp_neg_lambda_t = Util.exp(-lambda * t);

    const alpha = exp_neg_mu_t;
    const numerator = lambda * (exp_neg_lambda_t - exp_neg_mu_t);
    const denominator = mu * exp_neg_lambda_t - lambda * exp_neg_mu_t;
    // Floor μ in the κ=λ/μ division: a hot rung's indelRateScale can drive μ subnormal,
    // and μ=0 gives κ=λ/0=NaN that poisons every transition entry (built per branch per
    // eval).  No-op for any normal μ (≫1e-300); κ≥1/NaN is then handled in the κ-log
    // guards below + the marginal-length term.
    const muSafe = Math.max(mu, 1e-300);
    const kappa = lambda / muSafe;

    // β and γ have removable singularities in the closed-form formula
    // when t is very small or very large.  Float64 hits these because
    // exp(-μt) ≈ 1 at t ≪ 1/μ (rounds to 1.0 exactly) or exp(-μt) ≈ 0
    // at t ≫ 1/μ (underflows to 0).  The continuous-extension limits
    // are:
    //
    //   β:  t → 0:  numerator/denominator → 0 · (μ−λ) → 0/(μ−λ) = 0
    //       t → ∞:  both numerator and denominator → 0; L'Hôpital
    //               on the leading exp(−λt) term gives β → λ/μ = κ.
    //
    //   γ:  t → 0:  1−α → 0 and μβ → μ·λt, so μβ/[λ(1−α)] → 1, γ → 0.
    //       t → ∞:  α → 0 (so 1−α → 1), β → κ, so μβ/[λ·1] → 1, γ → 0.
    //
    // Detect each degenerate case from the same float-precision symptom
    // (denominator or 1−α rounds to exactly 0) and substitute the limit.
    // Clamp to [0, 1]: roundoff in the formula can produce a result
    // off by ~ulp in either direction (e.g. gamma slightly negative
    // for small t).  Mathematically both quantities are probabilities;
    // a one-ulp excursion outside [0, 1] is purely numerical noise.
    const clamp01 = (x: Real): Real => Math.max(0, Math.min(1, x));

    let beta: Real;
    if (denominator === 0) {
        // exp_neg_mu_t === 0 (both underflowed) → large-t limit β = κ;
        // otherwise (degenerate λ = μ or other cancellation) → 0.
        beta = exp_neg_mu_t === 0 ? kappa : 0;
    } else {
        beta = clamp01(numerator / denominator);
    }

    const one_minus_alpha = 1 - alpha;
    // REAL-SPACE γ is assembled in the log block below, where `sGamma`/`denomMix`
    // already exist — the two must agree on which of α·S's two representations is
    // in play, and only one of them (the log one) can express the regime where
    // `S` overflows.  Declared here so the `return` shape is unchanged.
    //
    // NB the Rust twin `compute_tkf_indel_logs` has NO real-space γ at all (its one
    // consumer was `log γ`); this field is TS-only, so there is no mirror to keep.
    let gamma: Real;

    const nu = r + (1 - r) * (lambda / muSafe);

    const alphabet = params.sub.getAlphabetMapping().augmentedAlph;
    const pi = params.sub.getEqmProbs();
    // Block-diagonal exp(Q·t), built from the per-block exponentials — avoids
    // BlockyRateMatrix.exp()'s dense (C·A)×(C·A) math.js assembly (the O((C·A)²)
    // per-HMM-build cost for site-class mixtures).  exp_Qt is kept PER BLOCK
    // (numClasses × subBlockSize²) — O(C·A²) storage, never the augmented matrix.
    // Single class ⇒ one block = the whole matrix.
    //
    // `transitionsOnly` callers (the indel-likelihood gap-prob path) need only
    // the α/β/γ transition probabilities; exp_Qt feeds ONLY the substitution
    // emission (logMatch).  Skip the C eigendecomps / matrix exponentials
    // entirely and return an empty exp_Qt — the dominant per-HMM-build cost for
    // site-class mixtures (C60: ~15 ms/branch, super-linear in C).
    const exp_Qt: Real[][][] = transitionsOnly
        ? []
        : params.sub.expBlocks(t).map(b => b.toArray() as Real[][]);

    // Log-space values, computed from the model parameters directly so they
    // remain finite at branch lengths where the real-space probability
    // rounds to 0 or 1.  Critical for the TKF92 triad construction —
    // see doc/tex/main.tex §"Calculations in log space".
    //
    //   logα      = -μt                                  (always exact)
    //   log(1-α)  = log1mexp(μt)                         (uses expm1 for small μt)
    //   β         = λ·E1 / ((μ-λ) + λ·E1)  where E1 = -expm1(-(μ-λ)t)
    //   logβ      = log(λ) + log(E1) - log((μ-λ) + λ·E1)
    //   log(1-β)  = log(μ-λ) - log((μ-λ) + λ·E1)
    //   γ = 1 - μβ/(λ(1-α)); the closed form suffers catastrophic
    //   cancellation when (μ-λ)·t is small.  The relative error of the
    //   subtraction is ~u / ((μ-λ)·t); it rounds to 0 when (μ-λ)·t ≲ 1e-9.
    //   It is therefore NOT evaluated in that form at all: the γ block
    //   below uses the cancellation-free α·S/(denomMix·(1−α)) identity,
    //   with NO threshold and NO Taylor series (the (μ-λ)t < 1e-6 switch
    //   this comment used to describe was removed — it changed the ANSWER
    //   discontinuously across the threshold).
    //   See doc/tex/main.tex §"Calculations in log space" for the
    //   derivation.
    const logAlpha    = -mu * t;
    const log1mAlpha  = mu * t === 0 ? -Infinity : log1mexp(mu * t);
    const muMinusLam  = mu - lambda;
    let logBeta: Real, log1mBeta: Real, logGamma: Real, log1mGamma: Real;
    if (muMinusLam <= 0) {
        // λ ≥ μ (κ ≥ 1): degenerate — the equilibrium length distribution diverges and
        // the κ≥1 prior makes this a zero-density state.  A transient boundary proposal
        // (or λ=μ exactly) would make log(μ−λ) / log(E1<0) / log(denomMix<0) = NaN and
        // poison the per-eval likelihood BEFORE the −∞ prior can reject it.  Use the
        // κ→1 limits (β→1, γ→0) so the matrix stays finite and the move scores → the
        // −∞ prior then rejects cleanly.  The λ<μ branch below is byte-identical to
        // before, so no golden shifts.
        logBeta = 0; log1mBeta = -Infinity;
        logGamma = -Infinity; log1mGamma = 0;
        gamma = 0;
    } else {
        const E1          = -Util.expm1(-muMinusLam * t);
        const denomMix    = muMinusLam + lambda * E1;
        const logE1       = E1 === 0 ? -Infinity : Util.log(E1);
        const logDenomMix = Util.log(denomMix);
        logBeta     = Util.log(lambda) + logE1 - logDenomMix;
        log1mBeta   = Util.log(muMinusLam) - logDenomMix;
        // γ, CANCELLATION-FREE — no branch on (μ−λ)t, no Taylor constant.
        //
        //   γ = 1 − μβ/(λ(1−α)),  β = λ·E1/denomMix,  so
        //   1−γ = μ·E1/(denomMix·(1−α))
        //
        // Writing γ = [denomMix·(1−α) − μ·E1] / [denomMix·(1−α)] over the
        // exponentials and using d + λ = μ (d = μ−λ) collapses it to
        //
        //   γ = α·S/(denomMix·(1−α)),  S = d·φ(λt) + λ·φ(−dt),  φ(x) = eˣ−1−x
        //
        // (verified against 80-digit mpmath over 175 (λ, μ/λ, t) cells to
        // 9.8e-92, i.e. EXACT; see
        // doc/findings/tkf91-gamma-reformulation-2026-11-20.md).  The point of
        // the φ form is that the two O(t) terms d·λt and −λ·dt cancel
        // SYMBOLICALLY, so nothing cancels in floating point: φ ≥ 0 for every
        // real argument and d, λ > 0 in this branch, making S a sum of two
        // NON-NEGATIVE terms.  The old form evaluated 1 − μβ/(λ(1−α)) — a
        // difference of two nearly-equal numbers — and papered over it with a
        // (μ−λ)t < 1e-6 switch to a two-term Taylor series accurate only to
        // O(t²), which moved the ANSWER discontinuously across the threshold.
        //
        // log(1−γ) needs no φ at all: every factor is well-conditioned, so it
        // is four exact logs instead of log1p(−γ) inheriting γ's cancellation.
        //
        // The `=== 0` tests are EXACT-zero tests on computed quantities
        // (the house `E1 === 0 ? -Infinity` idiom), not epsilon guards:
        //   - S === 0 ⟺ γ underflows to 0 ⟺ log γ = −∞.  It subsumes the old
        //     explicit t === 0 case and keeps (−μt)+(−∞)−…−(−∞) from being NaN:
        //     S > 0 implies μt > 0 (S ≈ λdμt²/2 underflows well before μt does),
        //     so log1mAlpha is finite whenever this branch is taken.
        //   - E1 === 0 ⟺ 1−γ rounds to exactly 1 ⟺ log(1−γ) = 0.
        //
        // ★ `S` OVERFLOWS for λt > ~709.78 (it contains e^{λt}), and
        // `log(+∞) = +∞` made this `logGamma = +∞` — a log-probability above
        // zero, with the true limit's sign (log γ → −∞) INVERTED, flowing
        // straight into the triad `drow` entries.  Silent, and invisible to a
        // DIFFERENTIAL gate because both tiers shared the expression.
        //
        // ⛔ The REAL-SPACE repair that first replaced it (`α·S = d·(e^{−dt} −
        // α(1+λt)) + λ·α·φ(−dt)`, an exact but BOUNDED rearrangement of the
        // overflowing product) traded the `+∞` for a `−∞`: it forms the PRODUCT
        // `α·S`, which UNDERFLOWS once `e^{−dt}` does, so past `dt > ~745` it fell
        // through to `−∞` for a `log γ` that log space represents perfectly well
        // (measured: λ=0.01, μ/λ=1.1, t=1e6 gave `α·S = 0` ⇒ `−∞` against a true
        // `log γ = −1002.397895`).  The lesson is the general one: do not form a
        // product in real space in order to take its log.  So the
        // non-representable arm now evaluates `log S` DIRECTLY in log space via
        // `tkfLogGammaS`, and `logα = −μt` is exact at every `t`, making `logγ`
        // finite wherever it is representable at all.
        //
        // The SEPARATED `logα + log S` form is kept BIT-FOR-BIT where `S` is
        // representable (it also avoids underflowing the product when α is tiny
        // and S modest), so this is a repair of the unrepresentable corner and
        // never a re-baseline.  Representability is the predicate; both arms are
        // exact; no fitted constant appears.
        //
        // `sGamma === 0` keeps its own arm BEFORE the representability test: it is
        // the `t → 0` degeneracy, where `log S = −∞` AND `log1mAlpha = −∞`, so
        // routing it through the subtraction would give `(−∞) − (−∞) = NaN`.
        const sGamma = tkfGammaS(lambda, muMinusLam, t);
        if (sGamma === 0) {
            logGamma = -Infinity;
        } else if (Number.isFinite(sGamma)) {
            logGamma = logAlpha + Util.log(sGamma) - logDenomMix - log1mAlpha;
        } else {
            logGamma = logAlpha + tkfLogGammaS(lambda, muMinusLam, t) - logDenomMix - log1mAlpha;
        }
        // REAL-SPACE γ (a TS-only field; the Rust twin exposes logs only).  Where
        // `S` is representable this is the pre-existing quotient, operation for
        // operation — `α·S / (denomMix·(1−α))` with `denomMix = d + λ·E1` — so the
        // ordinary regime is BIT-UNCHANGED.  Where it is not, the only route to the
        // value is through the log, and `exp(logγ)` delivers it to ~|logγ|·eps
        // relative (e.g. 9.652274402494816e-4 at λ=0.01, μ=0.01001, t=7.1e4, where
        // the overflowing product gave `+∞` ⇒ clamp01 ⇒ a silent γ = 1).
        gamma = one_minus_alpha === 0
            ? 0
            : Number.isFinite(sGamma)
                ? clamp01(alpha * sGamma / (denomMix * one_minus_alpha))
                : clamp01(Util.exp(logGamma));
        // log(1−γ) = log μ + log E1 − log denomMix − log(1−α) needs no φ and
        // contains no e^{λt}: every factor is bounded and well-conditioned, so
        // it is unaffected by the overflow above (verified, not assumed — all
        // four terms are finite for every t at which this branch is taken).
        log1mGamma = logE1 === -Infinity
            ? 0
            : Util.log(mu) + logE1 - logDenomMix - log1mAlpha;
    }

    return {
        alpha, beta, gamma, kappa, nu,
        logAlpha, log1mAlpha, logBeta, log1mBeta, logGamma, log1mGamma,
        alphabet, pi, exp_Qt,
    };
}

// ============================================================================
// F5.10 — TKFProbs tabulation lookup + factory
// ============================================================================

/** Precompute a `TKFProbsTabulation` over `gridPoints` by evaluating
 *  the exact `ComputeTKFProbs` at each grid point.  The resulting
 *  `TKF92Params` (= baseParams + populated tabulation) makes future
 *  `ComputeTKFProbs(params, t)` calls short-circuit to a table lookup.
 *
 *  Pair with `new TabulatedRateMatrix(baseParams.sub, gridSpec)` to
 *  tabulate the substitution side on the same grid; both halves of
 *  the time-dependent likelihood then agree on the quantised t. */
export function buildTKFProbsTabulation(
    baseParams: TKF92Params,
    gridPoints: Real[],
    mode: 'piecewise-constant' | 'piecewise-linear',
): TKFProbsTabulation {
    if (gridPoints.length < 2) {
        throw new Error(`buildTKFProbsTabulation: grid must have ≥ 2 points`);
    }
    for (let k = 1; k < gridPoints.length; k++) {
        if (!(gridPoints[k] > gridPoints[k - 1])) {
            throw new Error(`buildTKFProbsTabulation: grid must be strictly increasing`);
        }
    }
    if (!(gridPoints[0] > 0)) {
        throw new Error(`buildTKFProbsTabulation: grid points must be > 0`);
    }
    // Defensive: strip any tabulation from baseParams so the precompute
    // routes through the exact formulae, not a (potentially different)
    // tabulation already in scope.
    const exactParams: TKF92Params = { ...baseParams, tkfProbsTabulation: undefined };
    const table = gridPoints.map(t => ComputeTKFProbs(exactParams, t));
    return { gridPoints: [...gridPoints], mode, table };
}

/** Binary-search index `i` such that `gridPoints[i] ≤ t < gridPoints[i+1]`
 *  (or `-1` if `t < gridPoints[0]`, `gridPoints.length - 1` if at/above top). */
function tkfTabLowerBound(tab: TKFProbsTabulation, t: Real): Integer {
    const pts = tab.gridPoints;
    if (t < pts[0]) return -1;
    if (t >= pts[pts.length - 1]) return pts.length - 1;
    let lo = 0;
    let hi = pts.length - 1;
    while (hi - lo > 1) {
        const mid = (lo + hi) >> 1;
        if (pts[mid] <= t) lo = mid;
        else hi = mid;
    }
    return lo;
}

/** Round to the nearer of `gridPoints[lo]` and `gridPoints[lo+1]`. */
function tkfTabNearest(tab: TKFProbsTabulation, t: Real, lo: Integer): Integer {
    const pts = tab.gridPoints;
    if (lo < 0) return 0;
    if (lo >= pts.length - 1) return pts.length - 1;
    const dLo = t - pts[lo];
    const dHi = pts[lo + 1] - t;
    return dLo <= dHi ? lo : lo + 1;
}

/** Look up `TKFProbs` at continuous time `t` from a tabulation.  Returns
 *  the exact table entry (PC mode = nearest neighbour) or a per-field
 *  linear interpolation (PL mode) between adjacent grid points.
 *
 *  Logs are interpolated in log-space; `exp_Qt[i][j]` is interpolated
 *  per-element (the interpolant is NOT exactly `exp(Q · t)` mid-cell
 *  but is the same approximation order as the rest of the lookup). */
function lookupTKFProbsTabulation(tab: TKFProbsTabulation, t: Real): TKFProbs {
    const lo = tkfTabLowerBound(tab, t);
    if (tab.mode === 'piecewise-constant') {
        return tab.table[tkfTabNearest(tab, t, lo)];
    }
    // Piecewise-linear.  Clamp at the boundaries.
    if (lo < 0) return tab.table[0];
    if (lo >= tab.gridPoints.length - 1) return tab.table[tab.gridPoints.length - 1];
    const t0 = tab.gridPoints[lo];
    const t1 = tab.gridPoints[lo + 1];
    const w = (t - t0) / (t1 - t0);
    const a = tab.table[lo];
    const b = tab.table[lo + 1];
    const lerp = (x: Real, y: Real) => (1 - w) * x + w * y;
    const lerpLog = (lx: Real, ly: Real) => {
        // Linear interpolation in log-space.  -Infinity sentinels are
        // propagated (interpolation with -Infinity ⇒ -Infinity) which
        // is the right behaviour: log α = -∞ at one endpoint means
        // α=0 there, and a finite-fraction linear interpolation
        // produces α=0 (i.e. log α=-∞) on that side of the cell.
        if (!Number.isFinite(lx) || !Number.isFinite(ly)) {
            return w < 0.5 ? lx : ly;
        }
        return (1 - w) * lx + w * ly;
    };
    // exp_Qt is per-block (numClasses × subBlockSize²); interpolate block-wise.
    const aQt = a.exp_Qt;
    const bQt = b.exp_Qt;
    const exp_Qt: Real[][][] = aQt.map((blk, c) =>
        blk.map((row, i) => row.map((v, j) => lerp(v, bQt[c][i][j]))));
    return {
        alpha: lerp(a.alpha, b.alpha),
        beta:  lerp(a.beta,  b.beta),
        gamma: lerp(a.gamma, b.gamma),
        kappa: a.kappa,  // λ/μ — constant in t.
        nu:    a.nu,
        logAlpha:    lerpLog(a.logAlpha,    b.logAlpha),
        log1mAlpha:  lerpLog(a.log1mAlpha,  b.log1mAlpha),
        logBeta:     lerpLog(a.logBeta,     b.logBeta),
        log1mBeta:   lerpLog(a.log1mBeta,   b.log1mBeta),
        logGamma:    lerpLog(a.logGamma,    b.logGamma),
        log1mGamma:  lerpLog(a.log1mGamma,  b.log1mGamma),
        alphabet: a.alphabet,
        pi: a.pi,
        exp_Qt,
    };
}

/** Quantise a continuous branch length to the nearest grid point of
 *  `tab`.  Exposed for `gridTreeHash` / cache-key construction — two
 *  branch lengths that map to the same grid point produce identical
 *  hashes, hence cache hits across iterations within the same cell. */
export function quantizeToTKFGrid(tab: TKFProbsTabulation, t: Real): Real {
    if (tab.mode !== 'piecewise-constant') {
        // Piecewise-linear has per-cell variation; the cache must use
        // the cell index, not a single quantised value.  Caller's
        // responsibility — we return the nearest grid point as a best
        // effort.
    }
    const lo = tkfTabLowerBound(tab, t);
    const idx = tkfTabNearest(tab, t, lo);
    return tab.gridPoints[idx];
}

/**
 * Joint pairwise HMM for the TKF92 model.
 * 
 * This HMM computes the joint probability P(X,Y) for two sequences X and Y
 * evolved from a common ancestor under the TKF92 model. It's used for
 * computing the likelihood of observing both sequences.
 * 
 * The HMM has states S (start), M (match), I (insert), D (delete), and E (end).
 * Transition probabilities are derived from the TKF92 parameters and evolutionary time.
 */
export class TKF92JointPairHMM extends SmidePairHMM {
    /**
     * Constructs a TKF92 joint pairwise HMM.
     * 
     * This constructor creates a joint pairwise HMM for the TKF92 model, which computes
     * the joint probability P(X,Y) for two sequences evolved from a common ancestor.
     * It derives the appropriate transition probabilities from the TKF92 parameters
     * and sets up emission probabilities based on the substitution matrix and
     * equilibrium frequencies.
     * 
     * @param params - The complete TKF92 model parameters including substitution matrix and indel parameters
     * @param t - The evolutionary time (branch length) for probability computation
     * 
     * @example
     * ```typescript
     * const params = { sub: rateMatrix, indel: { lambda: 0.1, mu: 0.2, r: 0.5 } };
     * const jointHMM = new TKF92JointPairHMM(params, 1.0);
     * ```
     */
    /** When true, only the transition matrix (α/β/γ gap probabilities) is
     *  built; the substitution emission (exp_Qt → logMatch) is skipped.  Use
     *  for the indel-likelihood gap-prob path (`logPairAlignGapProb`), which
     *  never reads emissions.  Any emission accessor throws on such an HMM. */
    private readonly transitionsOnly: boolean;

    constructor(params: TKF92Params, t: Real, transitionsOnly = false) {
        const probs = ComputeTKFProbs(params, t, transitionsOnly);
        super(probs.alphabet);
        this.transitionsOnly = transitionsOnly;
        // Site-class mixtures: the substitution emission is block-diagonal over
        // `numClasses` blocks.  Tell the Forward variants the block size so their
        // emission premultiply stays O(C·A²) (cross-block emissions are −∞).
        this.setSubBlockSize(params.sub.getSize() / params.sub.getConnectedComponents().length);
        // Build the TKF92 joint pair HMM transition matrix in log space
        // directly.  At extreme branch lengths some entries (e.g. the M→D
        // entry, which has factor (1-α) ≈ μt at small t) are subnormal in
        // real space but representable in log; building in log avoids the
        // precision loss that `Util.log(realEntry)` would introduce when
        // downstream code (logPathTransProb / SmideForwardMatrix) takes
        // sums of logs along a path.
        //
        // States: S, M, I, D, E (indices 0,1,2,3,4).  The TKF92 entries are
        // the TKF91 joint entries with a boundary-preserving r-correction:
        //   self-loop on non-terminal state i:
        //     logT[i][i] = logsumexp(log r, log(1-r) + logTKF91[i][i])
        //   off-diagonal or terminal (S, E):
        //     logT[i][j] = log(1-r) + logTKF91[i][j]
        const r = params.indel.r;
        const NINF = -Infinity;
        const log_r   = r === 0 ? NINF : Util.log(r);
        const log_1mr = Util.log1p(-r);
        const logTKF91 = buildTKF91JointMatrixLog(probs);

        const logT: Real[][] = Array.from({ length: 5 }, () => new Array<Real>(5).fill(NINF));
        for (let i = 0; i < 5; i++) {
            const isTerminal = i === SmideStateIndex.SmideStateS || i === SmideStateIndex.SmideStateE;
            for (let j = 0; j < 5; j++) {
                const offDiag = logTKF91[i][j] === NINF ? NINF : log_1mr + logTKF91[i][j];
                if (i === j && !isTerminal) {
                    logT[i][j] = logAddExp(log_r, offDiag);
                } else {
                    logT[i][j] = offDiag;
                }
            }
        }
        // S-row in TKF92 is identical to TKF91 (no r-correction).  Override
        // the above (which would have applied log(1-r) to the S row) using
        // the raw TKF91 log values.
        for (let j = 0; j < 5; j++) logT[SmideStateIndex.SmideStateS][j] = logTKF91[SmideStateIndex.SmideStateS][j];

        // Indel-side tempering on transitions: logT → logT / T_indel.
        const T_ind = getTempIndel(params);
        if (T_ind !== 1) {
            const invT = 1 / T_ind;
            for (let i = 0; i < 5; i++) for (let j = 0; j < 5; j++) {
                logT[i][j] = logT[i][j] === NINF ? NINF : logT[i][j] * invT;
            }
        }
        this.setLogTransitionMatrix(logT);

        // Transitions-only HMMs (the indel-likelihood gap-prob path) stop here:
        // logGapProb / logPairAlignGapProb read only the transition matrix, and
        // ComputeTKFProbs returned an empty exp_Qt, so there is nothing to build.
        // The emission accessors throw if this HMM is ever fed to a Forward.
        if (this.transitionsOnly) return;

        // Emission log-weights are pi * exp_Qt (kept in log space).
        // Log of zero handled by treating as -Infinity (matches the
        // structural-zero convention everywhere else).
        const bs = this.getSubBlockSize(); // substitution block (= A for single class)
        const logPi = probs.pi.map(p => p > 0 ? Util.log(p) : NINF);
        // Substitution-side tempering on emissions: log p / T_sub.
        const T_sub = getTempSub(params);
        const temper = (x: Real): Real => (T_sub === 1 || x === NINF) ? x : x / T_sub;
        // Per-block M-emission: logMatch_c[i][j] = (logπ[c·bs+i] + log exp_Qt[c][i][j])
        // / T_sub.  O(C·A²) storage; single class = one block = the full matrix.
        const logMatchBlocks: Real[][][] = probs.exp_Qt.map((blk, c) => {
            const off = c * bs;
            return blk.map((row, i) => row.map((x) => {
                const le = x > 0 ? Util.log(x) : NINF;
                return temper((logPi[off + i] === NINF || le === NINF) ? NINF : logPi[off + i] + le);
            }));
        });
        const logPiTemp = logPi.map(temper);
        this.setLogEmissionBlocks(logMatchBlocks, logPiTemp, logPiTemp);
    }

    // Footgun guard: a transitions-only HMM has no substitution emission (built
    // without exp_Qt to save the C eigendecomps).  Reading emissions — i.e.
    // running a Forward / traceback on it — would silently use the default −∞
    // tables and produce an all-zero-probability DP.  Throw loudly instead.
    private assertHasEmissions(): void {
        if (this.transitionsOnly) {
            throw new Error(
                'TKF92JointPairHMM: emission requested on a transitions-only HMM '
                + '(constructed with transitionsOnly=true for the indel-likelihood '
                + 'gap-prob path, which needs only the transition matrix). Build with '
                + 'transitionsOnly=false (the default) for substitution / Forward use.');
        }
    }

    getLogEmissionFunction(): (state: StateIndex, ancestorSymbol: SeqPos | null, descendantSymbol: SeqPos | null) => Real {
        this.assertHasEmissions();
        return super.getLogEmissionFunction();
    }

    getSubLogBlocks(): Real[][][] {
        this.assertHasEmissions();
        return super.getSubLogBlocks();
    }

    getLogSubstitutionMatrix(): Real[][] {
        this.assertHasEmissions();
        return super.getLogSubstitutionMatrix();
    }
}

// The 6-state TKF92 conditional pair HMM (with J = pre-immortal-link
// insert distinct from I) was removed in the strip-J refactor (June
// 2026).  Its role is now filled by the TKF91 conditional WFST
// (`buildTKF91CondMatrix` below) plus the boundary-preserving
// fragment-extension r-correction applied at the triad level.  See
// `doc/archive/proposals/triad-strip-J.md` and LaTeX §"TKF92 triad HMM" for
// the design.

/** TKF91 joint pair HMM transition matrix (5×5, rows/cols = SMIDE).
 *  At r=0 the TKF92 joint pair HMM matrix reduces to this; we build
 *  it directly from the (α, β, γ, κ) probabilities so the strip-J
 *  TriadHMM constructor does not depend on the TKF92 joint pair HMM
 *  class (which always applies its own r-correction).  See LaTeX
 *  §"TKF91 joint pair HMM transition matrix". */
export function buildTKF91JointMatrix(probs: TKFProbs): Real[][] {
    const { alpha, beta, gamma, kappa } = probs;
    const oneMinusBeta = 1 - beta;
    const oneMinusGamma = 1 - gamma;
    const oneMinusAlpha = 1 - alpha;
    const oneMinusKappa = 1 - kappa;
    // Rows: S, M, I, D, E (matching SmideStateIndex).
    return [
        // S row
        [0, oneMinusBeta * kappa * alpha, beta, oneMinusBeta * kappa * oneMinusAlpha, oneMinusBeta * oneMinusKappa],
        // M row
        [0, oneMinusBeta * kappa * alpha, beta, oneMinusBeta * kappa * oneMinusAlpha, oneMinusBeta * oneMinusKappa],
        // I row (identical to M in TKF91 — no fragment-extension factor)
        [0, oneMinusBeta * kappa * alpha, beta, oneMinusBeta * kappa * oneMinusAlpha, oneMinusBeta * oneMinusKappa],
        // D row
        [0, oneMinusGamma * kappa * alpha, gamma, oneMinusGamma * kappa * oneMinusAlpha, oneMinusGamma * oneMinusKappa],
        // E row (absorbing)
        [0, 0, 0, 0, 0],
    ];
}

/**
 * Log-space version of `buildTKF91JointMatrix`.  Returns a 5×5 matrix of
 * log-probabilities (entries are `Util.log(realEntry)` where `realEntry > 0`,
 * and `-Infinity` for the structurally zero entries — the first column and
 * the absorbing E row).
 *
 * The matrix entries themselves don't underflow at the branch lengths
 * encountered by the chain (individual factors are ≥ ~μt at t ≈ 1e-13, well
 * above `Number.MIN_VALUE`), so log(realEntry) is safe.  The two-branch
 * product underflow that the new log-form construction is designed to avoid
 * happens one level up in the triad construction (Rule 3), not here.
 *
 * Uses `log1p` for `log(1-β), log(1-γ), log(1-κ)` to retain precision when
 * the subtraction would lose digits, and `log1mexp(μt)` for `log(1-α)`.
 */
export function buildTKF91JointMatrixLog(probs: TKFProbs): Real[][] {
    const { kappa,
            logAlpha, log1mAlpha, logBeta, log1mBeta, logGamma, log1mGamma } = probs;
    // Read log-space TKF probabilities directly from `probs` (computed
    // from the model formulae) — using `Util.log(real)` here would
    // underflow at extreme branch lengths where α rounds to 1.0 or β
    // rounds to 0 in IEEE double.
    const NINF = -Infinity;
    // κ ∈ (0,1) for a valid model.  κ≥1 (λ≥μ) or κ≤0 (transient boundary proposal) is a
    // zero-density state: log1p(−κ) / log(κ) would be NaN and poison every transition
    // entry; substitute −∞ (clean reject).  Valid κ is byte-identical to before.
    const logKappa    = kappa > 0 ? Util.log(kappa) : NINF;
    const log1mKappa  = kappa < 1 ? Util.log1p(-kappa) : NINF;
    // Repeated combinations.
    const mrowM = log1mBeta + logKappa + logAlpha;
    const mrowI = logBeta;
    const mrowD = log1mBeta + logKappa + log1mAlpha;
    const mrowE = log1mBeta + log1mKappa;
    const drowM = log1mGamma + logKappa + logAlpha;
    const drowI = logGamma;
    const drowD = log1mGamma + logKappa + log1mAlpha;
    const drowE = log1mGamma + log1mKappa;
    return [
        [NINF, mrowM, mrowI, mrowD, mrowE],  // S
        [NINF, mrowM, mrowI, mrowD, mrowE],  // M
        [NINF, mrowM, mrowI, mrowD, mrowE],  // I (= M in TKF91)
        [NINF, drowM, drowI, drowD, drowE],  // D
        [NINF, NINF,  NINF,  NINF,  NINF],   // E (absorbing)
    ];
}

/** TKF91 conditional WFST transition matrix (5×5, rows/cols = SMIDE).
 *  Derived from the joint by removing the κ factor on ancestor-consuming
 *  transitions and removing the (1-κ) factor on the → E transition (the
 *  singlet's stopping probability).  See LaTeX §"The TKF91 conditional
 *  WFST transition matrix". */
export function buildTKF91CondMatrix(probs: TKFProbs): Real[][] {
    const { alpha, beta, gamma } = probs;
    const oneMinusBeta = 1 - beta;
    const oneMinusGamma = 1 - gamma;
    const oneMinusAlpha = 1 - alpha;
    return [
        // S row
        [0, oneMinusBeta * alpha, beta, oneMinusBeta * oneMinusAlpha, oneMinusBeta],
        // M row
        [0, oneMinusBeta * alpha, beta, oneMinusBeta * oneMinusAlpha, oneMinusBeta],
        // I row (identical to M in TKF91)
        [0, oneMinusBeta * alpha, beta, oneMinusBeta * oneMinusAlpha, oneMinusBeta],
        // D row
        [0, oneMinusGamma * alpha, gamma, oneMinusGamma * oneMinusAlpha, oneMinusGamma],
        // E row (absorbing)
        [0, 0, 0, 0, 0],
    ];
}

/** Log-space version of `buildTKF91CondMatrix`.  See `buildTKF91JointMatrixLog`
 *  for the design rationale. */
export function buildTKF91CondMatrixLog(probs: TKFProbs): Real[][] {
    const { logAlpha, log1mAlpha, logBeta, log1mBeta, logGamma, log1mGamma } = probs;
    const NINF = -Infinity;
    const mrowM = log1mBeta + logAlpha;
    const mrowI = logBeta;
    const mrowD = log1mBeta + log1mAlpha;
    const mrowE = log1mBeta;
    const drowM = log1mGamma + logAlpha;
    const drowI = logGamma;
    const drowD = log1mGamma + log1mAlpha;
    const drowE = log1mGamma;
    return [
        [NINF, mrowM, mrowI, mrowD, mrowE],  // S
        [NINF, mrowM, mrowI, mrowD, mrowE],  // M
        [NINF, mrowM, mrowI, mrowD, mrowE],  // I (= M in TKF91)
        [NINF, drowM, drowI, drowD, drowE],  // D
        [NINF, NINF,  NINF,  NINF,  NINF],   // E (absorbing)
    ];
}

/**
 * Log-probability of the TKF92 equilibrium length distribution
 * `\rootlengthprob` evaluated at `L`:
 *   - `P(L = 0) = 1 - κ`
 *   - `P(L = k) = κ · ν^{k-1} · (1-ν)`     for `k > 0`
 * where `κ = λ/μ` and `ν = r + (1-r)κ`.
 *
 * The same distribution is also the equilibrium length distribution of the
 * TKF92 process; in the joint likelihood it appears as
 * `\marginallengthprob` (the per-node correction term).
 */
export function tkf92RootLengthLogProb(
    L: Integer,
    indel: TKF92IndelParams,
    temperature?: Real,
): Real {
    const { lambda, mu, r } = indel;
    const kappa = mu > 0 ? lambda / mu : 2;   // μ=0 ⇒ degenerate; sentinel κ≥1 ⇒ guarded below
    const nu = r + (1 - r) * kappa;
    // κ,ν ∈ (0,1) for a proper geometric length distribution.  This term is on the
    // per-eval likelihood path; a hot rung / boundary indel-param proposal can drive
    // κ→1 (λ→μ) or μ→0 where log(1−κ)/log(1−ν) underflows or, if κ rounds just above 1,
    // goes NaN — poisoning the total before the κ≥1 prior can reject it.  Return −∞ (a
    // clean zero-density M-H reject) for any degenerate (κ,ν); the valid branch is
    // byte-identical to before, so no golden shifts.
    if (!(kappa > 0 && kappa < 1 && nu > 0 && nu < 1)) return -Infinity;
    const logP = L === 0
        ? Util.log(1 - kappa)
        : Util.log(kappa) + (L - 1) * Util.log(nu) + Util.log(1 - nu);
    return (temperature === undefined || temperature === 1) ? logP : logP / temperature;
}

/** Alias: `\marginallengthprob` coincides with `\rootlengthprob`. */
export function tkf92MarginalLengthLogProb(
    L: Integer,
    indel: TKF92IndelParams,
    temperature?: Real,
): Real {
    return tkf92RootLengthLogProb(L, indel, temperature);
}

/**
 * Log-probability of the (non-zero-inflated) regularized singlet length
 * distribution: `P(L = k) = ν^k (1-ν)` for `k ≥ 0`.
 * This is the divisor singlet used in the regularized conditional pair HMM
 * (LaTeX `\regularizedsinglet`).  Provided for completeness; not used by
 * the MCMC kernel directly.
 */
export function tkf92RegularizedSingletLogProb(
    L: Integer,
    indel: TKF92IndelParams,
    temperature?: Real,
): Real {
    const { lambda, mu, r } = indel;
    const kappa = lambda / mu;
    const nu = r + (1 - r) * kappa;
    const logP = L * Util.log(nu) + Util.log(1 - nu);
    return (temperature === undefined || temperature === 1) ? logP : logP / temperature;
}

/**
 * Enumeration of states in the Triad HMM.
 * 
 * The Triad HMM models the evolution along two consecutive branches (grandparent->parent->child).
 * It has 14 states representing different combinations of matches, insertions, and deletions
 * on the two branches.
 */
export enum TriadStateIndex {
    SS = 0,
    sI = 1,   // (Y=Sta, Z=I) -- second-branch insert before any ancestor residue
    MM = 2,
    mI = 3,
    MD = 4,
    IM = 5,
    iI = 6,
    ID = 7,
    Ds = 8,
    Dm = 9,
    Di = 10,
    Dd = 11,
    EE = 12,
}

/**
 * Maps a Triad state to its corresponding PairHMM state type.
 * 
 * The Triad HMM states are mapped to their semantic meaning in terms of
 * standard PairHMM state types (Start, Match, Insert, Delete, End, or Null).
 * This mapping is essential for determining the emission behavior and
 * structural properties of each Triad state.
 * 
 * @param state - The Triad state to classify
 * @returns The corresponding PairHMM state type
 * @throws Error if the state is unknown or invalid
 * 
 * @example
 * ```typescript
 * const type = TriadStateType(TriadStateIndex.MM);
 * console.log(type); // PairHMMStateType.StateTypeM
 * ```
 */
export function TriadStateType(state: TriadStateIndex): PairHMMStateType {
    switch (state) {
        case TriadStateIndex.SS:
            return PairHMMStateType.StateTypeS;
        case TriadStateIndex.EE:
            return PairHMMStateType.StateTypeE;
        case TriadStateIndex.ID:
            return PairHMMStateType.StateTypeN;
        case TriadStateIndex.MM:
            return PairHMMStateType.StateTypeM;
        case TriadStateIndex.sI:
        case TriadStateIndex.mI:
        case TriadStateIndex.IM:
        case TriadStateIndex.iI:
            return PairHMMStateType.StateTypeI;
        case TriadStateIndex.MD:
        case TriadStateIndex.Ds:
        case TriadStateIndex.Dm:
        case TriadStateIndex.Di:
        case TriadStateIndex.Dd:
            return PairHMMStateType.StateTypeD;
        default:
            throw new Error(`Unknown TriadStateIndex: ${state}`);
    }
}

/**
 * Maps a Triad state to a pair of corresponding SMIDE states.
 * 
 * The Triad HMM can be decomposed into two separate pairwise HMMs,
 * each following the SMIDE (Start-Match-Insert-Delete-End) structure.
 * This function provides the decomposition by mapping each Triad state
 * to its constituent SMIDE states for the two lineages (first and second).
 * 
 * @param state - The Triad state to decompose
 * @returns A pair of SMIDE states [first_lineage, second_lineage]
 * @throws Error if the state is unknown or invalid
 * 
 * @example
 * ```typescript
 * const [state1, state2] = TriadStateToSmideStates(TriadStateIndex.MM);
 * console.log(state1, state2); // SmideStateIndex.SmideStateM, SmideStateIndex.SmideStateM
 * ```
 */
/**
 * Maps a Triad state to its (Y, Z) components.
 *
 * Both Y and Z live in the 5-state SMIDE alphabet now (post strip-J
 * refactor).  Y is the first-branch (X→Y) joint pair HMM component;
 * Z is the second-branch (Y→Z) conditional WFST component.
 */
export function TriadStateToYZ(state: TriadStateIndex): [SmideStateIndex, SmideStateIndex] {
    switch (state) {
        case TriadStateIndex.SS:
            return [SmideStateIndex.SmideStateS, SmideStateIndex.SmideStateS];
        case TriadStateIndex.MM:
            return [SmideStateIndex.SmideStateM, SmideStateIndex.SmideStateM];
        case TriadStateIndex.sI:
            return [SmideStateIndex.SmideStateS, SmideStateIndex.SmideStateI];
        case TriadStateIndex.mI:
            return [SmideStateIndex.SmideStateM, SmideStateIndex.SmideStateI];
        case TriadStateIndex.IM:
            return [SmideStateIndex.SmideStateI, SmideStateIndex.SmideStateM];
        case TriadStateIndex.iI:
            return [SmideStateIndex.SmideStateI, SmideStateIndex.SmideStateI];
        case TriadStateIndex.MD:
            return [SmideStateIndex.SmideStateM, SmideStateIndex.SmideStateD];
        case TriadStateIndex.ID:
            return [SmideStateIndex.SmideStateI, SmideStateIndex.SmideStateD];
        case TriadStateIndex.Ds:
            return [SmideStateIndex.SmideStateD, SmideStateIndex.SmideStateS];
        case TriadStateIndex.Dm:
            return [SmideStateIndex.SmideStateD, SmideStateIndex.SmideStateM];
        case TriadStateIndex.Di:
            return [SmideStateIndex.SmideStateD, SmideStateIndex.SmideStateI];
        case TriadStateIndex.Dd:
            return [SmideStateIndex.SmideStateD, SmideStateIndex.SmideStateD];
        case TriadStateIndex.EE:
            return [SmideStateIndex.SmideStateE, SmideStateIndex.SmideStateE];
        default:
            throw new Error(`Unknown TriadStateIndex: ${state}`);
    }
}

/** Alias of {@link TriadStateToYZ}.  Kept for backwards compatibility
 *  during the strip-J refactor transition; new callers should use the
 *  shorter name.  */
export function TriadStateToSmideStates(state: TriadStateIndex): [SmideStateIndex, SmideStateIndex] {
    return TriadStateToYZ(state);
}

/**
 * Alphabet for representing middle sequences in the Triad HMM.
 * 
 * The middle sequence encodes the evolutionary history at internal nodes,
 * with symbols representing different evolutionary events.
 */
export const MidAlphabet: Alphabet = ['N', 'M', 'I', 'D'];

/**
 * Enumeration of symbol indices in the middle alphabet.
 * 
 * These indices correspond to the different types of evolutionary events
 * that can occur at internal nodes in a phylogenetic tree when modeling
 * sequence evolution through the Triad HMM.
 */
export enum MidAlphabetSymIndex {
    M = 1,  // Match: aligned position between ancestor and descendant
    I = 2,  // Insert: insertion in the descendant sequence
    D = 3   // Delete: deletion from the ancestor sequence
}

/**
 * Triad HMM implementation.
 * 
 * The Triad HMM models the joint evolution of three sequences: an ancestor
 * and two descendants. It implements the PairHMM interface where the input
 * is empty and the output is a MidAlphabet sequence representing the
 * evolutionary history.
 */
// Exposes direct write methods on the underlying transition matrix, to allow TriadElim to modify it

export class TriadHMM implements PairHMM {
    // Number of states in TriadHMM (13 in the strip-J refactored form;
    // see LaTeX §"The TKF91 triad HMM" / §"The TKF92 triad HMM" for the
    // state list).
    static readonly NUM_STATES = 13;

    // Log-space transition matrix: tLog[from][to] = log(t[from][to]).
    // The matrix is constructed directly in log-space so that Rule 3
    // (combined Y+Z update) entries — which are products of TKF91 joint
    // and conditional WFST transitions — don't underflow to zero at
    // extreme branch lengths.  See doc/tex/main.tex §"Calculations in
    // log space".
    public tLog: Real[][];

    /**
     * Constructs a TKF92 Triad HMM at branch lengths `ellY` (X→Y) and
     * `ellZ` (Y→Z).
     *
     * The 13-state TKF92 triad is built in two steps (LaTeX §3.6.8/9):
     *
     *   1. **TKF91 triad** = TKF91 joint pair HMM (5-state, branch ellY)
     *      × TKF91 conditional WFST (5-state, branch ellZ).
     *      Product gives a 13-state transition matrix indexed by
     *      {@link TriadStateIndex}.
     *
     *   2. **Boundary-preserving r-correction**: every non-zero TKF91
     *      self-loop is replaced by `r + (1-r) · t_TKF91`; every non-self-
     *      loop transition is scaled by `(1-r)`.  At `r = 0` this reduces
     *      to the TKF91 triad exactly; at `r > 0` the chain has a
     *      geometric fragment-extension probability per triad state.
     *
     * Compared to the previous 14-state form (constructed as the
     * TKF92JointPairHMM × TKF92CondPairHMM(6-state) product), the new
     * form is boundary-preserving (fragment boundaries on the first
     * branch are propagated into the second branch unchanged) and
     * therefore a slightly less faithful proposal density relative to
     * the GGI-like target distribution `makeTKFLogLikelihood`.  The
     * trade-off is justified by the much simpler code (no sJ/Dj states,
     * no J/I bookkeeping in SplitTriadPath/ComposeTriadPath, no
     * separate 6-state conditional pair HMM class) and faster DP.
     */
    constructor(params: TKF92Params, ellY: Real, ellZ: Real) {
        const probsY = ComputeTKFProbs(params, ellY);
        const probsZ = ComputeTKFProbs(params, ellZ);
        const r = params.indel.r;
        const N = TriadHMM.NUM_STATES;

        // Build TKF91 joint pair HMM transition matrix at ellY and
        // conditional WFST at ellZ, both in log space.  The triad's
        // Rule 3 entries are products of joint × cond entries, so in
        // log space they are sums — avoiding the floating-point
        // underflow that real-space products suffered at extreme
        // branch lengths.
        const logJointTKF91 = buildTKF91JointMatrixLog(probsY);
        const logCondTKF91  = buildTKF91CondMatrixLog(probsZ);

        // Build the 13-state TKF91 triad transition matrix in log space.
        const NINF = -Infinity;
        const logTKF91Triad: Real[][] = Array.from(
            { length: N }, () => new Array<Real>(N).fill(NINF),
        );
        for (let i = 0; i < N; i++) {
            for (let j = 0; j < N; j++) {
                const [i1, i2] = TriadStateToYZ(i as TriadStateIndex);
                const [j1, j2] = TriadStateToYZ(j as TriadStateIndex);

                if (j === TriadStateIndex.SS || i === TriadStateIndex.EE) {
                    logTKF91Triad[i][j] = NINF;
                } else if (
                    i1 !== SmideStateIndex.SmideStateD
                    && j1 === i1
                    && j2 === SmideStateIndex.SmideStateI
                ) {
                    // Rule 2 (Z-only insert): log weight = logTz[i2][j2].
                    logTKF91Triad[i][j] = logCondTKF91[i2][j2];
                } else if (
                    j === TriadStateIndex.EE
                    || (
                        (j1 === SmideStateIndex.SmideStateM
                          || j1 === SmideStateIndex.SmideStateI)
                        && (j2 === SmideStateIndex.SmideStateM
                          || j2 === SmideStateIndex.SmideStateD)
                    )
                ) {
                    // Rule 3 (combined Y+Z update): log weight =
                    // logTy[i1][j1] + logTz[i2][j2].  This is the
                    // critical sum that real-space construction lost to
                    // underflow.
                    const a = logJointTKF91[i1][j1], b = logCondTKF91[i2][j2];
                    logTKF91Triad[i][j] = (a === NINF || b === NINF) ? NINF : a + b;
                } else if (j1 === SmideStateIndex.SmideStateD && j2 === i2) {
                    // Rule 4 (Y-only D): log weight = logTy[i1][j1].
                    logTKF91Triad[i][j] = logJointTKF91[i1][j1];
                }
            }
        }

        // Boundary-preserving r-correction at the triad transition level,
        // in log space.  Non-terminal self-loop: logT = logsumexp(log r,
        // log(1-r) + logTKF91); off-diag and terminal: logT = log(1-r) +
        // logTKF91.  SS (start) and EE (end) get no self-loop r-correction
        // — they're structural endpoints.
        const log_r    = r === 0 ? NINF : Util.log(r);
        const log_1mr  = Util.log1p(-r);
        this.tLog = Array.from({ length: N }, () => new Array<Real>(N).fill(NINF));
        for (let i = 0; i < N; i++) {
            const isTerminal = i === TriadStateIndex.SS || i === TriadStateIndex.EE;
            for (let j = 0; j < N; j++) {
                if (i === j && !isTerminal) {
                    // logT = log(r + (1-r) · exp(logTKF91)).
                    const offDiag = log_1mr + logTKF91Triad[i][j];
                    this.tLog[i][j] = logAddExp(log_r, offDiag);
                } else {
                    this.tLog[i][j] = log_1mr + logTKF91Triad[i][j];
                }
            }
        }

        // Model-wide temperature (legacy hook; default T=1 leaves the
        // matrix unchanged).  Tempering acts as `p → p^(1/T)`, i.e.
        // Indel-side tempering at the triad transition level: logp → logp / T_indel.
        // Triad transitions live entirely on the indel side of the likelihood —
        // emissions are deterministic mid-alphabet symbols, not residue
        // emissions — so no T_sub scaling enters here.
        const T_ind_triad = getTempIndel(params);
        if (T_ind_triad !== 1) {
            const invT = 1 / T_ind_triad;
            for (let i = 0; i < N; i++) {
                for (let j = 0; j < N; j++) {
                    this.tLog[i][j] = this.tLog[i][j] === NINF ? NINF : this.tLog[i][j] * invT;
                }
            }
        }
    }

    // PairHMM interface implementation

    /**
     * Returns the number of states in the Triad HMM.
     * 
     * @returns The number of states (always 14 for Triad HMM)
     */
    getNumStates(): Integer {
        return TriadHMM.NUM_STATES;
    }

    /**
     * Returns the alphabet used by the Triad HMM.
     * 
     * @returns The middle alphabet containing evolutionary event symbols
     */
    getAlphabet(): Alphabet {
        return MidAlphabet;
    }

    /** Log-space transition matrix, the canonical storage.  Entries are
     *  log-probabilities; `-Infinity` for unreachable transitions. */
    getLogTransitionMatrix(): Real[][] {
        return this.tLog.map(row => [...row]);
    }

    /**
     * Returns the log-form emission function for the Triad HMM.
     *
     * Emission is deterministic: a state either does or doesn't emit a given
     * symbol.  Log values are 0 for emit, -Infinity for not emit.
     *
     * @returns Function returning log emission probability for state/symbol combinations
     */
    getLogEmissionFunction(): EmissionFunction {
        return (state: StateIndex,
                ancestorSymbol: SymIndex | null,
                descendantSymbol: SymIndex | null): Real => {
            if (ancestorSymbol !== null)
                return -Infinity;
            if (state === TriadStateIndex.SS || state === TriadStateIndex.EE)
                return descendantSymbol === null ? 0 : -Infinity;
            const sym = descendantSymbol as MidAlphabetSymIndex;
            return (((sym === MidAlphabetSymIndex.M && state === TriadStateIndex.MM)
                 || (sym === MidAlphabetSymIndex.I && TriadStateType(state) === PairHMMStateType.StateTypeI)
                 || (sym === MidAlphabetSymIndex.D && TriadStateType(state) === PairHMMStateType.StateTypeD))
                   ? 0 : -Infinity);
        };
    }

    /**
     * Returns the state type function for classifying Triad states.
     * 
     * @returns Function that maps Triad state indices to their corresponding PairHMM types
     */
    getStateTypeFunction(): StateTypeFunction {
        return TriadStateType;
    }

    /**
     * Returns the transition probability from one state to another.
     * 
     * @param i - Source state index
     * @param j - Target state index
     * @returns Transition probability from state i to state j
     */
    getTransition(i: TriadStateIndex, j: TriadStateIndex): Real {
        return Util.exp(this.tLog[i][j]);
    }

    /** Log-space transition; -Infinity for unreachable transitions. */
    getLogTransition(i: TriadStateIndex, j: TriadStateIndex): Real {
        return this.tLog[i][j];
    }

    /**
     * Sets the transition probability from one state to another.
     *
     * This method allows direct modification of the transition matrix,
     * which is useful for algorithms like null state elimination.
     *
     * @param i - Source state index
     * @param j - Target state index
     * @param value - New transition probability value (real-space).
     */
    setTransition(i: TriadStateIndex, j: TriadStateIndex, value: Real): void {
        this.tLog[i][j] = value > 0 ? Util.log(value) : -Infinity;
    }

}

/**
 * Eliminates the null state (insdel) from a TriadHMM transition matrix.
 * 
 * This function performs null state elimination by summing over all paths that pass
 * through the insdel state, following standard null-state elimination algorithms.
 * The geometric series for self-loops at the null state is computed and used to
 * redistribute transition probabilities to create an equivalent HMM without the null state.
 * 
 * @param m - The original TriadHMM with null state
 * @returns A new TriadHMM with the null state eliminated (insdel state remains but has no transitions)
 * 
 * @example
 * ```typescript
 * const originalHMM = new TriadHMM(jointHMM, conditionalHMM);
 * const eliminatedHMM = TriadElim(originalHMM);
 * // eliminatedHMM has equivalent behavior but no transitions through the null state
 * ```
 */
export function TriadElim(m: TriadHMM): TriadHMM {
    const N = TriadHMM.NUM_STATES;
    const INSDEL = TriadStateIndex.ID;  // null state
    const NINF = -Infinity;

    // Deep copy in log-space.  Operating in log throughout avoids the
    // underflow of `t[i][INSDEL] * qsum * t[INSDEL][j]` when the
    // individual real-space transitions are subnormal but the product is
    // still meaningful.
    const logT = m.tLog.map(row => [...row]);
    const logQ = logT[INSDEL][INSDEL];

    // log(qsum) where qsum = 1/(1-q):
    //   q = 0  (logQ = -∞) → qsum = 1   → log = 0
    //   0 < q < 1 (logQ < 0) → log(qsum) = -log(1-q) = -log1mexp(-logQ)
    //   q ≥ 1  (logQ ≥ 0) → qsum = 0   → log = -∞
    let logQSum: Real;
    if (logQ === NINF) {
        logQSum = 0;
    } else if (logQ >= 0) {
        logQSum = NINF;
    } else {
        logQSum = -log1mexp(-logQ);
    }

    for (let i = 0; i < N; i++) {
        if (i === INSDEL) continue;
        for (let j = 0; j < N; j++) {
            if (j === INSDEL) continue;
            const a = logT[i][INSDEL], b = logT[INSDEL][j];
            if (a === NINF || b === NINF || logQSum === NINF) continue;
            const logVia = a + logQSum + b;
            logT[i][j] = logAddExp(logT[i][j], logVia);
        }
    }
    // Remove all transitions into and out of insdel (log → -∞).
    for (let i = 0; i < N; i++) {
        logT[i][INSDEL] = NINF;
        logT[INSDEL][i] = NINF;
    }

    // Construct the eliminated HMM without re-running the TKF92 constructor.
    // The shared `t` getter on TriadHMM lazily derives the real-space matrix
    // from `tLog`, so we only need to set `tLog`.
    const elim = Object.create(Object.getPrototypeOf(m)) as TriadHMM;
    elim.tLog = logT;
    return elim;
}

/**
 * Forward dynamic programming matrix for the Triad HMM.
 * 
 * This class implements the forward algorithm for computing forward probabilities
 * in the Triad HMM. It processes a sequence of middle alphabet symbols and
 * computes the log forward probabilities for all states at each position.
 * The class also supports stochastic traceback for sampling state paths
 * from the posterior distribution.
 */
export class TriadForwardMatrix {
    /** Forward probability matrix: logF[position][state] */
    public logF: Real[][];
    /** The Triad HMM model being used */
    public model: TriadHMM;
    /** Length of the path (output sequence length + 2 for start/end) */
    public pathLength: Integer;
    /** Number of states in the HMM */
    public nStates: Integer;
    /** Output sequence of middle alphabet symbols */
    public output: MidAlphabetSymIndex[];

    /**
     * Constructs a forward matrix and computes forward probabilities.
     * 
     * This constructor initializes the forward dynamic programming matrix
     * and fills it using the standard forward algorithm. The algorithm
     * computes log forward probabilities to avoid numerical underflow.
     * 
     * @param model - The Triad HMM model (should have null state eliminated)
     * @param output - Sequence of middle alphabet symbols to process
     * 
     * @example
     * ```typescript
     * const triadHMM = new TriadHMM(jointHMM, conditionalHMM);
     * const eliminatedHMM = TriadElim(triadHMM);
     * const output = [MidAlphabetSymIndex.M, MidAlphabetSymIndex.M];
     * const matrix = new TriadForwardMatrix(eliminatedHMM, output);
     * ```
     */

    constructor(model: TriadHMM, output: MidAlphabetSymIndex[]) {
        this.model = model;
        this.output = output;
        this.nStates = model.getNumStates();
        this.pathLength = output.length;
        // f[pos][state]: forward probability at position pos, state
        this.logF = Array.from({ length: this.pathLength + 1 }, () =>
            Array(this.nStates).fill(-Infinity)
        );

        // Initialization: only start state at position 0
        this.logF[0][TriadStateIndex.SS] = 0; 

        // DP — read the HMM's log-form transition matrix directly so that
        // Rule 3 (combined Y+Z) entries don't lose precision in the
        // real → log round trip at extreme branch lengths.
        const logEmitFunc = model.getLogEmissionFunction();
        const logTrans = model.getLogTransitionMatrix();
        const n = this.nStates;
        const allEmitStates : TriadStateIndex[] = [];
        for (let s = 0; s < n; s++) if (s !== TriadStateIndex.SS && s !== TriadStateIndex.EE && s !== TriadStateIndex.ID) allEmitStates.push(s as TriadStateIndex);
        // Hoist the per-cell work OUT of the inner loop (bit-identical — the `logSumExp` still sees the
        // SAME values in the SAME order, so every result matches to the last bit; this is a pure
        // strength-reduction, NOT the probspace change):
        //  - the emission test was a per-cell CLOSURE call `logEmitFunc(j,null,sym)`; precompute an
        //    emit MASK over the (few) distinct mid-alphabet symbols instead;
        //  - the incoming column was a fresh `allStates.map(...)` ALLOCATION per cell; fill a reused
        //    scratch array of identical contents/order.
        const maxSym = this.pathLength > 0 ? Math.max(...this.output) : 0;
        const emitMask : boolean[][] = Array.from({ length: maxSym + 1 }, (_, sym) =>
            allEmitStates.map(j => logEmitFunc(j, null, sym as MidAlphabetSymIndex) === 0));
        const incoming = new Array<Real>(n);
        for (let pos = 1; pos <= this.pathLength; pos++) {
            const mask = emitMask[this.output[pos - 1]];
            const prevRow = this.logF[pos - 1];
            const curRow = this.logF[pos];
            for (let e = 0; e < allEmitStates.length; e++) {
                if (!mask[e]) continue;
                const j = allEmitStates[e];
                for (let i = 0; i < n; i++) incoming[i] = logTrans[i][j] + prevRow[i];
                curRow[j] = logSumExp(incoming);
            }
        }
        const lastRow = this.logF[this.pathLength];
        const incomingEE : Real[] = [];
        for (let i = 0; i < n; i++) if (i !== TriadStateIndex.EE) incomingEE.push(lastRow[i] + logTrans[i][TriadStateIndex.EE]);
        this.logF[this.pathLength][TriadStateIndex.EE] = logSumExp(incomingEE);
    }

    /**
     * Performs stochastic traceback to sample a state path from the forward matrix.
     * 
     * This method implements stochastic traceback by working backwards through
     * the forward matrix, probabilistically choosing previous states based on
     * their forward probabilities and transition probabilities. The sampling
     * uses numerical stabilization techniques to avoid overflow/underflow.
     * 
     * @param rng - Random number generator function returning uniform random values in [0,1)
     * @returns Object containing the sampled state path and its log probability
     * 
     * @example
     * ```typescript
     * const matrix = new TriadForwardMatrix(model, output);
     * const rng = () => Math.random();
     * const result = matrix.traceback(rng);
     * console.log('Sampled path:', result.path);
     * console.log('Log probability:', result.logProb);
     * ```
     */
    traceback(rng: RandomNumberGenerator): { path: TriadStateIndex[], logProb: Real} {
        const path: TriadStateIndex[] = [];
        let pos = this.pathLength;
        let state: TriadStateIndex = TriadStateIndex.EE;
        path.unshift(state);

        const logTrans = this.model.getLogTransitionMatrix();
        const allStates : TriadStateIndex[] = Array.from({ length: this.nStates }, (_, i) => i as TriadStateIndex);

        let logProb = 0;
        // Loop until we both reach pos = 0 AND have transitioned back to SS.
        // The earlier `while (pos > 0)` condition was buggy for empty inputs
        // (pathLength = 0): the loop never executed and the returned path was
        // just [EE] of length 1, which is structurally invalid (every valid
        // path must start at SS).  The fix handles empty inputs correctly by
        // still sampling the SS → EE transition.
        while (pos > 0 || state !== TriadStateIndex.SS) {
            // At position pos, state, find possible previous states
            const prevPos = state === TriadStateIndex.EE ? pos : (pos - 1);
            const logIncoming = allStates.map((i: Integer) => this.logF[prevPos][i] + logTrans[i][state]);
            const maxLogIncoming = Math.max(...logIncoming);
            const shiftedLogIncoming = logIncoming.map((l:Real) => l - maxLogIncoming); // Normalize for numerical stability
            const norm = logSumExp(shiftedLogIncoming);
            const pIncoming = shiftedLogIncoming.map((l: Real) => Util.exp(l - norm)); // Convert to probabilities
            let r: Real = rng();
            let prev: TriadStateIndex = 0;
            while (pIncoming[prev] < r && prev < this.nStates) {
                r -= pIncoming[prev];
                prev++;
            }
            logProb += Util.log(pIncoming[prev]);
            path.unshift(prev);
            state = prev;
            pos = prevPos;
        }
        return { path, logProb };
    }
}


// Null state restoration for triad

/**
 * Restores the null state (insdel, index 7) in a TriadHMM state path that was eliminated.
 * 
 * Given a TriadHMM model (with null state eliminated) and a path through the reduced state space,
 * this function samples a full path through the original state space (with null state) according 
 * to the correct probability distribution. The restoration process uses the original transition
 * probabilities to stochastically insert null states between consecutive states in the path.
 * 
 * The algorithm works backwards through the reduced path, and for each transition i→k,
 * it probabilistically decides whether to go directly (i→k) or via the null state (i→insdel→k),
 * accounting for possible self-loops at the null state.
 *
 * @param model - TriadHMM with null state eliminated
 * @param path - Path through reduced state space (no insdel states except possibly at start/end)
 * @param rng - Random number generator function returning uniform random values in [0,1)
 * @returns Object containing the restored path with possible insdel states and its log probability
 * @throws Error if the path has fewer than two states
 * 
 * @example
 * ```typescript
 * const eliminatedHMM = TriadElim(originalHMM);
 * const reducedPath = [TriadStateIndex.SS, TriadStateIndex.MM, TriadStateIndex.EE];
 * const rng = () => Math.random();
 * const restored = TriadRestoreNullState(eliminatedHMM, reducedPath, rng);
 * // restored.path may include additional insdel states
 * ```
 */
export function TriadRestoreNullState(
    model: TriadHMM,
    path: TriadStateIndex[],
    rng: RandomNumberGenerator
): { path: TriadStateIndex[], logProb: Real } {
    const INSDEL = TriadStateIndex.ID;
    const logT = model.getLogTransitionMatrix();
    // Geometric sum for self-loop at insdel in log space:
    //   qsum = 1 / (1 − q)   ⇒   log_qsum = −log(1 − q) = −log1mexp(−logQ)
    const logQ = logT[INSDEL][INSDEL];
    if (!Number.isFinite(logQ) && logQ !== -Infinity) {
        throw new Error(`TriadRestoreNullState: non-finite logT[ID][ID]=${logQ} in triad transition matrix`);
    }
    // logQ === -Infinity means q = 0, so log_qsum = 0; otherwise compute normally.
    const log_qsum = logQ === -Infinity ? 0 : -log1mexp(-logQ);

    if (path.length < 2) {
        throw new Error("Path must have at least two states (start and end).");
    }
    let restored: TriadStateIndex[] = [path[path.length - 1]];

    let logProb = 0;
    for (let p = path.length - 1; p > 0; p--) {
        const i = path[p-1];
        let k = path[p];
        while (true) {
            const log_pDirect   = logT[i][k];
            const log_pIndirect = logT[i][INSDEL] === -Infinity || logT[INSDEL][k] === -Infinity
                                  ? -Infinity
                                  : logT[i][INSDEL] + log_qsum + logT[INSDEL][k];
            const log_norm   = logAddExp(log_pDirect, log_pIndirect);
            const log_pK0    = log_pDirect   === -Infinity ? -Infinity : log_pDirect   - log_norm;
            const log_pK1    = log_pIndirect === -Infinity ? -Infinity : log_pIndirect - log_norm;
            const kNext   = [i, INSDEL];
            const pK0     = Util.exp(log_pK0);
            const idx     = rng() < pK0 ? 0 : 1;
            k = kNext[idx];
            logProb += idx === 0 ? log_pK0 : log_pK1;
            restored.unshift(k);
            if (k === i) break;
        }
    }
    return { path: restored, logProb };
}


/**
 * Splits a Triad HMM path into constituent pairwise HMM paths.
 * 
 * Given a path through the triad HMM, this function decomposes it into a pair of paths
 * through the constituent pairwise HMMs (joint and conditional). The decomposition
 * follows the mathematical relationship between the Triad HMM and its component HMMs,
 * where each Triad state corresponds to a combination of states from two SMIDE HMMs.
 * 
 * The function uses projection functions f_y and f_z to map Triad states to their
 * corresponding SMIDE states in the joint and conditional HMMs respectively.
 * 
 * @param path - Complete path through the Triad HMM state space
 * @returns Tuple containing [joint_HMM_path, conditional_HMM_path] as SMIDE state sequences
 * 
 * @example
 * ```typescript
 * const triadPath = [TriadStateIndex.SS, TriadStateIndex.MM, TriadStateIndex.EE];
 * const [jointPath, conditionalPath] = SplitTriadPath(triadPath);
 * // jointPath: [SmideStateIndex.SmideStateS, SmideStateIndex.SmideStateM, SmideStateIndex.SmideStateE]
 * // conditionalPath: [SmideStateIndex.SmideStateS, SmideStateIndex.SmideStateM, SmideStateIndex.SmideStateE]
 * ```
 */
export function SplitTriadPath(path: TriadStateIndex[]): [SmideStateIndex[], SmideStateIndex[]] {
    // f_y: Y (first-branch) component, 5-state SMIDE.  Per LaTeX
    // §"Single sequence HMM adapter" / `\splittriadpathtojointcondpaths`.
    function f_y(i: TriadStateIndex): SmideStateIndex | null {
        switch (i) {
            case TriadStateIndex.SS:
                return SmideStateIndex.SmideStateS;
            case TriadStateIndex.EE:
                return SmideStateIndex.SmideStateE;
            case TriadStateIndex.MM:
            case TriadStateIndex.MD:
                return SmideStateIndex.SmideStateM;
            case TriadStateIndex.IM:
            case TriadStateIndex.ID:
                return SmideStateIndex.SmideStateI;
            case TriadStateIndex.Ds:
            case TriadStateIndex.Dm:
            case TriadStateIndex.Di:
            case TriadStateIndex.Dd:
                return SmideStateIndex.SmideStateD;
            case TriadStateIndex.iI:
            case TriadStateIndex.mI:
            case TriadStateIndex.sI:
                return null;
            default:
                throw new Error(`Unknown TriadStateIndex: ${i}`);
        }
    }
    // f_z: Z (second-branch) component, 5-state SMIDE.
    function f_z(i: TriadStateIndex): SmideStateIndex | null {
        switch (i) {
            case TriadStateIndex.SS:
                return SmideStateIndex.SmideStateS;
            case TriadStateIndex.EE:
                return SmideStateIndex.SmideStateE;
            case TriadStateIndex.MM:
            case TriadStateIndex.IM:
                return SmideStateIndex.SmideStateM;
            case TriadStateIndex.sI:
            case TriadStateIndex.mI:
            case TriadStateIndex.iI:
                return SmideStateIndex.SmideStateI;
            case TriadStateIndex.MD:
            case TriadStateIndex.ID:
                return SmideStateIndex.SmideStateD;
            case TriadStateIndex.Ds:
            case TriadStateIndex.Dm:
            case TriadStateIndex.Di:
            case TriadStateIndex.Dd:
                return null;
            default:
                throw new Error(`Unknown TriadStateIndex: ${i}`);
        }
    }
    const y: SmideStateIndex[] = [];
    const z: SmideStateIndex[] = [];
    for (const s of path) {
        const fy = f_y(s);
        if (fy !== null) y.push(fy);
        const fz = f_z(s);
        if (fz !== null) z.push(fz);
    }
    return [y, z];
}

/**
 * Composes two pairwise HMM paths into a single Triad HMM path.
 * 
 * Given two state paths through the constituent pairwise HMMs (joint and conditional)
 * with SMIDE state spaces, this function constructs the corresponding path through
 * the Triad HMM. This is the inverse operation of SplitTriadPath.
 * 
 * The composition algorithm follows the mathematical relationship between SMIDE
 * and Triad HMMs, carefully handling the synchronization of the two constituent
 * paths according to their emission patterns (matches, insertions, deletions).
 * 
 * @param path1 - State path through the joint HMM (SMIDE states)
 * @param path2 - State path through the conditional HMM (SMIDE states) 
 * @returns Complete path through the Triad HMM state space
 * @throws Error if the paths cannot be properly composed or contain invalid state sequences
 * 
 * @example
 * ```typescript
 * const jointPath = [SmideStateIndex.SmideStateS, SmideStateIndex.SmideStateM, SmideStateIndex.SmideStateE];
 * const conditionalPath = [SmideStateIndex.SmideStateS, SmideStateIndex.SmideStateM, SmideStateIndex.SmideStateE];
 * const triadPath = ComposeTriadPath(jointPath, conditionalPath);
 * // triadPath: [TriadStateIndex.SS, TriadStateIndex.MM, TriadStateIndex.EE]
 * ```
 */
export function ComposeTriadPath(path1: SmideStateIndex[], path2: SmideStateIndex[]): TriadStateIndex[] {
    // Map (Y_smide, Z_smide) to TriadStateIndex.  Per LaTeX
    // `\composetriadpathfromjointcondpaths` (\algoref{composepaths}).
    // In the strip-J refactor, both Y and Z components live in the
    // 5-state SMIDE alphabet (the 6-state J-aware cond pair HMM is
    // gone), so the algorithm simplifies — there is no separate J
    // case to handle in path2.
    function triadIndex(y: SmideStateIndex, z: SmideStateIndex): TriadStateIndex {
        for (let k = 0; k < TriadHMM.NUM_STATES; ++k) {
            const [a, b] = TriadStateToYZ(k as TriadStateIndex);
            if (a === y && b === z) return k as TriadStateIndex;
        }
        throw new Error(`No TriadStateIndex for (Y=${y}, Z=${z})`);
    }
    let i = 0, j = 0;
    const n2 = path2.length;
    const result: TriadStateIndex[] = [];
    // Start state
    result.push(triadIndex(path1[i], path2[j]));
    while (path1[i] !== SmideStateIndex.SmideStateE) {
        if (path1[i] !== SmideStateIndex.SmideStateD) {
            // Consume any consecutive I states in path2 (Z inserts; Y stays put).
            while (j + 1 < n2 && path2[j + 1] === SmideStateIndex.SmideStateI) {
                j++;
                result.push(triadIndex(path1[i], path2[j]));
            }
        }
        i++;
        if (path1[i] === SmideStateIndex.SmideStateD) {
            // Y deletes; Z stays from previous step.
            result.push(triadIndex(path1[i], path2[j]));
        } else if (path1[i] === SmideStateIndex.SmideStateM
                || path1[i] === SmideStateIndex.SmideStateI) {
            j++;
            if (path2[j] === SmideStateIndex.SmideStateM
                || path2[j] === SmideStateIndex.SmideStateD) {
                result.push(triadIndex(path1[i], path2[j]));
            } else {
                throw new Error(`Unaccepted input token in path2: ${path2[j]} at index ${j}`);
            }
        }
    }
    // Check that we reached the end of both paths correctly (j lags by one)
    if (i !== path1.length - 1 || j !== path2.length - 2) {
        throw new Error(`Invalid path composition: ${path1} ${path2}`);
    }
    // End state
    result.push(triadIndex(path1[i], path2[j+1]));
    return result;
}
