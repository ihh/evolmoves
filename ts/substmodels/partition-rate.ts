/**
 * F2.6 within-locus category partitions — the GIVEN-label per-column substitution
 * selector (`\secref{partitionrate}`).  The classic PARTITIONED analysis: the user
 * SUPPLIES a per-column category label (codon position, RNA stem/loop, gene, functional
 * domain) and each category gets its own substitution parameters.  Contrast CAT
 * (`ts/cluster/cat.ts`, which INFERS the partition via a DP) and ModelFinder
 * (`ts/model-finder.ts`, which SELECTS one model) — here the partition is DATA, so this
 * model is strictly SIMPLER than CAT: no reassignment sweep, no growable class vocabulary.
 *
 * ## v1 model — per-partition RELATIVE RATE (proportional-rates, `\cite{Yang1996}`)
 * A single base reversible generator `Q` (the loaded `-m` model, GTR/JC/…), shared across
 * categories, is scaled per category by a positive multiplier `r_k` ⇒ category k evolves
 * under `r_k·Q`.  Because scaling the generator equals scaling the branch lengths
 * (`exp(r_k·Q·b)=exp(Q·(r_k·b))`), the per-column likelihood is the ORDINARY Felsenstein
 * pruning run with the branch lengths of category-k columns multiplied by `r_k` — one
 * `precomputeFelsensteinParams` per distinct `r_k` (the per-class-prefels amortisation of
 * `ts/cluster/cat.ts`).  BRANCH-LENGTH scaling (not Q scaling) is the implementation choice:
 * it reuses the one base `Q`'s eigendecomposition path with a scaled length, avoiding a fresh
 * matrix per category (mathematically identical either way).
 *
 * ## Normalisation (`\eqref{eq:partitionratenorm}`) — the identifiability subtlety
 * The overall substitution scale is carried by the branch lengths, so `r` must be identified
 * against it: `Σ_k p_k r_k = 1` with `p_k = m_k/m` the category's column proportion (mean
 * rate over the whole alignment = 1, branch lengths stay in expected substitutions/site).  We
 * reparameterise by the RATE MASS `q_k = p_k·r_k` (a probability simplex, `Σ q_k = 1`), carry a
 * symmetric Dirichlet prior there, and recover `r_k = q_k/p_k`.  At `q = p` every `r_k=1` and
 * the likelihood reduces EXACTLY to the single-Q base substitution factor (the bit-checked
 * reduction) — so the initial state is seeded at `q = p`.
 *
 * ## Inference
 * `q` is NOT conjugate (it enters through the matrix exponential), so it is resampled by a
 * Dirichlet random-walk Metropolis move on the simplex (the per-class profile move of
 * `ts/cluster/cat.ts`, applied to the rate simplex); the runner adds the target + Dirichlet-prior
 * deltas.  FIXED-ALIGNMENT (the category label is column-keyed).
 *
 * ## UNLINKED-GTR mode (`\secref{partitionunlinked}`) — the per-category own model
 * `--partition-model unlinked-gtr` gives each category k its OWN reversible GTR generator
 * `Q_k = buildGtrRateMatrix(ρ_k, π_k)` (own exchangeabilities ρ_k + frequencies π_k, unit-rate
 * normalised) ON TOP OF the per-category relative rate — a strict superset of the shared-base
 * linked-rate model.  Per-column likelihood dispatches column c to `Q_{κ(c)}` scaled by `r_{κ(c)}`.
 * ρ_k / π_k are sampled INDEPENDENTLY per category by Dirichlet random-walk Metropolis moves (the
 * `ts/cluster/cat.ts` per-class profile / CAT-GTR shared-ρ pattern, one set per category), each
 * carrying a symmetric Dirichlet base-measure prior.  At all categories identical (ρ_k, π_k) AND
 * q = p the mode reduces to a single shared-GTR `computeLogSub` (machine precision).  Own per-category
 * +Γ is a named later increment.  `--partition-model linked-rate` (default) is BIT-IDENTICAL to v1.
 *
 * ## Partition sources (parsed to a per-column category-index array by {@link parsePartition})
 *   - `codon` — codon position: column i → category `i mod 3` (3 categories).
 *   - explicit RANGES `"1-100:A,101-300:B,301-500:A"` — 1-based inclusive spans → named
 *     categories (indices assigned in first-appearance order); columns covered by no range
 *     fall in an implicit trailing `"rest"` category.
 */
import { Real, RandomNumberGenerator } from '../mathutil';
import { TKF92Params, buildGtrRateMatrix } from '../tkf';
import { RateMatrix } from '../submat';
import { BranchLengthMap } from '../tree';
import { History, BuildMSA } from '../history';
import { GetTreeNodes, Node } from '../tree';
import { LogTargetTerm, ChainState, StateSlot, Operator, EffectClass, LikelihoodFactorOverride } from '../priors';
import { precomputeFelsensteinParams, ColumnLogProb, PrecomputedFelsensteinParams } from '../felsenstein';
import { ColumnResidues } from '../msa';
import { sampleDirichlet, logDirichletDensity, gtrParamsFromRateMatrix } from './gtr';
import { type Move } from '../moves/move';
import { type MoveDescriptor } from '../moves/move-descriptor';

/** The sampled rate-mass simplex `q` (length K, `q_k = p_k·r_k`, `Σ q_k = 1`). */
export const PARTITION_RATE_SLOT = 'partition.rates';

/** UNLINKED-GTR (`\secref{partitionunlinked}`): the per-category equilibrium frequencies, packed
 *  `[K, A, π_0[0..A-1], …, π_{K-1}[0..A-1]]`.  Present ONLY under `--partition-model unlinked-gtr`;
 *  absent ⇒ the shipped linked-rate model, bit-identical. */
export const PARTITION_FREQ_SLOT = 'partition.freqs';
/** UNLINKED-GTR: the per-category GTR exchangeabilities, each a scale-free simplex of length
 *  A(A−1)/2 (unit-rate-normalised per category in the Q-fold), packed `[K, E, ρ_0[0..E-1], …]`.
 *  Present ONLY under `--partition-model unlinked-gtr`. */
export const PARTITION_EXCH_SLOT = 'partition.exch';

/** The two per-partition parameterisations (`\secref{partitionrate}` / `\secref{partitionunlinked}`):
 *  `linked-rate` (default, shipped v1) = a shared base generator scaled per category by a relative
 *  rate; `unlinked-gtr` = each category ALSO gets its OWN reversible GTR generator (own
 *  exchangeabilities ρ_k + frequencies π_k) — a strict superset that keeps the relative-rate axis. */
export type PartitionModel = 'linked-rate' | 'unlinked-gtr';

/** Normalise a positive vector to a simplex (Σ = 1); the identifiable form of the scale-free
 *  exchangeabilities (the Q-fold unit-rate-rescales, so only the direction is identified). */
function normaliseSimplex(v: Real[]): Real[] {
    let s = 0;
    for (const x of v) s += x;
    return v.map((x) => x / s);
}

/** Pack per-category vectors (all the same length L) into the flat `[K, L, v_0…, v_{K-1}…]` slot. */
function packPerCat(vecs: Real[][]): StateSlot {
    const K = vecs.length;
    const L = K > 0 ? vecs[0].length : 0;
    const flat: number[] = [K, L];
    for (const v of vecs) for (const x of v) flat.push(x);
    return { kind: 'RealArray', value: flat };
}

/** Unpack the flat `[K, L, …]` per-category slot; missing/empty ⇒ `undefined`. */
function unpackPerCat(slot: StateSlot | undefined): Real[][] | undefined {
    const arr = slot?.value as number[] | undefined;
    if (!arr || arr.length < 2) return undefined;
    const K = arr[0], L = arr[1];
    const out: Real[][] = [];
    for (let k = 0; k < K; k++) out.push(arr.slice(2 + k * L, 2 + (k + 1) * L));
    return out;
}

// ---------------------------------------------------------------------------
// Partition parsing (the GIVEN per-column label ⇒ a contiguous category index)
// ---------------------------------------------------------------------------

/** The parsed partition: a per-column category index (length = #columns, values 0..K-1
 *  contiguous) + the category display names. */
export interface ParsedPartition {
    labels: number[];
    names: string[];
}

/**
 * Parse a partition SPEC over `nCols` alignment columns into a per-column category-index
 * array.  Sources:
 *   - `"codon"` (or `"codon-position"`) — column i → `i mod 3` (3 categories `pos1/pos2/pos3`).
 *   - explicit RANGES `"1-100:A,101-300:B"` — 1-based inclusive; named categories indexed in
 *     first-appearance order; uncovered columns → a trailing `"rest"` category.
 */
export function parsePartition(spec: string, nCols: number): ParsedPartition {
    if (!Number.isInteger(nCols) || nCols <= 0) throw new Error(`parsePartition: nCols must be a positive integer, got ${nCols}`);
    const s = spec.trim();
    if (s === 'codon' || s === 'codon-position' || s === 'codon123') {
        const names = ['pos1', 'pos2', 'pos3'];
        const labels = new Array<number>(nCols);
        for (let i = 0; i < nCols; i++) labels[i] = i % 3;
        // Drop any codon position with no columns (e.g. nCols < 3), renumbering contiguously.
        return contiguify(labels, names);
    }
    // Explicit ranges "lo-hi:name,..." (1-based inclusive).
    const nameToIdx = new Map<string, number>();
    const orderedNames: string[] = [];
    const labels = new Array<number>(nCols).fill(-1);
    for (const part of s.split(',')) {
        const t = part.trim();
        if (t === '') continue;
        const m = t.match(/^(\d+)\s*-\s*(\d+)\s*:\s*(.+)$/);
        if (!m) throw new Error(`parsePartition: bad range spec '${t}' (expected 'lo-hi:name', e.g. '1-100:A')`);
        const lo = parseInt(m[1], 10), hi = parseInt(m[2], 10), name = m[3].trim();
        if (!(lo >= 1) || !(hi >= lo)) throw new Error(`parsePartition: bad range '${t}' (need 1 ≤ lo ≤ hi)`);
        if (name === '') throw new Error(`parsePartition: empty category name in '${t}'`);
        let idx = nameToIdx.get(name);
        if (idx === undefined) { idx = orderedNames.length; nameToIdx.set(name, idx); orderedNames.push(name); }
        for (let c = lo; c <= hi; c++) { if (c <= nCols) labels[c - 1] = idx; }
    }
    // Uncovered columns → a trailing 'rest' category (only if any exist).
    let restIdx = -1;
    for (let i = 0; i < nCols; i++) {
        if (labels[i] === -1) {
            if (restIdx === -1) { restIdx = orderedNames.length; orderedNames.push('rest'); }
            labels[i] = restIdx;
        }
    }
    if (orderedNames.length === 0) throw new Error(`parsePartition: no categories parsed from '${spec}'`);
    return contiguify(labels, orderedNames);
}

/** Renumber the category indices to contiguous 0..K-1 (dropping unused categories) and
 *  return the aligned names. */
function contiguify(labels: number[], names: string[]): ParsedPartition {
    const used = [...new Set(labels)].sort((a, b) => a - b);
    const remap = new Map<number, number>();
    used.forEach((c, i) => remap.set(c, i));
    return {
        labels: labels.map(c => remap.get(c)!),
        names: used.map(c => names[c] ?? `cat${c}`),
    };
}

// ---------------------------------------------------------------------------
// Category proportions + likelihood
// ---------------------------------------------------------------------------

/** Category column-proportions `p_k = m_k/m` from the per-column labels. */
export function categoryProportions(labels: number[], K: number): Real[] {
    const counts = new Array<number>(K).fill(0);
    for (const k of labels) counts[k] += 1;
    const m = labels.length;
    return counts.map(c => c / m);
}

/** Scale every branch length by `r` (a fresh map, insertion order preserved).  At `r===1`
 *  the values are bit-identical (`x*1===x`), so the reduction is exact. */
export function scaleBranchLengths(bl: BranchLengthMap, r: Real): BranchLengthMap {
    const out: BranchLengthMap = new Map();
    for (const [k, v] of bl) out.set(k, v * r);
    return out;
}

/**
 * The partitioned substitution log-likelihood `\eqref{eq:partitionratelik}`: each column's
 * Felsenstein pruning under the base generator `Q` with the branch lengths scaled by its
 * category's rate `r_{cat(col)}`.  One prefels per DISTINCT category (built fresh, like the
 * CAT override).  Columns are taken in MSA order, so `labels[j]` is the category of the j-th
 * column (fixed-alignment ⇒ stable order).
 */
export function partitionedLogSub(history: History, baseSub: RateMatrix, labels: number[], rates: Real[]): Real {
    const msa = BuildMSA(history);
    if (msa.length !== labels.length) {
        throw new Error(`partitionedLogSub: partition covers ${labels.length} columns but the alignment has ${msa.length}`);
    }
    const nodes = Array.from(GetTreeNodes(history.tree));
    const root: Node = nodes[nodes.length - 1];
    const prefelsByCat = new Map<number, PrecomputedFelsensteinParams>();
    let sum = 0;
    for (let j = 0; j < msa.length; j++) {
        const k = labels[j];
        let pf = prefelsByCat.get(k);
        if (pf === undefined) {
            pf = precomputeFelsensteinParams(baseSub, scaleBranchLengths(history.branchLength, rates[k]), history.tree, root);
            prefelsByCat.set(k, pf);
        }
        sum += ColumnLogProb(ColumnResidues(msa[j], history.seqs), msa[j], history.tree, pf, root);
    }
    return sum;
}

/**
 * The UNLINKED-GTR partitioned substitution log-likelihood (`\secref{partitionunlinked}`): each
 * column's Felsenstein pruning under its OWN category generator `Q_{κ(c)} = buildGtrRateMatrix(ρ_k,
 * π_k)` (unit-rate normalised) with branch lengths scaled by the category's relative rate `r_k`.
 * One prefels per DISTINCT category (built fresh from that category's own Q, like the branch-length
 * per-cat cache in {@link partitionedLogSub}); the category's Q is cached alongside.  Columns are
 * taken in MSA order, so `labels[j]` is the category of the j-th column (fixed-alignment ⇒ stable).
 */
export function partitionedUnlinkedLogSub(
    history: History, baseSub: RateMatrix, labels: number[], rates: Real[], freqs: Real[][], exch: Real[][],
): Real {
    const msa = BuildMSA(history);
    if (msa.length !== labels.length) {
        throw new Error(`partitionedUnlinkedLogSub: partition covers ${labels.length} columns but the alignment has ${msa.length}`);
    }
    const rep = baseSub.getRepresentativeDense();
    const nodes = Array.from(GetTreeNodes(history.tree));
    const root: Node = nodes[nodes.length - 1];
    const prefelsByCat = new Map<number, PrecomputedFelsensteinParams>();
    let sum = 0;
    for (let j = 0; j < msa.length; j++) {
        const k = labels[j];
        let pf = prefelsByCat.get(k);
        if (pf === undefined) {
            const Qk = buildGtrRateMatrix(exch[k], freqs[k], rep, true);
            pf = precomputeFelsensteinParams(Qk, scaleBranchLengths(history.branchLength, rates[k]), history.tree, root);
            prefelsByCat.set(k, pf);
        }
        sum += ColumnLogProb(ColumnResidues(msa[j], history.seqs), msa[j], history.tree, pf, root);
    }
    return sum;
}

// ---------------------------------------------------------------------------
// The term
// ---------------------------------------------------------------------------

export interface PartitionRateOpts {
    /** Per-column category index (length = #columns), values 0..K-1 contiguous.  GIVEN data
     *  (from {@link parsePartition}); baked in so the term is codec-round-trippable without the MSA. */
    labels: number[];
    /** Category display names (length K); optional, for logging/reporting. */
    names?: string[];
    /** Symmetric Dirichlet concentration δ on the rate-mass simplex `q` (default 1). */
    dirichletConc?: Real;
    /** Dirichlet-RW proposal concentration κ (default 500; larger ⇒ smaller steps). */
    proposalKappa?: Real;
    /** Move-selection weight of the rate slide (default 1). */
    weight?: Real;
    /** Parameterisation (`\secref{partitionunlinked}`): `linked-rate` (default, shipped v1 — bit-identical)
     *  or `unlinked-gtr` (each category ALSO gets its own GTR generator). */
    model?: PartitionModel;
    /** With `unlinked-gtr`: symmetric Dirichlet base-measure concentration on each per-category
     *  frequency vector π_k (default 1). */
    freqConc?: Real;
    /** With `unlinked-gtr`: symmetric Dirichlet base-measure concentration on each per-category
     *  exchangeability simplex ρ_k (default 1). */
    exchConc?: Real;
    /** With `unlinked-gtr`: per-category frequency Dirichlet-RW move weight (default 1) + proposal
     *  concentration κ_π (default 300). */
    freqWeight?: Real;
    freqKappa?: Real;
    /** With `unlinked-gtr`: per-category exchangeability Dirichlet-RW move weight (default 1) +
     *  proposal concentration κ_ρ (default 300). */
    exchWeight?: Real;
    exchKappa?: Real;
}

/** Read the rate-mass simplex `q` (length K); missing/wrong-length ⇒ `p` (all rates 1). */
function readRateMass(extra: Map<string, StateSlot>, p: Real[]): Real[] {
    const q = extra.get(PARTITION_RATE_SLOT)?.value as number[] | undefined;
    return (q && q.length === p.length) ? q : [...p];
}

/**
 * The given-label per-partition relative-rate `LogTargetTerm` (`\secref{partitionrate}`).
 * Owns the `partition.rates` (rate-mass simplex `q`) slot + the `'substitution-felsenstein'`
 * override; contributes the Dirichlet prior on `q`.
 */
export function partitionRatePrior(base: TKF92Params, opts: PartitionRateOpts): LogTargetTerm {
    const labels = opts.labels;
    if (!Array.isArray(labels) || labels.length === 0) throw new Error('partitionRatePrior: labels must be a non-empty array');
    const K = Math.max(...labels) + 1;
    for (const k of labels) if (!Number.isInteger(k) || k < 0 || k >= K) throw new Error(`partitionRatePrior: label ${k} out of range 0..${K - 1}`);
    // Contiguity: every category 0..K-1 must be occupied (parsePartition guarantees this).
    const p = categoryProportions(labels, K);
    for (let k = 0; k < K; k++) if (!(p[k] > 0)) throw new Error(`partitionRatePrior: category ${k} has no columns (labels must be contiguous 0..K-1)`);
    const delta = opts.dirichletConc ?? 1;
    if (!(delta > 0)) throw new Error(`partitionRatePrior: dirichletConc must be positive, got ${delta}`);
    const dirichletPrior = new Array<Real>(K).fill(delta);

    const ratesOf = (q: Real[]): Real[] => q.map((qk, k) => qk / p[k]);

    // UNLINKED-GTR (\secref{partitionunlinked}): each category gets its own reversible GTR generator
    // built from its own (ρ_k, π_k).  The per-category seeds all start at the base model's GTR
    // decomposition (so the initial state ≈ the base substitution factor, machine precision).
    const unlinked = (opts.model ?? 'linked-rate') === 'unlinked-gtr';
    const A = base.sub.getRepresentativeDense().getSize();
    const nExch = (A * (A - 1)) / 2;
    const aFreq = opts.freqConc ?? 1;
    const aExch = opts.exchConc ?? 1;
    if (!(aFreq > 0)) throw new Error(`partitionRatePrior: freqConc must be positive, got ${aFreq}`);
    if (!(aExch > 0)) throw new Error(`partitionRatePrior: exchConc must be positive, got ${aExch}`);
    const seedGtr = unlinked ? gtrParamsFromRateMatrix(base.sub) : undefined;
    // Per-category seeds (all categories start identical = the base model's GTR params).
    const seedFreqs: Real[][] = unlinked ? Array.from({ length: K }, () => [...seedGtr!.frequencies]) : [];
    const seedExch: Real[][] = unlinked ? Array.from({ length: K }, () => [...seedGtr!.exchangeabilities]) : [];
    const readFreqs = (extra: Map<string, StateSlot>): Real[][] => unpackPerCat(extra.get(PARTITION_FREQ_SLOT)) ?? seedFreqs;
    const readExch = (extra: Map<string, StateSlot>): Real[][] => unpackPerCat(extra.get(PARTITION_EXCH_SLOT)) ?? seedExch;

    // 'substitution-felsenstein' override: the partitioned Felsenstein of \eqref{eq:partitionratelik}
    // (linked-rate) or \eqref{eq:partitionunlinkedlik} (unlinked-gtr).  UNTEMPERED (runner applies 1/T_sub).
    const subOverride: LikelihoodFactorOverride = async (history, _params, extra) => {
        const rates = ratesOf(readRateMass(extra, p));
        if (!unlinked) return partitionedLogSub(history, base.sub, labels, rates);
        return partitionedUnlinkedLogSub(history, base.sub, labels, rates, readFreqs(extra), readExch(extra));
    };

    // Prior: symmetric Dirichlet(δ) on the rate-mass simplex q (both modes).  Under unlinked-gtr, add a
    // symmetric Dirichlet base-measure prior on each per-category π_k and on each NORMALISED ρ_k simplex.
    const freqPrior = new Array<Real>(A).fill(aFreq);
    const exchPrior = new Array<Real>(nExch).fill(aExch);
    const logProb = (state: ChainState): Real => {
        let lp = logDirichletDensity(readRateMass(state.extra, p), dirichletPrior);
        if (unlinked) {
            const freqs = readFreqs(state.extra), exch = readExch(state.extra);
            for (let k = 0; k < K; k++) {
                lp += logDirichletDensity(freqs[k], freqPrior);
                lp += logDirichletDensity(normaliseSimplex(exch[k]), exchPrior);
            }
        }
        return lp;
    };

    const stateSchema = [
        { slotName: PARTITION_RATE_SLOT, kind: 'RealArray' as const },
        ...(unlinked ? [
            { slotName: PARTITION_FREQ_SLOT, kind: 'RealArray' as const },
            { slotName: PARTITION_EXCH_SLOT, kind: 'RealArray' as const },
        ] : []),
    ];

    return {
        name: 'partitionRate',
        stateSchema,
        requiredConstraints: {},
        logProb,
        operators: [
            partitionRateSlideOperator(p, opts.proposalKappa ?? 500, opts.weight ?? 1),
            // UNLINKED-GTR: one per-category frequency slide + one per-category exchangeability slide.
            ...(unlinked ? [
                perCategorySimplexSlideOperator(PARTITION_FREQ_SLOT, 'partition.freqSlide',
                    'per-partition GTR frequencies π_k', opts.freqKappa ?? 300, opts.freqWeight ?? 1),
                perCategorySimplexSlideOperator(PARTITION_EXCH_SLOT, 'partition.exchSlide',
                    'per-partition GTR exchangeabilities ρ_k', opts.exchKappa ?? 300, opts.exchWeight ?? 1),
            ] : []),
        ],
        likelihoodFactorOverrides: new Map([['substitution-felsenstein', subOverride]]),
        // Seed q = p ⇒ every r_k = 1 (linked-rate ⇒ substitution-likelihood NO-OP, bit-identical to base
        // Q).  Under unlinked-gtr additionally seed every category's (π_k, ρ_k) at the base GTR params.
        sampleInitial: (): Map<string, StateSlot> => {
            const m = new Map<string, StateSlot>([[PARTITION_RATE_SLOT, { kind: 'RealArray', value: [...p] }]]);
            if (unlinked) {
                m.set(PARTITION_FREQ_SLOT, packPerCat(seedFreqs));
                m.set(PARTITION_EXCH_SLOT, packPerCat(seedExch));
            }
            return m;
        },
    };
}

// ---------------------------------------------------------------------------
// The rate-mass Dirichlet-RW Metropolis move
// ---------------------------------------------------------------------------

/**
 * Resample the rate-mass simplex `q` by a Dirichlet random-walk Metropolis move,
 * `q' ~ Dirichlet(κ·q)` (the per-class profile move of `ts/cluster/cat-moves.ts`, applied to
 * the rate simplex).  `kind:'mh'`: returns ONLY the proposal Hastings ratio
 * `log q(q|q') − log q(q'|q)`; the runner adds the target delta (the override re-scores under
 * the proposed `r=q/p`) and the Dirichlet-prior delta (from the term's `logProb`).  The step
 * size κ is FIXED (no adapt ⇒ no checkpoint state).
 */
class PartitionRateSlideOperator implements Move {
    readonly name = 'partition.rateSlide';
    readonly constraints = { preserves: [] };
    readonly effectClass: EffectClass[] = ['param'];
    readonly kind = 'mh' as const;
    readonly weight: Real;
    readonly descriptor: MoveDescriptor;

    constructor(private readonly p: Real[], private readonly kappa: Real, weight: Real) {
        this.weight = weight;
        this.descriptor = {
            name: this.name, cliFlag: `--weight-${this.name}`, weightKey: `weight_${this.name}`, label: this.name,
            tier: 'plugin', owner: 'partition',
            summary: 'Dirichlet random-walk Metropolis resample of the per-partition relative-rate simplex.',
            samples: ['param'], preserves: [], kind: 'mh',
            policy: 'Dirichlet(κ·q) random-walk proposal on the rate-mass simplex',
            cost: { total: 'N·L·A', span: 'log N', memory: 'N·L', class: 'moderate' },
            gpuKernel: false, batchable: false,
            db: 'db-validated', adapts: false, specRef: '\\secref{partitionrate}',
            modes: ['free-branch-lengths', 'dated-time-tree'],
            chainTypes: ['single', 'replica', 'multi-family'],
            compat: [],
            whenToEnable: 'auto-enabled with its owning model factor',
            fixes: 'resamples the per-partition relative rates',
            defaultOn: true, defaultWeight: 1,
        };
    }

    propose(state: ChainState, rng: RandomNumberGenerator): { proposed: ChainState; logHR: Real } {
        const K = this.p.length;
        if (K < 2) return { proposed: state, logHR: 0 };   // K=1 ⇒ q≡1, nothing to move
        const qOld = readRateMass(state.extra, this.p);
        const alphaFwd = qOld.map(x => this.kappa * x);
        const qNew = sampleDirichlet(alphaFwd, rng);
        const alphaRev = qNew.map(x => this.kappa * x);
        const logHR = logDirichletDensity(qOld, alphaRev) - logDirichletDensity(qNew, alphaFwd);
        // A component underflowing toward 0 makes κ·q have ~0 concentration whose log-density blows
        // up ⇒ a non-finite HR is a clean self-reject (unchanged state, DB-safe), mirroring cat.profileSlide.
        if (!Number.isFinite(logHR)) return { proposed: state, logHR: -Infinity };
        const extra = new Map(state.extra);
        extra.set(PARTITION_RATE_SLOT, { kind: 'RealArray', value: qNew });
        return { proposed: { history: state.history, extra }, logHR };
    }
}

export function partitionRateSlideOperator(p: Real[], kappa = 500, weight = 1): Operator {
    return new PartitionRateSlideOperator(p, kappa, weight);
}

// ---------------------------------------------------------------------------
// UNLINKED-GTR: the per-category simplex Dirichlet-RW Metropolis move
// ---------------------------------------------------------------------------

/**
 * Resample ONE per-category simplex vector (a category's own π_k or ρ_k) by a Dirichlet
 * random-walk Metropolis move `v' ~ Dirichlet(κ·v)` (`\secref{partitionunlinked}`) — the
 * `ts/cluster/cat-moves.ts` per-class profile / CAT-GTR shared-ρ move applied per PARTITION
 * category.  Picks a category uniformly among the K stored vectors, resamples that vector,
 * and writes it back into the flat per-category slot.  `kind:'mh'`: returns ONLY the proposal
 * Hastings ratio `log q(v|v') − log q(v'|v)`; the runner adds the target delta (the override
 * re-scores under the proposed category Q) and the Dirichlet-prior delta (the term's `logProb`).
 * The step size κ is FIXED (no adapt ⇒ no checkpoint state).  DB inherits from the identical
 * Dirichlet-RW machinery already validated for `partition.rateSlide` / `cat.profileSlide`.
 */
class PerCategorySimplexSlideOperator implements Move {
    readonly name: string;
    readonly constraints = { preserves: [] };
    readonly effectClass: EffectClass[] = ['param'];
    readonly kind = 'mh' as const;
    readonly weight: Real;
    readonly descriptor: MoveDescriptor;

    constructor(
        private readonly slotName: string, name: string, what: string,
        private readonly kappa: Real, weight: Real,
    ) {
        this.name = name;
        this.weight = weight;
        this.descriptor = {
            name, cliFlag: `--weight-${name}`, weightKey: `weight_${name}`, label: name,
            tier: 'plugin', owner: 'partition',
            summary: `Per-category Dirichlet random-walk Metropolis resample of one partition's ${what}.`,
            samples: ['param'], preserves: [], kind: 'mh',
            policy: 'Dirichlet(κ·v) random-walk proposal on one per-category GTR simplex',
            cost: { total: 'N·L·A', span: 'log N', memory: 'N·L', class: 'moderate' },
            gpuKernel: false, batchable: false,
            db: 'db-validated', adapts: false, specRef: '\\secref{partitionunlinked}',
            modes: ['free-branch-lengths', 'dated-time-tree'],
            chainTypes: ['single', 'replica', 'multi-family'],
            compat: [],
            whenToEnable: 'auto-enabled under --partition-model unlinked-gtr',
            fixes: `resamples the ${what}`,
            defaultOn: true, defaultWeight: 1,
        };
    }

    propose(state: ChainState, rng: RandomNumberGenerator): { proposed: ChainState; logHR: Real } {
        const vecs = unpackPerCat(state.extra.get(this.slotName));
        if (!vecs || vecs.length === 0) return { proposed: state, logHR: 0 };
        const K = vecs.length;
        const k = Math.min(K - 1, Math.floor(rng() * K));   // pick one category uniformly
        const vOld = vecs[k];
        if (vOld.length < 2) return { proposed: state, logHR: 0 };   // 1-component simplex ⇒ nothing to move
        const alphaFwd = vOld.map(x => this.kappa * x);
        const vNew = sampleDirichlet(alphaFwd, rng);
        const alphaRev = vNew.map(x => this.kappa * x);
        const logHR = logDirichletDensity(vOld, alphaRev) - logDirichletDensity(vNew, alphaFwd);
        // A component underflowing toward 0 makes κ·v ~0 concentration whose log-density blows up ⇒ a
        // non-finite HR is a clean self-reject (DB-safe), mirroring cat.profileSlide / partition.rateSlide.
        if (!Number.isFinite(logHR)) return { proposed: state, logHR: -Infinity };
        const vecsNew = vecs.map((v, i) => (i === k ? vNew : v));
        const extra = new Map(state.extra);
        extra.set(this.slotName, packPerCat(vecsNew));
        return { proposed: { history: state.history, extra }, logHR };
    }
}

export function perCategorySimplexSlideOperator(slotName: string, name: string, what: string, kappa = 300, weight = 1): Operator {
    return new PerCategorySimplexSlideOperator(slotName, name, what, kappa, weight);
}

/** The per-partition relative rates `r_k = q_k/p_k` from a rate-mass simplex `q` and the
 *  category proportions `p` — the interpretable readout (`Σ p_k r_k = 1`). */
export function relativeRatesFromMass(q: Real[], p: Real[]): Real[] {
    return q.map((qk, k) => qk / p[k]);
}
