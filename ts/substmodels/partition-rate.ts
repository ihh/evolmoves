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
 * deltas.  v1 is FIXED-ALIGNMENT (the category label is column-keyed).  Per-category UNLINKED
 * generators (own GTR exchangeabilities/frequencies, own +Γ) are a named later increment.
 *
 * ## Partition sources (parsed to a per-column category-index array by {@link parsePartition})
 *   - `codon` — codon position: column i → category `i mod 3` (3 categories).
 *   - explicit RANGES `"1-100:A,101-300:B,301-500:A"` — 1-based inclusive spans → named
 *     categories (indices assigned in first-appearance order); columns covered by no range
 *     fall in an implicit trailing `"rest"` category.
 */
import { Real, RandomNumberGenerator } from '../mathutil';
import { TKF92Params } from '../tkf';
import { RateMatrix } from '../submat';
import { BranchLengthMap } from '../tree';
import { History, BuildMSA } from '../history';
import { GetTreeNodes, Node } from '../tree';
import { LogTargetTerm, ChainState, StateSlot, Operator, EffectClass, LikelihoodFactorOverride } from '../priors';
import { precomputeFelsensteinParams, ColumnLogProb, PrecomputedFelsensteinParams } from '../felsenstein';
import { ColumnResidues } from '../msa';
import { sampleDirichlet, logDirichletDensity } from './gtr';
import { type Move } from '../moves/move';
import { type MoveDescriptor } from '../moves/move-descriptor';

/** The sampled rate-mass simplex `q` (length K, `q_k = p_k·r_k`, `Σ q_k = 1`). */
export const PARTITION_RATE_SLOT = 'partition.rates';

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

    // 'substitution-felsenstein' override: the partitioned Felsenstein of \eqref{eq:partitionratelik}.
    // UNTEMPERED (the runner applies 1/T_sub).
    const subOverride: LikelihoodFactorOverride = async (history, _params, extra) =>
        partitionedLogSub(history, base.sub, labels, ratesOf(readRateMass(extra, p)));

    // Prior: symmetric Dirichlet(δ) on the rate-mass simplex q.
    const logProb = (state: ChainState): Real => logDirichletDensity(readRateMass(state.extra, p), dirichletPrior);

    return {
        name: 'partitionRate',
        stateSchema: [{ slotName: PARTITION_RATE_SLOT, kind: 'RealArray' }],
        requiredConstraints: {},
        logProb,
        operators: [partitionRateSlideOperator(p, opts.proposalKappa ?? 500, opts.weight ?? 1)],
        likelihoodFactorOverrides: new Map([['substitution-felsenstein', subOverride]]),
        // Seed q = p ⇒ every r_k = 1 ⇒ substitution-likelihood NO-OP (bit-identical to base Q).
        sampleInitial: (): Map<string, StateSlot> =>
            new Map<string, StateSlot>([[PARTITION_RATE_SLOT, { kind: 'RealArray', value: [...p] }]]),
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

/** The per-partition relative rates `r_k = q_k/p_k` from a rate-mass simplex `q` and the
 *  category proportions `p` — the interpretable readout (`Σ p_k r_k = 1`). */
export function relativeRatesFromMass(q: Real[], p: Real[]): Real[] {
    return q.map((qk, k) => qk / p[k]);
}
