/**
 * F2.7 — ModelFinder-style substitution-model + rate-scheme selection sweep.
 *
 * A SELECTION UTILITY (not a sampler): for a FIXED alignment, fit a menu of
 * substitution models × rate schemes on a shared BioNJ guide tree, and rank
 * them by an information criterion (AIC / AICc / BIC), à la IQ-TREE
 * ModelFinder (Kalyaanamoorthy et al. 2017) / jModelTest (Posada 2008).
 *
 * Pipeline (mirrors ModelFinder's design):
 *   1. Detect the alphabet (nucleotide vs amino-acid) from the residues.
 *   2. Build ONE fixed BioNJ guide tree from the alignment (shared by every
 *      candidate, so its branch lengths / topology cancel out of the ranking).
 *   3. For each (base model × rate scheme) combo, MAXIMISE the fitted
 *      log-likelihood over the free continuous parameters (κ, GTR
 *      exchangeabilities, +Γ shape α, +I proportion p_inv, plus a nuisance
 *      tree-length scale) by coordinate-wise golden-section search, and count
 *      the free parameters k.
 *   4. Rank by the chosen IC (lower = better) and report the table + winner.
 *
 * ── Free-parameter accounting (k) ──────────────────────────────────────────
 * We count SUBSTITUTION-model + RATE-scheme parameters only; branch lengths
 * (and the single nuisance tree-scale we optimise) are CONSTANT across every
 * candidate, so they shift all ICs by the same amount and do not affect the
 * ranking — we omit them (documented, not counted).  Empirical base
 * frequencies estimated from the data DO count (the "+F" convention).
 *   - JC69:   0            (κ=1, uniform π)
 *   - K80:    1            (κ; uniform π)
 *   - HKY85:  1 + 3 = 4    (κ + empirical π)
 *   - GTR:    5 + 3 = 8    (5 free exchangeabilities + empirical π)
 *   - protein (LG/WAG/JTT/Dayhoff): 0   (fixed empirical matrix)
 *   - + rate scheme:  +Γ → +1 (α),  +I → +1 (p_inv),  +Γ+I → +2.
 *
 * ── Information criteria ────────────────────────────────────────────────────
 *   AIC  = 2k − 2 lnL
 *   AICc = AIC + 2k(k+1) / (n − k − 1)      (falls back to AIC if n−k−1 ≤ 0)
 *   BIC  = k·ln(n) − 2 lnL
 * with n = number of alignment columns (sites).  (Number of distinct site
 * PATTERNS is the alternative n; we use sites — the jModelTest default.)
 *
 * Pure + fs-free: takes an already-parsed gapped alignment (name → row) and
 * returns a ranked table, so it runs under Node and in the browser alike.
 * The CLI wrapper (`evolmoves model-finder`) does the file I/O + printing.
 */

import { Real, Integer, Util } from './mathutil';
import { Alphabet, createDummyAlphabetMapping } from './sequence';
import { isGapChar } from './gap-config';
import { DenseRateMatrix, RateMatrix, denseRateMatrixFromJSON } from './submat';
import { buildNucleotideRateMatrix } from './substmodels/nucleotide';
import { buildGtrRateMatrix } from './tkf';
import { yangGammaRates } from './substmodels/gamma';
import { buildBuiltInMatrix, BuiltInProteinMatrix } from './io/protein-matrices';
import { History, BuildMSA } from './history';
import { GetTreeNodes, BranchLengthMap, Node } from './tree';
import { ColumnResidues } from './msa';
import { precomputeFelsensteinParams, ColumnLogProb } from './felsenstein';
import { bionjHistoryFromAlignedMSA } from './fsa/bionj-history';
import { parsePartition } from './substmodels/partition-rate';

// ============================================================================
// Public types
// ============================================================================

export type InformationCriterion = 'aic' | 'aicc' | 'bic';

/** Alphabet class inferred from (or supplied for) the alignment. */
export type SeqType = 'nucleotide' | 'amino-acid';

/** One ranked model in the sweep result. */
export interface ModelFit {
    /** Human-readable model name, e.g. `HKY85+G`, `GTR+I+G`, `LG+G`. */
    name: string;
    /** Base substitution model. */
    baseModel: string;
    /** Rate scheme suffix (`''`, `+G`, `+I`, `+I+G`). */
    rateScheme: string;
    /** Maximised log-likelihood. */
    logL: Real;
    /** Number of free parameters counted toward the IC. */
    k: Integer;
    /** The chosen IC's value (lower = better). */
    ic: Real;
    /** The delta-IC vs the best model (0 for the winner). */
    deltaIC: Real;
    /** Fitted continuous parameters (κ, α, pInv, treeScale, exchangeabilities …). */
    params: Record<string, Real>;
}

export interface ModelFinderResult {
    /** All candidates, sorted best-first by the chosen IC. */
    ranked: ModelFit[];
    /** The winning (lowest-IC) model. */
    best: ModelFit;
    /** Which IC was used to rank. */
    ic: InformationCriterion;
    /** Sample size n used in AICc/BIC (number of alignment columns). */
    n: Integer;
    /** Alphabet class detected/used. */
    seqType: SeqType;
    /** Number of sequences (taxa) scored. */
    nTaxa: Integer;
}

export interface ModelFinderOptions {
    /** Restrict the base-model menu (case-insensitive names).  Default: the full
     *  menu for the detected alphabet. */
    models?: string[];
    /** Restrict the rate-scheme menu.  Default: `['', '+G', '+I', '+I+G']`. */
    rateSchemes?: string[];
    /** Which information criterion to rank by.  Default `'bic'`. */
    ic?: InformationCriterion;
    /** Override alphabet detection. */
    seqType?: SeqType;
    /** Number of discretised-Γ rate categories for `+G`.  Default 4. */
    gammaCategories?: Integer;
}

// ============================================================================
// Small numeric helpers
// ============================================================================

function logSumExp2(a: Real, b: Real): Real {
    if (a === -Infinity) return b;
    if (b === -Infinity) return a;
    const m = Math.max(a, b);
    return m + Util.log(Util.exp(a - m) + Util.exp(b - m));
}

function logSumExpArr(xs: Real[]): Real {
    let m = -Infinity;
    for (const x of xs) if (x > m) m = x;
    if (m === -Infinity) return -Infinity;
    let s = 0;
    for (const x of xs) s += Util.exp(x - m);
    return m + Util.log(s);
}

// ============================================================================
// Alignment parsing → alphabet-index sequences + column assignments
// ============================================================================

const DNA_ALPHABET: Alphabet = ['A', 'C', 'G', 'T'];

function isGap(ch: string): boolean {
    // Central gap chars ('-', '.', '~'), plus space and '?' which model-finder
    // also skips as missing/blank cells when reading a guide-MSA column.
    return isGapChar(ch) || ch === ' ' || ch === '?';
}

/** Detect nucleotide vs amino-acid from the residue content: if (nearly) all
 *  non-gap residues are in the DNA/RNA set, call it nucleotide. */
export function detectSeqType(rows: Map<string, string>): SeqType {
    const nuc = new Set(['A', 'C', 'G', 'T', 'U', 'N']);
    let total = 0, nucCount = 0;
    for (const row of rows.values()) {
        for (const raw of row) {
            if (isGap(raw)) continue;
            const c = raw.toUpperCase();
            total++;
            if (nuc.has(c)) nucCount++;
        }
    }
    if (total === 0) return 'nucleotide';
    return nucCount / total >= 0.95 ? 'nucleotide' : 'amino-acid';
}

/** Encode one gapped row into (ungapped residue indices, per-residue column
 *  index).  Unrecognised / ambiguous residues are treated as gaps (absent). */
function encodeRow(row: string, symToIdx: Map<string, Integer>, isNucleotide: boolean): { residues: Integer[]; cols: Integer[] } {
    const residues: Integer[] = [];
    const cols: Integer[] = [];
    for (let c = 0; c < row.length; c++) {
        const raw = row[c];
        if (isGap(raw)) continue;
        let key = isNucleotide ? raw.toUpperCase() : raw.toLowerCase();
        if (isNucleotide && key === 'U') key = 'T';
        const idx = symToIdx.get(key);
        if (idx === undefined) continue;   // ambiguity code / unknown → skip (gap)
        residues.push(idx);
        cols.push(c);
    }
    return { residues, cols };
}

interface ParsedAlignment {
    names: string[];
    sequences: Integer[][];     // ungapped residue indices per taxon
    colAssignments: Integer[][];
    nCols: Integer;
    alphabet: Alphabet;
    seqType: SeqType;
}

function parseAlignment(rows: Map<string, string>, seqType: SeqType, proteinAlphabet: Alphabet): ParsedAlignment {
    const isNucleotide = seqType === 'nucleotide';
    const alphabet = isNucleotide ? DNA_ALPHABET : proteinAlphabet;
    const symToIdx = new Map<string, Integer>();
    alphabet.forEach((s, i) => symToIdx.set(s, i));

    const names: string[] = [];
    const sequences: Integer[][] = [];
    const colAssignments: Integer[][] = [];
    let nCols = 0;
    for (const [name, row] of rows) {
        const { residues, cols } = encodeRow(row, symToIdx, isNucleotide);
        names.push(name);
        sequences.push(residues);
        colAssignments.push(cols);
        if (row.length > nCols) nCols = row.length;
    }
    return { names, sequences, colAssignments, nCols, alphabet, seqType };
}

// ============================================================================
// Guide tree (shared across all candidates)
// ============================================================================

/** Build a fixed BioNJ guide-tree History from the parsed alignment.  Uses a
 *  candidate-independent JC / LG generator for the ML distance step (the tree
 *  is shared, so this choice cancels from the ranking). */
function buildGuideTree(p: ParsedAlignment, refQ: DenseRateMatrix): History {
    const A = refQ.getSize();
    const qMat = refQ.getMatrix();
    const Qsub: Real[][] = Array.from({ length: A }, (_, i) =>
        Array.from({ length: A }, (_, j) => qMat.get([i, j]) as Real));
    const pi = refQ.getEqmProbs();
    return bionjHistoryFromAlignedMSA({
        sequences: p.sequences,
        colAssignments: p.colAssignments,
        nCols: p.nCols,
        names: p.names,
        lambda: 0.03, mu: 0.03, r: 0.5,   // guide-tree indel defaults (shared, cancels)
        Qsub, pi,
    });
}

// ============================================================================
// Likelihood under a fixed guide tree with a rate mixture (+Γ) and +I
// ============================================================================

/** Root convention matching {@link computeLogSub}: the last node of
 *  `GetTreeNodes`. */
function guideRoot(tree: History['tree']): Node {
    const nodes = Array.from(GetTreeNodes(tree));
    return nodes[nodes.length - 1];
}

/** Per-column substitution log-likelihood at a scalar rate multiplier `rate`
 *  (branch lengths scaled by `rate`). */
function perColumnLogSub(guide: History, root: Node, msaCols: ReturnType<typeof BuildMSA>, Q: RateMatrix, rate: Real): Real[] {
    const scaledBL: BranchLengthMap = new Map();
    for (const [k, v] of guide.branchLength) scaledBL.set(k, v * rate);
    const prefels = precomputeFelsensteinParams(Q, scaledBL, guide.tree, root);
    return msaCols.map(col =>
        ColumnLogProb(ColumnResidues(col, guide.seqs), col, guide.tree, prefels, root));
}

/** Per-column CONSTANT-SITE structure, independent of the substitution model:
 *  `constColSym[c]` = the shared leaf residue index if every present leaf in
 *  column `c` carries the same residue, `-2` if no leaf constrains it (Σπ = 1),
 *  or `-1` if the column varies (an invariable site is impossible there).
 *  Leaves are nodes `0..nTaxa−1` in a BioNJ-built history. */
function constantColumnTable(guide: History, msaCols: ReturnType<typeof BuildMSA>, nTaxa: Integer): Int32Array {
    const out = new Int32Array(msaCols.length);
    for (let c = 0; c < msaCols.length; c++) {
        const residues = ColumnResidues(msaCols[c], guide.seqs);
        let sym = -1;
        let constant = true;
        for (const [node, s] of residues) {
            if ((node as number) >= nTaxa) continue;   // leaves only
            if (sym === -1) sym = s;
            else if (sym !== s) { constant = false; break; }
        }
        out[c] = !constant ? -1 : (sym === -1 ? -2 : sym);
    }
    return out;
}

/** Per-column invariable-site (rate-0) log-likelihood from the precomputed
 *  constant-column table + the model's `logPi`. */
function invariableColumnLogL(constCol: Int32Array, logPi: Real[]): Real[] {
    const out: Real[] = new Array(constCol.length);
    for (let c = 0; c < constCol.length; c++) {
        const s = constCol[c];
        out[c] = s === -1 ? -Infinity : (s === -2 ? 0 : logPi[s]);
    }
    return out;
}

/** Full mixture log-likelihood over K discretised-Γ categories (+Γ) and an
 *  optional invariable class (+I). */
function mixtureLogL(
    guide: History, root: Node, msaCols: ReturnType<typeof BuildMSA>, constCol: Int32Array,
    Q: RateMatrix, treeScale: Real, gammaAlpha: Real | undefined, pInv: Real, gammaCats: Integer,
): Real {
    const rates = gammaAlpha === undefined ? [1] : yangGammaRates(gammaCats, gammaAlpha);
    const K = rates.length;
    const logWcat = Util.log(1 / K);
    // Per-category per-column log-subs at the category rate × treeScale.
    const perCat: Real[][] = rates.map(r => perColumnLogSub(guide, root, msaCols, Q, treeScale * r));
    const nCol = msaCols.length;
    const invLL = pInv > 0 ? invariableColumnLogL(constCol, Q.getEqmProbs().map(pp => Util.log(pp))) : null;
    const logPinv = pInv > 0 ? Util.log(pInv) : -Infinity;
    const logVar = pInv > 0 ? Util.log(1 - pInv) : 0;
    let total = 0;
    for (let c = 0; c < nCol; c++) {
        let gammaMix = -Infinity;
        for (let k = 0; k < K; k++) gammaMix = logSumExp2(gammaMix, logWcat + perCat[k][c]);
        const colLL = invLL ? logSumExp2(logPinv + invLL[c], logVar + gammaMix) : gammaMix;
        total += colLL;
    }
    return total;
}

// ============================================================================
// Base-model descriptors + the free-parameter optimiser
// ============================================================================

interface FreeParam {
    name: string;
    /** `'logpos'` optimises log(value) (positive scalars); `'unit'` optimises the
     *  value directly (bounded, for p_inv). */
    kind: 'logpos' | 'unit';
    init: Real;
    lo: Real;
    hi: Real;
}

interface BaseModelSpec {
    name: string;
    /** Free continuous substitution params (excluding the shared tree-scale). */
    params: FreeParam[];
    /** Parameters counted toward k (subst params + empirical-freq params). */
    kSubst: Integer;
    /** Build the rate matrix from the fitted param values. */
    buildQ: (vals: Record<string, Real>) => RateMatrix;
}

/** DNA base-frequency counts → simplex (with a tiny pseudocount floor). */
function empiricalNucFreqs(p: ParsedAlignment): Real[] {
    const counts = [1, 1, 1, 1];   // Laplace pseudocount (avoids zero π)
    for (const seq of p.sequences) for (const s of seq) counts[s]++;
    const tot = counts.reduce((a, b) => a + b, 0);
    return counts.map(c => c / tot);
}

const NUC_MENU = ['JC69', 'K80', 'HKY85', 'GTR'];
const PROTEIN_MENU: BuiltInProteinMatrix[] = ['lg', 'wag', 'jtt', 'dayhoff'];
const PROTEIN_DISPLAY: Record<string, string> = { lg: 'LG', wag: 'WAG', jtt: 'JTT', dayhoff: 'Dayhoff' };

function nucBaseSpecs(p: ParsedAlignment, models: string[]): BaseModelSpec[] {
    const uniform = [0.25, 0.25, 0.25, 0.25];
    const emp = empiricalNucFreqs(p);
    const dummy = new DenseRateMatrix(createDummyAlphabetMapping(DNA_ALPHABET), emp);
    const specs: BaseModelSpec[] = [];
    const want = (m: string) => models.some(x => x.toUpperCase() === m.toUpperCase());
    if (want('JC69')) specs.push({
        name: 'JC69', params: [], kSubst: 0,
        buildQ: () => buildNucleotideRateMatrix(1, uniform, DNA_ALPHABET, true),
    });
    if (want('K80')) specs.push({
        name: 'K80', kSubst: 1,
        params: [{ name: 'kappa', kind: 'logpos', init: 2, lo: 0.05, hi: 50 }],
        buildQ: (v) => buildNucleotideRateMatrix(v.kappa, uniform, DNA_ALPHABET, true),
    });
    if (want('HKY85')) specs.push({
        name: 'HKY85', kSubst: 1 + 3,
        params: [{ name: 'kappa', kind: 'logpos', init: 2, lo: 0.05, hi: 50 }],
        buildQ: (v) => buildNucleotideRateMatrix(v.kappa, emp, DNA_ALPHABET, true),
    });
    if (want('GTR')) specs.push({
        name: 'GTR', kSubst: 5 + 3,
        // 6 exchangeabilities [AC,AG,AT,CG,CT,GT]; fix GT=1 (absorbed into treeScale),
        // optimise the other 5 in log-space.
        params: [
            { name: 'eAC', kind: 'logpos', init: 1, lo: 0.01, hi: 100 },
            { name: 'eAG', kind: 'logpos', init: 3, lo: 0.01, hi: 100 },
            { name: 'eAT', kind: 'logpos', init: 1, lo: 0.01, hi: 100 },
            { name: 'eCG', kind: 'logpos', init: 1, lo: 0.01, hi: 100 },
            { name: 'eCT', kind: 'logpos', init: 3, lo: 0.01, hi: 100 },
        ],
        buildQ: (v) => buildGtrRateMatrix([v.eAC, v.eAG, v.eAT, v.eCG, v.eCT, 1], emp, dummy, true),
    });
    return specs;
}

function proteinBaseSpecs(models: string[]): BaseModelSpec[] {
    const specs: BaseModelSpec[] = [];
    for (const m of PROTEIN_MENU) {
        const disp = PROTEIN_DISPLAY[m];
        if (!models.some(x => x.toUpperCase() === disp.toUpperCase() || x.toLowerCase() === m)) continue;
        const Q = denseRateMatrixFromJSON(buildBuiltInMatrix(m));   // fixed empirical matrix
        specs.push({ name: disp, params: [], kSubst: 0, buildQ: () => Q });
    }
    return specs;
}

// ---- Golden-section 1-D minimiser (for coordinate descent) ----

const GOLDEN = (Math.sqrt(5) - 1) / 2;   // ≈ 0.618

/** Minimise `f` over `t ∈ [lo, hi]` by golden-section search (`f` assumed
 *  unimodal enough; ~`iters` evaluations). */
function goldenMin(f: (t: Real) => Real, lo: Real, hi: Real, iters = 24): { t: Real; f: Real } {
    let a = lo, b = hi;
    let c = b - GOLDEN * (b - a);
    let d = a + GOLDEN * (b - a);
    let fc = f(c), fd = f(d);
    for (let i = 0; i < iters; i++) {
        if (fc < fd) { b = d; d = c; fd = fc; c = b - GOLDEN * (b - a); fc = f(c); }
        else { a = c; c = d; fc = fd; d = a + GOLDEN * (b - a); fd = f(d); }
    }
    return fc < fd ? { t: c, f: fc } : { t: d, f: fd };
}

/** Map a free param's optimiser coordinate `t` to its actual value. */
function paramFromT(pp: FreeParam, t: Real): Real {
    return pp.kind === 'logpos' ? Util.exp(t) : t;
}
function tFromParam(pp: FreeParam, v: Real): Real {
    return pp.kind === 'logpos' ? Util.log(v) : v;
}
function paramBounds(pp: FreeParam): [Real, Real] {
    return pp.kind === 'logpos' ? [Util.log(pp.lo), Util.log(pp.hi)] : [pp.lo, pp.hi];
}

// ============================================================================
// Fit one (base model × rate scheme) candidate
// ============================================================================

interface Candidate { base: BaseModelSpec; scheme: string; }

function fitCandidate(
    cand: Candidate, guide: History, root: Node, msaCols: ReturnType<typeof BuildMSA>,
    constCol: Int32Array, gammaCats: Integer,
): { logL: Real; k: Integer; params: Record<string, Real> } {
    const hasGamma = cand.scheme.includes('+G');
    const hasInv = cand.scheme.includes('+I');

    // Assemble the full free-parameter list: base params + shared tree-scale
    // (always) + α (+Γ) + p_inv (+I).
    const free: FreeParam[] = [...cand.base.params];
    free.push({ name: 'treeScale', kind: 'logpos', init: 1, lo: 0.02, hi: 50 });
    if (hasGamma) free.push({ name: 'gammaAlpha', kind: 'logpos', init: 1, lo: 0.02, hi: 50 });
    if (hasInv) free.push({ name: 'pInv', kind: 'unit', init: 0.2, lo: 0, hi: 0.95 });

    const vals: Record<string, Real> = {};
    for (const pp of free) vals[pp.name] = pp.init;

    const evalLL = (v: Record<string, Real>): Real => {
        const Q = cand.base.buildQ(v);
        return mixtureLogL(guide, root, msaCols, constCol, Q, v.treeScale,
            hasGamma ? v.gammaAlpha : undefined, hasInv ? v.pInv : 0, gammaCats);
    };

    // Coordinate-descent with a golden-section line search per coordinate.
    // Golden-section shrinks the bracket by 0.618 per step; 16 steps ⇒ ~6e-4 of
    // the (log-space) range, ample for IC-level model discrimination.
    let bestLL = evalLL(vals);
    const maxSweeps = 6;
    for (let sweep = 0; sweep < maxSweeps; sweep++) {
        let improved = 0;
        for (const pp of free) {
            const [tlo, thi] = paramBounds(pp);
            const line = (t: Real): Real => {
                const trial = { ...vals, [pp.name]: paramFromT(pp, t) };
                return -evalLL(trial);   // minimise −logL
            };
            const res = goldenMin(line, tlo, thi, 16);
            const newLL = -res.f;
            if (newLL > bestLL + 1e-4) {
                vals[pp.name] = paramFromT(pp, res.t);
                bestLL = newLL;
                improved++;
            }
        }
        if (improved === 0) break;
    }

    // k = counted substitution params + rate-scheme params (treeScale NOT counted).
    let k = cand.base.kSubst;
    if (hasGamma) k += 1;
    if (hasInv) k += 1;

    const reported: Record<string, Real> = {};
    for (const pp of cand.base.params) reported[pp.name] = vals[pp.name];
    reported.treeScale = vals.treeScale;
    if (hasGamma) reported.gammaAlpha = vals.gammaAlpha;
    if (hasInv) reported.pInv = vals.pInv;

    return { logL: bestLL, k, params: reported };
}

// ============================================================================
// Information criteria
// ============================================================================

export function computeIC(ic: InformationCriterion, logL: Real, k: Integer, n: Integer): Real {
    const aic = 2 * k - 2 * logL;
    switch (ic) {
        case 'aic': return aic;
        case 'aicc': {
            const denom = n - k - 1;
            return denom > 0 ? aic + (2 * k * (k + 1)) / denom : aic;
        }
        case 'bic': return k * Util.log(n) - 2 * logL;
    }
}

// ============================================================================
// Top-level sweep
// ============================================================================

const DEFAULT_SCHEMES = ['', '+G', '+I', '+I+G'];

/** Everything shared by the single-partition and per-partition sweeps: the parsed
 *  alignment, the base-model menu, the shared BioNJ guide tree, the reconstructed
 *  guide MSA columns + the constant-column table.  Building this ONCE and running
 *  {@link runSweep} over column subsets guarantees the per-partition path is a
 *  strict superset of the single-partition path (bit-identical when the whole
 *  alignment is one partition). */
interface SweepPrep {
    parsed: ParsedAlignment;
    baseSpecs: BaseModelSpec[];
    guide: History;
    root: Node;
    msaCols: ReturnType<typeof BuildMSA>;
    constCol: Int32Array;
    schemes: string[];
    gammaCats: Integer;
    ic: InformationCriterion;
    seqType: SeqType;
}

function prepareSweep(rows: Map<string, string>, opts: ModelFinderOptions): SweepPrep {
    if (rows.size < 3) {
        throw new Error(`modelFinder: need at least 3 sequences to fit a tree, got ${rows.size}`);
    }
    const ic = opts.ic ?? 'bic';
    const gammaCats = opts.gammaCategories ?? 4;
    const seqType = opts.seqType ?? detectSeqType(rows);
    const schemes = opts.rateSchemes ?? DEFAULT_SCHEMES;

    // Protein alphabet (lowercase PAML order) taken from LG.
    const proteinAlphabet = seqType === 'amino-acid'
        ? denseRateMatrixFromJSON(buildBuiltInMatrix('lg')).getAlphabetMapping().observedAlph
        : DNA_ALPHABET;

    const parsed = parseAlignment(rows, seqType, proteinAlphabet);

    // Base-model menu (+ reference Q for the shared guide tree).
    let baseSpecs: BaseModelSpec[];
    let refQ: DenseRateMatrix;
    if (seqType === 'nucleotide') {
        const models = opts.models ?? NUC_MENU;
        baseSpecs = nucBaseSpecs(parsed, models);
        refQ = buildNucleotideRateMatrix(1, [0.25, 0.25, 0.25, 0.25], DNA_ALPHABET, true);
    } else {
        const models = opts.models ?? PROTEIN_MENU.map(m => PROTEIN_DISPLAY[m]);
        baseSpecs = proteinBaseSpecs(models);
        refQ = denseRateMatrixFromJSON(buildBuiltInMatrix('lg'));
    }
    if (baseSpecs.length === 0) {
        throw new Error(`modelFinder: no base models selected for a ${seqType} alignment (check --models).`);
    }

    const guide = buildGuideTree(parsed, refQ);
    const root = guideRoot(guide.tree);
    const msaCols = BuildMSA(guide);
    const constCol = constantColumnTable(guide, msaCols, parsed.names.length);

    return { parsed, baseSpecs, guide, root, msaCols, constCol, schemes, gammaCats, ic, seqType };
}

/** Fit + rank the full model menu over a subset of guide-MSA `cols` (parallel to
 *  `constCol`).  `n = cols.length` is the sample size used in AICc/BIC.  Summation
 *  order is `cols`' order, so passing the whole guide MSA reproduces the plain
 *  {@link modelFinder} sweep bit-for-bit. */
function runSweep(
    prep: SweepPrep, cols: ReturnType<typeof BuildMSA>, constCol: Int32Array, nTaxa: Integer,
): ModelFinderResult {
    const { guide, root, baseSpecs, schemes, gammaCats, ic, seqType } = prep;
    const n = cols.length;
    const fits: ModelFit[] = [];
    for (const base of baseSpecs) {
        for (const scheme of schemes) {
            const { logL, k, params } = fitCandidate({ base, scheme }, guide, root, cols, constCol, gammaCats);
            const icVal = computeIC(ic, logL, k, n);
            fits.push({
                name: base.name + scheme, baseModel: base.name, rateScheme: scheme,
                logL, k, ic: icVal, deltaIC: 0, params,
            });
        }
    }
    fits.sort((a, b) => a.ic - b.ic);
    const best = fits[0];
    for (const f of fits) f.deltaIC = f.ic - best.ic;
    return { ranked: fits, best, ic, n, seqType, nTaxa };
}

export function modelFinder(rows: Map<string, string>, opts: ModelFinderOptions = {}): ModelFinderResult {
    const prep = prepareSweep(rows, opts);
    return runSweep(prep, prep.msaCols, prep.constCol, prep.parsed.names.length);
}

// ============================================================================
// F2.7 per-partition model selection (unblocked by F2.6 partition parser)
// ============================================================================

/** Map one reconstructed guide-MSA column back to its INPUT alignment column: any
 *  leaf residue present in the column carries its input-column index via the leaf's
 *  `colAssignments`, and all homologous leaves in a fixed alignment share it.  Leaves
 *  are nodes `0..nTaxa−1` (BioNJ-built history convention). */
function msaColInputColumn(col: ReturnType<typeof BuildMSA>[number], nTaxa: Integer, colAssignments: Integer[][]): Integer {
    for (const [node, pos] of col) {
        const si = node as number;
        if (si < nTaxa) return colAssignments[si][pos];
    }
    throw new Error('msaColInputColumn: guide-MSA column has no leaf residue (cannot assign a partition)');
}

/** One partition category's independent sweep result. */
export interface PartitionFit {
    /** Category display name (from the partition parser). */
    name: string;
    /** Number of guide-MSA columns (sites) in this partition. */
    nSites: Integer;
    /** The independent ModelFinder sweep over this partition's columns. */
    result: ModelFinderResult;
}

export interface PartitionModelFinderResult {
    /** One entry per (non-empty) partition category, in category-index order. */
    partitions: PartitionFit[];
    ic: InformationCriterion;
    seqType: SeqType;
    nTaxa: Integer;
    /** Σ per-partition best log-likelihood. */
    combinedLogL: Real;
    /** Σ per-partition best k (free parameters). */
    combinedK: Integer;
    /** Σ per-partition best IC (the combined-model score). */
    combinedIC: Real;
    /** Σ per-partition nSites (total sites covered, ≤ guide-MSA columns). */
    nTotalSites: Integer;
}

/**
 * Per-partition ModelFinder selection.  The user supplies a partition SPEC (F2.6's
 * {@link parsePartition}: `"codon"` or explicit ranges); each partition category's
 * columns are selected out of ONE shared BioNJ guide tree + guide MSA, and the FULL
 * model menu is fit + ranked INDEPENDENTLY on that category (à la IQ-TREE, which does
 * per-partition model selection on a shared tree).  The combined score sums the
 * per-partition best ICs (k = Σ per-partition params).
 *
 * Guide-tree choice: ONE shared BioNJ tree over all columns (the pragmatic default;
 * IQ-TREE partition-model selection likewise shares the tree).  A per-partition guide
 * tree is a NAMED deferral.  Base frequencies are also whole-alignment empirical
 * (shared, like the tree) — per-partition empirical frequencies are a named deferral.
 *
 * Reduction: a SINGLE partition covering the whole alignment reproduces
 * {@link modelFinder} bit-for-bit (same guide, same `msaCols` in the same order).
 */
export function modelFinderPartitioned(
    rows: Map<string, string>, partitionSpec: string, opts: ModelFinderOptions = {},
): PartitionModelFinderResult {
    const prep = prepareSweep(rows, opts);
    const { parsed, msaCols, constCol } = prep;
    const nTaxa = parsed.names.length;

    // Parse the partition over the INPUT alignment width, then assign every
    // reconstructed guide-MSA column to a category via its input column.
    const partition = parsePartition(partitionSpec, parsed.nCols);
    const K = partition.names.length;
    const colCat = new Int32Array(msaCols.length);
    for (let c = 0; c < msaCols.length; c++) {
        const inputCol = msaColInputColumn(msaCols[c], nTaxa, parsed.colAssignments);
        colCat[c] = partition.labels[inputCol];
    }

    // Group guide-MSA column indices by category (preserving order ⇒ bit-identical
    // summation for the whole-alignment single-partition reduction).
    const idxByCat: Integer[][] = Array.from({ length: K }, () => []);
    for (let c = 0; c < msaCols.length; c++) idxByCat[colCat[c]].push(c);

    const partitions: PartitionFit[] = [];
    let combinedLogL = 0, combinedK = 0, combinedIC = 0, nTotalSites = 0;
    for (let k = 0; k < K; k++) {
        const idx = idxByCat[k];
        if (idx.length === 0) continue;   // category with no reconstructed columns (all-gap input) → skip
        const cols = idx.map(c => msaCols[c]);
        const catConstCol = new Int32Array(idx.length);
        idx.forEach((c, j) => { catConstCol[j] = constCol[c]; });
        const result = runSweep(prep, cols, catConstCol, nTaxa);
        partitions.push({ name: partition.names[k], nSites: cols.length, result });
        combinedLogL += result.best.logL;
        combinedK += result.best.k;
        combinedIC += result.best.ic;
        nTotalSites += cols.length;
    }
    if (partitions.length === 0) {
        throw new Error('modelFinderPartitioned: no partition category has any reconstructed columns');
    }

    return {
        partitions, ic: prep.ic, seqType: prep.seqType, nTaxa,
        combinedLogL, combinedK, combinedIC, nTotalSites,
    };
}

/** Render a ranked ModelFinder table as a plain-text report. */
export function renderModelFinderTable(res: ModelFinderResult): string {
    const icName = res.ic.toUpperCase();
    const lines: string[] = [];
    lines.push(`ModelFinder sweep — ${res.nTaxa} ${res.seqType} sequences, ${res.n} sites; ranked by ${icName}`);
    lines.push('');
    const header = ['rank', 'model', 'k', 'lnL', icName, `d${icName}`];
    lines.push(header.join('\t'));
    res.ranked.forEach((f, i) => {
        lines.push([
            String(i + 1), f.name, String(f.k),
            f.logL.toFixed(3), f.ic.toFixed(3), f.deltaIC.toFixed(3),
        ].join('\t'));
    });
    lines.push('');
    lines.push(`Best model: ${res.best.name}  (${icName} = ${res.best.ic.toFixed(3)}, lnL = ${res.best.logL.toFixed(3)}, k = ${res.best.k})`);
    return lines.join('\n') + '\n';
}

/** Emit the winning model as a `-m` / model-JSON hint the user can feed to a run.
 *  For a parametric model with fitted params, this is a short descriptor string
 *  (the run's own model flags realise it); for a protein matrix it names the
 *  built-in matrix.  Returned as a compact JSON object for machine use. */
export function winnerModelHint(res: ModelFinderResult): Record<string, unknown> {
    const b = res.best;
    return {
        model: b.name,
        baseModel: b.baseModel,
        rateScheme: b.rateScheme,
        seqType: res.seqType,
        params: b.params,
        note: 'Fitted on a fixed BioNJ guide tree; re-optimise under joint tree+alignment MCMC for final inference.',
    };
}

// ============================================================================
// Per-partition rendering + emit
// ============================================================================

/** Render a per-partition ModelFinder result: one ranked table + winner per
 *  partition, plus the combined-model score line. */
export function renderPartitionedModelFinder(res: PartitionModelFinderResult): string {
    const icName = res.ic.toUpperCase();
    const lines: string[] = [];
    lines.push(`Per-partition ModelFinder sweep — ${res.nTaxa} ${res.seqType} sequences, `
        + `${res.partitions.length} partition(s), ${res.nTotalSites} sites total; ranked by ${icName}`);
    for (const part of res.partitions) {
        lines.push('');
        lines.push(`── Partition '${part.name}' (${part.nSites} sites) ──`);
        lines.push(['rank', 'model', 'k', 'lnL', icName, `d${icName}`].join('\t'));
        part.result.ranked.forEach((f, i) => {
            lines.push([
                String(i + 1), f.name, String(f.k),
                f.logL.toFixed(3), f.ic.toFixed(3), f.deltaIC.toFixed(3),
            ].join('\t'));
        });
        const b = part.result.best;
        lines.push(`Best for '${part.name}': ${b.name}  (${icName} = ${b.ic.toFixed(3)}, lnL = ${b.logL.toFixed(3)}, k = ${b.k})`);
    }
    lines.push('');
    lines.push(`Combined model: ${res.partitions.map(p => `${p.name}=${p.result.best.name}`).join(', ')}`);
    lines.push(`Combined ${icName} = ${res.combinedIC.toFixed(3)}  (Σk = ${res.combinedK}, ΣlnL = ${res.combinedLogL.toFixed(3)})`);
    return lines.join('\n') + '\n';
}

/** Emit the per-partition winners as a JSON hint: a `partitions` array of
 *  per-category winner descriptors + the combined score. */
export function partitionedWinnerModelHint(res: PartitionModelFinderResult): Record<string, unknown> {
    return {
        seqType: res.seqType,
        ic: res.ic,
        partitions: res.partitions.map(p => ({
            partition: p.name,
            nSites: p.nSites,
            ...winnerModelHint(p.result),
        })),
        combined: { ic: res.combinedIC, k: res.combinedK, logL: res.combinedLogL, nSites: res.nTotalSites },
        note: 'Per-partition selection on a fixed shared BioNJ guide tree; re-optimise under joint tree+alignment MCMC for final inference.',
    };
}
