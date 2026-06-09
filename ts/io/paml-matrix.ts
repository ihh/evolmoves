/**
 * PAML-format protein-matrix parser and helpers.
 *
 * Reads the canonical PAML `.dat` shape used by every empirical
 * amino-acid model that the field shares (Dayhoff, JTT, WAG, LG,
 * mtREV, etc.).  The file format is, in order:
 *
 *   1. A 20×20 strictly-lower-triangular symmetric exchangeability
 *      matrix S, given as 19 rows of increasing length: row k has
 *      k entries (1, 2, …, 19).  Whitespace is irrelevant within a row.
 *   2. A 20-element equilibrium frequency vector π.
 *   3. (Optional) trailing prose with amino-acid labels.
 *
 * PAML's amino-acid ordering is the IUPAC three-letter order:
 *     A R N D C Q E G H I L K M F P S T W Y V       (this module's `PAML_ORDER`)
 *
 * The instantaneous rate matrix is built by Q_ij = S_ij · π_j (i ≠ j)
 * with Q_ii set so each row sums to zero.  The result is mean-rate
 * normalised so Σ π_i · (−Q_ii) = 1, which is the convention used by
 * the existing `lg.json` fixture and matches PAML / RAxML output.
 *
 * The downstream JSON shape (consumed by `denseRateMatrixFromJSON` in
 * `submat.ts`) is:
 *   {
 *     "alphabet": "arndcqeghilkmfpstwyv",  // lowercase, ARNDC… ordering
 *     "rootprob": { "a": …, "r": …, … },
 *     "subrate":  { "a": { "r": Q_ar, "n": Q_an, … }, … }
 *   }
 *
 * Citations for the matrix values shipped via {@link buildBuiltInMatrix}
 * live in the matrix-specific exporter modules.  This module is purely
 * format-aware and citation-free.
 */

export const PAML_ORDER = ['A', 'R', 'N', 'D', 'C', 'Q', 'E', 'G', 'H', 'I',
    'L', 'K', 'M', 'F', 'P', 'S', 'T', 'W', 'Y', 'V'];

export interface PamlMatrixJSON {
    alphabet: string;
    wildcard: string;
    insrate: number;
    delrate: number;
    insextprob: number;
    delextprob: number;
    rootprob: Record<string, number>;
    subrate: Record<string, Record<string, number>>;
}

/** Parse a PAML `.dat`-format protein matrix text.  Returns the
 *  symmetric exchangeability matrix `S` (20×20, with diagonal = 0)
 *  and the equilibrium frequency vector `pi` (length 20). */
export function parsePAML(text: string): { S: number[][]; pi: number[] } {
    // Strip trailing prose (everything after the first "//" or the
    // amino-acid header line).
    const noComments = text
        .replace(/\/\/[^\n]*/g, '')
        .split('\n')
        .filter(l => {
            const t = l.trim();
            if (t.length === 0) return true;
            // Drop trailing label lines (3-letter or 1-letter amino acid lists)
            const tokens = t.split(/\s+/);
            const isAALabels = tokens.length === 20
                && tokens.every(tok => /^[A-Z][A-Z][a-z]?$|^[A-Z]$/.test(tok));
            return !isAALabels;
        })
        .join(' ');
    const nums = noComments.split(/\s+/).filter(s => s.length > 0).map(Number);
    if (nums.some(n => Number.isNaN(n))) {
        const idx = nums.findIndex(n => Number.isNaN(n));
        throw new Error(`parsePAML: non-numeric token at flat index ${idx}`);
    }
    // First 190 numbers = strict lower triangle of S (rows 1..19, lengths 1..19).
    const S: number[][] = Array.from({ length: 20 }, () => new Array(20).fill(0));
    let k = 0;
    for (let row = 1; row < 20; row++) {
        for (let col = 0; col < row; col++) {
            const v = nums[k++];
            S[row][col] = v;
            S[col][row] = v;
        }
    }
    // Next 20 numbers = π.
    const pi = nums.slice(k, k + 20);
    if (pi.length !== 20) {
        throw new Error(`parsePAML: expected 20 frequencies after 190 S values; got ${pi.length}`);
    }
    return { S, pi };
}

/** Build Q = S · diag(π) with row-sums forced to zero, then mean-rate
 *  normalise so that the unit-time expected substitution rate is 1
 *  (= Σ π_i · (−Q_ii)).  Returns the normalised Q. */
export function buildQ(S: number[][], pi: number[]): number[][] {
    const Q: number[][] = Array.from({ length: 20 }, () => new Array(20).fill(0));
    for (let i = 0; i < 20; i++) {
        let rowSum = 0;
        for (let j = 0; j < 20; j++) {
            if (i === j) continue;
            const v = S[i][j] * pi[j];
            Q[i][j] = v;
            rowSum += v;
        }
        Q[i][i] = -rowSum;
    }
    // Mean-rate normalisation.
    let meanRate = 0;
    for (let i = 0; i < 20; i++) meanRate += pi[i] * (-Q[i][i]);
    if (meanRate <= 0) throw new Error('buildQ: non-positive mean rate');
    for (let i = 0; i < 20; i++) {
        for (let j = 0; j < 20; j++) Q[i][j] /= meanRate;
    }
    return Q;
}

/** Convert a parsed PAML matrix + π into the JSON shape consumed by
 *  `denseRateMatrixFromJSON` in `ts/submat.ts`. */
export function pamlToJSON(
    S: number[][], pi: number[], opts?: {
        wildcard?: string;
        insrate?: number; delrate?: number;
        insextprob?: number; delextprob?: number;
    },
): PamlMatrixJSON {
    const Q = buildQ(S, pi);
    const alphabetLower = PAML_ORDER.map(c => c.toLowerCase()).join('');
    const rootprob: Record<string, number> = {};
    for (let i = 0; i < 20; i++) rootprob[PAML_ORDER[i].toLowerCase()] = pi[i];
    const subrate: Record<string, Record<string, number>> = {};
    for (let i = 0; i < 20; i++) {
        const row: Record<string, number> = {};
        for (let j = 0; j < 20; j++) {
            if (i === j) continue;
            row[PAML_ORDER[j].toLowerCase()] = Q[i][j];
        }
        subrate[PAML_ORDER[i].toLowerCase()] = row;
    }
    return {
        alphabet: alphabetLower,
        wildcard: opts?.wildcard ?? 'x',
        insrate: opts?.insrate ?? 0.01,
        delrate: opts?.delrate ?? 0.01,
        insextprob: opts?.insextprob ?? 0.66,
        delextprob: opts?.delextprob ?? 0.66,
        rootprob, subrate,
    };
}
