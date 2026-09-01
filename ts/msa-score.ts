/**
 * msa-score.ts
 *
 * Accuracy scoring of an estimated multiple sequence alignment against a
 * reference alignment: the BAliBASE / qscore sum-of-pairs (SPS) and
 * total-column (TC / TCS) scores, plus the modeler precision.
 *
 * Definitions (residue-pair and column homology, restricted to the set of
 * taxa common to both alignments).  Identify a residue by `(taxon, k)` where
 * `k` is its 0-based index in the ungapped sequence.  Let `P(A)` be the set of
 * unordered residue pairs placed in the same column of alignment `A` (only
 * residues of common taxa contribute):
 *
 *     SPS  (recall)        = |P(test) ∩ P(ref)| / |P(ref)|
 *     precision (modeler)  = |P(test) ∩ P(ref)| / |P(test)|
 *
 * For columns, identify each column by the SET of `(taxon, k)` cells it
 * contains (common taxa only).  A reference column is "recovered" iff some
 * test column has the identical cell set:
 *
 *     TCS = (recovered reference columns) / (reference columns with ≥1 common cell)
 *
 * These match the conventions of qscore (`Q` = SPS, `TC` = TCS) and FastSP, and
 * the original Thompson et al. (1999) BAliBASE definitions, scored over the
 * full alignment (not restricted to BAliBASE upper-case core blocks).
 *
 * The two alignments must be of the SAME underlying sequences for every common
 * taxon (in BAliBASE the test aligns exactly the reference's sequences); the
 * scorer verifies that the ungapped residue SEQUENCE of each common taxon agrees
 * (length and residues, compared case-insensitively so BAliBASE's lower-cased
 * non-core columns still match) and throws otherwise, because otherwise the
 * residue indices do not correspond and the scores are meaningless.
 */

import { isGapChar as isGapCharCentral } from './gap-config';

/** Characters treated as gaps when reading a gapped alignment row.  Routes
 *  through the central gap-config (gap-config.ts) — the ONE source of truth. */
export function isGapChar(c: string): boolean {
    return isGapCharCentral(c);
}

/** Accuracy of a test MSA against a reference MSA. */
export interface MSAScore {
    /** Sum-of-pairs score: recall over residue-pair homologies, in [0,1]; NaN if the reference has no scorable pairs. */
    sps: number;
    /** Total-column score: fraction of reference columns recovered exactly, in [0,1]; NaN if no scorable columns. */
    tcs: number;
    /** Modeler precision: |P(test)∩P(ref)| / |P(test)|, in [0,1]; NaN if the test has no scorable pairs. */
    precision: number;
    /** |P(ref)|: number of aligned residue pairs in the reference (common taxa). */
    refPairs: number;
    /** |P(test)|: number of aligned residue pairs in the test (common taxa). */
    testPairs: number;
    /** |P(test) ∩ P(ref)|: correctly aligned residue pairs. */
    sharedPairs: number;
    /** Reference columns scored (those with ≥1 common-taxon residue). */
    refCols: number;
    /** Reference columns recovered exactly in the test. */
    matchedCols: number;
    /** Taxa present in both alignments (the ones actually scored). */
    commonTaxa: string[];
    /** Taxa present only in the test alignment (ignored). */
    testOnlyTaxa: string[];
    /** Taxa present only in the reference alignment (ignored). */
    refOnlyTaxa: string[];
}

/**
 * Parse a gapped alignment (FASTA or Stockholm / whitespace `name row`) into a
 * map from taxon name to its gapped row string.  Multi-line FASTA sequences and
 * multi-block Stockholm rows are concatenated.  The FASTA header id is the first
 * whitespace-delimited token after `>`.  Stockholm markup (`#…`), the `//`
 * terminator, and blank lines are skipped.
 */
export function parseGappedMSA(text: string): Map<string, string> {
    const lines = text.split(/\r?\n/);
    const rows = new Map<string, string>();
    if (lines.some(l => l.startsWith('>'))) {
        // FASTA.
        let name = '';
        for (const line of lines) {
            if (line.startsWith('>')) {
                name = line.slice(1).trim().split(/\s+/)[0] ?? '';
                if (name && !rows.has(name)) rows.set(name, '');
            } else if (name && !line.startsWith(';') && !line.startsWith('#')) {
                rows.set(name, rows.get(name)! + line.replace(/\s+/g, ''));
            }
        }
    } else {
        // Stockholm / whitespace-delimited `name row` (one or more blocks).
        for (const line of lines) {
            if (/^\s*$/.test(line) || /^\s*#/.test(line) || /^\s*\/\//.test(line)) continue;
            const m = line.match(/^(\S+)\s+(\S+)\s*$/);
            if (m) rows.set(m[1], (rows.get(m[1]) ?? '') + m[2]);
        }
    }
    return rows;
}

/** Map each 0-based ungapped residue index of a gapped row to its 0-based column. */
function residueColumns(row: string): number[] {
    const out: number[] = [];
    for (let c = 0; c < row.length; c++) {
        if (!isGapChar(row[c])) out.push(c);
    }
    return out;
}

/** The non-gap residue characters of a gapped row, in order. */
function residueChars(row: string): string[] {
    const out: string[] = [];
    for (let c = 0; c < row.length; c++) {
        if (!isGapChar(row[c])) out.push(row[c]);
    }
    return out;
}

/**
 * Whether a residue character marks a BAliBASE *core block* — by the BAliBASE
 * convention, reliable core-block columns are upper-case and unreliable
 * (non-core) columns are lower-case.  Used by the `coreBlocksOnly` scoring mode.
 */
function isCoreChar(ch: string): boolean {
    return ch >= 'A' && ch <= 'Z';
}

/**
 * Score a test MSA against a reference MSA (SPS, TCS, precision).
 *
 * Both arguments map taxon name → gapped alignment row (e.g. from
 * {@link parseGappedMSA}).  Only taxa present in both are scored; the rest are
 * reported in `testOnlyTaxa` / `refOnlyTaxa`.  Throws if a common taxon has a
 * different number of residues in the two alignments.
 */
export function scoreMSA(
    test: Map<string, string>,
    reference: Map<string, string>,
    opts: { coreBlocksOnly?: boolean } = {},
): MSAScore {
    // When `coreBlocksOnly`, scoring is restricted to BAliBASE core-block
    // residues — those whose REFERENCE character is upper-case.  A residue is
    // identified by (taxon, k), the same underlying residue in test and
    // reference, so the reference's case determines scope for both.
    const coreOnly = !!opts.coreBlocksOnly;

    // Partition taxa into common / test-only / ref-only.
    const commonTaxa: string[] = [];
    const testOnlyTaxa: string[] = [];
    const refOnlyTaxa: string[] = [];
    for (const name of test.keys()) {
        if (reference.has(name)) commonTaxa.push(name);
        else testOnlyTaxa.push(name);
    }
    for (const name of reference.keys()) {
        if (!test.has(name)) refOnlyTaxa.push(name);
    }
    commonTaxa.sort();
    testOnlyTaxa.sort();
    refOnlyTaxa.sort();

    // Per-taxon residue→column maps; verify per-taxon residue counts agree.
    const testCols = new Map<string, number[]>();
    const refCols = new Map<string, number[]>();
    const coreFlag = new Map<string, boolean[]>();   // coreFlag[name][k], only when coreOnly
    for (const name of commonTaxa) {
        const t = residueColumns(test.get(name)!);
        const r = residueColumns(reference.get(name)!);
        if (t.length !== r.length) {
            throw new Error(
                `Taxon "${name}" has ${t.length} residues in the test alignment but ` +
                `${r.length} in the reference; the two alignments must be of the same ` +
                `sequences for residue indices to correspond.`);
        }
        // Equal ungapped LENGTH is not enough: residue index k must denote the SAME residue in
        // both alignments, or every (taxon,k) pair is comparing different biology and the scores
        // are meaningless while still looking perfect.  Compare the ungapped residue strings.
        // Case is IGNORED deliberately — BAliBASE marks non-core columns by lower-casing them,
        // so the same sequence legitimately differs in case between test and reference.
        const tChars = residueChars(test.get(name)!);
        const rChars = residueChars(reference.get(name)!);
        for (let k = 0; k < tChars.length; k++) {
            if (tChars[k].toUpperCase() !== rChars[k].toUpperCase()) {
                throw new Error(
                    `Taxon "${name}" residue ${k + 1} is '${tChars[k]}' in the test alignment but ` +
                    `'${rChars[k]}' in the reference; the two alignments must be of the same ` +
                    `sequences for residue indices to correspond.`);
            }
        }
        testCols.set(name, t);
        refCols.set(name, r);
        if (coreOnly) coreFlag.set(name, residueChars(reference.get(name)!).map(isCoreChar));
    }
    const inScope = (name: string, k: number): boolean =>
        !coreOnly || coreFlag.get(name)![k];

    // --- Residue-pair scores (SPS / precision) ---
    // |P(A)| = sum over columns of C(k,2), k = number of in-scope residues in the column.
    const countColPairs = (cols: Map<string, number[]>): number => {
        const sizes = new Map<number, number>();   // columnIndex -> # in-scope residues
        for (const name of commonTaxa) {
            const arr = cols.get(name)!;
            for (let k = 0; k < arr.length; k++) {
                if (!inScope(name, k)) continue;
                sizes.set(arr[k], (sizes.get(arr[k]) ?? 0) + 1);
            }
        }
        let pairs = 0;
        for (const k of sizes.values()) pairs += (k * (k - 1)) / 2;
        return pairs;
    };
    const refPairs = countColPairs(refCols);
    const testPairs = countColPairs(testCols);

    // |P(test) ∩ P(ref)|: two residues form a shared pair iff they share BOTH a
    // test column and a reference column.  Group residues by (testCol, refCol);
    // every member of a group sits in the same test column, hence belongs to a
    // distinct taxon, so each group of size k contributes C(k,2) shared pairs.
    const jointSizes = new Map<string, number>();
    for (const name of commonTaxa) {
        const t = testCols.get(name)!;
        const r = refCols.get(name)!;
        for (let k = 0; k < t.length; k++) {
            if (!inScope(name, k)) continue;
            const key = `${t[k]},${r[k]}`;
            jointSizes.set(key, (jointSizes.get(key) ?? 0) + 1);
        }
    }
    let sharedPairs = 0;
    for (const k of jointSizes.values()) sharedPairs += (k * (k - 1)) / 2;

    // --- Column score (TCS) ---
    // A column's signature is the sorted set of its in-scope "taxon:index" cells.
    const colSignatures = (cols: Map<string, number[]>): Map<number, string[]> => {
        const buckets = new Map<number, string[]>();   // columnIndex -> ["taxon:idx", ...]
        for (const name of commonTaxa) {
            const arr = cols.get(name)!;
            for (let idx = 0; idx < arr.length; idx++) {
                if (!inScope(name, idx)) continue;
                const col = arr[idx];
                if (!buckets.has(col)) buckets.set(col, []);
                buckets.get(col)!.push(`${name}:${idx}`);
            }
        }
        return buckets;
    };
    const testSigSet = new Set<string>();
    for (const cells of colSignatures(testCols).values()) {
        testSigSet.add(cells.sort().join(';'));
    }
    let refColCount = 0, matchedCols = 0;
    for (const cells of colSignatures(refCols).values()) {
        refColCount++;   // buckets only exist for columns with ≥1 in-scope cell
        if (testSigSet.has(cells.sort().join(';'))) matchedCols++;
    }

    return {
        sps: refPairs > 0 ? sharedPairs / refPairs : NaN,
        tcs: refColCount > 0 ? matchedCols / refColCount : NaN,
        precision: testPairs > 0 ? sharedPairs / testPairs : NaN,
        refPairs,
        testPairs,
        sharedPairs,
        refCols: refColCount,
        matchedCols,
        commonTaxa,
        testOnlyTaxa,
        refOnlyTaxa,
    };
}
