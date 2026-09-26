/**
 * warm-init-input.ts — shared, kernel-safe tree-less-input → {@link History} warm-init.
 *
 * When a user supplies aligned sequences WITHOUT a tree (an aligned FASTA, or a Stockholm alignment
 * with no `#=GF NH` line), a BioNJ starting tree is built from the alignment-implied ML distances via
 * the SAME distances → BioNJ → Fitch code the CLI warm-start (`evolmoves init`) uses
 * ({@link bionjHistoryFromAlignedMSA}).  This module lifts that logic out of the browser data-entry
 * layer (`web/src/data-input.ts`) so BOTH the browser AND the CLI `mcmc` command share one
 * implementation with zero divergence.
 *
 * Pure + fs-free + WASM-free + web/react-free: it imports only string-in parsers, the pure kernel
 * data-structure modules, and the fs-free BioNJ warm-init layer — so it runs in the browser AND under
 * Node, and unit-tests directly under jest.  STRING IN ONLY (no file reads); the caller reads the file.
 */
import { parseAlphabet, ALPHABET_PRESETS, indexOfResidue, tokenizeFixedWidth, type Alphabet } from '../sequence';
import { isGapToken } from '../gap-config';
import { codonAlphabet } from '../substmodels/codon';
import { alphabetKind, autoPickProposalModel } from '../proposal-models';
import { bionjHistoryFromAlignedMSA } from '../fsa/bionj-history';
import type { History } from '../history';
import { classifyResidues } from '../alphabet-detect';
import { assertNewickSafeTaxonNames } from './taxon-names';

export type DataFormat = 'stockholm' | 'fasta' | 'newick' | 'unknown';

/**
 * Sniff the format of input text:
 *   - `stockholm` iff it starts with `# STOCKHOLM` (case-insensitive, after trim);
 *   - `fasta` iff the first non-blank character is `>`;
 *   - `newick` iff it starts with `(` and ends with `;`;
 *   - `unknown` otherwise.
 */
export function detectFormat(text: string): DataFormat {
    const t = text.trim();
    if (t.length === 0) return 'unknown';
    if (/^#\s*stockholm/i.test(t)) return 'stockholm';
    if (t[0] === '>') return 'fasta';
    if (t[0] === '(' && t.endsWith(';')) return 'newick';
    return 'unknown';
}

/** A line that is (only) a Newick tree — `(...)…;` after trimming, on its own line. */
const NEWICK_LINE = /^\s*\(.*\)\s*;\s*$/;

/**
 * Split a single combined paste — an aligned FASTA with its tree pasted in as one or more Newick
 * lines — into the FASTA body and the tree, so both can be supplied in ONE file.
 *
 * Only FASTA-shaped input (it has a `>` header line) is treated as combinable; any line that is a bare
 * Newick tree (`^\s*\(.*\)\s*;\s*$`) is pulled out as `newick`, the rest is the `fasta`.  A pure FASTA
 * (no such line) returns `{ fasta: text }` with `newick` undefined; Stockholm and a bare Newick tree are
 * returned untouched (no `>` header ⇒ not combinable) so their existing dispatch is byte-identical.
 */
export function splitCombinedFastaNewick(text: string): { fasta: string; newick?: string } {
    if (!/^\s*>/m.test(text)) return { fasta: text };   // not FASTA-shaped — leave Stockholm / bare Newick alone
    const treeLines: string[] = [];
    const fastaLines: string[] = [];
    for (const line of text.split(/\r?\n/)) {
        if (NEWICK_LINE.test(line)) treeLines.push(line.trim());
        else fastaLines.push(line);
    }
    if (treeLines.length === 0) return { fasta: text };
    return { fasta: fastaLines.join('\n'), newick: treeLines.join('\n') };
}

/** True iff a Stockholm body carries an embedded `#=GF NH` Newick tree (the parseStockholm path);
 *  otherwise the tree is optional and a BioNJ starting tree is built. */
export function stockholmHasTree(text: string): boolean {
    return text.split(/\r?\n/).some((line) => /^#=GF\s+NH/.test(line));
}

/** Collect the uppercase residue letters (A–Z) from the sequence rows of `text`, skipping format
 *  markup (FASTA `>` headers; Stockholm `#`/`//` lines and the leading name column) and gaps. */
function residueLetters(text: string, format: DataFormat): string[] {
    const chars: string[] = [];
    for (const raw of text.split(/\r?\n/)) {
        const line = raw.trim();
        if (line.length === 0) continue;
        let seqPart: string;
        if (format === 'fasta') {
            if (line.startsWith('>')) continue;
            seqPart = line;
        } else if (format === 'stockholm') {
            if (line.startsWith('#') || line.startsWith('//')) continue;
            const m = line.match(/^\S+\s+(\S+)/);   // "name  residues"
            if (!m) continue;
            seqPart = m[1];
        } else {
            continue;
        }
        for (const c of seqPart.toUpperCase()) if (c >= 'A' && c <= 'Z') chars.push(c);
    }
    return chars;
}

/**
 * Auto-detect a reasonable alphabet (DNA / RNA / protein) from the sequence characters, via the
 * shared {@link classifyResidues} rule (`ts/alphabet-detect.ts`): nucleotide iff every residue is
 * `ACGTU` or an IUPAC nucleotide ambiguity code AND ≥75% are `ACGTUN`; `U` without `T` ⇒ RNA.
 * Anything else — and an empty residue set — falls back to protein.
 */
export function detectAlphabet(text: string, format: DataFormat): Alphabet {
    const kind = classifyResidues(residueLetters(text, format));
    if (kind === 'dna') return parseAlphabet(ALPHABET_PRESETS.dna);
    if (kind === 'rna') return parseAlphabet(ALPHABET_PRESETS.rna);
    return parseAlphabet(ALPHABET_PRESETS.protein);
}

/**
 * Resolve an alphabet SPEC to a concrete token {@link Alphabet}: the `'auto'` sentinel (or an empty
 * spec) auto-detects from `text`; a preset name (`dna`/`rna`/`protein`) expands via
 * {@link ALPHABET_PRESETS}; `codon` uses the 61-codon sense alphabet; anything else is parsed as a raw
 * {@link parseAlphabet} string (single characters, or a comma-separated token list).
 */
export function resolveAlphabet(spec: string, text: string, format: DataFormat): Alphabet {
    const s = spec.trim();
    if (s === '' || s === 'auto') return detectAlphabet(text, format);
    if (s === 'codon') return codonAlphabet();
    if (Object.prototype.hasOwnProperty.call(ALPHABET_PRESETS, s)) return parseAlphabet(ALPHABET_PRESETS[s]);
    return parseAlphabet(s);
}

/** A per-column row splitter for multi-character-token (codon) alphabets.  Fixed-width tokens (all
 *  codons are 3 chars, gaps written as `---`) are split into equal chunks; single-char alphabets return
 *  `undefined` so the default (one character per column) applies and their path stays byte-identical. */
export function tokenizerFor(alphabet: Alphabet): ((row: string) => string[]) | undefined {
    const widths = new Set(alphabet.map((t) => t.length));
    if (widths.size !== 1) return undefined;       // single-char, or variable-width: default splitter
    const w = [...widths][0];
    if (w === 1) return undefined;                 // single-char: default one-char-per-column (byte-identical)
    // Width-N (N≥2): the general fixed-width column tokenizer — same '***'/'*'
    // placeholder pass-through, dangling-column + mixed gap/non-gap errors as the
    // codon path (they share `tokenizeFixedWidth`).
    return (row: string) => tokenizeFixedWidth(row, w);
}

/** An aligned input reduced to the warm-init BioNJ inputs: leaf index-sequences (`sequences[i]`), the
 *  per-residue column index (`colAssignments[i][k]`), the alignment width, and the leaf names — the exact
 *  shape {@link bionjHistoryFromAlignedMSA} + `distancesFromMSA` consume. */
export interface AlignedInputMSA {
    sequences: number[][];
    colAssignments: number[][];
    nCols: number;
    names: string[];
}

// The warm-init encoder treats an all-gap token as "no residue", matching the
// CLI's pre-aligned encode.  `isGapToken` routes through the central gap-config
// (gap-config.ts) so both paths honour the same (reconfigurable) gap-char set.

/**
 * Extract ordered `{ name, row }` alignment rows from an aligned FASTA or a (tree-less) Stockholm body —
 * the parser-free counterparts of `parseFasta` / the Stockholm row scan in `parseStockholm`.  Rows
 * sharing a name are concatenated (interleaved Stockholm blocks); order follows first appearance.
 */
export function alignmentRows(text: string, format: DataFormat): { name: string; row: string }[] {
    const order: string[] = [];
    const rowByName = new Map<string, string>();
    const append = (name: string, seq: string) => {
        if (!rowByName.has(name)) order.push(name);
        rowByName.set(name, (rowByName.get(name) ?? '') + seq);
    };
    if (format === 'fasta') {
        let cur = '';
        for (const raw of text.split(/\r?\n/)) {
            const line = raw.trim();
            if (line.length === 0) continue;
            if (line.startsWith('>')) cur = line.slice(1).trim().split(/\s+/)[0];
            else if (cur) append(cur, line);
        }
    } else { // stockholm
        for (const raw of text.split(/\r?\n/)) {
            if (/^\s*#/.test(raw) || /^\s*$/.test(raw) || raw.startsWith('//')) continue;
            const m = raw.match(/^(\S+)\s+(\S+)/);   // "name  residues"
            if (m) append(m[1], m[2]);
        }
    }
    return order.map((name) => ({ name, row: rowByName.get(name)! }));
}

/**
 * Reduce aligned `{ name, row }` rows to {@link AlignedInputMSA} for the warm-init BioNJ path.  Each row is
 * split into per-column tokens (single-char by default, whole-codon via {@link tokenizerFor}) and encoded
 * exactly as the CLI's pre-aligned `encodeWithGaps` does: a gap token contributes no residue, a residue
 * token is looked up (case-insensitively) in the alphabet and records its column in `colAssignments`.
 *
 * Returns `undefined` when the input is NOT a usable alignment: fewer than 2 sequences, or unequal row
 * widths (genuinely unaligned — that needs the FSA annealing step).  Throws (caught by the caller) on an
 * out-of-alphabet residue, or on a taxon identifier containing Newick syntax characters.
 */
export function alignedInputToMSA(text: string, format: DataFormat, alphabet: Alphabet): AlignedInputMSA | undefined {
    const rows = alignmentRows(text, format);
    assertNewickSafeTaxonNames(rows.map((r) => r.name));   // names go into the BioNJ Newick tree
    if (rows.length < 2) return undefined;
    const tokenize = tokenizerFor(alphabet) ?? ((row: string) => [...row]);
    const tokenRows = rows.map((r) => tokenize(r.row));
    const width = tokenRows[0].length;
    if (!tokenRows.every((t) => t.length === width) || width === 0) return undefined;   // unaligned / empty
    const sequences: number[][] = [];
    const colAssignments: number[][] = [];
    for (let i = 0; i < tokenRows.length; i++) {
        const residues: number[] = [];
        const colMap: number[] = [];
        for (let col = 0; col < width; col++) {
            const tok = tokenRows[i][col];
            if (isGapToken(tok)) continue;
            const idx = indexOfResidue(alphabet, tok);
            if (idx < 0) throw new Error(`Symbol '${tok}' (row ${rows[i].name}) is not in the ${alphabet.length}-token alphabet`);
            residues.push(idx);
            colMap.push(col);
        }
        sequences.push(residues);
        colAssignments.push(colMap);
    }
    return { sequences, colAssignments, nCols: width, names: rows.map((r) => r.name) };
}

/** TKF92 indel + substitution model params the BioNJ distance step reads (the subset of
 *  `bionjHistoryFromAlignedMSA`'s input that is model-specific, not alignment-derived). */
export interface WarmInitModelParams {
    lambda: number;
    mu: number;
    r: number;
    Qsub: number[][];
    pi: number[];
}

/**
 * Derive the warm-init model parameters `{ lambda, mu, r, Qsub, pi }` from an alphabet WITHOUT a model
 * file, mirroring the CLI's no-`-m` pre-aligned path (`buildModellessParams` + the `FSAModelParams`
 * derivation in `ts/cli/evolmoves.ts`): a built-in proposal model auto-picked by alphabet kind (HKY85 for
 * DNA/RNA, LG08 for protein, GY94 for codon, GTR for a custom set) with a uniform equilibrium, reduced to
 * a single representative dense `Q` + `π` via `getRepresentativeDense()`, plus the CLI's default TKF92
 * indel rates.  The distances step reads all five; the resulting BioNJ tree matches the CLI's.
 */
export function warmInitModelParams(alphabet: Alphabet): WarmInitModelParams {
    const kind = alphabetKind(alphabet);
    const model = autoPickProposalModel(kind);
    if (!model) throw new Error(`No built-in substitution model for this alphabet (kind '${kind}'); supply a tree.`);
    const uniform = new Array(alphabet.length).fill(1 / alphabet.length);
    const reprQ = model.buildProposalQ({ alphabet, observedFreqs: uniform }).getRepresentativeDense();
    const A = reprQ.getSize();
    const qMat = reprQ.getMatrix();
    const Qsub: number[][] = Array.from({ length: A }, (_, i) =>
        Array.from({ length: A }, (_, j) => qMat.get([i, j]) as number));
    const pi = reprQ.getEqmProbs();
    return { lambda: 0.01, mu: 0.011, r: 0.5, Qsub, pi };   // CLI default indel rates (buildModellessParams)
}

/**
 * Build a warm-init BioNJ starting-tree {@link History} from a tree-less aligned input (an aligned FASTA
 * body or a `#=GF NH`-free Stockholm body).  This is the one shared implementation both the browser
 * data-entry layer and the CLI `mcmc` command call.
 *
 * `model` supplies the TKF92 indel + substitution params the BioNJ distance step reads: pass the run's
 * already-loaded model params (the CLI's `-m`/`--alphabet` model) for a tree that matches the sampler's
 * model; omit it to auto-derive them from the alphabet via {@link warmInitModelParams} (the no-model
 * browser default).
 *
 * Returns `{ needs: 'tree' }` when the input is NOT a usable alignment (fewer than 2 sequences, or
 * unequal row widths ⇒ genuinely unaligned — that needs the FSA annealing step of `evolmoves init`).
 * Throws (for the caller to surface) on an out-of-alphabet residue.
 */
export function historyFromTreelessInput(
    text: string, format: DataFormat, alphabet: Alphabet, model?: WarmInitModelParams,
): { history: History } | { needs: 'tree' } {
    const enc = alignedInputToMSA(text, format, alphabet);
    if (!enc) return { needs: 'tree' };
    const mp = model ?? warmInitModelParams(alphabet);
    const history = bionjHistoryFromAlignedMSA({ ...enc, ...mp });
    return { history };
}
