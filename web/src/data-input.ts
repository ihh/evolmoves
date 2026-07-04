/**
 * data-input.ts — client-side parsing of pasted / uploaded sequence data for EvolBrew's direct
 * data-entry flow (EvolBrew execution-plan Phase-1→2 bridge).  Turns the raw text a phylogeneticist
 * pastes — a Stockholm alignment with an embedded tree, or an aligned FASTA plus a separate Newick —
 * into a kernel {@link History}, a small inspection summary, and (via `historyToStockholm` at the
 * panel) a prepared `.stk` file the CLI can run unchanged.
 *
 * Pure + fs-free: it imports only browser-safe kernel modules (the string-in parsers), so it runs in
 * the browser AND unit-tests directly under jest.
 *
 * SCOPE (Increment 1) — aligned data that carries or is given a tree, the common tractable case:
 *   - Stockholm with an embedded `#=GF NH` tree               → parseStockholm.
 *   - aligned FASTA + a separate Newick tree                  → parseNewickAndFasta.
 * Unaligned / tree-less input is deliberately NOT parsed here — building a guide tree from unaligned
 * sequences needs the FSA warm-start pipeline (`evolmoves init`), which is not browser-portable.  For
 * those cases {@link parseData} returns a `needs: 'tree' | 'alignment'` hint so the UI can point the
 * user at the CLI instead of failing cryptically.
 */
import { parseStockholm, parseNewickAndFasta, BuildMSA, GetPairwiseAlignmentMap, type History } from '../../ts/history';
import { Children, degree, GetTreeNodes, type Node } from '../../ts/tree';
import { MSALengths, type MSA, type MSAColumn } from '../../ts/msa';
import { parseAlphabet, ALPHABET_PRESETS, type Alphabet } from '../../ts/sequence';
import { fitchPresence } from '../../ts/fsa/fitch';
import { codonAlphabet } from '../../ts/substmodels/codon';

export type DataFormat = 'stockholm' | 'fasta' | 'newick' | 'unknown';

/** A quick, human-facing inspection of a parsed alignment. */
export interface DataSummary {
    /** Number of leaf (observed) sequences. */
    nSeqs: number;
    /** Number of alignment columns (`BuildMSA(history).length`). */
    nCols: number;
    /** Leaf tip names, sorted. */
    leafNames: string[];
}

/** The residue-code matrix for the bird's-eye {@link MsaOverview}: rows = leaf sequences (sorted by
 *  name), cols = alignment columns, cell = residue code (≥0) or -1 for a gap; `symbols[code]` = char. */
export interface OverviewMatrix {
    names: string[];
    symbols: string[];
    matrix: number[][];
}

export interface ParseResult {
    /** The parsed history — present iff parsing succeeded. */
    history?: History;
    /** Inspection summary — present iff parsing succeeded. */
    summary?: DataSummary;
    /** The residue matrix for the bird's-eye overview — present iff parsing succeeded. */
    overview?: OverviewMatrix;
    /** A user-facing error string — present iff parsing failed (never thrown). */
    error?: string;
    /** The input is well-formed but is missing a companion the browser can't build: a FASTA alignment
     *  with no tree (`'tree'`), or a bare tree with no alignment (`'alignment'`). */
    needs?: 'tree' | 'alignment';
}

/**
 * Sniff the format of pasted text (see the module SCOPE for what each format routes to):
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
 * Split a single combined paste — an aligned FASTA with its guide tree pasted in as one or more Newick
 * lines — into the FASTA body and the tree, so a phylogeneticist can paste both together in ONE box
 * (the common "seqs + tree in one file" case) without reaching for the separate Newick field.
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

/** Collect the uppercase residue letters (A–Z) from the sequence rows of `text`, skipping format
 *  markup (FASTA `>` headers; Stockholm `#`/`//` lines and the leading name column) and gaps. */
function residueLetters(text: string, format: DataFormat): Set<string> {
    const chars = new Set<string>();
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
        for (const c of seqPart.toUpperCase()) if (c >= 'A' && c <= 'Z') chars.add(c);
    }
    return chars;
}

/**
 * Auto-detect a reasonable alphabet from the sequence characters, used when the app is in
 * 'auto' mode: residues ⊆ {A,C,G,T} ⇒ DNA; ⊆ {A,C,G,U} ⇒ RNA; anything else ⇒ protein.  The
 * ambiguity code `N` is ignored when deciding (it is legal in nucleotide data and would otherwise
 * push a clean DNA set to protein).  An empty/degenerate residue set falls back to protein.
 */
export function detectAlphabet(text: string, format: DataFormat): Alphabet {
    const core = new Set([...residueLetters(text, format)].filter((c) => c !== 'N'));
    const subsetOf = (allowed: string) => [...core].every((c) => allowed.includes(c));
    if (core.size > 0 && subsetOf('ACGT')) return parseAlphabet(ALPHABET_PRESETS.dna);
    if (core.size > 0 && subsetOf('ACGU')) return parseAlphabet(ALPHABET_PRESETS.rna);
    return parseAlphabet(ALPHABET_PRESETS.protein);
}

/**
 * Resolve the app's alphabet SPEC to a concrete token {@link Alphabet}: the `'auto'` sentinel (or an
 * empty spec) auto-detects from `text`; a preset name (`dna`/`rna`/`protein`) expands via
 * {@link ALPHABET_PRESETS}; `codon` uses the 61-codon sense alphabet; anything else is parsed as a
 * raw {@link parseAlphabet} string (single characters, or a comma-separated token list).
 */
export function resolveAlphabet(spec: string, text: string, format: DataFormat): Alphabet {
    const s = spec.trim();
    if (s === '' || s === 'auto') return detectAlphabet(text, format);
    if (s === 'codon') return codonAlphabet();
    if (Object.prototype.hasOwnProperty.call(ALPHABET_PRESETS, s)) return parseAlphabet(ALPHABET_PRESETS[s]);
    return parseAlphabet(s);
}

/** A per-column row splitter for multi-character-token (codon) alphabets — parseStockholm/
 *  parseNewickAndFasta take one to know where each aligned column ends.  Fixed-width tokens (all
 *  codons are 3 chars, gaps written as `---`) are split into equal chunks; single-char alphabets use
 *  the default (one character per column) so their path stays byte-identical. */
function tokenizerFor(alphabet: Alphabet): ((row: string) => string[]) | undefined {
    const widths = new Set(alphabet.map((t) => t.length));
    if (widths.size !== 1) return undefined;       // single-char, or variable-width: default splitter
    const w = [...widths][0];
    if (w === 1) return undefined;
    return (row: string) => {
        const out: string[] = [];
        for (let i = 0; i < row.length; i += w) out.push(row.slice(i, i + w));
        return out;
    };
}

/**
 * A leaf-only MSA (as parseStockholm / parseNewickAndFasta produce from plain aligned input) loses
 * cross-leaf homology when it is turned into per-branch pairwise alignments: the ancestral (internal)
 * nodes carry no residues, so every leaf residue becomes an independent insertion — a "staircase" whose
 * `BuildMSA` re-expands to (Σ leaf lengths) columns instead of the alignment's true width.
 *
 * This mirrors `evolmoves init`'s Fitch step (D): impute ancestral column presence by parsimony
 * ({@link fitchPresence}), place the internal nodes into the MSA, and rebuild the pairwise alignments —
 * so the History (and the prepared `.stk` it serialises to, whose internal rows become `'*'` wildcards)
 * faithfully preserves the input alignment.  This is pure Fitch on an ALREADY-aligned MSA + a given
 * tree — NOT the unaligned guide-tree building / annealing part of init that is out of scope.
 */
function imputeAncestralPresence(history: History, leafMsa: MSA): History {
    const { tree } = history;
    const allNodes = [...GetTreeNodes(tree)];
    if (allNodes.length === 0) return history;
    const root = Math.max(...allNodes);
    const leafNodes = allNodes.filter((n) => degree(n, tree) === 1);
    // Internal nodes in postorder (children before parent) — fitchPresence's contract.
    const internalNodes: Node[] = [];
    const seen = new Set<Node>();
    const visit = (n: Node) => {
        if (seen.has(n)) return;
        seen.add(n);
        for (const c of Children(n, tree, root)) visit(c);
        if (degree(n, tree) !== 1) internalNodes.push(n);
    };
    visit(root);
    if (internalNodes.length === 0 || leafNodes.length === 0) return history;

    const nCols = leafMsa.length;
    const leafPresence: boolean[][] = leafMsa.map((col) => leafNodes.map((ln) => col.has(ln)));
    const { presence } = fitchPresence({ leafPresence, leafNodes, internalNodes, tree, root });

    // Rebuild the MSA: keep ONLY the leaf entries (dropping any pre-existing internal presence, so a
    // file already prepared by init re-imputes cleanly rather than double-adding), then place each
    // internal node where Fitch marks it present, numbering its implied ancestral sequence 0,1,2,….
    const newMsa: MSA = leafMsa.map((col) => {
        const m: MSAColumn = new Map();
        for (const ln of leafNodes) { const p = col.get(ln); if (p !== undefined) m.set(ln, p); }
        return m;
    });
    const internalPos = new Map<Node, number>(internalNodes.map((n) => [n, 0]));
    for (let col = 0; col < nCols; col++) {
        for (const n of internalNodes) {
            if (presence[col][n]) {
                newMsa[col].set(n, internalPos.get(n)!);
                internalPos.set(n, internalPos.get(n)! + 1);
            }
        }
    }

    const pairwise = GetPairwiseAlignmentMap(newMsa, tree);
    const seqLen = MSALengths(newMsa);
    for (const n of allNodes) if (!seqLen.has(n)) seqLen.set(n, 0);
    return { ...history, pairwise, seqLen };
}

/** Build the inspection summary from a parsed history. */
function summarize(history: History): DataSummary {
    const leafNames: string[] = [];
    for (const n of GetTreeNodes(history.tree)) {
        if (degree(n, history.tree) === 1) leafNames.push(history.nodeName.nodeToName.get(n) ?? `Node${n}`);
    }
    leafNames.sort();
    return { nSeqs: history.seqs.size, nCols: BuildMSA(history).length, leafNames };
}

/** Build the bird's-eye residue matrix (rows = leaves sorted by name; cols = alignment columns; -1 = gap).
 *  A leaf's residue in a column is `seqs.get(leaf)[position]` where `position = BuildMSA(history)[col].get(leaf)`
 *  (absent ⇒ gap); `alphabet[code]` is the residue char. */
function overviewMatrix(history: History, alphabet: Alphabet): OverviewMatrix {
    const tree = history.tree;
    const leaves: Node[] = [];
    for (const n of GetTreeNodes(tree)) if (degree(n, tree) === 1) leaves.push(n);
    leaves.sort((a, b) =>
        (history.nodeName.nodeToName.get(a) ?? '').localeCompare(history.nodeName.nodeToName.get(b) ?? ''));
    const names = leaves.map((n) => history.nodeName.nodeToName.get(n) ?? `Node${n}`);
    const msa = BuildMSA(history);
    const nCols = msa.length;
    const matrix = leaves.map((leaf) => {
        const seq = history.seqs.get(leaf) ?? [];
        const row = new Array<number>(nCols);
        for (let c = 0; c < nCols; c++) {
            const pos = msa[c].get(leaf);
            row[c] = pos === undefined ? -1 : (seq[pos] ?? -1);
        }
        return row;
    });
    return { names, symbols: alphabet.map((s) => String(s)), matrix };
}

/**
 * Parse pasted data into a {@link History} + inspection summary, dispatching on {@link detectFormat}:
 *   - `stockholm` → parseStockholm (throws, and we surface, "No #=GF NH line found" if it has no tree);
 *   - `fasta`     → parseNewickAndFasta when `treeText` is a Newick tree, else `needs: 'tree'`;
 *   - `newick`    → `needs: 'alignment'` (a bare tree can't be prepared on its own);
 *   - `unknown`   → a clear `error`.
 * Every parse is wrapped in try/catch — this never throws; failures come back as `error`.
 */
export function parseData(primary: string, treeText: string | undefined, alphabet: Alphabet): ParseResult {
    // A single combined FASTA+Newick paste is split so the embedded tree is used even when the separate
    // Newick box is empty; a paste in the separate box still works as the fallback.
    const { fasta, newick } = splitCombinedFastaNewick(primary);
    const primaryText = newick ? fasta : primary;
    const effectiveTree = newick ?? treeText;
    const fmt = detectFormat(primaryText);
    const tokenizeRow = tokenizerFor(alphabet);
    try {
        if (fmt === 'stockholm') {
            const parsed = parseStockholm(primaryText, alphabet, '-', undefined, tokenizeRow);
            const history = imputeAncestralPresence(parsed.history, parsed.msa);
            return { history, summary: summarize(history), overview: overviewMatrix(history, alphabet) };
        }
        if (fmt === 'fasta') {
            if (!effectiveTree || detectFormat(effectiveTree) !== 'newick') return { needs: 'tree' };
            const parsed = parseNewickAndFasta(effectiveTree, primaryText, alphabet, '-', undefined, tokenizeRow);
            const history = imputeAncestralPresence(parsed.history, parsed.msa);
            return { history, summary: summarize(history), overview: overviewMatrix(history, alphabet) };
        }
        if (fmt === 'newick') return { needs: 'alignment' };
        return {
            error: 'Unrecognised format. Paste a Stockholm alignment (starts with "# STOCKHOLM"), an ' +
                'aligned FASTA (starts with ">"), or a Newick tree (starts with "(", ends with ";").',
        };
    } catch (e) {
        return { error: String((e as Error).message ?? e) };
    }
}
