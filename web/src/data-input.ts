/**
 * data-input.ts — client-side parsing of pasted / uploaded sequence data for EvolBrew's direct
 * data-entry flow (EvolBrew execution-plan Phase-1→2 bridge).  Turns the raw text a phylogeneticist
 * pastes — a Stockholm alignment (optionally with a tree), or an aligned FASTA (optionally with a
 * separate Newick) — into a kernel {@link History}, a small inspection summary, and (via
 * `historyToStockholm` at the panel) a prepared `.stk` file the CLI can run unchanged.
 *
 * Pure + fs-free: it imports only browser-safe kernel modules (the string-in parsers + the warm-init
 * BioNJ layer), so it runs in the browser AND unit-tests directly under jest.
 *
 * SCOPE — aligned data, WITH or WITHOUT a tree (the tree is genuinely optional):
 *   - Stockholm with an embedded `#=GF NH` tree               → parseStockholm.
 *   - Stockholm with NO `#=GF NH` line                        → BioNJ starting tree (warm-init).
 *   - aligned FASTA + a separate Newick tree                  → parseNewickAndFasta.
 *   - aligned FASTA with NO tree                              → BioNJ starting tree (warm-init).
 * When an aligned input carries no tree, one is built with the SAME BioNJ + distance code the CLI
 * warm-start (`evolmoves init`) uses ({@link bionjHistoryFromAlignedMSA}) — NOT re-implemented here.
 * Only genuinely UNALIGNED sequences (unequal row lengths) still need the browser-unportable FSA
 * annealing step, so those return a `needs: 'tree'` hint; a bare tree with no alignment returns
 * `needs: 'alignment'`.  {@link parseData} never throws — failures come back as `error`.
 */
import { parseStockholm, parseNewickAndFasta, BuildMSA, GetPairwiseAlignmentMap, type History } from '../../ts/history';
import { Children, degree, GetTreeNodes, makeBranchKey, type Node } from '../../ts/tree';
import type { LiveSnapshot } from './sampler-protocol';
import type { NodeSeqMap } from '../../ts/sequence';
import { MSALengths, type MSA, type MSAColumn } from '../../ts/msa';
import { decodeMEA } from '../../ts/consensus';
import { maxCladeCredibilityTree } from '../../ts/tree-consensus';
import { historyToNewick } from '../../ts/io/writers';
import { stripNewickMetadata } from '../../ts/io/newick-meta';
import { parseAlphabet, ALPHABET_PRESETS, indexOfResidue, type Alphabet } from '../../ts/sequence';
import { fitchPresence } from '../../ts/fsa/fitch';
import { bionjHistoryFromAlignedMSA } from '../../ts/fsa/bionj-history';
import { alphabetKind, autoPickProposalModel } from '../../ts/proposal-models';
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
 * Split a single combined paste — an aligned FASTA with its tree pasted in as one or more Newick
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
/** IUPAC nucleotide ambiguity codes other than `N`.  EVERY one of these is also a valid
 *  amino-acid letter (R=Arg, Y=Tyr, S=Ser, W=Trp, K=Lys, M=Met, B=Asx, D=Asp, H=His, V=Val),
 *  so set membership alone cannot separate nucleotide from protein data — hence the dominance
 *  rule in {@link detectAlphabet}. */
const IUPAC_NT_AMBIGUITY = 'RYSWKMBDHV';

/** Fraction of informative residues that must be unambiguous A/C/G/T(U) before data whose letters
 *  all lie inside the IUPAC nucleotide set is called nucleotide rather than protein.  Real
 *  ambiguous DNA is normally >95% unambiguous, so 0.8 is generous; conversely a protein would
 *  have to contain no E/F/I/L/P/Q/X/Z at all AND draw 80% of its residues from {A,C,G,T,U} to be
 *  misread, which does not happen for real sequences of non-trivial length. */
const NT_CORE_MIN_FRACTION = 0.8;

/** Count each uppercase residue letter (A–Z) in the sequence rows of `text`; see
 *  {@link residueLetters} for the markup/gap skipping rules. */
function residueCounts(text: string, format: DataFormat): Map<string, number> {
    const counts = new Map<string, number>();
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
        for (const c of seqPart.toUpperCase()) {
            if (c >= 'A' && c <= 'Z') counts.set(c, (counts.get(c) ?? 0) + 1);
        }
    }
    return counts;
}

export function detectAlphabet(text: string, format: DataFormat): Alphabet {
    // `N` is deliberately neutral (neither numerator nor denominator): it is both the universal
    // unknown-nucleotide code — common in real masked sequence — and asparagine, so it carries no
    // discriminating signal.  This matches the previous implementation, which filtered it out.
    let core = 0;            // unambiguous A/C/G/T/U
    let ambiguous = 0;       // IUPAC_NT_AMBIGUITY
    let tCount = 0, uCount = 0;
    let foreign = false;     // a letter outside the IUPAC nucleotide set ⇒ certainly not nucleotide
    for (const [ch, n] of residueCounts(text, format)) {
        if (ch === 'A' || ch === 'C' || ch === 'G') core += n;
        else if (ch === 'T') { core += n; tCount += n; }
        else if (ch === 'U') { core += n; uCount += n; }
        else if (ch === 'N') continue;
        else if (IUPAC_NT_AMBIGUITY.includes(ch)) ambiguous += n;
        else { foreign = true; break; }
    }
    const informative = core + ambiguous;
    if (!foreign && core > 0 && core >= NT_CORE_MIN_FRACTION * informative) {
        const preset = uCount > tCount ? ALPHABET_PRESETS.rna : ALPHABET_PRESETS.dna;
        return parseAlphabet(preset);
    }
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
 * tree — NOT the unaligned sequence-annealing part of init that is out of scope.  (When the input is
 * aligned but tree-less, {@link bionjHistoryFromAlignedMSA} runs the same Fitch step itself.)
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
export function overviewMatrix(history: History, alphabet: Alphabet): OverviewMatrix {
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
 * Build the LIVE-dashboard {@link LiveSnapshot}: leaves AND internal (ancestral) nodes in ONE shared
 * top-to-bottom row order, so the alignment matrix and the tree glyph render the SAME rows and line up
 * node-for-node.  Order = an in-order tree traversal (each internal node placed between its child
 * subtrees) ladderized by min leaf-descendant name (deterministic across samples; the row count is
 * fixed at 2N−1 for a binary tree, so the client's row-index recency diff never length-mismatches).
 *
 * Internal residues are NOT on a plain `History` (its `seqs` is leaves-only by invariant), so pass
 * `ancestralSeqs` (e.g. `sampleAncestralSequences(history, params.sub, root, rng)`); without it the
 * internal rows render as all-gap.  `treeX∈[0,1]` is a cumulative-branch-length phylogram (depth
 * cladogram fallback when the tree has no lengths); `parentRow` links each row to its parent's row.
 */
export function liveSnapshot(
    history: History, alphabet: Alphabet, ancestralSeqs?: NodeSeqMap, boilDrawsList?: NodeSeqMap[],
): LiveSnapshot {
    const tree = history.tree;
    const root = Math.max(...GetTreeNodes(tree));            // == BuildMSA's root, so positions line up

    const fullSeqs: NodeSeqMap = new Map(history.seqs);      // leaves + internal residues overlaid
    if (ancestralSeqs) for (const [n, s] of ancestralSeqs) fullSeqs.set(n, s);

    const nameOf = (n: Node) => history.nodeName.nodeToName.get(n) ?? `Node${n}`;
    // memoized min leaf-descendant name → a stable ladderize order across MCMC samples
    const minLeaf = new Map<Node, string>();
    const computeMinLeaf = (n: Node): string => {
        const cached = minLeaf.get(n);
        if (cached !== undefined) return cached;
        const kids = Children(n, tree, root);
        const v = kids.length === 0 ? nameOf(n) : kids.map(computeMinLeaf).reduce((a, b) => (a < b ? a : b));
        minLeaf.set(n, v);
        return v;
    };

    const orderedNodes: Node[] = [];
    const xById = new Map<Node, number>(), depthById = new Map<Node, number>(), parentById = new Map<Node, Node>();
    let maxLen = 0, maxDepth = 0;
    const visit = (n: Node, parent: Node | null, cumLen: number, depth: number) => {
        const bl = parent === null ? 0 : (history.branchLength.get(makeBranchKey(parent, n)) ?? 0);
        const x = cumLen + bl;
        xById.set(n, x); depthById.set(n, depth);
        if (parent !== null) parentById.set(n, parent);
        if (x > maxLen) maxLen = x;
        if (depth > maxDepth) maxDepth = depth;
        const kids = Children(n, tree, root).slice().sort((a, b) => computeMinLeaf(a).localeCompare(computeMinLeaf(b)));
        const mid = kids.length >> 1;
        for (let i = 0; i < mid; i++) visit(kids[i], n, x, depth + 1);
        orderedNodes.push(n);                               // internal node sits between its child subtrees
        for (let i = mid; i < kids.length; i++) visit(kids[i], n, x, depth + 1);
    };
    visit(root, null, 0, 0);

    const rowOf = new Map<Node, number>();
    orderedNodes.forEach((n, r) => rowOf.set(n, r));
    const usePhylo = maxLen > 1e-9;
    const msa = BuildMSA(history);
    const nCols = msa.length;

    const matrix: number[][] = [], nodeIds: number[] = [], names: string[] = [];
    const treeX: number[] = [], isLeaf: boolean[] = [], parentRow: number[] = [];
    for (const node of orderedNodes) {
        const seq = fullSeqs.get(node) ?? [];
        const row = new Array<number>(nCols);
        for (let c = 0; c < nCols; c++) {
            const pos = msa[c].get(node);                   // BuildMSA yields internal positions too
            row[c] = pos === undefined ? -1 : (seq[pos] ?? -1);
        }
        matrix.push(row);
        nodeIds.push(node);
        const leaf = degree(node, tree) === 1;
        isLeaf.push(leaf);
        names.push(history.nodeName.nodeToName.get(node) ?? (leaf ? `Node${node}` : ''));
        treeX.push(usePhylo ? xById.get(node)! / maxLen : depthById.get(node)! / Math.max(1, maxDepth));
        const p = parentById.get(node);
        parentRow.push(p === undefined ? -1 : rowOf.get(p)!);
    }

    // Optional "boil": K exact ancestral draws → per-internal-row per-column residue (reusing the same
    // MSA positions), so the client shimmers each internal cell among them.
    let boilRows: number[] | undefined, boilDraws: number[][][] | undefined;
    if (boilDrawsList && boilDrawsList.length > 0) {
        boilRows = [];
        for (let r = 0; r < orderedNodes.length; r++) if (degree(orderedNodes[r], tree) !== 1) boilRows.push(r);
        const brows = boilRows;
        boilDraws = boilDrawsList.map((draw) => brows.map((r) => {
            const seq = draw.get(orderedNodes[r]) ?? [];
            const row = new Array<number>(nCols);
            for (let c = 0; c < nCols; c++) { const pos = msa[c].get(orderedNodes[r]); row[c] = pos === undefined ? -1 : (seq[pos] ?? -1); }
            return row;
        }));
    }
    return { symbols: alphabet.map((s) => String(s)), matrix, nodeIds, isLeaf, names, treeX, parentRow, boilRows, boilDraws };
}

/** The post-run consensus summary the sampler Worker posts to the dashboard: the MEA consensus
 *  alignment (as an {@link OverviewMatrix} the {@link MsaOverview} renders directly), the MCC
 *  consensus tree (Newick), and the two scores. */
export interface ConsensusSummary {
    consensusMsa: OverviewMatrix;
    consensusNewick: string;
    /** The SAME MCC tree WITH its `[&prob=…,length_mean=…]` clade annotations retained (the Results
     *  view parses these for per-branch clade-support labels; `consensusNewick` above is the stripped,
     *  TreeGlyph-safe form). */
    annotatedNewick: string;
    /** Each sampled tree as a plain Newick, for the Results view's `.trees` NEXUS export; capped at
     *  {@link SAMPLED_NEWICK_CAP} so the worker→main message stays bounded. */
    sampledNewicks: string[];
    sampledTreesTruncated: boolean;
    meaScore: number;
    mccScore: number;
    nSamples: number;
    columnReliabilities: number[];
}

/** Bound on the number of sampled trees shipped to the main thread for the `.trees` export — a
 *  Worker→main structured-clone of every thinned tree would be unbounded on a long run; the export is
 *  labelled truncated past this. */
export const SAMPLED_NEWICK_CAP = 5000;

/** Leaf nodes of a history's tree (degree ≤ 1), by node id. */
function leafNodesOf(h: History): Node[] {
    return Array.from(GetTreeNodes(h.tree)).filter((n) => degree(n, h.tree) === 1);
}

/**
 * Decode the posterior consensus from a set of sampled histories (a completed / stopped in-browser
 * run): the MEA consensus alignment ({@link decodeMEA}, TCS objective) + the maximum-clade-credibility
 * consensus tree ({@link maxCladeCredibilityTree}), packaged for the results view.
 *
 * Residues are matched across samples by leaf NAME (relabelled to a canonical per-name leaf id),
 * exactly as the CLI `consensus-alignment` command does — internal ancestral nodes are dropped (they
 * are resampled and share no common residue set), and leaf node indices can differ between samples
 * with different topologies.  The MEA is over the leaf (observed) sequences only.
 *
 * Pure + browser-safe: `decodeMEA` / `maxCladeCredibilityTree` are fs-free.  Requires ≥ 1 history
 * (the caller guards for ≥ 2 before it is meaningful).  `sampleScores` (per-sample logL, aligned with
 * `histories`) picks the MEA backbone; omit to fall back to the highest-column-weight sample.
 */
export function computeConsensus(histories: History[], alphabet: Alphabet, sampleScores?: number[]): ConsensusSummary {
    const first = histories[0];
    const leafNames = leafNodesOf(first)
        .map((n) => first.nodeName.nodeToName.get(n) ?? `Node${n}`)
        .sort();
    const canonId = new Map<string, number>();
    leafNames.forEach((nm, i) => canonId.set(nm, i));
    // Residue sequence per canonical leaf id (taken from the first sample; the leaves are the observed
    // input, identical across samples).
    const seqOfCanon: (number[] | undefined)[] = leafNames.map(() => undefined);
    for (const n of leafNodesOf(first)) {
        const nm = first.nodeName.nodeToName.get(n);
        if (nm !== undefined && canonId.has(nm)) seqOfCanon[canonId.get(nm)!] = first.seqs.get(n);
    }
    // Relabel each sample's MSA to canonical leaf ids, dropping internal/ancestral node columns.
    const relabel = (h: History): MSA =>
        BuildMSA(h)
            .map((c) => {
                const lc: MSAColumn = new Map<number, number>();
                for (const [n, p] of c.entries()) {
                    const nm = h.nodeName.nodeToName.get(n);
                    const cid = nm !== undefined ? canonId.get(nm) : undefined;
                    if (cid !== undefined && degree(n, h.tree) === 1) lc.set(cid, p);
                }
                return lc;
            })
            .filter((c) => c.size > 0);
    const msas = histories.map(relabel);
    const { consensus, columnReliabilities, meaScore } = decodeMEA(msas, 'tcs', sampleScores ? { sampleScores } : undefined);
    // Build the residue matrix (rows = canonical leaves; cols = consensus columns; -1 = gap).
    const nCols = consensus.length;
    const matrix = leafNames.map((_nm, cid) => {
        const seq = seqOfCanon[cid] ?? [];
        const row = new Array<number>(nCols);
        for (let c = 0; c < nCols; c++) {
            const pos = consensus[c].get(cid);
            row[c] = pos === undefined ? -1 : (seq[pos] ?? -1);
        }
        return row;
    });
    const consensusMsa: OverviewMatrix = { names: leafNames, symbols: alphabet.map((s) => String(s)), matrix };
    const mcc = maxCladeCredibilityTree(histories);
    // The MCC Newick carries `[&prob=…,length_mean=…]` clade annotations whose internal commas
    // would break the TreeGlyph parser; strip them for the renderable `consensusNewick` but keep the
    // annotated form for the Results view's per-branch support labels.
    const sampledTreesTruncated = histories.length > SAMPLED_NEWICK_CAP;
    const sampledNewicks = (sampledTreesTruncated ? histories.slice(0, SAMPLED_NEWICK_CAP) : histories)
        .map((h) => historyToNewick(h));
    return {
        consensusMsa,
        consensusNewick: stripNewickMetadata(mcc.rootedNewick),
        annotatedNewick: mcc.rootedNewick,
        sampledNewicks,
        sampledTreesTruncated,
        meaScore,
        mccScore: mcc.score,
        nSamples: histories.length,
        columnReliabilities,
    };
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

/** The gap tokens the warm-init encoder treats as "no residue" (matching the CLI's pre-aligned encode). */
const GAP_CHARS = new Set(['-', '.', '~']);

/** True iff every character of a per-column token is a gap character (`'-'`, a `'---'` codon gap, …). */
function isGapToken(tok: string): boolean {
    return tok.length > 0 && [...tok].every((ch) => GAP_CHARS.has(ch));
}

/**
 * Extract ordered `{ name, row }` alignment rows from an aligned FASTA or a (tree-less) Stockholm body —
 * the browser-safe counterparts of the CLI's `parseFasta` / the Stockholm row scan in `parseStockholm`.
 * Rows sharing a name are concatenated (interleaved Stockholm blocks); order follows first appearance.
 */
function alignmentRows(text: string, format: DataFormat): { name: string; row: string }[] {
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
 * widths (genuinely unaligned — that needs the browser-unportable FSA annealing step).  Throws (surfaced
 * as an `error` by the caller) on an out-of-alphabet residue.
 */
export function alignedInputToMSA(text: string, format: DataFormat, alphabet: Alphabet): AlignedInputMSA | undefined {
    const rows = alignmentRows(text, format);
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

/**
 * Derive the warm-init model parameters `{ lambda, mu, r, Qsub, pi }` from an alphabet WITHOUT a model
 * file, mirroring the CLI's no-`-m` pre-aligned path (`buildModellessParams` + the `FSAModelParams`
 * derivation in `ts/cli/evolmoves.ts`): a built-in proposal model auto-picked by alphabet kind (HKY85 for
 * DNA/RNA, LG08 for protein, GY94 for codon, GTR for a custom set) with a uniform equilibrium, reduced to
 * a single representative dense `Q` + `π` via `getRepresentativeDense()`, plus the CLI's default TKF92
 * indel rates.  The distances step reads all five; the resulting BioNJ tree matches the CLI's.
 */
export function warmInitModelParams(alphabet: Alphabet): { lambda: number; mu: number; r: number; Qsub: number[][]; pi: number[] } {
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
 * Build a {@link ParseResult} for an aligned input that has NO tree, by running the warm-init BioNJ path
 * ({@link alignedInputToMSA} → {@link warmInitModelParams} → {@link bionjHistoryFromAlignedMSA}).  Returns
 * `needs: 'tree'` when the input is not a usable alignment (unequal row widths ⇒ genuinely unaligned, which
 * needs the browser-unportable FSA annealing step).
 */
function bionjParseResult(text: string, format: DataFormat, alphabet: Alphabet): ParseResult {
    const enc = alignedInputToMSA(text, format, alphabet);
    if (!enc) return { needs: 'tree' };
    const history = bionjHistoryFromAlignedMSA({ ...enc, ...warmInitModelParams(alphabet) });
    return { history, summary: summarize(history), overview: overviewMatrix(history, alphabet) };
}

/** True iff a Stockholm body carries an embedded `#=GF NH` Newick tree (the parseStockholm path);
 *  otherwise the tree is optional and a BioNJ starting tree is built. */
function stockholmHasTree(text: string): boolean {
    return text.split(/\r?\n/).some((line) => /^#=GF\s+NH/.test(line));
}

/**
 * Parse pasted data into a {@link History} + inspection summary, dispatching on {@link detectFormat}:
 *   - `stockholm` with a `#=GF NH` tree → parseStockholm; with NO tree → BioNJ starting tree (warm-init);
 *   - `fasta` with a Newick tree → parseNewickAndFasta; aligned with NO tree → BioNJ; unaligned → `needs: 'tree'`;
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
            // Tree optional: with an embedded #=GF NH tree, parseStockholm; without, build a BioNJ tree.
            if (!stockholmHasTree(primaryText)) return bionjParseResult(primaryText, 'stockholm', alphabet);
            const parsed = parseStockholm(primaryText, alphabet, '-', undefined, tokenizeRow);
            const history = imputeAncestralPresence(parsed.history, parsed.msa);
            return { history, summary: summarize(history), overview: overviewMatrix(history, alphabet) };
        }
        if (fmt === 'fasta') {
            // Tree optional: with a companion Newick, parseNewickAndFasta; else build a BioNJ tree from the
            // alignment (returns needs:'tree' if the sequences are unaligned — that needs the FSA pipeline).
            if (!effectiveTree || detectFormat(effectiveTree) !== 'newick') return bionjParseResult(primaryText, 'fasta', alphabet);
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
