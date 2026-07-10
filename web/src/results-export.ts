/**
 * results-export.ts — pure serializers that turn a finished in-browser run's samples into
 * interoperable, tool-compatible files for the Results view's download buttons.  No DOM, no kernel
 * state: each function takes plain arrays/objects (the trace records + the decoded consensus) and
 * returns a string, so they unit-test directly under jest.  The single DOM helper `triggerDownload`
 * is the only browser-touching function.
 *
 * Formats produced:
 *   - `traceToBeastLog`         → a BEAST/Tracer `.log` (tab-separated: state, posterior, likelihood,
 *                                 prior, then one column per sampled scalar).
 *   - `sampledTreesToNexus`     → a `.trees` NEXUS block (taxa + one TREE statement per sampled topology).
 *   - `consensusMsaToStockholm` → the MEA consensus alignment as Stockholm, with the per-column
 *                                 posterior support as a `#=GC PP` track (0–9 buckets).
 *   - `consensusMsaToFasta`     → the consensus alignment as aligned FASTA.
 *
 * The tree-writer + Stockholm-writer for a real `History` live in the kernel (`historyToNewick`,
 * `historyToStockholm`); these operate on the DECODED consensus (a residue matrix, not a History) and
 * on the sampled-tree Newicks the worker already serialised, so they are format wrappers, not
 * re-implementations of those kernel serializers.
 */
import type { TraceRecord } from './sampler-protocol';

/** The consensus alignment as the Results view holds it (== `OverviewMatrix` / `MsaSnapshot`). */
export interface ConsensusMsaData {
    names: string[];
    /** residue code → character (the observed alphabet). */
    symbols: string[];
    /** matrix[row][col] = residue code (≥0) or -1 for a gap. */
    matrix: number[][];
}

/** Union of the parameter keys across the trace, in first-seen order (a stable, complete column set
 *  even if early records lack a param that only appears later). */
export function traceParamKeys(records: TraceRecord[]): string[] {
    const seen = new Set<string>();
    const order: string[] = [];
    for (const r of records) {
        for (const k of Object.keys(r.params)) {
            if (!seen.has(k)) { seen.add(k); order.push(k); }
        }
    }
    return order;
}

/** Tracer/BEAST column names are whitespace-delimited-hostile; collapse any run of whitespace to a
 *  single '.', a Tracer-safe separator (leaves λ, ω etc. intact — Tracer reads UTF-8 headers fine). */
function safeColumn(name: string): string {
    return name.replace(/\s+/g, '.');
}

/** Format a number for a `.log` / TSV cell: finite → full precision, non-finite → the literal so the
 *  row width is preserved (Tracer treats `NaN`/`Infinity` as missing rather than shifting columns). */
function cell(v: number): string {
    return Number.isFinite(v) ? String(v) : (Number.isNaN(v) ? 'NaN' : (v > 0 ? 'Infinity' : '-Infinity'));
}

/**
 * A BEAST/Tracer `.log`: a header comment, a tab-separated column header
 * `state<TAB>posterior<TAB>likelihood<TAB>prior<TAB>…params…`, then one row per record.  `posterior`
 * is the joint `likelihood + prior` (Tracer's convention); `likelihood`=logL, `prior`=logPrior.  The
 * `state` column is the record's runner-iteration index.
 */
export function traceToBeastLog(records: TraceRecord[], title = 'EvolBrew in-browser run'): string {
    const keys = traceParamKeys(records);
    const header = ['state', 'posterior', 'likelihood', 'prior', ...keys.map(safeColumn)].join('\t');
    const lines = [`# ${title}`, header];
    for (const r of records) {
        const post = r.logL + r.logPrior;
        const row = [String(r.sample), cell(post), cell(r.logL), cell(r.logPrior),
            ...keys.map((k) => (k in r.params ? cell(r.params[k]) : ''))];
        lines.push(row.join('\t'));
    }
    return lines.join('\n') + '\n';
}

/** Leaf labels of a Newick string (labels immediately following `(` or `,`; internal labels follow
 *  `)` and are excluded).  Metadata `[&…]` blocks are stripped first so a bracketed comment can't be
 *  mistaken for a label. */
export function newickLeafNames(newick: string): string[] {
    const s = newick.replace(/\[[^\]]*\]/g, '');
    const names: string[] = [];
    const re = /[(,]\s*([^(),:;\s][^(),:;]*)/g;
    let m: RegExpExecArray | null;
    while ((m = re.exec(s)) !== null) names.push(m[1].trim());
    return names;
}

/** Quote a NEXUS taxon label iff it needs it (whitespace or NEXUS punctuation); a bare label is left
 *  as-is.  Single-quotes inside are doubled per the NEXUS spec. */
function nexusLabel(name: string): string {
    if (/^[A-Za-z0-9_.\-]+$/.test(name)) return name;
    return `'${name.replace(/'/g, "''")}'`;
}

/**
 * A `.trees` NEXUS file: a `taxa` block (union of leaf labels across the sampled trees, so it is
 * complete even if a degenerate sample dropped a taxon) + a `trees` block with one `tree STATE_i = …`
 * per sampled Newick.  Full labels are written inline (no translate table) so the file is
 * self-describing; FigTree / DensiTree / Tracer's TreeAnnotator read it directly.
 */
export function sampledTreesToNexus(newicks: string[], truncated = false): string {
    const taxa = new Set<string>();
    for (const nwk of newicks) for (const t of newickLeafNames(nwk)) taxa.add(t);
    const taxlabels = [...taxa];
    const lines: string[] = ['#NEXUS'];
    if (truncated) lines.push('[ Note: a capped subset of the sampled trees (see EvolBrew Results). ]');
    lines.push('begin taxa;', `\tdimensions ntax=${taxlabels.length};`,
        `\ttaxlabels ${taxlabels.map(nexusLabel).join(' ')};`, 'end;', '', 'begin trees;');
    newicks.forEach((nwk, i) => {
        const tree = nwk.trim().endsWith(';') ? nwk.trim() : nwk.trim() + ';';
        lines.push(`\ttree STATE_${i} = [&U] ${tree}`);
    });
    lines.push('end;');
    return lines.join('\n') + '\n';
}

/** The per-column residue token for one row of a consensus matrix (gap → '-' padded to the token
 *  width so multi-char/codon alignments stay column-aligned). */
function rowTokens(row: number[], symbols: string[]): string {
    const width = symbols.reduce((m, s) => Math.max(m, s.length), 1);
    const gap = '-'.repeat(width);
    return row.map((code) => (code < 0 ? gap : (symbols[code] ?? '?').padEnd(width, ' '))).join('');
}

/** Consensus alignment as Stockholm, with the per-column posterior support as a `#=GC PP` track: each
 *  column's reliability in [0,1] → a 0–9 digit (9 = unanimous).  `reliabilities` (if given) must be
 *  one-per-column. */
export function consensusMsaToStockholm(msa: ConsensusMsaData, reliabilities?: number[]): string {
    const lines = ['# STOCKHOLM 1.0', '#=GF CC EvolBrew posterior consensus alignment (maximum expected accuracy)'];
    const nameW = msa.names.reduce((m, n) => Math.max(m, n.length), 8);
    const width = msa.symbols.reduce((m, s) => Math.max(m, s.length), 1);
    for (let r = 0; r < msa.names.length; r++) {
        lines.push(`${msa.names[r].padEnd(nameW)} ${rowTokens(msa.matrix[r], msa.symbols)}`);
    }
    if (reliabilities && reliabilities.length > 0) {
        const digits = reliabilities
            .map((p) => String(Math.max(0, Math.min(9, Math.round(p * 9)))).repeat(width))
            .join('');
        lines.push(`#=GC PP${' '.repeat(Math.max(1, nameW - 6))} ${digits}`);
    }
    lines.push('//');
    return lines.join('\n') + '\n';
}

/** Consensus alignment as aligned FASTA (gaps as '-'). */
export function consensusMsaToFasta(msa: ConsensusMsaData): string {
    const lines: string[] = [];
    for (let r = 0; r < msa.names.length; r++) {
        lines.push(`>${msa.names[r]}`, rowTokens(msa.matrix[r], msa.symbols));
    }
    return lines.join('\n') + '\n';
}

/** Trigger a client-side download of `content` as `filename` (the one DOM-touching helper). */
export function triggerDownload(filename: string, content: string, mime = 'text/plain'): void {
    const url = URL.createObjectURL(new Blob([content], { type: mime }));
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    a.click();
    URL.revokeObjectURL(url);
}
