/**
 * F1.2 — standard output-format writers.
 *
 * Each writer is a pure function (record/array → string).  CLI plumbing
 * decides where to stream the output (file, stdout).  Format spec
 * pointers (verify quotes before pinning into refs.bib):
 *
 *   - BEAST Tracer log: tab-delimited, one row per recorded state, with a
 *     numeric `state` column first plus per-parameter columns.
 *     Recognised by Tracer 1.7.x.
 *   - TreeAnnotator .trees: NEXUS TREES block with `[&prob=…]` metadata
 *     on internal nodes; opened by TreeAnnotator and FigTree.
 *   - BAli-Phy MAP alignment: FASTA of the MAP / consensus alignment +
 *     a side-car TSV of per-column reliabilities.
 *   - MrBayes .t (tree) and .p (parameter) files: NEXUS + tab-delimited
 *     respectively; can be merged across runs via MrBayes' `sumt`/`sump`.
 */

import { History } from '../history';
import { Tree, BranchLengthMap, parseBranch, treeToNewick } from '../tree';

// ============================================================================
// Tracer-compatible BEAST log
// ============================================================================

export interface BeastLogRow {
    state: number;
    /** Per-parameter values, keyed by Tracer column name. */
    values: Record<string, number>;
}

/**
 * Render a Tracer-compatible `.log` from a stream of recorded rows.
 *
 * Format reference: BEAST 1.x trace files are tab-delimited with a
 * `state` column followed by the sampled parameters; column order is
 * fixed by the header row.  Tracer 1.7 + ignores leading `# …` comment
 * lines so we emit those for the generator banner and the run config.
 */
export function renderBeastLog(args: {
    columns: string[];
    rows: BeastLogRow[];
    /** Optional banner lines.  Each is prepended with `# `. */
    banner?: string[];
}): string {
    const lines: string[] = [];
    if (args.banner) for (const b of args.banner) lines.push(`# ${b}`);
    lines.push(['state', ...args.columns].join('\t'));
    for (const r of args.rows) {
        const cells = args.columns.map(c => {
            const v = r.values[c];
            return Number.isFinite(v) ? v.toString() : 'NA';
        });
        lines.push([r.state.toString(), ...cells].join('\t'));
    }
    return lines.join('\n') + '\n';
}

// ============================================================================
// TreeAnnotator-compatible .trees output
// ============================================================================

/**
 * Render a NEXUS TREES block from a list of posterior-sampled trees,
 * with optional per-clade `[&prob=…]` metadata.  Compatible with
 * TreeAnnotator's input-trace format and openable in FigTree.
 *
 * `trees`: each element is one posterior sample with a Newick string
 * (BEAST metadata `[&...]` embedded as appropriate).  `translate` maps
 * compact integer ids → real taxon names; pass `undefined` to skip the
 * TRANSLATE block.  Tree statements use `tree TREE_<i> = …` per
 * MrBayes / BEAST convention.
 */
export function renderTreeAnnotatorNexus(args: {
    trees: { state?: number; newick: string }[];
    translate?: { id: number; name: string }[];
    /** Free-form comment to emit before the TREES block. */
    title?: string;
}): string {
    const lines: string[] = ['#NEXUS', ''];
    if (args.title) lines.push(`[${args.title}]`);
    lines.push('BEGIN TREES;');
    if (args.translate && args.translate.length > 0) {
        const entries = args.translate.map(({ id, name }) => `\t\t${id} ${name}`);
        lines.push('\tTRANSLATE');
        lines.push(entries.join(',\n') + ';');
    }
    for (let i = 0; i < args.trees.length; i++) {
        const t = args.trees[i];
        const label = t.state !== undefined ? `STATE_${t.state}` : `TREE_${i}`;
        const newick = t.newick.endsWith(';') ? t.newick : t.newick + ';';
        lines.push(`\ttree ${label} = [&R] ${newick}`);
    }
    lines.push('END;');
    return lines.join('\n') + '\n';
}

// ============================================================================
// BAli-Phy MAP alignment (FASTA + per-column reliability TSV)
// ============================================================================

/**
 * Render a MAP / consensus alignment as FASTA with a side-car
 * reliability TSV.  The FASTA carries the per-taxon aligned rows; the
 * TSV carries one line per column with `column_index<TAB>reliability`.
 *
 * BAli-Phy's convention is to write FASTA + a `.column_reliabilities`
 * file in parallel; here we return both as strings so the caller can
 * write them to file or stream them anywhere.
 */
export function renderBaliPhyMAP(args: {
    rows: { name: string; sequence: string }[];
    /** One reliability score per alignment column. */
    reliabilities: number[];
    /** Optional FASTA wrap width. */
    wrap?: number;
}): { fasta: string; tsv: string } {
    const wrap = args.wrap ?? 60;
    const lines: string[] = [];
    for (const r of args.rows) {
        lines.push(`>${r.name}`);
        for (let k = 0; k < r.sequence.length; k += wrap) {
            lines.push(r.sequence.slice(k, k + wrap));
        }
    }
    const fasta = lines.join('\n') + '\n';
    const tsvLines = ['column\treliability'];
    for (let k = 0; k < args.reliabilities.length; k++) {
        tsvLines.push(`${k}\t${args.reliabilities[k].toFixed(6)}`);
    }
    const tsv = tsvLines.join('\n') + '\n';
    return { fasta, tsv };
}

// ============================================================================
// MrBayes .t / .p output
// ============================================================================

/**
 * Render a MrBayes-compatible `.t` (trees) file.  Format: a NEXUS file
 * with a TRANSLATE block + one `tree gen.NNN = …;` line per sample.
 */
export function renderMrBayesT(args: {
    samples: { generation: number; newick: string }[];
    translate?: { id: number; name: string }[];
}): string {
    const lines: string[] = ['#NEXUS', 'begin trees;'];
    if (args.translate && args.translate.length > 0) {
        lines.push('\ttranslate');
        lines.push(args.translate.map(({ id, name }) => `\t\t${id} ${name}`).join(',\n') + ';');
    }
    for (const s of args.samples) {
        const newick = s.newick.endsWith(';') ? s.newick : s.newick + ';';
        lines.push(`\ttree gen.${s.generation} = ${newick}`);
    }
    lines.push('end;');
    return lines.join('\n') + '\n';
}

/**
 * Render a MrBayes-compatible `.p` (parameter trace) file: a tab-
 * delimited file with `Gen` first followed by parameter columns.
 * MrBayes' `sump` consumer ignores leading `[…]` block comments.
 */
export function renderMrBayesP(args: {
    columns: string[];
    rows: { generation: number; values: Record<string, number> }[];
    title?: string;
}): string {
    const lines: string[] = [];
    if (args.title) lines.push(`[${args.title}]`);
    lines.push(['Gen', ...args.columns].join('\t'));
    for (const r of args.rows) {
        const cells = args.columns.map(c => {
            const v = r.values[c];
            return Number.isFinite(v) ? v.toString() : 'NA';
        });
        lines.push([r.generation.toString(), ...cells].join('\t'));
    }
    return lines.join('\n') + '\n';
}

// ============================================================================
// History → Newick helper (used by all tree writers above)
// ============================================================================

/** Convert a History to a Newick string with leaf names from the History's
 *  nodeNameMap.  Internal nodes use their existing label or synthesise one. */
export function historyToNewick(history: History): string {
    // Determine root: node with the largest id by project convention.
    let rootId = -1;
    for (const b of history.tree as Tree) {
        const [lo, hi] = parseBranch(b);
        if (lo > rootId) rootId = lo;
        if (hi > rootId) rootId = hi;
    }
    const nameArr: string[] = [];
    for (let n = 0; n <= rootId; n++) {
        const nm = history.nodeName.nodeToName.get(n);
        nameArr[n] = nm ?? `Node${n}`;
    }
    return treeToNewick(history.tree as Tree, history.branchLength as BranchLengthMap, nameArr, rootId);
}
