/**
 * Tracer-format trace-log parser (F4.5) — the COMMON DENOMINATOR across all four tools.
 *
 * BEAST2, RevBayes, BAli-Phy (`C1.log`) and EvolMoves (`--trace`) all write a tab-delimited log with a
 * header row and one numeric row per recorded state — the format Tracer reads.  Parsing them all through
 * one function means the ESS + consistency code is tool-agnostic; each adapter only has to name which of
 * its columns carry the shared quantities (see `SharedQuantity` / adapter `columnMap`).
 *
 * Format handled:
 *   - `#`-prefixed comment/banner lines (skipped) — BEAST/RevBayes banners.
 *   - a header row of column names (first data-shaped line); the leading state/iteration column
 *     (`state`/`Sample`/`iteration`/`Iteration`/`Gen`) is recognised and NOT treated as a quantity.
 *   - numeric rows; non-finite cells (`NA`, `-inf`, blanks) become `NaN` and are dropped per-column by the
 *     ESS/consistency consumers.
 */

export interface TraceLog {
    /** the sample-index column (state/iteration), one entry per row. */
    states: number[];
    /** column name → per-row values (parallel to `states`); non-finite cells are `NaN`. */
    columns: Map<string, number[]>;
}

const STATE_COLUMN_NAMES = new Set(['state', 'sample', 'iteration', 'gen', 'generation', 'iter']);

function parseCell(s: string): number {
    const t = s.trim();
    if (t === '' || t === 'NA' || t === 'nan' || t === 'NaN') return NaN;
    const v = Number(t);
    return Number.isFinite(v) ? v : NaN;
}

/**
 * Parse a Tracer-format log string.  `stateColumn` is auto-detected from the header; if the first column
 * is not a recognised state name it is still treated as the index (BAli-Phy's `iter`).
 */
export function parseTracerLog(text: string): TraceLog {
    const lines = text.split(/\r?\n/);
    let header: string[] | undefined;
    const states: number[] = [];
    const columns = new Map<string, number[]>();
    let colNames: string[] = [];
    let stateIdx = 0;

    for (const raw of lines) {
        const line = raw;
        if (line.trim() === '') continue;
        if (line.startsWith('#')) continue;                 // banner / comment
        const cells = line.split('\t');
        if (cells.length < 2) continue;                     // not a data row
        if (!header) {
            header = cells.map((c) => c.trim());
            // The state column is the first recognised index name, else column 0.
            stateIdx = header.findIndex((h) => STATE_COLUMN_NAMES.has(h.toLowerCase()));
            if (stateIdx < 0) stateIdx = 0;
            colNames = header.map((h, i) => (i === stateIdx ? '' : h));
            for (const name of colNames) if (name) columns.set(name, []);
            continue;
        }
        // A data row.  The header is set; require the header shape.
        if (cells.length !== header.length) continue;       // ragged line — skip defensively
        states.push(parseCell(cells[stateIdx]));
        for (let i = 0; i < cells.length; i++) {
            const name = colNames[i];
            if (!name) continue;
            columns.get(name)!.push(parseCell(cells[i]));
        }
    }
    if (!header) throw new Error('tracer log: no header row found (all lines were comments/blank?)');
    return { states, columns };
}

/** The post-burn-in slice of one column, non-finite values dropped — the input to ESS + consistency. */
export function burnedInValues(log: TraceLog, column: string, burnInFraction: number): number[] {
    const all = log.columns.get(column);
    if (!all) throw new Error(`tracer log: no column "${column}" (have: ${[...log.columns.keys()].join(', ')})`);
    const cut = Math.floor(all.length * burnInFraction);
    return all.slice(cut).filter((v) => Number.isFinite(v));
}
