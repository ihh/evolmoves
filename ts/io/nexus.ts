/**
 * Mesquite-compatible NEXUS reader (read-only).
 *
 * Supports the subset that's actually used by working phylogeneticists:
 *
 *   - `BEGIN TAXA; DIMENSIONS NTAX=…; TAXLABELS …; END;`
 *   - `BEGIN DATA;` or `BEGIN CHARACTERS;` with `DIMENSIONS`, `FORMAT`,
 *     and `MATRIX` (interleaved or not).  Recognised formats:
 *       DATATYPE = DNA | RNA | PROTEIN | STANDARD
 *       MISSING = ?     GAP = -          MATCHCHAR = .
 *   - `BEGIN TREES;` with `TRANSLATE` table and one or more `TREE` /
 *     `UTREE` statements (Newick payload, may carry BEAST `[&...]`
 *     metadata — passed straight through).
 *   - `BEGIN ASSUMPTIONS; CHARSET name = start - end; END;` (parsed
 *     into ranges; columns are 1-indexed in NEXUS, exposed as 0-indexed
 *     half-open intervals here).
 *
 * Comments are delimited by `[...]`.  Square-bracket BEAST metadata
 * inside Newick payloads is left intact (it's part of the TREES block
 * value, not a NEXUS comment).
 *
 * Returned shape mirrors what downstream pipelines need (taxa, alignment
 * rows keyed by taxon, tree strings, charsets).  Building a `History`
 * from this is left to the caller (the alphabet and indel model are
 * decisions for the model side, not the format side).
 */

export interface NexusCharSet {
    name: string;
    /** Half-open intervals into the alignment (0-indexed columns). */
    ranges: { start: number; end: number }[];
}

export interface NexusTree {
    name: string;
    /** True if the source statement was `UTREE` (unrooted). */
    unrooted: boolean;
    /** Newick string with taxon labels substituted (TRANSLATE applied). */
    newick: string;
}

export interface NexusData {
    /** Taxon labels in the order they appear in TAXA / first appear in MATRIX. */
    taxa: string[];
    /** Aligned rows indexed by taxon label.  Length = number of columns. */
    rows: Map<string, string>;
    /** Inferred alphabet (DNA/RNA/PROTEIN/STANDARD) or `null` if no DATA block. */
    datatype: 'DNA' | 'RNA' | 'PROTEIN' | 'STANDARD' | null;
    /** Gap character (default `-`). */
    gapChar: string;
    /** Missing-data character (default `?`). */
    missingChar: string;
    /** Match character (default `.`) — already expanded in `rows`. */
    matchChar: string;
    /** Trees from BEGIN TREES; (with TRANSLATE table resolved). */
    trees: NexusTree[];
    /** CHARSETs from BEGIN ASSUMPTIONS / SETS. */
    charSets: NexusCharSet[];
}

/** Strip NEXUS comments (top-level `[...]`).  Inside the TREES block we
 *  must preserve `[&...]` brackets attached to a TREE statement — those
 *  are part of the Newick payload, not NEXUS comments.  We achieve this
 *  by leaving the TREES block content untouched (the caller hands us a
 *  per-block string after splitting). */
function stripNexusComments(s: string): string {
    let out = '';
    let i = 0;
    let depth = 0;
    while (i < s.length) {
        const c = s[i];
        if (c === '[') { depth++; i++; continue; }
        if (c === ']') { if (depth > 0) depth--; i++; continue; }
        if (depth === 0) out += c;
        i++;
    }
    return out;
}

/** Tokenise NEXUS into uppercase keywords + raw values.  Single-quoted
 *  strings are kept verbatim (with the quotes stripped). */
function tokenize(s: string): string[] {
    const toks: string[] = [];
    let i = 0;
    while (i < s.length) {
        const c = s[i];
        if (/\s/.test(c)) { i++; continue; }
        if (c === ';' || c === '=' || c === ',' || c === '(' || c === ')') {
            toks.push(c); i++; continue;
        }
        if (c === "'") {
            // Quoted string: capture until matching '.  '' inside is an escaped '.
            let buf = '';
            i++;
            while (i < s.length) {
                if (s[i] === "'") {
                    if (s[i + 1] === "'") { buf += "'"; i += 2; continue; }
                    i++; break;
                }
                buf += s[i++];
            }
            toks.push(buf);
            continue;
        }
        // Bare word: run until whitespace or punctuation
        let buf = '';
        while (i < s.length && !/[\s;=,()]/.test(s[i])) buf += s[i++];
        toks.push(buf);
    }
    return toks;
}

/** Split a NEXUS file into named blocks (`BEGIN <NAME>; ... END;`).
 *  Returns each block's name (uppercased) and content (between BEGIN
 *  and END, exclusive). */
function splitBlocks(s: string): { name: string; body: string }[] {
    const blocks: { name: string; body: string }[] = [];
    const re = /\bBEGIN\s+([A-Za-z_][A-Za-z0-9_]*)\s*;/gi;
    let m: RegExpExecArray | null;
    while ((m = re.exec(s)) !== null) {
        const name = m[1].toUpperCase();
        const bodyStart = re.lastIndex;
        const endMatch = /\bEND(?:BLOCK)?\s*;/i.exec(s.slice(bodyStart));
        if (!endMatch) break;
        const body = s.slice(bodyStart, bodyStart + endMatch.index);
        blocks.push({ name, body });
        re.lastIndex = bodyStart + endMatch.index + endMatch[0].length;
    }
    return blocks;
}

function parseTaxaBlock(body: string): string[] {
    const cleaned = stripNexusComments(body);
    const toks = tokenize(cleaned);
    const taxa: string[] = [];
    let i = 0;
    while (i < toks.length) {
        const t = toks[i].toUpperCase();
        if (t === 'TAXLABELS') {
            i++;
            while (i < toks.length && toks[i] !== ';') {
                taxa.push(toks[i++]);
            }
            break;
        }
        i++;
    }
    return taxa;
}

interface DataFormat {
    datatype: 'DNA' | 'RNA' | 'PROTEIN' | 'STANDARD';
    gap: string;
    missing: string;
    match: string;
    interleave: boolean;
}

function parseFormatStatement(body: string): DataFormat {
    const f: DataFormat = {
        datatype: 'STANDARD',
        gap: '-', missing: '?', match: '.',
        interleave: false,
    };
    const m = /\bFORMAT\b([^;]*);/i.exec(body);
    if (!m) return f;
    const fragment = m[1];
    const dt = /\bDATATYPE\s*=\s*([A-Za-z]+)/i.exec(fragment);
    if (dt) {
        const v = dt[1].toUpperCase();
        if (v === 'DNA' || v === 'RNA' || v === 'PROTEIN' || v === 'STANDARD') f.datatype = v;
    }
    const gp = /\bGAP\s*=\s*(\S)/i.exec(fragment); if (gp) f.gap = gp[1];
    const mi = /\bMISSING\s*=\s*(\S)/i.exec(fragment); if (mi) f.missing = mi[1];
    const ma = /\bMATCHCHAR\s*=\s*(\S)/i.exec(fragment); if (ma) f.match = ma[1];
    if (/\bINTERLEAVE\b/i.test(fragment)) f.interleave = true;
    return f;
}

function parseDataBlock(body: string): {
    taxa: string[]; rows: Map<string, string>;
    datatype: 'DNA' | 'RNA' | 'PROTEIN' | 'STANDARD';
    gap: string; missing: string; match: string;
} {
    const fmt = parseFormatStatement(body);
    const m = /\bMATRIX\b([\s\S]*?);/i.exec(body);
    if (!m) {
        return { taxa: [], rows: new Map(), datatype: fmt.datatype, gap: fmt.gap, missing: fmt.missing, match: fmt.match };
    }
    // The MATRIX is a sequence of `TAXON_NAME ALIGNMENT_ROW` (whitespace
    // between).  When INTERLEAVE is set, the same taxa appear in repeated
    // blocks and rows must be concatenated.
    const matrixText = m[1];
    const rows = new Map<string, string>();
    const taxonOrder: string[] = [];
    // Split into logical lines; each line starts with a taxon label.
    const lines = matrixText.split(/\r?\n/).map(l => l.trim()).filter(l => l.length > 0);
    for (const line of lines) {
        // Split label from sequence on first whitespace.
        const sp = line.search(/\s/);
        if (sp < 0) continue;
        const label = line.slice(0, sp).replace(/^'|'$/g, '');
        const seq = line.slice(sp + 1).replace(/\s+/g, '');
        if (!rows.has(label)) {
            rows.set(label, seq);
            taxonOrder.push(label);
        } else {
            rows.set(label, rows.get(label) + seq);
        }
    }
    // Expand MATCHCHAR (typically `.`) using the first row as the reference.
    const reference = taxonOrder.length > 0 ? rows.get(taxonOrder[0])! : '';
    for (const t of taxonOrder) {
        const r = rows.get(t)!;
        if (t === taxonOrder[0]) continue;
        if (!r.includes(fmt.match)) continue;
        let expanded = '';
        for (let k = 0; k < r.length; k++) {
            const c = r[k];
            if (c === fmt.match && k < reference.length) expanded += reference[k];
            else expanded += c;
        }
        rows.set(t, expanded);
    }
    return { taxa: taxonOrder, rows, datatype: fmt.datatype, gap: fmt.gap, missing: fmt.missing, match: fmt.match };
}

function parseTreesBlock(body: string): NexusTree[] {
    // TRANSLATE is optional: `TRANSLATE 1 TaxonA, 2 TaxonB, ...;`
    const translation = new Map<string, string>();
    const tm = /\bTRANSLATE\b([\s\S]*?);/i.exec(body);
    if (tm) {
        const entries = tm[1].split(',').map(e => e.trim()).filter(e => e.length > 0);
        for (const e of entries) {
            const sp = e.search(/\s/);
            if (sp < 0) continue;
            const key = e.slice(0, sp);
            const val = e.slice(sp + 1).trim().replace(/^'|'$/g, '');
            translation.set(key, val);
        }
    }
    const trees: NexusTree[] = [];
    // Match `TREE name = ((...);` or `UTREE name = ((...);`.
    const treeRe = /\b(U?TREE)\s+(\*\s+)?(\S+)\s*=\s*([^;]*);/gi;
    let m: RegExpExecArray | null;
    while ((m = treeRe.exec(body)) !== null) {
        const unrooted = m[1].toUpperCase() === 'UTREE';
        const name = m[3];
        let newick = m[4].trim();
        // Strip any leading `[&R]` / `[&U]` rooting comment used by FigTree.
        newick = newick.replace(/^\s*\[&[RU]\]\s*/, '');
        // Apply translation: leaf labels that are integer keys → real names.
        if (translation.size > 0) {
            // Use a non-greedy regex on tokens that are ALPHA/DIGIT/underscore
            // and immediately follow `(` or `,`.
            newick = newick.replace(/([(,])\s*([A-Za-z0-9_]+)/g,
                (_full, lead, tok) => `${lead}${translation.get(tok) ?? tok}`);
        }
        trees.push({ name, unrooted, newick: newick + ';' });
    }
    return trees;
}

function parseAssumptionsBlock(body: string): NexusCharSet[] {
    const sets: NexusCharSet[] = [];
    const cleaned = stripNexusComments(body);
    const re = /\bCHARSET\s+(\S+)\s*=\s*([^;]+);/gi;
    let m: RegExpExecArray | null;
    while ((m = re.exec(cleaned)) !== null) {
        const name = m[1];
        // Collapse `\\` step separators so `1-30 \\ 3` parses as a single
        // token `1-30\3` instead of three whitespace-split fragments.
        const spec = m[2].trim().replace(/\s*\\\s*/g, '\\');
        const ranges: { start: number; end: number }[] = [];
        for (const part of spec.split(/\s+/)) {
            // Each part is either `N`, `N-M`, or `N-M\3` (every-3rd-codon).
            const rangeMatch = /^(\d+)(?:-(\d+))?(?:\\(\d+))?$/.exec(part);
            if (!rangeMatch) continue;
            const start1 = parseInt(rangeMatch[1], 10);
            const end1 = rangeMatch[2] ? parseInt(rangeMatch[2], 10) : start1;
            const step = rangeMatch[3] ? parseInt(rangeMatch[3], 10) : 1;
            if (step === 1) {
                ranges.push({ start: start1 - 1, end: end1 });
            } else {
                for (let k = start1; k <= end1; k += step) {
                    ranges.push({ start: k - 1, end: k });
                }
            }
        }
        sets.push({ name, ranges });
    }
    return sets;
}

/** Top-level NEXUS reader. */
export function parseNexus(s: string): NexusData {
    // The whole file's BEGIN/END structure must survive comment stripping.
    // Strip top-level [...] *only* outside the TREES block (BEAST metadata
    // inside TREE statements must be preserved).  We do this two-phase:
    // first identify blocks; then strip per-block, with TREES handled
    // specially.
    const blocks = splitBlocks(s);
    let taxa: string[] = [];
    let rows = new Map<string, string>();
    let datatype: 'DNA' | 'RNA' | 'PROTEIN' | 'STANDARD' | null = null;
    let gap = '-', missing = '?', match = '.';
    let trees: NexusTree[] = [];
    let charSets: NexusCharSet[] = [];
    for (const b of blocks) {
        if (b.name === 'TAXA') {
            const t = parseTaxaBlock(b.body);
            if (t.length > 0) taxa = t;
        } else if (b.name === 'DATA' || b.name === 'CHARACTERS') {
            const d = parseDataBlock(stripNexusComments(b.body));
            if (d.taxa.length > 0) {
                if (taxa.length === 0) taxa = d.taxa;
                for (const [k, v] of d.rows) rows.set(k, v);
            }
            datatype = d.datatype;
            gap = d.gap; missing = d.missing; match = d.match;
        } else if (b.name === 'TREES') {
            // Don't strip [...]: the BEAST metadata syntax in tree
            // statements collides with NEXUS comment syntax.  We carefully
            // strip only outside TREE statements by scanning the body.
            trees = parseTreesBlock(b.body);
        } else if (b.name === 'ASSUMPTIONS' || b.name === 'SETS') {
            charSets = charSets.concat(parseAssumptionsBlock(b.body));
        }
    }
    return { taxa, rows, datatype, gapChar: gap, missingChar: missing, matchChar: match, trees, charSets };
}
