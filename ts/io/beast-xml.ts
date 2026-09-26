/**
 * Minimal BEAST XML import (read-only, partial coverage).
 *
 * The goal is to round-trip the BEAST tutorial example shape — taxa,
 * alignment, and the basic substitution-model + site-model + clock
 * fragments — well enough that downstream code can rebuild a
 * `History` and read off the model.  Full BEAST coverage is out of
 * scope and tracked under F1.1 in `doc/plans/roadmap.md`.
 *
 * Supported elements (with the `id` and IUPAC/sequence content
 * accessors that come up in practice):
 *
 *   <taxa id="taxa">                         → list of taxon ids
 *     <taxon id="A"/>
 *     <taxon id="B"/>
 *   </taxa>
 *
 *   <alignment id="alignment" dataType="nucleotide">
 *     <sequence>
 *       <taxon idref="A"/>
 *       ACGTACGT
 *     </sequence>
 *     …
 *   </alignment>
 *
 *   <newick id="startingTree">(A:0.1,B:0.2);</newick>     (optional)
 *
 *   <HKYModel id="hky"> …  kappa <parameter value="2.0"/> </HKYModel>
 *   <GTRModel id="gtr"> … relative rates </GTRModel>
 *   <yangCodonModel /> etc. (recognised, not parsed in detail)
 *
 * The parser is regex / state-machine based; we deliberately avoid a
 * full XML dependency.  Comments (`<!-- ... -->`) and processing
 * instructions (`<? ... ?>`) are stripped first.
 */

import { parseSamplingDate } from './decimal-year';

export interface BeastTaxon {
    id: string;
    /** Sampling date as a FORWARD decimal year (larger = more recent) if the XML has a `<date>`
     *  child or a date TraitSet entry; otherwise undefined.  Calendar strings are converted via
     *  {@link parseBeastDate}; a BACKWARD (age-before-present) value `a` is stored as `-a`, which
     *  preserves every tip's relative age under EvolMoves' `--dates` convention (most recent tip
     *  = age 0). */
    date?: number;
    /** F1.6 — per-taxon `<attr name=… value=…/>` annotations (e.g. a
     *  sampling location / host / deme), keyed by the attr's `name`.
     *  Empty when the taxon has no `<attr>` children.  Consumed by the
     *  leaf-annotation readers (`leafAnnotationsFromBeastTaxa`). */
    attrs: Map<string, string>;
}

export interface BeastAlignment {
    id: string;
    dataType: string;
    /** Per-taxon aligned sequence (gap character is `-` per BEAST convention). */
    rows: Map<string, string>;
}

export interface BeastModelFragment {
    kind: string;           // 'hky' | 'gtr' | 'jc' | 'wag' | 'lg' | etc.
    id: string;
    params: Map<string, number[]>;
}

export interface ParsedBeastXML {
    taxa: BeastTaxon[];
    alignments: BeastAlignment[];
    /** Plain-Newick text from `<newick>` elements, in document order. */
    newickTrees: string[];
    models: BeastModelFragment[];
    /** Human-readable notes about how tip dates were interpreted (e.g. backward ages negated,
     *  non-year units rescaled).  The converter surfaces these as warnings. */
    dateNotes: string[];
    /** The parsed XML DOM root.  The converter (`beast-import.ts`) walks this
     *  to inspect BEAST2 `spec=` attributes (tree priors, clock, site model)
     *  that don't fit the flat taxa/alignment/model summary above.  Present
     *  for every parse; `undefined` only if the input was empty. */
    root?: BeastXmlNode;
}

/** A parsed XML element (the converter inspects `spec=` attributes on these). */
export interface BeastXmlNode {
    tag: string;
    attrs: Map<string, string>;
    text: string;
    children: BeastXmlNode[];
}

function stripComments(s: string): string {
    return s.replace(/<!--[\s\S]*?-->/g, '').replace(/<\?[\s\S]*?\?>/g, '');
}

interface XmlNode {
    tag: string;
    attrs: Map<string, string>;
    text: string;
    children: XmlNode[];
}

/**
 * Recursive-descent XML tokeniser sufficient for the BEAST element
 * shapes above.  Does not support DTDs, namespaces, CDATA, or entity
 * references beyond the standard five (`&lt; &gt; &amp; &quot; &apos;`).
 */
function parseXml(s: string): XmlNode {
    let i = 0;
    function skipWs() { while (i < s.length && /\s/.test(s[i])) i++; }
    function readName(): string {
        let buf = '';
        while (i < s.length && /[A-Za-z0-9_:\-]/.test(s[i])) buf += s[i++];
        return buf;
    }
    function readAttrs(): { attrs: Map<string, string>; selfClosing: boolean } {
        const attrs = new Map<string, string>();
        let selfClosing = false;
        while (i < s.length) {
            skipWs();
            if (s[i] === '/' && s[i + 1] === '>') { selfClosing = true; i += 2; return { attrs, selfClosing }; }
            if (s[i] === '>') { i++; return { attrs, selfClosing }; }
            const name = readName();
            if (!name) { i++; continue; }
            skipWs();
            if (s[i] !== '=') { attrs.set(name, ''); continue; }
            i++; skipWs();
            const q = s[i];
            if (q !== '"' && q !== "'") { attrs.set(name, ''); continue; }
            i++;
            let val = '';
            while (i < s.length && s[i] !== q) val += s[i++];
            i++;
            attrs.set(name, decodeEntities(val));
        }
        return { attrs, selfClosing };
    }
    function readNode(): XmlNode {
        if (s[i] !== '<') throw new Error(`expected '<' at ${i}`);
        i++;
        const tag = readName();
        const { attrs, selfClosing } = readAttrs();
        const node: XmlNode = { tag, attrs, text: '', children: [] };
        if (selfClosing) return node;
        // Read children + interleaved text until we hit </tag>
        let textBuf = '';
        while (i < s.length) {
            if (s[i] === '<') {
                if (s[i + 1] === '/') {
                    // Closing tag
                    i += 2;
                    readName();   // consume name
                    while (i < s.length && s[i] !== '>') i++;
                    i++;
                    node.text += textBuf;
                    return node;
                }
                if (textBuf.trim().length > 0) node.text += textBuf;
                textBuf = '';
                const child = readNode();
                node.children.push(child);
            } else {
                textBuf += s[i++];
            }
        }
        node.text += textBuf;
        return node;
    }
    function decodeEntities(t: string): string {
        return t
            .replace(/&lt;/g, '<').replace(/&gt;/g, '>')
            .replace(/&amp;/g, '&').replace(/&quot;/g, '"').replace(/&apos;/g, "'");
    }
    // Find the root element.
    skipWs();
    while (i < s.length && s[i] !== '<') i++;
    return readNode();
}

/** Recursively collect every element matching `tagPredicate`. */
function findAll(node: XmlNode, tagPredicate: (tag: string) => boolean, acc: XmlNode[] = []): XmlNode[] {
    if (tagPredicate(node.tag)) acc.push(node);
    for (const c of node.children) findAll(c, tagPredicate, acc);
    return acc;
}

function parseModelFragment(node: XmlNode, kind: string): BeastModelFragment {
    const params = new Map<string, number[]>();
    // Recursively collect every <parameter> with a value attribute under
    // the model element, qualifying the key with its parent path so two
    // distinct nested parameters don't collide on `id` alone.
    function walk(n: XmlNode, path: string) {
        for (const c of n.children) {
            const here = path.length > 0 ? `${path}/${c.tag}` : c.tag;
            if (c.tag === 'parameter') {
                const id = c.attrs.get('id') ?? c.attrs.get('name') ?? c.tag;
                const value = c.attrs.get('value');
                if (value !== undefined) params.set(`${path}/${id}`, value.split(/\s+/).map(parseFloat));
            }
            walk(c, here);
        }
    }
    walk(node, node.tag);
    return { kind, id: node.attrs.get('id') ?? kind, params };
}

/** The short attribute of a BEAST2 `spec=` value (its final dotted component,
 *  lower-cased).  `beast.evolution.substitutionmodel.GTR` → `gtr`.  BEAST2
 *  attaches the model class on `spec`, not the element tag, so most of the
 *  converter's discrimination keys off this. */
export function specLeaf(spec: string | undefined): string {
    if (!spec) return '';
    const parts = spec.split('.');
    return (parts[parts.length - 1] ?? '').toLowerCase();
}

/** Split a BEAST2 `<trait ... value="A=x,B=y,...">` traitset value into a
 *  taxon→value map.  Whitespace and a trailing comma are tolerated. */
export function parseTraitSetValue(value: string): Map<string, string> {
    const out = new Map<string, string>();
    for (const raw of value.split(',')) {
        const eq = raw.indexOf('=');
        if (eq < 0) continue;
        const name = raw.slice(0, eq).trim();
        const v = raw.slice(eq + 1).trim();
        if (name) out.set(name, v);
    }
    return out;
}

/** How one BEAST date value should be read (from the `<date>` / TraitSet attributes). */
export interface BeastDateContext {
    /** BEAST2 TraitSet `dateFormat` (Java SimpleDateFormat subset: `y`, `M`, `d` fields). */
    dateFormat?: string;
    /** `year(s)` (default) / `month(s)` / `day(s)` — the unit of a NUMERIC value. */
    units?: string;
    /** True for `date-backward` traits / `direction="backwards"` dates: the value is an AGE
     *  before present, not a calendar date. */
    backward?: boolean;
    /** Where the value came from, for error messages (e.g. `taxon 'A'`). */
    where: string;
}

const NUMERIC_DATE_RE = /^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$/;
const ISO_DATE_RE = /^\d{4}-\d{1,2}(?:-\d{1,2})?$/;
const MONTH_NAMES = ['jan', 'feb', 'mar', 'apr', 'may', 'jun', 'jul', 'aug', 'sep', 'oct', 'nov', 'dec'];

function unitScale(units: string | undefined, where: string): number {
    const u = (units ?? 'years').trim().toLowerCase();
    if (u === '' || u === 'year' || u === 'years') return 1;
    if (u === 'month' || u === 'months') return 1 / 12;
    if (u === 'day' || u === 'days') return 1 / 365.25;
    throw new Error(`BEAST import: unsupported date units '${units}' for ${where} (expected years, months or days).`);
}

/** Parse `raw` against a Java SimpleDateFormat-style pattern using only `y`/`M`/`d` fields
 *  (e.g. `dd/MM/yyyy`, `yyyy-M-dd`, `d MMM yyyy`) into an ISO `YYYY[-MM[-DD]]` string. */
function applyDateFormat(raw: string, fmt: string, where: string): string {
    let re = '^';
    const fields: ('y' | 'M' | 'MMM' | 'd')[] = [];
    for (let i = 0; i < fmt.length;) {
        const c = fmt[i];
        let j = i;
        while (j < fmt.length && fmt[j] === c) j++;
        const run = j - i;
        if (c === 'y') {
            if (run !== 4 && run !== 1) {
                throw new Error(`BEAST import: dateFormat '${fmt}' for ${where} uses a ${run}-digit year; only 4-digit years are supported.`);
            }
            re += '(\\d{4})'; fields.push('y');
        } else if (c === 'M') {
            if (run >= 3) { re += '([A-Za-z]+)'; fields.push('MMM'); } else { re += '(\\d{1,2})'; fields.push('M'); }
        } else if (c === 'd') {
            re += '(\\d{1,2})'; fields.push('d');
        } else if (/[A-Za-z]/.test(c)) {
            throw new Error(`BEAST import: dateFormat '${fmt}' for ${where} uses the unsupported field '${c}' (only y, M, d are supported).`);
        } else {
            re += fmt.slice(i, j).replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
        }
        i = j;
    }
    const m = new RegExp(re + '$').exec(raw);
    if (!m) throw new Error(`BEAST import: date '${raw}' for ${where} does not match dateFormat '${fmt}'.`);
    let y: string | undefined, mo: string | undefined, d: string | undefined;
    fields.forEach((f, k) => {
        const v = m[k + 1];
        if (f === 'y') y = v;
        else if (f === 'd') d = v;
        else if (f === 'M') mo = v;
        else {
            const idx = MONTH_NAMES.indexOf(v.slice(0, 3).toLowerCase());
            if (idx < 0) throw new Error(`BEAST import: unrecognised month name '${v}' in date '${raw}' for ${where}.`);
            mo = String(idx + 1);
        }
    });
    if (y === undefined) throw new Error(`BEAST import: dateFormat '${fmt}' for ${where} has no year field.`);
    if (d !== undefined && mo === undefined) throw new Error(`BEAST import: dateFormat '${fmt}' for ${where} has a day but no month.`);
    return [y, mo, d].filter((x) => x !== undefined).join('-');
}

/**
 * Convert one BEAST tip-date value to a FORWARD decimal year (see {@link BeastTaxon.date}).
 *
 *  - A numeric value is a decimal year (forward), or an AGE if `backward`; `units` rescales a
 *    month/day-valued number to years.  A backward age `a` becomes `-a`.
 *  - A calendar string (`2011-05-03`, `2011-05`, or anything matching the TraitSet `dateFormat`)
 *    goes through the same calendar→decimal-year conversion as `--dates` sidecars
 *    ({@link parseSamplingDate}), preserving the within-year position.
 *
 * THROWS (never truncates) on an unparseable value, unsupported units / dateFormat, or a
 * calendar string on a backward (age) trait.
 */
export function parseBeastDate(raw: string, ctx: BeastDateContext): number {
    const s = raw.trim();
    const fmt = ctx.dateFormat?.trim();
    const numeric = NUMERIC_DATE_RE.test(s);
    const isoLike = ISO_DATE_RE.test(s);
    // The TraitSet dateFormat is honoured when it matches the value.  A value it does NOT match
    // falls back to a plain number or an unambiguous ISO date (BEAUti often attaches a default
    // dateFormat to purely numeric dates); anything else is an error.
    let iso: string | undefined;
    if (fmt && /[yMd]/.test(fmt) && !ctx.backward) {
        try { iso = applyDateFormat(s, fmt, ctx.where); } catch (e) { if (!numeric && !isoLike) throw e; }
    }
    if (iso === undefined && numeric) {
        const n = parseFloat(s) * unitScale(ctx.units, ctx.where);
        return ctx.backward ? -n : n;
    }
    if (ctx.backward) {
        throw new Error(`BEAST import: date '${raw}' for ${ctx.where} is a calendar string on a backward (age-before-present) date trait; expected a number.`);
    }
    if (iso === undefined) iso = s;
    const r = parseSamplingDate(iso);
    if ('error' in r) {
        throw new Error(`BEAST import: cannot parse date '${raw}' for ${ctx.where}: ${r.error}.`);
    }
    return r.value;
}

/** Top-level BEAST XML reader.  Handles BOTH the BEAST1 tutorial shape
 *  (`<taxa>` / `<HKYModel>` / text-content `<sequence>`) AND the BEAST2 shape
 *  (`<data>` / `<sequence taxon= value=>` / `<trait traitname="date">`).  The
 *  raw DOM `root` is returned for the converter to inspect `spec=` attributes. */
export function parseBeastXML(s: string): ParsedBeastXML {
    const cleaned = stripComments(s);
    const root = parseXml(cleaned);
    // ---- Taxa (BEAST1 <taxa><taxon .../> with <date>/<attr> children) ----
    const taxaBlocks = findAll(root, t => t === 'taxa');
    const taxa: BeastTaxon[] = [];
    const taxaById = new Map<string, BeastTaxon>();
    const ensureTaxon = (id: string): BeastTaxon => {
        let t = taxaById.get(id);
        if (!t) { t = { id, attrs: new Map<string, string>() }; taxaById.set(id, t); taxa.push(t); }
        return t;
    };
    const dateNotes: string[] = [];
    let sawForward = false, sawBackward = false;
    const noteDirection = (backward: boolean) => { if (backward) sawBackward = true; else sawForward = true; };
    for (const b of taxaBlocks) {
        for (const child of b.children) {
            if (child.tag !== 'taxon') continue;
            const id = child.attrs.get('id') ?? child.attrs.get('idref');
            if (!id) continue;
            const tx = ensureTaxon(id);
            for (const sub of child.children) {
                if (sub.tag === 'date') {
                    const v = sub.attrs.get('value');
                    if (v !== undefined) {
                        const backward = /^back/i.test(sub.attrs.get('direction') ?? '');
                        noteDirection(backward);
                        tx.date = parseBeastDate(v, {
                            units: sub.attrs.get('units'), backward, where: `taxon '${id}'`,
                        });
                    }
                } else if (sub.tag === 'attr') {
                    // BEAST1 per-taxon annotation: <attr name="location" value="US"/>
                    // (value may be an attribute or the element's text content).
                    const name = sub.attrs.get('name');
                    if (name !== undefined) tx.attrs.set(name, sub.attrs.get('value') ?? sub.text.trim());
                }
            }
        }
    }
    // ---- Alignments (BEAST1 <alignment> text-content OR BEAST2 <data>/<alignment> value=) ----
    const alignmentBlocks = findAll(root, t => t === 'alignment' || t === 'data');
    const alignments: BeastAlignment[] = [];
    const seenAlnIds = new Set<string>();
    for (const b of alignmentBlocks) {
        // A BEAST2 <data idref="..."/> reference carries no sequences — skip it.
        const seqs = b.children.filter(c => c.tag === 'sequence');
        if (seqs.length === 0) continue;
        const id = b.attrs.get('id') ?? '';
        if (id && seenAlnIds.has(id)) continue;
        if (id) seenAlnIds.add(id);
        const dataType = b.attrs.get('dataType') ?? '';
        const rows = new Map<string, string>();
        for (const seq of seqs) {
            // BEAST2: <sequence taxon="A" value="ACGT"/>.  BEAST1: <sequence><taxon idref="A"/>ACGT</sequence>.
            let taxonRef = seq.attrs.get('taxon') ?? '';
            for (const sub of seq.children) {
                if (sub.tag === 'taxon') taxonRef = sub.attrs.get('idref') ?? sub.attrs.get('id') ?? taxonRef;
            }
            const payload = (seq.attrs.get('value') ?? seq.text).replace(/\s+/g, '');
            if (taxonRef && payload) {
                rows.set(taxonRef, payload);
                ensureTaxon(taxonRef);   // BEAST2 declares taxa implicitly via the sequences
            }
        }
        alignments.push({ id, dataType, rows });
    }
    // ---- BEAST2 trait sets: <trait traitname="date|..." value="A=x,B=y"> ----
    // `traitname="date"` (or a spec/id containing "date") fills BeastTaxon.date;
    // any other traitname becomes a per-taxon attr (e.g. deme / location).
    for (const tr of findAll(root, t => t === 'trait')) {
        const value = tr.attrs.get('value');
        if (value === undefined) continue;
        const traitname = tr.attrs.get('traitname') ?? tr.attrs.get('name') ?? '';
        const id = tr.attrs.get('id') ?? '';
        const isDate = /date/i.test(traitname) || /date/i.test(id);
        // BEAST2 TraitSet: `date` / `date-forward` = calendar dates; `date-backward` = ages before
        // present.  `dateFormat` / `units` say how to read each value.
        const backward = isDate && /backward/i.test(traitname);
        if (isDate) noteDirection(backward);
        const parsed = parseTraitSetValue(value);
        for (const [name, v] of parsed) {
            const tx = ensureTaxon(name);
            if (isDate) {
                tx.date = parseBeastDate(v, {
                    dateFormat: tr.attrs.get('dateFormat'), units: tr.attrs.get('units'),
                    backward, where: `taxon '${name}' (trait '${traitname || id}')`,
                });
            } else tx.attrs.set(traitname || 'trait', v);
        }
    }
    if (sawForward && sawBackward) {
        throw new Error('BEAST import: the XML mixes forward dates and backward (age-before-present) dates; cannot combine them into one tip-date timeline.');
    }
    if (sawBackward) {
        dateNotes.push('Tip dates are BACKWARD ages (before present); written to dates.tsv as negated values (-age) so relative tip ages are preserved (EvolMoves sets the most recent tip to age 0).');
    }
    // ---- Trees (<newick> text, or <tree> with an inline Newick child) ----
    const newickEls = findAll(root, t => t === 'newick');
    const newickTrees: string[] = [];
    for (const el of newickEls) {
        const t = el.text.trim();
        if (t.length > 0) newickTrees.push(t);
    }
    // BEAST2 <tree spec="..."><trait .../></tree> is a random starting tree with no
    // Newick text; a fixed starting tree is <tree ...>((A,B),C);</tree> or a
    // newick attribute.  Only capture actual Newick strings.
    for (const el of findAll(root, t => t === 'tree' || t === 'stateNode')) {
        const na = el.attrs.get('newick');
        if (na && na.trim().length > 0) { newickTrees.push(na.trim()); continue; }
        const t = el.text.trim();
        if (/^\(.*\)\s*;?\s*$/.test(t)) newickTrees.push(t);
    }
    // ---- Model fragments (BEAST1 <HKYModel> etc.) ----
    const modelKinds = ['HKYModel', 'GTRModel', 'JCModel', 'TN93Model',
        'WAGModel', 'LGModel', 'JTTModel', 'yangCodonModel'];
    const models: BeastModelFragment[] = [];
    for (const k of modelKinds) {
        for (const el of findAll(root, t => t === k)) {
            models.push(parseModelFragment(el, k.replace('Model', '').toLowerCase()));
        }
    }
    return { taxa, alignments, newickTrees, models, dateNotes, root };
}

/** Recursively collect every element matching `tagPredicate` (exported for
 *  the converter, which needs to walk the DOM `root` for `spec=` shapes). */
export function findAllNodes(node: BeastXmlNode, pred: (n: BeastXmlNode) => boolean, acc: BeastXmlNode[] = []): BeastXmlNode[] {
    if (pred(node)) acc.push(node);
    for (const c of node.children) findAllNodes(c, pred, acc);
    return acc;
}
