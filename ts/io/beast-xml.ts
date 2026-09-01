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
    /** Sampling/birth dates if the XML has a `<date>` child; otherwise undefined. */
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
    /** The parsed XML DOM root.  The converter (`beast-import.ts`) walks this
     *  to inspect BEAST2 `spec=` attributes (tree priors, clock, site model)
     *  that don't fit the flat taxa/alignment/model summary above.  Present
     *  for every parse; `undefined` only if the input was empty. */
    root?: BeastXmlNode;
    /** Non-fatal date-parse problems (one per malformed `<date>` / date trait value).
     *  The converter surfaces these; a malformed date leaves `BeastTaxon.date` undefined
     *  rather than silently truncating it. */
    dateWarnings: string[];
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

/** Top-level BEAST XML reader.  Handles BOTH the BEAST1 tutorial shape
 *  (`<taxa>` / `<HKYModel>` / text-content `<sequence>`) AND the BEAST2 shape
 *  (`<data>` / `<sequence taxon= value=>` / `<trait traitname="date">`).  The
 *  raw DOM `root` is returned for the converter to inspect `spec=` attributes. */
export function parseBeastXML(s: string): ParsedBeastXML {
    const dateWarnings: string[] = [];
    /** Parse ONE date field.  Calendar `YYYY[-MM[-DD]]` converts to a decimal year via the same
     *  `parseSamplingDate` the `--dates` sidecar uses; a bare decimal year is unchanged.  A
     *  malformed value is recorded and yields `undefined` (never a `parseFloat` prefix truncation,
     *  which silently turned `2011-05-03` into `2011`). */
    const parseDateField = (taxonId: string, raw: string): number | undefined => {
        const r = parseSamplingDate(raw);
        if ('value' in r) return r.value;
        dateWarnings.push(`taxon '${taxonId}': ${r.error} — date ignored`);
        return undefined;
    };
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
                        const d = parseDateField(id, v);
                        if (d !== undefined) tx.date = d;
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
        const parsed = parseTraitSetValue(value);
        for (const [name, v] of parsed) {
            const tx = ensureTaxon(name);
            if (isDate) { const d = parseDateField(name, v); if (d !== undefined) tx.date = d; }
            else tx.attrs.set(traitname || 'trait', v);
        }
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
    return { taxa, alignments, newickTrees, models, root, dateWarnings };
}

/** Recursively collect every element matching `tagPredicate` (exported for
 *  the converter, which needs to walk the DOM `root` for `spec=` shapes). */
export function findAllNodes(node: BeastXmlNode, pred: (n: BeastXmlNode) => boolean, acc: BeastXmlNode[] = []): BeastXmlNode[] {
    if (pred(node)) acc.push(node);
    for (const c of node.children) findAllNodes(c, pred, acc);
    return acc;
}
