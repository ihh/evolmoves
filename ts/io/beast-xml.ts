/**
 * Minimal BEAST XML import (read-only, partial coverage).
 *
 * The goal is to round-trip the BEAST tutorial example shape — taxa,
 * alignment, and the basic substitution-model + site-model + clock
 * fragments — well enough that downstream code can rebuild a
 * `History` and read off the model.  Full BEAST coverage is out of
 * scope and tracked under F1.1 in `doc/plans/competitive-platform-roadmap.md`.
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

/** Top-level BEAST XML reader. */
export function parseBeastXML(s: string): ParsedBeastXML {
    const cleaned = stripComments(s);
    const root = parseXml(cleaned);
    // Taxa
    const taxaBlocks = findAll(root, t => t === 'taxa');
    const taxa: BeastTaxon[] = [];
    const seenTaxa = new Set<string>();
    for (const b of taxaBlocks) {
        for (const child of b.children) {
            if (child.tag !== 'taxon') continue;
            const id = child.attrs.get('id');
            if (!id || seenTaxa.has(id)) continue;
            seenTaxa.add(id);
            let date: number | undefined;
            const attrs = new Map<string, string>();
            for (const sub of child.children) {
                if (sub.tag === 'date') {
                    const v = sub.attrs.get('value');
                    if (v !== undefined) date = parseFloat(v);
                } else if (sub.tag === 'attr') {
                    // F1.6 — BEAST per-taxon annotation: <attr name="location" value="US"/>
                    // (value may be an attribute or the element's text content).
                    const name = sub.attrs.get('name');
                    if (name !== undefined) {
                        const v = sub.attrs.get('value') ?? sub.text.trim();
                        attrs.set(name, v);
                    }
                }
            }
            taxa.push({ id, date, attrs });
        }
    }
    // Alignments
    const alignmentBlocks = findAll(root, t => t === 'alignment');
    const alignments: BeastAlignment[] = [];
    for (const b of alignmentBlocks) {
        const id = b.attrs.get('id') ?? '';
        const dataType = b.attrs.get('dataType') ?? '';
        const rows = new Map<string, string>();
        for (const seq of b.children) {
            if (seq.tag !== 'sequence') continue;
            let taxonRef = '';
            let payload = '';
            for (const sub of seq.children) {
                if (sub.tag === 'taxon') {
                    taxonRef = sub.attrs.get('idref') ?? sub.attrs.get('id') ?? '';
                }
            }
            payload = seq.text.replace(/\s+/g, '');
            if (taxonRef && payload) rows.set(taxonRef, payload);
        }
        alignments.push({ id, dataType, rows });
    }
    // Trees (BEAST uses <newick id="…">…</newick>).
    const newickEls = findAll(root, t => t === 'newick' || t === 'tree');
    const newickTrees: string[] = [];
    for (const el of newickEls) {
        const t = el.text.trim();
        if (t.length > 0) newickTrees.push(t);
    }
    // Model fragments.
    const modelKinds = ['HKYModel', 'GTRModel', 'JCModel', 'TN93Model',
        'WAGModel', 'LGModel', 'JTTModel', 'yangCodonModel'];
    const models: BeastModelFragment[] = [];
    for (const k of modelKinds) {
        for (const el of findAll(root, t => t === k)) {
            models.push(parseModelFragment(el, k.replace('Model', '').toLowerCase()));
        }
    }
    return { taxa, alignments, newickTrees, models };
}
