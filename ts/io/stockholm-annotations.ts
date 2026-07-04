/**
 * Stockholm per-column / per-node annotation CODEC.
 *
 * Stockholm alignment files carry four grains of generic markup, one per
 * "granularity" of the annotation.  This module is a clean, typed, symmetric
 * encoder/decoder for all four:
 *
 *   | line    | grain                        | payload                              |
 *   |---------|------------------------------|--------------------------------------|
 *   | `#=GF`  | per-FILE (whole alignment)   | `<feature> <value>`  (free-text)     |
 *   | `#=GC`  | per-COLUMN                   | `<feature> <aligned-string>`         |
 *   | `#=GS`  | per-SEQUENCE / per-node      | `<seqname> <feature> <value>`        |
 *   | `#=GR`  | per-RESIDUE = per-(node,col) | `<seqname> <feature> <aligned-string>` |
 *
 * A `#=GC` / `#=GR` *aligned-string* has exactly ONE character per alignment
 * column, so it lines up character-for-character with the sequence rows.  A
 * `#=GF` / `#=GS` *value* is free text (may contain spaces) but no newline.
 *
 * This is the read/write layer only.  It does NOT interpret the feature names,
 * does NOT touch the {@link import('../plugin-registry').OutputType} grid, and
 * does NOT wire into any plugin trace output — those are deliberately deferred.
 * The map back onto the plugin grid (for a later increment) is:
 * `scalar-posterior ↔ GF`, `site-* ↔ GC`, `node-* ↔ GS`, per-(node,column) ↔ GR.
 *
 * Relationship to {@link import('../leaf-annotations').leafAnnotationsFromStockholmGS}:
 * that reader decodes ONLY `#=GS` and resolves seqnames to tree Node ids for the
 * F1.6 leaf-annotation pipeline.  This codec is host-agnostic (string in, string
 * out, no tree / Node resolution) and covers all four grains; it generalises the
 * same `#=GS` parsing idiom.  The two are independent and non-overlapping.
 */

/**
 * A parsed / to-be-emitted bundle of Stockholm generic markup, one Map per grain.
 * Every field is optional; an empty bundle encodes to zero lines.
 *
 *  - `gf`: `feature → value`                — per-file annotations (`#=GF`).
 *  - `gc`: `feature → aligned-string`       — per-column annotations (`#=GC`);
 *          each string is one char per alignment column.
 *  - `gs`: `seqname → (feature → value)`    — per-sequence annotations (`#=GS`).
 *  - `gr`: `seqname → (feature → aligned-string)` — per-residue annotations
 *          (`#=GR`); each string is one char per alignment column.
 *
 * The reserved `#=GF NH` line (the Newick tree carrier consumed by
 * {@link import('../history').parseStockholm}) is STRUCTURAL, not descriptive:
 * it is never produced from `gf` on encode and is never captured into `gf` on
 * decode.  Put the tree through the History/Newick path, not through this codec.
 */
export interface StockholmAnnotations {
  /** Per-file `#=GF <feature> <value>`: `feature → value`. */
  gf?: Map<string, string>;
  /** Per-column `#=GC <feature> <aligned-string>`: `feature → aligned-string`. */
  gc?: Map<string, string>;
  /** Per-sequence `#=GS <seqname> <feature> <value>`: `seqname → feature → value`. */
  gs?: Map<string, Map<string, string>>;
  /** Per-residue `#=GR <seqname> <feature> <aligned-string>`: `seqname → feature → aligned-string`. */
  gr?: Map<string, Map<string, string>>;
}

/** The reserved `#=GF` feature that carries the Newick tree (never an annotation). */
const RESERVED_GF_TREE_FEATURE = 'NH';

/** True iff `s` contains no ASCII whitespace — required of every Stockholm
 *  token (feature name, seqname, aligned-string). */
function isToken(s: string): boolean {
  return s.length > 0 && !/\s/.test(s);
}

/** Assert a whitespace-free Stockholm token (feature / seqname / aligned-string). */
function assertToken(kind: string, what: string, s: string): void {
  if (!isToken(s)) {
    throw new Error(
      `Stockholm ${kind} ${what} must be a non-empty whitespace-free token, got ${JSON.stringify(s)}.`,
    );
  }
}

/** Assert a single-line free-text value (`#=GF` / `#=GS` payload): no newline. */
function assertValue(kind: string, s: string): void {
  if (/[\r\n]/.test(s)) {
    throw new Error(`Stockholm ${kind} value must not contain a newline, got ${JSON.stringify(s)}.`);
  }
}

/**
 * Assert an aligned-string (`#=GC` / `#=GR` payload) is a whitespace-free token
 * of the expected per-column width.  When `columnCount` is supplied the length
 * is checked to be exactly `columnCount` (one character per alignment column);
 * when omitted only the token constraint is enforced.
 */
function assertAlignedString(
  kind: string,
  label: string,
  s: string,
  columnCount?: number,
): void {
  assertToken(kind, `${label} aligned-string`, s);
  if (columnCount !== undefined && s.length !== columnCount) {
    throw new Error(
      `Stockholm ${kind} ${label} aligned-string has width ${s.length} but the alignment has ` +
      `${columnCount} column(s); a #=GC/#=GR string must be exactly one character per column.`,
    );
  }
}

/**
 * Encode a {@link StockholmAnnotations} bundle into Stockholm markup lines
 * (no trailing newline on each; join with `'\n'`).  Lines are emitted in a
 * canonical, valid Stockholm order: all `#=GF`, then `#=GS`, then `#=GR`,
 * then `#=GC`.  Within each grain, Map iteration order (insertion order) is
 * preserved, so encode is deterministic.
 *
 * When `columnCount` is supplied, every `#=GC` / `#=GR` aligned-string is
 * validated to be EXACTLY `columnCount` characters (throws otherwise) — pass
 * the number of MSA columns to guarantee the markup lines up with the
 * sequence rows.  Feature names and seqnames are validated to be
 * whitespace-free tokens; free-text `#=GF` / `#=GS` values are validated to
 * be single-line.  A reserved `NH` key in `gf` is rejected (it is the tree
 * carrier, not an annotation).
 *
 * @param ann          The annotation bundle (any subset of the four grains).
 * @param columnCount  Optional exact per-column width for `#=GC` / `#=GR`
 *                     aligned-strings (typically the MSA column count).
 * @returns            An array of `#=GF` / `#=GS` / `#=GR` / `#=GC` lines.
 */
export function encodeStockholmAnnotationLines(
  ann: StockholmAnnotations,
  columnCount?: number,
): string[] {
  const lines: string[] = [];

  // #=GF <feature> <value>
  if (ann.gf) {
    for (const [feature, value] of ann.gf) {
      if (feature === RESERVED_GF_TREE_FEATURE) {
        throw new Error(
          `Stockholm #=GF feature '${RESERVED_GF_TREE_FEATURE}' is reserved for the Newick tree ` +
          `and cannot be emitted as an annotation; route the tree through the History path instead.`,
        );
      }
      assertToken('#=GF', 'feature', feature);
      assertValue('#=GF', value);
      lines.push(`#=GF ${feature} ${value}`);
    }
  }

  // #=GS <seqname> <feature> <value>
  if (ann.gs) {
    for (const [seqname, byFeature] of ann.gs) {
      assertToken('#=GS', 'seqname', seqname);
      for (const [feature, value] of byFeature) {
        assertToken('#=GS', 'feature', feature);
        assertValue('#=GS', value);
        lines.push(`#=GS ${seqname} ${feature} ${value}`);
      }
    }
  }

  // #=GR <seqname> <feature> <aligned-string>
  if (ann.gr) {
    for (const [seqname, byFeature] of ann.gr) {
      assertToken('#=GR', 'seqname', seqname);
      for (const [feature, aligned] of byFeature) {
        assertToken('#=GR', 'feature', feature);
        assertAlignedString('#=GR', `${seqname}/${feature}`, aligned, columnCount);
        lines.push(`#=GR ${seqname} ${feature} ${aligned}`);
      }
    }
  }

  // #=GC <feature> <aligned-string>
  if (ann.gc) {
    for (const [feature, aligned] of ann.gc) {
      assertToken('#=GC', 'feature', feature);
      assertAlignedString('#=GC', feature, aligned, columnCount);
      lines.push(`#=GC ${feature} ${aligned}`);
    }
  }

  return lines;
}

/**
 * Decode all Stockholm generic-markup lines out of a raw Stockholm text into a
 * typed {@link StockholmAnnotations} bundle.  Non-markup lines (the header,
 * sequence rows, `//` footer) are ignored, so this is safe to run on a whole
 * Stockholm file, on a fragment, or on the output of
 * {@link encodeStockholmAnnotationLines}.
 *
 * Semantics of REPEATED markup for the same key (Stockholm interleaved /
 * wrapped blocks):
 *   - `#=GC` / `#=GR`: aligned-string fragments are CONCATENATED in file order
 *     (a wrapped column string is reassembled).
 *   - `#=GF` / `#=GS`: free-text values are joined with a single space in file
 *     order (a wrapped free-text field is reassembled).
 * {@link encodeStockholmAnnotationLines} never emits duplicates, so an
 * encode→decode round-trip is unaffected by this rule.
 *
 * The reserved `#=GF NH` (tree) line is NOT captured into `gf` — it is the
 * structural tree carrier, decoded by
 * {@link import('../history').parseStockholm}, not a descriptive annotation.
 *
 * @param stockholmText  Raw Stockholm file (or fragment) text.
 * @returns              The decoded annotation bundle.  A grain's Map is present
 *                       only if at least one line of that grain was found.
 */
export function decodeStockholmAnnotations(stockholmText: string): StockholmAnnotations {
  const ann: StockholmAnnotations = {};

  const appendGc = (feature: string, aligned: string) => {
    const gc = (ann.gc ??= new Map<string, string>());
    gc.set(feature, (gc.get(feature) ?? '') + aligned);
  };
  const appendGr = (seqname: string, feature: string, aligned: string) => {
    const gr = (ann.gr ??= new Map<string, Map<string, string>>());
    let byFeature = gr.get(seqname);
    if (!byFeature) { byFeature = new Map<string, string>(); gr.set(seqname, byFeature); }
    byFeature.set(feature, (byFeature.get(feature) ?? '') + aligned);
  };
  const appendGf = (feature: string, value: string) => {
    const gf = (ann.gf ??= new Map<string, string>());
    const prior = gf.get(feature);
    gf.set(feature, prior === undefined ? value : `${prior} ${value}`);
  };
  const appendGs = (seqname: string, feature: string, value: string) => {
    const gs = (ann.gs ??= new Map<string, Map<string, string>>());
    let byFeature = gs.get(seqname);
    if (!byFeature) { byFeature = new Map<string, string>(); gs.set(seqname, byFeature); }
    const prior = byFeature.get(feature);
    byFeature.set(feature, prior === undefined ? value : `${prior} ${value}`);
  };

  for (const rawLine of stockholmText.split(/\r?\n/)) {
    // #=GS <seqname> <feature> <value>   (value = remainder, may contain spaces)
    let m = rawLine.match(/^#=GS\s+(\S+)\s+(\S+)\s+(.*)$/);
    if (m) { appendGs(m[1], m[2], m[3].trim()); continue; }
    // #=GR <seqname> <feature> <aligned-string>
    m = rawLine.match(/^#=GR\s+(\S+)\s+(\S+)\s+(\S+)\s*$/);
    if (m) { appendGr(m[1], m[2], m[3]); continue; }
    // #=GC <feature> <aligned-string>
    m = rawLine.match(/^#=GC\s+(\S+)\s+(\S+)\s*$/);
    if (m) { appendGc(m[1], m[2]); continue; }
    // #=GF <feature> <value>   (skip the reserved NH tree carrier)
    m = rawLine.match(/^#=GF\s+(\S+)\s+(.*)$/);
    if (m) {
      if (m[1] === RESERVED_GF_TREE_FEATURE) continue;
      appendGf(m[1], m[2].trim());
      continue;
    }
  }

  return ann;
}
