/**
 * Preserve the immutable input leaf rows of a FIXED-alignment run in its Stockholm output.
 *
 * The Electric Monk profile (`--electric-monk`) ingests gaps as all-ones MISSING observations for
 * the Felsenstein likelihood, so the in-memory history stores those cells as wildcard symbols.
 * Generic history serialization cannot tell a wildcard that came from an input gap from a genuine
 * observed ambiguity code, so every fixed gap was emitted as a residue: an input row `m--nld--a`
 * came back as `mXXnldXXa` in both `--samples` and the final output (issue #40).
 *
 * The alignment is FIXED in that profile, so the correct rows are exactly the ones that came in.
 * These helpers capture them by stable taxon NAME and put them back at serialization time. Tree,
 * branch, internal-node and scalar posterior output are untouched and stay sampled normally.
 *
 * The same file also carries {@link restoreObservedAmbiguities}, the warm-start counterpart: the
 * `init` guide pipeline needs base-alphabet indices, so it collapses every IUPAC degenerate code to
 * a representative base — and then serialized those guide-only representatives as the observed leaf
 * sequences, changing the data before inference (`MXLDA` was written out as `malda`, issue #41).
 *
 * Pure and browser-safe (no node builtins).
 */

/** A Stockholm sequence line: `name<whitespace>residues`. Excludes `#…` markup and `//`. */
const SEQ_LINE = /^(\S+)(\s+)(\S+)\s*$/;

/**
 * Collect each taxon's row from a Stockholm text, concatenating across interleaved blocks.
 *
 * `keepNames`, when given, restricts the result to those taxa (the caller passes the history's
 * LEAF names, so internal-node placeholder rows are not captured — those are genuinely sampled).
 */
export function fixedLeafRowsFromStockholm(
    stockholm: string,
    keepNames?: ReadonlySet<string>,
): Map<string, string> {
    const rows = new Map<string, string>();
    for (const raw of stockholm.split(/\r?\n/)) {
        const line = raw.trimEnd();
        if (line.length === 0 || line.startsWith('#') || line.startsWith('//')) continue;
        const m = SEQ_LINE.exec(line);
        if (m === null) continue;
        const [, name, , residues] = m;
        if (keepNames !== undefined && !keepNames.has(name)) continue;
        rows.set(name, (rows.get(name) ?? '') + residues);
    }
    return rows;
}

/**
 * Rewrite a generated Stockholm record so each captured taxon carries its ORIGINAL row.
 *
 * Column count is unchanged by construction (the alignment is fixed), so a length mismatch means
 * the assumption has broken — that throws rather than writing a silently corrupt alignment, which
 * is the failure mode this whole helper exists to prevent. The name's original padding is
 * preserved so the output stays column-aligned.
 */
export function restoreFixedLeafRows(stockholm: string, rows: ReadonlyMap<string, string>): string {
    if (rows.size === 0) return stockholm;
    // Track how much of each (possibly interleaved) row has been consumed.
    const used = new Map<string, number>();
    const out = stockholm.split(/\r?\n/).map((raw) => {
        const line = raw.trimEnd();
        if (line.length === 0 || line.startsWith('#') || line.startsWith('//')) return raw;
        const m = SEQ_LINE.exec(line);
        if (m === null) return raw;
        const [, name, gap, residues] = m;
        const full = rows.get(name);
        if (full === undefined) return raw;
        const from = used.get(name) ?? 0;
        const slice = full.slice(from, from + residues.length);
        if (slice.length !== residues.length) {
            throw new Error(
                `restoreFixedLeafRows: taxon '${name}' has ${full.length} input columns but the ` +
                `serialized record needs at least ${from + residues.length}; the alignment was ` +
                `expected to be fixed.`);
        }
        used.set(name, from + residues.length);
        return name + gap + slice;
    });
    return out.join('\n');
}

/**
 * Put the observed AMBIGUITY symbols back into a serialized warm-start alignment.
 *
 * `observed` maps each taxon to its UNGAPPED input residues in order. Walking the serialized row's
 * non-gap positions lines them up with that sequence — the warm start inserts gaps but never
 * reorders or drops observed residues — so position k of the row corresponds to observed residue k.
 *
 * Only positions whose ORIGINAL symbol is not a base-alphabet residue are rewritten: a genuine
 * residue is left exactly as serialized, so this cannot mask an unrelated discrepancy. The
 * substituted symbol takes the case of the character it replaces, matching the output's convention.
 *
 * A row with more non-gap characters than the taxon has observed residues throws, rather than
 * emitting a silently wrong sequence.
 */
export function restoreObservedAmbiguities(
    stockholm: string,
    observed: ReadonlyMap<string, string>,
    isBaseResidue: (ch: string) => boolean,
    isGap: (ch: string) => boolean,
): string {
    if (observed.size === 0) return stockholm;
    const used = new Map<string, number>();
    const out = stockholm.split(/\r?\n/).map((raw) => {
        const line = raw.trimEnd();
        if (line.length === 0 || line.startsWith('#') || line.startsWith('//')) return raw;
        const m = SEQ_LINE.exec(line);
        if (m === null) return raw;
        const [, name, gap, residues] = m;
        const orig = observed.get(name);
        if (orig === undefined) return raw;
        let k = used.get(name) ?? 0;
        let changed = false;
        const rebuilt = [...residues].map((ch) => {
            if (isGap(ch)) return ch;
            if (k >= orig.length) {
                throw new Error(
                    `restoreObservedAmbiguities: taxon '${name}' has ${orig.length} observed ` +
                    `residues but the serialized row has more; the warm start was expected to ` +
                    `preserve observed residues.`);
            }
            const o = orig[k++];
            if (isBaseResidue(o)) return ch;                     // ordinary residue: leave as-is
            changed = true;
            return ch === ch.toLowerCase() ? o.toLowerCase() : o.toUpperCase();
        }).join('');
        used.set(name, k);
        return changed ? name + gap + rebuilt : raw;
    });
    return out.join('\n');
}
