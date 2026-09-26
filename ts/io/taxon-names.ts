/**
 * Taxon-identifier safety check for input alignments.
 *
 * Prepared analyses embed a Newick tree (`#=GF NH`) built from the input taxon names, and the
 * Newick writer (`tree.ts:treeToNewick`) emits names verbatim while the reader does not support
 * quoted labels.  A name containing a Newick metacharacter would therefore be re-read as tree
 * syntax (e.g. `A:one` → leaf `A` with branch length `one`), silently changing taxon identity.
 * Rather than quote/escape (which the parser cannot read back), such names are REJECTED at ingest
 * with a message naming the offending identifier.
 *
 * Browser-safe (no imports) — used by both the CLI input path and the web data-entry panel.
 */

/** Characters that are Newick syntax (plus the quote character, which the reader cannot parse). */
export const NEWICK_METACHARACTERS = "():,;[]'";

/** The first Newick-unsafe character in `name` (a metacharacter or whitespace), else undefined. */
export function newickUnsafeChar(name: string): string | undefined {
    for (const ch of name) {
        if (NEWICK_METACHARACTERS.includes(ch) || /\s/.test(ch)) return ch;
    }
    return undefined;
}

function describeChar(ch: string): string {
    if (ch === ' ') return 'a space';
    if (/\s/.test(ch)) return 'whitespace';
    return `'${ch}'`;
}

/**
 * Throw a clear error if any taxon identifier contains a Newick metacharacter (`( ) : , ; [ ] '`)
 * or whitespace.  The message names the first offending identifier.
 */
export function assertNewickSafeTaxonNames(names: Iterable<string>): void {
    for (const name of names) {
        const ch = newickUnsafeChar(name);
        if (ch !== undefined) {
            throw new Error(
                `Taxon identifier '${name}' contains ${describeChar(ch)}, which is not allowed: identifiers ` +
                `are embedded in a Newick tree, where the characters ( ) : , ; [ ] ' and whitespace are ` +
                'syntax. Rename the sequence (e.g. replace those characters with _) and try again.');
        }
    }
}
