/**
 * accession.ts — PURE resolution of a structure ACCESSION (PDB id or UniProt accession) for a reference
 * alignment row, following the task's **annotation-then-search** policy:
 *
 *   1. Prefer an accession declared in the input alignment's Stockholm `#=GS` markup — Pfam/Rfam
 *      convention: `#=GS <seq> AC <uniprot-acc>` and `#=GS <seq> DR PDB; <id> <chain>; <range>;`.
 *   2. Failing that, look for an accession embedded in the sequence NAME itself (`SEQ/1-100` → `SEQ`,
 *      a bare UniProt/PDB-looking token).
 *   3. Failing that, the caller falls back to a UniProt sequence SEARCH from a representative row
 *      (see {@link import('./fetch-structure').searchUniProtBySequence}); this module just reports that no
 *      annotation accession was found (empty candidate list).
 *
 * Reuses the browser-safe Stockholm codec {@link import('../../../ts/io/stockholm-annotations').decodeStockholmAnnotations}
 * — no re-implementation of `#=GS` parsing.  No DOM / no fetch: unit-tests directly.
 */
import { decodeStockholmAnnotations } from '../../../ts/io/stockholm-annotations';

export type AccessionSource = 'pdb' | 'uniprot';

export interface AccessionCandidate {
    source: AccessionSource;
    /** The accession id (PDB: 4-char; UniProt: 6/10-char accession, version stripped). */
    id: string;
    /** The `#=GS` sequence name this accession came from (or the row name for a name-embedded hit). */
    seqName: string;
    /** PDB chain id when the `DR PDB;` line carried one (informational; the fetch loads the whole entry). */
    chain?: string;
    /** How the accession was found — an annotation (`#=GS`) vs parsed out of the sequence name. */
    via: 'gs-ac' | 'gs-dr-pdb' | 'name';
}

// UniProtKB accession syntax (the official regex, https://www.uniprot.org/help/accession_numbers).
const UNIPROT_RE = /\b([OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9]([A-Z][A-Z0-9]{2}[0-9]){1,2})\b/;
// A 4-character PDB id: a digit then three alphanumerics (e.g. 1UBQ, 4HHB).  Bounded so it doesn't match
// inside a longer token.
const PDB_RE = /\b([0-9][A-Za-z0-9]{3})\b/;
// A UniProtKB ENTRY NAME (mnemonic): a 1–5-alphanumeric protein-identification code, an underscore, then a
// 1–5-alphanumeric species/organism code — e.g. MYG_HUMAN, LGB1_LUPLU, HBB_HUMAN.  Anchored + tightly
// bounded on BOTH sides so it does NOT swallow an arbitrary underscored label (e.g. `Homo_sapiens`, whose
// species part `SAPIENS` is 7 chars ⇒ rejected).  Entry names are NOT accessions — resolve them via the
// UniProt `id:` query field ({@link import('./fetch-structure').searchUniProtByEntryName}) to an accession.
const ENTRY_NAME_RE = /^[A-Z0-9]{1,5}_[A-Z0-9]{1,5}$/;

/** UniProt accession with any `.version` suffix removed and upper-cased. */
export function normalizeUniProt(acc: string): string {
    return acc.split('.')[0].trim().toUpperCase();
}

/** True iff `s` is a syntactically-valid UniProtKB accession. */
export function isUniProtAccession(s: string): boolean {
    const m = normalizeUniProt(s);
    return new RegExp(`^${UNIPROT_RE.source.replace(/\\b/g, '')}$`).test(m);
}

/** True iff `s` is a syntactically-valid 4-character PDB id. */
export function isPdbId(s: string): boolean {
    return /^[0-9][A-Za-z0-9]{3}$/.test(s.trim());
}

/**
 * True iff `s` looks like a UniProtKB ENTRY NAME / mnemonic (`MYG_HUMAN`, `LGB1_LUPLU`) — a resolvable
 * handle that is NOT itself an accession.  An accession (`P02144`) has no underscore ⇒ excluded; a bare
 * species label (`Homo_sapiens`) has an over-long species part ⇒ excluded.  Use {@link
 * import('./fetch-structure').searchUniProtByEntryName} to turn a hit into an accession.
 */
export function isUniProtEntryName(s: string): boolean {
    const m = s.trim().toUpperCase();
    if (isUniProtAccession(m)) return false;   // an accession is not an entry name (belt-and-braces)
    return ENTRY_NAME_RE.test(m);
}

/** Strip a Pfam-style `/start-end` region suffix from a sequence name (`P0A7Z4/1-100` → `P0A7Z4`). */
export function stripRegion(name: string): string {
    return name.replace(/\/\d+-\d+$/, '');
}

/**
 * Resolve structure-accession candidates for the given Stockholm text, in PREFERENCE order:
 *   PDB `DR` cross-references first (an experimental structure of that exact sequence), then UniProt
 *   `AC` accessions (→ AlphaFold model), then anything parsed out of a sequence name.
 *
 * When `preferredRowNames` is supplied (the consensus/result row labels), candidates whose sequence
 * belongs to a shown row are ranked ahead of the rest, so the paint lands on a row the user is looking at.
 *
 * @returns  candidates best-first; empty ⇒ no annotation accession (caller should offer a sequence search).
 */
export function resolveAccessionsFromStockholm(
    stockholmText: string,
    preferredRowNames?: readonly string[],
): AccessionCandidate[] {
    const ann = decodeStockholmAnnotations(stockholmText ?? '');
    const preferred = new Set((preferredRowNames ?? []).map(stripRegion));
    const candidates: AccessionCandidate[] = [];

    if (ann.gs) {
        for (const [seqName, byFeature] of ann.gs) {
            // #=GS <seq> DR PDB; <id> <chain>; <range>;   (Pfam DR cross-references)
            const dr = byFeature.get('DR');
            if (dr) {
                const m = dr.match(/PDB;\s*([0-9][A-Za-z0-9]{3})\s*([A-Za-z0-9]*)/i);
                if (m && isPdbId(m[1])) {
                    candidates.push({ source: 'pdb', id: m[1].toUpperCase(), seqName, chain: m[2] || undefined, via: 'gs-dr-pdb' });
                }
            }
            // #=GS <seq> AC <uniprot-acc>[.version]
            const ac = byFeature.get('AC');
            if (ac) {
                const first = ac.trim().split(/\s+/)[0];
                if (isUniProtAccession(first)) {
                    candidates.push({ source: 'uniprot', id: normalizeUniProt(first), seqName, via: 'gs-ac' });
                }
            }
        }
    }

    // Sequence-name embedded accessions (only when the row carried no #=GS accession of its own).
    const namedSeqs = new Set(candidates.map((c) => stripRegion(c.seqName)));
    for (const rawName of preferredRowNames ?? []) {
        const base = stripRegion(rawName);
        if (namedSeqs.has(base)) continue;
        const pdb = base.match(PDB_RE);
        if (pdb && isPdbId(pdb[1]) && /^[0-9][A-Za-z0-9]{3}(_|$)/.test(base)) {
            candidates.push({ source: 'pdb', id: pdb[1].toUpperCase(), seqName: rawName, via: 'name' });
            continue;
        }
        const up = base.match(UNIPROT_RE);
        if (up && isUniProtAccession(up[1])) {
            candidates.push({ source: 'uniprot', id: normalizeUniProt(up[1]), seqName: rawName, via: 'name' });
        }
    }

    // Rank: preferred-row first, then annotation over name, then PDB over UniProt (experimental structure).
    const rankSource = (s: AccessionSource) => (s === 'pdb' ? 0 : 1);
    const rankVia = (v: AccessionCandidate['via']) => (v === 'name' ? 1 : 0);
    return candidates
        .map((c, i) => ({ c, i }))
        .sort((a, b) => {
            const pa = preferred.has(stripRegion(a.c.seqName)) ? 0 : 1;
            const pb = preferred.has(stripRegion(b.c.seqName)) ? 0 : 1;
            if (pa !== pb) return pa - pb;
            if (rankVia(a.c.via) !== rankVia(b.c.via)) return rankVia(a.c.via) - rankVia(b.c.via);
            if (rankSource(a.c.source) !== rankSource(b.c.source)) return rankSource(a.c.source) - rankSource(b.c.source);
            return a.i - b.i;                 // stable
        })
        .map(({ c }) => c);
}

/** A row whose NAME is a UniProt entry-name / mnemonic (resolvable to an accession by a live `id:` lookup). */
export interface EntryNameCandidate {
    /** The upper-cased entry name (e.g. `MYG_HUMAN`), the `id:`-query argument. */
    entryName: string;
    /** The original row name it came from. */
    seqName: string;
}

/**
 * Entry-name candidates parsed out of the given row names (order-preserving, de-duplicated).  These are the
 * SECOND resolution tier (after `#=GS`/name-embedded ACCESSIONS from {@link resolveAccessionsFromStockholm},
 * before the sequence search): each needs a live UniProt `id:` lookup to become an accession, so — unlike an
 * accession — it can't be resolved purely here.  The FASTA globin examples (headers `MYG_HUMAN`, `LGB1_LUPLU`,
 * …) land here.
 */
export function entryNameCandidatesFromNames(rowNames: readonly string[]): EntryNameCandidate[] {
    const seen = new Set<string>();
    const out: EntryNameCandidate[] = [];
    for (const raw of rowNames ?? []) {
        const base = stripRegion(raw);
        if (!isUniProtEntryName(base)) continue;
        const entryName = base.toUpperCase();
        if (seen.has(entryName)) continue;
        seen.add(entryName);
        out.push({ entryName, seqName: raw });
    }
    return out;
}
