/**
 * fetch-structure.ts — the LIVE-FETCH layer: resolve a reference structure from public services and turn
 * an accession (or a query sequence) into a downloadable mmCIF URL.  These are the ONLY functions in the
 * structure pipeline that touch the network — a deliberate privacy boundary (the rest of the app runs
 * fully offline).  Every function fails GRACEFULLY (returns an error object, never throws to a crash), so
 * a rate-limit / not-found / offline never breaks the app.
 *
 * Endpoints (all CORS-enabled):
 *   - AlphaFold : https://alphafold.ebi.ac.uk/files/AF-<uniprot>-F1-model_v4.cif
 *   - PDB (RCSB): https://files.rcsb.org/download/<id>.cif
 *   - UniProt   : https://rest.uniprot.org/uniprotkb/search?query=…   (sequence → accession)
 *
 * `fetch` is injected-overridable via the last arg so unit tests mock it with no network.
 */
import type { AccessionSource } from './accession';
import { isGapChar } from '../../../ts/gap-config';

/** Drop every alignment-gap character (central `{-,.,~}` config) from a sequence — a gapped alignment row
 *  won't match the UniProt sequence-keyword endpoint, so the search query must be ungapped. */
function stripGaps(s: string): string {
    let out = '';
    for (const ch of s) if (!isGapChar(ch)) out += ch;
    return out;
}

export const STRUCTURE_HOSTS = {
    alphafold: 'https://alphafold.ebi.ac.uk',
    rcsb: 'https://files.rcsb.org',
    uniprot: 'https://rest.uniprot.org',
    ebi: 'https://www.ebi.ac.uk',
} as const;

/** The `connect-src` allowlist a page CSP must permit for the live fetches (NGL / mol-star load only these). */
export const STRUCTURE_CONNECT_SRC: string[] = [
    STRUCTURE_HOSTS.alphafold, STRUCTURE_HOSTS.rcsb, STRUCTURE_HOSTS.uniprot, STRUCTURE_HOSTS.ebi,
];

/** The AlphaFold model version to assume when the prediction API is unreachable.  AlphaFold bumps this
 *  periodically (v4 → v6 as of 2026) and RETIRES old versions — an out-of-date hardcoded version 404s for
 *  EVERY accession — so the live URL is normally read from the prediction API ({@link resolveAlphafoldCifUrl});
 *  this constant is only the offline fallback.  Keep it at the current latest. */
export const AF_DEFAULT_VERSION = 6;

/** The mmCIF download URL for an AlphaFold predicted model of a UniProt accession (constructed form). */
export function alphafoldCifUrl(uniprot: string, version = AF_DEFAULT_VERSION): string {
    return `${STRUCTURE_HOSTS.alphafold}/files/AF-${uniprot.toUpperCase()}-F1-model_v${version}.cif`;
}

/**
 * Resolve the CURRENT AlphaFold mmCIF URL for a UniProt accession via the prediction API
 * (`/api/prediction/<acc>` → `results[0].cifUrl`).  This is version-proof: AlphaFold retires old model
 * versions, so a hardcoded `model_v4` URL 404s once they move to v6 — the API always names the live file.
 * Falls back to the constructed {@link AF_DEFAULT_VERSION} URL if the API is unreachable or returns no model.
 * CORS-safe (the API sends `access-control-allow-origin: *`).
 */
export async function resolveAlphafoldCifUrl(accession: string, fetchImpl: FetchLike = fetch): Promise<string> {
    const acc = accession.toUpperCase();
    try {
        const res = await fetchImpl(`${STRUCTURE_HOSTS.alphafold}/api/prediction/${acc}`);
        if (res.ok) {
            const data = await res.json();
            const cifUrl = Array.isArray(data) && data.length > 0 ? data[0]?.cifUrl : undefined;
            if (typeof cifUrl === 'string' && cifUrl.length > 0) return cifUrl;
        }
    } catch { /* offline / CORS — fall through to the constructed latest-version URL */ }
    return alphafoldCifUrl(acc);
}

/** The mmCIF download URL for a PDB entry from RCSB. */
export function pdbCifUrl(pdbId: string): string {
    return `${STRUCTURE_HOSTS.rcsb}/download/${pdbId.toLowerCase()}.cif`;
}

/** A resolved structure source: a fetchable mmCIF URL + how to label it, or an error to surface. */
export interface StructureSource {
    /** 'cif' (mmCIF) — NGL/mol* both auto-detect the format from the extension in the URL. */
    ext: 'cif';
    url: string;
    source: AccessionSource | 'alphafold';
    id: string;
    /** human label for the affordance ("AlphaFold P69905", "PDB 4HHB"). */
    label: string;
}

/** Build the structure source for a resolved accession (UniProt → AlphaFold model; PDB → RCSB entry). */
export function structureSourceForAccession(source: AccessionSource, id: string): StructureSource {
    if (source === 'pdb') {
        return { ext: 'cif', url: pdbCifUrl(id), source: 'pdb', id: id.toUpperCase(), label: `PDB ${id.toUpperCase()}` };
    }
    return { ext: 'cif', url: alphafoldCifUrl(id), source: 'alphafold', id: id.toUpperCase(), label: `AlphaFold ${id.toUpperCase()}` };
}

export type FetchLike = typeof fetch;

export interface HeadResult { ok: boolean; status: number; error?: string; }

/**
 * Probe that a structure URL exists + is reachable (a lightweight GET with a Range so it doesn't pull the
 * whole file; some CORS hosts reject HEAD).  Returns `{ok:false}` with a friendly message on 404 /
 * rate-limit / network error rather than throwing — the UI shows the message and offers a retry / another
 * source.
 */
export async function probeStructureUrl(url: string, fetchImpl: FetchLike = fetch): Promise<HeadResult> {
    try {
        const res = await fetchImpl(url, { method: 'GET', headers: { Range: 'bytes=0-0' } });
        if (res.ok || res.status === 206) return { ok: true, status: res.status };
        if (res.status === 404) return { ok: false, status: 404, error: 'Structure not found for this accession.' };
        if (res.status === 429) return { ok: false, status: 429, error: 'The structure service is rate-limiting — try again shortly.' };
        return { ok: false, status: res.status, error: `Structure service returned HTTP ${res.status}.` };
    } catch (e) {
        return { ok: false, status: 0, error: `Could not reach the structure service (offline / CORS?): ${String((e as Error).message ?? e)}` };
    }
}

export interface UniProtSearchResult {
    accession?: string;
    /** the best-hit protein/entry name, for display. */
    name?: string;
    error?: string;
}

/**
 * Best-effort UniProt accession lookup for a query (a protein NAME, gene, or — as the annotation fallback
 * — a residue string).  The UniProtKB REST search returns JSON; we take the top hit's accession.  A raw
 * sequence is not an exact-match query on this endpoint, so this is a heuristic starting point the user
 * confirms — hence it is only reached when NO annotation accession exists.  Fails gracefully.
 *
 * @param query      the search text (kept short — a very long sequence is truncated to a keyword-sized query).
 * @param fetchImpl  injected for tests.
 */
export async function searchUniProtBySequence(query: string, fetchImpl: FetchLike = fetch): Promise<UniProtSearchResult> {
    const q = stripGaps(query.trim()).slice(0, 80); // ungap first (alignment rows are gapped), then bound the query
    if (q.length === 0) return { error: 'Empty query.' };
    const url = `${STRUCTURE_HOSTS.uniprot}/uniprotkb/search`
        + `?query=${encodeURIComponent(q)}&fields=accession,protein_name&format=json&size=1`;
    try {
        const res = await fetchImpl(url, { method: 'GET', headers: { Accept: 'application/json' } });
        if (res.status === 429) return { error: 'UniProt is rate-limiting — try again shortly.' };
        if (!res.ok) return { error: `UniProt search returned HTTP ${res.status}.` };
        const body = await res.json() as { results?: Array<{ primaryAccession?: string; proteinDescription?: { recommendedName?: { fullName?: { value?: string } } } }> };
        const hit = body.results?.[0];
        if (!hit?.primaryAccession) return { error: 'No UniProt entry matched.' };
        return {
            accession: hit.primaryAccession,
            name: hit.proteinDescription?.recommendedName?.fullName?.value,
        };
    } catch (e) {
        return { error: `Could not reach UniProt (offline / CORS?): ${String((e as Error).message ?? e)}` };
    }
}

export interface UniProtEntryLookup {
    accession?: string;
    /** the matched entry name (mnemonic), for display. */
    entryName?: string;
    error?: string;
}

/**
 * Resolve a UniProtKB ENTRY NAME / mnemonic (`MYG_HUMAN`, `LGB1_LUPLU`) to its accession via the UniProtKB
 * REST search's `id:` query field — an EXACT lookup (unlike {@link searchUniProtBySequence}'s heuristic
 * keyword search).  The globin example headers are entry names, not accessions, so this is how they resolve
 * to an AlphaFold model.  `fetch` is injected for tests.  Fails gracefully (offline / 404 / 429 → message).
 */
export async function searchUniProtByEntryName(name: string, fetchImpl: FetchLike = fetch): Promise<UniProtEntryLookup> {
    const n = name.trim().toUpperCase();
    if (n.length === 0) return { error: 'Empty entry name.' };
    // `AND reviewed:true` pins the canonical Swiss-Prot entry: a bare `id:HBB_HUMAN` can top-hit an
    // INACTIVE/demerged secondary accession (e.g. P02023) that has no AlphaFold model — the reviewed
    // entry (P68871) is the one with a structure.  Mnemonics belong to reviewed entries, so this is exact.
    const url = `${STRUCTURE_HOSTS.uniprot}/uniprotkb/search`
        + `?query=${encodeURIComponent(`(id:${n}) AND (reviewed:true)`)}&fields=accession,id&format=json&size=1`;
    try {
        const res = await fetchImpl(url, { method: 'GET', headers: { Accept: 'application/json' } });
        if (res.status === 429) return { error: 'UniProt is rate-limiting — try again shortly.' };
        if (!res.ok) return { error: `UniProt lookup returned HTTP ${res.status}.` };
        const body = await res.json() as { results?: Array<{ primaryAccession?: string; uniProtkbId?: string }> };
        const hit = body.results?.[0];
        if (!hit?.primaryAccession) return { error: `No UniProt entry named ${n}.` };
        return { accession: hit.primaryAccession, entryName: hit.uniProtkbId ?? n };
    } catch (e) {
        return { error: `Could not reach UniProt (offline / CORS?): ${String((e as Error).message ?? e)}` };
    }
}
