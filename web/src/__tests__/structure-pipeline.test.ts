/**
 * structure-pipeline.test.ts — PURE-logic unit tests for the §3.4 viewer→structure pipeline (fetch
 * MOCKED via the injected `fetchImpl`, no network):
 *
 *   (a) accession resolution — Stockholm `#=GS` annotation present ⇒ that accession; absent ⇒ the
 *       UniProt-search path is taken (empty candidate list ⇒ caller searches).
 *   (b) the column → reference-ungapped-residue → structure-position mapping, on a hand-worked gapped
 *       alignment.
 *   (c) the value → colour mapping matches the MSA support track (same `supportColor` ramp).
 *
 * Runs under vitest (see web/vitest.config.ts `include`).
 */
import { describe, it, expect, vi } from 'vitest';
import {
    resolveAccessionsFromStockholm, entryNameCandidatesFromNames, isUniProtAccession, isUniProtEntryName,
    isPdbId, normalizeUniProt, stripRegion,
} from '../structure/accession';
import {
    columnToUngappedIndex, mapColumnValuesToResidues, ungappedLength, ungappedSequenceString,
} from '../structure/mapping';
import { residueColorInt, UNMAPPED_RESIDUE_COLOR } from '../structure/color';
import { supportColor, rgbToInt } from '../panels/msa-palette';
import {
    alphafoldCifUrl, pdbCifUrl, structureSourceForAccession, searchUniProtBySequence,
    searchUniProtByEntryName, resolveAlphafoldCifUrl, AF_DEFAULT_VERSION, probeStructureUrl, STRUCTURE_CONNECT_SRC,
} from '../structure/fetch-structure';
import {
    columnToResidueNumber, residueNumberToColumn, buildResidueToColumn, msaToFasta,
} from '../structure/linked-selection';

// ---- (a) accession resolution ---------------------------------------------------------------------

const STK_WITH_AC = [
    '# STOCKHOLM 1.0',
    '#=GS HBA_HUMAN/1-141   AC   P69905.2',
    '#=GS HBB_HUMAN/1-146   AC   P68871',
    '#=GS HBA_HUMAN/1-141   DR   PDB; 4HHB A; 1-141;',
    'HBA_HUMAN/1-141   VLSPADKTNV',
    'HBB_HUMAN/1-146   VHLTPEEKSA',
    '//',
].join('\n');

const STK_NO_ANNOTATION = [
    '# STOCKHOLM 1.0',
    'seqA   VLSP-DKTNV',
    'seqB   V-LTPEEKSA',
    '//',
].join('\n');

describe('accession resolution (annotation-then-search)', () => {
    it('takes a PDB DR then a UniProt AC when the Stockholm carries them', () => {
        const cands = resolveAccessionsFromStockholm(STK_WITH_AC, ['HBA_HUMAN/1-141', 'HBB_HUMAN/1-146']);
        expect(cands.length).toBeGreaterThanOrEqual(2);
        // PDB (experimental structure) ranked ahead of the UniProt/AlphaFold candidate.
        expect(cands[0]).toMatchObject({ source: 'pdb', id: '4HHB', via: 'gs-dr-pdb' });
        expect(cands.some((c) => c.source === 'uniprot' && c.id === 'P69905')).toBe(true);
        // The version suffix is stripped.
        expect(cands.find((c) => c.source === 'uniprot')!.id).toBe('P69905');
    });

    it('prefers a candidate whose sequence is a shown result row', () => {
        // Only HBB is a preferred (shown) row ⇒ its UniProt AC should sort ahead of HBA's.
        const cands = resolveAccessionsFromStockholm(
            '#=GS HBA_HUMAN AC P69905\n#=GS HBB_HUMAN AC P68871\n',
            ['HBB_HUMAN'],
        );
        expect(cands[0]).toMatchObject({ seqName: 'HBB_HUMAN', id: 'P68871' });
    });

    it('returns NO candidates when the alignment has no accession annotation (⇒ search path)', () => {
        const cands = resolveAccessionsFromStockholm(STK_NO_ANNOTATION, ['seqA', 'seqB']);
        expect(cands).toEqual([]);
    });

    it('validates accession syntax', () => {
        expect(isUniProtAccession('P69905')).toBe(true);
        expect(isUniProtAccession('P69905.2')).toBe(true);       // version-tolerant
        expect(isUniProtAccession('NOTANACC')).toBe(false);
        expect(isPdbId('4HHB')).toBe(true);
        expect(isPdbId('HHBB')).toBe(false);                     // must start with a digit
        expect(normalizeUniProt('p69905.7')).toBe('P69905');
        expect(stripRegion('HBA_HUMAN/1-141')).toBe('HBA_HUMAN');
    });
});

// ---- (a2) UniProt entry-name (mnemonic) resolution — the globin-example fix ------------------------

describe('AlphaFold CIF URL resolution (version-proof via the prediction API)', () => {
    it('reads the live cifUrl from the prediction API (so a version bump v4→v6 does not 404)', async () => {
        const fetchMock = vi.fn(async (u: string) => {
            expect(u).toBe('https://alphafold.ebi.ac.uk/api/prediction/P02144');
            return { ok: true, json: async () => [{ cifUrl: 'https://alphafold.ebi.ac.uk/files/AF-P02144-F1-model_v6.cif' }] } as Response;
        });
        const url = await resolveAlphafoldCifUrl('P02144', fetchMock as unknown as typeof fetch);
        expect(url).toBe('https://alphafold.ebi.ac.uk/files/AF-P02144-F1-model_v6.cif');
        expect(url).not.toContain('model_v4');   // the old hardcoded version must not resurface
    });

    it('falls back to the constructed latest-version URL when the API is unreachable', async () => {
        const fetchMock = vi.fn(async () => { throw new Error('offline'); });
        const url = await resolveAlphafoldCifUrl('P02144', fetchMock as unknown as typeof fetch);
        expect(url).toBe(alphafoldCifUrl('P02144'));                       // constructed fallback
        expect(url).toContain(`model_v${AF_DEFAULT_VERSION}`);            // at the current default version
    });

    it('the constructed URL default version is current (not the retired v4)', () => {
        expect(AF_DEFAULT_VERSION).toBeGreaterThanOrEqual(6);
        expect(alphafoldCifUrl('P02144')).not.toContain('model_v4');
    });
});

describe('UniProt entry-name (mnemonic) resolution', () => {
    it('the entry-name regex accepts mnemonics and rejects accessions + species names', () => {
        // Globin-example headers are entry names, not accessions.
        expect(isUniProtEntryName('MYG_HUMAN')).toBe(true);
        expect(isUniProtEntryName('LGB1_LUPLU')).toBe(true);
        expect(isUniProtEntryName('HBB_HUMAN')).toBe(true);
        expect(isUniProtEntryName('myg_human')).toBe(true);        // case-insensitive
        // A bare accession is NOT an entry name (no underscore + accession-shaped).
        expect(isUniProtEntryName('P02144')).toBe(false);
        expect(isUniProtEntryName('P69905')).toBe(false);
        // A bare species label: the species part is > 5 chars ⇒ rejected (must not swallow it).
        expect(isUniProtEntryName('Homo_sapiens')).toBe(false);
        expect(isUniProtEntryName('Pan')).toBe(false);             // no underscore at all
        expect(isUniProtEntryName('TOOLONGCODE_HUMAN')).toBe(false); // protein code > 5 chars
    });

    it('extracts entry-name candidates from row names (order-preserving, de-duplicated, region-stripped)', () => {
        const cands = entryNameCandidatesFromNames(['LGB1_LUPLU', 'MYG_HUMAN/1-159', 'Homo_sapiens', 'MYG_HUMAN', 'Pan']);
        expect(cands.map((c) => c.entryName)).toEqual(['LGB1_LUPLU', 'MYG_HUMAN']);   // species name + dup dropped
        expect(cands[1].seqName).toBe('MYG_HUMAN/1-159');           // first occurrence's raw name kept
    });

    it('searchUniProtByEntryName builds the `id:` query URL and parses the accession from a mocked response', async () => {
        const fetchMock = vi.fn().mockResolvedValue({
            ok: true, status: 200,
            json: async () => ({ results: [{ primaryAccession: 'P02144', uniProtkbId: 'MYG_HUMAN' }] }),
        });
        const r = await searchUniProtByEntryName('MYG_HUMAN', fetchMock as unknown as typeof fetch);
        expect(r.accession).toBe('P02144');
        expect(r.entryName).toBe('MYG_HUMAN');
        expect(fetchMock).toHaveBeenCalledOnce();
        const url = String(fetchMock.mock.calls[0][0]);
        expect(url).toContain('rest.uniprot.org/uniprotkb/search');
        expect(decodeURIComponent(url)).toContain('id:MYG_HUMAN');         // the `id:` field lookup
        expect(decodeURIComponent(url)).toContain('reviewed:true');        // pin the canonical (active) entry
        expect(url).toContain('fields=accession,id');
        // P02144 → AlphaFold model URL (what the globin example ultimately fetches).
        expect(alphafoldCifUrl(r.accession!)).toBe(`https://alphafold.ebi.ac.uk/files/AF-P02144-F1-model_v${AF_DEFAULT_VERSION}.cif`);
    });

    it('searchUniProtByEntryName fails gracefully (429 / no hit) without throwing', async () => {
        const rateLimited = vi.fn().mockResolvedValue({ ok: false, status: 429 });
        const a = await searchUniProtByEntryName('MYG_HUMAN', rateLimited as unknown as typeof fetch);
        expect(a.accession).toBeUndefined();
        expect(a.error).toMatch(/rate-limit/i);

        const empty = vi.fn().mockResolvedValue({ ok: true, status: 200, json: async () => ({ results: [] }) });
        const b = await searchUniProtByEntryName('NOSUCH_ENTRY', empty as unknown as typeof fetch);
        expect(b.accession).toBeUndefined();
        expect(b.error).toMatch(/No UniProt entry/i);
    });

    it('resolution order prefers an annotation AC over an entry-name lookup', () => {
        // HBA_HUMAN is BOTH a mnemonic AND carries a #=GS accession.  resolveAccessionsFromStockholm returns
        // the annotation accession directly (no live lookup needed) ⇒ that tier wins before the entry-name
        // path is ever consulted.
        const cands = resolveAccessionsFromStockholm('#=GS HBA_HUMAN AC P69905\n', ['HBA_HUMAN']);
        expect(cands[0]).toMatchObject({ source: 'uniprot', id: 'P69905', via: 'gs-ac' });
        expect(isUniProtEntryName('HBA_HUMAN')).toBe(true);       // it IS also a mnemonic — but AC takes precedence
    });

    it('the sequence-search fallback strips alignment gaps before querying', async () => {
        const fetchMock = vi.fn().mockResolvedValue({
            ok: true, status: 200,
            json: async () => ({ results: [{ primaryAccession: 'P69905' }] }),
        });
        // A gapped alignment row (hyphen / dot / tilde) must be ungapped before it becomes the query.
        await searchUniProtBySequence('VLSP-DK.TN~V', fetchMock as unknown as typeof fetch);
        const url = String(fetchMock.mock.calls[0][0]);
        expect(decodeURIComponent(url)).toContain('query=VLSPDKTNV');   // gaps removed
        expect(decodeURIComponent(url)).not.toContain('-');
    });
});

// ---- (b) column → ungapped-residue → structure-position mapping ------------------------------------

describe('column → reference-residue → structure mapping', () => {
    // Reference row: V L S P - D K T - V  (codes; -1 = gap). 8 residues at cols 0,1,2,3,5,6,7,9.
    const row = [10, 11, 12, 13, -1, 14, 15, 16, -1, 17];

    it('maps each column to its ungapped residue index (null on gaps)', () => {
        expect(columnToUngappedIndex(row)).toEqual([0, 1, 2, 3, null, 4, 5, 6, null, 7]);
        expect(ungappedLength(row)).toBe(8);
    });

    it('maps per-column values onto structure residue numbers (auth numbering from 1)', () => {
        //                col:  0    1    2    3    4(gap) 5    6    7    8(gap) 9
        const columnValues = [0.9, 0.8, 0.1, 0.2, 0.99,  0.5, 0.6, 0.7, 0.3,   0.4];
        const byResidue = mapColumnValuesToResidues(row, columnValues, 1);
        // col0 residue idx0 → resno 1; col5 residue idx4 → resno 5; col9 residue idx7 → resno 8.
        expect(byResidue.get(1)).toBe(0.9);
        expect(byResidue.get(4)).toBe(0.2);   // col3, ungapped idx3 → resno 4
        expect(byResidue.get(5)).toBe(0.5);   // col5, ungapped idx4 → resno 5 (the gap at col4 is skipped)
        expect(byResidue.get(8)).toBe(0.4);   // col9, ungapped idx7 → resno 8
        // Gapped columns (4, 8) contribute NO residue: 8 residues mapped total.
        expect(byResidue.size).toBe(8);
    });

    it('honours a non-1 first residue number (chain offset)', () => {
        const byResidue = mapColumnValuesToResidues(row, [0.9, 0.8, 0.1, 0.2, 0, 0.5, 0.6, 0.7, 0, 0.4], 100);
        expect(byResidue.get(100)).toBe(0.9);   // idx0 → 100
        expect(byResidue.get(107)).toBe(0.4);   // idx7 → 107
        expect(byResidue.has(1)).toBe(false);
    });

    it('drops gapped/NaN/undefined columns', () => {
        const byResidue = mapColumnValuesToResidues([5, -1, 6], [0.5, 0.9, NaN], 1);
        expect(byResidue.get(1)).toBe(0.5);     // col0 residue
        expect(byResidue.has(2)).toBe(false);   // col2 value is NaN
        expect(byResidue.size).toBe(1);         // col1 is a gap
    });

    it('reconstructs the ungapped sequence string for a UniProt search', () => {
        const symbols = { 10: 'V', 11: 'L', 12: 'S', 13: 'P', 14: 'D', 15: 'K', 16: 'T', 17: 'V' } as Record<number, string>;
        const sym: string[] = [];
        for (const k of Object.keys(symbols)) sym[Number(k)] = symbols[Number(k)];
        expect(ungappedSequenceString(row, sym)).toBe('VLSPDKTV');
    });
});

// ---- (c) value → colour matches the MSA support track ---------------------------------------------

describe('per-site value → structure colour (matches the MSA support ramp)', () => {
    it('uses exactly the shared supportColor ramp for a mapped residue', () => {
        const byResidue = new Map<number, number>([[1, 0.9], [2, 0.1]]);
        expect(residueColorInt(byResidue, 1)).toBe(rgbToInt(supportColor(0.9)));
        expect(residueColorInt(byResidue, 2)).toBe(rgbToInt(supportColor(0.1)));
    });

    it('paints an unmapped / gapped residue the neutral default', () => {
        const byResidue = new Map<number, number>([[1, 0.9]]);
        expect(residueColorInt(byResidue, 99)).toBe(UNMAPPED_RESIDUE_COLOR);
    });

    it('the confidence ramp goes red (low) → green (high)', () => {
        const low = supportColor(0), high = supportColor(1);
        expect(low[0]).toBeGreaterThan(low[1]);    // low: red channel dominates
        expect(high[1]).toBeGreaterThan(high[0]);  // high: green channel dominates
    });
});

// ---- fetch/URL layer (mocked fetch — no network) --------------------------------------------------

describe('structure fetch layer (fetch injected/mocked)', () => {
    it('builds the documented AlphaFold / PDB URLs', () => {
        expect(alphafoldCifUrl('P69905')).toBe(`https://alphafold.ebi.ac.uk/files/AF-P69905-F1-model_v${AF_DEFAULT_VERSION}.cif`);
        expect(pdbCifUrl('4HHB')).toBe('https://files.rcsb.org/download/4hhb.cif');
        expect(structureSourceForAccession('uniprot', 'p69905').url).toContain('AF-P69905');
        expect(structureSourceForAccession('pdb', '4HHB').label).toBe('PDB 4HHB');
    });

    it('the CSP connect-src allowlist covers all four hosts', () => {
        expect(STRUCTURE_CONNECT_SRC).toEqual(expect.arrayContaining([
            'https://alphafold.ebi.ac.uk', 'https://files.rcsb.org', 'https://rest.uniprot.org', 'https://www.ebi.ac.uk',
        ]));
    });

    it('resolves a UniProt accession from a mocked search response', async () => {
        const fetchMock = vi.fn().mockResolvedValue({
            ok: true, status: 200,
            json: async () => ({ results: [{ primaryAccession: 'P69905', proteinDescription: { recommendedName: { fullName: { value: 'Hemoglobin subunit alpha' } } } }] }),
        });
        const r = await searchUniProtBySequence('VLSPADKTNV', fetchMock as unknown as typeof fetch);
        expect(r.accession).toBe('P69905');
        expect(r.name).toContain('Hemoglobin');
        expect(fetchMock).toHaveBeenCalledOnce();
        expect(String(fetchMock.mock.calls[0][0])).toContain('rest.uniprot.org/uniprotkb/search');
    });

    it('fails gracefully on a 429 rate-limit (no throw)', async () => {
        const fetchMock = vi.fn().mockResolvedValue({ ok: false, status: 429 });
        const r = await searchUniProtBySequence('SEQ', fetchMock as unknown as typeof fetch);
        expect(r.accession).toBeUndefined();
        expect(r.error).toMatch(/rate-limit/i);
    });

    it('probeStructureUrl reports not-found / network errors without throwing', async () => {
        const notFound = vi.fn().mockResolvedValue({ ok: false, status: 404 });
        expect(await probeStructureUrl('https://x/y.cif', notFound as unknown as typeof fetch)).toMatchObject({ ok: false, status: 404 });
        const offline = vi.fn().mockRejectedValue(new Error('Failed to fetch'));
        const r = await probeStructureUrl('https://x/y.cif', offline as unknown as typeof fetch);
        expect(r.ok).toBe(false);
        expect(r.error).toMatch(/reach the structure service/i);
    });
});

// ---- (d) linked MSA⟷structure selection mapping (react-msaview linked view core) ------------------
//
// The reference row (`-` = gap, letters = residue codes 0..): a leading gap, then 4 residues, an internal
// gap, then 2 more.  Ungapped residues, in order, sit at columns [1,2,3,4, 6,7] → ungapped indices
// 0..5 → structure residue numbers firstResno+0 .. firstResno+5.
describe('linked MSA⟷structure selection mapping', () => {
    // codes: col 0 gap(-1), cols 1-4 residues, col 5 gap, cols 6-7 residues
    const row = [-1, 10, 11, 12, 13, -1, 14, 15];

    it('columnToResidueNumber maps residue columns and returns null on gaps / out of range', () => {
        expect(columnToResidueNumber(row, 0)).toBeNull();          // leading gap
        expect(columnToResidueNumber(row, 1)).toBe(1);             // first residue → resno 1 (firstResno=1)
        expect(columnToResidueNumber(row, 4)).toBe(4);             // 4th residue → resno 4
        expect(columnToResidueNumber(row, 5)).toBeNull();          // internal gap
        expect(columnToResidueNumber(row, 6)).toBe(5);             // gap does NOT advance the residue count
        expect(columnToResidueNumber(row, 7)).toBe(6);
        expect(columnToResidueNumber(row, 99)).toBeNull();         // out of range
        expect(columnToResidueNumber(row, -1)).toBeNull();
    });

    it('firstResno offsets the residue numbering (auth start ≠ 1)', () => {
        expect(columnToResidueNumber(row, 1, 100)).toBe(100);
        expect(columnToResidueNumber(row, 7, 100)).toBe(105);
    });

    it('residueNumberToColumn is the exact inverse on residue columns', () => {
        expect(residueNumberToColumn(row, 1)).toBe(1);
        expect(residueNumberToColumn(row, 4)).toBe(4);
        expect(residueNumberToColumn(row, 5)).toBe(6);   // skips the internal gap
        expect(residueNumberToColumn(row, 6)).toBe(7);
        expect(residueNumberToColumn(row, 0)).toBeNull(); // below firstResno
        expect(residueNumberToColumn(row, 7)).toBeNull(); // past the last residue
    });

    it('column→residue→column round-trips for every residue column', () => {
        for (let c = 0; c < row.length; c++) {
            const resno = columnToResidueNumber(row, c, 5);
            if (resno === null) continue;             // gap columns have no residue
            expect(residueNumberToColumn(row, resno, 5)).toBe(c);
        }
    });

    it('buildResidueToColumn is the dense form of residueNumberToColumn and agrees with the paint map', () => {
        const r2c = buildResidueToColumn(row, 1);
        expect([...r2c.entries()].sort((a, b) => a[0] - b[0])).toEqual([[1, 1], [2, 2], [3, 3], [4, 4], [5, 6], [6, 7]]);
        // parity with the paint pipeline: mapColumnValuesToResidues keys the SAME residue numbers.
        const values = row.map((_, c) => c); // one distinct value per column
        const painted = mapColumnValuesToResidues(row, values, 1);
        for (const [resno, col] of r2c) expect(painted.get(resno)).toBe(col);
    });
});

// ---- (e) MSA → FASTA for react-msaview ------------------------------------------------------------
describe('msaToFasta (consensus MSA → react-msaview input)', () => {
    const symbols = ['A', 'C', 'G', 'T'];

    it('renders rows with gaps as - and codes as their symbol', () => {
        const fasta = msaToFasta(['s1', 's2'], symbols, [[0, -1, 2], [3, 1, -1]]);
        expect(fasta).toBe('>s1\nA-G\n>s2\nTC-\n');
    });

    it('de-blanks and de-duplicates headers (react-msaview keys rows by name)', () => {
        const fasta = msaToFasta(['', 'dup', 'dup'], symbols, [[0], [1], [2]]);
        const headers = fasta.split('\n').filter((l) => l.startsWith('>'));
        expect(headers).toEqual(['>seq1', '>dup', '>dup_1']);
    });

    it('emits X for an out-of-range residue code', () => {
        expect(msaToFasta(['s'], symbols, [[0, 99]])).toBe('>s\nAX\n');
    });
});
