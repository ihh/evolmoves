/**
 * StructurePanel — the OPT-IN "colour a 3-D structure by the per-site quantity" affordance in the Results
 * view.  It stays in the app's MAIN bundle (small, no NGL): it resolves an accession, lets the user pick
 * the reference row / source, and only when the user clicks "Show 3-D structure" does it
 * `React.lazy`-load {@link StructureViewer} (→ NGL in its own chunk) and kick off the live fetch.
 *
 * PRIVACY: everything else in EvolBrew runs fully in-browser.  This panel is the one place that contacts
 * external services (AlphaFold / PDB / UniProt), so it is off until the user clicks and it says so.
 *
 * Accession resolution order: annotation AC/DR ({@link resolveAccessionsFromStockholm}, Stockholm `#=GS`)
 * → a UniProt entry-name / mnemonic lookup on the row name ({@link searchUniProtByEntryName} — the globin
 * examples, `MYG_HUMAN` etc.) → a UniProt sequence search from the reference row ({@link
 * searchUniProtBySequence}, gaps stripped).  A user may also paste any of an accession / PDB id / entry name.
 */
import { Component, Suspense, lazy, useEffect, useMemo, useState, type ReactNode } from 'react';
import type { MsaSnapshot } from '../sampler-protocol';
import {
    resolveAccessionsFromStockholm, entryNameCandidatesFromNames, isPdbId, isUniProtAccession,
    isUniProtEntryName, stripRegion, type AccessionCandidate, type AccessionSource,
} from './accession';
import { mapColumnValuesToResidues, ungappedSequenceString, ungappedLength } from './mapping';
import { msaToFasta } from './linked-selection';
import { structureSourceForAccession, resolveAlphafoldCifUrl, searchUniProtBySequence, searchUniProtByEntryName } from './fetch-structure';

const StructureViewer = lazy(() => import('./StructureViewer'));
// react-msaview (+ its @jbrowse/@mui/mobx graph) is imported ONLY inside this lazy component ⇒ its own chunk.
const LinkedMsaStructureView = lazy(() => import('./LinkedMsaStructureView'));

type ViewMode = 'ngl' | 'linked';

/** Isolate optional chunk/render failures from the sampler results and exports.
 * Browsers cache a rejected module URL, so merely resetting React.lazy is not a
 * reliable network retry. Preserve results and offer a safe close/save/reload path. */
class ViewerBoundary extends Component<{ children: ReactNode; onClose: () => void }, { failed: boolean }> {
    state = { failed: false };
    static getDerivedStateFromError() { return { failed: true }; }
    render() {
        if (!this.state.failed) return this.props.children;
        return <div role="alert" className="small">
            <p>Could not load the optional structure viewer. Your analysis results and downloads are still available.
                Save your results before reloading the page to retry loading the viewer.</p>
            <button type="button" onClick={this.props.onClose}>Close structure viewer</button>
        </div>;
    }
}

export interface StructurePanelProps {
    consensusMsa: MsaSnapshot;
    /** the per-site quantity to paint (per-column, [0,1]) — column posterior support by default. */
    columnValues?: number[];
    /** name of that quantity (legend). */
    quantityLabel?: string;
    /** the raw input Stockholm text (for `#=GS` accession resolution); may be empty. */
    inputStockholm?: string;
}

export function StructurePanel({ consensusMsa, columnValues, quantityLabel = 'column support', inputStockholm = '' }: StructurePanelProps) {
    const [open, setOpen] = useState(false);
    const names = consensusMsa.names;

    const candidates = useMemo<AccessionCandidate[]>(
        () => resolveAccessionsFromStockholm(inputStockholm, names),
        [inputStockholm, names],
    );
    // The SECOND resolution tier: row names that are UniProt entry-names / mnemonics (the globin examples —
    // `MYG_HUMAN`, `LGB1_LUPLU`, …).  Resolved to an accession by a live `id:` lookup at Show time.
    const entryCandidates = useMemo(() => entryNameCandidatesFromNames(names), [names]);

    // Reference row: default to the top candidate's row (if any), else the longest (most-resolved) row.
    const defaultRow = useMemo(() => {
        if (candidates.length > 0) {
            const base = candidates[0].seqName.replace(/\/\d+-\d+$/, '');
            const i = names.findIndex((n) => n.replace(/\/\d+-\d+$/, '') === base);
            if (i >= 0) return i;
        }
        let best = 0, bestLen = -1;
        for (let r = 0; r < consensusMsa.matrix.length; r++) {
            const len = ungappedLength(consensusMsa.matrix[r]);
            if (len > bestLen) { bestLen = len; best = r; }
        }
        return best;
    }, [candidates, names, consensusMsa.matrix]);

    const [refRow, setRefRow] = useState(defaultRow);
    const [source, setSource] = useState<AccessionSource>(candidates[0]?.source ?? 'uniprot');
    const [accId, setAccId] = useState(candidates[0]?.id ?? entryCandidates[0]?.entryName ?? '');
    const [searchMsg, setSearchMsg] = useState('');
    const [searching, setSearching] = useState(false);
    const [viewMode, setViewMode] = useState<ViewMode>('linked');
    const [shown, setShown] = useState<{ url: string; label: string; byResidue: Map<number, number>; mode: ViewMode; fasta: string; refRow: number; refName: string } | null>(null);

    const row = consensusMsa.matrix[refRow] ?? [];
    // If the SELECTED reference row's name is itself a UniProt entry-name (and there's no `#=GS` accession
    // to prefer), suggest it as the accession — so switching rows follows the shown sequence.
    const refRowEntryName = useMemo(() => {
        const nm = stripRegion(names[refRow] ?? '');
        return isUniProtEntryName(nm) ? nm.toUpperCase() : '';
    }, [names, refRow]);
    useEffect(() => {
        if (candidates.length === 0 && refRowEntryName) setAccId(refRowEntryName);
    }, [candidates.length, refRowEntryName]);

    // A pasted / suggested id is valid if it's a PDB id, a UniProt accession, OR a UniProt entry-name
    // (mnemonic) — the latter is resolved to an accession by a live `id:` lookup when the user clicks Show.
    const validId = source === 'pdb' ? isPdbId(accId) : (isUniProtAccession(accId) || isUniProtEntryName(accId));

    const onSearch = async () => {
        setSearching(true);
        setSearchMsg('Searching UniProt…');
        const seq = ungappedSequenceString(row, consensusMsa.symbols);   // ungapped (fetch layer also strips gaps)
        const r = await searchUniProtBySequence(seq);
        setSearching(false);
        if (r.accession) {
            setSource('uniprot');
            setAccId(r.accession);
            setSearchMsg(`UniProt hit: ${r.accession}${r.name ? ` (${r.name})` : ''}`);
        } else {
            setSearchMsg(r.error
                ? `${r.error} — couldn't identify a structure for this sequence; paste a UniProt/PDB id.`
                : "Couldn't identify a structure for this sequence — paste a UniProt/PDB id.");
        }
    };

    const onShow = async () => {
        let id = accId;
        // A UniProt entry-name (mnemonic) is not directly fetchable — resolve it to an accession first.
        if (source === 'uniprot' && !isUniProtAccession(id) && isUniProtEntryName(id)) {
            setSearching(true);
            setSearchMsg(`Looking up UniProt entry ${id.toUpperCase()}…`);
            const r = await searchUniProtByEntryName(id);
            setSearching(false);
            if (!r.accession) {
                setSearchMsg(r.error
                    ? `${r.error} — couldn't identify a structure; paste a UniProt/PDB id.`
                    : `Couldn't identify a structure for “${id}” — paste a UniProt/PDB id.`);
                return;
            }
            id = r.accession;
            setAccId(id);
            setSearchMsg(`Resolved ${id.toUpperCase()}${r.entryName ? ` (${r.entryName})` : ''}`);
        }
        const src = structureSourceForAccession(source, id);
        // AlphaFold retires old model versions, so the constructed `model_v4` URL 404s once they move to
        // v6+.  Read the live CIF URL from the prediction API for the AlphaFold source.
        let url = src.url;
        if (src.source === 'alphafold') {
            setSearching(true);
            setSearchMsg(`Locating the AlphaFold model for ${id.toUpperCase()}…`);
            url = await resolveAlphafoldCifUrl(id);
            setSearching(false);
            setSearchMsg('');
        }
        const byResidue = mapColumnValuesToResidues(row, columnValues ?? [], 1);
        const fasta = msaToFasta(names, consensusMsa.symbols, consensusMsa.matrix);
        const refName = (names[refRow] ?? '').trim() || `seq${refRow + 1}`;
        setShown({ url, label: src.label, byResidue, mode: viewMode, fasta, refRow, refName });
    };

    if (!open) {
        return (
            <div style={{ display: 'flex', flexDirection: 'column', gap: '0.4rem' }}>
                <button type="button" className="secondary" onClick={() => setOpen(true)}>
                    🧬 Load 3-D structure (fetches from AlphaFold / PDB / UniProt)
                </button>
                <div className="small muted">
                    Optional. This is the only feature that leaves your browser: it sends an accession or a
                    representative sequence to <strong>AlphaFold, RCSB PDB and UniProt</strong> to fetch a
                    reference structure, then paints it by <strong>{quantityLabel}</strong>. Off until you click.
                </div>
            </div>
        );
    }

    return (
        <div style={{ display: 'flex', flexDirection: 'column', gap: '0.6rem' }}>
            <div className="small muted">
                Fetches a reference structure from external services (AlphaFold / RCSB PDB / UniProt) and
                colours it by <strong>{quantityLabel}</strong>, using the same palette as the alignment track.
            </div>

            <label className="small" style={{ display: 'flex', flexDirection: 'column', gap: '0.2rem' }}>
                Reference sequence (its structure is fetched, its residues mapped to columns)
                <select value={refRow} onChange={(e) => setRefRow(Number(e.target.value))}>
                    {names.map((n, i) => (
                        <option key={i} value={i}>{n || `seq ${i + 1}`} · {ungappedLength(consensusMsa.matrix[i] ?? [])} residues</option>
                    ))}
                </select>
            </label>

            {candidates.length > 0 && (
                <div className="small muted">
                    Accession from alignment annotation: {candidates.slice(0, 4).map((c) => `${c.source.toUpperCase()} ${c.id}`).join(', ')}
                </div>
            )}
            {candidates.length === 0 && entryCandidates.length > 0 && (
                <div className="small muted">
                    Detected UniProt entry names: {entryCandidates.slice(0, 4).map((c) => c.entryName).join(', ')}
                    {entryCandidates.length > 4 ? ', …' : ''} — resolved to an accession when you click Show.
                </div>
            )}

            <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.5rem', alignItems: 'end' }}>
                <label className="small" style={{ display: 'flex', flexDirection: 'column', gap: '0.2rem' }}>
                    Source
                    <select value={source} onChange={(e) => setSource(e.target.value as AccessionSource)}>
                        <option value="uniprot">UniProt → AlphaFold</option>
                        <option value="pdb">PDB (RCSB)</option>
                    </select>
                </label>
                <label className="small" style={{ display: 'flex', flexDirection: 'column', gap: '0.2rem' }}>
                    Accession {source === 'pdb' ? '(4-char PDB id)' : '(UniProt accession or entry name)'}
                    <input value={accId} onChange={(e) => setAccId(e.target.value.trim())} placeholder={source === 'pdb' ? '4HHB' : 'P69905 or MYG_HUMAN'} />
                </label>
                <button type="button" className="secondary" onClick={onSearch} disabled={searching || row.length === 0}
                    title="Look up a UniProt accession from this row's sequence (best-effort keyword search)">
                    Search UniProt from sequence
                </button>
                <label className="small" style={{ display: 'flex', flexDirection: 'column', gap: '0.2rem' }}>
                    View
                    <select value={viewMode} onChange={(e) => setViewMode(e.target.value as ViewMode)}
                        title="Linked = react-msaview alignment + structure with two-way hover; 3-D only = the NGL structure alone">
                        <option value="linked">Linked MSA + 3-D (hover-synced)</option>
                        <option value="ngl">3-D structure only</option>
                    </select>
                </label>
                <button type="button" onClick={onShow} disabled={!validId || searching}
                    title={validId ? 'Fetch + render the structure' : 'Enter a valid accession, PDB id or UniProt entry name first'}>
                    ▶ Show {viewMode === 'linked' ? 'linked viewer' : '3-D structure'}
                </button>
            </div>
            {searchMsg && <div className="small muted">{searchMsg}</div>}

            {shown && <ViewerBoundary key={shown.mode} onClose={() => setShown(null)}>
            {shown.mode === 'linked' && (
                <Suspense fallback={<div className="small muted">Loading linked MSA + 3-D viewer…</div>}>
                    <LinkedMsaStructureView
                        fasta={shown.fasta}
                        url={shown.url}
                        label={shown.label}
                        byResidue={shown.byResidue}
                        quantityLabel={quantityLabel}
                        referenceRow={consensusMsa.matrix[shown.refRow] ?? []}
                        referenceName={shown.refName}
                        firstResno={1}
                    />
                </Suspense>
            )}
            {shown.mode === 'ngl' && (
                <Suspense fallback={<div className="small muted">Loading 3-D viewer…</div>}>
                    <StructureViewer url={shown.url} label={shown.label} byResidue={shown.byResidue} quantityLabel={quantityLabel} />
                </Suspense>
            )}
            </ViewerBoundary>}
        </div>
    );
}
