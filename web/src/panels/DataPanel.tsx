/**
 * DataPanel — direct in-browser sequence-data entry (EvolBrew execution-plan Phase-1→2 bridge).
 *
 * A phylogeneticist can PASTE or upload / drag-drop their actual alignment (a Stockholm file with an
 * embedded tree, or an aligned FASTA + a separate Newick), and the app parses it CLIENT-SIDE, shows a
 * live inspection line, and offers a prepared `.stk` download the CLI runs unchanged.  This is
 * ADDITIVE to the file-PATH flow in the Files panel — a user who already has a `.stk` on disk can keep
 * typing its path and ignore this panel entirely.
 *
 * All parsing/formatting logic lives in the pure `../data-input` module (unit-tested); this component
 * only holds the textarea state, wires uploads/drag-drop, and renders the result.
 */
import { useEffect, useMemo, useState, type DragEvent } from 'react';
import type { History } from '../../../ts/history';
import { historyToStockholm } from '../../../ts/history';
import { Panel } from './ui';
import { MsaOverview } from './MsaOverview';
import { Collapse } from '../components/Collapse';
import { detectFormat, parseData, resolveAlphabet, type ParseResult } from '../data-input';

const ACCEPT = '.stk,.sto,.stockholm,.fasta,.fa,.fna,.faa,.aln,.afa,.nwk,.tree,.newick,.txt';

export function DataPanel({ alphabetSpec, onParsed }: {
    /** The app's alphabet SPEC ('auto' | preset | a custom string) — resolved against the pasted text. */
    alphabetSpec: string;
    /** Reports the parsed history + prepared Stockholm up to App (for state + input-path defaulting);
     *  called with `null, null` whenever there is no valid parse.  Must be stable (App wraps it). */
    onParsed: (history: History | null, preparedStk: string | null) => void;
}) {
    const [primary, setPrimary] = useState('');
    const [treeText, setTreeText] = useState('');
    const [dragPrimary, setDragPrimary] = useState(false);
    const [dragTree, setDragTree] = useState(false);

    const fmt = useMemo(() => detectFormat(primary), [primary]);
    // The optional second Newick input only applies to the aligned-FASTA + tree case.
    const showTree = fmt === 'fasta';

    const { result, preparedStk } = useMemo((): { result: ParseResult | null; preparedStk: string | null } => {
        if (primary.trim() === '') return { result: null, preparedStk: null };
        let alphabet;
        try {
            alphabet = resolveAlphabet(alphabetSpec, primary, fmt);
        } catch (e) {
            return { result: { error: `Invalid alphabet: ${String((e as Error).message ?? e)}` }, preparedStk: null };
        }
        const r = parseData(primary, showTree ? treeText : undefined, alphabet);
        let stk: string | null = null;
        if (r.history) {
            try { stk = historyToStockholm(r.history, alphabet); } catch { stk = null; }
        }
        return { result: r, preparedStk: stk };
    }, [primary, treeText, alphabetSpec, fmt, showTree]);

    // Lift the successful parse (history + prepared .stk) to App; clear it otherwise.
    useEffect(() => {
        if (result?.history && preparedStk) onParsed(result.history, preparedStk);
        else onParsed(null, null);
    }, [result, preparedStk, onParsed]);

    const readInto = (set: (s: string) => void) => (file: File | undefined) => {
        if (!file) return;
        file.text().then(set).catch(() => { /* unreadable file — leave the textarea as-is */ });
    };
    const onDrop = (set: (s: string) => void, setDrag: (b: boolean) => void) => (e: DragEvent) => {
        e.preventDefault();
        setDrag(false);
        readInto(set)(e.dataTransfer.files?.[0]);
    };
    const dragOver = (setDrag: (b: boolean) => void) => (e: DragEvent) => { e.preventDefault(); setDrag(true); };

    const download = () => {
        if (!preparedStk) return;
        const blob = new Blob([preparedStk], { type: 'text/plain' });
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = 'prepared.stk';
        a.click();
        URL.revokeObjectURL(url);
    };

    return (
        <Panel title="Sequence data">
            <p className="small muted data-intro">
                Paste or drop your alignment to prepare it in the browser — a <strong>Stockholm</strong> file with an
                embedded tree, or an <strong>aligned FASTA</strong> plus a separate <strong>Newick</strong> tree. Or skip
                this and point the Files panel at a <code>.stk</code> path you already have.
            </p>

            <label className="opt opt-value path data-field">
                <span className="opt-flag">Alignment data</span>
                <div
                    className={`dropzone${dragPrimary ? ' dragging' : ''}`}
                    onDragOver={dragOver(setDragPrimary)}
                    onDragLeave={() => setDragPrimary(false)}
                    onDrop={onDrop(setPrimary, setDragPrimary)}
                >
                    <textarea
                        className="data-textarea"
                        value={primary}
                        spellCheck={false}
                        onChange={(e) => setPrimary(e.target.value)}
                        placeholder={'Paste here, or drop a file.\n\n# STOCKHOLM 1.0        (alignment + tree)\n>seq  ACGT…         (aligned FASTA — add its Newick tree below)\n(A:0.1,B:0.1);         (a Newick tree on its own)'}
                    />
                </div>
                <input className="data-file" type="file" accept={ACCEPT}
                    onChange={(e) => readInto(setPrimary)(e.target.files?.[0] ?? undefined)} />
            </label>

            <Collapse open={showTree}>
                <label className="opt opt-value path data-field">
                    <span className="opt-flag">Tree (Newick)</span>
                    <div
                        className={`dropzone dropzone-tree${dragTree ? ' dragging' : ''}`}
                        onDragOver={dragOver(setDragTree)}
                        onDragLeave={() => setDragTree(false)}
                        onDrop={onDrop(setTreeText, setDragTree)}
                    >
                        <textarea
                            className="data-textarea data-textarea-tree"
                            value={treeText}
                            spellCheck={false}
                            onChange={(e) => setTreeText(e.target.value)}
                            placeholder={'Paste or drop the Newick tree for this FASTA, e.g.  (A:0.1,B:0.1);'}
                        />
                    </div>
                    <input className="data-file" type="file" accept={ACCEPT}
                        onChange={(e) => readInto(setTreeText)(e.target.files?.[0] ?? undefined)} />
                </label>
            </Collapse>

            {result?.summary && (
                <p className="data-status data-ok">
                    ✓ {result.summary.nSeqs} sequence{result.summary.nSeqs === 1 ? '' : 's'} ×{' '}
                    {result.summary.nCols} column{result.summary.nCols === 1 ? '' : 's'},{' '}
                    {result.summary.leafNames.length} tree tip{result.summary.leafNames.length === 1 ? '' : 's'}
                </p>
            )}

            {result?.overview && (
                <MsaOverview names={result.overview.names} symbols={result.overview.symbols} matrix={result.overview.matrix} />
            )}

            {result?.needs === 'tree' && (
                <p className="data-status data-needs">
                    That is an aligned FASTA with no tree. Paste or drop its <strong>Newick tree</strong> in the field
                    above to prepare it. If your sequences are <em>not</em> aligned, or you have no tree, build one on the
                    command line first: <code>evolmoves init -i seqs.fasta -m model.json [--newick tree.nwk] -o prepared.stk</code>.
                </p>
            )}

            {result?.needs === 'alignment' && (
                <p className="data-status data-needs">
                    That is a Newick tree on its own — a tree alone can't be prepared. Paste your <strong>aligned
                    sequences</strong> (FASTA or Stockholm) as the alignment data above; if this is a FASTA case, this
                    tree field will appear for the Newick.
                </p>
            )}

            {result?.error && <p className="data-status opt-error data-err">⚠ {result.error}</p>}

            <div className="actions data-actions">
                <button onClick={download} disabled={!preparedStk}>Download prepared .stk</button>
                <span className="run-hint">then point the input above at <code>prepared.stk</code></span>
            </div>
        </Panel>
    );
}
