/**
 * AlignmentEntry — the manual-entry body for the "Input alignment" {@link SourceInput}: paste (or drop,
 * via the enclosing SourceInput) a Stockholm alignment with an embedded tree, or an aligned FASTA (with
 * its Newick pasted on its own line, or in the separate box), and see a live inspection line and a
 * bird's-eye {@link MsaOverview}.  The prepared alignment is embedded INLINE in the manifest (as
 * `inputData`) — no file to download; the Download-manifest button in the manifest panel is the deliverable.
 *
 * This is a CONTROLLED, presentational component: all state (the pasted text, the parse result, the
 * prepared `.stk`) is owned by {@link useInputSources} and passed down.  The parsing itself lives in the
 * pure `../data-input` module (unit-tested).  A phylogeneticist who already has a `.stk` on disk can
 * ignore this entirely and just type its path in the SourceInput above.
 */
import type { ParseResult } from '../data-input';
import { MsaOverview } from './MsaOverview';
import { Collapse } from '../components/Collapse';
import { useFileDrop } from '../useFileDrop';

const TREE_ACCEPT = '.nwk,.tree,.newick,.txt';

export function AlignmentEntry({
    primary, setPrimary, treeText, setTreeText, showTree, result, active = true,
}: {
    primary: string; setPrimary: (v: string) => void;
    treeText: string; setTreeText: (v: string) => void;
    showTree: boolean;
    result: ParseResult | null;
    active?: boolean;
}) {
    // The separate Newick box is a NESTED drop zone; `stopPropagation` keeps a tree dropped here from
    // ALSO hitting the alignment's outer drop target (which would overwrite the FASTA with the tree).
    const treeDrop = useFileDrop((text) => setTreeText(text), { stopPropagation: true });

    return (
        <div className="alignment-entry">
            <p className="small muted data-intro">
                Paste or drop a <strong>Stockholm</strong> file (optionally with a tree), or an{' '}
                <strong>aligned FASTA</strong> — a tree is optional: give a <strong>Newick</strong> tree on its own line
                here (or in the separate box below), or leave it out and a starting tree is built for you.
            </p>

            <div className="dropzone">
                <textarea
                    className="data-textarea"
                    aria-label="Alignment content"
                    value={primary}
                    spellCheck={false}
                    onChange={(e) => setPrimary(e.target.value)}
                    placeholder={'# STOCKHOLM 1.0        (alignment + tree)\n>seq  ACGT…         (aligned FASTA)\n(A:0.1,B:0.1);         (its Newick tree — same box is fine)'}
                />
            </div>

            <Collapse open={showTree}>
                <label className="opt opt-value path data-field">
                    <span className="opt-flag">Tree (Newick) — separate box (optional)</span>
                    <div
                        className={`dropzone dropzone-tree${treeDrop.dragging ? ' dragging' : ''}`}
                        {...treeDrop.dragProps}
                    >
                        <textarea
                            className="data-textarea data-textarea-tree"
                            value={treeText}
                            spellCheck={false}
                            onChange={(e) => setTreeText(e.target.value)}
                            placeholder={'Paste or drop the Newick tree for this FASTA, e.g.  (A:0.1,B:0.1);'}
                        />
                    </div>
                    <div className="data-file-row">
                        <button type="button" className="source-btn" onClick={treeDrop.openFileDialog}>Upload tree…</button>
                        <input {...treeDrop.inputProps} accept={TREE_ACCEPT} />
                    </div>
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
                    Those sequences are <em>not</em> aligned (their rows differ in length). An aligned input needs no
                    tree — one is built for you — but unaligned sequences must be aligned first. Do it on the command
                    line: <code>evolmoves init -i seqs.fasta [-m model.json] [--newick tree.nwk] -o prepared.stk</code>,
                    then load <code>prepared.stk</code> here.
                </p>
            )}

            {result?.needs === 'alignment' && (
                <p className="data-status data-needs">
                    That is a Newick tree on its own — a tree alone can't be prepared. Paste your <strong>aligned
                    sequences</strong> (FASTA or Stockholm) as the alignment above.
                </p>
            )}

            {result?.error && <p className="data-status opt-error data-err">⚠ {result.error}</p>}

            {result?.summary && active && (
                <p className="run-hint data-embedded-note">
                    Prepared in your browser and embedded directly in <code>manifest.json</code> below — no
                    separate file to download.
                </p>
            )}
        </div>
    );
}
