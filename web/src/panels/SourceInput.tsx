/**
 * SourceInput — one reusable control for a SOURCE file the run will READ (the input alignment, the
 * model JSON, the tip dates).  It presents the THREE ways a phylogeneticist can supply that file, all
 * funnelling to the same content handler:
 *   1. a text INPUT bound to `path` — a path on the machine that will run `evolmoves launch`;
 *   2. an **Upload** button that opens the OS file-picker;
 *   3. drag-drop anywhere on the control (dragover highlight + drop reads the first file as text);
 *   4. an **Enter manually** toggle that reveals `children` — the per-field manual-entry UI (paste a
 *      sequence alignment, paste model JSON, …).
 * Upload + drop + manual all call `onFile` / feed `children`, so a caller wires one content path.
 *
 * The drag-drop + hidden-file-input plumbing lives in {@link useFileDrop} so every SourceInput (and any
 * future consumer) reuses it.  `error` error-styles the field (the shared `opt-error` convention) when
 * a required input is empty.
 */
import { useEffect, useId, useState, type ReactNode } from 'react';
import { useFileDrop } from '../useFileDrop';
import { Collapse } from '../components/Collapse';

export function SourceInput({ label, path, onPath, onFile, accept, hint, children, error, topSlot, openNonce }: {
    label: string;
    /** The path (on the run machine) the manifest will reference. */
    path: string;
    onPath: (v: string) => void;
    /** Called with the text + name of an uploaded / dropped file. */
    onFile: (text: string, filename: string) => void;
    accept?: string;
    /** One-line guidance under the control. */
    hint?: ReactNode;
    /** An always-visible slot rendered at the top of the control (below the hint) — e.g. a
     *  "Load example" row for the alignment input. */
    topSlot?: ReactNode;
    /** The per-field manual-entry UI, revealed by the "Enter manually" toggle. */
    children?: ReactNode;
    /** Error-style the control (required-and-empty). */
    error?: boolean;
    /** Bumping this (a monotonically-increasing nonce) auto-reveals the manual panel — used when an
     *  example is loaded programmatically, so its parsed overview appears without a second click. */
    openNonce?: number;
}) {
    const id = useId();
    const [manual, setManual] = useState(false);
    useEffect(() => { if (openNonce) setManual(true); }, [openNonce]);
    // Uploading / dropping a file ALSO reveals the manual panel, so its result (the alignment overview,
    // or a prepared-file download) is visible immediately — the same funnel as typing into it.
    const handleFile = (text: string, filename: string) => { onFile(text, filename); if (children) setManual(true); };
    const { dragging, dragProps, openFileDialog, inputProps } = useFileDrop(handleFile);

    return (
        <div className={`source-input${dragging ? ' dragging' : ''}${error ? ' opt-error' : ''}`} {...dragProps}>
            <div className="source-head">
                <label className="opt-flag source-label" htmlFor={id}>{label}</label>
                <div className="source-controls">
                    <input
                        className="source-path" type="text" value={path}
                        id={id} aria-describedby={hint ? `${id}-hint` : undefined}
                        placeholder="/path/on/the/run/machine"
                        onChange={(e) => onPath(e.target.value)}
                    />
                    <button type="button" className="source-btn" aria-label={`Upload ${label}`} onClick={openFileDialog}>Upload…</button>
                    {children && (
                        <button type="button" className="source-btn source-manual" aria-expanded={manual}
                            onClick={() => setManual((m) => !m)}>
                            {manual ? 'Hide' : 'Enter manually'}
                        </button>
                    )}
                </div>
            </div>
            {hint && <p id={`${id}-hint`} className="small muted source-hint">{hint}</p>}
            {path.trim() !== '' && <p className="run-hint">Active source: file path <code>{path.trim()}</code>. Retained manual content is inactive; clear the path to use it.</p>}
            {topSlot}
            {children && <Collapse open={manual}>{children}</Collapse>}
            <input {...inputProps} accept={accept} aria-label={`Choose ${label} file`} />
            {dragging && <div className="source-drop-hint" aria-hidden>Drop file to load</div>}
        </div>
    );
}
