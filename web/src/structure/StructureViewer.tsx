/**
 * StructureViewer — the HEAVY, LAZY-loaded 3-D panel.  It is the ONLY module that imports NGL, so
 * `React.lazy(() => import('./StructureViewer'))` puts NGL (three.js + the whole molecular viewer) in its
 * OWN Vite chunk that downloads only when the user opens the structure view.  It fetches the reference
 * mmCIF live (AlphaFold / PDB) and paints the cartoon by the per-site quantity via the SHARED confidence
 * ramp (so the 3-D matches the MSA support track), mapping structure residue → colour with
 * {@link residueColorInt}.
 *
 * Default export (React.lazy requires one).
 */
import { useEffect, useRef, useState } from 'react';
import { Stage, ColormakerRegistry } from 'ngl';
import { residueColorInt } from './color';
import { supportColor, rgbToInt } from '../panels/msa-palette';

export interface StructureViewerProps {
    /** mmCIF URL to load (AlphaFold / RCSB). */
    url: string;
    /** human label ("AlphaFold P69905"). */
    label: string;
    /** structure residue number → per-site value (from {@link mapColumnValuesToResidues}). */
    byResidue: Map<number, number>;
    /** name of the per-site quantity being painted (legend + tooltip). */
    quantityLabel?: string;
    /** OPTIONAL residue number to spotlight (the LINKED-view hover from the MSA); `null`/undefined = none. */
    highlightResno?: number | null;
    /** OPTIONAL callback fired when the user hovers a structure residue (or `null` on mouse-out) — the
     *  reverse link that drives the MSA column highlight.  Absent ⇒ the plain (unlinked) NGL panel. */
    onHoverResno?: (resno: number | null) => void;
}

export default function StructureViewer({ url, label, byResidue, quantityLabel = 'per-site value', highlightResno = null, onHoverResno }: StructureViewerProps) {
    const hostRef = useRef<HTMLDivElement>(null);
    const stageRef = useRef<Stage | null>(null);
    // The loaded NGL structure component + the current spotlight representation (added/removed as the
    // linked hover changes) — kept in refs so the highlight effect doesn't re-load the structure.
    const compRef = useRef<{ addRepresentation: (t: string, p: unknown) => unknown } | null>(null);
    const highlightRepRef = useRef<{ dispose: () => void } | null>(null);
    const onHoverRef = useRef(onHoverResno);
    onHoverRef.current = onHoverResno; // always call the latest without re-loading the stage
    const [status, setStatus] = useState<'loading' | 'ready' | 'error'>('loading');
    const [message, setMessage] = useState('');

    useEffect(() => {
        const host = hostRef.current;
        if (!host) return;
        let disposed = false;
        setStatus('loading');
        setMessage('');

        const stage = new Stage(host, { backgroundColor: 'white' });
        stageRef.current = stage;
        // A colormaker over the SHARED ramp: each atom coloured by its residue's per-site value.  NGL's
        // `atomColor` receives an AtomProxy; we only read `.resno`, so the callback is typed loosely and
        // cast to the registry's expected constructor-function type.
        const schemeFn = function (this: { atomColor: (atom: { resno: number }) => number }) {
            this.atomColor = (atom: { resno: number }) => residueColorInt(byResidue, atom.resno);
        } as unknown as Parameters<typeof ColormakerRegistry.addScheme>[0];
        const schemeId = ColormakerRegistry.addScheme(schemeFn, 'evolbrew-per-site');

        stage.loadFile(url, { ext: 'cif' })
            .then((comp: unknown) => {
                if (disposed || !comp) return;
                const c = comp as { addRepresentation: (t: string, p: unknown) => unknown; autoView: () => void };
                c.addRepresentation('cartoon', { color: schemeId });
                // A ball+stick pass so structures NGL won't cartoon (e.g. short/no-SS) still show, coloured too.
                c.addRepresentation('backbone', { color: schemeId, visible: false });
                c.autoView();
                compRef.current = c;
                setStatus('ready');
            })
            .catch((e: unknown) => {
                if (disposed) return;
                setStatus('error');
                setMessage(`Could not load the structure (not found / rate-limited / offline?): ${String((e as Error)?.message ?? e)}`);
            });

        // The REVERSE link: forward NGL's hover to the caller as a residue number (or null on mouse-out).
        const hoveredSignal = (stage as unknown as { signals?: { hovered?: { add: (f: (p: unknown) => void) => void; remove: (f: (p: unknown) => void) => void } } }).signals?.hovered;
        const onHovered = (pickingProxy: unknown) => {
            const cb = onHoverRef.current;
            if (!cb) return;
            const atom = (pickingProxy as { atom?: { resno?: number } } | undefined)?.atom;
            cb(atom && typeof atom.resno === 'number' ? atom.resno : null);
        };
        hoveredSignal?.add(onHovered);

        const onResize = () => stage.handleResize();
        window.addEventListener('resize', onResize);

        return () => {
            disposed = true;
            window.removeEventListener('resize', onResize);
            hoveredSignal?.remove(onHovered);
            try { highlightRepRef.current?.dispose(); } catch { /* noop */ }
            highlightRepRef.current = null;
            compRef.current = null;
            try { ColormakerRegistry.removeScheme(schemeId); } catch { /* already gone */ }
            try { stage.dispose(); } catch { /* noop */ }
            stageRef.current = null;
        };
    }, [url, byResidue]);

    // The FORWARD link: spotlight the residue the MSA is hovering with a ball+stick overlay.  Runs after
    // load and whenever `highlightResno` changes; a no-op (and cheap) when unlinked (`null`).
    useEffect(() => {
        if (status !== 'ready') return;
        const c = compRef.current;
        try { highlightRepRef.current?.dispose(); } catch { /* noop */ }
        highlightRepRef.current = null;
        if (!c || highlightResno === null || highlightResno === undefined) return;
        const rep = c.addRepresentation('ball+stick', { sele: String(highlightResno), color: '#7a4fd0', aspectRatio: 2 });
        highlightRepRef.current = rep as { dispose: () => void };
    }, [highlightResno, status]);

    // A compact colour-ramp legend using the same supportColor stops as the MSA track.
    const legendStops = [0, 0.25, 0.5, 0.75, 1].map((t) => {
        const rgb = supportColor(t);
        return `rgb(${rgb[0]},${rgb[1]},${rgb[2]}) ${t * 100}%`;
    }).join(', ');
    void rgbToInt; // (kept imported for parity with the NGL colour path; tree-shaken if unused)

    return (
        <div style={{ display: 'flex', flexDirection: 'column', gap: '0.4rem' }}>
            <div className="small muted">
                {label} · painted by {quantityLabel} · {byResidue.size.toLocaleString()} residues mapped
            </div>
            <div style={{ position: 'relative', width: '100%', height: 420, border: '1px solid var(--border)', borderRadius: 8, overflow: 'hidden', background: '#fff' }}>
                <div ref={hostRef} style={{ position: 'absolute', inset: 0 }} />
                {status === 'loading' && (
                    <div style={{ position: 'absolute', inset: 0, display: 'grid', placeItems: 'center' }} className="small muted">
                        Fetching + rendering structure…
                    </div>
                )}
                {status === 'error' && (
                    <div style={{ position: 'absolute', inset: 0, display: 'grid', placeItems: 'center', padding: '1rem', textAlign: 'center' }} className="small">
                        ⚠ {message}
                    </div>
                )}
            </div>
            <div className="small muted" style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                <span>low</span>
                <span style={{ flex: '0 0 160px', height: 10, borderRadius: 5, background: `linear-gradient(to right, ${legendStops})` }} />
                <span>high</span>
                <span style={{ marginLeft: 'auto' }}>drag to rotate · scroll to zoom</span>
            </div>
        </div>
    );
}
