/**
 * LinkedMsaStructureView — the HEAVY, LAZY-loaded MSA⟷structure LINKED viewer.  It is the ONLY module that
 * imports **react-msaview** (which drags in @jbrowse/core + @jbrowse/mobx-state-tree + @mui + mobx), so
 * `React.lazy(() => import('./LinkedMsaStructureView'))` in {@link StructurePanel} puts that whole graph in
 * its OWN Vite chunk that downloads only when the user opens the linked view — exactly the chunk-split the
 * NGL {@link StructureViewer} already demonstrates.  (It also statically imports StructureViewer, so NGL
 * rides in this chunk too — both heavy viewers stay out of the entry bundle.)
 *
 * The link is the react-msaview model's documented cross-repo hover contract: reading its `mouseCol`
 * volatile and calling `setMousePos(col,row)` (the same seam jbrowse-plugin-protein3d uses to sync MSA↔3D).
 * The column⟷residue arithmetic is the pure {@link import('./linked-selection')} core (unit-tested):
 *   MSA hover column → {@link columnToResidueNumber} → NGL spotlight;
 *   NGL residue hover → {@link residueNumberToColumn} → MSA `setMousePos` highlight.
 *
 * Default export (React.lazy requires one).
 */
import { useEffect, useMemo, useRef, useState } from 'react';
import { autorun } from 'mobx';
import { MSAView as MSAViewComponent, MSAModelF, type MsaViewModel } from 'react-msaview';
import StructureViewer from './StructureViewer';
import { columnToResidueNumber, residueNumberToColumn } from './linked-selection';

export interface LinkedMsaStructureViewProps {
    /** the consensus alignment as FASTA (built by {@link import('./linked-selection').msaToFasta}). */
    fasta: string;
    /** mmCIF URL of the fetched reference structure. */
    url: string;
    /** human label for the structure ("AlphaFold P69905"). */
    label: string;
    /** structure residue number → per-site value (paints the 3-D, from {@link mapColumnValuesToResidues}). */
    byResidue: Map<number, number>;
    /** name of the painted per-site quantity (legend). */
    quantityLabel?: string;
    /** the reference alignment row (`< 0` = gap): the shared coordinate system for the column⟷residue link. */
    referenceRow: number[];
    /** the reference row's FASTA header name — react-msaview highlights it (`relativeTo`). */
    referenceName?: string;
    /** structure residue number of the reference row's first ungapped residue (auth numbering; default 1). */
    firstResno?: number;
}

export default function LinkedMsaStructureView({
    fasta, url, label, byResidue, quantityLabel = 'per-site value', referenceRow, referenceName, firstResno = 1,
}: LinkedMsaStructureViewProps) {
    // A single stable react-msaview model (an MST instance — created once, never recomputed).
    const [model] = useState<MsaViewModel>(() => MSAModelF().create({
        type: 'MsaView',
        id: `evolbrew-linked-${Math.random().toString(36).slice(2)}`,
        data: { msa: fasta },
        colWidth: 16,
        rowHeight: 16,
        ...(referenceName ? { relativeTo: referenceName } : {}),
    }));

    // Feed a new alignment in if the FASTA changes (same model instance keeps the view state).
    useEffect(() => { model.setData({ msa: fasta }); }, [model, fasta]);

    // FORWARD link: the MSA's moused-over column → the structure residue to spotlight.
    const [structHighlight, setStructHighlight] = useState<number | null>(null);
    // Guard so the reverse link (structure→MSA) doesn't ping-pong back into the structure highlight.
    const suppressRef = useRef(false);
    useEffect(() => {
        const dispose = autorun(() => {
            const col = model.mouseCol; // reading the volatile registers the mobx dependency
            if (suppressRef.current) return;
            setStructHighlight(col === undefined || col === null ? null : columnToResidueNumber(referenceRow, col, firstResno));
        });
        return dispose;
    }, [model, referenceRow, firstResno]);

    // REVERSE link: an NGL residue hover → the MSA column to mark (via the model's own hover highlight).
    const onHoverResno = useMemo(() => (resno: number | null) => {
        suppressRef.current = true;
        try {
            if (resno === null) { model.setMousePos(); setStructHighlight(null); return; }
            const col = residueNumberToColumn(referenceRow, resno, firstResno);
            setStructHighlight(resno);
            if (col === null) model.setMousePos();
            else model.setMousePos(col);
        } finally { suppressRef.current = false; }
    }, [model, referenceRow, firstResno]);

    return (
        <div style={{ display: 'flex', flexDirection: 'column', gap: '0.6rem' }}>
            <div className="small muted">
                Linked view — hover a column in the alignment to spotlight the mapped residue in the structure,
                and hover the structure to mark its column. Reference row: <strong>{referenceName || 'row 1'}</strong>.
            </div>
            <div style={{ border: '1px solid var(--border)', borderRadius: 8, overflow: 'hidden', height: 260 }}>
                <MSAViewComponent model={model} />
            </div>
            <StructureViewer
                url={url}
                label={label}
                byResidue={byResidue}
                quantityLabel={quantityLabel}
                highlightResno={structHighlight}
                onHoverResno={onHoverResno}
            />
        </div>
    );
}
