/**
 * useFileDrop — the reusable drag-drop + file-read primitive shared by every {@link SourceInput}
 * (and any future consumer that accepts a file).  It bundles the ways a browser hands a file to the
 * page — a hidden `<input type="file">` opened by an Upload button, and a drag-drop target — and
 * funnels ALL of them to a single `onFile(text, filename)` callback.  The consumer decides what the
 * content means (an alignment to parse, a model JSON to hold, …).
 *
 * Return value:
 *   - `dragging`        — true while a file is dragged over the target (apply a highlight class).
 *   - `dragProps`       — spread onto the drop-target element (`onDragOver/Enter/Leave/Drop`).
 *   - `openFileDialog()`— programmatically open the OS file-picker (wire to an Upload button).
 *   - `inputProps`      — spread onto a hidden `<input type="file">` (carries the ref the dialog clicks).
 *
 * `stopPropagation` (opt-in) makes the handlers stop drag events from bubbling, so a NESTED drop zone
 * (e.g. the alignment's separate Newick box inside the alignment's own drop area) routes the file to
 * itself instead of ALSO hitting the enclosing drop target.
 */
import { useCallback, useRef, useState, type ChangeEvent, type DragEvent, type RefObject } from 'react';

export interface FileDropBindings {
    dragging: boolean;
    dragProps: {
        onDragOver: (e: DragEvent) => void;
        onDragEnter: (e: DragEvent) => void;
        onDragLeave: (e: DragEvent) => void;
        onDrop: (e: DragEvent) => void;
    };
    openFileDialog: () => void;
    inputProps: {
        ref: RefObject<HTMLInputElement>;
        type: 'file';
        onChange: (e: ChangeEvent<HTMLInputElement>) => void;
        style: { display: 'none' };
    };
}

export function useFileDrop(
    onFile: (text: string, filename: string) => void,
    opts?: { stopPropagation?: boolean },
): FileDropBindings {
    const inputRef = useRef<HTMLInputElement>(null);
    const [dragging, setDragging] = useState(false);
    const stopProp = opts?.stopPropagation ?? false;

    const readFile = useCallback((file: File | undefined) => {
        if (!file) return;
        file.text().then((text) => onFile(text, file.name)).catch(() => { /* unreadable file — leave state as-is */ });
    }, [onFile]);

    const onDragOver = useCallback((e: DragEvent) => { e.preventDefault(); if (stopProp) e.stopPropagation(); }, [stopProp]);
    const onDragEnter = useCallback((e: DragEvent) => { e.preventDefault(); if (stopProp) e.stopPropagation(); setDragging(true); }, [stopProp]);
    const onDragLeave = useCallback((e: DragEvent) => {
        if (stopProp) e.stopPropagation();
        // Ignore leaves fired while moving between the target's OWN children (avoids highlight flicker).
        if (e.currentTarget instanceof Node && e.relatedTarget instanceof Node && e.currentTarget.contains(e.relatedTarget)) return;
        setDragging(false);
    }, [stopProp]);
    const onDrop = useCallback((e: DragEvent) => {
        e.preventDefault();
        if (stopProp) e.stopPropagation();
        setDragging(false);
        readFile(e.dataTransfer.files?.[0]);
    }, [readFile, stopProp]);

    const onChange = useCallback((e: ChangeEvent<HTMLInputElement>) => {
        readFile(e.target.files?.[0] ?? undefined);
        e.target.value = '';   // reset so picking the SAME file again still fires `change`
    }, [readFile]);

    const openFileDialog = useCallback(() => inputRef.current?.click(), []);

    return {
        dragging,
        dragProps: { onDragOver, onDragEnter, onDragLeave, onDrop },
        openFileDialog,
        inputProps: { ref: inputRef, type: 'file', onChange, style: { display: 'none' } },
    };
}
