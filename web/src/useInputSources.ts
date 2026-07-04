/**
 * useInputSources — the single home for EvolBrew's INPUT/OUTPUT state: the run-machine paths (input
 * alignment, model JSON, output), the browser-side alignment parse (pasted / uploaded text → a kernel
 * {@link History} + a prepared `.stk`), and the "prepared file" content held for the model JSON and tip
 * dates (typed / uploaded content the user can download so a real file exists at the referenced path).
 *
 * Extracting this out of `App` keeps App a thin composition and lets the Inputs panel consume ONE object
 * (`sources`) instead of a dozen prop pairs.  All three source kinds share the same funnel — a typed
 * path, an uploaded/dropped file, or manual entry — via {@link SourceInput} + {@link useFileDrop}.
 */
import { useCallback, useEffect, useMemo, useState } from 'react';
import type { History } from '../../ts/history';
import { historyToStockholm } from '../../ts/history';
import { detectFormat, parseData, resolveAlphabet, splitCombinedFastaNewick, type ParseResult } from './data-input';

/** Trigger a client-side download of `content` as `filename`. */
function downloadText(content: string, filename: string): void {
    const blob = new Blob([content], { type: 'text/plain' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    a.click();
    URL.revokeObjectURL(url);
}

/** A file the run READS whose content can be typed or uploaded in the browser (model JSON, tip dates):
 *  holds the content + filename, auto-fills the run-machine path on first content, and offers a
 *  prepared-file download so a real file exists at the referenced path. */
export interface PreparedFile {
    content: string;
    filename: string;
    hasContent: boolean;
    /** Set content from manual entry (keeps the current filename; auto-fills the path if empty). */
    setContent: (text: string) => void;
    /** Funnel an uploaded / dropped file (content + its name; auto-fills the path if empty). */
    onFile: (text: string, filename: string) => void;
    /** Download the held content as `filename`. */
    download: () => void;
}

function usePreparedFile(defaultName: string, path: string, setPath: (v: string) => void): PreparedFile {
    const [content, setContentState] = useState('');
    const [filename, setFilename] = useState(defaultName);

    const apply = useCallback((text: string, name?: string) => {
        setContentState(text);
        const fn = name || filename || defaultName;
        if (name) setFilename(name);
        // Auto-fill the run-machine path with the prepared filename when the user hasn't typed one — so
        // the emitted manifest references a real (downloadable) file.
        if (text.trim() !== '' && path.trim() === '') setPath(fn);
    }, [defaultName, filename, path, setPath]);

    return {
        content, filename, hasContent: content.trim() !== '',
        setContent: (text) => apply(text),
        onFile: (text, name) => apply(text, name),
        download: () => downloadText(content, filename || defaultName),
    };
}

export interface AlignmentSource {
    /** The pasted / dropped alignment text (Stockholm, or FASTA ± an embedded/separate Newick). */
    primary: string;
    setPrimary: (v: string) => void;
    /** The optional separate Newick box (fallback when the tree isn't pasted with the FASTA). */
    treeText: string;
    setTreeText: (v: string) => void;
    /** Whether to show the separate Newick box (FASTA with no embedded tree). */
    showTree: boolean;
    result: ParseResult | null;
    preparedStk: string | null;
    downloadStk: () => void;
    /** Upload / drop funnels straight into the paste flow (same as typing). */
    onFile: (text: string) => void;
}

export interface InputSources {
    inputPath: string;
    setInputPath: (v: string) => void;
    modelPath: string;
    setModelPath: (v: string) => void;
    outputPath: string;
    setOutputPath: (v: string) => void;
    /** The parsed History (present iff the alignment parsed) — App defaults the input path off it. */
    parsedHistory: History | null;
    preparedStk: string | null;
    alignment: AlignmentSource;
    model: PreparedFile;
    dates: PreparedFile;
}

/**
 * @param alphabetSpec  the app's alphabet SPEC ('auto' | preset | custom string) — resolved against the
 *                      pasted alignment text.
 * @param datesPath / setDatesPath  the tip-dates path lives in the model-selection option store (it is
 *                      an option the manifest builder reads), so it is threaded in rather than owned here;
 *                      the dates CONTENT (for download / auto-fill) is owned here.
 */
export function useInputSources({ alphabetSpec, datesPath, setDatesPath }: {
    alphabetSpec: string;
    datesPath: string;
    setDatesPath: (v: string) => void;
}): InputSources {
    const [inputPath, setInputPath] = useState('');
    const [modelPath, setModelPath] = useState('');
    const [outputPath, setOutputPath] = useState('');

    const [primary, setPrimary] = useState('');
    const [treeText, setTreeText] = useState('');

    // A combined FASTA+Newick paste splits into FASTA + tree; the format is sniffed on the FASTA half.
    const split = useMemo(() => splitCombinedFastaNewick(primary), [primary]);
    const fmt = useMemo(() => detectFormat(split.newick ? split.fasta : primary), [split, primary]);
    // The separate Newick box only helps a FASTA that carries no embedded tree.
    const showTree = fmt === 'fasta' && !split.newick;

    const { result, preparedStk } = useMemo((): { result: ParseResult | null; preparedStk: string | null } => {
        if (primary.trim() === '') return { result: null, preparedStk: null };
        let alphabet;
        try {
            alphabet = resolveAlphabet(alphabetSpec, split.newick ? split.fasta : primary, fmt);
        } catch (e) {
            return { result: { error: `Invalid alphabet: ${String((e as Error).message ?? e)}` }, preparedStk: null };
        }
        const r = parseData(primary, showTree ? treeText : undefined, alphabet);
        let stk: string | null = null;
        if (r.history) { try { stk = historyToStockholm(r.history, alphabet); } catch { stk = null; } }
        return { result: r, preparedStk: stk };
    }, [primary, treeText, alphabetSpec, fmt, showTree, split]);

    const parsedHistory = result?.history ?? null;

    // Default the input path to the file the user will download (`prepared.stk`) so the emitted manifest
    // references it — never clobber a typed path.
    useEffect(() => {
        if (parsedHistory && preparedStk && inputPath.trim() === '') setInputPath('prepared.stk');
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [parsedHistory, preparedStk]);

    const downloadStk = useCallback(() => { if (preparedStk) downloadText(preparedStk, 'prepared.stk'); }, [preparedStk]);

    const model = usePreparedFile('model.json', modelPath, setModelPath);
    const dates = usePreparedFile('dates.tsv', datesPath, setDatesPath);

    return {
        inputPath, setInputPath, modelPath, setModelPath, outputPath, setOutputPath,
        parsedHistory, preparedStk,
        alignment: {
            primary, setPrimary, treeText, setTreeText, showTree,
            result, preparedStk, downloadStk,
            onFile: (text: string) => setPrimary(text),
        },
        model, dates,
    };
}
