/**
 * useInputSources — the single home for EvolBrew's INPUT/OUTPUT state: the run-machine paths (input
 * alignment, model JSON, output), the browser-side alignment parse (pasted / uploaded text → a kernel
 * {@link History} + a prepared `.stk`), and the browser-entered CONTENT held for the model JSON and tip
 * dates (typed / uploaded text).
 *
 * When data is entered in the browser, the content is EMBEDDED INLINE in the emitted `manifest.json`
 * (via `BuilderConfig.inputData` / `modelData` / `leafAnnotationData`), so the manifest is self-contained
 * and `evolmoves launch` needs no external file.  The alternative — a typed run-machine PATH — is kept for
 * data that already lives on the machine that runs the analysis.
 *
 * Extracting this out of `App` keeps App a thin composition and lets the Inputs panel consume ONE object
 * (`sources`) instead of a dozen prop pairs.  All three source kinds share the same funnel — a typed
 * path, an uploaded/dropped file, or manual entry — via {@link SourceInput} + {@link useFileDrop}.
 */
import { useCallback, useMemo, useState } from 'react';
import type { History } from '../../ts/history';
import { historyToStockholm } from '../../ts/history';
import { detectFormat, parseData, resolveAlphabet, splitCombinedFastaNewick, type ParseResult } from './data-input';
import { inlineModelParams } from './sampler-inputs';
import type { Alphabet } from '../../ts/sequence';

/** A file the run READS whose content can be typed or uploaded in the browser (model JSON, tip dates):
 *  holds the content + a suggested filename.  Non-empty content is embedded INLINE in the manifest, so
 *  no file needs to exist on the run machine — the typed-path field alongside it stays for data already
 *  present there. */
export interface PreparedFile {
    content: string;
    filename: string;
    hasContent: boolean;
    /** Set content from manual entry (keeps the current filename). */
    setContent: (text: string) => void;
    /** Funnel an uploaded / dropped file (content + its name). */
    onFile: (text: string, filename: string) => void;
}

function usePreparedFile(defaultName: string): PreparedFile {
    const [content, setContentState] = useState('');
    const [filename, setFilename] = useState(defaultName);

    const apply = useCallback((text: string, name?: string) => {
        setContentState(text);
        if (name) setFilename(name);
    }, []);

    return {
        content, filename, hasContent: content.trim() !== '',
        setContent: (text) => apply(text),
        onFile: (text, name) => apply(text, name),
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
    /** The prepared Stockholm string (from `historyToStockholm`), embedded INLINE in the manifest as
     *  `inputData` when the alignment parsed in-browser. */
    preparedStk: string | null;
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
    /** The parsed History (present iff the alignment parsed). */
    parsedHistory: History | null;
    /** The prepared Stockholm string embedded inline as `inputData` (present iff the alignment parsed). */
    preparedStk: string | null;
    alignment: AlignmentSource;
    model: PreparedFile;
    dates: PreparedFile;
    modelAlphabet: Alphabet | null;
    modelError: string | null;
}

/**
 * @param alphabetSpec  the app's alphabet SPEC ('auto' | preset | custom string) — resolved against the
 *                      pasted alignment text.
 * @param datesPath / setDatesPath  the tip-dates PATH lives in the model-selection option store (it is
 *                      an option the manifest builder reads for the on-machine-file case), so it is
 *                      threaded in rather than owned here; the dates CONTENT (embedded inline) is owned here.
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
    const model = usePreparedFile('model.json');
    const dates = usePreparedFile('dates.tsv');
    const modelInfo = useMemo(() => {
        if (modelPath.trim() !== '' || !model.hasContent) return { alphabet: null, error: null };
        try { return { alphabet: inlineModelParams(JSON.parse(model.content)).alphabet, error: null }; }
        catch (e) { return { alphabet: null, error: `Invalid model JSON: ${String((e as Error).message ?? e)}` }; }
    }, [modelPath, model.content, model.hasContent]);

    // A combined FASTA+Newick paste splits into FASTA + tree; the format is sniffed on the FASTA half.
    const split = useMemo(() => splitCombinedFastaNewick(primary), [primary]);
    const fmt = useMemo(() => detectFormat(split.newick ? split.fasta : primary), [split, primary]);
    // The separate Newick box only helps a FASTA that carries no embedded tree.
    const showTree = fmt === 'fasta' && !split.newick;

    const { result, preparedStk } = useMemo((): { result: ParseResult | null; preparedStk: string | null } => {
        if (primary.trim() === '') return { result: null, preparedStk: null };
        let alphabet;
        try {
            alphabet = modelInfo.alphabet ?? resolveAlphabet(alphabetSpec, split.newick ? split.fasta : primary, fmt);
        } catch (e) {
            return { result: { error: `Invalid alphabet: ${String((e as Error).message ?? e)}` }, preparedStk: null };
        }
        const r = parseData(primary, showTree ? treeText : undefined, alphabet);
        let stk: string | null = null;
        if (r.history) { try { stk = historyToStockholm(r.history, alphabet); } catch { stk = null; } }
        return { result: r, preparedStk: stk };
    }, [primary, treeText, alphabetSpec, fmt, showTree, split, modelInfo]);

    const parsedHistory = result?.history ?? null;

    // datesPath / setDatesPath are threaded from the option store for the typed-path (on-machine-file)
    // case; the dates CONTENT is embedded inline via `dates` above.  Keep the references live so the
    // typed-path field stays wired without re-plumbing.
    void datesPath; void setDatesPath;

    return {
        inputPath, setInputPath, modelPath, setModelPath, outputPath, setOutputPath,
        parsedHistory, preparedStk,
        alignment: {
            primary, setPrimary, treeText, setTreeText, showTree,
            result, preparedStk,
            onFile: (text: string) => setPrimary(text),
        },
        model, dates, modelAlphabet: modelInfo.alphabet, modelError: modelInfo.error,
    };
}
