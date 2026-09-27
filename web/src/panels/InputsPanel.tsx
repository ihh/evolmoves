/**
 * InputsPanel — the single "Inputs and Outputs" panel (merges the old Files + Sequence-data panels).
 * Every file the run READS is a reusable {@link SourceInput} (typed path OR upload OR drop OR manual
 * entry, all funnelling to one content handler); the OUTPUT is a plain destination path.
 *
 * Order (Ian's spec): Input alignment → Tip dates → Model JSON → Output.  The Alphabet picker moved OUT
 * of here to the top of the Substitution panel.  All the state lives in {@link useInputSources}; this
 * panel is a thin view over the `sources` object it is handed.
 */
import { useState } from 'react';
import { Panel, PathField } from './ui';
import { SourceInput } from './SourceInput';
import { AlignmentEntry } from './DataPanel';
import type { InputSources, PreparedFile } from '../useInputSources';
import { WORKED_EXAMPLES, type WorkedExample } from '../examples';

/** File extensions the alignment file-picker offers (Stockholm / FASTA / Newick text). */
const ALIGN_ACCEPT = '.stk,.sto,.stockholm,.fasta,.fa,.fna,.faa,.aln,.afa,.nwk,.tree,.newick,.txt';

/** The "Load a worked example" row at the top of the Input alignment control: one button per baked-in
 *  {@link WORKED_EXAMPLES} dataset.  Clicking a button funnels the example's verbatim FASTA through the
 *  SAME paste path a user's own data uses (so it parses to a History + inline `inputData`), sets the
 *  alphabet, and surfaces the dataset's citation + source link. */
function ExampleLoader({ onLoad }: { onLoad: (ex: WorkedExample) => void }) {
    const [loaded, setLoaded] = useState<WorkedExample | null>(null);
    const load = (ex: WorkedExample) => { onLoad(ex); setLoaded(ex); };
    return (
        <div className="example-loader">
            <span className="small muted example-loader-label">Or load a worked example:</span>
            <div className="example-buttons">
                {WORKED_EXAMPLES.map((ex) => (
                    <button key={ex.id} type="button" className="source-btn" title={ex.description}
                        onClick={() => load(ex)}>{ex.name}</button>
                ))}
            </div>
            {loaded && (
                <p className="small muted example-citation">
                    <strong>{loaded.name}.</strong> {loaded.description} {loaded.citation}{' '}
                    <a href={loaded.sourceUrl} target="_blank" rel="noopener">source</a>
                </p>
            )}
        </div>
    );
}

/** Manual-entry body for a prepared file (model JSON / tip dates): a content textarea whose content is
 *  embedded INLINE in the manifest — no file to download, and no path needed on the run machine. */
function PreparedFileEntry({ file, placeholder, label, active }: { file: PreparedFile; placeholder: string; label: string; active: boolean }) {
    return (
        <div className="prepared-entry">
            <div className="dropzone">
                <textarea
                    className="data-textarea prepared-textarea"
                    aria-label={label}
                    value={file.content}
                    spellCheck={false}
                    onChange={(e) => file.setContent(e.target.value)}
                    placeholder={placeholder}
                />
            </div>
            {file.hasContent && active && (
                <p className="run-hint">Embedded directly in <code>manifest.json</code> — no file to ship.</p>
            )}
        </div>
    );
}

export function InputsPanel({ sources, datesPath, setDatesPath, datesRequired, setAlphabet }: {
    sources: InputSources;
    /** Tip-dates path (lives in the model-selection option store; threaded from App). */
    datesPath: string;
    setDatesPath: (v: string) => void;
    /** (M10) Some active plugin `requiresInput: ['dates']` — error-style the empty dates field. */
    datesRequired: boolean;
    /** Set the app's alphabet SPEC ('auto' | preset | 'custom') — a loaded example sets its declared alphabet. */
    setAlphabet: (v: string) => void;
}) {
    const { inputPath, setInputPath, modelPath, setModelPath, outputPath, setOutputPath, alignment, model, dates } = sources;

    // Loading a worked example feeds its FASTA through the same paste path (setPrimary), sets the
    // alphabet, and bumps a nonce so the alignment control auto-reveals the parsed overview.
    const [exampleNonce, setExampleNonce] = useState(0);
    const loadExample = (ex: WorkedExample) => {
        alignment.setPrimary(ex.fasta);
        setInputPath('');
        setAlphabet(ex.alphabet);
        setExampleNonce((n) => n + 1);
    };

    return (
        <Panel title="Inputs and Outputs">
            <SourceInput
                label="Input alignment"
                path={inputPath} onPath={setInputPath}
                onFile={alignment.onFile}
                accept={ALIGN_ACCEPT}
                openNonce={exampleNonce}
                topSlot={<ExampleLoader onLoad={loadExample} />}
                hint={<>Point at a <a href="https://en.wikipedia.org/wiki/Stockholm_format" target="_blank" rel="noopener">Stockholm</a>{' '}
                    alignment (optionally with a tree on a <code>#=GF NH</code> line) on the machine that runs the
                    analysis — or <strong>upload / paste</strong> your data to prepare it in the browser (aligned{' '}
                    <a href="https://en.wikipedia.org/wiki/FASTA_format" target="_blank" rel="noopener">FASTA</a>, optionally
                    with a <a href="https://en.wikipedia.org/wiki/Newick_format" target="_blank" rel="noopener">Newick</a>{' '}
                    tree, works too — a starting tree is built for you if you don't supply one).</>}
            >
                <AlignmentEntry
                    primary={alignment.primary} setPrimary={alignment.setPrimary}
                    treeText={alignment.treeText} setTreeText={alignment.setTreeText}
                    showTree={alignment.showTree}
                    result={alignment.result}
                    active={inputPath.trim() === ''}
                />
            </SourceInput>

            <SourceInput
                label="Tip dates (optional)"
                path={datesPath} onPath={setDatesPath}
                onFile={dates.onFile}
                accept=".tsv,.txt,.csv"
                error={datesRequired && datesPath.trim() === '' && !dates.hasContent}
                hint={datesRequired
                    ? 'Required by the selected dated/serial tree prior — without it every tip is age 0 and the run is degenerate. TSV: leaf name → decimal-year date.'
                    : 'TSV: leaf name → decimal-year sampling date. Needed for dated / serially-sampled tree priors.'}
            >
                <PreparedFileEntry file={dates} label="Tip dates TSV" active={datesPath.trim() === ''} placeholder={'Paste TSV rows — one per line:\nleafA\t2019.5\nleafB\t2020.1'} />
            </SourceInput>

            <SourceInput
                label="Model parameters JSON (optional)"
                path={modelPath} onPath={setModelPath}
                onFile={model.onFile}
                accept=".json"
                hint="You can safely leave this blank if you are using one of the preset models, which is the default if your alphabet is set to auto-detect (see under Substitution Model, below)."
            >
                <PreparedFileEntry file={model} label="Model parameters JSON" active={modelPath.trim() === ''} placeholder={'Paste model JSON — the alphabet, substitution matrix, and indel rates…'} />
            </SourceInput>

            <PathField label="Output (optional)" value={outputPath} onChange={setOutputPath} placeholder="/path/to/out.stk" />
        </Panel>
    );
}
