/**
 * FilesPanel — input alignment, alphabet picker (when no -m model file), optional tip dates + model JSON
 * + output.  These feed the manifest's `inputs`/`--alphabet`/`--subst-model`/`--dates` (see App's `built`
 * config).  The tip-dates field is error-styled when an active plugin declares it required (M10 —
 * `datesRequired` is derived generically from `requiresInput`, NOT from a tree-prior name list).
 */
import { Collapse } from '../components/Collapse';
import { Panel, PathField } from './ui';

export function FilesPanel({
    inputPath, setInputPath, modelPath, setModelPath, outputPath, setOutputPath,
    alphabet, setAlphabet, customAlphabet, setCustomAlphabet, usingModelFile, autoDetect,
    datesValue, setDates, datesRequired,
}: {
    inputPath: string; setInputPath: (v: string) => void;
    modelPath: string; setModelPath: (v: string) => void;
    outputPath: string; setOutputPath: (v: string) => void;
    alphabet: string; setAlphabet: (v: string) => void;
    customAlphabet: string; setCustomAlphabet: (v: string) => void;
    usingModelFile: boolean; autoDetect: boolean;
    datesValue: string; setDates: (v: string) => void;
    /** (M10) Some active plugin `requiresInput: ['dates']` — derived generically in App. */
    datesRequired: boolean;
}) {
    const customEmpty = alphabet === 'custom' && !usingModelFile && customAlphabet.trim() === '';
    return (
        <Panel title="Files">
            <PathField label="Input alignment" value={inputPath} onChange={setInputPath} placeholder="/path/to/alignment.stk"
                hint={<>Must be a Stockholm alignment with a guide tree on a <code>#=GF NH</code> line. Have FASTA + a
                    separate Newick tree? Run <code>evolmoves init -i seqs.fasta -m model.json [--newick tree.nwk] -o
                    prepared.stk</code> first, then point here at <code>prepared.stk</code>.</>} />
            <div className={`alphabet-picker${usingModelFile ? ' ap-disabled' : ''}`}>
                <label className="ap-field">
                    <span className="ap-label">Alphabet</span>
                    <select value={alphabet} disabled={usingModelFile} onChange={(e) => setAlphabet(e.target.value)}>
                        <option value="auto">Auto-detect (from the alignment)</option>
                        <option value="dna">DNA</option>
                        <option value="rna">RNA</option>
                        <option value="protein">Protein</option>
                        <option value="codon">Codons (universal code, no stops)</option>
                        <option value="custom">Custom…</option>
                    </select>
                </label>
                <Collapse open={alphabet === 'custom' && !usingModelFile}>
                    <label className={`ap-field${customEmpty ? ' ap-error' : ''}`}>
                        <span className="ap-label">Custom alphabet</span>
                        <input type="text" value={customAlphabet} disabled={usingModelFile} onChange={(e) => setCustomAlphabet(e.target.value)}
                            placeholder="e.g. ACGT  —  or comma-separated tokens (AAA,AAC,…) for codons" />
                    </label>
                    <Collapse open={customEmpty}>
                        <p className="param-warning">⚠ Enter an alphabet, or the run falls back to auto-detect.</p>
                    </Collapse>
                </Collapse>
                <p className="ap-hint">{usingModelFile
                    ? 'Overridden by the model file.'
                    : autoDetect
                        ? 'The alphabet is detected from the alignment; a built-in substitution model + default indel rates are used — no model file needed.'
                        : 'A built-in substitution model (chosen under Substitution model) + default indel rates are used — no model file needed.'}</p>
            </div>
            <PathField label="Tip dates (optional)" value={datesValue} onChange={setDates} placeholder="/path/to/dates.tsv"
                error={datesRequired && datesValue.trim() === ''}
                hint={datesRequired
                    ? 'Required by the selected dated/serial tree prior — without it every tip is age 0 and the run is degenerate. TSV: leaf name → decimal-year date.'
                    : 'TSV: leaf name → decimal-year sampling date. Needed for dated / serially-sampled tree priors.'} />
            <PathField label="Model parameters JSON (optional)" value={modelPath} onChange={setModelPath} placeholder="/path/to/model.json"
                hint="Most users leave this blank and use an alphabet + built-in model above. A model file specifies the alphabet, substitution matrix, and indel rates, and overrides the alphabet picker." />
            <PathField label="Output (optional)" value={outputPath} onChange={setOutputPath} placeholder="/path/to/out.stk" />
        </Panel>
    );
}
