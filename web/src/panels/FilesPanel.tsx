/**
 * FilesPanel — input alignment, alphabet picker (when no -m model file), optional model JSON + output.
 * These feed the manifest's `inputs`/`--alphabet`/`--subst-model` (see App's `built` config assembly).
 */
import { Collapse } from '../components/Collapse';
import { Panel, PathField } from './ui';

export function FilesPanel({
    inputPath, setInputPath, modelPath, setModelPath, outputPath, setOutputPath,
    alphabet, setAlphabet, customAlphabet, setCustomAlphabet, usingModelFile, autoDetect,
}: {
    inputPath: string; setInputPath: (v: string) => void;
    modelPath: string; setModelPath: (v: string) => void;
    outputPath: string; setOutputPath: (v: string) => void;
    alphabet: string; setAlphabet: (v: string) => void;
    customAlphabet: string; setCustomAlphabet: (v: string) => void;
    usingModelFile: boolean; autoDetect: boolean;
}) {
    return (
        <Panel title="Files">
            <PathField label="Input alignment (Stockholm, with #=GF NH tree)" value={inputPath} onChange={setInputPath} placeholder="/path/to/alignment.stk" />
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
                    <label className="ap-field">
                        <span className="ap-label">Custom alphabet</span>
                        <input type="text" value={customAlphabet} disabled={usingModelFile} onChange={(e) => setCustomAlphabet(e.target.value)}
                            placeholder="e.g. ACGT  —  or comma-separated tokens (AAA,AAC,…) for codons" />
                    </label>
                </Collapse>
                <p className="ap-hint">{usingModelFile
                    ? 'Overridden by the model file.'
                    : autoDetect
                        ? 'The alphabet is detected from the alignment; a built-in substitution model + default indel rates are used — no model file needed.'
                        : 'A built-in substitution model (chosen in Sampler — proposals) + default indel rates are used — no model file needed.'}</p>
            </div>
            <PathField label="Model JSON (optional — or load your own model file, which overrides the alphabet)" value={modelPath} onChange={setModelPath} placeholder="/path/to/model.json" />
            <PathField label="Output (optional)" value={outputPath} onChange={setOutputPath} placeholder="/path/to/out.stk" />
        </Panel>
    );
}
