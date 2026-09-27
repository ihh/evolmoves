/**
 * SelectedModelPanel — the read-only summary of the model the form currently describes: the base
 * substitution/indel models (shown unless a plugin claims that factor) + each active plugin, with its
 * doc and its declared output types.  An INFERRED output (a posterior) is greyed when the plugin that
 * produces it is fully fixed (nothing sampled) — its posteriors would be moot.
 */
import { Panel, Markdown } from './ui';
import { sampleControls, isControlChecked } from './model-helpers';
import { proposalModelByName, autoPickProposalModel, type AlphabetKind } from '../../../ts/proposal-models';
import type { RegistryFile, PluginDescriptor } from '../registry';
import type { ModelSelection } from '../useModelSelection';
import type { GpuPolicy } from '../../../ts/gpu-policy';

// Output types whose existence depends on something being sampled (grey them when fully fixed);
// structural / reconstruction outputs (tree, alignment, ancestral labels) are always produced.
const INFERRED_OUTPUTS = new Set(['scalar-posterior', 'site-quantity', 'node-quantity', 'coupling-matrix']);

export function SelectedModelPanel({
    registry, substClaimed, indelClaimed, activeDescriptors, sel,
    usingModel, autoDetect, substModel, modelPath, alphaKind,
    gpuPolicy, setGpuPolicy,
}: {
    registry: RegistryFile;
    substClaimed: boolean;
    indelClaimed: boolean;
    activeDescriptors: PluginDescriptor[];
    sel: ModelSelection;
    usingModel: boolean;
    autoDetect: boolean;
    substModel: string;
    modelPath: string;
    alphaKind: AlphabetKind;
    /** Compute backend for ALL likelihood evaluation (Felsenstein + Forward + BMTR's batched Forward)
     *  — independent of the sampler, so it lives here with the model rather than in the run section. */
    gpuPolicy: GpuPolicy;
    setGpuPolicy: (p: GpuPolicy) => void;
}) {
    // Name the ACTUAL base substitution model that will run (mirrors the Substitution panel), so the
    // summary is concrete — a `-m` file basename, "auto-detected", or the chosen/default built-in.
    const resolvedSubstName = (() => {
        if (usingModel) return modelPath.trim() ? `model file ${modelPath.trim().split(/[/\\]/).pop()}` : `inline model JSON (${alphaKind})`;
        if (autoDetect) return 'auto-detected from your data';
        const m = (substModel ? proposalModelByName(substModel) : undefined) ?? autoPickProposalModel(alphaKind);
        return m ? m.displayName : 'built-in';
    })();
    const pluginFullyFixed = (d: PluginDescriptor): boolean => {
        // (M7) A plugin that always samples intrinsically (dynfield/tkfdp DP Gibbs) is never "fully
        // fixed" — its inferred outputs (e.g. coupling-matrix) stay live even with no explicit toggle on.
        if (d.intrinsicSampling) return false;
        const ctrls = sampleControls(d);
        return ctrls.length > 0 && ctrls.every((c) => !isControlChecked(c, sel.isSampled));
    };

    return (
        <Panel title="Selected model">
            <ul className="active-list">
                {!substClaimed && (
                    <li className="active-item base-model">
                        <div className="ai-name">{registry.baseModels.substitution.label} — {resolvedSubstName}</div>
                        <div className="ai-doc"><Markdown text={registry.baseModels.substitution.doc} /></div>
                    </li>
                )}
                {!indelClaimed && (
                    <li className="active-item base-model">
                        <div className="ai-name">{registry.baseModels.indel.label}</div>
                        <div className="ai-doc"><Markdown text={registry.baseModels.indel.doc} /></div>
                    </li>
                )}
                {activeDescriptors.map((d) => (
                    <li key={d.name} className="active-item">
                        <div className="ai-name">{d.displayName}</div>
                        {d.doc && <div className="ai-doc"><Markdown text={d.doc} /></div>}
                        {d.outputs && d.outputs.length > 0 && (
                            <ul className="ai-outputs">
                                {d.outputs.map((o) => {
                                    const meaning = d.outputDocs?.[o] ?? registry.outputTypeTable[o]?.description;
                                    // Grey an inferred output when nothing that determines it is being sampled.
                                    const muted = INFERRED_OUTPUTS.has(o) && pluginFullyFixed(d);
                                    return (
                                        <li key={o} className={muted ? 'output-muted' : undefined}
                                            title={muted ? 'Not inferred under the current sampling config (see Parameters).' : undefined}>
                                            <span className="ai-otype" title={o}>{registry.outputTypeTable[o]?.label ?? o}</span>
                                            {meaning && <> — {meaning}</>}
                                        </li>
                                    );
                                })}
                            </ul>
                        )}
                    </li>
                ))}
            </ul>

            {/* Compute backend — governs ALL likelihood evaluation (Felsenstein + Forward + BMTR's
                batched Forward), independent of the sampler, so it belongs with the model.  Also sets
                the ledger verification tier. */}
            <div className="compute-backend">
                <div className="ai-name">Compute backend</div>
                <p className="small muted" title="The compute backend also sets the ledger verification tier. CPU/WASM (f64) is bit-reproducible → a bit-exact, independently-verifiable chain. GPU (WebGPU/WGSL f32) is faster on large alignments but not bit-reproducible → a statistically-trusted chain (its blocks aren't re-run-verifiable; reputation transfers from your CPU work).">
                    Where every likelihood is evaluated (also sets the ledger verification tier):
                </p>
                <label className="opt opt-bool">
                    <input type="radio" name="gpuPolicy" checked={gpuPolicy === 'neither'} onChange={() => setGpuPolicy('neither')} />
                    <span className="opt-flag">CPU / WASM — bit-exact (verifiable)</span>
                </label>
                <label className="opt opt-bool">
                    <input type="radio" name="gpuPolicy" checked={gpuPolicy === 'both'} onChange={() => setGpuPolicy('both')} />
                    <span className="opt-flag">GPU — faster (statistical)</span>
                </label>
            </div>
        </Panel>
    );
}
