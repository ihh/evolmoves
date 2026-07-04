/**
 * SelectedModelPanel — the read-only summary of the model the form currently describes: the base
 * substitution/indel models (shown unless a plugin claims that factor) + each active plugin, with its
 * doc and its declared output types.  An INFERRED output (a posterior) is greyed when the plugin that
 * produces it is fully fixed (nothing sampled) — its posteriors would be moot.
 */
import { Panel, Markdown } from './ui';
import { sampleControls, isControlChecked } from './model-helpers';
import type { RegistryFile, PluginDescriptor } from '../registry';
import type { ModelSelection } from '../useModelSelection';

// Output types whose existence depends on something being sampled (grey them when fully fixed);
// structural / reconstruction outputs (tree, alignment, ancestral labels) are always produced.
const INFERRED_OUTPUTS = new Set(['scalar-posterior', 'site-quantity', 'node-quantity', 'coupling-matrix']);

export function SelectedModelPanel({
    registry, substClaimed, indelClaimed, activeDescriptors, sel,
}: {
    registry: RegistryFile;
    substClaimed: boolean;
    indelClaimed: boolean;
    activeDescriptors: PluginDescriptor[];
    sel: ModelSelection;
}) {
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
                        <div className="ai-name">{registry.baseModels.substitution.label}</div>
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
                                            <span className="ai-otype">{o}</span>
                                            {meaning && <> — {meaning}</>}
                                        </li>
                                    );
                                })}
                            </ul>
                        )}
                    </li>
                ))}
            </ul>
        </Panel>
    );
}
