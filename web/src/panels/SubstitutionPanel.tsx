/**
 * SubstitutionPanel — the substitution-FACTOR radio, a bespoke bucketed variant of `RadioGroup`
 * (like the Trees panel): the factor plugins are grouped under alphabet sub-headers, with a "none"
 * option (the base / -m model) and each selected item's inline parameter sub-form.
 *
 * The base ("none") radio names the ACTUAL resolved base model — the `-m` file, the auto-detected
 * built-in, or the explicitly-chosen built-in — so the user is never told a generic "empirical model".
 *
 * The per-item sub-form is wrapped in `Collapse` (like `RadioGroup`) so switching factors contracts
 * the previous factor's sub-params smoothly rather than jumping (Task B).
 */
import { Collapse } from '../components/Collapse';
import { Panel, pluginSub } from './ui';
import { SUBST_FACTOR_SUBGROUPS } from './model-helpers';
import { type AlphabetKind, type ProposalReadyModel } from '../../../ts/proposal-models';
import { pluginServesAlphabet } from '../../../ts/plugin-registry';
import type { PluginDescriptor } from '../registry';
import type { ModelSelection } from '../useModelSelection';

export function SubstitutionPanel({
    substFactors, sel, usingModelFile, autoDetect, substModel, setSubstModel, substModelOptions, modelPath, alphaKind,
}: {
    substFactors: PluginDescriptor[];
    sel: ModelSelection;
    usingModelFile: boolean;
    autoDetect: boolean;
    substModel: string;
    setSubstModel: (v: string) => void;
    substModelOptions: ProposalReadyModel[];
    modelPath: string;
    alphaKind: AlphabetKind;
}) {
    const activeSubstFactor = sel.selectedInGroup('substitution-factor');
    const renderSub = (d: PluginDescriptor) => pluginSub(d, sel.optValues, sel.setOpt);

    // The point substitution model = the target (when no override below is chosen) AND the fixed alignment
    // proposal.  For an explicit alphabet it's a DROPDOWN (the models serving that alphabet); for a `-m`
    // file or auto-detect there is nothing to pick, so we just name it.
    const explicitAlphabet = !usingModelFile && !autoDetect;
    const baseModelLabel = usingModelFile
        ? `Model file: ${modelPath.trim().split(/[/\\]/).pop() || 'your model'}`
        : 'Built-in model (auto-detected from your data)';

    // (M9) Hide factors whose model the current data can't be (e.g. the 61-codon GY94 factors on protein
    // data — selecting one would build a clean manifest that crashes at launch).  ONE generic rule,
    // `pluginServesAlphabet` — NO per-factor "if codon" test.  Unknown alphabet (a model file or
    // auto-detect ⇒ effectiveAlpha undefined) shows everything; the builder validates once it resolves.
    const effectiveAlpha = explicitAlphabet ? alphaKind : undefined;
    const served = substFactors.filter((d) => pluginServesAlphabet(d, effectiveAlpha));
    // The substitution-factor radio, bucketed by alphabet (mirrors the Trees panel).  Any factor not
    // named in SUBST_FACTOR_SUBGROUPS lands in a trailing "Other" bucket; each bucket keeps the
    // descriptor priority order (substFactors is already priority-sorted).
    const buckets = SUBST_FACTOR_SUBGROUPS.map((sg) => ({
        title: sg.title,
        items: served.filter((d) => sg.names.includes(d.name)),
    }));
    const listed = new Set(SUBST_FACTOR_SUBGROUPS.flatMap((sg) => sg.names));
    const other = served.filter((d) => !listed.has(d.name));
    if (other.length) buckets.push({ title: 'Other', items: other });

    return (
        <Panel title="Substitution model">
            <div className="radio-group">
                <div className="radio-item subst-base">
                    <label className="radio" title="The substitution model applied at each site. Choose a factor below to replace it with a mixture, codon-selection, or covariation model.">
                        <input type="radio" name="subst-factor" checked={activeSubstFactor === ''} onChange={() => sel.clearGroup('substitution-factor')} />
                        <span>{explicitAlphabet ? 'Substitution model' : baseModelLabel}</span>
                    </label>
                    {explicitAlphabet && (
                        <select className="subst-model-select" value={substModel} onChange={(e) => setSubstModel(e.target.value)}>
                            {substModelOptions.map((m) => <option key={m.name} value={m.name}>{m.displayName}</option>)}
                        </select>
                    )}
                    {explicitAlphabet && (alphaKind === 'dna' || alphaKind === 'rna') && (
                        <span className="small muted">Running GTR? Pick a base model here, then enable “Sample GTR substitution parameters” under Parameters.</span>
                    )}
                </div>
                {buckets.map((b) => b.items.length > 0 && (
                    <div className="radio-bucket" key={b.title}>
                        <div className="radio-subheader">{b.title}</div>
                        {b.items.map((d) => (
                            <div className="radio-item" key={d.name}>
                                <label className="radio" title={d.description}>
                                    <input type="radio" name="subst-factor" checked={activeSubstFactor === d.name} onChange={() => sel.selectPlugin(d.name, true)} />
                                    <span>{d.displayName}</span>
                                </label>
                                <Collapse open={activeSubstFactor === d.name}>{renderSub(d)}</Collapse>
                            </div>
                        ))}
                    </div>
                ))}
            </div>
        </Panel>
    );
}
