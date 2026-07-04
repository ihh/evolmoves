/**
 * SubstitutionPanel — the substitution-FACTOR radio, a bespoke bucketed variant of `RadioGroup`
 * (like the Trees panel): the factor plugins are grouped under alphabet sub-headers, with a "none"
 * option (the empirical -m model) and each selected item's inline parameter sub-form.
 *
 * The per-item sub-form is wrapped in `Collapse` (like `RadioGroup`) so switching factors contracts
 * the previous factor's sub-params smoothly rather than jumping (Task B).
 */
import { Collapse } from '../components/Collapse';
import { Panel, pluginSub } from './ui';
import { SUBST_FACTOR_SUBGROUPS } from './model-helpers';
import type { PluginDescriptor } from '../registry';
import type { ModelSelection } from '../useModelSelection';

export function SubstitutionPanel({ substFactors, sel }: { substFactors: PluginDescriptor[]; sel: ModelSelection }) {
    const activeSubstFactor = sel.selectedInGroup('substitution-factor');
    const renderSub = (d: PluginDescriptor) => pluginSub(d, sel.optValues, sel.setOpt);

    // The substitution-factor radio, bucketed by alphabet (mirrors the Trees panel).  Any factor not
    // named in SUBST_FACTOR_SUBGROUPS lands in a trailing "Other" bucket; each bucket keeps the
    // descriptor priority order (substFactors is already priority-sorted).
    const buckets = SUBST_FACTOR_SUBGROUPS.map((sg) => ({
        title: sg.title,
        items: substFactors.filter((d) => sg.names.includes(d.name)),
    }));
    const listed = new Set(SUBST_FACTOR_SUBGROUPS.flatMap((sg) => sg.names));
    const other = substFactors.filter((d) => !listed.has(d.name));
    if (other.length) buckets.push({ title: 'Other', items: other });

    return (
        <Panel title="Substitution model">
            <div className="radio-group">
                <label className="radio" title="Empirical model (from -m)">
                    <input type="radio" name="subst-factor" checked={activeSubstFactor === ''} onChange={() => sel.clearGroup('substitution-factor')} />
                    <span>Empirical model (from -m)</span>
                </label>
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
