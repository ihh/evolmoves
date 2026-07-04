/**
 * CompositionalPanels — one checkbox panel per compositional category (site-rate variation,
 * phylogeography, constraints & calibrations).  Each lists its category's plugins as checkboxes and
 * notes any plugin selected as a radio elsewhere that already covers this panel's exclusive group
 * (e.g. MASCO — a tree prior — fills the phylogeography slot).
 */
import { exclusiveGroupsOf } from '../../../ts/plugin-registry';
import { Panel, CheckboxPlugin } from './ui';
import { COMPOSITIONAL_ORDER, RADIO_PANEL_LABEL } from './model-helpers';
import type { PluginDescriptor } from '../registry';
import type { ModelSelection } from '../useModelSelection';

export function CompositionalPanels({ compositional, sel }: { compositional: PluginDescriptor[]; sel: ModelSelection }) {
    return (
        <>
            {COMPOSITIONAL_ORDER.map(({ category, title }) => {
                const items = compositional.filter((x) => x.category === category);
                if (items.length === 0) return null;
                // A plugin selected as a radio elsewhere that occupies one of this panel's exclusive
                // groups (e.g. MASCO — a tree prior — fills the phylogeography slot). Shown read-only.
                const panelGroups = new Set(items.flatMap((it) => exclusiveGroupsOf(it)));
                const elsewhere = sel.activePlugins
                    .filter((n) => !items.some((it) => it.name === n) && sel.groupsOfName(n).some((g) => panelGroups.has(g)))
                    .map((n) => sel.descByName.get(n))
                    .filter((d): d is PluginDescriptor => !!d);
                return (
                    <Panel title={title} key={category}>
                        {items.map((d) => (
                            <CheckboxPlugin
                                key={d.name}
                                descriptor={d}
                                checked={sel.selected.has(d.name)}
                                onToggle={(on) => sel.selectPlugin(d.name, on)}
                                optValues={sel.optValues}
                                setOpt={sel.setOpt}
                            />
                        ))}
                        {elsewhere.map((d) => {
                            const where = sel.groupsOfName(d.name).map((g) => RADIO_PANEL_LABEL[g]).find(Boolean) ?? 'another panel';
                            return <p className="muted small" key={d.name}><strong>{d.displayName}</strong> is selected under {where} — it already covers this.</p>;
                        })}
                    </Panel>
                );
            })}
        </>
    );
}
