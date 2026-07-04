/**
 * CompositionalPanels — one checkbox panel per compositional category (site-rate variation,
 * phylogeography, constraints & calibrations).  Each lists its category's plugins as checkboxes and
 * (M3) renders the shared `GroupNotes` for its category — the data-driven cross-group note that
 * surfaces a plugin living elsewhere (e.g. MASCO — a tree prior — under Trees fills the phylogeography
 * slot; the note shows even when MASCO is inactive, as a wayfinding hint).
 */
import { Panel, CheckboxPlugin, GroupNotes } from './ui';
import { COMPOSITIONAL_ORDER } from './model-helpers';
import type { PluginDescriptor } from '../registry';
import type { ModelSelection } from '../useModelSelection';

export function CompositionalPanels({ compositional, sel }: { compositional: PluginDescriptor[]; sel: ModelSelection }) {
    return (
        <>
            {COMPOSITIONAL_ORDER.map(({ category, title }) => {
                const items = compositional.filter((x) => x.category === category);
                if (items.length === 0) return null;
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
                        <GroupNotes group={category} sel={sel} />
                    </Panel>
                );
            })}
        </>
    );
}
