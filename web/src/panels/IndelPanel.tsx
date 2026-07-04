/**
 * IndelPanel — the indel-FACTOR radio (TKF92 base, or an override like MixFrag).  A thin wrapper
 * around the shared single-select `RadioGroup`; the "none" option is base TKF92.  It lists the
 * indel-factor owners (MixFrag, and the summed-out-MSA scheme).  (M3) `GroupNotes` surfaces the
 * indel-group wayfinding note for models that own the indel factor from ANOTHER panel (MixDom lives
 * under Substitution) — so selecting one shows a note here instead of the old silent-delete-on-TKF92 trap.
 */
import { Panel, RadioGroup, GroupNotes, pluginSub } from './ui';
import type { PluginDescriptor } from '../registry';
import type { ModelSelection } from '../useModelSelection';

export function IndelPanel({ indelFactors, sel }: { indelFactors: PluginDescriptor[]; sel: ModelSelection }) {
    return (
        <Panel title="Indel model">
            <RadioGroup
                name="indel-factor"
                options={indelFactors}
                value={sel.selectedInGroup('indel-factor')}
                noneLabel="TKF92"
                onChange={(n) => n ? sel.selectPlugin(n, true) : sel.clearGroup('indel-factor')}
                renderSub={(d) => pluginSub(d, sel.optValues, sel.setOpt)}
            />
            <GroupNotes group="indel" sel={sel} />
        </Panel>
    );
}
