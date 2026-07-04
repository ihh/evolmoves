/**
 * IndelPanel — the indel-FACTOR radio (TKF92 base, or an override like MixFrag).  A thin wrapper
 * around the shared single-select `RadioGroup`; the "none" option is base TKF92.
 */
import { Panel, RadioGroup, pluginSub } from './ui';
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
        </Panel>
    );
}
