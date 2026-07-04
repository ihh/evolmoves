/**
 * ParametersPanel ("Parameters — what to sample") — the per-model checkboxes that turn each
 * sampleable coordinate on/off (a move weight > 0).  Three sources feed it:
 *   - the substitution "(base)" PROMOTE control (proposal → parametric target: GTR / Goldman-Yang),
 *   - the base TKF92 indel "(base)" group (shown only when no indel-factor plugin owns the indel),
 *   - one group per active plugin that owns sampleable quantities.
 */
import { proposalModelByName } from '../../../ts/proposal-models';
import { Collapse } from '../components/Collapse';
import { Panel } from './ui';
import {
    PROMOTE_TARGETS, INDEL_BASE_TOGGLES, SPEC_BY_KEY, sampleControls,
    applySampleControlToggle, isControlChecked, type SampleControl,
} from './model-helpers';
import type { PluginDescriptor } from '../registry';
import type { ModelSelection } from '../useModelSelection';

export function ParametersPanel({
    activeDescriptors, sel, usingModelFile, autoDetect, substModel,
}: {
    activeDescriptors: PluginDescriptor[];
    sel: ModelSelection;
    usingModelFile: boolean;
    autoDetect: boolean;
    substModel: string;
}) {
    const { descByName, isSampled, setOpt, selectPlugin } = sel;
    // Exclude plugins that already have a DEDICATED group below: the promote targets (rendered by the
    // substitution "(base)" promote group) and `indel-rates` (rendered by the "TKF92 (base indel)" group).
    // Without this, selecting them would ALSO list their toggles as a generic group — the duplicate list.
    const descriptorsWithControls = activeDescriptors.filter(
        (d) => sampleControls(d).length > 0 && !PROMOTE_TARGETS.includes(d.name) && d.name !== 'indel-rates',
    );

    // The base substitution model's PROMOTE control (proposal→parametric target). Shown when the
    // substitution factor is the base (none) or already a promote target. Under an explicit alphabet it
    // uses the chosen model's promote metadata; under Auto-detect (dna/rna/protein ⇒ all promote to GTR)
    // a generic GTR promote; under a -m model file a generic GTR promote; a non-promotable base warns.
    const activeSubstFactor = sel.selectedInGroup('substitution-factor');
    // The base TKF92 indel "(base)" group in Parameters — shown only when no indel-factor plugin
    // (MixFrag) owns the indel likelihood (mirrors the substitution "(base)" promote group).
    const indelBaseShown = sel.selectedInGroup('indel-factor') === '';

    const substPromote: { target: string; label: string } | 'none' | null = (() => {
        if (activeSubstFactor !== '' && !PROMOTE_TARGETS.includes(activeSubstFactor)) return null;  // a distinct target is chosen
        if (usingModelFile) return { target: 'gtr', label: "Sample the substitution model's parameters (promote to GTR)" };
        if (autoDetect) return { target: 'gtr', label: 'Sample the substitution model assigned by alphabet auto-detection' };
        const pm = proposalModelByName(substModel)?.promote;
        return pm ? { target: pm.targetPlugin, label: pm.label } : 'none';
    })();
    // For a non-promotable base model whose fixedness is INTRINSIC (JC69 — no free parameters at all),
    // prefer its specific note over the generic "no sampling moves implemented" warning.
    const substNoParamsNote = substPromote === 'none' ? proposalModelByName(substModel)?.noParamsNote : undefined;
    // Distinguish "no built-in model covers this alphabet" (a custom/'other' alphabet — substModel snapped
    // to '') from an unpromotable-but-chosen model: the former is a dead-end unless a model file is given.
    const noModelForAlphabet = substModel === '' && !usingModelFile && !autoDetect;
    const substPromoteActive = substPromote !== null && substPromote !== 'none' && activeSubstFactor === substPromote.target;
    // The promote target's per-parameter toggles + the "nothing checked" warning (round-2: GTR's
    // π + exchangeabilities can both be off).  Shared "all weight toggles off" test with the groups below.
    // Computed whenever a promote target EXISTS (not only when active) so the `Collapse`-wrapped
    // sub-toggles stay MOUNTED through the contract animation when the master toggle is switched off.
    const promoteTarget = substPromote !== null && substPromote !== 'none' ? substPromote.target : null;
    const promoteControls = promoteTarget ? sampleControls(descByName.get(promoteTarget)!) : [];
    const allWeightsOff = (controls: SampleControl[]) => {
        const weightCtrls = controls.filter((c) => c.off === '0');
        return weightCtrls.length > 0 && !weightCtrls.some((c) => isControlChecked(c, isSampled));
    };
    const promoteWarning = allWeightsOff(promoteControls);

    // The sampleable-parameter groups: one per active plugin. Each group warns if the user has
    // activated it but unchecked ALL its per-parameter move toggles (nothing would be sampled) —
    // suppressed (M7) for a plugin that always samples intrinsically (dynfield/tkfdp DP Gibbs).
    const paramGroups: { name: string; displayName: string; controls: SampleControl[]; warning?: string }[] =
        descriptorsWithControls.map((d) => {
            const controls = sampleControls(d);
            const warning = !d.intrinsicSampling && allWeightsOff(controls)
                ? 'No parameters checked — nothing will be sampled (the model stays fixed). Check at least one.'
                : undefined;
            return { name: d.name, displayName: d.displayName, controls, warning };
        });

    return (
        <Panel title="Parameters — what to sample">
            {(paramGroups.length === 0 && !substPromote && !indelBaseShown) ? (
                <p className="muted">No model parameters to sample — the chain infers the tree + alignment only.</p>
            ) : (
                <div className="param-panel">
                    {substPromote && (
                        <div className="param-group">
                            <div className="pg-name">Substitution model (base)</div>
                            {substPromote === 'none' ? (
                                noModelForAlphabet
                                    ? <p className="small muted">No built-in substitution model covers this alphabet — provide a model file under Files to define one.</p>
                                    : substNoParamsNote
                                        ? <p className="small muted">{substNoParamsNote}</p>
                                        : <p className="param-warning">⚠ No MCMC sampling moves are currently implemented for this model.</p>
                            ) : (
                                <>
                                    <label className="param-toggle" title="Promote the fixed proposal model to a sampleable parametric target — the proposal stays fixed, the target is sampled, and Metropolis–Hastings corrects for the difference.">
                                        <input type="checkbox" checked={substPromoteActive} onChange={(e) => selectPlugin(substPromote.target, e.target.checked)} />
                                        <span>{substPromote.label}</span>
                                    </label>
                                    <Collapse open={substPromoteActive}>
                                        {promoteControls.map((c) => (
                                            <label className="param-toggle promote-sub" key={c.key} title={c.title}>
                                                <input type="checkbox" checked={isControlChecked(c, isSampled)} onChange={(e) => applySampleControlToggle(c, e.target.checked, setOpt)} />
                                                <span>{c.label}</span>
                                            </label>
                                        ))}
                                        <Collapse open={promoteWarning}>
                                            <p className="param-warning">⚠ No parameters checked — nothing will be sampled (the model stays fixed). Check at least one.</p>
                                        </Collapse>
                                    </Collapse>
                                </>
                            )}
                        </div>
                    )}
                    <Collapse open={indelBaseShown}>
                        <div className="param-group">
                            <div className="pg-name">TKF92 (base indel)</div>
                            <label className="param-toggle" title="Co-sample the base TKF92 insertion/deletion parameters (otherwise held fixed).">
                                <input
                                    type="checkbox"
                                    checked={sel.selected.has('indel-rates')}
                                    onChange={(e) => selectPlugin('indel-rates', e.target.checked)}
                                />
                                <span>Sample the indel parameters</span>
                            </label>
                            <Collapse open={sel.selected.has('indel-rates')}>
                                {INDEL_BASE_TOGGLES.map((t) => (
                                    <label className="param-toggle promote-sub" key={t.key} title={SPEC_BY_KEY.get(t.key)?.help}>
                                        <input
                                            type="checkbox"
                                            checked={isSampled(t.key)}
                                            onChange={(e) => setOpt(t.key, e.target.checked ? '1' : '0')}
                                        />
                                        <span>{t.label}</span>
                                    </label>
                                ))}
                                <Collapse open={INDEL_BASE_TOGGLES.every((t) => !isSampled(t.key))}>
                                    <p className="param-warning">⚠ No parameters checked — nothing will be sampled (the indel model stays fixed). Check at least one.</p>
                                </Collapse>
                            </Collapse>
                        </div>
                    </Collapse>
                    {paramGroups.map((g) => (
                        <div className="param-group" key={g.name}>
                            <div className="pg-name">{g.displayName}</div>
                            {g.controls.map((c) => (
                                <label className="param-toggle" key={c.key} title={c.title}>
                                    <input
                                        type="checkbox"
                                        checked={isControlChecked(c, isSampled)}
                                        onChange={(e) => applySampleControlToggle(c, e.target.checked, setOpt)}
                                    />
                                    <span>{c.label}</span>
                                </label>
                            ))}
                            {g.warning && <p className="param-warning">⚠ {g.warning}</p>}
                        </div>
                    ))}
                </div>
            )}
        </Panel>
    );
}
