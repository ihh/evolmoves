/**
 * SamplerPanel ("Sampler — proposals") — the proposal-side controls that tune HOW the chain explores
 * (Metropolis-Hastings is invariant to them, so they do NOT change the posterior): the fixed built-in
 * substitution proposal model (when an explicit alphabet is set), a note on whether the indel proposal
 * coincides with or diverges from the target, and each active plugin's mixing-move toggles.
 */
import type { ProposalReadyModel } from '../../../ts/proposal-models';
import { Collapse } from '../components/Collapse';
import { Panel } from './ui';
import { proposalControls } from './model-helpers';
import type { PluginDescriptor } from '../registry';
import type { ModelSelection } from '../useModelSelection';

export function SamplerPanel({
    autoDetect, showProposalModel, substModel, setSubstModel, substModelOptions, alphabetSpec,
    indelClaimed, indelOverrideName, activeDescriptors, sel,
}: {
    autoDetect: boolean;
    showProposalModel: boolean;
    substModel: string;
    setSubstModel: (v: string) => void;
    substModelOptions: ProposalReadyModel[];
    alphabetSpec: string;
    indelClaimed: boolean;
    indelOverrideName: string | undefined;
    activeDescriptors: PluginDescriptor[];
    sel: ModelSelection;
}) {
    return (
        <Panel title="Sampler — proposals">
            <Collapse open={autoDetect}>
                <p className="small muted">
                    The substitution proposal model is chosen automatically for the detected alphabet.
                    To pick it yourself, set an explicit alphabet under Files.
                </p>
            </Collapse>
            <Collapse open={showProposalModel}>
                <label className="ap-field" style={{ marginBottom: '0.6rem' }}>
                    <span className="ap-label">Substitution model (proposal)</span>
                    <select value={substModel} onChange={(e) => setSubstModel(e.target.value)}>
                        {substModelOptions.map((m) => <option key={m.name} value={m.name}>{m.displayName}</option>)}
                    </select>
                    <span className="small muted">Your substitution target can't serve as its own fixed proposal, so the alignment moves propose from this fixed built-in model over your <strong>{alphabetSpec}</strong> alphabet (Metropolis–Hastings is invariant to it — it doesn't change the posterior). It's the same “Point substitution model” you can also set under Substitution.</span>
                </label>
            </Collapse>
            <p className="small">
                Alignment moves propose from the <strong>base TKF92</strong> pair-HMM
                (λ, μ, r from your <code>-m</code> model). This tunes <em>how the chain explores</em>,
                not the posterior — Metropolis–Hastings is invariant to it.
            </p>
            {indelClaimed ? (
                <p className="small muted">
                    Your indel target is <strong>{indelOverrideName}</strong>, so the proposal <strong>diverges</strong> from
                    the target: proposals stay TKF92 and MH corrects acceptance to the true target.
                </p>
            ) : (
                <p className="small muted">
                    Your indel target is also TKF92, so the proposal <strong>coincides with the target</strong> — one model in both roles.
                </p>
            )}
            <Collapse open={activeDescriptors.some((d) => proposalControls(d).length > 0)}>
                <div className="param-panel" style={{ marginTop: '0.6rem' }}>
                    {activeDescriptors.map((d) => {
                        const ctrls = proposalControls(d);
                        if (ctrls.length === 0) return null;
                        return (
                            <div className="param-group" key={d.name}>
                                <div className="pg-name">{d.displayName} — mixing moves</div>
                                {ctrls.map((c) => (
                                    <label className="param-toggle" key={c.key} title={c.title}>
                                        <input type="checkbox" checked={sel.isSampled(c.key)} onChange={(e) => sel.setOpt(c.key, e.target.checked ? c.on : c.off)} />
                                        <span>{c.label}</span>
                                    </label>
                                ))}
                            </div>
                        );
                    })}
                </div>
            </Collapse>
            <p className="small muted">
                Mixing moves explore the chain without changing the posterior; learned proposal guidance is coming.
            </p>
        </Panel>
    );
}
