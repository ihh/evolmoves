/**
 * SamplerPanel ("Sampler — proposals") — the proposal-side controls that tune HOW the chain explores.
 * Reweighting the enabled moves (and the proposal model) is Metropolis-Hastings-invariant, so it changes
 * only mixing speed, not the posterior; but DISABLING a move can restrict the support the chain reaches
 * (e.g. holding the tree or the alignment fixed conditions the posterior).  The controls: the fixed built-in
 * substitution proposal model (when an explicit alphabet is set), a note on whether the indel proposal
 * coincides with or diverges from the target, the built-in MCMC move-weight mix (alignment vs tree
 * moves, plus an advanced group of specialised movers + tuning knobs), and each active plugin's
 * mixing-move toggles.
 */
import type { ProposalReadyModel } from '../../../ts/proposal-models';
import { Collapse } from '../components/Collapse';
import { Panel } from './ui';
import { MovesSection } from './MovesSection';
import { proposalControls } from './model-helpers';
import type { PluginDescriptor } from '../registry';
import type { ModelSelection } from '../useModelSelection';

export function SamplerPanel({
    autoDetect, showProposalModel, substModel, setSubstModel, substModelOptions,
    indelClaimed, indelOverrideName, activeDescriptors, sel, gpuActive,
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
    /** Whether the GPU compute backend is selected — drives the "GPU" move badges' live/available state. */
    gpuActive: boolean;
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
                    <span className="ap-label">Alignment-proposal model (doesn't affect results)</span>
                    <select value={substModel} onChange={(e) => setSubstModel(e.target.value)}>
                        {substModelOptions.map((m) => <option key={m.name} value={m.name}>{m.displayName}</option>)}
                    </select>
                    <span className="small muted">CAT/RASER and similar models can't quickly suggest alignments, so the alignment sampler borrows this simple fixed model. It only speeds up mixing and does not change your posterior.</span>
                </label>
            </Collapse>
            <p className="small">
                Alignments are proposed from a built-in <strong>TKF92</strong> indel model
                (its insertion, deletion, and fragment-length parameters). This only tunes
                how the chain explores and does not change your results.
            </p>
            {indelClaimed ? (
                <p className="small muted">
                    Your indel model is <strong>{indelOverrideName}</strong>. Alignments are still
                    suggested with the built-in TKF92 model above and then corrected, so your
                    results follow the {indelOverrideName} model you chose.
                </p>
            ) : (
                <p className="small muted">
                    Your indel model is also TKF92, so the same model both suggests alignments and defines your results.
                </p>
            )}

            {/* --- Built-in MCMC move mix, rendered from `moveRegistry` (one descriptor per move) so new
                 kernel moves surface here automatically. Weights are RELATIVE frequencies of each move;
                 Metropolis-Hastings keeps every choice unbiased, so they tune speed, not results. --- */}
            <MovesSection sel={sel} gpuActive={gpuActive} />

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
                Reweighting the enabled moves — or changing the proposal model above — only affects how
                fast the chain mixes, not the posterior it targets. But turning a move <em>off</em> can
                restrict which states the chain can reach: e.g. disabling every tree move holds the tree
                fixed, so you then sample the posterior <em>conditioned</em> on that topology rather than
                the full posterior.
            </p>
        </Panel>
    );
}
