/**
 * SamplerPanel ("Sampler — proposals") — the proposal-side controls that tune HOW the chain explores
 * (Metropolis-Hastings is invariant to them, so they do NOT change the posterior): the fixed built-in
 * substitution proposal model (when an explicit alphabet is set), a note on whether the indel proposal
 * coincides with or diverges from the target, the built-in MCMC move-weight mix (alignment vs tree
 * moves, plus an advanced group of specialised movers + tuning knobs), and each active plugin's
 * mixing-move toggles.
 */
import type { ProposalReadyModel } from '../../../ts/proposal-models';
import { Collapse } from '../components/Collapse';
import { OptionField } from '../components/OptionField';
import { Panel } from './ui';
import { proposalControls, SPEC_BY_KEY } from './model-helpers';
import type { PluginDescriptor } from '../registry';
import type { ModelSelection } from '../useModelSelection';

/** A short, user-facing label for a built-in move-weight option.  The option's own `help` string is the
 *  hover tooltip (via `OptionField`'s `title`), so these stay concise; the numeric default + placeholder
 *  come from the spec, never hardcoded here. */
interface MoveField { key: string; label: string; }

// Alignment-changing moves (SPRA + NNIA also rearrange the tree locally — noted once below so they are
// not double-listed under Tree moves).
const ALIGN_MOVE_FIELDS: MoveField[] = [
    { key: 'weightAlign', label: 'Subtree realignment' },
    { key: 'weightBranch', label: 'Single-branch (Holmes-Bruno)' },
    { key: 'weightNode', label: 'Node-centred (Redelings-Suchard)' },
    { key: 'weightSpra', label: 'Prune-regraft + realign (SPRA)' },
    { key: 'weightNnia', label: 'NNI + realign (NNIA)' },
];

// Tree-only moves (topology, overall scale, single-branch lengths).
const TREE_MOVE_FIELDS: MoveField[] = [
    { key: 'weightNni', label: 'NNI (topology)' },
    { key: 'weightScale', label: 'Tree scaling' },
    { key: 'weightSlide', label: 'Branch sliding' },
];

// Specialised / experimental movers + their tuning knobs — all default 0 (off) or benign constants.
const ADVANCED_MOVE_FIELDS: MoveField[] = [
    { key: 'weightSliceBranch', label: 'Slice-sample branch length' },
    { key: 'weightSlideNode', label: 'Local prune-graft (fixed alignment)' },
    { key: 'weightSlideNodeAlign', label: 'Local prune-graft + realign' },
    { key: 'weightTimevalidSlide', label: 'Time-valid subtree slide' },
    { key: 'weightTimevalidSlideMtm', label: 'Time-valid subtree slide (MTM)' },
    { key: 'slideReach', label: 'Local-slide reach' },
    { key: 'slideDecay', label: 'Local-slide distance decay' },
    { key: 'sliceWidth', label: 'Slice initial width' },
    { key: 'sliceSteps', label: 'Slice step-out cap' },
    { key: 'reattachAttach', label: 'Regraft attachment rule' },
    { key: 'adaptObjective', label: 'Adaptation objective' },
];

/** A labelled grid of move-weight number/enum inputs, each bound straight to the shared option store
 *  (`sel.optValues` / `sel.setOpt`) — the same store the MCMC panel writes through, so a change here
 *  flows into the manifest `options` exactly as the CLI flag would. */
function MoveFields({ fields, sel }: { fields: MoveField[]; sel: ModelSelection }) {
    return (
        <div className="opt-grid">
            {fields.map((f) => {
                const spec = SPEC_BY_KEY.get(f.key);
                return spec ? (
                    <OptionField key={f.key} spec={spec} value={sel.optValues[f.key]} onChange={sel.setOpt} label={f.label} />
                ) : null;
            })}
        </div>
    );
}

export function SamplerPanel({
    autoDetect, showProposalModel, substModel, setSubstModel, substModelOptions,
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

            {/* --- Built-in MCMC move mix (alignment vs tree). Weights are RELATIVE frequencies of each
                 move; Metropolis-Hastings keeps every choice unbiased, so they tune speed, not results. --- */}
            <div className="moves-section">
                <h3 className="moves-heading">MCMC moves</h3>
                <p className="small muted">
                    How often each move is attempted (relative weights, not probabilities). These tune
                    how fast the chain mixes — they do not change your posterior. Hover a field for details.
                </p>
                <div className="param-panel">
                    <div className="param-group">
                        <div className="pg-name">Alignment moves</div>
                        <p className="small muted">
                            Propose new alignments. SPRA and NNIA <em>also</em> rearrange the tree while realigning.
                        </p>
                        <MoveFields fields={ALIGN_MOVE_FIELDS} sel={sel} />
                    </div>
                    <div className="param-group">
                        <div className="pg-name">Tree moves</div>
                        <p className="small muted">Change topology, overall scale, and single branch lengths (alignment held fixed).</p>
                        <MoveFields fields={TREE_MOVE_FIELDS} sel={sel} />
                    </div>
                    <details className="radio-advanced move-advanced">
                        <summary>Advanced movers &amp; tuning (off by default)</summary>
                        <p className="small muted">
                            Specialised / experimental movers and their tuning knobs — most default to 0 (off).
                            Some need a dated time-tree chain (see each field's tooltip). Leave at defaults unless you know you need them.
                        </p>
                        <MoveFields fields={ADVANCED_MOVE_FIELDS} sel={sel} />
                    </details>
                </div>
            </div>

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
                Mixing moves explore the chain without changing the posterior.
            </p>
        </Panel>
    );
}
