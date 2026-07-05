/**
 * The bespoke Trees panel (does NOT reuse the shared `RadioGroup` — its structure is one-of-a-kind):
 *   - a top-level tree-prior radio ("Free branch lengths" + the dated priors, sub-grouped);
 *   - under "Free branch lengths", a nested uniform | exponential branch-length sub-radio;
 *   - a molecular-clock radio (UCLN | Strict) shown ONLY when a dated prior is selected.
 * All state flows through the same generic `selectPlugin`/`clearGroup`/`setOpt` helpers (via the
 * shared `ModelSelection`) as every other panel — the panel just wires the tree-specific transitions.
 *
 * The three radio sub-option blocks (dated-prior params, UCLN clock params, exponential-BL rate) are
 * wrapped in `Collapse` so selecting a sibling contracts the old sub-params smoothly (Task B).
 */
import { OptionField } from '../components/OptionField';
import { Collapse } from '../components/Collapse';
import { Panel, pluginSub } from './ui';
import { SPEC_BY_KEY, TREE_PRIOR_SUBGROUPS } from './model-helpers';
import type { PluginDescriptor } from '../registry';
import type { ModelSelection } from '../useModelSelection';

export function TreesPanel({ treePriors, sel }: { treePriors: PluginDescriptor[]; sel: ModelSelection }) {
    const selectedTreePrior = sel.selectedInGroup('tree-prior');
    const selectedClock = sel.selectedInGroup('clock');
    const expBLActive = sel.selected.has('exponential-branch-length');
    const blPriorRate = sel.optValues.blPriorRate;
    const { selectPlugin, clearGroup, setOpt, descByName } = sel;
    const renderSub = (d: PluginDescriptor) => pluginSub(d, sel.optValues, sel.setOpt);

    // Bucket the dated tree priors by the hardcoded UI grouping, preserving each descriptor's
    // priority order (treePriors is already priority-sorted). Any tree prior not listed falls into a
    // trailing "Other" bucket — future-proofing against a newly-registered prior.
    const buckets = TREE_PRIOR_SUBGROUPS.map((sg) => ({
        title: sg.title,
        items: treePriors.filter((d) => sg.names.includes(d.name)),
    }));
    const listed = new Set(TREE_PRIOR_SUBGROUPS.flatMap((sg) => sg.names));
    const other = treePriors.filter((d) => !listed.has(d.name));
    if (other.length) buckets.push({ title: 'Other', items: other });

    const onFree = selectedTreePrior === '';
    // Effective-UCLN: UCLN is the default clock, so it is selected whenever no clock (or ucln-clock) is
    // chosen; Strict is the explicit `--strict-clock` alternative (wired + DB-validated).
    const uclnEffective = selectedClock === '' || selectedClock === 'ucln-clock';
    const uclnDescriptor = descByName.get('ucln-clock');
    const blPriorSpec = SPEC_BY_KEY.get('blPriorRate');

    // Selecting a dated tree prior: drop the exponential branch-length regulariser — meaningless with a
    // dated tree (exponential-branch-length has NO exclusiveGroup, so selectPlugin's group-clear does
    // not remove it — deselect it explicitly).  Its stale blPriorRate value is dropped by the builder's
    // (M1) option-ownership emission (the plugin is no longer active), so no hand-clear is needed here.
    const selectDated = (name: string) => {
        selectPlugin(name, true);
        selectPlugin('exponential-branch-length', false);
    };
    // Selecting "Free branch lengths": clear any molecular-clock choice — the clock applies to a dated
    // tree only, so it must not survive a return to free branch lengths.  (M5 also enforces this
    // invariant, but clearing the tree-prior group here keeps the transition explicit.)
    const selectFree = () => {
        clearGroup('tree-prior');
        clearGroup('clock');
    };
    // Free-branch sub-radio. uniform ⇔ no exp-bl plugin; exponential ⇔ the plugin active with its
    // rate SEEDED in the UI. blPriorRate is the plugin's flagKey, so a default in options-spec would
    // auto-activate the exponential prior on EVERY run — seed it here (optValues) only.  Deselecting
    // exponential-branch-length drops its stale blPriorRate via (M1) ownership emission (no hand-clear).
    const selectUniformBL = () => {
        selectPlugin('exponential-branch-length', false);
    };
    const selectExponentialBL = () => {
        selectPlugin('exponential-branch-length', true);
        if (blPriorRate === undefined || blPriorRate === '') setOpt('blPriorRate', '10');
    };

    return (
        <Panel title="Trees">
            <div className="radio-group">
                <div className="radio-item">
                    <label className="radio" title="No dated tree: branch lengths are free parameters.">
                        <input type="radio" name="tree-prior" checked={onFree} onChange={selectFree} />
                        <span>Free branch lengths (no dated tree)</span>
                    </label>
                    <Collapse open={onFree}>
                        <div className="sub-options">
                            <div className="radio-subheader">Branch-length prior</div>
                            <label className="radio" title="No branch-length prior (flat).">
                                <input type="radio" name="bl-prior" checked={!expBLActive} onChange={selectUniformBL} />
                                <span>Uniform</span>
                            </label>
                            <label className="radio" title="An i.i.d. Exp(rate) prior on each branch length (a weak regulariser).">
                                <input type="radio" name="bl-prior" checked={expBLActive} onChange={selectExponentialBL} />
                                <span>Exponential</span>
                            </label>
                            {blPriorSpec && (
                                <Collapse open={expBLActive}>
                                    <OptionField spec={blPriorSpec} value={blPriorRate} onChange={setOpt} />
                                </Collapse>
                            )}
                        </div>
                    </Collapse>
                </div>

                {buckets.map((b) => b.items.length > 0 && (
                    <div className="radio-bucket" key={b.title}>
                        <div className="radio-subheader">{b.title}</div>
                        {b.items.map((d) => (
                            <div className="radio-item" key={d.name}>
                                <label className="radio" title={d.description}>
                                    <input type="radio" name="tree-prior" checked={selectedTreePrior === d.name} onChange={() => selectDated(d.name)} />
                                    <span>{d.displayName}</span>
                                </label>
                                <Collapse open={selectedTreePrior === d.name}>{renderSub(d)}</Collapse>
                            </div>
                        ))}
                    </div>
                ))}
            </div>

            <Collapse open={!onFree}>
                <div className="tree-clock">
                    <div className="radio-subheader">Molecular clock</div>
                    <div className="radio-group">
                        <div className="radio-item">
                            <label className="radio" title="Uncorrelated-lognormal relaxed clock: per-branch rates i.i.d. lognormal.">
                                <input type="radio" name="clock" checked={uclnEffective} onChange={() => selectPlugin('ucln-clock', true)} />
                                <span>UCLN relaxed clock</span>
                            </label>
                            {uclnDescriptor && <Collapse open={!onFree && uclnEffective}>{renderSub(uclnDescriptor)}</Collapse>}
                        </div>
                        <div className="radio-item">
                            <label className="radio" title="A single substitution rate shared across all branches (strict molecular clock). The absolute rate is identified only via the tree/clock priors or tip dates — not from sequence data alone. Fixed topology in this mode.">
                                <input type="radio" name="clock" checked={selectedClock === 'strict-clock'} onChange={() => selectPlugin('strict-clock', true)} />
                                <span>Strict clock</span>
                            </label>
                        </div>
                    </div>
                </div>
            </Collapse>
        </Panel>
    );
}
