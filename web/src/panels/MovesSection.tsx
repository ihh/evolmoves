/**
 * MovesSection — the MCMC "moves" list, rendered ENTIRELY from `moveRegistry` (one `MoveDescriptor` per
 * built-in state-space move) so a new kernel move surfaces in the UI with no hand-maintained list.  Each
 * move shows a label + enable toggle + (when on) a relative-weight input + a one-line summary; a move with
 * a WGSL kernel carries a small "GPU" affordance (from `descriptor.gpuKernel`), and a move that is illegal
 * in the current configuration (from `descriptor.compat`) is greyed out and its weight zeroed.
 *
 * BMTR (batched multiple-try reattachment) is surfaced like any other move — plus, when enabled, a small
 * set of its own controls (trial-set size N, external proposal, realign toggle).  Its Forward runs on the
 * GPU via the linear-space WGSL kernel when the GPU backend is selected, so its GPU badge goes "live".
 *
 * The controls write straight through the shared `sel.optValues` / `sel.setOpt` store (the SAME store the
 * MCMC / Parameters panels use), so a weight here flows into the manifest `options` exactly as the
 * corresponding `--weight-*` CLI flag would — no bespoke plumbing.
 */
import { useEffect, useMemo } from 'react';
import type { MoveCompatContext } from '../../../ts/moves/move-descriptor';
import { OptionField } from '../components/OptionField';
import type { ModelSelection } from '../useModelSelection';
import {
    SPEC_BY_KEY, groupedMoves, runnableMoves, deriveMoveCompatContext, moveCompatState, moveOnWeight,
    BMTR_SUBOPTION_KEYS, type RunnableMove,
    CLASS_EFFORT_STRIP, SAMPLER_PRESETS, applySamplerPreset, activeSamplerPresetName, classWeightValue,
    activeGlobalPolicies, type GlobalPolicy,
} from './model-helpers';

// Mover-PARAMETER tuning knobs that are NOT moves and NOT shared global policies — they parameterise HOW a
// specific mover behaves and have no `MoveDescriptor`.  (The shared global policies — band width, the
// regraft attachment rule + β — are rendered separately, derived from the active moves' `policyDeps`.)
const TUNING_FIELDS: { key: string; label: string }[] = [
    { key: 'slideReach', label: 'Local-slide reach' },
    { key: 'slideDecay', label: 'Local-slide distance decay' },
    { key: 'sliceWidth', label: 'Slice initial width' },
    { key: 'sliceSteps', label: 'Slice step-out cap' },
    { key: 'adaptObjective', label: 'Adaptation objective' },
];

/** Clean a descriptor's `summary` / compat `reason` for user-facing display: strip the internal spec
 *  provenance a kernel descriptor may carry (LaTeX `\secref{...}` / `\eqref{...}` / bare `\macro`) and
 *  rewrite the "Mode 1 / Mode 2" jargon into the plain-language parameterisation names the UI copy
 *  standard mandates.  The descriptors are read-only here, so this normalisation lives in the view. */
function sanitize(s: string): string {
    return s
        .replace(/\\[a-zA-Z]+\{[^}]*\}/g, '')       // \secref{...}, \eqref{...}
        .replace(/\\[a-zA-Z]+/g, '')                // bare \macro
        .replace(/Mode[- ]?1 \(([^)]+)\)/gi, '$1')
        .replace(/Mode[- ]?2 \(([^)]+)\)/gi, '$1')
        .replace(/Mode[- ]?1/gi, 'free branch lengths')
        .replace(/Mode[- ]?2/gi, 'dated time-tree')
        .replace(/\(\s*\)/g, '')                    // empty parens left by a stripped ref
        .replace(/\s+([.,;])/g, '$1')               // tidy space before punctuation
        .replace(/\s{2,}/g, ' ')
        .trim();
}

function gpuBadgeTitle(gpuActive: boolean, batchable: boolean): string {
    const base = gpuActive
        ? 'Runs on the GPU (WebGPU / WGSL) — you have the GPU backend selected.'
        : 'GPU-accelerated: this move has a WebGPU kernel. Select the GPU compute backend above to use it.';
    return batchable ? `${base} Its many candidate reattachments are scored in one batched GPU Forward.` : base;
}

/** BMTR's own controls, shown when the move is enabled: trial-set size N + external proposal (from their
 *  option specs) + a plain-language "realign each candidate" toggle (the inverse of `--bmtr-no-realign`). */
function BmtrOptions({ sel }: { sel: ModelSelection }) {
    const noRealign = sel.optValues['bmtrNoRealign'] === true;
    return (
        <div className="sub-options bmtr-options">
            {BMTR_SUBOPTION_KEYS.map((key) => {
                const spec = SPEC_BY_KEY.get(key);
                if (!spec) return null;
                const label = key === 'bmtrCandidates' ? 'Candidate reattachments (N)' : 'Candidate proposal';
                return <OptionField key={key} spec={spec} value={sel.optValues[key]} onChange={sel.setOpt} label={label} />;
            })}
            <label className="opt opt-bool" title="Resample the alignment for each candidate reattachment (the default, more accurate). Turn off to carry the current alignment through unchanged (faster, cruder).">
                <input type="checkbox" checked={!noRealign} onChange={(e) => sel.setOpt('bmtrNoRealign', e.target.checked ? undefined : true)} />
                <span className="opt-flag">Realign each candidate</span>
            </label>
            <label className="opt opt-bool" title="Score all candidates by their pendant-alignment marginal computed in ONE batched, GPU-accelerated Forward (sampling the pendant alignment only for the chosen candidate). Same proposal distribution, faster — and the path that exercises the batched GPU dispatch, so enable this to benchmark BMTR on the GPU backend.">
                <input type="checkbox" checked={sel.optValues['bmtrDeferPendant'] === true} onChange={(e) => sel.setOpt('bmtrDeferPendant', e.target.checked ? true : undefined)} />
                <span className="opt-flag">Defer pendant — batched GPU Forward</span>
            </label>
        </div>
    );
}

/** One move: an enable checkbox + label + GPU badge, a weight input (when on) and its one-line summary.
 *  Greyed + disabled (weight held at 0) when a `compat` illegal rule fires in the current configuration. */
function MoveRow({ m, sel, gpuActive, ctx }: { m: RunnableMove; sel: ModelSelection; gpuActive: boolean; ctx: MoveCompatContext }) {
    const { d, spec } = m;
    const compat = moveCompatState(d, ctx);
    const disabled = compat.disabled;
    const illegalReasons = compat.illegalReasons.map(sanitize);
    const enabled = !disabled && sel.isSampled(d.weightKey);
    const weightStr = (() => { const v = sel.optValues[d.weightKey]; return v === undefined || typeof v === 'boolean' ? '' : String(v); })();

    return (
        <div className={`move-row${disabled ? ' move-disabled' : ''}`}>
            <div className="move-head">
                <label className="move-toggle" title={disabled ? illegalReasons.join(' ') : spec.help}>
                    <input
                        type="checkbox" checked={enabled} disabled={disabled}
                        onChange={(e) => sel.setOpt(d.weightKey, e.target.checked ? moveOnWeight(d) : '0')}
                    />
                    <span className="move-name">{d.label}</span>
                </label>
                {d.gpuKernel && (
                    <span className={`gpu-badge${gpuActive ? ' gpu-live' : ''}`} title={gpuBadgeTitle(gpuActive, d.batchable)}>
                        GPU{d.batchable ? '⚡' : ''}
                    </span>
                )}
                {enabled && (
                    <input
                        className="move-weight" type="text" inputMode="decimal"
                        aria-label={`${d.label} relative weight`} title="Relative weight — how often this move is attempted (not a probability). Reweighting tunes mixing speed, not the posterior; but the checkbox turning it fully off can restrict which states the chain reaches."
                        placeholder={spec.default ?? '1'} value={weightStr}
                        onChange={(e) => sel.setOpt(d.weightKey, e.target.value === '' ? undefined : e.target.value)}
                    />
                )}
            </div>
            <p className="small muted move-summary">{sanitize(d.summary)}</p>
            {disabled && <p className="small move-illegal">Unavailable here: {illegalReasons.join(' ')}</p>}
            {enabled && d.name === 'batchReattach' && <BmtrOptions sel={sel} />}
        </div>
    );
}

/** The "Goals" tier (always visible): pick an intent PRESET, then optionally fine-tune the class-effort
 *  strip.  A preset resolves to concrete `C_class` levers in the manifest; "Balanced" clears them (the
 *  byte-identical default).  The strip steers how much effort each KIND of move gets — it tunes mixing
 *  speed, never the posterior. */
function ClassGoals({ sel }: { sel: ModelSelection }) {
    const active = activeSamplerPresetName(sel.optValues);
    return (
        <div className="sampler-goals">
            <div className="pg-name">Sampling goal</div>
            <p className="small muted">
                Pick what you're trying to do — it sets how effort is split across the kinds of moves.
                These tune how fast the chain mixes; they never change your posterior.
            </p>
            <div className="preset-chips">
                {SAMPLER_PRESETS.map((p) => (
                    <button
                        key={p.name} type="button"
                        className={`preset-chip${active === p.name ? ' preset-active' : ''}`}
                        title={p.description}
                        onClick={() => applySamplerPreset(p, sel.setOpt)}
                    >
                        {p.label}
                    </button>
                ))}
                {active === 'custom' && <span className="preset-chip preset-active" title="You have hand-tuned the effort levers below.">Custom</span>}
            </div>
            <details className="move-advanced" open={active === 'custom'}>
                <summary>Effort levers (advanced)</summary>
                <p className="small muted">
                    How much of the total effort each kind of move gets, relative to the others (1 = the
                    default). Adjusting one scales that kind's moves together; the mix within a kind, and the
                    other kinds' balance, are left alone.
                </p>
                <div className="class-effort-strip">
                    {CLASS_EFFORT_STRIP.map((lever) => (
                        <label className="class-effort-lever" key={lever.key} title={`Effort share for ${lever.label} moves (default 1).`}>
                            <span className="class-effort-label">{lever.label}</span>
                            <input
                                type="range" min={0} max={5} step={0.25}
                                value={classWeightValue(sel.optValues, lever.key)}
                                onChange={(e) => {
                                    const v = parseFloat(e.target.value);
                                    // 1 ⇒ clear the lever (absent ⇒ C_class = 1 ⇒ byte-identical); else set it.
                                    sel.setOpt(lever.key, v === 1 ? undefined : String(v));
                                }}
                            />
                            <span className="class-effort-value">{classWeightValue(sel.optValues, lever.key)}×</span>
                        </label>
                    ))}
                </div>
            </details>
        </div>
    );
}

/** The shared "Sampler tuning" area (§3): only those global policies some ACTIVE move depends on, derived
 *  from the moves' `policyDeps`.  The headline "Preserve alignments when DB-safe" is a `--no-…` negation
 *  boolean (checked = keep the default alignment-preserving behaviour); the rest bind their option field. */
function GlobalPolicies({ sel, activeMoveNames }: { sel: ModelSelection; activeMoveNames: Iterable<string> }) {
    const policies = activeGlobalPolicies(activeMoveNames, sel.optValues);
    if (policies.length === 0) return null;
    const headline = policies.filter((p) => p.headline);
    const knobs = policies.filter((p) => !p.headline);
    const renderPolicy = (p: GlobalPolicy) => {
        if (p.boolInvertsFlag) {
            // A `--no-…` negation boolean: CHECKED = keep the default (leave optValue unset), UNCHECKED =
            // pass the `--no-…` flag (optValue false).  Default (unset) reads as checked ⇒ byte-identical.
            const on = sel.optValues[p.optionKey] !== false;
            return (
                <label className="opt opt-bool" key={p.key} title={p.summary}>
                    <input type="checkbox" checked={on} onChange={(e) => sel.setOpt(p.optionKey, e.target.checked ? undefined : false)} />
                    <span className="opt-flag">{p.label}</span>
                </label>
            );
        }
        const spec = SPEC_BY_KEY.get(p.optionKey);
        return spec ? <OptionField key={p.key} spec={spec} value={sel.optValues[p.optionKey]} onChange={sel.setOpt} label={p.label} /> : null;
    };
    return (
        <div className="global-policies">
            <div className="pg-name">Sampler tuning (shared)</div>
            <p className="small muted">Shown because an enabled move uses them. They tune how the chain explores, not your posterior.</p>
            {headline.map(renderPolicy)}
            {knobs.length > 0 && <div className="opt-grid">{knobs.map(renderPolicy)}</div>}
        </div>
    );
}

export function MovesSection({ sel, gpuActive }: { sel: ModelSelection; gpuActive: boolean }) {
    // Best-effort compat context, recomputed when the selection or any option value changes.  Depending on
    // the two state refs (not the freshly-built `sel`) keeps it stable between unrelated re-renders.
    const ctx = useMemo(() => deriveMoveCompatContext(sel), [sel.selected, sel.optValues]);   // eslint-disable-line react-hooks/exhaustive-deps
    const groups = useMemo(() => groupedMoves(), []);

    // Safety: if a move became illegal in the current config but still carries a positive weight (the user
    // enabled it, then changed the model), zero it so the manifest can't request an illegal move.  The
    // '0'-write settles in one pass (the >0 test then fails), so this can't loop.
    useEffect(() => {
        for (const m of runnableMoves()) {
            if (!moveCompatState(m.d, ctx).disabled) continue;
            const v = sel.optValues[m.d.weightKey];
            if (v !== undefined && v !== '0' && parseFloat(String(v)) > 0) sel.setOpt(m.d.weightKey, '0');
        }
    }, [ctx]);   // eslint-disable-line react-hooks/exhaustive-deps

    return (
        <div className="moves-section">
            <h3 className="moves-heading">MCMC moves</h3>
            <ClassGoals sel={sel} />
            <GlobalPolicies sel={sel} activeMoveNames={ctx.activeMoves} />
            <details className="move-advanced" open={runnableMoves().some((m) => !m.d.defaultOn && sel.isSampled(m.d.weightKey))}>
                <summary>Individual moves &amp; weights (advanced)</summary>
                <p className="small muted">
                    How often each move is attempted (relative weights, not probabilities). Reweighting an
                    enabled move only tunes how fast the chain mixes — not your posterior. Turning a move
                    <em>off</em> (weight 0) is different: it can stop the chain reaching part of the space,
                    which restricts the posterior you sample (e.g. disabling every tree move holds the tree
                    fixed). <span className="gpu-badge">GPU</span> marks moves with a WebGPU kernel.
                </p>
                <div className="param-panel">
                    {groups.map((g) => (
                        <div className="param-group" key={g.title}>
                            <div className="pg-name">{g.title}</div>
                            <p className="small muted">{g.note}</p>
                            {g.primary.map((m) => <MoveRow key={m.d.name} m={m} sel={sel} gpuActive={gpuActive} ctx={ctx} />)}
                            {g.advanced.length > 0 && (
                                <details className="move-advanced-list" open={g.advanced.some((m) => sel.isSampled(m.d.weightKey))}>
                                    <summary>More movers ({g.advanced.length}) — specialised / experimental</summary>
                                    {g.advanced.map((m) => <MoveRow key={m.d.name} m={m} sel={sel} gpuActive={gpuActive} ctx={ctx} />)}
                                </details>
                            )}
                        </div>
                    ))}
                    <details className="move-advanced">
                        <summary>Tuning knobs (mover parameters)</summary>
                        <p className="small muted">Fine-tune how the movers above behave. Leave at defaults unless you know you need them.</p>
                        <div className="opt-grid">
                            {TUNING_FIELDS.map((f) => {
                                const spec = SPEC_BY_KEY.get(f.key);
                                return spec ? <OptionField key={f.key} spec={spec} value={sel.optValues[f.key]} onChange={sel.setOpt} label={f.label} /> : null;
                            })}
                        </div>
                    </details>
                </div>
            </details>
        </div>
    );
}
