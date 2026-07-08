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
} from './model-helpers';

// Tuning knobs that are NOT moves (they parameterise HOW the movers behave) — kept as an explicit small
// list because they have no `MoveDescriptor`.  Rendered under a collapsed "Tuning knobs" disclosure.
const TUNING_FIELDS: { key: string; label: string }[] = [
    { key: 'slideReach', label: 'Local-slide reach' },
    { key: 'slideDecay', label: 'Local-slide distance decay' },
    { key: 'sliceWidth', label: 'Slice initial width' },
    { key: 'sliceSteps', label: 'Slice step-out cap' },
    { key: 'reattachAttach', label: 'Regraft attachment rule' },
    { key: 'reattachAttachBeta', label: 'Attachment selection sharpness (β)' },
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
                        aria-label={`${d.label} relative weight`} title="Relative weight — how often this move is attempted (not a probability). Tunes mixing speed, not the posterior."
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
            <p className="small muted">
                How often each move is attempted (relative weights, not probabilities). These tune how fast
                the chain mixes — they do not change your posterior. <span className="gpu-badge">GPU</span> marks
                moves with a WebGPU kernel.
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
        </div>
    );
}
