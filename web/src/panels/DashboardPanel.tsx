/**
 * DashboardPanel — the live in-browser sampler view.  Top: a progress line + a SNAPSHOT row (the
 * current sampled tree glyph + the current alignment overview, both refreshed each `msa` message) +
 * a trace download.  Below: one TracePlot per discovered series (logL, logPrior, structural scalars,
 * sampled term params).  Driven entirely by the accumulated {@link SamplerState}; renders nothing
 * until a run starts.
 */
import { Panel } from './ui';
import { TracePlot } from './TracePlot';
import { LiveHistoryView } from './LiveHistoryView';
import { DiagnosticsBox } from './DiagnosticsBox';
import type { SamplerState } from '../useSampler';
import { moveRegistry } from '../../../ts/moves/move-registry';
import { buildClassEssRates, deriveEssGuidance } from './ess-guidance';
import type { RunSummary } from '../sampler-protocol';

// Friendly display name per acceptance-key (the runner keys by move-type name, e.g. `batchReattach`).
// Sourced from the SAME move descriptors the Moves panel renders, so labels never drift; keys with no
// descriptor (e.g. the lumped `termOperator`) fall back to a readable form.
const MOVE_LABEL: Record<string, string> = Object.fromEntries(
    Object.values(moveRegistry).map((d) => [d.name, d.label]),
);
function moveLabel(key: string): string {
    return MOVE_LABEL[key] ?? (key === 'termOperator' ? 'Parameter / term operators' : key);
}

/** Per-move acceptance breakdown from the run summary — the ONLY place the user can SEE that a move
 *  (notably BMTR) is actually firing and being accepted.  Shows every move that was proposed at least
 *  once, accepted/proposed with a percentage; moves with zero proposals are hidden (never selected). */
function AcceptanceTable({ acceptance }: { acceptance: Record<string, { accepted: number; proposed: number }> }) {
    const rows = Object.entries(acceptance)
        .filter(([, v]) => v.proposed > 0)
        .sort((a, b) => b[1].proposed - a[1].proposed);
    if (rows.length === 0) return null;
    return (
        <details className="move-acceptance" open>
            <summary className="small">Move acceptance <span className="muted">(accepted / proposed this run)</span></summary>
            <table className="accept-table">
                <tbody>
                    {rows.map(([key, v]) => {
                        const pct = v.proposed ? (100 * v.accepted / v.proposed) : 0;
                        return (
                            <tr key={key}>
                                <td className="accept-name">{moveLabel(key)}</td>
                                <td className="accept-count">{v.accepted.toLocaleString()} / {v.proposed.toLocaleString()}</td>
                                <td className="accept-pct muted">{pct.toFixed(1)}%</td>
                            </tr>
                        );
                    })}
                </tbody>
            </table>
        </details>
    );
}

/** Per-move-class mixing efficiency (sampler-intent-redesign inc-4): a small strip of ESS-per-second per
 *  move class + a plain-language "a class is starving → raise its effort lever" line when one class is
 *  materially behind.  The knowledge lives in the tool's observation, not the user's foresight — the user
 *  ran a preset, we watch mixing and point at the concrete Goals lever to nudge.  Diagnostic-only. */
function ClassEssPanel({ classEss }: { classEss: NonNullable<RunSummary['classEss']> }) {
    const rates = buildClassEssRates(classEss.ess, classEss.wallSeconds);
    if (rates.length === 0) return null;
    const guidance = deriveEssGuidance(rates);
    const fmt = (x: number) => (x >= 100 ? x.toFixed(0) : x >= 10 ? x.toFixed(1) : x.toPrecision(2));
    // Best measurable ESS/s → the bar-scale reference (a class at the top mixes fastest).
    const best = Math.max(...rates.map((r) => r.essPerSec), 0);
    return (
        <details className="class-ess" open>
            <summary className="small">Mixing efficiency <span className="muted">(effective samples / second, per move kind)</span></summary>
            <table className="accept-table">
                <tbody>
                    {rates.map((r) => {
                        const lagging = guidance.lagging?.cls === r.cls;
                        const frac = best > 0 && r.essPerSec > 0 ? Math.max(0.04, r.essPerSec / best) : 0;
                        return (
                            <tr key={r.cls} className={lagging ? 'class-ess-lagging' : undefined}>
                                <td className="accept-name">{r.label}{lagging ? ' ⚠' : ''}</td>
                                <td className="accept-count">
                                    <span
                                        className="class-ess-bar"
                                        style={{ display: 'inline-block', height: '.6em', width: `${(frac * 100).toFixed(0)}%`, minWidth: frac > 0 ? 2 : 0, background: lagging ? 'var(--warn, #c0700a)' : 'var(--accent, #4a7)', borderRadius: 2, verticalAlign: 'middle' }}
                                        aria-hidden
                                    />{' '}
                                    {r.essPerSec > 0 ? `${fmt(r.essPerSec)}/s` : '—'}
                                </td>
                                <td className="accept-pct muted">{fmt(r.ess)} ESS · {r.wallSeconds.toFixed(1)}s</td>
                            </tr>
                        );
                    })}
                </tbody>
            </table>
            {guidance.message && (
                <div className="small class-ess-guidance" style={{ marginTop: '.4rem', color: 'var(--warn, #c0700a)' }}>
                    ⚠ {guidance.message}
                </div>
            )}
        </details>
    );
}

/** Download the collected trace as a TSV (one column per series, one row per sample).  For long runs
 *  the plotted series are strided-downsampled, so this is the plotted/thinned trace, not every draw. */
function downloadTrace(series: Record<string, number[]>): void {
    const names = Object.keys(series);
    const maxLen = names.reduce((m, n) => Math.max(m, series[n].length), 0);
    const lines = [['sample', ...names].join('\t')];
    for (let i = 0; i < maxLen; i++) {
        lines.push([String(i), ...names.map((n) => (i < series[n].length ? String(series[n][i]) : ''))].join('\t'));
    }
    const url = URL.createObjectURL(new Blob([lines.join('\n') + '\n'], { type: 'text/tab-separated-values' }));
    const a = document.createElement('a');
    a.href = url; a.download = 'evolbrew-trace.tsv';
    a.click();
    URL.revokeObjectURL(url);
}

export function DashboardPanel({ s }: { s: SamplerState }) {
    if (s.status === 'idle') return null;
    const pct = s.progress.total ? Math.min(100, (s.progress.iter / s.progress.total) * 100) : 0;
    const names = Object.keys(s.series);
    const hasTrace = names.some((n) => s.series[n].length > 0);
    return (
        <Panel title="Live sampler">
            {s.status === 'error' && <div className="error-page small">⚠ {s.error}</div>}
            <DiagnosticsBox s={s} />
            <div className="progress" aria-label="progress">
                <div style={{ width: `${pct}%` }} className="progress-fill" />
            </div>
            <div className="small muted">
                iter {s.progress.iter.toLocaleString()} / {s.progress.total.toLocaleString()}
                {s.status === 'done' ? (s.summary && (!s.summary.stoppedReason || s.summary.stoppedReason === 'iterations') && !s.hardStopped ? ' — completed' : ' — stopped') : s.status === 'running' ? ' — running…' : ''}
                {s.seedInfo ? ` · ${s.seedInfo}` : ''}
            </div>
            {s.summary && (
                <div className="small muted">
                    {s.summary.samples.toLocaleString()} samples · final logL {Number.isFinite(s.summary.finalLogL) ? s.summary.finalLogL.toFixed(2) : '—'}
                    {s.summary.stoppedReason ? ` · ${s.summary.stoppedReason}` : ''}
                </div>
            )}
            {s.summary?.acceptance && <AcceptanceTable acceptance={s.summary.acceptance} />}
            {s.summary?.classEss && <ClassEssPanel classEss={s.summary.classEss} />}

            {/* Live snapshot: the current tree + alignment row-aligned in one view, above the traces. */}
            {s.snapshot && (
                <div className="sampler-snapshot">
                    <div className="snap-item snap-history">
                        <div className="snap-label">tree + alignment <span className="small muted">· ancestral rows · size ∝ recent change · pulse ∝ column entropy</span></div>
                        <LiveHistoryView snapshot={s.snapshot} running={s.status === 'running'} />
                    </div>
                </div>
            )}

            {hasTrace && (
                <div className="dash-actions">
                    <button
                        className="secondary"
                        onClick={() => downloadTrace(s.series)}
                        title="Download the collected trace as TSV (thinned; strided-downsampled beyond ~1500 points)"
                    >
                        ↓ Download trace (TSV)
                    </button>
                </div>
            )}

            {names.map((n) => <TracePlot key={n} name={n} samples={s.series[n]} />)}
        </Panel>
    );
}
