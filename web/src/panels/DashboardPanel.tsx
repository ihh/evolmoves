/**
 * DashboardPanel — the live in-browser sampler view.  Top: a progress line + a SNAPSHOT row (the
 * current sampled tree glyph + the current alignment overview, both refreshed each `msa` message) +
 * a trace download.  Below: one TracePlot per discovered series (logL, logPrior, structural scalars,
 * sampled term params).  Driven entirely by the accumulated {@link SamplerState}; renders nothing
 * until a run starts.
 */
import { Panel } from './ui';
import { TracePlot } from './TracePlot';
import { MsaOverview } from './MsaOverview';
import { TreeGlyph } from './TreeGlyph';
import type { SamplerState } from '../useSampler';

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
            <div className="progress" aria-label="progress">
                <div style={{ width: `${pct}%` }} className="progress-fill" />
            </div>
            <div className="small muted">
                iter {s.progress.iter.toLocaleString()} / {s.progress.total.toLocaleString()}
                {s.status === 'done' ? ' — stopped' : s.status === 'running' ? ' — running…' : ''}
                {s.seedInfo ? ` · ${s.seedInfo}` : ''}
            </div>
            {s.summary && (
                <div className="small muted">
                    {s.summary.samples.toLocaleString()} samples · final logL {Number.isFinite(s.summary.finalLogL) ? s.summary.finalLogL.toFixed(2) : '—'}
                    {s.summary.stoppedReason ? ` · ${s.summary.stoppedReason}` : ''}
                </div>
            )}

            {/* Live snapshot: the current tree + alignment, above the traces. */}
            {(s.newick || s.msa) && (
                <div className="sampler-snapshot">
                    {s.newick && (
                        <div className="snap-item">
                            <div className="snap-label">tree</div>
                            <TreeGlyph newick={s.newick} />
                        </div>
                    )}
                    {s.msa && (
                        <div className="snap-item snap-msa">
                            <div className="snap-label">alignment <span className="small muted">· size ∝ recent change</span></div>
                            <MsaOverview
                                names={s.msa.names} symbols={s.msa.symbols} matrix={s.msa.matrix}
                                colActivity={s.colActivity ?? undefined} rowActivity={s.rowActivity ?? undefined}
                            />
                        </div>
                    )}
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
