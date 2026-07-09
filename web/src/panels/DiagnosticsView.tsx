/**
 * DiagnosticsView — standard MCMC diagnostics over a finished run's FULL (unstrided) trace: a burn-in
 * control that discards a leading fraction of every series, then one {@link TracePlot} per sampled
 * scalar (trace + marginal density + 95% interval) annotated with its post-burn-in effective sample
 * size ({@link effectiveSampleSize}, the kernel's Geyer estimator — the same code the CLI reports).
 *
 * Reads the `TraceRecord[]` the sampler hook accumulates (logL, logPrior, and each auto-discovered
 * sampled param).  Pure presentation + a local burn-in slider; nothing here mutates the run.
 */
import { useMemo, useState } from 'react';
import { TracePlot } from './TracePlot';
import { effectiveSampleSize } from '../../../ts/diagnostics';
import type { TraceRecord } from '../sampler-protocol';

/** Pivot the trace records into per-series value arrays (logL, logPrior, then every param), in a
 *  stable series order (logL, logPrior first, then params in first-seen order). */
function pivot(records: TraceRecord[]): { name: string; values: number[] }[] {
    const order: string[] = ['logL', 'logPrior'];
    const seen = new Set(order);
    for (const r of records) for (const k of Object.keys(r.params)) if (!seen.has(k)) { seen.add(k); order.push(k); }
    return order.map((name) => ({
        name,
        values: records.map((r) => (name === 'logL' ? r.logL : name === 'logPrior' ? r.logPrior : r.params[name]))
            .filter((v) => typeof v === 'number' && !Number.isNaN(v)),
    })).filter((s) => s.values.length > 0);
}

export function DiagnosticsView({ trace, truncated }: { trace: TraceRecord[]; truncated?: boolean }) {
    const [burnPct, setBurnPct] = useState(10);
    const series = useMemo(() => pivot(trace), [trace]);
    const nTotal = trace.length;
    const drop = Math.floor((burnPct / 100) * nTotal);

    if (nTotal === 0) {
        return <p className="small muted">No numeric trace was collected for this run.</p>;
    }

    return (
        <div className="diagnostics-view">
            <div className="diag-controls small">
                <label>
                    Burn-in: <strong>{burnPct}%</strong>
                    <input
                        type="range" min={0} max={90} step={5} value={burnPct}
                        onChange={(e) => setBurnPct(Number(e.target.value))}
                        aria-label="burn-in fraction to discard"
                        style={{ verticalAlign: 'middle', marginLeft: '0.5rem', width: 180 }}
                    />
                </label>
                <span className="muted"> — discarding {drop.toLocaleString()} of {nTotal.toLocaleString()} records</span>
                {truncated && <div className="muted">Trace windowed to the most recent {nTotal.toLocaleString()} samples — ESS is over that window.</div>}
            </div>
            {series.map((s) => {
                const kept = s.values.slice(Math.min(drop, Math.max(0, s.values.length - 2)));
                return <TracePlot key={s.name} name={s.name} samples={kept} ess={effectiveSampleSize(kept)} />;
            })}
        </div>
    );
}
