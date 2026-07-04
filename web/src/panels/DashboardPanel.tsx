/**
 * DashboardPanel — the live in-browser sampler view: a progress bar, one TracePlot per discovered
 * series (logL, logPrior, structural scalars, and any sampled term parameters), and a live
 * bird's-eye MsaOverview of the most recent sampled alignment.  Driven entirely by the accumulated
 * {@link SamplerState} from `useSampler`; renders nothing until a run starts.
 */
import { Panel } from './ui';
import { TracePlot } from './TracePlot';
import { MsaOverview } from './MsaOverview';
import type { SamplerState } from '../useSampler';

export function DashboardPanel({ s }: { s: SamplerState }) {
    if (s.status === 'idle') return null;
    const pct = s.progress.total ? Math.min(100, (s.progress.iter / s.progress.total) * 100) : 0;
    const names = Object.keys(s.series);
    return (
        <Panel title="Live sampler">
            {s.status === 'error' && <div className="error-page small">⚠ {s.error}</div>}
            <div className="progress" aria-label="progress">
                <div style={{ width: `${pct}%` }} className="progress-fill" />
            </div>
            <div className="small muted">
                iter {s.progress.iter.toLocaleString()} / {s.progress.total.toLocaleString()}
                {s.status === 'done' ? ' — done' : s.status === 'running' ? ' — running…' : ''}
                {s.seedInfo ? ` · ${s.seedInfo}` : ''}
            </div>
            {s.summary && (
                <div className="small muted">
                    {s.summary.samples.toLocaleString()} samples · final logL {Number.isFinite(s.summary.finalLogL) ? s.summary.finalLogL.toFixed(2) : '—'}
                    {s.summary.stoppedReason ? ` · stopped: ${s.summary.stoppedReason}` : ''}
                </div>
            )}
            {names.map((n) => <TracePlot key={n} name={n} samples={s.series[n]} />)}
            {s.msa && <MsaOverview names={s.msa.names} symbols={s.msa.symbols} matrix={s.msa.matrix} />}
        </Panel>
    );
}
