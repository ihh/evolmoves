/**
 * TracePlot — a lean, dependency-free MCMC diagnostic for one sampled scalar: the trace (value vs.
 * recorded sample) beside its marginal histogram (rotated, sharing the value axis), with mean + 95%
 * interval.  Pure SVG, no deps — the `scalar-posterior` OutputType renderer.  Takes just the array of
 * recorded values, so it's independent of how the samples arrive (live Worker stream or a finished run).
 */
const PLOT_W = 300;
const PLOT_H = 96;
const HIST_W = 66;
const PAD = 6;

/** 2.5th / 97.5th percentiles (a simple 95% credible interval) of a copy-sorted sample. */
function ci95(samples: number[]): [number, number] {
    const s = [...samples].sort((a, b) => a - b);
    const at = (q: number) => s[Math.min(s.length - 1, Math.max(0, Math.floor(q * (s.length - 1))))];
    return [at(0.025), at(0.975)];
}

export function TracePlot({ name, samples, ess }: { name: string; samples: number[];
    /** Optional effective sample size, shown in the header (the Results-view diagnostics pass it;
     *  the live dashboard omits it — back-compatible). */
    ess?: number }) {
    const n = samples.length;
    if (n === 0) return null;

    let min = Infinity, max = -Infinity, sum = 0;
    for (const v of samples) { if (v < min) min = v; if (v > max) max = v; sum += v; }
    const mean = sum / n;
    const [lo, hi] = ci95(samples);
    const range = max - min || 1;

    const traceW = PLOT_W - HIST_W - PAD * 3;
    const y = (v: number) => PAD + (1 - (v - min) / range) * (PLOT_H - 2 * PAD);
    const x = (i: number) => PAD + (i / (n - 1 || 1)) * traceW;
    const tracePts = samples.map((v, i) => `${x(i).toFixed(1)},${y(v).toFixed(1)}`).join(' ');

    // Marginal histogram (horizontal bars, value on the shared y axis).
    const NBINS = 28;
    const bins = new Array(NBINS).fill(0);
    for (const v of samples) bins[Math.min(NBINS - 1, Math.floor(((v - min) / range) * NBINS))]++;
    const maxBin = Math.max(1, ...bins);
    const histX0 = PLOT_W - HIST_W - PAD;
    const binH = (PLOT_H - 2 * PAD) / NBINS;

    return (
        <div style={{ marginBottom: '0.5rem' }}>
            <div className="small" style={{ display: 'flex', justifyContent: 'space-between', gap: '0.5rem', fontVariantNumeric: 'tabular-nums' }}>
                <strong>{name}</strong>
                <span className="muted">{mean.toPrecision(4)} <span style={{ opacity: 0.7 }}>[{lo.toPrecision(3)}, {hi.toPrecision(3)}]</span> · n={n}
                    {ess !== undefined && <> · ESS {ess < 100 ? <span style={{ color: 'var(--danger, #c0392b)' }}>{Math.round(ess)}</span> : Math.round(ess)}</>}</span>
            </div>
            <svg width="100%" viewBox={`0 0 ${PLOT_W} ${PLOT_H}`} role="img" aria-label={`trace of ${name}`}
                style={{ display: 'block', background: '#fff', border: '1px solid var(--border)', borderRadius: 6 }}>
                {/* mean line */}
                <line x1={PAD} x2={PAD + traceW} y1={y(mean)} y2={y(mean)} stroke="var(--border-strong)" strokeDasharray="2 2" strokeWidth="1" />
                <polyline points={tracePts} fill="none" stroke="var(--accent)" strokeWidth="1" strokeLinejoin="round" opacity="0.85" />
                {/* marginal histogram */}
                {bins.map((c, b) => (
                    <rect key={b} x={histX0} y={PAD + (NBINS - 1 - b) * binH + 0.5}
                        width={(c / maxBin) * HIST_W} height={Math.max(0, binH - 1)} fill="var(--accent)" opacity="0.55" />
                ))}
            </svg>
        </div>
    );
}
