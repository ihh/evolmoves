/**
 * output-renderers — the trace-averaged `OutputType` → renderer plumbing.
 *
 * Several shipped plugins COMPUTE a per-site / per-node / per-time report but historically only
 * wrote it from the FINAL state (or not at all).  This module turns a whole run's TRACE (the
 * post-burn-in thinned `{history, extra}` samples) into per-`OutputType` output files, averaged
 * over the trace.  It is the shared sink both the substitution stream (per-site ω / rate-shift /
 * branch-site posteriors) and the phylodynamics stream (I(t) / Ne(t) / R_e(t) trajectories) plug
 * into.
 *
 * DESIGN — registry-driven dispatch, NOT per-plugin special-casing:
 *   - A plugin contributes a {@link ReportSource}: it declares its `outputType` (a key into the
 *     CLOSED {@link OutputType} enum / `OUTPUT_TYPE_TABLE`), a filename `name`, a value `label`, and
 *     an `extract(sample)` that maps ONE `{history, extra}` sample to the datum shape its OutputType
 *     needs.  The plugin owns the science (what quantity); it does NOT format files or pick widgets.
 *   - A {@link Renderer} owns the SHAPE + FILE FORMAT for one OutputType: it accumulates the
 *     per-sample extracts (trace-averaging) and emits a TSV.  One renderer serves every plugin that
 *     declares that OutputType, so a new plugin's output renders for free.
 *   - {@link OUTPUT_RENDERERS} is the `Map<OutputType, Renderer>` dispatch table; {@link renderReport}
 *     is the driver the CLI calls per active ReportSource.
 *
 * This module is PURE + browser-safe: no fs, no node builtins.  The plugin-specific ReportSource
 * builders (which import the heavy plugin closures) live in `ts/plugin-reports.ts`; the CLI wires
 * the two together after a run.
 */

import type { History } from './history';
import type { StateSlot } from './priors';
import type { OutputType } from './plugin-registry';
import { parseBranch, BranchKey } from './tree';

/** One recorded trace sample: a history + its sampled `ChainState.extra` slots. */
export interface TraceSample { history: History; extra: Map<string, StateSlot>; }

/** `site-quantity` / `site-label` per-sample datum: column-key → value. */
export type SiteQuantityExtract = Map<string, number>;
/** `node-label` / `node-quantity` per-sample datum: `BranchKey` → value (probability / count). */
export type NodeLabelExtract = Map<number, number>;
/** One point of a `trajectory` series. */
export interface TrajectoryPoint { time: number; value: number; }
/** `trajectory` per-sample datum: a (time, value) series in the plugin's own time axis. */
export type TrajectoryExtract = TrajectoryPoint[];

/** Anything a {@link ReportSource.extract} may return, discriminated by the source's `outputType`. */
export type Extract = SiteQuantityExtract | NodeLabelExtract | TrajectoryExtract;

/**
 * A plugin-contributed report: declares WHICH OutputType it renders + HOW to extract the per-sample
 * datum, but NOT how to format the file (the {@link Renderer} owns that).
 */
export interface ReportSource {
    /** The closed OutputType this report renders through (its renderer is looked up in the table). */
    outputType: OutputType;
    /** Filename infix: the CLI writes `<output>.<name>.<ext>`. */
    name: string;
    /** The value-column header label (e.g. `nu_mean`, `p_positive`, `I`, `Ne`). */
    label: string;
    /** For `trajectory`: the time-axis header (default `time`); e.g. `age`, `t_forward`. */
    timeLabel?: string;
    /** Map ONE recorded sample to this OutputType's datum shape. */
    extract(sample: TraceSample): Extract;
}

/** A renderer for one {@link OutputType}: trace-averages the per-sample extracts into a TSV. */
export interface Renderer {
    /** The file extension the emitted content uses (without a dot). */
    ext: string;
    /** Trace-average `extracts` (one per sample) into a file body. */
    render(extracts: Extract[], source: ReportSource, samples: TraceSample[]): string;
}

const GRID_POINTS = 100;   // trajectory common-grid resolution

/** Sorted-array quantile (linear, clamped) — small helper so the trajectory renderer needs no deps. */
function quantile(sortedAsc: number[], q: number): number {
    if (sortedAsc.length === 0) return NaN;
    if (sortedAsc.length === 1) return sortedAsc[0];
    const pos = q * (sortedAsc.length - 1);
    const lo = Math.floor(pos), hi = Math.ceil(pos);
    if (lo === hi) return sortedAsc[lo];
    return sortedAsc[lo] * (hi - pos) + sortedAsc[hi] * (pos - lo);
}

/** Linear interpolation of a (time,value) series (ascending time) at `t`; NaN outside its range. */
function interpSeries(series: TrajectoryPoint[], t: number): number {
    const n = series.length;
    if (n === 0) return NaN;
    if (t < series[0].time || t > series[n - 1].time) return NaN;
    // binary search for the bracketing interval
    let lo = 0, hi = n - 1;
    while (hi - lo > 1) {
        const mid = (lo + hi) >> 1;
        if (series[mid].time <= t) lo = mid; else hi = mid;
    }
    const a = series[lo], b = series[hi];
    if (b.time === a.time) return a.value;
    const frac = (t - a.time) / (b.time - a.time);
    return a.value * (1 - frac) + b.value * frac;
}

/**
 * `site-quantity` (and `site-label`): trace-average a per-column value.  Rows are the union of the
 * column keys seen (first-seen order ⇒ a stable per-site index for a fixed-alignment plugin), each
 * a posterior mean over the samples in which the key appears.  Format: `site<TAB><label>`.
 */
export const siteQuantityRenderer: Renderer = {
    ext: 'tsv',
    render(extracts: Extract[], source: ReportSource): string {
        const sum = new Map<string, number>();
        const count = new Map<string, number>();
        const order: string[] = [];
        for (const e of extracts as SiteQuantityExtract[]) {
            for (const [key, v] of e) {
                if (!sum.has(key)) { sum.set(key, 0); count.set(key, 0); order.push(key); }
                sum.set(key, sum.get(key)! + v);
                count.set(key, count.get(key)! + 1);
            }
        }
        const lines = [`site\t${source.label}`];
        order.forEach((key, i) => {
            const mean = sum.get(key)! / count.get(key)!;
            lines.push(`${i}\t${mean.toFixed(6)}`);
        });
        return lines.join('\n') + '\n';
    },
};

/**
 * `node-label` (and `node-quantity`): trace-average a per-branch value (e.g. RASER's shift-branch
 * probability).  Each branch key is decoded to its `[parent, child]` node pair (names when the
 * history carries a `nodeName`, else the integer ids).  Format: `parent<TAB>child<TAB><label>`,
 * rows sorted by (parent, child).
 */
export const nodeLabelRenderer: Renderer = {
    ext: 'tsv',
    render(extracts: Extract[], source: ReportSource, samples: TraceSample[]): string {
        const sum = new Map<number, number>();
        const count = new Map<number, number>();
        for (const e of extracts as NodeLabelExtract[]) {
            for (const [bk, v] of e) {
                sum.set(bk, (sum.get(bk) ?? 0) + v);
                count.set(bk, (count.get(bk) ?? 0) + 1);
            }
        }
        const names = samples.length > 0 ? samples[samples.length - 1].history.nodeName : undefined;
        const nameOf = (n: number): string => names?.nodeToName.get(n) ?? String(n);
        const rows = [...sum.keys()].map((bk) => {
            const [lo, hi] = parseBranch(bk as BranchKey);
            return { lo, hi, mean: sum.get(bk)! / count.get(bk)! };
        });
        rows.sort((a, b) => (a.lo - b.lo) || (a.hi - b.hi));
        const lines = [`parent\tchild\t${source.label}`];
        for (const r of rows) lines.push(`${nameOf(r.lo)}\t${nameOf(r.hi)}\t${r.mean.toFixed(6)}`);
        return lines.join('\n') + '\n';
    },
};

/**
 * `trajectory`: trace-average a per-time series.  Each sample supplies a (time, value) series on
 * the plugin's own axis (age back from present, or forward time); samples may have DIFFERENT time
 * ranges (the origin / tree height varies).  We resample every series onto a shared grid over
 * `[0, maxTime]` by linear interpolation (skipping grid points outside a sample's own range) and
 * report, per grid point, the posterior MEAN + a 95% band (2.5% / 97.5% quantiles).  Format:
 * `<timeLabel><TAB><label>_mean<TAB><label>_lo<TAB><label>_hi`.
 */
export const trajectoryRenderer: Renderer = {
    ext: 'tsv',
    render(extracts: Extract[], source: ReportSource): string {
        const seriesList = (extracts as TrajectoryExtract[])
            .map((s) => [...s].sort((a, b) => a.time - b.time))
            .filter((s) => s.length > 0);
        const timeLabel = source.timeLabel ?? 'time';
        const header = `${timeLabel}\t${source.label}_mean\t${source.label}_lo\t${source.label}_hi`;
        if (seriesList.length === 0) return header + '\n';
        let maxTime = 0;
        for (const s of seriesList) maxTime = Math.max(maxTime, s[s.length - 1].time);
        if (!(maxTime > 0)) maxTime = 1;
        const lines = [header];
        for (let g = 0; g < GRID_POINTS; g++) {
            const t = (maxTime * g) / (GRID_POINTS - 1);
            const vals: number[] = [];
            for (const s of seriesList) {
                const v = interpSeries(s, t);
                if (Number.isFinite(v)) vals.push(v);
            }
            if (vals.length === 0) continue;
            vals.sort((a, b) => a - b);
            const mean = vals.reduce((acc, x) => acc + x, 0) / vals.length;
            const lo = quantile(vals, 0.025), hi = quantile(vals, 0.975);
            lines.push(`${t.toFixed(6)}\t${mean.toFixed(6)}\t${lo.toFixed(6)}\t${hi.toFixed(6)}`);
        }
        return lines.join('\n') + '\n';
    },
};

/**
 * The dispatch table: {@link OutputType} → the renderer that trace-averages + formats it.  A plugin
 * declaring one of these outputs renders for free.  OutputTypes NOT present here (`timed-tree` /
 * `alignment` — already emitted by the core as Stockholm / Newick; `site-label` shares the
 * site-quantity renderer via the {site,node}×{label,quantity} grid collapse below; `coupling-matrix`
 * / `scalar-posterior` — deferred, no trace-averaged plugin needs them yet) fall through.
 */
export const OUTPUT_RENDERERS: Map<OutputType, Renderer> = new Map([
    ['site-quantity', siteQuantityRenderer],
    ['site-label', siteQuantityRenderer],
    ['node-label', nodeLabelRenderer],
    ['node-quantity', nodeLabelRenderer],
    ['trajectory', trajectoryRenderer],
]);

export interface RenderedReport { source: ReportSource; ext: string; content: string; }

/**
 * The driver: extract each sample's datum via `source.extract`, then hand the list to the renderer
 * registered for `source.outputType`.  Returns `null` when the OutputType has no renderer (e.g.
 * `scalar-posterior`) so the caller can skip it.
 */
export function renderReport(source: ReportSource, samples: TraceSample[]): RenderedReport | null {
    const renderer = OUTPUT_RENDERERS.get(source.outputType);
    if (!renderer) return null;
    const extracts = samples.map((s) => source.extract(s));
    return { source, ext: renderer.ext, content: renderer.render(extracts, source, samples) };
}
