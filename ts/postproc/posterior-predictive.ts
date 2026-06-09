/**
 * F4.3 — Posterior-predictive checks.
 *
 * Draws K samples from the posterior trace (typically the full trace
 * or a thinned subset), simulates a new dataset from each via
 * `SimulateHistory`, computes a battery of summary statistics on both
 * the observed and simulated data, and reports two-sided Bayesian
 * p-values per statistic.  See `experimental-plan.md` §3.3 and
 * `competitive-platform-roadmap.md` F4.3.
 *
 * Statistics computed by default (all are scalar per-history):
 *
 *   - alignmentLength       — total number of MSA columns
 *   - totalTreeLength       — sum of branch lengths
 *   - treeHeight            — max root-to-tip distance
 *   - meanLeafLength        — mean of leaf sequence lengths
 *   - gapColumnFraction     — fraction of MSA columns containing ≥1 gap
 *   - meanPairwiseIdentity  — average match-fraction across all leaf pairs
 *   - indelLengthMean       — mean indel block length (insertions + deletions)
 *
 * Bayesian p-value (two-sided): given observed statistic T_obs and
 * simulated values T_1, …, T_K under the posterior predictive,
 *   p = 2 · min( #{T_k ≤ T_obs}/K, #{T_k ≥ T_obs}/K )
 * Values near 0 or 1 (often called "extreme p-values") indicate
 * model mis-specification on that summary statistic.
 *
 * The simulator takes parameter values per draw; for histories sampled
 * jointly with TKF92 params, those go into `paramsPerSample`.  For
 * fixed-parameter chains pass the same `TKF92Params` reference for
 * every sample.
 */

import { Real, RandomNumberGenerator } from '../mathutil';
import { History, BuildMSA } from '../history';
import { TKF92Params } from '../tkf';
import { SimulateHistory } from '../simulator';
import { parseBranch } from '../tree';
import {
    treeHeight, totalTreeLength, totalAlignmentLength,
} from '../diagnostics';

export type SummaryFn = (h: History) => number;

export interface PosteriorPredictiveSummary {
    /** Per-statistic Bayesian (two-sided) p-value in [0, 1]. */
    pValues: Record<string, number>;
    /** Observed statistic value. */
    observed: Record<string, number>;
    /** Posterior-predictive median + 95% credible interval. */
    posteriorMedian: Record<string, number>;
    posteriorCI95: Record<string, [number, number]>;
    /** Raw simulated values per statistic (length K). */
    simulated: Record<string, number[]>;
}

export const DEFAULT_SUMMARIES: Record<string, SummaryFn> = {
    alignmentLength: h => totalAlignmentLength(h),
    totalTreeLength: h => totalTreeLength(h),
    treeHeight: h => treeHeight(h),
    meanLeafLength: h => {
        const ls: number[] = [];
        for (const [n, s] of h.seqs) ls.push(s.length);
        if (ls.length === 0) return 0;
        return ls.reduce((a, b) => a + b, 0) / ls.length;
    },
    gapColumnFraction: h => {
        const msa = BuildMSA(h);
        if (msa.length === 0) return 0;
        const totalLeaves = h.seqs.size;
        let nGappy = 0;
        for (const col of msa) {
            // A column is "gappy" if any leaf is absent from it.
            let nLeaves = 0;
            for (const nodeId of col.keys()) if (h.seqs.has(nodeId)) nLeaves++;
            if (nLeaves < totalLeaves) nGappy++;
        }
        return nGappy / msa.length;
    },
    meanPairwiseIdentity: h => {
        // Per-pair match fraction: aligned residue positions where the
        // two residues are equal / aligned positions in either sequence.
        const msa = BuildMSA(h);
        const leaves = Array.from(h.seqs.keys()).sort((a, b) => a - b);
        if (leaves.length < 2) return 0;
        let totSum = 0, totPairs = 0;
        for (let i = 0; i < leaves.length; i++) {
            for (let j = i + 1; j < leaves.length; j++) {
                const a = leaves[i], b = leaves[j];
                const sa = h.seqs.get(a)!, sb = h.seqs.get(b)!;
                let aligned = 0, matches = 0;
                for (const col of msa) {
                    if (!col.has(a) || !col.has(b)) continue;
                    aligned++;
                    if (sa[col.get(a)!] === sb[col.get(b)!]) matches++;
                }
                if (aligned > 0) {
                    totSum += matches / aligned;
                    totPairs++;
                }
            }
        }
        return totPairs === 0 ? 0 : totSum / totPairs;
    },
    indelLengthMean: h => {
        // Indel block: maximal run of MSA columns where one node has
        // residues and another has gaps.  We compute the mean length of
        // all such blocks across pairs.
        const msa = BuildMSA(h);
        const leaves = Array.from(h.seqs.keys()).sort((a, b) => a - b);
        if (leaves.length < 2 || msa.length === 0) return 0;
        const blocks: number[] = [];
        for (let i = 0; i < leaves.length; i++) {
            for (let j = i + 1; j < leaves.length; j++) {
                const a = leaves[i], b = leaves[j];
                let runLen = 0;
                for (const col of msa) {
                    const hasA = col.has(a);
                    const hasB = col.has(b);
                    const gap = hasA !== hasB;
                    if (gap) {
                        runLen++;
                    } else if (runLen > 0) {
                        blocks.push(runLen);
                        runLen = 0;
                    }
                }
                if (runLen > 0) blocks.push(runLen);
            }
        }
        if (blocks.length === 0) return 0;
        return blocks.reduce((a, b) => a + b, 0) / blocks.length;
    },
};

function quantile(sorted: number[], q: number): number {
    if (sorted.length === 0) return NaN;
    if (sorted.length === 1) return sorted[0];
    const pos = (sorted.length - 1) * q;
    const lo = Math.floor(pos), hi = Math.ceil(pos);
    if (lo === hi) return sorted[lo];
    return sorted[lo] + (pos - lo) * (sorted[hi] - sorted[lo]);
}

/**
 * Run a posterior-predictive check.
 *
 * For each posterior-sampled history in `posteriorHistories`, simulate
 * a fresh history forward under TKF92 (reusing the same tree topology
 * + branch lengths + params as that sample), compute the configured
 * summary statistics on the simulated history, and compare against the
 * observed value computed on `observed`.
 *
 * `paramsPerSample` may be either a single `TKF92Params` shared by all
 * samples or a list of length `posteriorHistories.length`.
 */
export function posteriorPredictiveCheck(args: {
    observed: History;
    posteriorHistories: History[];
    paramsPerSample: TKF92Params | TKF92Params[];
    rng: RandomNumberGenerator;
    summaries?: Record<string, SummaryFn>;
    /** Hard cap on simulated leaf length (rejection-resample). */
    maxSeqLength?: number;
}): PosteriorPredictiveSummary {
    const K = args.posteriorHistories.length;
    if (K === 0) throw new Error('posteriorPredictiveCheck: empty posterior');
    const summaries = args.summaries ?? DEFAULT_SUMMARIES;
    const observed: Record<string, number> = {};
    for (const [k, fn] of Object.entries(summaries)) observed[k] = fn(args.observed);
    const simulated: Record<string, number[]> = {};
    for (const k of Object.keys(summaries)) simulated[k] = [];

    for (let i = 0; i < K; i++) {
        const sample = args.posteriorHistories[i];
        const params = Array.isArray(args.paramsPerSample)
            ? args.paramsPerSample[i] : args.paramsPerSample;
        // Find root by max id (project convention).
        let root = -1;
        for (const b of sample.tree) {
            const [lo, hi] = parseBranch(b);
            if (lo > root) root = lo;
            if (hi > root) root = hi;
        }
        const sim = SimulateHistory(
            args.rng, sample.tree, sample.branchLength, root as any,
            sample.nodeName, params, args.maxSeqLength,
        );
        for (const [name, fn] of Object.entries(summaries)) {
            simulated[name].push(fn(sim));
        }
    }

    const pValues: Record<string, number> = {};
    const posteriorMedian: Record<string, number> = {};
    const posteriorCI95: Record<string, [number, number]> = {};
    for (const name of Object.keys(summaries)) {
        const sims = [...simulated[name]].sort((a, b) => a - b);
        const obs = observed[name];
        const leq = simulated[name].filter(v => v <= obs).length;
        const geq = simulated[name].filter(v => v >= obs).length;
        // Ties at T_obs are counted in both leq and geq; the naive 2·min
        // can exceed 1 when both tails are saturated with ties.  Clip
        // to [0, 1] — semantically this is the "no evidence of an
        // extreme tail" case where the model fits well.
        pValues[name] = Math.min(1, 2 * Math.min(leq / K, geq / K));
        posteriorMedian[name] = quantile(sims, 0.5);
        posteriorCI95[name] = [quantile(sims, 0.025), quantile(sims, 0.975)];
    }
    return { pValues, observed, posteriorMedian, posteriorCI95, simulated };
}

/** Render a posterior-predictive summary as a TSV report. */
export function renderPosteriorPredictiveTSV(summary: PosteriorPredictiveSummary): string {
    const lines = ['statistic\tobserved\tposterior_median\tCI95_lo\tCI95_hi\tp_value'];
    for (const name of Object.keys(summary.observed)) {
        const obs = summary.observed[name];
        const med = summary.posteriorMedian[name];
        const [lo, hi] = summary.posteriorCI95[name];
        const p = summary.pValues[name];
        lines.push(`${name}\t${obs.toFixed(6)}\t${med.toFixed(6)}\t${lo.toFixed(6)}\t${hi.toFixed(6)}\t${p.toFixed(6)}`);
    }
    return lines.join('\n') + '\n';
}

/** Render a posterior-predictive summary as a minimal static HTML
 *  report (one table; no JS).  Suitable for opening as a file:// URL. */
export function renderPosteriorPredictiveHTML(summary: PosteriorPredictiveSummary): string {
    const tableRows = Object.keys(summary.observed).map(name => {
        const obs = summary.observed[name];
        const med = summary.posteriorMedian[name];
        const [lo, hi] = summary.posteriorCI95[name];
        const p = summary.pValues[name];
        const extreme = (p < 0.05 || p > 0.95) ? ' style="background:#fdd"' : '';
        return `    <tr${extreme}>
      <td>${name}</td>
      <td>${obs.toFixed(4)}</td>
      <td>${med.toFixed(4)}</td>
      <td>[${lo.toFixed(4)}, ${hi.toFixed(4)}]</td>
      <td>${p.toFixed(4)}</td>
    </tr>`;
    }).join('\n');
    return `<!DOCTYPE html>
<html>
<head><meta charset="utf-8"><title>Posterior-predictive check</title>
<style>
  body { font-family: sans-serif; max-width: 800px; margin: 2em auto; }
  table { border-collapse: collapse; width: 100%; }
  th, td { border: 1px solid #ccc; padding: 0.3em 0.6em; text-align: right; }
  th:first-child, td:first-child { text-align: left; }
  th { background: #eee; }
</style>
</head>
<body>
  <h1>Posterior-predictive check</h1>
  <p>Two-sided Bayesian p-values; shaded rows have p &lt; 0.05 or p &gt; 0.95
  (extreme — possible model misspecification).</p>
  <table>
    <tr>
      <th>Statistic</th><th>Observed</th><th>Posterior median</th>
      <th>95% CI</th><th>p-value</th>
    </tr>
${tableRows}
  </table>
</body>
</html>
`;
}
