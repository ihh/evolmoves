import { lugsailBatchMeansVariance } from '../../diagnostics';

/** Approximate simultaneous 95% log-ratio intervals, with a predeclared maximum
 * of 20 comparisons. z = Phi^-1(1 - .05/(2*20)); Bonferroni does not require
 * independent ratios (https://www.itl.nist.gov/div898/handbook/prc/section4/prc473.htm).
 *
 * Select states/reference with at least 30 pilot visits, then estimate on the held-out
 * trajectory. The delta-method influence I_s/p_s - I_ref/p_ref includes the
 * covariance with the shared reference. Its own lugsail batch-means variance
 * accounts for serial correlation; do not reuse one state's autocorrelation
 * time for unrelated ratios. Uses the existing Vats–Knudson estimator in
 * diagnostics.ts (https://arxiv.org/abs/1812.09384). These are asymptotic MC
 * uncertainty intervals, not a mathematical proof of detailed balance. */
export function visitRatioIntervals(trajectory: string[], logPi: Map<string, number>) {
    const pilotN = Math.floor(trajectory.length / 10);
    const counts = (keys: string[]) => {
        const out = new Map<string, number>();
        for (const k of keys) out.set(k, (out.get(k) ?? 0) + 1);
        return out;
    };
    const selected = [...counts(trajectory.slice(0, pilotN))].filter(([, n]) => n >= 30).sort((a, b) => b[1] - a[1]).slice(0, 20);
    const refKey = selected[0]?.[0];
    const heldOut = trajectory.slice(pilotN);
    const visits = counts(heldOut), nTotal = heldOut.length;
    const refN = visits.get(refKey) ?? 0;
    if (!refKey || refN < 30) throw new Error('Visit-ratio gate has insufficient reference visits.');
    const z = 3.023341439739154;
    const rows = selected.slice(1).map(([key]) => {
        const n = visits.get(key) ?? 0;
        if (n < 30) throw new Error(`Visit-ratio gate has insufficient visits (${n}) for a pilot-selected state.`);
        const p = n / nTotal, pRef = refN / nTotal;
        const influence = heldOut.map(k => (k === key ? 1 / p : 0) - (k === refKey ? 1 / pRef : 0));
        const se = Math.sqrt(lugsailBatchMeansVariance([influence]) / nTotal);
        const logErr = Math.log(n / refN) - (logPi.get(key)! - logPi.get(refKey)!);
        if (!Number.isFinite(se) || se <= 0 || !Number.isFinite(logErr)) throw new Error('Invalid visit-ratio uncertainty estimate.');
        return { key, visits: n, logErr, se, ciLo: logErr - z * se, ciHi: logErr + z * se };
    });
    if (rows.length < 2) throw new Error('Visit-ratio gate must check at least two non-reference states.');
    return rows;
}
