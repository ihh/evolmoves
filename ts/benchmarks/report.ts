/**
 * Cross-tool benchmark report (F4.5) — renders a `BenchmarkResult` as machine-tagged Markdown:
 * a PERFORMANCE table (ESS/second per tool per quantity, + the bottleneck) and a CONSISTENCY table
 * (pairwise MC-error-scaled mean discrepancies — the "do the tools agree on the posterior?" check).
 */

import type { BenchmarkResult } from './run';
import { COMPARED_QUANTITIES } from './adapter';

function fmt(x: number, dp = 2): string {
    if (!Number.isFinite(x)) return '—';
    return x.toLocaleString('en-US', { minimumFractionDigits: dp, maximumFractionDigits: dp });
}

export interface MachineTag { os: string; cpu: string; note?: string; }

export function renderReport(r: BenchmarkResult, machine: MachineTag): string {
    const c = r.case;
    const L: string[] = [];
    L.push(`# Benchmark: ${c.name}`);
    if (c.description) L.push(`\n_${c.description}_`);
    L.push('');
    L.push(`- **Model**: ${c.seqType} · ${c.substModel}${c.gammaCategories ? `+Γ${c.gammaCategories}` : ''}${c.invariant ? '+I' : ''} · clock=${c.clock} · tree-prior=${c.treePrior} · ${c.fixedAlignment ? 'FIXED alignment' : 'JOINT alignment+tree'}`);
    L.push(`- **Chain**: ${c.chainLength.toLocaleString()} iters, sample/${c.sampleEvery}, burn-in ${(c.burnInFraction * 100).toFixed(0)}%, seed ${c.seed}`);
    L.push(`- **Machine**: ${machine.os} · ${machine.cpu}${machine.note ? ` · ${machine.note}` : ''}`);
    L.push('');

    // Which quantities did ≥1 tool report?
    const activeQ = COMPARED_QUANTITIES.filter((q) => r.tools.some((t) => t.perQuantity?.[q]));

    // --- Performance: ESS/second ---
    L.push('## Performance — effective samples / second');
    L.push('');
    if (r.tools.some((t) => t.status === 'ran')) {
        L.push(`| Tool | wall (s) | ${activeQ.join(' | ')} | **bottleneck** |`);
        L.push(`|---|--:|${activeQ.map(() => '--:').join('|')}|--:|`);
        for (const t of r.tools) {
            if (t.status !== 'ran') continue;
            const cells = activeQ.map((q) => (t.perQuantity?.[q] ? fmt(t.perQuantity[q].essPerSecond) : '—'));
            const bottleneck = Math.min(...activeQ.map((q) => t.perQuantity?.[q]?.essPerSecond ?? Infinity).filter((x) => Number.isFinite(x)));
            L.push(`| ${t.displayName} | ${fmt(t.wallSeconds ?? NaN, 1)} | ${cells.join(' | ')} | **${fmt(bottleneck)}** |`);
        }
    } else {
        L.push('_No tool ran on this machine (configs emitted; run on a box with the binaries installed)._');
    }
    L.push('');

    // --- Move quality: ESS per 1000 MCMC iterations (speed-independent) ---
    L.push('## Move quality — effective samples per 1,000 MCMC iterations');
    L.push('');
    L.push('ESS per 1,000 iterations ACTUALLY run (from each trace\'s index column), scored on the iterations each tool did (e.g. after an early stop).');
    L.push('');
    L.push('**⚠ Not comparable ACROSS tools as-is.** An "iteration" is a tool-defined unit (see the column): one proposal for EvolMoves/BEAST2, a whole move schedule for RevBayes, a full sweep over every move for BAli-Phy. Compare tools by ESS/second (above), or per iteration only WITHIN one tool. Mis-reading this table (and BAli-Phy\'s SPR `X0` statistic) is how the recurring "EvolMoves mixes topology worse than BAli-Phy" false alarm keeps returning — see `doc/findings/baliphy-mixing-gap-false-alarm-2026-09-24.md`.');
    L.push('');
    if (r.tools.some((t) => t.status === 'ran')) {
        L.push(`| Tool | one iteration = | iters run | ${activeQ.join(' | ')} | **worst** |`);
        L.push(`|---|---|--:|${activeQ.map(() => '--:').join('|')}|--:|`);
        for (const t of r.tools) {
            if (t.status !== 'ran') continue;
            const iters = activeQ.map((q) => t.perQuantity?.[q]?.iterations).find((x) => x != null) ?? NaN;
            const cells = activeQ.map((q) => (t.perQuantity?.[q] ? fmt(t.perQuantity[q].essPerIteration * 1000) : '—'));
            const worst = Math.min(...activeQ.map((q) => t.perQuantity?.[q]?.essPerIteration ?? Infinity).filter((x) => Number.isFinite(x))) * 1000;
            L.push(`| ${t.displayName} | ${t.iterationUnit ?? '?'} | ${fmt(iters, 0)} | ${cells.join(' | ')} | **${fmt(worst)}** |`);
        }
    }
    L.push('');

    // --- Consistency: pairwise MC-error-scaled mean discrepancy ---
    L.push('## Consistency — do the tools agree on the posterior?');
    L.push('');
    L.push('Pairwise `|Δmean| / √(MCSE_a² + MCSE_b²)` per shared quantity. A z within a few units = the two posteriors\' means agree within Monte-Carlo error; a large z flags a genuine disagreement (mismatched model or a bug), not slow mixing.');
    L.push('');
    if (r.consistency.length > 0) {
        L.push('| Quantity | Tool A | Tool B | mean A | mean B | z | verdict |');
        L.push('|---|---|---|--:|--:|--:|:--:|');
        for (const p of r.consistency) {
            L.push(`| ${p.quantity} | ${p.toolA} | ${p.toolB} | ${fmt(p.meanA, 3)} | ${fmt(p.meanB, 3)} | ${fmt(p.z, 2)} | ${p.consistent ? '✓' : '✗ DIFFERS'} |`);
        }
    } else {
        L.push('_Fewer than two tools ran with a shared quantity — nothing to compare (run more tools)._');
    }
    L.push('');

    // --- Skips / notes ---
    const skipped = r.tools.filter((t) => t.status.startsWith('skipped') || t.status === 'error');
    if (skipped.length > 0) {
        L.push('## Not run');
        L.push('');
        for (const t of skipped) L.push(`- **${t.displayName}**: ${t.status} — ${t.message ?? ''}`);
        L.push('');
    }
    return L.join('\n') + '\n';
}
