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
