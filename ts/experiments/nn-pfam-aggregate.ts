/**
 * Aggregate the Pfam divergence-sweep JSONL (produced by `nn-measure --out-json`) into the killer table.
 *
 * Per divergence rung, POOL the reattachMtm acceptance counts across all families/subsamples and test
 * TRAINED vs BASE with a two-proportion z-test.  `pruneGraftAlign` is the NEGATIVE CONTROL — the residual
 * does not touch it, so its accept rate should NOT differ between arms; a significant control difference
 * flags a confound.  The thesis: the TRAINED/BASE reattach-accept ratio GROWS as identity falls.
 *
 * Usage: npx tsx ts/experiments/nn-pfam-aggregate.ts <sweep.jsonl>
 */
import * as fs from 'fs';
import { isEntryModule } from './entry-guard';

interface Counts { reattachAcc: number; reattachProp: number; pgaAcc: number; pgaProp: number; topoDistinct: number; }
interface Cell {
    family: string; targetIdentity: number | null; meanPercentId: number | null; K: number;
    seedBase: number; reps: number; abIters: number; base: Counts; trained: Counts; weights: number[]; deltaPct: number;
}

/** Abramowitz-Stegun 7.1.26 erf → standard-normal CDF. */
const erf = (x: number): number => {
    const t = 1 / (1 + 0.3275911 * Math.abs(x));
    const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x);
    return x >= 0 ? y : -y;
};
const normalCdf = (z: number): number => 0.5 * (1 + erf(z / Math.SQRT2));
const rate = (a: number, p: number): number => (p > 0 ? a / p : 0);

/** Two-proportion z-test (trained vs base) + two-sided p. */
function twoPropZ(aT: number, nT: number, aB: number, nB: number): { z: number; p: number } {
    if (nT === 0 || nB === 0) return { z: NaN, p: NaN };
    const pT = aT / nT, pB = aB / nB;
    const pPool = (aT + aB) / (nT + nB);
    const se = Math.sqrt(pPool * (1 - pPool) * (1 / nT + 1 / nB));
    const z = se > 0 ? (pT - pB) / se : (pT > pB ? Infinity : pT < pB ? -Infinity : 0);
    const p = 2 * (1 - normalCdf(Math.abs(z)));
    return { z, p };
}

function pooled(cs: Cell[], arm: 'base' | 'trained', field: keyof Counts): number {
    return cs.reduce((s, c) => s + c[arm][field], 0);
}

export function aggregate(jsonlPath: string): void {
    const cells: Cell[] = fs.readFileSync(jsonlPath, 'utf8').split('\n').filter(Boolean).map((l) => JSON.parse(l));
    if (cells.length === 0) { console.log('no cells in ' + jsonlPath); return; }

    const rungs = [...new Set(cells.map((c) => c.targetIdentity))].sort((a, b) => (b ?? 0) - (a ?? 0));
    console.log(`\n=== Pfam divergence sweep — reattachMtm acceptance (TRAINED vs BASE), ${cells.length} cells, K=${cells[0].K} ===`);
    console.log(`the thesis: the TRAINED/BASE ratio GROWS as %identity falls (harder ⇒ more headroom)\n`);
    console.log(`target  actual%id  nCell   BASE reattach-acc     TRAINED reattach-acc    ratio      z       p         ctrl base→trn (Δ should ≈0)`);
    for (const rung of rungs) {
        const cs = cells.filter((c) => c.targetIdentity === rung);
        const bAcc = pooled(cs, 'base', 'reattachAcc'), bProp = pooled(cs, 'base', 'reattachProp');
        const tAcc = pooled(cs, 'trained', 'reattachAcc'), tProp = pooled(cs, 'trained', 'reattachProp');
        const bCA = pooled(cs, 'base', 'pgaAcc'), bCP = pooled(cs, 'base', 'pgaProp');
        const tCA = pooled(cs, 'trained', 'pgaAcc'), tCP = pooled(cs, 'trained', 'pgaProp');
        const ids = cs.filter((c) => c.meanPercentId != null).map((c) => c.meanPercentId as number);
        const meanId = ids.length ? ids.reduce((s, x) => s + x, 0) / ids.length : NaN;
        const bR = rate(bAcc, bProp), tR = rate(tAcc, tProp);
        const { z, p } = twoPropZ(tAcc, tProp, bAcc, bProp);
        const ratio = bR > 0 ? tR / bR : (tR > 0 ? Infinity : NaN);
        const ctrl = twoPropZ(tCA, tCP, bCA, bCP);
        console.log(
            `${String(rung ?? 'max').padStart(6)}  ${meanId.toFixed(1).padStart(8)}%  ${String(cs.length).padStart(5)}   ` +
            `${`${bAcc}/${bProp}=${(bR * 100).toFixed(2)}%`.padEnd(19)} ${`${tAcc}/${tProp}=${(tR * 100).toFixed(2)}%`.padEnd(21)} ` +
            `${(Number.isFinite(ratio) ? ratio.toFixed(2) + '×' : '∞').padStart(6)} ${z.toFixed(2).padStart(7)} ${p.toExponential(1).padStart(9)}  ` +
            `${(bCP ? (rate(bCA, bCP) * 100).toFixed(2) : '-')}%→${(tCP ? (rate(tCA, tCP) * 100).toFixed(2) : '-')}% (z=${ctrl.z.toFixed(2)})`,
        );
    }

    console.log(`\n--- per-family (pooled over all rungs/subsamples) — does the effect hold across folds? ---`);
    for (const fam of [...new Set(cells.map((c) => c.family))].sort()) {
        const cs = cells.filter((c) => c.family === fam);
        const bAcc = pooled(cs, 'base', 'reattachAcc'), bProp = pooled(cs, 'base', 'reattachProp');
        const tAcc = pooled(cs, 'trained', 'reattachAcc'), tProp = pooled(cs, 'trained', 'reattachProp');
        const bR = rate(bAcc, bProp), tR = rate(tAcc, tProp);
        const { z, p } = twoPropZ(tAcc, tProp, bAcc, bProp);
        console.log(`${fam.padEnd(12)} BASE ${(bR * 100).toFixed(2).padStart(6)}%  TRAINED ${(tR * 100).toFixed(2).padStart(6)}%  ` +
            `ratio ${(bR > 0 ? (tR / bR).toFixed(2) : '∞').padStart(5)}×  z=${z.toFixed(2)}  p=${p.toExponential(1)}`);
    }

    const nStar = cells.filter((c) => {
        const z = twoPropZ(c.trained.reattachAcc, c.trained.reattachProp, c.base.reattachAcc, c.base.reattachProp).z;
        return Number.isFinite(z) && z > 0;
    }).length;
    console.log(`\ncells with TRAINED > BASE (per-cell sign): ${nStar}/${cells.length}`);
}

if (isEntryModule(import.meta.url)) {
    const p = process.argv[2];
    if (!p) { console.error('usage: npx tsx ts/experiments/nn-pfam-aggregate.ts <sweep.jsonl>'); process.exit(1); }
    aggregate(p);
}
