/**
 * Aggregate the Pfam divergence-sweep JSONL (from `nn-measure --out-json`) into the results table.
 *
 * Per divergence rung, POOL the reattachMtm acceptance counts across families/subsamples (two-proportion
 * z-test, TRAINED vs BASE), and — SEPARATELY, because ESS is not additive — report the DISTRIBUTION of
 * per-cell topology ESS after dropping frozen cells (median + harmonic mean). BASE vs TRAINED differ only in
 * the residual on reattachMtm (same variant; no separate control move).
 *
 * COMPLETENESS IS ENFORCED: given the driver's manifest, this REFUSES (exit 1) if any expected cell is
 * missing — a silent under-count would bias the very trend being measured (the hardest rungs are exactly
 * where small families fail). `--allow-incomplete` downgrades to a loud banner, and is ONLY for cells you
 * deliberately excluded — NOT for papering over a cell that THREW (a throw is a bug to root-cause and re-run;
 * see CLAUDE.md).
 *
 * Usage: npx tsx ts/experiments/nn-pfam-aggregate.ts <sweep.jsonl> [manifest.txt] [--allow-incomplete]
 */
import * as fs from 'fs';
import { isEntryModule } from '../entry-guard';

interface Counts { reattachAcc: number; reattachProp: number; }
interface Mixing {
  topoESS: (number | null)[]; topoDistinct: number[]; topoFrozen: boolean[];
  alignESS: (number | null)[]; logLESS: (number | null)[]; meanRfSq: number[]; nSamples: number[];
}
interface Cell {
  cellId: string | null; valid: boolean; family: string; targetIdentity: number | null; meanPercentId: number | null;
  K: number; seedBase: number; base: Counts; trained: Counts; baseMixing: Mixing; trainedMixing: Mixing; deltaPct: number | null;
}

const erf = (x: number): number => {
  const t = 1 / (1 + 0.3275911 * Math.abs(x));
  const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x);
  return x >= 0 ? y : -y;
};
const normalCdf = (z: number): number => 0.5 * (1 + erf(z / Math.SQRT2));
const rate = (a: number, p: number): number => (p > 0 ? a / p : 0);

function twoPropZ(aT: number, nT: number, aB: number, nB: number): { z: number; p: number } {
  if (nT === 0 || nB === 0) return { z: NaN, p: NaN };
  const pT = aT / nT, pB = aB / nB, pPool = (aT + aB) / (nT + nB);
  const se = Math.sqrt(pPool * (1 - pPool) * (1 / nT + 1 / nB));
  const z = se > 0 ? (pT - pB) / se : (pT > pB ? Infinity : pT < pB ? -Infinity : 0);
  return { z, p: 2 * (1 - normalCdf(Math.abs(z))) };
}

const median = (xs: number[]): number => {
  if (xs.length === 0) return NaN;
  const s = [...xs].sort((a, b) => a - b), m = Math.floor(s.length / 2);
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
};
const harmonicMean = (xs: number[]): number => (xs.length ? xs.length / xs.reduce((s, x) => s + 1 / x, 0) : NaN);

/** Per-replicate topology ESS values across a set of cells, DROPPING frozen/degenerate ones (frozen ESS is
 *  the artifact N, not real mixing). */
function usableTopoESS(cells: Cell[], arm: 'baseMixing' | 'trainedMixing'): number[] {
  const out: number[] = [];
  for (const c of cells) {
    const mx = c[arm];
    for (let i = 0; i < mx.topoESS.length; i++) {
      const e = mx.topoESS[i];
      if (e != null && Number.isFinite(e) && !mx.topoFrozen[i]) out.push(e);
    }
  }
  return out;
}

const pooled = (cs: Cell[], arm: 'base' | 'trained', f: keyof Counts): number => cs.reduce((s, c) => s + c[arm][f], 0);
const parseId = (id: string): { fam: string; rung: string; seed: string } => {
  const p = id.split('_'); return { fam: p[0], rung: p[1], seed: p[2] };
};

export function aggregate(jsonlPath: string, manifestPath?: string, allowIncomplete = false): number {
  const raw: Cell[] = fs.readFileSync(jsonlPath, 'utf8').split('\n').filter(Boolean).map((l, i) => {
    try { return JSON.parse(l); } catch (e) { throw new Error(`corrupt JSONL at line ${i + 1}: ${(e as Error).message}`); }
  });

  // dedup by cellId (a retried cell could append twice); keep the last, warn.
  const byId = new Map<string, Cell>();
  let dupes = 0;
  for (const c of raw) { const k = c.cellId ?? `_${byId.size}`; if (byId.has(k)) dupes++; byId.set(k, c); }
  if (dupes) console.log(`⚠ ${dupes} duplicate cellId row(s) — kept the last of each.`);
  const cells = [...byId.values()];

  // COMPLETENESS: every manifest cell must be present.  Missing cells are non-random (hardest rungs) ⇒ bias.
  if (manifestPath) {
    const expected = fs.readFileSync(manifestPath, 'utf8').split('\n').map((s) => s.trim()).filter(Boolean);
    const observed = new Set(cells.map((c) => c.cellId).filter(Boolean));
    const missing = expected.filter((id) => !observed.has(id));
    if (missing.length) {
      console.log(`\n‼ INCOMPLETE: ${missing.length}/${expected.length} expected cells are MISSING from ${jsonlPath}.`);
      const byRung = new Map<string, string[]>();
      for (const id of missing) { const { fam, rung } = parseId(id); const k = `id≈${rung}`; (byRung.get(k) ?? byRung.set(k, []).get(k)!).push(fam); }
      for (const [k, fams] of [...byRung].sort()) console.log(`   ${k}: ${fams.join(', ')}`);
      if (!allowIncomplete) {
        console.log(`REFUSING to aggregate a biased subset. Missing cells at the hard rungs would fake "gain grows as identity falls".`);
        console.log(`If a cell THREW, that is a bug — root-cause and re-run (do NOT --allow-incomplete). See the sweep's status dir.`);
        console.log(`If these cells were deliberately excluded, re-run with --allow-incomplete.`);
        return 1;
      }
      console.log(`⚠ --allow-incomplete: proceeding on a KNOWN-INCOMPLETE set; obs/exp shown per rung so the skew is visible.\n`);
    }
  } else {
    console.log(`⚠ no manifest given — cannot verify completeness (pass the driver's manifest.txt as arg 2).`);
  }

  const invalid = cells.filter((c) => !c.valid);
  if (invalid.length) console.log(`⚠ excluding ${invalid.length} invalid cell(s) (an arm proposed zero reattachments): ${invalid.map((c) => c.cellId).join(', ')}`);
  const good = cells.filter((c) => c.valid);
  if (good.length === 0) { console.log('no valid cells.'); return 1; }

  const expectedPerRung = new Map<number | null, number>();
  if (manifestPath) {
    const expected = fs.readFileSync(manifestPath, 'utf8').split('\n').map((s) => s.trim()).filter(Boolean);
    for (const id of expected) { const r = Number(parseId(id).rung); expectedPerRung.set(r, (expectedPerRung.get(r) ?? 0) + 1); }
  }

  const rungs = [...new Set(good.map((c) => c.targetIdentity))].sort((a, b) => (b ?? 0) - (a ?? 0));
  console.log(`\n=== Pfam divergence sweep — ${good.length} valid cells, K=${good[0].K} ===`);
  console.log(`reattachMtm acceptance (pooled 2-prop z) + topology-ESS distribution (frozen cells dropped). BASE vs TRAINED = residual off vs on.\n`);
  console.log(`target  actual%id  obs/exp   BASE-accept        TRAINED-accept       z       p        | topoESS med(harm) BASE→TRAINED [n non-frozen]`);
  for (const rung of rungs) {
    const cs = good.filter((c) => c.targetIdentity === rung);
    const bAcc = pooled(cs, 'base', 'reattachAcc'), bProp = pooled(cs, 'base', 'reattachProp');
    const tAcc = pooled(cs, 'trained', 'reattachAcc'), tProp = pooled(cs, 'trained', 'reattachProp');
    const ids = cs.map((c) => c.meanPercentId).filter((x): x is number => x != null);
    const meanId = ids.length ? ids.reduce((s, x) => s + x, 0) / ids.length : NaN;
    const bR = rate(bAcc, bProp), tR = rate(tAcc, tProp);
    const { z, p } = twoPropZ(tAcc, tProp, bAcc, bProp);
    const bEss = usableTopoESS(cs, 'baseMixing'), tEss = usableTopoESS(cs, 'trainedMixing');
    const exp = expectedPerRung.get(rung as number);
    const obsExp = exp != null ? `${cs.length}/${exp}` : `${cs.length}`;
    console.log(
      `${String(rung ?? 'max').padStart(6)}  ${meanId.toFixed(1).padStart(8)}%  ${obsExp.padStart(7)}  ` +
      `${`${bAcc}/${bProp}=${(bR * 100).toFixed(2)}%`.padEnd(18)} ${`${tAcc}/${tProp}=${(tR * 100).toFixed(2)}%`.padEnd(19)} ` +
      `${z.toFixed(2).padStart(6)} ${p.toExponential(1).padStart(8)}  | ` +
      `${bEss.length ? `${median(bEss).toFixed(1)}(${harmonicMean(bEss).toFixed(1)})` : 'frozen'}→` +
      `${tEss.length ? `${median(tEss).toFixed(1)}(${harmonicMean(tEss).toFixed(1)})` : 'frozen'} [${bEss.length}/${tEss.length}]`,
    );
  }

  console.log(`\n--- per-family (pooled over rungs/subsamples) — does the effect hold across folds? ---`);
  for (const fam of [...new Set(good.map((c) => c.family))].sort()) {
    const cs = good.filter((c) => c.family === fam);
    const bAcc = pooled(cs, 'base', 'reattachAcc'), bProp = pooled(cs, 'base', 'reattachProp');
    const tAcc = pooled(cs, 'trained', 'reattachAcc'), tProp = pooled(cs, 'trained', 'reattachProp');
    const bR = rate(bAcc, bProp), tR = rate(tAcc, tProp);
    const { z, p } = twoPropZ(tAcc, tProp, bAcc, bProp);
    console.log(`${fam.padEnd(12)} BASE ${(bR * 100).toFixed(2).padStart(6)}%  TRAINED ${(tR * 100).toFixed(2).padStart(6)}%  z=${z.toFixed(2)}  p=${p.toExponential(1)}  (${cs.length} cells)`);
  }
  return 0;
}

if (isEntryModule(import.meta.url)) {
  const args = process.argv.slice(2).filter((a) => a !== '--allow-incomplete');
  const allowIncomplete = process.argv.includes('--allow-incomplete');
  if (!args[0]) { console.error('usage: npx tsx ts/experiments/nn-pfam-aggregate.ts <sweep.jsonl> [manifest.txt] [--allow-incomplete]'); process.exit(1); }
  process.exit(aggregate(args[0], args[1], allowIncomplete));
}
