/**
 * Aggregate the cross-family TRANSFER JSONL (from nn-pfam-transfer.ts) — does a residual trained on some
 * families improve mixing on the HELD-OUT family it never saw?
 *
 * Each row = one held-out (family, subsample) zero-shot A/B.  Per held-out family we pool the reattachMtm
 * acceptance over its subsamples (2-proportion z, TRAINED vs BASE) + the topology-ESS distribution; the
 * OVERALL pooled row is the viability headline.  Refuses (exit 1) if any fold is missing from the manifest.
 *
 * Usage: npx tsx ts/experiments/nn-pfam-transfer-aggregate.ts <transfer.jsonl> [manifest.txt] [--allow-incomplete]
 */
import * as fs from 'fs';
import { isEntryModule } from '../entry-guard';

interface Counts { reattachAcc: number; reattachProp: number; }
interface Mixing { topoESS: number | null; topoDistinct: number; topoFrozen: boolean; alignESS: number | null; logLESS: number | null; meanRfSq: number; nSamples: number; }
interface Row {
  cellId: string | null; valid: boolean; heldOut: string; trainFamilies: string[]; testSub: number;
  targetIdentity: number; meanPercentId: number | null; K: number; base: Counts; trained: Counts;
  baseMixing: Mixing; trainedMixing: Mixing; weights: number[];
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
const median = (xs: number[]): number => { if (!xs.length) return NaN; const s = [...xs].sort((a, b) => a - b), m = Math.floor(s.length / 2); return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2; };
const harmonicMean = (xs: number[]): number => (xs.length ? xs.length / xs.reduce((s, x) => s + 1 / x, 0) : NaN);

const pooled = (rs: Row[], arm: 'base' | 'trained', f: keyof Counts): number => rs.reduce((s, r) => s + r[arm][f], 0);
function usableTopoESS(rs: Row[], arm: 'baseMixing' | 'trainedMixing'): number[] {
  const out: number[] = [];
  for (const r of rs) { const e = r[arm].topoESS; if (e != null && Number.isFinite(e) && !r[arm].topoFrozen) out.push(e); }
  return out;
}
function line(label: string, rs: Row[], nExp?: number): string {
  const bAcc = pooled(rs, 'base', 'reattachAcc'), bProp = pooled(rs, 'base', 'reattachProp');
  const tAcc = pooled(rs, 'trained', 'reattachAcc'), tProp = pooled(rs, 'trained', 'reattachProp');
  const { z, p } = twoPropZ(tAcc, tProp, bAcc, bProp);
  const bE = usableTopoESS(rs, 'baseMixing'), tE = usableTopoESS(rs, 'trainedMixing');
  const ids = rs.map((r) => r.meanPercentId).filter((x): x is number => x != null);
  const meanId = ids.length ? ids.reduce((s, x) => s + x, 0) / ids.length : NaN;
  const obs = nExp != null ? `${rs.length}/${nExp}` : `${rs.length}`;
  return `${label.padEnd(14)} ${(meanId ? meanId.toFixed(0) + '%' : '-').padStart(4)} ${obs.padStart(6)}  ` +
    `BASE ${`${bAcc}/${bProp}=${(rate(bAcc, bProp) * 100).toFixed(2)}%`.padEnd(17)} TRAINED ${`${tAcc}/${tProp}=${(rate(tAcc, tProp) * 100).toFixed(2)}%`.padEnd(17)} ` +
    `z=${z.toFixed(2).padStart(6)} p=${p.toExponential(1)}  | ESS ${bE.length ? median(bE).toFixed(1) : 'frz'}→${tE.length ? median(tE).toFixed(1) : 'frz'} [${bE.length}/${tE.length}]`;
}

export function aggregate(jsonlPath: string, manifestPath?: string, allowIncomplete = false): number {
  const raw: Row[] = fs.readFileSync(jsonlPath, 'utf8').split('\n').filter(Boolean).map((l, i) => {
    try { return JSON.parse(l); } catch (e) { throw new Error(`corrupt JSONL line ${i + 1}: ${(e as Error).message}`); }
  });
  const byId = new Map<string, Row>(); let dupes = 0;
  for (const r of raw) { const k = r.cellId ?? `_${byId.size}`; if (byId.has(k)) dupes++; byId.set(k, r); }
  if (dupes) console.log(`⚠ ${dupes} duplicate cellId row(s) — kept last.`);
  const rows = [...byId.values()];

  if (manifestPath) {
    const folds = fs.readFileSync(manifestPath, 'utf8').split('\n').map((s) => s.trim()).filter(Boolean);   // e.g. ho_PF00046
    const present = new Set(rows.map((r) => `ho_${r.heldOut}`));
    const missing = folds.filter((fld) => !present.has(fld));
    if (missing.length) {
      console.log(`\n‼ INCOMPLETE: ${missing.length}/${folds.length} folds (held-out families) MISSING: ${missing.join(', ')}`);
      if (!allowIncomplete) {
        console.log(`REFUSING — a missing fold means that held-out family's transfer result is absent (non-random skew).`);
        console.log(`If a fold THREW, that is a bug — root-cause and re-run (do NOT --allow-incomplete).`);
        return 1;
      }
      console.log(`⚠ --allow-incomplete: proceeding on ${folds.length - missing.length}/${folds.length} folds.\n`);
    }
  } else console.log(`⚠ no manifest — cannot verify fold completeness (pass manifest.txt as arg 2).`);

  const invalid = rows.filter((r) => !r.valid);
  if (invalid.length) console.log(`⚠ excluding ${invalid.length} invalid row(s) (an arm had zero reattach proposals).`);
  const good = rows.filter((r) => r.valid);
  if (!good.length) { console.log('no valid rows.'); return 1; }

  console.log(`\n=== Cross-family TRANSFER — ${good.length} held-out (family,subsample) A/Bs, K=${good[0].K}, target %id=${good[0].targetIdentity} ===`);
  console.log(`zero-shot: residual trained on OTHER families, deployed on the held-out one. BASE vs TRAINED = residual off vs on.\n`);
  console.log(`held-out       %id  n(sub)  reattach acceptance (TRAINED vs BASE)                            | topo-ESS med`);
  for (const ho of [...new Set(good.map((r) => r.heldOut))].sort()) {
    console.log(line(ho, good.filter((r) => r.heldOut === ho)));
  }
  console.log('-'.repeat(120));
  console.log(line('OVERALL', good));   // the viability headline: pooled across all held-out families
  console.log(`\n(OVERALL z>0 with small p ⇒ a residual trained on other families transfers to unseen ones; z≈0 ⇒ no transfer; z<0 ⇒ it hurts.)`);
  return 0;
}

if (isEntryModule(import.meta.url)) {
  const args = process.argv.slice(2).filter((a) => a !== '--allow-incomplete');
  const allow = process.argv.includes('--allow-incomplete');
  if (!args[0]) { console.error('usage: npx tsx ts/experiments/nn-pfam-transfer-aggregate.ts <transfer.jsonl> [manifest.txt] [--allow-incomplete]'); process.exit(1); }
  process.exit(aggregate(args[0], args[1], allow));
}
