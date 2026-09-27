/**
 * BENCHMARK (Ian, 2026-09-27): quantify the dedup-hit-rate cost of the LOSSLESS column key
 * (Option 1 — presence-inclusive `columnLeafKeyPacked`) vs the RESIDUES-ONLY key (Option 2's ceiling —
 * a Dollo/observations-canonical peel would make same-observed-residue columns share a value, so the
 * cheap residues-only key would dedup them).  ColumnLogProb is mathematically a pure function of the
 * observed residues (a present-gap/internal node is summed out = missing data), so the two schemes
 * differ ONLY in how many DISTINCT ColumnLogProb computations each incurs:
 *   - Option 1 (lossless): distinct over (present-node-set, residues) — recomputes structurally-different
 *     but mathematically-identical columns.
 *   - Option 2 (residues-only + canonical peel): distinct over residues alone — the max dedup.
 * The gap between them = the extra peels Option 1 pays.  If that gap is negligible on real evolved
 * histories, Option 1 is effectively as fast as Option 2 and no core-peel change is warranted.
 *
 * Run: npx tsx ts/experiments/column-dedup-key-benchmark.ts
 */
import '../wasm/node-preload';
import { runMCMC } from '../mcmc-runner';
import { parseTreeAndMSA, BuildMSA, History } from '../history';
import { ColumnNodes } from '../msa';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping } from '../sequence';
import { columnLeafKeyPacked } from '../cache/canonical-hash';
import type { TKF92Params } from '../tkf';

const INDEL = { lambda: 0.08, mu: 0.1, r: 0.4 };
function dnaGtr(): DenseRateMatrix {
  const m = new DenseRateMatrix(createDummyAlphabetMapping(['A', 'C', 'G', 'T']), [0.3, 0.2, 0.25, 0.25]);
  const r: [number, number, number][] = [[0, 1, 0.30], [0, 2, 0.50], [0, 3, 0.20], [1, 2, 0.25], [1, 3, 0.45], [2, 3, 0.35]];
  const pi = [0.3, 0.2, 0.25, 0.25];
  for (const [i, j, e] of r) { m.setRate(i, j, e * pi[j]); m.setRate(j, i, e * pi[i]); }
  m.setNegativeDiagonal();
  return m;
}
const protAlpha = 'ACDEFGHIKLMNPQRSTVWY'.split('');
function protGtr(): DenseRateMatrix {
  const m = new DenseRateMatrix(createDummyAlphabetMapping(protAlpha));
  for (let i = 0; i < 20; i++) for (let j = i + 1; j < 20; j++) { const v = 0.02 + ((i * 31 + j * 17) % 50) / 100; m.setRate(i, j, v); m.setRate(j, i, v); }
  m.setNegativeDiagonal();
  return m;
}
function gappedDna(): History {
  return parseTreeAndMSA('((A:0.9,B:1.1)P:0.8,(C:0.7,D:1.0)Q:0.6)R;', new Map([
    ['A', 'ACG-TAC'], ['B', 'A-GTTAC'], ['C', 'ACGT-AC'], ['D', '-CGTAAC'],
  ]), ['A', 'C', 'G', 'T']).history;
}
function gappedProt(): History {
  return parseTreeAndMSA('(((A:0.6,B:0.5)P:0.4,C:0.9)U:0.4,((D:0.5,E:0.6)Q:0.4,F:0.8)V:0.4)R;', new Map([
    ['A', 'MKV-LSTIC'], ['B', 'M-VALSTIC'], ['C', 'MKVALST-C'], ['D', 'MKVAL-TIC'], ['E', '-KVALSTIC'], ['F', 'MKVA-STIC'],
  ]), protAlpha).history;
}

/** Residues-only key (Option 2 ceiling): pack ONLY observed-leaf residues (present-no-residue nodes
 *  collapse to "absent") — the OLD lossy behaviour, == the dedup a Dollo-canonical peel would enable. */
function residuesOnlyKey(col: Map<number, number>, seqs: Map<number, number[]>, scratch: Uint8Array): string {
  scratch.fill(0);
  for (const [node, pos] of col) {
    const s = seqs.get(node);
    if (s !== undefined && pos < s.length) scratch[node] = s[pos] + 1;
  }
  return String.fromCharCode(...scratch);
}

async function measure(name: string, h0: History, rm: DenseRateMatrix): Promise<void> {
  const params: TKF92Params = { sub: rm, indel: INDEL };
  const histories: History[] = [h0];
  await runMCMC(h0, {
    seed: 90210, numIterations: 200, params,
    moveWeights: { reattachMtm: 1, alignBranch: 1, branchSlide: 1, treeScale: 1 },
    reattachAttach: 'likelihood', reattachAttachBeta: 0.1,
    maxInternalSeqLenRatio: 2, bandWidth: Infinity, thinning: 1, burnIn: 0,
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    onSample: (h: History) => { histories.push(h); },
  } as any);

  let totalCols = 0, sumLossless = 0, sumResidues = 0, collisionCols = 0, maxNode = 0;
  for (const h of histories) for (const n of h.seqs.keys()) if (n > maxNode) maxNode = n;
  const scratch = new Uint8Array(maxNode + 2);
  for (const h of histories) {
    const msa = BuildMSA(h);
    const losslessSet = new Set<string>();
    const residuesSet = new Set<string>();
    for (const col of msa) {
      totalCols++;
      losslessSet.add(columnLeafKeyPacked(col as Map<number, number>, h.seqs, scratch));
      residuesSet.add(residuesOnlyKey(col as Map<number, number>, h.seqs, scratch));
    }
    sumLossless += losslessSet.size;
    sumResidues += residuesSet.size;
    // Per-history: columns that share a residues-only key but NOT a lossless key (= present-node-set
    // collisions Option 1 recomputes but Option 2 would dedup).
    collisionCols += losslessSet.size - residuesSet.size;
  }
  const extraPct = sumResidues > 0 ? (100 * (sumLossless - sumResidues) / sumResidues) : 0;
  const dedupRateLossless = totalCols > 0 ? (100 * (1 - sumLossless / totalCols)) : 0;
  const dedupRateResidues = totalCols > 0 ? (100 * (1 - sumResidues / totalCols)) : 0;
  console.log(`[${name}] histories=${histories.length} totalCols=${totalCols}`);
  console.log(`  distinct computes: Option1(lossless)=${sumLossless}  Option2(residues-only)=${sumResidues}`);
  console.log(`  dedup hit-rate:    Option1=${dedupRateLossless.toFixed(1)}%  Option2=${dedupRateResidues.toFixed(1)}%`);
  console.log(`  Option1 EXTRA computes vs Option2 = ${sumLossless - sumResidues} (${extraPct.toFixed(2)}% more peels); present-node-set collisions=${collisionCols}`);
}

(async () => {
  await measure('DNA-4  gapped', gappedDna(), dnaGtr());
  await measure('protein-6 gapped', gappedProt(), protGtr());
})();
