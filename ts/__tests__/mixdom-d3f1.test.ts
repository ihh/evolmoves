/**
 * The offline-converted MixDom d3f1 model (`ts/io/mixdom-d3f1.data.ts` via
 * `scripts/mixdom-d3f1-export.py`) + its loader (`ts/io/mixdom-d3f1.ts`) — validated END-TO-END via
 * the REAL amino-acid path: build a protein `History` whose leaf residues are the actual amino acids
 * (in EvolMoves/PAML alphabet) and confirm `mixdomForwardLogZ` with the loaded params reproduces the
 * JAX oracle gold.  This proves the npz→TS export, the ACDEF→PAML remap, and the loader's per-domain
 * Q construction are all correct (a transposed remap or wrong order would not match the gold).
 */
import * as fs from 'fs';
import * as path from 'path';
import { parseTreeAndMSA, BuildMSA, History } from '../history';
import { MSAColumn } from '../msa';
import { loadMixDomD3f1, MIXDOM_D3F1_ALPHABET } from '../io/mixdom-d3f1';
import { mixdomForwardLogZForColumns } from '../substmodels/mixdom';

const ORACLE = JSON.parse(fs.readFileSync(
  path.join(__dirname, '__data__', 'mixdom-oracle.json'), 'utf8'));

// The checkpoint's amino-acid order — the oracle's integer residues index INTO this order, so
// residue int r is the amino acid ACDEF_ORDER[r].
const ACDEF_ORDER = 'ACDEFGHIKLMNPQRSTVWY';
const GAP = -1;
const PAML = MIXDOM_D3F1_ALPHABET.split('');            // 'ARNDCQEGHILKMFPSTWYV'

/** Build a protein History from a fixture using REAL amino-acid letters (PAML alphabet). */
function historyFromFixture(fx: typeof ORACLE.fixtures[number]): History {
  const leafNames = new Set(Object.keys(fx.leaf_seqs));
  const rowMap = new Map<string, string>();
  for (const [name, seq] of Object.entries(fx.leaf_seqs)) {
    rowMap.set(name, (seq as number[]).map((r) => (r === GAP ? '-' : ACDEF_ORDER[r])).join(''));
  }
  for (const [name, pres] of Object.entries(fx.presence)) {
    if (leafNames.has(name)) continue;
    rowMap.set(name, (pres as number[]).map((p) => (p === 1 ? '*' : '-')).join(''));
  }
  return parseTreeAndMSA(fx.newick, rowMap as never, PAML).history;
}

/** Reorder BuildMSA columns into the oracle's input order, matching by per-leaf amino-acid letter. */
function columnsInOracleOrder(history: History, fx: typeof ORACLE.fixtures[number]): MSAColumn[] {
  const leaves = Object.keys(fx.leaf_seqs).sort();
  const node = (name: string) => history.nodeName.nameToNode.get(name)!;
  const colSig = (col: MSAColumn) => leaves.map((nm) => {
    const v = node(nm); return col.has(v) ? PAML[history.seqs.get(v)![col.get(v)!]] : '-';
  }).join('|');
  const inputSig = (j: number) => leaves.map((nm) => {
    const r = (fx.leaf_seqs[nm] as number[])[j]; return r === GAP ? '-' : ACDEF_ORDER[r];
  }).join('|');
  const built = BuildMSA(history);
  const byKey = new Map(built.map((c) => [colSig(c), c] as const));
  expect(byKey.size).toBe(built.length);
  return Array.from({ length: fx.L }, (_u, j) => {
    const c = byKey.get(inputSig(j)); expect(c).toBeDefined(); return c!;
  });
}

describe('MixDom d3f1 offline-converted model + loader (real-AA path)', () => {
  const params = loadMixDomD3f1();

  test('loads 3 domains in PAML order with kappa_main ~ 0.9409', () => {
    expect(MIXDOM_D3F1_ALPHABET).toBe('ARNDCQEGHILKMFPSTWYV');
    expect(params.domains.length).toBe(3);
    expect(params.kappaMain).toBeCloseTo(0.940892, 5);
    expect(params.domDist.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 9);
  });

  for (const fx of ORACLE.fixtures) {
    test(`${fx.name}: loaded params reproduce JAX gold via real amino acids`, () => {
      const history = historyFromFixture(fx);
      const z = mixdomForwardLogZForColumns(columnsInOracleOrder(history, fx), history, params);
      expect(Math.abs(z - fx.gold_log_Z_forward)).toBeLessThan(1e-8);
    });
  }
});
