/**
 * DIAGNOSTIC (task #36): systematically isolate the reattachMtm residual to the exact logHistoryRootPSWM
 * cell. Hooks AlignNodes (via __ALIGN_PSWM_DBG) over a reattachMtm chain and compares seqm/seqx (TS
 * logHistoryRootPSWM) against the engine's log_history_root_pswm on the ACTUAL transient midpoint history,
 * cell-by-cell. Reports the max cell Δ + dumps the divergent history for descent into the peel.
 */
import { getWasmModuleSync } from '../wasm/wasm-loader';
import { parseTreeAndMSA, History } from '../history';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping } from '../sequence';
import { runMCMC } from '../mcmc-runner';
import { __ALIGN_PSWM_DBG } from '../mcmc';
import { precomputeFelsensteinParams, logHistoryRootPSWM } from '../felsenstein';
import { wasmAvailable } from '../wasm/felsenstein-wasm';
import { getBackend, setBackend } from '../backend-policy';
import { parseBranch, makeBranchKey, Node } from '../tree';
import type { Real } from '../mathutil';
import type { TKF92Params } from '../tkf';

const INDEL = { lambda: 0.03, mu: 0.035, r: 0.4 };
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
function serializeHistory(h: History): string {
  const edges: number[][] = []; const branchLength: [number, number, number][] = [];
  const pairwise: { lo: number; hi: number; pairs: number[][] }[] = [];
  for (const bk of h.tree) {
    const [lo, hi] = parseBranch(bk); edges.push([lo, hi]); branchLength.push([lo, hi, h.branchLength.get(bk)!]);
    const al = h.pairwise.get(lo, hi); pairwise.push({ lo, hi, pairs: al ? al.getPairs().map(([x, y]) => [x, y]) : [] });
  }
  const seqLen: [number, number][] = []; for (const [n, l] of h.seqLen) seqLen.push([n, l]);
  const seqs: [number, number[]][] = []; for (const [n, s] of h.seqs) seqs.push([n, [...s]]);
  return JSON.stringify({ edges, branch_length: branchLength, seq_len: seqLen, seqs, pairwise });
}
function qFlatAndPi(m: DenseRateMatrix): { q: Float64Array; pi: Float64Array } {
  const A = m.getSize(); const arr = m.getMatrix().toArray() as number[][]; const q = new Float64Array(A * A);
  for (let i = 0; i < A; i++) for (let j = 0; j < A; j++) q[i * A + j] = arr[i][j];
  return { q, pi: Float64Array.from(m.getEqmProbs()) };
}
const dd = (a: number, b: number) => (Number.isFinite(a) && Number.isFinite(b) ? Math.abs(a - b) : (a === b || (!Number.isFinite(a) && !Number.isFinite(b)) ? 0 : Infinity));

const mod = getWasmModuleSync() as unknown as {
  engine_log_history_root_pswm_dbg?: (j: string, root: number, q: Float64Array, pi: Float64Array) => string;
  engine_felsenstein_params_dbg?: (j: string, root: number, q: Float64Array, pi: Float64Array) => string;
} | null;

describe('DIAG — logHistoryRootPSWM cell-by-cell isolation over a reattachMtm chain', () => {
  if (!mod?.engine_log_history_root_pswm_dbg) { test.skip('WASM engine_log_history_root_pswm unavailable — rebuild', () => {}); return; }
  const cases = [{ name: 'DNA-4', hist: gappedDna, rm: dnaGtr }, { name: 'protein-6', hist: gappedProt, rm: protGtr }];
  for (const cse of cases) {
    test(`${cse.name}: seqm/seqx PSWM cells match the engine`, async () => {
      const rm = cse.rm();
      const params: TKF92Params = { sub: rm, indel: INDEL };
      const { q, pi } = qFlatAndPi(rm);
      let maxD = 0, calls = 0, which = '', dumpJson = '', dumpNode = -1;
      let dumpHm: History | null = null;
      const cmpProfile = (h: History, node: Node, seq: Real[][], tag: string) => {
        const eng = JSON.parse(mod.engine_log_history_root_pswm_dbg!(serializeHistory(h), node, q, pi)) as number[][];
        if (!Array.isArray(eng) || eng.length !== seq.length) { if (Infinity > maxD) { maxD = Infinity; which = `${tag} shape ts=${seq.length} eng=${eng.length}`; } return; }
        for (let i = 0; i < seq.length; i++) for (let k = 0; k < seq[i].length; k++) {
          const d = dd(seq[i][k], eng[i]?.[k] ?? NaN);
          if (d > maxD) { maxD = d; which = `${tag} node=${node} cell[${i}][${k}] TS=${seq[i][k]} eng=${eng[i]?.[k]}`; dumpJson = serializeHistory(h); dumpNode = node; dumpHm = h; }
        }
      };
      __ALIGN_PSWM_DBG.on = true;
      __ALIGN_PSWM_DBG.onSeqm = (hm, m, seqm, hx, x, seqx) => { calls++; cmpProfile(hm, m, seqm, 'seqm'); cmpProfile(hx, x, seqx, 'seqx'); };
      try {
        await runMCMC(cse.hist(), {
          seed: 90210, numIterations: 120, params,
          moveWeights: { reattachMtm: 1 }, reattachAttach: 'uniform', maxInternalSeqLenRatio: 2,
          bandWidth: Infinity, thinning: 1, burnIn: 0, logScaleBound: 0.1, skipSampledHistoriesStorage: true,
          // eslint-disable-next-line @typescript-eslint/no-explicit-any
        } as any);
      } finally { __ALIGN_PSWM_DBG.on = false; __ALIGN_PSWM_DBG.onSeqm = undefined; }
      // eslint-disable-next-line no-console
      console.log(`[pswm ${cse.name}] alignNodesCalls=${calls} maxCellΔ=${maxD.toExponential(2)} @ ${which}`);
      if (maxD > 0 && dumpHm) {
        const hm = dumpHm as History;
        // Compare build_felsenstein_params (engine) vs precomputeFelsensteinParams (TS) on the divergent hm.
        const tsP = precomputeFelsensteinParams(rm, hm.branchLength, hm.tree, dumpNode);
        const engP = JSON.parse(mod.engine_felsenstein_params_dbg!(serializeHistory(hm), dumpNode, q, pi)) as { postorder: number[]; children: [number, number[]][]; logbranch: [number, number[]][] };
        // postorder
        const tsPost = tsP.postorderNodes.join(',');
        const engPost = engP.postorder.join(',');
        // eslint-disable-next-line no-console
        console.log(`[pswm ${cse.name}] postorder TS=[${tsPost}] eng=[${engPost}] ${tsPost === engPost ? 'MATCH' : 'DIFFER'}`);
        // children per node
        for (const [n, kids] of engP.children) {
          const tsKids = (tsP.parentToChildrenMap.get(n) ?? []).join(',');
          const engKids = kids.join(',');
          if (tsKids !== engKids) { /* eslint-disable-next-line no-console */ console.log(`[pswm ${cse.name}] children[${n}] TS=[${tsKids}] eng=[${engKids}] DIFFER`); }
        }
        // log-branch matrices per child
        let maxLbmD = 0, lbmWhere = '';
        for (const [child, flat] of engP.logbranch) {
          const parent = [...(tsP.parentToChildrenMap.entries())].find(([, kids]) => kids.includes(child))?.[0];
          if (parent === undefined) continue;
          const tsMat = tsP.branchMatrixLogExponentials.get(makeBranchKey(parent, child));
          if (!tsMat) continue;
          const tsFlat = (tsMat[0].toArray() as number[][]).flat();
          for (let i = 0; i < flat.length; i++) { const d = dd(tsFlat[i], flat[i]); if (d > maxLbmD) { maxLbmD = d; lbmWhere = `child=${child} idx=${i} TS=${tsFlat[i]} eng=${flat[i]}`; } }
        }
        // eslint-disable-next-line no-console
        console.log(`[pswm ${cse.name}] logbranch maxΔ=${maxLbmD.toExponential(2)} @ ${lbmWhere}`);
        // Is the LIVE logHistoryRootPSWM probspace (==engine, shim) or log-space (ColumnLogProfile)?
        const engProf = JSON.parse(mod.engine_log_history_root_pswm_dbg!(serializeHistory(hm), dumpNode, q, pi)) as number[][];
        const liveProf = logHistoryRootPSWM(hm, dumpNode, rm);              // current backend (default wasm/shim)
        const prevB = getBackend(); setBackend('ts');
        const tsLogProf = logHistoryRootPSWM(hm, dumpNode, rm);            // FORCE pure-TS log-space ColumnLogProfile
        setBackend(prevB);
        const diffProf = (a: number[][], b: number[][]) => { let m = 0; for (let i = 0; i < a.length; i++) for (let k = 0; k < a[i].length; k++) m = Math.max(m, dd(a[i][k], b[i]?.[k] ?? NaN)); return m; };
        // eslint-disable-next-line no-console
        console.log(`[pswm ${cse.name}] wasmAvail=${wasmAvailable()} backend=${prevB} | live-vs-eng=${diffProf(liveProf, engProf).toExponential(2)} tsLog-vs-eng=${diffProf(tsLogProf, engProf).toExponential(2)} live-vs-tsLog=${diffProf(liveProf, tsLogProf).toExponential(2)}`);
        // eslint-disable-next-line no-console
        console.log(`[pswm ${cse.name}] DIVERGENT h_m node=${dumpNode}: ${dumpJson}`);
      }
      expect(calls).toBeGreaterThan(0);
    });
  }
});
