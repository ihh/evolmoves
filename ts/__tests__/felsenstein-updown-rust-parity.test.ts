/**
 * Phase 0b (rust-port §5 P1 / incremental-subst-clv §8b): the Rust/WASM up-down sweep
 * (`felsenstein_batch_updown` → `felsensteinBatchUpDown`) must reproduce the TS probspace sweep
 * (`insideProbspace` + `outsideProbspaceRestAtP` in `reattach-peel-probspace.ts`) that
 * `contentKeyedWholeTreePeel` runs today — per column, per node, BOTH directional messages
 * (`down` = inside CLV, `restAtP` = outside), in log space, to ~1e-9.
 *
 * This is the AUTHORITATIVE gate for the Rust outside pass: it pins the Rust messages against the
 * validated TS sweep (the message convention is the reversible-model directional peel, tailored to the
 * midpoint-PSWM reconstruction — pinned here rather than via a textbook inside-outside identity).
 * Requires the WASM kernel (rebuild via `npm run build:wasm` after any rust/src change).
 */
import { parseTreeAndMSA, History, BuildMSA } from '../history';
import { ColumnResidues, ColumnNodes } from '../msa';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { DenseRateMatrix } from '../submat';
import { makeBranchKey, parseBranch, GetTreeNodes, Node, BranchKey } from '../tree';
import { precomputeFelsensteinParams } from '../felsenstein';
import { insideProbspace, outsideProbspaceRestAtP, scaledVecToLog } from '../reattach-peel-probspace';
import { felsensteinBatchUpDown, wasmAvailable, setRustUpDownDisabled } from '../wasm/felsenstein-wasm';
import { contentKeyedWholeTreePeel } from '../reattach-marginal';
import { Real } from '../mathutil';

function dnaGtr(): DenseRateMatrix {
  const m = new DenseRateMatrix(createDummyAlphabetMapping(['A', 'C', 'G', 'T']));
  // A mildly non-uniform reversible GTR (detailed balance w.r.t. uniform π via symmetric rates).
  const r: [number, number, number][] = [
    [0, 1, 0.30], [0, 2, 0.50], [0, 3, 0.20],
    [1, 2, 0.25], [1, 3, 0.45], [2, 3, 0.35],
  ];
  for (const [i, j, v] of r) { m.setRate(i, j, v); m.setRate(j, i, v); }
  m.setNegativeDiagonal();
  return m;
}

const protAlpha: Alphabet = 'ACDEFGHIKLMNPQRSTVWY'.split('');
function protGtr(): DenseRateMatrix {
  const m = new DenseRateMatrix(createDummyAlphabetMapping(protAlpha));
  // Symmetric random-ish exchangeabilities (reversible w.r.t. uniform π) — exercises A=20, bs=A+... .
  for (let i = 0; i < 20; i++) for (let j = i + 1; j < 20; j++) {
    const v = 0.02 + ((i * 31 + j * 17) % 50) / 100;
    m.setRate(i, j, v); m.setRate(j, i, v);
  }
  m.setNegativeDiagonal();
  return m;
}

function gappedDnaLeavesOnly(): History {
  return parseTreeAndMSA('((A:0.9,B:1.1)P:0.8,(C:0.7,D:1.0)Q:0.6)R;', new Map([
    ['A', 'ACG-TA'], ['B', 'A-GTTA'], ['C', 'ACGT-A'], ['D', '-CGTAA'],
  ]), ['A', 'C', 'G', 'T']).history;
}
function gappedProtLeavesOnly(): History {
  return parseTreeAndMSA('((A:0.8,B:1.0)P:0.7,(C:0.6,D:0.9)Q:0.5)R;', new Map([
    ['A', 'MKV-LST'], ['B', 'M-VALST'], ['C', 'MKVAL-T'], ['D', '-KVALST'],
  ]), protAlpha).history;
}

/** The TS sweep as `contentKeyedWholeTreePeel` runs it: per column, per node, down + restAtP (log). */
function tsSweep(history: History, rateMatrix: DenseRateMatrix) {
  let root = 0; for (const v of GetTreeNodes(history.tree)) if (v > root) root = v;
  const prefels = precomputeFelsensteinParams(rateMatrix, history.branchLength, history.tree, root);
  const A = prefels.maxSymIndex;      // = getSize() - 1
  const bs = prefels.blockSize;
  const logExpMap = new Map<BranchKey, number[][][]>();
  for (const [p, kids] of prefels.parentToChildrenMap) for (const c of kids) {
    const bk = makeBranchKey(p, c);
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    logExpMap.set(bk, (prefels.branchMatrixLogExponentials.get(bk) as any).map((mm: any) => mm.toArray() as number[][]));
  }
  const cols = BuildMSA(history);
  const perColumn: Array<{ down: Map<Node, Real[]>; rest: Map<Node, Real[]> }> = [];
  for (const col of cols) {
    const res = ColumnResidues(col, history.seqs);
    const { down, probExpMap } = insideProbspace(prefels, col, res, logExpMap, A, bs);
    const restAtP = outsideProbspaceRestAtP(down, prefels, probExpMap, logExpMap, root, A, bs, undefined);
    const dMap = new Map<Node, Real[]>(), rMap = new Map<Node, Real[]>();
    for (const v of prefels.postorderNodes) {
      dMap.set(v, scaledVecToLog(down.get(v), A));
      rMap.set(v, scaledVecToLog(restAtP.get(v), A));
    }
    perColumn.push({ down: dMap, rest: rMap });
  }
  return { root, prefels, A, cols, perColumn };
}

const CASES: Array<{ name: string; hist: () => History; rm: () => DenseRateMatrix }> = [
  { name: 'gapped DNA (leaves-only)', hist: gappedDnaLeavesOnly, rm: dnaGtr },
  { name: 'gapped protein (leaves-only)', hist: gappedProtLeavesOnly, rm: protGtr },
];

describe('Phase 0b — Rust up-down sweep == TS insideProbspace/outsideProbspaceRestAtP', () => {
  if (!wasmAvailable()) {
    test.skip('WASM unavailable — build with `npm run build:wasm` to run this parity gate', () => {});
    return;
  }
  for (const cse of CASES) {
    test(`${cse.name}: down + restAtP per column per node match to ~1e-9`, () => {
      const history = cse.hist();
      const rm = cse.rm();
      const { root, prefels, A, cols, perColumn } = tsSweep(history, rm);
      const alphabetSize = A + 1;
      const nNodes = prefels.maxNode + 1;

      // Rust sweep over the SAME columns (nodes + residues extracted as the shim expects).
      const columns = cols.map((col) => ({
        nodes: Array.from(ColumnNodes(col)),
        residues: Array.from(ColumnResidues(col, history.seqs).entries()) as Array<[Node, number]>,
      }));
      const rust = felsensteinBatchUpDown(prefels, rm, root, columns);
      expect(rust).not.toBeNull();
      expect(rust!.nNodes).toBe(nNodes);
      expect(rust!.A).toBe(alphabetSize);
      expect(rust!.nCols).toBe(cols.length);

      let maxDown = 0, maxRest = 0;
      const cmp = (want: Real, got: Real, tag: string) => {
        if (want === -Infinity) { expect(got).toBe(-Infinity); return 0; }
        expect(Number.isNaN(got)).toBe(false);
        return Math.abs(want - got);
      };
      for (let c = 0; c < cols.length; c++) {
        const { down, rest } = perColumn[c];
        for (const v of prefels.postorderNodes) {
          const tsD = down.get(v)!, tsR = rest.get(v)!;
          const base = c * nNodes * alphabetSize + v * alphabetSize;
          const sIdx = c * nNodes + v;   // per-node scale index
          // INC-O3b-2: the Rust batch export now emits rescaled prob + per-node scale; reconstruct the
          // log message ln(prob)+scale to compare against the TS log sweep (tolerance gate, Math.log OK).
          const toLog = (prob: number, scale: number) => (prob > 0 ? Math.log(prob) + scale : -Infinity);
          for (let s = 0; s < alphabetSize; s++) {
            maxDown = Math.max(maxDown, cmp(tsD[s], toLog(rust!.downProbFlat[base + s], rust!.downScaleFlat[sIdx]), `down c${c} v${v} s${s}`));
            // restAtP at the root is never read (root is never an edge child); the TS map has no
            // root entry ⇒ scaledVecToLog(undefined) = 0, and the Rust root restAtP is neutral (prob 0, scale 0).
            maxRest = Math.max(maxRest, cmp(tsR[s], toLog(rust!.restProbFlat[base + s], rust!.restScaleFlat[sIdx]), `rest c${c} v${v} s${s}`));
          }
        }
      }
      // eslint-disable-next-line no-console
      console.log(`[updown-rust-parity ${cse.name}] maxDown=${maxDown.toExponential(2)} maxRest=${maxRest.toExponential(2)}`);
      expect(maxDown).toBeLessThan(1e-9);
      expect(maxRest).toBeLessThan(1e-9);
    });
  }
});

// A/B on the actual consumer: contentKeyedWholeTreePeel (BMTR whole-tree peel) must give byte-identical
// per-edge messages with the Rust sweep ON vs OFF — this gates the TS-fallback path (Object.is, not just
// ~1e-9) and exercises the setRustUpDownDisabled toggle.
describe('Phase 0b — contentKeyedWholeTreePeel Rust sweep ON == OFF (byte-identical fallback)', () => {
  if (!wasmAvailable()) {
    test.skip('WASM unavailable', () => {});
    return;
  }
  for (const cse of CASES) {
    test(`${cse.name}: forEdge lSide/nSide Object.is-identical rust ON vs OFF`, () => {
      const history = cse.hist();
      const rm = cse.rm();
      const edges = [...history.tree].map((bk) => parseBranch(bk));

      setRustUpDownDisabled(false);
      const wRust = contentKeyedWholeTreePeel(history, rm);
      const rust = edges.map(([l, n]) => wRust.forEdge(l, n).byContent);

      setRustUpDownDisabled(true);
      const wTs = contentKeyedWholeTreePeel(history, rm);
      const ts = edges.map(([l, n]) => wTs.forEdge(l, n).byContent);
      setRustUpDownDisabled(false);

      let checks = 0;
      for (let e = 0; e < edges.length; e++) {
        const a = rust[e], b = ts[e];
        expect([...a.keys()].sort()).toEqual([...b.keys()].sort());
        for (const [k, av] of a) {
          const bv = b.get(k)!;
          // INC-O3b-2: lSide/nSide are ScaledVec now — the consumer (pullUpScaledVec) uses prob and
          // logScale SEPARATELY, so ON==OFF requires BOTH individually byte-identical (not just their log-sum).
          for (let s = 0; s < av.lSide.prob.length; s++) {
            expect(Object.is(av.lSide.prob[s], bv.lSide.prob[s])).toBe(true);
            expect(Object.is(av.nSide.prob[s], bv.nSide.prob[s])).toBe(true);
            checks++;
          }
          expect(Object.is(av.lSide.logScale, bv.lSide.logScale)).toBe(true);
          expect(Object.is(av.nSide.logScale, bv.nSide.logScale)).toBe(true);
        }
      }
      expect(checks).toBeGreaterThan(20);
    });
  }
});
