/**
 * TS↔WASM parity for the cap-2 TKF-DP paired-column Felsenstein (`P_pair`).
 *
 * `ts/felsenstein-paired.ts:pairColumnLogProb` (mathjs reversible eigendecomp) is
 * the bit-identical reference; `ts/wasm/felsenstein-paired-wasm.ts` is the Rust
 * accelerator (nalgebra reversible eigendecomp).  Both diagonalise the SAME
 * reversible `Q_pair`, so they agree to ~1e-9 (not bit-identical — a ULP-level
 * shift, the established WASM-tier tolerance).  Same fixture as the DP-0 gate.
 */
import { parseTreeAndMSA, BuildMSA } from '../history';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { buildPairRateMatrix, pairColumnLogProb } from '../felsenstein-paired';
import { pairColumnLogProbWasm, pairWasmAvailable } from '../wasm/felsenstein-paired-wasm';
import { buildClusterContext } from '../cluster/cluster-likelihood';
import { ColumnNodes } from '../msa';

const dna: Alphabet = ['A', 'C', 'G', 'T'];
function reversibleDNA(pi: number[], rho: number[][]): DenseRateMatrix {
  const Q = new DenseRateMatrix(createDummyAlphabetMapping(dna), pi);
  for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) Q.setRate(i, j, rho[i][j] * pi[j]);
  Q.setNegativeDiagonal();
  return Q;
}
const zeros4 = () => Array.from({ length: 4 }, () => new Array(4).fill(0));

describe('felsenstein-paired TS↔WASM parity', () => {
  const Q1 = reversibleDNA([0.15, 0.30, 0.35, 0.20], [[0, 2.5, 0.6, 0.9], [2.5, 0, 1.1, 4.0], [0.6, 1.1, 0, 0.7], [0.9, 4.0, 0.7, 0]]);
  const Q2 = reversibleDNA([0.30, 0.20, 0.25, 0.25], [[0, 1.0, 3.0, 0.5], [1.0, 0, 0.8, 2.2], [3.0, 0.8, 0, 1.4], [0.5, 2.2, 1.4, 0]]);
  const L = 24;
  const seqs = new Map<string, string>([
    ['A', 'ACGTACGTACGTACGTACGTACGT'], ['B', 'ACGTACGTACGTACGAACGTACGT'],
    ['C', 'ACGTTCGTACGTACGTACCTACGT'], ['D', 'ACGTACGAACGTACGTACGTAGGT'],
    ['X', '*'.repeat(L)], ['Y', '*'.repeat(L)], ['Z', '*'.repeat(L)],
  ]);
  const history = parseTreeAndMSA('((A:0.2,B:0.3)X:0.15,(C:0.25,D:0.35)Y:0.2)Z;', seqs as never, dna).history;
  const root = history.nodeName.nameToNode.get('Z')!;
  const msa = BuildMSA(history);

  const Hnz = zeros4(); Hnz[0][1] = -1.5; Hnz[1][0] = -1.5; Hnz[2][3] = 0.8; Hnz[3][2] = 0.8;
  const cases: { name: string; H: number[][] }[] = [
    { name: 'H≡0 (factorable)', H: zeros4() },
    { name: 'H≠0 (coupled)', H: Hnz },
  ];

  for (const c of cases) {
    test(`${c.name}: WASM == TS to ~1e-9`, () => {
      if (!pairWasmAvailable()) {
        // eslint-disable-next-line no-console
        console.warn('WASM pair kernel unavailable — skipping parity (rebuild: npm run build:wasm)');
        return;
      }
      const Qpair = buildPairRateMatrix(Q1, Q2, c.H);
      for (const [i, j] of [[0, 5], [1, 7], [3, 11], [2, 2], [4, 19]]) {
        const ts = pairColumnLogProb(history, root, msa[i], msa[j], Qpair);
        const wasm = pairColumnLogProbWasm(history, root, msa[i], msa[j], Q1, Q2, c.H, 4);
        expect(wasm).not.toBeNull();
        expect(Number.isFinite(wasm!)).toBe(true);
        expect(Math.abs(wasm! - ts)).toBeLessThan(1e-9);
      }
    });
  }
});

/**
 * Regression for the PARTIAL-PRESENCE (gapped) pair: when a column's present-node
 * set EXCLUDES the chain root, the TS reference reads the joint profile at
 * `SubtreeRoot(ColumnNodes,…)`, not the nominal root.  The WASM wrapper previously
 * passed the global root, so the kernel read `F[root]` at a never-visited (absent)
 * node and returned the trivial `log Σ π = 0` — silently under-scoring (breaking the
 * H≡0 factorization, and under-pairing gapped columns in the DP-3 reassign sweep).
 *
 * The gapless fixture above never exercised this (every column present at all
 * leaves).  This bimodal fixture mirrors production: `buildClusterContext` roots at
 * the last `GetTreeNodes` node (here a leaf, C), which IS gapped in the A-only
 * columns, so those columns exclude the root and hit the SubtreeRoot path.
 */
describe('felsenstein-paired TS↔WASM parity on partial-presence (gapped) columns', () => {
  const bin: Alphabet = ['0', '1'];
  function rev2(pi: number[], rho: number): DenseRateMatrix {
    const Q = new DenseRateMatrix(createDummyAlphabetMapping(bin), pi);
    Q.setRate(0, 1, rho * pi[1]); Q.setRate(1, 0, rho * pi[0]); Q.setNegativeDiagonal();
    return Q;
  }
  const Q1 = rev2([0.7, 0.3], 1.2);
  const Q2 = rev2([0.3, 0.7], 2.5);
  // A=0101 vs B=01--,C=01-- → cols 2,3 are A-only (present at {A,P,R}, NOT the gapped leaves B/C).
  const history = parseTreeAndMSA('((A:0.30,B:0.30)P:0.20,C:0.30)R;',
    new Map([['A', '0101'], ['B', '01--'], ['C', '01--'], ['P', '****'], ['R', '****']]) as never, bin).history;
  const ctx = buildClusterContext(history);
  const msa = ctx.msa;
  const presKey = (col: typeof msa[number]): string => Array.from(ColumnNodes(col)).sort((a, b) => a - b).join(',');
  // Peel root: a node that ≥2 columns EXCLUDE (a shared present-set), to exercise the
  // partial-presence-vs-root path.  This is chosen from the MSA — NOT `ctx.root` — deliberately:
  // WASM==TS parity holds for ANY root (reversibility), and the PRODUCTION root is now the
  // resume-safe `canonicalRoot` (max node id), which for this all-'****'-internal fixture is an
  // always-present internal node ⇒ no column excludes it.  Partial-presence-vs-root needs a
  // gapped node as root (a leaf here; in real data an internal absent from an indel column), so
  // we pick one explicitly and pin the parity there.  ([[checkpoint-resume-safety-class]].)
  const allNodes = [...new Set<number>(msa.flatMap((c) => [...ColumnNodes(c)]))].sort((a, b) => a - b);
  const root = allNodes.find((r) => {
    const excl = msa.filter((c) => !ColumnNodes(c).has(r));
    return excl.length >= 2 && excl.every((c) => presKey(c) === presKey(excl[0]));
  }) ?? ctx.root;
  const fullCols = msa.filter((c) => ColumnNodes(c).has(root));
  const gapCols = msa.filter((c) => !ColumnNodes(c).has(root));

  const Hcases: { name: string; H: number[][] }[] = [
    { name: 'H≡0', H: [[0, 0], [0, 0]] },
    { name: 'H≠0', H: [[0.9, -0.6], [-0.6, 0.9]] },
  ];

  test('the fixture actually has a column whose present-set excludes the root', () => {
    expect(gapCols.length).toBeGreaterThanOrEqual(2);
    expect(fullCols.length).toBeGreaterThanOrEqual(2);
    // The gapped columns share a present-node set (pairable) that omits the root.
    expect(presKey(gapCols[0])).toBe(presKey(gapCols[1]));
    expect(ColumnNodes(gapCols[0]).has(root)).toBe(false);
  });

  for (const c of Hcases) {
    test(`${c.name}: WASM == TS on the gapped A-only pair (non-trivial, not log Σπ=0)`, () => {
      if (!pairWasmAvailable()) {
        // eslint-disable-next-line no-console
        console.warn('WASM pair kernel unavailable — skipping (rebuild: npm run build:wasm)');
        return;
      }
      const Qpair = buildPairRateMatrix(Q1, Q2, c.H);
      // Gapped pair (the regression) AND a full-presence pair (the control).
      const probes: [typeof msa[number], typeof msa[number]][] = [
        [gapCols[0], gapCols[1]], [fullCols[0], fullCols[1]],
      ];
      for (const [a, b] of probes) {
        const ts = pairColumnLogProb(history, root, a, b, Qpair);
        const wasm = pairColumnLogProbWasm(history, root, a, b, Q1, Q2, c.H, 2);
        expect(wasm).not.toBeNull();
        expect(Number.isFinite(wasm!)).toBe(true);
        expect(Math.abs(wasm! - ts)).toBeLessThan(1e-9);
      }
      // The old bug returned exactly 0 for the gapped pair; pin that it does NOT.
      const wasmGap = pairColumnLogProbWasm(history, root, gapCols[0], gapCols[1], Q1, Q2, c.H, 2)!;
      expect(Math.abs(wasmGap)).toBeGreaterThan(1e-6);
    });
  }

  // The Rust kernel only implements the SAME-presence joint pair Felsenstein.  A
  // CROSS-presence pair (a full column × an A-only column, different present sets)
  // MUST return null in BOTH orderings, so the caller routes it to the TS
  // `pairColumnLogProbPartial` (`\secref{tkfdp-pair-ctmc}` "Partial presence").  The
  // pre-fix check only iterated colI's residues — it caught full-first (full has a
  // node the A-only column lacks → null) but MISSED A-only-first (every A-only node
  // is also a full node, so no null fired and the kernel silently scored the pair
  // over the A-only subtree, DROPPING the full column's extra-node mass).  In the
  // TKF-DP reassign sweep that over-weighted cross pairs by exactly that mass
  // (+0.5653 nats on the bimodal fixture) and pinned the H≡0 CRP DB gate off zero.
  test('cross-presence pair returns null in BOTH orderings (routes to TS partial)', () => {
    if (!pairWasmAvailable()) {
      // eslint-disable-next-line no-console
      console.warn('WASM pair kernel unavailable — skipping (rebuild: npm run build:wasm)');
      return;
    }
    const full = fullCols[0], gap = gapCols[0];
    expect(presKey(full)).not.toBe(presKey(gap));    // genuinely cross-presence
    const H0 = [[0, 0], [0, 0]];
    expect(pairColumnLogProbWasm(history, root, full, gap, Q1, Q2, H0, 2)).toBeNull();   // colI ⊋ colJ
    expect(pairColumnLogProbWasm(history, root, gap, full, Q1, Q2, H0, 2)).toBeNull();   // colI ⊊ colJ (the missed case)
  });
});
