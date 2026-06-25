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
