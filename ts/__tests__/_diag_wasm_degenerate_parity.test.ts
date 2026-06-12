/**
 * Three-tier parity for IUPAC degenerate leaf observations: the WASM
 * Felsenstein kernel (now table-driven via `buildObservationMap`) must agree
 * with the TS reference on a history containing degenerate residues — both for
 * the root profile (proposal path, `felsenstein_batch_columns_log_profile`) and
 * the column likelihood (`felsenstein_batch_columns_log_prob`).  Before the
 * table kernel the WASM path expanded a leaf index by computed block
 * replication and trapped (`unreachable`) on a degenerate index ≥ baseSize.
 *
 * `_diag_` prefix ⇒ runs in the fast suite (WASM-on).
 */
import * as fs from 'fs';
import { parseStockholm } from '../history';
import { GetTreeNodes } from '../tree';
import { extendedObservedAlphabet, decodeResidue } from '../iupac';
import { denseRateMatrixFromJSON } from '../submat';
import { logHistoryRootPSWM } from '../felsenstein';
import { makeTKFLogLikelihood } from '../mcmc';
import { setForceTsFallback, wasmAvailable } from '../wasm/felsenstein-wasm';

const lg = JSON.parse(fs.readFileSync('ts/__tests__/__data__/lg.json', 'utf-8'));
const sub = denseRateMatrixFromJSON(lg);
const base: string[] = lg.alphabet.split('');
const ext = extendedObservedAlphabet(base);
const decode = (c: string) => decodeResidue(c, ext, 'lenient');

// 3-leaf protein alignment with degenerate codes X (any), B ({D,N}), Z ({E,Q})
// in the leaf rows; both internal nodes carry '*' placeholder rows.
const STK = [
  '# STOCKHOLM 1.0',
  '#=GF NH (s1:0.4,(s2:0.4,s3:0.4)anc:0.3)root;',
  's1   MKVLXAB',
  's2   MKVLDAN',
  's3   MKVLZAD',
  'anc  *******',
  'root *******',
  '//',
  '',
].join('\n');

function buildHistory() {
  const { history } = parseStockholm(STK, ext.alphabet, '-', decode);
  return history;
}

function rootOf(h: ReturnType<typeof buildHistory>): number {
  return Math.max(...GetTreeNodes(h.tree));
}

const TOL = 1e-9;

describe('WASM ↔ TS parity on IUPAC degenerate leaves', () => {
  afterEach(() => setForceTsFallback(false));

  it('has degenerate residues in the fixture (sanity)', () => {
    const h = buildHistory();
    let degen = 0;
    for (const seq of h.seqs.values()) for (const s of seq) if (s >= ext.baseSize) degen++;
    expect(degen).toBeGreaterThan(0);
  });

  it('root PSWM (proposal path) matches between WASM and TS', () => {
    if (!wasmAvailable()) return;                       // TS-only env: nothing to compare
    const h = buildHistory();
    const root = rootOf(h);
    setForceTsFallback(false);
    const wasmProf = logHistoryRootPSWM(h, root, sub);
    setForceTsFallback(true);
    const tsProf = logHistoryRootPSWM(h, root, sub);
    expect(wasmProf.length).toBe(tsProf.length);
    for (let c = 0; c < wasmProf.length; c++) {
      for (let s = 0; s < wasmProf[c].length; s++) {
        const a = wasmProf[c][s], b = tsProf[c][s];
        if (a === -Infinity && b === -Infinity) continue;
        expect(Math.abs(a - b)).toBeLessThan(TOL);
      }
    }
  });

  it('full target log-likelihood matches between WASM and TS', async () => {
    if (!wasmAvailable()) return;
    const h = buildHistory();
    const ll = makeTKFLogLikelihood({ sub, indel: { lambda: 0.02, mu: 0.022, r: 0.5 } });
    setForceTsFallback(false);
    const wasmLL = await ll(h);
    setForceTsFallback(true);
    const tsLL = await ll(h);
    expect(Number.isFinite(wasmLL)).toBe(true);
    expect(Math.abs(wasmLL - tsLL)).toBeLessThan(1e-7);
  });
});
