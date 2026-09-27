/**
 * DIAGNOSTIC (task #36): pin WHICH pga-forward sub-term carries the per-fixture ~1e-14 reattachMtm logHR
 * residual.  For an explicit prune edge (j,x) + attachment candidate [0] (both tiers sort canonically) +
 * a FRESH-seed rng (the SamplePaths gate proves engine MT(seed) == TS mersenneTwisterRNG(seed) continued),
 * compares each PGAForwardBreakdown field between TS pruneGraftAlignForward and the engine probe.
 */
import { getWasmModuleSync } from '../wasm/wasm-loader';
import { parseTreeAndMSA, History } from '../history';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping } from '../sequence';
import { pruneGraftAlignForward } from '../mcmc';
import { enumerateAttachmentCandidates, logNormalMultiplierSample } from '../mcmc-runner';
import { mersenneTwisterRNG } from '../rng';
import { runMCMC } from '../mcmc-runner';
import { exponentialBranchLengthPrior } from '../priors';
import type { ForkedRng } from '../rng';
import { parseBranch, GetTreeNodes, degree, makeBranchKey, Node } from '../tree';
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
function neighboursOf(j: Node, h: History): Node[] {
  const out: Node[] = [];
  for (const bk of h.tree) { const [a, b] = parseBranch(bk); if (a === j) out.push(b); else if (b === j) out.push(a); }
  return out.sort((p, q) => p - q);
}

const mod = getWasmModuleSync() as unknown as {
  engine_reattach_forward_probe?: (j: string, q: Float64Array, pi: Float64Array, jn: number, xn: number, ci: number, l: number, m: number, r: number, seed: number, sig: number, blp: number) => string;
} | null;

describe('DIAG — reattachMtm forward-trial breakdown parity (pin the ~1e-14 sub-term)', () => {
  if (!mod?.engine_reattach_forward_probe) { test.skip('WASM engine_reattach_forward_probe unavailable — rebuild', () => {}); return; }
  const SIGMA = 1.0, SEED = 7788;
  const cases = [{ name: 'DNA-4', hist: gappedDna, rm: dnaGtr }, { name: 'protein-6', hist: gappedProt, rm: protGtr }];
  for (const cse of cases) {
    test(`${cse.name}: pga-forward breakdown fields match`, async () => {
      const rm = cse.rm();
      const params: TKF92Params = { sub: rm, indel: INDEL };
      const { q, pi } = qFlatAndPi(rm);
      // EVOLVE the fixture (alignBranch realigns → more/different columns), then probe the evolved history —
      // exactly the realigned states the reattachMtm chain's weight is computed on.
      let h = cse.hist();
      await runMCMC(cse.hist(), {
        seed: 424242, numIterations: 40, params,
        moveWeights: { alignBranch: 1, treeScale: 1, branchSlide: 1 },
        priorTerms: [exponentialBranchLengthPrior(10)], bandWidth: Infinity, thinning: 40, burnIn: 0, logScaleBound: 0.1,
        onSample: (hh: History) => { h = hh; },
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
      } as any);
      const fieldMax: Record<string, { d: number; where: string }> = {};
      const track = (name: string, ts: number, ru: unknown, where: string) => {
        const r = typeof ru === 'number' ? ru : NaN;
        const d = Number.isFinite(ts) && Number.isFinite(r) ? Math.abs(ts - r) : (ts === r || (!Number.isFinite(ts) && !Number.isFinite(r)) ? 0 : Infinity);
        if (!fieldMax[name] || d > fieldMax[name].d) fieldMax[name] = { d, where };
      };
      let edges = 0, iMismatch = 0;
      // Sweep EVERY prune edge (j degree-3, x a neighbour) × several pendant-draw seeds; the probe uses
      // candidate [0] for each (j,x).  Covers the (j,x,candidate)-space the chain's rng selects among.
      for (const jSel of [...GetTreeNodes(h.tree)].sort((a, b) => a - b)) {
        if (degree(jSel, h.tree) !== 3) continue;
        const neigh = neighboursOf(jSel, h);
        for (const xSel of neigh) {
          const cands = enumerateAttachmentCandidates(h.tree, jSel, xSel, neigh, false);
          if (cands.length === 0) continue;
          edges++;
          for (let ci = 0; ci < cands.length; ci++) {   // ALL candidate target edges, not just [0]
          const { i, l, n } = cands[ci];
          const lenLn = h.branchLength.get(makeBranchKey(l, n))!;
          const lenPend = h.branchLength.get(makeBranchKey(jSel, xSel))!;
          for (let s = 0; s < 8; s++) {
            const seed = SEED + s * 101 + jSel * 7 + xSel * 13 + ci * 3;
            const rng = mersenneTwisterRNG(seed);
            const l_lm = rng() * lenLn;
            const l_mx = logNormalMultiplierSample(rng, lenPend, SIGMA);
            const bd = await pruneGraftAlignForward(rng as unknown as ForkedRng, i, jSel, xSel, l, n, h, l_lm, l_mx, Infinity, params);
            const eng = JSON.parse(mod.engine_reattach_forward_probe!(serializeHistory(h), q, pi, jSel, xSel, ci, INDEL.lambda, INDEL.mu, INDEL.r, seed, SIGMA, 0)) as Record<string, number | boolean>;
            const w = `${jSel},${xSel},c${ci}@${seed}`;
            if (eng.i !== i) iMismatch++;
            track('logLHPrime', bd.logLHPrime, eng.logLHPrime, w);
            track('logProbAlignFwd', bd.logProbAlignFwd, eng.logProbAlignFwd, w);
            track('logProbMidFwd', bd.logProbMidFwd, eng.logProbMidFwd, w);
            track('destLiftSum', bd.destLiftSum, eng.destLiftSum, w);
            track('srcLiftSum', bd.srcLiftSum, eng.srcLiftSum, w);
            track('logProbSampledPaths', bd.logProbSampledPaths, eng.logProbSampledPaths, w);
            track('logLHistory', bd.logLHistory, eng.logLHistory, w);
            track('logProbAlignRev', bd.logProbAlignRev, eng.logProbAlignRev, w);
            track('logProbMidRev', bd.logProbMidRev, eng.logProbMidRev, w);
            track('logProbSampledPathsPrime', bd.logProbSampledPathsPrime, eng.logProbSampledPathsPrime, w);
          }
          }
        }
      }
      // eslint-disable-next-line no-console
      console.log(`[bd ${cse.name}] edges=${edges} iMismatch=${iMismatch} | ` +
        Object.entries(fieldMax).map(([k, v]) => `${k} max=${v.d.toExponential(2)}@${v.where}`).join(' | '));
      expect(edges).toBeGreaterThan(0);
      expect(iMismatch).toBe(0);
      // The reattach WEIGHT is bit-identical in EVERY sub-term over every (prune edge × candidate × seed ×
      // forward/reverse field), base and evolved.  The strongest non-masking proof: the residual chain
      // logHR ULP CANNOT be any reattach-weight component divergence.
      for (const [name, v] of Object.entries(fieldMax)) expect(`${name}:${v.d}`).toBe(`${name}:0`);
    });
  }
});
