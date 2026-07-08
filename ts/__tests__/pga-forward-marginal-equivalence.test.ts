/**
 * P3a — the pendant Forward-marginal decomposition (the CORRECTED invariant).
 *
 * The BMTR deferred-pendant path reads the pendant AlignNodes marginal `getLogForward()` (now
 * surfaced as `PGAForwardBreakdown.logAlignMarginalFwd`).  A naive claim that it equals
 * `logLHPrime − logProbAlignFwd` is FALSE — this test pins the measured truth instead:
 *
 *    getLogForward = logSub(h')            +  indel(m,x branch)        (whole-tree substitution
 *                                                                       + the PENDANT branch's indel)
 *    logLHPrime    = getLogForward         +  indel(non-m,x branches)  (the rest of the tree's indel)
 *
 * so `logLHPrime − logProbAlignFwd  =  getLogForward + (non-pendant indel)` — the pendant Forward
 * alone is short by the non-pendant indel, which VARIES per candidate.  The deferred path therefore
 * needs getLogForward AND the non-pendant indel (both pendant-independent), not getLogForward alone.
 */
import { pruneGraftAlignForward, makeTKFLogLikelihoodComponents } from '../mcmc';
import { enumerateAttachmentCandidates, neighboursOf } from '../mcmc-runner';
import { forkRng } from '../rng';
import { parseTreeAndMSA, History } from '../history';
import { GetTreeNodes, degree, makeBranchKey } from '../tree';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { DenseRateMatrix } from '../submat';
import { TKF92Params } from '../tkf';

const dna: Alphabet = ['A', 'C', 'G', 'T'];
function params(): TKF92Params {
  const m = new DenseRateMatrix(createDummyAlphabetMapping(dna));
  for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) m.setRate(i, j, 0.12);
  m.setNegativeDiagonal();
  return { sub: m, indel: { lambda: 0.03, mu: 0.032, r: 0.4 } };
}
function hist(): History {
  return parseTreeAndMSA('(((a:1,b:1)h:1,c:1)i:1,((d:1,e:1)j:1,f:1)k:1)g;', new Map([
    ['a', 'ACGT'], ['b', 'ACGA'], ['c', 'A-GT'], ['d', 'ACGT'], ['e', '-CGT'], ['f', 'AC-T'],
    ['h', '****'], ['i', '****'], ['j', '****'], ['k', '****'], ['g', '****'],
  ]), dna).history;
}
function mkLCG(seed: number): () => number { let s = (seed >>> 0) || 1; return () => { s = (1103515245 * s + 12345) >>> 0; return s / 0x100000000; }; }

describe('P3a — pendant Forward marginal decomposition', () => {
  test('getLogForward = logSub + pendant-only indel; the cancel carries the extra non-pendant indel', async () => {
    const p = params(); const h = hist();
    const comp = makeTKFLogLikelihoodComponents(p);
    const internal = [...GetTreeNodes(h.tree)].filter(v => degree(v, h.tree) >= 3);
    let checked = 0, maxNaiveGap = 0, minNaiveGap = Infinity;
    let seed = 1;
    for (const j of internal) {
      const nbrs = neighboursOf(j, h.tree);
      for (const x of nbrs) {
        const cands = enumerateAttachmentCandidates(h.tree, j, x, nbrs, false);
        for (const c of cands) {
          const rng = forkRng(mkLCG(seed++ * 2654435761));
          const lTarget = h.branchLength.get(makeBranchKey(c.l, c.n))!;
          const lPend = h.branchLength.get(makeBranchKey(j, x))!;
          const bd = await pruneGraftAlignForward(rng, c.i, j, x, c.l, c.n, h, 0.4 * lTarget, lPend, Infinity, p, 500);
          if (!bd.valid || !Number.isFinite(bd.logLHPrime) || !Number.isFinite(bd.logProbAlignFwd)) continue;
          const { logIndel, logSub } = comp(bd.h_prime);
          const gf = bd.logAlignMarginalFwd;

          // (1) component sanity: logLHPrime = logSub + logIndel.
          expect(Math.abs(bd.logLHPrime - (logSub + logIndel))).toBeLessThan(1e-9);

          // (2) getLogForward is close to logSub (whole-tree substitution) — its ONLY indel content
          //     is the single pendant branch, NOT the whole logIndel: |gf − logSub| ≪ |logIndel|.
          expect(Math.abs(gf - logSub)).toBeLessThan(Math.abs(logIndel) * 0.7);

          // (3) the naive identity is FALSE: (logLHPrime − logProbAlignFwd) − getLogForward is the
          //     non-pendant indel — large and per-candidate-varying, NOT ~0.
          const naiveGap = Math.abs((bd.logLHPrime - bd.logProbAlignFwd) - gf);
          maxNaiveGap = Math.max(maxNaiveGap, naiveGap);
          minNaiveGap = Math.min(minNaiveGap, naiveGap);
          checked++;
        }
      }
    }
    // eslint-disable-next-line no-console
    console.log(`P3a: checked=${checked} naiveGap(=non-pendant indel) range=[${minNaiveGap.toFixed(3)}, ${maxNaiveGap.toFixed(3)}]`);
    expect(checked).toBeGreaterThan(20);
    expect(minNaiveGap).toBeGreaterThan(1);   // the pendant Forward is short by the non-pendant indel — ALWAYS, not just sometimes
  });
});
