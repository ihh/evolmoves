/**
 * DIAG (M3b derivation crux) — REFUTED, recorded as a durable finding.
 *
 * Question: is  logLHPrime(φ) − logProbAlignFwd(φ)  INDEPENDENT of the sampled pendant φ?  If it
 * were, batchReattachMTM's per-candidate weight would be the exact pendant-marginal M(c) for ANY
 * sampled φ, and the DEFERRED-pendant move (sample the pendant for the WINNER only) would be a free
 * Rao-Blackwellization of the DB-exact batchReattachMTM.
 *
 * FINDING: it is NOT φ-independent — it varies by ~5 nats across sampled φ (below).  `logProbAlignFwd`
 * is the PROPOSAL density of the sampled alignment, not the exact target conditional π(φ|c); their
 * ratio (the MH importance weight) is φ-dependent by design.  So the deferred move canNOT ride on a
 * φ-independence shortcut — its detailed balance needs the actual augmented-MH / w_z structure worked
 * out for the marginal-selection-then-winner-pendant case, which is genuine derivation (not a free RB).
 * The bare per-candidate weight depends on the sampled pendant, so batchReattachMTM cannot simply
 * "not sample" the losers and keep the same weight.
 */
import { pruneGraftAlignForward } from '../mcmc';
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

test('DIAG logLHPrime − logProbAlignFwd is φ-independent (per candidate)', async () => {
  const p = params(); const h = hist();
  const internal = [...GetTreeNodes(h.tree)].filter(v => degree(v, h.tree) >= 3);
  let maxSpread = 0, checked = 0;
  for (const j of internal.slice(0, 3)) {
    const nbrs = neighboursOf(j, h.tree);
    for (const x of nbrs) {
      const cands = enumerateAttachmentCandidates(h.tree, j, x, nbrs, false);
      for (const c of cands.slice(0, 3)) {
        const lTarget = h.branchLength.get(makeBranchKey(c.l, c.n))!;
        const lPend = h.branchLength.get(makeBranchKey(j, x))!;
        const vals: number[] = [];
        for (let seed = 1; seed <= 12; seed++) {
          const rng = forkRng(mkLCG(seed * 2654435761 + j * 131 + x));
          const bd = await pruneGraftAlignForward(rng, c.i, j, x, c.l, c.n, h, 0.4 * lTarget, lPend, Infinity, p, 500);
          if (bd.valid && Number.isFinite(bd.logLHPrime) && Number.isFinite(bd.logProbAlignFwd))
            vals.push(bd.logLHPrime - bd.logProbAlignFwd);
        }
        if (vals.length < 2) continue;
        const spread = Math.max(...vals) - Math.min(...vals);
        maxSpread = Math.max(maxSpread, spread);
        checked++;
      }
    }
  }
  // eslint-disable-next-line no-console
  console.log(`checked ${checked} candidates; MAX spread of (logLHPrime − logProbAlignFwd) over 12 sampled φ = ${maxSpread.toExponential(3)}`);
  expect(checked).toBeGreaterThan(3);
  // FINDING: the quantity is φ-DEPENDENT (spread ≫ 0) — the naive Rao-Blackwellization is refuted.
  expect(maxSpread).toBeGreaterThan(1);
});
