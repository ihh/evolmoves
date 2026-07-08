/**
 * M3b anchor: the DEFERRED weight (marginalReattachWeight's `W`, computed from the peel WITHOUT
 * sampling a pendant) equals `reattachMTM`'s per-candidate pendant-marginal weight
 * `logLHPrime − logProbAlignFwd` (which pruneGraftAlignForward computes by sampling one pendant).
 *
 * On a fully UNGAPPED fixture every edge alignment is all-match, so the midpoint is forced (m = l = n)
 * — matching marginalReattachWeight's all-match-midpoint assumption — and there are no m-invisible
 * columns.  This pins that the deferred move uses exactly reattachMTM's weight (the target−align part),
 * so it inherits DB, before wiring the move.
 */
import { pruneGraftAlignForward } from '../mcmc';
import { enumerateAttachmentCandidates, neighboursOf } from '../mcmc-runner';
import { marginalReattachWeight } from '../reattach-marginal';
import { forkRng } from '../rng';
import { parseTreeAndMSA, History, DeleteBranch, MergeBranches } from '../history';
import { GetTreeNodes, degree, makeBranchKey } from '../tree';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { DenseRateMatrix } from '../submat';
import { TKF92Params } from '../tkf';

const dna: Alphabet = ['A', 'C', 'G', 'T'];
function params(): TKF92Params {
  const m = new DenseRateMatrix(createDummyAlphabetMapping(dna));
  const ex = [[0, 1, 0.3, 0.4], [1, 0, 0.5, 0.2], [0.3, 0.5, 0, 0.9], [0.4, 0.2, 0.9, 0]];
  for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) m.setRate(i, j, ex[i][j] * 0.25);
  m.setNegativeDiagonal();
  return { sub: m, indel: { lambda: 0.03, mu: 0.032, r: 0.4 } };
}
// Fully ungapped: all leaves 4 residues, no gaps ⇒ every node present in every column, midpoint forced.
function hist(): History {
  return parseTreeAndMSA('(((a:1,b:1)h:1,c:1)i:1,((d:1,e:1)m:1,f:1)k:1)g;', new Map([
    ['a', 'ACGT'], ['b', 'ACGA'], ['c', 'AGGT'], ['d', 'ACGT'], ['e', 'TCGT'], ['f', 'ACCT'],
    ['h', '****'], ['i', '****'], ['m', '****'], ['k', '****'], ['g', '****'],
  ]), dna).history;
}
function mkLCG(seed: number): () => number { let s = (seed >>> 0) || 1; return () => { s = (1103515245 * s + 12345) >>> 0; return s / 0x100000000; }; }

describe('M3b — deferred weight == reattachMTM per-candidate pendant-marginal weight', () => {
  test('marginalReattachWeight.logW == (logLHPrime − logProbAlignFwd) on ungapped fixture', async () => {
    const p = params(); const h = hist();
    const internal = [...GetTreeNodes(h.tree)].filter(v => degree(v, h.tree) >= 3);
    let checked = 0, maxErr = 0; let seed = 1;
    for (const j of internal) {
      const nbrs = neighboursOf(j, h.tree);
      for (const x of nbrs) {
        if (degree(x, h.tree) !== 1) continue;   // leaf x ⇒ history_x is a single node (matches the helper)
        const cands = enumerateAttachmentCandidates(h.tree, j, x, nbrs, false);
        for (const c of cands) {
          const rng = forkRng(mkLCG(seed++ * 2654435761));
          // contracted tree (history_ik) + pruned subtree (history_x), exactly as the move derives them.
          const k = nbrs.find(nb => nb !== c.i && nb !== x);
          if (k === undefined) continue;
          const [history_j, history_x] = DeleteBranch(j, x, h);
          const [history_ik] = MergeBranches(c.i, j, k, history_j);
          const ellLn = history_ik.branchLength.get(makeBranchKey(c.l, c.n));
          if (ellLn === undefined) continue;      // (l,n) must be an edge of the contracted tree
          const lTarget = h.branchLength.get(makeBranchKey(c.l, c.n))!;
          const l_lm = 0.4 * lTarget;
          const u = l_lm / ellLn;
          const l_mx = h.branchLength.get(makeBranchKey(j, x))!;
          const bd = await pruneGraftAlignForward(rng, c.i, j, x, c.l, c.n, h, l_lm, l_mx, Infinity, p, 500);
          if (!bd.valid || !Number.isFinite(bd.logLHPrime) || !Number.isFinite(bd.logProbAlignFwd)) continue;
          const reattachWeightVal = bd.logLHPrime - bd.logProbAlignFwd;
          const { deferredWeight, mInvisibleSub } = await marginalReattachWeight(history_ik, history_x, c.l, c.n, x, u, l_mx, p);
          expect(mInvisibleSub).toBe(0);         // ungapped ⇒ no m-invisible columns
          maxErr = Math.max(maxErr, Math.abs(deferredWeight - reattachWeightVal));
          checked++;
        }
      }
    }
    // eslint-disable-next-line no-console
    console.log(`checked=${checked}  max |logW − (logLHPrime − logProbAlignFwd)| = ${maxErr.toExponential(3)}`);
    expect(checked).toBeGreaterThan(3);
    expect(maxErr).toBeLessThan(1e-8);
  });
});
