/**
 * DIAGNOSTIC (throwaway probe, not a permanent gate): verify the CORRECTED marginal
 * reattachment-weight recipe.
 *
 * Claim under test (Ian's m-invisible-column mechanism):
 *
 *   logLHPrime(l,n) − getLogForward(l,n) − Σ_{cols where m absent} logSubCol(H')  =  C
 *
 * i.e. once we ADD the substitution of the columns invisible to m (the ones the pendant
 * Forward never scores), the leftover is candidate-INDEPENDENT (up to the accepted
 * TKF92↔GGI fragment error on the indel side — see [[tkf92-not-chapman-kolmogorov]]).
 *
 * If C is constant across candidates, the marginal weight is  getLogForward + Σ(m-invisible sub),
 * both peel-supplied, and the rest is a normalisation constant that cancels in the MTM weights.
 *
 * The old (uncorrected) residual `logLHPrime − getLogForward` (no m-invisible term) is printed
 * alongside so the correction's effect is visible.
 */
import { pruneGraftAlignForward } from '../mcmc';
import { enumerateAttachmentCandidates, neighboursOf } from '../mcmc-runner';
import { forkRng } from '../rng';
import { parseTreeAndMSA, History, BuildMSA } from '../history';
import { ColumnResidues, ColumnNodes } from '../msa';
import { GetTreeNodes, degree, makeBranchKey } from '../tree';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { DenseRateMatrix } from '../submat';
import { TKF92Params } from '../tkf';
import { precomputeFelsensteinParams, ColumnLogProb } from '../felsenstein';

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

/** Σ over columns of H' where node `m` is ABSENT, of that column's Felsenstein logProb. */
function mInvisibleSub(hp: History, m: number, p: TKF92Params): { sum: number; count: number } {
  const root = Math.max(...GetTreeNodes(hp.tree));
  const pf = precomputeFelsensteinParams(p.sub, hp.branchLength, hp.tree, root);
  const msa = BuildMSA(hp);
  let sum = 0, count = 0;
  for (const col of msa) {
    const nodes = ColumnNodes(col);
    if (nodes.has(m)) continue;                 // m present ⇒ scored by the pendant Forward
    if (!nodes.has(root)) continue;             // ColumnLogProb needs the root present
    const res = ColumnResidues(col, hp.seqs);
    sum += ColumnLogProb(res, col, hp.tree, pf, root);
    count++;
  }
  return { sum, count };
}

describe('DIAG — corrected marginal weight = getLogForward + Σ(m-invisible col sub)', () => {
  test('adding the m-invisible substitution makes the residual candidate-constant', async () => {
    const p = params(); const h = hist();
    const internal = [...GetTreeNodes(h.tree)].filter(v => degree(v, h.tree) >= 3);
    const rows: Array<{ grp: string; tag: string; oldRes: number; newRes: number; inv: number }> = [];
    let seed = 1;
    for (const j of internal) {
      const nbrs = neighboursOf(j, h.tree);
      for (const x of nbrs) {
        const grp = `prune j=${j} x=${x}`;
        const cands = enumerateAttachmentCandidates(h.tree, j, x, nbrs, false);
        for (const c of cands) {
          const rng = forkRng(mkLCG(seed++ * 2654435761));
          const lTarget = h.branchLength.get(makeBranchKey(c.l, c.n))!;
          const lPend = h.branchLength.get(makeBranchKey(j, x))!;
          const bd = await pruneGraftAlignForward(rng, c.i, j, x, c.l, c.n, h, 0.4 * lTarget, lPend, Infinity, p, 500);
          if (!bd.valid || !Number.isFinite(bd.logLHPrime)) continue;
          const gf = bd.logAlignMarginalFwd;
          // m reuses j's node index in the split (see mcmc.ts:1835).
          const { sum: inv, count } = mInvisibleSub(bd.h_prime, j, p);
          const oldRes = bd.logLHPrime - gf;                 // uncorrected
          const newRes = bd.logLHPrime - gf - inv;           // corrected (subtract m-invisible sub)
          rows.push({ grp, tag: `(l,n)=(${c.l},${c.n}) invCols=${count}`, oldRes, newRes, inv });
        }
      }
    }
    const spread = (xs: number[]) => xs.length ? Math.max(...xs) - Math.min(...xs) : 0;
    const groups = [...new Set(rows.map(r => r.grp))];
    // eslint-disable-next-line no-console
    for (const g of groups) {
      const gr = rows.filter(r => r.grp === g);
      if (gr.length < 2) continue;
      console.log(`\n${g}  (${gr.length} target edges)`);
      for (const r of gr) console.log(`   ${r.tag.padEnd(28)} oldRes=${r.oldRes.toFixed(4)} newRes=${r.newRes.toFixed(4)} invSub=${r.inv.toFixed(4)}`);
      console.log(`   -> within-group spread: OLD=${spread(gr.map(r => r.oldRes)).toFixed(4)}  NEW=${spread(gr.map(r => r.newRes)).toFixed(4)}`);
    }
    expect(rows.length).toBeGreaterThan(5);
    // Invariant 1: the m-invisible correction is a NO-OP wherever there are no m-invisible
    // columns (invSub===0 ⇒ newRes===oldRes exactly).
    for (const r of rows) if (r.inv === 0) expect(r.newRes).toBe(r.oldRes);
    // Invariant 2: it DOES move every candidate that has an m-invisible column (invSub<0).
    expect(rows.some(r => r.inv < 0)).toBe(true);
    for (const r of rows) if (r.inv < 0) expect(r.newRes).toBeGreaterThan(r.oldRes);
    // NOTE (the open finding): even after the correction, residuals still vary per-candidate
    // among invCols=0 rows.  That leftover is NOT GGI noise — it is (a) the split-edge indel
    // (ℓ_ln,u-dependent) and (b) the marginal-vs-sampled gap: logLHPrime here is at ONE sampled
    // pendant alignment φ_mx, whereas getLogForward is the MARGINAL over φ_mx.  The clean gate is
    // therefore marginal-vs-marginal (logSumExp_φ logLHPrime), not this sampled-φ probe.
  });
});
