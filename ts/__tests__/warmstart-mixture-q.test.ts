/**
 * #148: the warm-start aligner consumes a SITE-CLASS MIXTURE model (LG+C10) via
 * `RateMatrix.getRepresentativeDense()` — the class-weighted average generator —
 * instead of crashing on the full (C·A) block-diagonal matrix.
 *
 * Regression for `evolmoves init -m lg-c10.json`, which previously fed the
 * warm-start a 200-state Q + length-200 equilibrium (vs the 20-letter alphabet),
 * a size mismatch that propagated NaN / threw.  The fix keeps the warm-start
 * alphabet-agnostic: it asks the model for ONE representative A×A generator and
 * never special-cases mixtures or protein.
 */
import * as fs from 'fs';
import * as path from 'path';
import { blockyRateMatrixFromJSON } from '../submat';
import { viterbiSingleLinkageMSA } from '../fsa/viterbi_sl';

const AA = 'arndcqeghilkmfpstwyv'.split('');
const enc = (s: string): number[] => s.split('').map(c => AA.indexOf(c.toLowerCase()));

describe('#148 warm-start on a site-class mixture (LG+C10) via representative Q', () => {
  it('viterbiSingleLinkageMSA runs on an LG+C10 mixture and returns a valid MSA', () => {
    const model = JSON.parse(fs.readFileSync(path.join(__dirname, '__data__', 'lg-c10.json'), 'utf8'));
    // Mirror the CLI warm-start exactly: one representative dense generator.
    const repr = blockyRateMatrixFromJSON(model).getRepresentativeDense();
    const A = repr.getSize();
    expect(A).toBe(20);                         // observed AA alphabet, NOT the 200-state mixture
    const qMat = repr.getMatrix();
    const Qsub = Array.from({ length: A }, (_, i) =>
      Array.from({ length: A }, (_, j) => qMat.get([i, j]) as number));
    const pi = repr.getEqmProbs();

    const sequences = [enc('arndcqeg'), enc('arncqeg'), enc('arndceg')];
    for (const s of sequences) for (const r of s) expect(r).toBeGreaterThanOrEqual(0);  // all encodable

    const res = viterbiSingleLinkageMSA({
      sequences, pairs: [[0, 1], [0, 2], [1, 2]],
      lambda: 0.03, mu: 0.035, r: 0.4, Qsub, pi, tauInit: 1.0, nNewtonIters: 3,
    });

    // A valid MSA: every sequence's residues mapped to finite in-range columns.
    expect(res.nCols).toBeGreaterThan(0);
    expect(res.colAssignments).toHaveLength(3);
    for (let s = 0; s < 3; s++) {
      expect(res.colAssignments[s]).toHaveLength(sequences[s].length);
      for (const c of res.colAssignments[s]) {
        expect(Number.isFinite(c)).toBe(true);
        expect(c).toBeGreaterThanOrEqual(0);
        expect(c).toBeLessThan(res.nCols);
      }
    }
  });
});
