/**
 * Local-envelope "pins stay matched" regression test (plugs the test gap behind the
 * `MakePairGuide` / `GetPairwiseEnvelopeCoordinates` box off-by-one).
 *
 * The local alignment envelope (`\localalignmentenvelope`) constrains the DP to the
 * most-probable state path everywhere except a banded central region "flanked by match
 * states at $c_1$ and $c_2$" (LaTeX).  For that flanking to hold, the box corners must be
 * the DP cells of the anchors' MATCH states.  The LaTeX uses 1-based positions (so a
 * position IS the match cell, given the extra DP zero row/column); our `MSAColumn`
 * positions are 0-based, so the column→box conversion must add `+1`.  A missing `+1`
 * (the bug this guards) puts the box corner one cell BEFORE the match, leaving the
 * anchor's match cell inside the free band where the traceback can un-match it — which
 * silently breaks TKF-DP's pinned-pair realign (partition invariance relies on the pins
 * staying matched) and, more generally, violates the envelope's "flanked by matches"
 * contract.
 *
 * Strategy: enumerate EVERY state path the envelope admits (deterministic; no RNG, no HMM
 * probabilities) and assert (a) both anchors are matched in every admitted alignment and
 * (b) the strict interior is genuinely free (more than one admitted alignment).  This is
 * exactly the property the off-by-one violated.  Covers interior anchors AND the edge
 * cases where an anchor is the first or last residue.
 */
import { TKF92JointPairHMM, TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { PairwiseAlignment } from '../pairalign';
import { MakeEnvelope, GetPairwiseEnvelopeCoordinates, EnvelopeCoordinates } from '../history';
import { AlignmentEnvelope } from '../envelope';
import { PairHMMStateType } from '../hmm';
import { MSAColumn } from '../msa';
import { Node } from '../tree';

const bin: Alphabet = ['0', '1'];
const Q = new DenseRateMatrix(createDummyAlphabetMapping(bin), [0.5, 0.5]);
Q.setRate(0, 1, 0.5); Q.setRate(1, 0, 0.5); Q.setNegativeDiagonal();
const params: TKF92Params = { sub: Q, indel: { lambda: 0.10, mu: 0.13, r: 0.35 } };
const hmm = new TKF92JointPairHMM(params, 0.3);
const N = hmm.getNumStates();
const stateType = hmm.getStateTypeFunction();
const logT = hmm.getLogTransitionMatrix();
const findType = (t: PairHMMStateType) => { for (let s = 0; s < N; s++) if (stateType(s) === t) return s; throw new Error('no state'); };
const S = findType(PairHMMStateType.StateTypeS);
const E = findType(PairHMMStateType.StateTypeE);

/** Enumerate every alignment the envelope admits (S@(0,0) → E@(Lx,Ly)), as the set of
 *  distinct match-pair lists plus, per alignment, whether the given anchor matches survive. */
function enumerate(env: AlignmentEnvelope, Lx: number, Ly: number, anchors: Array<[number, number]>) {
  const aligns = new Map<string, { pinsMatched: boolean }>();
  const visit = (x: number, y: number, state: number, matches: Array<[number, number]>) => {
    if (state === E) {
      if (x === Lx && y === Ly) {
        const key = matches.map(m => `${m[0]},${m[1]}`).join(';');
        const pinsMatched = anchors.every(([px, py]) => matches.some(m => m[0] === px && m[1] === py));
        if (!aligns.has(key)) aligns.set(key, { pinsMatched });
      }
      return;
    }
    for (let next = 0; next < N; next++) {
      if (logT[state][next] === -Infinity) continue;
      let nx = x, ny = y;
      const ty = stateType(next);
      if (ty === PairHMMStateType.StateTypeM) { nx = x + 1; ny = y + 1; }
      else if (ty === PairHMMStateType.StateTypeI) { ny = y + 1; }
      else if (ty === PairHMMStateType.StateTypeD) { nx = x + 1; }
      else if (ty === PairHMMStateType.StateTypeE) { /* positional only */ }
      else continue;
      if (nx > Lx || ny > Ly) continue;
      if (ty !== PairHMMStateType.StateTypeE && !env.visits(nx, ny, next)) continue;
      const newMatches = ty === PairHMMStateType.StateTypeM ? [...matches, [nx - 1, ny - 1] as [number, number]] : matches;
      visit(nx, ny, next, newMatches);
    }
  };
  visit(0, 0, S, []);
  return aligns;
}

/** Two single-node-pair columns standing in for the anchor MATCH columns of branch (x,y). */
function anchorColumns(x: Node, y: Node, pL: [number, number], pR: [number, number]): EnvelopeCoordinates {
  const a1: MSAColumn = new Map([[x, pL[0]], [y, pL[1]]]);
  const a2: MSAColumn = new Map([[x, pR[0]], [y, pR[1]]]);
  return [a1, a2];
}

describe('local-envelope pins stay matched (box corner = match cell)', () => {
  const x: Node = 0, y: Node = 1;

  // [label, Lx, Ly, guide-pairs, left-anchor seqpos, right-anchor seqpos]
  const cases: Array<[string, number, number, [number, number][], [number, number], [number, number]]> = [
    ['interior anchors',      5, 5, [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]], [1, 1], [3, 3]],
    ['left anchor at start',  3, 3, [[0, 0], [1, 1], [2, 2]],                 [0, 0], [2, 2]],
    ['right anchor at end',   4, 4, [[0, 0], [1, 1], [2, 2], [3, 3]],         [1, 1], [3, 3]],
  ];

  test.each(cases)('%s', (_label, Lx, Ly, pairs, pL, pR) => {
    const guide = new PairwiseAlignment(pairs, Lx, Ly);

    // (1) The column→box conversion must land the box corners on the anchors' MATCH cells
    //     (0-based anchor seqpos + 1), i.e. one PAST the seqpos.
    const box = GetPairwiseEnvelopeCoordinates(x, y, anchorColumns(x, y, pL, pR));
    expect(box).toEqual([[pL[0] + 1, pL[1] + 1], [pR[0] + 1, pR[1] + 1]]);

    // (2) Every alignment the resulting envelope admits keeps BOTH anchors matched, and
    //     the strict interior is genuinely free (more than one admitted alignment).
    const env = MakeEnvelope(Lx, Ly, hmm, guide, Infinity, box);
    const aligns = enumerate(env, Lx, Ly, [pL, pR]);
    expect(aligns.size).toBeGreaterThan(1);                                  // interior is free
    for (const a of aligns.values()) expect(a.pinsMatched).toBe(true);       // anchors never un-match
  });
});
