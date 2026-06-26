/**
 * DP-6 "real S-1" diagnostic — why a pin-bounded local realign over-confines (the `distinct=1`
 * puzzle).  Compares the admissible-cell set of `MakeEnvelope`'s LocalAlignmentEnvelope to the
 * FullEnvelope for three box specifications, isolating the half-open-box boundary edge case.
 *
 * FINDING (run output): the LocalAlignmentEnvelope box is HALF-OPEN `[x1,x2)×[y1,y2)`, so cells at
 * `x=x2` and `y=y2` fall OUTSIDE the box → MPSP-pinned (frozen to the current alignment).  A box
 * `[[0,0],[Lx+1,Ly+1]]` (start pin + a PAST-THE-END pin) == FullEnvelope exactly; but a box ending
 * at the last residue `[[0,0],[Lx,Ly]]` excludes the entire last row + column.  So a terminal pin
 * that is a MATCH COLUMN at the sequence boundary (coordinate (Lx,Ly)) freezes the boundary region
 * and kills the realign's freedom there → `distinct=1`.  FIX: the box's upper coordinate must be
 * ONE PAST the right pin (and 0 / Lx+1 / Ly+1 at sequence boundaries), not the pin's own position.
 *
 * Run: npx tsx ts/experiments/diag-local-envelope.ts
 */
import { TKF92JointPairHMM, TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { PairwiseAlignment } from '../pairalign';
import { MakeEnvelope } from '../history';
import { AlignmentEnvelope } from '../envelope';

const bin: Alphabet = ['0', '1'];
const Q = new DenseRateMatrix(createDummyAlphabetMapping(bin), [0.5, 0.5]);
Q.setRate(0, 1, 0.5); Q.setRate(1, 0, 0.5); Q.setNegativeDiagonal();
const params: TKF92Params = { sub: Q, indel: { lambda: 0.10, mu: 0.13, r: 0.35 } };
const hmm = new TKF92JointPairHMM(params, 0.3);
const N = hmm.getNumStates();
const Lx = 3, Ly = 2;
const guide = new PairwiseAlignment([[0, 0], [1, 1]], Lx, Ly);   // current: x0~y0, x1~y1, x2 deleted

function cellset(env: AlignmentEnvelope): Set<string> {
  const s = new Set<string>();
  for (let i = 0; i <= Lx; i++) for (let j = 0; j <= Ly; j++) for (let k = 0; k < N; k++) {
    try { if (env.visits(i, j, k)) s.add(`${i},${j},${k}`); } catch { /* */ }
  }
  return s;
}
const full = cellset(MakeEnvelope(Lx, Ly, hmm, guide, Infinity, null));
const wholeBox = cellset(MakeEnvelope(Lx, Ly, hmm, guide, Infinity, [[0, 0], [Lx + 1, Ly + 1]]));
const lastResBox = cellset(MakeEnvelope(Lx, Ly, hmm, guide, Infinity, [[0, 0], [Lx, Ly]]));
const eq = (a: Set<string>, b: Set<string>) => a.size === b.size && [...a].every(c => b.has(c));

console.log(`FULL                              : ${full.size} cells`);
console.log(`box [[0,0],[Lx+1,Ly+1]] (past-end): ${wholeBox.size} cells  == full? ${eq(full, wholeBox)}`);
console.log(`box [[0,0],[Lx,Ly]]   (last-res)  : ${lastResBox.size} cells  == full? ${eq(full, lastResBox)}`);
console.log(`cells frozen by the half-open box : ${[...full].filter(c => !lastResBox.has(c)).join('  ')}`);
