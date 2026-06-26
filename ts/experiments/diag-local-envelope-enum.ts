/**
 * DP-6 "real S-1" — DETERMINISTIC enumerator for the pin-bounded local realign envelope.
 *
 * Instead of running Forward + stochastic traceback (RNG + HMM probabilities, which conflate the
 * envelope's admissibility with the model's preferences), this enumerates EVERY state path the
 * envelope admits, from S@(0,0) to E@(Lx,Ly), using only:
 *   - the envelope `visits(x,y,state)` indicator, and
 *   - the HMM log-transition matrix (>-Inf ⇒ transition allowed).
 * From each admitted path we derive the pairwise alignment and check, per box convention:
 *   (1) how many DISTINCT alignments are admissible (the "freedom"), and
 *   (2) whether BOTH pins stay MATCHED in every admitted path (partition-invariance requirement).
 *
 * This isolates the box-coordinate convention question from the RNG/probabilities entirely.
 *
 * Run: npx tsx ts/experiments/diag-local-envelope-enum.ts
 */
import { TKF92JointPairHMM, TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { PairwiseAlignment } from '../pairalign';
import { MakeEnvelope } from '../history';
import { AlignmentEnvelope } from '../envelope';
import { PairHMMStateType } from '../hmm';

const bin: Alphabet = ['0', '1'];
const Q = new DenseRateMatrix(createDummyAlphabetMapping(bin), [0.5, 0.5]);
Q.setRate(0, 1, 0.5); Q.setRate(1, 0, 0.5); Q.setNegativeDiagonal();
const params: TKF92Params = { sub: Q, indel: { lambda: 0.10, mu: 0.13, r: 0.35 } };
const hmm = new TKF92JointPairHMM(params, 0.3);
const N = hmm.getNumStates();
const stateType = hmm.getStateTypeFunction();
const logT = hmm.getLogTransitionMatrix();

// State indices by type (SMIDE: S,M,I,D,E).
const findType = (t: PairHMMStateType) => { for (let s = 0; s < N; s++) if (stateType(s) === t) return s; throw new Error('no state'); };
const S = findType(PairHMMStateType.StateTypeS);
const E = findType(PairHMMStateType.StateTypeE);

/** Enumerate all admitted state paths; return the set of distinct pairwise alignments + a per-path
 *  pin-match audit.  Each alignment is encoded as its sorted match-pair list (the (i,j) matches). */
function enumerate(env: AlignmentEnvelope, Lx: number, Ly: number, pins: Array<[number, number]>) {
  const aligns = new Map<string, { matches: Array<[number, number]>; pinsMatched: boolean }>();
  // DFS over (x, y, state).  A path step appends a state; the cell advances per state type.
  const visit = (x: number, y: number, state: number, matches: Array<[number, number]>) => {
    if (state === E) {
      if (x === Lx && y === Ly) {
        const key = matches.map(m => `${m[0]},${m[1]}`).join(';');
        const pinsMatched = pins.every(([px, py]) => matches.some(m => m[0] === px && m[1] === py));
        if (!aligns.has(key)) aligns.set(key, { matches: [...matches], pinsMatched });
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
      else if (ty === PairHMMStateType.StateTypeE) { nx = x; ny = y; }
      else continue; // never re-enter S
      if (nx > Lx || ny > Ly) continue;
      // End state admissibility is positional (only at (Lx,Ly)); the envelope need not list it.
      if (ty !== PairHMMStateType.StateTypeE && !env.visits(nx, ny, next)) continue;
      const newMatches = ty === PairHMMStateType.StateTypeM ? [...matches, [nx - 1, ny - 1] as [number, number]] : matches;
      visit(nx, ny, next, newMatches);
    }
  };
  visit(0, 0, S, []);
  return aligns;
}

function report(label: string, Lx: number, Ly: number, guide: PairwiseAlignment, box: [[number, number], [number, number]] | null, pins: Array<[number, number]>) {
  const env = MakeEnvelope(Lx, Ly, hmm, guide, Infinity, box);
  const aligns = enumerate(env, Lx, Ly, pins);
  const distinct = aligns.size;
  const allPinsMatched = [...aligns.values()].every(a => a.pinsMatched);
  const nUnmatched = [...aligns.values()].filter(a => !a.pinsMatched).length;
  const boxStr = box ? `[[${box[0]}],[${box[1]}]]` : 'FULL';
  console.log(`  ${label.padEnd(26)} box=${boxStr.padEnd(16)} distinct=${String(distinct).padStart(3)}  allPinsMatched=${allPinsMatched}  (#un=${nUnmatched})`);
  return { distinct, allPinsMatched };
}

// ---- Fixture INT: interior pins (not at sequence boundary) ----
// Guide: X[0]~Y[0], X[1]~Y[1](LEFT PIN), X[2]~Y[2], X[3]~Y[3](RIGHT PIN), X[4]~Y[4].  Lx=Ly=5.
// The realignable interior is X[2]/Y[2]; it can match, or take an insert+delete detour.
{
  const Lx = 5, Ly = 5;
  const guide = new PairwiseAlignment([[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]], Lx, Ly);
  const pins: Array<[number, number]> = [[1, 1], [3, 3]];   // left pin seqpos (1,1), right pin seqpos (3,3)
  console.log('Fixture INT (interior pins at seqpos (1,1) and (3,3); Lx=Ly=5; interior = X[2]/Y[2]):');
  report('FULL (reference)', Lx, Ly, guide, null, pins);
  report('verbatim [pL,pR)', Lx, Ly, guide, [[1, 1], [3, 3]], pins);
  report('one-past [pL,pR+1)', Lx, Ly, guide, [[1, 1], [4, 4]], pins);
  report('interior [pL+1,pR)', Lx, Ly, guide, [[2, 2], [3, 3]], pins);
  report('interior+1 [pL+1,pR+1)', Lx, Ly, guide, [[2, 2], [4, 4]], pins);
}

// ---- Fixture EDGE-START: left pin at sequence start ----
// Guide: X[0]~Y[0](LEFT PIN, at start), X[1]~Y[1], X[2]~Y[2](RIGHT PIN).  Lx=Ly=3.
{
  const Lx = 3, Ly = 3;
  const guide = new PairwiseAlignment([[0, 0], [1, 1], [2, 2]], Lx, Ly);
  const pins: Array<[number, number]> = [[0, 0], [2, 2]];
  console.log('\nFixture EDGE-START (left pin at seqpos (0,0)=start; right pin (2,2); interior X[1]/Y[1]):');
  report('FULL (reference)', Lx, Ly, guide, null, pins);
  report('verbatim [pL,pR)', Lx, Ly, guide, [[0, 0], [2, 2]], pins);
  report('one-past [pL,pR+1)', Lx, Ly, guide, [[0, 0], [3, 3]], pins);
  report('interior [pL+1,pR)', Lx, Ly, guide, [[1, 1], [2, 2]], pins);
  report('interior+1 [pL+1,pR+1)', Lx, Ly, guide, [[1, 1], [3, 3]], pins);
}

// ---- Fixture EDGE-END: right pin at sequence end ----
// Same as EDGE-START but framed as the right pin being the last residue (it already is: (2,2)=last).
// Add a column before the left pin so the left pin is interior but the right pin is the end.
{
  const Lx = 4, Ly = 4;
  const guide = new PairwiseAlignment([[0, 0], [1, 1], [2, 2], [3, 3]], Lx, Ly);
  const pins: Array<[number, number]> = [[1, 1], [3, 3]];   // right pin (3,3) IS the last residue
  console.log('\nFixture EDGE-END (right pin at seqpos (3,3)=last residue; left pin (1,1); interior X[2]/Y[2]):');
  report('FULL (reference)', Lx, Ly, guide, null, pins);
  report('verbatim [pL,pR)', Lx, Ly, guide, [[1, 1], [3, 3]], pins);
  report('one-past [pL,pR+1)', Lx, Ly, guide, [[1, 1], [4, 4]], pins);
  report('interior [pL+1,pR)', Lx, Ly, guide, [[2, 2], [3, 3]], pins);
  report('interior+1 [pL+1,pR+1)', Lx, Ly, guide, [[2, 2], [4, 4]], pins);
}
