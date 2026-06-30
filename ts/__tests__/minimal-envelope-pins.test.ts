/**
 * F2.10 — `minimalRealignBand` pins-stay-matched unit test (item A, the per-row-band
 * envelope primitive).  Sibling of `local-envelope-pins.test.ts`: enumerate EVERY state
 * path the envelope admits (deterministic; no RNG, no HMM probabilities) and assert
 *   (a) every supplied pin is MATCHED in every admitted alignment (width-1 bottleneck),
 *   (b) the strict interior between/around pins is genuinely FREE (>1 admitted alignment),
 *   (c) the empty-pin call is byte-equivalent to `AlignmentBandedEnvelope`/`FullEnvelope`,
 *   (d) a non-monotone or out-of-range pin set REJECTS (falls back to banded/full) rather
 *       than producing an unreachable / zero-width box.
 *
 * This is the carrier-level gate for the user's "the minimal envelope is just the existing
 * per-row [begin,end) band with pinned rows at width 1" insight.  It does NOT exercise the
 * (DB-critical, spec-pending) derivation of a direction-invariant pin set for the live
 * SPRA/NNIA realign — only that, GIVEN pins, the band forces them and frees the rest.
 */
import { TKF92JointPairHMM, TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { PairwiseAlignment } from '../pairalign';
import { AlignmentEnvelope, minimalRealignBand, AlignmentBandedEnvelope, FullEnvelope } from '../envelope';
import { PairHMMStateType } from '../hmm';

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

/** Enumerate every alignment the envelope admits (S@(0,0) → E@(Lx,Ly)) as a set of distinct
 *  match-pair lists; per alignment, whether the given pins all survive as matches. */
function enumerate(env: AlignmentEnvelope, Lx: number, Ly: number, pins: Array<[number, number]>) {
  const aligns = new Map<string, { pinsMatched: boolean }>();
  const visit = (x: number, y: number, state: number, matches: Array<[number, number]>) => {
    if (state === E) {
      if (x === Lx && y === Ly) {
        const key = matches.map(m => `${m[0]},${m[1]}`).join(';');
        const pinsMatched = pins.every(([px, py]) => matches.some(m => m[0] === px && m[1] === py));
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

const admittedSet = (env: AlignmentEnvelope, Lx: number, Ly: number) => new Set(enumerate(env, Lx, Ly, []).keys());

describe('minimalRealignBand: pins forced, interior free', () => {
  // [label, Lx, Ly, pins]   (pins are [xAxisPos, yAxisPos], 0-based)
  const cases: Array<[string, number, number, [number, number][]]> = [
    ['two interior pins',      6, 6, [[1, 1], [4, 4]]],
    ['three pins',             6, 6, [[1, 1], [3, 3], [5, 5]]],
    ['pin at first residue',   5, 5, [[0, 0], [3, 3]]],
    ['pin at last residue',    6, 6, [[1, 1], [5, 5]]],
  ];

  test.each(cases)('K=∞: %s — every admitted alignment keeps all pins matched, interior free', (_l, Lx, Ly, pins) => {
    const guide = new PairwiseAlignment(pins.map(([a, b]) => [a, b] as [number, number]), Lx, Ly);
    const env = minimalRealignBand(Lx, Ly, N, stateType, guide, Infinity, pins);
    const aligns = enumerate(env, Lx, Ly, pins);
    expect(aligns.size).toBeGreaterThan(1);                               // interior genuinely free
    for (const a of aligns.values()) expect(a.pinsMatched).toBe(true);    // pins never un-match
  });

  test.each(cases)('K=2 (binding): %s — pins still forced, interior still has >1 admitted alignment', (_l, Lx, Ly, pins) => {
    const guide = new PairwiseAlignment(pins.map(([a, b]) => [a, b] as [number, number]), Lx, Ly);
    const env = minimalRealignBand(Lx, Ly, N, stateType, guide, 2, pins);
    const aligns = enumerate(env, Lx, Ly, pins);
    expect(aligns.size).toBeGreaterThan(1);
    for (const a of aligns.values()) expect(a.pinsMatched).toBe(true);
  });

  test('empty pins ⇒ identical admitted set to AlignmentBandedEnvelope (K finite) and FullEnvelope (K=∞)', () => {
    const Lx = 5, Ly = 5;
    const guide = new PairwiseAlignment([[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]], Lx, Ly);
    const banded = AlignmentBandedEnvelope(Lx, Ly, N, stateType, guide, 2);
    const minBanded = minimalRealignBand(Lx, Ly, N, stateType, guide, 2, []);
    expect(admittedSet(minBanded, Lx, Ly)).toEqual(admittedSet(banded, Lx, Ly));

    const full = FullEnvelope(Lx, Ly, N);
    const minFull = minimalRealignBand(Lx, Ly, N, stateType, guide, Infinity, []);
    expect(admittedSet(minFull, Lx, Ly)).toEqual(admittedSet(full, Lx, Ly));
  });

  test('non-monotone or out-of-range pins ⇒ reject (fall back to banded), never a zero-width box', () => {
    const Lx = 5, Ly = 5;
    const guide = new PairwiseAlignment([[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]], Lx, Ly);
    const banded = AlignmentBandedEnvelope(Lx, Ly, N, stateType, guide, 2);
    const bandedSet = admittedSet(banded, Lx, Ly);
    // descending x-coord (non-monotone)
    expect(admittedSet(minimalRealignBand(Lx, Ly, N, stateType, guide, 2, [[3, 1], [1, 3]]), Lx, Ly)).toEqual(bandedSet);
    // out of range (xPos >= Lx)
    expect(admittedSet(minimalRealignBand(Lx, Ly, N, stateType, guide, 2, [[1, 1], [9, 4]]), Lx, Ly)).toEqual(bandedSet);
    // both fallbacks admit a non-empty alignment set (no zero-width collapse)
    expect(bandedSet.size).toBeGreaterThan(0);
  });

  test('a fully-pinned diagonal admits exactly one alignment (all matches)', () => {
    const Lx = 4, Ly = 4;
    const pins: [number, number][] = [[0, 0], [1, 1], [2, 2], [3, 3]];
    const guide = new PairwiseAlignment(pins, Lx, Ly);
    const env = minimalRealignBand(Lx, Ly, N, stateType, guide, Infinity, pins);
    const aligns = enumerate(env, Lx, Ly, pins);
    expect(aligns.size).toBe(1);                              // every row pinned ⇒ no freedom
    expect([...aligns.values()][0].pinsMatched).toBe(true);
  });
});
