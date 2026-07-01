/**
 * MEA consensus decoder — stress / termination regression.
 *
 * The N-sequence MEA frontier-lattice DP (`decodeConsensus`) is exponential in
 * the number of *independent* indel columns: single-residue (insertion/deletion)
 * columns can be applied in any relative order, so a diffuse / well-mixed
 * posterior explodes the state space.  Realistic BAliBASE posterior traces hit
 * this and hung the decoder for minutes (it ground toward a 5,000,000-state cap),
 * which silently dropped ~46% of the consensus alignments in the 2026-06-13 AWS
 * campaign.  The fix is candidate-column thinning + a size-adapted BEAM over the
 * frontier with the backbone path protected (so the goal stays reachable and the
 * result is always a valid MSA).  See `ts/consensus.ts`.
 *
 * These tests pin the FIX: brutal diffuse inputs must (a) terminate quickly and
 * (b) return a structurally valid MSA — every residue placed exactly once, each
 * sequence's residues in ascending order.  The pre-fix decoder would not finish
 * the first case inside any reasonable test timeout.
 */
import { decodeMEA } from '../consensus';
import { MSA, MSAColumn } from '../msa';
import { Node } from '../tree';
import { SeqPos } from '../sequence';

// These are TERMINATION (hang) guards, not perf-regression assertions: the pre-fix
// decoder ground toward a 5M-state cap over MINUTES, while the fixed decoder finishes
// in well under a second.  The wall-clock deadlines below therefore only need to
// separate "sub-second" from "minutes" — a generous, contention-robust margin (a real
// hang blows past it by orders of magnitude).  A tight deadline (the original 10-15 s)
// spuriously failed under heavy CPU contention when the whole suite ran concurrently.
jest.setTimeout(120_000);
const HANG_GUARD_MS = 60_000;   // fixed decode ≪ 1 s; a real hang is minutes.

/** A fully *diagonal* MSA of N sequences × L residues: every residue sits in its
 *  own single-residue column (nothing is aligned to anything).  `order` controls
 *  the column ordering — all are valid MSAs (each sequence's residues ascend), but
 *  the relative order of the N·L independent singletons is exactly what makes the
 *  frontier lattice combinatorial.  This is the worst case for the decoder. */
function diagonalMSA(N: number, L: number, order: 'block' | 'interleave' | 'reverse'): MSA {
  const cells: { i: number; j: number }[] = [];
  if (order === 'block') {
    for (let i = 0; i < N; i++) for (let j = 0; j < L; j++) cells.push({ i, j });
  } else if (order === 'interleave') {
    for (let j = 0; j < L; j++) for (let i = 0; i < N; i++) cells.push({ i, j });
  } else {
    for (let i = N - 1; i >= 0; i--) for (let j = 0; j < L; j++) cells.push({ i, j });
  }
  return cells.map(({ i, j }) => new Map([[i as Node, j as SeqPos]]) as MSAColumn);
}

/** Assert `consensus` is a valid MSA over N sequences of length L: every residue
 *  (i, j) appears in exactly one column, and within each sequence the residues
 *  appear in ascending position order across the column sequence. */
function assertValidMSA(consensus: MSA, N: number, L: number): void {
  const seen: number[][] = Array.from({ length: N }, () => []);
  for (const colMap of consensus) {
    for (const [n, p] of colMap.entries()) seen[n as number].push(p as number);
  }
  for (let i = 0; i < N; i++) {
    expect(seen[i]).toEqual(Array.from({ length: L }, (_, j) => j)); // every pos once, ascending
  }
}

describe('decodeMEA — diffuse-posterior stress / termination', () => {
  test('brutal all-singleton trace (6×30) terminates fast and stays valid — both objectives', () => {
    const N = 6, L = 30;
    const samples = [
      diagonalMSA(N, L, 'block'),
      diagonalMSA(N, L, 'interleave'),
      diagonalMSA(N, L, 'reverse'),
    ];
    for (const obj of ['tcs', 'sps'] as const) {
      const t0 = Date.now();
      const res = decodeMEA(samples, obj);
      const dt = Date.now() - t0;
      expect(dt).toBeLessThan(HANG_GUARD_MS);   // hang guard (pre-fix: minutes toward the 5M-state cap)
      assertValidMSA(res.consensus, N, L);
      expect(res.columnReliabilities.length).toBe(res.consensus.length);
    }
  });

  test('higher-sequence-count diffuse trace (12×30) stays bounded via the size-adapted beam', () => {
    const N = 12, L = 30;
    const samples = [
      diagonalMSA(N, L, 'block'),
      diagonalMSA(N, L, 'interleave'),
      diagonalMSA(N, L, 'reverse'),
    ];
    const t0 = Date.now();
    const res = decodeMEA(samples, 'tcs');
    expect(Date.now() - t0).toBeLessThan(HANG_GUARD_MS);   // hang guard (see top-of-file note)
    assertValidMSA(res.consensus, N, L);
  });

  test('decode is deterministic on a diffuse trace (same input → identical consensus)', () => {
    const N = 8, L = 24;
    const samples = [diagonalMSA(N, L, 'block'), diagonalMSA(N, L, 'interleave')];
    const a = decodeMEA(samples, 'tcs');
    const b = decodeMEA(samples, 'tcs');
    const keyOf = (m: MSA) => m.map(c => Array.from(c.entries()).sort((x, y) => x[0] - y[0]).map(([n, p]) => `${n}:${p}`).join('|')).join(',');
    expect(keyOf(a.consensus)).toBe(keyOf(b.consensus));
  });

  test('a peaked posterior (all samples agree) is decoded exactly — beam does not perturb easy cases', () => {
    // Two sequences fully aligned column-for-column, repeated: one confident MSA.
    const aligned: MSA = Array.from({ length: 12 }, (_, j) => new Map([[0 as Node, j as SeqPos], [1 as Node, j as SeqPos]]) as MSAColumn);
    const res = decodeMEA([aligned, aligned, aligned], 'tcs');
    expect(res.consensus.length).toBe(12);
    for (let j = 0; j < 12; j++) {
      expect(res.consensus[j].get(0 as Node)).toBe(j);
      expect(res.consensus[j].get(1 as Node)).toBe(j);
      expect(res.columnReliabilities[j]).toBeCloseTo(1.0, 9); // every column in every sample
    }
  });
});
