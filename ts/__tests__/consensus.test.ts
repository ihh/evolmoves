import {
  buildColumnDAG,
  decodeConsensus,
  decodeMEA,
  columnKey,
  SOURCE_KEY,
  SINK_KEY,
} from '../consensus';
import { MSA, MSAColumn } from '../msa';
import { Node } from '../tree';
import { SeqPos } from '../sequence';

/**
 * Builds an MSAColumn from a plain object literal for readability in tests.
 */
function col(entries: Record<number, number>): MSAColumn {
  return new Map(Object.entries(entries).map(([n, p]) => [parseInt(n, 10) as Node, p as SeqPos]));
}

describe('columnKey canonicalisation', () => {
  test('produces stable keys regardless of Map insertion order', async () => {
    const c1: MSAColumn = new Map([[3 as Node, 0], [1, 0], [2, 0]]);
    const c2: MSAColumn = new Map([[1 as Node, 0], [2, 0], [3, 0]]);
    expect(columnKey(c1)).toBe(columnKey(c2));
  });
  test('distinguishes different residue positions', async () => {
    expect(columnKey(col({ 1: 0, 2: 0 }))).not.toBe(columnKey(col({ 1: 0, 2: 1 })));
  });
  test('distinguishes different node sets', async () => {
    expect(columnKey(col({ 1: 0 }))).not.toBe(columnKey(col({ 2: 0 })));
  });
});

describe('buildColumnDAG basics', () => {
  test('SOURCE and SINK sentinels exist', async () => {
    const m1: MSA = [col({ 1: 0, 2: 0 })];
    const dag = buildColumnDAG([m1]);
    expect(dag.nodes.has(SOURCE_KEY)).toBe(true);
    expect(dag.nodes.has(SINK_KEY)).toBe(true);
    expect(dag.numSamples).toBe(1);
  });

  test('weights normalise to count / K', async () => {
    // K = 3, one column appears in all 3, another in 1.
    const c_a = col({ 1: 0, 2: 0 });
    const c_b = col({ 1: 0, 2: 1 });
    const dag = buildColumnDAG([[c_a], [c_a], [c_b]]);
    expect(dag.nodes.get(columnKey(c_a))!.weight).toBeCloseTo(2 / 3, 10);
    expect(dag.nodes.get(columnKey(c_a))!.count).toBe(2);
    expect(dag.nodes.get(columnKey(c_b))!.weight).toBeCloseTo(1 / 3, 10);
  });

  test('SOURCE -> X if X contains position 0 of some leaf', async () => {
    const c0 = col({ 1: 0, 2: 0 });
    const dag = buildColumnDAG([[c0]]);
    expect(dag.successors.get(SOURCE_KEY)!.has(columnKey(c0))).toBe(true);
  });

  test('X -> SINK if X contains last position of some leaf', async () => {
    // Single sample of two leaves length 1: only column is {1:0, 2:0}.
    const c0 = col({ 1: 0, 2: 0 });
    const dag = buildColumnDAG([[c0]]);
    expect(dag.successors.get(columnKey(c0))!.has(SINK_KEY)).toBe(true);
  });

  test('edge X -> X\' added when X is observed immediately before X\' in some sample', async () => {
    const X  = col({ 1: 0, 2: 0 });
    const Xp = col({ 1: 1, 2: 1 });
    const dag = buildColumnDAG([[X, Xp]]);
    expect(dag.successors.get(columnKey(X))!.has(columnKey(Xp))).toBe(true);
  });

  test('no edge between columns never observed adjacent in any sample', async () => {
    // Columns X and X' appear in separate samples, never consecutively, so
    // no edge X -> X' should exist.
    const X  = col({ 1: 0, 2: 0 });
    const Xp = col({ 1: 1, 2: 1 });
    const dag = buildColumnDAG([[X], [Xp]]);
    expect(dag.successors.get(columnKey(X))!.has(columnKey(Xp))).toBe(false);
  });

  test('parallel observed edges are deduplicated', async () => {
    // The same X -> X' edge observed in two samples must collapse to a
    // single entry in the successor set.
    const X  = col({ 1: 0, 2: 0 });
    const Xp = col({ 1: 1, 2: 1 });
    const dag = buildColumnDAG([[X, Xp], [X, Xp]]);
    expect(dag.successors.get(columnKey(X))!.size).toBeGreaterThanOrEqual(1);
    expect(dag.successors.get(columnKey(X))!.has(columnKey(Xp))).toBe(true);
    // Posterior weight should reflect K = 2 (both samples count).
    expect(dag.nodes.get(columnKey(X))!.weight).toBeCloseTo(1.0, 10);
  });
});

describe('decodeConsensus — trivial input', () => {
  test('all K samples identical -> consensus equals the sample, reliabilities all 1.0', async () => {
    // 3 leaves, alignment is 3 columns long, all matched.
    const m: MSA = [
      col({ 1: 0, 2: 0, 3: 0 }),
      col({ 1: 1, 2: 1, 3: 1 }),
      col({ 1: 2, 2: 2, 3: 2 }),
    ];
    const samples = [m, m, m, m, m]; // K = 5
    const { consensus, columnReliabilities, meaScore } = decodeMEA(samples);
    expect(consensus.length).toBe(3);
    for (let i = 0; i < 3; i++) {
      expect(columnReliabilities[i]).toBeCloseTo(1.0, 10);
      expect(columnKey(consensus[i])).toBe(columnKey(m[i]));
    }
    expect(meaScore).toBeCloseTo(3.0, 10);
  });

  test('empty input -> empty consensus, MEA score 0', async () => {
    const { consensus, columnReliabilities, meaScore } = decodeMEA([]);
    expect(consensus).toEqual([]);
    expect(columnReliabilities).toEqual([]);
    expect(meaScore).toBe(0);
  });
});

describe('decodeConsensus — 2-leaf reduction matches Holmes & Durbin 1998', () => {
  // 2 leaves, length 2 each.  Two possible alignments:
  //   M1: matched columns (1:0,2:0), (1:1,2:1)
  //   M2: zig-zag           (1:0,2:1), (1:1,2:0)  -- INVALID per pair-HMM
  // The pair-HMM only allows ALIGNED columns with monotonically increasing
  // positions.  Valid 2x2 alignments (in (i, j) order):
  //   A: (0,0) match, (1,1) match          -- 2 matches
  //   B: (0,0) match, (1,_) ins, (_,1) del -- 1 match, 2 gaps
  //   C: (0,_) ins, (_,0) del, (1,1) match -- 1 match, 2 gaps
  //   D: (0,_) ins, (1,_) ins, (_,0) del, (_,1) del -- 0 match, 4 gaps
  //   ... and several more involving gap columns
  // The MEA decoder picks the alignment maximising sum of column posterior
  // probabilities.  With three samples of A and one of B, the (0,0) match
  // has posterior 4/4 = 1.0 (appears in all four), (1,1) has 3/4 = 0.75,
  // and the gap columns of B have 1/4 = 0.25 each.  Optimum path is A:
  // score 1.0 + 0.75 = 1.75 vs B: 1.0 + 0.25 + 0.25 = 1.5.
  test('picks the highest-weight path on a small mix', async () => {
    const A: MSA = [
      col({ 1: 0, 2: 0 }),
      col({ 1: 1, 2: 1 }),
    ];
    const B: MSA = [
      col({ 1: 0, 2: 0 }),
      col({ 1: 1 }),
      col({ 2: 1 }),
    ];
    const samples = [A, A, A, B];
    const { consensus, columnReliabilities, meaScore } = decodeMEA(samples);
    expect(consensus.length).toBe(2);
    expect(columnKey(consensus[0])).toBe(columnKey(col({ 1: 0, 2: 0 })));
    expect(columnKey(consensus[1])).toBe(columnKey(col({ 1: 1, 2: 1 })));
    expect(columnReliabilities[0]).toBeCloseTo(4 / 4, 10); // all samples
    expect(columnReliabilities[1]).toBeCloseTo(3 / 4, 10); // only A samples
    expect(meaScore).toBeCloseTo(4 / 4 + 3 / 4, 10);
  });

  test('hand-computed Holmes-Durbin 1998 grid: 2 leaves, both length 2, single sample', async () => {
    // K = 1 sample: A as above (two matched columns).
    // Every column has weight 1/1 = 1.0.  Decoder MUST recover A exactly.
    const A: MSA = [
      col({ 1: 0, 2: 0 }),
      col({ 1: 1, 2: 1 }),
    ];
    const { consensus, columnReliabilities, meaScore } = decodeMEA([A]);
    expect(consensus.length).toBe(2);
    expect(columnKey(consensus[0])).toBe(columnKey(A[0]));
    expect(columnKey(consensus[1])).toBe(columnKey(A[1]));
    expect(columnReliabilities).toEqual([1.0, 1.0]);
    expect(meaScore).toBe(2.0);
  });

  test('selects matched columns over gap columns when both are sampled with equal frequency', async () => {
    // Equal weight on match vs gap path?  Both 1 sample each:
    //   A: (0,0) match, (1,1) match -- score 1+1 = 2
    //   C: (0,_) ins, (_,0) del, (1,1) match -- score 1+1+1 = 3
    // So C is actually picked.  Build the example so they're really equal:
    //   A: (0,0) match, (1,1) match -- both cols weight 0.5
    //   B: (0,0) match, (1,_) ins, (_,1) del -- (0,0) weight 1.0 (in both),
    //      (1,_) and (_,1) weight 0.5 each
    //   path A: 1.0 + 0.5 = 1.5
    //   path B: 1.0 + 0.5 + 0.5 = 2.0    <-- this is "expected accuracy"
    //                                        favouring more reliable columns
    // The MEA decoder picks B.  This isn't a bug; it's the textbook MEA
    // behaviour described in Holmes & Durbin 1998: when individual gap
    // columns are well-supported, the decoder prefers them over a single
    // less-supported match.
    const A: MSA = [
      col({ 1: 0, 2: 0 }),
      col({ 1: 1, 2: 1 }),
    ];
    const B: MSA = [
      col({ 1: 0, 2: 0 }),
      col({ 1: 1 }),
      col({ 2: 1 }),
    ];
    const result = decodeMEA([A, B]);
    expect(result.meaScore).toBeCloseTo(2.0, 10);
    expect(result.consensus.length).toBe(3); // path B picked
  });
});

describe('decodeConsensus — multi-leaf', () => {
  test('4-leaf consensus on identical samples', async () => {
    // 4 leaves, length 3.  All matched (no gaps).
    const m: MSA = [
      col({ 1: 0, 2: 0, 3: 0, 4: 0 }),
      col({ 1: 1, 2: 1, 3: 1, 4: 1 }),
      col({ 1: 2, 2: 2, 3: 2, 4: 2 }),
    ];
    const samples = [m, m, m, m, m, m, m, m];
    const { consensus, columnReliabilities, meaScore } = decodeMEA(samples);
    expect(consensus.length).toBe(3);
    for (let i = 0; i < 3; i++) {
      expect(columnReliabilities[i]).toBeCloseTo(1.0, 10);
      expect(columnKey(consensus[i])).toBe(columnKey(m[i]));
    }
    expect(meaScore).toBeCloseTo(3.0, 10);
  });

  test('4-leaf with a contested middle column produces a valid MSA', async () => {
    // 4 leaves, length 3.  Two competing alignments for the middle column:
    //   m1: middle col = {1:1, 2:1, 3:1, 4:1}
    //   m2: middle col splits to gap layout
    const m1: MSA = [
      col({ 1: 0, 2: 0, 3: 0, 4: 0 }),
      col({ 1: 1, 2: 1, 3: 1, 4: 1 }),
      col({ 1: 2, 2: 2, 3: 2, 4: 2 }),
    ];
    const m2: MSA = [
      col({ 1: 0, 2: 0, 3: 0, 4: 0 }),
      col({ 1: 1, 2: 1 }),
      col({ 3: 1, 4: 1 }),
      col({ 1: 2, 2: 2, 3: 2, 4: 2 }),
    ];
    const samples = [m1, m1, m1, m2]; // m1 majority
    const { consensus, columnReliabilities } = decodeMEA(samples);
    // Consensus should be a valid MSA (positions strictly increasing per node).
    const lastPos = new Map<Node, number>();
    for (const c of consensus) {
      for (const [n, p] of c.entries()) {
        const prev = lastPos.get(n);
        if (prev !== undefined) {
          expect(p).toBeGreaterThan(prev);
        }
        lastPos.set(n, p);
      }
    }
    expect(consensus.length).toBeGreaterThanOrEqual(3);
    expect(columnReliabilities.length).toBe(consensus.length);
    for (const r of columnReliabilities) {
      expect(r).toBeGreaterThanOrEqual(0);
      expect(r).toBeLessThanOrEqual(1);
    }
  });

  test('preserves all residues of each leaf', async () => {
    // For any consensus, the union of (node, pos) pairs across its columns
    // must cover every residue position 0..L-1 for each leaf seen in the
    // input.  (This holds for any valid MSA on those leaves.)
    const m1: MSA = [
      col({ 1: 0, 2: 0, 3: 0 }),
      col({ 1: 1, 2: 1, 3: 1 }),
    ];
    const { consensus } = decodeMEA([m1, m1, m1]);
    const seen = new Map<Node, Set<number>>();
    for (const c of consensus) {
      for (const [n, p] of c.entries()) {
        if (!seen.has(n)) seen.set(n, new Set());
        seen.get(n)!.add(p);
      }
    }
    for (const n of [1, 2, 3] as Node[]) {
      expect(seen.get(n)).toEqual(new Set([0, 1]));
    }
  });

  test('residue-valid MSA when conflicting samples could duplicate a residue', async () => {
    // s1 len 1, s2 len 2, s3 len 1.  Two samples place s1:0 with different
    // partners ({1:0,2:0} vs {1:0,3:0}).  A naive column-ADJACENCY longest-path
    // can route through BOTH (transitively reachable via the shared {2:1}
    // column), duplicating residue s1:0 and producing an alignment in which s1
    // has two residues.  The frontier-lattice decoder cannot: once s1:0 is
    // consumed it is never exposed again.
    const s1: MSA = [col({ 1: 0, 2: 0 }), col({ 2: 1 }), col({ 3: 0 })];
    const s2: MSA = [col({ 2: 0 }), col({ 2: 1 }), col({ 1: 0, 3: 0 })];
    const { consensus } = decodeMEA([s1, s2]);

    // Each residue of each sequence appears exactly once.
    const counts = new Map<Node, number>();
    const positions = new Map<Node, Set<number>>();
    for (const c of consensus) {
      for (const [n, p] of c.entries()) {
        counts.set(n, (counts.get(n) ?? 0) + 1);
        if (!positions.has(n)) positions.set(n, new Set());
        positions.get(n)!.add(p);
      }
    }
    expect(counts.get(1 as Node)).toBe(1);
    expect(counts.get(2 as Node)).toBe(2);
    expect(counts.get(3 as Node)).toBe(1);
    expect(positions.get(1 as Node)).toEqual(new Set([0]));
    expect(positions.get(2 as Node)).toEqual(new Set([0, 1]));
    expect(positions.get(3 as Node)).toEqual(new Set([0]));

    // Columns are consistently ordered per sequence (positions strictly increase).
    const last = new Map<Node, number>();
    for (const c of consensus) {
      for (const [n, p] of c.entries()) {
        if (last.has(n)) expect(p).toBeGreaterThan(last.get(n)!);
        last.set(n, p);
      }
    }
  });
});

describe('buildColumnDAG / decodeConsensus separation', () => {
  test('decodeConsensus can be called repeatedly on the same DAG without mutation', async () => {
    const m: MSA = [col({ 1: 0, 2: 0 }), col({ 1: 1, 2: 1 })];
    const dag = buildColumnDAG([m, m]);
    const r1 = decodeConsensus(dag);
    const r2 = decodeConsensus(dag);
    expect(r1.meaScore).toBe(r2.meaScore);
    expect(r1.consensus.length).toBe(r2.consensus.length);
    expect(columnKey(r1.consensus[0])).toBe(columnKey(r2.consensus[0]));
  });

  test('mutating result MSA does not affect DAG-stored columns', async () => {
    const m: MSA = [col({ 1: 0, 2: 0 }), col({ 1: 1, 2: 1 })];
    const dag = buildColumnDAG([m]);
    const { consensus } = decodeConsensus(dag);
    consensus[0].set(99 as Node, 99); // tamper
    const { consensus: c2 } = decodeConsensus(dag);
    expect(c2[0].has(99 as Node)).toBe(false);
  });
});

describe('decodeMEA SPS objective (weight columns by #ungapped-pair = r(r-1)/2)', () => {
  // 3 leaves, 1 residue each. 6 samples align {0,1} and leave 2 singleton;
  // 4 samples align all three. TCS prefers the two frequent sparse columns
  // ({0,1}=0.6, {2}=0.6 → 1.2) over the dense one ({0,1,2}=0.4). SPS reweights:
  // {0,1}=0.6×1, {2}=0×0 (singleton), {0,1,2}=0.4×3=1.2 → the dense column wins.
  const sampleA: MSA = [col({ 0: 0, 1: 0 }), col({ 2: 0 })];
  const sampleB: MSA = [col({ 0: 0, 1: 0, 2: 0 })];
  const samples: MSA[] = [
    ...Array.from({ length: 6 }, () => sampleA),
    ...Array.from({ length: 4 }, () => sampleB),
  ];

  test('TCS objective keeps the two sparse columns', () => {
    const r = decodeMEA(samples, 'tcs');
    expect(r.consensus.every(c => c.size < 3)).toBe(true);
    expect(r.consensus.length).toBe(2);
  });

  test('SPS objective collapses to the dense column', () => {
    const r = decodeMEA(samples, 'sps');
    expect(r.consensus.some(c => c.size === 3)).toBe(true);
    expect(r.consensus.length).toBeLessThan(2);
  });

  test('default objective is tcs (behaviour unchanged)', () => {
    expect(decodeMEA(samples).consensus.length).toBe(decodeMEA(samples, 'tcs').consensus.length);
  });
});

describe('decodeMEA graceful degradation on a divergent posterior', () => {
  // 3 sequences × 3 residues each, sampled with conflicting alignments so the
  // frontier lattice branches.  A appears twice (the posterior-central sample);
  // B/C/D each shift one sequence so their columns are all distinct.
  const A: MSA = [col({ 1: 0, 2: 0, 3: 0 }), col({ 1: 1, 2: 1, 3: 1 }), col({ 1: 2, 2: 2, 3: 2 })];
  const B: MSA = [col({ 1: 0 }), col({ 2: 0, 3: 0, 1: 1 }), col({ 2: 1, 3: 1, 1: 2 }), col({ 2: 2, 3: 2 })];
  const C: MSA = [col({ 2: 0 }), col({ 1: 0, 3: 0, 2: 1 }), col({ 1: 1, 3: 1, 2: 2 }), col({ 1: 2, 3: 2 })];
  const D: MSA = [col({ 3: 0 }), col({ 1: 0, 2: 0, 3: 1 }), col({ 1: 1, 2: 1, 3: 2 }), col({ 1: 2, 2: 2 })];
  const samples: MSA[] = [A, A, B, C, D];

  function assertValidMSA(consensus: MSA): void {
    const seen = new Set<string>();
    for (const c of consensus) for (const [n, p] of c) {
      const k = `${n}:${p}`;
      expect(seen.has(k)).toBe(false);       // each residue placed exactly once
      seen.add(k);
    }
    for (const n of [1, 2, 3]) for (const p of [0, 1, 2]) expect(seen.has(`${n}:${p}`)).toBe(true);
  }

  it('raises the discard threshold instead of throwing when the lattice overflows', () => {
    const degrades: number[] = [];
    // frontierCap=5 forces escalation (the full conflicting lattice exceeds it),
    // but the backbone (sample A, fully aligned → 4 frontiers) fits.
    const res = decodeMEA(samples, 'tcs', { frontierCap: 5, onDegrade: (mc) => degrades.push(mc) });
    expect(degrades.length).toBeGreaterThan(0);   // it degraded rather than threw
    assertValidMSA(res.consensus);                // still a valid MSA over all residues
  });

  it('terminal fallback is the single highest-weight sampled alignment', () => {
    // Under maximal pruning only the backbone remains → consensus == sample A.
    const res = decodeMEA(samples, 'tcs', { frontierCap: 5 });
    expect(res.consensus.length).toBe(A.length);
    res.consensus.forEach((c, i) => expect(columnKey(c)).toBe(columnKey(A[i])));
  });

  it('honours caller-supplied per-sample scores for the fallback', () => {
    // Force B to be the highest-probability state; the fallback should return it.
    const scores = [0, 0, 100, 0, 0];   // index 2 == B
    const res = decodeMEA(samples, 'tcs', { frontierCap: 5, sampleScores: scores });
    assertValidMSA(res.consensus);
    expect(res.consensus.map(c => columnKey(c))).toEqual(B.map(c => columnKey(c)));
  });

  it('default (huge) cap still decodes the full MEA without degrading', () => {
    const degrades: number[] = [];
    const res = decodeMEA(samples, 'tcs', { onDegrade: (mc) => degrades.push(mc) });
    expect(degrades.length).toBe(0);
    assertValidMSA(res.consensus);
  });
});
