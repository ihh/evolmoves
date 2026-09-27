/**
 * DP-6 "real S-1" pinned-pair realign — the `proposeRealignAnchors` hook (Extension H) +
 * its end-to-end partition invariance (`\secref{tkfdp-column-changing}` "Pinned-pair realign").
 *
 * The hook confines `alignBranch` to the singleton interior between two coupled MATCH pins, so
 * the realign maps singletons→singletons and the cap-2 partition is INVARIANT — no re-seat, no
 * cap-2 decline.  Here: (1) the hook returns the env-proposer pair on a branch with a span and
 * `null` on one without; the uniform selection density is `−log(nSpans)`; (2) a chain with
 * pinnedRealign ON + only `alignBranch` live keeps the pair structure fixed across the run
 * (strictMoves ⇒ any orphaned/invalid relabel would throw); (3) OFF ⇒ the hook is absent.
 */
import { runMCMC, MCMCConfig } from '../mcmc-runner';
import { columnCRPCap2Prior } from '../cluster/column-crp';
import { parseTreeAndMSA } from '../history';
import { DenseRateMatrix, BlockyRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { TKF92Params } from '../tkf';
import { seededRNG } from '../rng';
import { ChainState, StateSlot } from '../priors';
import { Node, parseBranch } from '../tree';
import { ColumnNodes } from '../msa';
import { buildClusterContext, pairClusterId, partitionSummaryFromSlot } from '../cluster/cluster-likelihood';
import { BuildMSA } from '../history';

const dna: Alphabet = ['A', 'C', 'G', 'T'];
function reversibleDNA(pi: number[], rho: number[][]): DenseRateMatrix {
  const Q = new DenseRateMatrix(createDummyAlphabetMapping(dna), pi);
  for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) Q.setRate(i, j, rho[i][j] * pi[j]);
  Q.setNegativeDiagonal();
  return Q;
}
const Q0 = reversibleDNA([0.15, 0.30, 0.35, 0.20], [[0, 2.5, 0.6, 0.9], [2.5, 0, 1.1, 4.0], [0.6, 1.1, 0, 0.7], [0.9, 4.0, 0.7, 0]]);
const Q1 = reversibleDNA([0.30, 0.20, 0.25, 0.25], [[0, 1.0, 3.0, 0.5], [1.0, 0, 0.8, 2.2], [3.0, 0.8, 0, 1.4], [0.5, 2.2, 1.4, 0]]);
const blocky = new BlockyRateMatrix([Q0, Q1], [0.5, 0.5]);
const base: TKF92Params = { sub: blocky, indel: { lambda: 0.08, mu: 0.10, r: 0.4 } };
const initH = [[0.6, -0.8, 0.3, 0.0], [-0.8, 0.5, 0.0, 0.7], [0.3, 0.0, 0.4, -0.6], [0.0, 0.7, -0.6, 0.5]];

// 3 leaves, 6 gap-free columns — every column is present at every leaf, so each is a MATCH on
// every branch (the simplest pinned-realign fixture).  Couple columns 0 and 2 (singleton col 1
// strictly between them) ⇒ exactly one realignable span, on every branch.
const seqs = new Map<string, string>([
  ['A', 'ACGTAC'], ['B', 'ACGTAA'], ['C', 'AGGTAC'],
  ['X', '******'], ['Y', '******'],
]);
const history = parseTreeAndMSA('((A:0.25,B:0.30)X:0.20,C:0.28)Y;', seqs as never, dna).history;

/** A starting `extra` with columns 0 and 2 paired (everything else singleton). */
function pairedExtra(): { extra: Map<string, StateSlot>; k0: string; k2: string } {
  const ctx = buildClusterContext(history);
  const k0 = ctx.colHash.get(ctx.msa[0])!, k2 = ctx.colHash.get(ctx.msa[2])!;
  const term = columnCRPCap2Prior(base, { initH, alphaZ: 1.4, pinnedRealign: true });
  const extra = term.sampleInitial(seededRNG(1), { history, extra: new Map() });
  const cid = pairClusterId(k0, k2);
  extra.set('column.partition', { kind: 'StringMap', value: new Map([[k0, cid], [k2, cid]]) });
  return { extra, k0, k2 };
}

/** A branch on which both pin columns (0 and 2) are matches (present at both endpoints). */
function branchWithSpan(): [Node, Node] {
  const ctx = buildClusterContext(history);
  const n0 = ColumnNodes(ctx.msa[0]), n2 = ColumnNodes(ctx.msa[2]);
  for (const bk of history.tree) {
    const [u, v] = parseBranch(bk);
    if (n0.has(u) && n0.has(v) && n2.has(u) && n2.has(v)) return [u, v];
  }
  throw new Error('test fixture: no branch with both pins as matches');
}

describe('pinned-realign hook (proposeRealignAnchors, Extension H)', () => {
  const term = columnCRPCap2Prior(base, { initH, alphaZ: 1.4, pinnedRealign: true });

  test('absent unless opted in', () => {
    expect(columnCRPCap2Prior(base, { initH }).proposeRealignAnchors).toBeUndefined();
    expect(term.proposeRealignAnchors).toBeDefined();
  });

  test('returns env-proposers on a branch with a span; the anchors are the two pins; density = −log(nSpans)', () => {
    const { extra } = pairedExtra();
    const state: ChainState = { history, extra };
    const [u, v] = branchWithSpan();
    const region = new Set<Node>([u, v]);
    const ep = term.proposeRealignAnchors!(state, region, seededRNG(3));
    expect(ep).not.toBeNull();
    const guide = BuildMSA(history);
    const anchors = ep!.proposeEnvCoords(seededRNG(4), guide, region);
    expect(anchors).not.toBeNull();
    // the resolved anchors are guideMSA columns whose coord-keys are the two pins
    const ctx = buildClusterContext(history, guide);
    if (!Array.isArray(anchors)) throw new Error('expected a 2-anchor pinned-realign span');
    const [cL, cR] = anchors;
    const keys = new Set([ctx.colHash.get(cL)!, ctx.colHash.get(cR)!]);
    const { k0, k2 } = pairedExtra();
    expect(keys).toEqual(new Set([k0, k2]));
    // exactly one span ⇒ uniform selection density −log(1) = 0
    expect(ep!.logEnvCoordsProposalProb(guide, region, anchors)).toBeCloseTo(0, 12);
  });

  test('env-density is partition-determined (cancels forward/reverse when nSpans is invariant)', () => {
    // The reverse density is the SAME function of the MSA; with the partition (hence nSpans)
    // invariant, AlignSubtree's `q(env|h') − q(env|h)` = (−log nSpans) − (−log nSpans) = 0.
    const { extra } = pairedExtra();
    const state: ChainState = { history, extra };
    const region = new Set<Node>(branchWithSpan());
    const ep = term.proposeRealignAnchors!(state, region, seededRNG(5))!;
    const guide = BuildMSA(history);
    // Two independent BuildMSA calls (distinct column objects, identical content): same nSpans.
    expect(ep.logEnvCoordsProposalProb(BuildMSA(history), region, null))
      .toBeCloseTo(ep.logEnvCoordsProposalProb(guide, region, null), 12);
  });

  test('returns null for a region with no realignable span (all-singleton partition)', () => {
    const term2 = columnCRPCap2Prior(base, { initH, alphaZ: 1.4, pinnedRealign: true });
    const extra = term2.sampleInitial(seededRNG(1), { history, extra: new Map() }); // all singletons
    const region = new Set<Node>(branchWithSpan());
    expect(term2.proposeRealignAnchors!({ history, extra }, region, seededRNG(6))).toBeNull();
    // and a non-branch region is rejected outright
    expect(term2.proposeRealignAnchors!({ history, extra }, new Set([0, 1, 2]), seededRNG(7))).toBeNull();
  });
});

describe('pinned-realign end-to-end (partition invariance)', () => {
  test('pinnedRealign ON + only alignBranch live ⇒ the pair structure is preserved across the run', async () => {
    const { extra } = pairedExtra();
    const term = columnCRPCap2Prior(base, {
      initH, alphaZ: 1.4, pinnedRealign: true,
      reassignWeight: 0, pottsSlideWeight: 0, alphaZWeight: 0,   // ISOLATE alignBranch: no move may change the partition but S-1
    });
    const config: MCMCConfig = {
      seed: 17, params: base, numIterations: 150, subtreeExpansionProb: 0.5,
      bandWidth: Infinity, strictMoves: true,
      priorTerms: [term],
      resumeExtra: extra,            // seed the paired starting partition (skips sampleInitial)
      moveWeights: { alignBranch: 5 } as MCMCConfig['moveWeights'],
    };
    const result = await runMCMC(history, config);
    expect(result.acceptanceCounts.alignBranch.proposed).toBeGreaterThan(0);
    // The cap-2 partition is INVARIANT under pinned realign: exactly one pair throughout (no
    // reassign runs, and S-1 maps singletons→singletons).  strictMoves ⇒ any orphaned/invalid
    // relabel would already have thrown.
    const finalPartition = result.finalExtra.get('column.partition')!.value as Map<string, string>;
    const ctxFinal = buildClusterContext(result.finalHistory, BuildMSA(result.finalHistory));
    expect(partitionSummaryFromSlot(finalPartition, ctxFinal).P).toBe(1);
  });
});


test('zero reverse-support pinned node realign rejects before relabeling coupled columns', async () => {
  const alphabet = ['0', '1'];
  const matrix = (pi: number[], rate: number) => {
    const q = new DenseRateMatrix(createDummyAlphabetMapping(alphabet), pi);
    q.setRate(0, 1, rate * pi[1]); q.setRate(1, 0, rate * pi[0]); q.setNegativeDiagonal();
    return q;
  };
  const params: TKF92Params = {
    sub: new BlockyRateMatrix([matrix([0.55, 0.45], 1.3), matrix([0.4, 0.6], 2.1)], [0.5, 0.5]),
    indel: { lambda: 0.35, mu: 0.4, r: 0.5 },
  };
  const h = parseTreeAndMSA('((A:0.5,B:0.5)P:0.3,C:0.5)R;',
    new Map([['A', '011110'], ['B', '011--0'], ['C', '011--0'], ['P', '******'], ['R', '******']]) as never, alphabet).history;
  const term = columnCRPCap2Prior(params, { initH: [[0.5, -0.7], [-0.7, 0.5]],
    alphaZ: 1.4, pinnedRealign: true, reassignWeight: 0, pottsSlideWeight: 0, alphaZWeight: 0 });
  const extra = term.sampleInitial(seededRNG(1), { history: h, extra: new Map() });
  const ctx = buildClusterContext(h);
  const first = ctx.colHash.get(ctx.msa[0])!, last = ctx.colHash.get(ctx.msa[ctx.msa.length - 1])!;
  const cid = pairClusterId(first, last);
  const partition = new Map([[first, cid], [last, cid]]);
  extra.set('column.partition', { kind: 'StringMap', value: partition });
  let samples = 0, accepted = 0;
  const result = await runMCMC(h, { seed: 4242, params, numIterations: 100,
    subtreeExpansionProb: 0.5, bandWidth: Infinity, strictMoves: true,
    priorTerms: [term], resumeExtra: extra, moveWeights: { alignNode: 1 } as MCMCConfig['moveWeights'],
    onSampleState: (current, currentExtra, _iter, _move, acc) => {
      samples++; if (acc) accepted++;
      const currentCtx = buildClusterContext(current);
      const keys = new Set(currentCtx.msa.map(c => currentCtx.colHash.get(c)!));
      const currentPartition = currentExtra.get('column.partition')!.value as Map<string, string>;
      expect(currentPartition.size).toBe(2);
      for (const k of currentPartition.keys()) expect(keys.has(k)).toBe(true);
    },
  });
  expect(samples).toBe(100);
  expect(accepted).toBeGreaterThan(0);
  expect(accepted).toBeLessThan(100);
  expect(result.logLikelihoods.length).toBeGreaterThan(0);
  expect(result.logLikelihoods.every(Number.isFinite)).toBe(true);
  expect([...partition]).toEqual([[first, cid], [last, cid]]);
});
