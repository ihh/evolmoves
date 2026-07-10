/**
 * Increment 2 — the Lemey trait-CTMC (a trait-LIKELIHOOD factor) COMPOSES with the MASCO structured
 * coalescent (a genealogy-PRIOR).  They own DIFFERENT factors — like a substitution factor + a tree
 * prior — so both should score their own contribution on the SAME timed tree.
 *
 * The subtlety this test pins: the two must read DISTINCT leaf-annotation kinds.  MASCO owns
 * 'phylogeography.deme' (the deme structuring the genealogy); the trait CTMC here reads a separate
 * 'trait.host' annotation.  We verify (a) single tree-prior ownership (only MASCO), (b) both terms'
 * logProb + the trait likelihood factor are finite and independently sensitive to their OWN
 * parameters, and (c) the combined extra carries both terms' slots.
 */
import { makeBranchKey, BranchKey, Node, Tree } from '../tree';
import { History } from '../history';
import { PairwiseAlignmentMap } from '../pairalign';
import { ChainState, StateSlot, validateTreePriorOwnership } from '../priors';
import { nodeTimesStateSlot, clockRatesStateSlot, rootStateSlot } from '../tree-state';
import { mascotTerm, MASCOT_NE_SLOT } from '../phylogeo/mascot';
import { traitCTMCTerm, TRAIT_RATE_SLOT } from '../phylogeo/trait-ctmc';
import { seededRNG } from '../rng';

// 3-leaf timed tree ((A,B)P, C)R.
const A = 0, B = 1, C = 2, P = 3, R = 4;
const tree: Tree = new Set<BranchKey>([makeBranchKey(A, P), makeBranchKey(B, P), makeBranchKey(P, R), makeBranchKey(C, R)]);
const root: Node = R;
const nodeTimes = new Map<Node, number>([[A, 0], [B, 0], [C, 0], [P, 0.4], [R, 1.0]]);

/** History carrying BOTH the MASCO deme annotation AND the distinct trait-CTMC annotation. */
function history(): History {
  const branchLength = new Map<BranchKey, number>();
  for (const bk of tree) branchLength.set(bk, 0.5);
  return {
    pairwise: new PairwiseAlignmentMap(), tree, branchLength,
    nodeName: {
      nodeToName: new Map([[A, 'A'], [B, 'B'], [C, 'C']]),
      nameToNode: new Map([['A', A], ['B', B], ['C', C]]),
    },
    seqs: new Map(), seqLen: new Map(),
    leafAnnotations: new Map<string, Map<Node, unknown>>([
      ['phylogeography.deme', new Map<Node, unknown>([[A, 'us'], [B, 'uk'], [C, 'us']])],
      ['trait.host', new Map<Node, unknown>([[A, 'bat'], [B, 'human'], [C, 'human']])],
    ]),
  };
}

function mode2(extra: Map<string, StateSlot>): Map<string, StateSlot> {
  const m = new Map(extra);
  m.set('tree.nodeTimes', nodeTimesStateSlot(nodeTimes));
  const cr = new Map<BranchKey, number>(); for (const bk of tree) cr.set(bk, 1.0);
  m.set('tree.clockRates', clockRatesStateSlot(cr));
  m.set('tree.root', rootStateSlot(root));
  return m;
}

describe('trait-CTMC × MASCO composition', () => {
  const masco = mascotTerm({ demes: ['us', 'uk'] });                                    // owns phylogeography.deme
  const trait = traitCTMCTerm({ states: ['bat', 'human'], annotationKind: 'trait.host' }); // owns trait.host
  const h = history();

  function combinedExtra(): Map<string, StateSlot> {
    // Seed both terms' slots into one extra (registration order — the runner does the same).
    const rng = seededRNG(7);
    const e = new Map<string, StateSlot>();
    for (const t of [masco, trait]) for (const [k, v] of t.sampleInitial!(rng, { history: h, extra: e })) e.set(k, v);
    return mode2(e);
  }

  test('(1) exactly ONE term owns the tree prior (MASCO); ownership validation passes', () => {
    expect(masco.ownsTreePrior).toBe(true);
    expect(trait.ownsTreePrior).toBeFalsy();
    expect(() => validateTreePriorOwnership([masco, trait])).not.toThrow();
  });

  test('(2) both terms seed their slots; combined extra carries deme sizes + trait rate', () => {
    const e = combinedExtra();
    expect(e.has(MASCOT_NE_SLOT)).toBe(true);
    expect(e.has(TRAIT_RATE_SLOT)).toBe(true);
  });

  test('(3) both factors score finite: MASCO genealogy density + trait param prior + trait likelihood', async () => {
    const e = combinedExtra();
    const st: ChainState = { history: h, extra: e };
    const mascoLp = masco.logProb(st);
    const traitLp = trait.logProb(st);   // trait PARAM priors (Dir + Gamma)
    expect(Number.isFinite(mascoLp)).toBe(true);
    expect(Number.isFinite(traitLp)).toBe(true);
    // The trait DATA likelihood is a 'trait-ctmc' likelihood-factor override.
    const traitFactor = trait.likelihoodFactorOverrides!.get('trait-ctmc')!;
    const traitLL = await traitFactor(h, undefined as any, e);
    expect(Number.isFinite(traitLL)).toBe(true);
  });

  test('(4) each factor responds ONLY to its own parameters (orthogonal factors)', async () => {
    const e = combinedExtra();
    const st: ChainState = { history: h, extra: e };
    const mascoBase = masco.logProb(st);
    const traitFactor = trait.likelihoodFactorOverrides!.get('trait-ctmc')!;
    const traitBase = await traitFactor(h, undefined as any, e);

    // Perturb the MASCO deme sizes: the genealogy density moves, the trait likelihood does NOT.
    const e2 = new Map(e);
    const Ne = (e.get(MASCOT_NE_SLOT)!.value as number[]).slice(); Ne[0] *= 3;
    e2.set(MASCOT_NE_SLOT, { kind: 'RealArray', value: Ne });
    expect(masco.logProb({ history: h, extra: e2 })).not.toBeCloseTo(mascoBase, 6);
    expect(await traitFactor(h, undefined as any, e2)).toBeCloseTo(traitBase, 12);

    // Perturb the trait clock rate: the trait likelihood moves, the MASCO density does NOT.
    const e3 = new Map(e);
    e3.set(TRAIT_RATE_SLOT, { kind: 'RealArray', value: [(e.get(TRAIT_RATE_SLOT)!.value as number[])[0] * 4] });
    expect(await traitFactor(h, undefined as any, e3)).not.toBeCloseTo(traitBase, 6);
    expect(masco.logProb({ history: h, extra: e3 })).toBeCloseTo(mascoBase, 12);
  });
});
