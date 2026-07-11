// F1.7 Electric Monk (fixed-alignment profile; formerly "BEAST fast mode") —
// the declarative move-disable seam + the indel-off override term.
//
// Electric Monk disables every RE-ALIGNING move (alignment moves + realigning topology
// moves) + sliceBranch, while KEEPING the non-realigning topology moves (a BEAST-style
// run searches topology) and the branch-length / substitution-parameter moves.  The
// disabled set is DECLARED on the plugin descriptor (`PluginDescriptor.disablesMoves`),
// which must EQUAL the effect-derived canonical set `ELECTRIC_MONK_DISABLED_MOVES`.
import {
    ALIGNMENT_MOVES, REALIGNING_TOPOLOGY_MOVES, ELECTRIC_MONK_DISABLED_MOVES,
    MCMCMoveWeights,
} from '../mcmc-runner';
import { factorPluginRegistry } from '../factor-registry';
import { electricMonkIndelTarget } from '../substmodels/electric-monk';

const electricMonkDesc = factorPluginRegistry.find((p) => p.name === 'electric-monk')!;

describe('F1.7 Electric Monk — disabled move set', () => {
    test('the canonical set disables all re-aligning moves', () => {
        for (const m of ALIGNMENT_MOVES) expect(ELECTRIC_MONK_DISABLED_MOVES).toContain(m);
        for (const m of REALIGNING_TOPOLOGY_MOVES) expect(ELECTRIC_MONK_DISABLED_MOVES).toContain(m);
        expect(ELECTRIC_MONK_DISABLED_MOVES).toContain('sliceBranch');
    });

    test('the canonical set KEEPS the non-realigning topology + branch-length moves (tree search)', () => {
        const kept: (keyof MCMCMoveWeights)[] = [
            'pruneGraft', 'nni', 'slideNode', 'timeValidSlide', 'treeScale', 'branchSlide',
        ];
        for (const m of kept) expect(ELECTRIC_MONK_DISABLED_MOVES).not.toContain(m);
    });

    // ★ The membership pin the re-architecture requires: the descriptor's declarative
    // `disablesMoves` must EQUAL the effect-derived canonical `ELECTRIC_MONK_DISABLED_MOVES`
    // (a superset-both-ways set equality), so a newly-added realigning move (caught by the
    // effect-class derivation) forces the descriptor to be updated.
    test('★ descriptor.disablesMoves === ELECTRIC_MONK_DISABLED_MOVES (membership pin)', () => {
        const declared = new Set(electricMonkDesc.disablesMoves ?? []);
        const canonical = new Set<string>(ELECTRIC_MONK_DISABLED_MOVES);
        expect([...declared].sort()).toEqual([...canonical].sort());
    });

    test('emulates the run-analysis zeroing: realigning moves → 0, tree/length moves survive', () => {
        // Mirror run-analysis.ts: start from all-on weights, zero the descriptor's declared set.
        const weights: Partial<Record<keyof MCMCMoveWeights, number>> = {
            alignSubtree: 1, alignBranch: 1, alignNode: 1,
            pruneGraftAlign: 1, nniAlign: 1, reattachMtm: 1, batchReattach: 1, slideNodeAlign: 1,
            sliceBranch: 1,
            pruneGraft: 1, nni: 1, slideNode: 1, treeScale: 1, branchSlide: 1,
        };
        for (const k of (electricMonkDesc.disablesMoves ?? []) as (keyof MCMCMoveWeights)[]) weights[k] = 0;
        // Every re-aligning move is now zero.
        expect(weights.alignSubtree).toBe(0);
        expect(weights.alignBranch).toBe(0);
        expect(weights.alignNode).toBe(0);
        expect(weights.pruneGraftAlign).toBe(0);
        expect(weights.nniAlign).toBe(0);
        expect(weights.reattachMtm).toBe(0);
        expect(weights.batchReattach).toBe(0);
        expect(weights.sliceBranch).toBe(0);
        // Tree-search + branch-length moves survive.
        expect(weights.pruneGraft).toBe(1);
        expect(weights.nni).toBe(1);
        expect(weights.slideNode).toBe(1);
        expect(weights.treeScale).toBe(1);
        expect(weights.branchSlide).toBe(1);
    });
});

describe('F1.7 Electric Monk — the indel-off override term', () => {
    test('electricMonkIndelTarget owns the indel factor with a constant-0 override', async () => {
        const term = electricMonkIndelTarget();
        const overrides = term.likelihoodFactorOverrides!;
        expect(overrides.has('indel-pairhmm')).toBe(true);
        // It owns ONLY the indel factor (composes with any substitution owner).
        expect(overrides.has('substitution-felsenstein')).toBe(false);
        // The override is a constant 0 (the "indel → constant" plugin piece).
        const val = await overrides.get('indel-pairhmm')!({} as any, {} as any, new Map());
        expect(Object.is(val, 0)).toBe(true);
        // A pure-scoring term: no own sampled state / operators.
        expect(term.stateSchema).toEqual([]);
        expect(term.operators).toEqual([]);
    });

    test('the descriptor owns the indel factor (auto-exclusive with the other indel owners)', () => {
        expect(electricMonkDesc.ownsIndel).toBe(true);
        expect(electricMonkDesc.exclusiveGroup).toBe('indel-factor');
        expect(electricMonkDesc.ingestGapsAsMissing).toBe(true);
    });
});
