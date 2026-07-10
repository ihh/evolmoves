// F1.7 BEAST fast mode — the move-disable set + the indelOff config threading.
//
// BEAST-mode disables every RE-ALIGNING move (alignment moves + realigning topology
// moves) + sliceBranch, while KEEPING the non-realigning topology moves (BEAST
// searches topology) and the branch-length / substitution-parameter moves.
import {
    ALIGNMENT_MOVES, REALIGNING_TOPOLOGY_MOVES, BEAST_MODE_DISABLED_MOVES,
    MCMCMoveWeights, buildTargetConfig,
} from '../mcmc-runner';

describe('F1.7 BEAST fast mode — disabled move set', () => {
    test('disables all re-aligning moves', () => {
        for (const m of ALIGNMENT_MOVES) expect(BEAST_MODE_DISABLED_MOVES).toContain(m);
        for (const m of REALIGNING_TOPOLOGY_MOVES) expect(BEAST_MODE_DISABLED_MOVES).toContain(m);
        expect(BEAST_MODE_DISABLED_MOVES).toContain('sliceBranch');
    });

    test('KEEPS the non-realigning topology + branch-length moves (BEAST tree search)', () => {
        const kept: (keyof MCMCMoveWeights)[] = [
            'pruneGraft', 'nni', 'slideNode', 'timeValidSlide', 'treeScale', 'branchSlide',
        ];
        for (const m of kept) expect(BEAST_MODE_DISABLED_MOVES).not.toContain(m);
    });

    test('emulates the run-analysis zeroing: realigning moves → 0, tree/length moves survive', () => {
        // Mirror run-analysis.ts: start from all-on weights, zero the disabled set.
        const weights: Partial<Record<keyof MCMCMoveWeights, number>> = {
            alignSubtree: 1, alignBranch: 1, alignNode: 1,
            pruneGraftAlign: 1, nniAlign: 1, reattachMtm: 1, batchReattach: 1, slideNodeAlign: 1,
            sliceBranch: 1,
            pruneGraft: 1, nni: 1, slideNode: 1, treeScale: 1, branchSlide: 1,
        };
        for (const k of BEAST_MODE_DISABLED_MOVES) weights[k] = 0;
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

describe('F1.7 BEAST fast mode — indelOff config threading', () => {
    test('buildTargetConfig(indelOff=true) yields a config carrying indelOff even with no terms', () => {
        const { targetConfig } = buildTargetConfig(undefined, undefined, true);
        expect(targetConfig).toBeDefined();
        expect(targetConfig!.indelOff).toBe(true);
    });

    test('buildTargetConfig(indelOff=false) stays undefined (byte-identical base path)', () => {
        const { targetConfig } = buildTargetConfig(undefined, undefined, false);
        expect(targetConfig).toBeUndefined();
    });
});
