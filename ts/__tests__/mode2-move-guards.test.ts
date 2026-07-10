/**
 * Regression for the Mode-2 (time-tree) / fixed-topology move-compatibility guards.
 *
 * Both the CLI Mode-2 guard and the MixDom fixed-topology guard used to keep
 * hand-maintained move lists that silently missed `tkfdpTopology` (a topology
 * builtin added after the guards) — and the Mode-2 guard also missed all three
 * branch-length moves (`treeScale`/`branchSlide`/`sliceBranch`, which default to
 * nonzero weights), which write `tree.branchLengths` directly and are ignored /
 * invalidated by Mode-2's node-age×rate derivation.
 *
 * The fix moved move classification into a single source of truth in
 * `mcmc-runner` (`MODE1_TOPOLOGY_MOVES`, `MODE1_BRANCH_LENGTH_MOVES`,
 * `MODE2_NATIVE_TOPOLOGY_MOVES`, `ALIGNMENT_MOVES`, `BUILTIN_MOVE_TYPES`).  These
 * tests pin (a) the two gaps that were fixed and (b) a COMPLETENESS invariant:
 * every builtin move is classified, so a future builtin cannot be silently
 * missed by the guards.
 */
import {
    MODE1_TOPOLOGY_MOVES,
    MODE1_BRANCH_LENGTH_MOVES,
    MODE2_NATIVE_TOPOLOGY_MOVES,
    ALIGNMENT_MOVES,
    BUILTIN_MOVE_TYPES,
    TOPOLOGY_MOVES,
    FIXED_ALIGNMENT_DISABLED_MOVES,
    FIXED_TOPOLOGY_DISABLED_MOVES,
} from '../mcmc-runner';
import { validateTermOpModeCompatibility, EffectClass, EFFECT_CLASSES } from '../priors';

describe('Mode-2 / fixed-topology move-compatibility classification', () => {
    test('the two fixed gaps: tkfdpTopology is a topology move; all branch-length moves are classified', () => {
        // The gap that motivated this: tkfdpTopology (NNI + decoupled realign) re-topologizes.
        expect(MODE1_TOPOLOGY_MOVES).toContain('tkfdpTopology');
        // The broader gap: every direct branch-length writer is classified.
        expect([...MODE1_BRANCH_LENGTH_MOVES].sort()).toEqual(['branchSlide', 'sliceBranch', 'treeScale']);
        // The Mode-2-native topology moves are exactly the time-valid slides (KEPT in Mode-2).
        expect([...MODE2_NATIVE_TOPOLOGY_MOVES].sort()).toEqual(['timeValidSlide', 'timeValidSlideMtm']);
    });

    test('classification sets are pairwise disjoint', () => {
        const sets = {
            alignment: new Set<string>(ALIGNMENT_MOVES),
            topology: new Set<string>(MODE1_TOPOLOGY_MOVES),
            branchLength: new Set<string>(MODE1_BRANCH_LENGTH_MOVES),
            native: new Set<string>(MODE2_NATIVE_TOPOLOGY_MOVES),
        };
        const names = Object.keys(sets) as (keyof typeof sets)[];
        for (let i = 0; i < names.length; i++) {
            for (let j = i + 1; j < names.length; j++) {
                const overlap = [...sets[names[i]]].filter(m => sets[names[j]].has(m));
                expect({ pair: `${names[i]}∩${names[j]}`, overlap }).toEqual({ pair: `${names[i]}∩${names[j]}`, overlap: [] });
            }
        }
    });

    test('COMPLETENESS: every builtin move is classified (a new builtin must opt into a class)', () => {
        const classified = new Set<string>([
            ...ALIGNMENT_MOVES,
            ...MODE1_TOPOLOGY_MOVES,
            ...MODE1_BRANCH_LENGTH_MOVES,
            ...MODE2_NATIVE_TOPOLOGY_MOVES,
            'termOperator', // the generic F5.5 operator slot (param/partition/ordering ops; History-fixed)
        ]);
        const unclassified = BUILTIN_MOVE_TYPES.filter(m => !classified.has(m));
        // If this fails, a builtin move was added without deciding whether it changes
        // topology / branch lengths — classify it in mcmc-runner so the Mode-2 and
        // fixed-topology guards pick it up.
        expect(unclassified).toEqual([]);
        // ...and nothing classified is a phantom (every classified name is a real builtin).
        const builtinSet = new Set<string>(BUILTIN_MOVE_TYPES);
        expect([...classified].filter(m => !builtinSet.has(m))).toEqual([]);
    });
});

describe('TOPOLOGY_MOVES (RF-jump attribution) is derived, not a stale hand-list', () => {
    test('= MODE1_TOPOLOGY_MOVES ∪ MODE2_NATIVE_TOPOLOGY_MOVES, and now includes tkfdpTopology', () => {
        const expected = new Set<string>([...MODE1_TOPOLOGY_MOVES, ...MODE2_NATIVE_TOPOLOGY_MOVES]);
        expect([...TOPOLOGY_MOVES].sort()).toEqual([...expected].sort());
        // the move the old hand-maintained literal had silently omitted:
        expect(TOPOLOGY_MOVES.has('tkfdpTopology')).toBe(true);
        // never attributes RF-jumps to branch-length-only or alignment moves:
        for (const m of [...MODE1_BRANCH_LENGTH_MOVES, ...ALIGNMENT_MOVES]) {
            expect({ move: m, inTopo: TOPOLOGY_MOVES.has(m) }).toEqual({ move: m, inTopo: false });
        }
    });
});

describe('validateTermOpModeCompatibility — term-op effectClass gate (the neural-kernel/plugin gate)', () => {
    const op = (name: string, effectClass: EffectClass[] | undefined, preserves: string[] = []) =>
        ({ name, effectClass, constraints: { preserves: preserves as never } });

    test('undeclared effectClass ⇒ never checked (existing param/ordering/partition ops are no-ops)', () => {
        expect(() => validateTermOpModeCompatibility(
            { mode2: true, fixedTopology: true }, [op('legacyParam', undefined)],
        )).not.toThrow();
    });

    test('param/ordering/partition ops pass in every mode', () => {
        for (const ec of [['param'], ['ordering'], ['partition']] as EffectClass[][]) {
            expect(() => validateTermOpModeCompatibility({ mode2: true, fixedTopology: true }, [op('x', ec)])).not.toThrow();
        }
    });

    test('Mode-2 rejects a topology/branchLength op unless it preserves derivedBranchLengths', () => {
        expect(() => validateTermOpModeCompatibility({ mode2: true, fixedTopology: false }, [op('neuralTopo', ['topology'])]))
            .toThrow(/Mode-2 time-tree state/);
        expect(() => validateTermOpModeCompatibility({ mode2: true, fixedTopology: false }, [op('blWriter', ['branchLength'])]))
            .toThrow(/derives them/);
        // a Mode-2-NATIVE mover declares it preserves the derived-length state ⇒ allowed
        expect(() => validateTermOpModeCompatibility(
            { mode2: true, fixedTopology: false }, [op('timeValidNative', ['topology'], ['derivedBranchLengths'])],
        )).not.toThrow();
    });

    test('fixed-topology rejects a topology op unless it preserves fixedTopology', () => {
        expect(() => validateTermOpModeCompatibility({ mode2: false, fixedTopology: true }, [op('topo', ['topology'])]))
            .toThrow(/fixed-topology is active/);
        expect(() => validateTermOpModeCompatibility(
            { mode2: false, fixedTopology: true }, [op('ok', ['topology'], ['fixedTopology'])],
        )).not.toThrow();
    });

    test('Mode-1, no fixed-topology ⇒ anything passes', () => {
        expect(() => validateTermOpModeCompatibility(
            { mode2: false, fixedTopology: false }, [op('anything', ['topology', 'branchLength'])],
        )).not.toThrow();
    });
});

describe('the guards applied to an all-moves-on weight set', () => {
    // Replicates the CLI guard logic (cli/evolmoves.ts) against the canonical sets.
    const allOn = (): Record<string, number> =>
        Object.fromEntries(BUILTIN_MOVE_TYPES.map(m => [m, 1]));

    const applyMode2Guard = (w: Record<string, number>) => {
        for (const m of [...MODE1_TOPOLOGY_MOVES, ...MODE1_BRANCH_LENGTH_MOVES]) w[m] = 0;
        return w;
    };
    const applyFixedTopologyGuard = (w: Record<string, number>) => {
        for (const m of [...MODE1_TOPOLOGY_MOVES, ...MODE2_NATIVE_TOPOLOGY_MOVES]) w[m] = 0;
        return w;
    };

    test('Mode-2 guard zeroes topology + branch-length moves (incl. tkfdpTopology, treeScale, branchSlide, sliceBranch)', () => {
        const w = applyMode2Guard(allOn());
        for (const m of ['tkfdpTopology', 'treeScale', 'branchSlide', 'sliceBranch',
            'pruneGraftAlign', 'pruneGraft', 'nni', 'nniAlign', 'slideNode', 'slideNodeAlign', 'reattachMtm']) {
            expect({ move: m, weight: w[m] }).toEqual({ move: m, weight: 0 });
        }
        // Mode-2 KEEPS its native topology moves, alignment moves, and term operators.
        for (const m of ['timeValidSlide', 'timeValidSlideMtm', 'alignBranch', 'alignSubtree', 'alignNode', 'termOperator']) {
            expect({ move: m, weight: w[m] }).toEqual({ move: m, weight: 1 });
        }
    });

    test('fixed-topology (MixDom) guard zeroes all topology moves incl. tkfdpTopology but KEEPS branch-length moves', () => {
        const w = applyFixedTopologyGuard(allOn());
        for (const m of ['tkfdpTopology', 'pruneGraftAlign', 'pruneGraft', 'nni', 'nniAlign',
            'slideNode', 'slideNodeAlign', 'reattachMtm', 'timeValidSlide', 'timeValidSlideMtm']) {
            expect({ move: m, weight: w[m] }).toEqual({ move: m, weight: 0 });
        }
        // Branch-length moves change lengths, not the branch SET, so MixDom keeps them.
        for (const m of ['treeScale', 'branchSlide', 'sliceBranch', 'alignBranch', 'termOperator']) {
            expect({ move: m, weight: w[m] }).toEqual({ move: m, weight: 1 });
        }
    });
});

describe('EffectClass is a CLOSED enum (S2.1 completeness — the effect-class axis)', () => {
    test('EFFECT_CLASSES is exactly the six documented classes, with no duplicates', () => {
        // If this fails, a class was added/removed/renamed: update the design doc's axis
        // table (§2) and every guard that switches on effectClass.  The type `EffectClass`
        // is DERIVED from this tuple, so the union can never drift from the runtime list.
        expect([...EFFECT_CLASSES].sort()).toEqual(
            ['alignment', 'branchLength', 'ordering', 'param', 'partition', 'topology'],
        );
        expect(new Set(EFFECT_CLASSES).size).toBe(EFFECT_CLASSES.length);
    });

    test('every effectClass value declared on an operator is in the closed enum', () => {
        // The term-op gate + built-in classification only speak effectClass values; assert
        // any declared value is a member (S2.1 does NOT yet require every op to DECLARE one —
        // that is S2.2).  A `satisfies` on a sample of declared arrays would be a compile-time
        // check; here we pin it at runtime so a stringly-typed plugin can't smuggle a typo.
        const members = new Set<string>(EFFECT_CLASSES);
        const sampleDeclarations: EffectClass[][] = [
            ['topology'], ['branchLength'], ['alignment'], ['param'], ['ordering'], ['partition'],
            ['topology', 'alignment'], // a realign-prune-graft-style op
        ];
        for (const decl of sampleDeclarations) {
            expect(decl.filter(c => !members.has(c))).toEqual([]);
        }
    });
});

describe('fixed-alignment / fixed-topology disable-lists derive from ONE canonical source', () => {
    // The six CLI fixed-alignment plugin disable-lists (TKF-DP / dynfield / CAT / codon-site-ω /
    // RASER-per-site / branch-site-ω) and the two fixed-topology ones (branch-ω / summed-out-MSA)
    // in run-analysis.ts now spread these single constants instead of re-typing the literal.
    // These tests would FAIL if someone reintroduced a divergent hand-list, or added a new
    // alignment/topology move without threading it through the canonical effect-class sets.
    test('FIXED_ALIGNMENT_DISABLED_MOVES = ALIGNMENT ∪ MODE1_TOPO ∪ MODE2_NATIVE_TOPO ∪ {sliceBranch}', () => {
        expect([...FIXED_ALIGNMENT_DISABLED_MOVES]).toEqual([
            ...ALIGNMENT_MOVES, ...MODE1_TOPOLOGY_MOVES, ...MODE2_NATIVE_TOPOLOGY_MOVES, 'sliceBranch',
        ]);
        // every alignment AND topology move is disabled (a new one added to the canonical sets is
        // caught automatically — the stale-list bug that omitted alignBranchFull/alignNodeFull):
        const disabled = new Set<string>(FIXED_ALIGNMENT_DISABLED_MOVES);
        for (const m of [...ALIGNMENT_MOVES, ...TOPOLOGY_MOVES]) {
            expect({ move: m, disabled: disabled.has(m) }).toEqual({ move: m, disabled: true });
        }
        // sliceBranch is the ONE branch-length exception; treeScale/branchSlide are KEPT.
        expect(disabled.has('sliceBranch')).toBe(true);
        expect(disabled.has('treeScale')).toBe(false);
        expect(disabled.has('branchSlide')).toBe(false);
    });

    test('FIXED_TOPOLOGY_DISABLED_MOVES = MODE1_TOPO ∪ MODE2_NATIVE_TOPO (every topology move, no alignment/branch-length)', () => {
        expect([...FIXED_TOPOLOGY_DISABLED_MOVES]).toEqual([
            ...MODE1_TOPOLOGY_MOVES, ...MODE2_NATIVE_TOPOLOGY_MOVES,
        ]);
        expect([...FIXED_TOPOLOGY_DISABLED_MOVES].sort()).toEqual([...TOPOLOGY_MOVES].sort());
        const disabled = new Set<string>(FIXED_TOPOLOGY_DISABLED_MOVES);
        for (const m of [...ALIGNMENT_MOVES, 'treeScale', 'branchSlide', 'sliceBranch']) {
            expect({ move: m, disabled: disabled.has(m) }).toEqual({ move: m, disabled: false });
        }
    });
});
