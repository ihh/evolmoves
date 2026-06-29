/**
 * F2.8 hierarchical linkage — Inc 0 (scope tag) + Inc 1 (CollectionState +
 * mergedExtra) scaffolding.  These pieces are no-ops at N=1; the test pins the
 * bit-identicality-relevant behaviour (mergedExtra is the identity when there
 * are no global slots) plus the merge/collision semantics and the extra-codec
 * round-trip the collection reuses.
 */
import {
    mergedExtra,
    serializeExtra,
    deserializeExtra,
    StateSlot,
    LogTargetTerm,
} from '../priors';

const slot = (value: number[]): StateSlot => ({ kind: 'RealArray', value });

describe('mergedExtra (per-family view over shared global slots)', () => {
    test('no global slots ⇒ returns the family extra BY REFERENCE (N=1 bit-identical path)', () => {
        const fam = new Map<string, StateSlot>([['tree.branchLengths', slot([0.1, 0.2])]]);
        const merged = mergedExtra(new Map(), fam);
        // Reference identity: a 1-family collection passes exactly the map the
        // single-History runner already uses.
        expect(merged).toBe(fam);
    });

    test('disjoint global + family slots merge; global first, then family', () => {
        const global = new Map<string, StateSlot>([['gtr.exch', slot([1, 2, 3])]]);
        const fam = new Map<string, StateSlot>([['tree.branchLengths', slot([0.5])]]);
        const merged = mergedExtra(global, fam);
        expect(merged).not.toBe(fam);
        expect(merged).not.toBe(global);
        expect([...merged.keys()]).toEqual(['gtr.exch', 'tree.branchLengths']);
        expect(merged.get('gtr.exch')!.value).toEqual([1, 2, 3]);
        expect(merged.get('tree.branchLengths')!.value).toEqual([0.5]);
        // inputs are not mutated
        expect([...global.keys()]).toEqual(['gtr.exch']);
        expect([...fam.keys()]).toEqual(['tree.branchLengths']);
    });

    test('a slot declared in BOTH scopes is a config error and throws', () => {
        const global = new Map<string, StateSlot>([['x', slot([1])]]);
        const fam = new Map<string, StateSlot>([['x', slot([2])]]);
        expect(() => mergedExtra(global, fam)).toThrow(/exactly one scope/);
    });
});

describe('extra-state codec reused by the collection', () => {
    test('serialize → JSON → deserialize round-trips global + per-family extras', () => {
        const global = new Map<string, StateSlot>([['gtr.exch', slot([0.25, 0.5, 0.25])]]);
        const fam = new Map<string, StateSlot>([['tree.branchLengths', slot([0.123456789012345])]]);
        for (const m of [global, fam]) {
            const round = deserializeExtra(JSON.parse(JSON.stringify(serializeExtra(m))));
            expect([...round.keys()]).toEqual([...m.keys()]);
            for (const k of m.keys()) {
                expect(round.get(k)!.kind).toBe(m.get(k)!.kind);
                expect(round.get(k)!.value).toEqual(m.get(k)!.value);
            }
        }
    });
});

describe('stateSchema scope tag (Inc 0)', () => {
    test('a term may declare global / perFamily / unscoped (default) slots', () => {
        // Compile-time + runtime check that the optional scope field is accepted
        // and the default (omitted) is allowed.
        const term: Pick<LogTargetTerm, 'name' | 'stateSchema'> = {
            name: 't',
            stateSchema: [
                { slotName: 'gtr.exch', kind: 'RealArray', scope: 'global' },
                { slotName: 'tree.branchLengths', kind: 'RealMap', scope: 'perFamily' },
                { slotName: 'legacy.slot', kind: 'RealArray' }, // default ⇒ perFamily
            ],
        };
        expect(term.stateSchema.map(s => s.scope)).toEqual(['global', 'perFamily', undefined]);
    });
});
