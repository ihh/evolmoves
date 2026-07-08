/**
 * Move contract guardrails — the structural + drift checks that turn the two closure hazards into TEST
 * FAILURES: (1) an adapting move that forgets serializeState/restoreState is caught by `checkStateContract`;
 * (2) a descriptor whose `samples` drifts from the runtime `effectClass` is caught; (3) every registered
 * descriptor is well-formed.  Design record: `doc/proposals/move-descriptor-schema.md`.
 */
import { ScalarLogSlideOperator } from '../substmodels/goldman-yang';
import { checkStateContract, isMove, isStatefulMove, type Move } from '../moves/move';
import { moveRegistry, alignSubtreeDescriptor } from '../moves/move-registry';
import { REQUIRED_DESCRIPTOR_KEYS, type MoveDescriptor } from '../moves/move-descriptor';

describe('Move contract guardrails', () => {
    it('a real adapting move (ScalarLogSlideOperator) satisfies the state contract', () => {
        const op = new ScalarLogSlideOperator('test.scalar', 1.0, 1, 0.5);
        expect(isMove(op)).toBe(true);
        expect(isStatefulMove(op)).toBe(true);
        expect(checkStateContract(op)).toBeNull();
    });

    it('CATCHES an adapting move that forgot serializeState/restoreState (the hidden-state accident)', () => {
        const forgetful = {
            name: 'forgetful', kind: 'mh', constraints: { preserves: [] }, effectClass: ['param'],
            descriptor: { adapts: true } as unknown as MoveDescriptor,
            adapt() { /* mutates hidden state */ },
            propose() { return { proposed: {} as never, logHR: 0 }; },
            // NOTE: no serializeState / restoreState
        } as unknown as Move;
        expect(checkStateContract(forgetful)).toMatch(/serializeState/);
    });

    it('CATCHES descriptor.adapts drifting from the presence of an adapt() method', () => {
        const lying = {
            name: 'lying', kind: 'mh', constraints: { preserves: [] }, effectClass: ['param'],
            descriptor: { adapts: false } as unknown as MoveDescriptor,      // claims stateless…
            adapt() { /* …but actually adapts */ },
            serializeState() { return {}; }, restoreState() { /* */ },
            propose() { return { proposed: {} as never, logHR: 0 }; },
        } as unknown as Move;
        expect(checkStateContract(lying)).toMatch(/disagrees/);
    });

    it('descriptor metadata matches the runtime operator (no drift)', () => {
        const op = new ScalarLogSlideOperator('test.scalar', 1.0, 1, 0.5);
        expect(op.descriptor.samples).toEqual(op.effectClass);
        expect(op.descriptor.name).toBe(op.name);
        expect(op.descriptor.kind).toBe(op.kind);
        expect(op.descriptor.adapts).toBe(true);
    });

    it('every registered descriptor is well-formed', () => {
        for (const [name, d] of Object.entries(moveRegistry)) {
            for (const k of REQUIRED_DESCRIPTOR_KEYS) expect(d[k]).toBeDefined();
            expect(d.name).toBe(name);
            expect(d.samples.length).toBeGreaterThan(0);
            expect(['cheap', 'moderate', 'expensive']).toContain(d.cost.class);
        }
    });

    it('the core alignSubtree descriptor declares the right effect classes + an illegal-when-fixed-alignment rule', () => {
        expect(alignSubtreeDescriptor.samples).toEqual(['alignment']);
        expect(alignSubtreeDescriptor.preserves).toEqual(['topology', 'branchLength']);
        const rule = alignSubtreeDescriptor.compat.find((r) => r.severity === 'illegal');
        expect(rule).toBeDefined();
        expect(rule!.when({ fixedAlignment: true } as never)).toBe(true);
        expect(rule!.when({ fixedAlignment: false } as never)).toBe(false);
    });
});
