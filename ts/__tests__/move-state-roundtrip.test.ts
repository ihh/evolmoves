/**
 * Move state contract — the load-bearing guardrail.  Proves that an adapting move's state, once exposed via
 * serializeState/restoreState, gives BIT-IDENTICAL resume: restoring a snapshot into a fresh operator makes it
 * propose byte-for-byte identically to the adapted original.  This is exactly the ledger's bit-exact-resume
 * requirement, and the reason hidden closure state is the "accident waiting to happen" — here it can't hide.
 */
import { ScalarLogSlideOperator } from '../substmodels/goldman-yang';
import { seededRNG } from '../rng';
import type { ChainState, OperatorAdaptArgs } from '../priors';
import type { History } from '../history';

const SLOT = 'test.scalar';
const stateWith = (v: number): ChainState =>
    ({ history: {} as unknown as History, extra: new Map([[SLOT, { kind: 'RealArray', value: [v] }]]) });
const omega = (cs: ChainState) => (cs.extra.get(SLOT) as { value: number[] }).value[0];

function adaptedOp(initSigma: number): ScalarLogSlideOperator {
    const op = new ScalarLogSlideOperator(SLOT, 1.0, 1, initSigma);
    for (let i = 0; i < 6; i++) op.adapt({ isBurnIn: true, iter: i * 100, acceptanceRate: 0.6 } as OperatorAdaptArgs);
    return op;   // logSigma has now drifted well off its initial value
}

describe('Move state contract — bit-identical resume', () => {
    it('restoring a snapshot into a FRESH operator reproduces byte-identical proposals', () => {
        const adapted = adaptedOp(0.5);
        const snap = adapted.serializeState();

        // a fresh op with a DIFFERENT initial step size — restoring must override it completely
        const resumed = new ScalarLogSlideOperator(SLOT, 1.0, 1, 99.0);
        resumed.restoreState(snap);

        const state = stateWith(2.0);
        const rngA = seededRNG(42), rngB = seededRNG(42);
        for (let i = 0; i < 100; i++) {
            const a = adapted.propose(state, rngA);
            const b = resumed.propose(state, rngB);
            expect(omega(b.proposed)).toBe(omega(a.proposed));   // bit-identical proposal
            expect(b.logHR).toBe(a.logHR);
        }
    });

    it('survives the JSON checkpoint wire (serialize → JSON → restore is bit-identical)', () => {
        const adapted = adaptedOp(0.5);
        const wire = JSON.parse(JSON.stringify(adapted.serializeState()));
        const resumed = new ScalarLogSlideOperator(SLOT, 1.0, 1, 99.0);
        resumed.restoreState(wire);

        const state = stateWith(3.0);
        const rngA = seededRNG(7), rngB = seededRNG(7);
        for (let i = 0; i < 50; i++) {
            expect(omega(resumed.propose(state, rngB).proposed)).toBe(omega(adapted.propose(state, rngA).proposed));
        }
    });

    it('serializeState is idempotent (snapshot → restore → snapshot unchanged)', () => {
        const op = adaptedOp(0.5);
        const s1 = op.serializeState();
        op.restoreState(s1);
        expect(op.serializeState()).toEqual(s1);
    });
});
