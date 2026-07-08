/**
 * move.ts — the `Move` contract: a self-describing MCMC operator.  This is the target shape the move refactor
 * migrates every operator toward, closing the two hazards the current closure/instance operators leave open:
 *   1. OPACITY — a closure can't be asked "what do you do?".  A Move carries its {@link MoveDescriptor}, so the
 *      property matrix / UI / CLI read the metadata off the object (no parallel registry that can drift).
 *   2. HIDDEN MUTABLE STATE — a closure's captured state can't be reached, so an adapting move's state can
 *      silently escape a checkpoint and break bit-exact resume.  A Move exposes that state EXPLICITLY via
 *      serializeState/restoreState, and the guardrail test (below) makes omitting it a TEST FAILURE.
 *
 * Design record: `doc/proposals/move-descriptor-schema.md`.
 */
import type { Operator } from '../priors';
import type { MoveDescriptor } from './move-descriptor';

export interface Move extends Operator {
    /** The property-matrix row for this move — inspectable metadata (fixes opacity). */
    readonly descriptor: MoveDescriptor;
    /** Snapshot mutable adaptation state as a plain JSON-cloneable value (omit ⇒ stateless move).  The
     *  guardrail round-trips this (serialize → restore → serialize identical; restored move proposes
     *  bit-identically), so hidden state can't hide. */
    serializeState?(): unknown;
    restoreState?(state: unknown): void;
}

/** Does this operator satisfy the Move contract (carries a descriptor)? */
export function isMove(op: Operator): op is Move {
    return typeof (op as Move).descriptor === 'object' && (op as Move).descriptor !== null;
}

/** Does the move declare serializable adaptation state? */
export function isStatefulMove(m: Move): boolean {
    return typeof m.serializeState === 'function' && typeof m.restoreState === 'function';
}

/**
 * The load-bearing safety invariant: a move that ADAPTS (has an `adapt` method ⇒ mutates internal state) MUST
 * expose that state via serializeState/restoreState.  Returns an error string if violated, else `null`.  The
 * move-contract guardrail test asserts this over the whole registry, so an adapting move that forgets to
 * declare its state fails at test time instead of silently corrupting a resumed ledger chain.
 */
export function checkStateContract(m: Move): string | null {
    const adapts = typeof (m as { adapt?: unknown }).adapt === 'function';
    if (adapts && !isStatefulMove(m)) {
        return `Move '${m.name}' has an adapt() method (mutable state) but no serializeState/restoreState — `
             + 'its adaptation state would silently escape the checkpoint and break bit-exact resume.';
    }
    if (adapts !== m.descriptor.adapts) {
        return `Move '${m.name}': descriptor.adapts=${m.descriptor.adapts} disagrees with the presence of an adapt() method (${adapts}).`;
    }
    return null;
}
