/**
 * The term registry — the canonical closure-free representation of a `LogTargetTerm` (see the HARD RULE in
 * CLAUDE.md: "no closures that capture state or parameters").
 *
 * A term is PURE DATA: a {@link TermRecord} = `{ kind, params, …plain-data fields }` where every parameter
 * is a readable field (so the term serializes for checkpoint/ledger, marshals to the Rust engine's typed
 * config, and inspects in a debugger). Its BEHAVIOUR lives here, in a registry of PURE functions keyed by
 * `kind` ({@link TermImpl}) — `logProb(params, state)`, `operators(params)`, etc. The runner dispatches by
 * tag via the accessors below (`termLogProb(t, state)` → `IMPLS[t.kind].logProb(t.params, state)`); it NEVER
 * stores a closure over the params.
 *
 * During the de-closuring migration (task #155) a term is EITHER a legacy `LogTargetTerm` (methods) OR a
 * pure-data `TermRecord`; the accessors handle both so terms convert one at a time. A legacy term flows
 * through its own methods; a record flows through the registry. When every term is a record, the legacy
 * branch (and the `LogTargetTerm` method members) can be dropped.
 */
import type { ChainState, Operator, StateSlot, LogTargetTerm } from './priors';
import type { Real, RandomNumberGenerator } from './mathutil';
import type { Tree } from './tree';

/** A term as PURE DATA. `kind` keys the behaviour in {@link termImplRegistry}; `params` is plain,
 *  JSON-cloneable configuration (every parameter a readable FIELD — never a closure capture). The remaining
 *  fields are the plain-DATA members of `LogTargetTerm` (values, not behaviour), carried directly so
 *  consumers that read them need no dispatch. */
export interface TermRecord {
  readonly kind: string;
  readonly params: unknown;
  readonly name: string;
  readonly stateSchema: LogTargetTerm['stateSchema'];
  readonly requiredConstraints: LogTargetTerm['requiredConstraints'];
  /** Optional plain-data flags/arrays mirrored from LogTargetTerm (added as terms that use them convert). */
  readonly realignDecoupledFactors?: string[];
  readonly providesTimeCalibration?: boolean;
  readonly ownsTreePrior?: boolean;
}

/** A term-like value in `priorTerms[]` during the migration: a legacy method-term or a pure-data record. */
export type TermLike = LogTargetTerm | TermRecord;

/** The BEHAVIOUR for a term `kind`: PURE functions, each taking `params` first then the member's own args.
 *  Mirrors the FUNCTION members of `LogTargetTerm` (the plain-data members live on the record itself). */
export interface TermImpl {
  logProb(params: unknown, state: ChainState): Real;
  operators(params: unknown): Operator[];
  sampleInitial(params: unknown, rng: RandomNumberGenerator, partial: ChainState): Map<string, StateSlot>;
  sampleHistoryComponents?(
    params: unknown,
    rng: RandomNumberGenerator,
    tree: Tree,
    extraSoFar: Map<string, StateSlot>,
  ): ReturnType<NonNullable<LogTargetTerm['sampleHistoryComponents']>>;
}

export const termImplRegistry = new Map<string, TermImpl>();

/** Register the pure-function behaviour for a term `kind`. Throws on a duplicate (a kind is registered once). */
export function registerTermImpl(kind: string, impl: TermImpl): void {
  if (termImplRegistry.has(kind)) throw new Error(`term-registry: duplicate TermImpl kind '${kind}'`);
  termImplRegistry.set(kind, impl);
}

/** True when `t` is a pure-data {@link TermRecord} (tag present, no `logProb` method), vs a legacy term. */
export function isTermRecord(t: TermLike): t is TermRecord {
  return typeof (t as TermRecord).kind === 'string' && typeof (t as LogTargetTerm).logProb !== 'function';
}

function implFor(kind: string): TermImpl {
  const impl = termImplRegistry.get(kind);
  if (!impl) throw new Error(`term-registry: no TermImpl registered for kind '${kind}'`);
  return impl;
}

// ── Dispatch accessors ──────────────────────────────────────────────────────────────────────────────────
// Each is a DIRECT call (never returns a closure over params): the consumer calls `termLogProb(t, state)`
// instead of `t.logProb(state)`. A record dispatches through the registry; a legacy term through its method.

export function termLogProb(t: TermLike, state: ChainState): Real {
  return isTermRecord(t) ? implFor(t.kind).logProb(t.params, state) : t.logProb(state);
}
export function termOperators(t: TermLike): Operator[] {
  return isTermRecord(t) ? implFor(t.kind).operators(t.params) : t.operators;
}
export function termSampleInitial(t: TermLike, rng: RandomNumberGenerator, partial: ChainState): Map<string, StateSlot> {
  return isTermRecord(t) ? implFor(t.kind).sampleInitial(t.params, rng, partial) : t.sampleInitial(rng, partial);
}
export function termSampleHistoryComponents(
  t: TermLike, rng: RandomNumberGenerator, tree: Tree, extraSoFar: Map<string, StateSlot>,
): ReturnType<NonNullable<LogTargetTerm['sampleHistoryComponents']>> | undefined {
  if (isTermRecord(t)) return implFor(t.kind).sampleHistoryComponents?.(t.params, rng, tree, extraSoFar);
  return t.sampleHistoryComponents?.(rng, tree, extraSoFar);
}

/** Plain-data member accessors (a record carries them as fields; a legacy term as properties). */
export function termName(t: TermLike): string { return t.name; }
export function termStateSchema(t: TermLike): LogTargetTerm['stateSchema'] { return t.stateSchema; }
export function termRequiredConstraints(t: TermLike): LogTargetTerm['requiredConstraints'] { return t.requiredConstraints; }
