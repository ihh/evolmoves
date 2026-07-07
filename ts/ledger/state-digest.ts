/**
 * Canonical, bit-exact digest of an MCMC `ChainState` (History + extra) for the crowdsourcing ledger.
 * `H(state)` is the content address a signed block's `prevStateHash` / `nextStateHash` reference
 * (`ts/ledger/block.ts`).
 *
 * The digest is a pure function of the state VALUE: object keys are sorted (canonical ordering) and every
 * `number` is hex-encoded (bit-exact — NaN, ±Infinity, ±0, and last-ULP differences are all distinguished).
 * Two runners that produce a bit-identical state (the `wasm-f64` audit tier) get the same `H(state)`;
 * `gpu-f32` runners whose trajectories diverge get different hashes — that is exactly the tiered design.
 * It reuses the SAME cigartree serialization (`historyToCigarTree`) that drives bit-exact checkpoint/resume,
 * so the ledger's notion of "the state" matches the resumable snapshot.
 */
import { sha256 } from '@noble/hashes/sha2.js';
import { bytesToHex, utf8ToBytes } from '@noble/hashes/utils.js';
import { historyToCigarTree } from '../cigartree';
import { serializeExtra, type ChainState } from '../priors';
import type { Alphabet } from '../sequence';

/** Raw 64-bit hex of a double — bit-exact and distinct for NaN / ±Infinity / ±0 / any last-ULP difference. */
export function f64hex(x: number): string {
    const b = new DataView(new ArrayBuffer(8));
    b.setFloat64(0, x);
    return b.getBigUint64(0).toString(16).padStart(16, '0');
}

/**
 * Canonical, bit-exact serialization of a JSON-like value: object keys sorted, array order preserved,
 * every number hex-encoded.  Injective on state values (distinct states → distinct strings) and free of
 * `JSON.stringify`'s NaN/Infinity→`null` lossiness and its key-order dependence.
 */
export function canonicalStateString(v: unknown): string {
    if (v === null || v === undefined) return 'null';
    switch (typeof v) {
        case 'number': return 'f' + f64hex(v);
        case 'boolean': return v ? 'T' : 'F';
        case 'bigint': return 'i' + v.toString(16);
        case 'string': return JSON.stringify(v);
        case 'object': {
            if (Array.isArray(v)) return '[' + v.map(canonicalStateString).join(',') + ']';
            const o = v as Record<string, unknown>;
            return '{' + Object.keys(o).sort().map((k) => JSON.stringify(k) + ':' + canonicalStateString(o[k])).join(',') + '}';
        }
        default: return JSON.stringify(String(v));
    }
}

/** sha256-hex of the canonical serialization of `v`, domain-separated. */
export function canonicalHash(domain: string, v: unknown): string {
    return bytesToHex(sha256(utf8ToBytes(domain + '\0' + canonicalStateString(v))));
}

/** `H(state)` — the canonical content hash of a `ChainState` (History + extra) under `alphabet`. */
export function hashChainState(state: ChainState, alphabet: Alphabet): string {
    return canonicalHash('evolmoves-ledger-state/1', {
        history: historyToCigarTree(state.history, undefined, alphabet),
        extra: serializeExtra(state.extra),
    });
}

/** Canonical RNG-state id (a block's `seedIn`/`seedOut`): seed + call count, both exact integers. */
export function rngStateId(seed: number, callCount: number): string {
    return `${seed >>> 0}:${callCount}`;
}
