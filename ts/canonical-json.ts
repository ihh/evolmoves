/**
 * Deterministic, SORTED-KEY, recursive JSON serialization.
 *
 * Shared by the ledger's block attestation (`ts/ledger/block.ts`) and the posterior trace's
 * sampled-parameter records (`ts/sampled-params.ts`). Both need the same guarantee: two equal
 * values must produce identical BYTES regardless of key insertion order, so a digest is stable
 * and a re-serialized record is byte-identical to the one it was parsed from.
 *
 * Object keys are emitted sorted (recursively), and `undefined`-valued keys are dropped — which is
 * what lets a serialized object GROW new optional fields without a flag day.
 *
 * Lives in its own module (rather than in `ts/ledger/block.ts`) so a kernel-side consumer can use
 * it without pulling the ledger's crypto dependencies into its import closure.
 */
export function canonicalJson(value: unknown): string {
    if (value === null || typeof value !== 'object') return JSON.stringify(value) ?? 'null';
    if (Array.isArray(value)) return '[' + value.map((v) => canonicalJson(v)).join(',') + ']';
    const obj = value as Record<string, unknown>;
    const keys = Object.keys(obj).filter((k) => obj[k] !== undefined).sort();
    return '{' + keys.map((k) => JSON.stringify(k) + ':' + canonicalJson(obj[k])).join(',') + '}';
}
