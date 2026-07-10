/**
 * Assemble + sign a ledger block from an actual MCMC state transition — the client side of the wire
 * protocol's "submit" step (see `doc/archive/evolbrew-execution-plan.md`).  Ties together `H(state)`
 * (`./state-digest`), the signed block format (`./block`), and the signing identity (`./identity`).
 */
import type { Alphabet } from '../sequence';
import type { ChainState } from '../priors';
import type { LedgerIdentity } from './identity';
import { type BlockClaim, type SignedBlock, type LedgerTier, signBlock } from './block';
import { hashChainState, rngStateId, canonicalHash } from './state-digest';

/** RNG state at a block boundary (the shared seeded RNG's seed + call count — `ts/rng.ts`). */
export interface RngState { seed: number; callCount: number; }

/** `H(M)` — canonical hash of the run manifest (the object that pins the model AND, per the determinism
 *  decision, the kernel-binary hash + tier constraints; the kernel-hash field is a pending manifest-schema
 *  addition — roadmap #2). */
export function manifestDigest(manifest: unknown): string {
    return canonicalHash('evolmoves-ledger-manifest/1', manifest);
}

export interface BlockMeta {
    chainId: string;
    height: number;
    manifestHash: string;
    steps: number;
    tier: LedgerTier;
}

/**
 * Assemble + sign the block for an actual transition `(prev.state, prev.rng) --steps--> (next.state,
 * next.rng)`.  The state hashes are computed with the SAME canonical, bit-exact `hashChainState` an auditor
 * would use, so a `wasm-f64` block re-runs to the identical hashes; a `gpu-f32` block carries only the
 * statistical claim (its `tier` records which).
 */
export function buildBlock(
    identity: LedgerIdentity,
    meta: BlockMeta,
    prev: { state: ChainState; rng: RngState },
    next: { state: ChainState; rng: RngState },
    alphabet: Alphabet,
): SignedBlock {
    const claim: BlockClaim = {
        chainId: meta.chainId,
        height: meta.height,
        manifestHash: meta.manifestHash,
        prevStateHash: hashChainState(prev.state, alphabet),
        seedIn: rngStateId(prev.rng.seed, prev.rng.callCount),
        steps: meta.steps,
        nextStateHash: hashChainState(next.state, alphabet),
        seedOut: rngStateId(next.rng.seed, next.rng.callCount),
        tier: meta.tier,
    };
    return signBlock(identity, claim);
}
