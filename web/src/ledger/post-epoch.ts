/**
 * post-epoch.ts — the browser side of the crowdsourcing wiring: post a completed epoch's block to the
 * EvolBrew ledger.  The worker produces the unsigned {@link BlockClaim} (it can't reach localStorage); here on
 * the MAIN thread — where the contributor key lives — we run the client-side manifest-role PRE-FLIGHT, submit
 * the manifest (idempotent, the contributor self-owns it) and sign + post the attested block.  Called
 * fire-and-forget from the run's `done` handler, so a ledger failure never disturbs the local trace
 * (doc/archive/ledger-server.md).
 */
import { utf8ToBytes } from '@noble/hashes/utils.js';
import { LedgerClient } from '../../../ts/ledger/ledger-client';
import { signBytes, toHex } from '../../../ts/ledger/identity';
import { checkLedgerSafeManifest, tierForcingWarning } from '../../../ts/ledger/ledger-safe';
import type { BlockClaim } from '../../../ts/ledger/block';
import { loadOrCreateContributorKey } from './contributor-key';

/** The outcome of one epoch's contribution attempt (surfaced in the ledger status panel). */
export interface PostEpochResult {
    /** true iff a block reached the server as a discovery or confirmation. */
    posted: boolean;
    /** true iff the manifest-role pre-flight DECLINED (tier-forcing) — the server was never contacted. */
    declined: boolean;
    /** the server's verdict (`discovery` / `confirmation` / `rejected`) or `declined` on a pre-flight refusal. */
    status: string;
    /** a human note when declined / rejected. */
    reason?: string;
    /** this block's height in the chain. */
    height: number;
    /** the chain's DATA capability URL (absolute), when the manifest submit returned one. */
    dataUrl?: string;
    /** the chain's BOARD (contributors) capability URL (absolute). */
    boardUrl?: string;
}

const joinUrl = (base: string, rel?: string): string | undefined => (rel ? `${base.replace(/\/$/, '')}${rel}` : undefined);

/**
 * Submit the manifest (idempotent) and sign + post one epoch's block to the ledger at `ledgerUrl`.
 * `manifestOptions` (the run manifest's `options` bag) drives the manifest-role PRE-FLIGHT: a tier-forcing
 * (e.g. `--gpu`) manifest is DECLINED without posting, because a GPU-f32 run cannot join the bit-exact
 * `wasm-f64` audit chain (the backend is unenforceable/uncheckable, and is already in the block's platform
 * attestation).  Everything else posts an attested block (provenance auto-filled, blockId unchanged).
 */
export async function postEpochToLedger(
    ledgerUrl: string,
    manifestJson: string,
    manifestOptions: Record<string, unknown>,
    block: BlockClaim,
): Promise<PostEpochResult> {
    // Pre-flight: never burn a post on a manifest that forces a compute backend (unverifiable on this chain).
    const safe = checkLedgerSafeManifest(manifestOptions);
    if (!safe.ok) {
        return { posted: false, declined: true, status: 'declined', reason: tierForcingWarning(safe.tierForcing), height: block.height };
    }

    const id = loadOrCreateContributorKey();
    const client = new LedgerClient(ledgerUrl);
    const manifestId = block.manifestHash;
    const sub = await client.submitManifest({
        manifest: manifestJson, manifestId, ownerPubkey: toHex(id.publicKey),
        ownerSig: toHex(signBytes(id, utf8ToBytes(manifestId))), epochSize: block.steps,
        tier: block.tier,                                // the chain's tier = the block's tier (else the tier-gate rejects it)
    });
    // Sign + post WITH auto-filled code/platform provenance; the same manifestOptions populate plugin
    // provenance and re-run the (now-passing) pre-flight inside the client — belt and braces.
    const res = await client.signAndPostAttestedBlock(block, id, undefined, manifestOptions);
    const status = res.body.status;
    return {
        posted: status === 'discovery' || status === 'confirmation',
        declined: false,
        status,
        reason: res.body.reason,
        height: block.height,
        dataUrl: joinUrl(ledgerUrl, sub.body.dataUrl),
        boardUrl: joinUrl(ledgerUrl, sub.body.boardUrl),
    };
}
