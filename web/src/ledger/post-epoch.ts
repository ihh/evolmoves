/**
 * post-epoch.ts — the browser side of the crowdsourcing wiring: post a completed epoch's block to the
 * EvolBrew ledger.  The worker produces the unsigned {@link BlockClaim} (it can't reach localStorage); here on
 * the MAIN thread — where the contributor key lives — we submit the manifest (idempotent, the contributor
 * self-owns it) and sign + post the block.  Called fire-and-forget from the run's `done` handler, so a ledger
 * failure never disturbs the local trace (doc/plans/ledger-server.md).
 */
import { utf8ToBytes } from '@noble/hashes/utils.js';
import { LedgerClient } from '../../../ts/ledger/ledger-client';
import { signBytes, toHex } from '../../../ts/ledger/identity';
import type { BlockClaim } from '../../../ts/ledger/block';
import { loadOrCreateContributorKey } from './contributor-key';

export async function postEpochToLedger(ledgerUrl: string, manifestJson: string, block: BlockClaim): Promise<{ posted: boolean; status?: string }> {
    const id = loadOrCreateContributorKey();
    const client = new LedgerClient(ledgerUrl);
    const manifestId = block.manifestHash;
    await client.submitManifest({
        manifest: manifestJson, manifestId, ownerPubkey: toHex(id.publicKey),
        ownerSig: toHex(signBytes(id, utf8ToBytes(manifestId))), epochSize: block.steps,
        tier: block.tier,                                // the chain's tier = the block's tier (else the tier-gate rejects it)
    });
    const res = await client.signAndPostBlock(block, id);
    return { posted: res.status === 200, status: res.body.status };
}
