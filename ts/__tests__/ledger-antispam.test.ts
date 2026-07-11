/**
 * ledger anti-spam — PoW-lite (hashcash leading-zero-bits) submission barrier (`ts/ledger/antispam.ts`).
 * Properties: the leading-zero-bit count is correct; a solved nonce verifies while a wrong/missing one is
 * rejected; verification is a single cheap hash independent of difficulty; the challenge is bound to
 * (blockId, signer) so a nonce cannot be reused across signers or blocks; and the submit path (`postBlock`)
 * gates on it — rejecting under-powered posts while the honest path (a solved nonce, or PoW disabled) still
 * works end-to-end.
 */
import { utf8ToBytes } from '@noble/hashes/utils.js';
import { InMemoryStore } from '../ledger/storage';
import { submitManifest, postBlock } from '../ledger/ledger-handlers';
import { generateIdentity, signBytes, toHex, type LedgerIdentity } from '../ledger/identity';
import { signBlock, blockId, type BlockClaim } from '../ledger/block';
import { leadingZeroBits, powDigest, verifyProofOfWork, solveProofOfWork } from '../ledger/antispam';
import { dispatchLedgerRequest } from '../ledger/dispatch';

const MID = 'aa'.repeat(32);
const ownerSigHex = (id: LedgerIdentity) => toHex(signBytes(id, utf8ToBytes(MID)));
async function withManifest(store: InMemoryStore, owner: LedgerIdentity) {
    await submitManifest(store, { manifest: '{}', manifestId: MID, ownerPubkey: toHex(owner.publicKey), ownerSig: ownerSigHex(owner), epochSize: 1000 }, 0);
}
const mkClaim = (over: Partial<BlockClaim> = {}): BlockClaim => ({
    chainId: 's1', height: 0, manifestHash: MID, prevStateHash: '00'.repeat(32), seedIn: '01',
    steps: 1000, nextStateHash: '11'.repeat(32), seedOut: '02', tier: 'wasm-f64', ...over,
});

describe('leadingZeroBits', () => {
    it('counts leading zero bits across bytes and stops at the first set bit', () => {
        expect(leadingZeroBits(new Uint8Array([0x00, 0x00, 0xff]))).toBe(16);
        expect(leadingZeroBits(new Uint8Array([0x0f, 0xff]))).toBe(4);
        expect(leadingZeroBits(new Uint8Array([0x80]))).toBe(0);
        expect(leadingZeroBits(new Uint8Array([0x01]))).toBe(7);
        expect(leadingZeroBits(new Uint8Array([0x00]))).toBe(8);
    });
});

describe('proof-of-work verify / solve', () => {
    const id = 'be'.repeat(32), signer = 'cd'.repeat(32);

    it('disabled (bits ≤ 0) always verifies (backward-compatible: no nonce needed)', () => {
        expect(verifyProofOfWork(id, signer, '', 0)).toBe(true);
        expect(verifyProofOfWork(id, signer, 'anything', -1)).toBe(true);
    });

    it('a solved nonce verifies; a wrong/empty nonce at the same difficulty is rejected', () => {
        const bits = 12;
        const nonce = solveProofOfWork(id, signer, bits);
        expect(verifyProofOfWork(id, signer, nonce, bits)).toBe(true);
        expect(leadingZeroBits(powDigest(id, signer, nonce))).toBeGreaterThanOrEqual(bits);
        expect(verifyProofOfWork(id, signer, '', bits)).toBe(false);          // no work
        expect(verifyProofOfWork(id, signer, nonce + 'x', bits)).toBe(false); // perturbed
    });

    it('is bound to (blockId, signer): a valid nonce does NOT transfer to another signer or block', () => {
        const bits = 12;
        const nonce = solveProofOfWork(id, signer, bits);
        expect(verifyProofOfWork(id, 'ab'.repeat(32), nonce, bits)).toBe(false);   // different signer
        expect(verifyProofOfWork('ef'.repeat(32), signer, nonce, bits)).toBe(false); // different block
    });

    it('verification cost is a single hash, independent of difficulty (cheap to verify)', () => {
        // Verifying a HIGHER-difficulty target is not more expensive than a lower one — one hash either way.
        const nonce = solveProofOfWork(id, signer, 8);
        const t0 = Date.now();
        for (let i = 0; i < 20000; i++) { verifyProofOfWork(id, signer, nonce, 8); verifyProofOfWork(id, signer, nonce, 24); }
        expect(Date.now() - t0).toBeLessThan(5000);                            // 40k verifies well under 5s
    });
});

describe('postBlock anti-spam gate', () => {
    it('rejects an under-powered post and accepts a properly-solved one; honest data still stored', async () => {
        const store = new InMemoryStore(), owner = generateIdentity(); await withManifest(store, owner);
        const alice = generateIdentity();
        const powBits = 12;
        const signed = signBlock(alice, mkClaim());

        // No nonce at a positive difficulty ⇒ rejected as spam (before any storage).
        const spam = await postBlock(store, signed, 100, { powBits });
        expect(spam.status).toBe('rejected');
        expect(spam.reason).toMatch(/proof-of-work/);
        expect(await store.getBlock(blockId(signed))).toBeNull();             // nothing stored

        // Solve the PoW bound to this block + signer, attach, resubmit ⇒ accepted (discovery).
        signed.powNonce = solveProofOfWork(blockId(signed), signed.signer, powBits);
        const ok = await postBlock(store, signed, 200, { powBits });
        expect(ok.status).toBe('discovery');
        expect(await store.getBlock(blockId(signed))).not.toBeNull();
    });

    it('PoW disabled (powBits=0 / omitted) accepts the honest path unchanged (backward-compatible)', async () => {
        const store = new InMemoryStore(), owner = generateIdentity(); await withManifest(store, owner);
        const alice = generateIdentity();
        // No opts at all — the existing 3-arg call site — must behave exactly as before.
        expect((await postBlock(store, signBlock(alice, mkClaim()), 0)).status).toBe('discovery');
        // Explicit 0 is likewise a no-op.
        const bob = generateIdentity();
        expect((await postBlock(store, signBlock(bob, mkClaim()), 1, { powBits: 0 })).status).toBe('confirmation');
    });
});

describe('dispatch /block anti-spam gate (cfg.powBits)', () => {
    it('POST /block rejects an under-powered block (400) and accepts a solved one (200); off ⇒ unchanged', async () => {
        const store = new InMemoryStore(), owner = generateIdentity(); await withManifest(store, owner);
        const alice = generateIdentity();
        const powBits = 12;
        const cfg = { anchors: new Map(), scheduler: { threshold: 1, cooldownMs: 0 }, powBits };
        const signed = signBlock(alice, mkClaim());

        const spam = await dispatchLedgerRequest({ method: 'POST', path: '/block', query: {}, body: signed }, store, cfg, 0);
        expect(spam.status).toBe(400);

        signed.powNonce = solveProofOfWork(blockId(signed), signed.signer, powBits);
        const ok = await dispatchLedgerRequest({ method: 'POST', path: '/block', query: {}, body: signed }, store, cfg, 1);
        expect(ok.status).toBe(200);

        // With no powBits in the dispatch config, the honest path posts unchanged.
        const store2 = new InMemoryStore(); await withManifest(store2, owner);
        const cfgOff = { anchors: new Map(), scheduler: { threshold: 1, cooldownMs: 0 } };
        const r = await dispatchLedgerRequest({ method: 'POST', path: '/block', query: {}, body: signBlock(alice, mkClaim()) }, store2, cfgOff, 0);
        expect(r.status).toBe(200);
    });
});
