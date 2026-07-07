/**
 * Ledger identity + signed-block format (the crowdsourcing ledger's crypto foundation).
 */
import { generateIdentity, identityFromSecret, signBytes, verifyBytes, toHex } from '../ledger/identity';
import {
    type BlockClaim, blockDigest, blockId, signBlock, verifyBlock, linksTo,
    signKeyClaim, verifyKeyClaim, homeSignKeyClaim, counterSignKeyClaim,
} from '../ledger/block';

function claim(over: Partial<BlockClaim> = {}): BlockClaim {
    return {
        chainId: 'seed-42', height: 3, manifestHash: 'aa'.repeat(32), prevStateHash: 'bb'.repeat(32),
        seedIn: '00000010', steps: 1000, nextStateHash: 'cc'.repeat(32), seedOut: '000003f8',
        tier: 'gpu-f32', ...over,
    };
}

describe('ledger identity', () => {
    it('generates a 32-byte key, signs, and verifies; rejects tamper + wrong key', () => {
        const id = generateIdentity();
        expect(id.secretKey.length).toBe(32);
        expect(id.publicKey.length).toBe(32);
        const msg = new TextEncoder().encode('a transition digest');
        const sig = signBytes(id, msg);
        expect(sig.length).toBe(64);
        expect(verifyBytes(id.publicKey, sig, msg)).toBe(true);
        expect(verifyBytes(id.publicKey, sig, new TextEncoder().encode('a transition diges!'))).toBe(false);  // tampered msg
        expect(verifyBytes(generateIdentity().publicKey, sig, msg)).toBe(false);                               // wrong signer
    });

    it('round-trips through a stored secret (hex + bytes); rejects a bad-length secret', () => {
        const id = generateIdentity();
        const fromHex = identityFromSecret(toHex(id.secretKey));
        const fromBytes = identityFromSecret(id.secretKey);
        expect(toHex(fromHex.publicKey)).toBe(toHex(id.publicKey));
        expect(toHex(fromBytes.publicKey)).toBe(toHex(id.publicKey));
        expect(() => identityFromSecret('ab')).toThrow(/32 bytes/);
    });

    it('verifyBytes never throws on malformed input', () => {
        expect(verifyBytes(new Uint8Array(3), new Uint8Array(5), new Uint8Array(2))).toBe(false);
    });
});

describe('ledger block', () => {
    it('signs + verifies a block; any tampered field breaks verification', () => {
        const id = generateIdentity();
        const b = signBlock(id, claim());
        expect(b.signer).toBe(toHex(id.publicKey));
        expect(verifyBlock(b)).toBe(true);
        // flip each signed field → verification must fail
        for (const mut of [
            { nextStateHash: 'dd'.repeat(32) }, { seedOut: 'deadbeef' }, { steps: 999 },
            { height: 4 }, { tier: 'wasm-f64' as const }, { chainId: 'seed-43' }, { manifestHash: 'ee'.repeat(32) },
        ]) {
            expect(verifyBlock({ ...b, ...mut })).toBe(false);
        }
        expect(verifyBlock({ ...b, signature: 'ab'.repeat(32) })).toBe(false);   // garbage sig
        expect(verifyBlock({ ...b, signer: '00'.repeat(32) })).toBe(false);      // wrong signer
    });

    it('blockId is a stable content address, sensitive to every field, tier-aware', () => {
        expect(blockId(claim())).toBe(blockId(claim()));                          // stable
        expect(blockDigest(claim()).length).toBe(32);
        expect(blockId(claim())).not.toBe(blockId(claim({ tier: 'wasm-f64' })));  // tier changes the id
        expect(blockId(claim())).not.toBe(blockId(claim({ steps: 1001 })));
        expect(blockId(claim())).not.toBe(blockId(claim({ nextStateHash: '11'.repeat(32) })));
    });

    it('linksTo checks contiguous, hash-linked chain steps', () => {
        const parent = claim({ height: 3, nextStateHash: 'ff'.repeat(32) });
        const child = claim({ height: 4, prevStateHash: 'ff'.repeat(32) });
        expect(linksTo(parent, child)).toBe(true);
        expect(linksTo(parent, claim({ height: 5, prevStateHash: 'ff'.repeat(32) }))).toBe(false);   // gap
        expect(linksTo(parent, claim({ height: 4, prevStateHash: '00'.repeat(32) }))).toBe(false);   // hash mismatch
        expect(linksTo(parent, claim({ height: 4, prevStateHash: 'ff'.repeat(32), chainId: 'other' }))).toBe(false);
    });

    it('mutual key-claim merges a device key under a home key; rejects tamper + one-sided claims', () => {
        const home = generateIdentity(), ephemeral = generateIdentity();
        const kc = signKeyClaim(home, ephemeral);            // BOTH keys sign
        expect(verifyKeyClaim(kc)).toBe(true);
        expect(verifyKeyClaim({ ...kc, ephemeral: toHex(generateIdentity().publicKey) })).toBe(false);
        expect(verifyKeyClaim({ ...kc, home: toHex(generateIdentity().publicKey) })).toBe(false);
        // a one-sided claim (no valid counter-signature) is rejected — you can't claim a key you don't hold
        expect(verifyKeyClaim({ ...kc, ephemeralSignature: '00'.repeat(64) })).toBe(false);
    });

    it('two-device key-claim: home signs, device counter-signs, same result', () => {
        const home = generateIdentity(), device = generateIdentity();
        const partial = homeSignKeyClaim(home, device.publicKey);
        expect(verifyKeyClaim(counterSignKeyClaim(device, partial))).toBe(true);
        // a stranger cannot counter-sign into the claim
        expect(verifyKeyClaim(counterSignKeyClaim(generateIdentity(), partial))).toBe(false);
    });
});
