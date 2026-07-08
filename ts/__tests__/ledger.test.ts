/**
 * Ledger identity + signed-block format (the crowdsourcing ledger's crypto foundation).
 */
import { generateIdentity, identityFromSecret, signBytes, verifyBytes, toHex } from '../ledger/identity';
import {
    type BlockClaim, type PlatformFingerprint, blockDigest, blockId, signBlock, verifyBlock, linksTo,
    canonicalPlatform, signKeyClaim, verifyKeyClaim, homeSignKeyClaim, counterSignKeyClaim,
} from '../ledger/block';
import { gatherPlatform } from '../ledger/platform';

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

describe('ledger block — provenance attestation (rides alongside, NOT in blockId)', () => {
    const plat = (over: Partial<PlatformFingerprint> = {}): PlatformFingerprint =>
        ({ os: 'linux', arch: 'x64', engine: 'node-v20.11.0', ...over });
    const attest = (over: Partial<{ codeHash: string; platform: PlatformFingerprint }> = {}) =>
        ({ codeHash: 'deadbeef'.repeat(8), platform: plat(), ...over });

    it('THE INVARIANT: the attestation never changes blockId (concordance preserved)', () => {
        const id = generateIdentity();
        const c = claim();
        const bare = signBlock(id, c);
        const attested = signBlock(id, c, attest());
        // 1. attesting a block does not move its content address
        expect(blockId(attested)).toBe(blockId(bare));
        // 2. two honest clients, SAME transition, DIFFERENT code+platform ⇒ identical blockId
        const machineA = signBlock(generateIdentity(), c, attest({ codeHash: 'aa'.repeat(16), platform: plat({ os: 'darwin', arch: 'arm64' }) }));
        const machineB = signBlock(generateIdentity(), c, attest({ codeHash: 'bb'.repeat(16), platform: plat({ os: 'win32' }) }));
        expect(blockId(machineA)).toBe(blockId(bare));
        expect(blockId(machineB)).toBe(blockId(bare));
        // sanity: the attestation actually differs between them (the invariance is non-trivial)
        expect(machineA.codeHash).not.toBe(machineB.codeHash);
        expect(canonicalPlatform(machineA.platform!)).not.toBe(canonicalPlatform(machineB.platform!));
    });

    it('verifies an attested block; FAILS on tampered codeHash / platform / stripped attestation', () => {
        const id = generateIdentity();
        const b = signBlock(id, claim(), attest());
        expect(verifyBlock(b)).toBe(true);
        expect(b.codeHash).toBe(attest().codeHash);
        expect(b.platform).toEqual(plat());
        // tamper the code hash → attest digest changes → signature no longer matches
        expect(verifyBlock({ ...b, codeHash: 'cc'.repeat(16) })).toBe(false);
        // tamper the platform (any field) → fails
        expect(verifyBlock({ ...b, platform: plat({ arch: 'arm64' }) })).toBe(false);
        expect(verifyBlock({ ...b, platform: plat({ gpu: { vendor: 'nvidia', architecture: 'turing', device: '2080ti' } }) })).toBe(false);
        // NON-STRIPPABLE: dropping the attestation flips the verify path (blockDigest) ⇒ the attest-signature fails
        const stripped: typeof b = { ...b }; delete stripped.codeHash; delete stripped.platform;
        expect(verifyBlock(stripped)).toBe(false);
        // half-stripped (only one of the pair) also fails
        expect(verifyBlock({ ...b, platform: undefined })).toBe(false);
        expect(verifyBlock({ ...b, codeHash: undefined })).toBe(false);
        // and a transition field is still covered (blockId is bound into the attest digest)
        expect(verifyBlock({ ...b, steps: 999 })).toBe(false);
    });

    it('a LEGACY (bare) block still signs + verifies over blockDigest', () => {
        const id = generateIdentity();
        const b = signBlock(id, claim());
        expect(b.codeHash).toBeUndefined();
        expect(b.platform).toBeUndefined();
        expect(verifyBlock(b)).toBe(true);
        expect(verifyBlock({ ...b, steps: 999 })).toBe(false);   // transition tamper still caught
    });

    it('an attested signature is NOT valid as a bare block and vice-versa (domain separation)', () => {
        const id = generateIdentity();
        const c = claim();
        const bare = signBlock(id, c);
        const attested = signBlock(id, c, attest());
        // swapping the signature across the two verify paths must fail (different domains + digests)
        expect(verifyBlock({ ...attested, signature: bare.signature })).toBe(false);
        expect(verifyBlock({ ...bare, codeHash: attested.codeHash, platform: attested.platform })).toBe(false);
    });

    it('gatherPlatform returns a populated coarse fingerprint in Node (no unique device id)', () => {
        const fp = gatherPlatform();
        expect(fp.os.length).toBeGreaterThan(0);
        expect(fp.arch.length).toBeGreaterThan(0);
        expect(fp.engine).toMatch(/^node-/);       // Node engine string
        expect(fp.gpu).toBeUndefined();             // no GPU info passed ⇒ CPU fingerprint
        // GPU class is retained when adapter info is supplied, coarse only
        const withGpu = gatherPlatform({ vendor: 'apple', architecture: 'metal-3', device: 'm1' });
        expect(withGpu.gpu).toEqual({ vendor: 'apple', architecture: 'metal-3', device: 'm1' });
        // canonicalPlatform is deterministic + field-ordered
        expect(canonicalPlatform(fp)).toBe(canonicalPlatform(gatherPlatform()));
    });
});
