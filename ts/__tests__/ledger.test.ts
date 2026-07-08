/**
 * Ledger identity + signed-block format (the crowdsourcing ledger's crypto foundation).
 */
import { generateIdentity, identityFromSecret, signBytes, verifyBytes, toHex } from '../ledger/identity';
import {
    type BlockClaim, type PlatformFingerprint, type CodeProvenance, blockDigest, blockId, signBlock, verifyBlock, linksTo,
    canonicalJson, signKeyClaim, verifyKeyClaim, homeSignKeyClaim, counterSignKeyClaim,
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
    const code = (over: Partial<CodeProvenance> = {}): CodeProvenance =>
        ({ hash: 'deadbeef'.repeat(8), version: '1.2.3', ...over });
    const attest = (over: Partial<{ code: CodeProvenance; platform: PlatformFingerprint }> = {}) =>
        ({ code: code(), platform: plat(), ...over });

    it('THE INVARIANT: the attestation never changes blockId (concordance preserved)', () => {
        const id = generateIdentity();
        const c = claim();
        const bare = signBlock(id, c);
        const attested = signBlock(id, c, attest());
        // 1. attesting a block does not move its content address
        expect(blockId(attested)).toBe(blockId(bare));
        // 2. two honest clients, SAME transition, DIFFERENT code+platform ⇒ identical blockId
        const machineA = signBlock(generateIdentity(), c, attest({ code: code({ hash: 'aa'.repeat(16), version: '9.9.9' }), platform: plat({ os: 'darwin', arch: 'arm64' }) }));
        const machineB = signBlock(generateIdentity(), c, attest({ code: code({ hash: 'bb'.repeat(16) }), platform: plat({ os: 'win32' }) }));
        expect(blockId(machineA)).toBe(blockId(bare));
        expect(blockId(machineB)).toBe(blockId(bare));
        // sanity: the attestation actually differs between them (the invariance is non-trivial)
        expect(canonicalJson(machineA.code!)).not.toBe(canonicalJson(machineB.code!));
        expect(canonicalJson(machineA.platform!)).not.toBe(canonicalJson(machineB.platform!));
    });

    it('verifies an attested block; FAILS on tampered code / platform / stripped attestation', () => {
        const id = generateIdentity();
        const b = signBlock(id, claim(), attest());
        expect(verifyBlock(b)).toBe(true);
        expect(b.code).toEqual(code());
        expect(b.platform).toEqual(plat());
        // tamper the code hash → attest digest changes → signature no longer matches
        expect(verifyBlock({ ...b, code: code({ hash: 'cc'.repeat(16) }) })).toBe(false);
        // tamper any OTHER code field (version) → fails too
        expect(verifyBlock({ ...b, code: code({ version: '6.6.6' }) })).toBe(false);
        // tamper the platform (any field) → fails
        expect(verifyBlock({ ...b, platform: plat({ arch: 'arm64' }) })).toBe(false);
        expect(verifyBlock({ ...b, platform: plat({ gpu: { vendor: 'nvidia', architecture: 'turing', device: '2080ti' } }) })).toBe(false);
        // NON-STRIPPABLE: dropping the attestation flips the verify path (blockDigest) ⇒ the attest-signature fails
        const stripped: typeof b = { ...b }; delete stripped.code; delete stripped.platform;
        expect(verifyBlock(stripped)).toBe(false);
        // half-stripped (only one of the pair) also fails
        expect(verifyBlock({ ...b, platform: undefined })).toBe(false);
        expect(verifyBlock({ ...b, code: undefined })).toBe(false);
        // and a transition field is still covered (blockId is bound into the attest digest)
        expect(verifyBlock({ ...b, steps: 999 })).toBe(false);
    });

    it('FORWARD-COMPAT: a block whose code carries an EXTRA unknown field still round-trips', () => {
        const id = generateIdentity();
        // an OLD verifier canonicalizes whatever keys arrive — a field it has never heard of enters the
        // signed digest transparently on both sides, so no flag day is needed to add slots to CodeProvenance.
        const future = { ...code(), commit: 'abc123', dirty: true, unknownSlot: 'from-the-future', nested: { z: 2, a: 1 } } as unknown as CodeProvenance;
        const b = signBlock(id, claim(), { code: future, platform: plat() });
        expect(verifyBlock(b)).toBe(true);
        // the extra field is covered by the signature — mutating it breaks verify
        const tampered = { ...(future as unknown as Record<string, unknown>), unknownSlot: 'tampered' } as unknown as CodeProvenance;
        expect(verifyBlock({ ...b, code: tampered })).toBe(false);
    });

    it('ORDER-INDEPENDENCE: canonicalJson digests the same object identically regardless of key insertion order', () => {
        // sorted-key recursion ⇒ insertion order is irrelevant (this is what makes forward-compat safe)
        const c1 = { hash: 'x', version: '1', commit: 'abc', dirty: true, plugins: [{ id: 'a', hash: 'h', version: 'v' }] };
        const c2 = { plugins: [{ version: 'v', id: 'a', hash: 'h' }], dirty: true, commit: 'abc', version: '1', hash: 'x' };
        expect(canonicalJson(c1)).toBe(canonicalJson(c2));
        // and at the block level: signing with one order, then presenting the SAME content in a different
        // insertion order, still verifies (the digest is order-independent by construction)
        const id = generateIdentity();
        const b = signBlock(id, claim(), { code: c1 as unknown as CodeProvenance, platform: plat() });
        expect(verifyBlock({ ...b, code: c2 as unknown as CodeProvenance })).toBe(true);
        // undefined-valued keys are dropped (so an absent optional slot is indistinguishable from omitted)
        expect(canonicalJson({ hash: 'x', version: '1', commit: undefined })).toBe(canonicalJson({ version: '1', hash: 'x' }));
    });

    it('the plugins list is covered by the signature (tamper a plugin id ⇒ verify fails)', () => {
        const id = generateIdentity();
        const withPlugins = code({ plugins: [{ id: 'mixdom', hash: 'aa'.repeat(8), version: '2.0' }, { id: 'raser' }] });
        const b = signBlock(id, claim(), { code: withPlugins, platform: plat() });
        expect(verifyBlock(b)).toBe(true);
        // rename a plugin ⇒ different canonicalJson ⇒ signature no longer matches
        const evil = code({ plugins: [{ id: 'EVIL', hash: 'aa'.repeat(8), version: '2.0' }, { id: 'raser' }] });
        expect(verifyBlock({ ...b, code: evil })).toBe(false);
        // add a plugin ⇒ also caught
        const extra = code({ plugins: [{ id: 'mixdom', hash: 'aa'.repeat(8), version: '2.0' }, { id: 'raser' }, { id: 'sneaked-in' }] });
        expect(verifyBlock({ ...b, code: extra })).toBe(false);
    });

    it('a LEGACY (bare) block still signs + verifies over blockDigest', () => {
        const id = generateIdentity();
        const b = signBlock(id, claim());
        expect(b.code).toBeUndefined();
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
        expect(verifyBlock({ ...bare, code: attested.code, platform: attested.platform })).toBe(false);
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
        // canonicalJson is deterministic (sorted-key)
        expect(canonicalJson(fp)).toBe(canonicalJson(gatherPlatform()));
    });
});
