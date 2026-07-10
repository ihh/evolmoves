/**
 * Owner-authenticated ADMIN endpoints (doc/proposals/ledger-admin-page.md) over the in-memory StoragePort:
 * close/reopen, signer allow/ban lists, the max-iteration "finished" threshold, and the public chain-status
 * read — plus their enforcement at `postBlock` / `getWork`.
 *
 * The suite is deliberately ADVERSARIAL on the owner-auth + enforcement seams (both security-critical):
 *  - every mutation ACCEPTS the owner signature and REJECTS a wrong signer;
 *  - a captured `close` signature does NOT transfer to a DIFFERENT manifest (the message binds manifestId);
 *  - close ⇒ postBlock rejected + getWork no-work; reopen ⇒ works again;
 *  - banlist ⇒ that signer's block rejected while others post; allowlist ⇒ non-member rejected, member ok;
 *  - maxIterations reached ⇒ postBlock rejected + getWork stops extending;
 *  - getChainStatus counts (blocks / confirmed / contributors / tier / flags).
 */
import { utf8ToBytes } from '@noble/hashes/utils.js';
import { InMemoryStore } from '../ledger/storage';
import {
    submitManifest, postBlock, getWork,
    closeChain, reopenChain, setAllowlist, setBanlist, setMaxIterations, getChainStatus, adminActionMessage,
} from '../ledger/ledger-handlers';
import { generateIdentity, signBytes, toHex, type LedgerIdentity } from '../ledger/identity';
import { signBlock, type BlockClaim } from '../ledger/block';
import { dispatchLedgerRequest, type LedgerDispatchConfig } from '../ledger/dispatch';

const MID = 'aa'.repeat(32);
const MID2 = 'cc'.repeat(32);

const manifestSig = (id: LedgerIdentity, mid = MID) => toHex(signBytes(id, utf8ToBytes(mid)));
/** Sign an admin action the way an honest owner client would — over {@link adminActionMessage}. */
const adminSig = (id: LedgerIdentity, action: string, mid: string, arg = '') =>
    toHex(signBytes(id, utf8ToBytes(adminActionMessage(action, mid, arg))));
/** The canonical `arg` for a list mutation = sorted-unique signers joined by ','. */
const listArg = (signers: string[]) => [...new Set(signers)].sort().join(',');

async function seedManifest(store: InMemoryStore, owner: LedgerIdentity, mid = MID, epochSize = 1000) {
    await submitManifest(store, { manifest: '{}', manifestId: mid, ownerPubkey: toHex(owner.publicKey), ownerSig: manifestSig(owner, mid), epochSize }, 0);
}
const mkClaim = (over: Partial<BlockClaim> = {}): BlockClaim => ({
    chainId: 's1', height: 0, manifestHash: MID, prevStateHash: '00'.repeat(32), seedIn: '01',
    steps: 1000, nextStateHash: '11'.repeat(32), seedOut: '02', tier: 'wasm-f64', ...over,
});

describe('ledger admin — owner auth', () => {
    it('closeChain: owner sig accepted, wrong signer rejected, unknown manifest rejected', async () => {
        const store = new InMemoryStore(), owner = generateIdentity(), impostor = generateIdentity();
        await seedManifest(store, owner);
        // wrong signer ⇒ rejected, chain still open
        expect(await closeChain(store, MID, adminSig(impostor, 'close', MID))).toEqual({ ok: false, reason: 'invalid owner signature' });
        expect((await store.getManifest(MID))!.closed).toBeUndefined();
        // unknown manifest ⇒ rejected
        expect((await closeChain(store, MID2, adminSig(owner, 'close', MID2))).ok).toBe(false);
        // owner sig ⇒ accepted
        expect(await closeChain(store, MID, adminSig(owner, 'close', MID))).toEqual({ ok: true });
        expect((await store.getManifest(MID))!.closed).toBe(true);
    });

    it('a captured close signature does NOT replay onto a DIFFERENT manifest (message binds manifestId)', async () => {
        const store = new InMemoryStore(), owner = generateIdentity();
        await seedManifest(store, owner, MID);
        await seedManifest(store, owner, MID2);              // SAME owner, a second chain
        const sigForMID = adminSig(owner, 'close', MID);     // signature scoped to MID
        // replaying MID's signature against MID2 fails (manifestId is in the signed message)
        expect((await closeChain(store, MID2, sigForMID)).ok).toBe(false);
        expect((await store.getManifest(MID2))!.closed).toBeUndefined();
        // the correct per-manifest signature works
        expect((await closeChain(store, MID2, adminSig(owner, 'close', MID2))).ok).toBe(true);
    });

    it('every mutation rejects a wrong signer', async () => {
        const store = new InMemoryStore(), owner = generateIdentity(), evil = generateIdentity(), s = generateIdentity();
        await seedManifest(store, owner);
        const sHex = toHex(s.publicKey);
        expect((await reopenChain(store, MID, adminSig(evil, 'reopen', MID))).ok).toBe(false);
        expect((await setAllowlist(store, MID, [sHex], adminSig(evil, 'set-allowlist', MID, listArg([sHex])))).ok).toBe(false);
        expect((await setBanlist(store, MID, [sHex], adminSig(evil, 'set-banlist', MID, listArg([sHex])))).ok).toBe(false);
        expect((await setMaxIterations(store, MID, 5000, adminSig(evil, 'set-max-iterations', MID, '5000'))).ok).toBe(false);
        // none of them mutated policy
        const m = (await store.getManifest(MID))!;
        expect(m.allowlist).toBeUndefined(); expect(m.banlist).toBeUndefined(); expect(m.maxIterations).toBeUndefined();
    });

    it('a set-allowlist signature does NOT replay across a different list (arg binds the exact set)', async () => {
        const store = new InMemoryStore(), owner = generateIdentity(), alice = generateIdentity(), bob = generateIdentity();
        await seedManifest(store, owner);
        const aHex = toHex(alice.publicKey), bHex = toHex(bob.publicKey);
        // owner signed a list of {alice}; replaying that sig to set {alice,bob} must fail (different arg)
        const sigAliceOnly = adminSig(owner, 'set-allowlist', MID, listArg([aHex]));
        expect((await setAllowlist(store, MID, [aHex, bHex], sigAliceOnly)).ok).toBe(false);
        expect((await store.getManifest(MID))!.allowlist).toBeUndefined();
        // the sig for exactly {alice} works
        expect((await setAllowlist(store, MID, [aHex], sigAliceOnly)).ok).toBe(true);
        expect((await store.getManifest(MID))!.allowlist).toEqual([aHex]);
    });

    it('setMaxIterations rejects a non-positive n even with a valid owner sig', async () => {
        const store = new InMemoryStore(), owner = generateIdentity();
        await seedManifest(store, owner);
        expect((await setMaxIterations(store, MID, 0, adminSig(owner, 'set-max-iterations', MID, '0'))).ok).toBe(false);
        expect((await setMaxIterations(store, MID, -5, adminSig(owner, 'set-max-iterations', MID, '-5'))).ok).toBe(false);
        expect((await store.getManifest(MID))!.maxIterations).toBeUndefined();
    });
});

describe('ledger admin — enforcement at postBlock / getWork', () => {
    it('close ⇒ postBlock rejected + getWork no-work; reopen ⇒ works again', async () => {
        const store = new InMemoryStore(), owner = generateIdentity(), a = generateIdentity();
        await seedManifest(store, owner);
        await closeChain(store, MID, adminSig(owner, 'close', MID));
        expect((await postBlock(store, signBlock(a, mkClaim()), 100)).status).toBe('rejected');
        expect((await postBlock(store, signBlock(a, mkClaim()), 100)).reason).toBe('chain closed');
        expect(await getWork(store, MID, { threshold: 1, cooldownMs: 0 }, 1000)).toBeNull();
        // reopen ⇒ posting + work resume
        await reopenChain(store, MID, adminSig(owner, 'reopen', MID));
        expect((await postBlock(store, signBlock(a, mkClaim()), 200)).status).toBe('discovery');
        expect(await getWork(store, MID, { threshold: 1, cooldownMs: 0 }, 2000)).not.toBeNull();
    });

    it('banlist ⇒ that signer rejected while others post normally', async () => {
        const store = new InMemoryStore(), owner = generateIdentity(), banned = generateIdentity(), ok = generateIdentity();
        await seedManifest(store, owner);
        const banHex = toHex(banned.publicKey);
        await setBanlist(store, MID, [banHex], adminSig(owner, 'set-banlist', MID, listArg([banHex])));
        expect((await postBlock(store, signBlock(banned, mkClaim({ chainId: 's-ban' })), 0)).status).toBe('rejected');
        expect((await postBlock(store, signBlock(banned, mkClaim({ chainId: 's-ban' })), 0)).reason).toBe('signer banlisted');
        expect((await postBlock(store, signBlock(ok, mkClaim({ chainId: 's-ok' })), 0)).status).toBe('discovery');
    });

    it('allowlist ⇒ non-member rejected, member accepted; clearing it reopens to all', async () => {
        const store = new InMemoryStore(), owner = generateIdentity(), member = generateIdentity(), outsider = generateIdentity();
        await seedManifest(store, owner);
        const memHex = toHex(member.publicKey);
        await setAllowlist(store, MID, [memHex], adminSig(owner, 'set-allowlist', MID, listArg([memHex])));
        expect((await postBlock(store, signBlock(outsider, mkClaim({ chainId: 's-out' })), 0)).reason).toBe('signer not in allowlist');
        expect((await postBlock(store, signBlock(member, mkClaim({ chainId: 's-mem' })), 0)).status).toBe('discovery');
        // clearing the allowlist ([]) ⇒ open again (outsider can now post)
        await setAllowlist(store, MID, [], adminSig(owner, 'set-allowlist', MID, ''));
        expect((await postBlock(store, signBlock(outsider, mkClaim({ chainId: 's-out2' })), 0)).status).toBe('discovery');
    });

    it('banlist overrides allowlist (a signer on both is rejected)', async () => {
        const store = new InMemoryStore(), owner = generateIdentity(), s = generateIdentity();
        await seedManifest(store, owner);
        const sHex = toHex(s.publicKey);
        await setAllowlist(store, MID, [sHex], adminSig(owner, 'set-allowlist', MID, listArg([sHex])));
        await setBanlist(store, MID, [sHex], adminSig(owner, 'set-banlist', MID, listArg([sHex])));
        expect((await postBlock(store, signBlock(s, mkClaim()), 0)).reason).toBe('signer banlisted');
    });

    it('maxIterations: a block at height·epochSize ≥ threshold is rejected; below it is accepted', async () => {
        const store = new InMemoryStore(), owner = generateIdentity(), a = generateIdentity();
        await seedManifest(store, owner, MID, 1000);          // epochSize 1000
        // threshold 3000 ⇒ heights 0,1,2 ok (0,1000,2000 < 3000); height 3 (3000) rejected
        await setMaxIterations(store, MID, 3000, adminSig(owner, 'set-max-iterations', MID, '3000'));
        // build a linked chain 0→1→2 (each block links prev.nextStateHash)
        const chain = (h: number): BlockClaim => mkClaim({ height: h, prevStateHash: h === 0 ? '00'.repeat(32) : `${h}${h}`.padStart(64, '0'), nextStateHash: `${h + 1}${h + 1}`.padStart(64, '0') });
        expect((await postBlock(store, signBlock(a, chain(0)), 0)).status).toBe('discovery');
        expect((await postBlock(store, signBlock(a, chain(1)), 1)).status).toBe('discovery');
        expect((await postBlock(store, signBlock(a, chain(2)), 2)).status).toBe('discovery');
        // height 3 ⇒ 3*1000 = 3000 ≥ 3000 ⇒ rejected (even though it links)
        const h3 = signBlock(a, chain(3));
        expect((await postBlock(store, h3, 3)).status).toBe('rejected');
        expect((await postBlock(store, h3, 3)).reason).toMatch(/max iterations/);
    });

    it('maxIterations: getWork stops serving an EXTEND once the finished threshold is reached', async () => {
        const store = new InMemoryStore(), owner = generateIdentity(), a = generateIdentity(), b = generateIdentity();
        await seedManifest(store, owner, MID, 1000);
        await setMaxIterations(store, MID, 1000, adminSig(owner, 'set-max-iterations', MID, '1000'));   // finished after height 0
        // post + confirm the genesis (height 0) so the chain is fully confirmed and would otherwise extend
        await postBlock(store, signBlock(a, mkClaim({ height: 0 })), 0);
        await postBlock(store, signBlock(b, mkClaim({ height: 0 })), 1);   // concordant confirmer
        await store.putReputations([{ signerId: toHex(a.publicKey), reputation: 5, updatedAt: 0 }, { signerId: toHex(b.publicKey), reputation: 5, updatedAt: 0 }]);
        // extend to height 1 would be 1*1000 = 1000 ≥ 1000 ⇒ blocked ⇒ no work
        expect(await getWork(store, MID, { threshold: 1, cooldownMs: 0 }, 5000)).toBeNull();
    });
});

describe('ledger admin — getChainStatus (public read)', () => {
    it('unknown manifest ⇒ not-ok', async () => {
        const store = new InMemoryStore();
        expect((await getChainStatus(store, MID)).ok).toBe(false);
    });

    it('counts blocks / confirmed / contributors / tier + reflects policy flags', async () => {
        const store = new InMemoryStore(), owner = generateIdentity();
        const disc = generateIdentity(), conf = generateIdentity(), lone = generateIdentity();
        await seedManifest(store, owner, MID, 1000);
        // chain s1: a discovery + a concordant confirmation (⇒ 1 confirmed block, 2 contributors)
        await postBlock(store, signBlock(disc, mkClaim({ chainId: 's1', height: 0 })), 0);
        await postBlock(store, signBlock(conf, mkClaim({ chainId: 's1', height: 0 })), 1);
        // chain s2: a lone unconfirmed discovery (⇒ 1 unconfirmed block, +1 contributor)
        await postBlock(store, signBlock(lone, mkClaim({ chainId: 's2', height: 0 })), 2);
        // set a finished threshold so `finished` reflects it (next height 1 ⇒ 1000 ≥ 1000)
        await setMaxIterations(store, MID, 1000, adminSig(owner, 'set-max-iterations', MID, '1000'));

        const st = await getChainStatus(store, MID);
        expect(st.ok).toBe(true);
        expect(st.totalBlocks).toBe(2);
        expect(st.confirmedBlocks).toBe(1);
        expect(st.unconfirmedBlocks).toBe(1);
        expect(st.contributors).toBe(3);                    // disc, conf, lone
        expect(st.chains).toBe(2);
        expect(st.height).toBe(0);
        expect(st.tier).toBe('wasm-f64');
        expect(st.tierMix).toEqual({ 'wasm-f64': 2 });
        expect(st.maxIterations).toBe(1000);
        expect(st.finished).toBe(true);
        expect(st.closed).toBe(false);
        expect(st.allowlistSize).toBe(0);
        expect(st.banlistSize).toBe(0);
    });

    it('reports closed + list sizes after admin mutations', async () => {
        const store = new InMemoryStore(), owner = generateIdentity(), s = generateIdentity();
        await seedManifest(store, owner);
        const sHex = toHex(s.publicKey);
        await setAllowlist(store, MID, [sHex], adminSig(owner, 'set-allowlist', MID, listArg([sHex])));
        await closeChain(store, MID, adminSig(owner, 'close', MID));
        const st = await getChainStatus(store, MID);
        expect(st.closed).toBe(true);
        expect(st.allowlistSize).toBe(1);
        expect(st.height).toBe(-1);                         // no blocks
        expect(st.totalBlocks).toBe(0);
    });
});

describe('ledger admin — dispatch route wiring', () => {
    const cfg: LedgerDispatchConfig = { anchors: new Map(), scheduler: { threshold: 1, cooldownMs: 0 } };
    const req = (method: string, path: string, body?: unknown) => dispatchLedgerRequest({ method, path, query: {}, body }, store, cfg, 0);
    let store: InMemoryStore;

    it('admin POST routes + GET /chain/<id>/status flow through the shared route table', async () => {
        store = new InMemoryStore();
        const owner = generateIdentity(), banned = generateIdentity();
        await seedManifest(store, owner);
        const banHex = toHex(banned.publicKey);

        // owner-auth mutation over the route table
        const good = await req('POST', '/admin/banlist', { manifestId: MID, signers: [banHex], ownerSig: adminSig(owner, 'set-banlist', MID, listArg([banHex])) });
        expect(good.status).toBe(200);
        expect((good.body as { ok: boolean }).ok).toBe(true);

        // wrong signer ⇒ 400 through the route
        const bad = await req('POST', '/admin/close', { manifestId: MID, ownerSig: adminSig(generateIdentity(), 'close', MID) });
        expect(bad.status).toBe(400);

        // PUBLIC status read — confirms the /chain/<id>/status path parsing extracts the id
        const st = await req('GET', `/chain/${MID}/status`);
        expect(st.status).toBe(200);
        expect((st.body as { banlistSize: number }).banlistSize).toBe(1);

        // unknown manifest status ⇒ 404
        const missing = await req('GET', `/chain/${'ff'.repeat(32)}/status`);
        expect(missing.status).toBe(404);
    });
});
