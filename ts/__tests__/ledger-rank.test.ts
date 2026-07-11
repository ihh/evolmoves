/**
 * ledger rank — EigenTrust reputation × verified-work accrual × forfeit-on-burn (`ts/ledger/rank.ts`).
 * Hand-checkable properties: verified work accrues only to confirmed discoveries + confirmers; rank rises with
 * verified contribution; a burn TOTALLY forfeits the cluster's accrued rank (default) / partially discounts it
 * (burnPenalty∈(0,1)); rank is deterministic over a fixed ledger state; and it composes with EigenTrust
 * (reputation without work → 0; work under an anchored key → positive rank; end-to-end through the store).
 */
import { utf8ToBytes } from '@noble/hashes/utils.js';
import { InMemoryStore } from '../ledger/storage';
import { submitManifest, postBlock, recomputeReputation } from '../ledger/ledger-handlers';
import { generateIdentity, signBytes, toHex, type LedgerIdentity } from '../ledger/identity';
import { signBlock, type BlockClaim } from '../ledger/block';
import { verifiedWork, computeRanks, getRankboard, getRank, type BurnEvent, type RankRow } from '../ledger/rank';
import { dispatchLedgerRequest } from '../ledger/dispatch';
import type { BlockRecord } from '../ledger/storage';

const MID = 'aa'.repeat(32);
const ownerSigHex = (id: LedgerIdentity) => toHex(signBytes(id, utf8ToBytes(MID)));
async function withManifest(store: InMemoryStore, owner: LedgerIdentity) {
    await submitManifest(store, { manifest: '{}', manifestId: MID, ownerPubkey: toHex(owner.publicKey), ownerSig: ownerSigHex(owner), epochSize: 1000 }, 0);
}
const mkClaim = (over: Partial<BlockClaim> = {}): BlockClaim => ({
    chainId: 's1', height: 0, manifestHash: MID, prevStateHash: '00'.repeat(32), seedIn: '01',
    steps: 1000, nextStateHash: '11'.repeat(32), seedOut: '02', tier: 'wasm-f64', ...over,
});
/** A minimal BlockRecord for the pure `verifiedWork` tests. */
const rec = (firstPoster: string, confirmers: string[], over: Partial<BlockClaim> = {}): BlockRecord => ({
    block: { ...mkClaim(over), signer: firstPoster, signature: '' },
    blockId: `${firstPoster}:${over.height ?? 0}`,
    firstPoster, firstPostedAt: 0,
    confirmers: confirmers.map((signer) => ({ signer, postedAt: 0 })),
});

describe('verifiedWork — only VERIFIED bit-exact work accrues', () => {
    it('an UNCONFIRMED discovery banks nothing; a confirmed one banks its steps to discoverer + confirmer', () => {
        const w0 = verifiedWork([rec('alice', [])]);                       // no confirmers ⇒ unverified
        expect(w0.get('alice') ?? 0).toBe(0);
        const w1 = verifiedWork([rec('alice', ['bob'], { steps: 1000 })]);
        expect(w1.get('alice')).toBe(1000);                                // discovery verified by bob
        expect(w1.get('bob')).toBe(1000);                                  // bob did the re-run
    });

    it('a gpu-f32 block is unverifiable ⇒ banks nothing (mirrors the reputation graph)', () => {
        const w = verifiedWork([rec('alice', ['bob'], { tier: 'gpu-f32' })]);
        expect(w.get('alice') ?? 0).toBe(0);
        expect(w.get('bob') ?? 0).toBe(0);
    });

    it('work accumulates across blocks and is order-independent', () => {
        const blocks = [rec('alice', ['bob'], { height: 0, steps: 100 }), rec('bob', ['alice'], { height: 1, steps: 200 })];
        const fwd = verifiedWork(blocks);
        const rev = verifiedWork([...blocks].reverse());
        expect(fwd.get('alice')).toBe(300);                                // 100 (confirmer) + 200 (verified discovery)
        expect(fwd.get('bob')).toBe(300);                                  // 100 (verified discovery) + 200 (confirmer)
        expect([...rev].sort()).toEqual([...fwd].sort());
    });
});

describe('computeRanks — trust × work × forfeit-on-burn (pure)', () => {
    const reputation = new Map([['V', 0.6], ['X', 0.3]]);
    const representative = new Map<string, string>();                       // no clusters
    const work = new Map([['V', 2000], ['X', 1000]]);

    it('rank = reputation · work when there is no burn; rises with verified work', () => {
        const r = computeRanks(reputation, representative, work, []);
        expect(r.get('V')).toBeCloseTo(0.6 * 2000, 9);
        expect(r.get('X')).toBeCloseTo(0.3 * 1000, 9);
        // X earns more verified work → its rank rises past V's (holding reputation fixed).
        const r2 = computeRanks(reputation, representative, new Map([['V', 2000], ['X', 5000]]), []);
        expect(r2.get('X')!).toBeGreaterThan(r2.get('V')!);
    });

    it('reputation WITHOUT verified work → 0 rank (a trusted key that has done nothing)', () => {
        const r = computeRanks(new Map([['V', 0.9]]), representative, new Map(), []);
        expect(r.get('V')).toBe(0);
    });

    it('a burn TOTALLY forfeits the rank by default (burnPenalty=0)', () => {
        const burns: BurnEvent[] = [{ signer: 'X', at: 5 }];
        const r = computeRanks(reputation, representative, work, burns);
        expect(r.get('X')).toBe(0);                                        // forfeited
        expect(r.get('V')).toBeCloseTo(0.6 * 2000, 9);                     // untouched
    });

    it('burnPenalty∈(0,1) is a PARTIAL discount, compounding per burn', () => {
        const one = computeRanks(reputation, representative, work, [{ signer: 'X', at: 1 }], { burnPenalty: 0.1 });
        expect(one.get('X')).toBeCloseTo(0.3 * 1000 * 0.1, 9);
        const two = computeRanks(reputation, representative, work, [{ signer: 'X', at: 1 }, { signer: 'X', at: 2 }], { burnPenalty: 0.1 });
        expect(two.get('X')).toBeCloseTo(0.3 * 1000 * 0.01, 9);           // 0.1^2
    });

    it('is deterministic over a fixed input (identical maps on repeat)', () => {
        const a = computeRanks(reputation, representative, work, [{ signer: 'X', at: 1 }], { burnPenalty: 0.25 });
        const b = computeRanks(reputation, representative, work, [{ signer: 'X', at: 1 }], { burnPenalty: 0.25 });
        expect([...a.entries()].sort()).toEqual([...b.entries()].sort());
    });

    it('a burn on ANY cluster member forfeits the whole consolidated cluster (no cross-sign escape)', () => {
        // x1,x2 are one cross-signed cluster with representative x1; reputation is per-rep.
        const rep = new Map([['x1', 0.5]]);
        const represent = new Map([['x1', 'x1'], ['x2', 'x1']]);
        const clusterWork = new Map([['x1', 1000], ['x2', 1000]]);         // aggregates to 2000 on x1
        const clean = computeRanks(rep, represent, clusterWork, []);
        expect(clean.get('x1')).toBeCloseTo(0.5 * 2000, 9);
        const burned = computeRanks(rep, represent, clusterWork, [{ signer: 'x2', at: 1 }]);   // burn the OTHER key
        expect(burned.get('x1')).toBe(0);                                  // whole cluster forfeited
    });
});

describe('getRankboard / getRank — end-to-end over the store, composed with EigenTrust', () => {
    it('a veteran-confirmed discoverer earns positive rank; a burn forfeits it; unknown signer → 0', async () => {
        const store = new InMemoryStore(), owner = generateIdentity(); await withManifest(store, owner);
        const newbie = generateIdentity(), veteran = generateIdentity();
        const claim = mkClaim();
        expect((await postBlock(store, signBlock(newbie, claim), 100)).status).toBe('discovery');
        expect((await postBlock(store, signBlock(veteran, claim), 200)).status).toBe('confirmation');
        // The veteran is an anchor ⇒ EigenTrust gives the confirmed discoverer positive reputation.
        await recomputeReputation(store, new Map([[toHex(veteran.publicKey), 1]]), 300);

        const board = await getRankboard(store);
        const newbieRow = board.find((r) => r.signerId === toHex(newbie.publicKey))!;
        expect(newbieRow.reputation).toBeGreaterThan(0);
        expect(newbieRow.work).toBe(1000);                                 // one confirmed discovery
        expect(newbieRow.rank).toBeGreaterThan(0);                         // trust × work > 0
        expect(newbieRow.burned).toBe(false);

        // Now BURN the newbie: rank forfeits (rows still present, rank 0, burned flag set).
        await store.putBurn({ signer: toHex(newbie.publicKey), blockId: newbieRow.signerId, reason: 'invalid block', at: 400 });
        const after = await getRank(store, toHex(newbie.publicKey));
        expect(after.burned).toBe(true);
        expect(after.rank).toBe(0);
        expect(after.reputation).toBeGreaterThan(0);                       // reputation itself unchanged

        // An unseen signer ranks 0 (not a 404).
        const unknown = await getRank(store, 'ff'.repeat(32));
        expect(unknown.rank).toBe(0);
        expect(unknown.burned).toBe(false);
    });

    it('the board is sorted rank-descending and deterministic', async () => {
        const store = new InMemoryStore(), owner = generateIdentity(); await withManifest(store, owner);
        const a = generateIdentity(), b = generateIdentity();
        // a discovers height 0 (confirmed by b), then height 1 too → a banks more verified work than b.
        await postBlock(store, signBlock(a, mkClaim({ height: 0 })), 0);
        await postBlock(store, signBlock(b, mkClaim({ height: 0 })), 1);
        await postBlock(store, signBlock(a, mkClaim({ height: 1, prevStateHash: '11'.repeat(32), nextStateHash: '22'.repeat(32) })), 2);
        await postBlock(store, signBlock(b, mkClaim({ height: 1, prevStateHash: '11'.repeat(32), nextStateHash: '22'.repeat(32) })), 3);
        await recomputeReputation(store, new Map([[toHex(a.publicKey), 1], [toHex(b.publicKey), 1]]), 4);
        const board1 = await getRankboard(store);
        const board2 = await getRankboard(store);
        expect(board1).toEqual(board2);                                    // deterministic
        for (let i = 1; i < board1.length; i++) expect(board1[i - 1].rank).toBeGreaterThanOrEqual(board1[i].rank);
    });
});

describe('dispatch /rank + /rankboard read routes', () => {
    it('serves the rankboard and a single-signer rank; burnPenalty config threads through', async () => {
        const store = new InMemoryStore(), owner = generateIdentity(); await withManifest(store, owner);
        const newbie = generateIdentity(), veteran = generateIdentity();
        await postBlock(store, signBlock(newbie, mkClaim()), 100);
        await postBlock(store, signBlock(veteran, mkClaim()), 200);
        await recomputeReputation(store, new Map([[toHex(veteran.publicKey), 1]]), 300);
        const cfg = { anchors: new Map([[toHex(veteran.publicKey), 1]]), scheduler: { threshold: 1, cooldownMs: 0 }, burnPenalty: 0 };

        const boardReply = await dispatchLedgerRequest({ method: 'GET', path: '/rankboard', query: {} }, store, cfg, 400);
        expect(boardReply.status).toBe(200);
        const board = boardReply.body as RankRow[];
        expect(board.find((r) => r.signerId === toHex(newbie.publicKey))!.rank).toBeGreaterThan(0);

        const rankReply = await dispatchLedgerRequest({ method: 'GET', path: '/rank', query: { signer: toHex(newbie.publicKey) } }, store, cfg, 400);
        expect(rankReply.status).toBe(200);
        expect((rankReply.body as RankRow).work).toBe(1000);

        // A burn forfeits the rank surfaced by the route.
        await store.putBurn({ signer: toHex(newbie.publicKey), at: 500 });
        const afterReply = await dispatchLedgerRequest({ method: 'GET', path: '/rank', query: { signer: toHex(newbie.publicKey) } }, store, cfg, 600);
        expect((afterReply.body as RankRow).rank).toBe(0);
        expect((afterReply.body as RankRow).burned).toBe(true);
    });
});
